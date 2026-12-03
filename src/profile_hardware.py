"""Hardware microbenchmark profiling prefill, codecs, PCIe offload/reload, and decode."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from src.kv_codecs import ALL_TIERS, STORED_TIERS, encode_cache, materialize_cache
from src.llm_runner import LLMRunner, read_config
from src.workload import write_json


def _synthetic_ids(tokenizer, context_tokens: int, question_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    vocab = min(getattr(tokenizer, "vocab_size", 32000), 30000)
    gen = torch.Generator().manual_seed(42 + context_tokens)
    ctx = torch.randint(100, vocab, (1, context_tokens), dtype=torch.long, generator=gen)
    q = torch.randint(100, vocab, (1, question_tokens), dtype=torch.long, generator=gen)
    return ctx, q


def _profile_one_cell(
    runner: LLMRunner,
    context_ids: torch.Tensor,
    question_ids: torch.Tensor,
    *,
    tier: str,
    answer_tokens: int,
    repeats: int,
    int4_group_size: int,
    use_pinned: bool,
    use_pipeline: bool,
) -> tuple[dict, list[dict]]:
    trials: list[dict] = []
    context_len = int(context_ids.shape[1])

    for trial_idx in range(repeats + 1):  # trial 0 = warmup
        gc.collect()
        if runner.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(runner.device)
            base_alloc = int(torch.cuda.memory_allocated(runner.device))
        else:
            base_alloc = 0

        try:
            live_cache, prefill_ms = runner.prefill(context_ids)
            if tier == "recompute":
                encode_ms = 0.0
                reload_ms = 0.0
                vram_bytes = 0
                ram_bytes = 0
                timing = runner.generate_answer(
                    question_ids, live_cache, context_length=context_len, max_new_tokens=answer_tokens,
                    force_answer_length=True,
                )
                del live_cache
            else:
                runner.sync()
                t0 = perf_counter()
                stored = encode_cache(
                    live_cache,
                    tier,
                    int4_group_size=int4_group_size,
                    use_pinned=use_pinned,
                    use_pipeline=use_pipeline,
                )
                encode_ms = runner.elapsed_ms(t0)
                vram_bytes = stored.vram_bytes
                ram_bytes = stored.ram_bytes
                del live_cache
                if runner.device.type == "cuda":
                    torch.cuda.empty_cache()

                runner.sync()
                t1 = perf_counter()
                reloaded = materialize_cache(stored, device=runner.device, use_pipeline=use_pipeline)
                reload_ms = runner.elapsed_ms(t1)

                timing = runner.generate_answer(
                    question_ids, reloaded, context_length=context_len, max_new_tokens=answer_tokens,
                    force_answer_length=True,
                )
                del reloaded, stored

            peak_alloc = int(torch.cuda.max_memory_allocated(runner.device)) if runner.device.type == "cuda" else 0
            peak_inc = max(peak_alloc - base_alloc, 0)
        except torch.cuda.OutOfMemoryError as err:
            gc.collect()
            torch.cuda.empty_cache()
            return (
                {
                    "context_tokens": context_len,
                    "tier": tier,
                    "use_pipeline": use_pipeline,
                    "status": "oom",
                    "reason": str(err),
                },
                trials,
            )

        if trial_idx == 0:
            continue  # discard warmup
        decode_per_tok = timing.decode_ms / max(timing.output_tokens - 1, 1)
        hit_ttft_ms = (prefill_ms if tier == "recompute" else reload_ms) + timing.question_first_ms
        trials.append(
            {
                "trial": trial_idx,
                "context_tokens": context_len,
                "question_tokens": timing.question_tokens,
                "answer_tokens": timing.output_tokens,
                "tier": tier,
                "use_pipeline": use_pipeline,
                "prefill_ms": prefill_ms,
                "encode_ms": encode_ms,
                "reload_ms": reload_ms,
                "question_first_ms": timing.question_first_ms,
                "decode_ms_per_token": decode_per_tok,
                "answer_ms": timing.answer_ms,
                "hit_ttft_ms": hit_ttft_ms,
                "persistent_vram_bytes": vram_bytes,
                "persistent_ram_bytes": ram_bytes,
                "peak_incremental_bytes": peak_inc,
                "peak_allocated_bytes": peak_alloc,
            }
        )

    summary = {
        "context_tokens": context_len,
        "question_tokens": int(question_ids.shape[1]),
        "answer_tokens": answer_tokens,
        "tier": tier,
        "use_pipeline": use_pipeline,
        "trials": len(trials),
        "status": "ok",
        "prefill_ms": median(t["prefill_ms"] for t in trials),
        "encode_ms": median(t["encode_ms"] for t in trials),
        "reload_ms": median(t["reload_ms"] for t in trials),
        "question_first_ms": median(t["question_first_ms"] for t in trials),
        "decode_ms_per_token": median(t["decode_ms_per_token"] for t in trials),
        "answer_ms": median(t["answer_ms"] for t in trials),
        "hit_ttft_ms": median(t["hit_ttft_ms"] for t in trials),
        "persistent_vram_bytes": int(median(t["persistent_vram_bytes"] for t in trials)),
        "persistent_ram_bytes": int(median(t["persistent_ram_bytes"] for t in trials)),
        "peak_incremental_bytes": int(max(t["peak_incremental_bytes"] for t in trials)),
        "peak_allocated_bytes": int(max(t["peak_allocated_bytes"] for t in trials)),
    }
    return summary, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-tokens", nargs="+", type=int)
    parser.add_argument("--tiers", nargs="+", choices=ALL_TIERS)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--skip-gpu-check", action="store_true")
    parser.add_argument("--ablate-pipeline", action="store_true", help="Also measure serial (non-pipelined) CPU offload.")
    parser.add_argument("--output", type=Path, default=Path("profiles/hardware_profile_rtx3070.json"))
    parser.add_argument("--raw-trials", type=Path, default=Path("results/hardware/trials.jsonl"))
    args = parser.parse_args()

    config = read_config(args.config)
    runner = LLMRunner.from_config(config, args.device, check_gpu_name=not args.skip_gpu_check)
    fp = runner.environment_fingerprint(config)

    lengths = args.context_tokens or config["hardware"]["profile_context_lengths"]
    tiers = args.tiers or config["tiers"]["candidates"]
    repeats = args.repeats or config["hardware"]["profile_repeats"]
    q_tokens = config["hardware"]["profile_question_tokens"]
    a_tokens = config["hardware"]["profile_answer_tokens"]
    int4_g = config["tiers"]["int4_group_size"]
    use_pinned = bool(config["tiers"]["use_pinned_memory"])
    use_pipeline = bool(config["tiers"]["use_cuda_stream_pipeline"])

    entries: list[dict] = []
    pipeline_ablation: list[dict] = []
    args.raw_trials.parent.mkdir(parents=True, exist_ok=True)

    with args.raw_trials.open("w") as raw_out:
        for ctx_len in lengths:
            ctx_ids, q_ids = _synthetic_ids(runner.tokenizer, ctx_len, q_tokens)
            for tier in tiers:
                summary, trials = _profile_one_cell(
                    runner,
                    ctx_ids,
                    q_ids,
                    tier=tier,
                    answer_tokens=a_tokens,
                    repeats=repeats,
                    int4_group_size=int4_g,
                    use_pinned=use_pinned,
                    use_pipeline=use_pipeline,
                )
                entries.append(summary)
                for tr in trials:
                    raw_out.write(json.dumps(tr) + "\n")
                raw_out.flush()
                if summary["status"] == "ok":
                    print(
                        f"N={ctx_len:5d} tier={tier:10s} prefill={summary['prefill_ms']:7.1f}ms "
                        f"encode={summary['encode_ms']:6.1f}ms reload={summary['reload_ms']:6.1f}ms "
                        f"hit_ttft={summary['hit_ttft_ms']:7.1f}ms "
                        f"vram={summary['persistent_vram_bytes']/1024**2:6.1f}MiB "
                        f"ram={summary['persistent_ram_bytes']/1024**2:6.1f}MiB",
                        flush=True,
                    )
                else:
                    print(f"N={ctx_len:5d} tier={tier:10s} status={summary['status']}", flush=True)

            if args.ablate_pipeline:
                for cpu_tier in ("cpu_int8", "cpu_fp16"):
                    if cpu_tier not in tiers:
                        continue
                    serial_summary, serial_trials = _profile_one_cell(
                        runner,
                        ctx_ids,
                        q_ids,
                        tier=cpu_tier,
                        answer_tokens=a_tokens,
                        repeats=repeats,
                        int4_group_size=int4_g,
                        use_pinned=use_pinned,
                        use_pipeline=False,
                    )
                    pipeline_ablation.append(serial_summary)
                    for tr in serial_trials:
                        raw_out.write(json.dumps(tr) + "\n")
                    raw_out.flush()
                    if serial_summary["status"] == "ok":
                        print(
                            f"N={ctx_len:5d} tier={cpu_tier:10s} [SERIAL] "
                            f"encode={serial_summary['encode_ms']:6.1f}ms "
                            f"reload={serial_summary['reload_ms']:6.1f}ms",
                            flush=True,
                        )

    profile = {
        "status": "measured",
        "fingerprint": fp,
        "entries": entries,
        "pipeline_ablation_serial": pipeline_ablation,
    }
    write_json(args.output, profile)
    print(f"Saved hardware profile to {args.output}")


if __name__ == "__main__":
    main()
