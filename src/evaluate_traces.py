"""Live multi-document RTX 3070 trace evaluation across policies and scaling sweeps."""

from __future__ import annotations

import argparse
import gc
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import torch

from src.cache_pool import TieredKVCachePool
from src.llm_runner import LLMRunner, prepare_inputs, read_config
from src.policy import make_pool_policy
from src.profile_quality import rouge_l_recall
from src.workload import (
    TraceItem,
    build_skewed_multidoc_trace,
    load_loogle_documents,
    read_json,
    select_manifest_documents,
    write_json,
)

DEFAULT_POLICIES = [
    "always_recompute",
    "vram_fp16_lru",
    "vram_int8_lru",
    "uniform_cpu_fp16",
    "uniform_cpu_int8",
    "tiered_lru",
    "reuse_unaware",
    "proposed_tiered",
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(round(p * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[idx]


def run_trace_for_policy(
    *,
    policy_name: str,
    trace: list[TraceItem],
    pretokenized: dict[str, dict],
    documents: dict[str, dict],
    runner: LLMRunner,
    hardware: dict,
    quality: dict,
    config: dict,
    vram_budget_mib: int,
    ram_budget_mib: int,
) -> dict:
    """Execute a live multi-document trace under `policy_name` on the GPU."""
    from rouge import Rouge

    gc.collect()
    if runner.device.type == "cuda":
        torch.cuda.empty_cache()

    choose_tier, pool_kwargs = make_pool_policy(
        policy_name,
        hardware=hardware,
        quality=quality,
        max_quality_loss=float(config["policy"]["max_quality_loss"]),
        tie_tolerance=float(config["policy"]["relative_latency_tie_tolerance"]),
        vram_total_budget_bytes=vram_budget_mib * 1024**2,
        ram_total_budget_bytes=ram_budget_mib * 1024**2,
    )
    pool = TieredKVCachePool(
        device=runner.device,
        int4_group_size=int(config["tiers"]["int4_group_size"]),
        use_pinned=bool(config["tiers"]["use_pinned_memory"]),
        use_pipeline=bool(config["tiers"]["use_cuda_stream_pipeline"]),
        **pool_kwargs,
    )
    max_new_tokens = int(config["model"]["max_new_tokens"])
    rouge = Rouge()

    events = []
    rouge_scores = []
    for item in trace:
        tok_doc = pretokenized[item.doc_id]
        ctx_ids = tok_doc["context_ids"]
        q_ids = tok_doc["questions_by_id"][item.question_id]
        ev = pool.serve_request(
            runner=runner,
            doc_id=item.doc_id,
            context_ids=ctx_ids,
            question_ids=q_ids,
            max_new_tokens=max_new_tokens,
            expected_reuse=item.expected_doc_requests,
            choose_tier=choose_tier,
        )
        ref = documents[item.doc_id]["questions"][item.question_id]["answer"]
        score = rouge_l_recall(rouge, ref, ev.answer)
        rouge_scores.append(score)
        ev_dict = asdict(ev)
        ev_dict["rouge_l"] = score
        ev_dict["popularity_tier"] = item.popularity_tier
        ev_dict["actual_doc_requests"] = item.actual_doc_requests
        ev_dict["expected_doc_requests"] = item.expected_doc_requests
        events.append(ev_dict)

    pool.clear()
    gc.collect()
    if runner.device.type == "cuda":
        torch.cuda.empty_cache()

    ttfts = [e["ttft_ms"] for e in events]
    hit_ttfts = [e["ttft_ms"] for e in events if e["hit"]]
    totals = [e["total_ms"] for e in events]
    tier_counts: dict[str, int] = {}
    for e in events:
        tier_counts[e["tier_used"]] = tier_counts.get(e["tier_used"], 0) + 1

    return {
        "policy": policy_name,
        "requests": len(events),
        "hits": sum(1 for e in events if e["hit"]),
        "hit_rate": sum(1 for e in events if e["hit"]) / max(len(events), 1),
        "evictions": pool.total_evictions,
        "demotions": pool.total_demotions,
        "total_latency_s": sum(totals) / 1000.0,
        "total_prefill_s": sum(e["prefill_ms"] for e in events) / 1000.0,
        "total_encode_s": sum(e["encode_ms"] for e in events) / 1000.0,
        "total_reload_s": sum(e["reload_ms"] for e in events) / 1000.0,
        "total_demotion_s": sum(e["demotion_ms"] for e in events) / 1000.0,
        "total_answer_s": sum(e["answer_ms"] for e in events) / 1000.0,
        "mean_ttft_ms": mean(ttfts),
        "median_ttft_ms": median(ttfts),
        "p95_ttft_ms": _percentile(ttfts, 0.95),
        "mean_hit_ttft_ms": mean(hit_ttfts) if hit_ttfts else 0.0,
        "throughput_req_per_s": len(events) / max(sum(totals) / 1000.0, 1e-6),
        "max_vram_pool_mib": max(e["vram_pool_bytes"] for e in events) / 1024**2,
        "max_ram_pool_mib": max(e["ram_pool_bytes"] for e in events) / 1024**2,
        "peak_gpu_allocated_mib": max(e["peak_gpu_allocated_bytes"] for e in events) / 1024**2,
        "mean_rouge_l": mean(rouge_scores),
        "tier_usage_counts": tier_counts,
        "events": events,
    }


def _pretokenize_docs(
    tokenizer, manifest_rows: list[dict], documents: dict[str, dict], chat_template_kwargs: dict | None = None
) -> dict[str, dict]:
    out = {}
    for row in manifest_rows:
        doc_id = row["id"]
        doc = documents[doc_id]
        q_objs = [doc["questions"][q["id"]] for q in row["questions"]]
        prefixes = {q["answer_prefix"] for q in q_objs}
        prefix = next(iter(prefixes)) if len(prefixes) == 1 else ""
        prepared = prepare_inputs(
            tokenizer, doc["context"], [q["question"] for q in q_objs], prefix, chat_template_kwargs=chat_template_kwargs
        )
        out[doc_id] = {
            "context_ids": prepared["context_ids"],
            "questions_by_id": {
                q_obj["id"]: q_ids for q_obj, q_ids in zip(q_objs, prepared["questions_ids"], strict=True)
            },
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/loogle_shortdep_qa.json"))
    parser.add_argument("--hardware-profile", type=Path, default=Path("profiles/hardware_profile_rtx3070.json"))
    parser.add_argument("--quality-profile", type=Path, default=Path("profiles/quality_profile.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="held_out", choices=["calibration", "held_out"])
    parser.add_argument("--bin-ends", nargs="+", type=int, default=[16384, 32768])
    parser.add_argument("--num-docs", type=int, default=12)
    parser.add_argument("--hot-queries", type=int, default=8)
    parser.add_argument("--warm-queries", type=int, default=4)
    parser.add_argument("--cold-queries", type=int, default=1)
    parser.add_argument("--vram-budget-mib", type=int, default=1536)
    parser.add_argument("--ram-budget-mib", type=int, default=32768)
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--working-set-sweep", nargs="+", type=int, help="Run working-set sweep over doc counts D.")
    parser.add_argument("--estimate-sweep", nargs="+", type=float, help="Run reuse-estimate error sweep (multipliers).")
    parser.add_argument("--vram-sweep", nargs="+", type=int, help="Run VRAM budget sweep (MiB).")
    parser.add_argument("--skip-main", action="store_true", help="Skip main_comparison (useful when running sweeps separately).")
    parser.add_argument("--skip-gpu-check", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/live_traces"))
    args = parser.parse_args()

    config = read_config(args.config)
    manifest = read_json(args.manifest)
    hardware = read_json(args.hardware_profile)
    quality = read_json(args.quality_profile)
    documents = load_loogle_documents(config["dataset"])

    rows = select_manifest_documents(manifest, split=args.split, bin_ends=args.bin_ends, min_questions=4)
    max_needed = max([args.num_docs] + (args.working_set_sweep or []))
    if len(rows) < max_needed:
        raise ValueError(f"Need {max_needed} docs, found {len(rows)} in split='{args.split}'.")

    runner = LLMRunner.from_config(config, args.device, check_gpu_name=not args.skip_gpu_check)
    pretokenized = _pretokenize_docs(
        runner.tokenizer, rows[:max_needed], documents, chat_template_kwargs=config["model"].get("chat_template_kwargs")
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main multi-document comparison across all policies.
    main_trace = build_skewed_multidoc_trace(
        rows[:max_needed],
        num_docs=args.num_docs,
        hot_queries=args.hot_queries,
        warm_queries=args.warm_queries,
        cold_queries=args.cold_queries,
        seed=42,
    )
    if not args.skip_main:
        main_results = []
        print(f"\n=== Main Multi-Doc Trace (D={args.num_docs}, reqs={len(main_trace)}, VRAM={args.vram_budget_mib} MiB) ===")
        for pol in args.policies:
            res = run_trace_for_policy(
                policy_name=pol,
                trace=main_trace,
                pretokenized=pretokenized,
                documents=documents,
                runner=runner,
                hardware=hardware,
                quality=quality,
                config=config,
                vram_budget_mib=args.vram_budget_mib,
                ram_budget_mib=args.ram_budget_mib,
            )
            main_results.append(res)
            print(
                f"policy={pol:18s} total={res['total_latency_s']:6.2f}s mean_ttft={res['mean_ttft_ms']:6.1f}ms "
                f"p95_ttft={res['p95_ttft_ms']:6.1f}ms hit={res['hit_rate']*100:5.1f}% "
                f"vram={res['max_vram_pool_mib']:6.0f}MiB ram={res['max_ram_pool_mib']:6.0f}MiB "
                f"rougeL={res['mean_rouge_l']:.4f}",
                flush=True,
            )
        write_json(args.output_dir / "main_comparison.json", {"config": vars(args) | {"output_dir": str(args.output_dir), "manifest": str(args.manifest), "hardware_profile": str(args.hardware_profile), "quality_profile": str(args.quality_profile)}, "results": main_results})

    # 2. Working-set scalability sweep (D = 2, 4, 8, 12, 16...).
    if args.working_set_sweep:
        sweep_policies = [p for p in ("always_recompute", "vram_fp16_lru", "vram_int8_lru", "uniform_cpu_fp16", "proposed_tiered") if p in args.policies]
        ws_results = []
        print("\n=== Working-Set Scalability Sweep ===")
        for d_count in args.working_set_sweep:
            tr = build_skewed_multidoc_trace(
                rows[:max_needed],
                num_docs=d_count,
                hot_queries=args.hot_queries,
                warm_queries=args.warm_queries,
                cold_queries=args.cold_queries,
                seed=42,
            )
            for pol in sweep_policies:
                try:
                    res = run_trace_for_policy(
                        policy_name=pol,
                        trace=tr,
                        pretokenized=pretokenized,
                        documents=documents,
                        runner=runner,
                        hardware=hardware,
                        quality=quality,
                        config=config,
                        vram_budget_mib=args.vram_budget_mib,
                        ram_budget_mib=args.ram_budget_mib,
                    )
                    ws_results.append({"num_docs": d_count, "status": "ok", **{k: v for k, v in res.items() if k != "events"}})
                    print(
                        f"D={d_count:2d} policy={pol:18s} total={res['total_latency_s']:6.2f}s "
                        f"mean_ttft={res['mean_ttft_ms']:6.1f}ms hit={res['hit_rate']*100:5.1f}%",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError as err:
                    gc.collect()
                    torch.cuda.empty_cache()
                    ws_results.append({"num_docs": d_count, "policy": pol, "status": "oom", "reason": str(err)})
                    print(f"D={d_count:2d} policy={pol:18s} OOM", flush=True)
            write_json(args.output_dir / "working_set_sweep.json", {"vram_budget_mib": args.vram_budget_mib, "results": ws_results})

    # 3. Reuse-estimate sensitivity sweep (Q_hat = mult * Q_actual).
    if args.estimate_sweep:
        est_results = []
        print("\n=== Reuse-Estimate Noise Sensitivity Sweep ===")
        for mult in args.estimate_sweep:
            tr = build_skewed_multidoc_trace(
                rows[:max_needed],
                num_docs=args.num_docs,
                hot_queries=args.hot_queries,
                warm_queries=args.warm_queries,
                cold_queries=args.cold_queries,
                estimate_multiplier=mult,
                seed=42,
            )
            res = run_trace_for_policy(
                policy_name="proposed_tiered",
                trace=tr,
                pretokenized=pretokenized,
                documents=documents,
                runner=runner,
                hardware=hardware,
                quality=quality,
                config=config,
                vram_budget_mib=args.vram_budget_mib,
                ram_budget_mib=args.ram_budget_mib,
            )
            est_results.append({"estimate_multiplier": mult, **{k: v for k, v in res.items() if k != "events"}})
            print(f"mult={mult:4.2f}x total={res['total_latency_s']:6.2f}s mean_ttft={res['mean_ttft_ms']:6.1f}ms", flush=True)
        write_json(args.output_dir / "estimate_sensitivity.json", {"results": est_results})

    # 4. VRAM budget sensitivity sweep.
    if args.vram_sweep:
        vram_results = []
        print("\n=== VRAM Budget Sensitivity Sweep ===")
        for budget in args.vram_sweep:
            for pol in ("vram_fp16_lru", "vram_int8_lru", "proposed_tiered"):
                try:
                    res = run_trace_for_policy(
                        policy_name=pol,
                        trace=main_trace,
                        pretokenized=pretokenized,
                        documents=documents,
                        runner=runner,
                        hardware=hardware,
                        quality=quality,
                        config=config,
                        vram_budget_mib=budget,
                        ram_budget_mib=args.ram_budget_mib,
                    )
                    vram_results.append({"vram_budget_mib": budget, "status": "ok", **{k: v for k, v in res.items() if k != "events"}})
                    print(f"VRAM={budget:4d}MiB policy={pol:16s} total={res['total_latency_s']:6.2f}s mean_ttft={res['mean_ttft_ms']:6.1f}ms", flush=True)
                except torch.cuda.OutOfMemoryError as err:
                    gc.collect()
                    torch.cuda.empty_cache()
                    vram_results.append({"vram_budget_mib": budget, "policy": pol, "status": "oom", "reason": str(err)})
                    print(f"VRAM={budget:4d}MiB policy={pol:16s} OOM", flush=True)
        write_json(args.output_dir / "vram_budget_sweep.json", {"results": vram_results})


if __name__ == "__main__":
    main()
