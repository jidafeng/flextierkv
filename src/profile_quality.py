"""Paired LooGLE calibration quality profiling for FP16, INT8, and INT4 KV precision."""

from __future__ import annotations

import argparse
import gc
import random
from pathlib import Path

import torch

from src.kv_codecs import encode_cache, materialize_cache
from src.llm_runner import LLMRunner, prepare_inputs, read_config
from src.workload import load_loogle_documents, read_json, select_manifest_documents, stable_id, write_json

PRECISION_TO_TIER = {
    "fp16": "vram_fp16",
    "int8": "vram_int8",
    "int4": "vram_int4",
}


def rouge_l_recall(rouge_instance, reference: str, hypothesis: str) -> float:
    """Exact ROUGE-L recall matching KVPress's LooGLE scorer."""
    if not reference.strip() or not hypothesis.strip():
        return 0.0
    try:
        return float(rouge_instance.get_scores(hyps=[hypothesis], refs=[reference])[0]["rouge-l"]["r"])
    except ValueError:
        if not reference.strip(". \n") or not hypothesis.strip(". \n"):
            return 0.0
        raise


def score_predictions(records: list[dict], *, seed: int = 42, resamples: int = 1000, min_documents: int = 5) -> dict:
    """Score paired predictions per (context_bin, precision) with 95% document bootstrap UCB."""
    from rouge import Rouge

    rouge = Rouge()
    for rec in records:
        for pred in rec.get("predictions", []):
            if "rouge-l" not in pred:
                pred["rouge-l"] = rouge_l_recall(rouge, pred["answer"], pred["predicted_answer"])

    groups: dict[tuple[tuple[int, int], str], list[dict]] = {}
    baseline_by_bin: dict[tuple[int, int], dict[str, list[dict]]] = {}
    for rec in records:
        bounds = tuple(rec["context_tokens_bounds"])
        groups.setdefault((bounds, rec["precision"]), []).append(rec)
        if rec["precision"] == "fp16" and rec["status"] == "ok":
            baseline_by_bin.setdefault(bounds, {})[rec["id"]] = rec["predictions"]

    entries: list[dict] = []
    for (bounds, precision), group in sorted(groups.items()):
        baseline = baseline_by_bin.get(bounds, {})
        pairs: list[tuple[float, float, int]] = []
        for rec in group:
            if rec["status"] != "ok" or rec["id"] not in baseline:
                continue
            ref_scores = {p["id"]: p["rouge-l"] for p in baseline[rec["id"]]}
            cand_scores = {p["id"]: p["rouge-l"] for p in rec["predictions"]}
            if ref_scores.keys() == cand_scores.keys():
                pairs.append((sum(ref_scores.values()), sum(cand_scores.values()), len(cand_scores)))

        total_q = sum(p[2] for p in pairs)
        entry: dict = {
            "context_tokens_bounds": list(bounds),
            "precision": precision,
            "documents": len(pairs),
            "questions": total_q,
            "target_documents": len(group),
            "status": "failed" if len(pairs) < len(group) else "provisional",
        }
        if total_q > 0:
            base_mean = sum(p[0] for p in pairs) / total_q
            cand_mean = sum(p[1] for p in pairs) / total_q
            entry["baseline_score"] = base_mean
            entry["compressed_score"] = cand_mean
            entry["loss"] = base_mean - cand_mean
        if total_q > 0 and len(pairs) >= min_documents and len(pairs) == len(group):
            rng = random.Random(seed)
            samples = []
            for _ in range(resamples):
                sample = rng.choices(pairs, k=len(pairs))
                samples.append(sum(a - b for a, b, _ in sample) / sum(n for _, _, n in sample))
            samples.sort()
            entry["status"] = "ok"
            entry["loss_upper"] = samples[int(0.95 * (resamples - 1))]
        entries.append(entry)

    return {"metric": "rouge-l recall", "entries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/loogle_shortdep_qa.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precisions", nargs="+", default=["fp16", "int8", "int4"], choices=["fp16", "int8", "int4"])
    parser.add_argument("--docs-per-bin", type=int, default=20)
    parser.add_argument("--questions-per-document", type=int, default=8)
    parser.add_argument("--bin-ends", nargs="+", type=int, default=[16384, 32768])
    parser.add_argument("--skip-gpu-check", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=Path("results/quality_calibration"))
    parser.add_argument("--profile", type=Path, default=Path("profiles/quality_profile.json"))
    args = parser.parse_args()

    if "fp16" not in args.precisions:
        raise ValueError("Precision list must include 'fp16' baseline.")

    config = read_config(args.config)
    manifest = read_json(args.manifest)
    documents = load_loogle_documents(config["dataset"])
    rows = select_manifest_documents(
        manifest, split="calibration", docs_per_bin=args.docs_per_bin, bin_ends=args.bin_ends
    )
    if not rows:
        raise ValueError("No calibration documents matched the requested bins.")

    runner = LLMRunner.from_config(config, args.device, check_gpu_name=not args.skip_gpu_check)
    fp = runner.environment_fingerprint(config)
    max_new_tokens = int(config["model"]["max_new_tokens"])
    int4_g = int(config["tiers"]["int4_group_size"])

    pred_dir = args.run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []

    for doc_idx, row in enumerate(rows, start=1):
        doc_id = row["id"]
        doc = documents[doc_id]
        questions = [doc["questions"][q["id"]] for q in row["questions"]]
        if 0 < args.questions_per_document < len(questions):
            rng = random.Random(f"{config['dataset']['seed']}:{doc_id}")
            questions = rng.sample(questions, args.questions_per_document)

        needed = [p for p in args.precisions if not (pred_dir / f"{doc_id}-{p}.json").exists()]
        if needed:
            prefixes = {q["answer_prefix"] for q in questions}
            if len(prefixes) != 1:
                raise ValueError(f"Document {doc_id} has multiple answer prefixes.")
            inputs = prepare_inputs(
                runner.tokenizer,
                doc["context"],
                [q["question"] for q in questions],
                prefixes.pop(),
                chat_template_kwargs=config["model"].get("chat_template_kwargs"),
            )
            ctx_ids = inputs["context_ids"]
            ctx_len = int(ctx_ids.shape[1])

            gc.collect()
            if runner.device.type == "cuda":
                torch.cuda.empty_cache()

            # Prefill the document ONCE in FP16, then test FP16 / INT8 / INT4 from the same KV cache!
            base_cache, _ = runner.prefill(ctx_ids)
            stored_by_prec = {}
            for prec in needed:
                stored_by_prec[prec] = encode_cache(
                    base_cache,
                    PRECISION_TO_TIER[prec],
                    int4_group_size=int4_g,
                    use_pinned=False,
                    use_pipeline=False,
                )
            del base_cache
            if runner.device.type == "cuda":
                torch.cuda.empty_cache()

            for prec in needed:
                stored = stored_by_prec[prec]
                preds = []
                for q_meta, q_ids in zip(questions, inputs["questions_ids"], strict=True):
                    live = materialize_cache(stored, device=runner.device, use_pipeline=False)
                    timing = runner.generate_answer(q_ids, live, context_length=ctx_len, max_new_tokens=max_new_tokens)
                    del live
                    preds.append(
                        {
                            **q_meta,
                            "predicted_answer": timing.answer,
                            "question_tokens": timing.question_tokens,
                            "output_tokens": timing.output_tokens,
                        }
                    )
                rec = {
                    "id": doc_id,
                    "precision": prec,
                    "context_tokens": row["context_tokens"],
                    "context_tokens_bounds": row["context_tokens_bounds"],
                    "status": "ok",
                    "predictions": preds,
                }
                write_json(pred_dir / f"{doc_id}-{prec}.json", rec)
                print(f"[{doc_idx}/{len(rows)}] doc={doc_id[:10]} N={ctx_len} prec={prec} ok", flush=True)
            del stored_by_prec

        for prec in args.precisions:
            all_records.append(read_json(pred_dir / f"{doc_id}-{prec}.json"))

    scored = score_predictions(all_records, seed=int(config["dataset"]["seed"]))
    profile = {
        "status": "measured",
        "fingerprint": fp,
        "dataset": config["dataset"],
        "manifest_sha256": stable_id(args.manifest.read_text()),
        "metric": scored["metric"],
        "entries": scored["entries"],
    }
    write_json(args.profile, profile)
    write_json(args.run_dir / "scored_predictions.json", all_records)
    print("\n=== Quality Profile Summary ===")
    for e in scored["entries"]:
        print(
            f"bin={e['context_tokens_bounds']} prec={e['precision']:4s} "
            f"base={e.get('baseline_score', 0):.4f} cand={e.get('compressed_score', 0):.4f} "
            f"loss={e.get('loss', 0):+.4f} ucb95={e.get('loss_upper', 0):+.4f} status={e['status']}"
        )


if __name__ == "__main__":
    main()
