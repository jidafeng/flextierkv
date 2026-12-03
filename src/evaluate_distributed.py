"""Coordinator benchmarking 10 Gbps peer KV fetch and 1-GPU vs. 2-GPU distributed serving."""

from __future__ import annotations

import argparse
import queue
import threading
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.kv_net import deserialize_stored_cache, rpc_call
from src.llm_runner import read_config
from src.workload import (
    TraceItem,
    build_skewed_multidoc_trace,
    read_json,
    select_manifest_documents,
    write_json,
)


def _parse_addr(addr: str) -> tuple[str, int]:
    host, port = addr.rsplit(":", 1)
    return host, int(port)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(round(p * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[idx]


def benchmark_network_fetch(
    worker_addr: tuple[str, int],
    hardware_profile: dict,
    *,
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768),
    precisions: tuple[str, ...] = ("fp16", "int8", "int4"),
    repeats: int = 3,
) -> dict:
    """Measure 10 Gbps TCP KV-cache fetch latency from a remote peer and combine with local activation."""
    host, port = worker_addr
    entries: list[dict] = []
    hw_lookup = {
        (e["context_tokens"], e["tier"]): e
        for e in hardware_profile.get("entries", [])
        if e.get("status") == "ok"
    }

    print(f"\n=== 10 Gbps Remote KV Fetch Benchmark (from {host}:{port}) ===")
    for ctx_len in lengths:
        for prec in precisions:
            net_trials_ms = []
            payload_bytes = 0
            for idx in range(repeats + 1):  # trial 0 = warmup
                t0 = perf_counter()
                hdr, payloads = rpc_call(host, port, {"cmd": "BENCH_FETCH", "context_tokens": ctx_len, "precision": prec})
                elapsed_ms = (perf_counter() - t0) * 1000.0
                if hdr.get("status") != "ok":
                    raise RuntimeError(f"BENCH_FETCH failed: {hdr}")
                stored = deserialize_stored_cache(hdr["kv_meta"], payloads, use_pinned=False)
                total_ms = (perf_counter() - t0) * 1000.0
                payload_bytes = sum(len(p) for p in payloads)
                del stored
                if idx > 0:
                    net_trials_ms.append(total_ms)

            med_net_ms = median(net_trials_ms)
            gbps = (payload_bytes * 8.0) / (med_net_ms * 1e-3) / 1e9
            # Match local activation + question_first_ms from hardware_profile_rtx3070.json.
            local_tier = {"fp16": "cpu_fp16", "int8": "cpu_int8", "int4": "vram_int4"}[prec]
            hw = hw_lookup.get((ctx_len, local_tier), {})
            local_mat_ms = hw.get("reload_ms", 0.0) if prec != "fp16" else hw.get("question_first_ms", 0.0) * 0.0
            # Note: for cpu_fp16, reload_ms in hardware_profile is CPU->GPU PCIe DMA;
            # remote fetch already lands in CPU RAM, so local cost is H2D copy + first token.
            h2d_plus_dequant_ms = hw.get("reload_ms", 0.0)
            q_first_ms = hw.get("question_first_ms", 0.0)
            remote_hit_ttft_ms = med_net_ms + h2d_plus_dequant_ms + q_first_ms

            entry = {
                "context_tokens": ctx_len,
                "precision": prec,
                "payload_bytes": payload_bytes,
                "net_fetch_ms": med_net_ms,
                "net_fetch_trials_ms": net_trials_ms,
                "throughput_gbps": gbps,
                "local_h2d_dequant_ms": h2d_plus_dequant_ms,
                "question_first_ms": q_first_ms,
                "remote_hit_ttft_ms": remote_hit_ttft_ms,
            }
            entries.append(entry)
            print(
                f"N={ctx_len:5d} prec={prec:4s} bytes={payload_bytes/1024**2:6.1f}MiB "
                f"net={med_net_ms:6.1f}ms ({gbps:4.2f} Gbps) remote_hit_ttft={remote_hit_ttft_ms:6.1f}ms",
                flush=True,
            )
    return {"peer": f"{host}:{port}", "entries": entries}


def _assign_affinity_homes(trace: list[TraceItem], num_workers: int = 2) -> dict[str, int]:
    """Balance total expected reuse across workers by assigning each doc_id a home replica."""
    doc_weights: dict[str, float] = {}
    for item in trace:
        doc_weights[item.doc_id] = max(doc_weights.get(item.doc_id, 0.0), float(item.expected_doc_requests))
    loads = [0.0] * num_workers
    homes: dict[str, int] = {}
    for doc_id, weight in sorted(doc_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        w = min(range(num_workers), key=lambda i: (loads[i], i))
        homes[doc_id] = w
        loads[w] += weight
    return homes


def run_distributed_mode(
    mode: str,
    *,
    trace: list[TraceItem],
    workers: list[tuple[str, int]],
    vram_budget_mib: int,
    ram_budget_mib: int,
) -> dict:
    """Execute `trace` across 1 or 2 workers in parallel via per-worker dispatcher threads."""
    active_workers = workers[:1] if mode == "1gpu_tiered" else workers
    for host, port in active_workers:
        hdr, _ = rpc_call(
            host,
            port,
            {
                "cmd": "RESET_POOL",
                "policy": "proposed_tiered",
                "vram_budget_mib": vram_budget_mib,
                "ram_budget_mib": ram_budget_mib,
            },
        )
        if hdr.get("status") != "ok":
            raise RuntimeError(f"RESET_POOL failed on {host}:{port}: {hdr}")

    affinity_homes = _assign_affinity_homes(trace, len(active_workers)) if mode == "2gpu_affinity_tiered" else {}
    use_peer = mode in ("2gpu_rr_peer_int8", "2gpu_affinity_tiered")

    queues: list[queue.Queue] = [queue.Queue() for _ in active_workers]
    results: list[dict | None] = [None] * len(trace)
    errors: list[Exception] = []

    for idx, item in enumerate(trace):
        if mode == "1gpu_tiered":
            w_idx = 0
        elif mode in ("2gpu_rr_no_share", "2gpu_rr_peer_int8"):
            w_idx = idx % len(active_workers)
        elif mode == "2gpu_affinity_tiered":
            w_idx = affinity_homes[item.doc_id]
        else:
            raise ValueError(f"Unknown distributed mode: {mode}")

        peer_addr = None
        if use_peer and len(active_workers) > 1:
            p_host, p_port = active_workers[1 - w_idx]
            peer_addr = [p_host, p_port]

        queues[w_idx].put((idx, item, peer_addr))

    for q in queues:
        q.put(None)

    def worker_loop(w_idx: int) -> None:
        host, port = active_workers[w_idx]
        while True:
            job = queues[w_idx].get()
            if job is None:
                break
            idx, item, peer_addr = job
            try:
                resp, _ = rpc_call(
                    host,
                    port,
                    {
                        "cmd": "SERVE",
                        "doc_id": item.doc_id,
                        "question_id": item.question_id,
                        "expected_doc_requests": item.expected_doc_requests,
                        "peer": peer_addr,
                        "peer_precision": "int8",
                    },
                )
                if resp.get("status") != "ok":
                    raise RuntimeError(f"SERVE error from {host}:{port}: {resp}")
                ev = resp["event"]
                ev["worker"] = w_idx
                ev["popularity_tier"] = item.popularity_tier
                results[idx] = ev
            except Exception as err:
                errors.append(err)
                break

    threads = [threading.Thread(target=worker_loop, args=(i,)) for i in range(len(active_workers))]
    t_wall0 = perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_time_s = perf_counter() - t_wall0

    if errors:
        raise errors[0]

    events = [r for r in results if r is not None]
    ttfts = [e["ttft_ms"] for e in events]
    local_hits = sum(1 for e in events if e["hit"] and not e.get("remote_hit"))
    remote_hits = sum(1 for e in events if e.get("remote_hit"))
    prefills = sum(1 for e in events if e["prefill_ms"] > 0)
    remote_mib = sum(e.get("remote_bytes", 0) for e in events) / 1024**2

    pool_stats = []
    for host, port in active_workers:
        st, _ = rpc_call(host, port, {"cmd": "POOL_STATS"})
        pool_stats.append(st)

    return {
        "mode": mode,
        "num_gpus": len(active_workers),
        "requests": len(events),
        "wall_time_s": wall_time_s,
        "throughput_req_per_s": len(events) / max(wall_time_s, 1e-6),
        "mean_ttft_ms": mean(ttfts),
        "median_ttft_ms": median(ttfts),
        "p95_ttft_ms": _percentile(ttfts, 0.95),
        "local_hits": local_hits,
        "remote_hits": remote_hits,
        "prefill_count": prefills,
        "hit_rate": (local_hits + remote_hits) / max(len(events), 1),
        "total_remote_mib": remote_mib,
        "mean_rouge_l": mean(e["rouge_l"] for e in events),
        "pool_stats": pool_stats,
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/loogle_shortdep_qa.json"))
    parser.add_argument("--hardware-profile", type=Path, default=Path("profiles/hardware_profile_rtx3070.json"))
    parser.add_argument("--worker0", default="129.97.92.169:29510")
    parser.add_argument("--worker1", default="129.97.92.170:29510")
    parser.add_argument("--num-docs", type=int, default=16)
    parser.add_argument("--max-docs", type=int, default=24)
    parser.add_argument("--hot-queries", type=int, default=8)
    parser.add_argument("--warm-queries", type=int, default=4)
    parser.add_argument("--cold-queries", type=int, default=1)
    parser.add_argument("--vram-budget-mib", type=int, default=1536)
    parser.add_argument("--ram-budget-mib", type=int, default=32768)
    parser.add_argument("--bench-net", action="store_true")
    parser.add_argument("--bench-serve", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/distributed"))
    args = parser.parse_args()

    if not args.bench_net and not args.bench_serve:
        args.bench_net = True
        args.bench_serve = True

    w0 = _parse_addr(args.worker0)
    w1 = _parse_addr(args.worker1)
    for label, (host, port) in (("worker0", w0), ("worker1", w1)):
        pong, _ = rpc_call(host, port, {"cmd": "PING"})
        if pong.get("status") != "ok":
            raise RuntimeError(f"{label} PING failed: {pong}")
        print(f"Connected {label}: {pong['host']} ({pong['gpu']}) at {host}:{port}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hardware = read_json(args.hardware_profile)

    if args.bench_net:
        net_profile = benchmark_network_fetch(w1, hardware)
        write_json(args.output_dir / "remote_profile.json", net_profile)
        print(f"Saved {args.output_dir / 'remote_profile.json'}")

    if args.bench_serve:
        manifest = read_json(args.manifest)
        rows = select_manifest_documents(manifest, split="held_out", bin_ends=[16384, 32768], min_questions=4)[: args.max_docs]
        trace = build_skewed_multidoc_trace(
            rows,
            num_docs=args.num_docs,
            hot_queries=args.hot_queries,
            warm_queries=args.warm_queries,
            cold_queries=args.cold_queries,
            seed=42,
        )
        modes = ["1gpu_tiered", "2gpu_rr_no_share", "2gpu_rr_peer_int8", "2gpu_affinity_tiered"]
        results = []
        base_thr = None
        print(f"\n=== Distributed 1-GPU vs 2-GPU Serving (D={args.num_docs}, reqs={len(trace)}) ===")
        for mode in modes:
            res = run_distributed_mode(
                mode,
                trace=trace,
                workers=[w0, w1],
                vram_budget_mib=args.vram_budget_mib,
                ram_budget_mib=args.ram_budget_mib,
            )
            if base_thr is None:
                base_thr = res["throughput_req_per_s"]
            res["speedup_vs_1gpu"] = res["throughput_req_per_s"] / base_thr
            results.append(res)
            print(
                f"mode={mode:20s} wall={res['wall_time_s']:5.2f}s thr={res['throughput_req_per_s']:4.2f} req/s "
                f"({res['speedup_vs_1gpu']:.2f}x) mean_ttft={res['mean_ttft_ms']:6.1f}ms "
                f"p95={res['p95_ttft_ms']:6.1f}ms local_hits={res['local_hits']} remote_hits={res['remote_hits']} "
                f"prefills={res['prefill_count']} net={res['total_remote_mib']:6.0f}MiB rougeL={res['mean_rouge_l']:.4f}",
                flush=True,
            )
        write_json(
            args.output_dir / "distributed_comparison.json",
            {
                "num_docs": args.num_docs,
                "vram_budget_mib": args.vram_budget_mib,
                "ram_budget_mib": args.ram_budget_mib,
                "results": results,
            },
        )
        print(f"Saved {args.output_dir / 'distributed_comparison.json'}")


if __name__ == "__main__":
    main()
