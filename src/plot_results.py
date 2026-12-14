"""Generate figures from hardware, quality, and live multi-doc trace profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.workload import read_json


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def plot_quality_vs_memory(quality_path: Path, lossy_baseline_quality_path: Path | None, out_dir: Path):
    q = read_json(quality_path)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))

    # Plot lossy token compaction baseline (MergingPress/Knorm) if available.
    if lossy_baseline_quality_path and lossy_baseline_quality_path.exists():
        baseline = read_json(lossy_baseline_quality_path)
        for bounds, marker, label in (
            ([8192, 16384], "o", "Lossy MergingPress/Knorm (8K–16K)"),
            ([16384, 32768], "s", "Lossy MergingPress/Knorm (16K–32K)"),
        ):
            pts = [e for e in baseline["entries"] if e["context_tokens_bounds"] == bounds and e["status"] == "ok"]
            pts.sort(key=lambda e: e["ratio"])
            mem_pct = [(1.0 - e["ratio"]) * 100.0 for e in pts]
            loss_pts = [e["loss_upper"] * 100.0 for e in pts]
            ax.plot(mem_pct, loss_pts, f"--{marker}", label=label, alpha=0.85)

    # Plot FP16 / INT8 / INT4 KV precision points.
    prec_mem = {"fp16": 100.0, "int8": 51.6, "int4": 31.3}
    for bounds, marker, label in (
        ([8192, 16384], "^", "KV Quantization FP16/INT8/INT4 (8K–16K)"),
        ([16384, 32768], "D", "KV Quantization FP16/INT8/INT4 (16K–32K)"),
    ):
        pts = [e for e in q["entries"] if e["context_tokens_bounds"] == bounds and e["status"] == "ok"]
        if not pts:
            continue
        pts.sort(key=lambda e: -prec_mem[e["precision"]])
        mem_pct = [prec_mem[e["precision"]] for e in pts]
        loss_pts = [e["loss_upper"] * 100.0 for e in pts]
        ax.plot(mem_pct, loss_pts, f"-{marker}", linewidth=2.0, markersize=7, label=label)
        for e, x, y in zip(pts, mem_pct, loss_pts, strict=True):
            if bounds == [16384, 32768]:
                ax.annotate(e["precision"].upper(), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
            elif e["precision"] == "int4":
                ax.annotate("INT4 (blocked)", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#15803d")

    ax.axhline(3.0, color="crimson", linestyle=":", linewidth=1.5, label="Quality loss cap (3.0 pts)")
    ax.invert_xaxis()
    ax.set_xlabel("Persistent KV Cache Size (% of FP16)")
    ax.set_ylabel("95% UCB ROUGE-L Recall Loss (percentage points)")
    ax.set_title("Lossy Token Compaction vs. KV Quantization Quality (LooGLE)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_quality_vs_memory.png")
    plt.close(fig)


def plot_context_scaling(hw_path: Path, out_dir: Path):
    hw = read_json(hw_path)
    entries = [e for e in hw["entries"] if e["status"] == "ok"]
    tiers_order = [
        ("recompute", "Recompute (No Cache)", "o-"),
        ("cpu_fp16", "CPU-RAM FP16 (Pinned)", "s-"),
        ("cpu_int8", "CPU-RAM INT8 (Pipelined)", "^-"),
        ("vram_int8", "VRAM INT8 (2× Cap.)", "D-"),
        ("vram_fp16", "VRAM FP16 (Full)", "v-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for tier, label, fmt in tiers_order:
        pts = sorted([e for e in entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
        if not pts:
            continue
        xs = [p["context_tokens"] / 1024.0 for p in pts]
        ys = [p["hit_ttft_ms"] for p in pts]
        ax1.plot(xs, ys, fmt, linewidth=2.0, label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Context Length (K tokens)")
    ax1.set_ylabel("Cache-Hit TTFT (ms, log scale)")
    ax1.set_title("Context-Length Scaling of Cache-Hit TTFT")
    ax1.legend(loc="upper left")

    # Right panel: Serial vs. CUDA-stream pipelined CPU offload (encode + reload) at 32K.
    serial = [e for e in hw.get("pipeline_ablation_serial", []) if e["status"] == "ok"]
    if serial:
        for tier, label in (("cpu_fp16", "CPU FP16"), ("cpu_int8", "CPU INT8")):
            p_pts = sorted([e for e in entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
            s_pts = sorted([e for e in serial if e["tier"] == tier], key=lambda e: e["context_tokens"])
            if p_pts and s_pts:
                xs = [p["context_tokens"] / 1024.0 for p in p_pts]
                ax2.plot(
                    xs,
                    [s["encode_ms"] + s["reload_ms"] for s in s_pts],
                    "--o",
                    label=f"{label} (Serial)",
                )
                ax2.plot(
                    xs,
                    [p["encode_ms"] + p["reload_ms"] for p in p_pts],
                    "-s",
                    linewidth=2.2,
                    label=f"{label} (CUDA-Stream Pipelined)",
                )
        ax2.set_xlabel("Context Length (K tokens)")
        ax2.set_ylabel("Offload + Reload Round-Trip Latency (ms)")
        ax2.set_title("Serial vs. CUDA-Stream Pipelined Offload + Reload")
        ax2.legend(loc="upper left")
    else:
        for tier, label, fmt in tiers_order:
            if tier == "recompute":
                continue
            pts = sorted([e for e in entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
            if pts:
                xs = [p["context_tokens"] / 1024.0 for p in pts]
                ys = [p["reload_ms"] for p in pts]
                ax2.plot(xs, ys, fmt, linewidth=2.0, label=label)
        ax2.set_xlabel("Context Length (K tokens)")
        ax2.set_ylabel("Cache Reload / Activation Latency (ms)")
        ax2.set_title("Reload Overhead Across Context Lengths")
        ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_context_scaling.png")
    plt.close(fig)


def plot_trace_results(trace_dir: Path, out_dir: Path):
    main_path = trace_dir / "main_comparison.json"
    if main_path.exists():
        data = read_json(main_path)["results"]
        labels = [r["policy"] for r in data]
        prefill = [r["total_prefill_s"] for r in data]
        transfer = [r["total_encode_s"] + r["total_reload_s"] + r["total_demotion_s"] for r in data]
        decode = [r["total_answer_s"] for r in data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
        x = range(len(labels))
        ax1.bar(x, prefill, label="Prefill")
        ax1.bar(x, transfer, bottom=prefill, label="Quant + PCIe Offload/Reload")
        bottom2 = [a + b for a, b in zip(prefill, transfer, strict=True)]
        ax1.bar(x, decode, bottom=bottom2, label="Question + Decode")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(labels, rotation=28, ha="right")
        ax1.set_ylabel("Total Serving Time (s)")
        ax1.set_title("End-to-End Multi-Doc Serving Latency Breakdown")
        ax1.legend()

        ax2.bar(x, [r["mean_ttft_ms"] for r in data], width=0.4, label="Mean TTFT", align="edge")
        ax2.bar([i - 0.4 for i in x], [r["p95_ttft_ms"] for r in data], width=0.4, label="P95 TTFT", align="edge")
        ax2.set_xticks(list(x))
        ax2.set_xticklabels(labels, rotation=28, ha="right")
        ax2.set_ylabel("TTFT (ms)")
        ax2.set_title("Mean and P95 TTFT Across Policies")
        ax2.legend()

        fig.tight_layout()
        fig.savefig(out_dir / "fig3_policy_comparison.png")
        plt.close(fig)

    ws_path = trace_dir / "working_set_sweep.json"
    if ws_path.exists():
        ws = [r for r in read_json(ws_path)["results"] if r.get("status", "ok") == "ok"]
        policies_order = [
            ("always_recompute", "Always Recompute"),
            ("vram_fp16_lru", "VRAM FP16 (LRU)"),
            ("vram_int8_lru", "VRAM INT8 (LRU)"),
            ("uniform_cpu_fp16", "Uniform CPU FP16"),
            ("proposed_tiered", "Proposed Tiered (Ours)"),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
        for pol, label in policies_order:
            pts = sorted([r for r in ws if r["policy"] == pol], key=lambda r: r["num_docs"])
            if not pts:
                continue
            lw = 2.6 if pol == "proposed_tiered" else 1.8
            xs = [p["num_docs"] for p in pts]
            ax1.plot(xs, [p["mean_ttft_ms"] for p in pts], "-o", linewidth=lw, label=label)
            ax2.plot(xs, [p["total_latency_s"] for p in pts], "-s", linewidth=lw, label=label)
        ax1.set_xlabel("Concurrent Active Long Documents (D)")
        ax1.set_ylabel("Mean TTFT (ms)")
        ax1.set_title("Working-Set Scalability: Mean TTFT vs. Active Docs")
        ax1.legend()
        ax2.set_xlabel("Concurrent Active Long Documents (D)")
        ax2.set_ylabel("Total Serving Latency (s)")
        ax2.set_title("Working-Set Scalability: Total Latency vs. Active Docs")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_working_set_scalability.png")
        plt.close(fig)

    vram_path = trace_dir / "vram_budget_sweep.json"
    est_path = trace_dir / "estimate_sensitivity.json"
    if vram_path.exists() or est_path.exists():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
        if vram_path.exists():
            vr = read_json(vram_path)["results"]
            oom_budgets = sorted({r["vram_budget_mib"] for r in vr if r.get("status") == "oom"})
            for pol, label in (
                ("vram_fp16_lru", "VRAM FP16 (LRU)"),
                ("vram_int8_lru", "VRAM INT8 (LRU)"),
                ("proposed_tiered", "Proposed Tiered (Ours)"),
            ):
                ok_pts = sorted(
                    [r for r in vr if r["policy"] == pol and r.get("status", "ok") == "ok"],
                    key=lambda r: r["vram_budget_mib"],
                )
                if ok_pts:
                    lw = 2.6 if pol == "proposed_tiered" else 1.8
                    ax1.plot(
                        [p["vram_budget_mib"] for p in ok_pts],
                        [p["mean_ttft_ms"] for p in ok_pts],
                        "-o",
                        linewidth=lw,
                        label=label,
                    )
            if oom_budgets:
                oom_x = oom_budgets[0]
                ax1.axvspan(oom_x - 100, oom_x + 150, color="crimson", alpha=0.12)
                ax1.axvline(oom_x, color="crimson", linestyle="--", linewidth=1.5)
                ax1.text(
                    oom_x - 140,
                    ax1.get_ylim()[1] * 0.72,
                    f"Physical 8 GB\nOOM Wall\n({oom_x} MiB)",
                    color="crimson",
                    fontsize=8.5,
                    fontweight="bold",
                    ha="right",
                )
            ax1.set_xlabel("VRAM Cache Pool Budget (MiB)")
            ax1.set_ylabel("Mean TTFT (ms)")
            ax1.set_title("VRAM Budget Sensitivity (D=12 Docs, 8 GB GPU)")
            ax1.legend()

        if est_path.exists():
            es = sorted(read_json(est_path)["results"], key=lambda r: r["estimate_multiplier"])
            xs = [f"{r['estimate_multiplier']:.1f}×" for r in es]
            ys = [r["total_latency_s"] for r in es]
            bars = ax2.bar(xs, ys, color=["#d97706", "#2563eb", "#16a34a"][: len(xs)], width=0.5)
            for bar, y in zip(bars, ys, strict=True):
                ax2.text(bar.get_x() + bar.get_width() / 2, y + 0.8, f"{y:.1f}s", ha="center", fontsize=9)
            ax2.set_xlabel("Reuse Estimate Multiplier (Q_hat / Q_actual)")
            ax2.set_ylabel("Total Serving Latency (s)")
            ax2.set_title("Sensitivity to Reuse Estimation Error")
            ax2.set_ylim(0, max(ys) * 1.2)

        fig.tight_layout()
        fig.savefig(out_dir / "fig5_sensitivity.png")
        plt.close(fig)


def plot_distributed_results(dist_dir: Path, hw_path: Path, out_dir: Path):
    remote_path = dist_dir / "remote_profile.json"
    comp_path = dist_dir / "distributed_comparison.json"
    if not (remote_path.exists() or comp_path.exists()):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    if remote_path.exists() and hw_path.exists():
        hw_entries = [e for e in read_json(hw_path)["entries"] if e["status"] == "ok"]
        rem_entries = read_json(remote_path)["entries"]

        for tier, label, fmt in (
            ("recompute", "Recompute (No Cache)", "o-"),
            ("cpu_int8", "Local CPU INT8", "^-"),
            ("vram_int8", "Local VRAM INT8", "v-"),
        ):
            pts = sorted([e for e in hw_entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
            if pts:
                ax1.plot([p["context_tokens"] / 1024.0 for p in pts], [p["hit_ttft_ms"] for p in pts], fmt, lw=2.0, label=label)

        for prec, label, fmt in (
            ("fp16", "Remote FP16 (10G Peer)", "s--"),
            ("int8", "Remote INT8 (10G Peer)", "D--"),
            ("int4", "Remote INT4 (10G Peer)", "P--"),
        ):
            pts = sorted([e for e in rem_entries if e["precision"] == prec], key=lambda e: e["context_tokens"])
            if pts:
                ax1.plot([p["context_tokens"] / 1024.0 for p in pts], [p["remote_hit_ttft_ms"] for p in pts], fmt, lw=2.0, label=label)

        ax1.set_yscale("log")
        ax1.set_xlabel("Context Length (K tokens)")
        ax1.set_ylabel("Hit TTFT (ms, log scale)")
        ax1.set_title("10 Gbps Peer KV Fetch vs. Recompute & Local Tiers")
        ax1.legend(loc="upper left", fontsize=8)

    if comp_path.exists():
        res = read_json(comp_path)["results"]
        labels = [
            {"1gpu_tiered": "1-GPU\nTiered", "2gpu_rr_no_share": "2-GPU RR\n(No Share)", "2gpu_rr_peer_int8": "2-GPU RR\n+ 10G INT8", "2gpu_affinity_tiered": "2-GPU Affinity\n+ Tiered"}.get(r["mode"], r["mode"])
            for r in res
        ]
        thrs = [r["throughput_req_per_s"] for r in res]
        ttfts = [r["mean_ttft_ms"] for r in res]
        colors = ["#64748b", "#d97706", "#2563eb", "#16a34a"][: len(res)]
        bars = ax2.bar(labels, thrs, color=colors, width=0.52)
        for bar, thr, ttft, r in zip(bars, thrs, ttfts, res, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                thr + 0.03,
                f"{thr:.2f} req/s\n({r['speedup_vs_1gpu']:.2f}×)\nTTFT {ttft:.0f}ms",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax2.set_ylabel("Cluster Throughput (requests / s)")
        ax2.set_title("1-GPU vs. 2-GPU Multi-Replica Scaling (D=16 Docs)")
        ax2.set_ylim(0, max(thrs) * 1.32)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_distributed_scaling.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-profile", type=Path, default=Path("profiles/hardware_profile_rtx3070.json"))
    parser.add_argument("--quality-profile", type=Path, default=Path("profiles/quality_profile.json"))
    parser.add_argument(
        "--lossy-baseline-quality",
        dest="lossy_baseline_quality",
        type=Path,
        default=Path("profiles/baseline_kvpress_merging_knorm_quality.json"),
    )
    parser.add_argument("--trace-dir", type=Path, default=Path("results/live_traces"))
    parser.add_argument("--dist-dir", type=Path, default=Path("results/distributed"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    _style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.quality_profile.exists():
        plot_quality_vs_memory(args.quality_profile, args.lossy_baseline_quality, args.out_dir)
    if args.hardware_profile.exists():
        plot_context_scaling(args.hardware_profile, args.out_dir)
    if args.trace_dir.exists():
        plot_trace_results(args.trace_dir, args.out_dir)
    if args.dist_dir.exists():
        plot_distributed_results(args.dist_dir, args.hardware_profile, args.out_dir)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
