"""Generate IEEE-ready figures for the decoupled 96 GB Blackwell (Qwen3-8B) scale-up study."""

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


def plot_blackwell_context_and_pipeline(hw_path: Path, out_dir: Path):
    hw = read_json(hw_path)
    entries = [e for e in hw["entries"] if e["status"] == "ok"]
    serial = [e for e in hw.get("pipeline_ablation_serial", []) if e["status"] == "ok"]

    tiers_order = [
        ("recompute", "Recompute (No Cache)", "o-", "#1f77b4"),
        ("cpu_fp16", "CPU-RAM BF16 (Pinned)", "s-", "#ff7f0e"),
        ("cpu_int8", "CPU-RAM INT8 (Pipelined)", "^-", "#2ca02c"),
        ("vram_int8", "VRAM INT8 (2× Cap.)", "D-", "#d62728"),
        ("vram_fp16", "VRAM BF16 (Full)", "v-", "#9467bd"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    for tier, label, fmt, color in tiers_order:
        pts = sorted([e for e in entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
        if not pts:
            continue
        xs = [p["context_tokens"] / 1024.0 for p in pts]
        ys = [p["hit_ttft_ms"] for p in pts]
        ax1.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=label)

    # Annotate 64K speedup callout cleanly.
    ax1.annotate(
        "64K (9.0 GiB KV):\n10.9 s vs. 257–371 ms\n(29×–42× faster)",
        xy=(64, 371),
        xytext=(30, 1400),
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": "#94a3b8"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
    )
    ax1.set_yscale("log")
    ax1.set_xticks([4, 8, 16, 32, 64])
    ax1.set_xlabel("Context Length (K tokens)")
    ax1.set_ylabel("Cache-Hit TTFT (ms, log scale)")
    ax1.set_title("Blackwell 96 GB (Qwen3-8B): 4K–64K Hit TTFT")
    ax1.legend(loc="upper left")

    # Right panel: Serial vs. CUDA-stream pipelined offload (encode) latency 4K–64K.
    for tier, label, color in (
        ("cpu_fp16", "CPU BF16", "#ff7f0e"),
        ("cpu_int8", "CPU INT8", "#2ca02c"),
    ):
        p_pts = sorted([e for e in entries if e["tier"] == tier], key=lambda e: e["context_tokens"])
        s_pts = sorted([e for e in serial if e["tier"] == tier], key=lambda e: e["context_tokens"])
        if p_pts and s_pts:
            xs = [p["context_tokens"] / 1024.0 for p in p_pts]
            ax2.plot(
                xs,
                [s["encode_ms"] for s in s_pts],
                "--o",
                color=color,
                alpha=0.75,
                linewidth=1.8,
                label=f"{label} Offload (Serial)",
            )
            ax2.plot(
                xs,
                [p["encode_ms"] for p in p_pts],
                "-s",
                color=color,
                linewidth=2.2,
                label=f"{label} Offload (Pipelined)",
            )

    ax2.annotate(
        "1.58× faster @ 64K\n(225.5 → 142.6 ms;\nbeats raw BF16!)",
        xy=(64, 142.6),
        xytext=(34, 34),
        fontsize=8.2,
        color="#15803d",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fdf4", "ec": "#86efac"},
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.0},
    )
    ax2.set_xticks([4, 8, 16, 32, 64])
    ax2.set_xlabel("Context Length (K tokens)")
    ax2.set_ylabel("GPU→CPU Offload Latency (ms)")
    ax2.set_title("Dual CUDA-Stream Pipelining Ablation (4K–64K)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_blackwell_context_scaling.png")
    plt.close(fig)


def plot_blackwell_multidoc_and_vram(trace_dir: Path, out_dir: Path):
    ws = read_json(trace_dir / "working_set_sweep.json")
    vram_sw = read_json(trace_dir / "vram_budget_sweep.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Left panel: Working-set scalability (D = 2..16 at 12 GiB VRAM).
    ws_policies = [
        ("always_recompute", "Always Recompute", "o--", "#1f77b4"),
        ("vram_fp16_lru", "VRAM BF16 LRU", "s-", "#ff7f0e"),
        ("vram_int8_lru", "VRAM INT8 LRU", "^-", "#2ca02c"),
        ("uniform_cpu_fp16", "Uniform CPU BF16 (40 GiB RAM)", "d:", "#9467bd"),
        ("proposed_tiered", "Proposed Tiered (Ours, 0 GiB RAM @ D=16)", "D-", "#d62728"),
    ]
    for pol, label, fmt, color in ws_policies:
        pts = sorted(
            [r for r in ws["results"] if r["policy"] == pol and r["status"] == "ok"],
            key=lambda r: r["num_docs"],
        )
        if not pts:
            continue
        xs = [p["num_docs"] for p in pts]
        ys = [p["mean_ttft_ms"] for p in pts]
        lw = 2.4 if pol == "proposed_tiered" else 1.8
        ax1.plot(xs, ys, fmt, color=color, linewidth=lw, markersize=6, label=label)

    ax1.annotate(
        "BF16 VRAM cliff\n(D=8: 54%→40% hits)",
        xy=(12, 1178.7),
        xytext=(7.2, 1460),
        fontsize=8.0,
        color="#c2410c",
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 1.0},
    )
    ax1.annotate(
        "INT8 cliff\n(58% hits)",
        xy=(16, 863.5),
        xytext=(12.2, 975),
        fontsize=8.0,
        color="#15803d",
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.0},
    )
    ax1.set_xticks([2, 4, 8, 12, 16])
    ax1.set_ylim(380, 3300)
    ax1.set_xlabel("Concurrent Active Documents (D)")
    ax1.set_ylabel("Mean TTFT (ms)")
    ax1.set_title("Qwen3-8B Working-Set Scaling (12 GiB VRAM Pool)")
    ax1.legend(loc="upper right", fontsize=7.6)

    # Right panel: VRAM budget sensitivity (8–32 GiB at D = 16).
    vram_policies = [
        ("vram_fp16_lru", "VRAM BF16 LRU", "s-", "#ff7f0e"),
        ("vram_int8_lru", "VRAM INT8 LRU", "^-", "#2ca02c"),
        ("proposed_tiered", "Proposed Tiered (Ours)", "D-", "#d62728"),
    ]
    for pol, label, fmt, color in vram_policies:
        pts = sorted(
            [r for r in vram_sw["results"] if r["policy"] == pol and r["status"] == "ok"],
            key=lambda r: r["vram_budget_mib"],
        )
        if not pts:
            continue
        xs = [p["vram_budget_mib"] / 1024.0 for p in pts]
        ys = [p["mean_ttft_ms"] for p in pts]
        lw = 2.4 if pol == "proposed_tiered" else 1.9
        ax2.plot(xs, ys, fmt, color=color, linewidth=lw, markersize=6, label=label)

    ax2.annotate(
        "8 GiB Proposed (719 ms)\nbeats 24 GiB BF16 LRU (811 ms)\nusing only 1.1 GiB Host RAM",
        xy=(8, 718.9),
        xytext=(19.8, 995),
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": "#fca5a5"},
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.0},
    )
    ax2.set_xticks([8, 12, 16, 24, 32])
    ax2.set_xlabel("VRAM Cache Pool Budget (GiB)")
    ax2.set_ylabel("Mean TTFT (ms)")
    ax2.set_title("Qwen3-8B VRAM Budget Sensitivity (D=16, 40.7 GiB KV)")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig8_blackwell_scaling_and_vram.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/nebula_qwen3_8b"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    plot_blackwell_context_and_pipeline(args.root / "profiles/hardware_profile.json", out_dir)
    plot_blackwell_multidoc_and_vram(args.root / "live_traces", out_dir)
    print(f"Saved Blackwell figures to {out_dir}")


if __name__ == "__main__":
    main()
