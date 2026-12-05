#!/usr/bin/env bash
# Single-shot scale-up benchmark on ece-nebula21 (NVIDIA RTX PRO 6000 Blackwell 96 GB, SM 120)
# using Qwen/Qwen3-8B (BF16).
#
# Completely decoupled from the RTX 3070 experiment:
#   - Uses configs/nebula_qwen3_8b.yaml
#   - Writes ALL profiles, calibration caches, and live trace outputs under results/nebula_qwen3_8b/
#   - Never reads or modifies RTX 3070 profiles/, results/live_traces/, or results/figures/
#
# Submit via:
#   gpu-submit bash /home/group14/flextierkv/scripts/nebula_run_8b.sh
#
# Estimated total runtime: ~50-70 min (safely under the 7,000 s gpu-submit timeout).
# Supports SKIP_HW=1, SKIP_QUAL=1, SKIP_MAIN=1 for resuming individual stages.
set -euo pipefail

GROUP_ROOT="${GROUP_ROOT:-/home/group14}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-$GROUP_ROOT/venv-flextierkv}"
PY="$VENV_DIR/bin/python"

export HF_HOME="${HF_HOME:-$GROUP_ROOT/hf_cache}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# Bypass datasets 5.2 offline config-hash lookup quirk by pointing directly to the
# SHA-256-verified cached LooGLE parquet downloaded during nebula_setup.sh.
if [ -z "${KV_COMPACTION_LOOGLE_PARQUET:-}" ]; then
  DEFAULT_PARQUET="$HF_HOME/hub/datasets--simonjegou--loogle/snapshots/6e3eaf28d24ce34933170c85de36be2448d0d2a7/shortdep_qa/test-00000-of-00001.parquet"
  if [ -f "$DEFAULT_PARQUET" ]; then
    export KV_COMPACTION_LOOGLE_PARQUET="$DEFAULT_PARQUET"
  fi
fi

CONFIG="configs/nebula_qwen3_8b.yaml"
OUT_ROOT="results/nebula_qwen3_8b"
HW_PROFILE="$OUT_ROOT/profiles/hardware_profile.json"
HW_TRIALS="$OUT_ROOT/hardware/trials.jsonl"
QUAL_DIR="$OUT_ROOT/quality_calibration"
QUAL_PROFILE="$OUT_ROOT/profiles/quality_profile.json"
TRACE_DIR="$OUT_ROOT/live_traces"

cd "$REPO_DIR"
mkdir -p "$OUT_ROOT/profiles" "$(dirname "$HW_TRIALS")" "$QUAL_DIR" "$TRACE_DIR"

START_TS=$(date +%s)
elapsed() {
  local now
  now=$(date +%s)
  echo "$((now - START_TS))s"
}

echo "================================================================"
echo "FlexTierKV Scale-Up Experiment: Qwen/Qwen3-8B on 96 GB Blackwell"
echo "Start:    $(date -Iseconds)"
echo "Host:     $(hostname)"
echo "Repo:     $REPO_DIR"
echo "Config:   $CONFIG"
echo "Out root: $OUT_ROOT"
echo "================================================================"

"$PY" - <<'PYEOF'
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available inside gpu-submit job!"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | SM {props.major}.{props.minor} | {props.total_memory / 1024**3:.1f} GiB")
PYEOF

# ------------------------------------------------------------------
# Stage 1: Scaled hardware microbenchmark (4K -> 64K) + pipelining ablation
# 64K single-doc BF16 KV = 9.0 GiB (2x longer context than RTX 3070 32K max).
# ------------------------------------------------------------------
if [ "${SKIP_HW:-0}" != "1" ]; then
  echo ""
  echo ">>> [Stage 1/3] Hardware profiling 4K-64K + pipelining ablation (elapsed: $(elapsed))"
  "$PY" -m src.profile_hardware \
    --config "$CONFIG" \
    --skip-gpu-check \
    --context-tokens 4096 8192 16384 32768 65536 \
    --repeats 3 \
    --ablate-pipeline \
    --output "$HW_PROFILE" \
    --raw-trials "$HW_TRIALS"
else
  echo ">>> [Stage 1/3] Skipped (SKIP_HW=1)"
fi

# ------------------------------------------------------------------
# Stage 2: Paired LooGLE calibration quality profiling (BF16/INT8/INT4)
# 12 docs/bin x 6 questions = 72 matched QA pairs per bin (144 total).
# Resumable: already-scored per-doc JSONs in QUAL_DIR are skipped.
# ------------------------------------------------------------------
if [ "${SKIP_QUAL:-0}" != "1" ]; then
  echo ""
  echo ">>> [Stage 2/3] Paired LooGLE quality calibration (elapsed: $(elapsed))"
  "$PY" -m src.profile_quality \
    --config "$CONFIG" \
    --skip-gpu-check \
    --docs-per-bin 12 \
    --questions-per-document 6 \
    --bin-ends 16384 32768 \
    --precisions fp16 int8 int4 \
    --run-dir "$QUAL_DIR" \
    --profile "$QUAL_PROFILE"
else
  echo ">>> [Stage 2/3] Skipped (SKIP_QUAL=1)"
fi

# ------------------------------------------------------------------
# Stage 3: Scaled live held-out multi-document traces & sweeps
# - Main comparison: D=16 held-out docs (~40.7 GiB BF16 KV), 12 GiB VRAM / 48 GiB RAM pool
# - Working-set sweep: D=2, 4, 8, 12, 16 (~5 -> ~41 GiB BF16 KV)
# - Reuse-estimate sensitivity: 0.5x, 1.0x, 2.0x
# - VRAM budget sweep: 8, 12, 16, 24, 32 GiB
# ------------------------------------------------------------------
EXTRA_FLAGS=()
if [ "${SKIP_MAIN:-0}" = "1" ]; then
  EXTRA_FLAGS+=(--skip-main)
fi

echo ""
echo ">>> [Stage 3/3] Scaled live held-out multi-doc traces & sweeps (elapsed: $(elapsed))"
"$PY" -m src.evaluate_traces \
  --config "$CONFIG" \
  --hardware-profile "$HW_PROFILE" \
  --quality-profile "$QUAL_PROFILE" \
  --skip-gpu-check \
  --split held_out \
  --bin-ends 16384 32768 \
  --num-docs 16 \
  --hot-queries 6 --warm-queries 3 --cold-queries 1 \
  --vram-budget-mib 12288 \
  --ram-budget-mib 49152 \
  --working-set-sweep 2 4 8 12 16 \
  --estimate-sweep 0.5 1.0 2.0 \
  --vram-sweep 8192 12288 16384 24576 32768 \
  "${EXTRA_FLAGS[@]}" \
  --output-dir "$TRACE_DIR"

echo ""
echo "================================================================"
echo "ALL STAGES COMPLETED in $(elapsed) ($(date -Iseconds))"
echo "Isolated Blackwell outputs under $OUT_ROOT/:"
echo "  - $HW_PROFILE"
echo "  - $QUAL_PROFILE"
echo "  - $TRACE_DIR/"
echo "================================================================"
