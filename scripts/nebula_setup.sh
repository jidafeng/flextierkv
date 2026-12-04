#!/usr/bin/env bash
# One-time CPU setup on ece-nebula21 login node (DO NOT run this via gpu-submit).
# Keeps venv, caches, and HF model weights inside /home/group14 (100 GB quota).
set -euo pipefail

GROUP_ROOT="${GROUP_ROOT:-/home/group14}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-$GROUP_ROOT/venv-flextierkv}"
export HF_HOME="${HF_HOME:-$GROUP_ROOT/hf_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$GROUP_ROOT/.cache/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$GROUP_ROOT/.cache/uv}"

mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR"

echo "=== FlexTierKV Nebula Setup ==="
echo "Repo:    $REPO_DIR"
echo "Venv:    $VENV_DIR"
echo "HF_HOME: $HF_HOME"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating venv with uv..."
    uv venv --python 3.12 "$VENV_DIR" || uv venv "$VENV_DIR"
  else
    echo "uv not found; creating venv with python3..."
    python3 -m venv "$VENV_DIR"
  fi
fi

PY="$VENV_DIR/bin/python"

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" \
    --index-strategy unsafe-best-match \
    --index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 \
    'torch==2.10.0+cu128' 'transformers==5.2.0' 'datasets==5.2.0' \
    pyyaml rouge matplotlib pytest
else
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
  "$PY" -m pip install 'transformers==5.2.0' 'datasets==5.2.0' pyyaml rouge matplotlib pytest
fi

echo "=== Pre-downloading Qwen/Qwen3-8B and LooGLE shortdep_qa into $HF_HOME ==="
"$PY" - <<'PYEOF'
import os
from datasets import load_dataset
from huggingface_hub import snapshot_download

print("HF_HOME =", os.environ.get("HF_HOME"))
model_dir = snapshot_download("Qwen/Qwen3-8B")
print("Downloaded Qwen/Qwen3-8B to:", model_dir)

ds = load_dataset(
    "simonjegou/loogle",
    data_dir="shortdep_qa",
    split="test",
    revision="6e3eaf28d24ce34933170c85de36be2448d0d2a7",
    token=False,
)
print("Downloaded LooGLE shortdep_qa rows:", len(ds))
PYEOF

echo "=== Running CPU unit tests ==="
cd "$REPO_DIR"
"$PY" -m pytest -v tests/

echo "=== Disk usage in $GROUP_ROOT ==="
du -sh "$GROUP_ROOT"/* 2>/dev/null || true
echo ""
echo "Setup complete! Submit the single-shot Blackwell 8B job with:"
echo "  gpu-submit bash $REPO_DIR/scripts/nebula_run_8b.sh"
