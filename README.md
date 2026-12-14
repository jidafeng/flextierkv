# FlexTierKV

ECE 750-T39 course project (Group 14). FlexTierKV is a PyTorch tiered KV-cache manager for multi-document long-context LLM serving under GPU VRAM and factual QA quality constraints.

The system places each document's KV cache across six tiers (`vram_fp16`, `vram_int8`, `vram_int4`, `cpu_int8`, `cpu_fp16`, and `recompute`) using offline hardware/quality profiles, expected document reuse (`Q_hat`), a 95% bootstrap upper confidence bound (UCB) quality gate (3.0 ROUGE-L recall points max drop), and dual CUDA-stream pipelining for GPU-to-CPU offloading and reloading.

## Hardware Platforms Tested

1. **Single-GPU (`ecetesla`):** 1x NVIDIA GeForce RTX 3070 (8 GB VRAM) running `meta-llama/Llama-3.2-1B-Instruct` (FP16, SDPA).
2. **2-GPU Scale-Out (`ecetesla1` and `ecetesla2`):** 2x NVIDIA GeForce RTX 3070 nodes connected over 10 Gbps Ethernet (`enp4s0f1`) running raw binary TCP KV transfer and KV-affinity routing.
3. **Single-GPU Scale-Up (`ece-nebula21`):** 1x NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB VRAM, SM 12.0) running `Qwen/Qwen3-8B` (BF16, `enable_thinking=False`).

## Models and Dataset Sources

No model weights or raw dataset files are included in this archive. Download them from HuggingFace before running GPU experiments:

- **Primary model (RTX 3070 / 2-GPU):** `meta-llama/Llama-3.2-1B-Instruct` (revision `9213176726f574b556790deb65791e0c5aa438b6`, gated repo requiring a HuggingFace access token)
  https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
- **Scale-up model (Blackwell 96 GB):** `Qwen/Qwen3-8B`
  https://huggingface.co/Qwen/Qwen3-8B
- **Dataset:** LooGLE `shortdep_qa` via `simonjegou/loogle` (revision `6e3eaf28d24ce34933170c85de36be2448d0d2a7`, parquet SHA-256 `1c7b8e770751b66eceb07e037ee59f0d7424b37fd209793e0db80ded179144a5`)
  https://huggingface.co/datasets/simonjegou/loogle

`data_manifests/loogle_shortdep_qa.json` stores only SHA-256 document/question IDs and the deterministic 70/30 calibration and held-out split assignments, not the dataset text.

## Environment Setup

### 1. RTX 3070 Nodes (`ecetesla1` / `ecetesla2`)

Create a local virtual environment (using `/tmp` avoids slow NFS imports on shared lab filesystems):

```bash
cd /path/to/flextierkv
run_root="/tmp/ece750-flextierkv-$USER"
uv venv --python 3.12 "$run_root"
py="$run_root/bin/python"

uv pip install --python "$py" \
  --index-strategy unsafe-best-match \
  --index https://pypi.org/simple \
  --index https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0+cu128' 'transformers==5.2.0' 'datasets==5.2.0' \
  pyyaml rouge matplotlib pytest
```

Because `src/llm_runner.py` loads HuggingFace models with `local_files_only=True` for deterministic offline execution, pre-download the model and dataset once into your HuggingFace cache (set `HF_TOKEN` for gated Llama access, and optionally `HF_HOME` to a directory with enough quota):

```bash
export HF_TOKEN="<your_huggingface_token>"
"$py" - <<'PYEOF'
from datasets import load_dataset
from huggingface_hub import snapshot_download

snapshot_download(
    "meta-llama/Llama-3.2-1B-Instruct",
    revision="9213176726f574b556790deb65791e0c5aa438b6",
)
load_dataset(
    "simonjegou/loogle",
    data_dir="shortdep_qa",
    split="test",
    revision="6e3eaf28d24ce34933170c85de36be2448d0d2a7",
    token=False,
)
PYEOF
```

### 2. Blackwell 96 GB Node (`ece-nebula21`)

Run the setup script once on the login node (not via `gpu-submit`). By default it places the virtual environment and HuggingFace cache under `GROUP_ROOT` (defaults to `/home/group14`; override with `GROUP_ROOT=/path/to/storage`):

```bash
GROUP_ROOT=/path/to/storage bash scripts/nebula_setup.sh
```

This creates the Python environment, downloads `Qwen/Qwen3-8B` and `simonjegou/loogle` into `$GROUP_ROOT/hf_cache`, and runs the CPU unit tests.

## Reproducing the Experiments

### Step 1: CPU Unit Tests (16 Tests)

Verify codecs (FP16/BF16/INT8/INT4), TCP binary framing, pool eviction/demotion logic, and placement policy selection on CPU:

```bash
"$py" -m pytest -v tests/
```

### Step 2: Single-GPU RTX 3070 Experiments (`configs/experiment.yaml`)

1. **Offline hardware profiling (4K to 32K) and serial vs. pipelined ablation:**

```bash
"$py" -m src.profile_hardware \
  --context-tokens 4096 8192 16384 32768 \
  --repeats 5 --ablate-pipeline \
  --output profiles/hardware_profile_rtx3070.json \
  --raw-trials results/hardware/trials.jsonl
```

2. **Paired LooGLE quality calibration (40 calibration docs, 8 questions per doc):**

```bash
"$py" -m src.profile_quality \
  --docs-per-bin 20 --questions-per-document 8 \
  --bin-ends 16384 32768 \
  --precisions fp16 int8 int4 \
  --run-dir results/quality_calibration \
  --profile profiles/quality_profile.json
```

3. **Held-out multi-document serving traces and sweeps (8 policies, `D = 2..16`, VRAM `512..3072 MiB`, `Q_hat` error `0.5x..2.0x`):**

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
"$py" -m src.evaluate_traces \
  --split held_out --bin-ends 16384 32768 \
  --num-docs 12 --hot-queries 8 --warm-queries 4 --cold-queries 1 \
  --vram-budget-mib 1536 --ram-budget-mib 32768 \
  --working-set-sweep 2 4 8 12 16 \
  --estimate-sweep 0.5 1.0 2.0 \
  --vram-sweep 512 1024 1536 2048 3072 \
  --output-dir results/live_traces
```

Note: `3072 MiB` is expected to record physical CUDA OOM on an 8 GB RTX 3070 during 32K prefill; the runner catches OOM and logs it to `vram_budget_sweep.json`. Pass `--skip-gpu-check` if running on a different GPU model.

### Step 3: 2-GPU 10 Gbps Distributed Experiments (`ecetesla1` and `ecetesla2`)

Start one worker daemon on each RTX 3070 node:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
  "$py" -m src.distributed_worker --host 0.0.0.0 --port 29510
```

Then run the coordinator from node 0 (replacing the IPs with your two worker addresses; `129.97.92.169` and `129.97.92.170` were `ecetesla1` and `ecetesla2`):

```bash
"$py" -m src.evaluate_distributed \
  --worker0 129.97.92.169:29510 --worker1 129.97.92.170:29510 \
  --num-docs 16 --hot-queries 8 --warm-queries 4 --cold-queries 1 \
  --vram-budget-mib 1536 --ram-budget-mib 32768 \
  --bench-net --bench-serve --output-dir results/distributed
```

### Step 4: Generate RTX 3070 and 2-GPU Figures (`fig1` to `fig6`)

```bash
"$py" -m src.plot_results \
  --hardware-profile profiles/hardware_profile_rtx3070.json \
  --quality-profile profiles/quality_profile.json \
  --lossy-baseline-quality profiles/baseline_kvpress_merging_knorm_quality.json \
  --trace-dir results/live_traces \
  --dist-dir results/distributed \
  --out-dir results/figures
```

### Step 5: Blackwell 96 GB Scale-Up (`Qwen/Qwen3-8B`, `configs/nebula_qwen3_8b.yaml`)

Submit the full 3-stage job (4K to 64K hardware profiling, 24-doc x 6-question quality calibration, and live `D = 16` traces plus sweeps under `8..32 GiB` controlled KV-pool quotas):

```bash
gpu-submit bash /path/to/flextierkv/scripts/nebula_run_8b.sh
```

The script writes all outputs under `results/nebula_qwen3_8b/` and supports `SKIP_HW=1`, `SKIP_QUAL=1`, and `SKIP_MAIN=1` to resume individual stages. Generate `fig7` and `fig8`:

```bash
"$py" -m src.plot_blackwell --root results/nebula_qwen3_8b
```

## Summary of Main Results

| Testbed | Model & Max Profiled Context | Quality Gate (`INT8` / `INT4`) | Best Latency & TTFT Win | Host RAM / Network |
|---|---|---|---|---|
| **1x RTX 3070 (8 GB)** | `Llama-3.2-1B` (FP16, 32K = 1.0 GiB) | `INT8` pass; `INT4` blocked 8-16K, pass 16-32K | 2.14x total / 3.48x TTFT vs. recompute (`D=12`) | 0.86 GiB vs. 4.5-5.8 GiB RAM (5.2x-6.8x less) |
| **2x RTX 3070 (10 Gbps)** | `Llama-3.2-1B` (FP16, 32K peer INT8 4.0x) | Same as 1x RTX 3070 | 1.52x throughput, 1.61x lower TTFT vs. 2-GPU RR (`D=16`) | 0 MiB network, 0 redundant prefills |
| **1x Blackwell (96 GB)** | `Qwen/Qwen3-8B` (BF16, 64K = 9.0 GiB) | `INT8` pass; `INT4` blocked in both bins | 1.69x total / 2.44x TTFT vs. recompute (`D=16`, 12 GiB cap) | 0.0 GiB vs. 29.7-39.8 GiB RAM (exact 0.6779 ROUGE-L) |

## Repository Structure

```text
flextierkv/
  README.md                                     # Project overview and reproduction how-to
  configs/
    experiment.yaml                             # RTX 3070 (Llama-3.2-1B FP16) config
    nebula_qwen3_8b.yaml                        # Blackwell 96 GB (Qwen3-8B BF16) config
  data_manifests/
    loogle_shortdep_qa.json                     # Deterministic 70/30 calibration/held-out split IDs
  profiles/
    hardware_profile_rtx3070.json               # Measured 4K-32K latencies and pipelining ablation
    quality_profile.json                        # Calibration ROUGE-L and 95% UCB (FP16/INT8/INT4)
    baseline_kvpress_merging_knorm_quality.json # Calibration baseline for KVPress MergingPress(KnormPress)
  scripts/
    nebula_setup.sh                             # Login-node venv and offline HF cache setup
    nebula_run_8b.sh                            # Batch runner for Blackwell Qwen3-8B experiments
  src/
    kv_codecs.py                                # FP16/BF16/INT8/INT4 codecs and dual-stream offload/reload
    kv_net.py                                   # Raw binary TCP framing for StoredKVCache
    llm_runner.py                               # SDPA model loader, prefill, greedy decode, and timing
    cache_pool.py                               # Live multi-document TieredKVCachePool
    cost_model.py                               # Analytical session cost model and profile lookup
    policy.py                                   # Constrained tier selector and 8 baseline policy adapters
    workload.py                                 # LooGLE loader and skewed multi-doc trace generator
    distributed_worker.py                       # GPU worker daemon for 2-node cluster serving
    evaluate_distributed.py                     # 2-GPU 10 Gbps benchmark and KV-affinity coordinator
    profile_hardware.py                         # Hardware and pipelining profiler CLI
    profile_quality.py                          # Paired LooGLE quality profiler CLI
    evaluate_traces.py                          # Live multi-doc trace and sensitivity sweep runner
    plot_results.py                             # Figure generator for RTX 3070 and 2-GPU plots (fig1-fig6)
    plot_blackwell.py                           # Figure generator for Blackwell plots (fig7-fig8)
  tests/
    test_kv_codecs.py                           # Codec accuracy, BF16, and pool demotion unit tests
    test_kv_net.py                              # Loopback TCP binary framing round-trip test
    test_policy.py                              # Policy placement, tie-breaker, and UCB gate tests
```
