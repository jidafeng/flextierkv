# FlexTierKV: Profile-Driven Tiered KV-Cache Management Under Memory and Quality Constraints

*ECE 750 Course Project* — A prototype tiered KV-cache manager and empirical scalability study for multi-document long-context LLM inference on memory-constrained hardware.

---

## 1. Motivation & Problem Statement

In multi-document long-context LLM serving (e.g., multiple users or batch queries asking independent questions over shared long documents), **KV-cache memory scales linearly** with both context length ($N$) and concurrent active documents ($D$), while **prefill compute scales quadratically** ($O(N^2)$).

This creates the same fundamental memory wall across hardware scales—whether an 80 GB datacenter GPU serving 8B–70B models at 64K–128K context or a single 8 GB lab GPU serving a 1B model at 16K–32K context:
- **Recomputing** a 32K-token document on every query takes **3.64 s** of prefill before the first token is generated.
- **Caching uncompressed FP16 KV states in VRAM** avoids recomputation, but a single 32K document occupies **1,024 MiB** on `Llama-3.2-1B-Instruct`. After reserving VRAM for model weights (~2.3 GiB) and 32K prefill activations (~3.5 GiB), only **1.5–2.0 GiB** remains for persistent caches (~2 FP16 documents)—causing severe LRU thrashing once $D \ge 4$ and physical CUDA OOM at a 3.0 GiB pool.

### Why Not Lossy Token Eviction / Merging? (Motivating Baseline)
A natural first approach to shrinking KV caches is **query-agnostic lossy token compaction**—removing a fraction $c$ of cached tokens during document prefill before future questions arrive. We evaluated a representative method from NVIDIA KVPress, **`MergingPress(KnormPress)`**, which scores tokens by inverse key L2 norm (`KnormPress`), evicts the lowest-scoring fraction $c \in \{0.025 \dots 0.90\}$, and blends evicted value vectors into similar surviving entries (`MergingPress`).

On the same 40 LooGLE calibration documents (320 matched factual QA questions) used throughout this study, lossy token compaction failed strict accuracy and memory goals:
- Removing 25%–75% of tokens degraded mean ROUGE-L recall by **7.55–18.14 percentage points** (95% upper confidence bound **11.82–23.01 pts**), frequently corrupting factual entities such as names and dates. Even mild 2.5%–5% removal violated our 3.0-point conservative quality bound in the 16K–32K bin.
- Computing the pairwise kept-vs.-evicted similarity matrix added **+755–977 ms** of setup overhead at 32K tokens and *increased* peak working VRAM by **+770 MiB** at $c=0.25$.

Because dropping tokens discards rare factual evidence needed by unseen future questions, a quality-constrained policy cannot safely rely on token eviction here. Instead, we keep **all tokens intact**, reduce **numerical precision** (INT8 / INT4), and **tier caches across GPU VRAM and pinned Host RAM**.

### Problem Statement
Given offline hardware and quality profiles, an externally supplied expected document reuse count ($\hat{Q}$), and live GPU VRAM / Host RAM budgets, how should a single-node serving engine jointly select **memory tier** (VRAM vs. pinned CPU RAM vs. skip-caching) and **numeric precision** (FP16 vs. INT8 vs. INT4) per document to scale concurrent document capacity and minimize TTFT and total serving latency without violating QA quality bounds?

---

## 2. Prior Work & Scope of Contribution

KV quantization and GPU $\leftrightarrow$ CPU KV offloading are established techniques in the literature. We do **not** claim to invent either primitive; instead, we position this project relative to existing systems:

| Prior System | Focus | Distinction of This Project |
|---|---|---|
| **KVPress / K-Norm / D2O** *(2024–2025)* | Lossy token eviction and merging | Evaluated as our motivating baseline (`MergingPress(KnormPress)`); fails tight factual QA bounds, motivating precision-based tiering. |
| **KIVI / KVQuant** *(2024)* | Static low-bit **in-VRAM** KV quantization | VRAM-only; still thrashes once working set outgrows GPU memory ($D \ge 8$). We combine quantization with CPU-RAM tiering and per-bin quality gating. |
| **SGLang** *(RadixAttention / HiCache, 2024)* | Prefix-tree sharing & GPU $\leftrightarrow$ CPU **LRU** offloading | Uses recency-based (LRU) eviction at uniform precision. Our policy skips cold ($\hat{Q}=1$) docs, packs compact INT8/INT4 in VRAM, and protects hot entries from cold displacement. |
| **LMCache / CacheGen** *(SIGCOMM 2024)* | Distributed multi-tier KV storage & compressed transfer | Full production storage/network engine. We isolate a lightweight single-node **profile-driven `(tier, precision)` decision policy** with calibrated 95% UCB quality bounds. |
| **Mooncake** *(FAST 2025)* | Cluster-scale disaggregated prefill/decode & distributed RAM/SSD pool | Multi-node datacenter scheduler. We focus on single-node per-document placement and empirically contrast lossy token eviction vs. precision-tiered caching. |

### Our Contributions
1. **Empirical Quality & Hardware Characterization:** Directly compare lossy token compaction (`MergingPress(KnormPress)`) against per-token **INT8** (1.94× smaller) and asymmetric per-group bit-packed **INT4** (3.20× smaller) KV quantization on LooGLE `shortdep_qa`, and profile 4K–32K prefill, codec, and PCIe transfer latencies on an RTX 3070.
2. **Dual CUDA-Stream Pipelined Offloading:** Overlap layer-$(l+1)$ GPU quantization/dequantization with layer-$l$ pinned PCIe DMA transfers across two CUDA streams (`src/kv_codecs.py`).
3. **Profile-Driven Reuse- & Quality-Aware Tiered Manager (`TieredKVCachePool`):** A working PyTorch multi-document cache pool (`src/policy.py`, `src/cache_pool.py`) that selects across 6 tiers using $\hat{Q}$, live VRAM/RAM budgets, and calibrated 95% bootstrap quality-loss bounds—performing reuse-aware VRAM $\to$ CPU demotion and skipping cold one-shot docs.
4. **Live Multi-Document Scalability Evaluation:** End-to-end held-out LooGLE evaluation on an 8 GB RTX 3070 comparing 8 policies across working-set sizes ($D = 2 \to 16$), VRAM caps (512–3,072 MiB), and noisy reuse estimates ($\hat{Q} / Q_{\text{actual}} \in \{0.5\times, 1.0\times, 2.0\times\}$).
5. **2-Node Distributed Multi-Replica Evaluation (10 Gbps):** Extended `TieredKVCachePool` across two RTX 3070 nodes (`ecetesla1` $\leftrightarrow$ `ecetesla2`) with raw binary TCP KV framing (`src/kv_net.py`, `src/distributed_worker.py`) to compare naive round-robin, 10 Gbps compressed INT8 peer KV fetch, and reuse-weighted KV-affinity routing.

---

## 3. System Architecture & Cost Model

### Six-Tier Storage & Precision Hierarchy
| Tier | Persistent VRAM (32K) | Host RAM (32K) | 32K Hit TTFT | Precision | Intended Role |
|---|---:|---:|---:|---|---|
| `vram_fp16` | 1,024 MiB | 0 MiB | 109.3 ms | Lossless FP16 | Hot docs when VRAM is uncontended |
| `vram_int8` | 528 MiB (1.94×) | 0 MiB | 125.2 ms | Symmetric per-token INT8 | Hot docs under VRAM contention |
| `vram_int4` | 320 MiB (3.20×) | 0 MiB | 128.3 ms | Group-32 bit-packed INT4 | Tight VRAM (only where quality UCB $\le \epsilon$) |
| `cpu_int8` | 0 MiB | 528 MiB | 192.8 ms | Pipelined pinned INT8 | Warm overflow docs (19.3× faster than recompute) |
| `cpu_fp16` | 0 MiB | 1,024 MiB | 236.4 ms | Pinned lossless FP16 | Strict lossless overflow ($\epsilon = 0$) |
| `recompute` | 0 MiB | 0 MiB | 3,716.4 ms | Lossless FP16 | Cold one-shot docs ($\hat{Q}=1$, avoids cache pollution) |

### Analytical Placement Cost Model (`src/cost_model.py`, `src/policy.py`)
On a cache miss for a document of length $N$ with expected total requests $\hat{Q}$:
- **Recompute:** $T_{\text{recompute}} = \hat{Q} \cdot (\text{prefill} + \text{answer})$
- **Cached tier $\tau$:** $T(\tau) = \text{prefill} + \text{encode}(\tau) + \text{answer} + (\hat{Q} - 1)\cdot[\text{reload}(\tau) + \text{answer}]$

Subject to `vram_bytes <= vram_budget`, `ram_bytes <= ram_budget`, and calibrated 95% bootstrap quality-loss upper bound `loss_upper <= 0.03`. On VRAM pressure, `TieredKVCachePool` tracks each entry's `remaining_expected_reuse`, demotes lower-reuse VRAM entries to `cpu_int8`, protects hotter VRAM entries from cold displacement, and drops finished entries (`remaining == 0`).

**Testbed & Scope Notes:** Evaluated on **1× NVIDIA RTX 3070 (8 GB VRAM)** and extended to **2× RTX 3070 nodes (`ecetesla1` $\leftrightarrow$ `ecetesla2`, 10 Gbps Ethernet)** with `meta-llama/Llama-3.2-1B-Instruct` (FP16, SDPA, batch size 1, greedy decoding, 64-token cap) as a down-scaled systems testbed; expected reuse $\hat{Q}$ is externally supplied (sensitivity tested under 0.5×–2.0× error); queries are independent shared-prefix QA requests (multi-turn follow-up error compounding, dynamic CPU $\to$ VRAM promotion, and token-length-weighted $N \times \hat{Q}$ affinity balancing are left to future work). Notably, `proposed_tiered` uses **< 0.9 GiB of Host RAM** even at $D = 16$, so it does not rely on large server RAM capacity.

---

## 4. Key Experimental Results

### A. Quality: Lossy Token Compaction vs. KV Quantization (40 Calibration Docs, 320 Matched LooGLE Questions)
- **KVPress `MergingPress(KnormPress)` baseline (25%–75% removed):** Loses **+7.55 to +18.14 ROUGE-L pts** (95% UCB +11.82 to +23.01 pts) $\to$ **fails** 3.0-pt cap everywhere.
- **Our `INT8` KV (51.6% size):** **+0.34 pts** (UCB +1.11) in 8K–16K and **−0.38 pts** (UCB +0.13) in 16K–32K $\to$ **passes both bins**.
- **Our `INT4` KV (31.3% size):** **−1.15 pts** (UCB +1.09) in 16K–32K (**passes**), **+1.30 pts** (UCB +4.06) in 8K–16K (**conservatively blocked by quality gate**).

### B. CUDA-Stream Pipelining Ablation (32K `cpu_int8`)
- Overlapping GPU quantization with pinned PCIe DMA cut offload time from **101.5 ms (serial) $\to$ 63.4 ms (pipelined, 1.60× faster)** and offload+reload round-trip from **226.8 ms $\to$ 180.8 ms**—making pipelined `cpu_int8` **faster than raw `cpu_fp16`** (240.9 ms round-trip) at half the RAM footprint.

### C. Live Held-Out Multi-Document Comparison (`D = 12` Docs, 48 Requests, 1,536 MiB VRAM Pool)
| Policy | Total Time | Mean TTFT | Hit TTFT | P95 TTFT | Hit Rate | Peak Host RAM | Held-Out ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_recompute` | 88.53 s | 1,379.0 ms | — | 2,470.6 ms | 0.0% | 0 MiB | 0.4294 |
| `reuse_unaware` ($\hat{Q}=1$) | 88.50 s | 1,379.6 ms | — | 2,483.9 ms | 0.0% | 0 MiB | 0.4294 |
| `vram_fp16_lru` | 66.00 s | 910.5 ms | 42.6 ms | 1,715.2 ms | 35.4% | 0 MiB | 0.4294 |
| `vram_int8_lru` | 54.04 s | 658.9 ms | 47.5 ms | 1,749.6 ms | 56.2% | 0 MiB | 0.4475 |
| `uniform_cpu_fp16` | 45.97 s | 494.0 ms | 99.0 ms | 1,738.0 ms | 75.0% | 5,960 MiB | 0.4294 |
| `uniform_cpu_int8` | 43.24 s | 438.8 ms | 83.4 ms | 1,506.4 ms | 75.0% | 3,073 MiB | 0.4475 |
| `tiered_lru` (FP16 VRAM+CPU) | 42.11 s | 413.5 ms | 73.9 ms | 1,461.7 ms | 75.0% | 4,574 MiB | 0.4294 |
| **`proposed_tiered` (Ours)** | **41.39 s** | **396.8 ms** | **53.8 ms** | **1,382.4 ms** | **75.0%** | **881 MiB** | **0.4470** |

`proposed_tiered` actively selected all 5 tiers (`vram_fp16: 8`, `vram_int8: 23`, `vram_int4: 7`, `cpu_int8: 6`, `recompute: 4`), achieving **2.14× faster total time / 3.48× lower TTFT** vs. recompute, **1.59× faster total / 2.29× lower TTFT** vs. `vram_fp16_lru`, **5.8× lower transfer overhead** vs. `uniform_cpu_fp16`, and **5.2×–6.8× less Host RAM** than `tiered_lru` / `uniform_cpu_fp16` with zero held-out quality loss.

### D. Working-Set Scalability (`D = 2 -> 16` Docs), VRAM OOM Wall & Estimate Sensitivity
- **Working-set scaling (`1,536 MiB` VRAM):** At `D = 2`, `proposed_tiered` ties `vram_fp16_lru` (~9.8 s). At `D = 4`, `vram_fp16_lru` hits the VRAM cliff (hit rate drops 83% $\to$ 47%, TTFT spikes 3.3×). By **`D = 16`** (62 requests, 46 reusable hits), `vram_fp16_lru` suffers **41 evictions** (29% hit rate, 90.0 s, 1,042 ms TTFT) and `vram_int8_lru` suffers **32 evictions** (40% hit rate, 81.6 s, 907 ms TTFT), whereas **`proposed_tiered` captures all 46/46 possible hits (74.2%)** in **53.39 s / 454.9 ms TTFT** using **1.47 GiB VRAM + 0.74 GiB Host RAM** (11.5× less Host RAM than `uniform_cpu_fp16`'s 8.5 GiB).
- **Physical 8 GB OOM wall:** Raising the VRAM cache pool to **3,072 MiB** causes physical CUDA OOM across all policies during 32K prefill. With just **512 MiB** VRAM, `proposed_tiered` (**448.6 ms TTFT**) still beats `vram_fp16_lru` (**1,018.4 ms**) and `vram_int8_lru` (**722.5 ms**) given **4× more VRAM (2,048 MiB)**.
- **Reuse-estimate error:** Overestimating $\hat{Q}$ by **2.0×** causes near-zero regret (**41.27 s** vs. **41.36 s**); underestimating by **0.5×** increases latency modestly to **48.80 s** (still far ahead of VRAM-only LRU), indicating a slight upward bias on $\hat{Q}$ is safer.

### E. 2-GPU Distributed Multi-Replica Scaling (`ecetesla1` $\leftrightarrow$ `ecetesla2`, 10 Gbps Link)
We extended the prototype to two RTX 3070 servers (`129.97.92.169` and `129.97.92.170`) connected via a 10 Gbps Ethernet link (`enp4s0f1`), running live `TieredKVCachePool` workers (`src/distributed_worker.py`) over raw binary TCP framing (`src/kv_net.py`).

- **10 Gbps Peer KV Fetch Microbenchmark (`results/distributed/remote_profile.json`):** Effective TCP transfer + deserialization throughput reached **5.3–7.3 Gbps** across 4K–32K contexts. At 32K tokens, fetching + activating a remote **`INT8`** KV cache over 10 Gbps took **925.1 ms** (**4.0× faster** than 3,716 ms recompute, **1.9× faster** than remote FP16's 1,757.6 ms); remote **`INT4`** took **633.0 ms** (**5.9× faster** than recompute).

- **Live 1-GPU vs. 2-GPU Multi-Replica Serving (`D = 16` Held-Out Docs, 62 Requests, 1,536 MiB VRAM/GPU, `results/distributed/distributed_comparison.json`):**

| Mode | Wall Time | Throughput (Speedup) | Mean TTFT | P95 TTFT | Local / Remote Hits | Prefills | Network Sent | Held-Out ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1gpu_tiered` | 61.34 s | 1.01 req/s (1.00×) | 551.6 ms | 2,671.8 ms | 46 / 0 | 16 | 0 MiB | 0.4455 |
| `2gpu_rr_no_share` | 40.92 s | 1.52 req/s (1.50×) | 846.7 ms | 2,806.8 ms | 37 / 0 | 25 | 0 MiB | 0.4677 |
| `2gpu_rr_peer_int8` | 46.08 s | 1.35 req/s (1.33×) | 793.6 ms | 2,757.7 ms | 37 / 9 | 16 | 3,065 MiB | 0.4630 |
| **`2gpu_affinity_tiered`** | **40.40 s** | **1.53 req/s (1.52×)** | **525.9 ms** | **2,414.9 ms** | **46 / 0** | **16** | **0 MiB** | **0.4600** |

**Key Distributed Finding:** Simply adding a second GPU with cache-blind round-robin (`2gpu_rr_no_share`) boosts throughput (**1.50×**), but breaks KV-cache locality—forcing **9 redundant prefills** and **degrading mean TTFT by +53.5%** (`551.6 -> 846.7 ms`). Using 10 Gbps INT8 peer KV fetch (`2gpu_rr_peer_int8`) eliminates all 9 redundant prefills, but moving **3.07 GiB** across the network cannot compensate for poor routing (**793.6 ms** TTFT, **1.35 req/s**). Co-designing **reuse-weighted KV-affinity routing** with our tiered pools (`2gpu_affinity_tiered`) balances `[31, 31]` requests across both GPUs, doubles effective VRAM capacity to 3.0 GiB with **0 redundant prefills** and **0 MiB** network overhead, and delivers both the **highest throughput (1.53 req/s, 1.52×)** and **lowest latency (525.9 ms mean TTFT — 1.61× faster than naive 2-GPU RR, and lower than 1 GPU)**. Remaining speedup headroom below 2.0× comes from document-length skew across the 62-request batch, pointing directly to token-length-weighted affinity ($N \times \hat{Q}$) as a natural extension.

---

## 5. Directory & Results Guide

All raw measurements, profiles, and figures are self-contained inside this directory:

```text
flextier-kv/
  configs/experiment.yaml                             # Pinned model, dataset, tier, and budget config
  data_manifests/loogle_shortdep_qa.json              # Document-level 70/30 calibration/held-out split
  profiles/
    hardware_profile_rtx3070.json                     # Measured 4K–32K latencies, memory, pipelining ablation
    quality_profile.json                              # Paired LooGLE calibration ROUGE-L & 95% UCB (FP16/INT8/INT4)
    baseline_kvpress_merging_knorm_quality.json       # Paired LooGLE baseline for KVPress MergingPress(KnormPress)
  results/
    figures/                                          # Presentation- & IEEE-ready plots:
      fig1_quality_vs_memory.png                      #   Lossy MergingPress/Knorm vs. INT8/INT4 quality
      fig2_context_scaling.png                        #   4K–32K hit TTFT scaling & serial vs. pipelined offload
      fig3_policy_comparison.png                      #   D=12 latency breakdown & Mean/P95 TTFT across 8 policies
      fig4_working_set_scalability.png                #   D=2..16 working-set scaling (VRAM cliff vs. tiered)
      fig5_sensitivity.png                            #   VRAM budget sensitivity (3072 MiB OOM wall) & Q_hat error
      fig6_distributed_scaling.png                    #   10 Gbps peer KV fetch & 1-GPU vs 2-GPU cluster scaling
    hardware/trials.jsonl                             # Per-trial raw hardware measurements
    quality_calibration/                              # Per-document predictions & scored calibration outputs
    live_traces/
      main_comparison.json                            # Full D=12 8-policy trace metrics + per-request events
      working_set_sweep.json                          # D=2, 4, 8, 12, 16 scalability results
      vram_budget_sweep.json                          # 512–3072 MiB VRAM budget sweep (including OOM records)
      estimate_sensitivity.json                       # Q_hat multiplier (0.5x, 1.0x, 2.0x) sensitivity results
    distributed/
      remote_profile.json                             # Measured 4K–32K 10 Gbps peer KV fetch latencies
      distributed_comparison.json                     # 1-GPU vs 2-GPU multi-replica serving metrics & events
  src/
    kv_codecs.py                                      # FP16/INT8/INT4 quantization & dual-stream pipelined offload
    kv_net.py                                         # Zero-copy raw binary TCP framing for StoredKVCache
    llm_runner.py                                     # FP16 SDPA model loader, prefill, greedy decode & timing
    cache_pool.py                                     # Live multi-document TieredKVCachePool
    distributed_worker.py                             # GPU worker daemon for 2-node cluster serving
    evaluate_distributed.py                           # 2-GPU 10 Gbps coordinator & affinity routing benchmark
    cost_model.py                                     # Analytical session/TTFT cost model & profile lookup
    policy.py                                         # Constrained tier selector & 8 serving policy adapters
    workload.py                                       # LooGLE loader & skewed multi-document trace generator
    profile_hardware.py                               # Hardware & pipelining microbenchmark CLI
    profile_quality.py                                # Paired LooGLE calibration profiler CLI
    evaluate_traces.py                                # Live multi-document trace & sweep runner CLI
    plot_results.py                                   # Figure generation script
  tests/                                              # 14 CPU unit tests (codecs, TCP framing, pool, policy)
```

---

## 6. Dataset & Reproducibility How-To

### Model & Dataset Sources
- **Model:** `meta-llama/Llama-3.2-1B-Instruct` (revision `9213176726f574b556790deb65791e0c5aa438b6`) — <https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct>
- **Dataset:** LooGLE `shortdep_qa` via HuggingFace `simonjegou/loogle` (revision `6e3eaf28d24ce34933170c85de36be2448d0d2a7`) — <https://huggingface.co/datasets/simonjegou/loogle>

### Environment Setup (`ecetesla1/2/4`, NVIDIA RTX 3070)
Create a node-local virtual environment in `/tmp` to avoid slow NFS Python imports:

```bash
cd /path/to/flextier-kv
run_root="/tmp/ece750-flextier-kv-$USER"
uv venv --python 3.12 "$run_root"
py="$run_root/bin/python"
uv pip install --python "$py" \
  --index-strategy unsafe-best-match \
  --index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0+cu128' 'transformers==5.2.0' 'datasets==5.2.0' pyyaml rouge matplotlib pytest
```

### Run Unit Tests & Reproduce All Experiments

```bash
# 1. CPU unit tests (14 tests)
"$py" -m pytest -v tests/

# 2. Hardware profiling (4K–32K across all 6 tiers + serial vs. pipelined ablation)
"$py" -m src.profile_hardware \
  --context-tokens 4096 8192 16384 32768 \
  --repeats 5 --ablate-pipeline \
  --output profiles/hardware_profile_rtx3070.json \
  --raw-trials results/hardware/trials.jsonl

# 3. Paired LooGLE calibration quality profiling (40 docs x 8 questions)
"$py" -m src.profile_quality \
  --docs-per-bin 20 --questions-per-document 8 \
  --bin-ends 16384 32768 \
  --precisions fp16 int8 int4 \
  --run-dir results/quality_calibration \
  --profile profiles/quality_profile.json

# 4. Live held-out multi-document traces & scalability sweeps
export PYTORCH_ALLOC_CONF=expandable_segments:True
"$py" -m src.evaluate_traces \
  --split held_out --bin-ends 16384 32768 \
  --num-docs 12 --hot-queries 8 --warm-queries 4 --cold-queries 1 \
  --vram-budget-mib 1536 --ram-budget-mib 32768 \
  --working-set-sweep 2 4 8 12 16 \
  --estimate-sweep 0.5 1.0 2.0 \
  --vram-sweep 512 1024 1536 2048 3072 \
  --output-dir results/live_traces

# 5. Distributed 2-GPU benchmark across ecetesla1 (129.97.92.169) and ecetesla2 (129.97.92.170)
#    Run on each worker node:
#      PYTORCH_ALLOC_CONF=expandable_segments:True "$py" -m src.distributed_worker --host 0.0.0.0 --port 29510
#    Then run coordinator on node 0:
"$py" -m src.evaluate_distributed \
  --worker0 129.97.92.169:29510 --worker1 129.97.92.170:29510 \
  --num-docs 16 --hot-queries 8 --warm-queries 4 --cold-queries 1 \
  --vram-budget-mib 1536 --ram-budget-mib 32768 \
  --bench-net --bench-serve --output-dir results/distributed

# 6. Regenerate all 6 figures (fully self-contained)
"$py" -m src.plot_results \
  --hardware-profile profiles/hardware_profile_rtx3070.json \
  --quality-profile profiles/quality_profile.json \
  --lossy-baseline-quality profiles/baseline_kvpress_merging_knorm_quality.json \
  --trace-dir results/live_traces \
  --dist-dir results/distributed \
  --out-dir results/figures
```
