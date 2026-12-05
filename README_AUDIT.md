# FlexTierKV Code and Results Audit

## Scope

This is a static review of the checked-in Python source, configuration, result JSON, and figure-generation code. I did not run the model, regenerate figures, or independently reproduce the hardware experiments. Findings below identify risks visible from the implementation; reported performance numbers should be treated as project results rather than independently verified measurements.

## Findings

### High priority

1. **Placement ignores the pool's current free capacity.** In `src/policy.py`, `choose_proposed` accepts `vram_free` and `ram_free` but builds `PlacementRequest` with the configured *total* budgets. `select_tier` therefore rates a new document as if the entire pool were available. `TieredKVCachePool.admit` later handles pressure through eviction/demotion and fallback, but the chosen tier can be infeasible at that moment. This makes the live policy less genuinely budget-aware than its name and README description imply, and can add avoidable encoding and movement work. Consider evaluating candidates against current free bytes and selecting fallback before encoding.

2. **Failed VRAM admission can do uncounted duplicate encoding.** In `src/cache_pool.py`, `admit` encodes the requested tier before checking available space. If VRAM admission fails, it recursively encodes the live cache into the CPU fallback tier. The recursive return replaces the first `encode_ms`, so elapsed time spent on the failed VRAM encoding is omitted from the returned event's `encode_ms` and thus from reported TTFT/total latency. The first encoding also creates transient GPU memory pressure that is absent from persistent pool accounting. This can bias comparisons in favor of policies that frequently fall back. Accumulate both attempts' timings and measure transient peak memory, or check/admit capacity before encoding.

### Medium priority

3. **“FP16” tier names conceal BF16 storage in the Blackwell run.** `src/kv_codecs.py` stores FP16-tier tensors without conversion, and `src/llm_runner.py` loads the model in the configured dtype. `configs/nebula_qwen3_8b.yaml` sets `bfloat16`, so `vram_fp16` and `cpu_fp16` contain BF16 tensors there. The Blackwell README text and figure labels sometimes correctly say BF16 and sometimes call those tiers FP16. Rename tiers to dtype-neutral names or make reports consistently say BF16 for that experiment; otherwise memory and precision comparisons are easy to misread.

4. **A measured quality profile can silently mix stale predictions.** `src/profile_quality.py` skips prediction files that already exist, but the cache key is only document ID plus precision. It does not validate the prediction file's model revision, tokenizer/template, question subset, generation settings, or environment fingerprint before reuse. A rerun with changed inputs can therefore score old and new predictions together while writing a fresh profile fingerprint. Store/verify a run fingerprint in each prediction file or rebuild the prediction directory when those inputs change.

5. **Quality calibration is narrow and its bound is not a universal guarantee.** `score_predictions` resamples documents, but the reported ROUGE-L measure is not a direct factual correctness metric, and calibration is tied to the selected LooGLE split, model, prompt formatting, and generation settings. The quality gate's 95% bootstrap upper bound should not be presented as guaranteeing quality for other datasets, prompts, models, or multi-turn use. Report sample sizes and this scope alongside any pass/fail claim.

6. **Benchmark “total latency” and throughput are different quantities.** Single-node trace summaries add request latencies, which represent serialized per-request service time. Distributed throughput uses wall-clock time around concurrent worker threads. Both can be useful, but they are not directly comparable as the same measure of elapsed workload time. Clearly label summed request latency versus wall-clock completion time in tables and figures, and avoid inferring speedup from the summed metric when work is parallelized.

### Results and figure review

7. **Checked-in PNGs can become stale relative to source/results.** `src/plot_results.py` and `src/plot_blackwell.py` regenerate figures from JSON, but there is no checked-in provenance/version marker tying each PNG to its source JSON, plotting code, and configuration. The README contains many precise numbers and interpretations, so source/result drift could leave figures that no longer support the text. Record generation command, source paths, and an experiment/config fingerprint in a small manifest or figure caption.

8. **The OOM annotation risks overstating what the sweep establishes.** `plot_results.py` marks the smallest budget recorded with status `oom` as a “Physical 8 GB OOM Wall.” That demonstrates OOM for a particular measured setup, model, context, and budget; it does not establish a general hardware wall. Describe it as an observed OOM at the tested budget and include the run conditions.

9. **Percentile calculations use nearest-rank-like rounding without naming the convention.** `_percentile` in the evaluation scripts selects `round(p * (n - 1))`. For small request counts this can differ from common interpolated P95 definitions. State the percentile convention or use a documented standard implementation, especially when comparing small traces.

## Suggested remediation order

1. Fix capacity-aware candidate selection and fallback timing/accounting.
2. Fingerprint cached quality predictions and make dtype labels consistent.
3. Tighten metric and figure provenance, then regenerate the published results from a clean, fingerprinted run.
4. Keep claims about quality and OOM scoped to the tested setup and sample.

## Review limits

This audit did not execute unit tests, model inference, distributed workers, or plotting scripts. It did not independently inspect every question prediction or visually assess every raster figure. The findings are based on static code paths and repository contents and should be verified against the intended experiment protocol before changing published claims.

## Saved-result cross-check (2026-12-05)

I compared the principal values in the project README with the saved JSON files and the metric aggregation code. The main RTX 3070 values agree to the displayed rounding: in the 48-request trace, `proposed_tiered` records 36 hits (75.0%), 396.8 ms mean TTFT, and 41.39 s summed per-request latency, versus 0 hits, 1,379.0 ms, and 88.53 s for recompute. Its peak recorded cache pool is 1,337 MiB VRAM plus 881 MiB RAM. The Blackwell main-comparison and distributed values likewise match their saved result files to displayed precision. Figure 1's plotted quality bounds match `profiles/quality_profile.json`: INT4 is 4.06 points in the 8K–16K bin and 1.09 points in the 16K–32K bin, against the 3-point line.

These checks establish that the checked-in summary is consistent with the checked-in measurements, not that the measurements are independently reproducible. The latency and serving results are single recorded runs without reported run-to-run confidence intervals. The traces are generated hot/warm/cold workloads from selected LooGLE documents, not production traffic. In the single-node evaluator, `total_latency_s` is the sum of request service times; its `throughput_req_per_s` is calculated from that sum, not from a separately timed concurrent workload. Distributed throughput, by contrast, uses measured wall-clock time across worker threads. Interpret those throughput figures as different measurement methods.

Overall, the results are encouraging evidence that precision tiering and reuse-aware placement help for the tested workload and devices. They do not establish a general guarantee across traffic patterns, models, or hardware. The two high-priority implementation findings above can also bias policy choices and latency accounting, so the strongest performance claims should be revisited after those are fixed and the experiments are rerun.
