"""CPU unit tests for the tiered cost model, placement policy, and trace generator."""

from src.cost_model import predict_session_ms
from src.policy import PlacementRequest, make_pool_policy, select_tier
from src.workload import build_skewed_multidoc_trace

MiB = 1024**2


def _synthetic_hardware():
    """Realistic RTX 3070 32K profile fixture (unit tests only)."""
    return {
        "entries": [
            {
                "context_tokens": 32768,
                "tier": "vram_fp16",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 2.0,
                "reload_ms": 0.1,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 1024 * MiB,
                "persistent_ram_bytes": 0,
            },
            {
                "context_tokens": 32768,
                "tier": "vram_int8",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 10.0,
                "reload_ms": 8.0,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 528 * MiB,
                "persistent_ram_bytes": 0,
            },
            {
                "context_tokens": 32768,
                "tier": "vram_int4",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 22.0,
                "reload_ms": 18.0,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 320 * MiB,
                "persistent_ram_bytes": 0,
            },
            {
                "context_tokens": 32768,
                "tier": "cpu_int8",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 48.0,
                "reload_ms": 50.0,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 0,
                "persistent_ram_bytes": 528 * MiB,
            },
            {
                "context_tokens": 32768,
                "tier": "cpu_fp16",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 90.0,
                "reload_ms": 92.0,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 0,
                "persistent_ram_bytes": 1024 * MiB,
            },
            {
                "context_tokens": 32768,
                "tier": "recompute",
                "status": "ok",
                "prefill_ms": 3637.0,
                "encode_ms": 0.0,
                "reload_ms": 0.0,
                "question_first_ms": 75.0,
                "decode_ms_per_token": 16.3,
                "answer_ms": 1105.0,
                "persistent_vram_bytes": 0,
                "persistent_ram_bytes": 0,
            },
        ]
    }


def _synthetic_quality(int4_loss_upper: float = 0.045):
    return {
        "entries": [
            {"context_tokens_bounds": [16384, 32768], "precision": "fp16", "loss": 0.0, "loss_upper": 0.0, "status": "ok"},
            {"context_tokens_bounds": [16384, 32768], "precision": "int8", "loss": 0.002, "loss_upper": 0.008, "status": "ok"},
            {"context_tokens_bounds": [16384, 32768], "precision": "int4", "loss": 0.025, "loss_upper": int4_loss_upper, "status": "ok"},
        ]
    }


def test_cold_oneshot_selects_recompute():
    hw, q = _synthetic_hardware(), _synthetic_quality()
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=1.0,
        vram_budget_bytes=2048 * MiB,
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.03,
    )
    dec = select_tier(req, hw, q)
    assert dec.status == "ok"
    assert dec.chosen.tier == "recompute"


def test_warm_doc_overflowing_vram_selects_cpu_int8():
    hw, q = _synthetic_hardware(), _synthetic_quality()
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=5.0,
        vram_budget_bytes=0,
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.03,
    )
    dec = select_tier(req, hw, q)
    assert dec.chosen.tier == "cpu_int8"


def test_strict_lossless_budget_selects_cpu_fp16():
    hw, q = _synthetic_hardware(), _synthetic_quality()
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=5.0,
        vram_budget_bytes=0,
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.0,
    )
    dec = select_tier(req, hw, q)
    assert dec.chosen.tier == "cpu_fp16"


def test_medium_vram_budget_selects_vram_int8():
    hw, q = _synthetic_hardware(), _synthetic_quality()
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=10.0,
        vram_budget_bytes=600 * MiB,  # too small for fp16 (1024 MiB), fits int8 (528 MiB)
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.03,
    )
    dec = select_tier(req, hw, q)
    assert dec.chosen.tier == "vram_int8"


def test_compact_vram_preference_under_contention():
    hw, q = _synthetic_hardware(), _synthetic_quality()
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=8.0,
        vram_budget_bytes=2048 * MiB,
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.03,
        prefer_compact_vram=True,
    )
    dec = select_tier(req, hw, q, tie_tolerance=0.02)
    # vram_int8 is within 2% of vram_fp16 latency and uses half the VRAM!
    assert dec.chosen.tier == "vram_int8"
    assert dec.fallback_cpu_tier == "cpu_int8"


def test_quality_gate_rejects_int4_when_above_cap():
    hw, q = _synthetic_hardware(), _synthetic_quality(int4_loss_upper=0.045)
    req = PlacementRequest(
        context_tokens=24000,
        expected_total_requests=10.0,
        vram_budget_bytes=400 * MiB,  # only int4 fits in VRAM, but int4 violates quality cap 0.03
        ram_budget_bytes=16384 * MiB,
        max_quality_loss=0.03,
    )
    dec = select_tier(req, hw, q)
    int4_cand = next(c for c in dec.candidates if c.tier == "vram_int4")
    assert "quality_tolerance_exceeded" in int4_cand.reasons
    assert dec.chosen.tier == "cpu_int8"


def test_session_cost_recompute_vs_cpu_int8_crossover():
    hw = _synthetic_hardware()
    rec_hw = next(e for e in hw["entries"] if e["tier"] == "recompute")
    cpu_hw = next(e for e in hw["entries"] if e["tier"] == "cpu_int8")
    # At Q=1, recompute beats cpu_int8 (no encode overhead).
    assert predict_session_ms(rec_hw, 1) < predict_session_ms(cpu_hw, 1)
    # At Q=2, cpu_int8 massively beats recompute (~3.5s saved).
    assert predict_session_ms(cpu_hw, 2) < predict_session_ms(rec_hw, 2) * 0.7


def test_trace_generator_and_pool_policy_adapter():
    rows = [
        {"id": f"doc_{i}", "context_tokens": 20000, "questions": [{"id": f"q_{i}_{k}"} for k in range(10)]}
        for i in range(10)
    ]
    trace = build_skewed_multidoc_trace(rows, num_docs=8, hot_queries=6, warm_queries=3, cold_queries=1, seed=42)
    assert len(trace) > 8
    assert {t.popularity_tier for t in trace} == {"hot", "warm", "cold"}

    choose, kwargs = make_pool_policy(
        "proposed_tiered", hardware=_synthetic_hardware(), quality=_synthetic_quality(), vram_total_budget_bytes=1536 * MiB
    )
    assert kwargs["eviction_mode"] == "reuse_aware"
    assert choose(24000, 1.0, 1536 * MiB, 16384 * MiB)[0] == "recompute"
    assert choose(24000, 8.0, 400 * MiB, 16384 * MiB)[0] == "vram_int8"
