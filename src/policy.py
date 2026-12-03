"""Hardware- and reuse-aware tiered KV-cache placement policy and comparison baselines."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.cost_model import hardware_entry, predict_hit_ttft_ms, predict_session_ms, tier_quality_loss_upper
from src.kv_codecs import ALL_TIERS, TIER_LOCATION, TierName


@dataclass(frozen=True)
class PlacementRequest:
    context_tokens: int
    expected_total_requests: float
    vram_budget_bytes: int
    ram_budget_bytes: int
    max_quality_loss: float
    answer_tokens: int | None = None
    # Optional hint: when VRAM is contended by a multi-doc pool, `effective_vram_pressure`
    # scales whether we prefer compact VRAM INT8 over VRAM FP16 to preserve pool capacity.
    prefer_compact_vram: bool = False

    def __post_init__(self):
        if self.context_tokens < 1:
            raise ValueError("context_tokens must be positive.")
        if not isfinite(self.expected_total_requests) or self.expected_total_requests < 1.0:
            raise ValueError("expected_total_requests must be finite and >= 1.")
        if self.vram_budget_bytes < 0 or self.ram_budget_bytes < 0:
            raise ValueError("Memory budgets must be nonnegative.")
        if not 0.0 <= self.max_quality_loss <= 1.0:
            raise ValueError("max_quality_loss must lie in [0, 1].")


@dataclass(frozen=True)
class TierCandidate:
    tier: TierName
    reasons: tuple[str, ...] = ()
    predicted_session_ms: float | None = None
    predicted_hit_ttft_ms: float | None = None
    vram_bytes: int = 0
    ram_bytes: int = 0
    loss_upper: float | None = None

    @property
    def feasible(self) -> bool:
        return not self.reasons


@dataclass(frozen=True)
class PlacementDecision:
    chosen: TierCandidate | None
    fallback_cpu_tier: TierName | None
    candidates: tuple[TierCandidate, ...]

    @property
    def status(self) -> str:
        return "ok" if self.chosen is not None else "no_feasible_tier"


def _assess_tier(request: PlacementRequest, hardware: dict, quality: dict, tier: TierName) -> TierCandidate:
    hw = hardware_entry(hardware, request.context_tokens, tier)
    if hw is None:
        return TierCandidate(tier=tier, reasons=("missing_hardware_entry",))

    reasons: list[str] = []
    vram_bytes = int(hw.get("persistent_vram_bytes", 0))
    ram_bytes = int(hw.get("persistent_ram_bytes", 0))

    if vram_bytes > request.vram_budget_bytes:
        reasons.append("vram_budget_exceeded")
    if ram_bytes > request.ram_budget_bytes:
        reasons.append("ram_budget_exceeded")

    loss_upper = tier_quality_loss_upper(quality, request.context_tokens, tier)
    if loss_upper is None:
        reasons.append("missing_quality_entry")
    elif loss_upper > request.max_quality_loss:
        reasons.append("quality_tolerance_exceeded")

    session_ms = predict_session_ms(hw, request.expected_total_requests, request.answer_tokens)
    hit_ttft_ms = predict_hit_ttft_ms(hw)
    return TierCandidate(
        tier=tier,
        reasons=tuple(reasons),
        predicted_session_ms=session_ms,
        predicted_hit_ttft_ms=hit_ttft_ms,
        vram_bytes=vram_bytes,
        ram_bytes=ram_bytes,
        loss_upper=loss_upper,
    )


def select_tier(
    request: PlacementRequest,
    hardware: dict,
    quality: dict,
    *,
    tiers: tuple[TierName, ...] = ALL_TIERS,
    tie_tolerance: float = 0.02,
) -> PlacementDecision:
    """Select the feasible tier minimizing predicted cumulative session latency.

    Within `tie_tolerance` of the fastest predicted session time:
      - If `request.expected_total_requests <= 1.0`, prefers `recompute` (no cache pollution).
      - If `request.prefer_compact_vram` is True, prefers smaller VRAM footprint (e.g., `vram_int8`
        over `vram_fp16` when latency is within 2%) so the pool can retain 2x more hot documents.
      - Otherwise prefers smaller persistent memory footprint while breaking ties toward lossless precision.
    """
    if not 0.0 <= tie_tolerance <= 1.0:
        raise ValueError("tie_tolerance must lie in [0, 1].")

    candidates = tuple(_assess_tier(request, hardware, quality, tier) for tier in tiers)
    feasible = [c for c in candidates if c.feasible]
    if not feasible:
        return PlacementDecision(None, None, candidates)

    best_ms = min(c.predicted_session_ms for c in feasible)
    limit_ms = best_ms * (1.0 + tie_tolerance)
    near_best = [c for c in feasible if c.predicted_session_ms <= limit_ms]

    def tie_key(c: TierCandidate) -> tuple:
        if request.expected_total_requests <= 1.0:
            # Avoid caching one-shot documents when recompute is tied or faster.
            return (0 if c.tier == "recompute" else 1, c.vram_bytes + c.ram_bytes, c.predicted_session_ms)
        if request.prefer_compact_vram:
            # Prefer compact VRAM tiers (e.g., vram_int8) over vram_fp16 when within latency tolerance
            # so more hot documents fit concurrently in VRAM before overflowing to CPU RAM.
            return (
                0 if TIER_LOCATION[c.tier] == "vram" else 1,
                c.vram_bytes,
                c.ram_bytes,
                c.loss_upper or 0.0,
                c.predicted_session_ms,
            )
        return (c.loss_upper or 0.0, c.vram_bytes, c.ram_bytes, c.predicted_session_ms)

    chosen = min(near_best, key=tie_key)

    # Also pick the best feasible CPU offload tier as a demotion/overflow fallback.
    cpu_feasible = [c for c in feasible if TIER_LOCATION[c.tier] == "cpu"]
    fallback_cpu = min(cpu_feasible, key=lambda c: c.predicted_session_ms).tier if cpu_feasible else None

    return PlacementDecision(chosen=chosen, fallback_cpu_tier=fallback_cpu, candidates=candidates)


# ---------------------------------------------------------------------------
# Policy adapters for live multi-document TieredKVCachePool evaluation
# ---------------------------------------------------------------------------

def make_pool_policy(
    name: str,
    *,
    hardware: dict,
    quality: dict,
    max_quality_loss: float = 0.03,
    tie_tolerance: float = 0.02,
    vram_total_budget_bytes: int = 2048 * 1024**2,
    ram_total_budget_bytes: int = 32768 * 1024**2,
):
    """Build a `(choose_tier_fn, pool_kwargs)` pair for each evaluated serving policy."""
    if name == "always_recompute":
        return (
            lambda _n, _q, _vf, _rf: ("recompute", None),
            {"vram_budget_bytes": 0, "ram_budget_bytes": 0, "demote_tier": None, "eviction_mode": "lru"},
        )

    if name == "vram_fp16_lru":
        return (
            lambda _n, _q, _vf, _rf: ("vram_fp16", None),
            {
                "vram_budget_bytes": vram_total_budget_bytes,
                "ram_budget_bytes": 0,
                "demote_tier": None,
                "eviction_mode": "lru",
            },
        )

    if name == "vram_int8_lru":
        return (
            lambda _n, _q, _vf, _rf: ("vram_int8", None),
            {
                "vram_budget_bytes": vram_total_budget_bytes,
                "ram_budget_bytes": 0,
                "demote_tier": None,
                "eviction_mode": "lru",
            },
        )

    if name == "uniform_cpu_fp16":
        return (
            lambda _n, _q, _vf, _rf: ("cpu_fp16", None),
            {
                "vram_budget_bytes": 0,
                "ram_budget_bytes": ram_total_budget_bytes,
                "demote_tier": None,
                "eviction_mode": "lru",
            },
        )

    if name == "uniform_cpu_int8":
        return (
            lambda _n, _q, _vf, _rf: ("cpu_int8", None),
            {
                "vram_budget_bytes": 0,
                "ram_budget_bytes": ram_total_budget_bytes,
                "demote_tier": None,
                "eviction_mode": "lru",
            },
        )

    if name == "reuse_unaware":
        # Same profile and constraints, but always optimizes as if Q_hat = 1.
        def choose_unaware(context_tokens, _expected_reuse, vram_free, ram_free):
            req = PlacementRequest(
                context_tokens=context_tokens,
                expected_total_requests=1.0,
                vram_budget_bytes=vram_total_budget_bytes,
                ram_budget_bytes=ram_total_budget_bytes,
                max_quality_loss=max_quality_loss,
            )
            dec = select_tier(req, hardware, quality, tie_tolerance=tie_tolerance)
            return (dec.chosen.tier if dec.chosen else "recompute", dec.fallback_cpu_tier)

        return (
            choose_unaware,
            {
                "vram_budget_bytes": vram_total_budget_bytes,
                "ram_budget_bytes": ram_total_budget_bytes,
                "demote_tier": "cpu_fp16",
                "eviction_mode": "lru",
            },
        )

    if name == "tiered_lru":
        # VRAM FP16 with automatic demotion to CPU FP16 on eviction (no reuse awareness, no INT8).
        return (
            lambda _n, _q, _vf, _rf: ("vram_fp16", "cpu_fp16"),
            {
                "vram_budget_bytes": vram_total_budget_bytes,
                "ram_budget_bytes": ram_total_budget_bytes,
                "demote_tier": "cpu_fp16",
                "eviction_mode": "lru",
            },
        )

    if name == "proposed_tiered":
        # Hardware- and reuse-aware tiered placement across VRAM (FP16/INT8/INT4),
        # pinned CPU RAM (INT8/FP16), and selective recompute for cold Q=1 docs.
        # Determine best quality-feasible CPU demotion tier at max profiled context.
        probe_req = PlacementRequest(
            context_tokens=32768,
            expected_total_requests=4.0,
            vram_budget_bytes=0,
            ram_budget_bytes=ram_total_budget_bytes,
            max_quality_loss=max_quality_loss,
        )
        probe_dec = select_tier(probe_req, hardware, quality, tie_tolerance=tie_tolerance)
        demote_tier = probe_dec.fallback_cpu_tier or "cpu_fp16"

        def choose_proposed(context_tokens, expected_reuse, vram_free, ram_free):
            # When VRAM free space is tight (< 1.5 GiB or < half total pool), prefer compact VRAM (INT8)
            # within latency tolerance to double hot-document residency!
            compact_vram = vram_total_budget_bytes > 0 and vram_free < max(
                int(0.6 * vram_total_budget_bytes), 1200 * 1024**2
            )
            req = PlacementRequest(
                context_tokens=context_tokens,
                expected_total_requests=max(float(expected_reuse), 1.0),
                vram_budget_bytes=vram_total_budget_bytes,
                ram_budget_bytes=ram_total_budget_bytes,
                max_quality_loss=max_quality_loss,
                prefer_compact_vram=compact_vram,
            )
            dec = select_tier(req, hardware, quality, tie_tolerance=tie_tolerance)
            if dec.chosen is None:
                return ("recompute", None)
            return (dec.chosen.tier, dec.fallback_cpu_tier)

        return (
            choose_proposed,
            {
                "vram_budget_bytes": vram_total_budget_bytes,
                "ram_budget_bytes": ram_total_budget_bytes,
                "demote_tier": demote_tier,
                "eviction_mode": "reuse_aware",
            },
        )

    raise ValueError(f"Unknown policy name: {name}")
