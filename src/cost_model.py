"""Analytical cost model and profile lookup for tiered KV-cache placement."""

from __future__ import annotations

from src.kv_codecs import TIER_PRECISION


def _in_bounds(value: int, bounds: list[int] | tuple[int, int]) -> bool:
    return bounds[0] < value <= bounds[1]


def hardware_entry(hardware_profile: dict, context_tokens: int, tier: str) -> dict | None:
    """Lookup the smallest valid profiled context entry covering `context_tokens` for `tier`."""
    valid = [
        entry
        for entry in hardware_profile.get("entries", [])
        if entry.get("tier") == tier and entry.get("status") == "ok"
    ]
    if not valid:
        return None
    matches = [entry for entry in valid if context_tokens <= entry["context_tokens"]]
    if matches:
        # Pick the tightest (smallest) profiled context length >= context_tokens (conservative ceiling).
        return min(matches, key=lambda e: e["context_tokens"])
    # Fallback for alternative tokenizers whose doc length slightly exceeds the largest profiled grid point.
    return max(valid, key=lambda e: e["context_tokens"])


def quality_entry(quality_profile: dict, context_tokens: int, precision: str) -> dict | None:
    """Lookup calibrated quality loss entry for `(context_tokens, precision)`."""
    if precision == "fp16":
        return {"precision": "fp16", "loss": 0.0, "loss_upper": 0.0, "status": "ok"}
    for entry in quality_profile.get("entries", []):
        if entry.get("precision") != precision:
            continue
        bounds = entry.get("context_tokens_bounds")
        if bounds and _in_bounds(context_tokens, bounds):
            return entry
    # Fallback: pick closest bin ceiling if context_tokens is slightly below smallest bin.
    valid = [e for e in quality_profile.get("entries", []) if e.get("precision") == precision and e.get("status") == "ok"]
    if not valid:
        return None
    return min(valid, key=lambda e: abs(e["context_tokens_bounds"][1] - context_tokens))


def predict_session_ms(hw: dict, expected_total_requests: float, answer_tokens: int | None = None) -> float:
    """Predict cumulative session latency (ms) over `expected_total_requests` independent queries.

    - For `recompute`: every query pays prefill + answer.
    - For cached tiers: query 1 pays prefill + encode + answer; queries 2..Q pay reload + answer.
    """
    q = float(expected_total_requests)
    if q < 1.0:
        raise ValueError("expected_total_requests must be >= 1.")

    if answer_tokens is not None and "question_first_ms" in hw and "decode_ms_per_token" in hw:
        ans_ms = hw["question_first_ms"] + max(answer_tokens - 1, 0) * hw["decode_ms_per_token"]
    else:
        ans_ms = hw["answer_ms"]

    prefill_ms = hw["prefill_ms"]
    if hw["tier"] == "recompute":
        return q * (prefill_ms + ans_ms)

    encode_ms = hw["encode_ms"]
    reload_ms = hw["reload_ms"]
    return prefill_ms + encode_ms + ans_ms + (q - 1.0) * (reload_ms + ans_ms)


def predict_hit_ttft_ms(hw: dict) -> float:
    """Predict Time-To-First-Token (ms) on a subsequent request to this document."""
    if hw["tier"] == "recompute":
        return hw["prefill_ms"] + hw["question_first_ms"]
    return hw["reload_ms"] + hw["question_first_ms"]


def tier_quality_loss_upper(quality_profile: dict, context_tokens: int, tier: str) -> float | None:
    """Return conservative upper bound on ROUGE-L recall loss for `tier`, or None if unavailable."""
    precision = TIER_PRECISION[tier]
    if precision == "fp16":
        return 0.0
    entry = quality_entry(quality_profile, context_tokens, precision)
    if not entry or entry.get("status") != "ok":
        return None
    return float(entry["loss_upper"])
