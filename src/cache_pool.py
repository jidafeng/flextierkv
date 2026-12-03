"""Live multi-document tiered KV-cache pool managing GPU VRAM and pinned Host RAM."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import torch
from transformers import DynamicCache

from src.kv_codecs import (
    STORED_TIERS,
    StoredKVCache,
    TierName,
    convert_stored_cache,
    encode_cache,
    materialize_cache,
)


@dataclass
class PoolEntry:
    doc_id: str
    stored: StoredKVCache
    expected_reuse: float
    remaining_expected_reuse: float
    last_access_step: int
    hits: int = 0


@dataclass(frozen=True)
class RequestEvent:
    step: int
    doc_id: str
    context_tokens: int
    hit: bool
    tier_used: TierName
    admitted_tier: TierName | None
    prefill_ms: float
    encode_ms: float
    reload_ms: float
    demotion_ms: float
    question_first_ms: float
    decode_ms: float
    answer_ms: float
    ttft_ms: float
    total_ms: float
    vram_pool_bytes: int
    ram_pool_bytes: int
    peak_gpu_allocated_bytes: int
    output_tokens: int
    answer: str


class TieredKVCachePool:
    """Manages multiple resident long-document KV caches across VRAM and pinned CPU RAM.

    Enforces explicit `vram_budget_bytes` and `ram_budget_bytes` ceilings via either:
      - LRU eviction/demotion (for baseline policies), or
      - Reuse-aware value-density demotion/eviction (lowest remaining expected reuse first,
        demoting VRAM entries to CPU-RAM before evicting completely).
    """

    def __init__(
        self,
        *,
        device: torch.device | str,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        demote_tier: TierName | None = "cpu_int8",
        eviction_mode: str = "reuse_aware",
        int4_group_size: int = 32,
        use_pinned: bool = True,
        use_pipeline: bool = True,
    ):
        if eviction_mode not in ("lru", "reuse_aware"):
            raise ValueError(f"Unsupported eviction_mode: {eviction_mode}")
        self.device = torch.device(device)
        self.vram_budget_bytes = int(vram_budget_bytes)
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.demote_tier = demote_tier
        self.eviction_mode = eviction_mode
        self.int4_group_size = int4_group_size
        self.use_pinned = use_pinned
        self.use_pipeline = use_pipeline

        self.entries: dict[str, PoolEntry] = {}
        self.step = 0
        self.total_evictions = 0
        self.total_demotions = 0

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def vram_used_bytes(self) -> int:
        return sum(entry.stored.vram_bytes for entry in self.entries.values())

    @property
    def ram_used_bytes(self) -> int:
        return sum(entry.stored.ram_bytes for entry in self.entries.values())

    @property
    def vram_free_bytes(self) -> int:
        return max(self.vram_budget_bytes - self.vram_used_bytes, 0)

    @property
    def ram_free_bytes(self) -> int:
        return max(self.ram_budget_bytes - self.ram_used_bytes, 0)

    def clear(self) -> None:
        self.entries.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _victim_key(self, entry: PoolEntry) -> tuple:
        if self.eviction_mode == "lru":
            return (entry.last_access_step, entry.doc_id)
        # Reuse-aware: evict/demote entries with lowest remaining expected reuse first,
        # breaking ties by oldest access (LRU).
        return (entry.remaining_expected_reuse, entry.last_access_step, entry.doc_id)

    def _ensure_ram_space(self, needed_bytes: int, exclude_doc_id: str | None = None) -> bool:
        if needed_bytes > self.ram_budget_bytes:
            return False
        while self.ram_used_bytes + needed_bytes > self.ram_budget_bytes:
            cpu_entries = [
                e for e in self.entries.values() if e.stored.ram_bytes > 0 and e.doc_id != exclude_doc_id
            ]
            if not cpu_entries:
                return False
            victim = min(cpu_entries, key=self._victim_key)
            del self.entries[victim.doc_id]
            self.total_evictions += 1
        return True

    def _ensure_vram_space(
        self, needed_bytes: int, incoming_priority: float | None = None, exclude_doc_id: str | None = None
    ) -> tuple[bool, float]:
        """Make room in VRAM by demoting victims to CPU RAM (if configured) or evicting."""
        if needed_bytes > self.vram_budget_bytes:
            return False, 0.0
        demotion_ms = 0.0
        while self.vram_used_bytes + needed_bytes > self.vram_budget_bytes:
            vram_entries = [
                e for e in self.entries.values() if e.stored.vram_bytes > 0 and e.doc_id != exclude_doc_id
            ]
            if not vram_entries:
                return False, demotion_ms
            victim = min(vram_entries, key=self._victim_key)
            # In reuse-aware mode, do not displace a hotter VRAM entry for a colder incoming doc.
            if (
                self.eviction_mode == "reuse_aware"
                and incoming_priority is not None
                and victim.remaining_expected_reuse > incoming_priority
            ):
                return False, demotion_ms
            # Try demoting the victim to CPU RAM before dropping it completely.
            can_demote = (
                self.demote_tier is not None
                and self.ram_budget_bytes > 0
                and (self.eviction_mode != "reuse_aware" or victim.remaining_expected_reuse >= 1.0)
            )
            if can_demote:
                est_cpu_bytes = (
                    victim.stored.total_bytes
                    if self.demote_tier == "cpu_fp16" or victim.stored.precision == "int8"
                    else int(victim.stored.total_bytes * 0.55)
                )
                if self._ensure_ram_space(est_cpu_bytes, exclude_doc_id=victim.doc_id):
                    self._sync()
                    t0 = perf_counter()
                    demoted = convert_stored_cache(
                        victim.stored,
                        self.demote_tier,
                        device=self.device,
                        use_pinned=self.use_pinned,
                        use_pipeline=self.use_pipeline,
                    )
                    self._sync()
                    demotion_ms += (perf_counter() - t0) * 1000.0
                    victim.stored = demoted
                    self.total_demotions += 1
                    continue
            del self.entries[victim.doc_id]
            self.total_evictions += 1
        return True, demotion_ms

    def admit(
        self,
        doc_id: str,
        live_cache: DynamicCache,
        tier: TierName,
        expected_reuse: float,
        *,
        fallback_cpu_tier: TierName | None = None,
    ) -> tuple[TierName | None, float, float]:
        """Store `live_cache` in `tier` (or demote/fallback if VRAM is full of hotter docs).

        Returns (actual_admitted_tier, encode_ms, demotion_ms).
        """
        if tier == "recompute" or tier not in STORED_TIERS:
            return None, 0.0, 0.0

        remaining = max(expected_reuse - 1.0, 0.0)
        self._sync()
        t0 = perf_counter()
        encoded = encode_cache(
            live_cache,
            tier,
            int4_group_size=self.int4_group_size,
            use_pinned=self.use_pinned,
            use_pipeline=self.use_pipeline,
        )
        self._sync()
        encode_ms = (perf_counter() - t0) * 1000.0
        demotion_ms = 0.0

        if encoded.vram_bytes > 0:
            ok, demotion_ms = self._ensure_vram_space(
                encoded.vram_bytes, incoming_priority=remaining, exclude_doc_id=doc_id
            )
            if not ok:
                # Could not fit in VRAM (e.g., VRAM full of hotter entries) -> fallback to CPU tier if allowed.
                del encoded
                if fallback_cpu_tier is not None and self.ram_budget_bytes > 0:
                    return self.admit(
                        doc_id, live_cache, fallback_cpu_tier, expected_reuse, fallback_cpu_tier=None
                    )
                return None, encode_ms, demotion_ms
        elif encoded.ram_bytes > 0:
            if not self._ensure_ram_space(encoded.ram_bytes, exclude_doc_id=doc_id):
                del encoded
                return None, encode_ms, demotion_ms

        self.entries[doc_id] = PoolEntry(
            doc_id=doc_id,
            stored=encoded,
            expected_reuse=expected_reuse,
            remaining_expected_reuse=remaining,
            last_access_step=self.step,
            hits=0,
        )
        return encoded.tier, encode_ms, demotion_ms

    def serve_request(
        self,
        *,
        runner,
        doc_id: str,
        context_ids: torch.Tensor,
        question_ids: torch.Tensor,
        max_new_tokens: int,
        expected_reuse: float,
        choose_tier: Callable[[int, float, int, int], tuple[TierName, TierName | None]],
    ) -> RequestEvent:
        """Execute one live request against the pool, measuring all latency & memory phases.

        `choose_tier(context_tokens, expected_reuse, vram_free_bytes, ram_free_bytes)`
        returns `(primary_tier, fallback_cpu_tier)`.
        """
        self.step += 1
        context_tokens = int(context_ids.shape[1])
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        prefill_ms = 0.0
        encode_ms = 0.0
        reload_ms = 0.0
        demotion_ms = 0.0
        admitted_tier: TierName | None = None

        entry = self.entries.get(doc_id)
        if entry is not None:
            # Cache HIT! Materialize from stored tier into a disposable DynamicCache.
            hit = True
            tier_used = entry.stored.tier
            self._sync()
            t0 = perf_counter()
            live_cache = materialize_cache(entry.stored, device=self.device, use_pipeline=self.use_pipeline)
            self._sync()
            reload_ms = (perf_counter() - t0) * 1000.0

            answer_timing = runner.generate_answer(
                question_ids, live_cache, context_length=entry.stored.context_length, max_new_tokens=max_new_tokens
            )
            del live_cache
            entry.last_access_step = self.step
            entry.hits += 1
            entry.remaining_expected_reuse = max(entry.remaining_expected_reuse - 1.0, 0.0)
            ttft_ms = reload_ms + answer_timing.question_first_ms
            total_ms = reload_ms + answer_timing.answer_ms
        else:
            # Cache MISS: prefill document, admit to chosen tier, then answer.
            hit = False
            primary_tier, fallback_cpu_tier = choose_tier(
                context_tokens, expected_reuse, self.vram_free_bytes, self.ram_free_bytes
            )
            live_cache, prefill_ms = runner.prefill(context_ids)
            admitted_tier, encode_ms, demotion_ms = self.admit(
                doc_id, live_cache, primary_tier, expected_reuse, fallback_cpu_tier=fallback_cpu_tier
            )
            tier_used = admitted_tier if admitted_tier is not None else "recompute"
            # Answer the initial miss request using the freshly prefilled cache on GPU;
            # subsequent hits reload/dequantize from the stored tier entry.
            answer_timing = runner.generate_answer(
                question_ids, live_cache, context_length=context_tokens, max_new_tokens=max_new_tokens
            )
            del live_cache
            ttft_ms = prefill_ms + encode_ms + demotion_ms + answer_timing.question_first_ms
            total_ms = prefill_ms + encode_ms + demotion_ms + answer_timing.answer_ms

        peak_alloc = int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else 0
        return RequestEvent(
            step=self.step,
            doc_id=doc_id,
            context_tokens=context_tokens,
            hit=hit,
            tier_used=tier_used,
            admitted_tier=admitted_tier,
            prefill_ms=prefill_ms,
            encode_ms=encode_ms,
            reload_ms=reload_ms,
            demotion_ms=demotion_ms,
            question_first_ms=answer_timing.question_first_ms,
            decode_ms=answer_timing.decode_ms,
            answer_ms=answer_timing.answer_ms,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            vram_pool_bytes=self.vram_used_bytes,
            ram_pool_bytes=self.ram_used_bytes,
            peak_gpu_allocated_bytes=peak_alloc,
            output_tokens=answer_timing.output_tokens,
            answer=answer_timing.answer,
        )
