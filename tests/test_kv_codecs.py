"""CPU unit tests for FP16/INT8/INT4 KV codecs, bit-packing, DynamicCache roundtrip, and pool eviction."""

import torch

from src.cache_pool import TieredKVCachePool
from src.kv_codecs import (
    build_dynamic_cache,
    convert_stored_cache,
    dequantize_int4,
    dequantize_int8,
    encode_cache,
    materialize_cache,
    quantize_int4,
    quantize_int8,
)


def _dummy_cache(num_layers: int = 4, num_kv_heads: int = 8, seq_len: int = 128, head_dim: int = 64):
    gen = torch.Generator().manual_seed(0)
    layers = [
        (
            torch.randn((1, num_kv_heads, seq_len, head_dim), dtype=torch.float16, generator=gen),
            torch.randn((1, num_kv_heads, seq_len, head_dim), dtype=torch.float16, generator=gen),
        )
        for _ in range(num_layers)
    ]
    return build_dynamic_cache(layers), layers


def test_int8_accuracy_and_compression():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn((1, 8, 256, 64), dtype=torch.float16, generator=gen)
    q, scale = quantize_int8(x)
    assert q.dtype == torch.int8
    restored = dequantize_int8(q, scale)
    assert restored.dtype == torch.float16
    assert restored.shape == x.shape
    max_err = (x.float() - restored.float()).abs().max().item()
    assert max_err < 0.05
    raw_bytes = x.numel() * x.element_size()
    comp_bytes = q.numel() * q.element_size() + scale.numel() * scale.element_size()
    assert raw_bytes / comp_bytes > 1.90


def test_int4_bitpacking_accuracy_and_compression():
    gen = torch.Generator().manual_seed(2)
    x = torch.randn((1, 8, 256, 64), dtype=torch.float16, generator=gen)
    packed, scale, xmin = quantize_int4(x, group_size=32)
    assert packed.dtype == torch.uint8
    assert packed.shape == (1, 8, 256, 2, 16)
    restored = dequantize_int4(packed, scale, xmin)
    assert restored.dtype == torch.float16
    assert restored.shape == x.shape
    mean_err = (x.float() - restored.float()).abs().mean().item()
    assert mean_err < 0.15
    raw_bytes = x.numel() * x.element_size()
    comp_bytes = (
        packed.numel() * packed.element_size()
        + scale.numel() * scale.element_size()
        + xmin.numel() * xmin.element_size()
    )
    assert raw_bytes / comp_bytes > 3.10


def test_encode_materialize_roundtrip_all_tiers():
    cache, orig_layers = _dummy_cache(num_layers=3, seq_len=64)
    fp16_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in orig_layers)

    for tier in ("vram_fp16", "vram_int8", "vram_int4", "cpu_fp16", "cpu_int8"):
        stored = encode_cache(cache, tier, use_pinned=False, use_pipeline=False)
        assert stored.context_length == 64
        assert stored.num_layers == 3
        if tier == "vram_fp16":
            assert stored.vram_bytes == fp16_bytes and stored.ram_bytes == 0
        elif tier == "vram_int8":
            assert stored.vram_bytes < fp16_bytes * 0.55 and stored.ram_bytes == 0
        elif tier == "vram_int4":
            assert stored.vram_bytes < fp16_bytes * 0.35 and stored.ram_bytes == 0
        elif tier == "cpu_fp16":
            assert stored.ram_bytes == fp16_bytes and stored.vram_bytes == 0
        elif tier == "cpu_int8":
            assert stored.ram_bytes < fp16_bytes * 0.55 and stored.vram_bytes == 0

        reloaded = materialize_cache(stored, device="cpu", use_pipeline=False)
        assert reloaded.get_seq_length(0) == 64
        # Mutating the materialized DynamicCache must NOT mutate the stored tensors.
        extra = torch.zeros((1, 8, 4, 64), dtype=torch.float16)
        reloaded.update(extra, extra, 0)
        assert reloaded.get_seq_length(0) == 68
        assert stored.layers[0].k_data.shape[2] == 64


def test_convert_stored_cache_demotion():
    cache, _ = _dummy_cache(num_layers=2, seq_len=64)
    vram_stored = encode_cache(cache, "vram_fp16", use_pinned=False, use_pipeline=False)
    cpu_int8 = convert_stored_cache(vram_stored, "cpu_int8", device="cpu", use_pinned=False, use_pipeline=False)
    assert cpu_int8.tier == "cpu_int8"
    assert cpu_int8.vram_bytes == 0
    assert cpu_int8.ram_bytes < vram_stored.vram_bytes * 0.55


def test_pool_reuse_aware_demotion_and_protection():
    cache_a, _ = _dummy_cache(num_layers=2, seq_len=64)
    cache_b, _ = _dummy_cache(num_layers=2, seq_len=64)
    cache_c, _ = _dummy_cache(num_layers=2, seq_len=64)
    one_doc_bytes = encode_cache(cache_a, "vram_fp16", use_pinned=False, use_pipeline=False).vram_bytes

    # Pool fits exactly 1 FP16 doc in VRAM and plenty in CPU RAM.
    pool = TieredKVCachePool(
        device="cpu",
        vram_budget_bytes=one_doc_bytes,
        ram_budget_bytes=one_doc_bytes * 10,
        demote_tier="cpu_int8",
        eviction_mode="reuse_aware",
        use_pinned=False,
        use_pipeline=False,
    )
    # Admit warm doc A (Q_hat=4 -> remaining=3).
    tier_a, _, _ = pool.admit("doc_a", cache_a, "vram_fp16", expected_reuse=4.0, fallback_cpu_tier="cpu_int8")
    assert tier_a == "vram_fp16"

    # Admit hotter doc B (Q_hat=10 -> remaining=9): should demote A to cpu_int8 and place B in vram_fp16!
    tier_b, _, _ = pool.admit("doc_b", cache_b, "vram_fp16", expected_reuse=10.0, fallback_cpu_tier="cpu_int8")
    assert tier_b == "vram_fp16"
    assert pool.entries["doc_a"].stored.tier == "cpu_int8"
    assert pool.total_demotions == 1

    # Admit colder doc C (Q_hat=3 -> remaining=2): must NOT evict hotter doc B (remaining=9); should fall back to cpu_int8!
    tier_c, _, _ = pool.admit("doc_c", cache_c, "vram_fp16", expected_reuse=3.0, fallback_cpu_tier="cpu_int8")
    assert tier_c == "cpu_int8"
    assert pool.entries["doc_b"].stored.tier == "vram_fp16"
    assert pool.vram_used_bytes <= one_doc_bytes


def test_bfloat16_codec_roundtrip():
    """Verify INT8 and INT4 codecs preserve bfloat16 (e.g., Qwen3-8B head_dim=128)."""
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((1, 8, 128, 128), dtype=torch.bfloat16, generator=gen)

    q8, s8 = quantize_int8(x)
    r8 = dequantize_int8(q8, s8)
    assert s8.dtype == torch.bfloat16
    assert r8.dtype == torch.bfloat16
    assert (x.float() - r8.float()).abs().mean().item() < 0.02

    p4, s4, m4 = quantize_int4(x, group_size=32)
    r4 = dequantize_int4(p4, s4, m4)
    assert s4.dtype == torch.bfloat16 and m4.dtype == torch.bfloat16
    assert r4.dtype == torch.bfloat16
    assert (x.float() - r4.float()).abs().mean().item() < 0.15


def test_prepare_inputs_forwards_chat_template_kwargs():
    """Verify model-specific chat_template_kwargs (e.g., enable_thinking=False) are forwarded."""
    from src.llm_runner import prepare_inputs

    captured = {}

    class DummyTokenizer:
        chat_template = "dummy"
        model_max_length = 40960

        def apply_chat_template(self, messages, **kwargs):
            captured.update(kwargs)
            return f"<user>{messages[0]['content']}</user><assistant>"

        def encode(self, text, return_tensors="pt", add_special_tokens=False):
            return torch.arange(1, len(text.split()) + 2, dtype=torch.long).unsqueeze(0)

    out = prepare_inputs(
        DummyTokenizer(),
        "Long document text here.",
        ["What happened?"],
        answer_prefix="Answer:",
        chat_template_kwargs={"enable_thinking": False},
    )
    assert captured["enable_thinking"] is False
    assert out["context_ids"].ndim == 2
    assert len(out["questions_ids"]) == 1
