"""CPU loopback TCP tests for raw binary framing and StoredKVCache network serialization."""

import socket
import threading

import torch

from src.kv_codecs import build_dynamic_cache, encode_cache
from src.kv_net import deserialize_stored_cache, recv_message, rpc_call, send_message, serialize_stored_cache


def _dummy_cache():
    gen = torch.Generator().manual_seed(7)
    layers = [
        (
            torch.randn((1, 8, 64, 64), dtype=torch.float16, generator=gen),
            torch.randn((1, 8, 64, 64), dtype=torch.float16, generator=gen),
        )
        for _ in range(3)
    ]
    return build_dynamic_cache(layers)


def test_loopback_tcp_framing_roundtrip_all_tiers():
    cache = _dummy_cache()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]

    def server_thread():
        for _ in range(5):
            conn, _ = srv.accept()
            with conn:
                hdr, _ = recv_message(conn)
                stored = encode_cache(cache, hdr["tier"], use_pinned=False, use_pipeline=False)
                meta, bufs = serialize_stored_cache(stored)
                send_message(conn, {"status": "ok", "kv_meta": meta, "payload_sizes": meta["payload_sizes"]}, bufs)

    t = threading.Thread(target=server_thread, daemon=True)
    t.start()

    try:
        for tier in ("vram_fp16", "vram_int8", "vram_int4", "cpu_int8", "cpu_fp16"):
            expected = encode_cache(cache, tier, use_pinned=False, use_pipeline=False)
            hdr, payloads = rpc_call("127.0.0.1", port, {"tier": tier})
            assert hdr["status"] == "ok"
            restored = deserialize_stored_cache(hdr["kv_meta"], payloads, use_pinned=False)
            assert restored.tier == expected.tier
            assert restored.context_length == expected.context_length
            assert restored.num_layers == expected.num_layers
            for l_exp, l_got in zip(expected.layers, restored.layers, strict=True):
                assert torch.equal(l_exp.k_data, l_got.k_data)
                assert torch.equal(l_exp.v_data, l_got.v_data)
                if l_exp.k_scale is not None:
                    assert torch.equal(l_exp.k_scale, l_got.k_scale)
                    assert torch.equal(l_exp.v_scale, l_got.v_scale)
                if l_exp.k_min is not None:
                    assert torch.equal(l_exp.k_min, l_got.k_min)
                    assert torch.equal(l_exp.v_min, l_got.v_min)
    finally:
        t.join(timeout=5.0)
        srv.close()
