"""Zero-copy raw binary TCP framing for transferring StoredKVCache over 10 Gbps Ethernet."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

import torch

from src.kv_codecs import LayerPayload, StoredKVCache, TierName

_DTYPE_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.float32: "float32",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}

_HEADER_FMT = "!I"  # 4-byte unsigned big-endian JSON header length


def configure_tcp_socket(sock: socket.socket) -> None:
    """Tune TCP socket for low-latency high-throughput 10 Gbps transfers."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 4 * 1024 * 1024)
        except OSError:
            pass


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        chunk = sock.recv_into(view[received:], nbytes - received)
        if chunk == 0:
            raise ConnectionError(f"Socket closed early ({received}/{nbytes} bytes received).")
        received += chunk
    return buf


def send_message(sock: socket.socket, header: dict[str, Any], buffers: list[memoryview] | None = None) -> int:
    """Send a JSON header followed by optional raw binary tensor buffers. Returns total bytes sent."""
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(_HEADER_FMT, len(header_bytes)))
    sock.sendall(header_bytes)
    total = 4 + len(header_bytes)
    if buffers:
        for buf in buffers:
            sock.sendall(buf)
            total += len(buf)
    return total


def recv_message(sock: socket.socket) -> tuple[dict[str, Any], list[bytearray]]:
    """Receive a JSON header and any declared binary payload buffers (`payload_sizes`)."""
    raw_len = _recv_exact(sock, 4)
    (header_len,) = struct.unpack(_HEADER_FMT, raw_len)
    header = json.loads(_recv_exact(sock, header_len).decode("utf-8"))
    payloads = [_recv_exact(sock, int(sz)) for sz in header.get("payload_sizes", [])]
    return header, payloads


def serialize_stored_cache(stored: StoredKVCache) -> tuple[dict[str, Any], list[memoryview]]:
    """Pack a StoredKVCache into metadata + contiguous CPU raw byte views."""
    layer_meta: list[dict[str, Any]] = []
    buffers: list[memoryview] = []
    payload_sizes: list[int] = []

    def pack_tensor(t: torch.Tensor | None) -> dict[str, Any] | None:
        if t is None:
            return None
        cpu_t = t.detach().to("cpu", non_blocking=False).contiguous()
        raw = cpu_t.view(torch.uint8).numpy()
        mv = memoryview(raw).cast("B")
        buffers.append(mv)
        payload_sizes.append(len(mv))
        return {"shape": list(cpu_t.shape), "dtype": _DTYPE_TO_STR[cpu_t.dtype], "nbytes": len(mv)}

    for layer in stored.layers:
        layer_meta.append(
            {
                "k_data": pack_tensor(layer.k_data),
                "v_data": pack_tensor(layer.v_data),
                "k_scale": pack_tensor(layer.k_scale),
                "v_scale": pack_tensor(layer.v_scale),
                "k_min": pack_tensor(layer.k_min),
                "v_min": pack_tensor(layer.v_min),
            }
        )

    meta = {
        "tier": stored.tier,
        "context_length": stored.context_length,
        "int4_group_size": stored.int4_group_size,
        "layers": layer_meta,
        "payload_sizes": payload_sizes,
    }
    return meta, buffers


def deserialize_stored_cache(
    meta: dict[str, Any],
    payloads: list[bytearray],
    *,
    target_tier: TierName | None = None,
    use_pinned: bool = False,
) -> StoredKVCache:
    """Reconstruct a CPU StoredKVCache from received metadata and raw bytearrays."""
    idx = 0

    def unpack_tensor(spec: dict[str, Any] | None) -> torch.Tensor | None:
        nonlocal idx
        if spec is None:
            return None
        raw_buf = payloads[idx]
        idx += 1
        dtype = _STR_TO_DTYPE[spec["dtype"]]
        t = torch.frombuffer(raw_buf, dtype=dtype).reshape(spec["shape"]).clone()
        if use_pinned and torch.cuda.is_available():
            t = t.pin_memory()
        return t

    layers = []
    for lspec in meta["layers"]:
        layers.append(
            LayerPayload(
                k_data=unpack_tensor(lspec["k_data"]),
                v_data=unpack_tensor(lspec["v_data"]),
                k_scale=unpack_tensor(lspec["k_scale"]),
                v_scale=unpack_tensor(lspec["v_scale"]),
                k_min=unpack_tensor(lspec["k_min"]),
                v_min=unpack_tensor(lspec["v_min"]),
            )
        )

    tier: TierName = target_tier or meta["tier"]
    return StoredKVCache(
        tier=tier,
        context_length=int(meta["context_length"]),
        layers=layers,
        int4_group_size=int(meta.get("int4_group_size", 32)),
    )


def rpc_call(
    host: str,
    port: int,
    header: dict[str, Any],
    buffers: list[memoryview] | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], list[bytearray]]:
    """Open a tuned TCP connection, issue one RPC, and return the response."""
    with socket.create_connection((host, int(port)), timeout=timeout) as sock:
        configure_tcp_socket(sock)
        send_message(sock, header, buffers)
        return recv_message(sock)
