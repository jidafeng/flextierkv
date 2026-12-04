"""KV-cache precision codecs (FP16, INT8, INT4) and CUDA-stream pipelined CPU-RAM offloading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from transformers import DynamicCache

TierName = Literal[
    "vram_fp16",
    "vram_int8",
    "vram_int4",
    "cpu_int8",
    "cpu_fp16",
    "recompute",
]

ALL_TIERS: tuple[TierName, ...] = (
    "vram_fp16",
    "vram_int8",
    "vram_int4",
    "cpu_int8",
    "cpu_fp16",
    "recompute",
)

STORED_TIERS: tuple[TierName, ...] = (
    "vram_fp16",
    "vram_int8",
    "vram_int4",
    "cpu_int8",
    "cpu_fp16",
)

TIER_PRECISION: dict[str, str] = {
    "vram_fp16": "fp16",
    "vram_int8": "int8",
    "vram_int4": "int4",
    "cpu_int8": "int8",
    "cpu_fp16": "fp16",
    "recompute": "fp16",
}

TIER_LOCATION: dict[str, str] = {
    "vram_fp16": "vram",
    "vram_int8": "vram",
    "vram_int4": "vram",
    "cpu_int8": "cpu",
    "cpu_fp16": "cpu",
    "recompute": "none",
}


def _tensor_nbytes(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    return int(tensor.numel() * tensor.element_size())


def _extract_layer_kv(cache: DynamicCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract (keys, values) tensors across Transformers 4.x and 5.x DynamicCache."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache, strict=True))


def build_dynamic_cache(layers_kv: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Wrap a list of (keys, values) tensors into a DynamicCache without extra copies."""
    cache = DynamicCache()
    for layer_idx, (keys, values) in enumerate(layers_kv):
        cache.update(keys, values, layer_idx)
    return cache


def quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token per-head INT8 quantization along the head_dim axis."""
    out_dtype = tensor.dtype if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float16
    abs_max = tensor.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max / 127.0).clamp(min=1e-8).to(out_dtype)
    quantized = torch.clamp(torch.round(tensor.to(torch.float32) / scale.to(torch.float32)), -127, 127).to(torch.int8)
    return quantized.contiguous(), scale.contiguous()


def dequantize_int8(quantized: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize symmetric per-token INT8 tensor back to scale.dtype (FP16/BF16)."""
    return (quantized.to(scale.dtype) * scale).contiguous()


def quantize_int4(tensor: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-group 4-bit quantization with 2-values-per-byte uint8 bit-packing."""
    head_dim = tensor.shape[-1]
    if head_dim % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by even group_size={group_size}.")
    out_dtype = tensor.dtype if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float16
    num_groups = head_dim // group_size
    grouped = tensor.reshape(*tensor.shape[:-1], num_groups, group_size).to(torch.float32)
    xmin = grouped.amin(dim=-1, keepdim=True)
    xmax = grouped.amax(dim=-1, keepdim=True)
    scale = ((xmax - xmin) / 15.0).clamp(min=1e-8)
    q = torch.clamp(torch.round((grouped - xmin) / scale), 0, 15).to(torch.uint8)
    packed = ((q[..., 0::2] << 4) | q[..., 1::2]).contiguous()
    return packed, scale.to(out_dtype).contiguous(), xmin.to(out_dtype).contiguous()


def dequantize_int4(packed: torch.Tensor, scale: torch.Tensor, xmin: torch.Tensor) -> torch.Tensor:
    """Unpack 4-bit uint8 tensor and dequantize back to scale.dtype (FP16/BF16)."""
    hi = ((packed >> 4) & 0x0F).to(scale.dtype)
    lo = (packed & 0x0F).to(scale.dtype)
    unpacked = torch.stack((hi, lo), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    restored = unpacked * scale + xmin
    return restored.reshape(*packed.shape[:-2], -1).contiguous()


@dataclass(frozen=True)
class LayerPayload:
    """Compressed/offloaded K and V representation for a single transformer layer."""

    k_data: torch.Tensor
    v_data: torch.Tensor
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None
    k_min: torch.Tensor | None = None
    v_min: torch.Tensor | None = None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            t for t in (self.k_data, self.v_data, self.k_scale, self.v_scale, self.k_min, self.v_min) if t is not None
        )

    def nbytes(self) -> int:
        return sum(_tensor_nbytes(t) for t in self.tensors())

    def to_cpu(self, *, pinned: bool, non_blocking: bool) -> LayerPayload:
        def move(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            if pinned and t.is_cuda:
                dst = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
                dst.copy_(t, non_blocking=non_blocking)
                return dst
            cpu_t = t.to("cpu", non_blocking=non_blocking)
            return cpu_t.pin_memory() if pinned and not cpu_t.is_pinned() else cpu_t

        return LayerPayload(
            k_data=move(self.k_data),
            v_data=move(self.v_data),
            k_scale=move(self.k_scale),
            v_scale=move(self.v_scale),
            k_min=move(self.k_min),
            v_min=move(self.v_min),
        )

    def to_device(self, device: torch.device | str, *, non_blocking: bool) -> LayerPayload:
        def move(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return t.to(device, non_blocking=non_blocking)

        return LayerPayload(
            k_data=move(self.k_data),
            v_data=move(self.v_data),
            k_scale=move(self.k_scale),
            v_scale=move(self.v_scale),
            k_min=move(self.k_min),
            v_min=move(self.v_min),
        )


@dataclass
class StoredKVCache:
    """A document KV cache persisted in one specific memory/precision tier."""

    tier: TierName
    context_length: int
    layers: list[LayerPayload]
    int4_group_size: int = 32

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def precision(self) -> str:
        return TIER_PRECISION[self.tier]

    @property
    def location(self) -> str:
        return TIER_LOCATION[self.tier]

    @property
    def total_bytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    @property
    def vram_bytes(self) -> int:
        return self.total_bytes if self.location == "vram" else 0

    @property
    def ram_bytes(self) -> int:
        return self.total_bytes if self.location == "cpu" else 0


def _encode_layer_on_device(
    keys: torch.Tensor, values: torch.Tensor, precision: str, int4_group_size: int
) -> LayerPayload:
    if precision == "fp16":
        return LayerPayload(k_data=keys.detach().contiguous(), v_data=values.detach().contiguous())
    if precision == "int8":
        kq, ks = quantize_int8(keys)
        vq, vs = quantize_int8(values)
        return LayerPayload(k_data=kq, v_data=vq, k_scale=ks, v_scale=vs)
    if precision == "int4":
        kp, ks, km = quantize_int4(keys, group_size=int4_group_size)
        vp, vs, vm = quantize_int4(values, group_size=int4_group_size)
        return LayerPayload(k_data=kp, v_data=vp, k_scale=ks, v_scale=vs, k_min=km, v_min=vm)
    raise ValueError(f"Unsupported precision: {precision}")


def _decode_layer_on_device(payload: LayerPayload, precision: str) -> tuple[torch.Tensor, torch.Tensor]:
    if precision == "fp16":
        return payload.k_data, payload.v_data
    if precision == "int8":
        return dequantize_int8(payload.k_data, payload.k_scale), dequantize_int8(payload.v_data, payload.v_scale)
    if precision == "int4":
        return (
            dequantize_int4(payload.k_data, payload.k_scale, payload.k_min),
            dequantize_int4(payload.v_data, payload.v_scale, payload.v_min),
        )
    raise ValueError(f"Unsupported precision: {precision}")


@torch.inference_mode()
def encode_cache(
    cache: DynamicCache,
    tier: TierName,
    *,
    int4_group_size: int = 32,
    use_pinned: bool = True,
    use_pipeline: bool = True,
) -> StoredKVCache:
    """Convert a live FP16 DynamicCache into a StoredKVCache for the requested tier.

    When offloading quantized KV to CPU RAM with use_pipeline=True on CUDA, uses two
    CUDA streams to overlap layer-(l+1) GPU quantization with layer-l D2H PCIe DMA.
    """
    if tier not in STORED_TIERS:
        raise ValueError(f"Cannot store cache in non-persistent tier '{tier}'.")
    layers_kv = _extract_layer_kv(cache)
    context_length = int(layers_kv[0][0].shape[2])
    precision = TIER_PRECISION[tier]
    location = TIER_LOCATION[tier]
    on_cuda = layers_kv[0][0].is_cuda

    if location == "vram":
        encoded = [_encode_layer_on_device(k, v, precision, int4_group_size) for k, v in layers_kv]
        return StoredKVCache(tier=tier, context_length=context_length, layers=encoded, int4_group_size=int4_group_size)

    # CPU-RAM offload path.
    if on_cuda and use_pipeline and use_pinned:
        device = layers_kv[0][0].device
        compute_stream = torch.cuda.current_stream(device)
        transfer_stream = torch.cuda.Stream(device=device)
        cpu_layers: list[LayerPayload] = []
        gpu_staging: list[LayerPayload] = []
        for keys, values in layers_kv:
            gpu_payload = _encode_layer_on_device(keys, values, precision, int4_group_size)
            ready = torch.cuda.Event()
            ready.record(compute_stream)
            gpu_staging.append(gpu_payload)
            with torch.cuda.stream(transfer_stream):
                transfer_stream.wait_event(ready)
                cpu_layers.append(gpu_payload.to_cpu(pinned=True, non_blocking=True))
        transfer_stream.synchronize()
        gpu_staging.clear()
        return StoredKVCache(tier=tier, context_length=context_length, layers=cpu_layers, int4_group_size=int4_group_size)

    # Serial offload path (used on CPU tests or for serial vs. pipelined ablation).
    gpu_encoded = [_encode_layer_on_device(k, v, precision, int4_group_size) for k, v in layers_kv]
    if on_cuda:
        torch.cuda.synchronize(layers_kv[0][0].device)
    cpu_layers = [payload.to_cpu(pinned=use_pinned, non_blocking=False) for payload in gpu_encoded]
    return StoredKVCache(tier=tier, context_length=context_length, layers=cpu_layers, int4_group_size=int4_group_size)


@torch.inference_mode()
def convert_stored_cache(
    stored: StoredKVCache,
    target_tier: TierName,
    device: torch.device | str,
    *,
    use_pinned: bool = True,
    use_pipeline: bool = True,
) -> StoredKVCache:
    """Demote or promote an existing StoredKVCache to target_tier without recomputing prefill."""
    if stored.tier == target_tier:
        return stored
    if target_tier not in STORED_TIERS:
        raise ValueError(f"Cannot convert to non-persistent tier '{target_tier}'.")
    # Fast path: same precision, just moving between VRAM and CPU RAM.
    if stored.precision == TIER_PRECISION[target_tier]:
        if TIER_LOCATION[target_tier] == "cpu":
            on_cuda = stored.layers[0].k_data.is_cuda
            if on_cuda and use_pipeline and use_pinned:
                transfer_stream = torch.cuda.Stream(device=stored.layers[0].k_data.device)
                transfer_stream.wait_stream(torch.cuda.current_stream(stored.layers[0].k_data.device))
                with torch.cuda.stream(transfer_stream):
                    cpu_layers = [layer.to_cpu(pinned=True, non_blocking=True) for layer in stored.layers]
                transfer_stream.synchronize()
            else:
                cpu_layers = [layer.to_cpu(pinned=use_pinned, non_blocking=False) for layer in stored.layers]
            return StoredKVCache(
                tier=target_tier,
                context_length=stored.context_length,
                layers=cpu_layers,
                int4_group_size=stored.int4_group_size,
            )
        gpu_layers = [layer.to_device(device, non_blocking=use_pinned) for layer in stored.layers]
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return StoredKVCache(
            tier=target_tier,
            context_length=stored.context_length,
            layers=gpu_layers,
            int4_group_size=stored.int4_group_size,
        )

    # General path: materialize to FP16 on device, then encode into target_tier.
    live_cache = materialize_cache(stored, device=device, use_pipeline=use_pipeline)
    return encode_cache(
        live_cache,
        target_tier,
        int4_group_size=stored.int4_group_size,
        use_pinned=use_pinned,
        use_pipeline=use_pipeline,
    )


@torch.inference_mode()
def materialize_cache(
    stored: StoredKVCache,
    device: torch.device | str,
    *,
    use_pipeline: bool = True,
) -> DynamicCache:
    """Materialize a StoredKVCache into a live FP16 DynamicCache on `device`.

    For CPU-offloaded quantized caches on CUDA with use_pipeline=True, uses two CUDA
    streams to overlap layer-(l+1) H2D PCIe DMA with layer-l GPU dequantization.
    """
    target_device = torch.device(device)
    precision = stored.precision

    if stored.location == "vram" and stored.layers[0].k_data.device == target_device:
        if precision == "fp16":
            return build_dynamic_cache([(layer.k_data, layer.v_data) for layer in stored.layers])
        layers_kv = [_decode_layer_on_device(layer, precision) for layer in stored.layers]
        return build_dynamic_cache(layers_kv)

    # CPU-offloaded cache reload path.
    if target_device.type == "cuda" and use_pipeline:
        compute_stream = torch.cuda.current_stream(target_device)
        transfer_stream = torch.cuda.Stream(device=target_device)
        layers_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        gpu_staged: list[LayerPayload] = []
        events: list[torch.cuda.Event] = []

        # Enqueue all layer H2D DMA transfers on transfer_stream first so PCIe stays saturated.
        with torch.cuda.stream(transfer_stream):
            for layer in stored.layers:
                staged = layer.to_device(target_device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(transfer_stream)
                gpu_staged.append(staged)
                events.append(ev)

        # Dequantize each layer on compute_stream as soon as its DMA event completes.
        for staged, ev in zip(gpu_staged, events, strict=True):
            compute_stream.wait_event(ev)
            layers_kv.append(_decode_layer_on_device(staged, precision))
        gpu_staged.clear()
        return build_dynamic_cache(layers_kv)

    # Serial reload path: copy all layers first, then dequantize.
    staged_all = [layer.to_device(target_device, non_blocking=False) for layer in stored.layers]
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    layers_kv = [_decode_layer_on_device(staged, precision) for staged in staged_all]
    return build_dynamic_cache(layers_kv)
