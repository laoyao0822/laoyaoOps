"""Public standard GQA Paged KV Cache Insert API (`paged_kv_cache_insert`).

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT
`.so` kernels via TVM-FFI with strict Fail-Fast contract checks, zero silent fallback,
zero `cutlass` runtime imports, zero view allocations, zero host-device sync, and
full CUDA Graph compatibility.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

__all__ = ["paged_kv_cache_insert"]

_INT32_MAX: int = (1 << 31) - 1
_MAX_F32: float = 3.4028234e38

_COPY_KEY: StaticKey = canonicalize_key(mode="copy")
_FUSED_KEY: StaticKey = canonicalize_key(mode="fused")


def _check_nonneg_last_contig(op: str, name: str, t: torch.Tensor) -> None:
    st = t.stride()
    if st[-1] != 1 or min(st) < 0:
        raise ValueError(
            f"{op}: {name} must have stride(-1)==1 and non-negative strides, got {st}"
        )


def paged_kv_cache_insert(
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    *,
    kv: Optional[torch.Tensor] = None,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    block_stride: Optional[int] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    rms_norm_eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    is_neox: bool = True,
    v_scale: Optional[float] = None,
) -> None:
    """Insert GQA BF16 K/V into a paged KV cache in-place, with optional fused K-RMSNorm + RoPE + v_scale.

    Supports single-layer (`[T, H_kv, D]` or `[T, 2, H_kv, D]`) and multi-layer grouped
    (`[L, T, H_kv, D]` or token-major `[T, L, 2, H_kv, D]`) zero-copy strided inputs,
    unified `kv_cache` or separated `(k_cache, v_cache)`, `int32`/`int64` `slot_mapping`
    (`slot < 0` skips; `slot == 0` padding sink), and full CUDA Graph compatibility.
    """
    op = "paged_kv_cache_insert"

    # 1. Validate inputs directly without creating temporary PyTorch views.
    if kv is not None:
        if k is not None or v is not None:
            raise ValueError(f"{op}: provide either (k, v) or kv, not both")
        if not isinstance(kv, torch.Tensor) or not kv.is_cuda or kv.dtype != torch.bfloat16:
            raise ValueError(f"{op}: kv must be a CUDA bfloat16 tensor")
        _check_nonneg_last_contig(op, "kv", kv)
        dev = kv.device
        ndim = kv.ndim
        if ndim == 4:
            num_tokens, kv_dim, num_kv_heads, head_dim = kv.shape
            if kv_dim != 2:
                raise ValueError(f"{op}: 4D kv must be [T, 2, H_kv, D], got {tuple(kv.shape)}")
            grouped = False
            num_layers = 1
        elif ndim == 5:
            num_tokens, num_layers, kv_dim, num_kv_heads, head_dim = kv.shape
            if kv_dim != 2:
                raise ValueError(f"{op}: 5D kv must be [T, L, 2, H_kv, D], got {tuple(kv.shape)}")
            grouped = True
        else:
            raise ValueError(f"{op}: kv must be 4D [T, 2, H_kv, D] or 5D [T, L, 2, H_kv, D], got ndim={ndim}")
        k_in = kv
        v_in = kv
        is_merged_in = 1
    else:
        if k is None or v is None:
            raise ValueError(f"{op}: provide either both (k, v) or kv")
        if not isinstance(k, torch.Tensor) or not k.is_cuda or k.dtype != torch.bfloat16:
            raise ValueError(f"{op}: k must be a CUDA bfloat16 tensor")
        dev = k.device
        if not isinstance(v, torch.Tensor) or v.device != dev or v.dtype != torch.bfloat16:
            raise ValueError(f"{op}: v must be a CUDA bfloat16 tensor on {dev}")
        if k.shape != v.shape:
            raise ValueError(f"{op}: k shape {tuple(k.shape)} must match v shape {tuple(v.shape)}")
        _check_nonneg_last_contig(op, "k", k)
        _check_nonneg_last_contig(op, "v", v)
        ndim = k.ndim
        if ndim == 3:
            num_tokens, num_kv_heads, head_dim = k.shape
            grouped = False
            num_layers = 1
        elif ndim == 4:
            num_layers, num_tokens, num_kv_heads, head_dim = k.shape
            grouped = True
        else:
            raise ValueError(f"{op}: k and v must be 3D [T, H_kv, D] or 4D [L, T, H_kv, D], got ndim={ndim}")
        k_in = k
        v_in = v
        is_merged_in = 0

    if num_layers > _INT32_MAX or num_tokens > _INT32_MAX:
        raise ValueError(f"{op}: (L={num_layers}, T={num_tokens}) exceeds int32 limit")
    if num_kv_heads < 1 or num_kv_heads > _INT32_MAX:
        raise ValueError(f"{op}: H_kv must be in [1, {_INT32_MAX}], got {num_kv_heads}")
    if head_dim <= 0 or (head_dim & 7) != 0 or head_dim > _INT32_MAX:
        raise ValueError(f"{op}: head_dim D must be > 0 and divisible by 8, got {head_dim}")

    # 2. Validate cache directly without creating temporary views.
    if kv_cache is not None:
        if k_cache is not None or v_cache is not None:
            raise ValueError(f"{op}: provide either kv_cache or (k_cache, v_cache), not both")
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.device != dev or kv_cache.dtype != torch.bfloat16:
            raise ValueError(f"{op}: kv_cache must be a CUDA bfloat16 tensor on {dev}")
        _check_nonneg_last_contig(op, "kv_cache", kv_cache)
        if grouped:
            if kv_cache.ndim != 6:
                raise ValueError(f"{op}: grouped kv_cache must be 6D, got ndim={kv_cache.ndim}")
            c_l, num_blocks, c_kv, cache_page_size, c_h, c_d = kv_cache.shape
            if c_l != num_layers or c_kv != 2 or c_h != num_kv_heads or c_d != head_dim:
                raise ValueError(
                    f"{op}: grouped kv_cache must be [{num_layers}, B, 2, P, {num_kv_heads}, {head_dim}], "
                    f"got {tuple(kv_cache.shape)}"
                )
        else:
            if kv_cache.ndim != 5:
                raise ValueError(f"{op}: single-layer kv_cache must be 5D, got ndim={kv_cache.ndim}")
            num_blocks, c_kv, cache_page_size, c_h, c_d = kv_cache.shape
            if c_kv != 2 or c_h != num_kv_heads or c_d != head_dim:
                raise ValueError(
                    f"{op}: single-layer kv_cache must be [B, 2, P, {num_kv_heads}, {head_dim}], "
                    f"got {tuple(kv_cache.shape)}"
                )
        kc_in = kv_cache
        vc_in = kv_cache
        is_unified_cache = 1
    else:
        if k_cache is None or v_cache is None:
            raise ValueError(f"{op}: provide either kv_cache or both (k_cache, v_cache)")
        if (
            not isinstance(k_cache, torch.Tensor)
            or k_cache.device != dev
            or k_cache.dtype != torch.bfloat16
            or not isinstance(v_cache, torch.Tensor)
            or v_cache.device != dev
            or v_cache.dtype != torch.bfloat16
        ):
            raise ValueError(f"{op}: k_cache and v_cache must be CUDA bfloat16 tensors on {dev}")
        if k_cache.shape != v_cache.shape:
            raise ValueError(
                f"{op}: k_cache shape {tuple(k_cache.shape)} must match v_cache shape {tuple(v_cache.shape)}"
            )
        _check_nonneg_last_contig(op, "k_cache", k_cache)
        _check_nonneg_last_contig(op, "v_cache", v_cache)
        if grouped:
            if k_cache.ndim != 5:
                raise ValueError(f"{op}: grouped k_cache/v_cache must be 5D, got ndim={k_cache.ndim}")
            c_l, num_blocks, cache_page_size, c_h, c_d = k_cache.shape
            if c_l != num_layers or c_h != num_kv_heads or c_d != head_dim:
                raise ValueError(
                    f"{op}: grouped k_cache/v_cache must be [{num_layers}, B, P, {num_kv_heads}, {head_dim}], "
                    f"got {tuple(k_cache.shape)}"
                )
        else:
            if k_cache.ndim != 4:
                raise ValueError(f"{op}: single-layer k_cache/v_cache must be 4D, got ndim={k_cache.ndim}")
            num_blocks, cache_page_size, c_h, c_d = k_cache.shape
            if c_h != num_kv_heads or c_d != head_dim:
                raise ValueError(
                    f"{op}: single-layer k_cache/v_cache must be [B, P, {num_kv_heads}, {head_dim}], "
                    f"got {tuple(k_cache.shape)}"
                )
        kc_in = k_cache
        vc_in = v_cache
        is_unified_cache = 0

    if num_blocks < 1 or cache_page_size < 1 or cache_page_size > _INT32_MAX:
        raise ValueError(
            f"{op}: cache requires num_blocks >= 1 and 1 <= page_size <= {_INT32_MAX}, "
            f"got num_blocks={num_blocks}, page_size={cache_page_size}"
        )

    if page_size is not None:
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
            raise ValueError(f"{op}: page_size must be a positive int, got {page_size!r}")
        if page_size != cache_page_size:
            raise ValueError(
                f"{op}: page_size ({page_size}) does not match cache page dim ({cache_page_size})"
            )

    if block_stride is not None:
        if isinstance(block_stride, bool) or not isinstance(block_stride, int) or block_stride < 0:
            raise ValueError(f"{op}: block_stride must be a non-negative int, got {block_stride!r}")
        blk_stride_override = block_stride
    else:
        blk_stride_override = -1

    # 3. Validate slot_mapping.
    if slot_mapping is None or not isinstance(slot_mapping, torch.Tensor) or slot_mapping.device != dev:
        raise ValueError(f"{op}: slot_mapping must be a CUDA tensor on {dev}")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{op}: slot_mapping must be int32 or int64, got {slot_mapping.dtype}")
    s_st = slot_mapping.stride()
    if min(s_st) < 0:
        raise ValueError(f"{op}: slot_mapping strides must be non-negative, got {s_st}")
    if slot_mapping.ndim == 1:
        if slot_mapping.size(0) != num_tokens:
            raise ValueError(
                f"{op}: 1D slot_mapping must have length {num_tokens}, got {tuple(slot_mapping.shape)}"
            )
    elif grouped and slot_mapping.ndim == 2:
        if slot_mapping.shape != (num_layers, num_tokens):
            raise ValueError(
                f"{op}: 2D slot_mapping must have shape ({num_layers}, {num_tokens}), "
                f"got {tuple(slot_mapping.shape)}"
            )
    else:
        expected = "[T] or [L, T]" if grouped else "[T]"
        raise ValueError(f"{op}: slot_mapping must be {expected}, got ndim={slot_mapping.ndim}")

    if (positions is None) != (cos_sin_cache is None):
        raise ValueError(f"{op}: positions and cos_sin_cache must both be provided or both be None")
    if not isinstance(is_neox, bool):
        raise ValueError(f"{op}: is_neox must be a bool, got {type(is_neox).__name__}")

    has_k_norm = k_norm_weight is not None
    has_rope = positions is not None
    has_v_scale = v_scale is not None

    if not (has_k_norm or has_rope or has_v_scale):
        fn = require_aot_kernel(op, _COPY_KEY, device_index=dev.index)
        if num_tokens == 0 or num_layers == 0:
            return
        fn(k_in, v_in, kc_in, vc_in, slot_mapping, blk_stride_override, is_merged_in, is_unified_cache)
        return

    # 4. Validate fused parameters strictly before dispatch.
    if has_k_norm:
        assert k_norm_weight is not None
        if (
            not isinstance(k_norm_weight, torch.Tensor)
            or k_norm_weight.device != dev
            or k_norm_weight.dtype != torch.bfloat16
            or not k_norm_weight.is_contiguous()
        ):
            raise ValueError(f"{op}: k_norm_weight must be contiguous CUDA bfloat16 on {dev}")
        expected_w_shape = (num_layers, head_dim) if grouped else (head_dim,)
        if k_norm_weight.shape != expected_w_shape:
            raise ValueError(
                f"{op}: k_norm_weight must have shape {expected_w_shape}, got {tuple(k_norm_weight.shape)}"
            )
        if isinstance(rms_norm_eps, bool) or not isinstance(rms_norm_eps, (int, float)):
            raise ValueError(f"{op}: rms_norm_eps must be a float, got {type(rms_norm_eps).__name__}")
        eps_val = float(rms_norm_eps)
        if not (math.isfinite(eps_val) and 0.0 <= eps_val <= _MAX_F32):
            raise ValueError(f"{op}: rms_norm_eps must be finite in [0, {_MAX_F32}], got {rms_norm_eps}")
        w_arg = k_norm_weight
    else:
        w_arg = k_in
        eps_val = 0.0

    if has_rope:
        assert positions is not None and cos_sin_cache is not None
        if (
            not isinstance(positions, torch.Tensor)
            or positions.device != dev
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.ndim != 1
            or positions.size(0) != num_tokens
            or positions.stride(0) < 0
        ):
            raise ValueError(f"{op}: positions must be 1D [{num_tokens}] int32/int64 CUDA tensor on {dev}")
        if (
            not isinstance(cos_sin_cache, torch.Tensor)
            or cos_sin_cache.device != dev
            or cos_sin_cache.dtype not in (torch.bfloat16, torch.float32)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.stride(1) != 1
            or cos_sin_cache.stride(0) < 0
        ):
            raise ValueError(
                f"{op}: cos_sin_cache must be 2D [max_pos, rotary_dim] bf16/fp32 CUDA tensor on {dev}"
            )
        rotary_dim = cos_sin_cache.size(1)
        if rotary_dim <= 0 or (rotary_dim & 1) != 0 or rotary_dim > head_dim:
            raise ValueError(
                f"{op}: cos_sin_cache.size(1) ({rotary_dim}) must be positive even <= head_dim ({head_dim})"
            )
        if num_tokens > 0 and num_layers > 0 and cos_sin_cache.size(0) < 1:
            raise ValueError(f"{op}: cos_sin_cache.size(0) must be >= 1 when T > 0")
        pos_arg = positions
        cache_arg = cos_sin_cache
    else:
        pos_arg = slot_mapping
        cache_arg = k_in

    if has_v_scale:
        if isinstance(v_scale, bool) or not isinstance(v_scale, (int, float)):
            raise ValueError(f"{op}: v_scale must be a finite float, got {v_scale!r}")
        v_scale_val = float(v_scale)
        if not math.isfinite(v_scale_val):
            raise ValueError(f"{op}: v_scale must be finite, got {v_scale!r}")
    else:
        v_scale_val = 1.0

    fn = require_aot_kernel(op, _FUSED_KEY, device_index=dev.index)
    if num_tokens == 0 or num_layers == 0:
        return

    fn(
        k_in,
        v_in,
        kc_in,
        vc_in,
        slot_mapping,
        blk_stride_override,
        is_merged_in,
        is_unified_cache,
        w_arg,
        1 if has_k_norm else 0,
        eps_val,
        pos_arg,
        cache_arg,
        1 if has_rope else 0,
        1 if is_neox else 0,
        1 if has_v_scale else 0,
        v_scale_val,
    )
