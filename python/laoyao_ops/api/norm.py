"""Public normalization operator APIs (RMSNorm, Fused-Add-RMSNorm).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
Supports ANY dynamic `H > 0, H % 8 == 0` and ANY dynamic `T >= 0` (hot-path
static `H` specializations are selected transparently internally).
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

_INT32_MAX = (1 << 31) - 1
_STATIC_FAST_HIDDEN_SIZES: tuple[int, ...] = (128, 512, 1536, 3584, 7168)
_STATIC_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_FAST_HIDDEN_SIZES
}
_DYNAMIC_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")


def _select_norm_key(hidden_size: int, aligned_32b: bool) -> StaticKey:
    if aligned_32b and hidden_size in _STATIC_BF16_KEYS:
        return _STATIC_BF16_KEYS[hidden_size]
    return _DYNAMIC_BF16_KEY


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm over the last dimension of a contiguous BF16 CUDA tensor [..., H] (any H % 8 == 0).

    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"rmsnorm requires finite eps >= 0, got {eps}")
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("rmsnorm requires CUDA tensors")
    if x.device != weight.device:
        raise ValueError(f"x and weight must be on the same device, got {x.device} vs {weight.device}")
    if x.ndim < 2:
        raise ValueError(f"rmsnorm requires at least 2D input [..., H], got shape {tuple(x.shape)}")
    h = x.shape[-1]
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX:
        raise ValueError(f"rmsnorm requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if weight.shape != (h,):
        raise ValueError(f"weight must have shape ({h},), got {tuple(weight.shape)}")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(f"rmsnorm only supports torch.bfloat16, got x={x.dtype}, weight={weight.dtype}")
    if not (x.is_contiguous() and weight.is_contiguous()):
        raise ValueError("rmsnorm requires contiguous x and weight tensors")

    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out must match x in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("rmsnorm requires a contiguous out tensor")

    x_2d = x.view(-1, h)
    out_2d = out.view(-1, h)
    num_rows = x_2d.shape[0]
    if num_rows > _INT32_MAX:
        raise ValueError(f"rmsnorm supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        if (x_2d.data_ptr() & 15) != 0 or (weight.data_ptr() & 15) != 0 or (out_2d.data_ptr() & 15) != 0:
            raise ValueError("rmsnorm requires at least 16-byte aligned x, weight, and out tensors")
        aligned_32b = (
            (x_2d.data_ptr() & 31) == 0
            and (weight.data_ptr() & 31) == 0
            and (out_2d.data_ptr() & 31) == 0
        )
    else:
        aligned_32b = True

    key = _select_norm_key(h, aligned_32b)
    aot_fn = require_aot_kernel("rmsnorm", key, device_index=x.device.index)
    if num_rows == 0:
        return out

    aot_fn(x_2d, weight, out_2d, float(eps))
    return out


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place residual addition `residual += x` fused with RMSNorm, returning `(normed, residual)`.

    Supports any dynamic `H > 0, H % 8 == 0` and any `T >= 0`.
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"fused_add_rmsnorm requires finite eps >= 0, got {eps}")
    if not (x.is_cuda and residual.is_cuda and weight.is_cuda):
        raise ValueError("fused_add_rmsnorm requires CUDA tensors")
    if x.device != residual.device or x.device != weight.device:
        raise ValueError("x, residual, and weight must be on the same CUDA device")
    if x.ndim < 2:
        raise ValueError(
            f"fused_add_rmsnorm requires at least 2D input [..., H], got shape {tuple(x.shape)}"
        )
    if residual.shape != x.shape:
        raise ValueError(
            f"residual shape {tuple(residual.shape)} must match x shape {tuple(x.shape)}"
        )
    h = x.shape[-1]
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX:
        raise ValueError(
            f"fused_add_rmsnorm requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}"
        )
    if weight.shape != (h,):
        raise ValueError(f"weight must have shape ({h},), got {tuple(weight.shape)}")
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"fused_add_rmsnorm only supports torch.bfloat16, "
            f"got x={x.dtype}, residual={residual.dtype}, weight={weight.dtype}"
        )
    if not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()):
        raise ValueError("fused_add_rmsnorm requires contiguous x, residual, and weight tensors")

    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out must match x in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("fused_add_rmsnorm requires a contiguous out tensor")
        if _buffers_overlap(out, residual):
            raise ValueError("fused_add_rmsnorm out must not alias residual (residual is updated in-place)")

    x_2d = x.view(-1, h)
    res_2d = residual.view(-1, h)
    out_2d = out.view(-1, h)
    num_rows = x_2d.shape[0]
    if num_rows > _INT32_MAX:
        raise ValueError(f"fused_add_rmsnorm supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        if (
            (x_2d.data_ptr() & 15) != 0
            or (res_2d.data_ptr() & 15) != 0
            or (weight.data_ptr() & 15) != 0
            or (out_2d.data_ptr() & 15) != 0
        ):
            raise ValueError(
                "fused_add_rmsnorm requires at least 16-byte aligned x, residual, weight, and out tensors"
            )
        aligned_32b = (
            (x_2d.data_ptr() & 31) == 0
            and (res_2d.data_ptr() & 31) == 0
            and (weight.data_ptr() & 31) == 0
            and (out_2d.data_ptr() & 31) == 0
        )
    else:
        aligned_32b = True

    key = _select_norm_key(h, aligned_32b)
    aot_fn = require_aot_kernel("fused_add_rmsnorm", key, device_index=x.device.index)
    if num_rows == 0:
        return out, residual

    aot_fn(x_2d, res_2d, weight, out_2d, float(eps))
    return out, residual
