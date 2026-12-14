"""Public normalization operator APIs (`rmsnorm`, `fused_add_rmsnorm`, `layernorm_fp32`,
`fused_rmsnorm_gated`, `fused_q_kv_rmsnorm`, `fused_mtp_input`).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
Supports arbitrary dynamic hidden sizes and token counts (hot-path static
specializations are selected transparently internally).
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace

_INT32_MAX = (1 << 31) - 1
_MAX_F32 = 3.4028234e38
_STATIC_FAST_HIDDEN_SIZES: tuple[int, ...] = (64, 128, 512, 1024, 1536, 3584, 7168)
_STATIC_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_FAST_HIDDEN_SIZES
}
_DYNAMIC_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_STATIC_3D_FAST_HIDDEN_SIZES: tuple[int, ...] = (64, 128)
_STATIC_3D_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_3D_FAST_HIDDEN_SIZES
}
_FUSED_Q_KV_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16")
_FUSED_MTP_INPUT_KEYS: dict[torch.dtype, StaticKey] = {
    torch.int32: canonicalize_key(dtype="bf16", pos_dtype="int32"),
    torch.int64: canonicalize_key(dtype="bf16", pos_dtype="int64"),
}

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}
_LAYERNORM_KEYS: dict[tuple[torch.dtype, torch.dtype, int | str], StaticKey] = {
    (in_dt, out_dt, h): canonicalize_key(
        in_dtype=_DTYPE_NAMES[in_dt],
        out_dtype=_DTYPE_NAMES[out_dt],
        hidden_size=h,
    )
    for in_dt in (torch.bfloat16, torch.float32)
    for out_dt in (torch.bfloat16, torch.float32)
    for h in (128, "dynamic")
}
_RMSNORM_GATED_KEYS: dict[tuple[torch.dtype, str, int | str], StaticKey] = {
    (w_dt, act, h): canonicalize_key(
        dtype="bf16",
        weight_dtype=_DTYPE_NAMES[w_dt],
        activation=act,
        hidden_size=h,
    )
    for w_dt in (torch.bfloat16, torch.float32)
    for act in ("sigmoid", "silu")
    for h in (128, "dynamic")
}


def _select_norm_key(hidden_size: int, aligned_32b: bool) -> StaticKey:
    if aligned_32b and hidden_size in _STATIC_BF16_KEYS:
        return _STATIC_BF16_KEYS[hidden_size]
    return _DYNAMIC_BF16_KEY


def _select_3d_norm_key(hidden_size: int, aligned_32b: bool) -> StaticKey:
    if aligned_32b and hidden_size in _STATIC_3D_BF16_KEYS:
        return _STATIC_3D_BF16_KEYS[hidden_size]
    return _DYNAMIC_BF16_KEY


def _validate_eps(op_name: str, eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"{op_name} requires a real float eps, got {type(eps).__name__}")
    val = float(eps)
    if not (math.isfinite(val) and 0.0 <= val <= _MAX_F32):
        raise ValueError(f"{op_name} requires finite FP32 eps in [0, {_MAX_F32}], got {eps}")
    return val


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def _periodic_disjoint(
    a_ptr: int, b_ptr: int, period_bytes: int, span_a_bytes: int, span_b_bytes: int
) -> bool:
    if period_bytes <= 0 or span_a_bytes + span_b_bytes > period_bytes:
        return False
    rem = (b_ptr - a_ptr) % period_bytes
    return span_a_bytes <= rem <= period_bytes - span_b_bytes


def _strided_2d_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact overlap check for row-strided 2D slices (handles disjoint split views like qkv_lora)."""
    if a.numel() == 0 or b.numel() == 0 or not _buffers_overlap(a, b):
        return False
    if (
        a.ndim == 2
        and b.ndim == 2
        and a.stride(1) == 1
        and b.stride(1) == 1
        and a.stride(0) == b.stride(0)
        and a.stride(0) > 0
        and a.element_size() == b.element_size()
    ):
        es = a.element_size()
        if _periodic_disjoint(
            a.data_ptr(), b.data_ptr(), a.stride(0) * es, a.shape[1] * es, b.shape[1] * es
        ):
            return False
    return True


def _strided_3d_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Sound overlap check for 3D `[D0, D1, H]` views (allows disjoint slices of a shared buffer)."""
    if a.numel() == 0 or b.numel() == 0 or not _buffers_overlap(a, b):
        return False
    if (
        a.ndim == 3
        and b.ndim == 3
        and a.stride(2) == 1
        and b.stride(2) == 1
        and a.stride(0) >= 0
        and a.stride(1) >= 0
        and b.stride(0) >= 0
        and b.stride(1) >= 0
        and a.element_size() == b.element_size()
    ):
        es = a.element_size()
        sa0, sa1, _ = a.stride()
        sb0, sb1, _ = b.stride()
        da0, da1, ha = a.shape
        db0, db1, hb = b.shape
        ap, bp = a.data_ptr(), b.data_ptr()
        if sa0 == sb0 > 0:
            if _periodic_disjoint(
                ap, bp, sa0 * es, ((da1 - 1) * sa1 + ha) * es, ((db1 - 1) * sb1 + hb) * es
            ):
                return False
            if (sa1 % sa0) == 0 and (sb1 % sa0) == 0 and _periodic_disjoint(
                ap, bp, sa0 * es, ha * es, hb * es
            ):
                return False
        if sa1 == sb1 > 0:
            if _periodic_disjoint(
                ap, bp, sa1 * es, ((da0 - 1) * sa0 + ha) * es, ((db0 - 1) * sb0 + hb) * es
            ):
                return False
            if (sa0 % sa1) == 0 and (sb0 % sa1) == 0 and _periodic_disjoint(
                ap, bp, sa1 * es, ha * es, hb * es
            ):
                return False
    return True


def _same_2d_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr() and a.stride() == b.stride()


def _same_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr() and all(
        sa == sb for sz, sa, sb in zip(a.shape, a.stride(), b.stride()) if sz > 1
    )


def _validate_3d_rmsnorm_tensors(
    op_label: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    out_buf: torch.Tensor,
) -> tuple[int, bool]:
    """Validate 3D `[D0, D1, H]` strided x/out layout, aliasing, and alignment."""
    d0, d1, h = x.shape
    num_rows = d0 * d1
    if num_rows > _INT32_MAX:
        raise ValueError(f"{op_label} supports at most {_INT32_MAX} rows, got {num_rows}")
    if x.stride(2) != 1 or x.stride(0) < 0 or x.stride(1) < 0:
        raise ValueError(
            f"{op_label} requires unit inner stride and non-negative strides for 3D x, got {x.stride()}"
        )
    if out_buf.stride(2) != 1 or out_buf.stride(0) < 0 or out_buf.stride(1) < 0:
        raise ValueError(
            f"{op_label} requires unit inner stride and non-negative strides for 3D out, got {out_buf.stride()}"
        )
    s0, s1 = out_buf.stride(0), out_buf.stride(1)
    if d0 > 1 and d1 > 1:
        outer_major_ok = s1 >= h and s0 >= (d1 - 1) * s1 + h
        inner_major_ok = s0 >= h and s1 >= (d0 - 1) * s0 + h
        if not (outer_major_ok or inner_major_ok):
            raise ValueError(f"{op_label} out rows must not overlap, got stride={out_buf.stride()}")
    elif d0 > 1 and s0 < h:
        raise ValueError(f"{op_label} out rows must not overlap, got stride={out_buf.stride()}")
    elif d1 > 1 and s1 < h:
        raise ValueError(f"{op_label} out rows must not overlap, got stride={out_buf.stride()}")

    if _buffers_overlap(out_buf, weight):
        raise ValueError("rmsnorm out must not alias weight")
    if _strided_3d_overlap(out_buf, x) and not _same_layout(out_buf, x):
        raise ValueError("rmsnorm out may only alias x with identical layout (in-place)")

    if num_rows == 0:
        return 0, True

    if (
        (x.data_ptr() & 15) != 0
        or (weight.data_ptr() & 15) != 0
        or (out_buf.data_ptr() & 15) != 0
    ):
        raise ValueError("rmsnorm requires at least 16-byte aligned x, weight, and out tensors")
    if d0 > 1 and ((x.stride(0) % 8) != 0 or (out_buf.stride(0) % 8) != 0):
        raise ValueError(
            f"{op_label} requires stride(0) divisible by 8, "
            f"got x.stride(0)={x.stride(0)}, out.stride(0)={out_buf.stride(0)}"
        )
    if d1 > 1 and ((x.stride(1) % 8) != 0 or (out_buf.stride(1) % 8) != 0):
        raise ValueError(
            f"{op_label} requires stride(1) divisible by 8, "
            f"got x.stride(1)={x.stride(1)}, out.stride(1)={out_buf.stride(1)}"
        )
    aligned_32b = (
        (x.data_ptr() & 31) == 0
        and (weight.data_ptr() & 31) == 0
        and (out_buf.data_ptr() & 31) == 0
        and (d0 <= 1 or ((x.stride(0) % 16) == 0 and (out_buf.stride(0) % 16) == 0))
        and (d1 <= 1 or ((x.stride(1) % 16) == 0 and (out_buf.stride(1) % 16) == 0))
    )
    return num_rows, aligned_32b


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm over the last dimension of a BF16 CUDA tensor (`H > 0, H % 8 == 0`).

    Supports:
      - Standard 1D weight `[H]` with contiguous `[..., H]`, row-strided 2D `[T, H]`
        (`stride(1) == 1, stride(0) >= 0, stride(0) % 8 == 0`, 16B aligned), or
        strided 3D `[D0, D1, H]` (`stride(2) == 1`, non-negative `stride(0)/stride(1)`
        divisible by 8, 16B aligned; e.g. `qkv.split(...).view(T, H_q, D)`).
      - Grouped 2D weight `[L, H]` (contiguous) with 3D `[L, T, H]` input/output
        (contiguous or `stride(2) == 1`, non-negative `stride(0)/stride(1)` divisible by 8),
        normalizing each layer slice `l` with `weight[l, :]` in a single AOT launch.

    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("rmsnorm", eps)
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("rmsnorm requires CUDA tensors")
    dev = x.device
    if weight.device != dev:
        raise ValueError(f"x and weight must be on the same device, got {dev} vs {weight.device}")
    if x.ndim < 2:
        raise ValueError(f"rmsnorm requires at least 2D input [..., H], got shape {tuple(x.shape)}")
    h = x.shape[-1]
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX:
        raise ValueError(f"rmsnorm requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(f"rmsnorm only supports torch.bfloat16, got x={x.dtype}, weight={weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("rmsnorm requires a contiguous weight tensor")

    if weight.ndim == 2:
        if x.ndim != 3:
            raise ValueError(
                f"grouped rmsnorm with 2D weight requires 3D input [L, T, H], got shape {tuple(x.shape)}"
            )
        num_layers = x.shape[0]
        if weight.shape != (num_layers, h):
            raise ValueError(
                f"2D weight must have shape ({num_layers}, {h}), got {tuple(weight.shape)}"
            )
        if out is None:
            out_buf = torch.empty(x.shape, dtype=x.dtype, device=dev)
        else:
            if out.shape != x.shape or out.dtype != x.dtype or out.device != dev:
                raise ValueError("out must match x in shape, dtype, and device")
            out_buf = out

        num_rows, aligned_32b = _validate_3d_rmsnorm_tensors("rmsnorm grouped", x, weight, out_buf)
        key = _select_3d_norm_key(h, aligned_32b)
        aot_fn = require_aot_kernel("rmsnorm_grouped", key, device_index=dev.index)
        if num_rows == 0:
            return out_buf
        aot_fn(x, weight, out_buf, float(eps))
        return out_buf

    if weight.ndim != 1 or weight.shape != (h,):
        raise ValueError(f"weight must have shape ({h},) or (L, {h}), got {tuple(weight.shape)}")

    if out is None:
        out_buf = torch.empty(x.shape, dtype=x.dtype, device=dev)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != dev:
            raise ValueError("out must match x in shape, dtype, and device")
        out_buf = out

    if x.ndim == 3 and not (x.is_contiguous() and out_buf.is_contiguous()):
        num_rows, aligned_32b = _validate_3d_rmsnorm_tensors("rmsnorm 3D", x, weight, out_buf)
        key = _select_3d_norm_key(h, aligned_32b)
        aot_fn = require_aot_kernel("rmsnorm_3d", key, device_index=dev.index)
        if num_rows == 0:
            return out_buf
        aot_fn(x, weight, out_buf, float(eps))
        return out_buf

    if x.ndim == 2:
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(f"rmsnorm requires row-major 2D x, got stride={x.stride()}")
        if out_buf.stride(1) != 1 or out_buf.stride(0) < 0:
            raise ValueError(f"rmsnorm requires row-major 2D out, got stride={out_buf.stride()}")
        x_2d = x
        out_2d = out_buf
        num_rows = x_2d.shape[0]
        if num_rows > 1 and out_2d.stride(0) < h:
            raise ValueError(
                f"rmsnorm out rows must not overlap (out.stride(0)={out_2d.stride(0)} < H={h})"
            )
        if _buffers_overlap(out_2d, weight):
            raise ValueError("rmsnorm out must not alias weight")
        if _strided_2d_overlap(out_2d, x_2d) and not _same_2d_layout(out_2d, x_2d):
            raise ValueError("rmsnorm out may only alias x with identical layout (in-place)")
    else:
        if not x.is_contiguous():
            raise ValueError("rmsnorm requires contiguous x for ndim > 3 with 1D weight")
        if not out_buf.is_contiguous():
            raise ValueError("rmsnorm requires contiguous out for ndim > 3 with 1D weight")
        x_2d = x.view(-1, h)
        out_2d = out_buf.view(-1, h)
        num_rows = x_2d.shape[0]
        if _buffers_overlap(out_2d, weight):
            raise ValueError("rmsnorm out must not alias weight")
        if _buffers_overlap(out_2d, x_2d) and out_2d.data_ptr() != x_2d.data_ptr():
            raise ValueError("rmsnorm out may only alias x for exact in-place execution")

    if num_rows > _INT32_MAX:
        raise ValueError(f"rmsnorm supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        if (x_2d.data_ptr() & 15) != 0 or (weight.data_ptr() & 15) != 0 or (out_2d.data_ptr() & 15) != 0:
            raise ValueError("rmsnorm requires at least 16-byte aligned x, weight, and out tensors")
        if num_rows > 1 and ((x_2d.stride(0) % 8) != 0 or (out_2d.stride(0) % 8) != 0):
            raise ValueError(
                f"rmsnorm requires row strides divisible by 8, "
                f"got x.stride(0)={x_2d.stride(0)}, out.stride(0)={out_2d.stride(0)}"
            )
        aligned_32b = (
            (x_2d.data_ptr() & 31) == 0
            and (weight.data_ptr() & 31) == 0
            and (out_2d.data_ptr() & 31) == 0
            and (
                num_rows <= 1
                or ((x_2d.stride(0) % 16) == 0 and (out_2d.stride(0) % 16) == 0)
            )
        )
    else:
        aligned_32b = True

    key = _select_norm_key(h, aligned_32b)
    aot_fn = require_aot_kernel("rmsnorm", key, device_index=dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, weight, out_2d, float(eps))
    return out_buf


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
    eps = _validate_eps("fused_add_rmsnorm", eps)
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


def layernorm_fp32(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """FP32-computed LayerNorm over the last dim of `[..., D]` (`D > 0, D % 4 == 0`).

    Supports BF16/FP32 inputs and BF16/FP32 outputs with optional FP32 `weight` and `bias`
    (matching Kimi K3.1 Pro DSA Indexer `KimiK3DSAIndexerKNorm` as well as general LayerNorm).
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("layernorm_fp32", eps)
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("layernorm_fp32 requires a CUDA input tensor")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"layernorm_fp32 only supports torch.bfloat16 or torch.float32 input, got {x.dtype}"
        )
    if x.ndim < 2:
        raise ValueError(
            f"layernorm_fp32 requires at least 2D input [..., D], got shape {tuple(x.shape)}"
        )
    if not x.is_contiguous():
        raise ValueError("layernorm_fp32 requires a contiguous input tensor")

    d = x.shape[-1]
    if d == 0 or (d % 4) != 0 or d > _INT32_MAX:
        raise ValueError(
            f"layernorm_fp32 requires 0 < D <= {_INT32_MAX} and D divisible by 4, got D={d}"
        )

    dev = x.device
    if out is None:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        if target_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"layernorm_fp32 out_dtype must be torch.bfloat16 or torch.float32, got {target_dtype}"
            )
        out_buf = torch.empty(x.shape, dtype=target_dtype, device=dev)
    else:
        if not isinstance(out, torch.Tensor) or not out.is_cuda or out.device != dev:
            raise ValueError(f"layernorm_fp32 out must be a CUDA tensor on {dev}")
        if out.shape != x.shape or not out.is_contiguous():
            raise ValueError(
                f"layernorm_fp32 out must be contiguous with shape {tuple(x.shape)}, got {tuple(out.shape)}"
            )
        if out.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"layernorm_fp32 out dtype must be torch.bfloat16 or torch.float32, got {out.dtype}"
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"layernorm_fp32 out.dtype={out.dtype} does not match requested out_dtype={out_dtype}"
            )
        if _buffers_overlap(out, x) and not (
            out.data_ptr() == x.data_ptr() and out.dtype == x.dtype
        ):
            raise ValueError(
                "layernorm_fp32 out may only alias x for exact same-dtype in-place execution"
            )
        out_buf = out

    has_weight = 1 if weight is not None else 0
    has_bias = 1 if bias is not None else 0

    if weight is not None:
        if (
            not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.device != dev
            or weight.dtype != torch.float32
            or weight.shape != (d,)
            or not weight.is_contiguous()
        ):
            raise ValueError(
                f"layernorm_fp32 weight must be contiguous CUDA float32 of shape ({d},) on {dev}"
            )
        if _buffers_overlap(out_buf, weight):
            raise ValueError("layernorm_fp32 out must not alias weight")
        w_arg = weight
    else:
        w_arg = get_typed_workspace("layernorm_dummy_f32", 4, torch.float32, dev)

    if bias is not None:
        if (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.device != dev
            or bias.dtype != torch.float32
            or bias.shape != (d,)
            or not bias.is_contiguous()
        ):
            raise ValueError(
                f"layernorm_fp32 bias must be contiguous CUDA float32 of shape ({d},) on {dev}"
            )
        if _buffers_overlap(out_buf, bias):
            raise ValueError("layernorm_fp32 out must not alias bias")
        b_arg = bias
    else:
        b_arg = get_typed_workspace("layernorm_dummy_f32", 4, torch.float32, dev)

    x_2d = x.view(-1, d)
    out_2d = out_buf.view(-1, d)
    num_rows = x_2d.shape[0]
    if num_rows > _INT32_MAX:
        raise ValueError(f"layernorm_fp32 supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        if (
            (x_2d.data_ptr() & 15) != 0
            or (out_2d.data_ptr() & 15) != 0
            or (has_weight and (w_arg.data_ptr() & 15) != 0)
            or (has_bias and (b_arg.data_ptr() & 15) != 0)
        ):
            raise ValueError(
                "layernorm_fp32 requires 16-byte aligned x, out, weight, and bias tensors"
            )

    h_key: int | str = 128 if d == 128 else "dynamic"
    key = _LAYERNORM_KEYS[(x.dtype, out_buf.dtype, h_key)]
    aot_fn = require_aot_kernel("layernorm_fp32", key, device_index=dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, w_arg, b_arg, out_2d, float(eps), has_weight, has_bias)
    return out_buf


def fused_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    activation: str = "sigmoid",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused gated RMSNorm: `bf16((x / rms(x)) * weight * act(gate))` (`norm_before_gate=True`).

    Matches Kimi K3.1 Pro KDA `FusedRMSNormGated` (`activation="sigmoid"`, `D=128`) as well as
    general `silu`/`swish` gated RMSNorm for any `D > 0, D % 8 == 0` and any `T >= 0`.
    Natively supports strided 3D `[T, H, D]` `gate` slices (zero copy) and row-strided 2D tensors.
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("fused_rmsnorm_gated", eps)
    if activation == "swish":
        act_key = "silu"
    elif activation in ("sigmoid", "silu"):
        act_key = activation
    else:
        raise ValueError(
            f"fused_rmsnorm_gated activation must be 'sigmoid', 'silu', or 'swish', got {activation!r}"
        )

    if not (isinstance(x, torch.Tensor) and isinstance(gate, torch.Tensor) and isinstance(weight, torch.Tensor)):
        raise ValueError("fused_rmsnorm_gated requires CUDA torch.Tensor inputs")
    if not (x.is_cuda and gate.is_cuda and weight.is_cuda):
        raise ValueError("fused_rmsnorm_gated requires CUDA tensors")
    dev = x.device
    if gate.device != dev or weight.device != dev:
        raise ValueError("x, gate, and weight must be on the same CUDA device")
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(
            f"fused_rmsnorm_gated requires BF16 x and gate, got x={x.dtype}, gate={gate.dtype}"
        )
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"fused_rmsnorm_gated weight must be BF16 or FP32, got {weight.dtype}"
        )
    if x.ndim < 2 or gate.shape != x.shape:
        raise ValueError(
            f"fused_rmsnorm_gated requires matching >=2D x and gate, got x={tuple(x.shape)}, gate={tuple(gate.shape)}"
        )

    d = x.shape[-1]
    if d == 0 or (d % 8) != 0 or d > _INT32_MAX:
        raise ValueError(
            f"fused_rmsnorm_gated requires 0 < D <= {_INT32_MAX} and D divisible by 8, got D={d}"
        )
    if weight.shape != (d,) or not weight.is_contiguous():
        raise ValueError(f"fused_rmsnorm_gated weight must be contiguous 1D ({d},), got {tuple(weight.shape)}")

    if out is None:
        out_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or out.shape != x.shape
        ):
            raise ValueError(
                f"fused_rmsnorm_gated out must be BF16 CUDA tensor of shape {tuple(x.shape)} on {dev}"
            )
        out_buf = out

    if x.ndim == 2:
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(f"fused_rmsnorm_gated requires row-major 2D x, got stride={x.stride()}")
        if gate.stride(1) != 1 or gate.stride(0) < 0:
            raise ValueError(f"fused_rmsnorm_gated requires row-major 2D gate, got stride={gate.stride()}")
        if out_buf.stride(1) != 1 or out_buf.stride(0) < 0:
            raise ValueError(f"fused_rmsnorm_gated requires row-major 2D out, got stride={out_buf.stride()}")
        x_2d = x
        out_2d = out_buf
        gate_3d = gate.unsqueeze(1)
        num_rows = x_2d.shape[0]
        if num_rows > 1 and out_2d.stride(0) < d:
            raise ValueError(
                f"fused_rmsnorm_gated out rows must not overlap (out.stride(0)={out_2d.stride(0)} < D={d})"
            )
    elif x.ndim == 3:
        if not x.is_contiguous():
            raise ValueError("fused_rmsnorm_gated requires contiguous 3D x")
        if not out_buf.is_contiguous():
            raise ValueError("fused_rmsnorm_gated requires contiguous 3D out")
        if gate.stride(2) != 1 or gate.stride(0) < 0 or gate.stride(1) < 0:
            raise ValueError(
                f"fused_rmsnorm_gated requires unit inner stride and non-negative strides for 3D gate, "
                f"got gate.stride={gate.stride()}"
            )
        t_tok, h_dim, _ = x.shape
        num_rows = t_tok * h_dim
        x_2d = x.view(num_rows, d)
        out_2d = out_buf.view(num_rows, d)
        gate_3d = gate
    else:
        if not (x.is_contiguous() and gate.is_contiguous() and out_buf.is_contiguous()):
            raise ValueError(
                f"fused_rmsnorm_gated requires contiguous tensors for ndim > 3 (got ndim={x.ndim})"
            )
        num_rows = x.numel() // d
        x_2d = x.view(num_rows, d)
        out_2d = out_buf.view(num_rows, d)
        gate_3d = gate.view(num_rows, 1, d)

    if num_rows > _INT32_MAX:
        raise ValueError(f"fused_rmsnorm_gated supports at most {_INT32_MAX} rows, got {num_rows}")

    if _buffers_overlap(out_buf, weight):
        raise ValueError("fused_rmsnorm_gated out must not alias weight")
    if _buffers_overlap(out_buf, x) and not (
        out_2d.data_ptr() == x_2d.data_ptr() and out_2d.stride() == x_2d.stride()
    ):
        raise ValueError("fused_rmsnorm_gated out may only alias x with identical layout (in-place)")
    if _buffers_overlap(out_buf, gate):
        g_matches_out = (
            out_buf.data_ptr() == gate.data_ptr() and out_buf.stride() == gate.stride()
        )
        if not g_matches_out:
            raise ValueError(
                "fused_rmsnorm_gated out may only alias gate with identical layout (in-place)"
            )

    if num_rows > 0:
        if (
            (x_2d.data_ptr() & 15) != 0
            or (gate_3d.data_ptr() & 15) != 0
            or (weight.data_ptr() & 15) != 0
            or (out_2d.data_ptr() & 15) != 0
        ):
            raise ValueError(
                "fused_rmsnorm_gated requires 16-byte aligned x, gate, weight, and out tensors"
            )
        if num_rows > 1 and ((x_2d.stride(0) % 8) != 0 or (out_2d.stride(0) % 8) != 0):
            raise ValueError(
                f"fused_rmsnorm_gated requires row strides divisible by 8, "
                f"got x.stride(0)={x_2d.stride(0)}, out.stride(0)={out_2d.stride(0)}"
            )
        if gate_3d.shape[0] > 1 and (gate_3d.stride(0) % 8) != 0:
            raise ValueError(
                f"fused_rmsnorm_gated requires gate.stride(0) divisible by 8, got {gate_3d.stride(0)}"
            )
        if gate_3d.shape[1] > 1 and (gate_3d.stride(1) % 8) != 0:
            raise ValueError(
                f"fused_rmsnorm_gated requires gate.stride(1) divisible by 8, got {gate_3d.stride(1)}"
            )

    h_key: int | str = 128 if d == 128 else "dynamic"
    key = _RMSNORM_GATED_KEYS[(weight.dtype, act_key, h_key)]
    aot_fn = require_aot_kernel("fused_rmsnorm_gated", key, device_index=dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, gate_3d, weight, out_2d, float(eps))
    return out_buf


def fused_q_kv_rmsnorm(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float = 1e-5,
    out_q: Optional[torch.Tensor] = None,
    out_kv: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q+KV RMSNorm over row-strided 2D BF16 `q [T, Hq]` and `kv [T, Hkv]` in one launch.

    Matches Kimi K3.1 Pro MLA `FusedQKVRMSNormKernel` FP32 numerics (`bf16(x * rrms * w)`)
    with `grid=(T, 2)`, PDL weight preloading, vectorized 256b/128b loads, and support for
    in-place or out-of-place strided views (e.g. `qkv_lora.split(...)`).
    """
    eps = _validate_eps("fused_q_kv_rmsnorm", eps)
    if not (q.is_cuda and kv.is_cuda and q_weight.is_cuda and kv_weight.is_cuda):
        raise ValueError("fused_q_kv_rmsnorm requires CUDA tensors")
    dev = q.device
    if kv.device != dev or q_weight.device != dev or kv_weight.device != dev:
        raise ValueError("q, kv, q_weight, and kv_weight must be on the same CUDA device")
    if (
        q.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or q_weight.dtype != torch.bfloat16
        or kv_weight.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"fused_q_kv_rmsnorm only supports torch.bfloat16, got q={q.dtype}, "
            f"kv={kv.dtype}, q_weight={q_weight.dtype}, kv_weight={kv_weight.dtype}"
        )
    if q.ndim != 2 or kv.ndim != 2:
        raise ValueError(
            f"fused_q_kv_rmsnorm requires 2D q and kv, got q={tuple(q.shape)}, kv={tuple(kv.shape)}"
        )
    t, hq = q.shape
    t_kv, hkv = kv.shape
    if t != t_kv:
        raise ValueError(f"q and kv token dim mismatch: q={tuple(q.shape)}, kv={tuple(kv.shape)}")
    if t > _INT32_MAX:
        raise ValueError(f"fused_q_kv_rmsnorm supports at most {_INT32_MAX} tokens, got {t}")
    if hq == 0 or (hq % 8) != 0 or hq > _INT32_MAX:
        raise ValueError(
            f"fused_q_kv_rmsnorm requires 0 < Hq <= {_INT32_MAX} and Hq divisible by 8, got {hq}"
        )
    if hkv == 0 or (hkv % 8) != 0 or hkv > _INT32_MAX:
        raise ValueError(
            f"fused_q_kv_rmsnorm requires 0 < Hkv <= {_INT32_MAX} and Hkv divisible by 8, got {hkv}"
        )
    if q.stride(1) != 1 or q.stride(0) < 0:
        raise ValueError(f"fused_q_kv_rmsnorm requires row-major 2D q, got stride={q.stride()}")
    if kv.stride(1) != 1 or kv.stride(0) < 0:
        raise ValueError(f"fused_q_kv_rmsnorm requires row-major 2D kv, got stride={kv.stride()}")
    if q_weight.shape != (hq,) or not q_weight.is_contiguous():
        raise ValueError(f"q_weight must be contiguous 1D ({hq},), got {tuple(q_weight.shape)}")
    if kv_weight.shape != (hkv,) or not kv_weight.is_contiguous():
        raise ValueError(f"kv_weight must be contiguous 1D ({hkv},), got {tuple(kv_weight.shape)}")

    if out_q is None:
        out_q_buf = torch.empty(q.shape, dtype=torch.bfloat16, device=dev)
    else:
        if out_q.shape != q.shape or out_q.dtype != torch.bfloat16 or out_q.device != dev:
            raise ValueError("out_q must match q in shape, dtype, and device")
        if out_q.stride(1) != 1 or out_q.stride(0) < 0:
            raise ValueError(f"fused_q_kv_rmsnorm requires row-major 2D out_q, got stride={out_q.stride()}")
        if t > 1 and out_q.stride(0) < hq:
            raise ValueError(f"out_q rows must not overlap (stride(0)={out_q.stride(0)} < Hq={hq})")
        out_q_buf = out_q

    if out_kv is None:
        out_kv_buf = torch.empty(kv.shape, dtype=torch.bfloat16, device=dev)
    else:
        if out_kv.shape != kv.shape or out_kv.dtype != torch.bfloat16 or out_kv.device != dev:
            raise ValueError("out_kv must match kv in shape, dtype, and device")
        if out_kv.stride(1) != 1 or out_kv.stride(0) < 0:
            raise ValueError(f"fused_q_kv_rmsnorm requires row-major 2D out_kv, got stride={out_kv.stride()}")
        if t > 1 and out_kv.stride(0) < hkv:
            raise ValueError(f"out_kv rows must not overlap (stride(0)={out_kv.stride(0)} < Hkv={hkv})")
        out_kv_buf = out_kv

    if _buffers_overlap(out_q_buf, q_weight) or _buffers_overlap(out_q_buf, kv_weight):
        raise ValueError("out_q must not alias weights")
    if _buffers_overlap(out_kv_buf, q_weight) or _buffers_overlap(out_kv_buf, kv_weight):
        raise ValueError("out_kv must not alias weights")
    if _strided_2d_overlap(out_q_buf, out_kv_buf):
        raise ValueError("out_q and out_kv must not overlap")
    if _strided_2d_overlap(out_q_buf, kv) or _strided_2d_overlap(out_kv_buf, q):
        raise ValueError("out_q must not overlap kv and out_kv must not overlap q")
    if _strided_2d_overlap(out_q_buf, q) and not _same_2d_layout(out_q_buf, q):
        raise ValueError("out_q may only alias q with identical layout (in-place)")
    if _strided_2d_overlap(out_kv_buf, kv) and not _same_2d_layout(out_kv_buf, kv):
        raise ValueError("out_kv may only alias kv with identical layout (in-place)")

    if t > 0:
        if (
            (q.data_ptr() & 15) != 0
            or (kv.data_ptr() & 15) != 0
            or (q_weight.data_ptr() & 15) != 0
            or (kv_weight.data_ptr() & 15) != 0
            or (out_q_buf.data_ptr() & 15) != 0
            or (out_kv_buf.data_ptr() & 15) != 0
        ):
            raise ValueError("fused_q_kv_rmsnorm requires 16-byte aligned tensors")
        if t > 1 and (
            (q.stride(0) % 8) != 0
            or (kv.stride(0) % 8) != 0
            or (out_q_buf.stride(0) % 8) != 0
            or (out_kv_buf.stride(0) % 8) != 0
        ):
            raise ValueError(
                f"fused_q_kv_rmsnorm requires row strides divisible by 8, got "
                f"q={q.stride(0)}, kv={kv.stride(0)}, out_q={out_q_buf.stride(0)}, out_kv={out_kv_buf.stride(0)}"
            )

    aot_fn = require_aot_kernel("fused_q_kv_rmsnorm", _FUSED_Q_KV_BF16_KEY, device_index=dev.index)
    if t == 0:
        return out_q_buf, out_kv_buf

    aot_fn(q, kv, q_weight, kv_weight, out_q_buf, out_kv_buf, float(eps))
    return out_q_buf, out_kv_buf


def fused_mtp_input(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Kimi-K3 MTP input preparation: mask pos==0 embeds + dual RMSNorm + concat `[T, 2*H]`.

    Executes in a single AOT kernel launch (`grid=(T, 2)`):
      - `out[t, :H]`   = 0 if `positions[t] == 0` else RMSNorm(`inputs_embeds[t]`, `enorm_weight`, `eps`)
      - `out[t, H:2H]` = RMSNorm(`previous_hidden_states[t]`, `hnorm_weight`, `eps`)
    Supports `positions` in `int32` or `int64`, row-strided 2D inputs/output, and any `H > 0, H % 8 == 0`.
    """
    eps = _validate_eps("fused_mtp_input", eps)
    if not (
        positions.is_cuda
        and inputs_embeds.is_cuda
        and previous_hidden_states.is_cuda
        and enorm_weight.is_cuda
        and hnorm_weight.is_cuda
    ):
        raise ValueError("fused_mtp_input requires CUDA tensors")
    dev = inputs_embeds.device
    if (
        positions.device != dev
        or previous_hidden_states.device != dev
        or enorm_weight.device != dev
        or hnorm_weight.device != dev
    ):
        raise ValueError("all fused_mtp_input tensors must be on the same CUDA device")
    if positions.dtype not in _FUSED_MTP_INPUT_KEYS:
        raise ValueError(
            f"fused_mtp_input positions must be int32 or int64, got {positions.dtype}"
        )
    if (
        inputs_embeds.dtype != torch.bfloat16
        or previous_hidden_states.dtype != torch.bfloat16
        or enorm_weight.dtype != torch.bfloat16
        or hnorm_weight.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"fused_mtp_input requires BF16 activations and weights, got "
            f"inputs_embeds={inputs_embeds.dtype}, previous_hidden_states={previous_hidden_states.dtype}, "
            f"enorm_weight={enorm_weight.dtype}, hnorm_weight={hnorm_weight.dtype}"
        )
    if positions.ndim != 1 or positions.stride(0) < 0:
        raise ValueError(
            f"positions must be 1D with non-negative stride, got shape={tuple(positions.shape)}, stride={positions.stride()}"
        )
    if inputs_embeds.ndim != 2 or previous_hidden_states.ndim != 2:
        raise ValueError(
            f"inputs_embeds and previous_hidden_states must be 2D [T, H], got "
            f"{tuple(inputs_embeds.shape)} and {tuple(previous_hidden_states.shape)}"
        )
    t, h = inputs_embeds.shape
    if previous_hidden_states.shape != (t, h):
        raise ValueError(
            f"previous_hidden_states shape {tuple(previous_hidden_states.shape)} must match inputs_embeds {(t, h)}"
        )
    if positions.shape != (t,):
        raise ValueError(f"positions shape {tuple(positions.shape)} must be ({t},)")
    if t > _INT32_MAX:
        raise ValueError(f"fused_mtp_input supports at most {_INT32_MAX} tokens, got {t}")
    if h == 0 or (h % 8) != 0 or 2 * h > _INT32_MAX:
        raise ValueError(
            f"fused_mtp_input requires 0 < 2*H <= {_INT32_MAX} and H divisible by 8, got H={h}"
        )
    if inputs_embeds.stride(1) != 1 or inputs_embeds.stride(0) < 0:
        raise ValueError(
            f"fused_mtp_input requires row-major 2D inputs_embeds, got stride={inputs_embeds.stride()}"
        )
    if previous_hidden_states.stride(1) != 1 or previous_hidden_states.stride(0) < 0:
        raise ValueError(
            f"fused_mtp_input requires row-major 2D previous_hidden_states, got stride={previous_hidden_states.stride()}"
        )
    if enorm_weight.shape != (h,) or not enorm_weight.is_contiguous():
        raise ValueError(f"enorm_weight must be contiguous 1D ({h},), got {tuple(enorm_weight.shape)}")
    if hnorm_weight.shape != (h,) or not hnorm_weight.is_contiguous():
        raise ValueError(f"hnorm_weight must be contiguous 1D ({h},), got {tuple(hnorm_weight.shape)}")

    if out is None:
        out_buf = torch.empty((t, 2 * h), dtype=torch.bfloat16, device=dev)
    else:
        if out.shape != (t, 2 * h) or out.dtype != torch.bfloat16 or out.device != dev:
            raise ValueError(f"out must be BF16 CUDA tensor of shape ({t}, {2 * h}) on {dev}")
        if out.stride(1) != 1 or out.stride(0) < 0:
            raise ValueError(f"fused_mtp_input requires row-major 2D out, got stride={out.stride()}")
        if t > 1 and out.stride(0) < 2 * h:
            raise ValueError(f"out rows must not overlap (stride(0)={out.stride(0)} < 2*H={2 * h})")
        out_buf = out

    if (
        _buffers_overlap(out_buf, positions)
        or _buffers_overlap(out_buf, enorm_weight)
        or _buffers_overlap(out_buf, hnorm_weight)
    ):
        raise ValueError("fused_mtp_input out must not alias positions or weights")

    out_left = out_buf[:, :h]
    out_right = out_buf[:, h:]
    if _strided_2d_overlap(out_left, previous_hidden_states) or _strided_2d_overlap(
        out_right, inputs_embeds
    ):
        raise ValueError("fused_mtp_input out halves must not cross-alias inputs")
    if _strided_2d_overlap(out_left, inputs_embeds) and not _same_2d_layout(out_left, inputs_embeds):
        raise ValueError("fused_mtp_input out[:, :H] may only alias inputs_embeds with identical layout")
    if _strided_2d_overlap(out_right, previous_hidden_states) and not _same_2d_layout(
        out_right, previous_hidden_states
    ):
        raise ValueError(
            "fused_mtp_input out[:, H:] may only alias previous_hidden_states with identical layout"
        )

    if t > 0:
        if (positions.data_ptr() % positions.element_size()) != 0:
            raise ValueError("fused_mtp_input positions tensor must be naturally aligned")
        if (
            (inputs_embeds.data_ptr() & 15) != 0
            or (previous_hidden_states.data_ptr() & 15) != 0
            or (enorm_weight.data_ptr() & 15) != 0
            or (hnorm_weight.data_ptr() & 15) != 0
            or (out_buf.data_ptr() & 15) != 0
        ):
            raise ValueError("fused_mtp_input requires 16-byte aligned BF16 tensors")
        if t > 1 and (
            (inputs_embeds.stride(0) % 8) != 0
            or (previous_hidden_states.stride(0) % 8) != 0
            or (out_buf.stride(0) % 8) != 0
        ):
            raise ValueError(
                f"fused_mtp_input requires row strides divisible by 8, got "
                f"inputs_embeds={inputs_embeds.stride(0)}, previous_hidden_states={previous_hidden_states.stride(0)}, "
                f"out={out_buf.stride(0)}"
            )

    key = _FUSED_MTP_INPUT_KEYS[positions.dtype]
    aot_fn = require_aot_kernel("fused_mtp_input", key, device_index=dev.index)
    if t == 0:
        return out_buf

    aot_fn(
        positions,
        inputs_embeds,
        previous_hidden_states,
        enorm_weight,
        hnorm_weight,
        out_buf,
        float(eps),
    )
    return out_buf
