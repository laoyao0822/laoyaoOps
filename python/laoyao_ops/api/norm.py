"""Public normalization operator APIs (`rmsnorm`, `fused_add_rmsnorm`, `layernorm_fp32`, `fused_rmsnorm_gated`).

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
_STATIC_FAST_HIDDEN_SIZES: tuple[int, ...] = (128, 512, 1536, 3584, 7168)
_STATIC_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_FAST_HIDDEN_SIZES
}
_DYNAMIC_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")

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


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm over the last dimension of a contiguous BF16 CUDA tensor [..., H] (any H % 8 == 0).

    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("rmsnorm", eps)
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
