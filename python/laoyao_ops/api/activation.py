"""Public activation operator APIs (SiTU-GLU, SiLU-and-Mul).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

_INT32_MAX = (1 << 31) - 1
_MIN_SAFE_BETA = 1e-37
_SITU_LB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=True)
_SITU_NOLB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=False)
_SILU_KEY = canonicalize_key(dtype="bf16")


def _prepare_activation_2d(
    op_name: str,
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and flatten/view `(gate_up, out)` into 2D row-strided BF16 tensors."""
    if not gate_up.is_cuda:
        raise ValueError(f"{op_name} requires a CUDA tensor")
    if gate_up.dtype != torch.bfloat16:
        raise ValueError(f"{op_name} only supports torch.bfloat16, got {gate_up.dtype}")
    if gate_up.ndim < 2:
        raise ValueError(
            f"{op_name} requires at least 2D input [..., 2*D], got shape {tuple(gate_up.shape)}"
        )

    last_dim = gate_up.shape[-1]
    if last_dim == 0 or last_dim % 16 != 0 or last_dim > _INT32_MAX:
        raise ValueError(
            f"{op_name} requires 0 < 2*D <= {_INT32_MAX} and divisible by 16 (D divisible by 8), "
            f"got {last_dim}"
        )
    d = last_dim // 2
    out_shape = (*gate_up.shape[:-1], d)

    if gate_up.ndim == 2:
        if gate_up.stride(1) != 1 or gate_up.stride(0) < 0:
            raise ValueError(
                f"{op_name} requires row-major 2D gate_up with unit inner stride and non-negative row stride, "
                f"got gate_up.stride={gate_up.stride()}"
            )
    elif not gate_up.is_contiguous():
        raise ValueError(
            f"{op_name} requires contiguous tensors for ndim > 2 (got ndim={gate_up.ndim})"
        )

    if out is None:
        out_buf = torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    else:
        if out.shape != out_shape or out.dtype != gate_up.dtype or out.device != gate_up.device:
            raise ValueError(
                f"{op_name} out must have shape {out_shape}, dtype {gate_up.dtype}, "
                f"device {gate_up.device}; got {tuple(out.shape)}, {out.dtype}, {out.device}"
            )
        out_buf = out

    if gate_up.ndim == 2:
        gu_2d = gate_up
        out_2d = out_buf
        if out_2d.stride(1) != 1 or out_2d.stride(0) < 0:
            raise ValueError(
                f"{op_name} requires row-major 2D out with unit inner stride and non-negative row stride, "
                f"got out.stride={out_2d.stride()}"
            )
    else:
        if not out_buf.is_contiguous():
            raise ValueError(
                f"{op_name} requires contiguous out for ndim > 2 (got ndim={gate_up.ndim})"
            )
        gu_2d = gate_up.view(-1, last_dim)
        out_2d = out_buf.view(-1, d)

    t = gu_2d.shape[0]
    if t > _INT32_MAX:
        raise ValueError(f"{op_name} supports at most {_INT32_MAX} rows, got {t}")
    if (t * d) // 8 > _INT32_MAX:
        raise ValueError(
            f"{op_name} exceeds 32-bit 8-elem vector grid limit: T*D/8={(t * d) // 8} > {_INT32_MAX}"
        )

    if t > 1 and out_2d.stride(0) < d:
        raise ValueError(
            f"{op_name} out rows must not overlap (got out.stride(0)={out_2d.stride(0)} < D={d})"
        )

    if t > 0:
        if (gu_2d.stride(0) % 8) != 0 or (out_2d.stride(0) % 8) != 0:
            raise ValueError(
                f"{op_name} requires 2D row strides divisible by 8 (16-byte aligned rows), "
                f"got gate_up.stride(0)={gu_2d.stride(0)}, out.stride(0)={out_2d.stride(0)}"
            )
        if (gu_2d.data_ptr() & 15) != 0 or (out_2d.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name} requires 16-byte aligned gate_up and out tensors")

    return gu_2d, out_2d, out_buf


def situ_and_mul(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 SiTU-GLU (SoftCap-GLU) activation.

    Computes:
        gate_out = beta * tanh(gate / beta) * sigmoid(gate)
        up_out   = linear_beta * tanh(up / linear_beta)  if linear_beta is not None else up
        out      = gate_out * up_out

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    if not (math.isfinite(beta) and beta >= _MIN_SAFE_BETA):
        raise ValueError(f"beta must be finite and >= {_MIN_SAFE_BETA}, got {beta}")
    if linear_beta is not None and not (math.isfinite(linear_beta) and linear_beta >= _MIN_SAFE_BETA):
        raise ValueError(
            f"linear_beta must be finite and >= {_MIN_SAFE_BETA} when provided, got {linear_beta}"
        )

    gu_2d, out_2d, out_buf = _prepare_activation_2d("situ_and_mul", gate_up, out)
    has_lb = linear_beta is not None
    key = _SITU_LB_KEY if has_lb else _SITU_NOLB_KEY
    aot_fn = require_aot_kernel("situ_and_mul", key, device_index=gate_up.device.index)

    if gu_2d.shape[0] == 0:
        return out_buf

    aot_fn(gu_2d, out_2d, float(beta), float(linear_beta) if has_lb else 0.0)
    return out_buf


def silu_and_mul(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standard SwiGLU activation: silu(gate) * up.

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    gu_2d, out_2d, out_buf = _prepare_activation_2d("silu_and_mul", gate_up, out)
    aot_fn = require_aot_kernel("silu_and_mul", _SILU_KEY, device_index=gate_up.device.index)

    if gu_2d.shape[0] == 0:
        return out_buf

    aot_fn(gu_2d, out_2d)
    return out_buf
