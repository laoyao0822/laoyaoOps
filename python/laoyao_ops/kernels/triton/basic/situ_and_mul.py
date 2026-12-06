"""Triton kernels for Kimi-K3 SiTU-GLU (SoftCap-GLU) and SwiGLU (SiLU-and-Mul)."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _situ_and_mul_kernel(
    in_ptr,
    out_ptr,
    in_row_stride,
    out_row_stride,
    D,
    beta,
    linear_beta,
    HAS_LINEAR_BETA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D

    row_in = in_ptr + row * in_row_stride
    g = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(row_in + D + offs, mask=mask, other=0.0).to(tl.float32)

    # gate_out = beta * tanh(g / beta) * sigmoid(g)
    g_cap = beta * tl.extra.cuda.libdevice.tanh(g / beta)
    g_sig = tl.sigmoid(g)
    gate_out = g_cap * g_sig

    if HAS_LINEAR_BETA:
        up_out = linear_beta * tl.extra.cuda.libdevice.tanh(u / linear_beta)
    else:
        up_out = u

    res = (gate_out * up_out).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_row_stride + offs, res, mask=mask)


@triton.jit
def _silu_and_mul_kernel(
    in_ptr,
    out_ptr,
    in_row_stride,
    out_row_stride,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D

    row_in = in_ptr + row * in_row_stride
    g = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(row_in + D + offs, mask=mask, other=0.0).to(tl.float32)

    res = (g * tl.sigmoid(g) * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_row_stride + offs, res, mask=mask)


def _prepare_2d_views(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor],
    default_out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"last dimension must be even, got {gate_up.shape[-1]}")
    d = gate_up.shape[-1] // 2
    expected_out_shape = (*gate_up.shape[:-1], d)
    if out is None:
        out = torch.empty(expected_out_shape, dtype=default_out_dtype, device=gate_up.device)
    else:
        if tuple(out.shape) != expected_out_shape:
            raise ValueError(f"out shape mismatch: expected {expected_out_shape}, got {tuple(out.shape)}")
        if out.device != gate_up.device:
            raise ValueError("out and input must reside on the same device")

    if gate_up.dim() == 2 and gate_up.stride(1) == 1:
        in_2d = gate_up
    else:
        in_2d = gate_up.contiguous().view(-1, 2 * d)

    if out.dim() == 2 and out.stride(1) == 1:
        out_2d = out
    elif out.is_contiguous():
        out_2d = out.view(-1, d)
    else:
        raise ValueError("out must be contiguous (or 2D row-strided with stride(-1) == 1)")

    return in_2d, out_2d, out


def situ_and_mul_triton(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    default_dtype = torch.bfloat16 if gate_up.dtype == torch.float32 else gate_up.dtype
    in_2d, out_2d, orig_out = _prepare_2d_views(gate_up, out, default_dtype)
    num_rows, d = out_2d.shape
    if num_rows == 0 or d == 0:
        return orig_out

    block_d = min(1024, triton.next_power_of_2(d))
    grid = (num_rows, triton.cdiv(d, block_d))
    _situ_and_mul_kernel[grid](
        in_2d,
        out_2d,
        in_2d.stride(0),
        out_2d.stride(0),
        d,
        float(beta),
        float(linear_beta) if linear_beta is not None else 0.0,
        HAS_LINEAR_BETA=linear_beta is not None,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 512 else 8,
    )
    return orig_out


def silu_and_mul_triton(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    in_2d, out_2d, orig_out = _prepare_2d_views(gate_up, out, gate_up.dtype)
    num_rows, d = out_2d.shape
    if num_rows == 0 or d == 0:
        return orig_out

    block_d = min(1024, triton.next_power_of_2(d))
    grid = (num_rows, triton.cdiv(d, block_d))
    _silu_and_mul_kernel[grid](
        in_2d,
        out_2d,
        in_2d.stride(0),
        out_2d.stride(0),
        d,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 512 else 8,
    )
    return orig_out
