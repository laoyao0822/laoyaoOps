"""Triton kernels for RMSNorm and Fused-Add-RMSNorm on 1D varlen [T, H] tensors."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_single_pass_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    H,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    mean_sq = tl.sum(x_f32 * x_f32, axis=0) / H
    inv_rms = tl.math.rsqrt(mean_sq + eps)
    # Match PyTorch bf16 rounding: (x_f32 * inv_rms).to(x.dtype) * weight
    normed = (x_f32 * inv_rms).to(out_ptr.dtype.element_ty)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * out_row_stride + offs, normed * w, mask=mask)


@triton.jit
def _fused_add_rmsnorm_single_pass_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    x_row_stride,
    res_row_stride,
    out_row_stride,
    H,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0)
    r = tl.load(res_ptr + row * res_row_stride + offs, mask=mask, other=0.0)
    # Match eager residual = x + residual in native dtype, then normalize in FP32.
    added = x + r
    tl.store(res_ptr + row * res_row_stride + offs, added, mask=mask)

    added_f32 = added.to(tl.float32)
    mean_sq = tl.sum(added_f32 * added_f32, axis=0) / H
    inv_rms = tl.math.rsqrt(mean_sq + eps)
    normed = (added_f32 * inv_rms).to(out_ptr.dtype.element_ty)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * out_row_stride + offs, normed * w, mask=mask)


def _select_num_warps(block_h: int) -> int:
    if block_h <= 256:
        return 4
    if block_h <= 2048:
        return 8
    return 16


def rmsnorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if x.shape[-1] != weight.numel():
        raise ValueError(f"hidden size mismatch: x.shape[-1]={x.shape[-1]} vs weight={weight.numel()}")
    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must match x in shape, dtype, and device")

    h = x.shape[-1]
    x_2d = x if (x.dim() == 2 and x.stride(1) == 1) else x.contiguous().view(-1, h)
    if out.dim() == 2 and out.stride(1) == 1:
        out_2d = out
    elif out.is_contiguous():
        out_2d = out.view(-1, h)
    else:
        raise ValueError("out must be contiguous (or 2D with stride(-1) == 1)")

    num_rows = x_2d.shape[0]
    if num_rows == 0 or h == 0:
        return out

    block_h = triton.next_power_of_2(h)
    if block_h > 16384:
        raise ValueError(f"rmsnorm_triton single-pass supports H <= 16384, got {h}")

    _rmsnorm_single_pass_kernel[(num_rows,)](
        x_2d,
        weight.contiguous(),
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        h,
        float(eps),
        BLOCK_H=block_h,
        num_warps=_select_num_warps(block_h),
    )
    return out


def fused_add_rmsnorm_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape != residual.shape or x.dtype != residual.dtype or x.device != residual.device:
        raise ValueError("x and residual must match in shape, dtype, and device")
    if x.shape[-1] != weight.numel():
        raise ValueError(f"hidden size mismatch: x.shape[-1]={x.shape[-1]} vs weight={weight.numel()}")
    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must match x in shape, dtype, and device")

    h = x.shape[-1]
    x_2d = x if (x.dim() == 2 and x.stride(1) == 1) else x.contiguous().view(-1, h)
    if residual.dim() == 2 and residual.stride(1) == 1:
        res_2d = residual
    elif residual.is_contiguous():
        res_2d = residual.view(-1, h)
    else:
        raise ValueError("residual must be contiguous (or 2D with stride(-1) == 1) for in-place update")

    if out.dim() == 2 and out.stride(1) == 1:
        out_2d = out
    elif out.is_contiguous():
        out_2d = out.view(-1, h)
    else:
        raise ValueError("out must be contiguous (or 2D with stride(-1) == 1)")

    num_rows = x_2d.shape[0]
    if num_rows == 0 or h == 0:
        return out, residual

    block_h = triton.next_power_of_2(h)
    if block_h > 16384:
        raise ValueError(f"fused_add_rmsnorm_triton single-pass supports H <= 16384, got {h}")

    _fused_add_rmsnorm_single_pass_kernel[(num_rows,)](
        x_2d,
        res_2d,
        weight.contiguous(),
        out_2d,
        x_2d.stride(0),
        res_2d.stride(0),
        out_2d.stride(0),
        h,
        float(eps),
        BLOCK_H=block_h,
        num_warps=_select_num_warps(block_h),
    )
    return out, residual
