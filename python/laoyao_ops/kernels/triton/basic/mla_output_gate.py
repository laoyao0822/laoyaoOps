"""Portable Triton fallback for Kimi-K3 MLA output gate: bf16(x * bf16(sigmoid(gate)))."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_output_gate_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Match eager torch.sigmoid(bf16) -> bf16, then bf16 multiply -> bf16.
    s = tl.sigmoid(g).to(x_ptr.dtype.element_ty)
    y = (x.to(tl.float32) * s.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, y, mask=mask)


def mla_output_gate_triton(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    numel = x.numel()
    if numel == 0:
        return out

    x_flat = x.contiguous().view(-1)
    g_flat = gate.contiguous().view(-1)
    o_flat = out.view(-1) if out.is_contiguous() else torch.empty_like(x_flat)

    block_size = 1024
    grid = (triton.cdiv(numel, block_size),)
    _mla_output_gate_kernel[grid](
        x_flat,
        g_flat,
        o_flat,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    if not out.is_contiguous():
        out.copy_(o_flat.view_as(out))
    return out
