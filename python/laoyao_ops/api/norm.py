"""Public normalization operator APIs (RMSNorm, Fused-Add-RMSNorm)."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops.kernels.triton.basic.rmsnorm import (
    fused_add_rmsnorm_triton,
    rmsnorm_triton,
)


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm over the last dimension of a flat varlen [T, H] CUDA tensor."""
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("rmsnorm requires CUDA tensors")
    return rmsnorm_triton(x, weight, eps=eps, out=out)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place residual addition `residual += x` fused with RMSNorm, returning `(normed, residual)`."""
    if not x.is_cuda or not residual.is_cuda or not weight.is_cuda:
        raise ValueError("fused_add_rmsnorm requires CUDA tensors")
    return fused_add_rmsnorm_triton(x, residual, weight, eps=eps, out=out)
