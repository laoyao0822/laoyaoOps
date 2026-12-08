"""Reference PyTorch implementations for dense GEMM operators."""

from __future__ import annotations

from typing import Optional

import torch

__all__ = ["skinny_bf16_gemm_ref"]


def skinny_bf16_gemm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32-accumulated reference for `skinny_bf16_gemm`.

    Computes `bf16(a.float() @ b.float().T + residual.float())` (or `bf16(a.float() @ b.float().T)`
    when `residual is None`) for arbitrary `a [..., K]` and `b [N, K]`.
    """
    acc = torch.matmul(a.float(), b.float().t())
    if residual is not None:
        acc = acc + residual.float()
    return acc.to(torch.bfloat16)
