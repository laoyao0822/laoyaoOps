"""Public dense GEMM operator APIs (BF16 Decode AOT + Prefill cuBLASLt).

Explicitly phase-routed (`ExecPhase.DECODE` vs `ExecPhase.PREFILL`) with zero
shape whitelists, zero `M <= 64` length cap, and zero silent fallback.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops.kernels.sm100.basic.bf16_gemm import (
    bf16_gemm_aot,
    bf16_gemm_decode_aot,
)


def bf16_gemm_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Blackwell CuTe DSL AOT BF16 Decode GEMM (`out[..., N] = x[..., K] @ weight[N, K]^T`).

    Supports ANY dynamic `M >= 0`, `N > 0 (N % 8 == 0)`, `K > 0 (K % 8 == 0)` with
    no shape whitelist, no `M` cap, zero `cutlass` runtime import, and zero silent fallback.
    """
    return bf16_gemm_decode_aot(x, weight, out=out)


def bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    phase: Union[ExecPhase, str] = ExecPhase.DECODE,
) -> torch.Tensor:
    """Phase-dispatched BF16 linear projection (`out[..., N] = x[..., K] @ weight[N, K]^T`).

    - `ExecPhase.DECODE` / `ExecPhase.VERIFY` (default): 100% precompiled dynamic CuTe DSL AOT `.so` for any `(M, N, K)`.
    - `ExecPhase.PREFILL`: `torch.mm(x_2d, weight.t(), out=out_2d)` (cuBLASLt).
    """
    return bf16_gemm_aot(x, weight, out=out, phase=phase)
