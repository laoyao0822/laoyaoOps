"""Public attention-related operator APIs (MLA output gate, KDA, DSA, Sparse MLA)."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import get_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

_MLA_GATE_BF16_KEY = canonicalize_key(dtype="bf16")


def mla_output_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 MLA output gate: out = bf16(x * bf16(sigmoid(gate))).

    Dispatches to the precompiled CuTe DSL AOT `.so` kernel on supported SM100/SM103
    devices with zero compiler overhead, falling back to Triton otherwise.
    """
    if not x.is_cuda or not gate.is_cuda:
        raise ValueError("mla_output_gate requires CUDA tensors")
    if x.shape != gate.shape or x.dtype != gate.dtype or x.device != gate.device:
        raise ValueError("x and gate must match in shape, dtype, and device")

    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must match x in shape, dtype, and device")

    numel = x.numel()
    if numel == 0:
        return out

    if (
        x.dtype == torch.bfloat16
        and numel % 8 == 0
        and x.is_contiguous()
        and gate.is_contiguous()
        and out.is_contiguous()
        and (x.data_ptr() & 15) == 0
        and (gate.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
    ):
        aot_fn = get_aot_kernel("mla_output_gate", _MLA_GATE_BF16_KEY, device_index=x.device.index)
        if aot_fn is not None:
            aot_fn(x.view(-1), gate.view(-1), out.view(-1))
            return out

    from laoyao_ops.kernels.triton.basic.mla_output_gate import mla_output_gate_triton

    return mla_output_gate_triton(x, gate, out=out)
