"""Public attention-related operator APIs (MLA output gate, KDA, DSA, Sparse MLA)."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key
from laoyao_ops.api._dense_and_ds_mla import (
    dense_mla_fwd,
    merge_attn_states,
    sparse_mla_fwd_fp8_ds,
)
from laoyao_ops.api._mla_helpers import (
    mla_kv_cache_insert,
    mla_kv_gather_upconvert,
    mla_q_concat_quant,
    mla_value_gate,
)

__all__ = [
    "dense_mla_fwd",
    "merge_attn_states",
    "mla_kv_cache_insert",
    "mla_kv_gather_upconvert",
    "mla_output_gate",
    "mla_q_concat_quant",
    "mla_value_gate",
    "sparse_mla_fwd_fp8_ds",
]

_INT32_MAX = (1 << 31) - 1
_MLA_GATE_MAX_NUMEL = _INT32_MAX * 256 * 8
_MLA_GATE_BF16_KEY = canonicalize_key(dtype="bf16")


def mla_output_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 MLA output gate: out = bf16(x * bf16(sigmoid(gate))).

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    if not x.is_cuda or not gate.is_cuda:
        raise ValueError("mla_output_gate requires CUDA tensors")
    if x.shape != gate.shape or x.dtype != gate.dtype or x.device != gate.device:
        raise ValueError("x and gate must match in shape, dtype, and device")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"mla_output_gate only supports torch.bfloat16, got {x.dtype}")
    if not (x.is_contiguous() and gate.is_contiguous()):
        raise ValueError("mla_output_gate requires contiguous x and gate tensors")

    numel = x.numel()
    if numel % 8 != 0:
        raise ValueError(f"mla_output_gate requires numel divisible by 8, got {numel}")
    if numel > _MLA_GATE_MAX_NUMEL:
        raise ValueError(f"mla_output_gate numel={numel} exceeds launch grid limit {_MLA_GATE_MAX_NUMEL}")

    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out must match x in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("mla_output_gate requires a contiguous out tensor")

    aot_fn = require_aot_kernel("mla_output_gate", _MLA_GATE_BF16_KEY, device_index=x.device.index)
    if numel == 0:
        return out

    if (x.data_ptr() & 15) != 0 or (gate.data_ptr() & 15) != 0 or (out.data_ptr() & 15) != 0:
        raise ValueError("mla_output_gate requires 16-byte aligned x, gate, and out tensors")

    aot_fn(x.view(-1), gate.view(-1), out.view(-1))
    return out
