"""Public attention-related operator APIs (Full/SWA GQA, MLA output gate, KDA, DSA, Sparse MLA)."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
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
from laoyao_ops.api._paged_gqa import paged_gqa_fwd
from laoyao_ops.api._paged_kv_cache import paged_kv_cache_insert
from laoyao_ops.api._sparse_mla_fp8_bf16 import sparse_mla_fwd_bf16, sparse_mla_fwd_fp8
from laoyao_ops.api._varlen_mha import varlen_mha_fwd

__all__ = [
    "dense_mla_fwd",
    "merge_attn_states",
    "mla_kv_cache_insert",
    "mla_kv_gather_upconvert",
    "mla_output_gate",
    "mla_q_concat_quant",
    "mla_value_gate",
    "paged_gqa_fwd",
    "paged_kv_cache_insert",
    "sparse_mla_fwd",
    "sparse_mla_fwd_bf16",
    "sparse_mla_fwd_fp8",
    "sparse_mla_fwd_fp8_ds",
    "varlen_mha_fwd",
]

_INT32_MAX = (1 << 31) - 1
_MLA_GATE_MAX_NUMEL = _INT32_MAX * 256 * 8
_MLA_GATE_BF16_KEY = canonicalize_key(dtype="bf16")
_GATE_FN_CACHE: dict[Optional[int], Any] = register_kernel_cache({})


def mla_output_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 MLA output gate: out = bf16(x * bf16(sigmoid(gate))).

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    if not x.is_cuda or gate.device != x.device:
        raise ValueError("mla_output_gate requires CUDA tensors on the same device")
    if x.dtype is not torch.bfloat16 or gate.dtype is not torch.bfloat16 or x.shape != gate.shape:
        raise ValueError("x and gate must be bfloat16 with matching shape")
    if not (x.is_contiguous() and gate.is_contiguous()):
        raise ValueError("mla_output_gate requires contiguous x and gate tensors")

    numel = x.numel()
    if (numel & 7) != 0 or numel > _MLA_GATE_MAX_NUMEL:
        raise ValueError(f"mla_output_gate requires numel divisible by 8 and <= {_MLA_GATE_MAX_NUMEL}, got {numel}")

    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype is not torch.bfloat16 or out.device != x.device or not out.is_contiguous():
            raise ValueError("out must be contiguous bfloat16 matching x in shape and device")

    dev_idx = x.device.index
    aot_fn = _GATE_FN_CACHE.get(dev_idx)
    if aot_fn is None:
        aot_fn = require_aot_kernel("mla_output_gate", _MLA_GATE_BF16_KEY, device_index=dev_idx)
        _GATE_FN_CACHE[dev_idx] = aot_fn
    if numel == 0:
        return out

    if ((x.data_ptr() | gate.data_ptr() | out.data_ptr()) & 15) != 0:
        raise ValueError("mla_output_gate requires 16-byte aligned x, gate, and out tensors")

    if x.ndim == 1:
        aot_fn(x, gate, out)
    else:
        aot_fn(x.view(-1), gate.view(-1), out.view(-1))
    return out


def sparse_mla_fwd(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    kv_format: Optional[Union[KVCacheFormat, str]] = None,
    valid_counts: Optional[torch.Tensor] = None,
    q_scale: Optional[Union[torch.Tensor, float]] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    sm_scale: float = 192.0**-0.5,
    block_size: Optional[int] = None,
    block_stride_bytes: Optional[int] = None,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Unified Sparse MLA forward dispatching across `FP8_E4M3`, `BF16`, and `FP8_DS_MLA` KV caches."""
    if kv_format is None:
        if kv_cache.dtype == torch.bfloat16:
            fmt = KVCacheFormat.BF16
        elif kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn) and kv_cache.ndim == 3:
            last = kv_cache.size(2)
            if last == 656:
                fmt = KVCacheFormat.FP8_DS_MLA
            elif last == 576:
                fmt = KVCacheFormat.FP8_E4M3
            else:
                raise ValueError(
                    f"sparse_mla_fwd: cannot infer kv_format from kv_cache shape {tuple(kv_cache.shape)}"
                )
        else:
            raise ValueError(
                f"sparse_mla_fwd: cannot infer kv_format from kv_cache dtype={kv_cache.dtype}, "
                f"shape={tuple(kv_cache.shape)}"
            )
    else:
        fmt = KVCacheFormat(kv_format)

    bs = int(kv_cache.size(1)) if block_size is None and kv_cache.ndim == 3 else (block_size or 64)
    if fmt == KVCacheFormat.FP8_E4M3:
        if block_stride_bytes is not None and block_stride_bytes != kv_cache.stride(0):
            raise ValueError(
                f"sparse_mla_fwd (fp8_e4m3): block_stride_bytes={block_stride_bytes} must match "
                f"kv_cache.stride(0)={kv_cache.stride(0)}"
            )
        return sparse_mla_fwd_fp8(
            q,
            kv_cache,
            physical_topk,
            valid_counts=valid_counts,
            q_scale=q_scale,
            k_scale=k_scale,
            sm_scale=sm_scale,
            block_size=bs,
            block_stride_rows=block_stride_rows,
            return_lse=return_lse,
            out=out,
            out_lse=out_lse,
        )
    if fmt == KVCacheFormat.BF16:
        if q_scale is not None or k_scale is not None:
            raise ValueError("sparse_mla_fwd (bf16): q_scale and k_scale must be None")
        if block_stride_bytes is not None and block_stride_bytes != kv_cache.stride(0) * 2:
            raise ValueError(
                f"sparse_mla_fwd (bf16): block_stride_bytes={block_stride_bytes} must match "
                f"kv_cache.stride(0)*2={kv_cache.stride(0) * 2}"
            )
        return sparse_mla_fwd_bf16(
            q,
            kv_cache,
            physical_topk,
            valid_counts=valid_counts,
            sm_scale=sm_scale,
            block_size=bs,
            block_stride_rows=block_stride_rows,
            return_lse=return_lse,
            out=out,
            out_lse=out_lse,
        )
    if fmt == KVCacheFormat.FP8_DS_MLA:
        if q_scale is not None or k_scale is not None:
            raise ValueError("sparse_mla_fwd (fp8_ds_mla): q_scale and k_scale must be None")
        if block_size is not None and kv_cache.ndim == 3 and block_size != kv_cache.size(1):
            raise ValueError(
                f"sparse_mla_fwd (fp8_ds_mla): block_size={block_size} must match kv_cache.size(1)={kv_cache.size(1)}"
            )
        return sparse_mla_fwd_fp8_ds(
            q,
            kv_cache,
            physical_topk,
            valid_counts=valid_counts,
            sm_scale=sm_scale,
            block_stride_bytes=block_stride_bytes,
            block_stride_rows=block_stride_rows,
            return_lse=return_lse,
            out=out,
            out_lse=out_lse,
        )
    raise ValueError(
        f"sparse_mla_fwd: unsupported kv_format={fmt.value!r}; expected 'fp8_e4m3', 'bf16', or 'fp8_ds_mla'"
    )
