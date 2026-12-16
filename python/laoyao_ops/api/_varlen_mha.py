"""Public `varlen_mha_fwd` API (Variable-Length Bidirectional & Causal FlashAttention).

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT
`.so` symbols via TVM-FFI (`head_dim in {64, 128}`, BF16 Q/K/V/Out, FP32 accumulation),
with direct zero-copy support for non-contiguous strided Q/K/V/Out views, strict
Fail-Fast contract checks, zero silent fallback, zero `cutlass` runtime import,
zero `.item()` calls, and 100% CUDA Graph compatibility.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_workspace
from laoyao_ops.kernels.sm100.full_attn.varlen_mha import varlen_mha_workspace_bytes

__all__ = ["varlen_mha_fwd"]

_FLT32_MAX: float = 3.4028234e38
_VARLEN_MHA_KEYS: dict[int, StaticKey] = {
    64: canonicalize_key(dtype="bf16", head_dim=64),
    128: canonicalize_key(dtype="bf16", head_dim=128),
}
_FN_CACHE: dict[tuple[int, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(head_dim: int, dev_idx: Optional[int]) -> Any:
    ck = (head_dim, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel("varlen_mha_fwd", _VARLEN_MHA_KEYS[head_dim], device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _check_bf16_3d(op: str, name: str, t: torch.Tensor) -> None:
    if t.dtype is not torch.bfloat16 or t.ndim != 3:
        raise ValueError(f"{op}: {name} must be 3D bfloat16 [T, H, D]")
    s0, s1, s2 = t.stride()
    if s2 != 1:
        raise ValueError(f"{op}: {name} must have stride(2)==1, got {(s0, s1, s2)}")
    if t.shape[0] > 1 and (s0 <= 0 or (s0 & 7) != 0):
        raise ValueError(f"{op}: {name}.stride(0) ({s0}) must be positive and 8-element (16B) aligned")
    if t.shape[1] > 1 and (s1 <= 0 or (s1 & 7) != 0):
        raise ValueError(f"{op}: {name}.stride(1) ({s1}) must be positive and 8-element (16B) aligned")
    if t.numel() > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: {name} must be 16-byte aligned")


def _check_cu_seqlens(op: str, name: str, t: torch.Tensor, dev: torch.device) -> None:
    if t.ndim != 1 or t.dtype is not torch.int32 or t.device != dev or t.shape[0] < 1 or not t.is_contiguous():
        raise ValueError(f"{op}: {name} must be contiguous 1D CUDA int32 [B + 1] on {dev}")


def _check_nonneg_int(op: str, name: str, val: object) -> int:
    if type(val) is not int or val < 0:
        raise ValueError(f"{op}: {name} must be a non-negative int, got {val!r}")
    return val


def varlen_mha_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: int = 0,
    sm_scale: Optional[float] = None,
    is_causal: bool = False,
    *,
    max_seqlen_k: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Variable-Length Bidirectional & Causal FlashAttention Forward (BF16, `head_dim in {64, 128}`)."""
    op = "varlen_mha_fwd"

    dev = q.device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    if k.device != dev or v.device != dev:
        raise ValueError(f"{op}: q, k, v must be on {dev}, got k={k.device}, v={v.device}")

    _check_bf16_3d(op, "q", q)
    _check_bf16_3d(op, "k", k)
    _check_bf16_3d(op, "v", v)

    t_q, h_q, head_dim = q.shape
    t_k, h_kv, kd = k.shape
    if head_dim != 64 and head_dim != 128:
        raise ValueError(f"{op}: head_dim must be 64 or 128, got {head_dim}")
    if k.shape != v.shape or kd != head_dim:
        raise ValueError(f"{op}: k and v must have matching shape [T_k, H_kv, {head_dim}]")
    if h_q < 1 or h_kv < 1 or (h_q % h_kv) != 0:
        raise ValueError(f"{op}: requires H_q >= 1, H_kv >= 1, H_q % H_kv == 0; got H_q={h_q}, H_kv={h_kv}")

    _check_cu_seqlens(op, "cu_seqlens_q", cu_seqlens_q, dev)
    if cu_seqlens_k is None:
        if t_k != t_q:
            raise ValueError(f"{op}: cu_seqlens_k is None (self-attention) requires T_k == T_q, got T_k={t_k}, T_q={t_q}")
        cu_k = cu_seqlens_q
    else:
        _check_cu_seqlens(op, "cu_seqlens_k", cu_seqlens_k, dev)
        if cu_seqlens_k.shape[0] != cu_seqlens_q.shape[0]:
            raise ValueError(f"{op}: cu_seqlens_k length must match cu_seqlens_q length")
        cu_k = cu_seqlens_k

    b_size = cu_seqlens_q.shape[0] - 1
    if b_size == 0 and t_q != 0:
        raise ValueError(f"{op}: T_q={t_q} must be 0 when B=0")

    _check_nonneg_int(op, "max_seqlen_q", max_seqlen_q)
    _check_nonneg_int(op, "max_seqlen_k", max_seqlen_k)

    if sm_scale is None:
        scale_f = 1.0 / math.sqrt(head_dim)
    elif type(sm_scale) is float and -_FLT32_MAX <= sm_scale <= _FLT32_MAX:
        scale_f = sm_scale
    else:
        if isinstance(sm_scale, bool) or not isinstance(sm_scale, (int, float)):
            raise ValueError(f"{op}: sm_scale must be a finite float, got {sm_scale!r}")
        scale_f = float(sm_scale)
        if not (-_FLT32_MAX <= scale_f <= _FLT32_MAX):
            raise ValueError(f"{op}: sm_scale must be a finite FP32 value, got {sm_scale!r}")

    if out is None:
        out_t = torch.empty((t_q, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    else:
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        _check_bf16_3d(op, "out", out)
        if out.shape != q.shape:
            raise ValueError(f"{op}: out shape {tuple(out.shape)} must match q shape {tuple(q.shape)}")
        out_t = out

    fn = _get_fn(head_dim, dev.index)
    if b_size == 0 or t_q == 0:
        return out_t
    if t_k == 0:
        out_t.zero_()
        return out_t

    ws_bytes = varlen_mha_workspace_bytes(batch_size=b_size, total_q_tokens=t_q)
    ws = get_workspace(op, ws_bytes, dev)
    fn(q, k, v, cu_seqlens_q, cu_k, out_t, ws, scale_f, 1 if is_causal else 0)
    return out_t
