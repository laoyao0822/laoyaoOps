"""Public residual connection operator APIs (Kimi-K3 Attention Residual).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
Supports ANY dynamic `H > 0, H % 8 == 0`, ANY dynamic `T >= 0`, and ANY
`1 <= nvb <= min(255, NB)` (the H=7168, nvb<=8 Decode 7-CTA Cluster & Prefill
1D TMA kernels are selected transparently as specialized fast paths).
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

_INT32_MAX = (1 << 31) - 1
_DECODE_CLUSTER_MAX_TOKENS = _INT32_MAX // 7
_FAST_HIDDEN_SIZE = 7168
_FAST_MAX_NVB = 8
_DYNAMIC_MAX_NVB = 255
ATTN_RES_DECODE_MAX_TOKENS = 64

_KEY_DYNAMIC: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_KEY_FAST_DECODE: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="decode")
_KEY_FAST_PREFILL: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="prefill")


def _normalize_phase(phase: Optional[Union[ExecPhase, str]]) -> Optional[ExecPhase]:
    if phase is None:
        return None
    if isinstance(phase, ExecPhase):
        return phase
    try:
        return ExecPhase(phase)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported phase for attn_residual: {phase!r} (expected 'decode', 'verify', or 'prefill')"
        ) from exc


def _select_attn_res_key(
    hidden_size: int,
    nvb: int,
    num_tokens: int,
    phase: Optional[Union[ExecPhase, str]],
) -> StaticKey:
    resolved = _normalize_phase(phase)
    if hidden_size != _FAST_HIDDEN_SIZE or nvb > _FAST_MAX_NVB:
        return _KEY_DYNAMIC
    if resolved is None:
        return _KEY_FAST_DECODE if num_tokens <= ATTN_RES_DECODE_MAX_TOKENS else _KEY_FAST_PREFILL
    if resolved in (ExecPhase.DECODE, ExecPhase.VERIFY):
        return _KEY_FAST_DECODE
    return _KEY_FAST_PREFILL


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def attn_residual(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: torch.Tensor,
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    out: Optional[torch.Tensor] = None,
    *,
    phase: Optional[Union[ExecPhase, str]] = None,
) -> torch.Tensor:
    """Kimi-K3 Attention Residual (AttnRes) with fused output RMSNorm and optional prefix snapshot.

    Supports any dynamic `H > 0, H % 8 == 0`, any `T >= 0`, and any `1 <= nvb <= min(255, NB)`.
    For `H == 7168, nvb <= 8`, transparently routes to the specialized 7-CTA Cluster (Decode)
    or persistent 1D TMA (Prefill) AOT kernel; for any other `(H, nvb)`, routes to the universal
    dynamic-H CuTe DSL AOT kernel. Zero silent fallback.
    """
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"attn_residual requires finite eps >= 0, got {eps}")
    if not (prefix.is_cuda and bank.is_cuda and cw.is_cuda and out_norm_w.is_cuda):
        raise ValueError("attn_residual requires CUDA tensors")
    dev = prefix.device
    if bank.device != dev or cw.device != dev or out_norm_w.device != dev:
        raise ValueError("prefix, bank, cw, and out_norm_w must be on the same CUDA device")
    if (
        prefix.dtype != torch.bfloat16
        or bank.dtype != torch.bfloat16
        or cw.dtype != torch.bfloat16
        or out_norm_w.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"attn_residual only supports torch.bfloat16, got prefix={prefix.dtype}, "
            f"bank={bank.dtype}, cw={cw.dtype}, out_norm_w={out_norm_w.dtype}"
        )

    if prefix.ndim != 2:
        raise ValueError(f"prefix must be 2D [T, H], got {tuple(prefix.shape)}")
    t, h = prefix.shape
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX:
        raise ValueError(f"attn_residual requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if t > _INT32_MAX:
        raise ValueError(f"attn_residual supports at most {_INT32_MAX} tokens, got {t}")
    if bank.ndim != 3 or bank.shape[0] != t or bank.shape[2] != h:
        raise ValueError(f"bank must have shape [{t}, NB, {h}], got {tuple(bank.shape)}")
    nb_total = bank.shape[1]
    if nb_total > _INT32_MAX or nb_total * h > _INT32_MAX:
        raise ValueError(f"bank inner slice NB*H={nb_total * h} exceeds 32-bit stride limit {_INT32_MAX}")
    if not (1 <= nvb <= _DYNAMIC_MAX_NVB and nvb <= nb_total):
        raise ValueError(
            f"nvb must satisfy 1 <= nvb <= min({_DYNAMIC_MAX_NVB}, NB={nb_total}), got {nvb}"
        )
    if write_prefix and nvb >= nb_total:
        raise ValueError(f"write_prefix=True requires nvb < NB ({nb_total}), got nvb={nvb}")
    if cw.shape != (h,) or out_norm_w.shape != (h,):
        raise ValueError(
            f"cw and out_norm_w must have shape ({h},), "
            f"got {tuple(cw.shape)} and {tuple(out_norm_w.shape)}"
        )
    if not (
        prefix.is_contiguous()
        and bank.is_contiguous()
        and cw.is_contiguous()
        and out_norm_w.is_contiguous()
    ):
        raise ValueError("attn_residual requires contiguous prefix, bank, cw, and out_norm_w tensors")

    key = _select_attn_res_key(h, nvb, t, phase)
    if key == _KEY_FAST_DECODE and t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"attn_residual decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {t}"
        )

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if out.shape != prefix.shape or out.dtype != prefix.dtype or out.device != dev:
            raise ValueError("out must match prefix in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("attn_residual requires a contiguous out tensor")
        if write_prefix and _buffers_overlap(out, bank):
            raise ValueError("attn_residual out must not overlap bank when write_prefix=True")
        out_buf = out

    aot_fn = require_aot_kernel("attn_residual", key, device_index=dev.index)
    if t == 0:
        return out_buf

    if (
        (prefix.data_ptr() & 15) != 0
        or (bank.data_ptr() & 15) != 0
        or (cw.data_ptr() & 15) != 0
        or (out_norm_w.data_ptr() & 15) != 0
        or (out_buf.data_ptr() & 15) != 0
    ):
        raise ValueError("attn_residual requires 16-byte aligned tensors (for vectorized/TMA loads)")

    aot_fn(
        prefix,
        bank,
        cw,
        out_norm_w,
        out_buf,
        int(nvb),
        float(eps),
        int(1 if write_prefix else 0),
    )
    return out_buf
