"""Public residual connection operator APIs (Kimi-K3 Attention Residual).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
Supports ANY dynamic `H > 0, H % 8 == 0`, ANY dynamic `T >= 0`, and ANY
`1 <= nvb <= min(255, NB)` (the H=7168, nvb<=8 Decode 7-CTA Cluster & Prefill
1D TMA kernels are selected transparently as specialized fast paths).
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

_INT32_MAX = (1 << 31) - 1
_FAST_HIDDEN_SIZE = 7168
_FAST_MAX_NVB = 8
_DYNAMIC_MAX_NVB = 255
ATTN_RES_DECODE_MAX_TOKENS = 64

_KEY_DYNAMIC = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_KEY_FAST_DECODE = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="decode")
_KEY_FAST_PREFILL = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="prefill")


def _select_attn_res_key(
    hidden_size: int,
    nvb: int,
    num_tokens: int,
    phase: Optional[Union[ExecPhase, str]],
) -> str:
    if hidden_size != _FAST_HIDDEN_SIZE or nvb > _FAST_MAX_NVB:
        if phase is not None:
            # Validate phase argument even when routing to universal dynamic-H kernel.
            if isinstance(phase, ExecPhase):
                if phase not in (ExecPhase.DECODE, ExecPhase.PREFILL):
                    raise ValueError(
                        f"Unsupported phase for attn_residual: {phase!r} (expected DECODE or PREFILL)"
                    )
            elif phase not in ("decode", "prefill"):
                raise ValueError(
                    f"Unsupported phase for attn_residual: {phase!r} (expected 'decode' or 'prefill')"
                )
        return _KEY_DYNAMIC

    if phase is None:
        return _KEY_FAST_DECODE if num_tokens <= ATTN_RES_DECODE_MAX_TOKENS else _KEY_FAST_PREFILL
    if isinstance(phase, ExecPhase):
        if phase is ExecPhase.DECODE:
            return _KEY_FAST_DECODE
        if phase is ExecPhase.PREFILL:
            return _KEY_FAST_PREFILL
        raise ValueError(f"Unsupported phase for attn_residual: {phase!r} (expected DECODE or PREFILL)")
    if phase == "decode":
        return _KEY_FAST_DECODE
    if phase == "prefill":
        return _KEY_FAST_PREFILL
    raise ValueError(f"Unsupported phase for attn_residual: {phase!r} (expected 'decode' or 'prefill')")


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
    if h == 0 or (h % 8) != 0:
        raise ValueError(f"attn_residual requires hidden size H > 0 and divisible by 8, got H={h}")
    if t > _INT32_MAX:
        raise ValueError(f"attn_residual supports at most {_INT32_MAX} tokens, got {t}")
    if bank.ndim != 3 or bank.shape[0] != t or bank.shape[2] != h:
        raise ValueError(f"bank must have shape [{t}, NB, {h}], got {tuple(bank.shape)}")
    nb_total = bank.shape[1]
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

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if out.shape != prefix.shape or out.dtype != prefix.dtype or out.device != dev:
            raise ValueError("out must match prefix in shape, dtype, and device")
        out_buf = out

    if not (
        prefix.is_contiguous()
        and bank.is_contiguous()
        and cw.is_contiguous()
        and out_norm_w.is_contiguous()
        and out_buf.is_contiguous()
    ):
        raise ValueError("attn_residual requires contiguous prefix, bank, cw, out_norm_w, and out tensors")

    key = _select_attn_res_key(h, nvb, t, phase)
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
