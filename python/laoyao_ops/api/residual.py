"""Public residual connection operator APIs (Kimi-K3 Attention Residual).

All APIs dispatch deterministically to precompiled SM100/SM103 CUDA AOT `.so`
kernels with strict Fail-Fast validation and zero silent fallback.
Supports ANY dynamic `H > 0, H % 8 == 0`, ANY dynamic `T >= 0`, and ANY
`0 <= nvb <= min(255, NB)` (the H=7168, nvb<=8 Decode adaptive C=7/4
scatter-reduce cluster and Prefill persistent 1D TMA + TMEM kernels are
selected transparently as specialized fast paths).
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

_INT32_MAX = (1 << 31) - 1
_DECODE_CLUSTER_MAX_TOKENS = _INT32_MAX // 4
_FAST_HIDDEN_SIZE = 7168
_FAST_MAX_NVB = 8
_DYNAMIC_MAX_NVB = 255
ATTN_RES_DECODE_MAX_TOKENS = 37

_KEY_DYNAMIC: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_KEY_FAST_DECODE: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="decode")
_KEY_FAST_PREFILL: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="prefill")


def _normalize_phase(phase: Optional[Union[ExecPhase, str]]) -> Optional[ExecPhase]:
    if phase is None or phase == "auto":
        return None
    if isinstance(phase, ExecPhase):
        return phase
    try:
        return ExecPhase(phase)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported phase for attn_residual: {phase!r} (expected 'auto', 'decode', 'verify', or 'prefill')"
        ) from exc


def _select_attn_res_key(
    hidden_size: int,
    nvb: int,
    num_tokens: int,
    phase: Optional[Union[ExecPhase, str]],
    block_write_idx: int,
) -> StaticKey:
    resolved = _normalize_phase(phase)
    if (
        hidden_size != _FAST_HIDDEN_SIZE
        or nvb > _FAST_MAX_NVB
        or (0 <= block_write_idx < nvb)
    ):
        return _KEY_DYNAMIC
    if resolved is None:
        if num_tokens <= ATTN_RES_DECODE_MAX_TOKENS or (nvb <= 2 and num_tokens <= 64):
            return _KEY_FAST_DECODE
        return _KEY_FAST_PREFILL
    if resolved in (ExecPhase.DECODE, ExecPhase.VERIFY):
        return _KEY_FAST_DECODE
    return _KEY_FAST_PREFILL


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def attn_residual(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: Optional[torch.Tensor],
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    out: Optional[torch.Tensor] = None,
    *,
    phase: Optional[Union[ExecPhase, str]] = None,
    delta: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 Attention Residual (AttnRes) with optional fused delta add, snapshots, and output RMSNorm.

    Supports any dynamic `H > 0, H % 8 == 0`, any `T >= 0`, and any `0 <= nvb <= min(255, NB)`.
    When `delta` is provided, computes `prefix = bf16(float(prefix) + float(delta))` in-place
    before snapshotting to `bank[:, block_write_idx, :]` / `aux_out` and before AttnRes softmax
    over `[bank[:, :nvb, :], updated_prefix]`. When `nvb == 0`, softmax weight on `updated_prefix`
    is identically 1.0. When `out_norm_w` is None, skips output RMSNorm and returns `bf16(mixed)`.
    """
    eff_out_norm_eps = eps if out_norm_eps is None else out_norm_eps
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"attn_residual requires finite eps >= 0, got {eps}")
    if not (math.isfinite(eff_out_norm_eps) and eff_out_norm_eps >= 0.0):
        raise ValueError(f"attn_residual requires finite out_norm_eps >= 0, got {eff_out_norm_eps}")

    if not (prefix.is_cuda and bank.is_cuda and cw.is_cuda):
        raise ValueError("attn_residual requires CUDA tensors")
    dev = prefix.device
    if bank.device != dev or cw.device != dev:
        raise ValueError("prefix, bank, and cw must be on the same CUDA device")
    if (
        prefix.dtype != torch.bfloat16
        or bank.dtype != torch.bfloat16
        or cw.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"attn_residual only supports torch.bfloat16, got prefix={prefix.dtype}, "
            f"bank={bank.dtype}, cw={cw.dtype}"
        )

    if prefix.ndim != 2:
        raise ValueError(f"prefix must be 2D [T, H], got {tuple(prefix.shape)}")
    t, h = prefix.shape
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX:
        raise ValueError(f"attn_residual requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if t > _INT32_MAX:
        raise ValueError(f"attn_residual supports at most {_INT32_MAX} tokens, got {t}")
    if not prefix.is_contiguous():
        raise ValueError("attn_residual requires a contiguous prefix tensor")

    if bank.ndim != 3 or bank.shape[0] != t or bank.shape[2] != h:
        raise ValueError(f"bank must have shape [{t}, NB, {h}], got {tuple(bank.shape)}")
    nb_total = bank.shape[1]
    if nb_total > _INT32_MAX:
        raise ValueError(f"bank NB={nb_total} exceeds 32-bit limit {_INT32_MAX}")
    if bank.stride(2) != 1 or bank.stride(0) < 0 or bank.stride(1) < 0:
        raise ValueError(f"bank must have unit inner stride and non-negative strides, got {bank.stride()}")
    if nb_total > 0 and t > 1 and (bank.stride(0) % 8) != 0:
        raise ValueError(f"bank.stride(0) must be divisible by 8, got {bank.stride(0)}")
    if nb_total > 1 and (bank.stride(1) % 8) != 0:
        raise ValueError(f"bank.stride(1) must be divisible by 8, got {bank.stride(1)}")

    if not (0 <= nvb <= _DYNAMIC_MAX_NVB and nvb <= nb_total):
        raise ValueError(
            f"nvb must satisfy 0 <= nvb <= min({_DYNAMIC_MAX_NVB}, NB={nb_total}), got {nvb}"
        )

    eff_block_write_idx = (
        (nvb if write_prefix else -1) if block_write_idx is None else int(block_write_idx)
    )
    if eff_block_write_idx < -1 or eff_block_write_idx >= nb_total:
        raise ValueError(
            f"block_write_idx must be -1 or in [0, NB={nb_total}), got {eff_block_write_idx}"
        )

    if cw.shape != (h,) or not cw.is_contiguous():
        raise ValueError(f"cw must be contiguous with shape ({h},), got {tuple(cw.shape)}")

    has_out_norm = 1 if out_norm_w is not None else 0
    if out_norm_w is not None:
        if (
            not out_norm_w.is_cuda
            or out_norm_w.device != dev
            or out_norm_w.dtype != torch.bfloat16
            or out_norm_w.shape != (h,)
            or not out_norm_w.is_contiguous()
        ):
            raise ValueError(
                f"out_norm_w must be contiguous CUDA bfloat16 of shape ({h},) on {dev}"
            )
        ow_arg = out_norm_w
    else:
        ow_arg = cw

    has_delta = 1 if delta is not None else 0
    if delta is not None:
        if (
            not delta.is_cuda
            or delta.device != dev
            or delta.dtype != torch.bfloat16
            or delta.shape != (t, h)
            or not delta.is_contiguous()
        ):
            raise ValueError(
                f"delta must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}"
            )
        delta_arg = delta
    else:
        delta_arg = prefix

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if out.shape != prefix.shape or out.dtype != prefix.dtype or out.device != dev:
            raise ValueError("out must match prefix in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("attn_residual requires a contiguous out tensor")
        if eff_block_write_idx >= 0 and _buffers_overlap(out, bank):
            raise ValueError("attn_residual out must not overlap bank when writing a block")
        out_buf = out

    has_aux_out = 1 if aux_out is not None else 0
    if aux_out is not None:
        if (
            not aux_out.is_cuda
            or aux_out.device != dev
            or aux_out.dtype != torch.bfloat16
            or aux_out.shape != (t, h)
            or not aux_out.is_contiguous()
        ):
            raise ValueError(
                f"aux_out must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}"
            )
        if (
            _buffers_overlap(aux_out, out_buf)
            or _buffers_overlap(aux_out, prefix)
            or (eff_block_write_idx >= 0 and _buffers_overlap(aux_out, bank))
        ):
            raise ValueError("attn_residual aux_out must not overlap prefix, out, or written bank")
        aux_arg = aux_out
    else:
        aux_arg = out_buf

    key = _select_attn_res_key(h, nvb, t, phase, eff_block_write_idx)
    if key == _KEY_FAST_DECODE and t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"attn_residual decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {t}"
        )

    aot_fn = require_aot_kernel("attn_residual", key, device_index=dev.index)
    if t == 0:
        return out_buf

    bank_used = nvb > 0 or eff_block_write_idx >= 0
    if (
        (prefix.data_ptr() & 15) != 0
        or (bank_used and (bank.data_ptr() & 15) != 0)
        or (cw.data_ptr() & 15) != 0
        or (has_out_norm and (ow_arg.data_ptr() & 15) != 0)
        or (has_delta and (delta_arg.data_ptr() & 15) != 0)
        or (has_aux_out and (aux_arg.data_ptr() & 15) != 0)
        or (out_buf.data_ptr() & 15) != 0
    ):
        raise ValueError("attn_residual requires 16-byte aligned tensors (for vectorized/TMA loads)")

    bank_arg = bank if (nb_total > 0 and (bank.data_ptr() & 15) == 0) else prefix.unsqueeze(1)
    aot_fn(
        prefix,
        delta_arg,
        bank_arg,
        cw,
        ow_arg,
        out_buf,
        aux_arg,
        int(nvb),
        float(eps),
        float(eff_out_norm_eps),
        int(eff_block_write_idx),
        int(has_delta),
        int(has_out_norm),
        int(has_aux_out),
    )
    return out_buf
