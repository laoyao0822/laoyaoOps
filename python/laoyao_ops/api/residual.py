"""Public residual connection operator APIs (Kimi-K3 Attention Residual & Fused MXFP8 Quant).

All APIs dispatch deterministically to precompiled SM100/SM103 CUDA AOT `.so`
kernels with strict Fail-Fast validation and zero silent fallback.
Supports ANY dynamic `H > 0` (`H % 8 == 0` for `attn_residual`, `H % 32 == 0`
for `attn_residual_mxfp8_quant`), ANY dynamic `T >= 0`, and ANY
`0 <= nvb <= min(255, NB)` (the H=7168, nvb<=8 Decode adaptive C=7/4
scatter-reduce cluster and Prefill persistent 1D TMA + TMEM kernels are
selected transparently as specialized fast paths).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "ATTN_RES_DECODE_MAX_TOKENS",
    "attn_residual",
    "attn_residual_mxfp8_quant",
]

_INT32_MAX = (1 << 31) - 1
_DECODE_CLUSTER_MAX_TOKENS = _INT32_MAX // 4
_FAST_HIDDEN_SIZE = 7168
_FAST_MAX_NVB = 8
_DYNAMIC_MAX_NVB = 255
ATTN_RES_DECODE_MAX_TOKENS = 37
ATTN_RES_MXFP8_DECODE_MAX_TOKENS = 74
ATTN_RES_MXFP8_LOW_NVB_DECODE_MAX_TOKENS = 128

_KEY_DYNAMIC: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_KEY_FAST_DECODE: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="decode")
_KEY_FAST_PREFILL: StaticKey = canonicalize_key(dtype="bf16", hidden_size=_FAST_HIDDEN_SIZE, phase="prefill")


def _normalize_phase(op_name: str, phase: Optional[Union[ExecPhase, str]]) -> Optional[ExecPhase]:
    if phase is None or phase == "auto":
        return None
    if isinstance(phase, ExecPhase):
        return phase
    try:
        return ExecPhase(phase)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported phase for {op_name}: {phase!r} (expected 'auto', 'decode', 'verify', or 'prefill')"
        ) from exc


def _select_attn_res_key(
    op_name: str,
    hidden_size: int,
    nvb: int,
    num_tokens: int,
    phase: Optional[Union[ExecPhase, str]],
    block_write_idx: int,
    *,
    decode_max_tokens: int = ATTN_RES_DECODE_MAX_TOKENS,
    decode_low_nvb_max_tokens: int = 64,
) -> StaticKey:
    resolved = _normalize_phase(op_name, phase)
    if (
        hidden_size != _FAST_HIDDEN_SIZE
        or nvb > _FAST_MAX_NVB
        or (0 <= block_write_idx < nvb)
    ):
        return _KEY_DYNAMIC
    if resolved is None:
        if num_tokens <= decode_max_tokens or (nvb <= 2 and num_tokens <= decode_low_nvb_max_tokens):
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


@dataclass(frozen=True)
class _ValidatedAttnResInputs:
    dev: torch.device
    t: int
    h: int
    nb_total: int
    eff_out_norm_eps: float
    eff_block_write_idx: int
    has_out_norm: int
    ow_arg: torch.Tensor
    has_delta: int
    delta_arg: torch.Tensor
    has_aux_out: int
    bank_used: bool


def _validate_attn_res_inputs(
    op_name: str,
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: Optional[torch.Tensor],
    nvb: int,
    eps: float,
    write_prefix: bool,
    delta: Optional[torch.Tensor],
    out_norm_eps: Optional[float],
    block_write_idx: Optional[int],
    aux_out: Optional[torch.Tensor],
    *,
    h_div: int,
    max_tokens: int,
) -> _ValidatedAttnResInputs:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"{op_name} requires finite eps >= 0, got {eps!r}")
    eff_out_norm_eps = eps if out_norm_eps is None else out_norm_eps
    if (
        isinstance(eff_out_norm_eps, bool)
        or not isinstance(eff_out_norm_eps, (int, float))
        or not (math.isfinite(eff_out_norm_eps) and eff_out_norm_eps >= 0.0)
    ):
        raise ValueError(f"{op_name} requires finite out_norm_eps >= 0, got {eff_out_norm_eps!r}")
    if not isinstance(write_prefix, bool):
        raise ValueError(f"{op_name}: write_prefix must be a bool, got {type(write_prefix).__name__}")
    if isinstance(nvb, bool) or not isinstance(nvb, int):
        raise ValueError(f"{op_name}: nvb must be an int, got {type(nvb).__name__}")
    if block_write_idx is not None and (isinstance(block_write_idx, bool) or not isinstance(block_write_idx, int)):
        raise ValueError(f"{op_name}: block_write_idx must be an int or None, got {type(block_write_idx).__name__}")

    if not (
        isinstance(prefix, torch.Tensor)
        and isinstance(bank, torch.Tensor)
        and isinstance(cw, torch.Tensor)
        and prefix.is_cuda
        and bank.is_cuda
        and cw.is_cuda
    ):
        raise ValueError(f"{op_name} requires CUDA tensors")
    dev = prefix.device
    if bank.device != dev or cw.device != dev:
        raise ValueError("prefix, bank, and cw must be on the same CUDA device")
    if (
        prefix.dtype != torch.bfloat16
        or bank.dtype != torch.bfloat16
        or cw.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"{op_name} only supports torch.bfloat16, got prefix={prefix.dtype}, "
            f"bank={bank.dtype}, cw={cw.dtype}"
        )

    if prefix.ndim != 2:
        raise ValueError(f"prefix must be 2D [T, H], got {tuple(prefix.shape)}")
    t, h = prefix.shape
    if h == 0 or (h % h_div) != 0 or h > _INT32_MAX:
        raise ValueError(
            f"{op_name} requires 0 < H <= {_INT32_MAX} and H divisible by {h_div}, got H={h}"
        )
    if t > max_tokens:
        raise ValueError(f"{op_name} supports at most {max_tokens} tokens, got {t}")
    if not prefix.is_contiguous():
        raise ValueError(f"{op_name} requires a contiguous prefix tensor")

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
            not isinstance(out_norm_w, torch.Tensor)
            or not out_norm_w.is_cuda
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
            not isinstance(delta, torch.Tensor)
            or not delta.is_cuda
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

    has_aux_out = 1 if aux_out is not None else 0
    if aux_out is not None:
        if (
            not isinstance(aux_out, torch.Tensor)
            or not aux_out.is_cuda
            or aux_out.device != dev
            or aux_out.dtype != torch.bfloat16
            or aux_out.shape != (t, h)
            or not aux_out.is_contiguous()
        ):
            raise ValueError(
                f"aux_out must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}"
            )

    bank_used = nvb > 0 or eff_block_write_idx >= 0
    return _ValidatedAttnResInputs(
        dev=dev,
        t=t,
        h=h,
        nb_total=nb_total,
        eff_out_norm_eps=float(eff_out_norm_eps),
        eff_block_write_idx=eff_block_write_idx,
        has_out_norm=has_out_norm,
        ow_arg=ow_arg,
        has_delta=has_delta,
        delta_arg=delta_arg,
        has_aux_out=has_aux_out,
        bank_used=bank_used,
    )


def _check_common_alignment(
    op_name: str,
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    aux_out: Optional[torch.Tensor],
    v: _ValidatedAttnResInputs,
) -> None:
    if (
        (prefix.data_ptr() & 15) != 0
        or (v.bank_used and (bank.data_ptr() & 15) != 0)
        or (cw.data_ptr() & 15) != 0
        or (v.has_out_norm and (v.ow_arg.data_ptr() & 15) != 0)
        or (v.has_delta and (v.delta_arg.data_ptr() & 15) != 0)
        or (aux_out is not None and (aux_out.data_ptr() & 15) != 0)
    ):
        raise ValueError(f"{op_name} requires 16-byte aligned tensors (for vectorized/TMA loads)")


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
    v = _validate_attn_res_inputs(
        "attn_residual",
        prefix,
        bank,
        cw,
        out_norm_w,
        nvb,
        eps,
        write_prefix,
        delta,
        out_norm_eps,
        block_write_idx,
        aux_out,
        h_div=8,
        max_tokens=_INT32_MAX,
    )

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or out.shape != prefix.shape
            or out.dtype != prefix.dtype
            or out.device != v.dev
        ):
            raise ValueError("out must match prefix in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("attn_residual requires a contiguous out tensor")
        if v.eff_block_write_idx >= 0 and _buffers_overlap(out, bank):
            raise ValueError("attn_residual out must not overlap bank when writing a block")
        out_buf = out

    if aux_out is not None:
        if (
            _buffers_overlap(aux_out, out_buf)
            or _buffers_overlap(aux_out, prefix)
            or (v.eff_block_write_idx >= 0 and _buffers_overlap(aux_out, bank))
        ):
            raise ValueError("attn_residual aux_out must not overlap prefix, out, or written bank")
        aux_arg = aux_out
    else:
        aux_arg = out_buf

    key = _select_attn_res_key("attn_residual", v.h, nvb, v.t, phase, v.eff_block_write_idx)
    if key == _KEY_FAST_DECODE and v.t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"attn_residual decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {v.t}"
        )

    aot_fn = require_aot_kernel("attn_residual", key, device_index=v.dev.index)
    if v.t == 0:
        return out_buf

    _check_common_alignment("attn_residual", prefix, bank, cw, aux_out, v)
    if (out_buf.data_ptr() & 15) != 0:
        raise ValueError("attn_residual requires 16-byte aligned tensors (for vectorized/TMA loads)")

    bank_arg = bank if (v.nb_total > 0 and (bank.data_ptr() & 15) == 0) else prefix.unsqueeze(1)
    aot_fn(
        prefix,
        v.delta_arg,
        bank_arg,
        cw,
        v.ow_arg,
        out_buf,
        aux_arg,
        int(nvb),
        float(eps),
        v.eff_out_norm_eps,
        int(v.eff_block_write_idx),
        int(v.has_delta),
        int(v.has_out_norm),
        int(v.has_aux_out),
    )
    return out_buf


def attn_residual_mxfp8_quant(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: Optional[torch.Tensor],
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    *,
    swizzled: bool = True,
    return_bf16: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    out_bf16: Optional[torch.Tensor] = None,
    phase: Optional[Union[ExecPhase, str]] = None,
    delta: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Fused Kimi-K3 Attention Residual + optional Output RMSNorm + OCP MXFP8 1x32 UE8M0 quantization.

    Computes in a single AOT kernel launch:
      1. Optional in-place `prefix = bf16(float(prefix) + float(delta))` and optional snapshots
         to `bank[:, eff_block_write_idx, :]` and `aux_out`.
      2. FP32 AttnRes mixture `mixed` over `[bank[:, :nvb, :], updated_prefix]` (or `prefix` if `nvb == 0`).
      3. Optional FP32 output RMSNorm:
           - If `out_norm_w is not None`: `y_f32 = (mixed * rsqrt(mean(mixed^2) + out_norm_eps)) * out_norm_w`
           - Else: `y_f32 = mixed`
      4. Optional BF16 normed output write (`return_bf16=True` or `out_bf16 is not None`):
           `out_bf16 = bf16(y_f32)`
      5. OCP MXFP8 quantization (`group_size=32`, E4M3FN data + exact UE8M0 RCEIL scales):
           - `swizzled=True`: Blackwell `SWIZZLE_32_4_4` `(ceil(T/128)*128, ceil((H//32)/4)*4)` uint8
             with all row & column padding bytes strictly zeroed in-kernel.
           - `swizzled=False`: contiguous `[T, H // 32]` uint8.

    Returns:
      - If `not return_bf16 and out_bf16 is None`: `(out_q, out_scale)`
      - If `return_bf16 or out_bf16 is not None`:  `(out_q, out_scale, out_bf16)`
    """
    op_name = "attn_residual_mxfp8_quant"
    if not isinstance(swizzled, bool):
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    if not isinstance(return_bf16, bool):
        raise ValueError(f"{op_name}: return_bf16 must be a bool, got {type(return_bf16).__name__}")

    max_tokens = (_INT32_MAX - 127) if swizzled else _INT32_MAX
    v = _validate_attn_res_inputs(
        op_name,
        prefix,
        bank,
        cw,
        out_norm_w,
        nvb,
        eps,
        write_prefix,
        delta,
        out_norm_eps,
        block_write_idx,
        aux_out,
        h_div=32,
        max_tokens=max_tokens,
    )

    if out_q is None:
        out_q_buf = torch.empty((v.t, v.h), dtype=torch.float8_e4m3fn, device=v.dev)
    else:
        if (
            not isinstance(out_q, torch.Tensor)
            or not out_q.is_cuda
            or out_q.device != v.dev
            or out_q.dtype != torch.float8_e4m3fn
            or out_q.shape != (v.t, v.h)
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape ({v.t}, {v.h}) on {v.dev}"
            )
        out_q_buf = out_q

    num_groups = v.h // 32
    if swizzled:
        padded_t, padded_g = mxfp8_swizzled_scale_shape(v.t, v.h)
        expected_numel = padded_t * padded_g
        if out_scale is None:
            out_scale_buf = torch.empty((padded_t, padded_g), dtype=torch.uint8, device=v.dev)
        else:
            if (
                not isinstance(out_scale, torch.Tensor)
                or not out_scale.is_cuda
                or out_scale.device != v.dev
                or out_scale.dtype != torch.uint8
                or not out_scale.is_contiguous()
                or out_scale.shape not in ((padded_t, padded_g), (expected_numel,))
            ):
                raise ValueError(
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 of shape "
                    f"({padded_t}, {padded_g}) or ({expected_numel},) on {v.dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(-1)
    else:
        scale_shape = (v.t, num_groups)
        if out_scale is None:
            out_scale_buf = torch.empty(scale_shape, dtype=torch.uint8, device=v.dev)
        else:
            if (
                not isinstance(out_scale, torch.Tensor)
                or not out_scale.is_cuda
                or out_scale.device != v.dev
                or out_scale.dtype != torch.uint8
                or out_scale.shape != scale_shape
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 of shape "
                    f"{scale_shape} on {v.dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf

    write_bf16 = return_bf16 or (out_bf16 is not None)
    if write_bf16:
        if out_bf16 is None:
            out_bf16_buf = torch.empty_like(prefix)
        else:
            if (
                not isinstance(out_bf16, torch.Tensor)
                or not out_bf16.is_cuda
                or out_bf16.device != v.dev
                or out_bf16.dtype != torch.bfloat16
                or out_bf16.shape != (v.t, v.h)
                or not out_bf16.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name}: out_bf16 must be contiguous CUDA bfloat16 of shape ({v.t}, {v.h}) on {v.dev}"
                )
            out_bf16_buf = out_bf16
        out_bf16_arg = out_bf16_buf
    else:
        out_bf16_buf = None
        out_bf16_arg = prefix

    # Strict non-overlap checks across outputs and inputs.
    if (
        _buffers_overlap(out_q_buf, out_scale_buf)
        or _buffers_overlap(out_q_buf, prefix)
        or _buffers_overlap(out_scale_buf, prefix)
        or _buffers_overlap(out_q_buf, cw)
        or _buffers_overlap(out_scale_buf, cw)
        or (v.bank_used and (_buffers_overlap(out_q_buf, bank) or _buffers_overlap(out_scale_buf, bank)))
        or (v.has_out_norm and (_buffers_overlap(out_q_buf, v.ow_arg) or _buffers_overlap(out_scale_buf, v.ow_arg)))
        or (v.has_delta and (_buffers_overlap(out_q_buf, v.delta_arg) or _buffers_overlap(out_scale_buf, v.delta_arg)))
        or (aux_out is not None and (_buffers_overlap(out_q_buf, aux_out) or _buffers_overlap(out_scale_buf, aux_out)))
        or (
            out_bf16_buf is not None
            and (_buffers_overlap(out_q_buf, out_bf16_buf) or _buffers_overlap(out_scale_buf, out_bf16_buf))
        )
    ):
        raise ValueError(f"{op_name}: out_q and out_scale must not alias any other tensor")

    if out_bf16_buf is not None:
        if (
            _buffers_overlap(out_bf16_buf, prefix)
            or _buffers_overlap(out_bf16_buf, cw)
            or (v.bank_used and _buffers_overlap(out_bf16_buf, bank))
            or (v.has_out_norm and _buffers_overlap(out_bf16_buf, v.ow_arg))
            or (v.has_delta and _buffers_overlap(out_bf16_buf, v.delta_arg))
            or (aux_out is not None and _buffers_overlap(out_bf16_buf, aux_out))
        ):
            raise ValueError(f"{op_name}: out_bf16 must not alias prefix, bank, weights, delta, or aux_out")

    if aux_out is not None:
        if _buffers_overlap(aux_out, prefix) or (
            v.eff_block_write_idx >= 0 and _buffers_overlap(aux_out, bank)
        ):
            raise ValueError(f"{op_name}: aux_out must not overlap prefix or written bank")
        aux_arg = aux_out
    else:
        aux_arg = prefix

    key = _select_attn_res_key(
        op_name,
        v.h,
        nvb,
        v.t,
        phase,
        v.eff_block_write_idx,
        decode_max_tokens=ATTN_RES_MXFP8_DECODE_MAX_TOKENS,
        decode_low_nvb_max_tokens=ATTN_RES_MXFP8_LOW_NVB_DECODE_MAX_TOKENS,
    )
    if key == _KEY_FAST_DECODE and v.t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"{op_name} decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {v.t}"
        )

    aot_fn = require_aot_kernel(op_name, key, device_index=v.dev.index)
    if v.t == 0:
        if write_bf16:
            return out_q_buf, out_scale_buf, out_bf16_buf  # type: ignore[return-value]
        return out_q_buf, out_scale_buf

    _check_common_alignment(op_name, prefix, bank, cw, aux_out, v)
    if (
        (out_q_buf.data_ptr() & 15) != 0
        or (swizzled and (out_scale_buf.data_ptr() & 15) != 0)
        or (out_bf16_buf is not None and (out_bf16_buf.data_ptr() & 15) != 0)
    ):
        raise ValueError(f"{op_name} requires 16-byte aligned output tensors")

    bank_arg = bank if (v.nb_total > 0 and (bank.data_ptr() & 15) == 0) else prefix.unsqueeze(1)
    out_q_u8 = out_q_buf.view(torch.uint8)
    aot_fn(
        prefix,
        v.delta_arg,
        bank_arg,
        cw,
        v.ow_arg,
        out_q_u8,
        out_scale_arg,
        out_bf16_arg,
        aux_arg,
        int(nvb),
        float(eps),
        v.eff_out_norm_eps,
        int(v.eff_block_write_idx),
        int(v.has_delta),
        int(v.has_out_norm),
        int(v.has_aux_out),
        1 if write_bf16 else 0,
        1 if swizzled else 0,
    )
    if write_bf16:
        return out_q_buf, out_scale_buf, out_bf16_buf  # type: ignore[return-value]
    return out_q_buf, out_scale_buf
