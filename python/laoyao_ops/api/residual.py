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

import math
from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "ATTN_RES_DECODE_MAX_TOKENS",
    "attn_residual",
    "attn_residual_mxfp8_quant",
]

_INT32_MAX = (1 << 31) - 1
_INF = math.inf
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

_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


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
    resolved = None if phase is None else _normalize_phase(op_name, phase)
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
    if resolved is ExecPhase.DECODE or resolved is ExecPhase.VERIFY:
        return _KEY_FAST_DECODE
    return _KEY_FAST_PREFILL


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
    delta2: Optional[torch.Tensor],
    out_norm_eps: Optional[float],
    block_write_idx: Optional[int],
    aux_out: Optional[torch.Tensor],
    h_div: int,
    max_tokens: int,
) -> tuple[
    torch.device,
    int,
    int,
    int,
    float,
    int,
    int,
    torch.Tensor,
    int,
    torch.Tensor,
    int,
    torch.Tensor,
    int,
    bool,
]:
    if (type(eps) is not float and (isinstance(eps, bool) or not isinstance(eps, (int, float)))) or not (
        0.0 <= eps < _INF
    ):
        raise ValueError(f"{op_name} requires finite eps >= 0, got {eps!r}")
    if out_norm_eps is None:
        eff_out_norm_eps = float(eps)
    else:
        if (
            type(out_norm_eps) is not float
            and (isinstance(out_norm_eps, bool) or not isinstance(out_norm_eps, (int, float)))
        ) or not (0.0 <= out_norm_eps < _INF):
            raise ValueError(f"{op_name} requires finite out_norm_eps >= 0, got {out_norm_eps!r}")
        eff_out_norm_eps = float(out_norm_eps)
    if type(write_prefix) is not bool:
        raise ValueError(f"{op_name}: write_prefix must be a bool, got {type(write_prefix).__name__}")
    if type(nvb) is not int:
        raise ValueError(f"{op_name}: nvb must be an int, got {type(nvb).__name__}")
    if block_write_idx is not None and type(block_write_idx) is not int:
        raise ValueError(f"{op_name}: block_write_idx must be an int or None, got {type(block_write_idx).__name__}")

    if not (prefix.is_cuda and bank.is_cuda and cw.is_cuda):
        raise ValueError(f"{op_name} requires CUDA tensors")
    dev = prefix.device
    if bank.device != dev or cw.device != dev:
        raise ValueError("prefix, bank, and cw must be on the same CUDA device")
    if prefix.dtype is not torch.bfloat16 or bank.dtype is not torch.bfloat16 or cw.dtype is not torch.bfloat16:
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
    bs0, bs1, bs2 = bank.stride()
    if bs2 != 1 or bs0 < 0 or bs1 < 0:
        raise ValueError(f"bank must have unit inner stride and non-negative strides, got {(bs0, bs1, bs2)}")
    if nb_total > 0 and t > 1 and (bs0 & 7) != 0:
        raise ValueError(f"bank.stride(0) must be divisible by 8, got {bs0}")
    if nb_total > 1 and (bs1 & 7) != 0:
        raise ValueError(f"bank.stride(1) must be divisible by 8, got {bs1}")

    if not (0 <= nvb <= _DYNAMIC_MAX_NVB and nvb <= nb_total):
        raise ValueError(
            f"nvb must satisfy 0 <= nvb <= min({_DYNAMIC_MAX_NVB}, NB={nb_total}), got {nvb}"
        )

    eff_block_write_idx = (nvb if write_prefix else -1) if block_write_idx is None else block_write_idx
    if eff_block_write_idx < -1 or eff_block_write_idx >= nb_total:
        raise ValueError(
            f"block_write_idx must be -1 or in [0, NB={nb_total}), got {eff_block_write_idx}"
        )

    if cw.ndim != 1 or cw.shape[0] != h or not cw.is_contiguous():
        raise ValueError(f"cw must be contiguous with shape ({h},), got {tuple(cw.shape)}")

    if out_norm_w is not None:
        if (
            out_norm_w.dtype is not torch.bfloat16
            or out_norm_w.device != dev
            or out_norm_w.ndim != 1
            or out_norm_w.shape[0] != h
            or not out_norm_w.is_contiguous()
        ):
            raise ValueError(f"out_norm_w must be contiguous CUDA bfloat16 of shape ({h},) on {dev}")
        has_out_norm = 1
        ow_arg = out_norm_w
    else:
        has_out_norm = 0
        ow_arg = cw

    if delta is not None:
        if (
            delta.dtype is not torch.bfloat16
            or delta.device != dev
            or delta.ndim != 2
            or delta.shape[0] != t
            or delta.shape[1] != h
            or not delta.is_contiguous()
        ):
            raise ValueError(f"delta must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}")
        has_delta = 1
        delta_arg = delta
    else:
        if delta2 is not None:
            raise ValueError(f"{op_name}: delta2 requires delta to be provided")
        has_delta = 0
        delta_arg = prefix

    if delta2 is not None:
        if (
            delta2.dtype is not torch.bfloat16
            or delta2.device != dev
            or delta2.ndim != 2
            or delta2.shape[0] != t
            or delta2.shape[1] != h
            or not delta2.is_contiguous()
        ):
            raise ValueError(f"delta2 must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}")
        has_delta2 = 1
        delta2_arg = delta2
    else:
        has_delta2 = 0
        delta2_arg = prefix

    if aux_out is not None:
        if (
            aux_out.dtype is not torch.bfloat16
            or aux_out.device != dev
            or aux_out.ndim != 2
            or aux_out.shape[0] != t
            or aux_out.shape[1] != h
            or not aux_out.is_contiguous()
        ):
            raise ValueError(f"aux_out must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}")
        has_aux_out = 1
    else:
        has_aux_out = 0

    bank_used = nvb > 0 or eff_block_write_idx >= 0
    return (
        dev,
        t,
        h,
        nb_total,
        eff_out_norm_eps,
        eff_block_write_idx,
        has_out_norm,
        ow_arg,
        has_delta,
        delta_arg,
        has_delta2,
        delta2_arg,
        has_aux_out,
        bank_used,
    )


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
    delta2: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 Attention Residual (AttnRes) with optional fused delta/delta2 add, snapshots, and output RMSNorm.

    Supports any dynamic `H > 0, H % 8 == 0`, any `T >= 0`, and any `0 <= nvb <= min(255, NB)`.
    When `delta` is provided (with `delta2=None`), computes `prefix = bf16(float(prefix) + float(delta))`
    in-place; when both `delta` and `delta2` are provided, accumulates in FP32 and rounds once to BF16:
    `prefix = bf16(float(prefix) + float(delta) + float(delta2))`, before snapshotting to
    `bank[:, block_write_idx, :]` / `aux_out` and before AttnRes softmax over `[bank[:, :nvb, :], updated_prefix]`.
    When `nvb == 0`, softmax weight on `updated_prefix` is identically 1.0. When `out_norm_w` is None,
    skips output RMSNorm and returns `bf16(mixed)`.
    """
    (
        dev,
        t,
        h,
        nb_total,
        eff_out_norm_eps,
        eff_block_write_idx,
        has_out_norm,
        ow_arg,
        has_delta,
        delta_arg,
        has_delta2,
        delta2_arg,
        has_aux_out,
        bank_used,
    ) = _validate_attn_res_inputs(
        "attn_residual",
        prefix,
        bank,
        cw,
        out_norm_w,
        nvb,
        eps,
        write_prefix,
        delta,
        delta2,
        out_norm_eps,
        block_write_idx,
        aux_out,
        8,
        _INT32_MAX,
    )

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if (
            out.dtype is not torch.bfloat16
            or out.device != dev
            or out.ndim != 2
            or out.shape[0] != t
            or out.shape[1] != h
        ):
            raise ValueError("out must match prefix in shape, dtype, and device")
        if not out.is_contiguous():
            raise ValueError("attn_residual requires a contiguous out tensor")
        out_buf = out

    aux_arg = aux_out if aux_out is not None else out_buf

    key = _select_attn_res_key("attn_residual", h, nvb, t, phase, eff_block_write_idx)
    if key == _KEY_FAST_DECODE and t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"attn_residual decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {t}"
        )

    aot_fn = _get_fn("attn_residual", key, dev.index)
    if t == 0:
        return out_buf

    ptr_or = prefix.data_ptr() | cw.data_ptr() | out_buf.data_ptr()
    if bank_used:
        ptr_or |= bank.data_ptr()
    if has_out_norm:
        ptr_or |= ow_arg.data_ptr()
    if has_delta:
        ptr_or |= delta_arg.data_ptr()
    if has_delta2:
        ptr_or |= delta2_arg.data_ptr()
    if aux_out is not None:
        ptr_or |= aux_out.data_ptr()
    if (ptr_or & 15) != 0:
        raise ValueError("attn_residual requires 16-byte aligned tensors (for vectorized/TMA loads)")

    bank_arg = bank if (nb_total > 0 and (bank_used or (bank.data_ptr() & 15) == 0)) else prefix.unsqueeze(1)
    aot_fn(
        prefix,
        delta_arg,
        delta2_arg,
        bank_arg,
        cw,
        ow_arg,
        out_buf,
        aux_arg,
        nvb,
        float(eps),
        eff_out_norm_eps,
        eff_block_write_idx,
        has_delta,
        has_delta2,
        has_out_norm,
        has_aux_out,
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
    delta2: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Fused Kimi-K3 Attention Residual + optional Output RMSNorm + OCP MXFP8 1x32 UE8M0 quantization.

    Computes in a single AOT kernel launch:
      1. Optional in-place `prefix = bf16(float(prefix) + float(delta))` (or when `delta2` is also provided,
         single-rounding FP32 sum `prefix = bf16(float(prefix) + float(delta) + float(delta2))`) and optional
         snapshots to `bank[:, eff_block_write_idx, :]` and `aux_out`.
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
    if type(swizzled) is not bool:
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    if type(return_bf16) is not bool:
        raise ValueError(f"{op_name}: return_bf16 must be a bool, got {type(return_bf16).__name__}")

    max_tokens = (_INT32_MAX - 127) if swizzled else _INT32_MAX
    (
        dev,
        t,
        h,
        nb_total,
        eff_out_norm_eps,
        eff_block_write_idx,
        has_out_norm,
        ow_arg,
        has_delta,
        delta_arg,
        has_delta2,
        delta2_arg,
        has_aux_out,
        bank_used,
    ) = _validate_attn_res_inputs(
        op_name,
        prefix,
        bank,
        cw,
        out_norm_w,
        nvb,
        eps,
        write_prefix,
        delta,
        delta2,
        out_norm_eps,
        block_write_idx,
        aux_out,
        32,
        max_tokens,
    )

    if out_q is None:
        out_q_buf = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            out_q.dtype is not torch.float8_e4m3fn
            or out_q.device != dev
            or out_q.ndim != 2
            or out_q.shape[0] != t
            or out_q.shape[1] != h
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape ({t}, {h}) on {dev}"
            )
        out_q_buf = out_q

    num_groups = h >> 5
    if swizzled:
        padded_t, padded_g = mxfp8_swizzled_scale_shape(t, h)
        expected_numel = padded_t * padded_g
        if out_scale is None:
            out_scale_buf = torch.empty((padded_t, padded_g), dtype=torch.uint8, device=dev)
        else:
            s_ndim = out_scale.ndim
            s_ok = (
                (s_ndim == 2 and out_scale.shape[0] == padded_t and out_scale.shape[1] == padded_g)
                or (s_ndim == 1 and out_scale.shape[0] == expected_numel)
            )
            if out_scale.dtype is not torch.uint8 or out_scale.device != dev or not s_ok or not out_scale.is_contiguous():
                raise ValueError(
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 of shape "
                    f"({padded_t}, {padded_g}) or ({expected_numel},) on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if out_scale_buf.ndim == 1 else out_scale_buf.view(-1)
    else:
        if out_scale is None:
            out_scale_buf = torch.empty((t, num_groups), dtype=torch.uint8, device=dev)
        else:
            if (
                out_scale.dtype is not torch.uint8
                or out_scale.device != dev
                or out_scale.ndim != 2
                or out_scale.shape[0] != t
                or out_scale.shape[1] != num_groups
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 of shape "
                    f"{(t, num_groups)} on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf

    write_bf16 = return_bf16 or (out_bf16 is not None)
    if write_bf16:
        if out_bf16 is None:
            out_bf16_buf = torch.empty_like(prefix)
        else:
            if (
                out_bf16.dtype is not torch.bfloat16
                or out_bf16.device != dev
                or out_bf16.ndim != 2
                or out_bf16.shape[0] != t
                or out_bf16.shape[1] != h
                or not out_bf16.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name}: out_bf16 must be contiguous CUDA bfloat16 of shape ({t}, {h}) on {dev}"
                )
            out_bf16_buf = out_bf16
        out_bf16_arg = out_bf16_buf
    else:
        out_bf16_buf = None
        out_bf16_arg = prefix

    aux_arg = aux_out if aux_out is not None else prefix

    key = _select_attn_res_key(
        op_name,
        h,
        nvb,
        t,
        phase,
        eff_block_write_idx,
        decode_max_tokens=ATTN_RES_MXFP8_DECODE_MAX_TOKENS,
        decode_low_nvb_max_tokens=ATTN_RES_MXFP8_LOW_NVB_DECODE_MAX_TOKENS,
    )
    if key == _KEY_FAST_DECODE and t > _DECODE_CLUSTER_MAX_TOKENS:
        raise ValueError(
            f"{op_name} decode cluster supports at most {_DECODE_CLUSTER_MAX_TOKENS} tokens, got {t}"
        )

    aot_fn = _get_fn(op_name, key, dev.index)
    if t == 0:
        if write_bf16:
            return out_q_buf, out_scale_buf, out_bf16_buf  # type: ignore[return-value]
        return out_q_buf, out_scale_buf

    ptr_or = prefix.data_ptr() | cw.data_ptr() | out_q_buf.data_ptr()
    if bank_used:
        ptr_or |= bank.data_ptr()
    if has_out_norm:
        ptr_or |= ow_arg.data_ptr()
    if has_delta:
        ptr_or |= delta_arg.data_ptr()
    if has_delta2:
        ptr_or |= delta2_arg.data_ptr()
    if aux_out is not None:
        ptr_or |= aux_out.data_ptr()
    if swizzled:
        ptr_or |= out_scale_buf.data_ptr()
    if out_bf16_buf is not None:
        ptr_or |= out_bf16_buf.data_ptr()
    if (ptr_or & 15) != 0:
        raise ValueError(f"{op_name} requires 16-byte aligned tensors")

    bank_arg = bank if (nb_total > 0 and (bank_used or (bank.data_ptr() & 15) == 0)) else prefix.unsqueeze(1)
    aot_fn(
        prefix,
        delta_arg,
        delta2_arg,
        bank_arg,
        cw,
        ow_arg,
        out_q_buf.view(torch.uint8),
        out_scale_arg,
        out_bf16_arg,
        aux_arg,
        nvb,
        float(eps),
        eff_out_norm_eps,
        eff_block_write_idx,
        has_delta,
        has_delta2,
        has_out_norm,
        has_aux_out,
        1 if write_bf16 else 0,
        1 if swizzled else 0,
    )
    if write_bf16:
        return out_q_buf, out_scale_buf, out_bf16_buf  # type: ignore[return-value]
    return out_q_buf, out_scale_buf
