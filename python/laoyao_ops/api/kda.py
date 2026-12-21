"""Public KDA (Kimi Delta Attention) & RecoverSSM operator APIs.

All 6 KDA operators dispatch deterministically to precompiled Blackwell SM100/SM103
CuTe DSL + offline CUDA AOT `.so` symbols via TVM-FFI with strict Fail-Fast contract
checks, zero silent fallback, unified dual-slot COW + slot-0 padding sink semantics,
and full CUDA Graph compatibility:

1. `kda_causal_conv1d_prefill`: 1-launch packed QKV varlen causal Conv1D (`d_conv=4`).
2. `kda_chunk_prefill`: Fused Chunkwise WY (`BT=64, BC=16, K=V=128`) with persistent
   TMEM FP32 state and optional 16-token-aligned prefix checkpoint export.
3. `kda_fused_decode`: 1-token full fusion (`[f_b_proj] + conv1d + gate + L2Norm +
   delta-rule step + sigmoid-gated RMSNorm`).
4. `kda_recoverssm_verify`: RecoverSSM Standard & Deferred Fused speculative verify
   (`1 <= Q <= 8`, optional `f_b_proj` and sigmoid-gated RMSNorm).
5. `kda_recoverssm_commit`: Multi-layer 1-launch `conv_state` compaction + 1-launch
   closed-form `ssm_state` fold with optional `align`-mode boundary snapshot write.
6. `kda_state_copy`: Single/multi-layer 256-bit vectorized slot copy for `conv_state`
   and `ssm_state`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional, Sequence

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.kda.prefill.chunk_kda import kda_chunk_prefill_workspace_bytes

_KDA_HEAD_DIM: int = 128
_KDA_CONV_WIDTH: int = 4
_FLT32_MAX: float = 3.4028234e38
_FLT32_MIN_POS: float = 1e-37
_GRID_MAX: int = 65535

_STATE_DTYPE_KEYS: dict[torch.dtype, StaticKey] = {
    torch.float32: canonicalize_key(state_dtype="fp32"),
    torch.bfloat16: canonicalize_key(state_dtype="bf16"),
}

_STATE_DTYPE_MXFP8_KEYS: dict[torch.dtype, StaticKey] = {
    torch.float32: canonicalize_key(state_dtype="fp32", out_dtype="mxfp8"),
    torch.bfloat16: canonicalize_key(state_dtype="bf16", out_dtype="mxfp8"),
}

_MXFP8_SF_DTYPES: tuple[torch.dtype, ...] = (
    (torch.uint8, torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else (torch.uint8,)
)

_CONV_STATE_DTYPE_KEYS: dict[torch.dtype, StaticKey] = {
    torch.bfloat16: canonicalize_key(conv_state_dtype="bf16"),
    torch.float32: canonicalize_key(conv_state_dtype="fp32"),
}

_STATE_COPY_KEY: StaticKey = canonicalize_key(mode="multi_layer")

_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})
_get_raw_stream = getattr(
    torch._C, "_cuda_getCurrentRawStream", lambda idx: torch.cuda.current_stream(idx).cuda_stream
)
_UNIFORM_QSL_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}
_is_capturing = getattr(torch._C, "_cuda_isCurrentStreamCapturing", torch.cuda.is_current_stream_capturing)


def _is_capturing_on(dev_idx: int) -> bool:
    if torch.cuda.current_device() == dev_idx:
        return bool(_is_capturing())
    with torch.cuda.device(dev_idx):
        return bool(_is_capturing())


def _get_uniform_qsl(dev: torch.device, b_size: int, q_uniform: int) -> torch.Tensor:
    dev_idx = dev.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    key = (dev_idx, _get_raw_stream(dev_idx), b_size, q_uniform)
    qsl = _UNIFORM_QSL_CACHE.get(key)
    if qsl is not None:
        return qsl
    if q_uniform == 0:
        qsl = torch.zeros((b_size + 1,), dtype=torch.int32, device=dev)
    else:
        qsl = torch.arange(0, b_size * q_uniform + 1, q_uniform, dtype=torch.int32, device=dev)
    if not _is_capturing_on(dev_idx) and len(_UNIFORM_QSL_CACHE) < 128:
        _UNIFORM_QSL_CACHE[key] = qsl
    return qsl


# ---------------------------------------------------------------------------
# Internal fast-path lookup, validation & layout helpers
# ---------------------------------------------------------------------------


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    cache_key = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(cache_key)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[cache_key] = fn
    return fn


def _check_align16(op_name: str, name: str, t: torch.Tensor) -> None:
    if t.numel() > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: {name} must be 16-byte aligned")


def _check_f32_scalar(
    op_name: str, name: str, val: object, *, positive: bool = False
) -> float:
    if type(val) is float:
        f = val
    elif isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{op_name}: {name} must be a finite float, got {val!r}")
    else:
        f = float(val)
    if not (-_FLT32_MAX <= f <= _FLT32_MAX):
        raise ValueError(f"{op_name}: {name} must be a finite FP32 value, got {val!r}")
    if positive and f < _FLT32_MIN_POS:
        raise ValueError(f"{op_name}: {name} must be >= {_FLT32_MIN_POS}, got {val!r}")
    return f


def _check_lower_bound(op_name: str, lower_bound: Optional[float]) -> tuple[int, float]:
    if lower_bound is None:
        return 0, 0.0
    if type(lower_bound) is float and -_FLT32_MAX <= lower_bound <= 0.0:
        return 1, lower_bound
    lb = _check_f32_scalar(op_name, "lower_bound", lower_bound)
    if lb > 0.0:
        raise ValueError(f"{op_name}: lower_bound must be <= 0.0 or None, got {lb}")
    return 1, lb


def _normalize_conv_weight(op_name: str, conv_weight: torch.Tensor, dim3: int) -> torch.Tensor:
    if conv_weight.dtype is not torch.float32 or not conv_weight.is_contiguous():
        raise ValueError(
            f"{op_name}: conv_weight must be contiguous float32, "
            f"got dtype={conv_weight.dtype}, contiguous={conv_weight.is_contiguous()}"
        )
    nd = conv_weight.ndim
    if nd == 2 and conv_weight.shape[0] == dim3 and conv_weight.shape[1] == _KDA_CONV_WIDTH:
        w = conv_weight
    elif (
        nd == 3
        and conv_weight.shape[0] == dim3
        and conv_weight.shape[1] == 1
        and conv_weight.shape[2] == _KDA_CONV_WIDTH
    ):
        w = conv_weight.view(dim3, _KDA_CONV_WIDTH)
    else:
        raise ValueError(
            f"{op_name}: conv_weight must have shape ({dim3}, 4) or ({dim3}, 1, 4), "
            f"got {tuple(conv_weight.shape)}"
        )
    if (w.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: conv_weight must be 16-byte aligned")
    return w


def _normalize_conv_state(
    op_name: str,
    conv_state: torch.Tensor,
    dim3: int,
    conv_layout: str,
    *,
    min_state_len: int = 3,
) -> tuple[torch.Tensor, int]:
    """Normalize SD `[slots, L, dim3]` or DS `[slots, dim3, L]` to logical `[slots, dim3, L]`."""
    if conv_state.ndim != 3 or conv_state.shape[0] < 1:
        raise ValueError(
            f"{op_name}: conv_state must be 3D with num_slots >= 1, got shape={tuple(conv_state.shape)}"
        )
    dt = conv_state.dtype
    if dt is not torch.bfloat16 and dt is not torch.float32:
        raise ValueError(f"{op_name}: conv_state dtype must be bfloat16 or float32, got {dt}")
    if conv_layout == "SD":
        if conv_state.shape[2] != dim3 or conv_state.stride(2) != 1:
            raise ValueError(
                f"{op_name}: SD conv_state must have shape [slots, >={min_state_len}, {dim3}] with stride(2)==1"
            )
        state_len = conv_state.shape[1]
        view = conv_state.transpose(1, 2)
    elif conv_layout == "DS":
        if conv_state.shape[1] != dim3 or conv_state.stride(2) != 1:
            raise ValueError(
                f"{op_name}: DS conv_state must have shape [slots, {dim3}, >={min_state_len}] with stride(2)==1"
            )
        state_len = conv_state.shape[2]
        view = conv_state
    else:
        raise ValueError(f"{op_name}: conv_layout must be 'SD' or 'DS', got {conv_layout!r}")
    if state_len < min_state_len:
        raise ValueError(f"{op_name}: conv_state length must be >= {min_state_len}, got {state_len}")
    return view, state_len


def _check_index_1d(op_name: str, name: str, t: torch.Tensor, expected_len: int) -> None:
    if t.ndim != 1 or t.dtype is not torch.int32 or t.shape[0] != expected_len or not t.is_contiguous():
        raise ValueError(
            f"{op_name}: {name} must be contiguous int32 [{expected_len}], "
            f"got shape={tuple(t.shape)}, dtype={t.dtype}, contiguous={t.is_contiguous()}"
        )


def _check_has_init(
    op_name: str, has_initial_state: Optional[torch.Tensor], expected_len: int, dev: torch.device
) -> tuple[torch.Tensor, int]:
    if has_initial_state is None:
        return get_dummy_tensor(dev, torch.uint8, (1,)), 0
    dt = has_initial_state.dtype
    if (
        has_initial_state.ndim != 1
        or (dt is not torch.bool and dt is not torch.uint8)
        or has_initial_state.shape[0] != expected_len
        or not has_initial_state.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: has_initial_state must be contiguous bool/uint8 [{expected_len}], "
            f"got shape={tuple(has_initial_state.shape)}, dtype={dt}"
        )
    u8 = has_initial_state.view(torch.uint8) if dt is torch.bool else has_initial_state
    return u8, 1


def _check_dt_bias(op_name: str, dt_bias: torch.Tensor, num_heads: int) -> None:
    d_proj = num_heads * _KDA_HEAD_DIM
    if dt_bias.dtype is not torch.float32 or not dt_bias.is_contiguous():
        raise ValueError(f"{op_name}: dt_bias must be contiguous float32")
    nd = dt_bias.ndim
    if not (
        (nd == 1 and dt_bias.shape[0] == d_proj)
        or (nd == 2 and dt_bias.shape[0] == num_heads and dt_bias.shape[1] == _KDA_HEAD_DIM)
    ):
        raise ValueError(
            f"{op_name}: dt_bias must have shape ({num_heads}, 128) or ({d_proj},), got {tuple(dt_bias.shape)}"
        )


def _check_ssm_state(
    op_name: str,
    ssm_state: torch.Tensor,
    num_heads: int,
    *,
    allow_strided_head: bool = False,
    slot_elem_div: int = 0,
) -> StaticKey:
    if ssm_state.ndim != 4 or ssm_state.shape[0] < 1:
        raise ValueError(
            f"{op_name}: ssm_state must be 4D [slots>=1, H, 128, 128], got {tuple(ssm_state.shape)}"
        )
    key = _STATE_DTYPE_KEYS.get(ssm_state.dtype)
    if key is None:
        raise ValueError(f"{op_name}: ssm_state dtype must be float32 or bfloat16, got {ssm_state.dtype}")
    if ssm_state.shape[1] != num_heads or ssm_state.shape[2] != _KDA_HEAD_DIM or ssm_state.shape[3] != _KDA_HEAD_DIM:
        raise ValueError(
            f"{op_name}: ssm_state shape must be [slots, {num_heads}, 128, 128], got {tuple(ssm_state.shape)}"
        )
    s0, s1, s2, s3 = ssm_state.stride()
    if s3 != 1 or s2 != _KDA_HEAD_DIM:
        raise ValueError(f"{op_name}: ssm_state inner strides must be (..., 128, 1), got {(s0, s1, s2, s3)}")
    if not allow_strided_head and num_heads > 1 and s1 != 16384:
        raise ValueError(f"{op_name}: ssm_state.stride(1) must be 16384, got {s1}")
    es = ssm_state.element_size()
    if (ssm_state.data_ptr() & 15) != 0 or ((s0 * es) & 15) != 0:
        raise ValueError(f"{op_name}: ssm_state base and stride(0) must be 16-byte aligned")
    if slot_elem_div and (s0 % slot_elem_div) != 0:
        raise ValueError(f"{op_name}: ssm_state.stride(0) ({s0}) must be divisible by {slot_elem_div}")
    if allow_strided_head and ((s1 * es) & 15) != 0:
        raise ValueError(f"{op_name}: ssm_state.stride(1) ({s1}) must be 16-byte aligned")
    return key


def _check_proj_2d_or_3d(
    op_name: str,
    name: str,
    t: torch.Tensor,
    rows: int,
    num_heads: int,
    *,
    require_contiguous_heads: bool = False,
) -> None:
    if t.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name}: {name} must be bfloat16, got {t.dtype}")
    nd = t.ndim
    if nd == 2:
        if t.shape[0] != rows or t.shape[1] != num_heads * _KDA_HEAD_DIM or t.stride(1) != 1:
            raise ValueError(
                f"{op_name}: {name} must have shape ({rows}, {num_heads * _KDA_HEAD_DIM}) with stride(1)==1"
            )
    elif nd == 3:
        if (
            t.shape[0] != rows
            or t.shape[1] != num_heads
            or t.shape[2] != _KDA_HEAD_DIM
            or t.stride(2) != 1
        ):
            raise ValueError(
                f"{op_name}: {name} must have shape ({rows}, {num_heads}, 128) with stride(2)==1"
            )
        if require_contiguous_heads and t.stride(1) != _KDA_HEAD_DIM:
            raise ValueError(f"{op_name}: 3D {name} must have stride(1)==128, got stride={t.stride()}")
    else:
        raise ValueError(f"{op_name}: {name} must be 2D or 3D, got ndim={nd}")


def _check_norm_weight(op_name: str, norm_weight: torch.Tensor) -> None:
    dt = norm_weight.dtype
    if (
        norm_weight.ndim != 1
        or norm_weight.shape[0] != _KDA_HEAD_DIM
        or (dt is not torch.bfloat16 and dt is not torch.float32)
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: norm_weight must be contiguous bf16/fp32 [128], "
            f"got shape={tuple(norm_weight.shape)}, dtype={dt}"
        )


def _check_gate_inputs(
    op_name: str,
    rows: int,
    num_heads: int,
    dev: torch.device,
    raw_g: Optional[torch.Tensor],
    f_a: Optional[torch.Tensor],
    f_b_weight: Optional[torch.Tensor],
    *,
    require_contiguous_heads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate mutually exclusive `raw_g` vs `(f_a, f_b_weight)` gate inputs."""
    if raw_g is not None:
        if f_a is not None or f_b_weight is not None:
            raise ValueError(f"{op_name}: specify exactly one of `raw_g` OR `(f_a, f_b_weight)`")
        _check_proj_2d_or_3d(
            op_name, "raw_g", raw_g, rows, num_heads, require_contiguous_heads=require_contiguous_heads
        )
        return raw_g, get_dummy_tensor(dev, torch.bfloat16, (1, 1)), 0
    if f_a is None or f_b_weight is None:
        raise ValueError(f"{op_name}: specify exactly one of `raw_g` OR `(f_a, f_b_weight)`")
    d_proj = num_heads * _KDA_HEAD_DIM
    if (
        f_a.ndim != 2
        or f_a.shape[0] != rows
        or f_a.shape[1] != _KDA_HEAD_DIM
        or f_a.dtype is not torch.bfloat16
        or f_a.stride(1) != 1
    ):
        raise ValueError(f"{op_name}: f_a must be bfloat16 ({rows}, 128) with stride(1)==1")
    if (
        f_b_weight.ndim != 2
        or f_b_weight.shape[0] != d_proj
        or f_b_weight.shape[1] != _KDA_HEAD_DIM
        or f_b_weight.dtype is not torch.bfloat16
        or not f_b_weight.is_contiguous()
    ):
        raise ValueError(f"{op_name}: f_b_weight must be contiguous bfloat16 ({d_proj}, 128)")
    if (f_b_weight.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: f_b_weight must be 16-byte aligned")
    return f_a, f_b_weight, 1


def _prepare_kda_mxfp8_outputs(
    op_name: str,
    rows: int,
    num_heads: int,
    swizzled: bool,
    dev: torch.device,
    out_q: Optional[torch.Tensor],
    out_sf: Optional[torch.Tensor],
    *,
    zero_init_unreferenced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate/allocate contiguous OCP MXFP8 `(out_q, out_sf)` outputs and zero-copy uint8 views."""
    if type(swizzled) is not bool:
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")

    d_proj = num_heads * _KDA_HEAD_DIM
    num_groups = num_heads * 4
    padded_rows = ((rows + 127) // 128) * 128

    if out_q is None:
        if zero_init_unreferenced:
            out_q_buf = torch.zeros((rows, d_proj), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        else:
            out_q_buf = torch.empty((rows, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            out_q.device != dev
            or out_q.dtype is not torch.float8_e4m3fn
            or out_q.ndim != 2
            or out_q.shape[0] != rows
            or out_q.shape[1] != d_proj
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn ({rows}, {d_proj}) on {dev}"
            )
        out_q_buf = out_q

    if swizzled:
        expected_numel = padded_rows * num_groups
        if out_sf is None:
            if zero_init_unreferenced:
                out_sf_buf = torch.zeros((padded_rows, num_groups), dtype=torch.uint8, device=dev)
            else:
                out_sf_buf = torch.empty((padded_rows, num_groups), dtype=torch.uint8, device=dev)
            out_sf_arg = out_sf_buf.view(-1)
        else:
            sf_dt = out_sf.dtype
            sf_nd = out_sf.ndim
            sf_ok = (
                (sf_nd == 2 and out_sf.shape[0] == padded_rows and out_sf.shape[1] == num_groups)
                or (sf_nd == 1 and out_sf.shape[0] == expected_numel)
            )
            if (
                out_sf.device != dev
                or (sf_dt is not torch.uint8 and sf_dt not in _MXFP8_SF_DTYPES)
                or not sf_ok
                or not out_sf.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=True): out_sf must be contiguous CUDA uint8/float8_e8m0fnu on {dev} "
                    f"of shape ({padded_rows}, {num_groups}) or ({expected_numel},)"
                )
            out_sf_buf = out_sf
            sf_u8 = out_sf_buf if sf_dt is torch.uint8 else out_sf_buf.view(torch.uint8)
            out_sf_arg = sf_u8 if sf_nd == 1 else sf_u8.view(-1)
    else:
        if out_sf is None:
            if zero_init_unreferenced:
                out_sf_buf = torch.zeros((rows, num_groups), dtype=torch.uint8, device=dev)
            else:
                out_sf_buf = torch.empty((rows, num_groups), dtype=torch.uint8, device=dev)
            out_sf_arg = out_sf_buf
        else:
            sf_dt = out_sf.dtype
            if (
                out_sf.device != dev
                or (sf_dt is not torch.uint8 and sf_dt not in _MXFP8_SF_DTYPES)
                or out_sf.ndim != 2
                or out_sf.shape[0] != rows
                or out_sf.shape[1] != num_groups
                or not out_sf.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_sf must be contiguous CUDA uint8/float8_e8m0fnu on {dev} "
                    f"of shape ({rows}, {num_groups})"
                )
            out_sf_buf = out_sf
            out_sf_arg = out_sf_buf if sf_dt is torch.uint8 else out_sf_buf.view(torch.uint8)

    if rows > 0:
        ptr_or = out_q_buf.data_ptr()
        if swizzled:
            ptr_or |= out_sf_buf.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError(f"{op_name}: out_q (and swizzled out_sf) must be 16-byte aligned")

    return out_q_buf, out_sf_buf, out_q_buf.view(torch.uint8), out_sf_arg


# ---------------------------------------------------------------------------
# 1. kda_causal_conv1d_prefill
# ---------------------------------------------------------------------------


def kda_causal_conv1d_prefill(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    conv_layout: str = "SD",
    checkpoint_offsets: Optional[torch.Tensor] = None,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
    out_q: Optional[torch.Tensor] = None,
    out_k: Optional[torch.Tensor] = None,
    out_v: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch packed QKV varlen depthwise causal Conv1D (`d_conv=4`, SiLU, dual-slot COW).

    Args:
        qkv: `[T, 3 * D_proj]` BF16 (may be row-strided slice of wider `in_proj` output;
            `D_proj` must be a positive multiple of 64).
        conv_weight: `[3 * D_proj, 4]` (or `[3 * D_proj, 1, 4]`) contiguous FP32 (16B aligned).
        conv_state: `[num_slots, >=3, 3 * D_proj]` (`"SD"`) or `[num_slots, 3 * D_proj, >=3]`
            (`"DS"`), BF16 or FP32; updated in-place at `out_state_indices > 0` and optional
            `checkpoint_state_indices > 0`.
        cu_seqlens: `[N + 1]` contiguous int32 cumulative sequence lengths.
        out_state_indices: `[N]` contiguous int32 destination slots (`<= 0` skips state write).
        in_state_indices: Optional `[N]` contiguous int32 source slots (defaults to
            `out_state_indices`; `<= 0` -> zero initial history).
        has_initial_state: Optional `[N]` contiguous bool/uint8 mask (`False` -> zero init).
        bias: Optional `[3 * D_proj]` contiguous FP32 channel bias (16B aligned).
        activation: `"silu"` (default) or `"none"` / `None`.
        conv_layout: `"SD"` (default) or `"DS"`.
        checkpoint_offsets: Optional `[N]` contiguous int32 1-based token count from seq start
            matching `kda_chunk_prefill` (`<= 0` or `> seqlen` skips checkpoint for that seq).
        checkpoint_state_indices: Optional `[N]` contiguous int32 checkpoint destination slots
            (`<= 0` skips writing; slot 0 padding sink).
        out_q, out_k, out_v: Optional preallocated contiguous `[T, D_proj]` BF16 outputs.

    Returns:
        `(q, k, v)` each contiguous `[T, D_proj]` BF16.
    """
    op = "kda_causal_conv1d_prefill"
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or qkv.stride(1) != 1:
        raise ValueError(
            f"{op}: qkv must be 2D bfloat16 with stride(1)==1, "
            f"got shape={tuple(qkv.shape)}, dtype={qkv.dtype}, stride={qkv.stride()}"
        )
    t_total, dim3 = qkv.shape
    if dim3 == 0 or (dim3 % 192) != 0:
        raise ValueError(f"{op}: qkv.size(1) must be 3*D_proj with D_proj % 64 == 0, got {dim3}")
    d_proj = dim3 // 3

    if activation == "silu":
        apply_silu = 1
    elif activation in (None, "none"):
        apply_silu = 0
    else:
        raise ValueError(f"{op}: activation must be 'silu', 'none', or None, got {activation!r}")

    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        raise ValueError(f"{op}: cu_seqlens must be contiguous 1D int32")
    num_seqs = cu_seqlens.size(0) - 1
    if num_seqs < 0:
        raise ValueError(f"{op}: cu_seqlens must have length >= 1, got {cu_seqlens.size(0)}")
    if num_seqs == 0 and t_total > 0:
        raise ValueError(f"{op}: T={t_total} must be 0 when num_seqs=0")

    dev = qkv.device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    w = _normalize_conv_weight(op, conv_weight, dim3)
    cs_view, _ = _normalize_conv_state(op, conv_state, dim3, conv_layout)
    in_idx = out_state_indices if in_state_indices is None else in_state_indices
    _check_index_1d(op, "out_state_indices", out_state_indices, num_seqs)
    if in_idx is not out_state_indices:
        _check_index_1d(op, "in_state_indices", in_idx, num_seqs)

    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != dim3 or bias.dtype is not torch.float32 or not bias.is_contiguous():
            raise ValueError(f"{op}: bias must be contiguous float32 [{dim3}]")
        _check_align16(op, "bias", bias)
        bias_arg, has_bias = bias, 1
    else:
        bias_arg, has_bias = get_dummy_tensor(dev, torch.float32, (1,)), 0

    has_init_arg, use_has_init = _check_has_init(op, has_initial_state, num_seqs, dev)

    if (checkpoint_offsets is None) != (checkpoint_state_indices is None):
        raise ValueError(
            f"{op}: checkpoint_offsets and checkpoint_state_indices must both be provided or both None"
        )
    if checkpoint_offsets is not None and checkpoint_state_indices is not None:
        _check_index_1d(op, "checkpoint_offsets", checkpoint_offsets, num_seqs)
        _check_index_1d(op, "checkpoint_state_indices", checkpoint_state_indices, num_seqs)
        ckpt_off_arg, ckpt_idx_arg, has_ckpts = checkpoint_offsets, checkpoint_state_indices, 1
    else:
        ckpt_off_arg = get_dummy_tensor(dev, torch.int32, (1,))
        ckpt_idx_arg = ckpt_off_arg
        has_ckpts = 0

    if out_q is None and out_k is None and out_v is None:
        # Single 3-plane allocation (each plane is 128B-aligned since d_proj % 64 == 0).
        packed = torch.empty((3, t_total, d_proj), dtype=torch.bfloat16, device=dev)
        oq, ok, ov = packed[0], packed[1], packed[2]
    else:
        outs: list[torch.Tensor] = []
        for name, o in (("out_q", out_q), ("out_k", out_k), ("out_v", out_v)):
            if o is None:
                o = torch.empty((t_total, d_proj), dtype=torch.bfloat16, device=dev)
            else:
                if o.ndim != 2 or o.shape[0] != t_total or o.shape[1] != d_proj or o.dtype is not torch.bfloat16 or not o.is_contiguous():
                    raise ValueError(f"{op}: {name} must be contiguous bfloat16 ({t_total}, {d_proj})")
                if o.device != dev:
                    raise ValueError(f"{op}: {name} must be on {dev}, got {o.device}")
                _check_align16(op, name, o)
            outs.append(o)
        oq, ok, ov = outs[0], outs[1], outs[2]

    fn = _get_fn(op, _CONV_STATE_DTYPE_KEYS[conv_state.dtype], dev.index)
    if t_total == 0 or num_seqs == 0:
        return oq, ok, ov

    fn(
        qkv,
        w,
        bias_arg,
        cs_view,
        cu_seqlens,
        in_idx,
        out_state_indices,
        has_init_arg,
        ckpt_off_arg,
        ckpt_idx_arg,
        oq,
        ok,
        ov,
        has_bias,
        apply_silu,
        use_has_init,
        has_ckpts,
    )
    return oq, ok, ov


# ---------------------------------------------------------------------------
# 2. kda_chunk_prefill
# ---------------------------------------------------------------------------


def kda_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: Optional[torch.Tensor],
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    checkpoint_offsets: Optional[torch.Tensor] = None,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Blackwell SM103 `tcgen05` Chunkwise WY KDA prefill (`BT=64, BC=16, K=V=128`).

    Fuses optional on-chip `f_b_proj` (`raw_g=None` with `f_a` + `f_b_weight`), Q/K L2Norm,
    beta sigmoid, KDA gate activation, intra-chunk `A_qk`/`A_kk` + 64x64 block inversion,
    persistent TMEM FP32 state recurrence, dual-slot zero-copy COW, and optional
    16-token-aligned prefix checkpoint export.
    """
    op = "kda_chunk_prefill"
    if q.ndim != 3 or q.dtype != torch.bfloat16 or not q.is_contiguous() or q.size(2) != _KDA_HEAD_DIM:
        raise ValueError(
            f"{op}: q must be contiguous bfloat16 [T, H, 128], "
            f"got shape={tuple(q.shape)}, dtype={q.dtype}, contiguous={q.is_contiguous()}"
        )
    t_total, num_heads, _ = q.shape
    if num_heads < 1:
        raise ValueError(f"{op}: num_heads must be >= 1, got {num_heads}")
    for name, t in (("k", k), ("v", v)):
        if t.shape != (t_total, num_heads, _KDA_HEAD_DIM) or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{op}: {name} must be contiguous bfloat16 ({t_total}, {num_heads}, 128)")

    dev = q.device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    has_raw_g = raw_g is not None
    has_fb = (f_a is not None) or (f_b_weight is not None)
    if has_raw_g == has_fb:
        raise ValueError(f"{op}: specify exactly one of `raw_g` OR `(f_a, f_b_weight)`")
    if raw_g is not None:
        if raw_g.shape != (t_total, num_heads, _KDA_HEAD_DIM) or raw_g.dtype is not torch.bfloat16 or not raw_g.is_contiguous():
            raise ValueError(f"{op}: raw_g must be contiguous bfloat16 ({t_total}, {num_heads}, 128)")
        raw_g_or_fa, fb_w_arg, fuse_fb = raw_g, get_dummy_tensor(dev, torch.bfloat16, (1, 1)), 0
    else:
        if f_a is None or f_b_weight is None:
            raise ValueError(f"{op}: both f_a and f_b_weight are required when raw_g is None")
        d_proj = num_heads * _KDA_HEAD_DIM
        if f_a.ndim != 2 or f_a.shape != (t_total, _KDA_HEAD_DIM) or f_a.dtype is not torch.bfloat16 or f_a.stride(1) != 1:
            raise ValueError(f"{op}: f_a must be bfloat16 ({t_total}, 128) with stride(1)==1")
        if (
            f_b_weight.shape != (d_proj, _KDA_HEAD_DIM)
            or f_b_weight.dtype is not torch.bfloat16
            or not f_b_weight.is_contiguous()
        ):
            raise ValueError(f"{op}: f_b_weight must be contiguous bfloat16 ({d_proj}, 128)")
        _check_align16(op, "f_b_weight", f_b_weight)
        raw_g_or_fa, fb_w_arg, fuse_fb = f_a, f_b_weight, 1

    if raw_beta.shape != (t_total, num_heads) or raw_beta.dtype is not torch.bfloat16:
        raise ValueError(f"{op}: raw_beta must be bfloat16 ({t_total}, {num_heads})")
    if a_log.ndim != 1 or a_log.shape[0] != num_heads or a_log.dtype is not torch.float32 or not a_log.is_contiguous():
        raise ValueError(f"{op}: a_log must be contiguous float32 ({num_heads},)")
    _check_dt_bias(op, dt_bias, num_heads)
    state_key = _check_ssm_state(op, ssm_state, num_heads, slot_elem_div=16)

    if cu_seqlens.ndim != 1 or cu_seqlens.dtype is not torch.int32 or not cu_seqlens.is_contiguous():
        raise ValueError(f"{op}: cu_seqlens must be contiguous 1D int32")
    num_seqs = cu_seqlens.shape[0] - 1
    if num_seqs < 1:
        raise ValueError(f"{op}: cu_seqlens must have length >= 2 (N >= 1), got {cu_seqlens.shape[0]}")

    in_idx = out_state_indices if in_state_indices is None else in_state_indices
    _check_index_1d(op, "out_state_indices", out_state_indices, num_seqs)
    if in_idx is not out_state_indices:
        _check_index_1d(op, "in_state_indices", in_idx, num_seqs)
    ptr_or = dt_bias.data_ptr()
    if t_total > 0:
        ptr_or |= q.data_ptr() | k.data_ptr() | v.data_ptr()
        if fuse_fb == 0:
            ptr_or |= raw_g_or_fa.data_ptr()
    if (ptr_or & 15) != 0:
        raise ValueError(f"{op}: q, k, v, raw_g, dt_bias must be 16-byte aligned")

    has_init_arg, use_has_init = _check_has_init(op, has_initial_state, num_seqs, dev)
    use_lb, lb_val = _check_lower_bound(op, lower_bound)
    sc = (_KDA_HEAD_DIM ** -0.5) if scale is None else _check_f32_scalar(op, "scale", scale)

    if (checkpoint_offsets is None) != (checkpoint_state_indices is None):
        raise ValueError(
            f"{op}: checkpoint_offsets and checkpoint_state_indices must both be provided or both None"
        )
    if checkpoint_offsets is not None and checkpoint_state_indices is not None:
        _check_index_1d(op, "checkpoint_offsets", checkpoint_offsets, num_seqs)
        _check_index_1d(op, "checkpoint_state_indices", checkpoint_state_indices, num_seqs)
        ckpt_off_arg, ckpt_idx_arg, has_ckpts = checkpoint_offsets, checkpoint_state_indices, 1
    else:
        ckpt_off_arg = get_dummy_tensor(dev, torch.int32, (1,))
        ckpt_idx_arg = ckpt_off_arg
        has_ckpts = 0

    if out is None:
        out_t = torch.empty((t_total, num_heads, _KDA_HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        if out.shape != (t_total, num_heads, _KDA_HEAD_DIM) or out.dtype is not torch.bfloat16 or not out.is_contiguous():
            raise ValueError(f"{op}: out must be contiguous bfloat16 ({t_total}, {num_heads}, 128)")
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        _check_align16(op, "out", out)
        out_t = out

    fn = _get_fn(op, state_key, dev.index)
    ws_bytes = kda_chunk_prefill_workspace_bytes(t_total, num_heads, num_seqs)
    ws = get_workspace("kda_chunk_prefill", ws_bytes, dev) if ws_bytes > 0 else get_dummy_tensor(dev, torch.uint8, (1,))

    fn(
        q,
        k,
        v,
        raw_g_or_fa,
        fb_w_arg,
        raw_beta,
        a_log,
        dt_bias,
        ssm_state,
        cu_seqlens,
        in_idx,
        out_state_indices,
        has_init_arg,
        ckpt_off_arg,
        ckpt_idx_arg,
        out_t,
        ws,
        sc,
        lb_val,
        use_lb,
        fuse_fb,
        use_has_init,
        has_ckpts,
    )
    return out_t


# ---------------------------------------------------------------------------
# 3. kda_fused_decode
# ---------------------------------------------------------------------------


def kda_fused_decode(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    o_gate: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
    out: Optional[torch.Tensor] = None,
    out_mxfp8: bool = False,
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """1-token fully fused KDA decode (`[f_b_proj] + conv1d + gate + L2Norm + step + o_norm [+ MXFP8]`)."""
    op = "kda_fused_decode"
    if type(out_mxfp8) is not bool:
        raise ValueError(f"{op}: out_mxfp8 must be a bool, got {type(out_mxfp8).__name__}")
    if not out_mxfp8:
        if out_q is not None or out_sf is not None:
            raise ValueError(f"{op}: out_q and out_sf require out_mxfp8=True")
    elif out is not None:
        raise ValueError(f"{op}: out must be None when out_mxfp8=True; use out_q/out_sf")
    if qkv.ndim != 2 or qkv.dtype is not torch.bfloat16 or qkv.stride(1) != 1:
        raise ValueError(f"{op}: qkv must be 2D bfloat16 with stride(1)==1")
    b_size, dim3 = qkv.shape
    if dim3 == 0 or (dim3 % (3 * _KDA_HEAD_DIM)) != 0:
        raise ValueError(f"{op}: qkv.size(1) must be 3*H*128, got {dim3}")
    num_heads = dim3 // (3 * _KDA_HEAD_DIM)
    dev = qkv.device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    raw_g_or_fa, fb_w_arg, fuse_fb = _check_gate_inputs(
        op, b_size, num_heads, dev, raw_g, f_a, f_b_weight
    )

    if (
        raw_beta.ndim != 2
        or raw_beta.shape[0] != b_size
        or raw_beta.shape[1] != num_heads
        or raw_beta.dtype is not torch.bfloat16
        or (num_heads > 1 and raw_beta.stride(1) != 1)
    ):
        raise ValueError(f"{op}: raw_beta must be bfloat16 ({b_size}, {num_heads}) with stride(1)==1")
    _check_proj_2d_or_3d(op, "o_gate", o_gate, b_size, num_heads)
    w = _normalize_conv_weight(op, conv_weight, dim3)
    if a_log.ndim != 1 or a_log.shape[0] != num_heads or a_log.dtype is not torch.float32 or not a_log.is_contiguous():
        raise ValueError(f"{op}: a_log must be contiguous float32 ({num_heads},)")
    _check_dt_bias(op, dt_bias, num_heads)
    _check_norm_weight(op, norm_weight)
    cs_view, _ = _normalize_conv_state(op, conv_state, dim3, conv_layout)
    state_key = _check_ssm_state(op, ssm_state, num_heads)

    in_idx = out_state_indices if in_state_indices is None else in_state_indices
    _check_index_1d(op, "out_state_indices", out_state_indices, b_size)
    if in_idx is not out_state_indices:
        _check_index_1d(op, "in_state_indices", in_idx, b_size)
    has_init_arg, use_has_init = _check_has_init(op, has_initial_state, b_size, dev)

    use_lb, lb_val = _check_lower_bound(op, lower_bound)
    sc = (_KDA_HEAD_DIM ** -0.5) if scale is None else _check_f32_scalar(op, "scale", scale)
    eps = _check_f32_scalar(op, "norm_eps", norm_eps, positive=True)

    if out_mxfp8:
        out_q_buf, out_sf_buf, out_q_arg, out_sf_arg = _prepare_kda_mxfp8_outputs(
            op, b_size, num_heads, swizzled, dev, out_q, out_sf
        )
        fn = _get_fn(op, _STATE_DTYPE_MXFP8_KEYS[ssm_state.dtype], dev.index)
        if b_size == 0:
            return out_q_buf, out_sf_buf
        fn(
            qkv,
            raw_g_or_fa,
            fb_w_arg,
            raw_beta,
            o_gate,
            w,
            a_log,
            dt_bias,
            norm_weight,
            cs_view,
            ssm_state,
            in_idx,
            out_state_indices,
            has_init_arg,
            out_q_arg,
            out_sf_arg,
            sc,
            lb_val,
            eps,
            use_lb,
            fuse_fb,
            use_has_init,
            1 if swizzled else 0,
        )
        return out_q_buf, out_sf_buf

    if out is None:
        out_t = torch.empty((b_size, num_heads, _KDA_HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        if (
            out.ndim != 3
            or out.shape[0] != b_size
            or out.shape[1] != num_heads
            or out.shape[2] != _KDA_HEAD_DIM
            or out.dtype is not torch.bfloat16
            or out.stride(2) != 1
        ):
            raise ValueError(f"{op}: out must be bfloat16 ({b_size}, {num_heads}, 128) with stride(2)==1")
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        out_t = out

    fn = _get_fn(op, state_key, dev.index)
    fn(
        qkv,
        raw_g_or_fa,
        fb_w_arg,
        raw_beta,
        o_gate,
        w,
        a_log,
        dt_bias,
        norm_weight,
        cs_view,
        ssm_state,
        in_idx,
        out_state_indices,
        has_init_arg,
        out_t,
        sc,
        lb_val,
        eps,
        use_lb,
        fuse_fb,
        use_has_init,
    )
    return out_t


# ---------------------------------------------------------------------------
# 4. kda_recoverssm_verify
# ---------------------------------------------------------------------------


def kda_recoverssm_verify(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    correction_cache: torch.Tensor,
    key_gate_cache: torch.Tensor,
    *,
    query_start_loc: Optional[torch.Tensor] = None,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    o_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    pending_accepted: Optional[torch.Tensor] = None,
    token_indx: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
    out: Optional[torch.Tensor] = None,
    out_mxfp8: bool = False,
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """RecoverSSM speculative verify (Standard & Deferred Fused modes, `1 <= Q <= 8`).

    Fuses `[optional f_b_proj] + conv1d + SiLU + conv_state roll + [optional deferred fold
    when pending_accepted is given] + Q-token speculative probe & triangular solve +
    correction/key_gate cache recording + [optional sigmoid-gated RMSNorm] + [optional direct
    OCP MXFP8 E4M3FN + UE8M0 SWIZZLE_32_4_4/linear output when out_mxfp8=True]`.

    Deferred JIT Commit (`pending_accepted`, optional 1D contiguous `int32` with length
    `> max(record_rows)` over active requests):
    - Indexed by `rec = record_rows[b]` (NOT batch index `b`). Padding or scratch requests
      (`state_indices[b] <= 0`, `qlen == 0`, or `record_rows[b] < 0`) never dereference
      `pending_accepted[rec]` and never mutate `ssm_state[0]` or `conv_state[0]`.
    - `pending_accepted[rec] <= 0` (fresh prefill / already committed): skips state fold &
      `ssm_state` writeback, reads `conv_state` history from `first_tap = 0`.
    - `1 <= np <= max_Q` (`np = min(pending_accepted[rec], max_Q)`): folds tokens `0..np-1`
      from `correction_cache[rec]` / `key_gate_cache[rec]` into `ssm_state[slot]` in-place,
      rolls `conv_state[slot]` from `first_tap = np - 1`, then runs the current verify step
      and overwrites `correction_cache[rec]` / `key_gate_cache[rec]` strictly read-before-write.

    When `token_indx` (`int32` or `int64`, 1D contiguous `[N_idx <= T_total]`) is provided:
    - Logical token `bos + t` reads `qkv`, `raw_g`/`f_a`, `raw_beta`, `o_gate` from row
      `row = token_indx[bos + t]` and scatters output to `out[row]` (zeroing `out[row]` when
      `state_indices[b] <= 0`).
    - Any trailing entries `token_indx[query_start_loc[B] : N_idx]` are zeroed in-place in
      `out` (matching KDA-over-DP padding semantics when `N_idx == T_total` with `out=empty`).
    - Rows in `[0, T_total)` not referenced by `token_indx` remain untouched when `out` is
      preallocated.

    Requires `conv_state` length `>= max_Q + 2` (where `max_Q = correction_cache.size(2)`).
    """
    op = "kda_recoverssm_verify"
    if type(out_mxfp8) is not bool:
        raise ValueError(f"{op}: out_mxfp8 must be a bool, got {type(out_mxfp8).__name__}")
    if not out_mxfp8:
        if out_q is not None or out_sf is not None:
            raise ValueError(f"{op}: out_q and out_sf require out_mxfp8=True")
    elif out is not None:
        raise ValueError(f"{op}: out must be None when out_mxfp8=True; use out_q/out_sf")
    if qkv.ndim != 2 or qkv.dtype is not torch.bfloat16 or qkv.stride(1) != 1:
        raise ValueError(f"{op}: qkv must be 2D bfloat16 with stride(1)==1")
    t_total, dim3 = qkv.shape
    if dim3 == 0 or (dim3 % (3 * _KDA_HEAD_DIM)) != 0:
        raise ValueError(f"{op}: qkv.size(1) must be 3*H*128, got {dim3}")
    num_heads = dim3 // (3 * _KDA_HEAD_DIM)

    if state_indices.ndim != 1 or state_indices.dtype is not torch.int32 or not state_indices.is_contiguous():
        raise ValueError(f"{op}: state_indices must be contiguous 1D int32")
    b_size = state_indices.shape[0]
    _check_index_1d(op, "record_rows", record_rows, b_size)

    dev = qkv.device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    if token_indx is not None:
        if (
            token_indx.ndim != 1
            or (token_indx.dtype is not torch.int32 and token_indx.dtype is not torch.int64)
            or not token_indx.is_contiguous()
        ):
            raise ValueError(f"{op}: token_indx must be contiguous 1D int32 or int64")
        n_logical = token_indx.shape[0]
        if n_logical > t_total:
            raise ValueError(f"{op}: token_indx length ({n_logical}) exceeds T_total ({t_total})")
        tok_idx_arg, has_token_indx = token_indx, 1
    else:
        tok_idx_arg, has_token_indx = get_dummy_tensor(dev, torch.int32, (1,)), 0
        n_logical = t_total

    if query_start_loc is None:
        if b_size == 0:
            if n_logical != 0:
                raise ValueError(f"{op}: logical tokens={n_logical} must be 0 when B=0")
            qsl = _get_uniform_qsl(dev, 0, 0)
        else:
            if (n_logical % b_size) != 0:
                raise ValueError(
                    f"{op}: logical tokens={n_logical} must be divisible by B={b_size} when query_start_loc is None"
                )
            qsl = _get_uniform_qsl(dev, b_size, n_logical // b_size)
    else:
        _check_index_1d(op, "query_start_loc", query_start_loc, b_size + 1)
        qsl = query_start_loc

    if (o_gate is None) != (norm_weight is None):
        raise ValueError(f"{op}: o_gate and norm_weight must both be provided or both None")

    raw_g_or_fa, fb_w_arg, fuse_fb = _check_gate_inputs(
        op, t_total, num_heads, dev, raw_g, f_a, f_b_weight, require_contiguous_heads=True
    )

    if o_gate is not None and norm_weight is not None:
        _check_proj_2d_or_3d(op, "o_gate", o_gate, t_total, num_heads, require_contiguous_heads=True)
        _check_norm_weight(op, norm_weight)
        og_arg, nw_arg, fuse_onorm = o_gate, norm_weight, 1
    else:
        og_arg = get_dummy_tensor(dev, torch.bfloat16, (1, 1))
        nw_arg = get_dummy_tensor(dev, torch.bfloat16, (1,))
        fuse_onorm = 0

    if pending_accepted is not None:
        if pending_accepted.ndim != 1 or pending_accepted.dtype is not torch.int32 or not pending_accepted.is_contiguous():
            raise ValueError(f"{op}: pending_accepted must be contiguous 1D int32")
        pend_arg, use_deferred = pending_accepted, 1
    else:
        pend_arg, use_deferred = get_dummy_tensor(dev, torch.int32, (1,)), 0

    if (
        raw_beta.ndim != 2
        or raw_beta.shape[0] != t_total
        or raw_beta.shape[1] != num_heads
        or raw_beta.dtype is not torch.bfloat16
        or raw_beta.stride(1) != 1
    ):
        raise ValueError(f"{op}: raw_beta must be bfloat16 ({t_total}, {num_heads}) with stride(1)==1")
    w = _normalize_conv_weight(op, conv_weight, dim3)
    if a_log.ndim != 1 or a_log.shape[0] != num_heads or a_log.dtype is not torch.float32 or not a_log.is_contiguous():
        raise ValueError(f"{op}: a_log must be contiguous float32 ({num_heads},)")
    _check_dt_bias(op, dt_bias, num_heads)

    if (
        correction_cache.ndim != 4
        or correction_cache.dtype is not torch.float32
        or correction_cache.stride(3) != 1
        or correction_cache.shape[1] != num_heads
        or correction_cache.shape[3] != _KDA_HEAD_DIM
    ):
        raise ValueError(
            f"{op}: correction_cache must be float32 [max_reqs, {num_heads}, max_Q, 128] with stride(3)==1"
        )
    max_q = correction_cache.shape[2]
    if max_q < 1 or max_q > 8:
        raise ValueError(f"{op}: correction_cache.size(2) (max_Q) must be in [1, 8], got {max_q}")
    if (
        key_gate_cache.ndim != 4
        or key_gate_cache.dtype is not torch.bfloat16
        or key_gate_cache.stride(3) != 1
        or key_gate_cache.shape[1] != num_heads
        or key_gate_cache.shape[2] != max_q
        or key_gate_cache.shape[3] != 2 * _KDA_HEAD_DIM
    ):
        raise ValueError(
            f"{op}: key_gate_cache must be bfloat16 [max_reqs, {num_heads}, {max_q}, 256] with stride(3)==1"
        )
    if query_start_loc is None and b_size > 0 and (n_logical // b_size) > max_q:
        raise ValueError(f"{op}: uniform Q={n_logical // b_size} exceeds cache max_Q={max_q}")

    cs_view, _ = _normalize_conv_state(op, conv_state, dim3, conv_layout, min_state_len=max_q + 2)
    state_key = _check_ssm_state(op, ssm_state, num_heads, allow_strided_head=True)

    use_lb, lb_val = _check_lower_bound(op, lower_bound)
    sc = (_KDA_HEAD_DIM ** -0.5) if scale is None else _check_f32_scalar(op, "scale", scale)
    eps = _check_f32_scalar(op, "norm_eps", norm_eps, positive=True)

    if out_mxfp8:
        zero_unreferenced = token_indx is not None and n_logical < t_total
        out_q_buf, out_sf_buf, out_q_arg, out_sf_arg = _prepare_kda_mxfp8_outputs(
            op,
            t_total,
            num_heads,
            swizzled,
            dev,
            out_q,
            out_sf,
            zero_init_unreferenced=zero_unreferenced,
        )
        fn = _get_fn(op, _STATE_DTYPE_MXFP8_KEYS[ssm_state.dtype], dev.index)
        if t_total == 0:
            return out_q_buf, out_sf_buf
        fn(
            qkv,
            raw_g_or_fa,
            fb_w_arg,
            raw_beta,
            og_arg,
            w,
            a_log,
            dt_bias,
            nw_arg,
            cs_view,
            ssm_state,
            state_indices,
            qsl,
            record_rows,
            pend_arg,
            correction_cache,
            key_gate_cache,
            tok_idx_arg,
            out_q_arg,
            out_sf_arg,
            sc,
            lb_val,
            eps,
            use_lb,
            fuse_fb,
            fuse_onorm,
            use_deferred,
            has_token_indx,
            1 if swizzled else 0,
        )
        return out_q_buf, out_sf_buf

    if out is None:
        if token_indx is not None and n_logical < t_total:
            out_t = torch.zeros((t_total, num_heads, _KDA_HEAD_DIM), dtype=torch.bfloat16, device=dev)
        else:
            out_t = torch.empty((t_total, num_heads, _KDA_HEAD_DIM), dtype=torch.bfloat16, device=dev)
    else:
        _check_proj_2d_or_3d(op, "out", out, t_total, num_heads, require_contiguous_heads=True)
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        out_t = out

    fn = _get_fn(op, state_key, dev.index)
    fn(
        qkv,
        raw_g_or_fa,
        fb_w_arg,
        raw_beta,
        og_arg,
        w,
        a_log,
        dt_bias,
        nw_arg,
        cs_view,
        ssm_state,
        state_indices,
        qsl,
        record_rows,
        pend_arg,
        correction_cache,
        key_gate_cache,
        tok_idx_arg,
        out_t,
        sc,
        lb_val,
        eps,
        use_lb,
        fuse_fb,
        fuse_onorm,
        use_deferred,
        has_token_indx,
    )
    return out_t


# ---------------------------------------------------------------------------
# 5. kda_recoverssm_commit + KdaRecoverSsmCommitTable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KdaRecoverSsmCommitTable:
    """Pre-packed per-layer GPU descriptor table for zero-H2D, CUDA-Graph-safe RecoverSSM commit."""

    conv_ptrs: torch.Tensor
    conv_slot_strides_elems: torch.Tensor
    ssm_ptrs: torch.Tensor
    ssm_slot_strides_elems: torch.Tensor
    u_ptrs: torch.Tensor
    kg_ptrs: torch.Tensor
    a_logs: torch.Tensor
    dt_biases: torch.Tensor
    state_dtype: torch.dtype
    conv_is_fp32: int
    conv_dim_stride: int
    conv_tap_stride: int
    max_q: int
    num_layers: int
    num_heads: int
    device: torch.device
    # Keep backing state/cache storages alive for the lifetime of raw `data_ptr()` tables.
    _tensors: tuple[torch.Tensor, ...] = field(repr=False)


def pack_kda_recoverssm_commit_table(
    conv_states: Sequence[torch.Tensor],
    ssm_states: Sequence[torch.Tensor],
    correction_caches: Sequence[torch.Tensor],
    key_gate_caches: Sequence[torch.Tensor],
    a_logs: Sequence[torch.Tensor],
    dt_biases: Sequence[torch.Tensor],
    *,
    conv_layout: str = "SD",
) -> KdaRecoverSsmCommitTable:
    """Pack per-layer KDA state/cache pointers & gate params onto GPU once for CUDA Graph capture."""
    op = "pack_kda_recoverssm_commit_table"
    num_layers = len(ssm_states)
    if num_layers < 1 or num_layers > _GRID_MAX:
        raise ValueError(f"{op}: num_layers must be in [1, {_GRID_MAX}], got {num_layers}")
    if not (
        len(conv_states)
        == len(correction_caches)
        == len(key_gate_caches)
        == len(a_logs)
        == len(dt_biases)
        == num_layers
    ):
        raise ValueError(f"{op}: all per-layer sequences must have identical length {num_layers}")

    dev = ssm_states[0].device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    if a_logs[0].ndim != 1 or a_logs[0].dtype != torch.float32:
        raise ValueError(f"{op}: a_logs[0] must be 1D float32 [H]")
    num_heads = a_logs[0].size(0)
    if num_heads < 1:
        raise ValueError(f"{op}: num_heads must be >= 1")
    dim3 = 3 * num_heads * _KDA_HEAD_DIM

    state_dtype = ssm_states[0].dtype
    if state_dtype not in _STATE_DTYPE_KEYS:
        raise ValueError(f"{op}: ssm_state dtype must be float32 or bfloat16, got {state_dtype}")
    conv_dtype = conv_states[0].dtype
    if conv_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{op}: conv_state dtype must be bfloat16 or float32, got {conv_dtype}")
    conv_is_fp32 = 1 if conv_dtype == torch.float32 else 0

    if correction_caches[0].ndim != 4:
        raise ValueError(
            f"{op}: correction_caches[0] must be 4D [max_reqs, {num_heads}, max_q, 128], "
            f"got shape={tuple(correction_caches[0].shape)}"
        )
    max_q = correction_caches[0].size(2)
    if max_q < 1:
        raise ValueError(f"{op}: correction_caches[0].size(2) (max_q) must be >= 1, got {max_q}")

    conv_dim_stride = 0
    conv_tap_stride = 0
    conv_ptrs: list[int] = []
    conv_slot_strides: list[int] = []
    ssm_ptrs: list[int] = []
    ssm_slot_strides: list[int] = []
    u_ptrs: list[int] = []
    kg_ptrs: list[int] = []
    a_list: list[torch.Tensor] = []
    dt_list: list[torch.Tensor] = []
    keepalive: list[torch.Tensor] = []

    for l_idx in range(num_layers):
        cs = conv_states[l_idx]
        ss = ssm_states[l_idx]
        uc = correction_caches[l_idx]
        kg = key_gate_caches[l_idx]
        al = a_logs[l_idx]
        db = dt_biases[l_idx]
        if cs.device != dev or ss.device != dev or uc.device != dev or kg.device != dev or al.device != dev or db.device != dev:
            raise ValueError(f"{op}: layer {l_idx} tensors must all be on {dev}")
        if ss.dtype != state_dtype:
            raise ValueError(f"{op}: ssm_states[{l_idx}] dtype {ss.dtype} != {state_dtype}")
        if cs.dtype != conv_dtype:
            raise ValueError(f"{op}: conv_states[{l_idx}] dtype {cs.dtype} != {conv_dtype}")
        _check_ssm_state(op, ss, num_heads)
        c_view, _ = _normalize_conv_state(op, cs, dim3, conv_layout, min_state_len=max_q + 2)
        if l_idx == 0:
            conv_dim_stride = c_view.stride(1)
            conv_tap_stride = c_view.stride(2)
        elif c_view.stride(1) != conv_dim_stride or c_view.stride(2) != conv_tap_stride:
            raise ValueError(
                f"{op}: conv_states[{l_idx}] strides ({c_view.stride(1)}, {c_view.stride(2)}) "
                f"differ from layer 0 ({conv_dim_stride}, {conv_tap_stride})"
            )
        if (
            uc.ndim != 4
            or uc.dtype != torch.float32
            or not uc.is_contiguous()
            or uc.shape[1:] != (num_heads, max_q, _KDA_HEAD_DIM)
        ):
            raise ValueError(
                f"{op}: correction_caches[{l_idx}] must be contiguous float32 "
                f"[max_reqs, {num_heads}, {max_q}, 128], got shape={tuple(uc.shape)}, dtype={uc.dtype}"
            )
        if (
            kg.ndim != 4
            or kg.dtype != torch.bfloat16
            or not kg.is_contiguous()
            or kg.shape[1:] != (num_heads, max_q, 2 * _KDA_HEAD_DIM)
        ):
            raise ValueError(
                f"{op}: key_gate_caches[{l_idx}] must be contiguous bfloat16 "
                f"[max_reqs, {num_heads}, {max_q}, 256], got shape={tuple(kg.shape)}, dtype={kg.dtype}"
            )
        if al.shape != (num_heads,) or al.dtype != torch.float32:
            raise ValueError(f"{op}: a_logs[{l_idx}] must be float32 ({num_heads},)")
        _check_dt_bias(op, db, num_heads)

        conv_ptrs.append(cs.data_ptr())
        conv_slot_strides.append(c_view.stride(0))
        ssm_ptrs.append(ss.data_ptr())
        ssm_slot_strides.append(ss.stride(0))
        u_ptrs.append(uc.data_ptr())
        kg_ptrs.append(kg.data_ptr())
        a_list.append(al.contiguous())
        dt_list.append(db.reshape(num_heads, _KDA_HEAD_DIM).contiguous())
        keepalive.extend((cs, ss, uc, kg))

    return KdaRecoverSsmCommitTable(
        conv_ptrs=torch.tensor(conv_ptrs, dtype=torch.int64, device=dev),
        conv_slot_strides_elems=torch.tensor(conv_slot_strides, dtype=torch.int64, device=dev),
        ssm_ptrs=torch.tensor(ssm_ptrs, dtype=torch.int64, device=dev),
        ssm_slot_strides_elems=torch.tensor(ssm_slot_strides, dtype=torch.int64, device=dev),
        u_ptrs=torch.tensor(u_ptrs, dtype=torch.int64, device=dev),
        kg_ptrs=torch.tensor(kg_ptrs, dtype=torch.int64, device=dev),
        a_logs=torch.stack(a_list, dim=0).contiguous(),
        dt_biases=torch.stack(dt_list, dim=0).contiguous(),
        state_dtype=state_dtype,
        conv_is_fp32=conv_is_fp32,
        conv_dim_stride=conv_dim_stride,
        conv_tap_stride=conv_tap_stride,
        max_q=max_q,
        num_layers=num_layers,
        num_heads=num_heads,
        device=dev,
        _tensors=tuple(keepalive),
    )


def kda_recoverssm_commit(
    src_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    commit_lens: torch.Tensor,
    *,
    table: Optional[KdaRecoverSsmCommitTable] = None,
    conv_states: Optional[Sequence[torch.Tensor]] = None,
    ssm_states: Optional[Sequence[torch.Tensor]] = None,
    correction_caches: Optional[Sequence[torch.Tensor]] = None,
    key_gate_caches: Optional[Sequence[torch.Tensor]] = None,
    a_logs: Optional[Sequence[torch.Tensor]] = None,
    dt_biases: Optional[Sequence[torch.Tensor]] = None,
    boundary_state_indices: Optional[torch.Tensor] = None,
    boundary_recovery_lens: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    conv_layout: str = "SD",
) -> None:
    """Multi-layer RecoverSSM closed-form `ssm_state` fold + 3-tap `conv_state` compaction.

    Pass a pre-packed `table=pack_kda_recoverssm_commit_table(...)` for zero-H2D CUDA Graph
    execution, or pass the 6 per-layer tensor lists directly in eager mode.

    Invariant for active requests (`src_slot > 0`, `record_row >= 0`, `commit_len > 0`):
    `0 <= boundary_recovery_len <= commit_len <= max_q`, and `conv_state` length `>= max_q + 2`.
    """
    op = "kda_recoverssm_commit"
    if table is not None:
        if any(x is not None for x in (conv_states, ssm_states, correction_caches, key_gate_caches, a_logs, dt_biases)):
            raise ValueError(f"{op}: pass either `table` OR per-layer lists, not both")
        tbl = table
    else:
        if (
            conv_states is None
            or ssm_states is None
            or correction_caches is None
            or key_gate_caches is None
            or a_logs is None
            or dt_biases is None
        ):
            raise ValueError(
                f"{op}: either `table` or all 6 per-layer lists "
                "(conv_states, ssm_states, correction_caches, key_gate_caches, a_logs, dt_biases) "
                "must be provided"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{op}: pass pre-packed `table=pack_kda_recoverssm_commit_table(...)` during CUDA Graph capture"
            )
        tbl = pack_kda_recoverssm_commit_table(
            conv_states,
            ssm_states,
            correction_caches,
            key_gate_caches,
            a_logs,
            dt_biases,
            conv_layout=conv_layout,
        )

    dev = tbl.device
    if commit_lens.ndim != 1 or commit_lens.dtype != torch.int32 or not commit_lens.is_contiguous():
        raise ValueError(f"{op}: commit_lens must be contiguous 1D int32")
    b_size = commit_lens.size(0)
    if b_size > _GRID_MAX:
        raise ValueError(f"{op}: batch size B={b_size} exceeds grid limit {_GRID_MAX}")
    _check_index_1d(op, "src_state_indices", src_state_indices, b_size)
    _check_index_1d(op, "final_state_indices", final_state_indices, b_size)
    _check_index_1d(op, "record_rows", record_rows, b_size)

    if (boundary_state_indices is None) != (boundary_recovery_lens is None):
        raise ValueError(
            f"{op}: boundary_state_indices and boundary_recovery_lens must both be provided or both None"
        )
    if boundary_state_indices is not None and boundary_recovery_lens is not None:
        _check_index_1d(op, "boundary_state_indices", boundary_state_indices, b_size)
        _check_index_1d(op, "boundary_recovery_lens", boundary_recovery_lens, b_size)
        bnd_idx_arg, bnd_len_arg, has_boundary = boundary_state_indices, boundary_recovery_lens, 1
    else:
        bnd_idx_arg = get_dummy_tensor(dev, torch.int32, (1,))
        bnd_len_arg = bnd_idx_arg
        has_boundary = 0

    use_lb, lb_val = _check_lower_bound(op, lower_bound)
    fn = _get_fn(op, _STATE_DTYPE_KEYS[tbl.state_dtype], dev.index)
    fn(
        tbl.conv_ptrs,
        tbl.conv_slot_strides_elems,
        tbl.ssm_ptrs,
        tbl.ssm_slot_strides_elems,
        tbl.u_ptrs,
        tbl.kg_ptrs,
        tbl.a_logs,
        tbl.dt_biases,
        src_state_indices,
        final_state_indices,
        record_rows,
        commit_lens,
        bnd_idx_arg,
        bnd_len_arg,
        tbl.conv_dim_stride,
        tbl.conv_tap_stride,
        tbl.max_q,
        tbl.conv_is_fp32,
        has_boundary,
        use_lb,
        lb_val,
    )


# ---------------------------------------------------------------------------
# 6. kda_state_copy + KdaStateCopyTable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KdaStateCopyTable:
    """Pre-packed per-buffer GPU descriptor table for zero-H2D, CUDA-Graph-safe `kda_state_copy`.

    All packed state tensors must be non-aliasing; active `dst_indices` passed to `kda_state_copy`
    must be pairwise distinct and disjoint from active `src_indices` (pairs execute in parallel).
    """

    base_ptrs: torch.Tensor
    slot_strides_bytes: torch.Tensor
    copy_bytes: torch.Tensor
    num_buffers: int
    device: torch.device
    # Keep backing state storages alive for the lifetime of raw `data_ptr()` tables.
    _tensors: tuple[torch.Tensor, ...] = field(repr=False)


def pack_kda_state_copy_table(state_tensors: Sequence[torch.Tensor]) -> KdaStateCopyTable:
    """Pack arbitrary KDA state buffers (`conv_state`, `ssm_state`) into a GPU table for 1-launch copy."""
    op = "pack_kda_state_copy_table"
    num_bufs = len(state_tensors)
    if num_bufs < 1 or num_bufs > _GRID_MAX:
        raise ValueError(f"{op}: len(state_tensors) must be in [1, {_GRID_MAX}], got {num_bufs}")
    dev = state_tensors[0].device
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")

    base_ptrs: list[int] = []
    slot_strides: list[int] = []
    copy_bytes: list[int] = []
    for i, t in enumerate(state_tensors):
        if t.device != dev:
            raise ValueError(f"{op}: state_tensors[{i}] must be on {dev}, got {t.device}")
        if t.ndim < 2 or t.size(0) < 1:
            raise ValueError(
                f"{op}: state_tensors[{i}] must have ndim >= 2 and size(0) >= 1, got shape={tuple(t.shape)}"
            )
        slot0 = t[0]
        if not slot0.is_contiguous():
            raise ValueError(
                f"{op}: state_tensors[{i}][0] must be contiguous (padded dim-0 stride is ok), "
                f"got shape={tuple(t.shape)}, stride={t.stride()}"
            )
        slot_elems = slot0.numel()
        if t.size(0) > 1 and t.stride(0) < slot_elems:
            raise ValueError(
                f"{op}: state_tensors[{i}] has overlapping slots (stride(0)={t.stride(0)} < {slot_elems})"
            )
        elem_sz = t.element_size()
        base_ptrs.append(t.data_ptr())
        slot_strides.append(t.stride(0) * elem_sz)
        copy_bytes.append(slot_elems * elem_sz)

    return KdaStateCopyTable(
        base_ptrs=torch.tensor(base_ptrs, dtype=torch.int64, device=dev),
        slot_strides_bytes=torch.tensor(slot_strides, dtype=torch.int64, device=dev),
        copy_bytes=torch.tensor(copy_bytes, dtype=torch.int64, device=dev),
        num_buffers=num_bufs,
        device=dev,
        _tensors=tuple(state_tensors),
    )


def kda_state_copy(
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    *,
    table: Optional[KdaStateCopyTable] = None,
    conv_states: Optional[Sequence[torch.Tensor]] = None,
    ssm_states: Optional[Sequence[torch.Tensor]] = None,
    state_tensors: Optional[Sequence[torch.Tensor]] = None,
) -> None:
    """1-launch multi-layer 256-bit vectorized KDA slot copy (`src -> dst`, skipping `<= 0` or `src == dst`).

    Accepts either:
    - `table=pack_kda_state_copy_table(...)` (zero-H2D, 100% CUDA Graph safe),
    - `state_tensors=[...]` (arbitrary mix of state buffers), or
    - `conv_states=[...]` and/or `ssm_states=[...]` (eager convenience).

    Contract: All pairs execute concurrently on GPU; active `dst_indices` (`> 0`, `!= src`)
    must be pairwise distinct and disjoint from active `src_indices`, and packed state buffers
    must not alias each other.
    """
    op = "kda_state_copy"
    has_raw_lists = any(x is not None for x in (conv_states, ssm_states, state_tensors))
    if table is not None:
        if has_raw_lists:
            raise ValueError(f"{op}: pass either `table` OR tensor lists, not both")
        tbl = table
    else:
        if state_tensors is not None and (conv_states is not None or ssm_states is not None):
            raise ValueError(f"{op}: pass either `state_tensors` OR `(conv_states, ssm_states)`, not both")
        bufs: list[torch.Tensor] = []
        if state_tensors is not None:
            bufs.extend(state_tensors)
        else:
            if conv_states is not None:
                bufs.extend(conv_states)
            if ssm_states is not None:
                bufs.extend(ssm_states)
        if not bufs:
            raise ValueError(f"{op}: must provide `table`, `state_tensors`, `conv_states`, or `ssm_states`")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{op}: pass pre-packed `table=pack_kda_state_copy_table(...)` during CUDA Graph capture"
            )
        tbl = pack_kda_state_copy_table(bufs)

    dev = tbl.device
    if src_indices.ndim != 1 or src_indices.dtype != torch.int32 or not src_indices.is_contiguous():
        raise ValueError(f"{op}: src_indices must be contiguous 1D int32")
    num_pairs = src_indices.shape[0]
    _check_index_1d(op, "dst_indices", dst_indices, num_pairs)

    fn = _get_fn(op, _STATE_COPY_KEY, dev.index)
    if num_pairs == 0:
        return
    fn(
        tbl.base_ptrs,
        tbl.slot_strides_bytes,
        tbl.copy_bytes,
        src_indices,
        dst_indices,
    )


__all__ = [
    "KdaRecoverSsmCommitTable",
    "KdaStateCopyTable",
    "kda_causal_conv1d_prefill",
    "kda_chunk_prefill",
    "kda_chunk_prefill_workspace_bytes",
    "kda_fused_decode",
    "kda_recoverssm_commit",
    "kda_recoverssm_verify",
    "kda_state_copy",
    "pack_kda_recoverssm_commit_table",
    "pack_kda_state_copy_table",
]
