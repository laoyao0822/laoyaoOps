"""Public sampling operator APIs (Argmax, Top-P, Top-K + Top-P).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation, zero silent fallback, and fixed stream-cached
workspaces (self-resetting counters, CUDA Graph safe).
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace

_INT32_MAX = (1 << 31) - 1

# Fixed workspace sizes matching kernels/sm100/basic/sampling.py (duplicated here so
# runtime API NEVER imports cutlass).
_ARGMAX_WS_PARTIALS_ELEMS = 1024  # int64 (8 KiB)
_ARGMAX_WS_COUNTERS_ELEMS = 512   # int32 (2 KiB, zero-init once, self-resetting)

_TOPP_SPLIT_THRESHOLD = 64
_TOPP_SPLIT_MAX_CTAS = 256
_TOPP_WS_F32_ELEMS = 4 * _TOPP_SPLIT_MAX_CTAS + 4 * _TOPP_SPLIT_THRESHOLD
_TOPP_WS_I32_ELEMS = _TOPP_SPLIT_MAX_CTAS + 3 * _TOPP_SPLIT_THRESHOLD + _TOPP_SPLIT_MAX_CTAS * 8
_TOPP_WS_COUNTERS_ELEMS = 512     # int32 (2 KiB, zero-init once, self-resetting)

_KEY_BF16 = canonicalize_key(dtype="bf16")
_KEY_FP32 = canonicalize_key(dtype="fp32")


def _validate_logits(op_name: str, logits: torch.Tensor) -> tuple[str, int, int]:
    if not logits.is_cuda:
        raise ValueError(f"{op_name} requires a CUDA logits tensor")
    if logits.ndim != 2:
        raise ValueError(f"{op_name} requires 2D logits [B, V], got shape {tuple(logits.shape)}")
    if not logits.is_contiguous():
        raise ValueError(f"{op_name} requires contiguous logits")

    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
        vec = 8
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
        vec = 4
    else:
        raise ValueError(
            f"{op_name} only supports torch.bfloat16 or torch.float32 logits, got {logits.dtype}"
        )

    b, v = logits.shape
    if v == 0 or (v % vec) != 0:
        raise ValueError(f"{op_name} requires V > 0 and divisible by {vec} for {logits.dtype}, got V={v}")
    if b * v > _INT32_MAX:
        raise ValueError(f"{op_name} requires B * V <= {_INT32_MAX}, got {b} * {v} = {b * v}")
    if b > 0 and (logits.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name} requires 16-byte aligned logits")
    return key, b, v


def _validate_1d_param(
    op_name: str,
    name: str,
    tensor: torch.Tensor,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{op_name}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{op_name}: {name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.shape != (batch_size,):
        raise ValueError(f"{op_name}: {name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{op_name}: {name} must be contiguous")


def argmax_sample(
    logits: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Deterministic NaN-safe greedy argmax over `[B, V]` BF16/FP32 logits -> `[B]` int32.

    NaNs are treated as `-inf` and ties break strictly by lowest token index.
    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    key, b, _ = _validate_logits("argmax_sample", logits)
    dev = logits.device
    if out is None:
        out_buf = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d_param("argmax_sample", "out", out, b, torch.int32, dev)
        out_buf = out

    aot_fn = require_aot_kernel("argmax_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_partials = get_typed_workspace(
        "sampling_argmax_partials", _ARGMAX_WS_PARTIALS_ELEMS, torch.int64, dev
    )
    ws_counters = get_typed_workspace(
        "sampling_argmax_counters", _ARGMAX_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=True
    )
    aot_fn(logits, out_buf, ws_partials, ws_counters)
    return out_buf


def top_p_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    uniform_rand: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused NaN-safe top-p (nucleus) sampling directly from `[B, V]` BF16/FP32 logits -> `[B]` int32.

    Never materializes a `[B, V]` probability tensor. Always executes the precompiled
    CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    key, b, _ = _validate_logits("top_p_sample", logits)
    dev = logits.device
    _validate_1d_param("top_p_sample", "temperatures", temperatures, b, torch.float32, dev)
    _validate_1d_param("top_p_sample", "top_p", top_p, b, torch.float32, dev)
    _validate_1d_param("top_p_sample", "uniform_rand", uniform_rand, b, torch.float32, dev)

    if out is None:
        out_buf = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d_param("top_p_sample", "out", out, b, torch.int32, dev)
        out_buf = out

    aot_fn = require_aot_kernel("top_p_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_f32 = get_typed_workspace("sampling_topp_f32", _TOPP_WS_F32_ELEMS, torch.float32, dev)
    ws_i32 = get_typed_workspace("sampling_topp_i32", _TOPP_WS_I32_ELEMS, torch.int32, dev)
    ws_counters = get_typed_workspace(
        "sampling_topp_counters", _TOPP_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=True
    )
    aot_fn(logits, temperatures, top_p, uniform_rand, out_buf, ws_f32, ws_i32, ws_counters)
    return out_buf


def top_k_top_p_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    uniform_rand: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused NaN-safe top-k + top-p sampling directly from `[B, V]` BF16/FP32 logits -> `[B]` int32.

    Per-row `top_k <= 0` or `top_k >= V` disables top-k filtering for that row.
    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    key, b, _ = _validate_logits("top_k_top_p_sample", logits)
    dev = logits.device
    _validate_1d_param("top_k_top_p_sample", "temperatures", temperatures, b, torch.float32, dev)
    _validate_1d_param("top_k_top_p_sample", "top_p", top_p, b, torch.float32, dev)
    _validate_1d_param("top_k_top_p_sample", "top_k", top_k, b, torch.int32, dev)
    _validate_1d_param("top_k_top_p_sample", "uniform_rand", uniform_rand, b, torch.float32, dev)

    if out is None:
        out_buf = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d_param("top_k_top_p_sample", "out", out, b, torch.int32, dev)
        out_buf = out

    aot_fn = require_aot_kernel("top_k_top_p_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_f32 = get_typed_workspace("sampling_topp_f32", _TOPP_WS_F32_ELEMS, torch.float32, dev)
    ws_i32 = get_typed_workspace("sampling_topp_i32", _TOPP_WS_I32_ELEMS, torch.int32, dev)
    ws_counters = get_typed_workspace(
        "sampling_topp_counters", _TOPP_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=True
    )
    aot_fn(logits, temperatures, top_p, top_k, uniform_rand, out_buf, ws_f32, ws_i32, ws_counters)
    return out_buf
