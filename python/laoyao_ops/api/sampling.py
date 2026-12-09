"""Public sampling operator APIs (Argmax, Top-P, Top-K + Top-P, Top-K/Top-P Mask, Gumbel Argmax, DSpark Markov & Rejection).

All APIs dispatch deterministically to precompiled CuTe DSL / CUDA AOT `.so` kernels
with strict Fail-Fast validation, zero silent fallback, and fixed stream-cached
workspaces (self-resetting counters, CUDA Graph safe).
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace, get_workspace
from laoyao_ops.api._dspark_markov import dspark_markov_sample_step
from laoyao_ops.api._topk_topp_mask import top_k_top_p_mask_logits
from laoyao_ops.kernels.sm100.basic.dspark_sampling import (
    GUMBEL_WS_PARTIALS_ELEMS,
    dspark_rejection_logits_workspace_bytes,
    dspark_rejection_probs_workspace_bytes,
)

__all__ = [
    "argmax_sample",
    "dspark_markov_sample_step",
    "dspark_rejection_sample",
    "gumbel_noised_argmax",
    "top_k_top_p_mask_logits",
    "top_k_top_p_sample",
    "top_p_sample",
]

_INT32_MAX = (1 << 31) - 1
_MAX_DRAFT_STEPS = 65535

# Fixed workspace sizes matching kernels/sm100/basic/sampling.py (duplicated here so
# runtime API NEVER imports cutlass).
_ARGMAX_WS_PARTIALS_ELEMS = 1024  # int64 (8 KiB)
_ARGMAX_WS_COUNTERS_ELEMS = 512   # int32 (2 KiB, unused by lock-free Split-V; kept for ABI)

_TOPP_SPLIT_THRESHOLD = 96
_TOPP_SPLIT_MAX_CTAS = 1024
_TOPP_MAX_TOPK_SMEM = 512
_TOPP_WS_F32_ELEMS = 8 * _TOPP_SPLIT_MAX_CTAS + 4 * _TOPP_SPLIT_THRESHOLD + _TOPP_SPLIT_THRESHOLD * _TOPP_MAX_TOPK_SMEM
_TOPP_WS_I32_ELEMS = 8 * _TOPP_SPLIT_MAX_CTAS + 4 * _TOPP_SPLIT_THRESHOLD + _TOPP_SPLIT_THRESHOLD * _TOPP_MAX_TOPK_SMEM
_TOPP_WS_COUNTERS_ELEMS = 512     # int32 (2 KiB, unused by lock-free Split-V; kept for ABI)

_KEY_BF16: StaticKey = canonicalize_key(dtype="bf16")
_KEY_FP32: StaticKey = canonicalize_key(dtype="fp32")
_KEY_REJ_GREEDY: StaticKey = canonicalize_key(mode="greedy")
_KEY_REJ_LOGITS: StaticKey = canonicalize_key(mode="logits")
_KEY_REJ_PROBS: StaticKey = canonicalize_key(mode="probs")

def _dummy(dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    return get_typed_workspace(f"sampling_dummy_{dtype}", numel, dtype, device).view(shape)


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


def _validate_logits(op_name: str, logits: torch.Tensor) -> tuple[StaticKey, int, int]:
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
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
    if v == 0 or (v % vec) != 0 or v > _INT32_MAX:
        raise ValueError(
            f"{op_name} requires 0 < V <= {_INT32_MAX} and divisible by {vec} for {logits.dtype}, got V={v}"
        )
    if b > _INT32_MAX:
        raise ValueError(f"{op_name} supports at most {_INT32_MAX} rows, got B={b}")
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
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{op_name}: {name} must be a CUDA torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{op_name}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{op_name}: {name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.shape != (batch_size,):
        raise ValueError(f"{op_name}: {name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{op_name}: {name} must be contiguous")
    if batch_size > 0 and (tensor.data_ptr() & 3) != 0:
        raise ValueError(f"{op_name}: {name} must be 4-byte aligned")


def _validate_out_non_overlap(op_name: str, out: torch.Tensor, *inputs: torch.Tensor) -> None:
    for inp in inputs:
        if _buffers_overlap(out, inp):
            raise ValueError(f"{op_name}: out must not alias or overlap input tensors")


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
        _validate_out_non_overlap("argmax_sample", out, logits)
        out_buf = out

    aot_fn = require_aot_kernel("argmax_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_partials = get_typed_workspace(
        "sampling_argmax_partials", _ARGMAX_WS_PARTIALS_ELEMS, torch.int64, dev
    )
    ws_counters = get_typed_workspace(
        "sampling_argmax_counters", _ARGMAX_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=False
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
        _validate_out_non_overlap("top_p_sample", out, logits, temperatures, top_p, uniform_rand)
        out_buf = out

    aot_fn = require_aot_kernel("top_p_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_f32 = get_typed_workspace("sampling_topp_f32", _TOPP_WS_F32_ELEMS, torch.float32, dev)
    ws_i32 = get_typed_workspace("sampling_topp_i32", _TOPP_WS_I32_ELEMS, torch.int32, dev)
    ws_counters = get_typed_workspace(
        "sampling_topp_counters", _TOPP_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=False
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
        _validate_out_non_overlap(
            "top_k_top_p_sample", out, logits, temperatures, top_p, top_k, uniform_rand
        )
        out_buf = out

    aot_fn = require_aot_kernel("top_k_top_p_sample", key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_f32 = get_typed_workspace("sampling_topp_f32", _TOPP_WS_F32_ELEMS, torch.float32, dev)
    ws_i32 = get_typed_workspace("sampling_topp_i32", _TOPP_WS_I32_ELEMS, torch.int32, dev)
    ws_counters = get_typed_workspace(
        "sampling_topp_counters", _TOPP_WS_COUNTERS_ELEMS, torch.int32, dev, zero_init=False
    )
    aot_fn(logits, temperatures, top_p, top_k, uniform_rand, out_buf, ws_f32, ws_i32, ws_counters)
    return out_buf


def _validate_1d_dtypes(
    op_name: str,
    name: str,
    tensor: torch.Tensor,
    batch_size: int,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    *,
    require_contiguous: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{op_name}: {name} must be a CUDA torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{op_name}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{op_name}: {name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.shape != (batch_size,):
        raise ValueError(f"{op_name}: {name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if require_contiguous and not tensor.is_contiguous():
        raise ValueError(f"{op_name}: {name} must be contiguous")


def gumbel_noised_argmax(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    apply_temperature: bool = True,
    is_drafting: bool = False,
) -> torch.Tensor:
    """Deterministic Murmur3 32-bit Gumbel-noised argmax over `[B, V]` BF16/FP32 logits -> `[B]` int32.

    Matches `vllm/v1/worker/gpu/sample/gumbel.py` exactly:
    - Same Murmur3 32-bit hash constants, uniform conversion, and degree-8 stable `-log(-log1p(-u))`.
    - `temperatures[b] <= 0` (or NaN) executes exact greedy argmax without Gumbel noise.
    - NaN logits are mapped to `-inf`; ties break strictly by lowest token index.
    - Supports arbitrary `B >= 0` and `V >= 1` (row-strided 2D logits with `stride(1)==1` allowed).
    - 100% CUDA Graph safe, fail-fast, zero silent fallback, zero `cutlass` runtime import.
    """
    op = "gumbel_noised_argmax"
    if not isinstance(apply_temperature, bool) or not isinstance(is_drafting, bool):
        raise ValueError(f"{op}: apply_temperature and is_drafting must be bool")
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{op}: logits must be a CUDA tensor")
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(
            f"{op}: logits must be 2D [B, V] with stride(1)==1, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )
    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
    else:
        raise ValueError(f"{op}: logits must be bfloat16 or float32, got {logits.dtype}")

    b, v = logits.shape
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if b > _INT32_MAX:
        raise ValueError(f"{op}: supports at most {_INT32_MAX} rows, got B={b}")

    dev = logits.device
    _validate_1d_param(op, "temperatures", temperatures, b, torch.float32, dev)
    _validate_1d_dtypes(op, "seeds", seeds, b, (torch.int64,), dev)
    _validate_1d_dtypes(op, "pos", pos, b, (torch.int64, torch.int32), dev)

    if out is None:
        out_buf = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d_param(op, "out", out, b, torch.int32, dev)
        _validate_out_non_overlap(op, out, logits, temperatures, seeds, pos)
        out_buf = out

    aot_fn = require_aot_kernel(op, key, device_index=dev.index)
    if b == 0:
        return out_buf

    ws_partials = get_typed_workspace(
        "sampling_gumbel_partials", GUMBEL_WS_PARTIALS_ELEMS, torch.int64, dev
    )
    aot_fn(
        logits,
        temperatures,
        seeds,
        pos,
        out_buf,
        ws_partials,
        int(apply_temperature),
        int(is_drafting),
    )
    return out_buf


def dspark_rejection_sample(
    draft_token_ids: torch.Tensor,
    *,
    num_draft_tokens: Optional[torch.Tensor] = None,
    target_token_ids: Optional[torch.Tensor] = None,
    bonus_token_ids: Optional[torch.Tensor] = None,
    target_logits: Optional[torch.Tensor] = None,
    draft_logits: Optional[torch.Tensor] = None,
    target_probs: Optional[torch.Tensor] = None,
    draft_probs: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    uniform_rand: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
    out_token_ids: Optional[torch.Tensor] = None,
    out_accepted_counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe DSpark speculative rejection sampling (greedy, logits, or probs).

    Exactly one of `target_token_ids`, `target_logits`, or `target_probs` must be provided:

    1. **Greedy token-ID mode** (`target_token_ids [B, K_max]` + `bonus_token_ids [B]`, or
       `target_token_ids [B, K_max + 1]`): accepts longest prefix where
       `draft_token_ids[b, k] == target_token_ids[b, k]` (`draft >= 0`), emits recovered
       `target_token_ids[b, k]` at first mismatch or bonus token if all accepted.
    2. **Logits mode** (`target_logits [B, K_max + 1, V]` or `[B, K_max, V]` with
       `bonus_token_ids`, optional `draft_logits [B, K_max, V]`): zero `[B, K, V]` probability
       materialization; supports mixed greedy (`temperatures[b] == 0` or `temperatures is None`)
       and stochastic Leviathan probability-ratio acceptance + Murmur3 Gumbel residual/bonus
       resampling (`draft_logits=None` uses one-hot draft).
    3. **Probability mode** (`target_probs [B, K_max + 1, V]` or `[B, K_max, V]` with
       `bonus_token_ids`, optional `draft_probs [B, K_max, V]`): probability-ratio acceptance
       `p(d) > u * q(d)` (Murmur3 or explicit `uniform_rand`) + Murmur3 Gumbel residual/bonus
       resampling directly from `max(p - q, 0)`.

    Returns:
        `(out_token_ids [B, K_max + 1] int32, out_accepted_counts [B] int32)`:
        `out_token_ids[b, :accepted]` are accepted draft tokens, `out_token_ids[b, accepted]` is
        the recovered/resampled/bonus token, and `out_token_ids[b, accepted + 1:]` are `-1`.
    """
    op = "dspark_rejection_sample"
    if not isinstance(apply_temperature, bool):
        raise ValueError(f"{op}: apply_temperature must be bool")
    if not isinstance(draft_token_ids, torch.Tensor) or not draft_token_ids.is_cuda:
        raise ValueError(f"{op}: draft_token_ids must be a CUDA tensor")
    if draft_token_ids.ndim != 2 or draft_token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"{op}: draft_token_ids must be 2D int32/int64 [B, K_max], "
            f"got shape={tuple(draft_token_ids.shape)}, dtype={draft_token_ids.dtype}"
        )
    b, k_max = draft_token_ids.shape
    if b > _INT32_MAX or k_max > _MAX_DRAFT_STEPS:
        raise ValueError(f"{op}: unsupported shape (B={b}, K_max={k_max})")

    modes_given = (
        int(target_token_ids is not None)
        + int(target_logits is not None)
        + int(target_probs is not None)
    )
    if modes_given != 1:
        raise ValueError(
            f"{op}: specify exactly one of target_token_ids, target_logits, or target_probs"
        )

    dev = draft_token_ids.device

    if num_draft_tokens is not None:
        _validate_1d_param(op, "num_draft_tokens", num_draft_tokens, b, torch.int32, dev)
        num_draft_arg, has_num_draft = num_draft_tokens, 1
    else:
        num_draft_arg, has_num_draft = _dummy(torch.int32, (1,), dev), 0

    if bonus_token_ids is not None:
        _validate_1d_dtypes(
            op, "bonus_token_ids", bonus_token_ids, b, (torch.int32, torch.int64), dev,
            require_contiguous=False,
        )
        bonus_arg, has_bonus = bonus_token_ids, 1
    else:
        bonus_arg, has_bonus = _dummy(torch.int32, (1,), dev), 0

    user_outs: list[torch.Tensor] = []
    if out_token_ids is None:
        out_tok = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    else:
        if (
            not isinstance(out_token_ids, torch.Tensor)
            or not out_token_ids.is_cuda
            or out_token_ids.device != dev
            or out_token_ids.dtype != torch.int32
            or out_token_ids.shape != (b, k_max + 1)
            or out_token_ids.stride(1) != 1
        ):
            raise ValueError(
                f"{op}: out_token_ids must be CUDA int32 ({b}, {k_max + 1}) with stride(1)==1"
            )
        out_tok = out_token_ids
        user_outs.append(out_tok)

    if out_accepted_counts is None:
        out_acc = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d_param(op, "out_accepted_counts", out_accepted_counts, b, torch.int32, dev)
        out_acc = out_accepted_counts
        user_outs.append(out_acc)

    if len(user_outs) == 2 and _buffers_overlap(out_tok, out_acc):
        raise ValueError(f"{op}: out_token_ids and out_accepted_counts must not overlap")

    # Mode 1: Greedy token-ID verification
    if target_token_ids is not None:
        if (
            draft_logits is not None
            or draft_probs is not None
            or temperatures is not None
            or top_k is not None
            or top_p is not None
            or seeds is not None
            or pos is not None
            or uniform_rand is not None
        ):
            raise ValueError(
                f"{op}: greedy target_token_ids mode does not accept logits/probs/stochastic/top_k/top_p args"
            )
        if (
            not isinstance(target_token_ids, torch.Tensor)
            or not target_token_ids.is_cuda
            or target_token_ids.device != dev
            or target_token_ids.ndim != 2
            or target_token_ids.dtype not in (torch.int32, torch.int64)
            or target_token_ids.shape[0] != b
        ):
            raise ValueError(
                f"{op}: target_token_ids must be 2D CUDA int32/int64 on {dev} with B={b}"
            )
        valid_cols = (k_max, k_max + 1) if has_bonus else (k_max + 1,)
        if target_token_ids.shape[1] not in valid_cols:
            raise ValueError(
                f"{op}: target_token_ids.shape[1] ({target_token_ids.shape[1]}) must be in {valid_cols}"
            )
        inps = [draft_token_ids, target_token_ids]
        if bonus_token_ids is not None:
            inps.append(bonus_token_ids)
        if num_draft_tokens is not None:
            inps.append(num_draft_tokens)
        for uo in user_outs:
            _validate_out_non_overlap(op, uo, *inps)

        aot_fn = require_aot_kernel(op, _KEY_REJ_GREEDY, device_index=dev.index)
        if b == 0:
            return out_tok, out_acc
        aot_fn(
            draft_token_ids,
            target_token_ids,
            bonus_arg,
            num_draft_arg,
            out_tok,
            out_acc,
            has_bonus,
            has_num_draft,
        )
        return out_tok, out_acc

    # Mode 2: Logits verification (greedy & stochastic)
    if target_logits is not None:
        if draft_probs is not None:
            raise ValueError(f"{op}: draft_probs cannot be used with target_logits")
        if (
            not isinstance(target_logits, torch.Tensor)
            or not target_logits.is_cuda
            or target_logits.device != dev
            or target_logits.ndim != 3
            or target_logits.dtype not in (torch.bfloat16, torch.float32)
            or target_logits.stride(2) != 1
            or target_logits.shape[0] != b
        ):
            raise ValueError(
                f"{op}: target_logits must be 3D CUDA bf16/fp32 [B, S, V] with stride(2)==1"
            )
        valid_steps = (k_max, k_max + 1) if has_bonus else (k_max + 1,)
        if target_logits.shape[1] not in valid_steps:
            raise ValueError(
                f"{op}: target_logits.shape[1] ({target_logits.shape[1]}) must be in {valid_steps}"
            )
        v = target_logits.shape[2]
        if v <= 0 or v > _INT32_MAX:
            raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")

        inps: list[torch.Tensor] = [draft_token_ids, target_logits]
        if draft_logits is not None:
            if (
                not isinstance(draft_logits, torch.Tensor)
                or not draft_logits.is_cuda
                or draft_logits.device != dev
                or draft_logits.ndim != 3
                or draft_logits.dtype not in (torch.bfloat16, torch.float32)
                or draft_logits.stride(2) != 1
                or draft_logits.shape != (b, k_max, v)
            ):
                raise ValueError(
                    f"{op}: draft_logits must be 3D CUDA bf16/fp32 ({b}, {k_max}, {v}) with stride(2)==1"
                )
            draft_logits_arg, has_draft_logits = draft_logits, 1
            inps.append(draft_logits)
        else:
            draft_logits_arg, has_draft_logits = _dummy(torch.float32, (1, 1, 1), dev), 0

        if temperatures is None:
            if (
                draft_logits is not None
                or uniform_rand is not None
                or seeds is not None
                or pos is not None
            ):
                raise ValueError(
                    f"{op}: temperatures must be provided for stochastic logits verification"
                )
            temp_arg = _dummy(torch.float32, (1,), dev)
            seeds_arg = _dummy(torch.int64, (1,), dev)
            pos_arg = _dummy(torch.int64, (1,), dev)
            has_temperatures = 0
        else:
            _validate_1d_param(op, "temperatures", temperatures, b, torch.float32, dev)
            if seeds is None or pos is None:
                raise ValueError(f"{op}: seeds and pos are required when temperatures is provided")
            _validate_1d_dtypes(op, "seeds", seeds, b, (torch.int64,), dev)
            _validate_1d_dtypes(op, "pos", pos, b, (torch.int64, torch.int32), dev)
            temp_arg, seeds_arg, pos_arg, has_temperatures = temperatures, seeds, pos, 1
            inps.extend((temperatures, seeds, pos))

        if uniform_rand is not None:
            if (
                not isinstance(uniform_rand, torch.Tensor)
                or not uniform_rand.is_cuda
                or uniform_rand.device != dev
                or uniform_rand.dtype != torch.float32
                or uniform_rand.shape != (b, k_max)
            ):
                raise ValueError(f"{op}: uniform_rand must be CUDA float32 ({b}, {k_max})")
            u_arg, has_u = uniform_rand, 1
            inps.append(uniform_rand)
        else:
            u_arg, has_u = _dummy(torch.float32, (1, 1), dev), 0

        if top_k is not None:
            _validate_1d_param(op, "top_k", top_k, b, torch.int32, dev)
            inps.append(top_k)
        if top_p is not None:
            _validate_1d_param(op, "top_p", top_p, b, torch.float32, dev)
            inps.append(top_p)

        if bonus_token_ids is not None:
            inps.append(bonus_token_ids)
        if num_draft_tokens is not None:
            inps.append(num_draft_tokens)
        for uo in user_outs:
            _validate_out_non_overlap(op, uo, *inps)

        aot_fn = require_aot_kernel(op, _KEY_REJ_LOGITS, device_index=dev.index)
        effective_target_logits = target_logits
        if top_k is not None or top_p is not None:
            masked_target_logits = get_typed_workspace(
                "dspark_rej_masked_logits",
                target_logits.numel(),
                target_logits.dtype,
                dev,
            ).view(target_logits.shape)
            top_k_top_p_mask_logits(
                target_logits,
                top_k=top_k,
                top_p=top_p,
                temperatures=temperatures if (temperatures is not None and apply_temperature) else None,
                out=masked_target_logits,
            )
            effective_target_logits = masked_target_logits

        if b == 0:
            return out_tok, out_acc

        ws_bytes = dspark_rejection_logits_workspace_bytes(b, k_max, v, has_draft_logits != 0)
        ws = (
            get_workspace("dspark_rejection_logits", ws_bytes, dev)
            if ws_bytes > 0
            else _dummy(torch.uint8, (1,), dev)
        )
        aot_fn(
            draft_token_ids,
            effective_target_logits,
            draft_logits_arg,
            bonus_arg,
            num_draft_arg,
            temp_arg,
            seeds_arg,
            pos_arg,
            u_arg,
            out_tok,
            out_acc,
            ws,
            has_draft_logits,
            has_bonus,
            has_num_draft,
            has_temperatures,
            has_u,
            int(apply_temperature),
        )
        return out_tok, out_acc

    # Mode 3: Probability verification
    assert target_probs is not None
    if draft_logits is not None or temperatures is not None or top_k is not None or top_p is not None:
        raise ValueError(
            f"{op}: target_probs mode does not accept draft_logits, temperatures, top_k, or top_p"
        )
    if (
        not isinstance(target_probs, torch.Tensor)
        or not target_probs.is_cuda
        or target_probs.device != dev
        or target_probs.ndim != 3
        or target_probs.dtype not in (torch.bfloat16, torch.float32)
        or target_probs.stride(2) != 1
        or target_probs.shape[0] != b
    ):
        raise ValueError(
            f"{op}: target_probs must be 3D CUDA bf16/fp32 [B, S, V] with stride(2)==1"
        )
    valid_steps = (k_max, k_max + 1) if has_bonus else (k_max + 1,)
    if target_probs.shape[1] not in valid_steps:
        raise ValueError(
            f"{op}: target_probs.shape[1] ({target_probs.shape[1]}) must be in {valid_steps}"
        )
    v = target_probs.shape[2]
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")

    if seeds is None or pos is None:
        raise ValueError(f"{op}: seeds and pos are required for target_probs verification")
    _validate_1d_dtypes(op, "seeds", seeds, b, (torch.int64,), dev)
    _validate_1d_dtypes(op, "pos", pos, b, (torch.int64, torch.int32), dev)

    inps = [draft_token_ids, target_probs, seeds, pos]
    if draft_probs is not None:
        if (
            not isinstance(draft_probs, torch.Tensor)
            or not draft_probs.is_cuda
            or draft_probs.device != dev
            or draft_probs.ndim != 3
            or draft_probs.dtype not in (torch.bfloat16, torch.float32)
            or draft_probs.stride(2) != 1
            or draft_probs.shape != (b, k_max, v)
        ):
            raise ValueError(
                f"{op}: draft_probs must be 3D CUDA bf16/fp32 ({b}, {k_max}, {v}) with stride(2)==1"
            )
        draft_probs_arg, has_draft_probs = draft_probs, 1
        inps.append(draft_probs)
    else:
        draft_probs_arg, has_draft_probs = _dummy(torch.float32, (1, 1, 1), dev), 0

    if uniform_rand is not None:
        if (
            not isinstance(uniform_rand, torch.Tensor)
            or not uniform_rand.is_cuda
            or uniform_rand.device != dev
            or uniform_rand.dtype != torch.float32
            or uniform_rand.shape != (b, k_max)
        ):
            raise ValueError(f"{op}: uniform_rand must be CUDA float32 ({b}, {k_max})")
        u_arg, has_u = uniform_rand, 1
        inps.append(uniform_rand)
    else:
        u_arg, has_u = _dummy(torch.float32, (1, 1), dev), 0

    if bonus_token_ids is not None:
        inps.append(bonus_token_ids)
    if num_draft_tokens is not None:
        inps.append(num_draft_tokens)
    for uo in user_outs:
        _validate_out_non_overlap(op, uo, *inps)

    aot_fn = require_aot_kernel(op, _KEY_REJ_PROBS, device_index=dev.index)
    if b == 0:
        return out_tok, out_acc

    ws_bytes = dspark_rejection_probs_workspace_bytes(b, v)
    ws = (
        get_workspace("dspark_rejection_probs", ws_bytes, dev)
        if ws_bytes > 0
        else _dummy(torch.uint8, (1,), dev)
    )
    aot_fn(
        draft_token_ids,
        target_probs,
        draft_probs_arg,
        bonus_arg,
        num_draft_arg,
        seeds,
        pos,
        u_arg,
        out_tok,
        out_acc,
        ws,
        has_draft_probs,
        has_bonus,
        has_num_draft,
        has_u,
    )
    return out_tok, out_acc
