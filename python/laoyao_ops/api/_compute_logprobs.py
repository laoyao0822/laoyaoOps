"""Public API wrapper for `compute_logprobs` (Blackwell CUDA AOT)."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.basic.compute_logprobs import compute_logprobs_workspace_bytes

_INT32_MAX = (1 << 31) - 1
_MAX_TOP_K = 32
_KEY_BF16: StaticKey = canonicalize_key(dtype="bf16")
_KEY_FP32: StaticKey = canonicalize_key(dtype="fp32")
_FN_CACHE: dict[tuple[StaticKey, int], Any] = register_kernel_cache({})


def _validate_contig_tensor(
    op: str,
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{op}: {name} must be a CUDA torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{op}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{op}: {name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{op}: {name} must have shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{op}: {name} must be contiguous")


def compute_logprobs(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    *,
    top_k: int = 0,
    out_sampled_logprobs: Optional[torch.Tensor] = None,
    out_top_ids: Optional[torch.Tensor] = None,
    out_top_logprobs: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Zero-materialization single-pass online log_softmax + optional exact Top-K (`0..=32`).

    Streams 2D `[B, V]` or 3D `[B, Q, V]` BF16/FP32 `logits` from HBM once without
    allocating any `[B, V]` FP32 intermediate buffer:
    - NaNs in `logits` are treated as `-inf` (never poison LSE or Top-K).
    - Out-of-bounds `sampled_token_ids` (`< 0` or `>= V`) or `-inf`/NaN sampled logits
      produce `-inf`.
    - Degenerate all-`-inf`/NaN rows produce `-inf`; rows containing `inf_cnt >= 1`
      entries equal to `+inf` produce `-log(inf_cnt)` at `+inf` positions and `-inf` elsewhere.
    - When `top_k > 0`, returns `(sampled_logprobs, top_ids, top_logprobs)` sorted in
      strict descending `(val, -token_id)` order (ties break by lowest token index).
    - Fail-fast on contract violations, zero silent fallback, 100% CUDA Graph safe.
    """
    op = "compute_logprobs"

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0 or top_k > _MAX_TOP_K:
        raise ValueError(f"{op}: top_k must be an int in [0, {_MAX_TOP_K}], got {top_k!r}")

    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{op}: logits must be a CUDA tensor")
    if logits.ndim not in (2, 3) or logits.stride(-1) != 1:
        raise ValueError(
            f"{op}: logits must be 2D [B, V] or 3D [B, Q, V] with stride(-1)==1, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )
    if any(st <= 0 for sz, st in zip(logits.shape[:-1], logits.stride()[:-1]) if sz > 1):
        raise ValueError(
            f"{op}: logits must have positive strides on all non-singleton outer dimensions, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )

    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
    else:
        raise ValueError(f"{op}: logits must be bfloat16 or float32, got {logits.dtype}")

    row_shape = tuple(logits.shape[:-1])
    b = logits.shape[0]
    q = 1 if logits.ndim == 2 else logits.shape[1]
    v = logits.shape[-1]
    n = b * q
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if n > _INT32_MAX:
        raise ValueError(f"{op}: supports at most {_INT32_MAX} total rows, got B*Q={n}")
    if top_k > v:
        raise ValueError(f"{op}: top_k ({top_k}) cannot exceed vocab size V ({v})")

    dev = logits.device
    _validate_contig_tensor(
        op, "sampled_token_ids", sampled_token_ids, row_shape, (torch.int32, torch.int64), dev
    )

    if out_sampled_logprobs is None:
        sampled_lp_buf = torch.empty(row_shape, dtype=torch.float32, device=dev)
    else:
        _validate_contig_tensor(
            op, "out_sampled_logprobs", out_sampled_logprobs, row_shape, (torch.float32,), dev
        )
        sampled_lp_buf = out_sampled_logprobs

    if top_k == 0:
        if out_top_ids is not None or out_top_logprobs is not None:
            raise ValueError(f"{op}: out_top_ids and out_top_logprobs must be None when top_k==0")
        top_ids_arg = get_dummy_tensor(dev, torch.int32)
        top_lp_arg = get_dummy_tensor(dev, torch.float32)
    else:
        top_shape = (*row_shape, top_k)
        if out_top_ids is None:
            top_ids_arg = torch.empty(top_shape, dtype=torch.int32, device=dev)
        else:
            _validate_contig_tensor(op, "out_top_ids", out_top_ids, top_shape, (torch.int32,), dev)
            top_ids_arg = out_top_ids
        if out_top_logprobs is None:
            top_lp_arg = torch.empty(top_shape, dtype=torch.float32, device=dev)
        else:
            _validate_contig_tensor(
                op, "out_top_logprobs", out_top_logprobs, top_shape, (torch.float32,), dev
            )
            top_lp_arg = out_top_logprobs

    fn_key = (key, dev.index)
    aot_fn = _FN_CACHE.get(fn_key)
    if aot_fn is None:
        aot_fn = require_aot_kernel(op, key, device_index=dev.index)
        _FN_CACHE[fn_key] = aot_fn

    if n == 0:
        return sampled_lp_buf if top_k == 0 else (sampled_lp_buf, top_ids_arg, top_lp_arg)

    ws_bytes = compute_logprobs_workspace_bytes(n, v, top_k)
    ws = (
        get_workspace("compute_logprobs", ws_bytes, dev)
        if ws_bytes > 0
        else get_dummy_tensor(dev, torch.uint8)
    )
    aot_fn(
        logits,
        sampled_token_ids,
        sampled_lp_buf,
        top_ids_arg,
        top_lp_arg,
        ws,
        top_k,
    )
    return sampled_lp_buf if top_k == 0 else (sampled_lp_buf, top_ids_arg, top_lp_arg)


__all__ = ["compute_logprobs"]
