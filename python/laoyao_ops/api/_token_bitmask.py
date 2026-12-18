"""Public API wrapper for `apply_token_bitmask_inplace` (Blackwell CUDA AOT)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

_OP_NAME = "apply_token_bitmask_inplace"
_INT32_MAX = (1 << 31) - 1
_KEY_BF16: StaticKey = canonicalize_key(dtype="bf16")
_KEY_FP32: StaticKey = canonicalize_key(dtype="fp32")
_FN_CACHE: dict[tuple[StaticKey, int], Any] = register_kernel_cache({})


def apply_token_bitmask_inplace(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    row_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply an xgrammar/llguidance/vLLM int32 token bitmask to 2D/3D BF16/FP32 logits in-place.

    Semantics (LSB-first within each `int32` word):
      - Token `v in [0, V)` is controlled by `(bitmask[i, v >> 5] >> (v & 31)) & 1`.
      - Bit == 0: unconditionally overwrites `logits[b, ..., v] = -inf` (including `NaN`/`+inf`).
      - Bit == 1: leaves `logits[b, ..., v]` bit-exact unchanged.
      - Bits `>= V` in the final word and padded columns `>= ceil(V / 32)` are ignored.
      - When `row_indices` is provided (`[B_m]` contiguous CUDA `int32`), row `i` masks request
        `b = row_indices[i]` (across all `Q` for 3D `[B, Q, V]`), cleanly skipping `b < 0 || b >= B`
        for CUDA-Graph-safe padded batches. When `row_indices is None`, requires `B_m == B`.
    """
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{_OP_NAME}: logits must be a CUDA tensor")
    if logits.ndim not in (2, 3) or logits.stride(-1) != 1:
        raise ValueError(
            f"{_OP_NAME}: logits must be 2D [B, V] or 3D [B, Q, V] with stride(-1)==1, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )
    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
        elem_align_mask = 1
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
        elem_align_mask = 3
    else:
        raise ValueError(f"{_OP_NAME}: logits must be bfloat16 or float32, got {logits.dtype}")

    b = logits.shape[0]
    if logits.ndim == 2:
        q = 1
        v = logits.shape[1]
        if b > 1 and logits.stride(0) <= 0:
            raise ValueError(f"{_OP_NAME}: logits must have positive stride(0) when B > 1, got {logits.stride()}")
    else:
        q = logits.shape[1]
        v = logits.shape[2]
        if (b > 1 and logits.stride(0) <= 0) or (q > 1 and logits.stride(1) <= 0):
            raise ValueError(
                f"{_OP_NAME}: logits must have positive strides on non-singleton outer dims, got {logits.stride()}"
            )

    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if b * q > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: requires B * Q <= {_INT32_MAX}, got B*Q={b * q}")
    if logits.numel() > 0 and (logits.data_ptr() & elem_align_mask) != 0:
        raise ValueError(f"{_OP_NAME}: logits data_ptr must be {elem_align_mask + 1}-byte aligned")

    dev = logits.device
    if not isinstance(bitmask, torch.Tensor) or not bitmask.is_cuda or bitmask.device != dev:
        raise ValueError(f"{_OP_NAME}: bitmask must be a CUDA tensor on device {dev}")
    if bitmask.dtype != torch.int32:
        raise ValueError(f"{_OP_NAME}: bitmask must have dtype torch.int32, got {bitmask.dtype}")
    if bitmask.ndim != 2:
        raise ValueError(f"{_OP_NAME}: bitmask must be 2D [B_m, M], got shape={tuple(bitmask.shape)}")

    b_m, m = bitmask.shape
    min_words = (v + 31) >> 5
    if bitmask.stride(1) != 1 or bitmask.stride(0) < m:
        raise ValueError(
            f"{_OP_NAME}: bitmask requires stride(1)==1 and stride(0)>=M ({m}), got stride={bitmask.stride()}"
        )
    if m < min_words:
        raise ValueError(f"{_OP_NAME}: bitmask width M={m} < ceil(V/32)={min_words} for V={v}")
    if b_m > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: bitmask requires B_m <= {_INT32_MAX}, got B_m={b_m}")
    if bitmask.numel() > 0 and (bitmask.data_ptr() & 3) != 0:
        raise ValueError(f"{_OP_NAME}: bitmask data_ptr must be 4-byte aligned")

    if row_indices is not None:
        if (
            not isinstance(row_indices, torch.Tensor)
            or not row_indices.is_cuda
            or row_indices.device != dev
        ):
            raise ValueError(f"{_OP_NAME}: row_indices must be a CUDA tensor on device {dev}")
        if row_indices.dtype != torch.int32:
            raise ValueError(f"{_OP_NAME}: row_indices must have dtype torch.int32, got {row_indices.dtype}")
        if row_indices.ndim != 1 or row_indices.shape[0] != b_m:
            raise ValueError(
                f"{_OP_NAME}: row_indices must have shape ({b_m},), got {tuple(row_indices.shape)}"
            )
        if not row_indices.is_contiguous():
            raise ValueError(f"{_OP_NAME}: row_indices must be contiguous")
        if b_m > 0 and (row_indices.data_ptr() & 3) != 0:
            raise ValueError(f"{_OP_NAME}: row_indices data_ptr must be 4-byte aligned")
        row_indices_arg = row_indices
        has_row_indices = 1
    else:
        if b_m != b:
            raise ValueError(
                f"{_OP_NAME}: bitmask rows B_m={b_m} must equal logits batch B={b} when row_indices is None"
            )
        row_indices_arg = get_dummy_tensor(dev, torch.int32)
        has_row_indices = 0

    fn_key = (key, dev.index)
    aot_fn = _FN_CACHE.get(fn_key)
    if aot_fn is None:
        aot_fn = require_aot_kernel(_OP_NAME, key, device_index=dev.index)
        _FN_CACHE[fn_key] = aot_fn
    if b == 0 or q == 0 or b_m == 0:
        return logits

    aot_fn(logits, bitmask, row_indices_arg, has_row_indices)
    return logits


__all__ = ["apply_token_bitmask_inplace"]
