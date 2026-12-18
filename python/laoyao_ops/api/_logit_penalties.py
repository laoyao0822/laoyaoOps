"""Public API wrapper for `apply_logit_penalties` (Blackwell SM100/SM103 CUDA AOT)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

_OP = "apply_logit_penalties"
_INT32_MAX = (1 << 31) - 1
_KEY_BF16: StaticKey = canonicalize_key(dtype="bf16")
_KEY_FP32: StaticKey = canonicalize_key(dtype="fp32")
_FN_CACHE: dict[tuple[StaticKey, int], Any] = register_kernel_cache({})

_FLAG_HAS_CSR = 1 << 0
_FLAG_HAS_COUNTS = 1 << 1
_FLAG_HAS_ROW_IDS = 1 << 2
_FLAG_HAS_RP = 1 << 3
_FLAG_HAS_FP = 1 << 4
_FLAG_HAS_PP = 1 << 5
_FLAG_HAS_EOS = 1 << 6


def _validate_1d(
    name: str,
    tensor: torch.Tensor,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    *,
    expected_len: Optional[int] = None,
    min_len: int = 0,
    align4: bool = True,
) -> int:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{_OP}: {name} must be a CUDA torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{_OP}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{_OP}: {name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.ndim != 1:
        raise ValueError(f"{_OP}: {name} must be 1D, got shape {tuple(tensor.shape)}")
    length = tensor.shape[0]
    if expected_len is not None and length != expected_len:
        raise ValueError(f"{_OP}: {name} must have shape ({expected_len},), got {tuple(tensor.shape)}")
    if length < min_len or length > _INT32_MAX:
        raise ValueError(f"{_OP}: {name} length must be in [{min_len}, {_INT32_MAX}], got {length}")
    if not tensor.is_contiguous():
        raise ValueError(f"{_OP}: {name} must be contiguous")
    if align4 and length > 0 and (tensor.data_ptr() & 3) != 0:
        raise ValueError(f"{_OP}: {name} must be 4-byte aligned")
    return length


def apply_logit_penalties(
    logits: torch.Tensor,
    *,
    row_offsets: Optional[torch.Tensor] = None,
    token_ids: Optional[torch.Tensor] = None,
    token_counts: Optional[torch.Tensor] = None,
    row_ids: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    frequency_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    mask_eos: Optional[torch.Tensor] = None,
    eos_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply sparse-CSR repetition/frequency/presence penalties and `min_tokens` EOS masking in-place.

    - Supports CUDA `bfloat16` or `float32` 2D `[B, V]` or 3D `[B, Q, V]` logits with
      `stride(-1) == 1` and positive non-singleton outer strides (modified in-place, returns `logits`).
    - Exact OpenAI / vLLM FP32 penalty semantics with NaN / `±inf` safety.
    - Zero host synchronization, 100% CUDA Graph safe, fail-fast validation, zero silent fallback.
    """
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{_OP}: logits must be a CUDA tensor")
    if logits.ndim not in (2, 3) or logits.stride(-1) != 1:
        raise ValueError(
            f"{_OP}: logits must be 2D [B, V] or 3D [B, Q, V] with stride(-1)==1, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )
    if any(st <= 0 for sz, st in zip(logits.shape[:-1], logits.stride()[:-1]) if sz > 1):
        raise ValueError(f"{_OP}: logits must have positive strides on all non-singleton outer dims")

    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
    else:
        raise ValueError(f"{_OP}: logits must be bfloat16 or float32, got {logits.dtype}")

    b = logits.shape[0]
    q = 1 if logits.ndim == 2 else logits.shape[1]
    v = logits.shape[-1]
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{_OP}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if b > _INT32_MAX or q > _INT32_MAX:
        raise ValueError(f"{_OP}: B and Q must be <= {_INT32_MAX}, got B={b}, Q={q}")

    dev = logits.device
    flags = 0

    if (row_offsets is None) != (token_ids is None):
        raise ValueError(f"{_OP}: row_offsets and token_ids must both be provided or both be None")

    if row_offsets is None:
        if row_ids is not None:
            raise ValueError(f"{_OP}: row_ids cannot be provided without row_offsets and token_ids")
        if token_counts is not None:
            raise ValueError(f"{_OP}: token_counts cannot be provided without row_offsets and token_ids")
        b_p = 0
        n_cap = 0
        row_offsets_arg = get_dummy_tensor(dev, torch.int32)
        token_ids_arg = get_dummy_tensor(dev, torch.int32)
        token_counts_arg = get_dummy_tensor(dev, torch.int32)
        row_ids_arg = get_dummy_tensor(dev, torch.int32)
    else:
        ro_len = _validate_1d("row_offsets", row_offsets, dev, (torch.int32,), min_len=1)
        b_p = ro_len - 1
        n_cap = _validate_1d("token_ids", token_ids, dev, (torch.int32,))
        row_offsets_arg = row_offsets
        token_ids_arg = token_ids

        if row_ids is not None:
            _validate_1d("row_ids", row_ids, dev, (torch.int32,), expected_len=b_p)
            row_ids_arg = row_ids
            flags |= _FLAG_HAS_ROW_IDS
        else:
            if b_p != b:
                raise ValueError(
                    f"{_OP}: row_offsets must have shape ({b + 1},) when row_ids is None, "
                    f"got ({ro_len},)"
                )
            row_ids_arg = get_dummy_tensor(dev, torch.int32)

        if token_counts is not None:
            _validate_1d("token_counts", token_counts, dev, (torch.int32,), expected_len=n_cap)
            token_counts_arg = token_counts
            flags |= _FLAG_HAS_COUNTS
        else:
            if presence_penalty is not None or frequency_penalty is not None:
                raise ValueError(
                    f"{_OP}: token_counts is required when presence_penalty or frequency_penalty is provided"
                )
            token_counts_arg = get_dummy_tensor(dev, torch.int32)

    if repetition_penalty is not None:
        _validate_1d("repetition_penalty", repetition_penalty, dev, (torch.float32,), expected_len=b)
        rp_arg = repetition_penalty
        flags |= _FLAG_HAS_RP
    else:
        rp_arg = get_dummy_tensor(dev, torch.float32)

    if frequency_penalty is not None:
        _validate_1d("frequency_penalty", frequency_penalty, dev, (torch.float32,), expected_len=b)
        fp_arg = frequency_penalty
        flags |= _FLAG_HAS_FP
    else:
        fp_arg = get_dummy_tensor(dev, torch.float32)

    if presence_penalty is not None:
        _validate_1d("presence_penalty", presence_penalty, dev, (torch.float32,), expected_len=b)
        pp_arg = presence_penalty
        flags |= _FLAG_HAS_PP
    else:
        pp_arg = get_dummy_tensor(dev, torch.float32)

    if (mask_eos is None) != (eos_token_ids is None):
        raise ValueError(f"{_OP}: mask_eos and eos_token_ids must both be provided or both be None")

    if mask_eos is not None:
        _validate_1d(
            "mask_eos", mask_eos, dev, (torch.uint8, torch.bool), expected_len=b, align4=False
        )
        e_len = _validate_1d("eos_token_ids", eos_token_ids, dev, (torch.int32,))
        mask_eos_arg = mask_eos.view(torch.uint8) if mask_eos.dtype == torch.bool else mask_eos
        eos_ids_arg = eos_token_ids
        if e_len > 0:
            flags |= _FLAG_HAS_EOS
    else:
        mask_eos_arg = get_dummy_tensor(dev, torch.uint8)
        eos_ids_arg = get_dummy_tensor(dev, torch.int32)

    has_any_penalty = (flags & (_FLAG_HAS_RP | _FLAG_HAS_FP | _FLAG_HAS_PP)) != 0
    if row_offsets is not None and b_p > 0 and n_cap > 0 and has_any_penalty:
        flags |= _FLAG_HAS_CSR

    fn_key = (key, dev.index)
    aot_fn = _FN_CACHE.get(fn_key)
    if aot_fn is None:
        aot_fn = require_aot_kernel(_OP, key, device_index=dev.index)
        _FN_CACHE[fn_key] = aot_fn

    if b == 0 or q == 0 or (flags & (_FLAG_HAS_CSR | _FLAG_HAS_EOS)) == 0:
        return logits

    aot_fn(
        logits,
        row_offsets_arg,
        token_ids_arg,
        token_counts_arg,
        row_ids_arg,
        rp_arg,
        fp_arg,
        pp_arg,
        mask_eos_arg,
        eos_ids_arg,
        flags,
    )
    return logits


__all__ = ["apply_logit_penalties"]
