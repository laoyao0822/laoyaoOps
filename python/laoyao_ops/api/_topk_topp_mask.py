"""Public API wrapper for `top_k_top_p_mask_logits` (Blackwell CUDA AOT)."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace, get_workspace
from laoyao_ops.kernels.sm100.basic.topk_topp_mask import topk_topp_mask_workspace_bytes

_INT32_MAX = (1 << 31) - 1
_KEY_BF16: StaticKey = canonicalize_key(dtype="bf16")
_KEY_FP32: StaticKey = canonicalize_key(dtype="fp32")


def _dummy(dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    return get_typed_workspace(f"topk_mask_dummy_{dtype}", numel, dtype, device).view(shape)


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


def _same_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.data_ptr() != b.data_ptr() or a.shape != b.shape:
        return False
    return all(sa == sb for sz, sa, sb in zip(a.shape, a.stride(), b.stride()) if sz > 1)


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


def top_k_top_p_mask_logits(
    logits: torch.Tensor,
    *,
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact NaN-safe Top-K + Top-P logit masking over 2D `[N, V]` or 3D `[B, S, V]` BF16/FP32 logits.

    - Rejected tokens are masked to `-inf`; surviving tokens keep their original unscaled values.
    - NaN logits are always mapped to `-inf`.
    - For 3D `[B, S, V]` inputs, 1D `[B]` `top_k`, `top_p`, and `temperatures` broadcast across `S`.
    - Greedy rows (`temperatures[b] <= 0` or NaN) skip top-k/top-p truncation (NaNs -> `-inf`).
    - `out` may alias `logits` identically for zero-copy in-place masking.
    - Fail-fast on contract violations, zero silent fallback, 100% CUDA Graph safe.
    """
    op = "top_k_top_p_mask_logits"
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{op}: logits must be a CUDA tensor")
    if logits.ndim not in (2, 3) or logits.stride(-1) != 1:
        raise ValueError(
            f"{op}: logits must be 2D [N, V] or 3D [B, S, V] with stride(-1)==1, "
            f"got shape={tuple(logits.shape)}, stride={logits.stride()}"
        )
    if logits.dtype == torch.bfloat16:
        key = _KEY_BF16
        is_bf16 = True
    elif logits.dtype == torch.float32:
        key = _KEY_FP32
        is_bf16 = False
    else:
        raise ValueError(f"{op}: logits must be bfloat16 or float32, got {logits.dtype}")

    b = logits.shape[0]
    s = 1 if logits.ndim == 2 else logits.shape[1]
    v = logits.shape[-1]
    n = b * s
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if n > _INT32_MAX:
        raise ValueError(f"{op}: supports at most {_INT32_MAX} total rows, got B*S={n}")

    dev = logits.device
    param_inps: list[torch.Tensor] = []

    if top_k is not None:
        _validate_1d_param(op, "top_k", top_k, b, torch.int32, dev)
        top_k_arg, has_top_k = top_k, 1
        param_inps.append(top_k)
    else:
        top_k_arg, has_top_k = _dummy(torch.int32, (1,), dev), 0

    if top_p is not None:
        _validate_1d_param(op, "top_p", top_p, b, torch.float32, dev)
        top_p_arg, has_top_p = top_p, 1
        param_inps.append(top_p)
    else:
        top_p_arg, has_top_p = _dummy(torch.float32, (1,), dev), 0

    if temperatures is not None:
        _validate_1d_param(op, "temperatures", temperatures, b, torch.float32, dev)
        temp_arg, has_temp = temperatures, 1
        param_inps.append(temperatures)
    else:
        temp_arg, has_temp = _dummy(torch.float32, (1,), dev), 0

    if out is None:
        out_buf = torch.empty(logits.shape, dtype=logits.dtype, device=dev)
        in_place = False
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != logits.dtype
            or out.shape != logits.shape
            or out.stride(-1) != 1
        ):
            raise ValueError(
                f"{op}: out must be a CUDA {logits.dtype} tensor of shape {tuple(logits.shape)} "
                f"on {dev} with stride(-1)==1"
            )
        if any(st <= 0 for sz, st in zip(out.shape, out.stride()) if sz > 1):
            raise ValueError(f"{op}: out must have positive strides on all non-singleton dimensions")
        if _same_layout(out, logits):
            in_place = True
        elif _buffers_overlap(out, logits):
            raise ValueError(f"{op}: out must either identically alias logits or not overlap it")
        else:
            in_place = False
        for inp in param_inps:
            if _buffers_overlap(out, inp):
                raise ValueError(f"{op}: out must not overlap top_k, top_p, or temperatures")
        out_buf = out

    aot_fn = require_aot_kernel(op, key, device_index=dev.index)
    if n == 0:
        return out_buf

    ws_bytes = topk_topp_mask_workspace_bytes(n, v, is_bf16)
    ws = (
        get_workspace("topk_topp_mask_logits", ws_bytes, dev)
        if ws_bytes > 0
        else _dummy(torch.uint8, (1,), dev)
    )
    aot_fn(
        logits,
        out_buf,
        top_k_arg,
        top_p_arg,
        temp_arg,
        ws,
        has_top_k,
        has_top_p,
        has_temp,
        int(in_place),
    )
    return out_buf


__all__ = ["top_k_top_p_mask_logits"]
