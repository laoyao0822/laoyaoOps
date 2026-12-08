"""Sparse MLA forward dispatchers for Plain FP8 (`576B`) and BF16 (`1152B`) KV caches.

Both `sparse_mla_fwd_fp8` and `sparse_mla_fwd_bf16` dispatch deterministically to
precompiled Blackwell SM100/SM103 CUDA AOT `.so` symbols via TVM-FFI with strict
Fail-Fast contract validation, zero silent fallback, native `H=96` (zero head padding),
2D paged/packed KV pool addressing, and full CUDA Graph compatibility (zero `.item()`).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace, get_workspace
from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_bf16 import sparse_mla_bf16_workspace_bytes
from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_fp8 import sparse_mla_fp8_workspace_bytes

_LATENT_DIM: int = 512
_ROPE_DIM: int = 64
_HEAD_DIM: int = _LATENT_DIM + _ROPE_DIM  # 576
_FLT32_MAX: float = 3.4028234e38
_INT32_MAX: int = (1 << 31) - 1

_FP8_KEY: StaticKey = canonicalize_key(kv_format="fp8_e4m3")
_BF16_KEY: StaticKey = canonicalize_key(kv_format="bf16")

_SM_COUNT_CACHE: dict[int, int] = {}

__all__ = ["sparse_mla_fwd_bf16", "sparse_mla_fwd_fp8"]


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _dummy(name: str, dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return a tiny typed placeholder tensor via per-stream / graph-private workspace."""
    return get_typed_workspace(name, math.prod(shape), dtype, device).view(shape)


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


def _check_non_overlapping(
    op_name: str, outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
) -> None:
    for i, out_i in enumerate(outputs):
        for j in range(i + 1, len(outputs)):
            if _buffers_overlap(out_i, outputs[j]):
                raise ValueError(f"{op_name}: output tensors must not overlap each other")
        for inp in inputs:
            if _buffers_overlap(out_i, inp):
                raise ValueError(f"{op_name}: output tensor must not alias input tensor")


def _check_pos_int(op_name: str, name: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > _INT32_MAX:
        raise ValueError(f"{op_name}: {name} must be an int in [1, {_INT32_MAX}], got {val!r}")
    return val


def _check_f32_scalar(op_name: str, name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{op_name}: {name} must be a finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or abs(f) > _FLT32_MAX:
        raise ValueError(f"{op_name}: {name} must be a finite FP32 value, got {val!r}")
    return f


def _check_scale_arg(
    op_name: str,
    name: str,
    scale: Optional[Union[torch.Tensor, float]],
    dev: torch.device,
) -> tuple[torch.Tensor, float, int]:
    """Validate optional static FP8 scale (0D/1-element CUDA FP32 tensor, float, or None)."""
    if scale is None:
        return _dummy(f"sparse_mla_dummy_{name}", torch.float32, (1,), dev), 1.0, 0
    if isinstance(scale, torch.Tensor):
        if (
            not scale.is_cuda
            or scale.device != dev
            or scale.dtype != torch.float32
            or scale.numel() != 1
        ):
            raise ValueError(
                f"{op_name}: {name} tensor must be a 0D or 1-element CUDA float32 tensor on {dev}, "
                f"got shape={tuple(scale.shape)}, dtype={scale.dtype}, device={scale.device}"
            )
        if (scale.data_ptr() & 3) != 0:
            raise ValueError(f"{op_name}: {name} must be 4-byte aligned")
        return scale.reshape(1), 1.0, 1
    return _dummy(f"sparse_mla_dummy_{name}", torch.float32, (1,), dev), _check_f32_scalar(op_name, name, scale), 0


def _validate_common_inputs(
    op_name: str,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    valid_counts: Optional[torch.Tensor],
    sm_scale: float,
    block_size: int,
    block_stride_rows: Optional[int],
    return_lse: bool,
    out: Optional[torch.Tensor],
    out_lse: Optional[torch.Tensor],
    extra_inputs: Sequence[torch.Tensor] = (),
) -> tuple[
    int,
    int,
    int,
    int,
    float,
    torch.Tensor,
    int,
    torch.Tensor,
    torch.Tensor,
]:
    if not isinstance(return_lse, bool):
        raise ValueError(f"{op_name}: return_lse must be a bool, got {type(return_lse).__name__}")
    if not return_lse and out_lse is not None:
        raise ValueError(f"{op_name}: out_lse cannot be provided when return_lse=False")

    if not isinstance(q, torch.Tensor) or not q.is_cuda:
        raise ValueError(f"{op_name}: q must be a CUDA tensor")
    if q.ndim != 3 or q.size(2) != _HEAD_DIM or q.stride(2) != 1:
        raise ValueError(
            f"{op_name}: q must be 3D [T, H, {_HEAD_DIM}] with stride(2)==1, "
            f"got shape={tuple(q.shape)}, stride={q.stride()}"
        )
    num_tokens, num_heads, _ = q.shape
    if num_heads < 1:
        raise ValueError(f"{op_name}: num_heads must be >= 1, got {num_heads}")
    if num_tokens > _INT32_MAX or num_heads > _INT32_MAX:
        raise ValueError(f"{op_name}: T={num_tokens} or H={num_heads} exceeds int32 limit")

    dev = q.device
    bs = _check_pos_int(op_name, "block_size", block_size)
    bsr = bs if block_stride_rows is None else _check_pos_int(op_name, "block_stride_rows", block_stride_rows)
    sm_scale_f = _check_f32_scalar(op_name, "sm_scale", sm_scale)

    if not isinstance(kv_cache, torch.Tensor) or not kv_cache.is_cuda or kv_cache.device != dev:
        raise ValueError(f"{op_name}: kv_cache must be a CUDA tensor on {dev}")
    if (
        kv_cache.ndim != 3
        or kv_cache.size(0) < 1
        or kv_cache.size(1) != bs
        or kv_cache.size(2) != _HEAD_DIM
        or kv_cache.stride(2) != 1
        or kv_cache.stride(1) < _HEAD_DIM
    ):
        raise ValueError(
            f"{op_name}: kv_cache must have shape [num_blocks>=1, {bs}, {_HEAD_DIM}] with "
            f"stride(2)==1 and stride(1)>={_HEAD_DIM}, "
            f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
        )

    if (
        not isinstance(physical_topk, torch.Tensor)
        or not physical_topk.is_cuda
        or physical_topk.device != dev
        or physical_topk.dtype != torch.int32
        or physical_topk.ndim != 2
        or physical_topk.size(0) != num_tokens
        or physical_topk.size(1) < 1
        or physical_topk.stride(1) != 1
    ):
        raise ValueError(
            f"{op_name}: physical_topk must be CUDA int32 [{num_tokens}, K>=1] with stride(1)==1, "
            f"got shape={tuple(physical_topk.shape) if isinstance(physical_topk, torch.Tensor) else None}, "
            f"dtype={physical_topk.dtype if isinstance(physical_topk, torch.Tensor) else None}"
        )
    topk = physical_topk.size(1)
    if topk > _INT32_MAX:
        raise ValueError(f"{op_name}: topk={topk} exceeds int32 limit")

    if valid_counts is not None:
        if (
            not isinstance(valid_counts, torch.Tensor)
            or not valid_counts.is_cuda
            or valid_counts.device != dev
            or valid_counts.dtype != torch.int32
            or valid_counts.ndim != 1
            or valid_counts.size(0) != num_tokens
            or not valid_counts.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: valid_counts must be contiguous CUDA int32 [{num_tokens}] on {dev}"
            )
        vc_arg, has_vc = valid_counts, 1
    else:
        vc_arg, has_vc = _dummy("sparse_mla_dummy_vc", torch.int32, (1,), dev), 0

    if out is None:
        out_buf = torch.empty((num_tokens, num_heads, _LATENT_DIM), dtype=torch.bfloat16, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or out.shape != (num_tokens, num_heads, _LATENT_DIM)
            or out.stride(2) != 1
        ):
            raise ValueError(
                f"{op_name}: out must be CUDA bfloat16 ({num_tokens}, {num_heads}, {_LATENT_DIM}) "
                f"with stride(2)==1 on {dev}"
            )
        if num_tokens > 0:
            if (out.data_ptr() & 7) != 0:
                raise ValueError(f"{op_name}: out must be 8-byte aligned")
            if num_heads > 1 and (out.stride(1) & 3) != 0:
                raise ValueError(f"{op_name}: out.stride(1) must be divisible by 4, got {out.stride(1)}")
            if num_tokens > 1 and (out.stride(0) & 3) != 0:
                raise ValueError(f"{op_name}: out.stride(0) must be divisible by 4, got {out.stride(0)}")
        out_buf = out

    if return_lse:
        if out_lse is None:
            lse_buf = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=dev)
        else:
            if (
                not isinstance(out_lse, torch.Tensor)
                or not out_lse.is_cuda
                or out_lse.device != dev
                or out_lse.dtype != torch.float32
                or out_lse.shape != (num_tokens, num_heads)
                or out_lse.stride(1) != 1
            ):
                raise ValueError(
                    f"{op_name}: out_lse must be CUDA float32 ({num_tokens}, {num_heads}) "
                    f"with stride(1)==1 on {dev}"
                )
            lse_buf = out_lse
    else:
        lse_buf = _dummy("sparse_mla_dummy_lse", torch.float32, (1, 1), dev)

    user_outs: list[torch.Tensor] = []
    if out is not None:
        user_outs.append(out_buf)
    if return_lse and out_lse is not None:
        user_outs.append(lse_buf)
    if user_outs:
        inps: list[torch.Tensor] = [q, kv_cache, physical_topk, *extra_inputs]
        if valid_counts is not None:
            inps.append(valid_counts)
        _check_non_overlapping(op_name, user_outs, inps)

    return num_tokens, num_heads, topk, bsr, sm_scale_f, vc_arg, has_vc, out_buf, lse_buf


def sparse_mla_fwd_fp8(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    valid_counts: Optional[torch.Tensor] = None,
    sm_scale: float = 192.0 ** -0.5,
    q_scale: Optional[Union[torch.Tensor, float]] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    block_size: int = 64,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Blackwell SM103 Sparse MLA forward for Plain FP8 E4M3FN (`576B/tok`) KV caches.

    Supports Prefill, Decode, and Speculative Verify with native `H=96` (zero head padding),
    general `H >= 1`, 2D paged/packed KV pool addressing (`kv_cache.stride(0)` bytes per block),
    static per-tensor FP32 `q_scale` / `k_scale` folded into softmax & output scaling, optional
    `valid_counts` + scattered negative (`-1`) index masking, and full CUDA Graph capture/replay.
    """
    op = "sparse_mla_fwd_fp8"
    if not isinstance(q, torch.Tensor) or not q.is_cuda or q.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"{op}: q must be a CUDA torch.float8_e4m3fn tensor, "
            f"got dtype={q.dtype if isinstance(q, torch.Tensor) else type(q).__name__}, "
            f"device={q.device if isinstance(q, torch.Tensor) else None}"
        )
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(
            f"{op}: kv_cache must be torch.float8_e4m3fn or torch.uint8, "
            f"got {kv_cache.dtype if isinstance(kv_cache, torch.Tensor) else type(kv_cache).__name__}"
        )

    dev = q.device
    qs_arg, qs_val, use_qs = _check_scale_arg(op, "q_scale", q_scale, dev)
    ks_arg, ks_val, use_ks = _check_scale_arg(op, "k_scale", k_scale, dev)

    extra_inps: list[torch.Tensor] = []
    if use_qs:
        extra_inps.append(qs_arg)
    if use_ks:
        extra_inps.append(ks_arg)

    num_tokens, num_heads, topk, bsr, sm_scale_f, vc_arg, has_vc, out_buf, lse_buf = (
        _validate_common_inputs(
            op,
            q,
            kv_cache,
            physical_topk,
            valid_counts,
            sm_scale,
            block_size,
            block_stride_rows,
            return_lse,
            out,
            out_lse,
            extra_inps,
        )
    )

    if num_tokens > 0:
        if (q.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: q must be 16-byte aligned")
        if num_heads > 1 and (q.stride(1) & 15) != 0:
            raise ValueError(f"{op}: q.stride(1) must be divisible by 16, got {q.stride(1)}")
        if num_tokens > 1 and (q.stride(0) & 15) != 0:
            raise ValueError(f"{op}: q.stride(0) must be divisible by 16, got {q.stride(0)}")
        if (kv_cache.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: kv_cache must be 16-byte aligned")
        if (kv_cache.stride(0) & 15) != 0:
            raise ValueError(f"{op}: kv_cache.stride(0) (bytes) must be divisible by 16, got {kv_cache.stride(0)}")
        if (kv_cache.stride(1) & 15) != 0:
            raise ValueError(f"{op}: kv_cache.stride(1) (bytes) must be divisible by 16, got {kv_cache.stride(1)}")

    aot_fn = require_aot_kernel("sparse_mla_fwd", _FP8_KEY, device_index=dev.index)
    if num_tokens == 0:
        return (out_buf, lse_buf) if return_lse else out_buf

    sm_count = _get_sm_count(dev)
    ws_bytes = sparse_mla_fp8_workspace_bytes(num_tokens, num_heads, topk, sm_count=sm_count)
    ws = (
        get_workspace("sparse_mla_fwd_fp8", ws_bytes, dev)
        if ws_bytes > 0
        else get_workspace("sparse_mla_fwd_fp8_dummy_ws", 1, dev)
    )

    q_u8 = q.view(torch.uint8)
    kv_u8 = kv_cache if kv_cache.dtype == torch.uint8 else kv_cache.view(torch.uint8)

    aot_fn(
        q_u8,
        kv_u8,
        physical_topk,
        vc_arg,
        qs_arg,
        ks_arg,
        out_buf,
        lse_buf,
        ws,
        sm_scale_f,
        qs_val,
        ks_val,
        bsr,
        has_vc,
        use_qs,
        use_ks,
        1 if return_lse else 0,
    )
    return (out_buf, lse_buf) if return_lse else out_buf


def sparse_mla_fwd_bf16(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    valid_counts: Optional[torch.Tensor] = None,
    sm_scale: float = 192.0 ** -0.5,
    block_size: int = 64,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Blackwell SM103 Sparse MLA forward for BF16 (`1152B/tok`) KV caches.

    Supports Prefill, Decode, and Speculative Verify with native `H=96` (zero head padding),
    general `H >= 1`, 2D paged/packed KV pool addressing (`kv_cache.stride(0) * 2` bytes per
    block), optional `valid_counts` + scattered negative (`-1`) index masking, and full CUDA
    Graph capture/replay.
    """
    op = "sparse_mla_fwd_bf16"
    if not isinstance(q, torch.Tensor) or not q.is_cuda or q.dtype != torch.bfloat16:
        raise ValueError(
            f"{op}: q must be a CUDA torch.bfloat16 tensor, "
            f"got dtype={q.dtype if isinstance(q, torch.Tensor) else type(q).__name__}, "
            f"device={q.device if isinstance(q, torch.Tensor) else None}"
        )
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.dtype != torch.bfloat16:
        raise ValueError(
            f"{op}: kv_cache must be torch.bfloat16, "
            f"got {kv_cache.dtype if isinstance(kv_cache, torch.Tensor) else type(kv_cache).__name__}"
        )

    dev = q.device
    num_tokens, num_heads, topk, bsr, sm_scale_f, vc_arg, has_vc, out_buf, lse_buf = (
        _validate_common_inputs(
            op,
            q,
            kv_cache,
            physical_topk,
            valid_counts,
            sm_scale,
            block_size,
            block_stride_rows,
            return_lse,
            out,
            out_lse,
        )
    )

    if num_tokens > 0:
        if (q.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: q must be 16-byte aligned")
        if num_heads > 1 and ((q.stride(1) * 2) & 15) != 0:
            raise ValueError(f"{op}: q.stride(1) must be divisible by 8, got {q.stride(1)}")
        if num_tokens > 1 and ((q.stride(0) * 2) & 15) != 0:
            raise ValueError(f"{op}: q.stride(0) must be divisible by 8, got {q.stride(0)}")
        if (kv_cache.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: kv_cache must be 16-byte aligned")
        if ((kv_cache.stride(0) * 2) & 15) != 0:
            raise ValueError(
                f"{op}: kv_cache.stride(0) (elements) must be divisible by 8 (16B aligned), "
                f"got {kv_cache.stride(0)}"
            )
        if ((kv_cache.stride(1) * 2) & 15) != 0:
            raise ValueError(
                f"{op}: kv_cache.stride(1) (elements) must be divisible by 8 (16B aligned), "
                f"got {kv_cache.stride(1)}"
            )

    aot_fn = require_aot_kernel("sparse_mla_fwd", _BF16_KEY, device_index=dev.index)
    if num_tokens == 0:
        return (out_buf, lse_buf) if return_lse else out_buf

    sm_count = _get_sm_count(dev)
    ws_bytes = sparse_mla_bf16_workspace_bytes(num_tokens, num_heads, topk, sm_count=sm_count)
    ws = (
        get_workspace("sparse_mla_fwd_bf16", ws_bytes, dev)
        if ws_bytes > 0
        else get_workspace("sparse_mla_fwd_bf16_dummy_ws", 1, dev)
    )

    aot_fn(
        q,
        kv_cache,
        physical_topk,
        vc_arg,
        out_buf,
        lse_buf,
        ws,
        sm_scale_f,
        bsr,
        has_vc,
        1 if return_lse else 0,
    )
    return (out_buf, lse_buf) if return_lse else out_buf
