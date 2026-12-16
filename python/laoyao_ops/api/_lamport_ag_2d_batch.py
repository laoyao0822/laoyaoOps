"""Public Blackwell SM100/SM103 Batched 2D-Strided NVSwitch Multicast AllGather API.

Gathers 1..8 contiguous CUDA tensors (each along dim 0 or 2D dim 1, any byte-aligned dtype)
into caller-provided NVSwitch multicast-mapped symmetric outputs in a single persistent launch
and single fused NVSwitch exit barrier over an existing `LamportCommBuffer`.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any, Optional, Sequence

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.comm import LamportCommBuffer, _validate_max_ctas

__all__ = ["lamport_all_gather_2d_batch"]

_MAX_SEGS = 8
_MAX_BARRIER_SLOTS = 6
_AG_2D_BATCH_KEY: StaticKey = canonicalize_key()
_AOT_FN_CACHE: dict[int, Any] = register_kernel_cache({})
_TLS = threading.local()


def _get_aot_fn(device_index: int) -> Any:
    fn = _AOT_FN_CACHE.get(device_index)
    if fn is None:
        fn = require_aot_kernel(
            "lamport_all_gather_2d_batch", _AG_2D_BATCH_KEY, device_index=device_index
        )
        _AOT_FN_CACHE[device_index] = fn
    return fn


def _get_seg_meta_scratch() -> tuple[torch.Tensor, Any]:
    pair = getattr(_TLS, "seg_meta", None)
    if pair is None:
        buf = torch.empty((_MAX_SEGS, 5), dtype=torch.int64, device="cpu")
        arr = (ctypes.c_int64 * (_MAX_SEGS * 5)).from_address(buf.data_ptr())
        pair = (buf, arr)
        _TLS.seg_meta = pair
    return pair


def lamport_all_gather_2d_batch(
    srcs: Sequence[torch.Tensor],
    outs: Sequence[torch.Tensor],
    out_mc_ptrs: Sequence[int],
    comm_buf: LamportCommBuffer,
    *,
    gather_dims: Optional[Sequence[int]] = None,
    max_ctas: Optional[int] = 24,
    barrier_slot: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Single-launch, single-barrier persistent NVSwitch multicast AllGather for 1..8 tensors.

    Supports both contiguous dim-0 concat and 2D row-strided dim-1 interleave within the same
    batch (e.g. MXFP8 Shared-Expert `w_gu_q`, `w_gu_sf`, `w_down_q`, `w_down_sf`), reusing an
    existing `LamportCommBuffer` (`num_stages in {2, 3}`, `mc_base != 0`, `W in {2, 4, 6, 8}`)
    on dedicated barrier channels completely disjoint from main-stream `lamport_all_gather` /
    `lamport_all_gather_mxfp8` / `gemm_reduce_scatter`.

    Args:
        srcs: Sequence of 1..8 contiguous CUDA tensors on `comm_buf.device` (any byte-aligned dtype).
        outs: Matching sequence of preallocated contiguous symmetric output tensors on `comm_buf.device`.
        out_mc_ptrs: Matching sequence of positive 16-byte aligned NVSwitch multicast addresses of `outs`.
        comm_buf: Reusable NVSwitch-enabled `LamportCommBuffer` (`mc_base != 0`, `num_stages in {2, 3}`).
        gather_dims: Optional per-tensor gather dimension in `{0, 1}` (default all `0`).
            - `dim=0`: `out.shape == (W * src.shape[0], *src.shape[1:])`, `src.nbytes % 16 == 0`.
            - `dim=1`: 2D `[R, C]` -> `[R, W * C]`, `(C * src.element_size()) % 16 == 0`.
        max_ctas: Optional positive CTA cap (default `24` for background prefetch alongside compute;
            `None` uses full GPU SM count).
        barrier_slot: Dedicated NVSwitch barrier channel in `[0, 5]` (default `0`), disjoint from
            main-stream `lamport_all_gather` / `lamport_all_gather_mxfp8` / `gemm_reduce_scatter`.

    Returns:
        `tuple(outs)`.
    """
    op_name = "lamport_all_gather_2d_batch"
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    num_stages = comm_buf.num_stages
    mc_base = comm_buf.mc_base
    if mc_base == 0:
        raise ValueError(f"{op_name}: requires NVSwitch multicast comm_buf (mc_base != 0)")
    if num_stages != 2 and num_stages != 3:
        raise ValueError(f"{op_name}: unsupported comm_buf.num_stages={num_stages}")
    max_ctas_i = _validate_max_ctas(op_name, max_ctas)
    if type(barrier_slot) is not int or barrier_slot < 0 or barrier_slot >= _MAX_BARRIER_SLOTS:
        raise ValueError(
            f"{op_name}: barrier_slot must be an int in [0, {_MAX_BARRIER_SLOTS - 1}], got {barrier_slot!r}"
        )

    n_segs = len(srcs)
    if n_segs < 1 or n_segs > _MAX_SEGS:
        raise ValueError(f"{op_name}: requires 1..{_MAX_SEGS} segments, got {n_segs}")
    if len(outs) != n_segs or len(out_mc_ptrs) != n_segs:
        raise ValueError(
            f"{op_name}: srcs ({n_segs}), outs ({len(outs)}), and out_mc_ptrs ({len(out_mc_ptrs)}) "
            "must have equal length"
        )
    if gather_dims is not None and len(gather_dims) != n_segs:
        raise ValueError(
            f"{op_name}: gather_dims length ({len(gather_dims)}) must match srcs length ({n_segs})"
        )

    dev_idx = comm_buf._dev_idx
    world_size = comm_buf.world_size
    rank = comm_buf.rank

    meta_buf, meta_arr = _get_seg_meta_scratch()
    has_nonempty = False

    for i in range(n_segs):
        src = srcs[i]
        out = outs[i]
        mc_ptr = out_mc_ptrs[i]
        gdim = 0 if gather_dims is None else gather_dims[i]

        if type(mc_ptr) is not int or mc_ptr <= 0 or (mc_ptr & 15) != 0:
            raise ValueError(
                f"{op_name}: out_mc_ptrs[{i}] must be a positive 16-byte aligned int, got {mc_ptr!r}"
            )
        if src.get_device() != dev_idx or out.get_device() != dev_idx:
            raise ValueError(f"{op_name}: segment {i} must be a CUDA tensor on cuda:{dev_idx}")
        if out.dtype is not src.dtype:
            raise ValueError(
                f"{op_name}: segment {i} dtype mismatch (src={src.dtype}, out={out.dtype})"
            )
        if not src.is_contiguous():
            raise ValueError(f"{op_name}: segment {i} src must be contiguous")

        nbytes = src.nbytes
        if type(gdim) is not int:
            raise ValueError(f"{op_name}: gather_dims[{i}] must be 0 or 1, got {gdim!r}")
        if gdim == 0:
            if src.ndim < 1:
                raise ValueError(f"{op_name}: segment {i} (dim=0) requires ndim >= 1, got 0")
            if out.size(0) != world_size * src.size(0) or out.nbytes != world_size * nbytes:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=0) expected out.shape={(world_size * src.size(0), *src.shape[1:])}, "
                    f"got {tuple(out.shape)}"
                )
            if (nbytes & 15) != 0:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=0) src.nbytes ({nbytes}) must be divisible by 16"
                )
            rows = 1 if nbytes > 0 else 0
            row_packs = nbytes >> 4
            dst_mc_base = mc_ptr + rank * nbytes
            dst_stride_packs = row_packs
        elif gdim == 1:
            if src.ndim != 2:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) requires 2D tensor [R, C], got shape={tuple(src.shape)}"
                )
            r_dim = src.size(0)
            c_dim = src.size(1)
            if out.ndim != 2 or out.size(0) != r_dim or out.size(1) != world_size * c_dim:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) expected out.shape={(r_dim, world_size * c_dim)}, "
                    f"got {tuple(out.shape)}"
                )
            row_bytes = c_dim * src.element_size()
            if (row_bytes & 15) != 0:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) row bytes ({row_bytes}) must be divisible by 16"
                )
            rows = r_dim if nbytes > 0 else 0
            row_packs = row_bytes >> 4
            dst_mc_base = mc_ptr + rank * row_bytes
            dst_stride_packs = world_size * row_packs
        else:
            raise ValueError(f"{op_name}: gather_dims[{i}] must be 0 or 1, got {gdim!r}")

        src_ptr = src.data_ptr()
        if nbytes > 0:
            if (src_ptr & 15) != 0:
                raise ValueError(f"{op_name}: srcs[{i}] data_ptr must be 16-byte aligned")
            has_nonempty = True

        base_idx = i * 5
        meta_arr[base_idx] = src_ptr
        meta_arr[base_idx + 1] = dst_mc_base
        meta_arr[base_idx + 2] = rows
        meta_arr[base_idx + 3] = row_packs
        meta_arr[base_idx + 4] = dst_stride_packs

    fn = _get_aot_fn(dev_idx)
    if has_nonempty:
        fn(
            comm_buf.epochs,
            meta_buf,
            n_segs,
            comm_buf._self_base,
            mc_base,
            world_size,
            comm_buf.stage_bytes,
            num_stages,
            max_ctas_i,
            barrier_slot,
        )
    return outs if type(outs) is tuple else tuple(outs)
