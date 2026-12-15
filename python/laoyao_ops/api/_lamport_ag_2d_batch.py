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

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.comm import (
    LamportCommBuffer,
    _buffers_overlap,
    _validate_max_ctas,
)

__all__ = ["lamport_all_gather_2d_batch"]

_MAX_SEGS = 8
_AG_2D_BATCH_KEY: StaticKey = canonicalize_key()
_AOT_FN_CACHE: dict[int, Any] = {}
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
) -> tuple[torch.Tensor, ...]:
    """Single-launch, single-barrier persistent NVSwitch multicast AllGather for 1..8 tensors.

    Supports both contiguous dim-0 concat and 2D row-strided dim-1 interleave within the same
    batch (e.g. MXFP8 Shared-Expert `w_gu_q`, `w_gu_sf`, `w_down_q`, `w_down_sf`), reusing an
    existing `LamportCommBuffer` (`num_stages in {2, 3}`, `mc_base != 0`, `W in {2, 4, 6, 8}`)
    without mutating `epochs[0..6]`.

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

    Returns:
        `tuple(outs)`.
    """
    op_name = "lamport_all_gather_2d_batch"
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    if comm_buf.num_stages not in (2, 3):
        raise ValueError(f"{op_name}: unsupported comm_buf.num_stages={comm_buf.num_stages}")
    if comm_buf.mc_base == 0:
        raise ValueError(
            f"{op_name}: requires NVSwitch multicast comm_buf (mc_base != 0)"
        )
    max_ctas_i = _validate_max_ctas(op_name, max_ctas)

    if isinstance(srcs, (torch.Tensor, str, bytes)) or isinstance(outs, (torch.Tensor, str, bytes)):
        raise ValueError(f"{op_name}: srcs and outs must be sequences of tensors")
    if isinstance(out_mc_ptrs, (torch.Tensor, str, bytes)):
        raise ValueError(f"{op_name}: out_mc_ptrs must be a sequence of ints")

    srcs_t = tuple(srcs)
    outs_t = tuple(outs)
    mc_ptrs_t = tuple(out_mc_ptrs)
    n_segs = len(srcs_t)
    if n_segs < 1 or n_segs > _MAX_SEGS:
        raise ValueError(f"{op_name}: requires 1..{_MAX_SEGS} segments, got {n_segs}")
    if len(outs_t) != n_segs or len(mc_ptrs_t) != n_segs:
        raise ValueError(
            f"{op_name}: srcs ({n_segs}), outs ({len(outs_t)}), and out_mc_ptrs ({len(mc_ptrs_t)}) "
            "must have equal length"
        )

    if gather_dims is None:
        dims_t = (0,) * n_segs
    else:
        if isinstance(gather_dims, (torch.Tensor, str, bytes)):
            raise ValueError(f"{op_name}: gather_dims must be a sequence of ints in {{0, 1}}")
        dims_t = tuple(gather_dims)
        if len(dims_t) != n_segs:
            raise ValueError(
                f"{op_name}: gather_dims length ({len(dims_t)}) must match srcs length ({n_segs})"
            )

    dev = comm_buf.device
    world_size = comm_buf.world_size
    rank = comm_buf.rank

    meta_buf, meta_arr = _get_seg_meta_scratch()
    has_nonempty = False

    for i in range(n_segs):
        src = srcs_t[i]
        out = outs_t[i]
        mc_ptr = mc_ptrs_t[i]
        gdim = dims_t[i]

        if isinstance(gdim, bool) or not isinstance(gdim, int) or gdim not in (0, 1):
            raise ValueError(f"{op_name}: gather_dims[{i}] must be 0 or 1, got {gdim!r}")
        if isinstance(mc_ptr, bool) or not isinstance(mc_ptr, int) or mc_ptr <= 0 or (mc_ptr & 15) != 0:
            raise ValueError(
                f"{op_name}: out_mc_ptrs[{i}] must be a positive 16-byte aligned int, got {mc_ptr!r}"
            )
        if not isinstance(src, torch.Tensor) or not src.is_cuda or src.device != dev:
            raise ValueError(f"{op_name}: srcs[{i}] must be a CUDA tensor on {dev}")
        if not isinstance(out, torch.Tensor) or not out.is_cuda or out.device != dev:
            raise ValueError(f"{op_name}: outs[{i}] must be a CUDA tensor on {dev}")
        if out.dtype != src.dtype:
            raise ValueError(
                f"{op_name}: segment {i} dtype mismatch (src={src.dtype}, out={out.dtype})"
            )
        if not src.is_contiguous() or not out.is_contiguous():
            raise ValueError(f"{op_name}: segment {i} src and out must be contiguous")

        elem_size = src.element_size()
        nbytes = src.nbytes
        if gdim == 0:
            if src.ndim < 1:
                raise ValueError(f"{op_name}: segment {i} (dim=0) requires ndim >= 1, got 0")
            exp_shape = (world_size * src.shape[0], *src.shape[1:])
            if tuple(out.shape) != exp_shape:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=0) expected out.shape={exp_shape}, "
                    f"got {tuple(out.shape)}"
                )
            if (nbytes % 16) != 0:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=0) src.nbytes ({nbytes}) must be divisible by 16"
                )
            rows = 1 if nbytes > 0 else 0
            row_packs = nbytes // 16
            dst_mc_base = mc_ptr + rank * nbytes
            dst_stride_packs = row_packs
        else:
            if src.ndim != 2:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) requires 2D tensor [R, C], got shape={tuple(src.shape)}"
                )
            r_dim, c_dim = int(src.shape[0]), int(src.shape[1])
            exp_shape = (r_dim, world_size * c_dim)
            if tuple(out.shape) != exp_shape:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) expected out.shape={exp_shape}, "
                    f"got {tuple(out.shape)}"
                )
            row_bytes = c_dim * elem_size
            if (row_bytes % 16) != 0:
                raise ValueError(
                    f"{op_name}: segment {i} (dim=1) row bytes ({row_bytes}) must be divisible by 16"
                )
            rows = r_dim if nbytes > 0 else 0
            row_packs = row_bytes // 16
            dst_mc_base = mc_ptr + rank * row_bytes
            dst_stride_packs = world_size * row_packs

        if nbytes > 0:
            if (src.data_ptr() & 15) != 0:
                raise ValueError(f"{op_name}: srcs[{i}] data_ptr must be 16-byte aligned")
            if (out.data_ptr() & 15) != 0:
                raise ValueError(f"{op_name}: outs[{i}] data_ptr must be 16-byte aligned")
            has_nonempty = True

        base_idx = i * 5
        meta_arr[base_idx + 0] = src.data_ptr()
        meta_arr[base_idx + 1] = dst_mc_base
        meta_arr[base_idx + 2] = rows
        meta_arr[base_idx + 3] = row_packs
        meta_arr[base_idx + 4] = dst_stride_packs

    for i in range(n_segs):
        out_i = outs_t[i]
        for j in range(n_segs):
            if _buffers_overlap(out_i, srcs_t[j]):
                raise ValueError(f"{op_name}: outs[{i}] must not overlap srcs[{j}]")
        for j in range(i + 1, n_segs):
            if _buffers_overlap(out_i, outs_t[j]):
                raise ValueError(f"{op_name}: outs[{i}] must not overlap outs[{j}]")

    fn = _get_aot_fn(dev.index)
    if not has_nonempty:
        return outs_t

    fn(
        comm_buf.epochs,
        meta_buf[:n_segs],
        comm_buf.peer_ptrs_cpu,
        comm_buf.mc_base,
        rank,
        world_size,
        comm_buf.stage_bytes,
        comm_buf.num_stages,
        max_ctas_i,
    )
    return outs_t
