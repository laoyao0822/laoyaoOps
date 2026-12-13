"""Public HiSparse KV Offload APIs for Blackwell SM100/SM103.

Provides 4 offline-compiled CUDA AOT operators via TVM-FFI:
- `hisparse_resolve_residency`: fused GPU-resident + on-chip SMEM hot-LRU residency
  resolver with deterministic per-row compact miss plan.
- `hisparse_gather_compact`: UVA pinned-Host -> GPU paged hot cache compact gather.
- `hisparse_gather_plan`: UVA pinned-Host -> GPU staged cache masked plan gather.
- `hisparse_invalidate_written_slots`: multi-group hot-cache written-slot invalidator.

All APIs enforce strict Fail-Fast contract validation, zero silent fallback, zero
`cutlass` runtime imports, zero host-device sync (`.item()`), and 100% CUDA Graph safety.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace

__all__ = [
    "hisparse_gather_compact",
    "hisparse_gather_plan",
    "hisparse_invalidate_written_slots",
    "hisparse_resolve_residency",
]

_INT32_MAX: int = (1 << 31) - 1
_MAX_HOST_ROWS: int = _INT32_MAX - 1  # ensures encode_host_row(g) = -2 - g fits int32
_MAX_HOT_SIZE: int = 32768            # int16 slot index limit
_MAX_POSITIONS: int = (1 << 28) - 1   # disjoint from s_hash_vals tag bits 28..30

_EMPTY_KEY: StaticKey = canonicalize_key()


def _check_int(op: str, name: str, val: object, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"{op}: {name} must be an int in [{lo}, {hi}], got {val!r}")
    return val


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _check_non_overlapping(
    op: str, outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
) -> None:
    out_spans = [_tensor_byte_span(o) if o.numel() > 0 else None for o in outputs]
    inp_spans = [_tensor_byte_span(x) if x.numel() > 0 else None for x in inputs]
    for i, si in enumerate(out_spans):
        if si is None:
            continue
        a0, a1 = si
        for j in range(i + 1, len(out_spans)):
            sj = out_spans[j]
            if sj is not None and a0 < sj[1] and sj[0] < a1:
                raise ValueError(f"{op}: output tensors must not overlap each other")
        for sx in inp_spans:
            if sx is not None and a0 < sx[1] and sx[0] < a1:
                raise ValueError(f"{op}: output tensor must not alias input tensor")


def _check_cuda_2d_i32(
    op: str,
    name: str,
    t: object,
    dev: torch.device,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    min_cols: int = 0,
) -> torch.Tensor:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device != dev
        or t.dtype != torch.int32
        or t.ndim != 2
        or t.stride(0) < 0
        or (t.size(1) > 1 and t.stride(1) != 1)
    ):
        raise ValueError(f"{op}: {name} must be a row-major 2D CUDA int32 tensor on {dev}")
    if rows is not None and t.size(0) != rows:
        raise ValueError(f"{op}: {name}.size(0) must be {rows}, got {t.size(0)}")
    if cols is not None and t.size(1) != cols:
        raise ValueError(f"{op}: {name}.size(1) must be {cols}, got {t.size(1)}")
    if t.size(1) < min_cols:
        raise ValueError(f"{op}: {name}.size(1) must be >= {min_cols}, got {t.size(1)}")
    return t


def _check_cuda_1d_contig(
    op: str,
    name: str,
    t: object,
    dev: torch.device,
    dtype: torch.dtype,
    length: Optional[int] = None,
) -> torch.Tensor:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device != dev
        or t.dtype != dtype
        or t.ndim != 1
        or not t.is_contiguous()
    ):
        raise ValueError(f"{op}: {name} must be a contiguous 1D CUDA {dtype} tensor on {dev}")
    if length is not None and t.size(0) != length:
        raise ValueError(f"{op}: {name} length must be {length}, got {t.size(0)}")
    return t


def _prepare_out_2d_i32(
    op: str,
    name: str,
    buf: Optional[torch.Tensor],
    dev: torch.device,
    rows: int,
    cols: int,
    outputs: list[torch.Tensor],
) -> torch.Tensor:
    if buf is None:
        return torch.empty((rows, cols), dtype=torch.int32, device=dev)
    t = _check_cuda_2d_i32(op, name, buf, dev, rows=rows, cols=cols)
    if rows > 1 and t.stride(0) < cols:
        raise ValueError(f"{op}: {name} rows must not overlap")
    outputs.append(t)
    return t


def _prepare_out_1d_i32(
    op: str,
    name: str,
    buf: Optional[torch.Tensor],
    dev: torch.device,
    length: int,
    outputs: list[torch.Tensor],
) -> torch.Tensor:
    if buf is None:
        return torch.empty((length,), dtype=torch.int32, device=dev)
    t = _check_cuda_1d_contig(op, name, buf, dev, torch.int32, length=length)
    outputs.append(t)
    return t


def _as_u8_host_2d(op: str, host_cache: object) -> tuple[torch.Tensor, int, int]:
    if not isinstance(host_cache, torch.Tensor) or host_cache.device.type != "cpu":
        raise ValueError(f"{op}: host_cache must be a pinned CPU tensor")
    if host_cache.ndim != 2 or not host_cache.is_contiguous():
        raise ValueError(
            f"{op}: host_cache must be contiguous 2D [host_num_rows, row_width], "
            f"got shape={tuple(host_cache.shape)}, contiguous={host_cache.is_contiguous()}"
        )
    host_u8 = host_cache if host_cache.dtype == torch.uint8 else host_cache.view(torch.uint8)
    host_num_rows, row_bytes = int(host_u8.size(0)), int(host_u8.size(1))
    if row_bytes <= 0 or (row_bytes & 15) != 0:
        raise ValueError(f"{op}: host_cache row_bytes must be > 0 and 16-byte aligned, got {row_bytes}")
    if host_num_rows > 0 and (host_u8.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: host_cache data_ptr must be 16-byte aligned")
    return host_u8, host_num_rows, row_bytes


def hisparse_resolve_residency(
    logical_topk: torch.Tensor,
    req_slots: torch.Tensor,
    host_block_table: torch.Tensor,
    hot_block_table: torch.Tensor,
    device_global_indices: torch.Tensor,
    lru_slots: torch.Tensor,
    *,
    block_size: int,
    host_num_rows: int,
    gpu_block_stride_rows: Optional[int] = None,
    tail_min_page: Optional[torch.Tensor] = None,
    tail_gpu_blocks: Optional[torch.Tensor] = None,
    resident_block_table: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    max_union_rows: Optional[int] = None,
    out_physical_topk: Optional[torch.Tensor] = None,
    out_valid_counts: Optional[torch.Tensor] = None,
    out_miss_host_rows: Optional[torch.Tensor] = None,
    out_miss_gpu_rows: Optional[torch.Tensor] = None,
    out_miss_counts: Optional[torch.Tensor] = None,
    out_stats: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve logical Top-K indices against GPU resident pages and per-request hot-LRU cache.

    Checks GPU resident pages first (`tail_min_page`/`tail_gpu_blocks` ring tail and/or
    `resident_block_table`). When all valid tokens in a request's contiguous MTP run hit GPU
    resident pages, takes a zero-LRU fast path without touching `device_global_indices`,
    `lru_slots`, or `out_stats`. Otherwise performs 5-stage on-chip SMEM deduplication,
    coalesced `device_global_indices` probing, deterministic `(row, col)` LRU victim
    assignment, per-row compact miss plan emission (each unique missed host row emitted once
    on its first-reference row), and order-preserving compaction of `out_physical_topk[row]`
    to `[0, out_valid_counts[row])` whenever scattered `-1` holes exist (making outputs
    directly consumable by `sparse_mla_fwd_*` with `valid_counts=out_valid_counts`).
    """
    op = "hisparse_resolve_residency"
    if not isinstance(logical_topk, torch.Tensor) or not logical_topk.is_cuda:
        raise ValueError(f"{op}: logical_topk must be a CUDA int32 tensor")
    dev = logical_topk.device
    logical_topk = _check_cuda_2d_i32(op, "logical_topk", logical_topk, dev)
    num_tokens, top_k = int(logical_topk.size(0)), int(logical_topk.size(1))
    if num_tokens > _INT32_MAX or top_k > _INT32_MAX:
        raise ValueError(f"{op}: shape ({num_tokens}, {top_k}) exceeds int32 limit")
    if num_tokens * top_k > _MAX_POSITIONS:
        raise ValueError(f"{op}: T*K={num_tokens * top_k} exceeds maximum position bound {_MAX_POSITIONS}")

    req_slots = _check_cuda_1d_contig(op, "req_slots", req_slots, dev, torch.int32, length=num_tokens)

    if (
        not isinstance(device_global_indices, torch.Tensor)
        or not device_global_indices.is_cuda
        or device_global_indices.device != dev
        or device_global_indices.dtype != torch.int32
        or device_global_indices.ndim != 2
        or not device_global_indices.is_contiguous()
    ):
        raise ValueError(f"{op}: device_global_indices must be contiguous 2D CUDA int32 on {dev}")
    max_reqs, hot_size = int(device_global_indices.size(0)), int(device_global_indices.size(1))
    if max_reqs > _INT32_MAX:
        raise ValueError(f"{op}: max_reqs={max_reqs} exceeds int32 limit")
    if hot_size < 1 or hot_size > _MAX_HOT_SIZE:
        raise ValueError(f"{op}: hot_size must be in [1, {_MAX_HOT_SIZE}] (int16 limit), got {hot_size}")

    if (
        not isinstance(lru_slots, torch.Tensor)
        or not lru_slots.is_cuda
        or lru_slots.device != dev
        or lru_slots.dtype != torch.int16
        or lru_slots.ndim != 2
        or not lru_slots.is_contiguous()
        or lru_slots.shape != (max_reqs, hot_size)
    ):
        raise ValueError(
            f"{op}: lru_slots must be contiguous CUDA int16 ({max_reqs}, {hot_size}) on {dev}"
        )

    bs = _check_int(op, "block_size", block_size, 1, _INT32_MAX)
    h_rows = _check_int(op, "host_num_rows", host_num_rows, 0, _MAX_HOST_ROWS)
    stride_rows = (
        bs
        if gpu_block_stride_rows is None
        else _check_int(op, "gpu_block_stride_rows", gpu_block_stride_rows, bs, _INT32_MAX)
    )

    min_hot_blocks = (hot_size + bs - 1) // bs
    host_block_table = _check_cuda_2d_i32(op, "host_block_table", host_block_table, dev, rows=max_reqs)
    hot_block_table = _check_cuda_2d_i32(
        op, "hot_block_table", hot_block_table, dev, rows=max_reqs, min_cols=min_hot_blocks
    )

    if (tail_min_page is None) != (tail_gpu_blocks is None):
        raise ValueError(f"{op}: tail_min_page and tail_gpu_blocks must be provided together")

    inputs: list[torch.Tensor] = [logical_topk, req_slots, host_block_table, hot_block_table]
    dummy_1d: Optional[torch.Tensor] = None

    def _get_dummy_1d() -> torch.Tensor:
        nonlocal dummy_1d
        if dummy_1d is None:
            dummy_1d = get_typed_workspace("hisparse_dummy_i32_1d", 1, torch.int32, dev)
        return dummy_1d

    if tail_min_page is not None and tail_gpu_blocks is not None:
        tail_min_arg = _check_cuda_1d_contig(
            op, "tail_min_page", tail_min_page, dev, torch.int32, length=max_reqs
        )
        tail_blk_arg = _check_cuda_2d_i32(
            op, "tail_gpu_blocks", tail_gpu_blocks, dev, rows=max_reqs, min_cols=1
        )
        has_tail = 1
        inputs.extend((tail_min_arg, tail_blk_arg))
    else:
        d1 = _get_dummy_1d()
        tail_min_arg, tail_blk_arg, has_tail = d1, d1.view(1, 1), 0

    if resident_block_table is not None:
        res_bt_arg = _check_cuda_2d_i32(
            op, "resident_block_table", resident_block_table, dev, rows=max_reqs
        )
        has_resident = 1
        inputs.append(res_bt_arg)
    else:
        res_bt_arg, has_resident = _get_dummy_1d().view(1, 1), 0

    if valid_tokens is not None:
        vt_arg = _check_cuda_1d_contig(op, "valid_tokens", valid_tokens, dev, torch.int32, length=1)
        has_vt = 1
        inputs.append(vt_arg)
    else:
        vt_arg, has_vt = _get_dummy_1d(), 0

    if max_union_rows is None:
        eff_max_union = min(max(1, num_tokens * top_k), hot_size)
    else:
        eff_max_union = _check_int(op, "max_union_rows", max_union_rows, 1, hot_size)

    outputs: list[torch.Tensor] = [device_global_indices, lru_slots]

    out_phys_buf = _prepare_out_2d_i32(op, "out_physical_topk", out_physical_topk, dev, num_tokens, top_k, outputs)
    out_vc_buf = _prepare_out_1d_i32(op, "out_valid_counts", out_valid_counts, dev, num_tokens, outputs)
    out_mh_buf = _prepare_out_2d_i32(op, "out_miss_host_rows", out_miss_host_rows, dev, num_tokens, top_k, outputs)
    out_mg_buf = _prepare_out_2d_i32(op, "out_miss_gpu_rows", out_miss_gpu_rows, dev, num_tokens, top_k, outputs)
    out_mc_buf = _prepare_out_1d_i32(op, "out_miss_counts", out_miss_counts, dev, num_tokens, outputs)

    if out_stats is not None:
        if (
            not isinstance(out_stats, torch.Tensor)
            or not out_stats.is_cuda
            or out_stats.device != dev
            or out_stats.dtype not in (torch.int64, torch.uint64)
            or out_stats.ndim != 1
            or not out_stats.is_contiguous()
            or out_stats.size(0) != 2
        ):
            raise ValueError(
                f"{op}: out_stats must be a contiguous 1D CUDA int64/uint64 [2] tensor on {dev}"
            )
        stats_arg = out_stats.view(torch.int64) if out_stats.dtype == torch.uint64 else out_stats
        has_stats = 1
        outputs.append(out_stats)
    else:
        stats_arg = get_typed_workspace("hisparse_dummy_i64_stats", 2, torch.int64, dev)
        has_stats = 0

    _check_non_overlapping(op, outputs, inputs)

    fn = require_aot_kernel(op, _EMPTY_KEY, device_index=dev.index)
    if num_tokens == 0:
        return out_phys_buf, out_vc_buf, out_mh_buf, out_mg_buf, out_mc_buf

    fn(
        logical_topk,
        req_slots,
        host_block_table,
        hot_block_table,
        device_global_indices,
        lru_slots,
        tail_min_arg,
        tail_blk_arg,
        res_bt_arg,
        vt_arg,
        out_phys_buf,
        out_vc_buf,
        out_mh_buf,
        out_mg_buf,
        out_mc_buf,
        stats_arg,
        bs,
        h_rows,
        stride_rows,
        eff_max_union,
        has_tail,
        has_resident,
        has_vt,
        has_stats,
    )
    return out_phys_buf, out_vc_buf, out_mh_buf, out_mg_buf, out_mc_buf


def hisparse_gather_compact(
    host_cache: torch.Tensor,
    gpu_cache: torch.Tensor,
    miss_host_rows: torch.Tensor,
    miss_gpu_rows: torch.Tensor,
    miss_counts: torch.Tensor,
    *,
    block_size: int,
    gpu_block_stride_bytes: Optional[int] = None,
) -> None:
    """Gather compact missed KV rows from pinned & mapped CPU DRAM into GPU hot cache via UVA."""
    op = "hisparse_gather_compact"
    host_u8, _, row_bytes = _as_u8_host_2d(op, host_cache)

    if not isinstance(gpu_cache, torch.Tensor) or not gpu_cache.is_cuda:
        raise ValueError(f"{op}: gpu_cache must be a CUDA tensor")
    dev = gpu_cache.device
    if gpu_cache.ndim != 3 or gpu_cache.stride(2) != 1:
        raise ValueError(
            f"{op}: gpu_cache must be 3D [gpu_num_blocks, block_size, row_width] with stride(2)==1"
        )
    bs = _check_int(op, "block_size", block_size, 1, _INT32_MAX)
    gpu_u8 = gpu_cache if gpu_cache.dtype == torch.uint8 else gpu_cache.view(torch.uint8)
    if gpu_u8.size(1) != bs or gpu_u8.size(2) != row_bytes:
        raise ValueError(
            f"{op}: gpu_cache byte shape {tuple(gpu_u8.shape)} must match "
            f"[num_blocks, block_size={bs}, row_bytes={row_bytes}]"
        )
    if gpu_u8.stride(1) != row_bytes:
        raise ValueError(
            f"{op}: gpu_cache rows within a block must be contiguous (stride(1)={gpu_u8.stride(1)} != {row_bytes})"
        )
    min_blk_bytes = bs * row_bytes
    eff_stride = (
        int(gpu_u8.stride(0))
        if gpu_block_stride_bytes is None
        else _check_int(op, "gpu_block_stride_bytes", gpu_block_stride_bytes, min_blk_bytes, (1 << 62))
    )
    if eff_stride < min_blk_bytes or (eff_stride & 15) != 0:
        raise ValueError(
            f"{op}: gpu_block_stride_bytes ({eff_stride}) must be >= {min_blk_bytes} and 16-byte aligned"
        )
    if gpu_u8.size(0) > 0 and (gpu_u8.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: gpu_cache data_ptr must be 16-byte aligned")

    miss_host_rows = _check_cuda_2d_i32(op, "miss_host_rows", miss_host_rows, dev)
    num_rows, top_k = int(miss_host_rows.size(0)), int(miss_host_rows.size(1))
    if num_rows > _INT32_MAX or top_k > _INT32_MAX:
        raise ValueError(f"{op}: miss_host_rows shape ({num_rows}, {top_k}) exceeds int32 limit")
    miss_gpu_rows = _check_cuda_2d_i32(
        op, "miss_gpu_rows", miss_gpu_rows, dev, rows=num_rows, cols=top_k
    )
    miss_counts = _check_cuda_1d_contig(
        op, "miss_counts", miss_counts, dev, torch.int32, length=num_rows
    )

    fn = require_aot_kernel(op, _EMPTY_KEY, device_index=dev.index)
    fn(host_u8, gpu_u8, miss_host_rows, miss_gpu_rows, miss_counts, bs, eff_stride)


def hisparse_gather_plan(
    host_cache: torch.Tensor,
    staged_gpu_cache: torch.Tensor,
    miss_mask: torch.Tensor,
    host_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    gpu_block_stride_bytes: Optional[int] = None,
) -> None:
    """Gather masked host KV rows (`miss_mask != 0`) into 2D or 3D staged GPU cache via UVA."""
    op = "hisparse_gather_plan"
    host_u8, _, row_bytes = _as_u8_host_2d(op, host_cache)

    if not isinstance(staged_gpu_cache, torch.Tensor) or not staged_gpu_cache.is_cuda:
        raise ValueError(f"{op}: staged_gpu_cache must be a CUDA tensor")
    dev = staged_gpu_cache.device
    if staged_gpu_cache.ndim not in (2, 3) or staged_gpu_cache.stride(-1) != 1:
        raise ValueError(
            f"{op}: staged_gpu_cache must be 2D [rows, row_width] or 3D [blocks, bs, row_width] "
            f"with stride(-1)==1"
        )
    gpu_u8 = (
        staged_gpu_cache
        if staged_gpu_cache.dtype == torch.uint8
        else staged_gpu_cache.view(torch.uint8)
    )

    if gpu_u8.ndim == 2:
        if gpu_u8.size(1) != row_bytes:
            raise ValueError(
                f"{op}: staged_gpu_cache row_bytes ({gpu_u8.size(1)}) != host row_bytes ({row_bytes})"
            )
        eff_bs = 1 if block_size is None else _check_int(op, "block_size", block_size, 1, _INT32_MAX)
        default_stride = int(gpu_u8.stride(0)) * eff_bs
        if eff_bs > 1 and gpu_u8.stride(0) != row_bytes and gpu_block_stride_bytes is None:
            raise ValueError(
                f"{op}: strided 2D staged_gpu_cache with block_size={eff_bs} requires explicit gpu_block_stride_bytes"
            )
        eff_stride = (
            default_stride
            if gpu_block_stride_bytes is None
            else _check_int(op, "gpu_block_stride_bytes", gpu_block_stride_bytes, eff_bs * row_bytes, (1 << 62))
        )
    else:
        bs_dim = int(gpu_u8.size(1))
        if bs_dim < 1 or bs_dim > _INT32_MAX:
            raise ValueError(f"{op}: invalid 3D staged_gpu_cache block_size dim {bs_dim}")
        if block_size is not None:
            eff_bs = _check_int(op, "block_size", block_size, 1, _INT32_MAX)
            if eff_bs != bs_dim:
                raise ValueError(
                    f"{op}: block_size ({eff_bs}) does not match staged_gpu_cache.size(1) ({bs_dim})"
                )
        else:
            eff_bs = bs_dim
        if gpu_u8.size(2) != row_bytes:
            raise ValueError(
                f"{op}: staged_gpu_cache row_bytes ({gpu_u8.size(2)}) != host row_bytes ({row_bytes})"
            )
        if gpu_u8.stride(1) != row_bytes:
            raise ValueError(f"{op}: staged_gpu_cache rows within a block must be contiguous")
        eff_stride = (
            int(gpu_u8.stride(0))
            if gpu_block_stride_bytes is None
            else _check_int(op, "gpu_block_stride_bytes", gpu_block_stride_bytes, eff_bs * row_bytes, (1 << 62))
        )

    if eff_stride < eff_bs * row_bytes or (eff_stride & 15) != 0:
        raise ValueError(
            f"{op}: gpu_block_stride_bytes ({eff_stride}) must be >= {eff_bs * row_bytes} and 16-byte aligned"
        )
    if gpu_u8.numel() > 0 and (gpu_u8.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: staged_gpu_cache data_ptr must be 16-byte aligned")

    host_rows = _check_cuda_2d_i32(op, "host_rows", host_rows, dev)
    num_rows, top_k = int(host_rows.size(0)), int(host_rows.size(1))
    if num_rows > _INT32_MAX or top_k > _INT32_MAX:
        raise ValueError(f"{op}: host_rows shape ({num_rows}, {top_k}) exceeds int32 limit")
    dst_rows = _check_cuda_2d_i32(op, "dst_rows", dst_rows, dev, rows=num_rows, cols=top_k)

    if (
        not isinstance(miss_mask, torch.Tensor)
        or not miss_mask.is_cuda
        or miss_mask.device != dev
        or miss_mask.dtype not in (torch.uint8, torch.bool, torch.int32)
        or miss_mask.ndim != 2
        or miss_mask.shape != (num_rows, top_k)
        or miss_mask.stride(0) < 0
        or (top_k > 1 and miss_mask.stride(1) != 1)
    ):
        raise ValueError(
            f"{op}: miss_mask must be row-major 2D CUDA uint8/bool/int32 ({num_rows}, {top_k}) on {dev}"
        )
    mask_arg = miss_mask.view(torch.uint8) if miss_mask.dtype == torch.bool else miss_mask

    fn = require_aot_kernel(op, _EMPTY_KEY, device_index=dev.index)
    fn(host_u8, gpu_u8, mask_arg, host_rows, dst_rows, eff_bs, eff_stride)


def hisparse_invalidate_written_slots(
    dgi_ptrs: torch.Tensor,
    written_host_slots: torch.Tensor,
    *,
    dgi_numel: int,
    valid_written: Optional[torch.Tensor] = None,
) -> None:
    """Invalidate any hot-cache entries matching rewritten `written_host_slots` across `G` groups."""
    op = "hisparse_invalidate_written_slots"
    if not isinstance(dgi_ptrs, torch.Tensor) or not dgi_ptrs.is_cuda:
        raise ValueError(f"{op}: dgi_ptrs must be a contiguous 1D CUDA int64 tensor")
    dev = dgi_ptrs.device
    dgi_ptrs = _check_cuda_1d_contig(op, "dgi_ptrs", dgi_ptrs, dev, torch.int64)
    written_host_slots = _check_cuda_1d_contig(
        op, "written_host_slots", written_host_slots, dev, torch.int32
    )
    if dgi_ptrs.size(0) > _INT32_MAX or written_host_slots.size(0) > _INT32_MAX:
        raise ValueError(f"{op}: dgi_ptrs/written_host_slots length exceeds int32 limit")
    numel = _check_int(op, "dgi_numel", dgi_numel, 0, (1 << 62))

    if valid_written is not None:
        vw_arg = _check_cuda_1d_contig(
            op, "valid_written", valid_written, dev, torch.int32, length=1
        )
        has_vw = 1
    else:
        vw_arg = get_typed_workspace("hisparse_dummy_valid_written", 1, torch.int32, dev)
        has_vw = 0

    fn = require_aot_kernel(op, _EMPTY_KEY, device_index=dev.index)
    if dgi_ptrs.size(0) == 0 or written_host_slots.size(0) == 0 or numel == 0:
        return

    fn(dgi_ptrs, written_host_slots, vw_arg, numel, has_vw)
