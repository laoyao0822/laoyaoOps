"""Public Blackwell SM100/SM103 Native Joint MXFP8 AllGather API (`lamport_all_gather_mxfp8`).

Gathers quantized FP8 E4M3FN activations `[P, K]` and linear UE8M0 scales `[P, K // 32]`
jointly in a single MNNVL launch over the existing `LamportCommBuffer`, with optional
in-place Blackwell `SWIZZLE_32_4_4` scale writeback (padding bytes zeroed in-kernel) and
optional fused `dst_row_indices` Direct-Scatter (global `[W*P]` or per-rank local `[P]`).

Freely interleaves with `lamport_all_gather`, `lamport_reduce_scatter`, and
`gemm_reduce_scatter` on the same `LamportCommBuffer` (including inside CUDA Graphs).
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.comm import (
    LamportCommBuffer,
    _get_empty_i32,
    _validate_barrier_slot,
    _validate_dst_row_indices,
    _validate_max_ctas,
)
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = ["lamport_all_gather_mxfp8"]

_INT32_MAX = (1 << 31) - 1
_AG_MXFP8_KEY: StaticKey = canonicalize_key()
_AOT_FN_CACHE: dict[int, Any] = register_kernel_cache({})

_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)
_SF_DTYPES: tuple[torch.dtype, ...] = (
    (torch.uint8, _E8M0_DTYPE) if _E8M0_DTYPE is not None else (torch.uint8,)
)


def _get_aot_fn(device_index: int) -> Any:
    fn = _AOT_FN_CACHE.get(device_index)
    if fn is None:
        fn = require_aot_kernel("lamport_all_gather_mxfp8", _AG_MXFP8_KEY, device_index=device_index)
        _AOT_FN_CACHE[device_index] = fn
    return fn


def lamport_all_gather_mxfp8(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    comm_buf: LamportCommBuffer,
    *,
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
    dst_row_indices: Optional[torch.Tensor] = None,
    out_q_mc_ptr: Optional[int] = None,
    out_sf_mc_ptr: Optional[int] = None,
    max_ctas: Optional[int] = None,
    barrier_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native joint MNNVL Lamport AllGather for OCP MXFP8 (`x_q` + linear `x_sf`).

    Supports three converged execution regimes over `comm_buf`:
    - **Path A (`out_q_mc_ptr` & `out_sf_mc_ptr` set)**: 1-pass zero-entry-barrier
      256-bit `STG.E.NA.EFL2.256` NVSwitch multicast directly into the caller's symmetric
      `out_q` & `out_sf` (with 256-bit 128-row `SWIZZLE_32_4_4` tiles, zero index comm
      even for per-rank local `(P,)` scatter, rank-0 multicast padding zeroing, and a
      single fused NVSwitch exit barrier). Compatible with both `num_stages=2` and `3`.
    - **Path B Direct (`out_q_mc_ptr is None`, `<= stage_bytes`, `num_stages == 3`)**:
      Concurrency-friendly multi-pack grid-stride 3-stage lock-free Lamport multicast
      with 256-bit `Q` transfers, coalesced `SWIZZLE_32_4_4` scale writeback, and fused
      local-index exchange.
    - **Path B Large (`out_q_mc_ptr is None`, `> stage_bytes`, `num_stages == 3`)**:
      Single-launch L2-resident 1-Hop Latin-Square TMA (`mc_base != 0`) or 2-Lane Ring.

    Args:
        x_q: Contiguous 2D CUDA `torch.float8_e4m3fn` tensor of shape `[P, K]` with
            `K > 0`, `K % 32 == 0`, 16-byte aligned when `P > 0`.
        x_sf: Contiguous 2D CUDA `torch.uint8` (or `torch.float8_e8m0fnu`) linear scale
            tensor of shape `[P, K // 32]`.
        comm_buf: Reusable `LamportCommBuffer` (`world_size in {2, 4, 6, 8}`); freely
            interleaves with `lamport_all_gather`, `lamport_reduce_scatter`, and
            `gemm_reduce_scatter`.
        swizzled: If `True` (default), writes `out_sf` directly in Blackwell `SWIZZLE_32_4_4`
            shape `(ceil(W*P/128)*128, ceil(G/4)*4)` with all padding bytes zeroed in-kernel.
            If `False`, writes linear `[W*P, G]` scales.
        out_q: Optional pre-allocated contiguous `torch.float8_e4m3fn` tensor `[W*P, K]`,
            16-byte aligned when `P > 0` (required when `out_q_mc_ptr` is set).
        out_sf: Optional pre-allocated contiguous `torch.uint8` (or `torch.float8_e8m0fnu`)
            scale tensor: for `swizzled=True`, shape `(padded_m, padded_g)` or
            `(padded_m * padded_g,)` (16-byte aligned when `P > 0`); for `swizzled=False`,
            shape `(W*P, K // 32)` (required when `out_sf_mc_ptr` is set).
        dst_row_indices: Optional fused Direct-Scatter row map (`int32` or `int64` contiguous
            CUDA tensor on `x_q.device`) applied consistently to BOTH `out_q` and `out_sf`:
            - Global map of shape `(W * P,)` or `(W, P)`: `dst_row = dst_row_indices[src * P + r]`.
            - Per-rank local map of shape `(P,)`: zero index comm in Path A; fused in Path B.
        out_q_mc_ptr: Optional positive 16-byte aligned NVSwitch multicast address of `out_q`.
            Must be provided together with `out_sf_mc_ptr`.
        out_sf_mc_ptr: Optional positive 16-byte aligned NVSwitch multicast address of `out_sf`.
            Must be provided together with `out_q_mc_ptr`.
        max_ctas: Optional positive int capping launched CTAs (e.g. `24` or `32` to reserve
            SMs for a concurrent compute stream; must match across all ranks in `comm_buf`).
            `None` uses the regime default.
        barrier_slot: Isolated NVSwitch exit barrier slot in `[0, 7]` for Path A Direct MC
            (`out_q_mc_ptr`/`out_sf_mc_ptr` set), enabling concurrent multi-stream Direct MC
            collectives on the same `comm_buf` without barrier cross-talk (default `0`).

    Returns:
        `(out_q, out_sf)`.
    """
    op_name = "lamport_all_gather_mxfp8"
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    if comm_buf.num_stages not in (2, 3):
        raise ValueError(f"{op_name}: unsupported comm_buf.num_stages={comm_buf.num_stages}")
    if not isinstance(swizzled, bool):
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    max_ctas_i = _validate_max_ctas(op_name, max_ctas)
    barrier_slot_i = _validate_barrier_slot(op_name, barrier_slot)

    use_direct_mc = (out_q_mc_ptr is not None) or (out_sf_mc_ptr is not None)
    if use_direct_mc:
        if out_q_mc_ptr is None or out_sf_mc_ptr is None:
            raise ValueError(
                f"{op_name}: out_q_mc_ptr and out_sf_mc_ptr must both be provided or both be None"
            )
        for name, ptr in (("out_q_mc_ptr", out_q_mc_ptr), ("out_sf_mc_ptr", out_sf_mc_ptr)):
            if isinstance(ptr, bool) or not isinstance(ptr, int) or ptr <= 0 or (ptr & 15) != 0:
                raise ValueError(
                    f"{op_name}: {name} must be a positive 16-byte aligned int, got {ptr!r}"
                )
        if out_q is None or out_sf is None:
            raise ValueError(
                f"{op_name}: out_q and out_sf must both be provided when out_q_mc_ptr/out_sf_mc_ptr are set"
            )
        if comm_buf.mc_base == 0:
            raise ValueError(
                f"{op_name}: out_q_mc_ptr/out_sf_mc_ptr require NVSwitch multicast comm_buf (mc_base != 0)"
            )
    elif comm_buf.num_stages != 3:
        raise ValueError(
            f"{op_name}: requires comm_buf.num_stages == 3 when out_q_mc_ptr is None "
            f"(got num_stages={comm_buf.num_stages})"
        )

    dev = comm_buf.device
    world_size = comm_buf.world_size

    if not isinstance(x_q, torch.Tensor) or not x_q.is_cuda or x_q.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{op_name}: x_q must be a CUDA float8_e4m3fn tensor")
    if x_q.device != dev:
        raise ValueError(f"{op_name}: x_q device {x_q.device} != comm_buf.device {dev}")
    if x_q.ndim != 2 or not x_q.is_contiguous():
        raise ValueError(
            f"{op_name}: x_q must be contiguous 2D [P, K], "
            f"got shape={tuple(x_q.shape)}, contiguous={x_q.is_contiguous()}"
        )

    p, k = x_q.shape
    if k <= 0 or (k & 31) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"{op_name}: K must be a multiple of 32 in [32, {_INT32_MAX}], got K={k}"
        )
    m_total = world_size * p
    if m_total > _INT32_MAX:
        raise ValueError(f"{op_name}: total rows W*P ({m_total}) exceeds {_INT32_MAX}")
    g = k >> 5

    if not isinstance(x_sf, torch.Tensor) or not x_sf.is_cuda or x_sf.dtype not in _SF_DTYPES:
        raise ValueError(
            f"{op_name}: x_sf must be a CUDA uint8 or float8_e8m0fnu tensor, "
            f"got {getattr(x_sf, 'dtype', type(x_sf).__name__)}"
        )
    if x_sf.device != dev:
        raise ValueError(f"{op_name}: x_sf device {x_sf.device} != comm_buf.device {dev}")
    if x_sf.shape != (p, g) or not x_sf.is_contiguous():
        raise ValueError(
            f"{op_name}: x_sf must be contiguous 2D of shape ({p}, {g}), "
            f"got shape={tuple(x_sf.shape)}, contiguous={x_sf.is_contiguous()}"
        )
    if p > 0 and (x_q.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: x_q data_ptr must be 16-byte aligned")

    out_q_shape = (m_total, k)
    if out_q is None:
        out_q_buf = torch.empty(out_q_shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            not isinstance(out_q, torch.Tensor)
            or not out_q.is_cuda
            or out_q.device != dev
            or out_q.dtype != torch.float8_e4m3fn
            or out_q.shape != out_q_shape
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape {out_q_shape} "
                f"on {dev}"
            )
        if p > 0 and (out_q.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: out_q data_ptr must be 16-byte aligned")
        out_q_buf = out_q

    if swizzled:
        padded_m, padded_g = mxfp8_swizzled_scale_shape(m_total, k)
        expected_numel = padded_m * padded_g
        if out_sf is None:
            out_sf_buf = torch.empty((padded_m, padded_g), dtype=x_sf.dtype, device=dev)
        else:
            if (
                not isinstance(out_sf, torch.Tensor)
                or not out_sf.is_cuda
                or out_sf.device != dev
                or out_sf.dtype not in _SF_DTYPES
                or not out_sf.is_contiguous()
                or (out_sf.shape != (padded_m, padded_g) and out_sf.shape != (expected_numel,))
            ):
                raise ValueError(
                    f"{op_name} (swizzled=True): out_sf must be contiguous CUDA uint8/float8_e8m0fnu "
                    f"of shape ({padded_m}, {padded_g}) or ({expected_numel},) on {dev}"
                )
            out_sf_buf = out_sf
        if p > 0 and (out_sf_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name} (swizzled=True): out_sf data_ptr must be 16-byte aligned")
    else:
        sf_shape = (m_total, g)
        if out_sf is None:
            out_sf_buf = torch.empty(sf_shape, dtype=x_sf.dtype, device=dev)
        else:
            if (
                not isinstance(out_sf, torch.Tensor)
                or not out_sf.is_cuda
                or out_sf.device != dev
                or out_sf.dtype not in _SF_DTYPES
                or out_sf.shape != sf_shape
                or not out_sf.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_sf must be contiguous CUDA uint8/float8_e8m0fnu "
                    f"of shape {sf_shape} on {dev}"
                )
            out_sf_buf = out_sf

    idx_mode = (
        0
        if dst_row_indices is None
        else _validate_dst_row_indices(
            op_name, dst_row_indices, dev, world_size, p, (out_q_buf, out_sf_buf)
        )
    )

    if not use_direct_mc:
        min_stage_bytes = world_size * (k + ((g + 15) // 16) * 16 + (16 if idx_mode == 2 else 0))
        if p > 0 and comm_buf.stage_bytes < min_stage_bytes:
            raise ValueError(
                f"{op_name}: comm_buf.stage_bytes ({comm_buf.stage_bytes}) too small for "
                f"world_size={world_size}, K={k} (need stage_bytes >= {min_stage_bytes})"
            )

    fn = _get_aot_fn(dev.index)
    if p == 0:
        return out_q_buf, out_sf_buf

    empty_i32 = _get_empty_i32(dev)
    if idx_mode == 0:
        idx_tensor = empty_i32
        idx_ws = empty_i32
    elif idx_mode == 1 or use_direct_mc:
        idx_tensor = dst_row_indices
        idx_ws = empty_i32
    else:
        idx_tensor = dst_row_indices
        idx_ws = torch.empty((m_total,), dtype=torch.int32, device=dev)

    x_sf_u8 = x_sf if x_sf.dtype == torch.uint8 else x_sf.view(torch.uint8)
    out_sf_u8 = out_sf_buf if out_sf_buf.dtype == torch.uint8 else out_sf_buf.view(torch.uint8)
    out_sf_arg = out_sf_u8 if out_sf_u8.ndim == 1 else out_sf_u8.view(-1)

    fn(
        x_q.view(torch.uint8),
        x_sf_u8,
        out_q_buf.view(torch.uint8),
        out_sf_arg,
        comm_buf.peer_ptrs_cpu,
        comm_buf.epochs,
        idx_tensor,
        idx_ws,
        1 if swizzled else 0,
        idx_mode,
        comm_buf.mc_base,
        comm_buf.rank,
        world_size,
        comm_buf.stage_bytes,
        0 if out_q_mc_ptr is None else out_q_mc_ptr,
        0 if out_sf_mc_ptr is None else out_sf_mc_ptr,
        comm_buf.num_stages,
        max_ctas_i,
        barrier_slot_i,
    )
    return out_q_buf, out_sf_buf
