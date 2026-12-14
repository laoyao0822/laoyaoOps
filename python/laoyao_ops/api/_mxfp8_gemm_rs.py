"""Public Blackwell SM100/SM103 Fused MXFP8 GEMM + ReduceScatter API (`mxfp8_gemm_reduce_scatter`).

Fuses block-scaled MXFP8 (`float8_e4m3fn` + UE8M0 `SWIZZLE_32_4_4` scale factors, group size 32)
`a_q @ b_q.T` with FP32 accumulation directly into Direct 3-Stage Lamport NVLink P2P push or
NVSwitch `multimem.ld_reduce` (or P2P when `comm_buf.mc_base == 0`) ReduceScatter over the
existing `LamportCommBuffer`, eliminating the `[W*P, N]` local HBM materialization and overlapping
SM103 `tcgen05` block-scaled MMA compute with cross-rank FP32 reduction. Freely interleaves with
`lamport_all_gather`, `lamport_reduce_scatter`, and BF16 `gemm_reduce_scatter` on the same
`LamportCommBuffer` (including inside CUDA Graphs).
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api._gemm_rs import _check_2d_tensor, _get_local_state
from laoyao_ops.api.comm import LamportCommBuffer, _buffers_overlap
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = ["mxfp8_gemm_reduce_scatter"]

_INT32_MAX = (1 << 31) - 1
_MXFP8_GEMM_RS_KEY: StaticKey = canonicalize_key(dtype="mxfp8")
_AOT_FN_CACHE: dict[int, Any] = {}

_SF_DTYPES: frozenset[torch.dtype] = frozenset(
    dt for dt in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if dt is not None
)


def _get_aot_fn(device_index: int) -> Any:
    fn = _AOT_FN_CACHE.get(device_index)
    if fn is None:
        fn = require_aot_kernel(
            "mxfp8_gemm_reduce_scatter", _MXFP8_GEMM_RS_KEY, device_index=device_index
        )
        _AOT_FN_CACHE[device_index] = fn
    return fn


def _check_sf_tensor(
    op_name: str, name: str, t: object, rows: int, k: int, dev: torch.device
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype not in _SF_DTYPES:
        raise ValueError(f"{op_name}: {name} must be a CUDA uint8 or float8_e8m0fnu tensor")
    if t.device != dev:
        raise ValueError(f"{op_name}: {name} device {t.device} != comm_buf.device {dev}")
    if not t.is_contiguous():
        raise ValueError(f"{op_name}: {name} must be contiguous")
    padded_r, padded_g = mxfp8_swizzled_scale_shape(rows, k)
    expected_numel = padded_r * padded_g
    if t.shape != (padded_r, padded_g) and t.shape != (expected_numel,):
        raise ValueError(
            f"{op_name}: {name} must have SWIZZLE_32_4_4 shape ({padded_r}, {padded_g}) "
            f"or ({expected_numel},), got {tuple(t.shape)}"
        )
    if expected_numel > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: {name} data_ptr must be 16-byte aligned")
    return t


def mxfp8_gemm_reduce_scatter(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    comm_buf: LamportCommBuffer,
    *,
    out: Optional[torch.Tensor] = None,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Fused SM100/SM103 MXFP8 GEMM + MNNVL ReduceScatter(SUM) over `LamportCommBuffer`.

    Computes on rank `r`:
        `out_r = sum_{src=0..W-1} bf16(dequant(a_q_src, a_sf_src)[r*P : (r+1)*P] @ dequant(b_q_src, b_sf_src).T)`
    with FP32 accumulation in both `tcgen05` block-scaled MXFP8 MMA and cross-rank reduction,
    rounded to BF16.

    Args:
        a_q: Contiguous 2D CUDA `float8_e4m3fn` tensor of shape `[W * P, K]` (packed by destination
            rank block: slice `r` is `a_q[r*P : (r+1)*P, :]`), 16-byte aligned,
            `K >= 32, K % 32 == 0`.
        a_sf: Contiguous CUDA `uint8` or `float8_e8m0fnu` tensor in Blackwell `SWIZZLE_32_4_4`
            layout of shape `(ceil(W*P/128)*128, ceil((K//32)/4)*4)` or 1D flat, 16-byte aligned.
        b_q: Contiguous 2D CUDA `float8_e4m3fn` weight matrix of shape `[N, K]`, 16-byte aligned,
            `N >= 16, N % 16 == 0`.
        b_sf: Contiguous CUDA `uint8` or `float8_e8m0fnu` tensor in Blackwell `SWIZZLE_32_4_4`
            layout of shape `(ceil(N/128)*128, ceil((K//32)/4)*4)` or 1D flat, 16-byte aligned.
        comm_buf: Existing `LamportCommBuffer` (`world_size in {2, 4, 6, 8}`); freely interleaves
            with `lamport_all_gather`, `lamport_reduce_scatter`, and `gemm_reduce_scatter`.
        out: Optional contiguous 2D CUDA BF16 output tensor of shape `[P, N]`, 16-byte aligned.
        max_ctas: Optional cap on launched CTAs (e.g. `112` to reserve SMs for a concurrent
            stream); `None` uses the full device SM count.

    Returns:
        Output BF16 tensor of shape `[P, N]`.
    """
    op_name = "mxfp8_gemm_reduce_scatter"
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    if max_ctas is not None:
        if isinstance(max_ctas, bool) or not isinstance(max_ctas, int) or max_ctas < 1:
            raise ValueError(f"{op_name}: max_ctas must be a positive int, got {max_ctas!r}")

    dev = comm_buf.device
    world_size = comm_buf.world_size

    a_q = _check_2d_tensor(op_name, "a_q", a_q, torch.float8_e4m3fn, dev)
    b_q = _check_2d_tensor(op_name, "b_q", b_q, torch.float8_e4m3fn, dev)

    m_total, k = a_q.shape
    n, kb = b_q.shape
    if (m_total % world_size) != 0:
        raise ValueError(
            f"{op_name}: a_q.shape[0] ({m_total}) must be divisible by world_size ({world_size})"
        )
    if kb != k:
        raise ValueError(
            f"{op_name}: K mismatch between a_q={tuple(a_q.shape)} and b_q={tuple(b_q.shape)}"
        )
    if k < 32 or (k & 31) != 0 or k > _INT32_MAX:
        raise ValueError(f"{op_name}: K must be a multiple of 32 in [32, {_INT32_MAX}], got {k}")
    if n < 16 or (n & 15) != 0 or n > _INT32_MAX:
        raise ValueError(f"{op_name}: N must be a multiple of 16 in [16, {_INT32_MAX}], got {n}")
    if m_total > _INT32_MAX:
        raise ValueError(f"{op_name}: a_q.shape[0] ({m_total}) exceeds {_INT32_MAX}")

    a_sf = _check_sf_tensor(op_name, "a_sf", a_sf, m_total, k, dev)
    b_sf = _check_sf_tensor(op_name, "b_sf", b_sf, n, k, dev)

    p = m_total // world_size
    out_shape = (p, n)
    if out is None:
        out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    else:
        out_buf = _check_2d_tensor(op_name, "out", out, torch.bfloat16, dev)
        if out_buf.shape != out_shape:
            raise ValueError(
                f"{op_name}: out must be shape {out_shape}, got {tuple(out_buf.shape)}"
            )
        if (
            _buffers_overlap(out_buf, a_q)
            or _buffers_overlap(out_buf, a_sf)
            or _buffers_overlap(out_buf, b_q)
            or _buffers_overlap(out_buf, b_sf)
        ):
            raise ValueError(f"{op_name}: out must not overlap a_q, a_sf, b_q, or b_sf")

    num_stages = comm_buf.num_stages
    if num_stages not in (2, 3):
        raise ValueError(f"{op_name}: comm_buf.num_stages must be 2 or 3, got {num_stages}")
    if num_stages == 2 and comm_buf.mc_base == 0:
        raise ValueError(f"{op_name}: num_stages=2 (MC-only buffer) requires mc_base != 0")

    min_row_slice = ((n * 2 + 255) // 256) * 256
    min_req_bytes = (
        world_size * n * 2 if comm_buf.mc_base != 0 else (world_size - 1) * min_row_slice
    )
    if p > 0 and 2 * comm_buf.stage_bytes < min_req_bytes:
        raise ValueError(
            f"{op_name}: comm_buf.stage_bytes ({comm_buf.stage_bytes}) too small for "
            f"world_size={world_size}, N={n} (need 2*stage_bytes >= {min_req_bytes})"
        )

    fn = _get_aot_fn(dev.index)
    if p == 0:
        return out_buf

    local_ws = _get_local_state(comm_buf)
    fn(
        a_q,
        a_sf,
        b_q,
        b_sf,
        out_buf,
        comm_buf.peer_ptrs_cpu,
        comm_buf.epochs,
        local_ws,
        comm_buf.mc_base,
        comm_buf.rank,
        world_size,
        comm_buf.stage_bytes,
        0 if max_ctas is None else max_ctas,
        num_stages,
    )
    return out_buf
