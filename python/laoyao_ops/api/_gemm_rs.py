"""Public Blackwell SM100/SM103 Fused GEMM + ReduceScatter API (`gemm_reduce_scatter`).

Fuses `a @ b.T` (BF16 inputs, FP32 accumulation) directly into NVSwitch `multimem.ld_reduce`
(or P2P when `mc_base == 0`) ReduceScatter over the existing `LamportCommBuffer`, eliminating
the `[W*P, N]` local HBM materialization and overlapping SM103 `tcgen05` compute with
cross-rank FP32 reduction. Freely interleaves with `lamport_all_gather` and
`lamport_reduce_scatter` on the same `LamportCommBuffer` (including inside CUDA Graphs).
"""

from __future__ import annotations

from typing import Any, Optional
import weakref

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.comm import LamportCommBuffer

__all__ = ["gemm_reduce_scatter"]

_INT32_MAX = (1 << 31) - 1
_GEMM_RS_KEY: StaticKey = canonicalize_key(dtype="bf16")
_AOT_FN_CACHE: dict[int, Any] = register_kernel_cache({})
_STATE_CACHE: dict[int, torch.Tensor] = {}
_LOCAL_STATE_WORDS = 128


def _get_aot_fn(device_index: int) -> Any:
    fn = _AOT_FN_CACHE.get(device_index)
    if fn is None:
        fn = require_aot_kernel("gemm_reduce_scatter", _GEMM_RS_KEY, device_index=device_index)
        _AOT_FN_CACHE[device_index] = fn
    return fn


def _get_local_state(comm_buf: LamportCommBuffer) -> torch.Tensor:
    key = id(comm_buf)
    state = _STATE_CACHE.get(key)
    if state is not None:
        return state
    dev = comm_buf.device
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gemm_reduce_scatter: local state for comm_buf is not initialized; "
                "run one eager warmup call with this LamportCommBuffer before CUDA Graph capture"
            )
        state = torch.zeros((_LOCAL_STATE_WORDS,), dtype=torch.int32, device=dev)
        torch.cuda.current_stream(dev).synchronize()
    _STATE_CACHE[key] = state
    weakref.finalize(comm_buf, _STATE_CACHE.pop, key, None)
    return state


def _check_2d_tensor(
    op_name: str, name: str, t: object, expected_dtype: torch.dtype, dev: torch.device
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != expected_dtype:
        dtype_name = str(expected_dtype).removeprefix("torch.")
        raise ValueError(f"{op_name}: {name} must be a CUDA {dtype_name} tensor")
    if t.device != dev:
        raise ValueError(f"{op_name}: {name} device {t.device} != comm_buf.device {dev}")
    if t.ndim != 2 or not t.is_contiguous():
        raise ValueError(
            f"{op_name}: {name} must be contiguous 2D, "
            f"got shape={tuple(t.shape)}, contiguous={t.is_contiguous()}"
        )
    if t.numel() > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: {name} data_ptr must be 16-byte aligned")
    return t


def gemm_reduce_scatter(
    a: torch.Tensor,
    b: torch.Tensor,
    comm_buf: LamportCommBuffer,
    *,
    out: Optional[torch.Tensor] = None,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Fused SM100/SM103 BF16 GEMM + MNNVL ReduceScatter(SUM) over `LamportCommBuffer`.

    Computes on rank `r`:
        `out_r = sum_{src=0..W-1} (a_src[r*P : (r+1)*P, :] @ b_src.T)`
    with FP32 accumulation in both `tcgen05` GEMM and NVSwitch `multimem.ld_reduce`
    (or P2P when `comm_buf.mc_base == 0`), rounded to BF16.

    Args:
        a: Contiguous 2D CUDA BF16 tensor of shape `[W * P, K]` (packed by destination rank
            block: slice `r` is `a[r*P : (r+1)*P, :]`), 16-byte aligned, `K >= 16, K % 16 == 0`.
        b: Contiguous 2D CUDA BF16 weight matrix of shape `[N, K]`, 16-byte aligned,
            `N >= 16, N % 16 == 0`.
        comm_buf: Existing `LamportCommBuffer` (`world_size in {2, 4, 6, 8}`); freely
            interleaves with `lamport_all_gather` and `lamport_reduce_scatter`.
        out: Optional contiguous 2D CUDA BF16 output tensor of shape `[P, N]`, 16-byte aligned.
        max_ctas: Optional cap on launched CTAs (e.g. `112` to reserve SMs for a concurrent
            stream); `None` uses the full device SM count.

    Returns:
        Output BF16 tensor of shape `[P, N]`.
    """
    op_name = "gemm_reduce_scatter"
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    if comm_buf.num_stages not in (2, 3):
        raise ValueError(f"{op_name}: unsupported comm_buf.num_stages={comm_buf.num_stages}")
    if comm_buf.num_stages == 2 and comm_buf.mc_base == 0:
        raise ValueError(
            f"{op_name}: comm_buf with num_stages=2 (MC-only mode) requires mc_base != 0"
        )
    if max_ctas is not None:
        if isinstance(max_ctas, bool) or not isinstance(max_ctas, int) or max_ctas < 1:
            raise ValueError(f"{op_name}: max_ctas must be a positive int, got {max_ctas!r}")

    dev = comm_buf.device
    world_size = comm_buf.world_size

    a = _check_2d_tensor(op_name, "a", a, torch.bfloat16, dev)
    b = _check_2d_tensor(op_name, "b", b, torch.bfloat16, dev)

    m_total, k = a.shape
    n, kb = b.shape
    if (m_total % world_size) != 0:
        raise ValueError(
            f"{op_name}: a.shape[0] ({m_total}) must be divisible by world_size ({world_size})"
        )
    if kb != k:
        raise ValueError(
            f"{op_name}: K mismatch between a={tuple(a.shape)} and b={tuple(b.shape)}"
        )
    if k < 16 or (k % 16) != 0 or k > _INT32_MAX:
        raise ValueError(f"{op_name}: K must be a multiple of 16 in [16, {_INT32_MAX}], got {k}")
    if n < 16 or (n % 16) != 0 or n > _INT32_MAX:
        raise ValueError(f"{op_name}: N must be a multiple of 16 in [16, {_INT32_MAX}], got {n}")
    if m_total > _INT32_MAX:
        raise ValueError(f"{op_name}: a.shape[0] ({m_total}) exceeds {_INT32_MAX}")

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

    stage_even = ((comm_buf.stage_bytes // 16) & 1) == 0
    min_row_slice = ((n * 2 + 255) // 256) * 256
    min_req_bytes = (
        world_size * n * 2
        if (comm_buf.mc_base != 0 and stage_even)
        else (world_size - 1) * min_row_slice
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
        a,
        b,
        out_buf,
        comm_buf.peer_ptrs_cpu,
        comm_buf.epochs,
        local_ws,
        comm_buf.mc_base,
        comm_buf.rank,
        world_size,
        comm_buf.stage_bytes,
        0 if max_ctas is None else max_ctas,
        comm_buf.num_stages,
    )
    return out_buf
