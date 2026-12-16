"""Public APIs for DSA Top-K Selection, Fused MQA+Top-K Prefill, and Sparse MLA Index Remap.

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT `.so`
symbols via TVM-FFI with strict Fail-Fast contract checks, zero silent fallback, zero
runtime compiler dependency, zero host-device synchronization, and full CUDA Graph safety:

1. `dsa_topk_select`: NaN-safe deterministic per-row Top-K selection over FP32/BF16 logits
   (SM103 DSMEM cluster cooperative radix select for small-batch decode/verify + 1-CTA
   radix select for large-batch/prefill).
2. `dsa_fused_mqa_topk_prefill`: Single-launch fused FP8/MXFP4 `tcgen05` MQA indexer logits
   + exact Top-K prefill selection without materializing `[M, N]` logits in HBM.
3. `sparse_mla_index_remap`: PDL-enabled logical-to-physical paged KV block-table remap
   with optional deterministic order-preserving front compaction.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.mla_dsa.indexer.fused_mqa_topk_prefill import (
    dsa_fused_mqa_topk_prefill_workspace_bytes,
)

__all__ = [
    "dsa_topk_select",
    "dsa_fused_mqa_topk_prefill",
    "sparse_mla_index_remap",
]

_INT32_MAX: int = (1 << 31) - 1
_INDEXER_HEADS: int = 32

_TOPK_DTYPE_KEYS: dict[torch.dtype, StaticKey] = {
    torch.float32: canonicalize_key(dtype="fp32"),
    torch.bfloat16: canonicalize_key(dtype="bf16"),
}

_FUSED_FMT_KEYS: dict[KVCacheFormat, StaticKey] = {
    KVCacheFormat.FP8_E4M3: canonicalize_key(kv_format="fp8_e4m3"),
    KVCacheFormat.MXFP4: canonicalize_key(kv_format="mxfp4"),
}

_REMAP_KEY: StaticKey = canonicalize_key()

_SM_COUNT_CACHE: dict[int, int] = {}
_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _get_sm_count(dev_idx: Optional[int]) -> int:
    idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _check_int(op_name: str, name: str, val: object, *, lo: int = 1, hi: int = _INT32_MAX) -> int:
    if type(val) is not int or val < lo or val > hi:
        raise ValueError(f"{op_name}: {name} must be an int in [{lo}, {hi}], got {val!r}")
    return val


def _check_i32_1d(
    op_name: str, name: str, t: torch.Tensor, expected_len: int, dev: torch.device
) -> None:
    if (
        t.device != dev
        or t.dtype is not torch.int32
        or t.ndim != 1
        or t.shape[0] != expected_len
        or not t.is_contiguous()
    ):
        raise ValueError(f"{op_name}: {name} must be contiguous CUDA int32 [{expected_len}] on {dev}")


# ---------------------------------------------------------------------------
# 1. dsa_topk_select (P2-07a)
# ---------------------------------------------------------------------------


def dsa_topk_select(
    logits: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    row_ends: Optional[torch.Tensor] = None,
    *,
    seq_lens: Optional[torch.Tensor] = None,
    top_k: int = 2048,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """NaN-safe deterministic per-row Top-K selection over FP32 or BF16 logits."""
    op = "dsa_topk_select"
    if not logits.is_cuda:
        raise ValueError(f"{op}: logits must be a CUDA tensor")
    dtype_key = _TOPK_DTYPE_KEYS.get(logits.dtype)
    if dtype_key is None:
        raise ValueError(f"{op}: logits must be float32 or bfloat16, got {logits.dtype}")
    if logits.ndim != 2:
        raise ValueError(f"{op}: logits must be 2D [T, max_cols], got ndim={logits.ndim}")

    t_rows, max_cols = logits.shape
    if t_rows < 0 or t_rows > _INT32_MAX or max_cols < 0 or max_cols > _INT32_MAX:
        raise ValueError(f"{op}: invalid logits shape {(t_rows, max_cols)}")
    ls0, ls1 = logits.stride()
    if (max_cols > 1 and ls1 != 1) or ls0 < 0:
        raise ValueError(f"{op}: logits must have stride(1)==1 and stride(0)>=0, got {(ls0, ls1)}")
    k = _check_int(op, "top_k", top_k, lo=1, hi=_INT32_MAX)
    dev = logits.device

    if seq_lens is not None:
        if row_starts is not None or row_ends is not None:
            raise ValueError(f"{op}: specify either seq_lens or (row_starts, row_ends), not both")
        _check_i32_1d(op, "seq_lens", seq_lens, t_rows, dev)
        starts_arg = get_dummy_tensor(dev, torch.int32, (1,))
        ends_arg = seq_lens
        has_starts, has_ends = 0, 1
    else:
        if row_starts is not None:
            _check_i32_1d(op, "row_starts", row_starts, t_rows, dev)
            starts_arg, has_starts = row_starts, 1
        else:
            starts_arg, has_starts = get_dummy_tensor(dev, torch.int32, (1,)), 0
        if row_ends is not None:
            _check_i32_1d(op, "row_ends", row_ends, t_rows, dev)
            ends_arg, has_ends = row_ends, 1
        else:
            ends_arg, has_ends = get_dummy_tensor(dev, torch.int32, (1,)), 0

    if out is None:
        out_buf = torch.empty((t_rows, k), dtype=torch.int32, device=dev)
    else:
        if (
            out.device != dev
            or out.dtype is not torch.int32
            or out.ndim != 2
            or out.shape[0] != t_rows
            or out.shape[1] != k
            or (k > 1 and out.stride(1) != 1)
            or out.stride(0) < 0
            or (t_rows > 1 and out.stride(0) < k)
        ):
            raise ValueError(
                f"{op}: out must be row-major CUDA int32 ({t_rows}, {k}) with stride(1)==1 and non-overlapping rows on {dev}"
            )
        out_buf = out

    fn = _get_fn(op, dtype_key, dev.index)
    if t_rows == 0:
        return out_buf

    fn(logits, starts_arg, ends_arg, out_buf, k, has_starts, has_ends)
    return out_buf


# ---------------------------------------------------------------------------
# 2. dsa_fused_mqa_topk_prefill (P2-07b)
# ---------------------------------------------------------------------------


def dsa_fused_mqa_topk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    top_k: int = 2048,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch fused FP8 / MXFP4 SM103 `tcgen05` MQA logits + exact Top-K prefill."""
    op = "dsa_fused_mqa_topk_prefill"
    if kv_format is KVCacheFormat.FP8_E4M3 or kv_format is KVCacheFormat.MXFP4:
        fmt = kv_format
        fmt_key = _FUSED_FMT_KEYS[fmt]
    else:
        try:
            fmt = KVCacheFormat(kv_format)
        except ValueError as exc:
            raise ValueError(
                f"{op}: unsupported kv_format={kv_format!r}; expected 'fp8_e4m3' or 'mxfp4'"
            ) from exc
        fmt_key = _FUSED_FMT_KEYS.get(fmt)
        if fmt_key is None:
            raise ValueError(
                f"{op}: unsupported kv_format={fmt.value!r}; expected 'fp8_e4m3' or 'mxfp4'"
            )

    is_fp4 = fmt is KVCacheFormat.MXFP4
    expected_qk_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    expected_row_bytes = 64 if is_fp4 else 128

    if (
        not q.is_cuda
        or q.dtype is not expected_qk_dtype
        or q.ndim != 3
        or q.shape[1] != _INDEXER_HEADS
        or q.shape[2] != expected_row_bytes
        or not q.is_contiguous()
    ):
        raise ValueError(
            f"{op} ({fmt.value}): q must be contiguous CUDA {expected_qk_dtype} [M, {_INDEXER_HEADS}, {expected_row_bytes}]"
        )
    dev = q.device
    m = q.shape[0]
    if m < 0 or m > _INT32_MAX or (m * _INDEXER_HEADS) > _INT32_MAX:
        raise ValueError(f"{op}: invalid M={m}")

    if (
        k.device != dev
        or k.dtype is not expected_qk_dtype
        or k.ndim != 2
        or k.shape[1] != expected_row_bytes
        or not k.is_contiguous()
    ):
        raise ValueError(
            f"{op} ({fmt.value}): k must be contiguous CUDA {expected_qk_dtype} [N, {expected_row_bytes}] on {dev}"
        )
    n = k.shape[0]
    if n < 0 or n > _INT32_MAX:
        raise ValueError(f"{op}: invalid N={n}")

    if k_scales.device != dev or not k_scales.is_contiguous():
        raise ValueError(f"{op}: k_scales must be a contiguous CUDA tensor on {dev}")
    ks_dt = k_scales.dtype
    if is_fp4:
        if ks_dt is not torch.int32:
            raise ValueError(f"{op} (mxfp4): k_scales must be int32 UE8M0x4, got {ks_dt}")
    elif ks_dt is not torch.int32 and ks_dt is not torch.float32:
        raise ValueError(f"{op} (fp8_e4m3): k_scales must be int32 or float32, got {ks_dt}")
    if k_scales.ndim == 1 and k_scales.shape[0] == n:
        ks_1d = k_scales
    elif k_scales.ndim == 2 and k_scales.shape[0] == n and k_scales.shape[1] == 1:
        ks_1d = k_scales.view(n)
    else:
        raise ValueError(f"{op}: k_scales must have shape ({n},) or ({n}, 1), got {tuple(k_scales.shape)}")

    if is_fp4 and q_scales is None:
        raise ValueError(f"{op} (mxfp4): q_scales is required for MXFP4")
    if not is_fp4 and ks_dt is torch.float32 and q_scales is not None:
        raise ValueError(f"{op} (fp8_e4m3): q_scales must be None when k_scales is float32")

    if q_scales is not None:
        if q_scales.device != dev or q_scales.dtype is not torch.int32 or not q_scales.is_contiguous():
            raise ValueError(f"{op}: q_scales must be contiguous CUDA int32 on {dev}")
        if q_scales.ndim == 2 and q_scales.shape[0] == m and q_scales.shape[1] == _INDEXER_HEADS:
            qs_2d = q_scales
        elif (
            q_scales.ndim == 3
            and q_scales.shape[0] == m
            and q_scales.shape[1] == _INDEXER_HEADS
            and q_scales.shape[2] == 1
        ):
            qs_2d = q_scales.view(m, _INDEXER_HEADS)
        else:
            raise ValueError(
                f"{op}: q_scales must have shape ({m}, {_INDEXER_HEADS}) or ({m}, {_INDEXER_HEADS}, 1)"
            )
        has_q_scales = 1
    else:
        qs_2d = get_dummy_tensor(dev, torch.int32, (1, _INDEXER_HEADS))
        has_q_scales = 0

    if (
        weights.device != dev
        or weights.dtype is not torch.float32
        or weights.ndim != 2
        or weights.shape[0] != m
        or weights.shape[1] != _INDEXER_HEADS
        or not weights.is_contiguous()
    ):
        raise ValueError(f"{op}: weights must be contiguous CUDA float32 ({m}, {_INDEXER_HEADS}) on {dev}")

    _check_i32_1d(op, "cu_seqlen_ks", cu_seqlen_ks, m, dev)
    _check_i32_1d(op, "cu_seqlen_ke", cu_seqlen_ke, m, dev)
    tk = _check_int(op, "top_k", top_k, lo=1, hi=_INT32_MAX)

    if out is None:
        out_buf = torch.empty((m, tk), dtype=torch.int32, device=dev)
    else:
        if (
            out.device != dev
            or out.dtype is not torch.int32
            or out.ndim != 2
            or out.shape[0] != m
            or out.shape[1] != tk
            or not out.is_contiguous()
        ):
            raise ValueError(f"{op}: out must be contiguous CUDA int32 ({m}, {tk}) on {dev}")
        out_buf = out

    if m > 0 and n > 0 and ((q.data_ptr() | k.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: q and k must be 16-byte aligned")

    fn = _get_fn(op, fmt_key, dev.index)
    if m == 0:
        return out_buf

    ws_bytes = dsa_fused_mqa_topk_prefill_workspace_bytes(m, _get_sm_count(dev.index), n, tk)
    ws = get_workspace("dsa_fused_mqa_topk_prefill_cand", ws_bytes, dev, zero_init=False)

    q_u8 = q if is_fp4 else q.view(torch.uint8)
    k_u8 = k if is_fp4 else k.view(torch.uint8)

    fn(
        q_u8,
        k_u8,
        ks_1d,
        qs_2d,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out_buf,
        ws,
        tk,
        has_q_scales,
    )
    return out_buf


# ---------------------------------------------------------------------------
# 3. sparse_mla_index_remap (P2-08)
# ---------------------------------------------------------------------------


def sparse_mla_index_remap(
    req_ids: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    block_size: int = 64,
    block_stride_rows: Optional[int] = None,
    compact_to_front: bool = True,
    idx_mapping: Optional[torch.Tensor] = None,
    out_indices: Optional[torch.Tensor] = None,
    out_valid_counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap logical per-request Top-K token indices to physical paged KV cache rows."""
    op = "sparse_mla_index_remap"
    if not req_ids.is_cuda or req_ids.dtype is not torch.int32 or req_ids.ndim != 1 or not req_ids.is_contiguous():
        raise ValueError(f"{op}: req_ids must be contiguous 1D CUDA int32")
    dev = req_ids.device
    t_rows = req_ids.shape[0]
    if t_rows < 0 or t_rows > _INT32_MAX:
        raise ValueError(f"{op}: invalid T={t_rows}")

    if (
        block_table.device != dev
        or block_table.dtype is not torch.int32
        or block_table.ndim != 2
        or block_table.stride(0) < 0
        or block_table.stride(1) < 0
    ):
        raise ValueError(f"{op}: block_table must be 2D CUDA int32 with non-negative strides on {dev}")

    if (
        topk_indices.device != dev
        or topk_indices.dtype is not torch.int32
        or topk_indices.ndim != 2
        or topk_indices.shape[0] != t_rows
        or (topk_indices.shape[1] > 1 and topk_indices.stride(1) != 1)
        or topk_indices.stride(0) < 0
    ):
        raise ValueError(f"{op}: topk_indices must be 2D CUDA int32 [{t_rows}, K] with stride(1)==1 on {dev}")
    k_cols = topk_indices.shape[1]
    if k_cols < 0 or k_cols > _INT32_MAX:
        raise ValueError(f"{op}: invalid K={k_cols}")

    bs = _check_int(op, "block_size", block_size, lo=1, hi=_INT32_MAX)
    b_stride = bs if block_stride_rows is None else _check_int(op, "block_stride_rows", block_stride_rows, lo=1, hi=_INT32_MAX)
    if type(compact_to_front) is not bool:
        raise ValueError(f"{op}: compact_to_front must be a bool, got {compact_to_front!r}")

    if idx_mapping is not None:
        if (
            idx_mapping.device != dev
            or idx_mapping.dtype is not torch.int32
            or idx_mapping.ndim != 1
            or not idx_mapping.is_contiguous()
        ):
            raise ValueError(f"{op}: idx_mapping must be contiguous 1D CUDA int32 on {dev}")
        idx_map_arg, has_idx_map = idx_mapping, 1
    else:
        idx_map_arg, has_idx_map = get_dummy_tensor(dev, torch.int32, (1,)), 0

    if out_indices is None:
        out_idx_buf = torch.empty((t_rows, k_cols), dtype=torch.int32, device=dev)
    else:
        if (
            out_indices.device != dev
            or out_indices.dtype is not torch.int32
            or out_indices.ndim != 2
            or out_indices.shape[0] != t_rows
            or out_indices.shape[1] != k_cols
            or (k_cols > 1 and out_indices.stride(1) != 1)
            or out_indices.stride(0) < 0
            or (t_rows > 1 and out_indices.stride(0) < k_cols)
        ):
            raise ValueError(
                f"{op}: out_indices must be row-major CUDA int32 ({t_rows}, {k_cols}) with stride(1)==1 and non-overlapping rows on {dev}"
            )
        out_idx_buf = out_indices

    if out_valid_counts is None:
        out_cnt_buf = torch.empty((t_rows,), dtype=torch.int32, device=dev)
    else:
        _check_i32_1d(op, "out_valid_counts", out_valid_counts, t_rows, dev)
        out_cnt_buf = out_valid_counts

    fn = _get_fn(op, _REMAP_KEY, dev.index)
    if t_rows == 0:
        return out_idx_buf, out_cnt_buf

    fn(
        req_ids,
        block_table,
        topk_indices,
        idx_map_arg,
        out_idx_buf,
        out_cnt_buf,
        bs,
        b_stride,
        1 if compact_to_front else 0,
        has_idx_map,
    )
    return out_idx_buf, out_cnt_buf
