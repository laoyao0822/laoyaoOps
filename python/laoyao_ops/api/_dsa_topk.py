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

from typing import Optional, Sequence, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace, get_workspace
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


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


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
                raise ValueError(f"{op_name}: output tensor must not alias or overlap input tensor")


def _check_int(op_name: str, name: str, val: object, *, lo: int = 1, hi: int = _INT32_MAX) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{op_name}: {name} must be an int, got {val!r}")
    if val < lo or val > hi:
        raise ValueError(f"{op_name}: {name} must be in [{lo}, {hi}], got {val}")
    return val


def _check_i32_1d(
    op_name: str, name: str, t: torch.Tensor, expected_len: int, dev: torch.device
) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device != dev
        or t.dtype != torch.int32
        or t.ndim != 1
        or not t.is_contiguous()
        or t.size(0) != expected_len
    ):
        raise ValueError(
            f"{op_name}: {name} must be contiguous CUDA int32 [{expected_len}] on {dev}, "
            f"got shape={tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__}, "
            f"dtype={getattr(t, 'dtype', None)}"
        )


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
    """NaN-safe deterministic per-row Top-K selection over FP32 or BF16 logits.

    For each row `t in [0, T)`:
      - Visible range is `[start, end)` clamped to `[0, max_cols]`:
        - `seq_lens` provided: `start = 0, end = seq_lens[t]`.
        - Otherwise: `start = row_starts[t]` (or `0`), `end = row_ends[t]` (or `max_cols`).
      - Output indices are relative to `start` (in `[0, end - start)`).
      - When `L = end - start <= top_k`, immediately emits `[0, 1, ..., L-1, -1, ..., -1]`.
      - NaN values are canonicalized to `-inf`; ties at the K-th score break deterministically
        by smallest relative index.

    Args:
        logits: `[T, max_cols]` CUDA `float32` or `bfloat16` (row-strided allowed, `stride(1) == 1`).
        row_starts: Optional `[T]` contiguous `int32` inclusive start offsets.
        row_ends: Optional `[T]` contiguous `int32` exclusive end offsets.
        seq_lens: Optional `[T]` contiguous `int32` decode/verify lengths (mutually exclusive
            with `row_starts` / `row_ends`).
        top_k: Number of selected indices per row (`>= 1`, default `2048`).
        out: Optional preallocated `[T, top_k]` CUDA `int32` output (`stride(1) == 1`).

    Returns:
        `[T, top_k]` CUDA `int32` selected relative key indices (`-1` padded when `L < top_k`).
    """
    op = "dsa_topk_select"
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
        raise ValueError(f"{op}: logits must be a CUDA tensor")
    dtype_key = _TOPK_DTYPE_KEYS.get(logits.dtype)
    if dtype_key is None:
        raise ValueError(f"{op}: logits must be float32 or bfloat16, got {logits.dtype}")
    if logits.ndim != 2:
        raise ValueError(f"{op}: logits must be 2D [T, max_cols], got shape={tuple(logits.shape)}")

    t_rows, max_cols = int(logits.size(0)), int(logits.size(1))
    if t_rows < 0 or t_rows > _INT32_MAX or max_cols < 0 or max_cols > _INT32_MAX:
        raise ValueError(f"{op}: invalid logits shape {(t_rows, max_cols)}")
    if (max_cols > 1 and logits.stride(1) != 1) or logits.stride(0) < 0:
        raise ValueError(
            f"{op}: logits must have stride(1)==1 and stride(0)>=0, got stride={logits.stride()}"
        )
    k = _check_int(op, "top_k", top_k, lo=1, hi=_INT32_MAX)
    dev = logits.device

    if seq_lens is not None:
        if row_starts is not None or row_ends is not None:
            raise ValueError(
                f"{op}: specify either seq_lens or (row_starts, row_ends), not both"
            )
        _check_i32_1d(op, "seq_lens", seq_lens, t_rows, dev)
        starts_arg = get_typed_workspace("dsa_topk_dummy_i32", 1, torch.int32, dev)
        ends_arg = seq_lens
        has_starts, has_ends = 0, 1
        inputs: list[torch.Tensor] = [logits, seq_lens]
    else:
        inputs = [logits]
        if row_starts is not None:
            _check_i32_1d(op, "row_starts", row_starts, t_rows, dev)
            starts_arg, has_starts = row_starts, 1
            inputs.append(row_starts)
        else:
            starts_arg, has_starts = get_typed_workspace("dsa_topk_dummy_i32", 1, torch.int32, dev), 0
        if row_ends is not None:
            _check_i32_1d(op, "row_ends", row_ends, t_rows, dev)
            ends_arg, has_ends = row_ends, 1
            inputs.append(row_ends)
        else:
            ends_arg, has_ends = get_typed_workspace("dsa_topk_dummy_i32", 1, torch.int32, dev), 0

    if out is None:
        out_buf = torch.empty((t_rows, k), dtype=torch.int32, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.int32
            or out.ndim != 2
            or out.shape != (t_rows, k)
            or (k > 1 and out.stride(1) != 1)
            or out.stride(0) < 0
            or (t_rows > 1 and out.stride(0) < k)
        ):
            raise ValueError(
                f"{op}: out must be row-major CUDA int32 ({t_rows}, {k}) with stride(1)==1 "
                f"and non-overlapping rows on {dev}"
            )
        _check_non_overlapping(op, [out], inputs)
        out_buf = out

    fn = require_aot_kernel(op, dtype_key, device_index=dev.index)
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
    """Single-launch fused FP8 / MXFP4 SM103 `tcgen05` MQA logits + exact Top-K prefill.

    Scores all visible keys `[cu_seqlen_ks[m], cu_seqlen_ke[m])` for each query token `m`
    and selects its exact Top-K relative indices (in `[0, ke - ks)`, `-1` padded when
    `ke - ks < top_k`) without materializing the `[M, N]` logits matrix in HBM.

    Args:
        q: `[M, 32, 128]` `float8_e4m3fn` (`FP8_E4M3`) or `[M, 32, 64]` `uint8` (`MXFP4`),
            contiguous and 16-byte aligned.
        k: `[N, 128]` `float8_e4m3fn` (`FP8_E4M3`) or `[N, 64]` `uint8` (`MXFP4`),
            contiguous and 16-byte aligned.
        k_scales: `[N]` contiguous `int32` (packed UE8M0x4) or `float32` (`FP8_E4M3` only).
        weights: `[M, 32]` contiguous `float32` per-head weights.
        cu_seqlen_ks: `[M]` contiguous `int32` inclusive key start indices.
        cu_seqlen_ke: `[M]` contiguous `int32` exclusive key end indices.
        q_scales: `[M, 32]` contiguous `int32` packed UE8M0x4 query scales. Required for
            `MXFP4`; optional for `FP8_E4M3` with `int32` `k_scales` (`None` -> unit scales);
            must be `None` for `FP8_E4M3` with `float32` `k_scales`.
        kv_format: `KVCacheFormat.FP8_E4M3` (default) or `KVCacheFormat.MXFP4` (or string alias).
        top_k: Number of selected indices per row (`>= 1`, default `2048`).
        out: Optional preallocated contiguous `[M, top_k]` CUDA `int32` output.

    Returns:
        `[M, top_k]` CUDA `int32` selected relative key indices (`-1` padded when `L < top_k`).
    """
    op = "dsa_fused_mqa_topk_prefill"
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
        not isinstance(q, torch.Tensor)
        or not q.is_cuda
        or q.dtype != expected_qk_dtype
        or q.ndim != 3
        or not q.is_contiguous()
        or q.size(1) != _INDEXER_HEADS
        or q.size(2) != expected_row_bytes
    ):
        raise ValueError(
            f"{op} ({fmt.value}): q must be contiguous CUDA {expected_qk_dtype} "
            f"[M, {_INDEXER_HEADS}, {expected_row_bytes}]"
        )
    dev = q.device
    m = int(q.size(0))
    if m < 0 or m > _INT32_MAX or (m * _INDEXER_HEADS) > _INT32_MAX:
        raise ValueError(f"{op}: invalid M={m}")

    if (
        not isinstance(k, torch.Tensor)
        or not k.is_cuda
        or k.device != dev
        or k.dtype != expected_qk_dtype
        or k.ndim != 2
        or not k.is_contiguous()
        or k.size(1) != expected_row_bytes
    ):
        raise ValueError(
            f"{op} ({fmt.value}): k must be contiguous CUDA {expected_qk_dtype} "
            f"[N, {expected_row_bytes}] on {dev}"
        )
    n = int(k.size(0))
    if n < 0 or n > _INT32_MAX:
        raise ValueError(f"{op}: invalid N={n}")

    if (
        not isinstance(k_scales, torch.Tensor)
        or not k_scales.is_cuda
        or k_scales.device != dev
        or not k_scales.is_contiguous()
    ):
        raise ValueError(f"{op}: k_scales must be a contiguous CUDA tensor on {dev}")
    if is_fp4:
        if k_scales.dtype != torch.int32:
            raise ValueError(f"{op} (mxfp4): k_scales must be int32 UE8M0x4, got {k_scales.dtype}")
    else:
        if k_scales.dtype not in (torch.int32, torch.float32):
            raise ValueError(
                f"{op} (fp8_e4m3): k_scales must be int32 or float32, got {k_scales.dtype}"
            )
    if k_scales.shape == (n,):
        ks_1d = k_scales
    elif k_scales.shape == (n, 1):
        ks_1d = k_scales.reshape(n)
    else:
        raise ValueError(f"{op}: k_scales must have shape ({n},) or ({n}, 1), got {tuple(k_scales.shape)}")

    if is_fp4 and q_scales is None:
        raise ValueError(f"{op} (mxfp4): q_scales is required for MXFP4")
    if not is_fp4 and k_scales.dtype == torch.float32 and q_scales is not None:
        raise ValueError(f"{op} (fp8_e4m3): q_scales must be None when k_scales is float32")

    inputs: list[torch.Tensor] = [q, k, k_scales, weights, cu_seqlen_ks, cu_seqlen_ke]
    if q_scales is not None:
        if (
            not isinstance(q_scales, torch.Tensor)
            or not q_scales.is_cuda
            or q_scales.device != dev
            or q_scales.dtype != torch.int32
            or not q_scales.is_contiguous()
        ):
            raise ValueError(f"{op}: q_scales must be contiguous CUDA int32 on {dev}")
        if q_scales.shape == (m, _INDEXER_HEADS):
            qs_2d = q_scales
        elif q_scales.shape == (m, _INDEXER_HEADS, 1):
            qs_2d = q_scales.reshape(m, _INDEXER_HEADS)
        else:
            raise ValueError(
                f"{op}: q_scales must have shape ({m}, {_INDEXER_HEADS}) or "
                f"({m}, {_INDEXER_HEADS}, 1), got {tuple(q_scales.shape)}"
            )
        has_q_scales = 1
        inputs.append(q_scales)
    else:
        qs_2d = get_typed_workspace("dsa_fused_mqa_dummy_qs", _INDEXER_HEADS, torch.int32, dev).view(
            1, _INDEXER_HEADS
        )
        has_q_scales = 0

    if (
        not isinstance(weights, torch.Tensor)
        or not weights.is_cuda
        or weights.device != dev
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or weights.shape != (m, _INDEXER_HEADS)
    ):
        raise ValueError(
            f"{op}: weights must be contiguous CUDA float32 ({m}, {_INDEXER_HEADS}) on {dev}"
        )

    _check_i32_1d(op, "cu_seqlen_ks", cu_seqlen_ks, m, dev)
    _check_i32_1d(op, "cu_seqlen_ke", cu_seqlen_ke, m, dev)
    tk = _check_int(op, "top_k", top_k, lo=1, hi=_INT32_MAX)

    if out is None:
        out_buf = torch.empty((m, tk), dtype=torch.int32, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.int32
            or not out.is_contiguous()
            or out.shape != (m, tk)
        ):
            raise ValueError(f"{op}: out must be contiguous CUDA int32 ({m}, {tk}) on {dev}")
        _check_non_overlapping(op, [out], inputs)
        out_buf = out

    if m > 0 and n > 0:
        if (q.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: q must be 16-byte aligned")
        if (k.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: k must be 16-byte aligned")

    fn = require_aot_kernel(op, fmt_key, device_index=dev.index)
    if m == 0:
        return out_buf

    sm_count = _get_sm_count(dev)
    ws_bytes = dsa_fused_mqa_topk_prefill_workspace_bytes(m, sm_count, n, tk)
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
    """Remap logical per-request Top-K token indices to physical paged KV cache rows.

    For each token `t in [0, T)` and column `i in [0, K)`:
      - Resolves `bt_row = idx_mapping[req_ids[t]]` (if `idx_mapping` given) else `req_ids[t]`.
      - Valid iff `0 <= bt_row < block_table.size(0)`, `tok = topk_indices[t, i] >= 0`, and
        `block_id = tok // block_size < block_table.size(1)`.
      - Physical row = `block_table[bt_row, block_id] * block_stride_rows + (tok % block_size)`.
      - When `compact_to_front=True`, valid indices are packed in original column order into
        `out_indices[t, :valid_count]` with `-1` filling `[valid_count:K]`.
      - When `compact_to_front=False`, outputs stay in-place with `-1` for invalid slots.

    Args:
        req_ids: `[T]` contiguous CUDA `int32` request ID per token.
        block_table: `[num_reqs, max_blocks_per_req]` CUDA `int32` paged block table.
        topk_indices: `[T, K]` CUDA `int32` logical per-request token indices (`-1` invalid,
            `stride(1) == 1`).
        block_size: Tokens per KV block (`>= 1`, default `64`).
        block_stride_rows: Row stride between consecutive physical blocks (defaults to `block_size`).
        compact_to_front: If `True`, compact valid physical indices to `[0, valid_count)`.
        idx_mapping: Optional `[num_map]` contiguous CUDA `int32` remap from `req_ids` to
            `block_table` row index.
        out_indices: Optional preallocated `[T, K]` CUDA `int32` output (exact in-place aliasing
            of `topk_indices` is supported).
        out_valid_counts: Optional preallocated `[T]` contiguous CUDA `int32` valid count output.

    Returns:
        `(out_indices [T, K] int32, out_valid_counts [T] int32)`.
    """
    op = "sparse_mla_index_remap"
    if (
        not isinstance(req_ids, torch.Tensor)
        or not req_ids.is_cuda
        or req_ids.dtype != torch.int32
        or req_ids.ndim != 1
        or not req_ids.is_contiguous()
    ):
        raise ValueError(f"{op}: req_ids must be contiguous 1D CUDA int32")
    dev = req_ids.device
    t_rows = int(req_ids.size(0))
    if t_rows < 0 or t_rows > _INT32_MAX:
        raise ValueError(f"{op}: invalid T={t_rows}")

    if (
        not isinstance(block_table, torch.Tensor)
        or not block_table.is_cuda
        or block_table.device != dev
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.stride(0) < 0
        or block_table.stride(1) < 0
    ):
        raise ValueError(f"{op}: block_table must be 2D CUDA int32 with non-negative strides on {dev}")

    if (
        not isinstance(topk_indices, torch.Tensor)
        or not topk_indices.is_cuda
        or topk_indices.device != dev
        or topk_indices.dtype != torch.int32
        or topk_indices.ndim != 2
        or topk_indices.size(0) != t_rows
        or (topk_indices.size(1) > 1 and topk_indices.stride(1) != 1)
        or topk_indices.stride(0) < 0
    ):
        raise ValueError(
            f"{op}: topk_indices must be 2D CUDA int32 [{t_rows}, K] with stride(1)==1 on {dev}"
        )
    k_cols = int(topk_indices.size(1))
    if k_cols < 0 or k_cols > _INT32_MAX:
        raise ValueError(f"{op}: invalid K={k_cols}")

    bs = _check_int(op, "block_size", block_size, lo=1, hi=_INT32_MAX)
    b_stride = bs if block_stride_rows is None else _check_int(op, "block_stride_rows", block_stride_rows, lo=1, hi=_INT32_MAX)
    if not isinstance(compact_to_front, bool):
        raise ValueError(f"{op}: compact_to_front must be a bool, got {compact_to_front!r}")

    static_inputs: list[torch.Tensor] = [req_ids, block_table]
    if idx_mapping is not None:
        if (
            not isinstance(idx_mapping, torch.Tensor)
            or not idx_mapping.is_cuda
            or idx_mapping.device != dev
            or idx_mapping.dtype != torch.int32
            or idx_mapping.ndim != 1
            or not idx_mapping.is_contiguous()
        ):
            raise ValueError(f"{op}: idx_mapping must be contiguous 1D CUDA int32 on {dev}")
        idx_map_arg, has_idx_map = idx_mapping, 1
        static_inputs.append(idx_mapping)
    else:
        idx_map_arg, has_idx_map = get_typed_workspace("dsa_remap_dummy_i32", 1, torch.int32, dev), 0

    if out_indices is None:
        out_idx_buf = torch.empty((t_rows, k_cols), dtype=torch.int32, device=dev)
    else:
        if (
            not isinstance(out_indices, torch.Tensor)
            or not out_indices.is_cuda
            or out_indices.device != dev
            or out_indices.dtype != torch.int32
            or out_indices.ndim != 2
            or out_indices.shape != (t_rows, k_cols)
            or (k_cols > 1 and out_indices.stride(1) != 1)
            or out_indices.stride(0) < 0
            or (t_rows > 1 and out_indices.stride(0) < k_cols)
        ):
            raise ValueError(
                f"{op}: out_indices must be row-major CUDA int32 ({t_rows}, {k_cols}) with "
                f"stride(1)==1 and non-overlapping rows on {dev}"
            )
        _check_non_overlapping(op, [out_indices], static_inputs)
        # Exact in-place remap (`out_indices` identical buffer/layout as `topk_indices`) is safe;
        # reject partial shifted overlaps.
        if _buffers_overlap(out_indices, topk_indices) and not (
            out_indices.data_ptr() == topk_indices.data_ptr()
            and out_indices.stride() == topk_indices.stride()
        ):
            raise ValueError(f"{op}: out_indices must not partially overlap topk_indices")
        out_idx_buf = out_indices

    if out_valid_counts is None:
        out_cnt_buf = torch.empty((t_rows,), dtype=torch.int32, device=dev)
    else:
        _check_i32_1d(op, "out_valid_counts", out_valid_counts, t_rows, dev)
        _check_non_overlapping(op, [out_valid_counts], [*static_inputs, topk_indices, out_idx_buf])
        out_cnt_buf = out_valid_counts

    fn = require_aot_kernel(op, _REMAP_KEY, device_index=dev.index)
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
