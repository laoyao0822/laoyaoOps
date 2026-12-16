"""Public API for Blackwell SM100/SM103 Fused Paged Decode/Verify MQA Indexer + Exact Top-K."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.mla_dsa.indexer.fused_mqa_topk_paged import (
    dsa_fused_mqa_topk_paged_workspace_bytes,
)

__all__ = ["dsa_fused_mqa_topk_paged"]

_OP_NAME = "dsa_fused_mqa_topk_paged"
_INT32_MAX: int = (1 << 31) - 1
_FLT32_MAX: float = 3.4028234e38
_DSA_HEAD_DIM: int = 128

_FORMAT_KEYS: dict[KVCacheFormat, StaticKey] = {
    KVCacheFormat.FP8_E4M3: canonicalize_key(kv_format="fp8_e4m3"),
    KVCacheFormat.MXFP4: canonicalize_key(kv_format="mxfp4"),
}
_FN_CACHE: dict[tuple[KVCacheFormat, int], object] = register_kernel_cache({})
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_cached_fn(fmt: KVCacheFormat, dev_idx: int):
    key = (fmt, dev_idx)
    fn = _FN_CACHE.get(key)
    if fn is None:
        fn = require_aot_kernel(_OP_NAME, _FORMAT_KEYS[fmt], device_index=dev_idx)
        _FN_CACHE[key] = fn
    return fn


def _get_sm_count(dev_idx: int) -> int:
    sm = _SM_COUNT_CACHE.get(dev_idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _SM_COUNT_CACHE[dev_idx] = sm
    return sm


def _resolve_kv_format(
    kv_view: torch.Tensor, kv_format: Optional[Union[KVCacheFormat, str]]
) -> KVCacheFormat:
    if kv_format is KVCacheFormat.MXFP4 or kv_format is KVCacheFormat.FP8_E4M3:
        return kv_format
    if kv_format is not None:
        try:
            fmt = KVCacheFormat(kv_format)
        except ValueError as exc:
            raise ValueError(
                f"{_OP_NAME}: kv_format must be KVCacheFormat.FP8_E4M3 or KVCacheFormat.MXFP4, "
                f"got {kv_format!r}"
            ) from exc
        if fmt not in _FORMAT_KEYS:
            raise ValueError(
                f"{_OP_NAME}: kv_format must be KVCacheFormat.FP8_E4M3 or KVCacheFormat.MXFP4, "
                f"got {fmt!r}"
            )
        return fmt
    eb = kv_view.shape[-1]
    if eb == 68:
        return KVCacheFormat.MXFP4
    if eb == 132:
        return KVCacheFormat.FP8_E4M3
    raise ValueError(
        f"{_OP_NAME}: cannot infer kv_format from kv_cache.shape={tuple(kv_view.shape)} "
        f"(expected entry_bytes 68 for MXFP4 or 132 for FP8_E4M3); pass kv_format explicitly"
    )


def _split_bq(t: torch.Tensor, b_size: int, q_len: int) -> torch.Tensor:
    """Zero-copy split of dim 0 `[B*Q, ...]` -> `[B, Q, ...]` preserving arbitrary row stride."""
    if b_size == 0:
        return torch.empty((0, q_len, *t.shape[1:]), dtype=t.dtype, device=t.device)
    st = t.stride()
    s0 = st[0]
    return torch.as_strided(
        t,
        (b_size, q_len, *t.shape[1:]),
        (q_len * s0, s0, *st[1:]),
        storage_offset=t.storage_offset(),
    )


def _check_f32_scalar(name: str, val: object) -> float:
    if (type(val) is not float and (isinstance(val, bool) or not isinstance(val, (int, float)))) or not (
        math.isfinite(val) and abs(val) <= _FLT32_MAX
    ):
        raise ValueError(f"{_OP_NAME}: {name} must be a finite FP32 value, got {val!r}")
    return float(val)


def dsa_fused_mqa_topk_paged(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    weight_scale: Optional[float] = None,
    kv_format: Optional[Union[KVCacheFormat, str]] = None,
    top_k: int = 2048,
    next_n: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    mla_block_table: Optional[torch.Tensor] = None,
    mla_block_size: Optional[int] = None,
    compact_to_front: bool = True,
    out_indices: Optional[torch.Tensor] = None,
    out_valid_counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Decode/Verify Paged MQA Indexer Logits + Exact Top-K (+ optional BF16 Q quant/fold & MLA remap).

    Eliminates persistent `[B*Q, S]` HBM logits allocation and fuses up to 4 per-layer Decode
    kernels (`dsa_indexer_q_quant_fold` + `dsa_indexer_mqa_logits_paged` + `dsa_topk_select` +
    `sparse_mla_index_remap`) into a PDL-chained L2-hot SM103 `tcgen05` + thread-private exact Top-K pipeline.

    Args:
        q: Query tensor on CUDA (`[B, Q, H, last]` or `[B*Q, H, last]`):
            - Pre-quantized MXFP4: `uint8` (`last=64`), requires `q_scales`, `weight_scale=None`.
            - Pre-quantized FP8_E4M3: `float8_e4m3fn` (`last=128`), `q_scales=None`, `weight_scale=None`.
            - Unquantized BF16 (fused `dsa_indexer_q_quant_fold`): `bfloat16` (`last=128`),
              `q_scales=None`, optional `weight_scale` (default `1.0`).
        kv_cache: Block-planar paged KV cache `[num_blocks, block_size, entry_bytes]` (or 4D with
            dim 2 == 1) `uint8` (`entry_bytes=68` MXFP4 / `132` FP8_E4M3), arbitrary `stride(0)`.
        weights: Head weights `[B, Q, H]` or `[B*Q, H]` (`float32` or `bfloat16`).
        context_lens: `[B]` `int32` context lengths per request (or 2D `[B, Q]` `int32`).
        block_table: `[B, max_num_blocks]` `int32` indexer KV block table (block 0 safe sink).
        q_scales: Required for pre-quantized MXFP4 (`[B, Q, H]` or `[B*Q, H]` `int32` UE8M0x4);
            must be `None` for BF16 `q` or FP8 `q`.
        weight_scale: Weight scale factor when `q` is `bfloat16` (default `1.0`); must be `None`
            when `q` is pre-quantized.
        kv_format: `KVCacheFormat.MXFP4` or `KVCacheFormat.FP8_E4M3` (inferred from
            `kv_cache.shape[-1]` if omitted: `68 -> MXFP4`, `132 -> FP8_E4M3`).
        top_k: Number of selected indices per row (`>= 1`, default `2048`).
        next_n: Optional explicit `Q` when `q` is 3D `[B*Q, H, last]`.
        mx_scale: For `FP8_E4M3` cache: `True` = UE8M0x4 `int32`, `False` = `float32`.
        causal_verify: When `context_lens` is 1D `[B]` and `per_token_seq_lens is None`, `True`
            sets `valid_len = max(context_lens[b] - Q + 1 + q_idx, 0)`; `False` uses `max(context_lens[b], 0)`.
        per_token_seq_lens: Optional `[B, Q]` or `[B*Q]` `int32` explicit per-token valid lengths.
        mla_block_table: Optional `[B, max_mla_blocks]` `int32`; remaps selected logical indices
            to physical MLA KV indices `mla_bt[b, idx // mla_bs] * mla_bs + idx % mla_bs`.
        mla_block_size: Tokens per MLA KV block (defaults to `kv_cache.shape[1]`).
        compact_to_front: When remapping with `mla_block_table`, pack valid physical indices to
            `[0, valid_count)` and fill `[valid_count, top_k)` with `-1`.
        out_indices: Optional preallocated `[B*Q, top_k]` CUDA `int32` output.
        out_valid_counts: Optional preallocated `[B*Q]` contiguous CUDA `int32` output.

    Returns:
        `(topk_indices [B*Q, top_k] int32, valid_counts [B*Q] int32)`.
    """
    dev = q.device
    if dev.type != "cuda":
        raise ValueError(f"{_OP_NAME}: expected CUDA tensors, got device={dev}")
    dev_idx = dev.index

    if type(mx_scale) is not bool or type(causal_verify) is not bool or type(compact_to_front) is not bool:
        raise ValueError(f"{_OP_NAME}: mx_scale, causal_verify, and compact_to_front must be bools")
    if type(top_k) is not int or top_k < 1 or top_k > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: top_k must be int in [1, {_INT32_MAX}], got {top_k!r}")
    tk = top_k

    kv_ndim = kv_cache.ndim
    if kv_ndim == 3:
        kv_view = kv_cache
    elif kv_ndim == 4 and kv_cache.shape[2] == 1:
        kv_view = kv_cache.squeeze(2)
    else:
        raise ValueError(
            f"{_OP_NAME}: kv_cache must be 3D [num_blocks, block_size, entry_bytes] "
            f"(or 4D with dim2==1), got shape={tuple(kv_cache.shape)}"
        )
    if kv_view.dtype is not torch.uint8 or kv_view.device != dev:
        raise ValueError(f"{_OP_NAME}: kv_cache must be CUDA uint8 on {dev}")

    fmt = _resolve_kv_format(kv_view, kv_format)
    is_fp4 = fmt is KVCacheFormat.MXFP4
    row_bytes = 64 if is_fp4 else 128
    entry_bytes = 68 if is_fp4 else 132

    q_dt = q.dtype
    q_is_bf16 = q_dt is torch.bfloat16
    if q_is_bf16:
        if q_scales is not None:
            raise ValueError(f"{_OP_NAME}: q_scales must be None when q is bfloat16 (fused quant)")
        ws_f = 1.0 if weight_scale is None else _check_f32_scalar("weight_scale", weight_scale)
        expected_q_last = _DSA_HEAD_DIM
    else:
        if weight_scale is not None:
            raise ValueError(
                f"{_OP_NAME}: weight_scale is only valid for unquantized bfloat16 q "
                f"(must be None for pre-quantized q.dtype={q_dt})"
            )
        ws_f = 1.0
        expected_q_last = row_bytes
        if is_fp4:
            if q_dt is not torch.uint8:
                raise ValueError(
                    f"{_OP_NAME}: MXFP4 requires uint8 (pre-quantized) or bfloat16 q, got {q_dt}"
                )
            if q_scales is None:
                raise ValueError(f"{_OP_NAME}: pre-quantized MXFP4 requires q_scales (int32 UE8M0x4)")
        else:
            if q_dt is not torch.float8_e4m3fn:
                raise ValueError(
                    f"{_OP_NAME}: FP8_E4M3 requires float8_e4m3fn (pre-quantized) or bfloat16 q, got {q_dt}"
                )
            if q_scales is not None:
                raise ValueError(f"{_OP_NAME}: FP8_E4M3 does not accept q_scales (must be None)")

    num_blocks, block_size, kv_eb = kv_view.shape
    if num_blocks < 1 or block_size < 1 or kv_eb != entry_bytes:
        raise ValueError(
            f"{_OP_NAME}: kv_cache must have shape [>=1, >=1, {entry_bytes}], got {tuple(kv_view.shape)}"
        )
    ks0, ks1, ks2 = kv_view.stride()
    if ks2 != 1 or (block_size > 1 and ks1 != entry_bytes) or (num_blocks > 1 and ks0 < block_size * entry_bytes):
        raise ValueError(f"{_OP_NAME}: invalid kv_cache strides {(ks0, ks1, ks2)}")

    if block_table.ndim != 2 or block_table.dtype is not torch.int32 or block_table.device != dev:
        raise ValueError(f"{_OP_NAME}: block_table must be 2D CUDA int32 [B, max_num_blocks] on {dev}")
    b_size, max_num_blocks = block_table.shape
    if max_num_blocks > 1 and block_table.stride(1) != 1:
        raise ValueError(f"{_OP_NAME}: block_table.stride(1) must be 1, got {block_table.stride()}")

    # Resolve (B, Q, H) and normalize q to 4D [B, Q, H, expected_q_last] without copies.
    q_ndim = q.ndim
    q_shape = q.shape
    q_st = q.stride()
    if q_ndim == 4:
        if q_shape[0] != b_size or q_shape[3] != expected_q_last:
            raise ValueError(
                f"{_OP_NAME}: 4D q must have shape ({b_size}, Q, H, {expected_q_last}), got {tuple(q_shape)}"
            )
        q_len, num_heads = q_shape[1], q_shape[2]
        if next_n is not None and next_n != q_len:
            raise ValueError(f"{_OP_NAME}: next_n={next_n} mismatches q.shape[1]={q_len}")
        if q_st[3] != 1 or (num_heads > 1 and q_st[2] < expected_q_last):
            raise ValueError(f"{_OP_NAME}: 4D q inner strides invalid: {q_st}")
        q_arg_4d = q if (q_is_bf16 or is_fp4) else q.view(torch.uint8)
    elif q_ndim == 3:
        if q_shape[2] != expected_q_last:
            raise ValueError(f"{_OP_NAME}: 3D q must have last dim {expected_q_last}, got {tuple(q_shape)}")
        total_rows, num_heads = q_shape[0], q_shape[1]
        if next_n is not None:
            if type(next_n) is not int or next_n < 1 or next_n > _INT32_MAX:
                raise ValueError(f"{_OP_NAME}: next_n must be int in [1, {_INT32_MAX}], got {next_n!r}")
            if total_rows != b_size * next_n:
                raise ValueError(f"{_OP_NAME}: 3D q.shape[0]={total_rows} != B*next_n={b_size * next_n}")
            q_len = next_n
        elif b_size == 0:
            if total_rows != 0:
                raise ValueError(f"{_OP_NAME}: q.shape[0]={total_rows} must be 0 when B=0")
            q_len = 1
        else:
            if total_rows % b_size != 0:
                raise ValueError(f"{_OP_NAME}: 3D q.shape[0]={total_rows} is not divisible by B={b_size}")
            q_len = total_rows // b_size
        if q_st[2] != 1 or (num_heads > 1 and q_st[1] < expected_q_last):
            raise ValueError(f"{_OP_NAME}: 3D q inner strides invalid: {q_st}")
        q_base = q if (q_is_bf16 or is_fp4) else q.view(torch.uint8)
        q_arg_4d = _split_bq(q_base, b_size, q_len)
    else:
        raise ValueError(f"{_OP_NAME}: q must be 3D or 4D, got ndim={q_ndim}")

    bq = b_size * q_len
    if q_len < 1 or num_heads < 1 or bq > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: invalid dims B={b_size}, Q={q_len}, H={num_heads}")

    # Normalize weights to 3D [B, Q, H].
    w_dt = weights.dtype
    if (w_dt is not torch.float32 and w_dt is not torch.bfloat16) or weights.device != dev:
        raise ValueError(f"{_OP_NAME}: weights must be CUDA float32 or bfloat16 on {dev}")
    w_nd = weights.ndim
    if w_nd == 3:
        if weights.shape[0] != b_size or weights.shape[1] != q_len or weights.shape[2] != num_heads:
            raise ValueError(
                f"{_OP_NAME}: 3D weights must have shape ({b_size}, {q_len}, {num_heads}), got {tuple(weights.shape)}"
            )
        w_3d = weights
    elif w_nd == 2:
        if weights.shape[0] != bq or weights.shape[1] != num_heads:
            raise ValueError(
                f"{_OP_NAME}: 2D weights must have shape ({bq}, {num_heads}), got {tuple(weights.shape)}"
            )
        w_3d = _split_bq(weights, b_size, q_len)
    else:
        raise ValueError(f"{_OP_NAME}: weights must be 2D or 3D, got ndim={w_nd}")
    if num_heads > 1 and w_3d.stride(2) != 1:
        raise ValueError(f"{_OP_NAME}: weights innermost stride must be 1, got {w_3d.stride()}")

    # Normalize q_scales to 3D [B, Q, H] int32 for pre-quantized MXFP4.
    if is_fp4 and not q_is_bf16:
        assert q_scales is not None
        if q_scales.dtype is not torch.int32 or q_scales.device != dev:
            raise ValueError(f"{_OP_NAME}: q_scales must be CUDA int32 on {dev}")
        qsc_nd = q_scales.ndim
        if qsc_nd == 3:
            if q_scales.shape[0] != b_size or q_scales.shape[1] != q_len or q_scales.shape[2] != num_heads:
                raise ValueError(
                    f"{_OP_NAME}: 3D q_scales must have shape ({b_size}, {q_len}, {num_heads})"
                )
            qsc_3d = q_scales
        elif qsc_nd == 2:
            if q_scales.shape[0] != bq or q_scales.shape[1] != num_heads:
                raise ValueError(f"{_OP_NAME}: 2D q_scales must have shape ({bq}, {num_heads})")
            qsc_3d = _split_bq(q_scales, b_size, q_len)
        else:
            raise ValueError(f"{_OP_NAME}: q_scales must be 2D or 3D, got ndim={qsc_nd}")
        if num_heads > 1 and qsc_3d.stride(2) != 1:
            raise ValueError(f"{_OP_NAME}: q_scales innermost stride must be 1, got {qsc_3d.stride()}")
    else:
        qsc_3d = get_dummy_tensor(dev, torch.int32, (1,))

    # Normalize context_lens / per_token_seq_lens.
    if per_token_seq_lens is not None:
        if per_token_seq_lens.dtype is not torch.int32 or per_token_seq_lens.device != dev:
            raise ValueError(f"{_OP_NAME}: per_token_seq_lens must be CUDA int32 on {dev}")
        if per_token_seq_lens.ndim == 2 and per_token_seq_lens.shape == (b_size, q_len):
            ptl_2d = per_token_seq_lens
        elif per_token_seq_lens.ndim == 1 and per_token_seq_lens.shape[0] == bq:
            ptl_2d = _split_bq(per_token_seq_lens, b_size, q_len)
        else:
            raise ValueError(
                f"{_OP_NAME}: per_token_seq_lens must have shape ({b_size}, {q_len}) or ({bq},)"
            )
        if q_len > 1 and ptl_2d.stride(1) != 1:
            raise ValueError(f"{_OP_NAME}: per_token_seq_lens stride(1) must be 1")
        ctx_arg, ptl_arg, use_ptl = get_dummy_tensor(dev, torch.int32, (1,)), ptl_2d, 1
    elif context_lens.ndim == 1:
        if context_lens.dtype is not torch.int32 or context_lens.device != dev or context_lens.shape[0] != b_size:
            raise ValueError(f"{_OP_NAME}: 1D context_lens must be CUDA int32 ({b_size},) on {dev}")
        if b_size > 1 and context_lens.stride(0) != 1:
            raise ValueError(f"{_OP_NAME}: context_lens must be contiguous")
        ctx_arg, ptl_arg, use_ptl = context_lens, get_dummy_tensor(dev, torch.int32, (1, 1)), 0
    elif context_lens.ndim == 2:
        if (
            context_lens.dtype is not torch.int32
            or context_lens.device != dev
            or context_lens.shape[0] != b_size
            or context_lens.shape[1] != q_len
        ):
            raise ValueError(f"{_OP_NAME}: 2D context_lens must be CUDA int32 ({b_size}, {q_len}) on {dev}")
        if q_len > 1 and context_lens.stride(1) != 1:
            raise ValueError(f"{_OP_NAME}: 2D context_lens stride(1) must be 1")
        ctx_arg, ptl_arg, use_ptl = get_dummy_tensor(dev, torch.int32, (1,)), context_lens, 1
    else:
        raise ValueError(f"{_OP_NAME}: context_lens must be 1D or 2D, got ndim={context_lens.ndim}")

    # Optional MLA block table & block size.
    if mla_block_table is not None:
        if mla_block_size is None:
            mla_bs = block_size
        else:
            if type(mla_block_size) is not int or mla_block_size < 1 or mla_block_size > _INT32_MAX:
                raise ValueError(f"{_OP_NAME}: mla_block_size must be int in [1, {_INT32_MAX}]")
            mla_bs = mla_block_size
        if (
            mla_block_table.device != dev
            or mla_block_table.ndim != 2
            or mla_block_table.dtype is not torch.int32
            or mla_block_table.shape[0] != b_size
            or mla_block_table.stride(0) < 0
            or mla_block_table.stride(1) < 0
        ):
            raise ValueError(
                f"{_OP_NAME}: mla_block_table must be 2D CUDA int32 ({b_size}, max_mla_blocks) on {dev}"
            )
        mla_bt_arg, has_mla_bt = mla_block_table, 1
    else:
        if mla_block_size is not None:
            raise ValueError(f"{_OP_NAME}: mla_block_size requires mla_block_table to be provided")
        mla_bs = block_size
        mla_bt_arg, has_mla_bt = get_dummy_tensor(dev, torch.int32, (1, 1)), 0

    # Output tensors.
    if out_indices is None:
        out_idx_buf = torch.empty((bq, tk), dtype=torch.int32, device=dev)
    else:
        if (
            out_indices.device != dev
            or out_indices.ndim != 2
            or out_indices.dtype is not torch.int32
            or out_indices.shape[0] != bq
            or out_indices.shape[1] != tk
            or (tk > 1 and out_indices.stride(1) != 1)
            or out_indices.stride(0) < 0
            or (bq > 1 and out_indices.stride(0) < tk)
        ):
            raise ValueError(
                f"{_OP_NAME}: out_indices must be row-major CUDA int32 ({bq}, {tk}) on {dev}"
            )
        out_idx_buf = out_indices

    if out_valid_counts is None:
        out_cnt_buf = torch.empty((bq,), dtype=torch.int32, device=dev)
    else:
        if (
            out_valid_counts.device != dev
            or out_valid_counts.ndim != 1
            or out_valid_counts.dtype is not torch.int32
            or not out_valid_counts.is_contiguous()
            or out_valid_counts.shape[0] != bq
        ):
            raise ValueError(f"{_OP_NAME}: out_valid_counts must be contiguous CUDA int32 ({bq},) on {dev}")
        out_cnt_buf = out_valid_counts

    fn = _get_cached_fn(fmt, dev_idx)
    if b_size == 0:
        return out_idx_buf, out_cnt_buf

    if num_heads == 32 and block_size == 64 and max_num_blocks > 0:
        ws_bytes = dsa_fused_mqa_topk_paged_workspace_bytes(
            b_size, q_len, max_num_blocks, block_size, tk, _get_sm_count(dev_idx)
        )
        ws = (
            get_dummy_tensor(dev, torch.uint8, (256,))
            if ws_bytes <= 256
            else get_workspace("dsa_fused_mqa_topk_paged_ws", ws_bytes, dev, zero_init=False)
        )
    else:
        ws = get_dummy_tensor(dev, torch.uint8, (256,))

    fn(
        q_arg_4d,
        qsc_3d,
        kv_view,
        w_3d,
        ctx_arg,
        ptl_arg,
        block_table,
        mla_bt_arg,
        out_idx_buf,
        out_cnt_buf,
        ws,
        tk,
        1 if mx_scale else 0,
        1 if causal_verify else 0,
        use_ptl,
        has_mla_bt,
        mla_bs,
        1 if compact_to_front else 0,
        ws_f,
    )
    return out_idx_buf, out_cnt_buf
