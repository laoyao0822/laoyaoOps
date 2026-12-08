"""Pure PyTorch mathematical reference implementations for DSA Top-K & Sparse MLA Index Remap.

Provides exact ground-truth references for:
1. `dsa_topk_select_ref`: NaN-safe deterministic per-row Top-K selection over FP32/BF16 logits.
2. `dsa_fused_mqa_topk_prefill_ref` (+ `dsa_mqa_scores_ref`): Exact FP32-dequantized FP8/MXFP4
   MQA indexer scoring + per-row Top-K selection.
3. `sparse_mla_index_remap_ref`: Exact logical-to-physical paged KV block-table index remap
   with optional order-preserving front compaction.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from laoyao_ops._core.dtypes import KVCacheFormat

__all__ = [
    "dsa_topk_select_ref",
    "dsa_mqa_scores_ref",
    "dsa_fused_mqa_topk_prefill_ref",
    "sparse_mla_index_remap_ref",
]

_FP4_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _ue8m0_i32_to_f32_groups(scales_i32: torch.Tensor) -> torch.Tensor:
    """Decode packed `[...,]` int32 UE8M0x4 scales to exact FP32 `[..., 4]` powers of two."""
    dev = scales_i32.device
    raw = scales_i32.contiguous().view(torch.uint8).view(*scales_i32.shape, 4).to(torch.int32)
    bits = torch.where(
        raw == 0,
        torch.full_like(raw, 0x00400000),
        torch.where(
            raw == 255,
            torch.full_like(raw, 0x7FC00000),
            raw << 23,
        ),
    )
    return bits.view(torch.float32).to(dev)


def _dequant_mxfp4_row(packed_u8: torch.Tensor, scales_i32: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1FN `[..., 64]` uint8 + `[...]` int32 UE8M0x4 -> `[..., 128]` FP32."""
    lead = packed_u8.shape[:-1]
    dev = packed_u8.device
    table = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=dev)

    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*lead, 128)
    sign = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    mag = table[(nibbles & 0x07).to(torch.long)]
    vals = (sign * mag).view(*lead, 4, 32)
    sf = _ue8m0_i32_to_f32_groups(scales_i32).unsqueeze(-1)
    return (vals * sf).reshape(*lead, 128)


def _dequant_fp8_mx(fp8_x: torch.Tensor, scales_i32: Optional[torch.Tensor]) -> torch.Tensor:
    """Dequantize FP8 E4M3 `[..., 128]` with optional packed `[...]` int32 UE8M0x4 -> `[..., 128]` FP32."""
    x_f32 = fp8_x.float()
    if scales_i32 is None:
        return x_f32
    lead = fp8_x.shape[:-1]
    sf = _ue8m0_i32_to_f32_groups(scales_i32).unsqueeze(-1)
    return (x_f32.view(*lead, 4, 32) * sf).reshape(*lead, 128)


def dsa_topk_select_ref(
    logits: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    row_ends: Optional[torch.Tensor] = None,
    *,
    seq_lens: Optional[torch.Tensor] = None,
    top_k: int = 2048,
) -> torch.Tensor:
    """Reference NaN-safe deterministic per-row Top-K selection.

    Canonicalizes NaN -> `-inf`, `-0.0` -> `+0.0`, and breaks ties deterministically by
    smallest relative index.
    """
    if seq_lens is not None and (row_starts is not None or row_ends is not None):
        raise ValueError("specify either seq_lens or (row_starts, row_ends), not both")
    t_rows, max_cols = logits.shape
    dev = logits.device
    out = torch.full((t_rows, top_k), -1, dtype=torch.int32, device=dev)
    if t_rows == 0:
        return out

    vals_f32 = logits.float()
    vals_f32 = torch.where(torch.isnan(vals_f32), torch.full_like(vals_f32, float("-inf")), vals_f32)
    # Canonicalize -0.0 -> +0.0 to match kernel ordered-key semantics
    vals_f32 = vals_f32 + 0.0

    starts_list = (
        [0] * t_rows
        if (seq_lens is not None or row_starts is None)
        else row_starts.detach().cpu().tolist()
    )
    if seq_lens is not None:
        ends_list = seq_lens.detach().cpu().tolist()
    elif row_ends is not None:
        ends_list = row_ends.detach().cpu().tolist()
    else:
        ends_list = [max_cols] * t_rows

    for r in range(t_rows):
        s = max(0, min(int(starts_list[r]), max_cols))
        e = max(s, min(int(ends_list[r]), max_cols))
        length = e - s
        if length <= top_k:
            if length > 0:
                out[r, :length] = torch.arange(length, dtype=torch.int32, device=dev)
        else:
            row_vals = vals_f32[r, s:e]
            # Stable descending argsort guarantees deterministic smallest-index tie breaking
            order = torch.argsort(row_vals, descending=True, stable=True)
            out[r] = order[:top_k].to(torch.int32)
    return out


def dsa_mqa_scores_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
) -> list[torch.Tensor]:
    """Compute exact per-row visible FP32 MQA scores `[len_m]` for each query token `m`."""
    fmt = KVCacheFormat(kv_format)
    m = q.shape[0]
    n = k.shape[0]
    dev = q.device
    if m == 0:
        return []

    ks_1d = k_scales.reshape(n)
    qs_2d = q_scales.reshape(m, 32) if q_scales is not None else None
    ks_list = cu_seqlen_ks.detach().cpu().tolist()
    ke_list = cu_seqlen_ke.detach().cpu().tolist()

    if fmt is KVCacheFormat.MXFP4:
        if qs_2d is None:
            raise ValueError("q_scales is required for MXFP4")
        k_f = _dequant_mxfp4_row(k, ks_1d)  # [N, 128]
        q_f = _dequant_mxfp4_row(q, qs_2d)  # [M, 32, 128]
        post_k_scale = None
    elif fmt is KVCacheFormat.FP8_E4M3:
        if ks_1d.dtype == torch.float32:
            k_f = k.float()
            q_f = q.float()
            post_k_scale = ks_1d
        else:
            k_f = _dequant_fp8_mx(k, ks_1d)
            q_f = _dequant_fp8_mx(q, qs_2d)
            post_k_scale = None
    else:
        raise ValueError(f"unsupported kv_format={kv_format!r}")

    w_f = weights.float()
    row_scores: list[torch.Tensor] = []
    k_chunk = 8192
    for r in range(m):
        s = max(0, min(int(ks_list[r]), n))
        e = max(s, min(int(ke_list[r]), n))
        length = e - s
        if length == 0:
            row_scores.append(torch.empty((0,), dtype=torch.float32, device=dev))
            continue
        qr = q_f[r]  # [32, 128]
        wr = w_f[r]  # [32]
        parts: list[torch.Tensor] = []
        for c0 in range(s, e, k_chunk):
            c1 = min(c0 + k_chunk, e)
            dots = torch.matmul(k_f[c0:c1], qr.transpose(0, 1))  # [chunk, 32]
            sc = (F.relu(dots) * wr.unsqueeze(0)).sum(dim=-1)
            if post_k_scale is not None:
                sc = sc * post_k_scale[c0:c1]
            parts.append(sc)
        row_scores.append(torch.cat(parts, dim=0) if len(parts) > 1 else parts[0])
    return row_scores


def dsa_fused_mqa_topk_prefill_ref(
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
) -> torch.Tensor:
    """Reference fused FP8/MXFP4 MQA logits + deterministic exact Top-K prefill selection."""
    m = q.shape[0]
    dev = q.device
    out = torch.full((m, top_k), -1, dtype=torch.int32, device=dev)
    if m == 0:
        return out

    row_scores = dsa_mqa_scores_ref(
        q,
        k,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        q_scales=q_scales,
        kv_format=kv_format,
    )
    for r, sc in enumerate(row_scores):
        length = sc.numel()
        if length <= top_k:
            if length > 0:
                out[r, :length] = torch.arange(length, dtype=torch.int32, device=dev)
        else:
            sc_clean = torch.where(torch.isnan(sc), torch.full_like(sc, float("-inf")), sc) + 0.0
            order = torch.argsort(sc_clean, descending=True, stable=True)
            out[r] = order[:top_k].to(torch.int32)
    return out


def sparse_mla_index_remap_ref(
    req_ids: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    block_size: int = 64,
    block_stride_rows: Optional[int] = None,
    compact_to_front: bool = True,
    idx_mapping: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference logical-to-physical paged KV block-table index remap."""
    t_rows, k_cols = topk_indices.shape
    dev = topk_indices.device
    stride_rows = block_size if block_stride_rows is None else block_stride_rows

    out_indices = torch.full((t_rows, k_cols), -1, dtype=torch.int32, device=dev)
    out_counts = torch.zeros((t_rows,), dtype=torch.int32, device=dev)
    if t_rows == 0 or k_cols == 0:
        return out_indices, out_counts

    num_bt_rows, max_blocks = block_table.shape
    req = req_ids.to(torch.long)
    if idx_mapping is not None:
        map_len = idx_mapping.size(0)
        valid_req_id = (req >= 0) & (req < map_len)
        safe_req = torch.where(valid_req_id, req, torch.zeros_like(req))
        bt_row = torch.where(valid_req_id, idx_mapping[safe_req].to(torch.long), torch.full_like(req, -1))
    else:
        bt_row = req

    valid_bt_row = (bt_row >= 0) & (bt_row < num_bt_rows)  # [T]
    tok = topk_indices.to(torch.long)  # [T, K]
    block_id = torch.div(tok, block_size, rounding_mode="floor")
    inblock_off = tok - block_id * block_size
    valid = valid_bt_row.unsqueeze(1) & (tok >= 0) & (block_id < max_blocks)

    safe_bt_row = torch.where(valid_bt_row, bt_row, torch.zeros_like(bt_row)).unsqueeze(1)
    safe_bid = torch.where(valid, block_id, torch.zeros_like(block_id))
    phys_block = block_table[safe_bt_row, safe_bid].to(torch.long)
    mapped = torch.where(valid, phys_block * stride_rows + inblock_off, torch.full_like(tok, -1)).to(
        torch.int32
    )
    out_counts = valid.sum(dim=1, dtype=torch.int32)

    if not compact_to_front:
        return mapped, out_counts

    for t in range(t_rows):
        row_valid = mapped[t][valid[t]]
        cnt = int(row_valid.numel())
        if cnt > 0:
            out_indices[t, :cnt] = row_valid
    return out_indices, out_counts
