"""Pure PyTorch FP32 mathematical references for Sparse MLA, Dense MLA, and state merging.

Supports all 3 MLA KV cache physical formats (`KVCacheFormat.BF16`, `KVCacheFormat.FP8_E4M3`,
and `KVCacheFormat.FP8_DS_MLA`), 2D paged / packed strided KV cache pools, `valid_counts`,
scattered `-1` index masking, empty-row (`0.0` / `-inf`) semantics, and natural-log / base-2 LSE.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat, infer_kv_format

_LATENT_DIM: int = 512
_ROPE_DIM: int = 64
_HEAD_DIM: int = _LATENT_DIM + _ROPE_DIM  # 576
_FP8_DS_MLA_ROW_BYTES: int = 656          # 512B FP8 + 16B (4x FP32 scales) + 128B (64x BF16 RoPE)

__all__ = [
    "dense_mla_fwd_ref",
    "merge_attn_states_ref",
    "sparse_mla_fwd_ref",
]


def _resolve_mla_kv_format(
    kv_cache: torch.Tensor, kv_format: Optional[Union[KVCacheFormat, str]]
) -> KVCacheFormat:
    if kv_format is not None:
        return KVCacheFormat(kv_format)
    if kv_cache.dtype == torch.uint8:
        if kv_cache.shape[-1] == _HEAD_DIM:
            return KVCacheFormat.FP8_E4M3
        if kv_cache.shape[-1] == _FP8_DS_MLA_ROW_BYTES:
            return KVCacheFormat.FP8_DS_MLA
    return infer_kv_format(kv_cache, kv_format)


def _scale_to_float(scale: Optional[Union[torch.Tensor, float]]) -> float:
    if scale is None:
        return 1.0
    if isinstance(scale, torch.Tensor):
        return float(scale.detach().float().reshape(-1)[0].item())
    return float(scale)


def _dequant_mla_kv_rows(
    raw_rows: torch.Tensor,
    fmt: KVCacheFormat,
    k_scale: float,
) -> torch.Tensor:
    """Dequantize gathered MLA KV rows `[N, D_raw]` into FP32 `[N, 576]`."""
    if fmt == KVCacheFormat.BF16:
        if raw_rows.shape[-1] != _HEAD_DIM:
            raise ValueError(f"BF16 MLA KV expected last dim {_HEAD_DIM}, got {raw_rows.shape[-1]}")
        return raw_rows.float()
    if fmt == KVCacheFormat.FP8_E4M3:
        if raw_rows.shape[-1] != _HEAD_DIM:
            raise ValueError(f"FP8_E4M3 MLA KV expected last dim {_HEAD_DIM}, got {raw_rows.shape[-1]}")
        fp8 = raw_rows.contiguous().view(torch.float8_e4m3fn) if raw_rows.dtype == torch.uint8 else raw_rows
        return fp8.float() * k_scale
    if fmt == KVCacheFormat.FP8_DS_MLA:
        if raw_rows.dtype != torch.uint8 or raw_rows.shape[-1] != _FP8_DS_MLA_ROW_BYTES:
            raise ValueError(
                f"FP8_DS_MLA KV expected uint8 [..., {_FP8_DS_MLA_ROW_BYTES}], "
                f"got dtype={raw_rows.dtype}, shape={tuple(raw_rows.shape)}"
            )
        prefix = raw_rows.shape[:-1]
        c_fp8 = raw_rows[..., :512].contiguous().view(torch.float8_e4m3fn).float().reshape(*prefix, 4, 128)
        scales = raw_rows[..., 512:528].contiguous().view(torch.float32).unsqueeze(-1)
        c_f32 = (c_fp8 * scales).reshape(*prefix, _LATENT_DIM)
        k_pe_f32 = raw_rows[..., 528:656].contiguous().view(torch.bfloat16).float()
        return torch.cat([c_f32, k_pe_f32], dim=-1)
    raise ValueError(f"Unsupported MLA KVCacheFormat for reference: {fmt}")


def _dequant_mla_q(q: torch.Tensor, fmt: KVCacheFormat, q_scale: float) -> torch.Tensor:
    if q.shape[-1] != _HEAD_DIM:
        raise ValueError(f"MLA q expected last dim {_HEAD_DIM}, got {q.shape[-1]}")
    if fmt == KVCacheFormat.FP8_E4M3:
        q_fp8 = q.contiguous().view(torch.float8_e4m3fn) if q.dtype == torch.uint8 else q
        return q_fp8.float() * q_scale
    if q.dtype == torch.float8_e4m3fn:
        return q.float() * q_scale
    return q.float()


def sparse_mla_fwd_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    valid_counts: Optional[torch.Tensor] = None,
    sm_scale: float = 192.0 ** -0.5,
    q_scale: Optional[Union[torch.Tensor, float]] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    kv_format: Optional[Union[KVCacheFormat, str]] = None,
    block_size: int = 64,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Pure PyTorch FP32 reference for Sparse MLA forward (`BF16`, `FP8_E4M3`, `FP8_DS_MLA`).

    Args:
        q: `[T, H, 576]` BF16 or FP8_E4M3 query tensor.
        kv_cache: `[num_blocks, block_size, D_raw]` paged/packed KV cache (`D_raw=576` for
            BF16 / FP8_E4M3, `D_raw=656` uint8 for FP8_DS_MLA; strided dim-0 supported).
        physical_topk: `[T, K]` int32 physical token indices (`idx // block_stride_rows` -> block,
            `idx % block_stride_rows` -> offset; entries `< 0` are ignored).
        valid_counts: Optional `[T]` int32 per-token active prefix length within `physical_topk`.
        sm_scale: Softmax logit scale (default `192 ** -0.5`).
        q_scale: Static per-tensor FP32 query dequant scale (used for FP8_E4M3 / FP8 q).
        k_scale: Static per-tensor FP32 KV dequant scale (used for FP8_E4M3).
        kv_format: Explicit `KVCacheFormat` or inferred from `kv_cache`.
        block_size: Tokens per physical KV block.
        block_stride_rows: Row divisor for 2D page decoding (defaults to `block_size`).
        return_lse: If `True`, also return natural-log `lse [T, H]` FP32.

    Returns:
        `out [T, H, 512]` BF16, or `(out, lse)` when `return_lse=True`.
    """
    fmt = _resolve_mla_kv_format(kv_cache, kv_format)
    bsr = block_size if block_stride_rows is None else block_stride_rows
    qs = _scale_to_float(q_scale)
    ks = _scale_to_float(k_scale)

    num_tokens, num_heads, _ = q.shape
    topk = physical_topk.shape[1]
    dev = q.device

    out = torch.zeros((num_tokens, num_heads, _LATENT_DIM), dtype=torch.bfloat16, device=dev)
    lse = torch.full((num_tokens, num_heads), float("-inf"), dtype=torch.float32, device=dev)
    if num_tokens == 0:
        return (out, lse) if return_lse else out

    q_f32 = _dequant_mla_q(q, fmt, qs)
    vc_list = (
        [max(0, min(int(v), topk)) for v in valid_counts.detach().cpu().tolist()]
        if valid_counts is not None
        else [topk] * num_tokens
    )

    for t in range(num_tokens):
        limit = vc_list[t]
        if limit <= 0:
            continue
        row_idx = physical_topk[t, :limit]
        valid_mask = row_idx >= 0
        if not bool(valid_mask.any().item()):
            continue
        valid_ids = row_idx[valid_mask].to(torch.int64)
        blk = valid_ids // bsr
        off = valid_ids % bsr
        raw_kv = kv_cache[blk, off]  # [M_valid, D_raw], honors strided kv_cache.stride(0)
        kv_f32 = _dequant_mla_kv_rows(raw_kv, fmt, ks)  # [M_valid, 576]

        scores = (q_f32[t] @ kv_f32.transpose(0, 1)) * float(sm_scale)  # [H, M_valid]
        lse[t] = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out[t] = (probs @ kv_f32[:, :_LATENT_DIM]).to(torch.bfloat16)

    return (out, lse) if return_lse else out


def dense_mla_fwd_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    causal: bool = True,
    sm_scale: float = 192.0 ** -0.5,
    q_scale: Optional[Union[torch.Tensor, float]] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    kv_format: Optional[Union[KVCacheFormat, str]] = None,
    block_size: int = 64,
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Pure PyTorch FP32 reference for Dense Paged MLA forward (`BF16`, `FP8_E4M3`, `FP8_DS_MLA`).

    Args:
        q: `[T, H, 576]` BF16 or FP8_E4M3 query tensor.
        kv_cache: `[num_blocks, block_size, D_raw]` paged/packed KV cache.
        block_table: `[B, max_num_blocks]` int32 logical-to-physical block table.
        seq_lens: `[B]` int32 total KV sequence lengths per request.
        cu_seqlens_q: Optional `[B + 1]` int32 cumulative query lengths (defaults to
            decode `q_len = 1` per request when `None`).
        causal: Apply standard right-aligned causal mask (`k <= kv_len - q_len + q_pos`).
        sm_scale: Softmax logit scale (default `192 ** -0.5`).
        q_scale: Static per-tensor FP32 query dequant scale (FP8_E4M3).
        k_scale: Static per-tensor FP32 KV dequant scale (FP8_E4M3).
        kv_format: Explicit `KVCacheFormat` or inferred from `kv_cache`.
        block_size: Tokens per physical KV block.
        return_lse: If `True`, also return natural-log `lse [T, H]` FP32.

    Returns:
        `out [T, H, 512]` BF16, or `(out, lse)` when `return_lse=True`.
    """
    fmt = _resolve_mla_kv_format(kv_cache, kv_format)
    qs = _scale_to_float(q_scale)
    ks = _scale_to_float(k_scale)

    num_tokens, num_heads, _ = q.shape
    num_reqs = int(seq_lens.shape[0])
    dev = q.device

    out = torch.zeros((num_tokens, num_heads, _LATENT_DIM), dtype=torch.bfloat16, device=dev)
    lse = torch.full((num_tokens, num_heads), float("-inf"), dtype=torch.float32, device=dev)
    if num_tokens == 0 or num_reqs == 0:
        return (out, lse) if return_lse else out

    q_f32 = _dequant_mla_q(q, fmt, qs)
    if cu_seqlens_q is None:
        if num_tokens != num_reqs:
            raise ValueError(
                f"dense_mla_fwd_ref: cu_seqlens_q is None (decode mode) requires T==B, "
                f"got T={num_tokens}, B={num_reqs}"
            )
        cu_list = list(range(num_reqs + 1))
    else:
        cu_list = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
    kv_lens = [int(x) for x in seq_lens.detach().cpu().tolist()]

    for b in range(num_reqs):
        q_start, q_end = cu_list[b], cu_list[b + 1]
        q_len = q_end - q_start
        kv_len = kv_lens[b]
        if q_len <= 0 or kv_len <= 0:
            continue

        pos = torch.arange(kv_len, dtype=torch.int64, device=dev)
        blk = block_table[b, pos // block_size].to(torch.int64)
        off = pos % block_size
        kv_f32 = _dequant_mla_kv_rows(kv_cache[blk, off], fmt, ks)  # [kv_len, 576]

        q_req = q_f32[q_start:q_end]  # [q_len, H, 576]
        scores = torch.einsum("qhd,kd->qhk", q_req, kv_f32) * float(sm_scale)  # [q_len, H, kv_len]

        if causal:
            q_positions = (kv_len - q_len) + torch.arange(q_len, dtype=torch.int64, device=dev)
            k_positions = torch.arange(kv_len, dtype=torch.int64, device=dev)
            mask = k_positions.unsqueeze(0) > q_positions.unsqueeze(1)  # [q_len, kv_len]
            scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

        has_valid = torch.isfinite(scores).any(dim=-1)  # [q_len, H]
        safe_scores = torch.where(has_valid.unsqueeze(-1), scores, torch.zeros_like(scores))
        lse_req = torch.logsumexp(safe_scores, dim=-1)
        lse_req = torch.where(has_valid, lse_req, torch.full_like(lse_req, float("-inf")))
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(has_valid.unsqueeze(-1), probs, torch.zeros_like(probs))

        out_req = torch.einsum("qhk,kd->qhd", probs, kv_f32[:, :_LATENT_DIM]).to(torch.bfloat16)
        out[q_start:q_end] = out_req
        lse[q_start:q_end] = lse_req

    return (out, lse) if return_lse else out


def merge_attn_states_ref(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    *,
    lse_base2: bool = False,
    return_lse: bool = True,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Pure PyTorch FP32 reference for online-softmax merging of two attention states.

    Safely handles empty shards where either or both LSE values are `-inf`:
    - Both `-inf` -> `out = 0.0`, `lse = -inf` (zero NaNs).
    - One `-inf` -> exact pass-through of the valid shard.
    """
    o1 = prefix_output.float()
    o2 = suffix_output.float()
    l1 = prefix_lse.float()
    l2 = suffix_lse.float()

    if lse_base2:
        l1 = l1 * math.log(2.0)
        l2 = l2 * math.log(2.0)

    max_lse = torch.maximum(l1, l2)
    both_empty = torch.isneginf(max_lse)
    safe_max = torch.where(both_empty, torch.zeros_like(max_lse), max_lse)

    w1 = torch.where(torch.isneginf(l1), torch.zeros_like(l1), torch.exp(l1 - safe_max))
    w2 = torch.where(torch.isneginf(l2), torch.zeros_like(l2), torch.exp(l2 - safe_max))
    denom = w1 + w2
    safe_denom = torch.where(both_empty, torch.ones_like(denom), denom)

    merged_f32 = (w1.unsqueeze(-1) * o1 + w2.unsqueeze(-1) * o2) / safe_denom.unsqueeze(-1)
    merged_f32 = torch.where(both_empty.unsqueeze(-1), torch.zeros_like(merged_f32), merged_f32)
    merged_out = merged_f32.to(prefix_output.dtype)

    if not return_lse:
        return merged_out

    merged_lse = safe_max + torch.log(safe_denom)
    if lse_base2:
        merged_lse = merged_lse / math.log(2.0)
    merged_lse = torch.where(both_empty, torch.full_like(merged_lse, float("-inf")), merged_lse)
    return merged_out, merged_lse
