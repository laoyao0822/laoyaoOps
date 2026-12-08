"""Pure PyTorch FP32-compute mathematical references for:
1. `sparse_mla_fwd_fp8_ds_ref` (656B/token `fp8_ds_mla` Sparse MLA Forward)
2. `dense_mla_fwd_ref` (Plain FP8 576B & BF16 1152B Dense MLA Forward, causal & non-causal)
3. `merge_attn_states_ref` (Numerically stable LSE online-softmax combine)
4. `pack_fp8_ds_mla_kv_ref` (Exact 656B/token `fp8_ds_mla` KV cache encoder matching vLLM)
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat

__all__ = [
    "pack_fp8_ds_mla_kv_ref",
    "sparse_mla_fwd_fp8_ds_ref",
    "dense_mla_fwd_ref",
    "merge_attn_states_ref",
]

_MLA_DIM_TOTAL: int = 576
_MLA_DIM_V: int = 512
_MLA_DIM_PE: int = 64
_DS_ROW_BYTES: int = 656
_FP8_E4M3_MAX: float = 448.0


def pack_fp8_ds_mla_kv_ref(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    *,
    pow2_scales: bool = True,
) -> torch.Tensor:
    """Pack `(kv_c [..., 512], k_pe [..., 64])` into exact 656B `fp8_ds_mla` `uint8` rows.

    Layout per 656B token:
      - Bytes   0..511 : 512 `float8_e4m3fn` (4 tiles of 128 elements)
      - Bytes 512..527 :   4 `float32` per-128-tile dequantization scales `(s0, s1, s2, s3)`
      - Bytes 528..655 :  64 `bfloat16` unquantized `k_pe`
    """
    assert kv_c.shape[-1] == _MLA_DIM_V, f"kv_c last dim must be 512, got {kv_c.shape}"
    assert k_pe.shape[-1] == _MLA_DIM_PE, f"k_pe last dim must be 64, got {k_pe.shape}"
    assert kv_c.shape[:-1] == k_pe.shape[:-1], f"batch shape mismatch: {kv_c.shape[:-1]} vs {k_pe.shape[:-1]}"

    lead_shape = kv_c.shape[:-1]
    c_tiles = kv_c.float().reshape(*lead_shape, 4, 128)
    max_abs = c_tiles.abs().amax(dim=-1)
    scales = torch.clamp(max_abs / _FP8_E4M3_MAX, min=1e-4)
    if pow2_scales:
        scales = torch.exp2(torch.ceil(torch.log2(scales)))

    q_vals = torch.clamp(c_tiles / scales.unsqueeze(-1), -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    q_u8 = q_vals.reshape(*lead_shape, _MLA_DIM_V).contiguous().view(torch.uint8)
    s_u8 = scales.to(torch.float32).contiguous().view(torch.uint8).reshape(*lead_shape, 16)
    pe_u8 = k_pe.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(*lead_shape, 128)
    return torch.cat([q_u8, s_u8, pe_u8], dim=-1).contiguous()


def _as_byte_paged_view(
    kv_cache: torch.Tensor,
    row_bytes: int,
    block_stride_bytes: int,
) -> torch.Tensor:
    elem_bytes = kv_cache.element_size()
    if block_stride_bytes == kv_cache.stride(0) * elem_bytes:
        return kv_cache.view(torch.uint8)
    num_blocks, block_size = kv_cache.size(0), kv_cache.size(1)
    base_off = kv_cache.storage_offset() * elem_bytes
    return torch.empty((0,), dtype=torch.uint8, device=kv_cache.device).set_(
        kv_cache.untyped_storage(),
        base_off,
        (num_blocks, block_size, row_bytes),
        (block_stride_bytes, row_bytes, 1),
    )


def _dequant_fp8_ds_rows(rows_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize `[..., 656]` `fp8_ds_mla` uint8 rows into `(c_f32 [..., 512], k_pe_f32 [..., 64])`."""
    lead = rows_u8.shape[:-1]
    fp8_vals = rows_u8[..., :512].contiguous().view(torch.float8_e4m3fn).float().reshape(*lead, 4, 128)
    scales = rows_u8[..., 512:528].contiguous().view(torch.float32).reshape(*lead, 4, 1)
    c_f32 = (fp8_vals * scales).reshape(*lead, 512)
    k_pe_f32 = rows_u8[..., 528:656].contiguous().view(torch.bfloat16).float().reshape(*lead, 64)
    return c_f32, k_pe_f32


def sparse_mla_fwd_fp8_ds_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    valid_counts: Optional[torch.Tensor] = None,
    sm_scale: float = 192.0**-0.5,
    block_stride_bytes: Optional[int] = None,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32 reference for `sparse_mla_fwd_fp8_ds` (656B/token `fp8_ds_mla`)."""
    t_total, num_heads, _ = q.shape
    dev = q.device
    kv_u8 = kv_cache.view(torch.uint8)
    bsb = int(kv_u8.stride(0)) if block_stride_bytes is None else int(block_stride_bytes)
    bsr = int(kv_u8.size(1)) if block_stride_rows is None else int(block_stride_rows)
    kv_bytes = _as_byte_paged_view(kv_u8, _DS_ROW_BYTES, bsb)

    out_t = torch.zeros((t_total, num_heads, _MLA_DIM_V), dtype=torch.bfloat16, device=dev) if out is None else out
    lse_t = torch.full((t_total, num_heads), float("-inf"), dtype=torch.float32, device=dev) if out_lse is None else out_lse

    if t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    k_topk = physical_topk.size(1)
    q_f32 = q.float()
    vc_cpu = valid_counts.cpu().tolist() if valid_counts is not None else None

    for t in range(t_total):
        n_bound = k_topk if vc_cpu is None else max(0, min(k_topk, int(vc_cpu[t])))
        if n_bound == 0:
            out_t[t].zero_()
            if return_lse:
                lse_t[t].fill_(float("-inf"))
            continue

        row_idx = physical_topk[t, :n_bound]
        valid_mask = row_idx >= 0
        valid_idx = row_idx[valid_mask].to(torch.int64)
        if valid_idx.numel() == 0:
            out_t[t].zero_()
            if return_lse:
                lse_t[t].fill_(float("-inf"))
            continue

        blk = torch.div(valid_idx, bsr, rounding_mode="floor")
        off = valid_idx - blk * bsr
        rows_u8 = kv_bytes[blk, off]  # [N_valid, 656]
        c_f32, k_pe_f32 = _dequant_fp8_ds_rows(rows_u8)  # [N_valid, 512], [N_valid, 64]
        k_full = torch.cat([c_f32, k_pe_f32], dim=-1)    # [N_valid, 576]

        logits = (q_f32[t] @ k_full.transpose(0, 1)) * float(sm_scale)  # [H, N_valid]
        m = logits.amax(dim=-1, keepdim=True)
        exp_s = torch.exp(logits - m)
        sum_exp = exp_s.sum(dim=-1, keepdim=True)
        probs = exp_s / sum_exp
        out_f32 = probs @ c_f32  # [H, 512]
        out_t[t].copy_(out_f32.to(torch.bfloat16))
        if return_lse:
            lse_t[t].copy_((m + torch.log(sum_exp)).squeeze(-1))

    return (out_t, lse_t) if return_lse else out_t


def dense_mla_fwd_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    sm_scale: float = 192.0**-0.5,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    causal: bool = True,
    block_stride_bytes: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32 reference for `dense_mla_fwd` (Plain FP8 576B & BF16 1152B, causal & non-causal)."""
    fmt = KVCacheFormat(kv_format)
    dev = q.device
    b_size = seq_lens.size(0)
    is_4d = q.ndim == 4
    if is_4d:
        q_len = q.size(1)
        num_heads = q.size(2)
        q_4d = q
        out_shape: tuple[int, ...] = (b_size, q_len, num_heads, _MLA_DIM_V)
        lse_shape: tuple[int, ...] = (b_size, q_len, num_heads)
    else:
        t_total = q.size(0)
        num_heads = q.size(1)
        q_len = 0 if b_size == 0 else t_total // b_size
        q_4d = q.view(b_size, q_len, num_heads, _MLA_DIM_TOTAL)
        out_shape = (t_total, num_heads, _MLA_DIM_V)
        lse_shape = (t_total, num_heads)

    out_t = torch.zeros(out_shape, dtype=torch.bfloat16, device=dev) if out is None else out
    lse_t = torch.full(lse_shape, float("-inf"), dtype=torch.float32, device=dev) if out_lse is None else out_lse

    if b_size == 0 or q_len == 0:
        return (out_t, lse_t) if return_lse else out_t

    out_4d = out_t.view(b_size, q_len, num_heads, _MLA_DIM_V)
    lse_3d = lse_t.view(b_size, q_len, num_heads)

    block_size = kv_cache.size(1)
    row_bytes = _MLA_DIM_TOTAL if fmt == KVCacheFormat.FP8_E4M3 else _MLA_DIM_TOTAL * 2
    bsb = (
        int(kv_cache.stride(0) * kv_cache.element_size())
        if block_stride_bytes is None
        else int(block_stride_bytes)
    )
    kv_bytes = _as_byte_paged_view(kv_cache, row_bytes, bsb)

    qs = float(q_scale.float().reshape(()).item()) if (q.dtype == torch.float8_e4m3fn and q_scale is not None) else 1.0
    ks = float(k_scale.float().reshape(()).item()) if (fmt == KVCacheFormat.FP8_E4M3 and k_scale is not None) else 1.0

    q_f32 = q_4d.float() * qs
    seq_lens_cpu = seq_lens.cpu().tolist()
    max_blocks = block_table.size(1)

    for b in range(b_size):
        s_len = max(0, int(seq_lens_cpu[b]))
        eff_len = min(s_len, max_blocks * block_size)
        if eff_len > 0:
            k_pos = torch.arange(eff_len, device=dev, dtype=torch.int64)
            l_blk = torch.div(k_pos, block_size, rounding_mode="floor")
            t_off = k_pos - l_blk * block_size
            p_blk = block_table[b, l_blk].to(torch.int64)
            valid_k = p_blk >= 0
            p_blk_safe = p_blk.clamp(min=0)
            rows_u8 = kv_bytes[p_blk_safe, t_off]  # [eff_len, row_bytes]
            if fmt == KVCacheFormat.FP8_E4M3:
                kv_f32 = rows_u8.contiguous().view(torch.float8_e4m3fn).float() * ks
            else:
                kv_f32 = rows_u8.contiguous().view(torch.bfloat16).float()
        else:
            valid_k = torch.empty((0,), dtype=torch.bool, device=dev)
            kv_f32 = torch.empty((0, _MLA_DIM_TOTAL), dtype=torch.float32, device=dev)

        for qi in range(q_len):
            lim = max(0, s_len - q_len + 1 + qi) if causal else s_len
            lim = min(lim, eff_len)
            if lim == 0 or not bool(valid_k[:lim].any().item()):
                out_4d[b, qi].zero_()
                if return_lse:
                    lse_3d[b, qi].fill_(float("-inf"))
                continue

            mask = valid_k[:lim]
            k_active = kv_f32[:lim][mask]  # [N_valid, 576]
            v_active = k_active[:, :_MLA_DIM_V]
            logits = (q_f32[b, qi] @ k_active.transpose(0, 1)) * float(sm_scale)  # [H, N_valid]
            m = logits.amax(dim=-1, keepdim=True)
            exp_s = torch.exp(logits - m)
            sum_exp = exp_s.sum(dim=-1, keepdim=True)
            probs = exp_s / sum_exp
            out_4d[b, qi].copy_((probs @ v_active).to(torch.bfloat16))
            if return_lse:
                lse_3d[b, qi].copy_((m + torch.log(sum_exp)).squeeze(-1))

    return (out_t, lse_t) if return_lse else out_t


def merge_attn_states_ref(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32 reference for `merge_attn_states` matching `-inf`/`NaN` and in-place contracts."""
    dev = prefix_output.device
    t_total, num_heads, head_dim = prefix_output.shape
    out_t = torch.empty((t_total, num_heads, head_dim), dtype=prefix_output.dtype, device=dev) if out is None else out
    lse_t = torch.empty((t_total, num_heads), dtype=torch.float32, device=dev) if (return_lse and out_lse is None) else out_lse

    if t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    # Snapshot inputs first to guarantee exact in-place semantics even if out aliases prefix/suffix
    p_out_f = prefix_output.float().clone()
    s_out_f = suffix_output.float().clone()
    p_lse = prefix_lse.float().clone()
    s_lse = suffix_lse.float().clone()

    p_valid = torch.isfinite(p_lse)
    s_valid = torch.isfinite(s_lse)
    both_valid = p_valid & s_valid

    p_safe = torch.where(both_valid, p_lse, torch.zeros_like(p_lse))
    s_safe = torch.where(both_valid, s_lse, torch.zeros_like(s_lse))
    max_lse = torch.maximum(p_safe, s_safe)
    p_w = torch.exp(p_safe - max_lse)
    s_w = torch.exp(s_safe - max_lse)
    denom = p_w + s_w
    p_scale = (p_w / denom).unsqueeze(-1)
    s_scale = (s_w / denom).unsqueeze(-1)

    p_clean = torch.where(both_valid.unsqueeze(-1), p_out_f, torch.zeros_like(p_out_f))
    s_clean = torch.where(both_valid.unsqueeze(-1), s_out_f, torch.zeros_like(s_out_f))
    merged_both = p_clean * p_scale + s_clean * s_scale
    merged_lse_both = max_lse + torch.log(denom)

    only_p = (p_valid & ~s_valid).unsqueeze(-1)
    only_s = (~p_valid & s_valid).unsqueeze(-1)
    merged = torch.where(
        both_valid.unsqueeze(-1),
        merged_both,
        torch.where(only_p, p_out_f, torch.where(only_s, s_out_f, torch.zeros_like(p_out_f))),
    )
    out_t.copy_(merged.to(out_t.dtype))

    if return_lse:
        assert lse_t is not None
        neg_inf = torch.full_like(p_lse, float("-inf"))
        merged_lse = torch.where(
            both_valid,
            merged_lse_both,
            torch.where(p_valid & ~s_valid, p_lse, torch.where(~p_valid & s_valid, s_lse, neg_inf)),
        )
        lse_t.copy_(merged_lse)
        return out_t, lse_t

    return out_t
