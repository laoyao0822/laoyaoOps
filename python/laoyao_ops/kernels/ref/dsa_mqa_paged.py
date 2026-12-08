"""Pure PyTorch mathematical reference for DSA Indexer Paged Decode & Verify MQA Logits.

Provides exact FP32-compute ground truth for `dsa_indexer_mqa_logits_paged` across both
`KVCacheFormat.FP8_E4M3` (132 B/tok block-planar, `mx_scale=True|False`) and
`KVCacheFormat.MXFP4` (68 B/tok block-planar, packed E2M1 + UE8M0x4), supporting arbitrary
`B >= 0`, `Q >= 1`, `H >= 1`, `block_size >= 1`, custom `block_stride_bytes`, causal verify,
per-token lengths, `clean_logits`, `skip_short_threshold`, `float32`/`bfloat16` outputs,
and optional order-preserving 8-key max `out_tops`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from laoyao_ops._core.dtypes import KVCacheFormat

__all__ = ["dsa_indexer_mqa_logits_paged_ref"]

_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _ue8m0_bytes_to_f32(e_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 UE8M0 exponent bytes to exact IEEE754 float32 scales."""
    e = e_u8.to(torch.int32)
    bits = torch.where(
        e == 0,
        torch.full_like(e, 0x00400000),  # 2^-127
        torch.where(
            e == 255,
            torch.full_like(e, 0x7FC00000),  # NaN
            e << 23,
        ),
    )
    return bits.view(torch.float32)


def _dequant_mxfp4(packed_u8: torch.Tensor, scales_i32: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1 `[..., 64]` uint8 + UE8M0x4 `[...]` int32 -> `[..., 128]` float32."""
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed_u8.device)
    lo = lut[(packed_u8 & 0x0F).to(torch.long)]
    hi = lut[((packed_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], 4, 32)
    sc_u32 = scales_i32.to(torch.int64) & 0xFFFFFFFF
    sc_bytes = torch.stack(
        [(sc_u32 >> (8 * i)) & 0xFF for i in range(4)],
        dim=-1,
    ).to(torch.uint8)
    scales = _ue8m0_bytes_to_f32(sc_bytes)
    return (vals * scales.unsqueeze(-1)).reshape(*packed_u8.shape[:-1], 128)


def _f32_to_order16_i32(vals: torch.Tensor) -> torch.Tensor:
    """Order-preserving 16-bit key (returned as int32 in [0, 65535]) matching BF16 ordering."""
    bf = vals.to(torch.bfloat16)
    raw = bf.view(torch.int16).to(torch.int32) & 0xFFFF
    raw = torch.where(raw == 0x8000, torch.zeros_like(raw), raw)
    flip = torch.where(
        (raw & 0x8000) != 0,
        torch.full_like(raw, 0xFFFF),
        torch.full_like(raw, 0x8000),
    )
    return raw ^ flip


def dsa_indexer_mqa_logits_paged_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Optional[KVCacheFormat | str] = None,
    next_n: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    clean_logits: bool = True,
    skip_short_threshold: int = 0,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    out_tops: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for `dsa_indexer_mqa_logits_paged`."""
    kv_view = kv_cache.squeeze(2) if (kv_cache.ndim == 4 and kv_cache.shape[2] == 1) else kv_cache
    if kv_format is not None:
        fmt = KVCacheFormat(kv_format)
    elif q.dtype == torch.float8_e4m3fn:
        fmt = KVCacheFormat.FP8_E4M3
    else:
        fmt = KVCacheFormat.MXFP4
    is_fp4 = fmt == KVCacheFormat.MXFP4

    dev = q.device
    num_blocks, block_size, _ = kv_view.shape
    b_size, max_num_blocks = block_table.shape

    if q.ndim == 4:
        q_len, num_heads = q.shape[1], q.shape[2]
        q_4d = q
    else:
        q_len = next_n if next_n is not None else (1 if b_size == 0 else q.shape[0] // b_size)
        num_heads = q.shape[1]
        if b_size == 0:
            q_4d = torch.empty((0, q_len, num_heads, q.shape[2]), dtype=q.dtype, device=dev)
        else:
            q_4d = torch.as_strided(
                q,
                (b_size, q_len, num_heads, q.shape[2]),
                (q_len * q.stride(0), q.stride(0), q.stride(1), q.stride(2)),
                storage_offset=q.storage_offset(),
            )

    if weights.ndim == 3:
        w_3d = weights.float()
    else:
        w_3d = weights.float().reshape(b_size, q_len, num_heads)

    if is_fp4:
        assert q_scales is not None
        if q_scales.ndim == 3:
            qsc_3d = q_scales
        else:
            qsc_3d = torch.as_strided(
                q_scales,
                (b_size, q_len, num_heads),
                (q_len * q_scales.stride(0), q_scales.stride(0), q_scales.stride(1)),
                storage_offset=q_scales.storage_offset(),
            )
    else:
        qsc_3d = None

    if out is not None:
        max_logits_len = out.shape[1]
        target_dtype = out.dtype
        out_buf = out
    else:
        target_dtype = torch.float32 if out_dtype is None else out_dtype
        max_logits_len = (max_num_blocks * block_size) if max_seqlen_k is None else int(max_seqlen_k)
        out_buf = torch.empty((b_size * q_len, max_logits_len), dtype=target_dtype, device=dev)

    tops_cols = (max_logits_len + 7) // 8
    if b_size == 0 or max_logits_len == 0:
        return out_buf

    if per_token_seq_lens is not None:
        ptl = per_token_seq_lens.reshape(b_size, q_len).to(torch.int32)
    elif context_lens.ndim == 2:
        ptl = context_lens.to(torch.int32)
    else:
        ctx = context_lens.to(torch.int32).unsqueeze(1)  # [B, 1]
        if causal_verify:
            offs = torch.arange(q_len, dtype=torch.int32, device=dev).unsqueeze(0)
            ptl = torch.clamp(ctx - q_len + 1 + offs, min=0)
        else:
            ptl = torch.clamp(ctx.expand(b_size, q_len), min=0)

    row_bytes = 64 if is_fp4 else 128

    for b in range(b_size):
        req_lens = [max(0, int(ptl[b, t].item())) for t in range(q_len)]
        full_max = max(req_lens) if req_lens else 0
        if skip_short_threshold > 0 and full_max <= skip_short_threshold:
            continue

        clamped_lens = [min(v, max_logits_len) for v in req_lens]
        req_valid_max = max(clamped_lens) if clamped_lens else 0

        if req_valid_max > 0:
            num_pages_needed = (req_valid_max + block_size - 1) // block_size
            pages_k = []
            pages_sc = []
            for pg_idx in range(num_pages_needed):
                phys = int(block_table[b, pg_idx].item()) if pg_idx < max_num_blocks else 0
                if phys < 0 or phys >= num_blocks:
                    phys = 0
                blk = kv_view[phys].reshape(-1)  # contiguous [block_size * entry_bytes]
                data_part = blk[: block_size * row_bytes]
                sc_bytes = blk[block_size * row_bytes : block_size * (row_bytes + 4)].clone()
                if is_fp4:
                    k_packed = data_part.view(block_size, 64)
                    k_sc_i32 = sc_bytes.view(torch.int32)
                    pages_k.append(_dequant_mxfp4(k_packed, k_sc_i32))
                else:
                    k_f32 = data_part.view(torch.float8_e4m3fn).view(block_size, 128).float()
                    if mx_scale:
                        k_sc_f32 = _ue8m0_bytes_to_f32(sc_bytes.view(block_size, 4)[:, 0])
                    else:
                        k_sc_f32 = sc_bytes.view(torch.float32)
                    pages_k.append(k_f32)
                    pages_sc.append(k_sc_f32)

            k_all = torch.cat(pages_k, dim=0)[:req_valid_max]  # [req_valid_max, 128]
            k_scale_all = None if is_fp4 else torch.cat(pages_sc, dim=0)[:req_valid_max]

            if is_fp4:
                assert qsc_3d is not None
                q_req = _dequant_mxfp4(q_4d[b], qsc_3d[b])  # [Q, H, 128]
            else:
                q_req = q_4d[b].float()  # [Q, H, 128]

            # [Q, H, 128] @ [128, req_valid_max] -> [Q, H, req_valid_max]
            dots = torch.einsum("qhd,kd->qhk", q_req, k_all)
            weighted = (F.relu(dots) * w_3d[b].unsqueeze(-1)).sum(dim=1)  # [Q, req_valid_max]
            if not is_fp4:
                assert k_scale_all is not None
                weighted = weighted * k_scale_all.unsqueeze(0)
        else:
            weighted = None

        for t in range(q_len):
            row_idx = b * q_len + t
            vlen = clamped_lens[t]

            if clean_logits:
                out_buf[row_idx].fill_(float("-inf"))

            if vlen > 0:
                assert weighted is not None
                vals_f32 = weighted[t, :vlen]
                if target_dtype == torch.bfloat16:
                    bf_vals = vals_f32.to(torch.bfloat16)
                    # Normalize -0.0 -> +0.0 to match kernel exact BF16 representation.
                    bf_bits = bf_vals.view(torch.int16)
                    bf_bits = torch.where(bf_bits == -32768, torch.zeros_like(bf_bits), bf_bits)
                    out_buf[row_idx, :vlen].copy_(bf_bits.view(torch.bfloat16))
                else:
                    out_buf[row_idx, :vlen].copy_(vals_f32)

            if out_tops is not None:
                if clean_logits:
                    out_tops[row_idx].zero_()
                if vlen > 0:
                    assert weighted is not None
                    keys_i32 = _f32_to_order16_i32(weighted[t, :vlen])
                    # Pad to multiple of 8 with 0 (masked sentinel).
                    n_groups = (vlen + 7) // 8
                    pad_len = n_groups * 8 - vlen
                    if pad_len > 0:
                        keys_i32 = torch.cat(
                            (keys_i32, torch.zeros(pad_len, dtype=torch.int32, device=dev)),
                            dim=0,
                        )
                    tops_u16 = keys_i32.view(n_groups, 8).amax(dim=1).to(torch.uint16)
                    out_tops[row_idx, :n_groups].copy_(tops_u16)
                    # Within the scored 128-key tiles, masked groups past vlen are also 0.
                    scored_groups = min(((req_valid_max + 127) // 128) * 16, tops_cols)
                    if scored_groups > n_groups:
                        out_tops[row_idx, n_groups:scored_groups].zero_()

    return out_buf
