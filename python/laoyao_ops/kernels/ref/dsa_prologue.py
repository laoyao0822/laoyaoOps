"""Pure PyTorch mathematical reference implementations for Phase 2 DSA Prologue & Indexer ops.

Provides bit-exact / FP32 ground-truth references matching `k31p-laoyao` (`dsa_indexer.py`,
`dsa_indexer_mxfp4.py`, `csrc/cache_kernels.cu`) for all 4 operators:
- `dsa_fused_prologue_ref`          (P2-01)
- `dsa_indexer_k_quant_insert_ref`  (P2-02)
- `dsa_indexer_k_gather_ref`        (P2-03)
- `dsa_indexer_q_quant_fold_ref`    (P2-04)

Also includes `dequantize_mxfp4_indexer_ref` for test inspection and validation.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat

__all__ = [
    "dsa_fused_prologue_ref",
    "dsa_indexer_k_quant_insert_ref",
    "dsa_indexer_k_gather_ref",
    "dsa_indexer_q_quant_fold_ref",
    "dequantize_mxfp4_indexer_ref",
]

_FP8_MAX: float = 448.0
_MXFP4_MAX: float = 6.0
_MXFP4_FLOOR: float = 6.0 * (2.0**-126)


def _resolve_fmt(fmt: Union[KVCacheFormat, str]) -> KVCacheFormat:
    return fmt if isinstance(fmt, KVCacheFormat) else KVCacheFormat(fmt)


def _ue8m0_fp8_scale_ref(amax: torch.Tensor, amax_floor: float) -> torch.Tensor:
    s = torch.clamp(amax, min=amax_floor) / _FP8_MAX
    return torch.exp2(torch.ceil(torch.log2(s)))


def _ds_mla_tile_scale_ref(amax: torch.Tensor) -> torch.Tensor:
    s = torch.clamp(amax / _FP8_MAX, min=1e-4)
    return torch.exp2(torch.ceil(torch.log2(s)))


def _pack_ue8m0_x4_bytes_ref(scale: torch.Tensor) -> torch.Tensor:
    """Encode positive power-of-two FP32 scale(s) `[...]` as `[..., 4]` uint8 (UE8M0 x 4)."""
    exp = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return exp.unsqueeze(-1).expand(*exp.shape, 4).contiguous()


def _rmsnorm_bf16_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(torch.bfloat16)


def _index_k_layernorm_bf16_ref(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """LayerNorm in FP32, rounded to BF16 and cast back to FP32 (matching unfused path)."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    diff = xf - mean
    rstd = torch.rsqrt((diff * diff).mean(dim=-1, keepdim=True) + eps)
    return (diff * rstd * weight.float() + bias.float()).to(torch.bfloat16).float()


def _mxfp4_quant_f32_ref(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP4 quantization matching `dsa_indexer_mxfp4._mxfp4_quant`.

    Args:
        x_f32: `[..., D]` float32 (`D % 32 == 0`).

    Returns:
        `(packed [..., D // 2] uint8, ue8m0 [..., D // 32] uint8)` where even element is
        in the low nibble and odd element is in the high nibble, and scale is floored at
        `6 * 2^-126` (`ue8m0 >= 1`).
    """
    lead = x_f32.shape[:-1]
    d = x_f32.shape[-1]
    g = d // 32
    xg = x_f32.reshape(*lead, g, 32)
    amax = xg.abs().amax(dim=-1)
    log2_s = torch.ceil(torch.log2(torch.clamp(amax, min=_MXFP4_FLOOR) / _MXFP4_MAX))
    log2_s = torch.clamp(log2_s, min=-127.0, max=127.0)
    inv_scale = 1.0 / torch.exp2(log2_s)
    ue8m0 = (log2_s + 127.0).to(torch.uint8)

    scaled = xg * inv_scale.unsqueeze(-1)
    sign_bit = torch.signbit(scaled).to(torch.uint8) << 3
    mag = scaled.abs()

    # Round-to-nearest-even (tie to even LSB) to E2M1FN {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > 0.25, torch.full_like(code, 1), code)
    code = torch.where(mag >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > 2.50, torch.full_like(code, 5), code)
    code = torch.where(mag >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(mag > 5.00, torch.full_like(code, 7), code)

    nibbles = (sign_bit | code).reshape(*lead, d // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed, ue8m0


def dequantize_mxfp4_indexer_ref(
    packed_u8: torch.Tensor, ue8m0_u8: torch.Tensor
) -> torch.Tensor:
    """Dequantize MXFP4 `[..., D // 2]` uint8 + `[..., D // 32]` uint8 UE8M0 to FP32 `[..., D]`."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed_u8.device,
    )
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*packed_u8.shape[:-1], -1)
    scales = torch.exp2(ue8m0_u8.to(torch.float32) - 127.0)
    g = ue8m0_u8.shape[-1]
    return (vals.reshape(*vals.shape[:-1], g, 32) * scales.unsqueeze(-1)).reshape_as(vals)


def _block_planar_view(cache_u8: torch.Tensor, block_idx: int) -> torch.Tensor:
    """Return zero-copy 1D byte view `[block_size * entry_bytes]` of block `block_idx`."""
    block_size, entry_bytes = cache_u8.shape[1], cache_u8.shape[2]
    blk = cache_u8[block_idx]
    return torch.as_strided(blk, (block_size * entry_bytes,), (1,))


def _insert_index_k_rows_ref(
    index_k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    index_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_format: KVCacheFormat,
    mx_scale: bool,
    num_tokens: int,
) -> None:
    if num_tokens == 0:
        return
    u8 = index_cache.view(torch.uint8)
    block_size = u8.shape[1]
    head_dim = index_k.shape[1]
    num_slots = slot_mapping.shape[0]
    slots_cpu = slot_mapping[: min(num_tokens, num_slots)].to(torch.int64).tolist()

    y_all = _index_k_layernorm_bf16_ref(index_k[:num_tokens], k_norm_weight, k_norm_bias, eps)

    if kv_format == KVCacheFormat.MXFP4:
        packed_all, ue8m0_all = _mxfp4_quant_f32_ref(y_all)
        data_bytes = head_dim // 2
        scale_bytes = head_dim // 32
        for tok, slot in enumerate(slots_cpu):
            if slot < 0:
                continue
            blk = _block_planar_view(u8, slot // block_size)
            tok_off = slot % block_size
            blk[tok_off * data_bytes : (tok_off + 1) * data_bytes].copy_(packed_all[tok])
            s_base = block_size * data_bytes + tok_off * scale_bytes
            blk[s_base : s_base + scale_bytes].copy_(ue8m0_all[tok])
    else:
        amax = y_all.abs().amax(dim=-1)
        scales = _ue8m0_fp8_scale_ref(amax, 1e-4)
        q_all = torch.clamp(y_all / scales.unsqueeze(-1), -_FP8_MAX, _FP8_MAX).to(
            torch.float8_e4m3fn
        ).view(torch.uint8)
        if mx_scale:
            scale_bytes_all = _pack_ue8m0_x4_bytes_ref(scales)
        else:
            scale_bytes_all = scales.contiguous().view(torch.uint8).view(num_tokens, 4)
        for tok, slot in enumerate(slots_cpu):
            if slot < 0:
                continue
            blk = _block_planar_view(u8, slot // block_size)
            tok_off = slot % block_size
            blk[tok_off * head_dim : (tok_off + 1) * head_dim].copy_(q_all[tok])
            s_base = block_size * head_dim + tok_off * 4
            blk[s_base : s_base + 4].copy_(scale_bytes_all[tok])


# ---------------------------------------------------------------------------
# 1. dsa_fused_prologue_ref (P2-01)
# ---------------------------------------------------------------------------


def dsa_fused_prologue_ref(
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    topk_indices_buffer: Optional[torch.Tensor] = None,
    mla_cache: Optional[torch.Tensor] = None,
    mla_slot_mapping: Optional[torch.Tensor] = None,
    index_cache: Optional[torch.Tensor] = None,
    index_slot_mapping: Optional[torch.Tensor] = None,
    *,
    mla_kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    index_kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    mla_k_scale: Optional[torch.Tensor] = None,
    index_mx_scale: bool = True,
    k_norm_eps: Optional[float] = None,
    out_q: Optional[torch.Tensor] = None,
    out_kv: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for `dsa_fused_prologue`."""
    mla_fmt = _resolve_fmt(mla_kv_format)
    idx_fmt = _resolve_fmt(index_kv_format)
    t_tokens = q_c.shape[0]
    kv_dim = kv_c.shape[1]
    rope_dim = k_pe.shape[1]
    k_eps = eps if k_norm_eps is None else k_norm_eps

    q_normed = _rmsnorm_bf16_ref(q_c, q_norm_weight, eps)
    kv_normed = _rmsnorm_bf16_ref(kv_c, kv_norm_weight, eps)

    if out_q is not None:
        out_q.copy_(q_normed)
        q_ret = out_q
    else:
        q_ret = q_normed

    if out_kv is not None:
        out_kv.copy_(kv_normed)
        kv_ret = out_kv
    else:
        kv_ret = kv_normed

    if t_tokens == 0:
        return q_ret, kv_ret

    if topk_indices_buffer is not None:
        topk_indices_buffer[:t_tokens].fill_(-1)

    if mla_cache is not None and mla_slot_mapping is not None:
        mla_u8 = mla_cache.view(torch.uint8)
        block_size = mla_u8.shape[1]
        num_mla_slots = mla_slot_mapping.shape[0]
        slots_cpu = mla_slot_mapping[: min(t_tokens, num_mla_slots)].to(torch.int64).tolist()

        if mla_fmt == KVCacheFormat.FP8_E4M3:
            k_scale = 1.0 if mla_k_scale is None else float(mla_k_scale.reshape(()).item())
            kv_q = torch.clamp(kv_normed.float() / k_scale, -_FP8_MAX, _FP8_MAX).to(
                torch.float8_e4m3fn
            ).view(torch.uint8)
            pe_q = torch.clamp(k_pe.float() / k_scale, -_FP8_MAX, _FP8_MAX).to(
                torch.float8_e4m3fn
            ).view(torch.uint8)
            for tok, slot in enumerate(slots_cpu):
                if slot < 0:
                    continue
                entry = mla_u8[slot // block_size, slot % block_size]
                entry[:kv_dim].copy_(kv_q[tok])
                if rope_dim > 0:
                    entry[kv_dim : kv_dim + rope_dim].copy_(pe_q[tok])
        elif mla_fmt == KVCacheFormat.FP8_DS_MLA:
            num_tiles = kv_dim // 128
            tiles = kv_normed.float().view(t_tokens, num_tiles, 128)
            amax = tiles.abs().amax(dim=-1)
            scales = _ds_mla_tile_scale_ref(amax)
            kv_q = torch.clamp(tiles / scales.unsqueeze(-1), -_FP8_MAX, _FP8_MAX).to(
                torch.float8_e4m3fn
            ).view(torch.uint8).reshape(t_tokens, kv_dim)
            scale_u8 = scales.contiguous().view(torch.uint8).reshape(t_tokens, num_tiles * 4)
            pe_u8 = k_pe.contiguous().view(torch.uint8).reshape(t_tokens, rope_dim * 2)
            for tok, slot in enumerate(slots_cpu):
                if slot < 0:
                    continue
                entry = mla_u8[slot // block_size, slot % block_size]
                entry[:kv_dim].copy_(kv_q[tok])
                entry[kv_dim : kv_dim + num_tiles * 4].copy_(scale_u8[tok])
                if rope_dim > 0:
                    entry[kv_dim + num_tiles * 4 : kv_dim + num_tiles * 4 + rope_dim * 2].copy_(
                        pe_u8[tok]
                    )
        elif mla_fmt == KVCacheFormat.BF16:
            kv_u8 = kv_normed.contiguous().view(torch.uint8).reshape(t_tokens, kv_dim * 2)
            pe_u8 = k_pe.contiguous().view(torch.uint8).reshape(t_tokens, rope_dim * 2)
            for tok, slot in enumerate(slots_cpu):
                if slot < 0:
                    continue
                entry = mla_u8[slot // block_size, slot % block_size]
                entry[: kv_dim * 2].copy_(kv_u8[tok])
                if rope_dim > 0:
                    entry[kv_dim * 2 : (kv_dim + rope_dim) * 2].copy_(pe_u8[tok])
        else:
            raise ValueError(f"Unsupported mla_kv_format={mla_fmt!r}")

    if index_cache is not None and index_slot_mapping is not None:
        _insert_index_k_rows_ref(
            index_k,
            k_norm_weight,
            k_norm_bias,
            k_eps,
            index_cache,
            index_slot_mapping,
            idx_fmt,
            index_mx_scale,
            t_tokens,
        )

    return q_ret, kv_ret


# ---------------------------------------------------------------------------
# 2. dsa_indexer_k_quant_insert_ref (P2-02)
# ---------------------------------------------------------------------------


def dsa_indexer_k_quant_insert_ref(
    index_k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    index_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    mx_scale: bool = True,
    topk_indices_buffer: Optional[torch.Tensor] = None,
    num_tokens: Optional[int] = None,
) -> None:
    """Pure PyTorch reference for `dsa_indexer_k_quant_insert`."""
    idx_fmt = _resolve_fmt(kv_format)
    t_tokens = index_k.shape[0] if num_tokens is None else num_tokens
    if t_tokens == 0:
        return
    if topk_indices_buffer is not None:
        topk_indices_buffer[:t_tokens].fill_(-1)
    _insert_index_k_rows_ref(
        index_k,
        k_norm_weight,
        k_norm_bias,
        eps,
        index_cache,
        slot_mapping,
        idx_fmt,
        mx_scale,
        t_tokens,
    )


# ---------------------------------------------------------------------------
# 3. dsa_indexer_k_gather_ref (P2-03)
# ---------------------------------------------------------------------------


def dsa_indexer_k_gather_ref(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    out_k: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for `dsa_indexer_k_gather`."""
    idx_fmt = _resolve_fmt(kv_format)
    u8 = kv_cache.view(torch.uint8)
    block_size, entry_bytes = u8.shape[1], u8.shape[2]
    if idx_fmt == KVCacheFormat.MXFP4:
        scale_bytes = entry_bytes // 17
        data_bytes = scale_bytes * 16
        default_k_dtype = torch.uint8
    else:
        data_bytes = entry_bytes - 4
        scale_bytes = 4
        default_k_dtype = torch.float8_e4m3fn

    num_tokens = token_to_seq.shape[0]
    num_reqs = block_table.shape[0]
    max_blocks = block_table.shape[1]
    dev = kv_cache.device

    ok = torch.zeros((num_tokens, data_bytes), dtype=default_k_dtype, device=dev) if out_k is None else out_k
    if out_scale is None:
        if scale_bytes == 4:
            os = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
        else:
            os = torch.zeros((num_tokens, scale_bytes), dtype=torch.uint8, device=dev)
    else:
        os = out_scale

    if num_tokens == 0 or num_reqs == 0:
        return ok, os

    ok_u8 = ok.view(torch.uint8)
    os_u8 = os.view(-1).view(torch.uint8).view(num_tokens, scale_bytes)

    cu_cpu = cu_seq_lens.tolist()
    t2s_cpu = token_to_seq.tolist()
    bt_cpu = block_table.tolist()
    sl_cpu = seq_lens.tolist() if seq_lens is not None else None

    for tok in range(num_tokens):
        req = t2s_cpu[tok]
        if req < 0 or req >= num_reqs:
            continue
        seq_start = cu_cpu[req]
        req_len = sl_cpu[req] if sl_cpu is not None else (cu_cpu[req + 1] - seq_start)
        in_seq_pos = tok - seq_start
        if in_seq_pos < 0 or in_seq_pos >= req_len:
            continue
        logical_blk = in_seq_pos // block_size
        if logical_blk >= max_blocks:
            continue
        phys_blk = bt_cpu[req][logical_blk]
        if phys_blk < 0:
            continue
        blk = _block_planar_view(u8, phys_blk)
        tok_off = in_seq_pos % block_size
        ok_u8[tok].copy_(blk[tok_off * data_bytes : (tok_off + 1) * data_bytes])
        s_base = block_size * data_bytes + tok_off * scale_bytes
        os_u8[tok].copy_(blk[s_base : s_base + scale_bytes])

    return ok, os


# ---------------------------------------------------------------------------
# 4. dsa_indexer_q_quant_fold_ref (P2-04)
# ---------------------------------------------------------------------------


def dsa_indexer_q_quant_fold_ref(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float = 0.015625,
    *,
    quant_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    padded_num_heads: Optional[int] = None,
    out_q: Optional[torch.Tensor] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_q_scale: Optional[torch.Tensor] = None,
) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pure PyTorch reference for `dsa_indexer_q_quant_fold`."""
    q_fmt = _resolve_fmt(quant_format)
    t_tokens, num_heads, head_dim = index_q.shape
    pad_heads = num_heads if padded_num_heads is None else padded_num_heads
    dev = index_q.device

    ow = torch.zeros((t_tokens, pad_heads), dtype=torch.float32, device=dev) if out_weights is None else out_weights
    ow.zero_()

    if q_fmt == KVCacheFormat.FP8_E4M3:
        oq = (
            torch.zeros((t_tokens, pad_heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
            if out_q is None
            else out_q
        )
        oq.view(torch.uint8).zero_()
        if t_tokens == 0:
            return oq, ow
        qf = index_q.float()
        amax = qf.abs().amax(dim=-1)
        scale = _ue8m0_fp8_scale_ref(amax, 1e-10)
        q_fp8 = torch.clamp(qf / scale.unsqueeze(-1), -_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        oq[:, :num_heads, :].copy_(q_fp8)
        ow[:, :num_heads].copy_(index_weights.float() * scale * float(weight_scale))
        return oq, ow

    packed_dim = head_dim // 2
    num_groups = head_dim // 32
    oq = (
        torch.zeros((t_tokens, pad_heads, packed_dim), dtype=torch.uint8, device=dev)
        if out_q is None
        else out_q
    )
    oq.zero_()
    if out_q_scale is None:
        if num_groups == 4:
            oqs = torch.zeros((t_tokens, pad_heads), dtype=torch.int32, device=dev)
        else:
            oqs = torch.zeros((t_tokens, pad_heads, num_groups), dtype=torch.uint8, device=dev)
    else:
        oqs = out_q_scale
        oqs.zero_()

    if t_tokens == 0:
        return oq, oqs, ow

    packed, ue8m0 = _mxfp4_quant_f32_ref(index_q.float())
    oq[:, :num_heads, :].copy_(packed)
    os_u8 = oqs.view(-1).view(torch.uint8).view(t_tokens, pad_heads, num_groups)
    os_u8[:, :num_heads, :].copy_(ue8m0)
    ow[:, :num_heads].copy_(index_weights.float() * float(weight_scale))
    return oq, oqs, ow
