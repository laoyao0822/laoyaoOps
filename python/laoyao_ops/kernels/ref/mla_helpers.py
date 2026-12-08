"""Pure PyTorch mathematical reference implementations for MLA cache, query, and value helpers."""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat

__all__ = [
    "mla_kv_cache_insert_ref",
    "mla_kv_gather_upconvert_ref",
    "mla_q_concat_quant_ref",
    "mla_value_gate_ref",
]


def mla_kv_cache_insert_ref(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    k_scale: Optional[torch.Tensor] = None,
) -> None:
    """Reference MLA paged KV cache insert supporting BF16, FP8_E4M3, and FP8_DS_MLA.

    Supports single-layer `[T, D]` and grouped multi-layer `[L, T, D]`, `int32`/`int64`
    `slot_mapping` (`slot < 0` skips), and arbitrary `block_stride_bytes` / `entry_stride_bytes`.
    """
    fmt = KVCacheFormat(kv_format)
    if fmt not in (KVCacheFormat.BF16, KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_DS_MLA):
        raise ValueError(f"unsupported MLA kv_format: {fmt}")

    grouped = kv_c.ndim == 3
    if grouped:
        num_layers, num_tokens, kv_dim = kv_c.shape
        rope_dim = k_pe.shape[2]
        block_size = kv_cache.shape[2]
    else:
        num_layers = 1
        num_tokens, kv_dim = kv_c.shape
        rope_dim = k_pe.shape[1]
        block_size = kv_cache.shape[1]

    if num_tokens == 0 or num_layers == 0:
        return

    kv_c_3d = kv_c if grouped else kv_c.unsqueeze(0)
    k_pe_3d = k_pe if grouped else k_pe.unsqueeze(0)
    cache_4d = kv_cache if grouped else kv_cache.unsqueeze(0)
    if slot_mapping.ndim == 1:
        slots_2d = slot_mapping.unsqueeze(0).expand(num_layers, num_tokens)
    else:
        slots_2d = slot_mapping

    slots_cpu = slots_2d.cpu().tolist()
    for l_idx in range(num_layers):
        if fmt == KVCacheFormat.FP8_E4M3 and k_scale is not None:
            if k_scale.ndim == 0 or k_scale.numel() == 1:
                scale_f = k_scale.float().reshape(())
            else:
                scale_f = k_scale[l_idx].float()
        else:
            scale_f = None

        for t_idx in range(num_tokens):
            slot = int(slots_cpu[l_idx][t_idx])
            if slot < 0:
                continue
            block_idx, block_off = divmod(slot, block_size)
            row_u8 = cache_4d[l_idx, block_idx, block_off].view(torch.uint8)
            c_vec = kv_c_3d[l_idx, t_idx]
            pe_vec = k_pe_3d[l_idx, t_idx]

            if fmt == KVCacheFormat.BF16:
                packed = torch.cat([c_vec, pe_vec], dim=0).contiguous()
                row_u8[: packed.numel() * 2].copy_(packed.view(torch.uint8))
            elif fmt == KVCacheFormat.FP8_E4M3:
                vals = torch.cat([c_vec, pe_vec], dim=0).float()
                if scale_f is not None:
                    vals = vals / scale_f
                q = torch.clamp(vals, -448.0, 448.0).to(torch.float8_e4m3fn)
                row_u8[: q.numel()].copy_(q.view(torch.uint8))
            else:
                num_tiles = kv_dim // 128
                tiles = c_vec.float().view(num_tiles, 128)
                amax = tiles.abs().amax(dim=-1)
                tile_scale = torch.clamp(amax / 448.0, min=1e-4)
                tile_scale = torch.exp2(torch.ceil(torch.log2(tile_scale)))
                q = (
                    torch.clamp(tiles / tile_scale.unsqueeze(-1), -448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(kv_dim)
                )
                row_u8[:kv_dim].copy_(q.view(torch.uint8))
                scale_end = kv_dim + num_tiles * 4
                row_u8[kv_dim:scale_end].copy_(tile_scale.to(torch.float32).contiguous().view(torch.uint8))
                if rope_dim > 0:
                    row_u8[scale_end : scale_end + rope_dim * 2].copy_(
                        pe_vec.contiguous().view(torch.uint8)
                    )


def mla_kv_gather_upconvert_ref(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_DS_MLA,
    k_scale: Optional[torch.Tensor] = None,
    kv_dim: int = 512,
    rope_dim: int = 64,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference paged MLA KV gather & upconversion to `[N_out, kv_dim + rope_dim]` BF16."""
    fmt = KVCacheFormat(kv_format)
    if fmt not in (KVCacheFormat.BF16, KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_DS_MLA):
        raise ValueError(f"unsupported MLA kv_format: {fmt}")

    n_out = token_to_seq.shape[0]
    total_dim = kv_dim + rope_dim
    out_buf = (
        torch.empty((n_out, total_dim), dtype=torch.bfloat16, device=kv_cache.device)
        if out is None
        else out
    )
    num_reqs = block_table.shape[0]
    if n_out == 0 or num_reqs == 0:
        return out_buf

    block_size = kv_cache.shape[1]
    max_blocks = block_table.shape[1]
    cu_cpu = cu_seq_lens.cpu().tolist()
    t2s_cpu = token_to_seq.cpu().tolist()
    bt_cpu = block_table.cpu().tolist()
    total_active = int(cu_cpu[num_reqs])

    scale_f = (
        k_scale.float().reshape(())
        if (fmt == KVCacheFormat.FP8_E4M3 and k_scale is not None)
        else None
    )

    for t in range(n_out):
        if t >= total_active:
            continue
        req_id = int(t2s_cpu[t])
        if req_id < 0 or req_id >= num_reqs:
            continue
        seq_start = int(cu_cpu[req_id])
        seq_end = int(cu_cpu[req_id + 1])
        if t < seq_start or t >= seq_end:
            continue
        pos = t - seq_start
        logical_block, block_off = divmod(pos, block_size)
        if logical_block >= max_blocks:
            continue
        physical_block = int(bt_cpu[req_id][logical_block])
        if physical_block < 0:
            continue

        row_u8 = kv_cache[physical_block, block_off].view(torch.uint8)
        if fmt == KVCacheFormat.BF16:
            out_buf[t].copy_(row_u8[: total_dim * 2].view(torch.bfloat16))
        elif fmt == KVCacheFormat.FP8_E4M3:
            vals = row_u8[:total_dim].view(torch.float8_e4m3fn).float()
            if scale_f is not None:
                vals = vals * scale_f
            out_buf[t].copy_(vals.to(torch.bfloat16))
        else:
            num_tiles = kv_dim // 128
            scale_end = kv_dim + num_tiles * 4
            q = row_u8[:kv_dim].view(torch.float8_e4m3fn).float().view(num_tiles, 128)
            scales = row_u8[kv_dim:scale_end].view(torch.float32)
            nope = (q * scales.unsqueeze(-1)).to(torch.bfloat16).view(kv_dim)
            out_buf[t, :kv_dim].copy_(nope)
            if rope_dim > 0:
                out_buf[t, kv_dim:].copy_(row_u8[scale_end : scale_end + rope_dim * 2].view(torch.bfloat16))

    return out_buf


def mla_q_concat_quant_ref(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    *,
    q_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference MLA query concatenation with optional static per-tensor FP8 E4M3FN quantization."""
    cat = torch.cat([q_nope, q_pe], dim=-1)
    if q_scale is not None:
        res = torch.clamp(cat.float() / q_scale.float().reshape(()), -448.0, 448.0).to(
            torch.float8_e4m3fn
        )
    else:
        res = cat
    if out is not None:
        out.copy_(res)
        return out
    return res


def mla_value_gate_ref(
    latent_out: torch.Tensor,
    w_uv: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    *,
    w_uv_transposed: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference MLA value projection (`W_UV`) and optional sigmoid output gate.

    Matches `mla_output_gate_ref` exact BF16 double rounding:
      `bf16(bf16(latent_out @ W_UV) * bf16(sigmoid(gate)))`.
    """
    t, h, _ = latent_out.shape
    w = w_uv.transpose(1, 2) if w_uv_transposed else w_uv
    v_dim = w.shape[2]
    if t == 0:
        res = torch.empty((0, h, v_dim), dtype=torch.bfloat16, device=latent_out.device)
    else:
        res = (
            torch.bmm(latent_out.transpose(0, 1).float(), w.float())
            .transpose(0, 1)
            .to(torch.bfloat16)
        )
        if gate is not None:
            g = gate.reshape(t, h, v_dim)
            res = res * torch.sigmoid(g)
    if out is not None:
        out.copy_(res)
        return out
    return res
