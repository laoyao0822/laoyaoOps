"""Pure PyTorch mathematical reference for standard GQA Paged KV Cache Insert."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops.kernels.ref.basic import rmsnorm_ref
from laoyao_ops.kernels.ref.rope import _apply_rope_3d_ref

__all__ = ["paged_kv_cache_insert_ref"]


def paged_kv_cache_insert_ref(
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    *,
    kv: Optional[torch.Tensor] = None,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    block_stride: Optional[int] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    rms_norm_eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    is_neox: bool = True,
    v_scale: Optional[float] = None,
) -> None:
    """Reference PyTorch implementation of `paged_kv_cache_insert`."""
    if kv is not None:
        if k is not None or v is not None:
            raise ValueError("provide either (k, v) or kv, not both")
        if kv.ndim == 4:
            k_4d = kv[:, 0].unsqueeze(0)
            v_4d = kv[:, 1].unsqueeze(0)
            grouped = False
        elif kv.ndim == 5:
            k_4d = kv[:, :, 0].transpose(0, 1)
            v_4d = kv[:, :, 1].transpose(0, 1)
            grouped = True
        else:
            raise ValueError(f"unsupported kv ndim={kv.ndim}")
    else:
        if k is None or v is None:
            raise ValueError("provide either (k, v) or kv")
        if k.ndim == 3:
            k_4d = k.unsqueeze(0)
            v_4d = v.unsqueeze(0)
            grouped = False
        elif k.ndim == 4:
            k_4d = k
            v_4d = v
            grouped = True
        else:
            raise ValueError(f"unsupported k ndim={k.ndim}")

    if kv_cache is not None:
        if k_cache is not None or v_cache is not None:
            raise ValueError("provide either kv_cache or (k_cache, v_cache), not both")
        if grouped:
            kc_5d = kv_cache[:, :, 0]
            vc_5d = kv_cache[:, :, 1]
        else:
            kc_5d = kv_cache[:, 0].unsqueeze(0)
            vc_5d = kv_cache[:, 1].unsqueeze(0)
    else:
        if k_cache is None or v_cache is None:
            raise ValueError("provide either kv_cache or (k_cache, v_cache)")
        kc_5d = k_cache if grouped else k_cache.unsqueeze(0)
        vc_5d = v_cache if grouped else v_cache.unsqueeze(0)

    if slot_mapping is None:
        raise ValueError("slot_mapping is required")

    num_layers, num_tokens, _, _ = k_4d.shape
    cache_page_size = kc_5d.size(2)
    eff_page_size = cache_page_size if page_size is None else page_size
    if eff_page_size != cache_page_size:
        raise ValueError(f"page_size ({eff_page_size}) != cache page dim ({cache_page_size})")

    if block_stride is not None:
        kc_5d = torch.as_strided(
            kc_5d,
            kc_5d.shape,
            (kc_5d.stride(0), block_stride, kc_5d.stride(2), kc_5d.stride(3), kc_5d.stride(4)),
            storage_offset=kc_5d.storage_offset(),
        )
        vc_5d = torch.as_strided(
            vc_5d,
            vc_5d.shape,
            (vc_5d.stride(0), block_stride, vc_5d.stride(2), vc_5d.stride(3), vc_5d.stride(4)),
            storage_offset=vc_5d.storage_offset(),
        )

    if num_tokens == 0 or num_layers == 0:
        return

    if slot_mapping.ndim == 1:
        slots_2d = slot_mapping.unsqueeze(0).expand(num_layers, num_tokens)
    else:
        slots_2d = slot_mapping
    slots_cpu = slots_2d.cpu().tolist()

    for l_idx in range(num_layers):
        k_l = k_4d[l_idx]
        v_l = v_4d[l_idx]

        if k_norm_weight is not None:
            w_l = k_norm_weight[l_idx] if grouped else k_norm_weight
            k_l = rmsnorm_ref(k_l, w_l, eps=rms_norm_eps)

        if positions is not None:
            assert cos_sin_cache is not None
            rotary_dim = cos_sin_cache.size(1)
            k_l = _apply_rope_3d_ref(k_l, positions, cos_sin_cache, rotary_dim, is_neox)

        if v_scale is not None:
            v_l = (v_l.float() * float(v_scale)).to(v_l.dtype)

        for t_idx in range(num_tokens):
            slot = int(slots_cpu[l_idx][t_idx])
            if slot < 0:
                continue
            blk, tok_off = divmod(slot, eff_page_size)
            kc_5d[l_idx, blk, tok_off].copy_(k_l[t_idx])
            vc_5d[l_idx, blk, tok_off].copy_(v_l[t_idx])
