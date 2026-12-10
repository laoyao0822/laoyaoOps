"""Pure PyTorch mathematical reference for standard GQA Paged KV Cache Insert."""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops.kernels.ref.basic import rmsnorm_ref
from laoyao_ops.kernels.ref.rope import _apply_rope_3d_ref

__all__ = ["paged_kv_cache_insert_ref"]

_FP8_E4M3_MAX: float = 448.0


def _quant_e4m3_ref(
    x: torch.Tensor,
    scale: Optional[Union[torch.Tensor, float]],
    l_idx: int,
    grouped: bool,
    num_layers: int,
) -> torch.Tensor:
    vals = x.float()
    if scale is not None:
        if isinstance(scale, torch.Tensor):
            if scale.ndim == 0 or (scale.ndim == 1 and scale.size(0) == 1):
                s = scale.float().reshape(())
            elif grouped and scale.ndim == 1 and scale.size(0) == num_layers:
                s = scale[l_idx].float()
            else:
                raise ValueError(f"invalid cache scale shape {tuple(scale.shape)}")
        else:
            s = torch.tensor(float(scale), dtype=torch.float32, device=x.device)
        vals = vals / s
    return torch.clamp(vals, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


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
    k_cache_scale: Optional[Union[torch.Tensor, float]] = None,
    v_cache_scale: Optional[Union[torch.Tensor, float]] = None,
) -> None:
    """Reference PyTorch implementation of `paged_kv_cache_insert` (BF16 & FP8 E4M3)."""
    if kv is not None:
        if k is not None or v is not None:
            raise ValueError("provide either (k, v) or kv, not both")
        if kv.ndim == 4:
            k_4d, v_4d, grouped = kv[:, 0].unsqueeze(0), kv[:, 1].unsqueeze(0), False
        elif kv.ndim == 5:
            k_4d, v_4d, grouped = kv[:, :, 0].transpose(0, 1), kv[:, :, 1].transpose(0, 1), True
        else:
            raise ValueError(f"unsupported kv ndim={kv.ndim}")
    else:
        if k is None or v is None:
            raise ValueError("provide either (k, v) or kv")
        if k.ndim == 3:
            k_4d, v_4d, grouped = k.unsqueeze(0), v.unsqueeze(0), False
        elif k.ndim == 4:
            k_4d, v_4d, grouped = k, v, True
        else:
            raise ValueError(f"unsupported k ndim={k.ndim}")

    if kv_cache is not None:
        if k_cache is not None or v_cache is not None:
            raise ValueError("provide either kv_cache or (k_cache, v_cache), not both")
        kc_5d = kv_cache[:, :, 0] if grouped else kv_cache[:, 0].unsqueeze(0)
        vc_5d = kv_cache[:, :, 1] if grouped else kv_cache[:, 1].unsqueeze(0)
    else:
        if k_cache is None or v_cache is None:
            raise ValueError("provide either kv_cache or (k_cache, v_cache)")
        if k_cache.dtype != v_cache.dtype:
            raise ValueError(f"k_cache.dtype ({k_cache.dtype}) must equal v_cache.dtype ({v_cache.dtype})")
        kc_5d = k_cache if grouped else k_cache.unsqueeze(0)
        vc_5d = v_cache if grouped else v_cache.unsqueeze(0)

    if kc_5d.dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"unsupported cache dtype={kc_5d.dtype}")
    is_fp8_cache = kc_5d.dtype != torch.bfloat16
    if not is_fp8_cache and (k_cache_scale is not None or v_cache_scale is not None):
        raise ValueError("k_cache_scale and v_cache_scale are only valid for FP8 KV caches")
    if slot_mapping is None:
        raise ValueError("slot_mapping is required")

    num_layers, num_tokens, _, _ = k_4d.shape
    cache_page_size = kc_5d.size(2)
    eff_page_size = cache_page_size if page_size is None else page_size
    if eff_page_size != cache_page_size:
        raise ValueError(f"page_size ({eff_page_size}) != cache page dim ({cache_page_size})")

    if block_stride is not None:
        kc_5d, vc_5d = (
            torch.as_strided(
                c, c.shape, (c.stride(0), block_stride, *c.stride()[2:]), storage_offset=c.storage_offset()
            )
            for c in (kc_5d, vc_5d)
        )

    if num_tokens == 0 or num_layers == 0:
        return

    slots_2d = slot_mapping.unsqueeze(0).expand(num_layers, num_tokens) if slot_mapping.ndim == 1 else slot_mapping
    slots_cpu = slots_2d.cpu().tolist()
    kc_dst = kc_5d.view(torch.uint8) if is_fp8_cache else kc_5d
    vc_dst = vc_5d.view(torch.uint8) if is_fp8_cache else vc_5d

    for l_idx in range(num_layers):
        k_l, v_l = k_4d[l_idx], v_4d[l_idx]
        if k_norm_weight is not None:
            k_l = rmsnorm_ref(k_l, k_norm_weight[l_idx] if grouped else k_norm_weight, eps=rms_norm_eps)
        if positions is not None:
            assert cos_sin_cache is not None
            k_l = _apply_rope_3d_ref(k_l, positions, cos_sin_cache, cos_sin_cache.size(1), is_neox)
        if v_scale is not None:
            v_l = (v_l.float() * float(v_scale)).to(v_l.dtype)
        if is_fp8_cache:
            k_l = _quant_e4m3_ref(k_l, k_cache_scale, l_idx, grouped, num_layers)
            v_l = _quant_e4m3_ref(v_l, v_cache_scale, l_idx, grouped, num_layers)

        for t_idx in range(num_tokens):
            slot = int(slots_cpu[l_idx][t_idx])
            if slot < 0:
                continue
            blk, tok_off = divmod(slot, eff_page_size)
            kc_dst[l_idx, blk, tok_off].copy_(k_l[t_idx])
            vc_dst[l_idx, blk, tok_off].copy_(v_l[t_idx])
