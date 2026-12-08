"""Pure PyTorch mathematical reference implementations for DSA Indexer kernels.

Provides exact FP32 dequantization + ReLU + weighted head reduction reference for:
- `dsa_indexer_mqa_logits_prefill_ref`: Ragged compressed prefill MQA indexer logits
  supporting both `KVCacheFormat.MXFP4` (packed E2M1FN + int32 UE8M0x4) and
  `KVCacheFormat.FP8_E4M3` (E4M3FN + int32 UE8M0x4 or float32 per-key scales),
  both `float32` and `bfloat16` outputs, and arbitrary dynamic `(M, N, H, D, max_seqlen_k)`.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops.kernels.ref.moe import _ue8m0_to_f32_ref, dequantize_mxfp4_ref

__all__ = ["dsa_indexer_mqa_logits_prefill_ref"]


def _unpack_ue8m0_i32_to_u8(scales_i32: torch.Tensor, lead_shape: tuple[int, ...], num_groups: int) -> torch.Tensor:
    """View packed little-endian `int32` UE8M0x4 scales as `[..., num_groups]` `uint8`."""
    return scales_i32.contiguous().view(torch.uint8).reshape(*lead_shape, num_groups)


def _dequant_q_k_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    q_scales: Optional[torch.Tensor],
    fmt: KVCacheFormat,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize `(q, k)` to exact FP32 `[M, H, D]` and `[N, D]`."""
    m, h, d_bytes = q.shape
    n = k.shape[0]
    if fmt is KVCacheFormat.MXFP4:
        d = d_bytes * 2
        g = d // 32
        if q_scales is None:
            raise ValueError("dsa_indexer_mqa_logits_prefill_ref: q_scales is required for MXFP4")
        q_sf_u8 = _unpack_ue8m0_i32_to_u8(q_scales, (m, h), g)
        k_sf_u8 = _unpack_ue8m0_i32_to_u8(k_scales, (n,), g)
        q_f32 = dequantize_mxfp4_ref(q, q_sf_u8, swizzled=False)
        k_f32 = dequantize_mxfp4_ref(k, k_sf_u8, swizzled=False)
        return q_f32, k_f32

    if fmt is KVCacheFormat.FP8_E4M3:
        d = d_bytes
        g = d // 32
        q_f32 = q.float()
        if q_scales is not None:
            q_sf_u8 = _unpack_ue8m0_i32_to_u8(q_scales, (m, h), g)
            q_sf_f32 = _ue8m0_to_f32_ref(q_sf_u8)
            q_f32 = (q_f32.view(m, h, g, 32) * q_sf_f32.unsqueeze(-1)).view(m, h, d)

        k_f32 = k.float()
        if k_scales.dtype == torch.int32:
            k_sf_u8 = _unpack_ue8m0_i32_to_u8(k_scales, (n,), g)
            k_sf_f32 = _ue8m0_to_f32_ref(k_sf_u8)
            k_f32 = (k_f32.view(n, g, 32) * k_sf_f32.unsqueeze(-1)).view(n, d)
        elif k_scales.dtype == torch.float32:
            k_f32 = k_f32 * k_scales.reshape(n, 1)
        else:
            raise ValueError(f"Unsupported FP8 k_scales dtype: {k_scales.dtype}")
        return q_f32, k_f32

    raise ValueError(f"Unsupported kv_format={fmt!r}")


def dsa_indexer_mqa_logits_prefill_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    max_seqlen_k: Optional[int] = None,
    clean_logits: bool = True,
    out_dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 reference for `dsa_indexer_mqa_logits_prefill`.

    Computes for each `t in [0, M)` and `j in [0, max_seqlen_k)`:
      - `k_idx = cu_seqlen_ks[t] + j`
      - If `0 <= k_idx < min(cu_seqlen_ke[t], N)`:
          `out[t, j] = sum_{h=0}^{H-1} weights[t, h] * relu(dot(dequant(q[t, h]), dequant(k[k_idx])))`
      - Else if `clean_logits=True`:
          `out[t, j] = -inf`
    """
    fmt = KVCacheFormat(kv_format)
    m = q.shape[0]
    n = k.shape[0]
    dev = q.device

    if out is None:
        if max_seqlen_k is None:
            raise ValueError("max_seqlen_k is required when out is None")
        width = int(max_seqlen_k)
        result = torch.full((m, width), float("-inf"), dtype=out_dtype, device=dev)
    else:
        width = int(out.shape[1])
        if max_seqlen_k is not None and int(max_seqlen_k) != width:
            raise ValueError(f"out.shape[1]={width} does not match max_seqlen_k={max_seqlen_k}")
        result = out
        if clean_logits:
            result.fill_(float("-inf"))

    if m == 0 or width == 0:
        return result
    if n == 0:
        if clean_logits:
            result.fill_(float("-inf"))
        return result

    q_f32, k_f32 = _dequant_q_k_ref(q, k, k_scales, q_scales, fmt)
    w_f32 = weights.float()
    ks_list = cu_seqlen_ks.to(torch.int64).tolist()
    ke_list = cu_seqlen_ke.to(torch.int64).tolist()

    for t in range(m):
        ks = ks_list[t]
        ke = min(ke_list[t], n)
        s_c = max(ks, 0)
        if ke <= s_c:
            if clean_logits:
                result[t].fill_(float("-inf"))
            continue
        j_lo = s_c - ks
        j_hi = min(ke - ks, width)
        if j_lo >= j_hi:
            if clean_logits:
                result[t].fill_(float("-inf"))
            continue

        k_start = ks + j_lo
        k_end = ks + j_hi
        # [H, D] @ [D, K_valid] -> [H, K_valid]
        scores = torch.matmul(q_f32[t], k_f32[k_start:k_end].t())
        relu_scores = torch.relu(scores)
        # [1, H] @ [H, K_valid] -> [K_valid]
        row_logits = torch.matmul(w_f32[t : t + 1], relu_scores).squeeze(0)
        if clean_logits:
            result[t].fill_(float("-inf"))
        result[t, j_lo:j_hi] = row_logits.to(out_dtype)

    return result
