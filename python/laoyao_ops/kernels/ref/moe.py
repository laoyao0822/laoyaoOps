"""Pure PyTorch mathematical reference implementations for Latent MoE (MXFP4 x MXFP8).

Provides bit-exact references for:
- OCP MXFP4 (`E2M1FN`, `group_size=32`, `UE8M0`) quantization, dequantization, and
  Blackwell `SWIZZLE_32_4_4` weight packing (`pack_mxfp4_moe_weights_ref`).
- MoE router GEMM (`moe_router_gemm_ref`, plus FP32 -> 2xBF16 / 3xBF16 decomposition).
- Top-K routing (`moe_topk_routing_ref`: sigmoid/softmax + `e_score_correction_bias`,
  grouped & ungrouped, unbiased renormalization + `routed_scaling_factor`).
- Contiguous 128-row-aligned permute + MXFP8 quantization (`moe_align_permute_mxfp8_ref`),
  supporting both TP (`expert_offset=0, num_local_experts=E`) and EP slices.
- Weighted unpermute-combine (`moe_unpermute_combine_ref`).
- Contiguous varlen `MXFP8 x MXFP4` Grouped GEMM (`mxfp4_grouped_gemm_ref`).
- Full Latent MoE routed-expert reference (`latent_moe_routed_ref`, TP & EP).
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops.kernels.ref.basic import (
    _mxfp8_quant_f32_2d_ref,
    _swizzle_ue8m0_32_4_4_ref,
    situ_and_mul_mxfp8_quant_ref,
    silu_and_mul_mxfp8_quant_ref,
)

# OCP FP4 E2M1FN representable magnitudes indexed by 3-bit code [0..7].
_FP4_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_MAX = 6.0


def unswizzle_ue8m0_32_4_4_ref(scale_swizzled: torch.Tensor, m: int, g: int) -> torch.Tensor:
    """Inverse of `_swizzle_ue8m0_32_4_4_ref`: recover linear `[m, g]` uint8 UE8M0 scales."""
    if m == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=scale_swizzled.device)
    padded_g = ((g + 3) // 4) * 4
    n_col_blocks = padded_g // 4
    flat = scale_swizzled.reshape(-1)
    r = torch.arange(m, device=scale_swizzled.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale_swizzled.device, dtype=torch.int64)[None, :]
    off = (
        ((r // 128) * n_col_blocks + (c // 4)) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    return flat[off]


def _ue8m0_to_f32_ref(sf_u8: torch.Tensor) -> torch.Tensor:
    """Decode OCP UE8M0 uint8 scale bytes to exact FP32 powers of two (`2^(sf - 127)`)."""
    sf_i32 = sf_u8.to(torch.int32)
    # 0 -> 2^-127 (subnormal 0x00400000), 1..254 -> normal (sf << 23), 255 -> NaN
    bits = torch.where(
        sf_i32 == 0,
        torch.full_like(sf_i32, 0x00400000),
        torch.where(
            sf_i32 == 255,
            torch.full_like(sf_i32, 0x7FC00000),
            sf_i32 << 23,
        ),
    )
    return bits.view(torch.float32)


def dequantize_mxfp8_ref(
    q_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    swizzled: bool = False,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 (`[M, K]` E4M3FN + UE8M0 scales) to exact FP32 `[M, K]`."""
    m, k = q_fp8.shape
    g = k // 32
    s_lin = unswizzle_ue8m0_32_4_4_ref(scale_u8, m, g) if swizzled else scale_u8.reshape(m, g)
    scale_f32 = _ue8m0_to_f32_ref(s_lin)
    return (q_fp8.float().view(m, g, 32) * scale_f32.unsqueeze(-1)).view(m, k)


def quantize_mxfp4_ref(
    x: torch.Tensor,
    *,
    swizzled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference OCP MXFP4 (`group_size=32`, E2M1FN packed 2/byte + UE8M0) quantization.

    Packs even element `2i` into the low nibble (`bits 0..3`) and odd element `2i+1` into
    the high nibble (`bits 4..7`) of each `uint8`, matching CUTLASS/DeepGEMM/FlashInfer.
    """
    if x.ndim < 2 or x.shape[-1] % 32 != 0:
        raise ValueError(f"Expected x.ndim >= 2 and K % 32 == 0, got shape={tuple(x.shape)}")
    lead = x.shape[:-1]
    k = x.shape[-1]
    g = k // 32
    x_2d = x.reshape(-1, k).float()
    m = x_2d.shape[0]

    if m == 0:
        q_empty = torch.empty((*lead, k // 2), dtype=torch.uint8, device=x.device)
        if swizzled:
            padded_g = ((g + 3) // 4) * 4
            padded_n = ((x.shape[-2] + 127) // 128) * 128
            s_shape = (padded_n, padded_g) if x.ndim == 2 else (*lead[:-1], padded_n, padded_g)
            s_empty = torch.empty(s_shape, dtype=torch.uint8, device=x.device)
        else:
            s_empty = torch.empty((*lead, g), dtype=torch.uint8, device=x.device)
        return q_empty, s_empty

    xg = x_2d.view(m, g, 32)
    abs_x = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg.abs())
    amax = abs_x.amax(dim=-1)
    # Standard OCP MXFP4 (round-up UE8M0 scale so amax / scale <= 6.0; subnormal <= 2^-127 stays sf=0).
    raw_scale = amax / _FP4_MAX
    bits = raw_scale.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf_i32 = torch.where(
        exp == 0,
        torch.zeros_like(exp),
        torch.clamp(exp + (mant != 0).to(torch.int32), min=0, max=254),
    )
    scale_f32 = _ue8m0_to_f32_ref(sf_i32.to(torch.uint8))
    inv_scale = torch.where(amax > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32))
    scaled = torch.clamp(xg * inv_scale.unsqueeze(-1), -_FP4_MAX, _FP4_MAX)

    # Round-to-nearest-even to OCP E2M1FN {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs()
    # Tie-to-even midpoints:
    # 0 (even) vs 0.5 (odd): 0.25 -> 0
    # 0.5 (odd) vs 1.0 (even): 0.75 -> 1.0
    # 1.0 (even) vs 1.5 (odd): 1.25 -> 1.0
    # 1.5 (odd) vs 2.0 (even): 1.75 -> 2.0
    # 2.0 (even) vs 3.0 (odd): 2.50 -> 2.0
    # 3.0 (odd) vs 4.0 (even): 3.50 -> 4.0
    # 4.0 (even) vs 6.0 (odd): 5.00 -> 4.0
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > 0.25, torch.full_like(code, 1), code)
    code = torch.where(mag >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > 2.50, torch.full_like(code, 5), code)
    code = torch.where(mag >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(mag > 5.00, torch.full_like(code, 7), code)

    nibbles = (sign_bit | code).view(m, k // 2, 2)
    packed = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).view(*lead, k // 2)

    s_lin = sf_i32.to(torch.uint8)
    if swizzled:
        if x.ndim == 2:
            s_out = _swizzle_ue8m0_32_4_4_ref(s_lin)
        else:
            # Per-expert 2D swizzle along the last two dimensions [..., N, G]
            n_rows = x.shape[-2]
            batch = m // n_rows
            s_3d = s_lin.view(batch, n_rows, g)
            swizzled_list = [_swizzle_ue8m0_32_4_4_ref(s_3d[b]) for b in range(batch)]
            s_out = torch.stack(swizzled_list, dim=0).view(*lead[:-1], *swizzled_list[0].shape)
    else:
        s_out = s_lin.view(*lead, g)
    return packed, s_out


def dequantize_mxfp4_ref(
    w_packed_u8: torch.Tensor,
    w_scale_u8: torch.Tensor,
    *,
    swizzled: bool = False,
) -> torch.Tensor:
    """Dequantize OCP MXFP4 packed `uint8` (`[..., N, K//2]`) + UE8M0 scales to FP32 `[..., N, K]`."""
    lead = w_packed_u8.shape[:-1]
    k_half = w_packed_u8.shape[-1]
    k = k_half * 2
    g = k // 32
    table = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=w_packed_u8.device)

    p = w_packed_u8.reshape(-1, k_half)
    if p.shape[0] == 0:
        return torch.empty((*lead, k), dtype=torch.float32, device=w_packed_u8.device)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    nibbles = torch.stack([lo, hi], dim=-1).reshape(-1, k)
    mag = table[(nibbles & 0x07).to(torch.long)]
    sign = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    vals = (mag * sign).view(-1, g, 32)

    if swizzled:
        if w_packed_u8.ndim == 2:
            s_lin = unswizzle_ue8m0_32_4_4_ref(w_scale_u8, p.shape[0], g)
        else:
            n_rows = w_packed_u8.shape[-2]
            batch = p.shape[0] // n_rows
            s_batched = w_scale_u8.reshape(batch, -1)
            s_lin = torch.cat(
                [unswizzle_ue8m0_32_4_4_ref(s_batched[b], n_rows, g) for b in range(batch)],
                dim=0,
            )
    else:
        s_lin = w_scale_u8.reshape(-1, g)

    scale_f32 = _ue8m0_to_f32_ref(s_lin)
    return (vals * scale_f32.unsqueeze(-1)).view(*lead, k)


def _interleave_gate_up_8(t: torch.Tensor) -> torch.Tensor:
    """Interleave `[E, 2*I, ...]` `[gate; up]` into 8-row `[gate:8, up:8]` (DeepGEMM MegaMoE layout)."""
    e, two_i, *rest = t.shape
    inter = two_i // 2
    gate = t[:, :inter].reshape(e, inter // 8, 8, *rest)
    up = t[:, inter:].reshape(e, inter // 8, 8, *rest)
    return torch.stack([gate, up], dim=2).reshape(e, two_i, *rest).contiguous()


def _pack_utccp_sf_mn_major(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack linear `[E, N, K//32]` uint8 UE8M0 scales into DeepGEMM UTCCP MN-major `int32 [E, N, K//128]`."""
    e, n, g = sf_u8.shape
    sf_i32 = sf_u8.contiguous().view(torch.int32)  # [E, N, K//128]
    k_pack = g // 4
    utccp = sf_i32.reshape(e, n // 128, 4, 32, k_pack).transpose(2, 3).reshape(e, n, k_pack)
    # MN-major contiguous in `[E, K//128, N]`, viewed as `[E, N, K//128]` with stride `(N * k_pack, 1, N)`.
    return utccp.transpose(1, 2).contiguous().transpose(1, 2)


def pack_mxfp4_moe_weights_ref(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    *,
    swizzled: bool = True,
    layout: str = "swizzle_32_4_4",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-expert FP32/BF16 `(w1, w3, w2)` into MXFP4 MoE weights.

    Args:
        w1: `[E, I, H]` gate projection weights.
        w3: `[E, I, H]` up projection weights.
        w2: `[E, H, I]` down projection weights.
        swizzled: For `layout="swizzle_32_4_4"`, pack UE8M0 scales in Blackwell `SWIZZLE_32_4_4` 128x4 layout.
        layout:
            - `"swizzle_32_4_4"`: non-interleaved `[gate; up]` + `uint8` `SWIZZLE_32_4_4` SF
              (used by `mxfp4_moe_decode` / `mxfp4_moe_prefill`).
            - `"mega_moe"`: 8-row interleaved `[gate:8, up:8]` + UTCCP MN-major `int32` SF
              (100% bit-compatible with DeepGEMM `transform_weights_for_mega_moe_inference`,
              used by `mxfp4_mega_moe`).
    """
    w13 = torch.cat([w1, w3], dim=1).contiguous()
    if layout == "mega_moe":
        w13_q, w13_sf_lin = quantize_mxfp4_ref(w13, swizzled=False)
        w2_q, w2_sf_lin = quantize_mxfp4_ref(w2.contiguous(), swizzled=False)
        w13_q = _interleave_gate_up_8(w13_q)
        w13_sf = _pack_utccp_sf_mn_major(_interleave_gate_up_8(w13_sf_lin))
        w2_sf = _pack_utccp_sf_mn_major(w2_sf_lin)
        return w13_q, w13_sf, w2_q, w2_sf
    if layout != "swizzle_32_4_4":
        raise ValueError(f"pack_mxfp4_moe_weights_ref: unsupported layout={layout!r}")
    w13_q, w13_sf = quantize_mxfp4_ref(w13, swizzled=swizzled)
    w2_q, w2_sf = quantize_mxfp4_ref(w2.contiguous(), swizzled=swizzled)
    return w13_q, w13_sf, w2_q, w2_sf


def moe_router_gemm_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact FP32 MoE router GEMM reference: `x.float() @ weight.float().T -> [T, E]` fp32."""
    return torch.mm(x.float(), weight.float().t())


def moe_topk_routing_ref(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Kimi-K3 / DeepSeek-V3 MoE Top-K routing (`sigmoid`/`softmax` + bias + grouped).

    Matches `noaux_tc` / Kimi K3.1 Pro exact semantics:
    - `scores` computed in FP32 via sigmoid or softmax.
    - Selection uses `scores_for_choice = scores + e_score_correction_bias` (when provided).
    - Optional group top-k (`num_expert_group > 1` and `topk_group < num_expert_group`) scores
      each group by the sum of its top-2 elements (or top-1 when group size == 1).
    - Gathered routing weights ALWAYS come from unbiased `scores`, optionally renormalized
      by `sum + 1e-20`, then multiplied by `routed_scaling_factor`.
    """
    num_tokens, num_experts = router_logits.shape
    if num_tokens == 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=router_logits.device),
            torch.empty((0, top_k), dtype=torch.int32, device=router_logits.device),
        )

    logits_f32 = router_logits.float()
    if scoring_func == "sigmoid":
        scores = torch.sigmoid(logits_f32)
    elif scoring_func == "softmax":
        scores = torch.softmax(logits_f32, dim=-1)
    else:
        raise ValueError(f"Unsupported scoring_func={scoring_func!r}")

    if e_score_correction_bias is not None:
        scores_for_choice = scores + e_score_correction_bias.float().unsqueeze(0)
    else:
        scores_for_choice = scores

    if num_expert_group > 1 and topk_group < num_expert_group:
        group_size = num_experts // num_expert_group
        grouped = scores_for_choice.view(num_tokens, num_expert_group, group_size)
        if group_size >= 2:
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        else:
            group_scores = grouped.squeeze(-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_idx, True)
        score_mask = (
            group_mask.unsqueeze(-1).expand(num_tokens, num_expert_group, group_size).reshape(num_tokens, num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask, float("-inf"))

    topk_ids = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.to(torch.long))
    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights / (denom + 1e-20)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * float(routed_scaling_factor)
    return topk_weights.contiguous(), topk_ids.contiguous()


def moe_max_padded_tokens(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    align: int = 128,
) -> int:
    """Exact tight static upper bound on 128-row aligned permuted tokens (CUDA Graph safe)."""
    total_slots = num_tokens * top_k
    if total_slots == 0 or num_local_experts == 0:
        return 0
    max_nonempty = min(total_slots, num_local_experts)
    return ((total_slots + max_nonempty * (align - 1)) // align) * align


def moe_align_permute_mxfp8_ref(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    num_local_experts: int,
    *,
    expert_offset: int = 0,
    align: int = 128,
    swizzled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference contiguous aligned permute + OCP MXFP8 quantization for Prefill MoE.

    Supports both TP (`expert_offset=0, num_local_experts=E`) and EP
    (`expert_offset=ep_rank * E_local, num_local_experts=E_local`).

    Returns:
        `(x_fp8, x_sf, m_indices, expert_offsets, token_map, num_padded_tokens)`:
        - `x_fp8`: `[M_max, H]` float8_e4m3fn (active intra-expert pad rows are 0).
        - `x_sf`: `[M_max, align4(H//32)]` uint8 `SWIZZLE_32_4_4` (if `swizzled`) or `[M_max, H//32]`.
        - `m_indices`: `[M_max]` int32 (`local_expert_id` for active blocks `[0, M_actual)`, `-1` for tail).
        - `expert_offsets`: `[num_local_experts + 1]` int32 exclusive prefix sum of aligned row counts.
        - `token_map`: `[T, K]` int32 destination row in `[0, M_actual)` or `-1` if non-local.
        - `num_padded_tokens`: `[1]` int32 scalar (`expert_offsets[-1]`).
    """
    num_tokens, hidden = x.shape
    _, top_k = topk_ids.shape
    device = x.device
    m_max = moe_max_padded_tokens(num_tokens, top_k, num_local_experts, align=align)
    g = hidden // 32
    padded_g = ((g + 3) // 4) * 4

    expert_offsets = torch.zeros((num_local_experts + 1,), dtype=torch.int32, device=device)
    token_map = torch.full((num_tokens, top_k), -1, dtype=torch.int32, device=device)
    m_indices = torch.full((m_max,), -1, dtype=torch.int32, device=device)
    num_padded = torch.zeros((1,), dtype=torch.int32, device=device)

    if m_max == 0:
        x_fp8 = torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=device)
        x_sf = torch.empty((0, padded_g if swizzled else g), dtype=torch.uint8, device=device)
        return x_fp8, x_sf, m_indices, expert_offsets, token_map, num_padded

    # Quantize input tokens once with exact OCP MXFP8 reference (order-independent per row).
    x_q_all, x_s_all = _mxfp8_quant_f32_2d_ref(x.float(), swizzled=False)

    flat_ids = topk_ids.reshape(-1)
    local_ids = flat_ids - expert_offset
    valid_mask = (local_ids >= 0) & (local_ids < num_local_experts)

    # Count per local expert and compute aligned exclusive prefix sum.
    counts = torch.zeros((num_local_experts,), dtype=torch.int64, device=device)
    if valid_mask.any():
        counts.scatter_add_(
            0,
            local_ids[valid_mask].to(torch.long),
            torch.ones(int(valid_mask.sum().item()), dtype=torch.int64, device=device),
        )
    aligned_counts = ((counts + (align - 1)) // align) * align
    offsets_i64 = torch.zeros((num_local_experts + 1,), dtype=torch.int64, device=device)
    offsets_i64[1:] = torch.cumsum(aligned_counts, dim=0)
    expert_offsets.copy_(offsets_i64.to(torch.int32))
    m_actual = int(offsets_i64[-1].item())
    num_padded[0] = m_actual

    x_fp8 = torch.zeros((m_max, hidden), dtype=torch.float8_e4m3fn, device=device)
    s_lin = torch.zeros((m_max, g), dtype=torch.uint8, device=device)

    # Deterministic per-expert scatter in slot order.
    cursors = offsets_i64[:-1].clone()
    flat_map = torch.full((num_tokens * top_k,), -1, dtype=torch.int32, device=device)
    valid_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    for slot_idx in valid_slots.tolist():
        e = int(local_ids[slot_idx].item())
        dst = int(cursors[e].item())
        cursors[e] += 1
        flat_map[slot_idx] = dst
        tok = slot_idx // top_k
        x_fp8[dst] = x_q_all[tok]
        s_lin[dst] = x_s_all[tok]
    token_map.copy_(flat_map.view(num_tokens, top_k))

    for e in range(num_local_experts):
        lo = int(offsets_i64[e].item())
        hi = int(offsets_i64[e + 1].item())
        if hi > lo:
            m_indices[lo:hi] = e

    x_sf = _swizzle_ue8m0_32_4_4_ref(s_lin) if swizzled else s_lin
    return x_fp8, x_sf, m_indices, expert_offsets, token_map, num_padded


def moe_unpermute_combine_ref(
    expert_out: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    token_map: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Reference weighted FP32 reduction back to `[T, H]` BF16, skipping `-1` non-local slots."""
    num_tokens, top_k = topk_weights.shape
    hidden = expert_out.shape[-1]
    device = expert_out.device
    if num_tokens == 0:
        return torch.empty((0, hidden), dtype=torch.bfloat16, device=device)

    slots = expert_out.reshape(-1, hidden).float()
    w = topk_weights.float()

    if token_map is None:
        gathered = slots[: num_tokens * top_k].view(num_tokens, top_k, hidden)
        acc = (gathered * w.unsqueeze(-1)).sum(dim=1)
    else:
        valid = token_map >= 0
        safe_idx = torch.where(valid, token_map.to(torch.long), torch.zeros_like(token_map, dtype=torch.long))
        gathered = slots[safe_idx]
        masked_w = torch.where(valid, w, torch.zeros_like(w))
        acc = (gathered * masked_w.unsqueeze(-1)).sum(dim=1)

    if routed_scaling_factor != 1.0:
        acc = acc * float(routed_scaling_factor)
    if residual is not None:
        acc = acc + residual.float()
    return acc.to(torch.bfloat16)


def mxfp4_grouped_gemm_ref(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    m_indices: torch.Tensor,
    *,
    swizzled: bool = True,
) -> torch.Tensor:
    """Reference contiguous varlen `MXFP8 x MXFP4 -> BF16` Grouped GEMM.

    Every row `r` with `m_indices[r] == e >= 0` computes `dequant(x[r]) @ dequant(w[e]).T`.
    Rows with `m_indices[r] < 0` are left zero.
    """
    m_total, k = x_fp8.shape
    num_experts, n, _ = w_fp4.shape
    out = torch.zeros((m_total, n), dtype=torch.bfloat16, device=x_fp8.device)
    if m_total == 0:
        return out

    x_f32 = dequantize_mxfp8_ref(x_fp8, x_sf, swizzled=swizzled)
    for e in range(num_experts):
        rows = torch.nonzero(m_indices == e, as_tuple=False).squeeze(-1)
        if rows.numel() == 0:
            continue
        w_f32 = dequantize_mxfp4_ref(w_fp4[e], w_sf[e], swizzled=swizzled)
        out[rows] = torch.mm(x_f32[rows], w_f32.t()).to(torch.bfloat16)
    return out


def latent_moe_routed_ref(
    latent_x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    *,
    expert_offset: int = 0,
    activation: str = "situ",
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    swizzled: bool = True,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """End-to-end reference for Latent MoE routed experts (MXFP8 x MXFP4) in TP or EP mode."""
    num_local_experts = w13_q.shape[0]
    x_fp8, x_sf, m_indices, _, token_map, _ = moe_align_permute_mxfp8_ref(
        latent_x,
        topk_ids,
        num_local_experts,
        expert_offset=expert_offset,
        align=128,
        swizzled=swizzled,
    )
    fc1 = mxfp4_grouped_gemm_ref(x_fp8, x_sf, w13_q, w13_sf, m_indices, swizzled=swizzled)
    if activation == "situ":
        act_fp8, act_sf = situ_and_mul_mxfp8_quant_ref(
            fc1, beta=beta, linear_beta=linear_beta, swizzled=swizzled
        )
    elif activation == "silu":
        act_fp8, act_sf = silu_and_mul_mxfp8_quant_ref(fc1, swizzled=swizzled)
    else:
        raise ValueError(f"Unsupported activation={activation!r}")
    fc2 = mxfp4_grouped_gemm_ref(act_fp8, act_sf, w2_q, w2_sf, m_indices, swizzled=swizzled)
    return moe_unpermute_combine_ref(
        fc2,
        topk_weights,
        token_map=token_map,
        routed_scaling_factor=routed_scaling_factor,
    )
