"""Reference PyTorch implementations for Phase 1 extra quantization & packed activation ops.

Provides bit-exact references for:
- `fp8_static_quant_ref`: static per-tensor FP8 E4M3FN quantization matching vLLM
  `static_scaled_fp8_quant` (0D/1-elem tensor or float dequantization scale).
- `mxfp4_quant_ref`: OCP MXFP4 (`group_size=32`, E2M1FN packed 2/byte + UE8M0) matching
  Kimi-K3 `dsa_indexer_mxfp4.py:_mxfp4_quant` bit-for-bit, with optional `pack_scale_int32`.
- `situ_and_mul_fp8_packed_ref` & `silu_and_mul_fp8_packed_ref`: fused SiTU-GLU / SwiGLU +
  UE8M0 FP8 quantization with `group_size` in {32, 128}, `scale_layout` in
  {"linear", "swizzle_32_4_4", "deepgemm_packed"}, and optional `m_indices` padding skip.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from laoyao_ops.kernels.ref.basic import _swizzle_ue8m0_32_4_4_ref


def fp8_static_quant_ref(
    x: torch.Tensor,
    scale: Union[torch.Tensor, float],
) -> torch.Tensor:
    """Reference static per-tensor FP8 E4M3FN quantization matching vLLM `static_scaled_fp8_quant`."""
    if isinstance(scale, torch.Tensor):
        s = scale.float().reshape(())
    else:
        s = torch.tensor(float(scale), dtype=torch.float32, device=x.device)
    inv_s = torch.where(s == 0.0, torch.zeros_like(s), 1.0 / s)
    return torch.clamp(x.float() * inv_s, -448.0, 448.0).to(torch.float8_e4m3fn)


def mxfp4_quant_ref(
    x: torch.Tensor,
    pack_scale_int32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference OCP MXFP4 (`group_size=32`) matching `dsa_indexer_mxfp4.py:_mxfp4_quant` bit-for-bit."""
    lead = x.shape[:-1]
    k = x.shape[-1]
    g = k // 32
    x_2d = x.reshape(-1, k).float()
    m = x_2d.shape[0]
    dev = x.device

    if m == 0:
        q_empty = torch.empty((*lead, k // 2), dtype=torch.uint8, device=dev)
        if pack_scale_int32:
            s_empty = torch.empty((*lead, k // 128), dtype=torch.int32, device=dev)
        else:
            s_empty = torch.empty((*lead, g), dtype=torch.uint8, device=dev)
        return q_empty, s_empty

    xg = x_2d.view(m, g, 32)
    abs_x = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg.abs())
    amax = abs_x.amax(dim=-1)
    clamped = torch.clamp(amax, min=6.0 * (2.0**-126))
    d = clamped / 6.0
    bits = d.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf_i32 = torch.clamp(exp + (mant != 0).to(torch.int32), max=254)
    inv_bits = torch.where(
        sf_i32 == 254,
        torch.full_like(sf_i32, 0x00400000),
        (254 - sf_i32) << 23,
    )
    inv_scale = inv_bits.view(torch.float32)
    scaled = xg * inv_scale.unsqueeze(-1)

    sign_bit = torch.signbit(scaled).to(torch.uint8) << 3
    mag = scaled.abs()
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

    s_u8 = sf_i32.to(torch.uint8)
    if pack_scale_int32:
        s4 = s_u8.view(m, k // 128, 4).to(torch.int32)
        s_out = (
            s4[:, :, 0] | (s4[:, :, 1] << 8) | (s4[:, :, 2] << 16) | (s4[:, :, 3] << 24)
        ).view(*lead, k // 128)
    else:
        s_out = s_u8.view(*lead, g)
    return packed, s_out


def _pack_deepgemm_ue8m0_ref(scale_u8_2d: torch.Tensor) -> torch.Tensor:
    """Pack linear `[M, G]` uint8 UE8M0 into DeepGEMM col-major TMA-aligned `[M, ceil(G/4)]` int32."""
    m, g = scale_u8_2d.shape
    dev = scale_u8_2d.device
    packs = (g + 3) // 4
    aligned_m = ((m + 3) // 4) * 4
    out = torch.empty((packs, aligned_m), dtype=torch.int32, device=dev).T[:m, :]
    if m == 0:
        return out
    pad_g = packs * 4 - g
    if pad_g > 0:
        s_pad = torch.cat(
            [scale_u8_2d, torch.zeros((m, pad_g), dtype=torch.uint8, device=dev)], dim=1
        )
    else:
        s_pad = scale_u8_2d
    s4 = s_pad.view(m, packs, 4).to(torch.int32)
    packed = s4[:, :, 0] | (s4[:, :, 1] << 8) | (s4[:, :, 2] << 16) | (s4[:, :, 3] << 24)
    out.copy_(packed)
    return out


def _ue8m0_fp8_quant_2d_ref(
    y_f32_2d: torch.Tensor,
    group_size: int = 32,
    scale_layout: str = "deepgemm_packed",
) -> tuple[torch.Tensor, torch.Tensor]:
    """UE8M0 FP8 quantization for arbitrary group_size (32 or 128) and scale_layout."""
    m, d = y_f32_2d.shape
    g = d // group_size
    dev = y_f32_2d.device

    if m == 0:
        q = torch.empty((0, d), dtype=torch.float8_e4m3fn, device=dev)
        if scale_layout == "swizzle_32_4_4":
            s = torch.empty((0, ((g + 3) // 4) * 4), dtype=torch.uint8, device=dev)
        elif scale_layout == "deepgemm_packed":
            packs = (g + 3) // 4
            s = torch.empty((packs, 0), dtype=torch.int32, device=dev).T[:0, :]
        else:
            s = torch.empty((0, g), dtype=torch.uint8, device=dev)
        return q, s

    yg = y_f32_2d.view(m, g, group_size)
    abs_y = torch.where(torch.isnan(yg), torch.zeros_like(yg), yg.abs())
    amax = abs_y.amax(dim=-1)
    normalized = amax * (1.0 / 448.0)
    bits = normalized.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    sf_i32 = torch.where(
        normalized > 0.0,
        torch.clamp(exponent + bump.to(torch.int32), max=254),
        torch.zeros_like(exponent),
    )
    inv_bits = torch.where(
        sf_i32 == 0,
        torch.full_like(sf_i32, 0x7F000000),
        torch.where(
            sf_i32 == 254,
            torch.full_like(sf_i32, 0x00400000),
            (254 - sf_i32) << 23,
        ),
    )
    inv_scale = inv_bits.view(torch.float32)
    q = torch.clamp(yg * inv_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).view(m, d)
    s_lin = sf_i32.to(torch.uint8)
    if scale_layout == "swizzle_32_4_4":
        s = _swizzle_ue8m0_32_4_4_ref(s_lin)
    elif scale_layout == "deepgemm_packed":
        s = _pack_deepgemm_ue8m0_ref(s_lin)
    else:
        s = s_lin
    return q, s


def situ_and_mul_fp8_packed_ref(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    group_size: int = 32,
    scale_layout: str = "deepgemm_packed",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused SiTU-GLU + UE8M0 FP8 quantization (`group_size` 32/128, all scale layouts)."""
    d = gate_up.shape[-1] // 2
    gate, up = gate_up.reshape(-1, 2 * d).chunk(2, dim=-1)
    g, u = gate.float(), up.float()
    gate_out = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    up_out = linear_beta * torch.tanh(u / linear_beta) if linear_beta is not None else u
    y_f32 = gate_out * up_out
    q_2d, s = _ue8m0_fp8_quant_2d_ref(y_f32, group_size=group_size, scale_layout=scale_layout)
    q = q_2d.view(*gate_up.shape[:-1], d)
    if scale_layout == "linear":
        s = s.view(*gate_up.shape[:-1], d // group_size)
    return q, s


def silu_and_mul_fp8_packed_ref(
    gate_up: torch.Tensor,
    group_size: int = 32,
    scale_layout: str = "deepgemm_packed",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused SwiGLU + UE8M0 FP8 quantization (`group_size` 32/128, all scale layouts)."""
    d = gate_up.shape[-1] // 2
    gate, up = gate_up.reshape(-1, 2 * d).chunk(2, dim=-1)
    y_f32 = F.silu(gate.float()) * up.float()
    q_2d, s = _ue8m0_fp8_quant_2d_ref(y_f32, group_size=group_size, scale_layout=scale_layout)
    q = q_2d.view(*gate_up.shape[:-1], d)
    if scale_layout == "linear":
        s = s.view(*gate_up.shape[:-1], d // group_size)
    return q, s
