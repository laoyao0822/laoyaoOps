"""Reference PyTorch implementations for basic Stage 0 operators."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def mla_output_gate_ref(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Kimi-K3 MLA output gate: x * sigmoid(gate), preserving bf16 double rounding."""
    return x * torch.sigmoid(gate)


def situ_and_mul_ref(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Kimi-K3 SiTU-GLU (SoftCap-GLU) activation computed in FP32."""
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.float()
    u = up.float()
    gate_out = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    up_out = linear_beta * torch.tanh(u / linear_beta) if linear_beta is not None else u
    target_dtype = out_dtype if out_dtype is not None else (
        torch.bfloat16 if gate_up.dtype == torch.float32 else gate_up.dtype
    )
    return (gate_out * up_out).to(target_dtype)


def silu_and_mul_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Standard SwiGLU activation: silu(gate) * up computed in FP32."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm matching laoyaoInfer / Kimi-K3 numerics: (x_f32 * rsqrt(mean(x^2)+eps)).to(dtype) * w."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


def fused_add_rmsnorm_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual addition followed by RMSNorm returning (normed, updated_residual)."""
    updated_residual = x + residual
    normed = rmsnorm_ref(updated_residual, weight, eps=eps)
    return normed, updated_residual


def layernorm_fp32_ref(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Exact FP32 LayerNorm reference matching `F.layer_norm` + cast to `out_dtype`."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    y = F.layer_norm(
        x.float(),
        (x.shape[-1],),
        weight.float() if weight is not None else None,
        bias.float() if bias is not None else None,
        eps,
    )
    return y.to(target_dtype)


def fused_rmsnorm_gated_ref(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    activation: str = "sigmoid",
) -> torch.Tensor:
    """Exact FP32 gated RMSNorm (`norm_before_gate=True`) matching Kimi-K3 KDA `FusedRMSNormGated`."""
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x_f32 * rstd) * weight.float()
    g_f32 = gate.float()
    if activation == "sigmoid":
        y = y * torch.sigmoid(g_f32)
    elif activation in ("silu", "swish"):
        y = y * (g_f32 * torch.sigmoid(g_f32))
    else:
        raise ValueError(f"Unsupported activation {activation!r}")
    return y.to(torch.bfloat16)


def _swizzle_ue8m0_32_4_4_ref(scale_2d: torch.Tensor) -> torch.Tensor:
    """Pack linear `[M, G]` uint8 UE8M0 scales into Blackwell `SWIZZLE_32_4_4` 128x4 layout."""
    m, g = scale_2d.shape
    padded_m = ((m + 127) // 128) * 128
    padded_g = ((g + 3) // 4) * 4
    out = torch.zeros((padded_m * padded_g,), dtype=torch.uint8, device=scale_2d.device)
    if m == 0:
        return out.view(padded_m, padded_g)
    r = torch.arange(m, device=scale_2d.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale_2d.device, dtype=torch.int64)[None, :]
    n_col_blocks = padded_g // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    out[off] = scale_2d
    return out.view(padded_m, padded_g)


def _mxfp8_quant_f32_2d_ref(
    x_f32_2d: torch.Tensor, swizzled: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-level OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0) reference on 2D FP32 input."""
    m, k = x_f32_2d.shape
    g = k // 32
    if m == 0:
        q = torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x_f32_2d.device)
        if swizzled:
            s = torch.empty((0, ((g + 3) // 4) * 4), dtype=torch.uint8, device=x_f32_2d.device)
        else:
            s = torch.empty((0, g), dtype=torch.uint8, device=x_f32_2d.device)
        return q, s

    xg = x_f32_2d.view(m, g, 32)
    abs_x = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg.abs())
    amax = abs_x.amax(dim=-1)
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
    scaled = torch.clamp(xg * inv_scale.unsqueeze(-1), -448.0, 448.0)
    q = scaled.to(torch.float8_e4m3fn).view(m, k)
    s_lin = sf_i32.to(torch.uint8)
    s = _swizzle_ue8m0_32_4_4_ref(s_lin) if swizzled else s_lin
    return q, s


def mxfp8_quant_ref(
    x: torch.Tensor, swizzled: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference OCP MXFP8 quantization (`group_size=32`, E4M3FN + UE8M0)."""
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).float()
    q_2d, s = _mxfp8_quant_f32_2d_ref(x_2d, swizzled=swizzled)
    q = q_2d.view(x.shape)
    if not swizzled:
        s = s.view(*x.shape[:-1], k // 32)
    return q, s


def fp8_quant_ref(
    x: torch.Tensor,
    group_size: Optional[int] = 128,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference dynamic per-token-group or per-token FP8 E4M3FN quantization."""
    k = x.shape[-1]
    gs = k if group_size is None else group_size
    num_groups = k // gs
    x_2d = x.reshape(-1, k).float()
    m = x_2d.shape[0]
    if m == 0:
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((*x.shape[:-1], num_groups), dtype=torch.float32, device=x.device),
        )

    xg = x_2d.view(m, num_groups, gs)
    abs_x = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg.abs())
    amax = abs_x.amax(dim=-1)
    raw_scale = torch.clamp(amax, min=1e-12) / 448.0
    if scale_ue8m0:
        bits = raw_scale.view(torch.int32)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        exp = torch.clamp(exp + (mant != 0).to(torch.int32), max=254)
        scale = (exp << 23).view(torch.float32)
    else:
        scale = raw_scale
    inv_scale = 1.0 / scale
    q = torch.clamp(xg * inv_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).view(x.shape)
    return q, scale.view(*x.shape[:-1], num_groups)


def situ_and_mul_mxfp8_quant_ref(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    swizzled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused SiTU-GLU (FP32) + OCP MXFP8 (`group_size=32`) quantization."""
    d = gate_up.shape[-1] // 2
    gate, up = gate_up.reshape(-1, 2 * d).chunk(2, dim=-1)
    g, u = gate.float(), up.float()
    gate_out = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    up_out = linear_beta * torch.tanh(u / linear_beta) if linear_beta is not None else u
    y_f32 = gate_out * up_out
    q_2d, s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
    q = q_2d.view(*gate_up.shape[:-1], d)
    if not swizzled:
        s = s.view(*gate_up.shape[:-1], d // 32)
    return q, s


def silu_and_mul_mxfp8_quant_ref(
    gate_up: torch.Tensor,
    swizzled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused SwiGLU (FP32) + OCP MXFP8 (`group_size=32`) quantization."""
    d = gate_up.shape[-1] // 2
    gate, up = gate_up.reshape(-1, 2 * d).chunk(2, dim=-1)
    y_f32 = F.silu(gate.float()) * up.float()
    q_2d, s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
    q = q_2d.view(*gate_up.shape[:-1], d)
    if not swizzled:
        s = s.view(*gate_up.shape[:-1], d // 32)
    return q, s
