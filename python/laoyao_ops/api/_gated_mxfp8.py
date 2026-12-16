"""Public fused Gated RMSNorm + MXFP8 and MLA Output Gate + MXFP8 operator APIs.

Provides Blackwell SM100/SM103 offline CUDA AOT TVM-FFI APIs with strict fail-fast
validation, zero silent fallback, zero `cutlass` runtime imports, and CUDA Graph safety:
  1. `fused_rmsnorm_gated_mxfp8_quant` (KDA `o_proj` input prep)
  2. `mla_output_gate_mxfp8_quant` (DSA/MLA `o_proj` input prep)
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.norm import _validate_eps
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "fused_rmsnorm_gated_mxfp8_quant",
    "mla_output_gate_mxfp8_quant",
]

_INT32_MAX: int = (1 << 31) - 1
_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16")
_AOT_FN_CACHE: dict[tuple[str, Optional[int]], Any] = register_kernel_cache({})


def _get_aot_fn(op_name: str, dev_idx: Optional[int]) -> Any:
    cache_key = (op_name, dev_idx)
    fn = _AOT_FN_CACHE.get(cache_key)
    if fn is None:
        fn = require_aot_kernel(op_name, _BF16_KEY, device_index=dev_idx)
        _AOT_FN_CACHE[cache_key] = fn
    return fn


def _prepare_mxfp8_outputs(
    op_name: str,
    m: int,
    k: int,
    x_shape: torch.Size,
    linear_alt_shape: Optional[tuple[int, ...]],
    swizzled: bool,
    dev: torch.device,
    out_q: Optional[torch.Tensor],
    out_scale: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_groups = k >> 5
    if m * num_groups > _INT32_MAX:
        raise ValueError(
            f"{op_name}: M*(K/32)={m * num_groups} exceeds 32-bit limit {_INT32_MAX}"
        )

    if out_q is None:
        out_q_buf = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    else:
        qnd = out_q.ndim
        q_ok = (qnd == 2 and out_q.shape[0] == m and out_q.shape[1] == k) or out_q.shape == x_shape
        if out_q.dtype is not torch.float8_e4m3fn or out_q.device != dev or not q_ok or not out_q.is_contiguous():
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn on {dev} with shape "
                f"{(m, k)} or {tuple(x_shape)}, got {out_q.shape}/{out_q.dtype}"
            )
        out_q_buf = out_q

    if swizzled:
        padded_m, padded_g = mxfp8_swizzled_scale_shape(m, k)
        expected_numel = padded_m * padded_g
        if out_scale is None:
            out_scale_buf = torch.empty((padded_m, padded_g), dtype=torch.uint8, device=dev)
        else:
            snd = out_scale.ndim
            s_ok = (
                (snd == 2 and out_scale.shape[0] == padded_m and out_scale.shape[1] == padded_g)
                or (snd == 1 and out_scale.shape[0] == expected_numel)
            )
            if out_scale.dtype is not torch.uint8 or out_scale.device != dev or not s_ok or not out_scale.is_contiguous():
                raise ValueError(
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 on {dev} "
                    f"of shape ({padded_m}, {padded_g}) or ({expected_numel},)"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if out_scale_buf.ndim == 1 else out_scale_buf.view(-1)
    else:
        if out_scale is None:
            out_scale_buf = torch.empty((m, num_groups), dtype=torch.uint8, device=dev)
        else:
            snd = out_scale.ndim
            s_ok = (
                (snd == 2 and out_scale.shape[0] == m and out_scale.shape[1] == num_groups)
                or (linear_alt_shape is not None and out_scale.shape == linear_alt_shape)
            )
            if out_scale.dtype is not torch.uint8 or out_scale.device != dev or not s_ok or not out_scale.is_contiguous():
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 on {dev} "
                    f"with shape {(m, num_groups)}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if out_scale_buf.ndim == 2 else out_scale_buf.view(m, num_groups)

    if m > 0:
        ptr_or = out_q_buf.data_ptr()
        if swizzled:
            ptr_or |= out_scale_buf.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError(f"{op_name}: out_q (and swizzled out_scale) must be 16-byte aligned")

    out_q_arg = out_q_buf.view(torch.uint8)
    if out_q_arg.ndim != 2:
        out_q_arg = out_q_arg.view(m, k)
    return out_q_buf, out_scale_buf, out_q_arg, out_scale_arg


def fused_rmsnorm_gated_mxfp8_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    activation: str = "sigmoid",
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-head Gated RMSNorm + OCP MXFP8 (`group_size=32`) quantization.

    Computes per-head RMSNorm over `D` (`y = (x / rms(x)) * weight * act(gate)`) and directly
    quantizes each token row of width `K = H * D` to E4M3FN + UE8M0 RCEIL in a single pass.

    Args:
        x: CUDA BF16 `[M, H, D]` or `[M, K]` (`K = H * D`, `D % 32 == 0`, 16B aligned).
        gate: CUDA BF16 matching `x.shape` (natively supports strided 3D `[M, H, D]` and 2D slices).
        weight: Contiguous CUDA BF16 or FP32 1D `[D]` per-head norm weight.
        eps: RMSNorm epsilon (finite FP32 >= 0).
        activation: `"sigmoid"`, `"silu"`, or `"swish"`.
        swizzled: `True` emits Blackwell `SWIZZLE_32_4_4` `(ceil(M/128)*128, ceil((K//32)/4)*4)`
            uint8 scales with all padding bytes zeroed in-kernel; `False` emits linear `[M, K//32]`.
        out_q: Optional contiguous `torch.float8_e4m3fn` buffer of shape `[M, K]` (or `x.shape`).
        out_scale: Optional contiguous `torch.uint8` scale buffer.

    Returns:
        `(out_q, out_scale)` ready for `torch._scaled_mm` or `mxfp8_gemm_reduce_scatter`.
    """
    op = "fused_rmsnorm_gated_mxfp8_quant"
    eps = _validate_eps(op, eps)
    if type(swizzled) is not bool:
        raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")
    if activation == "sigmoid":
        act_id = 0
    elif activation == "silu" or activation == "swish":
        act_id = 1
    else:
        raise ValueError(
            f"{op}: activation must be 'sigmoid', 'silu', or 'swish', got {activation!r}"
        )

    if not x.is_cuda or x.dtype is not torch.bfloat16:
        raise ValueError(f"{op}: x must be a CUDA bfloat16 tensor")
    dev = x.device
    if gate.dtype is not torch.bfloat16 or gate.device != dev:
        raise ValueError(f"{op}: gate must be a CUDA bfloat16 tensor on {dev}")
    if (weight.dtype is not torch.bfloat16 and weight.dtype is not torch.float32) or weight.device != dev:
        raise ValueError(f"{op}: weight must be CUDA bfloat16 or float32 on {dev}")
    nd = x.ndim
    if (nd != 2 and nd != 3) or gate.shape != x.shape:
        raise ValueError(
            f"{op}: x and gate must have matching 2D [M, K] or 3D [M, H, D] shape, "
            f"got x={tuple(x.shape)}, gate={tuple(gate.shape)}"
        )
    if weight.ndim != 1 or not weight.is_contiguous():
        raise ValueError(f"{op}: weight must be contiguous 1D [D], got shape={tuple(weight.shape)}")

    if nd == 3:
        m, h, d = x.shape
        if h <= 0 or d <= 0 or (d & 31) != 0 or d > _INT32_MAX:
            raise ValueError(
                f"{op}: 3D input requires H > 0, 0 < D <= {_INT32_MAX}, D % 32 == 0, got {(m, h, d)}"
            )
        if weight.shape[0] != d:
            raise ValueError(f"{op}: weight must have shape ({d},), got {tuple(weight.shape)}")
        xs0, xs1, xs2 = x.stride()
        gs0, gs1, gs2 = gate.stride()
        if xs2 != 1 or xs0 < 0 or xs1 < 0:
            raise ValueError(f"{op}: 3D x requires stride(2)==1 and non-negative strides, got {(xs0, xs1, xs2)}")
        if gs2 != 1 or gs0 < 0 or gs1 < 0:
            raise ValueError(f"{op}: 3D gate requires stride(2)==1 and non-negative strides, got {(gs0, gs1, gs2)}")
        k = h * d
        x_3d = x
        gate_3d = gate
        linear_alt_shape: Optional[tuple[int, ...]] = (m, h, d >> 5)
    else:
        m, k = x.shape
        d = weight.shape[0]
        if d <= 0 or (d & 31) != 0 or d > _INT32_MAX:
            raise ValueError(
                f"{op}: weight length D must satisfy 0 < D <= {_INT32_MAX} and D % 32 == 0, got D={d}"
            )
        if k <= 0 or (k % d) != 0:
            raise ValueError(f"{op}: 2D input width K={k} must be > 0 and divisible by D={d}")
        xs0, xs1 = x.stride()
        gs0, gs1 = gate.stride()
        if xs1 != 1 or xs0 < 0:
            raise ValueError(f"{op}: 2D x requires stride(1)==1 and stride(0)>=0, got {(xs0, xs1)}")
        if gs1 != 1 or gs0 < 0:
            raise ValueError(f"{op}: 2D gate requires stride(1)==1 and stride(0)>=0, got {(gs0, gs1)}")
        h = k // d
        xs1 = gs1 = d
        x_3d = x.view(m, h, d) if xs0 == k else x.as_strided((m, h, d), (xs0, d, 1))
        gate_3d = gate.view(m, h, d) if gs0 == k else gate.as_strided((m, h, d), (gs0, d, 1))
        linear_alt_shape = None

    if m > _INT32_MAX or k > _INT32_MAX or m * h > _INT32_MAX:
        raise ValueError(f"{op}: dimensions (M={m}, H={h}, D={d}) exceed 32-bit limit")

    if m > 0:
        if ((x.data_ptr() | gate.data_ptr() | weight.data_ptr()) & 15) != 0:
            raise ValueError(f"{op}: x, gate, and weight must be 16-byte aligned")
        if m > 1 and ((xs0 | gs0) & 7) != 0:
            raise ValueError(f"{op}: stride(0) must be divisible by 8 when M > 1, got x={xs0}, gate={gs0}")
        if h > 1 and ((xs1 | gs1) & 7) != 0:
            raise ValueError(f"{op}: stride(1) must be divisible by 8 when H > 1, got x={xs1}, gate={gs1}")

    out_q_buf, out_scale_buf, out_q_arg, out_scale_arg = _prepare_mxfp8_outputs(
        op, m, k, x.shape, linear_alt_shape, swizzled, dev, out_q, out_scale
    )

    aot_fn = _get_aot_fn(op, dev.index)
    if m == 0:
        return out_q_buf, out_scale_buf

    aot_fn(x_3d, gate_3d, weight, out_q_arg, out_scale_arg, eps, act_id, 1 if swizzled else 0)
    return out_q_buf, out_scale_buf


def mla_output_gate_mxfp8_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MLA output gate `x_f32 * sigmoid(gate_f32)` + OCP MXFP8 (`group_size=32`) quantization.

    Eliminates the `[M, K]` BF16 HBM round-trip and separate `mxfp8_quant` launch for DSA/MLA `o_proj`.

    Args:
        x: CUDA BF16 2D `[M, K]` or 3D `[M, H, D]` (`K = H * D`, `K > 0`, `K % 32 == 0`, 16B aligned;
            supports row-strided 2D and strided 3D when `D % 32 == 0`).
        gate: CUDA BF16 matching `x.shape` (same 2D/3D stride support).
        swizzled: `True` emits Blackwell `SWIZZLE_32_4_4` `(ceil(M/128)*128, ceil((K//32)/4)*4)`
            uint8 scales with all padding bytes zeroed in-kernel; `False` emits linear `[M, K//32]`.
        out_q: Optional contiguous `torch.float8_e4m3fn` buffer of shape `[M, K]` (or `x.shape`).
        out_scale: Optional contiguous `torch.uint8` scale buffer.

    Returns:
        `(out_q, out_scale)` ready for `torch._scaled_mm` or `mxfp8_gemm_reduce_scatter`.
    """
    op = "mla_output_gate_mxfp8_quant"
    if type(swizzled) is not bool:
        raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")

    if not x.is_cuda or x.dtype is not torch.bfloat16:
        raise ValueError(f"{op}: x must be a CUDA bfloat16 tensor")
    dev = x.device
    if gate.dtype is not torch.bfloat16 or gate.device != dev:
        raise ValueError(f"{op}: gate must be a CUDA bfloat16 tensor on {dev}")
    nd = x.ndim
    if (nd != 2 and nd != 3) or gate.shape != x.shape:
        raise ValueError(
            f"{op}: x and gate must have matching 2D [M, K] or 3D [M, H, D] shape, "
            f"got x={tuple(x.shape)}, gate={tuple(gate.shape)}"
        )

    if nd == 2:
        m, k = x.shape
        if k <= 0 or (k & 31) != 0 or k > _INT32_MAX:
            raise ValueError(f"{op}: requires 0 < K <= {_INT32_MAX} and K % 32 == 0, got K={k}")
        xs0, xs1 = x.stride()
        gs0, gs1 = gate.stride()
        if xs1 != 1 or xs0 < 0 or gs1 != 1 or gs0 < 0:
            raise ValueError(f"{op}: 2D x/gate require stride(1)==1 and stride(0)>=0")
        if m > 1 and ((xs0 | gs0) & 7) != 0:
            raise ValueError(f"{op}: stride(0) must be divisible by 8 when M > 1, got x={xs0}, gate={gs0}")
        linear_alt_shape: Optional[tuple[int, ...]] = None
    else:
        m, h, d = x.shape
        k = h * d
        if h <= 0 or d <= 0 or (k & 31) != 0 or k > _INT32_MAX:
            raise ValueError(
                f"{op}: 3D input requires H > 0, D > 0, 0 < H*D <= {_INT32_MAX}, (H*D) % 32 == 0, got {(m, h, d)}"
            )
        xs0, xs1, xs2 = x.stride()
        gs0, gs1, gs2 = gate.stride()
        if xs2 != 1 or xs0 < 0 or xs1 < 0 or gs2 != 1 or gs0 < 0 or gs1 < 0:
            raise ValueError(f"{op}: 3D x/gate require stride(2)==1 and non-negative strides")
        if m > 1 and ((xs0 | gs0) & 7) != 0:
            raise ValueError(f"{op}: stride(0) must be divisible by 8 when M > 1, got x={xs0}, gate={gs0}")
        if h > 1 and (xs1 != d or gs1 != d):
            if (d & 31) != 0:
                raise ValueError(f"{op}: head-strided 3D input requires D divisible by 32, got D={d}")
            if m > 0 and ((xs1 | gs1) & 7) != 0:
                raise ValueError(
                    f"{op}: head-strided 3D input requires stride(1) divisible by 8, got x={xs1}, gate={gs1}"
                )
        linear_alt_shape = (m, h, d >> 5) if (d & 31) == 0 else None

    if m > _INT32_MAX:
        raise ValueError(f"{op}: M={m} exceeds 32-bit limit {_INT32_MAX}")
    if m > 0 and ((x.data_ptr() | gate.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: x and gate must be 16-byte aligned")

    out_q_buf, out_scale_buf, out_q_arg, out_scale_arg = _prepare_mxfp8_outputs(
        op, m, k, x.shape, linear_alt_shape, swizzled, dev, out_q, out_scale
    )

    aot_fn = _get_aot_fn(op, dev.index)
    if m == 0:
        return out_q_buf, out_scale_buf

    aot_fn(x, gate, out_q_arg, out_scale_arg, 1 if swizzled else 0)
    return out_q_buf, out_scale_buf
