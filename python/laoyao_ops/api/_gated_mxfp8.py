"""Public fused Gated RMSNorm + MXFP8 and MLA Output Gate + MXFP8 operator APIs.

Provides Blackwell SM100/SM103 offline CUDA AOT TVM-FFI APIs with strict fail-fast
validation, zero silent fallback, zero `cutlass` runtime imports, and CUDA Graph safety:
  1. `fused_rmsnorm_gated_mxfp8_quant` (KDA `o_proj` input prep)
  2. `mla_output_gate_mxfp8_quant` (DSA/MLA `o_proj` input prep)
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.norm import _buffers_overlap, _validate_eps
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "fused_rmsnorm_gated_mxfp8_quant",
    "mla_output_gate_mxfp8_quant",
]

_INT32_MAX: int = (1 << 31) - 1
_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16")
_AOT_FN_CACHE: dict[tuple[str, int], Any] = {}


def _get_aot_fn(op_name: str, dev: torch.device) -> Any:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (op_name, idx)
    fn = _AOT_FN_CACHE.get(cache_key)
    if fn is None:
        fn = require_aot_kernel(op_name, _BF16_KEY, device_index=idx)
        _AOT_FN_CACHE[cache_key] = fn
    return fn


def _prepare_mxfp8_outputs(
    op_name: str,
    m: int,
    k: int,
    x_shape: tuple[int, ...],
    linear_alt_shape: Optional[tuple[int, ...]],
    swizzled: bool,
    dev: torch.device,
    out_q: Optional[torch.Tensor],
    out_scale: Optional[torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_groups = k // 32
    if m * num_groups > _INT32_MAX:
        raise ValueError(
            f"{op_name}: M*(K/32)={m * num_groups} exceeds 32-bit limit {_INT32_MAX}"
        )

    q_default_shape = (m, k)
    q_valid_shapes = (q_default_shape,) if x_shape == q_default_shape else (q_default_shape, x_shape)
    if out_q is None:
        out_q_buf = torch.empty(q_default_shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            not isinstance(out_q, torch.Tensor)
            or not out_q.is_cuda
            or out_q.device != dev
            or out_q.dtype != torch.float8_e4m3fn
            or not out_q.is_contiguous()
            or tuple(out_q.shape) not in q_valid_shapes
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn on {dev} with shape "
                f"in {q_valid_shapes}, got {getattr(out_q, 'shape', None)}/{getattr(out_q, 'dtype', None)}"
            )
        out_q_buf = out_q

    if swizzled:
        padded_m, padded_g = mxfp8_swizzled_scale_shape(m, k)
        expected_numel = padded_m * padded_g
        if out_scale is None:
            out_scale_buf = torch.empty((padded_m, padded_g), dtype=torch.uint8, device=dev)
        else:
            if (
                not isinstance(out_scale, torch.Tensor)
                or not out_scale.is_cuda
                or out_scale.device != dev
                or out_scale.dtype != torch.uint8
                or not out_scale.is_contiguous()
                or tuple(out_scale.shape) not in ((padded_m, padded_g), (expected_numel,))
            ):
                raise ValueError(
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 on {dev} "
                    f"of shape ({padded_m}, {padded_g}) or ({expected_numel},)"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(-1)
    else:
        s_default_shape = (m, num_groups)
        s_valid_shapes = (
            (s_default_shape,)
            if linear_alt_shape is None or linear_alt_shape == s_default_shape
            else (s_default_shape, linear_alt_shape)
        )
        if out_scale is None:
            out_scale_buf = torch.empty(s_default_shape, dtype=torch.uint8, device=dev)
        else:
            if (
                not isinstance(out_scale, torch.Tensor)
                or not out_scale.is_cuda
                or out_scale.device != dev
                or out_scale.dtype != torch.uint8
                or not out_scale.is_contiguous()
                or tuple(out_scale.shape) not in s_valid_shapes
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 on {dev} "
                    f"with shape in {s_valid_shapes}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(m, num_groups)

    if _buffers_overlap(out_q_buf, out_scale_buf):
        raise ValueError(f"{op_name}: out_q and out_scale must not alias or overlap")
    for inp in inputs:
        if _buffers_overlap(out_q_buf, inp) or _buffers_overlap(out_scale_buf, inp):
            raise ValueError(f"{op_name}: out_q and out_scale must not alias or overlap inputs")

    if m > 0:
        if (out_q_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: out_q must be 16-byte aligned")
        if swizzled and (out_scale_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name} (swizzled=True): out_scale must be 16-byte aligned")

    out_q_arg = out_q_buf.view(torch.uint8).view(m, k)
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
    if not isinstance(swizzled, bool):
        raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")
    if activation == "sigmoid":
        act_id = 0
    elif activation in ("silu", "swish"):
        act_id = 1
    else:
        raise ValueError(
            f"{op}: activation must be 'sigmoid', 'silu', or 'swish', got {activation!r}"
        )

    if not (isinstance(x, torch.Tensor) and isinstance(gate, torch.Tensor) and isinstance(weight, torch.Tensor)):
        raise ValueError(f"{op}: x, gate, and weight must be CUDA torch.Tensors")
    if not (x.is_cuda and gate.is_cuda and weight.is_cuda):
        raise ValueError(f"{op}: x, gate, and weight must be CUDA tensors")
    dev = x.device
    if gate.device != dev or weight.device != dev:
        raise ValueError(f"{op}: x, gate, and weight must be on the same CUDA device")
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"{op}: x and gate must be bfloat16, got x={x.dtype}, gate={gate.dtype}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{op}: weight must be bfloat16 or float32, got {weight.dtype}")
    if x.ndim not in (2, 3) or gate.shape != x.shape:
        raise ValueError(
            f"{op}: x and gate must have matching 2D [M, K] or 3D [M, H, D] shape, "
            f"got x={tuple(x.shape)}, gate={tuple(gate.shape)}"
        )
    if weight.ndim != 1 or not weight.is_contiguous():
        raise ValueError(f"{op}: weight must be contiguous 1D [D], got shape={tuple(weight.shape)}")

    if x.ndim == 3:
        m, h, d = x.shape
        if h <= 0 or d <= 0 or (d % 32) != 0 or d > _INT32_MAX:
            raise ValueError(
                f"{op}: 3D input requires H > 0, 0 < D <= {_INT32_MAX}, D % 32 == 0, got {(m, h, d)}"
            )
        if weight.shape != (d,):
            raise ValueError(f"{op}: weight must have shape ({d},), got {tuple(weight.shape)}")
        if x.stride(2) != 1 or x.stride(0) < 0 or x.stride(1) < 0:
            raise ValueError(
                f"{op}: 3D x requires stride(2)==1 and non-negative strides, got {x.stride()}"
            )
        if gate.stride(2) != 1 or gate.stride(0) < 0 or gate.stride(1) < 0:
            raise ValueError(
                f"{op}: 3D gate requires stride(2)==1 and non-negative strides, got {gate.stride()}"
            )
        k = h * d
        x_3d = x
        gate_3d = gate
        linear_alt_shape: Optional[tuple[int, ...]] = (m, h, d // 32)
    else:
        m, k = x.shape
        d = weight.shape[0]
        if d <= 0 or (d % 32) != 0 or d > _INT32_MAX:
            raise ValueError(
                f"{op}: weight length D must satisfy 0 < D <= {_INT32_MAX} and D % 32 == 0, got D={d}"
            )
        if k <= 0 or (k % d) != 0:
            raise ValueError(f"{op}: 2D input width K={k} must be > 0 and divisible by D={d}")
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(
                f"{op}: 2D x requires stride(1)==1 and stride(0)>=0, got {x.stride()}"
            )
        if gate.stride(1) != 1 or gate.stride(0) < 0:
            raise ValueError(
                f"{op}: 2D gate requires stride(1)==1 and stride(0)>=0, got {gate.stride()}"
            )
        h = k // d
        x_3d = x.as_strided((m, h, d), (x.stride(0), d, 1))
        gate_3d = gate.as_strided((m, h, d), (gate.stride(0), d, 1))
        linear_alt_shape = None

    if m > _INT32_MAX or k > _INT32_MAX or m * h > _INT32_MAX:
        raise ValueError(f"{op}: dimensions (M={m}, H={h}, D={d}) exceed 32-bit limit")

    if m > 0:
        if (x.data_ptr() & 15) != 0 or (gate.data_ptr() & 15) != 0 or (weight.data_ptr() & 15) != 0:
            raise ValueError(f"{op}: x, gate, and weight must be 16-byte aligned")
        if m > 1 and ((x_3d.stride(0) % 8) != 0 or (gate_3d.stride(0) % 8) != 0):
            raise ValueError(
                f"{op}: stride(0) must be divisible by 8 when M > 1, "
                f"got x={x_3d.stride(0)}, gate={gate_3d.stride(0)}"
            )
        if h > 1 and ((x_3d.stride(1) % 8) != 0 or (gate_3d.stride(1) % 8) != 0):
            raise ValueError(
                f"{op}: stride(1) must be divisible by 8 when H > 1, "
                f"got x={x_3d.stride(1)}, gate={gate_3d.stride(1)}"
            )

    out_q_buf, out_scale_buf, out_q_arg, out_scale_arg = _prepare_mxfp8_outputs(
        op,
        m,
        k,
        tuple(x.shape),
        linear_alt_shape,
        swizzled,
        dev,
        out_q,
        out_scale,
        (x, gate, weight),
    )

    aot_fn = _get_aot_fn(op, dev)
    if m == 0:
        return out_q_buf, out_scale_buf

    aot_fn(x_3d, gate_3d, weight, out_q_arg, out_scale_arg, float(eps), act_id, 1 if swizzled else 0)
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
    if not isinstance(swizzled, bool):
        raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")

    if not (isinstance(x, torch.Tensor) and isinstance(gate, torch.Tensor)):
        raise ValueError(f"{op}: x and gate must be CUDA torch.Tensors")
    if not (x.is_cuda and gate.is_cuda):
        raise ValueError(f"{op}: x and gate must be CUDA tensors")
    dev = x.device
    if gate.device != dev:
        raise ValueError(f"{op}: x and gate must be on the same CUDA device")
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"{op}: x and gate must be bfloat16, got x={x.dtype}, gate={gate.dtype}")
    if x.ndim not in (2, 3) or gate.shape != x.shape:
        raise ValueError(
            f"{op}: x and gate must have matching 2D [M, K] or 3D [M, H, D] shape, "
            f"got x={tuple(x.shape)}, gate={tuple(gate.shape)}"
        )

    if x.ndim == 2:
        m, k = x.shape
        if k <= 0 or (k % 32) != 0 or k > _INT32_MAX:
            raise ValueError(f"{op}: requires 0 < K <= {_INT32_MAX} and K % 32 == 0, got K={k}")
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(
                f"{op}: 2D x requires stride(1)==1 and stride(0)>=0, got {x.stride()}"
            )
        if gate.stride(1) != 1 or gate.stride(0) < 0:
            raise ValueError(
                f"{op}: 2D gate requires stride(1)==1 and stride(0)>=0, got {gate.stride()}"
            )
        if m > 1 and ((x.stride(0) % 8) != 0 or (gate.stride(0) % 8) != 0):
            raise ValueError(
                f"{op}: stride(0) must be divisible by 8 when M > 1, "
                f"got x={x.stride(0)}, gate={gate.stride(0)}"
            )
        linear_alt_shape: Optional[tuple[int, ...]] = None
    else:
        m, h, d = x.shape
        k = h * d
        if h <= 0 or d <= 0 or (k % 32) != 0 or k > _INT32_MAX:
            raise ValueError(
                f"{op}: 3D input requires H > 0, D > 0, 0 < H*D <= {_INT32_MAX}, (H*D) % 32 == 0, "
                f"got {(m, h, d)}"
            )
        if x.stride(2) != 1 or x.stride(0) < 0 or x.stride(1) < 0:
            raise ValueError(
                f"{op}: 3D x requires stride(2)==1 and non-negative strides, got {x.stride()}"
            )
        if gate.stride(2) != 1 or gate.stride(0) < 0 or gate.stride(1) < 0:
            raise ValueError(
                f"{op}: 3D gate requires stride(2)==1 and non-negative strides, got {gate.stride()}"
            )
        if m > 1 and ((x.stride(0) % 8) != 0 or (gate.stride(0) % 8) != 0):
            raise ValueError(
                f"{op}: stride(0) must be divisible by 8 when M > 1, "
                f"got x={x.stride(0)}, gate={gate.stride(0)}"
            )
        if h > 1 and (x.stride(1) != d or gate.stride(1) != d):
            if (d % 32) != 0:
                raise ValueError(
                    f"{op}: head-strided 3D input requires D divisible by 32, got D={d}"
                )
            if m > 0 and ((x.stride(1) % 8) != 0 or (gate.stride(1) % 8) != 0):
                raise ValueError(
                    f"{op}: head-strided 3D input requires stride(1) divisible by 8, "
                    f"got x={x.stride(1)}, gate={gate.stride(1)}"
                )
        linear_alt_shape = (m, h, d // 32) if (d % 32) == 0 else None

    if m > _INT32_MAX:
        raise ValueError(f"{op}: M={m} exceeds 32-bit limit {_INT32_MAX}")
    if m > 0 and ((x.data_ptr() & 15) != 0 or (gate.data_ptr() & 15) != 0):
        raise ValueError(f"{op}: x and gate must be 16-byte aligned")

    out_q_buf, out_scale_buf, out_q_arg, out_scale_arg = _prepare_mxfp8_outputs(
        op,
        m,
        k,
        tuple(x.shape),
        linear_alt_shape,
        swizzled,
        dev,
        out_q,
        out_scale,
        (x, gate),
    )

    aot_fn = _get_aot_fn(op, dev)
    if m == 0:
        return out_q_buf, out_scale_buf

    aot_fn(x, gate, out_q_arg, out_scale_arg, 1 if swizzled else 0)
    return out_q_buf, out_scale_buf
