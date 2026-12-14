"""Public fused RMSNorm + OCP MXFP8 quantization APIs (`rmsnorm_mxfp8_quant`, `fused_add_rmsnorm_mxfp8_quant`).

Dispatches deterministically to precompiled SM100/SM103 CUDA AOT TVM-FFI kernels with
strict fail-fast validation, zero silent fallback, and zero-copy `float8_e4m3fn` <-> `uint8` views.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.norm import (
    _buffers_overlap,
    _same_2d_layout,
    _strided_2d_overlap,
    _validate_eps,
)
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "rmsnorm_mxfp8_quant",
    "fused_add_rmsnorm_mxfp8_quant",
]

_INT32_MAX = (1 << 31) - 1
_RMSNORM_MXFP8_KEY: StaticKey = canonicalize_key(dtype="bf16")


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.ndim == 2 and b.ndim == 2:
        return _strided_2d_overlap(a, b)
    return _buffers_overlap(a, b)


def _validate_bf16_match_2d(
    op_name: str,
    name: str,
    t: object,
    x: torch.Tensor,
    m: int,
    k: int,
    dev: torch.device,
    *,
    require_disjoint_rows: bool,
) -> torch.Tensor:
    if (
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device != dev
        or t.dtype != torch.bfloat16
        or t.shape != x.shape
    ):
        raise ValueError(
            f"{op_name}: {name} must be a CUDA bfloat16 tensor of shape {tuple(x.shape)} on {dev}"
        )
    if t.ndim == 2:
        if t.stride(1) != 1 or t.stride(0) < 0:
            raise ValueError(
                f"{op_name}: {name} requires row-major 2D layout (stride(1)==1, stride(0)>=0), "
                f"got stride={t.stride()}"
            )
        if require_disjoint_rows and m > 1 and t.stride(0) < k:
            raise ValueError(
                f"{op_name}: {name} rows must not overlap (stride(0)={t.stride(0)} < K={k})"
            )
        t_2d = t
    else:
        if not t.is_contiguous():
            raise ValueError(
                f"{op_name}: {name} must be contiguous for ndim > 2 (got ndim={t.ndim})"
            )
        t_2d = t.view(-1, k)

    if m > 0:
        if (t_2d.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: {name} must be 16-byte aligned")
        if m > 1 and (t_2d.stride(0) % 8) != 0:
            raise ValueError(
                f"{op_name}: {name}.stride(0) must be divisible by 8, got {t_2d.stride(0)}"
            )
    return t_2d


def rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    residual: Optional[torch.Tensor] = None,
    swizzled: bool = True,
    return_bf16: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    out_bf16: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Fused [Add +] RMSNorm + OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0) quantization.

    Computes in a single AOT kernel launch:
      1. Optional in-place residual add (`residual is not None`):
           `residual = bf16(x + residual)` (exact match with `fused_add_rmsnorm`)
      2. FP32 RMSNorm on `h = residual` (or `x` if `residual is None`):
           `inv_rms = rsqrt(mean(h.float()^2) + eps)`
           `y_f32   = (h.float() * inv_rms) * weight.float()`
      3. Optional BF16 normed output write (`return_bf16=True` or `out_bf16 is not None`):
           `out_bf16 = y_f32.to(bfloat16)`
      4. OCP MXFP8 quantization directly on `y_f32` (`group_size=32`, exact UE8M0 RCEIL):
           - `swizzled=True`: Blackwell `SWIZZLE_32_4_4` `(ceil(M/128)*128, ceil((K//32)/4)*4)`
             uint8 with all row & column padding bytes zeroed in-kernel.
           - `swizzled=False`: contiguous `(*x.shape[:-1], K // 32)` uint8.

    Returns:
      - `residual is None` and no BF16 output: `(out_q, out_scale)`
      - `residual is None` and BF16 output:    `(out_q, out_scale, out_bf16)`
      - `residual is not None` and no BF16:    `(out_q, out_scale, residual)`
      - `residual is not None` and BF16:       `(out_q, out_scale, residual, out_bf16)`
    """
    op_name = "rmsnorm_mxfp8_quant"
    eps = _validate_eps(op_name, eps)
    if not isinstance(swizzled, bool):
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    if not isinstance(return_bf16, bool):
        raise ValueError(f"{op_name}: return_bf16 must be a bool, got {type(return_bf16).__name__}")

    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError(f"{op_name}: x must be a CUDA tensor")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"{op_name}: x must be torch.bfloat16, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(f"{op_name}: x must be at least 2D [..., K], got shape {tuple(x.shape)}")

    dev = x.device
    k = x.shape[-1]
    if k == 0 or (k % 32) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"{op_name}: requires 0 < K <= {_INT32_MAX} and K divisible by 32, got K={k}"
        )

    if x.ndim == 2:
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(
                f"{op_name}: x requires row-major 2D layout (stride(1)==1, stride(0)>=0), "
                f"got stride={x.stride()}"
            )
        x_2d = x
    else:
        if not x.is_contiguous():
            raise ValueError(f"{op_name}: x must be contiguous for ndim > 2 (got ndim={x.ndim})")
        x_2d = x.view(-1, k)

    m = x_2d.shape[0]
    max_rows = (_INT32_MAX - 127) if swizzled else _INT32_MAX
    if m > max_rows:
        raise ValueError(f"{op_name}: supports at most {max_rows} rows, got M={m}")
    if m > 0:
        if (x_2d.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: x must be 16-byte aligned")
        if m > 1 and (x_2d.stride(0) % 8) != 0:
            raise ValueError(f"{op_name}: x.stride(0) must be divisible by 8, got {x_2d.stride(0)}")

    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != dev
        or weight.dtype != torch.bfloat16
        or weight.shape != (k,)
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: weight must be contiguous CUDA bfloat16 of shape ({k},) on {dev}"
        )
    if m > 0 and (weight.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: weight must be 16-byte aligned")

    has_residual = residual is not None
    if has_residual:
        res_2d = _validate_bf16_match_2d(
            op_name, "residual", residual, x, m, k, dev, require_disjoint_rows=True
        )
        if _buffers_overlap(res_2d, weight):
            raise ValueError(f"{op_name}: residual must not alias weight")
        if _overlaps(res_2d, x_2d) and not _same_2d_layout(res_2d, x_2d):
            raise ValueError(f"{op_name}: residual may only alias x with identical layout")
    else:
        res_2d = x_2d

    if out_q is None:
        out_q_buf = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            not isinstance(out_q, torch.Tensor)
            or not out_q.is_cuda
            or out_q.device != dev
            or out_q.dtype != torch.float8_e4m3fn
            or out_q.shape != x.shape
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape {tuple(x.shape)} on {dev}"
            )
        if m > 0 and (out_q.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: out_q must be 16-byte aligned")
        out_q_buf = out_q

    num_groups = k // 32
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
                or out_scale.shape not in ((padded_m, padded_g), (expected_numel,))
            ):
                raise ValueError(
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 of shape "
                    f"({padded_m}, {padded_g}) or ({expected_numel},) on {dev}"
                )
            if m > 0 and (out_scale.data_ptr() & 15) != 0:
                raise ValueError(f"{op_name} (swizzled=True): out_scale must be 16-byte aligned")
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(-1)
    else:
        scale_shape = (*x.shape[:-1], num_groups)
        if out_scale is None:
            out_scale_buf = torch.empty(scale_shape, dtype=torch.uint8, device=dev)
        else:
            if (
                not isinstance(out_scale, torch.Tensor)
                or not out_scale.is_cuda
                or out_scale.device != dev
                or out_scale.dtype != torch.uint8
                or out_scale.shape != scale_shape
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 of shape "
                    f"{scale_shape} on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(m, num_groups)

    write_bf16 = return_bf16 or (out_bf16 is not None)
    if write_bf16:
        if out_bf16 is None:
            out_bf16_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=dev)
            out_bf16_2d = out_bf16_buf.view(m, k)
        else:
            out_bf16_buf = out_bf16
            out_bf16_2d = _validate_bf16_match_2d(
                op_name, "out_bf16", out_bf16, x, m, k, dev, require_disjoint_rows=True
            )
            if _buffers_overlap(out_bf16_2d, weight):
                raise ValueError(f"{op_name}: out_bf16 must not alias weight")
            if has_residual and _overlaps(out_bf16_2d, res_2d):
                raise ValueError(f"{op_name}: out_bf16 must not alias residual")
            if _overlaps(out_bf16_2d, x_2d) and not _same_2d_layout(out_bf16_2d, x_2d):
                raise ValueError(f"{op_name}: out_bf16 may only alias x with identical layout")
    else:
        out_bf16_buf = None
        out_bf16_2d = x_2d

    if (
        _buffers_overlap(out_q_buf, x)
        or _buffers_overlap(out_q_buf, weight)
        or _buffers_overlap(out_scale_buf, x)
        or _buffers_overlap(out_scale_buf, weight)
        or _buffers_overlap(out_q_buf, out_scale_buf)
        or (has_residual and (_buffers_overlap(out_q_buf, residual) or _buffers_overlap(out_scale_buf, residual)))  # type: ignore[arg-type]
        or (write_bf16 and (_buffers_overlap(out_q_buf, out_bf16_buf) or _buffers_overlap(out_scale_buf, out_bf16_buf)))  # type: ignore[arg-type]
    ):
        raise ValueError(f"{op_name}: out_q and out_scale must not alias any other tensor")

    aot_fn = require_aot_kernel("rmsnorm_mxfp8_quant", _RMSNORM_MXFP8_KEY, device_index=dev.index)
    if m > 0:
        out_q_u8 = out_q_buf.view(torch.uint8).view(m, k)
        aot_fn(
            x_2d,
            weight,
            res_2d,
            out_q_u8,
            out_scale_arg,
            out_bf16_2d,
            float(eps),
            1 if has_residual else 0,
            1 if write_bf16 else 0,
            1 if swizzled else 0,
        )

    if has_residual:
        if write_bf16:
            return out_q_buf, out_scale_buf, residual, out_bf16_buf  # type: ignore[return-value]
        return out_q_buf, out_scale_buf, residual  # type: ignore[return-value]
    if write_bf16:
        return out_q_buf, out_scale_buf, out_bf16_buf  # type: ignore[return-value]
    return out_q_buf, out_scale_buf


def fused_add_rmsnorm_mxfp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    swizzled: bool = True,
    return_bf16: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    out_bf16: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """In-place `residual += x` fused with RMSNorm + OCP MXFP8 quantization.

    Thin wrapper delegating directly to `rmsnorm_mxfp8_quant(..., residual=residual, ...)`.
    Returns `(out_q, out_scale, residual)` or `(out_q, out_scale, residual, out_bf16)`.
    """
    if residual is None:
        raise ValueError("fused_add_rmsnorm_mxfp8_quant: residual must not be None")
    return rmsnorm_mxfp8_quant(
        x,
        weight,
        eps=eps,
        residual=residual,
        swizzled=swizzled,
        return_bf16=return_bf16,
        out_q=out_q,
        out_scale=out_scale,
        out_bf16=out_bf16,
    )
