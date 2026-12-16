"""Public fused RMSNorm + OCP MXFP8 quantization APIs (`rmsnorm_mxfp8_quant`, `fused_add_rmsnorm_mxfp8_quant`).

Dispatches deterministically to precompiled SM100/SM103 CUDA AOT TVM-FFI kernels with
strict fail-fast validation, zero silent fallback, and zero-copy `float8_e4m3fn` <-> `uint8` views.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.norm import _validate_eps
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

__all__ = [
    "rmsnorm_mxfp8_quant",
    "fused_add_rmsnorm_mxfp8_quant",
]

_INT32_MAX = (1 << 31) - 1
_RMSNORM_MXFP8_KEY: StaticKey = canonicalize_key(dtype="bf16")
_FN_CACHE: dict[Optional[int], Any] = register_kernel_cache({})


def _get_fn(dev_idx: Optional[int]) -> Any:
    fn = _FN_CACHE.get(dev_idx)
    if fn is None:
        fn = require_aot_kernel("rmsnorm_mxfp8_quant", _RMSNORM_MXFP8_KEY, device_index=dev_idx)
        _FN_CACHE[dev_idx] = fn
    return fn


def _validate_bf16_match_2d(
    op_name: str,
    name: str,
    t: torch.Tensor,
    x_shape: torch.Size,
    m: int,
    k: int,
    dev: torch.device,
) -> torch.Tensor:
    if t.dtype is not torch.bfloat16 or t.device != dev or t.shape != x_shape:
        raise ValueError(
            f"{op_name}: {name} must be a CUDA bfloat16 tensor of shape {tuple(x_shape)} on {dev}"
        )
    if t.ndim == 2:
        s0, s1 = t.stride()
        if s1 != 1 or s0 < 0:
            raise ValueError(
                f"{op_name}: {name} requires row-major 2D layout (stride(1)==1, stride(0)>=0), "
                f"got stride={(s0, s1)}"
            )
        if m > 1:
            if s0 < k:
                raise ValueError(
                    f"{op_name}: {name} rows must not overlap (stride(0)={s0} < K={k})"
                )
            if (s0 & 7) != 0:
                raise ValueError(f"{op_name}: {name}.stride(0) must be divisible by 8, got {s0}")
        t_2d = t
    else:
        if not t.is_contiguous():
            raise ValueError(
                f"{op_name}: {name} must be contiguous for ndim > 2 (got ndim={t.ndim})"
            )
        t_2d = t.view(-1, k)
    if m > 0 and (t_2d.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: {name} must be 16-byte aligned")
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
    if type(swizzled) is not bool:
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    if type(return_bf16) is not bool:
        raise ValueError(f"{op_name}: return_bf16 must be a bool, got {type(return_bf16).__name__}")

    if not x.is_cuda or x.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name}: x must be a CUDA bfloat16 tensor")
    nd = x.ndim
    if nd < 2:
        raise ValueError(f"{op_name}: x must be at least 2D [..., K], got shape {tuple(x.shape)}")

    dev = x.device
    x_shape = x.shape
    k = x_shape[-1]
    if k == 0 or (k & 31) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"{op_name}: requires 0 < K <= {_INT32_MAX} and K divisible by 32, got K={k}"
        )

    if nd == 2:
        xs0, xs1 = x.stride()
        if xs1 != 1 or xs0 < 0:
            raise ValueError(
                f"{op_name}: x requires row-major 2D layout (stride(1)==1, stride(0)>=0), "
                f"got stride={(xs0, xs1)}"
            )
        m = x_shape[0]
        if m > 1 and (xs0 & 7) != 0:
            raise ValueError(f"{op_name}: x.stride(0) must be divisible by 8, got {xs0}")
        x_2d = x
    else:
        if not x.is_contiguous():
            raise ValueError(f"{op_name}: x must be contiguous for ndim > 2 (got ndim={nd})")
        x_2d = x.view(-1, k)
        m = x_2d.shape[0]

    max_rows = (_INT32_MAX - 127) if swizzled else _INT32_MAX
    if m > max_rows:
        raise ValueError(f"{op_name}: supports at most {max_rows} rows, got M={m}")

    if (
        weight.dtype is not torch.bfloat16
        or weight.device != dev
        or weight.ndim != 1
        or weight.shape[0] != k
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: weight must be contiguous CUDA bfloat16 of shape ({k},) on {dev}"
        )

    has_residual = residual is not None
    res_2d = _validate_bf16_match_2d(op_name, "residual", residual, x_shape, m, k, dev) if has_residual else x_2d

    if out_q is None:
        out_q_buf = torch.empty(x_shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            out_q.dtype is not torch.float8_e4m3fn
            or out_q.device != dev
            or out_q.shape != x_shape
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape {tuple(x_shape)} on {dev}"
            )
        out_q_buf = out_q

    num_groups = k >> 5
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
                    f"{op_name} (swizzled=True): out_scale must be contiguous CUDA uint8 of shape "
                    f"({padded_m}, {padded_g}) or ({expected_numel},) on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if out_scale_buf.ndim == 1 else out_scale_buf.view(-1)
    else:
        scale_shape = (m, num_groups) if nd == 2 else (*x_shape[:-1], num_groups)
        if out_scale is None:
            out_scale_buf = torch.empty(scale_shape, dtype=torch.uint8, device=dev)
        else:
            if (
                out_scale.dtype is not torch.uint8
                or out_scale.device != dev
                or out_scale.shape != scale_shape
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (swizzled=False): out_scale must be contiguous CUDA uint8 of shape "
                    f"{scale_shape} on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if nd == 2 else out_scale_buf.view(m, num_groups)

    write_bf16 = return_bf16 or (out_bf16 is not None)
    if write_bf16:
        if out_bf16 is None:
            out_bf16_buf = torch.empty(x_shape, dtype=torch.bfloat16, device=dev)
            out_bf16_2d = out_bf16_buf if nd == 2 else out_bf16_buf.view(m, k)
        else:
            out_bf16_buf = out_bf16
            out_bf16_2d = _validate_bf16_match_2d(op_name, "out_bf16", out_bf16, x_shape, m, k, dev)
    else:
        out_bf16_buf = None
        out_bf16_2d = x_2d

    if m > 0:
        ptr_or = x_2d.data_ptr() | weight.data_ptr() | out_q_buf.data_ptr()
        if swizzled:
            ptr_or |= out_scale_buf.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError(f"{op_name}: tensors must be 16-byte aligned")

    aot_fn = _get_fn(dev.index)
    if m > 0:
        out_q_u8 = out_q_buf.view(torch.uint8)
        if nd != 2:
            out_q_u8 = out_q_u8.view(m, k)
        aot_fn(
            x_2d,
            weight,
            res_2d,
            out_q_u8,
            out_scale_arg,
            out_bf16_2d,
            eps,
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
