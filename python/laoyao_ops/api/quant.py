"""Public quantization operator APIs (`mxfp8_quant`, `fp8_quant`).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation, zero silent fallback, and zero-copy
`torch.float8_e4m3fn` <-> `uint8` TVM-FFI ABI views.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

_INT32_MAX = (1 << 31) - 1

_MXFP8_KEYS: dict[tuple[torch.dtype, bool], StaticKey] = {
    (torch.bfloat16, False): canonicalize_key(in_dtype="bf16", swizzled=False),
    (torch.bfloat16, True): canonicalize_key(in_dtype="bf16", swizzled=True),
    (torch.float32, False): canonicalize_key(in_dtype="fp32", swizzled=False),
    (torch.float32, True): canonicalize_key(in_dtype="fp32", swizzled=True),
}

_FP8_KEYS: dict[tuple[torch.dtype, str], StaticKey] = {
    (torch.bfloat16, "group"): canonicalize_key(in_dtype="bf16", mode="group"),
    (torch.bfloat16, "per_token"): canonicalize_key(in_dtype="bf16", mode="per_token"),
    (torch.float32, "group"): canonicalize_key(in_dtype="fp32", mode="group"),
    (torch.float32, "per_token"): canonicalize_key(in_dtype="fp32", mode="per_token"),
}


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def mxfp8_swizzled_scale_shape(rows: int, k: int) -> tuple[int, int]:
    """Return `(padded_m, padded_g)` shape for Blackwell `SWIZZLE_32_4_4` MXFP8 scales."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"rows must be an int >= 0, got {rows!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or (k % 32) != 0:
        raise ValueError(f"k must be an int > 0 and divisible by 32, got {k!r}")
    padded_m = ((rows + 127) // 128) * 128
    padded_g = (((k // 32) + 3) // 4) * 4
    return padded_m, padded_g


def _prepare_quant_input_2d(
    op_name: str,
    x: torch.Tensor,
    k_div: int,
) -> tuple[torch.Tensor, int, int, int]:
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError(f"{op_name} requires a CUDA tensor")
    if x.dtype == torch.bfloat16:
        stride_div = 8
    elif x.dtype == torch.float32:
        stride_div = 4
    else:
        raise ValueError(
            f"{op_name} only supports torch.bfloat16 or torch.float32 input, got {x.dtype}"
        )
    if x.ndim < 2:
        raise ValueError(f"{op_name} requires at least 2D input [..., K], got shape {tuple(x.shape)}")

    k = x.shape[-1]
    if k == 0 or (k % k_div) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"{op_name} requires 0 < K <= {_INT32_MAX} and K divisible by {k_div}, got K={k}"
        )

    if x.ndim == 2:
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(
                f"{op_name} requires row-major 2D x with unit inner stride and non-negative row stride, "
                f"got x.stride={x.stride()}"
            )
        x_2d = x
    else:
        if not x.is_contiguous():
            raise ValueError(f"{op_name} requires contiguous input for ndim > 2 (got ndim={x.ndim})")
        x_2d = x.view(-1, k)

    m = x_2d.shape[0]
    if m > _INT32_MAX:
        raise ValueError(f"{op_name} supports at most {_INT32_MAX} rows, got M={m}")
    if m > 0:
        if m > 1 and (x_2d.stride(0) % stride_div) != 0:
            raise ValueError(
                f"{op_name} requires 2D x.stride(0) divisible by {stride_div} for {x.dtype}, "
                f"got x.stride(0)={x_2d.stride(0)}"
            )
        if (x_2d.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name} requires 16-byte aligned input tensor")
    return x_2d, m, k, stride_div


def mxfp8_quant(
    x: torch.Tensor,
    swizzled: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP8 quantization (`group_size=32`, E4M3FN data + UE8M0 power-of-2 scales).

    Args:
        x: BF16 or FP32 CUDA tensor `[..., K]` with `K > 0, K % 32 == 0` (2D row-strided supported).
        swizzled: If `False`, returns contiguous `[..., K // 32]` uint8 scales.
            If `True`, returns Blackwell `tcgen05` / cuBLASLt `SWIZZLE_32_4_4` 128x4 uint8 scales
            of shape `(ceil(M/128)*128, ceil((K//32)/4)*4)` with all padding bytes zeroed in-kernel.
        out_q: Optional preallocated `torch.float8_e4m3fn` output tensor matching `x.shape`.
        out_scale: Optional preallocated `torch.uint8` scale tensor (for `swizzled=True`, either 2D
            `(padded_m, padded_g)` or 1D `(padded_m * padded_g,)` contiguous).

    Returns:
        `(out_q, out_scale)` where `out_q` has dtype `torch.float8_e4m3fn` and `out_scale` has
        dtype `torch.uint8`.
    """
    if not isinstance(swizzled, bool):
        raise ValueError(f"mxfp8_quant: swizzled must be a bool, got {type(swizzled).__name__}")

    x_2d, m, k, _ = _prepare_quant_input_2d("mxfp8_quant", x, k_div=32)
    dev = x.device
    num_groups = k // 32
    if m * num_groups > _INT32_MAX:
        raise ValueError(
            f"mxfp8_quant exceeds 32-bit group grid limit: M*(K/32)={m * num_groups} > {_INT32_MAX}"
        )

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
                f"mxfp8_quant: out_q must be contiguous CUDA float8_e4m3fn of shape {tuple(x.shape)} "
                f"on {dev}"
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
                or out_scale.shape not in ((padded_m, padded_g), (expected_numel,))
            ):
                raise ValueError(
                    f"mxfp8_quant (swizzled=True): out_scale must be contiguous CUDA uint8 of shape "
                    f"({padded_m}, {padded_g}) or ({expected_numel},) on {dev}"
                )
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
                    f"mxfp8_quant (swizzled=False): out_scale must be contiguous CUDA uint8 of shape "
                    f"{scale_shape} on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.view(m, num_groups)

    if _buffers_overlap(out_q_buf, x) or _buffers_overlap(out_scale_buf, x) or _buffers_overlap(out_q_buf, out_scale_buf):
        raise ValueError("mxfp8_quant: out_q, out_scale, and x must not alias or overlap")

    if m > 0:
        if (out_q_buf.data_ptr() & 15) != 0:
            raise ValueError("mxfp8_quant requires 16-byte aligned out_q")
        if swizzled and (out_scale_buf.data_ptr() & 15) != 0:
            raise ValueError("mxfp8_quant (swizzled=True) requires 16-byte aligned out_scale")

    aot_fn = require_aot_kernel("mxfp8_quant", _MXFP8_KEYS[(x.dtype, swizzled)], device_index=dev.index)
    if m == 0:
        return out_q_buf, out_scale_buf

    out_q_u8 = out_q_buf.view(torch.uint8).view(m, k)
    aot_fn(x_2d, out_q_u8, out_scale_arg)
    return out_q_buf, out_scale_buf


def fp8_quant(
    x: torch.Tensor,
    group_size: Optional[int] = 128,
    scale_ue8m0: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token-group or per-token FP8 E4M3FN quantization with FP32 scales.

    Args:
        x: BF16 or FP32 CUDA tensor `[..., K]` (2D row-strided supported).
        group_size: Group size along `K` (`group_size > 0`, `group_size % 8 == 0`, `K % group_size == 0`),
            or `None` for whole-row per-token quantization (`K % 8 == 0` for BF16, `K % 4 == 0` for FP32).
        scale_ue8m0: If `True`, rounds each FP32 scale up to an exact power of two `2^ceil(log2(scale))`.
        out_q: Optional preallocated contiguous `torch.float8_e4m3fn` tensor matching `x.shape`.
        out_scale: Optional preallocated contiguous `torch.float32` tensor of shape
            `(*x.shape[:-1], K // group_size)` (or `(*x.shape[:-1], 1)` for per-token).

    Returns:
        `(out_q, out_scale)` with dtypes `(torch.float8_e4m3fn, torch.float32)`.
    """
    if not isinstance(scale_ue8m0, bool):
        raise ValueError(f"fp8_quant: scale_ue8m0 must be a bool, got {type(scale_ue8m0).__name__}")

    if group_size is None:
        mode = "per_token"
        if not isinstance(x, torch.Tensor):
            raise ValueError("fp8_quant requires a CUDA tensor")
        k_div = 8 if x.dtype == torch.bfloat16 else 4
    else:
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise ValueError(f"fp8_quant: group_size must be int or None, got {type(group_size).__name__}")
        if group_size <= 0 or (group_size % 8) != 0 or group_size > _INT32_MAX:
            raise ValueError(
                f"fp8_quant: group_size must be in (0, {_INT32_MAX}] and divisible by 8, got {group_size}"
            )
        mode = "group"
        k_div = group_size

    x_2d, m, k, _ = _prepare_quant_input_2d("fp8_quant", x, k_div=k_div)
    dev = x.device
    num_groups = 1 if mode == "per_token" else (k // group_size)  # type: ignore[operator]
    if mode == "group" and m * num_groups > _INT32_MAX:
        raise ValueError(
            f"fp8_quant exceeds 32-bit group grid limit: M*(K/group_size)={m * num_groups} > {_INT32_MAX}"
        )
    scale_shape = (*x.shape[:-1], num_groups)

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
                f"fp8_quant: out_q must be contiguous CUDA float8_e4m3fn of shape {tuple(x.shape)} "
                f"on {dev}"
            )
        out_q_buf = out_q

    if out_scale is None:
        out_scale_buf = torch.empty(scale_shape, dtype=torch.float32, device=dev)
    else:
        if (
            not isinstance(out_scale, torch.Tensor)
            or not out_scale.is_cuda
            or out_scale.device != dev
            or out_scale.dtype != torch.float32
            or out_scale.shape != scale_shape
            or not out_scale.is_contiguous()
        ):
            raise ValueError(
                f"fp8_quant: out_scale must be contiguous CUDA float32 of shape {scale_shape} on {dev}"
            )
        out_scale_buf = out_scale

    if _buffers_overlap(out_q_buf, x) or _buffers_overlap(out_scale_buf, x) or _buffers_overlap(out_q_buf, out_scale_buf):
        raise ValueError("fp8_quant: out_q, out_scale, and x must not alias or overlap")

    if m > 0:
        if (out_q_buf.data_ptr() & 15) != 0:
            raise ValueError("fp8_quant requires 16-byte aligned out_q")
        if (out_scale_buf.data_ptr() & 3) != 0:
            raise ValueError("fp8_quant requires 4-byte aligned out_scale")

    aot_fn = require_aot_kernel("fp8_quant", _FP8_KEYS[(x.dtype, mode)], device_index=dev.index)
    if m == 0:
        return out_q_buf, out_scale_buf

    out_q_u8 = out_q_buf.view(torch.uint8).view(m, k)
    out_scale_2d = out_scale_buf.view(m, num_groups)
    ue8m0_flag = 1 if scale_ue8m0 else 0
    if mode == "group":
        aot_fn(x_2d, out_q_u8, out_scale_2d, int(group_size), ue8m0_flag)  # type: ignore[arg-type]
    else:
        aot_fn(x_2d, out_q_u8, out_scale_2d, ue8m0_flag)
    return out_q_buf, out_scale_buf
