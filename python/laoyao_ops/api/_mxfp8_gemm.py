"""Public low-latency Blackwell SM100/SM103 OCP MXFP8 GEMM operator API (`mxfp8_gemm`).

Dispatches deterministically via pure geometric rules (zero shape whitelists, zero `cutlass`
runtime import, zero silent fallback) to the precompiled standalone CUDA AOT TVM-FFI symbol
`mxfp8_gemm[dtype=mxfp8]` with optional fused `beta=1` BF16 residual epilogue add.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_workspace
from laoyao_ops.api.norm import _tensor_byte_span
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.sm100.basic.mxfp8_gemm import mxfp8_gemm_workspace_bytes

__all__ = ["mxfp8_gemm"]

_INT32_MAX = (1 << 31) - 1
_MXFP8_GEMM_KEY: StaticKey = canonicalize_key(dtype="mxfp8")
_SM_COUNT_CACHE: dict[int, int] = {}
_VALID_SF_DTYPES = (
    (torch.uint8, torch.float8_e8m0fnu)
    if hasattr(torch, "float8_e8m0fnu")
    else (torch.uint8,)
)


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _buffers_overlap_2d(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.numel() == 0 or y.numel() == 0:
        return False
    x_start, x_end = _tensor_byte_span(x)
    y_start, y_end = _tensor_byte_span(y)
    if not (x_start < y_end and y_start < x_end):
        return False
    if (
        x.ndim == 2
        and y.ndim == 2
        and x.size(0) == y.size(0)
        and x.stride(1) == 1
        and y.stride(1) == 1
        and x.element_size() == y.element_size()
        and (x.size(0) <= 1 or x.stride(0) == y.stride(0))
    ):
        elem = x.element_size()
        row_bytes = x.stride(0) * elem
        diff = y_start - x_start
        if x.size(0) <= 1 or abs(diff) < row_bytes:
            return diff < x.size(1) * elem if diff >= 0 else (-diff) < y.size(1) * elem
    return True


def _check_fp8_2d(name: str, t: object, dev: Optional[torch.device]) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.float8_e4m3fn:
        raise ValueError(f"mxfp8_gemm: {name} must be a CUDA float8_e4m3fn tensor")
    if dev is not None and t.device != dev:
        raise ValueError(f"mxfp8_gemm: {name} must be on {dev}, got {t.device}")
    if t.ndim != 2 or not t.is_contiguous():
        raise ValueError(
            f"mxfp8_gemm: {name} must be contiguous 2D, "
            f"got shape={tuple(t.shape)}, contiguous={t.is_contiguous()}"
        )
    if t.numel() > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"mxfp8_gemm: {name} must be 16-byte aligned")
    return t


def _check_sf(name: str, t: object, rows: int, k: int, dev: torch.device) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype not in _VALID_SF_DTYPES:
        raise ValueError(
            f"mxfp8_gemm: {name} must be a CUDA uint8 or float8_e8m0fnu tensor"
        )
    if t.device != dev:
        raise ValueError(f"mxfp8_gemm: {name} must be on {dev}, got {t.device}")
    if not t.is_contiguous():
        raise ValueError(f"mxfp8_gemm: {name} must be contiguous")
    padded_r, padded_g = mxfp8_swizzled_scale_shape(rows, k)
    expected_numel = padded_r * padded_g
    if tuple(t.shape) not in ((padded_r, padded_g), (expected_numel,)):
        raise ValueError(
            f"mxfp8_gemm: {name} must have SWIZZLE_32_4_4 shape ({padded_r}, {padded_g}) "
            f"or ({expected_numel},), got {tuple(t.shape)}"
        )
    if expected_numel > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"mxfp8_gemm: {name} must be 16-byte aligned")
    return t.view(torch.uint8).view(-1)


def _check_bf16_2d(
    name: str,
    t: object,
    expected_shape: tuple[int, int],
    dev: torch.device,
    *,
    min_row_stride: Optional[int] = None,
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
        raise ValueError(f"mxfp8_gemm: {name} must be a CUDA bfloat16 tensor")
    if t.device != dev:
        raise ValueError(f"mxfp8_gemm: {name} must be on {dev}, got {t.device}")
    if t.ndim != 2 or tuple(t.shape) != expected_shape:
        raise ValueError(
            f"mxfp8_gemm: {name} must be 2D of shape {expected_shape}, got {tuple(t.shape)}"
        )
    if t.stride(1) != 1 or t.stride(0) < 0:
        raise ValueError(
            f"mxfp8_gemm: 2D {name} must have stride(1)==1 and stride(0)>=0, "
            f"got stride={t.stride()}"
        )
    if min_row_stride is not None and t.size(0) > 1 and t.stride(0) < min_row_stride:
        raise ValueError(
            f"mxfp8_gemm: {name} has overlapping rows (stride(0)={t.stride(0)} < {min_row_stride})"
        )
    return t


def mxfp8_gemm(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Low-latency SM100/SM103 OCP MXFP8 GEMM with optional fused BF16 residual add.

    Computes in FP32 accumulation with single round-to-nearest-even to BF16:
        `out = bf16(dequant(a_q, a_sf) @ dequant(b_q, b_sf).T + residual.float())`
    (or without `+ residual.float()` when `residual is None`).

    Args:
        a_q: Contiguous 2D CUDA `float8_e4m3fn` `[M, K]` (`K >= 32, K % 32 == 0`, 16B aligned).
        a_sf: Contiguous CUDA `uint8` or `float8_e8m0fnu` in Blackwell `SWIZZLE_32_4_4` shape
            `(ceil(M/128)*128, ceil((K//32)/4)*4)` or 1D flat, 16B aligned.
        b_q: Contiguous 2D CUDA `float8_e4m3fn` `[N, K]` (`N >= 16, N % 16 == 0`, 16B aligned,
            `F.linear` layout).
        b_sf: Contiguous CUDA `uint8` or `float8_e8m0fnu` in Blackwell `SWIZZLE_32_4_4` shape
            `(ceil(N/128)*128, ceil((K//32)/4)*4)` or 1D flat, 16B aligned.
        residual: Optional CUDA BF16 `[M, N]` (2D row-strided or contiguous; may exactly alias
            `out` for in-place `out += a @ b.T`).
        out: Optional CUDA BF16 `[M, N]` (2D row-strided or contiguous).

    Returns:
        Output BF16 tensor of shape `[M, N]`.
    """
    a_q = _check_fp8_2d("a_q", a_q, None)
    dev = a_q.device
    m, k = a_q.shape
    if m > _INT32_MAX:
        raise ValueError(f"mxfp8_gemm: M={m} exceeds supported limit {_INT32_MAX}")
    if k < 32 or (k % 32) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"mxfp8_gemm: K must be a multiple of 32 in [32, {_INT32_MAX}], got K={k}"
        )

    b_q = _check_fp8_2d("b_q", b_q, dev)
    n, kb = b_q.shape
    if n < 16 or (n % 16) != 0 or n > _INT32_MAX:
        raise ValueError(
            f"mxfp8_gemm: N must be a multiple of 16 in [16, {_INT32_MAX}], got N={n}"
        )
    if kb != k:
        raise ValueError(
            f"mxfp8_gemm: K mismatch between a_q={tuple(a_q.shape)} and b_q={tuple(b_q.shape)}"
        )

    a_sf_u8 = _check_sf("a_sf", a_sf, m, k, dev)
    b_sf_u8 = _check_sf("b_sf", b_sf, n, k, dev)

    out_shape = (m, n)
    res_2d: Optional[torch.Tensor] = None
    if residual is not None:
        res_2d = _check_bf16_2d("residual", residual, out_shape, dev)

    if out is None:
        out_2d = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    else:
        out_2d = _check_bf16_2d("out", out, out_shape, dev, min_row_stride=n)
        if m > 0:
            if (
                _buffers_overlap_2d(out_2d, a_q)
                or _buffers_overlap_2d(out_2d, b_q)
                or _buffers_overlap_2d(out_2d, a_sf_u8)
                or _buffers_overlap_2d(out_2d, b_sf_u8)
            ):
                raise ValueError("mxfp8_gemm: out must not overlap a_q, a_sf, b_q, or b_sf")
            if res_2d is not None and _buffers_overlap_2d(out_2d, res_2d):
                exact_alias = (
                    out_2d.data_ptr() == res_2d.data_ptr()
                    and out_2d.stride(1) == res_2d.stride(1)
                    and (m <= 1 or out_2d.stride(0) == res_2d.stride(0))
                )
                if not exact_alias:
                    raise ValueError(
                        "mxfp8_gemm: out may alias residual only with identical layout"
                    )

    fn = require_aot_kernel("mxfp8_gemm", _MXFP8_GEMM_KEY, device_index=dev.index)
    if m == 0:
        return out_2d

    ws_bytes = mxfp8_gemm_workspace_bytes(m, n, k, _get_sm_count(dev))
    workspace = get_workspace("mxfp8_gemm_sk_part", ws_bytes, dev, zero_init=False)
    res_arg = out_2d if res_2d is None else res_2d
    fn(
        a_q.view(torch.uint8),
        a_sf_u8,
        b_q.view(torch.uint8),
        b_sf_u8,
        res_arg,
        out_2d,
        workspace,
        0 if res_2d is None else 1,
    )
    return out_2d
