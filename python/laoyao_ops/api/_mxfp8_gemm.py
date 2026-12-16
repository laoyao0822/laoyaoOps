"""Public low-latency Blackwell SM100/SM103 OCP MXFP8 GEMM operator API (`mxfp8_gemm`).

Dispatches deterministically via pure geometric rules (zero shape whitelists, zero `cutlass`
runtime import, zero silent fallback) to the precompiled standalone CUDA AOT TVM-FFI symbol
`mxfp8_gemm[dtype=mxfp8]` with optional fused `beta=1` BF16 residual epilogue add.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.basic.mxfp8_gemm import mxfp8_gemm_workspace_bytes

__all__ = ["mxfp8_gemm"]

_INT32_MAX = (1 << 31) - 1
_MXFP8_GEMM_KEY: StaticKey = canonicalize_key(dtype="mxfp8")
_SM_COUNT_CACHE: dict[int, int] = {}
_FN_CACHE: dict[Optional[int], Any] = register_kernel_cache({})
_VALID_SF_DTYPES = (
    (torch.uint8, torch.float8_e8m0fnu)
    if hasattr(torch, "float8_e8m0fnu")
    else (torch.uint8,)
)


def _get_fn(dev_idx: Optional[int]) -> Any:
    fn = _FN_CACHE.get(dev_idx)
    if fn is None:
        fn = require_aot_kernel("mxfp8_gemm", _MXFP8_GEMM_KEY, device_index=dev_idx)
        _FN_CACHE[dev_idx] = fn
    return fn


def _get_sm_count(dev_idx: Optional[int]) -> int:
    idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _check_sf(name: str, t: torch.Tensor, rows: int, padded_g: int, dev: torch.device) -> torch.Tensor:
    dt = t.dtype
    if (dt is not torch.uint8 and dt not in _VALID_SF_DTYPES) or t.device != dev:
        raise ValueError(f"mxfp8_gemm: {name} must be a CUDA uint8 or float8_e8m0fnu tensor on {dev}")
    if not t.is_contiguous():
        raise ValueError(f"mxfp8_gemm: {name} must be contiguous")
    padded_r = (rows + 127) & ~127
    expected_numel = padded_r * padded_g
    nd = t.ndim
    if not (
        (nd == 2 and t.shape[0] == padded_r and t.shape[1] == padded_g)
        or (nd == 1 and t.shape[0] == expected_numel)
    ):
        raise ValueError(
            f"mxfp8_gemm: {name} must have SWIZZLE_32_4_4 shape ({padded_r}, {padded_g}) "
            f"or ({expected_numel},), got {tuple(t.shape)}"
        )
    if dt is not torch.uint8:
        t = t.view(torch.uint8)
    return t if nd == 1 else t.view(-1)


def _check_bf16_2d(
    name: str,
    t: torch.Tensor,
    m: int,
    n: int,
    dev: torch.device,
    min_row_stride: int = 0,
) -> torch.Tensor:
    if t.dtype is not torch.bfloat16 or t.device != dev:
        raise ValueError(f"mxfp8_gemm: {name} must be a CUDA bfloat16 tensor on {dev}")
    if t.ndim != 2 or t.shape[0] != m or t.shape[1] != n:
        raise ValueError(f"mxfp8_gemm: {name} must be 2D of shape {(m, n)}, got {tuple(t.shape)}")
    s0, s1 = t.stride()
    if s1 != 1 or s0 < 0:
        raise ValueError(f"mxfp8_gemm: 2D {name} must have stride(1)==1 and stride(0)>=0, got {(s0, s1)}")
    if min_row_stride > 0 and m > 1 and s0 < min_row_stride:
        raise ValueError(
            f"mxfp8_gemm: {name} has overlapping rows (stride(0)={s0} < {min_row_stride})"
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
    if not a_q.is_cuda or a_q.dtype is not torch.float8_e4m3fn or a_q.ndim != 2 or not a_q.is_contiguous():
        raise ValueError("mxfp8_gemm: a_q must be contiguous 2D CUDA float8_e4m3fn")
    dev = a_q.device
    m, k = a_q.shape
    if m > _INT32_MAX or k < 32 or (k & 31) != 0 or k > _INT32_MAX:
        raise ValueError(
            f"mxfp8_gemm: invalid a_q shape {(m, k)} (K must be multiple of 32 in [32, {_INT32_MAX}])"
        )
    if (
        b_q.dtype is not torch.float8_e4m3fn
        or b_q.device != dev
        or b_q.ndim != 2
        or not b_q.is_contiguous()
    ):
        raise ValueError(f"mxfp8_gemm: b_q must be contiguous 2D CUDA float8_e4m3fn on {dev}")
    n, kb = b_q.shape
    if n < 16 or (n & 15) != 0 or n > _INT32_MAX or kb != k:
        raise ValueError(
            f"mxfp8_gemm: invalid b_q shape {(n, kb)} for K={k} (N must be multiple of 16)"
        )
    padded_g = ((k >> 5) + 3) & ~3
    a_sf_u8 = _check_sf("a_sf", a_sf, m, padded_g, dev)
    b_sf_u8 = _check_sf("b_sf", b_sf, n, padded_g, dev)
    if m > 0:
        if ((a_q.data_ptr() | b_q.data_ptr() | a_sf.data_ptr() | b_sf.data_ptr()) & 15) != 0:
            raise ValueError("mxfp8_gemm: a_q, b_q, a_sf, and b_sf must be 16-byte aligned")
    elif (b_sf.data_ptr() & 15) != 0:
        raise ValueError("mxfp8_gemm: b_sf must be 16-byte aligned")

    res_2d = _check_bf16_2d("residual", residual, m, n, dev) if residual is not None else None
    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    else:
        out_2d = _check_bf16_2d("out", out, m, n, dev, min_row_stride=n)

    fn = _get_fn(dev.index)
    if m == 0:
        return out_2d

    ws_bytes = mxfp8_gemm_workspace_bytes(m, n, k, _get_sm_count(dev.index))
    workspace = (
        get_dummy_tensor(dev, torch.uint8, (256,))
        if ws_bytes <= 256
        else get_workspace("mxfp8_gemm_sk_part", ws_bytes, dev, zero_init=False)
    )
    fn(
        a_q.view(torch.uint8),
        a_sf_u8,
        b_q.view(torch.uint8),
        b_sf_u8,
        out_2d if res_2d is None else res_2d,
        out_2d,
        workspace,
        0 if res_2d is None else 1,
    )
    return out_2d
