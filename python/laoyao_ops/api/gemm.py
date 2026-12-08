"""Public low-latency dense BF16 GEMM operator API (`skinny_bf16_gemm`).

Dispatches deterministically via pure geometric rules (zero shape whitelists) with strict
Fail-Fast contract checks, zero `cutlass` runtime import, and CUDA Graph compatibility:
  - M <= 64 (and broadcast stride-0 layouts): precompiled Blackwell SM100/SM103 standalone
    CUDA AOT TVM-FFI symbol (`skinny_bf16_gemm[dtype=bf16]`)
  - M > 64 with BLAS-compatible row strides: cuBLASLt (`torch.mm` / `torch.addmm`),
    after unconditionally verifying the AOT bundle is present.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace
from laoyao_ops.kernels.sm100.basic.skinny_bf16_gemm import skinny_bf16_gemm_workspace_elems

__all__ = ["skinny_bf16_gemm"]

_INT32_MAX = (1 << 31) - 1
_SKINNY_GEMM_KEY: StaticKey = canonicalize_key(dtype="bf16")
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _buffers_overlap_2d(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.numel() == 0 or y.numel() == 0:
        return False
    x_start, x_end = _tensor_byte_span(x)
    y_start, y_end = _tensor_byte_span(y)
    if not (x_start < y_end and y_start < x_end):
        return False
    # Disjoint column slices of the same 2D row-strided buffer do not overlap.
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


def _as_2d_bf16(
    name: str,
    t: torch.Tensor,
    *,
    expected_shape: Optional[tuple[int, ...]] = None,
    device: Optional[torch.device] = None,
    row_stride_div: int = 1,
    min_row_stride: Optional[int] = None,
    align16: bool = False,
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
        raise ValueError(f"skinny_bf16_gemm: {name} must be a CUDA bfloat16 tensor")
    if device is not None and t.device != device:
        raise ValueError(f"skinny_bf16_gemm: {name} must be on {device}, got {t.device}")
    if expected_shape is not None and tuple(t.shape) != expected_shape:
        raise ValueError(
            f"skinny_bf16_gemm: {name} must have shape {expected_shape}, got {tuple(t.shape)}"
        )
    if t.ndim < 1:
        raise ValueError(f"skinny_bf16_gemm: {name} must have ndim >= 1, got {t.ndim}")

    if t.ndim == 2:
        if t.stride(1) != 1 or t.stride(0) < 0:
            raise ValueError(
                f"skinny_bf16_gemm: 2D {name} must have stride(1)==1 and stride(0)>=0, "
                f"got shape={tuple(t.shape)}, stride={t.stride()}"
            )
        t2d = t
    elif t.ndim == 1:
        if not t.is_contiguous():
            raise ValueError(f"skinny_bf16_gemm: 1D {name} must be contiguous")
        t2d = t.unsqueeze(0)
    else:
        if not t.is_contiguous():
            raise ValueError(f"skinny_bf16_gemm: {t.ndim}D {name} must be contiguous")
        t2d = t.view(-1, t.shape[-1])

    rows, cols = t2d.shape
    if rows > 1:
        if min_row_stride is not None and t2d.stride(0) < min_row_stride:
            raise ValueError(
                f"skinny_bf16_gemm: {name} has overlapping rows "
                f"(stride(0)={t2d.stride(0)} < {min_row_stride})"
            )
        if row_stride_div > 1 and (t2d.stride(0) % row_stride_div) != 0:
            raise ValueError(
                f"skinny_bf16_gemm: multi-row {name}.stride(0)={t2d.stride(0)} "
                f"must be divisible by {row_stride_div}"
            )
    if align16 and t2d.numel() > 0 and (t2d.data_ptr() & 15) != 0:
        raise ValueError(f"skinny_bf16_gemm: {name} must be 16-byte aligned")
    return t2d


def skinny_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Low-latency dense BF16 skinny GEMM with optional fused residual add.

    Computes in FP32 accumulation with single round-to-nearest-even to BF16:
        `out = bf16(a.float() @ b.float().T + residual.float())`  (when `residual is not None`)
        `out = bf16(a.float() @ b.float().T)`                     (when `residual is None`)

    Args:
        a: CUDA BF16 input `[..., K]` (`K > 0, K % 8 == 0`, 16-byte aligned; supports 2D
            row-strided `stride(1) == 1, stride(0) % 8 == 0` and contiguous N-D).
        b: Contiguous CUDA BF16 weight `[N, K]` (`N > 0`, 16-byte aligned, `F.linear` layout).
        residual: Optional CUDA BF16 residual matching `(*a.shape[:-1], N)` (2D row-strided or
            contiguous N-D). May exactly alias `out` for in-place `out += a @ b.T`.
        out: Optional CUDA BF16 output buffer matching `(*a.shape[:-1], N)`.

    Returns:
        Output BF16 tensor of shape `(*a.shape[:-1], N)`.
    """
    a_2d = _as_2d_bf16("a", a, row_stride_div=8, align16=True)
    dev = a.device
    m, k = a_2d.shape
    if k <= 0 or (k % 8) != 0 or k > _INT32_MAX:
        raise ValueError(f"skinny_bf16_gemm: K must be a positive multiple of 8, got K={k}")
    if m > _INT32_MAX:
        raise ValueError(f"skinny_bf16_gemm: M={m} exceeds supported limit {_INT32_MAX}")

    if not isinstance(b, torch.Tensor) or not b.is_cuda or b.dtype != torch.bfloat16:
        raise ValueError("skinny_bf16_gemm: b must be a CUDA bfloat16 tensor")
    if b.device != dev:
        raise ValueError(f"skinny_bf16_gemm: b must be on {dev}, got {b.device}")
    if b.ndim != 2 or not b.is_contiguous():
        raise ValueError(
            f"skinny_bf16_gemm: b must be contiguous 2D [N, K], "
            f"got shape={tuple(b.shape)}, contiguous={b.is_contiguous()}"
        )
    n, kb = b.shape
    if n <= 0 or n > _INT32_MAX:
        raise ValueError(f"skinny_bf16_gemm: N must be in [1, {_INT32_MAX}], got N={n}")
    if kb != k:
        raise ValueError(
            f"skinny_bf16_gemm: K mismatch between a={tuple(a.shape)} and b={tuple(b.shape)}"
        )
    if (b.data_ptr() & 15) != 0:
        raise ValueError("skinny_bf16_gemm: b must be 16-byte aligned")

    out_shape = (*a.shape[:-1], n)
    res_2d: Optional[torch.Tensor] = None
    if residual is not None:
        res_2d = _as_2d_bf16("residual", residual, expected_shape=out_shape, device=dev)

    if out is None:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
        out_2d = out.unsqueeze(0) if out.ndim == 1 else out.view(m, n)
    else:
        out_2d = _as_2d_bf16(
            "out", out, expected_shape=out_shape, device=dev, min_row_stride=n
        )
        if m > 0:
            if _buffers_overlap_2d(out_2d, a_2d) or _buffers_overlap_2d(out_2d, b):
                raise ValueError("skinny_bf16_gemm: out must not overlap a or b")
            if res_2d is not None and _buffers_overlap_2d(out_2d, res_2d):
                exact_alias = (
                    out_2d.data_ptr() == res_2d.data_ptr()
                    and out_2d.stride(1) == res_2d.stride(1)
                    and (m <= 1 or out_2d.stride(0) == res_2d.stride(0))
                )
                if not exact_alias:
                    raise ValueError(
                        "skinny_bf16_gemm: out may alias residual only with identical layout"
                    )

    if m == 0:
        return out

    fn = require_aot_kernel("skinny_bf16_gemm", _SKINNY_GEMM_KEY, device_index=dev.index)

    # Pure geometric dispatch: for compute-bound dense M > 64 with BLAS-compatible row strides,
    # route to cuBLASLt (torch.mm / torch.addmm) which selects exact multi-CTA cluster multicast
    # SM103 SASS tiles; for skinny/low-latency M <= 64 (and broadcast stride-0 edge layouts),
    # invoke the precompiled AOT Blackwell kernel.
    if (
        m > 64
        and a_2d.stride(0) >= k
        and (res_2d is None or res_2d.stride(0) >= n)
    ):
        if res_2d is None:
            torch.mm(a_2d, b.t(), out=out_2d)
        else:
            torch.addmm(res_2d, a_2d, b.t(), out=out_2d)
        return out

    ws_elems = skinny_bf16_gemm_workspace_elems(m, n, k, _get_sm_count(dev))
    workspace = get_typed_workspace("skinny_bf16_gemm_splitk", max(1, ws_elems), torch.float32, dev)
    res_arg = out_2d if res_2d is None else res_2d
    fn(a_2d, b, res_arg, out_2d, workspace, 0 if res_2d is None else 1)
    return out
