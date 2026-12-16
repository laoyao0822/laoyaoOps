"""Public BF16 GELU activation API (`gelu`, Blackwell SM100/SM103 CUDA AOT).

Dispatches deterministically to the precompiled CUDA AOT TVM-FFI kernel with strict
fail-fast validation, zero silent fallback, and 100% CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

__all__ = ["gelu"]

_GELU_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16")
_FN_CACHE: dict[int, Any] = register_kernel_cache({})


def gelu(
    x: torch.Tensor,
    approximate: str = "none",
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Blackwell SM100/SM103 BF16 GELU activation (`approximate` in `{"none", "tanh"}`).

    Supports:
      - Contiguous N-D CUDA `torch.bfloat16` tensors of any shape (`ndim >= 1`, including odd `numel`).
      - Row-major strided 2D `[M, N]` tensors (`stride(1) == 1, stride(0) >= 0`).
      - Optional `out=` (matching shape/dtype/device; exact in-place `out is x` or identical layout
        supported; partial overlap rejected fail-fast).
      - Empty tensors (`x.numel() == 0`, no kernel launch) and CUDA Graph capture/replay.
    """
    if not isinstance(approximate, str) or approximate not in ("none", "tanh"):
        raise ValueError(f"gelu: approximate must be 'none' or 'tanh', got {approximate!r}")
    approx_tanh = 1 if approximate == "tanh" else 0

    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("gelu: x must be a CUDA tensor")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"gelu: only supports torch.bfloat16, got {x.dtype}")
    if x.ndim < 1:
        raise ValueError(f"gelu: requires at least 1D input, got shape {tuple(x.shape)}")

    dev = x.device
    if out is None:
        out_buf = torch.empty(x.shape, dtype=x.dtype, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != x.dtype
            or out.shape != x.shape
        ):
            raise ValueError(
                f"gelu: out must be a CUDA {x.dtype} tensor of shape {tuple(x.shape)} on {dev}"
            )
        out_buf = out

    if x.is_contiguous() and out_buf.is_contiguous():
        x_arg = x if x.ndim == 1 else x.view(-1)
        out_arg = out_buf if out_buf.ndim == 1 else out_buf.view(-1)
    elif x.ndim == 2:
        if x.stride(1) != 1 or x.stride(0) < 0:
            raise ValueError(
                f"gelu: row-major 2D x requires stride(1)==1 and stride(0)>=0, got stride={x.stride()}"
            )
        if out_buf.stride(1) != 1 or out_buf.stride(0) < 0:
            raise ValueError(
                f"gelu: row-major 2D out requires stride(1)==1 and stride(0)>=0, got stride={out_buf.stride()}"
            )
        if x.shape[0] > 1 and out_buf.stride(0) < x.shape[1]:
            raise ValueError(
                f"gelu: out rows must not overlap (out.stride(0)={out_buf.stride(0)} < N={x.shape[1]})"
            )
        x_arg = x
        out_arg = out_buf
    else:
        raise ValueError(
            f"gelu: requires contiguous N-D tensors or row-major strided 2D tensors "
            f"(got x.ndim={x.ndim}, x.stride={x.stride()}, out.stride={out_buf.stride()})"
        )

    dev_idx = dev.index
    aot_fn = _FN_CACHE.get(dev_idx)
    if aot_fn is None:
        aot_fn = require_aot_kernel("gelu", _GELU_BF16_KEY, device_index=dev_idx)
        _FN_CACHE[dev_idx] = aot_fn
    if x.numel() == 0:
        return out_buf

    aot_fn(x_arg, out_arg, approx_tanh)
    return out_buf
