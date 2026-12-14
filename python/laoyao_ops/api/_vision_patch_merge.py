"""Public API wrapper for `vision_patch_merge` (Blackwell SM100/SM103 CUDA AOT).

Fuses MoonViT3d `sd2_tpool` spatial gather-concat and temporal mean-pooling
(`[N_patches, D] -> [N_merged, S * D]`) into a single CUDA-Graph-safe AOT TVM-FFI
kernel launch with strict fail-fast validation and zero silent fallback.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.norm import _buffers_overlap

__all__ = ["vision_patch_merge"]

_INT32_MAX = (1 << 31) - 1
_VISION_PATCH_MERGE_KEY: StaticKey = canonicalize_key(dtype="bf16")


def vision_patch_merge(
    x: torch.Tensor,
    merge_idx: torch.Tensor,
    counts: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused spatial gather-concat and temporal mean-pooling (`sd2_tpool`).

    Args:
        x: Contiguous 2D CUDA ``bfloat16`` tensor of shape ``[N_patches, D]``
            with ``D > 0``, ``D % 8 == 0``, and 16-byte alignment when ``N_patches > 0``.
        merge_idx: Contiguous CUDA ``int32`` or ``int64`` gather indices:
            - 2D ``[N_merged, S]`` (``counts`` must be ``None``): bit-exact spatial
              gather-concat ``out[m, s*D:(s+1)*D] = x[merge_idx[m, s], :]``.
            - 3D ``[N_merged, S, max_t]``: fused temporal mean-pool + spatial concat.
              When ``counts`` is ``None``, every slot averages all ``max_t`` frames.
        counts: Optional contiguous CUDA ``int32`` tensor of shape ``[N_merged]``
            (shared across ``S`` slots) or ``[N_merged, S]`` (per-slot frame count
            ``c``). ``c == 0`` writes ``0.0``; ``c == 1`` does a bit-exact BF16 copy;
            ``c > 1`` accumulates in FP32 and rounds RN to BF16. Only valid with 3D
            ``merge_idx``.
        out: Optional pre-allocated contiguous 2D CUDA ``bfloat16`` output tensor of
            shape ``[N_merged, S * D]`` (16-byte aligned, must not overlap inputs).

    Returns:
        Contiguous 2D CUDA ``bfloat16`` tensor of shape ``[N_merged, S * D]``.
    """
    op_name = "vision_patch_merge"

    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError(f"{op_name}: x must be a CUDA tensor")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"{op_name}: x must be torch.bfloat16, got {x.dtype}")
    if x.ndim != 2 or not x.is_contiguous():
        raise ValueError(
            f"{op_name}: x must be a contiguous 2D tensor [N_patches, D], "
            f"got shape={tuple(x.shape)}, contiguous={x.is_contiguous()}"
        )

    dev = x.device
    n_patches, d = x.shape
    if d <= 0 or (d % 8) != 0 or d > _INT32_MAX:
        raise ValueError(
            f"{op_name}: requires 0 < D <= {_INT32_MAX} and D divisible by 8, got D={d}"
        )
    if n_patches > 0 and (x.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: x must be 16-byte aligned")

    if (
        not isinstance(merge_idx, torch.Tensor)
        or not merge_idx.is_cuda
        or merge_idx.device != dev
    ):
        raise ValueError(f"{op_name}: merge_idx must be a CUDA tensor on {dev}")
    if merge_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"{op_name}: merge_idx must be torch.int32 or torch.int64, got {merge_idx.dtype}"
        )
    if merge_idx.ndim not in (2, 3) or not merge_idx.is_contiguous():
        raise ValueError(
            f"{op_name}: merge_idx must be a contiguous 2D [N_merged, S] or 3D "
            f"[N_merged, S, max_t] tensor, got shape={tuple(merge_idx.shape)}, "
            f"contiguous={merge_idx.is_contiguous()}"
        )

    if merge_idx.ndim == 2:
        if counts is not None:
            raise ValueError(f"{op_name}: counts must be None when merge_idx is 2D")
        n_merged, s = merge_idx.shape
        max_t = 1
    else:
        n_merged, s, max_t = merge_idx.shape
        if max_t <= 0 or max_t > _INT32_MAX:
            raise ValueError(
                f"{op_name}: requires 0 < max_t <= {_INT32_MAX}, got max_t={max_t}"
            )

    if s <= 0 or s > _INT32_MAX:
        raise ValueError(f"{op_name}: requires 0 < S <= {_INT32_MAX}, got S={s}")
    if n_merged > _INT32_MAX or (n_merged * s) > _INT32_MAX:
        raise ValueError(
            f"{op_name}: requires N_merged * S <= {_INT32_MAX}, got N_merged={n_merged}, S={s}"
        )
    out_cols = s * d
    if out_cols > _INT32_MAX:
        raise ValueError(
            f"{op_name}: requires S * D <= {_INT32_MAX}, got S={s}, D={d}"
        )
    if merge_idx.numel() > 0 and (merge_idx.data_ptr() & (merge_idx.element_size() - 1)) != 0:
        raise ValueError(
            f"{op_name}: merge_idx must be {merge_idx.element_size()}-byte aligned"
        )
    if n_merged > 0 and n_patches == 0 and counts is None:
        raise ValueError(
            f"{op_name}: x has 0 patches but merge_idx requires reading patches (counts is None)"
        )

    if counts is None:
        counts_mode = 0
        counts_arg = merge_idx
    else:
        if (
            not isinstance(counts, torch.Tensor)
            or not counts.is_cuda
            or counts.device != dev
        ):
            raise ValueError(f"{op_name}: counts must be a CUDA tensor on {dev}")
        if counts.dtype != torch.int32:
            raise ValueError(f"{op_name}: counts must be torch.int32, got {counts.dtype}")
        if not counts.is_contiguous():
            raise ValueError(f"{op_name}: counts must be contiguous")
        if counts.shape == (n_merged,):
            counts_mode = 1
        elif counts.shape == (n_merged, s):
            counts_mode = 2
        else:
            raise ValueError(
                f"{op_name}: counts must have shape ({n_merged},) or ({n_merged}, {s}), "
                f"got {tuple(counts.shape)}"
            )
        if counts.numel() > 0 and (counts.data_ptr() & 3) != 0:
            raise ValueError(f"{op_name}: counts must be 4-byte aligned")
        counts_arg = counts

    out_shape = (n_merged, out_cols)
    if out is None:
        out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or out.shape != out_shape
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"{op_name}: out must be contiguous CUDA bfloat16 of shape {out_shape} on {dev}"
            )
        if n_merged > 0 and (out.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name}: out must be 16-byte aligned")
        if (
            _buffers_overlap(out, x)
            or _buffers_overlap(out, merge_idx)
            or (counts is not None and _buffers_overlap(out, counts))
        ):
            raise ValueError(f"{op_name}: out must not overlap x, merge_idx, or counts")
        out_buf = out

    aot_fn = require_aot_kernel(op_name, _VISION_PATCH_MERGE_KEY, device_index=dev.index)
    if n_merged == 0:
        return out_buf

    aot_fn(x, merge_idx, counts_arg, out_buf, counts_mode)
    return out_buf
