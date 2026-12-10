"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `top_k_top_p_mask_logits`.

Provides:
- `get_topk_topp_mask_aot_specs()`: returns 2 `CudaAotSpec` build units compiled via
  `nvcc` into `liblaoyao_ops.so` with TVM-FFI exports:
  1. `top_k_top_p_mask_logits[dtype=bf16]`
  2. `top_k_top_p_mask_logits[dtype=fp32]`
- Pure-Python workspace sizing helper `topk_topp_mask_workspace_bytes` (zero `cutlass` / `torch` imports).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("topk_topp_mask.cu")

_SM_COUNT = 148
_SPLIT_ROW_THRESHOLD = 128
_SPLIT_MIN_V = 8192
_SPLIT_WAVE_MIN_V = 32768
_ROW_STATE_BYTES = 512


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _wave_eff_bps(ctas: int) -> int:
    waves = (ctas + _SM_COUNT - 1) // _SM_COUNT
    return (ctas * 10000) // (waves * _SM_COUNT)


def _choose_splits(num_rows: int, vocab_size: int) -> int:
    """Exact Split-V split count matching `choose_splits` in `topk_topp_mask.cu`."""
    if num_rows <= 0 or vocab_size < _SPLIT_MIN_V:
        return 1
    if num_rows < _SPLIT_ROW_THRESHOLD:
        return min(40, max(1, (2 * _SM_COUNT) // num_rows), vocab_size // 4096)
    if num_rows < 2 * _SM_COUNT and vocab_size >= _SPLIT_WAVE_MIN_V:
        eff1 = _wave_eff_bps(num_rows)
        if eff1 < 8000:
            best_s = 1
            best_eff = eff1
            max_s = min(4, vocab_size // 8192)
            for s in range(2, max_s + 1):
                eff_s = _wave_eff_bps(num_rows * s)
                if eff_s > best_eff + 100:
                    best_eff = eff_s
                    best_s = s
            if best_eff >= eff1 + 1200:
                return best_s
    return 1


def topk_topp_mask_workspace_bytes(
    num_rows: int,
    vocab_size: int,
    is_bf16: bool,
) -> int:
    """Exact workspace byte requirement matching `topk_topp_mask.cu` `RunTopKTopPMaskLogits`."""
    splits = _choose_splits(num_rows, vocab_size)
    if splits <= 1:
        return 0

    fine_elems = num_rows * (16 * 256 if is_bf16 else 257)

    off = 0
    off += _align256(num_rows * splits * 256 * 4)  # ws_coarse (uint32)
    off += _align256(num_rows * splits * 4)        # ws_max_key (uint32)
    off += _align256(num_rows * splits * 4)        # ws_min_key (uint32)
    off += _align256(num_rows * splits * 4)        # ws_finite_cnt (uint32)
    off += _align256(num_rows * _ROW_STATE_BYTES)  # ws_row_state (RowState)
    off += _align256(fine_elems * 4)               # ws_fine_cnt (uint32)
    if is_bf16:
        off += _align256(num_rows * 8)             # ws_tail_exp (double)
    else:
        off += _align256(fine_elems * 8)           # ws_fine_q (uint64 bins 0..255 + f32 tail)
        off += _align256(fine_elems * 4)           # ws_fine_min (uint32)
        off += _align256(fine_elems * 4)           # ws_fine_max (uint32)
    return off


def get_topk_topp_mask_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `top_k_top_p_mask_logits` (BF16 and FP32)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="top_k_top_p_mask_logits",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOPK_TOPP_BF16=1",),
            description=(
                "Blackwell SM100/SM103 2-level radix-histogram exact Top-K + Top-P logit masking "
                "(BF16, 2D/3D, in-place/out-of-place, PDL Split-V + Single-CTA)"
            ),
        ),
        CudaAotSpec(
            op_name="top_k_top_p_mask_logits",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOPK_TOPP_BF16=0",),
            description=(
                "Blackwell SM100/SM103 linear-bin + warp-private + SMEM-gather exact Top-K + Top-P "
                "logit masking (FP32, 2D/3D, in-place/out-of-place, adaptive PDL Split-V + Single-CTA)"
            ),
        ),
    ]


get_aot_specs = get_topk_topp_mask_aot_specs

__all__ = [
    "topk_topp_mask_workspace_bytes",
    "get_topk_topp_mask_aot_specs",
    "get_aot_specs",
]
