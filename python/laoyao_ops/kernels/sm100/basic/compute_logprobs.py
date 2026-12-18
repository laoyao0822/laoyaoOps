"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `compute_logprobs`.

Provides:
- `get_compute_logprobs_aot_specs()`: returns 2 `CudaAotSpec` build units compiled via
  `nvcc` into `liblaoyao_ops.so` with TVM-FFI exports:
  1. `compute_logprobs[dtype=bf16]`
  2. `compute_logprobs[dtype=fp32]`
- Pure-Python workspace sizing helper `compute_logprobs_workspace_bytes` (zero `cutlass` / `torch` imports).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("compute_logprobs.cu")

_SM_COUNT = 148
_SPLIT_ROW_THRESHOLD = 112
_SPLIT_MIN_V = 8192
_SPLIT_WAVE_MIN_V = 16384
_MAX_SPLITS = 40
_SPLIT_LSE_BYTES = 16


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _wave_eff_bps(ctas: int) -> int:
    waves = (ctas + _SM_COUNT - 1) // _SM_COUNT
    return (ctas * 10000) // (waves * _SM_COUNT)


def _choose_splits(num_rows: int, vocab_size: int) -> int:
    """Exact Split-V split count matching `choose_splits` in `compute_logprobs.cu`."""
    if num_rows <= 0 or vocab_size < _SPLIT_MIN_V:
        return 1
    if num_rows < _SPLIT_ROW_THRESHOLD:
        return max(1, min(_MAX_SPLITS, (2 * _SM_COUNT) // num_rows, vocab_size // 4096))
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


def compute_logprobs_workspace_bytes(
    num_rows: int,
    vocab_size: int,
    top_k: int = 0,
) -> int:
    """Exact workspace byte requirement matching `compute_logprobs.cu` `RunComputeLogprobs`."""
    splits = _choose_splits(num_rows, vocab_size)
    if splits <= 1:
        return 0
    ns = num_rows * splits
    off = _align256(ns * _SPLIT_LSE_BYTES)  # SplitLse: {m, d_hi, d_lo, inf_cnt}
    if top_k > 0:
        off += _align256(ns * top_k * 4)  # ws_top_v (float32)
        off += _align256(ns * top_k * 4)  # ws_top_i (uint32)
    return off


def get_compute_logprobs_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `compute_logprobs` (BF16 and FP32)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="compute_logprobs",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_COMPUTE_LOGPROBS_BF16=1",),
            description=(
                "Blackwell SM100/SM103 zero-materialization single-pass online log_softmax + "
                "optional exact warp-register Top-K (BF16, 2D/3D, adaptive PDL Split-V + Single-CTA)"
            ),
        ),
        CudaAotSpec(
            op_name="compute_logprobs",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_COMPUTE_LOGPROBS_BF16=0",),
            description=(
                "Blackwell SM100/SM103 zero-materialization single-pass online log_softmax + "
                "optional exact warp-register Top-K (FP32, 2D/3D, adaptive PDL Split-V + Single-CTA)"
            ),
        ),
    ]


get_aot_specs = get_compute_logprobs_aot_specs

__all__ = [
    "compute_logprobs_workspace_bytes",
    "get_compute_logprobs_aot_specs",
    "get_aot_specs",
]
