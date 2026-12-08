"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `sparse_mla_fwd_fp8_ds`.

Provides:
- `sparse_mla_fp8_ds_split_config(num_tokens, num_heads, k_topk, sm_count)`:
  deterministic CUDA-Graph-safe `(num_splits, workspace_bytes)` planner matching
  `sparse_mla_fp8_ds.cu`.
- `get_sparse_mla_fp8_ds_aot_specs()`: returns the `CudaAotSpec` build unit
  compiled via `nvcc -arch=sm_103a` into `liblaoyao_ops.so` with TVM-FFI export.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_sparse_mla_fp8_ds_aot_specs", "sparse_mla_fp8_ds_split_config"]

_CU_PATH = Path(__file__).resolve().with_name("sparse_mla_fp8_ds.cu")
_DIM_V = 512
_H_TILE = 128
_V_SPLITS = 2
_BN = 64
_MAX_SPLITS = 64


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def sparse_mla_fp8_ds_split_config(
    num_tokens: int,
    num_heads: int,
    k_topk: int,
    sm_count: int,
) -> tuple[int, int]:
    """Return single-wave-capped `(num_splits, workspace_bytes)` for `sparse_mla_fwd_fp8_ds`.

    100% pure host integer math (zero GPU sync, CUDA Graph safe).
    """
    if num_tokens <= 0 or k_topk <= _BN:
        return 1, 0

    num_h_tiles = (num_heads + _H_TILE - 1) // _H_TILE
    base_ctas = num_tokens * num_h_tiles * _V_SPLITS
    k_tiles = (k_topk + _BN - 1) // _BN
    if base_ctas >= sm_count or k_tiles <= 1:
        return 1, 0

    # Strictly stay within 1 wave (`base_ctas * num_splits <= sm_count`) to avoid
    # wave-quantization cliffs and redundant Q/Stage-2 workspace traffic.
    max_1wave = sm_count // base_ctas
    max_useful = min(_MAX_SPLITS, k_tiles, max_1wave)
    if max_useful <= 1:
        return 1, 0

    # Pick smallest split count achieving the minimum tiles-per-split (minimizes Stage-2 work).
    min_tps = (k_tiles + max_useful - 1) // max_useful
    num_splits = (k_tiles + min_tps - 1) // min_tps
    if num_splits <= 1:
        return 1, 0

    th = num_tokens * num_heads
    po_bytes = _align_up_256(th * num_splits * _DIM_V * 4)
    plse_bytes = _align_up_256(th * num_splits * 4)
    return num_splits, po_bytes + plse_bytes + 256


def get_sparse_mla_fp8_ds_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `sparse_mla_fwd_fp8_ds` (656B/tok `fp8_ds_mla`)."""
    return [
        CudaAotSpec(
            op_name="sparse_mla_fwd_fp8_ds",
            static_key=canonicalize_key(kv_format="fp8_ds_mla"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 Sparse MLA Forward for 656B fp8_ds_mla cache "
                "(2-WG warp-specialized 1D TMA cp.async.bulk + SM103 cvt.rn.bf16x2.e4m3x2/"
                "mul.rn.bf16x2 dequant + tcgen05.mma.cta_group::1 M=128 + delayed-rescale softmax)"
            ),
        ),
    ]
