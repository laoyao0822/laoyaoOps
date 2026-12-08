"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dense_mla_fwd`.

Provides:
- `dense_mla_split_config(batch_size, q_len, num_heads, max_blocks_per_req, block_size, sm_count)`:
  deterministic CUDA-Graph-safe `(num_splits, workspace_bytes)` planner matching `dense_mla.cu`.
- `get_dense_mla_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`kv_format="fp8_e4m3"` and `kv_format="bf16"`) compiled via `nvcc -arch=sm_103a`
  into `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["dense_mla_split_config", "get_dense_mla_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("dense_mla.cu")
_DIM_V = 512
_BM = 128
_BN = 64
_V_SPLITS = 2
_MAX_SPLITS = 64


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def dense_mla_split_config(
    batch_size: int,
    q_len: int,
    num_heads: int,
    max_blocks_per_req: int,
    block_size: int,
    sm_count: int,
) -> tuple[int, int]:
    """Return single-wave-capped `(num_splits, workspace_bytes)` for `dense_mla_fwd`.

    Uses only host-visible shape metadata (never reads GPU `seq_lens`, 100% CUDA Graph safe).
    """
    max_possible_kv = max_blocks_per_req * block_size
    if batch_size <= 0 or q_len <= 0 or max_possible_kv <= _BN:
        return 1, 0

    m_req = q_len * num_heads
    num_m_tiles = (m_req + _BM - 1) // _BM
    base_ctas = batch_size * num_m_tiles * _V_SPLITS
    k_tiles = (max_possible_kv + _BN - 1) // _BN
    if base_ctas >= sm_count or k_tiles <= 1:
        return 1, 0

    max_1wave = sm_count // base_ctas
    max_useful = min(_MAX_SPLITS, k_tiles, max_1wave)
    if max_useful <= 1:
        return 1, 0

    min_tps = (k_tiles + max_useful - 1) // max_useful
    num_splits = (k_tiles + min_tps - 1) // min_tps
    if num_splits <= 1:
        return 1, 0

    bqh = batch_size * q_len * num_heads
    po_bytes = _align_up_256(bqh * num_splits * _DIM_V * 4)
    plse_bytes = _align_up_256(bqh * num_splits * 4)
    return num_splits, po_bytes + plse_bytes + 256


def get_dense_mla_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dense_mla_fwd` (Plain FP8 576B and BF16 1152B KV)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dense_mla_fwd",
            static_key=canonicalize_key(kv_format="fp8_e4m3"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DENSE_MLA_KV_FP8=1",),
            description=(
                "Blackwell SM100/SM103 Dense MLA Forward (Plain FP8 E4M3FN 576B paged KV: "
                "3D TMA SW128 + double-buffered tcgen05 FP8-QK / BF16-PV for FP8 Q & "
                "tcgen05 BF16 for BF16 Q, causal & DSpark-5 non-causal, single-wave Split-KV)"
            ),
        ),
        CudaAotSpec(
            op_name="dense_mla_fwd",
            static_key=canonicalize_key(kv_format="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DENSE_MLA_KV_FP8=0",),
            description=(
                "Blackwell SM100/SM103 Dense MLA Forward (BF16 1152B paged KV: "
                "2-stage 3D TMA SW128 + tcgen05.mma.cta_group::1 M=128 + delayed-rescale softmax, "
                "causal & DSpark-5 non-causal, single-wave Split-KV)"
            ),
        ),
    ]
