"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_fused_mqa_topk_paged`.

Provides:
- `dsa_fused_mqa_topk_paged_workspace_bytes(batch_size, q_len, max_num_blocks, block_size, top_k, sm_count)`:
  exact required byte size of uninitialized L2-hot macro-batched `workspace_u8`, matching
  `compute_paged_workspace_bytes` in `fused_mqa_topk_paged.cu`.
- `get_dsa_fused_mqa_topk_paged_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`kv_format="fp8_e4m3"` and `kv_format="mxfp4"`) compiled via `nvcc -arch=sm_103a`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "dsa_fused_mqa_topk_paged_workspace_bytes",
    "get_dsa_fused_mqa_topk_paged_aot_specs",
]

_CU_PATH = Path(__file__).resolve().with_name("fused_mqa_topk_paged.cu")
_MAX_Q_CHUNK = 8
_MAX_CHUNK_REQS = 512
_MAX_MACRO_BYTES = 80 * 1024 * 1024  # <= 80 MiB -> fits B=64, Q=6, S=100K (75 MiB) in 1 L2-hot macro-batch
_Q_WS_PER_ROW_BYTES = 32 * (128 + 4 + 4)  # upper bound across FP8/MXFP4: ws_q + ws_qsc + ws_w
_INT32_MAX = (1 << 31) - 1


def _align_up_16(x: int) -> int:
    return (x + 15) & ~15


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def dsa_fused_mqa_topk_paged_workspace_bytes(
    batch_size: int,
    q_len: int,
    max_num_blocks: int,
    block_size: int,
    top_k: int,
    sm_count: int = 148,
) -> int:
    """Return exact required byte size of `workspace_u8` for `dsa_fused_mqa_topk_paged`."""
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")
    if q_len < 1:
        raise ValueError(f"q_len must be >= 1, got {q_len}")
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if batch_size == 0 or max_num_blocks <= 0 or block_size <= 0:
        return 0
    max_k_cap = min(max_num_blocks * block_size, _INT32_MAX)
    if max_k_cap <= top_k:
        return 256
    max_qc = min(q_len, _MAX_Q_CHUNK)
    score_stride = _align_up_16(max_k_cap)
    bytes_per_req = max_qc * (score_stride * 2 + _Q_WS_PER_ROW_BYTES)
    macro_b = max(1, _MAX_MACRO_BYTES // bytes_per_req)
    macro_b = min(macro_b, _MAX_CHUNK_REQS, batch_size)
    rows = macro_b * max_qc
    score_bytes = _align_up_256(rows * score_stride * 2)
    q_bytes = (
        _align_up_256(rows * 32 * 128)
        + _align_up_256(rows * 32 * 4)
        + _align_up_256(rows * 32 * 4)
    )
    return score_bytes + q_bytes + 512


def get_dsa_fused_mqa_topk_paged_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dsa_fused_mqa_topk_paged` (FP8 E4M3 and MXFP4)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dsa_fused_mqa_topk_paged",
            static_key=canonicalize_key(kv_format="fp8_e4m3"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MXFP4=0",),
            description=(
                "Blackwell SM100/SM103 2-stage PDL-chained L2-hot thread-private fused paged FP8 "
                "MQA logits + exact Top-K + optional BF16 Q quant/fold & MLA block-table remap"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_fused_mqa_topk_paged",
            static_key=canonicalize_key(kv_format="mxfp4"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MXFP4=1",),
            description=(
                "Blackwell SM100/SM103 2-stage PDL-chained L2-hot thread-private fused paged MXFP4 "
                "MQA logits + exact Top-K + optional BF16 Q quant/fold & MLA block-table remap"
            ),
        ),
    ]
