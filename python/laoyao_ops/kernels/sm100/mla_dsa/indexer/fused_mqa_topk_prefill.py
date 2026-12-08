"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_fused_mqa_topk_prefill`.

Provides:
- `dsa_fused_mqa_topk_prefill_workspace_bytes(num_q_tokens, sm_count)`: exact required
  byte size of the uninitialized candidate slab `workspace_u8` (including 256B base
  alignment slack), matching `compute_workspace_bytes` in `fused_mqa_topk_prefill.cu`.
- `get_dsa_fused_mqa_topk_prefill_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`kv_format="fp8_e4m3"` and `kv_format="mxfp4"`) compiled via `nvcc -arch=sm_103a`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "dsa_fused_mqa_topk_prefill_workspace_bytes",
    "get_dsa_fused_mqa_topk_prefill_aot_specs",
]

_CU_PATH = Path(__file__).resolve().with_name("fused_mqa_topk_prefill.cu")
_SLAB_U32_PER_ROW = 16384  # 8192 keys + 8192 idxs = 64 KiB/row (<= 56.8 MB max across 148 SMs!)


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def dsa_fused_mqa_topk_prefill_workspace_bytes(num_q_tokens: int, sm_count: int) -> int:
    """Return exact required byte size of `workspace_u8` for `dsa_fused_mqa_topk_prefill`."""
    if num_q_tokens < 0:
        raise ValueError(f"num_q_tokens must be >= 0, got {num_q_tokens}")
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if num_q_tokens == 0:
        return 0
    q_blk = 6 if num_q_tokens > sm_count * 4 else 4
    num_q_blocks = (num_q_tokens + q_blk - 1) // q_blk
    grid_ctas = min(num_q_blocks, sm_count)
    slab_bytes = _align_up_256(grid_ctas * q_blk * _SLAB_U32_PER_ROW * 4)
    return slab_bytes + 256


def get_dsa_fused_mqa_topk_prefill_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dsa_fused_mqa_topk_prefill` (FP8 and MXFP4)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dsa_fused_mqa_topk_prefill",
            static_key=canonicalize_key(kv_format="fp8_e4m3"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MXFP4=0",),
            description=(
                "Blackwell SM100/SM103 single-launch fused FP8 MQA logits + exact Top-K prefill "
                "(tcgen05 block-scaled/FP32-scaled, sampled gate + streaming exact recovery)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_fused_mqa_topk_prefill",
            static_key=canonicalize_key(kv_format="mxfp4"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MXFP4=1",),
            description=(
                "Blackwell SM100/SM103 single-launch fused MXFP4 MQA logits + exact Top-K prefill "
                "(tcgen05 kind::mxf4.block_scale.scale_vec::2X SW64 + UE8M0x4, sampled gate + streaming exact recovery)"
            ),
        ),
    ]
