"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_fused_mqa_topk_prefill`.

Provides:
- `dsa_fused_mqa_topk_prefill_kv_splits(num_q_tokens, num_k_tokens, top_k, sm_count)`:
  analytical wave-optimal KV split factor (1..4), matching `choose_kv_splits` in
  `fused_mqa_topk_prefill.cu`.
- `dsa_fused_mqa_topk_prefill_workspace_bytes(num_q_tokens, sm_count, num_k_tokens=0, top_k=2048)`:
  exact required byte size of the uninitialized `workspace_u8` (candidate slab + optional
  Split-N merge buffers, including 256B alignment slack), matching `compute_workspace_bytes`
  in `fused_mqa_topk_prefill.cu`.
- `get_dsa_fused_mqa_topk_prefill_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`kv_format="fp8_e4m3"` and `kv_format="mxfp4"`) compiled via `nvcc -arch=sm_103a`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "dsa_fused_mqa_topk_prefill_kv_splits",
    "dsa_fused_mqa_topk_prefill_workspace_bytes",
    "get_dsa_fused_mqa_topk_prefill_aot_specs",
]

_CU_PATH = Path(__file__).resolve().with_name("fused_mqa_topk_prefill.cu")
_SLAB_U32_PER_ROW = 16384  # 8192 keys + 8192 idxs = 64 KiB/row (<= 56.8 MB max across 148 SMs)


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def dsa_fused_mqa_topk_prefill_kv_splits(
    num_q_tokens: int,
    num_k_tokens: int,
    top_k: int,
    sm_count: int,
) -> int:
    """Return analytical wave-optimal KV split count in {1, 2, 3, 4}.

    Splits K only when `ceil(M / 6) < sm_count` (small-M regime where SMs sit idle
    without splitting) so `ceil(M / 6) * S <= sm_count` remains a single wave with
    full 6-row Tensor Core reuse and Sx lower K traffic per SM.
    """
    if num_q_tokens <= 0 or num_k_tokens <= 0 or top_k <= 0 or top_k > 2048 or sm_count < 1:
        return 1
    t_total = (num_k_tokens + 127) // 128
    q_blocks = (num_q_tokens + 5) // 6
    if q_blocks >= sm_count:
        return 1
    s = min(4, sm_count // q_blocks)
    while s > 1 and t_total < s * 64:
        s -= 1
    return s


def dsa_fused_mqa_topk_prefill_workspace_bytes(
    num_q_tokens: int,
    sm_count: int,
    num_k_tokens: int = 0,
    top_k: int = 2048,
) -> int:
    """Return exact required byte size of `workspace_u8` for `dsa_fused_mqa_topk_prefill`."""
    if num_q_tokens < 0:
        raise ValueError(f"num_q_tokens must be >= 0, got {num_q_tokens}")
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if num_q_tokens == 0:
        return 0
    kv_splits = dsa_fused_mqa_topk_prefill_kv_splits(num_q_tokens, num_k_tokens, top_k, sm_count)
    if kv_splits > 1:
        q_blocks = (num_q_tokens + 5) // 6
        grid_ctas = min(sm_count, q_blocks * kv_splits)
        slab_bytes = _align_up_256(grid_ctas * 6 * _SLAB_U32_PER_ROW * 4)
        split_out_bytes = _align_up_256(num_q_tokens * kv_splits * top_k * 8)
        split_cnt_bytes = _align_up_256(num_q_tokens * kv_splits * 4)
        return slab_bytes + split_out_bytes + split_cnt_bytes + 256
    w_full = num_q_tokens // (sm_count * 6)
    if w_full > 0:
        grid_ctas = sm_count
        slab_rows_per_cta = 6
    else:
        grid_ctas = min(num_q_tokens, sm_count)
        slab_rows_per_cta = (num_q_tokens + grid_ctas - 1) // grid_ctas
    slab_bytes = _align_up_256(grid_ctas * slab_rows_per_cta * _SLAB_U32_PER_ROW * 4)
    dyn_bytes = 0
    if num_q_tokens > sm_count * 6 and num_q_tokens < (1 << 29):
        max_items = (num_q_tokens + 5) // 6 + sm_count
        dyn_bytes = 256 + 3 * _align_up_256(max_items * 4)
    return slab_bytes + dyn_bytes + 256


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
                "Blackwell SM100/SM103 fused FP8 MQA logits + exact Top-K prefill "
                "(tcgen05 block-scaled/FP32-scaled, balanced waves + adaptive Split-N)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_fused_mqa_topk_prefill",
            static_key=canonicalize_key(kv_format="mxfp4"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MXFP4=1",),
            description=(
                "Blackwell SM100/SM103 fused MXFP4 MQA logits + exact Top-K prefill "
                "(tcgen05 kind::mxf4.block_scale.scale_vec::2X SW64 + UE8M0x4, balanced waves + adaptive Split-N)"
            ),
        ),
    ]
