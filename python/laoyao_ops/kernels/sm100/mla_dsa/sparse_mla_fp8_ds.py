"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `sparse_mla_fwd_fp8_ds`.

Provides:
- `sparse_mla_fp8_ds_split_config(num_tokens, num_heads, k_topk, sm_count)`:
  deterministic CUDA-Graph-safe `(num_splits, workspace_bytes)` planner matching
  `sparse_mla_fp8_ds.cu` (unified Surgical Tail-Split Persistent Split-KV).
- `get_sparse_mla_fp8_ds_aot_specs()`: returns the `CudaAotSpec` build unit
  compiled via `nvcc -arch=sm_103a` into `liblaoyao_ops.so` with TVM-FFI export.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_sparse_mla_fp8_ds_aot_specs", "sparse_mla_fp8_ds_split_config"]

_CU_PATH = Path(__file__).resolve().with_name("sparse_mla_fp8_ds.cu")
_DIM_V = 512
_CHUNK = 128


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def _select_head_tile(num_heads: int) -> int:
    if num_heads <= 16:
        return 16
    if num_heads <= 32:
        return 32
    if num_heads <= 48 or (num_heads % 48 == 0 and num_heads % 96 != 0):
        return 48
    if num_heads <= 64 or (num_heads % 64 == 0 and num_heads % 96 != 0):
        return 64
    if num_heads <= 96 or (num_heads % 96 == 0):
        return 96
    return 64


def _compute_split_slots(num_tokens: int, num_heads: int, k_topk: int, sm_count: int) -> tuple[int, int]:
    """Return `(num_slots, bh)` matching C++ `compute_split_schedule` (`num_slots == 0` when unsplit)."""
    bh = _select_head_tile(num_heads)
    num_h_blocks = (num_heads + bh - 1) // bh
    max_chunks = (k_topk + _CHUNK - 1) // _CHUNK
    total_tasks = num_tokens * num_h_blocks
    if total_tasks == 0 or max_chunks <= 1:
        return 0, bh
    full_waves, rem_tasks = divmod(total_tasks, sm_count)
    if rem_tasks == 0 or full_waves > 0xFFFFFFFF:
        return 0, bh
    w_tail = rem_tasks * max_chunks
    if w_tail > 0xFFFFFFFF:
        return 0, bh
    tail_ctas = min(w_tail, sm_count)
    if rem_tasks * 2 <= sm_count:
        q_sm = tail_ctas // rem_tasks
        tail_max_chunks = (max_chunks + q_sm - 1) // q_sm
        min_saved = 2
    else:
        tail_max_chunks = (w_tail + tail_ctas - 1) // tail_ctas
        min_saved = 3
    if tail_max_chunks >= max_chunks:
        return 0, bh
    nosplit_chunks = (full_waves + 1) * max_chunks
    saved = max_chunks - tail_max_chunks
    if saved < min_saved or saved * 16 < nosplit_chunks:
        return 0, bh
    return tail_ctas + rem_tasks - 1, bh


def sparse_mla_fp8_ds_split_config(
    num_tokens: int,
    num_heads: int,
    k_topk: int,
    sm_count: int,
) -> tuple[int, int]:
    """Return Surgical Tail-Split `(num_slots_or_1, workspace_bytes)` for `sparse_mla_fwd_fp8_ds`.

    100% pure host integer math (zero GPU sync, CUDA Graph safe).
    """
    if num_tokens <= 0 or k_topk <= _CHUNK:
        return 1, 0

    num_slots, bh = _compute_split_slots(num_tokens, num_heads, k_topk, sm_count)
    if num_slots == 0:
        return 1, 0

    rows = num_slots * bh
    off = 0
    off = _align_up_256(off + rows * _DIM_V * 2)  # partial_out BF16
    off = _align_up_256(off + rows * 4)           # partial_m FP32
    off = _align_up_256(off + rows * 4)           # partial_l FP32
    return num_slots, off + 256


def get_sparse_mla_fp8_ds_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `sparse_mla_fwd_fp8_ds` (656B/tok `fp8_ds_mla`)."""
    return [
        CudaAotSpec(
            op_name="sparse_mla_fwd_fp8_ds",
            static_key=canonicalize_key(kv_format="fp8_ds_mla"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 Sparse MLA Forward for 656B fp8_ds_mla cache "
                "(native H=96 N=96 single-CTA zero head-padding, persistent 5-WG setmaxnreg "
                "warp-specialized 2-WG lazy-max Softmax + direct STG.32 epilogue, 5-slice ring "
                "interleaved wait_group<1> in-place cp.async.cg + direct-reg scale FP8->BF16 "
                "dequant producer + dedicated KV_PE producer, 3-stage 3D TMA Q, overlapped "
                "tcgen05 M=128 N=96 QK & PV, Surgical Tail-Split + 4x-MLP PDL combine)"
            ),
        ),
    ]
