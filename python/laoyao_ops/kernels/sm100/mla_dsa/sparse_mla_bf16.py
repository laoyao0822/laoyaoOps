"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for BF16 (`1152B`) Sparse MLA.

Provides:
- `sparse_mla_bf16_workspace_bytes(num_tokens, num_heads, topk, *, sm_count=256)`:
  exact required byte size of the Split-KV `workspace_u8` scratch buffer (0 bytes when
  no Split-KV is needed, e.g. prefill / large-T), matching `sparse_mla_bf16.cu`.
- `get_sparse_mla_bf16_aot_specs()`: returns the `CudaAotSpec` build unit
  (`sparse_mla_fwd[kv_format=bf16]`) compiled via `nvcc -arch=sm_103a` into
  `liblaoyao_ops.so` with TVM-FFI export `RunSparseMlaFwdBf16`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("sparse_mla_bf16.cu")
_LATENT_DIM = 512
_CHUNK = 128

__all__ = ["get_sparse_mla_bf16_aot_specs", "sparse_mla_bf16_workspace_bytes"]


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


def _compute_split_slots(num_tokens: int, num_heads: int, topk: int, sm_count: int) -> tuple[int, int]:
    """Return `(num_slots, bh)` matching C++ `compute_split_schedule` (`num_slots == 0` when unsplit)."""
    bh = _select_head_tile(num_heads)
    num_h_blocks = (num_heads + bh - 1) // bh
    max_chunks = (topk + _CHUNK - 1) // _CHUNK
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


def sparse_mla_bf16_workspace_bytes(
    num_tokens: int,
    num_heads: int,
    topk: int,
    *,
    sm_count: int = 256,
) -> int:
    """Return exact required byte size of `workspace_u8` for `sparse_mla_fwd_bf16`."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    if topk < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if num_tokens == 0:
        return 0

    num_slots, bh = _compute_split_slots(num_tokens, num_heads, topk, sm_count)
    if num_slots == 0:
        return 0

    rows = num_slots * bh
    off = 0
    off = _align_up_256(off + rows * _LATENT_DIM * 2)  # partial_out BF16
    off = _align_up_256(off + rows * 4)                # partial_m FP32
    off = _align_up_256(off + rows * 4)                # partial_l FP32
    # Add 256B slack so any base pointer can be aligned up to 256B in-place.
    return off + 256


def get_sparse_mla_bf16_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for BF16 (`1152B`) Sparse MLA forward."""
    return [
        CudaAotSpec(
            op_name="sparse_mla_fwd",
            static_key=canonicalize_key(kv_format="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 BF16 (1152B) Sparse MLA forward "
                "(native H=96 N=96 single-CTA zero head-padding, persistent 7-WG setmaxnreg "
                "warp-specialized 2-WG 1-pass Softmax + zero-SMEM direct STG.32 epilogue, 16-warp "
                "4x32KiB wait_group<3> cp.async.cg KV + kv_pe/pt union, 4-stage L2::evict_last 3D TMA Q, "
                "tcgen05 M=128 N=96 QK & PV, unified Surgical Tail-Split + 4x-MLP PDL combine)"
            ),
        ),
    ]
