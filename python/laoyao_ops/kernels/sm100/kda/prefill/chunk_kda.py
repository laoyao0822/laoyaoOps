"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `kda_chunk_prefill`.

Provides:
- `kda_chunk_prefill_workspace_bytes(num_tokens, num_heads, num_seqs)`: exact required
  byte size of the uninitialized `workspace_u8` scratch buffer (including 256-byte base
  alignment slack), matching the C++ layout in `chunk_kda.cu`.
- `get_kda_chunk_prefill_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`state_dtype="fp32"` and `state_dtype="bf16"`) compiled via `nvcc -arch=sm_103a`
  into `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("chunk_kda.cu")
_BT = 64
_HEAD_DIM = 128
_SEG_MIN_CHUNKS = 18
_MAX_SEG_HEAD_SLOTS = 256


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def kda_chunk_prefill_workspace_bytes(
    num_tokens: int,
    num_heads: int,
    num_seqs: int,
) -> int:
    """Return exact required byte size of `workspace_u8` for `kda_chunk_prefill`."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    if num_seqs < 1:
        raise ValueError(f"num_seqs must be >= 1, got {num_seqs}")
    if num_tokens == 0:
        return 0

    max_chunks = (num_tokens + (_BT - 1) * num_seqs) // _BT
    ch = max_chunks * num_heads
    seg_slots = min(ch, _MAX_SEG_HEAD_SLOTS) if max_chunks >= _SEG_MIN_CHUNKS else 0

    off = 0
    off = _align_up_256(off + 16)                                     # meta_hdr (4 x u32)
    off = _align_up_256(off + num_seqs * 32)                          # seq_meta (N x 32B)
    off = _align_up_256(off + max_chunks * 16)                        # chunk_meta (mc x 16B)
    off = _align_up_256(off + ch * _BT * _HEAD_DIM * 2)               # k_scaled [mc, H, 64, 128] bf16
    off = _align_up_256(off + ch * _BT * _HEAD_DIM * 2)               # q_scaled [mc, H, 64, 128] bf16
    off = _align_up_256(off + ch * _BT * _HEAD_DIM * 2)               # kg       [mc, H, 64, 128] bf16
    off = _align_up_256(off + ch * _BT * _BT * 2)                     # a_qk     [mc, H, 64, 64]  bf16
    off = _align_up_256(off + ch * _BT * _BT * 2)                     # a_beta   [mc, H, 64, 64]  bf16
    off = _align_up_256(off + ch * _HEAD_DIM * 4)                     # gk_last_exp [mc, H, 128]  fp32
    if seg_slots > 0:
        off = _align_up_256(off + seg_slots * _HEAD_DIM * _HEAD_DIM * 2)  # seg_A [slots, 128, 128] bf16
        off = _align_up_256(off + seg_slots * _HEAD_DIM * _HEAD_DIM * 4)  # seg_B [slots, 128, 128] fp32
    # Add 256B slack so any caller-provided base pointer can be aligned up to 256B in-place.
    return off + 256


def get_kda_chunk_prefill_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `kda_chunk_prefill` (fp32 and bf16 ssm_state)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="kda_chunk_prefill",
            static_key=canonicalize_key(state_dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=0",),
            description=(
                "Blackwell SM100/SM103 fused KDA chunkwise prefill (BT=64, BC=16, K=V=128; "
                "optional on-chip f_b_proj + fused L2Norm+gate+cumsum+intra+block-inv + "
                "persistent tcgen05 TMEM state; fp32 state)"
            ),
        ),
        CudaAotSpec(
            op_name="kda_chunk_prefill",
            static_key=canonicalize_key(state_dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=1",),
            description=(
                "Blackwell SM100/SM103 fused KDA chunkwise prefill (BT=64, BC=16, K=V=128; "
                "optional on-chip f_b_proj + fused L2Norm+gate+cumsum+intra+block-inv + "
                "persistent tcgen05 TMEM state; bf16 state)"
            ),
        ),
    ]


__all__ = ["get_kda_chunk_prefill_aot_specs", "kda_chunk_prefill_workspace_bytes"]
