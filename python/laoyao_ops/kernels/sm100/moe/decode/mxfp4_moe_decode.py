"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `mxfp4_moe_decode`.

Provides:
- `mxfp4_moe_decode_workspace_bytes(...)`: exact required byte size of the uninitialized
  `workspace_u8` scratch buffer (safe headroom across `kBlockN` in `{8, 16, 32, 64, 96, 112}` and runtime
  dynamic Split-K, including 256-byte base alignment padding).
- `get_mxfp4_moe_decode_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`activation="situ"` and `activation="silu"`) compiled via `nvcc -arch=sm_103a` into
  `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("mxfp4_moe_decode.cu")
_ATOM_BYTES = 512
_ROUTE_FAST_MAX_E = 1024
_ROUTE_PART_CTAS = 16
_ROUTE_REG_MAX_SLOTS = 4096
_SPLIT_K_MAX_SK = 6
_SPLIT_K_MAX_W1 = 128
_SPLIT_K_MAX_TASKS1 = 256
_SPLIT_K_MAX_W2 = 128
_SPLIT_K_MAX_TASKS2 = 256


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def _workspace_bytes_for_block_n(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    hidden_size: int,
    inter_size: int,
    block_n: int,
    fused64: bool,
) -> int:
    slots = num_tokens * top_k
    if slots == 0:
        return 0
    max_v = min(slots, num_local_experts) + (slots // block_n)
    act_sf_atoms = inter_size // 128
    fc1_tiles = (inter_size // 64) if fused64 else act_sf_atoms
    h_tiles = hidden_size // 128
    act_rows = slots + block_n

    w1_cap = _SPLIT_K_MAX_W1 if (fused64 and block_n <= 32) else 0
    t1_cap = _SPLIT_K_MAX_TASKS1 if (fused64 and block_n <= 32) else 0
    w2_cap = _SPLIT_K_MAX_W2 if (fused64 and block_n <= 32) else 0
    t2_cap = _SPLIT_K_MAX_TASKS2 if (fused64 and block_n <= 32) else 0

    max_w1 = min(max_v * fc1_tiles, w1_cap)
    max_w2 = min(max_v * h_tiles, w2_cap)
    max_sk1_slots = min(max_w1 * _SPLIT_K_MAX_SK, t1_cap)
    max_sk2_slots = min(max_w2 * _SPLIT_K_MAX_SK, t2_cap)
    counter_words = max_v + 2 + max_w1 + max_w2 + 2

    off = 0
    off = _align_up_256(off + counter_words * 4)                      # counters + split_done + num_v + total_rows
    off = _align_up_256(off + max_v * 8)                              # vinfo (8B)
    off = _align_up_256(off + (slots + 4) * 4)                        # compact row_tokens
    off = _align_up_256(off + max_v * act_sf_atoms * _ATOM_BYTES)     # act_sf
    off = _align_up_256(off + act_rows * inter_size)                  # compact act
    if max_sk1_slots > 0:
        off = _align_up_256(off + max_sk1_slots * block_n * 128 * 4)  # fc1_partials (1-wave Split-K1)
    if max_sk2_slots > 0:
        off = _align_up_256(off + max_sk2_slots * block_n * 128 * 4)  # fc2_partials (1-wave Split-K2)
    if num_local_experts > _ROUTE_FAST_MAX_E:
        off = _align_up_256(off + num_local_experts * 2 * 4)          # route_scratch
    elif slots > _ROUTE_REG_MAX_SLOTS:
        off = _align_up_256(off + _ROUTE_PART_CTAS * num_local_experts * 4)  # route_part_counts
    if block_n >= 64:
        off = _align_up_256(off + act_rows * hidden_size)             # compact x_perm (FP8)
        off = _align_up_256(off + max_v * h_tiles * _ATOM_BYTES)      # x_sf_perm (SWIZZLE_32_4_4)
    # Add 256 B slack so any caller-provided base pointer can be aligned up to 256 B in-place.
    return off + 256


def mxfp4_moe_decode_workspace_bytes(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    hidden_size: int,
    inter_size: int,
) -> int:
    """Return exact required byte size of `workspace_u8` for `mxfp4_moe_decode`."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if num_local_experts < 1:
        raise ValueError(f"num_local_experts must be >= 1, got {num_local_experts}")
    if hidden_size < 128 or (hidden_size % 128) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
    if inter_size < 128 or (inter_size % 128) != 0:
        raise ValueError(f"inter_size must be a positive multiple of 128, got {inter_size}")
    if num_tokens == 0:
        return 0
    fused64 = (hidden_size % 256) == 0
    need_large_n = (num_tokens > 64) and (num_tokens * top_k > 24 * num_local_experts)
    cands = (
        [
            _workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 8, True),
            _workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 16, True),
            _workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 32, False),
        ]
        if fused64
        else [
            _workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 16, False),
            _workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 32, False),
        ]
    )
    if need_large_n:
        cands.append(_workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 64, False))
        cands.append(_workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 96, False))
        cands.append(_workspace_bytes_for_block_n(num_tokens, top_k, num_local_experts, hidden_size, inter_size, 112, False))
    return max(cands)


def get_mxfp4_moe_decode_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `mxfp4_moe_decode` (SiTU and SiLU)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="mxfp4_moe_decode",
            static_key=canonicalize_key(activation="situ"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MOE_ACTIVATION_SITU=1",),
            description=(
                "Blackwell SM100/SM103 fused decode routed MoE (Swap-AB tcgen05 MXFP4xMXFP8 "
                "FC1 + SiTU + online OCP MXFP8 requant + FC2, unified non-interleaved [gate; up])"
            ),
        ),
        CudaAotSpec(
            op_name="mxfp4_moe_decode",
            static_key=canonicalize_key(activation="silu"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MOE_ACTIVATION_SITU=0",),
            description=(
                "Blackwell SM100/SM103 fused decode routed MoE (Swap-AB tcgen05 MXFP4xMXFP8 "
                "FC1 + SiLU + online OCP MXFP8 requant + FC2, unified non-interleaved [gate; up])"
            ),
        ),
    ]
