"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `mxfp4_mega_moe`.

Provides:
- `mxfp4_mega_moe_symm_bytes(...)`: exact required byte size of the double-buffered
  NVLink symmetric buffer (`dispatch_x`, `dispatch_sf`, `dispatch_ids`, `dispatch_w`,
  `combine_buf`, `signals`, `pull_send_cnt`, `pull_recv_cnt`, `pull_recv_cnt_sum`,
  `pull_src_idx`), matching `SymmLayout` in `mxfp4_mega_moe.cu`.
- `mxfp4_mega_moe_workspace_bytes(...)`: exact required byte size of the local
  scratch `workspace_u8` across `kBlockN` in `{16, 32, 64, 128, 192, 240}`.
- `get_mxfp4_mega_moe_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`activation="situ"` and `activation="silu"`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("mxfp4_mega_moe.cu")
_ATOM_BYTES = 512
_ROUTE_FAST_MAX_E = 1024
_ROUTE_PART_CTAS = 16
_ROUTE_PART_THRESH = 4096
_SPLIT_K_MAX_SK = 6
_SPLIT_K_MAX_W1 = 128
_SPLIT_K_MAX_TASKS1 = 256
_SPLIT_K_MAX_W2 = 128
_SPLIT_K_MAX_TASKS2 = 256
_INFO_DEPTH_2SM = 4
MAX_EP_SIZE = 8


def _compute_act_ring_blocks(hidden_size: int, inter_size: int, block_n: int) -> int:
    _ = block_n
    max_clusters = 96
    b1 = inter_size // 128
    b2 = ((hidden_size // 128) + 1) // 2
    target = 48
    lead_v = (max_clusters + b2 - 1) // b2 + 1
    warmup_fc1 = (lead_v * b1 + max_clusters - 1) // max_clusters + 1
    min_safe = (
        lead_v
        + (max_clusters * (warmup_fc1 + 1) + b1 - 1) // b1
        + (_INFO_DEPTH_2SM * max_clusters + b1 + b2 - 1) // (b1 + b2)
        + 8
    )
    return target if target >= min_safe else min_safe


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def _align_up_1024(x: int) -> int:
    return (x + 1023) & ~1023


def mxfp4_mega_moe_symm_bytes(
    ep_size: int,
    max_num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_local_experts: int,
) -> int:
    """Return exact required byte size of the double-buffered symmetric memory region."""
    if ep_size < 1 or ep_size > MAX_EP_SIZE:
        raise ValueError(f"ep_size must be in [1, {MAX_EP_SIZE}], got {ep_size}")
    if max_num_tokens < 1:
        raise ValueError(f"max_num_tokens must be >= 1, got {max_num_tokens}")
    if hidden_size < 128 or (hidden_size % 128) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if num_local_experts < 1:
        raise ValueError(f"num_local_experts must be >= 1, got {num_local_experts}")

    slot_tokens = ep_size * max_num_tokens
    two_st = 2 * slot_tokens
    comb_bytes = 2 * max_num_tokens * hidden_size * 4
    e_glob = ep_size * num_local_experts
    if top_k > e_glob:
        raise ValueError(f"top_k ({top_k}) must be <= ep_size * num_local_experts ({e_glob})")
    pull_src_stride = (max_num_tokens * top_k) if e_glob <= 32 else max_num_tokens
    off = 0
    off = _align_up_1024(off + two_st * hidden_size)               # dispatch_x
    off = _align_up_1024(off + two_st * (hidden_size // 32))       # dispatch_sf
    off = _align_up_1024(off + two_st * top_k * 4)                 # dispatch_ids
    off = _align_up_1024(off + two_st * top_k * 4)                 # dispatch_w
    off = _align_up_1024(off + comb_bytes)                         # combine_buf
    off = _align_up_1024(off + 16 * 8)                             # signals (uint64[16])
    off = _align_up_1024(off + 2 * e_glob * 8)                     # pull_send_cnt
    off = _align_up_1024(off + 2 * e_glob * 8)                     # pull_recv_cnt
    off = _align_up_1024(off + 2 * num_local_experts * 8)          # pull_recv_cnt_sum
    off = _align_up_1024(off + 2 * e_glob * pull_src_stride * 4)   # pull_src_idx
    return off


def _workspace_bytes_for_block_n(
    t_recv: int,
    top_k: int,
    num_local_experts: int,
    hidden_size: int,
    inter_size: int,
    block_n: int,
    fused64: bool,
) -> int:
    slots = t_recv * top_k
    if slots == 0:
        return 1024
    max_v = min(slots, num_local_experts) + (slots // block_n)
    act_sf_atoms = inter_size // 128
    sfb_atoms = 2 if block_n > 128 else 1
    h_tiles = hidden_size // 128

    if block_n >= 64:
        wide_bn = 128 if block_n == 64 else block_n
        act_ring_blocks = _compute_act_ring_blocks(hidden_size, inter_size, block_n)
        counter_words = 7 * act_ring_blocks + 4
        ring_rows = act_ring_blocks * wide_bn
        wide_max_v = (min(slots, num_local_experts) + (slots // wide_bn)) if wide_bn != block_n else 0
        pool_rows = max(max_v * block_n, wide_max_v * wide_bn)
        off = 0
        off = _align_up_256(off + counter_words * 4)
        off = _align_up_1024(off + act_ring_blocks * act_sf_atoms * sfb_atoms * _ATOM_BYTES)
        off = _align_up_1024(off + ring_rows * inter_size)  # act ring
        off = _align_up_256(off + ring_rows * hidden_size)  # l1_x ring
        off = _align_up_256(off + act_ring_blocks * h_tiles * sfb_atoms * _ATOM_BYTES)  # l1_sf ring
        off = _align_up_256(off + pool_rows * 4)  # row_dst (flat per pool block)
        off = _align_up_256(off + pool_rows * 4)  # row_weight (flat per pool block)
        return off + 1024

    fc1_tiles = (inter_size // 64) if fused64 else act_sf_atoms
    act_rows = slots + block_n
    enable_splitk = fused64 and (block_n <= 16)
    max_w1 = min(max_v * fc1_tiles, _SPLIT_K_MAX_W1) if enable_splitk else 0
    max_w2 = min(max_v * h_tiles, _SPLIT_K_MAX_W2) if enable_splitk else 0
    max_sk1_slots = min(max_w1 * _SPLIT_K_MAX_SK, _SPLIT_K_MAX_TASKS1)
    max_sk2_slots = min(max_w2 * _SPLIT_K_MAX_SK, _SPLIT_K_MAX_TASKS2)
    counter_words = max_v + 2 + max_w1 + max_w2 + 2

    off = 0
    off = _align_up_256(off + counter_words * 4)
    off = _align_up_256(off + max_v * 8)
    off = _align_up_256(off + (slots + 4) * 4)  # row_tokens
    off = _align_up_256(off + (slots + 4) * 4)  # row_dst
    off = _align_up_256(off + (slots + 4) * 4)  # row_weight
    off = _align_up_256(off + max_v * act_sf_atoms * sfb_atoms * _ATOM_BYTES)
    off = _align_up_1024(off)
    off = _align_up_256(off + act_rows * inter_size)
    if max_sk1_slots > 0:
        off = _align_up_256(off + max_sk1_slots * block_n * 128 * 4)
    if max_sk2_slots > 0:
        off = _align_up_256(off + max_sk2_slots * block_n * 128 * 4)
    if num_local_experts > _ROUTE_FAST_MAX_E:
        off = _align_up_256(off + num_local_experts * 2 * 4)
    elif slots > _ROUTE_PART_THRESH:
        off = _align_up_256(off + _ROUTE_PART_CTAS * num_local_experts * 4)
    return off + 1024


def mxfp4_mega_moe_workspace_bytes(
    ep_size: int,
    max_num_tokens: int,
    top_k: int,
    num_local_experts: int,
    hidden_size: int,
    inter_size: int,
) -> int:
    """Return exact required byte size of local `workspace_u8` for `mxfp4_mega_moe`."""
    t_recv = ep_size * max_num_tokens
    e_glob = ep_size * num_local_experts
    fused64 = (hidden_size % 256) == 0
    # Match exact auto-dispatch upper bounds in `mxfp4_mega_moe.cu` so 1-SM Decode
    # (`bn=16`/`bn=32`) does not over-allocate workspace at large Prefill `max_num_tokens`.
    t_recv_bn16 = min(t_recv, max(64, (2 * e_glob) // top_k))
    t_recv_bn32 = min(t_recv, 767, (12 * e_glob) // top_k)
    return max(
        _workspace_bytes_for_block_n(t_recv_bn16, top_k, num_local_experts, hidden_size, inter_size, 16, fused64),
        _workspace_bytes_for_block_n(t_recv_bn32, top_k, num_local_experts, hidden_size, inter_size, 32, False),
        _workspace_bytes_for_block_n(t_recv, top_k, num_local_experts, hidden_size, inter_size, 64, False),
        _workspace_bytes_for_block_n(t_recv, top_k, num_local_experts, hidden_size, inter_size, 128, False),
        _workspace_bytes_for_block_n(t_recv, top_k, num_local_experts, hidden_size, inter_size, 192, False),
        _workspace_bytes_for_block_n(t_recv, top_k, num_local_experts, hidden_size, inter_size, 240, False),
    )


def get_mxfp4_mega_moe_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `mxfp4_mega_moe` (SiTU and SiLU)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="mxfp4_mega_moe",
            static_key=canonicalize_key(activation="situ"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MOE_ACTIVATION_SITU=1",),
            description=(
                "Blackwell SM100/SM103 fused NVLink EP + Swap-AB tcgen05 MXFP4xMXFP8 MegaMoE "
                "(1-SM single-launch Decode + 2-SM cta_group::2 PDL Prefill with overlapped red.v4.bf16x2, SiTU)"
            ),
        ),
        CudaAotSpec(
            op_name="mxfp4_mega_moe",
            static_key=canonicalize_key(activation="silu"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MOE_ACTIVATION_SITU=0",),
            description=(
                "Blackwell SM100/SM103 fused NVLink EP + Swap-AB tcgen05 MXFP4xMXFP8 MegaMoE "
                "(1-SM single-launch Decode + 2-SM cta_group::2 PDL Prefill with overlapped red.v4.bf16x2, SiLU)"
            ),
        ),
    ]
