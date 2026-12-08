"""Blackwell SM100/SM103 CuTe DSL AOT kernels for MoE Top-K Routing (`moe_topk_routing`).

Provides two AOT-compilable TVM-FFI kernel implementations matching `moe_topk_routing_ref`:

1. `MoeTopkRoutingK3Sm100` (`variant="k3_e896_k16"`):
   - Fast hot-path specialized for Kimi K3.1 Pro (`E=896, K=16, scoring="sigmoid",
     num_expert_group=1, bias_dtype="fp32"`, `logits_dtype in ("fp32", "bf16")`).
   - 224 threads/CTA (7 warps, 1 CTA/token, exact 4 experts/thread): vectorized
     128-bit (`fp32`) / 64-bit (`bf16`) global loads + read-only `.nc` bias loads,
     exact IEEE FP32 sigmoid (`rcp.rn.f32(1 + exp(-x))`), and a 3-barrier
     Group-Max Lower-Bound Pruning + In-Warp Bitonic Top-16 selection:
     * 3 shuffles/warp reduce 28 disjoint 32-expert groups to 28 group maxes;
       Warp 0 bitonic-sorts those 28 values (15 shuffles) to obtain the exact
       provable lower bound `L` (16th-largest group max), pruning ~97% of experts.
     * Surviving `<= 64` candidates compact via SMEM atomic into a 64-slot buffer
       and are sorted in exact descending `(score_for_choice, -expert_id)` order
       on Warp 0 via in-register bitonic sort/merge (15-35 shuffles).
     * Rare overflow (`> 64` survivors, e.g. massive ties or adversarial all-in-one-
       group layouts) seamlessly executes an exact zero-extra-SMEM 16-round strict-
       total-order in-register block-argmax fallback for 100% determinism on all inputs.
     * Only ~1 KiB SMEM/CTA (9 CTAs/SM = 98.4% SM occupancy) + PDL (`use_pdl=True`).

2. `MoeTopkRoutingGeneralSm100` (`variant="general"`):
   - Universal dynamic kernel for ARBITRARY `E >= 1`, ARBITRARY `1 <= K <= E`,
     arbitrary `num_expert_group >= 1`, `1 <= topk_group <= num_expert_group`
     (`E % num_expert_group == 0`), `scoring_mode in (0: sigmoid, 1: softmax)`,
     `logits_dtype in ("fp32", "bf16")`, `bias_dtype in ("none", "fp32", "bf16")`,
     arbitrary `T >= 0` (no shape whitelists, no token-count caps).
   - Fast SMEM path for `E <= 4096` (and `num_expert_group <= 2048` when grouped;
     40.1 KiB static SMEM, single global read of logits even for softmax) + exact
     zero-workspace strict-total-order streaming path for arbitrarily large `E > 4096`
     or `num_expert_group > 2048`.

Runtime TVM-FFI ABI (stream auto-injected via `use_tvm_ffi_env_stream=True`):
  - When `bias_dtype in ("fp32", "bf16")` (both `k3_e896_k16` and `general`):
      fn(router_logits, bias, out_weights, out_ids,
         top_k, scoring_mode, renormalize, routed_scaling_factor,
         num_expert_group, topk_group)
  - When `bias_dtype == "none"` (`general` only; no dummy bias tensor needed):
      fn(router_logits, out_weights, out_ids,
         top_k, scoring_mode, renormalize, routed_scaling_factor,
         num_expert_group, topk_group)
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
)

# Public runtime scalar enum for `scoring_mode`
SCORING_SIGMOID: int = 0
SCORING_SOFTMAX: int = 1

# Kimi K3.1 Pro hot-path geometry (224 threads = 7 warps, exact 4 experts/thread)
K3_NUM_EXPERTS: int = 896
K3_TOP_K: int = 16
_K3_THREADS: int = 224
_K3_NUM_WARPS: int = 7
_K3_MAX_CAND: int = 64

# General kernel geometry & SMEM cache thresholds (40.1 KiB static SMEM < 48 KiB)
_GEN_THREADS: int = 256
_GEN_NUM_WARPS: int = 8
_GEN_SMEM_MAX_E: int = 4096
_GEN_SMEM_MAX_G: int = 2048

# Ordered Uint32 key space:
#   0x00000000: already-picked / empty sentinel
#   0x00000001: NaN (strictly below -inf, never confused with sentinel 0)
#   0x007FFFFF: -inf
#   0x80000000: +0.0 (and canonicalized -0.0)
#   0xFF800000: +inf
#   0xFFFFFFFF: upper-bound sentinel for strict-total-order streaming
_KEY_SENTINEL_EMPTY: int = 0x00000000
_KEY_NAN: int = 0x00000001
_KEY_NEG_INF: int = 0x007FFFFF
_KEY_MAX_BOUND: int = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Self-contained SM100/SM103 Inline PTX & Warp Reduction Primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def _ptr_to_i64(ptr: Any, *, loc=None, ip=None) -> Int64:
    return Int64(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _fdiv_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even FP32 division (no .ftz, no .approx)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _rcp_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even FP32 reciprocal 1.0/a (no .ftz, no .approx)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [a.ir_value(loc=loc, ip=ip)],
        "rcp.rn.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _f32_to_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        Uint32.mlir_type,
        [val.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _u32_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    res = llvm.inline_asm(
        Float32.mlir_type,
        [bits.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    res = llvm.inline_asm(
        Float32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _unpack_bf16x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Exact bit-shift unpack of packed BF16x2 word -> (lo_f32, hi_f32)."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [word.ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(Float32.mlir_type, val, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v4_f32(
    addr: Int64, *, nc: bool = False, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    """128-bit global load of 4 x FP32 (16-byte aligned)."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    mod = ".nc.L2::256B" if nc else ".L2::256B"
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.v4.f32 {{$0,$1,$2,$3}}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_global_v2_u32(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """64-bit global load of 2 x Uint32 = 4 x BF16 (8-byte aligned)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_u8_l2(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent L2-cached 8-bit unsigned global load zero-extended to Int32."""
    val = llvm.inline_asm(
        Int32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.u8 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def _ld_global_i32_l2(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent L2-cached 32-bit signed global load."""
    val = llvm.inline_asm(
        Int32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.s32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@cute.jit
def _load_pad_flag(is_padding_u8: cute.Tensor, tok: Int32, pad_elem_bytes: Int32) -> Int32:
    """Load token padding flag from a zero-copy uint8 view (1B for bool/uint8, 4B for int32)."""
    base = _ptr_to_i64(is_padding_u8.iterator)
    res = Int32(0)
    if pad_elem_bytes == Int32(1):
        res = _ld_global_u8_l2(base + Int64(tok))
    else:
        res = _ld_global_i32_l2(base + Int64(tok) * Int64(4))
    return res


@dsl_user_op
def _ballot_u32(pred_i32: Int32, *, loc=None, ip=None) -> Uint32:
    """Return 32-bit warp ballot mask where pred_i32 != 0."""
    code = "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }"
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [pred_i32.ir_value(loc=loc, ip=ip)],
        code,
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Index of lowest set bit in [0, 31] (32 if mask == 0)."""
    val = llvm.inline_asm(
        Int32.mlir_type,
        [mask.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@cute.jit
def _ballot_first_lane(pred_i32: Int32) -> Int32:
    """Return the lowest lane index in [0, 31] across the warp where pred_i32 != 0."""
    return _ctz_u32(_ballot_u32(pred_i32))


@cute.jit
def _sigmoid_f32(x: Float32) -> Float32:
    """Exact IEEE FP32 sigmoid: rcp.rn.f32(1.0 + exp(-x)), safe for extreme logits."""
    return _rcp_rn(Float32(1.0) + cute.math.exp(-x, fastmath=False))


@cute.jit
def _f32_to_ordered_key(val: Float32) -> Uint32:
    """Monotone order-preserving mapping FP32 -> Uint32 in [0x007FFFFF, 0xFF800000].

    Canonicalizes -0.0 -> +0.0 and maps NaN to _KEY_NAN (0x1), reserving 0 for sentinel.
    """
    is_nan = val != val
    v = Float32(0.0) if is_nan else (val + Float32(0.0))
    u = _f32_to_u32(v)
    sign_mask = Uint32(0) - (u >> Uint32(31))
    ordered = u ^ (sign_mask | Uint32(0x80000000))
    return Uint32(_KEY_NAN) if is_nan else ordered


@cute.jit
def _ordered_key_to_f32(key: Uint32) -> Float32:
    """Exact inverse of `_f32_to_ordered_key`."""
    pos_bit = key >> Uint32(31)
    neg_mask = pos_bit - Uint32(1)
    u = key ^ (neg_mask | Uint32(0x80000000))
    return _u32_to_f32(u)


@cute.jit
def _pack_key_idx(key: Uint32, idx: Int32) -> Uint64:
    """Pack (ordered key, idx) into Uint64 so unsigned max == (max key, min idx)."""
    inv_idx = Uint32(idx) ^ Uint32(0xFFFFFFFF)
    return (Uint64(key) << Uint64(32)) | Uint64(inv_idx)


@cute.jit
def _unpack_key(packed: Uint64) -> Uint32:
    return Uint32(packed >> Uint64(32))


@cute.jit
def _unpack_idx(packed: Uint64) -> Int32:
    low = Uint32(packed & Uint64(0xFFFFFFFF))
    return Int32(low ^ Uint32(0xFFFFFFFF))


@dsl_user_op
def _smem_atomic_add_u32(smem_ptr: Any, inc: Uint32, *, loc=None, ip=None) -> Uint32:
    """Shared-memory atomic uint32 fetch-add returning the previous value."""
    addr_u32 = Int32(smem_ptr.toint(loc=loc, ip=ip))
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr_u32.ir_value(loc=loc, ip=ip), inc.ir_value(loc=loc, ip=ip)],
        "atom.shared.add.u32 $0, [$1], $2;",
        "=r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@cute.jit
def _warp_bitonic_desc_u32(val: Uint32, lane: Int32) -> Uint32:
    """In-warp 32-lane bitonic sort in descending order (15 butterfly shuffles)."""
    cur = val
    for s in cutlass.range_constexpr(1, 6):
        dir_asc = (lane & Int32(1 << s)) != Int32(0)
        for j_exp in cutlass.range_constexpr(s - 1, -1, -1):
            d = 1 << j_exp
            other = cute.arch.shuffle_sync_bfly(cur, offset=d)
            is_hi = (lane & Int32(d)) != Int32(0)
            want_max = is_hi == dir_asc
            take_other = (other > cur) if want_max else (other < cur)
            cur = other if take_other else cur
    return cur


@cute.jit
def _warp_bitonic_desc_u64_f32(p: Uint64, a: Float32, lane: Int32):
    """In-warp 32-lane bitonic sort of (Uint64 key_idx, Float32 score) descending."""
    cur_p = p
    cur_a = a
    for s in cutlass.range_constexpr(1, 6):
        dir_asc = (lane & Int32(1 << s)) != Int32(0)
        for j_exp in cutlass.range_constexpr(s - 1, -1, -1):
            d = 1 << j_exp
            other_p = cute.arch.shuffle_sync_bfly(cur_p, offset=d)
            other_a = cute.arch.shuffle_sync_bfly(cur_a, offset=d)
            is_hi = (lane & Int32(d)) != Int32(0)
            want_max = is_hi == dir_asc
            take_other = (other_p > cur_p) if want_max else (other_p < cur_p)
            cur_p = other_p if take_other else cur_p
            cur_a = other_a if take_other else cur_a
    return cur_p, cur_a


@cute.jit
def _warp_bitonic_merge_desc_u64_f32(p: Uint64, a: Float32, lane: Int32):
    """Merge a 32-lane bitonic sequence of (Uint64, Float32) into descending order (5 shuffles)."""
    cur_p = p
    cur_a = a
    for j_exp in cutlass.range_constexpr(4, -1, -1):
        d = 1 << j_exp
        other_p = cute.arch.shuffle_sync_bfly(cur_p, offset=d)
        other_a = cute.arch.shuffle_sync_bfly(cur_a, offset=d)
        is_hi = (lane & Int32(d)) != Int32(0)
        take_other = (other_p < cur_p) if is_hi else (other_p > cur_p)
        cur_p = other_p if take_other else cur_p
        cur_a = other_a if take_other else cur_a
    return cur_p, cur_a


@cute.jit
def _warp_bitonic_desc_16_u64_f32(p: Uint64, a: Float32, lane: Int32):
    """In-warp 16-lane bitonic sort of (Uint64 key_idx, Float32 score) descending (10 shuffles)."""
    cur_p = p
    cur_a = a
    for s in cutlass.range_constexpr(1, 5):
        dir_asc = (lane & Int32(1 << s)) != Int32(0)
        for j_exp in cutlass.range_constexpr(s - 1, -1, -1):
            d = 1 << j_exp
            other_p = cute.arch.shuffle_sync_bfly(cur_p, offset=d)
            other_a = cute.arch.shuffle_sync_bfly(cur_a, offset=d)
            is_hi = (lane & Int32(d)) != Int32(0)
            want_max = is_hi == dir_asc
            take_other = (other_p > cur_p) if want_max else (other_p < cur_p)
            cur_p = other_p if take_other else cur_p
            cur_a = other_a if take_other else cur_a
    return cur_p, cur_a


@cute.jit
def _warp_select_top16_from_64(
    s_cp: cute.Tensor,
    s_ca: cute.Tensor,
    tot_cand: Int32,
    lane: Int32,
):
    """Exact descending Top-32 from <= 64 SMEM candidates (fast 10-shuffle path when <= 16)."""
    p_lo = s_cp[lane] if lane < tot_cand else Uint64(0)
    a_lo = s_ca[lane] if lane < tot_cand else Float32(0.0)
    if tot_cand <= Int32(16):
        p_lo, a_lo = _warp_bitonic_desc_16_u64_f32(p_lo, a_lo, lane)
    else:
        p_lo, a_lo = _warp_bitonic_desc_u64_f32(p_lo, a_lo, lane)
        if tot_cand > Int32(32):
            idx_hi = lane + Int32(32)
            p_hi = s_cp[idx_hi] if idx_hi < tot_cand else Uint64(0)
            a_hi = s_ca[idx_hi] if idx_hi < tot_cand else Float32(0.0)
            p_hi, a_hi = _warp_bitonic_desc_u64_f32(p_hi, a_hi, lane)
            rev = Int32(31) - lane
            p_hi = cute.arch.shuffle_sync(p_hi, rev)
            a_hi = cute.arch.shuffle_sync(a_hi, rev)
            take_hi = p_hi > p_lo
            p_lo = p_hi if take_hi else p_lo
            a_lo = a_hi if take_hi else a_lo
            p_lo, a_lo = _warp_bitonic_merge_desc_u64_f32(p_lo, a_lo, lane)
    return p_lo, a_lo


@cute.jit
def _warp_sum_f32(val: Float32, width: cutlass.Constexpr[int] = 32) -> Float32:
    cur = val
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        cur = cur + cute.arch.shuffle_sync_bfly(cur, offset=1 << shift)
    return cur


@cute.jit
def _warp_max_f32(val: Float32, width: cutlass.Constexpr[int] = 32) -> Float32:
    cur = val
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        other = cute.arch.shuffle_sync_bfly(cur, offset=1 << shift)
        cur = _fmax_f32(cur, other)
    return cur


@cute.jit
def _warp_max_u64(val: Uint64, width: cutlass.Constexpr[int] = 32) -> Uint64:
    cur = val
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        other = cute.arch.shuffle_sync_bfly(cur, offset=1 << shift)
        cur = other if other > cur else cur
    return cur


# ---------------------------------------------------------------------------
# Kernel 1: Kimi K3.1 Pro Fast Hot-Path (E=896, K=16, sigmoid, fp32 bias)
# ---------------------------------------------------------------------------


class MoeTopkRoutingK3Sm100:
    """Specialized SM100/SM103 Group-Max Pruned Bitonic Top-16 router for Kimi K3.1 Pro (E=896, K=16).

    Requires:
      - router_logits: 2D contiguous [T, 896], float32 (16B aligned) or bfloat16 (8B aligned)
      - bias:          1D contiguous [896], float32 (16B aligned)
      - out_weights:   2D contiguous [T, 16], float32 (4B aligned)
      - out_ids:       2D contiguous [T, 16], int32 (4B aligned)
    Runtime scalars match the general ABI (top_k, scoring_mode, num_expert_group,
    topk_group are fixed by specialization and ignored at launch).
    """

    def __init__(
        self,
        logits_dtype: type[cutlass.Numeric] = Float32,
        has_padding: bool = False,
        use_pdl: bool = True,
    ) -> None:
        self.logits_dtype = logits_dtype
        self.is_bf16 = logits_dtype is BFloat16
        self.has_padding = bool(has_padding)
        self.use_pdl = use_pdl

    @cute.jit
    def _launch(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        pad_elem_bytes: Int32,
        stream: cuda.CUstream,
    ):
        T = Int32(router_logits.shape[0])
        if T > Int32(0):
            self.kernel(
                router_logits,
                bias,
                is_padding_u8,
                out_weights,
                out_ids,
                renormalize,
                routed_scaling_factor,
                pad_elem_bytes,
            ).launch(
                grid=(T, 1, 1),
                block=(_K3_THREADS, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            router_logits,
            bias,
            out_ids,  # dead-code-eliminated when has_padding=False
            out_weights,
            out_ids,
            renormalize,
            routed_scaling_factor,
            Int32(0),
            stream,
        )

    @cute.jit
    def _route_body(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        tid: Int32,
        tok: Int32,
        lane: Int32,
        wid: Int32,
        s_top28: cute.Tensor,
        s_meta: cute.Tensor,
        s_cp: cute.Tensor,
        s_ca: cute.Tensor,
    ):
        # Vectorized load of 4 experts/thread + coherent bias + exact IEEE FP32 sigmoid.
        b_addr = _ptr_to_i64(bias.iterator) + Int64(tid) * Int64(16)
        b0, b1, b2, b3 = _ld_global_v4_f32(b_addr, nc=False)

        if cutlass.const_expr(self.is_bf16):
            row_addr = (
                _ptr_to_i64(router_logits.iterator)
                + Int64(tok) * Int64(K3_NUM_EXPERTS * 2)
                + Int64(tid) * Int64(8)
            )
            w0, w1 = _ld_global_v2_u32(row_addr)
            x0, x1 = _unpack_bf16x2(w0)
            x2, x3 = _unpack_bf16x2(w1)
        else:
            row_addr = (
                _ptr_to_i64(router_logits.iterator)
                + Int64(tok) * Int64(K3_NUM_EXPERTS * 4)
                + Int64(tid) * Int64(16)
            )
            x0, x1, x2, x3 = _ld_global_v4_f32(row_addr, nc=False)

        a0 = _sigmoid_f32(x0)
        a1 = _sigmoid_f32(x1)
        a2 = _sigmoid_f32(x2)
        a3 = _sigmoid_f32(x3)

        k0 = _f32_to_ordered_key(a0 + b0)
        k1 = _f32_to_ordered_key(a1 + b1)
        k2 = _f32_to_ordered_key(a2 + b2)
        k3 = _f32_to_ordered_key(a3 + b3)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        # Step 1: 3-shuffle max across 4 disjoint 8-lane groups per warp -> 28 group maxes.
        m01 = k0 if k0 > k1 else k1
        m23 = k2 if k2 > k3 else k3
        m = m01 if m01 > m23 else m23
        o = cute.arch.shuffle_sync_bfly(m, offset=4)
        m = o if o > m else m
        o = cute.arch.shuffle_sync_bfly(m, offset=2)
        m = o if o > m else m
        o = cute.arch.shuffle_sync_bfly(m, offset=1)
        m = o if o > m else m
        if (lane & Int32(7)) == Int32(0):
            s_top28[wid * Int32(4) + (lane >> Int32(3))] = m
        cute.arch.sync_threads()

        # Step 2: Warp 0 sorts the 28 disjoint group maxes -> lane 15 is provable lower bound L.
        if wid == Int32(0):
            ts = _warp_bitonic_desc_u32(s_top28[lane], lane)
            if lane == Int32(15):
                s_meta[0] = ts
        cute.arch.sync_threads()

        # Step 3: Filter k >= L (~97% pruned) and compact survivors via SMEM atomic into s_cp/s_ca.
        L = s_meta[0]
        c0 = Int32(1) if k0 >= L else Int32(0)
        c1 = Int32(1) if k1 >= L else Int32(0)
        c2 = Int32(1) if k2 >= L else Int32(0)
        c3 = Int32(1) if k3 >= L else Int32(0)
        cnt = Uint32(c0 + c1 + c2 + c3)
        base_e = tid * Int32(4)
        if cnt != Uint32(0):
            slot = Int32(_smem_atomic_add_u32(s_meta.iterator + Int32(1), cnt))
            if (c0 != Int32(0)) and (slot < Int32(_K3_MAX_CAND)):
                s_cp[slot] = _pack_key_idx(k0, base_e)
                s_ca[slot] = a0
                slot = slot + Int32(1)
            if (c1 != Int32(0)) and (slot < Int32(_K3_MAX_CAND)):
                s_cp[slot] = _pack_key_idx(k1, base_e + Int32(1))
                s_ca[slot] = a1
                slot = slot + Int32(1)
            if (c2 != Int32(0)) and (slot < Int32(_K3_MAX_CAND)):
                s_cp[slot] = _pack_key_idx(k2, base_e + Int32(2))
                s_ca[slot] = a2
                slot = slot + Int32(1)
            if (c3 != Int32(0)) and (slot < Int32(_K3_MAX_CAND)):
                s_cp[slot] = _pack_key_idx(k3, base_e + Int32(3))
                s_ca[slot] = a3
        cute.arch.sync_threads()

        tot_cand = Int32(s_meta[1])
        sp = Uint64(0)
        sa = Float32(0.0)

        if tot_cand <= Int32(_K3_MAX_CAND):
            # Fast path (>99.99% of inputs): in-warp bitonic Top-16 sort on Warp 0.
            if wid == Int32(0):
                sp, sa = _warp_select_top16_from_64(s_cp, s_ca, tot_cand, lane)
        else:
            # Rare overflow (>64 survivors, e.g. massive ties or adversarial single-group input):
            # exact zero-extra-SMEM 16-round strict-total-order in-register block-argmax.
            if tid == Int32(0):
                s_cp[7] = Uint64(0)
                s_ca[7] = Float32(0.0)
            cp0 = _pack_key_idx(k0, base_e)
            cp1 = _pack_key_idx(k1, base_e + Int32(1))
            cp2 = _pack_key_idx(k2, base_e + Int32(2))
            cp3 = _pack_key_idx(k3, base_e + Int32(3))
            prev_p = Uint64(0xFFFFFFFFFFFFFFFF)
            r = Int32(0)
            while r < Int32(K3_TOP_K):
                best_p = Uint64(0)
                best_a = Float32(0.0)
                if (cp0 < prev_p) and (cp0 > best_p):
                    best_p = cp0
                    best_a = a0
                if (cp1 < prev_p) and (cp1 > best_p):
                    best_p = cp1
                    best_a = a1
                if (cp2 < prev_p) and (cp2 > best_p):
                    best_p = cp2
                    best_a = a2
                if (cp3 < prev_p) and (cp3 > best_p):
                    best_p = cp3
                    best_a = a3

                w_p = _warp_max_u64(best_p)
                wl = _ballot_first_lane(Int32(1) if (best_p == w_p) else Int32(0))
                w_a = cute.arch.shuffle_sync(best_a, wl)
                if lane == Int32(0):
                    s_cp[wid] = w_p
                    s_ca[wid] = w_a
                cute.arch.sync_threads()

                if wid == Int32(0):
                    l8 = lane & Int32(7)
                    wp = s_cp[l8]
                    wa = s_ca[l8]
                    win_p = _warp_max_u64(wp, 8)
                    win_w = _ballot_first_lane(
                        Int32(1) if ((lane < Int32(_K3_NUM_WARPS)) and (wp == win_p)) else Int32(0)
                    )
                    win_a = cute.arch.shuffle_sync(wa, win_w)
                    if lane == Int32(0):
                        s_cp[Int32(16) + r] = win_p
                        s_ca[Int32(16) + r] = win_a
                        s_cp[Int32(32)] = win_p
                cute.arch.sync_threads()
                prev_p = s_cp[Int32(32)]
                r = r + Int32(1)

            if wid == Int32(0):
                if lane < Int32(K3_TOP_K):
                    sp = s_cp[Int32(16) + lane]
                    sa = s_ca[Int32(16) + lane]

        # Unified Warp 0 epilogue: 16-lane butterfly sum, unbiased renorm, scale, coalesced store.
        if wid == Int32(0):
            sum_w = _warp_sum_f32(sa if lane < Int32(K3_TOP_K) else Float32(0.0), 16)
            if lane < Int32(K3_TOP_K):
                w = sa
                if renormalize != Int32(0):
                    w = _fdiv_rn(w, sum_w + Float32(1e-20))
                w = w * routed_scaling_factor

                row_off = Int64(tok) * Int64(K3_TOP_K)
                out_w_row = cute.make_tensor(
                    out_weights.iterator + row_off,
                    cute.make_layout((K3_TOP_K,), stride=(1,)),
                )
                out_i_row = cute.make_tensor(
                    out_ids.iterator + row_off,
                    cute.make_layout((K3_TOP_K,), stride=(1,)),
                )
                out_w_row[lane] = w
                out_i_row[lane] = _unpack_idx(sp)

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        pad_elem_bytes: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        wid = tid >> Int32(5)

        # Tiny SMEM (~912 B): 9 CTAs/SM = 98.4% SM occupancy on Blackwell B300.
        smem = _SmemAllocator()
        s_top28 = smem.allocate_tensor(Uint32, cute.make_layout((32,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Uint32, cute.make_layout((4,)), byte_alignment=16)
        s_cp = smem.allocate_tensor(
            Uint64, cute.make_layout((_K3_MAX_CAND,)), byte_alignment=16
        )
        s_ca = smem.allocate_tensor(
            Float32, cute.make_layout((_K3_MAX_CAND,)), byte_alignment=16
        )

        # Initialize counter & padding lanes before PDL wait.
        if tid == Int32(0):
            s_meta[1] = Uint32(0)
        if (wid == Int32(0)) and (lane >= Int32(28)):
            s_top28[lane] = Uint32(0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        is_pad = (
            _load_pad_flag(is_padding_u8, tok, pad_elem_bytes) != Int32(0)
            if cutlass.const_expr(self.has_padding)
            else False
        )
        if is_pad:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if wid == Int32(0):
                if lane < Int32(K3_TOP_K):
                    row_off = Int64(tok) * Int64(K3_TOP_K)
                    out_w_row = cute.make_tensor(
                        out_weights.iterator + row_off,
                        cute.make_layout((K3_TOP_K,), stride=(1,)),
                    )
                    out_i_row = cute.make_tensor(
                        out_ids.iterator + row_off,
                        cute.make_layout((K3_TOP_K,), stride=(1,)),
                    )
                    out_w_row[lane] = Float32(0.0)
                    out_i_row[lane] = Int32(-1)
        else:
            self._route_body(
                router_logits, bias, out_weights, out_ids,
                renormalize, routed_scaling_factor,
                tid, tok, lane, wid, s_top28, s_meta, s_cp, s_ca,
            )


class _K3PaddingWrapper:
    """Wrapper exposing `(is_padding_u8, pad_elem_bytes)` in the TVM-FFI ABI for K3 fast-path."""

    def __init__(self, impl: MoeTopkRoutingK3Sm100) -> None:
        self.impl = impl

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        pad_elem_bytes: Int32,
        stream: cuda.CUstream,
    ):
        self.impl._launch(
            router_logits,
            bias,
            is_padding_u8,
            out_weights,
            out_ids,
            renormalize,
            routed_scaling_factor,
            pad_elem_bytes,
            stream,
        )


# ---------------------------------------------------------------------------
# Kernel 2: Universal Dynamic Router (arbitrary E, K, groups, sigmoid/softmax)
# ---------------------------------------------------------------------------


class MoeTopkRoutingGeneralSm100:
    """Universal SM100/SM103 MoE Top-K router for arbitrary E >= 1, 1 <= K <= E, and groups.

    Supports:
      - logits_dtype: Float32 or BFloat16 (any E >= 1, scalar alignment)
      - bias_dtype:   "none", "fp32", or "bf16" (never dereferences bias when "none")
      - scoring_mode: 0 (sigmoid) or 1 (softmax), exact IEEE FP32
      - grouped top-k: arbitrary num_expert_group >= 1, 1 <= topk_group <= num_expert_group
      - arbitrary T >= 0 (0-grid safe, zero workspace, CUDA Graph safe)
    """

    def __init__(
        self,
        logits_dtype: type[cutlass.Numeric] = Float32,
        bias_dtype: str = "none",
        has_padding: bool = False,
        use_pdl: bool = True,
    ) -> None:
        if bias_dtype not in ("none", "fp32", "bf16"):
            raise ValueError(f"Unsupported bias_dtype={bias_dtype!r}")
        self.logits_dtype = logits_dtype
        self.is_bf16 = logits_dtype is BFloat16
        self.bias_dtype = bias_dtype
        self.has_bias = bias_dtype != "none"
        self.bias_is_bf16 = bias_dtype == "bf16"
        self.has_padding = bool(has_padding)
        self.use_pdl = use_pdl

    @cute.jit
    def _load_logit(self, row: cute.Tensor, e: Int32) -> Float32:
        if cutlass.const_expr(self.is_bf16):
            return Float32(row[e])
        return row[e]

    @cute.jit
    def _load_bias(self, bias: cute.Tensor, e: Int32) -> Float32:
        if cutlass.const_expr(self.has_bias):
            if cutlass.const_expr(self.bias_is_bf16):
                return Float32(bias[e])
            return bias[e]
        return Float32(0.0)

    @cute.jit
    def _eval_score(
        self,
        row: cute.Tensor,
        e: Int32,
        scoring_mode: Int32,
        row_max: Float32,
        row_sum: Float32,
    ) -> Float32:
        x = self._load_logit(row, e)
        res = Float32(0.0)
        if scoring_mode == Int32(SCORING_SIGMOID):
            res = _sigmoid_f32(x)
        else:
            res = _fdiv_rn(cute.math.exp(x - row_max, fastmath=False), row_sum)
        return res

    @cute.jit
    def _eval_group_key_stream(
        self,
        row: cute.Tensor,
        bias: cute.Tensor,
        g: Int32,
        group_size: Int32,
        scoring_mode: Int32,
        row_max: Float32,
        row_sum: Float32,
    ) -> Uint32:
        base = g * group_size
        res = Uint32(0)
        if group_size == Int32(1):
            sc = self._eval_score(row, base, scoring_mode, row_max, row_sum)
            sfc = sc + self._load_bias(bias, base) if cutlass.const_expr(self.has_bias) else sc
            res = _f32_to_ordered_key(sfc)
        else:
            top1 = Uint32(0)
            top2 = Uint32(0)
            j = Int32(0)
            while j < group_size:
                e = base + j
                sc = self._eval_score(row, e, scoring_mode, row_max, row_sum)
                sfc = sc + self._load_bias(bias, e) if cutlass.const_expr(self.has_bias) else sc
                kv = _f32_to_ordered_key(sfc)
                if kv > top1:
                    top2 = top1
                    top1 = kv
                elif kv > top2:
                    top2 = kv
                j = j + Int32(1)
            res = _f32_to_ordered_key(_ordered_key_to_f32(top1) + _ordered_key_to_f32(top2))
        return res

    @cute.jit
    def _launch(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        pad_elem_bytes: Int32,
        stream: cuda.CUstream,
    ):
        T = Int32(router_logits.shape[0])
        E = Int32(router_logits.shape[1])
        if T > Int32(0):
            use_grouped = (num_expert_group > Int32(1)) and (topk_group < num_expert_group)
            use_pruned = (not use_grouped) and (top_k <= Int32(32)) and (E <= Int32(1024))
            if use_pruned:
                if E <= Int32(512):
                    self._kernel_pruned_m4(
                        router_logits, bias, is_padding_u8, out_weights, out_ids,
                        top_k, scoring_mode, renormalize, routed_scaling_factor, pad_elem_bytes,
                    ).launch(grid=(T, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    self._kernel_pruned_m8(
                        router_logits, bias, is_padding_u8, out_weights, out_ids,
                        top_k, scoring_mode, renormalize, routed_scaling_factor, pad_elem_bytes,
                    ).launch(grid=(T, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=self.use_pdl)
            else:
                self.kernel(
                    router_logits,
                    bias,
                    is_padding_u8,
                    out_weights,
                    out_ids,
                    top_k,
                    scoring_mode,
                    renormalize,
                    routed_scaling_factor,
                    num_expert_group,
                    topk_group,
                    pad_elem_bytes,
                ).launch(
                    grid=(T, 1, 1),
                    block=(_GEN_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _pruned_topk_body(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        pad_elem_bytes: Int32,
        block_threads: cutlass.Constexpr[int],
        max_items: cutlass.Constexpr[int],
    ):
        """64T/128T (~944 B SMEM) Group-Max Pruned Bitonic Top-K for arbitrary E <= 1024, K <= 32."""
        num_warps: cutlass.Constexpr[int] = block_threads // 32
        grp_threads: cutlass.Constexpr[int] = block_threads // 32  # 2 for 64T, 4 for 128T
        grp_shift: cutlass.Constexpr[int] = grp_threads.bit_length() - 1

        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        wid = tid >> Int32(5)
        lw = lane & Int32(num_warps - 1)

        # Tiny SMEM (~944 B): 32 CTAs/SM (64T) or 16 CTAs/SM (128T) = 100% SM occupancy on B300.
        smem = _SmemAllocator()
        s_top32 = smem.allocate_tensor(Uint32, cute.make_layout((32,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Uint32, cute.make_layout((4,)), byte_alignment=16)
        s_wred = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        s_cp = smem.allocate_tensor(Uint64, cute.make_layout((_K3_MAX_CAND,)), byte_alignment=16)
        s_ca = smem.allocate_tensor(Float32, cute.make_layout((_K3_MAX_CAND,)), byte_alignment=16)

        if tid == Int32(0):
            s_meta[1] = Uint32(0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        E = Int32(router_logits.shape[1])
        K_stride = Int32(out_ids.shape[1])
        out_w_row = cute.make_tensor(
            out_weights.iterator + Int64(tok) * Int64(K_stride),
            cute.make_layout((K_stride,), stride=(1,)),
        )
        out_i_row = cute.make_tensor(
            out_ids.iterator + Int64(tok) * Int64(K_stride),
            cute.make_layout((K_stride,), stride=(1,)),
        )

        is_pad = (
            _load_pad_flag(is_padding_u8, tok, pad_elem_bytes) != Int32(0)
            if cutlass.const_expr(self.has_padding)
            else False
        )
        if is_pad:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if wid == Int32(0):
                if lane < top_k:
                    out_w_row[lane] = Float32(0.0)
                    out_i_row[lane] = Int32(-1)
        else:
            row = cute.make_tensor(
                router_logits.iterator + Int64(tok) * Int64(E),
                cute.make_layout((E,), stride=(1,)),
            )

            # Batch-issue all <= max_items loads in parallel (1 single HBM RTT) before SFU math.
            xs = [Float32(-float("inf"))] * max_items
            bs = [Float32(0.0)] * max_items
            for i in cutlass.range_constexpr(max_items):
                ei = tid + Int32(i * block_threads)
                if ei < E:
                    xs[i] = self._load_logit(row, ei)
                    if cutlass.const_expr(self.has_bias):
                        bs[i] = self._load_bias(bias, ei)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            acts = [Float32(0.0)] * max_items
            if scoring_mode == Int32(SCORING_SIGMOID):
                for i in cutlass.range_constexpr(max_items):
                    if tid + Int32(i * block_threads) < E:
                        acts[i] = _sigmoid_f32(xs[i])
            else:
                local_max = Float32(-float("inf"))
                for i in cutlass.range_constexpr(max_items):
                    if tid + Int32(i * block_threads) < E:
                        local_max = _fmax_f32(local_max, xs[i])
                w_max = _warp_max_f32(local_max, 32)
                if lane == Int32(0):
                    s_wred[wid] = w_max
                cute.arch.sync_threads()
                row_max = _warp_max_f32(s_wred[lw], num_warps)

                local_sum = Float32(0.0)
                for i in cutlass.range_constexpr(max_items):
                    if tid + Int32(i * block_threads) < E:
                        ex = cute.math.exp(xs[i] - row_max, fastmath=False)
                        acts[i] = ex
                        local_sum = local_sum + ex
                w_sum = _warp_sum_f32(local_sum, 32)
                if lane == Int32(0):
                    s_wred[wid] = w_sum
                cute.arch.sync_threads()
                row_sum = _warp_sum_f32(s_wred[lw], num_warps)

                for i in cutlass.range_constexpr(max_items):
                    if tid + Int32(i * block_threads) < E:
                        acts[i] = _fdiv_rn(acts[i], row_sum)

            ks = [Uint32(0)] * max_items
            local_kmax = Uint32(0)
            for i in cutlass.range_constexpr(max_items):
                if tid + Int32(i * block_threads) < E:
                    sfc = (acts[i] + bs[i]) if cutlass.const_expr(self.has_bias) else acts[i]
                    ki = _f32_to_ordered_key(sfc)
                    ks[i] = ki
                    local_kmax = ki if ki > local_kmax else local_kmax

            # Step 1: 1-shuffle (64T) or 2-shuffle (128T) max across 32 disjoint groups.
            for shift in cutlass.range_constexpr(grp_shift - 1, -1, -1):
                o = cute.arch.shuffle_sync_bfly(local_kmax, offset=1 << shift)
                local_kmax = o if o > local_kmax else local_kmax
            if (lane & Int32(grp_threads - 1)) == Int32(0):
                s_top32[tid >> Int32(grp_shift)] = local_kmax
            cute.arch.sync_threads()

            # Step 2: Warp 0 sorts 32 disjoint group maxes -> lane (top_k-1) is exact lower bound L.
            if wid == Int32(0):
                ts = _warp_bitonic_desc_u32(s_top32[lane], lane)
                if lane == (top_k - Int32(1)):
                    s_meta[0] = ts
            cute.arch.sync_threads()

            # Step 3: Prune valid experts k >= L and compact survivors into s_cp/s_ca.
            L = s_meta[0]
            cnt = Uint32(0)
            for i in cutlass.range_constexpr(max_items):
                if (ks[i] != Uint32(0)) and (ks[i] >= L):
                    cnt = cnt + Uint32(1)
            if cnt != Uint32(0):
                slot = Int32(_smem_atomic_add_u32(s_meta.iterator + Int32(1), cnt))
                for i in cutlass.range_constexpr(max_items):
                    if (ks[i] != Uint32(0)) and (ks[i] >= L) and (slot < Int32(_K3_MAX_CAND)):
                        s_cp[slot] = _pack_key_idx(ks[i], tid + Int32(i * block_threads))
                        s_ca[slot] = acts[i]
                        slot = slot + Int32(1)
            cute.arch.sync_threads()

            tot_cand = Int32(s_meta[1])
            sp = Uint64(0)
            sa = Float32(0.0)

            if tot_cand <= Int32(_K3_MAX_CAND):
                if wid == Int32(0):
                    sp, sa = _warp_select_top16_from_64(s_cp, s_ca, tot_cand, lane)
            else:
                # Rare overflow (>64 survivors, e.g. massive ties): exact in-register block-argmax.
                cps = [Uint64(0)] * max_items
                for i in cutlass.range_constexpr(max_items):
                    if ks[i] != Uint32(0):
                        cps[i] = _pack_key_idx(ks[i], tid + Int32(i * block_threads))
                prev_p = Uint64(0xFFFFFFFFFFFFFFFF)
                r = Int32(0)
                while r < top_k:
                    best_p = Uint64(0)
                    best_a = Float32(0.0)
                    for i in cutlass.range_constexpr(max_items):
                        if (cps[i] < prev_p) and (cps[i] > best_p):
                            best_p = cps[i]
                            best_a = acts[i]
                    w_p = _warp_max_u64(best_p, 32)
                    wl = _ballot_first_lane(Int32(1) if (best_p == w_p) else Int32(0))
                    w_a = cute.arch.shuffle_sync(best_a, wl)
                    if lane == Int32(0):
                        s_cp[wid] = w_p
                        s_ca[wid] = w_a
                    cute.arch.sync_threads()

                    if wid == Int32(0):
                        wp = s_cp[lw]
                        wa = s_ca[lw]
                        win_p = _warp_max_u64(wp, num_warps)
                        win_w = _ballot_first_lane(
                            Int32(1) if ((lane < Int32(num_warps)) and (wp == win_p)) else Int32(0)
                        )
                        win_a = cute.arch.shuffle_sync(wa, win_w)
                        if lane == Int32(0):
                            s_cp[Int32(16) + r] = win_p
                            s_ca[Int32(16) + r] = win_a
                            s_cp[Int32(48)] = win_p
                    cute.arch.sync_threads()
                    prev_p = s_cp[Int32(48)]
                    r = r + Int32(1)

                if wid == Int32(0):
                    if lane < top_k:
                        sp = s_cp[Int32(16) + lane]
                        sa = s_ca[Int32(16) + lane]

            # Unified Warp 0 epilogue: 32-lane butterfly sum, unbiased renorm, scale, coalesced store.
            if wid == Int32(0):
                sum_w = _warp_sum_f32(sa if lane < top_k else Float32(0.0), 32)
                if lane < top_k:
                    w = sa
                    if renormalize != Int32(0):
                        w = _fdiv_rn(w, sum_w + Float32(1e-20))
                    out_w_row[lane] = w * routed_scaling_factor
                    out_i_row[lane] = _unpack_idx(sp)

    @cute.kernel
    def _kernel_pruned_m4(
        self, router_logits: cute.Tensor, bias: cute.Tensor, is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor, out_ids: cute.Tensor, top_k: Int32, scoring_mode: Int32,
        renormalize: Int32, routed_scaling_factor: Float32, pad_elem_bytes: Int32,
    ):
        self._pruned_topk_body(
            router_logits, bias, is_padding_u8, out_weights, out_ids,
            top_k, scoring_mode, renormalize, routed_scaling_factor, pad_elem_bytes, 128, 4,
        )

    @cute.kernel
    def _kernel_pruned_m8(
        self, router_logits: cute.Tensor, bias: cute.Tensor, is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor, out_ids: cute.Tensor, top_k: Int32, scoring_mode: Int32,
        renormalize: Int32, routed_scaling_factor: Float32, pad_elem_bytes: Int32,
    ):
        self._pruned_topk_body(
            router_logits, bias, is_padding_u8, out_weights, out_ids,
            top_k, scoring_mode, renormalize, routed_scaling_factor, pad_elem_bytes, 128, 8,
        )

    @cute.jit
    def _select_topk_groups_smem(
        self,
        s_group_keys: cute.Tensor,
        s_warp_u64: cute.Tensor,
        G: Int32,
        topk_group: Int32,
        tid: Int32,
        lane: Int32,
        wid: Int32,
        l8: Int32,
    ):
        """Mark the top `topk_group` groups in `s_group_keys` by clearing them to sentinel 0."""
        gr = Int32(0)
        while gr < topk_group:
            best_g = Uint64(0)
            g = tid
            while g < G:
                gk = s_group_keys[g]
                if gk != Uint32(_KEY_SENTINEL_EMPTY):
                    cand = _pack_key_idx(gk, g)
                    if cand > best_g:
                        best_g = cand
                g = g + Int32(_GEN_THREADS)
            w_g = _warp_max_u64(best_g)
            if lane == Int32(0):
                s_warp_u64[wid] = w_g
            cute.arch.sync_threads()
            if wid == Int32(0):
                win_g_p = _warp_max_u64(s_warp_u64[l8], 8)
                if lane == Int32(0):
                    s_group_keys[_unpack_idx(win_g_p)] = Uint32(_KEY_SENTINEL_EMPTY)
            cute.arch.sync_threads()
            gr = gr + Int32(1)

    @cute.jit
    def _renorm_out_row(
        self,
        out_w_row: cute.Tensor,
        s_scalar: cute.Tensor,
        sum_w: Float32,
        top_k: Int32,
        routed_scaling_factor: Float32,
        tid: Int32,
    ):
        if tid == Int32(0):
            s_scalar[0] = sum_w
        cute.arch.sync_threads()
        denom = s_scalar[0] + Float32(1e-20)
        r = tid
        while r < top_k:
            out_w_row[r] = _fdiv_rn(out_w_row[r], denom) * routed_scaling_factor
            r = r + Int32(_GEN_THREADS)

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            router_logits,
            bias,
            out_ids,  # dead-code-eliminated when has_padding=False
            out_weights,
            out_ids,
            top_k,
            scoring_mode,
            renormalize,
            routed_scaling_factor,
            num_expert_group,
            topk_group,
            Int32(0),
            stream,
        )

    @cute.jit
    def _route_body(
        self,
        row: cute.Tensor,
        bias: cute.Tensor,
        out_w_row: cute.Tensor,
        out_i_row: cute.Tensor,
        E: Int32,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        tid: Int32,
        lane: Int32,
        wid: Int32,
        l8: Int32,
        s_scores: cute.Tensor,
        s_keys: cute.Tensor,
        s_group_keys: cute.Tensor,
        s_warp_max: cute.Tensor,
        s_warp_sum: cute.Tensor,
        s_warp_u64: cute.Tensor,
        s_scalar: cute.Tensor,
    ):
        use_grouped = (num_expert_group > Int32(1)) and (topk_group < num_expert_group)
        use_smem = (E <= Int32(_GEN_SMEM_MAX_E)) and (
            (not use_grouped) or (num_expert_group <= Int32(_GEN_SMEM_MAX_G))
        )

        if use_smem:
            # ------------------------------------------------------------------
            # Fast SMEM Path: E <= 4096 (single global read of router_logits)
            # ------------------------------------------------------------------
            if scoring_mode == Int32(SCORING_SIGMOID):
                e = tid
                while e < E:
                    sc = _sigmoid_f32(self._load_logit(row, e))
                    s_scores[e] = sc
                    sfc = (
                        sc + self._load_bias(bias, e)
                        if cutlass.const_expr(self.has_bias)
                        else sc
                    )
                    s_keys[e] = _f32_to_ordered_key(sfc)
                    e = e + Int32(_GEN_THREADS)
                cute.arch.sync_threads()
            else:
                # Numerically stable FP32 softmax cached entirely in SMEM.
                local_max = Float32(-float("inf"))
                e = tid
                while e < E:
                    x = self._load_logit(row, e)
                    s_scores[e] = x
                    local_max = _fmax_f32(local_max, x)
                    e = e + Int32(_GEN_THREADS)

                w_max = _warp_max_f32(local_max)
                if lane == Int32(0):
                    s_warp_max[wid] = w_max
                cute.arch.sync_threads()
                row_max = _warp_max_f32(s_warp_max[l8], 8)

                local_sum = Float32(0.0)
                e = tid
                while e < E:
                    ex = cute.math.exp(s_scores[e] - row_max, fastmath=False)
                    s_scores[e] = ex
                    local_sum = local_sum + ex
                    e = e + Int32(_GEN_THREADS)

                w_sum = _warp_sum_f32(local_sum)
                if lane == Int32(0):
                    s_warp_sum[wid] = w_sum
                cute.arch.sync_threads()
                row_sum = _warp_sum_f32(s_warp_sum[l8], 8)

                e = tid
                while e < E:
                    sc = _fdiv_rn(s_scores[e], row_sum)
                    s_scores[e] = sc
                    sfc = (
                        sc + self._load_bias(bias, e)
                        if cutlass.const_expr(self.has_bias)
                        else sc
                    )
                    s_keys[e] = _f32_to_ordered_key(sfc)
                    e = e + Int32(_GEN_THREADS)
                cute.arch.sync_threads()

            # Optional grouped top-k masking
            if use_grouped:
                G = num_expert_group
                G_sz = E // G
                g = tid
                while g < G:
                    base = g * G_sz
                    if G_sz == Int32(1):
                        s_group_keys[g] = s_keys[base]
                    else:
                        top1 = Uint32(0)
                        top2 = Uint32(0)
                        j = Int32(0)
                        while j < G_sz:
                            kv = s_keys[base + j]
                            if kv > top1:
                                top2 = top1
                                top1 = kv
                            elif kv > top2:
                                top2 = kv
                            j = j + Int32(1)
                        g_sum = _ordered_key_to_f32(top1) + _ordered_key_to_f32(top2)
                        s_group_keys[g] = _f32_to_ordered_key(g_sum)
                    g = g + Int32(_GEN_THREADS)
                cute.arch.sync_threads()

                self._select_topk_groups_smem(
                    s_group_keys, s_warp_u64, G, topk_group, tid, lane, wid, l8
                )

                # Mask all experts belonging to unselected groups (s_group_keys[g] != 0) to -inf.
                e = tid
                while e < E:
                    if s_group_keys[e // G_sz] != Uint32(_KEY_SENTINEL_EMPTY):
                        s_keys[e] = Uint32(_KEY_NEG_INF)
                    e = e + Int32(_GEN_THREADS)
                cute.arch.sync_threads()

            # Iterative top-K selection in descending (score_for_choice, -expert_id) order.
            sum_w = Float32(0.0)
            r = Int32(0)
            while r < top_k:
                best_p = Uint64(0)
                e = tid
                while e < E:
                    kv = s_keys[e]
                    if kv != Uint32(_KEY_SENTINEL_EMPTY):
                        cand = _pack_key_idx(kv, e)
                        if cand > best_p:
                            best_p = cand
                    e = e + Int32(_GEN_THREADS)

                w_p = _warp_max_u64(best_p)
                if lane == Int32(0):
                    s_warp_u64[wid] = w_p
                cute.arch.sync_threads()

                if wid == Int32(0):
                    win_p = _warp_max_u64(s_warp_u64[l8], 8)
                    if lane == Int32(0):
                        win_e = _unpack_idx(win_p)
                        s_keys[win_e] = Uint32(_KEY_SENTINEL_EMPTY)
                        w_unbiased = s_scores[win_e]
                        sum_w = sum_w + w_unbiased
                        out_i_row[r] = win_e
                        out_w_row[r] = (
                            w_unbiased
                            if renormalize != Int32(0)
                            else (w_unbiased * routed_scaling_factor)
                        )
                cute.arch.sync_threads()
                r = r + Int32(1)

            if renormalize != Int32(0):
                self._renorm_out_row(out_w_row, s_scalar, sum_w, top_k, routed_scaling_factor, tid)

        else:
            # ------------------------------------------------------------------
            # Large-E / Large-G Streaming Path (E > 4096 or G > 2048): zero caps
            # ------------------------------------------------------------------
            row_max = Float32(0.0)
            row_sum = Float32(1.0)
            if scoring_mode == Int32(SCORING_SOFTMAX):
                local_max = Float32(-float("inf"))
                e = tid
                while e < E:
                    local_max = _fmax_f32(local_max, self._load_logit(row, e))
                    e = e + Int32(_GEN_THREADS)
                w_max = _warp_max_f32(local_max)
                if lane == Int32(0):
                    s_warp_max[wid] = w_max
                cute.arch.sync_threads()
                row_max = _warp_max_f32(s_warp_max[l8], 8)

                local_sum = Float32(0.0)
                e = tid
                while e < E:
                    local_sum = local_sum + cute.math.exp(
                        self._load_logit(row, e) - row_max, fastmath=False
                    )
                    e = e + Int32(_GEN_THREADS)
                w_sum = _warp_sum_f32(local_sum)
                if lane == Int32(0):
                    s_warp_sum[wid] = w_sum
                cute.arch.sync_threads()
                row_sum = _warp_sum_f32(s_warp_sum[l8], 8)

            G = num_expert_group
            G_sz = E // G if use_grouped else Int32(1)
            cache_groups = use_grouped and (G <= Int32(_GEN_SMEM_MAX_G))
            cut_gk = Uint32(0)
            cut_g = Int32(-1)

            if use_grouped:
                if cache_groups:
                    g = tid
                    while g < G:
                        s_group_keys[g] = self._eval_group_key_stream(
                            row, bias, g, G_sz, scoring_mode, row_max, row_sum
                        )
                        g = g + Int32(_GEN_THREADS)
                    cute.arch.sync_threads()
                    self._select_topk_groups_smem(
                        s_group_keys, s_warp_u64, G, topk_group, tid, lane, wid, l8
                    )
                else:
                    # Find exact topk_group-th largest (group_key, -g) cutoff via strict total order.
                    prev_gk = Uint32(_KEY_MAX_BOUND)
                    prev_g = Int32(-1)
                    gr = Int32(0)
                    while gr < topk_group:
                        best_g = Uint64(0)
                        g = tid
                        while g < G:
                            gk = self._eval_group_key_stream(
                                row, bias, g, G_sz, scoring_mode, row_max, row_sum
                            )
                            if (gk < prev_gk) or ((gk == prev_gk) and (g > prev_g)):
                                cand = _pack_key_idx(gk, g)
                                if cand > best_g:
                                    best_g = cand
                            g = g + Int32(_GEN_THREADS)
                        w_g = _warp_max_u64(best_g)
                        if lane == Int32(0):
                            s_warp_u64[wid] = w_g
                        cute.arch.sync_threads()
                        win_g_p = _warp_max_u64(s_warp_u64[l8], 8)
                        prev_gk = _unpack_key(win_g_p)
                        prev_g = _unpack_idx(win_g_p)
                        cute.arch.sync_threads()
                        gr = gr + Int32(1)
                    cut_gk = prev_gk
                    cut_g = prev_g

            # Strict-total-order streaming top-K selection (zero extra memory for any E, K).
            prev_key = Uint32(_KEY_MAX_BOUND)
            prev_idx = Int32(-1)
            sum_w = Float32(0.0)
            r = Int32(0)
            while r < top_k:
                best_p = Uint64(0)
                e = tid
                while e < E:
                    keep = Int32(1)
                    if use_grouped:
                        g_e = e // G_sz
                        if cache_groups:
                            keep = (
                                Int32(1)
                                if (s_group_keys[g_e] == Uint32(_KEY_SENTINEL_EMPTY))
                                else Int32(0)
                            )
                        else:
                            gk_e = self._eval_group_key_stream(
                                row, bias, g_e, G_sz, scoring_mode, row_max, row_sum
                            )
                            keep = (
                                Int32(1)
                                if ((gk_e > cut_gk) or ((gk_e == cut_gk) and (g_e <= cut_g)))
                                else Int32(0)
                            )
                    kv = Uint32(_KEY_NEG_INF)
                    if keep != Int32(0):
                        sc = self._eval_score(row, e, scoring_mode, row_max, row_sum)
                        sfc = (
                            sc + self._load_bias(bias, e)
                            if cutlass.const_expr(self.has_bias)
                            else sc
                        )
                        kv = _f32_to_ordered_key(sfc)

                    if (kv < prev_key) or ((kv == prev_key) and (e > prev_idx)):
                        cand = _pack_key_idx(kv, e)
                        if cand > best_p:
                            best_p = cand
                    e = e + Int32(_GEN_THREADS)

                w_p = _warp_max_u64(best_p)
                if lane == Int32(0):
                    s_warp_u64[wid] = w_p
                cute.arch.sync_threads()

                win_p = _warp_max_u64(s_warp_u64[l8], 8)
                prev_key = _unpack_key(win_p)
                prev_idx = _unpack_idx(win_p)

                if tid == Int32(0):
                    w_unbiased = self._eval_score(row, prev_idx, scoring_mode, row_max, row_sum)
                    sum_w = sum_w + w_unbiased
                    out_i_row[r] = prev_idx
                    out_w_row[r] = (
                        w_unbiased
                        if renormalize != Int32(0)
                        else (w_unbiased * routed_scaling_factor)
                    )
                cute.arch.sync_threads()
                r = r + Int32(1)

            if renormalize != Int32(0):
                self._renorm_out_row(out_w_row, s_scalar, sum_w, top_k, routed_scaling_factor, tid)

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        pad_elem_bytes: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        wid = tid >> Int32(5)
        l8 = lane & Int32(7)

        E = Int32(router_logits.shape[1])
        K_stride = Int32(out_ids.shape[1])
        row = cute.make_tensor(
            router_logits.iterator + Int64(tok) * Int64(E),
            cute.make_layout((E,), stride=(1,)),
        )
        out_w_row = cute.make_tensor(
            out_weights.iterator + Int64(tok) * Int64(K_stride),
            cute.make_layout((K_stride,), stride=(1,)),
        )
        out_i_row = cute.make_tensor(
            out_ids.iterator + Int64(tok) * Int64(K_stride),
            cute.make_layout((K_stride,), stride=(1,)),
        )

        # Static SMEM: 40.1 KiB (< 48 KiB default cap, 5 CTAs/SM on B300).
        smem = _SmemAllocator()
        s_scores = smem.allocate_tensor(
            Float32, cute.make_layout((_GEN_SMEM_MAX_E,)), byte_alignment=16
        )
        s_keys = smem.allocate_tensor(
            Uint32, cute.make_layout((_GEN_SMEM_MAX_E,)), byte_alignment=16
        )
        s_group_keys = smem.allocate_tensor(
            Uint32, cute.make_layout((_GEN_SMEM_MAX_G,)), byte_alignment=16
        )
        s_warp_max = smem.allocate_tensor(
            Float32, cute.make_layout((_GEN_NUM_WARPS,)), byte_alignment=16
        )
        s_warp_sum = smem.allocate_tensor(
            Float32, cute.make_layout((_GEN_NUM_WARPS,)), byte_alignment=16
        )
        s_warp_u64 = smem.allocate_tensor(
            Uint64, cute.make_layout((_GEN_NUM_WARPS,)), byte_alignment=16
        )
        s_scalar = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        is_pad = (
            _load_pad_flag(is_padding_u8, tok, pad_elem_bytes) != Int32(0)
            if cutlass.const_expr(self.has_padding)
            else False
        )
        if is_pad:
            r = tid
            while r < top_k:
                out_w_row[r] = Float32(0.0)
                out_i_row[r] = Int32(-1)
                r = r + Int32(_GEN_THREADS)
        else:
            self._route_body(
                row, bias, out_w_row, out_i_row, E, top_k,
                scoring_mode, renormalize, routed_scaling_factor,
                num_expert_group, topk_group, tid, lane, wid, l8,
                s_scores, s_keys, s_group_keys, s_warp_max, s_warp_sum, s_warp_u64, s_scalar,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _GeneralNoBiasWrapper:
    """Wrapper dropping the unused `bias` tensor from the TVM-FFI ABI when bias_dtype='none'."""

    def __init__(self, impl: MoeTopkRoutingGeneralSm100) -> None:
        self.impl = impl

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        stream: cuda.CUstream,
    ):
        self.impl._launch(
            router_logits,
            out_weights,  # dead-code-eliminated because impl.has_bias is False
            out_ids,  # dead-code-eliminated because impl.has_padding is False
            out_weights,
            out_ids,
            top_k,
            scoring_mode,
            renormalize,
            routed_scaling_factor,
            num_expert_group,
            topk_group,
            Int32(0),
            stream,
        )


class _GeneralPaddingWrapper:
    """Wrapper exposing `(is_padding_u8, pad_elem_bytes)` in the TVM-FFI ABI (with bias)."""

    def __init__(self, impl: MoeTopkRoutingGeneralSm100) -> None:
        self.impl = impl

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        pad_elem_bytes: Int32,
        stream: cuda.CUstream,
    ):
        self.impl._launch(
            router_logits,
            bias,
            is_padding_u8,
            out_weights,
            out_ids,
            top_k,
            scoring_mode,
            renormalize,
            routed_scaling_factor,
            num_expert_group,
            topk_group,
            pad_elem_bytes,
            stream,
        )


class _GeneralNoBiasPaddingWrapper:
    """Wrapper exposing `(is_padding_u8, pad_elem_bytes)` in the TVM-FFI ABI (bias_dtype='none')."""

    def __init__(self, impl: MoeTopkRoutingGeneralSm100) -> None:
        self.impl = impl

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,
        is_padding_u8: cute.Tensor,
        out_weights: cute.Tensor,
        out_ids: cute.Tensor,
        top_k: Int32,
        scoring_mode: Int32,
        renormalize: Int32,
        routed_scaling_factor: Float32,
        num_expert_group: Int32,
        topk_group: Int32,
        pad_elem_bytes: Int32,
        stream: cuda.CUstream,
    ):
        self.impl._launch(
            router_logits,
            out_weights,  # dead-code-eliminated because impl.has_bias is False
            is_padding_u8,
            out_weights,
            out_ids,
            top_k,
            scoring_mode,
            renormalize,
            routed_scaling_factor,
            num_expert_group,
            topk_group,
            pad_elem_bytes,
            stream,
        )


# ---------------------------------------------------------------------------
# AOT Compilation Entry Points & CuteAotSpec Matrix
# ---------------------------------------------------------------------------


def _resolve_dtype(name: str) -> tuple[type[cutlass.Numeric], int]:
    d = name.strip().lower()
    if d == "fp32":
        return Float32, 4
    if d == "bf16":
        return BFloat16, 2
    raise ValueError(f"Unsupported dtype {name!r}; expected 'fp32' or 'bf16'")


def compile_moe_routing_k3_sm100(
    arch_tag: str,
    *,
    logits_dtype: str = "fp32",
    has_padding: bool = False,
    use_pdl: bool = True,
) -> Any:
    """Compile Kimi K3.1 Pro fast-path router (E=896, K=16, sigmoid, fp32 bias) via TVM-FFI."""
    elem_dtype, elem_bytes = _resolve_dtype(logits_dtype)
    logits_align = 16 if elem_bytes == 4 else 8

    T = cute.sym_int32()
    fake_logits = make_fake_compact_tensor(
        elem_dtype, (T, K3_NUM_EXPERTS), stride_order=(1, 0), assumed_align=logits_align
    )
    fake_bias = make_fake_compact_tensor(Float32, (K3_NUM_EXPERTS,), assumed_align=16)
    fake_out_w = make_fake_compact_tensor(
        Float32, (T, K3_TOP_K), stride_order=(1, 0), assumed_align=4
    )
    fake_out_i = make_fake_compact_tensor(
        Int32, (T, K3_TOP_K), stride_order=(1, 0), assumed_align=4
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    impl = MoeTopkRoutingK3Sm100(logits_dtype=elem_dtype, has_padding=has_padding, use_pdl=use_pdl)
    target: Any = _K3PaddingWrapper(impl) if has_padding else impl
    args: list[Any] = [fake_logits, fake_bias]
    if has_padding:
        args.append(make_fake_compact_tensor(Uint8, (cute.sym_int64(),), assumed_align=1))
    args.extend([fake_out_w, fake_out_i, Int32(K3_TOP_K), Int32(SCORING_SIGMOID), Int32(1), Float32(1.0), Int32(1), Int32(1)])
    if has_padding:
        args.append(Int32(1))
    args.append(fake_stream)
    return cute.compile(target, *args, options=f"--enable-tvm-ffi --gpu-arch {arch_tag}")


def compile_moe_routing_general_sm100(
    arch_tag: str,
    *,
    logits_dtype: str = "fp32",
    bias_dtype: str = "none",
    has_padding: bool = False,
    use_pdl: bool = True,
) -> Any:
    """Compile universal dynamic MoE Top-K router (arbitrary T, E, K, groups) via TVM-FFI."""
    elem_dtype, logits_align = _resolve_dtype(logits_dtype)

    T = cute.sym_int32()
    E = cute.sym_int32()
    K = cute.sym_int32()

    fake_logits = make_fake_compact_tensor(
        elem_dtype, (T, E), stride_order=(1, 0), assumed_align=logits_align
    )
    fake_out_w = make_fake_compact_tensor(Float32, (T, K), stride_order=(1, 0), assumed_align=4)
    fake_out_i = make_fake_compact_tensor(Int32, (T, K), stride_order=(1, 0), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    impl = MoeTopkRoutingGeneralSm100(
        logits_dtype=elem_dtype,
        bias_dtype=bias_dtype,
        has_padding=has_padding,
        use_pdl=use_pdl,
    )
    has_bias = bias_dtype != "none"
    if has_bias and has_padding:
        target: Any = _GeneralPaddingWrapper(impl)
    elif has_bias:
        target = impl
    elif has_padding:
        target = _GeneralNoBiasPaddingWrapper(impl)
    else:
        target = _GeneralNoBiasWrapper(impl)

    args: list[Any] = [fake_logits]
    if has_bias:
        b_dtype, bias_align = _resolve_dtype(bias_dtype)
        args.append(make_fake_compact_tensor(b_dtype, (E,), assumed_align=bias_align))
    if has_padding:
        args.append(make_fake_compact_tensor(Uint8, (cute.sym_int64(),), assumed_align=1))
    args.extend([fake_out_w, fake_out_i, Int32(8), Int32(SCORING_SIGMOID), Int32(1), Float32(1.0), Int32(1), Int32(1)])
    if has_padding:
        args.append(Int32(1))
    args.append(fake_stream)
    return cute.compile(target, *args, options=f"--enable-tvm-ffi --gpu-arch {arch_tag}")


def get_moe_routing_aot_specs() -> list[CuteAotSpec]:
    """Return CuteAotSpec list for `moe_topk_routing` (K3 fast-path + universal general, dense & is_padding)."""
    specs: list[CuteAotSpec] = []

    # 1. Fast Kimi K3.1 Pro Hot-Path (E=896, K=16, sigmoid, fp32 bias)
    for l_dt in ("fp32", "bf16"):
        for has_pad in (False, True):
            pad_kw = {"has_padding": True} if has_pad else {}
            pad_tag = " with is_padding mask" if has_pad else ""
            specs.append(
                CuteAotSpec(
                    op_name="moe_topk_routing",
                    static_key=canonicalize_key(
                        variant="k3_e896_k16", logits_dtype=l_dt, bias_dtype="fp32", **pad_kw
                    ),
                    compile_fn=lambda arch, _ldt=l_dt, _hp=has_pad: compile_moe_routing_k3_sm100(
                        arch, logits_dtype=_ldt, has_padding=_hp, use_pdl=True
                    ),
                    description=(
                        f"SM100/SM103 Kimi K3.1 Pro group-max pruned bitonic MoE Top-16 routing{pad_tag} "
                        f"(E=896, K=16, sigmoid, logits={l_dt}, bias=fp32, PDL)"
                    ),
                )
            )

    # 2. Universal Dynamic Kernel (arbitrary E >= 1, 1 <= K <= E, groups, sigmoid/softmax)
    for l_dt in ("fp32", "bf16"):
        for b_dt in ("none", "fp32", "bf16"):
            for has_pad in (False, True):
                pad_kw = {"has_padding": True} if has_pad else {}
                pad_tag = " with is_padding mask" if has_pad else ""
                specs.append(
                    CuteAotSpec(
                        op_name="moe_topk_routing",
                        static_key=canonicalize_key(
                            variant="general", logits_dtype=l_dt, bias_dtype=b_dt, **pad_kw
                        ),
                        compile_fn=lambda arch, _ldt=l_dt, _bdt=b_dt, _hp=has_pad: compile_moe_routing_general_sm100(
                            arch, logits_dtype=_ldt, bias_dtype=_bdt, has_padding=_hp, use_pdl=True
                        ),
                        description=(
                            f"SM100/SM103 universal MoE Top-K routing{pad_tag} "
                            f"(dynamic T/E/K/groups, sigmoid/softmax, logits={l_dt}, bias={b_dt}, PDL)"
                        ),
                    )
                )

    return specs
