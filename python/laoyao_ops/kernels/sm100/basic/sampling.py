"""Blackwell SM100/SM103 CuTe DSL kernels for high-bandwidth NaN-safe fused sampling.

Provides two core primitives compiled AOT via TVM-FFI (`--enable-tvm-ffi`):

1. `ArgmaxSampleSm100`:
   - Deterministic NaN-safe greedy argmax (NaNs treated as -inf; ties broken by
     lowest token index).
   - 256-bit vectorized loads (`16 x bf16` via `v8.b32` + native SIMD `max.bf16x2`,
     or `8 x fp32` via `v8.u32` + `max.f32`) with 2x unrolling (64 B/thread/iter)
     and 128-bit `v4` path for 16B-only aligned inputs.
   - Lock-free PDL-chained 2-stage Split-V (`threads=256`, `target_ctas=1024`,
     `max_splits=40`) with zero GPU-scope atomics/fences and a 1-warp Stage-2
     reduction, transitioning cleanly to single-launch S=1 when `splits == 1`.

2. `TopPSampleSm100`:
   - Fused logits-to-token top-p (and optional top-k + top-p) sampler directly
     from BF16 or FP32 logits without materializing `[B, V]` probability tensors,
     using 256-bit `v8` (`L2::256B`) 2x-unrolled loads (with 128-bit `v4` path
     for 16B-only aligned inputs) and a 100% lock-free PDL-chained Split-V
     pipeline (zero GPU-scope spinlocks or fences).
   - Three-regime B300 (148-SM) dispatch for smooth monotonic scaling across all `B`:
     * `B < 96`: Lock-free 4-stage PDL Split-V (`K1`/`K3` at 256 thr, `target_ctas=592`
       = 4 CTAs/SM across 148 SMs; `K2`/`K4` at 1024 thr = 32 warps/SM).
     * `96 <= B <= 148`: Single-CTA at 1024 thr (1 CTA/SM, 32 warps/SM = 100% SM
       occupancy, 1/32-row narrow draw in 1 tile, zero workspace traffic).
     * `B > 148`: Single-CTA at 512 thr (2 CTAs/SM at `B=256`, L2-hot single pass).
   - Pure `top_p_sample` (`has_top_k=False`):
     * Pass 1 computes 256-bit 2x-unrolled online `exp2` softmax `(M, Z, argmax)`.
       Early exits in 1 pass for greedy / nucleus-of-1 / all-NaN rows.
     * Round-0 candidate is drawn via a 2-barrier/tile narrow subchunk scan. If
       `cand == argmax` or `top_p >= 1.0`, exits immediately with zero Pass 2.
     * Split-V `K3` runs parallel 5-pivot verification across all `S` CTAs while
       gathering up to 512 candidate tokens above `max(c_raw, M - 15.8/scale)`
       into workspace so `K4` resolves rejected peaked/LLM rows directly in SMEM
       with zero global logit rescan (and a single-warp zero-CTA-barrier bitonic
       sort fast path for `<= 64` candidates).
     * Ties (`c_raw == M`) resolve in 1 pass via a 256-bit rank-exact tie finder;
       high-entropy rows (`cnt > 512`) resolve via zero-spill dual-pivot rejection
       from the already-narrowed bracket.
   - Optional `top_k_top_p_sample` (`has_top_k=True`):
     * Lock-free Split-V / Single-CTA + 256-bit SIMD-skipped 8-pivot octary search,
       collecting & bitonic-sorting `<= 512` candidates in SMEM (with rank-exact
       tie-bound + dual-pivot rejection for `k > 512` or large ties), preserving
       bit-exact parity with `top_p_sample` whenever `top_k <= 0` or `top_k >= V`.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops.kernels.sm100._utils.ptx import load_u32x4_addr, load_u32x8_addr, ptr_to_i64

SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator

# ---------------------------------------------------------------------------
# Workspace sizing constants (tiny fixed buffers, independent of large B)
# ---------------------------------------------------------------------------

ARGMAX_TARGET_CTAS = 1024  # fills 148 SMs with 4-7 CTAs/SM for peak HBM3e bandwidth
ARGMAX_MAX_SPLITS = 40
ARGMAX_WS_PARTIALS_ELEMS = 1024  # int64 elements (8 KiB)
ARGMAX_WS_COUNTERS_ELEMS = 512   # int32 elements (retained for ABI compatibility)

TOPP_SPLIT_THRESHOLD = 96        # B < 96: lock-free Split-V across 148 SMs; 96..148: 1024-thr Single-CTA; >148: 512-thr
TOPP_SINGLE_1024_MAX_B = 148     # <= 1 CTA/SM on B300 -> 1024 threads (32 warps = 100% SM); > 148 -> 512 threads (2 CTAs/SM)
TOPP_SPLIT_TARGET_CTAS = 592     # 148 SMs x 4 CTAs/SM (256 threads/CTA) for peak HBM3e & L2 bandwidth
TOPP_SPLIT_MAX_SPLITS = 64
TOPP_SPLIT_MAX_CTAS = 1024       # >= max(B * S) for all B < TOPP_SPLIT_THRESHOLD
TOPP_MAX_TOPK_SMEM = 512         # fast in-SMEM collect+sort cap for top-p & top-k

# Packed offsets inside ws_f32 / ws_i32 for lock-free Split-V top-p & top-k+top-p (~330 KiB each).
# K3->K4 8-pivot slice arrays reuse K1->K2 slice area after K2 completes.
# K3 also gathers <= 512 candidate tokens per row in parallel into _WS_*_CAND_* so K4
# resolves rejected peaked/LLM rows directly in SMEM with zero global logit rescan.
_WS_F32_SLICE_M = 0                                   # [TOPP_SPLIT_MAX_CTAS] (K1->K2)
_WS_F32_SLICE_Z = TOPP_SPLIT_MAX_CTAS                 # [TOPP_SPLIT_MAX_CTAS] (K1->K2)
_WS_F32_SLICE_PIV_M = 0                               # [TOPP_SPLIT_MAX_CTAS * 8] (K3->K4)
_WS_F32_META_M = 8 * TOPP_SPLIT_MAX_CTAS              # [TOPP_SPLIT_THRESHOLD]
_WS_F32_META_Z = _WS_F32_META_M + TOPP_SPLIT_THRESHOLD
_WS_F32_META_CAND_RAW = _WS_F32_META_Z + TOPP_SPLIT_THRESHOLD
_WS_F32_CAND_VAL = 8 * TOPP_SPLIT_MAX_CTAS + 4 * TOPP_SPLIT_THRESHOLD  # [TOPP_SPLIT_THRESHOLD * TOPP_MAX_TOPK_SMEM]
TOPP_WS_F32_ELEMS = _WS_F32_CAND_VAL + TOPP_SPLIT_THRESHOLD * TOPP_MAX_TOPK_SMEM

_WS_I32_SLICE_IDX = 0                                 # [TOPP_SPLIT_MAX_CTAS] (K1->K2)
_WS_I32_SLICE_PIV_C = 0                               # [TOPP_SPLIT_MAX_CTAS * 8] (K3->K4)
_WS_I32_META_ARGMAX = 8 * TOPP_SPLIT_MAX_CTAS         # [TOPP_SPLIT_THRESHOLD]
_WS_I32_META_CAND_IDX = _WS_I32_META_ARGMAX + TOPP_SPLIT_THRESHOLD
_WS_I32_META_DONE = _WS_I32_META_CAND_IDX + TOPP_SPLIT_THRESHOLD
_WS_I32_META_CAND_CNT = _WS_I32_META_DONE + TOPP_SPLIT_THRESHOLD
_WS_I32_CAND_IDX = 8 * TOPP_SPLIT_MAX_CTAS + 4 * TOPP_SPLIT_THRESHOLD  # [TOPP_SPLIT_THRESHOLD * TOPP_MAX_TOPK_SMEM]
TOPP_WS_I32_ELEMS = _WS_I32_CAND_IDX + TOPP_SPLIT_THRESHOLD * TOPP_MAX_TOPK_SMEM

TOPP_WS_COUNTERS_ELEMS = 512  # int32 elements (2 KiB, unused by lock-free Split-V; retained for ABI)

_LOG2E = 1.4426950408889634
_F32_MAX_U = 0x3F7FFFFF  # largest float32 < 1.0 (1.0 - 2^-24)
_MAX_I32 = 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Device bit-level, SIMD BF16x2, PRNG & reduction helpers (CuTe DSL)
# ---------------------------------------------------------------------------


@cute.jit
def _f32_to_u32(val: cutlass.Float32) -> cutlass.Uint32:
    return cute.arch.inline_ptx(
        "mov.b32 $0, $1;",
        write_only_types=[cutlass.Uint32],
        read_only_args=[val],
    )


@cute.jit
def _u32_to_f32(bits: cutlass.Uint32) -> cutlass.Float32:
    return cute.arch.inline_ptx(
        "mov.b32 $0, $1;",
        write_only_types=[cutlass.Float32],
        read_only_args=[bits],
    )


@cute.jit
def _fmax_nan_safe(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
    """PTX max.f32 returns the non-NaN operand (canonical NaN only if both are NaN)."""
    return cute.arch.inline_ptx(
        "max.f32 $0, $1, $2;",
        write_only_types=[cutlass.Float32],
        read_only_args=[a, b],
    )


@cute.jit
def _pack_val_idx(val: cutlass.Float32, idx: cutlass.Int32) -> cutlass.Uint64:
    """Pack non-NaN (val, idx) into Uint64 so unsigned max == (max val, min idx)."""
    v_norm = val + cutlass.Float32(0.0)
    u = _f32_to_u32(v_norm)
    sign_mask = cutlass.Uint32(0) - (u >> cutlass.Uint32(31))
    ordered = u ^ (sign_mask | cutlass.Uint32(0x80000000))
    inv_idx = cutlass.Uint32(idx) ^ cutlass.Uint32(0xFFFFFFFF)
    return (cutlass.Uint64(ordered) << cutlass.Uint64(32)) | cutlass.Uint64(inv_idx)


@cute.jit
def _unpack_idx(packed: cutlass.Uint64) -> cutlass.Int32:
    low = cutlass.Uint32(packed & cutlass.Uint64(0xFFFFFFFF))
    return cutlass.Int32(low ^ cutlass.Uint32(0xFFFFFFFF))


@cute.jit
def _unpack_val(packed: cutlass.Uint64) -> cutlass.Float32:
    ordered = cutlass.Uint32(packed >> cutlass.Uint64(32))
    pos_bit = ordered >> cutlass.Uint32(31)
    neg_mask = pos_bit - cutlass.Uint32(1)
    u = ordered ^ (neg_mask | cutlass.Uint32(0x80000000))
    return _u32_to_f32(u)


@cute.jit
def _next_u01(u0_bits: cutlass.Uint32, rnd: cutlass.Int32) -> cutlass.Float32:
    """Stateless Murmur3-fmix32 uniform [0, 1) generator for rejection rounds >= 1."""
    x = u0_bits ^ (cutlass.Uint32(rnd) * cutlass.Uint32(0x9E3779B9))
    x = (x ^ (x >> cutlass.Uint32(16))) * cutlass.Uint32(0x85EBCA6B)
    x = (x ^ (x >> cutlass.Uint32(13))) * cutlass.Uint32(0xC2B2AE35)
    x = x ^ (x >> cutlass.Uint32(16))
    return cutlass.Float32(x >> cutlass.Uint32(8)) * cutlass.Float32(1.0 / 16777216.0)


@cute.jit
def _warp_max_u64(val: cutlass.Uint64) -> cutlass.Uint64:
    cur = val
    for offset in cutlass.range_constexpr(5):
        shift = 16 >> offset
        other = cute.arch.shuffle_sync_bfly(cur, offset=shift)
        cur = other if other > cur else cur
    return cur


@cute.jit
def _warp_sum_f32(val: cutlass.Float32) -> cutlass.Float32:
    cur = val
    for offset in cutlass.range_constexpr(5):
        shift = 16 >> offset
        cur = cur + cute.arch.shuffle_sync_bfly(cur, offset=shift)
    return cur


@cute.jit
def _warp_sum_i32(val: cutlass.Int32) -> cutlass.Int32:
    cur = val
    for offset in cutlass.range_constexpr(5):
        shift = 16 >> offset
        cur = cur + cute.arch.shuffle_sync_bfly(cur, offset=shift)
    return cur


@cute.jit
def _warp_max_i32(val: cutlass.Int32) -> cutlass.Int32:
    cur = val
    for offset in cutlass.range_constexpr(5):
        shift = 16 >> offset
        other = cute.arch.shuffle_sync_bfly(cur, offset=shift)
        cur = other if other > cur else cur
    return cur


@cute.jit
def _f32_to_ordered_u32(val: cutlass.Float32) -> cutlass.Uint32:
    """Monotone order-preserving mapping from finite FP32 (with -0.0 -> +0.0) to Uint32."""
    bits = _f32_to_u32(val + cutlass.Float32(0.0))
    sign_bit = bits & cutlass.Uint32(0x80000000)
    mask = cutlass.Uint32(0xFFFFFFFF) if sign_bit != cutlass.Uint32(0) else cutlass.Uint32(0x80000000)
    return bits ^ mask


@cute.jit
def _ordered_u32_to_f32(ord_bits: cutlass.Uint32) -> cutlass.Float32:
    """Inverse of `_f32_to_ordered_u32`."""
    sign_bit = ord_bits & cutlass.Uint32(0x80000000)
    mask = cutlass.Uint32(0x80000000) if sign_bit != cutlass.Uint32(0) else cutlass.Uint32(0xFFFFFFFF)
    return _u32_to_f32(ord_bits ^ mask)


@cute.jit
def _warp_inclusive_scan_i32(val: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    cur = val
    for step in cutlass.range_constexpr(5):
        d = 1 << step
        # Explicit mask_and_clamp=0 (lower clamp for PTX shfl.sync.up; cutlass 4.6.2 defaults to 31).
        other = cute.arch.shuffle_sync_up(cur, offset=d, mask_and_clamp=0)
        if lane >= cutlass.Int32(d):
            cur = cur + other
    return cur


@cute.jit
def _warp_inclusive_scan_f32(val: cutlass.Float32, lane: cutlass.Int32) -> cutlass.Float32:
    cur = val
    for step in cutlass.range_constexpr(5):
        d = 1 << step
        other = cute.arch.shuffle_sync_up(cur, offset=d, mask_and_clamp=0)
        if lane >= cutlass.Int32(d):
            cur = cur + other
    return cur


@cute.jit
def _bitonic_sort_desc(
    s_val: cute.Tensor,
    s_idx: cute.Tensor,
    n_items: cutlass.Int32,
    tidx: cutlass.Int32,
    threads: cutlass.Constexpr[int],
):
    """In-place parallel bitonic sort of s_val/s_idx: descending val, ascending idx on tie."""
    n_pad = cutlass.Int32(2)
    while n_pad < n_items:
        n_pad = n_pad << cutlass.Int32(1)

    if n_pad <= cutlass.Int32(64):
        if tidx < cutlass.Int32(32):
            p_idx = n_items + tidx
            while p_idx < n_pad:
                s_val[p_idx] = cutlass.Float32(-float("inf"))
                s_idx[p_idx] = cutlass.Int32(_MAX_I32)
                p_idx = p_idx + cutlass.Int32(32)
            cute.arch.sync_warp()

            half_n = n_pad >> cutlass.Int32(1)
            k = cutlass.Int32(2)
            while k <= n_pad:
                j = k >> cutlass.Int32(1)
                while j > cutlass.Int32(0):
                    if tidx < half_n:
                        low_mask = j - cutlass.Int32(1)
                        p = ((tidx & (~low_mask)) << cutlass.Int32(1)) | (tidx & low_mask)
                        q = p + j
                        vp = s_val[p]
                        ip = s_idx[p]
                        vq = s_val[q]
                        iq = s_idx[q]
                        p_before_q = (vp > vq) or ((vp == vq) and (ip < iq))
                        desc_dir = (p & k) == cutlass.Int32(0)
                        need_swap = (not p_before_q) if desc_dir else p_before_q
                        if need_swap:
                            s_val[p] = vq
                            s_idx[p] = iq
                            s_val[q] = vp
                            s_idx[q] = ip
                    cute.arch.sync_warp()
                    j = j >> cutlass.Int32(1)
                k = k << cutlass.Int32(1)
        cute.arch.sync_threads()
    else:
        p_idx = n_items + tidx
        while p_idx < n_pad:
            s_val[p_idx] = cutlass.Float32(-float("inf"))
            s_idx[p_idx] = cutlass.Int32(_MAX_I32)
            p_idx = p_idx + cutlass.Int32(threads)
        cute.arch.sync_threads()

        half_n = n_pad >> cutlass.Int32(1)
        k = cutlass.Int32(2)
        while k <= n_pad:
            j = k >> cutlass.Int32(1)
            while j > cutlass.Int32(0):
                low_mask = j - cutlass.Int32(1)
                t = tidx
                while t < half_n:
                    p = ((t & (~low_mask)) << cutlass.Int32(1)) | (t & low_mask)
                    q = p + j
                    vp = s_val[p]
                    ip = s_idx[p]
                    vq = s_val[q]
                    iq = s_idx[q]
                    p_before_q = (vp > vq) or ((vp == vq) and (ip < iq))
                    desc_dir = (p & k) == cutlass.Int32(0)
                    need_swap = (not p_before_q) if desc_dir else p_before_q
                    if need_swap:
                        s_val[p] = vq
                        s_idx[p] = iq
                        s_val[q] = vp
                        s_idx[q] = ip
                    t = t + cutlass.Int32(threads)
                cute.arch.sync_threads()
                j = j >> cutlass.Int32(1)
            k = k << cutlass.Int32(1)


# ---------------------------------------------------------------------------
# Kernel 1: ArgmaxSampleSm100 (256-bit SIMD + Lock-Free PDL 2-Stage Split-V)
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_f32x8_addr(addr: cutlass.Int64, *, loc=None, ip=None) -> tuple[cutlass.Float32, ...]:
    res_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _load_f32x4_addr(addr: cutlass.Int64, *, loc=None, ip=None) -> tuple[cutlass.Float32, ...]:
    res_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _load_u64_addr(addr: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Uint64:
    val = llvm.inline_asm(
        cutlass.Uint64.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.u64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint64(val)


@dsl_user_op
def _store_u64_addr(addr: cutlass.Int64, val: cutlass.Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _max_bf16x2_8_to_f32(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    w4: cutlass.Uint32,
    w5: cutlass.Uint32,
    w6: cutlass.Uint32,
    w7: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    val = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [w.ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)],
        "{ .reg .b32 m0, m1, m2, m3, lo, hi; .reg .f32 fl, fh; "
        "max.bf16x2 m0, $1, $2; max.bf16x2 m1, $3, $4; "
        "max.bf16x2 m2, $5, $6; max.bf16x2 m3, $7, $8; "
        "max.bf16x2 m0, m0, m1; max.bf16x2 m2, m2, m3; max.bf16x2 m0, m0, m2; "
        "shl.b32 lo, m0, 16; and.b32 hi, m0, 0xffff0000; "
        "mov.b32 fl, lo; mov.b32 fh, hi; max.f32 $0, fl, fh; }",
        "=f,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(val)


@dsl_user_op
def _max_bf16x2_4_to_f32(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    val = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [w.ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "{ .reg .b32 m0, m1, lo, hi; .reg .f32 fl, fh; "
        "max.bf16x2 m0, $1, $2; max.bf16x2 m1, $3, $4; max.bf16x2 m0, m0, m1; "
        "shl.b32 lo, m0, 16; and.b32 hi, m0, 0xffff0000; "
        "mov.b32 fl, lo; mov.b32 fh, hi; max.f32 $0, fl, fh; }",
        "=f,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(val)


@dsl_user_op
def _unpack_bf16x2_f32(
    word: cutlass.Uint32, *, loc=None, ip=None
) -> tuple[cutlass.Float32, cutlass.Float32]:
    res_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type, cutlass.Float32.mlir_type])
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
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, val, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _warp_max_u64_width(val: cutlass.Uint64, width: cutlass.Constexpr[int] = 32) -> cutlass.Uint64:
    cur = val
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        other = cute.arch.shuffle_sync_bfly(cur, offset=(1 << shift))
        cur = other if other > cur else cur
    return cur


@cute.jit
def _max_f32_8(fa) -> cutlass.Float32:
    return _fmax_nan_safe(
        _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3])),
        _fmax_nan_safe(_fmax_nan_safe(fa[4], fa[5]), _fmax_nan_safe(fa[6], fa[7])),
    )


@cute.jit
def _max_f32_4(fa) -> cutlass.Float32:
    return _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3]))


@cute.jit
def _first_set_lane(mask: cutlass.Int32) -> cutlass.Int32:
    rev = cute.arch.inline_ptx(
        "brev.b32 $0, $1;",
        write_only_types=[cutlass.Uint32],
        read_only_args=[cutlass.Uint32(mask)],
    )
    return cute.arch.inline_ptx(
        "clz.b32 $0, $1;",
        write_only_types=[cutlass.Int32],
        read_only_args=[rev],
    )


@cute.jit
def _last_set_lane(mask: cutlass.Int32) -> cutlass.Int32:
    return cute.arch.inline_ptx(
        "bfind.u32 $0, $1;",
        write_only_types=[cutlass.Int32],
        read_only_args=[cutlass.Uint32(mask)],
    )


@cute.jit
def _clamp_u01(u_raw: cutlass.Float32) -> cutlass.Float32:
    u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
    u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
    return u_max if u > u_max else u


@cute.jit
def _compute_4_pivots_smart(
    M_raw: cutlass.Float32,
    c_raw: cutlass.Float32,
    scale: cutlass.Float32,
):
    """4 interior pivots (p1 > p2 > p3 > p4) + whether p4 (15.2/scale below M) is the K3 gather floor."""
    half_span = cutlass.Float32(0.5) * M_raw - cutlass.Float32(0.5) * c_raw
    p_cap = c_raw
    use_p4_col = cutlass.Int32(0)
    if scale > cutlass.Float32(0.0):
        inv_s = cutlass.Float32(1.0) / scale
        if inv_s < cutlass.Float32(1e35):
            cand_cap = M_raw - cutlass.Float32(15.8) * inv_s
            if (cand_cap > c_raw) and (cand_cap < M_raw):
                p_cap = cand_cap
                use_p4_col = cutlass.Int32(1)
    p1 = M_raw - cutlass.Float32(0.30) * half_span
    p2 = M_raw - cutlass.Float32(0.70) * half_span
    p3 = M_raw - cutlass.Float32(1.10) * half_span
    p4 = M_raw - cutlass.Float32(1.72) * half_span
    if use_p4_col != cutlass.Int32(0):
        hs_c = cutlass.Float32(0.5) * M_raw - cutlass.Float32(0.5) * p_cap
        p1 = M_raw - cutlass.Float32(0.50) * hs_c
        p2 = M_raw - cutlass.Float32(1.00) * hs_c
        p3 = M_raw - cutlass.Float32(1.50) * hs_c
        p4 = p_cap
    return p1, p2, p3, p4, use_p4_col


class ArgmaxSampleSm100:
    """Deterministic NaN-safe greedy argmax with 256-bit SIMD loads & lock-free PDL 2-stage Split-V."""

    def __init__(
        self,
        elem_dtype: type[cutlass.Numeric] = cutlass.BFloat16,
        vec_size: int = 8,
        threads: int = 256,
        max_splits: int = ARGMAX_MAX_SPLITS,
        target_ctas: int = ARGMAX_TARGET_CTAS,
        use_pdl: bool = True,
    ) -> None:
        self.elem_dtype = elem_dtype
        self.is_bf16 = elem_dtype is cutlass.BFloat16
        self.vec_size = vec_size
        self.threads = threads
        self.num_warps = threads // 32
        self.max_splits = max_splits
        self.target_ctas = target_ctas
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_partials: cute.Tensor,
        ws_counters: cute.Tensor,
        stream: cuda.CUstream,
    ):
        B = cutlass.Int32(cute.size(logits, mode=[0]))
        V = cutlass.Int32(cute.size(logits, mode=[1]))
        if B > cutlass.Int32(0):
            elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
            x_ptr = ptr_to_i64(logits.iterator)
            ws_ptr = ptr_to_i64(ws_partials.iterator)
            row_bytes = cutlass.Int64(V) * cutlass.Int64(elem_bytes)
            align_32b = ((x_ptr & cutlass.Int64(31)) == cutlass.Int64(0)) and (
                (row_bytes & cutlass.Int64(31)) == cutlass.Int64(0)
            )

            vec_v8: cutlass.Constexpr[int] = 16 if self.is_bf16 else 8
            n_vecs = (V // cutlass.Int32(vec_v8)) if align_32b else (V // cutlass.Int32(self.vec_size))
            s_raw = cutlass.Int32(self.target_ctas) // B
            s_cap_vecs = n_vecs // cutlass.Int32(self.threads)
            if s_cap_vecs < cutlass.Int32(1):
                s_cap_vecs = cutlass.Int32(1)
            splits = s_raw
            if splits > cutlass.Int32(self.max_splits):
                splits = cutlass.Int32(self.max_splits)
            if splits > s_cap_vecs:
                splits = s_cap_vecs
            if splits < cutlass.Int32(1):
                splits = cutlass.Int32(1)
            if (B * splits) > cutlass.Int32(ARGMAX_WS_PARTIALS_ELEMS):
                splits = cutlass.Int32(ARGMAX_WS_PARTIALS_ELEMS) // B
                if splits < cutlass.Int32(1):
                    splits = cutlass.Int32(1)

            if align_32b:
                self.stage1_v8_kernel(x_ptr, out_tokens, ws_ptr, V, n_vecs, splits).launch(
                    grid=(splits, B, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.stage1_v4_kernel(x_ptr, out_tokens, ws_ptr, V, n_vecs, splits).launch(
                    grid=(splits, B, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

            if splits > cutlass.Int32(1):
                self.stage2_kernel(out_tokens, ws_ptr, splits).launch(
                    grid=(B, 1, 1),
                    block=(32, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _stage1_body(
        self,
        x_ptr: cutlass.Int64,
        out_tokens: cute.Tensor,
        ws_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        splits: cutlass.Int32,
        use_v8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            cutlass.Uint64, cute.make_layout((self.num_warps,)), byte_alignment=16
        )

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

        vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
        v_start = split_id * vecs_per_split
        v_end = v_start + vecs_per_split
        if v_end > n_vecs:
            v_end = n_vecs

        best_val = cutlass.Float32(-float("inf"))
        best_idx = cutlass.Int32(_MAX_I32)
        v = v_start + tidx
        if v < v_end:
            best_idx = v * cutlass.Int32(vec_elems)

        stride2 = cutlass.Int32(self.threads * 2)
        v_lim2 = v_end - cutlass.Int32(self.threads)

        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + cutlass.Int32(self.threads)
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)

                if _fmax_nan_safe(ma, mb) > best_val:
                    if ma > best_val:
                        base = v * cutlass.Int32(vec_elems)
                        for k in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[k])
                            if f_lo > best_val:
                                best_val = f_lo
                                best_idx = base + cutlass.Int32(2 * k)
                            if f_hi > best_val:
                                best_val = f_hi
                                best_idx = base + cutlass.Int32(2 * k + 1)
                    if mb > best_val:
                        base = v1 * cutlass.Int32(vec_elems)
                        for k in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wb[k])
                            if f_lo > best_val:
                                best_val = f_lo
                                best_idx = base + cutlass.Int32(2 * k)
                            if f_hi > best_val:
                                best_val = f_hi
                                best_idx = base + cutlass.Int32(2 * k + 1)
                v = v + stride2

            while v < v_end:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma > best_val:
                    base = v * cutlass.Int32(vec_elems)
                    for k in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[k])
                        if f_lo > best_val:
                            best_val = f_lo
                            best_idx = base + cutlass.Int32(2 * k)
                        if f_hi > best_val:
                            best_val = f_hi
                            best_idx = base + cutlass.Int32(2 * k + 1)
                v = v + cutlass.Int32(self.threads)
        else:
            while v < v_lim2:
                v1 = v + cutlass.Int32(self.threads)
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _fmax_nan_safe(
                        _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3])),
                        _fmax_nan_safe(_fmax_nan_safe(fa[4], fa[5]), _fmax_nan_safe(fa[6], fa[7])),
                    )
                    mb = _fmax_nan_safe(
                        _fmax_nan_safe(_fmax_nan_safe(fb[0], fb[1]), _fmax_nan_safe(fb[2], fb[3])),
                        _fmax_nan_safe(_fmax_nan_safe(fb[4], fb[5]), _fmax_nan_safe(fb[6], fb[7])),
                    )
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3]))
                    mb = _fmax_nan_safe(_fmax_nan_safe(fb[0], fb[1]), _fmax_nan_safe(fb[2], fb[3]))

                if _fmax_nan_safe(ma, mb) > best_val:
                    if ma > best_val:
                        base = v * cutlass.Int32(vec_elems)
                        for k in cutlass.range_constexpr(vec_elems):
                            if fa[k] > best_val:
                                best_val = fa[k]
                                best_idx = base + cutlass.Int32(k)
                    if mb > best_val:
                        base = v1 * cutlass.Int32(vec_elems)
                        for k in cutlass.range_constexpr(vec_elems):
                            if fb[k] > best_val:
                                best_val = fb[k]
                                best_idx = base + cutlass.Int32(k)
                v = v + stride2

            while v < v_end:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _fmax_nan_safe(
                        _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3])),
                        _fmax_nan_safe(_fmax_nan_safe(fa[4], fa[5]), _fmax_nan_safe(fa[6], fa[7])),
                    )
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _fmax_nan_safe(_fmax_nan_safe(fa[0], fa[1]), _fmax_nan_safe(fa[2], fa[3]))
                if ma > best_val:
                    base = v * cutlass.Int32(vec_elems)
                    for k in cutlass.range_constexpr(vec_elems):
                        if fa[k] > best_val:
                            best_val = fa[k]
                            best_idx = base + cutlass.Int32(k)
                v = v + cutlass.Int32(self.threads)

        packed = _warp_max_u64_width(_pack_val_idx(best_val, best_idx), 32)
        if lane == cutlass.Int32(0):
            s_warp[wid] = packed
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            w_val = s_warp[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Uint64(0)
            cta_best = _warp_max_u64_width(w_val, self.num_warps)
            if lane == cutlass.Int32(0):
                if splits == cutlass.Int32(1):
                    out_tokens[row_id] = _unpack_idx(cta_best)
                else:
                    _store_u64_addr(
                        ws_ptr + cutlass.Int64(row_id * splits + split_id) * cutlass.Int64(8),
                        cta_best,
                    )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def stage1_v8_kernel(
        self,
        x_ptr: cutlass.Int64,
        out_tokens: cute.Tensor,
        ws_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        splits: cutlass.Int32,
    ):
        self._stage1_body(x_ptr, out_tokens, ws_ptr, V, n_vecs, splits, True)

    @cute.kernel
    def stage1_v4_kernel(
        self,
        x_ptr: cutlass.Int64,
        out_tokens: cute.Tensor,
        ws_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        splits: cutlass.Int32,
    ):
        self._stage1_body(x_ptr, out_tokens, ws_ptr, V, n_vecs, splits, False)

    @cute.kernel
    def stage2_kernel(
        self,
        out_tokens: cute.Tensor,
        ws_ptr: cutlass.Int64,
        splits: cutlass.Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        lane, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()
        row_ws = ws_ptr + cutlass.Int64(row_id * splits) * cutlass.Int64(8)

        best = cutlass.Uint64(0)
        if splits <= cutlass.Int32(64):
            if lane < splits:
                best = _load_u64_addr(row_ws + cutlass.Int64(lane) * cutlass.Int64(8))
            s1 = lane + cutlass.Int32(32)
            if s1 < splits:
                c1 = _load_u64_addr(row_ws + cutlass.Int64(s1) * cutlass.Int64(8))
                if c1 > best:
                    best = c1
        else:
            s = lane
            while s < splits:
                cand = _load_u64_addr(row_ws + cutlass.Int64(s) * cutlass.Int64(8))
                if cand > best:
                    best = cand
                s = s + cutlass.Int32(32)

        best = _warp_max_u64_width(best, 32)
        if lane == cutlass.Int32(0):
            out_tokens[row_id] = _unpack_idx(best)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 2: TopPSampleSm100 (256-bit Lock-Free PDL Split-V + Fast Top-P/Top-K)
# ---------------------------------------------------------------------------


class TopPSampleSm100:
    """Fused NaN-safe top-p (and optional top-k + top-p) sampler on SM100/SM103.

    Uses `split_threads=256` for high-occupancy Split-V stages K1/K3 (`~592` CTAs
    across 148 SMs), `split_row_threads=1024` (32 warps = 100% SM) for row-level
    Split-V stages K2/K4 (`B < 148`), and `threads=512` (2 CTAs/SM at `B=256`) for
    Single-CTA (`B >= 148`).
    """

    def __init__(
        self,
        elem_dtype: type[cutlass.Numeric] = cutlass.BFloat16,
        vec_size: int = 8,
        threads: int = 512,
        split_threads: int = 256,
        split_row_threads: int = 1024,
        has_top_k: bool = False,
        split_threshold: int = TOPP_SPLIT_THRESHOLD,
        max_splits: int = TOPP_SPLIT_MAX_SPLITS,
        target_ctas: int = TOPP_SPLIT_TARGET_CTAS,
        use_pdl: bool = True,
    ) -> None:
        if split_threshold < 1 or split_threshold > TOPP_SPLIT_THRESHOLD:
            raise ValueError(
                f"split_threshold={split_threshold} must be in [1, {TOPP_SPLIT_THRESHOLD}]"
            )
        if max_splits < 1 or max_splits > TOPP_SPLIT_MAX_SPLITS:
            raise ValueError(f"max_splits={max_splits} must be in [1, {TOPP_SPLIT_MAX_SPLITS}]")
        if threads % 32 != 0 or threads // 32 > 32:
            raise ValueError(f"threads={threads} must be a multiple of 32 and <= 1024")
        if split_threads % 32 != 0 or split_threads // 32 > 32:
            raise ValueError(f"split_threads={split_threads} must be a multiple of 32 and <= 1024")
        if split_row_threads % 32 != 0 or split_row_threads // 32 > 32:
            raise ValueError(f"split_row_threads={split_row_threads} must be a multiple of 32 and <= 1024")
        self.elem_dtype = elem_dtype
        self.is_bf16 = elem_dtype is cutlass.BFloat16
        self.vec_size = vec_size
        self.threads = threads
        self.num_warps = threads // 32
        self.split_threads = split_threads
        self.split_warps = split_threads // 32
        self.split_row_threads = split_row_threads
        self.split_row_warps = split_row_threads // 32
        self.has_top_k = has_top_k
        self.split_threshold = split_threshold
        self.max_splits = max_splits
        self.target_ctas = target_ctas
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        ws_counters: cute.Tensor,
        stream: cuda.CUstream,
    ):
        B = cutlass.Int32(cute.size(logits, mode=[0]))
        V = cutlass.Int32(cute.size(logits, mode=[1]))
        if B > cutlass.Int32(0):
            elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
            x_ptr = ptr_to_i64(logits.iterator)
            row_bytes = cutlass.Int64(V) * cutlass.Int64(elem_bytes)
            align_32b = ((x_ptr & cutlass.Int64(31)) == cutlass.Int64(0)) and (
                (row_bytes & cutlass.Int64(31)) == cutlass.Int64(0)
            )
            vec_v8: cutlass.Constexpr[int] = 16 if self.is_bf16 else 8
            n_vecs = (V // cutlass.Int32(vec_v8)) if align_32b else (V // cutlass.Int32(self.vec_size))

            use_split = cutlass.Int32(0)
            splits = cutlass.Int32(1)
            if B < cutlass.Int32(self.split_threshold):
                s_raw = cutlass.Int32(self.target_ctas) // B
                s_cap = n_vecs // cutlass.Int32(self.split_threads)
                if s_cap < cutlass.Int32(1):
                    s_cap = cutlass.Int32(1)
                splits = s_raw
                if splits > cutlass.Int32(self.max_splits):
                    splits = cutlass.Int32(self.max_splits)
                if splits > s_cap:
                    splits = s_cap
                if (B * splits) > cutlass.Int32(TOPP_SPLIT_MAX_CTAS):
                    splits = cutlass.Int32(TOPP_SPLIT_MAX_CTAS) // B
                if splits > cutlass.Int32(1):
                    use_split = cutlass.Int32(1)

            if cutlass.const_expr(self.has_top_k):
                if use_split == cutlass.Int32(0):
                    if B <= cutlass.Int32(TOPP_SINGLE_1024_MAX_B):
                        if align_32b:
                            self.single_cta_topk_1024_v8(
                                x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        else:
                            self.single_cta_topk_1024_v4(
                                x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                    else:
                        if align_32b:
                            self.single_cta_topk_v8(
                                x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        else:
                            self.single_cta_topk_v4(
                                x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    if align_32b:
                        self.split_k1_topk_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k2_topk_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k3_topk_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k4_topk_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                    else:
                        self.split_k1_topk_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k2_topk_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k3_topk_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k4_topk_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
            else:
                if use_split == cutlass.Int32(0):
                    if B <= cutlass.Int32(TOPP_SINGLE_1024_MAX_B):
                        if align_32b:
                            self.single_cta_topp_1024_v8(
                                x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        else:
                            self.single_cta_topp_1024_v4(
                                x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                    else:
                        if align_32b:
                            self.single_cta_topp_v8(
                                x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        else:
                            self.single_cta_topp_v4(
                                x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens
                            ).launch(grid=(B, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    if align_32b:
                        self.split_k1_topp_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k2_topp_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k3_topp_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k4_topp_v8(
                            x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                    else:
                        self.split_k1_topp_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k2_topp_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k3_topp_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, ws_f32, ws_i32, splits
                        ).launch(grid=(splits, B, 1), block=(self.split_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                        self.split_k4_topp_v4(
                            x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, ws_f32, ws_i32, splits
                        ).launch(grid=(B, 1, 1), block=(self.split_row_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    # -----------------------------------------------------------------------
    # Core 256-bit / 128-bit Vectorized Device Primitives (Zero-Spill)
    # -----------------------------------------------------------------------

    @cute.jit
    def _pass1_scan_range(
        self,
        row_ptr: cutlass.Int64,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        step: cutlass.Int32,
        tid_off: cutlass.Int32,
        scale: cutlass.Float32,
        skip_z: cutlass.Boolean,
        use_v8: cutlass.Constexpr[bool],
    ) -> tuple[cutlass.Float32, cutlass.Int32, cutlass.Float32]:
        """2x-unrolled 256-bit/128-bit L2::256B online softmax over [v_start, v_end)."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4

        v0 = v_start + tid_off
        m_loc = cutlass.Float32(-float("inf"))
        z_loc = cutlass.Float32(0.0)
        idx_loc = v0 * cutlass.Int32(vec_elems) if v0 < v_end else cutlass.Int32(_MAX_I32)

        stride2 = step + step
        v_lim2 = v_end - step
        v = v0

        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + step
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)

                mab = _fmax_nan_safe(ma, mb)
                if mab > cutlass.Float32(-float("inf")):
                    if mab > m_loc:
                        old_m = m_loc
                        if ma > m_loc:
                            base = v * cutlass.Int32(vec_elems)
                            for kk in cutlass.range_constexpr(words_per_vec):
                                f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                                if f_lo > m_loc:
                                    m_loc = f_lo
                                    idx_loc = base + cutlass.Int32(2 * kk)
                                if f_hi > m_loc:
                                    m_loc = f_hi
                                    idx_loc = base + cutlass.Int32(2 * kk + 1)
                        if mb > m_loc:
                            base = v1 * cutlass.Int32(vec_elems)
                            for kk in cutlass.range_constexpr(words_per_vec):
                                f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                                if f_lo > m_loc:
                                    m_loc = f_lo
                                    idx_loc = base + cutlass.Int32(2 * kk)
                                if f_hi > m_loc:
                                    m_loc = f_hi
                                    idx_loc = base + cutlass.Int32(2 * kk + 1)
                        if (not skip_z) and (old_m > cutlass.Float32(-float("inf"))) and (m_loc < cutlass.Float32(float("inf"))):
                            z_loc = z_loc * cute.arch.exp2((old_m - m_loc) * scale)
                    if (not skip_z) and (m_loc < cutlass.Float32(float("inf"))):
                        if ma > cutlass.Float32(-float("inf")):
                            for kk in cutlass.range_constexpr(words_per_vec):
                                f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                                if f_lo > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((f_lo - m_loc) * scale)
                                if f_hi > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((f_hi - m_loc) * scale)
                        if mb > cutlass.Float32(-float("inf")):
                            for kk in cutlass.range_constexpr(words_per_vec):
                                f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                                if f_lo > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((f_lo - m_loc) * scale)
                                if f_hi > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((f_hi - m_loc) * scale)
                v = v + stride2

            while v < v_end:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma > cutlass.Float32(-float("inf")):
                    if ma > m_loc:
                        old_m = m_loc
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo > m_loc:
                                m_loc = f_lo
                                idx_loc = base + cutlass.Int32(2 * kk)
                            if f_hi > m_loc:
                                m_loc = f_hi
                                idx_loc = base + cutlass.Int32(2 * kk + 1)
                        if (not skip_z) and (old_m > cutlass.Float32(-float("inf"))) and (m_loc < cutlass.Float32(float("inf"))):
                            z_loc = z_loc * cute.arch.exp2((old_m - m_loc) * scale)
                    if (not skip_z) and (m_loc < cutlass.Float32(float("inf"))):
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((f_lo - m_loc) * scale)
                            if f_hi > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((f_hi - m_loc) * scale)
                v = v + step
        else:
            while v < v_lim2:
                v1 = v + step
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                    mb = _max_f32_8(fb)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                    mb = _max_f32_4(fb)

                mab = _fmax_nan_safe(ma, mb)
                if mab > cutlass.Float32(-float("inf")):
                    if mab > m_loc:
                        old_m = m_loc
                        if ma > m_loc:
                            base = v * cutlass.Int32(vec_elems)
                            for kk in cutlass.range_constexpr(vec_elems):
                                if fa[kk] > m_loc:
                                    m_loc = fa[kk]
                                    idx_loc = base + cutlass.Int32(kk)
                        if mb > m_loc:
                            base = v1 * cutlass.Int32(vec_elems)
                            for kk in cutlass.range_constexpr(vec_elems):
                                if fb[kk] > m_loc:
                                    m_loc = fb[kk]
                                    idx_loc = base + cutlass.Int32(kk)
                        if (not skip_z) and (old_m > cutlass.Float32(-float("inf"))) and (m_loc < cutlass.Float32(float("inf"))):
                            z_loc = z_loc * cute.arch.exp2((old_m - m_loc) * scale)
                    if (not skip_z) and (m_loc < cutlass.Float32(float("inf"))):
                        if ma > cutlass.Float32(-float("inf")):
                            for kk in cutlass.range_constexpr(vec_elems):
                                if fa[kk] > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((fa[kk] - m_loc) * scale)
                        if mb > cutlass.Float32(-float("inf")):
                            for kk in cutlass.range_constexpr(vec_elems):
                                if fb[kk] > cutlass.Float32(-float("inf")):
                                    z_loc = z_loc + cute.arch.exp2((fb[kk] - m_loc) * scale)
                v = v + stride2

            while v < v_end:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if ma > cutlass.Float32(-float("inf")):
                    if ma > m_loc:
                        old_m = m_loc
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            if fa[kk] > m_loc:
                                m_loc = fa[kk]
                                idx_loc = base + cutlass.Int32(kk)
                        if (not skip_z) and (old_m > cutlass.Float32(-float("inf"))) and (m_loc < cutlass.Float32(float("inf"))):
                            z_loc = z_loc * cute.arch.exp2((old_m - m_loc) * scale)
                    if (not skip_z) and (m_loc < cutlass.Float32(float("inf"))):
                        for kk in cutlass.range_constexpr(vec_elems):
                            if fa[kk] > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((fa[kk] - m_loc) * scale)
                v = v + step

        return m_loc, idx_loc, z_loc

    @cute.jit
    def _scan_narrow_chunk_for_cand(
        self,
        row_ptr: cutlass.Int64,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        M_raw: cutlass.Float32,
        scale: cutlass.Float32,
        low_raw: cutlass.Float32,
        low_idx: cutlass.Int32,
        target_mass: cutlass.Float32,
        s_warp_f: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_raw: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        """2-barrier/tile 256-bit narrow-slice scan [v_start, v_end) to draw 1 candidate."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        running = cutlass.Float32(0.0)
        last_idx = cutlass.Int32(-1)
        last_raw = cutlass.Float32(-float("inf"))
        found = cutlass.Int32(0)

        tile = v_start
        while (tile < v_end) and (found == cutlass.Int32(0)):
            v = tile + tidx
            t_mass = cutlass.Float32(0.0)
            t_last_i = cutlass.Int32(-1)
            t_last_r = cutlass.Float32(-float("inf"))
            if v < v_end:
                addr = row_ptr + cutlass.Int64(v) * cutlass.Int64(vec_bytes)
                base = v * cutlass.Int32(vec_elems)
                if cutlass.const_expr(self.is_bf16):
                    if cutlass.const_expr(use_v8):
                        wa = load_u32x8_addr(addr, policy="L2::256B")
                        vm = _max_bf16x2_8_to_f32(*wa)
                    else:
                        wa = load_u32x4_addr(addr, policy="L2::256B")
                        vm = _max_bf16x2_4_to_f32(*wa)
                    if (vm >= low_raw) and (vm > cutlass.Float32(-float("inf"))):
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (f_lo > cutlass.Float32(-float("inf"))) and (
                                (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx))
                            ):
                                t_mass = t_mass + cute.arch.exp2((f_lo - M_raw) * scale)
                                t_last_i = idx_lo
                                t_last_r = f_lo
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (f_hi > cutlass.Float32(-float("inf"))) and (
                                (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx))
                            ):
                                t_mass = t_mass + cute.arch.exp2((f_hi - M_raw) * scale)
                                t_last_i = idx_hi
                                t_last_r = f_hi
                else:
                    if cutlass.const_expr(use_v8):
                        fa = _load_f32x8_addr(addr)
                        vm = _max_f32_8(fa)
                    else:
                        fa = _load_f32x4_addr(addr)
                        vm = _max_f32_4(fa)
                    if (vm >= low_raw) and (vm > cutlass.Float32(-float("inf"))):
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            idx = base + cutlass.Int32(kk)
                            if (raw > cutlass.Float32(-float("inf"))) and (
                                (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                            ):
                                t_mass = t_mass + cute.arch.exp2((raw - M_raw) * scale)
                                t_last_i = idx
                                t_last_r = raw

            w_incl = _warp_inclusive_scan_f32(t_mass, lane)
            w_prev = cute.arch.shuffle_sync_up(w_incl, offset=1, mask_and_clamp=0)
            w_excl = w_prev if lane > cutlass.Int32(0) else cutlass.Float32(0.0)
            if lane == cutlass.Int32(31):
                s_warp_f[wid] = w_incl

            w_li = _warp_max_i32(t_last_i)
            w_lr = cutlass.Float32(-float("inf"))
            ballot = cute.arch.vote_ballot_sync((t_last_i == w_li) and (w_li >= cutlass.Int32(0)))
            if ballot != cutlass.Int32(0):
                w_lr = cute.arch.shuffle_sync(t_last_r, _last_set_lane(ballot))
            if lane == cutlass.Int32(0):
                s_warp_i[wid] = w_li
                s_warp_raw[wid] = w_lr
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                wv = s_warp_f[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
                ws = _warp_inclusive_scan_f32(wv, lane)
                ws_prev = cute.arch.shuffle_sync_up(ws, offset=1, mask_and_clamp=0)
                ws_excl = ws_prev if lane > cutlass.Int32(0) else cutlass.Float32(0.0)
                if lane < cutlass.Int32(n_warps):
                    s_warp_f[lane] = ws_excl
                if lane == cutlass.Int32(n_warps - 1):
                    s_warp_f[n_warps] = ws

                hit_w_mask = cute.arch.vote_ballot_sync(
                    (lane < cutlass.Int32(n_warps))
                    and (wv > cutlass.Float32(0.0))
                    and ((running + ws) > target_mass)
                )
                win_w = _first_set_lane(hit_w_mask) if hit_w_mask != cutlass.Int32(0) else cutlass.Int32(-1)

                wli = s_warp_i[lane] if lane < cutlass.Int32(n_warps) else cutlass.Int32(-1)
                wlr = s_warp_raw[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(-float("inf"))
                bli = _warp_max_i32(wli)
                blr = cutlass.Float32(-float("inf"))
                b_mask = cute.arch.vote_ballot_sync((wli == bli) and (bli >= cutlass.Int32(0)))
                if b_mask != cutlass.Int32(0):
                    blr = cute.arch.shuffle_sync(wlr, _last_set_lane(b_mask))
                if lane == cutlass.Int32(0):
                    s_warp_i[n_warps] = bli
                    s_warp_raw[n_warps] = blr
                    s_out_i[1] = win_w
            cute.arch.sync_threads()

            tile_total = s_warp_f[n_warps]
            tile_li = s_warp_i[n_warps]
            tile_lr = s_warp_raw[n_warps]
            if tile_li >= cutlass.Int32(0):
                last_idx = tile_li
                last_raw = tile_lr

            win_w = s_out_i[1]
            if win_w >= cutlass.Int32(0):
                if wid == win_w:
                    thr_excl = running + s_warp_f[wid] + w_excl
                    thr_incl = running + s_warp_f[wid] + w_incl
                    is_hit = (v < v_end) and (t_last_i >= cutlass.Int32(0)) and (thr_incl > target_mass)
                    hit_mask = cute.arch.vote_ballot_sync(is_hit)
                    act_mask = cute.arch.vote_ballot_sync((v < v_end) and (t_last_i >= cutlass.Int32(0)))
                    win_lane = (
                        _first_set_lane(hit_mask)
                        if hit_mask != cutlass.Int32(0)
                        else (_last_set_lane(act_mask) if act_mask != cutlass.Int32(0) else cutlass.Int32(-1))
                    )
                    if lane == win_lane:
                        addr = row_ptr + cutlass.Int64(v) * cutlass.Int64(vec_bytes)
                        base = v * cutlass.Int32(vec_elems)
                        acc = thr_excl
                        picked = cutlass.Int32(-1)
                        picked_r = cutlass.Float32(-float("inf"))
                        if cutlass.const_expr(self.is_bf16):
                            if cutlass.const_expr(use_v8):
                                wa = load_u32x8_addr(addr, policy="L2::256B")
                            else:
                                wa = load_u32x4_addr(addr, policy="L2::256B")
                            for kk in cutlass.range_constexpr(words_per_vec):
                                f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (f_lo > cutlass.Float32(-float("inf"))) and (
                                    (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx))
                                ):
                                    acc = acc + cute.arch.exp2((f_lo - M_raw) * scale)
                                    if (picked < cutlass.Int32(0)) and (acc > target_mass):
                                        picked = idx_lo
                                        picked_r = f_lo
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (f_hi > cutlass.Float32(-float("inf"))) and (
                                    (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx))
                                ):
                                    acc = acc + cute.arch.exp2((f_hi - M_raw) * scale)
                                    if (picked < cutlass.Int32(0)) and (acc > target_mass):
                                        picked = idx_hi
                                        picked_r = f_hi
                        else:
                            if cutlass.const_expr(use_v8):
                                fa = _load_f32x8_addr(addr)
                            else:
                                fa = _load_f32x4_addr(addr)
                            for kk in cutlass.range_constexpr(vec_elems):
                                raw = fa[kk]
                                idx = base + cutlass.Int32(kk)
                                if (raw > cutlass.Float32(-float("inf"))) and (
                                    (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                                ):
                                    acc = acc + cute.arch.exp2((raw - M_raw) * scale)
                                    if (picked < cutlass.Int32(0)) and (acc > target_mass):
                                        picked = idx
                                        picked_r = raw
                        s_out_i[0] = picked if picked >= cutlass.Int32(0) else t_last_i
                        s_out_f[0] = picked_r if picked >= cutlass.Int32(0) else t_last_r
                    elif (lane == cutlass.Int32(0)) and (win_lane < cutlass.Int32(0)):
                        s_out_i[0] = last_idx
                        s_out_f[0] = last_raw
                found = cutlass.Int32(1)
            else:
                running = running + tile_total

            tile = tile + cutlass.Int32(block_threads)

        if (found == cutlass.Int32(0)) and (tidx == cutlass.Int32(0)):
            s_out_i[0] = last_idx
            s_out_f[0] = last_raw
        cute.arch.sync_threads()

    @cute.jit
    def _sample_active_range_fast(
        self,
        row_ptr: cutlass.Int64,
        r_start: cutlass.Int32,
        r_end: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        low_raw: cutlass.Float32,
        low_idx: cutlass.Int32,
        u_r: cutlass.Float32,
        has_target_mass: cutlass.Constexpr[bool],
        fixed_target: cutlass.Float32,
        s_warp_f: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_raw: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Zero-inner-barrier multi-warp 256-bit active sampler + narrow 1/n_warps draw."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        r_len = r_end - r_start
        vecs_per_warp = (r_len + cutlass.Int32(n_warps - 1)) // cutlass.Int32(n_warps)
        ws = r_start + wid * vecs_per_warp
        we = ws + vecs_per_warp
        if ws > r_end:
            ws = r_end
        if we > r_end:
            we = r_end

        w_mass = cutlass.Float32(0.0)
        v = ws + lane
        v_lim2 = we - cutlass.Int32(32)
        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + cutlass.Int32(32)
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)
                mab = _fmax_nan_safe(ma, mb)
                if (mab >= low_raw) and (mab > cutlass.Float32(-float("inf"))):
                    if (ma >= low_raw) and (ma > cutlass.Float32(-float("inf"))):
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (f_lo > cutlass.Float32(-float("inf"))) and (
                                (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((f_lo - M) * scale)
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (f_hi > cutlass.Float32(-float("inf"))) and (
                                (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((f_hi - M) * scale)
                    if (mb >= low_raw) and (mb > cutlass.Float32(-float("inf"))):
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (f_lo > cutlass.Float32(-float("inf"))) and (
                                (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((f_lo - M) * scale)
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (f_hi > cutlass.Float32(-float("inf"))) and (
                                (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((f_hi - M) * scale)
                v = v + cutlass.Int32(64)
            while v < we:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if (ma >= low_raw) and (ma > cutlass.Float32(-float("inf"))):
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        idx_lo = base + cutlass.Int32(2 * kk)
                        if (f_lo > cutlass.Float32(-float("inf"))) and (
                            (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx))
                        ):
                            w_mass = w_mass + cute.arch.exp2((f_lo - M) * scale)
                        idx_hi = base + cutlass.Int32(2 * kk + 1)
                        if (f_hi > cutlass.Float32(-float("inf"))) and (
                            (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx))
                        ):
                            w_mass = w_mass + cute.arch.exp2((f_hi - M) * scale)
                v = v + cutlass.Int32(32)
        else:
            while v < v_lim2:
                v1 = v + cutlass.Int32(32)
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                    mb = _max_f32_8(fb)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                    mb = _max_f32_4(fb)
                mab = _fmax_nan_safe(ma, mb)
                if (mab >= low_raw) and (mab > cutlass.Float32(-float("inf"))):
                    if (ma >= low_raw) and (ma > cutlass.Float32(-float("inf"))):
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            idx = base + cutlass.Int32(kk)
                            if (raw > cutlass.Float32(-float("inf"))) and (
                                (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((raw - M) * scale)
                    if (mb >= low_raw) and (mb > cutlass.Float32(-float("inf"))):
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fb[kk]
                            idx = base + cutlass.Int32(kk)
                            if (raw > cutlass.Float32(-float("inf"))) and (
                                (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                            ):
                                w_mass = w_mass + cute.arch.exp2((raw - M) * scale)
                v = v + cutlass.Int32(64)
            while v < we:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if (ma >= low_raw) and (ma > cutlass.Float32(-float("inf"))):
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(vec_elems):
                        raw = fa[kk]
                        idx = base + cutlass.Int32(kk)
                        if (raw > cutlass.Float32(-float("inf"))) and (
                            (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                        ):
                            w_mass = w_mass + cute.arch.exp2((raw - M) * scale)
                v = v + cutlass.Int32(32)

        w_mass = _warp_sum_f32(w_mass)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = w_mass
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wm = s_warp_f[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
            cdf = _warp_inclusive_scan_f32(wm, lane)
            tot = cute.arch.shuffle_sync(cdf, cutlass.Int32(n_warps - 1))
            tgt = fixed_target if cutlass.const_expr(has_target_mass) else (u_r * tot)
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (cdf > tgt))
            nz_mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (wm > cutlass.Float32(0.0)))
            last_nz = _last_set_lane(nz_mask) if nz_mask != cutlass.Int32(0) else cutlass.Int32(0)
            w_win = _first_set_lane(mask) if mask != cutlass.Int32(0) else last_nz
            prev_c = cute.arch.shuffle_sync(cdf, w_win - cutlass.Int32(1)) if w_win > cutlass.Int32(0) else cutlass.Float32(0.0)
            if lane == cutlass.Int32(0):
                s_out_i[1] = w_win
                s_out_f[1] = tgt - prev_c
                s_out_f[2] = tot
        cute.arch.sync_threads()

        if s_out_f[2] <= cutlass.Float32(0.0):
            if tidx == cutlass.Int32(0):
                s_out_i[0] = cutlass.Int32(-1)
                s_out_f[0] = cutlass.Float32(-float("inf"))
            cute.arch.sync_threads()
        else:
            w_win = s_out_i[1]
            rem_t = s_out_f[1]
            cw_s = r_start + w_win * vecs_per_warp
            cw_e = cw_s + vecs_per_warp
            if cw_s > r_end:
                cw_s = r_end
            if cw_e > r_end:
                cw_e = r_end
            self._scan_narrow_chunk_for_cand(
                row_ptr, cw_s, cw_e, M, scale, low_raw, low_idx, rem_t,
                s_warp_f, s_warp_i, s_warp_raw, s_out_i, s_out_f, tidx, block_threads, use_v8,
            )

    @cute.jit
    def _verify_dual_pivot_full(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        piv0_raw: cutlass.Float32,
        piv0_idx: cutlass.Int32,
        piv1_raw: cutlass.Float32,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_i2: cute.Tensor,
        s_out_f: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Zero-spill 2x-unrolled 256-bit SIMD-skipped dual-pivot mass + count over [0, n_vecs)."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        m0 = cutlass.Float32(0.0); c0 = cutlass.Int32(0)
        m1 = cutlass.Float32(0.0); c1 = cutlass.Int32(0)

        stride2 = cutlass.Int32(block_threads * 2)
        v_lim2 = n_vecs - cutlass.Int32(block_threads)
        v = tidx

        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + cutlass.Int32(block_threads)
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)
                if _fmax_nan_safe(ma, mb) >= piv0_raw:
                    if ma >= piv0_raw:
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((f_lo - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if f_lo > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                            if f_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((f_hi - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if f_hi > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                    if mb >= piv0_raw:
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                            if f_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((f_lo - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if f_lo > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                            if f_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((f_hi - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if f_hi > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                v = v + stride2
            while v < n_vecs:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma >= piv0_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        if f_lo >= piv0_raw:
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                e = cute.arch.exp2((f_lo - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                if f_lo > piv1_raw:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                        if f_hi >= piv0_raw:
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                e = cute.arch.exp2((f_hi - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                if f_hi > piv1_raw:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                v = v + cutlass.Int32(block_threads)
        else:
            while v < v_lim2:
                v1 = v + cutlass.Int32(block_threads)
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                    mb = _max_f32_8(fb)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                    mb = _max_f32_4(fb)
                if _fmax_nan_safe(ma, mb) >= piv0_raw:
                    if ma >= piv0_raw:
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if raw > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                    if mb >= piv0_raw:
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fb[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    if raw > piv1_raw:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                v = v + stride2
            while v < n_vecs:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if ma >= piv0_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(vec_elems):
                        raw = fa[kk]
                        if raw >= piv0_raw:
                            idx = base + cutlass.Int32(kk)
                            if (raw > piv0_raw) or (idx < piv0_idx):
                                e = cute.arch.exp2((raw - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                if raw > piv1_raw:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                v = v + cutlass.Int32(block_threads)

        m0 = _warp_sum_f32(m0); m1 = _warp_sum_f32(m1)
        c0 = _warp_sum_i32(c0); c1 = _warp_sum_i32(c1)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = m0; s_warp_f2[wid] = m1
            s_warp_i[wid] = c0; s_warp_i2[wid] = c1
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            w0 = s_warp_f[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
            w1 = s_warp_f2[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
            i0 = s_warp_i[lane] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
            i1 = s_warp_i2[lane] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
            tm0 = _warp_sum_f32(w0); tm1 = _warp_sum_f32(w1)
            tc0 = _warp_sum_i32(i0); tc1 = _warp_sum_i32(i1)
            if lane == cutlass.Int32(0):
                s_out_f[0] = tm0; s_out_f[1] = tm1
                s_out_i[0] = tc0; s_out_i[1] = tc1
        cute.arch.sync_threads()

    @cute.jit
    def _verify_5_pivots_slice(
        self,
        row_ptr: cutlass.Int64,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        piv0_raw: cutlass.Float32,
        piv0_idx: cutlass.Int32,
        p1: cutlass.Float32,
        p2: cutlass.Float32,
        p3: cutlass.Float32,
        p4: cutlass.Float32,
        use_p4_col: cutlass.Int32,
        s_piv_m: cute.Tensor,
        s_piv_c: cute.Tensor,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_cand_cnt: cute.Tensor,
        tidx: cutlass.Int32,
        use_v8: cutlass.Constexpr[bool],
    ):
        """Low-register 256-bit 5-pivot verify + SMEM candidate gather over [v_start, v_end) for K3."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        if tidx == cutlass.Int32(0):
            s_cand_cnt[0] = cutlass.Int32(0)
        cute.arch.sync_threads()

        m0 = cutlass.Float32(0.0); c0 = cutlass.Int32(0)
        m1 = cutlass.Float32(0.0); c1 = cutlass.Int32(0)
        m2 = cutlass.Float32(0.0); c2 = cutlass.Int32(0)
        m3 = cutlass.Float32(0.0); c3 = cutlass.Int32(0)
        m4 = cutlass.Float32(0.0); c4 = cutlass.Int32(0)
        col_full = cutlass.Int32(0)

        stride2 = cutlass.Int32(self.split_threads * 2)
        v_lim2 = v_end - cutlass.Int32(self.split_threads)
        v = v_start + tidx

        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + cutlass.Int32(self.split_threads)
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)
                if _fmax_nan_safe(ma, mb) >= piv0_raw:
                    if ma >= piv0_raw:
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((f_lo - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = f_lo > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if f_lo > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if f_lo > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if f_lo > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = f_lo; s_cand_idx[cpos] = idx_lo
                                        else:
                                            col_full = cutlass.Int32(1)
                            if f_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((f_hi - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = f_hi > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if f_hi > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if f_hi > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if f_hi > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = f_hi; s_cand_idx[cpos] = idx_hi
                                        else:
                                            col_full = cutlass.Int32(1)
                    if mb >= piv0_raw:
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                            if f_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((f_lo - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = f_lo > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if f_lo > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if f_lo > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if f_lo > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = f_lo; s_cand_idx[cpos] = idx_lo
                                        else:
                                            col_full = cutlass.Int32(1)
                            if f_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((f_hi - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = f_hi > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if f_hi > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if f_hi > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if f_hi > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = f_hi; s_cand_idx[cpos] = idx_hi
                                        else:
                                            col_full = cutlass.Int32(1)
                v = v + stride2
            while v < v_end:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma >= piv0_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        if f_lo >= piv0_raw:
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (f_lo > piv0_raw) or (idx_lo < piv0_idx):
                                e = cute.arch.exp2((f_lo - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                gt4 = f_lo > p4
                                if gt4:
                                    m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                if f_lo > p3:
                                    m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                if f_lo > p2:
                                    m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                if f_lo > p1:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                    cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                    if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                        s_cand_val[cpos] = f_lo; s_cand_idx[cpos] = idx_lo
                                    else:
                                        col_full = cutlass.Int32(1)
                        if f_hi >= piv0_raw:
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (f_hi > piv0_raw) or (idx_hi < piv0_idx):
                                e = cute.arch.exp2((f_hi - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                gt4 = f_hi > p4
                                if gt4:
                                    m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                if f_hi > p3:
                                    m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                if f_hi > p2:
                                    m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                if f_hi > p1:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                    cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                    if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                        s_cand_val[cpos] = f_hi; s_cand_idx[cpos] = idx_hi
                                    else:
                                        col_full = cutlass.Int32(1)
                v = v + cutlass.Int32(self.split_threads)
        else:
            while v < v_lim2:
                v1 = v + cutlass.Int32(self.split_threads)
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                    mb = _max_f32_8(fb)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                    mb = _max_f32_4(fb)
                if _fmax_nan_safe(ma, mb) >= piv0_raw:
                    if ma >= piv0_raw:
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = raw > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if raw > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if raw > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if raw > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = raw; s_cand_idx[cpos] = idx
                                        else:
                                            col_full = cutlass.Int32(1)
                    if mb >= piv0_raw:
                        base = v1 * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fb[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                    gt4 = raw > p4
                                    if gt4:
                                        m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                    if raw > p3:
                                        m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                    if raw > p2:
                                        m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                    if raw > p1:
                                        m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                    if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                        cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                        if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                            s_cand_val[cpos] = raw; s_cand_idx[cpos] = idx
                                        else:
                                            col_full = cutlass.Int32(1)
                v = v + stride2
            while v < v_end:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if ma >= piv0_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(vec_elems):
                        raw = fa[kk]
                        if raw >= piv0_raw:
                            idx = base + cutlass.Int32(kk)
                            if (raw > piv0_raw) or (idx < piv0_idx):
                                e = cute.arch.exp2((raw - M) * scale)
                                m0 = m0 + e; c0 = c0 + cutlass.Int32(1)
                                gt4 = raw > p4
                                if gt4:
                                    m4 = m4 + e; c4 = c4 + cutlass.Int32(1)
                                if raw > p3:
                                    m3 = m3 + e; c3 = c3 + cutlass.Int32(1)
                                if raw > p2:
                                    m2 = m2 + e; c2 = c2 + cutlass.Int32(1)
                                if raw > p1:
                                    m1 = m1 + e; c1 = c1 + cutlass.Int32(1)
                                if (col_full == cutlass.Int32(0)) and ((use_p4_col == cutlass.Int32(0)) or gt4):
                                    cpos = cute.arch.atomic_add(s_cand_cnt.iterator, cutlass.Int32(1))
                                    if cpos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                        s_cand_val[cpos] = raw; s_cand_idx[cpos] = idx
                                    else:
                                        col_full = cutlass.Int32(1)
                v = v + cutlass.Int32(self.split_threads)

        m0 = _warp_sum_f32(m0); m1 = _warp_sum_f32(m1); m2 = _warp_sum_f32(m2); m3 = _warp_sum_f32(m3); m4 = _warp_sum_f32(m4)
        c0 = _warp_sum_i32(c0); c1 = _warp_sum_i32(c1); c2 = _warp_sum_i32(c2); c3 = _warp_sum_i32(c3); c4 = _warp_sum_i32(c4)
        if lane == cutlass.Int32(0):
            wb_off = wid * cutlass.Int32(5)
            s_piv_m[wb_off + cutlass.Int32(0)] = m0; s_piv_c[wb_off + cutlass.Int32(0)] = c0
            s_piv_m[wb_off + cutlass.Int32(1)] = m1; s_piv_c[wb_off + cutlass.Int32(1)] = c1
            s_piv_m[wb_off + cutlass.Int32(2)] = m2; s_piv_c[wb_off + cutlass.Int32(2)] = c2
            s_piv_m[wb_off + cutlass.Int32(3)] = m3; s_piv_c[wb_off + cutlass.Int32(3)] = c3
            s_piv_m[wb_off + cutlass.Int32(4)] = m4; s_piv_c[wb_off + cutlass.Int32(4)] = c4
        cute.arch.sync_threads()

        if tidx < cutlass.Int32(5):
            tm = cutlass.Float32(0.0)
            tc = cutlass.Int32(0)
            for w_i in cutlass.range_constexpr(self.split_warps):
                tm = tm + s_piv_m[cutlass.Int32(w_i * 5) + tidx]
                tc = tc + s_piv_c[cutlass.Int32(w_i * 5) + tidx]
            s_piv_m[tidx] = tm
            s_piv_c[tidx] = tc
        cute.arch.sync_threads()

    @cute.jit
    def _find_kth_tie_idx(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        tau_k: cutlass.Float32,
        rem_k: cutlass.Int32,
        s_warp_i: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """Multi-warp zero-barrier 256-bit tie-rank finder: returns 0-based index of `rem_k`-th token == tau_k."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        vecs_per_warp = (n_vecs + cutlass.Int32(n_warps - 1)) // cutlass.Int32(n_warps)
        ws = wid * vecs_per_warp
        we = ws + vecs_per_warp
        if ws > n_vecs:
            ws = n_vecs
        if we > n_vecs:
            we = n_vecs

        w_cnt = cutlass.Int32(0)
        v = ws + lane
        v_lim2 = we - cutlass.Int32(32)
        if cutlass.const_expr(self.is_bf16):
            while v < v_lim2:
                v1 = v + cutlass.Int32(32)
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    wb = load_u32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                    mb = _max_bf16x2_8_to_f32(*wb)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    wb = load_u32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                    mb = _max_bf16x2_4_to_f32(*wb)
                if _fmax_nan_safe(ma, mb) >= tau_k:
                    if ma >= tau_k:
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            w_cnt = w_cnt + (cutlass.Int32(1) if f_lo == tau_k else cutlass.Int32(0))
                            w_cnt = w_cnt + (cutlass.Int32(1) if f_hi == tau_k else cutlass.Int32(0))
                    if mb >= tau_k:
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wb[kk])
                            w_cnt = w_cnt + (cutlass.Int32(1) if f_lo == tau_k else cutlass.Int32(0))
                            w_cnt = w_cnt + (cutlass.Int32(1) if f_hi == tau_k else cutlass.Int32(0))
                v = v + cutlass.Int32(64)
            while v < we:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma >= tau_k:
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        w_cnt = w_cnt + (cutlass.Int32(1) if f_lo == tau_k else cutlass.Int32(0))
                        w_cnt = w_cnt + (cutlass.Int32(1) if f_hi == tau_k else cutlass.Int32(0))
                v = v + cutlass.Int32(32)
        else:
            while v < v_lim2:
                v1 = v + cutlass.Int32(32)
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    fb = _load_f32x8_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                    mb = _max_f32_8(fb)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    fb = _load_f32x4_addr(row_ptr + cutlass.Int64(v1) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                    mb = _max_f32_4(fb)
                if _fmax_nan_safe(ma, mb) >= tau_k:
                    if ma >= tau_k:
                        for kk in cutlass.range_constexpr(vec_elems):
                            w_cnt = w_cnt + (cutlass.Int32(1) if fa[kk] == tau_k else cutlass.Int32(0))
                    if mb >= tau_k:
                        for kk in cutlass.range_constexpr(vec_elems):
                            w_cnt = w_cnt + (cutlass.Int32(1) if fb[kk] == tau_k else cutlass.Int32(0))
                v = v + cutlass.Int32(64)
            while v < we:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if ma >= tau_k:
                    for kk in cutlass.range_constexpr(vec_elems):
                        w_cnt = w_cnt + (cutlass.Int32(1) if fa[kk] == tau_k else cutlass.Int32(0))
                v = v + cutlass.Int32(32)

        w_cnt = _warp_sum_i32(w_cnt)
        if lane == cutlass.Int32(0):
            s_warp_i[wid] = w_cnt
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wc = s_warp_i[lane] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
            cdf = _warp_inclusive_scan_i32(wc, lane)
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (cdf >= rem_k))
            nz_mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (wc > cutlass.Int32(0)))
            last_nz = _last_set_lane(nz_mask) if nz_mask != cutlass.Int32(0) else cutlass.Int32(0)
            w_win = _first_set_lane(mask) if mask != cutlass.Int32(0) else last_nz
            prev_c = cute.arch.shuffle_sync(cdf, w_win - cutlass.Int32(1)) if w_win > cutlass.Int32(0) else cutlass.Int32(0)
            if lane == cutlass.Int32(0):
                s_out_i[0] = cutlass.Int32(_MAX_I32 - 1)
                s_out_i[1] = w_win
                s_out_i[2] = rem_k - prev_c
        cute.arch.sync_threads()

        w_win = s_out_i[1]
        target = s_out_i[2]
        cw_s = w_win * vecs_per_warp
        cw_e = cw_s + vecs_per_warp
        if cw_s > n_vecs:
            cw_s = n_vecs
        if cw_e > n_vecs:
            cw_e = n_vecs

        running = cutlass.Int32(0)
        found = cutlass.Int32(0)
        tile = cw_s
        while (tile < cw_e) and (found == cutlass.Int32(0)):
            vt = tile + tidx
            t_cnt = cutlass.Int32(0)
            if vt < cw_e:
                addr = row_ptr + cutlass.Int64(vt) * cutlass.Int64(vec_bytes)
                if cutlass.const_expr(self.is_bf16):
                    if cutlass.const_expr(use_v8):
                        wa = load_u32x8_addr(addr, policy="L2::256B")
                        vm = _max_bf16x2_8_to_f32(*wa)
                    else:
                        wa = load_u32x4_addr(addr, policy="L2::256B")
                        vm = _max_bf16x2_4_to_f32(*wa)
                    if vm >= tau_k:
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            t_cnt = t_cnt + (cutlass.Int32(1) if f_lo == tau_k else cutlass.Int32(0))
                            t_cnt = t_cnt + (cutlass.Int32(1) if f_hi == tau_k else cutlass.Int32(0))
                else:
                    if cutlass.const_expr(use_v8):
                        fa = _load_f32x8_addr(addr)
                        vm = _max_f32_8(fa)
                    else:
                        fa = _load_f32x4_addr(addr)
                        vm = _max_f32_4(fa)
                    if vm >= tau_k:
                        for kk in cutlass.range_constexpr(vec_elems):
                            t_cnt = t_cnt + (cutlass.Int32(1) if fa[kk] == tau_k else cutlass.Int32(0))

            w_incl = _warp_inclusive_scan_i32(t_cnt, lane)
            w_prev = cute.arch.shuffle_sync_up(w_incl, offset=1, mask_and_clamp=0)
            w_excl = w_prev if lane > cutlass.Int32(0) else cutlass.Int32(0)
            if lane == cutlass.Int32(31):
                s_warp_i[wid] = w_incl
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                wc = s_warp_i[lane] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
                ws2 = _warp_inclusive_scan_i32(wc, lane)
                ws_prev = cute.arch.shuffle_sync_up(ws2, offset=1, mask_and_clamp=0)
                ws_excl = ws_prev if lane > cutlass.Int32(0) else cutlass.Int32(0)
                if lane < cutlass.Int32(n_warps):
                    s_warp_i[lane] = ws_excl
                if lane == cutlass.Int32(n_warps - 1):
                    s_warp_i[n_warps] = ws2
            cute.arch.sync_threads()

            tile_tot = s_warp_i[n_warps]
            if (running + tile_tot) >= target:
                thr_excl = running + s_warp_i[wid] + w_excl
                thr_incl = running + s_warp_i[wid] + w_incl
                if (thr_excl < target) and (thr_incl >= target) and (vt < cw_e):
                    addr = row_ptr + cutlass.Int64(vt) * cutlass.Int64(vec_bytes)
                    base = vt * cutlass.Int32(vec_elems)
                    acc = thr_excl
                    if cutlass.const_expr(self.is_bf16):
                        if cutlass.const_expr(use_v8):
                            wa = load_u32x8_addr(addr, policy="L2::256B")
                        else:
                            wa = load_u32x4_addr(addr, policy="L2::256B")
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo == tau_k:
                                acc = acc + cutlass.Int32(1)
                                if acc == target:
                                    s_out_i[0] = base + cutlass.Int32(2 * kk)
                            if f_hi == tau_k:
                                acc = acc + cutlass.Int32(1)
                                if acc == target:
                                    s_out_i[0] = base + cutlass.Int32(2 * kk + 1)
                    else:
                        if cutlass.const_expr(use_v8):
                            fa = _load_f32x8_addr(addr)
                        else:
                            fa = _load_f32x4_addr(addr)
                        for kk in cutlass.range_constexpr(vec_elems):
                            if fa[kk] == tau_k:
                                acc = acc + cutlass.Int32(1)
                                if acc == target:
                                    s_out_i[0] = base + cutlass.Int32(kk)
                cute.arch.sync_threads()
                found = cutlass.Int32(1)
            else:
                running = running + tile_tot
            tile = tile + cutlass.Int32(block_threads)

        cute.arch.sync_threads()
        return s_out_i[0]

    @cute.jit
    def _collect_topp_candidates_to_smem(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        low_raw: cutlass.Float32,
        low_idx: cutlass.Int32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """256-bit SIMD-skipped collect of <= 512 candidate tokens into SMEM."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4

        if tidx == cutlass.Int32(0):
            s_out_i[2] = cutlass.Int32(0)
        cute.arch.sync_threads()

        v = tidx
        if cutlass.const_expr(self.is_bf16):
            while v < n_vecs:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if ma >= low_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        idx_lo = base + cutlass.Int32(2 * kk)
                        if (f_lo > low_raw) or ((f_lo == low_raw) and (idx_lo < low_idx)):
                            pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                            if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                s_cand_val[pos] = f_lo; s_cand_idx[pos] = idx_lo
                        idx_hi = base + cutlass.Int32(2 * kk + 1)
                        if (f_hi > low_raw) or ((f_hi == low_raw) and (idx_hi < low_idx)):
                            pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                            if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                s_cand_val[pos] = f_hi; s_cand_idx[pos] = idx_hi
                v = v + cutlass.Int32(block_threads)
        else:
            while v < n_vecs:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if ma >= low_raw:
                    base = v * cutlass.Int32(vec_elems)
                    for kk in cutlass.range_constexpr(vec_elems):
                        raw = fa[kk]
                        idx = base + cutlass.Int32(kk)
                        if (raw > low_raw) or ((raw == low_raw) and (idx < low_idx)):
                            pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                            if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                s_cand_val[pos] = raw; s_cand_idx[pos] = idx
                v = v + cutlass.Int32(block_threads)
        cute.arch.sync_threads()

        nc = s_out_i[2]
        if nc > cutlass.Int32(TOPP_MAX_TOPK_SMEM):
            nc = cutlass.Int32(TOPP_MAX_TOPK_SMEM)
        return nc

    @cute.jit
    def _sort_and_sample_topp_smem(
        self,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        P_target: cutlass.Float32,
        u_sample: cutlass.Float32,
        argmax_idx: cutlass.Int32,
        nc: cutlass.Int32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
    ) -> cutlass.Int32:
        """Deterministic bitonic sort + exact top-p nucleus draw over nc candidates in SMEM."""
        if nc > cutlass.Int32(1):
            _bitonic_sort_desc(s_cand_val, s_cand_idx, nc, tidx, block_threads)

        t_i = tidx
        while t_i < nc:
            s_cand_val[t_i] = cute.arch.exp2((s_cand_val[t_i] - M) * scale)
            t_i = t_i + cutlass.Int32(block_threads)
        cute.arch.sync_threads()

        if tidx == cutlass.Int32(0):
            if nc <= cutlass.Int32(0):
                s_out_i[3] = argmax_idx
            else:
                m_s = cutlass.Float32(0.0)
                m_keep = nc
                jj = cutlass.Int32(0)
                reached = cutlass.Int32(0)
                while (jj < nc) and (reached == cutlass.Int32(0)):
                    m_s = m_s + s_cand_val[jj]
                    if m_s >= P_target:
                        m_keep = jj + cutlass.Int32(1)
                        reached = cutlass.Int32(1)
                    jj = jj + cutlass.Int32(1)
                u_m = u_sample * m_s
                acc = cutlass.Float32(0.0)
                win = m_keep - cutlass.Int32(1)
                jj = cutlass.Int32(0)
                picked = cutlass.Int32(0)
                while (jj < m_keep) and (picked == cutlass.Int32(0)):
                    acc = acc + s_cand_val[jj]
                    if acc > u_m:
                        win = jj
                        picked = cutlass.Int32(1)
                    jj = jj + cutlass.Int32(1)
                s_out_i[3] = s_cand_idx[win] if win >= cutlass.Int32(0) else argmax_idx
        cute.arch.sync_threads()
        return s_out_i[3]

    @cute.jit
    def _collect_sort_sample_topp_smem(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        low_raw: cutlass.Float32,
        low_idx: cutlass.Int32,
        P_target: cutlass.Float32,
        u_sample: cutlass.Float32,
        argmax_idx: cutlass.Int32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """256-bit SIMD-skipped collect (<= 512 tokens) + bitonic sort + exact top-p draw."""
        nc = self._collect_topp_candidates_to_smem(
            row_ptr, n_vecs, low_raw, low_idx, s_cand_val, s_cand_idx, s_out_i, tidx, block_threads, use_v8
        )
        return self._sort_and_sample_topp_smem(
            M, scale, P_target, u_sample, argmax_idx, nc, s_cand_val, s_cand_idx, s_out_i, tidx, block_threads
        )

    @cute.jit
    def _rejection_loop_from_bracket(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        P_target: cutlass.Float32,
        argmax_idx: cutlass.Int32,
        u0_bits: cutlass.Uint32,
        low_raw_init: cutlass.Float32,
        low_idx_init: cutlass.Int32,
        high_raw_init: cutlass.Float32,
        start_round: cutlass.Int32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_i2: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """Zero-spill 256-bit dual-pivot rejection loop with instant tie & SMEM-collect exits."""
        low_raw = low_raw_init
        low_idx = low_idx_init
        high_raw = high_raw_init
        accepted = cutlass.Int32(0)
        result_tok = argmax_idx
        rnd = start_round

        while (accepted == cutlass.Int32(0)) and (rnd < cutlass.Int32(32)):
            u_r = _u32_to_f32(u0_bits) if rnd == cutlass.Int32(0) else _next_u01(u0_bits, rnd)
            self._sample_active_range_fast(
                row_ptr, cutlass.Int32(0), n_vecs, M, scale, low_raw, low_idx,
                u_r, False, cutlass.Float32(0.0),
                s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx, block_threads, use_v8,
            )
            c_idx = s_out_i[0]
            c_raw = s_out_f[0]

            if (c_idx < cutlass.Int32(0)) or (c_idx == argmax_idx):
                result_tok = argmax_idx
                accepted = cutlass.Int32(1)
            else:
                piv1_raw = cutlass.Float32(0.5) * c_raw + cutlass.Float32(0.5) * high_raw
                if c_raw >= high_raw:
                    piv1_raw = c_raw
                self._verify_dual_pivot_full(
                    row_ptr, n_vecs, M, scale, c_raw, c_idx, piv1_raw,
                    s_warp_f, s_warp_f2, s_warp_i, s_warp_i2, s_out_f, s_out_i, tidx, block_threads, use_v8,
                )
                m0 = s_out_f[0]
                m1 = s_out_f[1]
                c0 = s_out_i[0]
                c1 = s_out_i[1]

                if m0 < P_target:
                    result_tok = c_idx
                    accepted = cutlass.Int32(1)
                elif c_raw == M:
                    k_tie = cutlass.Int32(P_target)
                    if cutlass.Float32(k_tie) < P_target:
                        k_tie = k_tie + cutlass.Int32(1)
                    if k_tie < cutlass.Int32(1):
                        k_tie = cutlass.Int32(1)
                    u_n = _next_u01(u0_bits, rnd + cutlass.Int32(1))
                    rank_1 = cutlass.Int32(u_n * cutlass.Float32(k_tie)) + cutlass.Int32(1)
                    if rank_1 > k_tie:
                        rank_1 = k_tie
                    result_tok = self._find_kth_tie_idx(
                        row_ptr, n_vecs, M, rank_1, s_warp_i, s_out_i, tidx, block_threads, use_v8
                    )
                    accepted = cutlass.Int32(1)
                else:
                    use_p1 = m1 >= P_target
                    sel_cnt = c1 if use_p1 else c0
                    new_lo = piv1_raw if use_p1 else c_raw
                    new_lo_idx = cutlass.Int32(-1) if use_p1 else c_idx
                    if sel_cnt <= cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                        u_n = _next_u01(u0_bits, rnd + cutlass.Int32(1))
                        result_tok = self._collect_sort_sample_topp_smem(
                            row_ptr, n_vecs, M, scale, new_lo, new_lo_idx, P_target, u_n, argmax_idx,
                            s_cand_val, s_cand_idx, s_out_i, tidx, block_threads, use_v8,
                        )
                        accepted = cutlass.Int32(1)
                    else:
                        low_raw = new_lo
                        low_idx = new_lo_idx
                        if not use_p1:
                            high_raw = piv1_raw
            rnd = rnd + cutlass.Int32(1)

        return result_tok

    @cute.jit
    def _resolve_topp_from_5piv(
        self,
        row_ptr: cutlass.Int64,
        row_id: cutlass.Int32,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        P_target: cutlass.Float32,
        argmax_idx: cutlass.Int32,
        c_idx: cutlass.Int32,
        c_raw: cutlass.Float32,
        use_p4_col: cutlass.Int32,
        u0_bits: cutlass.Uint32,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_i2: cute.Tensor,
        s_piv_m: cute.Tensor,
        s_piv_c: cute.Tensor,
        s_piv_p: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """Resolve top-p from K3 5-pivot totals + zero-scan pre-gathered ws_cand fast path."""
        res_tok = c_idx
        if s_piv_m[0] >= P_target:
            if c_raw == M:
                k_tie = cutlass.Int32(P_target)
                if cutlass.Float32(k_tie) < P_target:
                    k_tie = k_tie + cutlass.Int32(1)
                if k_tie < cutlass.Int32(1):
                    k_tie = cutlass.Int32(1)
                u1 = _next_u01(u0_bits, cutlass.Int32(1))
                rank_1 = cutlass.Int32(u1 * cutlass.Float32(k_tie)) + cutlass.Int32(1)
                if rank_1 > k_tie:
                    rank_1 = k_tie
                res_tok = self._find_kth_tie_idx(
                    row_ptr, n_vecs, M, rank_1, s_warp_i, s_out_i, tidx, block_threads, use_v8
                )
            else:
                if tidx == cutlass.Int32(0):
                    col_j = cutlass.Int32(4) if use_p4_col != cutlass.Int32(0) else cutlass.Int32(0)
                    if (
                        (s_piv_m[col_j] >= P_target)
                        and (s_piv_c[col_j] > cutlass.Int32(0))
                        and (s_piv_c[col_j] <= cutlass.Int32(TOPP_MAX_TOPK_SMEM))
                    ):
                        s_out_i[0] = cutlass.Int32(-1)
                        s_out_i[1] = s_piv_c[col_j]
                    else:
                        sel_j = cutlass.Int32(0)
                        if s_piv_m[1] >= P_target:
                            sel_j = cutlass.Int32(1)
                        elif s_piv_m[2] >= P_target:
                            sel_j = cutlass.Int32(2)
                        elif s_piv_m[3] >= P_target:
                            sel_j = cutlass.Int32(3)
                        elif s_piv_m[4] >= P_target:
                            sel_j = cutlass.Int32(4)
                        s_out_i[0] = sel_j
                        s_out_i[1] = s_piv_c[sel_j]
                        if sel_j > cutlass.Int32(0):
                            s_out_f[0] = s_piv_p[sel_j]
                            s_out_f[1] = M if sel_j == cutlass.Int32(1) else s_piv_p[sel_j - cutlass.Int32(1)]
                        else:
                            s_out_f[0] = c_raw
                            s_out_f[1] = s_piv_p[4]
                cute.arch.sync_threads()
                sel_j = s_out_i[0]
                sel_cnt = s_out_i[1]

                if sel_cnt <= cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                    u1 = _next_u01(u0_bits, cutlass.Int32(1))
                    nc = sel_cnt
                    if sel_j < cutlass.Int32(0):
                        row_off = row_id * cutlass.Int32(TOPP_MAX_TOPK_SMEM)
                        ci = tidx
                        while ci < sel_cnt:
                            s_cand_val[ci] = ws_f32[cutlass.Int32(_WS_F32_CAND_VAL) + row_off + ci]
                            s_cand_idx[ci] = ws_i32[cutlass.Int32(_WS_I32_CAND_IDX) + row_off + ci]
                            ci = ci + cutlass.Int32(block_threads)
                        cute.arch.sync_threads()
                    else:
                        low_raw = s_out_f[0]
                        low_idx = cutlass.Int32(-1) if sel_j > cutlass.Int32(0) else c_idx
                        nc = self._collect_topp_candidates_to_smem(
                            row_ptr, n_vecs, low_raw, low_idx, s_cand_val, s_cand_idx, s_out_i,
                            tidx, block_threads, use_v8,
                        )
                    res_tok = self._sort_and_sample_topp_smem(
                        M, scale, P_target, u1, argmax_idx, nc, s_cand_val, s_cand_idx, s_out_i, tidx, block_threads,
                    )
                else:
                    low_raw = s_out_f[0]
                    high_raw = s_out_f[1]
                    low_idx = cutlass.Int32(-1) if sel_j > cutlass.Int32(0) else c_idx
                    res_tok = self._rejection_loop_from_bracket(
                        row_ptr, n_vecs, M, scale, P_target, argmax_idx, u0_bits,
                        low_raw, low_idx, high_raw, cutlass.Int32(1),
                        s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                        s_out_i, s_out_f, tidx, block_threads, use_v8,
                    )
        return res_tok

    # -----------------------------------------------------------------------
    # Shared Single-CTA Pure Top-P Core (512 threads = 16 zero-barrier chunks)
    # -----------------------------------------------------------------------

    @cute.jit
    def _single_cta_topp_core(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        is_greedy: cutlass.Boolean,
        scale: cutlass.Float32,
        p_val: cutlass.Float32,
        u: cutlass.Float32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_warp_u64: cute.Tensor,
        s_warp_m: cute.Tensor,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_i2: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """Zero-spill multi-warp 256-bit Pass 1 + narrow draw + dual-pivot verify & exact resolution."""
        n_warps: cutlass.Constexpr[int] = block_threads // 32
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        u0_bits = _f32_to_u32(u)

        vecs_per_warp = (n_vecs + cutlass.Int32(n_warps - 1)) // cutlass.Int32(n_warps)
        ws = wid * vecs_per_warp
        we = ws + vecs_per_warp
        if ws > n_vecs:
            ws = n_vecs
        if we > n_vecs:
            we = n_vecs

        m_loc, idx_loc, z_loc = self._pass1_scan_range(
            row_ptr, ws, we, cutlass.Int32(32), lane, scale, is_greedy, use_v8
        )
        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        m_w = _unpack_val(p64)
        z_sc = (
            z_loc * cute.arch.exp2((m_loc - m_w) * scale)
            if (m_loc > cutlass.Float32(-float("inf"))) and (m_w < cutlass.Float32(float("inf")))
            else cutlass.Float32(0.0)
        )
        z_w = _warp_sum_f32(z_sc)
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
            s_warp_m[wid] = m_w
            s_warp_f[wid] = z_w
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(n_warps) else cutlass.Uint64(0)
            gp = _warp_max_u64_width(wp, n_warps)
            M_g = _unpack_val(gp)
            am_g = _unpack_idx(gp)

            wm = s_warp_m[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(-float("inf"))
            wz = s_warp_f[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
            chunk_m = (
                wz * cute.arch.exp2((wm - M_g) * scale)
                if (lane < cutlass.Int32(n_warps))
                and (wm > cutlass.Float32(-float("inf")))
                and (M_g < cutlass.Float32(float("inf")))
                else cutlass.Float32(0.0)
            )
            chunk_cdf = _warp_inclusive_scan_f32(chunk_m, lane)
            Z_g = cute.arch.shuffle_sync(chunk_cdf, cutlass.Int32(n_warps - 1))
            u_target = u * Z_g
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (chunk_cdf > u_target))
            nz_mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(n_warps)) and (chunk_m > cutlass.Float32(0.0)))
            last_nz = _last_set_lane(nz_mask) if nz_mask != cutlass.Int32(0) else cutlass.Int32(0)
            w_win_i = _first_set_lane(mask) if mask != cutlass.Int32(0) else last_nz
            prev_cdf = (
                cute.arch.shuffle_sync(chunk_cdf, w_win_i - cutlass.Int32(1))
                if w_win_i > cutlass.Int32(0)
                else cutlass.Float32(0.0)
            )
            if lane == cutlass.Int32(0):
                s_out_f[0] = M_g
                s_out_f[1] = Z_g
                s_out_f[2] = u_target - prev_cdf
                s_out_i[0] = am_g
                s_out_i[1] = w_win_i
        cute.arch.sync_threads()

        M = s_out_f[0]
        Z = s_out_f[1]
        rem_u = s_out_f[2]
        argmax_idx = s_out_i[0]
        w_win = s_out_i[1]

        res_tok = argmax_idx if M > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
        early_exit = (
            is_greedy
            or (M == cutlass.Float32(-float("inf")))
            or (M == cutlass.Float32(float("inf")))
            or ((cutlass.Float32(1.0) >= (p_val * Z)) and (p_val < cutlass.Float32(1.0)))
        )

        if not early_exit:
            cw_s = w_win * vecs_per_warp
            cw_e = cw_s + vecs_per_warp
            if cw_s > n_vecs:
                cw_s = n_vecs
            if cw_e > n_vecs:
                cw_e = n_vecs

            self._scan_narrow_chunk_for_cand(
                row_ptr, cw_s, cw_e, M, scale,
                cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), rem_u,
                s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx, block_threads, use_v8,
            )
            c_idx = s_out_i[0]
            c_raw = s_out_f[0]

            if (p_val >= cutlass.Float32(1.0)) or (c_idx == argmax_idx) or (c_idx < cutlass.Int32(0)):
                res_tok = c_idx if c_idx >= cutlass.Int32(0) else argmax_idx
            else:
                P_target = p_val * Z
                piv1_raw = cutlass.Float32(0.5) * c_raw + cutlass.Float32(0.5) * M
                if c_raw >= M:
                    piv1_raw = c_raw
                self._verify_dual_pivot_full(
                    row_ptr, n_vecs, M, scale, c_raw, c_idx, piv1_raw,
                    s_warp_f, s_warp_f2, s_warp_i, s_warp_i2, s_out_f, s_out_i, tidx, block_threads, use_v8,
                )
                m0 = s_out_f[0]
                m1 = s_out_f[1]
                c0 = s_out_i[0]
                c1 = s_out_i[1]

                if m0 < P_target:
                    res_tok = c_idx
                elif c_raw == M:
                    k_tie = cutlass.Int32(P_target)
                    if cutlass.Float32(k_tie) < P_target:
                        k_tie = k_tie + cutlass.Int32(1)
                    if k_tie < cutlass.Int32(1):
                        k_tie = cutlass.Int32(1)
                    u1 = _next_u01(u0_bits, cutlass.Int32(1))
                    rank_1 = cutlass.Int32(u1 * cutlass.Float32(k_tie)) + cutlass.Int32(1)
                    if rank_1 > k_tie:
                        rank_1 = k_tie
                    res_tok = self._find_kth_tie_idx(
                        row_ptr, n_vecs, M, rank_1, s_warp_i, s_out_i, tidx, block_threads, use_v8
                    )
                else:
                    use_p1 = m1 >= P_target
                    sel_cnt = c1 if use_p1 else c0
                    low_raw = piv1_raw if use_p1 else c_raw
                    low_idx = cutlass.Int32(-1) if use_p1 else c_idx
                    high_raw = M if use_p1 else piv1_raw
                    if sel_cnt <= cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                        u1 = _next_u01(u0_bits, cutlass.Int32(1))
                        res_tok = self._collect_sort_sample_topp_smem(
                            row_ptr, n_vecs, M, scale, low_raw, low_idx, P_target, u1, argmax_idx,
                            s_cand_val, s_cand_idx, s_out_i, tidx, block_threads, use_v8,
                        )
                    else:
                        res_tok = self._rejection_loop_from_bracket(
                            row_ptr, n_vecs, M, scale, P_target, argmax_idx, u0_bits,
                            low_raw, low_idx, high_raw, cutlass.Int32(1),
                            s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                            s_out_i, s_out_f, tidx, block_threads, use_v8,
                        )
        return res_tok

    # -----------------------------------------------------------------------
    # Path A: Pure top_p Single-CTA (B >= 96) & Lock-Free 4-Stage Split-V (B < 96)
    # -----------------------------------------------------------------------

    @cute.jit
    def _single_cta_topp_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        n_warps: cutlass.Constexpr[int] = block_threads // 32
        smem = SmemAllocator()
        s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((n_warps,)), byte_alignment=16)
        s_warp_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_i2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()

        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        u = _clamp_u01(uniform_rand[row_id])
        is_greedy = (not (temp > cutlass.Float32(0.0))) or (not (p_val > cutlass.Float32(0.0)))
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        res_tok = self._single_cta_topp_core(
            row_ptr, n_vecs, is_greedy, scale, p_val, u,
            s_cand_val, s_cand_idx, s_warp_u64, s_warp_m,
            s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
            s_out_i, s_out_f, tidx, block_threads, use_v8,
        )
        if tidx == cutlass.Int32(0):
            out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _split_k1_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        splits: cutlass.Int32,
        has_top_k_arg: cutlass.Constexpr[bool],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Lock-free Split-V K1 (S*B CTAs, 256 thr): 256-bit online softmax (m_s, idx_s, z_s)."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((self.split_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_warps,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        is_greedy = (not (temp > cutlass.Float32(0.0))) or (not (p_val > cutlass.Float32(0.0)))
        skip_z = is_greedy
        if cutlass.const_expr(has_top_k_arg):
            k_val = top_k[row_id]
            is_greedy = is_greedy or (k_val == cutlass.Int32(1))
            skip_z = is_greedy or ((k_val > cutlass.Int32(1)) and (k_val < V))
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
        v_start = split_id * vecs_per_split
        v_end = v_start + vecs_per_split
        if v_end > n_vecs:
            v_end = n_vecs

        m_loc, idx_loc, z_loc = self._pass1_scan_range(
            row_ptr, v_start, v_end, cutlass.Int32(self.split_threads), tidx, scale, skip_z, use_v8
        )

        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(self.split_warps) else cutlass.Uint64(0)
            bp = _warp_max_u64_width(wp, self.split_warps)
            if lane == cutlass.Int32(0):
                s_warp_u64[0] = bp
        cute.arch.sync_threads()

        slice_p64 = s_warp_u64[0]
        m_s = _unpack_val(slice_p64)
        idx_s = _unpack_idx(slice_p64)

        z_scaled = (
            z_loc * cute.arch.exp2((m_loc - m_s) * scale)
            if (not skip_z) and (m_loc > cutlass.Float32(-float("inf"))) and (m_s < cutlass.Float32(float("inf")))
            else cutlass.Float32(0.0)
        )
        z_w = _warp_sum_f32(z_scaled)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = z_w
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            zw = s_warp_f[lane] if lane < cutlass.Int32(self.split_warps) else cutlass.Float32(0.0)
            z_s = _warp_sum_f32(zw)
            if lane == cutlass.Int32(0):
                slot = row_id * splits + split_id
                ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot] = m_s
                ws_f32[cutlass.Int32(_WS_F32_SLICE_Z) + slot] = z_s
                ws_i32[cutlass.Int32(_WS_I32_SLICE_IDX) + slot] = idx_s

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _split_k2_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        splits: cutlass.Int32,
        has_top_k_arg: cutlass.Constexpr[bool],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Lock-free Split-V K2 (B CTAs, 1024 thr): reduce S slices + fast narrow Round-0 draw."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)
        s_flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        u = _clamp_u01(uniform_rand[row_id])
        is_greedy = (not (temp > cutlass.Float32(0.0))) or (not (p_val > cutlass.Float32(0.0)))
        row_has_topk = cutlass.Boolean(False)
        if cutlass.const_expr(has_top_k_arg):
            k_val = top_k[row_id]
            is_greedy = is_greedy or (k_val == cutlass.Int32(1))
            row_has_topk = (k_val > cutlass.Int32(1)) and (k_val < V)
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        if wid == cutlass.Int32(0):
            best_p = cutlass.Uint64(0)
            si = lane
            while si < splits:
                slot = row_id * splits + si
                ms = ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot]
                ixs = ws_i32[cutlass.Int32(_WS_I32_SLICE_IDX) + slot]
                cp = _pack_val_idx(ms, ixs)
                if cp > best_p:
                    best_p = cp
                si = si + cutlass.Int32(32)
            best_p = _warp_max_u64(best_p)
            M_g = _unpack_val(best_p)
            am_g = _unpack_idx(best_p)

            z_lo = cutlass.Float32(0.0)
            z_hi = cutlass.Float32(0.0)
            if (not row_has_topk) and (M_g > cutlass.Float32(-float("inf"))) and (M_g < cutlass.Float32(float("inf"))):
                if lane < splits:
                    slot0 = row_id * splits + lane
                    ms0 = ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot0]
                    zs0 = ws_f32[cutlass.Int32(_WS_F32_SLICE_Z) + slot0]
                    if ms0 > cutlass.Float32(-float("inf")):
                        z_lo = zs0 * cute.arch.exp2((ms0 - M_g) * scale)
                s1 = lane + cutlass.Int32(32)
                if s1 < splits:
                    slot1 = row_id * splits + s1
                    ms1 = ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot1]
                    zs1 = ws_f32[cutlass.Int32(_WS_F32_SLICE_Z) + slot1]
                    if ms1 > cutlass.Float32(-float("inf")):
                        z_hi = zs1 * cute.arch.exp2((ms1 - M_g) * scale)

            cdf_lo = _warp_inclusive_scan_f32(z_lo, lane)
            tot_lo = cute.arch.shuffle_sync(cdf_lo, cutlass.Int32(31))
            cdf_hi = tot_lo + _warp_inclusive_scan_f32(z_hi, lane)
            Z_g = cute.arch.shuffle_sync(cdf_hi, cutlass.Int32(31))

            u_target = u * Z_g
            s_win = splits - cutlass.Int32(1)
            prev_m = cutlass.Float32(0.0)
            mask_lo = cute.arch.vote_ballot_sync((lane < splits) and (cdf_lo > u_target))
            if mask_lo != cutlass.Int32(0):
                s_win = _first_set_lane(mask_lo)
                prev_m = cute.arch.shuffle_sync(cdf_lo, s_win - cutlass.Int32(1)) if s_win > cutlass.Int32(0) else cutlass.Float32(0.0)
            else:
                mask_hi = cute.arch.vote_ballot_sync(((lane + cutlass.Int32(32)) < splits) and (cdf_hi > u_target))
                if mask_hi != cutlass.Int32(0):
                    l_win = _first_set_lane(mask_hi)
                    s_win = cutlass.Int32(32) + l_win
                    prev_m = cute.arch.shuffle_sync(cdf_hi, l_win - cutlass.Int32(1)) if l_win > cutlass.Int32(0) else tot_lo
                else:
                    if splits <= cutlass.Int32(32):
                        prev_m = cute.arch.shuffle_sync(cdf_lo, splits - cutlass.Int32(2)) if splits > cutlass.Int32(1) else cutlass.Float32(0.0)
                    else:
                        prev_m = cute.arch.shuffle_sync(cdf_hi, splits - cutlass.Int32(34)) if splits > cutlass.Int32(33) else tot_lo

            if lane == cutlass.Int32(0):
                early = (
                    is_greedy
                    or (M_g == cutlass.Float32(-float("inf")))
                    or (M_g == cutlass.Float32(float("inf")))
                    or ((not row_has_topk) and (cutlass.Float32(1.0) >= (p_val * Z_g)) and (p_val < cutlass.Float32(1.0)))
                )
                ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id] = M_g
                ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id] = Z_g
                ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id] = am_g

                s_out_f[0] = M_g
                s_out_f[1] = u_target - prev_m
                s_out_i[0] = am_g
                s_out_i[1] = s_win
                if early:
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(1)
                    out_tokens[row_id] = am_g if M_g > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
                    s_flag[0] = cutlass.Int32(1)
                elif row_has_topk:
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(0)
                    s_flag[0] = cutlass.Int32(1)
                else:
                    s_flag[0] = cutlass.Int32(0)
        cute.arch.sync_threads()

        if s_flag[0] == cutlass.Int32(0):
            M_g = s_out_f[0]
            rem_u = s_out_f[1]
            am_g = s_out_i[0]
            s_win = s_out_i[1]
            vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
            sw_start = s_win * vecs_per_split
            sw_end = sw_start + vecs_per_split
            if sw_end > n_vecs:
                sw_end = n_vecs

            if (sw_end - sw_start) > cutlass.Int32(2048):
                self._sample_active_range_fast(
                    row_ptr, sw_start, sw_end, M_g, scale,
                    cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32),
                    cutlass.Float32(0.0), True, rem_u,
                    s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx, self.split_row_threads, use_v8,
                )
            else:
                self._scan_narrow_chunk_for_cand(
                    row_ptr, sw_start, sw_end, M_g, scale,
                    cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), rem_u,
                    s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx, self.split_row_threads, use_v8,
                )

            if tidx == cutlass.Int32(0):
                c_idx = s_out_i[0]
                c_raw = s_out_f[0]
                if (p_val >= cutlass.Float32(1.0)) or (c_idx == am_g) or (c_idx < cutlass.Int32(0)):
                    out_tokens[row_id] = c_idx if c_idx >= cutlass.Int32(0) else am_g
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(1)
                else:
                    ws_i32[cutlass.Int32(_WS_I32_META_CAND_IDX) + row_id] = c_idx
                    ws_f32[cutlass.Int32(_WS_F32_META_CAND_RAW) + row_id] = c_raw
                    ws_i32[cutlass.Int32(_WS_I32_META_CAND_CNT) + row_id] = cutlass.Int32(0)
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _split_k3_topp_step(
        self,
        row_ptr: cutlass.Int64,
        row_id: cutlass.Int32,
        slot8: cutlass.Int32,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        s_piv_m: cute.Tensor,
        s_piv_c: cute.Tensor,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_cand_cnt: cute.Tensor,
        tidx: cutlass.Int32,
        use_v8: cutlass.Constexpr[bool],
    ):
        """K3 pure-top-p slice verify + parallel candidate gather into ws_cand."""
        c_raw = ws_f32[cutlass.Int32(_WS_F32_META_CAND_RAW) + row_id]
        c_idx = ws_i32[cutlass.Int32(_WS_I32_META_CAND_IDX) + row_id]
        p1, p2, p3, p4, use_p4_col = _compute_4_pivots_smart(M, c_raw, scale)
        self._verify_5_pivots_slice(
            row_ptr, v_start, v_end, M, scale, c_raw, c_idx,
            p1, p2, p3, p4, use_p4_col,
            s_piv_m, s_piv_c, s_cand_val, s_cand_idx, s_cand_cnt, tidx, use_v8,
        )
        if tidx < cutlass.Int32(5):
            ws_f32[cutlass.Int32(_WS_F32_SLICE_PIV_M) + slot8 + tidx] = s_piv_m[tidx]
            ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV_C) + slot8 + tidx] = s_piv_c[tidx]
        exact_loc = s_piv_c[4] if use_p4_col != cutlass.Int32(0) else s_piv_c[0]
        if (exact_loc > cutlass.Int32(0)) and (exact_loc <= cutlass.Int32(TOPP_MAX_TOPK_SMEM)):
            if tidx == cutlass.Int32(0):
                s_cand_cnt[1] = cute.arch.atomic_add(
                    ws_i32.iterator + cutlass.Int32(_WS_I32_META_CAND_CNT) + row_id,
                    exact_loc,
                )
            cute.arch.sync_threads()
            base_c = s_cand_cnt[1]
            if (base_c + exact_loc) <= cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                row_off = row_id * cutlass.Int32(TOPP_MAX_TOPK_SMEM) + base_c
                ci = tidx
                while ci < exact_loc:
                    ws_f32[cutlass.Int32(_WS_F32_CAND_VAL) + row_off + ci] = s_cand_val[ci]
                    ws_i32[cutlass.Int32(_WS_I32_CAND_IDX) + row_off + ci] = s_cand_idx[ci]
                    ci = ci + cutlass.Int32(self.split_threads)

    @cute.jit
    def _split_k3_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        splits: cutlass.Int32,
        has_top_k_arg: cutlass.Constexpr[bool],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Lock-free Split-V K3 (S*B CTAs, 256 thr): parallel 5-pivot verify+gather or 8-pivot top-k count."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_piv_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_warps * 5,)), byte_alignment=16)
        s_piv_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.split_warps * 8,)), byte_alignment=16)
        s_cand_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()

        if ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] == cutlass.Int32(0):
            elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
            row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

            M = ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id]
            temp = temperatures[row_id]
            scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

            vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
            v_start = split_id * vecs_per_split
            v_end = v_start + vecs_per_split
            if v_end > n_vecs:
                v_end = n_vecs
            slot8 = (row_id * splits + split_id) * cutlass.Int32(8)

            if cutlass.const_expr(has_top_k_arg):
                k_val = top_k[row_id]
                row_has_topk = (k_val > cutlass.Int32(1)) and (k_val < V)
                if row_has_topk:
                    if scale > cutlass.Float32(0.0):
                        inv_s = cutlass.Float32(1.0) / scale
                        if inv_s < cutlass.Float32(1e35):
                            p0 = M - cutlass.Float32(1.0) * inv_s
                            p1 = M - cutlass.Float32(2.2) * inv_s
                            p2 = M - cutlass.Float32(3.8) * inv_s
                            p3 = M - cutlass.Float32(6.0) * inv_s
                            p4 = M - cutlass.Float32(9.0) * inv_s
                            p5 = M - cutlass.Float32(12.5) * inv_s
                            p6 = M - cutlass.Float32(16.5) * inv_s
                            p7 = M - cutlass.Float32(21.0) * inv_s
                            self._count_8_pivots_slice(
                                row_ptr, v_start, v_end, p0, p1, p2, p3, p4, p5, p6, p7,
                                s_piv_c, tidx, self.split_threads, use_v8,
                            )
                            if tidx < cutlass.Int32(8):
                                ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV_C) + slot8 + tidx] = s_piv_c[tidx]
                else:
                    self._split_k3_topp_step(
                        row_ptr, row_id, slot8, v_start, v_end, M, scale, ws_f32, ws_i32,
                        s_piv_m, s_piv_c, s_cand_val, s_cand_idx, s_cand_cnt, tidx, use_v8,
                    )
            else:
                self._split_k3_topp_step(
                    row_ptr, row_id, slot8, v_start, v_end, M, scale, ws_f32, ws_i32,
                    s_piv_m, s_piv_c, s_cand_val, s_cand_idx, s_cand_cnt, tidx, use_v8,
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _split_k4_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        splits: cutlass.Int32,
        has_top_k_arg: cutlass.Constexpr[bool],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Lock-free Split-V K4 (B CTAs, 1024 thr): reduce pivots + zero-spill exact resolution."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_warp_i2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.split_row_warps + 2,)), byte_alignment=16)
        s_piv_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
        s_piv_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.split_row_warps * 8,)), byte_alignment=16)
        s_piv_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()

        if ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] == cutlass.Int32(0):
            lane = tidx & cutlass.Int32(31)
            wid = tidx >> cutlass.Int32(5)
            elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
            row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

            M = ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id]
            Z = ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id]
            argmax_idx = ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id]

            temp = temperatures[row_id]
            p_val = top_p[row_id]
            u = _clamp_u01(uniform_rand[row_id])
            u0_bits = _f32_to_u32(u)
            scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

            if cutlass.const_expr(has_top_k_arg):
                k_val = top_k[row_id]
                row_has_topk = (k_val > cutlass.Int32(1)) and (k_val < V)
                if row_has_topk:
                    run_piv0 = cutlass.Int32(0)
                    if scale > cutlass.Float32(0.0):
                        inv_s = cutlass.Float32(1.0) / scale
                        if inv_s < cutlass.Float32(1e35):
                            run_piv0 = cutlass.Int32(1)
                            if tidx == cutlass.Int32(0):
                                s_piv_p[0] = M - cutlass.Float32(1.0) * inv_s
                                s_piv_p[1] = M - cutlass.Float32(2.2) * inv_s
                                s_piv_p[2] = M - cutlass.Float32(3.8) * inv_s
                                s_piv_p[3] = M - cutlass.Float32(6.0) * inv_s
                                s_piv_p[4] = M - cutlass.Float32(9.0) * inv_s
                                s_piv_p[5] = M - cutlass.Float32(12.5) * inv_s
                                s_piv_p[6] = M - cutlass.Float32(16.5) * inv_s
                                s_piv_p[7] = M - cutlass.Float32(21.0) * inv_s
                            if wid < cutlass.Int32(8):
                                c_acc = cutlass.Int32(0)
                                si = lane
                                while si < splits:
                                    s_off = (row_id * splits + si) * cutlass.Int32(8) + wid
                                    c_acc = c_acc + ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV_C) + s_off]
                                    si = si + cutlass.Int32(32)
                                c_acc = _warp_sum_i32(c_acc)
                                if lane == cutlass.Int32(0):
                                    s_piv_c[wid] = c_acc
                    cute.arch.sync_threads()

                    res_tok = self._finish_topk_from_piv0(
                        row_ptr, n_vecs, M, scale, p_val, k_val, u, argmax_idx, run_piv0,
                        s_cand_val, s_cand_idx,
                        s_warp_f, s_warp_f2, s_warp_i, s_warp_i2, s_piv_c, s_piv_p,
                        s_out_i, s_out_f, tidx, self.split_row_threads, use_v8,
                    )
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = res_tok
                else:
                    c_raw = ws_f32[cutlass.Int32(_WS_F32_META_CAND_RAW) + row_id]
                    c_idx = ws_i32[cutlass.Int32(_WS_I32_META_CAND_IDX) + row_id]
                    p1, p2, p3, p4, use_p4_col = _compute_4_pivots_smart(M, c_raw, scale)
                    if tidx == cutlass.Int32(0):
                        s_piv_p[0] = c_raw; s_piv_p[1] = p1; s_piv_p[2] = p2; s_piv_p[3] = p3; s_piv_p[4] = p4
                    if wid < cutlass.Int32(5):
                        m_acc = cutlass.Float32(0.0)
                        c_acc = cutlass.Int32(0)
                        si = lane
                        while si < splits:
                            s_off = (row_id * splits + si) * cutlass.Int32(8) + wid
                            m_acc = m_acc + ws_f32[cutlass.Int32(_WS_F32_SLICE_PIV_M) + s_off]
                            c_acc = c_acc + ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV_C) + s_off]
                            si = si + cutlass.Int32(32)
                        m_acc = _warp_sum_f32(m_acc)
                        c_acc = _warp_sum_i32(c_acc)
                        if lane == cutlass.Int32(0):
                            s_piv_m[wid] = m_acc
                            s_piv_c[wid] = c_acc
                    cute.arch.sync_threads()

                    res_tok = self._resolve_topp_from_5piv(
                        row_ptr, row_id, n_vecs, M, scale, p_val * Z, argmax_idx, c_idx, c_raw, use_p4_col, u0_bits,
                        ws_f32, ws_i32,
                        s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                        s_piv_m, s_piv_c, s_piv_p, s_out_i, s_out_f, tidx, self.split_row_threads, use_v8,
                    )
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = res_tok
            else:
                c_raw = ws_f32[cutlass.Int32(_WS_F32_META_CAND_RAW) + row_id]
                c_idx = ws_i32[cutlass.Int32(_WS_I32_META_CAND_IDX) + row_id]
                p1, p2, p3, p4, use_p4_col = _compute_4_pivots_smart(M, c_raw, scale)
                if tidx == cutlass.Int32(0):
                    s_piv_p[0] = c_raw; s_piv_p[1] = p1; s_piv_p[2] = p2; s_piv_p[3] = p3; s_piv_p[4] = p4
                if wid < cutlass.Int32(5):
                    m_acc = cutlass.Float32(0.0)
                    c_acc = cutlass.Int32(0)
                    si = lane
                    while si < splits:
                        s_off = (row_id * splits + si) * cutlass.Int32(8) + wid
                        m_acc = m_acc + ws_f32[cutlass.Int32(_WS_F32_SLICE_PIV_M) + s_off]
                        c_acc = c_acc + ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV_C) + s_off]
                        si = si + cutlass.Int32(32)
                    m_acc = _warp_sum_f32(m_acc)
                    c_acc = _warp_sum_i32(c_acc)
                    if lane == cutlass.Int32(0):
                        s_piv_m[wid] = m_acc
                        s_piv_c[wid] = c_acc
                cute.arch.sync_threads()

                res_tok = self._resolve_topp_from_5piv(
                    row_ptr, row_id, n_vecs, M, scale, p_val * Z, argmax_idx, c_idx, c_raw, use_p4_col, u0_bits,
                    ws_f32, ws_i32,
                    s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                    s_piv_m, s_piv_c, s_piv_p, s_out_i, s_out_f, tidx, self.split_row_threads, use_v8,
                )
                if tidx == cutlass.Int32(0):
                    out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Path B: Zero-Spill Flat-Predicated 256-bit 8-Pivot Octary Top-K + Top-P
    # -----------------------------------------------------------------------

    @cute.jit
    def _count_8_pivots_slice(
        self,
        row_ptr: cutlass.Int64,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        p0: cutlass.Float32,
        p1: cutlass.Float32,
        p2: cutlass.Float32,
        p3: cutlass.Float32,
        p4: cutlass.Float32,
        p5: cutlass.Float32,
        p6: cutlass.Float32,
        p7: cutlass.Float32,
        s_piv_c: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        """Flat-predicated 256-bit SIMD-skipped count of elements >= p0..p7 (zero CFG bloat)."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        c0 = cutlass.Int32(0); c1 = cutlass.Int32(0); c2 = cutlass.Int32(0); c3 = cutlass.Int32(0)
        c4 = cutlass.Int32(0); c5 = cutlass.Int32(0); c6 = cutlass.Int32(0); c7 = cutlass.Int32(0)

        v = v_start + tidx
        if cutlass.const_expr(self.is_bf16):
            while v < v_end:
                if cutlass.const_expr(use_v8):
                    wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                    ma = _max_bf16x2_8_to_f32(*wa)
                else:
                    wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                    ma = _max_bf16x2_4_to_f32(*wa)
                if (ma >= p7) and (ma > cutlass.Float32(-float("inf"))):
                    for kk in cutlass.range_constexpr(words_per_vec):
                        f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                        if (f_lo >= p7) and (f_lo > cutlass.Float32(-float("inf"))):
                            c7 = c7 + cutlass.Int32(1)
                            c6 = c6 + (cutlass.Int32(1) if f_lo >= p6 else cutlass.Int32(0))
                            c5 = c5 + (cutlass.Int32(1) if f_lo >= p5 else cutlass.Int32(0))
                            c4 = c4 + (cutlass.Int32(1) if f_lo >= p4 else cutlass.Int32(0))
                            c3 = c3 + (cutlass.Int32(1) if f_lo >= p3 else cutlass.Int32(0))
                            c2 = c2 + (cutlass.Int32(1) if f_lo >= p2 else cutlass.Int32(0))
                            c1 = c1 + (cutlass.Int32(1) if f_lo >= p1 else cutlass.Int32(0))
                            c0 = c0 + (cutlass.Int32(1) if f_lo >= p0 else cutlass.Int32(0))
                        if (f_hi >= p7) and (f_hi > cutlass.Float32(-float("inf"))):
                            c7 = c7 + cutlass.Int32(1)
                            c6 = c6 + (cutlass.Int32(1) if f_hi >= p6 else cutlass.Int32(0))
                            c5 = c5 + (cutlass.Int32(1) if f_hi >= p5 else cutlass.Int32(0))
                            c4 = c4 + (cutlass.Int32(1) if f_hi >= p4 else cutlass.Int32(0))
                            c3 = c3 + (cutlass.Int32(1) if f_hi >= p3 else cutlass.Int32(0))
                            c2 = c2 + (cutlass.Int32(1) if f_hi >= p2 else cutlass.Int32(0))
                            c1 = c1 + (cutlass.Int32(1) if f_hi >= p1 else cutlass.Int32(0))
                            c0 = c0 + (cutlass.Int32(1) if f_hi >= p0 else cutlass.Int32(0))
                v = v + cutlass.Int32(block_threads)
        else:
            while v < v_end:
                if cutlass.const_expr(use_v8):
                    fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                    ma = _max_f32_8(fa)
                else:
                    fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                    ma = _max_f32_4(fa)
                if (ma >= p7) and (ma > cutlass.Float32(-float("inf"))):
                    for kk in cutlass.range_constexpr(vec_elems):
                        raw = fa[kk]
                        if (raw >= p7) and (raw > cutlass.Float32(-float("inf"))):
                            c7 = c7 + cutlass.Int32(1)
                            c6 = c6 + (cutlass.Int32(1) if raw >= p6 else cutlass.Int32(0))
                            c5 = c5 + (cutlass.Int32(1) if raw >= p5 else cutlass.Int32(0))
                            c4 = c4 + (cutlass.Int32(1) if raw >= p4 else cutlass.Int32(0))
                            c3 = c3 + (cutlass.Int32(1) if raw >= p3 else cutlass.Int32(0))
                            c2 = c2 + (cutlass.Int32(1) if raw >= p2 else cutlass.Int32(0))
                            c1 = c1 + (cutlass.Int32(1) if raw >= p1 else cutlass.Int32(0))
                            c0 = c0 + (cutlass.Int32(1) if raw >= p0 else cutlass.Int32(0))
                v = v + cutlass.Int32(block_threads)

        c0 = _warp_sum_i32(c0); c1 = _warp_sum_i32(c1); c2 = _warp_sum_i32(c2); c3 = _warp_sum_i32(c3)
        c4 = _warp_sum_i32(c4); c5 = _warp_sum_i32(c5); c6 = _warp_sum_i32(c6); c7 = _warp_sum_i32(c7)
        if lane == cutlass.Int32(0):
            wb_off = wid * cutlass.Int32(8)
            s_piv_c[wb_off + cutlass.Int32(0)] = c0; s_piv_c[wb_off + cutlass.Int32(1)] = c1
            s_piv_c[wb_off + cutlass.Int32(2)] = c2; s_piv_c[wb_off + cutlass.Int32(3)] = c3
            s_piv_c[wb_off + cutlass.Int32(4)] = c4; s_piv_c[wb_off + cutlass.Int32(5)] = c5
            s_piv_c[wb_off + cutlass.Int32(6)] = c6; s_piv_c[wb_off + cutlass.Int32(7)] = c7
        cute.arch.sync_threads()

        if tidx < cutlass.Int32(8):
            tot = cutlass.Int32(0)
            for w_i in cutlass.range_constexpr(n_warps):
                tot = tot + s_piv_c[cutlass.Int32(w_i * 8) + tidx]
            s_piv_c[tidx] = tot
        cute.arch.sync_threads()

    @cute.jit
    def _finish_topk_from_piv0(
        self,
        row_ptr: cutlass.Int64,
        n_vecs: cutlass.Int32,
        M_raw: cutlass.Float32,
        scale: cutlass.Float32,
        p_val: cutlass.Float32,
        k_val: cutlass.Int32,
        u: cutlass.Float32,
        argmax_idx: cutlass.Int32,
        round0_valid: cutlass.Int32,
        s_cand_val: cute.Tensor,
        s_cand_idx: cute.Tensor,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_i2: cute.Tensor,
        s_piv_c: cute.Tensor,
        s_piv_p: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        """Resolve exact top-k + top-p (1 < k < V) using Round-0 counts + ordered-u32 octary search."""
        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        vec_bytes: cutlass.Constexpr[int] = 32 if use_v8 else 16
        vec_elems: cutlass.Constexpr[int] = vec_bytes // elem_bytes
        words_per_vec: cutlass.Constexpr[int] = vec_bytes // 4
        n_warps: cutlass.Constexpr[int] = block_threads // 32

        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        u0_bits = _f32_to_u32(u)

        lo_u = cutlass.Uint32(0x00800000)
        hi_u = _f32_to_ordered_u32(M_raw)
        found_fast = cutlass.Int32(0)
        fast_thresh = M_raw

        if round0_valid != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                sel_j = cutlass.Int32(-1)
                for j in cutlass.range_constexpr(8):
                    if (sel_j < cutlass.Int32(0)) and (s_piv_c[j] >= k_val):
                        sel_j = cutlass.Int32(j)
                if (sel_j >= cutlass.Int32(0)) and (s_piv_c[sel_j] <= cutlass.Int32(TOPP_MAX_TOPK_SMEM)):
                    s_out_i[0] = cutlass.Int32(1)
                    s_out_f[0] = s_piv_p[sel_j]
                else:
                    s_out_i[0] = cutlass.Int32(0)
                    if sel_j == cutlass.Int32(0):
                        pm = s_piv_p[0]
                        s_out_i[1] = cutlass.Int32(_f32_to_ordered_u32(pm)) if pm > cutlass.Float32(-float("inf")) else cutlass.Int32(0x00800000)
                        s_out_i[2] = cutlass.Int32(hi_u)
                    elif sel_j > cutlass.Int32(0):
                        pm_lo = s_piv_p[sel_j]
                        pm_hi = s_piv_p[sel_j - cutlass.Int32(1)]
                        s_out_i[1] = cutlass.Int32(_f32_to_ordered_u32(pm_lo)) if pm_lo > cutlass.Float32(-float("inf")) else cutlass.Int32(0x00800000)
                        s_out_i[2] = cutlass.Int32(_f32_to_ordered_u32(pm_hi)) if pm_hi > cutlass.Float32(-float("inf")) else cutlass.Int32(hi_u)
                    else:
                        pm7 = s_piv_p[7]
                        s_out_i[1] = cutlass.Int32(0x00800000)
                        s_out_i[2] = cutlass.Int32(_f32_to_ordered_u32(pm7)) if pm7 > cutlass.Float32(-float("inf")) else cutlass.Int32(hi_u)
            cute.arch.sync_threads()

            if s_out_i[0] == cutlass.Int32(1):
                found_fast = cutlass.Int32(1)
                fast_thresh = s_out_f[0]
            else:
                lo_u = cutlass.Uint32(s_out_i[1])
                hi_u = cutlass.Uint32(s_out_i[2])
                if lo_u > hi_u:
                    lo_u = hi_u

        oct_it = cutlass.Int32(0)
        while (found_fast == cutlass.Int32(0)) and (hi_u > (lo_u + cutlass.Uint32(1))) and (oct_it < cutlass.Int32(11)):
            span = hi_u - lo_u
            step = span // cutlass.Uint32(9)
            if step == cutlass.Uint32(0):
                step = cutlass.Uint32(1)
            u0 = hi_u - step if (hi_u - lo_u) > step else lo_u
            u1 = u0 - step if (u0 - lo_u) > step else lo_u
            u2 = u1 - step if (u1 - lo_u) > step else lo_u
            u3 = u2 - step if (u2 - lo_u) > step else lo_u
            u4 = u3 - step if (u3 - lo_u) > step else lo_u
            u5 = u4 - step if (u4 - lo_u) > step else lo_u
            u6 = u5 - step if (u5 - lo_u) > step else lo_u
            u7 = u6 - step if (u6 - lo_u) > step else lo_u

            p0 = _ordered_u32_to_f32(u0); p1 = _ordered_u32_to_f32(u1)
            p2 = _ordered_u32_to_f32(u2); p3 = _ordered_u32_to_f32(u3)
            p4 = _ordered_u32_to_f32(u4); p5 = _ordered_u32_to_f32(u5)
            p6 = _ordered_u32_to_f32(u6); p7 = _ordered_u32_to_f32(u7)
            if tidx == cutlass.Int32(0):
                s_piv_p[0] = p0; s_piv_p[1] = p1; s_piv_p[2] = p2; s_piv_p[3] = p3
                s_piv_p[4] = p4; s_piv_p[5] = p5; s_piv_p[6] = p6; s_piv_p[7] = p7
            self._count_8_pivots_slice(
                row_ptr, cutlass.Int32(0), n_vecs, p0, p1, p2, p3, p4, p5, p6, p7,
                s_piv_c, tidx, block_threads, use_v8,
            )

            if tidx == cutlass.Int32(0):
                sel_j = cutlass.Int32(-1)
                for j in cutlass.range_constexpr(8):
                    if (sel_j < cutlass.Int32(0)) and (s_piv_c[j] >= k_val):
                        sel_j = cutlass.Int32(j)
                if (sel_j >= cutlass.Int32(0)) and (s_piv_c[sel_j] <= cutlass.Int32(TOPP_MAX_TOPK_SMEM)):
                    s_out_i[0] = cutlass.Int32(1)
                    s_out_f[0] = s_piv_p[sel_j]
                else:
                    s_out_i[0] = cutlass.Int32(0)
                    if sel_j == cutlass.Int32(0):
                        s_out_i[1] = cutlass.Int32(u0); s_out_i[2] = cutlass.Int32(hi_u)
                    elif sel_j > cutlass.Int32(0):
                        new_lo = u7; new_hi = u6
                        if sel_j == cutlass.Int32(1):
                            new_lo = u1; new_hi = u0
                        elif sel_j == cutlass.Int32(2):
                            new_lo = u2; new_hi = u1
                        elif sel_j == cutlass.Int32(3):
                            new_lo = u3; new_hi = u2
                        elif sel_j == cutlass.Int32(4):
                            new_lo = u4; new_hi = u3
                        elif sel_j == cutlass.Int32(5):
                            new_lo = u5; new_hi = u4
                        elif sel_j == cutlass.Int32(6):
                            new_lo = u6; new_hi = u5
                        s_out_i[1] = cutlass.Int32(new_lo); s_out_i[2] = cutlass.Int32(new_hi)
                    else:
                        s_out_i[1] = cutlass.Int32(lo_u); s_out_i[2] = cutlass.Int32(u7)
            cute.arch.sync_threads()

            if s_out_i[0] == cutlass.Int32(1):
                found_fast = cutlass.Int32(1)
                fast_thresh = s_out_f[0]
            else:
                lo_u = cutlass.Uint32(s_out_i[1])
                hi_u = cutlass.Uint32(s_out_i[2])
            oct_it = oct_it + cutlass.Int32(1)

        res_tok = argmax_idx
        if found_fast == cutlass.Int32(1):
            if tidx == cutlass.Int32(0):
                s_out_i[2] = cutlass.Int32(0)
            cute.arch.sync_threads()

            v = tidx
            if cutlass.const_expr(self.is_bf16):
                while v < n_vecs:
                    if cutlass.const_expr(use_v8):
                        wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                        ma = _max_bf16x2_8_to_f32(*wa)
                    else:
                        wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                        ma = _max_bf16x2_4_to_f32(*wa)
                    if (ma >= fast_thresh) and (ma > cutlass.Float32(-float("inf"))):
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if (f_lo >= fast_thresh) and (f_lo > cutlass.Float32(-float("inf"))):
                                pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                                if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                    s_cand_val[pos] = f_lo; s_cand_idx[pos] = base + cutlass.Int32(2 * kk)
                            if (f_hi >= fast_thresh) and (f_hi > cutlass.Float32(-float("inf"))):
                                pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                                if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                    s_cand_val[pos] = f_hi; s_cand_idx[pos] = base + cutlass.Int32(2 * kk + 1)
                    v = v + cutlass.Int32(block_threads)
            else:
                while v < n_vecs:
                    if cutlass.const_expr(use_v8):
                        fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                        ma = _max_f32_8(fa)
                    else:
                        fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                        ma = _max_f32_4(fa)
                    if (ma >= fast_thresh) and (ma > cutlass.Float32(-float("inf"))):
                        base = v * cutlass.Int32(vec_elems)
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            if (raw >= fast_thresh) and (raw > cutlass.Float32(-float("inf"))):
                                pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                                if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                    s_cand_val[pos] = raw; s_cand_idx[pos] = base + cutlass.Int32(kk)
                    v = v + cutlass.Int32(block_threads)
            cute.arch.sync_threads()

            nc = s_out_i[2]
            if nc > cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                nc = cutlass.Int32(TOPP_MAX_TOPK_SMEM)
            if nc > cutlass.Int32(1):
                _bitonic_sort_desc(s_cand_val, s_cand_idx, nc, tidx, block_threads)

            eff_k = k_val if k_val < nc else nc
            t_i = tidx
            while t_i < eff_k:
                s_cand_val[t_i] = cute.arch.exp2((s_cand_val[t_i] - M_raw) * scale)
                t_i = t_i + cutlass.Int32(block_threads)
            cute.arch.sync_threads()

            if tidx == cutlass.Int32(0):
                z_tk = cutlass.Float32(0.0)
                jj = cutlass.Int32(0)
                while jj < eff_k:
                    z_tk = z_tk + s_cand_val[jj]
                    jj = jj + cutlass.Int32(1)
                P_tgt = p_val * z_tk if p_val < cutlass.Float32(1.0) else (z_tk * cutlass.Float32(2.0))
                m_s = cutlass.Float32(0.0)
                m_keep = eff_k
                jj = cutlass.Int32(0)
                reached = cutlass.Int32(0)
                while (jj < eff_k) and (reached == cutlass.Int32(0)):
                    m_s = m_s + s_cand_val[jj]
                    if m_s >= P_tgt:
                        m_keep = jj + cutlass.Int32(1)
                        reached = cutlass.Int32(1)
                    jj = jj + cutlass.Int32(1)
                u_m = u * m_s
                acc = cutlass.Float32(0.0)
                win = m_keep - cutlass.Int32(1)
                jj = cutlass.Int32(0)
                picked = cutlass.Int32(0)
                while (jj < m_keep) and (picked == cutlass.Int32(0)):
                    acc = acc + s_cand_val[jj]
                    if acc > u_m:
                        win = jj
                        picked = cutlass.Int32(1)
                    jj = jj + cutlass.Int32(1)
                s_out_i[3] = s_cand_idx[win] if win >= cutlass.Int32(0) else argmax_idx
            cute.arch.sync_threads()
            res_tok = s_out_i[3]
        else:
            lo_r = _ordered_u32_to_f32(lo_u)
            hi_r = _ordered_u32_to_f32(hi_u)
            z_gt_hi = cutlass.Float32(0.0)
            c_gt_hi = cutlass.Int32(0)
            c_eq_hi = cutlass.Int32(0)
            c_eq_lo = cutlass.Int32(0)

            v = tidx
            if cutlass.const_expr(self.is_bf16):
                while v < n_vecs:
                    if cutlass.const_expr(use_v8):
                        wa = load_u32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32), policy="L2::256B")
                        ma = _max_bf16x2_8_to_f32(*wa)
                    else:
                        wa = load_u32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16), policy="L2::256B")
                        ma = _max_bf16x2_4_to_f32(*wa)
                    if (ma >= lo_r) and (ma > cutlass.Float32(-float("inf"))):
                        for kk in cutlass.range_constexpr(words_per_vec):
                            f_lo, f_hi = _unpack_bf16x2_f32(wa[kk])
                            if f_lo > hi_r:
                                z_gt_hi = z_gt_hi + cute.arch.exp2((f_lo - M_raw) * scale); c_gt_hi = c_gt_hi + cutlass.Int32(1)
                            elif f_lo == hi_r:
                                c_eq_hi = c_eq_hi + cutlass.Int32(1)
                            elif (f_lo == lo_r) and (f_lo > cutlass.Float32(-float("inf"))):
                                c_eq_lo = c_eq_lo + cutlass.Int32(1)
                            if f_hi > hi_r:
                                z_gt_hi = z_gt_hi + cute.arch.exp2((f_hi - M_raw) * scale); c_gt_hi = c_gt_hi + cutlass.Int32(1)
                            elif f_hi == hi_r:
                                c_eq_hi = c_eq_hi + cutlass.Int32(1)
                            elif (f_hi == lo_r) and (f_hi > cutlass.Float32(-float("inf"))):
                                c_eq_lo = c_eq_lo + cutlass.Int32(1)
                    v = v + cutlass.Int32(block_threads)
            else:
                while v < n_vecs:
                    if cutlass.const_expr(use_v8):
                        fa = _load_f32x8_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(32))
                        ma = _max_f32_8(fa)
                    else:
                        fa = _load_f32x4_addr(row_ptr + cutlass.Int64(v) * cutlass.Int64(16))
                        ma = _max_f32_4(fa)
                    if (ma >= lo_r) and (ma > cutlass.Float32(-float("inf"))):
                        for kk in cutlass.range_constexpr(vec_elems):
                            raw = fa[kk]
                            if raw > hi_r:
                                z_gt_hi = z_gt_hi + cute.arch.exp2((raw - M_raw) * scale); c_gt_hi = c_gt_hi + cutlass.Int32(1)
                            elif raw == hi_r:
                                c_eq_hi = c_eq_hi + cutlass.Int32(1)
                            elif (raw == lo_r) and (raw > cutlass.Float32(-float("inf"))):
                                c_eq_lo = c_eq_lo + cutlass.Int32(1)
                    v = v + cutlass.Int32(block_threads)

            z_gt_hi = _warp_sum_f32(z_gt_hi)
            c_gt_hi = _warp_sum_i32(c_gt_hi)
            c_eq_hi = _warp_sum_i32(c_eq_hi)
            c_eq_lo = _warp_sum_i32(c_eq_lo)
            if lane == cutlass.Int32(0):
                s_warp_f[wid] = z_gt_hi
                s_piv_c[wid * cutlass.Int32(4) + cutlass.Int32(0)] = c_gt_hi
                s_piv_c[wid * cutlass.Int32(4) + cutlass.Int32(1)] = c_eq_hi
                s_piv_c[wid * cutlass.Int32(4) + cutlass.Int32(2)] = c_eq_lo
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                wf = s_warp_f[lane] if lane < cutlass.Int32(n_warps) else cutlass.Float32(0.0)
                w_gt = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(0)] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
                w_eh = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(1)] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
                w_el = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(2)] if lane < cutlass.Int32(n_warps) else cutlass.Int32(0)
                tf = _warp_sum_f32(wf); t_gt = _warp_sum_i32(w_gt)
                t_eh = _warp_sum_i32(w_eh); t_el = _warp_sum_i32(w_el)
                if lane == cutlass.Int32(0):
                    s_out_f[2] = tf
                    s_out_i[0] = t_gt; s_out_i[1] = t_eh; s_out_i[2] = t_el
            cute.arch.sync_threads()

            t_z_gt_hi = s_out_f[2]
            t_c_gt_hi = s_out_i[0]
            t_c_eq_hi = s_out_i[1]
            t_c_eq_lo = s_out_i[2]

            tau_k = hi_r
            c_gt = t_c_gt_hi
            z_gt = t_z_gt_hi
            c_eq = t_c_eq_hi
            if (t_c_gt_hi + t_c_eq_hi) < k_val:
                tau_k = lo_r
                c_gt = t_c_gt_hi + t_c_eq_hi
                z_gt = t_z_gt_hi + cutlass.Float32(t_c_eq_hi) * cute.arch.exp2((hi_r - M_raw) * scale)
                c_eq = t_c_eq_lo

            rem_k = k_val - c_gt
            low_idx = cutlass.Int32(_MAX_I32)
            take_eq = c_eq
            if (rem_k > cutlass.Int32(0)) and (c_eq > rem_k):
                kth_i = self._find_kth_tie_idx(
                    row_ptr, n_vecs, tau_k, rem_k, s_warp_i, s_out_i, tidx, block_threads, use_v8
                )
                low_idx = kth_i + cutlass.Int32(1)
                take_eq = rem_k
            elif rem_k <= cutlass.Int32(0):
                low_idx = cutlass.Int32(-1)
                take_eq = cutlass.Int32(0)

            z_eff = z_gt + cutlass.Float32(take_eq) * cute.arch.exp2((tau_k - M_raw) * scale)
            if p_val >= cutlass.Float32(1.0):
                self._sample_active_range_fast(
                    row_ptr, cutlass.Int32(0), n_vecs, M_raw, scale, tau_k, low_idx,
                    u, False, cutlass.Float32(0.0),
                    s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx, block_threads, use_v8,
                )
                res_tok = s_out_i[0] if s_out_i[0] >= cutlass.Int32(0) else argmax_idx
            else:
                res_tok = self._rejection_loop_from_bracket(
                    row_ptr, n_vecs, M_raw, scale, p_val * z_eff, argmax_idx, u0_bits,
                    tau_k, low_idx, M_raw, cutlass.Int32(0),
                    s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                    s_out_i, s_out_f, tidx, block_threads, use_v8,
                )
        return res_tok

    @cute.jit
    def _single_cta_topk_body(
        self,
        x_ptr: cutlass.Int64,
        V: cutlass.Int32,
        n_vecs: cutlass.Int32,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        block_threads: cutlass.Constexpr[int],
        use_v8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        n_warps: cutlass.Constexpr[int] = block_threads // 32
        smem = SmemAllocator()
        s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((n_warps,)), byte_alignment=16)
        s_warp_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_warp_i2 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((n_warps + 2,)), byte_alignment=16)
        s_piv_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((n_warps * 8,)), byte_alignment=16)
        s_piv_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        elem_bytes: cutlass.Constexpr[int] = 2 if self.is_bf16 else 4
        row_ptr = x_ptr + cutlass.Int64(row_id) * cutlass.Int64(V) * cutlass.Int64(elem_bytes)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        k_val = top_k[row_id]
        u = _clamp_u01(uniform_rand[row_id])
        is_greedy = (
            (not (temp > cutlass.Float32(0.0)))
            or (not (p_val > cutlass.Float32(0.0)))
            or (k_val == cutlass.Int32(1))
        )
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)
        has_topk = (k_val > cutlass.Int32(1)) and (k_val < V)

        if not has_topk:
            res_tok = self._single_cta_topp_core(
                row_ptr, n_vecs, is_greedy, scale, p_val, u,
                s_cand_val, s_cand_idx, s_warp_u64, s_warp_m,
                s_warp_f, s_warp_f2, s_warp_i, s_warp_i2,
                s_out_i, s_out_f, tidx, block_threads, use_v8,
            )
            if tidx == cutlass.Int32(0):
                out_tokens[row_id] = res_tok
        else:
            m_loc, idx_loc, _ = self._pass1_scan_range(
                row_ptr, cutlass.Int32(0), n_vecs, cutlass.Int32(block_threads), tidx, scale, True, use_v8
            )
            p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
            if lane == cutlass.Int32(0):
                s_warp_u64[wid] = p64
            cute.arch.sync_threads()
            if wid == cutlass.Int32(0):
                wp = s_warp_u64[lane] if lane < cutlass.Int32(n_warps) else cutlass.Uint64(0)
                gp = _warp_max_u64_width(wp, n_warps)
                if lane == cutlass.Int32(0):
                    s_warp_u64[0] = gp
            cute.arch.sync_threads()
            gp = s_warp_u64[0]
            M_raw = _unpack_val(gp)
            argmax_idx = _unpack_idx(gp)

            early = is_greedy or (M_raw == cutlass.Float32(-float("inf"))) or (M_raw == cutlass.Float32(float("inf")))
            if early:
                if tidx == cutlass.Int32(0):
                    out_tokens[row_id] = argmax_idx if M_raw > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
            else:
                round0_valid = cutlass.Int32(0)
                if scale > cutlass.Float32(0.0):
                    inv_s = cutlass.Float32(1.0) / scale
                    if inv_s < cutlass.Float32(1e35):
                        p0 = M_raw - cutlass.Float32(1.0) * inv_s
                        p1 = M_raw - cutlass.Float32(2.2) * inv_s
                        p2 = M_raw - cutlass.Float32(3.8) * inv_s
                        p3 = M_raw - cutlass.Float32(6.0) * inv_s
                        p4 = M_raw - cutlass.Float32(9.0) * inv_s
                        p5 = M_raw - cutlass.Float32(12.5) * inv_s
                        p6 = M_raw - cutlass.Float32(16.5) * inv_s
                        p7 = M_raw - cutlass.Float32(21.0) * inv_s
                        if tidx == cutlass.Int32(0):
                            s_piv_p[0] = p0; s_piv_p[1] = p1; s_piv_p[2] = p2; s_piv_p[3] = p3
                            s_piv_p[4] = p4; s_piv_p[5] = p5; s_piv_p[6] = p6; s_piv_p[7] = p7
                        self._count_8_pivots_slice(
                            row_ptr, cutlass.Int32(0), n_vecs, p0, p1, p2, p3, p4, p5, p6, p7,
                            s_piv_c, tidx, block_threads, use_v8,
                        )
                        round0_valid = cutlass.Int32(1)

                res_tok = self._finish_topk_from_piv0(
                    row_ptr, n_vecs, M_raw, scale, p_val, k_val, u, argmax_idx, round0_valid,
                    s_cand_val, s_cand_idx,
                    s_warp_f, s_warp_f2, s_warp_i, s_warp_i2, s_piv_c, s_piv_p,
                    s_out_i, s_out_f, tidx, block_threads, use_v8,
                )
                if tidx == cutlass.Int32(0):
                    out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Kernel Entrypoints (v8 256-bit / v4 128-bit)
    # -----------------------------------------------------------------------

    @cute.kernel
    def single_cta_topp_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topp_body(x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, self.threads, True)

    @cute.kernel
    def single_cta_topp_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topp_body(x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, self.threads, False)

    @cute.kernel
    def single_cta_topp_1024_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topp_body(x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, self.split_row_threads, True)

    @cute.kernel
    def single_cta_topp_1024_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topp_body(x_ptr, V, n_vecs, temperatures, top_p, uniform_rand, out_tokens, self.split_row_threads, False)

    @cute.kernel
    def split_k1_topp_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k1_body(x_ptr, V, n_vecs, temperatures, top_p, ws_i32, ws_f32, ws_i32, splits, False, True)

    @cute.kernel
    def split_k1_topp_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k1_body(x_ptr, V, n_vecs, temperatures, top_p, ws_i32, ws_f32, ws_i32, splits, False, False)

    @cute.kernel
    def split_k2_topp_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k2_body(x_ptr, V, n_vecs, temperatures, top_p, out_tokens, uniform_rand, out_tokens, ws_f32, ws_i32, splits, False, True)

    @cute.kernel
    def split_k2_topp_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k2_body(x_ptr, V, n_vecs, temperatures, top_p, out_tokens, uniform_rand, out_tokens, ws_f32, ws_i32, splits, False, False)

    @cute.kernel
    def split_k3_topp_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k3_body(x_ptr, V, n_vecs, temperatures, top_p, ws_i32, ws_f32, ws_i32, splits, False, True)

    @cute.kernel
    def split_k3_topp_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k3_body(x_ptr, V, n_vecs, temperatures, top_p, ws_i32, ws_f32, ws_i32, splits, False, False)

    @cute.kernel
    def split_k4_topp_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k4_body(x_ptr, V, n_vecs, temperatures, top_p, out_tokens, uniform_rand, out_tokens, ws_f32, ws_i32, splits, False, True)

    @cute.kernel
    def split_k4_topp_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k4_body(x_ptr, V, n_vecs, temperatures, top_p, out_tokens, uniform_rand, out_tokens, ws_f32, ws_i32, splits, False, False)

    @cute.kernel
    def single_cta_topk_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topk_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, self.threads, True)

    @cute.kernel
    def single_cta_topk_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topk_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, self.threads, False)

    @cute.kernel
    def single_cta_topk_1024_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topk_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, self.split_row_threads, True)

    @cute.kernel
    def single_cta_topk_1024_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor):
        self._single_cta_topk_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, self.split_row_threads, False)

    @cute.kernel
    def split_k1_topk_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k1_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits, True, True)

    @cute.kernel
    def split_k1_topk_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k1_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits, True, False)

    @cute.kernel
    def split_k2_topk_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k2_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits, True, True)

    @cute.kernel
    def split_k2_topk_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k2_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits, True, False)

    @cute.kernel
    def split_k3_topk_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k3_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits, True, True)

    @cute.kernel
    def split_k3_topk_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k3_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, ws_f32, ws_i32, splits, True, False)

    @cute.kernel
    def split_k4_topk_v8(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k4_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits, True, True)

    @cute.kernel
    def split_k4_topk_v4(self, x_ptr: cutlass.Int64, V: cutlass.Int32, n_vecs: cutlass.Int32, temperatures: cute.Tensor, top_p: cute.Tensor, top_k: cute.Tensor, uniform_rand: cute.Tensor, out_tokens: cute.Tensor, ws_f32: cute.Tensor, ws_i32: cute.Tensor, splits: cutlass.Int32):
        self._split_k4_body(x_ptr, V, n_vecs, temperatures, top_p, top_k, uniform_rand, out_tokens, ws_f32, ws_i32, splits, True, False)


class _TopPOnlyWrapper:
    """Wrapper dropping the unused top_k argument from the TVM-FFI ABI when has_top_k=False."""

    def __init__(self, impl: TopPSampleSm100) -> None:
        self.impl = impl

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        ws_counters: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.impl(
            logits,
            temperatures,
            top_p,
            out_tokens,
            uniform_rand,
            out_tokens,
            ws_f32,
            ws_i32,
            ws_counters,
            stream,
        )


# ---------------------------------------------------------------------------
# AOT Compilation Entry Points (TVM-FFI ABI, Dynamic SymInt B & V)
# ---------------------------------------------------------------------------


def _resolve_dtype_and_vec(dtype: str) -> tuple[type[cutlass.Numeric], int]:
    d = dtype.strip().lower()
    if d == "bf16":
        return cutlass.BFloat16, 8
    if d == "fp32":
        return cutlass.Float32, 4
    raise ValueError(f"Unsupported sampling dtype {dtype!r}; expected 'bf16' or 'fp32'")


def compile_argmax_sample_sm100(
    arch_tag: str,
    *,
    dtype: str = "bf16",
    threads: int = 256,
    max_splits: int = ARGMAX_MAX_SPLITS,
    target_ctas: int = ARGMAX_TARGET_CTAS,
    use_pdl: bool = True,
) -> Any:
    """Compile ArgmaxSampleSm100 with TVM-FFI ABI and dynamic 2D SymInt (B, V)."""
    elem_dtype, vec_size = _resolve_dtype_and_vec(dtype)
    B = cute.sym_int32()
    V = cute.sym_int32(divisibility=vec_size)
    W_p = cute.sym_int32()
    W_c = cute.sym_int32()

    fake_logits = make_fake_compact_tensor(elem_dtype, (B, V), stride_order=(1, 0), assumed_align=16)
    fake_out = make_fake_compact_tensor(cutlass.Int32, (B,), assumed_align=4)
    fake_ws_p = make_fake_compact_tensor(cutlass.Int64, (W_p,), assumed_align=8)
    fake_ws_c = make_fake_compact_tensor(cutlass.Int32, (W_c,), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        ArgmaxSampleSm100(
            elem_dtype=elem_dtype,
            vec_size=vec_size,
            threads=threads,
            max_splits=max_splits,
            target_ctas=target_ctas,
            use_pdl=use_pdl,
        ),
        fake_logits,
        fake_out,
        fake_ws_p,
        fake_ws_c,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_top_p_sample_sm100(
    arch_tag: str,
    *,
    dtype: str = "bf16",
    has_top_k: bool = False,
    threads: int = 512,
    split_threshold: int = TOPP_SPLIT_THRESHOLD,
    max_splits: int = TOPP_SPLIT_MAX_SPLITS,
    target_ctas: int = TOPP_SPLIT_TARGET_CTAS,
    use_pdl: bool = True,
) -> Any:
    """Compile TopPSampleSm100 with TVM-FFI ABI and dynamic 2D SymInt (B, V)."""
    elem_dtype, vec_size = _resolve_dtype_and_vec(dtype)
    B = cute.sym_int32()
    V = cute.sym_int32(divisibility=vec_size)
    W_f = cute.sym_int32()
    W_i = cute.sym_int32()
    W_c = cute.sym_int32()

    fake_logits = make_fake_compact_tensor(elem_dtype, (B, V), stride_order=(1, 0), assumed_align=16)
    fake_temp = make_fake_compact_tensor(cutlass.Float32, (B,), assumed_align=4)
    fake_top_p = make_fake_compact_tensor(cutlass.Float32, (B,), assumed_align=4)
    fake_rand = make_fake_compact_tensor(cutlass.Float32, (B,), assumed_align=4)
    fake_out = make_fake_compact_tensor(cutlass.Int32, (B,), assumed_align=4)
    fake_ws_f = make_fake_compact_tensor(cutlass.Float32, (W_f,), assumed_align=16)
    fake_ws_i = make_fake_compact_tensor(cutlass.Int32, (W_i,), assumed_align=16)
    fake_ws_c = make_fake_compact_tensor(cutlass.Int32, (W_c,), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    impl = TopPSampleSm100(
        elem_dtype=elem_dtype,
        vec_size=vec_size,
        threads=threads,
        has_top_k=has_top_k,
        split_threshold=split_threshold,
        max_splits=max_splits,
        target_ctas=target_ctas,
        use_pdl=use_pdl,
    )

    if has_top_k:
        fake_top_k = make_fake_compact_tensor(cutlass.Int32, (B,), assumed_align=4)
        return cute.compile(
            impl,
            fake_logits,
            fake_temp,
            fake_top_p,
            fake_top_k,
            fake_rand,
            fake_out,
            fake_ws_f,
            fake_ws_i,
            fake_ws_c,
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )

    return cute.compile(
        _TopPOnlyWrapper(impl),
        fake_logits,
        fake_temp,
        fake_top_p,
        fake_rand,
        fake_out,
        fake_ws_f,
        fake_ws_i,
        fake_ws_c,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_sampling_aot_specs() -> list[Any]:
    """Return CuteAotSpec list ready for registration in `aot/profiles/kimi_k31p_sm103.py`."""
    from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key

    return [
        CuteAotSpec(
            op_name="argmax_sample",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=lambda arch: compile_argmax_sample_sm100(arch, dtype="bf16"),
            description="SM100/SM103 NaN-safe 256-bit SIMD lock-free PDL 2-stage Split-V greedy argmax (bf16, dynamic B & V div 8)",
        ),
        CuteAotSpec(
            op_name="argmax_sample",
            static_key=canonicalize_key(dtype="fp32"),
            compile_fn=lambda arch: compile_argmax_sample_sm100(arch, dtype="fp32"),
            description="SM100/SM103 NaN-safe 256-bit lock-free PDL 2-stage Split-V greedy argmax (fp32, dynamic B & V div 4)",
        ),
        CuteAotSpec(
            op_name="top_p_sample",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=lambda arch: compile_top_p_sample_sm100(arch, dtype="bf16", has_top_k=False),
            description="SM100/SM103 NaN-safe fused top-p sampler (bf16, dynamic B & V div 8)",
        ),
        CuteAotSpec(
            op_name="top_p_sample",
            static_key=canonicalize_key(dtype="fp32"),
            compile_fn=lambda arch: compile_top_p_sample_sm100(arch, dtype="fp32", has_top_k=False),
            description="SM100/SM103 NaN-safe fused top-p sampler (fp32, dynamic B & V div 4)",
        ),
        CuteAotSpec(
            op_name="top_k_top_p_sample",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=lambda arch: compile_top_p_sample_sm100(arch, dtype="bf16", has_top_k=True),
            description="SM100/SM103 NaN-safe fused top-k + top-p sampler (bf16, dynamic B & V div 8)",
        ),
        CuteAotSpec(
            op_name="top_k_top_p_sample",
            static_key=canonicalize_key(dtype="fp32"),
            compile_fn=lambda arch: compile_top_p_sample_sm100(arch, dtype="fp32", has_top_k=True),
            description="SM100/SM103 NaN-safe fused top-k + top-p sampler (fp32, dynamic B & V div 4)",
        ),
    ]
