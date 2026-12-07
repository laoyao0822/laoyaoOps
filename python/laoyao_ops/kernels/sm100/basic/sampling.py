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
     with minimal SMEM footprint for max occupancy.
   - Pure `top_p_sample` (`has_top_k=False`):
     * Chunk-Accelerated Fused Dual-Pivot Rejection Sampling (exact for any
       distribution including flat Gaussian & 163,840-way uniform ties!).
     * Pass 1 computes warp-partitioned / split-partitioned online `exp2` softmax
       `(M, Z, argmax_idx)` and per-chunk masses with ZERO inner-loop barriers.
       Early exits in 1 pass for greedy / nucleus-of-1 / all-NaN rows.
     * Round-0 candidate is drawn by scanning ONLY the single winning chunk
       (`1/S` or `1/16` of the row). If `cand == argmax` or `top_p >= 1.0`,
       exits immediately in ~1.05 passes with ZERO Pass 2!
     * Pass 2 verifies `mass_before(cand) < p * Z` and dual pivot `pivot_1` over
       L2-hot logits using 4x-unrolled `max.bf16x2` / `max.f32` vector skipping
       (skips `exp2` on 99%+ of vectors on LLM logits). Accepts on Round 0 with
       probability >= `top_p` (95%+ at `top_p=0.95`).
     * Rare ~5% rejection rounds use a 2-stage zero-inner-barrier warp-chunked
       active sampler to eliminate per-tile barrier overhead.
     * Small batches (`B < 64`) use a 2-kernel Split-V pipeline with PDL
       (`use_pdl=True`) across 148 SMs; `B >= 64` runs 1 single CTA/row launch
       (`threads=512`) with zero global workspace traffic.
   - Optional `top_k_top_p_sample` (`has_top_k=True`):
     * 8-pivot octary ladder (parallelized across all S CTAs on small B!) narrows
       the exact k-th logit bracket in ordered uint32 space, collecting & bitonic-
       sorting `<= 512` candidates in SMEM for instant exact top-k + top-p sampling
       (with rank-exact tie-bound + dual-pivot fallback for `k > 512` or large ties).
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

TOPP_SPLIT_THRESHOLD = 64        # B < 64 uses Split-V across 148 SMs; B >= 64 uses 1 CTA/row (512 thr)
TOPP_SPLIT_TARGET_CTAS = 148     # 148 SMs x 512 threads = 75,776 active threads!
TOPP_SPLIT_MAX_SPLITS = 64
TOPP_SPLIT_MAX_CTAS = 256        # >= max(B * S) for all B < TOPP_SPLIT_THRESHOLD
TOPP_MAX_TOPK_SMEM = 512         # fast in-SMEM collect+sort cap for top-k

# Packed offsets inside ws_f32 / ws_i32 for Split-V top-p & top-k+top-p (total < 16 KiB!)
_WS_F32_SLICE_M = 0                                   # [TOPP_SPLIT_MAX_CTAS]
_WS_F32_SLICE_Z = TOPP_SPLIT_MAX_CTAS                 # [TOPP_SPLIT_MAX_CTAS]
_WS_F32_SLICE_M0 = 2 * TOPP_SPLIT_MAX_CTAS            # [TOPP_SPLIT_MAX_CTAS]
_WS_F32_SLICE_M1 = 3 * TOPP_SPLIT_MAX_CTAS            # [TOPP_SPLIT_MAX_CTAS]
_WS_F32_META_M = 4 * TOPP_SPLIT_MAX_CTAS              # [TOPP_SPLIT_THRESHOLD]
_WS_F32_META_MRAW = _WS_F32_META_M + TOPP_SPLIT_THRESHOLD
_WS_F32_META_Z = _WS_F32_META_MRAW + TOPP_SPLIT_THRESHOLD
_WS_F32_META_CAND_RAW = _WS_F32_META_Z + TOPP_SPLIT_THRESHOLD
TOPP_WS_F32_ELEMS = _WS_F32_META_CAND_RAW + TOPP_SPLIT_THRESHOLD  # 1280 floats (~5 KiB)

_WS_I32_SLICE_IDX = 0                                 # [TOPP_SPLIT_MAX_CTAS]
_WS_I32_META_ARGMAX = TOPP_SPLIT_MAX_CTAS             # [TOPP_SPLIT_THRESHOLD]
_WS_I32_META_CAND_IDX = _WS_I32_META_ARGMAX + TOPP_SPLIT_THRESHOLD
_WS_I32_META_DONE = _WS_I32_META_CAND_IDX + TOPP_SPLIT_THRESHOLD
_WS_I32_SLICE_PIV8 = _WS_I32_META_DONE + TOPP_SPLIT_THRESHOLD     # [TOPP_SPLIT_MAX_CTAS * 8] for parallel top-k pivots
TOPP_WS_I32_ELEMS = _WS_I32_SLICE_PIV8 + TOPP_SPLIT_MAX_CTAS * 8  # 2496 int32s (~10 KiB)

TOPP_WS_COUNTERS_ELEMS = 512  # int32 elements (2 KiB, zero-init once, self-reset)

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
def _max_bf16x2(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:
    """PTX max.bf16x2 computes SIMD lane-wise NaN-ignoring max of two packed bf16x2."""
    return cute.arch.inline_ptx(
        "max.bf16x2 $0, $1, $2;",
        write_only_types=[cutlass.Uint32],
        read_only_args=[a, b],
    )


@cute.jit
def _bf16x2_lo_to_f32(packed: cutlass.Uint32) -> cutlass.Float32:
    lo = cutlass.Uint16(packed & cutlass.Uint32(0xFFFF))
    return cute.arch.inline_ptx(
        "cvt.f32.bf16 $0, $1;",
        write_only_types=[cutlass.Float32],
        read_only_args=[lo],
    )


@cute.jit
def _bf16x2_hi_to_f32(packed: cutlass.Uint32) -> cutlass.Float32:
    hi = cutlass.Uint16(packed >> cutlass.Uint32(16))
    return cute.arch.inline_ptx(
        "cvt.f32.bf16 $0, $1;",
        write_only_types=[cutlass.Float32],
        read_only_args=[hi],
    )


@cute.jit
def _bf16x2_max_to_f32(packed: cutlass.Uint32) -> cutlass.Float32:
    return _fmax_nan_safe(_bf16x2_lo_to_f32(packed), _bf16x2_hi_to_f32(packed))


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
def _row_tensor_64(logits: cute.Tensor, row_id: cutlass.Int32, vec_size: cutlass.Constexpr[int]):
    """64-bit byte-safe 1D row view of contiguous 2D `[B, V]` logits (avoids 32-bit B*V overflow)."""
    V = logits.shape[1]
    row_off = cute.assume(cutlass.Int64(row_id) * cutlass.Int64(V), divby=vec_size)
    return cute.make_tensor(logits.iterator + row_off, cute.make_layout((V,), stride=(1,)))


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
def _warp_min_i32(val: cutlass.Int32) -> cutlass.Int32:
    cur = val
    for offset in cutlass.range_constexpr(5):
        shift = 16 >> offset
        other = cute.arch.shuffle_sync_bfly(cur, offset=shift)
        cur = other if other < cur else cur
    return cur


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
# Kernel 2: TopPSampleSm100 (Zero-Barrier Warp-Chunked Dual-Pivot + 8-Pivot Top-K)
# ---------------------------------------------------------------------------


class TopPSampleSm100:
    """Fused NaN-safe top-p (and optional top-k + top-p) sampler on SM100/SM103."""

    def __init__(
        self,
        elem_dtype: type[cutlass.Numeric] = cutlass.BFloat16,
        vec_size: int = 8,
        threads: int = 512,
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
        self.elem_dtype = elem_dtype
        self.is_bf16 = elem_dtype is cutlass.BFloat16
        self.vec_size = vec_size
        self.threads = threads
        self.num_warps = threads // 32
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
        B = cute.size(logits, mode=[0])
        V = cute.size(logits, mode=[1])
        if B > cutlass.Int32(0):
            n_vecs = V // cutlass.Int32(self.vec_size)
            use_split = cutlass.Int32(0)
            splits = cutlass.Int32(1)
            if B < cutlass.Int32(self.split_threshold):
                s_raw = cutlass.Int32(self.target_ctas) // B
                s_cap = n_vecs // cutlass.Int32(self.threads)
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
                    self.kernel_single_cta_topk_topp(
                        logits, temperatures, top_p, top_k, uniform_rand, out_tokens
                    ).launch(
                        grid=(B, 1, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    self.kernel_split_pass1_topk(
                        logits,
                        temperatures,
                        top_p,
                        top_k,
                        out_tokens,
                        ws_f32,
                        ws_i32,
                        ws_counters,
                        splits,
                    ).launch(
                        grid=(splits, B, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                    self.kernel_split_pass2_topk(
                        logits,
                        temperatures,
                        top_p,
                        top_k,
                        uniform_rand,
                        out_tokens,
                        ws_f32,
                        ws_i32,
                        ws_counters,
                        splits,
                    ).launch(
                        grid=(splits, B, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            else:
                if use_split == cutlass.Int32(0):
                    self.kernel_single_cta_topp(
                        logits, temperatures, top_p, uniform_rand, out_tokens
                    ).launch(
                        grid=(B, 1, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    self.kernel_split_pass1_topp(
                        logits,
                        temperatures,
                        top_p,
                        uniform_rand,
                        out_tokens,
                        ws_f32,
                        ws_i32,
                        ws_counters,
                        splits,
                    ).launch(
                        grid=(splits, B, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                    self.kernel_split_pass2_topp(
                        logits,
                        temperatures,
                        top_p,
                        uniform_rand,
                        out_tokens,
                        ws_f32,
                        ws_i32,
                        ws_counters,
                        splits,
                    ).launch(
                        grid=(splits, B, 1),
                        block=(self.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    # -----------------------------------------------------------------------
    # Fast device helpers: narrow-slice scan, zero-barrier warp-chunked draw,
    # and 4x-unrolled dual-pivot verification!
    # -----------------------------------------------------------------------

    @cute.jit
    def _scan_narrow_chunk_for_cand(
        self,
        gRow: cute.Tensor,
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
    ):
        """Scan a narrow slice [v_start, v_end) (~2-5 tiles for 512 threads) to draw 1 candidate."""
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)

        # Ensure all threads finish reading caller metadata from s_out_* before clearing.
        cute.arch.sync_threads()
        if tidx == cutlass.Int32(0):
            s_out_i[0] = cutlass.Int32(-1)
            s_out_f[0] = cutlass.Float32(-float("inf"))
        cute.arch.sync_threads()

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
                cute.autovec_copy(gRow[None, v], rVec)
                vm = cutlass.Float32(rVec[0])
                for kk in cutlass.range_constexpr(1, self.vec_size):
                    vm = _fmax_nan_safe(vm, cutlass.Float32(rVec[kk]))
                if (vm >= low_raw) and (vm > cutlass.Float32(-float("inf"))):
                    base = v * cutlass.Int32(self.vec_size)
                    for kk in cutlass.range_constexpr(self.vec_size):
                        raw = cutlass.Float32(rVec[kk])
                        idx = base + cutlass.Int32(kk)
                        if (raw > cutlass.Float32(-float("inf"))) and (
                            (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                        ):
                            t_mass = t_mass + cute.arch.exp2((raw - M_raw) * scale)
                            t_last_i = idx
                            t_last_r = raw

            # Exact monotone exclusive warp prefix via shuffle_sync_up (no FP32 subtraction gap/overlap).
            w_incl = _warp_inclusive_scan_f32(t_mass, lane)
            w_prev = cute.arch.shuffle_sync_up(w_incl, offset=1, mask_and_clamp=0)
            w_excl = w_prev if lane > cutlass.Int32(0) else cutlass.Float32(0.0)
            if lane == cutlass.Int32(31):
                s_warp_f[wid] = w_incl

            w_li = _warp_max_i32(t_last_i)
            w_lr = cutlass.Float32(-float("inf"))
            ballot = cute.arch.vote_ballot_sync((t_last_i == w_li) and (w_li >= cutlass.Int32(0)))
            if ballot != cutlass.Int32(0):
                src_lane = cute.arch.inline_ptx(
                    "bfind.u32 $0, $1;",
                    write_only_types=[cutlass.Int32],
                    read_only_args=[cutlass.Uint32(ballot)],
                )
                w_lr = cute.arch.shuffle_sync(t_last_r, src_lane)
            if lane == cutlass.Int32(0):
                s_warp_i[wid] = w_li
                s_warp_raw[wid] = w_lr
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                wv = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
                ws = _warp_inclusive_scan_f32(wv, lane)
                ws_prev = cute.arch.shuffle_sync_up(ws, offset=1, mask_and_clamp=0)
                ws_excl = ws_prev if lane > cutlass.Int32(0) else cutlass.Float32(0.0)
                if lane < cutlass.Int32(self.num_warps):
                    s_warp_f[lane] = ws_excl
                if lane == cutlass.Int32(self.num_warps - 1):
                    s_warp_f[self.num_warps] = ws

                wli = s_warp_i[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(-1)
                wlr = s_warp_raw[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(-float("inf"))
                bli = _warp_max_i32(wli)
                blr = cutlass.Float32(-float("inf"))
                b_mask = cute.arch.vote_ballot_sync((wli == bli) and (bli >= cutlass.Int32(0)))
                if b_mask != cutlass.Int32(0):
                    sl = cute.arch.inline_ptx(
                        "bfind.u32 $0, $1;",
                        write_only_types=[cutlass.Int32],
                        read_only_args=[cutlass.Uint32(b_mask)],
                    )
                    blr = cute.arch.shuffle_sync(wlr, sl)
                if lane == cutlass.Int32(0):
                    s_warp_i[self.num_warps] = bli
                    s_warp_raw[self.num_warps] = blr
            cute.arch.sync_threads()

            tile_total = s_warp_f[self.num_warps]
            tile_li = s_warp_i[self.num_warps]
            tile_lr = s_warp_raw[self.num_warps]
            if tile_li >= cutlass.Int32(0):
                last_idx = tile_li
                last_raw = tile_lr

            if (running + tile_total) > target_mass:
                # Select the UNIQUE first thread whose monotone thr_incl crosses target_mass.
                thr_excl = running + s_warp_f[wid] + w_excl
                thr_incl = running + s_warp_f[wid] + w_incl
                is_hit = (v < v_end) and (t_last_i >= cutlass.Int32(0)) and (thr_incl > target_mass)
                hit_mask = cute.arch.vote_ballot_sync(is_hit)
                w_first_tid = cutlass.Int32(_MAX_I32)
                if hit_mask != cutlass.Int32(0):
                    rev = cute.arch.inline_ptx(
                        "brev.b32 $0, $1;",
                        write_only_types=[cutlass.Uint32],
                        read_only_args=[cutlass.Uint32(hit_mask)],
                    )
                    fl = cute.arch.inline_ptx(
                        "clz.b32 $0, $1;",
                        write_only_types=[cutlass.Int32],
                        read_only_args=[rev],
                    )
                    w_first_tid = wid * cutlass.Int32(32) + fl
                cute.arch.sync_threads()
                if lane == cutlass.Int32(0):
                    s_warp_i[wid] = w_first_tid
                cute.arch.sync_threads()

                if wid == cutlass.Int32(0):
                    wt = s_warp_i[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(_MAX_I32)
                    wt = _warp_min_i32(wt)
                    if lane == cutlass.Int32(0):
                        s_out_i[1] = wt
                cute.arch.sync_threads()

                win_tid = s_out_i[1]
                if tidx == win_tid:
                    acc = thr_excl
                    picked = cutlass.Int32(-1)
                    picked_r = cutlass.Float32(-float("inf"))
                    base = v * cutlass.Int32(self.vec_size)
                    for kk in cutlass.range_constexpr(self.vec_size):
                        raw = cutlass.Float32(rVec[kk])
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
                cute.arch.sync_threads()
                if (tidx == cutlass.Int32(0)) and (s_out_i[0] < cutlass.Int32(0)):
                    s_out_i[0] = last_idx
                    s_out_f[0] = last_raw
                cute.arch.sync_threads()
                found = cutlass.Int32(1)
            else:
                running = running + tile_total

            tile = tile + cutlass.Int32(self.threads)

        if (found == cutlass.Int32(0)) and (tidx == cutlass.Int32(0)):
            s_out_i[0] = last_idx
            s_out_f[0] = last_raw
        cute.arch.sync_threads()

    @cute.jit
    def _sample_active_full_row_fast(
        self,
        gRow: cute.Tensor,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        low_raw: cutlass.Float32,
        low_idx: cutlass.Int32,
        u_r: cutlass.Float32,
        s_warp_f: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_warp_raw: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        """Zero-inner-barrier 2-stage warp-chunked active sampler (8-10x faster than tiled scan!).

        Stage A: Each of the 16 warps sums its contiguous 1/16th slice with ZERO
                 `sync_threads()` barriers and 2x-unrolled `v_max >= low_raw` skip!
        Stage B: Warp 0 prefix-sums the 16 warp totals -> exact winning chunk `w_win`.
        Stage C: All 512 threads scan ONLY that ONE 1/16th chunk (2-5 tiles)!
        """
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        vecs_per_warp = (n_vecs + cutlass.Int32(self.num_warps - 1)) // cutlass.Int32(self.num_warps)
        w_start = wid * vecs_per_warp
        w_end = w_start + vecs_per_warp
        if w_end > n_vecs:
            w_end = n_vecs

        rVec0 = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        rVec1 = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        w_mass = cutlass.Float32(0.0)

        v = w_start + lane
        v_lim2 = w_end - cutlass.Int32(32)
        while v < v_lim2:
            v1 = v + cutlass.Int32(32)
            cute.autovec_copy(gRow[None, v], rVec0)
            cute.autovec_copy(gRow[None, v1], rVec1)
            vm0 = cutlass.Float32(rVec0[0])
            vm1 = cutlass.Float32(rVec1[0])
            for kk in cutlass.range_constexpr(1, self.vec_size):
                vm0 = _fmax_nan_safe(vm0, cutlass.Float32(rVec0[kk]))
                vm1 = _fmax_nan_safe(vm1, cutlass.Float32(rVec1[kk]))
            if (vm0 >= low_raw) and (vm0 > cutlass.Float32(-float("inf"))):
                base0 = v * cutlass.Int32(self.vec_size)
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec0[kk])
                    idx = base0 + cutlass.Int32(kk)
                    if (raw > cutlass.Float32(-float("inf"))) and (
                        (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                    ):
                        w_mass = w_mass + cute.arch.exp2((raw - M) * scale)
            if (vm1 >= low_raw) and (vm1 > cutlass.Float32(-float("inf"))):
                base1 = v1 * cutlass.Int32(self.vec_size)
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec1[kk])
                    idx = base1 + cutlass.Int32(kk)
                    if (raw > cutlass.Float32(-float("inf"))) and (
                        (raw > low_raw) or ((raw == low_raw) and (idx < low_idx))
                    ):
                        w_mass = w_mass + cute.arch.exp2((raw - M) * scale)
            v = v + cutlass.Int32(64)

        while v < w_end:
            cute.autovec_copy(gRow[None, v], rVec0)
            vm0 = cutlass.Float32(rVec0[0])
            for kk in cutlass.range_constexpr(1, self.vec_size):
                vm0 = _fmax_nan_safe(vm0, cutlass.Float32(rVec0[kk]))
            if (vm0 >= low_raw) and (vm0 > cutlass.Float32(-float("inf"))):
                base0 = v * cutlass.Int32(self.vec_size)
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec0[kk])
                    idx = base0 + cutlass.Int32(kk)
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
            wm = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            cdf = _warp_inclusive_scan_f32(wm, lane)
            tot = cute.arch.shuffle_sync(cdf, cutlass.Int32(self.num_warps - 1))
            tgt = u_r * tot
            w_win = cutlass.Int32(self.num_warps - 1)
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(self.num_warps)) and (cdf > tgt))
            if mask != cutlass.Int32(0):
                rev = cute.arch.inline_ptx(
                    "brev.b32 $0, $1;",
                    write_only_types=[cutlass.Uint32],
                    read_only_args=[cutlass.Uint32(mask)],
                )
                w_win = cute.arch.inline_ptx(
                    "clz.b32 $0, $1;",
                    write_only_types=[cutlass.Int32],
                    read_only_args=[rev],
                )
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
            cw_s = w_win * vecs_per_warp
            cw_e = cw_s + vecs_per_warp
            if cw_e > n_vecs:
                cw_e = n_vecs
            self._scan_narrow_chunk_for_cand(
                gRow, cw_s, cw_e, M, scale, low_raw, low_idx, rem_t,
                s_warp_f, s_warp_i, s_warp_raw, s_out_i, s_out_f, tidx,
            )

    @cute.jit
    def _dual_pivot_verify_slice(
        self,
        logits: cute.Tensor,
        row_id: cutlass.Int32,
        v_start: cutlass.Int32,
        v_end: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        piv0_raw: cutlass.Float32,
        piv0_idx: cutlass.Int32,
        piv1_raw: cutlass.Float32,
        tidx: cutlass.Int32,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """4x-unrolled SIMD-filtered dual-pivot mass accumulation over [v_start, v_end)."""
        m0 = cutlass.Float32(0.0)
        m1 = cutlass.Float32(0.0)

        if cutlass.const_expr(self.is_bf16):
            u32_row = cute.recast_tensor(_row_tensor_64(logits, row_id, self.vec_size), cutlass.Uint32)
            gRow = cute.zipped_divide(u32_row, (4,))
            r0 = cute.make_rmem_tensor((4,), cutlass.Uint32)
            r1 = cute.make_rmem_tensor((4,), cutlass.Uint32)
            r2 = cute.make_rmem_tensor((4,), cutlass.Uint32)
            r3 = cute.make_rmem_tensor((4,), cutlass.Uint32)

            stride4 = cutlass.Int32(self.threads * 4)
            v = v_start + tidx
            v_lim4 = v_end - cutlass.Int32(self.threads * 3)
            while v < v_lim4:
                v1 = v + cutlass.Int32(self.threads)
                v2 = v + cutlass.Int32(self.threads * 2)
                v3 = v + cutlass.Int32(self.threads * 3)
                cute.autovec_copy(gRow[None, v], r0)
                cute.autovec_copy(gRow[None, v1], r1)
                cute.autovec_copy(gRow[None, v2], r2)
                cute.autovec_copy(gRow[None, v3], r3)

                b0 = _max_bf16x2(_max_bf16x2(r0[0], r0[1]), _max_bf16x2(r0[2], r0[3]))
                b1 = _max_bf16x2(_max_bf16x2(r1[0], r1[1]), _max_bf16x2(r1[2], r1[3]))
                b2 = _max_bf16x2(_max_bf16x2(r2[0], r2[1]), _max_bf16x2(r2[2], r2[3]))
                b3 = _max_bf16x2(_max_bf16x2(r3[0], r3[1]), _max_bf16x2(r3[2], r3[3]))
                ball = _max_bf16x2(_max_bf16x2(b0, b1), _max_bf16x2(b2, b3))

                if _bf16x2_max_to_f32(ball) >= piv0_raw:
                    if _bf16x2_max_to_f32(b0) >= piv0_raw:
                        base = v * cutlass.Int32(8)
                        for kk in cutlass.range_constexpr(4):
                            raw_lo = _bf16x2_lo_to_f32(r0[kk])
                            if raw_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (raw_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((raw_lo - M) * scale)
                                    m0 = m0 + e
                                    if raw_lo > piv1_raw:
                                        m1 = m1 + e
                            raw_hi = _bf16x2_hi_to_f32(r0[kk])
                            if raw_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (raw_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((raw_hi - M) * scale)
                                    m0 = m0 + e
                                    if raw_hi > piv1_raw:
                                        m1 = m1 + e
                    if _bf16x2_max_to_f32(b1) >= piv0_raw:
                        base = v1 * cutlass.Int32(8)
                        for kk in cutlass.range_constexpr(4):
                            raw_lo = _bf16x2_lo_to_f32(r1[kk])
                            if raw_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (raw_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((raw_lo - M) * scale)
                                    m0 = m0 + e
                                    if raw_lo > piv1_raw:
                                        m1 = m1 + e
                            raw_hi = _bf16x2_hi_to_f32(r1[kk])
                            if raw_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (raw_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((raw_hi - M) * scale)
                                    m0 = m0 + e
                                    if raw_hi > piv1_raw:
                                        m1 = m1 + e
                    if _bf16x2_max_to_f32(b2) >= piv0_raw:
                        base = v2 * cutlass.Int32(8)
                        for kk in cutlass.range_constexpr(4):
                            raw_lo = _bf16x2_lo_to_f32(r2[kk])
                            if raw_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (raw_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((raw_lo - M) * scale)
                                    m0 = m0 + e
                                    if raw_lo > piv1_raw:
                                        m1 = m1 + e
                            raw_hi = _bf16x2_hi_to_f32(r2[kk])
                            if raw_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (raw_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((raw_hi - M) * scale)
                                    m0 = m0 + e
                                    if raw_hi > piv1_raw:
                                        m1 = m1 + e
                    if _bf16x2_max_to_f32(b3) >= piv0_raw:
                        base = v3 * cutlass.Int32(8)
                        for kk in cutlass.range_constexpr(4):
                            raw_lo = _bf16x2_lo_to_f32(r3[kk])
                            if raw_lo >= piv0_raw:
                                idx_lo = base + cutlass.Int32(2 * kk)
                                if (raw_lo > piv0_raw) or (idx_lo < piv0_idx):
                                    e = cute.arch.exp2((raw_lo - M) * scale)
                                    m0 = m0 + e
                                    if raw_lo > piv1_raw:
                                        m1 = m1 + e
                            raw_hi = _bf16x2_hi_to_f32(r3[kk])
                            if raw_hi >= piv0_raw:
                                idx_hi = base + cutlass.Int32(2 * kk + 1)
                                if (raw_hi > piv0_raw) or (idx_hi < piv0_idx):
                                    e = cute.arch.exp2((raw_hi - M) * scale)
                                    m0 = m0 + e
                                    if raw_hi > piv1_raw:
                                        m1 = m1 + e
                v = v + stride4

            while v < v_end:
                cute.autovec_copy(gRow[None, v], r0)
                b0 = _max_bf16x2(_max_bf16x2(r0[0], r0[1]), _max_bf16x2(r0[2], r0[3]))
                if _bf16x2_max_to_f32(b0) >= piv0_raw:
                    base = v * cutlass.Int32(8)
                    for kk in cutlass.range_constexpr(4):
                        raw_lo = _bf16x2_lo_to_f32(r0[kk])
                        if raw_lo >= piv0_raw:
                            idx_lo = base + cutlass.Int32(2 * kk)
                            if (raw_lo > piv0_raw) or (idx_lo < piv0_idx):
                                e = cute.arch.exp2((raw_lo - M) * scale)
                                m0 = m0 + e
                                if raw_lo > piv1_raw:
                                    m1 = m1 + e
                        raw_hi = _bf16x2_hi_to_f32(r0[kk])
                        if raw_hi >= piv0_raw:
                            idx_hi = base + cutlass.Int32(2 * kk + 1)
                            if (raw_hi > piv0_raw) or (idx_hi < piv0_idx):
                                e = cute.arch.exp2((raw_hi - M) * scale)
                                m0 = m0 + e
                                if raw_hi > piv1_raw:
                                    m1 = m1 + e
                v = v + cutlass.Int32(self.threads)
        else:
            gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (4,))
            r0 = cute.make_rmem_tensor((4,), cutlass.Float32)
            r1 = cute.make_rmem_tensor((4,), cutlass.Float32)
            r2 = cute.make_rmem_tensor((4,), cutlass.Float32)
            r3 = cute.make_rmem_tensor((4,), cutlass.Float32)

            stride4 = cutlass.Int32(self.threads * 4)
            v = v_start + tidx
            v_lim4 = v_end - cutlass.Int32(self.threads * 3)
            while v < v_lim4:
                v1 = v + cutlass.Int32(self.threads)
                v2 = v + cutlass.Int32(self.threads * 2)
                v3 = v + cutlass.Int32(self.threads * 3)
                cute.autovec_copy(gRow[None, v], r0)
                cute.autovec_copy(gRow[None, v1], r1)
                cute.autovec_copy(gRow[None, v2], r2)
                cute.autovec_copy(gRow[None, v3], r3)

                b0 = _fmax_nan_safe(_fmax_nan_safe(r0[0], r0[1]), _fmax_nan_safe(r0[2], r0[3]))
                b1 = _fmax_nan_safe(_fmax_nan_safe(r1[0], r1[1]), _fmax_nan_safe(r1[2], r1[3]))
                b2 = _fmax_nan_safe(_fmax_nan_safe(r2[0], r2[1]), _fmax_nan_safe(r2[2], r2[3]))
                b3 = _fmax_nan_safe(_fmax_nan_safe(r3[0], r3[1]), _fmax_nan_safe(r3[2], r3[3]))
                ball = _fmax_nan_safe(_fmax_nan_safe(b0, b1), _fmax_nan_safe(b2, b3))

                if ball >= piv0_raw:
                    if b0 >= piv0_raw:
                        base = v * cutlass.Int32(4)
                        for kk in cutlass.range_constexpr(4):
                            raw = r0[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e
                                    if raw > piv1_raw:
                                        m1 = m1 + e
                    if b1 >= piv0_raw:
                        base = v1 * cutlass.Int32(4)
                        for kk in cutlass.range_constexpr(4):
                            raw = r1[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e
                                    if raw > piv1_raw:
                                        m1 = m1 + e
                    if b2 >= piv0_raw:
                        base = v2 * cutlass.Int32(4)
                        for kk in cutlass.range_constexpr(4):
                            raw = r2[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e
                                    if raw > piv1_raw:
                                        m1 = m1 + e
                    if b3 >= piv0_raw:
                        base = v3 * cutlass.Int32(4)
                        for kk in cutlass.range_constexpr(4):
                            raw = r3[kk]
                            if raw >= piv0_raw:
                                idx = base + cutlass.Int32(kk)
                                if (raw > piv0_raw) or (idx < piv0_idx):
                                    e = cute.arch.exp2((raw - M) * scale)
                                    m0 = m0 + e
                                    if raw > piv1_raw:
                                        m1 = m1 + e
                v = v + stride4

            while v < v_end:
                cute.autovec_copy(gRow[None, v], r0)
                b0 = _fmax_nan_safe(_fmax_nan_safe(r0[0], r0[1]), _fmax_nan_safe(r0[2], r0[3]))
                if b0 >= piv0_raw:
                    base = v * cutlass.Int32(4)
                    for kk in cutlass.range_constexpr(4):
                        raw = r0[kk]
                        if raw >= piv0_raw:
                            idx = base + cutlass.Int32(kk)
                            if (raw > piv0_raw) or (idx < piv0_idx):
                                e = cute.arch.exp2((raw - M) * scale)
                                m0 = m0 + e
                                if raw > piv1_raw:
                                    m1 = m1 + e
                v = v + cutlass.Int32(self.threads)

        return m0, m1

    @cute.jit
    def _dual_pivot_verify_full_row(
        self,
        logits: cute.Tensor,
        row_id: cutlass.Int32,
        n_vecs: cutlass.Int32,
        M: cutlass.Float32,
        scale: cutlass.Float32,
        piv0_raw: cutlass.Float32,
        piv0_idx: cutlass.Int32,
        piv1_raw: cutlass.Float32,
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        m0, m1 = self._dual_pivot_verify_slice(
            logits, row_id, cutlass.Int32(0), n_vecs, M, scale, piv0_raw, piv0_idx, piv1_raw, tidx
        )
        m0 = _warp_sum_f32(m0)
        m1 = _warp_sum_f32(m1)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = m0
            s_warp_f2[wid] = m1
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            w0 = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            w1 = s_warp_f2[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            t0 = _warp_sum_f32(w0)
            t1 = _warp_sum_f32(w1)
            if lane == cutlass.Int32(0):
                s_out_f[0] = t0
                s_out_f[1] = t1
        cute.arch.sync_threads()

    @cute.jit
    def _rejection_loop_from_bracket(
        self,
        logits: cute.Tensor,
        row_id: cutlass.Int32,
        gRow: cute.Tensor,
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
        s_warp_f: cute.Tensor,
        s_warp_f2: cute.Tensor,
        s_warp_i: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
    ) -> cutlass.Int32:
        """Exact dual-pivot rejection loop using zero-barrier warp-chunked active draw."""
        low_raw = low_raw_init
        low_idx = low_idx_init
        high_raw = high_raw_init
        accepted = cutlass.Int32(0)
        result_tok = argmax_idx
        rnd = start_round

        while (accepted == cutlass.Int32(0)) and (rnd < cutlass.Int32(32)):
            u_r = _u32_to_f32(u0_bits) if rnd == cutlass.Int32(0) else _next_u01(u0_bits, rnd)
            self._sample_active_full_row_fast(
                gRow, n_vecs, M, scale, low_raw, low_idx, u_r,
                s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx,
            )
            c_idx = s_out_i[0]
            c_raw = s_out_f[0]

            if (c_idx < cutlass.Int32(0)) or (c_idx == argmax_idx):
                result_tok = argmax_idx
                accepted = cutlass.Int32(1)
            else:
                piv1_raw = cutlass.Float32(0.5) * (c_raw + high_raw)
                if c_raw >= high_raw:
                    piv1_raw = c_raw
                self._dual_pivot_verify_full_row(
                    logits, row_id, n_vecs, M, scale, c_raw, c_idx, piv1_raw,
                    s_warp_f, s_warp_f2, s_out_f, tidx,
                )
                m0 = s_out_f[0]
                m1 = s_out_f[1]

                if m0 < P_target:
                    result_tok = c_idx
                    accepted = cutlass.Int32(1)
                elif m1 >= P_target:
                    low_raw = piv1_raw
                    low_idx = cutlass.Int32(-1)
                else:
                    low_raw = c_raw
                    low_idx = c_idx
                    high_raw = piv1_raw
            rnd = rnd + cutlass.Int32(1)

        return result_tok

    # -----------------------------------------------------------------------
    # Path A: Pure top_p Single-CTA kernel (B >= 64, 512 threads, 1 launch!)
    # -----------------------------------------------------------------------

    @cute.kernel
    def kernel_single_cta_topp(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
    ):
        """1 CTA/row warp-chunked online softmax + 4x-SIMD dual-pivot rejection sampling."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_warp_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_warp_z = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        u_raw = uniform_rand[row_id]
        u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
        u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
        if u > u_max:
            u = u_max
        u0_bits = _f32_to_u32(u)

        is_greedy = (not (temp > cutlass.Float32(0.0))) or (not (p_val > cutlass.Float32(0.0)))
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
        n_vecs = cute.size(gRow, mode=[1])

        # Pass 1: Warp-partitioned online exp2 softmax tracking bit-exact M_raw = max(raw).
        vecs_per_warp = (n_vecs + cutlass.Int32(self.num_warps - 1)) // cutlass.Int32(self.num_warps)
        w_start = wid * vecs_per_warp
        w_end = w_start + vecs_per_warp
        if w_end > n_vecs:
            w_end = n_vecs

        v0 = w_start + lane
        m_loc = cutlass.Float32(-float("inf"))
        z_loc = cutlass.Float32(0.0)
        idx_loc = v0 * cutlass.Int32(self.vec_size) if v0 < w_end else cutlass.Int32(_MAX_I32)

        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        yVec = cute.make_rmem_tensor((self.vec_size,), cutlass.Float32)

        v = v0
        while v < w_end:
            cute.autovec_copy(gRow[None, v], rVec)
            base = v * cutlass.Int32(self.vec_size)
            v_max = cutlass.Float32(-float("inf"))
            v_idx = cutlass.Int32(_MAX_I32)
            for kk in cutlass.range_constexpr(self.vec_size):
                raw = cutlass.Float32(rVec[kk])
                if raw > cutlass.Float32(-float("inf")):
                    yVec[kk] = raw
                    if raw > v_max:
                        v_max = raw
                        v_idx = base + cutlass.Int32(kk)
                else:
                    yVec[kk] = cutlass.Float32(-float("inf"))

            if v_max > cutlass.Float32(-float("inf")):
                if v_max > m_loc:
                    if m_loc > cutlass.Float32(-float("inf")):
                        z_loc = z_loc * cute.arch.exp2((m_loc - v_max) * scale)
                    m_loc = v_max
                    idx_loc = v_idx
                if not is_greedy:
                    if m_loc < cutlass.Float32(float("inf")):
                        for kk in cutlass.range_constexpr(self.vec_size):
                            rv = yVec[kk]
                            if rv > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((rv - m_loc) * scale)
            v = v + cutlass.Int32(32)

        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        m_w = _unpack_val(p64)
        z_scaled = (
            z_loc * cute.arch.exp2((m_loc - m_w) * scale)
            if (m_loc > cutlass.Float32(-float("inf"))) and (m_w < cutlass.Float32(float("inf")))
            else cutlass.Float32(0.0)
        )
        z_w = _warp_sum_f32(z_scaled)
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
            s_warp_m[wid] = m_w
            s_warp_z[wid] = z_w
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Uint64(0)
            gp = _warp_max_u64(wp)
            M_g = _unpack_val(gp)
            am_g = _unpack_idx(gp)

            wm = s_warp_m[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(-float("inf"))
            wz = s_warp_z[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            chunk_m = (
                wz * cute.arch.exp2((wm - M_g) * scale)
                if (lane < cutlass.Int32(self.num_warps))
                and (wm > cutlass.Float32(-float("inf")))
                and (M_g < cutlass.Float32(float("inf")))
                else cutlass.Float32(0.0)
            )
            chunk_cdf = _warp_inclusive_scan_f32(chunk_m, lane)
            Z_g = cute.arch.shuffle_sync(chunk_cdf, cutlass.Int32(self.num_warps - 1))
            u_target = u * Z_g

            w_win_i = cutlass.Int32(self.num_warps - 1)
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(self.num_warps)) and (chunk_cdf > u_target))
            if mask != cutlass.Int32(0):
                w_win = cute.arch.inline_ptx(
                    "brev.b32 $0, $1;",
                    write_only_types=[cutlass.Uint32],
                    read_only_args=[cutlass.Uint32(mask)],
                )
                w_win_i = cute.arch.inline_ptx(
                    "clz.b32 $0, $1;",
                    write_only_types=[cutlass.Int32],
                    read_only_args=[w_win],
                )
            prev_cdf = cute.arch.shuffle_sync(chunk_cdf, w_win_i - cutlass.Int32(1)) if w_win_i > cutlass.Int32(0) else cutlass.Float32(0.0)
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

        early_exit = (
            is_greedy
            or (M == cutlass.Float32(-float("inf")))
            or (M == cutlass.Float32(float("inf")))
            or ((cutlass.Float32(1.0) >= (p_val * Z)) and (p_val < cutlass.Float32(1.0)))
        )

        if early_exit:
            if tidx == cutlass.Int32(0):
                out_tokens[row_id] = argmax_idx if M > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
        else:
            cw_start = w_win * vecs_per_warp
            cw_end = cw_start + vecs_per_warp
            if cw_end > n_vecs:
                cw_end = n_vecs

            self._scan_narrow_chunk_for_cand(
                gRow, cw_start, cw_end, M, scale,
                cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), rem_u,
                s_warp_z, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx,
            )
            c_idx = s_out_i[0]
            c_raw = s_out_f[0]

            if (p_val >= cutlass.Float32(1.0)) or (c_idx == argmax_idx) or (c_idx < cutlass.Int32(0)):
                if tidx == cutlass.Int32(0):
                    out_tokens[row_id] = c_idx if c_idx >= cutlass.Int32(0) else argmax_idx
            else:
                P_target = p_val * Z
                M_raw = M
                piv1_raw = cutlass.Float32(0.5) * (c_raw + M_raw)
                if c_raw >= M_raw:
                    piv1_raw = c_raw
                self._dual_pivot_verify_full_row(
                    logits, row_id, n_vecs, M, scale, c_raw, c_idx, piv1_raw,
                    s_warp_z, s_warp_f2, s_out_f, tidx,
                )
                m0 = s_out_f[0]
                m1 = s_out_f[1]

                if m0 < P_target:
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = c_idx
                else:
                    low_raw = piv1_raw if m1 >= P_target else c_raw
                    low_idx = cutlass.Int32(-1) if m1 >= P_target else c_idx
                    high_raw = M_raw if m1 >= P_target else piv1_raw
                    res_tok = self._rejection_loop_from_bracket(
                        logits, row_id, gRow, n_vecs, M, scale, P_target, argmax_idx, u0_bits,
                        low_raw, low_idx, high_raw, cutlass.Int32(1),
                        s_warp_z, s_warp_f2, s_warp_i, s_out_i, s_out_f, tidx,
                    )
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Path B: Pure top_p Split-V 2-Kernel Pipeline with PDL (B < 64, 512 thr)
    # -----------------------------------------------------------------------

    @cute.kernel
    def kernel_split_pass1_topp(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        ws_counters: cute.Tensor,
        splits: cutlass.Int32,
    ):
        """Split-V Pass 1: S CTAs/row online softmax + last-CTA single-slice Round-0 draw!"""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)
        s_flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        u_raw = uniform_rand[row_id]
        u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
        u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
        if u > u_max:
            u = u_max

        is_greedy = (not (temp > cutlass.Float32(0.0))) or (not (p_val > cutlass.Float32(0.0)))
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
        n_vecs = cute.size(gRow, mode=[1])

        vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
        v_start = split_id * vecs_per_split
        v_end = v_start + vecs_per_split
        if v_end > n_vecs:
            v_end = n_vecs

        v0 = v_start + tidx
        m_loc = cutlass.Float32(-float("inf"))
        z_loc = cutlass.Float32(0.0)
        idx_loc = v0 * cutlass.Int32(self.vec_size) if v0 < v_end else cutlass.Int32(_MAX_I32)

        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        yVec = cute.make_rmem_tensor((self.vec_size,), cutlass.Float32)

        v = v0
        while v < v_end:
            cute.autovec_copy(gRow[None, v], rVec)
            base = v * cutlass.Int32(self.vec_size)
            v_max = cutlass.Float32(-float("inf"))
            v_idx = cutlass.Int32(_MAX_I32)
            for kk in cutlass.range_constexpr(self.vec_size):
                raw = cutlass.Float32(rVec[kk])
                if raw > cutlass.Float32(-float("inf")):
                    yVec[kk] = raw
                    if raw > v_max:
                        v_max = raw
                        v_idx = base + cutlass.Int32(kk)
                else:
                    yVec[kk] = cutlass.Float32(-float("inf"))

            if v_max > cutlass.Float32(-float("inf")):
                if v_max > m_loc:
                    if m_loc > cutlass.Float32(-float("inf")):
                        z_loc = z_loc * cute.arch.exp2((m_loc - v_max) * scale)
                    m_loc = v_max
                    idx_loc = v_idx
                if not is_greedy:
                    if m_loc < cutlass.Float32(float("inf")):
                        for kk in cutlass.range_constexpr(self.vec_size):
                            rv = yVec[kk]
                            if rv > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((rv - m_loc) * scale)
            v = v + cutlass.Int32(self.threads)

        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Uint64(0)
            bp = _warp_max_u64(wp)
            if lane == cutlass.Int32(0):
                s_warp_u64[0] = bp
        cute.arch.sync_threads()

        slice_p64 = s_warp_u64[0]
        m_s = _unpack_val(slice_p64)
        idx_s = _unpack_idx(slice_p64)

        z_scaled = (
            z_loc * cute.arch.exp2((m_loc - m_s) * scale)
            if (m_loc > cutlass.Float32(-float("inf"))) and (m_s < cutlass.Float32(float("inf")))
            else cutlass.Float32(0.0)
        )
        z_w = _warp_sum_f32(z_scaled)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = z_w
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            zw = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            z_s = _warp_sum_f32(zw)
            if lane == cutlass.Int32(0):
                slot = row_id * splits + split_id
                ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot] = m_s
                ws_f32[cutlass.Int32(_WS_F32_SLICE_Z) + slot] = z_s
                ws_i32[cutlass.Int32(_WS_I32_SLICE_IDX) + slot] = idx_s
                cute.arch.fence_acq_rel_gpu()
                old = cute.arch.atomic_add(
                    ws_counters.iterator + row_id,
                    cutlass.Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                s_flag[0] = cutlass.Int32(1) if old == (splits - cutlass.Int32(1)) else cutlass.Int32(0)
        cute.arch.sync_threads()

        if s_flag[0] == cutlass.Int32(1):
            # All cross-CTA slice reads use acquire/gpu to guarantee L1 coherence on SM103!
            cute.arch.fence_acq_rel_gpu()
            if wid == cutlass.Int32(0):
                best_p = cutlass.Uint64(0)
                si = lane
                while si < splits:
                    slot = row_id * splits + si
                    ms = cute.arch.load(
                        ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M) + slot),
                        cutlass.Float32,
                        sem="acquire",
                        scope="gpu",
                    )
                    ixs = cute.arch.load(
                        ws_i32.iterator + (cutlass.Int32(_WS_I32_SLICE_IDX) + slot),
                        cutlass.Int32,
                        sem="acquire",
                        scope="gpu",
                    )
                    cp = _pack_val_idx(ms, ixs)
                    if cp > best_p:
                        best_p = cp
                    si = si + cutlass.Int32(32)
                best_p = _warp_max_u64(best_p)
                M_g = _unpack_val(best_p)
                am_g = _unpack_idx(best_p)

                z_lo = cutlass.Float32(0.0)
                z_hi = cutlass.Float32(0.0)
                if (M_g > cutlass.Float32(-float("inf"))) and (M_g < cutlass.Float32(float("inf"))):
                    if lane < splits:
                        slot0 = row_id * splits + lane
                        ms0 = cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M) + slot0),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
                        zs0 = cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_Z) + slot0),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
                        if ms0 > cutlass.Float32(-float("inf")):
                            z_lo = zs0 * cute.arch.exp2((ms0 - M_g) * scale)
                    s1 = lane + cutlass.Int32(32)
                    if s1 < splits:
                        slot1 = row_id * splits + s1
                        ms1 = cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M) + slot1),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
                        zs1 = cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_Z) + slot1),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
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
                    rev = cute.arch.inline_ptx(
                        "brev.b32 $0, $1;",
                        write_only_types=[cutlass.Uint32],
                        read_only_args=[cutlass.Uint32(mask_lo)],
                    )
                    s_win = cute.arch.inline_ptx(
                        "clz.b32 $0, $1;",
                        write_only_types=[cutlass.Int32],
                        read_only_args=[rev],
                    )
                    prev_m = cute.arch.shuffle_sync(cdf_lo, s_win - cutlass.Int32(1)) if s_win > cutlass.Int32(0) else cutlass.Float32(0.0)
                else:
                    mask_hi = cute.arch.vote_ballot_sync(((lane + cutlass.Int32(32)) < splits) and (cdf_hi > u_target))
                    if mask_hi != cutlass.Int32(0):
                        rev = cute.arch.inline_ptx(
                            "brev.b32 $0, $1;",
                            write_only_types=[cutlass.Uint32],
                            read_only_args=[cutlass.Uint32(mask_hi)],
                        )
                        l_win = cute.arch.inline_ptx(
                            "clz.b32 $0, $1;",
                            write_only_types=[cutlass.Int32],
                            read_only_args=[rev],
                        )
                        s_win = cutlass.Int32(32) + l_win
                        prev_m = cute.arch.shuffle_sync(cdf_hi, l_win - cutlass.Int32(1)) if l_win > cutlass.Int32(0) else tot_lo
                    else:
                        # Fallback to last split's preceding CDF
                        if splits <= cutlass.Int32(32):
                            prev_m = cute.arch.shuffle_sync(cdf_lo, splits - cutlass.Int32(2)) if splits > cutlass.Int32(1) else cutlass.Float32(0.0)
                        else:
                            prev_m = cute.arch.shuffle_sync(cdf_hi, splits - cutlass.Int32(34)) if splits > cutlass.Int32(33) else tot_lo

                if lane == cutlass.Int32(0):
                    early = (
                        is_greedy
                        or (M_g == cutlass.Float32(-float("inf")))
                        or (M_g == cutlass.Float32(float("inf")))
                        or ((cutlass.Float32(1.0) >= (p_val * Z_g)) and (p_val < cutlass.Float32(1.0)))
                    )
                    ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id] = M_g
                    ws_f32[cutlass.Int32(_WS_F32_META_MRAW) + row_id] = M_g
                    ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id] = Z_g
                    ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id] = am_g
                    ws_counters[row_id] = cutlass.Int32(0)

                    s_out_f[0] = M_g
                    s_out_f[1] = u_target - prev_m
                    s_out_i[0] = am_g
                    s_out_i[1] = s_win
                    if early:
                        ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(1)
                        out_tokens[row_id] = am_g if M_g > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
                        s_flag[1] = cutlass.Int32(1)
                    else:
                        s_flag[1] = cutlass.Int32(0)
            cute.arch.sync_threads()

            if s_flag[1] == cutlass.Int32(0):
                M_g = s_out_f[0]
                rem_u = s_out_f[1]
                am_g = s_out_i[0]
                s_win = s_out_i[1]
                sw_start = s_win * vecs_per_split
                sw_end = sw_start + vecs_per_split
                if sw_end > n_vecs:
                    sw_end = n_vecs

                self._scan_narrow_chunk_for_cand(
                    gRow, sw_start, sw_end, M_g, scale,
                    cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), rem_u,
                    s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx,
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
                        ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_split_pass2_topp(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        ws_counters: cute.Tensor,
        splits: cutlass.Int32,
    ):
        """Split-V Pass 2: parallel 4x-SIMD L2 dual-pivot verification + fast zero-barrier fallback."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()

        if ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] == cutlass.Int32(0):
            smem = SmemAllocator()
            s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
            s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)
            s_flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2,)), byte_alignment=16)

            lane = tidx & cutlass.Int32(31)
            wid = tidx >> cutlass.Int32(5)

            M = ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id]
            M_raw = ws_f32[cutlass.Int32(_WS_F32_META_MRAW) + row_id]
            Z = ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id]
            c_raw = ws_f32[cutlass.Int32(_WS_F32_META_CAND_RAW) + row_id]
            c_idx = ws_i32[cutlass.Int32(_WS_I32_META_CAND_IDX) + row_id]
            argmax_idx = ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id]

            temp = temperatures[row_id]
            p_val = top_p[row_id]
            scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)
            piv1_raw = cutlass.Float32(0.5) * (c_raw + M_raw)
            if c_raw >= M_raw:
                piv1_raw = c_raw

            gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
            n_vecs = cute.size(gRow, mode=[1])

            vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
            v_start = split_id * vecs_per_split
            v_end = v_start + vecs_per_split
            if v_end > n_vecs:
                v_end = n_vecs

            m0, m1 = self._dual_pivot_verify_slice(
                logits, row_id, v_start, v_end, M, scale, c_raw, c_idx, piv1_raw, tidx
            )
            m0 = _warp_sum_f32(m0)
            m1 = _warp_sum_f32(m1)
            if lane == cutlass.Int32(0):
                s_warp_f[wid] = m0
                s_warp_f2[wid] = m1
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                w0 = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
                w1 = s_warp_f2[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
                t0 = _warp_sum_f32(w0)
                t1 = _warp_sum_f32(w1)
                if lane == cutlass.Int32(0):
                    slot = row_id * splits + split_id
                    ws_f32[cutlass.Int32(_WS_F32_SLICE_M0) + slot] = t0
                    ws_f32[cutlass.Int32(_WS_F32_SLICE_M1) + slot] = t1
                    cute.arch.fence_acq_rel_gpu()
                    old = cute.arch.atomic_add(
                        ws_counters.iterator + row_id,
                        cutlass.Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    s_flag[0] = cutlass.Int32(1) if old == (splits - cutlass.Int32(1)) else cutlass.Int32(0)
            cute.arch.sync_threads()

            if s_flag[0] == cutlass.Int32(1):
                cute.arch.fence_acq_rel_gpu()
                if wid == cutlass.Int32(0):
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    si = lane
                    while si < splits:
                        slot = row_id * splits + si
                        a0 = a0 + cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M0) + slot),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
                        a1 = a1 + cute.arch.load(
                            ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M1) + slot),
                            cutlass.Float32,
                            sem="acquire",
                            scope="gpu",
                        )
                        si = si + cutlass.Int32(32)
                    tot0 = _warp_sum_f32(a0)
                    tot1 = _warp_sum_f32(a1)
                    if lane == cutlass.Int32(0):
                        ws_counters[row_id] = cutlass.Int32(0)
                        s_out_f[0] = tot0
                        s_out_f[1] = tot1
                cute.arch.sync_threads()

                tot0 = s_out_f[0]
                tot1 = s_out_f[1]
                P_target = p_val * Z
                if tot0 < P_target:
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = c_idx
                else:
                    u_raw = uniform_rand[row_id]
                    u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
                    u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
                    if u > u_max:
                        u = u_max
                    u0_bits = _f32_to_u32(u)
                    low_raw = piv1_raw if tot1 >= P_target else c_raw
                    low_idx = cutlass.Int32(-1) if tot1 >= P_target else c_idx
                    high_raw = M_raw if tot1 >= P_target else piv1_raw
                    res_tok = self._rejection_loop_from_bracket(
                        logits, row_id, gRow, n_vecs, M, scale, P_target, argmax_idx, u0_bits,
                        low_raw, low_idx, high_raw, cutlass.Int32(1),
                        s_warp_f, s_warp_f2, s_warp_i, s_out_i, s_out_f, tidx,
                    )
                    if tidx == cutlass.Int32(0):
                        out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Path C: Fast 8-Pivot Octary Top-K + Top-P (ordered-u32 exact fallback)
    # -----------------------------------------------------------------------

    @cute.jit
    def _count_8_pivots_slice(
        self,
        gRow: cute.Tensor,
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
    ):
        """Count elements >= p0..p7 (p0 > p1 > ... > p7) across [v_start, v_end) into s_piv_c[0..7]."""
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        c0 = cutlass.Int32(0)
        c1 = cutlass.Int32(0)
        c2 = cutlass.Int32(0)
        c3 = cutlass.Int32(0)
        c4 = cutlass.Int32(0)
        c5 = cutlass.Int32(0)
        c6 = cutlass.Int32(0)
        c7 = cutlass.Int32(0)

        rVec0 = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        rVec1 = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        stride2 = cutlass.Int32(self.threads * 2)
        v = v_start + tidx
        v_lim2 = v_end - cutlass.Int32(self.threads)

        while v < v_lim2:
            v1 = v + cutlass.Int32(self.threads)
            cute.autovec_copy(gRow[None, v], rVec0)
            cute.autovec_copy(gRow[None, v1], rVec1)
            vm0 = cutlass.Float32(rVec0[0])
            vm1 = cutlass.Float32(rVec1[0])
            for kk in cutlass.range_constexpr(1, self.vec_size):
                vm0 = _fmax_nan_safe(vm0, cutlass.Float32(rVec0[kk]))
                vm1 = _fmax_nan_safe(vm1, cutlass.Float32(rVec1[kk]))
            if (vm0 >= p7) and (vm0 > cutlass.Float32(-float("inf"))):
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec0[kk])
                    if (raw >= p7) and (raw > cutlass.Float32(-float("inf"))):
                        c7 = c7 + cutlass.Int32(1)
                        if raw >= p6:
                            c6 = c6 + cutlass.Int32(1)
                            if raw >= p5:
                                c5 = c5 + cutlass.Int32(1)
                                if raw >= p4:
                                    c4 = c4 + cutlass.Int32(1)
                                    if raw >= p3:
                                        c3 = c3 + cutlass.Int32(1)
                                        if raw >= p2:
                                            c2 = c2 + cutlass.Int32(1)
                                            if raw >= p1:
                                                c1 = c1 + cutlass.Int32(1)
                                                if raw >= p0:
                                                    c0 = c0 + cutlass.Int32(1)
            if (vm1 >= p7) and (vm1 > cutlass.Float32(-float("inf"))):
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec1[kk])
                    if (raw >= p7) and (raw > cutlass.Float32(-float("inf"))):
                        c7 = c7 + cutlass.Int32(1)
                        if raw >= p6:
                            c6 = c6 + cutlass.Int32(1)
                            if raw >= p5:
                                c5 = c5 + cutlass.Int32(1)
                                if raw >= p4:
                                    c4 = c4 + cutlass.Int32(1)
                                    if raw >= p3:
                                        c3 = c3 + cutlass.Int32(1)
                                        if raw >= p2:
                                            c2 = c2 + cutlass.Int32(1)
                                            if raw >= p1:
                                                c1 = c1 + cutlass.Int32(1)
                                                if raw >= p0:
                                                    c0 = c0 + cutlass.Int32(1)
            v = v + stride2

        while v < v_end:
            cute.autovec_copy(gRow[None, v], rVec0)
            vm0 = cutlass.Float32(rVec0[0])
            for kk in cutlass.range_constexpr(1, self.vec_size):
                vm0 = _fmax_nan_safe(vm0, cutlass.Float32(rVec0[kk]))
            if (vm0 >= p7) and (vm0 > cutlass.Float32(-float("inf"))):
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec0[kk])
                    if (raw >= p7) and (raw > cutlass.Float32(-float("inf"))):
                        c7 = c7 + cutlass.Int32(1)
                        if raw >= p6:
                            c6 = c6 + cutlass.Int32(1)
                            if raw >= p5:
                                c5 = c5 + cutlass.Int32(1)
                                if raw >= p4:
                                    c4 = c4 + cutlass.Int32(1)
                                    if raw >= p3:
                                        c3 = c3 + cutlass.Int32(1)
                                        if raw >= p2:
                                            c2 = c2 + cutlass.Int32(1)
                                            if raw >= p1:
                                                c1 = c1 + cutlass.Int32(1)
                                                if raw >= p0:
                                                    c0 = c0 + cutlass.Int32(1)
            v = v + cutlass.Int32(self.threads)

        c0 = _warp_sum_i32(c0)
        c1 = _warp_sum_i32(c1)
        c2 = _warp_sum_i32(c2)
        c3 = _warp_sum_i32(c3)
        c4 = _warp_sum_i32(c4)
        c5 = _warp_sum_i32(c5)
        c6 = _warp_sum_i32(c6)
        c7 = _warp_sum_i32(c7)
        if lane == cutlass.Int32(0):
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(0)] = c0
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(1)] = c1
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(2)] = c2
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(3)] = c3
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(4)] = c4
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(5)] = c5
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(6)] = c6
            s_piv_c[wid * cutlass.Int32(8) + cutlass.Int32(7)] = c7
        cute.arch.sync_threads()

        if tidx < cutlass.Int32(8):
            tot = cutlass.Int32(0)
            for w_i in cutlass.range_constexpr(self.num_warps):
                tot = tot + s_piv_c[cutlass.Int32(w_i * 8) + tidx]
            s_piv_c[tidx] = tot
        cute.arch.sync_threads()

    @cute.jit
    def _find_kth_tie_idx_bound(
        self,
        gRow: cute.Tensor,
        n_vecs: cutlass.Int32,
        tau_k: cutlass.Float32,
        rem_k: cutlass.Int32,
        s_warp_i: cute.Tensor,
        s_out_i: cute.Tensor,
        tidx: cutlass.Int32,
    ) -> cutlass.Int32:
        """Return `kth_idx + 1` where `kth_idx` is the `rem_k`-th (1-based) token with `raw == tau_k`."""
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        vecs_per_warp = (n_vecs + cutlass.Int32(self.num_warps - 1)) // cutlass.Int32(self.num_warps)
        w_start = wid * vecs_per_warp
        w_end = w_start + vecs_per_warp
        if w_end > n_vecs:
            w_end = n_vecs

        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        w_cnt = cutlass.Int32(0)
        v = w_start + lane
        while v < w_end:
            cute.autovec_copy(gRow[None, v], rVec)
            for kk in cutlass.range_constexpr(self.vec_size):
                if cutlass.Float32(rVec[kk]) == tau_k:
                    w_cnt = w_cnt + cutlass.Int32(1)
            v = v + cutlass.Int32(32)
        w_cnt = _warp_sum_i32(w_cnt)
        if lane == cutlass.Int32(0):
            s_warp_i[wid] = w_cnt
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wc = s_warp_i[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(0)
            cdf = _warp_inclusive_scan_i32(wc, lane)
            w_win = cutlass.Int32(self.num_warps - 1)
            mask = cute.arch.vote_ballot_sync((lane < cutlass.Int32(self.num_warps)) and (cdf >= rem_k))
            if mask != cutlass.Int32(0):
                rev = cute.arch.inline_ptx(
                    "brev.b32 $0, $1;",
                    write_only_types=[cutlass.Uint32],
                    read_only_args=[cutlass.Uint32(mask)],
                )
                w_win = cute.arch.inline_ptx(
                    "clz.b32 $0, $1;",
                    write_only_types=[cutlass.Int32],
                    read_only_args=[rev],
                )
            prev_c = cute.arch.shuffle_sync(cdf, w_win - cutlass.Int32(1)) if w_win > cutlass.Int32(0) else cutlass.Int32(0)
            if lane == cutlass.Int32(0):
                s_out_i[0] = cutlass.Int32(_MAX_I32)
                s_out_i[1] = w_win
                s_out_i[2] = rem_k - prev_c
        cute.arch.sync_threads()

        w_win = s_out_i[1]
        target = s_out_i[2]
        cw_s = w_win * vecs_per_warp
        cw_e = cw_s + vecs_per_warp
        if cw_e > n_vecs:
            cw_e = n_vecs

        running = cutlass.Int32(0)
        found = cutlass.Int32(0)
        tile = cw_s
        while (tile < cw_e) and (found == cutlass.Int32(0)):
            vt = tile + tidx
            t_cnt = cutlass.Int32(0)
            if vt < cw_e:
                cute.autovec_copy(gRow[None, vt], rVec)
                for kk in cutlass.range_constexpr(self.vec_size):
                    if cutlass.Float32(rVec[kk]) == tau_k:
                        t_cnt = t_cnt + cutlass.Int32(1)
            w_incl = _warp_inclusive_scan_i32(t_cnt, lane)
            w_prev = cute.arch.shuffle_sync_up(w_incl, offset=1, mask_and_clamp=0)
            w_excl = w_prev if lane > cutlass.Int32(0) else cutlass.Int32(0)
            if lane == cutlass.Int32(31):
                s_warp_i[wid] = w_incl
            cute.arch.sync_threads()

            if wid == cutlass.Int32(0):
                wc = s_warp_i[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(0)
                ws = _warp_inclusive_scan_i32(wc, lane)
                ws_prev = cute.arch.shuffle_sync_up(ws, offset=1, mask_and_clamp=0)
                ws_excl = ws_prev if lane > cutlass.Int32(0) else cutlass.Int32(0)
                if lane < cutlass.Int32(self.num_warps):
                    s_warp_i[lane] = ws_excl
                if lane == cutlass.Int32(self.num_warps - 1):
                    s_warp_i[self.num_warps] = ws
            cute.arch.sync_threads()

            tile_tot = s_warp_i[self.num_warps]
            if (running + tile_tot) >= target:
                thr_excl = running + s_warp_i[wid] + w_excl
                thr_incl = running + s_warp_i[wid] + w_incl
                if (thr_excl < target) and (thr_incl >= target) and (vt < cw_e):
                    acc = thr_excl
                    base = vt * cutlass.Int32(self.vec_size)
                    for kk in cutlass.range_constexpr(self.vec_size):
                        if cutlass.Float32(rVec[kk]) == tau_k:
                            acc = acc + cutlass.Int32(1)
                            if acc == target:
                                s_out_i[0] = base + cutlass.Int32(kk) + cutlass.Int32(1)
                cute.arch.sync_threads()
                found = cutlass.Int32(1)
            else:
                running = running + tile_tot
            tile = tile + cutlass.Int32(self.threads)

        cute.arch.sync_threads()
        return s_out_i[0]

    @cute.jit
    def _finish_topk_from_piv0(
        self,
        logits: cute.Tensor,
        row_id: cutlass.Int32,
        gRow: cute.Tensor,
        n_vecs: cutlass.Int32,
        M_raw: cutlass.Float32,
        Z_full: cutlass.Float32,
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
        s_piv_c: cute.Tensor,
        s_piv_m: cute.Tensor,
        s_out_i: cute.Tensor,
        s_out_f: cute.Tensor,
        tidx: cutlass.Int32,
    ) -> cutlass.Int32:
        """Resolve exact top-k + top-p using Round-0 counts (if valid) + ordered-uint32 octary search."""
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)
        u0_bits = _f32_to_u32(u)
        V_total = n_vecs * cutlass.Int32(self.vec_size)

        res_tok = argmax_idx
        done = cutlass.Int32(0)

        if (k_val <= cutlass.Int32(0)) or (k_val >= V_total):
            if p_val >= cutlass.Float32(1.0):
                self._sample_active_full_row_fast(
                    gRow, n_vecs, M_raw, scale,
                    cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), u,
                    s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx,
                )
                res_tok = s_out_i[0] if s_out_i[0] >= cutlass.Int32(0) else argmax_idx
            else:
                res_tok = self._rejection_loop_from_bracket(
                    logits, row_id, gRow, n_vecs, M_raw, scale, p_val * Z_full, argmax_idx, u0_bits,
                    cutlass.Float32(-float("inf")), cutlass.Int32(_MAX_I32), M_raw, cutlass.Int32(0),
                    s_warp_f, s_warp_f2, s_warp_i, s_out_i, s_out_f, tidx,
                )
            done = cutlass.Int32(1)

        if done == cutlass.Int32(0):
            # Ordered-uint32 exact octary search:
            # 0x00800000 = -FLT_MAX (smallest finite FP32), hi_u = ordered(M_raw).
            lo_u = cutlass.Uint32(0x00800000)
            hi_u = _f32_to_ordered_u32(M_raw)
            found_fast = cutlass.Int32(0)
            fast_thresh = M_raw

            # Consume Round-0 heuristic 8-pivot counts if caller ran them.
            if round0_valid != cutlass.Int32(0):
                if tidx == cutlass.Int32(0):
                    sel_j = cutlass.Int32(-1)
                    for j in cutlass.range_constexpr(8):
                        if (sel_j < cutlass.Int32(0)) and (s_piv_c[j] >= k_val):
                            sel_j = cutlass.Int32(j)
                    if (sel_j >= cutlass.Int32(0)) and (s_piv_c[sel_j] <= cutlass.Int32(TOPP_MAX_TOPK_SMEM)):
                        s_out_i[0] = cutlass.Int32(1)
                        s_out_f[0] = s_piv_m[sel_j]
                    else:
                        s_out_i[0] = cutlass.Int32(0)
                        if sel_j == cutlass.Int32(0):
                            pm = s_piv_m[0]
                            s_out_i[1] = cutlass.Int32(_f32_to_ordered_u32(pm)) if pm > cutlass.Float32(-float("inf")) else cutlass.Int32(0x00800000)
                            s_out_i[2] = cutlass.Int32(hi_u)
                        elif sel_j > cutlass.Int32(0):
                            pm_lo = s_piv_m[sel_j]
                            pm_hi = s_piv_m[sel_j - cutlass.Int32(1)]
                            s_out_i[1] = cutlass.Int32(_f32_to_ordered_u32(pm_lo)) if pm_lo > cutlass.Float32(-float("inf")) else cutlass.Int32(0x00800000)
                            s_out_i[2] = cutlass.Int32(_f32_to_ordered_u32(pm_hi)) if pm_hi > cutlass.Float32(-float("inf")) else cutlass.Int32(hi_u)
                        else:
                            pm7 = s_piv_m[7]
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

            # Exact ordered-uint32 octary refinement (9^10 > 2^32, guaranteed hi_u - lo_u <= 1).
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

                p0 = _ordered_u32_to_f32(u0)
                p1 = _ordered_u32_to_f32(u1)
                p2 = _ordered_u32_to_f32(u2)
                p3 = _ordered_u32_to_f32(u3)
                p4 = _ordered_u32_to_f32(u4)
                p5 = _ordered_u32_to_f32(u5)
                p6 = _ordered_u32_to_f32(u6)
                p7 = _ordered_u32_to_f32(u7)
                if tidx == cutlass.Int32(0):
                    s_piv_m[0] = p0
                    s_piv_m[1] = p1
                    s_piv_m[2] = p2
                    s_piv_m[3] = p3
                    s_piv_m[4] = p4
                    s_piv_m[5] = p5
                    s_piv_m[6] = p6
                    s_piv_m[7] = p7
                self._count_8_pivots_slice(
                    gRow, cutlass.Int32(0), n_vecs, p0, p1, p2, p3, p4, p5, p6, p7, s_piv_c, tidx
                )

                if tidx == cutlass.Int32(0):
                    sel_j = cutlass.Int32(-1)
                    for j in cutlass.range_constexpr(8):
                        if (sel_j < cutlass.Int32(0)) and (s_piv_c[j] >= k_val):
                            sel_j = cutlass.Int32(j)
                    if (sel_j >= cutlass.Int32(0)) and (s_piv_c[sel_j] <= cutlass.Int32(TOPP_MAX_TOPK_SMEM)):
                        s_out_i[0] = cutlass.Int32(1)
                        s_out_f[0] = s_piv_m[sel_j]
                    else:
                        s_out_i[0] = cutlass.Int32(0)
                        if sel_j == cutlass.Int32(0):
                            s_out_i[1] = cutlass.Int32(u0)
                            s_out_i[2] = cutlass.Int32(hi_u)
                        elif sel_j > cutlass.Int32(0):
                            # Pick u[sel_j]..u[sel_j - 1]
                            new_lo = u7
                            new_hi = u6
                            if sel_j == cutlass.Int32(1):
                                new_lo = u1
                                new_hi = u0
                            elif sel_j == cutlass.Int32(2):
                                new_lo = u2
                                new_hi = u1
                            elif sel_j == cutlass.Int32(3):
                                new_lo = u3
                                new_hi = u2
                            elif sel_j == cutlass.Int32(4):
                                new_lo = u4
                                new_hi = u3
                            elif sel_j == cutlass.Int32(5):
                                new_lo = u5
                                new_hi = u4
                            elif sel_j == cutlass.Int32(6):
                                new_lo = u6
                                new_hi = u5
                            s_out_i[1] = cutlass.Int32(new_lo)
                            s_out_i[2] = cutlass.Int32(new_hi)
                        else:
                            s_out_i[1] = cutlass.Int32(lo_u)
                            s_out_i[2] = cutlass.Int32(u7)
                cute.arch.sync_threads()

                if s_out_i[0] == cutlass.Int32(1):
                    found_fast = cutlass.Int32(1)
                    fast_thresh = s_out_f[0]
                else:
                    lo_u = cutlass.Uint32(s_out_i[1])
                    hi_u = cutlass.Uint32(s_out_i[2])
                oct_it = oct_it + cutlass.Int32(1)

            rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
            if found_fast == cutlass.Int32(1):
                # Direct SMEM collect & bitonic sort of <= 512 top candidates!
                if tidx == cutlass.Int32(0):
                    s_out_i[2] = cutlass.Int32(0)
                cute.arch.sync_threads()

                v = tidx
                while v < n_vecs:
                    cute.autovec_copy(gRow[None, v], rVec)
                    vm = cutlass.Float32(rVec[0])
                    for kk in cutlass.range_constexpr(1, self.vec_size):
                        vm = _fmax_nan_safe(vm, cutlass.Float32(rVec[kk]))
                    if (vm >= fast_thresh) and (vm > cutlass.Float32(-float("inf"))):
                        base = v * cutlass.Int32(self.vec_size)
                        for kk in cutlass.range_constexpr(self.vec_size):
                            raw = cutlass.Float32(rVec[kk])
                            if (raw >= fast_thresh) and (raw > cutlass.Float32(-float("inf"))):
                                pos = cute.arch.atomic_add(s_out_i.iterator + cutlass.Int32(2), cutlass.Int32(1))
                                if pos < cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                                    s_cand_val[pos] = raw
                                    s_cand_idx[pos] = base + cutlass.Int32(kk)
                    v = v + cutlass.Int32(self.threads)
                cute.arch.sync_threads()

                nc = s_out_i[2]
                if nc > cutlass.Int32(TOPP_MAX_TOPK_SMEM):
                    nc = cutlass.Int32(TOPP_MAX_TOPK_SMEM)
                if nc > cutlass.Int32(1):
                    _bitonic_sort_desc(s_cand_val, s_cand_idx, nc, tidx, self.threads)

                eff_k = k_val if k_val < nc else nc
                if tidx == cutlass.Int32(0):
                    z_tk = cutlass.Float32(0.0)
                    jj = cutlass.Int32(0)
                    while jj < eff_k:
                        e_j = cute.arch.exp2((s_cand_val[jj] - M_raw) * scale)
                        s_cand_val[jj] = e_j
                        z_tk = z_tk + e_j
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
                # Exact bracket hi_u - lo_u <= 1: determine exact tau_k in {hi_r, lo_r} + exact tie bound.
                lo_r = _ordered_u32_to_f32(lo_u)
                hi_r = _ordered_u32_to_f32(hi_u)
                z_gt_hi = cutlass.Float32(0.0)
                c_gt_hi = cutlass.Int32(0)
                c_eq_hi = cutlass.Int32(0)
                c_eq_lo = cutlass.Int32(0)
                v = tidx
                while v < n_vecs:
                    cute.autovec_copy(gRow[None, v], rVec)
                    vm = cutlass.Float32(rVec[0])
                    for kk in cutlass.range_constexpr(1, self.vec_size):
                        vm = _fmax_nan_safe(vm, cutlass.Float32(rVec[kk]))
                    if (vm >= lo_r) and (vm > cutlass.Float32(-float("inf"))):
                        for kk in cutlass.range_constexpr(self.vec_size):
                            raw = cutlass.Float32(rVec[kk])
                            if raw > hi_r:
                                z_gt_hi = z_gt_hi + cute.arch.exp2((raw - M_raw) * scale)
                                c_gt_hi = c_gt_hi + cutlass.Int32(1)
                            elif raw == hi_r:
                                c_eq_hi = c_eq_hi + cutlass.Int32(1)
                            elif (raw == lo_r) and (raw > cutlass.Float32(-float("inf"))):
                                c_eq_lo = c_eq_lo + cutlass.Int32(1)
                    v = v + cutlass.Int32(self.threads)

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
                    wf = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
                    w_gt = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(0)] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(0)
                    w_eh = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(1)] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(0)
                    w_el = s_piv_c[lane * cutlass.Int32(4) + cutlass.Int32(2)] if lane < cutlass.Int32(self.num_warps) else cutlass.Int32(0)
                    tf = _warp_sum_f32(wf)
                    t_gt = _warp_sum_i32(w_gt)
                    t_eh = _warp_sum_i32(w_eh)
                    t_el = _warp_sum_i32(w_el)
                    if lane == cutlass.Int32(0):
                        s_out_f[2] = tf
                        s_out_i[0] = t_gt
                        s_out_i[1] = t_eh
                        s_out_i[2] = t_el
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
                    low_idx = self._find_kth_tie_idx_bound(
                        gRow, n_vecs, tau_k, rem_k, s_warp_i, s_out_i, tidx
                    )
                    take_eq = rem_k
                elif rem_k <= cutlass.Int32(0):
                    low_idx = cutlass.Int32(-1)
                    take_eq = cutlass.Int32(0)

                z_eff = z_gt + cutlass.Float32(take_eq) * cute.arch.exp2((tau_k - M_raw) * scale)
                if p_val >= cutlass.Float32(1.0):
                    self._sample_active_full_row_fast(
                        gRow, n_vecs, M_raw, scale, tau_k, low_idx, u,
                        s_warp_f, s_warp_i, s_warp_f2, s_out_i, s_out_f, tidx,
                    )
                    res_tok = s_out_i[0] if s_out_i[0] >= cutlass.Int32(0) else argmax_idx
                else:
                    P_target = p_val * z_eff
                    res_tok = self._rejection_loop_from_bracket(
                        logits, row_id, gRow, n_vecs, M_raw, scale, P_target, argmax_idx, u0_bits,
                        tau_k, low_idx, M_raw, cutlass.Int32(0),
                        s_warp_f, s_warp_f2, s_warp_i, s_out_i, s_out_f, tidx,
                    )

        return res_tok

    @cute.kernel
    def kernel_single_cta_topk_topp(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        uniform_rand: cute.Tensor,
        out_tokens: cute.Tensor,
    ):
        """1 CTA/row octary top-k + top-p sampler (B >= 64)."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
        s_piv_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps * 8,)), byte_alignment=16)
        s_piv_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
        s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        tidx, _, _ = cute.arch.thread_idx()
        row_id, _, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        k_val = top_k[row_id]
        u_raw = uniform_rand[row_id]
        u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
        u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
        if u > u_max:
            u = u_max

        is_greedy = (
            (not (temp > cutlass.Float32(0.0)))
            or (not (p_val > cutlass.Float32(0.0)))
            or (k_val == cutlass.Int32(1))
        )
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
        n_vecs = cute.size(gRow, mode=[1])
        V_total = n_vecs * cutlass.Int32(self.vec_size)
        has_topk = (k_val > cutlass.Int32(1)) and (k_val < V_total)
        skip_z = is_greedy or has_topk

        m_loc = cutlass.Float32(-float("inf"))
        z_loc = cutlass.Float32(0.0)
        idx_loc = tidx * cutlass.Int32(self.vec_size) if tidx < n_vecs else cutlass.Int32(_MAX_I32)
        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        yVec = cute.make_rmem_tensor((self.vec_size,), cutlass.Float32)

        v = tidx
        while v < n_vecs:
            cute.autovec_copy(gRow[None, v], rVec)
            base = v * cutlass.Int32(self.vec_size)
            if skip_z:
                vm = cutlass.Float32(rVec[0])
                for kk in cutlass.range_constexpr(1, self.vec_size):
                    vm = _fmax_nan_safe(vm, cutlass.Float32(rVec[kk]))
                if (vm > cutlass.Float32(-float("inf"))) and (vm > m_loc):
                    for kk in cutlass.range_constexpr(self.vec_size):
                        raw = cutlass.Float32(rVec[kk])
                        if (raw > cutlass.Float32(-float("inf"))) and (raw > m_loc):
                            m_loc = raw
                            idx_loc = base + cutlass.Int32(kk)
            else:
                v_max = cutlass.Float32(-float("inf"))
                v_idx = cutlass.Int32(_MAX_I32)
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec[kk])
                    if raw > cutlass.Float32(-float("inf")):
                        yVec[kk] = raw
                        if raw > v_max:
                            v_max = raw
                            v_idx = base + cutlass.Int32(kk)
                    else:
                        yVec[kk] = cutlass.Float32(-float("inf"))
                if v_max > cutlass.Float32(-float("inf")):
                    if v_max > m_loc:
                        if m_loc > cutlass.Float32(-float("inf")):
                            z_loc = z_loc * cute.arch.exp2((m_loc - v_max) * scale)
                        m_loc = v_max
                        idx_loc = v_idx
                    if m_loc < cutlass.Float32(float("inf")):
                        for kk in cutlass.range_constexpr(self.vec_size):
                            rv = yVec[kk]
                            if rv > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((rv - m_loc) * scale)
            v = v + cutlass.Int32(self.threads)

        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
        cute.arch.sync_threads()
        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Uint64(0)
            gp = _warp_max_u64(wp)
            if lane == cutlass.Int32(0):
                s_warp_u64[0] = gp
        cute.arch.sync_threads()
        gp = s_warp_u64[0]
        M_raw = _unpack_val(gp)
        argmax_idx = _unpack_idx(gp)

        early = is_greedy or (M_raw == cutlass.Float32(-float("inf"))) or (M_raw == cutlass.Float32(float("inf")))
        Z = cutlass.Float32(0.0)
        if (not early) and (not skip_z):
            zs = z_loc * cute.arch.exp2((m_loc - M_raw) * scale) if m_loc > cutlass.Float32(-float("inf")) else cutlass.Float32(0.0)
            zw = _warp_sum_f32(zs)
            if lane == cutlass.Int32(0):
                s_warp_f[wid] = zw
            cute.arch.sync_threads()
            if wid == cutlass.Int32(0):
                wf = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
                zt = _warp_sum_f32(wf)
                if lane == cutlass.Int32(0):
                    s_out_f[0] = zt
            cute.arch.sync_threads()
            Z = s_out_f[0]
            if (cutlass.Float32(1.0) >= (p_val * Z)) and (p_val < cutlass.Float32(1.0)):
                early = True

        if early:
            if tidx == cutlass.Int32(0):
                out_tokens[row_id] = argmax_idx if M_raw > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
        else:
            round0_valid = cutlass.Int32(0)
            if has_topk and (scale > cutlass.Float32(0.0)):
                inv_s = cutlass.Float32(1.0) / scale
                if inv_s < cutlass.Float32(1e35):
                    p0 = M_raw - cutlass.Float32(1.0) * inv_s
                    p1 = M_raw - cutlass.Float32(2.2) * inv_s
                    p2 = M_raw - cutlass.Float32(3.8) * inv_s
                    p3 = M_raw - cutlass.Float32(5.8) * inv_s
                    p4 = M_raw - cutlass.Float32(8.2) * inv_s
                    p5 = M_raw - cutlass.Float32(11.0) * inv_s
                    p6 = M_raw - cutlass.Float32(15.0) * inv_s
                    p7 = M_raw - cutlass.Float32(22.0) * inv_s
                    if tidx == cutlass.Int32(0):
                        s_piv_m[0] = p0
                        s_piv_m[1] = p1
                        s_piv_m[2] = p2
                        s_piv_m[3] = p3
                        s_piv_m[4] = p4
                        s_piv_m[5] = p5
                        s_piv_m[6] = p6
                        s_piv_m[7] = p7
                    self._count_8_pivots_slice(gRow, cutlass.Int32(0), n_vecs, p0, p1, p2, p3, p4, p5, p6, p7, s_piv_c, tidx)
                    round0_valid = cutlass.Int32(1)

            res_tok = self._finish_topk_from_piv0(
                logits, row_id, gRow, n_vecs, M_raw, Z, scale, p_val, k_val, u, argmax_idx, round0_valid,
                s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_piv_c, s_piv_m,
                s_out_i, s_out_f, tidx,
            )
            if tidx == cutlass.Int32(0):
                out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_split_pass1_topk(
        self,
        logits: cute.Tensor,
        temperatures: cute.Tensor,
        top_p: cute.Tensor,
        top_k: cute.Tensor,
        out_tokens: cute.Tensor,
        ws_f32: cute.Tensor,
        ws_i32: cute.Tensor,
        ws_counters: cute.Tensor,
        splits: cutlass.Int32,
    ):
        """Split-V Pass 1 for top-k + top-p: S CTAs/row compute online (M, Z, argmax)."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = SmemAllocator()
        s_warp_u64 = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps,)), byte_alignment=16)
        s_flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=4)

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)

        temp = temperatures[row_id]
        p_val = top_p[row_id]
        k_val = top_k[row_id]
        is_greedy = (
            (not (temp > cutlass.Float32(0.0)))
            or (not (p_val > cutlass.Float32(0.0)))
            or (k_val == cutlass.Int32(1))
        )
        scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

        gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
        n_vecs = cute.size(gRow, mode=[1])
        V_total = n_vecs * cutlass.Int32(self.vec_size)
        skip_z = is_greedy or ((k_val > cutlass.Int32(1)) and (k_val < V_total))
        vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
        v_start = split_id * vecs_per_split
        v_end = v_start + vecs_per_split
        if v_end > n_vecs:
            v_end = n_vecs

        v0 = v_start + tidx
        m_loc = cutlass.Float32(-float("inf"))
        z_loc = cutlass.Float32(0.0)
        idx_loc = v0 * cutlass.Int32(self.vec_size) if v0 < v_end else cutlass.Int32(_MAX_I32)
        rVec = cute.make_rmem_tensor((self.vec_size,), self.elem_dtype)
        yVec = cute.make_rmem_tensor((self.vec_size,), cutlass.Float32)

        v = v0
        while v < v_end:
            cute.autovec_copy(gRow[None, v], rVec)
            base = v * cutlass.Int32(self.vec_size)
            if skip_z:
                vm = cutlass.Float32(rVec[0])
                for kk in cutlass.range_constexpr(1, self.vec_size):
                    vm = _fmax_nan_safe(vm, cutlass.Float32(rVec[kk]))
                if (vm > cutlass.Float32(-float("inf"))) and (vm > m_loc):
                    for kk in cutlass.range_constexpr(self.vec_size):
                        raw = cutlass.Float32(rVec[kk])
                        if (raw > cutlass.Float32(-float("inf"))) and (raw > m_loc):
                            m_loc = raw
                            idx_loc = base + cutlass.Int32(kk)
            else:
                v_max = cutlass.Float32(-float("inf"))
                v_idx = cutlass.Int32(_MAX_I32)
                for kk in cutlass.range_constexpr(self.vec_size):
                    raw = cutlass.Float32(rVec[kk])
                    if raw > cutlass.Float32(-float("inf")):
                        yVec[kk] = raw
                        if raw > v_max:
                            v_max = raw
                            v_idx = base + cutlass.Int32(kk)
                    else:
                        yVec[kk] = cutlass.Float32(-float("inf"))
                if v_max > cutlass.Float32(-float("inf")):
                    if v_max > m_loc:
                        if m_loc > cutlass.Float32(-float("inf")):
                            z_loc = z_loc * cute.arch.exp2((m_loc - v_max) * scale)
                        m_loc = v_max
                        idx_loc = v_idx
                    if m_loc < cutlass.Float32(float("inf")):
                        for kk in cutlass.range_constexpr(self.vec_size):
                            rv = yVec[kk]
                            if rv > cutlass.Float32(-float("inf")):
                                z_loc = z_loc + cute.arch.exp2((rv - m_loc) * scale)
            v = v + cutlass.Int32(self.threads)

        p64 = _warp_max_u64(_pack_val_idx(m_loc, idx_loc))
        if lane == cutlass.Int32(0):
            s_warp_u64[wid] = p64
        cute.arch.sync_threads()
        if wid == cutlass.Int32(0):
            wp = s_warp_u64[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Uint64(0)
            bp = _warp_max_u64(wp)
            if lane == cutlass.Int32(0):
                s_warp_u64[0] = bp
        cute.arch.sync_threads()
        sp64 = s_warp_u64[0]
        m_s = _unpack_val(sp64)
        idx_s = _unpack_idx(sp64)

        zs = z_loc * cute.arch.exp2((m_loc - m_s) * scale) if (m_loc > cutlass.Float32(-float("inf"))) and (m_s < cutlass.Float32(float("inf"))) else cutlass.Float32(0.0)
        zw = _warp_sum_f32(zs)
        if lane == cutlass.Int32(0):
            s_warp_f[wid] = zw
        cute.arch.sync_threads()

        if wid == cutlass.Int32(0):
            wf = s_warp_f[lane] if lane < cutlass.Int32(self.num_warps) else cutlass.Float32(0.0)
            z_s = _warp_sum_f32(wf)
            if lane == cutlass.Int32(0):
                slot = row_id * splits + split_id
                ws_f32[cutlass.Int32(_WS_F32_SLICE_M) + slot] = m_s
                ws_f32[cutlass.Int32(_WS_F32_SLICE_Z) + slot] = z_s
                ws_i32[cutlass.Int32(_WS_I32_SLICE_IDX) + slot] = idx_s
                cute.arch.fence_acq_rel_gpu()
                old = cute.arch.atomic_add(ws_counters.iterator + row_id, cutlass.Int32(1), sem="acq_rel", scope="gpu")
                s_flag[0] = cutlass.Int32(1) if old == (splits - cutlass.Int32(1)) else cutlass.Int32(0)
        cute.arch.sync_threads()

        if (s_flag[0] == cutlass.Int32(1)) and (wid == cutlass.Int32(0)):
            cute.arch.fence_acq_rel_gpu()
            best_p = cutlass.Uint64(0)
            si = lane
            while si < splits:
                slot = row_id * splits + si
                ms = cute.arch.load(ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M) + slot), cutlass.Float32, sem="acquire", scope="gpu")
                ixs = cute.arch.load(ws_i32.iterator + (cutlass.Int32(_WS_I32_SLICE_IDX) + slot), cutlass.Int32, sem="acquire", scope="gpu")
                cp = _pack_val_idx(ms, ixs)
                if cp > best_p:
                    best_p = cp
                si = si + cutlass.Int32(32)
            best_p = _warp_max_u64(best_p)
            M_g = _unpack_val(best_p)
            am_g = _unpack_idx(best_p)

            z_acc = cutlass.Float32(0.0)
            if (M_g > cutlass.Float32(-float("inf"))) and (M_g < cutlass.Float32(float("inf"))):
                si = lane
                while si < splits:
                    slot = row_id * splits + si
                    ms = cute.arch.load(ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_M) + slot), cutlass.Float32, sem="acquire", scope="gpu")
                    zs2 = cute.arch.load(ws_f32.iterator + (cutlass.Int32(_WS_F32_SLICE_Z) + slot), cutlass.Float32, sem="acquire", scope="gpu")
                    if ms > cutlass.Float32(-float("inf")):
                        z_acc = z_acc + zs2 * cute.arch.exp2((ms - M_g) * scale)
                    si = si + cutlass.Int32(32)
            Z_g = _warp_sum_f32(z_acc)
            if lane == cutlass.Int32(0):
                early = (
                    is_greedy
                    or (M_g == cutlass.Float32(-float("inf")))
                    or (M_g == cutlass.Float32(float("inf")))
                    or ((not skip_z) and (cutlass.Float32(1.0) >= (p_val * Z_g)) and (p_val < cutlass.Float32(1.0)))
                )
                ws_f32[cutlass.Int32(_WS_F32_META_M) + row_id] = M_g
                ws_f32[cutlass.Int32(_WS_F32_META_MRAW) + row_id] = M_g
                ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id] = Z_g
                ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id] = am_g
                ws_counters[row_id] = cutlass.Int32(0)
                if early:
                    out_tokens[row_id] = am_g if M_g > cutlass.Float32(-float("inf")) else cutlass.Int32(0)
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(1)
                else:
                    ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] = cutlass.Int32(0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_split_pass2_topk(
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
        splits: cutlass.Int32,
    ):
        """Split-V Pass 2 for top-k + top-p: ALL S CTAs count Round-0 8 pivots in parallel!"""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        split_id, row_id, _ = cute.arch.block_idx()

        if ws_i32[cutlass.Int32(_WS_I32_META_DONE) + row_id] == cutlass.Int32(0):
            smem = SmemAllocator()
            s_cand_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
            s_cand_idx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TOPP_MAX_TOPK_SMEM,)), byte_alignment=16)
            s_warp_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_warp_f2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_warp_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps + 2,)), byte_alignment=16)
            s_piv_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_warps * 8,)), byte_alignment=16)
            s_piv_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)
            s_out_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
            s_out_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)
            s_flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=4)

            M_raw = ws_f32[cutlass.Int32(_WS_F32_META_MRAW) + row_id]
            Z = ws_f32[cutlass.Int32(_WS_F32_META_Z) + row_id]
            argmax_idx = ws_i32[cutlass.Int32(_WS_I32_META_ARGMAX) + row_id]

            temp = temperatures[row_id]
            p_val = top_p[row_id]
            k_val = top_k[row_id]
            u_raw = uniform_rand[row_id]
            u = u_raw if u_raw >= cutlass.Float32(0.0) else cutlass.Float32(0.0)
            u_max = _u32_to_f32(cutlass.Uint32(_F32_MAX_U))
            if u > u_max:
                u = u_max
            scale = cutlass.Float32(_LOG2E) / temp if temp > cutlass.Float32(0.0) else cutlass.Float32(0.0)

            gRow = cute.zipped_divide(_row_tensor_64(logits, row_id, self.vec_size), (self.vec_size,))
            n_vecs = cute.size(gRow, mode=[1])
            V_total = n_vecs * cutlass.Int32(self.vec_size)
            vecs_per_split = (n_vecs + splits - cutlass.Int32(1)) // splits
            v_start = split_id * vecs_per_split
            v_end = v_start + vecs_per_split
            if v_end > n_vecs:
                v_end = n_vecs

            has_topk = (k_val > cutlass.Int32(1)) and (k_val < V_total)
            run_piv0 = cutlass.Int32(0)
            p0 = M_raw
            p1 = M_raw
            p2 = M_raw
            p3 = M_raw
            p4 = M_raw
            p5 = M_raw
            p6 = M_raw
            p7 = M_raw
            if has_topk and (scale > cutlass.Float32(0.0)):
                inv_s = cutlass.Float32(1.0) / scale
                if inv_s < cutlass.Float32(1e35):
                    run_piv0 = cutlass.Int32(1)
                    p0 = M_raw - cutlass.Float32(1.0) * inv_s
                    p1 = M_raw - cutlass.Float32(2.2) * inv_s
                    p2 = M_raw - cutlass.Float32(3.8) * inv_s
                    p3 = M_raw - cutlass.Float32(5.8) * inv_s
                    p4 = M_raw - cutlass.Float32(8.2) * inv_s
                    p5 = M_raw - cutlass.Float32(11.0) * inv_s
                    p6 = M_raw - cutlass.Float32(15.0) * inv_s
                    p7 = M_raw - cutlass.Float32(22.0) * inv_s

                    # All S CTAs count Round-0 8 pivots on their L2 slice in parallel!
                    self._count_8_pivots_slice(gRow, v_start, v_end, p0, p1, p2, p3, p4, p5, p6, p7, s_piv_c, tidx)

                    slot8 = (row_id * splits + split_id) * cutlass.Int32(8)
                    if tidx < cutlass.Int32(8):
                        ws_i32[cutlass.Int32(_WS_I32_SLICE_PIV8) + slot8 + tidx] = s_piv_c[tidx]
                    cute.arch.sync_threads()

            if tidx == cutlass.Int32(0):
                cute.arch.fence_acq_rel_gpu()
                old = cute.arch.atomic_add(ws_counters.iterator + row_id, cutlass.Int32(1), sem="acq_rel", scope="gpu")
                s_flag[0] = cutlass.Int32(1) if old == (splits - cutlass.Int32(1)) else cutlass.Int32(0)
            cute.arch.sync_threads()

            if s_flag[0] == cutlass.Int32(1):
                cute.arch.fence_acq_rel_gpu()
                if tidx == cutlass.Int32(0):
                    ws_counters[row_id] = cutlass.Int32(0)
                    s_piv_m[0] = p0
                    s_piv_m[1] = p1
                    s_piv_m[2] = p2
                    s_piv_m[3] = p3
                    s_piv_m[4] = p4
                    s_piv_m[5] = p5
                    s_piv_m[6] = p6
                    s_piv_m[7] = p7
                if (run_piv0 != cutlass.Int32(0)) and (tidx < cutlass.Int32(8)):
                    tot = cutlass.Int32(0)
                    si = cutlass.Int32(0)
                    while si < splits:
                        s_off = (row_id * splits + si) * cutlass.Int32(8) + tidx
                        tot = tot + cute.arch.load(
                            ws_i32.iterator + (cutlass.Int32(_WS_I32_SLICE_PIV8) + s_off),
                            cutlass.Int32,
                            sem="acquire",
                            scope="gpu",
                        )
                        si = si + cutlass.Int32(1)
                    s_piv_c[tidx] = tot
                cute.arch.sync_threads()

                res_tok = self._finish_topk_from_piv0(
                    logits, row_id, gRow, n_vecs, M_raw, Z, scale, p_val, k_val, u, argmax_idx, run_piv0,
                    s_cand_val, s_cand_idx, s_warp_f, s_warp_f2, s_warp_i, s_piv_c, s_piv_m,
                    s_out_i, s_out_f, tidx,
                )
                if tidx == cutlass.Int32(0):
                    out_tokens[row_id] = res_tok

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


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
