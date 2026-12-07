"""Blackwell SM100/SM103 CuTe DSL kernel for MoE unpermute-combine (`moe_unpermute_combine`).

Computes exact FP32 weighted reduction of per-slot BF16 expert outputs back to `[T, H]` BF16,
with optional `routed_scaling_factor` and optional `residual` fusion (safe in-place when
`out is residual`):

  acc[t, h] = sum_{k=0..K-1, row(t, k) >= 0} float(topk_weights[t, k]) * float(expert_out[row(t, k), h])
  out[t, h] = bf16(acc[t, h] * routed_scaling_factor + (float(residual[t, h]) if has_residual else 0))

Supports both:
- Mapped / Prefill mode (`has_token_map=True`): `row(t, k) = token_map[t, k]` (skipping `< 0`
  non-local EP slots; handles all-`-1` tokens and `M_slots == 0` cleanly).
- Direct / Decode deferred-finalize mode (`has_token_map=False`): `row(t, k) = t * K + k`
  over `[T * K, H]` (viewed from `[T, K, H]`).

Dual-regime Blackwell SM100/SM103 architecture (selected at runtime inside `@cute.jit`,
100% CUDA Graph compatible):
1. Decode (`T <= 128`): 1-warp (32-thread) CTAs covering 256 BF16 elements via 128-bit `v4.b32`
   loads/stores (`grid = (T, ceil(H / 256), 1)`), zero SMEM, zero CTA barriers, warp-ballot
   active compaction with 8x/4x/2x/1x unrolled load pipelining (`L2::256B`) for sub-2.4 us latency.
2. Prefill (`T > 128`): 4-warp (128-thread) CTAs with single-warp SMEM active compaction
   (`vote.sync.ballot` + `%lanemask_lt` + `popc`, unbounded chunked `K` in tiles of 32),
   256-bit `v8.u32`/`v8.b32` (2048 elems/CTA, 32B-aligned fast path) or 128-bit `v4.b32`
   (1024 elems/CTA, 16B-aligned path), 2x dual-load pipelining with `L2::evict_first` + `L2::256B`
   to avoid L2 write/output thrashing (>7.0 TB/s on SM103).

All residual loads are coherent (never `.nc`), arithmetic uses packed SM103 FP32x2
(`fma.rn.f32x2`, `mul.rn.f32x2`, `add.rn.f32x2`) + `cvt.rn.bf16x2.f32`, 64-bit byte addressing,
and Programmatic Dependent Launch (`use_pdl=True`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    load_u32x4_addr,
    load_u32x8_addr,
    ptr_to_i64,
    store_u32x4_addr,
    store_u32x8_addr,
)

_SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator

WEIGHT_DTYPES: tuple[str, ...] = ("fp32", "bf16")
DEFAULT_DECODE_MAX_TOKENS: int = 128
DIRECT_DECODE_MAX_TOKENS: int = 64
DIRECT_L2_MAX_ELEMS: int = 48 * 1024 * 1024  # 96 MB BF16 (< 126.5 MB L2)
PREFILL_THREADS: int = 128


# ---------------------------------------------------------------------------
# Combine-specific SM100/SM103 inline-PTX primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_s32_addr(addr: Int64, *, loc=None, ip=None) -> Int32:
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


@dsl_user_op
def _load_f32_addr(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _load_bf16_as_f32_addr(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 t16; .reg .u32 t32; "
        "ld.global.L2::256B.u16 t16, [$1]; "
        "cvt.u32.u16 t32, t16; shl.b32 t32, t32, 16; mov.b32 $0, t32; }",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _create_evict_first_policy(*, loc=None, ip=None) -> Uint64:
    """Create an L2::evict_first fractional cache policy descriptor (hoisted outside loops)."""
    return Uint64(
        llvm.inline_asm(
            Uint64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _load_u32x8_evict_first(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit coherent global load with L2::evict_first + L2::256B (no .nc)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8], $9;",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _load_u32x4_evict_first(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit coherent global load with L2::evict_first + L2::256B (no .nc)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::cache_hint.L2::256B.v4.b32 "
        "{$0,$1,$2,$3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ballot_ge_zero(val: Int32, *, loc=None, ip=None) -> Uint32:
    out = llvm.inline_asm(
        Uint32.mlir_type,
        [val.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ge.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(out)


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None) -> Uint32:
    out = llvm.inline_asm(
        Uint32.mlir_type,
        [],
        "mov.u32 $0, %lanemask_lt;",
        "=r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(out)


@dsl_user_op
def _popc_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    out = llvm.inline_asm(
        Int32.mlir_type,
        [mask.ir_value(loc=loc, ip=ip)],
        "popc.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    out = llvm.inline_asm(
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
    return Int32(out)


@dsl_user_op
def _shfl_sync_idx_s32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    out = llvm.inline_asm(
        Int32.mlir_type,
        [val.ir_value(loc=loc, ip=ip), src_lane.ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _shfl_sync_idx_f32(val: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    out = llvm.inline_asm(
        Float32.mlir_type,
        [val.ir_value(loc=loc, ip=ip), src_lane.ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _fma_bf16x2_f32x2(
    word: Uint32, wt: Float32, acc0: Float32, acc1: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Unpack bf16x2 word to two FP32 values and compute acc += wt * x via fma.rn.f32x2."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [
            word.ir_value(loc=loc, ip=ip),
            wt.ir_value(loc=loc, ip=ip),
            acc0.ir_value(loc=loc, ip=ip),
            acc1.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 lo, hi; .reg .b64 x2, w2, c2, d2; "
        "shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b64 x2, {lo, hi}; mov.b64 w2, {$3, $3}; mov.b64 c2, {$4, $5}; "
        "fma.rn.f32x2 d2, x2, w2, c2; mov.b64 {$0, $1}, d2; }",
        "=f,=f,r,f,f,f",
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
def _scale_cvt_bf16x2(
    acc0: Float32, acc1: Float32, scale: Float32, *, loc=None, ip=None
) -> Uint32:
    """Compute bf16x2(acc * scale) via mul.rn.f32x2 + cvt.rn.bf16x2.f32."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            acc0.ir_value(loc=loc, ip=ip),
            acc1.ir_value(loc=loc, ip=ip),
            scale.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .f32 o0, o1; .reg .b64 a2, s2, d2; "
        "mov.b64 a2, {$1, $2}; mov.b64 s2, {$3, $3}; "
        "mul.rn.f32x2 d2, a2, s2; mov.b64 {o0, o1}, d2; "
        "cvt.rn.bf16x2.f32 $0, o1, o0; }",
        "=r,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _scale_add_res_cvt_bf16x2(
    acc0: Float32,
    acc1: Float32,
    scale: Float32,
    res_word: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Compute bf16x2(acc * scale + float(res)) via mul.rn.f32x2 + add.rn.f32x2 + cvt.rn.bf16x2.f32."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            acc0.ir_value(loc=loc, ip=ip),
            acc1.ir_value(loc=loc, ip=ip),
            scale.ir_value(loc=loc, ip=ip),
            res_word.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 rlo, rhi; .reg .f32 o0, o1; .reg .b64 a2, s2, r2, m2, d2; "
        "shl.b32 rlo, $4, 16; and.b32 rhi, $4, 0xffff0000; "
        "mov.b64 a2, {$1, $2}; mov.b64 s2, {$3, $3}; mov.b64 r2, {rlo, rhi}; "
        "mul.rn.f32x2 m2, a2, s2; add.rn.f32x2 d2, m2, r2; "
        "mov.b64 {o0, o1}, d2; cvt.rn.bf16x2.f32 $0, o1, o0; }",
        "=r,f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


# ---------------------------------------------------------------------------
# Shared device body helpers
# ---------------------------------------------------------------------------


@cute.jit
def _load_weight_at(
    w_row_ptr: Int64, k_idx: Int32, weights_dtype: cutlass.Constexpr[str]
) -> Float32:
    if cutlass.const_expr(weights_dtype == "fp32"):
        return _load_f32_addr(w_row_ptr + Int64(k_idx) * Int64(4))
    return _load_bf16_as_f32_addr(w_row_ptr + Int64(k_idx) * Int64(2))


@cute.jit
def _load_expert_vec(
    addr: Int64,
    pol: Uint64,
    vec_elems: cutlass.Constexpr[int],
    evict_first: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(vec_elems == 16):
        if cutlass.const_expr(evict_first):
            return _load_u32x8_evict_first(addr, pol)
        return load_u32x8_addr(addr, policy="L2::256B")
    if cutlass.const_expr(evict_first):
        return _load_u32x4_evict_first(addr, pol)
    return load_u32x4_addr(addr, policy="L2::256B")


@cute.jit
def _load_residual_vec(addr: Int64, vec_elems: cutlass.Constexpr[int]):
    # Coherent load (NEVER .nc) so in-place `out is residual` is 100% safe.
    if cutlass.const_expr(vec_elems == 16):
        return load_u32x8_addr(addr, policy="L2::256B")
    return load_u32x4_addr(addr, policy="L2::256B")


@cute.jit
def _store_out_vec(addr: Int64, words, vec_elems: cutlass.Constexpr[int]):
    if cutlass.const_expr(vec_elems == 16):
        store_u32x8_addr(addr, words)
    else:
        store_u32x4_addr(addr, words)


@cute.jit
def _accum_vec(acc, vec_words, wt: Float32, words_per_vec: cutlass.Constexpr[int]):
    for i in cutlass.range_constexpr(words_per_vec):
        a0, a1 = _fma_bf16x2_f32x2(vec_words[i], wt, acc[2 * i], acc[2 * i + 1])
        acc[2 * i] = a0
        acc[2 * i + 1] = a1


@cute.jit
def _epilogue_store(
    acc,
    tok: Int32,
    col_bytes: Int64,
    res_ptr: Int64,
    stride_res_bytes: Int64,
    out_ptr: Int64,
    stride_out_bytes: Int64,
    routed_scaling_factor: Float32,
    has_residual: cutlass.Constexpr[bool],
    vec_elems: cutlass.Constexpr[int],
):
    words_per_vec: cutlass.Constexpr[int] = vec_elems // 2
    out_addr = out_ptr + Int64(tok) * stride_out_bytes + col_bytes
    if cutlass.const_expr(has_residual):
        res_addr = res_ptr + Int64(tok) * stride_res_bytes + col_bytes
        rv = _load_residual_vec(res_addr, vec_elems)
        ov = tuple(
            _scale_add_res_cvt_bf16x2(
                acc[2 * i], acc[2 * i + 1], routed_scaling_factor, rv[i]
            )
            for i in range(words_per_vec)
        )
    else:
        ov = tuple(
            _scale_cvt_bf16x2(acc[2 * i], acc[2 * i + 1], routed_scaling_factor)
            for i in range(words_per_vec)
        )
    _store_out_vec(out_addr, ov, vec_elems)


# ---------------------------------------------------------------------------
# Blackwell SM100/SM103 MoE Unpermute-Combine Kernel
# ---------------------------------------------------------------------------


class MoeUnpermuteCombineSm100:
    """Blackwell SM100/SM103 CuTe DSL weighted MoE unpermute-combine kernel."""

    def __init__(
        self,
        *,
        has_token_map: bool = True,
        has_residual: bool = False,
        weights_dtype: str = "fp32",
        decode_max_tokens: int = DEFAULT_DECODE_MAX_TOKENS,
        use_pdl: bool = True,
    ) -> None:
        if weights_dtype not in WEIGHT_DTYPES:
            raise ValueError(f"Unsupported weights_dtype={weights_dtype!r}; expected {WEIGHT_DTYPES}")
        self.has_token_map = bool(has_token_map)
        self.has_residual = bool(has_residual)
        self.weights_dtype = str(weights_dtype)
        self.decode_max_tokens = int(decode_max_tokens)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _dispatch(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        m_slots: Int32,
        weights_ptr: Int64,
        token_map_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        num_tokens: Int32,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
        stream: cuda.CUstream,
    ):
        if num_tokens > Int32(0) and hidden_size > Int32(0):
            if cutlass.const_expr(not self.has_token_map):
                if num_tokens <= Int32(DIRECT_DECODE_MAX_TOKENS):
                    # Small decode direct: 1 warp/CTA, 256 elems/CTA, 8x unroll -> minimal latency.
                    num_h_tiles = (hidden_size + Int32(255)) // Int32(256)
                    self.decode_v4_kernel(
                        expert_out_ptr,
                        stride_in_bytes,
                        weights_ptr,
                        token_map_ptr,
                        res_ptr,
                        stride_res_bytes,
                        out_ptr,
                        stride_out_bytes,
                        top_k,
                        hidden_size,
                        routed_scaling_factor,
                    ).launch(
                        grid=(num_tokens, num_h_tiles, 1),
                        block=(32, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    total_in_elems = Int64(num_tokens) * Int64(top_k) * Int64(hidden_size)
                    if total_in_elems <= Int64(DIRECT_L2_MAX_ELEMS):
                        # L2-resident mid-batch direct: 4 tokens/CTA (4 warps), v4 8x unroll,
                        # zero SMEM/barriers, L2::256B without evict_first.
                        num_t_blks = (num_tokens + Int32(3)) // Int32(4)
                        num_h_tiles = (hidden_size + Int32(255)) // Int32(256)
                        self.direct_mid_w4_v4_kernel(
                            expert_out_ptr,
                            stride_in_bytes,
                            weights_ptr,
                            res_ptr,
                            stride_res_bytes,
                            out_ptr,
                            stride_out_bytes,
                            num_tokens,
                            top_k,
                            hidden_size,
                            routed_scaling_factor,
                        ).launch(
                            grid=(num_t_blks, num_h_tiles, 1),
                            block=(128, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        align_32b = (
                            ((hidden_size & Int32(15)) == Int32(0))
                            and ((expert_out_ptr & Int64(31)) == Int64(0))
                            and ((out_ptr & Int64(31)) == Int64(0))
                            and ((m_slots <= Int32(1)) or ((stride_in_bytes & Int64(31)) == Int64(0)))
                            and ((stride_out_bytes & Int64(31)) == Int64(0))
                        )
                        if cutlass.const_expr(self.has_residual):
                            align_32b = (
                                align_32b
                                and ((res_ptr & Int64(31)) == Int64(0))
                                and ((stride_res_bytes & Int64(31)) == Int64(0))
                            )
                        if align_32b:
                            # Streaming prefill direct: 4 tokens/CTA, v8 4x unroll, L2::evict_first.
                            num_t_blks = (num_tokens + Int32(3)) // Int32(4)
                            num_h_tiles = (hidden_size + Int32(511)) // Int32(512)
                            self.direct_prefill_w4_v8_kernel(
                                expert_out_ptr,
                                stride_in_bytes,
                                weights_ptr,
                                res_ptr,
                                stride_res_bytes,
                                out_ptr,
                                stride_out_bytes,
                                num_tokens,
                                top_k,
                                hidden_size,
                                routed_scaling_factor,
                            ).launch(
                                grid=(num_t_blks, num_h_tiles, 1),
                                block=(128, 1, 1),
                                stream=stream,
                                use_pdl=self.use_pdl,
                            )
                        else:
                            num_h_tiles = (hidden_size + Int32(1023)) // Int32(1024)
                            self.prefill_v4_kernel(
                                expert_out_ptr,
                                stride_in_bytes,
                                weights_ptr,
                                token_map_ptr,
                                res_ptr,
                                stride_res_bytes,
                                out_ptr,
                                stride_out_bytes,
                                top_k,
                                hidden_size,
                                routed_scaling_factor,
                            ).launch(
                                grid=(num_tokens, num_h_tiles, 1),
                                block=(PREFILL_THREADS, 1, 1),
                                stream=stream,
                                use_pdl=self.use_pdl,
                            )
            else:
                if num_tokens <= Int32(self.decode_max_tokens):
                    # Decode regime: 1 warp/CTA, 256 elems/CTA, 8x unroll -> minimal latency.
                    num_h_tiles = (hidden_size + Int32(255)) // Int32(256)
                    self.decode_v4_kernel(
                        expert_out_ptr,
                        stride_in_bytes,
                        weights_ptr,
                        token_map_ptr,
                        res_ptr,
                        stride_res_bytes,
                        out_ptr,
                        stride_out_bytes,
                        top_k,
                        hidden_size,
                        routed_scaling_factor,
                    ).launch(
                        grid=(num_tokens, num_h_tiles, 1),
                        block=(32, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    align_32b = (
                        ((hidden_size & Int32(15)) == Int32(0))
                        and ((expert_out_ptr & Int64(31)) == Int64(0))
                        and ((out_ptr & Int64(31)) == Int64(0))
                        and ((m_slots <= Int32(1)) or ((stride_in_bytes & Int64(31)) == Int64(0)))
                        and ((stride_out_bytes & Int64(31)) == Int64(0))
                    )
                    if cutlass.const_expr(self.has_residual):
                        align_32b = (
                            align_32b
                            and ((res_ptr & Int64(31)) == Int64(0))
                            and ((stride_res_bytes & Int64(31)) == Int64(0))
                        )

                    if align_32b:
                        # Prefill 256-bit fast path: 4 warps/CTA, 2048 elems/CTA, SMEM active compaction.
                        num_h_tiles = (hidden_size + Int32(2047)) // Int32(2048)
                        self.prefill_v8_kernel(
                            expert_out_ptr,
                            stride_in_bytes,
                            weights_ptr,
                            token_map_ptr,
                            res_ptr,
                            stride_res_bytes,
                            out_ptr,
                            stride_out_bytes,
                            top_k,
                            hidden_size,
                            routed_scaling_factor,
                        ).launch(
                            grid=(num_tokens, num_h_tiles, 1),
                            block=(PREFILL_THREADS, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        # Prefill 128-bit path (for 16B-only aligned tensors, e.g. H % 16 == 8).
                        num_h_tiles = (hidden_size + Int32(1023)) // Int32(1024)
                        self.prefill_v4_kernel(
                            expert_out_ptr,
                            stride_in_bytes,
                            weights_ptr,
                            token_map_ptr,
                            res_ptr,
                            stride_res_bytes,
                            out_ptr,
                            stride_out_bytes,
                            top_k,
                            hidden_size,
                            routed_scaling_factor,
                        ).launch(
                            grid=(num_tokens, num_h_tiles, 1),
                            block=(PREFILL_THREADS, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )

    # ------------------------------------------------------------------
    # Decode Kernel: 1 warp/CTA, v4 (8 BF16/thread), 8x/4x/2x/1x unroll
    # ------------------------------------------------------------------

    @cute.kernel
    def decode_v4_kernel(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        token_map_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        lane_id, _, _ = cute.arch.thread_idx()
        tok, h_tile, _ = cute.arch.block_idx()

        w_elem_bytes: cutlass.Constexpr[int] = 4 if self.weights_dtype == "fp32" else 2
        col = h_tile * Int32(256) + lane_id * Int32(8)
        in_bounds = col < hidden_size
        col_bytes = Int64(col) * Int64(2)

        acc = cute.make_rmem_tensor(8, Float32)
        for i in cutlass.range_constexpr(8):
            acc[i] = Float32(0.0)

        tok_k_base = Int64(tok) * Int64(top_k)
        w_row_ptr = weights_ptr + tok_k_base * Int64(w_elem_bytes)

        if cutlass.const_expr(self.has_token_map):
            map_row_ptr = token_map_ptr + tok_k_base * Int64(4)
            k_base = Int32(0)
            while k_base < top_k:
                k_idx = k_base + lane_id
                r = Int32(-1)
                w = Float32(0.0)
                if k_idx < top_k:
                    r = _load_s32_addr(map_row_ptr + Int64(k_idx) * Int64(4))
                    if r >= Int32(0):
                        w = _load_weight_at(w_row_ptr, k_idx, self.weights_dtype)

                mask = _ballot_ge_zero(r)

                while _popc_u32(mask) >= Int32(8):
                    l0 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l1 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l2 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l3 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l4 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l5 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l6 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l7 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    r0 = _shfl_sync_idx_s32(r, l0); w0 = _shfl_sync_idx_f32(w, l0)
                    r1 = _shfl_sync_idx_s32(r, l1); w1 = _shfl_sync_idx_f32(w, l1)
                    r2 = _shfl_sync_idx_s32(r, l2); w2 = _shfl_sync_idx_f32(w, l2)
                    r3 = _shfl_sync_idx_s32(r, l3); w3 = _shfl_sync_idx_f32(w, l3)
                    r4 = _shfl_sync_idx_s32(r, l4); w4 = _shfl_sync_idx_f32(w, l4)
                    r5 = _shfl_sync_idx_s32(r, l5); w5 = _shfl_sync_idx_f32(w, l5)
                    r6 = _shfl_sync_idx_s32(r, l6); w6 = _shfl_sync_idx_f32(w, l6)
                    r7 = _shfl_sync_idx_s32(r, l7); w7 = _shfl_sync_idx_f32(w, l7)
                    if in_bounds:
                        v0 = load_u32x4_addr(expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v1 = load_u32x4_addr(expert_out_ptr + Int64(r1) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v2 = load_u32x4_addr(expert_out_ptr + Int64(r2) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v3 = load_u32x4_addr(expert_out_ptr + Int64(r3) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v4 = load_u32x4_addr(expert_out_ptr + Int64(r4) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v5 = load_u32x4_addr(expert_out_ptr + Int64(r5) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v6 = load_u32x4_addr(expert_out_ptr + Int64(r6) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v7 = load_u32x4_addr(expert_out_ptr + Int64(r7) * stride_in_bytes + col_bytes, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)
                        _accum_vec(acc, v2, w2, 4)
                        _accum_vec(acc, v3, w3, 4)
                        _accum_vec(acc, v4, w4, 4)
                        _accum_vec(acc, v5, w5, 4)
                        _accum_vec(acc, v6, w6, 4)
                        _accum_vec(acc, v7, w7, 4)

                if _popc_u32(mask) >= Int32(4):
                    l0 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l1 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l2 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l3 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    r0 = _shfl_sync_idx_s32(r, l0); w0 = _shfl_sync_idx_f32(w, l0)
                    r1 = _shfl_sync_idx_s32(r, l1); w1 = _shfl_sync_idx_f32(w, l1)
                    r2 = _shfl_sync_idx_s32(r, l2); w2 = _shfl_sync_idx_f32(w, l2)
                    r3 = _shfl_sync_idx_s32(r, l3); w3 = _shfl_sync_idx_f32(w, l3)
                    if in_bounds:
                        v0 = load_u32x4_addr(expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v1 = load_u32x4_addr(expert_out_ptr + Int64(r1) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v2 = load_u32x4_addr(expert_out_ptr + Int64(r2) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v3 = load_u32x4_addr(expert_out_ptr + Int64(r3) * stride_in_bytes + col_bytes, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)
                        _accum_vec(acc, v2, w2, 4)
                        _accum_vec(acc, v3, w3, 4)

                if (mask & (mask - Uint32(1))) != Uint32(0):
                    l0 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    l1 = _ctz_u32(mask); mask = mask & (mask - Uint32(1))
                    r0 = _shfl_sync_idx_s32(r, l0); w0 = _shfl_sync_idx_f32(w, l0)
                    r1 = _shfl_sync_idx_s32(r, l1); w1 = _shfl_sync_idx_f32(w, l1)
                    if in_bounds:
                        v0 = load_u32x4_addr(expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes, policy="L2::256B")
                        v1 = load_u32x4_addr(expert_out_ptr + Int64(r1) * stride_in_bytes + col_bytes, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)

                if mask != Uint32(0):
                    l0 = _ctz_u32(mask)
                    r0 = _shfl_sync_idx_s32(r, l0); w0 = _shfl_sync_idx_f32(w, l0)
                    if in_bounds:
                        v0 = load_u32x4_addr(expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)

                k_base = k_base + Int32(32)
        else:
            # Direct mode: row(t, k) = t * K + k, all K slots active.
            cur_addr = expert_out_ptr + tok_k_base * stride_in_bytes + col_bytes
            s1 = stride_in_bytes
            s2 = s1 + s1
            s3 = s2 + s1
            s4 = s2 + s2
            s5 = s4 + s1
            s6 = s4 + s2
            s7 = s4 + s3
            s8 = s4 + s4

            k_base = Int32(0)
            while k_base < top_k:
                k_idx = k_base + lane_id
                w = Float32(0.0)
                if k_idx < top_k:
                    w = _load_weight_at(w_row_ptr, k_idx, self.weights_dtype)

                rem = top_k - k_base
                n_chunk = Int32(32) if rem > Int32(32) else rem
                j = Int32(0)

                while j + Int32(7) < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                    w2 = _shfl_sync_idx_f32(w, j + Int32(2))
                    w3 = _shfl_sync_idx_f32(w, j + Int32(3))
                    w4 = _shfl_sync_idx_f32(w, j + Int32(4))
                    w5 = _shfl_sync_idx_f32(w, j + Int32(5))
                    w6 = _shfl_sync_idx_f32(w, j + Int32(6))
                    w7 = _shfl_sync_idx_f32(w, j + Int32(7))
                    if in_bounds:
                        v0 = load_u32x4_addr(cur_addr, policy="L2::256B")
                        v1 = load_u32x4_addr(cur_addr + s1, policy="L2::256B")
                        v2 = load_u32x4_addr(cur_addr + s2, policy="L2::256B")
                        v3 = load_u32x4_addr(cur_addr + s3, policy="L2::256B")
                        v4 = load_u32x4_addr(cur_addr + s4, policy="L2::256B")
                        v5 = load_u32x4_addr(cur_addr + s5, policy="L2::256B")
                        v6 = load_u32x4_addr(cur_addr + s6, policy="L2::256B")
                        v7 = load_u32x4_addr(cur_addr + s7, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)
                        _accum_vec(acc, v2, w2, 4)
                        _accum_vec(acc, v3, w3, 4)
                        _accum_vec(acc, v4, w4, 4)
                        _accum_vec(acc, v5, w5, 4)
                        _accum_vec(acc, v6, w6, 4)
                        _accum_vec(acc, v7, w7, 4)
                    cur_addr = cur_addr + s8
                    j = j + Int32(8)

                if j + Int32(3) < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                    w2 = _shfl_sync_idx_f32(w, j + Int32(2))
                    w3 = _shfl_sync_idx_f32(w, j + Int32(3))
                    if in_bounds:
                        v0 = load_u32x4_addr(cur_addr, policy="L2::256B")
                        v1 = load_u32x4_addr(cur_addr + s1, policy="L2::256B")
                        v2 = load_u32x4_addr(cur_addr + s2, policy="L2::256B")
                        v3 = load_u32x4_addr(cur_addr + s3, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)
                        _accum_vec(acc, v2, w2, 4)
                        _accum_vec(acc, v3, w3, 4)
                    cur_addr = cur_addr + s4
                    j = j + Int32(4)

                if j + Int32(1) < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                    if in_bounds:
                        v0 = load_u32x4_addr(cur_addr, policy="L2::256B")
                        v1 = load_u32x4_addr(cur_addr + s1, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                        _accum_vec(acc, v1, w1, 4)
                    cur_addr = cur_addr + s2
                    j = j + Int32(2)

                if j < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    if in_bounds:
                        v0 = load_u32x4_addr(cur_addr, policy="L2::256B")
                        _accum_vec(acc, v0, w0, 4)
                    cur_addr = cur_addr + s1

                k_base = k_base + Int32(32)

        if in_bounds:
            _epilogue_store(
                acc,
                tok,
                col_bytes,
                res_ptr,
                stride_res_bytes,
                out_ptr,
                stride_out_bytes,
                routed_scaling_factor,
                self.has_residual,
                8,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    # ------------------------------------------------------------------
    # Direct Multi-Warp Kernel: 4 tokens/CTA (4 warps), zero SMEM/barriers
    # ------------------------------------------------------------------

    @cute.jit
    def _run_direct_w4(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        num_tokens: Int32,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
        vec_elems: cutlass.Constexpr[int],
        evict_first: cutlass.Constexpr[bool],
        unroll_k: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        t_blk, h_tile, _ = cute.arch.block_idx()
        lane_id = tid & Int32(31)
        wid = tid >> Int32(5)
        tok = t_blk * Int32(4) + wid

        if tok < num_tokens:
            words_per_vec: cutlass.Constexpr[int] = vec_elems // 2
            tile_h: cutlass.Constexpr[int] = 32 * vec_elems
            w_elem_bytes: cutlass.Constexpr[int] = 4 if self.weights_dtype == "fp32" else 2
            col = h_tile * Int32(tile_h) + lane_id * Int32(vec_elems)
            in_bounds = col < hidden_size
            col_bytes = Int64(col) * Int64(2)
            pol = _create_evict_first_policy() if cutlass.const_expr(evict_first) else Uint64(0)

            acc = cute.make_rmem_tensor(vec_elems, Float32)
            for i in cutlass.range_constexpr(vec_elems):
                acc[i] = Float32(0.0)

            tok_k_base = Int64(tok) * Int64(top_k)
            w_row_ptr = weights_ptr + tok_k_base * Int64(w_elem_bytes)
            cur_addr = expert_out_ptr + tok_k_base * stride_in_bytes + col_bytes

            s1 = stride_in_bytes
            s2 = s1 + s1
            s3 = s2 + s1
            s4 = s2 + s2
            s5 = s4 + s1
            s6 = s4 + s2
            s7 = s4 + s3
            s8 = s4 + s4

            k_base = Int32(0)
            while k_base < top_k:
                k_idx = k_base + lane_id
                w = Float32(0.0)
                if k_idx < top_k:
                    w = _load_weight_at(w_row_ptr, k_idx, self.weights_dtype)

                rem = top_k - k_base
                n_chunk = Int32(32) if rem > Int32(32) else rem
                j = Int32(0)

                if cutlass.const_expr(unroll_k == 8):
                    while j + Int32(7) < n_chunk:
                        w0 = _shfl_sync_idx_f32(w, j)
                        w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                        w2 = _shfl_sync_idx_f32(w, j + Int32(2))
                        w3 = _shfl_sync_idx_f32(w, j + Int32(3))
                        w4 = _shfl_sync_idx_f32(w, j + Int32(4))
                        w5 = _shfl_sync_idx_f32(w, j + Int32(5))
                        w6 = _shfl_sync_idx_f32(w, j + Int32(6))
                        w7 = _shfl_sync_idx_f32(w, j + Int32(7))
                        if in_bounds:
                            v0 = _load_expert_vec(cur_addr, pol, vec_elems, evict_first)
                            v1 = _load_expert_vec(cur_addr + s1, pol, vec_elems, evict_first)
                            v2 = _load_expert_vec(cur_addr + s2, pol, vec_elems, evict_first)
                            v3 = _load_expert_vec(cur_addr + s3, pol, vec_elems, evict_first)
                            v4 = _load_expert_vec(cur_addr + s4, pol, vec_elems, evict_first)
                            v5 = _load_expert_vec(cur_addr + s5, pol, vec_elems, evict_first)
                            v6 = _load_expert_vec(cur_addr + s6, pol, vec_elems, evict_first)
                            v7 = _load_expert_vec(cur_addr + s7, pol, vec_elems, evict_first)
                            _accum_vec(acc, v0, w0, words_per_vec)
                            _accum_vec(acc, v1, w1, words_per_vec)
                            _accum_vec(acc, v2, w2, words_per_vec)
                            _accum_vec(acc, v3, w3, words_per_vec)
                            _accum_vec(acc, v4, w4, words_per_vec)
                            _accum_vec(acc, v5, w5, words_per_vec)
                            _accum_vec(acc, v6, w6, words_per_vec)
                            _accum_vec(acc, v7, w7, words_per_vec)
                        cur_addr = cur_addr + s8
                        j = j + Int32(8)

                while j + Int32(3) < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                    w2 = _shfl_sync_idx_f32(w, j + Int32(2))
                    w3 = _shfl_sync_idx_f32(w, j + Int32(3))
                    if in_bounds:
                        v0 = _load_expert_vec(cur_addr, pol, vec_elems, evict_first)
                        v1 = _load_expert_vec(cur_addr + s1, pol, vec_elems, evict_first)
                        v2 = _load_expert_vec(cur_addr + s2, pol, vec_elems, evict_first)
                        v3 = _load_expert_vec(cur_addr + s3, pol, vec_elems, evict_first)
                        _accum_vec(acc, v0, w0, words_per_vec)
                        _accum_vec(acc, v1, w1, words_per_vec)
                        _accum_vec(acc, v2, w2, words_per_vec)
                        _accum_vec(acc, v3, w3, words_per_vec)
                    cur_addr = cur_addr + s4
                    j = j + Int32(4)

                while j + Int32(1) < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    w1 = _shfl_sync_idx_f32(w, j + Int32(1))
                    if in_bounds:
                        v0 = _load_expert_vec(cur_addr, pol, vec_elems, evict_first)
                        v1 = _load_expert_vec(cur_addr + s1, pol, vec_elems, evict_first)
                        _accum_vec(acc, v0, w0, words_per_vec)
                        _accum_vec(acc, v1, w1, words_per_vec)
                    cur_addr = cur_addr + s2
                    j = j + Int32(2)

                if j < n_chunk:
                    w0 = _shfl_sync_idx_f32(w, j)
                    if in_bounds:
                        v0 = _load_expert_vec(cur_addr, pol, vec_elems, evict_first)
                        _accum_vec(acc, v0, w0, words_per_vec)
                    cur_addr = cur_addr + s1

                k_base = k_base + Int32(32)

            if in_bounds:
                _epilogue_store(
                    acc,
                    tok,
                    col_bytes,
                    res_ptr,
                    stride_res_bytes,
                    out_ptr,
                    stride_out_bytes,
                    routed_scaling_factor,
                    self.has_residual,
                    vec_elems,
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def direct_mid_w4_v4_kernel(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        num_tokens: Int32,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
    ):
        self._run_direct_w4(
            expert_out_ptr,
            stride_in_bytes,
            weights_ptr,
            res_ptr,
            stride_res_bytes,
            out_ptr,
            stride_out_bytes,
            num_tokens,
            top_k,
            hidden_size,
            routed_scaling_factor,
            8,
            False,
            8,
        )

    @cute.kernel
    def direct_prefill_w4_v8_kernel(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        num_tokens: Int32,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
    ):
        self._run_direct_w4(
            expert_out_ptr,
            stride_in_bytes,
            weights_ptr,
            res_ptr,
            stride_res_bytes,
            out_ptr,
            stride_out_bytes,
            num_tokens,
            top_k,
            hidden_size,
            routed_scaling_factor,
            16,
            True,
            4,
        )

    # ------------------------------------------------------------------
    # Prefill Shared Body: 4 warps/CTA, SMEM Active Compaction, L2::evict_first
    # ------------------------------------------------------------------

    @cute.jit
    def _run_prefill_smem(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        token_map_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
        vec_elems: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        tok, h_tile, _ = cute.arch.block_idx()

        words_per_vec: cutlass.Constexpr[int] = vec_elems // 2
        tile_h: cutlass.Constexpr[int] = PREFILL_THREADS * vec_elems
        w_elem_bytes: cutlass.Constexpr[int] = 4 if self.weights_dtype == "fp32" else 2

        smem = _SmemAllocator()
        s_wts = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        s_rows = None
        s_cnt = None
        if cutlass.const_expr(self.has_token_map):
            s_rows = smem.allocate_tensor(Int32, cute.make_layout((32,)), 16)
            s_cnt = smem.allocate_tensor(Int32, cute.make_layout((1,)), 16)

        col = h_tile * Int32(tile_h) + tid * Int32(vec_elems)
        in_bounds = col < hidden_size
        col_bytes = Int64(col) * Int64(2)
        pol = _create_evict_first_policy()

        acc = cute.make_rmem_tensor(vec_elems, Float32)
        for i in cutlass.range_constexpr(vec_elems):
            acc[i] = Float32(0.0)

        tok_k_base = Int64(tok) * Int64(top_k)
        w_row_ptr = weights_ptr + tok_k_base * Int64(w_elem_bytes)

        if cutlass.const_expr(self.has_token_map):
            map_row_ptr = token_map_ptr + tok_k_base * Int64(4)
            k_base = Int32(0)
            while k_base < top_k:
                if tid < Int32(32):
                    k_idx = k_base + tid
                    r = Int32(-1)
                    w = Float32(0.0)
                    if k_idx < top_k:
                        r = _load_s32_addr(map_row_ptr + Int64(k_idx) * Int64(4))
                        if r >= Int32(0):
                            w = _load_weight_at(w_row_ptr, k_idx, self.weights_dtype)
                    mask = _ballot_ge_zero(r)
                    if r >= Int32(0):
                        pos = _popc_u32(mask & _lanemask_lt())
                        s_rows[pos] = r
                        s_wts[pos] = w
                    if tid == Int32(0):
                        s_cnt[0] = _popc_u32(mask)
                cute.arch.sync_threads()

                cnt = s_cnt[0]
                if in_bounds:
                    i = Int32(0)
                    while i + Int32(1) < cnt:
                        r0 = s_rows[i]
                        w0 = s_wts[i]
                        r1 = s_rows[i + Int32(1)]
                        w1 = s_wts[i + Int32(1)]
                        v0 = _load_expert_vec(
                            expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes,
                            pol,
                            vec_elems,
                            True,
                        )
                        v1 = _load_expert_vec(
                            expert_out_ptr + Int64(r1) * stride_in_bytes + col_bytes,
                            pol,
                            vec_elems,
                            True,
                        )
                        _accum_vec(acc, v0, w0, words_per_vec)
                        _accum_vec(acc, v1, w1, words_per_vec)
                        i = i + Int32(2)
                    if i < cnt:
                        r0 = s_rows[i]
                        w0 = s_wts[i]
                        v0 = _load_expert_vec(
                            expert_out_ptr + Int64(r0) * stride_in_bytes + col_bytes,
                            pol,
                            vec_elems,
                            True,
                        )
                        _accum_vec(acc, v0, w0, words_per_vec)

                k_base = k_base + Int32(32)
                if k_base < top_k:
                    cute.arch.sync_threads()
        else:
            # Direct mode: load 32 weights per chunk into SMEM, stream sequential expert rows.
            cur_addr = expert_out_ptr + tok_k_base * stride_in_bytes + col_bytes
            stride_in_2x = stride_in_bytes + stride_in_bytes
            k_base = Int32(0)
            while k_base < top_k:
                if tid < Int32(32):
                    k_idx = k_base + tid
                    if k_idx < top_k:
                        s_wts[tid] = _load_weight_at(w_row_ptr, k_idx, self.weights_dtype)
                cute.arch.sync_threads()

                rem = top_k - k_base
                n_chunk = Int32(32) if rem > Int32(32) else rem
                if in_bounds:
                    i = Int32(0)
                    while i + Int32(1) < n_chunk:
                        w0 = s_wts[i]
                        w1 = s_wts[i + Int32(1)]
                        v0 = _load_expert_vec(cur_addr, pol, vec_elems, True)
                        v1 = _load_expert_vec(cur_addr + stride_in_bytes, pol, vec_elems, True)
                        _accum_vec(acc, v0, w0, words_per_vec)
                        _accum_vec(acc, v1, w1, words_per_vec)
                        cur_addr = cur_addr + stride_in_2x
                        i = i + Int32(2)
                    if i < n_chunk:
                        w0 = s_wts[i]
                        v0 = _load_expert_vec(cur_addr, pol, vec_elems, True)
                        _accum_vec(acc, v0, w0, words_per_vec)
                        cur_addr = cur_addr + stride_in_bytes

                k_base = k_base + Int32(32)
                if k_base < top_k:
                    cute.arch.sync_threads()

        if in_bounds:
            _epilogue_store(
                acc,
                tok,
                col_bytes,
                res_ptr,
                stride_res_bytes,
                out_ptr,
                stride_out_bytes,
                routed_scaling_factor,
                self.has_residual,
                vec_elems,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def prefill_v8_kernel(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        token_map_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
    ):
        self._run_prefill_smem(
            expert_out_ptr,
            stride_in_bytes,
            weights_ptr,
            token_map_ptr,
            res_ptr,
            stride_res_bytes,
            out_ptr,
            stride_out_bytes,
            top_k,
            hidden_size,
            routed_scaling_factor,
            16,
        )

    @cute.kernel
    def prefill_v4_kernel(
        self,
        expert_out_ptr: Int64,
        stride_in_bytes: Int64,
        weights_ptr: Int64,
        token_map_ptr: Int64,
        res_ptr: Int64,
        stride_res_bytes: Int64,
        out_ptr: Int64,
        stride_out_bytes: Int64,
        top_k: Int32,
        hidden_size: Int32,
        routed_scaling_factor: Float32,
    ):
        self._run_prefill_smem(
            expert_out_ptr,
            stride_in_bytes,
            weights_ptr,
            token_map_ptr,
            res_ptr,
            stride_res_bytes,
            out_ptr,
            stride_out_bytes,
            top_k,
            hidden_size,
            routed_scaling_factor,
            8,
        )

    # ------------------------------------------------------------------
    # Specialized TVM-FFI entrypoints (exact active tensor signatures)
    # ------------------------------------------------------------------

    @cute.jit
    def call_mapped(
        self,
        expert_out: cute.Tensor,
        topk_weights: cute.Tensor,
        token_map: cute.Tensor,
        out: cute.Tensor,
        routed_scaling_factor: Float32,
        stream: cuda.CUstream,
    ):
        self._dispatch(
            ptr_to_i64(expert_out.iterator),
            Int64(expert_out.stride[0]) * Int64(2),
            Int32(cute.size(expert_out, mode=[0])),
            ptr_to_i64(topk_weights.iterator),
            ptr_to_i64(token_map.iterator),
            Int64(0),
            Int64(0),
            ptr_to_i64(out.iterator),
            Int64(out.stride[0]) * Int64(2),
            Int32(cute.size(topk_weights, mode=[0])),
            Int32(cute.size(topk_weights, mode=[1])),
            Int32(cute.size(out, mode=[1])),
            routed_scaling_factor,
            stream,
        )

    @cute.jit
    def call_mapped_residual(
        self,
        expert_out: cute.Tensor,
        topk_weights: cute.Tensor,
        token_map: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        routed_scaling_factor: Float32,
        stream: cuda.CUstream,
    ):
        self._dispatch(
            ptr_to_i64(expert_out.iterator),
            Int64(expert_out.stride[0]) * Int64(2),
            Int32(cute.size(expert_out, mode=[0])),
            ptr_to_i64(topk_weights.iterator),
            ptr_to_i64(token_map.iterator),
            ptr_to_i64(residual.iterator),
            Int64(residual.stride[0]) * Int64(2),
            ptr_to_i64(out.iterator),
            Int64(out.stride[0]) * Int64(2),
            Int32(cute.size(topk_weights, mode=[0])),
            Int32(cute.size(topk_weights, mode=[1])),
            Int32(cute.size(out, mode=[1])),
            routed_scaling_factor,
            stream,
        )

    @cute.jit
    def call_direct(
        self,
        expert_out: cute.Tensor,
        topk_weights: cute.Tensor,
        out: cute.Tensor,
        routed_scaling_factor: Float32,
        stream: cuda.CUstream,
    ):
        self._dispatch(
            ptr_to_i64(expert_out.iterator),
            Int64(expert_out.stride[0]) * Int64(2),
            Int32(cute.size(expert_out, mode=[0])),
            ptr_to_i64(topk_weights.iterator),
            Int64(0),
            Int64(0),
            Int64(0),
            ptr_to_i64(out.iterator),
            Int64(out.stride[0]) * Int64(2),
            Int32(cute.size(topk_weights, mode=[0])),
            Int32(cute.size(topk_weights, mode=[1])),
            Int32(cute.size(out, mode=[1])),
            routed_scaling_factor,
            stream,
        )

    @cute.jit
    def call_direct_residual(
        self,
        expert_out: cute.Tensor,
        topk_weights: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        routed_scaling_factor: Float32,
        stream: cuda.CUstream,
    ):
        self._dispatch(
            ptr_to_i64(expert_out.iterator),
            Int64(expert_out.stride[0]) * Int64(2),
            Int32(cute.size(expert_out, mode=[0])),
            ptr_to_i64(topk_weights.iterator),
            Int64(0),
            ptr_to_i64(residual.iterator),
            Int64(residual.stride[0]) * Int64(2),
            ptr_to_i64(out.iterator),
            Int64(out.stride[0]) * Int64(2),
            Int32(cute.size(topk_weights, mode=[0])),
            Int32(cute.size(topk_weights, mode=[1])),
            Int32(cute.size(out, mode=[1])),
            routed_scaling_factor,
            stream,
        )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration Helpers
# ---------------------------------------------------------------------------


def compile_moe_combine_sm100(
    arch_tag: str,
    *,
    has_token_map: bool = True,
    has_residual: bool = False,
    weights_dtype: str = "fp32",
    decode_max_tokens: int = DEFAULT_DECODE_MAX_TOKENS,
    use_pdl: bool = True,
) -> Any:
    """Compile MoeUnpermuteCombineSm100 with TVM-FFI ABI and dynamic SymInt (T, K, H % 8 == 0, strides)."""
    if weights_dtype not in WEIGHT_DTYPES:
        raise ValueError(f"Unsupported weights_dtype={weights_dtype!r}; expected {WEIGHT_DTYPES}")

    m_slots = cute.sym_int32()
    num_tokens = cute.sym_int32()
    top_k = cute.sym_int32()
    hidden = cute.sym_int32(divisibility=8)

    # No divisibility on dynamic row strides so 1-row views always pass TVM-FFI checks.
    stride_in = cute.sym_int64()
    stride_out = cute.sym_int64()

    w_ty = Float32 if weights_dtype == "fp32" else BFloat16
    w_align = 4 if weights_dtype == "fp32" else 2

    fake_expert_out = make_fake_tensor(
        BFloat16, (m_slots, hidden), stride=(stride_in, 1), assumed_align=16
    )
    fake_weights = make_fake_compact_tensor(
        w_ty, (num_tokens, top_k), stride_order=(1, 0), assumed_align=w_align
    )
    fake_out = make_fake_tensor(
        BFloat16, (num_tokens, hidden), stride=(stride_out, 1), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    op = MoeUnpermuteCombineSm100(
        has_token_map=has_token_map,
        has_residual=has_residual,
        weights_dtype=weights_dtype,
        decode_max_tokens=decode_max_tokens,
        use_pdl=use_pdl,
    )
    compile_opts = f"--enable-tvm-ffi --gpu-arch {arch_tag}"

    if has_token_map:
        fake_token_map = make_fake_compact_tensor(
            Int32, (num_tokens, top_k), stride_order=(1, 0), assumed_align=4
        )
        if has_residual:
            stride_res = cute.sym_int64()
            fake_res = make_fake_tensor(
                BFloat16, (num_tokens, hidden), stride=(stride_res, 1), assumed_align=16
            )
            return cute.compile(
                op.call_mapped_residual,
                fake_expert_out,
                fake_weights,
                fake_token_map,
                fake_res,
                fake_out,
                Float32(1.0),
                fake_stream,
                options=compile_opts,
            )
        return cute.compile(
            op.call_mapped,
            fake_expert_out,
            fake_weights,
            fake_token_map,
            fake_out,
            Float32(1.0),
            fake_stream,
            options=compile_opts,
        )

    if has_residual:
        stride_res = cute.sym_int64()
        fake_res = make_fake_tensor(
            BFloat16, (num_tokens, hidden), stride=(stride_res, 1), assumed_align=16
        )
        return cute.compile(
            op.call_direct_residual,
            fake_expert_out,
            fake_weights,
            fake_res,
            fake_out,
            Float32(1.0),
            fake_stream,
            options=compile_opts,
        )
    return cute.compile(
        op.call_direct,
        fake_expert_out,
        fake_weights,
        fake_out,
        Float32(1.0),
        fake_stream,
        options=compile_opts,
    )


def _compile_combine_spec(
    arch_tag: str,
    *,
    has_token_map: bool,
    has_residual: bool,
    weights_dtype: str,
    use_pdl: bool,
) -> Any:
    return compile_moe_combine_sm100(
        arch_tag,
        has_token_map=has_token_map,
        has_residual=has_residual,
        weights_dtype=weights_dtype,
        use_pdl=use_pdl,
    )


def get_moe_combine_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return all 8 `CuteAotSpec` entries for `moe_unpermute_combine`."""
    specs: list[CuteAotSpec] = []
    for has_token_map in (True, False):
        mode_desc = "mapped" if has_token_map else "direct"
        for has_residual in (False, True):
            res_desc = "+residual" if has_residual else ""
            for weights_dtype in WEIGHT_DTYPES:
                specs.append(
                    CuteAotSpec(
                        op_name="moe_unpermute_combine",
                        static_key=canonicalize_key(
                            dtype="bf16",
                            has_residual=has_residual,
                            has_token_map=has_token_map,
                            weights_dtype=weights_dtype,
                        ),
                        compile_fn=partial(
                            _compile_combine_spec,
                            has_token_map=has_token_map,
                            has_residual=has_residual,
                            weights_dtype=weights_dtype,
                            use_pdl=use_pdl,
                        ),
                        description=(
                            f"Blackwell SM100/SM103 CuTe DSL BF16 MoE unpermute-combine "
                            f"({mode_desc}{res_desc}, weights={weights_dtype}, "
                            f"dynamic T/K/H%8, dual-regime Decode/Prefill, PDL)"
                        ),
                    )
                )
    return specs


get_aot_specs = get_moe_combine_aot_specs
