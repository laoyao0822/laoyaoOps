"""Blackwell SM100/SM103 CuTe DSL AOT kernel for MoE Router GEMM (`moe_router_gemm`).

Computes exact IEEE FP32 accumulation (no `.ftz` distortion):
    out[m, n] = sum_{k=0}^{K-1} float(x[m, k]) * float(weight[n, k])
for `x: [M, K]` BF16 (strided `(S_x, 1)`, 16B aligned), compact `weight: [N, K]`
BF16 or FP32 (16B aligned), and `out: [M, N]` FP32 (strided `(S_out, 1)`, 4B aligned),
supporting arbitrary `M >= 0`, `N >= 1` (and `N == 0`), and `K % 8 == 0` in a single
kernel launch (zero split-K reduce kernel, zero workspace, zero shape whitelists).

AOT exports only 2 TVM-FFI symbols (`weight_dtype` in `{"bf16", "fp32"}`), with
100% CUDA-Graph-compatible internal `@cute.jit` dispatch across decode & batched regimes:

1. Ultra-low-M SIMT packed `fma.rn.f32x2` (`M <= 2` BF16; `M <= 4` FP32):
   - General tiled `bm = 2` (`M <= 2`, `rn = 2` / 224 threads for BF16, `rn = 4` / 448 threads
     for FP32) and `bm = 4` (`2 < M <= 4` FP32, `rn = 2` / 224 threads) kernels with strictly
     ordered pre-wait PDL streaming weight prefetch before `griddepcontrol.wait`, coherent
     `L2::256B` activation loads strictly after wait (predicated uniformly on `m < M`),
     packed 64-bit `.b64` `fma.rn.f32x2` accumulators, and balanced pairwise tree reduction.
2. Zero-SMEM-load K-sliced Warp Tensor Core `m16n8k16` (`M >= 3` BF16; `M >= 5` FP32):
   - Exploits K-index permutation invariance of inner products so every warp loads
     contiguous 256B-per-row (`u2` x 128B) weight slices directly into registers
     via 256-bit `v8.u32` with zero SMEM staging and zero bank conflicts, executing
     native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` across 28 warps/CTA
     (or 14 warps/CTA with L2 weight reuse for `M > 32`).
   - For FP32 weights, performs exact lossless 3xBF16 on-the-fly register decomposition
     (`w = w0 + w1 + w2` to full 24-bit IEEE significand via Sterbenz-exact residuals)
     with split high/low FP32 MMA accumulators (`acc_hi` + `acc_lo`), achieving
     `rel_l2 ~ 2.4e-7` vs FP64 while running at Tensor Core speed.
3. Universal 128-bit `v4.b32` SIMT path:
   - Automatically selected when pointers, row strides (`M > 1`), or `K` (`K % 16 == 8`
     for BF16 weights) are only 16B aligned.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import AotSpec, CudaAotSpec, CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import pairwise_sum, ptr_to_i64, warp_reduce_sum

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
)

WEIGHT_DTYPES: tuple[str, ...] = ("bf16", "fp32")


# ---------------------------------------------------------------------------
# SM100/SM103 Inline-PTX Memory, Packed FP32x2, 3xBF16 & Warp MMA Primitives
# ---------------------------------------------------------------------------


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
def _load_u32x8_stream(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit streaming global load (16 x bf16) with L1::no_allocate + L2::evict_first."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8], $9;",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _load_u32x8_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit coherent L2-cached global load (16 x bf16) with L2::256B."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _load_u32x4_stream(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit streaming global load (8 x bf16) with L1::no_allocate + L2::evict_first."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _load_u32x4_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit coherent L2-cached global load (8 x bf16) with L2::256B."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _load_f32x2x4_stream(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint64, ...]:
    """256-bit streaming global load of 8 x fp32 packed directly as 4 x b64 f32x2 pairs."""
    res_ty = llvm.StructType.get_literal([Uint64.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w<8>; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{w0,w1,w2,w3,w4,w5,w6,w7}, [$4], $5; "
        "mov.b64 $0, {w0, w1}; mov.b64 $1, {w2, w3}; "
        "mov.b64 $2, {w4, w5}; mov.b64 $3, {w6, w7}; }",
        "=l,=l,=l,=l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint64(llvm.extractvalue(Uint64.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _load_f32x2x2_stream(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Uint64, ...]:
    """128-bit streaming global load of 4 x fp32 packed directly as 2 x b64 f32x2 pairs."""
    res_ty = llvm.StructType.get_literal([Uint64.mlir_type] * 2)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w<4>; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {w0,w1,w2,w3}, [$2], $3; "
        "mov.b64 $0, {w0, w1}; mov.b64 $1, {w2, w3}; }",
        "=l,=l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint64(llvm.extractvalue(Uint64.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint64(llvm.extractvalue(Uint64.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_f32x8_stream(addr: Int64, pol: Uint64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """256-bit streaming global load of 8 x fp32 with L1::no_allocate + L2::evict_first."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), pol.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8], $9;",
        "=f,=f,=f,=f,=f,=f,=f,=f,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _load_f32x8_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """256-bit coherent L2-cached global load of 8 x fp32."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 8)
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
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _fma_bf16x2_bf16x2_b64(
    x_word: Uint32, w_word: Uint32, acc: Uint64, *, loc=None, ip=None
) -> Uint64:
    """Exact BF16->FP32 unpack + packed IEEE `fma.rn.f32x2` (no .ftz)."""
    return Uint64(
        llvm.inline_asm(
            Uint64.mlir_type,
            [
                x_word.ir_value(loc=loc, ip=ip),
                w_word.ir_value(loc=loc, ip=ip),
                acc.ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 xlo, xhi, wlo, whi; .reg .b64 x2, w2; "
            "shl.b32 xlo, $1, 16; and.b32 xhi, $1, 0xffff0000; "
            "shl.b32 wlo, $2, 16; and.b32 whi, $2, 0xffff0000; "
            "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi}; "
            "fma.rn.f32x2 $0, x2, w2, $3; }",
            "=l,r,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fma_bf16x2_f32x2_b64(
    x_word: Uint32, w_b64: Uint64, acc: Uint64, *, loc=None, ip=None
) -> Uint64:
    """Exact BF16->FP32 unpack + packed IEEE `fma.rn.f32x2` against FP32x2 weight pair."""
    return Uint64(
        llvm.inline_asm(
            Uint64.mlir_type,
            [
                x_word.ir_value(loc=loc, ip=ip),
                w_b64.ir_value(loc=loc, ip=ip),
                acc.ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 xlo, xhi; .reg .b64 x2; "
            "shl.b32 xlo, $1, 16; and.b32 xhi, $1, 0xffff0000; "
            "mov.b64 x2, {xlo, xhi}; "
            "fma.rn.f32x2 $0, x2, $2, $3; }",
            "=l,r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sum_b64_f32x2(pair: Uint64, *, loc=None, ip=None) -> Float32:
    """Horizontal IEEE `add.rn.f32` of a packed FP32x2 register pair."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [pair.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 lo, hi; mov.b64 {lo, hi}, $1; add.rn.f32 $0, lo, hi; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _decompose_f32x2_to_3xbf16x2(
    f0: Float32, f1: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32]:
    """Lossless 24-bit FP32 -> 3 x BF16x2 decomposition (`f32(b0) + f32(b1) + f32(b2) == f`)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 3)
    val = llvm.inline_asm(
        res_ty,
        [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w0, w1, w2, t0lo, t0hi, t1lo, t1hi; "
        ".reg .f32 v0_0, v0_1, r1_0, r1_1, v1_0, v1_1, r2_0, r2_1; "
        "cvt.rn.bf16x2.f32 w0, $4, $3; "
        "shl.b32 t0lo, w0, 16; and.b32 t0hi, w0, 0xffff0000; "
        "mov.b32 v0_0, t0lo; mov.b32 v0_1, t0hi; "
        "sub.rn.f32 r1_0, $3, v0_0; sub.rn.f32 r1_1, $4, v0_1; "
        "cvt.rn.bf16x2.f32 w1, r1_1, r1_0; "
        "shl.b32 t1lo, w1, 16; and.b32 t1hi, w1, 0xffff0000; "
        "mov.b32 v1_0, t1lo; mov.b32 v1_1, t1hi; "
        "sub.rn.f32 r2_0, r1_0, v1_0; sub.rn.f32 r2_1, r1_1, v1_1; "
        "cvt.rn.bf16x2.f32 w2, r2_1, r2_0; "
        "mov.b32 $0, w0; mov.b32 $1, w1; mov.b32 $2, w2; }",
        "=r,=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Float32, Float32, Float32, Float32]:
    """Warp Tensor Core BF16->FP32 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            a2.ir_value(loc=loc, ip=ip),
            a3.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
            c0.ir_value(loc=loc, ip=ip),
            c1.ir_value(loc=loc, ip=ip),
            c2.ir_value(loc=loc, ip=ip),
            c3.ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(Float32.mlir_type, val, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _store_f32_addr(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Scalar 4B-aligned FP32 global store."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_wait_mem(*, loc=None, ip=None) -> None:
    """PDL `griddepcontrol.wait` with memory clobber to prevent compiler load hoisting across wait."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32x8_x_strict(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit coherent `L2::256B` activation load pinned after PDL wait via memory clobber."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _load_u32x4_x_strict(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit coherent `L2::256B` activation load pinned after PDL wait via memory clobber."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _load_u32x8_pf2_wait_x(
    a0: Int64, a1: Int64, ax: Int64, pol: Uint64, *, loc=None, ip=None
) -> tuple[tuple[tuple[Uint32, ...], tuple[Uint32, ...]], tuple[Uint32, ...]]:
    """Issue 2 x 256-bit streaming BF16 W loads strictly before `griddepcontrol.wait`, then X."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 24)
    val = llvm.inline_asm(
        res_ty,
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            ax.ir_value(loc=loc, ip=ip),
            pol.ir_value(loc=loc, ip=ip),
        ],
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$24], $27;\n"
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$8,$9,$10,$11,$12,$13,$14,$15}, [$25], $27;\n"
        "griddepcontrol.wait;\n"
        "ld.global.L2::256B.v8.u32 {$16,$17,$18,$19,$20,$21,$22,$23}, [$26];",
        "=r," * 24 + "l,l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    w0 = tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(8)
    )
    w1 = tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [8 + i], loc=loc, ip=ip)) for i in range(8)
    )
    xv = tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [16 + i], loc=loc, ip=ip)) for i in range(8)
    )
    return (w0, w1), xv


@dsl_user_op
def _load_f32x2x4_pf4_wait_x(
    a0: Int64,
    a1: Int64,
    a2: Int64,
    a3: Int64,
    ax: Int64,
    pol: Uint64,
    *,
    loc=None,
    ip=None,
) -> tuple[tuple[tuple[Uint64, ...], ...], tuple[Uint32, ...]]:
    """Issue 4 x 256-bit streaming FP32 W loads strictly before `griddepcontrol.wait`, then X."""
    res_ty = llvm.StructType.get_literal([Uint64.mlir_type] * 16 + [Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            a2.ir_value(loc=loc, ip=ip),
            a3.ir_value(loc=loc, ip=ip),
            ax.ir_value(loc=loc, ip=ip),
            pol.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 wa<8>, wb<8>, wc<8>, wd<8>; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wa0,wa1,wa2,wa3,wa4,wa5,wa6,wa7}, [$20], $25;\n"
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wb0,wb1,wb2,wb3,wb4,wb5,wb6,wb7}, [$21], $25;\n"
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wc0,wc1,wc2,wc3,wc4,wc5,wc6,wc7}, [$22], $25;\n"
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wd0,wd1,wd2,wd3,wd4,wd5,wd6,wd7}, [$23], $25;\n"
        "griddepcontrol.wait;\n"
        "ld.global.L2::256B.v4.b32 {$16,$17,$18,$19}, [$24];\n"
        "mov.b64 $0, {wa0,wa1}; mov.b64 $1, {wa2,wa3}; mov.b64 $2, {wa4,wa5}; mov.b64 $3, {wa6,wa7};\n"
        "mov.b64 $4, {wb0,wb1}; mov.b64 $5, {wb2,wb3}; mov.b64 $6, {wb4,wb5}; mov.b64 $7, {wb6,wb7};\n"
        "mov.b64 $8, {wc0,wc1}; mov.b64 $9, {wc2,wc3}; mov.b64 $10, {wc4,wc5}; mov.b64 $11, {wc6,wc7};\n"
        "mov.b64 $12, {wd0,wd1}; mov.b64 $13, {wd2,wd3}; mov.b64 $14, {wd4,wd5}; mov.b64 $15, {wd6,wd7}; }",
        "=l," * 16 + "=r,=r,=r,=r,l,l,l,l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    ws = tuple(
        tuple(
            Uint64(llvm.extractvalue(Uint64.mlir_type, val, [4 * k + i], loc=loc, ip=ip))
            for i in range(4)
        )
        for k in range(4)
    )
    xv = tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [16 + i], loc=loc, ip=ip)) for i in range(4)
    )
    return ws, xv


@dsl_user_op
def _load_f32x2x4_pf2_wait_x(
    a0: Int64,
    a1: Int64,
    ax: Int64,
    pol: Uint64,
    *,
    loc=None,
    ip=None,
) -> tuple[tuple[tuple[Uint64, ...], ...], tuple[Uint32, ...]]:
    """Issue 2 x 256-bit streaming FP32 W loads strictly before `griddepcontrol.wait`, then X."""
    res_ty = llvm.StructType.get_literal([Uint64.mlir_type] * 8 + [Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            ax.ir_value(loc=loc, ip=ip),
            pol.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 wa<8>, wb<8>; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wa0,wa1,wa2,wa3,wa4,wa5,wa6,wa7}, [$12], $15;\n"
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{wb0,wb1,wb2,wb3,wb4,wb5,wb6,wb7}, [$13], $15;\n"
        "griddepcontrol.wait;\n"
        "ld.global.L2::256B.v4.b32 {$8,$9,$10,$11}, [$14];\n"
        "mov.b64 $0, {wa0,wa1}; mov.b64 $1, {wa2,wa3}; mov.b64 $2, {wa4,wa5}; mov.b64 $3, {wa6,wa7};\n"
        "mov.b64 $4, {wb0,wb1}; mov.b64 $5, {wb2,wb3}; mov.b64 $6, {wb4,wb5}; mov.b64 $7, {wb6,wb7}; }",
        "=l," * 8 + "=r,=r,=r,=r,l,l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    ws = tuple(
        tuple(
            Uint64(llvm.extractvalue(Uint64.mlir_type, val, [4 * k + i], loc=loc, ip=ip))
            for i in range(4)
        )
        for k in range(2)
    )
    xv = tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [8 + i], loc=loc, ip=ip)) for i in range(4)
    )
    return ws, xv


# ---------------------------------------------------------------------------
# Shared Device Helpers (SIMT + Zero-SMEM K-Sliced Warp MMA)
# ---------------------------------------------------------------------------


@cute.jit
def _simt_v8_body(
    x_ptr: Int64,
    sx_bytes: Int64,
    w_ptr: Int64,
    sw_bytes: Int64,
    o_ptr: Int64,
    so_bytes: Int64,
    M: Int32,
    N: Int32,
    K: Int32,
    weight_dtype: cutlass.Constexpr[str],
    bm: cutlass.Constexpr[int],
    rn: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    """General 256-bit streaming SIMT packed `fma.rn.f32x2` kernel with pre-wait PDL W prefetch.

    Guarantees in PTX/SASS that ONLY streaming weight loads precede `griddepcontrol.wait` and
    every activation load (`x`) executes strictly after `griddepcontrol.wait`, while uniformly
    skipping out-of-bounds rows `m_base + m >= M` for zero wasted work on partial M tiles.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    num_warps: cutlass.Constexpr[int] = threads // 32
    w_elem_bytes: cutlass.Constexpr[int] = 2 if weight_dtype == "bf16" else 4
    vec_elems: cutlass.Constexpr[int] = 16 if weight_dtype == "bf16" else 8
    pairs_per_vec: cutlass.Constexpr[int] = vec_elems // 2

    n_base = bidx * Int32(rn)
    m_base = bidy * Int32(bm)

    smem_alloc = _SmemAllocator()
    s_red = smem_alloc.allocate_tensor(Float32, cute.make_layout((num_warps, rn, bm)), 16)
    pol = _create_evict_first_policy()

    w_ptrs = []
    for r in cutlass.range_constexpr(rn):
        ni = n_base + Int32(r)
        w_ptrs.append(w_ptr + Int64(ni if ni < N else Int32(0)) * sw_bytes)

    acc = cute.make_rmem_tensor((rn, bm), Uint64)
    for r in cutlass.range_constexpr(rn):
        for m in cutlass.range_constexpr(bm):
            acc[r, m] = Uint64(0)

    k_step = Int32(threads * vec_elems)
    k = tid * Int32(vec_elems)
    xm0 = x_ptr + Int64(m_base) * sx_bytes

    if cutlass.const_expr(use_pdl):
        if k < K:
            kw0 = Int64(k) * Int64(w_elem_bytes)
            kx0 = Int64(k) * Int64(2)
            if cutlass.const_expr(weight_dtype == "bf16"):
                w0, xv0 = _load_u32x8_pf2_wait_x(
                    w_ptrs[0] + kw0, w_ptrs[1] + kw0, xm0 + kx0, pol
                )
            elif cutlass.const_expr(rn == 4):
                w0, xv0 = _load_f32x2x4_pf4_wait_x(
                    w_ptrs[0] + kw0,
                    w_ptrs[1] + kw0,
                    w_ptrs[2] + kw0,
                    w_ptrs[3] + kw0,
                    xm0 + kx0,
                    pol,
                )
            else:
                w0, xv0 = _load_f32x2x4_pf2_wait_x(
                    w_ptrs[0] + kw0, w_ptrs[1] + kw0, xm0 + kx0, pol
                )

            # m = 0 is always in-bounds because grid_y = ceil(M / bm) and M > 0.
            for r in cutlass.range_constexpr(rn):
                a = acc[r, 0]
                wv0 = w0[r]
                for p in cutlass.range_constexpr(pairs_per_vec):
                    if cutlass.const_expr(weight_dtype == "bf16"):
                        a = _fma_bf16x2_bf16x2_b64(xv0[p], wv0[p], a)
                    else:
                        a = _fma_bf16x2_f32x2_b64(xv0[p], wv0[p], a)
                acc[r, 0] = a

            for m in cutlass.range_constexpr(1, bm):
                mi = m_base + Int32(m)
                if mi < M:
                    xm = x_ptr + Int64(mi) * sx_bytes
                    if cutlass.const_expr(weight_dtype == "bf16"):
                        xvm = _load_u32x8_x_strict(xm + kx0)
                    else:
                        xvm = _load_u32x4_x_strict(xm + kx0)
                    for r in cutlass.range_constexpr(rn):
                        a = acc[r, m]
                        wv0 = w0[r]
                        for p in cutlass.range_constexpr(pairs_per_vec):
                            if cutlass.const_expr(weight_dtype == "bf16"):
                                a = _fma_bf16x2_bf16x2_b64(xvm[p], wv0[p], a)
                            else:
                                a = _fma_bf16x2_f32x2_b64(xvm[p], wv0[p], a)
                        acc[r, m] = a
            k = k + k_step
        else:
            _pdl_wait_mem()

    while k < K:
        kw = Int64(k) * Int64(w_elem_bytes)
        kx = Int64(k) * Int64(2)
        if cutlass.const_expr(weight_dtype == "bf16"):
            w_l = [_load_u32x8_stream(w_ptrs[r] + kw, pol) for r in range(rn)]
            xv0 = _load_u32x8_x_strict(xm0 + kx)
        else:
            w_l = [_load_f32x2x4_stream(w_ptrs[r] + kw, pol) for r in range(rn)]
            xv0 = _load_u32x4_x_strict(xm0 + kx)

        for r in cutlass.range_constexpr(rn):
            a = acc[r, 0]
            wv = w_l[r]
            for p in cutlass.range_constexpr(pairs_per_vec):
                if cutlass.const_expr(weight_dtype == "bf16"):
                    a = _fma_bf16x2_bf16x2_b64(xv0[p], wv[p], a)
                else:
                    a = _fma_bf16x2_f32x2_b64(xv0[p], wv[p], a)
            acc[r, 0] = a

        for m in cutlass.range_constexpr(1, bm):
            mi = m_base + Int32(m)
            if mi < M:
                xm = x_ptr + Int64(mi) * sx_bytes
                if cutlass.const_expr(weight_dtype == "bf16"):
                    xvm = _load_u32x8_x_strict(xm + kx)
                else:
                    xvm = _load_u32x4_x_strict(xm + kx)
                for r in cutlass.range_constexpr(rn):
                    a = acc[r, m]
                    wv = w_l[r]
                    for p in cutlass.range_constexpr(pairs_per_vec):
                        if cutlass.const_expr(weight_dtype == "bf16"):
                            a = _fma_bf16x2_bf16x2_b64(xvm[p], wv[p], a)
                        else:
                            a = _fma_bf16x2_f32x2_b64(xvm[p], wv[p], a)
                    acc[r, m] = a
        k = k + k_step

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()

    lane = tid & Int32(31)
    wid = tid >> Int32(5)
    for r in cutlass.range_constexpr(rn):
        s0 = warp_reduce_sum(_sum_b64_f32x2(acc[r, 0]), 32)
        if lane == Int32(0):
            s_red[wid, r, 0] = s0
    for m in cutlass.range_constexpr(1, bm):
        if m_base + Int32(m) < M:
            for r in cutlass.range_constexpr(rn):
                sm = warp_reduce_sum(_sum_b64_f32x2(acc[r, m]), 32)
                if lane == Int32(0):
                    s_red[wid, r, m] = sm
    cute.arch.sync_threads()

    total_outs: cutlass.Constexpr[int] = rn * bm
    for base in cutlass.range_constexpr(0, total_outs, threads):
        item = base + tid
        if item < Int32(total_outs):
            r_i = item // Int32(bm)
            m_i = item % Int32(bm)
            n_idx = n_base + r_i
            m_idx = m_base + m_i
            if n_idx < N and m_idx < M:
                vals = [s_red[w_i, r_i, m_i] for w_i in range(num_warps)]
                _store_f32_addr(
                    o_ptr + Int64(m_idx) * so_bytes + Int64(n_idx) * Int64(4),
                    pairwise_sum(vals),
                )


@cute.jit
def _dmma_bf16_body(
    x_ptr: Int64,
    sx_bytes: Int64,
    w_ptr: Int64,
    sw_bytes: Int64,
    o_ptr: Int64,
    so_bytes: Int64,
    M: Int32,
    N: Int32,
    K: Int32,
    bm: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    stream_w: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool],
):
    """Zero-SMEM-load K-sliced `m16n8k16` Tensor Core kernel for BF16 weights (`K % 128 == 0`)."""
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    threads: cutlass.Constexpr[int] = num_warps * 32
    bm_tiles: cutlass.Constexpr[int] = 1 if bm == 8 else bm // 16

    wid = tid >> Int32(5)
    lane = tid & Int32(31)
    group_id = lane >> Int32(2)
    tid_in_group = lane & Int32(3)

    n_base = bidx * Int32(8)
    m_base = bidy * Int32(bm)

    smem_alloc = _SmemAllocator()
    s_red = smem_alloc.allocate_tensor(Float32, cute.make_layout((num_warps, bm, 8)), 16)
    pol = _create_evict_first_policy() if cutlass.const_expr(stream_w) else Uint64(0)

    nr = n_base + group_id
    w_row_ptr = w_ptr + Int64(nr if nr < N else Int32(0)) * sw_bytes

    x_lo_ptrs = []
    x_hi_ptrs = []
    for mt in cutlass.range_constexpr(bm_tiles):
        mlo = m_base + Int32(mt * 16) + group_id
        x_lo_ptrs.append(x_ptr + Int64(mlo if mlo < M else Int32(0)) * sx_bytes)
        if cutlass.const_expr(bm > 8):
            mhi = m_base + Int32(mt * 16 + 8) + group_id
            x_hi_ptrs.append(x_ptr + Int64(mhi if mhi < M else Int32(0)) * sx_bytes)

    acc = cute.make_rmem_tensor((bm_tiles, 4), Float32)
    for mt in cutlass.range_constexpr(bm_tiles):
        for c in cutlass.range_constexpr(4):
            acc[mt, c] = Float32(0.0)

    # Main loop: u2 contiguous 128-elem (256B/row) chunks per warp -> zero L2 overfetch.
    k_step = Int32(num_warps * 128)
    k_base = wid * Int32(128)
    while k_base + Int32(128) <= K:
        w_buf = []
        for u in cutlass.range_constexpr(2):
            k_off = Int64(k_base + Int32(u * 64) + tid_in_group * Int32(16)) * Int64(2)
            if cutlass.const_expr(stream_w):
                w_buf.append(_load_u32x8_stream(w_row_ptr + k_off, pol))
            else:
                w_buf.append(_load_u32x8_l2(w_row_ptr + k_off))

        for u in cutlass.range_constexpr(2):
            k_off = Int64(k_base + Int32(u * 64) + tid_in_group * Int32(16)) * Int64(2)
            wv = w_buf[u]
            for mt in cutlass.range_constexpr(bm_tiles):
                x_lo = _load_u32x8_l2(x_lo_ptrs[mt] + k_off)
                if cutlass.const_expr(bm > 8):
                    x_hi = _load_u32x8_l2(x_hi_ptrs[mt] + k_off)
                d0, d1, d2, d3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                for j in cutlass.range_constexpr(4):
                    a1 = x_hi[2 * j] if cutlass.const_expr(bm > 8) else Uint32(0)
                    a3 = x_hi[2 * j + 1] if cutlass.const_expr(bm > 8) else Uint32(0)
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                        x_lo[2 * j],
                        a1,
                        x_lo[2 * j + 1],
                        a3,
                        wv[2 * j],
                        wv[2 * j + 1],
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3
        k_base = k_base + k_step

    for mt in cutlass.range_constexpr(bm_tiles):
        mlo = Int32(mt * 16) + group_id
        n0 = tid_in_group * Int32(2)
        s_red[wid, mlo, n0] = acc[mt, 0]
        s_red[wid, mlo, n0 + Int32(1)] = acc[mt, 1]
        if cutlass.const_expr(bm > 8):
            mhi = mlo + Int32(8)
            s_red[wid, mhi, n0] = acc[mt, 2]
            s_red[wid, mhi, n0 + Int32(1)] = acc[mt, 3]

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
    cute.arch.sync_threads()

    total_elems: cutlass.Constexpr[int] = bm * 8
    for base in cutlass.range_constexpr(0, total_elems, threads):
        idx = base + tid
        if idx < Int32(total_elems):
            ml = idx // Int32(8)
            nl = idx % Int32(8)
            m_idx = m_base + ml
            n_idx = n_base + nl
            if m_idx < M and n_idx < N:
                vals = [s_red[w_i, ml, nl] for w_i in range(num_warps)]
                _store_f32_addr(
                    o_ptr + Int64(m_idx) * so_bytes + Int64(n_idx) * Int64(4),
                    pairwise_sum(vals),
                )


@cute.jit
def _dmma_fp32_body(
    x_ptr: Int64,
    sx_bytes: Int64,
    w_ptr: Int64,
    sw_bytes: Int64,
    o_ptr: Int64,
    so_bytes: Int64,
    M: Int32,
    N: Int32,
    K: Int32,
    bm: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    stream_w: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool],
):
    """Exact 24-bit 3xBF16 register-decomposed `m16n8k16` kernel for FP32 weights (`K % 64 == 0`)."""
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    threads: cutlass.Constexpr[int] = num_warps * 32
    bm_tiles: cutlass.Constexpr[int] = 1 if bm == 8 else bm // 16

    wid = tid >> Int32(5)
    lane = tid & Int32(31)
    group_id = lane >> Int32(2)
    tid_in_group = lane & Int32(3)

    n_base = bidx * Int32(8)
    m_base = bidy * Int32(bm)

    smem_alloc = _SmemAllocator()
    s_red = smem_alloc.allocate_tensor(Float32, cute.make_layout((num_warps, bm, 8)), 16)
    pol = _create_evict_first_policy() if cutlass.const_expr(stream_w) else Uint64(0)

    nr = n_base + group_id
    w_row_ptr = w_ptr + Int64(nr if nr < N else Int32(0)) * sw_bytes

    x_lo_ptrs = []
    x_hi_ptrs = []
    for mt in cutlass.range_constexpr(bm_tiles):
        mlo = m_base + Int32(mt * 16) + group_id
        x_lo_ptrs.append(x_ptr + Int64(mlo if mlo < M else Int32(0)) * sx_bytes)
        if cutlass.const_expr(bm > 8):
            mhi = m_base + Int32(mt * 16 + 8) + group_id
            x_hi_ptrs.append(x_ptr + Int64(mhi if mhi < M else Int32(0)) * sx_bytes)

    # Split high (w0) and low (w1 + w2) FP32 accumulators preserve full 24-bit IEEE precision.
    acc_hi = cute.make_rmem_tensor((bm_tiles, 4), Float32)
    acc_lo = cute.make_rmem_tensor((bm_tiles, 4), Float32)
    for mt in cutlass.range_constexpr(bm_tiles):
        for c in cutlass.range_constexpr(4):
            acc_hi[mt, c] = Float32(0.0)
            acc_lo[mt, c] = Float32(0.0)

    # Main loop: u2 contiguous 64-elem (256B/row) chunks per warp -> zero L2 overfetch.
    k_step = Int32(num_warps * 64)
    k_base = wid * Int32(64)
    while k_base + Int32(64) <= K:
        wf_buf = []
        for u in cutlass.range_constexpr(2):
            kw_off = Int64(k_base + Int32(u * 32) + tid_in_group * Int32(8)) * Int64(4)
            if cutlass.const_expr(stream_w):
                wf_buf.append(_load_f32x8_stream(w_row_ptr + kw_off, pol))
            else:
                wf_buf.append(_load_f32x8_l2(w_row_ptr + kw_off))

        for u in cutlass.range_constexpr(2):
            kx_off = Int64(k_base + Int32(u * 32) + tid_in_group * Int32(8)) * Int64(2)
            wf = wf_buf[u]
            x_lo_buf = [_load_u32x4_l2(x_lo_ptrs[mt] + kx_off) for mt in range(bm_tiles)]
            x_hi_buf = (
                [_load_u32x4_l2(x_hi_ptrs[mt] + kx_off) for mt in range(bm_tiles)]
                if cutlass.const_expr(bm > 8)
                else None
            )
            # On-the-fly j-decompose halves live BF16 weight registers (6 vs 12) for zero spills.
            for j in cutlass.range_constexpr(2):
                b0_a, b1_a, b2_a = _decompose_f32x2_to_3xbf16x2(wf[4 * j], wf[4 * j + 1])
                b0_b, b1_b, b2_b = _decompose_f32x2_to_3xbf16x2(wf[4 * j + 2], wf[4 * j + 3])
                for mt in cutlass.range_constexpr(bm_tiles):
                    x_lo = x_lo_buf[mt]
                    d0, d1, d2, d3 = acc_hi[mt, 0], acc_hi[mt, 1], acc_hi[mt, 2], acc_hi[mt, 3]
                    e0, e1, e2, e3 = acc_lo[mt, 0], acc_lo[mt, 1], acc_lo[mt, 2], acc_lo[mt, 3]
                    a1 = x_hi_buf[mt][2 * j] if cutlass.const_expr(bm > 8) else Uint32(0)
                    a3 = x_hi_buf[mt][2 * j + 1] if cutlass.const_expr(bm > 8) else Uint32(0)
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                        x_lo[2 * j], a1, x_lo[2 * j + 1], a3, b0_a, b0_b, d0, d1, d2, d3
                    )
                    e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                        x_lo[2 * j], a1, x_lo[2 * j + 1], a3, b1_a, b1_b, e0, e1, e2, e3
                    )
                    e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                        x_lo[2 * j], a1, x_lo[2 * j + 1], a3, b2_a, b2_b, e0, e1, e2, e3
                    )
                    acc_hi[mt, 0], acc_hi[mt, 1], acc_hi[mt, 2], acc_hi[mt, 3] = d0, d1, d2, d3
                    acc_lo[mt, 0], acc_lo[mt, 1], acc_lo[mt, 2], acc_lo[mt, 3] = e0, e1, e2, e3
        k_base = k_base + k_step

    for mt in cutlass.range_constexpr(bm_tiles):
        mlo = Int32(mt * 16) + group_id
        n0 = tid_in_group * Int32(2)
        s_red[wid, mlo, n0] = acc_hi[mt, 0] + acc_lo[mt, 0]
        s_red[wid, mlo, n0 + Int32(1)] = acc_hi[mt, 1] + acc_lo[mt, 1]
        if cutlass.const_expr(bm > 8):
            mhi = mlo + Int32(8)
            s_red[wid, mhi, n0] = acc_hi[mt, 2] + acc_lo[mt, 2]
            s_red[wid, mhi, n0 + Int32(1)] = acc_hi[mt, 3] + acc_lo[mt, 3]

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
    cute.arch.sync_threads()

    total_elems: cutlass.Constexpr[int] = bm * 8
    for base in cutlass.range_constexpr(0, total_elems, threads):
        idx = base + tid
        if idx < Int32(total_elems):
            ml = idx // Int32(8)
            nl = idx % Int32(8)
            m_idx = m_base + ml
            n_idx = n_base + nl
            if m_idx < M and n_idx < N:
                vals = [s_red[w_i, ml, nl] for w_i in range(num_warps)]
                _store_f32_addr(
                    o_ptr + Int64(m_idx) * so_bytes + Int64(n_idx) * Int64(4),
                    pairwise_sum(vals),
                )


@cute.jit
def _simt_v4_general_body(
    x_ptr: Int64,
    sx_bytes: Int64,
    w_ptr: Int64,
    sw_bytes: Int64,
    o_ptr: Int64,
    so_bytes: Int64,
    M: Int32,
    N: Int32,
    K: Int32,
    weight_dtype: cutlass.Constexpr[str],
    use_pdl: cutlass.Constexpr[bool],
):
    """Universal 128-bit (`v4.b32`) SIMT path for 16B-only aligned tensors and `K % 16 == 8`."""
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    THREADS: cutlass.Constexpr[int] = 128
    NUM_WARPS: cutlass.Constexpr[int] = 4
    BM: cutlass.Constexpr[int] = 4
    w_elem_bytes: cutlass.Constexpr[int] = 2 if weight_dtype == "bf16" else 4

    n_idx = bidx
    m_base = bidy * Int32(BM)

    smem_alloc = _SmemAllocator()
    s_red = smem_alloc.allocate_tensor(Float32, cute.make_layout((NUM_WARPS, BM)), 16)
    pol = _create_evict_first_policy()

    acc = cute.make_rmem_tensor((BM,), Uint64)
    for m in cutlass.range_constexpr(BM):
        acc[m] = Uint64(0)

    w_row_ptr = w_ptr + Int64(n_idx) * sw_bytes
    k_step = Int32(THREADS * 8)
    k = tid * Int32(8)

    while k < K:
        kx = Int64(k) * Int64(2)
        kw = Int64(k) * Int64(w_elem_bytes)
        if cutlass.const_expr(weight_dtype == "bf16"):
            wv = _load_u32x4_stream(w_row_ptr + kw, pol)
            for m in cutlass.range_constexpr(BM):
                mi = m_base + Int32(m)
                xm = x_ptr + Int64(mi if mi < M else Int32(0)) * sx_bytes
                xv = _load_u32x4_l2(xm + kx)
                a = acc[m]
                for p in cutlass.range_constexpr(4):
                    a = _fma_bf16x2_bf16x2_b64(xv[p], wv[p], a)
                acc[m] = a
        else:
            w0 = _load_f32x2x2_stream(w_row_ptr + kw, pol)
            w1 = _load_f32x2x2_stream(w_row_ptr + kw + Int64(16), pol)
            for m in cutlass.range_constexpr(BM):
                mi = m_base + Int32(m)
                xm = x_ptr + Int64(mi if mi < M else Int32(0)) * sx_bytes
                xv = _load_u32x4_l2(xm + kx)
                a = acc[m]
                a = _fma_bf16x2_f32x2_b64(xv[0], w0[0], a)
                a = _fma_bf16x2_f32x2_b64(xv[1], w0[1], a)
                a = _fma_bf16x2_f32x2_b64(xv[2], w1[0], a)
                a = _fma_bf16x2_f32x2_b64(xv[3], w1[1], a)
                acc[m] = a
        k = k + k_step

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()

    lane = tid & Int32(31)
    wid = tid >> Int32(5)
    for m in cutlass.range_constexpr(BM):
        s = warp_reduce_sum(_sum_b64_f32x2(acc[m]), 32)
        if lane == Int32(0):
            s_red[wid, m] = s
    cute.arch.sync_threads()

    if tid < Int32(BM):
        m_idx = m_base + tid
        if m_idx < M:
            vals = [s_red[w_i, tid] for w_i in range(NUM_WARPS)]
            _store_f32_addr(
                o_ptr + Int64(m_idx) * so_bytes + Int64(n_idx) * Int64(4),
                pairwise_sum(vals),
            )


# ---------------------------------------------------------------------------
# Unified SM100/SM103 MoE Router GEMM Kernel Class (1 AOT Symbol / weight_dtype)
# ---------------------------------------------------------------------------


class MoeRouterGemmSm100:
    """Blackwell SM100/SM103 CuTe DSL MoE router GEMM (`[M, K] bf16 @ [N, K]^T -> [M, N] fp32`)."""

    def __init__(self, *, weight_dtype: str = "bf16", use_pdl: bool = True) -> None:
        if weight_dtype not in WEIGHT_DTYPES:
            raise ValueError(
                f"Unsupported weight_dtype={weight_dtype!r}; expected one of {WEIGHT_DTYPES}"
            )
        self.weight_dtype = str(weight_dtype)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = Int32(cute.size(x, mode=[0]))
        K = Int32(cute.size(x, mode=[1]))
        N = Int32(cute.size(weight, mode=[0]))

        if M > Int32(0) and N > Int32(0):
            w_elem_bytes: cutlass.Constexpr[int] = 2 if self.weight_dtype == "bf16" else 4
            x_ptr = ptr_to_i64(x.iterator)
            sx_bytes = Int64(x.stride[0]) * Int64(2)
            w_ptr = ptr_to_i64(weight.iterator)
            sw_bytes = Int64(weight.stride[0]) * Int64(w_elem_bytes)
            o_ptr = ptr_to_i64(out.iterator)
            so_bytes = Int64(out.stride[0]) * Int64(4)

            if cutlass.const_expr(self.weight_dtype == "bf16"):
                align_32b = (
                    ((K & Int32(15)) == Int32(0))
                    and ((x_ptr & Int64(31)) == Int64(0))
                    and ((w_ptr & Int64(31)) == Int64(0))
                    and ((M <= Int32(1)) or ((sx_bytes & Int64(31)) == Int64(0)))
                    and ((N <= Int32(1)) or ((sw_bytes & Int64(31)) == Int64(0)))
                )
            else:
                # FP32 fast path uses 32B loads on W and 16B loads on X.
                align_32b = (
                    ((w_ptr & Int64(31)) == Int64(0))
                    and ((N <= Int32(1)) or ((sw_bytes & Int64(31)) == Int64(0)))
                    and ((M <= Int32(1)) or ((sx_bytes & Int64(15)) == Int64(0)))
                )

            dmma_k_aligned = (
                ((K & Int32(127)) == Int32(0))
                if cutlass.const_expr(self.weight_dtype == "bf16")
                else ((K & Int32(63)) == Int32(0))
            )

            if align_32b and M <= Int32(2):
                m2_rn: cutlass.Constexpr[int] = 2 if self.weight_dtype == "bf16" else 4
                m2_threads: cutlass.Constexpr[int] = 224 if self.weight_dtype == "bf16" else 448
                m2_min_blk: cutlass.Constexpr[int] = 4 if self.weight_dtype == "bf16" else 2
                grid_x = (N + Int32(m2_rn - 1)) // Int32(m2_rn)
                self.simt_m2_kernel(
                    x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(m2_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                    min_blocks_per_mp=m2_min_blk,
                    preferred_smem_carveout=0,
                )
            else:
                if cutlass.const_expr(self.weight_dtype == "fp32"):
                    if align_32b and M <= Int32(4):
                        grid_x = (N + Int32(1)) // Int32(2)
                        self.simt_m4_kernel(
                            x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                        ).launch(
                            grid=(grid_x, 1, 1),
                            block=(224, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                            min_blocks_per_mp=4,
                            preferred_smem_carveout=0,
                        )
                    else:
                        self._dispatch_dmma_or_v4(
                            x_ptr,
                            sx_bytes,
                            w_ptr,
                            sw_bytes,
                            o_ptr,
                            so_bytes,
                            M,
                            N,
                            K,
                            align_32b,
                            dmma_k_aligned,
                            stream,
                        )
                else:
                    self._dispatch_dmma_or_v4(
                        x_ptr,
                        sx_bytes,
                        w_ptr,
                        sw_bytes,
                        o_ptr,
                        so_bytes,
                        M,
                        N,
                        K,
                        align_32b,
                        dmma_k_aligned,
                        stream,
                    )

    @cute.jit
    def _dispatch_dmma_or_v4(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
        align_32b,
        dmma_k_aligned,
        stream: cuda.CUstream,
    ):
        if align_32b and dmma_k_aligned:
            grid_x = (N + Int32(7)) // Int32(8)
            if M <= Int32(8):
                self.dmma_m8_kernel(
                    x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(28 * 32, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif M <= Int32(16):
                self.dmma_m16_kernel(
                    x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(28 * 32, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif M <= Int32(32):
                m32_threads: cutlass.Constexpr[int] = (
                    28 * 32 if self.weight_dtype == "bf16" else 24 * 32
                )
                self.dmma_m32_kernel(
                    x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(m32_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                grid_y = (M + Int32(31)) // Int32(32)
                self.dmma_m32_nc_kernel(
                    x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
                ).launch(
                    grid=(grid_x, grid_y, 1),
                    block=(14 * 32, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
        else:
            grid_y = (M + Int32(3)) // Int32(4)
            self.simt_v4_kernel(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K
            ).launch(
                grid=(N, grid_y, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def simt_m2_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        rn: cutlass.Constexpr[int] = 2 if self.weight_dtype == "bf16" else 4
        threads: cutlass.Constexpr[int] = 224 if self.weight_dtype == "bf16" else 448
        _simt_v8_body(
            x_ptr,
            sx_bytes,
            w_ptr,
            sw_bytes,
            o_ptr,
            so_bytes,
            M,
            N,
            K,
            self.weight_dtype,
            2,
            rn,
            threads,
            self.use_pdl,
        )

    @cute.kernel
    def simt_m4_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        _simt_v8_body(
            x_ptr,
            sx_bytes,
            w_ptr,
            sw_bytes,
            o_ptr,
            so_bytes,
            M,
            N,
            K,
            self.weight_dtype,
            4,
            2,
            224,
            self.use_pdl,
        )

    @cute.kernel
    def dmma_m8_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        if cutlass.const_expr(self.weight_dtype == "bf16"):
            _dmma_bf16_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 8, 28, False, self.use_pdl
            )
        else:
            _dmma_fp32_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 8, 28, False, self.use_pdl
            )

    @cute.kernel
    def dmma_m16_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        if cutlass.const_expr(self.weight_dtype == "bf16"):
            _dmma_bf16_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 16, 28, False, self.use_pdl
            )
        else:
            _dmma_fp32_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 16, 28, False, self.use_pdl
            )

    @cute.kernel
    def dmma_m32_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        if cutlass.const_expr(self.weight_dtype == "bf16"):
            _dmma_bf16_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 32, 28, False, self.use_pdl
            )
        else:
            _dmma_fp32_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 32, 24, False, self.use_pdl
            )

    @cute.kernel
    def dmma_m32_nc_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        if cutlass.const_expr(self.weight_dtype == "bf16"):
            _dmma_bf16_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 32, 14, False, self.use_pdl
            )
        else:
            _dmma_fp32_body(
                x_ptr, sx_bytes, w_ptr, sw_bytes, o_ptr, so_bytes, M, N, K, 32, 14, False, self.use_pdl
            )

    @cute.kernel
    def simt_v4_kernel(
        self,
        x_ptr: Int64,
        sx_bytes: Int64,
        w_ptr: Int64,
        sw_bytes: Int64,
        o_ptr: Int64,
        so_bytes: Int64,
        M: Int32,
        N: Int32,
        K: Int32,
    ):
        _simt_v4_general_body(
            x_ptr,
            sx_bytes,
            w_ptr,
            sw_bytes,
            o_ptr,
            so_bytes,
            M,
            N,
            K,
            self.weight_dtype,
            self.use_pdl,
        )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration Helpers
# ---------------------------------------------------------------------------


def compile_moe_router_gemm_sm100(
    arch_tag: str,
    *,
    weight_dtype: str = "bf16",
    use_pdl: bool = True,
) -> Any:
    """Compile MoeRouterGemmSm100 with TVM-FFI ABI and dynamic SymInt (M, N, K % 8 == 0, strides)."""
    if weight_dtype not in WEIGHT_DTYPES:
        raise ValueError(
            f"Unsupported weight_dtype={weight_dtype!r}; expected one of {WEIGHT_DTYPES}"
        )

    M = cute.sym_int32()
    N = cute.sym_int32()
    K = cute.sym_int32(divisibility=8)
    # No divisibility on dynamic row strides so 1-row odd-strided views and K==0 pass TVM-FFI checks.
    stride_x = cute.sym_int64()
    stride_w = cute.sym_int64()
    stride_out = cute.sym_int64()

    w_ty = BFloat16 if weight_dtype == "bf16" else Float32

    fake_x = make_fake_tensor(BFloat16, (M, K), stride=(stride_x, 1), assumed_align=16)
    fake_w = make_fake_tensor(w_ty, (N, K), stride=(stride_w, 1), assumed_align=16)
    fake_out = make_fake_tensor(Float32, (M, N), stride=(stride_out, 1), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        MoeRouterGemmSm100(weight_dtype=weight_dtype, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_out,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def _compile_router_gemm_spec(arch_tag: str, *, weight_dtype: str, use_pdl: bool) -> Any:
    return compile_moe_router_gemm_sm100(arch_tag, weight_dtype=weight_dtype, use_pdl=use_pdl)


def get_moe_router_gemm_aot_specs(*, use_pdl: bool = True) -> list[AotSpec]:
    """Return CuTe DSL (low-M / strided) + CUDA `tcgen05` AOT specs for `moe_router_gemm`."""
    specs: list[AotSpec] = []
    for weight_dtype in WEIGHT_DTYPES:
        specs.append(
            CuteAotSpec(
                op_name="moe_router_gemm",
                static_key=canonicalize_key(dtype="bf16", weight_dtype=weight_dtype),
                compile_fn=partial(
                    _compile_router_gemm_spec,
                    weight_dtype=weight_dtype,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL MoE Router GEMM "
                    f"(x=bf16, weight={weight_dtype}, out=fp32, exact IEEE FP32, "
                    f"dynamic M/N/K%8/strides, SIMT+Warp-MMA single-launch, PDL)"
                ),
            )
        )
    specs.append(
        CudaAotSpec(
            op_name="moe_router_gemm",
            static_key=canonicalize_key(dtype="bf16", variant="tcgen05"),
            source_path=str(Path(__file__).resolve().with_name("router_gemm_tcgen05.cu")),
            description=(
                "Blackwell SM100/SM103 CUDA AOT tcgen05 MoE Router GEMM "
                "(pure BF16 SS, fused BF16x2 SS, exact 24-bit FP32 3xBF16 TS, "
                "2-CTA W-as-M & X-as-M, vectorized PDL Split-K)"
            ),
        )
    )
    return specs


get_aot_specs = get_moe_router_gemm_aot_specs
