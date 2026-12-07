"""Blackwell SM100/SM103 CuTe DSL AOT kernel for `moe_align_permute_mxfp8`.

Fuses 128-row-aligned MoE token counting, exclusive prefix scan, token-major
quantize-once/scatter-K-times bit-exact OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0)
quantization, and `m_indices` generation into a single PDL-chained TVM-FFI AOT entry point.

100% CUDA Graph compatible (zero D2H syncs, zero `cudaMemset`, arbitrary `E_local >= 1`
and `T >= 0`, supporting both TP and EP slices).

Performance design:
  - Stage 1 computes `out_expert_offsets`, `out_num_padded`, and `out_token_map [T, K]`:
      * Path A (Single-CTA SMEM): `E_local <= 2048` and `T * K <= 2048` — 1 CTA with
        zero global atomics and register-cached slot IDs for `T * K <= 1024`.
      * Path B (Partitioned Zero-Global-Atomic 3-Kernel): `E_local <= 2048` and
        `T * K > 2048` — `P` parallel CTAs build private SMEM histograms into
        `ws_src_token_idx[P, E_local]`, 1 CTA scans partitions + aligned expert offsets,
        and `P` CTAs scatter `out_token_map` using pure local SMEM atomics (zero
        `multi_zero` kernel, zero global atomics, 100% deterministic).
      * Path C (General Multi-CTA): arbitrary `E_local > 2048`.
  - Stage 2 fills `out_m_indices [0, M_max)` via coalesced 128-row warp stores, then runs
    a token-major warp-tile scatter: each warp loads `x[t, tile_c]` ONCE, quantizes
    BF16 -> OCP MXFP8 ONCE in registers, and scatters ONLY to valid local destinations
    `dst = out_token_map[t, k] >= 0` (skipping all-miss tokens without loading `x`, and
    never writing intra-expert padding rows — downstream `mxfp4_grouped_gemm_prefill`,
    activation-quant, and `moe_unpermute_combine` operate row-independently and only
    gather valid rows via `out_token_map`).

Specializations (`op_name="moe_align_permute_mxfp8"`):
  - `swizzled=False` (linear `[M_max, H // 32]` uint8 UE8M0 scales)
  - `swizzled=True`  (Blackwell `tcgen05` / cuBLASLt `SWIZZLE_32_4_4` 128x4 1D uint8 scales)

Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
    fn(
        x,                   # 2D [T, H] bfloat16, stride=(S_x, 1), 16B aligned, H % 32 == 0
        topk_ids,            # 2D contiguous [T, K] int32, 4B aligned
        out_x_fp8_u8,        # 2D contiguous [M_max, H] uint8 (view of float8_e4m3fn), 16B aligned
        out_x_sf_u8,         # swizzled=True: 1D [M_max * align4(H//32)] uint8, 16B aligned
                             # swizzled=False: 2D [M_max, H // 32] uint8, 1B aligned
        out_m_indices,       # 1D contiguous [M_max] int32, 4B aligned
        out_expert_offsets,  # 1D contiguous [E_local + 1] int32, 4B aligned
        out_token_map,       # 2D contiguous [T, K] int32, 4B aligned
        out_num_padded,      # 1D contiguous [1] int32, 4B aligned
        ws_src_token_idx,    # 1D contiguous [M_max] int32 scratch (used as [P, E_local] table)
        ws_expert_counts,    # 1D contiguous [E_local] int32 uninitialized scratch, 4B aligned
        ws_expert_cursors,   # 1D contiguous [E_local] int32 uninitialized scratch, 4B aligned
        num_local_experts,   # Int32 (E_local >= 1)
        expert_offset,       # Int32 (>= 0; 0 for TP, ep_rank * E_local for EP)
    )
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import ptr_to_i64

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
)

_SINGLE_CTA_MAX_EXPERTS = 2048
_SINGLE_CTA_MAX_SLOTS = 2048
_STAGE1_SINGLE_THREADS = 1024
_STAGE1_PART_THREADS = 1024
_STAGE1_PART_MAX_P = 16
_STAGE1_MULTI_THREADS = 256
_STAGE2_THREADS = 128
_STAGE2_WARPS = _STAGE2_THREADS // 32
_STAGE2_MAX_CTAS = 4736
_B300_NUM_SMS = 148


# ---------------------------------------------------------------------------
# Inline-PTX primitives (coherent loads, warp ballot/ctz, bit-exact OCP MXFP8)
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_i32_cached(ptr_addr: Int64, *, loc=None, ip=None) -> Int32:
    val = llvm.inline_asm(
        Int32.mlir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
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
def _store_i32(ptr_addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [ptr_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_i32x4_splat(ptr_addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """128-bit splat store (4 x int32) for 16B-aligned `out_m_indices` fill."""
    llvm.inline_asm(
        None,
        [ptr_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.v4.b32 [$0], {$1, $1, $1, $1};",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u8(ptr_addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [ptr_addr.ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32(ptr_addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [ptr_addr.ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32x4(
    ptr_addr: Int64,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit global store (16 x uint8 E4M3FN)."""
    llvm.inline_asm(
        None,
        [
            ptr_addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32x2(
    ptr_addr: Int64,
    w0: Uint32,
    w1: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """64-bit global store (8 x uint8 E4M3FN)."""
    llvm.inline_asm(
        None,
        [
            ptr_addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_idx_i32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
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
    return Int32(res)


@dsl_user_op
def _ballot_nonneg(val: Int32, *, loc=None, ip=None) -> Uint32:
    """Return 32-bit warp ballot mask of lanes where `val >= 0`."""
    res = llvm.inline_asm(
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
    return Uint32(res)


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Return index [0, 31] of the lowest set bit in a non-zero 32-bit mask."""
    res = llvm.inline_asm(
        Int32.mlir_type,
        [mask.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _load_u32x8_cached(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit SM100+ coherent L2-cached load (8 x uint32 = 16 x bf16)."""
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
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
def _load_bf16x8_cached(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """128-bit coherent L2-cached load (8 x bf16) unpacked to 8 x fp32."""
    code = (
        "{ .reg .b32 x<4>; "
        "ld.global.L2::256B.v4.b32 {x0,x1,x2,x3}, [$8]; "
        "shl.b32 $0, x0, 16; and.b32 $1, x0, 0xffff0000; "
        "shl.b32 $2, x1, 16; and.b32 $3, x1, 0xffff0000; "
        "shl.b32 $4, x2, 16; and.b32 $5, x2, 0xffff0000; "
        "shl.b32 $6, x3, 16; and.b32 $7, x3, 0xffff0000; }"
    )
    ir_type = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """NaN-safe PTX max.f32 (non-FTZ, matches `mxfp8_quant` bit-for-bit)."""
    val = llvm.inline_asm(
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
    return Float32(val)


@dsl_user_op
def _absmax8_f32(vals: Any, *, loc=None, ip=None) -> Float32:
    code = (
        "{ .reg .f32 a<8>, m<6>; "
        "abs.f32 a0, $1; abs.f32 a1, $2; abs.f32 a2, $3; abs.f32 a3, $4; "
        "abs.f32 a4, $5; abs.f32 a5, $6; abs.f32 a6, $7; abs.f32 a7, $8; "
        "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
        "max.f32 m2, a4, a5; max.f32 m3, a6, a7; "
        "max.f32 m4, m0, m1; max.f32 m5, m2, m3; "
        "max.f32 $0, m4, m5; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [v.ir_value(loc=loc, ip=ip) for v in vals],
        code,
        "=f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _absmax_bf16x8_u32x4(words: Any, *, loc=None, ip=None) -> Float32:
    code = (
        "{ .reg .b32 b<8>; .reg .f32 a<8>, m<6>; "
        "shl.b32 b0, $1, 16; and.b32 b1, $1, 0xffff0000; "
        "shl.b32 b2, $2, 16; and.b32 b3, $2, 0xffff0000; "
        "shl.b32 b4, $3, 16; and.b32 b5, $3, 0xffff0000; "
        "shl.b32 b6, $4, 16; and.b32 b7, $4, 0xffff0000; "
        "abs.f32 a0, b0; abs.f32 a1, b1; abs.f32 a2, b2; abs.f32 a3, b3; "
        "abs.f32 a4, b4; abs.f32 a5, b5; abs.f32 a6, b6; abs.f32 a7, b7; "
        "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
        "max.f32 m2, a4, a5; max.f32 m3, a6, a7; "
        "max.f32 m4, m0, m1; max.f32 m5, m2, m3; "
        "max.f32 $0, m4, m5; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        code,
        "=f,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _compute_mxfp8_scale(amax: Float32, *, loc=None, ip=None) -> tuple[Uint32, Float32]:
    """Exact bit-level OCP MXFP8 UE8M0 scale byte `sf` in [0, 254] and `inv_scale = 2^(127-sf)`."""
    code = (
        "{ .reg .f32 norm; "
        ".reg .u32 bits, exp, mant, bump, sf, inv_bits; "
        ".reg .pred p_pos, p_m_nz, p_exp_nz, p_m_gt, p_ok, p_bump, p_sf254; "
        "mul.rn.f32 norm, $2, 0f3b124925; "
        "setp.gt.f32 p_pos, norm, 0f00000000; "
        "mov.b32 bits, norm; "
        "bfe.u32 exp, bits, 23, 8; "
        "and.b32 mant, bits, 0x007fffff; "
        "setp.ne.u32 p_m_nz, mant, 0; "
        "setp.ne.u32 p_exp_nz, exp, 0; "
        "setp.gt.u32 p_m_gt, mant, 0x00400000; "
        "or.pred p_ok, p_exp_nz, p_m_gt; "
        "and.pred p_bump, p_m_nz, p_ok; "
        "selp.u32 bump, 1, 0, p_bump; "
        "add.u32 sf, exp, bump; "
        "min.u32 sf, sf, 254; "
        "selp.u32 sf, sf, 0, p_pos; "
        "setp.eq.u32 p_sf254, sf, 254; "
        "sub.u32 inv_bits, 254, sf; "
        "shl.b32 inv_bits, inv_bits, 23; "
        "selp.u32 inv_bits, 0x00400000, inv_bits, p_sf254; "
        "mov.u32 $0, sf; "
        "mov.b32 $1, inv_bits; }"
    )
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        ir_type,
        [amax.ir_value(loc=loc, ip=ip)],
        code,
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _scale_quant_bf16x16_u32x8(
    words: Any, inv_scale: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Unpack 8 x bf16x2 uint32 words, scale, convert to 4 x uint32 packed E4M3FN in registers."""
    code = (
        "{ .reg .b32 b<16>; .reg .f32 y<16>; .reg .b16 q<8>; "
        "shl.b32 b0, $4, 16;  and.b32 b1, $4, 0xffff0000; "
        "shl.b32 b2, $5, 16;  and.b32 b3, $5, 0xffff0000; "
        "shl.b32 b4, $6, 16;  and.b32 b5, $6, 0xffff0000; "
        "shl.b32 b6, $7, 16;  and.b32 b7, $7, 0xffff0000; "
        "shl.b32 b8, $8, 16;  and.b32 b9, $8, 0xffff0000; "
        "shl.b32 b10, $9, 16; and.b32 b11, $9, 0xffff0000; "
        "shl.b32 b12, $10, 16; and.b32 b13, $10, 0xffff0000; "
        "shl.b32 b14, $11, 16; and.b32 b15, $11, 0xffff0000; "
        "mul.rn.f32 y0, b0, $12;   mul.rn.f32 y1, b1, $12; "
        "mul.rn.f32 y2, b2, $12;   mul.rn.f32 y3, b3, $12; "
        "mul.rn.f32 y4, b4, $12;   mul.rn.f32 y5, b5, $12; "
        "mul.rn.f32 y6, b6, $12;   mul.rn.f32 y7, b7, $12; "
        "mul.rn.f32 y8, b8, $12;   mul.rn.f32 y9, b9, $12; "
        "mul.rn.f32 y10, b10, $12; mul.rn.f32 y11, b11, $12; "
        "mul.rn.f32 y12, b12, $12; mul.rn.f32 y13, b13, $12; "
        "mul.rn.f32 y14, b14, $12; mul.rn.f32 y15, b15, $12; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "cvt.rn.satfinite.e4m3x2.f32 q4, y9, y8; "
        "cvt.rn.satfinite.e4m3x2.f32 q5, y11, y10; "
        "cvt.rn.satfinite.e4m3x2.f32 q6, y13, y12; "
        "cvt.rn.satfinite.e4m3x2.f32 q7, y15, y14; "
        "mov.b32 $0, {q0, q1}; mov.b32 $1, {q2, q3}; "
        "mov.b32 $2, {q4, q5}; mov.b32 $3, {q6, q7}; }"
    )
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    operands = [Uint32(w).ir_value(loc=loc, ip=ip) for w in words] + [
        inv_scale.ir_value(loc=loc, ip=ip)
    ]
    val = llvm.inline_asm(
        ir_type,
        operands,
        code,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,f",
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
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _scale_quant_e4m3x8(
    vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Scale 8 x fp32 by `inv_scale`, convert to 2 x uint32 packed E4M3FN in registers."""
    code = (
        "{ .reg .f32 y<8>; .reg .b16 q<4>; "
        "mul.rn.f32 y0, $2, $10; mul.rn.f32 y1, $3, $10; "
        "mul.rn.f32 y2, $4, $10; mul.rn.f32 y3, $5, $10; "
        "mul.rn.f32 y4, $6, $10; mul.rn.f32 y5, $7, $10; "
        "mul.rn.f32 y6, $8, $10; mul.rn.f32 y7, $9, $10; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "mov.b32 $0, {q0, q1}; "
        "mov.b32 $1, {q2, q3}; }"
    )
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
    operands = [v.ir_value(loc=loc, ip=ip) for v in vals] + [
        inv_scale.ir_value(loc=loc, ip=ip)
    ]
    val = llvm.inline_asm(
        ir_type,
        operands,
        code,
        "=r,=r,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


# ---------------------------------------------------------------------------
# Warp scan, warp max, and binary search helpers
# ---------------------------------------------------------------------------


@cute.jit
def _warp_inclusive_scan_i32(val: Int32, lane: Int32) -> Int32:
    cur = val
    for step in cutlass.range_constexpr(5):
        d = 1 << step
        other = cute.arch.shuffle_sync_up(cur, offset=d, mask_and_clamp=0)
        if lane >= Int32(d):
            cur = cur + other
    return cur


@cute.jit
def _warp_reduce_max(val: Float32, width: cutlass.Constexpr[int]) -> Float32:
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        other = cute.arch.shuffle_sync_bfly(val, 1 << shift)
        val = _max_f32(val, other)
    return val


@cute.jit
def _find_expert_for_row(
    out_expert_offsets: cute.Tensor,
    num_local_experts: Int32,
    row: Int32,
) -> Int32:
    """Return unique e in [0, E_local) with offsets[e] <= row < offsets[e + 1]."""
    lo = Int32(0)
    hi = num_local_experts
    while lo < hi:
        mid = lo + ((hi - lo) >> Int32(1))
        if out_expert_offsets[mid] <= row:
            lo = mid + Int32(1)
        else:
            hi = mid
    return lo - Int32(1)


# ---------------------------------------------------------------------------
# Main PDL-Chained MoE Align-Permute-MXFP8 Pipeline
# ---------------------------------------------------------------------------


class MoeAlignPermuteMxfp8Sm100:
    """Blackwell SM100/SM103 CuTe DSL AOT pipeline for `moe_align_permute_mxfp8`."""

    def __init__(self, *, swizzled: bool = True, use_pdl: bool = True) -> None:
        self.swizzled = bool(swizzled)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        topk_ids: cute.Tensor,
        out_x_fp8_u8: cute.Tensor,
        out_x_sf_u8: cute.Tensor,
        out_m_indices: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        out_num_padded: cute.Tensor,
        ws_src_token_idx: cute.Tensor,
        ws_expert_counts: cute.Tensor,
        ws_expert_cursors: cute.Tensor,
        num_local_experts: Int32,
        expert_offset: Int32,
        stream: cuda.CUstream,
    ):
        T = Int32(x.shape[0])
        H = Int32(x.shape[1])
        K = Int32(topk_ids.shape[1])
        M_max = Int32(out_x_fp8_u8.shape[0])
        total_slots = T * K

        if total_slots == Int32(0) or M_max == Int32(0):
            n_off = num_local_experts + Int32(1)
            n_work = M_max if M_max > n_off else n_off
            grid_e = (n_work + Int32(255)) // Int32(256)
            self._kernel_zero_empty(
                out_m_indices, out_expert_offsets, out_num_padded, M_max, num_local_experts
            ).launch(
                grid=(grid_e, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            # Stage 1: count -> 128-row-aligned exclusive prefix scan -> out_token_map
            max_parts = M_max // num_local_experts
            if (
                num_local_experts <= Int32(_SINGLE_CTA_MAX_EXPERTS)
                and total_slots <= Int32(_SINGLE_CTA_MAX_SLOTS)
            ):
                self._kernel_stage1_single_cta(
                    topk_ids,
                    out_expert_offsets,
                    out_token_map,
                    out_num_padded,
                    total_slots,
                    num_local_experts,
                    expert_offset,
                ).launch(
                    grid=(1, 1, 1),
                    block=(_STAGE1_SINGLE_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif num_local_experts <= Int32(_SINGLE_CTA_MAX_EXPERTS) and max_parts >= Int32(2):
                # Partitioned zero-global-atomic 3-kernel path using ws_src_token_idx[P, E_local]
                num_parts = (total_slots + Int32(_STAGE1_PART_THREADS - 1)) // Int32(
                    _STAGE1_PART_THREADS
                )
                if num_parts > Int32(_STAGE1_PART_MAX_P):
                    num_parts = Int32(_STAGE1_PART_MAX_P)
                if num_parts > max_parts:
                    num_parts = max_parts
                slots_per_part = (total_slots + num_parts - Int32(1)) // num_parts

                self._kernel_stage1_part_count(
                    topk_ids,
                    ws_src_token_idx,
                    total_slots,
                    slots_per_part,
                    num_local_experts,
                    expert_offset,
                ).launch(
                    grid=(num_parts, 1, 1),
                    block=(_STAGE1_PART_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

                self._kernel_stage1_part_scan(
                    ws_src_token_idx,
                    out_expert_offsets,
                    out_num_padded,
                    num_local_experts,
                    num_parts,
                ).launch(
                    grid=(1, 1, 1),
                    block=(_STAGE1_SINGLE_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

                self._kernel_stage1_part_scatter(
                    topk_ids,
                    out_expert_offsets,
                    ws_src_token_idx,
                    out_token_map,
                    total_slots,
                    slots_per_part,
                    num_local_experts,
                    expert_offset,
                ).launch(
                    grid=(num_parts, 1, 1),
                    block=(_STAGE1_PART_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                grid_zero = (num_local_experts + Int32(_STAGE1_MULTI_THREADS - 1)) // Int32(
                    _STAGE1_MULTI_THREADS
                )
                self._kernel_stage1_multi_zero(
                    ws_expert_counts, num_local_experts
                ).launch(
                    grid=(grid_zero, 1, 1),
                    block=(_STAGE1_MULTI_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

                grid_cnt = (total_slots + Int32(_STAGE1_MULTI_THREADS - 1)) // Int32(
                    _STAGE1_MULTI_THREADS
                )
                if grid_cnt > Int32(1024):
                    grid_cnt = Int32(1024)
                self._kernel_stage1_multi_count(
                    topk_ids,
                    ws_expert_counts,
                    total_slots,
                    num_local_experts,
                    expert_offset,
                    grid_cnt,
                ).launch(
                    grid=(grid_cnt, 1, 1),
                    block=(_STAGE1_MULTI_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

                self._kernel_stage1_multi_scan(
                    ws_expert_counts,
                    out_expert_offsets,
                    ws_expert_cursors,
                    out_num_padded,
                    num_local_experts,
                ).launch(
                    grid=(1, 1, 1),
                    block=(_STAGE1_SINGLE_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

                grid_scat = (total_slots + Int32(_STAGE1_MULTI_THREADS - 1)) // Int32(
                    _STAGE1_MULTI_THREADS
                )
                if grid_scat > Int32(1024):
                    grid_scat = Int32(1024)
                self._kernel_stage1_multi_scatter(
                    topk_ids,
                    ws_expert_cursors,
                    out_token_map,
                    total_slots,
                    num_local_experts,
                    expert_offset,
                    grid_scat,
                ).launch(
                    grid=(grid_scat, 1, 1),
                    block=(_STAGE1_MULTI_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

            # Stage 2: PDL-chained m_indices fill + token-major quantize-once/scatter-K MXFP8
            G = H // Int32(32)
            n_col_blocks = (G + Int32(3)) // Int32(4)
            n_row_blocks = M_max // Int32(128)
            stride_x_bytes = Int64(x.stride[0]) * Int64(2)
            stride_q_bytes = Int64(H)
            base_x = ptr_to_i64(x.iterator)
            base_s = ptr_to_i64(out_x_sf_u8.iterator)
            base_m = ptr_to_i64(out_m_indices.iterator)

            use_v256 = ((base_x & Int64(31)) == Int64(0)) and (
                (T <= Int32(1)) or ((stride_x_bytes & Int64(31)) == Int64(0))
            )
            m_idx_aligned16 = Int32(1) if ((base_m & Int64(15)) == Int64(0)) else Int32(0)
            if cutlass.const_expr(self.swizzled):
                pack_scale4 = Int32(1)
            else:
                pack_scale4 = (
                    Int32(1)
                    if (((G & Int32(3)) == Int32(0)) and ((base_s & Int64(3)) == Int64(0)))
                    else Int32(0)
                )

            m_ctas64 = (Int64(n_row_blocks) + Int64(_STAGE2_WARPS - 1)) // Int64(_STAGE2_WARPS)
            if m_ctas64 > Int64(_B300_NUM_SMS):
                m_ctas64 = Int64(_B300_NUM_SMS)

            if use_v256:
                tiles_per_row = (n_col_blocks + Int32(3)) // Int32(4)
                fdd_tpr = cute.fast_divmod_create_divisor_v2(tiles_per_row)
                total_work_tiles64 = Int64(T) * Int64(tiles_per_row)
                work_ctas64 = (total_work_tiles64 + Int64(_STAGE2_WARPS - 1)) // Int64(
                    _STAGE2_WARPS
                )
                need_ctas64 = work_ctas64 if work_ctas64 > m_ctas64 else m_ctas64
                grid_s2 = (
                    Int32(need_ctas64)
                    if need_ctas64 < Int64(_STAGE2_MAX_CTAS)
                    else Int32(_STAGE2_MAX_CTAS)
                )
                self._kernel_stage2_v256(
                    x,
                    out_x_fp8_u8,
                    out_x_sf_u8,
                    out_m_indices,
                    out_expert_offsets,
                    out_token_map,
                    out_num_padded,
                    stride_x_bytes,
                    stride_q_bytes,
                    K,
                    G,
                    n_col_blocks,
                    Int32(total_work_tiles64),
                    n_row_blocks,
                    pack_scale4,
                    m_idx_aligned16,
                    num_local_experts,
                    grid_s2,
                    fdd_tpr,
                ).launch(
                    grid=(grid_s2, 1, 1),
                    block=(_STAGE2_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                tiles_per_row = (n_col_blocks + Int32(1)) // Int32(2)
                fdd_tpr = cute.fast_divmod_create_divisor_v2(tiles_per_row)
                total_work_tiles64 = Int64(T) * Int64(tiles_per_row)
                work_ctas64 = (total_work_tiles64 + Int64(_STAGE2_WARPS - 1)) // Int64(
                    _STAGE2_WARPS
                )
                need_ctas64 = work_ctas64 if work_ctas64 > m_ctas64 else m_ctas64
                grid_s2 = (
                    Int32(need_ctas64)
                    if need_ctas64 < Int64(_STAGE2_MAX_CTAS)
                    else Int32(_STAGE2_MAX_CTAS)
                )
                self._kernel_stage2_v128(
                    x,
                    out_x_fp8_u8,
                    out_x_sf_u8,
                    out_m_indices,
                    out_expert_offsets,
                    out_token_map,
                    out_num_padded,
                    stride_x_bytes,
                    stride_q_bytes,
                    K,
                    G,
                    n_col_blocks,
                    Int32(total_work_tiles64),
                    n_row_blocks,
                    pack_scale4,
                    m_idx_aligned16,
                    num_local_experts,
                    grid_s2,
                    fdd_tpr,
                ).launch(
                    grid=(grid_s2, 1, 1),
                    block=(_STAGE2_THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    # -----------------------------------------------------------------------
    # Empty T == 0 helper kernel
    # -----------------------------------------------------------------------

    @cute.kernel
    def _kernel_zero_empty(
        self,
        out_m_indices: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_num_padded: cute.Tensor,
        M_max: Int32,
        num_local_experts: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        idx = bx * Int32(256) + tx
        if idx < M_max:
            out_m_indices[idx] = Int32(-1)
        if idx <= num_local_experts:
            out_expert_offsets[idx] = Int32(0)
        if idx == Int32(0):
            out_num_padded[0] = Int32(0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Stage 1 Path A: Single-CTA fast path (E_local <= 2048, T*K <= 2048)
    # -----------------------------------------------------------------------

    @cute.kernel
    def _kernel_stage1_single_cta(
        self,
        topk_ids: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        out_num_padded: cute.Tensor,
        total_slots: Int32,
        num_local_experts: Int32,
        expert_offset: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = _SmemAllocator()
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout((_SINGLE_CTA_MAX_EXPERTS,)), byte_alignment=16
        )
        s_cursors = smem.allocate_tensor(
            Int32, cute.make_layout((_SINGLE_CTA_MAX_EXPERTS,)), byte_alignment=16
        )
        s_warp_sums = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)

        tx, _, _ = cute.arch.thread_idx()
        lane = tx & Int32(31)
        wid = tx >> Int32(5)

        base_topk = ptr_to_i64(topk_ids.iterator)
        base_tmap = ptr_to_i64(out_token_map.iterator)

        # Step 1: Zero per-expert counts in SMEM
        e_init = tx
        while e_init < num_local_experts:
            s_counts[e_init] = Int32(0)
            e_init = e_init + Int32(_STAGE1_SINGLE_THREADS)
        cute.arch.sync_threads()

        # Step 2: Count local hits via direct SMEM atomics (register-cache first 2 slots/thread)
        e0 = Int32(-1)
        if tx < total_slots:
            raw0 = _load_i32_cached(base_topk + Int64(tx) * Int64(4))
            if raw0 >= expert_offset:
                loc0 = raw0 - expert_offset
                if loc0 < num_local_experts:
                    e0 = loc0
                    _ = cute.arch.atomic_add(s_counts.iterator + loc0, Int32(1))

        slot1 = tx + Int32(_STAGE1_SINGLE_THREADS)
        e1 = Int32(-1)
        if slot1 < total_slots:
            raw1 = _load_i32_cached(base_topk + Int64(slot1) * Int64(4))
            if raw1 >= expert_offset:
                loc1 = raw1 - expert_offset
                if loc1 < num_local_experts:
                    e1 = loc1
                    _ = cute.arch.atomic_add(s_counts.iterator + loc1, Int32(1))
        cute.arch.sync_threads()

        # Step 3: Cooperative exclusive prefix sum of align_up(counts[e], 128)
        running_total = Int32(0)
        chunk_base = Int32(0)
        while chunk_base < num_local_experts:
            e = chunk_base + tx
            cnt = s_counts[e] if e < num_local_experts else Int32(0)
            aligned = (cnt + Int32(127)) & Int32(-128)
            w_incl = _warp_inclusive_scan_i32(aligned, lane)
            if lane == Int32(31):
                s_warp_sums[wid] = w_incl
            cute.arch.sync_threads()

            if wid == Int32(0):
                ws = s_warp_sums[lane]
                ws_incl = _warp_inclusive_scan_i32(ws, lane)
                s_warp_sums[lane] = ws_incl
            cute.arch.sync_threads()

            warp_prefix = s_warp_sums[wid - Int32(1)] if wid > Int32(0) else Int32(0)
            excl = running_total + warp_prefix + (w_incl - aligned)
            if e < num_local_experts:
                s_cursors[e] = excl
                out_expert_offsets[e] = excl
            running_total = running_total + s_warp_sums[31]
            cute.arch.sync_threads()
            chunk_base = chunk_base + Int32(_STAGE1_SINGLE_THREADS)

        if tx == Int32(0):
            out_expert_offsets[num_local_experts] = running_total
            out_num_padded[0] = running_total
        cute.arch.sync_threads()

        # Step 4: Scatter out_token_map straight from cached e0/e1 (zero reload of topk_ids!)
        if tx < total_slots:
            dst0 = (
                cute.arch.atomic_add(s_cursors.iterator + e0, Int32(1))
                if e0 >= Int32(0)
                else Int32(-1)
            )
            _store_i32(base_tmap + Int64(tx) * Int64(4), dst0)
        if slot1 < total_slots:
            dst1 = (
                cute.arch.atomic_add(s_cursors.iterator + e1, Int32(1))
                if e1 >= Int32(0)
                else Int32(-1)
            )
            _store_i32(base_tmap + Int64(slot1) * Int64(4), dst1)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Stage 1 Path B: Partitioned Zero-Global-Atomic 3-Kernel Path (E <= 2048)
    # -----------------------------------------------------------------------

    @cute.kernel
    def _kernel_stage1_part_count(
        self,
        topk_ids: cute.Tensor,
        ws_part_counts: cute.Tensor,
        total_slots: Int32,
        slots_per_part: Int32,
        num_local_experts: Int32,
        expert_offset: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = _SmemAllocator()
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout((_SINGLE_CTA_MAX_EXPERTS,)), byte_alignment=16
        )

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_topk = ptr_to_i64(topk_ids.iterator)
        base_parts = ptr_to_i64(ws_part_counts.iterator)

        e_init = tx
        while e_init < num_local_experts:
            s_counts[e_init] = Int32(0)
            e_init = e_init + Int32(_STAGE1_PART_THREADS)
        cute.arch.sync_threads()

        s_start = bx * slots_per_part
        s_end = s_start + slots_per_part
        if s_end > total_slots:
            s_end = total_slots

        slot = s_start + tx
        while slot < s_end:
            raw_id = _load_i32_cached(base_topk + Int64(slot) * Int64(4))
            if raw_id >= expert_offset:
                loc = raw_id - expert_offset
                if loc < num_local_experts:
                    _ = cute.arch.atomic_add(s_counts.iterator + loc, Int32(1))
            slot = slot + Int32(_STAGE1_PART_THREADS)
        cute.arch.sync_threads()

        row_base = base_parts + Int64(bx) * Int64(num_local_experts) * Int64(4)
        e_out = tx
        while e_out < num_local_experts:
            _store_i32(row_base + Int64(e_out) * Int64(4), s_counts[e_out])
            e_out = e_out + Int32(_STAGE1_PART_THREADS)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage1_part_scan(
        self,
        ws_part_counts: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_num_padded: cute.Tensor,
        num_local_experts: Int32,
        num_parts: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = _SmemAllocator()
        s_warp_sums = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)

        tx, _, _ = cute.arch.thread_idx()
        lane = tx & Int32(31)
        wid = tx >> Int32(5)
        base_parts = ptr_to_i64(ws_part_counts.iterator)
        e_stride_bytes = Int64(num_local_experts) * Int64(4)

        running_total = Int32(0)
        chunk_base = Int32(0)
        while chunk_base < num_local_experts:
            e = chunk_base + tx
            cnt = Int32(0)
            if e < num_local_experts:
                ptr_p = base_parts + Int64(e) * Int64(4)
                p = Int32(0)
                while p < num_parts:
                    c = _load_i32_cached(ptr_p)
                    _store_i32(ptr_p, cnt)
                    cnt = cnt + c
                    ptr_p = ptr_p + e_stride_bytes
                    p = p + Int32(1)

            aligned = (cnt + Int32(127)) & Int32(-128)
            w_incl = _warp_inclusive_scan_i32(aligned, lane)
            if lane == Int32(31):
                s_warp_sums[wid] = w_incl
            cute.arch.sync_threads()

            if wid == Int32(0):
                ws = s_warp_sums[lane]
                ws_incl = _warp_inclusive_scan_i32(ws, lane)
                s_warp_sums[lane] = ws_incl
            cute.arch.sync_threads()

            warp_prefix = s_warp_sums[wid - Int32(1)] if wid > Int32(0) else Int32(0)
            excl = running_total + warp_prefix + (w_incl - aligned)
            if e < num_local_experts:
                out_expert_offsets[e] = excl
            running_total = running_total + s_warp_sums[31]
            cute.arch.sync_threads()
            chunk_base = chunk_base + Int32(_STAGE1_SINGLE_THREADS)

        if tx == Int32(0):
            out_expert_offsets[num_local_experts] = running_total
            out_num_padded[0] = running_total

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage1_part_scatter(
        self,
        topk_ids: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        ws_part_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        total_slots: Int32,
        slots_per_part: Int32,
        num_local_experts: Int32,
        expert_offset: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = _SmemAllocator()
        s_cursors = smem.allocate_tensor(
            Int32, cute.make_layout((_SINGLE_CTA_MAX_EXPERTS,)), byte_alignment=16
        )

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_topk = ptr_to_i64(topk_ids.iterator)
        base_off = ptr_to_i64(out_expert_offsets.iterator)
        base_parts = ptr_to_i64(ws_part_offsets.iterator)
        base_tmap = ptr_to_i64(out_token_map.iterator)

        row_base = base_parts + Int64(bx) * Int64(num_local_experts) * Int64(4)
        e_ld = tx
        while e_ld < num_local_experts:
            off_e = _load_i32_cached(base_off + Int64(e_ld) * Int64(4))
            part_e = _load_i32_cached(row_base + Int64(e_ld) * Int64(4))
            s_cursors[e_ld] = off_e + part_e
            e_ld = e_ld + Int32(_STAGE1_PART_THREADS)
        cute.arch.sync_threads()

        s_start = bx * slots_per_part
        s_end = s_start + slots_per_part
        if s_end > total_slots:
            s_end = total_slots

        slot = s_start + tx
        while slot < s_end:
            raw_id = _load_i32_cached(base_topk + Int64(slot) * Int64(4))
            dst = Int32(-1)
            if raw_id >= expert_offset:
                loc = raw_id - expert_offset
                if loc < num_local_experts:
                    dst = cute.arch.atomic_add(s_cursors.iterator + loc, Int32(1))
            _store_i32(base_tmap + Int64(slot) * Int64(4), dst)
            slot = slot + Int32(_STAGE1_PART_THREADS)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Stage 1 Path C: General Multi-CTA path (E_local > 2048)
    # -----------------------------------------------------------------------

    @cute.kernel
    def _kernel_stage1_multi_zero(
        self,
        ws_expert_counts: cute.Tensor,
        num_local_experts: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        idx = bx * Int32(_STAGE1_MULTI_THREADS) + tx
        if idx < num_local_experts:
            ws_expert_counts[idx] = Int32(0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage1_multi_count(
        self,
        topk_ids: cute.Tensor,
        ws_expert_counts: cute.Tensor,
        total_slots: Int32,
        num_local_experts: Int32,
        expert_offset: Int32,
        grid_x: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_topk = ptr_to_i64(topk_ids.iterator)

        slot_base = bx * Int32(_STAGE1_MULTI_THREADS)
        step = grid_x * Int32(_STAGE1_MULTI_THREADS)
        while slot_base < total_slots:
            slot = slot_base + tx
            if slot < total_slots:
                raw_id = _load_i32_cached(base_topk + Int64(slot) * Int64(4))
                if raw_id >= expert_offset:
                    loc = raw_id - expert_offset
                    if loc < num_local_experts:
                        _ = cute.arch.atomic_add(ws_expert_counts.iterator + loc, Int32(1))
            slot_base = slot_base + step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage1_multi_scan(
        self,
        ws_expert_counts: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        ws_expert_cursors: cute.Tensor,
        out_num_padded: cute.Tensor,
        num_local_experts: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = _SmemAllocator()
        s_warp_sums = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)

        tx, _, _ = cute.arch.thread_idx()
        lane = tx & Int32(31)
        wid = tx >> Int32(5)

        running_total = Int32(0)
        chunk_base = Int32(0)
        while chunk_base < num_local_experts:
            e = chunk_base + tx
            cnt = ws_expert_counts[e] if e < num_local_experts else Int32(0)
            aligned = (cnt + Int32(127)) & Int32(-128)
            w_incl = _warp_inclusive_scan_i32(aligned, lane)
            if lane == Int32(31):
                s_warp_sums[wid] = w_incl
            cute.arch.sync_threads()

            if wid == Int32(0):
                ws = s_warp_sums[lane]
                ws_incl = _warp_inclusive_scan_i32(ws, lane)
                s_warp_sums[lane] = ws_incl
            cute.arch.sync_threads()

            warp_prefix = s_warp_sums[wid - Int32(1)] if wid > Int32(0) else Int32(0)
            excl = running_total + warp_prefix + (w_incl - aligned)
            if e < num_local_experts:
                out_expert_offsets[e] = excl
                ws_expert_cursors[e] = excl
            running_total = running_total + s_warp_sums[31]
            cute.arch.sync_threads()
            chunk_base = chunk_base + Int32(_STAGE1_SINGLE_THREADS)

        if tx == Int32(0):
            out_expert_offsets[num_local_experts] = running_total
            out_num_padded[0] = running_total

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage1_multi_scatter(
        self,
        topk_ids: cute.Tensor,
        ws_expert_cursors: cute.Tensor,
        out_token_map: cute.Tensor,
        total_slots: Int32,
        num_local_experts: Int32,
        expert_offset: Int32,
        grid_x: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()

        base_topk = ptr_to_i64(topk_ids.iterator)
        base_tmap = ptr_to_i64(out_token_map.iterator)

        slot_base = bx * Int32(_STAGE1_MULTI_THREADS)
        step = grid_x * Int32(_STAGE1_MULTI_THREADS)
        while slot_base < total_slots:
            slot = slot_base + tx
            if slot < total_slots:
                raw_id = _load_i32_cached(base_topk + Int64(slot) * Int64(4))
                dst = Int32(-1)
                if raw_id >= expert_offset:
                    loc = raw_id - expert_offset
                    if loc < num_local_experts:
                        dst = cute.arch.atomic_add(ws_expert_cursors.iterator + loc, Int32(1))
                _store_i32(base_tmap + Int64(slot) * Int64(4), dst)
            slot_base = slot_base + step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    # -----------------------------------------------------------------------
    # Stage 2: Coalesced m_indices + Token-Major Quantize-Once / Scatter-K
    # -----------------------------------------------------------------------

    @cute.jit
    def _stage2_body(
        self,
        x: cute.Tensor,
        out_x_fp8_u8: cute.Tensor,
        out_x_sf_u8: cute.Tensor,
        out_m_indices: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        out_num_padded: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        K: Int32,
        G: Int32,
        n_col_blocks: Int32,
        total_work_tiles: Int32,
        n_row_blocks: Int32,
        pack_scale4: Int32,
        m_idx_aligned16: Int32,
        num_local_experts: Int32,
        grid_x: Int32,
        fdd_tpr: cute.FastDivmodDivisorV2,
        wide256: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        wid = tx >> Int32(5)
        lane = tx & Int32(31)
        m_actual = _load_i32_cached(ptr_to_i64(out_num_padded.iterator))

        # Coalesced 128-row m_indices fill across all [0, M_max) blocks (active -> e, tail -> -1).
        g_wid = bx * Int32(_STAGE2_WARPS) + wid
        total_warps = grid_x * Int32(_STAGE2_WARPS)
        base_m = ptr_to_i64(out_m_indices.iterator)
        rb = g_wid
        while rb < n_row_blocks:
            r0 = rb << Int32(7)
            m_val = Int32(-1)
            if r0 < m_actual:
                if lane == Int32(0):
                    m_val = _find_expert_for_row(out_expert_offsets, num_local_experts, r0)
                m_val = _shfl_idx_i32(m_val, Int32(0))
            m_base = base_m + Int64(r0) * Int64(4)
            if m_idx_aligned16 != Int32(0):
                _store_i32x4_splat(m_base + Int64(lane) * Int64(16), m_val)
            else:
                _store_i32(m_base + Int64(lane) * Int64(4), m_val)
                _store_i32(m_base + Int64(lane + Int32(32)) * Int64(4), m_val)
                _store_i32(m_base + Int64(lane + Int32(64)) * Int64(4), m_val)
                _store_i32(m_base + Int64(lane + Int32(96)) * Int64(4), m_val)
            rb = rb + total_warps

        # Token-major quantize-once, scatter-only-valid-slots (zero padding-row traffic).
        if m_actual > Int32(0):
            tpg: cutlass.Constexpr[int] = 2 if wide256 else 4
            elems_per_thread: cutlass.Constexpr[int] = 16 if wide256 else 8
            tile_chunk_shift: cutlass.Constexpr[int] = 2 if wide256 else 1
            chunk_in_warp_shift: cutlass.Constexpr[int] = 3 if wide256 else 4
            group_in_chunk_shift: cutlass.Constexpr[int] = 1 if wide256 else 2
            tpg_mask: cutlass.Constexpr[int] = tpg - 1
            chunk_lane_mask: cutlass.Constexpr[int] = tpg * 4 - 1

            chunk_in_warp = lane >> Int32(chunk_in_warp_shift)
            group_in_chunk = (lane >> Int32(group_in_chunk_shift)) & Int32(3)
            lane_in_group = lane & Int32(tpg_mask)
            is_chunk_leader = (lane & Int32(chunk_lane_mask)) == Int32(0)

            base_x = ptr_to_i64(x.iterator)
            base_q = ptr_to_i64(out_x_fp8_u8.iterator)
            base_s = ptr_to_i64(out_x_sf_u8.iterator)
            base_tmap = ptr_to_i64(out_token_map.iterator)
            g_i64 = Int64(G)
            ncol_512 = Int64(n_col_blocks) << Int64(9)
            k_stride_bytes = Int64(K) * Int64(4)

            tid = g_wid
            while tid < total_work_tiles:
                tok, tile_c = divmod(tid, fdd_tpr)
                tmap_row_base = base_tmap + Int64(tok) * k_stride_bytes

                # Scan out_token_map[tok, :] in 32-slot warp chunks until first local hit.
                k_base = Int32(0)
                cur_mask = Uint32(0)
                dst_lane = Int32(-1)
                while k_base < K and cur_mask == Uint32(0):
                    k_idx = k_base + lane
                    dst_lane = (
                        _load_i32_cached(tmap_row_base + Int64(k_idx) * Int64(4))
                        if k_idx < K
                        else Int32(-1)
                    )
                    cur_mask = _ballot_nonneg(dst_lane)
                    if cur_mask == Uint32(0):
                        k_base = k_base + Int32(32)

                if cur_mask != Uint32(0):
                    gb = (tile_c << Int32(tile_chunk_shift)) + chunk_in_warp
                    chunk_valid = gb < n_col_blocks
                    g = (gb << Int32(2)) + group_in_chunk
                    g_valid = g < G
                    elem_off = Int64(g * Int32(32) + lane_in_group * Int32(elems_per_thread))
                    x_ptr = base_x + Int64(tok) * stride_x_bytes + (elem_off << Int64(1))
                    base_q_col = base_q + elem_off

                    # Load x[tok, tile_c] ONCE and compute bit-exact OCP MXFP8 ONCE in registers.
                    q0, q1, q2, q3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if cutlass.const_expr(wide256):
                        w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        w4, w5, w6, w7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        local_max = Float32(0.0)
                        if g_valid:
                            w0, w1, w2, w3, w4, w5, w6, w7 = _load_u32x8_cached(x_ptr)
                            m0 = _absmax_bf16x8_u32x4((w0, w1, w2, w3))
                            m1 = _absmax_bf16x8_u32x4((w4, w5, w6, w7))
                            local_max = _max_f32(m0, m1)
                        amax = _warp_reduce_max(local_max, 2)
                        sf, inv_scale = _compute_mxfp8_scale(amax)
                        if g_valid:
                            q0, q1, q2, q3 = _scale_quant_bf16x16_u32x8(
                                (w0, w1, w2, w3, w4, w5, w6, w7), inv_scale
                            )
                    else:
                        v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        local_max = Float32(0.0)
                        if g_valid:
                            v0, v1, v2, v3, v4, v5, v6, v7 = _load_bf16x8_cached(x_ptr)
                            local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
                        amax = _warp_reduce_max(local_max, 4)
                        sf, inv_scale = _compute_mxfp8_scale(amax)
                        if g_valid:
                            q0, q1 = _scale_quant_e4m3x8(
                                (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale
                            )

                    packed4 = Uint32(0)
                    base_s_gb = base_s + (Int64(gb) << Int64(9))
                    base_s_col = base_s + Int64(gb << Int32(2))
                    base_s_g = base_s + Int64(g)
                    if cutlass.const_expr(self.swizzled):
                        sf_i = Int32(sf)
                        sf1 = cute.arch.shuffle_sync_bfly(sf_i, tpg)
                        pair = sf_i | (sf1 << Int32(8))
                        pair_hi = cute.arch.shuffle_sync_bfly(pair, tpg * 2)
                        packed4 = Uint32(pair | (pair_hi << Int32(16)))
                    else:
                        if pack_scale4 != Int32(0):
                            sf_i = Int32(sf)
                            sf1 = cute.arch.shuffle_sync_bfly(sf_i, tpg)
                            pair = sf_i | (sf1 << Int32(8))
                            pair_hi = cute.arch.shuffle_sync_bfly(pair, tpg * 2)
                            packed4 = Uint32(pair | (pair_hi << Int32(16)))

                    # Scatter pre-quantized FP8 + scales to all valid local dst rows.
                    while k_base < K:
                        mask = cur_mask
                        while mask != Uint32(0):
                            k_lane = _ctz_u32(mask)
                            mask = mask & (mask - Uint32(1))
                            dst = _shfl_idx_i32(dst_lane, k_lane)
                            dst64 = Int64(dst)
                            if g_valid:
                                q_ptr = base_q_col + dst64 * stride_q_bytes
                                if cutlass.const_expr(wide256):
                                    _store_u32x4(q_ptr, q0, q1, q2, q3)
                                else:
                                    _store_u32x2(q_ptr, q0, q1)
                            if cutlass.const_expr(self.swizzled):
                                if chunk_valid and is_chunk_leader:
                                    in_tile = (
                                        ((dst64 & Int64(31)) << Int64(4))
                                        + (((dst64 & Int64(127)) >> Int64(5)) << Int64(2))
                                    )
                                    _store_u32(
                                        base_s_gb + (dst64 >> Int64(7)) * ncol_512 + in_tile,
                                        packed4,
                                    )
                            else:
                                if pack_scale4 != Int32(0):
                                    if chunk_valid and is_chunk_leader:
                                        _store_u32(base_s_col + dst64 * g_i64, packed4)
                                else:
                                    if g_valid and (lane_in_group == Int32(0)):
                                        _store_u8(base_s_g + dst64 * g_i64, sf)
                        k_base = k_base + Int32(32)
                        if k_base < K:
                            k_idx = k_base + lane
                            dst_lane = (
                                _load_i32_cached(tmap_row_base + Int64(k_idx) * Int64(4))
                                if k_idx < K
                                else Int32(-1)
                            )
                            cur_mask = _ballot_nonneg(dst_lane)

                tid = tid + total_warps

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_stage2_v256(
        self,
        x: cute.Tensor,
        out_x_fp8_u8: cute.Tensor,
        out_x_sf_u8: cute.Tensor,
        out_m_indices: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        out_num_padded: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        K: Int32,
        G: Int32,
        n_col_blocks: Int32,
        total_work_tiles: Int32,
        n_row_blocks: Int32,
        pack_scale4: Int32,
        m_idx_aligned16: Int32,
        num_local_experts: Int32,
        grid_x: Int32,
        fdd_tpr: cute.FastDivmodDivisorV2,
    ):
        self._stage2_body(
            x,
            out_x_fp8_u8,
            out_x_sf_u8,
            out_m_indices,
            out_expert_offsets,
            out_token_map,
            out_num_padded,
            stride_x_bytes,
            stride_q_bytes,
            K,
            G,
            n_col_blocks,
            total_work_tiles,
            n_row_blocks,
            pack_scale4,
            m_idx_aligned16,
            num_local_experts,
            grid_x,
            fdd_tpr,
            True,
        )

    @cute.kernel
    def _kernel_stage2_v128(
        self,
        x: cute.Tensor,
        out_x_fp8_u8: cute.Tensor,
        out_x_sf_u8: cute.Tensor,
        out_m_indices: cute.Tensor,
        out_expert_offsets: cute.Tensor,
        out_token_map: cute.Tensor,
        out_num_padded: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        K: Int32,
        G: Int32,
        n_col_blocks: Int32,
        total_work_tiles: Int32,
        n_row_blocks: Int32,
        pack_scale4: Int32,
        m_idx_aligned16: Int32,
        num_local_experts: Int32,
        grid_x: Int32,
        fdd_tpr: cute.FastDivmodDivisorV2,
    ):
        self._stage2_body(
            x,
            out_x_fp8_u8,
            out_x_sf_u8,
            out_m_indices,
            out_expert_offsets,
            out_token_map,
            out_num_padded,
            stride_x_bytes,
            stride_q_bytes,
            K,
            G,
            n_col_blocks,
            total_work_tiles,
            n_row_blocks,
            pack_scale4,
            m_idx_aligned16,
            num_local_experts,
            grid_x,
            fdd_tpr,
            False,
        )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_moe_align_permute_mxfp8_sm100(
    arch_tag: str,
    *,
    swizzled: bool = True,
    use_pdl: bool = True,
) -> Any:
    """Compile MoeAlignPermuteMxfp8Sm100 with TVM-FFI ABI and dynamic SymInt."""
    num_tokens = cute.sym_int32()
    hidden = cute.sym_int32(divisibility=32)
    stride_x = cute.sym_int64()
    top_k = cute.sym_int32()
    m_max = cute.sym_int32(divisibility=128)
    num_offsets = cute.sym_int32()
    num_experts_ws = cute.sym_int32()

    fake_x = make_fake_tensor(
        BFloat16, (num_tokens, hidden), stride=(stride_x, 1), assumed_align=16
    )
    fake_topk_ids = make_fake_compact_tensor(
        Int32, (num_tokens, top_k), stride_order=(1, 0), assumed_align=4
    )
    fake_out_fp8 = make_fake_compact_tensor(
        Uint8, (m_max, hidden), stride_order=(1, 0), assumed_align=16
    )
    if swizzled:
        n_sf_bytes = cute.sym_int64()
        fake_out_sf = make_fake_compact_tensor(Uint8, (n_sf_bytes,), assumed_align=16)
    else:
        num_groups = cute.sym_int32()
        fake_out_sf = make_fake_compact_tensor(
            Uint8, (m_max, num_groups), stride_order=(1, 0), assumed_align=1
        )
    fake_out_m_indices = make_fake_compact_tensor(Int32, (m_max,), assumed_align=4)
    fake_out_offsets = make_fake_compact_tensor(Int32, (num_offsets,), assumed_align=4)
    fake_out_tmap = make_fake_compact_tensor(
        Int32, (num_tokens, top_k), stride_order=(1, 0), assumed_align=4
    )
    fake_out_num_padded = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
    fake_ws_src = make_fake_compact_tensor(Int32, (m_max,), assumed_align=4)
    fake_ws_counts = make_fake_compact_tensor(Int32, (num_experts_ws,), assumed_align=4)
    fake_ws_cursors = make_fake_compact_tensor(Int32, (num_experts_ws,), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        MoeAlignPermuteMxfp8Sm100(swizzled=swizzled, use_pdl=use_pdl),
        fake_x,
        fake_topk_ids,
        fake_out_fp8,
        fake_out_sf,
        fake_out_m_indices,
        fake_out_offsets,
        fake_out_tmap,
        fake_out_num_padded,
        fake_ws_src,
        fake_ws_counts,
        fake_ws_cursors,
        Int32(128),
        Int32(0),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_moe_permute_aot_specs() -> list[CuteAotSpec]:
    """Return both `moe_align_permute_mxfp8` AOT specs (`swizzled=False`, `swizzled=True`)."""
    specs: list[CuteAotSpec] = []
    for swizzled in (False, True):
        layout_desc = (
            "swizzled 128x4 (SWIZZLE_32_4_4, 1D uint8 scale buffer)"
            if swizzled
            else "linear 2D [M_max, H//32] uint8 scale buffer"
        )
        specs.append(
            CuteAotSpec(
                op_name="moe_align_permute_mxfp8",
                static_key=canonicalize_key(swizzled=swizzled),
                compile_fn=lambda arch, sw=swizzled: compile_moe_align_permute_mxfp8_sm100(
                    arch, swizzled=sw, use_pdl=True
                ),
                description=(
                    f"Contiguous 128-row-aligned MoE token-major permute + bit-exact OCP MXFP8 "
                    f"(BF16 -> E4M3FN+UE8M0), {layout_desc}, TP/EP, zero-memset, PDL-chained, CUDA Graph safe"
                ),
            )
        )
    return specs
