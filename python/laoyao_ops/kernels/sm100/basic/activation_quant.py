"""Blackwell SM100/SM103 CuTe DSL kernels for fused activation + UE8M0 FP8 quantization.

Implements AOT-compilable TVM-FFI fused kernels targeting NVIDIA Blackwell (SM100/SM103):
  1. SiTU-GLU (`situ_and_mul_mxfp8_quant`):
       gate_out = beta * tanh(gate / beta) * sigmoid(gate)
       up_out   = linear_beta * tanh(up / linear_beta)   (if has_linear_beta else up)
       y_f32    = gate_out * up_out
       (out_q, out_scale) = ue8m0_fp8_quant(y_f32, group_size, scale_layout)
  2. SwiGLU (`silu_and_mul_mxfp8_quant`):
       y_f32    = gate * sigmoid(gate) * up
       (out_q, out_scale) = ue8m0_fp8_quant(y_f32, group_size, scale_layout)

All kernels perform activation and FP8 quantization directly from FP32 registers in a
SINGLE HBM pass with zero intermediate BF16 materialization and zero shared memory:
  - Native Blackwell SFU PTX (`tanh.approx.f32`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`)
    matching `activation.py` bit-for-bit.
  - Exact bit-level UE8M0 scale factor (positive rounding with FP32 subnormals) and exact
    `inv_scale = 2^(127 - sf)` (including `sf=0 -> 2^127` and `sf=254 -> 2^-127`), packed via
    native `cvt.rn.satfinite.e4m3x2.f32`.
  - Adaptive 128-bit (`v8`) and 256-bit (`v16`) streaming loads (`L2::evict_first` + `L2::256B`)
    and coalesced 64-bit / 128-bit FP8 stores, zero-SMEM butterfly reductions, and PDL.
  - Supports `group_size in (32, 128)`, `scale_layout in ("linear", "swizzle_32_4_4",
    "deepgemm_packed")`, dense execution, `num_valid_rows` persistent early-exit, and
    `m_indices` O(1) negative-row skip (all 100% CUDA Graph compatible).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    load_bf16x8_evict_first,
    ptr_to_i64,
)
from laoyao_ops.kernels.sm100.basic.quant import _load_u32x8_evict_first

_VALID_ROWS_MAX_CTAS = 4736


# ---------------------------------------------------------------------------
# Blackwell SM100/SM103 SFU activation & UE8M0 FP8 inline-PTX primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def _situ_f32_with_linear_beta(
    g: Float32,
    u: Float32,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """SiTU-GLU element in FP32 using 3 native SM100 MUFU tanh.approx ops (sigmoid = 0.5 + 0.5*tanh(0.5*g))."""
    code = (
        "{ .reg .f32 tg, tu, sg, z; "
        "mul.rn.f32 tg, $1, $4; tanh.approx.f32 tg, tg; "
        "mul.rn.f32 tu, $2, $6; tanh.approx.f32 tu, tu; "
        "mul.rn.f32 sg, $1, 0f3f000000; tanh.approx.f32 sg, sg; "
        "fma.rn.f32 sg, sg, 0f3f000000, 0f3f000000; "
        "mul.rn.f32 z, $3, tg; mul.rn.f32 z, z, sg; "
        "mul.rn.f32 tu, $5, tu; mul.rn.f32 $0, z, tu; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [x.ir_value(loc=loc, ip=ip) for x in (g, u, beta, inv_beta, linear_beta, inv_linear_beta)],
        code,
        "=f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _situ_f32_no_linear_beta(
    g: Float32,
    u: Float32,
    beta: Float32,
    inv_beta: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """SiTU-GLU element in FP32 without up softcap using 2 native MUFU tanh.approx ops."""
    code = (
        "{ .reg .f32 tg, sg, z; "
        "mul.rn.f32 tg, $1, $4; tanh.approx.f32 tg, tg; "
        "mul.rn.f32 sg, $1, 0f3f000000; tanh.approx.f32 sg, sg; "
        "fma.rn.f32 sg, sg, 0f3f000000, 0f3f000000; "
        "mul.rn.f32 z, $3, tg; mul.rn.f32 z, z, sg; "
        "mul.rn.f32 $0, z, $2; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [x.ir_value(loc=loc, ip=ip) for x in (g, u, beta, inv_beta)],
        code,
        "=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _silu_f32(g: Float32, u: Float32, *, loc=None, ip=None) -> Float32:
    """SwiGLU element in FP32 using 1 native MUFU tanh.approx op: g * (0.5 + 0.5*tanh(0.5*g)) * u."""
    code = (
        "{ .reg .f32 sg, z; "
        "mul.rn.f32 sg, $1, 0f3f000000; tanh.approx.f32 sg, sg; "
        "fma.rn.f32 sg, sg, 0f3f000000, 0f3f000000; "
        "mul.rn.f32 z, $1, sg; mul.rn.f32 $0, z, $2; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [g.ir_value(loc=loc, ip=ip), u.ir_value(loc=loc, ip=ip)],
        code,
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _warp_any_i32(pred_i32: Int32, *, loc=None, ip=None) -> Int32:
    """Return 1 if any lane in the warp has pred_i32 != 0, else 0."""
    code = "{ .reg .pred p, q; setp.ne.s32 p, $1, 0; vote.sync.any.pred q, p, 0xffffffff; selp.s32 $0, 1, 0, q; }"
    val = llvm.inline_asm(
        Int32.mlir_type,
        [pred_i32.ir_value(loc=loc, ip=ip)],
        code,
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """NaN-safe IEEE-754 maxNum (`max.f32`)."""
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
    """Balanced binary tree NaN-safe max(|v_0|, ..., |v_7|) via `abs.f32` + `max.f32`."""
    code = (
        "{ .reg .f32 a<8>, m<4>; "
        "abs.f32 a0, $1; abs.f32 a1, $2; max.f32 m0, a0, a1; "
        "abs.f32 a2, $3; abs.f32 a3, $4; max.f32 m1, a2, a3; "
        "abs.f32 a4, $5; abs.f32 a5, $6; max.f32 m2, a4, a5; "
        "abs.f32 a6, $7; abs.f32 a7, $8; max.f32 m3, a6, a7; "
        "max.f32 m0, m0, m1; "
        "max.f32 m2, m2, m3; "
        "max.f32 $0, m0, m2; }"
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
def _ue8m0_from_amax(amax: Float32, *, loc=None, ip=None) -> tuple[Uint32, Float32]:
    """Compute exact OCP MXFP8 UE8M0 scale byte `sf` and exact `inv_scale = 2^(127 - sf)`."""
    code = (
        "{ .reg .f32 norm; "
        ".reg .u32 bits, expo, mant, bump, sf_tmp, sf_out, inv_bits; "
        ".reg .pred p_pos, p_mant_nz, p_gt_sub, p_bump, p_sf254; "
        "mul.rn.f32 norm, $2, 0f3b124925; "
        "mov.b32 bits, norm; "
        "shr.u32 expo, bits, 23; "
        "and.b32 expo, expo, 0xff; "
        "and.b32 mant, bits, 0x7fffff; "
        "setp.gt.f32 p_pos, norm, 0f00000000; "
        "setp.ne.u32 p_mant_nz, mant, 0; "
        "setp.gt.u32 p_gt_sub, bits, 0x00400000; "
        "and.pred p_bump, p_mant_nz, p_gt_sub; "
        "selp.u32 bump, 1, 0, p_bump; "
        "add.u32 sf_tmp, expo, bump; "
        "min.u32 sf_tmp, sf_tmp, 254; "
        "selp.u32 sf_out, sf_tmp, 0, p_pos; "
        "sub.u32 inv_bits, 254, sf_out; "
        "shl.b32 inv_bits, inv_bits, 23; "
        "setp.eq.u32 p_sf254, sf_out, 254; "
        "selp.u32 inv_bits, 0x00400000, inv_bits, p_sf254; "
        "mov.u32 $0, sf_out; "
        "mov.b32 $1, inv_bits; }"
    )
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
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
def _quant_store_e4m3x8(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 8 x fp32 (non-FTZ), pack via cvt.rn.satfinite.e4m3x2.f32, emit 64-bit global store."""
    code = (
        "{ .reg .f32 s<8>; .reg .b16 p<4>; .reg .b32 w0, w1; "
        "mul.rn.f32 s0, $1, $9; mul.rn.f32 s1, $2, $9; "
        "mul.rn.f32 s2, $3, $9; mul.rn.f32 s3, $4, $9; "
        "mul.rn.f32 s4, $5, $9; mul.rn.f32 s5, $6, $9; "
        "mul.rn.f32 s6, $7, $9; mul.rn.f32 s7, $8, $9; "
        "cvt.rn.satfinite.e4m3x2.f32 p0, s1, s0; "
        "cvt.rn.satfinite.e4m3x2.f32 p1, s3, s2; "
        "cvt.rn.satfinite.e4m3x2.f32 p2, s5, s4; "
        "cvt.rn.satfinite.e4m3x2.f32 p3, s7, s6; "
        "mov.b32 w0, {p0, p1}; "
        "mov.b32 w1, {p2, p3}; "
        "st.global.v2.b32 [$0], {w0, w1}; }"
    )
    operands = (
        [ptr_addr.ir_value(loc=loc, ip=ip)]
        + [v.ir_value(loc=loc, ip=ip) for v in vals]
        + [inv_scale.ir_value(loc=loc, ip=ip)]
    )
    llvm.inline_asm(
        None,
        operands,
        code,
        "l,f,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _quant_store_e4m3x16(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 16 x fp32 (non-FTZ), pack via cvt.rn.satfinite.e4m3x2.f32, emit 128-bit global store."""
    code = (
        "{ .reg .f32 s<16>; .reg .b16 p<8>; .reg .b32 w<4>; "
        "mul.rn.f32 s0, $1, $17; mul.rn.f32 s1, $2, $17; "
        "mul.rn.f32 s2, $3, $17; mul.rn.f32 s3, $4, $17; "
        "mul.rn.f32 s4, $5, $17; mul.rn.f32 s5, $6, $17; "
        "mul.rn.f32 s6, $7, $17; mul.rn.f32 s7, $8, $17; "
        "mul.rn.f32 s8, $9, $17; mul.rn.f32 s9, $10, $17; "
        "mul.rn.f32 s10, $11, $17; mul.rn.f32 s11, $12, $17; "
        "mul.rn.f32 s12, $13, $17; mul.rn.f32 s13, $14, $17; "
        "mul.rn.f32 s14, $15, $17; mul.rn.f32 s15, $16, $17; "
        "cvt.rn.satfinite.e4m3x2.f32 p0, s1, s0; "
        "cvt.rn.satfinite.e4m3x2.f32 p1, s3, s2; "
        "cvt.rn.satfinite.e4m3x2.f32 p2, s5, s4; "
        "cvt.rn.satfinite.e4m3x2.f32 p3, s7, s6; "
        "cvt.rn.satfinite.e4m3x2.f32 p4, s9, s8; "
        "cvt.rn.satfinite.e4m3x2.f32 p5, s11, s10; "
        "cvt.rn.satfinite.e4m3x2.f32 p6, s13, s12; "
        "cvt.rn.satfinite.e4m3x2.f32 p7, s15, s14; "
        "mov.b32 w0, {p0, p1}; "
        "mov.b32 w1, {p2, p3}; "
        "mov.b32 w2, {p4, p5}; "
        "mov.b32 w3, {p6, p7}; "
        "st.global.v4.b32 [$0], {w0, w1, w2, w3}; }"
    )
    operands = (
        [ptr_addr.ir_value(loc=loc, ip=ip)]
        + [v.ir_value(loc=loc, ip=ip) for v in vals]
        + [inv_scale.ir_value(loc=loc, ip=ip)]
    )
    llvm.inline_asm(
        None,
        operands,
        code,
        "l," + ",".join(["f"] * 17) + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u8_addr(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Store low 8 bits of Uint32 to a 64-bit global byte address."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_i32_coherent(ptr_addr: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent L2-cached 32-bit global load (no `.nc`; safe on PDL-produced device scalars)."""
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
def _store_u32_addr(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Store 32-bit word to a 4-byte aligned 64-bit global byte address."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Shared activation, reduction, scale-store & swizzled row-padding helpers
# ---------------------------------------------------------------------------


@cute.jit
def _warp_reduce_max_w(val: Float32, width: cutlass.Constexpr[int]) -> Float32:
    """Butterfly shuffle NaN-safe max across `width` lanes (power of 2 in {2, 4, 8, 16})."""
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        val = _max_f32(val, cute.arch.shuffle_sync_bfly(val, 1 << shift))
    return val


def _eval_act_elem(
    g: Float32,
    u: Float32,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    act_mode: str,
) -> Float32:
    if act_mode == "situ_lb":
        return _situ_f32_with_linear_beta(g, u, beta, inv_beta, linear_beta, inv_linear_beta)
    if act_mode == "situ_nolb":
        return _situ_f32_no_linear_beta(g, u, beta, inv_beta)
    return _silu_f32(g, u)


@dsl_user_op
def _unpack_bf16x2_pair(
    gw: Uint32, uw: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    """Unpack one packed bf16x2 gate word and one up word -> (g0, g1, u0, u1) in FP32."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [Uint32(gw).ir_value(loc=loc, ip=ip), Uint32(uw).ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $4, 16; and.b32 $1, $4, 0xffff0000; "
        "shl.b32 $2, $5, 16; and.b32 $3, $5, 0xffff0000;",
        "=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip)) for i in range(4)
    )


def _eval_act16_u32x8(
    gw: Any,
    uw: Any,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    act_mode: str,
) -> tuple[Float32, ...]:
    """Unpack 8x bf16x2 gate/up words on-the-fly and evaluate 16 activations (halves live regs)."""
    out: list[Float32] = []
    for i in range(8):
        g0, g1, u0, u1 = _unpack_bf16x2_pair(gw[i], uw[i])
        out.append(_eval_act_elem(g0, u0, beta, inv_beta, linear_beta, inv_linear_beta, act_mode))
        out.append(_eval_act_elem(g1, u1, beta, inv_beta, linear_beta, inv_linear_beta, act_mode))
    return tuple(out)


def _eval_act8(
    gs: Any,
    us: Any,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    act_mode: str,
) -> tuple[Float32, ...]:
    return tuple(
        _eval_act_elem(gs[i], us[i], beta, inv_beta, linear_beta, inv_linear_beta, act_mode)
        for i in range(8)
    )


@cute.jit
def _compute_inv_betas(
    beta: Float32, linear_beta: Float32, act_mode: cutlass.Constexpr[str]
) -> tuple[Float32, Float32]:
    inv_beta = Float32(1.0) / beta if cutlass.const_expr(act_mode != "silu") else Float32(0.0)
    inv_linear_beta = (
        Float32(1.0) / linear_beta if cutlass.const_expr(act_mode == "situ_lb") else Float32(0.0)
    )
    return inv_beta, inv_linear_beta


@cute.jit
def _store_scale_group(
    base_scale: Int64,
    row: Int32,
    g: Int32,
    num_groups: Int32,
    n_col_blocks: Int32,
    g_last: Int32,
    g_pad_rem: Int32,
    sf_u32: Uint32,
    swizzled: cutlass.Constexpr[bool],
):
    """Write UE8M0 scale byte (linear or SWIZZLE_32_4_4) plus column-tail zero pad if swizzled."""
    if cutlass.const_expr(swizzled):
        r_tile = row >> Int32(7)
        r_mod128 = row & Int32(127)
        g_tile = g >> Int32(2)
        g_sub = g & Int32(3)
        off = (
            (Int64(r_tile) * Int64(n_col_blocks) + Int64(g_tile)) * Int64(512)
            + Int64((r_mod128 & Int32(31)) * Int32(16) + (r_mod128 >> Int32(5)) * Int32(4) + g_sub)
        )
        scale_addr = base_scale + off
        _store_u8_addr(scale_addr, sf_u32)
        if g_pad_rem > Int32(0) and g == g_last:
            if g_pad_rem >= Int32(1):
                _store_u8_addr(scale_addr + Int64(1), Uint32(0))
            if g_pad_rem >= Int32(2):
                _store_u8_addr(scale_addr + Int64(2), Uint32(0))
            if g_pad_rem >= Int32(3):
                _store_u8_addr(scale_addr + Int64(3), Uint32(0))
    else:
        off = Int64(row) * Int64(num_groups) + Int64(g)
        _store_u8_addr(base_scale + off, sf_u32)


@cute.jit
def _zero_pad_swizzled_rows(
    base_scale: Int64,
    bx: Int32,
    tx: Int32,
    n_main_ctas: Int32,
    m_rows: Int32,
    n_col_blocks: Int32,
    last_row_tile: Int32,
    total_pad_quads: Int32,
    fdd_pad_rows: cute.FastDivmodDivisorV2,
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    """Zero-pad all SWIZZLE_32_4_4 scale bytes for rows r in [M, padded_m) via aligned 32-bit stores."""
    pad_idx = (bx - n_main_ctas) * Int32(threads) + tx
    in_pad = pad_idx < total_pad_quads
    safe_idx = pad_idx if in_pad else Int32(0)
    cb, pr = divmod(safe_idx, fdd_pad_rows)
    r = m_rows + pr
    r_mod128 = r & Int32(127)
    quad_off = (
        (Int64(last_row_tile) * Int64(n_col_blocks) + Int64(cb)) * Int64(512)
        + Int64((r_mod128 & Int32(31)) * Int32(16) + (r_mod128 >> Int32(5)) * Int32(4))
    )
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    if in_pad:
        _store_u32_addr(base_scale + quad_off, Uint32(0))


@cute.jit
def _zero_pad_swizzled_rows_persistent(
    base_scale: Int64,
    bx: Int32,
    tx: Int32,
    grid_x: Int32,
    m_valid: Int32,
    n_col_blocks: Int32,
    threads: cutlass.Constexpr[int],
):
    """Grid-stride zero-pad of trailing SWIZZLE_32_4_4 rows [m_valid, ceil(m_valid/128)*128)."""
    pad_rows = (Int32(128) - (m_valid & Int32(127))) & Int32(127)
    if pad_rows > Int32(0):
        last_row_tile = m_valid >> Int32(7)
        total_pad_quads = pad_rows * n_col_blocks
        pad_step = grid_x * Int32(threads)
        pad_idx = bx * Int32(threads) + tx
        while pad_idx < total_pad_quads:
            cb = pad_idx // pad_rows
            pr = pad_idx - cb * pad_rows
            r = m_valid + pr
            r_mod128 = r & Int32(127)
            quad_off = (
                (Int64(last_row_tile) * Int64(n_col_blocks) + Int64(cb)) * Int64(512)
                + Int64((r_mod128 & Int32(31)) * Int32(16) + (r_mod128 >> Int32(5)) * Int32(4))
            )
            _store_u32_addr(base_scale + quad_off, Uint32(0))
            pad_idx = pad_idx + pad_step


# ---------------------------------------------------------------------------
# Unified Uint8-Scale Group Bodies (linear / swizzled, group_size 32 or 128,
# optional m_indices O(1) padding-row skip)
# ---------------------------------------------------------------------------


@cute.jit
def _body_u8_group_v8(
    gate_up: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_scale_u8: cute.Tensor,
    m_indices: cute.Tensor,
    stride_in_bytes: Int64,
    d_bytes_bf16: Int64,
    d_bytes_u8: Int64,
    m_rows: Int32,
    num_groups: Int32,
    total_groups: Int32,
    fdd_g: cute.FastDivmodDivisorV2,
    n_main_ctas: Int32,
    n_col_blocks: Int32,
    g_last: Int32,
    g_pad_rem: Int32,
    last_row_tile: Int32,
    total_pad_quads: Int32,
    fdd_pad_rows: cute.FastDivmodDivisorV2,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    group_elems: cutlass.Constexpr[int],
    act_mode: cutlass.Constexpr[str],
    swizzled: cutlass.Constexpr[bool],
    has_m_indices: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    base_scale = ptr_to_i64(out_scale_u8.iterator)
    is_main = bx < n_main_ctas if cutlass.const_expr(swizzled) else True
    if is_main:
        tpg: cutlass.Constexpr[int] = group_elems // 8
        tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
        groups_per_cta: cutlass.Constexpr[int] = threads // tpg
        group_id = bx * Int32(groups_per_cta) + (tx >> Int32(tpg_shift))
        sub_lane = tx & Int32(tpg - 1)
        in_bounds = group_id < total_groups
        safe_gid = group_id if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_wait()

        is_active = in_bounds
        if cutlass.const_expr(has_m_indices):
            if in_bounds:
                is_active = (
                    _load_i32_coherent(ptr_to_i64(m_indices.iterator) + Int64(row) * Int64(4))
                    >= Int32(0)
                )

        row64 = Int64(row)
        col_elem = Int64(g) * Int64(group_elems) + Int64(sub_lane) * Int64(8)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
        out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        amax = Float32(0.0)
        if is_active:
            gs = load_bf16x8_evict_first(in_ptr)
            us = load_bf16x8_evict_first(in_ptr + d_bytes_bf16)
            if cutlass.const_expr(use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            y0, y1, y2, y3, y4, y5, y6, y7 = _eval_act8(
                gs, us, beta, inv_beta, linear_beta, inv_linear_beta, act_mode
            )
            amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
        elif cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        amax = _warp_reduce_max_w(amax, tpg)
        if is_active:
            sf_u32, inv_scale = _ue8m0_from_amax(amax)
            _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)
            if sub_lane == Int32(0):
                _store_scale_group(
                    base_scale, row, g, num_groups, n_col_blocks, g_last, g_pad_rem,
                    sf_u32, swizzled,
                )
    elif cutlass.const_expr(swizzled):
        _zero_pad_swizzled_rows(
            base_scale, bx, tx, n_main_ctas, m_rows, n_col_blocks, last_row_tile,
            total_pad_quads, fdd_pad_rows, threads, use_pdl,
        )


@cute.jit
def _body_u8_group_v16(
    gate_up: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_scale_u8: cute.Tensor,
    m_indices: cute.Tensor,
    stride_in_bytes: Int64,
    d_bytes_bf16: Int64,
    d_bytes_u8: Int64,
    m_rows: Int32,
    num_groups: Int32,
    total_groups: Int32,
    fdd_g: cute.FastDivmodDivisorV2,
    n_main_ctas: Int32,
    n_col_blocks: Int32,
    g_last: Int32,
    g_pad_rem: Int32,
    last_row_tile: Int32,
    total_pad_quads: Int32,
    fdd_pad_rows: cute.FastDivmodDivisorV2,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    group_elems: cutlass.Constexpr[int],
    act_mode: cutlass.Constexpr[str],
    swizzled: cutlass.Constexpr[bool],
    has_m_indices: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    base_scale = ptr_to_i64(out_scale_u8.iterator)
    is_main = bx < n_main_ctas if cutlass.const_expr(swizzled) else True
    if is_main:
        tpg: cutlass.Constexpr[int] = group_elems // 16
        tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
        groups_per_cta: cutlass.Constexpr[int] = threads // tpg
        group_id = bx * Int32(groups_per_cta) + (tx >> Int32(tpg_shift))
        sub_lane = tx & Int32(tpg - 1)
        in_bounds = group_id < total_groups
        safe_gid = group_id if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_wait()

        is_active = in_bounds
        if cutlass.const_expr(has_m_indices):
            if in_bounds:
                is_active = (
                    _load_i32_coherent(ptr_to_i64(m_indices.iterator) + Int64(row) * Int64(4))
                    >= Int32(0)
                )

        row64 = Int64(row)
        col_elem = Int64(g) * Int64(group_elems) + Int64(sub_lane) * Int64(16)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
        out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        y8 = Float32(0.0)
        y9 = Float32(0.0)
        y10 = Float32(0.0)
        y11 = Float32(0.0)
        y12 = Float32(0.0)
        y13 = Float32(0.0)
        y14 = Float32(0.0)
        y15 = Float32(0.0)
        amax = Float32(0.0)
        if is_active:
            gw = _load_u32x8_evict_first(in_ptr)
            uw = _load_u32x8_evict_first(in_ptr + d_bytes_bf16)
            if cutlass.const_expr(use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            (
                y0, y1, y2, y3, y4, y5, y6, y7,
                y8, y9, y10, y11, y12, y13, y14, y15,
            ) = _eval_act16_u32x8(gw, uw, beta, inv_beta, linear_beta, inv_linear_beta, act_mode)
            amax = _max_f32(
                _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7)),
                _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15)),
            )
        elif cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        amax = _warp_reduce_max_w(amax, tpg)
        if is_active:
            sf_u32, inv_scale = _ue8m0_from_amax(amax)
            _quant_store_e4m3x16(
                out_q_ptr,
                (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                inv_scale,
            )
            if sub_lane == Int32(0):
                _store_scale_group(
                    base_scale, row, g, num_groups, n_col_blocks, g_last, g_pad_rem,
                    sf_u32, swizzled,
                )
    elif cutlass.const_expr(swizzled):
        _zero_pad_swizzled_rows(
            base_scale, bx, tx, n_main_ctas, m_rows, n_col_blocks, last_row_tile,
            total_pad_quads, fdd_pad_rows, threads, use_pdl,
        )


# ---------------------------------------------------------------------------
# Dense Fused Activation + MXFP8 (group_size=32, linear / swizzled)
# ---------------------------------------------------------------------------


class _ActivationMxfp8QuantDenseBase:
    """Shared host launch & kernels for dense `situ_and_mul_mxfp8_quant` & `silu_and_mul_mxfp8_quant`."""

    def __init__(
        self,
        *,
        act_mode: str,
        swizzled: bool = False,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 128,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        self.act_mode = act_mode
        self.swizzled = swizzled
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.v16_threads = v16_threads
        self.decode_max_groups = decode_max_groups
        self.v16_min_groups = v16_min_groups
        self.use_pdl = use_pdl

    @cute.jit
    def _launch_dense(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
            inv_beta, inv_linear_beta = _compute_inv_betas(beta, linear_beta, self.act_mode)
            num_groups = D >> Int32(5)
            stride_in = Int64(gate_up.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            d_bytes_bf16 = Int64(D) * Int64(2)
            d_bytes_u8 = Int64(D)
            total_groups = Int32(Int64(M) * Int64(num_groups))
            fdd_g = cute.fast_divmod_create_divisor_v2(num_groups)

            base_in = ptr_to_i64(gate_up.iterator)
            use_v16 = (
                (total_groups >= Int32(self.v16_min_groups))
                and ((base_in & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_in & Int64(15)) == Int64(0)))
            )

            n_col_blocks = (num_groups + Int32(3)) >> Int32(2)
            padded_g = n_col_blocks << Int32(2)
            g_pad_rem = padded_g - num_groups
            g_last = num_groups - Int32(1)
            pad_rows = (Int32(128) - (M & Int32(127))) & Int32(127)
            last_row_tile = M >> Int32(7)
            total_pad_quads = pad_rows * n_col_blocks
            safe_pad_rows = pad_rows if pad_rows > Int32(0) else Int32(1)
            fdd_pad_rows = cute.fast_divmod_create_divisor_v2(safe_pad_rows)

            if use_v16:
                groups_per_cta = self.v16_threads // 2
                n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                n_pad_ctas = (
                    (total_pad_quads + Int32(self.v16_threads - 1)) // Int32(self.v16_threads)
                    if cutlass.const_expr(self.swizzled)
                    else Int32(0)
                )
                self._kernel_v16(
                    gate_up, out_q_u8, out_scale_u8, stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                    M, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
                    g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
                    beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(
                    grid=(n_main_ctas + n_pad_ctas, 1, 1),
                    block=(self.v16_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif total_groups <= Int32(self.decode_max_groups):
                groups_per_cta = self.decode_threads // 4
                n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                n_pad_ctas = (
                    (total_pad_quads + Int32(self.decode_threads - 1)) // Int32(self.decode_threads)
                    if cutlass.const_expr(self.swizzled)
                    else Int32(0)
                )
                self._kernel_v8_dec(
                    gate_up, out_q_u8, out_scale_u8, stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                    M, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
                    g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
                    beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(
                    grid=(n_main_ctas + n_pad_ctas, 1, 1),
                    block=(self.decode_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                groups_per_cta = self.prefill_threads // 4
                n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                n_pad_ctas = (
                    (total_pad_quads + Int32(self.prefill_threads - 1)) // Int32(self.prefill_threads)
                    if cutlass.const_expr(self.swizzled)
                    else Int32(0)
                )
                self._kernel_v8_pre(
                    gate_up, out_q_u8, out_scale_u8, stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                    M, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
                    g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
                    beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(
                    grid=(n_main_ctas + n_pad_ctas, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def _kernel_v8_dec(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        m_rows: Int32, num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_main_ctas: Int32, n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32,
        last_row_tile: Int32, total_pad_quads: Int32, fdd_pad_rows: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v8(
            gate_up, out_q_u8, out_scale_u8, out_scale_u8,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            m_rows, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
            g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
            beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.swizzled, False, self.decode_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        m_rows: Int32, num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_main_ctas: Int32, n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32,
        last_row_tile: Int32, total_pad_quads: Int32, fdd_pad_rows: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v8(
            gate_up, out_q_u8, out_scale_u8, out_scale_u8,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            m_rows, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
            g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
            beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.swizzled, False, self.prefill_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_v16(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        m_rows: Int32, num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_main_ctas: Int32, n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32,
        last_row_tile: Int32, total_pad_quads: Int32, fdd_pad_rows: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v16(
            gate_up, out_q_u8, out_scale_u8, out_scale_u8,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            m_rows, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
            g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
            beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.swizzled, False, self.v16_threads, self.use_pdl,
        )


class SituAndMulMxfp8QuantSm100(_ActivationMxfp8QuantDenseBase):
    """Blackwell SM100/SM103 CuTe DSL fused kernel for `situ_and_mul_mxfp8_quant`."""

    def __init__(
        self,
        *,
        has_linear_beta: bool = True,
        swizzled: bool = False,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 128,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=v16_threads,
            decode_max_groups=decode_max_groups,
            v16_min_groups=v16_min_groups,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        self._launch_dense(gate_up, out_q_u8, out_scale_u8, beta, linear_beta, stream)


class SiluAndMulMxfp8QuantSm100(_ActivationMxfp8QuantDenseBase):
    """Blackwell SM100/SM103 CuTe DSL fused kernel for `silu_and_mul_mxfp8_quant`."""

    def __init__(
        self,
        *,
        swizzled: bool = False,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 128,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        super().__init__(
            act_mode="silu",
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=v16_threads,
            decode_max_groups=decode_max_groups,
            v16_min_groups=v16_min_groups,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self._launch_dense(gate_up, out_q_u8, out_scale_u8, Float32(0.0), Float32(0.0), stream)


# ---------------------------------------------------------------------------
# Active-Row Early-Exit Variants (`has_valid_rows=True`) for MoE Prefill
# ---------------------------------------------------------------------------


@cute.jit
def _body_v8_valid_rows(
    gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
    num_valid_rows: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64,
    d_bytes_u8: Int64, m_rows: Int32, num_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
    n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32, grid_x: Int32,
    beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str], swizzled: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int], use_pdl: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    m_valid = _load_i32_coherent(ptr_to_i64(num_valid_rows.iterator))
    if m_valid < Int32(0):
        m_valid = Int32(0)
    if m_valid > m_rows:
        m_valid = m_rows

    if m_valid > Int32(0):
        active_groups = Int64(m_valid) * Int64(num_groups)
        base_in = ptr_to_i64(gate_up.iterator)
        base_q = ptr_to_i64(out_q_u8.iterator)
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        groups_per_cta: cutlass.Constexpr[int] = threads // 4
        group_in_cta = Int64(tx >> Int32(2))
        sub_lane = tx & Int32(3)
        step_groups = Int64(grid_x) * Int64(groups_per_cta)
        gid_base = Int64(bx) * Int64(groups_per_cta)

        while gid_base < active_groups:
            group_id = gid_base + group_in_cta
            in_bounds = group_id < active_groups
            safe_gid = Int32(group_id) if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(8)
            in_ptr = base_in + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = base_q + row64 * d_bytes_u8 + col_elem

            y0 = Float32(0.0)
            y1 = Float32(0.0)
            y2 = Float32(0.0)
            y3 = Float32(0.0)
            y4 = Float32(0.0)
            y5 = Float32(0.0)
            y6 = Float32(0.0)
            y7 = Float32(0.0)
            amax = Float32(0.0)
            if in_bounds:
                gs = load_bf16x8_evict_first(in_ptr)
                us = load_bf16x8_evict_first(in_ptr + d_bytes_bf16)
                y0, y1, y2, y3, y4, y5, y6, y7 = _eval_act8(
                    gs, us, beta, inv_beta, linear_beta, inv_linear_beta, act_mode
                )
                amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))

            amax = _warp_reduce_max_w(amax, 4)
            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale, row, g, num_groups, n_col_blocks, g_last, g_pad_rem,
                        sf_u32, swizzled,
                    )
            gid_base = gid_base + step_groups

        if cutlass.const_expr(swizzled):
            _zero_pad_swizzled_rows_persistent(base_scale, bx, tx, grid_x, m_valid, n_col_blocks, threads)

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _body_v16_valid_rows(
    gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
    num_valid_rows: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64,
    d_bytes_u8: Int64, m_rows: Int32, num_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
    n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32, grid_x: Int32,
    beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str], swizzled: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int], use_pdl: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    m_valid = _load_i32_coherent(ptr_to_i64(num_valid_rows.iterator))
    if m_valid < Int32(0):
        m_valid = Int32(0)
    if m_valid > m_rows:
        m_valid = m_rows

    if m_valid > Int32(0):
        active_groups = Int64(m_valid) * Int64(num_groups)
        base_in = ptr_to_i64(gate_up.iterator)
        base_q = ptr_to_i64(out_q_u8.iterator)
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        groups_per_cta: cutlass.Constexpr[int] = threads // 2
        group_in_cta = Int64(tx >> Int32(1))
        sub_lane = tx & Int32(1)
        step_groups = Int64(grid_x) * Int64(groups_per_cta)
        gid_base = Int64(bx) * Int64(groups_per_cta)

        while gid_base < active_groups:
            group_id = gid_base + group_in_cta
            in_bounds = group_id < active_groups
            safe_gid = Int32(group_id) if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(16)
            in_ptr = base_in + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = base_q + row64 * d_bytes_u8 + col_elem

            y0 = Float32(0.0)
            y1 = Float32(0.0)
            y2 = Float32(0.0)
            y3 = Float32(0.0)
            y4 = Float32(0.0)
            y5 = Float32(0.0)
            y6 = Float32(0.0)
            y7 = Float32(0.0)
            y8 = Float32(0.0)
            y9 = Float32(0.0)
            y10 = Float32(0.0)
            y11 = Float32(0.0)
            y12 = Float32(0.0)
            y13 = Float32(0.0)
            y14 = Float32(0.0)
            y15 = Float32(0.0)
            amax = Float32(0.0)
            if in_bounds:
                gw = _load_u32x8_evict_first(in_ptr)
                uw = _load_u32x8_evict_first(in_ptr + d_bytes_bf16)
                (
                    y0, y1, y2, y3, y4, y5, y6, y7,
                    y8, y9, y10, y11, y12, y13, y14, y15,
                ) = _eval_act16_u32x8(gw, uw, beta, inv_beta, linear_beta, inv_linear_beta, act_mode)
                amax = _max_f32(
                    _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7)),
                    _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15)),
                )

            amax = _warp_reduce_max_w(amax, 2)
            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x16(
                    out_q_ptr,
                    (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                    inv_scale,
                )
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale, row, g, num_groups, n_col_blocks, g_last, g_pad_rem,
                        sf_u32, swizzled,
                    )
            gid_base = gid_base + step_groups

        if cutlass.const_expr(swizzled):
            _zero_pad_swizzled_rows_persistent(base_scale, bx, tx, grid_x, m_valid, n_col_blocks, threads)

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


class _ActivationMxfp8QuantValidRowsBase:
    """Shared host launch & persistent kernels for active-row early-exit activation+MXFP8."""

    def __init__(
        self,
        *,
        act_mode: str,
        swizzled: bool = True,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 256,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        self.act_mode = act_mode
        self.swizzled = swizzled
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.v16_threads = v16_threads
        self.decode_max_groups = decode_max_groups
        self.v16_min_groups = v16_min_groups
        self.use_pdl = use_pdl

    @cute.jit
    def _launch_valid_rows(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
            inv_beta, inv_linear_beta = _compute_inv_betas(beta, linear_beta, self.act_mode)
            num_groups = D >> Int32(5)
            stride_in = Int64(gate_up.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            d_bytes_bf16 = Int64(D) * Int64(2)
            d_bytes_u8 = Int64(D)
            total_groups = Int32(Int64(M) * Int64(num_groups))
            fdd_g = cute.fast_divmod_create_divisor_v2(num_groups)

            base_in = ptr_to_i64(gate_up.iterator)
            use_v16 = (
                (total_groups >= Int32(self.v16_min_groups))
                and ((base_in & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_in & Int64(15)) == Int64(0)))
            )

            n_col_blocks = (num_groups + Int32(3)) >> Int32(2)
            padded_g = n_col_blocks << Int32(2)
            g_pad_rem = padded_g - num_groups
            g_last = num_groups - Int32(1)

            if use_v16:
                n_main_ctas = (total_groups - Int32(1)) // Int32(self.v16_threads // 2) + Int32(1)
                grid_x = n_main_ctas if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS) else Int32(_VALID_ROWS_MAX_CTAS)
                self._kernel_v16(
                    gate_up, out_q_u8, out_scale_u8, num_valid_rows,
                    stride_in_bytes, d_bytes_bf16, d_bytes_u8, M, num_groups, fdd_g,
                    n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(grid=(grid_x, 1, 1), block=(self.v16_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
            elif total_groups <= Int32(self.decode_max_groups):
                n_main_ctas = (total_groups - Int32(1)) // Int32(self.decode_threads // 4) + Int32(1)
                grid_x = n_main_ctas if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS) else Int32(_VALID_ROWS_MAX_CTAS)
                self._kernel_v8_dec(
                    gate_up, out_q_u8, out_scale_u8, num_valid_rows,
                    stride_in_bytes, d_bytes_bf16, d_bytes_u8, M, num_groups, fdd_g,
                    n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(grid=(grid_x, 1, 1), block=(self.decode_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
            else:
                n_main_ctas = (total_groups - Int32(1)) // Int32(self.prefill_threads // 4) + Int32(1)
                grid_x = n_main_ctas if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS) else Int32(_VALID_ROWS_MAX_CTAS)
                self._kernel_v8_pre(
                    gate_up, out_q_u8, out_scale_u8, num_valid_rows,
                    stride_in_bytes, d_bytes_bf16, d_bytes_u8, M, num_groups, fdd_g,
                    n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
                ).launch(grid=(grid_x, 1, 1), block=(self.prefill_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def _kernel_v8_dec(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64,
        d_bytes_u8: Int64, m_rows: Int32, num_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32, grid_x: Int32,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_v8_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, m_rows, num_groups, fdd_g,
            n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.swizzled, self.decode_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64,
        d_bytes_u8: Int64, m_rows: Int32, num_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32, grid_x: Int32,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_v8_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, m_rows, num_groups, fdd_g,
            n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.swizzled, self.prefill_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_v16(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64,
        d_bytes_u8: Int64, m_rows: Int32, num_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32, grid_x: Int32,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_v16_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, m_rows, num_groups, fdd_g,
            n_col_blocks, g_last, g_pad_rem, grid_x, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.swizzled, self.v16_threads, self.use_pdl,
        )


class SituAndMulMxfp8QuantValidRowsSm100(_ActivationMxfp8QuantValidRowsBase):
    """Active-row early-exit variant of `situ_and_mul_mxfp8_quant` (CUDA Graph safe)."""

    def __init__(
        self,
        *,
        has_linear_beta: bool = True,
        swizzled: bool = True,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 256,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=v16_threads,
            decode_max_groups=decode_max_groups,
            v16_min_groups=v16_min_groups,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        beta: Float32, linear_beta: Float32, num_valid_rows: cute.Tensor, stream: cuda.CUstream,
    ):
        self._launch_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows, beta, linear_beta, stream
        )


class SiluAndMulMxfp8QuantValidRowsSm100(_ActivationMxfp8QuantValidRowsBase):
    """Active-row early-exit variant of `silu_and_mul_mxfp8_quant` (CUDA Graph safe)."""

    def __init__(
        self,
        *,
        swizzled: bool = True,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        v16_threads: int = 256,
        decode_max_groups: int = 148 * 32,
        v16_min_groups: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        super().__init__(
            act_mode="silu",
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=v16_threads,
            decode_max_groups=decode_max_groups,
            v16_min_groups=v16_min_groups,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor, stream: cuda.CUstream,
    ):
        self._launch_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows, Float32(0.0), Float32(0.0), stream
        )


# ---------------------------------------------------------------------------
# Extended Fused Activation + DeepGEMM Packed Col-Major UE8M0x4 (group_size 32/128)
# ---------------------------------------------------------------------------


@cute.jit
def _body_deepgemm_pack_v8_g32(
    gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor, m_indices: cute.Tensor,
    stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64, scale_stride_k: Int64,
    num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
    beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str], has_m_indices: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int], use_pdl: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    packs_per_cta: cutlass.Constexpr[int] = threads // 16
    pack_id = bx * Int32(packs_per_cta) + (tx >> Int32(4))
    lane16 = tx & Int32(15)
    sub_g = lane16 >> Int32(2)
    sub_lane = lane16 & Int32(3)
    in_pack = pack_id < total_packs
    safe_pid = pack_id if in_pack else Int32(0)
    # Contiguous along K within each row maximizes HBM3e DRAM-page locality for gate_up & out_q.
    row, pack = divmod(safe_pid, fdd_p)
    g = (pack << Int32(2)) + sub_g

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    row_active = in_pack
    if cutlass.const_expr(has_m_indices):
        if in_pack:
            row_active = (
                _load_i32_coherent(ptr_to_i64(m_indices.iterator) + Int64(row) * Int64(4))
                >= Int32(0)
            )
    warp_active = (
        _warp_any_i32(Int32(1) if row_active else Int32(0)) != Int32(0)
        if cutlass.const_expr(has_m_indices)
        else True
    )
    if warp_active:
        g_active = row_active and (g < num_groups)
        row64 = Int64(row)
        col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(8)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
        out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        amax = Float32(0.0)
        if g_active:
            gs = load_bf16x8_evict_first(in_ptr)
            us = load_bf16x8_evict_first(in_ptr + d_bytes_bf16)
            if cutlass.const_expr(use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            y0, y1, y2, y3, y4, y5, y6, y7 = _eval_act8(
                gs, us, beta, inv_beta, linear_beta, inv_linear_beta, act_mode
            )
            amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
        elif cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        amax = _warp_reduce_max_w(amax, 4)
        sf_u32, inv_scale = _ue8m0_from_amax(amax)
        if g_active:
            _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)

        sf_i = Int32(sf_u32) if g_active else Int32(0)
        sf_hi1 = cute.arch.shuffle_sync_bfly(sf_i, 4)
        pair = sf_i | (sf_hi1 << Int32(8))
        pair_hi = cute.arch.shuffle_sync_bfly(pair, 8)
        packed4 = Uint32(pair | (pair_hi << Int32(16)))
        if row_active and (lane16 == Int32(0)):
            scale_addr = (
                ptr_to_i64(out_scale_t.iterator) + (Int64(pack) * scale_stride_k + row64) * Int64(4)
            )
            _store_u32_addr(scale_addr, packed4)
    elif cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _body_deepgemm_pack_v16(
    gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor, m_indices: cute.Tensor,
    stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64, scale_stride_k: Int64,
    num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
    beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    group_elems: cutlass.Constexpr[int], act_mode: cutlass.Constexpr[str],
    has_m_indices: cutlass.Constexpr[bool], threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    """Unified 256-bit DeepGEMM packed body for `group_elems=32` (8T/pack) & `128` (32T/pack)."""
    tpg: cutlass.Constexpr[int] = group_elems // 16
    tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
    pack_threads: cutlass.Constexpr[int] = tpg * 4
    pack_shift: cutlass.Constexpr[int] = pack_threads.bit_length() - 1
    packs_per_cta: cutlass.Constexpr[int] = threads // pack_threads

    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    pack_id = bx * Int32(packs_per_cta) + (tx >> Int32(pack_shift))
    lane_p = tx & Int32(pack_threads - 1)
    sub_g = lane_p >> Int32(tpg_shift)
    sub_lane = lane_p & Int32(tpg - 1)
    in_pack = pack_id < total_packs
    safe_pid = pack_id if in_pack else Int32(0)
    row, pack = divmod(safe_pid, fdd_p)
    g = (pack << Int32(2)) + sub_g

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    row_active = in_pack
    if cutlass.const_expr(has_m_indices):
        if in_pack:
            row_active = (
                _load_i32_coherent(ptr_to_i64(m_indices.iterator) + Int64(row) * Int64(4))
                >= Int32(0)
            )
    warp_active = (
        row_active
        if cutlass.const_expr(has_m_indices and pack_threads == 32)
        else (
            _warp_any_i32(Int32(1) if row_active else Int32(0)) != Int32(0)
            if cutlass.const_expr(has_m_indices)
            else True
        )
    )
    if warp_active:
        g_active = row_active and (g < num_groups)
        row64 = Int64(row)
        col_elem = Int64(g) * Int64(group_elems) + Int64(sub_lane) * Int64(16)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
        out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        y8 = Float32(0.0)
        y9 = Float32(0.0)
        y10 = Float32(0.0)
        y11 = Float32(0.0)
        y12 = Float32(0.0)
        y13 = Float32(0.0)
        y14 = Float32(0.0)
        y15 = Float32(0.0)
        amax = Float32(0.0)
        if g_active:
            gw = _load_u32x8_evict_first(in_ptr)
            uw = _load_u32x8_evict_first(in_ptr + d_bytes_bf16)
            if cutlass.const_expr(use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            (
                y0, y1, y2, y3, y4, y5, y6, y7,
                y8, y9, y10, y11, y12, y13, y14, y15,
            ) = _eval_act16_u32x8(gw, uw, beta, inv_beta, linear_beta, inv_linear_beta, act_mode)
            amax = _max_f32(
                _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7)),
                _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15)),
            )
        elif cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        amax = _warp_reduce_max_w(amax, tpg)
        sf_u32, inv_scale = _ue8m0_from_amax(amax)
        if g_active:
            _quant_store_e4m3x16(
                out_q_ptr,
                (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                inv_scale,
            )

        sf_i = Int32(sf_u32) if g_active else Int32(0)
        sf_hi1 = cute.arch.shuffle_sync_bfly(sf_i, tpg)
        pair = sf_i | (sf_hi1 << Int32(8))
        pair_hi = cute.arch.shuffle_sync_bfly(pair, tpg * 2)
        packed4 = Uint32(pair | (pair_hi << Int32(16)))
        if row_active and (lane_p == Int32(0)):
            scale_addr = (
                ptr_to_i64(out_scale_t.iterator) + (Int64(pack) * scale_stride_k + row64) * Int64(4)
            )
            _store_u32_addr(scale_addr, packed4)
    elif cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _body_deepgemm_pack_v8_g128(
    gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor, m_indices: cute.Tensor,
    stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64, scale_stride_k: Int64,
    num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
    beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str], has_m_indices: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int], use_pdl: cutlass.Constexpr[bool],
):
    """128-bit fallback for `group_size=128` when input is only 16B-aligned (2 half-packs/warp)."""
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    packs_per_cta: cutlass.Constexpr[int] = threads // 32
    pack_id = bx * Int32(packs_per_cta) + (tx >> Int32(5))
    lane = tx & Int32(31)
    local_g = lane >> Int32(4)
    sub_lane = lane & Int32(15)
    in_pack = pack_id < total_packs
    safe_pid = pack_id if in_pack else Int32(0)
    row, pack = divmod(safe_pid, fdd_p)
    row64 = Int64(row)
    base_in = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes
    base_q = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    row_active = in_pack
    if cutlass.const_expr(has_m_indices):
        if in_pack:
            row_active = (
                _load_i32_coherent(ptr_to_i64(m_indices.iterator) + row64 * Int64(4)) >= Int32(0)
            )

    # Half-pack 0: sub_g in {0, 1} (16 threads per 128-elem group x 8 bf16)
    g0 = (pack << Int32(2)) + local_g
    g0_active = row_active and (g0 < num_groups)
    col0 = Int64(g0) * Int64(128) + Int64(sub_lane) * Int64(8)
    y0 = Float32(0.0)
    y1 = Float32(0.0)
    y2 = Float32(0.0)
    y3 = Float32(0.0)
    y4 = Float32(0.0)
    y5 = Float32(0.0)
    y6 = Float32(0.0)
    y7 = Float32(0.0)
    amax0 = Float32(0.0)
    if g0_active:
        gs0 = load_bf16x8_evict_first(base_in + col0 * Int64(2))
        us0 = load_bf16x8_evict_first(base_in + col0 * Int64(2) + d_bytes_bf16)
        y0, y1, y2, y3, y4, y5, y6, y7 = _eval_act8(
            gs0, us0, beta, inv_beta, linear_beta, inv_linear_beta, act_mode
        )
        amax0 = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
    amax0 = _warp_reduce_max_w(amax0, 16)
    sf0_u32, inv0 = _ue8m0_from_amax(amax0)
    if g0_active:
        _quant_store_e4m3x8(base_q + col0, (y0, y1, y2, y3, y4, y5, y6, y7), inv0)
    sf0_i = Int32(sf0_u32) if g0_active else Int32(0)
    pair_lo = sf0_i | (cute.arch.shuffle_sync_bfly(sf0_i, 16) << Int32(8))

    # Half-pack 1: sub_g in {2, 3}
    g1 = (pack << Int32(2)) + local_g + Int32(2)
    g1_active = row_active and (g1 < num_groups)
    col1 = Int64(g1) * Int64(128) + Int64(sub_lane) * Int64(8)
    z0 = Float32(0.0)
    z1 = Float32(0.0)
    z2 = Float32(0.0)
    z3 = Float32(0.0)
    z4 = Float32(0.0)
    z5 = Float32(0.0)
    z6 = Float32(0.0)
    z7 = Float32(0.0)
    amax1 = Float32(0.0)
    if g1_active:
        gs1 = load_bf16x8_evict_first(base_in + col1 * Int64(2))
        us1 = load_bf16x8_evict_first(base_in + col1 * Int64(2) + d_bytes_bf16)
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        z0, z1, z2, z3, z4, z5, z6, z7 = _eval_act8(
            gs1, us1, beta, inv_beta, linear_beta, inv_linear_beta, act_mode
        )
        amax1 = _absmax8_f32((z0, z1, z2, z3, z4, z5, z6, z7))
    elif cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
    amax1 = _warp_reduce_max_w(amax1, 16)
    sf2_u32, inv1 = _ue8m0_from_amax(amax1)
    if g1_active:
        _quant_store_e4m3x8(base_q + col1, (z0, z1, z2, z3, z4, z5, z6, z7), inv1)
    sf2_i = Int32(sf2_u32) if g1_active else Int32(0)
    pair_hi = sf2_i | (cute.arch.shuffle_sync_bfly(sf2_i, 16) << Int32(8))

    packed4 = Uint32(pair_lo | (pair_hi << Int32(16)))
    if row_active and (lane == Int32(0)):
        scale_addr = (
            ptr_to_i64(out_scale_t.iterator) + (Int64(pack) * scale_stride_k + row64) * Int64(4)
        )
        _store_u32_addr(scale_addr, packed4)


class _ActivationFp8DeepgemmPackedBase:
    """Fused activation + DeepGEMM packed col-major UE8M0x4 FP8 quant (group_size 32 or 128)."""

    def __init__(
        self,
        *,
        act_mode: str,
        has_m_indices: bool = False,
        decode_threads: int = 32,
        prefill_threads: int = 128,
        decode_max_packs: int = 148 * 8,
        v16_min_packs_g32: int = 3072,
        use_pdl: bool = True,
    ) -> None:
        self.act_mode = act_mode
        self.has_m_indices = bool(has_m_indices)
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_packs = decode_max_packs
        self.v16_min_packs_g32 = v16_min_packs_g32
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _launch_dg(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_t: cute.Tensor,
        m_indices: cute.Tensor,
        group_size: Int32,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
            inv_beta, inv_linear_beta = _compute_inv_betas(beta, linear_beta, self.act_mode)
            stride_in = Int64(gate_up.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            d_bytes_bf16 = Int64(D) * Int64(2)
            d_bytes_u8 = Int64(D)
            scale_stride_k = Int64(out_scale_t.stride[0])
            base_in = ptr_to_i64(gate_up.iterator)
            aligned_v16 = (
                ((base_in & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_in & Int64(15)) == Int64(0)))
            )

            if group_size == Int32(32):
                num_groups = D >> Int32(5)
                packs_per_row = (num_groups + Int32(3)) >> Int32(2)
                total_packs = Int32(Int64(M) * Int64(packs_per_row))
                fdd_p = cute.fast_divmod_create_divisor_v2(packs_per_row)
                if aligned_v16 and (total_packs >= Int32(self.v16_min_packs_g32)):
                    grid_x = (total_packs - Int32(1)) // Int32(self.prefill_threads // 8) + Int32(1)
                    self._kernel_g32_v16(
                        gate_up, out_q_u8, out_scale_t, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                        num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.prefill_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                elif total_packs <= Int32(self.decode_max_packs):
                    grid_x = (total_packs - Int32(1)) // Int32(self.decode_threads // 16) + Int32(1)
                    self._kernel_g32_v8_dec(
                        gate_up, out_q_u8, out_scale_t, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                        num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.decode_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    grid_x = (total_packs - Int32(1)) // Int32(self.prefill_threads // 16) + Int32(1)
                    self._kernel_g32_v8_pre(
                        gate_up, out_q_u8, out_scale_t, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                        num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.prefill_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
            else:
                num_groups = D >> Int32(7)
                packs_per_row = (num_groups + Int32(3)) >> Int32(2)
                total_packs = Int32(Int64(M) * Int64(packs_per_row))
                fdd_p = cute.fast_divmod_create_divisor_v2(packs_per_row)
                if aligned_v16:
                    if total_packs <= Int32(self.decode_max_packs):
                        grid_x = (total_packs - Int32(1)) // Int32(self.decode_threads // 32) + Int32(1)
                        self._kernel_g128_v16_dec(
                            gate_up, out_q_u8, out_scale_t, m_indices,
                            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                        ).launch(grid=(grid_x, 1, 1), block=(self.decode_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                    else:
                        grid_x = (total_packs - Int32(1)) // Int32(self.prefill_threads // 32) + Int32(1)
                        self._kernel_g128_v16_pre(
                            gate_up, out_q_u8, out_scale_t, m_indices,
                            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                        ).launch(grid=(grid_x, 1, 1), block=(self.prefill_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    grid_x = (total_packs - Int32(1)) // Int32(self.prefill_threads // 32) + Int32(1)
                    self._kernel_g128_v8(
                        gate_up, out_q_u8, out_scale_t, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
                        num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.prefill_threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def _kernel_g32_v8_dec(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v8_g32(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.has_m_indices, self.decode_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g32_v8_pre(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v8_g32(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.has_m_indices, self.prefill_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g32_v16(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v16(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.has_m_indices, self.prefill_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g128_v16_dec(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v16(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            128, self.act_mode, self.has_m_indices, self.decode_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g128_v16_pre(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v16(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            128, self.act_mode, self.has_m_indices, self.prefill_threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g128_v8(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        scale_stride_k: Int64, num_groups: Int32, total_packs: Int32, fdd_p: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_deepgemm_pack_v8_g128(
            gate_up, out_q_u8, out_scale_t, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8, scale_stride_k,
            num_groups, total_packs, fdd_p, beta, inv_beta, linear_beta, inv_linear_beta,
            self.act_mode, self.has_m_indices, self.prefill_threads, self.use_pdl,
        )


class SituFp8DeepgemmPackedSm100(_ActivationFp8DeepgemmPackedBase):
    """SiTU-GLU + DeepGEMM packed col-major UE8M0x4 FP8 (dense, group_size 32 or 128)."""

    def __init__(self, *, has_linear_beta: bool = True, use_pdl: bool = True) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            has_m_indices=False,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        group_size: Int32, beta: Float32, linear_beta: Float32, stream: cuda.CUstream,
    ):
        self._launch_dg(gate_up, out_q_u8, out_scale_t, out_scale_t, group_size, beta, linear_beta, stream)


class SituFp8DeepgemmPackedMIdxSm100(_ActivationFp8DeepgemmPackedBase):
    """SiTU-GLU + DeepGEMM packed col-major UE8M0x4 FP8 with m_indices row skip (group_size 32/128)."""

    def __init__(self, *, has_linear_beta: bool = True, use_pdl: bool = True) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            has_m_indices=True,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, group_size: Int32, beta: Float32, linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        self._launch_dg(gate_up, out_q_u8, out_scale_t, m_indices, group_size, beta, linear_beta, stream)


class SiluFp8DeepgemmPackedSm100(_ActivationFp8DeepgemmPackedBase):
    """SwiGLU + DeepGEMM packed col-major UE8M0x4 FP8 (dense, group_size 32 or 128)."""

    def __init__(self, *, use_pdl: bool = True) -> None:
        super().__init__(act_mode="silu", has_m_indices=False, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        group_size: Int32, stream: cuda.CUstream,
    ):
        self._launch_dg(
            gate_up, out_q_u8, out_scale_t, out_scale_t, group_size, Float32(0.0), Float32(0.0), stream
        )


class SiluFp8DeepgemmPackedMIdxSm100(_ActivationFp8DeepgemmPackedBase):
    """SwiGLU + DeepGEMM packed col-major UE8M0x4 FP8 with m_indices row skip (group_size 32/128)."""

    def __init__(self, *, use_pdl: bool = True) -> None:
        super().__init__(act_mode="silu", has_m_indices=True, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_t: cute.Tensor,
        m_indices: cute.Tensor, group_size: Int32, stream: cuda.CUstream,
    ):
        self._launch_dg(
            gate_up, out_q_u8, out_scale_t, m_indices, group_size, Float32(0.0), Float32(0.0), stream
        )


# ---------------------------------------------------------------------------
# Extended Uint8 UE8M0 Variants (group_size 32/128, linear/swizzled + m_indices)
# ---------------------------------------------------------------------------


class _ActivationFp8Uint8ExtBase:
    """Fused activation + uint8 UE8M0 FP8 quant supporting group_size 32/128, linear/swizzled, m_indices."""

    def __init__(
        self,
        *,
        act_mode: str,
        swizzled: bool = False,
        has_m_indices: bool = False,
        threads: int = 128,
        v16_min_groups_g32: int = 12288,
        use_pdl: bool = True,
    ) -> None:
        self.act_mode = act_mode
        self.swizzled = bool(swizzled)
        self.has_m_indices = bool(has_m_indices)
        self.threads = threads
        self.v16_min_groups_g32 = v16_min_groups_g32
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _launch_u8(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor,
        group_size: Int32,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
            inv_beta, inv_linear_beta = _compute_inv_betas(beta, linear_beta, self.act_mode)
            stride_in = Int64(gate_up.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            d_bytes_bf16 = Int64(D) * Int64(2)
            d_bytes_u8 = Int64(D)
            base_in = ptr_to_i64(gate_up.iterator)
            aligned_v16 = (
                ((base_in & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_in & Int64(15)) == Int64(0)))
            )

            if cutlass.const_expr(self.swizzled) or (group_size == Int32(32)):
                num_groups = D >> Int32(5)
                total_groups = Int32(Int64(M) * Int64(num_groups))
                fdd_g = cute.fast_divmod_create_divisor_v2(num_groups)
                n_col_blocks = (num_groups + Int32(3)) >> Int32(2)
                g_pad_rem = (n_col_blocks << Int32(2)) - num_groups
                g_last = num_groups - Int32(1)
                pad_rows = (Int32(128) - (M & Int32(127))) & Int32(127)
                last_row_tile = M >> Int32(7)
                total_pad_quads = pad_rows * n_col_blocks
                safe_pad_rows = pad_rows if pad_rows > Int32(0) else Int32(1)
                fdd_pad_rows = cute.fast_divmod_create_divisor_v2(safe_pad_rows)
                n_pad_ctas = (
                    (total_pad_quads + Int32(self.threads - 1)) // Int32(self.threads)
                    if cutlass.const_expr(self.swizzled)
                    else Int32(0)
                )

                if aligned_v16 and (total_groups >= Int32(self.v16_min_groups_g32)):
                    n_main_ctas = (total_groups - Int32(1)) // Int32(self.threads // 2) + Int32(1)
                    self._kernel_g32_v16(
                        gate_up, out_q_u8, out_scale_u8, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                        M, num_groups, total_groups, fdd_g,
                        n_main_ctas, n_col_blocks, g_last, g_pad_rem,
                        last_row_tile, total_pad_quads, fdd_pad_rows,
                        beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(n_main_ctas + n_pad_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    n_main_ctas = (total_groups - Int32(1)) // Int32(self.threads // 4) + Int32(1)
                    self._kernel_g32_v8(
                        gate_up, out_q_u8, out_scale_u8, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                        M, num_groups, total_groups, fdd_g,
                        n_main_ctas, n_col_blocks, g_last, g_pad_rem,
                        last_row_tile, total_pad_quads, fdd_pad_rows,
                        beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(n_main_ctas + n_pad_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
            else:
                num_groups = D >> Int32(7)
                total_groups = Int32(Int64(M) * Int64(num_groups))
                fdd_g = cute.fast_divmod_create_divisor_v2(num_groups)
                if aligned_v16:
                    grid_x = (total_groups - Int32(1)) // Int32(self.threads // 8) + Int32(1)
                    self._kernel_g128_v16(
                        gate_up, out_q_u8, out_scale_u8, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                        num_groups, total_groups, fdd_g, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)
                else:
                    grid_x = (total_groups - Int32(1)) // Int32(self.threads // 16) + Int32(1)
                    self._kernel_g128_v8(
                        gate_up, out_q_u8, out_scale_u8, m_indices,
                        stride_in_bytes, d_bytes_bf16, d_bytes_u8,
                        num_groups, total_groups, fdd_g, beta, inv_beta, linear_beta, inv_linear_beta,
                    ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def _kernel_g32_v8(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        m_rows: Int32, num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_main_ctas: Int32, n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32,
        last_row_tile: Int32, total_pad_quads: Int32, fdd_pad_rows: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v8(
            gate_up, out_q_u8, out_scale_u8, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            m_rows, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
            g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
            beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.swizzled, self.has_m_indices, self.threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g32_v16(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        m_rows: Int32, num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        n_main_ctas: Int32, n_col_blocks: Int32, g_last: Int32, g_pad_rem: Int32,
        last_row_tile: Int32, total_pad_quads: Int32, fdd_pad_rows: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v16(
            gate_up, out_q_u8, out_scale_u8, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            m_rows, num_groups, total_groups, fdd_g, n_main_ctas, n_col_blocks, g_last,
            g_pad_rem, last_row_tile, total_pad_quads, fdd_pad_rows,
            beta, inv_beta, linear_beta, inv_linear_beta,
            32, self.act_mode, self.swizzled, self.has_m_indices, self.threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g128_v8(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v8(
            gate_up, out_q_u8, out_scale_u8, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            Int32(0), num_groups, total_groups, fdd_g, Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), fdd_g,
            beta, inv_beta, linear_beta, inv_linear_beta,
            128, self.act_mode, False, self.has_m_indices, self.threads, self.use_pdl,
        )

    @cute.kernel
    def _kernel_g128_v16(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, stride_in_bytes: Int64, d_bytes_bf16: Int64, d_bytes_u8: Int64,
        num_groups: Int32, total_groups: Int32, fdd_g: cute.FastDivmodDivisorV2,
        beta: Float32, inv_beta: Float32, linear_beta: Float32, inv_linear_beta: Float32,
    ):
        _body_u8_group_v16(
            gate_up, out_q_u8, out_scale_u8, m_indices,
            stride_in_bytes, d_bytes_bf16, d_bytes_u8,
            Int32(0), num_groups, total_groups, fdd_g, Int32(0), Int32(0), Int32(0),
            Int32(0), Int32(0), Int32(0), fdd_g,
            beta, inv_beta, linear_beta, inv_linear_beta,
            128, self.act_mode, False, self.has_m_indices, self.threads, self.use_pdl,
        )


class SituFp8LinearExtSm100(_ActivationFp8Uint8ExtBase):
    """SiTU-GLU + linear uint8 UE8M0 FP8 (dense, group_size 32 or 128)."""

    def __init__(self, *, has_linear_beta: bool = True, use_pdl: bool = True) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            swizzled=False,
            has_m_indices=False,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        group_size: Int32, beta: Float32, linear_beta: Float32, stream: cuda.CUstream,
    ):
        self._launch_u8(gate_up, out_q_u8, out_scale_u8, out_scale_u8, group_size, beta, linear_beta, stream)


class SituFp8Uint8MIdxSm100(_ActivationFp8Uint8ExtBase):
    """SiTU-GLU + linear/swizzled uint8 UE8M0 FP8 with m_indices row skip."""

    def __init__(
        self, *, has_linear_beta: bool = True, swizzled: bool = False, use_pdl: bool = True
    ) -> None:
        super().__init__(
            act_mode="situ_lb" if has_linear_beta else "situ_nolb",
            swizzled=swizzled,
            has_m_indices=True,
            use_pdl=use_pdl,
        )

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, group_size: Int32, beta: Float32, linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        self._launch_u8(gate_up, out_q_u8, out_scale_u8, m_indices, group_size, beta, linear_beta, stream)


class SiluFp8LinearExtSm100(_ActivationFp8Uint8ExtBase):
    """SwiGLU + linear uint8 UE8M0 FP8 (dense, group_size 32 or 128)."""

    def __init__(self, *, use_pdl: bool = True) -> None:
        super().__init__(act_mode="silu", swizzled=False, has_m_indices=False, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        group_size: Int32, stream: cuda.CUstream,
    ):
        self._launch_u8(
            gate_up, out_q_u8, out_scale_u8, out_scale_u8, group_size, Float32(0.0), Float32(0.0), stream
        )


class SiluFp8Uint8MIdxSm100(_ActivationFp8Uint8ExtBase):
    """SwiGLU + linear/swizzled uint8 UE8M0 FP8 with m_indices row skip."""

    def __init__(self, *, swizzled: bool = False, use_pdl: bool = True) -> None:
        super().__init__(act_mode="silu", swizzled=swizzled, has_m_indices=True, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self, gate_up: cute.Tensor, out_q_u8: cute.Tensor, out_scale_u8: cute.Tensor,
        m_indices: cute.Tensor, group_size: Int32, stream: cuda.CUstream,
    ):
        self._launch_u8(
            gate_up, out_q_u8, out_scale_u8, m_indices, group_size, Float32(0.0), Float32(0.0), stream
        )


# ---------------------------------------------------------------------------
# AOT compilation entrypoints & CuteAotSpec helpers
# ---------------------------------------------------------------------------


def _make_fake_activation_quant_tensors(*, swizzled: bool, has_m_indices: bool = False):
    """Symbolic fake tensors for gate_up [M, 2*D] -> (out_q_u8 [M, D], out_scale_u8[, m_indices])."""
    num_rows = cute.sym_int32()
    dim_out = cute.sym_int32(divisibility=32)
    dim_in = cute.sym_int32(divisibility=64)
    stride_in = cute.sym_int64()

    fake_gate_up = make_fake_tensor(
        cutlass.BFloat16, (num_rows, dim_in), stride=(stride_in, 1), assumed_align=16
    )
    fake_out_q = make_fake_compact_tensor(
        cutlass.Uint8, (num_rows, dim_out), stride_order=(1, 0), assumed_align=16
    )
    if swizzled:
        fake_out_scale = make_fake_compact_tensor(
            cutlass.Uint8, (cute.sym_int64(),), assumed_align=16
        )
    else:
        fake_out_scale = make_fake_compact_tensor(
            cutlass.Uint8, (num_rows, cute.sym_int32()), stride_order=(1, 0), assumed_align=1
        )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    if has_m_indices:
        fake_m_idx = make_fake_compact_tensor(Int32, (num_rows,), assumed_align=4)
        return fake_gate_up, fake_out_q, fake_out_scale, fake_m_idx, fake_stream
    return fake_gate_up, fake_out_q, fake_out_scale, fake_stream


def _make_fake_deepgemm_packed_tensors(*, has_m_indices: bool):
    """Symbolic fake tensors for DeepGEMM packed col-major scale (`out_scale.t()` [packs, M])."""
    num_rows = cute.sym_int32()
    dim_out = cute.sym_int32(divisibility=32)
    dim_in = cute.sym_int32(divisibility=64)
    stride_in = cute.sym_int64()
    packs_per_row = cute.sym_int32()
    scale_stride_k = cute.sym_int64()

    fake_gate_up = make_fake_tensor(
        cutlass.BFloat16, (num_rows, dim_in), stride=(stride_in, 1), assumed_align=16
    )
    fake_out_q = make_fake_compact_tensor(
        cutlass.Uint8, (num_rows, dim_out), stride_order=(1, 0), assumed_align=16
    )
    fake_out_scale_t = make_fake_tensor(
        Int32, (packs_per_row, num_rows), stride=(scale_stride_k, 1), assumed_align=4
    )
    fake_m_idx = (
        make_fake_compact_tensor(Int32, (num_rows,), assumed_align=4) if has_m_indices else None
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return fake_gate_up, fake_out_q, fake_out_scale_t, fake_m_idx, fake_stream


def compile_situ_and_mul_fp8_ext_sm100(
    arch_tag: str,
    *,
    has_linear_beta: bool = True,
    scale_layout: str = "deepgemm_packed",
    has_m_indices: bool = False,
    use_pdl: bool = True,
) -> Any:
    """Compile extended SiTU-GLU + UE8M0 FP8 kernel (`deepgemm_packed`, `linear_ext`, or swizzled+m_indices)."""
    opts = f"--enable-tvm-ffi --gpu-arch {arch_tag}"
    if scale_layout == "deepgemm_packed":
        fg, fq, fs_t, fm, stream = _make_fake_deepgemm_packed_tensors(has_m_indices=has_m_indices)
        if has_m_indices:
            return cute.compile(
                SituFp8DeepgemmPackedMIdxSm100(has_linear_beta=has_linear_beta, use_pdl=use_pdl),
                fg, fq, fs_t, fm, Int32(32), Float32(4.0), Float32(25.0), stream, options=opts,
            )
        return cute.compile(
            SituFp8DeepgemmPackedSm100(has_linear_beta=has_linear_beta, use_pdl=use_pdl),
            fg, fq, fs_t, Int32(32), Float32(4.0), Float32(25.0), stream, options=opts,
        )

    swizzled = scale_layout == "swizzle_32_4_4"
    if has_m_indices:
        fg, fq, fs, fm, stream = _make_fake_activation_quant_tensors(
            swizzled=swizzled, has_m_indices=True
        )
        return cute.compile(
            SituFp8Uint8MIdxSm100(has_linear_beta=has_linear_beta, swizzled=swizzled, use_pdl=use_pdl),
            fg, fq, fs, fm, Int32(32), Float32(4.0), Float32(25.0), stream, options=opts,
        )
    fg, fq, fs, stream = _make_fake_activation_quant_tensors(swizzled=False)
    return cute.compile(
        SituFp8LinearExtSm100(has_linear_beta=has_linear_beta, use_pdl=use_pdl),
        fg, fq, fs, Int32(128), Float32(4.0), Float32(25.0), stream, options=opts,
    )


def compile_silu_and_mul_fp8_ext_sm100(
    arch_tag: str,
    *,
    scale_layout: str = "deepgemm_packed",
    has_m_indices: bool = False,
    use_pdl: bool = True,
) -> Any:
    """Compile extended SwiGLU + UE8M0 FP8 kernel (`deepgemm_packed`, `linear_ext`, or swizzled+m_indices)."""
    opts = f"--enable-tvm-ffi --gpu-arch {arch_tag}"
    if scale_layout == "deepgemm_packed":
        fg, fq, fs_t, fm, stream = _make_fake_deepgemm_packed_tensors(has_m_indices=has_m_indices)
        if has_m_indices:
            return cute.compile(
                SiluFp8DeepgemmPackedMIdxSm100(use_pdl=use_pdl),
                fg, fq, fs_t, fm, Int32(32), stream, options=opts,
            )
        return cute.compile(
            SiluFp8DeepgemmPackedSm100(use_pdl=use_pdl),
            fg, fq, fs_t, Int32(32), stream, options=opts,
        )

    swizzled = scale_layout == "swizzle_32_4_4"
    if has_m_indices:
        fg, fq, fs, fm, stream = _make_fake_activation_quant_tensors(
            swizzled=swizzled, has_m_indices=True
        )
        return cute.compile(
            SiluFp8Uint8MIdxSm100(swizzled=swizzled, use_pdl=use_pdl),
            fg, fq, fs, fm, Int32(32), stream, options=opts,
        )
    fg, fq, fs, stream = _make_fake_activation_quant_tensors(swizzled=False)
    return cute.compile(
        SiluFp8LinearExtSm100(use_pdl=use_pdl),
        fg, fq, fs, Int32(128), stream, options=opts,
    )


def compile_situ_and_mul_mxfp8_quant_sm100(
    arch_tag: str,
    *,
    has_linear_beta: bool = True,
    swizzled: bool = False,
    has_valid_rows: bool = False,
    decode_threads: int = 64,
    prefill_threads: int = 256,
    v16_threads: int | None = None,
    use_pdl: bool = True,
) -> Any:
    """Compile SituAndMulMxfp8QuantSm100 (or ValidRows variant) with TVM-FFI ABI."""
    fg, fq, fs, stream = _make_fake_activation_quant_tensors(swizzled=swizzled)
    resolved_v16 = (256 if has_valid_rows else 128) if v16_threads is None else v16_threads
    opts = f"--enable-tvm-ffi --gpu-arch {arch_tag}"
    if has_valid_rows:
        fnvr = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
        return cute.compile(
            SituAndMulMxfp8QuantValidRowsSm100(
                has_linear_beta=has_linear_beta, swizzled=swizzled,
                decode_threads=decode_threads, prefill_threads=prefill_threads,
                v16_threads=resolved_v16, use_pdl=use_pdl,
            ),
            fg, fq, fs, Float32(4.0), Float32(25.0), fnvr, stream, options=opts,
        )
    return cute.compile(
        SituAndMulMxfp8QuantSm100(
            has_linear_beta=has_linear_beta, swizzled=swizzled,
            decode_threads=decode_threads, prefill_threads=prefill_threads,
            v16_threads=resolved_v16, use_pdl=use_pdl,
        ),
        fg, fq, fs, Float32(4.0), Float32(25.0), stream, options=opts,
    )


def compile_silu_and_mul_mxfp8_quant_sm100(
    arch_tag: str,
    *,
    swizzled: bool = False,
    has_valid_rows: bool = False,
    decode_threads: int = 64,
    prefill_threads: int = 256,
    v16_threads: int | None = None,
    use_pdl: bool = True,
) -> Any:
    """Compile SiluAndMulMxfp8QuantSm100 (or ValidRows variant) with TVM-FFI ABI."""
    fg, fq, fs, stream = _make_fake_activation_quant_tensors(swizzled=swizzled)
    resolved_v16 = (256 if has_valid_rows else 128) if v16_threads is None else v16_threads
    opts = f"--enable-tvm-ffi --gpu-arch {arch_tag}"
    if has_valid_rows:
        fnvr = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
        return cute.compile(
            SiluAndMulMxfp8QuantValidRowsSm100(
                swizzled=swizzled, decode_threads=decode_threads,
                prefill_threads=prefill_threads, v16_threads=resolved_v16, use_pdl=use_pdl,
            ),
            fg, fq, fs, fnvr, stream, options=opts,
        )
    return cute.compile(
        SiluAndMulMxfp8QuantSm100(
            swizzled=swizzled, decode_threads=decode_threads,
            prefill_threads=prefill_threads, v16_threads=resolved_v16, use_pdl=use_pdl,
        ),
        fg, fq, fs, stream, options=opts,
    )


def get_activation_quant_aot_specs() -> list[CuteAotSpec]:
    """Return 24 CuteAotSpec entries (9 base/valid_rows + 15 deepgemm_packed/linear_ext/m_indices)."""
    specs: list[CuteAotSpec] = []
    for lb in (True, False):
        lb_tag = "with linear_beta" if lb else "linear_beta=None"
        for sw in (False, True):
            sw_tag = "SWIZZLE_32_4_4 zero-padded" if sw else "linear"
            specs.append(
                CuteAotSpec(
                    op_name="situ_and_mul_mxfp8_quant",
                    static_key=canonicalize_key(dtype="bf16", has_linear_beta=lb, swizzled=sw),
                    compile_fn=partial(
                        compile_situ_and_mul_mxfp8_quant_sm100, has_linear_beta=lb, swizzled=sw
                    ),
                    description=(
                        f"Fused Kimi-K3.1 SiTU-GLU ({lb_tag}) + OCP MXFP8 (group=32, {sw_tag}), "
                        "dynamic SymInt (M, D%32==0, 2D row-strided), zero-SMEM 128b/256b + PDL"
                    ),
                )
            )
        specs.append(
            CuteAotSpec(
                op_name="situ_and_mul_mxfp8_quant",
                static_key=canonicalize_key(
                    dtype="bf16", has_linear_beta=lb, has_valid_rows=True, swizzled=True
                ),
                compile_fn=partial(
                    compile_situ_and_mul_mxfp8_quant_sm100,
                    has_linear_beta=lb, swizzled=True, has_valid_rows=True,
                ),
                description=(
                    f"Fused Kimi-K3.1 SiTU-GLU ({lb_tag}) + OCP MXFP8 (group=32, SWIZZLE_32_4_4), "
                    "device-scalar active-row early exit (num_valid_rows), CUDA Graph safe + PDL"
                ),
            )
        )
        for hm in (False, True):
            hm_tag = "+ m_indices skip" if hm else "dense"
            for layout_key, layout_arg in (("deepgemm_packed", "deepgemm_packed"), ("linear_ext", "linear")):
                specs.append(
                    CuteAotSpec(
                        op_name="situ_and_mul_mxfp8_quant",
                        static_key=canonicalize_key(
                            dtype="bf16", has_linear_beta=lb, scale_layout=layout_key, has_m_indices=hm
                        ),
                        compile_fn=partial(
                            compile_situ_and_mul_fp8_ext_sm100,
                            has_linear_beta=lb, scale_layout=layout_arg, has_m_indices=hm,
                        ),
                        description=(
                            f"Fused SiTU-GLU ({lb_tag}) + {layout_key} UE8M0 FP8 "
                            f"(group_size 32/128, {hm_tag}, PDL)"
                        ),
                    )
                )
        specs.append(
            CuteAotSpec(
                op_name="situ_and_mul_mxfp8_quant",
                static_key=canonicalize_key(
                    dtype="bf16", has_linear_beta=lb, has_m_indices=True, swizzled=True
                ),
                compile_fn=partial(
                    compile_situ_and_mul_fp8_ext_sm100,
                    has_linear_beta=lb, scale_layout="swizzle_32_4_4", has_m_indices=True,
                ),
                description=(
                    f"Fused SiTU-GLU ({lb_tag}) + OCP MXFP8 (group=32, SWIZZLE_32_4_4, m_indices skip, PDL)"
                ),
            )
        )

    for sw in (False, True):
        sw_tag = "SWIZZLE_32_4_4 zero-padded" if sw else "linear"
        specs.append(
            CuteAotSpec(
                op_name="silu_and_mul_mxfp8_quant",
                static_key=canonicalize_key(dtype="bf16", swizzled=sw),
                compile_fn=partial(compile_silu_and_mul_mxfp8_quant_sm100, swizzled=sw),
                description=(
                    f"Fused SwiGLU (silu_and_mul) + OCP MXFP8 (group=32, {sw_tag}), "
                    "dynamic SymInt (M, D%32==0, 2D row-strided), zero-SMEM 128b/256b + PDL"
                ),
            )
        )
    specs.append(
        CuteAotSpec(
            op_name="silu_and_mul_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16", has_valid_rows=True, swizzled=True),
            compile_fn=partial(
                compile_silu_and_mul_mxfp8_quant_sm100, swizzled=True, has_valid_rows=True
            ),
            description=(
                "Fused SwiGLU (silu_and_mul) + OCP MXFP8 (group=32, SWIZZLE_32_4_4), "
                "device-scalar active-row early exit (num_valid_rows), CUDA Graph safe + PDL"
            ),
        )
    )
    for hm in (False, True):
        hm_tag = "+ m_indices skip" if hm else "dense"
        for layout_key, layout_arg in (("deepgemm_packed", "deepgemm_packed"), ("linear_ext", "linear")):
            specs.append(
                CuteAotSpec(
                    op_name="silu_and_mul_mxfp8_quant",
                    static_key=canonicalize_key(
                        dtype="bf16", scale_layout=layout_key, has_m_indices=hm
                    ),
                    compile_fn=partial(
                        compile_silu_and_mul_fp8_ext_sm100, scale_layout=layout_arg, has_m_indices=hm
                    ),
                    description=(
                        f"Fused SwiGLU + {layout_key} UE8M0 FP8 (group_size 32/128, {hm_tag}, PDL)"
                    ),
                )
            )
    specs.append(
        CuteAotSpec(
            op_name="silu_and_mul_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16", has_m_indices=True, swizzled=True),
            compile_fn=partial(
                compile_silu_and_mul_fp8_ext_sm100, scale_layout="swizzle_32_4_4", has_m_indices=True
            ),
            description="Fused SwiGLU + OCP MXFP8 (group=32, SWIZZLE_32_4_4, m_indices skip, PDL)",
        )
    )
    return specs
