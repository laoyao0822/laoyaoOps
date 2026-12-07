"""Blackwell SM100/SM103 CuTe DSL kernels for fused activation + OCP MXFP8 quantization.

Implements two AOT-compilable TVM-FFI fused kernels targeting NVIDIA Blackwell (SM100/SM103):
  1. `SituAndMulMxfp8QuantSm100`: Kimi K3.1 Pro SiTU-GLU + OCP MXFP8 (group_size=32):
       gate_out = beta * tanh(gate / beta) * sigmoid(gate)
       up_out   = linear_beta * tanh(up / linear_beta)   (if has_linear_beta else up)
       y_f32    = gate_out * up_out
       (out_q, out_scale) = mxfp8_quant(y_f32)
  2. `SiluAndMulMxfp8QuantSm100`: Standard SwiGLU + OCP MXFP8 (group_size=32):
       y_f32    = gate * sigmoid(gate) * up
       (out_q, out_scale) = mxfp8_quant(y_f32)

Both kernels perform activation and MXFP8 quantization directly from FP32 registers in a
SINGLE HBM pass with zero intermediate BF16 materialization and zero shared memory:
  - Native Blackwell SFU PTX (`tanh.approx.f32`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`)
    matching `activation.py` bit-for-bit.
  - Exact bit-level OCP MXFP8 (`group_size=32`) UE8M0 scale factor (positive rounding with
    FP32 subnormals) and exact `inv_scale = 2^(127 - sf)` (including `sf=0 -> 2^127` and
    `sf=254 -> 2^-127`), packed via native `cvt.rn.satfinite.e4m3x2.f32`.
  - Zero-SMEM warp butterfly reductions:
      * 128-bit streaming mode (`v8`): 4 threads/group x 8 bf16 (`ld.global.v4.b32` with
        `L2::evict_first` + `L2::256B`), 2-step `width=4` butterfly reduction, 64-bit
        `st.global.v2.b32` coalesced FP8 writes.
      * 256-bit streaming mode (`v16`): 2 threads/group x 16 bf16 (`ld.global.v8.u32` with
        `L2::evict_first` + `L2::256B`), 1-step `width=2` butterfly reduction, 128-bit
        `st.global.v4.b32` coalesced FP8 writes for large aligned Prefill shapes.
  - Linear (`swizzled=False`) and Blackwell `SWIZZLE_32_4_4` (`swizzled=True`) UE8M0 scale
    layouts. In `swizzled=True` mode, the kernel strictly zero-pads ALL padding scale bytes
    (`r in [M, padded_m)` and `g in [G, padded_g)`) inside the same launch so callers can
    allocate `torch.empty` without an extra `cudaMemsetAsync`.
  - Flattened 1D group grid with host-precomputed `FastDivmodDivisorV2` (zero GPU integer
    division, 64-bit byte addressing, safe `M == 0` guard, 100% CUDA Graph compatible) and
    Programmatic Dependent Launch (`use_pdl=True`).

TVM-FFI ABI (stream auto-injected via TVM-FFI env stream):
  - `situ_and_mul_mxfp8_quant` (dense):
      fn(gate_up, out_q_u8, out_scale_u8, beta, linear_beta)
  - `situ_and_mul_mxfp8_quant` (`has_valid_rows=True`, `swizzled=True`, MoE active-row early exit):
      fn(gate_up, out_q_u8, out_scale_u8, beta, linear_beta, num_valid_rows)
  - `silu_and_mul_mxfp8_quant` (dense):
      fn(gate_up, out_q_u8, out_scale_u8)
  - `silu_and_mul_mxfp8_quant` (`has_valid_rows=True`, `swizzled=True`, MoE active-row early exit):
      fn(gate_up, out_q_u8, out_scale_u8, num_valid_rows)
  where:
    gate_up:        BF16 2D `[M, 2*D]`, stride `(S_in, 1)`, `S_in % 8 == 0`, `D % 32 == 0`, align 16
    out_q_u8:       Uint8 contiguous 2D `[M, D]` (`.view(torch.uint8)` of `float8_e4m3fn`), align 16
    out_scale_u8:   Uint8 contiguous 2D `[M, D // 32]` when `swizzled=False` (align 16);
                    Uint8 contiguous 1D `[padded_m * padded_g]` when `swizzled=True` (align 16),
                    where `padded_m = ceil(M / 128) * 128`, `padded_g = ceil((D // 32) / 4) * 4`.
    num_valid_rows: Int32 contiguous 1D `[1]` device scalar (`0 <= m_valid <= M`), align 4.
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
    load_bf16x16_evict_first,
    load_bf16x8_evict_first,
    ptr_to_i64,
)


# ---------------------------------------------------------------------------
# Blackwell SM100/SM103 SFU activation & OCP MXFP8 inline-PTX primitives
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
    """SiTU-GLU element in FP32 using native SM100 tanh.approx / ex2.approx.ftz / rcp.approx.ftz.

    Exact match to `activation.py`:
      (beta * tanh(g * inv_beta) * sigmoid(g)) * (linear_beta * tanh(u * inv_linear_beta))
    Constant 0fbfb8aa3b = -log2(e) = -1.4426950408889634f.
    """
    code = (
        "{ .reg .f32 tg, tu, ex, rc, z; "
        "mul.rn.f32 tg, $1, $4; tanh.approx.f32 tg, tg; "
        "mul.rn.f32 tu, $2, $6; tanh.approx.f32 tu, tu; "
        "mul.rn.f32 z, $1, 0fbfb8aa3b; ex2.approx.ftz.f32 ex, z; "
        "add.rn.f32 ex, ex, 0f3f800000; rcp.approx.ftz.f32 rc, ex; "
        "mul.rn.f32 z, $3, tg; mul.rn.f32 z, z, rc; "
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
    """SiTU-GLU element in FP32 without up softcap: (beta * tanh(g * inv_beta) * sigmoid(g)) * u."""
    code = (
        "{ .reg .f32 tg, ex, rc, z; "
        "mul.rn.f32 tg, $1, $4; tanh.approx.f32 tg, tg; "
        "mul.rn.f32 z, $1, 0fbfb8aa3b; ex2.approx.ftz.f32 ex, z; "
        "add.rn.f32 ex, ex, 0f3f800000; rcp.approx.ftz.f32 rc, ex; "
        "mul.rn.f32 z, $3, tg; mul.rn.f32 z, z, rc; "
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
    """SwiGLU element in FP32: (g * rcp.approx.ftz(1 + ex2.approx.ftz(-g * log2(e)))) * u."""
    code = (
        "{ .reg .f32 z, ex, rc; "
        "mul.rn.f32 z, $1, 0fbfb8aa3b; ex2.approx.ftz.f32 ex, z; "
        "add.rn.f32 ex, ex, 0f3f800000; rcp.approx.ftz.f32 rc, ex; "
        "mul.rn.f32 z, $1, rc; mul.rn.f32 $0, z, $2; }"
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
    """Compute exact OCP MXFP8 UE8M0 scale byte `sf` and exact `inv_scale = 2^(127 - sf)`.

    Matches bit-for-bit:
      normalized = amax * (1.0f / 448.0f)   (non-FTZ mul.rn.f32, 0x3b124925)
      bits = f32_to_u32(normalized)
      exponent = (bits >> 23) & 0xFF
      mantissa = bits & 0x7FFFFF
      bump = 1 if (mantissa != 0 and not (exponent == 0 and mantissa <= 0x400000)) else 0
      sf = 0 if (not (normalized > 0.0)) else min(exponent + bump, 254)
      inv_scale = u32_to_f32(0x00400000) if sf == 254 else u32_to_f32((254 - sf) << 23)
        (Note: for sf == 0, (254 - 0) << 23 == 0x7F000000 == 2^127 exact.)
    """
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
    ptr_addr: Int64,
    vals: Any,
    inv_scale: Float32,
    *,
    loc=None,
    ip=None,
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
    ptr_addr: Int64,
    vals: Any,
    inv_scale: Float32,
    *,
    loc=None,
    ip=None,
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


_VALID_ROWS_MAX_CTAS = 4736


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
# Shared scale-store & swizzled row-padding helpers
# ---------------------------------------------------------------------------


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
        # Zero any trailing column-padding bytes g in [G, padded_g) inside the same 4-byte quad.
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


# ---------------------------------------------------------------------------
# Fused SiTU-GLU + MXFP8 quantization kernel: SituAndMulMxfp8QuantSm100
# ---------------------------------------------------------------------------


class SituAndMulMxfp8QuantSm100:
    """Blackwell SM100/SM103 CuTe DSL fused kernel for `situ_and_mul_mxfp8_quant`.

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out_q_u8, out_scale_u8, beta, linear_beta)
    """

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
        self.has_linear_beta = has_linear_beta
        self.swizzled = swizzled
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.v16_threads = v16_threads
        self.decode_max_groups = decode_max_groups
        self.v16_min_groups = v16_min_groups
        self.use_pdl = use_pdl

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
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
            inv_beta = Float32(1.0) / beta
            inv_linear_beta = (
                Float32(1.0) / linear_beta
                if cutlass.const_expr(self.has_linear_beta)
                else Float32(0.0)
            )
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
                and ((stride_in & Int64(15)) == Int64(0))
                and ((base_in & Int64(31)) == Int64(0))
            )

            # Swizzled padding metadata (dead-code eliminated when swizzled=False).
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
                grid_x = n_main_ctas + n_pad_ctas
                self._kernel_v16(
                    gate_up,
                    out_q_u8,
                    out_scale_u8,
                    stride_in_bytes,
                    d_bytes_bf16,
                    d_bytes_u8,
                    M,
                    num_groups,
                    total_groups,
                    fdd_g,
                    n_main_ctas,
                    n_col_blocks,
                    g_last,
                    g_pad_rem,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                    beta,
                    inv_beta,
                    linear_beta,
                    inv_linear_beta,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.v16_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                if total_groups <= Int32(self.decode_max_groups):
                    groups_per_cta = self.decode_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    n_pad_ctas = (
                        (total_pad_quads + Int32(self.decode_threads - 1)) // Int32(self.decode_threads)
                        if cutlass.const_expr(self.swizzled)
                        else Int32(0)
                    )
                    grid_x = n_main_ctas + n_pad_ctas
                    self._kernel_v8_dec(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        total_groups,
                        fdd_g,
                        n_main_ctas,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        last_row_tile,
                        total_pad_quads,
                        fdd_pad_rows,
                        beta,
                        inv_beta,
                        linear_beta,
                        inv_linear_beta,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    groups_per_cta = self.prefill_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    n_pad_ctas = (
                        (total_pad_quads + Int32(self.prefill_threads - 1))
                        // Int32(self.prefill_threads)
                        if cutlass.const_expr(self.swizzled)
                        else Int32(0)
                    )
                    grid_x = n_main_ctas + n_pad_ctas
                    self._kernel_v8_pre(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        total_groups,
                        fdd_g,
                        n_main_ctas,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        last_row_tile,
                        total_pad_quads,
                        fdd_pad_rows,
                        beta,
                        inv_beta,
                        linear_beta,
                        inv_linear_beta,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _body_v8(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
        threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        is_main = bx < n_main_ctas if cutlass.const_expr(self.swizzled) else True
        if is_main:
            groups_per_cta = threads // 4
            group_id = bx * Int32(groups_per_cta) + (tx >> Int32(2))
            sub_lane = tx & Int32(3)
            in_bounds = group_id < total_groups
            safe_gid = group_id if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(8)
            in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.has_linear_beta):
                    y0 = _situ_f32_with_linear_beta(gs[0], us[0], beta, inv_beta, linear_beta, inv_linear_beta)
                    y1 = _situ_f32_with_linear_beta(gs[1], us[1], beta, inv_beta, linear_beta, inv_linear_beta)
                    y2 = _situ_f32_with_linear_beta(gs[2], us[2], beta, inv_beta, linear_beta, inv_linear_beta)
                    y3 = _situ_f32_with_linear_beta(gs[3], us[3], beta, inv_beta, linear_beta, inv_linear_beta)
                    y4 = _situ_f32_with_linear_beta(gs[4], us[4], beta, inv_beta, linear_beta, inv_linear_beta)
                    y5 = _situ_f32_with_linear_beta(gs[5], us[5], beta, inv_beta, linear_beta, inv_linear_beta)
                    y6 = _situ_f32_with_linear_beta(gs[6], us[6], beta, inv_beta, linear_beta, inv_linear_beta)
                    y7 = _situ_f32_with_linear_beta(gs[7], us[7], beta, inv_beta, linear_beta, inv_linear_beta)
                else:
                    y0 = _situ_f32_no_linear_beta(gs[0], us[0], beta, inv_beta)
                    y1 = _situ_f32_no_linear_beta(gs[1], us[1], beta, inv_beta)
                    y2 = _situ_f32_no_linear_beta(gs[2], us[2], beta, inv_beta)
                    y3 = _situ_f32_no_linear_beta(gs[3], us[3], beta, inv_beta)
                    y4 = _situ_f32_no_linear_beta(gs[4], us[4], beta, inv_beta)
                    y5 = _situ_f32_no_linear_beta(gs[5], us[5], beta, inv_beta)
                    y6 = _situ_f32_no_linear_beta(gs[6], us[6], beta, inv_beta)
                    y7 = _situ_f32_no_linear_beta(gs[7], us[7], beta, inv_beta)
                amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
            else:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            # All 32 warp lanes execute butterfly shuffles (zero divergence, zero SMEM).
            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        self.swizzled,
                    )
        else:
            if cutlass.const_expr(self.swizzled):
                _zero_pad_swizzled_rows(
                    base_scale,
                    bx,
                    tx,
                    n_main_ctas,
                    m_rows,
                    n_col_blocks,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                    threads,
                    self.use_pdl,
                )

    @cute.kernel
    def _kernel_v8_dec(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        self._body_v8(
            gate_up,
            out_q_u8,
            out_scale_u8,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            total_groups,
            fdd_g,
            n_main_ctas,
            n_col_blocks,
            g_last,
            g_pad_rem,
            last_row_tile,
            total_pad_quads,
            fdd_pad_rows,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.decode_threads,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        self._body_v8(
            gate_up,
            out_q_u8,
            out_scale_u8,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            total_groups,
            fdd_g,
            n_main_ctas,
            n_col_blocks,
            g_last,
            g_pad_rem,
            last_row_tile,
            total_pad_quads,
            fdd_pad_rows,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.prefill_threads,
        )

    @cute.kernel
    def _kernel_v16(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        is_main = bx < n_main_ctas if cutlass.const_expr(self.swizzled) else True
        if is_main:
            groups_per_cta = self.v16_threads // 2
            group_id = bx * Int32(groups_per_cta) + (tx >> Int32(1))
            sub_lane = tx & Int32(1)
            in_bounds = group_id < total_groups
            safe_gid = group_id if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(16)
            in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
                gs = load_bf16x16_evict_first(in_ptr)
                us = load_bf16x16_evict_first(in_ptr + d_bytes_bf16)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.has_linear_beta):
                    y0 = _situ_f32_with_linear_beta(gs[0], us[0], beta, inv_beta, linear_beta, inv_linear_beta)
                    y1 = _situ_f32_with_linear_beta(gs[1], us[1], beta, inv_beta, linear_beta, inv_linear_beta)
                    y2 = _situ_f32_with_linear_beta(gs[2], us[2], beta, inv_beta, linear_beta, inv_linear_beta)
                    y3 = _situ_f32_with_linear_beta(gs[3], us[3], beta, inv_beta, linear_beta, inv_linear_beta)
                    y4 = _situ_f32_with_linear_beta(gs[4], us[4], beta, inv_beta, linear_beta, inv_linear_beta)
                    y5 = _situ_f32_with_linear_beta(gs[5], us[5], beta, inv_beta, linear_beta, inv_linear_beta)
                    y6 = _situ_f32_with_linear_beta(gs[6], us[6], beta, inv_beta, linear_beta, inv_linear_beta)
                    y7 = _situ_f32_with_linear_beta(gs[7], us[7], beta, inv_beta, linear_beta, inv_linear_beta)
                    y8 = _situ_f32_with_linear_beta(gs[8], us[8], beta, inv_beta, linear_beta, inv_linear_beta)
                    y9 = _situ_f32_with_linear_beta(gs[9], us[9], beta, inv_beta, linear_beta, inv_linear_beta)
                    y10 = _situ_f32_with_linear_beta(gs[10], us[10], beta, inv_beta, linear_beta, inv_linear_beta)
                    y11 = _situ_f32_with_linear_beta(gs[11], us[11], beta, inv_beta, linear_beta, inv_linear_beta)
                    y12 = _situ_f32_with_linear_beta(gs[12], us[12], beta, inv_beta, linear_beta, inv_linear_beta)
                    y13 = _situ_f32_with_linear_beta(gs[13], us[13], beta, inv_beta, linear_beta, inv_linear_beta)
                    y14 = _situ_f32_with_linear_beta(gs[14], us[14], beta, inv_beta, linear_beta, inv_linear_beta)
                    y15 = _situ_f32_with_linear_beta(gs[15], us[15], beta, inv_beta, linear_beta, inv_linear_beta)
                else:
                    y0 = _situ_f32_no_linear_beta(gs[0], us[0], beta, inv_beta)
                    y1 = _situ_f32_no_linear_beta(gs[1], us[1], beta, inv_beta)
                    y2 = _situ_f32_no_linear_beta(gs[2], us[2], beta, inv_beta)
                    y3 = _situ_f32_no_linear_beta(gs[3], us[3], beta, inv_beta)
                    y4 = _situ_f32_no_linear_beta(gs[4], us[4], beta, inv_beta)
                    y5 = _situ_f32_no_linear_beta(gs[5], us[5], beta, inv_beta)
                    y6 = _situ_f32_no_linear_beta(gs[6], us[6], beta, inv_beta)
                    y7 = _situ_f32_no_linear_beta(gs[7], us[7], beta, inv_beta)
                    y8 = _situ_f32_no_linear_beta(gs[8], us[8], beta, inv_beta)
                    y9 = _situ_f32_no_linear_beta(gs[9], us[9], beta, inv_beta)
                    y10 = _situ_f32_no_linear_beta(gs[10], us[10], beta, inv_beta)
                    y11 = _situ_f32_no_linear_beta(gs[11], us[11], beta, inv_beta)
                    y12 = _situ_f32_no_linear_beta(gs[12], us[12], beta, inv_beta)
                    y13 = _situ_f32_no_linear_beta(gs[13], us[13], beta, inv_beta)
                    y14 = _situ_f32_no_linear_beta(gs[14], us[14], beta, inv_beta)
                    y15 = _situ_f32_no_linear_beta(gs[15], us[15], beta, inv_beta)
                amax_lo = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
                amax_hi = _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15))
                amax = _max_f32(amax_lo, amax_hi)
            else:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            # 1-step width=2 butterfly reduction across pair of lanes (zero SMEM, zero divergence).
            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x16(
                    out_q_ptr,
                    (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                    inv_scale,
                )
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        self.swizzled,
                    )
        else:
            if cutlass.const_expr(self.swizzled):
                _zero_pad_swizzled_rows(
                    base_scale,
                    bx,
                    tx,
                    n_main_ctas,
                    m_rows,
                    n_col_blocks,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                    self.v16_threads,
                    self.use_pdl,
                )


# ---------------------------------------------------------------------------
# Fused SwiGLU + MXFP8 quantization kernel: SiluAndMulMxfp8QuantSm100
# ---------------------------------------------------------------------------


class SiluAndMulMxfp8QuantSm100:
    """Blackwell SM100/SM103 CuTe DSL fused kernel for `silu_and_mul_mxfp8_quant`.

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out_q_u8, out_scale_u8)
    """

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
        self.swizzled = swizzled
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.v16_threads = v16_threads
        self.decode_max_groups = decode_max_groups
        self.v16_min_groups = v16_min_groups
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = Int32(gate_up.shape[0])
        D = Int32(out_q_u8.shape[1])
        if M > Int32(0) and D > Int32(0):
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
                and ((stride_in & Int64(15)) == Int64(0))
                and ((base_in & Int64(31)) == Int64(0))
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
                grid_x = n_main_ctas + n_pad_ctas
                self._kernel_v16(
                    gate_up,
                    out_q_u8,
                    out_scale_u8,
                    stride_in_bytes,
                    d_bytes_bf16,
                    d_bytes_u8,
                    M,
                    num_groups,
                    total_groups,
                    fdd_g,
                    n_main_ctas,
                    n_col_blocks,
                    g_last,
                    g_pad_rem,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.v16_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                if total_groups <= Int32(self.decode_max_groups):
                    groups_per_cta = self.decode_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    n_pad_ctas = (
                        (total_pad_quads + Int32(self.decode_threads - 1)) // Int32(self.decode_threads)
                        if cutlass.const_expr(self.swizzled)
                        else Int32(0)
                    )
                    grid_x = n_main_ctas + n_pad_ctas
                    self._kernel_v8_dec(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        total_groups,
                        fdd_g,
                        n_main_ctas,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        last_row_tile,
                        total_pad_quads,
                        fdd_pad_rows,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    groups_per_cta = self.prefill_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    n_pad_ctas = (
                        (total_pad_quads + Int32(self.prefill_threads - 1))
                        // Int32(self.prefill_threads)
                        if cutlass.const_expr(self.swizzled)
                        else Int32(0)
                    )
                    grid_x = n_main_ctas + n_pad_ctas
                    self._kernel_v8_pre(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        total_groups,
                        fdd_g,
                        n_main_ctas,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        last_row_tile,
                        total_pad_quads,
                        fdd_pad_rows,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _body_v8(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
        threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        is_main = bx < n_main_ctas if cutlass.const_expr(self.swizzled) else True
        if is_main:
            groups_per_cta = threads // 4
            group_id = bx * Int32(groups_per_cta) + (tx >> Int32(2))
            sub_lane = tx & Int32(3)
            in_bounds = group_id < total_groups
            safe_gid = group_id if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(8)
            in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                y0 = _silu_f32(gs[0], us[0])
                y1 = _silu_f32(gs[1], us[1])
                y2 = _silu_f32(gs[2], us[2])
                y3 = _silu_f32(gs[3], us[3])
                y4 = _silu_f32(gs[4], us[4])
                y5 = _silu_f32(gs[5], us[5])
                y6 = _silu_f32(gs[6], us[6])
                y7 = _silu_f32(gs[7], us[7])
                amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
            else:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        self.swizzled,
                    )
        else:
            if cutlass.const_expr(self.swizzled):
                _zero_pad_swizzled_rows(
                    base_scale,
                    bx,
                    tx,
                    n_main_ctas,
                    m_rows,
                    n_col_blocks,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                    threads,
                    self.use_pdl,
                )

    @cute.kernel
    def _kernel_v8_dec(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        self._body_v8(
            gate_up,
            out_q_u8,
            out_scale_u8,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            total_groups,
            fdd_g,
            n_main_ctas,
            n_col_blocks,
            g_last,
            g_pad_rem,
            last_row_tile,
            total_pad_quads,
            fdd_pad_rows,
            self.decode_threads,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        self._body_v8(
            gate_up,
            out_q_u8,
            out_scale_u8,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            total_groups,
            fdd_g,
            n_main_ctas,
            n_col_blocks,
            g_last,
            g_pad_rem,
            last_row_tile,
            total_pad_quads,
            fdd_pad_rows,
            self.prefill_threads,
        )

    @cute.kernel
    def _kernel_v16(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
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
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        base_scale = ptr_to_i64(out_scale_u8.iterator)

        is_main = bx < n_main_ctas if cutlass.const_expr(self.swizzled) else True
        if is_main:
            groups_per_cta = self.v16_threads // 2
            group_id = bx * Int32(groups_per_cta) + (tx >> Int32(1))
            sub_lane = tx & Int32(1)
            in_bounds = group_id < total_groups
            safe_gid = group_id if in_bounds else Int32(0)
            row, g = divmod(safe_gid, fdd_g)
            row64 = Int64(row)
            col_elem = Int64(g) * Int64(32) + Int64(sub_lane) * Int64(16)
            in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_elem * Int64(2)
            out_q_ptr = ptr_to_i64(out_q_u8.iterator) + row64 * d_bytes_u8 + col_elem

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
                gs = load_bf16x16_evict_first(in_ptr)
                us = load_bf16x16_evict_first(in_ptr + d_bytes_bf16)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                y0 = _silu_f32(gs[0], us[0])
                y1 = _silu_f32(gs[1], us[1])
                y2 = _silu_f32(gs[2], us[2])
                y3 = _silu_f32(gs[3], us[3])
                y4 = _silu_f32(gs[4], us[4])
                y5 = _silu_f32(gs[5], us[5])
                y6 = _silu_f32(gs[6], us[6])
                y7 = _silu_f32(gs[7], us[7])
                y8 = _silu_f32(gs[8], us[8])
                y9 = _silu_f32(gs[9], us[9])
                y10 = _silu_f32(gs[10], us[10])
                y11 = _silu_f32(gs[11], us[11])
                y12 = _silu_f32(gs[12], us[12])
                y13 = _silu_f32(gs[13], us[13])
                y14 = _silu_f32(gs[14], us[14])
                y15 = _silu_f32(gs[15], us[15])
                amax_lo = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
                amax_hi = _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15))
                amax = _max_f32(amax_lo, amax_hi)
            else:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x16(
                    out_q_ptr,
                    (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                    inv_scale,
                )
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        self.swizzled,
                    )
        else:
            if cutlass.const_expr(self.swizzled):
                _zero_pad_swizzled_rows(
                    base_scale,
                    bx,
                    tx,
                    n_main_ctas,
                    m_rows,
                    n_col_blocks,
                    last_row_tile,
                    total_pad_quads,
                    fdd_pad_rows,
                    self.v16_threads,
                    self.use_pdl,
                )


# ---------------------------------------------------------------------------
# Active-Row Early-Exit Variants (`has_valid_rows=True`) for MoE Prefill
# ---------------------------------------------------------------------------


@cute.jit
def _body_v8_valid_rows(
    gate_up: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_scale_u8: cute.Tensor,
    num_valid_rows: cute.Tensor,
    stride_in_bytes: Int64,
    d_bytes_bf16: Int64,
    d_bytes_u8: Int64,
    m_rows: Int32,
    num_groups: Int32,
    fdd_g: cute.FastDivmodDivisorV2,
    n_col_blocks: Int32,
    g_last: Int32,
    g_pad_rem: Int32,
    grid_x: Int32,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str],
    swizzled: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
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
                if cutlass.const_expr(act_mode == "situ_lb"):
                    y0 = _situ_f32_with_linear_beta(gs[0], us[0], beta, inv_beta, linear_beta, inv_linear_beta)
                    y1 = _situ_f32_with_linear_beta(gs[1], us[1], beta, inv_beta, linear_beta, inv_linear_beta)
                    y2 = _situ_f32_with_linear_beta(gs[2], us[2], beta, inv_beta, linear_beta, inv_linear_beta)
                    y3 = _situ_f32_with_linear_beta(gs[3], us[3], beta, inv_beta, linear_beta, inv_linear_beta)
                    y4 = _situ_f32_with_linear_beta(gs[4], us[4], beta, inv_beta, linear_beta, inv_linear_beta)
                    y5 = _situ_f32_with_linear_beta(gs[5], us[5], beta, inv_beta, linear_beta, inv_linear_beta)
                    y6 = _situ_f32_with_linear_beta(gs[6], us[6], beta, inv_beta, linear_beta, inv_linear_beta)
                    y7 = _situ_f32_with_linear_beta(gs[7], us[7], beta, inv_beta, linear_beta, inv_linear_beta)
                elif cutlass.const_expr(act_mode == "situ_nolb"):
                    y0 = _situ_f32_no_linear_beta(gs[0], us[0], beta, inv_beta)
                    y1 = _situ_f32_no_linear_beta(gs[1], us[1], beta, inv_beta)
                    y2 = _situ_f32_no_linear_beta(gs[2], us[2], beta, inv_beta)
                    y3 = _situ_f32_no_linear_beta(gs[3], us[3], beta, inv_beta)
                    y4 = _situ_f32_no_linear_beta(gs[4], us[4], beta, inv_beta)
                    y5 = _situ_f32_no_linear_beta(gs[5], us[5], beta, inv_beta)
                    y6 = _situ_f32_no_linear_beta(gs[6], us[6], beta, inv_beta)
                    y7 = _situ_f32_no_linear_beta(gs[7], us[7], beta, inv_beta)
                else:
                    y0 = _silu_f32(gs[0], us[0])
                    y1 = _silu_f32(gs[1], us[1])
                    y2 = _silu_f32(gs[2], us[2])
                    y3 = _silu_f32(gs[3], us[3])
                    y4 = _silu_f32(gs[4], us[4])
                    y5 = _silu_f32(gs[5], us[5])
                    y6 = _silu_f32(gs[6], us[6])
                    y7 = _silu_f32(gs[7], us[7])
                amax = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))

            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x8(out_q_ptr, (y0, y1, y2, y3, y4, y5, y6, y7), inv_scale)
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        swizzled,
                    )
            gid_base = gid_base + step_groups

        if cutlass.const_expr(swizzled):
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

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _body_v16_valid_rows(
    gate_up: cute.Tensor,
    out_q_u8: cute.Tensor,
    out_scale_u8: cute.Tensor,
    num_valid_rows: cute.Tensor,
    stride_in_bytes: Int64,
    d_bytes_bf16: Int64,
    d_bytes_u8: Int64,
    m_rows: Int32,
    num_groups: Int32,
    fdd_g: cute.FastDivmodDivisorV2,
    n_col_blocks: Int32,
    g_last: Int32,
    g_pad_rem: Int32,
    grid_x: Int32,
    beta: Float32,
    inv_beta: Float32,
    linear_beta: Float32,
    inv_linear_beta: Float32,
    act_mode: cutlass.Constexpr[str],
    swizzled: cutlass.Constexpr[bool],
    threads: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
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
                gs = load_bf16x16_evict_first(in_ptr)
                us = load_bf16x16_evict_first(in_ptr + d_bytes_bf16)
                if cutlass.const_expr(act_mode == "situ_lb"):
                    y0 = _situ_f32_with_linear_beta(gs[0], us[0], beta, inv_beta, linear_beta, inv_linear_beta)
                    y1 = _situ_f32_with_linear_beta(gs[1], us[1], beta, inv_beta, linear_beta, inv_linear_beta)
                    y2 = _situ_f32_with_linear_beta(gs[2], us[2], beta, inv_beta, linear_beta, inv_linear_beta)
                    y3 = _situ_f32_with_linear_beta(gs[3], us[3], beta, inv_beta, linear_beta, inv_linear_beta)
                    y4 = _situ_f32_with_linear_beta(gs[4], us[4], beta, inv_beta, linear_beta, inv_linear_beta)
                    y5 = _situ_f32_with_linear_beta(gs[5], us[5], beta, inv_beta, linear_beta, inv_linear_beta)
                    y6 = _situ_f32_with_linear_beta(gs[6], us[6], beta, inv_beta, linear_beta, inv_linear_beta)
                    y7 = _situ_f32_with_linear_beta(gs[7], us[7], beta, inv_beta, linear_beta, inv_linear_beta)
                    y8 = _situ_f32_with_linear_beta(gs[8], us[8], beta, inv_beta, linear_beta, inv_linear_beta)
                    y9 = _situ_f32_with_linear_beta(gs[9], us[9], beta, inv_beta, linear_beta, inv_linear_beta)
                    y10 = _situ_f32_with_linear_beta(gs[10], us[10], beta, inv_beta, linear_beta, inv_linear_beta)
                    y11 = _situ_f32_with_linear_beta(gs[11], us[11], beta, inv_beta, linear_beta, inv_linear_beta)
                    y12 = _situ_f32_with_linear_beta(gs[12], us[12], beta, inv_beta, linear_beta, inv_linear_beta)
                    y13 = _situ_f32_with_linear_beta(gs[13], us[13], beta, inv_beta, linear_beta, inv_linear_beta)
                    y14 = _situ_f32_with_linear_beta(gs[14], us[14], beta, inv_beta, linear_beta, inv_linear_beta)
                    y15 = _situ_f32_with_linear_beta(gs[15], us[15], beta, inv_beta, linear_beta, inv_linear_beta)
                elif cutlass.const_expr(act_mode == "situ_nolb"):
                    y0 = _situ_f32_no_linear_beta(gs[0], us[0], beta, inv_beta)
                    y1 = _situ_f32_no_linear_beta(gs[1], us[1], beta, inv_beta)
                    y2 = _situ_f32_no_linear_beta(gs[2], us[2], beta, inv_beta)
                    y3 = _situ_f32_no_linear_beta(gs[3], us[3], beta, inv_beta)
                    y4 = _situ_f32_no_linear_beta(gs[4], us[4], beta, inv_beta)
                    y5 = _situ_f32_no_linear_beta(gs[5], us[5], beta, inv_beta)
                    y6 = _situ_f32_no_linear_beta(gs[6], us[6], beta, inv_beta)
                    y7 = _situ_f32_no_linear_beta(gs[7], us[7], beta, inv_beta)
                    y8 = _situ_f32_no_linear_beta(gs[8], us[8], beta, inv_beta)
                    y9 = _situ_f32_no_linear_beta(gs[9], us[9], beta, inv_beta)
                    y10 = _situ_f32_no_linear_beta(gs[10], us[10], beta, inv_beta)
                    y11 = _situ_f32_no_linear_beta(gs[11], us[11], beta, inv_beta)
                    y12 = _situ_f32_no_linear_beta(gs[12], us[12], beta, inv_beta)
                    y13 = _situ_f32_no_linear_beta(gs[13], us[13], beta, inv_beta)
                    y14 = _situ_f32_no_linear_beta(gs[14], us[14], beta, inv_beta)
                    y15 = _situ_f32_no_linear_beta(gs[15], us[15], beta, inv_beta)
                else:
                    y0 = _silu_f32(gs[0], us[0])
                    y1 = _silu_f32(gs[1], us[1])
                    y2 = _silu_f32(gs[2], us[2])
                    y3 = _silu_f32(gs[3], us[3])
                    y4 = _silu_f32(gs[4], us[4])
                    y5 = _silu_f32(gs[5], us[5])
                    y6 = _silu_f32(gs[6], us[6])
                    y7 = _silu_f32(gs[7], us[7])
                    y8 = _silu_f32(gs[8], us[8])
                    y9 = _silu_f32(gs[9], us[9])
                    y10 = _silu_f32(gs[10], us[10])
                    y11 = _silu_f32(gs[11], us[11])
                    y12 = _silu_f32(gs[12], us[12])
                    y13 = _silu_f32(gs[13], us[13])
                    y14 = _silu_f32(gs[14], us[14])
                    y15 = _silu_f32(gs[15], us[15])
                amax_lo = _absmax8_f32((y0, y1, y2, y3, y4, y5, y6, y7))
                amax_hi = _absmax8_f32((y8, y9, y10, y11, y12, y13, y14, y15))
                amax = _max_f32(amax_lo, amax_hi)

            amax = _max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))

            if in_bounds:
                sf_u32, inv_scale = _ue8m0_from_amax(amax)
                _quant_store_e4m3x16(
                    out_q_ptr,
                    (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15),
                    inv_scale,
                )
                if sub_lane == Int32(0):
                    _store_scale_group(
                        base_scale,
                        row,
                        g,
                        num_groups,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        sf_u32,
                        swizzled,
                    )
            gid_base = gid_base + step_groups

        if cutlass.const_expr(swizzled):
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
            inv_beta = (
                Float32(1.0) / beta
                if cutlass.const_expr(self.act_mode != "silu")
                else Float32(0.0)
            )
            inv_linear_beta = (
                Float32(1.0) / linear_beta
                if cutlass.const_expr(self.act_mode == "situ_lb")
                else Float32(0.0)
            )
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
                and ((stride_in & Int64(15)) == Int64(0))
                and ((base_in & Int64(31)) == Int64(0))
            )

            n_col_blocks = (num_groups + Int32(3)) >> Int32(2)
            padded_g = n_col_blocks << Int32(2)
            g_pad_rem = padded_g - num_groups
            g_last = num_groups - Int32(1)

            if use_v16:
                groups_per_cta = self.v16_threads // 2
                n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                grid_x = (
                    n_main_ctas
                    if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS)
                    else Int32(_VALID_ROWS_MAX_CTAS)
                )
                self._kernel_v16(
                    gate_up,
                    out_q_u8,
                    out_scale_u8,
                    num_valid_rows,
                    stride_in_bytes,
                    d_bytes_bf16,
                    d_bytes_u8,
                    M,
                    num_groups,
                    fdd_g,
                    n_col_blocks,
                    g_last,
                    g_pad_rem,
                    grid_x,
                    beta,
                    inv_beta,
                    linear_beta,
                    inv_linear_beta,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.v16_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                if total_groups <= Int32(self.decode_max_groups):
                    groups_per_cta = self.decode_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    grid_x = (
                        n_main_ctas
                        if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS)
                        else Int32(_VALID_ROWS_MAX_CTAS)
                    )
                    self._kernel_v8_dec(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        num_valid_rows,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        fdd_g,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        grid_x,
                        beta,
                        inv_beta,
                        linear_beta,
                        inv_linear_beta,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    groups_per_cta = self.prefill_threads // 4
                    n_main_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    grid_x = (
                        n_main_ctas
                        if n_main_ctas < Int32(_VALID_ROWS_MAX_CTAS)
                        else Int32(_VALID_ROWS_MAX_CTAS)
                    )
                    self._kernel_v8_pre(
                        gate_up,
                        out_q_u8,
                        out_scale_u8,
                        num_valid_rows,
                        stride_in_bytes,
                        d_bytes_bf16,
                        d_bytes_u8,
                        M,
                        num_groups,
                        fdd_g,
                        n_col_blocks,
                        g_last,
                        g_pad_rem,
                        grid_x,
                        beta,
                        inv_beta,
                        linear_beta,
                        inv_linear_beta,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.kernel
    def _kernel_v8_dec(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor,
        stride_in_bytes: Int64,
        d_bytes_bf16: Int64,
        d_bytes_u8: Int64,
        m_rows: Int32,
        num_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32,
        g_last: Int32,
        g_pad_rem: Int32,
        grid_x: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        _body_v8_valid_rows(
            gate_up,
            out_q_u8,
            out_scale_u8,
            num_valid_rows,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            fdd_g,
            n_col_blocks,
            g_last,
            g_pad_rem,
            grid_x,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.act_mode,
            self.swizzled,
            self.decode_threads,
            self.use_pdl,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor,
        stride_in_bytes: Int64,
        d_bytes_bf16: Int64,
        d_bytes_u8: Int64,
        m_rows: Int32,
        num_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32,
        g_last: Int32,
        g_pad_rem: Int32,
        grid_x: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        _body_v8_valid_rows(
            gate_up,
            out_q_u8,
            out_scale_u8,
            num_valid_rows,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            fdd_g,
            n_col_blocks,
            g_last,
            g_pad_rem,
            grid_x,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.act_mode,
            self.swizzled,
            self.prefill_threads,
            self.use_pdl,
        )

    @cute.kernel
    def _kernel_v16(
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor,
        stride_in_bytes: Int64,
        d_bytes_bf16: Int64,
        d_bytes_u8: Int64,
        m_rows: Int32,
        num_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        n_col_blocks: Int32,
        g_last: Int32,
        g_pad_rem: Int32,
        grid_x: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        _body_v16_valid_rows(
            gate_up,
            out_q_u8,
            out_scale_u8,
            num_valid_rows,
            stride_in_bytes,
            d_bytes_bf16,
            d_bytes_u8,
            m_rows,
            num_groups,
            fdd_g,
            n_col_blocks,
            g_last,
            g_pad_rem,
            grid_x,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.act_mode,
            self.swizzled,
            self.v16_threads,
            self.use_pdl,
        )


class SituAndMulMxfp8QuantValidRowsSm100(_ActivationMxfp8QuantValidRowsBase):
    """Active-row early-exit variant of `situ_and_mul_mxfp8_quant` (CUDA Graph safe).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out_q_u8, out_scale_u8, beta, linear_beta, num_valid_rows)
    """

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
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        beta: Float32,
        linear_beta: Float32,
        num_valid_rows: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self._launch_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows, beta, linear_beta, stream
        )


class SiluAndMulMxfp8QuantValidRowsSm100(_ActivationMxfp8QuantValidRowsBase):
    """Active-row early-exit variant of `silu_and_mul_mxfp8_quant` (CUDA Graph safe).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out_q_u8, out_scale_u8, num_valid_rows)
    """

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
        self,
        gate_up: cute.Tensor,
        out_q_u8: cute.Tensor,
        out_scale_u8: cute.Tensor,
        num_valid_rows: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self._launch_valid_rows(
            gate_up, out_q_u8, out_scale_u8, num_valid_rows, Float32(0.0), Float32(0.0), stream
        )


# ---------------------------------------------------------------------------
# AOT compilation entrypoints & CuteAotSpec helpers
# ---------------------------------------------------------------------------


def _make_fake_activation_quant_tensors(*, swizzled: bool):
    """Symbolic fake tensors for gate_up [M, 2*D] -> (out_q_u8 [M, D], out_scale_u8)."""
    num_rows = cute.sym_int32()
    dim_out = cute.sym_int32(divisibility=32)
    dim_in = cute.sym_int32(divisibility=64)
    stride_in = cute.sym_int64()

    fake_gate_up = make_fake_tensor(
        cutlass.BFloat16,
        (num_rows, dim_in),
        stride=(stride_in, 1),
        assumed_align=16,
    )
    fake_out_q = make_fake_compact_tensor(
        cutlass.Uint8,
        (num_rows, dim_out),
        stride_order=(1, 0),
        assumed_align=16,
    )
    if swizzled:
        scale_numel = cute.sym_int64()
        fake_out_scale = make_fake_compact_tensor(
            cutlass.Uint8,
            (scale_numel,),
            assumed_align=16,
        )
    else:
        num_groups = cute.sym_int32()
        fake_out_scale = make_fake_compact_tensor(
            cutlass.Uint8,
            (num_rows, num_groups),
            stride_order=(1, 0),
            assumed_align=1,
        )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return fake_gate_up, fake_out_q, fake_out_scale, fake_stream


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
    fake_gate_up, fake_out_q, fake_out_scale, fake_stream = _make_fake_activation_quant_tensors(
        swizzled=swizzled
    )
    resolved_v16_threads = (256 if has_valid_rows else 128) if v16_threads is None else v16_threads
    if has_valid_rows:
        fake_num_valid = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
        return cute.compile(
            SituAndMulMxfp8QuantValidRowsSm100(
                has_linear_beta=has_linear_beta,
                swizzled=swizzled,
                decode_threads=decode_threads,
                prefill_threads=prefill_threads,
                v16_threads=resolved_v16_threads,
                use_pdl=use_pdl,
            ),
            fake_gate_up,
            fake_out_q,
            fake_out_scale,
            Float32(4.0),
            Float32(25.0),
            fake_num_valid,
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    return cute.compile(
        SituAndMulMxfp8QuantSm100(
            has_linear_beta=has_linear_beta,
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=resolved_v16_threads,
            use_pdl=use_pdl,
        ),
        fake_gate_up,
        fake_out_q,
        fake_out_scale,
        Float32(4.0),
        Float32(25.0),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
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
    fake_gate_up, fake_out_q, fake_out_scale, fake_stream = _make_fake_activation_quant_tensors(
        swizzled=swizzled
    )
    resolved_v16_threads = (256 if has_valid_rows else 128) if v16_threads is None else v16_threads
    if has_valid_rows:
        fake_num_valid = make_fake_compact_tensor(Int32, (1,), assumed_align=4)
        return cute.compile(
            SiluAndMulMxfp8QuantValidRowsSm100(
                swizzled=swizzled,
                decode_threads=decode_threads,
                prefill_threads=prefill_threads,
                v16_threads=resolved_v16_threads,
                use_pdl=use_pdl,
            ),
            fake_gate_up,
            fake_out_q,
            fake_out_scale,
            fake_num_valid,
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    return cute.compile(
        SiluAndMulMxfp8QuantSm100(
            swizzled=swizzled,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            v16_threads=resolved_v16_threads,
            use_pdl=use_pdl,
        ),
        fake_gate_up,
        fake_out_q,
        fake_out_scale,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_activation_quant_aot_specs() -> list[CuteAotSpec]:
    """Return 9 CuteAotSpec entries (6 dense + 3 `has_valid_rows=True` MoE prefill specs)."""
    specs: list[CuteAotSpec] = []
    for lb in (True, False):
        lb_tag = "with up softcap (linear_beta)" if lb else "without up softcap (linear_beta=None)"
        for sw in (False, True):
            sw_tag = "SWIZZLE_32_4_4 zero-padded" if sw else "linear"
            specs.append(
                CuteAotSpec(
                    op_name="situ_and_mul_mxfp8_quant",
                    static_key=canonicalize_key(dtype="bf16", has_linear_beta=lb, swizzled=sw),
                    compile_fn=partial(
                        compile_situ_and_mul_mxfp8_quant_sm100,
                        has_linear_beta=lb,
                        swizzled=sw,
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
                    has_linear_beta=lb,
                    swizzled=True,
                    has_valid_rows=True,
                ),
                description=(
                    f"Fused Kimi-K3.1 SiTU-GLU ({lb_tag}) + OCP MXFP8 (group=32, SWIZZLE_32_4_4), "
                    "device-scalar active-row early exit (num_valid_rows), CUDA Graph safe + PDL"
                ),
            )
        )
    for sw in (False, True):
        sw_tag = "SWIZZLE_32_4_4 zero-padded" if sw else "linear"
        specs.append(
            CuteAotSpec(
                op_name="silu_and_mul_mxfp8_quant",
                static_key=canonicalize_key(dtype="bf16", swizzled=sw),
                compile_fn=partial(
                    compile_silu_and_mul_mxfp8_quant_sm100,
                    swizzled=sw,
                ),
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
                compile_silu_and_mul_mxfp8_quant_sm100,
                swizzled=True,
                has_valid_rows=True,
            ),
            description=(
                "Fused SwiGLU (silu_and_mul) + OCP MXFP8 (group=32, SWIZZLE_32_4_4), "
                "device-scalar active-row early exit (num_valid_rows), CUDA Graph safe + PDL"
            ),
        )
    )
    return specs
