"""Blackwell SM100/SM103 CuTe DSL kernels for MXFP8 and Dynamic FP8 quantization.

Implements AOT-compilable TVM-FFI kernels targeting NVIDIA Blackwell (SM100/SM103):

1. `Mxfp8QuantSm100` (`op_name="mxfp8_quant"`):
   OCP MXFP8 quantization (`group_size=32`, E4M3FN payload + UE8M0 power-of-2 scale).
   - Specializations: `in_dtype in ("bf16", "fp32")` x `swizzled in (False, True)` (4 symbols).
   - Runtime TVM-FFI ABI (stream auto-injected via TVM-FFI env stream):
       `fn(x, out_q_u8, out_scale_u8)`
     where:
       * `x`: 2D `[M, K]` (`bf16` or `fp32`), stride `(S_x, 1)` (`S_x % 8 == 0` for bf16,
         `S_x % 4 == 0` for fp32), `K > 0, K % 32 == 0`, any `M >= 0`, 16B aligned.
       * `out_q_u8`: contiguous 2D `[M, K]` `uint8` (zero-copy `.view(torch.uint8)` of
         `torch.float8_e4m3fn`), 16B aligned.
       * `out_scale_u8`:
           - `swizzled=False`: contiguous 2D `[M, K // 32]` `uint8`.
           - `swizzled=True`:  contiguous 1D `[padded_m * padded_g]` `uint8` in Blackwell
             `tcgen05` / cuBLASLt `SWIZZLE_32_4_4` 128x4 layout (pass `.view(-1)` for a
             2D `[padded_m, padded_g]` buffer), 16B aligned. All padding bytes
             (`r in [M, padded_m)` or `g in [K // 32, padded_g)`) are zeroed in-kernel,
             so callers can allocate with `torch.empty` without an extra memset launch.
   - Exact bit-level UE8M0 scale & `inv_scale` matching `situ_and_mul_mxfp8_quant` bit-for-bit.

2. `Fp8QuantGroupSm100` & `Fp8QuantPerTokenSm100` (`op_name="fp8_quant"`):
   Dynamic per-token-group (`mode="group"`) and per-token (`mode="per_token"`) FP8 E4M3FN
   quantization with optional UE8M0 power-of-2 scale rounding (`scale_ue8m0 != 0`).
   - Specializations: `in_dtype in ("bf16", "fp32")` x `mode in ("group", "per_token")` (4 symbols).
   - Runtime TVM-FFI ABI (stream auto-injected via TVM-FFI env stream):
       * `mode="group"`:     `fn(x, out_q_u8, out_scale_f32, group_size, scale_ue8m0)`
         - `x`: 2D `[M, K]` (`bf16` or `fp32`), stride `(S_x, 1)`, `group_size > 0`,
           `group_size % 8 == 0`, `K % group_size == 0`, any `M >= 0`, 16B aligned.
         - `out_q_u8`: contiguous 2D `[M, K]` `uint8`, 16B aligned.
         - `out_scale_f32`: contiguous 2D `[M, K // group_size]` `float32`.
       * `mode="per_token"`: `fn(x, out_q_u8, out_scale_f32, scale_ue8m0)`
         - `x`: 2D `[M, K]` (`bf16` or `fp32`), stride `(S_x, 1)`, `K % 8 == 0` (bf16)
           or `K % 4 == 0` (fp32), any `M >= 0`, 16B aligned.
         - `out_q_u8`: contiguous 2D `[M, K]` `uint8`, 16B aligned.
         - `out_scale_f32`: contiguous 2D `[M, 1]` `float32`.

Key Blackwell SM100/SM103 optimizations:
- Adaptive 256-bit (`ld.global.v8.u32` = 16 bf16 / 8 fp32 per thread, `st.global.v4.b32` =
  16 fp8 / `v2.b32` = 8 fp8) and 128-bit (`ld.global.v4.b32`) streaming loads with
  `L1::no_allocate.L2::cache_hint.L2::256B` (`L2::evict_first`) selected dynamically on
  the host per launch (100% CUDA Graph compatible).
- Warp-packed 32-bit scale stores (`st.global.u32`, 4 groups packed via 2 shuffles) when
  `G % 4 == 0` in both linear and swizzled MXFP8 layouts, cutting scale store traffic 4x.
- Zero-SMEM, zero-barrier sub-warp/warp butterfly `max.f32` reductions for MXFP8 (`width=2/4`
  bf16, `width=4/8` fp32) and FP8 group hot paths (`group_size in {32, 64, 128, 256}`).
- Single-pass register-resident per-token quantization (bf16 kept packed as `bf16x2` uint32
  words in registers) up to `K <= 16384` (bf16) / `K <= 8192` (fp32), with single-barrier
  SMEM broadcast reduction and unlimited-`K` 2-pass L2-cached fallback.
- Native Blackwell `cvt.rn.satfinite.e4m3x2.f32` packed quantization with non-FTZ IEEE FP32
  scaling (`mul.rn.f32` / `div.rn.f32`), 64-bit byte addressing, safe `M == 0` early exit,
  and Programmatic Dependent Launch (`use_pdl=True`).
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
from laoyao_ops.kernels.sm100._utils.ptx import load_bf16x8_evict_first, ptr_to_i64

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
)


# ---------------------------------------------------------------------------
# Quantization-specific Blackwell SM100/SM103 inline-PTX primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_u32x4_evict_first(
    ptr_addr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """128-bit streaming load (4 x uint32 = 8 x bf16) with L2::evict_first + L2::256B."""
    code = (
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4], pol; }"
    )
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        "=r,=r,=r,=r,l",
        has_side_effects=True,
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
def _load_u32x8_evict_first(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit SM100+ streaming load (8 x uint32 = 16 x bf16) with L2::evict_first + L2::256B."""
    code = (
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8], pol; }"
    )
    ir_type = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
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
    """128-bit L1/L2-cached load (8 x bf16) unpacked to 8 x fp32 (for 2-pass Pass 1)."""
    code = (
        "{ .reg .b32 x<4>; "
        "ld.global.nc.L2::256B.v4.b32 {x0,x1,x2,x3}, [$8]; "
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
def _load_f32x4_evict_first(
    ptr_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    """128-bit streaming load (4 x fp32) with L2::evict_first + L2::256B."""
    code = (
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {$0,$1,$2,$3}, [$4], pol; }"
    )
    ir_type = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,l",
        has_side_effects=True,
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
def _load_f32x8_evict_first(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """256-bit SM100+ streaming load (8 x fp32) with L2::evict_first + L2::256B."""
    code = (
        "{ .reg .b32 x<8>; .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{x0,x1,x2,x3,x4,x5,x6,x7}, [$8], pol; "
        "mov.b32 $0, x0; mov.b32 $1, x1; mov.b32 $2, x2; mov.b32 $3, x3; "
        "mov.b32 $4, x4; mov.b32 $5, x5; mov.b32 $6, x6; mov.b32 $7, x7; }"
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
def _load_f32x4_cached(
    ptr_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    """128-bit L1/L2-cached load (4 x fp32) for 2-pass Pass 1."""
    code = "ld.global.nc.L2::256B.v4.f32 {$0,$1,$2,$3}, [$4];"
    ir_type = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,l",
        has_side_effects=True,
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
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """NaN-safe PTX max.f32 (returns non-NaN operand if one is NaN)."""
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
    """Balanced binary-tree NaN-safe max(|v_0|, ..., |v_7|) in FP32."""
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
def _absmax4_f32(vals: Any, *, loc=None, ip=None) -> Float32:
    """Balanced binary-tree NaN-safe max(|v_0|, ..., |v_3|) in FP32."""
    code = (
        "{ .reg .f32 a<4>, m0, m1; "
        "abs.f32 a0, $1; abs.f32 a1, $2; abs.f32 a2, $3; abs.f32 a3, $4; "
        "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
        "max.f32 $0, m0, m1; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [v.ir_value(loc=loc, ip=ip) for v in vals],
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
def _absmax_bf16x8_u32x4(words: Any, *, loc=None, ip=None) -> Float32:
    """Unpack 4 packed bf16x2 uint32 words to FP32 and return NaN-safe max(|x|)."""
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
    """Exact bit-level OCP MXFP8 UE8M0 scale byte `sf` in [0, 254] and `inv_scale = 2^(127-sf)`.

    Matches `situ_and_mul_mxfp8_quant` bit-for-bit:
      normalized = amax * 0x3b124925 (1.0f / 448.0f, non-FTZ mul.rn.f32)
      exponent   = (bits >> 23) & 0xFF
      mantissa   = bits & 0x7FFFFF
      bump       = 1 if (mantissa != 0 and not (exponent == 0 and mantissa <= 0x400000)) else 0
      sf         = 0 if not (normalized > 0.0) else min(exponent + bump, 254)
      inv_scale  = 0x00400000 (2^-127) if sf == 254 else u32_to_f32((254 - sf) << 23)
    """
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
def _compute_fp8_scale(
    amax: Float32, scale_ue8m0: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Dynamic FP8 scale & exact IEEE `inv_scale = 1.0 / scale` (with optional UE8M0 rounding).

    Matches PyTorch CUDA `torch.clamp(amax, min=1e-12) / 448.0` bit-for-bit:
      raw_scale = max(amax, 1e-12) * (1.0f / 448.0f)  (0f2b8cbccc = 1e-12f, 0f3b124925 = 1/448)
      if scale_ue8m0 != 0:
          exp   = min(((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0), 254)
          scale = u32_to_f32(exp << 23)
      else:
          scale = raw_scale
      inv_scale = 1.0 / scale
    """
    code = (
        "{ .reg .f32 clamped, raw_scale, po2_scale, sc; "
        ".reg .u32 bits, exp, mant, bump; "
        ".reg .pred p_ue8, p_m_nz; "
        "max.f32 clamped, $2, 0f2b8cbccc; "
        "mul.rn.f32 raw_scale, clamped, 0f3b124925; "
        "mov.b32 bits, raw_scale; "
        "bfe.u32 exp, bits, 23, 8; "
        "and.b32 mant, bits, 0x007fffff; "
        "setp.ne.u32 p_m_nz, mant, 0; "
        "selp.u32 bump, 1, 0, p_m_nz; "
        "add.u32 exp, exp, bump; "
        "min.u32 exp, exp, 254; "
        "shl.b32 exp, exp, 23; "
        "mov.b32 po2_scale, exp; "
        "setp.ne.s32 p_ue8, $3, 0; "
        "selp.f32 sc, po2_scale, raw_scale, p_ue8; "
        "mov.f32 $0, sc; "
        "div.rn.f32 $1, 0f3f800000, sc; }"
    )
    ir_type = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        ir_type,
        [amax.ir_value(loc=loc, ip=ip), scale_ue8m0.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,f,r",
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
def _scale_quant_store_e4m3x16(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 16 x fp32 by `inv_scale`, quantize via cvt.rn.satfinite.e4m3x2.f32, store 128 bits."""
    code = (
        "{ .reg .f32 y<16>; .reg .b16 q<8>; .reg .b32 w<4>; "
        "mul.rn.f32 y0, $1, $17;  mul.rn.f32 y1, $2, $17; "
        "mul.rn.f32 y2, $3, $17;  mul.rn.f32 y3, $4, $17; "
        "mul.rn.f32 y4, $5, $17;  mul.rn.f32 y5, $6, $17; "
        "mul.rn.f32 y6, $7, $17;  mul.rn.f32 y7, $8, $17; "
        "mul.rn.f32 y8, $9, $17;  mul.rn.f32 y9, $10, $17; "
        "mul.rn.f32 y10, $11, $17; mul.rn.f32 y11, $12, $17; "
        "mul.rn.f32 y12, $13, $17; mul.rn.f32 y13, $14, $17; "
        "mul.rn.f32 y14, $15, $17; mul.rn.f32 y15, $16, $17; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "cvt.rn.satfinite.e4m3x2.f32 q4, y9, y8; "
        "cvt.rn.satfinite.e4m3x2.f32 q5, y11, y10; "
        "cvt.rn.satfinite.e4m3x2.f32 q6, y13, y12; "
        "cvt.rn.satfinite.e4m3x2.f32 q7, y15, y14; "
        "mov.b32 w0, {q0, q1}; mov.b32 w1, {q2, q3}; "
        "mov.b32 w2, {q4, q5}; mov.b32 w3, {q6, q7}; "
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
def _scale_quant_store_bf16x16_u32x8(
    ptr_addr: Int64, words: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Unpack 8 x bf16x2 uint32 words, scale by `inv_scale`, convert to E4M3FN, store 128 bits."""
    code = (
        "{ .reg .b32 b<16>; .reg .f32 y<16>; .reg .b16 q<8>; .reg .b32 w<4>; "
        "shl.b32 b0, $1, 16;  and.b32 b1, $1, 0xffff0000; "
        "shl.b32 b2, $2, 16;  and.b32 b3, $2, 0xffff0000; "
        "shl.b32 b4, $3, 16;  and.b32 b5, $3, 0xffff0000; "
        "shl.b32 b6, $4, 16;  and.b32 b7, $4, 0xffff0000; "
        "shl.b32 b8, $5, 16;  and.b32 b9, $5, 0xffff0000; "
        "shl.b32 b10, $6, 16; and.b32 b11, $6, 0xffff0000; "
        "shl.b32 b12, $7, 16; and.b32 b13, $7, 0xffff0000; "
        "shl.b32 b14, $8, 16; and.b32 b15, $8, 0xffff0000; "
        "mul.rn.f32 y0, b0, $9;   mul.rn.f32 y1, b1, $9; "
        "mul.rn.f32 y2, b2, $9;   mul.rn.f32 y3, b3, $9; "
        "mul.rn.f32 y4, b4, $9;   mul.rn.f32 y5, b5, $9; "
        "mul.rn.f32 y6, b6, $9;   mul.rn.f32 y7, b7, $9; "
        "mul.rn.f32 y8, b8, $9;   mul.rn.f32 y9, b9, $9; "
        "mul.rn.f32 y10, b10, $9; mul.rn.f32 y11, b11, $9; "
        "mul.rn.f32 y12, b12, $9; mul.rn.f32 y13, b13, $9; "
        "mul.rn.f32 y14, b14, $9; mul.rn.f32 y15, b15, $9; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "cvt.rn.satfinite.e4m3x2.f32 q4, y9, y8; "
        "cvt.rn.satfinite.e4m3x2.f32 q5, y11, y10; "
        "cvt.rn.satfinite.e4m3x2.f32 q6, y13, y12; "
        "cvt.rn.satfinite.e4m3x2.f32 q7, y15, y14; "
        "mov.b32 w0, {q0, q1}; mov.b32 w1, {q2, q3}; "
        "mov.b32 w2, {q4, q5}; mov.b32 w3, {q6, q7}; "
        "st.global.v4.b32 [$0], {w0, w1, w2, w3}; }"
    )
    operands = (
        [ptr_addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words]
        + [inv_scale.ir_value(loc=loc, ip=ip)]
    )
    llvm.inline_asm(
        None,
        operands,
        code,
        "l,r,r,r,r,r,r,r,r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _scale_quant_store_e4m3x8(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 8 x fp32 by `inv_scale`, quantize via cvt.rn.satfinite.e4m3x2.f32, store 64 bits."""
    code = (
        "{ .reg .f32 y<8>; .reg .b16 q<4>; .reg .b32 w0, w1; "
        "mul.rn.f32 y0, $1, $9; mul.rn.f32 y1, $2, $9; "
        "mul.rn.f32 y2, $3, $9; mul.rn.f32 y3, $4, $9; "
        "mul.rn.f32 y4, $5, $9; mul.rn.f32 y5, $6, $9; "
        "mul.rn.f32 y6, $7, $9; mul.rn.f32 y7, $8, $9; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "mov.b32 w0, {q0, q1}; "
        "mov.b32 w1, {q2, q3}; "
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
def _scale_quant_store_bf16x8_u32x4(
    ptr_addr: Int64, words: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Unpack 4 x bf16x2 uint32 words, scale by `inv_scale`, convert to E4M3FN, store 64 bits."""
    code = (
        "{ .reg .b32 b<8>; .reg .f32 y<8>; .reg .b16 q<4>; .reg .b32 w0, w1; "
        "shl.b32 b0, $1, 16; and.b32 b1, $1, 0xffff0000; "
        "shl.b32 b2, $2, 16; and.b32 b3, $2, 0xffff0000; "
        "shl.b32 b4, $3, 16; and.b32 b5, $3, 0xffff0000; "
        "shl.b32 b6, $4, 16; and.b32 b7, $4, 0xffff0000; "
        "mul.rn.f32 y0, b0, $5; mul.rn.f32 y1, b1, $5; "
        "mul.rn.f32 y2, b2, $5; mul.rn.f32 y3, b3, $5; "
        "mul.rn.f32 y4, b4, $5; mul.rn.f32 y5, b5, $5; "
        "mul.rn.f32 y6, b6, $5; mul.rn.f32 y7, b7, $5; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e4m3x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e4m3x2.f32 q3, y7, y6; "
        "mov.b32 w0, {q0, q1}; "
        "mov.b32 w1, {q2, q3}; "
        "st.global.v2.b32 [$0], {w0, w1}; }"
    )
    operands = (
        [ptr_addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words]
        + [inv_scale.ir_value(loc=loc, ip=ip)]
    )
    llvm.inline_asm(
        None,
        operands,
        code,
        "l,r,r,r,r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _scale_quant_store_e4m3x4(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 4 x fp32 by `inv_scale`, quantize via cvt.rn.satfinite.e4m3x2.f32, store 32 bits."""
    code = (
        "{ .reg .f32 y<4>; .reg .b16 q0, q1; .reg .b32 w0; "
        "mul.rn.f32 y0, $1, $5; mul.rn.f32 y1, $2, $5; "
        "mul.rn.f32 y2, $3, $5; mul.rn.f32 y3, $4, $5; "
        "cvt.rn.satfinite.e4m3x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e4m3x2.f32 q1, y3, y2; "
        "mov.b32 w0, {q0, q1}; "
        "st.global.b32 [$0], w0; }"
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
        "l,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u8(ptr_addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Store low 8 bits of a uint32 to a 64-bit global byte address."""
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
    """Store a 32-bit unsigned integer to a 4B-aligned 64-bit global byte address."""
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
def _store_f32(ptr_addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Store a 32-bit float to a 4B-aligned 64-bit global byte address."""
    llvm.inline_asm(
        None,
        [ptr_addr.ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Sub-warp, warp, and single-barrier block max reductions
# ---------------------------------------------------------------------------


@cute.jit
def _warp_reduce_max(val: Float32, width: cutlass.Constexpr[int] = 32) -> Float32:
    """Butterfly shuffle NaN-safe max across `width` lanes (power-of-two <= 32)."""
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        other = cute.arch.shuffle_sync_bfly(val, 1 << shift)
        val = _max_f32(val, other)
    return val


def _pairwise_max(vals: list[Float32]) -> Float32:
    """Balanced O(log N) binary tree NaN-safe max over compile-time Python list of Float32."""
    cur = list(vals)
    while len(cur) > 1:
        nxt: list[Float32] = []
        i = 0
        while i + 1 < len(cur):
            nxt.append(_max_f32(cur[i], cur[i + 1]))
            i += 2
        if i < len(cur):
            nxt.append(cur[i])
        cur = nxt
    return cur[0]


@cute.jit
def _block_reduce_max(
    local_max: Float32,
    tx: Int32,
    n_warps: cutlass.Constexpr[int],
    s_warp,
) -> Float32:
    """Single-barrier block-wide NaN-safe max reduction (broadcast result to all threads)."""
    wmax = _warp_reduce_max(local_max, 32)
    if cutlass.const_expr(n_warps > 1):
        warp_id = tx >> Int32(5)
        lane_id = tx & Int32(31)
        if lane_id == Int32(0):
            s_warp[warp_id] = wmax
        cute.arch.sync_threads()
        vals = [s_warp[k] for k in range(n_warps)]
        return _pairwise_max(vals)
    return wmax


# ---------------------------------------------------------------------------
# Kernel 1: OCP MXFP8 quantization (`mxfp8_quant`, group_size=32)
# ---------------------------------------------------------------------------


class Mxfp8QuantSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for OCP MXFP8 quantization (`mxfp8_quant`).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(x, out_q_u8, out_scale_u8)
    where:
        x:            2D [M, K] (`bf16` or `fp32`), stride=(S_x, 1), K % 32 == 0, 16B aligned
        out_q_u8:     contiguous 2D [M, K] `uint8` (view of float8_e4m3fn), 16B aligned
        out_scale_u8:
          - swizzled=False: contiguous 2D [M, K // 32] `uint8`
          - swizzled=True:  contiguous 1D [padded_m * padded_g] `uint8` (`SWIZZLE_32_4_4`),
                            all padding bytes zeroed in-kernel
    """

    def __init__(
        self,
        *,
        in_dtype: str = "bf16",
        swizzled: bool = True,
        decode_threads: int = 128,
        prefill_threads: int = 256,
        decode_max_groups: int = 148 * 64,
        use_pdl: bool = True,
    ) -> None:
        if in_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'fp32'")
        self.in_dtype = in_dtype
        self.is_bf16 = in_dtype == "bf16"
        self.swizzled = bool(swizzled)
        self.elem_bytes = 2 if self.is_bf16 else 4
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_groups = decode_max_groups
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = Int32(x.shape[0])
        K = Int32(x.shape[1])
        if M > Int32(0) and K > Int32(0):
            G = K // Int32(32)
            total_groups = M * G
            stride_x_bytes = Int64(x.stride[0]) * Int64(self.elem_bytes)
            stride_q_bytes = Int64(K)
            fdd_g = cute.fast_divmod_create_divisor_v2(G)

            base_x = ptr_to_i64(x.iterator)
            base_s = ptr_to_i64(out_scale.iterator)
            use_v256 = (
                (total_groups > Int32(self.decode_max_groups))
                and ((base_x & Int64(31)) == Int64(0))
                and ((stride_x_bytes & Int64(31)) == Int64(0))
            )
            pack_scale4 = Int32(1) if (((G & Int32(3)) == Int32(0)) and ((base_s & Int64(3)) == Int64(0))) else Int32(0)

            if cutlass.const_expr(self.swizzled):
                n_col_blocks = (G + Int32(3)) // Int32(4)
                padded_g = n_col_blocks * Int32(4)
                pad_g = padded_g - G
                last_g = G - Int32(1)
                pad_rows = (Int32(128) - (M & Int32(127))) & Int32(127)
                n_pad_u32 = pad_rows * n_col_blocks
                rb_last = M // Int32(128)
                safe_pad_rows = pad_rows if pad_rows > Int32(0) else Int32(1)
                fdd_pad_rows = cute.fast_divmod_create_divisor_v2(safe_pad_rows)

                if use_v256:
                    tpg_v256 = 2 if self.is_bf16 else 4
                    groups_per_cta = self.prefill_threads // tpg_v256
                    quant_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    pad_ctas = (n_pad_u32 + Int32(self.prefill_threads - 1)) // Int32(
                        self.prefill_threads
                    )
                    self._kernel_swizzled_v256(
                        x,
                        out_q,
                        out_scale,
                        stride_x_bytes,
                        stride_q_bytes,
                        M,
                        G,
                        last_g,
                        pad_g,
                        pack_scale4,
                        n_col_blocks,
                        rb_last,
                        n_pad_u32,
                        quant_ctas,
                        total_groups,
                        fdd_g,
                        fdd_pad_rows,
                    ).launch(
                        grid=(quant_ctas + pad_ctas, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    tpg_v128 = 4 if self.is_bf16 else 8
                    if total_groups <= Int32(self.decode_max_groups):
                        groups_per_cta = self.decode_threads // tpg_v128
                        quant_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                        pad_ctas = (n_pad_u32 + Int32(self.decode_threads - 1)) // Int32(
                            self.decode_threads
                        )
                        self._kernel_swizzled_dec(
                            x,
                            out_q,
                            out_scale,
                            stride_x_bytes,
                            stride_q_bytes,
                            M,
                            G,
                            last_g,
                            pad_g,
                            pack_scale4,
                            n_col_blocks,
                            rb_last,
                            n_pad_u32,
                            quant_ctas,
                            total_groups,
                            fdd_g,
                            fdd_pad_rows,
                        ).launch(
                            grid=(quant_ctas + pad_ctas, 1, 1),
                            block=(self.decode_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        groups_per_cta = self.prefill_threads // tpg_v128
                        quant_ctas = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                        pad_ctas = (n_pad_u32 + Int32(self.prefill_threads - 1)) // Int32(
                            self.prefill_threads
                        )
                        self._kernel_swizzled_pre(
                            x,
                            out_q,
                            out_scale,
                            stride_x_bytes,
                            stride_q_bytes,
                            M,
                            G,
                            last_g,
                            pad_g,
                            pack_scale4,
                            n_col_blocks,
                            rb_last,
                            n_pad_u32,
                            quant_ctas,
                            total_groups,
                            fdd_g,
                            fdd_pad_rows,
                        ).launch(
                            grid=(quant_ctas + pad_ctas, 1, 1),
                            block=(self.prefill_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
            else:
                if use_v256:
                    tpg_v256 = 2 if self.is_bf16 else 4
                    groups_per_cta = self.prefill_threads // tpg_v256
                    grid_x = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    self._kernel_linear_v256(
                        x,
                        out_q,
                        out_scale,
                        stride_x_bytes,
                        stride_q_bytes,
                        G,
                        pack_scale4,
                        total_groups,
                        fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    tpg_v128 = 4 if self.is_bf16 else 8
                    if total_groups <= Int32(self.decode_max_groups):
                        groups_per_cta = self.decode_threads // tpg_v128
                        grid_x = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                        self._kernel_linear_dec(
                            x,
                            out_q,
                            out_scale,
                            stride_x_bytes,
                            stride_q_bytes,
                            G,
                            pack_scale4,
                            total_groups,
                            fdd_g,
                        ).launch(
                            grid=(grid_x, 1, 1),
                            block=(self.decode_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        groups_per_cta = self.prefill_threads // tpg_v128
                        grid_x = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                        self._kernel_linear_pre(
                            x,
                            out_q,
                            out_scale,
                            stride_x_bytes,
                            stride_q_bytes,
                            G,
                            pack_scale4,
                            total_groups,
                            fdd_g,
                        ).launch(
                            grid=(grid_x, 1, 1),
                            block=(self.prefill_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )

    @cute.jit
    def _store_mxfp8_scales(
        self,
        s_ptr: Int64,
        sf: Uint32,
        in_bounds,
        tx: Int32,
        lane_in_group: Int32,
        g: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        tpg: cutlass.Constexpr[int],
    ):
        """Emit warp-packed 32-bit scale stores when G%4==0, else 8-bit + swizzle col-padding."""
        if pack_scale4 != Int32(0):
            # Grid-uniform fast path: 4 consecutive groups sit in 4 contiguous aligned bytes.
            sf_i = Int32(sf)
            sf1 = cute.arch.shuffle_sync_bfly(sf_i, tpg)
            pair = sf_i | (sf1 << Int32(8))
            pair_hi = cute.arch.shuffle_sync_bfly(pair, tpg * 2)
            packed4 = Uint32(pair | (pair_hi << Int32(16)))
            if in_bounds and ((tx & Int32(tpg * 4 - 1)) == Int32(0)):
                _store_u32(s_ptr, packed4)
        else:
            if in_bounds and (lane_in_group == Int32(0)):
                _store_u8(s_ptr, sf)
                if cutlass.const_expr(self.swizzled):
                    if pad_g > Int32(0) and g == last_g:
                        _store_u8(s_ptr + Int64(1), Uint32(0))
                        if pad_g >= Int32(2):
                            _store_u8(s_ptr + Int64(2), Uint32(0))
                        if pad_g >= Int32(3):
                            _store_u8(s_ptr + Int64(3), Uint32(0))

    @cute.jit
    def _quant_group_body(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        G: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        n_col_blocks: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        bx: Int32,
        tx: Int32,
        block_threads: cutlass.Constexpr[int],
        wide256: cutlass.Constexpr[bool],
    ):
        tpg: cutlass.Constexpr[int] = (2 if self.is_bf16 else 4) if wide256 else (4 if self.is_bf16 else 8)
        elems_per_thread: cutlass.Constexpr[int] = 32 // tpg
        groups_per_cta: cutlass.Constexpr[int] = block_threads // tpg
        tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
        tpg_mask: cutlass.Constexpr[int] = tpg - 1

        group_in_cta = tx >> Int32(tpg_shift)
        lane_in_group = tx & Int32(tpg_mask)
        gid = bx * Int32(groups_per_cta) + group_in_cta
        in_bounds = gid < total_groups
        safe_gid = gid if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        row64 = Int64(row)
        g64 = Int64(g)
        elem_off = g64 * Int64(32) + Int64(lane_in_group * Int32(elems_per_thread))
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + elem_off * Int64(self.elem_bytes)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + elem_off

        if cutlass.const_expr(self.swizzled):
            tile_idx = (row64 >> Int64(7)) * Int64(n_col_blocks) + (g64 >> Int64(2))
            in_tile = (
                ((row64 & Int64(31)) << Int64(4))
                + (((row64 & Int64(127)) >> Int64(5)) << Int64(2))
                + (g64 & Int64(3))
            )
            s_ptr = ptr_to_i64(out_scale.iterator) + (tile_idx << Int64(9)) + in_tile
        else:
            s_ptr = ptr_to_i64(out_scale.iterator) + row64 * Int64(G) + g64

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(wide256 and self.is_bf16):
            # 256-bit load (16 x bf16), width=2 shuffle (1 step), 128-bit store (16 x fp8)
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            w4, w5, w6, w7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_max = Float32(0.0)
            if in_bounds:
                w0, w1, w2, w3, w4, w5, w6, w7 = _load_u32x8_evict_first(x_ptr)
                m0 = _absmax_bf16x8_u32x4((w0, w1, w2, w3))
                m1 = _absmax_bf16x8_u32x4((w4, w5, w6, w7))
                local_max = _max_f32(m0, m1)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 2)
            sf, inv_scale = _compute_mxfp8_scale(amax)
            if in_bounds:
                _scale_quant_store_bf16x16_u32x8(
                    q_ptr, (w0, w1, w2, w3, w4, w5, w6, w7), inv_scale
                )
            self._store_mxfp8_scales(
                s_ptr, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4, 2
            )
        elif cutlass.const_expr(wide256 and (not self.is_bf16)):
            # 256-bit load (8 x fp32), width=4 shuffle (2 steps), 64-bit store (8 x fp8)
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = _load_f32x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 4)
            sf, inv_scale = _compute_mxfp8_scale(amax)
            if in_bounds:
                _scale_quant_store_e4m3x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
            self._store_mxfp8_scales(
                s_ptr, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4, 4
            )
        elif cutlass.const_expr(self.is_bf16):
            # 128-bit load (8 x bf16), width=4 shuffle, 64-bit store (8 x fp8)
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = load_bf16x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 4)
            sf, inv_scale = _compute_mxfp8_scale(amax)
            if in_bounds:
                _scale_quant_store_e4m3x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
            self._store_mxfp8_scales(
                s_ptr, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4, 4
            )
        else:
            # 128-bit load (4 x fp32), width=8 shuffle, 32-bit store (4 x fp8)
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3 = _load_f32x4_evict_first(x_ptr)
                local_max = _absmax4_f32((v0, v1, v2, v3))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 8)
            sf, inv_scale = _compute_mxfp8_scale(amax)
            if in_bounds:
                _scale_quant_store_e4m3x4(q_ptr, (v0, v1, v2, v3), inv_scale)
            self._store_mxfp8_scales(
                s_ptr, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4, 8
            )

    @cute.jit
    def _body_swizzled(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        M: Int32,
        G: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        n_col_blocks: Int32,
        rb_last: Int32,
        n_pad_u32: Int32,
        quant_ctas: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        fdd_pad_rows: cute.FastDivmodDivisorV2,
        block_threads: cutlass.Constexpr[int],
        wide256: cutlass.Constexpr[bool],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        if bx < quant_ctas:
            self._quant_group_body(
                x,
                out_q,
                out_scale,
                stride_x_bytes,
                stride_q_bytes,
                G,
                last_g,
                pad_g,
                pack_scale4,
                n_col_blocks,
                total_groups,
                fdd_g,
                bx,
                tx,
                block_threads,
                wide256,
            )
        else:
            pad_idx = (bx - quant_ctas) * Int32(block_threads) + tx
            in_pad = pad_idx < n_pad_u32
            safe_pad = pad_idx if in_pad else Int32(0)
            gb, pad_row_off = divmod(safe_pad, fdd_pad_rows)
            r64 = Int64(M + pad_row_off)
            tile_idx = Int64(rb_last) * Int64(n_col_blocks) + Int64(gb)
            in_tile = ((r64 & Int64(31)) << Int64(4)) + (((r64 & Int64(127)) >> Int64(5)) << Int64(2))
            pad_ptr = ptr_to_i64(out_scale.iterator) + (tile_idx << Int64(9)) + in_tile

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if in_pad:
                _store_u32(pad_ptr, Uint32(0))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_swizzled_dec(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        M: Int32,
        G: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        n_col_blocks: Int32,
        rb_last: Int32,
        n_pad_u32: Int32,
        quant_ctas: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        fdd_pad_rows: cute.FastDivmodDivisorV2,
    ):
        self._body_swizzled(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            M, G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last,
            n_pad_u32, quant_ctas, total_groups, fdd_g, fdd_pad_rows,
            self.decode_threads, False,
        )

    @cute.kernel
    def _kernel_swizzled_pre(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        M: Int32,
        G: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        n_col_blocks: Int32,
        rb_last: Int32,
        n_pad_u32: Int32,
        quant_ctas: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        fdd_pad_rows: cute.FastDivmodDivisorV2,
    ):
        self._body_swizzled(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            M, G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last,
            n_pad_u32, quant_ctas, total_groups, fdd_g, fdd_pad_rows,
            self.prefill_threads, False,
        )

    @cute.kernel
    def _kernel_swizzled_v256(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        M: Int32,
        G: Int32,
        last_g: Int32,
        pad_g: Int32,
        pack_scale4: Int32,
        n_col_blocks: Int32,
        rb_last: Int32,
        n_pad_u32: Int32,
        quant_ctas: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        fdd_pad_rows: cute.FastDivmodDivisorV2,
    ):
        self._body_swizzled(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            M, G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last,
            n_pad_u32, quant_ctas, total_groups, fdd_g, fdd_pad_rows,
            self.prefill_threads, True,
        )

    @cute.kernel
    def _kernel_linear_dec(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        G: Int32,
        pack_scale4: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        self._quant_group_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, Int32(0), Int32(0), pack_scale4, Int32(0), total_groups, fdd_g,
            bx, tx, self.decode_threads, False,
        )

    @cute.kernel
    def _kernel_linear_pre(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        G: Int32,
        pack_scale4: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        self._quant_group_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, Int32(0), Int32(0), pack_scale4, Int32(0), total_groups, fdd_g,
            bx, tx, self.prefill_threads, False,
        )

    @cute.kernel
    def _kernel_linear_v256(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        G: Int32,
        pack_scale4: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        self._quant_group_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, Int32(0), Int32(0), pack_scale4, Int32(0), total_groups, fdd_g,
            bx, tx, self.prefill_threads, True,
        )


# ---------------------------------------------------------------------------
# Kernel 2: Dynamic Per-Token-Group FP8 quantization (`fp8_quant`, mode="group")
# ---------------------------------------------------------------------------


class Fp8QuantGroupSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for dynamic per-token-group FP8 quantization.

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(x, out_q_u8, out_scale_f32, group_size, scale_ue8m0)
    where:
        x:             2D [M, K] (`bf16` or `fp32`), stride=(S_x, 1), 16B aligned
        out_q_u8:      contiguous 2D [M, K] `uint8` (view of float8_e4m3fn), 16B aligned
        out_scale_f32: contiguous 2D [M, K // group_size] `float32`
        group_size:    int32 > 0, `group_size % 8 == 0`, `K % group_size == 0`
        scale_ue8m0:   int32 (0: raw FP32 scale; non-zero: round up to exact power-of-2)
    """

    def __init__(
        self,
        *,
        in_dtype: str = "bf16",
        decode_threads: int = 128,
        prefill_threads: int = 256,
        decode_max_groups: int = 148 * 16,
        use_pdl: bool = True,
    ) -> None:
        if in_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'fp32'")
        self.in_dtype = in_dtype
        self.is_bf16 = in_dtype == "bf16"
        self.elems_per_thread = 8 if self.is_bf16 else 4
        self.elem_bytes = 2 if self.is_bf16 else 4
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_groups = decode_max_groups
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        group_size: Int32,
        scale_ue8m0: Int32,
        stream: cuda.CUstream,
    ):
        M = Int32(x.shape[0])
        K = Int32(x.shape[1])
        if M > Int32(0) and K > Int32(0) and group_size > Int32(0):
            num_groups = K // group_size
            n_vecs = group_size // Int32(self.elems_per_thread)
            total_groups = M * num_groups
            stride_x_bytes = Int64(x.stride[0]) * Int64(self.elem_bytes)
            stride_q_bytes = Int64(K)
            stride_s_bytes = Int64(num_groups) * Int64(4)
            fdd_g = cute.fast_divmod_create_divisor_v2(num_groups)

            base_x = ptr_to_i64(x.iterator)
            can_v256 = (
                (total_groups > Int32(self.decode_max_groups))
                and ((base_x & Int64(31)) == Int64(0))
                and ((stride_x_bytes & Int64(31)) == Int64(0))
            )

            if (group_size == Int32(128)) and can_v256:
                # 256-bit SM100+ hot path for group_size=128 (bf16: 8 thr/grp; fp32: 16 thr/grp).
                tpg256 = 8 if self.is_bf16 else 16
                grid_x = (total_groups - Int32(1)) // Int32(self.prefill_threads // tpg256) + Int32(1)
                self._kernel_g128_v256(
                    x,
                    out_q,
                    out_scale,
                    stride_x_bytes,
                    stride_q_bytes,
                    stride_s_bytes,
                    group_size,
                    scale_ue8m0,
                    total_groups,
                    fdd_g,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs == Int32(16):
                if total_groups <= Int32(self.decode_max_groups):
                    grid_x = (total_groups - Int32(1)) // Int32(self.decode_threads // 16) + Int32(1)
                    self._kernel_sw16_dec(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                        group_size, scale_ue8m0, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid_x = (total_groups - Int32(1)) // Int32(self.prefill_threads // 16) + Int32(1)
                    self._kernel_sw16_pre(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                        group_size, scale_ue8m0, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            elif n_vecs == Int32(32):
                if total_groups <= Int32(self.decode_max_groups):
                    grid_x = (total_groups - Int32(1)) // Int32(self.decode_threads // 32) + Int32(1)
                    self._kernel_sw32_dec(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                        group_size, scale_ue8m0, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid_x = (total_groups - Int32(1)) // Int32(self.prefill_threads // 32) + Int32(1)
                    self._kernel_sw32_pre(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                        group_size, scale_ue8m0, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            elif n_vecs == Int32(8):
                grid_x = (total_groups - Int32(1)) // Int32(self.prefill_threads // 8) + Int32(1)
                self._kernel_sw8(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                    group_size, scale_ue8m0, total_groups, fdd_g,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs == Int32(4):
                grid_x = (total_groups - Int32(1)) // Int32(self.prefill_threads // 4) + Int32(1)
                self._kernel_sw4(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                    group_size, scale_ue8m0, total_groups, fdd_g,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs <= Int32(128):
                grid_x = (total_groups - Int32(1)) // Int32(8) + Int32(1)
                self._kernel_warp_loop(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                    group_size, n_vecs, scale_ue8m0, total_groups, fdd_g,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self._kernel_cta_loop(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
                    group_size, n_vecs, scale_ue8m0, fdd_g,
                ).launch(
                    grid=(total_groups, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def _kernel_g128_v256(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        stride_s_bytes: Int64,
        group_size: Int32,
        scale_ue8m0: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        """256-bit SM100+ hot path for group_size=128 (bf16: 8 thr/grp; fp32: 16 thr/grp)."""
        tpg: cutlass.Constexpr[int] = 8 if self.is_bf16 else 16
        elems_pt: cutlass.Constexpr[int] = 16 if self.is_bf16 else 8
        groups_per_cta: cutlass.Constexpr[int] = self.prefill_threads // tpg
        tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
        tpg_mask: cutlass.Constexpr[int] = tpg - 1

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        group_in_cta = tx >> Int32(tpg_shift)
        lane_in_group = tx & Int32(tpg_mask)
        gid = bx * Int32(groups_per_cta) + group_in_cta
        in_bounds = gid < total_groups
        safe_gid = gid if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        row64 = Int64(row)
        elem_off = Int64(g) * Int64(128) + Int64(lane_in_group * Int32(elems_pt))
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + elem_off * Int64(self.elem_bytes)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + elem_off
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * stride_s_bytes + Int64(g) * Int64(4)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.is_bf16):
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            w4, w5, w6, w7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_max = Float32(0.0)
            if in_bounds:
                w0, w1, w2, w3, w4, w5, w6, w7 = _load_u32x8_evict_first(x_ptr)
                local_max = _max_f32(
                    _absmax_bf16x8_u32x4((w0, w1, w2, w3)),
                    _absmax_bf16x8_u32x4((w4, w5, w6, w7)),
                )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 8)
            if in_bounds:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                _scale_quant_store_bf16x16_u32x8(
                    q_ptr, (w0, w1, w2, w3, w4, w5, w6, w7), inv_scale
                )
                if lane_in_group == Int32(0):
                    _store_f32(s_ptr, scale)
        else:
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = _load_f32x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 16)
            if in_bounds:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                _scale_quant_store_e4m3x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
                if lane_in_group == Int32(0):
                    _store_f32(s_ptr, scale)

    @cute.jit
    def _body_subwarp(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        stride_s_bytes: Int64,
        group_size: Int32,
        scale_ue8m0: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
        tpg: cutlass.Constexpr[int],
        block_threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        groups_per_cta: cutlass.Constexpr[int] = block_threads // tpg
        tpg_shift: cutlass.Constexpr[int] = tpg.bit_length() - 1
        tpg_mask: cutlass.Constexpr[int] = tpg - 1

        group_in_cta = tx >> Int32(tpg_shift)
        lane_in_group = tx & Int32(tpg_mask)
        gid = bx * Int32(groups_per_cta) + group_in_cta
        in_bounds = gid < total_groups
        safe_gid = gid if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        row64 = Int64(row)
        elem_off = Int64(g) * Int64(group_size) + Int64(lane_in_group * Int32(self.elems_per_thread))
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + elem_off * Int64(self.elem_bytes)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + elem_off
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * stride_s_bytes + Int64(g) * Int64(4)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.is_bf16):
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = load_bf16x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, tpg)
            if in_bounds:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                _scale_quant_store_e4m3x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
                if lane_in_group == Int32(0):
                    _store_f32(s_ptr, scale)
        else:
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3 = _load_f32x4_evict_first(x_ptr)
                local_max = _absmax4_f32((v0, v1, v2, v3))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, tpg)
            if in_bounds:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                _scale_quant_store_e4m3x4(q_ptr, (v0, v1, v2, v3), inv_scale)
                if lane_in_group == Int32(0):
                    _store_f32(s_ptr, scale)

    @cute.kernel
    def _kernel_sw16_dec(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 16, self.decode_threads,
        )

    @cute.kernel
    def _kernel_sw16_pre(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 16, self.prefill_threads,
        )

    @cute.kernel
    def _kernel_sw32_dec(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 32, self.decode_threads,
        )

    @cute.kernel
    def _kernel_sw32_pre(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 32, self.prefill_threads,
        )

    @cute.kernel
    def _kernel_sw8(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 8, self.prefill_threads,
        )

    @cute.kernel
    def _kernel_sw4(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, stride_s_bytes: Int64,
        group_size: Int32, scale_ue8m0: Int32, total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        self._body_subwarp(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, stride_s_bytes,
            group_size, scale_ue8m0, total_groups, fdd_g, 4, self.prefill_threads,
        )

    @cute.kernel
    def _kernel_warp_loop(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        stride_s_bytes: Int64,
        group_size: Int32,
        n_vecs: Int32,
        scale_ue8m0: Int32,
        total_groups: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        """General warp-per-group 2-pass kernel (zero SMEM, 8 warps/CTA, n_vecs <= 128)."""
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        warp_id = tx >> Int32(5)
        lane_id = tx & Int32(31)
        gid = bx * Int32(8) + warp_id
        in_bounds = gid < total_groups
        safe_gid = gid if in_bounds else Int32(0)
        row, g = divmod(safe_gid, fdd_g)

        row64 = Int64(row)
        group_elem_base = Int64(g) * Int64(group_size)
        base_x = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + group_elem_base * Int64(
            self.elem_bytes
        )
        base_q = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + group_elem_base
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * stride_s_bytes + Int64(g) * Int64(4)
        q_vec_bytes: cutlass.Constexpr[int] = self.elems_per_thread

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        local_max = Float32(0.0)
        if in_bounds:
            v = lane_id
            while v < n_vecs:
                if cutlass.const_expr(self.is_bf16):
                    vals = _load_bf16x8_cached(base_x + Int64(v) * Int64(16))
                    local_max = _max_f32(local_max, _absmax8_f32(vals))
                else:
                    vals = _load_f32x4_cached(base_x + Int64(v) * Int64(16))
                    local_max = _max_f32(local_max, _absmax4_f32(vals))
                v = v + Int32(32)

        amax = _warp_reduce_max(local_max, 32)
        scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)

        if in_bounds:
            if lane_id == Int32(0):
                _store_f32(s_ptr, scale)
            v = lane_id
            while v < n_vecs:
                if cutlass.const_expr(self.is_bf16):
                    vals = load_bf16x8_evict_first(base_x + Int64(v) * Int64(16))
                    _scale_quant_store_e4m3x8(
                        base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale
                    )
                else:
                    vals = _load_f32x4_evict_first(base_x + Int64(v) * Int64(16))
                    _scale_quant_store_e4m3x4(
                        base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale
                    )
                v = v + Int32(32)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_cta_loop(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        stride_s_bytes: Int64,
        group_size: Int32,
        n_vecs: Int32,
        scale_ue8m0: Int32,
        fdd_g: cute.FastDivmodDivisorV2,
    ):
        """Arbitrary-size CTA-per-group 2-pass kernel (256 threads = 8 warps, 1 barrier)."""
        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)

        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        row, g = divmod(bx, fdd_g)

        row64 = Int64(row)
        group_elem_base = Int64(g) * Int64(group_size)
        base_x = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + group_elem_base * Int64(
            self.elem_bytes
        )
        base_q = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + group_elem_base
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * stride_s_bytes + Int64(g) * Int64(4)
        q_vec_bytes: cutlass.Constexpr[int] = self.elems_per_thread

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        local_max = Float32(0.0)
        v = tx
        while v < n_vecs:
            if cutlass.const_expr(self.is_bf16):
                vals = _load_bf16x8_cached(base_x + Int64(v) * Int64(16))
                local_max = _max_f32(local_max, _absmax8_f32(vals))
            else:
                vals = _load_f32x4_cached(base_x + Int64(v) * Int64(16))
                local_max = _max_f32(local_max, _absmax4_f32(vals))
            v = v + Int32(256)

        amax = _block_reduce_max(local_max, tx, 8, s_warp)
        scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
        if tx == Int32(0):
            _store_f32(s_ptr, scale)

        v = tx
        while v < n_vecs:
            if cutlass.const_expr(self.is_bf16):
                vals = load_bf16x8_evict_first(base_x + Int64(v) * Int64(16))
                _scale_quant_store_e4m3x8(base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale)
            else:
                vals = _load_f32x4_evict_first(base_x + Int64(v) * Int64(16))
                _scale_quant_store_e4m3x4(base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale)
            v = v + Int32(256)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 3: Dynamic Per-Token FP8 quantization (`fp8_quant`, mode="per_token")
# ---------------------------------------------------------------------------


class Fp8QuantPerTokenSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for dynamic per-token FP8 quantization.

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(x, out_q_u8, out_scale_f32, scale_ue8m0)
    where:
        x:             2D [M, K] (`bf16` or `fp32`), stride=(S_x, 1), K % 8 == 0 (bf16)
                       or K % 4 == 0 (fp32), any M >= 0, 16B aligned
        out_q_u8:      contiguous 2D [M, K] `uint8` (view of float8_e4m3fn), 16B aligned
        out_scale_f32: contiguous 2D [M, 1] `float32`
        scale_ue8m0:   int32 (0: raw FP32 scale; non-zero: round up to exact power-of-2)
    """

    def __init__(self, *, in_dtype: str = "bf16", use_pdl: bool = True) -> None:
        if in_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'fp32'")
        self.in_dtype = in_dtype
        self.is_bf16 = in_dtype == "bf16"
        self.elems_per_thread = 8 if self.is_bf16 else 4
        self.elem_bytes = 2 if self.is_bf16 else 4
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        scale_ue8m0: Int32,
        stream: cuda.CUstream,
    ):
        M = Int32(x.shape[0])
        K = Int32(x.shape[1])
        if M > Int32(0) and K > Int32(0):
            n_vecs = K // Int32(self.elems_per_thread)
            stride_x_bytes = Int64(x.stride[0]) * Int64(self.elem_bytes)
            stride_q_bytes = Int64(K)
            base_x = ptr_to_i64(x.iterator)

            v256_mask = Int32(15) if self.is_bf16 else Int32(7)
            can_v256 = (
                ((K & v256_mask) == Int32(0))
                and ((base_x & Int64(31)) == Int64(0))
                and ((stride_x_bytes & Int64(31)) == Int64(0))
            )

            if n_vecs <= Int32(32):
                grid_x = (M - Int32(1)) // Int32(8) + Int32(1)
                self._kernel_warp_1v(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, M, n_vecs, scale_ue8m0
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif can_v256 and (n_vecs <= Int32(512)):
                # 256-bit single-pass: K <= 4096 (bf16: 3072, 3584) / K <= 2048 (fp32), 256 thr x 1 v256!
                n_v256 = n_vecs >> Int32(1)
                self._kernel_cta256_1v256(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_v256, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif can_v256 and (n_vecs <= Int32(1024)):
                # 256-bit single-pass: K <= 8192 (bf16: 7168) / K <= 4096 (fp32: 3584), 256 thr x 2 v256!
                n_v256 = n_vecs >> Int32(1)
                self._kernel_cta256_2v256(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_v256, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif can_v256 and (n_vecs <= Int32(2048)):
                # 256-bit single-pass: K <= 16384 (bf16) / K <= 8192 (fp32: 7168), 512 thr x 2 v256!
                n_v256 = n_vecs >> Int32(1)
                self._kernel_cta512_2v256(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_v256, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(512, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs <= Int32(256):
                self._kernel_cta256_1v(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs <= Int32(512):
                self._kernel_cta256_2v(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif n_vecs <= Int32(1024):
                self._kernel_cta512_2v(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(512, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self._kernel_cta512_loop(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0
                ).launch(
                    grid=(M, 1, 1),
                    block=(512, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def _kernel_warp_1v(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        M: Int32,
        n_vecs: Int32,
        scale_ue8m0: Int32,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        warp_id = tx >> Int32(5)
        lane_id = tx & Int32(31)
        row = bx * Int32(8) + warp_id
        row_ok = row < M
        vec_ok = row_ok and (lane_id < n_vecs)

        row64 = Int64(row)
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + Int64(lane_id) * Int64(16)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + Int64(
            lane_id * Int32(self.elems_per_thread)
        )
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * Int64(4)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.is_bf16):
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_max = Float32(0.0)
            if vec_ok:
                w0, w1, w2, w3 = _load_u32x4_evict_first(x_ptr)
                local_max = _absmax_bf16x8_u32x4((w0, w1, w2, w3))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 32)
            if row_ok:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                if lane_id == Int32(0):
                    _store_f32(s_ptr, scale)
                if vec_ok:
                    _scale_quant_store_bf16x8_u32x4(q_ptr, (w0, w1, w2, w3), inv_scale)
        else:
            f0, f1, f2, f3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if vec_ok:
                f0, f1, f2, f3 = _load_f32x4_evict_first(x_ptr)
                local_max = _absmax4_f32((f0, f1, f2, f3))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 32)
            if row_ok:
                scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
                if lane_id == Int32(0):
                    _store_f32(s_ptr, scale)
                if vec_ok:
                    _scale_quant_store_e4m3x4(q_ptr, (f0, f1, f2, f3), inv_scale)

    @cute.jit
    def _body_cta_reg(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        n_vecs: Int32,
        scale_ue8m0: Int32,
        block_threads: cutlass.Constexpr[int],
        vecs_per_thread: cutlass.Constexpr[int],
        wide256: cutlass.Constexpr[bool],
    ):
        n_warps: cutlass.Constexpr[int] = block_threads // 32
        x_vec_bytes: cutlass.Constexpr[int] = 32 if wide256 else 16
        q_vec_bytes: cutlass.Constexpr[int] = (16 if self.is_bf16 else 8) if wide256 else self.elems_per_thread
        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((n_warps,)), 16)

        row, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        row64 = Int64(row)
        base_x = ptr_to_i64(x.iterator) + row64 * stride_x_bytes
        base_q = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * Int64(4)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        local_max = Float32(0.0)
        cached = []
        for v in cutlass.range_constexpr(vecs_per_thread):
            vec_idx = tx + Int32(v * block_threads)
            if cutlass.const_expr(wide256 and self.is_bf16):
                w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                w4, w5, w6, w7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if vec_idx < n_vecs:
                    w0, w1, w2, w3, w4, w5, w6, w7 = _load_u32x8_evict_first(
                        base_x + Int64(vec_idx) * Int64(x_vec_bytes)
                    )
                    m0 = _absmax_bf16x8_u32x4((w0, w1, w2, w3))
                    m1 = _absmax_bf16x8_u32x4((w4, w5, w6, w7))
                    local_max = _max_f32(local_max, _max_f32(m0, m1))
                cached.append((w0, w1, w2, w3, w4, w5, w6, w7))
            elif cutlass.const_expr(wide256 and (not self.is_bf16)):
                f0, f1, f2, f3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                f4, f5, f6, f7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if vec_idx < n_vecs:
                    f0, f1, f2, f3, f4, f5, f6, f7 = _load_f32x8_evict_first(
                        base_x + Int64(vec_idx) * Int64(x_vec_bytes)
                    )
                    local_max = _max_f32(local_max, _absmax8_f32((f0, f1, f2, f3, f4, f5, f6, f7)))
                cached.append((f0, f1, f2, f3, f4, f5, f6, f7))
            elif cutlass.const_expr(self.is_bf16):
                w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if vec_idx < n_vecs:
                    w0, w1, w2, w3 = _load_u32x4_evict_first(
                        base_x + Int64(vec_idx) * Int64(x_vec_bytes)
                    )
                    local_max = _max_f32(local_max, _absmax_bf16x8_u32x4((w0, w1, w2, w3)))
                cached.append((w0, w1, w2, w3))
            else:
                f0, f1, f2, f3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if vec_idx < n_vecs:
                    f0, f1, f2, f3 = _load_f32x4_evict_first(
                        base_x + Int64(vec_idx) * Int64(x_vec_bytes)
                    )
                    local_max = _max_f32(local_max, _absmax4_f32((f0, f1, f2, f3)))
                cached.append((f0, f1, f2, f3))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        amax = _block_reduce_max(local_max, tx, n_warps, s_warp)
        scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
        if tx == Int32(0):
            _store_f32(s_ptr, scale)

        for v in cutlass.range_constexpr(vecs_per_thread):
            vec_idx = tx + Int32(v * block_threads)
            if vec_idx < n_vecs:
                q_ptr = base_q + Int64(vec_idx) * Int64(q_vec_bytes)
                if cutlass.const_expr(wide256 and self.is_bf16):
                    _scale_quant_store_bf16x16_u32x8(q_ptr, cached[v], inv_scale)
                elif cutlass.const_expr(wide256 and (not self.is_bf16)):
                    _scale_quant_store_e4m3x8(q_ptr, cached[v], inv_scale)
                elif cutlass.const_expr(self.is_bf16):
                    _scale_quant_store_bf16x8_u32x4(q_ptr, cached[v], inv_scale)
                else:
                    _scale_quant_store_e4m3x4(q_ptr, cached[v], inv_scale)

    @cute.kernel
    def _kernel_cta256_1v256(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 256, 1, True
        )

    @cute.kernel
    def _kernel_cta256_2v256(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 256, 2, True
        )

    @cute.kernel
    def _kernel_cta512_2v256(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 512, 2, True
        )

    @cute.kernel
    def _kernel_cta256_1v(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 256, 1, False
        )

    @cute.kernel
    def _kernel_cta256_2v(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 256, 2, False
        )

    @cute.kernel
    def _kernel_cta512_2v(
        self, x: cute.Tensor, out_q: cute.Tensor, out_scale: cute.Tensor,
        stride_x_bytes: Int64, stride_q_bytes: Int64, n_vecs: Int32, scale_ue8m0: Int32,
    ):
        self._body_cta_reg(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes, n_vecs, scale_ue8m0, 512, 2, False
        )

    @cute.kernel
    def _kernel_cta512_loop(
        self,
        x: cute.Tensor,
        out_q: cute.Tensor,
        out_scale: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        n_vecs: Int32,
        scale_ue8m0: Int32,
    ):
        """Arbitrary-K per-token 2-pass kernel (512 threads = 16 warps, 1 barrier)."""
        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((16,)), 16)

        row, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        row64 = Int64(row)
        base_x = ptr_to_i64(x.iterator) + row64 * stride_x_bytes
        base_q = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * Int64(4)
        q_vec_bytes: cutlass.Constexpr[int] = self.elems_per_thread

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        local_max = Float32(0.0)
        v = tx
        while v < n_vecs:
            if cutlass.const_expr(self.is_bf16):
                vals = _load_bf16x8_cached(base_x + Int64(v) * Int64(16))
                local_max = _max_f32(local_max, _absmax8_f32(vals))
            else:
                vals = _load_f32x4_cached(base_x + Int64(v) * Int64(16))
                local_max = _max_f32(local_max, _absmax4_f32(vals))
            v = v + Int32(512)

        amax = _block_reduce_max(local_max, tx, 16, s_warp)
        scale, inv_scale = _compute_fp8_scale(amax, scale_ue8m0)
        if tx == Int32(0):
            _store_f32(s_ptr, scale)

        v = tx
        while v < n_vecs:
            if cutlass.const_expr(self.is_bf16):
                vals = load_bf16x8_evict_first(base_x + Int64(v) * Int64(16))
                _scale_quant_store_e4m3x8(base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale)
            else:
                vals = _load_f32x4_evict_first(base_x + Int64(v) * Int64(16))
                _scale_quant_store_e4m3x4(base_q + Int64(v) * Int64(q_vec_bytes), vals, inv_scale)
            v = v + Int32(512)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT compilation entrypoints & CuteAotSpec helpers
# ---------------------------------------------------------------------------


def compile_mxfp8_quant_sm100(
    arch_tag: str,
    *,
    in_dtype: str = "bf16",
    swizzled: bool = True,
    use_pdl: bool = True,
) -> Any:
    """Compile Mxfp8QuantSm100 with TVM-FFI ABI and dynamic SymInt (M, K%32==0, stride)."""
    in_ty = BFloat16 if in_dtype == "bf16" else Float32
    stride_div = 8 if in_dtype == "bf16" else 4
    num_rows = cute.sym_int32()
    dim_k = cute.sym_int32(divisibility=32)
    stride_x = cute.sym_int64()

    fake_x = make_fake_tensor(in_ty, (num_rows, dim_k), stride=(stride_x, 1), assumed_align=16)
    fake_out_q = make_fake_compact_tensor(
        Uint8, (num_rows, dim_k), stride_order=(1, 0), assumed_align=16
    )
    if swizzled:
        n_scale_bytes = cute.sym_int64()
        fake_out_scale = make_fake_compact_tensor(Uint8, (n_scale_bytes,), assumed_align=16)
    else:
        num_groups = cute.sym_int32()
        fake_out_scale = make_fake_compact_tensor(
            Uint8, (num_rows, num_groups), stride_order=(1, 0), assumed_align=1
        )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        Mxfp8QuantSm100(in_dtype=in_dtype, swizzled=swizzled, use_pdl=use_pdl),
        fake_x,
        fake_out_q,
        fake_out_scale,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_fp8_quant_sm100(
    arch_tag: str,
    *,
    in_dtype: str = "bf16",
    mode: str = "group",
    use_pdl: bool = True,
) -> Any:
    """Compile Fp8QuantGroupSm100 or Fp8QuantPerTokenSm100 with TVM-FFI ABI and dynamic SymInt."""
    in_ty = BFloat16 if in_dtype == "bf16" else Float32
    stride_div = 8 if in_dtype == "bf16" else 4
    num_rows = cute.sym_int32()
    stride_x = cute.sym_int64()
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    if mode == "group":
        dim_k = cute.sym_int32(divisibility=8)
        num_groups = cute.sym_int32()
        fake_x = make_fake_tensor(in_ty, (num_rows, dim_k), stride=(stride_x, 1), assumed_align=16)
        fake_out_q = make_fake_compact_tensor(
            Uint8, (num_rows, dim_k), stride_order=(1, 0), assumed_align=16
        )
        fake_out_scale = make_fake_compact_tensor(
            Float32, (num_rows, num_groups), stride_order=(1, 0), assumed_align=4
        )
        return cute.compile(
            Fp8QuantGroupSm100(in_dtype=in_dtype, use_pdl=use_pdl),
            fake_x,
            fake_out_q,
            fake_out_scale,
            Int32(128),
            Int32(0),
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    if mode == "per_token":
        dim_k = cute.sym_int32(divisibility=stride_div)
        fake_x = make_fake_tensor(in_ty, (num_rows, dim_k), stride=(stride_x, 1), assumed_align=16)
        fake_out_q = make_fake_compact_tensor(
            Uint8, (num_rows, dim_k), stride_order=(1, 0), assumed_align=16
        )
        fake_out_scale = make_fake_compact_tensor(
            Float32, (num_rows, 1), stride_order=(1, 0), assumed_align=4
        )
        return cute.compile(
            Fp8QuantPerTokenSm100(in_dtype=in_dtype, use_pdl=use_pdl),
            fake_x,
            fake_out_q,
            fake_out_scale,
            Int32(0),
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    raise ValueError(f"Unsupported mode={mode!r}; expected 'group' or 'per_token'")


def get_quant_aot_specs() -> list[CuteAotSpec]:
    """Return all 8 CuteAotSpec entries (4 `mxfp8_quant` + 4 `fp8_quant`)."""
    specs: list[CuteAotSpec] = []
    for in_dtype in ("bf16", "fp32"):
        for swizzled in (False, True):
            layout_desc = (
                "swizzled 128x4 (SWIZZLE_32_4_4, 1D uint8 scale buffer, in-kernel zero-padding)"
                if swizzled
                else "linear 2D [M, K//32] uint8 scale buffer"
            )
            specs.append(
                CuteAotSpec(
                    op_name="mxfp8_quant",
                    static_key=canonicalize_key(in_dtype=in_dtype, swizzled=swizzled),
                    compile_fn=lambda arch, dt=in_dtype, sw=swizzled: compile_mxfp8_quant_sm100(
                        arch, in_dtype=dt, swizzled=sw, use_pdl=True
                    ),
                    description=(
                        f"OCP MXFP8 E4M3FN+UE8M0 (group_size=32) from {in_dtype}, "
                        f"{layout_desc}, adaptive 128b/256b + packed u32 scale + PDL"
                    ),
                )
            )
    for in_dtype in ("bf16", "fp32"):
        for mode in ("group", "per_token"):
            mode_desc = (
                "dynamic per-token-group (group_size%8==0, 256b/128b zero-SMEM hot paths)"
                if mode == "group"
                else "dynamic per-token whole-row (256b/128b single-pass register-resident up to K=16384/8192)"
            )
            specs.append(
                CuteAotSpec(
                    op_name="fp8_quant",
                    static_key=canonicalize_key(in_dtype=in_dtype, mode=mode),
                    compile_fn=lambda arch, dt=in_dtype, md=mode: compile_fp8_quant_sm100(
                        arch, in_dtype=dt, mode=md, use_pdl=True
                    ),
                    description=(
                        f"Dynamic FP8 E4M3FN from {in_dtype}, {mode_desc}, "
                        f"optional UE8M0 power-of-2 scale, dynamic SymInt, PDL"
                    ),
                )
            )
    return specs
