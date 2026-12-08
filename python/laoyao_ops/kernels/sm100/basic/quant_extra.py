"""Blackwell SM100/SM103 CuTe DSL kernels for static FP8 and OCP MXFP4 quantization.

Implements two AOT-compilable TVM-FFI kernels targeting NVIDIA Blackwell (SM100/SM103):

1. `Fp8StaticQuantSm100` (`op_name="fp8_static_quant"`):
   Static per-tensor FP8 E4M3FN quantization matching vLLM `static_scaled_fp8_quant`:
     inv_scale = 0.0 if scale == 0.0 else (1.0 / scale)   (IEEE div.rn.f32)
     out_q     = cvt.rn.satfinite.e4m3x2.f32(x * inv_scale)
   - Specializations: `in_dtype in ("bf16", "fp32")` x `scale_mode in ("tensor", "scalar")` (4 symbols).
   - Runtime TVM-FFI ABI (stream auto-injected via TVM-FFI env stream):
       * `scale_mode="tensor"`: `fn(x, scale_f32_1d, out_q_u8)` (100% CUDA Graph safe, coherent L2 load)
       * `scale_mode="scalar"`: `fn(x, scale_f32, out_q_u8)`
     where:
       - `x`: 2D `[M, K]` (`bf16` or `fp32`), stride `(S_x, 1)` (`S_x % 8 == 0` bf16 / `S_x % 4 == 0` fp32
         when `M > 1`), `K > 0`, `K % 8 == 0` (bf16) / `K % 4 == 0` (fp32), 16B aligned.
       - `out_q_u8`: contiguous 2D `[M, K]` `uint8` (zero-copy `.view(torch.uint8)` of `float8_e4m3fn`),
         8B aligned (bf16) / 4B aligned (fp32).

2. `Mxfp4QuantSm100` (`op_name="mxfp4_quant"`):
   Exact OCP MXFP4 (`group_size=32`, E2M1FN packed 2/byte + UE8M0 power-of-2 scale) matching
   Kimi-K3 `dsa_indexer_mxfp4.py:_mxfp4_quant` bit-for-bit:
     amax       = max(|x_block|) over 32 elements
     log2_scale = clamp(ceil(log2(max(amax, 6.0 * 2^-126) / 6.0)), -127.0, 127.0)
     ue8m0      = uint8(log2_scale + 127)
     inv_scale  = exp2(-log2_scale)
     packed     = cvt.rn.satfinite.e2m1x2.f32(odd * inv_scale, even * inv_scale)
   - Specializations: `in_dtype in ("bf16", "fp32")` (2 symbols).
   - Runtime TVM-FFI ABI (stream auto-injected via TVM-FFI env stream):
       `fn(x, out_q_u8, out_scale_u8)`
     where:
       - `x`: 2D `[M, K]` (`bf16` or `fp32`), stride `(S_x, 1)`, `K > 0, K % 32 == 0`, 16B aligned.
       - `out_q_u8`: contiguous 2D `[M, K // 2]` `uint8` (even element in low nibble, odd in high nibble),
         16B aligned.
       - `out_scale_u8`: contiguous 2D `[M, K // 32]` `uint8` (also accepts zero-copy `.view(torch.uint8)`
         of contiguous `[M, K // 128]` `int32` little-endian packed UE8M0x4 when `K % 128 == 0`).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import load_bf16x8_evict_first, ptr_to_i64
from laoyao_ops.kernels.sm100.basic.quant import (
    _absmax4_f32,
    _absmax8_f32,
    _load_f32x4_evict_first,
    _load_f32x8_evict_first,
    _load_u32x4_evict_first,
    _load_u32x8_evict_first,
    _scale_quant_store_bf16x16_u32x8,
    _scale_quant_store_bf16x8_u32x4,
    _scale_quant_store_e4m3x4,
    _scale_quant_store_e4m3x8,
    _store_u32,
    _store_u8,
    _warp_reduce_max,
)


# ---------------------------------------------------------------------------
# Inline-PTX primitives for static FP8 reciprocal & OCP MXFP4 (E2M1FN)
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_f32_coherent(ptr_addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent L2-cached 32-bit float load (no `.nc`; safe on PDL-produced device scalars)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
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
def _rcp_scale_f32(scale: Float32, *, loc=None, ip=None) -> Float32:
    """Exact vLLM `fp8_reciprocal_scale`: `0.0f if scale == 0.0f else div.rn.f32(1.0f, scale)`."""
    code = (
        "{ .reg .f32 inv; .reg .pred p0; "
        "setp.eq.f32 p0, $1, 0f00000000; "
        "div.rn.f32 inv, 0f3f800000, $1; "
        "selp.f32 $0, 0f00000000, inv, p0; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [scale.ir_value(loc=loc, ip=ip)],
        code,
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _absmax_bf16x16_u32x8(words: Any, *, loc=None, ip=None) -> Float32:
    """Packed SM100+ bf16x2 absmax across 8 uint32 words (16 bf16) -> exact NaN-safe FP32 max."""
    code = (
        "{ .reg .b32 a<8>, m<4>, lo, hi; "
        "abs.bf16x2 a0, $1; abs.bf16x2 a1, $2; max.bf16x2 m0, a0, a1; "
        "abs.bf16x2 a2, $3; abs.bf16x2 a3, $4; max.bf16x2 m1, a2, a3; "
        "abs.bf16x2 a4, $5; abs.bf16x2 a5, $6; max.bf16x2 m2, a4, a5; "
        "abs.bf16x2 a6, $7; abs.bf16x2 a7, $8; max.bf16x2 m3, a6, a7; "
        "max.bf16x2 m0, m0, m1; max.bf16x2 m2, m2, m3; "
        "max.bf16x2 m0, m0, m2; "
        "shl.b32 lo, m0, 16; and.b32 hi, m0, 0xffff0000; "
        "max.f32 $0, lo, hi; }"
    )
    val = llvm.inline_asm(
        Float32.mlir_type,
        [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        code,
        "=f,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _compute_mxfp4_scale(amax: Float32, *, loc=None, ip=None) -> tuple[Uint32, Float32]:
    """Division-free bit-exact UE8M0 byte `sf` in [1, 254] & `inv_scale = 2^(127 - sf)`.

    Bit-for-bit identical to `min(ceil(log2(max(amax, 6.0*2^-126) / 6.0)) + 127, 254)` over all
    FP32 bit patterns (verified exhaustively across all 2^23 mantissas, subnormals, +inf, NaN):
      - `clamped = max.f32(amax, 0f01c00000)` (`6.0 * 2^-126`, normal with exp >= 3).
      - Because `6.0 = 1.5 * 2^2` (`mant == 0x400000` exact), `clamped <= 6.0 * 2^k` iff
        `mant(clamped) <= 0x400000`; adding `0x003fffff` carries +1 into `exp` iff `mant > 0x400000`.
      - Thus `sf = ((bits + 0x003fffff) >> 23) - 2`, with `+inf` (`0x7f800000`) clamped to `254`.
      - `inv_scale = 0x00400000 (2^-127)` if `sf == 254` else `u32_to_f32((254 - sf) << 23)`.
    """
    code = (
        "{ .reg .f32 clamped; "
        ".reg .u32 bits, sf, inv_bits; "
        ".reg .pred p_inf, p_sf254; "
        "max.f32 clamped, $2, 0f01c00000; "
        "mov.b32 bits, clamped; "
        "setp.eq.u32 p_inf, bits, 0x7f800000; "
        "add.u32 sf, bits, 0x003fffff; "
        "shr.u32 sf, sf, 23; "
        "sub.u32 sf, sf, 2; "
        "selp.u32 sf, 254, sf, p_inf; "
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
def _scale_quant_store_e2m1x16_bf16_u32x8(
    ptr_addr: Int64, words: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Unpack 8 x bf16x2 uint32 words, scale by `inv_scale`, convert to E2M1x2, store 64 bits."""
    code = (
        "{ .reg .b32 b<16>; .reg .f32 y<16>; .reg .b8 q<8>; .reg .b32 w0, w1; "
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
        "cvt.rn.satfinite.e2m1x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e2m1x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e2m1x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e2m1x2.f32 q3, y7, y6; "
        "cvt.rn.satfinite.e2m1x2.f32 q4, y9, y8; "
        "cvt.rn.satfinite.e2m1x2.f32 q5, y11, y10; "
        "cvt.rn.satfinite.e2m1x2.f32 q6, y13, y12; "
        "cvt.rn.satfinite.e2m1x2.f32 q7, y15, y14; "
        "mov.b32 w0, {q0, q1, q2, q3}; "
        "mov.b32 w1, {q4, q5, q6, q7}; "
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
        "l,r,r,r,r,r,r,r,r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _scale_quant_store_e2m1x8(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 8 x fp32 by `inv_scale`, pack via cvt.rn.satfinite.e2m1x2.f32, store 32 bits."""
    code = (
        "{ .reg .f32 y<8>; .reg .b8 q<4>; .reg .b32 w0; "
        "mul.rn.f32 y0, $1, $9; mul.rn.f32 y1, $2, $9; "
        "mul.rn.f32 y2, $3, $9; mul.rn.f32 y3, $4, $9; "
        "mul.rn.f32 y4, $5, $9; mul.rn.f32 y5, $6, $9; "
        "mul.rn.f32 y6, $7, $9; mul.rn.f32 y7, $8, $9; "
        "cvt.rn.satfinite.e2m1x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e2m1x2.f32 q1, y3, y2; "
        "cvt.rn.satfinite.e2m1x2.f32 q2, y5, y4; "
        "cvt.rn.satfinite.e2m1x2.f32 q3, y7, y6; "
        "mov.b32 w0, {q0, q1, q2, q3}; "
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
        "l,f,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _scale_quant_store_e2m1x4(
    ptr_addr: Int64, vals: Any, inv_scale: Float32, *, loc=None, ip=None
) -> None:
    """Scale 4 x fp32 by `inv_scale`, pack via cvt.rn.satfinite.e2m1x2.f32, store 16 bits."""
    code = (
        "{ .reg .f32 y<4>; .reg .b8 q0, q1; .reg .b16 h0; "
        "mul.rn.f32 y0, $1, $5; mul.rn.f32 y1, $2, $5; "
        "mul.rn.f32 y2, $3, $5; mul.rn.f32 y3, $4, $5; "
        "cvt.rn.satfinite.e2m1x2.f32 q0, y1, y0; "
        "cvt.rn.satfinite.e2m1x2.f32 q1, y3, y2; "
        "mov.b16 h0, {q0, q1}; "
        "st.global.b16 [$0], h0; }"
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


# ---------------------------------------------------------------------------
# Kernel 1: Static per-tensor FP8 quantization (`fp8_static_quant`)
# ---------------------------------------------------------------------------


class _Fp8StaticQuantBase:
    """Shared SM100/SM103 implementation for tensor-scale and scalar-scale static FP8 quant."""

    def __init__(
        self,
        *,
        in_dtype: str = "bf16",
        is_tensor_scale: bool = True,
        decode_threads: int = 64,
        prefill_threads: int = 256,
        decode_max_vecs: int = 148 * 256,
        use_pdl: bool = True,
    ) -> None:
        if in_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'fp32'")
        self.in_dtype = in_dtype
        self.is_bf16 = in_dtype == "bf16"
        self.is_tensor_scale = bool(is_tensor_scale)
        self.elem_bytes = 2 if self.is_bf16 else 4
        self.vec_v128 = 8 if self.is_bf16 else 4
        self.vec_v256 = 16 if self.is_bf16 else 8
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_vecs = decode_max_vecs
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _launch(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = Int32(x.shape[0])
        K = Int32(x.shape[1])
        if M > Int32(0) and K > Int32(0):
            stride_x_bytes = Int64(x.stride[0]) * Int64(self.elem_bytes)
            stride_q_bytes = Int64(K)
            vecs_per_row_128 = K // Int32(self.vec_v128)
            total_vecs_128 = M * vecs_per_row_128

            base_x = ptr_to_i64(x.iterator)
            base_q = ptr_to_i64(out_q.iterator)
            q_align_mask = Int64(15) if cutlass.const_expr(self.is_bf16) else Int64(7)
            k_v256_mask = Int32(15) if cutlass.const_expr(self.is_bf16) else Int32(7)
            use_v256 = (
                (total_vecs_128 > Int32(self.decode_max_vecs))
                and ((K & k_v256_mask) == Int32(0))
                and ((base_x & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_x_bytes & Int64(31)) == Int64(0)))
                and ((base_q & q_align_mask) == Int64(0))
            )

            if use_v256:
                vecs_per_row = K // Int32(self.vec_v256)
                total_vecs = M * vecs_per_row
                fdd_v = cute.fast_divmod_create_divisor_v2(vecs_per_row)
                grid_x = (total_vecs - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                self._kernel_v256(
                    x,
                    scale_t,
                    scale_val,
                    out_q,
                    stride_x_bytes,
                    stride_q_bytes,
                    total_vecs,
                    fdd_v,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                fdd_v = cute.fast_divmod_create_divisor_v2(vecs_per_row_128)
                if total_vecs_128 <= Int32(self.decode_max_vecs):
                    grid_x = (total_vecs_128 - Int32(1)) // Int32(self.decode_threads) + Int32(1)
                    self._kernel_v128_dec(
                        x,
                        scale_t,
                        scale_val,
                        out_q,
                        stride_x_bytes,
                        stride_q_bytes,
                        total_vecs_128,
                        fdd_v,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid_x = (total_vecs_128 - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                    self._kernel_v128_pre(
                        x,
                        scale_t,
                        scale_val,
                        out_q,
                        stride_x_bytes,
                        stride_q_bytes,
                        total_vecs_128,
                        fdd_v,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _body(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        total_vecs: Int32,
        fdd_v: cute.FastDivmodDivisorV2,
        block_threads: cutlass.Constexpr[int],
        wide256: cutlass.Constexpr[bool],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        vid = bx * Int32(block_threads) + tx
        in_bounds = vid < total_vecs
        safe_vid = vid if in_bounds else Int32(0)
        row, vcol = divmod(safe_vid, fdd_v)

        vec_elems: cutlass.Constexpr[int] = self.vec_v256 if wide256 else self.vec_v128
        row64 = Int64(row)
        elem_off = Int64(vcol) * Int64(vec_elems)
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + elem_off * Int64(self.elem_bytes)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + elem_off

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if in_bounds:
            if cutlass.const_expr(wide256 and self.is_bf16):
                words = _load_u32x8_evict_first(x_ptr)
                sc = (
                    _load_f32_coherent(ptr_to_i64(scale_t.iterator))
                    if cutlass.const_expr(self.is_tensor_scale)
                    else scale_val
                )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _scale_quant_store_bf16x16_u32x8(q_ptr, words, _rcp_scale_f32(sc))
            elif cutlass.const_expr(wide256 and (not self.is_bf16)):
                vals = _load_f32x8_evict_first(x_ptr)
                sc = (
                    _load_f32_coherent(ptr_to_i64(scale_t.iterator))
                    if cutlass.const_expr(self.is_tensor_scale)
                    else scale_val
                )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _scale_quant_store_e4m3x8(q_ptr, vals, _rcp_scale_f32(sc))
            elif cutlass.const_expr(self.is_bf16):
                words = _load_u32x4_evict_first(x_ptr)
                sc = (
                    _load_f32_coherent(ptr_to_i64(scale_t.iterator))
                    if cutlass.const_expr(self.is_tensor_scale)
                    else scale_val
                )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _scale_quant_store_bf16x8_u32x4(q_ptr, words, _rcp_scale_f32(sc))
            else:
                vals = _load_f32x4_evict_first(x_ptr)
                sc = (
                    _load_f32_coherent(ptr_to_i64(scale_t.iterator))
                    if cutlass.const_expr(self.is_tensor_scale)
                    else scale_val
                )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _scale_quant_store_e4m3x4(q_ptr, vals, _rcp_scale_f32(sc))
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_v128_dec(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        total_vecs: Int32,
        fdd_v: cute.FastDivmodDivisorV2,
    ):
        self._body(
            x, scale_t, scale_val, out_q, stride_x_bytes, stride_q_bytes,
            total_vecs, fdd_v, self.decode_threads, False,
        )

    @cute.kernel
    def _kernel_v128_pre(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        total_vecs: Int32,
        fdd_v: cute.FastDivmodDivisorV2,
    ):
        self._body(
            x, scale_t, scale_val, out_q, stride_x_bytes, stride_q_bytes,
            total_vecs, fdd_v, self.prefill_threads, False,
        )

    @cute.kernel
    def _kernel_v256(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stride_x_bytes: Int64,
        stride_q_bytes: Int64,
        total_vecs: Int32,
        fdd_v: cute.FastDivmodDivisorV2,
    ):
        self._body(
            x, scale_t, scale_val, out_q, stride_x_bytes, stride_q_bytes,
            total_vecs, fdd_v, self.prefill_threads, True,
        )


class Fp8StaticQuantTensorScaleSm100(_Fp8StaticQuantBase):
    """Static FP8 quantization reading a 1-element FP32 CUDA scale tensor in-kernel."""

    def __init__(self, *, in_dtype: str = "bf16", use_pdl: bool = True) -> None:
        super().__init__(in_dtype=in_dtype, is_tensor_scale=True, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scale_t: cute.Tensor,
        out_q: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self._launch(x, scale_t, Float32(1.0), out_q, stream)


class Fp8StaticQuantScalarScaleSm100(_Fp8StaticQuantBase):
    """Static FP8 quantization taking a host float32 scale scalar."""

    def __init__(self, *, in_dtype: str = "bf16", use_pdl: bool = True) -> None:
        super().__init__(in_dtype=in_dtype, is_tensor_scale=False, use_pdl=use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scale_val: Float32,
        out_q: cute.Tensor,
        stream: cuda.CUstream,
    ):
        # Pass `out_q` as dead-code-eliminated placeholder for `scale_t` (is_tensor_scale=False).
        self._launch(x, out_q, scale_val, out_q, stream)


# ---------------------------------------------------------------------------
# Kernel 2: OCP MXFP4 quantization (`mxfp4_quant`, group_size=32)
# ---------------------------------------------------------------------------


class Mxfp4QuantSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for OCP MXFP4 quantization (`mxfp4_quant`).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(x, out_q_u8, out_scale_u8)
    where:
        x:            2D [M, K] (`bf16` or `fp32`), stride=(S_x, 1), K % 32 == 0, 16B aligned
        out_q_u8:     contiguous 2D [M, K // 2] `uint8` (even=low nibble, odd=high nibble), 16B aligned
        out_scale_u8: contiguous 2D [M, K // 32] `uint8` (or `.view(torch.uint8)` of [M, K//128] int32)
    """

    def __init__(
        self,
        *,
        in_dtype: str = "bf16",
        decode_threads: int = 64,
        prefill_threads: int = 256,
        decode_max_groups: int = 148 * 64,
        use_pdl: bool = True,
    ) -> None:
        if in_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported in_dtype={in_dtype!r}; expected 'bf16' or 'fp32'")
        self.in_dtype = in_dtype
        self.is_bf16 = in_dtype == "bf16"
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
            stride_q_bytes = Int64(K >> Int32(1))
            fdd_g = cute.fast_divmod_create_divisor_v2(G)

            base_x = ptr_to_i64(x.iterator)
            base_s = ptr_to_i64(out_scale.iterator)
            use_v256 = (
                (total_groups > Int32(self.decode_max_groups))
                and ((base_x & Int64(31)) == Int64(0))
                and ((M == Int32(1)) or ((stride_x_bytes & Int64(31)) == Int64(0)))
            )
            pack_scale4 = (
                Int32(1)
                if (((G & Int32(3)) == Int32(0)) and ((base_s & Int64(3)) == Int64(0)))
                else Int32(0)
            )

            if use_v256:
                tpg_v256 = 2 if self.is_bf16 else 4
                groups_per_cta = self.prefill_threads // tpg_v256
                grid_x = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                self._kernel_v256(
                    x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
                    G, pack_scale4, total_groups, fdd_g,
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
                    self._kernel_dec(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
                        G, pack_scale4, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    groups_per_cta = self.prefill_threads // tpg_v128
                    grid_x = (total_groups - Int32(1)) // Int32(groups_per_cta) + Int32(1)
                    self._kernel_pre(
                        x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
                        G, pack_scale4, total_groups, fdd_g,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _store_scales(
        self,
        s_ptr: Int64,
        sf: Uint32,
        in_bounds,
        tx: Int32,
        lane_in_group: Int32,
        pack_scale4: Int32,
        tpg: cutlass.Constexpr[int],
    ):
        """Emit warp-packed 32-bit UE8M0x4 scale stores when G%4==0 (incl. pack_scale_int32), else 8-bit."""
        if pack_scale4 != Int32(0):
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

    @cute.jit
    def _quant_body(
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
        block_threads: cutlass.Constexpr[int],
        wide256: cutlass.Constexpr[bool],
    ):
        tpg: cutlass.Constexpr[int] = (2 if self.is_bf16 else 4) if wide256 else (4 if self.is_bf16 else 8)
        elems_per_thread: cutlass.Constexpr[int] = 32 // tpg
        groups_per_cta: cutlass.Constexpr[int] = block_threads // tpg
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
        g64 = Int64(g)
        elem_off = g64 * Int64(32) + Int64(lane_in_group * Int32(elems_per_thread))
        x_ptr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes + elem_off * Int64(self.elem_bytes)
        q_ptr = ptr_to_i64(out_q.iterator) + row64 * stride_q_bytes + (elem_off >> Int64(1))
        s_ptr = ptr_to_i64(out_scale.iterator) + row64 * Int64(G) + g64

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(wide256 and self.is_bf16):
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            w4, w5, w6, w7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_max = Float32(0.0)
            if in_bounds:
                w0, w1, w2, w3, w4, w5, w6, w7 = _load_u32x8_evict_first(x_ptr)
                local_max = _absmax_bf16x16_u32x8((w0, w1, w2, w3, w4, w5, w6, w7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 2)
            sf, inv_scale = _compute_mxfp4_scale(amax)
            if in_bounds:
                _scale_quant_store_e2m1x16_bf16_u32x8(
                    q_ptr, (w0, w1, w2, w3, w4, w5, w6, w7), inv_scale
                )
            self._store_scales(s_ptr, sf, in_bounds, tx, lane_in_group, pack_scale4, 2)
        elif cutlass.const_expr(wide256 and (not self.is_bf16)):
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = _load_f32x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 4)
            sf, inv_scale = _compute_mxfp4_scale(amax)
            if in_bounds:
                _scale_quant_store_e2m1x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
            self._store_scales(s_ptr, sf, in_bounds, tx, lane_in_group, pack_scale4, 4)
        elif cutlass.const_expr(self.is_bf16):
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v4, v5, v6, v7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3, v4, v5, v6, v7 = load_bf16x8_evict_first(x_ptr)
                local_max = _absmax8_f32((v0, v1, v2, v3, v4, v5, v6, v7))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 4)
            sf, inv_scale = _compute_mxfp4_scale(amax)
            if in_bounds:
                _scale_quant_store_e2m1x8(q_ptr, (v0, v1, v2, v3, v4, v5, v6, v7), inv_scale)
            self._store_scales(s_ptr, sf, in_bounds, tx, lane_in_group, pack_scale4, 4)
        else:
            v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            local_max = Float32(0.0)
            if in_bounds:
                v0, v1, v2, v3 = _load_f32x4_evict_first(x_ptr)
                local_max = _absmax4_f32((v0, v1, v2, v3))
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            amax = _warp_reduce_max(local_max, 8)
            sf, inv_scale = _compute_mxfp4_scale(amax)
            if in_bounds:
                _scale_quant_store_e2m1x4(q_ptr, (v0, v1, v2, v3), inv_scale)
            self._store_scales(s_ptr, sf, in_bounds, tx, lane_in_group, pack_scale4, 8)

    @cute.kernel
    def _kernel_dec(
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
        self._quant_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, pack_scale4, total_groups, fdd_g, self.decode_threads, False,
        )

    @cute.kernel
    def _kernel_pre(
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
        self._quant_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, pack_scale4, total_groups, fdd_g, self.prefill_threads, False,
        )

    @cute.kernel
    def _kernel_v256(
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
        self._quant_body(
            x, out_q, out_scale, stride_x_bytes, stride_q_bytes,
            G, pack_scale4, total_groups, fdd_g, self.prefill_threads, True,
        )


# ---------------------------------------------------------------------------
# AOT Compilation Entry Points & CuteAotSpec Matrix
# ---------------------------------------------------------------------------


def compile_fp8_static_quant_sm100(
    arch_tag: str,
    *,
    in_dtype: str = "bf16",
    scale_mode: str = "tensor",
    use_pdl: bool = True,
) -> Any:
    """Compile Fp8StaticQuant(Tensor|Scalar)ScaleSm100 with TVM-FFI ABI and dynamic SymInt."""
    in_ty = BFloat16 if in_dtype == "bf16" else Float32
    vec_div = 8 if in_dtype == "bf16" else 4
    num_rows = cute.sym_int32()
    dim_k = cute.sym_int32(divisibility=vec_div)
    stride_x = cute.sym_int64()

    fake_x = make_fake_tensor(in_ty, (num_rows, dim_k), stride=(stride_x, 1), assumed_align=16)
    fake_out_q = make_fake_compact_tensor(
        Uint8, (num_rows, dim_k), stride_order=(1, 0), assumed_align=vec_div
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    if scale_mode == "tensor":
        fake_scale = make_fake_compact_tensor(Float32, (1,), assumed_align=4)
        return cute.compile(
            Fp8StaticQuantTensorScaleSm100(in_dtype=in_dtype, use_pdl=use_pdl),
            fake_x,
            fake_scale,
            fake_out_q,
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    if scale_mode == "scalar":
        return cute.compile(
            Fp8StaticQuantScalarScaleSm100(in_dtype=in_dtype, use_pdl=use_pdl),
            fake_x,
            Float32(1.0),
            fake_out_q,
            fake_stream,
            options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
        )
    raise ValueError(f"Unsupported scale_mode={scale_mode!r}; expected 'tensor' or 'scalar'")


def compile_mxfp4_quant_sm100(
    arch_tag: str,
    *,
    in_dtype: str = "bf16",
    use_pdl: bool = True,
) -> Any:
    """Compile Mxfp4QuantSm100 with TVM-FFI ABI and dynamic SymInt."""
    in_ty = BFloat16 if in_dtype == "bf16" else Float32
    num_rows = cute.sym_int32()
    dim_k = cute.sym_int32(divisibility=32)
    dim_k_half = cute.sym_int32(divisibility=16)
    num_groups = cute.sym_int32()
    stride_x = cute.sym_int64()

    fake_x = make_fake_tensor(in_ty, (num_rows, dim_k), stride=(stride_x, 1), assumed_align=16)
    fake_out_q = make_fake_compact_tensor(
        Uint8, (num_rows, dim_k_half), stride_order=(1, 0), assumed_align=16
    )
    fake_out_scale = make_fake_compact_tensor(
        Uint8, (num_rows, num_groups), stride_order=(1, 0), assumed_align=1
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        Mxfp4QuantSm100(in_dtype=in_dtype, use_pdl=use_pdl),
        fake_x,
        fake_out_q,
        fake_out_scale,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_quant_extra_aot_specs() -> list[CuteAotSpec]:
    """Return 6 CuteAotSpec entries (4 `fp8_static_quant` + 2 `mxfp4_quant`)."""
    specs: list[CuteAotSpec] = []
    for in_dtype in ("bf16", "fp32"):
        for scale_mode in ("tensor", "scalar"):
            specs.append(
                CuteAotSpec(
                    op_name="fp8_static_quant",
                    static_key=canonicalize_key(in_dtype=in_dtype, scale_mode=scale_mode),
                    compile_fn=partial(
                        compile_fp8_static_quant_sm100,
                        in_dtype=in_dtype,
                        scale_mode=scale_mode,
                        use_pdl=True,
                    ),
                    description=(
                        f"Static per-tensor FP8 E4M3FN quant from {in_dtype} ({scale_mode} scale), "
                        "adaptive 128b/256b streaming loads + cvt.rn.satfinite.e4m3x2.f32 + PDL"
                    ),
                )
            )
    for in_dtype in ("bf16", "fp32"):
        specs.append(
            CuteAotSpec(
                op_name="mxfp4_quant",
                static_key=canonicalize_key(in_dtype=in_dtype),
                compile_fn=partial(
                    compile_mxfp4_quant_sm100,
                    in_dtype=in_dtype,
                    use_pdl=True,
                ),
                description=(
                    f"OCP MXFP4 E2M1FN+UE8M0 (group_size=32) from {in_dtype}, "
                    "matching dsa_indexer_mxfp4 bit-for-bit, adaptive 128b/256b + packed u32 scale + PDL"
                ),
            )
        )
    return specs
