"""Blackwell SM100/SM103 CuTe DSL kernels for SiTU-GLU and SwiGLU activations.

Implements two AOT-compilable TVM-FFI kernels targeting NVIDIA Blackwell (SM100/SM103):
  1. `SituAndMulSm100`: Kimi K3.1 Pro SiTU-GLU (SoftCap-GLU) activation:
       gate_out = beta * tanh(gate / beta) * sigmoid(gate)
       up_out   = linear_beta * tanh(up / linear_beta)   (if has_linear_beta else up)
       out      = bf16(gate_out * up_out)
  2. `SiluAndMulSm100`: Standard SwiGLU activation:
       out      = bf16(gate * sigmoid(gate) * up)

Key Blackwell SM100/SM103 optimizations:
  - 128-bit (`ld.global.v4.b32` / `st.global.v4.b32`, 8 x bf16) and large-Prefill
    256-bit (`ld.global.v8.u32` / `st.global.v8.u32`, 16 x bf16) vectorized memory ops
    selected dynamically on the host per launch (100% CUDA Graph compatible).
  - Read-once streaming load hints (`nc.L1::no_allocate.L2::cache_hint.L2::256B` with
    `L2::evict_first`) paired with normal L2-cached stores so freshly written outputs
    stay warm in the 126MB L2 for the downstream down-projection GEMM.
  - Native Blackwell SFU PTX instructions (`tanh.approx.f32`, `ex2.approx.ftz.f32`,
    `rcp.approx.ftz.f32`), bit-shift BF16->FP32 unpack, and packed `cvt.rn.bf16x2.f32`.
  - Flattened 1D grid with host-precomputed `FastDivmodDivisorV2` (zero GPU integer
    division, zero wasted threads across odd/non-power-of-two `D`, 64-bit row offsets).
  - Adaptive CTA geometry inside a single AOT symbol: 128-thread 128-bit CTAs for
    low-latency Decode (maximizing SM spread across 148 SMs) and 256-thread 128-bit /
    256-bit CTAs for high-bandwidth Prefill.
  - Pipelined Programmatic Dependent Launch (PDL): `griddepcontrol_wait` after address
    math and `griddepcontrol_launch_dependents` right after global loads.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    load_bf16x16_evict_first,
    load_bf16x8_evict_first,
    ptr_to_i64,
    store_bf16x16,
    store_bf16x8,
)


# ---------------------------------------------------------------------------
# Activation-specific Blackwell SM100/SM103 SFU math primitives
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

    Computes:
      (beta * tanh(g * inv_beta) * sigmoid(g)) * (linear_beta * tanh(u * inv_linear_beta))
    where sigmoid(g) = rcp.approx.ftz(1 + ex2.approx.ftz(-g * log2(e))).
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


# ---------------------------------------------------------------------------
# SiTU-GLU kernel: SituAndMulSm100
# ---------------------------------------------------------------------------


class SituAndMulSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for SiTU-GLU (`situ_and_mul`).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out, beta, linear_beta)
    where:
        gate_up: BF16 2D tensor [T, 2*D], stride=(S_in, 1), S_in % 8 == 0, 16B aligned
        out:     BF16 2D tensor [T, D],   stride=(S_out, 1), S_out % 8 == 0, 16B aligned
        beta:        float32 > 0 (e.g. 4.0)
        linear_beta: float32 > 0 when has_linear_beta=True (e.g. 25.0); ignored when False
    """

    def __init__(
        self,
        *,
        has_linear_beta: bool = True,
        decode_threads: int = 128,
        prefill_threads: int = 256,
        decode_max_vecs8: int = 148 * 128 * 2,
        v16_min_elems: int = 16 * 1024 * 1024,
        use_pdl: bool = True,
    ) -> None:
        self.has_linear_beta = has_linear_beta
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_vecs8 = decode_max_vecs8
        self.v16_min_elems = v16_min_elems
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        beta: Float32,
        linear_beta: Float32,
        stream: cuda.CUstream,
    ):
        T = Int32(gate_up.shape[0])
        D = Int32(out.shape[1])
        if T > Int32(0) and D > Int32(0):
            inv_beta = Float32(1.0) / beta
            inv_linear_beta = (
                Float32(1.0) / linear_beta
                if cutlass.const_expr(self.has_linear_beta)
                else Float32(0.0)
            )
            stride_in = Int64(gate_up.stride[0])
            stride_out = Int64(out.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            stride_out_bytes = stride_out * Int64(2)
            d_bytes = Int64(D) * Int64(2)
            total_elems = Int64(T) * Int64(D)

            base_in = ptr_to_i64(gate_up.iterator)
            base_out = ptr_to_i64(out.iterator)

            use_v16 = (
                (total_elems >= Int64(self.v16_min_elems))
                and ((D & Int32(15)) == Int32(0))
                and ((stride_in & Int64(15)) == Int64(0))
                and ((stride_out & Int64(15)) == Int64(0))
                and ((base_in & Int64(31)) == Int64(0))
                and ((base_out & Int64(31)) == Int64(0))
            )

            if use_v16:
                n_vecs16 = D // Int32(16)
                total_vecs16 = Int32(total_elems // Int64(16))
                grid16 = (total_vecs16 - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                fdd16 = cute.fast_divmod_create_divisor_v2(n_vecs16)
                if cutlass.const_expr(self.has_linear_beta):
                    self._kernel_v16_lb(
                        gate_up,
                        out,
                        stride_in_bytes,
                        stride_out_bytes,
                        d_bytes,
                        fdd16,
                        total_vecs16,
                        beta,
                        inv_beta,
                        linear_beta,
                        inv_linear_beta,
                    ).launch(
                        grid=(grid16, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    self._kernel_v16_nolb(
                        gate_up,
                        out,
                        stride_in_bytes,
                        stride_out_bytes,
                        d_bytes,
                        fdd16,
                        total_vecs16,
                        beta,
                        inv_beta,
                    ).launch(
                        grid=(grid16, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            else:
                n_vecs8 = D // Int32(8)
                total_vecs8 = Int32(total_elems // Int64(8))
                fdd8 = cute.fast_divmod_create_divisor_v2(n_vecs8)
                if total_vecs8 <= Int32(self.decode_max_vecs8):
                    grid8 = (total_vecs8 - Int32(1)) // Int32(self.decode_threads) + Int32(1)
                    if cutlass.const_expr(self.has_linear_beta):
                        self._kernel_v8_dec_lb(
                            gate_up,
                            out,
                            stride_in_bytes,
                            stride_out_bytes,
                            d_bytes,
                            fdd8,
                            total_vecs8,
                            beta,
                            inv_beta,
                            linear_beta,
                            inv_linear_beta,
                        ).launch(
                            grid=(grid8, 1, 1),
                            block=(self.decode_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        self._kernel_v8_dec_nolb(
                            gate_up,
                            out,
                            stride_in_bytes,
                            stride_out_bytes,
                            d_bytes,
                            fdd8,
                            total_vecs8,
                            beta,
                            inv_beta,
                        ).launch(
                            grid=(grid8, 1, 1),
                            block=(self.decode_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                else:
                    grid8 = (total_vecs8 - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                    if cutlass.const_expr(self.has_linear_beta):
                        self._kernel_v8_pre_lb(
                            gate_up,
                            out,
                            stride_in_bytes,
                            stride_out_bytes,
                            d_bytes,
                            fdd8,
                            total_vecs8,
                            beta,
                            inv_beta,
                            linear_beta,
                            inv_linear_beta,
                        ).launch(
                            grid=(grid8, 1, 1),
                            block=(self.prefill_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        self._kernel_v8_pre_nolb(
                            gate_up,
                            out,
                            stride_in_bytes,
                            stride_out_bytes,
                            d_bytes,
                            fdd8,
                            total_vecs8,
                            beta,
                            inv_beta,
                        ).launch(
                            grid=(grid8, 1, 1),
                            block=(self.prefill_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )

    @cute.jit
    def _body_v8_lb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
        threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(16)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x8_evict_first(in_ptr)
            us = load_bf16x8_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [
                _situ_f32_with_linear_beta(
                    gs[i], us[i], beta, inv_beta, linear_beta, inv_linear_beta
                )
                for i in range(8)
            ]
            store_bf16x8(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _body_v8_nolb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
        threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(16)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x8_evict_first(in_ptr)
            us = load_bf16x8_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [_situ_f32_no_linear_beta(gs[i], us[i], beta, inv_beta) for i in range(8)]
            store_bf16x8(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_v8_dec_lb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        self._body_v8_lb(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.decode_threads,
        )

    @cute.kernel
    def _kernel_v8_pre_lb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        self._body_v8_lb(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            beta,
            inv_beta,
            linear_beta,
            inv_linear_beta,
            self.prefill_threads,
        )

    @cute.kernel
    def _kernel_v8_dec_nolb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
    ):
        self._body_v8_nolb(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            beta,
            inv_beta,
            self.decode_threads,
        )

    @cute.kernel
    def _kernel_v8_pre_nolb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
    ):
        self._body_v8_nolb(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            beta,
            inv_beta,
            self.prefill_threads,
        )

    @cute.kernel
    def _kernel_v16_lb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
        linear_beta: Float32,
        inv_linear_beta: Float32,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * self.prefill_threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(32)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x16_evict_first(in_ptr)
            us = load_bf16x16_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [
                _situ_f32_with_linear_beta(
                    gs[i], us[i], beta, inv_beta, linear_beta, inv_linear_beta
                )
                for i in range(16)
            ]
            store_bf16x16(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_v16_nolb(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        beta: Float32,
        inv_beta: Float32,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * self.prefill_threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(32)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x16_evict_first(in_ptr)
            us = load_bf16x16_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [_situ_f32_no_linear_beta(gs[i], us[i], beta, inv_beta) for i in range(16)]
            store_bf16x16(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# SwiGLU kernel: SiluAndMulSm100
# ---------------------------------------------------------------------------


class SiluAndMulSm100:
    """Blackwell SM100/SM103 CuTe DSL kernel for SwiGLU (`silu_and_mul`).

    Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
        fn(gate_up, out)
    where:
        gate_up: BF16 2D tensor [T, 2*D], stride=(S_in, 1), S_in % 8 == 0, 16B aligned
        out:     BF16 2D tensor [T, D],   stride=(S_out, 1), S_out % 8 == 0, 16B aligned
    """

    def __init__(
        self,
        *,
        decode_threads: int = 128,
        prefill_threads: int = 256,
        decode_max_vecs8: int = 148 * 128 * 2,
        v16_min_elems: int = 16 * 1024 * 1024,
        use_pdl: bool = True,
    ) -> None:
        self.decode_threads = decode_threads
        self.prefill_threads = prefill_threads
        self.decode_max_vecs8 = decode_max_vecs8
        self.v16_min_elems = v16_min_elems
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        T = Int32(gate_up.shape[0])
        D = Int32(out.shape[1])
        if T > Int32(0) and D > Int32(0):
            stride_in = Int64(gate_up.stride[0])
            stride_out = Int64(out.stride[0])
            stride_in_bytes = stride_in * Int64(2)
            stride_out_bytes = stride_out * Int64(2)
            d_bytes = Int64(D) * Int64(2)
            total_elems = Int64(T) * Int64(D)

            base_in = ptr_to_i64(gate_up.iterator)
            base_out = ptr_to_i64(out.iterator)

            use_v16 = (
                (total_elems >= Int64(self.v16_min_elems))
                and ((D & Int32(15)) == Int32(0))
                and ((stride_in & Int64(15)) == Int64(0))
                and ((stride_out & Int64(15)) == Int64(0))
                and ((base_in & Int64(31)) == Int64(0))
                and ((base_out & Int64(31)) == Int64(0))
            )

            if use_v16:
                n_vecs16 = D // Int32(16)
                total_vecs16 = Int32(total_elems // Int64(16))
                grid16 = (total_vecs16 - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                fdd16 = cute.fast_divmod_create_divisor_v2(n_vecs16)
                self._kernel_v16(
                    gate_up,
                    out,
                    stride_in_bytes,
                    stride_out_bytes,
                    d_bytes,
                    fdd16,
                    total_vecs16,
                ).launch(
                    grid=(grid16, 1, 1),
                    block=(self.prefill_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                n_vecs8 = D // Int32(8)
                total_vecs8 = Int32(total_elems // Int64(8))
                fdd8 = cute.fast_divmod_create_divisor_v2(n_vecs8)
                if total_vecs8 <= Int32(self.decode_max_vecs8):
                    grid8 = (total_vecs8 - Int32(1)) // Int32(self.decode_threads) + Int32(1)
                    self._kernel_v8_dec(
                        gate_up,
                        out,
                        stride_in_bytes,
                        stride_out_bytes,
                        d_bytes,
                        fdd8,
                        total_vecs8,
                    ).launch(
                        grid=(grid8, 1, 1),
                        block=(self.decode_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid8 = (total_vecs8 - Int32(1)) // Int32(self.prefill_threads) + Int32(1)
                    self._kernel_v8_pre(
                        gate_up,
                        out,
                        stride_in_bytes,
                        stride_out_bytes,
                        d_bytes,
                        fdd8,
                        total_vecs8,
                    ).launch(
                        grid=(grid8, 1, 1),
                        block=(self.prefill_threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _body_v8(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
        threads: cutlass.Constexpr[int],
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(16)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x8_evict_first(in_ptr)
            us = load_bf16x8_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [_silu_f32(gs[i], us[i]) for i in range(8)]
            store_bf16x8(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_v8_dec(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
    ):
        self._body_v8(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            self.decode_threads,
        )

    @cute.kernel
    def _kernel_v8_pre(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
    ):
        self._body_v8(
            gate_up,
            out,
            stride_in_bytes,
            stride_out_bytes,
            d_bytes,
            fdd,
            total_vecs,
            self.prefill_threads,
        )

    @cute.kernel
    def _kernel_v16(
        self,
        gate_up: cute.Tensor,
        out: cute.Tensor,
        stride_in_bytes: Int64,
        stride_out_bytes: Int64,
        d_bytes: Int64,
        fdd: cute.FastDivmodDivisorV2,
        total_vecs: Int32,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        tid = bx * self.prefill_threads + tx
        in_bounds = tid < total_vecs
        safe_tid = tid if in_bounds else Int32(0)
        row, col_vec = divmod(safe_tid, fdd)
        row64 = Int64(row)
        col_bytes = Int64(col_vec) * Int64(32)
        in_ptr = ptr_to_i64(gate_up.iterator) + row64 * stride_in_bytes + col_bytes
        out_ptr = ptr_to_i64(out.iterator) + row64 * stride_out_bytes + col_bytes

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if in_bounds:
            gs = load_bf16x16_evict_first(in_ptr)
            us = load_bf16x16_evict_first(in_ptr + d_bytes)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            outs = [_silu_f32(gs[i], us[i]) for i in range(16)]
            store_bf16x16(out_ptr, outs)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT compilation entrypoints & CuteAotSpec helpers
# ---------------------------------------------------------------------------


def _make_fake_activation_tensors():
    """Symbolic 2D row-strided BF16 fake tensors for gate_up [T, 2*D] -> out [T, D]."""
    num_rows = cute.sym_int32()
    dim_out = cute.sym_int32(divisibility=8)
    dim_in = cute.sym_int32(divisibility=16)
    stride_in = cute.sym_int64(divisibility=8)
    stride_out = cute.sym_int64(divisibility=8)
    fake_gate_up = make_fake_tensor(
        cutlass.BFloat16,
        (num_rows, dim_in),
        stride=(stride_in, 1),
        assumed_align=16,
    )
    fake_out = make_fake_tensor(
        cutlass.BFloat16,
        (num_rows, dim_out),
        stride=(stride_out, 1),
        assumed_align=16,
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return fake_gate_up, fake_out, fake_stream


def compile_situ_and_mul_sm100(
    arch_tag: str,
    *,
    has_linear_beta: bool = True,
    decode_threads: int = 128,
    prefill_threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile SituAndMulSm100 with TVM-FFI ABI and dynamic SymInt (T, D, strides)."""
    fake_gate_up, fake_out, fake_stream = _make_fake_activation_tensors()
    return cute.compile(
        SituAndMulSm100(
            has_linear_beta=has_linear_beta,
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            use_pdl=use_pdl,
        ),
        fake_gate_up,
        fake_out,
        Float32(4.0),
        Float32(25.0),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_silu_and_mul_sm100(
    arch_tag: str,
    *,
    decode_threads: int = 128,
    prefill_threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile SiluAndMulSm100 with TVM-FFI ABI and dynamic SymInt (T, D, strides)."""
    fake_gate_up, fake_out, fake_stream = _make_fake_activation_tensors()
    return cute.compile(
        SiluAndMulSm100(
            decode_threads=decode_threads,
            prefill_threads=prefill_threads,
            use_pdl=use_pdl,
        ),
        fake_gate_up,
        fake_out,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_activation_aot_specs() -> list[CuteAotSpec]:
    """Return CuteAotSpec entries for `situ_and_mul` (linear_beta=True/False) and `silu_and_mul`."""
    return [
        CuteAotSpec(
            op_name="situ_and_mul",
            static_key=canonicalize_key(dtype="bf16", has_linear_beta=True),
            compile_fn=lambda arch: compile_situ_and_mul_sm100(
                arch, has_linear_beta=True, decode_threads=128, prefill_threads=256, use_pdl=True
            ),
            description=(
                "Kimi-K3.1 SiTU-GLU bf16 with up softcap (linear_beta), "
                "dynamic SymInt (T, D%8==0, 2D row-strided), adaptive 128b/256b + PDL"
            ),
        ),
        CuteAotSpec(
            op_name="situ_and_mul",
            static_key=canonicalize_key(dtype="bf16", has_linear_beta=False),
            compile_fn=lambda arch: compile_situ_and_mul_sm100(
                arch, has_linear_beta=False, decode_threads=128, prefill_threads=256, use_pdl=True
            ),
            description=(
                "Kimi-K3.1 SiTU-GLU bf16 without up softcap (linear_beta=None), "
                "dynamic SymInt (T, D%8==0, 2D row-strided), adaptive 128b/256b + PDL"
            ),
        ),
        CuteAotSpec(
            op_name="silu_and_mul",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=lambda arch: compile_silu_and_mul_sm100(
                arch, decode_threads=128, prefill_threads=256, use_pdl=True
            ),
            description=(
                "SwiGLU (silu_and_mul) bf16, dynamic SymInt (T, D%8==0, 2D row-strided), "
                "adaptive 128b/256b + PDL"
            ),
        ),
    ]
