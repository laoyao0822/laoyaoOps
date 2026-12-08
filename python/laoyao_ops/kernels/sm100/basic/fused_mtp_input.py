"""Blackwell SM100/SM103 CuTe DSL kernel for Kimi-K3 Fused MTP Input (`fused_mtp_input`).

Fuses position-0 masking of `inputs_embeds`, dual RMSNorm (`enorm` and `hnorm`), and
concatenation into `[T, 2*H]` in a single AOT kernel launch with `grid = (T, 2, 1)`:
  - `pid_y == 0`: if `positions[t] == 0`, writes zeros to `out[t, :H]`; else writes
    `(inputs_embeds[t].float() * rsqrt(mean(inputs_embeds[t].float()^2) + eps) * enorm_weight.float()).to(bf16)`
  - `pid_y == 1`: writes
    `(previous_hidden_states[t].float() * rsqrt(mean(previous_hidden_states[t].float()^2) + eps) * hnorm_weight.float()).to(bf16)`
    into `out[t, H:2*H]`.

Key SM100/SM103 optimizations:
- General `H <= 8192` (`H % 16 == 0`, 32B-aligned) 256-bit `v8` single-pass path (`block=256`,
  up to `2 x 16 = 32` elems/thread, weight preloaded before `griddepcontrol_wait()`).
- General `H <= 4096` (`H % 8 == 0`, 16B-aligned) 128-bit `v4` single-pass path (`block=256`,
  up to `2 * 8 = 16` elems/thread, zero-barrier warp-only for `H <= 256`).
- Universal 2-pass `v4` path (`block=256`) supporting ANY dynamic `H > 0, H % 8 == 0`.
- Fast zero-fill short-circuit when `positions[t] == 0` (skips `inputs_embeds` reads and
  reduction completely).
- Supports `positions` in `int32` and `int64`, row-strided 2D inputs/output, `T == 0` guard,
  PDL (`use_pdl=True`), and 100% CUDA Graph compatibility.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    compute_inv_rms,
    load_u32x4_addr,
    load_u32x8_addr,
    pairwise_sum,
    ptr_to_i64,
    sq_accum_bf16x2,
    store_u32x4_addr,
    store_u32x8_addr,
    warp_reduce_sum,
)

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
    or cute_utils.SmemAllocator
)

SUPPORTED_POS_DTYPES: tuple[str, ...] = ("int32", "int64")


@dsl_user_op
def _load_i32_l2(addr: Int64, *, loc=None, ip=None) -> Int32:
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
def _load_i64_l2(addr: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.s64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _norm_mul_f32_bf16x2(
    x_word: Uint32, w_word: Uint32, inv_rms: Float32, *, loc=None, ip=None
) -> Uint32:
    """Single-cast FP32 RMSNorm: bf16(x_f32 * inv_rms * w_f32) packed as bf16x2."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            x_word.ir_value(loc=loc, ip=ip),
            w_word.ir_value(loc=loc, ip=ip),
            inv_rms.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 xlo, xhi, wlo, whi; .reg .f32 y0, y1; .reg .b64 x2, w2, s2, y2; "
        "shl.b32 xlo, $1, 16; and.b32 xhi, $1, 0xffff0000; "
        "shl.b32 wlo, $2, 16; and.b32 whi, $2, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi}; mov.b64 s2, {$3, $3}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 {y0, y1}, y2; "
        "cvt.rn.bf16x2.f32 $0, y1, y0; }",
        "=r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


class FusedMtpInputSm100:
    """Blackwell SM100/SM103 CuTe DSL Kimi-K3 Fused MTP Input (`grid=(T, 2, 1)`)."""

    def __init__(self, *, pos_dtype: str = "int64", use_pdl: bool = True) -> None:
        if pos_dtype not in SUPPORTED_POS_DTYPES:
            raise ValueError(
                f"Unsupported pos_dtype={pos_dtype!r}; expected one of {SUPPORTED_POS_DTYPES}"
            )
        self.pos_dtype = pos_dtype
        self.pos_elem_bytes = 4 if pos_dtype == "int32" else 8
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _is_pos_zero(self, positions: cute.Tensor, tok: Int32, s_pos_bytes: Int64) -> Int32:
        pos_addr = ptr_to_i64(positions.iterator) + Int64(tok) * s_pos_bytes
        if cutlass.const_expr(self.pos_dtype == "int32"):
            pos_val = _load_i32_l2(pos_addr)
            return Int32(1) if pos_val == Int32(0) else Int32(0)
        else:
            pos_val = _load_i64_l2(pos_addr)
            return Int32(1) if pos_val == Int64(0) else Int32(0)

    @cute.jit
    def __call__(
        self,
        positions: cute.Tensor,
        inputs_embeds: cute.Tensor,
        previous_hidden_states: cute.Tensor,
        enorm_weight: cute.Tensor,
        hnorm_weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_tokens = Int32(inputs_embeds.shape[0])
        hidden_size = Int32(inputs_embeds.shape[1])
        if num_tokens > Int32(0) and hidden_size > Int32(0):
            s_pos_bytes = Int64(positions.stride[0]) * Int64(self.pos_elem_bytes)
            s_emb = Int64(inputs_embeds.stride[0]) * Int64(2)
            s_prev = Int64(previous_hidden_states.stride[0]) * Int64(2)
            s_out = Int64(out.stride[0]) * Int64(2)

            align_32b = (
                ((hidden_size & Int32(15)) == Int32(0))
                and ((ptr_to_i64(inputs_embeds.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(previous_hidden_states.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(enorm_weight.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(hnorm_weight.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(out.iterator) & Int64(31)) == Int64(0))
                and (
                    (num_tokens <= Int32(1))
                    or (
                        ((s_emb & Int64(31)) == Int64(0))
                        and ((s_prev & Int64(31)) == Int64(0))
                        and ((s_out & Int64(31)) == Int64(0))
                    )
                )
            )

            if hidden_size <= Int32(8192) and align_32b:
                self.kernel_v8(
                    positions,
                    inputs_embeds,
                    previous_hidden_states,
                    enorm_weight,
                    hnorm_weight,
                    out,
                    eps,
                    hidden_size,
                    s_pos_bytes,
                    s_emb,
                    s_prev,
                    s_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif hidden_size <= Int32(4096):
                self.kernel_small_v4(
                    positions,
                    inputs_embeds,
                    previous_hidden_states,
                    enorm_weight,
                    hnorm_weight,
                    out,
                    eps,
                    hidden_size,
                    s_pos_bytes,
                    s_emb,
                    s_prev,
                    s_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.kernel_dynamic(
                    positions,
                    inputs_embeds,
                    previous_hidden_states,
                    enorm_weight,
                    hnorm_weight,
                    out,
                    eps,
                    hidden_size,
                    s_pos_bytes,
                    s_emb,
                    s_prev,
                    s_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def kernel_v8(
        self,
        positions: cute.Tensor,
        inputs_embeds: cute.Tensor,
        previous_hidden_states: cute.Tensor,
        enorm_weight: cute.Tensor,
        hnorm_weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        s_pos_bytes: Int64,
        s_emb: Int64,
        s_prev: Int64,
        s_out: Int64,
    ):
        """General single-pass 256-bit `v8` kernel for any H <= 8192, H % 16 == 0, 32B-aligned."""
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)
        h_i64 = Int64(hidden_size)

        in_row_addr = ptr_to_i64(previous_hidden_states.iterator) + tok64 * s_prev
        w_base_addr = ptr_to_i64(hnorm_weight.iterator)
        out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out + h_i64 * Int64(2)
        if task_id == Int32(0):
            in_row_addr = ptr_to_i64(inputs_embeds.iterator) + tok64 * s_emb
            w_base_addr = ptr_to_i64(enorm_weight.iterator)
            out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out

        col0 = Int64(tid) * Int64(16)
        col1 = Int64(tid + Int32(256)) * Int64(16)
        in0 = col0 < h_i64
        in1 = col1 < h_i64
        col0_bytes = col0 * Int64(2)
        col1_bytes = col1 * Int64(2)

        rW0 = cute.make_rmem_tensor((8,), Uint32)
        rW1 = cute.make_rmem_tensor((8,), Uint32)
        if in0:
            wv0 = load_u32x8_addr(w_base_addr + col0_bytes, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(8):
                rW0[i] = wv0[i]
        if in1:
            wv1 = load_u32x8_addr(w_base_addr + col1_bytes, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(8):
                rW1[i] = wv1[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        is_zero = Int32(0)
        if task_id == Int32(0):
            is_zero = self._is_pos_zero(positions, tok, s_pos_bytes)

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)

        if is_zero != Int32(0):
            zeros8 = (
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
            if in0:
                store_u32x8_addr(out_row_addr + col0_bytes, zeros8)
            if in1:
                store_u32x8_addr(out_row_addr + col1_bytes, zeros8)
        else:
            rX0 = cute.make_rmem_tensor((8,), Uint32)
            rX1 = cute.make_rmem_tensor((8,), Uint32)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            if in0:
                xv0 = load_u32x8_addr(in_row_addr + col0_bytes, policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rX0[i] = xv0[i]
                    acc0, acc1 = sq_accum_bf16x2(xv0[i], acc0, acc1)
            if in1:
                xv1 = load_u32x8_addr(in_row_addr + col1_bytes, policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rX1[i] = xv1[i]
                    acc0, acc1 = sq_accum_bf16x2(xv1[i], acc0, acc1)

            wsum = warp_reduce_sum(acc0 + acc1, 32)
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            if lane == Int32(0):
                s_warp[wid] = wsum
            cute.arch.sync_threads()
            total = pairwise_sum([s_warp[k] for k in range(8)])
            inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

            if in0:
                o0 = tuple(_norm_mul_f32_bf16x2(rX0[i], rW0[i], inv_rms) for i in range(8))
                store_u32x8_addr(out_row_addr + col0_bytes, o0)
            if in1:
                o1 = tuple(_norm_mul_f32_bf16x2(rX1[i], rW1[i], inv_rms) for i in range(8))
                store_u32x8_addr(out_row_addr + col1_bytes, o1)

    @cute.kernel
    def kernel_small_v4(
        self,
        positions: cute.Tensor,
        inputs_embeds: cute.Tensor,
        previous_hidden_states: cute.Tensor,
        enorm_weight: cute.Tensor,
        hnorm_weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        s_pos_bytes: Int64,
        s_emb: Int64,
        s_prev: Int64,
        s_out: Int64,
    ):
        """Single-pass 128-bit `v4` kernel for any H <= 4096, H % 8 == 0."""
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)
        h_i64 = Int64(hidden_size)

        in_row_addr = ptr_to_i64(previous_hidden_states.iterator) + tok64 * s_prev
        w_base_addr = ptr_to_i64(hnorm_weight.iterator)
        out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out + h_i64 * Int64(2)
        if task_id == Int32(0):
            in_row_addr = ptr_to_i64(inputs_embeds.iterator) + tok64 * s_emb
            w_base_addr = ptr_to_i64(enorm_weight.iterator)
            out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out

        col0 = Int64(tid) * Int64(8)
        col1 = Int64(tid + Int32(256)) * Int64(8)
        in0 = col0 < h_i64
        in1 = col1 < h_i64
        cb0 = col0 * Int64(2)
        cb1 = col1 * Int64(2)

        rW = cute.make_rmem_tensor((2, 4), Uint32)
        if in0:
            wv0 = load_u32x4_addr(w_base_addr + cb0, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW[0, i] = wv0[i]
        if in1:
            wv1 = load_u32x4_addr(w_base_addr + cb1, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW[1, i] = wv1[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        is_zero = Int32(0)
        if task_id == Int32(0):
            is_zero = self._is_pos_zero(positions, tok, s_pos_bytes)

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)
        rX = cute.make_rmem_tensor((2, 4), Uint32)

        if is_zero != Int32(0):
            zeros4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            if in0:
                store_u32x4_addr(out_row_addr + cb0, zeros4)
            if in1:
                store_u32x4_addr(out_row_addr + cb1, zeros4)
        else:
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            if in0:
                xv0 = load_u32x4_addr(in_row_addr + cb0, policy="L2::256B")
                for i in cutlass.range_constexpr(4):
                    rX[0, i] = xv0[i]
                    acc0, acc1 = sq_accum_bf16x2(xv0[i], acc0, acc1)
            if in1:
                xv1 = load_u32x4_addr(in_row_addr + cb1, policy="L2::256B")
                for i in cutlass.range_constexpr(4):
                    rX[1, i] = xv1[i]
                    acc0, acc1 = sq_accum_bf16x2(xv1[i], acc0, acc1)

            total = Float32(0.0)
            if hidden_size <= Int32(256):
                if tid < Int32(32):
                    total = warp_reduce_sum(acc0 + acc1, 32)
            else:
                wsum = warp_reduce_sum(acc0 + acc1, 32)
                wid = tid >> Int32(5)
                lane = tid & Int32(31)
                if lane == Int32(0):
                    s_warp[wid] = wsum
                cute.arch.sync_threads()
                total = pairwise_sum([s_warp[k] for k in range(8)])

            inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))
            if in0:
                ov0 = tuple(_norm_mul_f32_bf16x2(rX[0, i], rW[0, i], inv_rms) for i in range(4))
                store_u32x4_addr(out_row_addr + cb0, ov0)
            if in1:
                ov1 = tuple(_norm_mul_f32_bf16x2(rX[1, i], rW[1, i], inv_rms) for i in range(4))
                store_u32x4_addr(out_row_addr + cb1, ov1)

    @cute.kernel
    def kernel_dynamic(
        self,
        positions: cute.Tensor,
        inputs_embeds: cute.Tensor,
        previous_hidden_states: cute.Tensor,
        enorm_weight: cute.Tensor,
        hnorm_weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        s_pos_bytes: Int64,
        s_emb: Int64,
        s_prev: Int64,
        s_out: Int64,
    ):
        """Universal 2-pass 128-bit `v4` kernel for arbitrary H > 0, H % 8 == 0."""
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)
        h_i64 = Int64(hidden_size)

        in_row_addr = ptr_to_i64(previous_hidden_states.iterator) + tok64 * s_prev
        w_base_addr = ptr_to_i64(hnorm_weight.iterator)
        out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out + h_i64 * Int64(2)
        if task_id == Int32(0):
            in_row_addr = ptr_to_i64(inputs_embeds.iterator) + tok64 * s_emb
            w_base_addr = ptr_to_i64(enorm_weight.iterator)
            out_row_addr = ptr_to_i64(out.iterator) + tok64 * s_out

        col0 = Int64(tid) * Int64(8)
        stride_elems = Int64(256 * 8)

        rW0 = cute.make_rmem_tensor((4,), Uint32)
        if col0 < h_i64:
            wv0 = load_u32x4_addr(w_base_addr + col0 * Int64(2), policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW0[i] = wv0[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        is_zero = Int32(0)
        if task_id == Int32(0):
            is_zero = self._is_pos_zero(positions, tok, s_pos_bytes)

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)

        if is_zero != Int32(0):
            zeros4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            col = col0
            while col < h_i64:
                store_u32x4_addr(out_row_addr + col * Int64(2), zeros4)
                col = col + stride_elems
        else:
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            col = col0
            while col < h_i64:
                xv = load_u32x4_addr(in_row_addr + col * Int64(2), policy="L2::256B")
                for i in cutlass.range_constexpr(4):
                    acc0, acc1 = sq_accum_bf16x2(xv[i], acc0, acc1)
                col = col + stride_elems

            wsum = warp_reduce_sum(acc0 + acc1, 32)
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            if lane == Int32(0):
                s_warp[wid] = wsum
            cute.arch.sync_threads()
            total = pairwise_sum([s_warp[k] for k in range(8)])
            inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

            if col0 < h_i64:
                cb0 = col0 * Int64(2)
                xv0 = load_u32x4_addr(in_row_addr + cb0, policy="L2::256B")
                ov0 = tuple(_norm_mul_f32_bf16x2(xv0[i], rW0[i], inv_rms) for i in range(4))
                store_u32x4_addr(out_row_addr + cb0, ov0)

            col = col0 + stride_elems
            while col < h_i64:
                cb = col * Int64(2)
                xv = load_u32x4_addr(in_row_addr + cb, policy="L2::256B")
                wv = load_u32x4_addr(w_base_addr + cb, policy="nc.L2::256B")
                ov = tuple(_norm_mul_f32_bf16x2(xv[i], wv[i], inv_rms) for i in range(4))
                store_u32x4_addr(out_row_addr + cb, ov)
                col = col + stride_elems


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_fused_mtp_input_sm100(
    arch_tag: str,
    *,
    pos_dtype: str = "int64",
    use_pdl: bool = True,
) -> Any:
    """Compile FusedMtpInputSm100 with TVM-FFI ABI and dynamic (T, H % 8 == 0, strides)."""
    if pos_dtype not in SUPPORTED_POS_DTYPES:
        raise ValueError(f"Unsupported pos_dtype={pos_dtype!r}")
    num_tokens = cute.sym_int32()
    hidden_size = cute.sym_int32(divisibility=8)
    out_width = cute.sym_int32(divisibility=16)
    s_pos = cute.sym_int64()
    s_emb = cute.sym_int64()
    s_prev = cute.sym_int64()
    s_out = cute.sym_int64()

    pos_dt = Int32 if pos_dtype == "int32" else Int64
    pos_align = 4 if pos_dtype == "int32" else 8

    fake_pos = make_fake_tensor(pos_dt, (num_tokens,), stride=(s_pos,), assumed_align=pos_align)
    fake_emb = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hidden_size), stride=(s_emb, 1), assumed_align=16
    )
    fake_prev = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hidden_size), stride=(s_prev, 1), assumed_align=16
    )
    fake_ew = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_hw = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_out = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, out_width), stride=(s_out, 1), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        FusedMtpInputSm100(pos_dtype=pos_dtype, use_pdl=use_pdl),
        fake_pos,
        fake_emb,
        fake_prev,
        fake_ew,
        fake_hw,
        fake_out,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_fused_mtp_input_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return CuteAotSpec entries for `fused_mtp_input` (int32 & int64 positions)."""
    return [
        CuteAotSpec(
            op_name="fused_mtp_input",
            static_key=canonicalize_key(dtype="bf16", pos_dtype=pos_dtype),
            compile_fn=partial(
                compile_fused_mtp_input_sm100, pos_dtype=pos_dtype, use_pdl=use_pdl
            ),
            description=(
                f"Blackwell SM100/SM103 CuTe DSL BF16 Kimi-K3 Fused MTP Input "
                f"(grid=(T,2), pos_dtype={pos_dtype}, general H<=8192 256b fast path + dynamic H % 8 == 0, PDL)"
            ),
        )
        for pos_dtype in SUPPORTED_POS_DTYPES
    ]


get_aot_specs = get_fused_mtp_input_aot_specs

__all__ = [
    "FusedMtpInputSm100",
    "SUPPORTED_POS_DTYPES",
    "compile_fused_mtp_input_sm100",
    "get_fused_mtp_input_aot_specs",
    "get_aot_specs",
]
