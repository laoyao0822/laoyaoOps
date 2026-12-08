"""Blackwell SM100/SM103 CuTe DSL kernel for Fused Q+KV RMSNorm (`fused_q_kv_rmsnorm`).

Normalizes row-strided 2D `q [T, Hq]` and `kv [T, Hkv]` in a single AOT kernel launch
with `grid = (T, 2, 1)` (`pid_y == 0` -> `q`, `pid_y == 1` -> `kv`), matching Kimi K3.1 Pro
MLA `FusedQKVRMSNormKernel` numerics:
    y = (x.float() * rsqrt(mean(x.float()^2) + eps) * weight.float()).to(bfloat16)

Key SM100/SM103 optimizations:
- Weight preloading BEFORE `griddepcontrol_wait()` (overlapping gamma HBM fetch with
  preceding GEMM epilogue), followed immediately by `griddepcontrol_launch_dependents()`.
- Fast 256-bit `v8` single-pass register-cached path (`block=128`, up to H <= 2048 when
  32B-aligned, covering Kimi K3 Hq=1536 / Hkv=512 with zero-barrier warp-only reduction
  for H <= 512 and 4-warp single-barrier reduction for 512 < H <= 2048).
- Fast 128-bit `v4` single-pass path (`block=256`, H <= 2048 for 16B-aligned or H % 16 == 8).
- Universal 2-pass `v4` path (`block=256`) supporting ANY dynamic `Hq, Hkv > 0, % 8 == 0`.
- Row-strided 2D inputs & outputs (zero-copy `qkv_lora.split(...)`), safe in-place or
  out-of-place, `T == 0` no-op guard, and 100% CUDA Graph compatible.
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


class FusedQKvRmsNormSm100:
    """Blackwell SM100/SM103 CuTe DSL Fused Q+KV RMSNorm (`grid=(T, 2, 1)`)."""

    def __init__(self, *, use_pdl: bool = True) -> None:
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        q_weight: cute.Tensor,
        kv_weight: cute.Tensor,
        out_q: cute.Tensor,
        out_kv: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_tokens = Int32(q.shape[0])
        hq = Int32(q.shape[1])
        hkv = Int32(kv.shape[1])
        if num_tokens > Int32(0) and hq > Int32(0) and hkv > Int32(0):
            sq_in = Int64(q.stride[0]) * Int64(2)
            sq_out = Int64(out_q.stride[0]) * Int64(2)
            skv_in = Int64(kv.stride[0]) * Int64(2)
            skv_out = Int64(out_kv.stride[0]) * Int64(2)
            max_h = hq if hq >= hkv else hkv

            align_32b = (
                ((hq & Int32(15)) == Int32(0))
                and ((hkv & Int32(15)) == Int32(0))
                and ((ptr_to_i64(q.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(kv.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(q_weight.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(kv_weight.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(out_q.iterator) & Int64(31)) == Int64(0))
                and ((ptr_to_i64(out_kv.iterator) & Int64(31)) == Int64(0))
                and (
                    (num_tokens <= Int32(1))
                    or (
                        ((sq_in & Int64(31)) == Int64(0))
                        and ((sq_out & Int64(31)) == Int64(0))
                        and ((skv_in & Int64(31)) == Int64(0))
                        and ((skv_out & Int64(31)) == Int64(0))
                    )
                )
            )

            if max_h <= Int32(2048) and align_32b:
                self.kernel_v8(
                    q, kv, q_weight, kv_weight, out_q, out_kv, eps,
                    hq, hkv, sq_in, sq_out, skv_in, skv_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(128, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            elif max_h <= Int32(2048):
                self.kernel_v4(
                    q, kv, q_weight, kv_weight, out_q, out_kv, eps,
                    hq, hkv, sq_in, sq_out, skv_in, skv_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.kernel_dynamic(
                    q, kv, q_weight, kv_weight, out_q, out_kv, eps,
                    hq, hkv, sq_in, sq_out, skv_in, skv_out,
                ).launch(
                    grid=(num_tokens, 2, 1),
                    block=(256, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def kernel_v8(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        q_weight: cute.Tensor,
        kv_weight: cute.Tensor,
        out_q: cute.Tensor,
        out_kv: cute.Tensor,
        eps: Float32,
        hq: Int32,
        hkv: Int32,
        sq_in: Int64,
        sq_out: Int64,
        skv_in: Int64,
        skv_out: Int64,
    ):
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)

        size = hkv
        in_row_addr = ptr_to_i64(kv.iterator) + tok64 * skv_in
        out_row_addr = ptr_to_i64(out_kv.iterator) + tok64 * skv_out
        w_base_addr = ptr_to_i64(kv_weight.iterator)
        if task_id == Int32(0):
            size = hq
            in_row_addr = ptr_to_i64(q.iterator) + tok64 * sq_in
            out_row_addr = ptr_to_i64(out_q.iterator) + tok64 * sq_out
            w_base_addr = ptr_to_i64(q_weight.iterator)

        col = Int64(tid) * Int64(16)
        in_bounds = col < Int64(size)
        col_bytes = col * Int64(2)

        # Preload read-only weight BEFORE PDL wait to hide weight fetch behind producer.
        rW = cute.make_rmem_tensor((8,), Uint32)
        if in_bounds:
            wv = load_u32x8_addr(w_base_addr + col_bytes, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(8):
                rW[i] = wv[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        rX = cute.make_rmem_tensor((8,), Uint32)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        if in_bounds:
            xv = load_u32x8_addr(in_row_addr + col_bytes, policy="L2::256B")
            for i in cutlass.range_constexpr(8):
                rX[i] = xv[i]
                acc0, acc1 = sq_accum_bf16x2(xv[i], acc0, acc1)

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((4,)), 16)

        total = Float32(0.0)
        if size <= Int32(512):
            if tid < Int32(32):
                total = warp_reduce_sum(acc0 + acc1, 32)
        else:
            wsum = warp_reduce_sum(acc0 + acc1, 32)
            wid = tid >> Int32(5)
            lane = tid & Int32(31)
            if lane == Int32(0):
                s_warp[wid] = wsum
            cute.arch.sync_threads()
            total = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3])

        if in_bounds:
            inv_rms = compute_inv_rms(total, eps, Float32(size))
            ov = tuple(_norm_mul_f32_bf16x2(rX[i], rW[i], inv_rms) for i in range(8))
            store_u32x8_addr(out_row_addr + col_bytes, ov)

    @cute.kernel
    def kernel_v4(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        q_weight: cute.Tensor,
        kv_weight: cute.Tensor,
        out_q: cute.Tensor,
        out_kv: cute.Tensor,
        eps: Float32,
        hq: Int32,
        hkv: Int32,
        sq_in: Int64,
        sq_out: Int64,
        skv_in: Int64,
        skv_out: Int64,
    ):
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)

        size = hkv
        in_row_addr = ptr_to_i64(kv.iterator) + tok64 * skv_in
        out_row_addr = ptr_to_i64(out_kv.iterator) + tok64 * skv_out
        w_base_addr = ptr_to_i64(kv_weight.iterator)
        if task_id == Int32(0):
            size = hq
            in_row_addr = ptr_to_i64(q.iterator) + tok64 * sq_in
            out_row_addr = ptr_to_i64(out_q.iterator) + tok64 * sq_out
            w_base_addr = ptr_to_i64(q_weight.iterator)

        col = Int64(tid) * Int64(8)
        in_bounds = col < Int64(size)
        col_bytes = col * Int64(2)

        rW = cute.make_rmem_tensor((4,), Uint32)
        if in_bounds:
            wv = load_u32x4_addr(w_base_addr + col_bytes, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW[i] = wv[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        rX = cute.make_rmem_tensor((4,), Uint32)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        if in_bounds:
            xv = load_u32x4_addr(in_row_addr + col_bytes, policy="L2::256B")
            for i in cutlass.range_constexpr(4):
                rX[i] = xv[i]
                acc0, acc1 = sq_accum_bf16x2(xv[i], acc0, acc1)

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)

        total = Float32(0.0)
        if size <= Int32(256):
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

        if in_bounds:
            inv_rms = compute_inv_rms(total, eps, Float32(size))
            ov = tuple(_norm_mul_f32_bf16x2(rX[i], rW[i], inv_rms) for i in range(4))
            store_u32x4_addr(out_row_addr + col_bytes, ov)

    @cute.kernel
    def kernel_dynamic(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        q_weight: cute.Tensor,
        kv_weight: cute.Tensor,
        out_q: cute.Tensor,
        out_kv: cute.Tensor,
        eps: Float32,
        hq: Int32,
        hkv: Int32,
        sq_in: Int64,
        sq_out: Int64,
        skv_in: Int64,
        skv_out: Int64,
    ):
        tok, task_id, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tok64 = Int64(tok)

        size = hkv
        in_row_addr = ptr_to_i64(kv.iterator) + tok64 * skv_in
        out_row_addr = ptr_to_i64(out_kv.iterator) + tok64 * skv_out
        w_base_addr = ptr_to_i64(kv_weight.iterator)
        if task_id == Int32(0):
            size = hq
            in_row_addr = ptr_to_i64(q.iterator) + tok64 * sq_in
            out_row_addr = ptr_to_i64(out_q.iterator) + tok64 * sq_out
            w_base_addr = ptr_to_i64(q_weight.iterator)

        size_i64 = Int64(size)
        col0 = Int64(tid) * Int64(8)
        stride_elems = Int64(256 * 8)

        # Preload first weight tile before PDL wait.
        rW0 = cute.make_rmem_tensor((4,), Uint32)
        if col0 < size_i64:
            wv0 = load_u32x4_addr(w_base_addr + col0 * Int64(2), policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW0[i] = wv0[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(Float32, cute.make_layout((8,)), 16)

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        col = col0
        while col < size_i64:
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
        inv_rms = compute_inv_rms(total, eps, Float32(size))

        if col0 < size_i64:
            cb0 = col0 * Int64(2)
            xv0 = load_u32x4_addr(in_row_addr + cb0, policy="L2::256B")
            ov0 = tuple(_norm_mul_f32_bf16x2(xv0[i], rW0[i], inv_rms) for i in range(4))
            store_u32x4_addr(out_row_addr + cb0, ov0)

        col = col0 + stride_elems
        while col < size_i64:
            cb = col * Int64(2)
            xv = load_u32x4_addr(in_row_addr + cb, policy="L2::256B")
            wv = load_u32x4_addr(w_base_addr + cb, policy="nc.L2::256B")
            ov = tuple(_norm_mul_f32_bf16x2(xv[i], wv[i], inv_rms) for i in range(4))
            store_u32x4_addr(out_row_addr + cb, ov)
            col = col + stride_elems


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_fused_q_kv_rmsnorm_sm100(
    arch_tag: str,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile FusedQKvRmsNormSm100 with TVM-FFI ABI and dynamic (T, Hq % 8, Hkv % 8, strides)."""
    num_tokens = cute.sym_int32()
    hq = cute.sym_int32(divisibility=8)
    hkv = cute.sym_int32(divisibility=8)
    sq_in = cute.sym_int64()
    skv_in = cute.sym_int64()
    sq_out = cute.sym_int64()
    skv_out = cute.sym_int64()

    fake_q = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hq), stride=(sq_in, 1), assumed_align=16
    )
    fake_kv = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hkv), stride=(skv_in, 1), assumed_align=16
    )
    fake_qw = make_fake_compact_tensor(cutlass.BFloat16, (hq,), assumed_align=16)
    fake_kvw = make_fake_compact_tensor(cutlass.BFloat16, (hkv,), assumed_align=16)
    fake_oq = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hq), stride=(sq_out, 1), assumed_align=16
    )
    fake_okv = make_fake_tensor(
        cutlass.BFloat16, (num_tokens, hkv), stride=(skv_out, 1), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        FusedQKvRmsNormSm100(use_pdl=use_pdl),
        fake_q,
        fake_kv,
        fake_qw,
        fake_kvw,
        fake_oq,
        fake_okv,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_fused_q_kv_rmsnorm_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return CuteAotSpec entry for `fused_q_kv_rmsnorm`."""
    return [
        CuteAotSpec(
            op_name="fused_q_kv_rmsnorm",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=partial(compile_fused_q_kv_rmsnorm_sm100, use_pdl=use_pdl),
            description=(
                "Blackwell SM100/SM103 CuTe DSL BF16 Fused Q+KV RMSNorm "
                "(grid=(T,2), PDL weight preload, 256b/128b single-pass + universal dynamic Hq/Hkv % 8 == 0)"
            ),
        )
    ]


get_aot_specs = get_fused_q_kv_rmsnorm_aot_specs

__all__ = [
    "FusedQKvRmsNormSm100",
    "compile_fused_q_kv_rmsnorm_sm100",
    "get_fused_q_kv_rmsnorm_aot_specs",
    "get_aot_specs",
]
