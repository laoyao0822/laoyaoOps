"""Blackwell SM100/SM103 CuTe DSL kernels for Kimi-K3 Attention Residual (attn_residual).

Two explicitly separated AOT-compiled architectures for H=7168, NB_total>=nvb, nvb in [0, 8]:
  1. Decode (`AttnResDecodeClusterSm100`):
     - 7-CTA cluster per token (7 x 1024 = 7168, 128 threads/CTA, 8 BF16/thread).
     - Single-pass vectorized global loads (ld.global.cg.v4.b32) kept in packed BF16x2
       registers (4 x Uint32/row) with zero spills and high occupancy (~6 CTAs/SM).
     - Scatter-reduced warp stats + DSMEM async cluster exchanges (st.async.shared::cluster)
       with zero extra __syncthreads after mbarrier waits.
     - Fused optional in-place `prefix += delta`, optional `bank[:, block_write_idx, :]` /
       `aux_out` snapshots, `nvb == 0` fast path, and optional output RMSNorm (`out_norm_eps`).
  2. Prefill (`AttnResPrefillTmaSm100`):
     - Persistent warp-specialized 1D TMA double-buffered streaming kernel (1 producer warp
       + 8 consumer warps = 288 threads, 2 CTAs/SM = 296 persistent CTAs on B300 148 SMs).
     - Balanced 28-element/thread layout across H=7168 (3 x 16B + 1 x 8B) with zero bank
       conflicts and 100% coalesced global stores.
     - Online softmax over chunks of NC rows cached directly in packed BF16x2 registers
       (avoiding TMEM alloc/dealloc/roundtrip overhead and enabling 2 CTAs/SM).
     - Cross-token TMA double-buffering (incl. async `delta` staging) + fused snapshots &
       optional output RMSNorm.

Zero vLLM dependencies, TVM-FFI AOT exportable (.so), CUDA Graph compatible, PDL-enabled.
"""

from __future__ import annotations

from functools import wraps
import math
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    add_bf16x2,
    load_u32x4_addr,
    ptr_to_i64,
    store_u32x4_addr,
    warp_reduce_sum,
)

HIDDEN_SIZE: int = 7168
MAX_NVB: int = 8
DYNAMIC_MAX_NVB: int = 255
LOG2_E: float = 1.4426950408889634
INV_HIDDEN_SIZE: float = 1.0 / 7168.0


# ---------------------------------------------------------------------------
# Self-contained SM100/SM103 Inline PTX Primitives
# ---------------------------------------------------------------------------


def _emit_ptx(
    assembly: str,
    constraints: str,
    operands: tuple[Any, ...] = (),
    result: Any = None,
    *,
    effects: bool,
    loc: Any = None,
    ip: Any = None,
) -> Any:
    if isinstance(result, tuple) and len(result) == 1:
        return (
            _emit_ptx(
                assembly,
                constraints,
                operands,
                result[0],
                effects=effects,
                loc=loc,
                ip=ip,
            ),
        )
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dt.mlir_type for dt in result])
    else:
        ir_type = result.mlir_type

    val = llvm.inline_asm(
        ir_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            dt(llvm.extractvalue(dt.mlir_type, val, [i], loc=loc, ip=ip))
            for i, dt in enumerate(result)
        )
    return result(val)


def _asm(result: Any = None, *, pure: bool = False):
    """Decorator turning a PTX builder fn into a CuTe DSL inline-asm op."""

    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            out = fn(*args, **kwargs)
            code, constraints, operands = out[0], out[1], out[2]
            res = out[3] if len(out) > 3 else result
            is_pure = out[4] if len(out) > 4 else pure
            in_kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            vals = []
            for kind, v in zip(in_kinds, operands):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else Int64(v)
                vals.append(v)
            return _emit_ptx(code, constraints, tuple(vals), res, effects=not is_pure, loc=loc, ip=ip)

        return op

    return wrap


@_asm((Float32, Float32), pure=True)
def unpack_bf16x2(word: Uint32):
    """Exact bit-shift unpack of packed BF16x2 (low, high) to (Float32, Float32)."""
    return "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;", "=f,=f,r", (Uint32(word),)


@_asm(Uint32, pure=True)
def pack_bf16x2(lo: Float32, hi: Float32):
    """Pack (lo, hi) FP32 into round-to-nearest-even BF16x2."""
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


@_asm(Uint32, pure=True)
def pack_bf16x2_mul(lo: Float32, hi: Float32, w_bf16x2: Uint32):
    """bf16x2(lo, hi) * w_bf16x2 in round-to-nearest-even BF16."""
    code = "{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $2, $1; mul.rn.bf16x2 $0, p, $3; }"
    return code, "=r,f,f,r", (Float32(lo), Float32(hi), Uint32(w_bf16x2))


@_asm((Float32, Float32), pure=True)
def fma_f32x2(a0: Float32, a1: Float32, b0: Float32, b1: Float32, c0: Float32, c1: Float32):
    """Blackwell packed FP32x2 FMA: (a0*b0+c0, a1*b1+c1)."""
    code = (
        "{ .reg .b64 a, b, c, d; "
        "mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; mov.b64 c, {$6, $7}; "
        "fma.rn.f32x2 d, a, b, c; mov.b64 {$0, $1}, d; }"
    )
    return code, "=f,=f,f,f,f,f,f,f", (a0, a1, b0, b1, c0, c1)


@_asm((Float32, Float32), pure=True)
def mul_f32x2(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """Blackwell packed FP32x2 MUL: (a0*b0, a1*b1)."""
    code = (
        "{ .reg .b64 a, b, d; "
        "mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; "
        "mul.rn.f32x2 d, a, b; mov.b64 {$0, $1}, d; }"
    )
    return code, "=f,=f,f,f,f,f", (a0, a1, b0, b1)


@_asm(Float32, pure=True)
def rsqrt_f32(x: Float32):
    return "rsqrt.approx.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm(Float32, pure=True)
def exp2_f32(x: Float32):
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_global_v4_u32(ptr):
    """16-byte global load (mutable activations, L2 cached)."""
    return "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (ptr,)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=True)
def ld_global_nc_v4_u32(ptr):
    """16-byte read-only global load (weights)."""
    return "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (ptr,)


@_asm((Uint32, Uint32), pure=True)
def ld_global_nc_v2_u32(ptr):
    """8-byte read-only global load (weights)."""
    return "ld.global.nc.v2.b32 {$0, $1}, [$2];", "=r,=r,l", (ptr,)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_shared_v4_u32(ptr):
    """16-byte shared memory load."""
    return "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", (ptr,)


@_asm((Uint32, Uint32), pure=False)
def ld_shared_v2_u32(ptr):
    """8-byte shared memory load."""
    return "ld.shared.v2.b32 {$0, $1}, [$2];", "=r,=r,r", (ptr,)


@_asm(None, pure=False)
def st_global_v4_u32(ptr, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    """16-byte global store."""
    return (
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        (ptr, Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm(None, pure=False)
def st_global_v2_u32(ptr, w0: Uint32, w1: Uint32):
    """8-byte global store."""
    return (
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        (ptr, Uint32(w0), Uint32(w1)),
    )


@_asm(None, pure=False)
def dsmem_push_f32(dst_smem_ptr, val: Float32, bar_smem_ptr, peer: Int32):
    """Async DSMEM store of 1 FP32 to peer CTA completing on peer's mbarrier."""
    code = (
        "{ .reg .b32 dst, bar; "
        "mapa.shared::cluster.u32 dst, $0, $3; "
        "mapa.shared::cluster.u32 bar, $2, $3; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [dst], $1, [bar]; }"
    )
    return code, "r,f,r,r,~{memory}", (dst_smem_ptr, Float32(val), bar_smem_ptr, Int32(peer))


@_asm(None, pure=False)
def cp_async_bulk_cta(dst_smem_ptr, src_gmem_ptr, nbytes: Int32, bar_smem_ptr, *, evict_first: bool = False):
    """1D TMA bulk copy global -> shared::cta tracked by mbarrier."""
    if evict_first:
        code = (
            "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[$0], [$1], $2, [$3], pol; }"
        )
    else:
        code = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];"
    return code, "r,l,r,r,~{memory}", (dst_smem_ptr, src_gmem_ptr, Int32(nbytes), bar_smem_ptr)


@_asm(Int32, pure=False)
def _mbar_try_wait(bar_ptr, phase: Int32, *, scope: str = "cta"):
    code = (
        f"{{ .reg .pred p; "
        f"mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64 p, [$1], $2; "
        f"selp.u32 $0, 1, 0, p; }}"
    )
    return code, "=r,r,r,~{memory}", (bar_ptr, Int32(phase))


@cute.jit
def mbar_wait_cluster(bar_ptr, phase: Int32):
    done = _mbar_try_wait(bar_ptr, phase, scope="cluster")
    while done == 0:
        done = _mbar_try_wait(bar_ptr, phase, scope="cluster")


@cute.jit
def mbar_wait_cta(bar_ptr, phase: Int32):
    done = _mbar_try_wait(bar_ptr, phase, scope="cta")
    while done == 0:
        done = _mbar_try_wait(bar_ptr, phase, scope="cta")


@_asm(None, pure=False)
def mbar_arrive_cta(bar_ptr):
    code = "{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [$0]; }"
    return code, "r,~{memory}", (bar_ptr,)


@_asm(Int32, pure=False)
def elect_one_sync():
    code = (
        "{ .reg .b32 rx; .reg .pred px; "
        "elect.sync rx|px, 0xffffffff; "
        "selp.u32 $0, 1, 0, px; }"
    )
    return code, "=r", ()


def _make_smem_allocator():
    if hasattr(cutlass, "memory") and hasattr(cutlass.memory, "SmemAllocator"):
        return cutlass.memory.SmemAllocator()
    return cutlass.utils.SmemAllocator()


def _alloc_smem(allocator, dtype, shape, align: int = 16):
    stride = None
    if isinstance(shape, tuple):
        stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    layout = cute.make_layout(shape, stride=stride)
    return allocator.allocate_tensor(dtype, layout, align)


@cute.jit
def _scatter_reduce_16(vals, lane: Int32):
    """Warp-reduce 16 FP32 values into lanes 0..15 (16 shuffles instead of 80).

    After stage 3 (offset 2), lanes 0..15 and 16..31 form identical pairs;
    stage 4 (offset 1) folds each pair so lane k (0..15) holds sum of vals[k]
    across all 32 lanes (specifically, lane `2*k` and `2*k+1` hold `selected == k`).
    """
    selected = Int32(0)
    for stage in cutlass.range_constexpr(5):
        offset = 16 >> stage
        remaining = 16 >> stage
        if cutlass.const_expr(remaining > 1):
            half = remaining // 2
            upper = (lane & offset) != 0
            for i in cutlass.range_constexpr(half):
                send = vals[i] if upper else vals[i + half]
                keep = vals[i + half] if upper else vals[i]
                vals[i] = keep + cute.arch.shuffle_sync_bfly(send, offset)
            if upper:
                selected = selected + half
        else:
            vals[0] = vals[0] + cute.arch.shuffle_sync_bfly(vals[0], offset)
    return vals[0], selected


@cute.jit
def _warp_max_16_f32(val: Float32):
    """Butterfly max over lanes 0..15 (valid across all lanes in each 16-lane half)."""
    for shift in cutlass.range_constexpr(3, -1, -1):
        other = cute.arch.shuffle_sync_bfly(val, 1 << shift)
        val = cute.arch.fmax(val, other)
    return val


# ---------------------------------------------------------------------------
# Kernel 1: Decode 7-CTA Cluster Kernel (7 x 1024 = 7168)
# ---------------------------------------------------------------------------


class AttnResDecodeClusterSm100:
    """7-CTA Cluster AttnRes for low-latency Decode (T in 1..64, dynamic nvb in 0..8).

    Each token is processed cooperatively by a 7-CTA cluster (128 threads/CTA, 8 BF16/thread).
    Supports optional fused in-place prefix+=delta, optional bank[:, block_write_idx, :] and
    aux_out snapshots, nvb==0 identity bypass, and optional output RMSNorm with out_norm_eps.
    """

    def __init__(self, use_pdl: bool = True) -> None:
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
        stream: cuda.CUstream,
    ):
        num_tokens = prefix.shape[0]
        if num_tokens > 0:
            self.kernel(
                prefix,
                delta,
                bank,
                cw,
                out_norm_w,
                out,
                aux_out,
                nvb,
                eps,
                out_norm_eps,
                block_write_idx,
                has_delta,
                has_out_norm,
                has_aux_out,
            ).launch(
                grid=(num_tokens * Int32(7), 1, 1),
                block=(128, 1, 1),
                cluster=(7, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        rank = bidx % Int32(7)
        token = bidx // Int32(7)
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // 32
        lane = tid % 32
        col = (rank * 128 + tid) * 8

        # Tiny SMEM (~2.3 KiB): warp scratch + 2 rounds of 7-peer DSMEM staging + 2 mbarriers.
        smem = _make_smem_allocator()
        warp_buf = _alloc_smem(smem, Float32, (4, 32), align=16)
        peer_buf0 = _alloc_smem(smem, Float32, (7, 32), align=16)
        peer_buf1 = _alloc_smem(smem, Float32, (7, 4), align=16)
        bars = _alloc_smem(smem, Uint64, 2, align=8)

        need_cluster = (nvb > Int32(0)) or (has_out_norm != Int32(0))
        if tid == Int32(0):
            if nvb > Int32(0):
                n_stats = Int32(2) * nvb + Int32(2)  # nvb sq + nvb dot + sq_p + dot_p
                cute.arch.mbarrier_init(bars.iterator, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator, Int32(28) * n_stats)
            if has_out_norm != Int32(0):
                cute.arch.mbarrier_init(bars.iterator + 1, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + 1, Int32(28))
            if need_cluster:
                cute.arch.mbarrier_init_fence()
        if need_cluster:
            cute.arch.cluster_arrive_relaxed()

        # Preload static read-only weights before PDL wait to hide weight latency.
        cw_f = cute.make_rmem_tensor(8, Float32)
        if nvb > Int32(0):
            cw_w0, cw_w1, cw_w2, cw_w3 = ld_global_nc_v4_u32(cw.iterator + col)
            cw_f[0], cw_f[1] = unpack_bf16x2(cw_w0)
            cw_f[2], cw_f[3] = unpack_bf16x2(cw_w1)
            cw_f[4], cw_f[5] = unpack_bf16x2(cw_w2)
            cw_f[6], cw_f[7] = unpack_bf16x2(cw_w3)

        ow_w0 = Uint32(0)
        ow_w1 = Uint32(0)
        ow_w2 = Uint32(0)
        ow_w3 = Uint32(0)
        if has_out_norm != Int32(0):
            ow_w0, ow_w1, ow_w2, ow_w3 = ld_global_nc_v4_u32(out_norm_w.iterator + col)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Single-pass vectorized load of bank[0..nvb-1] + prefix (+ optional delta) into registers.
        # Slot 8 is reserved for updated_prefix so all register accesses use compile-time indices.
        rows = cute.make_rmem_tensor((9, 4), Uint32)
        tok64 = Int64(token)
        stride_bm64 = Int64(bank.stride[0])
        stride_br64 = Int64(bank.stride[1])
        col64 = Int64(col)
        bank_tok_base = tok64 * stride_bm64 + col64
        prefix_off = tok64 * Int64(HIDDEN_SIZE) + col64

        for r in cutlass.range_constexpr(MAX_NVB):
            if r < nvb:
                w0, w1, w2, w3 = ld_global_v4_u32(
                    bank.iterator + bank_tok_base + Int64(r) * stride_br64
                )
                rows[r, 0] = w0
                rows[r, 1] = w1
                rows[r, 2] = w2
                rows[r, 3] = w3
        pw0, pw1, pw2, pw3 = ld_global_v4_u32(prefix.iterator + prefix_off)
        if has_delta != Int32(0):
            dw0, dw1, dw2, dw3 = ld_global_v4_u32(delta.iterator + prefix_off)
            pw0 = add_bf16x2(pw0, dw0)
            pw1 = add_bf16x2(pw1, dw1)
            pw2 = add_bf16x2(pw2, dw2)
            pw3 = add_bf16x2(pw3, dw3)
            st_global_v4_u32(prefix.iterator + prefix_off, pw0, pw1, pw2, pw3)

        rows[8, 0] = pw0
        rows[8, 1] = pw1
        rows[8, 2] = pw2
        rows[8, 3] = pw3

        # Fused optional snapshots of updated_prefix into bank[:, block_write_idx, :] and aux_out.
        if block_write_idx >= Int32(0):
            st_global_v4_u32(
                bank.iterator + bank_tok_base + Int64(block_write_idx) * stride_br64,
                pw0,
                pw1,
                pw2,
                pw3,
            )
        if has_aux_out != Int32(0):
            st_global_v4_u32(aux_out.iterator + prefix_off, pw0, pw1, pw2, pw3)

        acc = cute.make_rmem_tensor(8, Float32)
        sum_exp = Float32(1.0)

        if nvb > Int32(0):
            # Compute per-thread sum-of-squares and dot(row, cw) with packed fma.rn.f32x2.
            vals = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                vals[i] = Float32(0.0)

            for r in cutlass.range_constexpr(MAX_NVB):
                if r < nvb:
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        x0, x1 = unpack_bf16x2(rows[r, j])
                        s0, s1 = fma_f32x2(x0, x1, x0, x1, s0, s1)
                        d0, d1 = fma_f32x2(x0, x1, cw_f[2 * j], cw_f[2 * j + 1], d0, d1)
                    vals[r] = s0 + s1
                    vals[8 + r] = d0 + d1

            ps0 = Float32(0.0)
            ps1 = Float32(0.0)
            pd0 = Float32(0.0)
            pd1 = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                x0, x1 = unpack_bf16x2(rows[8, j])
                ps0, ps1 = fma_f32x2(x0, x1, x0, x1, ps0, ps1)
                pd0, pd1 = fma_f32x2(x0, x1, cw_f[2 * j], cw_f[2 * j + 1], pd0, pd1)
            sq_p = warp_reduce_sum(ps0 + ps1, 32)
            dot_p = warp_reduce_sum(pd0 + pd1, 32)

            # Scatter-reduce bank[0..7] sq & dot (16 values -> 16 shuffles).
            reduced, idx = _scatter_reduce_16(vals, lane)
            if (lane & 1) == 0:
                warp_buf[warp, idx] = reduced
            if lane == 0:
                warp_buf[warp, 16] = sq_p
                warp_buf[warp, 17] = dot_p

            cute.arch.sync_threads()
            cute.arch.cluster_wait()

            # Exchange 1: push exactly (2 * nvb + 2) active floats to all 7 peers.
            active = (
                (tid < nvb)
                or ((tid >= 8) and (tid < 8 + nvb))
                or (tid == 16)
                or (tid == 17)
            )
            if active:
                cta_val = (warp_buf[0, tid] + warp_buf[1, tid]) + (
                    warp_buf[2, tid] + warp_buf[3, tid]
                )
                dst_ptr = peer_buf0.iterator + rank * 32 + tid
                for peer in cutlass.range_constexpr(7):
                    dsmem_push_f32(dst_ptr, cta_val, bars.iterator, Int32(peer))

            mbar_wait_cluster(bars.iterator, Int32(0))

            # Every warp directly computes scores & softmax weights from peer_buf0 (NO extra sync_threads!).
            my_logit = Float32(-math.inf)
            if lane < nvb:
                sq_sum = Float32(0.0)
                dot_sum = Float32(0.0)
                for peer in cutlass.range_constexpr(7):
                    sq_sum = sq_sum + peer_buf0[peer, lane]
                    dot_sum = dot_sum + peer_buf0[peer, 8 + lane]
                my_logit = dot_sum * rsqrt_f32(sq_sum * Float32(INV_HIDDEN_SIZE) + eps)
            elif lane == 8:
                sq_sum = Float32(0.0)
                dot_sum = Float32(0.0)
                for peer in cutlass.range_constexpr(7):
                    sq_sum = sq_sum + peer_buf0[peer, 16]
                    dot_sum = dot_sum + peer_buf0[peer, 17]
                my_logit = dot_sum * rsqrt_f32(sq_sum * Float32(INV_HIDDEN_SIZE) + eps)

            max_logit = _warp_max_16_f32(my_logit)
            is_valid_lane = (lane < nvb) or (lane == 8)
            my_exp = exp2_f32((my_logit - max_logit) * Float32(LOG2_E)) if is_valid_lane else Float32(0.0)
            sum_exp = cute.arch.shuffle_sync(warp_reduce_sum(my_exp, 16), Int32(0))

            # Weighted FP32 mix using packed mul_f32x2 / fma_f32x2 (rows already in registers).
            w_p = cute.arch.shuffle_sync(my_exp, Int32(8))
            for j in cutlass.range_constexpr(4):
                x0, x1 = unpack_bf16x2(rows[8, j])
                acc[2 * j], acc[2 * j + 1] = mul_f32x2(x0, x1, w_p, w_p)

            for r in cutlass.range_constexpr(MAX_NVB):
                if r < nvb:
                    w_r = cute.arch.shuffle_sync(my_exp, Int32(r))
                    for j in cutlass.range_constexpr(4):
                        x0, x1 = unpack_bf16x2(rows[r, j])
                        acc[2 * j], acc[2 * j + 1] = fma_f32x2(
                            x0, x1, w_r, w_r, acc[2 * j], acc[2 * j + 1]
                        )
        else:
            if has_out_norm != Int32(0):
                for j in cutlass.range_constexpr(4):
                    acc[2 * j], acc[2 * j + 1] = unpack_bf16x2(rows[8, j])
                cute.arch.cluster_wait()

        if has_out_norm != Int32(0):
            # Output RMSNorm sum-of-squares (canceling softmax denominator: rsqrt(acc^2/H + out_eps*sum_exp^2)).
            as0 = Float32(0.0)
            as1 = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                as0, as1 = fma_f32x2(acc[2 * j], acc[2 * j + 1], acc[2 * j], acc[2 * j + 1], as0, as1)
            warp_acc_sq = warp_reduce_sum(as0 + as1, 32)
            if lane == 0:
                warp_buf[warp, 0] = warp_acc_sq
            cute.arch.sync_threads()

            # Exchange 2: 1-float cluster reduction for output RMSNorm.
            if tid == 0:
                cta_acc_sq = (warp_buf[0, 0] + warp_buf[1, 0]) + (
                    warp_buf[2, 0] + warp_buf[3, 0]
                )
                dst_ptr1 = peer_buf1.iterator + rank * 4
                for peer in cutlass.range_constexpr(7):
                    dsmem_push_f32(dst_ptr1, cta_acc_sq, bars.iterator + 1, Int32(peer))

            mbar_wait_cluster(bars.iterator + 1, Int32(0))

            total_acc_sq = Float32(0.0)
            if lane == 0:
                s_a = Float32(0.0)
                s_b = Float32(0.0)
                for peer in cutlass.range_constexpr(7):
                    if cutlass.const_expr((peer % 2) == 0):
                        s_a = s_a + peer_buf1[peer, 0]
                    else:
                        s_b = s_b + peer_buf1[peer, 0]
                total_acc_sq = s_a + s_b
            total_acc_sq = cute.arch.shuffle_sync(total_acc_sq, Int32(0))
            out_scale = rsqrt_f32(
                total_acc_sq * Float32(INV_HIDDEN_SIZE) + out_norm_eps * sum_exp * sum_exp
            )

            # Fuse bf16(mixed * inv_rms) * out_norm_w via cvt.rn.bf16x2 + mul.rn.bf16x2.
            n0, n1 = mul_f32x2(acc[0], acc[1], out_scale, out_scale)
            n2, n3 = mul_f32x2(acc[2], acc[3], out_scale, out_scale)
            n4, n5 = mul_f32x2(acc[4], acc[5], out_scale, out_scale)
            n6, n7 = mul_f32x2(acc[6], acc[7], out_scale, out_scale)

            o0 = pack_bf16x2_mul(n0, n1, ow_w0)
            o1 = pack_bf16x2_mul(n2, n3, ow_w1)
            o2 = pack_bf16x2_mul(n4, n5, ow_w2)
            o3 = pack_bf16x2_mul(n6, n7, ow_w3)

            st_global_v4_u32(out.iterator + prefix_off, o0, o1, o2, o3)
        else:
            if nvb == Int32(0):
                st_global_v4_u32(out.iterator + prefix_off, pw0, pw1, pw2, pw3)
            else:
                inv_sum = Float32(1.0) / sum_exp
                n0, n1 = mul_f32x2(acc[0], acc[1], inv_sum, inv_sum)
                n2, n3 = mul_f32x2(acc[2], acc[3], inv_sum, inv_sum)
                n4, n5 = mul_f32x2(acc[4], acc[5], inv_sum, inv_sum)
                n6, n7 = mul_f32x2(acc[6], acc[7], inv_sum, inv_sum)
                st_global_v4_u32(
                    out.iterator + prefix_off,
                    pack_bf16x2(n0, n1),
                    pack_bf16x2(n2, n3),
                    pack_bf16x2(n4, n5),
                    pack_bf16x2(n6, n7),
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 2: Prefill Persistent Warp-Specialized 1D TMA Kernel
# ---------------------------------------------------------------------------


class AttnResPrefillTmaSm100:
    """Persistent Warp-Specialized 1D TMA AttnRes for high-throughput Prefill.

    Architecture:
      - 288 threads/CTA: 8 consumer warps (2 groups of 128 threads) + 1 producer warp.
      - Balanced 28 elements/thread across H=7168 (3 x 8 BF16 + 1 x 4 BF16):
        * Group 0 owns tiles 0, 2, 4 (8 elems each) + tile 6 first half (4 elems)
        * Group 1 owns tiles 1, 3, 5 (8 elems each) + tile 6 second half (4 elems)
      - 2-stage SMEM ring buffer of NC rows (14 KiB/row) fed by 1D TMA cp.async.bulk,
        with cross-token prefetching and optional L2 evict_first streaming hint.
      - Rows cached in packed BF16x2 registers (14 x Uint32/row) during chunk processing,
        eliminating TMEM alloc/dealloc/roundtrip and enabling 2 CTAs/SM occupancy (296 CTAs).
      - Double-buffered warp reduction SMEM arrays for zero extra barriers and race-free reuse.
    """

    def __init__(
        self,
        chunk_rows: int = 2,
        stages: int = 2,
        max_ctas: int = 296,
        evict_first: bool = True,
        use_pdl: bool = True,
    ) -> None:
        assert stages >= 2, f"AttnResPrefillTmaSm100 requires stages >= 2, got {stages}"
        assert 1 <= chunk_rows <= 32, f"AttnResPrefillTmaSm100 requires 1 <= chunk_rows <= 32, got {chunk_rows}"
        self.chunk_rows = chunk_rows
        self.stages = stages
        self.max_ctas = max_ctas
        self.evict_first = evict_first
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
        stream: cuda.CUstream,
    ):
        num_tokens = prefix.shape[0]
        if num_tokens > 0:
            grid_x = num_tokens if num_tokens < self.max_ctas else Int32(self.max_ctas)
            self.kernel(
                prefix,
                delta,
                bank,
                cw,
                out_norm_w,
                out,
                aux_out,
                nvb,
                eps,
                out_norm_eps,
                block_write_idx,
                has_delta,
                has_out_norm,
                has_aux_out,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(288, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
    ):
        NC: cutlass.Constexpr[int] = self.chunk_rows
        STAGES: cutlass.Constexpr[int] = self.stages
        ROW_BYTES: cutlass.Constexpr[int] = HIDDEN_SIZE * 2

        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        wid = tid // 32
        lane = tid % 32
        num_tokens = prefix.shape[0]
        stride_bm64 = Int64(bank.stride[0])
        stride_br64 = Int64(bank.stride[1])

        # SMEM plan (~98.4 KiB -> 2 CTAs/SM on B300): v_bufs + delta_bufs + ow_buf + stats + bars.
        smem = _make_smem_allocator()
        v_bufs = _alloc_smem(smem, cutlass.BFloat16, (STAGES, NC, HIDDEN_SIZE), align=128)
        delta_bufs = _alloc_smem(smem, cutlass.BFloat16, (STAGES, HIDDEN_SIZE), align=128)
        ow_buf = _alloc_smem(smem, cutlass.BFloat16, HIDDEN_SIZE, align=128)
        ws_rms = _alloc_smem(smem, Float32, (STAGES, 8, NC), align=16)
        ws_dot = _alloc_smem(smem, Float32, (STAGES, 8, NC), align=16)
        ws_ssq = _alloc_smem(smem, Float32, (2, 8), align=16)
        bar_ready = _alloc_smem(smem, Uint64, STAGES, align=8)
        bar_consumed = _alloc_smem(smem, Uint64, STAGES, align=8)
        bar_ow = _alloc_smem(smem, Uint64, 1, align=8)

        if tid == 0:
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(bar_ready.iterator + s, 1)
                cute.arch.mbarrier_init(bar_consumed.iterator + s, 8)
            cute.arch.mbarrier_init(bar_ow.iterator, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        total_rows = nvb + 1
        num_chunks = (total_rows + NC - 1) // NC

        if wid == 8:
            # --- Producer warp: single elected lane drives 1D TMA ---
            if elect_one_sync() != 0:
                if has_out_norm != Int32(0):
                    # Prefetch static output_norm weight once before PDL wait.
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_ow.iterator, Int32(ROW_BYTES))
                    cp_async_bulk_cta(
                        ow_buf.iterator,
                        out_norm_w.iterator,
                        Int32(ROW_BYTES),
                        bar_ow.iterator,
                        evict_first=False,
                    )

                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()

                gci = Int32(0)
                num_tokens64 = Int64(num_tokens)
                grid_x64 = Int64(grid_x)
                tok64 = Int64(bidx)
                while tok64 < num_tokens64:
                    bank_tok_base = tok64 * stride_bm64
                    prefix_tok_base = tok64 * Int64(HIDDEN_SIZE)

                    ci = Int32(0)
                    while ci < num_chunks:
                        base_row = ci * NC
                        rem = total_rows - base_row
                        an = Int32(NC) if rem >= NC else rem
                        slot = gci % STAGES
                        phase = (gci // STAGES) & 1

                        if gci >= STAGES:
                            mbar_wait_cta(bar_consumed.iterator + slot, phase ^ 1)

                        load_delta = (has_delta != Int32(0)) and ((base_row + an) == total_rows)
                        extra_rows = Int32(1) if load_delta else Int32(0)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_ready.iterator + slot, (an + extra_rows) * Int32(ROW_BYTES)
                        )
                        for r in cutlass.range_constexpr(NC):
                            if r < an:
                                row_idx = base_row + r
                                dst_ptr = v_bufs.iterator + (slot * NC + r) * HIDDEN_SIZE
                                if row_idx == nvb:
                                    cp_async_bulk_cta(
                                        dst_ptr,
                                        prefix.iterator + prefix_tok_base,
                                        Int32(ROW_BYTES),
                                        bar_ready.iterator + slot,
                                        evict_first=self.evict_first,
                                    )
                                else:
                                    cp_async_bulk_cta(
                                        dst_ptr,
                                        bank.iterator + bank_tok_base + Int64(row_idx) * stride_br64,
                                        Int32(ROW_BYTES),
                                        bar_ready.iterator + slot,
                                        evict_first=self.evict_first,
                                    )
                        if load_delta:
                            cp_async_bulk_cta(
                                delta_bufs.iterator + slot * HIDDEN_SIZE,
                                delta.iterator + prefix_tok_base,
                                Int32(ROW_BYTES),
                                bar_ready.iterator + slot,
                                evict_first=self.evict_first,
                            )
                        ci = ci + 1
                        gci = gci + 1
                    tok64 = tok64 + grid_x64

                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
        else:
            # --- 8 Consumer warps (2 groups of 128 threads, 28 cols/thread) ---
            group = wid // 4
            ct = tid % 128
            h0 = group * 1024 + ct * 8
            h1 = (2 + group) * 1024 + ct * 8
            h2 = (4 + group) * 1024 + ct * 8
            h3 = 6144 + group * 512 + ct * 4

            # Load cw once into packed BF16x2 registers (14 x Uint32) when nvb > 0.
            cw_r = cute.make_rmem_tensor(14, Uint32)
            if nvb > Int32(0):
                cw_r[0], cw_r[1], cw_r[2], cw_r[3] = ld_global_nc_v4_u32(cw.iterator + h0)
                cw_r[4], cw_r[5], cw_r[6], cw_r[7] = ld_global_nc_v4_u32(cw.iterator + h1)
                cw_r[8], cw_r[9], cw_r[10], cw_r[11] = ld_global_nc_v4_u32(cw.iterator + h2)
                cw_r[12], cw_r[13] = ld_global_nc_v2_u32(cw.iterator + h3)

            # Per-thread FP32 accumulator (28 floats) and chunk row buffer (NC x 14 Uint32).
            acc = cute.make_rmem_tensor(28, Float32)
            rows = cute.make_rmem_tensor((NC, 14), Uint32)

            gci = Int32(0)
            num_tokens64 = Int64(num_tokens)
            grid_x64 = Int64(grid_x)
            tok = Int64(bidx)
            tok_iter = Int32(0)

            while tok < num_tokens64:
                run_max = Float32(-math.inf)
                run_sum = Float32(0.0)
                for k in cutlass.range_constexpr(28):
                    acc[k] = Float32(0.0)
                tok_row_base = Int64(tok) * Int64(HIDDEN_SIZE)

                ci = Int32(0)
                while ci < num_chunks:
                    base_row = ci * NC
                    rem = total_rows - base_row
                    an = Int32(NC) if rem >= NC else rem
                    slot = gci % STAGES
                    phase = (gci // STAGES) & 1

                    mbar_wait_cta(bar_ready.iterator + slot, phase)

                    # Load all active rows in chunk from SMEM into packed BF16x2 registers.
                    for r in cutlass.range_constexpr(NC):
                        if r < an:
                            row_base = (slot * NC + r) * HIDDEN_SIZE
                            w0, w1, w2, w3 = ld_shared_v4_u32(v_bufs.iterator + row_base + h0)
                            w4, w5, w6, w7 = ld_shared_v4_u32(v_bufs.iterator + row_base + h1)
                            w8, w9, w10, w11 = ld_shared_v4_u32(v_bufs.iterator + row_base + h2)
                            w12, w13 = ld_shared_v2_u32(v_bufs.iterator + row_base + h3)
                            rows[r, 0] = w0
                            rows[r, 1] = w1
                            rows[r, 2] = w2
                            rows[r, 3] = w3
                            rows[r, 4] = w4
                            rows[r, 5] = w5
                            rows[r, 6] = w6
                            rows[r, 7] = w7
                            rows[r, 8] = w8
                            rows[r, 9] = w9
                            rows[r, 10] = w10
                            rows[r, 11] = w11
                            rows[r, 12] = w12
                            rows[r, 13] = w13

                    has_prefix_in_chunk = (base_row + an) == total_rows
                    pr = nvb - base_row

                    # Fused in-place prefix += delta from SMEM delta_bufs (4 temp regs at a time).
                    if has_prefix_in_chunk and (has_delta != Int32(0)):
                        d_base = slot * HIDDEN_SIZE
                        d0, d1, d2, d3 = ld_shared_v4_u32(delta_bufs.iterator + d_base + h0)
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                rows[r, 0] = add_bf16x2(rows[r, 0], d0)
                                rows[r, 1] = add_bf16x2(rows[r, 1], d1)
                                rows[r, 2] = add_bf16x2(rows[r, 2], d2)
                                rows[r, 3] = add_bf16x2(rows[r, 3], d3)
                                st_global_v4_u32(
                                    prefix.iterator + tok_row_base + Int64(h0),
                                    rows[r, 0],
                                    rows[r, 1],
                                    rows[r, 2],
                                    rows[r, 3],
                                )
                        d0, d1, d2, d3 = ld_shared_v4_u32(delta_bufs.iterator + d_base + h1)
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                rows[r, 4] = add_bf16x2(rows[r, 4], d0)
                                rows[r, 5] = add_bf16x2(rows[r, 5], d1)
                                rows[r, 6] = add_bf16x2(rows[r, 6], d2)
                                rows[r, 7] = add_bf16x2(rows[r, 7], d3)
                                st_global_v4_u32(
                                    prefix.iterator + tok_row_base + Int64(h1),
                                    rows[r, 4],
                                    rows[r, 5],
                                    rows[r, 6],
                                    rows[r, 7],
                                )
                        d0, d1, d2, d3 = ld_shared_v4_u32(delta_bufs.iterator + d_base + h2)
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                rows[r, 8] = add_bf16x2(rows[r, 8], d0)
                                rows[r, 9] = add_bf16x2(rows[r, 9], d1)
                                rows[r, 10] = add_bf16x2(rows[r, 10], d2)
                                rows[r, 11] = add_bf16x2(rows[r, 11], d3)
                                st_global_v4_u32(
                                    prefix.iterator + tok_row_base + Int64(h2),
                                    rows[r, 8],
                                    rows[r, 9],
                                    rows[r, 10],
                                    rows[r, 11],
                                )
                        d0, d1 = ld_shared_v2_u32(delta_bufs.iterator + d_base + h3)
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                rows[r, 12] = add_bf16x2(rows[r, 12], d0)
                                rows[r, 13] = add_bf16x2(rows[r, 13], d1)
                                st_global_v2_u32(
                                    prefix.iterator + tok_row_base + Int64(h3),
                                    rows[r, 12],
                                    rows[r, 13],
                                )

                    # Immediately release SMEM stage to producer once all warp lanes finished ld.shared.
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbar_arrive_cta(bar_consumed.iterator + slot)

                    # Fused optional snapshots of updated_prefix to bank[:, block_write_idx, :] & aux_out.
                    if has_prefix_in_chunk and (block_write_idx >= Int32(0)):
                        dst_base = Int64(tok) * stride_bm64 + Int64(block_write_idx) * stride_br64
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                st_global_v4_u32(
                                    bank.iterator + dst_base + Int64(h0),
                                    rows[r, 0],
                                    rows[r, 1],
                                    rows[r, 2],
                                    rows[r, 3],
                                )
                                st_global_v4_u32(
                                    bank.iterator + dst_base + Int64(h1),
                                    rows[r, 4],
                                    rows[r, 5],
                                    rows[r, 6],
                                    rows[r, 7],
                                )
                                st_global_v4_u32(
                                    bank.iterator + dst_base + Int64(h2),
                                    rows[r, 8],
                                    rows[r, 9],
                                    rows[r, 10],
                                    rows[r, 11],
                                )
                                st_global_v2_u32(
                                    bank.iterator + dst_base + Int64(h3),
                                    rows[r, 12],
                                    rows[r, 13],
                                )

                    if has_prefix_in_chunk and (has_aux_out != Int32(0)):
                        for r in cutlass.range_constexpr(NC):
                            if r == pr:
                                st_global_v4_u32(
                                    aux_out.iterator + tok_row_base + Int64(h0),
                                    rows[r, 0],
                                    rows[r, 1],
                                    rows[r, 2],
                                    rows[r, 3],
                                )
                                st_global_v4_u32(
                                    aux_out.iterator + tok_row_base + Int64(h1),
                                    rows[r, 4],
                                    rows[r, 5],
                                    rows[r, 6],
                                    rows[r, 7],
                                )
                                st_global_v4_u32(
                                    aux_out.iterator + tok_row_base + Int64(h2),
                                    rows[r, 8],
                                    rows[r, 9],
                                    rows[r, 10],
                                    rows[r, 11],
                                )
                                st_global_v2_u32(
                                    aux_out.iterator + tok_row_base + Int64(h3),
                                    rows[r, 12],
                                    rows[r, 13],
                                )

                    if nvb > Int32(0):
                        # Pass A: score stats reusing unpacked cw pairs across all rows in chunk.
                        sq0 = cute.make_rmem_tensor(NC, Float32)
                        sq1 = cute.make_rmem_tensor(NC, Float32)
                        dt0 = cute.make_rmem_tensor(NC, Float32)
                        dt1 = cute.make_rmem_tensor(NC, Float32)
                        for r in cutlass.range_constexpr(NC):
                            sq0[r] = Float32(0.0)
                            sq1[r] = Float32(0.0)
                            dt0[r] = Float32(0.0)
                            dt1[r] = Float32(0.0)

                        for k in cutlass.range_constexpr(14):
                            q0, q1 = unpack_bf16x2(cw_r[k])
                            for r in cutlass.range_constexpr(NC):
                                if r < an:
                                    x0, x1 = unpack_bf16x2(rows[r, k])
                                    sq0[r], sq1[r] = fma_f32x2(x0, x1, x0, x1, sq0[r], sq1[r])
                                    dt0[r], dt1[r] = fma_f32x2(x0, x1, q0, q1, dt0[r], dt1[r])

                        # Warp + CTA reduction of sq and dot across 8 consumer warps.
                        for r in cutlass.range_constexpr(NC):
                            if r < an:
                                ws = warp_reduce_sum(sq0[r] + sq1[r], 32)
                                wd = warp_reduce_sum(dt0[r] + dt1[r], 32)
                                if lane == 0:
                                    ws_rms[slot, wid, r] = ws
                                    ws_dot[slot, wid, r] = wd

                        cute.arch.barrier(barrier_id=1, number_of_threads=256)

                        # Lanes 0..an-1 tree-reduce across 8 warps and compute logits, then warp broadcast.
                        lane_logit = Float32(-math.inf)
                        if lane < an:
                            trms = (
                                (ws_rms[slot, 0, lane] + ws_rms[slot, 1, lane])
                                + (ws_rms[slot, 2, lane] + ws_rms[slot, 3, lane])
                            ) + (
                                (ws_rms[slot, 4, lane] + ws_rms[slot, 5, lane])
                                + (ws_rms[slot, 6, lane] + ws_rms[slot, 7, lane])
                            )
                            tdot = (
                                (ws_dot[slot, 0, lane] + ws_dot[slot, 1, lane])
                                + (ws_dot[slot, 2, lane] + ws_dot[slot, 3, lane])
                            ) + (
                                (ws_dot[slot, 4, lane] + ws_dot[slot, 5, lane])
                                + (ws_dot[slot, 6, lane] + ws_dot[slot, 7, lane])
                            )
                            lane_logit = tdot * rsqrt_f32(trms * Float32(INV_HIDDEN_SIZE) + eps)

                        logits = cute.make_rmem_tensor(NC, Float32)
                        chunk_max = Float32(-math.inf)
                        for r in cutlass.range_constexpr(NC):
                            lv = cute.arch.shuffle_sync(lane_logit, Int32(r))
                            logits[r] = lv
                            if r < an:
                                chunk_max = cute.arch.fmax(chunk_max, lv)

                        new_max = chunk_max if ci == 0 else cute.arch.fmax(run_max, chunk_max)
                        corr = (
                            Float32(0.0)
                            if ci == 0
                            else exp2_f32((run_max - new_max) * Float32(LOG2_E))
                        )

                        w_chunk = cute.make_rmem_tensor(NC, Float32)
                        w_sum = Float32(0.0)
                        for r in cutlass.range_constexpr(NC):
                            if r < an:
                                wr = exp2_f32((logits[r] - new_max) * Float32(LOG2_E))
                                w_chunk[r] = wr
                                w_sum = w_sum + wr
                            else:
                                w_chunk[r] = Float32(0.0)

                        # Pass B: fold chunk rows from registers into acc using packed f32x2 FMAs.
                        for k in cutlass.range_constexpr(14):
                            a0, a1 = mul_f32x2(acc[2 * k], acc[2 * k + 1], corr, corr)
                            for r in cutlass.range_constexpr(NC):
                                if r < an:
                                    x0, x1 = unpack_bf16x2(rows[r, k])
                                    wr = w_chunk[r]
                                    a0, a1 = fma_f32x2(x0, x1, wr, wr, a0, a1)
                            acc[2 * k] = a0
                            acc[2 * k + 1] = a1

                        run_sum = run_sum * corr + w_sum
                        run_max = new_max
                    else:
                        # nvb == 0: softmax weight on updated_prefix (rows[0]) is identically 1.0.
                        if has_out_norm != Int32(0):
                            for k in cutlass.range_constexpr(14):
                                acc[2 * k], acc[2 * k + 1] = unpack_bf16x2(rows[0, k])
                            run_sum = Float32(1.0)
                        else:
                            st_global_v4_u32(
                                out.iterator + tok_row_base + Int64(h0),
                                rows[0, 0],
                                rows[0, 1],
                                rows[0, 2],
                                rows[0, 3],
                            )
                            st_global_v4_u32(
                                out.iterator + tok_row_base + Int64(h1),
                                rows[0, 4],
                                rows[0, 5],
                                rows[0, 6],
                                rows[0, 7],
                            )
                            st_global_v4_u32(
                                out.iterator + tok_row_base + Int64(h2),
                                rows[0, 8],
                                rows[0, 9],
                                rows[0, 10],
                                rows[0, 11],
                            )
                            st_global_v2_u32(
                                out.iterator + tok_row_base + Int64(h3),
                                rows[0, 12],
                                rows[0, 13],
                            )

                    ci = ci + 1
                    gci = gci + 1

                # --- Epilogue: optional output RMSNorm or direct bf16(mixed) store ---
                if has_out_norm != Int32(0):
                    if tok_iter == Int32(0):
                        mbar_wait_cta(bar_ow.iterator, Int32(0))

                    as0 = Float32(0.0)
                    as1 = Float32(0.0)
                    for k in cutlass.range_constexpr(14):
                        as0, as1 = fma_f32x2(
                            acc[2 * k], acc[2 * k + 1], acc[2 * k], acc[2 * k + 1], as0, as1
                        )
                    warp_sq = warp_reduce_sum(as0 + as1, 32)
                    tok_par = tok_iter & 1
                    if lane == 0:
                        ws_ssq[tok_par, wid] = warp_sq

                    cute.arch.barrier(barrier_id=1, number_of_threads=256)

                    total_sq = Float32(0.0)
                    if lane == 0:
                        total_sq = (
                            (ws_ssq[tok_par, 0] + ws_ssq[tok_par, 1])
                            + (ws_ssq[tok_par, 2] + ws_ssq[tok_par, 3])
                        ) + (
                            (ws_ssq[tok_par, 4] + ws_ssq[tok_par, 5])
                            + (ws_ssq[tok_par, 6] + ws_ssq[tok_par, 7])
                        )
                    total_sq = cute.arch.shuffle_sync(total_sq, Int32(0))
                    out_scale = rsqrt_f32(
                        total_sq * Float32(INV_HIDDEN_SIZE) + out_norm_eps * run_sum * run_sum
                    )

                    ow0, ow1, ow2, ow3 = ld_shared_v4_u32(ow_buf.iterator + h0)
                    ow4, ow5, ow6, ow7 = ld_shared_v4_u32(ow_buf.iterator + h1)
                    ow8, ow9, ow10, ow11 = ld_shared_v4_u32(ow_buf.iterator + h2)
                    ow12, ow13 = ld_shared_v2_u32(ow_buf.iterator + h3)

                    n0, n1 = mul_f32x2(acc[0], acc[1], out_scale, out_scale)
                    n2, n3 = mul_f32x2(acc[2], acc[3], out_scale, out_scale)
                    n4, n5 = mul_f32x2(acc[4], acc[5], out_scale, out_scale)
                    n6, n7 = mul_f32x2(acc[6], acc[7], out_scale, out_scale)
                    st_global_v4_u32(
                        out.iterator + tok_row_base + Int64(h0),
                        pack_bf16x2_mul(n0, n1, ow0),
                        pack_bf16x2_mul(n2, n3, ow1),
                        pack_bf16x2_mul(n4, n5, ow2),
                        pack_bf16x2_mul(n6, n7, ow3),
                    )

                    n0, n1 = mul_f32x2(acc[8], acc[9], out_scale, out_scale)
                    n2, n3 = mul_f32x2(acc[10], acc[11], out_scale, out_scale)
                    n4, n5 = mul_f32x2(acc[12], acc[13], out_scale, out_scale)
                    n6, n7 = mul_f32x2(acc[14], acc[15], out_scale, out_scale)
                    st_global_v4_u32(
                        out.iterator + tok_row_base + Int64(h1),
                        pack_bf16x2_mul(n0, n1, ow4),
                        pack_bf16x2_mul(n2, n3, ow5),
                        pack_bf16x2_mul(n4, n5, ow6),
                        pack_bf16x2_mul(n6, n7, ow7),
                    )

                    n0, n1 = mul_f32x2(acc[16], acc[17], out_scale, out_scale)
                    n2, n3 = mul_f32x2(acc[18], acc[19], out_scale, out_scale)
                    n4, n5 = mul_f32x2(acc[20], acc[21], out_scale, out_scale)
                    n6, n7 = mul_f32x2(acc[22], acc[23], out_scale, out_scale)
                    st_global_v4_u32(
                        out.iterator + tok_row_base + Int64(h2),
                        pack_bf16x2_mul(n0, n1, ow8),
                        pack_bf16x2_mul(n2, n3, ow9),
                        pack_bf16x2_mul(n4, n5, ow10),
                        pack_bf16x2_mul(n6, n7, ow11),
                    )

                    n0, n1 = mul_f32x2(acc[24], acc[25], out_scale, out_scale)
                    n2, n3 = mul_f32x2(acc[26], acc[27], out_scale, out_scale)
                    st_global_v2_u32(
                        out.iterator + tok_row_base + Int64(h3),
                        pack_bf16x2_mul(n0, n1, ow12),
                        pack_bf16x2_mul(n2, n3, ow13),
                    )
                else:
                    if nvb > Int32(0):
                        inv_sum = Float32(1.0) / run_sum
                        n0, n1 = mul_f32x2(acc[0], acc[1], inv_sum, inv_sum)
                        n2, n3 = mul_f32x2(acc[2], acc[3], inv_sum, inv_sum)
                        n4, n5 = mul_f32x2(acc[4], acc[5], inv_sum, inv_sum)
                        n6, n7 = mul_f32x2(acc[6], acc[7], inv_sum, inv_sum)
                        st_global_v4_u32(
                            out.iterator + tok_row_base + Int64(h0),
                            pack_bf16x2(n0, n1),
                            pack_bf16x2(n2, n3),
                            pack_bf16x2(n4, n5),
                            pack_bf16x2(n6, n7),
                        )

                        n0, n1 = mul_f32x2(acc[8], acc[9], inv_sum, inv_sum)
                        n2, n3 = mul_f32x2(acc[10], acc[11], inv_sum, inv_sum)
                        n4, n5 = mul_f32x2(acc[12], acc[13], inv_sum, inv_sum)
                        n6, n7 = mul_f32x2(acc[14], acc[15], inv_sum, inv_sum)
                        st_global_v4_u32(
                            out.iterator + tok_row_base + Int64(h1),
                            pack_bf16x2(n0, n1),
                            pack_bf16x2(n2, n3),
                            pack_bf16x2(n4, n5),
                            pack_bf16x2(n6, n7),
                        )

                        n0, n1 = mul_f32x2(acc[16], acc[17], inv_sum, inv_sum)
                        n2, n3 = mul_f32x2(acc[18], acc[19], inv_sum, inv_sum)
                        n4, n5 = mul_f32x2(acc[20], acc[21], inv_sum, inv_sum)
                        n6, n7 = mul_f32x2(acc[22], acc[23], inv_sum, inv_sum)
                        st_global_v4_u32(
                            out.iterator + tok_row_base + Int64(h2),
                            pack_bf16x2(n0, n1),
                            pack_bf16x2(n2, n3),
                            pack_bf16x2(n4, n5),
                            pack_bf16x2(n6, n7),
                        )

                        n0, n1 = mul_f32x2(acc[24], acc[25], inv_sum, inv_sum)
                        n2, n3 = mul_f32x2(acc[26], acc[27], inv_sum, inv_sum)
                        st_global_v2_u32(
                            out.iterator + tok_row_base + Int64(h3),
                            pack_bf16x2(n0, n1),
                            pack_bf16x2(n2, n3),
                        )

                tok = tok + grid_x64
                tok_iter = tok_iter + 1


# ---------------------------------------------------------------------------
# Kernel 3: Universal Dynamic-H AttnRes (any H > 0, H % 8 == 0, any T, nvb <= 255)
# ---------------------------------------------------------------------------


class AttnResDynamicSm100:
    """Universal SM100/SM103 CuTe DSL AttnRes supporting any dynamic (T, NB, H % 8 == 0)."""

    def __init__(self, *, threads: int = 256, use_pdl: bool = True) -> None:
        assert threads == 256
        self.threads = threads
        self.num_warps = threads // 32
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
        stream: cuda.CUstream,
    ):
        num_tokens = Int32(prefix.shape[0])
        hidden_size = Int32(prefix.shape[1])
        if num_tokens > Int32(0) and hidden_size > Int32(0):
            self.kernel(
                prefix,
                delta,
                bank,
                cw,
                out_norm_w,
                out,
                aux_out,
                nvb,
                eps,
                out_norm_eps,
                block_write_idx,
                has_delta,
                has_out_norm,
                has_aux_out,
                hidden_size,
            ).launch(
                grid=(num_tokens, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        prefix: cute.Tensor,
        delta: cute.Tensor,
        bank: cute.Tensor,
        cw: cute.Tensor,
        out_norm_w: cute.Tensor,
        out: cute.Tensor,
        aux_out: cute.Tensor,
        nvb: Int32,
        eps: Float32,
        out_norm_eps: Float32,
        block_write_idx: Int32,
        has_delta: Int32,
        has_out_norm: Int32,
        has_aux_out: Int32,
        hidden_size: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        wid = tid // Int32(32)
        lane = tid % Int32(32)

        smem = _make_smem_allocator()
        s_wsq = _alloc_smem(smem, Float32, 8, align=16)
        s_wdot = _alloc_smem(smem, Float32, 8, align=16)
        s_weights = _alloc_smem(smem, Float32, DYNAMIC_MAX_NVB + 1, align=16)
        s_scalar = _alloc_smem(smem, Float32, 4, align=16)

        h_bytes = Int64(hidden_size) * Int64(2)
        bank_tok_bytes = Int64(tok) * Int64(bank.stride[0]) * Int64(2)
        bank_row_bytes = Int64(bank.stride[1]) * Int64(2)
        tok_row_bytes = Int64(tok) * h_bytes

        prefix_tok_addr = ptr_to_i64(prefix.iterator) + tok_row_bytes
        delta_tok_addr = ptr_to_i64(delta.iterator) + tok_row_bytes
        bank_tok_addr = ptr_to_i64(bank.iterator) + bank_tok_bytes
        cw_base_addr = ptr_to_i64(cw.iterator)
        ow_base_addr = ptr_to_i64(out_norm_w.iterator)
        out_tok_addr = ptr_to_i64(out.iterator) + tok_row_bytes
        aux_tok_addr = ptr_to_i64(aux_out.iterator) + tok_row_bytes

        inv_h = Float32(1.0) / Float32(hidden_size)
        h_i64 = Int64(hidden_size)
        stride_elems = Int64(self.threads * 8)

        # Pass 0: in-place prefix += delta and optional bank/aux_out snapshots before AttnRes.
        if (has_delta != Int32(0)) or (block_write_idx >= Int32(0)) or (has_aux_out != Int32(0)):
            col = Int64(tid) * Int64(8)
            while col < h_i64:
                col_bytes = col * Int64(2)
                p0, p1, p2, p3 = load_u32x4_addr(prefix_tok_addr + col_bytes, policy="cg")
                if has_delta != Int32(0):
                    d0, d1, d2, d3 = load_u32x4_addr(delta_tok_addr + col_bytes, policy="cg")
                    p0 = add_bf16x2(p0, d0)
                    p1 = add_bf16x2(p1, d1)
                    p2 = add_bf16x2(p2, d2)
                    p3 = add_bf16x2(p3, d3)
                    store_u32x4_addr(prefix_tok_addr + col_bytes, (p0, p1, p2, p3))
                if block_write_idx >= Int32(0):
                    store_u32x4_addr(
                        bank_tok_addr + Int64(block_write_idx) * bank_row_bytes + col_bytes,
                        (p0, p1, p2, p3),
                    )
                if has_aux_out != Int32(0):
                    store_u32x4_addr(aux_tok_addr + col_bytes, (p0, p1, p2, p3))
                col = col + stride_elems
            cute.arch.sync_threads()

        if nvb == Int32(0):
            # Softmax over single source (updated_prefix) has weight 1.0.
            if has_out_norm == Int32(0):
                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    p0, p1, p2, p3 = load_u32x4_addr(prefix_tok_addr + col_bytes, policy="cg")
                    store_u32x4_addr(out_tok_addr + col_bytes, (p0, p1, p2, p3))
                    col = col + stride_elems
            else:
                as0 = Float32(0.0)
                as1 = Float32(0.0)
                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    w0, w1, w2, w3 = load_u32x4_addr(prefix_tok_addr + col_bytes, policy="cg")
                    x0, x1 = unpack_bf16x2(w0)
                    as0, as1 = fma_f32x2(x0, x1, x0, x1, as0, as1)
                    x0, x1 = unpack_bf16x2(w1)
                    as0, as1 = fma_f32x2(x0, x1, x0, x1, as0, as1)
                    x0, x1 = unpack_bf16x2(w2)
                    as0, as1 = fma_f32x2(x0, x1, x0, x1, as0, as1)
                    x0, x1 = unpack_bf16x2(w3)
                    as0, as1 = fma_f32x2(x0, x1, x0, x1, as0, as1)
                    col = col + stride_elems

                w_as = warp_reduce_sum(as0 + as1, 32)
                if lane == Int32(0):
                    s_wsq[wid] = w_as
                cute.arch.sync_threads()

                if tid == Int32(0):
                    tot_as = (
                        (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])
                    ) + (
                        (s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7])
                    )
                    s_scalar[0] = rsqrt_f32(tot_as * inv_h + out_norm_eps)
                cute.arch.sync_threads()
                out_scale = s_scalar[0]

                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    w0, w1, w2, w3 = load_u32x4_addr(prefix_tok_addr + col_bytes, policy="cg")
                    ow0, ow1, ow2, ow3 = load_u32x4_addr(ow_base_addr + col_bytes, policy="nc")
                    x0, x1 = unpack_bf16x2(w0)
                    n0, n1 = mul_f32x2(x0, x1, out_scale, out_scale)
                    x0, x1 = unpack_bf16x2(w1)
                    n2, n3 = mul_f32x2(x0, x1, out_scale, out_scale)
                    x0, x1 = unpack_bf16x2(w2)
                    n4, n5 = mul_f32x2(x0, x1, out_scale, out_scale)
                    x0, x1 = unpack_bf16x2(w3)
                    n6, n7 = mul_f32x2(x0, x1, out_scale, out_scale)
                    store_u32x4_addr(
                        out_tok_addr + col_bytes,
                        (
                            pack_bf16x2_mul(n0, n1, ow0),
                            pack_bf16x2_mul(n2, n3, ow1),
                            pack_bf16x2_mul(n4, n5, ow2),
                            pack_bf16x2_mul(n6, n7, ow3),
                        ),
                    )
                    col = col + stride_elems
        else:
            # Pass 1: score every source row r in 0..nvb.
            r = Int32(0)
            while r <= nvb:
                row_addr = (
                    prefix_tok_addr
                    if r == nvb
                    else (bank_tok_addr + Int64(r) * bank_row_bytes)
                )
                sq0 = Float32(0.0)
                sq1 = Float32(0.0)
                dt0 = Float32(0.0)
                dt1 = Float32(0.0)

                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    w0, w1, w2, w3 = load_u32x4_addr(row_addr + col_bytes, policy="cg")
                    c0, c1, c2, c3 = load_u32x4_addr(cw_base_addr + col_bytes, policy="nc")
                    x0, x1 = unpack_bf16x2(w0)
                    q0, q1 = unpack_bf16x2(c0)
                    sq0, sq1 = fma_f32x2(x0, x1, x0, x1, sq0, sq1)
                    dt0, dt1 = fma_f32x2(x0, x1, q0, q1, dt0, dt1)

                    x0, x1 = unpack_bf16x2(w1)
                    q0, q1 = unpack_bf16x2(c1)
                    sq0, sq1 = fma_f32x2(x0, x1, x0, x1, sq0, sq1)
                    dt0, dt1 = fma_f32x2(x0, x1, q0, q1, dt0, dt1)

                    x0, x1 = unpack_bf16x2(w2)
                    q0, q1 = unpack_bf16x2(c2)
                    sq0, sq1 = fma_f32x2(x0, x1, x0, x1, sq0, sq1)
                    dt0, dt1 = fma_f32x2(x0, x1, q0, q1, dt0, dt1)

                    x0, x1 = unpack_bf16x2(w3)
                    q0, q1 = unpack_bf16x2(c3)
                    sq0, sq1 = fma_f32x2(x0, x1, x0, x1, sq0, sq1)
                    dt0, dt1 = fma_f32x2(x0, x1, q0, q1, dt0, dt1)

                    col = col + stride_elems

                ws = warp_reduce_sum(sq0 + sq1, 32)
                wd = warp_reduce_sum(dt0 + dt1, 32)
                if lane == Int32(0):
                    s_wsq[wid] = ws
                    s_wdot[wid] = wd
                cute.arch.sync_threads()

                if tid == Int32(0):
                    tsq = (
                        (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])
                    ) + (
                        (s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7])
                    )
                    tdot = (
                        (s_wdot[0] + s_wdot[1]) + (s_wdot[2] + s_wdot[3])
                    ) + (
                        (s_wdot[4] + s_wdot[5]) + (s_wdot[6] + s_wdot[7])
                    )
                    s_weights[r] = tdot * rsqrt_f32(tsq * inv_h + eps)
                cute.arch.sync_threads()
                r = r + Int32(1)

            # Softmax over 0..nvb into normalized probabilities s_weights[0..nvb].
            if tid == Int32(0):
                max_s = s_weights[0]
                k = Int32(1)
                while k <= nvb:
                    max_s = cute.arch.fmax(max_s, s_weights[k])
                    k = k + Int32(1)
                sum_e = Float32(0.0)
                k = Int32(0)
                while k <= nvb:
                    ev = exp2_f32((s_weights[k] - max_s) * Float32(LOG2_E))
                    s_weights[k] = ev
                    sum_e = sum_e + ev
                    k = k + Int32(1)
                inv_sum = Float32(1.0) / sum_e
                k = Int32(0)
                while k <= nvb:
                    s_weights[k] = s_weights[k] * inv_sum
                    k = k + Int32(1)
            cute.arch.sync_threads()

            acc = cute.make_rmem_tensor(8, Float32)
            for i in cutlass.range_constexpr(8):
                acc[i] = Float32(0.0)

            if has_out_norm == Int32(0):
                # Direct single-pass weighted mix -> bf16 store (skip output RMSNorm).
                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    rr = Int32(0)
                    while rr <= nvb:
                        wr = s_weights[rr]
                        row_addr = (
                            prefix_tok_addr
                            if rr == nvb
                            else (bank_tok_addr + Int64(rr) * bank_row_bytes)
                        )
                        w0, w1, w2, w3 = load_u32x4_addr(row_addr + col_bytes, policy="cg")
                        x0, x1 = unpack_bf16x2(w0)
                        acc[0], acc[1] = fma_f32x2(x0, x1, wr, wr, acc[0], acc[1])
                        x0, x1 = unpack_bf16x2(w1)
                        acc[2], acc[3] = fma_f32x2(x0, x1, wr, wr, acc[2], acc[3])
                        x0, x1 = unpack_bf16x2(w2)
                        acc[4], acc[5] = fma_f32x2(x0, x1, wr, wr, acc[4], acc[5])
                        x0, x1 = unpack_bf16x2(w3)
                        acc[6], acc[7] = fma_f32x2(x0, x1, wr, wr, acc[6], acc[7])
                        rr = rr + Int32(1)

                    store_u32x4_addr(
                        out_tok_addr + col_bytes,
                        (
                            pack_bf16x2(acc[0], acc[1]),
                            pack_bf16x2(acc[2], acc[3]),
                            pack_bf16x2(acc[4], acc[5]),
                            pack_bf16x2(acc[6], acc[7]),
                        ),
                    )
                    col = col + stride_elems
            else:
                # Pass 2: compute mixed vector and sum-of-squares across H.
                as0 = Float32(0.0)
                as1 = Float32(0.0)

                col = Int64(tid) * Int64(8)
                while col < h_i64:
                    col_bytes = col * Int64(2)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    rr = Int32(0)
                    while rr <= nvb:
                        wr = s_weights[rr]
                        row_addr = (
                            prefix_tok_addr
                            if rr == nvb
                            else (bank_tok_addr + Int64(rr) * bank_row_bytes)
                        )
                        w0, w1, w2, w3 = load_u32x4_addr(row_addr + col_bytes, policy="cg")
                        x0, x1 = unpack_bf16x2(w0)
                        acc[0], acc[1] = fma_f32x2(x0, x1, wr, wr, acc[0], acc[1])
                        x0, x1 = unpack_bf16x2(w1)
                        acc[2], acc[3] = fma_f32x2(x0, x1, wr, wr, acc[2], acc[3])
                        x0, x1 = unpack_bf16x2(w2)
                        acc[4], acc[5] = fma_f32x2(x0, x1, wr, wr, acc[4], acc[5])
                        x0, x1 = unpack_bf16x2(w3)
                        acc[6], acc[7] = fma_f32x2(x0, x1, wr, wr, acc[6], acc[7])
                        rr = rr + Int32(1)

                    for j in cutlass.range_constexpr(4):
                        as0, as1 = fma_f32x2(
                            acc[2 * j], acc[2 * j + 1], acc[2 * j], acc[2 * j + 1], as0, as1
                        )
                    col = col + stride_elems

                w_as = warp_reduce_sum(as0 + as1, 32)
                if lane == Int32(0):
                    s_wsq[wid] = w_as
                cute.arch.sync_threads()

                if tid == Int32(0):
                    tot_as = (
                        (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])
                    ) + (
                        (s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7])
                    )
                    s_scalar[0] = rsqrt_f32(tot_as * inv_h + out_norm_eps)
                cute.arch.sync_threads()
                out_scale = s_scalar[0]

                # Pass 3: output RMSNorm * out_norm_w & store (skip re-mix when H <= stride_elems).
                if h_i64 <= stride_elems:
                    col = Int64(tid) * Int64(8)
                    if col < h_i64:
                        col_bytes = col * Int64(2)
                        ow0, ow1, ow2, ow3 = load_u32x4_addr(ow_base_addr + col_bytes, policy="nc")
                        n0, n1 = mul_f32x2(acc[0], acc[1], out_scale, out_scale)
                        n2, n3 = mul_f32x2(acc[2], acc[3], out_scale, out_scale)
                        n4, n5 = mul_f32x2(acc[4], acc[5], out_scale, out_scale)
                        n6, n7 = mul_f32x2(acc[6], acc[7], out_scale, out_scale)
                        store_u32x4_addr(
                            out_tok_addr + col_bytes,
                            (
                                pack_bf16x2_mul(n0, n1, ow0),
                                pack_bf16x2_mul(n2, n3, ow1),
                                pack_bf16x2_mul(n4, n5, ow2),
                                pack_bf16x2_mul(n6, n7, ow3),
                            ),
                        )
                else:
                    col = Int64(tid) * Int64(8)
                    while col < h_i64:
                        col_bytes = col * Int64(2)
                        for i in cutlass.range_constexpr(8):
                            acc[i] = Float32(0.0)
                        rr = Int32(0)
                        while rr <= nvb:
                            wr = s_weights[rr]
                            row_addr = (
                                prefix_tok_addr
                                if rr == nvb
                                else (bank_tok_addr + Int64(rr) * bank_row_bytes)
                            )
                            w0, w1, w2, w3 = load_u32x4_addr(row_addr + col_bytes, policy="cg")
                            x0, x1 = unpack_bf16x2(w0)
                            acc[0], acc[1] = fma_f32x2(x0, x1, wr, wr, acc[0], acc[1])
                            x0, x1 = unpack_bf16x2(w1)
                            acc[2], acc[3] = fma_f32x2(x0, x1, wr, wr, acc[2], acc[3])
                            x0, x1 = unpack_bf16x2(w2)
                            acc[4], acc[5] = fma_f32x2(x0, x1, wr, wr, acc[4], acc[5])
                            x0, x1 = unpack_bf16x2(w3)
                            acc[6], acc[7] = fma_f32x2(x0, x1, wr, wr, acc[6], acc[7])
                            rr = rr + Int32(1)

                        ow0, ow1, ow2, ow3 = load_u32x4_addr(ow_base_addr + col_bytes, policy="nc")
                        n0, n1 = mul_f32x2(acc[0], acc[1], out_scale, out_scale)
                        n2, n3 = mul_f32x2(acc[2], acc[3], out_scale, out_scale)
                        n4, n5 = mul_f32x2(acc[4], acc[5], out_scale, out_scale)
                        n6, n7 = mul_f32x2(acc[6], acc[7], out_scale, out_scale)
                        store_u32x4_addr(
                            out_tok_addr + col_bytes,
                            (
                                pack_bf16x2_mul(n0, n1, ow0),
                                pack_bf16x2_mul(n2, n3, ow1),
                                pack_bf16x2_mul(n4, n5, ow2),
                                pack_bf16x2_mul(n6, n7, ow3),
                            ),
                        )
                        col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT Compilation Entry Points & CuteAotSpec Helpers
# ---------------------------------------------------------------------------


def _make_fake_attn_res_args(hidden_size: Any = HIDDEN_SIZE):
    sym_t = cute.sym_int32()
    sym_nb = cute.sym_int32()
    sym_bank_s0 = cute.sym_int64()
    sym_bank_s1 = cute.sym_int64()
    fake_prefix = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_t, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_delta = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_t, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_bank = make_fake_tensor(
        cutlass.BFloat16,
        (sym_t, sym_nb, hidden_size),
        stride=(sym_bank_s0, sym_bank_s1, 1),
        assumed_align=16,
    )
    fake_cw = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_ow = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_out = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_t, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_aux = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_t, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return (
        fake_prefix,
        fake_delta,
        fake_bank,
        fake_cw,
        fake_ow,
        fake_out,
        fake_aux,
        Int32(1),
        Float32(1e-5),
        Float32(1e-5),
        Int32(-1),
        Int32(0),
        Int32(1),
        Int32(0),
        fake_stream,
    )


def compile_attn_res_decode_sm100(
    arch_tag: str,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile Decode 7-CTA Cluster AttnRes with TVM-FFI ABI and full fused feature flags."""
    fake_args = _make_fake_attn_res_args(HIDDEN_SIZE)
    return cute.compile(
        AttnResDecodeClusterSm100(use_pdl=use_pdl),
        *fake_args,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_attn_res_prefill_sm100(
    arch_tag: str,
    *,
    chunk_rows: int = 2,
    stages: int = 2,
    max_ctas: int = 296,
    evict_first: bool = True,
    use_pdl: bool = True,
) -> Any:
    """Compile Prefill Persistent TMA AttnRes with TVM-FFI ABI and full fused feature flags."""
    fake_args = _make_fake_attn_res_args(HIDDEN_SIZE)
    return cute.compile(
        AttnResPrefillTmaSm100(
            chunk_rows=chunk_rows,
            stages=stages,
            max_ctas=max_ctas,
            evict_first=evict_first,
            use_pdl=use_pdl,
        ),
        *fake_args,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_attn_res_dynamic_sm100(
    arch_tag: str,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile Universal Dynamic-H AttnRes with TVM-FFI ABI and dynamic (T, NB, H % 8 == 0)."""
    sym_h = cute.sym_int32(divisibility=8)
    fake_args = _make_fake_attn_res_args(sym_h)
    return cute.compile(
        AttnResDynamicSm100(use_pdl=use_pdl),
        *fake_args,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_attn_res_aot_specs() -> list[CuteAotSpec]:
    """Return CuteAotSpec entries for aot/profiles/kimi_k31p_sm103.py."""
    return [
        CuteAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            compile_fn=lambda arch: compile_attn_res_dynamic_sm100(arch, use_pdl=True),
            description=(
                "Kimi-K3 AttnRes Universal Dynamic-H (any H % 8 == 0, dynamic T/NB/nvb in 0..255, "
                "fused delta/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CuteAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="decode"),
            compile_fn=lambda arch: compile_attn_res_decode_sm100(arch, use_pdl=True),
            description=(
                "Kimi-K3.1 AttnRes Decode (7-CTA cluster, H=7168, dynamic T/NB/nvb in 0..8, "
                "fused delta/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CuteAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="prefill"),
            compile_fn=lambda arch: compile_attn_res_prefill_sm100(
                arch, chunk_rows=2, stages=2, max_ctas=296, evict_first=True, use_pdl=True
            ),
            description=(
                "Kimi-K3.1 AttnRes Prefill (persistent 1D TMA 2-stage NC=2 2-CTA/SM, H=7168, "
                "dynamic T/NB/nvb in 0..8, fused delta/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
    ]
