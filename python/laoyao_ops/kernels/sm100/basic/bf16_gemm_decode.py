"""Blackwell SM100/SM103 CuTe DSL AOT 100%-dynamic (M, N, K) BF16 Decode GEMM kernels.

Computes ``out[M, N] = x[M, K] @ weight[N, K]^T`` (all row-major BF16, FP32
accumulation) for ANY dynamic ``(M, N, K)`` (``M >= 1``, ``N % 8 == 0``,
``K % 8 == 0``, 16-byte aligned) with zero external runtime dependencies and
native TVM-FFI AOT `.so` export.

Three fully dynamic Blackwell micro-architectural kernel families:
1. ``SkinnyNBf16GemmSm100``: SIMT ``fma.rn.f32.bf16`` + 128-bit streaming loads
   (1 CTA per output row, 8 warps/CTA) for ultra-skinny-N, long-K projections
   (e.g. KDA ``[144, 7168]`` at ``M <= 8``).
2. ``WarpSplitKBf16GemmSm100``: Warp-specialized ``cp.async`` (L2 ``evict_first``
   weight streaming + hardware ``src-size`` OOB zero-fill) + 4-warp split-K
   ``mma.sync.m16n8k16`` + optional Blackwell cluster DSMEM split-K
   (``split_k in {1, 2, 4}``).
3. ``Tcgen05SplitKBf16GemmSm100``: SM100/SM103 ``tcgen05.mma`` + TMA (with L2
   ``evict_first`` weight cache policy & native hardware OOB zero-fill/store
   predication) + optional Blackwell cluster DSMEM split-K (``split_k in {1, 2, 4}``)
   + swizzled TMA store epilogue. Covers medium and large-batch Decode (including
   ``M = 32, 64, 128, 256+``) with no upper bound on ``M``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.gemm.sm100 as gemm_sm100
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

# ---------------------------------------------------------------------------
# Inline PTX helpers (Blackwell SM100 / SM103)
# ---------------------------------------------------------------------------


@dsl_user_op
def _fma_f32_bf16(
    a: BFloat16,
    b: BFloat16,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """SM100/SM103 native mixed-precision BF16->FP32 FMA."""
    a_bits = llvm.bitcast(T.i16(), a.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    b_bits = llvm.bitcast(T.i16(), b.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    res = llvm.inline_asm(
        T.f32(),
        [a_bits, b_bits, acc.ir_value(loc=loc, ip=ip)],
        "fma.rn.f32.bf16 $0, $1, $2, $3;",
        "=f,h,h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _l2_policy_evict_first(*, loc=None, ip=None) -> Int64:
    """Runtime 64-bit L2 evict_first cache policy (avoids ptxas 13.0 const bug)."""
    return Int64(
        llvm.inline_asm(
            Int64.mlir_type,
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
def _cp_async_16_pred(dst, src, src_size: Int32, *, loc=None, ip=None) -> None:
    """16-byte cp.async.cg with hardware src-size (16 or 0) zero-fill predication."""
    llvm.inline_asm(
        None,
        [
            Int32(dst.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            src_size.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16_evict_first_pred(
    dst, src, src_size: Int32, policy: Int64, *, loc=None, ip=None
) -> None:
    """16-byte cp.async.cg with hardware src-size zero-fill and L2 evict_first hint."""
    llvm.inline_asm(
        None,
        [
            Int32(dst.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            src_size.ir_value(loc=loc, ip=ip),
            policy.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint.L2::256B [$0], [$1], 16, $2, $3;",
        "r,l,r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_mbarrier_arrive_noinc(mbar_ptr, *, loc=None, ip=None) -> None:
    """Track prior cp.async transfers on an mbarrier without incrementing arrive count."""
    llvm.inline_asm(
        None,
        [Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldmatrix_x4_smem(smem_ptr, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """ldmatrix.sync.aligned.m8n8.x4.shared.b16 returning 4 packed u32 registers."""
    struct_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    res = llvm.inline_asm(
        struct_ty,
        [Int32(smem_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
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
    """Warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32."""
    struct_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        struct_ty,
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
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _st_async_cluster_f32x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    dst_smem_ptr,
    mbar_ptr,
    peer_rank: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Async DSMEM store of 4 FP32 values to `peer_rank` completing on `mbar_ptr`."""
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
            Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            peer_rank.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 dst, bar; "
        "mapa.shared::cluster.u32 dst, $0, $6; "
        "mapa.shared::cluster.u32 bar, $5, $6; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[dst], {$1, $2, $3, $4}, [bar]; }",
        "r,f,f,f,f,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_wait_cluster(mbar_ptr, phase: Int32, *, loc=None, ip=None) -> None:
    """Cluster-scope acquire mbarrier wait (required for remote st.async visibility)."""
    llvm.inline_asm(
        None,
        [
            Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred P1; LAB_WAIT: "
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1, 10000000; "
        "@P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_named(bar_id: int, num_threads: int, *, loc=None, ip=None) -> None:
    """Named CTA barrier (bar.sync id, thread_count)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {bar_id}, {num_threads};",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Dynamic (M, N, K) Ultra-Skinny-N SIMT Kernel
# ---------------------------------------------------------------------------


class SkinnyNBf16GemmSm100:
    """Fully dynamic (M, N, K) SIMT BF16 GEMM for ultra-skinny N, long K.

    Launches 1 CTA per output row (`grid=(N, 1, 1)`), 448 threads (14 warps),
    256-bit streaming weight loads, SM100/SM103 `fma.rn.f32.bf16`, and fast
    warp+SMEM reduction. Works for any `M >= 1`, `N % 8 == 0`,
    `K % vec_width == 0` with 64-bit tensor addressing.
    """

    def __init__(
        self,
        *,
        block_size: int = 448,
        vec_width: int = 16,
        m_chunk: int = 8,
        use_pdl: bool = True,
    ) -> None:
        if block_size < 32 or block_size % 32 != 0 or block_size > 1024:
            raise ValueError(f"block_size={block_size} must be a multiple of 32 in [32, 1024]")
        if vec_width not in (8, 16):
            raise ValueError(f"vec_width={vec_width} must be 8 or 16")
        if m_chunk < 1 or m_chunk > block_size:
            raise ValueError(f"m_chunk={m_chunk} must be in [1, {block_size}]")
        self.block_size = block_size
        self.num_warps = block_size // 32
        self.vec_width = vec_width
        self.m_chunk = m_chunk
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,       # (M, K) BF16 row-major
        weight: cute.Tensor,  # (N, K) BF16 row-major
        out: cute.Tensor,     # (M, N) BF16 row-major
        stream: cuda.CUstream,
    ) -> None:
        n_total = cute.size(weight, mode=[0])
        copy_x = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=self.vec_width * BFloat16.width,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_w = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=self.vec_width * BFloat16.width,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.kernel(x, weight, out, copy_x, copy_w).launch(
            grid=(n_total, 1, 1),
            block=(self.block_size, 1, 1),
            smem=self.num_warps * self.m_chunk * 4 + 64,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        copy_x: cute.CopyAtom,
        copy_w: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        n_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        m_total = cute.size(x, mode=[0])
        k_total = cute.size(x, mode=[1])
        n_total = cute.size(weight, mode=[0])
        vec_w: cutlass.Constexpr = self.vec_width
        m_chunk: cutlass.Constexpr = self.m_chunk
        num_warps: cutlass.Constexpr = self.num_warps

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        k_i64 = Int64(k_total)
        n_i64 = Int64(n_total)
        w_off = cute.assume(Int64(n_idx) * k_i64, divby=vec_w)
        w_row = cute.make_tensor(
            weight.iterator + w_off,
            cute.make_layout((weight.shape[1],), stride=(1,)),
        )
        w_vecs = cute.zipped_divide(w_row, (vec_w,))
        num_k_vecs = k_total // vec_w
        num_m_blks = (m_total - Int32(1)) // Int32(m_chunk) + Int32(1)
        num_k_blks = (num_k_vecs - Int32(1)) // Int32(self.block_size) + Int32(1)

        w0_regs = cute.make_rmem_tensor(cute.make_layout(vec_w), BFloat16)
        if tidx < num_k_vecs:
            cute.copy(copy_w, w_vecs[None, tidx], w0_regs)

        smem = utils.SmemAllocator()
        partials = smem.allocate_tensor(
            Float32,
            cute.make_layout((num_warps, m_chunk), stride=(m_chunk, 1)),
            byte_alignment=16,
        )

        w_regs = cute.make_rmem_tensor(cute.make_layout(vec_w), BFloat16)
        x_regs = cute.make_rmem_tensor(
            cute.make_layout((m_chunk, vec_w), stride=(vec_w, 1)), BFloat16
        )
        acc = cute.make_rmem_tensor(cute.make_layout(m_chunk), Float32)

        for m_blk in cutlass.range(num_m_blks, unroll=1):
            m_base = m_blk * m_chunk
            acc.fill(0.0)

            # Fast path for K-block 0 using already register-resident w0_regs.
            if tidx < num_k_vecs:
                for mi in cutlass.range_constexpr(m_chunk):
                    row = m_base + mi
                    if row < m_total:
                        x_off = cute.assume(Int64(row) * k_i64, divby=vec_w)
                        x_row = cute.make_tensor(
                            x.iterator + x_off,
                            cute.make_layout((x.shape[1],), stride=(1,)),
                        )
                        x_vecs = cute.zipped_divide(x_row, (vec_w,))
                        cute.copy(copy_x, x_vecs[None, tidx], x_regs[mi, None])
                for mi in cutlass.range_constexpr(m_chunk):
                    row = m_base + mi
                    if row < m_total:
                        a_val = acc[mi]
                        for vi in cutlass.range_constexpr(vec_w):
                            a_val = _fma_f32_bf16(x_regs[mi, vi], w0_regs[vi], a_val)
                        acc[mi] = a_val

            # Remaining K-blocks when K > block_size * vec_w (e.g. K > 7168).
            for k_blk in cutlass.range(1, num_k_blks, unroll=1):
                k_vec = k_blk * self.block_size + tidx
                if k_vec < num_k_vecs:
                    cute.copy(copy_w, w_vecs[None, k_vec], w_regs)
                    for mi in cutlass.range_constexpr(m_chunk):
                        row = m_base + mi
                        if row < m_total:
                            x_off = cute.assume(Int64(row) * k_i64, divby=vec_w)
                            x_row = cute.make_tensor(
                                x.iterator + x_off,
                                cute.make_layout((x.shape[1],), stride=(1,)),
                            )
                            x_vecs = cute.zipped_divide(x_row, (vec_w,))
                            cute.copy(copy_x, x_vecs[None, k_vec], x_regs[mi, None])
                            a_val = acc[mi]
                            for vi in cutlass.range_constexpr(vec_w):
                                a_val = _fma_f32_bf16(x_regs[mi, vi], w_regs[vi], a_val)
                            acc[mi] = a_val

            for mi in cutlass.range_constexpr(m_chunk):
                row = m_base + mi
                if row < m_total:
                    s_val = cute.arch.warp_reduction_sum(acc[mi])
                    with cute.arch.elect_one():
                        partials[warp_idx, mi] = s_val

            cute.arch.sync_threads()

            if tidx < m_chunk:
                row = m_base + tidx
                if row < m_total:
                    total = (
                        partials[None, tidx]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            init_val=Float32(0.0),
                            reduction_profile=0,
                        )
                    )
                    out_off = Int64(row) * n_i64 + Int64(n_idx)
                    out_cell = cute.make_tensor(
                        out.iterator + out_off, cute.make_layout((1,), stride=(1,))
                    )
                    out_cell[0] = Float32(total).to(BFloat16)

            if m_blk + 1 < num_m_blks:
                cute.arch.sync_threads()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# 2. Dynamic (M, N, K) Warp Split-K + Optional Cluster Split-K (cp.async + mma.sync)
# ---------------------------------------------------------------------------

_MMA_M = 16
_MMA_N = 8
_MMA_K = 16
_COMPUTE_WARPS = 4
_A_LOADER_WARPS = 2
_A_LOADER_THREADS = _A_LOADER_WARPS * 32
_MAILBOX_GROUP = 32
_MAILBOX_PADDED_GROUP = 34
_SMEM_CAPACITY_SM100 = 227 * 1024


@dataclasses.dataclass(frozen=True)
class WarpSplitKConfig:
    output_tile: int       # 16 or 32 (N per CTA)
    token_tile: int        # 8, 16, or 32 (M per CTA)
    k_tile: int            # 128 or 256
    stages: int            # ring depth (>= 2 for arbitrary dynamic K)
    split_k: int = 1       # Blackwell cluster split-K: 1, 2, or 4
    b_loader_warps: int = 2


def _partial_offset(feature, token, token_tile: int, output_tile: int):
    tokens_per_group = min(token_tile, _MAILBOX_GROUP)
    group_rows = _MAILBOX_GROUP // tokens_per_group
    feature = feature + (token // _MAILBOX_GROUP) * output_tile
    token = token % _MAILBOX_GROUP
    return (
        (feature % group_rows) * tokens_per_group
        + (feature // group_rows) * _MAILBOX_PADDED_GROUP
        + token
    )


def _a_frag_offset(lane, compute_warp, m_iter, phase, k_tile: int):
    linear = lane % 16 + (lane // 16) * 128 + phase * 256
    row = linear % _MMA_M + m_iter * _MMA_M
    col = linear // _MMA_M + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


def _b_pair_offset(lane, compute_warp, n_iter, pair, token_tile: int, k_tile: int):
    b_atom = lane % 8 + ((lane % 32) // 8) * (token_tile * 8)
    linear = b_atom + pair * 2 * token_tile * 16 + n_iter * 8
    row = linear % token_tile
    col = linear // token_tile + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


def warp_splitk_smem_bytes(cfg: WarpSplitKConfig) -> int:
    def align_up(v: int, a: int) -> int:
        return (v + a - 1) // a * a

    cur = cfg.output_tile * cfg.k_tile * 2 * cfg.stages
    cur = align_up(cur, 1024)
    cur += cfg.token_tile * cfg.k_tile * 2 * cfg.stages
    cur = align_up(cur, 128)
    partial_stride = (cfg.output_tile * cfg.token_tile // _MAILBOX_GROUP) * _MAILBOX_PADDED_GROUP
    cur += _COMPUTE_WARPS * partial_stride * 4
    if cfg.split_k > 1:
        cur = align_up(cur, 128)
        cur += (cfg.split_k - 1) * cfg.output_tile * cfg.token_tile * 4
    cur = align_up(cur, 16)
    cur += (2 * cfg.stages + 2) * 8
    return align_up(cur, 128)


class WarpSplitKBf16GemmSm100:
    """100%-dynamic (M, N, K) warp-specialized cp.async + 4-warp split-K mma.sync
    with optional Blackwell cluster DSMEM split-K (split_k in {1, 2, 4}).

    Hardware `cp.async` `src-size` zero-fill predication handles arbitrary dynamic
    `M >= 1`, `N % 8 == 0`, `K % 8 == 0` with zero OOB reads and zero garbage
    accumulation. Pure `@cute.jit` / `@cute.kernel` for standalone TVM-FFI AOT `.so`.
    """

    def __init__(
        self,
        cfg: WarpSplitKConfig,
        *,
        use_pdl: bool = True,
    ) -> None:
        if cfg.output_tile not in (16, 32):
            raise ValueError(f"output_tile={cfg.output_tile} must be 16 or 32")
        if cfg.token_tile not in (8, 16, 32):
            raise ValueError(f"token_tile={cfg.token_tile} must be 8, 16, or 32")
        if cfg.k_tile not in (128, 256):
            raise ValueError(f"k_tile={cfg.k_tile} must be 128 or 256")
        if cfg.split_k not in (1, 2, 4):
            raise ValueError(f"split_k={cfg.split_k} must be in (1, 2, 4)")
        if cfg.stages < 2 or cfg.stages > 32:
            raise ValueError(f"Dynamic WarpSplitK requires stages in [2, 32], got {cfg.stages}")
        if cfg.b_loader_warps < 1:
            raise ValueError(f"b_loader_warps={cfg.b_loader_warps} must be >= 1")
        if (cfg.token_tile * cfg.k_tile) % (8 * cfg.b_loader_warps * 32) != 0:
            raise ValueError(
                f"token_tile*k_tile={cfg.token_tile * cfg.k_tile} must be divisible by "
                f"8 * b_loader_warps * 32 = {8 * cfg.b_loader_warps * 32}"
            )
        smem_bytes = warp_splitk_smem_bytes(cfg)
        if smem_bytes > _SMEM_CAPACITY_SM100:
            raise ValueError(f"Config {cfg} needs {smem_bytes} B > {_SMEM_CAPACITY_SM100} B SMEM")

        self.cfg = cfg
        self.output_tile = cfg.output_tile
        self.token_tile = cfg.token_tile
        self.k_tile = cfg.k_tile
        self.stages = cfg.stages
        self.split_k = cfg.split_k
        self.b_loader_warps = cfg.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + cfg.b_loader_warps
        self.load_threads = self.compute_warp_base * 32
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        if self.threads > 1024:
            raise ValueError(f"WarpSplitK threads={self.threads} exceeds 1024")
        self.use_pdl = use_pdl
        self.smem_bytes = smem_bytes
        self.tile_elems = cfg.output_tile * cfg.token_tile
        self.values_per_lane = self.tile_elems // 32
        assert self.values_per_lane % 4 == 0

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,       # (M, K) BF16 row-major
        weight: cute.Tensor,  # (N, K) BF16 row-major
        out: cute.Tensor,     # (M, N) BF16 row-major
        stream: cuda.CUstream,
    ) -> None:
        m_total = cute.size(x, mode=[0])
        n_total = cute.size(weight, mode=[0])
        grid_x = (n_total - Int32(1)) // Int32(self.output_tile) + Int32(1)
        grid_y = (m_total - Int32(1)) // Int32(self.token_tile) + Int32(1)
        self.kernel(x, weight, out).launch(
            grid=(grid_x, grid_y, self.split_k),
            block=(self.threads, 1, 1),
            cluster=(1, 1, self.split_k) if self.split_k > 1 else None,
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _issue_weight_tile(
        self,
        sA_ptr,
        w_ptr,
        n_total: Int32,
        k_total: Int32,
        tidx: Int32,
        output_tile_idx: Int32,
        k_tile_idx: Int32,
        stage: Int32,
        policy: Int64,
        with_policy: cutlass.Constexpr,
    ) -> None:
        copy_count: cutlass.Constexpr = self.output_tile * self.k_tile // (8 * _A_LOADER_THREADS)
        k_stride = Int64(k_total)
        last_n = n_total - Int32(1)
        last_k = k_total - Int32(8)
        for copy_idx in cutlass.range_constexpr(copy_count):
            linear = tidx * 8 + copy_idx * _A_LOADER_THREADS * 8
            row = linear // self.k_tile
            col = linear % self.k_tile
            g_row = output_tile_idx * self.output_tile + row
            g_col = k_tile_idx * self.k_tile + col
            in_bounds = (g_row < n_total) & (g_col < k_total)
            safe_row = g_row if g_row < n_total else last_n
            safe_col = g_col if g_col < k_total else last_k
            src_size = Int32(16) if in_bounds else Int32(0)
            dst_off = (
                stage * (self.output_tile * self.k_tile)
                + row * self.k_tile
                + (col ^ ((row % 8) * 8))
            )
            src_off = Int64(safe_row) * k_stride + Int64(safe_col)
            if const_expr(with_policy):
                _cp_async_16_evict_first_pred(sA_ptr + dst_off, w_ptr + src_off, src_size, policy)
            else:
                _cp_async_16_pred(sA_ptr + dst_off, w_ptr + src_off, src_size)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % 32

        if const_expr(self.split_k > 1):
            split_rank = cute.arch.make_warp_uniform(bidz)
        else:
            split_rank = Int32(0)

        m_total = cute.size(x, mode=[0])
        k_total = cute.size(x, mode=[1])
        n_total = cute.size(weight, mode=[0])
        total_k_tiles = (k_total - Int32(1)) // Int32(self.k_tile) + Int32(1)

        if const_expr(self.split_k > 1):
            base_tiles = total_k_tiles // self.split_k
            rem_tiles = total_k_tiles % self.split_k
            extra = Int32(1) if split_rank < rem_tiles else Int32(0)
            prefix_rem = split_rank if split_rank < rem_tiles else rem_tiles
            k_tile_start = split_rank * base_tiles + prefix_rem
            k_tiles_local = base_tiles + extra
        else:
            k_tile_start = Int32(0)
            k_tiles_local = total_k_tiles

        # Shared memory allocations
        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(self.stages * self.output_tile * self.k_tile),
            byte_alignment=1024,
        )
        sB = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(self.stages * self.token_tile * self.k_tile),
            byte_alignment=1024,
        )
        partial_stride: cutlass.Constexpr = (
            (self.output_tile * self.token_tile // _MAILBOX_GROUP) * _MAILBOX_PADDED_GROUP
        )
        partials = smem.allocate_tensor(
            Float32,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            byte_alignment=128,
        )
        cluster_mailbox = partials
        if const_expr(self.split_k > 1):
            cluster_mailbox = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.split_k - 1) * self.tile_elems),
                byte_alignment=128,
            )

        bar_full_arr = smem.allocate_tensor(Int64, cute.make_layout(self.stages), byte_alignment=8)
        bar_empty_arr = smem.allocate_tensor(Int64, cute.make_layout(self.stages), byte_alignment=8)
        bar_reduce_arr = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        bar_reduce = bar_reduce_arr.iterator

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Issue weight K-tile 0 immediately after PDL wait so DRAM fetch overlaps barrier init + sync.
        if warp_idx < _A_LOADER_WARPS:
            if k_tiles_local > 0:
                self._issue_weight_tile(
                    sA.iterator,
                    weight.iterator,
                    n_total,
                    k_total,
                    tidx,
                    output_tile_idx,
                    k_tile_start,
                    Int32(0),
                    Int64(0),
                    False,
                )

        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
            if const_expr(self.split_k > 1):
                if lane_idx == 0:
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            if k_tiles_local > 0:
                weight_policy = _l2_policy_evict_first()
                empty_phase = Int32(1)
                stage = Int32(1)
                _cp_async_mbarrier_arrive_noinc(bar_full)
                for k_local in cutlass.range(1, k_tiles_local, unroll=1):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                    self._issue_weight_tile(
                        sA.iterator,
                        weight.iterator,
                        n_total,
                        k_total,
                        tidx,
                        output_tile_idx,
                        k_tile_start + k_local,
                        stage,
                        weight_policy,
                        True,
                    )
                    _cp_async_mbarrier_arrive_noinc(bar_full + stage)
                    stage = stage + Int32(1)
                    if stage == self.stages:
                        stage = Int32(0)
                        empty_phase = empty_phase ^ Int32(1)
        elif warp_idx < self.compute_warp_base:
            b_loader_threads: cutlass.Constexpr = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count: cutlass.Constexpr = self.token_tile * self.k_tile // (8 * b_loader_threads)
            k_stride = Int64(k_total)
            last_m = m_total - Int32(1)
            last_k = k_total - Int32(8)
            empty_phase = Int32(1)
            stage = Int32(0)
            for k_local in cutlass.range(k_tiles_local, unroll=1):
                cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    g_row = token_tile_idx * self.token_tile + row
                    g_col = (k_tile_start + k_local) * self.k_tile + col
                    in_bounds = (g_row < m_total) & (g_col < k_total)
                    safe_row = g_row if g_row < m_total else last_m
                    safe_col = g_col if g_col < k_total else last_k
                    src_size = Int32(16) if in_bounds else Int32(0)
                    dst_off = (
                        stage * (self.token_tile * self.k_tile)
                        + row * self.k_tile
                        + (col ^ ((row % 8) * 8))
                    )
                    src_off = Int64(safe_row) * k_stride + Int64(safe_col)
                    _cp_async_16_pred(sB.iterator + dst_off, x.iterator + src_off, src_size)
                _cp_async_mbarrier_arrive_noinc(bar_full + stage)
                stage = stage + Int32(1)
                if stage == self.stages:
                    stage = Int32(0)
                    empty_phase = empty_phase ^ Int32(1)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            compute_warp = warp_idx - self.compute_warp_base
            k_phases: cutlass.Constexpr = self.k_tile // (_COMPUTE_WARPS * _MMA_K)
            m_iters: cutlass.Constexpr = self.output_tile // _MMA_M
            n_iters: cutlass.Constexpr = self.token_tile // _MMA_N

            acc = cute.make_rmem_tensor(cute.make_layout(self.values_per_lane), Float32)
            acc.fill(0.0)

            a_offsets = tuple(
                tuple(
                    _a_frag_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile)
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(
                        lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems: cutlass.Constexpr = self.output_tile * self.k_tile
            b_stage_elems: cutlass.Constexpr = self.token_tile * self.k_tile
            full_phase = Int32(0)
            stage = Int32(0)

            for _k_local in cutlass.range(k_tiles_local, unroll=1):
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems

                a_regs = tuple(
                    tuple(
                        _ldmatrix_x4_smem(sA.iterator + (a_base + a_offsets[m_iter][phase]))
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_regs = tuple(
                    tuple(
                        _ldmatrix_x4_smem(sB.iterator + (b_base + b_offsets[n_iter][pair]))
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )

                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_regs[n_iter][phase // 2]
                        b_off = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            ar = a_regs[m_iter][phase]
                            r0, r1, r2, r3 = _mma_m16n8k16_bf16(
                                ar[0],
                                ar[1],
                                ar[2],
                                ar[3],
                                packed_b[b_off],
                                packed_b[b_off + 1],
                                acc[acc_base + 0],
                                acc[acc_base + 1],
                                acc[acc_base + 2],
                                acc[acc_base + 3],
                            )
                            acc[acc_base + 0] = r0
                            acc[acc_base + 1] = r1
                            acc[acc_base + 2] = r2
                            acc[acc_base + 3] = r3

                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bar_empty + stage)
                stage = stage + Int32(1)
                if stage == self.stages:
                    stage = Int32(0)
                    full_phase = full_phase ^ Int32(1)

            # Store 4 compute warps' partials into bank-padded SMEM mailbox.
            for value in cutlass.range_constexpr(self.values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_M
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                off = _partial_offset(feature, token, self.token_tile, self.output_tile)
                partials[compute_warp * partial_stride + off] = acc[value]

            _bar_sync_named(1, _COMPUTE_WARPS * 32)

        # Compute warp 0 reduces the 4 intra-CTA warp partials (+ cluster peers if split_k > 1).
        if warp_idx == self.compute_warp_base:
            vpl: cutlass.Constexpr = self.values_per_lane
            final_acc = cute.make_rmem_tensor(cute.make_layout(vpl), Float32)
            for value in cutlass.range_constexpr(vpl):
                linear = value * 32 + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                off = _partial_offset(feature, token, self.token_tile, self.output_tile)
                total = Float32(0.0)
                for peer_w in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = total + partials[peer_w * partial_stride + off]
                final_acc[value] = total

            if const_expr(self.split_k > 1):
                if split_rank != 0:
                    peer_slot_base = (split_rank - Int32(1)) * self.tile_elems + lane_idx * vpl
                    for i in cutlass.range_constexpr(0, vpl, 4):
                        _st_async_cluster_f32x4(
                            final_acc[i + 0],
                            final_acc[i + 1],
                            final_acc[i + 2],
                            final_acc[i + 3],
                            cluster_mailbox.iterator + (peer_slot_base + i),
                            bar_reduce,
                            Int32(0),
                        )
                else:
                    if lane_idx == 0:
                        expected_bytes = (self.split_k - 1) * self.tile_elems * 4
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, expected_bytes)
                    _mbarrier_wait_cluster(bar_reduce, Int32(0))
                    for peer_cta in cutlass.range_constexpr(self.split_k - 1):
                        peer_base = peer_cta * self.tile_elems + lane_idx * vpl
                        for value in cutlass.range_constexpr(vpl):
                            final_acc[value] = final_acc[value] + cluster_mailbox[peer_base + value]

            if split_rank == 0:
                output_base = output_tile_idx * self.output_tile
                token_base = token_tile_idx * self.token_tile
                n_i64 = Int64(n_total)
                for value in cutlass.range_constexpr(vpl):
                    linear = value * 32 + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    g_tok = token_base + token
                    g_feat = output_base + feature
                    if (g_tok < m_total) & (g_feat < n_total):
                        out_off = Int64(g_tok) * n_i64 + Int64(g_feat)
                        out_cell = cute.make_tensor(
                            out.iterator + out_off, cute.make_layout((1,), stride=(1,))
                        )
                        out_cell[0] = final_acc[value].to(BFloat16)

        if const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


# ---------------------------------------------------------------------------
# 3. Dynamic (M, N, K) SM100/SM103 tcgen05 + TMA + Cluster Split-K
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Tcgen05SplitKConfig:
    cta_m: int = 64        # N-dimension tile (weight rows per CTA: 64 or 128)
    cta_n: int = 32        # M-dimension tile (tokens per CTA: 32, 64, or 128)
    cta_k: int = 128       # K per stage (64 or 128)
    ab_stages: int = 8     # TMA pipeline depth
    split_k: int = 1       # Cluster split-K (1, 2, or 4)


class Tcgen05SplitKBf16GemmSm100:
    """100%-dynamic (M, N, K) SM100/SM103 `tcgen05` + TMA + cluster DSMEM split-K.

    Maps kernel-A = weight `[N, K]` (with L2 `evict_first` TMA cache policy),
    kernel-B = activation `x [M, K]`, kernel-C = `out^T [N, M]` (M-major, which
    is physically identical to row-major `out [M, N]`). Hardware TMA handles all
    dynamic OOB zero-fills and store predication for arbitrary `M >= 1`,
    `N % 8 == 0`, `K % 8 == 0`.
    """

    def __init__(
        self,
        cfg: Tcgen05SplitKConfig,
        *,
        use_pdl: bool = True,
    ) -> None:
        if cfg.split_k not in (1, 2, 4):
            raise ValueError(f"split_k={cfg.split_k} must be in (1, 2, 4)")
        if cfg.ab_stages < 2:
            raise ValueError(f"Dynamic Tcgen05SplitK requires ab_stages >= 2, got {cfg.ab_stages}")
        tile_elems = cfg.cta_m * cfg.cta_n
        est_smem = (
            (cfg.cta_m + cfg.cta_n) * cfg.cta_k * 2 * cfg.ab_stages
            + tile_elems * 2
            + ((cfg.split_k - 1) * tile_elems * 4 if cfg.split_k > 1 else 0)
            + 2048
        )
        if est_smem > _SMEM_CAPACITY_SM100:
            raise ValueError(
                f"Tcgen05SplitK config {cfg} needs ~{est_smem} B > {_SMEM_CAPACITY_SM100} B SMEM"
            )

        self.cfg = cfg
        self.cta_m = cfg.cta_m
        self.cta_n = cfg.cta_n
        self.cta_k = cfg.cta_k
        self.mma_tiler = (cfg.cta_m, cfg.cta_n, cfg.cta_k)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.num_ab_stage = cfg.ab_stages
        self.num_acc_stage = 1
        self.num_c_stage = 1
        self.split_k = cfg.split_k
        self.use_pdl = use_pdl
        self.use_2cta_instrs = False
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = Float32
        self.a_dtype = BFloat16
        self.b_dtype = BFloat16
        self.c_dtype = BFloat16

        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 6 * 32
        self.epilog_threads = 4 * 32
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2

        self.tile_elems = tile_elems
        assert (self.tile_elems // self.epilog_threads) % 4 == 0

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,       # (M, K) BF16 row-major
        weight: cute.Tensor,  # (N, K) BF16 row-major
        out: cute.Tensor,     # (M, N) BF16 row-major
        stream: cuda.CUstream,
    ) -> None:
        m_dim = cute.size(x, mode=[0])
        k_dim = cute.size(x, mode=[1])
        n_dim = cute.size(weight, mode=[0])

        # Kernel-A = weight (N, K, 1) K-major
        # Kernel-B = x      (M, K, 1) K-major
        # Kernel-C = out^T  (N, M, 1) stride (1, N, 0) (M-major == row-major [M, N])
        mA = cute.make_tensor(
            weight.iterator,
            cute.make_layout((n_dim, k_dim, 1), stride=(k_dim, 1, 0)),
        )
        mB = cute.make_tensor(
            x.iterator,
            cute.make_layout((m_dim, k_dim, 1), stride=(k_dim, 1, 0)),
        )
        mC = cute.make_tensor(
            out.iterator,
            cute.make_layout((n_dim, m_dim, 1), stride=(1, n_dim, 0)),
        )

        self.a_major_mode = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(mC)

        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )

        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        epi_tile = (self.cta_m, self.cta_n)
        c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, epi_tile, self.num_c_stage
        )

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)),
            (tiled_mma.thr_id.shape,),
        )
        a_smem_one = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_one = cute.slice_(b_smem_layout_staged, (None, None, None, 0))

        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mA,
            a_smem_one,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mB,
            b_smem_one,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        epi_smem_one = cute.select(c_smem_layout_staged, mode=[0, 1])
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mC,
            epi_smem_one,
            epi_tile,
        )

        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)
        self.num_tma_load_bytes = a_bytes + b_bytes

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch="sm_100")

        grid_x = (n_dim - Int32(1)) // Int32(self.cta_m) + Int32(1)
        grid_y = (m_dim - Int32(1)) // Int32(self.cta_n) + Int32(1)

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            a_smem_layout_staged,
            b_smem_layout_staged,
            c_smem_layout_staged,
            epi_tile,
            k_dim,
        ).launch(
            grid=(grid_x, grid_y, self.split_k),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, self.split_k) if self.split_k > 1 else None,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        k_dim: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        m_tile_idx, n_tile_idx, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if const_expr(self.split_k > 1):
            split_rank = cute.arch.make_warp_uniform(bidz)
        else:
            split_rank = Int32(0)

        total_k_tiles = (k_dim - Int32(1)) // Int32(self.cta_k) + Int32(1)

        if const_expr(self.split_k > 1):
            base_tiles = total_k_tiles // self.split_k
            rem_tiles = total_k_tiles % self.split_k
            extra = Int32(1) if split_rank < rem_tiles else Int32(0)
            prefix_rem = split_rank if split_rank < rem_tiles else rem_tiles
            k_tile_start = split_rank * base_tiles + prefix_rem
            k_tiles_local = base_tiles + extra
        else:
            k_tile_start = Int32(0)
            k_tiles_local = total_k_tiles

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_acc_stage * 2]
            reduce_mbar_ptr: Int64
            tmem_holding_buf: Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        cluster_layout_1x1 = cute.tiled_divide(
            cute.make_layout((1, 1, 1)),
            (tiled_mma.thr_id.shape,),
        )

        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_1x1,
            defer_sync=True,
        ).make_participants()

        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id)
            ),
            cta_layout_vmnk=cluster_layout_1x1,
            defer_sync=True,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=False,
        )

        if const_expr(self.split_k > 1):
            if tidx == 0:
                cute.arch.mbarrier_init(storage.reduce_mbar_ptr.ptr, 1)

        cute.arch.mbarrier_init_fence()
        if const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sC = smem.allocate_tensor(
            element_type=self.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )
        mailbox = sA  # unused when split_k == 1
        if const_expr(self.split_k > 1):
            mailbox = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.split_k - 1) * self.tile_elems),
                byte_alignment=128,
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        if const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # ---- TMA producer warp ----
        if warp_idx == self.tma_warp_id:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            tAgA_slice = tAgA[(None, m_tile_idx, None, 0)]
            tBgB_slice = tBgB[(None, n_tile_idx, None, 0)]
            weight_policy = _l2_policy_evict_first()

            ab_producer.reset()
            if k_tiles_local > 0:
                peek_empty = ab_producer.try_acquire()
                for k_local in cutlass.range(k_tiles_local, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_empty)
                    k_global = k_tile_start + k_local
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k_global)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        cache_policy=weight_policy,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k_global)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
                    peek_empty = cutlass.Boolean(1)
                    if k_local + 1 < k_tiles_local:
                        peek_empty = ab_producer.try_acquire()

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            ab_producer.tail()

        # ---- MMA warp ----
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc = tCtAcc_base[(None, None, None, 0)]

            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            acc_pipeline.producer_acquire(acc_producer_state)

            ab_consumer.reset()
            if k_tiles_local > 0:
                peek_full = ab_consumer.try_wait()
                for k_local in cutlass.range(k_tiles_local, unroll=1):
                    handle = ab_consumer.wait_and_advance(peek_full)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_local != 0)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, None, handle.index)],
                        tCrB[(None, None, None, handle.index)],
                        tCtAcc,
                    )
                    handle.release()
                    peek_full = cutlass.Boolean(1)
                    if k_local + 1 < k_tiles_local:
                        peek_full = ab_consumer.try_wait()

            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        # ---- Epilogue warps (0..3) ----
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            tCgC_xf = gemm_sm100.transform_partitioned_tensor_layout(tCgC)
            tCtAcc_xf = gemm_sm100.transform_partitioned_tensor_layout(tCtAcc_base)

            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = gemm_sm100.epilogue_tmem_copy_and_partition(
                self, tidx, tCtAcc_xf, tCgC_xf, epi_tile, False
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = gemm_sm100.epilogue_smem_copy_and_partition(
                self, tiled_copy_t2r, tTR_rC, tidx, sC
            )

            tCgC_epi = cute.flat_divide(tCgC_xf, epi_tile)
            bSG_sC, bSG_gC_part = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(tCgC_epi, 0, 2),
            )
            bSG_gC = bSG_gC_part[(None, 0, 0, m_tile_idx, n_tile_idx, 0)]

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            acc_pipeline.consumer_wait(acc_consumer_state)

            if k_tiles_local > 0:
                tTR_tAcc = tTR_tAcc_base[(None, None, None, 0, 0, 0)]
                cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            else:
                tTR_rAcc.fill(0.0)

            epilog_sync_barrier = pipeline.NamedBarrier(
                barrier_id=self.epilog_sync_bar_id,
                num_threads=self.epilog_threads,
            )
            epilog_sync_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)

            # Cluster DSMEM split-K reduction in FP32.
            if const_expr(self.split_k > 1):
                rAcc_flat = cute.make_tensor(
                    tTR_rAcc.iterator,
                    cute.make_layout(cute.size(tTR_rAcc)),
                )
                vpt: cutlass.Constexpr = cute.size(tTR_rAcc)
                vpp: cutlass.Constexpr = self.epilog_threads * vpt
                if split_rank != 0:
                    base_off = (split_rank - Int32(1)) * vpp + tidx * vpt
                    for i in cutlass.range_constexpr(0, vpt, 4):
                        _st_async_cluster_f32x4(
                            rAcc_flat[i + 0],
                            rAcc_flat[i + 1],
                            rAcc_flat[i + 2],
                            rAcc_flat[i + 3],
                            mailbox.iterator + (base_off + i),
                            storage.reduce_mbar_ptr.ptr,
                            Int32(0),
                        )
                else:
                    if tidx == 0:
                        expected_bytes = (self.split_k - 1) * vpp * 4
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            storage.reduce_mbar_ptr.ptr, expected_bytes
                        )
                    _mbarrier_wait_cluster(storage.reduce_mbar_ptr.ptr, Int32(0))
                    for peer_cta in cutlass.range_constexpr(self.split_k - 1):
                        peer_off = peer_cta * vpp + tidx * vpt
                        for i in cutlass.range_constexpr(vpt):
                            rAcc_flat[i] = rAcc_flat[i] + mailbox[peer_off + i]

            if split_rank == 0:
                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                tRS_rC.store(acc_vec.to(self.c_dtype))
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, 0)])
                cute.arch.fence_proxy("async.shared", space="cta")
                epilog_sync_barrier.arrive_and_wait()
                if warp_idx == self.epilogue_warp_id[0]:
                    cute.copy(tma_atom_c, bSG_sC[(None, 0)], bSG_gC)
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                epilog_sync_barrier.arrive_and_wait()

            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        if const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


# ---------------------------------------------------------------------------
# AOT Compilation Entry Points (100% dynamic SymInt M, N, K + TVM-FFI)
# ---------------------------------------------------------------------------


def _make_dynamic_mnk_fake_args():
    m_sym = cute.sym_int32(divisibility=1)
    n_sym = cute.sym_int32(divisibility=8)
    k_sym = cute.sym_int32(divisibility=8)
    fake_x = make_fake_tensor(BFloat16, (m_sym, k_sym), stride=(k_sym, 1), assumed_align=16)
    fake_w = make_fake_tensor(BFloat16, (n_sym, k_sym), stride=(k_sym, 1), assumed_align=16)
    fake_o = make_fake_tensor(BFloat16, (m_sym, n_sym), stride=(n_sym, 1), assumed_align=16)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return fake_x, fake_w, fake_o, fake_stream


def compile_skinny_n_bf16_gemm_sm100(
    arch_tag: str,
    *,
    block_size: int = 448,
    vec_width: int = 16,
    m_chunk: int = 8,
    use_pdl: bool = True,
) -> Any:
    """Compile dynamic (M, N, K) SkinnyNBf16GemmSm100 with TVM-FFI ABI."""
    m_sym = cute.sym_int32(divisibility=1)
    n_sym = cute.sym_int32(divisibility=8)
    k_sym = cute.sym_int32(divisibility=vec_width)
    align_bytes = vec_width * 2
    fake_x = make_fake_tensor(BFloat16, (m_sym, k_sym), stride=(k_sym, 1), assumed_align=align_bytes)
    fake_w = make_fake_tensor(BFloat16, (n_sym, k_sym), stride=(k_sym, 1), assumed_align=align_bytes)
    fake_o = make_fake_tensor(BFloat16, (m_sym, n_sym), stride=(n_sym, 1), assumed_align=16)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        SkinnyNBf16GemmSm100(
            block_size=block_size,
            vec_width=vec_width,
            m_chunk=m_chunk,
            use_pdl=use_pdl,
        ),
        fake_x,
        fake_w,
        fake_o,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag} --ptxas-options -maxrregcount=255",
    )


def compile_warp_splitk_bf16_gemm_sm100(
    arch_tag: str,
    *,
    cfg: WarpSplitKConfig,
    use_pdl: bool = True,
) -> Any:
    """Compile dynamic (M, N, K) WarpSplitKBf16GemmSm100 with TVM-FFI ABI."""
    fake_x, fake_w, fake_o, fake_stream = _make_dynamic_mnk_fake_args()
    return cute.compile(
        WarpSplitKBf16GemmSm100(cfg=cfg, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_o,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_tcgen05_splitk_bf16_gemm_sm100(
    arch_tag: str,
    *,
    cfg: Tcgen05SplitKConfig,
    use_pdl: bool = True,
) -> Any:
    """Compile dynamic (M, N, K) Tcgen05SplitKBf16GemmSm100 with TVM-FFI ABI."""
    fake_x, fake_w, fake_o, fake_stream = _make_dynamic_mnk_fake_args()
    return cute.compile(
        Tcgen05SplitKBf16GemmSm100(cfg=cfg, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_o,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )
