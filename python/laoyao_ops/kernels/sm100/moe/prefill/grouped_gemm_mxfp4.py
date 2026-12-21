"""Blackwell SM100/SM103 CuTe DSL AOT kernel for `mxfp4_grouped_gemm_prefill`.

Contiguous varlen `MXFP8 (E4M3FN + UE8M0) A x MXFP4 (E2M1FN + UE8M0) B -> BF16 D`
Grouped GEMM using Blackwell `tcgen05.MmaMXF8F6F4Op`, TMA hardware 4-bit unpack
(`U4_UNPACK_U8` -> `b4x16_p64`), direct `Cp4x32x128bOp` UTCCP scale-factor copies
from pre-swizzled `SWIZZLE_32_4_4` GMEM (zero SF-transpose warp), 3-stage TMEM
accumulators, adaptive L2 cache eviction policy (`EVICT_FIRST` on read-once weights),
O(1) tail-active check with 192-thread parallel `m_indices` trimming, and PDL.

Every 128-row block `bm in [0, M_total // 128)` owns a single local expert ID
`e = m_indices[bm * 128]`:
- If `e < 0`: skipped in O(1) with zero TMA loads, zero MMAs, and zero HBM writes to
  `out` (critical for CUDA Graph static-padded EP/TP shapes where trailing blocks are
  unused). Callers must treat rows with `m_indices < 0` as undefined.
- If `0 <= e < E`: computes `out[bm*128:(bm+1)*128, :] = bf16(dequant(A_bm) @ dequant(W_e).T)`
  with FP32 TMEM accumulation and round-to-nearest-even BF16 conversion.

Specializations (`op_name="mxfp4_grouped_gemm_prefill"`):
- `bn=128`: universal 1-CTA path supporting any `N >= 128, N % 128 == 0`
  (`CtaGroup.ONE`, `128x128x128`, 3-stage TMEM acc, 6-stage AB+SF SMEM ring,
  overlapped 2-stage BF16 TMA-Store epilogue).
- `bn=256`: wide-N 2-CTA Swap-AB fast path supporting any `N >= 256, N % 256 == 0`
  (`CtaGroup.TWO`, `cluster=(2, 1, 1)`, `256x128x128` Swap-AB with `W` FP4 as A and
  `X` FP8 as B, 3-stage TMEM acc, 8-stage AB+SF SMEM ring, `16x256b` + `stmatrix.trans`
  2-stage BF16 TMA-Store epilogue; covers all Kimi K3.1 Pro TP8 & EP8 FC1/FC2 shapes:
  `N = 768, 3584, 6144`).

Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
    fn(
        x_fp8_u8,   # 2D contiguous [M_total, K] uint8 (view of float8_e4m3fn),
                    # M_total % 128 == 0, K >= 128, K % 128 == 0, 16B aligned
        x_sf_u8,    # 1D contiguous [M_total * (K // 32)] uint8 (SWIZZLE_32_4_4), 16B aligned
        w_fp4_u8,   # 3D contiguous [E, N, K // 2] uint8 (packed E2M1FN: lo=even, hi=odd),
                    # E >= 1, N % bn == 0, K % 128 == 0, 16B aligned
        w_sf_u8,    # 1D contiguous [E * N * (K // 32)] uint8 (per-expert SWIZZLE_32_4_4),
                    # 16B aligned
        m_indices,  # 1D contiguous [M_total] int32, 4B aligned
        out,        # 2D contiguous [M_total, N] bfloat16, 16B aligned
    )
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu as nvgpu
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as cute_utils
import cutlass.utils.blackwell_helpers as bh
import cutlass.utils.blockscaled_layout as bsl
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float8E8M0FNU,
    Float32,
    Int16,
    Int32,
    Int64,
    Uint8,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import ptr_to_i64

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
)

_TILE_M = 128
_TILE_K = 128
_MMA_K = 32
_SF_VEC_SIZE = 32
_NUM_THREADS = 192  # Warps 0..3: Epilogue (128t), Warp 4: MMA+UTCCP, Warp 5: TMA Producer
_NUM_WARPS = _NUM_THREADS // 32
_EPI_THREADS = 128
_EPI_WARPS = 4
_TMEM_BARRIER_THREADS = 160  # Warps 0..4 (TMA Producer Warp 5 never touches TMEM)
_MMA_WARP_ID = 4
_TMA_WARP_ID = 5
_B300_NUM_SMS = 148
_TMEM_ALLOC_COLS = 512

# Blackwell SM100/SM103 TMA L2 cache eviction priority descriptors (CacheHintSm100)
_L2_EVICT_NORMAL = 0x1000000000000000
_L2_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def _load_i32_coherent(ptr_addr: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent L2 32-bit global load (no `.nc`) safe for dynamic CUDA Graph `m_indices`."""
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
def _max_i32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    val = llvm.inline_asm(
        Int32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "max.s32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@cute.jit
def _warp_reduce_max_i32(v: Int32) -> Int32:
    for shift in cutlass.range_constexpr(4, -1, -1):
        v = _max_i32(v, cute.arch.shuffle_sync_bfly(v, 1 << shift))
    return v


@cute.jit
def _compute_eff_m_blocks(
    base_m_indices: Int64,
    num_m_blocks: Int32,
    tidx: Int32,
    warp_idx: Int32,
    lane: Int32,
    s_wmax: cute.Tensor,
) -> Int32:
    """Return `1 + max{bm : m_indices[bm*128] >= 0}` in O(1) when tail is active, else parallel scan."""
    eff_m_blocks = num_m_blocks
    last_e = _load_i32_coherent(base_m_indices + Int64(num_m_blocks - Int32(1)) * Int64(512))
    if last_e < Int32(0):
        local_max = Int32(-1)
        scan_i = tidx
        while scan_i < num_m_blocks:
            ev = _load_i32_coherent(base_m_indices + Int64(scan_i) * Int64(512))
            if ev >= Int32(0):
                local_max = scan_i
            scan_i = scan_i + Int32(_NUM_THREADS)
        w_max = _warp_reduce_max_i32(local_max)
        if lane == Int32(0):
            s_wmax[warp_idx] = w_max
        cute.arch.barrier()
        b_max = s_wmax[0]
        for wi in cutlass.range_constexpr(1, _NUM_WARPS):
            b_max = _max_i32(b_max, s_wmax[wi])
        eff_m_blocks = b_max + Int32(1)
    return eff_m_blocks


class Mxfp4GroupedGemmPrefillSm100:
    """Universal 1-CTA (`128x128x128`) Blackwell SM100/SM103 MXFP8 x MXFP4 -> BF16 Grouped GEMM."""

    def __init__(
        self,
        *,
        bn: int = 128,
        ab_stages: int = 6,
        acc_stages: int = 3,
        epi_n: int = 32,
        epi_stages: int = 2,
        num_sms: int = _B300_NUM_SMS,
        use_pdl: bool = True,
    ) -> None:
        if bn != 128:
            raise ValueError(f"Mxfp4GroupedGemmPrefillSm100 supports bn=128, got bn={bn}")
        if epi_n not in (32, 64) or (bn % epi_n) != 0:
            raise ValueError(f"Invalid epi_n={epi_n} for bn={bn}")
        if epi_stages < 1 or (bn // epi_n) % epi_stages != 0:
            raise ValueError(f"epi_stages={epi_stages} must divide bn // epi_n={bn // epi_n}")

        self.bn = int(bn)
        self.ab_stages = int(ab_stages)
        self.acc_stages = int(acc_stages)
        self.epi_n = int(epi_n)
        self.epi_stages = int(epi_stages)
        self.num_sms = int(num_sms)
        self.use_pdl = bool(use_pdl)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_tiler_mnk = (_TILE_M, self.bn, _TILE_K)
        self.epi_tile = (_TILE_M, self.epi_n)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_d: cute.CopyAtom,
        mD_mn: cute.Tensor,
        m_indices: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        d_smem_layout_staged: cute.ComposedLayout,
        num_m_blocks: Int32,
        num_n_blocks: Int32,
        num_k_tiles: Int32,
        grid_size: Int32,
        fdd_n: cute.FastDivmodDivisorV2,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)

        ab_stages = self.ab_stages
        acc_stages = self.acc_stages
        epi_stages = self.epi_stages

        @cute.struct
        class SharedStorage:
            ab_mbar_ptr: cute.struct.MemRange[Int64, ab_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[Int64, acc_stages * 2]
            warp_max_bm: cute.struct.MemRange[Int32, 8]
            tmem_holding_buf: Int32

        smem = _SmemAllocator()
        storage = smem.allocate(SharedStorage)

        sA = smem.allocate_tensor(
            element_type=Float8E4M3FN,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        # MmaMXF8F6F4Op with E2M1 B unpacks into b4x16_p64 (1 byte per element in SMEM).
        sB = smem.allocate_tensor(
            element_type=Uint8,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=Float8E8M0FNU,
            layout=sfa_smem_layout_staged,
            byte_alignment=128,
        )
        sSFB = smem.allocate_tensor(
            element_type=Float8E8M0FNU,
            layout=sfb_smem_layout_staged,
            byte_alignment=128,
        )
        sD = smem.allocate_tensor(
            element_type=BFloat16,
            layout=d_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=d_smem_layout_staged.inner,
        )

        tma_tx_bytes = (
            cute.size_in_bytes(Float8E4M3FN, cute.slice_(a_smem_layout_staged, (None, None, None, 0)))
            + cute.size_in_bytes(Float4E2M1FN, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
            + cute.size_in_bytes(
                Float8E8M0FNU,
                cute.filter_zeros(cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))),
            )
            + cute.size_in_bytes(
                Float8E8M0FNU,
                cute.filter_zeros(cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))),
            )
        )

        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=tma_tx_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _EPI_WARPS),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        tma_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=epi_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=_TMEM_BARRIER_THREADS)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=_EPI_THREADS)
        tmem = cute_utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
        )

        if warp_idx == Int32(_TMA_WARP_ID):
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
        elif warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_d)

        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        base_m_indices = ptr_to_i64(m_indices.iterator)
        s_wmax = cute.make_tensor(storage.warp_max_bm.data_ptr(), cute.make_layout((8,)))
        eff_m_blocks = _compute_eff_m_blocks(
            base_m_indices, num_m_blocks, tidx, warp_idx, lane, s_wmax
        )
        eff_total_tiles = eff_m_blocks * num_n_blocks

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None)
        )
        gD_mn = cute.local_tile(mD_mn, (_TILE_M, self.bn), (None, None))

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma.partition_B(gSFB_nkl)

        acc_shape = tiled_mma.partition_shape_C((_TILE_M, self.bn))
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, acc_stages))

        # -------------------------------------------------------------------
        # Role 1: TMA Producer Warp (Warp 5 — bypasses TMEM alloc barrier)
        # -------------------------------------------------------------------
        if warp_idx == Int32(_TMA_WARP_ID):
            cta_layout = cute.make_layout(1)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_atom_sfa, 0, cta_layout, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
            )
            tAsSFA = cute.filter_zeros(tAsSFA)
            tAgSFA = cute.filter_zeros(tAgSFA)

            tBsSFB, tBgSFB = cpasync.tma_partition(
                tma_atom_sfb, 0, cta_layout, cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3)
            )
            tBsSFB = cute.filter_zeros(tBsSFB)
            tBgSFB = cute.filter_zeros(tBgSFB)

            ab_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, ab_stages
            )

            tile_idx = bidx
            while tile_idx < eff_total_tiles:
                bm, bn = divmod(tile_idx, fdd_n)
                e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                if e >= Int32(0):
                    # Per-block adjacent-expert L2 retention: retain hot multi-block experts' weights
                    # while streaming single-block read-once experts past L2 (handles skewed routing!).
                    bm_prev = bm - Int32(1) if bm > Int32(0) else Int32(0)
                    bm_next = (
                        bm + Int32(1)
                        if (bm + Int32(1)) < eff_m_blocks
                        else (eff_m_blocks - Int32(1))
                    )
                    e_prev = _load_i32_coherent(base_m_indices + Int64(bm_prev) * Int64(512))
                    e_next = _load_i32_coherent(base_m_indices + Int64(bm_next) * Int64(512))
                    w_reused = (
                        ((bm > Int32(0)) and (e_prev == e))
                        or (((bm + Int32(1)) < eff_m_blocks) and (e_next == e))
                        or (num_k_tiles <= Int32(4))
                    )
                    policy_w = Int64(_L2_EVICT_NORMAL) if w_reused else Int64(_L2_EVICT_FIRST)

                    tAgA_tile = tAgA[(None, bm, None, 0)]
                    tAgSFA_tile = tAgSFA[(None, bm, None, 0)]
                    tBgB_tile = tBgB[(None, bn, None, e)]
                    tBgSFB_tile = tBgSFB[(None, bn, None, e)]

                    for k_tile in cutlass.range(0, num_k_tiles, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_prod_state)
                        stage = ab_prod_state.index
                        mbar_ptr = ab_pipeline.producer_get_barrier(ab_prod_state)
                        cute.copy(
                            tma_atom_a, tAgA_tile[(None, k_tile)], tAsA[(None, stage)],
                            tma_bar_ptr=mbar_ptr,
                        )
                        cute.copy(
                            tma_atom_b, tBgB_tile[(None, k_tile)], tBsB[(None, stage)],
                            tma_bar_ptr=mbar_ptr, cache_policy=policy_w,
                        )
                        cute.copy(
                            tma_atom_sfa, tAgSFA_tile[(None, k_tile)], tAsSFA[(None, stage)],
                            tma_bar_ptr=mbar_ptr,
                        )
                        cute.copy(
                            tma_atom_sfb, tBgSFB_tile[(None, k_tile)], tBsSFB[(None, stage)],
                            tma_bar_ptr=mbar_ptr, cache_policy=policy_w,
                        )
                        ab_prod_state.advance()

                tile_idx = tile_idx + grid_size

            ab_pipeline.producer_tail(ab_prod_state)

        # -------------------------------------------------------------------
        # Role 2: MMA + UTCCP Warp (Warp 4)
        # -------------------------------------------------------------------
        elif warp_idx == Int32(_MMA_WARP_ID):
            tmem.wait_for_alloc()
            mma_tmem_base = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(mma_tmem_base, tCtAcc_fake.layout)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_k_blocks = cute.size(tCrA, mode=[2])

            sfa_tmem_layout = bsl.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler_mnk,
                _SF_VEC_SIZE,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            sfb_tmem_layout = bsl.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler_mnk,
                _SF_VEC_SIZE,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )

            sfa_col_base = self.bn * acc_stages
            sfb_col_base = ((sfa_col_base + 4 + 15) // 16) * 16

            tCtSFA_single = cute.make_tensor(
                cute.recast_ptr(mma_tmem_base + sfa_col_base, dtype=Float8E8M0FNU),
                sfa_tmem_layout,
            )
            tCtSFB_single = cute.make_tensor(
                cute.recast_ptr(mma_tmem_base + sfb_col_base, dtype=Float8E8M0FNU),
                sfb_tmem_layout,
            )

            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(self.cta_group), Float8E8M0FNU
            )
            tiled_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_single)
            thr_s2t_sfa = tiled_s2t_sfa.get_slice(0)
            tCsSFA_s2t_desc = tcgen05.get_s2t_smem_desc_tensor(
                tiled_s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(sSFA))
            )
            tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA_single))

            tiled_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_single)
            thr_s2t_sfb = tiled_s2t_sfb.get_slice(0)
            tCsSFB_s2t_desc = tcgen05.get_s2t_smem_desc_tensor(
                tiled_s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(sSFB))
            )
            tCtSFB_s2t = thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_single))

            ab_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, ab_stages
            )
            acc_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, acc_stages
            )

            tile_idx = bidx
            while tile_idx < eff_total_tiles:
                bm, bn = divmod(tile_idx, fdd_n)
                e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                if e >= Int32(0):
                    acc_pipeline.producer_acquire(acc_prod_state)
                    tCtAcc_cur = tCtAcc[(None, None, None, acc_prod_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                    for k_tile in cutlass.range(0, num_k_tiles, 1, unroll=1):
                        ab_pipeline.consumer_wait(ab_cons_state)
                        stage = ab_cons_state.index

                        cute.copy(
                            tiled_s2t_sfa,
                            tCsSFA_s2t_desc[(None, None, None, None, stage)],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            tiled_s2t_sfb,
                            tCsSFB_s2t_desc[(None, None, None, None, stage)],
                            tCtSFB_s2t,
                        )

                        for kb in cutlass.range_constexpr(num_k_blocks):
                            tiled_mma.set(
                                tcgen05.Field.SFA, tCtSFA_single[(None, None, kb)].iterator
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB, tCtSFB_single[(None, None, kb)].iterator
                            )
                            cute.gemm(
                                tiled_mma,
                                tCtAcc_cur,
                                tCrA[(None, None, kb, stage)],
                                tCrB[(None, None, kb, stage)],
                                tCtAcc_cur,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        ab_pipeline.consumer_release(ab_cons_state)
                        ab_cons_state.advance()

                    acc_pipeline.producer_commit(acc_prod_state)
                    acc_prod_state.advance()

                tile_idx = tile_idx + grid_size

            acc_pipeline.producer_tail(acc_prod_state)

        # -------------------------------------------------------------------
        # Role 3: Epilogue Warps (Warps 0..3, 128 threads)
        # -------------------------------------------------------------------
        else:
            tmem.allocate(_TMEM_ALLOC_COLS)
            tmem.wait_for_alloc()
            epi_tmem_base = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(epi_tmem_base, tCtAcc_fake.layout)

            copy_atom_t2r = bh.get_tmem_load_op(
                (_TILE_M, self.bn),
                cute_utils.LayoutEnum.ROW_MAJOR,
                BFloat16,
                Float32,
                self.epi_tile,
                False,
            )
            tCtAcc_0_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, 0)], self.epi_tile)
            tiled_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc_0_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)

            copy_atom_r2s = bh.get_smem_store_op(
                cute_utils.LayoutEnum.ROW_MAJOR, BFloat16, Float32, tiled_t2r
            )
            tiled_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_t2r)
            thr_r2s = tiled_r2s.get_slice(tidx)

            num_epi_subtiles = self.bn // self.epi_n
            tTR_sD_shape = thr_t2r.partition_D(sD[(None, None, 0)]).shape
            tTR_rAcc = cute.make_rmem_tensor(tTR_sD_shape, Float32)
            tTR_rD = cute.make_rmem_tensor(tTR_sD_shape, BFloat16)
            tRS_rD = thr_r2s.retile(tTR_rD)
            tRS_sD = thr_r2s.partition_D(sD)

            cta_layout = cute.make_layout(1)
            sD_for_tma = cute.group_modes(sD, 0, 2)

            acc_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, acc_stages
            )

            tile_idx = bidx
            while tile_idx < eff_total_tiles:
                bm, bn = divmod(tile_idx, fdd_n)
                e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                if e >= Int32(0):
                    gD_epi = cute.flat_divide(gD_mn[(None, None, bm, bn)], self.epi_tile)
                    bSG_sD, bSG_gD = cpasync.tma_partition(
                        tma_atom_d, 0, cta_layout, sD_for_tma, cute.group_modes(gD_epi, 0, 2)
                    )

                    acc_pipeline.consumer_wait(acc_cons_state)
                    tCtAcc_cur_epi = cute.flat_divide(
                        tCtAcc[((None, None), 0, 0, acc_cons_state.index)], self.epi_tile
                    )
                    tTR_tAcc = thr_t2r.partition_S(tCtAcc_cur_epi)

                    for sub in cutlass.range_constexpr(num_epi_subtiles):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, sub)], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        tTR_rD.store(tTR_rAcc.load().to(BFloat16))

                        if cutlass.const_expr(sub == num_epi_subtiles - 1):
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_cons_state)
                            acc_cons_state.advance()

                        if warp_idx == Int32(0):
                            with cute.arch.elect_one():
                                tma_store_pipeline.producer_acquire()
                        epi_barrier.arrive_and_wait()

                        buf = sub % epi_stages
                        cute.copy(tiled_r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()

                        if warp_idx == Int32(0):
                            cute.copy(tma_atom_d, bSG_sD[(None, buf)], bSG_gD[(None, 0, sub)])
                            with cute.arch.elect_one():
                                tma_store_pipeline.producer_commit()

                tile_idx = tile_idx + grid_size

            tmem.relinquish_alloc_permit()
            epi_barrier.arrive_and_wait()
            tmem.free(epi_tmem_base)

            if cutlass.const_expr(self.use_pdl):
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.griddepcontrol_launch_dependents()
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    tma_store_pipeline.producer_tail()

    @cute.jit
    def __call__(
        self,
        x_fp8_u8: cute.Tensor,
        x_sf_u8: cute.Tensor,
        w_fp4_u8: cute.Tensor,
        w_sf_u8: cute.Tensor,
        m_indices: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = x_fp8_u8.shape[0]
        K = x_fp8_u8.shape[1]
        E = w_fp4_u8.shape[0]
        N = w_fp4_u8.shape[1]

        if M > Int32(0):
            mA_mkl = cute.make_tensor(
                cute.recast_ptr(x_fp8_u8.iterator, dtype=Float8E4M3FN),
                cute.make_layout((M, K, 1), stride=(K, 1, Int64(0))),
            )
            mB_nkl = cute.make_tensor(
                cute.recast_ptr(w_fp4_u8.iterator, dtype=Float4E2M1FN),
                cute.make_layout((N, K, E), stride=(K, 1, Int64(N) * Int64(K))),
            )
            mSFA_mkl = cute.make_tensor(
                cute.recast_ptr(x_sf_u8.iterator, dtype=Float8E8M0FNU),
                bsl.tile_atom_to_shape_SF((M, K, 1), sf_vec_size=_SF_VEC_SIZE),
            )
            mSFB_nkl = cute.make_tensor(
                cute.recast_ptr(w_sf_u8.iterator, dtype=Float8E8M0FNU),
                bsl.tile_atom_to_shape_SF((N, K, E), sf_vec_size=_SF_VEC_SIZE),
            )
            mD_mn = cute.make_tensor(out.iterator, cute.make_layout((M, N), stride=(N, 1)))

            mma_op = tcgen05.MmaMXF8F6F4Op(
                Float8E4M3FN,
                Float4E2M1FN,
                (_TILE_M, self.bn, _MMA_K),
                self.cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
            tiled_mma = cute.make_tiled_mma(cute.make_mma_atom(mma_op))

            a_smem_layout_staged = bh.make_smem_layout_a(
                tiled_mma, self.mma_tiler_mnk, Float8E4M3FN, self.ab_stages
            )
            b_smem_layout_staged = bh.make_smem_layout_b(
                tiled_mma, self.mma_tiler_mnk, Uint8, self.ab_stages
            )
            sfa_smem_layout_staged = bsl.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler_mnk, _SF_VEC_SIZE, self.ab_stages
            )
            sfb_smem_layout_staged = bsl.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler_mnk, _SF_VEC_SIZE, self.ab_stages
            )
            d_smem_layout_staged = bh.make_smem_layout_epi(
                BFloat16, cute_utils.LayoutEnum.ROW_MAJOR, self.epi_tile, self.epi_stages
            )

            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_a, tma_tensor_a = nvgpu.make_tiled_tma_atom_A(
                tma_op,
                mA_mkl,
                cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                self.mma_tiler_mnk,
                tiled_mma,
                (1, 1, 1, 1),
            )
            tma_atom_b, tma_tensor_b = nvgpu.make_tiled_tma_atom_B(
                tma_op,
                mB_nkl,
                cute.slice_(b_smem_layout_staged, (None, None, None, 0)),
                self.mma_tiler_mnk,
                tiled_mma,
                (1, 1, 1, 1),
                internal_type=Uint8,
            )
            tma_atom_sfa, tma_tensor_sfa = nvgpu.make_tiled_tma_atom_A(
                tma_op,
                mSFA_mkl,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                self.mma_tiler_mnk,
                tiled_mma,
                (1, 1, 1, 1),
                internal_type=Int16,
            )
            tma_atom_sfb, tma_tensor_sfb = nvgpu.make_tiled_tma_atom_B(
                tma_op,
                mSFB_nkl,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                self.mma_tiler_mnk,
                tiled_mma,
                (1, 1, 1, 1),
                internal_type=Int16,
            )
            tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mD_mn,
                cute.slice_(d_smem_layout_staged, (None, None, 0)),
                self.epi_tile,
            )

            num_m_blocks = Int32(M // _TILE_M)
            num_n_blocks = Int32(N // self.bn)
            num_k_tiles = Int32(K // _TILE_K)
            total_tiles = num_m_blocks * num_n_blocks
            grid_size = (
                total_tiles if total_tiles < Int32(self.num_sms) else Int32(self.num_sms)
            )
            fdd_n = cute.fast_divmod_create_divisor_v2(num_n_blocks)

            self.kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_sfa,
                tma_tensor_sfa,
                tma_atom_sfb,
                tma_tensor_sfb,
                tma_atom_d,
                tma_tensor_d,
                m_indices,
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                d_smem_layout_staged,
                num_m_blocks,
                num_n_blocks,
                num_k_tiles,
                grid_size,
                fdd_n,
            ).launch(
                grid=(grid_size, 1, 1),
                block=(_NUM_THREADS, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )


class Mxfp4GroupedGemmPrefillSwap2CtaSm100:
    """2-CTA Swap-AB (`256x128x128`) Blackwell SM100/SM103 MXFP8 x MXFP4 -> BF16 Grouped GEMM.

    Swaps operands so `MMA A = W` (FP4, 256 N-cols split 128 per CTA) and `MMA B = X` (FP8,
    128 M-rows split 64 per CTA), fitting an 8-stage AB+SF SMEM ring (200 KiB), 3-stage TMEM
    accumulators (384 cols), and a 2-stage `16x256b` + `stmatrix.trans` BF16 TMA-Store epilogue
    (8 KiB) with zero register spills (~38 regs/thread) and zero SF-transpose warp overhead.
    """

    def __init__(
        self,
        *,
        ab_stages: int = 8,
        acc_stages: int = 3,
        epi_m: int = 16,
        epi_stages: int = 2,
        num_sms: int = _B300_NUM_SMS,
        use_pdl: bool = True,
    ) -> None:
        if epi_m not in (16, 32) or (_TILE_M % epi_m) != 0:
            raise ValueError(f"Invalid epi_m={epi_m}")
        if epi_stages < 1 or (_TILE_M // epi_m) % epi_stages != 0:
            raise ValueError(f"epi_stages={epi_stages} must divide {_TILE_M // epi_m}")

        self.bn = 256
        self.ab_stages = int(ab_stages)
        self.acc_stages = int(acc_stages)
        self.epi_m = int(epi_m)
        self.epi_stages = int(epi_stages)
        self.num_sms = int(num_sms)
        self.use_pdl = bool(use_pdl)
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 1)
        self.mma_tiler_mnk = (256, _TILE_M, _TILE_K)
        self.mma_tiler_sfb_mnk = (_TILE_M, _TILE_M, _TILE_K)
        self.cta_tile_shape_mn = (_TILE_M, _TILE_M)
        self.epi_tile = (_TILE_M, self.epi_m)
        self._short_k_1cta = Mxfp4GroupedGemmPrefillSm100(
            bn=128,
            ab_stages=6,
            acc_stages=self.acc_stages,
            epi_n=32,
            epi_stages=self.epi_stages,
            num_sms=self.num_sms,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_nkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_nkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_mkl: cute.Tensor,
        tma_atom_d: cute.CopyAtom,
        mD_nm: cute.Tensor,
        m_indices: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        d_smem_layout_staged: cute.ComposedLayout,
        num_m_blocks: Int32,
        num_n_blocks: Int32,
        num_k_tiles: Int32,
        num_clusters: Int32,
        fdd_n: cute.FastDivmodDivisorV2,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader_cta = cta_rank_in_cluster == Int32(0)
        cluster_idx = bidx >> Int32(1)

        ab_stages = self.ab_stages
        acc_stages = self.acc_stages
        epi_stages = self.epi_stages

        @cute.struct
        class SharedStorage:
            ab_mbar_ptr: cute.struct.MemRange[Int64, ab_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[Int64, acc_stages * 2]
            tmem_dealloc_mbar_ptr: Int64
            warp_max_bm: cute.struct.MemRange[Int32, 8]
            tmem_holding_buf: Int32

        smem = _SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # sA = W (unpacked U4->U8: 128 x 128 x 1B = 16 KiB/stage per CTA)
        sA = smem.allocate_tensor(
            element_type=Uint8,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        # sB = X (FP8: 64 x 128 x 1B = 8 KiB/stage per CTA)
        sB = smem.allocate_tensor(
            element_type=Float8E4M3FN,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=Float8E8M0FNU,
            layout=sfa_smem_layout_staged,
            byte_alignment=128,
        )
        sSFB = smem.allocate_tensor(
            element_type=Float8E8M0FNU,
            layout=sfb_smem_layout_staged,
            byte_alignment=128,
        )
        sD = smem.allocate_tensor(
            element_type=BFloat16,
            layout=d_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=d_smem_layout_staged.inner,
        )

        # Cluster-wide TMA transaction bytes (U4_UNPACK_U8 counts GMEM Float4E2M1FN bytes).
        tma_tx_bytes = (
            cute.size_in_bytes(Float4E2M1FN, cute.slice_(a_smem_layout_staged, (None, None, None, 0)))
            + cute.size_in_bytes(Float8E4M3FN, cute.slice_(b_smem_layout_staged, (None, None, None, 0)))
            + cute.size_in_bytes(
                Float8E8M0FNU,
                cute.filter_zeros(cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))),
            )
            + cute.size_in_bytes(
                Float8E8M0FNU,
                cute.filter_zeros(cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))),
            )
        ) * 2

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=ab_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tma_tx_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _EPI_WARPS * 2),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tma_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=epi_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=_TMEM_BARRIER_THREADS)
        epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=_EPI_THREADS)
        tmem = cute_utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )

        pipeline.pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        if warp_idx == Int32(_TMA_WARP_ID):
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
        elif warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_d)

        pipeline.pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        base_m_indices = ptr_to_i64(m_indices.iterator)
        s_wmax = cute.make_tensor(storage.warp_max_bm.data_ptr(), cute.make_layout((8,)))
        eff_m_blocks = _compute_eff_m_blocks(
            base_m_indices, num_m_blocks, tidx, warp_idx, lane, s_wmax
        )
        eff_total_tiles = eff_m_blocks * num_n_blocks

        gA_nkl = cute.local_tile(
            mA_nkl, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
        )
        gB_mkl = cute.local_tile(
            mB_mkl, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None)
        )
        gSFA_nkl = cute.local_tile(
            mSFA_nkl, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
        )
        gSFB_mkl = cute.local_tile(
            mSFB_mkl, cute.slice_(self.mma_tiler_sfb_mnk, (0, None, None)), (None, None, None)
        )
        gD_nm = cute.local_tile(mD_nm, self.cta_tile_shape_mn, (None, None))

        thr_mma = tiled_mma.get_slice(cta_rank_in_cluster)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tCgA = thr_mma.partition_A(gA_nkl)
        tCgB = thr_mma.partition_B(gB_mkl)
        tCgSFA = thr_mma.partition_A(gSFA_nkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_mkl)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, acc_stages))

        # -------------------------------------------------------------------
        # Role 1: TMA Producer Warp (Warp 5 on BOTH CTAs — bypasses TMEM wait)
        # -------------------------------------------------------------------
        if warp_idx == Int32(_TMA_WARP_ID):
            block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
                cta_rank_in_cluster
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

            cta_layout_1 = cute.make_layout(1)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cta_layout_1, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cta_layout_1, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_atom_sfa, 0, cta_layout_1, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
            )
            tAsSFA = cute.filter_zeros(tAsSFA)
            tAgSFA = cute.filter_zeros(tAgSFA)

            sfb_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
            )
            tBsSFB, tBgSFB = cpasync.tma_partition(
                tma_atom_sfb,
                block_in_cluster_coord_sfb_vmnk[1],
                sfb_cta_layout,
                cute.group_modes(sSFB, 0, 3),
                cute.group_modes(tCgSFB, 0, 3),
            )
            tBsSFB = cute.filter_zeros(tBsSFB)
            tBgSFB = cute.filter_zeros(tBgSFB)

            ab_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, ab_stages
            )

            tile_idx = cluster_idx
            while tile_idx < eff_total_tiles:
                bm, bn = divmod(tile_idx, fdd_n)
                e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                if e >= Int32(0):
                    # Per-block adjacent-expert L2 retention: retain hot multi-block experts' weights
                    # while streaming single-block read-once experts past L2 (handles skewed routing!).
                    bm_prev = bm - Int32(1) if bm > Int32(0) else Int32(0)
                    bm_next = (
                        bm + Int32(1)
                        if (bm + Int32(1)) < eff_m_blocks
                        else (eff_m_blocks - Int32(1))
                    )
                    e_prev = _load_i32_coherent(base_m_indices + Int64(bm_prev) * Int64(512))
                    e_next = _load_i32_coherent(base_m_indices + Int64(bm_next) * Int64(512))
                    w_reused = (
                        ((bm > Int32(0)) and (e_prev == e))
                        or (((bm + Int32(1)) < eff_m_blocks) and (e_next == e))
                        or (num_k_tiles <= Int32(4))
                    )
                    policy_w = Int64(_L2_EVICT_NORMAL) if w_reused else Int64(_L2_EVICT_FIRST)

                    tAgA_tile = tAgA[(None, bn, None, e)]
                    tAgSFA_tile = tAgSFA[(None, bn, None, e)]
                    tBgB_tile = tBgB[(None, bm, None, 0)]
                    tBgSFB_tile = tBgSFB[(None, bm, None, 0)]

                    for k_tile in cutlass.range(0, num_k_tiles, 1, unroll=1):
                        ab_pipeline.producer_acquire(ab_prod_state)
                        stage = ab_prod_state.index
                        mbar_ptr = ab_pipeline.producer_get_barrier(ab_prod_state)
                        cute.copy(
                            tma_atom_a, tAgA_tile[(None, k_tile)], tAsA[(None, stage)],
                            tma_bar_ptr=mbar_ptr, cache_policy=policy_w,
                        )
                        cute.copy(
                            tma_atom_b, tBgB_tile[(None, k_tile)], tBsB[(None, stage)],
                            tma_bar_ptr=mbar_ptr,
                        )
                        cute.copy(
                            tma_atom_sfa, tAgSFA_tile[(None, k_tile)], tAsSFA[(None, stage)],
                            tma_bar_ptr=mbar_ptr, cache_policy=policy_w,
                        )
                        cute.copy(
                            tma_atom_sfb, tBgSFB_tile[(None, k_tile)], tBsSFB[(None, stage)],
                            tma_bar_ptr=mbar_ptr, mcast_mask=sfb_full_mcast_mask,
                        )
                        ab_prod_state.advance()

                tile_idx = tile_idx + num_clusters

            ab_pipeline.producer_tail(ab_prod_state)

        # -------------------------------------------------------------------
        # Role 2: MMA + UTCCP Warp (Warp 4 — leader CTA issues 2-CTA UMMA/UTCCP)
        # -------------------------------------------------------------------
        elif warp_idx == Int32(_MMA_WARP_ID):
            tmem.wait_for_alloc()
            mma_tmem_base = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(mma_tmem_base, tCtAcc_fake.layout)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_k_blocks = cute.size(tCrA, mode=[2])

            sfa_tmem_layout = bsl.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler_mnk,
                _SF_VEC_SIZE,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            sfb_tmem_layout = bsl.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler_mnk,
                _SF_VEC_SIZE,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )

            # TMEM layout: [0..383] = 3x128 acc, [384..387] = SFA, [400..403] = SFB
            sfa_col_base = _TILE_M * acc_stages
            sfb_col_base = ((sfa_col_base + 4 + 15) // 16) * 16

            tCtSFA_single = cute.make_tensor(
                cute.recast_ptr(mma_tmem_base + sfa_col_base, dtype=Float8E8M0FNU),
                sfa_tmem_layout,
            )
            tCtSFB_single = cute.make_tensor(
                cute.recast_ptr(mma_tmem_base + sfb_col_base, dtype=Float8E8M0FNU),
                sfb_tmem_layout,
            )

            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(self.cta_group), Float8E8M0FNU
            )
            tiled_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_single)
            thr_s2t_sfa = tiled_s2t_sfa.get_slice(0)
            tCsSFA_s2t_desc = tcgen05.get_s2t_smem_desc_tensor(
                tiled_s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(sSFA))
            )
            tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA_single))

            tiled_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_single)
            thr_s2t_sfb = tiled_s2t_sfb.get_slice(0)
            tCsSFB_s2t_desc = tcgen05.get_s2t_smem_desc_tensor(
                tiled_s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(sSFB))
            )
            tCtSFB_s2t = thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB_single))

            ab_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, ab_stages
            )
            acc_prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, acc_stages
            )

            if is_leader_cta:
                tile_idx = cluster_idx
                while tile_idx < eff_total_tiles:
                    bm, bn = divmod(tile_idx, fdd_n)
                    e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                    if e >= Int32(0):
                        acc_pipeline.producer_acquire(acc_prod_state)
                        tCtAcc_cur = tCtAcc[(None, None, None, acc_prod_state.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                        for k_tile in cutlass.range(0, num_k_tiles, 1, unroll=1):
                            ab_pipeline.consumer_wait(ab_cons_state)
                            stage = ab_cons_state.index

                            cute.copy(
                                tiled_s2t_sfa,
                                tCsSFA_s2t_desc[(None, None, None, None, stage)],
                                tCtSFA_s2t,
                            )
                            cute.copy(
                                tiled_s2t_sfb,
                                tCsSFB_s2t_desc[(None, None, None, None, stage)],
                                tCtSFB_s2t,
                            )

                            for kb in cutlass.range_constexpr(num_k_blocks):
                                tiled_mma.set(
                                    tcgen05.Field.SFA, tCtSFA_single[(None, None, kb)].iterator
                                )
                                tiled_mma.set(
                                    tcgen05.Field.SFB, tCtSFB_single[(None, None, kb)].iterator
                                )
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_cur,
                                    tCrA[(None, None, kb, stage)],
                                    tCrB[(None, None, kb, stage)],
                                    tCtAcc_cur,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                            ab_pipeline.consumer_release(ab_cons_state)
                            ab_cons_state.advance()

                        acc_pipeline.producer_commit(acc_prod_state)
                        acc_prod_state.advance()

                    tile_idx = tile_idx + num_clusters

            acc_pipeline.producer_tail(acc_prod_state)

        # -------------------------------------------------------------------
        # Role 3: Epilogue Warps (Warps 0..3, 128t independently on BOTH CTAs)
        # -------------------------------------------------------------------
        else:
            tmem.allocate(_TMEM_ALLOC_COLS)
            tmem.wait_for_alloc()
            epi_tmem_base = tmem.retrieve_ptr(Float32)
            tCtAcc = cute.make_tensor(epi_tmem_base, tCtAcc_fake.layout)

            copy_atom_t2r = bh.get_tmem_load_op(
                self.cta_tile_shape_mn,
                cute_utils.LayoutEnum.COL_MAJOR,
                BFloat16,
                Float32,
                self.epi_tile,
                True,
            )
            tCtAcc_0_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, 0)], self.epi_tile)
            tiled_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc_0_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)

            copy_atom_r2s = bh.get_smem_store_op(
                cute_utils.LayoutEnum.COL_MAJOR, BFloat16, Float32, tiled_t2r
            )
            tiled_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_t2r)
            thr_r2s = tiled_r2s.get_slice(tidx)

            num_epi_subtiles = _TILE_M // self.epi_m
            tTR_sD_shape = thr_t2r.partition_D(sD[(None, None, 0)]).shape
            tTR_rAcc = cute.make_rmem_tensor(tTR_sD_shape, Float32)
            tTR_rD = cute.make_rmem_tensor(tTR_sD_shape, BFloat16)
            tRS_rD = thr_r2s.retile(tTR_rD)
            tRS_sD = thr_r2s.partition_D(sD)

            cta_layout_1 = cute.make_layout(1)
            sD_for_tma = cute.group_modes(sD, 0, 2)

            acc_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, acc_stages
            )

            tile_idx = cluster_idx
            while tile_idx < eff_total_tiles:
                bm, bn = divmod(tile_idx, fdd_n)
                e = _load_i32_coherent(base_m_indices + Int64(bm) * Int64(512))
                if e >= Int32(0):
                    n_cta = bn * Int32(2) + cta_rank_in_cluster
                    gD_epi = cute.flat_divide(gD_nm[(None, None, n_cta, bm)], self.epi_tile)
                    bSG_sD, bSG_gD = cpasync.tma_partition(
                        tma_atom_d, 0, cta_layout_1, sD_for_tma, cute.group_modes(gD_epi, 0, 2)
                    )

                    acc_pipeline.consumer_wait(acc_cons_state)
                    tCtAcc_cur_epi = cute.flat_divide(
                        tCtAcc[((None, None), 0, 0, acc_cons_state.index)], self.epi_tile
                    )
                    tTR_tAcc = thr_t2r.partition_S(tCtAcc_cur_epi)

                    for sub in cutlass.range_constexpr(num_epi_subtiles):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, sub)], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        tTR_rD.store(tTR_rAcc.load().to(BFloat16))

                        if cutlass.const_expr(sub == num_epi_subtiles - 1):
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_cons_state)
                            acc_cons_state.advance()

                        if warp_idx == Int32(0):
                            with cute.arch.elect_one():
                                tma_store_pipeline.producer_acquire()
                        epi_barrier.arrive_and_wait()

                        buf = sub % epi_stages
                        cute.copy(tiled_r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()

                        if warp_idx == Int32(0):
                            cute.copy(tma_atom_d, bSG_sD[(None, buf)], bSG_gD[(None, 0, sub)])
                            with cute.arch.elect_one():
                                tma_store_pipeline.producer_commit()

                tile_idx = tile_idx + num_clusters

            tmem.relinquish_alloc_permit()
            epi_barrier.arrive_and_wait()
            tmem.free(epi_tmem_base)

            if cutlass.const_expr(self.use_pdl):
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        cute.arch.griddepcontrol_launch_dependents()
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    tma_store_pipeline.producer_tail()

    @cute.jit
    def __call__(
        self,
        x_fp8_u8: cute.Tensor,
        x_sf_u8: cute.Tensor,
        w_fp4_u8: cute.Tensor,
        w_sf_u8: cute.Tensor,
        m_indices: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        M = x_fp8_u8.shape[0]
        K = x_fp8_u8.shape[1]
        E = w_fp4_u8.shape[0]
        N = w_fp4_u8.shape[1]

        if M > Int32(0):
            # On short K (<= 4 K-tiles, e.g. TP8 FC2 K=384), 1-CTA 128x128 avoids 2-CTA cluster
            # pipeline fill/drain overhead (+15% faster) with zero extra AOT specs.
            if K <= Int32(512):
                self._short_k_1cta(
                    x_fp8_u8, x_sf_u8, w_fp4_u8, w_sf_u8, m_indices, out, stream
                )
            else:
                # Swap-AB: A = W [N, K, E] (FP4), B = X [M, K, 1] (FP8), D.T = [N, M] (COL_MAJOR)
                mA_nkl = cute.make_tensor(
                    cute.recast_ptr(w_fp4_u8.iterator, dtype=Float4E2M1FN),
                    cute.make_layout((N, K, E), stride=(K, 1, Int64(N) * Int64(K))),
                )
                mB_mkl = cute.make_tensor(
                    cute.recast_ptr(x_fp8_u8.iterator, dtype=Float8E4M3FN),
                    cute.make_layout((M, K, 1), stride=(K, 1, Int64(0))),
                )
                mSFA_nkl = cute.make_tensor(
                    cute.recast_ptr(w_sf_u8.iterator, dtype=Float8E8M0FNU),
                    bsl.tile_atom_to_shape_SF((N, K, E), sf_vec_size=_SF_VEC_SIZE),
                )
                mSFB_mkl = cute.make_tensor(
                    cute.recast_ptr(x_sf_u8.iterator, dtype=Float8E8M0FNU),
                    bsl.tile_atom_to_shape_SF((M, K, 1), sf_vec_size=_SF_VEC_SIZE),
                )
                mD_nm = cute.make_tensor(out.iterator, cute.make_layout((N, M), stride=(1, N)))

                mma_op = tcgen05.MmaMXF8F6F4Op(
                    Float4E2M1FN,
                    Float8E4M3FN,
                    (256, _TILE_M, _MMA_K),
                    self.cta_group,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
                tiled_mma = cute.make_tiled_mma(cute.make_mma_atom(mma_op))

                mma_op_sfb = tcgen05.MmaMXF8F6F4Op(
                    Float4E2M1FN,
                    Float8E4M3FN,
                    (_TILE_M, _TILE_M, _MMA_K),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
                tiled_mma_sfb = cute.make_tiled_mma(cute.make_mma_atom(mma_op_sfb))

                cluster_layout_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
                )
                cluster_layout_sfb_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma_sfb.thr_id.shape,)
                )

                a_smem_layout_staged = bh.make_smem_layout_a(
                    tiled_mma, self.mma_tiler_mnk, Uint8, self.ab_stages
                )
                b_smem_layout_staged = bh.make_smem_layout_b(
                    tiled_mma, self.mma_tiler_mnk, Float8E4M3FN, self.ab_stages
                )
                sfa_smem_layout_staged = bsl.make_smem_layout_sfa(
                    tiled_mma, self.mma_tiler_mnk, _SF_VEC_SIZE, self.ab_stages
                )
                sfb_smem_layout_staged = bsl.make_smem_layout_sfb(
                    tiled_mma, self.mma_tiler_mnk, _SF_VEC_SIZE, self.ab_stages
                )
                d_smem_layout_staged = bh.make_smem_layout_epi(
                    BFloat16, cute_utils.LayoutEnum.COL_MAJOR, self.epi_tile, self.epi_stages
                )

                a_op = bh.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
                b_op = bh.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
                sfa_op = bh.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
                sfb_op = bh.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id)

                tma_atom_a, tma_tensor_a = nvgpu.make_tiled_tma_atom_A(
                    a_op,
                    mA_nkl,
                    cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                    self.mma_tiler_mnk,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                    internal_type=Uint8,
                )
                tma_atom_b, tma_tensor_b = nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    mB_mkl,
                    cute.slice_(b_smem_layout_staged, (None, None, None, 0)),
                    self.mma_tiler_mnk,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                tma_atom_sfa, tma_tensor_sfa = nvgpu.make_tiled_tma_atom_A(
                    sfa_op,
                    mSFA_nkl,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                    self.mma_tiler_mnk,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                    internal_type=Int16,
                )
                tma_atom_sfb, tma_tensor_sfb = nvgpu.make_tiled_tma_atom_B(
                    sfb_op,
                    mSFB_mkl,
                    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                    self.mma_tiler_sfb_mnk,
                    tiled_mma_sfb,
                    cluster_layout_sfb_vmnk.shape,
                    internal_type=Int16,
                )
                tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    mD_nm,
                    cute.slice_(d_smem_layout_staged, (None, None, 0)),
                    self.epi_tile,
                )

                num_m_blocks = Int32(M // _TILE_M)
                num_n_blocks = Int32(N // 256)
                num_k_tiles = Int32(K // _TILE_K)
                total_tiles = num_m_blocks * num_n_blocks
                max_clusters = Int32(self.num_sms // 2)
                num_clusters = total_tiles if total_tiles < max_clusters else max_clusters
                grid_size = num_clusters * Int32(2)
                fdd_n = cute.fast_divmod_create_divisor_v2(num_n_blocks)

                self.kernel(
                    tiled_mma,
                    tiled_mma_sfb,
                    tma_atom_a,
                    tma_tensor_a,
                    tma_atom_b,
                    tma_tensor_b,
                    tma_atom_sfa,
                    tma_tensor_sfa,
                    tma_atom_sfb,
                    tma_tensor_sfb,
                    tma_atom_d,
                    tma_tensor_d,
                    m_indices,
                    cluster_layout_vmnk,
                    cluster_layout_sfb_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    sfa_smem_layout_staged,
                    sfb_smem_layout_staged,
                    d_smem_layout_staged,
                    num_m_blocks,
                    num_n_blocks,
                    num_k_tiles,
                    num_clusters,
                    fdd_n,
                ).launch(
                    grid=(grid_size, 1, 1),
                    block=(_NUM_THREADS, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_mxfp4_grouped_gemm_prefill_sm100(
    arch_tag: str,
    *,
    bn: int = 128,
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    epi_n: int = 32,
    epi_stages: int = 2,
    num_sms: int = _B300_NUM_SMS,
    use_pdl: bool = True,
) -> Any:
    """Compile `mxfp4_grouped_gemm_prefill` (`bn=128` 1-CTA or `bn=256` 2-CTA Swap-AB) with TVM-FFI."""
    if bn not in (128, 256):
        raise ValueError(f"Unsupported bn={bn}, expected 128 or 256")

    sym_m = cute.sym_int32(divisibility=_TILE_M)
    sym_n = cute.sym_int32(divisibility=bn)
    sym_k = cute.sym_int32(divisibility=_TILE_K)
    sym_k2 = cute.sym_int32(divisibility=_TILE_K // 2)
    sym_e = cute.sym_int32()
    sym_sfa = cute.sym_int64(divisibility=512)
    sym_sfb = cute.sym_int64(divisibility=512)

    fake_x = make_fake_compact_tensor(Uint8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16)
    fake_xsf = make_fake_compact_tensor(Uint8, (sym_sfa,), stride_order=(0,), assumed_align=16)
    fake_w = make_fake_compact_tensor(
        Uint8, (sym_e, sym_n, sym_k2), stride_order=(2, 1, 0), assumed_align=16
    )
    fake_wsf = make_fake_compact_tensor(Uint8, (sym_sfb,), stride_order=(0,), assumed_align=16)
    fake_m_idx = make_fake_compact_tensor(Int32, (sym_m,), stride_order=(0,), assumed_align=4)
    fake_out = make_fake_compact_tensor(
        BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    if bn == 256:
        op: Any = Mxfp4GroupedGemmPrefillSwap2CtaSm100(
            ab_stages=8 if ab_stages is None else ab_stages,
            acc_stages=3 if acc_stages is None else acc_stages,
            epi_m=16,
            epi_stages=epi_stages,
            num_sms=num_sms,
            use_pdl=use_pdl,
        )
    else:
        op = Mxfp4GroupedGemmPrefillSm100(
            bn=128,
            ab_stages=6 if ab_stages is None else ab_stages,
            acc_stages=3 if acc_stages is None else acc_stages,
            epi_n=epi_n,
            epi_stages=epi_stages,
            num_sms=num_sms,
            use_pdl=use_pdl,
        )
    return cute.compile(
        op,
        fake_x,
        fake_xsf,
        fake_w,
        fake_wsf,
        fake_m_idx,
        fake_out,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_mxfp4_grouped_gemm_prefill_aot_specs() -> list[CuteAotSpec]:
    """Return `mxfp4_grouped_gemm_prefill` AOT specs (`bn=128` 1-CTA, `bn=256` 2-CTA Swap-AB)."""
    configs = (
        (128, "universal 1-CTA (any N % 128 == 0), 3-stage TMEM acc, 6-stage AB+SF ring"),
        (256, "wide-N 2-CTA Swap-AB (any N % 256 == 0), 3-stage TMEM acc, 8-stage AB+SF ring"),
    )
    specs: list[CuteAotSpec] = []
    for bn, desc in configs:
        specs.append(
            CuteAotSpec(
                op_name="mxfp4_grouped_gemm_prefill",
                static_key=canonicalize_key(bn=bn),
                compile_fn=lambda arch, _bn=bn: compile_mxfp4_grouped_gemm_prefill_sm100(
                    arch, bn=_bn, use_pdl=True
                ),
                description=(
                    f"Contiguous varlen MXFP8 x MXFP4 -> BF16 Grouped GEMM (BN={bn}), "
                    f"tcgen05.MmaMXF8F6F4Op + U4_UNPACK_U8 + TMA-Store + PDL: {desc}"
                ),
            )
        )
    return specs
