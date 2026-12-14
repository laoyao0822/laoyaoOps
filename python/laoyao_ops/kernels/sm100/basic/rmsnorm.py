"""Blackwell SM100/SM103 CuTe DSL kernels for RMSNorm and Fused-Add-RMSNorm.

Targets static hidden sizes H in {64, 128, 512, 1024, 1536, 3584, 7168} plus universal
dynamic-H (H % 8 == 0), strided 3D `[D0, D1, H]` (1D weight), and grouped 3D
`[L, T, H]` (2D weight) on NVIDIA Blackwell (SM100/SM103) with offline AOT
compilation to standalone TVM-FFI `.so` libraries and dynamic `SymInt` shapes.

Key SM100/SM103 optimizations:
- 256-bit vectorized global loads/stores (`ld.global.L2::256B.v8.b32`,
  `st.global.v8.b32` = 16 x bf16 per instruction) and 128-bit (`v4.b32`) where
  higher thread parallelism lowers decode latency (H=1536 decode) or 16B alignment.
- Single-pass register residency: `x` (and `residual`) are loaded once and kept
  packed as `bf16x2` (`uint32`) words in registers across the reduction (halving
  register footprint vs FP32 caching).
- Upfront load issuing & PDL weight preloading (weight issued before
  `griddepcontrol_wait()` where independent of input) to maximize memory-level
  parallelism and hide cold-cache weight fetch latency.
- Packed SM103 FP32x2 FMA (`fma.rn.f32x2`) for 2-wide FP32 sum-of-squares, and
  native `add.rn.bf16x2` / `cvt.rn.bf16x2.f32` / `mul.rn.bf16x2` reproducing
  exact PyTorch BF16 rounding:
    normed = (x_f32 * rsqrt(mean(x_f32^2) + eps)).to(bf16) * weight
    res_new = bf16(x + residual)
- Single-barrier block reduction: warp butterfly shuffle -> tiny SMEM write ->
  single `sync_threads()` -> uniform broadcast pairwise tree sum in every warp
  (eliminating the second CTA barrier used by CUB BlockReduce), and zero-SMEM /
  zero-barrier warp or sub-warp reductions for H in {64, 128, 512, 1024-prefill, 1536-prefill}.
- Dual-regime host dispatch inside `@cute.jit` (100% CUDA Graph compatible):
  automatically routes Decode (`T <= threshold`) vs Prefill (`T > threshold`) to
  regime-optimal CTA geometries inside one TVM-FFI symbol, with safe `T == 0`
  no-op guard and Programmatic Dependent Launch (`use_pdl=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import Float32, Int32, Int64, Uint32

_SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cute_utils.SmemAllocator
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    add_bf16x2,
    compute_inv_rms,
    load_u32x4_addr,
    load_u32x8_addr,
    norm_mul_bf16x2,
    pairwise_sum,
    ptr_to_i64,
    sq_accum_bf16x2,
    store_u32x4_addr,
    store_u32x8_addr,
    warp_reduce_sum,
)

SUPPORTED_HIDDEN_SIZES: tuple[int, ...] = (64, 128, 512, 1024, 1536, 3584, 7168)
SUPPORTED_3D_STATIC_HIDDEN_SIZES: tuple[int, ...] = (64, 128)


# ---------------------------------------------------------------------------
# Regime-optimal CTA geometry table for Kimi K3.1 Pro on Blackwell SM100/SM103
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _KernelConfig:
    threads_per_row: int
    rows_per_cta: int
    vec_elems: int  # 16 (256-bit v8.b32) or 8 (128-bit v4.b32)

    @property
    def threads(self) -> int:
        return self.threads_per_row * self.rows_per_cta

    @property
    def warps_per_row(self) -> int:
        return max(self.threads_per_row // 32, 1)

    @property
    def subwarp_width(self) -> int:
        return min(self.threads_per_row, 32)

    @property
    def words_per_vec(self) -> int:
        return self.vec_elems // 2


@dataclass(frozen=True)
class _OpSchedule:
    decode: _KernelConfig
    prefill: _KernelConfig
    decode_max_rows: int

    @property
    def is_unified(self) -> bool:
        return self.decode == self.prefill


def _select_schedule(hidden_size: int, *, fused: bool) -> _OpSchedule:
    if hidden_size == 64:
        # 4 threads x 16 bf16 (256-bit) = 64; 8 rows/warp (32 / 128 threads), zero SMEM/barriers.
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=4, rows_per_cta=8, vec_elems=16),
            prefill=_KernelConfig(threads_per_row=4, rows_per_cta=32, vec_elems=16),
            decode_max_rows=256,
        )
    if hidden_size == 128:
        # 8 threads x 16 bf16 (256-bit) = 128; full warps (32 / 128 threads), zero barriers.
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=8, rows_per_cta=4, vec_elems=16),
            prefill=_KernelConfig(threads_per_row=8, rows_per_cta=16, vec_elems=16),
            decode_max_rows=128,
        )
    if hidden_size == 512:
        # 32 threads (1 warp) x 16 bf16 = 512; zero SMEM, zero CTA barriers.
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=32, rows_per_cta=1, vec_elems=16),
            prefill=_KernelConfig(threads_per_row=32, rows_per_cta=4, vec_elems=16),
            decode_max_rows=64,
        )
    if hidden_size == 1024:
        # Decode: 128 threads (4 warps) x 1 x 8 bf16 -> lowest latency (~0.92-1.18us for T<=256).
        # Prefill / MoonViT: 32 threads (1 warp) x 2 x 16 bf16 (256-bit v8), 4 rows/CTA ->
        # zero SMEM, zero CTA barriers, avoids CTA-per-SM cap at large T (2.35x vs 64t_r1/dynamic).
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=128, rows_per_cta=1, vec_elems=8),
            prefill=_KernelConfig(threads_per_row=32, rows_per_cta=4, vec_elems=16),
            decode_max_rows=256,
        )
    if hidden_size == 1536:
        # Decode: 192 threads (6 warps) x 8 bf16 -> sub-us latency.
        # Prefill: 32 threads (1 warp) x 3 x 16 bf16, 4 rows/CTA -> zero CTA barriers.
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=192, rows_per_cta=1, vec_elems=8),
            prefill=_KernelConfig(threads_per_row=32, rows_per_cta=4, vec_elems=16),
            decode_max_rows=256,
        )
    if hidden_size == 3584:
        # 224 threads (7 warps) x 1 x 16 bf16 = 3584 exact, zero branches.
        cfg = _KernelConfig(threads_per_row=224, rows_per_cta=1, vec_elems=16)
        return _OpSchedule(decode=cfg, prefill=cfg, decode_max_rows=0)
    if hidden_size == 7168:
        if not fused:
            # 224 threads (7 warps) x 2 x 16 bf16 = 7168 exact; wins both Decode & Prefill.
            cfg = _KernelConfig(threads_per_row=224, rows_per_cta=1, vec_elems=16)
            return _OpSchedule(decode=cfg, prefill=cfg, decode_max_rows=0)
        # FusedAddRMSNorm H=7168:
        # Decode: 224 threads (7 warps) x 2 x 16 bf16 -> lowest graph latency (1.57us).
        # Prefill: 448 threads (14 warps) x 1 x 16 bf16 -> lowest reg pressure & peak HBM BW.
        return _OpSchedule(
            decode=_KernelConfig(threads_per_row=224, rows_per_cta=1, vec_elems=16),
            prefill=_KernelConfig(threads_per_row=448, rows_per_cta=1, vec_elems=16),
            decode_max_rows=256,
        )
    raise ValueError(
        f"Unsupported hidden_size={hidden_size} for SM100 RMSNorm; "
        f"supported sizes: {SUPPORTED_HIDDEN_SIZES}"
    )


# ---------------------------------------------------------------------------
# Shared device body helpers
# ---------------------------------------------------------------------------


@cute.jit
def _load_vec_addr(addr: Int64, vec_elems: cutlass.Constexpr[int], policy: cutlass.Constexpr[str]):
    if cutlass.const_expr(vec_elems == 16):
        return load_u32x8_addr(addr, policy=policy)
    return load_u32x4_addr(addr, policy=policy)


@cute.jit
def _store_vec_addr(addr: Int64, words, vec_elems: cutlass.Constexpr[int]):
    if cutlass.const_expr(vec_elems == 16):
        store_u32x8_addr(addr, words)
    else:
        store_u32x4_addr(addr, words)


@cute.jit
def _accum_vec_squares(
    vec_words,
    words_per_vec: cutlass.Constexpr[int],
    acc0: Float32,
    acc1: Float32,
):
    """Packed FP32x2 sum of squares for a bf16x2 vector (minimal register footprint)."""
    for i in cutlass.range_constexpr(words_per_vec):
        acc0, acc1 = sq_accum_bf16x2(vec_words[i], acc0, acc1)
    return acc0, acc1


@cute.jit
def _block_reduce_row(
    local_sum: Float32,
    rtid: Int32,
    subwarp_width: cutlass.Constexpr[int],
    warps_per_row: cutlass.Constexpr[int],
    s_warp,
) -> Float32:
    wsum = warp_reduce_sum(local_sum, subwarp_width)
    if cutlass.const_expr(warps_per_row > 1):
        warp_id = rtid >> 5
        lane_id = rtid & 31
        if lane_id == 0:
            s_warp[warp_id] = wsum
        cute.arch.sync_threads()
        vals = [s_warp[k] for k in range(warps_per_row)]
        return pairwise_sum(vals)
    return wsum


# ---------------------------------------------------------------------------
# RMSNorm SM100/SM103 kernel class
# ---------------------------------------------------------------------------


class RmsNormSm100:
    """Blackwell SM100/SM103 CuTe DSL RMSNorm with dual-regime Decode/Prefill dispatch."""

    def __init__(self, hidden_size: int, *, use_pdl: bool = True) -> None:
        self.hidden_size = int(hidden_size)
        self.use_pdl = bool(use_pdl)
        self.schedule = _select_schedule(self.hidden_size, fused=False)
        for cfg in (self.schedule.decode, self.schedule.prefill):
            assert self.hidden_size % (cfg.threads_per_row * cfg.vec_elems) == 0
            assert cfg.threads % 32 == 0, "CTA thread count must be a multiple of warp size (32)"

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(cute.size(x, mode=[0]))
        if num_rows > Int32(0):
            stride_x_bytes = Int64(x.stride[0]) * Int64(2)
            stride_o_bytes = Int64(out.stride[0]) * Int64(2)
            if cutlass.const_expr(self.schedule.is_unified):
                cfg = self.schedule.prefill
                grid_x = (num_rows - Int32(1)) // Int32(cfg.rows_per_cta) + Int32(1)
                self.prefill_kernel(
                    x, weight, out, eps, num_rows, stride_x_bytes, stride_o_bytes
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(cfg.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                if num_rows <= self.schedule.decode_max_rows:
                    dcfg = self.schedule.decode
                    grid_x = (num_rows - Int32(1)) // Int32(dcfg.rows_per_cta) + Int32(1)
                    self.decode_kernel(
                        x, weight, out, eps, num_rows, stride_x_bytes, stride_o_bytes
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(dcfg.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    pcfg = self.schedule.prefill
                    grid_x = (num_rows - Int32(1)) // Int32(pcfg.rows_per_cta) + Int32(1)
                    self.prefill_kernel(
                        x, weight, out, eps, num_rows, stride_x_bytes, stride_o_bytes
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(pcfg.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _run_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
        cfg: cutlass.Constexpr[_KernelConfig],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(cfg.rows_per_cta == 1):
            row = bidx
            rtid = tid
        else:
            row = bidx * cfg.rows_per_cta + (tid // cfg.threads_per_row)
            rtid = tid % cfg.threads_per_row

        vecs_per_thread: cutlass.Constexpr[int] = (
            self.hidden_size // (cfg.threads_per_row * cfg.vec_elems)
        )
        words_per_vec: cutlass.Constexpr[int] = cfg.words_per_vec
        warps_per_row: cutlass.Constexpr[int] = cfg.warps_per_row
        subwarp_width: cutlass.Constexpr[int] = cfg.subwarp_width
        is_subwarp: cutlass.Constexpr[bool] = cfg.threads_per_row < 32

        s_warp = None
        if cutlass.const_expr(warps_per_row > 1):
            smem_alloc = _SmemAllocator()
            s_warp = smem_alloc.allocate_tensor(
                Float32, cute.make_layout((warps_per_row,)), 16
            )

        vec_bytes: cutlass.Constexpr[int] = cfg.vec_elems * 2

        if cutlass.const_expr(is_subwarp):
            # Preload read-only weight into SSA registers before PDL wait.
            w_base_addr = ptr_to_i64(weight.iterator)
            w_regs = [
                _load_vec_addr(
                    w_base_addr + Int64((rtid + g * cfg.threads_per_row) * vec_bytes),
                    cfg.vec_elems,
                    "nc.L2::256B",
                )
                for g in range(vecs_per_thread)
            ]
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            # Only in-bounds lanes touch global memory (no row-0 read/write race),
            # while all 32 lanes converge for warp_reduce_sum.
            in_bounds = row < num_rows
            row64 = Int64(row)
            x_row_addr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes
            o_row_addr = ptr_to_i64(out.iterator) + row64 * stride_o_bytes

            rX = cute.make_rmem_tensor((vecs_per_thread, words_per_vec), Uint32)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            if in_bounds:
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    xv = _load_vec_addr(x_row_addr + col_bytes, cfg.vec_elems, "L2::256B")
                    for i in cutlass.range_constexpr(words_per_vec):
                        rX[g, i] = xv[i]
                    acc0, acc1 = _accum_vec_squares(xv, words_per_vec, acc0, acc1)

            total = warp_reduce_sum(acc0 + acc1, subwarp_width)
            inv_rms = compute_inv_rms(total, eps, Float32(float(self.hidden_size)))

            if in_bounds:
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    wv = w_regs[g]
                    ov = tuple(
                        norm_mul_bf16x2(rX[g, i], wv[i], inv_rms)
                        for i in range(words_per_vec)
                    )
                    _store_vec_addr(o_row_addr + col_bytes, ov, cfg.vec_elems)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            # Either 1 row/CTA or warp-uniform multi-row/CTA (threads_per_row == 32).
            if cutlass.const_expr(cfg.rows_per_cta == 1) or row < num_rows:
                row64 = Int64(row)
                x_row_addr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes
                w_base_addr = ptr_to_i64(weight.iterator)
                o_row_addr = ptr_to_i64(out.iterator) + row64 * stride_o_bytes

                x_regs = []
                w_regs = []
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    x_regs.append(_load_vec_addr(x_row_addr + col_bytes, cfg.vec_elems, "L2::256B"))
                    w_regs.append(_load_vec_addr(w_base_addr + col_bytes, cfg.vec_elems, "nc.L2::256B"))

                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                for g in cutlass.range_constexpr(vecs_per_thread):
                    acc0, acc1 = _accum_vec_squares(x_regs[g], words_per_vec, acc0, acc1)

                total = _block_reduce_row(
                    acc0 + acc1,
                    rtid,
                    subwarp_width,
                    warps_per_row,
                    s_warp,
                )
                inv_rms = compute_inv_rms(total, eps, Float32(float(self.hidden_size)))

                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    xv = x_regs[g]
                    wv = w_regs[g]
                    ov = tuple(
                        norm_mul_bf16x2(xv[i], wv[i], inv_rms)
                        for i in range(words_per_vec)
                    )
                    _store_vec_addr(o_row_addr + col_bytes, ov, cfg.vec_elems)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def decode_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
    ):
        self._run_body(
            x, weight, out, eps, num_rows, stride_x_bytes, stride_o_bytes, self.schedule.decode
        )

    @cute.kernel
    def prefill_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
    ):
        self._run_body(
            x, weight, out, eps, num_rows, stride_x_bytes, stride_o_bytes, self.schedule.prefill
        )


# ---------------------------------------------------------------------------
# Fused-Add-RMSNorm SM100/SM103 kernel class
# ---------------------------------------------------------------------------


class FusedAddRmsNormSm100:
    """Blackwell SM100/SM103 CuTe DSL Fused-Add-RMSNorm.

    Computes in a single pass:
      residual[t, :] = bf16(x[t, :] + residual[t, :])  (updated in-place)
      out[t, :]      = bf16((residual_f32 * rsqrt(mean(residual_f32^2) + eps)).to(bf16) * weight)
    Safe even when `out` aliases `x` because every thread reads all of its `x`
    elements into registers before any store to `out`.
    """

    def __init__(self, hidden_size: int, *, use_pdl: bool = True) -> None:
        self.hidden_size = int(hidden_size)
        self.use_pdl = bool(use_pdl)
        self.schedule = _select_schedule(self.hidden_size, fused=True)
        for cfg in (self.schedule.decode, self.schedule.prefill):
            assert self.hidden_size % (cfg.threads_per_row * cfg.vec_elems) == 0
            assert cfg.threads % 32 == 0, "CTA thread count must be a multiple of warp size (32)"

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = cute.size(x, mode=[0])
        if num_rows > 0:
            if cutlass.const_expr(self.schedule.is_unified):
                cfg = self.schedule.prefill
                grid_x = (num_rows - Int32(1)) // Int32(cfg.rows_per_cta) + Int32(1)
                self.prefill_kernel(x, residual, weight, out, eps, num_rows).launch(
                    grid=(grid_x, 1, 1),
                    block=(cfg.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                if num_rows <= self.schedule.decode_max_rows:
                    dcfg = self.schedule.decode
                    grid_x = (num_rows - Int32(1)) // Int32(dcfg.rows_per_cta) + Int32(1)
                    self.decode_kernel(x, residual, weight, out, eps, num_rows).launch(
                        grid=(grid_x, 1, 1),
                        block=(dcfg.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    pcfg = self.schedule.prefill
                    grid_x = (num_rows - Int32(1)) // Int32(pcfg.rows_per_cta) + Int32(1)
                    self.prefill_kernel(x, residual, weight, out, eps, num_rows).launch(
                        grid=(grid_x, 1, 1),
                        block=(pcfg.threads, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )

    @cute.jit
    def _run_body(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        cfg: cutlass.Constexpr[_KernelConfig],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(cfg.rows_per_cta == 1):
            row = bidx
            rtid = tid
        else:
            row = bidx * cfg.rows_per_cta + (tid // cfg.threads_per_row)
            rtid = tid % cfg.threads_per_row

        vecs_per_thread: cutlass.Constexpr[int] = (
            self.hidden_size // (cfg.threads_per_row * cfg.vec_elems)
        )
        words_per_vec: cutlass.Constexpr[int] = cfg.words_per_vec
        warps_per_row: cutlass.Constexpr[int] = cfg.warps_per_row
        subwarp_width: cutlass.Constexpr[int] = cfg.subwarp_width
        is_subwarp: cutlass.Constexpr[bool] = cfg.threads_per_row < 32

        s_warp = None
        if cutlass.const_expr(warps_per_row > 1):
            smem_alloc = _SmemAllocator()
            s_warp = smem_alloc.allocate_tensor(
                Float32, cute.make_layout((warps_per_row,)), 16
            )

        row_stride_bytes: cutlass.Constexpr[int] = self.hidden_size * 2
        vec_bytes: cutlass.Constexpr[int] = cfg.vec_elems * 2

        if cutlass.const_expr(is_subwarp):
            w_base_addr = ptr_to_i64(weight.iterator)
            w_regs = [
                _load_vec_addr(
                    w_base_addr + Int64((rtid + g * cfg.threads_per_row) * vec_bytes),
                    cfg.vec_elems,
                    "nc.L2::256B",
                )
                for g in range(vecs_per_thread)
            ]
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            in_bounds = row < num_rows
            row_off = Int64(row) * Int64(row_stride_bytes)
            x_row_addr = ptr_to_i64(x.iterator) + row_off
            r_row_addr = ptr_to_i64(residual.iterator) + row_off
            o_row_addr = ptr_to_i64(out.iterator) + row_off

            rS = cute.make_rmem_tensor((vecs_per_thread, words_per_vec), Uint32)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            if in_bounds:
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    xv = _load_vec_addr(x_row_addr + col_bytes, cfg.vec_elems, "L2::256B")
                    rv = _load_vec_addr(r_row_addr + col_bytes, cfg.vec_elems, "L2::256B")
                    sv = tuple(add_bf16x2(xv[i], rv[i]) for i in range(words_per_vec))
                    _store_vec_addr(r_row_addr + col_bytes, sv, cfg.vec_elems)
                    for i in cutlass.range_constexpr(words_per_vec):
                        rS[g, i] = sv[i]
                    acc0, acc1 = _accum_vec_squares(sv, words_per_vec, acc0, acc1)

            total = warp_reduce_sum(acc0 + acc1, subwarp_width)
            inv_rms = compute_inv_rms(total, eps, Float32(float(self.hidden_size)))

            if in_bounds:
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    wv = w_regs[g]
                    ov = tuple(
                        norm_mul_bf16x2(rS[g, i], wv[i], inv_rms)
                        for i in range(words_per_vec)
                    )
                    _store_vec_addr(o_row_addr + col_bytes, ov, cfg.vec_elems)
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if cutlass.const_expr(cfg.rows_per_cta == 1) or row < num_rows:
                row_off = Int64(row) * Int64(row_stride_bytes)
                x_row_addr = ptr_to_i64(x.iterator) + row_off
                r_row_addr = ptr_to_i64(residual.iterator) + row_off
                w_base_addr = ptr_to_i64(weight.iterator)
                o_row_addr = ptr_to_i64(out.iterator) + row_off

                # Phase 1: Issue x, residual, and weight loads upfront for peak MLP.
                x_regs = []
                r_regs = []
                w_regs = []
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    x_regs.append(_load_vec_addr(x_row_addr + col_bytes, cfg.vec_elems, "L2::256B"))
                    r_regs.append(_load_vec_addr(r_row_addr + col_bytes, cfg.vec_elems, "L2::256B"))
                    w_regs.append(_load_vec_addr(w_base_addr + col_bytes, cfg.vec_elems, "nc.L2::256B"))

                # Phase 2: Native BF16x2 residual add, immediate residual writeback, FP32x2 sum-of-squares.
                sum_regs = []
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    xv = x_regs[g]
                    rv = r_regs[g]
                    sv = tuple(add_bf16x2(xv[i], rv[i]) for i in range(words_per_vec))
                    _store_vec_addr(r_row_addr + col_bytes, sv, cfg.vec_elems)
                    sum_regs.append(sv)
                    acc0, acc1 = _accum_vec_squares(sv, words_per_vec, acc0, acc1)

                # Phase 3: Single-barrier reduction + inverse RMS.
                total = _block_reduce_row(
                    acc0 + acc1,
                    rtid,
                    subwarp_width,
                    warps_per_row,
                    s_warp,
                )
                inv_rms = compute_inv_rms(total, eps, Float32(float(self.hidden_size)))

                # Phase 4: Exact BF16 double-rounded normalize * weight & store output.
                for g in cutlass.range_constexpr(vecs_per_thread):
                    col_bytes = Int64((rtid + g * cfg.threads_per_row) * vec_bytes)
                    sv = sum_regs[g]
                    wv = w_regs[g]
                    ov = tuple(
                        norm_mul_bf16x2(sv[i], wv[i], inv_rms)
                        for i in range(words_per_vec)
                    )
                    _store_vec_addr(o_row_addr + col_bytes, ov, cfg.vec_elems)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def decode_kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
    ):
        self._run_body(x, residual, weight, out, eps, num_rows, self.schedule.decode)

    @cute.kernel
    def prefill_kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
    ):
        self._run_body(x, residual, weight, out, eps, num_rows, self.schedule.prefill)


# ---------------------------------------------------------------------------
# Generic Dynamic-H RMSNorm & Fused-Add-RMSNorm (any H > 0, H % 8 == 0, any T)
# ---------------------------------------------------------------------------


class RmsNormDynamicSm100:
    """Universal SM100/SM103 CuTe DSL BF16 RMSNorm supporting any dynamic H (div by 8) & strided 2D T."""

    def __init__(self, *, threads: int = 256, use_pdl: bool = True) -> None:
        assert threads % 32 == 0
        self.threads = threads
        self.num_warps = threads // 32
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(cute.size(x, mode=[0]))
        hidden_size = Int32(cute.size(x, mode=[1]))
        if num_rows > Int32(0) and hidden_size > Int32(0):
            stride_x_bytes = Int64(x.stride[0]) * Int64(2)
            stride_o_bytes = Int64(out.stride[0]) * Int64(2)
            self.kernel(
                x, weight, out, eps, hidden_size, stride_x_bytes, stride_o_bytes
            ).launch(
                grid=(num_rows, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )

        h_i64 = Int64(hidden_size)
        row64 = Int64(row)
        x_row_addr = ptr_to_i64(x.iterator) + row64 * stride_x_bytes
        w_base_addr = ptr_to_i64(weight.iterator)
        o_row_addr = ptr_to_i64(out.iterator) + row64 * stride_o_bytes

        stride_elems = Int64(self.threads * 8)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            acc0, acc1 = _accum_vec_squares(xv, 4, acc0, acc1)
            col = col + stride_elems

        total = _block_reduce_row(acc0 + acc1, tid, 32, self.num_warps, s_warp)
        inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            wv = load_u32x4_addr(w_base_addr + col_bytes, policy="nc.L2::256B")
            ov = tuple(norm_mul_bf16x2(xv[i], wv[i], inv_rms) for i in range(4))
            store_u32x4_addr(o_row_addr + col_bytes, ov)
            col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class RmsNorm3dSm100:
    """Blackwell SM100/SM103 CuTe DSL 3D strided BF16 RMSNorm for static H in {64, 128}.

    Supports both:
      - 1D weight `[H]` (`grouped_weight=False`): `rmsnorm_3d` for strided `[D0, D1, H]`
        (e.g. DSpark `q_3d [T, 12, 64]` / `k_3d [T, 2, 64]` from `qkv_proj.split`).
      - 2D weight `[D0, H]` (`grouped_weight=True`): `rmsnorm_grouped` for `[L, T, H]`
        (e.g. grouped `k_norm [5, T*2, 64]`).

    Uses 32B-aligned 256-bit `v8.b32` loads/stores, sub-warp butterfly reduction
    (4 threads/row for H=64 -> 8 rows/warp; 8 threads/row for H=128 -> 4 rows/warp),
    zero SMEM, zero CTA barriers, and PDL weight preloading.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        grouped_weight: bool = False,
        use_pdl: bool = True,
    ) -> None:
        h = int(hidden_size)
        if h not in SUPPORTED_3D_STATIC_HIDDEN_SIZES:
            raise ValueError(
                f"RmsNorm3dSm100 supports hidden_size in {SUPPORTED_3D_STATIC_HIDDEN_SIZES}, got {h}"
            )
        self.hidden_size = h
        self.grouped_weight = bool(grouped_weight)
        self.use_pdl = bool(use_pdl)
        self.schedule = _select_schedule(self.hidden_size, fused=False)
        for cfg in (self.schedule.decode, self.schedule.prefill):
            assert self.hidden_size == cfg.threads_per_row * cfg.vec_elems
            assert cfg.threads % 32 == 0 and cfg.threads_per_row < 32

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        d0 = Int32(x.shape[0])
        d1 = Int32(x.shape[1])
        if d0 > Int32(0) and d1 > Int32(0):
            total_rows = d0 * d1
            fdd_d1 = cute.fast_divmod_create_divisor_v2(d1)
            sx0_bytes = Int64(x.stride[0]) * Int64(2)
            sx1_bytes = Int64(x.stride[1]) * Int64(2)
            so0_bytes = Int64(out.stride[0]) * Int64(2)
            so1_bytes = Int64(out.stride[1]) * Int64(2)
            if total_rows <= Int32(self.schedule.decode_max_rows):
                dcfg = self.schedule.decode
                grid_x = (total_rows - Int32(1)) // Int32(dcfg.rows_per_cta) + Int32(1)
                self.decode_kernel(
                    x,
                    weight,
                    out,
                    eps,
                    total_rows,
                    sx0_bytes,
                    sx1_bytes,
                    so0_bytes,
                    so1_bytes,
                    fdd_d1,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(dcfg.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                pcfg = self.schedule.prefill
                grid_x = (total_rows - Int32(1)) // Int32(pcfg.rows_per_cta) + Int32(1)
                self.prefill_kernel(
                    x,
                    weight,
                    out,
                    eps,
                    total_rows,
                    sx0_bytes,
                    sx1_bytes,
                    so0_bytes,
                    so1_bytes,
                    fdd_d1,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(pcfg.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _run_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
        cfg: cutlass.Constexpr[_KernelConfig],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        row_idx = bidx * cfg.rows_per_cta + (tid // cfg.threads_per_row)
        rtid = tid % cfg.threads_per_row
        in_bounds = row_idx < total_rows
        safe_row = row_idx if in_bounds else Int32(0)
        i0, i1 = divmod(safe_row, fdd_d1)

        vec_bytes: cutlass.Constexpr[int] = cfg.vec_elems * 2
        words_per_vec: cutlass.Constexpr[int] = cfg.words_per_vec
        subwarp_width: cutlass.Constexpr[int] = cfg.subwarp_width
        col_bytes = Int64(rtid * vec_bytes)

        # Preload weight into SSA registers before PDL wait (safe for OOB lanes via safe_row=0).
        if cutlass.const_expr(self.grouped_weight):
            w_row_addr = ptr_to_i64(weight.iterator) + Int64(i0) * Int64(self.hidden_size * 2)
        else:
            w_row_addr = ptr_to_i64(weight.iterator)
        wv = load_u32x8_addr(w_row_addr + col_bytes, policy="nc.L2::256B")

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        i0_64 = Int64(i0)
        i1_64 = Int64(i1)
        x_addr = ptr_to_i64(x.iterator) + i0_64 * sx0_bytes + i1_64 * sx1_bytes + col_bytes
        o_addr = ptr_to_i64(out.iterator) + i0_64 * so0_bytes + i1_64 * so1_bytes + col_bytes

        rX = cute.make_rmem_tensor((words_per_vec,), Uint32)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        if in_bounds:
            xv = load_u32x8_addr(x_addr, policy="L2::256B")
            for i in cutlass.range_constexpr(words_per_vec):
                rX[i] = xv[i]
            acc0, acc1 = _accum_vec_squares(xv, words_per_vec, acc0, acc1)

        total = warp_reduce_sum(acc0 + acc1, subwarp_width)
        inv_rms = compute_inv_rms(total, eps, Float32(float(self.hidden_size)))

        if in_bounds:
            ov = tuple(norm_mul_bf16x2(rX[i], wv[i], inv_rms) for i in range(words_per_vec))
            store_u32x8_addr(o_addr, ov)

    @cute.kernel
    def decode_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            fdd_d1,
            self.schedule.decode,
        )

    @cute.kernel
    def prefill_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            fdd_d1,
            self.schedule.prefill,
        )


class RmsNorm3dDynamicSm100:
    """Blackwell SM100/SM103 CuTe DSL universal 3D strided BF16 RMSNorm (any H % 8 == 0).

    Supports both 1D weight `[H]` (`grouped_weight=False`, `rmsnorm_3d`) and 2D grouped
    weight `[L, H]` (`grouped_weight=True`, `rmsnorm_grouped`):
      - H <= 64: single-pass 8-thread sub-warp per row (4 rows/warp, 128-bit v4, zero SMEM).
      - 64 < H <= 1024: single-pass 32-thread warp per row (zero SMEM, zero CTA barriers).
      - H > 1024: universal 256-thread 2-pass block kernel.
    """

    def __init__(
        self,
        *,
        grouped_weight: bool = False,
        block_threads: int = 256,
        use_pdl: bool = True,
    ) -> None:
        assert block_threads % 32 == 0 and block_threads >= 64
        self.grouped_weight = bool(grouped_weight)
        self.block_threads = int(block_threads)
        self.block_warps = self.block_threads // 32
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        d0 = Int32(x.shape[0])
        d1 = Int32(x.shape[1])
        hidden_size = Int32(x.shape[2])
        if d0 > Int32(0) and d1 > Int32(0) and hidden_size > Int32(0):
            total_rows = d0 * d1
            fdd_d1 = cute.fast_divmod_create_divisor_v2(d1)
            sx0_bytes = Int64(x.stride[0]) * Int64(2)
            sx1_bytes = Int64(x.stride[1]) * Int64(2)
            so0_bytes = Int64(out.stride[0]) * Int64(2)
            so1_bytes = Int64(out.stride[1]) * Int64(2)
            sw0_bytes = Int64(hidden_size) * Int64(2)

            if hidden_size <= Int32(64):
                if total_rows <= Int32(256):
                    grid_x = (total_rows - Int32(1)) // Int32(4) + Int32(1)
                    self.subwarp_decode_kernel(
                        x,
                        weight,
                        out,
                        eps,
                        total_rows,
                        hidden_size,
                        sx0_bytes,
                        sx1_bytes,
                        so0_bytes,
                        so1_bytes,
                        sw0_bytes,
                        fdd_d1,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(32, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid_x = (total_rows - Int32(1)) // Int32(16) + Int32(1)
                    self.subwarp_prefill_kernel(
                        x,
                        weight,
                        out,
                        eps,
                        total_rows,
                        hidden_size,
                        sx0_bytes,
                        sx1_bytes,
                        so0_bytes,
                        so1_bytes,
                        sw0_bytes,
                        fdd_d1,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(128, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            elif hidden_size <= Int32(1024):
                if total_rows <= Int32(128):
                    self.warp_decode_kernel(
                        x,
                        weight,
                        out,
                        eps,
                        total_rows,
                        hidden_size,
                        sx0_bytes,
                        sx1_bytes,
                        so0_bytes,
                        so1_bytes,
                        sw0_bytes,
                        fdd_d1,
                    ).launch(
                        grid=(total_rows, 1, 1),
                        block=(32, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    grid_x = (total_rows - Int32(1)) // Int32(4) + Int32(1)
                    self.warp_prefill_kernel(
                        x,
                        weight,
                        out,
                        eps,
                        total_rows,
                        hidden_size,
                        sx0_bytes,
                        sx1_bytes,
                        so0_bytes,
                        so1_bytes,
                        sw0_bytes,
                        fdd_d1,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(128, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            else:
                self.block_kernel(
                    x,
                    weight,
                    out,
                    eps,
                    hidden_size,
                    sx0_bytes,
                    sx1_bytes,
                    so0_bytes,
                    so1_bytes,
                    sw0_bytes,
                    fdd_d1,
                ).launch(
                    grid=(total_rows, 1, 1),
                    block=(self.block_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _run_subwarp_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
        rows_per_cta: cutlass.Constexpr[int],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        row_idx = bidx * rows_per_cta + (tid >> 3)
        rtid = tid & 7
        in_bounds = row_idx < total_rows
        safe_row = row_idx if in_bounds else Int32(0)
        i0, i1 = divmod(safe_row, fdd_d1)
        h_i64 = Int64(hidden_size)
        col = Int64(rtid) * Int64(8)
        col_valid = col < h_i64
        col_bytes = col * Int64(2)

        if cutlass.const_expr(self.grouped_weight):
            w_row_addr = ptr_to_i64(weight.iterator) + Int64(i0) * sw0_bytes
        else:
            w_row_addr = ptr_to_i64(weight.iterator)

        rW = cute.make_rmem_tensor((4,), Uint32)
        rX = cute.make_rmem_tensor((4,), Uint32)
        if col_valid:
            wv = load_u32x4_addr(w_row_addr + col_bytes, policy="nc.L2::256B")
            for i in cutlass.range_constexpr(4):
                rW[i] = wv[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        i0_64 = Int64(i0)
        i1_64 = Int64(i1)
        x_addr = ptr_to_i64(x.iterator) + i0_64 * sx0_bytes + i1_64 * sx1_bytes + col_bytes
        o_addr = ptr_to_i64(out.iterator) + i0_64 * so0_bytes + i1_64 * so1_bytes + col_bytes

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        if in_bounds and col_valid:
            xv = load_u32x4_addr(x_addr, policy="L2::256B")
            for i in cutlass.range_constexpr(4):
                rX[i] = xv[i]
            acc0, acc1 = _accum_vec_squares(xv, 4, acc0, acc1)

        total = warp_reduce_sum(acc0 + acc1, 8)
        inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

        if in_bounds and col_valid:
            ov = tuple(norm_mul_bf16x2(rX[i], rW[i], inv_rms) for i in range(4))
            store_u32x4_addr(o_addr, ov)

    @cute.jit
    def _run_warp_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
        rows_per_cta: cutlass.Constexpr[int],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(rows_per_cta == 1):
            row_idx = bidx
            lane = tid
        else:
            row_idx = bidx * rows_per_cta + (tid >> 5)
            lane = tid & 31

        in_bounds = row_idx < total_rows
        safe_row = row_idx if in_bounds else Int32(0)
        i0, i1 = divmod(safe_row, fdd_d1)
        h_i64 = Int64(hidden_size)
        if cutlass.const_expr(self.grouped_weight):
            w_row_addr = ptr_to_i64(weight.iterator) + Int64(i0) * sw0_bytes
        else:
            w_row_addr = ptr_to_i64(weight.iterator)

        # Preload weight before PDL wait to hide weight latency.
        rW = cute.make_rmem_tensor((4, 4), Uint32)
        rX = cute.make_rmem_tensor((4, 4), Uint32)
        if cutlass.const_expr(rows_per_cta == 1) or in_bounds:
            for g in cutlass.range_constexpr(4):
                col = Int64(lane + g * 32) * Int64(8)
                if col < h_i64:
                    wv = load_u32x4_addr(w_row_addr + col * Int64(2), policy="nc.L2::256B")
                    for i in cutlass.range_constexpr(4):
                        rW[g, i] = wv[i]

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(rows_per_cta == 1) or in_bounds:
            i0_64 = Int64(i0)
            i1_64 = Int64(i1)
            x_row_addr = ptr_to_i64(x.iterator) + i0_64 * sx0_bytes + i1_64 * sx1_bytes
            o_row_addr = ptr_to_i64(out.iterator) + i0_64 * so0_bytes + i1_64 * so1_bytes

            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            for g in cutlass.range_constexpr(4):
                col = Int64(lane + g * 32) * Int64(8)
                if col < h_i64:
                    xv = load_u32x4_addr(x_row_addr + col * Int64(2), policy="L2::256B")
                    for i in cutlass.range_constexpr(4):
                        rX[g, i] = xv[i]
                    acc0, acc1 = _accum_vec_squares(xv, 4, acc0, acc1)

            total = warp_reduce_sum(acc0 + acc1, 32)
            inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

            for g in cutlass.range_constexpr(4):
                col = Int64(lane + g * 32) * Int64(8)
                if col < h_i64:
                    ov = tuple(norm_mul_bf16x2(rX[g, i], rW[g, i], inv_rms) for i in range(4))
                    store_u32x4_addr(o_row_addr + col * Int64(2), ov)

    @cute.kernel
    def subwarp_decode_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_subwarp_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            hidden_size,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            sw0_bytes,
            fdd_d1,
            4,
        )

    @cute.kernel
    def subwarp_prefill_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_subwarp_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            hidden_size,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            sw0_bytes,
            fdd_d1,
            16,
        )

    @cute.kernel
    def warp_decode_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_warp_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            hidden_size,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            sw0_bytes,
            fdd_d1,
            1,
        )

    @cute.kernel
    def warp_prefill_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        total_rows: Int32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        self._run_warp_body(
            x,
            weight,
            out,
            eps,
            total_rows,
            hidden_size,
            sx0_bytes,
            sx1_bytes,
            so0_bytes,
            so1_bytes,
            sw0_bytes,
            fdd_d1,
            4,
        )

    @cute.kernel
    def block_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        sx0_bytes: Int64,
        sx1_bytes: Int64,
        so0_bytes: Int64,
        so1_bytes: Int64,
        sw0_bytes: Int64,
        fdd_d1: cute.FastDivmodDivisorV2,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row_idx, _, _ = cute.arch.block_idx()

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.block_warps,)), 16
        )

        i0, i1 = divmod(row_idx, fdd_d1)
        i0_64 = Int64(i0)
        i1_64 = Int64(i1)
        h_i64 = Int64(hidden_size)
        x_row_addr = ptr_to_i64(x.iterator) + i0_64 * sx0_bytes + i1_64 * sx1_bytes
        o_row_addr = ptr_to_i64(out.iterator) + i0_64 * so0_bytes + i1_64 * so1_bytes
        if cutlass.const_expr(self.grouped_weight):
            w_row_addr = ptr_to_i64(weight.iterator) + i0_64 * sw0_bytes
        else:
            w_row_addr = ptr_to_i64(weight.iterator)

        stride_elems = Int64(self.block_threads * 8)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            acc0, acc1 = _accum_vec_squares(xv, 4, acc0, acc1)
            col = col + stride_elems

        total = _block_reduce_row(acc0 + acc1, tid, 32, self.block_warps, s_warp)
        inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            wv = load_u32x4_addr(w_row_addr + col_bytes, policy="nc.L2::256B")
            ov = tuple(norm_mul_bf16x2(xv[i], wv[i], inv_rms) for i in range(4))
            store_u32x4_addr(o_row_addr + col_bytes, ov)
            col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class RmsNormGroupedSm100(RmsNorm3dDynamicSm100):
    """Blackwell SM100/SM103 CuTe DSL Grouped 2D-Weight RMSNorm (`rmsnorm_grouped`)."""

    def __init__(self, *, block_threads: int = 256, use_pdl: bool = True) -> None:
        super().__init__(grouped_weight=True, block_threads=block_threads, use_pdl=use_pdl)


class FusedAddRmsNormDynamicSm100:
    """Universal SM100/SM103 CuTe DSL BF16 Fused-Add-RMSNorm supporting any dynamic H (div by 8) & T."""

    def __init__(self, *, threads: int = 256, use_pdl: bool = True) -> None:
        assert threads % 32 == 0
        self.threads = threads
        self.num_warps = threads // 32
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(cute.size(x, mode=[0]))
        hidden_size = Int32(cute.size(x, mode=[1]))
        if num_rows > Int32(0) and hidden_size > Int32(0):
            self.kernel(x, residual, weight, out, eps, hidden_size).launch(
                grid=(num_rows, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )

        h_i64 = Int64(hidden_size)
        row_off = Int64(row) * h_i64 * Int64(2)
        x_row_addr = ptr_to_i64(x.iterator) + row_off
        r_row_addr = ptr_to_i64(residual.iterator) + row_off
        w_base_addr = ptr_to_i64(weight.iterator)
        o_row_addr = ptr_to_i64(out.iterator) + row_off

        stride_elems = Int64(self.threads * 8)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            rv = load_u32x4_addr(r_row_addr + col_bytes, policy="L2::256B")
            sv = tuple(add_bf16x2(xv[i], rv[i]) for i in range(4))
            store_u32x4_addr(r_row_addr + col_bytes, sv)
            acc0, acc1 = _accum_vec_squares(sv, 4, acc0, acc1)
            col = col + stride_elems

        total = _block_reduce_row(acc0 + acc1, tid, 32, self.num_warps, s_warp)
        inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

        col = Int64(tid) * Int64(8)
        while col < h_i64:
            col_bytes = col * Int64(2)
            sv = load_u32x4_addr(r_row_addr + col_bytes, policy="L2::256B")
            wv = load_u32x4_addr(w_base_addr + col_bytes, policy="nc.L2::256B")
            ov = tuple(norm_mul_bf16x2(sv[i], wv[i], inv_rms) for i in range(4))
            store_u32x4_addr(o_row_addr + col_bytes, ov)
            col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration Helpers
# ---------------------------------------------------------------------------


def compile_rmsnorm_sm100(
    arch_tag: str,
    hidden_size: int,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile RmsNormSm100 with TVM-FFI ABI and dynamic SymInt `num_rows` & row strides."""
    h = int(hidden_size)
    num_rows = cute.sym_int32()
    stride_x = cute.sym_int64()
    stride_o = cute.sym_int64()
    fake_x = make_fake_tensor(
        cutlass.BFloat16, (num_rows, h), stride=(stride_x, 1), assumed_align=32
    )
    fake_w = make_fake_compact_tensor(cutlass.BFloat16, (h,), assumed_align=32)
    fake_o = make_fake_tensor(
        cutlass.BFloat16, (num_rows, h), stride=(stride_o, 1), assumed_align=32
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        RmsNormSm100(hidden_size=h, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_fused_add_rmsnorm_sm100(
    arch_tag: str,
    hidden_size: int,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile FusedAddRmsNormSm100 with TVM-FFI ABI and dynamic SymInt `num_rows`."""
    h = int(hidden_size)
    num_rows = cute.sym_int32()
    fake_x = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, h), stride_order=(1, 0), assumed_align=32
    )
    fake_r = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, h), stride_order=(1, 0), assumed_align=32
    )
    fake_w = make_fake_compact_tensor(cutlass.BFloat16, (h,), assumed_align=32)
    fake_o = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, h), stride_order=(1, 0), assumed_align=32
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        FusedAddRmsNormSm100(hidden_size=h, use_pdl=use_pdl),
        fake_x,
        fake_r,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_rmsnorm_dynamic_sm100(
    arch_tag: str,
    *,
    threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile RmsNormDynamicSm100 with TVM-FFI ABI and dynamic SymInt (T, H % 8 == 0, strides)."""
    num_rows = cute.sym_int32()
    hidden_size = cute.sym_int32(divisibility=8)
    stride_x = cute.sym_int64()
    stride_o = cute.sym_int64()
    fake_x = make_fake_tensor(
        cutlass.BFloat16, (num_rows, hidden_size), stride=(stride_x, 1), assumed_align=16
    )
    fake_w = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_o = make_fake_tensor(
        cutlass.BFloat16, (num_rows, hidden_size), stride=(stride_o, 1), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        RmsNormDynamicSm100(threads=threads, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_rmsnorm_3d_sm100(
    arch_tag: str,
    hidden_size: int,
    *,
    grouped_weight: bool = False,
    use_pdl: bool = True,
) -> Any:
    """Compile RmsNorm3dSm100 with TVM-FFI ABI for 3D strided [D0, D1, H] (1D or 2D weight)."""
    h = int(hidden_size)
    d0 = cute.sym_int32()
    d1 = cute.sym_int32()
    sx0 = cute.sym_int64()
    sx1 = cute.sym_int64()
    so0 = cute.sym_int64()
    so1 = cute.sym_int64()
    fake_x = make_fake_tensor(
        cutlass.BFloat16, (d0, d1, h), stride=(sx0, sx1, 1), assumed_align=32
    )
    if grouped_weight:
        fake_w = make_fake_compact_tensor(
            cutlass.BFloat16, (d0, h), stride_order=(1, 0), assumed_align=32
        )
    else:
        fake_w = make_fake_compact_tensor(cutlass.BFloat16, (h,), assumed_align=32)
    fake_o = make_fake_tensor(
        cutlass.BFloat16, (d0, d1, h), stride=(so0, so1, 1), assumed_align=32
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        RmsNorm3dSm100(hidden_size=h, grouped_weight=grouped_weight, use_pdl=use_pdl),
        fake_x,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_rmsnorm_3d_dynamic_sm100(
    arch_tag: str,
    *,
    grouped_weight: bool = False,
    block_threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile RmsNorm3dDynamicSm100 with TVM-FFI ABI for 3D strided [D0, D1, H] (1D or 2D weight)."""
    d0 = cute.sym_int32()
    d1 = cute.sym_int32()
    hidden_size = cute.sym_int32(divisibility=8)
    sx0 = cute.sym_int64()
    sx1 = cute.sym_int64()
    so0 = cute.sym_int64()
    so1 = cute.sym_int64()
    fake_x = make_fake_tensor(
        cutlass.BFloat16,
        (d0, d1, hidden_size),
        stride=(sx0, sx1, 1),
        assumed_align=16,
    )
    if grouped_weight:
        fake_w = make_fake_compact_tensor(
            cutlass.BFloat16, (d0, hidden_size), stride_order=(1, 0), assumed_align=16
        )
    else:
        fake_w = make_fake_compact_tensor(
            cutlass.BFloat16, (hidden_size,), assumed_align=16
        )
    fake_o = make_fake_tensor(
        cutlass.BFloat16,
        (d0, d1, hidden_size),
        stride=(so0, so1, 1),
        assumed_align=16,
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        RmsNorm3dDynamicSm100(
            grouped_weight=grouped_weight, block_threads=block_threads, use_pdl=use_pdl
        ),
        fake_x,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_rmsnorm_grouped_sm100(
    arch_tag: str,
    *,
    block_threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile RmsNormGroupedSm100 with TVM-FFI ABI for 3D strided [L, T, H] & 2D weight [L, H]."""
    return compile_rmsnorm_3d_dynamic_sm100(
        arch_tag,
        grouped_weight=True,
        block_threads=block_threads,
        use_pdl=use_pdl,
    )


def compile_fused_add_rmsnorm_dynamic_sm100(
    arch_tag: str,
    *,
    threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile FusedAddRmsNormDynamicSm100 with TVM-FFI ABI and dynamic SymInt (T, H % 8 == 0)."""
    num_rows = cute.sym_int32()
    hidden_size = cute.sym_int32(divisibility=8)
    fake_x = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_r = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_w = make_fake_compact_tensor(cutlass.BFloat16, (hidden_size,), assumed_align=16)
    fake_o = make_fake_compact_tensor(
        cutlass.BFloat16, (num_rows, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        FusedAddRmsNormDynamicSm100(threads=threads, use_pdl=use_pdl),
        fake_x,
        fake_r,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def _compile_rms_spec(arch_tag: str, hidden_size: int, use_pdl: bool) -> Any:
    return compile_rmsnorm_sm100(arch_tag, hidden_size, use_pdl=use_pdl)


def _compile_fused_spec(arch_tag: str, hidden_size: int, use_pdl: bool) -> Any:
    return compile_fused_add_rmsnorm_sm100(arch_tag, hidden_size, use_pdl=use_pdl)


def _compile_rms_3d_spec(
    arch_tag: str, hidden_size: int, grouped_weight: bool, use_pdl: bool
) -> Any:
    return compile_rmsnorm_3d_sm100(
        arch_tag, hidden_size, grouped_weight=grouped_weight, use_pdl=use_pdl
    )


def _compile_rms_3d_dynamic_spec(
    arch_tag: str, grouped_weight: bool, use_pdl: bool
) -> Any:
    return compile_rmsnorm_3d_dynamic_sm100(
        arch_tag, grouped_weight=grouped_weight, use_pdl=use_pdl
    )


def get_aot_specs(
    hidden_sizes: Sequence[int] = SUPPORTED_HIDDEN_SIZES,
    *,
    use_pdl: bool = True,
) -> list[CuteAotSpec]:
    """Return `CuteAotSpec` entries for static hot-path H plus universal dynamic-H RMSNorm."""
    specs: list[CuteAotSpec] = [
        CuteAotSpec(
            op_name="rmsnorm",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            compile_fn=partial(compile_rmsnorm_dynamic_sm100, use_pdl=use_pdl),
            description=(
                "Blackwell SM100/SM103 CuTe DSL BF16 RMSNorm "
                "(universal dynamic H % 8 == 0 & strided 2D T, PDL)"
            ),
        ),
        CuteAotSpec(
            op_name="rmsnorm_3d",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            compile_fn=partial(
                _compile_rms_3d_dynamic_spec, grouped_weight=False, use_pdl=use_pdl
            ),
            description=(
                "Blackwell SM100/SM103 CuTe DSL BF16 3D Strided RMSNorm "
                "(3D strided [D0, D1, H], 1D weight [H], universal dynamic H % 8 == 0, PDL)"
            ),
        ),
        CuteAotSpec(
            op_name="rmsnorm_grouped",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            compile_fn=partial(
                _compile_rms_3d_dynamic_spec, grouped_weight=True, use_pdl=use_pdl
            ),
            description=(
                "Blackwell SM100/SM103 CuTe DSL BF16 Grouped 2D-Weight RMSNorm "
                "(3D strided [L, T, H], 2D weight [L, H], universal dynamic H % 8 == 0, PDL)"
            ),
        ),
        CuteAotSpec(
            op_name="fused_add_rmsnorm",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            compile_fn=partial(compile_fused_add_rmsnorm_dynamic_sm100, use_pdl=use_pdl),
            description=(
                "Blackwell SM100/SM103 CuTe DSL BF16 Fused-Add-RMSNorm "
                "(universal dynamic H % 8 == 0 & T, PDL)"
            ),
        ),
    ]
    for h3d in SUPPORTED_3D_STATIC_HIDDEN_SIZES:
        specs.append(
            CuteAotSpec(
                op_name="rmsnorm_3d",
                static_key=canonicalize_key(dtype="bf16", hidden_size=h3d),
                compile_fn=partial(
                    _compile_rms_3d_spec,
                    hidden_size=h3d,
                    grouped_weight=False,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL BF16 3D Strided RMSNorm "
                    f"(H={h3d}, 3D strided [D0, D1, {h3d}], 1D weight, 256-bit v8 subwarp, PDL)"
                ),
            )
        )
        specs.append(
            CuteAotSpec(
                op_name="rmsnorm_grouped",
                static_key=canonicalize_key(dtype="bf16", hidden_size=h3d),
                compile_fn=partial(
                    _compile_rms_3d_spec,
                    hidden_size=h3d,
                    grouped_weight=True,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL BF16 Grouped 2D-Weight RMSNorm "
                    f"(H={h3d}, 3D strided [L, T, {h3d}], 2D weight, 256-bit v8 subwarp, PDL)"
                ),
            )
        )
    for h in hidden_sizes:
        h_int = int(h)
        specs.append(
            CuteAotSpec(
                op_name="rmsnorm",
                static_key=canonicalize_key(dtype="bf16", hidden_size=h_int),
                compile_fn=partial(_compile_rms_spec, hidden_size=h_int, use_pdl=use_pdl),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL BF16 RMSNorm (H={h_int}, "
                    f"dynamic SymInt T, dual-regime Decode/Prefill, PDL)"
                ),
            )
        )
        specs.append(
            CuteAotSpec(
                op_name="fused_add_rmsnorm",
                static_key=canonicalize_key(dtype="bf16", hidden_size=h_int),
                compile_fn=partial(_compile_fused_spec, hidden_size=h_int, use_pdl=use_pdl),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL BF16 Fused-Add-RMSNorm (H={h_int}, "
                    f"dynamic SymInt T, dual-regime Decode/Prefill, PDL)"
                ),
            )
        )
    return specs


get_rmsnorm_aot_specs = get_aot_specs
