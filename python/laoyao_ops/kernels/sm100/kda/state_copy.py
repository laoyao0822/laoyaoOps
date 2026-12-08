"""Blackwell SM100/SM103 CuTe DSL AOT kernel for multi-layer KDA state slot copy (`kda_state_copy`).

Copies arbitrary state tensors (`conv_state` BF16/FP32 in SD/DS layout and `ssm_state` FP32/BF16)
across `L` buffers (e.g. `2 * 69 = 138` buffers covering BOTH `conv_state` and `ssm_state` across
all 69 layers) and `P` `(src_slot -> dst_slot)` pairs in ONE single GPU launch.

Key SM100/SM103 optimizations:
  - Byte-level address + stride + size abstraction: ONE single AOT symbol (`mode="multi_layer"`)
    handles all dtypes, all layouts, single-layer (`L=1`) or multi-layer (`L=138`).
  - 4x-unrolled 256-bit `v8.u32` streaming copy (`L1::no_allocate`, `L2::256B`, `L2::evict_first`,
    coherent without `.nc`) for 32B-aligned buffers, cleanly handling 16B `v4.u32`, 4B `u32`,
    and 1B `u8` alignments and tails.
  - Balanced multi-CTA split scheduling (`grid=(P, L, S)`) derived purely from `(L, P)` on host
    (zero D2H syncs, 100% CUDA Graph safe) so small `P` (e.g. `P=1`) and heterogeneous
    `conv_state` + `ssm_state` mixes still saturate all 148 B300 SMs.
  - Strict slot-0 / invalid / no-op guard: copies iff `src > 0 and dst > 0 and src != dst`.
  - Programmatic Dependent Launch (`use_pdl=True`).

Parallel Pair Execution Contract:
  All `P` pairs execute concurrently across `grid=(P, L, S)` with no inter-pair
  synchronization. Callers MUST ensure that among all active pairs
  (`src > 0 and dst > 0 and src != dst`):
    1. All active `dst_indices` are pairwise distinct (no write-write races).
    2. All active `dst_indices` are disjoint from all active `src_indices`
       (no read-write races across pairs).
  Buffers described by `base_ptrs` must likewise be non-overlapping.

Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
    fn(
        base_ptrs,          # [L] int64 compact (device pointers of each state tensor)
        slot_strides_bytes, # [L] int64 compact (dim-0 byte stride of each state tensor)
        copy_bytes,         # [L] int64 compact (contiguous bytes per slot to copy)
        src_indices,        # [P] int32 compact
        dst_indices,        # [P] int32 compact
    )
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import ptr_to_i64

_THREADS: int = 256
_LOG2_THREADS: int = 8
_TARGET_CTAS: int = 2368  # 16 CTAs/SM on 148-SM B300
_MAX_SPLITS: int = 592  # 4 CTAs/SM max per single (l, p) task


# ---------------------------------------------------------------------------
# Inline-PTX coherent streaming memory primitives (NO .nc on mutable buffers)
# ---------------------------------------------------------------------------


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
def _load_u32x8_stream(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit SM100+ coherent streaming load (32B, L1::no_allocate, L2::evict_first, L2::256B)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8], pol; }",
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
def _store_u32x8_stream(addr: Int64, words: Any, *, loc=None, ip=None) -> None:
    """256-bit SM100+ streaming store (32B, L1::no_allocate)."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.L1::no_allocate.v8.u32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32x4_stream(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit coherent streaming load (16B, L1::no_allocate, L2::evict_first, L2::256B)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 "
        "{$0,$1,$2,$3}, [$4], pol; }",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _store_u32x4_stream(addr: Int64, words: Any, *, loc=None, ip=None) -> None:
    """128-bit streaming store (16B, L1::no_allocate)."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.L1::no_allocate.v4.u32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32_stream(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _store_u32_stream(addr: Int64, w: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), Uint32(w).ir_value(loc=loc, ip=ip)],
        "st.global.L1::no_allocate.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u8_stream(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.u8 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _store_u8_stream(addr: Int64, b: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        "st.global.L1::no_allocate.u8 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Balanced block partition & tail copy helpers
# ---------------------------------------------------------------------------


@cute.jit
def _partition_blocks(total_blocks: Int64, split_id: Int32, num_splits: Int32):
    """Balanced contiguous partition of `[0, total_blocks)` across `num_splits` CTAs."""
    s64 = Int64(num_splits)
    sid64 = Int64(split_id)
    q = total_blocks // s64
    r = total_blocks - q * s64
    b_start = Int64(0)
    b_end = Int64(0)
    if sid64 < r:
        b_start = sid64 * (q + Int64(1))
        b_end = b_start + q + Int64(1)
    else:
        b_start = r * (q + Int64(1)) + (sid64 - r) * q
        b_end = b_start + q
    return b_start, b_end


@cute.jit
def _copy_tail_sub32(src_tail: Int64, dst_tail: Int64, rem: Int64, tid: Int32):
    """Copy `0 <= rem < 32` trailing bytes on 16B/4B/1B boundaries (called by split 0)."""
    off = Int64(0)
    left = rem
    if left >= Int64(16) and (((src_tail | dst_tail) & Int64(15)) == Int64(0)):
        if tid == Int32(0):
            v16 = _load_u32x4_stream(src_tail)
            _store_u32x4_stream(dst_tail, v16)
        off = Int64(16)
        left = left - Int64(16)

    if ((src_tail | dst_tail) & Int64(3)) == Int64(0):
        n_u32 = left >> Int64(2)
        if Int64(tid) < n_u32:
            boff = off + Int64(tid) * Int64(4)
            _store_u32_stream(dst_tail + boff, _load_u32_stream(src_tail + boff))
        off = off + (n_u32 << Int64(2))
        left = left - (n_u32 << Int64(2))

    if Int64(tid) < left:
        boff = off + Int64(tid)
        _store_u8_stream(dst_tail + boff, _load_u8_stream(src_tail + boff))


# ---------------------------------------------------------------------------
# Main KDA Multi-Layer State Copy Kernel
# ---------------------------------------------------------------------------


class KdaStateCopySm100:
    """Blackwell SM100/SM103 CuTe DSL AOT kernel for `kda_state_copy`.

    Parallel pair contract: all `P` `(src_indices[p] -> dst_indices[p])` pairs execute
    concurrently across the CTA grid. Active `dst_indices` (`src > 0 and dst > 0 and src != dst`)
    must be pairwise distinct and disjoint from all active `src_indices`.
    """

    def __init__(self, *, use_pdl: bool = True) -> None:
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        base_ptrs: cute.Tensor,
        slot_strides_bytes: cute.Tensor,
        copy_bytes: cute.Tensor,
        src_indices: cute.Tensor,
        dst_indices: cute.Tensor,
        stream: cuda.CUstream,
    ):
        num_layers = Int32(base_ptrs.shape[0])
        num_pairs = Int32(src_indices.shape[0])

        if num_layers > Int32(0) and num_pairs > Int32(0):
            total_tasks = Int64(num_layers) * Int64(num_pairs)
            s64 = (Int64(_TARGET_CTAS) + total_tasks - Int64(1)) // total_tasks
            if s64 < Int64(1):
                s64 = Int64(1)
            if s64 > Int64(_MAX_SPLITS):
                s64 = Int64(_MAX_SPLITS)
            num_splits = Int32(s64)

            self.kernel(
                base_ptrs,
                slot_strides_bytes,
                copy_bytes,
                src_indices,
                dst_indices,
                num_splits,
            ).launch(
                grid=(num_pairs, num_layers, num_splits),
                block=(_THREADS, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        base_ptrs: cute.Tensor,
        slot_strides_bytes: cute.Tensor,
        copy_bytes: cute.Tensor,
        src_indices: cute.Tensor,
        dst_indices: cute.Tensor,
        num_splits: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        p, l, split_id = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        src_slot = _load_i32_l2(ptr_to_i64(src_indices.iterator) + Int64(p) * Int64(4))
        dst_slot = _load_i32_l2(ptr_to_i64(dst_indices.iterator) + Int64(p) * Int64(4))

        if src_slot > Int32(0) and dst_slot > Int32(0) and src_slot != dst_slot:
            l_off = Int64(l) * Int64(8)
            base = _load_i64_l2(ptr_to_i64(base_ptrs.iterator) + l_off)
            slot_stride = _load_i64_l2(ptr_to_i64(slot_strides_bytes.iterator) + l_off)
            nbytes = _load_i64_l2(ptr_to_i64(copy_bytes.iterator) + l_off)

            if nbytes > Int64(0):
                src_addr = base + Int64(src_slot) * slot_stride
                dst_addr = base + Int64(dst_slot) * slot_stride
                align_bits = src_addr | dst_addr

                if (align_bits & Int64(31)) == Int64(0):
                    # 32B-aligned fast path: 4x-unrolled 256-bit v8.u32 streaming copy.
                    n_vec32 = nbytes >> Int64(5)
                    total_full = n_vec32 >> Int64(_LOG2_THREADS)
                    b_start, b_end = _partition_blocks(total_full, split_id, num_splits)

                    block_bytes = Int64(_THREADS * 32)  # 8192 B
                    t_off = Int64(tid) * Int64(32)
                    b = b_start
                    while b + Int64(4) <= b_end:
                        off0 = b * block_bytes + t_off
                        off1 = off0 + block_bytes
                        off2 = off1 + block_bytes
                        off3 = off2 + block_bytes
                        v0 = _load_u32x8_stream(src_addr + off0)
                        v1 = _load_u32x8_stream(src_addr + off1)
                        v2 = _load_u32x8_stream(src_addr + off2)
                        v3 = _load_u32x8_stream(src_addr + off3)
                        _store_u32x8_stream(dst_addr + off0, v0)
                        _store_u32x8_stream(dst_addr + off1, v1)
                        _store_u32x8_stream(dst_addr + off2, v2)
                        _store_u32x8_stream(dst_addr + off3, v3)
                        b = b + Int64(4)

                    while b < b_end:
                        off0 = b * block_bytes + t_off
                        v0 = _load_u32x8_stream(src_addr + off0)
                        _store_u32x8_stream(dst_addr + off0, v0)
                        b = b + Int64(1)

                    if split_id == Int32(0):
                        v_idx = (total_full << Int64(_LOG2_THREADS)) + Int64(tid)
                        if v_idx < n_vec32:
                            v_off = v_idx << Int64(5)
                            v0 = _load_u32x8_stream(src_addr + v_off)
                            _store_u32x8_stream(dst_addr + v_off, v0)
                        tail_off = n_vec32 << Int64(5)
                        rem = nbytes - tail_off
                        if rem > Int64(0):
                            _copy_tail_sub32(src_addr + tail_off, dst_addr + tail_off, rem, tid)

                elif (align_bits & Int64(15)) == Int64(0):
                    # 16B-aligned path: 2x-unrolled 128-bit v4.u32 streaming copy.
                    n_vec16 = nbytes >> Int64(4)
                    total_full = n_vec16 >> Int64(_LOG2_THREADS)
                    b_start, b_end = _partition_blocks(total_full, split_id, num_splits)

                    block_bytes = Int64(_THREADS * 16)  # 4096 B
                    t_off = Int64(tid) * Int64(16)
                    b = b_start
                    while b + Int64(2) <= b_end:
                        off0 = b * block_bytes + t_off
                        off1 = off0 + block_bytes
                        v0 = _load_u32x4_stream(src_addr + off0)
                        v1 = _load_u32x4_stream(src_addr + off1)
                        _store_u32x4_stream(dst_addr + off0, v0)
                        _store_u32x4_stream(dst_addr + off1, v1)
                        b = b + Int64(2)

                    while b < b_end:
                        off0 = b * block_bytes + t_off
                        v0 = _load_u32x4_stream(src_addr + off0)
                        _store_u32x4_stream(dst_addr + off0, v0)
                        b = b + Int64(1)

                    if split_id == Int32(0):
                        v_idx = (total_full << Int64(_LOG2_THREADS)) + Int64(tid)
                        if v_idx < n_vec16:
                            v_off = v_idx << Int64(4)
                            v0 = _load_u32x4_stream(src_addr + v_off)
                            _store_u32x4_stream(dst_addr + v_off, v0)
                        tail_off = n_vec16 << Int64(4)
                        rem = nbytes - tail_off
                        if rem > Int64(0):
                            _copy_tail_sub32(src_addr + tail_off, dst_addr + tail_off, rem, tid)

                elif (align_bits & Int64(3)) == Int64(0):
                    # 4B-aligned path: 32-bit u32 copy + 1B tail.
                    n_u32 = nbytes >> Int64(2)
                    total_full = n_u32 >> Int64(_LOG2_THREADS)
                    b_start, b_end = _partition_blocks(total_full, split_id, num_splits)

                    block_bytes = Int64(_THREADS * 4)
                    t_off = Int64(tid) * Int64(4)
                    b = b_start
                    while b < b_end:
                        off0 = b * block_bytes + t_off
                        _store_u32_stream(dst_addr + off0, _load_u32_stream(src_addr + off0))
                        b = b + Int64(1)

                    if split_id == Int32(0):
                        w_idx = (total_full << Int64(_LOG2_THREADS)) + Int64(tid)
                        if w_idx < n_u32:
                            w_off = w_idx << Int64(2)
                            _store_u32_stream(dst_addr + w_off, _load_u32_stream(src_addr + w_off))
                        tail_off = n_u32 << Int64(2)
                        rem = nbytes - tail_off
                        if Int64(tid) < rem:
                            boff = tail_off + Int64(tid)
                            _store_u8_stream(dst_addr + boff, _load_u8_stream(src_addr + boff))

                else:
                    # Unaligned general byte path.
                    total_full = nbytes >> Int64(_LOG2_THREADS)
                    b_start, b_end = _partition_blocks(total_full, split_id, num_splits)
                    b = b_start
                    while b < b_end:
                        off0 = (b << Int64(_LOG2_THREADS)) + Int64(tid)
                        _store_u8_stream(dst_addr + off0, _load_u8_stream(src_addr + off0))
                        b = b + Int64(1)
                    if split_id == Int32(0):
                        idx = (total_full << Int64(_LOG2_THREADS)) + Int64(tid)
                        if idx < nbytes:
                            _store_u8_stream(dst_addr + idx, _load_u8_stream(src_addr + idx))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_kda_state_copy_sm100(
    arch_tag: str,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile KdaStateCopySm100 with TVM-FFI ABI and dynamic SymInt (L, P)."""
    num_layers = cute.sym_int32()
    num_pairs = cute.sym_int32()

    fake_base_ptrs = make_fake_compact_tensor(Int64, (num_layers,), assumed_align=8)
    fake_slot_strides = make_fake_compact_tensor(Int64, (num_layers,), assumed_align=8)
    fake_copy_bytes = make_fake_compact_tensor(Int64, (num_layers,), assumed_align=8)
    fake_src_indices = make_fake_compact_tensor(Int32, (num_pairs,), assumed_align=4)
    fake_dst_indices = make_fake_compact_tensor(Int32, (num_pairs,), assumed_align=4)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        KdaStateCopySm100(use_pdl=use_pdl),
        fake_base_ptrs,
        fake_slot_strides,
        fake_copy_bytes,
        fake_src_indices,
        fake_dst_indices,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_kda_state_copy_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return the single `kda_state_copy` AOT spec (`mode="multi_layer"`)."""
    return [
        CuteAotSpec(
            op_name="kda_state_copy",
            static_key=canonicalize_key(mode="multi_layer"),
            compile_fn=partial(compile_kda_state_copy_sm100, use_pdl=use_pdl),
            description=(
                "Blackwell SM100/SM103 CuTe DSL multi-layer KDA state slot copy "
                "(256-bit v8.u32 streaming, arbitrary dtypes/layouts/L/P, slot-0 guard, "
                "PDL, CUDA Graph safe)"
            ),
        )
    ]


get_aot_specs = get_kda_state_copy_aot_specs

__all__ = [
    "KdaStateCopySm100",
    "compile_kda_state_copy_sm100",
    "get_kda_state_copy_aot_specs",
    "get_aot_specs",
]
