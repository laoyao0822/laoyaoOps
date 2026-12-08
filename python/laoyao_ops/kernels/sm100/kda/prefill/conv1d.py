"""Blackwell SM100/SM103 CuTe DSL AOT kernel for KDA Prefill Causal Conv1D (`kda_causal_conv1d_prefill`).

1-launch packed QKV varlen depthwise causal Conv1D (`d_conv=4`, oldest-tap-first) with:
  - Direct packed `[T, 3*D]` BF16 input (arbitrary row stride for zero-copy `in_proj` slices)
    split directly into 3 contiguous `[T, D]` BF16 output planes (`out_q, out_k, out_v`).
  - Device-side warp-parallel radix-32 search (`vote.sync.ballot` + `popc`) over `cu_seqlens`
    (zero host chunk table, zero `.item()`, 100% CUDA Graph compatible across arbitrary `N`
    sequences including `N > 1024` and empty `seqlen == 0` sequences).
  - Exact FP32 FMA taps (`fma.rn.f32x2` / `FFMA2` on Blackwell SM100/SM103) +
    optional runtime `bias` + optional runtime `SiLU` (`ex2.approx.ftz` + `rcp.approx.ftz`).
  - L1 I-cache-resident unified branch-free predicated loop (`unroll=1`, 8-row register
    prefetch queue, prologue-first HBM prefetch, 0 spills) saturating Blackwell B300 HBM3e.
  - Dual-slot zero-copy COW & slot-0 padding sink semantics:
      * `use_init = (in_slot > 0) and (use_has_init == 0 or has_initial_state[seq] != 0)`
      * Only `chunk == 0` reads `conv_state[in_slot]` (before token loop) and writes
        `conv_state[out_slot]` (after token loop, iff `out_slot > 0`), race-free even when
        `in_slot == out_slot`.
      * `out_slot <= 0` still computes `out_q, out_k, out_v` and skips state write.
  - Both SD (`[num_slots, state_len, 3*D]` transposed to `[num_slots, 3*D, state_len]` with
    `s_dim == 1`) and DS (`[num_slots, 3*D, state_len]` with `s_tap == 1`) layouts via dynamic
    strides on `conv_state`.
  - Optional mid-sequence prefix-cache checkpoint export (`checkpoint_offsets` /
    `checkpoint_state_indices`) aligned with `kda_chunk_prefill`: when `has_ckpts != 0` and
    `1 <= ckpt_off <= seqlen` and `ckpt_slot > 0`, exports the exact `W-1 = 3` pre-activation
    taps ending after `ckpt_off` tokens (blending `conv_state[in_slot]` or zeros when
    `ckpt_off < 3`), race-free even under slot aliasing. When `has_ckpts == 0`, dispatches to
    the unchanged fast SD kernel with zero extra register/branch overhead.
  - Only 2 AOT symbols total (`conv_state_dtype` in `{"bf16", "fp32"}`), Programmatic Dependent
    Launch (`use_pdl=True`), and coherent loads (no `.nc`) on all mutable/PDL inputs.

Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
    fn(
        qkv,                      # [T, 3*D] bf16, stride=(s_qkv, 1)
        conv_weight,              # [3*D, 4] fp32 compact
        bias,                     # [bias_len] fp32 compact (ignored if has_bias == 0)
        conv_state,               # [num_slots, 3*D, state_len] (bf16|fp32), stride=(s_slot, s_dim, s_tap)
        cu_seqlens,               # [N + 1] int32 compact
        in_state_indices,         # [N] int32 compact
        out_state_indices,        # [N] int32 compact
        has_initial_state,        # [has_init_len] uint8 compact (ignored if use_has_init == 0)
        checkpoint_offsets,       # [ckpt_off_len] int32 compact (ignored if has_ckpts == 0)
        checkpoint_state_indices, # [ckpt_idx_len] int32 compact (ignored if has_ckpts == 0)
        out_q,                    # [T, D] bf16 compact
        out_k,                    # [T, D] bf16 compact
        out_v,                    # [T, D] bf16 compact
        has_bias,                 # Int32 (0 or 1)
        apply_silu,               # Int32 (0 or 1)
        use_has_init,             # Int32 (0 or 1)
        has_ckpts,                # Int32 (0 or 1)
    )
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
from laoyao_ops.kernels.sm100._utils.ptx import ptr_to_i64

SUPPORTED_CONV_STATE_DTYPES: tuple[str, ...] = ("bf16", "fp32")

_BLOCK_M: int = 8
_NUM_BLOCKS: int = 4
_CHUNK: int = _BLOCK_M * _NUM_BLOCKS  # 32 tokens per warp-chunk
_LOG2_CHUNK: int = 5
_FAST_WARPS_PER_CTA: int = 4
_NEG_LOG2_E: float = -1.4426950408889634


# ---------------------------------------------------------------------------
# Fine-grained inline-PTX primitives (coherent loads, auto-FFMA2 schedulable)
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
def _load_u8_l2(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.u8 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _load_u16_l2(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.u16 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _load_bf16_as_f32_l2(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 x; ld.global.L2::256B.u16 x, [$1]; shl.b32 $0, x, 16; }",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _load_f32_l2(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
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
def _load_u32_l2(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _load_u32x2_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_u32x2_l2_lt(
    addr: Int64, idx: Int32, bound: Int32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Predicated coherent 64-bit load (`idx < bound`); returns `(0, 0)` without faulting when false."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 2)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip), idx.ir_value(loc=loc, ip=ip), bound.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.lt.s32 p, $3, $4; "
        "@p ld.global.L2::256B.v2.b32 {$0,$1}, [$2]; "
        "@!p mov.b32 $0, 0; @!p mov.b32 $1, 0; }",
        "=&r,=&r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_f32x2_b64_l2(addr: Int64, *, loc=None, ip=None) -> Int64:
    """Coherent 64-bit FP32 load packed into a `.b64` `f32x2` register pair."""
    val = llvm.inline_asm(
        Int64.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 a, b; ld.global.L2::256B.v2.f32 {a,b}, [$1]; mov.b64 $0, {a,b}; }",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _store_f32x2_b64(addr: Int64, pair: Int64, *, loc=None, ip=None) -> None:
    """Coalesced 64-bit FP32 store from a packed `.b64` `f32x2` register pair."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), pair.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 a, b; mov.b64 {a,b}, $1; st.global.v2.f32 [$0], {a,b}; }",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_f32x2_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 2)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v2.f32 {$0,$1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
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
def _load_f32x4_l2(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _load_f32x2_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Read-only 64-bit load for static weights/bias."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 2)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::256B.v2.f32 {$0,$1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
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
def _load_f32x4_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """Read-only 128-bit load for static weights/bias."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::256B.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _store_bf16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.global.b16 [$0], b; }",
        "l,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_f32x2(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1,$2};",
        "l,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_f32x4(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1,$2,$3,$4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32_mem(addr: Int64, w0: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), Uint32(w0).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32x2_mem(addr: Int64, w0: Uint32, w1: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1,$2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32_out(addr: Int64, w0: Uint32, *, loc=None, ip=None) -> None:
    """Coalesced 32-bit store to non-aliasing output plane (no memory fence clobber)."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), Uint32(w0).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32x2_out(addr: Int64, w0: Uint32, w1: Uint32, *, loc=None, ip=None) -> None:
    """Coalesced 64-bit store to non-aliasing output plane (no memory fence clobber)."""
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1,$2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_u32x2_out_lt(
    addr: Int64, w0: Uint32, w1: Uint32, idx: Int32, bound: Int32, *, loc=None, ip=None
) -> None:
    """Predicated coalesced 64-bit store to non-aliasing output plane (`idx < bound`)."""
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            idx.ir_value(loc=loc, ip=ip),
            bound.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.lt.s32 p, $3, $4; "
        "@p st.global.v2.b32 [$0], {$1,$2}; }",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pack_f32x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
        "mov.b64 $0, {$1, $2};",
        "=l,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _unpack_bf16x2_f32x2(word: Uint32, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 lo, hi; shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; mov.b64 $0, {lo, hi}; }",
        "=l,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _fma_f32x2(a: Int64, b: Int64, c: Int64, *, loc=None, ip=None) -> Int64:
    """Blackwell SM100/SM103 paired FP32 FMA (`FFMA2`)."""
    val = llvm.inline_asm(
        Int64.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
        "fma.rn.f32x2 $0, $1, $2, $3;",
        "=l,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _mul_f32x2(a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "mul.rn.f32x2 $0, $1, $2;",
        "=l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _add_f32x2(a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "add.rn.f32x2 $0, $1, $2;",
        "=l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _ex2_approx_f32x2(a: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [a.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 x0, x1, y0, y1; mov.b64 {x0, x1}, $1; "
        "ex2.approx.ftz.f32 y0, x0; ex2.approx.ftz.f32 y1, x1; "
        "mov.b64 $0, {y0, y1}; }",
        "=l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _rcp_approx_f32x2(a: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        Int64.mlir_type,
        [a.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 x0, x1, y0, y1; mov.b64 {x0, x1}, $1; "
        "rcp.approx.ftz.f32 y0, x0; rcp.approx.ftz.f32 y1, x1; "
        "mov.b64 $0, {y0, y1}; }",
        "=l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def _cvt_bf16x2_f32x2(a: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [a.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 x0, x1; mov.b64 {x0, x1}, $1; cvt.rn.bf16x2.f32 $0, x1, x0; }",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _uniform_i32(x: Int32, *, loc=None, ip=None) -> Int32:
    """Broadcast lane 0 to all 32 lanes so ptxas promotes warp-uniform scalars to UR."""
    val = llvm.inline_asm(
        Int32.mlir_type,
        [x.ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, 0, 31, 0xffffffff;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def _shfl_idx_i32(val: Int32, src_lane: Int32, *, loc=None, ip=None) -> Int32:
    """Warp-uniform indexed shuffle across all 32 lanes."""
    out = llvm.inline_asm(
        Int32.mlir_type,
        [val.ir_value(loc=loc, ip=ip), src_lane.ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _ballot_popc_nonzero(cond: Int32, *, loc=None, ip=None) -> Int32:
    """Count lanes in the warp where `cond != 0` via vote.sync.ballot + popc (uniform)."""
    val = llvm.inline_asm(
        Int32.mlir_type,
        [cond.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; .reg .b32 m; setp.ne.s32 p, $1, 0; "
        "vote.sync.ballot.b32 m, p, 0xffffffff; popc.b32 m, m; "
        "shfl.sync.idx.b32 $0, m, 0, 31, 0xffffffff; }",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def _unpack_bf16x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    res_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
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
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _pack_u16_pair(lo: Uint32, hi: Uint32, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 s; shl.b32 s, $2, 16; or.b32 $0, $1, s; }",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _fma_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even FP32 FMA (auto-paired into Blackwell FFMA2 by ptxas)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [x.ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [x.ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@cute.jit
def _silu_f32(x: Float32) -> Float32:
    return x * _rcp_approx(Float32(1.0) + _ex2_approx(x * Float32(_NEG_LOG2_E)))


# ---------------------------------------------------------------------------
# General helpers (for general bias / no-SiLU / DS / unaligned / D%64 path)
# ---------------------------------------------------------------------------


@cute.jit
def _load_qkv_general(addr: Int64, qkv_vec_ok: Int32, pairs: cutlass.Constexpr[int]):
    out = cute.make_rmem_tensor((pairs,), Uint32)
    if qkv_vec_ok != Int32(0):
        if cutlass.const_expr(pairs == 2):
            w0, w1 = _load_u32x2_l2(addr)
            out[0] = w0
            out[1] = w1
        else:
            out[0] = _load_u32_l2(addr)
    else:
        for p in cutlass.range_constexpr(pairs):
            lo = _load_u16_l2(addr + Int64(p * 4))
            hi = _load_u16_l2(addr + Int64(p * 4 + 2))
            out[p] = _pack_u16_pair(lo, hi)
    return out


@cute.jit
def _load_conv_state_tap(
    cs_slot_col_addr: Int64,
    s_dim_bytes: Int64,
    tap_offset_bytes: Int64,
    cs_vec_sd: Int32,
    pairs: cutlass.Constexpr[int],
    is_bf16: cutlass.Constexpr[bool],
):
    h = cute.make_rmem_tensor((pairs * 2,), Float32)
    tap_addr = cs_slot_col_addr + tap_offset_bytes
    if cs_vec_sd != Int32(0):
        if cutlass.const_expr(is_bf16):
            if cutlass.const_expr(pairs == 2):
                w0, w1 = _load_u32x2_l2(tap_addr)
                h[0], h[1] = _unpack_bf16x2(w0)
                h[2], h[3] = _unpack_bf16x2(w1)
            else:
                w0 = _load_u32_l2(tap_addr)
                h[0], h[1] = _unpack_bf16x2(w0)
        else:
            if cutlass.const_expr(pairs == 2):
                h[0], h[1], h[2], h[3] = _load_f32x4_l2(tap_addr)
            else:
                h[0], h[1] = _load_f32x2_l2(tap_addr)
    else:
        for k in cutlass.range_constexpr(pairs * 2):
            elem_addr = tap_addr + Int64(k) * s_dim_bytes
            if cutlass.const_expr(is_bf16):
                h[k] = _load_bf16_as_f32_l2(elem_addr)
            else:
                h[k] = _load_f32_l2(elem_addr)
    return h


@cute.jit
def _store_conv_state_tap(
    cs_slot_col_addr: Int64,
    s_dim_bytes: Int64,
    tap_offset_bytes: Int64,
    cs_vec_sd: Int32,
    h,
    pairs: cutlass.Constexpr[int],
    is_bf16: cutlass.Constexpr[bool],
):
    tap_addr = cs_slot_col_addr + tap_offset_bytes
    if cs_vec_sd != Int32(0):
        if cutlass.const_expr(is_bf16):
            if cutlass.const_expr(pairs == 2):
                _store_u32x2_mem(
                    tap_addr,
                    _pack_bf16x2(h[0], h[1]),
                    _pack_bf16x2(h[2], h[3]),
                )
            else:
                _store_u32_mem(tap_addr, _pack_bf16x2(h[0], h[1]))
        else:
            if cutlass.const_expr(pairs == 2):
                _store_f32x4(tap_addr, h[0], h[1], h[2], h[3])
            else:
                _store_f32x2(tap_addr, h[0], h[1])
    else:
        for k in cutlass.range_constexpr(pairs * 2):
            elem_addr = tap_addr + Int64(k) * s_dim_bytes
            if cutlass.const_expr(is_bf16):
                _store_bf16_from_f32(elem_addr, h[k])
            else:
                _store_f32(elem_addr, h[k])


@cute.jit
def _radix32_locate(
    cu_base: Int64,
    pid: Int32,
    lane: Int32,
    num_seqs: Int32,
    search_steps: Int32,
    search_stride: Int32,
):
    """Warp-parallel radix-32 search returning `(seq, seq_start, seqlen, chunk, row0)`.

    Issues a single coalesced warp load per radix level (1 load total for `2 <= N <= 31`,
    reusing the loaded `cu_seqlens` values via warp shuffle for `qsl0`, `seq_start`, and `seq_end`).
    """
    lo = Int32(0)
    qsl0 = Int32(0)
    seq_start = Int32(0)
    seq_end = Int32(0)
    if search_steps == Int32(0):
        qsl0 = _uniform_i32(_load_i32_l2(cu_base))
        seq_start = qsl0
        seq_end = _uniform_i32(_load_i32_l2(cu_base + Int64(4)))
    else:
        stride = search_stride
        step = Int32(0)
        last_v = Int32(0)
        last_cnt = Int32(1)
        while step < search_steps:
            idx = lo + lane * stride
            v = Int32(0)
            if idx <= num_seqs:
                v = _load_i32_l2(cu_base + Int64(idx) * Int64(4))
            if step == Int32(0):
                qsl0 = _uniform_i32(v)
            cond = Int32(0)
            if idx < num_seqs:
                g = ((v - qsl0) >> Int32(_LOG2_CHUNK)) + idx
                if g <= pid:
                    cond = Int32(1)
            cnt = _ballot_popc_nonzero(cond)
            lo = lo + (cnt - Int32(1)) * stride
            last_v = v
            last_cnt = cnt
            stride = stride >> Int32(5)
            step = step + Int32(1)
        seq_start = _uniform_i32(_shfl_idx_i32(last_v, last_cnt - Int32(1)))
        if last_cnt < Int32(32):
            seq_end = _uniform_i32(_shfl_idx_i32(last_v, last_cnt))
        else:
            seq_end = _uniform_i32(_load_i32_l2(cu_base + Int64(lo + Int32(1)) * Int64(4)))
    seq = lo
    chunk = pid - (((seq_start - qsl0) >> Int32(_LOG2_CHUNK)) + seq)
    seqlen = seq_end - seq_start
    row0 = chunk << Int32(_LOG2_CHUNK)
    return seq, seq_start, seqlen, chunk, row0


# ---------------------------------------------------------------------------
# Main KDA Prefill Causal Conv1D Kernel Class
# ---------------------------------------------------------------------------


class KdaCausalConv1dPrefillSm100:
    """Blackwell SM100/SM103 CuTe DSL AOT kernel for `kda_causal_conv1d_prefill`."""

    def __init__(self, *, conv_state_dtype: str = "bf16", use_pdl: bool = True) -> None:
        if conv_state_dtype not in SUPPORTED_CONV_STATE_DTYPES:
            raise ValueError(
                f"Unsupported conv_state_dtype={conv_state_dtype!r}; "
                f"expected one of {SUPPORTED_CONV_STATE_DTYPES}"
            )
        self.conv_state_dtype = conv_state_dtype
        self.is_bf16_state = conv_state_dtype == "bf16"
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        bias: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        has_bias: Int32,
        apply_silu: Int32,
        use_has_init: Int32,
        has_ckpts: Int32,
        stream: cuda.CUstream,
    ):
        T = Int32(qkv.shape[0])
        dim = Int32(qkv.shape[1])
        d_proj = Int32(out_q.shape[1])
        num_seqs = Int32(cu_seqlens.shape[0]) - Int32(1)

        if T > Int32(0) and num_seqs > Int32(0) and d_proj > Int32(0):
            search_steps = Int32(0)
            search_stride = Int32(1)
            limit = Int64(1)
            num_seqs64 = Int64(num_seqs)
            while limit < num_seqs64:
                search_steps = search_steps + Int32(1)
                search_stride = Int32(limit)
                limit = limit * Int64(32)

            elem_cs_bytes = Int64(2) if cutlass.const_expr(self.is_bf16_state) else Int64(4)
            s_qkv_bytes = Int64(qkv.stride[0]) * Int64(2)
            s_out_bytes = Int64(d_proj) * Int64(2)
            s_slot_bytes = Int64(conv_state.stride[0]) * elem_cs_bytes
            s_dim_bytes = Int64(conv_state.stride[1]) * elem_cs_bytes
            s_tap_bytes = Int64(conv_state.stride[2]) * elem_cs_bytes

            base_qkv = ptr_to_i64(qkv.iterator)
            base_cs = ptr_to_i64(conv_state.iterator)
            is_sd_contig = conv_state.stride[1] == Int64(1)
            num_chunks_ub = (
                ((T + Int32(_CHUNK - 1)) >> Int32(_LOG2_CHUNK))
                if num_seqs == Int32(1)
                else ((T >> Int32(_LOG2_CHUNK)) + num_seqs)
            )

            if (d_proj & Int32(127)) == Int32(0):
                num_col_blocks = dim >> Int32(7)
                fdd_col = cute.fast_divmod_create_divisor_v2(num_col_blocks)
                total_work = num_chunks_ub * num_col_blocks

                qkv_vec_ok = (
                    Int32(1)
                    if (
                        ((base_qkv & Int64(7)) == Int64(0))
                        and ((T <= Int32(1)) or ((s_qkv_bytes & Int64(7)) == Int64(0)))
                    )
                    else Int32(0)
                )
                cs_align_mask = Int64(7) if cutlass.const_expr(self.is_bf16_state) else Int64(15)
                cs_vec_sd = (
                    Int32(1)
                    if (
                        is_sd_contig
                        and ((base_cs & cs_align_mask) == Int64(0))
                        and ((s_slot_bytes & cs_align_mask) == Int64(0))
                        and ((s_tap_bytes & cs_align_mask) == Int64(0))
                    )
                    else Int32(0)
                )

                # Hot KDA prefill path: 64 regs (32 warps/SM = 8 CTAs/SM x 4 warps), 6.7 TB/s on B300.
                if (
                    qkv_vec_ok != Int32(0)
                    and cs_vec_sd != Int32(0)
                    and has_bias == Int32(0)
                    and apply_silu != Int32(0)
                ):
                    fast_grid = (total_work + Int32(_FAST_WARPS_PER_CTA - 1)) >> Int32(2)
                    if has_ckpts == Int32(0):
                        self._kernel_n128_fast_sd(
                            qkv,
                            conv_weight,
                            conv_state,
                            cu_seqlens,
                            in_state_indices,
                            out_state_indices,
                            has_initial_state,
                            out_q,
                            out_k,
                            out_v,
                            d_proj,
                            num_seqs,
                            search_steps,
                            search_stride,
                            total_work,
                            fdd_col,
                            s_qkv_bytes,
                            s_out_bytes,
                            s_slot_bytes,
                            s_tap_bytes,
                            use_has_init,
                        ).launch(
                            grid=(fast_grid, 1, 1),
                            block=(32 * _FAST_WARPS_PER_CTA, 1, 1),
                            min_blocks_per_mp=8,
                            preferred_smem_carveout=0,
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        self._kernel_n128_fast_sd_ckpt(
                            qkv,
                            conv_weight,
                            conv_state,
                            cu_seqlens,
                            in_state_indices,
                            out_state_indices,
                            has_initial_state,
                            checkpoint_offsets,
                            checkpoint_state_indices,
                            out_q,
                            out_k,
                            out_v,
                            d_proj,
                            num_seqs,
                            search_steps,
                            search_stride,
                            total_work,
                            fdd_col,
                            s_qkv_bytes,
                            s_out_bytes,
                            s_slot_bytes,
                            s_tap_bytes,
                            use_has_init,
                        ).launch(
                            grid=(fast_grid, 1, 1),
                            block=(32 * _FAST_WARPS_PER_CTA, 1, 1),
                            min_blocks_per_mp=8,
                            preferred_smem_carveout=0,
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                else:
                    self._kernel_n128_general(
                        qkv,
                        conv_weight,
                        bias,
                        conv_state,
                        cu_seqlens,
                        in_state_indices,
                        out_state_indices,
                        has_initial_state,
                        checkpoint_offsets,
                        checkpoint_state_indices,
                        out_q,
                        out_k,
                        out_v,
                        d_proj,
                        num_seqs,
                        search_steps,
                        search_stride,
                        total_work,
                        fdd_col,
                        s_qkv_bytes,
                        s_slot_bytes,
                        s_dim_bytes,
                        s_tap_bytes,
                        qkv_vec_ok,
                        cs_vec_sd,
                        has_bias,
                        apply_silu,
                        use_has_init,
                        has_ckpts,
                    ).launch(
                        grid=(total_work, 1, 1),
                        block=(32, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            else:
                num_col_blocks = dim >> Int32(6)
                fdd_col = cute.fast_divmod_create_divisor_v2(num_col_blocks)
                total_work = num_chunks_ub * num_col_blocks

                qkv_vec_ok = (
                    Int32(1)
                    if (
                        ((base_qkv & Int64(3)) == Int64(0))
                        and ((T <= Int32(1)) or ((s_qkv_bytes & Int64(3)) == Int64(0)))
                    )
                    else Int32(0)
                )
                cs_align_mask = Int64(3) if cutlass.const_expr(self.is_bf16_state) else Int64(7)
                cs_vec_sd = (
                    Int32(1)
                    if (
                        is_sd_contig
                        and ((base_cs & cs_align_mask) == Int64(0))
                        and ((s_slot_bytes & cs_align_mask) == Int64(0))
                        and ((s_tap_bytes & cs_align_mask) == Int64(0))
                    )
                    else Int32(0)
                )

                self._kernel_n64_general(
                    qkv,
                    conv_weight,
                    bias,
                    conv_state,
                    cu_seqlens,
                    in_state_indices,
                    out_state_indices,
                    has_initial_state,
                    checkpoint_offsets,
                    checkpoint_state_indices,
                    out_q,
                    out_k,
                    out_v,
                    d_proj,
                    num_seqs,
                    search_steps,
                    search_stride,
                    total_work,
                    fdd_col,
                    s_qkv_bytes,
                    s_slot_bytes,
                    s_dim_bytes,
                    s_tap_bytes,
                    qkv_vec_ok,
                    cs_vec_sd,
                    has_bias,
                    apply_silu,
                    use_has_init,
                    has_ckpts,
                ).launch(
                    grid=(total_work, 1, 1),
                    block=(32, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _store_fast_sd_bf16_taps(
        self,
        cs_dst: Int64,
        x_seq_end: Int64,
        s_qkv_bytes: Int64,
        s_tap_bytes: Int64,
        end_off: Int32,
        it1_0: Uint32,
        it1_1: Uint32,
        it2_0: Uint32,
        it2_1: Uint32,
    ):
        """Write 3 BF16 SD taps ending at 1-based token count `end_off >= 1`."""
        n0_0 = Uint32(0); n0_1 = Uint32(0)
        n1_0 = Uint32(0); n1_1 = Uint32(0)
        n2_0 = Uint32(0); n2_1 = Uint32(0)
        if end_off >= Int32(3):
            n0_0, n0_1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(3)) * s_qkv_bytes)
            n1_0, n1_1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(2)) * s_qkv_bytes)
            n2_0, n2_1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(1)) * s_qkv_bytes)
        elif end_off == Int32(1):
            n0_0 = it1_0; n0_1 = it1_1
            n1_0 = it2_0; n1_1 = it2_1
            n2_0, n2_1 = _load_u32x2_l2(x_seq_end)
        else:
            n0_0 = it2_0; n0_1 = it2_1
            n1_0, n1_1 = _load_u32x2_l2(x_seq_end)
            n2_0, n2_1 = _load_u32x2_l2(x_seq_end + s_qkv_bytes)
        _store_u32x2_mem(cs_dst, n0_0, n0_1)
        _store_u32x2_mem(cs_dst + s_tap_bytes, n1_0, n1_1)
        _store_u32x2_mem(cs_dst + Int64(2) * s_tap_bytes, n2_0, n2_1)

    @cute.jit
    def _store_fast_sd_fp32_taps(
        self,
        cs_dst: Int64,
        x_seq_end: Int64,
        s_qkv_bytes: Int64,
        s_tap_bytes: Int64,
        end_off: Int32,
        fp1_0: Int64,
        fp1_1: Int64,
        fp2_0: Int64,
        fp2_1: Int64,
    ):
        """Write 3 FP32 SD taps ending at 1-based token count `end_off >= 1`."""
        p00 = Int64(0); p01 = Int64(0)
        p10 = Int64(0); p11 = Int64(0)
        p20 = Int64(0); p21 = Int64(0)
        if end_off >= Int32(3):
            a0, a1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(3)) * s_qkv_bytes)
            b0, b1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(2)) * s_qkv_bytes)
            c0, c1 = _load_u32x2_l2(x_seq_end + Int64(end_off - Int32(1)) * s_qkv_bytes)
            p00 = _unpack_bf16x2_f32x2(a0); p01 = _unpack_bf16x2_f32x2(a1)
            p10 = _unpack_bf16x2_f32x2(b0); p11 = _unpack_bf16x2_f32x2(b1)
            p20 = _unpack_bf16x2_f32x2(c0); p21 = _unpack_bf16x2_f32x2(c1)
        elif end_off == Int32(1):
            p00 = fp1_0; p01 = fp1_1
            p10 = fp2_0; p11 = fp2_1
            c0, c1 = _load_u32x2_l2(x_seq_end)
            p20 = _unpack_bf16x2_f32x2(c0); p21 = _unpack_bf16x2_f32x2(c1)
        else:
            p00 = fp2_0; p01 = fp2_1
            b0, b1 = _load_u32x2_l2(x_seq_end)
            c0, c1 = _load_u32x2_l2(x_seq_end + s_qkv_bytes)
            p10 = _unpack_bf16x2_f32x2(b0); p11 = _unpack_bf16x2_f32x2(b1)
            p20 = _unpack_bf16x2_f32x2(c0); p21 = _unpack_bf16x2_f32x2(c1)
        _store_f32x2_b64(cs_dst, p00)
        _store_f32x2_b64(cs_dst + Int64(8), p01)
        _store_f32x2_b64(cs_dst + s_tap_bytes, p10)
        _store_f32x2_b64(cs_dst + s_tap_bytes + Int64(8), p11)
        _store_f32x2_b64(cs_dst + Int64(2) * s_tap_bytes, p20)
        _store_f32x2_b64(cs_dst + Int64(2) * s_tap_bytes + Int64(8), p21)

    @cute.jit
    def _run_fast_sd_body(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_out_bytes: Int64,
        s_slot_bytes: Int64,
        s_tap_bytes: Int64,
        use_has_init: Int32,
        has_ckpt_static: cutlass.Constexpr[bool],
    ):
        """Hot-path KDA prefill body (D%128==0, SD conv_state, SiLU, no bias): 64 regs, 0 spills."""
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        work_id = _uniform_i32(bx * Int32(_FAST_WARPS_PER_CTA) + (tid >> Int32(5)))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if work_id < total_work:
            pid, col_block = divmod(work_id, fdd_col)
            seq, seq_start, seqlen, chunk, row0 = _radix32_locate(
                ptr_to_i64(cu_seqlens.iterator),
                pid,
                lane,
                num_seqs,
                search_steps,
                search_stride,
            )

            if row0 < seqlen:
                end = row0 + Int32(_CHUNK)
                if seqlen < end:
                    end = seqlen

                col0 = col_block << Int32(7)
                my_col = col0 + (lane << Int32(2))
                x_seq = (
                    ptr_to_i64(qkv.iterator)
                    + Int64(seq_start) * s_qkv_bytes
                    + Int64(my_col) * Int64(2)
                )

                out_base = ptr_to_i64(out_q.iterator)
                local_col = my_col
                if col0 >= d_proj:
                    if col0 < Int32(2) * d_proj:
                        out_base = ptr_to_i64(out_k.iterator)
                        local_col = my_col - d_proj
                    else:
                        out_base = ptr_to_i64(out_v.iterator)
                        local_col = my_col - Int32(2) * d_proj
                o_seq = out_base + Int64(seq_start) * s_out_bytes + Int64(local_col) * Int64(2)

                # Start chunk==0 state metadata loads before q_buf prefetch to overlap cold HBM latency.
                in_slot = Int32(0)
                has_init_flag = Uint32(1)
                if chunk == Int32(0):
                    in_slot = _uniform_i32(
                        _load_i32_l2(ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4))
                    )
                    if use_has_init != Int32(0):
                        has_init_flag = _load_u8_l2(
                            ptr_to_i64(has_initial_state.iterator) + Int64(seq)
                        )

                # Prologue-first predicated prefetch of first 8 qkv rows.
                q_buf = cute.make_rmem_tensor((_BLOCK_M, 2), Uint32)
                xp = x_seq + Int64(row0) * s_qkv_bytes
                for i in cutlass.range_constexpr(_BLOCK_M):
                    rw0, rw1 = _load_u32x2_l2_lt(xp, row0 + Int32(i), end)
                    q_buf[i, 0] = rw0
                    q_buf[i, 1] = rw1
                    xp = xp + s_qkv_bytes

                h0_01 = Int64(0)
                h0_23 = Int64(0)
                h1_01 = Int64(0)
                h1_23 = Int64(0)
                h2_01 = Int64(0)
                h2_23 = Int64(0)

                if chunk > Int32(0):
                    a0, a1 = _load_u32x2_l2(x_seq + Int64(row0 - Int32(3)) * s_qkv_bytes)
                    b0, b1 = _load_u32x2_l2(x_seq + Int64(row0 - Int32(2)) * s_qkv_bytes)
                    c0, c1 = _load_u32x2_l2(x_seq + Int64(row0 - Int32(1)) * s_qkv_bytes)
                    h0_01 = _unpack_bf16x2_f32x2(a0)
                    h0_23 = _unpack_bf16x2_f32x2(a1)
                    h1_01 = _unpack_bf16x2_f32x2(b0)
                    h1_23 = _unpack_bf16x2_f32x2(b1)
                    h2_01 = _unpack_bf16x2_f32x2(c0)
                    h2_23 = _unpack_bf16x2_f32x2(c1)
                else:
                    if in_slot > Int32(0) and has_init_flag != Uint32(0):
                        elem_b = Int64(2) if cutlass.const_expr(self.is_bf16_state) else Int64(4)
                        cs_in = (
                            ptr_to_i64(conv_state.iterator)
                            + Int64(in_slot) * s_slot_bytes
                            + Int64(my_col) * elem_b
                        )
                        if cutlass.const_expr(self.is_bf16_state):
                            a0, a1 = _load_u32x2_l2(cs_in)
                            b0, b1 = _load_u32x2_l2(cs_in + s_tap_bytes)
                            c0, c1 = _load_u32x2_l2(cs_in + Int64(2) * s_tap_bytes)
                            h0_01 = _unpack_bf16x2_f32x2(a0)
                            h0_23 = _unpack_bf16x2_f32x2(a1)
                            h1_01 = _unpack_bf16x2_f32x2(b0)
                            h1_23 = _unpack_bf16x2_f32x2(b1)
                            h2_01 = _unpack_bf16x2_f32x2(c0)
                            h2_23 = _unpack_bf16x2_f32x2(c1)
                        else:
                            h0_01 = _load_f32x2_b64_l2(cs_in)
                            h0_23 = _load_f32x2_b64_l2(cs_in + Int64(8))
                            h1_01 = _load_f32x2_b64_l2(cs_in + s_tap_bytes)
                            h1_23 = _load_f32x2_b64_l2(cs_in + s_tap_bytes + Int64(8))
                            h2_01 = _load_f32x2_b64_l2(cs_in + Int64(2) * s_tap_bytes)
                            h2_23 = _load_f32x2_b64_l2(cs_in + Int64(2) * s_tap_bytes + Int64(8))

                w_base = ptr_to_i64(conv_weight.iterator)
                w00, w10, w20, w30 = _load_f32x4_nc(w_base + Int64(my_col) * Int64(16))
                w01, w11, w21, w31 = _load_f32x4_nc(w_base + Int64(my_col + Int32(1)) * Int64(16))
                w02, w12, w22, w32 = _load_f32x4_nc(w_base + Int64(my_col + Int32(2)) * Int64(16))
                w03, w13, w23, w33 = _load_f32x4_nc(w_base + Int64(my_col + Int32(3)) * Int64(16))
                w0_01 = _pack_f32x2(w00, w01)
                w0_23 = _pack_f32x2(w02, w03)
                w1_01 = _pack_f32x2(w10, w11)
                w1_23 = _pack_f32x2(w12, w13)
                w2_01 = _pack_f32x2(w20, w21)
                w2_23 = _pack_f32x2(w22, w23)
                w3_01 = _pack_f32x2(w30, w31)
                w3_23 = _pack_f32x2(w32, w33)

                neg_log2e_x2 = _pack_f32x2(Float32(_NEG_LOG2_E), Float32(_NEG_LOG2_E))
                one_x2 = _pack_f32x2(Float32(1.0), Float32(1.0))

                op = o_seq + Int64(row0) * s_out_bytes
                num_sub = (end - row0 + Int32(_BLOCK_M - 1)) >> Int32(3)
                r_base = row0

                for _b in cutlass.range(num_sub, unroll=1):
                    for i in cutlass.range_constexpr(_BLOCK_M):
                        ri = r_base + Int32(i)
                        c01 = _unpack_bf16x2_f32x2(q_buf[i, 0])
                        c23 = _unpack_bf16x2_f32x2(q_buf[i, 1])
                        rw0, rw1 = _load_u32x2_l2_lt(xp, ri + Int32(_BLOCK_M), end)
                        xp = xp + s_qkv_bytes
                        q_buf[i, 0] = rw0
                        q_buf[i, 1] = rw1

                        y01 = _fma_f32x2(
                            c01,
                            w3_01,
                            _fma_f32x2(
                                h2_01,
                                w2_01,
                                _fma_f32x2(h1_01, w1_01, _mul_f32x2(h0_01, w0_01)),
                            ),
                        )
                        y23 = _fma_f32x2(
                            c23,
                            w3_23,
                            _fma_f32x2(
                                h2_23,
                                w2_23,
                                _fma_f32x2(h1_23, w1_23, _mul_f32x2(h0_23, w0_23)),
                            ),
                        )

                        s01 = _mul_f32x2(
                            y01,
                            _rcp_approx_f32x2(
                                _add_f32x2(_ex2_approx_f32x2(_mul_f32x2(y01, neg_log2e_x2)), one_x2)
                            ),
                        )
                        s23 = _mul_f32x2(
                            y23,
                            _rcp_approx_f32x2(
                                _add_f32x2(_ex2_approx_f32x2(_mul_f32x2(y23, neg_log2e_x2)), one_x2)
                            ),
                        )

                        ow0 = _cvt_bf16x2_f32x2(s01)
                        ow1 = _cvt_bf16x2_f32x2(s23)

                        h0_01 = h1_01
                        h0_23 = h1_23
                        h1_01 = h2_01
                        h1_23 = h2_23
                        h2_01 = c01
                        h2_23 = c23

                        _store_u32x2_out_lt(op, ow0, ow1, ri, end)
                        op = op + s_out_bytes
                    r_base = r_base + Int32(_BLOCK_M)

                # r_base <= _CHUNK holds iff chunk == 0 (frees chunk register across loop).
                if r_base <= Int32(_CHUNK):
                    if cutlass.const_expr(not has_ckpt_static):
                        out_slot = _load_i32_l2(
                            ptr_to_i64(out_state_indices.iterator) + Int64(seq) * Int64(4)
                        )
                        if out_slot > Int32(0):
                            tid_e, _, _ = cute.arch.thread_idx()
                            bx_e, _, _ = cute.arch.block_idx()
                            _, col_b_e = divmod(
                                _uniform_i32(bx_e * Int32(_FAST_WARPS_PER_CTA) + (tid_e >> Int32(5))),
                                fdd_col,
                            )
                            my_col_e = (col_b_e << Int32(7)) + ((tid_e & Int32(31)) << Int32(2))
                            elem_b = Int64(2) if cutlass.const_expr(self.is_bf16_state) else Int64(4)
                            cs_out = (
                                ptr_to_i64(conv_state.iterator)
                                + Int64(out_slot) * s_slot_bytes
                                + Int64(my_col_e) * elem_b
                            )
                            x_seq_end = xp - Int64(r_base + Int32(_BLOCK_M)) * s_qkv_bytes
                            if seqlen >= Int32(3):
                                a0, a1 = _load_u32x2_l2(x_seq_end + Int64(seqlen - Int32(3)) * s_qkv_bytes)
                                b0, b1 = _load_u32x2_l2(x_seq_end + Int64(seqlen - Int32(2)) * s_qkv_bytes)
                                c0, c1 = _load_u32x2_l2(x_seq_end + Int64(seqlen - Int32(1)) * s_qkv_bytes)
                                if cutlass.const_expr(self.is_bf16_state):
                                    _store_u32x2_mem(cs_out, a0, a1)
                                    _store_u32x2_mem(cs_out + s_tap_bytes, b0, b1)
                                    _store_u32x2_mem(cs_out + Int64(2) * s_tap_bytes, c0, c1)
                                else:
                                    _store_f32x2_b64(cs_out, _unpack_bf16x2_f32x2(a0))
                                    _store_f32x2_b64(cs_out + Int64(8), _unpack_bf16x2_f32x2(a1))
                                    _store_f32x2_b64(cs_out + s_tap_bytes, _unpack_bf16x2_f32x2(b0))
                                    _store_f32x2_b64(cs_out + s_tap_bytes + Int64(8), _unpack_bf16x2_f32x2(b1))
                                    _store_f32x2_b64(cs_out + Int64(2) * s_tap_bytes, _unpack_bf16x2_f32x2(c0))
                                    _store_f32x2_b64(cs_out + Int64(2) * s_tap_bytes + Int64(8), _unpack_bf16x2_f32x2(c1))
                            else:
                                # Rare short sequence (seqlen in {1, 2}): read all 3 taps before writing
                                # so in_slot == out_slot remains 100% race-free.
                                in_slot_s = _uniform_i32(
                                    _load_i32_l2(ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4))
                                )
                                has_init_s = Uint32(1)
                                if use_has_init != Int32(0):
                                    has_init_s = _load_u8_l2(
                                        ptr_to_i64(has_initial_state.iterator) + Int64(seq)
                                    )
                                use_init_s = Int32(1) if (in_slot_s > Int32(0) and has_init_s != Uint32(0)) else Int32(0)
                                cs_in_s = (
                                    ptr_to_i64(conv_state.iterator)
                                    + Int64(in_slot_s) * s_slot_bytes
                                    + Int64(my_col_e) * elem_b
                                )
                                if cutlass.const_expr(self.is_bf16_state):
                                    n0_0 = Uint32(0); n0_1 = Uint32(0)
                                    n1_0 = Uint32(0); n1_1 = Uint32(0)
                                    n2_0 = Uint32(0); n2_1 = Uint32(0)
                                    if seqlen == Int32(1):
                                        if use_init_s != Int32(0):
                                            n0_0, n0_1 = _load_u32x2_l2(cs_in_s + s_tap_bytes)
                                            n1_0, n1_1 = _load_u32x2_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                        n2_0, n2_1 = _load_u32x2_l2(x_seq_end)
                                    else:
                                        if use_init_s != Int32(0):
                                            n0_0, n0_1 = _load_u32x2_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                        n1_0, n1_1 = _load_u32x2_l2(x_seq_end)
                                        n2_0, n2_1 = _load_u32x2_l2(x_seq_end + s_qkv_bytes)
                                    _store_u32x2_mem(cs_out, n0_0, n0_1)
                                    _store_u32x2_mem(cs_out + s_tap_bytes, n1_0, n1_1)
                                    _store_u32x2_mem(cs_out + Int64(2) * s_tap_bytes, n2_0, n2_1)
                                else:
                                    p00 = Int64(0); p01 = Int64(0)
                                    p10 = Int64(0); p11 = Int64(0)
                                    p20 = Int64(0); p21 = Int64(0)
                                    if seqlen == Int32(1):
                                        if use_init_s != Int32(0):
                                            p00 = _load_f32x2_b64_l2(cs_in_s + s_tap_bytes)
                                            p01 = _load_f32x2_b64_l2(cs_in_s + s_tap_bytes + Int64(8))
                                            p10 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                            p11 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes + Int64(8))
                                        c0, c1 = _load_u32x2_l2(x_seq_end)
                                        p20 = _unpack_bf16x2_f32x2(c0)
                                        p21 = _unpack_bf16x2_f32x2(c1)
                                    else:
                                        if use_init_s != Int32(0):
                                            p00 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                            p01 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes + Int64(8))
                                        b0, b1 = _load_u32x2_l2(x_seq_end)
                                        c0, c1 = _load_u32x2_l2(x_seq_end + s_qkv_bytes)
                                        p10 = _unpack_bf16x2_f32x2(b0)
                                        p11 = _unpack_bf16x2_f32x2(b1)
                                        p20 = _unpack_bf16x2_f32x2(c0)
                                        p21 = _unpack_bf16x2_f32x2(c1)
                                    _store_f32x2_b64(cs_out, p00)
                                    _store_f32x2_b64(cs_out + Int64(8), p01)
                                    _store_f32x2_b64(cs_out + s_tap_bytes, p10)
                                    _store_f32x2_b64(cs_out + s_tap_bytes + Int64(8), p11)
                                    _store_f32x2_b64(cs_out + Int64(2) * s_tap_bytes, p20)
                                    _store_f32x2_b64(cs_out + Int64(2) * s_tap_bytes + Int64(8), p21)
                    else:
                        out_slot = _uniform_i32(
                            _load_i32_l2(ptr_to_i64(out_state_indices.iterator) + Int64(seq) * Int64(4))
                        )
                        ckpt_off = _uniform_i32(
                            _load_i32_l2(ptr_to_i64(checkpoint_offsets.iterator) + Int64(seq) * Int64(4))
                        )
                        ckpt_slot = _uniform_i32(
                            _load_i32_l2(ptr_to_i64(checkpoint_state_indices.iterator) + Int64(seq) * Int64(4))
                        )
                        do_ckpt = Int32(0)
                        if ckpt_slot > Int32(0):
                            if ckpt_off > Int32(0):
                                if ckpt_off <= seqlen:
                                    do_ckpt = Int32(1)
                        do_out = Int32(1) if out_slot > Int32(0) else Int32(0)
                        if do_ckpt != Int32(0) or do_out != Int32(0):
                            tid_e, _, _ = cute.arch.thread_idx()
                            bx_e, _, _ = cute.arch.block_idx()
                            _, col_b_e = divmod(
                                _uniform_i32(bx_e * Int32(_FAST_WARPS_PER_CTA) + (tid_e >> Int32(5))),
                                fdd_col,
                            )
                            my_col_e = (col_b_e << Int32(7)) + ((tid_e & Int32(31)) << Int32(2))
                            elem_b = Int64(2) if cutlass.const_expr(self.is_bf16_state) else Int64(4)
                            cs_col_base = ptr_to_i64(conv_state.iterator) + Int64(my_col_e) * elem_b
                            x_seq_end = xp - Int64(r_base + Int32(_BLOCK_M)) * s_qkv_bytes
                            need_init = Int32(0)
                            if do_ckpt != Int32(0):
                                if ckpt_off < Int32(3):
                                    need_init = Int32(1)
                            if do_out != Int32(0):
                                if seqlen < Int32(3):
                                    need_init = Int32(1)
                            if cutlass.const_expr(self.is_bf16_state):
                                it1_0 = Uint32(0); it1_1 = Uint32(0)
                                it2_0 = Uint32(0); it2_1 = Uint32(0)
                                if need_init != Int32(0):
                                    in_slot_s = _uniform_i32(
                                        _load_i32_l2(
                                            ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4)
                                        )
                                    )
                                    has_init_s = Uint32(1)
                                    if use_has_init != Int32(0):
                                        has_init_s = _load_u8_l2(
                                            ptr_to_i64(has_initial_state.iterator) + Int64(seq)
                                        )
                                    if in_slot_s > Int32(0) and has_init_s != Uint32(0):
                                        cs_in_s = cs_col_base + Int64(in_slot_s) * s_slot_bytes
                                        it1_0, it1_1 = _load_u32x2_l2(cs_in_s + s_tap_bytes)
                                        it2_0, it2_1 = _load_u32x2_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                if do_ckpt != Int32(0):
                                    self._store_fast_sd_bf16_taps(
                                        cs_col_base + Int64(ckpt_slot) * s_slot_bytes,
                                        x_seq_end,
                                        s_qkv_bytes,
                                        s_tap_bytes,
                                        ckpt_off,
                                        it1_0,
                                        it1_1,
                                        it2_0,
                                        it2_1,
                                    )
                                if do_out != Int32(0):
                                    self._store_fast_sd_bf16_taps(
                                        cs_col_base + Int64(out_slot) * s_slot_bytes,
                                        x_seq_end,
                                        s_qkv_bytes,
                                        s_tap_bytes,
                                        seqlen,
                                        it1_0,
                                        it1_1,
                                        it2_0,
                                        it2_1,
                                    )
                            else:
                                fp1_0 = Int64(0); fp1_1 = Int64(0)
                                fp2_0 = Int64(0); fp2_1 = Int64(0)
                                if need_init != Int32(0):
                                    in_slot_s = _uniform_i32(
                                        _load_i32_l2(
                                            ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4)
                                        )
                                    )
                                    has_init_s = Uint32(1)
                                    if use_has_init != Int32(0):
                                        has_init_s = _load_u8_l2(
                                            ptr_to_i64(has_initial_state.iterator) + Int64(seq)
                                        )
                                    if in_slot_s > Int32(0) and has_init_s != Uint32(0):
                                        cs_in_s = cs_col_base + Int64(in_slot_s) * s_slot_bytes
                                        fp1_0 = _load_f32x2_b64_l2(cs_in_s + s_tap_bytes)
                                        fp1_1 = _load_f32x2_b64_l2(cs_in_s + s_tap_bytes + Int64(8))
                                        fp2_0 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes)
                                        fp2_1 = _load_f32x2_b64_l2(cs_in_s + Int64(2) * s_tap_bytes + Int64(8))
                                if do_ckpt != Int32(0):
                                    self._store_fast_sd_fp32_taps(
                                        cs_col_base + Int64(ckpt_slot) * s_slot_bytes,
                                        x_seq_end,
                                        s_qkv_bytes,
                                        s_tap_bytes,
                                        ckpt_off,
                                        fp1_0,
                                        fp1_1,
                                        fp2_0,
                                        fp2_1,
                                    )
                                if do_out != Int32(0):
                                    self._store_fast_sd_fp32_taps(
                                        cs_col_base + Int64(out_slot) * s_slot_bytes,
                                        x_seq_end,
                                        s_qkv_bytes,
                                        s_tap_bytes,
                                        seqlen,
                                        fp1_0,
                                        fp1_1,
                                        fp2_0,
                                        fp2_1,
                                    )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_n128_fast_sd(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_out_bytes: Int64,
        s_slot_bytes: Int64,
        s_tap_bytes: Int64,
        use_has_init: Int32,
    ):
        self._run_fast_sd_body(
            qkv,
            conv_weight,
            conv_state,
            cu_seqlens,
            in_state_indices,
            out_state_indices,
            has_initial_state,
            in_state_indices,
            out_state_indices,
            out_q,
            out_k,
            out_v,
            d_proj,
            num_seqs,
            search_steps,
            search_stride,
            total_work,
            fdd_col,
            s_qkv_bytes,
            s_out_bytes,
            s_slot_bytes,
            s_tap_bytes,
            use_has_init,
            False,
        )

    @cute.kernel
    def _kernel_n128_fast_sd_ckpt(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_out_bytes: Int64,
        s_slot_bytes: Int64,
        s_tap_bytes: Int64,
        use_has_init: Int32,
    ):
        self._run_fast_sd_body(
            qkv,
            conv_weight,
            conv_state,
            cu_seqlens,
            in_state_indices,
            out_state_indices,
            has_initial_state,
            checkpoint_offsets,
            checkpoint_state_indices,
            out_q,
            out_k,
            out_v,
            d_proj,
            num_seqs,
            search_steps,
            search_stride,
            total_work,
            fdd_col,
            s_qkv_bytes,
            s_out_bytes,
            s_slot_bytes,
            s_tap_bytes,
            use_has_init,
            True,
        )

    @cute.jit
    def _run_general_body(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        bias: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_slot_bytes: Int64,
        s_dim_bytes: Int64,
        s_tap_bytes: Int64,
        qkv_vec_ok: Int32,
        cs_vec_sd: Int32,
        has_bias: Int32,
        apply_silu: Int32,
        use_has_init: Int32,
        has_ckpts: Int32,
        pairs: cutlass.Constexpr[int],
    ):
        """Universal path supporting bias, activation=none, DS layout, unaligned qkv, and D%64."""
        elems: cutlass.Constexpr[int] = pairs * 2
        block_n: cutlass.Constexpr[int] = 32 * elems

        lane, _, _ = cute.arch.thread_idx()
        work_id, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if work_id < total_work:
            pid, col_block = divmod(work_id, fdd_col)
            seq, seq_start, seqlen, chunk, row0 = _radix32_locate(
                ptr_to_i64(cu_seqlens.iterator),
                pid,
                lane,
                num_seqs,
                search_steps,
                search_stride,
            )

            if row0 < seqlen:
                end = row0 + Int32(_CHUNK)
                if seqlen < end:
                    end = seqlen

                col0 = col_block * Int32(block_n)
                my_col = col0 + lane * Int32(elems)
                x_seq = (
                    ptr_to_i64(qkv.iterator)
                    + Int64(seq_start) * s_qkv_bytes
                    + Int64(my_col) * Int64(2)
                )

                s_out = Int64(d_proj) * Int64(2)
                out_base = ptr_to_i64(out_q.iterator)
                local_col = my_col
                if col0 >= d_proj:
                    if col0 < Int32(2) * d_proj:
                        out_base = ptr_to_i64(out_k.iterator)
                        local_col = my_col - d_proj
                    else:
                        out_base = ptr_to_i64(out_v.iterator)
                        local_col = my_col - Int32(2) * d_proj
                o_seq = out_base + Int64(seq_start) * s_out + Int64(local_col) * Int64(2)

                h0 = cute.make_rmem_tensor((elems,), Float32)
                h1 = cute.make_rmem_tensor((elems,), Float32)
                h2 = cute.make_rmem_tensor((elems,), Float32)

                if chunk > Int32(0):
                    r0_w = _load_qkv_general(x_seq + Int64(row0 - Int32(3)) * s_qkv_bytes, qkv_vec_ok, pairs)
                    r1_w = _load_qkv_general(x_seq + Int64(row0 - Int32(2)) * s_qkv_bytes, qkv_vec_ok, pairs)
                    r2_w = _load_qkv_general(x_seq + Int64(row0 - Int32(1)) * s_qkv_bytes, qkv_vec_ok, pairs)
                    for p in cutlass.range_constexpr(pairs):
                        h0[2 * p], h0[2 * p + 1] = _unpack_bf16x2(r0_w[p])
                        h1[2 * p], h1[2 * p + 1] = _unpack_bf16x2(r1_w[p])
                        h2[2 * p], h2[2 * p + 1] = _unpack_bf16x2(r2_w[p])
                else:
                    in_slot = _load_i32_l2(
                        ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4)
                    )
                    use_init = Int32(0)
                    if in_slot > Int32(0):
                        if use_has_init == Int32(0):
                            use_init = Int32(1)
                        elif _load_u8_l2(ptr_to_i64(has_initial_state.iterator) + Int64(seq)) != Uint32(0):
                            use_init = Int32(1)
                    if use_init != Int32(0):
                        cs_in = (
                            ptr_to_i64(conv_state.iterator)
                            + Int64(in_slot) * s_slot_bytes
                            + Int64(my_col) * s_dim_bytes
                        )
                        t0 = _load_conv_state_tap(cs_in, s_dim_bytes, Int64(0), cs_vec_sd, pairs, self.is_bf16_state)
                        t1 = _load_conv_state_tap(cs_in, s_dim_bytes, s_tap_bytes, cs_vec_sd, pairs, self.is_bf16_state)
                        t2 = _load_conv_state_tap(cs_in, s_dim_bytes, Int64(2) * s_tap_bytes, cs_vec_sd, pairs, self.is_bf16_state)
                        for k in cutlass.range_constexpr(elems):
                            h0[k] = t0[k]
                            h1[k] = t1[k]
                            h2[k] = t2[k]
                    else:
                        for k in cutlass.range_constexpr(elems):
                            h0[k] = Float32(0.0)
                            h1[k] = Float32(0.0)
                            h2[k] = Float32(0.0)

                w_base = ptr_to_i64(conv_weight.iterator)
                w0 = cute.make_rmem_tensor((elems,), Float32)
                w1 = cute.make_rmem_tensor((elems,), Float32)
                w2 = cute.make_rmem_tensor((elems,), Float32)
                w3 = cute.make_rmem_tensor((elems,), Float32)
                for k in cutlass.range_constexpr(elems):
                    tw0, tw1, tw2, tw3 = _load_f32x4_nc(w_base + Int64(my_col + k) * Int64(16))
                    w0[k] = tw0
                    w1[k] = tw1
                    w2[k] = tw2
                    w3[k] = tw3

                b_reg = cute.make_rmem_tensor((elems,), Float32)
                if has_bias != Int32(0):
                    bias_addr = ptr_to_i64(bias.iterator) + Int64(my_col) * Int64(4)
                    if cutlass.const_expr(pairs == 2):
                        b_reg[0], b_reg[1], b_reg[2], b_reg[3] = _load_f32x4_nc(bias_addr)
                    else:
                        b_reg[0], b_reg[1] = _load_f32x2_nc(bias_addr)
                else:
                    for k in cutlass.range_constexpr(elems):
                        b_reg[k] = Float32(0.0)

                xp = x_seq + Int64(row0) * s_qkv_bytes
                op = o_seq + Int64(row0) * s_out
                n_rows = end - row0
                for _r in cutlass.range(n_rows, unroll=1):
                    rw = _load_qkv_general(xp, qkv_vec_ok, pairs)
                    xp = xp + s_qkv_bytes
                    cur_f = cute.make_rmem_tensor((elems,), Float32)
                    y = cute.make_rmem_tensor((elems,), Float32)
                    for p in cutlass.range_constexpr(pairs):
                        cur_f[2 * p], cur_f[2 * p + 1] = _unpack_bf16x2(rw[p])
                    for k in cutlass.range_constexpr(elems):
                        acc = _fma_f32(h0[k], w0[k], b_reg[k])
                        acc = _fma_f32(h1[k], w1[k], acc)
                        acc = _fma_f32(h2[k], w2[k], acc)
                        acc = _fma_f32(cur_f[k], w3[k], acc)
                        y[k] = acc
                    if apply_silu != Int32(0):
                        for k in cutlass.range_constexpr(elems):
                            y[k] = _silu_f32(y[k])
                    for k in cutlass.range_constexpr(elems):
                        h0[k] = h1[k]
                        h1[k] = h2[k]
                        h2[k] = cur_f[k]
                    if cutlass.const_expr(pairs == 2):
                        _store_u32x2_out(op, _pack_bf16x2(y[0], y[1]), _pack_bf16x2(y[2], y[3]))
                    else:
                        _store_u32_out(op, _pack_bf16x2(y[0], y[1]))
                    op = op + s_out

                if chunk == Int32(0):
                    out_slot = _load_i32_l2(
                        ptr_to_i64(out_state_indices.iterator) + Int64(seq) * Int64(4)
                    )
                    if out_slot > Int32(0):
                        if seqlen > Int32(_CHUNK):
                            f0_w = _load_qkv_general(x_seq + Int64(seqlen - Int32(3)) * s_qkv_bytes, qkv_vec_ok, pairs)
                            f1_w = _load_qkv_general(x_seq + Int64(seqlen - Int32(2)) * s_qkv_bytes, qkv_vec_ok, pairs)
                            f2_w = _load_qkv_general(x_seq + Int64(seqlen - Int32(1)) * s_qkv_bytes, qkv_vec_ok, pairs)
                            for p in cutlass.range_constexpr(pairs):
                                h0[2 * p], h0[2 * p + 1] = _unpack_bf16x2(f0_w[p])
                                h1[2 * p], h1[2 * p + 1] = _unpack_bf16x2(f1_w[p])
                                h2[2 * p], h2[2 * p + 1] = _unpack_bf16x2(f2_w[p])
                    if has_ckpts != Int32(0):
                        ckpt_off = _load_i32_l2(
                            ptr_to_i64(checkpoint_offsets.iterator) + Int64(seq) * Int64(4)
                        )
                        ckpt_slot = _load_i32_l2(
                            ptr_to_i64(checkpoint_state_indices.iterator) + Int64(seq) * Int64(4)
                        )
                        if ckpt_slot > Int32(0):
                            if ckpt_off > Int32(0):
                                if ckpt_off <= seqlen:
                                    ch0 = cute.make_rmem_tensor((elems,), Float32)
                                    ch1 = cute.make_rmem_tensor((elems,), Float32)
                                    ch2 = cute.make_rmem_tensor((elems,), Float32)
                                    if ckpt_off >= Int32(3):
                                        c0_w = _load_qkv_general(
                                            x_seq + Int64(ckpt_off - Int32(3)) * s_qkv_bytes,
                                            qkv_vec_ok,
                                            pairs,
                                        )
                                        c1_w = _load_qkv_general(
                                            x_seq + Int64(ckpt_off - Int32(2)) * s_qkv_bytes,
                                            qkv_vec_ok,
                                            pairs,
                                        )
                                        c2_w = _load_qkv_general(
                                            x_seq + Int64(ckpt_off - Int32(1)) * s_qkv_bytes,
                                            qkv_vec_ok,
                                            pairs,
                                        )
                                        for p in cutlass.range_constexpr(pairs):
                                            ch0[2 * p], ch0[2 * p + 1] = _unpack_bf16x2(c0_w[p])
                                            ch1[2 * p], ch1[2 * p + 1] = _unpack_bf16x2(c1_w[p])
                                            ch2[2 * p], ch2[2 * p + 1] = _unpack_bf16x2(c2_w[p])
                                    else:
                                        in_slot_c = _load_i32_l2(
                                            ptr_to_i64(in_state_indices.iterator) + Int64(seq) * Int64(4)
                                        )
                                        use_init_c = Int32(0)
                                        if in_slot_c > Int32(0):
                                            if use_has_init == Int32(0):
                                                use_init_c = Int32(1)
                                            elif _load_u8_l2(
                                                ptr_to_i64(has_initial_state.iterator) + Int64(seq)
                                            ) != Uint32(0):
                                                use_init_c = Int32(1)
                                        for k in cutlass.range_constexpr(elems):
                                            ch0[k] = Float32(0.0)
                                            ch1[k] = Float32(0.0)
                                            ch2[k] = Float32(0.0)
                                        cs_in_c = (
                                            ptr_to_i64(conv_state.iterator)
                                            + Int64(in_slot_c) * s_slot_bytes
                                            + Int64(my_col) * s_dim_bytes
                                        )
                                        if ckpt_off == Int32(1):
                                            if use_init_c != Int32(0):
                                                it1 = _load_conv_state_tap(
                                                    cs_in_c, s_dim_bytes, s_tap_bytes, cs_vec_sd, pairs, self.is_bf16_state
                                                )
                                                it2 = _load_conv_state_tap(
                                                    cs_in_c,
                                                    s_dim_bytes,
                                                    Int64(2) * s_tap_bytes,
                                                    cs_vec_sd,
                                                    pairs,
                                                    self.is_bf16_state,
                                                )
                                                for k in cutlass.range_constexpr(elems):
                                                    ch0[k] = it1[k]
                                                    ch1[k] = it2[k]
                                            c2_w = _load_qkv_general(x_seq, qkv_vec_ok, pairs)
                                            for p in cutlass.range_constexpr(pairs):
                                                ch2[2 * p], ch2[2 * p + 1] = _unpack_bf16x2(c2_w[p])
                                        else:
                                            if use_init_c != Int32(0):
                                                it2 = _load_conv_state_tap(
                                                    cs_in_c,
                                                    s_dim_bytes,
                                                    Int64(2) * s_tap_bytes,
                                                    cs_vec_sd,
                                                    pairs,
                                                    self.is_bf16_state,
                                                )
                                                for k in cutlass.range_constexpr(elems):
                                                    ch0[k] = it2[k]
                                            c1_w = _load_qkv_general(x_seq, qkv_vec_ok, pairs)
                                            c2_w = _load_qkv_general(x_seq + s_qkv_bytes, qkv_vec_ok, pairs)
                                            for p in cutlass.range_constexpr(pairs):
                                                ch1[2 * p], ch1[2 * p + 1] = _unpack_bf16x2(c1_w[p])
                                                ch2[2 * p], ch2[2 * p + 1] = _unpack_bf16x2(c2_w[p])
                                    cs_ckpt = (
                                        ptr_to_i64(conv_state.iterator)
                                        + Int64(ckpt_slot) * s_slot_bytes
                                        + Int64(my_col) * s_dim_bytes
                                    )
                                    _store_conv_state_tap(
                                        cs_ckpt, s_dim_bytes, Int64(0), cs_vec_sd, ch0, pairs, self.is_bf16_state
                                    )
                                    _store_conv_state_tap(
                                        cs_ckpt, s_dim_bytes, s_tap_bytes, cs_vec_sd, ch1, pairs, self.is_bf16_state
                                    )
                                    _store_conv_state_tap(
                                        cs_ckpt,
                                        s_dim_bytes,
                                        Int64(2) * s_tap_bytes,
                                        cs_vec_sd,
                                        ch2,
                                        pairs,
                                        self.is_bf16_state,
                                    )
                    if out_slot > Int32(0):
                        cs_out = (
                            ptr_to_i64(conv_state.iterator)
                            + Int64(out_slot) * s_slot_bytes
                            + Int64(my_col) * s_dim_bytes
                        )
                        _store_conv_state_tap(cs_out, s_dim_bytes, Int64(0), cs_vec_sd, h0, pairs, self.is_bf16_state)
                        _store_conv_state_tap(cs_out, s_dim_bytes, s_tap_bytes, cs_vec_sd, h1, pairs, self.is_bf16_state)
                        _store_conv_state_tap(cs_out, s_dim_bytes, Int64(2) * s_tap_bytes, cs_vec_sd, h2, pairs, self.is_bf16_state)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def _kernel_n128_general(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        bias: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_slot_bytes: Int64,
        s_dim_bytes: Int64,
        s_tap_bytes: Int64,
        qkv_vec_ok: Int32,
        cs_vec_sd: Int32,
        has_bias: Int32,
        apply_silu: Int32,
        use_has_init: Int32,
        has_ckpts: Int32,
    ):
        self._run_general_body(
            qkv,
            conv_weight,
            bias,
            conv_state,
            cu_seqlens,
            in_state_indices,
            out_state_indices,
            has_initial_state,
            checkpoint_offsets,
            checkpoint_state_indices,
            out_q,
            out_k,
            out_v,
            d_proj,
            num_seqs,
            search_steps,
            search_stride,
            total_work,
            fdd_col,
            s_qkv_bytes,
            s_slot_bytes,
            s_dim_bytes,
            s_tap_bytes,
            qkv_vec_ok,
            cs_vec_sd,
            has_bias,
            apply_silu,
            use_has_init,
            has_ckpts,
            2,
        )

    @cute.kernel
    def _kernel_n64_general(
        self,
        qkv: cute.Tensor,
        conv_weight: cute.Tensor,
        bias: cute.Tensor,
        conv_state: cute.Tensor,
        cu_seqlens: cute.Tensor,
        in_state_indices: cute.Tensor,
        out_state_indices: cute.Tensor,
        has_initial_state: cute.Tensor,
        checkpoint_offsets: cute.Tensor,
        checkpoint_state_indices: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        d_proj: Int32,
        num_seqs: Int32,
        search_steps: Int32,
        search_stride: Int32,
        total_work: Int32,
        fdd_col: cute.FastDivmodDivisorV2,
        s_qkv_bytes: Int64,
        s_slot_bytes: Int64,
        s_dim_bytes: Int64,
        s_tap_bytes: Int64,
        qkv_vec_ok: Int32,
        cs_vec_sd: Int32,
        has_bias: Int32,
        apply_silu: Int32,
        use_has_init: Int32,
        has_ckpts: Int32,
    ):
        self._run_general_body(
            qkv,
            conv_weight,
            bias,
            conv_state,
            cu_seqlens,
            in_state_indices,
            out_state_indices,
            has_initial_state,
            checkpoint_offsets,
            checkpoint_state_indices,
            out_q,
            out_k,
            out_v,
            d_proj,
            num_seqs,
            search_steps,
            search_stride,
            total_work,
            fdd_col,
            s_qkv_bytes,
            s_slot_bytes,
            s_dim_bytes,
            s_tap_bytes,
            qkv_vec_ok,
            cs_vec_sd,
            has_bias,
            apply_silu,
            use_has_init,
            has_ckpts,
            1,
        )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_kda_causal_conv1d_prefill_sm100(
    arch_tag: str,
    *,
    conv_state_dtype: str = "bf16",
    use_pdl: bool = True,
) -> Any:
    """Compile KdaCausalConv1dPrefillSm100 with TVM-FFI ABI and dynamic SymInt shapes/strides."""
    t_tok = cute.sym_int32()
    dim = cute.sym_int32(divisibility=64)
    d_proj = cute.sym_int32(divisibility=64)
    s_qkv = cute.sym_int64()
    bias_len = cute.sym_int32()
    num_slots = cute.sym_int32()
    state_len = cute.sym_int32()
    s_slot = cute.sym_int64()
    s_dim = cute.sym_int64()
    s_tap = cute.sym_int64()
    num_cu = cute.sym_int32()
    n_in = cute.sym_int32()
    n_out = cute.sym_int32()
    n_has_init = cute.sym_int32()
    n_ckpt_off = cute.sym_int32()
    n_ckpt_idx = cute.sym_int32()

    cs_dtype = BFloat16 if conv_state_dtype == "bf16" else Float32
    cs_align = 2 if conv_state_dtype == "bf16" else 4

    fake_qkv = make_fake_tensor(
        BFloat16, (t_tok, dim), stride=(s_qkv, 1), assumed_align=2
    )
    fake_w = make_fake_compact_tensor(
        Float32, (dim, 4), stride_order=(1, 0), assumed_align=16
    )
    fake_bias = make_fake_compact_tensor(Float32, (bias_len,), assumed_align=16)
    fake_cs = make_fake_tensor(
        cs_dtype,
        (num_slots, dim, state_len),
        stride=(s_slot, s_dim, s_tap),
        assumed_align=cs_align,
    )
    fake_cu = make_fake_compact_tensor(Int32, (num_cu,), assumed_align=4)
    fake_in_idx = make_fake_compact_tensor(Int32, (n_in,), assumed_align=4)
    fake_out_idx = make_fake_compact_tensor(Int32, (n_out,), assumed_align=4)
    fake_has_init = make_fake_compact_tensor(Uint8, (n_has_init,), assumed_align=1)
    fake_ckpt_off = make_fake_compact_tensor(Int32, (n_ckpt_off,), assumed_align=4)
    fake_ckpt_idx = make_fake_compact_tensor(Int32, (n_ckpt_idx,), assumed_align=4)
    fake_out_q = make_fake_compact_tensor(
        BFloat16, (t_tok, d_proj), stride_order=(1, 0), assumed_align=16
    )
    fake_out_k = make_fake_compact_tensor(
        BFloat16, (t_tok, d_proj), stride_order=(1, 0), assumed_align=16
    )
    fake_out_v = make_fake_compact_tensor(
        BFloat16, (t_tok, d_proj), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        KdaCausalConv1dPrefillSm100(conv_state_dtype=conv_state_dtype, use_pdl=use_pdl),
        fake_qkv,
        fake_w,
        fake_bias,
        fake_cs,
        fake_cu,
        fake_in_idx,
        fake_out_idx,
        fake_has_init,
        fake_ckpt_off,
        fake_ckpt_idx,
        fake_out_q,
        fake_out_k,
        fake_out_v,
        Int32(0),
        Int32(1),
        Int32(1),
        Int32(0),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def get_kda_conv1d_prefill_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return both `kda_causal_conv1d_prefill` AOT specs (`conv_state_dtype` in `{"bf16", "fp32"}`)."""
    specs: list[CuteAotSpec] = []
    for dt in SUPPORTED_CONV_STATE_DTYPES:
        specs.append(
            CuteAotSpec(
                op_name="kda_causal_conv1d_prefill",
                static_key=canonicalize_key(conv_state_dtype=dt),
                compile_fn=partial(
                    compile_kda_causal_conv1d_prefill_sm100,
                    conv_state_dtype=dt,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL 1-launch packed QKV varlen causal Conv1D "
                    f"(d_conv=4, conv_state={dt}, SD/DS dynamic strides, radix-32 varlen, "
                    f"dual-slot COW, prefix checkpoint export, runtime bias/silu/has_init, "
                    f"PDL, CUDA Graph safe)"
                ),
            )
        )
    return specs


get_aot_specs = get_kda_conv1d_prefill_aot_specs

__all__ = [
    "SUPPORTED_CONV_STATE_DTYPES",
    "KdaCausalConv1dPrefillSm100",
    "compile_kda_causal_conv1d_prefill_sm100",
    "get_kda_conv1d_prefill_aot_specs",
    "get_aot_specs",
]
