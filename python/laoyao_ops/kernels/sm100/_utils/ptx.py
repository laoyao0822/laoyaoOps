"""Shared Blackwell SM100/SM103 inline-PTX vector memory, BF16x2, and reduction primitives."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def ptr_to_i64(ptr: Any, *, loc=None, ip=None) -> Int64:
    """Convert a CuTe global memory pointer to a 64-bit integer byte address."""
    return Int64(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def load_u32x8_addr(addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None) -> tuple[Uint32, ...]:
    """256-bit global load (8 x uint32 = 16 x bf16) from a 64-bit byte address."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 8)
    mod = f".{policy}" if policy else ""
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.v8.b32 {{$0,$1,$2,$3,$4,$5,$6,$7}}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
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
def load_u32x4_addr(addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None) -> tuple[Uint32, ...]:
    """128-bit global load (4 x uint32 = 8 x bf16) from a 64-bit byte address."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    mod = f".{policy}" if policy else ""
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.v4.b32 {{$0,$1,$2,$3}}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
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
def store_u32x8_addr(addr: Int64, words: Any, *, loc=None, ip=None) -> None:
    """256-bit global store (8 x uint32 = 16 x bf16) to a 64-bit byte address."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_u32x4_addr(addr: Int64, words: Any, *, loc=None, ip=None) -> None:
    """128-bit global store (4 x uint32 = 8 x bf16) to a 64-bit byte address."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_bf16x8_evict_first(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """128-bit streaming load (8 x bf16) with L2::evict_first + L2::256B, unpacked to 8 x fp32."""
    code = (
        "{ .reg .b32 x<4>; .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {x0,x1,x2,x3}, [$8], pol; "
        "shl.b32 $0, x0, 16; and.b32 $1, x0, 0xffff0000; "
        "shl.b32 $2, x1, 16; and.b32 $3, x1, 0xffff0000; "
        "shl.b32 $4, x2, 16; and.b32 $5, x2, 0xffff0000; "
        "shl.b32 $6, x3, 16; and.b32 $7, x3, 0xffff0000; }"
    )
    ir_type = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def store_bf16x8(ptr_addr: Int64, vals: Any, *, loc=None, ip=None) -> None:
    """Pack 8 x fp32 -> 4 x bf16x2 via cvt.rn.bf16x2.f32 and emit a 128-bit global store."""
    code = (
        "{ .reg .b32 y<4>; "
        "cvt.rn.bf16x2.f32 y0, $2, $1; "
        "cvt.rn.bf16x2.f32 y1, $4, $3; "
        "cvt.rn.bf16x2.f32 y2, $6, $5; "
        "cvt.rn.bf16x2.f32 y3, $8, $7; "
        "st.global.v4.b32 [$0], {y0,y1,y2,y3}; }"
    )
    operands = [ptr_addr.ir_value(loc=loc, ip=ip)] + [v.ir_value(loc=loc, ip=ip) for v in vals]
    llvm.inline_asm(
        None,
        operands,
        code,
        "l,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_bf16x16_evict_first(ptr_addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """256-bit SM100+ streaming load (16 x bf16) with L2::evict_first + L2::256B, unpacked to 16 x fp32."""
    code = (
        "{ .reg .b32 x<8>; .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
        "{x0,x1,x2,x3,x4,x5,x6,x7}, [$16], pol; "
        "shl.b32 $0, x0, 16; and.b32 $1, x0, 0xffff0000; "
        "shl.b32 $2, x1, 16; and.b32 $3, x1, 0xffff0000; "
        "shl.b32 $4, x2, 16; and.b32 $5, x2, 0xffff0000; "
        "shl.b32 $6, x3, 16; and.b32 $7, x3, 0xffff0000; "
        "shl.b32 $8, x4, 16; and.b32 $9, x4, 0xffff0000; "
        "shl.b32 $10, x5, 16; and.b32 $11, x5, 0xffff0000; "
        "shl.b32 $12, x6, 16; and.b32 $13, x6, 0xffff0000; "
        "shl.b32 $14, x7, 16; and.b32 $15, x7, 0xffff0000; }"
    )
    ir_type = llvm.StructType.get_literal([Float32.mlir_type] * 16)
    val = llvm.inline_asm(
        ir_type,
        [ptr_addr.ir_value(loc=loc, ip=ip)],
        code,
        ",".join(["=f"] * 16 + ["l"]),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def store_bf16x16(ptr_addr: Int64, vals: Any, *, loc=None, ip=None) -> None:
    """Pack 16 x fp32 -> 8 x bf16x2 via cvt.rn.bf16x2.f32 and emit a 256-bit SM100+ global store."""
    code = (
        "{ .reg .b32 y<8>; "
        "cvt.rn.bf16x2.f32 y0, $2, $1; "
        "cvt.rn.bf16x2.f32 y1, $4, $3; "
        "cvt.rn.bf16x2.f32 y2, $6, $5; "
        "cvt.rn.bf16x2.f32 y3, $8, $7; "
        "cvt.rn.bf16x2.f32 y4, $10, $9; "
        "cvt.rn.bf16x2.f32 y5, $12, $11; "
        "cvt.rn.bf16x2.f32 y6, $14, $13; "
        "cvt.rn.bf16x2.f32 y7, $16, $15; "
        "st.global.v8.u32 [$0], {y0,y1,y2,y3,y4,y5,y6,y7}; }"
    )
    operands = [ptr_addr.ir_value(loc=loc, ip=ip)] + [v.ir_value(loc=loc, ip=ip) for v in vals]
    llvm.inline_asm(
        None,
        operands,
        code,
        "l," + ",".join(["f"] * 16) + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def add_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Native packed BF16x2 IEEE round-to-nearest-even addition."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "add.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def sq_accum_bf16x2(
    word: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Unpack bf16x2 word to two FP32 values and accumulate x^2 via fma.rn.f32x2."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [
            word.ir_value(loc=loc, ip=ip),
            acc0.ir_value(loc=loc, ip=ip),
            acc1.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 lo, hi; .reg .b64 x2, c2, d2; "
        "shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b64 x2, {lo, hi}; mov.b64 c2, {$3, $4}; "
        "fma.rn.f32x2 d2, x2, x2, c2; mov.b64 {$0, $1}, d2; }",
        "=f,=f,r,f,f",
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
def norm_mul_bf16x2(
    x_word: Uint32, w_word: Uint32, inv_rms: Float32, *, loc=None, ip=None
) -> Uint32:
    """Exact PyTorch BF16 rounding: bf16(bf16(x_f32 * inv_rms) * w_bf16)."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            x_word.ir_value(loc=loc, ip=ip),
            w_word.ir_value(loc=loc, ip=ip),
            inv_rms.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 lo, hi, norm; .reg .f32 y0, y1; .reg .b64 x2, s2, y2; "
        "shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
        "mov.b64 x2, {lo, hi}; mov.b64 s2, {$3, $3}; "
        "mul.rn.f32x2 y2, x2, s2; mov.b64 {y0, y1}, y2; "
        "cvt.rn.bf16x2.f32 norm, y1, y0; "
        "mul.rn.bf16x2 $0, norm, $2; }",
        "=r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def compute_inv_rms(
    total: Float32, eps: Float32, hidden_f32: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute rsqrt(total / H + eps) matching PyTorch CUDA torch.rsqrt (IEEE div + MUFU.RSQ)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [
            total.ir_value(loc=loc, ip=ip),
            eps.ir_value(loc=loc, ip=ip),
            hidden_f32.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .f32 m; div.rn.f32 m, $1, $3; add.rn.f32 m, m, $2; rsqrt.approx.f32 $0, m; }",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@cute.jit
def warp_reduce_sum(val: Float32, width: cutlass.Constexpr[int] = 32) -> Float32:
    """Butterfly shuffle sum across `width` lanes (power-of-two <= 32)."""
    for shift in cutlass.range_constexpr(width.bit_length() - 2, -1, -1):
        val = val + cute.arch.shuffle_sync_bfly(val, 1 << shift)
    return val


def pairwise_sum(vals: list[Float32]) -> Float32:
    """Balanced O(log N) binary tree sum over compile-time Python list of Float32."""
    cur = list(vals)
    while len(cur) > 1:
        nxt: list[Float32] = []
        i = 0
        while i + 1 < len(cur):
            nxt.append(cur[i] + cur[i + 1])
            i += 2
        if i < len(cur):
            nxt.append(cur[i])
        cur = nxt
    return cur[0]
