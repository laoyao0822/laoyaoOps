"""Blackwell SM100/SM103 CuTe DSL kernels for in-place RoPE (`rotary_embedding` & `index_rope`).

Provides a single unified offline-compiled CuTe DSL AOT kernel (`RotaryEmbeddingSm100`)
serving both `rotary_embedding` and `index_rope` with zero shape whitelists:
- Arbitrary dynamic `T >= 0`, `H_q >= 1`, `H_k >= 0`, `D >= rope_dim`, `rope_dim % 2 == 0`
  (including partial rotary dim `rope_dim <= min(D, cache_rotary_dim)`).
- Arbitrary strided 3D `[T, H, D]` views for `query` and `key` (innermost `stride(-1) == 1`,
  2-byte minimum alignment so even odd-offset slices are safe).
- Optional `key` (`has_key in {0, 1}` — single launch handles both Q+K and Q-only).
- `positions` in `int32` or `int64` (strided 1D allowed); rows with `pos < 0` are safely
  skipped without reading `cos_sin_cache` or modifying `query`/`key`.
- `cos_sin_cache` in `bfloat16` or `float32`, layout `[max_pos, cache_rotary_dim]` where
  `cos = cache[pos, :rope_half]` and `sin = cache[pos, cache_half : cache_half + rope_half]`.
- Both NeoX half-split (`neox=True`: pairs `(i, half + i)`) and GPT-J interleaved
  (`neox=False`: pairs `(2*i, 2*i + 1)`), FP32 compute -> BF16 round-to-nearest-even store.
- Static 128-thread (`4 warps/CTA`, auto `nvvm.reqntid`) vectorized fast path with zero
  shape whitelists and zero GPU integer divisions (`mul.hi.u32` fast-div):
  - 256-bit `ld.global.L2::256B.v8.b32` / `st.global.v8.b32` for GPT-J interleaved (`neox=False`,
    8 pairs = 32B/thread) and interleaved low-register 128-bit `v4` pair loads/stores for NeoX
    (`neox=True`, 8 pairs = 32B/thread), both yielding `n_chunks = rope_half >> 3` (`4` threads/head
    at `D=64`, `32` heads/step/CTA).
  - Decoupled single-launch Q+K grid (`grid=(q_ctas + k_ctas, 1, 1)`): Q uses step-aligned
    2x-pipelined head splits targeting Blackwell SM103 occupancy without CTA storms or `+1`
    tail-head bloat; small `H_k < heads_per_step` (MLA/DSA `H_k=1`, GQA `H_k=8`) packs multiple
    tokens per CTA in parallel with Q.
  - `total_heads < heads_per_step`: multi-token packed CTA (`packed_tok_vec_kernel`) for
    single-head `k_pe` (`H_q=1, key=None`) and small-head regimes.
  - Alignment-safe warp/scalar BF16 fallback paths for unaligned strides, 2B odd offsets, and
    arbitrary even `rope_dim`.
- Programmatic Dependent Launch (`use_pdl=True`) and TVM-FFI env stream auto-injection.

Runtime TVM-FFI signature (stream auto-injected via `use_tvm_ffi_env_stream=True`):
    fn(positions_2d, query_3d, key_3d, cos_sin_cache, rope_half, has_key)
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    load_u32x4_addr,
    load_u32x8_addr,
    ptr_to_i64,
    store_u32x4_addr,
    store_u32x8_addr,
)

SUPPORTED_CACHE_DTYPES: tuple[str, ...] = ("bf16", "fp32")
SUPPORTED_POS_DTYPES: tuple[str, ...] = ("int32", "int64")
SUPPORTED_NEOX_MODES: tuple[bool, ...] = (True, False)


# ---------------------------------------------------------------------------
# Inline-PTX scalar & packed bf16x2 memory/conversion primitives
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
def _load_f32_nc(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::256B.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _load_bf16_f32(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> Float32:
    """Load 1 BF16 element (2-byte aligned) and losslessly widen to FP32."""
    mod = f".{policy}" if policy else ""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 h; .reg .u32 w; "
        f"ld.global{mod}.u16 h, [$1]; "
        "cvt.u32.u16 w, h; shl.b32 w, w, 16; mov.b32 $0, w; }",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _store_bf16_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Round FP32 to BF16 (rn) and store 1 element (2-byte aligned)."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32_addr(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> Uint32:
    mod = f".{policy}" if policy else ""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _store_u32_addr(addr: Int64, word: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), word.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack packed bf16x2 (uint32) into two FP32 values (lo, hi)."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [word.ir_value(loc=loc, ip=ip)],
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
    """Pack two FP32 values (lo -> [15:0], hi -> [31:16]) via cvt.rn.bf16x2.f32."""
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
def _load_f32x8_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """256-bit read-only global load of 8 x FP32 (32-byte aligned)."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::256B.v8.f32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=True,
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
def _load_u32x8_pair(
    addr0: Int64, addr1: Int64, *, loc=None, ip=None
) -> tuple[Uint32, ...]:
    """Emit two back-to-back 256-bit global loads (64B/thread MLP) locked against reordering."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 16)
    val = llvm.inline_asm(
        res_ty,
        [addr0.ir_value(loc=loc, ip=ip), addr1.ir_value(loc=loc, ip=ip)],
        "ld.global.L2::256B.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$16]; "
        "ld.global.L2::256B.v8.b32 {$8,$9,$10,$11,$12,$13,$14,$15}, [$17];",
        ",".join(["=r"] * 16 + ["l", "l"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def _load_u32x4_quad(
    x0: Int64, y0: Int64, x1: Int64, y1: Int64, *, loc=None, ip=None
) -> tuple[Uint32, ...]:
    """Emit four back-to-back 128-bit global loads (64B/thread NeoX MLP) locked against reordering."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 16)
    val = llvm.inline_asm(
        res_ty,
        [
            x0.ir_value(loc=loc, ip=ip),
            y0.ir_value(loc=loc, ip=ip),
            x1.ir_value(loc=loc, ip=ip),
            y1.ir_value(loc=loc, ip=ip),
        ],
        "ld.global.L2::256B.v4.b32 {$0,$1,$2,$3}, [$16]; "
        "ld.global.L2::256B.v4.b32 {$4,$5,$6,$7}, [$17]; "
        "ld.global.L2::256B.v4.b32 {$8,$9,$10,$11}, [$18]; "
        "ld.global.L2::256B.v4.b32 {$12,$13,$14,$15}, [$19];",
        ",".join(["=r"] * 16 + ["l", "l", "l", "l"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, val, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def _umulhi(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """High 32 bits of unsigned 32x32 -> 64-bit multiplication (`mul.hi.u32`)."""
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "mul.hi.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@cute.jit
def _fast_div_params(d: Int32) -> tuple[Uint32, Int32]:
    """Compute exact unsigned magic `(mul, shift)` for `n // d` (`0 <= n < 2^31`, `d >= 1`)."""
    mul = Uint32(0)
    shift = Int32(0)
    if d > Int32(1):
        tmp = d >> Int32(1)
        while tmp > Int32(0):
            shift = shift + Int32(1)
            tmp = tmp >> Int32(1)
        if (d & (d - Int32(1))) != Int32(0):
            d64 = Int64(d)
            num = (Int64(1) << (Int64(32) + Int64(shift))) + d64 - Int64(1)
            mul = Uint32(num // d64)
    return mul, shift


@cute.jit
def _fast_div(n: Int32, mul: Uint32, shift: Int32) -> Int32:
    """Exact unsigned division `n // d` using precomputed `(mul, shift)` (`0 <= n < 2^31`)."""
    res = Int32(0)
    if mul == Uint32(0):
        res = n >> shift
    else:
        res = Int32(_umulhi(Uint32(n), mul) >> Uint32(shift))
    return res


@cute.jit
def _plan_head_splits(
    num_tokens: Int32,
    n_heads: Int32,
    heads_per_step: Int32,
) -> tuple[Int32, Int32]:
    """Choose step-aligned `(splits, heads_per_cta)` targeting ~4 CTAs/SM (592 on 148 SMs)."""
    steps_total = (n_heads + heads_per_step - Int32(1)) // heads_per_step
    desired_splits = Int32(592) // num_tokens
    if desired_splits > steps_total:
        desired_splits = steps_total
    if desired_splits < Int32(1):
        desired_splits = Int32(1)
    steps_per_cta = (steps_total + desired_splits - Int32(1)) // desired_splits
    heads_per_cta = steps_per_cta * heads_per_step
    splits = (n_heads + heads_per_cta - Int32(1)) // heads_per_cta
    return splits, heads_per_cta


# ---------------------------------------------------------------------------
# Unified SM100/SM103 In-Place RoPE Kernel (`rotary_embedding` & `index_rope`)
# ---------------------------------------------------------------------------


class RotaryEmbeddingSm100:
    """Blackwell SM100/SM103 CuTe DSL in-place RoPE for NeoX & GPT-J layouts."""

    def __init__(
        self,
        *,
        cache_dtype: str = "fp32",
        pos_dtype: str = "int64",
        neox: bool = True,
        use_pdl: bool = True,
    ) -> None:
        if cache_dtype not in SUPPORTED_CACHE_DTYPES:
            raise ValueError(f"Unsupported cache_dtype={cache_dtype!r}")
        if pos_dtype not in SUPPORTED_POS_DTYPES:
            raise ValueError(f"Unsupported pos_dtype={pos_dtype!r}")
        self.cache_dtype = cache_dtype
        self.cache_is_bf16 = cache_dtype == "bf16"
        self.pos_dtype = pos_dtype
        self.pos_is_i64 = pos_dtype == "int64"
        self.neox = bool(neox)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        positions: cute.Tensor,      # [T, 1] int32 or int64, stride=(s_pos, 1)
        query: cute.Tensor,          # [T, H_q, D] bf16, stride=(s_qt, s_qh, 1)
        key: cute.Tensor,            # [T_k, H_k, D_k] bf16, stride=(s_kt, s_kh, 1)
        cos_sin_cache: cute.Tensor,  # [max_pos, cache_dim] bf16 or fp32, stride=(s_c, 1)
        rope_half: Int32,            # rope_dim // 2
        has_key: Int32,              # 0 or 1
        stream: cuda.CUstream,
    ):
        num_tokens = Int32(query.shape[0])
        h_q = Int32(query.shape[1])
        h_k = Int32(key.shape[1]) if has_key != Int32(0) else Int32(0)
        total_heads = h_q + h_k

        if num_tokens > Int32(0) and total_heads > Int32(0) and rope_half > Int32(0):
            pos_ptr = ptr_to_i64(positions.iterator)
            q_ptr = ptr_to_i64(query.iterator)
            k_ptr = ptr_to_i64(key.iterator)
            cache_ptr = ptr_to_i64(cos_sin_cache.iterator)

            pos_elem_bytes: cutlass.Constexpr[int] = 8 if self.pos_is_i64 else 4
            cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4

            pos_stride_bytes = Int64(positions.stride[0]) * Int64(pos_elem_bytes)
            q_tok_stride_bytes = Int64(query.stride[0]) * Int64(2)
            q_head_stride_bytes = Int64(query.stride[1]) * Int64(2)
            k_tok_stride_bytes = Int64(key.stride[0]) * Int64(2)
            k_head_stride_bytes = Int64(key.stride[1]) * Int64(2)
            cache_row_stride_bytes = Int64(cos_sin_cache.stride[0]) * Int64(cache_elem_bytes)
            cache_half = Int32(cos_sin_cache.shape[1]) >> Int32(1)

            vec_align_mask: cutlass.Constexpr[int] = 15 if self.neox else 31
            q_ts_ok = (num_tokens == Int32(1)) or (
                (q_tok_stride_bytes & Int64(vec_align_mask)) == Int64(0)
            )
            q_hs_ok = (h_q <= Int32(1)) or (
                (q_head_stride_bytes & Int64(vec_align_mask)) == Int64(0)
            )
            k_ts_ok = (num_tokens == Int32(1)) or (
                (k_tok_stride_bytes & Int64(vec_align_mask)) == Int64(0)
            )
            k_hs_ok = (h_k <= Int32(1)) or (
                (k_head_stride_bytes & Int64(vec_align_mask)) == Int64(0)
            )
            vec_align_q = ((q_ptr & Int64(vec_align_mask)) == Int64(0)) and q_ts_ok and q_hs_ok
            vec_align_k = (has_key == Int32(0)) or (
                ((k_ptr & Int64(vec_align_mask)) == Int64(0)) and k_ts_ok and k_hs_ok
            )
            cache_align_mask: cutlass.Constexpr[int] = 15 if self.cache_is_bf16 else 31
            cache_vec_align = (
                ((cache_ptr & Int64(cache_align_mask)) == Int64(0))
                and ((cache_row_stride_bytes & Int64(cache_align_mask)) == Int64(0))
                and ((cache_half & Int32(7)) == Int32(0))
            )

            n_chunks = rope_half >> Int32(3)
            can_vec = (
                vec_align_q
                and vec_align_k
                and cache_vec_align
                and ((rope_half & Int32(7)) == Int32(0))
                and (n_chunks > Int32(0))
                and (n_chunks <= Int32(128))
                and ((n_chunks & (n_chunks - Int32(1))) == Int32(0))
            )

            if can_vec:
                chunk_shift = Int32(0)
                tmp_c = n_chunks >> Int32(1)
                while tmp_c > Int32(0):
                    chunk_shift = chunk_shift + Int32(1)
                    tmp_c = tmp_c >> Int32(1)
                chunk_mask = n_chunks - Int32(1)
                heads_per_step = Int32(128) >> chunk_shift
                if total_heads >= heads_per_step:
                    q_ctas = Int32(0)
                    q_splits = Int32(1)
                    q_heads_per_cta = Int32(0)
                    q_div_mul = Uint32(0)
                    q_div_shift = Int32(0)
                    if h_q > Int32(0):
                        q_splits, q_heads_per_cta = _plan_head_splits(
                            num_tokens, h_q, heads_per_step
                        )
                        q_div_mul, q_div_shift = _fast_div_params(q_splits)
                        q_ctas = num_tokens * q_splits

                    k_ctas = Int32(0)
                    k_toks_per_cta = Int32(0)
                    k_splits = Int32(1)
                    k_heads_per_cta = Int32(0)
                    k_div_mul = Uint32(0)
                    k_div_shift = Int32(0)
                    if h_k > Int32(0):
                        if h_k < heads_per_step:
                            k_toks_per_cta = heads_per_step // h_k
                            k_ctas = (num_tokens + k_toks_per_cta - Int32(1)) // k_toks_per_cta
                            k_div_mul, k_div_shift = _fast_div_params(h_k)
                        else:
                            k_splits, k_heads_per_cta = _plan_head_splits(
                                num_tokens, h_k, heads_per_step
                            )
                            k_div_mul, k_div_shift = _fast_div_params(k_splits)
                            k_ctas = num_tokens * k_splits

                    is_single_step = (
                        (h_q == Int32(0)) or (q_heads_per_cta == heads_per_step)
                    ) and (
                        (h_k == Int32(0))
                        or (k_toks_per_cta > Int32(0))
                        or (k_heads_per_cta == heads_per_step)
                    )
                    if is_single_step:
                        self.single_step_vec_kernel(
                            pos_ptr,
                            q_ptr,
                            k_ptr,
                            cache_ptr,
                            pos_stride_bytes,
                            q_tok_stride_bytes,
                            q_head_stride_bytes,
                            k_tok_stride_bytes,
                            k_head_stride_bytes,
                            cache_row_stride_bytes,
                            num_tokens,
                            h_q,
                            h_k,
                            q_ctas,
                            q_splits,
                            q_div_mul,
                            q_div_shift,
                            k_toks_per_cta,
                            k_splits,
                            k_div_mul,
                            k_div_shift,
                            chunk_shift,
                            chunk_mask,
                            heads_per_step,
                            rope_half,
                            cache_half,
                        ).launch(
                            grid=(q_ctas + k_ctas, 1, 1),
                            block=(128, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                    else:
                        self.multi_head_vec_kernel(
                            pos_ptr,
                            q_ptr,
                            k_ptr,
                            cache_ptr,
                            pos_stride_bytes,
                            q_tok_stride_bytes,
                            q_head_stride_bytes,
                            k_tok_stride_bytes,
                            k_head_stride_bytes,
                            cache_row_stride_bytes,
                            num_tokens,
                            h_q,
                            h_k,
                            q_ctas,
                            q_splits,
                            q_div_mul,
                            q_div_shift,
                            q_heads_per_cta,
                            k_toks_per_cta,
                            k_splits,
                            k_div_mul,
                            k_div_shift,
                            k_heads_per_cta,
                            chunk_shift,
                            chunk_mask,
                            heads_per_step,
                            rope_half,
                            cache_half,
                        ).launch(
                            grid=(q_ctas + k_ctas, 1, 1),
                            block=(128, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
                else:
                    max_toks_pack = heads_per_step // total_heads
                    toks_per_cta = (num_tokens + Int32(295)) // Int32(296)
                    if toks_per_cta < Int32(1):
                        toks_per_cta = Int32(1)
                    if toks_per_cta > max_toks_pack:
                        toks_per_cta = max_toks_pack
                    grid_x = (num_tokens + toks_per_cta - Int32(1)) // toks_per_cta
                    th_div_mul, th_div_shift = _fast_div_params(total_heads)
                    self.packed_tok_vec_kernel(
                        pos_ptr,
                        q_ptr,
                        k_ptr,
                        cache_ptr,
                        pos_stride_bytes,
                        q_tok_stride_bytes,
                        q_head_stride_bytes,
                        k_tok_stride_bytes,
                        k_head_stride_bytes,
                        cache_row_stride_bytes,
                        num_tokens,
                        h_q,
                        total_heads,
                        th_div_mul,
                        th_div_shift,
                        toks_per_cta,
                        chunk_shift,
                        chunk_mask,
                        rope_half,
                        cache_half,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(128, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
            elif total_heads == Int32(1):
                grid_x = (num_tokens + Int32(3)) >> Int32(2)
                self.single_head_kernel(
                    pos_ptr,
                    q_ptr,
                    cache_ptr,
                    pos_stride_bytes,
                    q_tok_stride_bytes,
                    cache_row_stride_bytes,
                    num_tokens,
                    rope_half,
                    cache_half,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                grid_y = (total_heads + Int32(3)) >> Int32(2)
                self.multi_head_kernel(
                    pos_ptr,
                    q_ptr,
                    k_ptr,
                    cache_ptr,
                    pos_stride_bytes,
                    q_tok_stride_bytes,
                    q_head_stride_bytes,
                    k_tok_stride_bytes,
                    k_head_stride_bytes,
                    cache_row_stride_bytes,
                    h_q,
                    total_heads,
                    rope_half,
                    cache_half,
                ).launch(
                    grid=(num_tokens, grid_y, 1),
                    block=(128, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _load_pos(self, p_addr: Int64) -> Int64:
        pos = Int64(0)
        if cutlass.const_expr(self.pos_is_i64):
            pos = _load_i64_l2(p_addr)
        else:
            pos = Int64(_load_i32_l2(p_addr))
        return pos

    @cute.jit
    def _load_cache_scalar(self, base: Int64, idx: Int32) -> Float32:
        val = Float32(0.0)
        if cutlass.const_expr(self.cache_is_bf16):
            val = _load_bf16_f32(base + Int64(idx) * Int64(2), policy="nc.L2::256B")
        else:
            val = _load_f32_nc(base + Int64(idx) * Int64(4))
        return val

    @cute.jit
    def _load_cache_pair(
        self, base: Int64, pair_idx: Int32, aligned4: Int32
    ) -> tuple[Float32, Float32]:
        v0 = Float32(0.0)
        v1 = Float32(0.0)
        if cutlass.const_expr(self.cache_is_bf16):
            if aligned4 != Int32(0):
                w = _load_u32_addr(base + Int64(pair_idx) * Int64(4), policy="nc.L2::256B")
                v0, v1 = _unpack_bf16x2(w)
            else:
                idx0 = pair_idx << Int32(1)
                v0 = _load_bf16_f32(base + Int64(idx0) * Int64(2), policy="nc.L2::256B")
                v1 = _load_bf16_f32(
                    base + Int64(idx0 + Int32(1)) * Int64(2), policy="nc.L2::256B"
                )
        else:
            idx0 = pair_idx << Int32(1)
            v0 = _load_f32_nc(base + Int64(idx0) * Int64(4))
            v1 = _load_f32_nc(base + Int64(idx0 + Int32(1)) * Int64(4))
        return v0, v1

    @cute.jit
    def _load_cache_f32x8_aligned(
        self, base: Int64, elem_off: Int32
    ) -> tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if cutlass.const_expr(self.cache_is_bf16):
            addr = base + Int64(elem_off) * Int64(2)
            w0, w1, w2, w3 = load_u32x4_addr(addr, policy="nc.L2::256B")
            v0, v1 = _unpack_bf16x2(w0)
            v2, v3 = _unpack_bf16x2(w1)
            v4, v5 = _unpack_bf16x2(w2)
            v6, v7 = _unpack_bf16x2(w3)
        else:
            addr = base + Int64(elem_off) * Int64(4)
            v0, v1, v2, v3, v4, v5, v6, v7 = _load_f32x8_nc(addr)
        return v0, v1, v2, v3, v4, v5, v6, v7

    @cute.jit
    def _compute_store_neox_v4(
        self,
        x_addr: Int64,
        y_addr: Int64,
        xw0: Uint32,
        xw1: Uint32,
        xw2: Uint32,
        xw3: Uint32,
        yw0: Uint32,
        yw1: Uint32,
        yw2: Uint32,
        yw3: Uint32,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
        c4: Float32,
        c5: Float32,
        c6: Float32,
        c7: Float32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        s4: Float32,
        s5: Float32,
        s6: Float32,
        s7: Float32,
    ):
        x0, x1 = _unpack_bf16x2(xw0)
        y0, y1 = _unpack_bf16x2(yw0)
        oxw0 = _pack_bf16x2(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1)
        oyw0 = _pack_bf16x2(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1)
        x2, x3 = _unpack_bf16x2(xw1)
        y2, y3 = _unpack_bf16x2(yw1)
        oxw1 = _pack_bf16x2(x2 * c2 - y2 * s2, x3 * c3 - y3 * s3)
        oyw1 = _pack_bf16x2(y2 * c2 + x2 * s2, y3 * c3 + x3 * s3)
        x4, x5 = _unpack_bf16x2(xw2)
        y4, y5 = _unpack_bf16x2(yw2)
        oxw2 = _pack_bf16x2(x4 * c4 - y4 * s4, x5 * c5 - y5 * s5)
        oyw2 = _pack_bf16x2(y4 * c4 + x4 * s4, y5 * c5 + x5 * s5)
        x6, x7 = _unpack_bf16x2(xw3)
        y6, y7 = _unpack_bf16x2(yw3)
        oxw3 = _pack_bf16x2(x6 * c6 - y6 * s6, x7 * c7 - y7 * s7)
        oyw3 = _pack_bf16x2(y6 * c6 + x6 * s6, y7 * c7 + x7 * s7)
        store_u32x4_addr(x_addr, (oxw0, oxw1, oxw2, oxw3))
        store_u32x4_addr(y_addr, (oyw0, oyw1, oyw2, oyw3))

    @cute.jit
    def _compute_store_gptj_v8(
        self,
        xy_addr: Int64,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        w4: Uint32,
        w5: Uint32,
        w6: Uint32,
        w7: Uint32,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
        c4: Float32,
        c5: Float32,
        c6: Float32,
        c7: Float32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        s4: Float32,
        s5: Float32,
        s6: Float32,
        s7: Float32,
    ):
        x0, y0 = _unpack_bf16x2(w0)
        ow0 = _pack_bf16x2(x0 * c0 - y0 * s0, y0 * c0 + x0 * s0)
        x1, y1 = _unpack_bf16x2(w1)
        ow1 = _pack_bf16x2(x1 * c1 - y1 * s1, y1 * c1 + x1 * s1)
        x2, y2 = _unpack_bf16x2(w2)
        ow2 = _pack_bf16x2(x2 * c2 - y2 * s2, y2 * c2 + x2 * s2)
        x3, y3 = _unpack_bf16x2(w3)
        ow3 = _pack_bf16x2(x3 * c3 - y3 * s3, y3 * c3 + x3 * s3)
        x4, y4 = _unpack_bf16x2(w4)
        ow4 = _pack_bf16x2(x4 * c4 - y4 * s4, y4 * c4 + x4 * s4)
        x5, y5 = _unpack_bf16x2(w5)
        ow5 = _pack_bf16x2(x5 * c5 - y5 * s5, y5 * c5 + x5 * s5)
        x6, y6 = _unpack_bf16x2(w6)
        ow6 = _pack_bf16x2(x6 * c6 - y6 * s6, y6 * c6 + x6 * s6)
        x7, y7 = _unpack_bf16x2(w7)
        ow7 = _pack_bf16x2(x7 * c7 - y7 * s7, y7 * c7 + x7 * s7)
        store_u32x8_addr(xy_addr, (ow0, ow1, ow2, ow3, ow4, ow5, ow6, ow7))

    @cute.jit
    def _rotate_head_vec(
        self,
        addr: Int64,
        y_byte_off: Int64,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
        c4: Float32,
        c5: Float32,
        c6: Float32,
        c7: Float32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        s4: Float32,
        s5: Float32,
        s6: Float32,
        s7: Float32,
    ):
        if cutlass.const_expr(self.neox):
            y_addr = addr + y_byte_off
            xw0, xw1, xw2, xw3 = load_u32x4_addr(addr, policy="L2::256B")
            yw0, yw1, yw2, yw3 = load_u32x4_addr(y_addr, policy="L2::256B")
            self._compute_store_neox_v4(
                addr, y_addr,
                xw0, xw1, xw2, xw3, yw0, yw1, yw2, yw3,
                c0, c1, c2, c3, c4, c5, c6, c7,
                s0, s1, s2, s3, s4, s5, s6, s7,
            )
        else:
            w0, w1, w2, w3, w4, w5, w6, w7 = load_u32x8_addr(addr, policy="L2::256B")
            self._compute_store_gptj_v8(
                addr,
                w0, w1, w2, w3, w4, w5, w6, w7,
                c0, c1, c2, c3, c4, c5, c6, c7,
                s0, s1, s2, s3, s4, s5, s6, s7,
            )

    @cute.jit
    def _rotate_2heads_vec(
        self,
        addr0: Int64,
        addr1: Int64,
        y_byte_off: Int64,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
        c4: Float32,
        c5: Float32,
        c6: Float32,
        c7: Float32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        s4: Float32,
        s5: Float32,
        s6: Float32,
        s7: Float32,
    ):
        """Issue loads for two heads back-to-back (64B/thread MLP) with early store0 release."""
        if cutlass.const_expr(self.neox):
            y0_addr = addr0 + y_byte_off
            y1_addr = addr1 + y_byte_off
            (
                xw0, xw1, xw2, xw3,
                yw0, yw1, yw2, yw3,
                x1w0, x1w1, x1w2, x1w3,
                y1w0, y1w1, y1w2, y1w3,
            ) = _load_u32x4_quad(addr0, y0_addr, addr1, y1_addr)
            # Consume word 0 of head 1 first so ptxas must issue all 4 LDGs before compute,
            # while still retiring store(addr0) early to keep register count <= 64.
            bx0, bx1 = _unpack_bf16x2(x1w0)
            by0, by1 = _unpack_bf16x2(y1w0)
            ox1w0 = _pack_bf16x2(bx0 * c0 - by0 * s0, bx1 * c1 - by1 * s1)
            oy1w0 = _pack_bf16x2(by0 * c0 + bx0 * s0, by1 * c1 + bx1 * s1)

            self._compute_store_neox_v4(
                addr0, y0_addr,
                xw0, xw1, xw2, xw3, yw0, yw1, yw2, yw3,
                c0, c1, c2, c3, c4, c5, c6, c7,
                s0, s1, s2, s3, s4, s5, s6, s7,
            )

            bx2, bx3 = _unpack_bf16x2(x1w1)
            by2, by3 = _unpack_bf16x2(y1w1)
            ox1w1 = _pack_bf16x2(bx2 * c2 - by2 * s2, bx3 * c3 - by3 * s3)
            oy1w1 = _pack_bf16x2(by2 * c2 + bx2 * s2, by3 * c3 + bx3 * s3)
            bx4, bx5 = _unpack_bf16x2(x1w2)
            by4, by5 = _unpack_bf16x2(y1w2)
            ox1w2 = _pack_bf16x2(bx4 * c4 - by4 * s4, bx5 * c5 - by5 * s5)
            oy1w2 = _pack_bf16x2(by4 * c4 + bx4 * s4, by5 * c5 + bx5 * s5)
            bx6, bx7 = _unpack_bf16x2(x1w3)
            by6, by7 = _unpack_bf16x2(y1w3)
            ox1w3 = _pack_bf16x2(bx6 * c6 - by6 * s6, bx7 * c7 - by7 * s7)
            oy1w3 = _pack_bf16x2(by6 * c6 + bx6 * s6, by7 * c7 + bx7 * s7)
            store_u32x4_addr(addr1, (ox1w0, ox1w1, ox1w2, ox1w3))
            store_u32x4_addr(y1_addr, (oy1w0, oy1w1, oy1w2, oy1w3))
        else:
            (
                w0, w1, w2, w3, w4, w5, w6, w7,
                v0, v1, v2, v3, v4, v5, v6, v7,
            ) = _load_u32x8_pair(addr0, addr1)
            # Consume word 0 of head 1 early so ptxas must issue both LDG.256s back-to-back,
            # while still retiring store(addr0) immediately after head 0 finishes.
            vx0, vy0 = _unpack_bf16x2(v0)
            ov0 = _pack_bf16x2(vx0 * c0 - vy0 * s0, vy0 * c0 + vx0 * s0)

            self._compute_store_gptj_v8(
                addr0,
                w0, w1, w2, w3, w4, w5, w6, w7,
                c0, c1, c2, c3, c4, c5, c6, c7,
                s0, s1, s2, s3, s4, s5, s6, s7,
            )

            x1, y1 = _unpack_bf16x2(v1)
            ov1 = _pack_bf16x2(x1 * c1 - y1 * s1, y1 * c1 + x1 * s1)
            x2, y2 = _unpack_bf16x2(v2)
            ov2 = _pack_bf16x2(x2 * c2 - y2 * s2, y2 * c2 + x2 * s2)
            x3, y3 = _unpack_bf16x2(v3)
            ov3 = _pack_bf16x2(x3 * c3 - y3 * s3, y3 * c3 + x3 * s3)
            x4, y4 = _unpack_bf16x2(v4)
            ov4 = _pack_bf16x2(x4 * c4 - y4 * s4, y4 * c4 + x4 * s4)
            x5, y5 = _unpack_bf16x2(v5)
            ov5 = _pack_bf16x2(x5 * c5 - y5 * s5, y5 * c5 + x5 * s5)
            x6, y6 = _unpack_bf16x2(v6)
            ov6 = _pack_bf16x2(x6 * c6 - y6 * s6, y6 * c6 + x6 * s6)
            x7, y7 = _unpack_bf16x2(v7)
            ov7 = _pack_bf16x2(x7 * c7 - y7 * s7, y7 * c7 + x7 * s7)
            store_u32x8_addr(addr1, (ov0, ov1, ov2, ov3, ov4, ov5, ov6, ov7))

    @cute.kernel
    def single_step_vec_kernel(
        self,
        pos_ptr: Int64,
        q_ptr: Int64,
        k_ptr: Int64,
        cache_ptr: Int64,
        pos_stride_bytes: Int64,
        q_tok_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        k_tok_stride_bytes: Int64,
        k_head_stride_bytes: Int64,
        cache_row_stride_bytes: Int64,
        num_tokens: Int32,
        h_q: Int32,
        h_k: Int32,
        q_ctas: Int32,
        q_splits: Int32,
        q_div_mul: Uint32,
        q_div_shift: Int32,
        k_toks_per_cta: Int32,
        k_splits: Int32,
        k_div_mul: Uint32,
        k_div_shift: Int32,
        chunk_shift: Int32,
        chunk_mask: Int32,
        heads_per_step: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        """Register-lean 1-step-per-CTA vectorized kernel (small/mid T & index_rope)."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        h_local = tidx >> chunk_shift
        chunk = tidx & chunk_mask
        cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
        chunk_bytes: cutlass.Constexpr[int] = 16 if self.neox else 32
        chunk_boff = Int64(chunk) * Int64(chunk_bytes)
        y_byte_off = Int64(rope_half) * Int64(2)
        elem0 = chunk << Int32(3)

        if bidx < q_ctas:
            tok = bidx
            head_tile = Int32(0)
            if q_splits > Int32(1):
                tok = _fast_div(bidx, q_div_mul, q_div_shift)
                head_tile = bidx - tok * q_splits
            h = head_tile * heads_per_step + h_local
            if h < h_q:
                pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                if pos >= Int64(0):
                    cos_base = cache_ptr + pos * cache_row_stride_bytes
                    sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                    c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                        cos_base, elem0
                    )
                    s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                        sin_base, elem0
                    )
                    head_addr = (
                        q_ptr
                        + Int64(tok) * q_tok_stride_bytes
                        + Int64(h) * q_head_stride_bytes
                        + chunk_boff
                    )
                    self._rotate_head_vec(
                        head_addr,
                        y_byte_off,
                        c0, c1, c2, c3, c4, c5, c6, c7,
                        s0, s1, s2, s3, s4, s5, s6, s7,
                    )
        else:
            k_bidx = bidx - q_ctas
            if k_toks_per_cta > Int32(0):
                slots_per_cta = k_toks_per_cta * h_k
                if h_local < slots_per_cta:
                    tok_local = h_local
                    kh = Int32(0)
                    if h_k > Int32(1):
                        tok_local = _fast_div(h_local, k_div_mul, k_div_shift)
                        kh = h_local - tok_local * h_k
                    tok = k_bidx * k_toks_per_cta + tok_local
                    if tok < num_tokens:
                        pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                        if pos >= Int64(0):
                            cos_base = cache_ptr + pos * cache_row_stride_bytes
                            sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                            c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                                cos_base, elem0
                            )
                            s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                                sin_base, elem0
                            )
                            head_addr = (
                                k_ptr
                                + Int64(tok) * k_tok_stride_bytes
                                + Int64(kh) * k_head_stride_bytes
                                + chunk_boff
                            )
                            self._rotate_head_vec(
                                head_addr,
                                y_byte_off,
                                c0, c1, c2, c3, c4, c5, c6, c7,
                                s0, s1, s2, s3, s4, s5, s6, s7,
                            )
            else:
                tok = k_bidx
                head_tile = Int32(0)
                if k_splits > Int32(1):
                    tok = _fast_div(k_bidx, k_div_mul, k_div_shift)
                    head_tile = k_bidx - tok * k_splits
                kh = head_tile * heads_per_step + h_local
                if kh < h_k:
                    pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                    if pos >= Int64(0):
                        cos_base = cache_ptr + pos * cache_row_stride_bytes
                        sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                        c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                            cos_base, elem0
                        )
                        s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                            sin_base, elem0
                        )
                        head_addr = (
                            k_ptr
                            + Int64(tok) * k_tok_stride_bytes
                            + Int64(kh) * k_head_stride_bytes
                            + chunk_boff
                        )
                        self._rotate_head_vec(
                            head_addr,
                            y_byte_off,
                            c0, c1, c2, c3, c4, c5, c6, c7,
                            s0, s1, s2, s3, s4, s5, s6, s7,
                        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def multi_head_vec_kernel(
        self,
        pos_ptr: Int64,
        q_ptr: Int64,
        k_ptr: Int64,
        cache_ptr: Int64,
        pos_stride_bytes: Int64,
        q_tok_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        k_tok_stride_bytes: Int64,
        k_head_stride_bytes: Int64,
        cache_row_stride_bytes: Int64,
        num_tokens: Int32,
        h_q: Int32,
        h_k: Int32,
        q_ctas: Int32,
        q_splits: Int32,
        q_div_mul: Uint32,
        q_div_shift: Int32,
        q_heads_per_cta: Int32,
        k_toks_per_cta: Int32,
        k_splits: Int32,
        k_div_mul: Uint32,
        k_div_shift: Int32,
        k_heads_per_cta: Int32,
        chunk_shift: Int32,
        chunk_mask: Int32,
        heads_per_step: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        """Multi-step 2x-pipelined vectorized kernel with decoupled Q/K grid."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        h_local = tidx >> chunk_shift
        chunk = tidx & chunk_mask
        cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
        chunk_bytes: cutlass.Constexpr[int] = 16 if self.neox else 32
        chunk_boff = Int64(chunk) * Int64(chunk_bytes)
        y_byte_off = Int64(rope_half) * Int64(2)
        elem0 = chunk << Int32(3)

        if bidx < q_ctas:
            tok = bidx
            head_tile = Int32(0)
            if q_splits > Int32(1):
                tok = _fast_div(bidx, q_div_mul, q_div_shift)
                head_tile = bidx - tok * q_splits
            h_begin = head_tile * q_heads_per_cta
            h_end = h_begin + q_heads_per_cta
            if h_end > h_q:
                h_end = h_q
            h = h_begin + h_local
            if h < h_end:
                pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                if pos >= Int64(0):
                    cos_base = cache_ptr + pos * cache_row_stride_bytes
                    sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                    c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                        cos_base, elem0
                    )
                    s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                        sin_base, elem0
                    )
                    head_addr = (
                        q_ptr
                        + Int64(tok) * q_tok_stride_bytes
                        + Int64(h) * q_head_stride_bytes
                        + chunk_boff
                    )
                    step_stride = Int64(heads_per_step) * q_head_stride_bytes
                    step2_stride = step_stride + step_stride
                    step2 = heads_per_step << Int32(1)
                    while h + heads_per_step < h_end:
                        self._rotate_2heads_vec(
                            head_addr,
                            head_addr + step_stride,
                            y_byte_off,
                            c0, c1, c2, c3, c4, c5, c6, c7,
                            s0, s1, s2, s3, s4, s5, s6, s7,
                        )
                        head_addr = head_addr + step2_stride
                        h = h + step2
                    if h < h_end:
                        self._rotate_head_vec(
                            head_addr,
                            y_byte_off,
                            c0, c1, c2, c3, c4, c5, c6, c7,
                            s0, s1, s2, s3, s4, s5, s6, s7,
                        )
        else:
            k_bidx = bidx - q_ctas
            if k_toks_per_cta > Int32(0):
                slots_per_cta = k_toks_per_cta * h_k
                if h_local < slots_per_cta:
                    tok_local = h_local
                    kh = Int32(0)
                    if h_k > Int32(1):
                        tok_local = _fast_div(h_local, k_div_mul, k_div_shift)
                        kh = h_local - tok_local * h_k
                    tok = k_bidx * k_toks_per_cta + tok_local
                    if tok < num_tokens:
                        pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                        if pos >= Int64(0):
                            cos_base = cache_ptr + pos * cache_row_stride_bytes
                            sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                            c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                                cos_base, elem0
                            )
                            s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                                sin_base, elem0
                            )
                            head_addr = (
                                k_ptr
                                + Int64(tok) * k_tok_stride_bytes
                                + Int64(kh) * k_head_stride_bytes
                                + chunk_boff
                            )
                            self._rotate_head_vec(
                                head_addr,
                                y_byte_off,
                                c0, c1, c2, c3, c4, c5, c6, c7,
                                s0, s1, s2, s3, s4, s5, s6, s7,
                            )
            else:
                tok = k_bidx
                head_tile = Int32(0)
                if k_splits > Int32(1):
                    tok = _fast_div(k_bidx, k_div_mul, k_div_shift)
                    head_tile = k_bidx - tok * k_splits
                h_begin = head_tile * k_heads_per_cta
                h_end = h_begin + k_heads_per_cta
                if h_end > h_k:
                    h_end = h_k
                h = h_begin + h_local
                if h < h_end:
                    pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                    if pos >= Int64(0):
                        cos_base = cache_ptr + pos * cache_row_stride_bytes
                        sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                        c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                            cos_base, elem0
                        )
                        s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                            sin_base, elem0
                        )
                        head_addr = (
                            k_ptr
                            + Int64(tok) * k_tok_stride_bytes
                            + Int64(h) * k_head_stride_bytes
                            + chunk_boff
                        )
                        step_stride = Int64(heads_per_step) * k_head_stride_bytes
                        while h < h_end:
                            self._rotate_head_vec(
                                head_addr,
                                y_byte_off,
                                c0, c1, c2, c3, c4, c5, c6, c7,
                                s0, s1, s2, s3, s4, s5, s6, s7,
                            )
                            head_addr = head_addr + step_stride
                            h = h + heads_per_step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def packed_tok_vec_kernel(
        self,
        pos_ptr: Int64,
        q_ptr: Int64,
        k_ptr: Int64,
        cache_ptr: Int64,
        pos_stride_bytes: Int64,
        q_tok_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        k_tok_stride_bytes: Int64,
        k_head_stride_bytes: Int64,
        cache_row_stride_bytes: Int64,
        num_tokens: Int32,
        h_q: Int32,
        total_heads: Int32,
        th_div_mul: Uint32,
        th_div_shift: Int32,
        toks_per_cta: Int32,
        chunk_shift: Int32,
        chunk_mask: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        slot = tidx >> chunk_shift
        chunk = tidx & chunk_mask
        slots_per_cta = toks_per_cta * total_heads

        if slot < slots_per_cta:
            tok_local = slot
            h = Int32(0)
            if total_heads > Int32(1):
                tok_local = _fast_div(slot, th_div_mul, th_div_shift)
                h = slot - tok_local * total_heads
            tok = bidx * toks_per_cta + tok_local
            if tok < num_tokens:
                pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                if pos >= Int64(0):
                    cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
                    chunk_bytes: cutlass.Constexpr[int] = 16 if self.neox else 32
                    cos_base = cache_ptr + pos * cache_row_stride_bytes
                    sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                    chunk_boff = Int64(chunk) * Int64(chunk_bytes)
                    y_byte_off = Int64(rope_half) * Int64(2)
                    elem0 = chunk << Int32(3)
                    head_addr = Int64(0)
                    if h < h_q:
                        head_addr = (
                            q_ptr
                            + Int64(tok) * q_tok_stride_bytes
                            + Int64(h) * q_head_stride_bytes
                            + chunk_boff
                        )
                    else:
                        head_addr = (
                            k_ptr
                            + Int64(tok) * k_tok_stride_bytes
                            + Int64(h - h_q) * k_head_stride_bytes
                            + chunk_boff
                        )
                    c0, c1, c2, c3, c4, c5, c6, c7 = self._load_cache_f32x8_aligned(
                        cos_base, elem0
                    )
                    s0, s1, s2, s3, s4, s5, s6, s7 = self._load_cache_f32x8_aligned(
                        sin_base, elem0
                    )
                    self._rotate_head_vec(
                        head_addr,
                        y_byte_off,
                        c0, c1, c2, c3, c4, c5, c6, c7,
                        s0, s1, s2, s3, s4, s5, s6, s7,
                    )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _rotate_warp_head(
        self,
        head_addr: Int64,
        cache_ptr: Int64,
        cache_row_stride_bytes: Int64,
        pos: Int64,
        rope_half: Int32,
        cache_half: Int32,
        lane: Int32,
    ):
        """Rotate one head in-place using 1 warp (32 lanes), assuming pos >= 0."""
        cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
        cos_base = cache_ptr + pos * cache_row_stride_bytes
        sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)

        if cutlass.const_expr(self.neox):
            # NeoX half-split: x at [0..rope_half-1], y at [rope_half..2*rope_half-1].
            # Vectorize bf16x2 when rope_half >= 64, even, and head_addr is 4B-aligned;
            # otherwise 1 pair/lane coalesces 64B (rope_half=32) in 1 single iteration.
            use_vec2 = (
                (rope_half >= Int32(64))
                and ((rope_half & Int32(1)) == Int32(0))
                and ((head_addr & Int64(3)) == Int64(0))
            )
            if use_vec2:
                half_pairs = rope_half >> Int32(1)
                y_byte_off = Int64(rope_half) * Int64(2)
                cos_al4 = Int32(1) if (cos_base & Int64(3)) == Int64(0) else Int32(0)
                sin_al4 = Int32(1) if (sin_base & Int64(3)) == Int64(0) else Int32(0)
                p = lane
                while p < half_pairs:
                    boff = Int64(p) * Int64(4)
                    xw = _load_u32_addr(head_addr + boff, policy="L2::256B")
                    yw = _load_u32_addr(head_addr + y_byte_off + boff, policy="L2::256B")
                    x0, x1 = _unpack_bf16x2(xw)
                    y0, y1 = _unpack_bf16x2(yw)
                    c0, c1 = self._load_cache_pair(cos_base, p, cos_al4)
                    s0, s1 = self._load_cache_pair(sin_base, p, sin_al4)
                    ox0 = x0 * c0 - y0 * s0
                    ox1 = x1 * c1 - y1 * s1
                    oy0 = y0 * c0 + x0 * s0
                    oy1 = y1 * c1 + x1 * s1
                    _store_u32_addr(head_addr + boff, _pack_bf16x2(ox0, ox1))
                    _store_u32_addr(head_addr + y_byte_off + boff, _pack_bf16x2(oy0, oy1))
                    p = p + Int32(32)
            else:
                i = lane
                while i < rope_half:
                    x_addr = head_addr + Int64(i) * Int64(2)
                    y_addr = head_addr + Int64(rope_half + i) * Int64(2)
                    x_f = _load_bf16_f32(x_addr, policy="L2::256B")
                    y_f = _load_bf16_f32(y_addr, policy="L2::256B")
                    c_f = self._load_cache_scalar(cos_base, i)
                    s_f = self._load_cache_scalar(sin_base, i)
                    _store_bf16_f32(x_addr, x_f * c_f - y_f * s_f)
                    _store_bf16_f32(y_addr, y_f * c_f + x_f * s_f)
                    i = i + Int32(32)
        else:
            # GPT-J interleaved: pair i at (2*i, 2*i + 1) -> 1 coalesced u32 when 4B-aligned!
            if (head_addr & Int64(3)) == Int64(0):
                i = lane
                while i < rope_half:
                    xy_addr = head_addr + Int64(i) * Int64(4)
                    xy_w = _load_u32_addr(xy_addr, policy="L2::256B")
                    x_f, y_f = _unpack_bf16x2(xy_w)
                    c_f = self._load_cache_scalar(cos_base, i)
                    s_f = self._load_cache_scalar(sin_base, i)
                    ox = x_f * c_f - y_f * s_f
                    oy = y_f * c_f + x_f * s_f
                    _store_u32_addr(xy_addr, _pack_bf16x2(ox, oy))
                    i = i + Int32(32)
            else:
                i = lane
                while i < rope_half:
                    x_addr = head_addr + Int64(i << Int32(1)) * Int64(2)
                    y_addr = x_addr + Int64(2)
                    x_f = _load_bf16_f32(x_addr, policy="L2::256B")
                    y_f = _load_bf16_f32(y_addr, policy="L2::256B")
                    c_f = self._load_cache_scalar(cos_base, i)
                    s_f = self._load_cache_scalar(sin_base, i)
                    _store_bf16_f32(x_addr, x_f * c_f - y_f * s_f)
                    _store_bf16_f32(y_addr, y_f * c_f + x_f * s_f)
                    i = i + Int32(32)

    @cute.kernel
    def single_head_kernel(
        self,
        pos_ptr: Int64,
        q_ptr: Int64,
        cache_ptr: Int64,
        pos_stride_bytes: Int64,
        q_tok_stride_bytes: Int64,
        cache_row_stride_bytes: Int64,
        num_tokens: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        wid = tidx >> Int32(5)
        lane = tidx & Int32(31)
        tok = (bidx << Int32(2)) + wid

        if tok < num_tokens:
            p_addr = pos_ptr + Int64(tok) * pos_stride_bytes
            pos = self._load_pos(p_addr)
            if pos >= Int64(0):
                head_addr = q_ptr + Int64(tok) * q_tok_stride_bytes
                self._rotate_warp_head(
                    head_addr,
                    cache_ptr,
                    cache_row_stride_bytes,
                    pos,
                    rope_half,
                    cache_half,
                    lane,
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def multi_head_kernel(
        self,
        pos_ptr: Int64,
        q_ptr: Int64,
        k_ptr: Int64,
        cache_ptr: Int64,
        pos_stride_bytes: Int64,
        q_tok_stride_bytes: Int64,
        q_head_stride_bytes: Int64,
        k_tok_stride_bytes: Int64,
        k_head_stride_bytes: Int64,
        cache_row_stride_bytes: Int64,
        h_q: Int32,
        total_heads: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        tok, head_tile, _ = cute.arch.block_idx()
        wid = tidx >> Int32(5)
        lane = tidx & Int32(31)
        h = (head_tile << Int32(2)) + wid

        if h < total_heads:
            p_addr = pos_ptr + Int64(tok) * pos_stride_bytes
            pos = self._load_pos(p_addr)
            if pos >= Int64(0):
                head_addr = Int64(0)
                if h < h_q:
                    head_addr = (
                        q_ptr
                        + Int64(tok) * q_tok_stride_bytes
                        + Int64(h) * q_head_stride_bytes
                    )
                else:
                    kh = h - h_q
                    head_addr = (
                        k_ptr
                        + Int64(tok) * k_tok_stride_bytes
                        + Int64(kh) * k_head_stride_bytes
                    )
                self._rotate_warp_head(
                    head_addr,
                    cache_ptr,
                    cache_row_stride_bytes,
                    pos,
                    rope_half,
                    cache_half,
                    lane,
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration
# ---------------------------------------------------------------------------


def compile_rotary_embedding_sm100(
    arch_tag: str,
    *,
    cache_dtype: str = "fp32",
    pos_dtype: str = "int64",
    neox: bool = True,
    use_pdl: bool = True,
) -> Any:
    """Compile RotaryEmbeddingSm100 with TVM-FFI ABI and fully dynamic SymInt shapes/strides."""
    t_tok = cute.sym_int32()
    h_q = cute.sym_int32()
    d_q = cute.sym_int32()
    t_k = cute.sym_int32()
    h_k = cute.sym_int32()
    d_k = cute.sym_int32()
    max_pos = cute.sym_int32()
    cache_dim = cute.sym_int32()

    s_pos = cute.sym_int64()
    s_qt = cute.sym_int64()
    s_qh = cute.sym_int64()
    s_kt = cute.sym_int64()
    s_kh = cute.sym_int64()
    s_c = cute.sym_int64()

    pos_ty = Int64 if pos_dtype == "int64" else Int32
    pos_align = 8 if pos_dtype == "int64" else 4
    cache_ty = BFloat16 if cache_dtype == "bf16" else Float32
    cache_align = 2 if cache_dtype == "bf16" else 4

    fake_pos = make_fake_tensor(pos_ty, (t_tok, 1), stride=(s_pos, 1), assumed_align=pos_align)
    fake_q = make_fake_tensor(
        BFloat16, (t_tok, h_q, d_q), stride=(s_qt, s_qh, 1), assumed_align=2
    )
    fake_k = make_fake_tensor(
        BFloat16, (t_k, h_k, d_k), stride=(s_kt, s_kh, 1), assumed_align=2
    )
    fake_cache = make_fake_tensor(
        cache_ty, (max_pos, cache_dim), stride=(s_c, 1), assumed_align=cache_align
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        RotaryEmbeddingSm100(
            cache_dtype=cache_dtype,
            pos_dtype=pos_dtype,
            neox=neox,
            use_pdl=use_pdl,
        ),
        fake_pos,
        fake_q,
        fake_k,
        fake_cache,
        Int32(32),
        Int32(1),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def _compile_rope_spec(
    arch_tag: str, cache_dtype: str, pos_dtype: str, neox: bool, use_pdl: bool
) -> Any:
    return compile_rotary_embedding_sm100(
        arch_tag,
        cache_dtype=cache_dtype,
        pos_dtype=pos_dtype,
        neox=neox,
        use_pdl=use_pdl,
    )


def get_rope_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return all 8 `CuteAotSpec` entries for `rotary_embedding` & `index_rope`."""
    specs: list[CuteAotSpec] = []
    for cache_dtype in SUPPORTED_CACHE_DTYPES:
        for pos_dtype in SUPPORTED_POS_DTYPES:
            for neox in SUPPORTED_NEOX_MODES:
                style = "neox" if neox else "gptj"
                specs.append(
                    CuteAotSpec(
                        op_name="rotary_embedding",
                        static_key=canonicalize_key(
                            cache_dtype=cache_dtype,
                            pos_dtype=pos_dtype,
                            neox=neox,
                        ),
                        compile_fn=partial(
                            _compile_rope_spec,
                            cache_dtype=cache_dtype,
                            pos_dtype=pos_dtype,
                            neox=neox,
                            use_pdl=use_pdl,
                        ),
                        description=(
                            f"Blackwell SM100/SM103 CuTe DSL in-place RoPE & Index-RoPE "
                            f"(bf16 q/k, {cache_dtype} cos_sin_cache, {pos_dtype} positions, "
                            f"{style}, dynamic T/H/D/rope_dim, strided views, pos<0 guard, PDL)"
                        ),
                    )
                )
    return specs


get_aot_specs = get_rope_aot_specs

__all__ = [
    "RotaryEmbeddingSm100",
    "compile_rotary_embedding_sm100",
    "get_rope_aot_specs",
    "get_aot_specs",
]
