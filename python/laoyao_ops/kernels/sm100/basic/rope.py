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
- Dual-regime warp scheduling (128 threads = 4 warps/CTA, 100% SM occupancy):
  - `total_heads == 1`: 4 tokens per CTA (`grid=(ceil(T/4), 1, 1)`), optimal for MQA/DSpark
    `k_pe` (`H_q=1, key=None`).
  - `total_heads > 1`: 4 heads of the same token per CTA (`grid=(T, ceil(total_heads/4), 1)`),
    sharing `positions[t]` and L1-hot `cos`/`sin` across all warps in the CTA, supporting
    `T` up to `INT32_MAX`.
- Vectorized 32-bit `bf16x2` loads/stores on aligned interleaved and large even-half NeoX
  heads, with automatic alignment-safe scalar BF16 path for arbitrary strides and odd halves.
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
    ptr_to_i64,
    store_u32x4_addr,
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
def _load_f32x4_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32, Float32, Float32]:
    """128-bit read-only global load of 4 x FP32 (16-byte aligned)."""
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
    return (
        Float32(llvm.extractvalue(Float32.mlir_type, val, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, val, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_u32x2_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """64-bit read-only global load of 2 x uint32 = 4 x BF16 (8-byte aligned)."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type])
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::256B.v2.b32 {$0,$1}, [$2];",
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

            q_ts_ok = (num_tokens == Int32(1)) or ((q_tok_stride_bytes & Int64(15)) == Int64(0))
            q_hs_ok = (h_q <= Int32(1)) or ((q_head_stride_bytes & Int64(15)) == Int64(0))
            k_ts_ok = (num_tokens == Int32(1)) or ((k_tok_stride_bytes & Int64(15)) == Int64(0))
            k_hs_ok = (h_k <= Int32(1)) or ((k_head_stride_bytes & Int64(15)) == Int64(0))
            vec_align_q = ((q_ptr & Int64(15)) == Int64(0)) and q_ts_ok and q_hs_ok
            vec_align_k = (has_key == Int32(0)) or (
                ((k_ptr & Int64(15)) == Int64(0)) and k_ts_ok and k_hs_ok
            )

            vec_div_mask: cutlass.Constexpr[int] = 7 if self.neox else 3
            vec_shift: cutlass.Constexpr[int] = 3 if self.neox else 2
            n_chunks = rope_half >> Int32(vec_shift)
            can_vec = (
                vec_align_q
                and vec_align_k
                and ((rope_half & Int32(vec_div_mask)) == Int32(0))
                and (n_chunks > Int32(0))
                and (n_chunks <= Int32(128))
            )

            if can_vec:
                heads_per_step = Int32(128) // n_chunks
                if total_heads >= heads_per_step:
                    max_splits = (total_heads + heads_per_step - Int32(1)) // heads_per_step
                    target_splits = (Int32(1024) + num_tokens - Int32(1)) // num_tokens
                    ctas_per_tok = max_splits if max_splits < target_splits else target_splits
                    if ctas_per_tok < Int32(1):
                        ctas_per_tok = Int32(1)
                    heads_per_cta = (total_heads + ctas_per_tok - Int32(1)) // ctas_per_tok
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
                        h_q,
                        total_heads,
                        heads_per_cta,
                        n_chunks,
                        heads_per_step,
                        rope_half,
                        cache_half,
                    ).launch(
                        grid=(num_tokens, ctas_per_tok, 1),
                        block=(128, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    max_toks_pack = heads_per_step // total_heads
                    toks_per_cta = (num_tokens + Int32(591)) // Int32(592)
                    if toks_per_cta < Int32(1):
                        toks_per_cta = Int32(1)
                    if toks_per_cta > max_toks_pack:
                        toks_per_cta = max_toks_pack
                    grid_x = (num_tokens + toks_per_cta - Int32(1)) // toks_per_cta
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
                        toks_per_cta,
                        n_chunks,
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
    def _load_cache_f32x4(
        self, base: Int64, elem_off: Int32
    ) -> tuple[Float32, Float32, Float32, Float32]:
        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        if cutlass.const_expr(self.cache_is_bf16):
            addr = base + Int64(elem_off) * Int64(2)
            if (addr & Int64(7)) == Int64(0):
                w0, w1 = _load_u32x2_nc(addr)
                v0, v1 = _unpack_bf16x2(w0)
                v2, v3 = _unpack_bf16x2(w1)
            else:
                v0 = _load_bf16_f32(addr, policy="nc.L2::256B")
                v1 = _load_bf16_f32(addr + Int64(2), policy="nc.L2::256B")
                v2 = _load_bf16_f32(addr + Int64(4), policy="nc.L2::256B")
                v3 = _load_bf16_f32(addr + Int64(6), policy="nc.L2::256B")
        else:
            addr = base + Int64(elem_off) * Int64(4)
            if (addr & Int64(15)) == Int64(0):
                v0, v1, v2, v3 = _load_f32x4_nc(addr)
            else:
                v0 = _load_f32_nc(addr)
                v1 = _load_f32_nc(addr + Int64(4))
                v2 = _load_f32_nc(addr + Int64(8))
                v3 = _load_f32_nc(addr + Int64(12))
        return v0, v1, v2, v3

    @cute.jit
    def _rotate_head_neox_v4(
        self,
        head_addr: Int64,
        chunk_boff: Int64,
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
        x_addr = head_addr + chunk_boff
        y_addr = x_addr + y_byte_off
        xw0, xw1, xw2, xw3 = load_u32x4_addr(x_addr, policy="L2::256B")
        yw0, yw1, yw2, yw3 = load_u32x4_addr(y_addr, policy="L2::256B")
        x0, x1 = _unpack_bf16x2(xw0)
        x2, x3 = _unpack_bf16x2(xw1)
        x4, x5 = _unpack_bf16x2(xw2)
        x6, x7 = _unpack_bf16x2(xw3)
        y0, y1 = _unpack_bf16x2(yw0)
        y2, y3 = _unpack_bf16x2(yw1)
        y4, y5 = _unpack_bf16x2(yw2)
        y6, y7 = _unpack_bf16x2(yw3)
        oxw0 = _pack_bf16x2(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1)
        oxw1 = _pack_bf16x2(x2 * c2 - y2 * s2, x3 * c3 - y3 * s3)
        oxw2 = _pack_bf16x2(x4 * c4 - y4 * s4, x5 * c5 - y5 * s5)
        oxw3 = _pack_bf16x2(x6 * c6 - y6 * s6, x7 * c7 - y7 * s7)
        oyw0 = _pack_bf16x2(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1)
        oyw1 = _pack_bf16x2(y2 * c2 + x2 * s2, y3 * c3 + x3 * s3)
        oyw2 = _pack_bf16x2(y4 * c4 + x4 * s4, y5 * c5 + x5 * s5)
        oyw3 = _pack_bf16x2(y6 * c6 + x6 * s6, y7 * c7 + x7 * s7)
        store_u32x4_addr(x_addr, (oxw0, oxw1, oxw2, oxw3))
        store_u32x4_addr(y_addr, (oyw0, oyw1, oyw2, oyw3))

    @cute.jit
    def _rotate_head_gptj_v4(
        self,
        head_addr: Int64,
        chunk_boff: Int64,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        xy_addr = head_addr + chunk_boff
        w0, w1, w2, w3 = load_u32x4_addr(xy_addr, policy="L2::256B")
        x0, y0 = _unpack_bf16x2(w0)
        x1, y1 = _unpack_bf16x2(w1)
        x2, y2 = _unpack_bf16x2(w2)
        x3, y3 = _unpack_bf16x2(w3)
        ow0 = _pack_bf16x2(x0 * c0 - y0 * s0, y0 * c0 + x0 * s0)
        ow1 = _pack_bf16x2(x1 * c1 - y1 * s1, y1 * c1 + x1 * s1)
        ow2 = _pack_bf16x2(x2 * c2 - y2 * s2, y2 * c2 + x2 * s2)
        ow3 = _pack_bf16x2(x3 * c3 - y3 * s3, y3 * c3 + x3 * s3)
        store_u32x4_addr(xy_addr, (ow0, ow1, ow2, ow3))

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
        h_q: Int32,
        total_heads: Int32,
        heads_per_cta: Int32,
        n_chunks: Int32,
        heads_per_step: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        tok, head_tile, _ = cute.arch.block_idx()

        h_local = tidx // n_chunks
        chunk = tidx - h_local * n_chunks
        h_begin = head_tile * heads_per_cta
        h_end = h_begin + heads_per_cta
        if h_end > total_heads:
            h_end = total_heads

        if h_local < heads_per_step and (h_begin + h_local) < h_end:
            pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
            if pos >= Int64(0):
                cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
                cos_base = cache_ptr + pos * cache_row_stride_bytes
                sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                q_base = q_ptr + Int64(tok) * q_tok_stride_bytes
                k_base = k_ptr + Int64(tok) * k_tok_stride_bytes
                chunk_boff = Int64(chunk) * Int64(16)

                if cutlass.const_expr(self.neox):
                    elem0 = chunk << Int32(3)
                    c0, c1, c2, c3 = self._load_cache_f32x4(cos_base, elem0)
                    c4, c5, c6, c7 = self._load_cache_f32x4(cos_base, elem0 + Int32(4))
                    s0, s1, s2, s3 = self._load_cache_f32x4(sin_base, elem0)
                    s4, s5, s6, s7 = self._load_cache_f32x4(sin_base, elem0 + Int32(4))
                    y_byte_off = Int64(rope_half) * Int64(2)
                    h = h_begin + h_local
                    while h < h_end:
                        head_addr = Int64(0)
                        if h < h_q:
                            head_addr = q_base + Int64(h) * q_head_stride_bytes
                        else:
                            head_addr = k_base + Int64(h - h_q) * k_head_stride_bytes
                        self._rotate_head_neox_v4(
                            head_addr,
                            chunk_boff,
                            y_byte_off,
                            c0, c1, c2, c3, c4, c5, c6, c7,
                            s0, s1, s2, s3, s4, s5, s6, s7,
                        )
                        h = h + heads_per_step
                else:
                    elem0 = chunk << Int32(2)
                    c0, c1, c2, c3 = self._load_cache_f32x4(cos_base, elem0)
                    s0, s1, s2, s3 = self._load_cache_f32x4(sin_base, elem0)
                    h = h_begin + h_local
                    while h < h_end:
                        head_addr = Int64(0)
                        if h < h_q:
                            head_addr = q_base + Int64(h) * q_head_stride_bytes
                        else:
                            head_addr = k_base + Int64(h - h_q) * k_head_stride_bytes
                        self._rotate_head_gptj_v4(
                            head_addr,
                            chunk_boff,
                            c0, c1, c2, c3,
                            s0, s1, s2, s3,
                        )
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
        toks_per_cta: Int32,
        n_chunks: Int32,
        rope_half: Int32,
        cache_half: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        slot = tidx // n_chunks
        chunk = tidx - slot * n_chunks
        slots_per_cta = toks_per_cta * total_heads

        if slot < slots_per_cta:
            tok_local = slot // total_heads
            h = slot - tok_local * total_heads
            tok = bidx * toks_per_cta + tok_local
            if tok < num_tokens:
                pos = self._load_pos(pos_ptr + Int64(tok) * pos_stride_bytes)
                if pos >= Int64(0):
                    cache_elem_bytes: cutlass.Constexpr[int] = 2 if self.cache_is_bf16 else 4
                    cos_base = cache_ptr + pos * cache_row_stride_bytes
                    sin_base = cos_base + Int64(cache_half) * Int64(cache_elem_bytes)
                    chunk_boff = Int64(chunk) * Int64(16)
                    head_addr = Int64(0)
                    if h < h_q:
                        head_addr = (
                            q_ptr
                            + Int64(tok) * q_tok_stride_bytes
                            + Int64(h) * q_head_stride_bytes
                        )
                    else:
                        head_addr = (
                            k_ptr
                            + Int64(tok) * k_tok_stride_bytes
                            + Int64(h - h_q) * k_head_stride_bytes
                        )
                    if cutlass.const_expr(self.neox):
                        elem0 = chunk << Int32(3)
                        c0, c1, c2, c3 = self._load_cache_f32x4(cos_base, elem0)
                        c4, c5, c6, c7 = self._load_cache_f32x4(cos_base, elem0 + Int32(4))
                        s0, s1, s2, s3 = self._load_cache_f32x4(sin_base, elem0)
                        s4, s5, s6, s7 = self._load_cache_f32x4(sin_base, elem0 + Int32(4))
                        self._rotate_head_neox_v4(
                            head_addr,
                            chunk_boff,
                            Int64(rope_half) * Int64(2),
                            c0, c1, c2, c3, c4, c5, c6, c7,
                            s0, s1, s2, s3, s4, s5, s6, s7,
                        )
                    else:
                        elem0 = chunk << Int32(2)
                        c0, c1, c2, c3 = self._load_cache_f32x4(cos_base, elem0)
                        s0, s1, s2, s3 = self._load_cache_f32x4(sin_base, elem0)
                        self._rotate_head_gptj_v4(
                            head_addr,
                            chunk_boff,
                            c0, c1, c2, c3,
                            s0, s1, s2, s3,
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
