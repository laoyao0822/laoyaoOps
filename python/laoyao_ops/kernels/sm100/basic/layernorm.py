"""Blackwell SM100/SM103 CuTe DSL kernels for FP32 LayerNorm (`layernorm_fp32`).

Targets Kimi K3.1 Pro DSA Indexer `KimiK3DSAIndexerKNorm` (D=128, BF16/FP32 I/O
with FP32 weight/bias) and universal FP32 LayerNorm for ANY `D > 0, D % 4 == 0`
and ANY `T >= 0` with offline AOT compilation to standalone TVM-FFI `.so`
libraries.

Exact mathematical specification:
    x_f32 = x.float()
    mean  = x_f32.mean(dim=-1, keepdim=True)
    var   = (x_f32 - mean).pow(2).mean(dim=-1, keepdim=True)  # biased (1/D)
    y_f32 = (x_f32 - mean) * torch.rsqrt(var + eps)
    if has_weight:
        y_f32 = y_f32 * weight.float()
    if has_bias:
        y_f32 = y_f32 + bias.float()
    out   = y_f32.to(out_dtype)  # out_dtype in {bf16, fp32}

Key SM100/SM103 design features:
- Static `D = 128` fast path: single HBM read of `x` kept in FP32 registers,
  exact centered variance (`mean = sum(x) / 128`, `var = sum((x - mean)^2) / 128`)
  via warp butterfly shuffle with ZERO SMEM and ZERO CTA barriers, upfront
  non-coherent (`nc`) weight/bias loads overlapped with reduction, and
  dual-regime Decode (`32x1`) / Prefill (`16x16` for bf16->bf16, `32x8` for
  mixed/fp32) CTA dispatch.
- Universal `D = "dynamic"` path (zero shape whitelist, zero length cap):
  1. `D % 8 == 0, D <= 1024`: 1 warp/row, 4 rows/CTA, single-read register-
     cached `x`, ZERO SMEM and ZERO CTA barriers.
  2. `D % 16 == 0, 1024 < D <= 8192` (32B-aligned, low-T decode `T <= 148`):
     single-read, single-barrier lane-0 shifted exact moment LayerNorm with
     256-bit `v8` I/O and analytical warp counts (256 threads for `D <= 4096`,
     512 threads for `4096 < D <= 8192`).
  3. `D % 8 == 0, 1024 < D <= 8192` (prefill `T > 148`, 16B-only aligned, or
     `D % 16 == 8`): 256 threads/row, 48-reg high-occupancy single-read
     register-cached `x` with exact centered variance.
  4. `D > 8192` or `D % 8 == 4`: universal three-pass L1-cached streaming loop
     with 128-bit (`D % 8 == 0`) or safe 64-bit BF16 / 128-bit FP32
     (`D % 8 == 4`) vectors honoring 16-byte tensor alignment.
- Strict zero-dereference guards for optional `weight` (`has_weight == 0`) and
  `bias` (`has_bias == 0`), 64-bit byte addressing, safe in-place (`out is x`),
  safe `T == 0` no-op guard, and Programmatic Dependent Launch (`use_pdl=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    load_u32x4_addr,
    load_u32x8_addr,
    pairwise_sum,
    ptr_to_i64,
    store_bf16x8,
    warp_reduce_sum,
)

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
    or cute_utils.SmemAllocator
)

DTYPE_PAIRS: tuple[tuple[str, str], ...] = (
    ("bf16", "bf16"),
    ("bf16", "fp32"),
    ("fp32", "fp32"),
    ("fp32", "bf16"),
)

_CUTLASS_DTYPES: dict[str, Any] = {
    "bf16": BFloat16,
    "fp32": Float32,
}


# ---------------------------------------------------------------------------
# Local Blackwell SM100/SM103 inline-PTX vector load/store & IEEE FP32 helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def _unpack_bf16x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Losslessly unpack packed bf16x2 (uint32) into two FP32 registers."""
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
def _load_bf16x4_f32(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> tuple[Float32, ...]:
    """64-bit global load (4 x bf16, 8B-aligned) unpacked losslessly to 4 x fp32."""
    mod = f".{policy}" if policy else ""
    code = (
        "{ .reg .b32 x0, x1; "
        f"ld.global{mod}.v2.b32 {{x0,x1}}, [$4]; "
        "shl.b32 $0, x0, 16; and.b32 $1, x0, 0xffff0000; "
        "shl.b32 $2, x1, 16; and.b32 $3, x1, 0xffff0000; }"
    )
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        code,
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
def _load_bf16x8_f32(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> tuple[Float32, ...]:
    """128-bit global load (8 x bf16, 16B-aligned) unpacked losslessly to 8 x fp32."""
    mod = f".{policy}" if policy else ""
    code = (
        "{ .reg .b32 x<4>; "
        f"ld.global{mod}.v4.b32 {{x0,x1,x2,x3}}, [$8]; "
        "shl.b32 $0, x0, 16; and.b32 $1, x0, 0xffff0000; "
        "shl.b32 $2, x1, 16; and.b32 $3, x1, 0xffff0000; "
        "shl.b32 $4, x2, 16; and.b32 $5, x2, 0xffff0000; "
        "shl.b32 $6, x3, 16; and.b32 $7, x3, 0xffff0000; }"
    )
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        code,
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
def _store_bf16x4(addr: Int64, vals: Any, *, loc=None, ip=None) -> None:
    """Pack 4 x fp32 -> 2 x bf16x2 via cvt.rn.bf16x2.f32 and emit a 64-bit global store."""
    code = (
        "{ .reg .b32 y0, y1; "
        "cvt.rn.bf16x2.f32 y0, $2, $1; "
        "cvt.rn.bf16x2.f32 y1, $4, $3; "
        "st.global.v2.b32 [$0], {y0,y1}; }"
    )
    operands = [addr.ir_value(loc=loc, ip=ip)] + [
        Float32(v).ir_value(loc=loc, ip=ip) for v in vals
    ]
    llvm.inline_asm(
        None,
        operands,
        code,
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_f32x4(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> tuple[Float32, ...]:
    """128-bit global load (4 x fp32, 16B-aligned)."""
    mod = f".{policy}" if policy else ""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.v4.f32 {{$0,$1,$2,$3}}, [$4];",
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
def _store_f32x4(addr: Int64, vals: Any, *, loc=None, ip=None) -> None:
    """128-bit global store (4 x fp32, 16B-aligned)."""
    operands = [addr.ir_value(loc=loc, ip=ip)] + [
        Float32(v).ir_value(loc=loc, ip=ip) for v in vals
    ]
    llvm.inline_asm(
        None,
        operands,
        "st.global.v4.f32 [$0], {$1,$2,$3,$4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_f32x8(
    addr: Int64, *, policy: str = "L2::256B", loc=None, ip=None
) -> tuple[Float32, ...]:
    """256-bit global load (8 x fp32, 32B-aligned)."""
    mod = f".{policy}" if policy else ""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 8)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        f"ld.global{mod}.v8.u32 {{$0,$1,$2,$3,$4,$5,$6,$7}}, [$8];",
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
def _store_f32x8(addr: Int64, vals: Any, *, loc=None, ip=None) -> None:
    """256-bit global store (8 x fp32, 32B-aligned)."""
    operands = [addr.ir_value(loc=loc, ip=ip)] + [
        Float32(v).ir_value(loc=loc, ip=ip) for v in vals
    ]
    llvm.inline_asm(
        None,
        operands,
        "{ .reg .b32 t<8>; "
        "mov.b32 t0, $1; mov.b32 t1, $2; mov.b32 t2, $3; mov.b32 t3, $4; "
        "mov.b32 t4, $5; mov.b32 t5, $6; mov.b32 t6, $7; mov.b32 t7, $8; "
        "st.global.v8.u32 [$0], {t0,t1,t2,t3,t4,t5,t6,t7}; }",
        "l,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE-754 round-to-nearest-even FP32 division (no .ftz, no .approx)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def _compute_inv_std(
    m2: Float32, eps: Float32, count_f32: Float32, *, loc=None, ip=None
) -> Float32:
    """Exact IEEE-754 rsqrt(m2 / count + eps) without .ftz (subnormal-safe)."""
    val = llvm.inline_asm(
        Float32.mlir_type,
        [
            m2.ir_value(loc=loc, ip=ip),
            eps.ir_value(loc=loc, ip=ip),
            count_f32.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .f32 m; div.rn.f32 m, $1, $3; add.rn.f32 m, m, $2; "
        "sqrt.rn.f32 m, m; rcp.rn.f32 $0, m; }",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


# ---------------------------------------------------------------------------
# Typed vector load/store, affine transform, and block reduction helpers
# ---------------------------------------------------------------------------


@cute.jit
def _load_x_vec(
    addr: Int64,
    in_dtype: cutlass.Constexpr[str],
    vec_elems: cutlass.Constexpr[int],
):
    if cutlass.const_expr(vec_elems == 4):
        if cutlass.const_expr(in_dtype == "bf16"):
            return _load_bf16x4_f32(addr, policy="L2::256B")
        return _load_f32x4(addr, policy="L2::256B")
    if cutlass.const_expr(in_dtype == "bf16"):
        return _load_bf16x8_f32(addr, policy="L2::256B")
    lo = _load_f32x4(addr, policy="L2::256B")
    hi = _load_f32x4(addr + Int64(16), policy="L2::256B")
    return (lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3])


@cute.jit
def _store_out_vec(
    addr: Int64,
    vals,
    out_dtype: cutlass.Constexpr[str],
    vec_elems: cutlass.Constexpr[int],
):
    if cutlass.const_expr(vec_elems == 4):
        if cutlass.const_expr(out_dtype == "bf16"):
            _store_bf16x4(addr, vals)
        else:
            _store_f32x4(addr, vals)
    else:
        if cutlass.const_expr(out_dtype == "bf16"):
            store_bf16x8(addr, vals)
        else:
            _store_f32x4(addr, (vals[0], vals[1], vals[2], vals[3]))
            _store_f32x4(addr + Int64(16), (vals[4], vals[5], vals[6], vals[7]))


@cute.jit
def _scale_affine_8(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    d4: Float32,
    d5: Float32,
    d6: Float32,
    d7: Float32,
    inv_std: Float32,
    w_addr: Int64,
    b_addr: Int64,
    has_weight: Int32,
    has_bias: Int32,
):
    """Scale 8 centered FP32 values by inv_std with strictly gated weight & bias."""
    w0 = Float32(1.0)
    w1 = Float32(1.0)
    w2 = Float32(1.0)
    w3 = Float32(1.0)
    w4 = Float32(1.0)
    w5 = Float32(1.0)
    w6 = Float32(1.0)
    w7 = Float32(1.0)
    if has_weight != Int32(0):
        w0, w1, w2, w3 = _load_f32x4(w_addr, policy="nc.L2::256B")
        w4, w5, w6, w7 = _load_f32x4(w_addr + Int64(16), policy="nc.L2::256B")

    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    b3 = Float32(0.0)
    b4 = Float32(0.0)
    b5 = Float32(0.0)
    b6 = Float32(0.0)
    b7 = Float32(0.0)
    if has_bias != Int32(0):
        b0, b1, b2, b3 = _load_f32x4(b_addr, policy="nc.L2::256B")
        b4, b5, b6, b7 = _load_f32x4(b_addr + Int64(16), policy="nc.L2::256B")

    y0 = d0 * inv_std
    y1 = d1 * inv_std
    y2 = d2 * inv_std
    y3 = d3 * inv_std
    y4 = d4 * inv_std
    y5 = d5 * inv_std
    y6 = d6 * inv_std
    y7 = d7 * inv_std

    if has_weight != Int32(0):
        y0 = y0 * w0
        y1 = y1 * w1
        y2 = y2 * w2
        y3 = y3 * w3
        y4 = y4 * w4
        y5 = y5 * w5
        y6 = y6 * w6
        y7 = y7 * w7
    if has_bias != Int32(0):
        y0 = y0 + b0
        y1 = y1 + b1
        y2 = y2 + b2
        y3 = y3 + b3
        y4 = y4 + b4
        y5 = y5 + b5
        y6 = y6 + b6
        y7 = y7 + b7
    return y0, y1, y2, y3, y4, y5, y6, y7


@cute.jit
def _norm_affine_4(
    x0: Float32,
    x1: Float32,
    x2: Float32,
    x3: Float32,
    mean: Float32,
    inv_std: Float32,
    w_addr: Int64,
    b_addr: Int64,
    has_weight: Int32,
    has_bias: Int32,
):
    """Normalize 4 FP32 elements with strictly gated optional weight & bias."""
    w0 = Float32(1.0)
    w1 = Float32(1.0)
    w2 = Float32(1.0)
    w3 = Float32(1.0)
    if has_weight != Int32(0):
        w0, w1, w2, w3 = _load_f32x4(w_addr, policy="nc.L2::256B")

    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    b3 = Float32(0.0)
    if has_bias != Int32(0):
        b0, b1, b2, b3 = _load_f32x4(b_addr, policy="nc.L2::256B")

    y0 = (x0 - mean) * inv_std
    y1 = (x1 - mean) * inv_std
    y2 = (x2 - mean) * inv_std
    y3 = (x3 - mean) * inv_std

    if has_weight != Int32(0):
        y0 = y0 * w0
        y1 = y1 * w1
        y2 = y2 * w2
        y3 = y3 * w3
    if has_bias != Int32(0):
        y0 = y0 + b0
        y1 = y1 + b1
        y2 = y2 + b2
        y3 = y3 + b3
    return y0, y1, y2, y3


@cute.jit
def _norm_affine_8(
    xv,
    mean: Float32,
    inv_std: Float32,
    w_addr: Int64,
    b_addr: Int64,
    has_weight: Int32,
    has_bias: Int32,
):
    """Normalize 8 FP32 elements with strictly gated optional weight & bias."""
    return _scale_affine_8(
        xv[0] - mean,
        xv[1] - mean,
        xv[2] - mean,
        xv[3] - mean,
        xv[4] - mean,
        xv[5] - mean,
        xv[6] - mean,
        xv[7] - mean,
        inv_std,
        w_addr,
        b_addr,
        has_weight,
        has_bias,
    )


@cute.jit
def _block_sum_reduce(
    local_sum: Float32,
    tid: Int32,
    num_warps: cutlass.Constexpr[int],
    s_warp,
) -> Float32:
    """Single-barrier block sum reduction using warp butterfly + balanced pairwise sum."""
    wsum = warp_reduce_sum(local_sum, 32)
    warp_id = tid >> 5
    lane_id = tid & 31
    if lane_id == 0:
        s_warp[warp_id] = wsum
    cute.arch.sync_threads()
    vals = [s_warp[k] for k in range(num_warps)]
    return pairwise_sum(vals)


# ---------------------------------------------------------------------------
# Static D = 128 SM100/SM103 LayerNorm (KimiK3DSAIndexerKNorm fast path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Static128Config:
    threads_per_row: int  # 16 (8 elems/thread) or 32 (4 elems/thread)
    rows_per_cta: int

    @property
    def threads(self) -> int:
        return self.threads_per_row * self.rows_per_cta


class LayerNormStatic128Sm100:
    """Blackwell SM100/SM103 CuTe DSL FP32 LayerNorm specialized for D = 128.

    Single HBM read of `x` kept in FP32 registers, exact centered variance
    `sum((x - mean)^2) / 128`, ZERO SMEM, ZERO CTA barriers, and dual-regime
    Decode/Prefill CTA dispatch.
    """

    def __init__(
        self,
        in_dtype: str,
        out_dtype: str,
        *,
        decode_cfg: _Static128Config | None = None,
        prefill_cfg: _Static128Config | None = None,
        decode_max_rows: int = 256,
        use_pdl: bool = True,
    ) -> None:
        assert in_dtype in _CUTLASS_DTYPES
        assert out_dtype in _CUTLASS_DTYPES
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.in_elem_bytes = 2 if in_dtype == "bf16" else 4
        self.out_elem_bytes = 2 if out_dtype == "bf16" else 4
        self.decode_cfg = decode_cfg or _Static128Config(
            threads_per_row=32, rows_per_cta=1
        )
        if prefill_cfg is not None:
            self.prefill_cfg = prefill_cfg
        elif in_dtype == "bf16" and out_dtype == "bf16":
            # 16 threads/row x 16 rows/CTA = 256 threads/CTA, 128-bit BF16 I/O.
            self.prefill_cfg = _Static128Config(threads_per_row=16, rows_per_cta=16)
        else:
            # 32 threads/row x 8 rows/CTA = 256 threads/CTA, coalesced 128-bit FP32 I/O.
            self.prefill_cfg = _Static128Config(threads_per_row=32, rows_per_cta=8)
        self.decode_max_rows = int(decode_max_rows)
        self.use_pdl = bool(use_pdl)
        for cfg in (self.decode_cfg, self.prefill_cfg):
            assert cfg.threads_per_row in (16, 32)
            assert cfg.threads % 32 == 0

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(cute.size(x, mode=[0]))
        if num_rows > Int32(0):
            if num_rows <= Int32(self.decode_max_rows):
                dcfg = self.decode_cfg
                grid_x = (num_rows - Int32(1)) // Int32(dcfg.rows_per_cta) + Int32(1)
                self.decode_kernel(
                    x, weight, bias, out, eps, has_weight, has_bias, num_rows
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(dcfg.threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                pcfg = self.prefill_cfg
                grid_x = (num_rows - Int32(1)) // Int32(pcfg.rows_per_cta) + Int32(1)
                self.prefill_kernel(
                    x, weight, bias, out, eps, has_weight, has_bias, num_rows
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
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        num_rows: Int32,
        cfg: cutlass.Constexpr[_Static128Config],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(cfg.rows_per_cta == 1):
            row = bidx
            rtid = tid
        else:
            row = bidx * cfg.rows_per_cta + (tid // cfg.threads_per_row)
            rtid = tid % cfg.threads_per_row

        in_row_bytes: cutlass.Constexpr[int] = 128 * self.in_elem_bytes
        out_row_bytes: cutlass.Constexpr[int] = 128 * self.out_elem_bytes

        if cutlass.const_expr(cfg.threads_per_row == 32):
            # 1 full warp = 1 row (4 elems/thread); warp-uniform bounds check.
            if cutlass.const_expr(cfg.rows_per_cta == 1) or row < num_rows:
                col = Int64(rtid) * Int64(4)
                x_addr = (
                    ptr_to_i64(x.iterator)
                    + Int64(row) * Int64(in_row_bytes)
                    + col * Int64(self.in_elem_bytes)
                )
                o_addr = (
                    ptr_to_i64(out.iterator)
                    + Int64(row) * Int64(out_row_bytes)
                    + col * Int64(self.out_elem_bytes)
                )
                col_f32_bytes = col * Int64(4)
                w_addr = ptr_to_i64(weight.iterator) + col_f32_bytes
                b_addr = ptr_to_i64(bias.iterator) + col_f32_bytes

                # Phase 1: Issue x + optional weight/bias loads upfront for peak MLP.
                x0, x1, x2, x3 = _load_x_vec(x_addr, self.in_dtype, 4)

                w0 = Float32(1.0)
                w1 = Float32(1.0)
                w2 = Float32(1.0)
                w3 = Float32(1.0)
                if has_weight != Int32(0):
                    w0, w1, w2, w3 = _load_f32x4(w_addr, policy="nc.L2::256B")

                b0 = Float32(0.0)
                b1 = Float32(0.0)
                b2 = Float32(0.0)
                b3 = Float32(0.0)
                if has_bias != Int32(0):
                    b0, b1, b2, b3 = _load_f32x4(b_addr, policy="nc.L2::256B")

                # Phase 2: Exact mean & centered variance directly in registers.
                lsum = (x0 + x1) + (x2 + x3)
                mean = warp_reduce_sum(lsum, 32) * Float32(1.0 / 128.0)

                d0 = x0 - mean
                d1 = x1 - mean
                d2 = x2 - mean
                d3 = x3 - mean
                lvar = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)
                var_sum = warp_reduce_sum(lvar, 32)
                inv_std = _compute_inv_std(var_sum, eps, Float32(128.0))

                # Phase 3: Normalize, optional FP32 affine, and store.
                y0 = d0 * inv_std
                y1 = d1 * inv_std
                y2 = d2 * inv_std
                y3 = d3 * inv_std
                if has_weight != Int32(0):
                    y0 = y0 * w0
                    y1 = y1 * w1
                    y2 = y2 * w2
                    y3 = y3 * w3
                if has_bias != Int32(0):
                    y0 = y0 + b0
                    y1 = y1 + b1
                    y2 = y2 + b2
                    y3 = y3 + b3

                _store_out_vec(o_addr, (y0, y1, y2, y3), self.out_dtype, 4)
        else:
            # 16 threads/row (8 elems/thread, 2 rows/warp): all 32 lanes converge
            # for half-warp butterfly shuffles while only in-bounds lanes touch HBM.
            in_bounds = row < num_rows
            col = Int64(rtid) * Int64(8)
            x_addr = (
                ptr_to_i64(x.iterator)
                + Int64(row) * Int64(in_row_bytes)
                + col * Int64(self.in_elem_bytes)
            )
            o_addr = (
                ptr_to_i64(out.iterator)
                + Int64(row) * Int64(out_row_bytes)
                + col * Int64(self.out_elem_bytes)
            )
            col_f32_bytes = col * Int64(4)
            w_addr = ptr_to_i64(weight.iterator) + col_f32_bytes
            b_addr = ptr_to_i64(bias.iterator) + col_f32_bytes

            x0 = Float32(0.0)
            x1 = Float32(0.0)
            x2 = Float32(0.0)
            x3 = Float32(0.0)
            x4 = Float32(0.0)
            x5 = Float32(0.0)
            x6 = Float32(0.0)
            x7 = Float32(0.0)
            w0 = Float32(1.0)
            w1 = Float32(1.0)
            w2 = Float32(1.0)
            w3 = Float32(1.0)
            w4 = Float32(1.0)
            w5 = Float32(1.0)
            w6 = Float32(1.0)
            w7 = Float32(1.0)
            b0 = Float32(0.0)
            b1 = Float32(0.0)
            b2 = Float32(0.0)
            b3 = Float32(0.0)
            b4 = Float32(0.0)
            b5 = Float32(0.0)
            b6 = Float32(0.0)
            b7 = Float32(0.0)

            if in_bounds:
                x0, x1, x2, x3, x4, x5, x6, x7 = _load_x_vec(
                    x_addr, self.in_dtype, 8
                )
                if has_weight != Int32(0):
                    w0, w1, w2, w3 = _load_f32x4(w_addr, policy="nc.L2::256B")
                    w4, w5, w6, w7 = _load_f32x4(
                        w_addr + Int64(16), policy="nc.L2::256B"
                    )
                if has_bias != Int32(0):
                    b0, b1, b2, b3 = _load_f32x4(b_addr, policy="nc.L2::256B")
                    b4, b5, b6, b7 = _load_f32x4(
                        b_addr + Int64(16), policy="nc.L2::256B"
                    )

            lsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            mean = warp_reduce_sum(lsum, 16) * Float32(1.0 / 128.0)

            d0 = x0 - mean
            d1 = x1 - mean
            d2 = x2 - mean
            d3 = x3 - mean
            d4 = x4 - mean
            d5 = x5 - mean
            d6 = x6 - mean
            d7 = x7 - mean
            lvar = ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + (
                (d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7)
            )
            var_sum = warp_reduce_sum(lvar, 16)
            inv_std = _compute_inv_std(var_sum, eps, Float32(128.0))

            if in_bounds:
                y0 = d0 * inv_std
                y1 = d1 * inv_std
                y2 = d2 * inv_std
                y3 = d3 * inv_std
                y4 = d4 * inv_std
                y5 = d5 * inv_std
                y6 = d6 * inv_std
                y7 = d7 * inv_std
                if has_weight != Int32(0):
                    y0 = y0 * w0
                    y1 = y1 * w1
                    y2 = y2 * w2
                    y3 = y3 * w3
                    y4 = y4 * w4
                    y5 = y5 * w5
                    y6 = y6 * w6
                    y7 = y7 * w7
                if has_bias != Int32(0):
                    y0 = y0 + b0
                    y1 = y1 + b1
                    y2 = y2 + b2
                    y3 = y3 + b3
                    y4 = y4 + b4
                    y5 = y5 + b5
                    y6 = y6 + b6
                    y7 = y7 + b7
                _store_out_vec(
                    o_addr, (y0, y1, y2, y3, y4, y5, y6, y7), self.out_dtype, 8
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def decode_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        num_rows: Int32,
    ):
        self._run_body(
            x, weight, bias, out, eps, has_weight, has_bias, num_rows, self.decode_cfg
        )

    @cute.kernel
    def prefill_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        num_rows: Int32,
    ):
        self._run_body(
            x, weight, bias, out, eps, has_weight, has_bias, num_rows, self.prefill_cfg
        )


# ---------------------------------------------------------------------------
# General Dynamic 1-Barrier Chan Parallel LayerNorm (1024 < D <= 8192, D%16==0)
# ---------------------------------------------------------------------------

CHAN_DECODE_MAX_ROWS: int = 148


@dsl_user_op
def _pack_bf16x8(vals: Any, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Pack 8 x fp32 -> 4 x bf16x2 (uint32) via cvt.rn.bf16x2.f32."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    operands = [Float32(v).ir_value(loc=loc, ip=ip) for v in vals]
    val = llvm.inline_asm(
        res_ty,
        operands,
        "cvt.rn.bf16x2.f32 $0, $5, $4; "
        "cvt.rn.bf16x2.f32 $1, $7, $6; "
        "cvt.rn.bf16x2.f32 $2, $9, $8; "
        "cvt.rn.bf16x2.f32 $3, $11, $10;",
        "=r,=r,=r,=r,f,f,f,f,f,f,f,f",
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
def _store_u32x8(addr: Int64, words: Any, *, loc=None, ip=None) -> None:
    """256-bit global store (8 x uint32 = 16 x bf16, 32B-aligned)."""
    operands = [addr.ir_value(loc=loc, ip=ip)] + [
        Uint32(w).ir_value(loc=loc, ip=ip) for w in words
    ]
    llvm.inline_asm(
        None,
        operands,
        "st.global.v8.u32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _load_f32x16_x(addr: Int64):
    a = _load_f32x8(addr, policy="L2::256B")
    b = _load_f32x8(addr + Int64(32), policy="L2::256B")
    return a + b


@cute.jit
def _apply_affine_8(
    d_vals,
    inv_std: Float32,
    w_vals,
    b_vals,
    has_weight: Int32,
    has_bias: Int32,
):
    yv = []
    for i in cutlass.range_constexpr(8):
        yi = d_vals[i] * inv_std
        if has_weight != Int32(0):
            yi = yi * w_vals[i]
        if has_bias != Int32(0):
            yi = yi + b_vals[i]
        yv.append(yi)
    return yv


@cute.jit
def _warp_elem_count(hidden_size: Int32, warp_idx: Int32) -> Int32:
    """Analytical active element count in [0, 512] owned by `warp_idx` (16 elems/lane)."""
    rem = hidden_size - warp_idx * Int32(512)
    if rem < Int32(0):
        rem = Int32(0)
    if rem > Int32(512):
        rem = Int32(512)
    return rem


@cute.jit
def _run_chan_v8_body(
    x: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    has_weight: Int32,
    has_bias: Int32,
    hidden_size: Int32,
    in_dtype: cutlass.Constexpr[str],
    out_dtype: cutlass.Constexpr[str],
    threads: cutlass.Constexpr[int],
    min_full_warps: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
):
    """Single-read, single-barrier general 1-chunk shifted-moment LayerNorm (256-bit I/O).

    Supports any `min_full_warps * 512 < hidden_size <= threads * 16` with
    `hidden_size % 16 == 0` and 32-byte aligned pointers:
    - Each active thread owns exactly 16 contiguous elements (1 x 256-bit BF16 load).
    - Analytical warp counts eliminate `s_n` SMEM traffic and the 3rd warp reduction.
    - Division-free lane-0 shifted exact warp reduction + branch-free cross-warp merge.
    """
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    wid = tid >> Int32(5)
    lane = tid & Int32(31)

    num_warps: cutlass.Constexpr[int] = threads // 32
    in_elem_bytes: cutlass.Constexpr[int] = 2 if in_dtype == "bf16" else 4
    out_elem_bytes: cutlass.Constexpr[int] = 2 if out_dtype == "bf16" else 4

    smem = _SmemAllocator()
    s_m = smem.allocate_tensor(Float32, cute.make_layout((num_warps,)), 16)
    s_v = smem.allocate_tensor(Float32, cute.make_layout((num_warps,)), 16)

    h_i64 = Int64(hidden_size)
    x_row = ptr_to_i64(x.iterator) + Int64(row) * h_i64 * Int64(in_elem_bytes)
    o_row = ptr_to_i64(out.iterator) + Int64(row) * h_i64 * Int64(out_elem_bytes)
    w_base = ptr_to_i64(weight.iterator)
    b_base = ptr_to_i64(bias.iterator)

    col = Int64(tid) * Int64(16)
    active = col < h_i64

    m_t = Float32(0.0)
    m2_t = Float32(0.0)
    rW = cute.make_rmem_tensor((16,), Float32)
    rB = cute.make_rmem_tensor((16,), Float32)

    if cutlass.const_expr(in_dtype == "bf16"):
        rX = cute.make_rmem_tensor((8,), Uint32)
        if active:
            # Issue x, weight, and bias loads back-to-back at kernel entry so all
            # L2 latencies overlap in parallel (zero post-barrier stall in decode).
            ws = load_u32x8_addr(x_row + col * Int64(2), policy="L2::256B")
            if has_weight != Int32(0):
                wl0 = _load_f32x8(w_base + col * Int64(4), policy="L2::256B")
                wl1 = _load_f32x8(w_base + (col + Int64(8)) * Int64(4), policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rW[i] = wl0[i]
                    rW[8 + i] = wl1[i]
            if has_bias != Int32(0):
                bl0 = _load_f32x8(b_base + col * Int64(4), policy="L2::256B")
                bl1 = _load_f32x8(b_base + (col + Int64(8)) * Int64(4), policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rB[i] = bl0[i]
                    rB[8 + i] = bl1[i]
            vals = []
            for i in cutlass.range_constexpr(8):
                rX[i] = ws[i]
                a, b_ = _unpack_bf16x2(ws[i])
                vals.append(a)
                vals.append(b_)
            m_t = pairwise_sum(vals) * Float32(1.0 / 16.0)
            sq = []
            for i in cutlass.range_constexpr(8):
                da = vals[2 * i] - m_t
                db = vals[2 * i + 1] - m_t
                sq.append(da * da + db * db)
            m2_t = pairwise_sum(sq)
    else:
        rX = cute.make_rmem_tensor((16,), Float32)
        if active:
            xc = _load_f32x16_x(x_row + col * Int64(4))
            if has_weight != Int32(0):
                wl0 = _load_f32x8(w_base + col * Int64(4), policy="L2::256B")
                wl1 = _load_f32x8(w_base + (col + Int64(8)) * Int64(4), policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rW[i] = wl0[i]
                    rW[8 + i] = wl1[i]
            if has_bias != Int32(0):
                bl0 = _load_f32x8(b_base + col * Int64(4), policy="L2::256B")
                bl1 = _load_f32x8(b_base + (col + Int64(8)) * Int64(4), policy="L2::256B")
                for i in cutlass.range_constexpr(8):
                    rB[i] = bl0[i]
                    rB[8 + i] = bl1[i]
            m_t = pairwise_sum(list(xc)) * Float32(1.0 / 16.0)
            sq = []
            for i in cutlass.range_constexpr(8):
                da = xc[2 * i] - m_t
                db = xc[2 * i + 1] - m_t
                rX[2 * i] = da
                rX[2 * i + 1] = db
                sq.append(da * da + db * db)
            m2_t = pairwise_sum(sq)

    # Division-free lane-0 shifted exact warp moment reduction (only 2 warp reduces, 0 s_n).
    r_w = cute.arch.shuffle_sync(m_t, Int32(0))
    d_l = Float32(0.0)
    if active:
        d_l = m_t - r_w
    s1_lanes = warp_reduce_sum(d_l, 32)
    s2_w = warp_reduce_sum(m2_t + Float32(16.0) * (d_l * d_l), 32)

    if lane == Int32(0):
        nw_self = _warp_elem_count(hidden_size, wid)
        if nw_self > Int32(0):
            s1_f = s1_lanes * Float32(16.0)
            dm_w = _div_rn_f32(s1_f, Float32(nw_self))
            m2_w = s2_w - s1_f * dm_w
            if m2_w < Float32(0.0):
                m2_w = Float32(0.0)
            s_m[wid] = r_w + dm_w
            s_v[wid] = m2_w
        else:
            s_m[wid] = Float32(0.0)
            s_v[wid] = Float32(0.0)
    cute.arch.sync_threads()

    # Branch-free, cancellation-free single-barrier cross-warp Chan merge with analytical counts.
    m_ref = s_m[0]
    nw_list = []
    d_terms = []
    for k in cutlass.range_constexpr(num_warps):
        if cutlass.const_expr(k < min_full_warps):
            nwk = Float32(512.0)
        else:
            nwk = Float32(_warp_elem_count(hidden_size, Int32(k)))
        nw_list.append(nwk)
        d_terms.append((s_m[k] - m_ref) * nwk)
    mean = m_ref + _div_rn_f32(pairwise_sum(d_terms), Float32(hidden_size))
    v_terms = [
        s_v[k] + ((s_m[k] - mean) * nw_list[k]) * (s_m[k] - mean)
        for k in range(num_warps)
    ]
    total_var = pairwise_sum(v_terms)
    inv_std = _compute_inv_std(total_var, eps, Float32(hidden_size))
    dm = m_t - mean

    if active:
        w_lo = tuple(rW[i] for i in range(8))
        b_lo = tuple(rB[i] for i in range(8))
        if cutlass.const_expr(in_dtype == "bf16"):
            d_lo = []
            for i in cutlass.range_constexpr(4):
                a, b_ = _unpack_bf16x2(rX[i])
                d_lo.append((a - m_t) + dm)
                d_lo.append((b_ - m_t) + dm)
        else:
            d_lo = [rX[i] + dm for i in range(8)]
        y_lo = _apply_affine_8(d_lo, inv_std, w_lo, b_lo, has_weight, has_bias)
        if cutlass.const_expr(out_dtype == "bf16"):
            p_lo = _pack_bf16x8(y_lo)
        else:
            _store_f32x8(o_row + col * Int64(4), y_lo)

        w_hi = tuple(rW[8 + i] for i in range(8))
        b_hi = tuple(rB[8 + i] for i in range(8))
        if cutlass.const_expr(in_dtype == "bf16"):
            d_hi = []
            for i in cutlass.range_constexpr(4, 8):
                a, b_ = _unpack_bf16x2(rX[i])
                d_hi.append((a - m_t) + dm)
                d_hi.append((b_ - m_t) + dm)
        else:
            d_hi = [rX[8 + i] + dm for i in range(8)]
        y_hi = _apply_affine_8(d_hi, inv_std, w_hi, b_hi, has_weight, has_bias)
        if cutlass.const_expr(out_dtype == "bf16"):
            p_hi = _pack_bf16x8(y_hi)
            _store_u32x8(o_row + col * Int64(2), p_lo + p_hi)
        else:
            _store_f32x8(o_row + (col + Int64(8)) * Int64(4), y_hi)

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Universal Dynamic-D SM100/SM103 LayerNorm (any D > 0, D % 4 == 0, any T >= 0)
# ---------------------------------------------------------------------------


class LayerNormDynamicSm100:
    """Universal SM100/SM103 CuTe DSL FP32 LayerNorm for any dynamic D % 4 == 0 & T >= 0.

    Always computes exact centered variance `sum((x - mean)^2) / D` with IEEE
    `div.rn.f32` mean (zero catastrophic cancellation on large offsets):
    - `D % 8 == 0, D <= 1024`: 1 warp/row, 4 rows/CTA, single-read register-
      cached `x`, ZERO SMEM, ZERO CTA barriers.
    - `D % 8 == 0, 1024 < D <= 8192`: 256 threads/row, single-read register-
      cached `x` (packed `bf16x2` regs for bf16, in-place centered regs for fp32).
    - `D > 8192` (`vec8`) or `D % 8 == 4` (`vec4`): universal streaming three-pass
      loop supporting arbitrary `D` with zero length cap and 16B alignment safety.
    """

    def __init__(
        self,
        in_dtype: str,
        out_dtype: str,
        *,
        block_threads: int = 256,
        warp_rows_per_cta: int = 4,
        use_pdl: bool = True,
    ) -> None:
        assert in_dtype in _CUTLASS_DTYPES
        assert out_dtype in _CUTLASS_DTYPES
        assert block_threads % 32 == 0 and block_threads >= 64
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.in_elem_bytes = 2 if in_dtype == "bf16" else 4
        self.out_elem_bytes = 2 if out_dtype == "bf16" else 4
        self.block_threads = int(block_threads)
        self.num_warps = self.block_threads // 32
        self.warp_rows_per_cta = int(warp_rows_per_cta)
        self.reg_max_chunks = 4  # 32*4*8 = 1024 (warp), 256*4*8 = 8192 (block)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(cute.size(x, mode=[0]))
        hidden_size = Int32(cute.size(x, mode=[1]))
        if num_rows > Int32(0) and hidden_size > Int32(0):
            x_ptr = ptr_to_i64(x.iterator)
            o_ptr = ptr_to_i64(out.iterator)
            w_ptr = ptr_to_i64(weight.iterator)
            b_ptr = ptr_to_i64(bias.iterator)
            align_32b = (
                ((x_ptr & Int64(31)) == Int64(0))
                and ((o_ptr & Int64(31)) == Int64(0))
                and ((has_weight == Int32(0)) or ((w_ptr & Int64(31)) == Int64(0)))
                and ((has_bias == Int32(0)) or ((b_ptr & Int64(31)) == Int64(0)))
            )
            if (hidden_size & Int32(7)) == Int32(0):
                if hidden_size <= Int32(32 * self.reg_max_chunks * 8):
                    grid_x = (num_rows - Int32(1)) // Int32(
                        self.warp_rows_per_cta
                    ) + Int32(1)
                    self.warp_reg_vec8_kernel(
                        x,
                        weight,
                        bias,
                        out,
                        eps,
                        has_weight,
                        has_bias,
                        num_rows,
                        hidden_size,
                    ).launch(
                        grid=(grid_x, 1, 1),
                        block=(32 * self.warp_rows_per_cta, 1, 1),
                        stream=stream,
                        use_pdl=self.use_pdl,
                    )
                else:
                    if hidden_size <= Int32(
                        self.block_threads * self.reg_max_chunks * 8
                    ):
                        if (
                            (num_rows <= Int32(CHAN_DECODE_MAX_ROWS))
                            and (hidden_size <= Int32(8192))
                            and ((hidden_size & Int32(15)) == Int32(0))
                            and align_32b
                        ):
                            if hidden_size <= Int32(4096):
                                self.chan_v8_256_1c_kernel(
                                    x,
                                    weight,
                                    bias,
                                    out,
                                    eps,
                                    has_weight,
                                    has_bias,
                                    hidden_size,
                                ).launch(
                                    grid=(num_rows, 1, 1),
                                    block=(256, 1, 1),
                                    stream=stream,
                                    use_pdl=self.use_pdl,
                                )
                            else:
                                self.chan_v8_512_1c_kernel(
                                    x,
                                    weight,
                                    bias,
                                    out,
                                    eps,
                                    has_weight,
                                    has_bias,
                                    hidden_size,
                                ).launch(
                                    grid=(num_rows, 1, 1),
                                    block=(512, 1, 1),
                                    stream=stream,
                                    use_pdl=self.use_pdl,
                                )
                        else:
                            self.block_reg_vec8_kernel(
                                x,
                                weight,
                                bias,
                                out,
                                eps,
                                has_weight,
                                has_bias,
                                hidden_size,
                            ).launch(
                                grid=(num_rows, 1, 1),
                                block=(self.block_threads, 1, 1),
                                stream=stream,
                                use_pdl=self.use_pdl,
                            )
                    else:
                        self.block_stream_vec8_kernel(
                            x,
                            weight,
                            bias,
                            out,
                            eps,
                            has_weight,
                            has_bias,
                            hidden_size,
                        ).launch(
                            grid=(num_rows, 1, 1),
                            block=(self.block_threads, 1, 1),
                            stream=stream,
                            use_pdl=self.use_pdl,
                        )
            else:
                self.block_stream_vec4_kernel(
                    x,
                    weight,
                    bias,
                    out,
                    eps,
                    has_weight,
                    has_bias,
                    hidden_size,
                ).launch(
                    grid=(num_rows, 1, 1),
                    block=(self.block_threads, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _run_reg_vec8_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        row: Int32,
        rtid: Int32,
        hidden_size: Int32,
        threads_per_row: cutlass.Constexpr[int],
        num_warps: cutlass.Constexpr[int],
        s_mean,
        s_var,
    ):
        """Single-HBM-read register-cached exact LayerNorm body (vec8, up to 4 chunks)."""
        h_i64 = Int64(hidden_size)
        x_row_addr = (
            ptr_to_i64(x.iterator)
            + Int64(row) * h_i64 * Int64(self.in_elem_bytes)
        )
        o_row_addr = (
            ptr_to_i64(out.iterator)
            + Int64(row) * h_i64 * Int64(self.out_elem_bytes)
        )
        w_base_addr = ptr_to_i64(weight.iterator)
        b_base_addr = ptr_to_i64(bias.iterator)

        if cutlass.const_expr(self.in_dtype == "bf16"):
            rX = cute.make_rmem_tensor((self.reg_max_chunks, 4), Uint32)
            s = Float32(0.0)
            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    words = load_u32x4_addr(
                        x_row_addr + col * Int64(2), policy="L2::256B"
                    )
                    for i in cutlass.range_constexpr(4):
                        rX[g, i] = words[i]
                    x0, x1 = _unpack_bf16x2(words[0])
                    x2, x3 = _unpack_bf16x2(words[1])
                    x4, x5 = _unpack_bf16x2(words[2])
                    x6, x7 = _unpack_bf16x2(words[3])
                    s = s + (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)))

            if cutlass.const_expr(num_warps == 1):
                total_sum = warp_reduce_sum(s, 32)
            else:
                total_sum = _block_sum_reduce(s, rtid, num_warps, s_mean)
            mean = _div_rn_f32(total_sum, Float32(hidden_size))

            vs = Float32(0.0)
            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    x0, x1 = _unpack_bf16x2(rX[g, 0])
                    x2, x3 = _unpack_bf16x2(rX[g, 1])
                    x4, x5 = _unpack_bf16x2(rX[g, 2])
                    x6, x7 = _unpack_bf16x2(rX[g, 3])
                    d0 = x0 - mean
                    d1 = x1 - mean
                    d2 = x2 - mean
                    d3 = x3 - mean
                    d4 = x4 - mean
                    d5 = x5 - mean
                    d6 = x6 - mean
                    d7 = x7 - mean
                    vs = vs + (
                        ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
                        + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7))
                    )

            if cutlass.const_expr(num_warps == 1):
                total_var = warp_reduce_sum(vs, 32)
            else:
                total_var = _block_sum_reduce(vs, rtid, num_warps, s_var)
            inv_std = _compute_inv_std(total_var, eps, Float32(hidden_size))

            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    x0, x1 = _unpack_bf16x2(rX[g, 0])
                    x2, x3 = _unpack_bf16x2(rX[g, 1])
                    x4, x5 = _unpack_bf16x2(rX[g, 2])
                    x6, x7 = _unpack_bf16x2(rX[g, 3])
                    col_f32_bytes = col * Int64(4)
                    yv = _scale_affine_8(
                        x0 - mean,
                        x1 - mean,
                        x2 - mean,
                        x3 - mean,
                        x4 - mean,
                        x5 - mean,
                        x6 - mean,
                        x7 - mean,
                        inv_std,
                        w_base_addr + col_f32_bytes,
                        b_base_addr + col_f32_bytes,
                        has_weight,
                        has_bias,
                    )
                    _store_out_vec(
                        o_row_addr + col * Int64(self.out_elem_bytes),
                        yv,
                        self.out_dtype,
                        8,
                    )
        else:
            rX = cute.make_rmem_tensor((self.reg_max_chunks, 8), Float32)
            s = Float32(0.0)
            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    addr = x_row_addr + col * Int64(4)
                    lo = _load_f32x4(addr, policy="L2::256B")
                    hi4 = _load_f32x4(addr + Int64(16), policy="L2::256B")
                    for i in cutlass.range_constexpr(4):
                        rX[g, i] = lo[i]
                        rX[g, i + 4] = hi4[i]
                    s = s + (
                        ((lo[0] + lo[1]) + (lo[2] + lo[3]))
                        + ((hi4[0] + hi4[1]) + (hi4[2] + hi4[3]))
                    )

            if cutlass.const_expr(num_warps == 1):
                total_sum = warp_reduce_sum(s, 32)
            else:
                total_sum = _block_sum_reduce(s, rtid, num_warps, s_mean)
            mean = _div_rn_f32(total_sum, Float32(hidden_size))

            vs = Float32(0.0)
            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    d0 = rX[g, 0] - mean
                    d1 = rX[g, 1] - mean
                    d2 = rX[g, 2] - mean
                    d3 = rX[g, 3] - mean
                    d4 = rX[g, 4] - mean
                    d5 = rX[g, 5] - mean
                    d6 = rX[g, 6] - mean
                    d7 = rX[g, 7] - mean
                    rX[g, 0] = d0
                    rX[g, 1] = d1
                    rX[g, 2] = d2
                    rX[g, 3] = d3
                    rX[g, 4] = d4
                    rX[g, 5] = d5
                    rX[g, 6] = d6
                    rX[g, 7] = d7
                    vs = vs + (
                        ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
                        + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7))
                    )

            if cutlass.const_expr(num_warps == 1):
                total_var = warp_reduce_sum(vs, 32)
            else:
                total_var = _block_sum_reduce(vs, rtid, num_warps, s_var)
            inv_std = _compute_inv_std(total_var, eps, Float32(hidden_size))

            for g in cutlass.range_constexpr(self.reg_max_chunks):
                col = Int64(rtid + g * threads_per_row) * Int64(8)
                if col < h_i64:
                    col_f32_bytes = col * Int64(4)
                    yv = _scale_affine_8(
                        rX[g, 0],
                        rX[g, 1],
                        rX[g, 2],
                        rX[g, 3],
                        rX[g, 4],
                        rX[g, 5],
                        rX[g, 6],
                        rX[g, 7],
                        inv_std,
                        w_base_addr + col_f32_bytes,
                        b_base_addr + col_f32_bytes,
                        has_weight,
                        has_bias,
                    )
                    _store_out_vec(
                        o_row_addr + col * Int64(self.out_elem_bytes),
                        yv,
                        self.out_dtype,
                        8,
                    )

    @cute.jit
    def _run_stream_block_body(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
        vec_elems: cutlass.Constexpr[int],
    ):
        """Universal three-pass L1-cached LayerNorm for arbitrary D (zero length cap)."""
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem_alloc = _SmemAllocator()
        s_mean = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )
        s_var = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )

        h_i64 = Int64(hidden_size)
        x_row_addr = (
            ptr_to_i64(x.iterator)
            + Int64(row) * h_i64 * Int64(self.in_elem_bytes)
        )
        o_row_addr = (
            ptr_to_i64(out.iterator)
            + Int64(row) * h_i64 * Int64(self.out_elem_bytes)
        )
        w_base_addr = ptr_to_i64(weight.iterator)
        b_base_addr = ptr_to_i64(bias.iterator)

        stride_elems = Int64(self.block_threads * vec_elems)

        # Pass 1: exact mean
        s = Float32(0.0)
        col = Int64(tid) * Int64(vec_elems)
        while col < h_i64:
            xv = _load_x_vec(
                x_row_addr + col * Int64(self.in_elem_bytes),
                self.in_dtype,
                vec_elems,
            )
            if cutlass.const_expr(vec_elems == 4):
                s = s + ((xv[0] + xv[1]) + (xv[2] + xv[3]))
            else:
                s = s + (
                    ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                    + ((xv[4] + xv[5]) + (xv[6] + xv[7]))
                )
            col = col + stride_elems

        total_sum = _block_sum_reduce(s, tid, self.num_warps, s_mean)
        mean = _div_rn_f32(total_sum, Float32(hidden_size))

        # Pass 2: exact centered variance
        vs = Float32(0.0)
        col = Int64(tid) * Int64(vec_elems)
        while col < h_i64:
            xv = _load_x_vec(
                x_row_addr + col * Int64(self.in_elem_bytes),
                self.in_dtype,
                vec_elems,
            )
            if cutlass.const_expr(vec_elems == 4):
                d0 = xv[0] - mean
                d1 = xv[1] - mean
                d2 = xv[2] - mean
                d3 = xv[3] - mean
                vs = vs + ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
            else:
                d0 = xv[0] - mean
                d1 = xv[1] - mean
                d2 = xv[2] - mean
                d3 = xv[3] - mean
                d4 = xv[4] - mean
                d5 = xv[5] - mean
                d6 = xv[6] - mean
                d7 = xv[7] - mean
                vs = vs + (
                    ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3))
                    + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7))
                )
            col = col + stride_elems

        total_var = _block_sum_reduce(vs, tid, self.num_warps, s_var)
        inv_std = _compute_inv_std(total_var, eps, Float32(hidden_size))

        # Pass 3: normalize, optional affine, and store (safe for in-place out is x)
        col = Int64(tid) * Int64(vec_elems)
        while col < h_i64:
            xv = _load_x_vec(
                x_row_addr + col * Int64(self.in_elem_bytes),
                self.in_dtype,
                vec_elems,
            )
            col_f32_bytes = col * Int64(4)
            if cutlass.const_expr(vec_elems == 4):
                yv = _norm_affine_4(
                    xv[0],
                    xv[1],
                    xv[2],
                    xv[3],
                    mean,
                    inv_std,
                    w_base_addr + col_f32_bytes,
                    b_base_addr + col_f32_bytes,
                    has_weight,
                    has_bias,
                )
            else:
                yv = _norm_affine_8(
                    xv,
                    mean,
                    inv_std,
                    w_base_addr + col_f32_bytes,
                    b_base_addr + col_f32_bytes,
                    has_weight,
                    has_bias,
                )
            _store_out_vec(
                o_row_addr + col * Int64(self.out_elem_bytes),
                yv,
                self.out_dtype,
                vec_elems,
            )
            col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def warp_reg_vec8_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        num_rows: Int32,
        hidden_size: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = bidx * self.warp_rows_per_cta + (tid >> 5)
        lane_id = tid & 31
        if row < num_rows:
            self._run_reg_vec8_body(
                x,
                weight,
                bias,
                out,
                eps,
                has_weight,
                has_bias,
                row,
                lane_id,
                hidden_size,
                32,
                1,
                None,
                None,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def block_reg_vec8_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem_alloc = _SmemAllocator()
        s_mean = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )
        s_var = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )
        self._run_reg_vec8_body(
            x,
            weight,
            bias,
            out,
            eps,
            has_weight,
            has_bias,
            row,
            tid,
            hidden_size,
            self.block_threads,
            self.num_warps,
            s_mean,
            s_var,
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def block_stream_vec8_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
    ):
        self._run_stream_block_body(
            x, weight, bias, out, eps, has_weight, has_bias, hidden_size, 8
        )

    @cute.kernel
    def chan_v8_256_1c_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
    ):
        _run_chan_v8_body(
            x, weight, bias, out, eps, has_weight, has_bias, hidden_size,
            self.in_dtype, self.out_dtype, 256, 2, self.use_pdl,
        )

    @cute.kernel
    def chan_v8_512_1c_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
    ):
        _run_chan_v8_body(
            x, weight, bias, out, eps, has_weight, has_bias, hidden_size,
            self.in_dtype, self.out_dtype, 512, 8, self.use_pdl,
        )

    @cute.kernel
    def block_stream_vec4_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        has_weight: Int32,
        has_bias: Int32,
        hidden_size: Int32,
    ):
        self._run_stream_block_body(
            x, weight, bias, out, eps, has_weight, has_bias, hidden_size, 4
        )


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration Helpers
# ---------------------------------------------------------------------------


def compile_layernorm_static128_sm100(
    arch_tag: str,
    in_dtype: str,
    out_dtype: str,
    *,
    use_pdl: bool = True,
) -> Any:
    """Compile LayerNormStatic128Sm100 with TVM-FFI ABI and dynamic SymInt `num_rows`."""
    in_ty = _CUTLASS_DTYPES[in_dtype]
    out_ty = _CUTLASS_DTYPES[out_dtype]
    num_rows = cute.sym_int32()
    w_len = cute.sym_int32()
    b_len = cute.sym_int32()
    fake_x = make_fake_compact_tensor(
        in_ty, (num_rows, 128), stride_order=(1, 0), assumed_align=16
    )
    fake_w = make_fake_compact_tensor(Float32, (w_len,), assumed_align=16)
    fake_b = make_fake_compact_tensor(Float32, (b_len,), assumed_align=16)
    fake_o = make_fake_compact_tensor(
        out_ty, (num_rows, 128), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        LayerNormStatic128Sm100(
            in_dtype=in_dtype, out_dtype=out_dtype, use_pdl=use_pdl
        ),
        fake_x,
        fake_w,
        fake_b,
        fake_o,
        Float32(1e-5),
        Int32(1),
        Int32(1),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_layernorm_dynamic_sm100(
    arch_tag: str,
    in_dtype: str,
    out_dtype: str,
    *,
    block_threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile LayerNormDynamicSm100 with TVM-FFI ABI and dynamic SymInt `(T, D % 4 == 0)`."""
    in_ty = _CUTLASS_DTYPES[in_dtype]
    out_ty = _CUTLASS_DTYPES[out_dtype]
    num_rows = cute.sym_int32()
    hidden_size = cute.sym_int32(divisibility=4)
    w_len = cute.sym_int32()
    b_len = cute.sym_int32()
    fake_x = make_fake_compact_tensor(
        in_ty, (num_rows, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_w = make_fake_compact_tensor(Float32, (w_len,), assumed_align=16)
    fake_b = make_fake_compact_tensor(Float32, (b_len,), assumed_align=16)
    fake_o = make_fake_compact_tensor(
        out_ty, (num_rows, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        LayerNormDynamicSm100(
            in_dtype=in_dtype,
            out_dtype=out_dtype,
            block_threads=block_threads,
            use_pdl=use_pdl,
        ),
        fake_x,
        fake_w,
        fake_b,
        fake_o,
        Float32(1e-5),
        Int32(1),
        Int32(1),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def _compile_static128_spec(
    arch_tag: str, in_dtype: str, out_dtype: str, use_pdl: bool
) -> Any:
    return compile_layernorm_static128_sm100(
        arch_tag, in_dtype, out_dtype, use_pdl=use_pdl
    )


def _compile_dynamic_spec(
    arch_tag: str, in_dtype: str, out_dtype: str, use_pdl: bool
) -> Any:
    return compile_layernorm_dynamic_sm100(
        arch_tag, in_dtype, out_dtype, use_pdl=use_pdl
    )


def get_layernorm_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return all 8 `CuteAotSpec` entries for `layernorm_fp32` (static D=128 + dynamic D)."""
    specs: list[CuteAotSpec] = []
    for in_dtype, out_dtype in DTYPE_PAIRS:
        specs.append(
            CuteAotSpec(
                op_name="layernorm_fp32",
                static_key=canonicalize_key(
                    in_dtype=in_dtype, out_dtype=out_dtype, hidden_size=128
                ),
                compile_fn=partial(
                    _compile_static128_spec,
                    in_dtype=in_dtype,
                    out_dtype=out_dtype,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL FP32 LayerNorm "
                    f"(D=128, {in_dtype}->{out_dtype}, FP32 weight/bias, dual-regime, PDL)"
                ),
            )
        )
        specs.append(
            CuteAotSpec(
                op_name="layernorm_fp32",
                static_key=canonicalize_key(
                    in_dtype=in_dtype, out_dtype=out_dtype, hidden_size="dynamic"
                ),
                compile_fn=partial(
                    _compile_dynamic_spec,
                    in_dtype=in_dtype,
                    out_dtype=out_dtype,
                    use_pdl=use_pdl,
                ),
                description=(
                    f"Blackwell SM100/SM103 CuTe DSL FP32 LayerNorm "
                    f"(universal dynamic D % 4 == 0 & T, {in_dtype}->{out_dtype}, "
                    f"FP32 weight/bias, 1-barrier Chan/register-cached/streaming, PDL)"
                ),
            )
        )
    return specs


get_aot_specs = get_layernorm_aot_specs
