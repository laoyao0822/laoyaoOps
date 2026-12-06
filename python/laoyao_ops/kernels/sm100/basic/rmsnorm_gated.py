"""Blackwell SM100/SM103 CuTe DSL kernels for Fused Gated RMSNorm (`fused_rmsnorm_gated`).

Targets Kimi K3.1 Pro KDA output norm (`FusedRMSNormGated(head_dim=128, eps=1e-5, activation="sigmoid")`)
and general gated RMSNorm (`activation` in `{"sigmoid", "silu"}`, `weight_dtype` in `{"bf16", "fp32"}`,
any `D > 0, D % 8 == 0`, any `T >= 0`) on NVIDIA Blackwell (SM100/SM103) with offline AOT compilation
to standalone TVM-FFI `.so` libraries.

Exact math (norm_before_gate=True, matching fla/sglang `FusedRMSNormGated`):
    x_f32 = x.float()
    rstd  = rsqrt(mean(x_f32 ** 2, dim=-1, keepdim=True) + eps)
    y     = (x_f32 * rstd) * weight.float()
    g_f32 = gate.float()
    if activation == "sigmoid":
        y = y * sigmoid(g_f32)
    elif activation == "silu":
        y = y * (g_f32 * sigmoid(g_f32))
    out = y.to(bfloat16)

Runtime TVM-FFI invocation signature (stream auto-injected via TVM-FFI env stream):
    fn(x, gate, weight, out, eps)
where:
    x:      BF16 2D tensor [N, D],       stride=(S_x, 1),              16B aligned (N = T_tok * H)
    gate:   BF16 3D tensor [T_tok, H, D], stride=(S_g_tok, S_g_head, 1), 16B aligned (T_tok * H == N)
            For 2D gate [N, D], pass `gate.unsqueeze(1)` (zero-copy view with H=1).
            For strided 3D KDA gate [T, H, D] sliced from a wider fused projection, pass directly!
    weight: BF16 or FP32 1D tensor [D],  contiguous,                   16B aligned
    out:    BF16 2D tensor [N, D],       stride=(S_o, 1),              16B aligned (may alias `x` or `gate`)
    eps:    Float32

Key SM100/SM103 optimizations:
- Fast `hidden_size=128` path (`FusedRmsNormGated128Sm100`):
  - 16 threads/row x 8 bf16/thread (128-bit `ld.global.L2::256B.v4.b32` / `st.global.v4.b32`),
    100% coalesced (256B = 1 L2::256B sector group per row) and safe for any `stride % 8 == 0`.
  - Upfront `x`, `gate`, and read-only `nc` `weight` loads packed in registers (`bf16x2` as `uint32`),
    overlapping cold fetch latency with packed `fma.rn.f32x2` sum-of-squares and zero-SMEM /
    zero-barrier 16-lane butterfly warp reduction (4 shuffles).
  - Packed SM100/SM103 FP32x2 arithmetic (`mul.rn.f32x2`, `add.rn.f32x2`) paired with native SFU
    `ex2.approx.ftz.f32` + `rcp.approx.f32` and packed `cvt.rn.bf16x2.f32`.
  - Adaptive dual-regime Decode/Prefill dispatch inside a single TVM-FFI symbol (100% CUDA Graph
    compatible) with host-precomputed `FastDivmodDivisorV2` for zero-division strided 3D gate
    indexing (and 1-op linear fast path when `H == 1`, `T_tok == 1`, or `S_g_tok == H * S_g_head`).
- Universal `hidden_size="dynamic"` path (`FusedRmsNormGatedDynamicSm100`):
  - 1 CTA/row (256 threads), 128-bit vectorized loads/stores, 2-pass over L1/L2 (pass 1: `sum(x^2)`
    + single-barrier warp+SMEM block reduction; pass 2: read `x`, `gate`, `weight`, write `out`),
    64-bit byte addressing throughout, supporting any `D > 0, D % 8 == 0` and any `N >= 0`.
- Programmatic Dependent Launch (`use_pdl=True`) and `N == 0` no-op guard on all kernels.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cute_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

_SmemAllocator = (
    getattr(getattr(cutlass, "memory", None), "SmemAllocator", None)
    or cute_utils.SmemAllocator
)

from laoyao_ops._core.registry import CuteAotSpec, canonicalize_key
from laoyao_ops.kernels.sm100._utils.ptx import (
    compute_inv_rms,
    load_u32x4_addr,
    pairwise_sum,
    ptr_to_i64,
    sq_accum_bf16x2,
    store_u32x4_addr,
    warp_reduce_sum,
)

SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("sigmoid", "silu")
SUPPORTED_WEIGHT_DTYPES: tuple[str, ...] = ("bf16", "fp32")
SUPPORTED_HIDDEN_SIZES: tuple[int | str, ...] = (128, "dynamic")


# ---------------------------------------------------------------------------
# Gated-RMSNorm SM100/SM103 inline-PTX primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def _load_f32x4_addr(
    addr: Int64, *, policy: str = "nc.L2::256B", loc=None, ip=None
) -> tuple[Float32, ...]:
    """128-bit global load (4 x fp32) from a 64-bit byte address."""
    res_ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    mod = f".{policy}" if policy else ""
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
def _load_u32x4_evict_first(
    addr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, ...]:
    """128-bit streaming global load (4 x uint32 = 8 x bf16) with L2::evict_first + L2::256B."""
    res_ty = llvm.StructType.get_literal([Uint32.mlir_type] * 4)
    val = llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4], pol; }",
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
def _norm_w_bf16_gate_bf16x2(
    x_word: Uint32,
    g_word: Uint32,
    w_word: Uint32,
    inv_rms: Float32,
    *,
    is_silu: bool = False,
    loc=None,
    ip=None,
) -> Uint32:
    """Fused FP32x2 norm * bf16_weight * act(gate) -> packed bf16x2.

    Computes for both lanes of the packed bf16x2 words:
        y = (x_f32 * inv_rms) * w_f32
        s = rcp.approx(1 + ex2.approx.ftz(-g_f32 * log2(e)))
        y = y * (g_f32 * s)  if is_silu else  y * s
        out = cvt.rn.bf16x2.f32(y1, y0)
    Constant 0xbfb8aa3b = -log2(e) = -1.4426950408889634f; 0x3f800000 = 1.0f.
    """
    silu_mul = "mul.rn.f32x2 r2, g2, r2; " if is_silu else ""
    code = (
        "{ .reg .b32 xlo, xhi, wlo, whi, glo, ghi; "
        ".reg .f32 z0, z1, e0, e1, r0, r1, y0, y1; "
        ".reg .b64 x2, s2, w2, y2, g2, c2, z2, e2, one2, r2; "
        "shl.b32 xlo, $1, 16; and.b32 xhi, $1, 0xffff0000; "
        "shl.b32 wlo, $3, 16; and.b32 whi, $3, 0xffff0000; "
        "shl.b32 glo, $2, 16; and.b32 ghi, $2, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {$4, $4}; mov.b64 w2, {wlo, whi}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 c2, 0xbfb8aa3bbfb8aa3b; "
        "mul.rn.f32x2 z2, g2, c2; mov.b64 {z0, z1}, z2; "
        "ex2.approx.ftz.f32 e0, z0; ex2.approx.ftz.f32 e1, z1; "
        "mov.b64 e2, {e0, e1}; mov.b64 one2, 0x3f8000003f800000; "
        "add.rn.f32x2 e2, e2, one2; mov.b64 {e0, e1}, e2; "
        "rcp.approx.f32 r0, e0; rcp.approx.f32 r1, e1; "
        f"mov.b64 r2, {{r0, r1}}; {silu_mul}"
        "mul.rn.f32x2 y2, y2, r2; mov.b64 {y0, y1}, y2; "
        "cvt.rn.bf16x2.f32 $0, y1, y0; }"
    )
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            x_word.ir_value(loc=loc, ip=ip),
            g_word.ir_value(loc=loc, ip=ip),
            w_word.ir_value(loc=loc, ip=ip),
            inv_rms.ir_value(loc=loc, ip=ip),
        ],
        code,
        "=r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def _norm_w_f32_gate_bf16x2(
    x_word: Uint32,
    g_word: Uint32,
    w0: Float32,
    w1: Float32,
    inv_rms: Float32,
    *,
    is_silu: bool = False,
    loc=None,
    ip=None,
) -> Uint32:
    """Fused FP32x2 norm * fp32_weight * act(gate) -> packed bf16x2."""
    silu_mul = "mul.rn.f32x2 r2, g2, r2; " if is_silu else ""
    code = (
        "{ .reg .b32 xlo, xhi, glo, ghi; "
        ".reg .f32 z0, z1, e0, e1, r0, r1, y0, y1; "
        ".reg .b64 x2, s2, w2, y2, g2, c2, z2, e2, one2, r2; "
        "shl.b32 xlo, $1, 16; and.b32 xhi, $1, 0xffff0000; "
        "shl.b32 glo, $2, 16; and.b32 ghi, $2, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {$5, $5}; mov.b64 w2, {$3, $4}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 c2, 0xbfb8aa3bbfb8aa3b; "
        "mul.rn.f32x2 z2, g2, c2; mov.b64 {z0, z1}, z2; "
        "ex2.approx.ftz.f32 e0, z0; ex2.approx.ftz.f32 e1, z1; "
        "mov.b64 e2, {e0, e1}; mov.b64 one2, 0x3f8000003f800000; "
        "add.rn.f32x2 e2, e2, one2; mov.b64 {e0, e1}, e2; "
        "rcp.approx.f32 r0, e0; rcp.approx.f32 r1, e1; "
        f"mov.b64 r2, {{r0, r1}}; {silu_mul}"
        "mul.rn.f32x2 y2, y2, r2; mov.b64 {y0, y1}, y2; "
        "cvt.rn.bf16x2.f32 $0, y1, y0; }"
    )
    val = llvm.inline_asm(
        Uint32.mlir_type,
        [
            x_word.ir_value(loc=loc, ip=ip),
            g_word.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            inv_rms.ir_value(loc=loc, ip=ip),
        ],
        code,
        "=r,r,r,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


# ---------------------------------------------------------------------------
# Shared device helpers
# ---------------------------------------------------------------------------


@cute.jit
def _accum_vec_squares_4(
    vec_words,
    acc0: Float32,
    acc1: Float32,
):
    """Packed FP32x2 sum of squares for 4 x bf16x2 words (8 elements)."""
    for i in cutlass.range_constexpr(4):
        acc0, acc1 = sq_accum_bf16x2(vec_words[i], acc0, acc1)
    return acc0, acc1


@cute.jit
def _block_reduce_row(
    local_sum: Float32,
    tid: Int32,
    num_warps: cutlass.Constexpr[int],
    s_warp,
) -> Float32:
    wsum = warp_reduce_sum(local_sum, 32)
    if cutlass.const_expr(num_warps > 1):
        warp_id = tid >> 5
        lane_id = tid & 31
        if lane_id == 0:
            s_warp[warp_id] = wsum
        cute.arch.sync_threads()
        vals = [s_warp[k] for k in range(num_warps)]
        return pairwise_sum(vals)
    return wsum


@cute.jit
def _resolve_gate_stride_params(gate: cute.Tensor):
    """Classify 3D gate [T_tok, H, D] indexing into 1-op linear vs FastDivmod strided.

    Returns (g_tok_bytes, g_head_bytes, is_strided_gate, fdd_h).
    Linear path applies whenever:
      - H == 1 (2D unsqueezed gate): row_off = row * stride_g_tok_bytes
      - T_tok == 1 (decode single token): row_off = row * stride_g_head_bytes
      - stride_g_tok == H * stride_g_head (contiguous 3D or head-strided): row_off = row * stride_g_head_bytes
    Otherwise uses FastDivmodDivisorV2(H) for zero-division (tok, head) = divmod(row, H).
    """
    t_tok = Int32(gate.shape[0])
    num_heads = Int32(gate.shape[1])
    sg_tok = Int64(gate.stride[0])
    sg_head = Int64(gate.stride[1])
    sg_tok_bytes = sg_tok * Int64(2)
    sg_head_bytes = sg_head * Int64(2)

    g_tok_bytes = sg_tok_bytes
    g_head_bytes = Int64(0)
    is_strided = Int32(0)
    safe_h = Int32(2)

    if num_heads == Int32(1):
        g_tok_bytes = sg_tok_bytes
        g_head_bytes = Int64(0)
        is_strided = Int32(0)
    else:
        if t_tok == Int32(1) or sg_tok == Int64(num_heads) * sg_head:
            g_tok_bytes = sg_head_bytes
            g_head_bytes = Int64(0)
            is_strided = Int32(0)
        else:
            g_tok_bytes = sg_tok_bytes
            g_head_bytes = sg_head_bytes
            is_strided = Int32(1)
            safe_h = num_heads

    fdd_h = cute.fast_divmod_create_divisor_v2(safe_h)
    return g_tok_bytes, g_head_bytes, is_strided, fdd_h


# ---------------------------------------------------------------------------
# Fast hidden_size=128 Fused Gated RMSNorm (KDA hot path)
# ---------------------------------------------------------------------------


class FusedRmsNormGated128Sm100:
    """Blackwell SM100/SM103 CuTe DSL Fused Gated RMSNorm specialized for D=128.

    16 threads/row x 8 bf16/thread (128-bit vectorized loads/stores), zero SMEM,
    zero CTA barriers, 16-lane butterfly warp reduction, dual-regime Decode/Prefill
    CTA geometry, and native 3D strided gate support.
    """

    def __init__(
        self,
        *,
        activation: str = "sigmoid",
        weight_dtype: str = "bf16",
        decode_rows_per_cta: int = 8,
        prefill_rows_per_cta: int = 16,
        decode_max_rows: int = 1024,
        evict_first_prefill: bool = True,
        use_pdl: bool = True,
    ) -> None:
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation={activation!r}; expected one of {SUPPORTED_ACTIVATIONS}"
            )
        if weight_dtype not in SUPPORTED_WEIGHT_DTYPES:
            raise ValueError(
                f"Unsupported weight_dtype={weight_dtype!r}; expected one of {SUPPORTED_WEIGHT_DTYPES}"
            )
        assert decode_rows_per_cta >= 2 and decode_rows_per_cta % 2 == 0
        assert prefill_rows_per_cta >= 2 and prefill_rows_per_cta % 2 == 0
        self.activation = activation
        self.is_silu = activation == "silu"
        self.weight_dtype = weight_dtype
        self.decode_rows_per_cta = int(decode_rows_per_cta)
        self.prefill_rows_per_cta = int(prefill_rows_per_cta)
        self.decode_max_rows = int(decode_max_rows)
        self.evict_first_prefill = bool(evict_first_prefill)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(x.shape[0])
        if num_rows > Int32(0):
            stride_x_bytes = Int64(x.stride[0]) * Int64(2)
            stride_o_bytes = Int64(out.stride[0]) * Int64(2)
            g_tok_bytes, g_head_bytes, is_strided, fdd_h = _resolve_gate_stride_params(gate)

            if num_rows <= Int32(self.decode_max_rows):
                grid_x = (
                    (num_rows - Int32(1)) // Int32(self.decode_rows_per_cta) + Int32(1)
                )
                self.decode_kernel(
                    x,
                    gate,
                    weight,
                    out,
                    eps,
                    num_rows,
                    stride_x_bytes,
                    stride_o_bytes,
                    g_tok_bytes,
                    g_head_bytes,
                    is_strided,
                    fdd_h,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.decode_rows_per_cta * 16, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                grid_x = (
                    (num_rows - Int32(1)) // Int32(self.prefill_rows_per_cta) + Int32(1)
                )
                self.prefill_kernel(
                    x,
                    gate,
                    weight,
                    out,
                    eps,
                    num_rows,
                    stride_x_bytes,
                    stride_o_bytes,
                    g_tok_bytes,
                    g_head_bytes,
                    is_strided,
                    fdd_h,
                ).launch(
                    grid=(grid_x, 1, 1),
                    block=(self.prefill_rows_per_cta * 16, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def _run_body(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
        g_tok_bytes: Int64,
        g_head_bytes: Int64,
        is_strided_gate: Int32,
        fdd_h: cute.FastDivmodDivisorV2,
        rows_per_cta: cutlass.Constexpr[int],
        evict_first: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        row = bidx * rows_per_cta + (tid >> 4)
        rtid = tid & 15
        in_bounds = row < num_rows

        col_bf16_bytes = Int64(rtid) * Int64(16)
        w_base_addr = ptr_to_i64(weight.iterator)

        rX = cute.make_rmem_tensor((4,), Uint32)
        rG = cute.make_rmem_tensor((4,), Uint32)
        if cutlass.const_expr(self.weight_dtype == "bf16"):
            rW = cute.make_rmem_tensor((4,), Uint32)
        else:
            rW = cute.make_rmem_tensor((8,), Float32)

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        if in_bounds:
            x_addr = ptr_to_i64(x.iterator) + Int64(row) * stride_x_bytes + col_bf16_bytes
            g_row_off = Int64(0)
            if is_strided_gate != Int32(0):
                tok, head = divmod(row, fdd_h)
                g_row_off = Int64(tok) * g_tok_bytes + Int64(head) * g_head_bytes
            else:
                g_row_off = Int64(row) * g_tok_bytes
            g_addr = ptr_to_i64(gate.iterator) + g_row_off + col_bf16_bytes

            # Issue x, gate, and weight loads upfront for maximum memory-level parallelism.
            if cutlass.const_expr(evict_first):
                xv = _load_u32x4_evict_first(x_addr)
                gv = _load_u32x4_evict_first(g_addr)
            else:
                xv = load_u32x4_addr(x_addr, policy="L2::256B")
                gv = load_u32x4_addr(g_addr, policy="L2::256B")

            if cutlass.const_expr(self.weight_dtype == "bf16"):
                wv = load_u32x4_addr(w_base_addr + col_bf16_bytes, policy="nc.L2::256B")
                for i in cutlass.range_constexpr(4):
                    rW[i] = wv[i]
            else:
                w_addr = w_base_addr + Int64(rtid) * Int64(32)
                w_lo = _load_f32x4_addr(w_addr, policy="nc.L2::256B")
                w_hi = _load_f32x4_addr(w_addr + Int64(16), policy="nc.L2::256B")
                for i in cutlass.range_constexpr(4):
                    rW[i] = w_lo[i]
                    rW[i + 4] = w_hi[i]

            for i in cutlass.range_constexpr(4):
                rX[i] = xv[i]
                rG[i] = gv[i]
            acc0, acc1 = _accum_vec_squares_4(xv, acc0, acc1)

        # All 32 lanes converge for 16-lane subwarp butterfly reduction (4 shuffles, 0 SMEM).
        total = warp_reduce_sum(acc0 + acc1, 16)
        inv_rms = compute_inv_rms(total, eps, Float32(128.0))

        if in_bounds:
            o_addr = ptr_to_i64(out.iterator) + Int64(row) * stride_o_bytes + col_bf16_bytes
            if cutlass.const_expr(self.weight_dtype == "bf16"):
                ov = tuple(
                    _norm_w_bf16_gate_bf16x2(
                        rX[i], rG[i], rW[i], inv_rms, is_silu=self.is_silu
                    )
                    for i in range(4)
                )
            else:
                ov = tuple(
                    _norm_w_f32_gate_bf16x2(
                        rX[i],
                        rG[i],
                        rW[2 * i],
                        rW[2 * i + 1],
                        inv_rms,
                        is_silu=self.is_silu,
                    )
                    for i in range(4)
                )
            store_u32x4_addr(o_addr, ov)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def decode_kernel(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
        g_tok_bytes: Int64,
        g_head_bytes: Int64,
        is_strided_gate: Int32,
        fdd_h: cute.FastDivmodDivisorV2,
    ):
        self._run_body(
            x,
            gate,
            weight,
            out,
            eps,
            num_rows,
            stride_x_bytes,
            stride_o_bytes,
            g_tok_bytes,
            g_head_bytes,
            is_strided_gate,
            fdd_h,
            self.decode_rows_per_cta,
            False,
        )

    @cute.kernel
    def prefill_kernel(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        num_rows: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
        g_tok_bytes: Int64,
        g_head_bytes: Int64,
        is_strided_gate: Int32,
        fdd_h: cute.FastDivmodDivisorV2,
    ):
        self._run_body(
            x,
            gate,
            weight,
            out,
            eps,
            num_rows,
            stride_x_bytes,
            stride_o_bytes,
            g_tok_bytes,
            g_head_bytes,
            is_strided_gate,
            fdd_h,
            self.prefill_rows_per_cta,
            self.evict_first_prefill,
        )


# ---------------------------------------------------------------------------
# Universal Dynamic-D Fused Gated RMSNorm (any D > 0, D % 8 == 0, any N >= 0)
# ---------------------------------------------------------------------------


class FusedRmsNormGatedDynamicSm100:
    """Universal SM100/SM103 CuTe DSL Fused Gated RMSNorm for any D % 8 == 0 and any N >= 0."""

    def __init__(
        self,
        *,
        activation: str = "sigmoid",
        weight_dtype: str = "bf16",
        threads: int = 256,
        use_pdl: bool = True,
    ) -> None:
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation={activation!r}; expected one of {SUPPORTED_ACTIVATIONS}"
            )
        if weight_dtype not in SUPPORTED_WEIGHT_DTYPES:
            raise ValueError(
                f"Unsupported weight_dtype={weight_dtype!r}; expected one of {SUPPORTED_WEIGHT_DTYPES}"
            )
        assert threads >= 64 and threads % 32 == 0, "Dynamic kernel requires >=2 warps for CTA sync"
        self.activation = activation
        self.is_silu = activation == "silu"
        self.weight_dtype = weight_dtype
        self.threads = int(threads)
        self.num_warps = self.threads // 32
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        num_rows = Int32(x.shape[0])
        hidden_size = Int32(x.shape[1])
        if num_rows > Int32(0) and hidden_size > Int32(0):
            stride_x_bytes = Int64(x.stride[0]) * Int64(2)
            stride_o_bytes = Int64(out.stride[0]) * Int64(2)
            g_tok_bytes, g_head_bytes, is_strided, fdd_h = _resolve_gate_stride_params(gate)

            self.kernel(
                x,
                gate,
                weight,
                out,
                eps,
                hidden_size,
                stride_x_bytes,
                stride_o_bytes,
                g_tok_bytes,
                g_head_bytes,
                is_strided,
                fdd_h,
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
        gate: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        eps: Float32,
        hidden_size: Int32,
        stride_x_bytes: Int64,
        stride_o_bytes: Int64,
        g_tok_bytes: Int64,
        g_head_bytes: Int64,
        is_strided_gate: Int32,
        fdd_h: cute.FastDivmodDivisorV2,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem_alloc = _SmemAllocator()
        s_warp = smem_alloc.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), 16
        )

        d_i64 = Int64(hidden_size)
        x_row_addr = ptr_to_i64(x.iterator) + Int64(row) * stride_x_bytes
        o_row_addr = ptr_to_i64(out.iterator) + Int64(row) * stride_o_bytes
        w_base_addr = ptr_to_i64(weight.iterator)

        g_row_off = Int64(0)
        if is_strided_gate != Int32(0):
            tok, head = divmod(row, fdd_h)
            g_row_off = Int64(tok) * g_tok_bytes + Int64(head) * g_head_bytes
        else:
            g_row_off = Int64(row) * g_tok_bytes
        g_row_addr = ptr_to_i64(gate.iterator) + g_row_off

        stride_elems = Int64(self.threads * 8)

        # Pass 1: accumulate sum(x^2) over the full row (x cached in L1/L2 for pass 2).
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        col = Int64(tid) * Int64(8)
        while col < d_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            acc0, acc1 = _accum_vec_squares_4(xv, acc0, acc1)
            col = col + stride_elems

        # Single-barrier CTA reduction (also separates pass 1 x reads from pass 2 out writes
        # so in-place `out is x` is 100% race-free).
        total = _block_reduce_row(acc0 + acc1, tid, self.num_warps, s_warp)
        inv_rms = compute_inv_rms(total, eps, Float32(hidden_size))

        # Pass 2: normalize, scale by weight, apply sigmoid/silu gate, and store BF16 output.
        col = Int64(tid) * Int64(8)
        while col < d_i64:
            col_bytes = col * Int64(2)
            xv = load_u32x4_addr(x_row_addr + col_bytes, policy="L2::256B")
            gv = load_u32x4_addr(g_row_addr + col_bytes, policy="L2::256B")
            if cutlass.const_expr(self.weight_dtype == "bf16"):
                wv = load_u32x4_addr(w_base_addr + col_bytes, policy="nc.L2::256B")
                ov = tuple(
                    _norm_w_bf16_gate_bf16x2(
                        xv[i], gv[i], wv[i], inv_rms, is_silu=self.is_silu
                    )
                    for i in range(4)
                )
            else:
                w_addr = w_base_addr + col * Int64(4)
                w_lo = _load_f32x4_addr(w_addr, policy="nc.L2::256B")
                w_hi = _load_f32x4_addr(w_addr + Int64(16), policy="nc.L2::256B")
                ov = (
                    _norm_w_f32_gate_bf16x2(
                        xv[0], gv[0], w_lo[0], w_lo[1], inv_rms, is_silu=self.is_silu
                    ),
                    _norm_w_f32_gate_bf16x2(
                        xv[1], gv[1], w_lo[2], w_lo[3], inv_rms, is_silu=self.is_silu
                    ),
                    _norm_w_f32_gate_bf16x2(
                        xv[2], gv[2], w_hi[0], w_hi[1], inv_rms, is_silu=self.is_silu
                    ),
                    _norm_w_f32_gate_bf16x2(
                        xv[3], gv[3], w_hi[2], w_hi[3], inv_rms, is_silu=self.is_silu
                    ),
                )
            store_u32x4_addr(o_row_addr + col_bytes, ov)
            col = col + stride_elems

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# AOT Compilation & Spec Registration Helpers
# ---------------------------------------------------------------------------


def _make_fake_tensors(hidden_size: int | str, weight_dtype: str):
    """Build symbolic fake tensors matching TVM-FFI ABI (x, gate[3D], weight, out, stream)."""
    num_rows = cute.sym_int32()
    t_tok = cute.sym_int32()
    num_heads = cute.sym_int32()
    stride_x = cute.sym_int64()
    stride_g0 = cute.sym_int64()
    stride_g1 = cute.sym_int64()
    stride_o = cute.sym_int64()

    d_dim: Any = (
        int(hidden_size)
        if hidden_size != "dynamic"
        else cute.sym_int32(divisibility=8)
    )
    w_dtype = cutlass.BFloat16 if weight_dtype == "bf16" else cutlass.Float32

    fake_x = make_fake_tensor(
        cutlass.BFloat16, (num_rows, d_dim), stride=(stride_x, 1), assumed_align=16
    )
    fake_g = make_fake_tensor(
        cutlass.BFloat16,
        (t_tok, num_heads, d_dim),
        stride=(stride_g0, stride_g1, 1),
        assumed_align=16,
    )
    fake_w = make_fake_compact_tensor(w_dtype, (d_dim,), assumed_align=16)
    fake_o = make_fake_tensor(
        cutlass.BFloat16, (num_rows, d_dim), stride=(stride_o, 1), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return fake_x, fake_g, fake_w, fake_o, fake_stream


def compile_rmsnorm_gated_128_sm100(
    arch_tag: str,
    *,
    activation: str = "sigmoid",
    weight_dtype: str = "bf16",
    decode_rows_per_cta: int = 8,
    prefill_rows_per_cta: int = 16,
    decode_max_rows: int = 1024,
    evict_first_prefill: bool = True,
    use_pdl: bool = True,
) -> Any:
    """Compile FusedRmsNormGated128Sm100 with TVM-FFI ABI and dynamic SymInt shapes/strides."""
    fake_x, fake_g, fake_w, fake_o, fake_stream = _make_fake_tensors(128, weight_dtype)
    return cute.compile(
        FusedRmsNormGated128Sm100(
            activation=activation,
            weight_dtype=weight_dtype,
            decode_rows_per_cta=decode_rows_per_cta,
            prefill_rows_per_cta=prefill_rows_per_cta,
            decode_max_rows=decode_max_rows,
            evict_first_prefill=evict_first_prefill,
            use_pdl=use_pdl,
        ),
        fake_x,
        fake_g,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def compile_rmsnorm_gated_dynamic_sm100(
    arch_tag: str,
    *,
    activation: str = "sigmoid",
    weight_dtype: str = "bf16",
    threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile FusedRmsNormGatedDynamicSm100 with TVM-FFI ABI and dynamic SymInt (N, D % 8 == 0, strides)."""
    fake_x, fake_g, fake_w, fake_o, fake_stream = _make_fake_tensors("dynamic", weight_dtype)
    return cute.compile(
        FusedRmsNormGatedDynamicSm100(
            activation=activation,
            weight_dtype=weight_dtype,
            threads=threads,
            use_pdl=use_pdl,
        ),
        fake_x,
        fake_g,
        fake_w,
        fake_o,
        Float32(1e-5),
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )


def _compile_128_spec(
    arch_tag: str, activation: str, weight_dtype: str, use_pdl: bool
) -> Any:
    return compile_rmsnorm_gated_128_sm100(
        arch_tag, activation=activation, weight_dtype=weight_dtype, use_pdl=use_pdl
    )


def _compile_dynamic_spec(
    arch_tag: str, activation: str, weight_dtype: str, use_pdl: bool
) -> Any:
    return compile_rmsnorm_gated_dynamic_sm100(
        arch_tag, activation=activation, weight_dtype=weight_dtype, use_pdl=use_pdl
    )


def get_rmsnorm_gated_aot_specs(*, use_pdl: bool = True) -> list[CuteAotSpec]:
    """Return all 8 `CuteAotSpec` entries for `fused_rmsnorm_gated` (sigmoid/silu x bf16/fp32 x 128/dynamic)."""
    specs: list[CuteAotSpec] = []
    for activation in SUPPORTED_ACTIVATIONS:
        for weight_dtype in SUPPORTED_WEIGHT_DTYPES:
            specs.append(
                CuteAotSpec(
                    op_name="fused_rmsnorm_gated",
                    static_key=canonicalize_key(
                        dtype="bf16",
                        weight_dtype=weight_dtype,
                        activation=activation,
                        hidden_size=128,
                    ),
                    compile_fn=partial(
                        _compile_128_spec,
                        activation=activation,
                        weight_dtype=weight_dtype,
                        use_pdl=use_pdl,
                    ),
                    description=(
                        f"Blackwell SM100/SM103 CuTe DSL BF16 Fused Gated RMSNorm "
                        f"(D=128, act={activation}, weight={weight_dtype}, strided 3D gate, PDL)"
                    ),
                )
            )
            specs.append(
                CuteAotSpec(
                    op_name="fused_rmsnorm_gated",
                    static_key=canonicalize_key(
                        dtype="bf16",
                        weight_dtype=weight_dtype,
                        activation=activation,
                        hidden_size="dynamic",
                    ),
                    compile_fn=partial(
                        _compile_dynamic_spec,
                        activation=activation,
                        weight_dtype=weight_dtype,
                        use_pdl=use_pdl,
                    ),
                    description=(
                        f"Blackwell SM100/SM103 CuTe DSL BF16 Fused Gated RMSNorm "
                        f"(universal dynamic D % 8 == 0 & N, act={activation}, weight={weight_dtype}, "
                        f"strided 3D gate, PDL)"
                    ),
                )
            )
    return specs


get_aot_specs = get_rmsnorm_gated_aot_specs
