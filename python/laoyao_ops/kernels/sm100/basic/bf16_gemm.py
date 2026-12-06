"""Runtime zero-compiler dispatcher and universal dynamic AOT specs for Blackwell SM103 BF16 GEMM.

Architectural contracts:
- Zero compiler dependency at runtime: importing this module and calling
  ``bf16_gemm_decode_aot`` / ``bf16_gemm_aot`` NEVER imports ``cutlass``.
- 100% dynamic ``(M, N, K)`` AOT symbols: NO hardcoded ``(N, K)`` shape whitelist
  and NO ``M <= 64`` cap. Works for ANY ``M >= 0``, ``N > 0 (N % 8 == 0)``,
  ``K > 0 (K % 8 == 0)`` with 16-byte alignment.
- Explicit phase routing: Decode vs Prefill is selected strictly by caller
  ``phase`` (``ExecPhase.DECODE`` vs ``ExecPhase.PREFILL``).
  - ``ExecPhase.DECODE``: 100% precompiled CuTe DSL AOT ``.so`` for ANY ``M >= 0``
    (fail-fast, zero silent fallback to ``torch.mm``).
  - ``ExecPhase.PREFILL``: ``torch.mm(x, weight.t(), out=out)`` (cuBLASLt).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import CuteAotSpec, StaticKey, canonicalize_key

DECODE_OP_NAME = "bf16_gemm_decode"


@dataclass(frozen=True)
class DecodeVariantSpec:
    """One universal 100%-dynamic (M, N, K) CuTe DSL AOT Decode kernel variant."""

    variant: str
    kind: str  # "skinny_n" | "warp_splitk" | "tcgen05_splitk"
    params: tuple[tuple[str, Any], ...]
    description: str

    @property
    def static_key(self) -> StaticKey:
        return canonicalize_key(dtype="bf16", variant=self.variant)


# 21 compact, 100%-dynamic (M, N, K) SM103 Decode kernel variants covering every
# possible (M >= 1, N % 8 == 0, K % 8 == 0) shape without any shape whitelist.
# Ring depths are sized to SM103's 227 KiB SMEM / 148 SMs for exact 1-, 2-, and
# 3-CTA/SM occupancy across all N regimes.
SM103_DECODE_VARIANTS: tuple[DecodeVariantSpec, ...] = (
    # 1. Ultra-skinny-N SIMT (fma.rn.f32.bf16, 448 threads x 256-bit loads)
    DecodeVariantSpec(
        "skinny_n", "skinny_n",
        (("block_size", 448), ("vec_width", 16), ("m_chunk", 8)),
        "Dynamic (M,N,K) SkinnyN SIMT fma.rn.f32.bf16 (1 CTA/N-row, 448 threads, 256-bit ld)",
    ),
    # 2-14. Warp-specialized cp.async + 4-warp split-K mma.sync (+ cluster split-K)
    DecodeVariantSpec(
        "ws_16x8_k256_s12_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 8), ("k_tile", 256), ("stages", 12), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x8x256 s=12 sk=1 (M<=8 1-CTA/SM deep ring)",
    ),
    DecodeVariantSpec(
        "ws_16x8_k256_s9_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 8), ("k_tile", 256), ("stages", 9), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x8x256 s=9 sk=1 (M<=8 2-CTA/SM deep ring)",
    ),
    DecodeVariantSpec(
        "ws_16x8_k256_s6_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 8), ("k_tile", 256), ("stages", 6), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x8x256 s=6 sk=1 (M<=8 3-CTA/SM wide N)",
    ),
    DecodeVariantSpec(
        "ws_32x8_k256_s5_sk1", "warp_splitk",
        (("output_tile", 32), ("token_tile", 8), ("k_tile", 256), ("stages", 5), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 32x8x256 s=5 sk=1 (M<=8 very wide N)",
    ),
    DecodeVariantSpec(
        "ws_32x8_k256_s5_sk4", "warp_splitk",
        (("output_tile", 32), ("token_tile", 8), ("k_tile", 256), ("stages", 5), ("split_k", 4), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 32x8x256 s=5 cluster sk=4 (M<=8 small N, long K)",
    ),
    DecodeVariantSpec(
        "ws_16x16_k128_s2_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 16), ("k_tile", 128), ("stages", 2), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x16x128 s=2 sk=1 (short K, M<=64)",
    ),
    DecodeVariantSpec(
        "ws_16x16_k256_s12_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 16), ("k_tile", 256), ("stages", 12), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x16x256 s=12 sk=1 (9<=M<=16 1-CTA/SM deep ring)",
    ),
    DecodeVariantSpec(
        "ws_16x16_k256_s6_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 16), ("k_tile", 256), ("stages", 6), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x16x256 s=6 sk=1 (9<=M<=16 2-CTA/SM deep ring)",
    ),
    DecodeVariantSpec(
        "ws_16x16_k256_s4_sk1", "warp_splitk",
        (("output_tile", 16), ("token_tile", 16), ("k_tile", 256), ("stages", 4), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x16x256 s=4 sk=1 (9<=M<=16 3-CTA/SM wide N)",
    ),
    DecodeVariantSpec(
        "ws_32x16_k256_s4_sk1", "warp_splitk",
        (("output_tile", 32), ("token_tile", 16), ("k_tile", 256), ("stages", 4), ("split_k", 1), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 32x16x256 s=4 sk=1 (9<=M<=16 very wide N)",
    ),
    DecodeVariantSpec(
        "ws_16x16_k256_s4_sk4", "warp_splitk",
        (("output_tile", 16), ("token_tile", 16), ("k_tile", 256), ("stages", 4), ("split_k", 4), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x16x256 s=4 cluster sk=4 (small N, long K)",
    ),
    DecodeVariantSpec(
        "ws_16x32_k256_s7_sk4", "warp_splitk",
        (("output_tile", 16), ("token_tile", 32), ("k_tile", 256), ("stages", 7), ("split_k", 4), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x32x256 s=7 cluster sk=4 (ultra-skinny N, 33<=M<=64)",
    ),
    DecodeVariantSpec(
        "ws_16x32_k256_s4_sk2", "warp_splitk",
        (("output_tile", 16), ("token_tile", 32), ("k_tile", 256), ("stages", 4), ("split_k", 2), ("b_loader_warps", 2)),
        "Dynamic (M,N,K) WarpSplitK 16x32x256 s=4 cluster sk=2 (ultra-skinny N, M>64)",
    ),
    # 15-21. SM100/SM103 tcgen05 + TMA (+ cluster split-K)
    DecodeVariantSpec(
        "tc_64x32_k128_s8_sk1", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 32), ("cta_k", 128), ("ab_stages", 8), ("split_k", 1)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x32x128 s=8 sk=1 (17<=M<=32 wide N)",
    ),
    DecodeVariantSpec(
        "tc_64x32_k128_s8_sk2", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 32), ("cta_k", 128), ("ab_stages", 8), ("split_k", 2)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x32x128 s=8 cluster sk=2 (medium N, M=17..64)",
    ),
    DecodeVariantSpec(
        "tc_64x32_k128_s8_sk4", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 32), ("cta_k", 128), ("ab_stages", 8), ("split_k", 4)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x32x128 s=8 cluster sk=4 (small N, long K, M=17..32)",
    ),
    DecodeVariantSpec(
        "tc_64x64_k128_s6_sk1", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 64), ("cta_k", 128), ("ab_stages", 6), ("split_k", 1)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x64x128 s=6 sk=1 (M=33..64 wide N / M>64 medium N)",
    ),
    DecodeVariantSpec(
        "tc_64x64_k128_s5_sk2", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 64), ("cta_k", 128), ("ab_stages", 5), ("split_k", 2)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x64x128 s=5 cluster sk=2 (medium N, M=33..128)",
    ),
    DecodeVariantSpec(
        "tc_64x128_k128_s4_sk1", "tcgen05_splitk",
        (("cta_m", 64), ("cta_n", 128), ("cta_k", 128), ("ab_stages", 4), ("split_k", 1)),
        "Dynamic (M,N,K) Tcgen05SplitK 64x128x128 s=4 sk=1 (M=65..128 wide N / M>128 medium N)",
    ),
    DecodeVariantSpec(
        "tc_128x128_k64_s5_sk1", "tcgen05_splitk",
        (("cta_m", 128), ("cta_n", 128), ("cta_k", 64), ("ab_stages", 5), ("split_k", 1)),
        "Dynamic (M,N,K) Tcgen05SplitK 128x128x64 s=5 sk=1 (M>128 wide N, unbounded)",
    ),
)

_VARIANT_KEYS: dict[str, StaticKey] = {
    spec.variant: spec.static_key for spec in SM103_DECODE_VARIANTS
}
_VARIANT_TILE_M: dict[str, int] = {
    spec.variant: (
        0
        if spec.kind == "skinny_n"
        else dict(spec.params)["token_tile"]
        if spec.kind == "warp_splitk"
        else dict(spec.params)["cta_n"]
    )
    for spec in SM103_DECODE_VARIANTS
}


def select_bf16_gemm_decode_variant(
    m: int,
    n: int,
    k: int,
    *,
    align_32b: bool = True,
) -> str:
    """Pure geometric heuristic choosing the fastest dynamic AOT Decode variant for any (M, N, K).

    Never rejects any valid `(M >= 1, N % 8 == 0, K % 8 == 0)` shape and imposes no upper
    bound on `M`.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Expected positive (M, N, K), got ({m}, {n}, {k})")

    # 1. Short-K regime (e.g. KDA f_b K=128 or K < 512)
    if k < 512:
        return "ws_16x16_k128_s2_sk1" if m <= 64 else "tc_64x64_k128_s6_sk1"

    # 2. Ultra-skinny-N regime (e.g. KDA [f_a|b] N=144, K=7168)
    if n <= 256:
        if m <= 8 and k >= 1024 and (k % 16 == 0) and align_32b:
            return "skinny_n"
        if m <= 32 and k >= 2048:
            return "ws_16x16_k256_s4_sk4"
        if m <= 64 and k >= 2048:
            return "ws_16x32_k256_s7_sk4"
        if k >= 1024:
            return "ws_16x32_k256_s4_sk2"
        return "ws_16x16_k128_s2_sk1"

    # 3. General wide / medium N (> 256) and K >= 512
    # Occupancy thresholds on SM103 (148 SMs, 227 KiB SMEM):
    #   N <= 2368 -> <=148 CTAs (1 CTA/SM, s=12 deep ring)
    #   N <= 4736 -> <=296 CTAs (2 CTAs/SM, s=9 for M<=8 / s=6 for M<=16)
    #   N >  4736 -> 3+ CTAs/SM (s=6 for M<=8 / s=4 for M<=16)
    if m <= 8:
        if k < 1024:
            return "ws_16x16_k128_s2_sk1"
        if n <= 1792 and k >= 2048:
            return "ws_32x8_k256_s5_sk4"
        if n <= 2368 and k >= 2048:
            return "ws_16x8_k256_s12_sk1"
        if n <= 4736 and k >= 2048:
            return "ws_16x8_k256_s9_sk1"
        if n >= 6656:
            return "ws_32x8_k256_s5_sk1"
        return "ws_16x8_k256_s6_sk1"

    if m <= 16:
        if k < 1024:
            return "ws_16x16_k128_s2_sk1"
        if n <= 1792 and k >= 2048:
            return "ws_16x16_k256_s4_sk4"
        if n <= 2368 and k >= 2048:
            return "ws_16x16_k256_s12_sk1"
        if n <= 4736 and k >= 2048:
            return "ws_16x16_k256_s6_sk1"
        if n >= 6656:
            return "ws_32x16_k256_s4_sk1"
        return "ws_16x16_k256_s4_sk1"

    if m <= 32:
        if n <= 1792 and k >= 4096:
            return "tc_64x32_k128_s8_sk4"
        if n <= 4096 and k >= 2048:
            return "tc_64x32_k128_s8_sk2"
        return "tc_64x32_k128_s8_sk1"

    if m <= 64:
        if n <= 2560 and k >= 2048:
            return "tc_64x32_k128_s8_sk2"
        if n <= 4096 and k >= 2048:
            return "tc_64x64_k128_s5_sk2"
        return "tc_64x64_k128_s6_sk1"

    if m <= 128:
        if n <= 2560 and k >= 2048:
            return "tc_64x64_k128_s5_sk2"
        if n <= 4096:
            return "tc_64x64_k128_s6_sk1"
        return "tc_64x128_k128_s4_sk1"

    # Unbounded large-batch Decode (M > 128, e.g. M = 256, 320, 512, ...)
    if n <= 2560:
        return "tc_64x64_k128_s6_sk1"
    if n <= 4096:
        return "tc_64x128_k128_s4_sk1"
    return "tc_128x128_k64_s5_sk1"


def select_bf16_gemm_decode_key(
    m: int,
    n: int,
    k: int,
    *,
    align_32b: bool = True,
) -> StaticKey:
    """Resolve the canonical AOT StaticKey for any Decode `(M, N, K)`."""
    return _VARIANT_KEYS[select_bf16_gemm_decode_variant(m, n, k, align_32b=align_32b)]


def _make_variant_compile_fn(spec: DecodeVariantSpec):
    """Build a lazy compile_fn(arch_tag) that imports cutlass ONLY at offline AOT build time."""

    def _compile(arch_tag: str) -> Any:
        from laoyao_ops.kernels.sm100.basic.bf16_gemm_decode import (
            Tcgen05SplitKConfig,
            WarpSplitKConfig,
            compile_skinny_n_bf16_gemm_sm100,
            compile_tcgen05_splitk_bf16_gemm_sm100,
            compile_warp_splitk_bf16_gemm_sm100,
        )

        p = dict(spec.params)
        if spec.kind == "skinny_n":
            return compile_skinny_n_bf16_gemm_sm100(arch_tag, **p)
        if spec.kind == "warp_splitk":
            return compile_warp_splitk_bf16_gemm_sm100(arch_tag, cfg=WarpSplitKConfig(**p))
        if spec.kind == "tcgen05_splitk":
            return compile_tcgen05_splitk_bf16_gemm_sm100(arch_tag, cfg=Tcgen05SplitKConfig(**p))
        raise ValueError(f"Unknown decode kernel kind: {spec.kind!r}")

    return _compile


def get_bf16_gemm_decode_aot_specs() -> list[CuteAotSpec]:
    """Return all 21 universal dynamic (M, N, K) Decode BF16 GEMM CuteAotSpecs."""
    return [
        CuteAotSpec(
            op_name=DECODE_OP_NAME,
            static_key=spec.static_key,
            compile_fn=_make_variant_compile_fn(spec),
            description=spec.description,
        )
        for spec in SM103_DECODE_VARIANTS
    ]


_INT32_MAX = (1 << 31) - 1
_CUDA_MAX_GRID_Y = 65535


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _prepare_gemm_2d(
    op_name: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and zero-copy flatten `x [..., K]` and `out [..., N]` into canonical 2D views."""
    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"{op_name} requires x with ndim >= 2 and 2D weight, "
            f"got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    if not x.is_cuda or not weight.is_cuda or x.device != weight.device:
        raise ValueError(f"{op_name} requires x and weight on the same CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(f"{op_name} requires bfloat16, got {x.dtype} and {weight.dtype}")
    if not (x.is_contiguous() and weight.is_contiguous()):
        raise ValueError(f"{op_name} requires contiguous row-major x and weight")

    k = x.shape[-1]
    n, wk = weight.shape
    if k != wk:
        raise ValueError(f"K mismatch: x has K={k}, weight has K={wk}")

    out_shape = (*x.shape[:-1], n)
    if out is None:
        out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    else:
        if out.shape != out_shape or out.dtype != torch.bfloat16 or out.device != x.device:
            raise ValueError(
                f"out mismatch: expected {out_shape} bfloat16 on {x.device}, "
                f"got {tuple(out.shape)} {out.dtype} on {out.device}"
            )
        if not out.is_contiguous():
            raise ValueError(f"{op_name} requires contiguous row-major out")
        out_buf = out

    # Zero-copy view canonicalizes stride(0) even for M == 1 slices and flattens [..., K] -> [M, K].
    x_2d = x.view(-1, k)
    out_2d = out_buf.view(-1, n)
    if x_2d.shape[0] > 0 and (_buffers_overlap(out_2d, x_2d) or _buffers_overlap(out_2d, weight)):
        raise ValueError(f"{op_name} out must not alias or overlap x or weight")
    return x_2d, weight, out_2d, out_buf


def bf16_gemm_decode_aot(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute precompiled SM103 CuTe DSL AOT Decode BF16 GEMM for ANY `(M, N, K)`.

    Computes ``out[..., N] = x[..., K] @ weight[N, K]^T``.
    Contract: ``M >= 0``, ``N % 8 == 0``, ``K % 8 == 0``, contiguous row-major
    BF16 CUDA tensors, 16-byte aligned. Fail-fast, zero silent fallback, zero
    runtime ``cutlass`` import.
    """
    x_2d, w_2d, out_2d, out_buf = _prepare_gemm_2d("bf16_gemm_decode", x, weight, out)
    m, k = x_2d.shape
    n = w_2d.shape[0]

    if n == 0 or k == 0 or n % 8 != 0 or k % 8 != 0:
        raise ValueError(
            f"bf16_gemm_decode requires N, K > 0 and divisible by 8 (16-byte TMA/vector alignment), "
            f"got N={n}, K={k}"
        )
    if m > _INT32_MAX or n > _INT32_MAX or k > _INT32_MAX:
        raise ValueError(
            f"bf16_gemm_decode dimensions must be <= {_INT32_MAX}, got M={m}, N={n}, K={k}"
        )

    align_32b = ((x_2d.data_ptr() & 31) == 0) and ((w_2d.data_ptr() & 31) == 0)
    variant = select_bf16_gemm_decode_variant(max(m, 1), n, k, align_32b=align_32b)
    tile_m = _VARIANT_TILE_M[variant]
    if m > 0 and tile_m > 0:
        grid_y = (m + tile_m - 1) // tile_m
        if grid_y > _CUDA_MAX_GRID_Y:
            raise ValueError(
                f"bf16_gemm_decode M={m} exceeds CUDA gridDim.y limit "
                f"({grid_y} > {_CUDA_MAX_GRID_Y} for tile_m={tile_m}); use phase=ExecPhase.PREFILL"
            )

    aot_fn = require_aot_kernel(DECODE_OP_NAME, _VARIANT_KEYS[variant], device_index=x_2d.device.index)
    if m == 0:
        return out_buf

    if (x_2d.data_ptr() & 15) != 0 or (w_2d.data_ptr() & 15) != 0 or (out_2d.data_ptr() & 15) != 0:
        raise ValueError("bf16_gemm_decode requires 16-byte aligned x, weight, and out")

    aot_fn(x_2d, w_2d, out_2d)
    return out_buf


def bf16_gemm_aot(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    phase: Union[ExecPhase, str] = ExecPhase.DECODE,
) -> torch.Tensor:
    """Phase-dispatched BF16 GEMM (`Y = X @ W^T`):

    - ``ExecPhase.DECODE`` / ``ExecPhase.VERIFY`` (default): 100% precompiled dynamic
      CuTe DSL AOT ``.so`` for ANY ``(M, N, K)`` (no ``M`` cap, zero fallback).
    - ``ExecPhase.PREFILL``: ``torch.mm(x_2d, weight.t(), out=out_2d)`` (cuBLASLt).
    """
    phase_norm = ExecPhase(phase.lower()) if isinstance(phase, str) else phase
    if phase_norm in (ExecPhase.DECODE, ExecPhase.VERIFY):
        return bf16_gemm_decode_aot(x, weight, out=out)
    if phase_norm == ExecPhase.PREFILL:
        x_2d, w_2d, out_2d, out_buf = _prepare_gemm_2d("bf16_gemm", x, weight, out)
        if x_2d.shape[0] == 0 or w_2d.shape[0] == 0:
            return out_buf
        torch.mm(x_2d, w_2d.t(), out=out_2d)
        return out_buf
    raise ValueError(f"Unsupported phase for bf16_gemm: {phase!r}")
