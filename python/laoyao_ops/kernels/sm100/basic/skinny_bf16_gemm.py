"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `skinny_bf16_gemm`.

Pure geometric SM103 dense BF16 GEMM covering dynamic M >= 0, N >= 1, K % 8 == 0
with zero shape whitelists:
  - M <= 4    : register FMA (`fma.rn.f32.bf16`) skinny GEMV (1-kernel, pre-PDL weight prefetch)
  - M <= 16   : deep-pipeline 1-kernel warp split-K `mma.sync.m16n8k16` when N/16 <= sm_count,
                else `cta_group::1` `tcgen05` 64_N x {8,16}_M with wave-balanced PDL Split-K
  - M <= 64   : `cta_group::1` `tcgen05` 64_N x {32,64}_M (2-CTA/SM co-resident & wave-balanced Split-K)
  - M > 64    : pure geometric selector across `cta_group::1` 128_M x {64,96,128,192,256}_N and
                `cta_group::2` 256_M x {64,96,128,192,256}_N + specialized vectorized PDL Split-K.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_skinny_bf16_gemm_aot_specs", "skinny_bf16_gemm_workspace_elems"]

_CU_PATH = Path(__file__).resolve().with_name("skinny_bf16_gemm.cu")
_BK = 64
_MAX_SPLIT_K = 12


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _compute_wave_split_k(
    ctas_xy: int, m: int, n: int, k: int, sm_count: int, max_waves: int
) -> int:
    """Pure geometric wave-balanced Split-K matching C++ `compute_wave_split_k`."""
    total_k_tiles = _div_ceil(k, _BK)
    if total_k_tiles < 6 or ctas_xy >= sm_count:
        return 1
    max_sk = min(_MAX_SPLIT_K, total_k_tiles // 3)
    if max_sk < 2:
        return 1

    base_util = float(ctas_xy) / float(sm_count)
    if base_util >= 0.72:
        return 1

    best_sk = 1
    best_score = 1.0 / base_util
    reduce_pen = 0.08 + 1.5 * (float(m) / float(k))

    for sk in range(2, max_sk + 1):
        tot = ctas_xy * sk
        waves = _div_ceil(tot, sm_count)
        if waves > max_waves:
            continue
        util = float(tot) / float(waves * sm_count)
        score = (1.0 / util) + reduce_pen * (1.0 + 0.04 * sk) + (0.04 * (waves - 1))
        if score < best_score:
            best_score = score
            best_sk = sk
    return best_sk


def _select_large_tile(m: int, n: int, sm_count: int) -> tuple[int, int]:
    """Mirror C++ `select_large_tile`: returns `(is_2cta, bn_n)`."""
    best = (0, 128)
    best_cost = 1e30

    def consider(is_2cta: int, bn_n: int) -> None:
        nonlocal best, best_cost
        tm = 256 if is_2cta else 128
        gm = _div_ceil(m, tm)
        gn = _div_ceil(n, bn_n)
        ctas = gm * gn * (2 if is_2cta else 1)
        waves = _div_ceil(ctas, sm_count)
        area_per_cta = (float(tm) * float(bn_n)) / (2.0 if is_2cta else 1.0)
        util = float(ctas) / float(waves * sm_count)
        underfill = (1.0 + 0.40 * (0.75 - util)) if util < 0.75 else 1.0
        wave_pen = 1.0 + 0.08 * float(waves - 1)
        bonus = (1.15 if bn_n >= 128 else 1.08) if is_2cta else 1.00
        cost = float(waves) * area_per_cta * underfill * wave_pen / bonus
        if cost < best_cost:
            best_cost = cost
            best = (is_2cta, bn_n)

    for bn in (64, 96, 128, 192, 256):
        consider(0, bn)
    if m > 128 and sm_count >= 2:
        for bn in (64, 96, 128, 192, 256):
            consider(1, bn)
    return best


def skinny_bf16_gemm_workspace_elems(m: int, n: int, k: int, sm_count: int) -> int:
    """Return required FP32 Split-K workspace element count (`0` when single-kernel)."""
    if m <= 0 or n <= 0 or k <= 0 or sm_count <= 0:
        return 0
    if m <= 4:
        return 0
    if m <= 16:
        ctas16 = _div_ceil(n, 16)
        min_ctas16 = max(1, sm_count // 2)
        if min_ctas16 <= ctas16 <= sm_count:
            return 0
    if m <= 64:
        sk = _compute_wave_split_k(_div_ceil(n, 64), m, n, k, sm_count, 2)
        return 0 if sk <= 1 else sk * m * n
    is_2cta, bn_n = _select_large_tile(m, n, sm_count)
    if is_2cta:
        ctas_xy = _div_ceil(n, bn_n) * (_div_ceil(m, 256) * 2)
    else:
        ctas_xy = _div_ceil(n, bn_n) * _div_ceil(m, 128)
    sk = _compute_wave_split_k(ctas_xy, m, n, k, sm_count, 1)
    return 0 if sk <= 1 else sk * m * n


def get_skinny_bf16_gemm_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `skinny_bf16_gemm`."""
    return [
        CudaAotSpec(
            op_name="skinny_bf16_gemm",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 dense BF16 GEMM (SM100 fma skinny GEMV + "
                "deep-stage warp-splitK mma.sync + 2-CTA/SM tcgen05 + wave-balanced PDL Split-K)"
            ),
        ),
    ]
