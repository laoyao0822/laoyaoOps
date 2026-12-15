"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `mxfp8_gemm`.

Pure geometric SM103 OCP MXFP8 GEMM (`group_size=32`, E4M3FN data + SWIZZLE_32_4_4 UE8M0 scales)
with optional fused beta=1 BF16 residual add covering dynamic M >= 0, N >= 16 (% 16), K >= 32 (% 32):
  - M <= 288 : Swapped-AB 1-SM `tcgen05` (`BM_N=128`, exact `BN_M` tiers + geometric Split-K),
               1-wave 2-SM `256_M x {64, 128, 256}_N`, and 1-wave 2-SM Swapped-AB
               `256_N x {192, 128+160}_M` (reading B once with zero Split-K workspace).
  - M > 288  : Pure geometric cost-modeled `tcgen05` `cta_group::2` (`256_M x {128, 192, 224, 256}_N`,
               zero-overlap double-buffered TMEM for 128/192/224N, 32-col overlapped TMEM for 256N,
               1-arrival SF-shift warp for 192N/224N, double-buffered `SWIZZLE_64B` TMA Store,
               adaptive L2 pinning + serpentine snake, and race-free Blackwell CLC) + `cta_group::1`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_mxfp8_gemm_aot_specs", "mxfp8_gemm_workspace_bytes"]

_CU_PATH = Path(__file__).resolve().with_name("mxfp8_gemm.cu")
_MAX_SPLIT_K = 8


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def mxfp8_gemm_workspace_bytes(m: int, n: int, k: int, sm_count: int) -> int:
    """Return required Split-K FP32 workspace byte count (256 when single-kernel)."""
    if m <= 0 or m > 288 or n <= 0 or k <= 0 or sm_count <= 0:
        return 256
    n_128 = _div_ceil(n, 128)
    k_tiles = _div_ceil(k, 128)
    # Mirror `plan_medium` in mxfp8_gemm.cu: all 2-SM 1-wave / Swapped-2CTA / Family 2 routes
    # require zero Split-K workspace.
    if sm_count >= 2 and m > 128:
        max_cl = sm_count // 2
        m_cl = 2 if m > 256 else 1
        n_64 = _div_ceil(n, 64)
        if m <= 256 and n >= 64 and n_64 <= max_cl and 2 * n_128 <= max_cl and 2 * n_64 >= max_cl:
            return 256
        if m_cl * n_128 <= max_cl and 2 * m_cl * n_128 >= max_cl:
            return 256
        if m_cl * n_128 > max_cl and not (m > 256 and 2 * n_128 <= sm_count):
            return 256
    if m > 256 and 2 * n_128 > sm_count:
        return 256
    m_tiles = 2 if m > 256 else 1
    ctas_mn = n_128 * m_tiles
    if ctas_mn >= sm_count or k_tiles < 8:
        return 256
    sk = min(_MAX_SPLIT_K, sm_count // ctas_mn, k_tiles // 4)
    if sk == 2 and m > 16 and k_tiles < 48:
        sk = 1
    if sk <= 1:
        return 256
    return sk * m * n * 4


def get_mxfp8_gemm_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `mxfp8_gemm`."""
    return [
        CudaAotSpec(
            op_name="mxfp8_gemm",
            static_key=canonicalize_key(dtype="mxfp8"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 OCP MXFP8 GEMM with fused BF16 residual "
                "(Swapped 1/2-SM + 1-wave 2-SM 64/128/256N + CLC/Persistent 2-SM 128/192/224/256N)"
            ),
        ),
    ]
