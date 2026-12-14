"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `mxfp8_gemm`.

Pure geometric SM103 OCP MXFP8 GEMM (`group_size=32`, E4M3FN data + SWIZZLE_32_4_4 UE8M0 scales)
with optional fused beta=1 BF16 residual add covering dynamic M >= 0, N >= 16 (% 16), K >= 32 (% 32):
  - M <= 288 : Swapped-AB 1-SM `tcgen05.mma.kind::mxf8f6f4.block_scale` (`BM_N=128`, exact `BN_M`
               tiers `{8, 16, 32, 48, 64, 96, 128, 160, 192, 256}`, geometric Split-K),
               1-wave 2-SM `256_M x 128_N` when `M > 128` fills >= 50% SMs without re-reading B,
               and persistent 1-SM `128_M x 128_N` when `M > 256` and `2 * n_tiles > sm_count`.
  - M > 288  : Persistent 2D-L2-swizzled `tcgen05` `cta_group::2` (`256_M x 128_N` 8-stage 3-acc &
               `256_M x 256_N` separated-SF 5-stage 48 KiB zero-stall epilogue) and `cta_group::1`
               (`128_M x 128_N`) with pre-MMA batched residual prefetch and 256-bit coalesced stores.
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
    n_tiles = _div_ceil(n, 128)
    k_tiles = _div_ceil(k, 128)
    # 1-wave 2-SM or wide-N 1-SM persistent paths require no Split-K workspace.
    if sm_count >= 2 and m > 128:
        if m <= 256 and 2 * n_tiles <= sm_count and 4 * n_tiles >= sm_count:
            return 256
        if m > 256 and 4 * n_tiles <= sm_count and 8 * n_tiles >= sm_count:
            return 256
    if m > 256 and 2 * n_tiles > sm_count:
        return 256
    m_tiles = 2 if m > 256 else 1
    ctas_mn = n_tiles * m_tiles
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
                "Blackwell SM100/SM103 low-latency OCP MXFP8 GEMM with fused BF16 residual "
                "(Swapped-AB 1-SM tcgen05 + Persistent 2-SM 256x128/256x256 & 1-SM 128x128)"
            ),
        ),
    ]
