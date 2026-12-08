"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `skinny_bf16_gemm`.

Pure geometric SM103 `tcgen05.mma.kind::f16` (1-CTA 64_N / 128_M + 2-CTA 256_M) + 2D TMA
dense BF16 GEMM with fast parallel PDL Split-K reduction covering dynamic M >= 0 (decode
bs=1..512+ & prefill), N >= 1, K % 8 == 0 with zero shape whitelists.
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


def _compute_split_k(ctas_xy: int, k: int, sm_count: int) -> int:
    total_k_tiles = _div_ceil(k, _BK)
    thresh = (sm_count * 65) // 100
    if ctas_xy >= thresh or total_k_tiles < 6:
        return 1
    max_sk = min(_MAX_SPLIT_K, total_k_tiles // 3)
    target_sk = sm_count // ctas_xy
    sk = min(max_sk, target_sk)
    return sk if sk >= 2 else 1


def _select_2cta_bn_n(m: int, n: int, sm_count: int) -> int:
    m_ctas = _div_ceil(m, 256) * 2
    max_n_tiles = sm_count // m_ctas
    for bn_n in (64, 96, 128, 192, 256):
        if _div_ceil(n, bn_n) <= max_n_tiles:
            return bn_n
    return 256


def skinny_bf16_gemm_workspace_elems(m: int, n: int, k: int, sm_count: int) -> int:
    """Return required FP32 Split-K workspace element count (`0` when `split_k == 1`)."""
    if m <= 0 or n <= 0 or k <= 0 or sm_count <= 0:
        return 0
    if m <= 128:
        ctas_xy = _div_ceil(n, 64)
    else:
        bn_n = _select_2cta_bn_n(m, n, sm_count)
        ctas_xy = _div_ceil(n, bn_n) * (_div_ceil(m, 256) * 2)
    sk = _compute_split_k(ctas_xy, k, sm_count)
    return 0 if sk <= 1 else sk * m * n


def get_skinny_bf16_gemm_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `skinny_bf16_gemm`."""
    return [
        CudaAotSpec(
            op_name="skinny_bf16_gemm",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 dense BF16 GEMM (1-CTA 64_N/128_M + 2-CTA 256_M "
                "tcgen05.mma.kind::f16 + 2D TMA + parallel PDL Split-K, optional fused residual)"
            ),
        ),
    ]
