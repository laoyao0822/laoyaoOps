"""Blackwell SM100/SM103 offline-compiled CUDA AOT spec for `vision_patch_merge`.

Fuses MoonViT3d `sd2_tpool` spatial gather-concat and temporal mean-pooling
(`[N_patches, D] -> [N_merged, S * D]`) into a single CUDA-Graph-safe AOT TVM-FFI
kernel launch supporting both 2D image-only `[N_merged, S]` and 3D mixed
image/video `[N_merged, S, max_t]` gather indices (`int32` or `int64`) with
optional `int32` frame counts (`[N_merged]` or `[N_merged, S]`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("vision_patch_merge.cu")


def get_vision_patch_merge_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `vision_patch_merge`."""
    pdl_flag = "-DLAOYAO_VPM_USE_PDL=1" if use_pdl else "-DLAOYAO_VPM_USE_PDL=0"
    return [
        CudaAotSpec(
            op_name="vision_patch_merge",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            extra_nvcc_flags=(pdl_flag,),
            description=(
                "Blackwell SM100/SM103 CUDA AOT fused vision patch spatial gather-concat + "
                "temporal mean-pooling (256-bit v8 + 128-bit v4, int32/int64 merge_idx, "
                "bit-exact c==1 copy, FP32 temporal accumulation, PDL)"
            ),
        )
    ]


get_aot_specs = get_vision_patch_merge_aot_specs

__all__ = [
    "get_vision_patch_merge_aot_specs",
    "get_aot_specs",
]
