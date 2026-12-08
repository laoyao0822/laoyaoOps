"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `kda_recoverssm_commit`.

Provides `get_kda_recoverssm_commit_aot_specs()` returning the 2 `CudaAotSpec` build units
(`state_dtype="fp32"` and `state_dtype="bf16"`) compiled via `nvcc -arch=sm_103a` into
`liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("recoverssm_commit.cu")


def get_kda_recoverssm_commit_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `kda_recoverssm_commit` (`fp32` and `bf16` state)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="kda_recoverssm_commit",
            static_key=canonicalize_key(state_dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=0",),
            description=(
                "Blackwell SM100/SM103 multi-layer RecoverSSM commit (PDL-chained 3-tap conv_state "
                "compaction + closed-form FP32 ssm_state fold with optional align-mode boundary write)"
            ),
        ),
        CudaAotSpec(
            op_name="kda_recoverssm_commit",
            static_key=canonicalize_key(state_dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=1",),
            description=(
                "Blackwell SM100/SM103 multi-layer RecoverSSM commit (PDL-chained 3-tap conv_state "
                "compaction + closed-form BF16 ssm_state fold with optional align-mode boundary write)"
            ),
        ),
    ]


__all__ = ["get_kda_recoverssm_commit_aot_specs"]
