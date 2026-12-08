"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `kda_causal_conv1d_prefill`.

Provides:
- `get_kda_conv1d_prefill_aot_specs(use_pdl=True)`: returns the 2 `CudaAotSpec` build units
  (`conv_state_dtype="bf16"` and `conv_state_dtype="fp32"`) compiled via `nvcc` into
  `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

SUPPORTED_CONV_STATE_DTYPES: tuple[str, ...] = ("bf16", "fp32")

_CU_PATH = Path(__file__).resolve().with_name("conv1d.cu")


def get_kda_conv1d_prefill_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return both `kda_causal_conv1d_prefill` AOT specs (`conv_state_dtype` in `{"bf16", "fp32"}`)."""
    src = str(_CU_PATH)
    pdl_flag = "-DLAOYAO_KDA_CONV_USE_PDL=1" if use_pdl else "-DLAOYAO_KDA_CONV_USE_PDL=0"
    specs: list[CudaAotSpec] = []
    for dt in SUPPORTED_CONV_STATE_DTYPES:
        bf16_flag = "-DLAOYAO_KDA_CONV_STATE_BF16=1" if dt == "bf16" else "-DLAOYAO_KDA_CONV_STATE_BF16=0"
        specs.append(
            CudaAotSpec(
                op_name="kda_causal_conv1d_prefill",
                static_key=canonicalize_key(conv_state_dtype=dt),
                source_path=src,
                extra_nvcc_flags=(bf16_flag, pdl_flag),
                description=(
                    f"Blackwell SM100/SM103 offline CUDA AOT 1-launch packed QKV varlen causal Conv1D "
                    f"(d_conv=4, conv_state={dt}, unified fast SD/DS + bias/silu, radix-32 varlen, "
                    f"dual-slot COW, prefix checkpoint export, PDL, CUDA Graph safe)"
                ),
            )
        )
    return specs


get_aot_specs = get_kda_conv1d_prefill_aot_specs

__all__ = [
    "SUPPORTED_CONV_STATE_DTYPES",
    "get_kda_conv1d_prefill_aot_specs",
    "get_aot_specs",
]
