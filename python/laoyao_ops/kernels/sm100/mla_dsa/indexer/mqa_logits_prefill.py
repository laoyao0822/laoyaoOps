"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_indexer_mqa_logits_prefill`.

Provides `get_dsa_mqa_logits_prefill_aot_specs()` returning the 4 `CudaAotSpec` build units
(`kv_format` in `{"mxfp4", "fp8_e4m3"}` x `out_dtype` in `{"fp32", "bf16"}`) compiled via
`nvcc -arch=sm_103a` into `liblaoyao_ops.so` with TVM-FFI exports (`RunDsaMqaLogitsPrefill`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("mqa_logits_prefill.cu")

__all__ = ["get_dsa_mqa_logits_prefill_aot_specs"]


def get_dsa_mqa_logits_prefill_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dsa_indexer_mqa_logits_prefill`."""
    src = str(_CU_PATH)
    specs: list[CudaAotSpec] = []
    for kv_fmt, is_fp4, fmt_desc in (
        ("mxfp4", 1, "MXFP4 tcgen05 kind::mxf4.block_scale.scale_vec::2X SW64"),
        ("fp8_e4m3", 0, "FP8/MXFP8 tcgen05 kind::f8f6f4 & kind::mxf8f6f4.block_scale SW128"),
    ):
        for out_dt, out_bf16 in (("fp32", 0), ("bf16", 1)):
            specs.append(
                CudaAotSpec(
                    op_name="dsa_indexer_mqa_logits_prefill",
                    static_key=canonicalize_key(kv_format=kv_fmt, out_dtype=out_dt),
                    source_path=src,
                    extra_nvcc_flags=(
                        f"-DLAOYAO_DSA_IS_FP4={is_fp4}",
                        f"-DLAOYAO_DSA_OUT_BF16={out_bf16}",
                    ),
                    description=(
                        f"Blackwell SM100/SM103 DSA Indexer Prefill Ragged MQA Logits "
                        f"({fmt_desc}, {out_dt} output)"
                    ),
                )
            )
    return specs
