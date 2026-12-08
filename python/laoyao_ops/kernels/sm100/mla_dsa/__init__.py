"""Blackwell SM100/SM103 MLA & DSA offline AOT kernel specifications."""

from __future__ import annotations

from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_bf16 import (
    get_sparse_mla_bf16_aot_specs,
    sparse_mla_bf16_workspace_bytes,
)
from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_fp8 import (
    get_sparse_mla_fp8_aot_specs,
    sparse_mla_fp8_workspace_bytes,
)

__all__ = [
    "get_sparse_mla_bf16_aot_specs",
    "get_sparse_mla_fp8_aot_specs",
    "sparse_mla_bf16_workspace_bytes",
    "sparse_mla_fp8_workspace_bytes",
]
