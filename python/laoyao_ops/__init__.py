"""laoyaoOps: Standalone CuTe DSL (AOT) + Triton GPU kernel library for laoyaoInfer."""

from __future__ import annotations

from laoyao_ops._core.arch import get_arch_tag, get_device_arch
from laoyao_ops._core.dtypes import ExecPhase, KVCacheFormat
from laoyao_ops._core.loader import aot_status
from laoyao_ops.api import (
    attn_residual,
    fused_add_rmsnorm,
    mla_output_gate,
    rmsnorm,
    silu_and_mul,
    situ_and_mul,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ExecPhase",
    "KVCacheFormat",
    "aot_status",
    "attn_residual",
    "fused_add_rmsnorm",
    "get_arch_tag",
    "get_device_arch",
    "mla_output_gate",
    "rmsnorm",
    "silu_and_mul",
    "situ_and_mul",
]
