"""Blackwell SM100/SM103 offline CUDA AOT kernels for HiSparse KV offload."""

from laoyao_ops.kernels.sm100.hisparse.hisparse import get_hisparse_aot_specs

__all__ = ["get_hisparse_aot_specs"]
