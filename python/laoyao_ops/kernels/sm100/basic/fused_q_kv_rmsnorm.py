"""Blackwell SM100/SM103 offline-compiled CUDA AOT spec for Fused Q+KV RMSNorm (`fused_q_kv_rmsnorm`).

Normalizes row-strided 2D BF16 `q [T, Hq]` and `kv [T, Hkv]` in a single AOT kernel launch
matching Kimi K3.1 Pro MLA single-cast FP32 numerics:
    y = (x.float() * rsqrt(mean(x.float()^2) + eps) * weight.float()).to(bfloat16)

Pure geometric SM100/SM103 wave-aware dispatch (zero shape whitelists):
- Single-wave Decode (`2*T <= 1 wave`): tight 128-bit `v4` single-pass register-resident CTAs
  (`block = ceil(max(Hq, Hkv)/256) * 32`, ~22 regs, 100% occupancy).
- Mid-Prefill (`<= 1 wave` of balanced `v8` CTAs): interleaved `(R hi-CTAs + 1 lo-CTA)` 1-pass
  256-bit `v8` CTAs (0 idle warps, 32 regs, 100% occupancy).
- Large-Prefill: balanced zero-barrier 1-warp-per-row interleaved 256-bit `v8` CTAs (4 warps/CTA,
  0 SMEM, 0 CTA barriers, same-SM DRAM locality on strided `qkv_lora` views).
- General / Large-H: single-pass 256-bit `v8` (`<= 4096`) and universal 2-pass `v4` for arbitrary
  dynamic `Hq, Hkv > 0, % 8 == 0`, in-place or out-of-place, `T == 0` no-op, CUDA Graph safe.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("fused_q_kv_rmsnorm.cu")


def get_fused_q_kv_rmsnorm_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `fused_q_kv_rmsnorm`."""
    pdl_flag = "-DLAOYAO_FQKV_USE_PDL=1" if use_pdl else "-DLAOYAO_FQKV_USE_PDL=0"
    return [
        CudaAotSpec(
            op_name="fused_q_kv_rmsnorm",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            extra_nvcc_flags=(pdl_flag,),
            description=(
                "Blackwell SM100/SM103 CUDA AOT BF16 Fused Q+KV RMSNorm "
                "(wave-aware decode v4 + balanced interleaved v8 + zero-barrier 1w/row prefill "
                "+ universal dynamic Hq/Hkv % 8 == 0, PDL weight preload)"
            ),
        )
    ]


get_aot_specs = get_fused_q_kv_rmsnorm_aot_specs

__all__ = [
    "get_fused_q_kv_rmsnorm_aot_specs",
    "get_aot_specs",
]
