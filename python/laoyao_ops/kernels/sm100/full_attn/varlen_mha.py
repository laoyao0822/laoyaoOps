"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs & workspace sizing for `varlen_mha_fwd`.

Provides:
- `varlen_mha_workspace_bytes(...)`: exact workspace byte requirement matching `varlen_mha.cu`.
- `get_varlen_mha_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`dtype="bf16"` x `head_dim in {64, 128}`) compiled via `nvcc` into `liblaoyao_ops.so`
  with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "varlen_mha_workspace_bytes",
    "get_varlen_mha_aot_specs",
]

_CU_PATH = Path(__file__).resolve().with_name("varlen_mha.cu")
_BM = 256
_VARLEN_HDR_BYTES = 16
_VARLEN_TILE_DESC_BYTES = 8


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def varlen_mha_workspace_bytes(*, batch_size: int, total_q_tokens: int) -> int:
    """Return exact uint8 workspace byte size required by `varlen_mha.cu`."""
    if batch_size <= 0 or total_q_tokens <= 0:
        return 0
    max_tiles = (total_q_tokens + (_BM - 1) * batch_size) // _BM
    ws_off = _align_up_256(_VARLEN_HDR_BYTES)
    ws_off = _align_up_256(ws_off + max_tiles * _VARLEN_TILE_DESC_BYTES)
    return ws_off + 256


def get_varlen_mha_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `varlen_mha_fwd` (`dtype="bf16"`, `head_dim in {64, 128}`)."""
    src = str(_CU_PATH)
    specs: list[CudaAotSpec] = []
    for head_dim in (64, 128):
        specs.append(
            CudaAotSpec(
                op_name="varlen_mha_fwd",
                static_key=canonicalize_key(dtype="bf16", head_dim=head_dim),
                source_path=src,
                extra_nvcc_flags=(f"-DLAOYAO_VARLEN_MHA_HEAD_DIM={head_dim}",),
                description=(
                    f"Blackwell SM100/SM103 Variable-Length Bidirectional & Causal FlashAttention "
                    f"(BF16, head_dim={head_dim}: 4-WG Dual-Q 4-MMA ping-pong persistent BM=256 BN=128, "
                    f"disjoint S/P TMEM TS-mode, 3D TMA Store epilogue WG, B=1 fast path + PDL)"
                ),
            )
        )
    return specs
