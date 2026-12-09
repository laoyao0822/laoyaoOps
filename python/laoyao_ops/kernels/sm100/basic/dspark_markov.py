"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dspark_markov_sample_step`.

Provides:
- `get_dspark_markov_aot_specs()`: returns `CudaAotSpec` for `dspark_markov_sample_step[dtype=bf16]`,
  a 2-stage PDL-chained fused Markov head sampling kernel (Gather + BF16 GEMM + Residual Add +
  optional BF16 draft-logits cache store + exact Murmur3 32-bit Gumbel-noised / greedy argmax).
- Pure-Python split planning and workspace sizing helpers (zero `cutlass` / `torch` imports).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("dspark_markov.cu")

MAX_RESIDENT_RANK: int = 512


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align256(n: int) -> int:
    return (n + 255) & ~255


def dspark_markov_plan(
    batch_size: int,
    vocab_size: int,
    rank: int,
    sm_count: int,
) -> tuple[int, bool]:
    """Return `(splits, needs_emb_ws)` matching `dspark_markov.cu` `compute_markov_plan`."""
    if batch_size <= 0 or vocab_size <= 0 or rank <= 0 or sm_count <= 0:
        return 1, False
    if batch_size == 1 and rank == 512:
        total_blocks = _div_ceil(vocab_size, 32)
        splits = max(1, min(4 * sm_count, total_blocks))
        return splits, False
    needs_emb_ws = rank > MAX_RESIDENT_RANK or batch_size > 64
    if batch_size <= 32:
        total_tiles = _div_ceil(vocab_size, 64)
        splits = max(1, min(2 * sm_count, total_tiles))
        return splits, needs_emb_ws
    if batch_size <= 64:
        total_tiles = _div_ceil(vocab_size, 64)
        splits = max(1, min(sm_count, total_tiles))
        return splits, needs_emb_ws
    total_tiles = _div_ceil(vocab_size, 128)
    m_tiles = _div_ceil(batch_size, 64)
    max_s = max(1, (2 * sm_count) // m_tiles)
    splits = max(1, min(max_s, total_tiles))
    return splits, needs_emb_ws


def dspark_markov_workspace_bytes(
    batch_size: int,
    vocab_size: int,
    rank: int,
    sm_count: int,
) -> int:
    """Exact workspace byte requirement matching `dspark_markov.cu` `RunDsparkMarkovSampleStep`."""
    if batch_size <= 0 or vocab_size <= 0 or rank <= 0 or sm_count <= 0:
        return 0
    splits, needs_emb_ws = dspark_markov_plan(batch_size, vocab_size, rank, sm_count)
    total = 0
    if splits > 1:
        total += _align256(batch_size * splits * 8)
        total += _align256(batch_size * 4)
    if needs_emb_ws:
        total += _align256(batch_size * rank * 2)
    return total


def get_dspark_markov_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `dspark_markov_sample_step`."""
    return [
        CudaAotSpec(
            op_name="dspark_markov_sample_step",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 fused Markov head single-step sampler "
                "(Gather + balanced register-FMA B=1 GEMV / high-occupancy warp-specialized "
                "persistent Split-V tcgen05 1cta 64_V x {8..64}_B & 2-CTA/SM 64_B x 128_V + "
                "base_logits add + optional BF16 cache store + exact 4-way ILP Murmur3 32-bit "
                "Gumbel/greedy argmax)"
            ),
        ),
    ]


get_aot_specs = get_dspark_markov_aot_specs

__all__ = [
    "MAX_RESIDENT_RANK",
    "dspark_markov_plan",
    "dspark_markov_workspace_bytes",
    "get_dspark_markov_aot_specs",
    "get_aot_specs",
]
