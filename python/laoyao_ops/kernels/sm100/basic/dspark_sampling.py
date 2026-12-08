"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for DSpark sampling.

Provides:
- `get_dspark_sampling_aot_specs()`: returns 5 `CudaAotSpec` build units compiled via
  `nvcc -arch=<sm_arch>` into `liblaoyao_ops.so` with TVM-FFI exports:
  1. `gumbel_noised_argmax[dtype=bf16]`
  2. `gumbel_noised_argmax[dtype=fp32]`
  3. `dspark_rejection_sample[mode=greedy]`
  4. `dspark_rejection_sample[mode=logits]`
  5. `dspark_rejection_sample[mode=probs]`
- Pure-Python workspace sizing helpers (zero `cutlass` / `torch` imports).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("dspark_sampling.cu")

GUMBEL_WS_PARTIALS_ELEMS: int = 4096  # int64 elements (32 KiB; covers B*splits <= 4096)


def _align256(n: int) -> int:
    return (n + 255) & ~255


def dspark_rejection_logits_workspace_bytes(
    batch_size: int,
    k_max: int,
    vocab_size: int,
    has_draft_logits: bool,
) -> int:
    """Exact workspace byte requirement matching `dspark_sampling.cu` `RunDsparkRejectionLogits`."""
    if batch_size <= 0:
        return 0

    splits1 = 1
    bk_eff = batch_size * k_max * (2 if has_draft_logits else 1)
    if k_max > 0 and bk_eff <= 512 and vocab_size >= 2048:
        s = min(80, 1024 // bk_eff, vocab_size // 2048)
        splits1 = max(1, s)

    splits3 = 1
    if batch_size <= 512 and vocab_size >= 2048:
        s = min(80, 1024 // batch_size, vocab_size // 2048)
        splits3 = max(1, s)

    off = 0
    if k_max > 0:
        n_bk_s = batch_size * k_max * splits1
        off += _align256(n_bk_s * 8)  # ws_argmax (uint64)
        off += _align256(n_bk_s * 4)  # ws_t_max (f32)
        off += _align256(n_bk_s * 4)  # ws_t_sum (f32)
        if has_draft_logits:
            off += _align256(n_bk_s * 4)  # ws_d_max (f32)
            off += _align256(n_bk_s * 4)  # ws_d_sum (f32)
    off += _align256(batch_size * 4)  # ws_rej_t_lse (f32)
    off += _align256(batch_size * 4)  # ws_rej_d_lse (f32)
    if splits3 > 1:
        off += _align256(batch_size * splits3 * 8)  # ws_s3_partials (uint64)
    return off


def dspark_rejection_probs_workspace_bytes(
    batch_size: int,
    vocab_size: int,
) -> int:
    """Exact workspace byte requirement matching `dspark_sampling.cu` `RunDsparkRejectionProbs`."""
    if batch_size <= 0:
        return 0
    splits = 1
    if batch_size <= 512 and vocab_size >= 2048:
        s = min(80, 1024 // batch_size, vocab_size // 2048)
        splits = max(1, s)
    if splits <= 1:
        return 0
    return _align256(batch_size * splits * 8)


def get_dspark_sampling_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `gumbel_noised_argmax` and `dspark_rejection_sample`."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="gumbel_noised_argmax",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSPARK_OP=1", "-DLAOYAO_DSPARK_LOGITS_BF16=1"),
            description=(
                "Blackwell SM100/SM103 Murmur3 32-bit Gumbel-noised argmax "
                "(BF16 logits, exact vLLM gumbel.py math, greedy temp==0, NaN->-inf, "
                "lowest-index tie break, lock-free PDL Split-V)"
            ),
        ),
        CudaAotSpec(
            op_name="gumbel_noised_argmax",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSPARK_OP=1", "-DLAOYAO_DSPARK_LOGITS_BF16=0"),
            description=(
                "Blackwell SM100/SM103 Murmur3 32-bit Gumbel-noised argmax "
                "(FP32 logits, exact vLLM gumbel.py math, greedy temp==0, NaN->-inf, "
                "lowest-index tie break, lock-free PDL Split-V)"
            ),
        ),
        CudaAotSpec(
            op_name="dspark_rejection_sample",
            static_key=canonicalize_key(mode="greedy"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSPARK_OP=2",),
            description=(
                "Blackwell SM100/SM103 DSpark greedy speculative rejection sampler "
                "(1-launch prefix match, recovery/bonus emit, -1 padding, dynamic B & K)"
            ),
        ),
        CudaAotSpec(
            op_name="dspark_rejection_sample",
            static_key=canonicalize_key(mode="logits"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSPARK_OP=3",),
            description=(
                "Blackwell SM100/SM103 DSpark logits-based speculative rejection sampler "
                "(zero probability materialization, PDL online-softmax + Murmur3 Gumbel residual, "
                "mixed greedy/stochastic, BF16/FP32 target & optional draft)"
            ),
        ),
        CudaAotSpec(
            op_name="dspark_rejection_sample",
            static_key=canonicalize_key(mode="probs"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSPARK_OP=4",),
            description=(
                "Blackwell SM100/SM103 DSpark probability-ratio speculative rejection sampler "
                "(Murmur3/explicit uniform acceptance + Split-V Gumbel residual/bonus, BF16/FP32)"
            ),
        ),
    ]


get_aot_specs = get_dspark_sampling_aot_specs

__all__ = [
    "GUMBEL_WS_PARTIALS_ELEMS",
    "dspark_rejection_logits_workspace_bytes",
    "dspark_rejection_probs_workspace_bytes",
    "get_dspark_sampling_aot_specs",
    "get_aot_specs",
]
