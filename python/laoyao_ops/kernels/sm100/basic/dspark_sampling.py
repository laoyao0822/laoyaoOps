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


def _compute_split_v(num_rows: int, vocab_size: int) -> int:
    if num_rows <= 0 or num_rows > 512 or vocab_size < 2048:
        return 1
    return max(1, min(80, 1024 // num_rows, vocab_size // 2048))


def dspark_rejection_logits_workspace_bytes(
    batch_size: int,
    k_max: int,
    vocab_size: int,
    has_draft_logits: bool,
    *,
    has_mask: bool = False,
    is_block: bool = False,
    has_bonus: bool = False,
    has_temperatures: bool = True,
) -> int:
    """Exact workspace byte requirement matching `dspark_sampling.cu` `RunDsparkRejectionLogits`."""
    if batch_size <= 0:
        return 0

    pure_greedy = not has_temperatures
    eff_mask = (not pure_greedy) and has_mask
    block_stoch = (not pure_greedy) and is_block

    splits1 = (
        _compute_split_v(batch_size * k_max * (2 if has_draft_logits else 1), vocab_size)
        if (not eff_mask and k_max > 0)
        else 1
    )
    splits2b = (
        _compute_split_v(batch_size * (k_max - 1), vocab_size)
        if (block_stoch and has_draft_logits and k_max > 1)
        else 1
    )
    splits3 = _compute_split_v(batch_size, vocab_size)

    off = 0
    if k_max > 0:
        n_bk = batch_size * k_max
        n_bk_s = n_bk * splits1
        off += _align256(n_bk_s * 8)  # ws_argmax (uint64)
        if eff_mask:
            off += _align256(n_bk * 4)  # ws_t_thresh (uint32)
            off += _align256(n_bk * 4)  # ws_t_lse (f32)
            if has_draft_logits:
                off += _align256(n_bk * 4)  # ws_d_lse (f32)
        else:
            off += _align256(n_bk_s * 4)  # ws_t_max (f32)
            off += _align256(n_bk_s * 4)  # ws_t_sum (f32)
            if has_draft_logits:
                off += _align256(n_bk_s * 4)  # ws_d_max (f32)
                off += _align256(n_bk_s * 4)  # ws_d_sum (f32)
        if block_stoch and has_draft_logits:
            if not eff_mask:
                off += _align256(n_bk * 4)  # ws_t_lse (f32)
                off += _align256(n_bk * 4)  # ws_d_lse (f32)
            off += _align256(n_bk * 4)  # ws_cum_log_p (f32)
            if k_max > 1:
                off += _align256(n_bk * splits2b * 4)  # ws_res_mass (f32)
    off += _align256(batch_size * 4)  # ws_rej_t_lse (f32)
    off += _align256(batch_size * 4)  # ws_rej_d_lse (f32)
    if block_stoch:
        off += _align256(batch_size * 4)  # ws_rej_log_p_tau (f32)
    if eff_mask and not has_bonus:
        off += _align256(batch_size * 4)  # ws_bonus_thresh (uint32)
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
    splits = _compute_split_v(batch_size, vocab_size)
    return _align256(batch_size * splits * 8) if splits > 1 else 0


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
                "(zero masked-logit/prob materialization, fused 1-pass BF16 top-k/top-p threshold+LSE, "
                "strict Leviathan & Sun et al. block verification, Murmur3 Gumbel residual, "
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
