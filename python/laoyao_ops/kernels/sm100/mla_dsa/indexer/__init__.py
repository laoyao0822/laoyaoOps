"""Blackwell SM100/SM103 DSA Indexer kernels."""

from __future__ import annotations

from laoyao_ops.kernels.sm100.mla_dsa.indexer.mqa_logits_prefill import (
    get_dsa_mqa_logits_prefill_aot_specs,
)

__all__ = ["get_dsa_mqa_logits_prefill_aot_specs"]
