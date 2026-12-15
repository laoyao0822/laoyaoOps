"""Public DeepSeek Sparse Attention (DSA) Indexer & Prologue operator APIs."""

from __future__ import annotations

from laoyao_ops.api._dsa_mqa_paged import dsa_indexer_mqa_logits_paged
from laoyao_ops.api._dsa_mqa_prefill import dsa_indexer_mqa_logits_prefill
from laoyao_ops.api._dsa_mqa_topk_paged import dsa_fused_mqa_topk_paged
from laoyao_ops.api._dsa_prologue import (
    dsa_fused_prologue,
    dsa_indexer_k_gather,
    dsa_indexer_k_quant_insert,
    dsa_indexer_q_quant_fold,
)
from laoyao_ops.api._dsa_topk import (
    dsa_fused_mqa_topk_prefill,
    dsa_topk_select,
    sparse_mla_index_remap,
)
from laoyao_ops.api._pcp_dsa_ws import pcp_dsa_ws_scatter_persist

__all__ = [
    "dsa_fused_mqa_topk_paged",
    "dsa_fused_mqa_topk_prefill",
    "dsa_fused_prologue",
    "dsa_indexer_k_gather",
    "dsa_indexer_k_quant_insert",
    "dsa_indexer_mqa_logits_paged",
    "dsa_indexer_mqa_logits_prefill",
    "dsa_indexer_q_quant_fold",
    "dsa_topk_select",
    "pcp_dsa_ws_scatter_persist",
    "sparse_mla_index_remap",
]
