"""Precision, KV cache layout format, and execution phase enums for laoyaoOps."""

from __future__ import annotations

from enum import Enum

import torch


class KVCacheFormat(str, Enum):
    """Physical KV / Indexer cache storage format.

    Packed quantization formats (e.g. FP8_DS_MLA, MXFP4) are stored as raw uint8
    buffers in PyTorch, so tensor.dtype alone cannot uniquely identify the format.
    """

    BF16 = "bf16"                # Standard contiguous BF16 KV
    FP8_E4M3 = "fp8_e4m3"        # Plain FP8 E4M3 (MLA 576B/tok or Indexer 132B/tok)
    FP8_DS_MLA = "fp8_ds_mla"    # FlashMLA packed format (656B/tok: 512B FP8 + 16B scale + 128B BF16)
    MXFP4 = "mxfp4"              # Packed FP4 + UE8M0 group-32 scale (DSA Indexer KV)


class ExecPhase(str, Enum):
    """Execution regime separating compute-bound Prefill from memory-bound Decode / Verify."""

    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"            # Speculative decoding multi-token verification (e.g. DFLASH ReplaySSM)


_TORCH_DTYPE_KEYS: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.uint8: "u8",
}


def dtype_to_key(dtype: torch.dtype) -> str:
    """Convert a PyTorch dtype to its canonical AOT StaticKey string."""
    key = _TORCH_DTYPE_KEYS.get(dtype)
    if key is None:
        raise ValueError(f"unsupported dtype for laoyaoOps dispatch: {dtype}")
    return key


def infer_kv_format(tensor: torch.Tensor, kv_format: KVCacheFormat | str | None = None) -> KVCacheFormat:
    """Resolve KVCacheFormat explicitly or infer unambiguous formats from tensor.dtype."""
    if kv_format is not None:
        return KVCacheFormat(kv_format)
    if tensor.dtype == torch.bfloat16:
        return KVCacheFormat.BF16
    if tensor.dtype == torch.float8_e4m3fn:
        return KVCacheFormat.FP8_E4M3
    raise ValueError(
        f"ambiguous KV cache tensor dtype {tensor.dtype}; pass kv_format explicitly "
        f"(e.g. KVCacheFormat.FP8_DS_MLA or KVCacheFormat.MXFP4)"
    )
