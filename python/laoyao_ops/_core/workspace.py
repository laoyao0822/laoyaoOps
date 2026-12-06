"""Per-(device, stream) grow-only workspace allocator avoiding per-step fragmentation."""

from __future__ import annotations

import torch

_WORKSPACES: dict[tuple[str, int, int], torch.Tensor] = {}


def get_workspace(name: str, num_bytes: int, device: torch.device) -> torch.Tensor:
    """Return a contiguous uint8 scratch buffer of at least `num_bytes` for the current CUDA stream."""
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (name, dev_idx, stream_ptr)
    buf = _WORKSPACES.get(key)
    aligned = max(256, ((num_bytes + 255) // 256) * 256)
    if buf is None or buf.numel() < aligned:
        buf = torch.empty((aligned,), dtype=torch.uint8, device=dev)
        _WORKSPACES[key] = buf
    return buf[:num_bytes]


def clear_workspaces() -> None:
    _WORKSPACES.clear()
