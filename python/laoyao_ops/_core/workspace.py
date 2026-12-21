"""Per-(device, stream) grow-only workspace allocator avoiding per-step fragmentation."""

from __future__ import annotations

import torch

_get_current_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_get_raw_stream = getattr(
    torch._C, "_cuda_getCurrentRawStream", lambda idx: torch.cuda.current_stream(idx).cuda_stream
)
_is_capturing = getattr(
    torch._C, "_cuda_isCurrentStreamCapturing", torch.cuda.is_current_stream_capturing
)


def _is_capturing_on(dev_idx: int) -> bool:
    if dev_idx == _get_current_device():
        return _is_capturing()
    with torch.cuda.device(dev_idx):
        return _is_capturing()

# Key: (name, dev_idx, stream_ptr) -> [buf, was_zero_init, last_len, last_view]
_WORKSPACES: dict[tuple[str, int, int], list[object]] = {}
# Key: (name, dev_idx, stream_ptr, dtype) -> [typed_buf, was_zero_init, last_elems, last_view]
_TYPED_WORKSPACES: dict[tuple[str, int, int, torch.dtype], list[object]] = {}
_DUMMY_TENSORS: dict[tuple[int, torch.dtype, tuple[int, ...]], torch.Tensor] = {}


def get_dummy_tensor(
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...] = (1,),
) -> torch.Tensor:
    """Return a cached read-only dummy tensor with zero steady-state overhead (CUDA Graph safe)."""
    dev_idx = device.index
    if dev_idx is None:
        dev_idx = _get_current_device()
        device = torch.device("cuda", dev_idx)
    key = (dev_idx, dtype, shape)
    t = _DUMMY_TENSORS.get(key)
    if t is not None:
        return t
    t = torch.empty(shape, dtype=dtype, device=device)
    if not _is_capturing_on(dev_idx):
        _DUMMY_TENSORS[key] = t
    return t


def get_workspace(
    name: str,
    num_bytes: int,
    device: torch.device,
    *,
    zero_init: bool = False,
) -> torch.Tensor:
    """Return a 256B-aligned contiguous uint8 scratch buffer for the current CUDA stream.

    When `zero_init=True`, the backing buffer is zero-initialized once upon allocation
    (or growth), suitable for self-resetting GPU atomic arrival counters under CUDA Graphs.
    During CUDA Graph capture, newly required buffers are allocated directly in the
    graph's private pool and NOT inserted into the global stream cache (preventing
    dangling-pointer reuse after ephemeral capture streams are destroyed).
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    dev_idx = dev.index
    if dev_idx is None:
        dev_idx = _get_current_device()
    aligned = (num_bytes + 255) & ~255
    if aligned < 256:
        aligned = 256

    # During CUDA Graph capture, always allocate directly in the graph's private
    # memory pool and bypass the grow-only stream cache. Otherwise a captured graph
    # could bake in a cached buffer pointer that is later freed when a larger call
    # grows `_WORKSPACES[key]` or `clear_workspaces()` is called (use-after-free).
    if _is_capturing_on(dev_idx):
        alloc_fn = torch.zeros if zero_init else torch.empty
        buf = alloc_fn((aligned,), dtype=torch.uint8, device=dev)
        return buf if aligned == num_bytes else buf[:num_bytes]

    key = (name, dev_idx, _get_raw_stream(dev_idx))
    entry = _WORKSPACES.get(key)
    if entry is not None:
        buf = entry[0]  # type: ignore[assignment]
        if buf.numel() >= aligned:  # type: ignore[union-attr]
            if zero_init and not entry[1]:
                buf.zero_()  # type: ignore[union-attr]
                entry[1] = True
            if entry[2] == num_bytes:
                return entry[3]  # type: ignore[return-value]
            view = buf if buf.numel() == num_bytes else buf[:num_bytes]  # type: ignore[index,union-attr]
            entry[2] = num_bytes
            entry[3] = view
            return view

    alloc_fn = torch.zeros if zero_init else torch.empty
    buf = alloc_fn((aligned,), dtype=torch.uint8, device=dev)
    view = buf if aligned == num_bytes else buf[:num_bytes]
    _WORKSPACES[key] = [buf, zero_init, num_bytes, view]
    return view


def get_typed_workspace(
    name: str,
    num_elems: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    zero_init: bool = False,
) -> torch.Tensor:
    """Return a 1D typed view of length `num_elems` from the per-(device, stream) workspace cache."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    dev_idx = dev.index
    if dev_idx is None:
        dev_idx = _get_current_device()
    itemsize = dtype.itemsize
    num_bytes = num_elems * itemsize
    aligned = (num_bytes + 255) & ~255
    if aligned < 256:
        aligned = 256

    if _is_capturing_on(dev_idx):
        alloc_fn = torch.zeros if zero_init else torch.empty
        typed = alloc_fn((aligned,), dtype=torch.uint8, device=dev).view(dtype)
        return typed if typed.numel() == num_elems else typed[:num_elems]

    key = (name, dev_idx, _get_raw_stream(dev_idx), dtype)
    entry = _TYPED_WORKSPACES.get(key)
    if entry is not None:
        typed = entry[0]  # type: ignore[assignment]
        if typed.numel() * itemsize >= aligned:  # type: ignore[union-attr]
            if zero_init and not entry[1]:
                typed.zero_()  # type: ignore[union-attr]
                entry[1] = True
            if entry[2] == num_elems:
                return entry[3]  # type: ignore[return-value]
            view = typed if typed.numel() == num_elems else typed[:num_elems]  # type: ignore[index,union-attr]
            entry[2] = num_elems
            entry[3] = view
            return view

    alloc_fn = torch.zeros if zero_init else torch.empty
    typed = alloc_fn((aligned,), dtype=torch.uint8, device=dev).view(dtype)
    view = typed if typed.numel() == num_elems else typed[:num_elems]
    _TYPED_WORKSPACES[key] = [typed, zero_init, num_elems, view]
    return view


def clear_workspaces() -> None:
    _WORKSPACES.clear()
    _TYPED_WORKSPACES.clear()
    _DUMMY_TENSORS.clear()
