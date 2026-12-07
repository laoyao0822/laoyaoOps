"""AOT kernel specification registry for CuTe DSL (and future Triton AOT) kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

# Static key: canonical tuple of (name, value) pairs serialized into manifest.json.
StaticKey = tuple[tuple[str, Any], ...]


def canonicalize_key(**kwargs: Any) -> StaticKey:
    """Convert keyword specialization arguments into a deterministic sorted tuple."""
    items: list[tuple[str, Any]] = []
    for k in sorted(kwargs):
        v = kwargs[k]
        if isinstance(v, list):
            v = tuple(v)
        items.append((k, v))
    return tuple(items)


def key_to_manifest_str(op_name: str, key: StaticKey) -> str:
    """Stable string key stored in manifest.json."""
    if not key:
        return op_name
    parts = ",".join(f"{k}={v}" for k, v in key)
    return f"{op_name}[{parts}]"


def make_symbol_name(op_name: str, key: StaticKey) -> str:
    """Valid C symbol name for TVM-FFI export (`__tvm_ffi_<symbol>`)."""
    raw = [op_name]
    for k, v in key:
        clean_v = str(v).replace(".", "p").replace("-", "m").replace(" ", "")
        raw.append(f"{k}_{clean_v}")
    symbol = "laoyao_" + "__".join(raw)
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in symbol)


@dataclass(frozen=True)
class CuteAotSpec:
    """Declarative build unit describing one CuTe DSL kernel specialization to compile AOT."""

    op_name: str
    static_key: StaticKey
    # Callable taking `arch_tag: str` and returning a TVM-FFI compiled cute object
    # (the return value of `cute.compile(..., options="... --enable-tvm-ffi")`).
    compile_fn: Callable[[str], Any]
    description: str = ""

    @property
    def manifest_key(self) -> str:
        return key_to_manifest_str(self.op_name, self.static_key)

    @property
    def symbol_name(self) -> str:
        return make_symbol_name(self.op_name, self.static_key)


@dataclass(frozen=True)
class CudaAotSpec:
    """Declarative build unit describing one offline-compiled CUDA (.cu -> .o) TVM-FFI kernel."""

    op_name: str
    static_key: StaticKey
    source_path: str
    extra_nvcc_flags: tuple[str, ...] = ()
    include_dirs: tuple[str, ...] = ()
    description: str = ""

    @property
    def manifest_key(self) -> str:
        return key_to_manifest_str(self.op_name, self.static_key)

    @property
    def symbol_name(self) -> str:
        return make_symbol_name(self.op_name, self.static_key)


AotSpec = CuteAotSpec | CudaAotSpec


class ProfileRegistry:
    """Container of AOT build specs grouped by `<model>_<arch>` profile."""

    def __init__(self) -> None:
        self._profiles: dict[str, Callable[[], Sequence[AotSpec]]] = {}

    def register(self, name: str) -> Callable[[Callable[[], Sequence[AotSpec]]], Callable[[], Sequence[AotSpec]]]:
        def decorator(fn: Callable[[], Sequence[AotSpec]]) -> Callable[[], Sequence[AotSpec]]:
            if name in self._profiles:
                raise ValueError(f"duplicate AOT profile: {name}")
            self._profiles[name] = fn
            return fn

        return decorator

    def get(self, name: str) -> Sequence[AotSpec]:
        if name not in self._profiles:
            avail = ", ".join(sorted(self._profiles)) or "<none>"
            raise KeyError(f"unknown AOT profile {name!r}; available: {avail}")
        return self._profiles[name]()

    def list_profiles(self) -> list[str]:
        return sorted(self._profiles)


PROFILE_REGISTRY = ProfileRegistry()
