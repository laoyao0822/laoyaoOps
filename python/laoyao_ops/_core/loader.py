"""Runtime loader for precompiled AOT TVM-FFI shared libraries (`liblaoyao_ops.so`).

Zero compiler dependency and zero silent fallback at runtime: only `tvm_ffi` is
imported to dlopen the packaged shared library and resolve `__tvm_ffi_<symbol>`
callables. Missing bundles or symbols fail fast with explicit errors.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Optional

from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.registry import StaticKey, key_to_manifest_str


@dataclass
class LoadedArchBundle:
    arch_tag: str
    lib_path: Path
    manifest: dict[str, Any]
    module: Any
    symbols: dict[str, Any]  # manifest_key -> tvm_ffi.Function


_BUNDLE_CACHE: dict[str, Optional[LoadedArchBundle]] = {}
_KERNEL_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = {}
_EXTRA_CACHES: list[dict[Any, Any]] = []


def register_kernel_cache(cache: dict[Any, Any]) -> dict[Any, Any]:
    """Register a module-local AOT kernel cache so `clear_loader_cache()` clears it."""
    _EXTRA_CACHES.append(cache)
    return cache


def _compiled_root() -> Path:
    override = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "_compiled"


def load_arch_bundle(arch_tag: Optional[str] = None) -> Optional[LoadedArchBundle]:
    """Load and cache the precompiled bundle for `arch_tag` if present."""
    tag = arch_tag or get_arch_tag()
    if tag in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[tag]

    arch_dir = _compiled_root() / tag
    manifest_path = arch_dir / "manifest.json"
    lib_path = arch_dir / "liblaoyao_ops.so"
    if not manifest_path.is_file() or not lib_path.is_file():
        _BUNDLE_CACHE[tag] = None
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("arch") != tag:
        raise RuntimeError(
            f"AOT manifest arch mismatch in {manifest_path}: expected {tag!r}, got {manifest.get('arch')!r}"
        )

    import tvm_ffi

    module = tvm_ffi.load_module(str(lib_path), keep_module_alive=True)
    symbols: dict[str, Any] = {}
    for mkey, entry in manifest.get("kernels", {}).items():
        sym = entry["symbol"]
        symbols[mkey] = module.get_function(sym)

    bundle = LoadedArchBundle(
        arch_tag=tag,
        lib_path=lib_path,
        manifest=manifest,
        module=module,
        symbols=symbols,
    )
    _BUNDLE_CACHE[tag] = bundle
    return bundle


def require_aot_kernel(
    op_name: str,
    static_key: StaticKey = (),
    *,
    device_index: Optional[int] = None,
) -> Any:
    """Resolve a precompiled AOT TVM-FFI kernel or fail fast with a clear RuntimeError."""
    cache_key = (op_name, static_key, device_index)
    fn = _KERNEL_CACHE.get(cache_key)
    if fn is not None:
        return fn
    tag = get_arch_tag(device_index)
    bundle = load_arch_bundle(tag)
    mkey = key_to_manifest_str(op_name, static_key)
    if bundle is None:
        arch_dir = _compiled_root() / tag
        raise RuntimeError(
            f"AOT bundle for arch {tag!r} not found at {arch_dir} while resolving {mkey!r}. "
            f"Build it first with `python -m laoyao_ops.aot build --profile <profile> --arch {tag}`."
        )
    fn = bundle.symbols.get(mkey)
    if fn is None:
        avail = ", ".join(sorted(bundle.symbols)) or "<none>"
        raise RuntimeError(
            f"AOT kernel {mkey!r} is not compiled in {bundle.lib_path} (arch={tag}). "
            f"Available kernels: {avail}"
        )
    _KERNEL_CACHE[cache_key] = fn
    return fn


def aot_status(device_index: Optional[int] = None) -> dict[str, Any]:
    """Diagnostic summary of loaded AOT bundle and symbols for the active GPU."""
    tag = get_arch_tag(device_index)
    bundle = load_arch_bundle(tag)
    if bundle is None:
        return {
            "arch": tag,
            "loaded": False,
            "compiled_dir": str(_compiled_root() / tag),
            "kernels": [],
        }
    return {
        "arch": tag,
        "loaded": True,
        "lib_path": str(bundle.lib_path),
        "cuda_version": bundle.manifest.get("cuda_version"),
        "cutlass_version": bundle.manifest.get("cutlass_version"),
        "tvm_ffi_version": bundle.manifest.get("tvm_ffi_version"),
        "profile": bundle.manifest.get("profile"),
        "kernels": sorted(bundle.symbols.keys()),
    }


def clear_loader_cache() -> None:
    _BUNDLE_CACHE.clear()
    _KERNEL_CACHE.clear()
    for cache in _EXTRA_CACHES:
        cache.clear()
