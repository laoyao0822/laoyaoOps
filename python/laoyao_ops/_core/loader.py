"""Runtime loader for precompiled AOT TVM-FFI shared libraries (`liblaoyao_ops.so`).

Zero compiler dependency at runtime: only `tvm_ffi` is imported to dlopen the
packaged shared library and resolve `__tvm_ffi_<symbol>` callables.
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


def _compiled_root() -> Path:
    override = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "_compiled"


def _aot_disabled() -> bool:
    return os.environ.get("LAOYAO_OPS_DISABLE_AOT", "0").strip().lower() in ("1", "true", "yes")


def load_arch_bundle(arch_tag: Optional[str] = None) -> Optional[LoadedArchBundle]:
    """Load and cache the precompiled bundle for `arch_tag` if present."""
    if _aot_disabled():
        return None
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


def get_aot_kernel(
    op_name: str,
    static_key: StaticKey = (),
    *,
    device_index: Optional[int] = None,
) -> Optional[Any]:
    """Look up a precompiled AOT TVM-FFI function for `(op_name, static_key)` on the current device."""
    if _aot_disabled():
        return None
    tag = get_arch_tag(device_index)
    bundle = load_arch_bundle(tag)
    if bundle is None:
        return None
    return bundle.symbols.get(key_to_manifest_str(op_name, static_key))


def aot_status(device_index: Optional[int] = None) -> dict[str, Any]:
    """Diagnostic summary of loaded AOT bundle and symbols for the active GPU."""
    tag = get_arch_tag(device_index)
    if _aot_disabled():
        return {"arch": tag, "enabled": False, "loaded": False, "kernels": []}
    bundle = load_arch_bundle(tag)
    if bundle is None:
        return {
            "arch": tag,
            "enabled": True,
            "loaded": False,
            "compiled_dir": str(_compiled_root() / tag),
            "kernels": [],
        }
    return {
        "arch": tag,
        "enabled": True,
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
