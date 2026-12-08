"""CLI entrypoint: `python -m laoyao_ops.aot build --profile kimi_k31p_sm103`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from laoyao_ops._core.registry import PROFILE_REGISTRY
from laoyao_ops.aot.compiler import build_profile
import laoyao_ops.aot.profiles  # noqa: F401


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m laoyao_ops.aot", description="laoyaoOps offline AOT builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List available AOT profiles")

    p_build = sub.add_parser("build", help="Compile a profile into _compiled/<arch>/liblaoyao_ops.so")
    p_build.add_argument("--profile", required=True, help="Profile name (e.g. kimi_k31p_sm103)")
    p_build.add_argument("--arch", default=None, help="Target GPU arch (e.g. sm_103a); defaults to active GPU")
    p_build.add_argument("--output-root", type=Path, default=None, help="Override _compiled output root directory")
    p_build.add_argument("--cxx", default="g++", help="C++ linker binary")
    p_build.add_argument("-j", "--jobs", type=int, default=1, help="Parallel compile workers (default: 1)")
    p_build.add_argument("--obj-cache", type=Path, default=None, help="Optional content-hashed .o cache dir")

    args = parser.parse_args(argv)
    if args.cmd == "list":
        for name in PROFILE_REGISTRY.list_profiles():
            specs = PROFILE_REGISTRY.get(name)
            print(f"{name} ({len(specs)} kernel(s)):")
            for spec in specs:
                print(f"  - {spec.manifest_key} -> {spec.symbol_name}")
        return 0

    if args.cmd == "build":
        build_profile(
            args.profile,
            arch_tag=args.arch,
            output_root=args.output_root,
            cxx=args.cxx,
            jobs=args.jobs,
            obj_cache_dir=args.obj_cache,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
