"""Blackwell SM100/SM103 CuTe DSL kernel for Kimi-K3 MLA output gate.

Computes out = bf16(bf16(x) * bf16(sigmoid(gate))) with 128-bit vectorized
loads/stores (8 x bf16 per thread), 64-bit byte addressing, and PDL.
Reproduces PyTorch eager bf16 double-rounding bit-for-bit.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from laoyao_ops.kernels.sm100._utils.ptx import (
    load_bf16x8_evict_first,
    ptr_to_i64,
    store_bf16x8,
)


class MlaOutputGateSm100:
    def __init__(self, vec_size: int = 8, threads: int = 256, use_pdl: bool = True) -> None:
        assert vec_size == 8, "MlaOutputGateSm100 uses 128-bit (8 x bf16) vectors"
        self.vec_size = vec_size
        self.threads = threads
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        n_vecs = Int64(cute.size(x)) // Int64(self.vec_size)
        if n_vecs > Int64(0):
            grid_x = Int32((n_vecs - Int64(1)) // Int64(self.threads) + Int64(1))
            self.kernel(x, gate, out, n_vecs).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        n_vecs: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        vec_idx = Int64(bidx) * Int64(self.threads) + Int64(tidx)

        if vec_idx < n_vecs:
            byte_off = vec_idx * Int64(16)
            xv = load_bf16x8_evict_first(ptr_to_i64(x.iterator) + byte_off)
            gv = load_bf16x8_evict_first(ptr_to_i64(gate.iterator) + byte_off)

            one = Float32(1.0)
            ov = []
            for i in cutlass.range_constexpr(8):
                # Exact bf16(sigmoid(bf16)) then bf16(x * s) double rounding.
                s_bf16 = BFloat16(one / (one + cute.math.exp(-gv[i])))
                ov.append(xv[i] * Float32(s_bf16))

            store_bf16x8(ptr_to_i64(out.iterator) + byte_off, ov)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def compile_mla_output_gate_sm100(
    arch_tag: str,
    *,
    vec_size: int = 8,
    threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile MlaOutputGateSm100 with TVM-FFI ABI and dynamic 64-bit 1D SymInt length."""
    n_elems = cute.sym_int64(divisibility=vec_size)
    fake_x = make_fake_compact_tensor(BFloat16, (n_elems,), assumed_align=16)
    fake_g = make_fake_compact_tensor(BFloat16, (n_elems,), assumed_align=16)
    fake_o = make_fake_compact_tensor(BFloat16, (n_elems,), assumed_align=16)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        MlaOutputGateSm100(vec_size=vec_size, threads=threads, use_pdl=use_pdl),
        fake_x,
        fake_g,
        fake_o,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )
