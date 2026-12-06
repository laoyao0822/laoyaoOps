"""Blackwell SM100/SM103 CuTe DSL kernel for Kimi-K3 MLA output gate.

Computes out = bf16(bf16(x) * bf16(sigmoid(gate))) with 128-bit vectorized
loads/stores (8 x bf16 per thread) and Programmatic Dependent Launch (PDL).
Reproduces PyTorch eager bf16 double-rounding bit-for-bit.
"""

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream


class MlaOutputGateSm100:
    def __init__(self, vec_size: int = 8, threads: int = 256, use_pdl: bool = True) -> None:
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
        n_vecs = cute.size(x) // self.vec_size
        grid_x = cute.ceil_div(n_vecs, self.threads)
        self.kernel(x, gate, out).launch(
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
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        vec_idx = bidx * self.threads + tidx

        gX = cute.zipped_divide(x, (self.vec_size,))
        gG = cute.zipped_divide(gate, (self.vec_size,))
        gO = cute.zipped_divide(out, (self.vec_size,))
        n_vecs = cute.size(gX, mode=[1])

        if vec_idx < n_vecs:
            rX = cute.make_rmem_tensor((self.vec_size,), cutlass.BFloat16)
            rG = cute.make_rmem_tensor((self.vec_size,), cutlass.BFloat16)
            rO = cute.make_rmem_tensor((self.vec_size,), cutlass.BFloat16)

            cute.autovec_copy(gX[None, vec_idx], rX)
            cute.autovec_copy(gG[None, vec_idx], rG)

            one = cutlass.Float32(1.0)
            for i in cutlass.range_constexpr(self.vec_size):
                g_f32 = cutlass.Float32(rG[i])
                # Exact bf16(sigmoid(bf16)) then bf16(x * s) double rounding.
                s_bf16 = cutlass.BFloat16(one / (one + cute.math.exp(-g_f32)))
                rO[i] = cutlass.BFloat16(cutlass.Float32(rX[i]) * cutlass.Float32(s_bf16))

            cute.autovec_copy(rO, gO[None, vec_idx])

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def compile_mla_output_gate_sm100(
    arch_tag: str,
    *,
    vec_size: int = 8,
    threads: int = 256,
    use_pdl: bool = True,
) -> Any:
    """Compile MlaOutputGateSm100 with TVM-FFI ABI and dynamic 1D SymInt length."""
    n_elems = cute.sym_int32(divisibility=vec_size)
    fake_x = make_fake_compact_tensor(cutlass.BFloat16, (n_elems,), assumed_align=16)
    fake_g = make_fake_compact_tensor(cutlass.BFloat16, (n_elems,), assumed_align=16)
    fake_o = make_fake_compact_tensor(cutlass.BFloat16, (n_elems,), assumed_align=16)
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        MlaOutputGateSm100(vec_size=vec_size, threads=threads, use_pdl=use_pdl),
        fake_x,
        fake_g,
        fake_o,
        fake_stream,
        options=f"--enable-tvm-ffi --gpu-arch {arch_tag}",
    )
