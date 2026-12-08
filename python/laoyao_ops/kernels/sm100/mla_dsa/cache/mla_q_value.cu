// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for MLA Query & Value Operations:
//   - P2-10a (`LAOYAO_MLA_QV_OP == 0`): `mla_q_concat_quant`
//       Single-pass 256-bit/128-bit vectorized concatenation of q_nope [T, H, kv_dim] +
//       q_pe [T, H, rope_dim] -> [T, H, kv_dim + rope_dim] in BF16 (`LAOYAO_MLA_Q_FP8 == 0`)
//       or static per-tensor FP8 E4M3FN (`LAOYAO_MLA_Q_FP8 == 1`, FMA-refined exact division).
//       Supports arbitrary strided views (e.g. `(H, T, kv_dim).transpose(0, 1)` from bmm) with
//       zero intermediate copy.
//   - P2-10b (`LAOYAO_MLA_QV_OP == 1`): `mla_value_gate`
//       Fused `out[t, h, :] = bf16(bf16(latent_out[t, h, :] @ W_UV[h]) * bf16(sigmoid(gate[t, h, :])))`
//       (or pure W_UV BMM when gate is omitted) for ALL T >= 1.
//       Zero shape-specific T==1/2/3 kernels: pure geometric Blackwell 5th-gen
//       `tcgen05.mma.cta_group::1.kind::f16` + 3D TMA across dynamic (T, H, K, V),
//       natively supporting both K-contiguous (a/b_major=0) and V-contiguous (a/b_major=1)
//       layouts, coalesced 128-bit SMEM-staged sigmoid epilogue, and optional PDL Split-K
//       ONLY when the base CTA grid < SM count.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI env stream, PDL-enabled,
// zero shape whitelists, and CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if LAOYAO_MLA_QV_OP == 1
#include <cudaTypedefs.h>
#endif
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_MLA_QV_OP
#error "LAOYAO_MLA_QV_OP must be defined (0=q_concat_quant, 1=value_gate)"
#endif

#if LAOYAO_MLA_QV_OP == 0
#ifndef LAOYAO_MLA_Q_FP8
#error "LAOYAO_MLA_Q_FP8 must be defined (0=bf16, 1=fp8_e4m3)"
#endif
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

template <typename KernelFn, typename ParamsT>
inline void launch_pdl(
    KernelFn kernel_fn,
    dim3 grid,
    dim3 block,
    const ParamsT& params,
    cudaStream_t stream,
    size_t dynamic_smem_bytes = 0) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = dynamic_smem_bytes;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel_fn, params));
}

// ===========================================================================
// OP 0: mla_q_concat_quant (P2-10a)
// ===========================================================================
#if LAOYAO_MLA_QV_OP == 0

struct alignas(32) U32x8 {
  uint32_t u[8];
};

__device__ __forceinline__ U32x8 ld256_cs(const void* ptr) {
  U32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
        "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
      : "l"(ptr));
#else
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ptr) + 16);
  v.u[0] = lo.x; v.u[1] = lo.y; v.u[2] = lo.z; v.u[3] = lo.w;
  v.u[4] = hi.x; v.u[5] = hi.y; v.u[6] = hi.z; v.u[7] = hi.w;
#endif
  return v;
}

__device__ __forceinline__ uint4 ld128_cs(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st128_cs(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint32_t ld32_cs(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

#if !LAOYAO_MLA_Q_FP8

__device__ __forceinline__ void st256_cs(void* ptr, U32x8 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(v.u[0]), "r"(v.u[1]), "r"(v.u[2]), "r"(v.u[3]),
         "r"(v.u[4]), "r"(v.u[5]), "r"(v.u[6]), "r"(v.u[7])
      : "memory");
#else
  st128_cs(ptr, make_uint4(v.u[0], v.u[1], v.u[2], v.u[3]));
  st128_cs(static_cast<uint8_t*>(ptr) + 16, make_uint4(v.u[4], v.u[5], v.u[6], v.u[7]));
#endif
}

__device__ __forceinline__ void st32_cs(void* ptr, uint32_t v) {
  asm volatile("st.global.cs.b32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

#else

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

__device__ __forceinline__ void st64_cs(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st16_cs(void* ptr, uint16_t v) {
  asm volatile("st.global.cs.b16 [%0], %1;" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
  float lo, hi;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(lo), "=f"(hi) : "r"(w));
  return make_float2(lo, hi);
}

__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
#else
  (void)lo;
  (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint8_t pack_e4m3_f32(float x) {
  return static_cast<uint8_t>(pack_e4m3x2_f32(x, 0.0f) & 0xFFu);
}

// FMA-refined exact division on fast FP32 FMA pipes (avoids per-element SFU __fdiv_rn stall).
__device__ __forceinline__ float fast_exact_div(float x, float scale, float inv_scale) {
  const float q0 = x * inv_scale;
  return fmaf(fmaf(-q0, scale, x), inv_scale, q0);
}

__device__ __forceinline__ uint32_t quant_bf16x4_div(
    uint32_t w0, uint32_t w1, float scale, float inv_scale) {
  const float2 p0 = unpack_bf16x2(w0);
  const float2 p1 = unpack_bf16x2(w1);
  const uint32_t lo = static_cast<uint32_t>(pack_e4m3x2_f32(
      fast_exact_div(p0.x, scale, inv_scale), fast_exact_div(p0.y, scale, inv_scale)));
  const uint32_t hi = static_cast<uint32_t>(pack_e4m3x2_f32(
      fast_exact_div(p1.x, scale, inv_scale), fast_exact_div(p1.y, scale, inv_scale)));
  return lo | (hi << 16);
}

__device__ __forceinline__ uint2 quant_bf16x8_div(uint4 raw, float scale, float inv_scale) {
  return make_uint2(
      quant_bf16x4_div(raw.x, raw.y, scale, inv_scale),
      quant_bf16x4_div(raw.z, raw.w, scale, inv_scale));
}

__device__ __forceinline__ uint4 quant_bf16x16_div(U32x8 raw, float scale, float inv_scale) {
  return make_uint4(
      quant_bf16x4_div(raw.u[0], raw.u[1], scale, inv_scale),
      quant_bf16x4_div(raw.u[2], raw.u[3], scale, inv_scale),
      quant_bf16x4_div(raw.u[4], raw.u[5], scale, inv_scale),
      quant_bf16x4_div(raw.u[6], raw.u[7], scale, inv_scale));
}

#endif  // LAOYAO_MLA_Q_FP8

struct MlaQConcatParams {
  const __nv_bfloat16* q_nope;
  const __nv_bfloat16* q_pe;
  const float* q_scale;
  void* out;

  int64_t nope_t_stride;
  int64_t nope_h_stride;
  int64_t pe_t_stride;
  int64_t pe_h_stride;
  int64_t out_t_stride;
  int64_t out_h_stride;

  uint32_t T;
  uint32_t H;
  uint32_t kv_dim;
  uint32_t rope_dim;
};

__global__ __launch_bounds__(256) void mla_q_concat_quant_kernel(MlaQConcatParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t flat_row =
      static_cast<uint64_t>(blockIdx.x) * kWarpsPerCta + static_cast<uint64_t>(warp_id);
  const uint64_t total_rows = static_cast<uint64_t>(p.T) * static_cast<uint64_t>(p.H);

  pdl_wait();

  if (flat_row >= total_rows) {
    pdl_launch_dependents();
    return;
  }

  const int64_t t_id = static_cast<int64_t>(flat_row / static_cast<uint64_t>(p.H));
  const int64_t h_id =
      static_cast<int64_t>(flat_row - static_cast<uint64_t>(t_id) * static_cast<uint64_t>(p.H));

  const __nv_bfloat16* nope_src = p.q_nope + t_id * p.nope_t_stride + h_id * p.nope_h_stride;
  const __nv_bfloat16* pe_src = p.q_pe + t_id * p.pe_t_stride + h_id * p.pe_h_stride;

#if !LAOYAO_MLA_Q_FP8
  __nv_bfloat16* out_row =
      static_cast<__nv_bfloat16*>(p.out) + t_id * p.out_t_stride + h_id * p.out_h_stride;
  constexpr uintptr_t kOutAlign256 = 31u;
  constexpr uintptr_t kOutAlign128 = 15u;
  constexpr uintptr_t kOutAlign32 = 3u;
#else
  uint8_t* out_row =
      static_cast<uint8_t*>(p.out) + t_id * p.out_t_stride + h_id * p.out_h_stride;
  const float scale = __ldg(p.q_scale);
  const float inv_scale = __fdiv_rn(1.0f, scale);
  constexpr uintptr_t kOutAlign256 = 15u;
  constexpr uintptr_t kOutAlign128 = 7u;
  constexpr uintptr_t kOutAlign32 = 1u;
#endif

  // 1. q_nope copy / quantize
  const bool nope_256 =
      ((p.kv_dim & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(nope_src) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_row) & kOutAlign256) == 0u);
  const bool nope_128 =
      ((p.kv_dim & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(nope_src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_row) & kOutAlign128) == 0u);

  if (nope_256) {
    const uint32_t num_vecs = p.kv_dim >> 4;
    const U32x8* src_v = reinterpret_cast<const U32x8*>(nope_src);
    for (uint32_t v = lane; v < num_vecs; v += 32u) {
      const U32x8 raw = ld256_cs(src_v + v);
#if !LAOYAO_MLA_Q_FP8
      st256_cs(reinterpret_cast<U32x8*>(out_row) + v, raw);
#else
      st128_cs(reinterpret_cast<uint4*>(out_row) + v, quant_bf16x16_div(raw, scale, inv_scale));
#endif
    }
  } else if (nope_128) {
    const uint32_t num_vecs = p.kv_dim >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(nope_src);
    for (uint32_t v = lane; v < num_vecs; v += 32u) {
      const uint4 raw = ld128_cs(src_v + v);
#if !LAOYAO_MLA_Q_FP8
      st128_cs(reinterpret_cast<uint4*>(out_row) + v, raw);
#else
      st64_cs(reinterpret_cast<uint2*>(out_row) + v, quant_bf16x8_div(raw, scale, inv_scale));
#endif
    }
  } else {
    for (uint32_t d = lane; d < p.kv_dim; d += 32u) {
      const __nv_bfloat16 x = __ldg(nope_src + d);
#if !LAOYAO_MLA_Q_FP8
      out_row[d] = x;
#else
      out_row[d] = pack_e4m3_f32(fast_exact_div(__bfloat162float(x), scale, inv_scale));
#endif
    }
  }

  // 2. q_pe copy / quantize
  if (p.rope_dim > 0u) {
    auto* out_pe = out_row + p.kv_dim;
    const bool pe_128 =
        (p.rope_dim >= 256u) && ((p.rope_dim & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pe_src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_pe) & kOutAlign128) == 0u);
    const bool pe_32 =
        ((p.rope_dim & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pe_src) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_pe) & kOutAlign32) == 0u);

    if (pe_128) {
      const uint32_t num_vecs = p.rope_dim >> 3;
      const uint4* src_v = reinterpret_cast<const uint4*>(pe_src);
      for (uint32_t v = lane; v < num_vecs; v += 32u) {
        const uint4 raw = ld128_cs(src_v + v);
#if !LAOYAO_MLA_Q_FP8
        st128_cs(reinterpret_cast<uint4*>(out_pe) + v, raw);
#else
        st64_cs(reinterpret_cast<uint2*>(out_pe) + v, quant_bf16x8_div(raw, scale, inv_scale));
#endif
      }
    } else if (pe_32) {
      const uint32_t num_pairs = p.rope_dim >> 1;
      const uint32_t* src_v = reinterpret_cast<const uint32_t*>(pe_src);
      for (uint32_t v = lane; v < num_pairs; v += 32u) {
        const uint32_t raw = ld32_cs(src_v + v);
#if !LAOYAO_MLA_Q_FP8
        st32_cs(reinterpret_cast<uint32_t*>(out_pe) + v, raw);
#else
        const float2 f = unpack_bf16x2(raw);
        st16_cs(
            reinterpret_cast<uint16_t*>(out_pe) + v,
            pack_e4m3x2_f32(
                fast_exact_div(f.x, scale, inv_scale), fast_exact_div(f.y, scale, inv_scale)));
#endif
      }
    } else {
      for (uint32_t d = lane; d < p.rope_dim; d += 32u) {
        const __nv_bfloat16 x = __ldg(pe_src + d);
#if !LAOYAO_MLA_Q_FP8
        out_pe[d] = x;
#else
        out_pe[d] = pack_e4m3_f32(fast_exact_div(__bfloat162float(x), scale, inv_scale));
#endif
      }
    }
  }

  pdl_launch_dependents();
}

void RunMlaQConcatQuant(
    tvm::ffi::TensorView q_nope,
    tvm::ffi::TensorView q_pe,
    tvm::ffi::TensorView q_scale,
    tvm::ffi::TensorView out) {
  TVM_FFI_ICHECK_EQ(q_nope.device().device_type, kDLCUDA);
  const int dev_id = q_nope.device().device_id;
  TVM_FFI_ICHECK_EQ(q_pe.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(q_pe.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(q_nope) && is_bf16(q_pe));
#if !LAOYAO_MLA_Q_FP8
  TVM_FFI_ICHECK(is_bf16(out));
  (void)q_scale;
#else
  TVM_FFI_ICHECK(is_u8(out));
  TVM_FFI_ICHECK_EQ(q_scale.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(q_scale.device().device_id, dev_id);
  TVM_FFI_ICHECK(is_fp32(q_scale));
  TVM_FFI_ICHECK(q_scale.ndim() == 0 || (q_scale.ndim() == 1 && q_scale.size(0) == 1));
#endif

  TVM_FFI_ICHECK_EQ(q_nope.ndim(), 3);
  TVM_FFI_ICHECK_EQ(q_pe.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);

  const int64_t T64 = q_nope.size(0);
  const int64_t H64 = q_nope.size(1);
  const int64_t kv_dim64 = q_nope.size(2);
  const int64_t rope_dim64 = q_pe.size(2);

  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GT(H64, 0);
  TVM_FFI_ICHECK_GT(kv_dim64, 0);
  TVM_FFI_ICHECK_GE(rope_dim64, 0);
  TVM_FFI_ICHECK_LE(T64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_LE(H64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_LE(kv_dim64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_LE(rope_dim64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_EQ(kv_dim64 & 7, 0);
  TVM_FFI_ICHECK_EQ(rope_dim64 & 7, 0);

  TVM_FFI_ICHECK_EQ(q_pe.size(0), T64);
  TVM_FFI_ICHECK_EQ(q_pe.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), kv_dim64 + rope_dim64);

  TVM_FFI_ICHECK_EQ(q_nope.stride(2), 1);
  TVM_FFI_ICHECK(rope_dim64 == 0 || q_pe.stride(2) == 1);
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  if (T64 == 0) {
    return;
  }

  const uint64_t total_rows = static_cast<uint64_t>(T64) * static_cast<uint64_t>(H64);
  const uint64_t grid_x64 = (total_rows + 7ull) / 8ull;
  TVM_FFI_ICHECK_LE(grid_x64, static_cast<uint64_t>(INT32_MAX));

  MlaQConcatParams p{};
  p.q_nope = static_cast<const __nv_bfloat16*>(q_nope.data_ptr());
  p.q_pe = static_cast<const __nv_bfloat16*>(q_pe.data_ptr());
#if LAOYAO_MLA_Q_FP8
  p.q_scale = static_cast<const float*>(q_scale.data_ptr());
#endif
  p.out = out.data_ptr();
  p.nope_t_stride = q_nope.stride(0);
  p.nope_h_stride = q_nope.stride(1);
  p.pe_t_stride = q_pe.stride(0);
  p.pe_h_stride = q_pe.stride(1);
  p.out_t_stride = out.stride(0);
  p.out_h_stride = out.stride(1);
  p.T = static_cast<uint32_t>(T64);
  p.H = static_cast<uint32_t>(H64);
  p.kv_dim = static_cast<uint32_t>(kv_dim64);
  p.rope_dim = static_cast<uint32_t>(rope_dim64);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  launch_pdl(
      mla_q_concat_quant_kernel,
      dim3(static_cast<uint32_t>(grid_x64), 1u, 1u),
      dim3(256u, 1u, 1u),
      p,
      stream);
}

// ===========================================================================
// OP 1: mla_value_gate (P2-10b) — Blackwell SM103 tcgen05.mma + 3D TMA
// ===========================================================================
#elif LAOYAO_MLA_QV_OP == 1

constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kGridMaxYZ = 65535u;
constexpr uint32_t kBK = 64u;  // 64 BF16 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kMaxSplitK = 8u;

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

struct MlaValueGateParams {
  const __nv_bfloat16* latent;
  const __nv_bfloat16* w_uv;
  const __nv_bfloat16* gate;  // nullptr when has_gate == 0
  __nv_bfloat16* out;
  float* workspace;  // [split_k, T, H, V] FP32 contiguous when split_k > 1

  int64_t latent_t_stride;
  int64_t latent_h_stride;
  int64_t w_head_stride;
  int64_t w_k_stride;
  int64_t w_v_stride;
  int64_t gate_t_stride;
  int64_t gate_h_stride;
  int64_t out_t_stride;
  int64_t out_h_stride;

  uint32_t T;
  uint32_t H;
  uint32_t K;
  uint32_t V;
  uint32_t split_k;
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (3D TMA, mbarrier, tcgen05, SFU gate)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t pred = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
#else
  return (threadIdx.x & 31u) == 0u;
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_epilogue() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void tma_3d_1cta(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_3d_1cta_evict(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], pol;\n\t"
      "}"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
      : "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_alloc_1cta(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(to_shared(dst)), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tmem_relinquish_1cta() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_dealloc_1cta(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :: "r"(addr), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_commit_1cta(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

// 128B swizzle SMEM descriptor (SBO = 1024B = 64 * 16B, LBO = 1, ver = 1, swizzle = 2).
// Valid for both K-major [M/N, 64] and single-slab MN-major [64, 64].
__device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | kStatic;
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_1cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kIdesc)
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x32(uint32_t taddr, float (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
        "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
        "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
        "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
        "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void st128_cs(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld128_cs(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

struct alignas(32) U32x8 {
  uint32_t u[8];
};

__device__ __forceinline__ U32x8 ld256_cs(const void* ptr) {
  U32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
        "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
      : "l"(ptr));
#else
  const uint4 lo = ld128_cs(ptr);
  const uint4 hi = ld128_cs(static_cast<const uint8_t*>(ptr) + 16);
  v.u[0] = lo.x; v.u[1] = lo.y; v.u[2] = lo.z; v.u[3] = lo.w;
  v.u[4] = hi.x; v.u[5] = hi.y; v.u[6] = hi.z; v.u[7] = hi.w;
#endif
  return v;
}

__device__ __forceinline__ void st256_cs(void* ptr, U32x8 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(v.u[0]), "r"(v.u[1]), "r"(v.u[2]), "r"(v.u[3]),
         "r"(v.u[4]), "r"(v.u[5]), "r"(v.u[6]), "r"(v.u[7])
      : "memory");
#else
  st128_cs(ptr, make_uint4(v.u[0], v.u[1], v.u[2], v.u[3]));
  st128_cs(static_cast<uint8_t*>(ptr) + 16, make_uint4(v.u[4], v.u[5], v.u[6], v.u[7]));
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// Fast native SM103 SFU sigmoid gate:
//   sigmoid(g) = 0.5 * (1 + tanh(0.5 * g)), bf16(bf16(x) * bf16(sigmoid(g))).
__device__ __forceinline__ __nv_bfloat16 eval_gate_bf16(__nv_bfloat16 x_bf, __nv_bfloat16 gate_bf) {
  const float x = __bfloat162float(x_bf);
  const float gf = __bfloat162float(gate_bf);
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * gf));
  const float s = __bfloat162float(__float2bfloat16_rn(fmaf(0.5f, th, 0.5f)));
  return __float2bfloat16_rn(x * s);
}

__device__ __forceinline__ __nv_bfloat16 eval_mla_gate_scalar(
    float acc_f32, const __nv_bfloat16* gate_ptr) {
  const __nv_bfloat16 x_bf = __float2bfloat16_rn(acc_f32);
  if (gate_ptr == nullptr) return x_bf;
  return eval_gate_bf16(x_bf, __ldg(gate_ptr));
}

// 4-instruction native SM90+/SM103 BF16x2 sigmoid gate (2 elements per single MUFU.TANH!).
__device__ __forceinline__ uint32_t apply_gate_bf16x2(uint32_t x2, uint32_t g2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t out;
  const uint32_t half2 = 0x3F003F00u;  // {0.5bf16, 0.5bf16}
  asm("{\n\t"
      ".reg .b32 gh, th, s;\n\t"
      "mul.rn.bf16x2 gh, %2, %3;\n\t"
      "tanh.approx.bf16x2 th, gh;\n\t"
      "fma.rn.bf16x2 s, th, %3, %3;\n\t"
      "mul.rn.bf16x2 %0, %1, s;\n\t"
      "}"
      : "=r"(out)
      : "r"(x2), "r"(g2), "r"(half2));
  return out;
#else
  const __nv_bfloat16 y0 = eval_gate_bf16(
      __ushort_as_bfloat16(static_cast<uint16_t>(x2 & 0xFFFFu)),
      __ushort_as_bfloat16(static_cast<uint16_t>(g2 & 0xFFFFu)));
  const __nv_bfloat16 y1 = eval_gate_bf16(
      __ushort_as_bfloat16(static_cast<uint16_t>(x2 >> 16)),
      __ushort_as_bfloat16(static_cast<uint16_t>(g2 >> 16)));
  return pack_bf16x2(y0, y1);
#endif
}

__device__ __forceinline__ uint4 apply_gate_bf16x8(uint4 x8, uint4 g8) {
  return make_uint4(
      apply_gate_bf16x2(x8.x, g8.x),
      apply_gate_bf16x2(x8.y, g8.y),
      apply_gate_bf16x2(x8.z, g8.z),
      apply_gate_bf16x2(x8.w, g8.w));
}

__device__ __forceinline__ U32x8 apply_gate_bf16x16(U32x8 x16, U32x8 g16) {
  U32x8 out;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    out.u[i] = apply_gate_bf16x2(x16.u[i], g16.u[i]);
  }
  return out;
}

__device__ __forceinline__ uint4 pack_8f32_to_bf16_u4(const float* v) {
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&p0),
      *reinterpret_cast<const uint32_t*>(&p1),
      *reinterpret_cast<const uint32_t*>(&p2),
      *reinterpret_cast<const uint32_t*>(&p3));
}

// ---------------------------------------------------------------------------
// Kernel A: Small-to-Medium T (T <= 64, or small H) — `tcgen05` 64_V x {16,32,64}_T
//   A_mma = W_UV (64_V, K-major or MN-major), B_mma = Latent ({16,32,64}_T, K-major).
//   6 warps (192 threads): W4=3D TMA, W5=tcgen05.mma, W0..3=coalesced SMEM-staged epilogue.
//   Uses <= 98 KiB SMEM -> 2 CTAs/SM -> 192 CTAs (H=96, V=128) fit in ONE SINGLE WAVE!
// ---------------------------------------------------------------------------
template <uint32_t kBT, uint32_t kStages>
constexpr size_t smem_tc_64v() {
  constexpr size_t kPipe = size_t(kStages) * size_t(64u + kBT) * size_t(kBK) * 2u;
  constexpr size_t kEpi = size_t(kBT) * 68u * sizeof(float);
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kBT, uint32_t kStages, bool kKContig, bool kSplitK>
__global__ __launch_bounds__(192, 2) void mla_value_gate_tc_64v_kernel(
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_lat,
    MlaValueGateParams p) {
  constexpr uint32_t kBV = 64u;
  constexpr uint32_t kTmemCols = (kBT <= 32u) ? 32u : 64u;
  constexpr uint32_t kAMajorBit = kKContig ? 0u : (1u << 15);
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | kAMajorBit | ((kBT >> 3) << 17) | ((kBV >> 4) << 24);
  constexpr uint32_t kWBytes = kBV * kBK * 2u;     // 8192 B
  constexpr uint32_t kLatBytes = kBT * kBK * 2u;   // 2048 / 4096 / 8192 B
  constexpr uint32_t kStageStride = kWBytes + kLatBytes;
  constexpr uint32_t kEpiStride = 68u;  // 68 floats (16B aligned, bank-conflict-free)

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;

  uint32_t t_tile = blockIdx.x;
  uint32_t sk = 0u;
  if constexpr (kSplitK) {
    t_tile = blockIdx.x / p.split_k;
    sk = blockIdx.x - t_tile * p.split_k;
  }
  const uint32_t t_base = t_tile * kBT;
  const uint32_t v_base = blockIdx.y * kBV;
  const uint32_t h = blockIdx.z;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  uint32_t tile_begin = 0u;
  uint32_t tile_end = total_k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = total_k_tiles / p.split_k;
    const uint32_t rem_k = total_k_tiles - base_k * p.split_k;
    tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
    tile_end = tile_begin + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_tiles = tile_end - tile_begin;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
    mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      pdl_wait();
      uint32_t stage = 0u;
      uint32_t empty_parity = 1u;
      const bool evict_w = (!kSplitK) && (gridDim.x == 1u);
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[stage], empty_parity);
        uint8_t* s_w = pipe_base + stage * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        mbar_expect_tx_cta(&full_mbar[stage], kStageStride);
        if constexpr (kKContig) {
          if (evict_w) {
            tma_3d_1cta_evict(s_w, &tma_w, k_coord, static_cast<int32_t>(v_base), static_cast<int32_t>(h), &full_mbar[stage]);
          } else {
            tma_3d_1cta(s_w, &tma_w, k_coord, static_cast<int32_t>(v_base), static_cast<int32_t>(h), &full_mbar[stage]);
          }
        } else {
          if (evict_w) {
            tma_3d_1cta_evict(s_w, &tma_w, static_cast<int32_t>(v_base), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
          } else {
            tma_3d_1cta(s_w, &tma_w, static_cast<int32_t>(v_base), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
          }
        }
        tma_3d_1cta(
            s_w + kWBytes,
            &tma_lat,
            k_coord,
            static_cast<int32_t>(t_base),
            static_cast<int32_t>(h),
            &full_mbar[stage]);
        if (++stage == kStages) { stage = 0u; empty_parity ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t stage = 0u;
      uint32_t full_parity = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[stage], full_parity);
        const uint32_t s_w_addr = to_shared(pipe_base + stage * kStageStride);
        const uint32_t s_lat_addr = s_w_addr + kWBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          const uint32_t w_off = kKContig ? (ks * 32u) : (ks * 2048u);
          tc_umma_1cta<kIdesc>(
              tmem_base,
              make_sw128_desc(s_w_addr + w_off),
              make_sw128_desc(s_lat_addr + ks * 32u),
              (iter == 0u && ks == 0u) ? 0u : 1u);
        }
        tc_commit_1cta(&empty_mbar[stage]);
        if (++stage == kStages) { stage = 0u; full_parity ^= 1u; }
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_cta(mma_done_mbar, 0u);
    tc_fence_after();
    if constexpr (!kSplitK) pdl_launch_dependents();

    float* s_epi = reinterpret_cast<float*>(pipe_base);
    const uint32_t lane = tid & 31u;
    const uint32_t v_local = (wid << 4) | (lane & 15u);  // 0..63 when lane < 16

    if constexpr (kBT == 16u) {
      float r[16];
      tc_ld_32x32b_x16(tmem_base, r);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s_epi[i * kEpiStride + v_local] = r[i];
      }
    } else if constexpr (kBT == 32u) {
      float r[32];
      tc_ld_32x32b_x32(tmem_base, r);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[i * kEpiStride + v_local] = r[i];
      }
    } else {
      float r0[32], r1[32];
      tc_ld_32x32b_x32(tmem_base, r0);
      tc_ld_32x32b_x32(tmem_base + 32u, r1);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[i * kEpiStride + v_local] = r0[i];
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[(32u + i) * kEpiStride + v_local] = r1[i];
      }
    }
    bar_sync_epilogue();

    if constexpr (kSplitK) {
      const uint64_t split_base =
          static_cast<uint64_t>(sk) * static_cast<uint64_t>(p.T) * p.H * p.V;
      const uint32_t row_w = tid >> 4;          // 0..7
      const uint32_t col4 = (tid & 15u) * 4u;   // 0, 4, ..., 60
      const bool full_v = (v_base + kBV <= p.V);
      if (full_v && ((p.V & 3u) == 0u) && ((v_base & 3u) == 0u)) {
        for (uint32_t r = row_w; r < kBT; r += 8u) {
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            float* dst = p.workspace + split_base +
                         (static_cast<uint64_t>(tg) * p.H + h) * p.V + v_base + col4;
            const float4 fv = (num_tiles > 0u)
                ? *reinterpret_cast<const float4*>(s_epi + r * kEpiStride + col4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(dst) = fv;
          }
        }
      } else if (tid < kBV && v_base + tid < p.V) {
        for (uint32_t r = 0u; r < kBT; ++r) {
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            p.workspace[split_base + (static_cast<uint64_t>(tg) * p.H + h) * p.V + v_base + tid] =
                (num_tiles > 0u) ? s_epi[r * kEpiStride + tid] : 0.0f;
          }
        }
      }
      pdl_launch_dependents();
    } else {
      const __nv_bfloat16* gate_h =
          (p.gate != nullptr) ? (p.gate + static_cast<int64_t>(h) * p.gate_h_stride + v_base) : nullptr;
      __nv_bfloat16* out_h = p.out + static_cast<int64_t>(h) * p.out_h_stride + v_base;
      const bool full_v = (v_base + kBV <= p.V);
      const bool vec_ok = full_v &&
          ((reinterpret_cast<uintptr_t>(out_h) & 15u) == 0u) &&
          (p.T <= 1u || ((p.out_t_stride & 7) == 0)) &&
          (gate_h == nullptr ||
           (((reinterpret_cast<uintptr_t>(gate_h) & 15u) == 0u) &&
            (p.T <= 1u || ((p.gate_t_stride & 7) == 0))));
      if (vec_ok) {
        // 128 threads -> 16 rows in parallel x 8 threads/row (8 x uint4 = 64 BF16 = 128B full line!)
        const uint32_t row_w = tid >> 3;        // 0..15
        const uint32_t v_col = (tid & 7u) * 8u; // 0, 8, ..., 56
        constexpr uint32_t kIters = kBT / 16u;
        uint4 gu[kIters];
        if (gate_h != nullptr) {
#pragma unroll
          for (uint32_t it = 0u; it < kIters; ++it) {
            const uint32_t tg = t_base + row_w + it * 16u;
            if (tg < p.T) {
              gu[it] = ld128_cs(gate_h + static_cast<int64_t>(tg) * p.gate_t_stride + v_col);
            }
          }
        }
#pragma unroll
        for (uint32_t it = 0u; it < kIters; ++it) {
          const uint32_t r = row_w + it * 16u;
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            const float* src = s_epi + r * kEpiStride + v_col;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
            const float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            uint4 x8 = pack_8f32_to_bf16_u4(vals);
            if (gate_h != nullptr) {
              x8 = apply_gate_bf16x8(x8, gu[it]);
            }
            st128_cs(out_h + static_cast<int64_t>(tg) * p.out_t_stride + v_col, x8);
          }
        }
      } else if (tid < kBV && v_base + tid < p.V) {
        for (uint32_t r = 0u; r < kBT; ++r) {
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            const float acc = s_epi[r * kEpiStride + tid];
            const __nv_bfloat16* gp = gate_h
                ? (gate_h + static_cast<int64_t>(tg) * p.gate_t_stride + tid)
                : nullptr;
            out_h[static_cast<int64_t>(tg) * p.out_t_stride + tid] = eval_mla_gate_scalar(acc, gp);
          }
        }
      }
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel B: Large T (T > 64) — `tcgen05` 128_T x {64,128}_V (Full 128 Datapaths!)
//   A_mma = Latent (128_T, K-major), B_mma = W_UV ({64,128}_V, K-major or MN-major).
//   Single-pass BF16 SMEM-staged coalesced 128-bit/256-byte epilogue (1 barrier!).
//   Uses <= 98 KiB SMEM -> 2 CTAs/SM -> 192 CTAs (T=128/256, H=96) fit in ONE WAVE!
// ---------------------------------------------------------------------------
template <uint32_t kBV, uint32_t kStages>
constexpr size_t smem_tc_128t() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBV) * size_t(kBK) * 2u;
  constexpr size_t kEpi = size_t(128u) * size_t((kBV == 128u) ? 144u : 72u) * sizeof(uint16_t);
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kBV, uint32_t kStages, bool kKContig>
__global__ __launch_bounds__(192, 2) void mla_value_gate_tc_128t_kernel(
    const __grid_constant__ CUtensorMap tma_lat,
    const __grid_constant__ CUtensorMap tma_w,
    MlaValueGateParams p) {
  constexpr uint32_t kBT = 128u;
  constexpr uint32_t kTmemCols = kBV;  // 64 or 128
  constexpr uint32_t kLatBytes = kBT * kBK * 2u;  // 16384 B
  constexpr uint32_t kWBytes = kBV * kBK * 2u;    // 8192 or 16384 B
  constexpr uint32_t kStageStride = kLatBytes + kWBytes;

  constexpr uint32_t kIdescKContig =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBV >> 3) << 17) | ((kBT >> 4) << 24);
  constexpr uint32_t kIdescVContig64 =
      (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((64u >> 3) << 17) | ((kBT >> 4) << 24);

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t t_base = blockIdx.x * kBT;
  const uint32_t v_base = blockIdx.y * kBV;
  const uint32_t h = blockIdx.z;
  const uint32_t num_tiles = div_ceil_u32(p.K, kBK);

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
    mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      pdl_wait();
      uint32_t stage = 0u;
      uint32_t empty_parity = 1u;
      const bool evict_lat = (gridDim.y == 1u);
      const bool evict_w = (gridDim.x == 1u);
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[stage], empty_parity);
        uint8_t* s_lat = pipe_base + stage * kStageStride;
        uint8_t* s_w = s_lat + kLatBytes;
        const int32_t k_coord = static_cast<int32_t>(iter * kBK);
        mbar_expect_tx_cta(&full_mbar[stage], kStageStride);

        if (evict_lat) {
          tma_3d_1cta_evict(
              s_lat, &tma_lat, k_coord, static_cast<int32_t>(t_base), static_cast<int32_t>(h), &full_mbar[stage]);
        } else {
          tma_3d_1cta(
              s_lat, &tma_lat, k_coord, static_cast<int32_t>(t_base), static_cast<int32_t>(h), &full_mbar[stage]);
        }

        if constexpr (kKContig) {
          if (evict_w) {
            tma_3d_1cta_evict(
                s_w, &tma_w, k_coord, static_cast<int32_t>(v_base), static_cast<int32_t>(h), &full_mbar[stage]);
          } else {
            tma_3d_1cta(
                s_w, &tma_w, k_coord, static_cast<int32_t>(v_base), static_cast<int32_t>(h), &full_mbar[stage]);
          }
        } else {
          if (evict_w) {
            tma_3d_1cta_evict(
                s_w, &tma_w, static_cast<int32_t>(v_base), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
            if constexpr (kBV == 128u) {
              tma_3d_1cta_evict(
                  s_w + 8192u, &tma_w, static_cast<int32_t>(v_base + 64u), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
            }
          } else {
            tma_3d_1cta(
                s_w, &tma_w, static_cast<int32_t>(v_base), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
            if constexpr (kBV == 128u) {
              tma_3d_1cta(
                  s_w + 8192u, &tma_w, static_cast<int32_t>(v_base + 64u), k_coord, static_cast<int32_t>(h), &full_mbar[stage]);
            }
          }
        }
        if (++stage == kStages) { stage = 0u; empty_parity ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t stage = 0u;
      uint32_t full_parity = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[stage], full_parity);
        const uint32_t s_lat_addr = to_shared(pipe_base + stage * kStageStride);
        const uint32_t s_w_addr = s_lat_addr + kLatBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          const uint32_t acc_flag = (iter == 0u && ks == 0u) ? 0u : 1u;
          const uint64_t a_desc = make_sw128_desc(s_lat_addr + ks * 32u);
          if constexpr (kKContig) {
            tc_umma_1cta<kIdescKContig>(
                tmem_base, a_desc, make_sw128_desc(s_w_addr + ks * 32u), acc_flag);
          } else {
            tc_umma_1cta<kIdescVContig64>(
                tmem_base, a_desc, make_sw128_desc(s_w_addr + ks * 2048u), acc_flag);
            if constexpr (kBV == 128u) {
              tc_umma_1cta<kIdescVContig64>(
                  tmem_base + 64u, a_desc, make_sw128_desc(s_w_addr + 8192u + ks * 2048u), acc_flag);
            }
          }
        }
        tc_commit_1cta(&empty_mbar[stage]);
        if (++stage == kStages) { stage = 0u; full_parity ^= 1u; }
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_cta(mma_done_mbar, 0u);
    tc_fence_after();
    pdl_launch_dependents();

    // Stage BF16 pre-gate outputs into pipe_base (128 x (kBV + 8) BF16 = 18/34 KiB, 1 barrier!)
    // Use kEpiStride = kBV + 16 when kBV==128 so rows are 32B-aligned for 256-bit SMEM/GMEM ops!
    constexpr uint32_t kEpiStrideAligned = (kBV == 128u) ? 144u : 72u;
    uint16_t* s_epi = reinterpret_cast<uint16_t*>(pipe_base);
    uint16_t* my_row = s_epi + tid * kEpiStrideAligned;
    {
      float r0[32], r1[32];
      tc_ld_32x32b_x32(tmem_base, r0);
      tc_ld_32x32b_x32(tmem_base + 32u, r1);
#pragma unroll
      for (uint32_t g = 0u; g < 4u; ++g) {
        *reinterpret_cast<uint4*>(my_row + g * 8u) = pack_8f32_to_bf16_u4(&r0[g * 8u]);
        *reinterpret_cast<uint4*>(my_row + 32u + g * 8u) = pack_8f32_to_bf16_u4(&r1[g * 8u]);
      }
    }
    if constexpr (kBV == 128u) {
      float r2[32], r3[32];
      tc_ld_32x32b_x32(tmem_base + 64u, r2);
      tc_ld_32x32b_x32(tmem_base + 96u, r3);
#pragma unroll
      for (uint32_t g = 0u; g < 4u; ++g) {
        *reinterpret_cast<uint4*>(my_row + 64u + g * 8u) = pack_8f32_to_bf16_u4(&r2[g * 8u]);
        *reinterpret_cast<uint4*>(my_row + 96u + g * 8u) = pack_8f32_to_bf16_u4(&r3[g * 8u]);
      }
    }
    bar_sync_epilogue();

    const __nv_bfloat16* gate_h =
        (p.gate != nullptr) ? (p.gate + static_cast<int64_t>(h) * p.gate_h_stride + v_base) : nullptr;
    __nv_bfloat16* out_h = p.out + static_cast<int64_t>(h) * p.out_h_stride + v_base;
    const bool full_v = (v_base + kBV <= p.V);
    const bool vec256_ok = (kBV == 128u) && full_v &&
        ((reinterpret_cast<uintptr_t>(out_h) & 31u) == 0u) &&
        ((p.out_t_stride & 15) == 0) &&
        (gate_h == nullptr ||
         (((reinterpret_cast<uintptr_t>(gate_h) & 31u) == 0u) && ((p.gate_t_stride & 15) == 0)));
    const bool vec128_ok = full_v &&
        ((reinterpret_cast<uintptr_t>(out_h) & 15u) == 0u) &&
        ((p.out_t_stride & 7) == 0) &&
        (gate_h == nullptr ||
         (((reinterpret_cast<uintptr_t>(gate_h) & 15u) == 0u) && ((p.gate_t_stride & 7) == 0)));

    if (vec256_ok) {
      // 128 threads -> 16 rows in parallel x 8 threads/row (8 x 32B = 256B = 2 full cache lines!)
      const uint32_t row_w = tid >> 3;         // 0..15
      const uint32_t v_col = (tid & 7u) * 16u; // 0, 16, ..., 112
      if (gate_h == nullptr) {
#pragma unroll
        for (uint32_t st = 0u; st < 8u; ++st) {
          const uint32_t r = row_w + st * 16u;
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            const U32x8 x16 = *reinterpret_cast<const U32x8*>(s_epi + r * kEpiStrideAligned + v_col);
            st256_cs(out_h + static_cast<int64_t>(tg) * p.out_t_stride + v_col, x16);
          }
        }
      } else {
        for (uint32_t base_st = 0u; base_st < 8u; base_st += 4u) {
          U32x8 gu[4];
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t tg = t_base + row_w + (base_st + c) * 16u;
            if (tg < p.T) {
              gu[c] = ld256_cs(gate_h + static_cast<int64_t>(tg) * p.gate_t_stride + v_col);
            }
          }
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t r = row_w + (base_st + c) * 16u;
            const uint32_t tg = t_base + r;
            if (tg < p.T) {
              const U32x8 x16 = *reinterpret_cast<const U32x8*>(s_epi + r * kEpiStrideAligned + v_col);
              st256_cs(
                  out_h + static_cast<int64_t>(tg) * p.out_t_stride + v_col,
                  apply_gate_bf16x16(x16, gu[c]));
            }
          }
        }
      }
    } else if (vec128_ok) {
      constexpr uint32_t kThrPerRow = kBV / 8u;
      constexpr uint32_t kRowsPerStep = 128u / kThrPerRow;
      constexpr uint32_t kTotalSteps = kBT / kRowsPerStep;
      const uint32_t row_w = tid / kThrPerRow;
      const uint32_t v_col = (tid & (kThrPerRow - 1u)) * 8u;

      if (gate_h == nullptr) {
#pragma unroll
        for (uint32_t st = 0u; st < kTotalSteps; ++st) {
          const uint32_t r = row_w + st * kRowsPerStep;
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            const uint4 x8 = *reinterpret_cast<const uint4*>(s_epi + r * kEpiStrideAligned + v_col);
            st128_cs(out_h + static_cast<int64_t>(tg) * p.out_t_stride + v_col, x8);
          }
        }
      } else {
        constexpr uint32_t kChunk = 4u;
        for (uint32_t base_st = 0u; base_st < kTotalSteps; base_st += kChunk) {
          uint4 gu[kChunk];
#pragma unroll
          for (uint32_t c = 0u; c < kChunk; ++c) {
            const uint32_t tg = t_base + row_w + (base_st + c) * kRowsPerStep;
            if (tg < p.T) {
              gu[c] = ld128_cs(gate_h + static_cast<int64_t>(tg) * p.gate_t_stride + v_col);
            }
          }
#pragma unroll
          for (uint32_t c = 0u; c < kChunk; ++c) {
            const uint32_t r = row_w + (base_st + c) * kRowsPerStep;
            const uint32_t tg = t_base + r;
            if (tg < p.T) {
              const uint4 x8 = *reinterpret_cast<const uint4*>(s_epi + r * kEpiStrideAligned + v_col);
              st128_cs(
                  out_h + static_cast<int64_t>(tg) * p.out_t_stride + v_col,
                  apply_gate_bf16x8(x8, gu[c]));
            }
          }
        }
      }
    } else {
      const uint32_t col = tid & (kBV - 1u);
      const uint32_t rw = tid / kBV;
      constexpr uint32_t kRowStrideT = 128u / kBV;
      if (v_base + col < p.V) {
        for (uint32_t r = rw; r < kBT; r += kRowStrideT) {
          const uint32_t tg = t_base + r;
          if (tg < p.T) {
            const __nv_bfloat16 x_bf = __ushort_as_bfloat16(s_epi[r * kEpiStrideAligned + col]);
            const __nv_bfloat16 y_bf = (gate_h != nullptr)
                ? eval_gate_bf16(x_bf, __ldg(gate_h + static_cast<int64_t>(tg) * p.gate_t_stride + col))
                : x_bf;
            out_h[static_cast<int64_t>(tg) * p.out_t_stride + col] = y_bf;
          }
        }
      }
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// PDL-Pipelined Vectorized Split-K Reduction + Fused Sigmoid Gate Epilogue
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void mla_value_gate_splitk_reduce_kernel(MlaValueGateParams p) {
  const uint64_t total_elems =
      static_cast<uint64_t>(p.T) * static_cast<uint64_t>(p.H) * static_cast<uint64_t>(p.V);
  const int64_t hv = static_cast<int64_t>(p.H) * static_cast<int64_t>(p.V);
  const bool out_contig =
      (p.T <= 1u || p.out_t_stride == hv) &&
      (p.H <= 1u || p.out_h_stride == static_cast<int64_t>(p.V)) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 7u) == 0u);
  const bool gate_contig =
      (p.gate == nullptr) ||
      ((p.T <= 1u || p.gate_t_stride == hv) &&
       (p.H <= 1u || p.gate_h_stride == static_cast<int64_t>(p.V)) &&
       ((reinterpret_cast<uintptr_t>(p.gate) & 7u) == 0u));
  const bool vec4_ok = ((p.V & 3u) == 0u) && out_contig && gate_contig;

  pdl_wait();

  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
  if (vec4_ok) {
    const uint64_t total_v4 = total_elems >> 2;
    const float4* ws4_base = reinterpret_cast<const float4*>(p.workspace);
    const uint2* gate_u2 = reinterpret_cast<const uint2*>(p.gate);
    uint2* out_u2 = reinterpret_cast<uint2*>(p.out);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v4;
         idx += stride) {
      float4 acc = ws4_base[idx];
      for (uint32_t s = 1u; s < p.split_k; ++s) {
        const float4 v = ws4_base[static_cast<uint64_t>(s) * total_v4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      uint2 packed;
      packed.x = pack_bf16x2(__float2bfloat16_rn(acc.x), __float2bfloat16_rn(acc.y));
      packed.y = pack_bf16x2(__float2bfloat16_rn(acc.z), __float2bfloat16_rn(acc.w));
      if (p.gate != nullptr) {
        const uint2 gv = __ldg(gate_u2 + idx);
        packed.x = apply_gate_bf16x2(packed.x, gv.x);
        packed.y = apply_gate_bf16x2(packed.y, gv.y);
      }
      out_u2[idx] = packed;
    }
  } else {
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += stride) {
      float acc = p.workspace[idx];
      for (uint32_t s = 1u; s < p.split_k; ++s) {
        acc += p.workspace[static_cast<uint64_t>(s) * total_elems + idx];
      }
      const uint64_t th = idx / p.V;
      const uint32_t v = static_cast<uint32_t>(idx - th * p.V);
      const uint32_t t = static_cast<uint32_t>(th / p.H);
      const uint32_t h = static_cast<uint32_t>(th - static_cast<uint64_t>(t) * p.H);
      const int64_t out_off =
          static_cast<int64_t>(t) * p.out_t_stride + static_cast<int64_t>(h) * p.out_h_stride + v;
      const __nv_bfloat16* gate_ptr = (p.gate != nullptr)
          ? (p.gate + static_cast<int64_t>(t) * p.gate_t_stride +
             static_cast<int64_t>(h) * p.gate_h_stride + v)
          : nullptr;
      p.out[out_off] = eval_mla_gate_scalar(acc, gate_ptr);
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// General Unaligned / Non-Div-8 Fallback Kernel (arbitrary K > 0, V > 0, strides)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void mla_value_gate_generic_kernel(MlaValueGateParams p) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x;
  const uint32_t v = blockIdx.y * 4u + wid;
  const uint32_t h = blockIdx.z;

  pdl_wait();

  if (v >= p.V) {
    pdl_launch_dependents();
    return;
  }

  const __nv_bfloat16* latent_row =
      p.latent + static_cast<int64_t>(t) * p.latent_t_stride +
      static_cast<int64_t>(h) * p.latent_h_stride;
  const __nv_bfloat16* w_hv =
      p.w_uv + static_cast<int64_t>(h) * p.w_head_stride +
      static_cast<int64_t>(v) * p.w_v_stride;

  float acc = 0.0f;
  for (uint32_t k = lane; k < p.K; k += 32u) {
    const float lv = __bfloat162float(__ldg(latent_row + k));
    const float wv = __bfloat162float(__ldg(w_hv + static_cast<int64_t>(k) * p.w_k_stride));
    acc = fmaf(lv, wv, acc);
  }
  const float total = warp_sum_f32(acc);

  pdl_launch_dependents();

  if (lane == 0u) {
    const int64_t out_off = static_cast<int64_t>(t) * p.out_t_stride +
                            static_cast<int64_t>(h) * p.out_h_stride + v;
    const __nv_bfloat16* gate_ptr = (p.gate != nullptr)
        ? (p.gate + static_cast<int64_t>(t) * p.gate_t_stride +
           static_cast<int64_t>(h) * p.gate_h_stride + v)
        : nullptr;
    p.out[out_off] = eval_mla_gate_scalar(total, gate_ptr);
  }
}

// ---------------------------------------------------------------------------
// Host Helpers: 3D TMA Encoding, SMEM Opt-In, Pure Geometric Dispatch
// ---------------------------------------------------------------------------

inline PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = []() {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status));
    TVM_FFI_ICHECK(status == cudaDriverEntryPointSuccess && ptr != nullptr);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

inline CUtensorMap make_bf16_tma_3d(
    const void* gmem_ptr,
    uint32_t d0,
    uint32_t d1,
    uint32_t d2,
    int64_t stride1_elems,
    int64_t stride2_elems,
    uint32_t box0,
    uint32_t box1) {
  CUtensorMap tm{};
  const cuuint64_t gdims[3] = {
      static_cast<cuuint64_t>(d0),
      static_cast<cuuint64_t>(d1),
      static_cast<cuuint64_t>(d2),
  };
  const uint64_t min_stride_bytes = static_cast<uint64_t>((d0 + 7u) & ~7u) * 2ull;
  const cuuint64_t gstrides[2] = {
      (d1 > 1u) ? (static_cast<uint64_t>(stride1_elems) * 2ull) : min_stride_bytes,
      (d2 > 1u) ? (static_cast<uint64_t>(stride2_elems) * 2ull) : min_stride_bytes,
  };
  const cuuint32_t box[3] = {box0, box1, 1u};
  const cuuint32_t estrides[3] = {1u, 1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3u,
      const_cast<void*>(gmem_ptr),
      gdims,
      gstrides,
      box,
      estrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  return tm;
}

inline uint32_t get_sm_count_cached(int dev_id) {
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    const int cached = g_sm_count_cache[dev_id].load(std::memory_order_acquire);
    if (cached > 0) return static_cast<uint32_t>(cached);
    int sm = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
    g_sm_count_cache[dev_id].store(sm, std::memory_order_release);
    return static_cast<uint32_t>(sm);
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm);
}

template <uint32_t kBit, typename KernelFn>
inline void ensure_dynamic_smem(int dev_id, KernelFn kernel_fn, size_t smem_bytes) {
  const uint64_t bit = 1ull << kBit;
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    if ((g_smem_configured_mask[dev_id].load(std::memory_order_acquire) & bit) != 0ull) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    g_smem_configured_mask[dev_id].fetch_or(bit, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
}

template <uint32_t kBT, uint32_t kStages, bool kKContig, bool kSplitK, uint32_t kSmemBit>
inline void launch_tc_64v(
    int dev_id,
    dim3 grid,
    const CUtensorMap& tma_w,
    const CUtensorMap& tma_lat,
    const MlaValueGateParams& p,
    cudaStream_t stream) {
  constexpr size_t kSmemBytes = smem_tc_64v<kBT, kStages>();
  auto kfn = mla_value_gate_tc_64v_kernel<kBT, kStages, kKContig, kSplitK>;
  ensure_dynamic_smem<kSmemBit>(dev_id, kfn, kSmemBytes);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w, tma_lat, p));
}

template <uint32_t kBV, uint32_t kStages, bool kKContig, uint32_t kSmemBit>
inline void launch_tc_128t(
    int dev_id,
    dim3 grid,
    const CUtensorMap& tma_lat,
    const CUtensorMap& tma_w,
    const MlaValueGateParams& p,
    cudaStream_t stream) {
  constexpr size_t kSmemBytes = smem_tc_128t<kBV, kStages>();
  auto kfn = mla_value_gate_tc_128t_kernel<kBV, kStages, kKContig>;
  ensure_dynamic_smem<kSmemBit>(dev_id, kfn, kSmemBytes);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_lat, tma_w, p));
}

// Pure geometric Split-K factor matching Python `mla_value_gate_split_k`.
inline uint32_t compute_split_k(uint32_t T, uint32_t H, uint32_t K, uint32_t V, uint32_t sm_count) {
  const uint32_t num_k_tiles = div_ceil_u32(K, kBK);
  if (num_k_tiles < 2u || sm_count == 0u) return 1u;
  const uint64_t base_grid =
      static_cast<uint64_t>(div_ceil_u32(T, 16u)) *
      static_cast<uint64_t>(div_ceil_u32(V, 64u)) *
      static_cast<uint64_t>(H);
  if (base_grid >= static_cast<uint64_t>(sm_count)) return 1u;
  const uint32_t bg32 = static_cast<uint32_t>(base_grid);
  const uint32_t target = div_ceil_u32(sm_count, bg32);
  const uint32_t sk = target < 2u ? 2u : target;
  return min_u32(kMaxSplitK, min_u32(num_k_tiles, sk));
}

void RunMlaValueGate(
    tvm::ffi::TensorView latent_out,
    tvm::ffi::TensorView w_uv,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace,
    int32_t w_uv_transposed,
    int32_t has_gate) {
  TVM_FFI_ICHECK_EQ(latent_out.device().device_type, kDLCUDA);
  const int dev_id = latent_out.device().device_id;
  TVM_FFI_ICHECK_EQ(w_uv.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(w_uv.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(workspace.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(workspace.device().device_id, dev_id);
  TVM_FFI_ICHECK(is_fp32(workspace) && workspace.IsContiguous());

  TVM_FFI_ICHECK(is_bf16(latent_out) && is_bf16(w_uv) && is_bf16(out));
  TVM_FFI_ICHECK_EQ(latent_out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w_uv.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);

  const int64_t T64 = latent_out.size(0);
  const int64_t H64 = latent_out.size(1);
  const int64_t K64 = latent_out.size(2);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GT(H64, 0);
  TVM_FFI_ICHECK_GT(K64, 0);
  TVM_FFI_ICHECK_LE(T64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_LE(H64, static_cast<int64_t>(kGridMaxYZ));
  TVM_FFI_ICHECK_LE(K64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_EQ(latent_out.stride(2), 1);

  TVM_FFI_ICHECK_EQ(w_uv.size(0), H64);
  int64_t V64 = 0;
  int64_t w_k_stride = 0;
  int64_t w_v_stride = 0;
  if (w_uv_transposed == 0) {
    TVM_FFI_ICHECK_EQ(w_uv.size(1), K64);
    V64 = w_uv.size(2);
    w_k_stride = w_uv.stride(1);
    w_v_stride = w_uv.stride(2);
  } else {
    V64 = w_uv.size(1);
    TVM_FFI_ICHECK_EQ(w_uv.size(2), K64);
    w_v_stride = w_uv.stride(1);
    w_k_stride = w_uv.stride(2);
  }
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK(w_k_stride == 1 || w_v_stride == 1);

  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), V64);
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  int64_t gate_t_stride = 0;
  int64_t gate_h_stride = 0;
  if (has_gate != 0) {
    TVM_FFI_ICHECK_EQ(gate.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(gate.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(gate));
    if (gate.ndim() == 3) {
      TVM_FFI_ICHECK_EQ(gate.size(0), T64);
      TVM_FFI_ICHECK_EQ(gate.size(1), H64);
      TVM_FFI_ICHECK_EQ(gate.size(2), V64);
      TVM_FFI_ICHECK_EQ(gate.stride(2), 1);
      gate_t_stride = gate.stride(0);
      gate_h_stride = gate.stride(1);
    } else {
      TVM_FFI_ICHECK_EQ(gate.ndim(), 2);
      TVM_FFI_ICHECK_EQ(gate.size(0), T64);
      TVM_FFI_ICHECK_EQ(gate.size(1), H64 * V64);
      TVM_FFI_ICHECK_EQ(gate.stride(1), 1);
      gate_t_stride = gate.stride(0);
      gate_h_stride = V64;
    }
  }

  if (T64 == 0) {
    return;
  }

  MlaValueGateParams p{};
  p.latent = static_cast<const __nv_bfloat16*>(latent_out.data_ptr());
  p.w_uv = static_cast<const __nv_bfloat16*>(w_uv.data_ptr());
  p.gate = (has_gate != 0) ? static_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.workspace = static_cast<float*>(workspace.data_ptr());
  p.latent_t_stride = latent_out.stride(0);
  p.latent_h_stride = latent_out.stride(1);
  p.w_head_stride = w_uv.stride(0);
  p.w_k_stride = w_k_stride;
  p.w_v_stride = w_v_stride;
  p.gate_t_stride = gate_t_stride;
  p.gate_h_stride = gate_h_stride;
  p.out_t_stride = out.stride(0);
  p.out_h_stride = out.stride(1);
  p.T = static_cast<uint32_t>(T64);
  p.H = static_cast<uint32_t>(H64);
  p.K = static_cast<uint32_t>(K64);
  p.V = static_cast<uint32_t>(V64);
  p.split_k = 1u;

  const bool k_contig = (w_k_stride == 1);
  const bool latent_tma_ok =
      ((reinterpret_cast<uintptr_t>(p.latent) & 15u) == 0u) &&
      (p.T <= 1u || (p.latent_t_stride > 0 && (static_cast<uint64_t>(p.latent_t_stride) & 7ull) == 0ull)) &&
      (p.H <= 1u || (p.latent_h_stride > 0 && (static_cast<uint64_t>(p.latent_h_stride) & 7ull) == 0ull)) &&
      ((p.K & 7u) == 0u);
  const bool w_kcontig_tma_ok =
      k_contig &&
      ((reinterpret_cast<uintptr_t>(p.w_uv) & 15u) == 0u) &&
      (p.H <= 1u || (p.w_head_stride > 0 && (static_cast<uint64_t>(p.w_head_stride) & 7ull) == 0ull)) &&
      (p.V <= 1u || (p.w_v_stride > 0 && (static_cast<uint64_t>(p.w_v_stride) & 7ull) == 0ull)) &&
      ((p.K & 7u) == 0u);
  const bool w_vcontig_tma_ok =
      (!k_contig) &&
      ((reinterpret_cast<uintptr_t>(p.w_uv) & 15u) == 0u) &&
      (p.H <= 1u || (p.w_head_stride > 0 && (static_cast<uint64_t>(p.w_head_stride) & 7ull) == 0ull)) &&
      (p.K <= 1u || (p.w_k_stride > 0 && (static_cast<uint64_t>(p.w_k_stride) & 7ull) == 0ull)) &&
      ((p.V & 7u) == 0u);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  // Unified 5th-gen tcgen05.mma + 3D TMA path for ALL T >= 1 (16B-aligned fast path)
  if (latent_tma_ok && (w_kcontig_tma_ok || w_vcontig_tma_ok)) {
    const uint64_t sm64 = static_cast<uint64_t>(sm_count);

    // 1. Large T (> 64) & V > 64: 128_T x 128_V (3 stages, 98 KiB -> 2 CTAs/SM)
    const uint32_t gt128 = div_ceil_u32(p.T, 128u);
    const uint32_t gv128 = div_ceil_u32(p.V, 128u);
    if (p.T > 64u && p.V > 64u && gv128 <= kGridMaxYZ &&
        static_cast<uint64_t>(gt128) * gv128 * p.H >= sm64) {
      const CUtensorMap tma_lat = make_bf16_tma_3d(
          p.latent, p.K, p.T, p.H, p.latent_t_stride, p.latent_h_stride, kBK, 128u);
      const dim3 grid(gt128, gv128, p.H);
      if (k_contig) {
        const CUtensorMap tma_w = make_bf16_tma_3d(
            p.w_uv, p.K, p.V, p.H, p.w_v_stride, p.w_head_stride, kBK, 128u);
        launch_tc_128t<128u, 3u, true, 0u>(dev_id, grid, tma_lat, tma_w, p, stream);
      } else {
        const CUtensorMap tma_w = make_bf16_tma_3d(
            p.w_uv, p.V, p.K, p.H, p.w_k_stride, p.w_head_stride, 64u, kBK);
        launch_tc_128t<128u, 3u, false, 1u>(dev_id, grid, tma_lat, tma_w, p, stream);
      }
      return;
    }

    // 2. Large T (> 64): 128_T x 64_V (4 stages, 98 KiB -> 2 CTAs/SM)
    const uint32_t gv64 = div_ceil_u32(p.V, 64u);
    if (p.T > 64u && gv64 <= kGridMaxYZ &&
        static_cast<uint64_t>(gt128) * gv64 * p.H >= sm64) {
      const CUtensorMap tma_lat = make_bf16_tma_3d(
          p.latent, p.K, p.T, p.H, p.latent_t_stride, p.latent_h_stride, kBK, 128u);
      const dim3 grid(gt128, gv64, p.H);
      if (k_contig) {
        const CUtensorMap tma_w = make_bf16_tma_3d(
            p.w_uv, p.K, p.V, p.H, p.w_v_stride, p.w_head_stride, kBK, 64u);
        launch_tc_128t<64u, 4u, true, 2u>(dev_id, grid, tma_lat, tma_w, p, stream);
      } else {
        const CUtensorMap tma_w = make_bf16_tma_3d(
            p.w_uv, p.V, p.K, p.H, p.w_k_stride, p.w_head_stride, 64u, kBK);
        launch_tc_128t<64u, 4u, false, 3u>(dev_id, grid, tma_lat, tma_w, p, stream);
      }
      return;
    }

    if (gv64 <= kGridMaxYZ) {
      const CUtensorMap tma_w = k_contig
          ? make_bf16_tma_3d(p.w_uv, p.K, p.V, p.H, p.w_v_stride, p.w_head_stride, kBK, 64u)
          : make_bf16_tma_3d(p.w_uv, p.V, p.K, p.H, p.w_k_stride, p.w_head_stride, 64u, kBK);

      // 3. Medium T (> 32): 64_V x 64_T (6 stages, 98 KiB -> 2 CTAs/SM)
      const uint32_t gt64 = div_ceil_u32(p.T, 64u);
      if (p.T > 32u && static_cast<uint64_t>(gt64) * gv64 * p.H >= sm64) {
        const CUtensorMap tma_lat = make_bf16_tma_3d(
            p.latent, p.K, p.T, p.H, p.latent_t_stride, p.latent_h_stride, kBK, 64u);
        const dim3 grid(gt64, gv64, p.H);
        if (k_contig) {
          launch_tc_64v<64u, 6u, true, false, 4u>(dev_id, grid, tma_w, tma_lat, p, stream);
        } else {
          launch_tc_64v<64u, 6u, false, false, 5u>(dev_id, grid, tma_w, tma_lat, p, stream);
        }
        return;
      }

      // 4. Medium-Small T (> 16): 64_V x 32_T (6 stages, 74 KiB -> 2-3 CTAs/SM)
      const uint32_t gt32 = div_ceil_u32(p.T, 32u);
      if (p.T > 16u && static_cast<uint64_t>(gt32) * gv64 * p.H >= sm64) {
        const CUtensorMap tma_lat = make_bf16_tma_3d(
            p.latent, p.K, p.T, p.H, p.latent_t_stride, p.latent_h_stride, kBK, 32u);
        const dim3 grid(gt32, gv64, p.H);
        if (k_contig) {
          launch_tc_64v<32u, 6u, true, false, 6u>(dev_id, grid, tma_w, tma_lat, p, stream);
        } else {
          launch_tc_64v<32u, 6u, false, false, 7u>(dev_id, grid, tma_w, tma_lat, p, stream);
        }
        return;
      }

      // 5. General / Small-T: 64_V x 16_T (8 stages, 82 KiB -> 2 CTAs/SM)
      //    + optional Split-K ONLY if grid < sm_count!
      const uint32_t gt16 = div_ceil_u32(p.T, 16u);
      const CUtensorMap tma_lat = make_bf16_tma_3d(
          p.latent, p.K, p.T, p.H, p.latent_t_stride, p.latent_h_stride, kBK, 16u);
      const uint32_t sk = compute_split_k(p.T, p.H, p.K, p.V, sm_count);
      if (sk > 1u) {
        const uint64_t need_elems =
            static_cast<uint64_t>(sk) * static_cast<uint64_t>(p.T) * p.H * p.V;
        TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.numel()), need_elems);
        p.split_k = sk;
        const dim3 grid(gt16 * sk, gv64, p.H);
        if (k_contig) {
          launch_tc_64v<16u, 8u, true, true, 8u>(dev_id, grid, tma_w, tma_lat, p, stream);
        } else {
          launch_tc_64v<16u, 8u, false, true, 9u>(dev_id, grid, tma_w, tma_lat, p, stream);
        }

        const uint64_t total_elems =
            static_cast<uint64_t>(p.T) * static_cast<uint64_t>(p.H) * static_cast<uint64_t>(p.V);
        const uint64_t work_items = ((p.V & 3u) == 0u) ? (total_elems >> 2) : total_elems;
        const uint32_t rblocks =
            min_u32(static_cast<uint32_t>((work_items + 255ull) / 256ull), 4u * sm_count);
        launch_pdl(
            mla_value_gate_splitk_reduce_kernel,
            dim3(rblocks > 0u ? rblocks : 1u, 1u, 1u),
            dim3(256u),
            p,
            stream);
        return;
      }

      const dim3 grid(gt16, gv64, p.H);
      if (k_contig) {
        launch_tc_64v<16u, 8u, true, false, 10u>(dev_id, grid, tma_w, tma_lat, p, stream);
      } else {
        launch_tc_64v<16u, 8u, false, false, 11u>(dev_id, grid, tma_w, tma_lat, p, stream);
      }
      return;
    }
  }

  // Generic alignment-free fallback (supports any K > 0, V > 0, unaligned strides)
  const uint32_t grid_v = div_ceil_u32(p.V, 4u);
  TVM_FFI_ICHECK_LE(grid_v, kGridMaxYZ);
  launch_pdl(mla_value_gate_generic_kernel, dim3(p.T, grid_v, p.H), dim3(128u), p, stream);
}

#else
#error "Invalid LAOYAO_MLA_QV_OP"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_MLA_QV_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMlaQConcatQuant);
#elif LAOYAO_MLA_QV_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMlaValueGate);
#endif
