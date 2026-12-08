// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `merge_attn_states`
// (Numerically Stable Online-Softmax LSE Combine):
//
// Compile-time precision specialization:
//   - LAOYAO_MERGE_ATTN_FP32 == 0 : bfloat16 output states (256-bit v8 / 128-bit v4, D % 8 == 0)
//   - LAOYAO_MERGE_ATTN_FP32 == 1 : float32  output states (256-bit v8 / 128-bit v4, D % 4 == 0)
//
// Exact semantics matching vLLM `merge_attn_states.cu` (plus strict zeroing on all-non-finite LSE):
//   - Non-finite LSE (-inf, +inf, NaN) denotes an empty/invalid attention state:
//       * !isfinite(p_lse) && !isfinite(s_lse) -> out = 0, out_lse = -inf
//       * !isfinite(p_lse) &&  isfinite(s_lse) -> out = suffix_output, out_lse = s_lse (zero NaN leak!)
//       *  isfinite(p_lse) && !isfinite(s_lse) -> out = prefix_output, out_lse = p_lse (zero NaN leak!)
//       *  isfinite(p_lse) &&  isfinite(s_lse) ->
//            max_lse = max(p_lse, s_lse)
//            p_w = exp(p_lse - max_lse), s_w = exp(s_lse - max_lse)
//            denom = p_w + s_w
//            out = (p_w * prefix_output + s_w * suffix_output) / denom
//            out_lse = max_lse + log(denom)
//
// Architecture:
//   - 1 warp (32 lanes) per (t, h), adaptive 1 warp/CTA (small T*H <= 256 for max SM spread) or
//     4 warps/CTA (large T*H), division-free 2D grid fast path, SM100/SM103 256-bit streaming
//     `ld.global.cs.L2::256B.v8.u32` / `st.global.cs.v8.u32` (with 128-bit path for general alignment),
//     packed `mul.rn.f32x2` / `fma.rn.f32x2`, PDL enabled.
//   - 100% race-free for in-place `out == prefix_output` (or `suffix_output`) and
//     `out_lse == prefix_lse` (or `suffix_lse`).
//   - 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI stream lookup, CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_MERGE_ATTN_FP32
#error "LAOYAO_MERGE_ATTN_FP32 must be defined (0 for bf16, 1 for fp32)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsFp32 = (LAOYAO_MERGE_ATTN_FP32 != 0);
using ScalarT = std::conditional_t<kIsFp32, float, __nv_bfloat16>;
constexpr uint32_t kPack16Elems = kIsFp32 ? 4u : 8u;   // 16 bytes per thread
constexpr uint32_t kPack32Elems = kIsFp32 ? 8u : 16u;  // 32 bytes per thread

struct alignas(32) u32x8 {
  uint32_t v[8];
};

struct MergeAttnParams {
  const ScalarT* prefix_out;
  const float* prefix_lse;
  const ScalarT* suffix_out;
  const float* suffix_lse;
  ScalarT* out;
  float* out_lse;  // nullptr when return_lse == 0

  int64_t p_out_tok_stride;
  int64_t p_out_head_stride;
  int64_t s_out_tok_stride;
  int64_t s_out_head_stride;
  int64_t o_out_tok_stride;
  int64_t o_out_head_stride;

  int64_t p_lse_tok_stride;
  int64_t p_lse_head_stride;
  int64_t s_lse_tok_stride;
  int64_t s_lse_head_stride;
  int64_t o_lse_tok_stride;
  int64_t o_lse_head_stride;

  int64_t total_items;  // T * H
  uint32_t H;
  uint32_t num_packs;   // D / kPack16Elems (or D / kPack32Elems when kVec32)
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Helpers
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 r;
  asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void st_cs_v4(void* ptr, uint4 r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               ::"l"(ptr), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = r;
#endif
}

__device__ __forceinline__ u32x8 ld_cs_v8(const void* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.cs.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr));
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = ld_cs_v4(p4);
  const uint4 b = ld_cs_v4(p4 + 1);
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
  r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
  return r;
}

__device__ __forceinline__ void st_cs_v8(void* ptr, const u32x8& r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               ::"l"(ptr),
                 "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
                 "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
               : "memory");
#else
  uint4* p4 = reinterpret_cast<uint4*>(ptr);
  st_cs_v4(p4, make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]));
  st_cs_v4(p4 + 1, make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]));
#endif
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  return d;
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

#if LAOYAO_MERGE_ATTN_FP32 == 0
__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float lo, hi;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(lo), "=f"(hi) : "r"(w));
  return make_float2(lo, hi);
#else
  (void)w;
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
#else
  (void)lo;
  (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t merge_bf16x2(uint32_t pw, uint32_t sw, float2 ps2, float2 ss2) {
  const float2 pf = unpack_bf16x2(pw);
  const float2 sf = unpack_bf16x2(sw);
  const float2 merged = fma_f32x2(pf, ps2, mul_f32x2(sf, ss2));
  return pack_bf16x2(merged.x, merged.y);
}
#endif

__device__ __forceinline__ uint4 merge_pack16(uint4 pv, uint4 sv, float2 ps2, float2 ss2) {
#if LAOYAO_MERGE_ATTN_FP32 == 0
  return make_uint4(
      merge_bf16x2(pv.x, sv.x, ps2, ss2),
      merge_bf16x2(pv.y, sv.y, ps2, ss2),
      merge_bf16x2(pv.z, sv.z, ps2, ss2),
      merge_bf16x2(pv.w, sv.w, ps2, ss2));
#else
  const float2 p0 = make_float2(__uint_as_float(pv.x), __uint_as_float(pv.y));
  const float2 p1 = make_float2(__uint_as_float(pv.z), __uint_as_float(pv.w));
  const float2 s0 = make_float2(__uint_as_float(sv.x), __uint_as_float(sv.y));
  const float2 s1 = make_float2(__uint_as_float(sv.z), __uint_as_float(sv.w));
  const float2 lo = fma_f32x2(p0, ps2, mul_f32x2(s0, ss2));
  const float2 hi = fma_f32x2(p1, ps2, mul_f32x2(s1, ss2));
  return make_uint4(
      __float_as_uint(lo.x), __float_as_uint(lo.y),
      __float_as_uint(hi.x), __float_as_uint(hi.y));
#endif
}

__device__ __forceinline__ u32x8 merge_pack32(const u32x8& pv, const u32x8& sv, float2 ps2, float2 ss2) {
  u32x8 ov;
#if LAOYAO_MERGE_ATTN_FP32 == 0
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    ov.v[i] = merge_bf16x2(pv.v[i], sv.v[i], ps2, ss2);
  }
#else
#pragma unroll
  for (uint32_t i = 0u; i < 8u; i += 2u) {
    const float2 p = make_float2(__uint_as_float(pv.v[i]), __uint_as_float(pv.v[i + 1u]));
    const float2 s = make_float2(__uint_as_float(sv.v[i]), __uint_as_float(sv.v[i + 1u]));
    const float2 m = fma_f32x2(p, ps2, mul_f32x2(s, ss2));
    ov.v[i] = __float_as_uint(m.x);
    ov.v[i + 1u] = __float_as_uint(m.y);
  }
#endif
  return ov;
}

// ---------------------------------------------------------------------------
// Merge Attention States Kernel (1 warp / (t, h), 256-bit / 128-bit streaming)
// ---------------------------------------------------------------------------

template <uint32_t kWarpsPerCta, bool kVec32, bool kGrid2D>
__global__ __launch_bounds__(kWarpsPerCta * 32u, 4) void merge_attn_states_kernel(
    MergeAttnParams p) {
  const uint32_t warp_id = (kWarpsPerCta == 1u) ? 0u : (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;

  pdl_wait();

  int64_t t, h;
  if constexpr (kGrid2D) {
    t = static_cast<int64_t>(blockIdx.y);
    h = static_cast<int64_t>(blockIdx.x * kWarpsPerCta + warp_id);
  } else {
    const int64_t item = int64_t(blockIdx.x) * int64_t(kWarpsPerCta) + int64_t(warp_id);
    if (item >= p.total_items) {
      pdl_launch_dependents();
      return;
    }
    if (p.total_items <= int64_t(0xFFFFFFFFLL)) {
      const uint32_t uitem = static_cast<uint32_t>(item);
      const uint32_t ut = uitem / p.H;
      t = static_cast<int64_t>(ut);
      h = static_cast<int64_t>(uitem - ut * p.H);
    } else {
      const int64_t h_i64 = static_cast<int64_t>(p.H);
      t = item / h_i64;
      h = item - t * h_i64;
    }
  }

  // Lane 0 loads LSEs once and broadcasts across warp (race-free for in-place out_lse)
  float p_lse = 0.0f;
  float s_lse = 0.0f;
  if (lane == 0u) {
    p_lse = p.prefix_lse[t * p.p_lse_tok_stride + h * p.p_lse_head_stride];
    s_lse = p.suffix_lse[t * p.s_lse_tok_stride + h * p.s_lse_head_stride];
  }
  p_lse = __shfl_sync(0xFFFFFFFFu, p_lse, 0);
  s_lse = __shfl_sync(0xFFFFFFFFu, s_lse, 0);

  const ScalarT* p_row = p.prefix_out + t * p.p_out_tok_stride + h * p.p_out_head_stride;
  const ScalarT* s_row = p.suffix_out + t * p.s_out_tok_stride + h * p.s_out_head_stride;
  ScalarT* o_row = p.out + t * p.o_out_tok_stride + h * p.o_out_head_stride;

  const bool p_valid = isfinite(p_lse);
  const bool s_valid = isfinite(s_lse);
  const uint32_t num_packs = p.num_packs;

  if (!p_valid && !s_valid) {
    if constexpr (kVec32) {
      const u32x8 z{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
      for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
        st_cs_v8(reinterpret_cast<u32x8*>(o_row) + pk, z);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
        st_cs_v4(reinterpret_cast<uint4*>(o_row) + pk, z);
      }
    }
    if (lane == 0u && p.out_lse != nullptr) {
      p.out_lse[t * p.o_lse_tok_stride + h * p.o_lse_head_stride] = -INFINITY;
    }
    pdl_launch_dependents();
    return;
  }

  if (!p_valid) {
    if (o_row != s_row) {
      if constexpr (kVec32) {
        for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
          st_cs_v8(reinterpret_cast<u32x8*>(o_row) + pk, ld_cs_v8(reinterpret_cast<const u32x8*>(s_row) + pk));
        }
      } else {
        for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
          st_cs_v4(reinterpret_cast<uint4*>(o_row) + pk, ld_cs_v4(reinterpret_cast<const uint4*>(s_row) + pk));
        }
      }
    }
    if (lane == 0u && p.out_lse != nullptr) {
      p.out_lse[t * p.o_lse_tok_stride + h * p.o_lse_head_stride] = s_lse;
    }
    pdl_launch_dependents();
    return;
  }

  if (!s_valid) {
    if (o_row != p_row) {
      if constexpr (kVec32) {
        for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
          st_cs_v8(reinterpret_cast<u32x8*>(o_row) + pk, ld_cs_v8(reinterpret_cast<const u32x8*>(p_row) + pk));
        }
      } else {
        for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
          st_cs_v4(reinterpret_cast<uint4*>(o_row) + pk, ld_cs_v4(reinterpret_cast<const uint4*>(p_row) + pk));
        }
      }
    }
    if (lane == 0u && p.out_lse != nullptr) {
      p.out_lse[t * p.o_lse_tok_stride + h * p.o_lse_head_stride] = p_lse;
    }
    pdl_launch_dependents();
    return;
  }

  // Both LSEs finite: numerically stable online-softmax merge
  const float max_lse = fmaxf(p_lse, s_lse);
  const float p_w = expf(p_lse - max_lse);
  const float s_w = expf(s_lse - max_lse);
  const float denom = p_w + s_w;
  const float inv_denom = 1.0f / denom;
  const float p_scale = p_w * inv_denom;
  const float s_scale = s_w * inv_denom;
  const float2 ps2 = make_float2(p_scale, p_scale);
  const float2 ss2 = make_float2(s_scale, s_scale);

  if constexpr (kVec32) {
    const u32x8* p32 = reinterpret_cast<const u32x8*>(p_row);
    const u32x8* s32 = reinterpret_cast<const u32x8*>(s_row);
    u32x8* o32 = reinterpret_cast<u32x8*>(o_row);
    if (num_packs == 32u) {
      // Exact 1-shot fast path (e.g. BF16 D=512: 32 lanes x 32B = 1024B!)
      const u32x8 pv = ld_cs_v8(p32 + lane);
      const u32x8 sv = ld_cs_v8(s32 + lane);
      st_cs_v8(o32 + lane, merge_pack32(pv, sv, ps2, ss2));
    } else if (num_packs == 64u) {
      // Exact 2-shot pipelined ILP fast path (e.g. FP32 D=512: 64 x 32B = 2048B!)
      const u32x8 pv0 = ld_cs_v8(p32 + lane);
      const u32x8 sv0 = ld_cs_v8(s32 + lane);
      const u32x8 pv1 = ld_cs_v8(p32 + lane + 32u);
      const u32x8 sv1 = ld_cs_v8(s32 + lane + 32u);
      st_cs_v8(o32 + lane, merge_pack32(pv0, sv0, ps2, ss2));
      st_cs_v8(o32 + lane + 32u, merge_pack32(pv1, sv1, ps2, ss2));
    } else {
      for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
        const u32x8 pv = ld_cs_v8(p32 + pk);
        const u32x8 sv = ld_cs_v8(s32 + pk);
        st_cs_v8(o32 + pk, merge_pack32(pv, sv, ps2, ss2));
      }
    }
  } else {
    const uint4* p16 = reinterpret_cast<const uint4*>(p_row);
    const uint4* s16 = reinterpret_cast<const uint4*>(s_row);
    uint4* o16 = reinterpret_cast<uint4*>(o_row);
    for (uint32_t pk = lane; pk < num_packs; pk += 32u) {
      const uint4 pv = ld_cs_v4(p16 + pk);
      const uint4 sv = ld_cs_v4(s16 + pk);
      st_cs_v4(o16 + pk, merge_pack16(pv, sv, ps2, ss2));
    }
  }

  if (lane == 0u && p.out_lse != nullptr) {
    p.out_lse[t * p.o_lse_tok_stride + h * p.o_lse_head_stride] = max_lse + logf(denom);
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

#if LAOYAO_MERGE_ATTN_FP32 == 0
inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}
#endif

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

template <uint32_t kWarpsPerCta, bool kVec32>
inline void launch_merge(const MergeAttnParams& params, int64_t T64, int64_t H64, cudaStream_t stream) {
  const bool use_2d = (T64 <= 65535LL) && ((H64 % int64_t(kWarpsPerCta)) == 0LL);

  cudaLaunchConfig_t cfg{};
  cfg.blockDim = dim3(kWarpsPerCta * 32u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (use_2d) {
    cfg.gridDim = dim3(static_cast<uint32_t>(H64 / int64_t(kWarpsPerCta)), static_cast<uint32_t>(T64), 1u);
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, merge_attn_states_kernel<kWarpsPerCta, kVec32, true>, params));
  } else {
    const int64_t grid_x64 =
        (params.total_items + int64_t(kWarpsPerCta) - 1LL) / int64_t(kWarpsPerCta);
    TVM_FFI_ICHECK_LE(grid_x64, int64_t(0x7FFFFFFFLL));
    cfg.gridDim = dim3(static_cast<uint32_t>(grid_x64), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, merge_attn_states_kernel<kWarpsPerCta, kVec32, false>, params));
  }
}

void RunMergeAttnStates(
    tvm::ffi::TensorView prefix_output,
    tvm::ffi::TensorView prefix_lse,
    tvm::ffi::TensorView suffix_output,
    tvm::ffi::TensorView suffix_lse,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    int32_t has_out_lse) {
  TVM_FFI_ICHECK_EQ(prefix_output.device().device_type, kDLCUDA);
  const int dev_id = prefix_output.device().device_id;

#if LAOYAO_MERGE_ATTN_FP32 != 0
  TVM_FFI_ICHECK(is_fp32(prefix_output) && is_fp32(suffix_output) && is_fp32(out));
#else
  TVM_FFI_ICHECK(is_bf16(prefix_output) && is_bf16(suffix_output) && is_bf16(out));
#endif
  TVM_FFI_ICHECK(is_fp32(prefix_lse) && is_fp32(suffix_lse));

  TVM_FFI_ICHECK_EQ(prefix_output.ndim(), 3);
  TVM_FFI_ICHECK_EQ(suffix_output.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  const int64_t T64 = prefix_output.size(0);
  const int64_t H64 = prefix_output.size(1);
  const int64_t D64 = prefix_output.size(2);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_GE(D64, 1);
  TVM_FFI_ICHECK_EQ(D64 % static_cast<int64_t>(kPack16Elems), 0);

  TVM_FFI_ICHECK_EQ(suffix_output.size(0), T64);
  TVM_FFI_ICHECK_EQ(suffix_output.size(1), H64);
  TVM_FFI_ICHECK_EQ(suffix_output.size(2), D64);
  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), D64);

  TVM_FFI_ICHECK_EQ(prefix_output.stride(2), 1);
  TVM_FFI_ICHECK_EQ(suffix_output.stride(2), 1);
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  TVM_FFI_ICHECK_EQ(prefix_lse.ndim(), 2);
  TVM_FFI_ICHECK_EQ(prefix_lse.size(0), T64);
  TVM_FFI_ICHECK_EQ(prefix_lse.size(1), H64);
  TVM_FFI_ICHECK_EQ(suffix_lse.ndim(), 2);
  TVM_FFI_ICHECK_EQ(suffix_lse.size(0), T64);
  TVM_FFI_ICHECK_EQ(suffix_lse.size(1), H64);
  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(is_fp32(out_lse) && out_lse.ndim() == 2);
    TVM_FFI_ICHECK_EQ(out_lse.size(0), T64);
    TVM_FFI_ICHECK_EQ(out_lse.size(1), H64);
  }

  if (T64 == 0) {
    return;
  }

  constexpr uint64_t kElemBytes = sizeof(ScalarT);
  const uintptr_t p_addr = reinterpret_cast<uintptr_t>(prefix_output.data_ptr());
  const uintptr_t s_addr = reinterpret_cast<uintptr_t>(suffix_output.data_ptr());
  const uintptr_t o_addr = reinterpret_cast<uintptr_t>(out.data_ptr());
  TVM_FFI_ICHECK_EQ(p_addr & 15u, 0u);
  TVM_FFI_ICHECK_EQ(s_addr & 15u, 0u);
  TVM_FFI_ICHECK_EQ(o_addr & 15u, 0u);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(prefix_output.stride(0)) * kElemBytes) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(prefix_output.stride(1)) * kElemBytes) & 15ull) == 0ull);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(suffix_output.stride(0)) * kElemBytes) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(suffix_output.stride(1)) * kElemBytes) & 15ull) == 0ull);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(out.stride(0)) * kElemBytes) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(out.stride(1)) * kElemBytes) & 15ull) == 0ull);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const bool can_vec32 =
      ((D64 % static_cast<int64_t>(kPack32Elems)) == 0) &&
      ((D64 / static_cast<int64_t>(kPack32Elems)) >= 32LL) &&
      ((p_addr & 31u) == 0u) && ((s_addr & 31u) == 0u) && ((o_addr & 31u) == 0u) &&
      (T64 <= 1 || ((static_cast<uint64_t>(prefix_output.stride(0)) * kElemBytes) & 31ull) == 0ull) &&
      (H64 <= 1 || ((static_cast<uint64_t>(prefix_output.stride(1)) * kElemBytes) & 31ull) == 0ull) &&
      (T64 <= 1 || ((static_cast<uint64_t>(suffix_output.stride(0)) * kElemBytes) & 31ull) == 0ull) &&
      (H64 <= 1 || ((static_cast<uint64_t>(suffix_output.stride(1)) * kElemBytes) & 31ull) == 0ull) &&
      (T64 <= 1 || ((static_cast<uint64_t>(out.stride(0)) * kElemBytes) & 31ull) == 0ull) &&
      (H64 <= 1 || ((static_cast<uint64_t>(out.stride(1)) * kElemBytes) & 31ull) == 0ull);

  MergeAttnParams params{};
  params.prefix_out = static_cast<const ScalarT*>(prefix_output.data_ptr());
  params.prefix_lse = static_cast<const float*>(prefix_lse.data_ptr());
  params.suffix_out = static_cast<const ScalarT*>(suffix_output.data_ptr());
  params.suffix_lse = static_cast<const float*>(suffix_lse.data_ptr());
  params.out = static_cast<ScalarT*>(out.data_ptr());
  params.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;

  params.p_out_tok_stride = prefix_output.stride(0);
  params.p_out_head_stride = prefix_output.stride(1);
  params.s_out_tok_stride = suffix_output.stride(0);
  params.s_out_head_stride = suffix_output.stride(1);
  params.o_out_tok_stride = out.stride(0);
  params.o_out_head_stride = out.stride(1);

  params.p_lse_tok_stride = prefix_lse.stride(0);
  params.p_lse_head_stride = prefix_lse.stride(1);
  params.s_lse_tok_stride = suffix_lse.stride(0);
  params.s_lse_head_stride = suffix_lse.stride(1);
  params.o_lse_tok_stride = (has_out_lse != 0) ? out_lse.stride(0) : 0;
  params.o_lse_head_stride = (has_out_lse != 0) ? out_lse.stride(1) : 0;

  params.total_items = T64 * H64;
  params.H = static_cast<uint32_t>(H64);
  params.num_packs = static_cast<uint32_t>(
      D64 / static_cast<int64_t>(can_vec32 ? kPack32Elems : kPack16Elems));

  const bool small_grid = (params.total_items <= 256LL);
  if (small_grid) {
    if (can_vec32) {
      launch_merge<1u, true>(params, T64, H64, stream);
    } else {
      launch_merge<1u, false>(params, T64, H64, stream);
    }
  } else {
    if (can_vec32) {
      launch_merge<4u, true>(params, T64, H64, stream);
    } else {
      launch_merge<4u, false>(params, T64, H64, stream);
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMergeAttnStates);
