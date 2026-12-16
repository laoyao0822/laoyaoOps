// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `dsa_fused_prologue` (P2-01):
//   Single-launch role-ordered 2D grid (`grid=(T, num_active_roles)`, `block=128`)
//   with Programmatic Dependent Launch (PDL):
//     - `blockIdx.x` iterates over tokens fastest and `blockIdx.y` sequences homogeneous
//       role waves (`index_k` -> `kv_norm+mla` -> `q_norm` -> `fill_topk`), keeping norm
//       weights hot in L1/L2, eliminating HBM3e read/write turnaround stalls, and avoiding
//       inter-role tail-wave imbalance.
//     - Zero empty CTAs when optional caches or `topk_indices_buffer` are omitted.
//     - Dedicated low-register fast kernel (0 spills, high SM103 occupancy) separated from
//       the general arbitrary-dim/arbitrary-alignment kernel.
//
// Zero shape whitelists: supports arbitrary dynamic T >= 0, q_dim > 0, kv_dim > 0
// (% 128 == 0 for FP8_DS_MLA, % 8 == 0 otherwise), rope_dim >= 0, index_dim > 0
// (% 32 == 0 for MXFP4), topk >= 0, arbitrary block_size >= 1, arbitrary block_stride_bytes,
// int32/int64 slot_mapping, slot < 0 skip, block-0 padding sink, and optional caches / topk buffer.
// 100% CUDA Graph safe (uses TVMFFIEnvGetStream, zero host sync, zero libtorch).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kThreads = 128u;
constexpr uint32_t kWarps = kThreads / 32u;
constexpr float kFp8Max = 448.0f;
constexpr float kInvFp8Max = 1.0f / kFp8Max;
constexpr float kIdxFp8Floor = 1.0e-4f;
constexpr float kDsMlaScaleFloor = 1.0e-4f;
constexpr float kMxfp4Max = 6.0f;
constexpr float kInvMxfp4Max = 1.0f / kMxfp4Max;

constexpr int32_t kMlaFmtFp8E4M3 = 0;
constexpr int32_t kMlaFmtFp8DsMla = 1;
constexpr int32_t kMlaFmtBf16 = 2;

constexpr int32_t kIdxFmtFp8E4M3 = 0;
constexpr int32_t kIdxFmtMxfp4 = 1;

constexpr uint8_t kRoleIndexK = 0u;
constexpr uint8_t kRoleKvMla = 1u;
constexpr uint8_t kRoleQNorm = 2u;
constexpr uint8_t kRoleFillTopk = 3u;

constexpr uint32_t kNonPow2Shift = 0xFFFFFFFFu;

struct DsaPrologueParams {
  const __nv_bfloat16* q_c;
  const __nv_bfloat16* kv_c;
  const __nv_bfloat16* k_pe;
  const __nv_bfloat16* index_k;
  const void* q_norm_weight;
  const void* kv_norm_weight;
  const void* k_norm_weight;
  const void* k_norm_bias;

  __nv_bfloat16* out_q;
  __nv_bfloat16* out_kv;
  int32_t* topk_ptr;

  uint8_t* mla_cache_u8;
  const void* mla_slot_mapping;
  const float* mla_k_scale;

  uint8_t* index_cache_u8;
  const void* index_slot_mapping;

  int64_t q_c_stride;
  int64_t kv_c_stride;
  int64_t k_pe_stride;
  int64_t index_k_stride;
  int64_t out_q_stride;
  int64_t out_kv_stride;
  int64_t topk_stride;

  int64_t num_tokens;
  int64_t num_mla_slots;
  int64_t mla_block_size;
  int64_t mla_block_stride;
  int64_t mla_entry_stride;

  int64_t num_index_slots;
  int64_t index_block_size;
  int64_t index_block_stride;

  int64_t q_dim;
  int64_t kv_dim;
  int64_t rope_dim;
  int64_t index_dim;
  int64_t topk;

  uint32_t toks_per_cta;
  float eps;
  float k_norm_eps;

  uint32_t mla_bs_shift;
  uint32_t idx_bs_shift;

  uint8_t role_map[4];
  uint8_t q_w_is_fp32;
  uint8_t kv_w_is_fp32;
  uint8_t k_w_is_fp32;
  uint8_t k_b_is_fp32;
  uint8_t mla_slot_is_i64;
  uint8_t index_slot_is_i64;
  uint8_t index_mx_scale;
};

inline int get_cached_sm_count(int dev_id) {
  static std::atomic<int> cache[64]{};
  if (dev_id >= 0 && dev_id < 64) {
    int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) {
      return v;
    }
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess && sm > 0) {
      cache[dev_id].store(sm, std::memory_order_relaxed);
      return sm;
    }
  }
  return 148;
}

inline uint32_t compute_pow2_shift(int64_t val) {
  if (val > 0 && (val & (val - 1)) == 0 && val <= (1LL << 30)) {
    return static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(val)));
  }
  return kNonPow2Shift;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX & Device Math Helpers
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

__device__ __forceinline__ void fast_divmod_nonneg(
    int64_t val, int64_t divisor, uint32_t shift, int64_t& q, int64_t& r) {
  if (shift != kNonPow2Shift) {
    q = val >> shift;
    r = val & (divisor - 1);
  } else {
    q = val / divisor;
    r = val - q * divisor;
  }
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
#else
  (void)lo;
  (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float x) {
  return static_cast<uint8_t>(cvt_f32x2_to_e4m3x2(x, 0.0f) & 0xFFu);
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t packed;
  asm(
      "{\n\t"
      ".reg .b8 tmp;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n\t"
      "cvt.u32.u8 %0, tmp;\n\t"
      "}"
      : "=r"(packed)
      : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(packed);
#else
  (void)lo;
  (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t ceil_log2_biased_exp(float d) {
  const uint32_t u = __float_as_uint(d);
  const uint32_t e = (u + 0x007FFFFFu) >> 23;
  return (e > 254u) ? 254u : e;
}

__device__ __forceinline__ float inv_pow2_from_exp(uint32_t e) {
  return (e < 254u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ void ue8m0_fp8_scale_and_inv(
    float amax, float amax_floor, float& scale, float& inv_scale, uint32_t& exp_u8) {
  const float d = fmaxf(amax, amax_floor) * kInvFp8Max;
  exp_u8 = ceil_log2_biased_exp(d);
  scale = __uint_as_float(exp_u8 << 23);
  inv_scale = inv_pow2_from_exp(exp_u8);
}

__device__ __forceinline__ void ds_mla_tile_scale_and_inv(
    float amax, float& scale, float& inv_scale) {
  const float d = fmaxf(amax * kInvFp8Max, kDsMlaScaleFloor);
  const uint32_t e = ceil_log2_biased_exp(d);
  scale = __uint_as_float(e << 23);
  inv_scale = inv_pow2_from_exp(e);
}

__device__ __forceinline__ void mxfp4_group_scale(float amax, float& inv_scale, uint8_t& ue8m0) {
  const float floor_val = __uint_as_float(0x01C00000u);  // 6.0 * 2^-126 exact
  const float d = fmaxf(amax, floor_val) * kInvMxfp4Max;
  const uint32_t e = ceil_log2_biased_exp(d);
  inv_scale = inv_pow2_from_exp(e);
  ue8m0 = static_cast<uint8_t>(e);
}

__device__ __forceinline__ float load_weight_f32(const void* ptr, int64_t idx, uint8_t is_fp32) {
  return is_fp32 ? static_cast<const float*>(ptr)[idx]
                 : __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ uint16_t bf16_to_u16(__nv_bfloat16 v) {
  return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ int64_t load_slot(
    const void* ptr, int64_t idx, int64_t num_slots, uint8_t is_i64) {
  if (ptr == nullptr || idx >= num_slots) {
    return -1;
  }
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ void store_u16_any(uint8_t* dst, uint16_t val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 1u) == 0u) {
    *reinterpret_cast<uint16_t*>(dst) = val;
  } else {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>(val >> 8);
  }
}

__device__ __forceinline__ void store_u32_any(uint8_t* dst, uint32_t val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(dst) = val;
  } else {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
  }
}

__device__ __forceinline__ void load_bf16x4_aligned(const __nv_bfloat16* src, float out[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

__device__ __forceinline__ void load_weight_f32x4_aligned(
    const void* ptr, int64_t col, uint8_t is_fp32, float out[4]) {
  if (is_fp32) {
    const float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(ptr) + col);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  } else {
    load_bf16x4_aligned(static_cast<const __nv_bfloat16*>(ptr) + col, out);
  }
}

__device__ __forceinline__ uint2 pack_f32x4_to_bf16x4(const float v[4]) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&lo);
  res.y = *reinterpret_cast<const uint32_t*>(&hi);
  return res;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0u) {
    smem[wid] = v;
  }
  __syncthreads();
  const float total = (smem[0] + smem[1]) + (smem[2] + smem[3]);
  __syncthreads();
  return total;
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0u) {
    smem[wid] = v;
  }
  __syncthreads();
  const float total = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
  __syncthreads();
  return total;
}

// ---------------------------------------------------------------------------
// Fast-Path Kernel (1 token / CTA, grid=(T, num_roles), block=128)
// Role-ordered homogeneous waves (`index_k` -> `kv_norm+mla` -> `q_norm` -> `fill_topk`):
//   - Zero HBM3e read/write turnaround thrashing and zero inter-role tail imbalance
//   - Zero outer token loop, zero cold general-loop register bloat -> <= 32-40 regs, 0 spills
// Handles: q_dim <= 2048 (% 8 == 0, 16B aligned, BF16 q_w), kv_dim == 512 (8B aligned),
//          index_dim == 128 (2B aligned), topk 16B aligned, mla/idx caches aligned.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_i4_cs(int4* dst, int4 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.s32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
#else
  *dst = val;
#endif
}

template <int32_t kMlaFmt, int32_t kIdxFmt>
__global__ void __launch_bounds__(kThreads, 16)
    dsa_fused_prologue_fast_kernel(const __grid_constant__ DsaPrologueParams p) {
  __shared__ float smem[kWarps];

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const uint8_t role = p.role_map[blockIdx.y];
  const uint32_t tid = threadIdx.x;

  pdl_wait();
  pdl_launch_dependents();

  if (role == kRoleFillTopk) {
    const int64_t n_vec4 = p.topk >> 2;
    const int4 neg_one = make_int4(-1, -1, -1, -1);
    int4* vec_ptr = reinterpret_cast<int4*>(p.topk_ptr + tok * p.topk_stride);
#pragma unroll 4
    for (int64_t i = static_cast<int64_t>(tid); i < n_vec4; i += static_cast<int64_t>(kThreads)) {
      store_i4_cs(vec_ptr + i, neg_one);
    }
    return;
  }

  if (role == kRoleQNorm) {
    const int64_t q_dim = p.q_dim;
    const int64_t n_vec = q_dim >> 3;
    const int64_t idx0 = static_cast<int64_t>(tid);
    const int64_t idx1 = idx0 + static_cast<int64_t>(kThreads);
    const uint4* q_vec = reinterpret_cast<const uint4*>(p.q_c + tok * p.q_c_stride);
    const uint4* w_vec = reinterpret_cast<const uint4*>(p.q_norm_weight);
    uint4* out_vec = reinterpret_cast<uint4*>(p.out_q + tok * p.out_q_stride);

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
    float local_sq = 0.0f;
    if (idx0 < n_vec) {
      r0 = q_vec[idx0];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(b2[j]);
        local_sq += f.x * f.x + f.y * f.y;
      }
    }
    if (idx1 < n_vec) {
      r1 = q_vec[idx1];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(b2[j]);
        local_sq += f.x * f.x + f.y * f.y;
      }
    }

    const float rstd = rsqrtf(block_reduce_sum(local_sq, smem) * __fdiv_rn(1.0f, static_cast<float>(q_dim)) + p.eps);

    if (idx0 < n_vec) {
      const uint4 w = w_vec[idx0];
      __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&r0);
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        const float2 wf = __bfloat1622float2(wb[j]);
        xb[j] = __floats2bfloat162_rn(xf.x * rstd * wf.x, xf.y * rstd * wf.y);
      }
      out_vec[idx0] = r0;
    }
    if (idx1 < n_vec) {
      const uint4 w = w_vec[idx1];
      __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&r1);
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        const float2 wf = __bfloat1622float2(wb[j]);
        xb[j] = __floats2bfloat162_rn(xf.x * rstd * wf.x, xf.y * rstd * wf.y);
      }
      out_vec[idx1] = r1;
    }
    return;
  }

  if (role == kRoleKvMla) {
    const int64_t col = static_cast<int64_t>(tid) * 4;
    // Issue kv_c load in parallel with mla_slot_mapping load so write_kv_out=False never
    // serializes an extra HBM round-trip latency before loading kv_c on active tokens.
    const uint2 raw_x = *reinterpret_cast<const uint2*>(p.kv_c + tok * p.kv_c_stride + col);
    const int64_t slot = (p.mla_cache_u8 != nullptr)
                             ? load_slot(p.mla_slot_mapping, tok, p.num_mla_slots, p.mla_slot_is_i64)
                             : -1;
    if (p.out_kv == nullptr && slot < 0) {
      return;
    }
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    float sq;
    {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.y));
      sq = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y);
    }
    const float rstd = rsqrtf(block_reduce_sum(sq, smem) * (1.0f / 512.0f) + p.eps);

    uint2 y_u2;
    {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.y));
      float w[4];
      load_weight_f32x4_aligned(p.kv_norm_weight, col, p.kv_w_is_fp32, w);
      const float yv[4] = {f0.x * rstd * w[0], f0.y * rstd * w[1], f1.x * rstd * w[2], f1.y * rstd * w[3]};
      y_u2 = pack_f32x4_to_bf16x4(yv);
    }
    if (p.out_kv != nullptr) {
      *reinterpret_cast<uint2*>(p.out_kv + tok * p.out_kv_stride + col) = y_u2;
    }

    if (slot < 0) {
      return;
    }
    int64_t b_idx = 0;
    int64_t t_off = 0;
    fast_divmod_nonneg(slot, p.mla_block_size, p.mla_bs_shift, b_idx, t_off);
    uint8_t* mla_dst = p.mla_cache_u8 + b_idx * p.mla_block_stride + t_off * p.mla_entry_stride;
    const int64_t rope_vec = p.rope_dim >> 2;

    if constexpr (kMlaFmt == kMlaFmtBf16) {
      *reinterpret_cast<uint2*>(mla_dst + col * 2) = y_u2;
      if (static_cast<int64_t>(tid) < rope_vec) {
        const uint2* k_pe_v = reinterpret_cast<const uint2*>(p.k_pe + tok * p.k_pe_stride);
        reinterpret_cast<uint2*>(mla_dst + 1024)[tid] = k_pe_v[tid];
      }
    } else if constexpr (kMlaFmt == kMlaFmtFp8E4M3) {
      const bool has_scale = (p.mla_k_scale != nullptr);
      const float k_scale = has_scale ? p.mla_k_scale[0] : 1.0f;
      uint16_t q01, q23;
      {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u2.x));
        q01 = has_scale ? cvt_f32x2_to_e4m3x2(__fdiv_rn(f0.x, k_scale), __fdiv_rn(f0.y, k_scale))
                        : cvt_f32x2_to_e4m3x2(f0.x, f0.y);
      }
      {
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u2.y));
        q23 = has_scale ? cvt_f32x2_to_e4m3x2(__fdiv_rn(f1.x, k_scale), __fdiv_rn(f1.y, k_scale))
                        : cvt_f32x2_to_e4m3x2(f1.x, f1.y);
      }
      *reinterpret_cast<uint32_t*>(mla_dst + col) =
          static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

      if (static_cast<int64_t>(tid) < rope_vec) {
        const uint2 raw_pe =
            reinterpret_cast<const uint2*>(p.k_pe + tok * p.k_pe_stride)[tid];
        uint16_t pq01, pq23;
        {
          const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_pe.x));
          pq01 = has_scale ? cvt_f32x2_to_e4m3x2(__fdiv_rn(p0.x, k_scale), __fdiv_rn(p0.y, k_scale))
                           : cvt_f32x2_to_e4m3x2(p0.x, p0.y);
        }
        {
          const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_pe.y));
          pq23 = has_scale ? cvt_f32x2_to_e4m3x2(__fdiv_rn(p1.x, k_scale), __fdiv_rn(p1.y, k_scale))
                           : cvt_f32x2_to_e4m3x2(p1.x, p1.y);
        }
        reinterpret_cast<uint32_t*>(mla_dst + 512)[tid] =
            static_cast<uint32_t>(pq01) | (static_cast<uint32_t>(pq23) << 16);
      }
    } else {
      // kMlaFmtFp8DsMla: 4 tiles of 128 elements (1 tile per warp).
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u2.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u2.y));
      float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
      amax = warp_reduce_max(amax);
      float scale, inv_scale;
      ds_mla_tile_scale_and_inv(amax, scale, inv_scale);

      const uint16_t q01 = cvt_f32x2_to_e4m3x2(f0.x * inv_scale, f0.y * inv_scale);
      const uint16_t q23 = cvt_f32x2_to_e4m3x2(f1.x * inv_scale, f1.y * inv_scale);
      *reinterpret_cast<uint32_t*>(mla_dst + col) =
          static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

      if (lane == 0u) {
        *reinterpret_cast<uint32_t*>(mla_dst + 512 + static_cast<int64_t>(wid) * 4) =
            __float_as_uint(scale);
      }
      if (static_cast<int64_t>(tid) < rope_vec) {
        const uint2* k_pe_v = reinterpret_cast<const uint2*>(p.k_pe + tok * p.k_pe_stride);
        reinterpret_cast<uint2*>(mla_dst + 528)[tid] = k_pe_v[tid];
      }
    }
    return;
  }

  // Role 0: Indexer K (D == 128), 128 threads x 1 elem/thread -> minimal registers, full warp utilization.
  const int64_t slot = load_slot(p.index_slot_mapping, tok, p.num_index_slots, p.index_slot_is_i64);
  if (slot < 0) {
    return;
  }
  int64_t block_idx = 0;
  int64_t tok_off = 0;
  fast_divmod_nonneg(slot, p.index_block_size, p.idx_bs_shift, block_idx, tok_off);
  uint8_t* block_ptr = p.index_cache_u8 + block_idx * p.index_block_stride;

  const float x = __bfloat162float(p.index_k[tok * p.index_k_stride + static_cast<int64_t>(tid)]);
  const float mean = block_reduce_sum(x, smem) * (1.0f / 128.0f);
  const float diff = x - mean;
  const float rstd = rsqrtf(block_reduce_sum(diff * diff, smem) * (1.0f / 128.0f) + p.k_norm_eps);

  const float w = load_weight_f32(p.k_norm_weight, static_cast<int64_t>(tid), p.k_w_is_fp32);
  const float b = load_weight_f32(p.k_norm_bias, static_cast<int64_t>(tid), p.k_b_is_fp32);
  const float y = __bfloat162float(__float2bfloat16(diff * rstd * w + b));

  if constexpr (kIdxFmt == kIdxFmtMxfp4) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax = warp_reduce_max(fabsf(y));
    float inv_scale;
    uint8_t ue8m0;
    mxfp4_group_scale(amax, inv_scale, ue8m0);

    const float ys = y * inv_scale;
    const float ys_lo = __shfl_sync(0xffffffffu, ys, (lane & 15u) * 2u);
    const float ys_hi = __shfl_sync(0xffffffffu, ys, (lane & 15u) * 2u + 1u);
    const uint8_t packed = cvt_f32x2_to_e2m1x2(ys_lo, ys_hi);
    if (lane < 16u) {
      block_ptr[tok_off * 64 + static_cast<int64_t>(wid) * 16 + static_cast<int64_t>(lane)] = packed;
    }
    if (lane == 0u) {
      block_ptr[p.index_block_size * 64 + tok_off * 4 + static_cast<int64_t>(wid)] = ue8m0;
    }
  } else {
    const float amax = block_reduce_max(fabsf(y), smem);
    float scale, inv_scale;
    uint32_t exp_u8;
    ue8m0_fp8_scale_and_inv(amax, kIdxFp8Floor, scale, inv_scale, exp_u8);

    block_ptr[tok_off * 128 + static_cast<int64_t>(tid)] = cvt_f32_to_e4m3(y * inv_scale);
    if (tid == 0u) {
      const uint32_t raw_scale = p.index_mx_scale ? (exp_u8 * 0x01010101u) : __float_as_uint(scale);
      *reinterpret_cast<uint32_t*>(block_ptr + p.index_block_size * 128 + tok_off * 4) = raw_scale;
    }
  }
}

// ---------------------------------------------------------------------------
// General Kernel: arbitrary dynamic dims, arbitrary alignments, BF16/FP32 weights
// ---------------------------------------------------------------------------

template <int32_t kMlaFmt, int32_t kIdxFmt>
__global__ void __launch_bounds__(kThreads)
    dsa_fused_prologue_general_kernel(const __grid_constant__ DsaPrologueParams p) {
  __shared__ float smem[kWarps];

  const uint8_t role = p.role_map[blockIdx.y];
  const int64_t tok_start = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(p.toks_per_cta);
  const int64_t raw_end = tok_start + static_cast<int64_t>(p.toks_per_cta);
  const int64_t tok_end = (raw_end < p.num_tokens) ? raw_end : p.num_tokens;
  const uint32_t tid = threadIdx.x;

  pdl_wait();
  pdl_launch_dependents();

  if (role == kRoleFillTopk) {
    const int64_t topk = p.topk;
    const int4 neg_one = make_int4(-1, -1, -1, -1);
    for (int64_t tok = tok_start; tok < tok_end; ++tok) {
      int32_t* row = p.topk_ptr + tok * p.topk_stride;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(row);
      const int64_t misalign =
          ((addr & 15u) == 0u) ? 0 : static_cast<int64_t>((16u - (addr & 15u)) >> 2);
      const int64_t lead = (misalign < topk) ? misalign : topk;
      if (static_cast<int64_t>(tid) < lead) {
        row[tid] = -1;
      }
      const int64_t rem = topk - lead;
      const int64_t n_vec4 = rem >> 2;
      int4* vec_ptr = reinterpret_cast<int4*>(row + lead);
      for (int64_t i = static_cast<int64_t>(tid); i < n_vec4; i += static_cast<int64_t>(kThreads)) {
        vec_ptr[i] = neg_one;
      }
      for (int64_t i = lead + (n_vec4 << 2) + static_cast<int64_t>(tid); i < topk;
           i += static_cast<int64_t>(kThreads)) {
        row[i] = -1;
      }
    }
    return;
  }

  if (role == kRoleQNorm) {
    const int64_t q_dim = p.q_dim;
    const float inv_q = __fdiv_rn(1.0f, static_cast<float>(q_dim));
    for (int64_t tok = tok_start; tok < tok_end; ++tok) {
      const __nv_bfloat16* q_row = p.q_c + tok * p.q_c_stride;
      __nv_bfloat16* q_out_row = p.out_q + tok * p.out_q_stride;
      float local_sq = 0.0f;
      for (int64_t i = static_cast<int64_t>(tid); i < q_dim; i += static_cast<int64_t>(kThreads)) {
        const float v = __bfloat162float(q_row[i]);
        local_sq += v * v;
      }
      const float rstd = rsqrtf(block_reduce_sum(local_sq, smem) * inv_q + p.eps);
      for (int64_t i = static_cast<int64_t>(tid); i < q_dim; i += static_cast<int64_t>(kThreads)) {
        q_out_row[i] = __float2bfloat16(
            __bfloat162float(q_row[i]) * rstd * load_weight_f32(p.q_norm_weight, i, p.q_w_is_fp32));
      }
    }
    return;
  }

  if (role == kRoleKvMla) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int64_t kv_dim = p.kv_dim;
    const int64_t rope_dim = p.rope_dim;
    const float inv_kv = __fdiv_rn(1.0f, static_cast<float>(kv_dim));

    for (int64_t tok = tok_start; tok < tok_end; ++tok) {
      const int64_t slot = (p.mla_cache_u8 != nullptr)
                               ? load_slot(p.mla_slot_mapping, tok, p.num_mla_slots, p.mla_slot_is_i64)
                               : -1;
      if (p.out_kv == nullptr && slot < 0) {
        continue;
      }
      const __nv_bfloat16* kv_row = p.kv_c + tok * p.kv_c_stride;
      const __nv_bfloat16* k_pe_row = p.k_pe + tok * p.k_pe_stride;
      __nv_bfloat16* kv_out_row = (p.out_kv != nullptr) ? (p.out_kv + tok * p.out_kv_stride) : nullptr;

      uint8_t* mla_dst = nullptr;
      if (slot >= 0) {
        int64_t b_idx = 0;
        int64_t t_off = 0;
        fast_divmod_nonneg(slot, p.mla_block_size, p.mla_bs_shift, b_idx, t_off);
        mla_dst = p.mla_cache_u8 + b_idx * p.mla_block_stride + t_off * p.mla_entry_stride;
      }

      float local_sq = 0.0f;
      for (int64_t i = static_cast<int64_t>(tid); i < kv_dim; i += static_cast<int64_t>(kThreads)) {
        const float v = __bfloat162float(kv_row[i]);
        local_sq += v * v;
      }
      const float rstd = rsqrtf(block_reduce_sum(local_sq, smem) * inv_kv + p.eps);

      if constexpr (kMlaFmt == kMlaFmtFp8DsMla) {
        const int64_t num_tiles = kv_dim / 128;
        for (int64_t tile = static_cast<int64_t>(wid); tile < num_tiles;
             tile += static_cast<int64_t>(kWarps)) {
          const int64_t col = tile * 128 + static_cast<int64_t>(lane) * 4;
          float yf[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float v = __bfloat162float(kv_row[col + i]) * rstd *
                            load_weight_f32(p.kv_norm_weight, col + i, p.kv_w_is_fp32);
            const __nv_bfloat16 vb = __float2bfloat16(v);
            if (kv_out_row != nullptr) {
              kv_out_row[col + i] = vb;
            }
            yf[i] = __bfloat162float(vb);
          }
          if (mla_dst != nullptr) {
            float amax = fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3])));
            amax = warp_reduce_max(amax);
            float scale, inv_scale;
            ds_mla_tile_scale_and_inv(amax, scale, inv_scale);
            const uint16_t q01 = cvt_f32x2_to_e4m3x2(yf[0] * inv_scale, yf[1] * inv_scale);
            const uint16_t q23 = cvt_f32x2_to_e4m3x2(yf[2] * inv_scale, yf[3] * inv_scale);
            store_u32_any(mla_dst + col, static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16));
            if (lane == 0u) {
              store_u32_any(mla_dst + kv_dim + tile * 4, __float_as_uint(scale));
            }
          }
        }
        if (mla_dst != nullptr && rope_dim > 0) {
          const int64_t rope_off = kv_dim + num_tiles * 4;
          for (int64_t r = static_cast<int64_t>(tid); r < rope_dim; r += static_cast<int64_t>(kThreads)) {
            store_u16_any(mla_dst + rope_off + r * 2, bf16_to_u16(k_pe_row[r]));
          }
        }
      } else if constexpr (kMlaFmt == kMlaFmtFp8E4M3) {
        const bool has_scale = (mla_dst != nullptr && p.mla_k_scale != nullptr);
        const float k_scale = has_scale ? p.mla_k_scale[0] : 1.0f;
        for (int64_t i = static_cast<int64_t>(tid); i < kv_dim; i += static_cast<int64_t>(kThreads)) {
          const float v = __bfloat162float(kv_row[i]) * rstd *
                          load_weight_f32(p.kv_norm_weight, i, p.kv_w_is_fp32);
          const __nv_bfloat16 vb = __float2bfloat16(v);
          if (kv_out_row != nullptr) {
            kv_out_row[i] = vb;
          }
          if (mla_dst != nullptr) {
            const float vf = __bfloat162float(vb);
            mla_dst[i] = cvt_f32_to_e4m3(has_scale ? __fdiv_rn(vf, k_scale) : vf);
          }
        }
        if (mla_dst != nullptr && rope_dim > 0) {
          for (int64_t r = static_cast<int64_t>(tid); r < rope_dim; r += static_cast<int64_t>(kThreads)) {
            const float v = __bfloat162float(k_pe_row[r]);
            mla_dst[kv_dim + r] = cvt_f32_to_e4m3(has_scale ? __fdiv_rn(v, k_scale) : v);
          }
        }
      } else {
        for (int64_t i = static_cast<int64_t>(tid); i < kv_dim; i += static_cast<int64_t>(kThreads)) {
          const float v = __bfloat162float(kv_row[i]) * rstd *
                          load_weight_f32(p.kv_norm_weight, i, p.kv_w_is_fp32);
          const __nv_bfloat16 vb = __float2bfloat16(v);
          if (kv_out_row != nullptr) {
            kv_out_row[i] = vb;
          }
          if (mla_dst != nullptr) {
            store_u16_any(mla_dst + i * 2, bf16_to_u16(vb));
          }
        }
        if (mla_dst != nullptr && rope_dim > 0) {
          for (int64_t r = static_cast<int64_t>(tid); r < rope_dim; r += static_cast<int64_t>(kThreads)) {
            store_u16_any(mla_dst + kv_dim * 2 + r * 2, bf16_to_u16(k_pe_row[r]));
          }
        }
      }
    }
    return;
  }

  // Role 0: Indexer K (arbitrary index_dim & alignment)
  const int64_t D = p.index_dim;
  const float inv_d = __fdiv_rn(1.0f, static_cast<float>(D));
  for (int64_t tok = tok_start; tok < tok_end; ++tok) {
    const int64_t slot = load_slot(p.index_slot_mapping, tok, p.num_index_slots, p.index_slot_is_i64);
    if (slot < 0) {
      continue;
    }
    const __nv_bfloat16* k_row = p.index_k + tok * p.index_k_stride;
    int64_t block_idx = 0;
    int64_t tok_off = 0;
    fast_divmod_nonneg(slot, p.index_block_size, p.idx_bs_shift, block_idx, tok_off);
    uint8_t* block_ptr = p.index_cache_u8 + block_idx * p.index_block_stride;

    float local_sum = 0.0f;
    for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kThreads)) {
      local_sum += __bfloat162float(k_row[i]);
    }
    const float mean = block_reduce_sum(local_sum, smem) * inv_d;

    float local_sq = 0.0f;
    for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kThreads)) {
      const float diff = __bfloat162float(k_row[i]) - mean;
      local_sq += diff * diff;
    }
    const float rstd = rsqrtf(block_reduce_sum(local_sq, smem) * inv_d + p.k_norm_eps);

    if constexpr (kIdxFmt == kIdxFmtMxfp4) {
      const int64_t num_groups = D / 32;
      const int64_t data_bytes = D / 2;
      uint8_t* data_dst = block_ptr + tok_off * data_bytes;
      uint8_t* scale_dst = block_ptr + p.index_block_size * data_bytes + tok_off * num_groups;

      const int64_t hw_id = static_cast<int64_t>(tid >> 4);
      const int64_t hw_lane = static_cast<int64_t>(tid & 15u);
      const uint32_t hw_mask = ((tid & 31u) < 16u) ? 0x0000ffffu : 0xffff0000u;
      for (int64_t g = hw_id; g < num_groups; g += static_cast<int64_t>(kThreads / 16u)) {
        const int64_t c0 = g * 32 + hw_lane * 2;
        const int64_t c1 = c0 + 1;
        const float d0 = __bfloat162float(k_row[c0]) - mean;
        const float d1 = __bfloat162float(k_row[c1]) - mean;
        const float y0 = __bfloat162float(
            __float2bfloat16(d0 * rstd * load_weight_f32(p.k_norm_weight, c0, p.k_w_is_fp32) +
                             load_weight_f32(p.k_norm_bias, c0, p.k_b_is_fp32)));
        const float y1 = __bfloat162float(
            __float2bfloat16(d1 * rstd * load_weight_f32(p.k_norm_weight, c1, p.k_w_is_fp32) +
                             load_weight_f32(p.k_norm_bias, c1, p.k_b_is_fp32)));

        float amax = fmaxf(fabsf(y0), fabsf(y1));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 16));

        float inv_scale;
        uint8_t ue8m0;
        mxfp4_group_scale(amax, inv_scale, ue8m0);

        data_dst[g * 16 + hw_lane] = cvt_f32x2_to_e2m1x2(y0 * inv_scale, y1 * inv_scale);
        if (hw_lane == 0) {
          scale_dst[g] = ue8m0;
        }
      }
    } else {
      float local_amax = 0.0f;
      for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kThreads)) {
        const float diff = __bfloat162float(k_row[i]) - mean;
        const float y = __bfloat162float(
            __float2bfloat16(diff * rstd * load_weight_f32(p.k_norm_weight, i, p.k_w_is_fp32) +
                             load_weight_f32(p.k_norm_bias, i, p.k_b_is_fp32)));
        local_amax = fmaxf(local_amax, fabsf(y));
      }
      const float amax = block_reduce_max(local_amax, smem);
      float scale, inv_scale;
      uint32_t exp_u8;
      ue8m0_fp8_scale_and_inv(amax, kIdxFp8Floor, scale, inv_scale, exp_u8);

      uint8_t* data_dst = block_ptr + tok_off * D;
      for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kThreads)) {
        const float diff = __bfloat162float(k_row[i]) - mean;
        const float y = __bfloat162float(
            __float2bfloat16(diff * rstd * load_weight_f32(p.k_norm_weight, i, p.k_w_is_fp32) +
                             load_weight_f32(p.k_norm_bias, i, p.k_b_is_fp32)));
        data_dst[i] = cvt_f32_to_e4m3(y * inv_scale);
      }
      if (tid == 0u) {
        const uint32_t raw_scale = p.index_mx_scale ? (exp_u8 * 0x01010101u) : __float_as_uint(scale);
        store_u32_any(block_ptr + p.index_block_size * D + tok_off * 4, raw_scale);
      }
    }
  }
}

template <int32_t kMlaFmt, int32_t kIdxFmt>
inline void launch_prologue_impl(
    bool use_fast, uint32_t num_roles, uint32_t n_chunks,
    const DsaPrologueParams& params, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(use_fast ? static_cast<uint32_t>(params.num_tokens) : n_chunks, num_roles, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (use_fast) {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, dsa_fused_prologue_fast_kernel<kMlaFmt, kIdxFmt>, params));
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, dsa_fused_prologue_general_kernel<kMlaFmt, kIdxFmt>, params));
  }
}

// ---------------------------------------------------------------------------
// DType Helpers & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

void RunDsaFusedPrologue(
    tvm::ffi::TensorView q_c,
    tvm::ffi::TensorView kv_c,
    tvm::ffi::TensorView k_pe,
    tvm::ffi::TensorView index_k,
    tvm::ffi::TensorView q_norm_weight,
    tvm::ffi::TensorView kv_norm_weight,
    tvm::ffi::TensorView k_norm_weight,
    tvm::ffi::TensorView k_norm_bias,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_kv,
    tvm::ffi::TensorView topk_indices_buffer,
    tvm::ffi::TensorView mla_cache_u8,
    tvm::ffi::TensorView mla_slot_mapping,
    tvm::ffi::TensorView mla_k_scale,
    tvm::ffi::TensorView index_cache_u8,
    tvm::ffi::TensorView index_slot_mapping,
    double eps,
    double k_norm_eps,
    int32_t mla_fmt,
    int32_t index_fmt,
    int32_t has_topk,
    int32_t has_mla_cache,
    int32_t has_mla_k_scale,
    int32_t has_index_cache,
    int32_t index_mx_scale,
    int32_t write_kv_out) {
  TVM_FFI_ICHECK_EQ(q_c.device().device_type, kDLCUDA);
  const int dev_id = q_c.device().device_id;

  TVM_FFI_ICHECK(is_bf16(q_c) && is_bf16(kv_c) && is_bf16(k_pe) && is_bf16(index_k));
  TVM_FFI_ICHECK(is_bf16(out_q));
  TVM_FFI_ICHECK(is_bf16(q_norm_weight) || is_fp32(q_norm_weight));
  TVM_FFI_ICHECK(is_bf16(kv_norm_weight) || is_fp32(kv_norm_weight));
  TVM_FFI_ICHECK(is_bf16(k_norm_weight) || is_fp32(k_norm_weight));
  TVM_FFI_ICHECK(is_bf16(k_norm_bias) || is_fp32(k_norm_bias));

  TVM_FFI_ICHECK_EQ(q_c.ndim(), 2);
  TVM_FFI_ICHECK_EQ(kv_c.ndim(), 2);
  TVM_FFI_ICHECK_EQ(k_pe.ndim(), 2);
  TVM_FFI_ICHECK_EQ(index_k.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_q.ndim(), 2);

  const int64_t T = q_c.size(0);
  const int64_t q_dim = q_c.size(1);
  const int64_t kv_dim = kv_c.size(1);
  const int64_t rope_dim = k_pe.size(1);
  const int64_t index_dim = index_k.size(1);

  TVM_FFI_ICHECK_GE(T, 0);
  TVM_FFI_ICHECK_LE(T, static_cast<int64_t>(0x7fffffff));
  TVM_FFI_ICHECK_GT(q_dim, 0);
  TVM_FFI_ICHECK_GT(kv_dim, 0);
  TVM_FFI_ICHECK_GE(rope_dim, 0);
  TVM_FFI_ICHECK_GT(index_dim, 0);

  TVM_FFI_ICHECK_EQ(kv_c.size(0), T);
  TVM_FFI_ICHECK_EQ(k_pe.size(0), T);
  TVM_FFI_ICHECK_EQ(index_k.size(0), T);
  TVM_FFI_ICHECK_EQ(out_q.size(0), T);
  TVM_FFI_ICHECK_EQ(out_q.size(1), q_dim);

  TVM_FFI_ICHECK_EQ(q_c.stride(1), 1);
  TVM_FFI_ICHECK_EQ(kv_c.stride(1), 1);
  TVM_FFI_ICHECK(rope_dim == 0 || k_pe.stride(1) == 1);
  TVM_FFI_ICHECK_EQ(index_k.stride(1), 1);
  TVM_FFI_ICHECK_EQ(out_q.stride(1), 1);
  if (write_kv_out != 0) {
    TVM_FFI_ICHECK(is_bf16(out_kv) && out_kv.ndim() == 2);
    TVM_FFI_ICHECK_EQ(out_kv.size(0), T);
    TVM_FFI_ICHECK_EQ(out_kv.size(1), kv_dim);
    TVM_FFI_ICHECK_EQ(out_kv.stride(1), 1);
  }

  TVM_FFI_ICHECK(q_norm_weight.ndim() == 1 && q_norm_weight.IsContiguous() && q_norm_weight.size(0) == q_dim);
  TVM_FFI_ICHECK(kv_norm_weight.ndim() == 1 && kv_norm_weight.IsContiguous() && kv_norm_weight.size(0) == kv_dim);
  TVM_FFI_ICHECK(k_norm_weight.ndim() == 1 && k_norm_weight.IsContiguous() && k_norm_weight.size(0) == index_dim);
  TVM_FFI_ICHECK(k_norm_bias.ndim() == 1 && k_norm_bias.IsContiguous() && k_norm_bias.size(0) == index_dim);

  TVM_FFI_ICHECK(mla_fmt >= kMlaFmtFp8E4M3 && mla_fmt <= kMlaFmtBf16);
  TVM_FFI_ICHECK(index_fmt == kIdxFmtFp8E4M3 || index_fmt == kIdxFmtMxfp4);
  if (mla_fmt == kMlaFmtFp8DsMla) {
    TVM_FFI_ICHECK_EQ(kv_dim % 128, 0);
  } else {
    TVM_FFI_ICHECK_EQ(kv_dim % 8, 0);
  }
  if (index_fmt == kIdxFmtMxfp4) {
    TVM_FFI_ICHECK_EQ(index_dim % 32, 0);
  }

  DsaPrologueParams params{};
  params.q_c = static_cast<const __nv_bfloat16*>(q_c.data_ptr());
  params.kv_c = static_cast<const __nv_bfloat16*>(kv_c.data_ptr());
  params.k_pe = static_cast<const __nv_bfloat16*>(k_pe.data_ptr());
  params.index_k = static_cast<const __nv_bfloat16*>(index_k.data_ptr());
  params.q_norm_weight = q_norm_weight.data_ptr();
  params.kv_norm_weight = kv_norm_weight.data_ptr();
  params.k_norm_weight = k_norm_weight.data_ptr();
  params.k_norm_bias = k_norm_bias.data_ptr();
  params.out_q = static_cast<__nv_bfloat16*>(out_q.data_ptr());
  params.out_kv = (write_kv_out != 0) ? static_cast<__nv_bfloat16*>(out_kv.data_ptr()) : nullptr;

  params.q_c_stride = q_c.stride(0);
  params.kv_c_stride = kv_c.stride(0);
  params.k_pe_stride = k_pe.stride(0);
  params.index_k_stride = index_k.stride(0);
  params.out_q_stride = out_q.stride(0);
  params.out_kv_stride = (write_kv_out != 0) ? out_kv.stride(0) : 0;

  params.num_tokens = T;
  params.q_dim = q_dim;
  params.kv_dim = kv_dim;
  params.rope_dim = rope_dim;
  params.index_dim = index_dim;
  params.eps = static_cast<float>(eps);
  params.k_norm_eps = static_cast<float>(k_norm_eps);
  params.mla_bs_shift = kNonPow2Shift;
  params.idx_bs_shift = kNonPow2Shift;

  params.q_w_is_fp32 = is_fp32(q_norm_weight) ? 1u : 0u;
  params.kv_w_is_fp32 = is_fp32(kv_norm_weight) ? 1u : 0u;
  params.k_w_is_fp32 = is_fp32(k_norm_weight) ? 1u : 0u;
  params.k_b_is_fp32 = is_fp32(k_norm_bias) ? 1u : 0u;
  params.index_mx_scale = (index_mx_scale != 0) ? 1u : 0u;

  bool topk_ok_fast = true;
  if (has_topk != 0) {
    TVM_FFI_ICHECK(is_i32(topk_indices_buffer) && topk_indices_buffer.ndim() == 2);
    TVM_FFI_ICHECK_GE(topk_indices_buffer.size(0), T);
    TVM_FFI_ICHECK(topk_indices_buffer.size(1) == 0 || topk_indices_buffer.stride(1) == 1);
    params.topk_ptr = static_cast<int32_t*>(topk_indices_buffer.data_ptr());
    params.topk_stride = topk_indices_buffer.stride(0);
    params.topk = topk_indices_buffer.size(1);
    topk_ok_fast = (params.topk == 0) ||
                   (((reinterpret_cast<uintptr_t>(params.topk_ptr) & 15u) == 0u) &&
                    ((static_cast<uint64_t>(params.topk) & 3ull) == 0ull) &&
                    ((static_cast<uint64_t>(params.topk_stride) & 3ull) == 0ull));
  }

  bool mla_ok_fast = true;
  if (has_mla_cache != 0) {
    TVM_FFI_ICHECK(is_u8(mla_cache_u8) && mla_cache_u8.ndim() == 3);
    TVM_FFI_ICHECK_GE(mla_cache_u8.size(0), 1);
    TVM_FFI_ICHECK_GE(mla_cache_u8.size(1), 1);
    TVM_FFI_ICHECK_EQ(mla_cache_u8.stride(2), 1);
    TVM_FFI_ICHECK(mla_slot_mapping.ndim() == 1 && mla_slot_mapping.IsContiguous());
    TVM_FFI_ICHECK(is_i32(mla_slot_mapping) || is_i64(mla_slot_mapping));

    int64_t expected_mla_bytes = 0;
    if (mla_fmt == kMlaFmtFp8E4M3) {
      expected_mla_bytes = kv_dim + rope_dim;
    } else if (mla_fmt == kMlaFmtFp8DsMla) {
      expected_mla_bytes = kv_dim + (kv_dim / 128) * 4 + rope_dim * 2;
    } else {
      expected_mla_bytes = (kv_dim + rope_dim) * 2;
    }
    TVM_FFI_ICHECK_EQ(mla_cache_u8.size(2), expected_mla_bytes);

    params.mla_cache_u8 = static_cast<uint8_t*>(mla_cache_u8.data_ptr());
    params.mla_slot_mapping = mla_slot_mapping.data_ptr();
    params.num_mla_slots = mla_slot_mapping.size(0);
    params.mla_slot_is_i64 = is_i64(mla_slot_mapping) ? 1u : 0u;
    params.mla_block_size = mla_cache_u8.size(1);
    params.mla_block_stride = mla_cache_u8.stride(0);
    params.mla_entry_stride = mla_cache_u8.stride(1);
    params.mla_bs_shift = compute_pow2_shift(params.mla_block_size);

    const uint64_t req_align = (mla_fmt == kMlaFmtFp8E4M3) ? 4ull : 8ull;
    mla_ok_fast = ((reinterpret_cast<uintptr_t>(params.mla_cache_u8) & (req_align - 1)) == 0u) &&
                  ((static_cast<uint64_t>(params.mla_block_stride) & (req_align - 1)) == 0ull) &&
                  ((static_cast<uint64_t>(params.mla_entry_stride) & (req_align - 1)) == 0ull);

    if (has_mla_k_scale != 0) {
      TVM_FFI_ICHECK(is_fp32(mla_k_scale) && mla_k_scale.numel() == 1);
      params.mla_k_scale = static_cast<const float*>(mla_k_scale.data_ptr());
    }
  }

  bool idx_ok_fast = true;
  if (has_index_cache != 0) {
    TVM_FFI_ICHECK(is_u8(index_cache_u8) && index_cache_u8.ndim() == 3);
    TVM_FFI_ICHECK_GE(index_cache_u8.size(0), 1);
    TVM_FFI_ICHECK_GE(index_cache_u8.size(1), 1);
    TVM_FFI_ICHECK_EQ(index_cache_u8.stride(2), 1);
    TVM_FFI_ICHECK(index_slot_mapping.ndim() == 1 && index_slot_mapping.IsContiguous());
    TVM_FFI_ICHECK(is_i32(index_slot_mapping) || is_i64(index_slot_mapping));

    const int64_t expected_idx_bytes =
        (index_fmt == kIdxFmtMxfp4) ? (index_dim / 2 + index_dim / 32) : (index_dim + 4);
    TVM_FFI_ICHECK_EQ(index_cache_u8.size(2), expected_idx_bytes);

    params.index_cache_u8 = static_cast<uint8_t*>(index_cache_u8.data_ptr());
    params.index_slot_mapping = index_slot_mapping.data_ptr();
    params.num_index_slots = index_slot_mapping.size(0);
    params.index_slot_is_i64 = is_i64(index_slot_mapping) ? 1u : 0u;
    params.index_block_size = index_cache_u8.size(1);
    params.index_block_stride = index_cache_u8.stride(0);
    params.idx_bs_shift = compute_pow2_shift(params.index_block_size);

    idx_ok_fast = ((reinterpret_cast<uintptr_t>(params.index_cache_u8) & 3u) == 0u) &&
                  ((static_cast<uint64_t>(params.index_block_stride) & 3ull) == 0ull);
  }

  if (T == 0) {
    return;
  }

  const bool use_fast =
      (q_dim <= 2048) && ((q_dim & 7) == 0) && (params.q_w_is_fp32 == 0u) &&
      (kv_dim == 512) && (index_dim == 128) && ((rope_dim & 3) == 0) && (rope_dim <= 512) &&
      ((reinterpret_cast<uintptr_t>(params.q_c) & 15u) == 0u) &&
      ((static_cast<uint64_t>(params.q_c_stride) & 7ull) == 0ull) &&
      ((reinterpret_cast<uintptr_t>(params.out_q) & 15u) == 0u) &&
      ((static_cast<uint64_t>(params.out_q_stride) & 7ull) == 0ull) &&
      ((reinterpret_cast<uintptr_t>(params.q_norm_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(params.kv_c) & 7u) == 0u) &&
      ((static_cast<uint64_t>(params.kv_c_stride) & 3ull) == 0ull) &&
      (params.out_kv == nullptr ||
       (((reinterpret_cast<uintptr_t>(params.out_kv) & 7u) == 0u) &&
        ((static_cast<uint64_t>(params.out_kv_stride) & 3ull) == 0ull))) &&
      ((reinterpret_cast<uintptr_t>(params.kv_norm_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(params.k_pe) & 7u) == 0u) &&
      ((static_cast<uint64_t>(params.k_pe_stride) & 3ull) == 0ull) &&
      ((reinterpret_cast<uintptr_t>(params.index_k) & 7u) == 0u) &&
      ((static_cast<uint64_t>(params.index_k_stride) & 3ull) == 0ull) &&
      ((reinterpret_cast<uintptr_t>(params.k_norm_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(params.k_norm_bias) & 15u) == 0u) &&
      topk_ok_fast && mla_ok_fast && idx_ok_fast;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int64_t sm_count = static_cast<int64_t>(get_cached_sm_count(dev_id));

  uint32_t num_roles = 0u;
  if (has_index_cache != 0 && params.num_index_slots > 0) {
    params.role_map[num_roles++] = kRoleIndexK;
  }
  if (params.out_kv != nullptr || (has_mla_cache != 0 && params.num_mla_slots > 0)) {
    params.role_map[num_roles++] = kRoleKvMla;
  }
  params.role_map[num_roles++] = kRoleQNorm;
  if (has_topk != 0 && params.topk > 0) {
    params.role_map[num_roles++] = kRoleFillTopk;
  }

  const int64_t max_chunks = sm_count * 8;
  int64_t toks_per_cta = (T <= sm_count * 4) ? 1 : ((T + max_chunks - 1) / max_chunks);
  if (toks_per_cta > 1 && toks_per_cta < 4 && T >= 1024) {
    toks_per_cta = 4;
  }
  const int64_t n_chunks = (T + toks_per_cta - 1) / toks_per_cta;
  params.toks_per_cta = static_cast<uint32_t>(toks_per_cta);

  const int32_t key = mla_fmt * 2 + index_fmt;
  switch (key) {
    case kMlaFmtFp8E4M3 * 2 + kIdxFmtFp8E4M3:
      launch_prologue_impl<kMlaFmtFp8E4M3, kIdxFmtFp8E4M3>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    case kMlaFmtFp8E4M3 * 2 + kIdxFmtMxfp4:
      launch_prologue_impl<kMlaFmtFp8E4M3, kIdxFmtMxfp4>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    case kMlaFmtFp8DsMla * 2 + kIdxFmtFp8E4M3:
      launch_prologue_impl<kMlaFmtFp8DsMla, kIdxFmtFp8E4M3>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    case kMlaFmtFp8DsMla * 2 + kIdxFmtMxfp4:
      launch_prologue_impl<kMlaFmtFp8DsMla, kIdxFmtMxfp4>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    case kMlaFmtBf16 * 2 + kIdxFmtFp8E4M3:
      launch_prologue_impl<kMlaFmtBf16, kIdxFmtFp8E4M3>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    case kMlaFmtBf16 * 2 + kIdxFmtMxfp4:
      launch_prologue_impl<kMlaFmtBf16, kIdxFmtMxfp4>(use_fast, num_roles, static_cast<uint32_t>(n_chunks), params, stream);
      break;
    default:
      TVM_FFI_ICHECK(false) << "Unsupported (mla_fmt, index_fmt) combination";
      break;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaFusedPrologue);
