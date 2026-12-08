// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for DSA Indexer KV/Q Ops:
//   Selected at compile time by -DLAOYAO_DSA_INDEXER_OP:
//     - 0: `dsa_indexer_k_quant_insert` (P2-02)
//            Indexer K LayerNorm (FP32 stats + BF16 round) + FP8_E4M3 (132B) or MXFP4 (68B)
//            quantization + block-planar paged cache insert + optional topk -1 fill.
//     - 1: `dsa_indexer_k_gather` (P2-03)
//            High-bandwidth vectorized `uint4` (`ld.global.L2::256B`) gather from paged
//            block-planar FP8/MXFP4 Indexer K cache into contiguous `(out_k, out_scale)`.
//     - 2: `dsa_indexer_q_quant_fold` (P2-04)
//            Indexer Q per-head FP8_E4M3 quant + UE8M0 scale fold into weights, OR MXFP4
//            group-32 quant + packed UE8M0 scale + weight_scale, with in-kernel [H, P) zero-pad.
//
// Zero shape whitelists, arbitrary dynamic shapes & block_stride_bytes, PDL-enabled,
// 100% CUDA Graph safe (TVMFFIEnvGetStream, zero host sync, zero libtorch).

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

#ifndef LAOYAO_DSA_INDEXER_OP
#error "LAOYAO_DSA_INDEXER_OP must be defined (0=k_quant_insert, 1=k_gather, 2=q_quant_fold)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

[[maybe_unused]] constexpr int32_t kIdxFmtFp8E4M3 = 0;
[[maybe_unused]] constexpr int32_t kIdxFmtMxfp4 = 1;
constexpr uint32_t kNonPow2Shift = 0xFFFFFFFFu;

[[maybe_unused]] inline int get_cached_sm_count(int dev_id) {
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

[[maybe_unused]] inline uint32_t compute_pow2_shift(int64_t val) {
  if (val > 0 && (val & (val - 1)) == 0 && val <= (1LL << 30)) {
    return static_cast<uint32_t>(__builtin_ctzll(static_cast<unsigned long long>(val)));
  }
  return kNonPow2Shift;
}

// ---------------------------------------------------------------------------
// Shared SM100 / SM103 Inline PTX & Device Helpers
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

#if LAOYAO_DSA_INDEXER_OP == 0 || LAOYAO_DSA_INDEXER_OP == 1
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
#endif

[[maybe_unused]] inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

#if LAOYAO_DSA_INDEXER_OP == 0 || LAOYAO_DSA_INDEXER_OP == 2

constexpr float kFp8Max = 448.0f;
constexpr float kInvFp8Max = 1.0f / kFp8Max;
constexpr float kMxfp4Max = 6.0f;
constexpr float kInvMxfp4Max = 1.0f / kMxfp4Max;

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

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

#endif  // LAOYAO_DSA_INDEXER_OP == 0 || LAOYAO_DSA_INDEXER_OP == 2

// ===========================================================================
// OP 0: dsa_indexer_k_quant_insert (P2-02)
// ===========================================================================

#if LAOYAO_DSA_INDEXER_OP == 0

constexpr uint32_t kInsertThreads = 128u;
constexpr uint32_t kInsertWarps = kInsertThreads / 32u;
constexpr float kIdxFp8Floor = 1.0e-4f;

struct IndexerKInsertParams {
  const __nv_bfloat16* index_k;
  const void* k_norm_weight;
  const void* k_norm_bias;
  uint8_t* index_cache_u8;
  const void* slot_mapping;
  int32_t* topk_ptr;

  int64_t k_stride;
  int64_t topk_stride;
  int64_t num_tokens;
  int64_t num_slots;
  int64_t block_size;
  int64_t block_stride;
  int64_t head_dim;
  int64_t topk;

  uint32_t toks_per_cta;
  float eps;
  uint32_t bs_shift;
  uint8_t k_w_is_fp32;
  uint8_t k_b_is_fp32;
  uint8_t slot_is_i64;
  uint8_t mx_scale;
  uint8_t topk_aligned16;
};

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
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

// 1-warp (32 lanes x 4 elements) aligned fast path for D == 128 -> <= 32 regs, zero SMEM/barriers.
template <int32_t kIdxFmt>
__device__ __forceinline__ void insert_d128_warp_aligned(
    const IndexerKInsertParams& p, int64_t tok, uint32_t lane) {
  if (tok >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slot_is_i64
                           ? static_cast<const int64_t*>(p.slot_mapping)[tok]
                           : static_cast<int64_t>(static_cast<const int32_t*>(p.slot_mapping)[tok]);
  if (slot < 0) {
    return;
  }

  int64_t block_idx = 0;
  int64_t tok_off = 0;
  fast_divmod_nonneg(slot, p.block_size, p.bs_shift, block_idx, tok_off);
  uint8_t* block_ptr = p.index_cache_u8 + block_idx * p.block_stride;
  const int64_t col = static_cast<int64_t>(lane) * 4;

  const uint2 raw_x = *reinterpret_cast<const uint2*>(p.index_k + tok * p.k_stride + col);
  float mean, rstd;
  {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.y));
    mean = warp_reduce_sum((f0.x + f0.y) + (f1.x + f1.y)) * (1.0f / 128.0f);
    const float d0 = f0.x - mean;
    const float d1 = f0.y - mean;
    const float d2 = f1.x - mean;
    const float d3 = f1.y - mean;
    const float var = warp_reduce_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
    rstd = rsqrtf(var + p.eps);
  }

  float2 f01, f23;
  {
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.y));
    float w[4], b[4];
    load_weight_f32x4_aligned(p.k_norm_weight, col, p.k_w_is_fp32, w);
    load_weight_f32x4_aligned(p.k_norm_bias, col, p.k_b_is_fp32, b);
    const __nv_bfloat162 b01 =
        __floats2bfloat162_rn((x0.x - mean) * rstd * w[0] + b[0], (x0.y - mean) * rstd * w[1] + b[1]);
    const __nv_bfloat162 b23 =
        __floats2bfloat162_rn((x1.x - mean) * rstd * w[2] + b[2], (x1.y - mean) * rstd * w[3] + b[3]);
    f01 = __bfloat1622float2(b01);
    f23 = __bfloat1622float2(b23);
  }

  float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));

  if constexpr (kIdxFmt == kIdxFmtMxfp4) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    float inv_scale;
    uint8_t ue8m0;
    mxfp4_group_scale(amax, inv_scale, ue8m0);

    const uint8_t p0 = cvt_f32x2_to_e2m1x2(f01.x * inv_scale, f01.y * inv_scale);
    const uint8_t p1 = cvt_f32x2_to_e2m1x2(f23.x * inv_scale, f23.y * inv_scale);
    *reinterpret_cast<uint16_t*>(block_ptr + tok_off * 64 + static_cast<int64_t>(lane) * 2) =
        static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);

    const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ue8m0), 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ue8m0), 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ue8m0), 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ue8m0), 24);
    if (lane == 0u) {
      *reinterpret_cast<uint32_t*>(block_ptr + p.block_size * 64 + tok_off * 4) =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  } else {
    amax = warp_reduce_max(amax);
    float scale, inv_scale;
    uint32_t exp_u8;
    ue8m0_fp8_scale_and_inv(amax, kIdxFp8Floor, scale, inv_scale, exp_u8);

    const uint16_t q01 = cvt_f32x2_to_e4m3x2(f01.x * inv_scale, f01.y * inv_scale);
    const uint16_t q23 = cvt_f32x2_to_e4m3x2(f23.x * inv_scale, f23.y * inv_scale);
    *reinterpret_cast<uint32_t*>(block_ptr + tok_off * 128 + static_cast<int64_t>(lane) * 4) =
        static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

    if (lane == 0u) {
      const uint32_t raw_scale = p.mx_scale ? (exp_u8 * 0x01010101u) : __float_as_uint(scale);
      *reinterpret_cast<uint32_t*>(block_ptr + p.block_size * 128 + tok_off * 4) = raw_scale;
    }
  }
}

template <int32_t kIdxFmt>
__device__ __forceinline__ void insert_general_cta(
    const IndexerKInsertParams& p, int64_t tok, float* smem) {
  if (tok >= p.num_slots) {
    return;
  }
  const int64_t slot = p.slot_is_i64
                           ? static_cast<const int64_t*>(p.slot_mapping)[tok]
                           : static_cast<int64_t>(static_cast<const int32_t*>(p.slot_mapping)[tok]);
  if (slot < 0) {
    return;
  }

  const uint32_t tid = threadIdx.x;
  const int64_t D = p.head_dim;
  const __nv_bfloat16* k_row = p.index_k + tok * p.k_stride;
  int64_t block_idx = 0;
  int64_t tok_off = 0;
  fast_divmod_nonneg(slot, p.block_size, p.bs_shift, block_idx, tok_off);
  uint8_t* block_ptr = p.index_cache_u8 + block_idx * p.block_stride;

  float local_sum = 0.0f;
  for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kInsertThreads)) {
    local_sum += __bfloat162float(k_row[i]);
  }
  const float inv_d = __fdiv_rn(1.0f, static_cast<float>(D));
  const float mean = block_reduce_sum(local_sum, smem) * inv_d;

  float local_sq = 0.0f;
  for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kInsertThreads)) {
    const float diff = __bfloat162float(k_row[i]) - mean;
    local_sq += diff * diff;
  }
  const float rstd = rsqrtf(block_reduce_sum(local_sq, smem) * inv_d + p.eps);

  if constexpr (kIdxFmt == kIdxFmtMxfp4) {
    const int64_t num_groups = D / 32;
    const int64_t data_bytes = D / 2;
    uint8_t* data_dst = block_ptr + tok_off * data_bytes;
    uint8_t* scale_dst = block_ptr + p.block_size * data_bytes + tok_off * num_groups;

    const int64_t hw_id = static_cast<int64_t>(tid >> 4);
    const int64_t hw_lane = static_cast<int64_t>(tid & 15u);
    const uint32_t hw_mask = ((tid & 31u) < 16u) ? 0x0000ffffu : 0xffff0000u;
    for (int64_t g = hw_id; g < num_groups; g += static_cast<int64_t>(kInsertThreads / 16u)) {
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
    for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kInsertThreads)) {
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
    for (int64_t i = static_cast<int64_t>(tid); i < D; i += static_cast<int64_t>(kInsertThreads)) {
      const float diff = __bfloat162float(k_row[i]) - mean;
      const float y = __bfloat162float(
          __float2bfloat16(diff * rstd * load_weight_f32(p.k_norm_weight, i, p.k_w_is_fp32) +
                           load_weight_f32(p.k_norm_bias, i, p.k_b_is_fp32)));
      data_dst[i] = cvt_f32_to_e4m3(y * inv_scale);
    }
    if (tid == 0u) {
      const uint32_t raw_scale = p.mx_scale ? (exp_u8 * 0x01010101u) : __float_as_uint(scale);
      store_u32_any(block_ptr + p.block_size * D + tok_off * 4, raw_scale);
    }
  }
}

// High-occupancy warp-per-token aligned fast kernel for D == 128 when topk fill is omitted.
template <int32_t kIdxFmt, uint32_t kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * 32u)
    dsa_indexer_k_insert_d128_notopk_kernel(const __grid_constant__ IndexerKInsertParams p) {
  pdl_wait();
  pdl_launch_dependents();

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(p.toks_per_cta);
  const int64_t raw_end = base + static_cast<int64_t>(p.toks_per_cta);
  const int64_t limit = (raw_end < p.num_tokens) ? raw_end : p.num_tokens;

  for (int64_t tok = base + static_cast<int64_t>(wid); tok < limit;
       tok += static_cast<int64_t>(kWarpsPerCta)) {
    insert_d128_warp_aligned<kIdxFmt>(p, tok, lane);
  }
}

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

// Fast-path role-ordered 2D kernel (`grid=(n_chunks, 2)`): D == 128 + aligned caches/topk.
// Zero SMEM, zero __syncthreads() barriers, homogeneous role waves (`index_k` -> `fill_topk`).
template <int32_t kIdxFmt, uint32_t kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * 32u)
    dsa_indexer_k_insert_fast_kernel(const __grid_constant__ IndexerKInsertParams p) {
  constexpr uint32_t kBlockThreads = kWarpsPerCta * 32u;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(p.toks_per_cta);
  const uint32_t role = blockIdx.y;
  const int64_t raw_end = base + static_cast<int64_t>(p.toks_per_cta);
  const int64_t limit = (raw_end < p.num_tokens) ? raw_end : p.num_tokens;

  pdl_wait();
  pdl_launch_dependents();

  if (role == 1u) {
    const uint32_t tid = threadIdx.x;
    const int64_t n_vec4 = p.topk >> 2;
    const int4 neg_one = make_int4(-1, -1, -1, -1);
    for (int64_t tok = base; tok < limit; ++tok) {
      int4* vec_ptr = reinterpret_cast<int4*>(p.topk_ptr + tok * p.topk_stride);
#pragma unroll 4
      for (int64_t i = static_cast<int64_t>(tid); i < n_vec4; i += static_cast<int64_t>(kBlockThreads)) {
        store_i4_cs(vec_ptr + i, neg_one);
      }
    }
    return;
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  for (int64_t tok = base + static_cast<int64_t>(wid); tok < limit;
       tok += static_cast<int64_t>(kWarpsPerCta)) {
    insert_d128_warp_aligned<kIdxFmt>(p, tok, lane);
  }
}

// General arbitrary-dim / arbitrary-alignment kernel.
template <int32_t kIdxFmt>
__global__ void __launch_bounds__(kInsertThreads)
    dsa_indexer_k_insert_general_kernel(const __grid_constant__ IndexerKInsertParams p) {
  __shared__ float smem[kInsertWarps];

  const int64_t base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(p.toks_per_cta);
  const uint32_t role = blockIdx.y;
  const int64_t raw_end = base + static_cast<int64_t>(p.toks_per_cta);
  const int64_t limit = (raw_end < p.num_tokens) ? raw_end : p.num_tokens;

  pdl_wait();
  pdl_launch_dependents();

  if (role == 1u) {
    const uint32_t tid = threadIdx.x;
    const int64_t topk = p.topk;
    const int4 neg_one = make_int4(-1, -1, -1, -1);
    for (int64_t tok = base; tok < limit; ++tok) {
      int32_t* row = p.topk_ptr + tok * p.topk_stride;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(row);
      const int64_t misalign_elems =
          ((addr & 15u) == 0u) ? 0 : static_cast<int64_t>((16u - (addr & 15u)) >> 2);
      const int64_t lead = (misalign_elems < topk) ? misalign_elems : topk;

      if (static_cast<int64_t>(tid) < lead) {
        row[tid] = -1;
      }
      const int64_t rem = topk - lead;
      const int64_t n_vec4 = rem >> 2;
      int4* vec_ptr = reinterpret_cast<int4*>(row + lead);
      for (int64_t i = static_cast<int64_t>(tid); i < n_vec4; i += static_cast<int64_t>(kInsertThreads)) {
        vec_ptr[i] = neg_one;
      }
      const int64_t tail_start = lead + (n_vec4 << 2);
      for (int64_t i = tail_start + static_cast<int64_t>(tid); i < topk;
           i += static_cast<int64_t>(kInsertThreads)) {
        row[i] = -1;
      }
    }
    return;
  }

  for (int64_t tok = base; tok < limit; ++tok) {
    insert_general_cta<kIdxFmt>(p, tok, smem);
  }
}

template <int32_t kIdxFmt>
inline void launch_k_insert_impl(
    IndexerKInsertParams& params, bool topk_active, bool idx_aligned_fast,
    int sm_count, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  const int64_t T = params.num_tokens;
  const int64_t max_chunks = static_cast<int64_t>(sm_count) * 8;

  if (!topk_active && idx_aligned_fast) {
    if (T <= 64) {
      params.toks_per_cta = 1u;
      cfg.gridDim = dim3(static_cast<uint32_t>(T), 1u, 1u);
      cfg.blockDim = dim3(32u, 1u, 1u);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_k_insert_d128_notopk_kernel<kIdxFmt, 1u>, params));
    } else {
      constexpr int64_t kWarpsCta = 4;
      int64_t chunk = kWarpsCta;
      if ((T + chunk - 1) / chunk > max_chunks) {
        chunk = ((T + max_chunks - 1) / max_chunks + kWarpsCta - 1) & ~(kWarpsCta - 1);
      }
      params.toks_per_cta = static_cast<uint32_t>(chunk);
      const int64_t blocks = (T + chunk - 1) / chunk;
      cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
      cfg.blockDim = dim3(128u, 1u, 1u);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_k_insert_d128_notopk_kernel<kIdxFmt, 4u>, params));
    }
    return;
  }

  if (topk_active && idx_aligned_fast && params.topk_aligned16 != 0u) {
    if (T <= static_cast<int64_t>(sm_count) * 4) {
      params.toks_per_cta = 1u;
      cfg.gridDim = dim3(static_cast<uint32_t>(T), 2u, 1u);
      cfg.blockDim = dim3(32u, 1u, 1u);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_k_insert_fast_kernel<kIdxFmt, 1u>, params));
    } else {
      constexpr int64_t kMinChunk = 2;
      const int64_t max_topk_chunks = static_cast<int64_t>(sm_count) * 16;
      int64_t chunk = kMinChunk;
      if ((T + chunk - 1) / chunk > max_topk_chunks) {
        chunk = ((T + max_topk_chunks - 1) / max_topk_chunks + 3) & ~3LL;
      }
      params.toks_per_cta = static_cast<uint32_t>(chunk);
      const int64_t n_chunks = (T + chunk - 1) / chunk;
      cfg.gridDim = dim3(static_cast<uint32_t>(n_chunks), 2u, 1u);
      cfg.blockDim = dim3(128u, 1u, 1u);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_k_insert_fast_kernel<kIdxFmt, 4u>, params));
    }
    return;
  }

  int64_t toks_per_cta = (T <= static_cast<int64_t>(sm_count) * 4) ? 1 : ((T + max_chunks - 1) / max_chunks);
  if (toks_per_cta > 1 && toks_per_cta < 4 && T >= 1024) {
    toks_per_cta = 4;
  }
  const int64_t n_chunks = (T + toks_per_cta - 1) / toks_per_cta;
  params.toks_per_cta = static_cast<uint32_t>(toks_per_cta);

  cfg.gridDim = dim3(static_cast<uint32_t>(n_chunks), topk_active ? 2u : 1u, 1u);
  cfg.blockDim = dim3(kInsertThreads, 1u, 1u);
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, dsa_indexer_k_insert_general_kernel<kIdxFmt>, params));
}

void RunDsaIndexerKQuantInsert(
    tvm::ffi::TensorView index_k,
    tvm::ffi::TensorView k_norm_weight,
    tvm::ffi::TensorView k_norm_bias,
    tvm::ffi::TensorView index_cache_u8,
    tvm::ffi::TensorView slot_mapping,
    tvm::ffi::TensorView topk_indices_buffer,
    double eps,
    int64_t num_tokens,
    int32_t kv_fmt,
    int32_t mx_scale,
    int32_t has_topk) {
  TVM_FFI_ICHECK_EQ(index_k.device().device_type, kDLCUDA);
  const int dev_id = index_k.device().device_id;

  TVM_FFI_ICHECK(is_bf16(index_k) && index_k.ndim() == 2 && index_k.stride(1) == 1);
  TVM_FFI_ICHECK(is_bf16(k_norm_weight) || is_fp32(k_norm_weight));
  TVM_FFI_ICHECK(is_bf16(k_norm_bias) || is_fp32(k_norm_bias));
  TVM_FFI_ICHECK(is_u8(index_cache_u8) && index_cache_u8.ndim() == 3 && index_cache_u8.stride(2) == 1);
  TVM_FFI_ICHECK(slot_mapping.ndim() == 1 && slot_mapping.IsContiguous());
  TVM_FFI_ICHECK(is_i32(slot_mapping) || is_i64(slot_mapping));

  const int64_t head_dim = index_k.size(1);
  TVM_FFI_ICHECK_GE(num_tokens, 0);
  TVM_FFI_ICHECK_LE(num_tokens, index_k.size(0));
  TVM_FFI_ICHECK_LE(num_tokens, static_cast<int64_t>(0x7fffffff));
  TVM_FFI_ICHECK_GT(head_dim, 0);
  TVM_FFI_ICHECK(kv_fmt == kIdxFmtFp8E4M3 || kv_fmt == kIdxFmtMxfp4);
  if (kv_fmt == kIdxFmtMxfp4) {
    TVM_FFI_ICHECK_EQ(head_dim % 32, 0);
  }
  TVM_FFI_ICHECK(k_norm_weight.ndim() == 1 && k_norm_weight.IsContiguous() && k_norm_weight.size(0) == head_dim);
  TVM_FFI_ICHECK(k_norm_bias.ndim() == 1 && k_norm_bias.IsContiguous() && k_norm_bias.size(0) == head_dim);

  const int64_t expected_entry_bytes =
      (kv_fmt == kIdxFmtMxfp4) ? (head_dim / 2 + head_dim / 32) : (head_dim + 4);
  TVM_FFI_ICHECK_GE(index_cache_u8.size(0), 1);
  TVM_FFI_ICHECK_GE(index_cache_u8.size(1), 1);
  TVM_FFI_ICHECK_EQ(index_cache_u8.size(2), expected_entry_bytes);

  IndexerKInsertParams params{};
  params.index_k = static_cast<const __nv_bfloat16*>(index_k.data_ptr());
  params.k_norm_weight = k_norm_weight.data_ptr();
  params.k_norm_bias = k_norm_bias.data_ptr();
  params.index_cache_u8 = static_cast<uint8_t*>(index_cache_u8.data_ptr());
  params.slot_mapping = slot_mapping.data_ptr();
  params.k_stride = index_k.stride(0);
  params.num_tokens = num_tokens;
  params.num_slots = slot_mapping.size(0);
  params.block_size = index_cache_u8.size(1);
  params.block_stride = index_cache_u8.stride(0);
  params.head_dim = head_dim;
  params.eps = static_cast<float>(eps);
  params.bs_shift = compute_pow2_shift(params.block_size);
  params.k_w_is_fp32 = is_fp32(k_norm_weight) ? 1u : 0u;
  params.k_b_is_fp32 = is_fp32(k_norm_bias) ? 1u : 0u;
  params.slot_is_i64 = is_i64(slot_mapping) ? 1u : 0u;
  params.mx_scale = (mx_scale != 0) ? 1u : 0u;

  if (has_topk != 0) {
    TVM_FFI_ICHECK(is_i32(topk_indices_buffer) && topk_indices_buffer.ndim() == 2);
    TVM_FFI_ICHECK_GE(topk_indices_buffer.size(0), num_tokens);
    TVM_FFI_ICHECK(topk_indices_buffer.size(1) == 0 || topk_indices_buffer.stride(1) == 1);
    params.topk_ptr = static_cast<int32_t*>(topk_indices_buffer.data_ptr());
    params.topk_stride = topk_indices_buffer.stride(0);
    params.topk = topk_indices_buffer.size(1);
    params.topk_aligned16 =
        (((reinterpret_cast<uintptr_t>(params.topk_ptr) & 15u) == 0u) &&
         ((static_cast<uint64_t>(params.topk) & 3ull) == 0ull) &&
         ((static_cast<uint64_t>(params.topk_stride) & 3ull) == 0ull))
            ? 1u
            : 0u;
  }

  if (num_tokens == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_cached_sm_count(dev_id);
  const bool topk_active = (has_topk != 0 && params.topk > 0);
  const bool idx_aligned_fast =
      (head_dim == 128) &&
      ((reinterpret_cast<uintptr_t>(params.index_k) & 7u) == 0u) &&
      ((static_cast<uint64_t>(params.k_stride) & 3ull) == 0ull) &&
      ((reinterpret_cast<uintptr_t>(params.k_norm_weight) & (params.k_w_is_fp32 ? 15u : 7u)) == 0u) &&
      ((reinterpret_cast<uintptr_t>(params.k_norm_bias) & (params.k_b_is_fp32 ? 15u : 7u)) == 0u) &&
      ((reinterpret_cast<uintptr_t>(params.index_cache_u8) & 3u) == 0u) &&
      ((static_cast<uint64_t>(params.block_stride) & 3ull) == 0ull);

  if (kv_fmt == kIdxFmtMxfp4) {
    launch_k_insert_impl<kIdxFmtMxfp4>(params, topk_active, idx_aligned_fast, sm_count, stream);
  } else {
    launch_k_insert_impl<kIdxFmtFp8E4M3>(params, topk_active, idx_aligned_fast, sm_count, stream);
  }
}

#endif  // LAOYAO_DSA_INDEXER_OP == 0

// ===========================================================================
// OP 1: dsa_indexer_k_gather (P2-03)
// ===========================================================================

#if LAOYAO_DSA_INDEXER_OP == 1

constexpr uint32_t kGatherThreads = 256u;

struct IndexerKGatherParams {
  const uint8_t* kv_cache_u8;
  const int32_t* block_table;
  const int32_t* cu_seq_lens;
  const int32_t* token_to_seq;
  const int32_t* seq_lens;
  uint8_t* out_k_u8;
  uint8_t* out_scale_u8;

  int64_t kv_block_stride;
  int64_t kv_block_size;
  int64_t bt_stride;
  int64_t max_blocks_per_req;
  int64_t out_k_stride;

  int64_t num_tokens;
  int64_t num_reqs;
  int32_t data_bytes;
  int32_t scale_bytes;
  uint32_t kv_bs_shift;
};

__device__ __forceinline__ uint32_t load_u32_any(const uint8_t* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
    return *reinterpret_cast<const uint32_t*>(src);
  }
  return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
         (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
}

__device__ __forceinline__ uint4 ld_global_u4_l2_256b(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 v;
  asm volatile("ld.global.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ int32_t resolve_gather_src(
    const IndexerKGatherParams& p, int64_t tok, int32_t& tok_off_out) {
  if (tok >= p.num_tokens) {
    return -1;
  }
  const int32_t req = p.token_to_seq[tok];
  if (req < 0 || static_cast<int64_t>(req) >= p.num_reqs) {
    return -1;
  }
  const int32_t seq_start = p.cu_seq_lens[req];
  const int32_t req_len =
      (p.seq_lens != nullptr) ? p.seq_lens[req] : (p.cu_seq_lens[req + 1] - seq_start);
  const int64_t in_seq_pos = tok - static_cast<int64_t>(seq_start);
  if (in_seq_pos < 0 || in_seq_pos >= static_cast<int64_t>(req_len)) {
    return -1;
  }
  int64_t logical_blk = 0;
  int64_t tok_off = 0;
  fast_divmod_nonneg(in_seq_pos, p.kv_block_size, p.kv_bs_shift, logical_blk, tok_off);
  if (logical_blk >= p.max_blocks_per_req) {
    return -1;
  }
  const int32_t phys_blk = p.block_table[static_cast<int64_t>(req) * p.bt_stride + logical_blk];
  tok_off_out = static_cast<int32_t>(tok_off);
  return phys_blk;
}

// Dedicated zero-spill fast path for 64B (kThreadsPerTok=4, MXFP4 D=128) & 128B (kThreadsPerTok=8, FP8 D=128)
// with 4B scale (zero inner loops, zero stack frame, overlapped data+scale HBM loads).
template <uint32_t kThreadsPerTok>
__global__ void __launch_bounds__(kGatherThreads, 6)
    dsa_indexer_k_gather_vec16_s4_kernel(IndexerKGatherParams p) {
  constexpr uint32_t kToksPerCta = kGatherThreads / kThreadsPerTok;
  const uint32_t tok_in_cta = threadIdx.x / kThreadsPerTok;
  const uint32_t lane_in_tok = threadIdx.x & (kThreadsPerTok - 1u);
  const int src_lane = static_cast<int>((threadIdx.x & 31u) & ~(kThreadsPerTok - 1u));
  const int64_t num_cta_tiles =
      (p.num_tokens + static_cast<int64_t>(kToksPerCta) - 1) / static_cast<int64_t>(kToksPerCta);

  pdl_wait();
  pdl_launch_dependents();

  for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < num_cta_tiles;
       tile += static_cast<int64_t>(gridDim.x)) {
    const int64_t tok =
        tile * static_cast<int64_t>(kToksPerCta) + static_cast<int64_t>(tok_in_cta);
    int32_t phys_blk = -1;
    int32_t tok_off_i32 = 0;
    if (lane_in_tok == 0u) {
      phys_blk = resolve_gather_src(p, tok, tok_off_i32);
    }
    phys_blk = __shfl_sync(0xffffffffu, phys_blk, src_lane);
    tok_off_i32 = __shfl_sync(0xffffffffu, tok_off_i32, src_lane);

    if (phys_blk < 0) {
      continue;
    }

    const int64_t tok_off = static_cast<int64_t>(tok_off_i32);
    const uint8_t* src_block = p.kv_cache_u8 + static_cast<int64_t>(phys_blk) * p.kv_block_stride;
    const uint4* src_k =
        reinterpret_cast<const uint4*>(src_block + tok_off * static_cast<int64_t>(kThreadsPerTok * 16u));
    uint4* dst_k = reinterpret_cast<uint4*>(p.out_k_u8 + tok * p.out_k_stride);

    const uint4 k_val = ld_global_u4_l2_256b(src_k + lane_in_tok);
    uint32_t s_val = 0u;
    if (lane_in_tok == 0u) {
      const uint8_t* src_s =
          src_block + p.kv_block_size * static_cast<int64_t>(kThreadsPerTok * 16u) + tok_off * 4;
      s_val = *reinterpret_cast<const uint32_t*>(src_s);
    }
    dst_k[lane_in_tok] = k_val;
    if (lane_in_tok == 0u) {
      *reinterpret_cast<uint32_t*>(p.out_scale_u8 + tok * 4) = s_val;
    }
  }
}

template <uint32_t kThreadsPerTok>
__global__ void __launch_bounds__(kGatherThreads)
    dsa_indexer_k_gather_vec16_loop_kernel(IndexerKGatherParams p) {
  constexpr uint32_t kToksPerCta = kGatherThreads / kThreadsPerTok;
  const uint32_t tok_in_cta = threadIdx.x / kThreadsPerTok;
  const uint32_t lane_in_tok = threadIdx.x & (kThreadsPerTok - 1u);
  const int src_lane = static_cast<int>((threadIdx.x & 31u) & ~(kThreadsPerTok - 1u));
  const int64_t num_cta_tiles =
      (p.num_tokens + static_cast<int64_t>(kToksPerCta) - 1) / static_cast<int64_t>(kToksPerCta);
  const int32_t n_vec = p.data_bytes >> 4;

  pdl_wait();
  pdl_launch_dependents();

  for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < num_cta_tiles;
       tile += static_cast<int64_t>(gridDim.x)) {
    const int64_t tok =
        tile * static_cast<int64_t>(kToksPerCta) + static_cast<int64_t>(tok_in_cta);
    int32_t phys_blk = -1;
    int32_t tok_off_i32 = 0;
    if (lane_in_tok == 0u) {
      phys_blk = resolve_gather_src(p, tok, tok_off_i32);
    }
    phys_blk = __shfl_sync(0xffffffffu, phys_blk, src_lane);
    tok_off_i32 = __shfl_sync(0xffffffffu, tok_off_i32, src_lane);

    if (phys_blk < 0) {
      continue;
    }

    const int64_t tok_off = static_cast<int64_t>(tok_off_i32);
    const uint8_t* src_block = p.kv_cache_u8 + static_cast<int64_t>(phys_blk) * p.kv_block_stride;
    const uint4* src_k = reinterpret_cast<const uint4*>(src_block + tok_off * p.data_bytes);
    uint4* dst_k = reinterpret_cast<uint4*>(p.out_k_u8 + tok * p.out_k_stride);

    for (int32_t v = static_cast<int32_t>(lane_in_tok); v < n_vec;
         v += static_cast<int32_t>(kThreadsPerTok)) {
      dst_k[v] = ld_global_u4_l2_256b(src_k + v);
    }
    const uint8_t* src_s = src_block + p.kv_block_size * p.data_bytes + tok_off * p.scale_bytes;
    uint8_t* dst_s = p.out_scale_u8 + tok * p.scale_bytes;
    if (p.scale_bytes == 4) {
      if (lane_in_tok == 0u) {
        store_u32_any(dst_s, load_u32_any(src_s));
      }
    } else {
      for (int32_t s = static_cast<int32_t>(lane_in_tok); s < p.scale_bytes;
           s += static_cast<int32_t>(kThreadsPerTok)) {
        dst_s[s] = src_s[s];
      }
    }
  }
}

__global__ void __launch_bounds__(kGatherThreads)
    dsa_indexer_k_gather_general_kernel(IndexerKGatherParams p) {
  constexpr uint32_t kThreadsPerTok = 8u;
  constexpr uint32_t kToksPerCta = kGatherThreads / kThreadsPerTok;
  const uint32_t tok_in_cta = threadIdx.x / kThreadsPerTok;
  const uint32_t lane_in_tok = threadIdx.x & (kThreadsPerTok - 1u);
  const int src_lane = static_cast<int>((threadIdx.x & 31u) & ~(kThreadsPerTok - 1u));
  const int64_t num_cta_tiles =
      (p.num_tokens + static_cast<int64_t>(kToksPerCta) - 1) / static_cast<int64_t>(kToksPerCta);

  pdl_wait();
  pdl_launch_dependents();

  for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < num_cta_tiles;
       tile += static_cast<int64_t>(gridDim.x)) {
    const int64_t tok =
        tile * static_cast<int64_t>(kToksPerCta) + static_cast<int64_t>(tok_in_cta);
    int32_t phys_blk = -1;
    int32_t tok_off_i32 = 0;
    if (lane_in_tok == 0u) {
      phys_blk = resolve_gather_src(p, tok, tok_off_i32);
    }
    phys_blk = __shfl_sync(0xffffffffu, phys_blk, src_lane);
    tok_off_i32 = __shfl_sync(0xffffffffu, tok_off_i32, src_lane);

    if (phys_blk < 0) {
      continue;
    }

    const int64_t tok_off = static_cast<int64_t>(tok_off_i32);
    const uint8_t* src_block = p.kv_cache_u8 + static_cast<int64_t>(phys_blk) * p.kv_block_stride;
    const uint8_t* src_k = src_block + tok_off * p.data_bytes;
    uint8_t* dst_k = p.out_k_u8 + tok * p.out_k_stride;

    const bool align4 = ((reinterpret_cast<uintptr_t>(src_k) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst_k) & 3u) == 0u) &&
                        ((p.data_bytes & 3) == 0);
    if (align4) {
      const int32_t n_u32 = p.data_bytes >> 2;
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_k);
      uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_k);
      for (int32_t i = static_cast<int32_t>(lane_in_tok); i < n_u32;
           i += static_cast<int32_t>(kThreadsPerTok)) {
        d32[i] = s32[i];
      }
    } else {
      for (int32_t i = static_cast<int32_t>(lane_in_tok); i < p.data_bytes;
           i += static_cast<int32_t>(kThreadsPerTok)) {
        dst_k[i] = src_k[i];
      }
    }

    const uint8_t* src_s = src_block + p.kv_block_size * p.data_bytes + tok_off * p.scale_bytes;
    uint8_t* dst_s = p.out_scale_u8 + tok * p.scale_bytes;
    for (int32_t s = static_cast<int32_t>(lane_in_tok); s < p.scale_bytes;
         s += static_cast<int32_t>(kThreadsPerTok)) {
      dst_s[s] = src_s[s];
    }
  }
}

void RunDsaIndexerKGather(
    tvm::ffi::TensorView kv_cache_u8,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView cu_seq_lens,
    tvm::ffi::TensorView token_to_seq,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView out_k_u8,
    tvm::ffi::TensorView out_scale_u8,
    int32_t data_bytes,
    int32_t scale_bytes,
    int32_t has_seq_lens) {
  TVM_FFI_ICHECK_EQ(kv_cache_u8.device().device_type, kDLCUDA);
  const int dev_id = kv_cache_u8.device().device_id;

  TVM_FFI_ICHECK(is_u8(kv_cache_u8) && kv_cache_u8.ndim() == 3 && kv_cache_u8.stride(2) == 1);
  TVM_FFI_ICHECK(is_i32(block_table) && block_table.ndim() == 2);
  TVM_FFI_ICHECK(block_table.size(1) == 0 || block_table.stride(1) == 1);
  TVM_FFI_ICHECK(is_i32(cu_seq_lens) && cu_seq_lens.ndim() == 1 && cu_seq_lens.IsContiguous());
  TVM_FFI_ICHECK(is_i32(token_to_seq) && token_to_seq.ndim() == 1 && token_to_seq.IsContiguous());
  TVM_FFI_ICHECK(is_u8(out_k_u8) && out_k_u8.ndim() == 2 && out_k_u8.stride(1) == 1);
  TVM_FFI_ICHECK(is_u8(out_scale_u8) && out_scale_u8.ndim() == 2 && out_scale_u8.IsContiguous());

  const int64_t num_reqs = block_table.size(0);
  const int64_t num_tokens = token_to_seq.size(0);
  TVM_FFI_ICHECK_GE(num_reqs, 0);
  TVM_FFI_ICHECK_EQ(cu_seq_lens.size(0), num_reqs + 1);
  TVM_FFI_ICHECK_GE(num_tokens, 0);
  TVM_FFI_ICHECK_GT(data_bytes, 0);
  TVM_FFI_ICHECK_GT(scale_bytes, 0);
  TVM_FFI_ICHECK_GE(kv_cache_u8.size(0), 1);
  TVM_FFI_ICHECK_GE(kv_cache_u8.size(1), 1);
  TVM_FFI_ICHECK_EQ(kv_cache_u8.size(2), static_cast<int64_t>(data_bytes + scale_bytes));
  TVM_FFI_ICHECK_EQ(out_k_u8.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out_k_u8.size(1), static_cast<int64_t>(data_bytes));
  TVM_FFI_ICHECK_EQ(out_scale_u8.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out_scale_u8.size(1), static_cast<int64_t>(scale_bytes));

  IndexerKGatherParams params{};
  params.kv_cache_u8 = static_cast<const uint8_t*>(kv_cache_u8.data_ptr());
  params.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  params.cu_seq_lens = static_cast<const int32_t*>(cu_seq_lens.data_ptr());
  params.token_to_seq = static_cast<const int32_t*>(token_to_seq.data_ptr());
  if (has_seq_lens != 0) {
    TVM_FFI_ICHECK(is_i32(seq_lens) && seq_lens.ndim() == 1 && seq_lens.IsContiguous());
    TVM_FFI_ICHECK_EQ(seq_lens.size(0), num_reqs);
    params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
  }
  params.out_k_u8 = static_cast<uint8_t*>(out_k_u8.data_ptr());
  params.out_scale_u8 = static_cast<uint8_t*>(out_scale_u8.data_ptr());

  params.kv_block_stride = kv_cache_u8.stride(0);
  params.kv_block_size = kv_cache_u8.size(1);
  params.bt_stride = block_table.stride(0);
  params.max_blocks_per_req = block_table.size(1);
  params.out_k_stride = out_k_u8.stride(0);
  params.num_tokens = num_tokens;
  params.num_reqs = num_reqs;
  params.data_bytes = data_bytes;
  params.scale_bytes = scale_bytes;
  params.kv_bs_shift = compute_pow2_shift(params.kv_block_size);

  if (num_tokens == 0 || num_reqs == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_cached_sm_count(dev_id);
  const int64_t max_blocks = static_cast<int64_t>(sm_count) * 16;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(params.kv_cache_u8) & 15u) == 0u) &&
                         ((static_cast<uint64_t>(params.kv_block_stride) & 15ull) == 0ull) &&
                         ((data_bytes & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(params.out_k_u8) & 15u) == 0u) &&
                         ((static_cast<uint64_t>(params.out_k_stride) & 15ull) == 0ull);
  const bool scale_aligned4 =
      (scale_bytes == 4) && ((reinterpret_cast<uintptr_t>(params.out_scale_u8) & 3u) == 0u);

  cudaLaunchConfig_t cfg{};
  cfg.blockDim = dim3(kGatherThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (aligned16 && data_bytes == 64 && scale_aligned4) {
    constexpr int64_t kToksPerCta = static_cast<int64_t>(kGatherThreads / 4u);
    const int64_t raw_blocks = (num_tokens + kToksPerCta - 1) / kToksPerCta;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_indexer_k_gather_vec16_s4_kernel<4u>, params));
  } else if (aligned16 && data_bytes == 128 && scale_aligned4) {
    constexpr int64_t kToksPerCta = static_cast<int64_t>(kGatherThreads / 8u);
    const int64_t raw_blocks = (num_tokens + kToksPerCta - 1) / kToksPerCta;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_indexer_k_gather_vec16_s4_kernel<8u>, params));
  } else if (aligned16 && data_bytes <= 64) {
    constexpr int64_t kToksPerCta = static_cast<int64_t>(kGatherThreads / 4u);
    const int64_t raw_blocks = (num_tokens + kToksPerCta - 1) / kToksPerCta;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_indexer_k_gather_vec16_loop_kernel<4u>, params));
  } else if (aligned16) {
    constexpr int64_t kToksPerCta = static_cast<int64_t>(kGatherThreads / 8u);
    const int64_t raw_blocks = (num_tokens + kToksPerCta - 1) / kToksPerCta;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_indexer_k_gather_vec16_loop_kernel<8u>, params));
  } else {
    constexpr int64_t kToksPerCta = static_cast<int64_t>(kGatherThreads / 8u);
    const int64_t raw_blocks = (num_tokens + kToksPerCta - 1) / kToksPerCta;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_indexer_k_gather_general_kernel, params));
  }
}

#endif  // LAOYAO_DSA_INDEXER_OP == 1

// ===========================================================================
// OP 2: dsa_indexer_q_quant_fold (P2-04)
// ===========================================================================

#if LAOYAO_DSA_INDEXER_OP == 2

constexpr float kIdxQFp8Floor = 1.0e-10f;

struct IndexerQQuantParams {
  const __nv_bfloat16* index_q;
  const void* index_weights;
  uint8_t* out_q_u8;
  uint8_t* out_q_scale_u8;
  float* out_weights;

  int64_t q_stride0;
  int64_t q_stride1;
  int64_t w_stride0;
  int64_t w_stride1;

  int64_t num_tokens;
  int64_t num_heads;
  int64_t padded_heads;
  int64_t head_dim;
  int64_t steps_per_cta;

  float weight_scale;
  uint32_t p_shift;
  uint8_t w_is_fp32;
  uint8_t fast_contig_all;
};

__device__ __forceinline__ uint4 load_bf16x8_raw(const __nv_bfloat16* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
    return *reinterpret_cast<const uint4*>(src);
  }
  uint4 out;
  __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i] = src[i];
  }
  return out;
}

__device__ __forceinline__ float bf16x8_amax(const uint4& raw) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const __nv_bfloat162 m0 = __hmax2(__habs2(b2[0]), __habs2(b2[1]));
  const __nv_bfloat162 m1 = __hmax2(__habs2(b2[2]), __habs2(b2[3]));
  const __nv_bfloat162 m = __hmax2(m0, m1);
  const float2 f = __bfloat1622float2(m);
  return fmaxf(f.x, f.y);
}

__device__ __forceinline__ uint32_t pack_bf16x8_to_e2m1x8(const uint4& raw, float inv_scale) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);
  const float2 f2 = __bfloat1622float2(b2[2]);
  const float2 f3 = __bfloat1622float2(b2[3]);
  const uint32_t p0 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f0.x * inv_scale, f0.y * inv_scale));
  const uint32_t p1 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f1.x * inv_scale, f1.y * inv_scale));
  const uint32_t p2 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f2.x * inv_scale, f2.y * inv_scale));
  const uint32_t p3 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f3.x * inv_scale, f3.y * inv_scale));
  return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
}

__device__ __forceinline__ uint2 pack_bf16x8_to_e4m3x8(const uint4& raw, float inv_scale) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);
  const float2 f2 = __bfloat1622float2(b2[2]);
  const float2 f3 = __bfloat1622float2(b2[3]);
  const uint16_t q01 = cvt_f32x2_to_e4m3x2(f0.x * inv_scale, f0.y * inv_scale);
  const uint16_t q23 = cvt_f32x2_to_e4m3x2(f1.x * inv_scale, f1.y * inv_scale);
  const uint16_t q45 = cvt_f32x2_to_e4m3x2(f2.x * inv_scale, f2.y * inv_scale);
  const uint16_t q67 = cvt_f32x2_to_e4m3x2(f3.x * inv_scale, f3.y * inv_scale);
  uint2 res;
  res.x = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
  res.y = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
  return res;
}

// MXFP4 D == 128 fast kernel: 1 thread = 1 full 32-element MXFP4 group!
// Zero warp shuffles for amax, 128-bit LDG.128 loads, 128-bit coalesced STG.128 stores,
// 32B coalesced scale & weight stores, raw uint4 BF16 register caching (~32 regs, 0 spills).
template <uint32_t kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * 32u, 12)
    dsa_indexer_q_quant_mxfp4_d128_kernel(IndexerQQuantParams p) {
  constexpr int64_t kRowsPerStep = static_cast<int64_t>(kWarpsPerCta) * 8;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t head_in_warp = lane >> 2;  // 0..7
  const uint32_t grp_in_head = lane & 3u;   // 0..3

  const int64_t total_rows = p.num_tokens * p.padded_heads;
  const int64_t P = p.padded_heads;
  const int64_t H = p.num_heads;
  const bool fast_all = (p.fast_contig_all != 0u);

  pdl_wait();
  pdl_launch_dependents();

  const int64_t step_start = static_cast<int64_t>(blockIdx.x) * p.steps_per_cta;
  const int64_t step_end = step_start + p.steps_per_cta;

  for (int64_t step = step_start; step < step_end; ++step) {
    const int64_t base_row = step * kRowsPerStep + static_cast<int64_t>(wid) * 8;
    if (base_row >= total_rows) {
      break;
    }
    const int64_t row = base_row + static_cast<int64_t>(head_in_warp);
    if (row < total_rows) {
      if (fast_all) {
        const uint4* q4 =
            reinterpret_cast<const uint4*>(p.index_q + row * 128 + static_cast<int64_t>(grp_in_head) * 32);
        const uint4 r0 = q4[0];
        const uint4 r1 = q4[1];
        const uint4 r2 = q4[2];
        const uint4 r3 = q4[3];

        const float amax =
            fmaxf(fmaxf(bf16x8_amax(r0), bf16x8_amax(r1)), fmaxf(bf16x8_amax(r2), bf16x8_amax(r3)));
        float inv_scale;
        uint8_t ue8m0;
        mxfp4_group_scale(amax, inv_scale, ue8m0);

        const uint4 out_u4 = make_uint4(
            pack_bf16x8_to_e2m1x8(r0, inv_scale),
            pack_bf16x8_to_e2m1x8(r1, inv_scale),
            pack_bf16x8_to_e2m1x8(r2, inv_scale),
            pack_bf16x8_to_e2m1x8(r3, inv_scale));
        reinterpret_cast<uint4*>(p.out_q_u8 + row * 64)[grp_in_head] = out_u4;
        p.out_q_scale_u8[row * 4 + static_cast<int64_t>(grp_in_head)] = ue8m0;
      } else {
        int64_t tok = 0;
        int64_t head = 0;
        fast_divmod_nonneg(row, P, p.p_shift, tok, head);
        if (head < H) {
          const __nv_bfloat16* q_ptr =
              p.index_q + tok * p.q_stride0 + head * p.q_stride1 + static_cast<int64_t>(grp_in_head) * 32;
          const uint4 r0 = load_bf16x8_raw(q_ptr);
          const uint4 r1 = load_bf16x8_raw(q_ptr + 8);
          const uint4 r2 = load_bf16x8_raw(q_ptr + 16);
          const uint4 r3 = load_bf16x8_raw(q_ptr + 24);

          const float amax =
              fmaxf(fmaxf(bf16x8_amax(r0), bf16x8_amax(r1)), fmaxf(bf16x8_amax(r2), bf16x8_amax(r3)));
          float inv_scale;
          uint8_t ue8m0;
          mxfp4_group_scale(amax, inv_scale, ue8m0);

          const uint4 out_u4 = make_uint4(
              pack_bf16x8_to_e2m1x8(r0, inv_scale),
              pack_bf16x8_to_e2m1x8(r1, inv_scale),
              pack_bf16x8_to_e2m1x8(r2, inv_scale),
              pack_bf16x8_to_e2m1x8(r3, inv_scale));
          reinterpret_cast<uint4*>(p.out_q_u8 + row * 64)[grp_in_head] = out_u4;
          p.out_q_scale_u8[row * 4 + static_cast<int64_t>(grp_in_head)] = ue8m0;
        } else {
          reinterpret_cast<uint4*>(p.out_q_u8 + row * 64)[grp_in_head] = make_uint4(0u, 0u, 0u, 0u);
          p.out_q_scale_u8[row * 4 + static_cast<int64_t>(grp_in_head)] = 0u;
        }
      }
    }

    // Coalesced 8-lane weight scaling for all 8 heads in this warp.
    if (lane < 8u) {
      const int64_t wr = base_row + static_cast<int64_t>(lane);
      if (wr < total_rows) {
        if (fast_all) {
          p.out_weights[wr] = load_weight_f32(p.index_weights, wr, p.w_is_fp32) * p.weight_scale;
        } else {
          int64_t wtok = 0;
          int64_t whead = 0;
          fast_divmod_nonneg(wr, P, p.p_shift, wtok, whead);
          if (whead < H) {
            const int64_t w_idx = wtok * p.w_stride0 + whead * p.w_stride1;
            p.out_weights[wr] =
                load_weight_f32(p.index_weights, w_idx, p.w_is_fp32) * p.weight_scale;
          } else {
            p.out_weights[wr] = 0.0f;
          }
        }
      }
    }
  }
}

// FP8 D == 128 fast kernel: 4 heads/warp (8 lanes/head, 16 elems/lane = 2 uint4 LDG.128, 1 uint4 STG.128).
template <uint32_t kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * 32u, 12)
    dsa_indexer_q_quant_fp8_d128_kernel(IndexerQQuantParams p) {
  constexpr int64_t kRowsPerStep = static_cast<int64_t>(kWarpsPerCta) * 4;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t head_in_warp = lane >> 3;  // 0..3
  const uint32_t lane_in_head = lane & 7u;  // 0..7
  const int64_t col = static_cast<int64_t>(lane_in_head) * 16;

  const int64_t total_rows = p.num_tokens * p.padded_heads;
  const int64_t P = p.padded_heads;
  const int64_t H = p.num_heads;
  const bool fast_all = (p.fast_contig_all != 0u);

  pdl_wait();
  pdl_launch_dependents();

  const int64_t step_start = static_cast<int64_t>(blockIdx.x) * p.steps_per_cta;
  const int64_t step_end = step_start + p.steps_per_cta;

  for (int64_t step = step_start; step < step_end; ++step) {
    const int64_t base_row = step * kRowsPerStep + static_cast<int64_t>(wid) * 4;
    if (base_row >= total_rows) {
      break;
    }
    const int64_t row = base_row + static_cast<int64_t>(head_in_warp);
    const bool in_bounds = (row < total_rows);

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
    bool valid_row = false;
    if (fast_all) {
      valid_row = in_bounds;
      if (valid_row) {
        const uint4* q4 = reinterpret_cast<const uint4*>(p.index_q + row * 128 + col);
        r0 = q4[0];
        r1 = q4[1];
      }
    } else if (in_bounds) {
      int64_t tok = 0;
      int64_t head = 0;
      fast_divmod_nonneg(row, P, p.p_shift, tok, head);
      if (head < H) {
        valid_row = true;
        const __nv_bfloat16* q_ptr = p.index_q + tok * p.q_stride0 + head * p.q_stride1 + col;
        r0 = load_bf16x8_raw(q_ptr);
        r1 = load_bf16x8_raw(q_ptr + 8);
      }
    }

    float amax = fmaxf(bf16x8_amax(r0), bf16x8_amax(r1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    float scale, inv_scale;
    uint32_t exp_u8;
    ue8m0_fp8_scale_and_inv(amax, kIdxQFp8Floor, scale, inv_scale, exp_u8);

    if (in_bounds) {
      uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
      if (valid_row) {
        const uint2 lo = pack_bf16x8_to_e4m3x8(r0, inv_scale);
        const uint2 hi = pack_bf16x8_to_e4m3x8(r1, inv_scale);
        out_u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
      }
      reinterpret_cast<uint4*>(p.out_q_u8 + row * 128)[lane_in_head] = out_u4;
    }

    const float h_scale = __shfl_sync(0xffffffffu, scale, static_cast<int>(lane & 3u) * 8);
    if (lane < 4u) {
      const int64_t wr = base_row + static_cast<int64_t>(lane);
      if (wr < total_rows) {
        if (fast_all) {
          p.out_weights[wr] =
              load_weight_f32(p.index_weights, wr, p.w_is_fp32) * h_scale * p.weight_scale;
        } else {
          int64_t wtok = 0;
          int64_t whead = 0;
          fast_divmod_nonneg(wr, P, p.p_shift, wtok, whead);
          if (whead < H) {
            const int64_t w_idx = wtok * p.w_stride0 + whead * p.w_stride1;
            p.out_weights[wr] =
                load_weight_f32(p.index_weights, w_idx, p.w_is_fp32) * h_scale * p.weight_scale;
          } else {
            p.out_weights[wr] = 0.0f;
          }
        }
      }
    }
  }
}

// General head_dim kernel (any D > 0 for FP8, any positive multiple of 32 for MXFP4, any alignment).
template <int32_t kQuantFmt, uint32_t kWarpsPerCta>
__global__ void __launch_bounds__(kWarpsPerCta * 32u)
    dsa_indexer_q_quant_general_kernel(IndexerQQuantParams p) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  const int64_t total_rows = p.num_tokens * p.padded_heads;
  const int64_t stride_rows =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kWarpsPerCta);

  pdl_wait();
  pdl_launch_dependents();

  const int64_t D = p.head_dim;
  const int64_t P = p.padded_heads;
  const int64_t H = p.num_heads;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerCta) +
                     static_cast<int64_t>(wid);
       row < total_rows; row += stride_rows) {
    int64_t tok = 0;
    int64_t head = 0;
    fast_divmod_nonneg(row, P, p.p_shift, tok, head);

    if (head >= H) {
      if constexpr (kQuantFmt == kIdxFmtMxfp4) {
        const int64_t packed_dim = D / 2;
        const int64_t num_groups = D / 32;
        uint8_t* out_q_row = p.out_q_u8 + row * packed_dim;
        uint8_t* out_s_row = p.out_q_scale_u8 + row * num_groups;
        for (int64_t i = static_cast<int64_t>(lane); i < packed_dim; i += 32) {
          out_q_row[i] = 0u;
        }
        for (int64_t g = static_cast<int64_t>(lane); g < num_groups; g += 32) {
          out_s_row[g] = 0u;
        }
      } else {
        uint8_t* out_q_row = p.out_q_u8 + row * D;
        for (int64_t i = static_cast<int64_t>(lane); i < D; i += 32) {
          out_q_row[i] = 0u;
        }
      }
      if (lane == 0u) {
        p.out_weights[row] = 0.0f;
      }
      continue;
    }

    const __nv_bfloat16* q_row = p.index_q + tok * p.q_stride0 + head * p.q_stride1;
    const int64_t w_idx = tok * p.w_stride0 + head * p.w_stride1;

    if constexpr (kQuantFmt == kIdxFmtMxfp4) {
      const int64_t num_groups = D / 32;
      const int64_t packed_dim = D / 2;
      uint8_t* out_q_row = p.out_q_u8 + row * packed_dim;
      uint8_t* out_s_row = p.out_q_scale_u8 + row * num_groups;

      const int64_t hw = static_cast<int64_t>(lane >> 4);
      const int64_t hw_lane = static_cast<int64_t>(lane & 15u);
      const uint32_t hw_mask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;

      for (int64_t g = hw; g < num_groups; g += 2) {
        const int64_t c0 = g * 32 + hw_lane * 2;
        const float x0 = __bfloat162float(q_row[c0]);
        const float x1 = __bfloat162float(q_row[c0 + 1]);

        float amax = fmaxf(fabsf(x0), fabsf(x1));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 16));

        float inv_scale;
        uint8_t ue8m0;
        mxfp4_group_scale(amax, inv_scale, ue8m0);

        out_q_row[g * 16 + hw_lane] = cvt_f32x2_to_e2m1x2(x0 * inv_scale, x1 * inv_scale);
        if (hw_lane == 0) {
          out_s_row[g] = ue8m0;
        }
      }
      if (lane == 0u) {
        p.out_weights[row] = load_weight_f32(p.index_weights, w_idx, p.w_is_fp32) * p.weight_scale;
      }
    } else {
      float local_amax = 0.0f;
      for (int64_t d = static_cast<int64_t>(lane); d < D; d += 32) {
        local_amax = fmaxf(local_amax, fabsf(__bfloat162float(q_row[d])));
      }
      const float amax = warp_reduce_max(local_amax);
      float scale, inv_scale;
      uint32_t exp_u8;
      ue8m0_fp8_scale_and_inv(amax, kIdxQFp8Floor, scale, inv_scale, exp_u8);

      uint8_t* out_q_row = p.out_q_u8 + row * D;
      for (int64_t d = static_cast<int64_t>(lane); d < D; d += 32) {
        out_q_row[d] = cvt_f32_to_e4m3(__bfloat162float(q_row[d]) * inv_scale);
      }
      if (lane == 0u) {
        p.out_weights[row] =
            load_weight_f32(p.index_weights, w_idx, p.w_is_fp32) * scale * p.weight_scale;
      }
    }
  }
}

void RunDsaIndexerQQuantFold(
    tvm::ffi::TensorView index_q,
    tvm::ffi::TensorView index_weights,
    tvm::ffi::TensorView out_q_u8,
    tvm::ffi::TensorView out_q_scale_u8,
    tvm::ffi::TensorView out_weights,
    double weight_scale,
    int32_t quant_fmt) {
  TVM_FFI_ICHECK_EQ(index_q.device().device_type, kDLCUDA);
  const int dev_id = index_q.device().device_id;

  TVM_FFI_ICHECK(is_bf16(index_q) && index_q.ndim() == 3 && index_q.stride(2) == 1);
  TVM_FFI_ICHECK((is_bf16(index_weights) || is_fp32(index_weights)) && index_weights.ndim() == 2);
  TVM_FFI_ICHECK(is_u8(out_q_u8) && out_q_u8.ndim() == 3 && out_q_u8.IsContiguous());
  TVM_FFI_ICHECK(is_fp32(out_weights) && out_weights.ndim() == 2 && out_weights.IsContiguous());
  TVM_FFI_ICHECK(quant_fmt == kIdxFmtFp8E4M3 || quant_fmt == kIdxFmtMxfp4);

  const int64_t T = index_q.size(0);
  const int64_t H = index_q.size(1);
  const int64_t D = index_q.size(2);
  const int64_t P = out_q_u8.size(1);

  TVM_FFI_ICHECK_GE(T, 0);
  TVM_FFI_ICHECK_GE(H, 1);
  TVM_FFI_ICHECK_GE(P, H);
  TVM_FFI_ICHECK_GT(D, 0);
  TVM_FFI_ICHECK_EQ(index_weights.size(0), T);
  TVM_FFI_ICHECK_EQ(index_weights.size(1), H);
  TVM_FFI_ICHECK_EQ(out_q_u8.size(0), T);
  TVM_FFI_ICHECK_EQ(out_weights.size(0), T);
  TVM_FFI_ICHECK_EQ(out_weights.size(1), P);

  IndexerQQuantParams params{};
  params.index_q = static_cast<const __nv_bfloat16*>(index_q.data_ptr());
  params.index_weights = index_weights.data_ptr();
  params.out_q_u8 = static_cast<uint8_t*>(out_q_u8.data_ptr());
  params.out_weights = static_cast<float*>(out_weights.data_ptr());

  params.q_stride0 = index_q.stride(0);
  params.q_stride1 = index_q.stride(1);
  params.w_stride0 = index_weights.stride(0);
  params.w_stride1 = index_weights.stride(1);

  params.num_tokens = T;
  params.num_heads = H;
  params.padded_heads = P;
  params.head_dim = D;
  params.weight_scale = static_cast<float>(weight_scale);
  params.p_shift = compute_pow2_shift(P);
  params.w_is_fp32 = is_fp32(index_weights) ? 1u : 0u;
  params.fast_contig_all =
      (P == H && index_q.stride(1) == D && index_q.stride(0) == H * D &&
       index_weights.stride(1) == 1 && index_weights.stride(0) == H &&
       ((reinterpret_cast<uintptr_t>(params.index_q) & 15u) == 0u))
          ? 1u
          : 0u;

  if (quant_fmt == kIdxFmtMxfp4) {
    TVM_FFI_ICHECK_EQ(D % 32, 0);
    TVM_FFI_ICHECK_EQ(out_q_u8.size(2), D / 2);
    TVM_FFI_ICHECK(is_u8(out_q_scale_u8) && out_q_scale_u8.ndim() == 3 && out_q_scale_u8.IsContiguous());
    TVM_FFI_ICHECK_EQ(out_q_scale_u8.size(0), T);
    TVM_FFI_ICHECK_EQ(out_q_scale_u8.size(1), P);
    TVM_FFI_ICHECK_EQ(out_q_scale_u8.size(2), D / 32);
    params.out_q_scale_u8 = static_cast<uint8_t*>(out_q_scale_u8.data_ptr());
  } else {
    TVM_FFI_ICHECK_EQ(out_q_u8.size(2), D);
  }

  if (T == 0) {
    return;
  }

  const bool out_aligned16 = ((reinterpret_cast<uintptr_t>(params.out_q_u8) & 15u) == 0u);
  const int64_t total_rows = T * P;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_cached_sm_count(dev_id);

  cudaLaunchConfig_t cfg{};
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (D == 128 && out_aligned16) {
    if (quant_fmt == kIdxFmtMxfp4) {
      if (total_rows <= 512) {
        constexpr int64_t kRowsPerStep = 8;  // 1 warp = 8 heads/CTA
        const int64_t blocks = (total_rows + kRowsPerStep - 1) / kRowsPerStep;
        params.steps_per_cta = 1;
        cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
        cfg.blockDim = dim3(32u, 1u, 1u);
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_mxfp4_d128_kernel<1u>, params));
      } else {
        constexpr int64_t kRowsPerStep = 32;  // 4 warps = 32 heads/step
        const int64_t total_steps = (total_rows + kRowsPerStep - 1) / kRowsPerStep;
        const int64_t max_blocks = static_cast<int64_t>(sm_count) * 16;
        const int64_t steps_per_cta = (total_steps + max_blocks - 1) / max_blocks;
        const int64_t blocks = (total_steps + steps_per_cta - 1) / steps_per_cta;
        params.steps_per_cta = steps_per_cta;
        cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
        cfg.blockDim = dim3(128u, 1u, 1u);
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_mxfp4_d128_kernel<4u>, params));
      }
    } else {
      if (total_rows <= 512) {
        constexpr int64_t kRowsPerStep = 4;  // 1 warp = 4 heads/CTA
        const int64_t blocks = (total_rows + kRowsPerStep - 1) / kRowsPerStep;
        params.steps_per_cta = 1;
        cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
        cfg.blockDim = dim3(32u, 1u, 1u);
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_fp8_d128_kernel<1u>, params));
      } else {
        constexpr int64_t kRowsPerStep = 16;  // 4 warps = 16 heads/step
        const int64_t total_steps = (total_rows + kRowsPerStep - 1) / kRowsPerStep;
        const int64_t max_blocks = static_cast<int64_t>(sm_count) * 16;
        const int64_t steps_per_cta = (total_steps + max_blocks - 1) / max_blocks;
        const int64_t blocks = (total_steps + steps_per_cta - 1) / steps_per_cta;
        params.steps_per_cta = steps_per_cta;
        cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
        cfg.blockDim = dim3(128u, 1u, 1u);
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_fp8_d128_kernel<4u>, params));
      }
    }
    return;
  }

  if (total_rows <= 512) {
    cfg.gridDim = dim3(static_cast<uint32_t>(total_rows), 1u, 1u);
    cfg.blockDim = dim3(32u, 1u, 1u);
    if (quant_fmt == kIdxFmtMxfp4) {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_general_kernel<kIdxFmtMxfp4, 1u>, params));
    } else {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_general_kernel<kIdxFmtFp8E4M3, 1u>, params));
    }
  } else {
    const int64_t raw_blocks = (total_rows + 3) / 4;
    const int64_t max_blocks = static_cast<int64_t>(sm_count) * 8;
    const int64_t blocks = (raw_blocks < max_blocks) ? raw_blocks : max_blocks;
    cfg.gridDim = dim3(static_cast<uint32_t>(blocks), 1u, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    if (quant_fmt == kIdxFmtMxfp4) {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_general_kernel<kIdxFmtMxfp4, 4u>, params));
    } else {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dsa_indexer_q_quant_general_kernel<kIdxFmtFp8E4M3, 4u>, params));
    }
  }
}

#endif  // LAOYAO_DSA_INDEXER_OP == 2

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_DSA_INDEXER_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaIndexerKQuantInsert);
#elif LAOYAO_DSA_INDEXER_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaIndexerKGather);
#elif LAOYAO_DSA_INDEXER_OP == 2
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaIndexerQQuantFold);
#else
#error "Invalid LAOYAO_DSA_INDEXER_OP value (expected 0, 1, or 2)"
#endif
