// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for DSpark Sampling:
//   1. `gumbel_noised_argmax` (LAOYAO_DSPARK_OP=1, LAOYAO_DSPARK_LOGITS_BF16=0/1)
//      Exact Murmur3 32-bit Gumbel-max argmax matching vLLM `v1/worker/gpu/sample/gumbel.py`:
//      - Same Murmur3 constants, request-wide prefix hoisting, 32-bit uniform conversion,
//        exact degree-8 Horner `_log1p_neg_stable(u)` and `-logf(-log1p_neg_stable(u))`.
//      - Exact greedy path for `temperature <= 0` or NaN; NaN logits -> `-inf`;
//        strict lowest-index tie break via order-preserving 64-bit `(ordered_f32, ~idx)`.
//      - 256-bit/128-bit vectorized loads (`v8.u32` / `v4.u32`) + arbitrary-`V` scalar tail.
//      - Lock-free PDL-chained 2-stage Split-V for `B <= 512` (targeting ~1024 CTAs) and 1-CTA/row for `B > 512`.
//   2. `dspark_rejection_sample`:
//      - `mode="greedy"` (LAOYAO_DSPARK_OP=2): 1-launch prefix verification (`draft == target`,
//        `-1` draft rejected, recovery or bonus emit, `-1` tail padding).
//      - `mode="logits"` (LAOYAO_DSPARK_OP=3): zero probability materialization; PDL-chained
//        Split-V online-softmax stats + 1-warp acceptance + Split-V Gumbel residual/bonus
//        resampling supporting mixed greedy (`temp==0`) & stochastic (`temp>0`) rows,
//        optional `draft_logits` (or one-hot draft), BF16/FP32 target & draft independently.
//      - `mode="probs"`  (LAOYAO_DSPARK_OP=4): 1-launch probability-ratio acceptance +
//        Split-V Gumbel residual/bonus resampling directly from BF16/FP32 probabilities.
//
// Zero shape whitelists (arbitrary B >= 0, V >= 1, K_max >= 0), zero libtorch,
// TVMFFIEnvGetStream + CUDADeviceGuard, 100% CUDA Graph safe.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_DSPARK_OP
#error "LAOYAO_DSPARK_OP must be defined (1=gumbel_argmax, 2=rej_greedy, 3=rej_logits, 4=rej_probs)"
#endif

namespace {

[[maybe_unused]] constexpr int32_t kBlockThreads = 256;
[[maybe_unused]] constexpr int32_t kNumWarps = kBlockThreads / 32;
[[maybe_unused]] constexpr int64_t kDraftNoiseSalt = 1ll << 30;
[[maybe_unused]] constexpr uint32_t kAcceptDomain = 0x52454A43u;  // "REJC": disjoint from Gumbel domain 0

// ---------------------------------------------------------------------------
// Host / Device Utilities, PDL, Murmur3 PRNG & Reduction Primitives
// ---------------------------------------------------------------------------

[[maybe_unused]] __host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

[[maybe_unused]] __host__ __forceinline__ uint64_t align256_u64(uint64_t n) {
  return (n + 255ull) & ~255ull;
}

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

[[maybe_unused]] inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_f32(const tvm::ffi::TensorView& t) {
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

[[maybe_unused]] __device__ __forceinline__ int32_t load_token_id(
    const void* ptr, int64_t offset, bool is_64) {
  return is_64 ? static_cast<int32_t>(static_cast<const int64_t*>(ptr)[offset])
               : static_cast<const int32_t*>(ptr)[offset];
}

[[maybe_unused]] __device__ __forceinline__ int64_t load_pos_i64(
    const void* ptr, int64_t offset, bool is_64) {
  return is_64 ? static_cast<const int64_t*>(ptr)[offset]
               : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[offset]);
}

#if LAOYAO_DSPARK_OP != 2

[[maybe_unused]] constexpr float kLog2e = 1.4426950408889634f;
[[maybe_unused]] constexpr float kGumbelMaxBound = 23.0f;
[[maybe_unused]] constexpr float kLn2Upper = 0.693148f;
[[maybe_unused]] constexpr float kGumbelClzOffset = 0.713148f;  // kLn2Upper + 0.02f
[[maybe_unused]] constexpr float kProbBitLnScale = 8.2629583e-08f;  // 2^-23 * ln(2)
[[maybe_unused]] constexpr float kProbClzOffset = 0.776f;  // 0.060 + kGumbelClzOffset + 0.002f margin

struct u32x8 {
  uint32_t v[8];
};

[[maybe_unused]] __device__ __forceinline__ u32x8 load_u32x8_l2(const void* ptr) {
  u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
        "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
      : "l"(ptr));
#else
  const uint4 a = *reinterpret_cast<const uint4*>(ptr);
  const uint4 b = *(reinterpret_cast<const uint4*>(ptr) + 1);
  out.v[0] = a.x;
  out.v[1] = a.y;
  out.v[2] = a.z;
  out.v[3] = a.w;
  out.v[4] = b.x;
  out.v[5] = b.y;
  out.v[6] = b.z;
  out.v[7] = b.w;
#endif
  return out;
}

[[maybe_unused]] __device__ __forceinline__ uint4 load_u32x4_l2(const void* ptr) {
  uint4 out;
  asm volatile(
      "ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr));
  return out;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t max_bf16x2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

[[maybe_unused]] __device__ __forceinline__ float fast_ex2_f32(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

[[maybe_unused]] __device__ __forceinline__ void unpack_bf16x2_u32(
    uint32_t w, float& lo, float& hi) {
  lo = __uint_as_float(w << 16);
  hi = __uint_as_float(w & 0xFFFF0000u);
}

[[maybe_unused]] __device__ __forceinline__ float max_bf16x2_to_f32(uint32_t w) {
  float lo, hi;
  unpack_bf16x2_u32(w, lo, hi);
  return fmaxf(lo, hi);
}

[[maybe_unused]] __device__ __forceinline__ float vec8_bf16_max(const u32x8& vec) {
  uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
  uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
  uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
  uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
  m0 = max_bf16x2_u32(m0, m1);
  m2 = max_bf16x2_u32(m2, m3);
  return max_bf16x2_to_f32(max_bf16x2_u32(m0, m2));
}

[[maybe_unused]] __device__ __forceinline__ float vec8_f32_max(const u32x8& vec) {
  float m0 = fmaxf(__uint_as_float(vec.v[0]), __uint_as_float(vec.v[1]));
  float m1 = fmaxf(__uint_as_float(vec.v[2]), __uint_as_float(vec.v[3]));
  float m2 = fmaxf(__uint_as_float(vec.v[4]), __uint_as_float(vec.v[5]));
  float m3 = fmaxf(__uint_as_float(vec.v[6]), __uint_as_float(vec.v[7]));
  return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

[[maybe_unused]] __device__ __forceinline__ float vec4_bf16_max(const uint4& vec) {
  return max_bf16x2_to_f32(
      max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w)));
}

[[maybe_unused]] __device__ __forceinline__ float vec4_f32_max(const uint4& vec) {
  return fmaxf(
      fmaxf(__uint_as_float(vec.x), __uint_as_float(vec.y)),
      fmaxf(__uint_as_float(vec.z), __uint_as_float(vec.w)));
}

template <bool kBf16>
[[maybe_unused]] __device__ __forceinline__ float load_elem_f32(const void* row_ptr, int32_t idx) {
  if constexpr (kBf16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(row_ptr)[idx]);
  } else {
    return static_cast<const float*>(row_ptr)[idx];
  }
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
  return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = murmur3_rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = murmur3_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_prefix(
    int64_t seed, int64_t pos, uint32_t domain = 0u) {
  const uint64_t su = static_cast<uint64_t>(seed);
  const uint64_t pu = static_cast<uint64_t>(pos);
  uint32_t h = domain;
  h = murmur3_mix(h, static_cast<uint32_t>(su & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>(pu & 0xFFFFFFFFull));
  return h;
}

__device__ __forceinline__ uint32_t murmur3_finish(uint32_t h_prefix, uint32_t offset) {
  uint32_t h = murmur3_mix(h_prefix, offset);
  return murmur3_fmix32(h ^ 16u);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t murmur3_finish_mul(
    uint32_t h_prefix, uint32_t mul_offset) {
  uint32_t k = murmur3_rotl32(mul_offset, 15);
  k *= 0x1B873593u;
  uint32_t h = h_prefix ^ k;
  h = murmur3_rotl32(h, 13);
  h = h * 5u + 0xE6546B64u;
  return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ float uniform32_from_r(uint32_t r) {
  const int32_t hi16 = static_cast<int32_t>(r >> 16);
  const int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
  return static_cast<float>(hi16) * 1.52587890625e-05f +
         (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

[[maybe_unused]] __device__ __forceinline__ float murmur3_uniform32_from_prefix(
    uint32_t h_prefix, uint32_t offset) {
  return uniform32_from_r(murmur3_finish(h_prefix, offset));
}

__device__ __forceinline__ float log1p_neg_stable(float value) {
  if (value < 0.25f) {
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + value * p;
    p = 1.0f / 6.0f + value * p;
    p = 1.0f / 5.0f + value * p;
    p = 1.0f / 4.0f + value * p;
    p = 1.0f / 3.0f + value * p;
    p = 1.0f / 2.0f + value * p;
    p = 1.0f + value * p;
    return -value * p;
  }
  return logf(fmaxf(1.0f - value, 5.960464477539063e-08f));
}

[[maybe_unused]] __device__ __noinline__ float gumbel_noise_from_r_slow(uint32_t r) {
  const float u = uniform32_from_r(r);
  return -logf(-log1p_neg_stable(u));
}

[[maybe_unused]] __device__ __forceinline__ float gumbel_noise_from_r(uint32_t r) {
  return gumbel_noise_from_r_slow(r);
}

[[maybe_unused]] __device__ __forceinline__ float gumbel_noise_from_prefix(
    uint32_t h_prefix, uint32_t offset) {
  return gumbel_noise_from_r_slow(murmur3_finish(h_prefix, offset));
}

// Provable strict upper bound on gumbel_noise_from_r(r) for all uint32 r:
// u = (r + 0.5)*2^-32 > 2^-(clz(r)+1), -log1p_neg_stable(u) >= u -> gumbel < (clz(r)+1)*ln(2).
[[maybe_unused]] __device__ __forceinline__ float gumbel_clz_bound(uint32_t r) {
  return fmaf(static_cast<float>(__clz(r)), kLn2Upper, kGumbelClzOffset);
}

[[maybe_unused]] __device__ __forceinline__ float compute_thresh_lo(float thresh) {
  return isfinite(thresh) ? (thresh - fmaxf(fabsf(thresh) * 1e-4f, 1e-3f)) : thresh;
}

[[maybe_unused]] __device__ __forceinline__ float warp_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

[[maybe_unused]] __device__ __forceinline__ float warp_max_f32(float val);

[[maybe_unused]] __device__ __forceinline__ float block_max_f32(float val, float* smem_f32) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const float wmax = warp_max_f32(val);
  if (lane == 0) smem_f32[wid] = wmax;
  __syncthreads();
  if (wid == 0) {
    float cur = (lane < kNumWarps) ? smem_f32[lane] : -INFINITY;
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
      if (other > cur) cur = other;
    }
    if (lane == 0) smem_f32[0] = cur;
  }
  __syncthreads();
  return smem_f32[0];
}

__device__ __forceinline__ uint64_t pack_val_idx(float val, int32_t idx) {
  if (isnan(val)) val = -INFINITY;
  val = val + 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t u = __float_as_uint(val);
  const uint32_t sign_mask = 0u - (u >> 31);
  const uint32_t ordered = u ^ (sign_mask | 0x80000000u);
  const uint32_t inv_idx = static_cast<uint32_t>(idx) ^ 0xFFFFFFFFu;
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(inv_idx);
}

[[maybe_unused]] __device__ __forceinline__ uint64_t pack_fallback_val_idx(float val, int32_t idx) {
  if (isnan(val)) val = -INFINITY;
  val = val + 0.0f;
  const uint32_t u = __float_as_uint(val);
  const uint32_t sign_mask = 0u - (u >> 31);
  const uint32_t ordered = u ^ (sign_mask | 0x80000000u);
  // 3-tier total order in uint64_t high 32 bits:
  //   [0x00800000 .. 0xFF800000] : valid finite/+inf residual (pack_val_idx)
  //   [0x00000002 .. 0x00400001] : degenerate surviving target fallback (t_val > -inf, res == -inf)
  //   0x00000001                 : masked -inf/NaN token
  //   0x00000000                 : empty split
  const uint32_t tag = 2u + (ordered >> 10);
  const uint32_t inv_idx = static_cast<uint32_t>(idx) ^ 0xFFFFFFFFu;
  return (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(inv_idx);
}

__device__ __forceinline__ int32_t unpack_idx(uint64_t packed) {
  return static_cast<int32_t>(static_cast<uint32_t>(packed & 0xFFFFFFFFull) ^ 0xFFFFFFFFu);
}

[[maybe_unused]] __device__ __forceinline__ float warp_max_f32(float val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t val) {
  unsigned long long cur = static_cast<unsigned long long>(val);
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
    if (other > cur) cur = other;
  }
  return static_cast<uint64_t>(cur);
}

__device__ __forceinline__ uint64_t block_max_u64(uint64_t val, uint64_t* smem_warp) {
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  uint64_t wmax = warp_max_u64(val);
  if (lane == 0) smem_warp[wid] = wmax;
  __syncthreads();
  uint64_t out = 0ull;
  if (wid == 0) {
    uint64_t x = (lane < kNumWarps) ? smem_warp[lane] : 0ull;
    unsigned long long cur = static_cast<unsigned long long>(x);
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
      if (other > cur) cur = other;
    }
    out = static_cast<uint64_t>(cur);
  }
  return out;
}

__device__ __forceinline__ void update_best(
    float score, int32_t idx, float& best_val, int32_t& best_idx) {
  if (isnan(score)) score = -INFINITY;
  if (score > best_val || (score == best_val && idx < best_idx)) {
    best_val = score;
    best_idx = idx;
  }
}

__device__ __forceinline__ void split_range_aligned16(
    int32_t V, int32_t splits, int32_t split_id, int32_t& v_start, int32_t& v_end) {
  int32_t chunk = (((V + splits - 1) / splits) + 15) & ~15;
  v_start = split_id * chunk;
  if (v_start > V) v_start = V;
  v_end = v_start + chunk;
  if (v_end > V) v_end = V;
}

#if LAOYAO_DSPARK_OP == 1 || LAOYAO_DSPARK_OP == 3

template <bool kBf16>
__device__ __forceinline__ uint64_t scan_row_greedy_argmax(
    const void* row_ptr, int32_t v_start, int32_t v_end) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float best_val = -INFINITY;
  int32_t best_idx = INT_MAX;
  if constexpr (kBf16) {
    const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16 * kBlockThreads) {
      const int32_t n_vec = (v_end - v_start) / 16;
      const int32_t n_pairs = n_vec / (2 * kBlockThreads);
      int32_t vi = tid;
      for (int32_t p_it = 0; p_it < n_pairs; ++p_it) {
        const int32_t base0 = v_start + vi * 16;
        const int32_t base1 = base0 + kBlockThreads * 16;
        const u32x8 vec0 = load_u32x8_l2(p + base0);
        const u32x8 vec1 = load_u32x8_l2(p + base1);
        const float vmax0 = vec8_bf16_max(vec0);
        const float vmax1 = vec8_bf16_max(vec1);
        if (__builtin_expect(vmax0 > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t w = 0; w < 8; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(vec0.v[w], f0, f1);
            update_best(f0, base0 + 2 * w, best_val, best_idx);
            update_best(f1, base0 + 2 * w + 1, best_val, best_idx);
          }
        }
        if (__builtin_expect(vmax1 > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t w = 0; w < 8; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(vec1.v[w], f0, f1);
            update_best(f0, base1 + 2 * w, best_val, best_idx);
            update_best(f1, base1 + 2 * w + 1, best_val, best_idx);
          }
        }
        vi += 2 * kBlockThreads;
      }
      for (; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 16;
        const u32x8 vec = load_u32x8_l2(p + base);
        const float vmax = vec8_bf16_max(vec);
        if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t w = 0; w < 8; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(vec.v[w], f0, f1);
            update_best(f0, base + 2 * w, best_val, best_idx);
            update_best(f1, base + 2 * w + 1, best_val, best_idx);
          }
        }
      }
      vec_end = v_start + n_vec * 16;
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 8;
        const uint4 vec = load_u32x4_l2(p + base);
        uint32_t m0 = max_bf16x2_u32(vec.x, vec.y);
        uint32_t m1 = max_bf16x2_u32(vec.z, vec.w);
        const float vmax = max_bf16x2_to_f32(max_bf16x2_u32(m0, m1));
        if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
          const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
          for (int32_t w = 0; w < 4; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(words[w], f0, f1);
            update_best(f0, base + 2 * w, best_val, best_idx);
            update_best(f1, base + 2 * w + 1, best_val, best_idx);
          }
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      update_best(__bfloat162float(p[i]), i, best_val, best_idx);
    }
  } else {
    const float* p = static_cast<const float*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8 * kBlockThreads) {
      const int32_t n_vec = (v_end - v_start) / 8;
      const int32_t n_pairs = n_vec / (2 * kBlockThreads);
      int32_t vi = tid;
      for (int32_t p_it = 0; p_it < n_pairs; ++p_it) {
        const int32_t base0 = v_start + vi * 8;
        const int32_t base1 = base0 + kBlockThreads * 8;
        const u32x8 vec0 = load_u32x8_l2(p + base0);
        const u32x8 vec1 = load_u32x8_l2(p + base1);
        const float vmax0 = vec8_f32_max(vec0);
        const float vmax1 = vec8_f32_max(vec1);
        if (__builtin_expect(vmax0 > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            update_best(__uint_as_float(vec0.v[k]), base0 + k, best_val, best_idx);
          }
        }
        if (__builtin_expect(vmax1 > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            update_best(__uint_as_float(vec1.v[k]), base1 + k, best_val, best_idx);
          }
        }
        vi += 2 * kBlockThreads;
      }
      for (; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 8;
        const u32x8 vec = load_u32x8_l2(p + base);
        const float vmax = vec8_f32_max(vec);
        if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            update_best(__uint_as_float(vec.v[k]), base + k, best_val, best_idx);
          }
        }
      }
      vec_end = v_start + n_vec * 8;
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 4;
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 4;
        const uint4 vec = load_u32x4_l2(p + base);
        const float f0 = __uint_as_float(vec.x);
        const float f1 = __uint_as_float(vec.y);
        const float f2 = __uint_as_float(vec.z);
        const float f3 = __uint_as_float(vec.w);
        const float vmax = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
        if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
          update_best(f0, base + 0, best_val, best_idx);
          update_best(f1, base + 1, best_val, best_idx);
          update_best(f2, base + 2, best_val, best_idx);
          update_best(f3, base + 3, best_val, best_idx);
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      update_best(p[i], i, best_val, best_idx);
    }
  }
  return (best_idx == INT_MAX) ? 0ull : pack_val_idx(best_val, best_idx);
}

#endif  // LAOYAO_DSPARK_OP == 1 || LAOYAO_DSPARK_OP == 3

#endif  // LAOYAO_DSPARK_OP != 2

#if LAOYAO_DSPARK_OP == 3

struct OnlineSoftmax {
  float m;
  float s;
};

__device__ __forceinline__ void online_update(OnlineSoftmax& st, float x) {
  if (isnan(x)) return;
  if (x > st.m) {
    st.s = (st.s > 0.0f) ? (st.s * expf(st.m - x) + 1.0f) : 1.0f;
    st.m = x;
  } else if (x == st.m && st.m > -INFINITY) {
    st.s += 1.0f;
  } else if (x > -INFINITY) {
    st.s += expf(x - st.m);
  }
}

__device__ __forceinline__ OnlineSoftmax warp_reduce_softmax(OnlineSoftmax st) {
  const float m = warp_max_f32(st.m);
  if (!(m > -INFINITY)) return OnlineSoftmax{-INFINITY, 0.0f};
  float s = 0.0f;
  if (isinf(m)) {
    s = (st.m == m) ? st.s : 0.0f;
  } else if (st.s > 0.0f) {
    s = (st.m == m) ? st.s : (st.s * fast_ex2_f32((st.m - m) * kLog2e));
  }
  return OnlineSoftmax{m, warp_sum_f32(s)};
}

__device__ __forceinline__ OnlineSoftmax block_reduce_softmax(
    OnlineSoftmax st, float* smem_m, float* smem_s) {
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  OnlineSoftmax wst = warp_reduce_softmax(st);
  if (lane == 0) {
    smem_m[wid] = wst.m;
    smem_s[wid] = wst.s;
  }
  __syncthreads();
  OnlineSoftmax out{-INFINITY, 0.0f};
  if (wid == 0) {
    const float cur_m = (lane < kNumWarps) ? smem_m[lane] : -INFINITY;
    const float cur_s = (lane < kNumWarps) ? smem_s[lane] : 0.0f;
    float m = cur_m;
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      const float om = __shfl_xor_sync(0xFFFFFFFFu, m, offset);
      if (om > m) m = om;
    }
    if (m > -INFINITY) {
      float s = 0.0f;
      if (isinf(m)) {
        s = (cur_m == m) ? cur_s : 0.0f;
      } else if (cur_s > 0.0f) {
        s = (cur_m == m) ? cur_s : (cur_s * fast_ex2_f32((cur_m - m) * kLog2e));
      }
#pragma unroll
      for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
      }
      out = OnlineSoftmax{m, s};
    }
  }
  return out;
}

__device__ __forceinline__ float safe_log_prob(float val, float lse) {
  if (!(lse > -INFINITY) || !(val > -INFINITY)) return -INFINITY;
  if (isinf(lse)) return isinf(val) ? 0.0f : -INFINITY;
  return val - lse;
}

#endif  // LAOYAO_DSPARK_OP == 3

// ===========================================================================
// OP 1: gumbel_noised_argmax
// ===========================================================================
#if LAOYAO_DSPARK_OP == 1

#ifndef LAOYAO_DSPARK_LOGITS_BF16
#error "LAOYAO_DSPARK_LOGITS_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

constexpr bool kLogitsBf16 = (LAOYAO_DSPARK_LOGITS_BF16 != 0);

struct GumbelArgmaxParams {
  const void* logits;
  int64_t logits_stride;
  const float* temperatures;
  const int64_t* seeds;
  const void* pos;
  int32_t* out;
  uint64_t* ws_partials;
  int32_t B;
  int32_t V;
  int32_t splits;
  uint8_t pos_is_i64;
  uint8_t apply_temperature;
  uint8_t is_drafting;
};

template <bool kBf16>
__device__ __forceinline__ void eval_gumbel_hit_mask(
    const void* row_void,
    int32_t base,
    uint32_t hit_mask,
    uint32_t h_prefix,
    bool do_div,
    bool use_fast_inv,
    float temp,
    float scale,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  while (hit_mask != 0u) {
    const int32_t k = __ffs(static_cast<int32_t>(hit_mask)) - 1;
    hit_mask &= (hit_mask - 1u);
    const int32_t idx = base + k;
    const float f = load_elem_f32<kBf16>(row_void, idx);
    if (isnan(f) || f == -INFINITY) {
      if (best_idx == INT_MAX) best_idx = idx;
      continue;
    }
    const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(idx));
    if (best_idx != INT_MAX && use_fast_inv) {
      if (fmaf(static_cast<float>(__clz(r)), kLn2Upper, f * scale) < thresh_adj) {
        continue;
      }
    }
    float f_exact = do_div ? (f / temp) : f;
    if (isnan(f_exact)) f_exact = -INFINITY;
    const float score = f_exact + gumbel_noise_from_r_slow(r);
    update_best(score, idx, best_val, best_idx);
    if (best_val > thresh) {
      thresh = best_val;
      thresh_lo = compute_thresh_lo(thresh);
      thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
    }
  }
}

__device__ __forceinline__ void eval_gumbel_scalar(
    float f,
    int32_t idx,
    uint32_t h_prefix,
    bool do_div,
    bool use_fast_inv,
    float temp,
    float scale,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if (isnan(f) || f == -INFINITY) {
    if (best_idx == INT_MAX) best_idx = idx;
    return;
  }
  const float f_est = use_fast_inv ? (f * scale) : (f / temp);
  if (best_idx != INT_MAX && f_est + kGumbelMaxBound < thresh_lo) {
    return;
  }
  const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(idx));
  if (best_idx == INT_MAX || fmaf(static_cast<float>(__clz(r)), kLn2Upper, f_est) >= thresh_adj) {
    float f_exact = do_div ? (f / temp) : f;
    if (isnan(f_exact)) f_exact = -INFINITY;
    const float score = f_exact + gumbel_noise_from_r_slow(r);
    update_best(score, idx, best_val, best_idx);
    if (best_val > thresh) {
      thresh = best_val;
      thresh_lo = compute_thresh_lo(thresh);
      thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
    }
  }
}

__global__ void __launch_bounds__(kBlockThreads, 4)
gumbel_argmax_stage1_kernel(GumbelArgmaxParams p) {
  pdl_wait();
  __shared__ uint64_t smem_warp[kNumWarps];

  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);

  const float temp = p.temperatures[row_id];
  const bool is_greedy = !(temp > 0.0f);

  const void* row_void = kLogitsBf16
      ? static_cast<const void*>(
            static_cast<const __nv_bfloat16*>(p.logits) +
            static_cast<int64_t>(row_id) * p.logits_stride)
      : static_cast<const void*>(
            static_cast<const float*>(p.logits) +
            static_cast<int64_t>(row_id) * p.logits_stride);

  uint64_t local_packed = 0ull;

  if (is_greedy) {
    local_packed = scan_row_greedy_argmax<kLogitsBf16>(row_void, v_start, v_end);
  } else {
    const bool do_div = (p.apply_temperature != 0u) && (temp != 1.0f);
    const float inv_temp = do_div ? (1.0f / temp) : 1.0f;
    const bool use_fast_inv =
        (!do_div) || (isfinite(inv_temp) && (inv_temp > 0.0f) && (temp > 1e-30f) && (temp < 1e30f));
    const float scale = do_div ? inv_temp : 1.0f;

    const int64_t seed = p.seeds[row_id];
    int64_t pos_val = load_pos_i64(p.pos, row_id, p.pos_is_i64 != 0u);
    if (p.is_drafting != 0u) pos_val += kDraftNoiseSalt;
    const uint32_t h_prefix = murmur3_prefix(seed, pos_val, 0u);

    float best_val = -INFINITY;
    int32_t best_idx = INT_MAX;
    float thresh = -INFINITY;
    float thresh_lo = -INFINITY;
    float thresh_adj = -INFINITY;

    if (v_end - v_start >= kBlockThreads) {
      const int32_t seed_idx = v_start + tid;
      eval_gumbel_scalar(
          load_elem_f32<kLogitsBf16>(row_void, seed_idx), seed_idx, h_prefix, do_div,
          use_fast_inv, temp, scale, best_val, best_idx, thresh, thresh_lo, thresh_adj);
      const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
      if (bmax > thresh) {
        thresh = bmax;
        thresh_lo = compute_thresh_lo(thresh);
        thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
      }
    }

    auto sync_thresh = [&](int32_t vi, int32_t n_vec, int32_t n_full) {
      if (vi == tid && n_vec > kBlockThreads) {
        const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
        if (bmax > thresh) {
          thresh = bmax;
          thresh_lo = compute_thresh_lo(thresh);
          thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
        }
      } else if (vi < n_full && vi > tid && (((vi >> 8) & 3) == 0)) {
        const float wmax = warp_max_f32(best_val);
        if (wmax > thresh) {
          thresh = wmax;
          thresh_lo = compute_thresh_lo(thresh);
          thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
        }
      }
    };

    if constexpr (kLogitsBf16) {
      const __nv_bfloat16* row_ptr = static_cast<const __nv_bfloat16*>(row_void);
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + v_start);
      int32_t vec_end = v_start;
      if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16 * kBlockThreads && use_fast_inv) {
        const int32_t n_vec = (v_end - v_start) / 16;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 16;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 16;
          const u32x8 vec = load_u32x8_l2(row_ptr + base);
          const float vmax = vec8_bf16_max(vec);
          if (isnan(vmax)) {
            if (best_idx == INT_MAX) best_idx = base;
          } else if (best_idx == INT_MAX || vmax * scale + kGumbelMaxBound >= thresh_lo) {
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(vec.v[w], f0, f1);
              const float e0 = fmaxf(f0, -INFINITY) * scale;
              const float e1 = fmaxf(f1, -INFINITY) * scale;
              const uint32_t r0 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              const uint32_t r1 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (fmaf(static_cast<float>(__clz(r0)), kLn2Upper, e0) >= thresh_adj) {
                hit_mask |= (1u << (2 * w));
              }
              if (fmaf(static_cast<float>(__clz(r1)), kLn2Upper, e1) >= thresh_adj) {
                hit_mask |= (1u << (2 * w + 1));
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_gumbel_hit_mask<true>(
                  row_void, base, hit_mask, h_prefix, do_div, true, temp, scale,
                  best_val, best_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      } else if ((base_addr & 15u) == 0u && use_fast_inv) {
        const int32_t n_vec = (v_end - v_start) / 8;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 8;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 8;
          const uint4 vec = load_u32x4_l2(row_ptr + base);
          const float vmax = vec4_bf16_max(vec);
          if (isnan(vmax)) {
            if (best_idx == INT_MAX) best_idx = base;
          } else if (best_idx == INT_MAX || vmax * scale + kGumbelMaxBound >= thresh_lo) {
            const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t w = 0; w < 4; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(words[w], f0, f1);
              const float e0 = fmaxf(f0, -INFINITY) * scale;
              const float e1 = fmaxf(f1, -INFINITY) * scale;
              const uint32_t r0 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              const uint32_t r1 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (fmaf(static_cast<float>(__clz(r0)), kLn2Upper, e0) >= thresh_adj) {
                hit_mask |= (1u << (2 * w));
              }
              if (fmaf(static_cast<float>(__clz(r1)), kLn2Upper, e1) >= thresh_adj) {
                hit_mask |= (1u << (2 * w + 1));
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_gumbel_hit_mask<true>(
                  row_void, base, hit_mask, h_prefix, do_div, true, temp, scale,
                  best_val, best_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      }
      for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
        eval_gumbel_scalar(
            __bfloat162float(row_ptr[i]), i, h_prefix, do_div, use_fast_inv, temp, scale,
            best_val, best_idx, thresh, thresh_lo, thresh_adj);
      }
    } else {
      const float* row_ptr = static_cast<const float*>(row_void);
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + v_start);
      int32_t vec_end = v_start;
      if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8 * kBlockThreads && use_fast_inv) {
        const int32_t n_vec = (v_end - v_start) / 8;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 8;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 8;
          const u32x8 vec = load_u32x8_l2(row_ptr + base);
          const float vmax = vec8_f32_max(vec);
          if (isnan(vmax)) {
            if (best_idx == INT_MAX) best_idx = base;
          } else if (best_idx == INT_MAX || vmax * scale + kGumbelMaxBound >= thresh_lo) {
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
              const float e = fmaxf(__uint_as_float(vec.v[k]), -INFINITY) * scale;
              const uint32_t r = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (fmaf(static_cast<float>(__clz(r)), kLn2Upper, e) >= thresh_adj) {
                hit_mask |= (1u << k);
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_gumbel_hit_mask<false>(
                  row_void, base, hit_mask, h_prefix, do_div, true, temp, scale,
                  best_val, best_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      } else if ((base_addr & 15u) == 0u && use_fast_inv) {
        const int32_t n_vec = (v_end - v_start) / 4;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 4;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 4;
          const uint4 vec = load_u32x4_l2(row_ptr + base);
          const float vmax = vec4_f32_max(vec);
          if (isnan(vmax)) {
            if (best_idx == INT_MAX) best_idx = base;
          } else if (best_idx == INT_MAX || vmax * scale + kGumbelMaxBound >= thresh_lo) {
            const float vals[4] = {
                __uint_as_float(vec.x), __uint_as_float(vec.y),
                __uint_as_float(vec.z), __uint_as_float(vec.w)};
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
              const float e = fmaxf(vals[k], -INFINITY) * scale;
              const uint32_t r = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (fmaf(static_cast<float>(__clz(r)), kLn2Upper, e) >= thresh_adj) {
                hit_mask |= (1u << k);
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_gumbel_hit_mask<false>(
                  row_void, base, hit_mask, h_prefix, do_div, true, temp, scale,
                  best_val, best_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      }
      for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
        eval_gumbel_scalar(
            row_ptr[i], i, h_prefix, do_div, use_fast_inv, temp, scale,
            best_val, best_idx, thresh, thresh_lo, thresh_adj);
      }
    }
    local_packed = (best_idx == INT_MAX) ? 0ull : pack_val_idx(best_val, best_idx);
  }

  const uint64_t cta_best = block_max_u64(local_packed, smem_warp);

  if (tid == 0) {
    if (p.splits == 1) {
      p.out[row_id] = unpack_idx(cta_best);
    } else {
      p.ws_partials[static_cast<int64_t>(row_id) * p.splits + split_id] = cta_best;
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
gumbel_argmax_stage2_kernel(const uint64_t* __restrict__ ws_partials,
                            int32_t* __restrict__ out,
                            int32_t splits) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  uint64_t best = 0ull;
  const int64_t row_off = static_cast<int64_t>(row_id) * splits;
  for (int32_t s = lane; s < splits; s += 32) {
    const uint64_t v = ws_partials[row_off + s];
    if (v > best) best = v;
  }
  best = warp_max_u64(best);
  if (lane == 0) {
    out[row_id] = unpack_idx(best);
  }
  pdl_launch_dependents();
}

void RunGumbelNoisedArgmax(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView seeds,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ws_partials,
    int32_t apply_temperature,
    int32_t is_drafting) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;

  if constexpr (kLogitsBf16) {
    TVM_FFI_ICHECK(is_bf16(logits));
  } else {
    TVM_FFI_ICHECK(is_f32(logits));
  }
  TVM_FFI_ICHECK(is_f32(temperatures));
  TVM_FFI_ICHECK(is_i64(seeds));
  TVM_FFI_ICHECK(is_i64(pos) || is_i32(pos));
  TVM_FFI_ICHECK(is_i32(out));
  TVM_FFI_ICHECK(is_i64(ws_partials));

  TVM_FFI_ICHECK_EQ(logits.ndim(), 2);
  TVM_FFI_ICHECK_EQ(logits.stride(1), 1);
  const int64_t B64 = logits.size(0);
  const int64_t V64 = logits.size(1);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(B64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));

  TVM_FFI_ICHECK(temperatures.ndim() == 1 && temperatures.IsContiguous() && temperatures.size(0) == B64);
  TVM_FFI_ICHECK(seeds.ndim() == 1 && seeds.IsContiguous() && seeds.size(0) == B64);
  TVM_FFI_ICHECK(pos.ndim() == 1 && pos.IsContiguous() && pos.size(0) == B64);
  TVM_FFI_ICHECK(out.ndim() == 1 && out.IsContiguous() && out.size(0) == B64);
  TVM_FFI_ICHECK(ws_partials.ndim() == 1 && ws_partials.IsContiguous());

  if (B64 == 0) return;

  const int32_t B = static_cast<int32_t>(B64);
  const int32_t V = static_cast<int32_t>(V64);
  const int32_t ws_elems = static_cast<int32_t>(ws_partials.size(0));

  constexpr int32_t kMaxSplits = 80;
  constexpr int32_t kTargetCtas = 1024;
  int32_t splits = 1;
  if (B <= 512 && V >= 2048) {
    int32_t s = kTargetCtas / B;
    const int32_t s_v = V / 2048;
    const int32_t s_w = ws_elems / B;
    if (s > kMaxSplits) s = kMaxSplits;
    if (s > s_v) s = s_v;
    if (s > s_w) s = s_w;
    if (s < 1) s = 1;
    splits = s;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  GumbelArgmaxParams params{};
  params.logits = logits.data_ptr();
  params.logits_stride = logits.stride(0);
  params.temperatures = static_cast<const float*>(temperatures.data_ptr());
  params.seeds = static_cast<const int64_t*>(seeds.data_ptr());
  params.pos = pos.data_ptr();
  params.out = static_cast<int32_t*>(out.data_ptr());
  params.ws_partials = static_cast<uint64_t*>(ws_partials.data_ptr());
  params.B = B;
  params.V = V;
  params.splits = splits;
  params.pos_is_i64 = is_i64(pos) ? 1u : 0u;
  params.apply_temperature = (apply_temperature != 0) ? 1u : 0u;
  params.is_drafting = (is_drafting != 0) ? 1u : 0u;

  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(static_cast<uint32_t>(B), static_cast<uint32_t>(splits), 1u);
  cfg1.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg1.dynamicSmemBytes = 0u;
  cfg1.stream = stream;
  cfg1.attrs = &pdl_attr;
  cfg1.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg1, gumbel_argmax_stage1_kernel, params));

  if (splits > 1) {
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<uint32_t>(B), 1u, 1u);
    cfg2.blockDim = dim3(32u, 1u, 1u);
    cfg2.dynamicSmemBytes = 0u;
    cfg2.stream = stream;
    cfg2.attrs = &pdl_attr;
    cfg2.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg2, gumbel_argmax_stage2_kernel, params.ws_partials, params.out, splits));
  }
}

// ===========================================================================
// OP 2: dspark_rejection_sample (mode="greedy")
// ===========================================================================
#elif LAOYAO_DSPARK_OP == 2

struct GreedyRejectParams {
  const void* draft_ids;
  int64_t draft_s0;
  int64_t draft_s1;
  const void* target_ids;
  int64_t target_s0;
  int64_t target_s1;
  const void* bonus_ids;
  int64_t bonus_s0;
  const int32_t* num_draft;
  int32_t* out_ids;
  int64_t out_s0;
  int32_t* out_accepted;
  int32_t B;
  int32_t K_max;
  uint8_t draft_i64;
  uint8_t target_i64;
  uint8_t bonus_i64;
  uint8_t has_bonus;
  uint8_t has_num_draft;
};

__global__ void __launch_bounds__(128)
dspark_rejection_greedy_kernel(GreedyRejectParams p) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b < p.B) {
    int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
    if (kb < 0) kb = 0;
    if (kb > p.K_max) kb = p.K_max;

    int32_t* out_row = p.out_ids + static_cast<int64_t>(b) * p.out_s0;
    int32_t accepted = 0;
    bool rejected = false;
    for (int32_t k = 0; k < kb; ++k) {
      const int32_t d = load_token_id(
          p.draft_ids, static_cast<int64_t>(b) * p.draft_s0 + k * p.draft_s1, p.draft_i64 != 0u);
      const int32_t t = load_token_id(
          p.target_ids, static_cast<int64_t>(b) * p.target_s0 + k * p.target_s1, p.target_i64 != 0u);
      if (d >= 0 && d == t) {
        out_row[k] = d;
        accepted = k + 1;
      } else {
        out_row[k] = t;
        rejected = true;
        break;
      }
    }
    if (!rejected) {
      int32_t bonus = 0;
      if (p.has_bonus != 0u) {
        bonus = load_token_id(p.bonus_ids, static_cast<int64_t>(b) * p.bonus_s0, p.bonus_i64 != 0u);
      } else {
        bonus = load_token_id(
            p.target_ids,
            static_cast<int64_t>(b) * p.target_s0 + kb * p.target_s1,
            p.target_i64 != 0u);
      }
      out_row[accepted] = bonus;
    }
    for (int32_t j = accepted + 1; j <= p.K_max; ++j) {
      out_row[j] = -1;
    }
    p.out_accepted[b] = accepted;
  }
  pdl_launch_dependents();
}

void RunDsparkRejectionGreedy(
    tvm::ffi::TensorView draft_token_ids,
    tvm::ffi::TensorView target_token_ids,
    tvm::ffi::TensorView bonus_token_ids,
    tvm::ffi::TensorView num_draft_tokens,
    tvm::ffi::TensorView out_token_ids,
    tvm::ffi::TensorView out_accepted_counts,
    int32_t has_bonus,
    int32_t has_num_draft) {
  TVM_FFI_ICHECK_EQ(draft_token_ids.device().device_type, kDLCUDA);
  const int dev_id = draft_token_ids.device().device_id;

  TVM_FFI_ICHECK(is_i32(draft_token_ids) || is_i64(draft_token_ids));
  TVM_FFI_ICHECK(is_i32(target_token_ids) || is_i64(target_token_ids));
  TVM_FFI_ICHECK(is_i32(out_token_ids) && is_i32(out_accepted_counts));
  TVM_FFI_ICHECK_EQ(draft_token_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(target_token_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_token_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_accepted_counts.ndim(), 1);

  const int64_t B64 = draft_token_ids.size(0);
  const int64_t K64 = draft_token_ids.size(1);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_EQ(target_token_ids.size(0), B64);
  if (has_bonus != 0) {
    TVM_FFI_ICHECK(is_i32(bonus_token_ids) || is_i64(bonus_token_ids));
    TVM_FFI_ICHECK(bonus_token_ids.ndim() == 1 && bonus_token_ids.size(0) == B64);
    TVM_FFI_ICHECK(target_token_ids.size(1) == K64 || target_token_ids.size(1) == K64 + 1);
  } else {
    TVM_FFI_ICHECK_EQ(target_token_ids.size(1), K64 + 1);
  }
  if (has_num_draft != 0) {
    TVM_FFI_ICHECK(is_i32(num_draft_tokens) && num_draft_tokens.ndim() == 1 &&
                   num_draft_tokens.IsContiguous() && num_draft_tokens.size(0) == B64);
  }
  TVM_FFI_ICHECK(out_token_ids.size(0) == B64 && out_token_ids.size(1) == K64 + 1 &&
                 out_token_ids.stride(1) == 1);
  TVM_FFI_ICHECK(out_accepted_counts.size(0) == B64 && out_accepted_counts.IsContiguous());

  if (B64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  GreedyRejectParams params{};
  params.draft_ids = draft_token_ids.data_ptr();
  params.draft_s0 = draft_token_ids.stride(0);
  params.draft_s1 = draft_token_ids.stride(1);
  params.target_ids = target_token_ids.data_ptr();
  params.target_s0 = target_token_ids.stride(0);
  params.target_s1 = target_token_ids.stride(1);
  params.bonus_ids = (has_bonus != 0) ? bonus_token_ids.data_ptr() : nullptr;
  params.bonus_s0 = (has_bonus != 0) ? bonus_token_ids.stride(0) : 0;
  params.num_draft = (has_num_draft != 0) ? static_cast<const int32_t*>(num_draft_tokens.data_ptr()) : nullptr;
  params.out_ids = static_cast<int32_t*>(out_token_ids.data_ptr());
  params.out_s0 = out_token_ids.stride(0);
  params.out_accepted = static_cast<int32_t*>(out_accepted_counts.data_ptr());
  params.B = static_cast<int32_t>(B64);
  params.K_max = static_cast<int32_t>(K64);
  params.draft_i64 = is_i64(draft_token_ids) ? 1u : 0u;
  params.target_i64 = is_i64(target_token_ids) ? 1u : 0u;
  params.bonus_i64 = (has_bonus != 0 && is_i64(bonus_token_ids)) ? 1u : 0u;
  params.has_bonus = (has_bonus != 0) ? 1u : 0u;
  params.has_num_draft = (has_num_draft != 0) ? 1u : 0u;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(div_ceil_u32(static_cast<uint32_t>(B64), 128u), 1u, 1u);
  cfg.blockDim = dim3(128u, 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dspark_rejection_greedy_kernel, params));
}

// ===========================================================================
// OP 3: dspark_rejection_sample (mode="logits")
// ===========================================================================
#elif LAOYAO_DSPARK_OP == 3

struct LogitsRejectParams {
  const void* draft_ids;
  int64_t draft_id_s0;
  int64_t draft_id_s1;
  const void* target_logits;
  int64_t tl_s0;
  int64_t tl_s1;
  const void* draft_logits;
  int64_t dl_s0;
  int64_t dl_s1;
  const void* bonus_ids;
  int64_t bonus_s0;
  const int32_t* num_draft;
  const float* temperatures;
  const int64_t* seeds;
  const void* pos;
  const float* uniform_rand;
  int64_t u_s0;
  int64_t u_s1;
  int32_t* out_ids;
  int64_t out_s0;
  int32_t* out_accepted;

  uint64_t* ws_argmax;
  float* ws_t_max;
  float* ws_t_sum;
  float* ws_d_max;
  float* ws_d_sum;
  float* ws_rej_t_lse;
  float* ws_rej_d_lse;
  uint64_t* ws_s3_partials;

  int32_t B;
  int32_t K_max;
  int32_t V;
  int32_t splits1;
  int32_t splits3;
  uint8_t draft_id_i64;
  uint8_t bonus_i64;
  uint8_t pos_i64;
  uint8_t has_draft_logits;
  uint8_t has_bonus;
  uint8_t has_num_draft;
  uint8_t has_temperatures;
  uint8_t has_uniform_rand;
  uint8_t apply_temperature;
};

template <bool kBf16>
__device__ __forceinline__ OnlineSoftmax scan_row_softmax(
    const void* row_ptr, int32_t v_start, int32_t v_end, bool do_div, float temp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  OnlineSoftmax st{-INFINITY, 0.0f};
  const float inv_temp = do_div ? (1.0f / temp) : 1.0f;
  const bool use_fast_inv =
      (!do_div) || (isfinite(inv_temp) && (inv_temp > 0.0f) && (temp > 1e-30f) && (temp < 1e30f));
  const float scale_log2e = do_div ? (inv_temp * kLog2e) : kLog2e;
  float neg_m_log2e = 0.0f;

  auto update_chunk_max = [&](float vm_raw) -> int32_t {
    if (isnan(vm_raw)) return 0;  // all NaN
    const float vm = do_div ? (use_fast_inv ? (vm_raw * inv_temp) : (vm_raw / temp)) : vm_raw;
    if (!(vm > -INFINITY)) return 0;  // all -inf
    if (vm > st.m) {
      if (isinf(vm)) {
        st.m = INFINITY;
        st.s = 0.0f;
        neg_m_log2e = 0.0f;
      } else {
        st.s = (st.s > 0.0f) ? (st.s * fast_ex2_f32((st.m - vm) * kLog2e)) : 0.0f;
        st.m = vm;
        neg_m_log2e = -st.m * kLog2e;
      }
    } else if (isfinite(st.m) && (vm - st.m < -30.0f)) {
      return 0;  // negligible (< 1e-13 per element)
    }
    return isfinite(st.m) ? 1 : 2;
  };

  auto accum_elem_fast = [&](float f, int32_t mode) {
    if (isnan(f)) return;
    if (mode == 1) {
      if (f > -INFINITY) {
        st.s += fast_ex2_f32(fmaf(f, scale_log2e, neg_m_log2e));
      }
    } else {
      const float x = do_div ? (f * inv_temp) : f;
      if (isinf(x) && x > 0.0f) st.s += 1.0f;
    }
  };

  if constexpr (kBf16) {
    const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16 * kBlockThreads && use_fast_inv) {
      const int32_t n_vec = (v_end - v_start) / 16;
      vec_end = v_start + n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 16);
        const int32_t mode = update_chunk_max(vec8_bf16_max(vec));
        if (mode == 1) {
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
          for (int32_t w = 0; w < 8; w += 2) {
            float a0, a1, b0, b1;
            unpack_bf16x2_u32(vec.v[w], a0, a1);
            unpack_bf16x2_u32(vec.v[w + 1], b0, b1);
            s0 += fast_ex2_f32(fmaf(fmaxf(a0, -INFINITY), scale_log2e, neg_m_log2e));
            s1 += fast_ex2_f32(fmaf(fmaxf(a1, -INFINITY), scale_log2e, neg_m_log2e));
            s2 += fast_ex2_f32(fmaf(fmaxf(b0, -INFINITY), scale_log2e, neg_m_log2e));
            s3 += fast_ex2_f32(fmaf(fmaxf(b1, -INFINITY), scale_log2e, neg_m_log2e));
          }
          st.s += (s0 + s1) + (s2 + s3);
        } else if (mode == 2) {
#pragma unroll
          for (int32_t w = 0; w < 8; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(vec.v[w], f0, f1);
            accum_elem_fast(f0, 2);
            accum_elem_fast(f1, 2);
          }
        }
      }
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + v_start + vi * 8);
        const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
        if (use_fast_inv) {
          uint32_t m0 = max_bf16x2_u32(vec.x, vec.y);
          uint32_t m1 = max_bf16x2_u32(vec.z, vec.w);
          const int32_t mode = update_chunk_max(max_bf16x2_to_f32(max_bf16x2_u32(m0, m1)));
          if (mode == 1) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int32_t w = 0; w < 4; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(words[w], f0, f1);
              s0 += fast_ex2_f32(fmaf(fmaxf(f0, -INFINITY), scale_log2e, neg_m_log2e));
              s1 += fast_ex2_f32(fmaf(fmaxf(f1, -INFINITY), scale_log2e, neg_m_log2e));
            }
            st.s += s0 + s1;
          } else if (mode == 2) {
#pragma unroll
            for (int32_t w = 0; w < 4; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(words[w], f0, f1);
              accum_elem_fast(f0, 2);
              accum_elem_fast(f1, 2);
            }
          }
        } else {
#pragma unroll
          for (int32_t w = 0; w < 4; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(words[w], f0, f1);
            if (do_div) {
              f0 = f0 / temp;
              f1 = f1 / temp;
            }
            online_update(st, f0);
            online_update(st, f1);
          }
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      float f = __bfloat162float(p[i]);
      if (do_div) f = f / temp;
      online_update(st, f);
    }
  } else {
    const float* p = static_cast<const float*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8 * kBlockThreads && use_fast_inv) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 8);
        const int32_t mode = update_chunk_max(vec8_f32_max(vec));
        if (mode == 1) {
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          s0 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[0]), -INFINITY), scale_log2e, neg_m_log2e));
          s1 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[1]), -INFINITY), scale_log2e, neg_m_log2e));
          s2 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[2]), -INFINITY), scale_log2e, neg_m_log2e));
          s3 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[3]), -INFINITY), scale_log2e, neg_m_log2e));
          s0 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[4]), -INFINITY), scale_log2e, neg_m_log2e));
          s1 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[5]), -INFINITY), scale_log2e, neg_m_log2e));
          s2 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[6]), -INFINITY), scale_log2e, neg_m_log2e));
          s3 += fast_ex2_f32(fmaf(fmaxf(__uint_as_float(vec.v[7]), -INFINITY), scale_log2e, neg_m_log2e));
          st.s += (s0 + s1) + (s2 + s3);
        } else if (mode == 2) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            accum_elem_fast(__uint_as_float(vec.v[k]), 2);
          }
        }
      }
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 4;
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + v_start + vi * 4);
        const float vals[4] = {
            __uint_as_float(vec.x), __uint_as_float(vec.y),
            __uint_as_float(vec.z), __uint_as_float(vec.w)};
        if (use_fast_inv) {
          const float vmax = fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3]));
          const int32_t mode = update_chunk_max(vmax);
          if (mode == 1) {
            float s0 = fast_ex2_f32(fmaf(fmaxf(vals[0], -INFINITY), scale_log2e, neg_m_log2e));
            float s1 = fast_ex2_f32(fmaf(fmaxf(vals[1], -INFINITY), scale_log2e, neg_m_log2e));
            float s2 = fast_ex2_f32(fmaf(fmaxf(vals[2], -INFINITY), scale_log2e, neg_m_log2e));
            float s3 = fast_ex2_f32(fmaf(fmaxf(vals[3], -INFINITY), scale_log2e, neg_m_log2e));
            st.s += (s0 + s1) + (s2 + s3);
          } else if (mode == 2) {
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
              accum_elem_fast(vals[k], 2);
            }
          }
        } else {
#pragma unroll
          for (int32_t k = 0; k < 4; ++k) {
            float f = vals[k];
            if (do_div) f = f / temp;
            online_update(st, f);
          }
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      float f = p[i];
      if (do_div) f = f / temp;
      online_update(st, f);
    }
  }
  return st;
}

template <bool kTargetBf16>
__global__ void __launch_bounds__(kBlockThreads, 4)
dspark_rej_logits_stage1_greedy_kernel(LogitsRejectParams p) {
  pdl_wait();
  __shared__ uint64_t smem_u64[kNumWarps];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;
  if (k >= kb) {
    pdl_launch_dependents();
    return;
  }

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits1, split_id, v_start, v_end);

  const int64_t slot =
      (static_cast<int64_t>(b) * p.K_max + k) * p.splits1 + split_id;
  const int64_t t_off = static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(k) * p.tl_s1;
  const void* t_row = kTargetBf16
      ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_logits) + t_off)
      : static_cast<const void*>(static_cast<const float*>(p.target_logits) + t_off);

  const uint64_t local_best = scan_row_greedy_argmax<kTargetBf16>(t_row, v_start, v_end);
  const uint64_t cta_best = block_max_u64(local_best, smem_u64);
  if (tid == 0) {
    p.ws_argmax[slot] = cta_best;
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
__global__ void __launch_bounds__(kBlockThreads, 4)
dspark_rej_logits_stage1_kernel(LogitsRejectParams p) {
  pdl_wait();
  __shared__ uint64_t smem_u64[kNumWarps];
  __shared__ float smem_m[kNumWarps];
  __shared__ float smem_s[kNumWarps];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const bool is_draft = (by >= p.K_max);
  const int32_t k = is_draft ? (by - p.K_max) : by;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;
  if (k >= kb) {
    pdl_launch_dependents();
    return;
  }

  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;
  const bool is_greedy = !(temp > 0.0f);
  if (is_draft && is_greedy) {
    pdl_launch_dependents();
    return;
  }

  const bool do_div = (!is_greedy) && (p.apply_temperature != 0u) && (temp != 1.0f);
  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits1, split_id, v_start, v_end);

  const int64_t slot =
      (static_cast<int64_t>(b) * p.K_max + k) * p.splits1 + split_id;

  if (is_draft) {
    const int32_t d_tok = load_token_id(
        p.draft_ids,
        static_cast<int64_t>(b) * p.draft_id_s0 + k * p.draft_id_s1,
        p.draft_id_i64 != 0u);
    if (d_tok >= 0 && d_tok < p.V) {
      const int64_t d_off = static_cast<int64_t>(b) * p.dl_s0 + static_cast<int64_t>(k) * p.dl_s1;
      const void* d_row = kDraftBf16
          ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.draft_logits) + d_off)
          : static_cast<const void*>(static_cast<const float*>(p.draft_logits) + d_off);
      OnlineSoftmax d_st = scan_row_softmax<kDraftBf16>(d_row, v_start, v_end, do_div, temp);
      d_st = block_reduce_softmax(d_st, smem_m, smem_s);
      if (tid == 0) {
        p.ws_d_max[slot] = d_st.m;
        p.ws_d_sum[slot] = d_st.s;
      }
    } else if (tid == 0) {
      p.ws_d_max[slot] = -INFINITY;
      p.ws_d_sum[slot] = 0.0f;
    }
  } else {
    const int64_t t_off = static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(k) * p.tl_s1;
    const void* t_row = kTargetBf16
        ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_logits) + t_off)
        : static_cast<const void*>(static_cast<const float*>(p.target_logits) + t_off);
    if (is_greedy) {
      const uint64_t local_best = scan_row_greedy_argmax<kTargetBf16>(t_row, v_start, v_end);
      const uint64_t cta_best = block_max_u64(local_best, smem_u64);
      if (tid == 0) {
        p.ws_argmax[slot] = cta_best;
      }
    } else {
      OnlineSoftmax t_st = scan_row_softmax<kTargetBf16>(t_row, v_start, v_end, do_div, temp);
      t_st = block_reduce_softmax(t_st, smem_m, smem_s);
      if (tid == 0) {
        p.ws_t_max[slot] = t_st.m;
        p.ws_t_sum[slot] = t_st.s;
      }
    }
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
__global__ void __launch_bounds__(32)
dspark_rej_logits_stage2_kernel(LogitsRejectParams p) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;
  const bool is_greedy = !(temp > 0.0f);
  const bool do_div = (!is_greedy) && (p.apply_temperature != 0u) && (temp != 1.0f);
  const int64_t seed = (p.has_temperatures != 0u) ? p.seeds[b] : 0ll;
  const int64_t pos0 = (p.has_temperatures != 0u) ? load_pos_i64(p.pos, b, p.pos_i64 != 0u) : 0ll;

  auto reduce_splits_lse = [&](const float* ws_m, const float* ws_s, int64_t base_slot) -> float {
    float local_m = -INFINITY;
    for (int32_t s = lane; s < p.splits1; s += 32) {
      const float mv = ws_m[base_slot + s];
      if (mv > local_m) local_m = mv;
    }
    const float m = warp_max_f32(local_m);
    if (!(m > -INFINITY)) return -INFINITY;
    if (isinf(m)) return m;
    float local_s = 0.0f;
    for (int32_t s = lane; s < p.splits1; s += 32) {
      const float sv = ws_s[base_slot + s];
      if (sv > 0.0f) {
        const float mv = ws_m[base_slot + s];
        local_s += (mv == m) ? sv : (sv * fast_ex2_f32((mv - m) * kLog2e));
      }
    }
    const float total_s = warp_sum_f32(local_s);
    return (total_s > 0.0f) ? (m + logf(total_s)) : -INFINITY;
  };

  int32_t* out_row = p.out_ids + static_cast<int64_t>(b) * p.out_s0;
  int32_t accepted = 0;
  float rej_t_lse = -INFINITY;
  float rej_d_lse = -INFINITY;

  for (int32_t k = 0; k < kb; ++k) {
    const int32_t d = load_token_id(
        p.draft_ids,
        static_cast<int64_t>(b) * p.draft_id_s0 + k * p.draft_id_s1,
        p.draft_id_i64 != 0u);
    const int64_t base_slot = (static_cast<int64_t>(b) * p.K_max + k) * p.splits1;

    bool acc_k = false;
    int32_t greedy_target = 0;

    if (is_greedy) {
      uint64_t best = 0ull;
      for (int32_t s = lane; s < p.splits1; s += 32) {
        const uint64_t v = p.ws_argmax[base_slot + s];
        if (v > best) best = v;
      }
      best = warp_max_u64(best);
      greedy_target = unpack_idx(best);
      acc_k = (d >= 0 && d == greedy_target);
    } else if (d >= 0 && d < p.V) {
      const float t_lse = reduce_splits_lse(p.ws_t_max, p.ws_t_sum, base_slot);

      const int64_t t_off = static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(k) * p.tl_s1;
      const void* t_row = kTargetBf16
          ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_logits) + t_off)
          : static_cast<const void*>(static_cast<const float*>(p.target_logits) + t_off);
      float t_val = load_elem_f32<kTargetBf16>(t_row, d);
      if (isnan(t_val)) t_val = -INFINITY;
      if (do_div) {
        t_val = t_val / temp;
        if (isnan(t_val)) t_val = -INFINITY;
      }
      const float log_p = safe_log_prob(t_val, t_lse);

      float d_lse = 0.0f;
      float log_q = 0.0f;
      if (p.has_draft_logits != 0u) {
        d_lse = reduce_splits_lse(p.ws_d_max, p.ws_d_sum, base_slot);

        const int64_t d_off = static_cast<int64_t>(b) * p.dl_s0 + static_cast<int64_t>(k) * p.dl_s1;
        const void* d_row = kDraftBf16
            ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.draft_logits) + d_off)
            : static_cast<const void*>(static_cast<const float*>(p.draft_logits) + d_off);
        float d_val = load_elem_f32<kDraftBf16>(d_row, d);
        if (isnan(d_val)) d_val = -INFINITY;
        if (do_div) {
          d_val = d_val / temp;
          if (isnan(d_val)) d_val = -INFINITY;
        }
        log_q = safe_log_prob(d_val, d_lse);
      }

      const float u_acc = (p.has_uniform_rand != 0u)
          ? p.uniform_rand[static_cast<int64_t>(b) * p.u_s0 + k * p.u_s1]
          : murmur3_uniform32_from_prefix(murmur3_prefix(seed, pos0 + k, kAcceptDomain), 0u);
      if (u_acc <= 0.0f) {
        acc_k = (log_p > -INFINITY);
      } else {
        acc_k = (log_p > logf(u_acc) + log_q);
      }
      rej_t_lse = t_lse;
      rej_d_lse = d_lse;
    }

    if (acc_k) {
      if (lane == 0) out_row[k] = d;
      accepted = k + 1;
    } else {
      if (lane == 0 && is_greedy) out_row[k] = greedy_target;
      break;
    }
  }

  if (lane == 0) {
    p.out_accepted[b] = accepted;
    p.ws_rej_t_lse[b] = rej_t_lse;
    p.ws_rej_d_lse[b] = rej_d_lse;
    if (accepted == kb && p.has_bonus != 0u) {
      out_row[accepted] = load_token_id(
          p.bonus_ids, static_cast<int64_t>(b) * p.bonus_s0, p.bonus_i64 != 0u);
    }
  }
  for (int32_t j = accepted + 1 + lane; j <= p.K_max; j += 32) {
    out_row[j] = -1;
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
__device__ __forceinline__ void eval_rej_logits_hit_mask(
    const void* t_row,
    const void* d_row,
    int32_t base,
    uint32_t hit_mask,
    uint32_t h_prefix,
    bool do_div,
    float temp,
    bool use_res_draft,
    bool use_res_onehot,
    int32_t rej_draft,
    float t_lse,
    float d_lse,
    float& best_val,
    int32_t& best_idx,
    float& fb_val,
    int32_t& fb_idx,
    int32_t& masked_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  while (hit_mask != 0u) {
    const int32_t k = __ffs(static_cast<int32_t>(hit_mask)) - 1;
    hit_mask &= (hit_mask - 1u);
    const int32_t v = base + k;
    const float t_raw = load_elem_f32<kTargetBf16>(t_row, v);
    if (isnan(t_raw) || t_raw == -INFINITY) {
      if (v < masked_idx) masked_idx = v;
      continue;
    }
    float t_val = do_div ? (t_raw / temp) : t_raw;
    if (isnan(t_val) || !(t_val > -INFINITY)) {
      if (v < masked_idx) masked_idx = v;
      continue;
    }
    if (use_res_onehot && v == rej_draft) {
      if (!(best_val > -INFINITY)) {
        const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
        update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
      }
      continue;
    }
    const float up = use_res_draft ? safe_log_prob(t_val, t_lse) : t_val;
    if (!(up > -INFINITY)) {
      if (!(best_val > -INFINITY)) {
        const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
        update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
      }
      continue;
    }
    const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
    if (thresh_adj > -INFINITY && fmaf(static_cast<float>(__clz(r)), kLn2Upper, up) < thresh_adj) {
      continue;
    }
    float res_logit = up;
    if (use_res_draft) {
      float d_val = load_elem_f32<kDraftBf16>(d_row, v);
      if (isnan(d_val)) d_val = -INFINITY;
      if (do_div) {
        d_val = d_val / temp;
        if (isnan(d_val)) d_val = -INFINITY;
      }
      const float log_q = safe_log_prob(d_val, d_lse);
      if (log_q > -INFINITY) {
        if (up > log_q) {
          const float ratio = expf(log_q - up);
          res_logit = (ratio < 1.0f) ? (up + log1pf(-ratio)) : -INFINITY;
        } else {
          res_logit = -INFINITY;
        }
      }
    }
    if (!(res_logit > -INFINITY)) {
      if (!(best_val > -INFINITY)) {
        update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
      }
      continue;
    }
    const float score = res_logit + gumbel_noise_from_r_slow(r);
    update_best(score, v, best_val, best_idx);
    if (best_val > thresh) {
      thresh = best_val;
      thresh_lo = compute_thresh_lo(thresh);
      thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
    }
  }
}

template <bool kDraftBf16>
__device__ __forceinline__ void eval_rej_logits_cand(
    float t_raw,
    int32_t v,
    const void* d_row,
    uint32_t h_prefix,
    bool do_div,
    bool use_fast_inv,
    float temp,
    float inv_temp,
    bool use_res_draft,
    bool use_res_onehot,
    int32_t rej_draft,
    float t_lse,
    float d_lse,
    float& best_val,
    int32_t& best_idx,
    float& fb_val,
    int32_t& fb_idx,
    int32_t& masked_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if (isnan(t_raw) || t_raw == -INFINITY) {
    if (v < masked_idx) masked_idx = v;
    return;
  }
  const float t_est = do_div ? (use_fast_inv ? (t_raw * inv_temp) : (t_raw / temp)) : t_raw;
  if (isnan(t_est) || !(t_est > -INFINITY)) {
    if (v < masked_idx) masked_idx = v;
    return;
  }
  if (use_res_onehot && v == rej_draft) {
    if (!(best_val > -INFINITY)) {
      float t_val = do_div ? (t_raw / temp) : t_raw;
      if (t_val > -INFINITY) {
        const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
        update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
      }
    }
    return;
  }
  const float upper_logit = use_res_draft ? safe_log_prob(t_est, t_lse) : t_est;
  if (!(upper_logit > -INFINITY)) {
    if (!(best_val > -INFINITY)) {
      float t_val = do_div ? (t_raw / temp) : t_raw;
      if (t_val > -INFINITY) {
        const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
        update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
      }
    }
    return;
  }
  if (thresh_lo > -INFINITY && upper_logit + kGumbelMaxBound < thresh_lo) {
    return;
  }
  const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
  if (thresh_adj > -INFINITY && fmaf(static_cast<float>(__clz(r)), kLn2Upper, upper_logit) < thresh_adj) {
    return;
  }
  float t_val = do_div ? (t_raw / temp) : t_raw;
  if (isnan(t_val) || !(t_val > -INFINITY)) {
    if (v < masked_idx) masked_idx = v;
    return;
  }
  float res_logit = t_val;
  if (use_res_draft) {
    const float log_p = safe_log_prob(t_val, t_lse);
    if (log_p > -INFINITY) {
      float d_val = load_elem_f32<kDraftBf16>(d_row, v);
      if (isnan(d_val)) d_val = -INFINITY;
      if (do_div) {
        d_val = d_val / temp;
        if (isnan(d_val)) d_val = -INFINITY;
      }
      const float log_q = safe_log_prob(d_val, d_lse);
      if (log_q > -INFINITY) {
        if (log_p > log_q) {
          const float ratio = expf(log_q - log_p);
          res_logit = (ratio < 1.0f) ? (log_p + log1pf(-ratio)) : -INFINITY;
        } else {
          res_logit = -INFINITY;
        }
      } else {
        res_logit = log_p;
      }
    } else {
      res_logit = -INFINITY;
    }
  }
  if (!(res_logit > -INFINITY)) {
    if (!(best_val > -INFINITY)) {
      update_best(t_val + gumbel_noise_from_r_slow(r), v, fb_val, fb_idx);
    }
    return;
  }
  const float score = res_logit + gumbel_noise_from_r_slow(r);
  update_best(score, v, best_val, best_idx);
  if (best_val > thresh) {
    thresh = best_val;
    thresh_lo = compute_thresh_lo(thresh);
    thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
  }
}

template <bool kTargetBf16>
__global__ void __launch_bounds__(kBlockThreads, 4)
dspark_rej_logits_stage3a_greedy_kernel(LogitsRejectParams p) {
  pdl_wait();
  __shared__ uint64_t smem_warp[kNumWarps];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const int32_t k_emit = p.out_accepted[b];
  if (k_emit != kb || p.has_bonus != 0u) {
    pdl_launch_dependents();
    return;
  }

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits3, split_id, v_start, v_end);

  const int64_t t_off = static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(k_emit) * p.tl_s1;
  const void* t_row = kTargetBf16
      ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_logits) + t_off)
      : static_cast<const void*>(static_cast<const float*>(p.target_logits) + t_off);

  const uint64_t local_packed = scan_row_greedy_argmax<kTargetBf16>(t_row, v_start, v_end);
  const uint64_t cta_best = block_max_u64(local_packed, smem_warp);
  if (tid == 0) {
    if (p.splits3 == 1) {
      p.out_ids[static_cast<int64_t>(b) * p.out_s0 + k_emit] = unpack_idx(cta_best);
    } else {
      p.ws_s3_partials[static_cast<int64_t>(b) * p.splits3 + split_id] = cta_best;
    }
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
__global__ void __launch_bounds__(kBlockThreads, 4)
dspark_rej_logits_stage3a_kernel(LogitsRejectParams p) {
  pdl_wait();
  __shared__ uint64_t smem_warp[kNumWarps];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const int32_t k_emit = p.out_accepted[b];
  const bool is_bonus = (k_emit == kb);
  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;
  const bool is_greedy = !(temp > 0.0f);

  if ((is_greedy && !is_bonus) || (is_bonus && p.has_bonus != 0u)) {
    pdl_launch_dependents();
    return;
  }

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits3, split_id, v_start, v_end);

  const int64_t t_off = static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(k_emit) * p.tl_s1;
  const void* t_row = kTargetBf16
      ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_logits) + t_off)
      : static_cast<const void*>(static_cast<const float*>(p.target_logits) + t_off);

  uint64_t local_packed = 0ull;

  if (is_greedy) {
    local_packed = scan_row_greedy_argmax<kTargetBf16>(t_row, v_start, v_end);
  } else {
    const bool do_div = (p.apply_temperature != 0u) && (temp != 1.0f);
    const float inv_temp = do_div ? (1.0f / temp) : 1.0f;
    const bool use_fast_inv =
        (!do_div) || (isfinite(inv_temp) && (inv_temp > 0.0f) && (temp > 1e-30f) && (temp < 1e30f));
    const float scale = do_div ? inv_temp : 1.0f;

    const int64_t seed = p.seeds[b];
    const int64_t pos_emit = load_pos_i64(p.pos, b, p.pos_i64 != 0u) + k_emit;
    const uint32_t h_prefix = murmur3_prefix(seed, pos_emit, 0u);

    const int32_t rej_draft = is_bonus
        ? -1
        : load_token_id(
              p.draft_ids,
              static_cast<int64_t>(b) * p.draft_id_s0 + k_emit * p.draft_id_s1,
              p.draft_id_i64 != 0u);
    const bool valid_rej_draft = (!is_bonus && rej_draft >= 0 && rej_draft < p.V);
    const bool use_res_draft = valid_rej_draft && (p.has_draft_logits != 0u);
    const bool use_res_onehot = valid_rej_draft && (p.has_draft_logits == 0u);

    const float t_lse = use_res_draft ? p.ws_rej_t_lse[b] : 0.0f;
    const float d_lse = use_res_draft ? p.ws_rej_d_lse[b] : 0.0f;
    const float lse_sub = (use_res_draft && isfinite(t_lse)) ? t_lse : 0.0f;
    const bool fast_lse_ok = (!use_res_draft) || isfinite(t_lse);
    const void* d_row = nullptr;
    if (use_res_draft) {
      const int64_t d_off = static_cast<int64_t>(b) * p.dl_s0 + static_cast<int64_t>(k_emit) * p.dl_s1;
      d_row = kDraftBf16
          ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.draft_logits) + d_off)
          : static_cast<const void*>(static_cast<const float*>(p.draft_logits) + d_off);
    }

    float best_val = -INFINITY;
    int32_t best_idx = INT_MAX;
    float fb_val = -INFINITY;
    int32_t fb_idx = INT_MAX;
    int32_t masked_idx = INT_MAX;
    float thresh = -INFINITY;
    float thresh_lo = -INFINITY;
    float thresh_adj = -INFINITY;

    if (v_end - v_start >= kBlockThreads) {
      const int32_t seed_idx = v_start + tid;
      eval_rej_logits_cand<kDraftBf16>(
          load_elem_f32<kTargetBf16>(t_row, seed_idx), seed_idx, d_row, h_prefix, do_div,
          use_fast_inv, temp, inv_temp, use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
          best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
      const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
      if (bmax > thresh) {
        thresh = bmax;
        thresh_lo = compute_thresh_lo(thresh);
        thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
      }
    }

    auto sync_thresh = [&](int32_t vi, int32_t n_vec, int32_t n_full) {
      if (vi == tid && n_vec > kBlockThreads) {
        const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
        if (bmax > thresh) {
          thresh = bmax;
          thresh_lo = compute_thresh_lo(thresh);
          thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
        }
      } else if (vi < n_full && vi > tid && (((vi >> 8) & 3) == 0)) {
        const float wmax = warp_max_f32(best_val);
        if (wmax > thresh) {
          thresh = wmax;
          thresh_lo = compute_thresh_lo(thresh);
          thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
        }
      }
    };

    if constexpr (kTargetBf16) {
      const __nv_bfloat16* tp = static_cast<const __nv_bfloat16*>(t_row);
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(tp + v_start);
      int32_t vec_end = v_start;
      if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16 * kBlockThreads && use_fast_inv && fast_lse_ok) {
        const int32_t n_vec = (v_end - v_start) / 16;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 16;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 16;
          const u32x8 vec = load_u32x8_l2(tp + base);
          const float vmax = vec8_bf16_max(vec);
          if (!(vmax > -INFINITY)) {
            if (base < masked_idx) masked_idx = base;
          } else if (!(thresh_lo > -INFINITY) || (vmax * scale - lse_sub) + kGumbelMaxBound >= thresh_lo) {
            if (base < masked_idx) masked_idx = base;
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(vec.v[w], f0, f1);
              const float u0 = fmaxf(f0, -INFINITY) * scale - lse_sub;
              const float u1 = fmaxf(f1, -INFINITY) * scale - lse_sub;
              const uint32_t r0 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              const uint32_t r1 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (u0 > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r0)), kLn2Upper, u0) >= thresh_adj)) {
                hit_mask |= (1u << (2 * w));
              }
              if (u1 > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r1)), kLn2Upper, u1) >= thresh_adj)) {
                hit_mask |= (1u << (2 * w + 1));
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_rej_logits_hit_mask<true, kDraftBf16>(
                  t_row, d_row, base, hit_mask, h_prefix, do_div, temp,
                  use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
                  best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      } else if ((base_addr & 15u) == 0u && use_fast_inv && fast_lse_ok) {
        const int32_t n_vec = (v_end - v_start) / 8;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 8;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 8;
          const uint4 vec = load_u32x4_l2(tp + base);
          const float vmax = vec4_bf16_max(vec);
          if (!(vmax > -INFINITY)) {
            if (base < masked_idx) masked_idx = base;
          } else if (!(thresh_lo > -INFINITY) || (vmax * scale - lse_sub) + kGumbelMaxBound >= thresh_lo) {
            if (base < masked_idx) masked_idx = base;
            const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t w = 0; w < 4; ++w) {
              float f0, f1;
              unpack_bf16x2_u32(words[w], f0, f1);
              const float u0 = fmaxf(f0, -INFINITY) * scale - lse_sub;
              const float u1 = fmaxf(f1, -INFINITY) * scale - lse_sub;
              const uint32_t r0 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              const uint32_t r1 = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (u0 > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r0)), kLn2Upper, u0) >= thresh_adj)) {
                hit_mask |= (1u << (2 * w));
              }
              if (u1 > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r1)), kLn2Upper, u1) >= thresh_adj)) {
                hit_mask |= (1u << (2 * w + 1));
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_rej_logits_hit_mask<true, kDraftBf16>(
                  t_row, d_row, base, hit_mask, h_prefix, do_div, temp,
                  use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
                  best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      }
      for (int32_t v = vec_end + tid; v < v_end; v += kBlockThreads) {
        eval_rej_logits_cand<kDraftBf16>(
            __bfloat162float(tp[v]), v, d_row, h_prefix, do_div, use_fast_inv, temp, inv_temp,
            use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
            best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
      }
    } else {
      const float* tp = static_cast<const float*>(t_row);
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(tp + v_start);
      int32_t vec_end = v_start;
      if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8 * kBlockThreads && use_fast_inv && fast_lse_ok) {
        const int32_t n_vec = (v_end - v_start) / 8;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 8;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 8;
          const u32x8 vec = load_u32x8_l2(tp + base);
          const float vmax = vec8_f32_max(vec);
          if (!(vmax > -INFINITY)) {
            if (base < masked_idx) masked_idx = base;
          } else if (!(thresh_lo > -INFINITY) || (vmax * scale - lse_sub) + kGumbelMaxBound >= thresh_lo) {
            if (base < masked_idx) masked_idx = base;
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
              const float u = fmaxf(__uint_as_float(vec.v[k]), -INFINITY) * scale - lse_sub;
              const uint32_t r = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (u > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r)), kLn2Upper, u) >= thresh_adj)) {
                hit_mask |= (1u << k);
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_rej_logits_hit_mask<false, kDraftBf16>(
                  t_row, d_row, base, hit_mask, h_prefix, do_div, temp,
                  use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
                  best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      } else if ((base_addr & 15u) == 0u && use_fast_inv && fast_lse_ok) {
        const int32_t n_vec = (v_end - v_start) / 4;
        const int32_t n_full = n_vec & ~(kBlockThreads - 1);
        vec_end = v_start + n_vec * 4;
        for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
          const int32_t base = v_start + vi * 4;
          const uint4 vec = load_u32x4_l2(tp + base);
          const float vmax = vec4_f32_max(vec);
          if (!(vmax > -INFINITY)) {
            if (base < masked_idx) masked_idx = base;
          } else if (!(thresh_lo > -INFINITY) || (vmax * scale - lse_sub) + kGumbelMaxBound >= thresh_lo) {
            if (base < masked_idx) masked_idx = base;
            const float vals[4] = {
                __uint_as_float(vec.x), __uint_as_float(vec.y),
                __uint_as_float(vec.z), __uint_as_float(vec.w)};
            uint32_t hit_mask = 0u;
            uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
              const float u = fmaxf(vals[k], -INFINITY) * scale - lse_sub;
              const uint32_t r = murmur3_finish_mul(h_prefix, m);
              m += 0xCC9E2D51u;
              if (u > -INFINITY && (!(thresh_adj > -INFINITY) || fmaf(static_cast<float>(__clz(r)), kLn2Upper, u) >= thresh_adj)) {
                hit_mask |= (1u << k);
              }
            }
            if (__builtin_expect(hit_mask != 0u, 0)) {
              eval_rej_logits_hit_mask<false, kDraftBf16>(
                  t_row, d_row, base, hit_mask, h_prefix, do_div, temp,
                  use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
                  best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
            }
          }
          sync_thresh(vi, n_vec, n_full);
        }
      }
      for (int32_t v = vec_end + tid; v < v_end; v += kBlockThreads) {
        eval_rej_logits_cand<kDraftBf16>(
            tp[v], v, d_row, h_prefix, do_div, use_fast_inv, temp, inv_temp,
            use_res_draft, use_res_onehot, rej_draft, t_lse, d_lse,
            best_val, best_idx, fb_val, fb_idx, masked_idx, thresh, thresh_lo, thresh_adj);
      }
    }
    if (best_val > -INFINITY) {
      local_packed = pack_val_idx(best_val, best_idx);
    } else if (fb_idx != INT_MAX) {
      local_packed = pack_fallback_val_idx(fb_val, fb_idx);
    } else if (masked_idx != INT_MAX) {
      local_packed =
          (1ull << 32) | static_cast<uint64_t>(static_cast<uint32_t>(masked_idx) ^ 0xFFFFFFFFu);
    } else {
      local_packed = 0ull;
    }
  }

  const uint64_t cta_best = block_max_u64(local_packed, smem_warp);
  if (tid == 0) {
    if (p.splits3 == 1) {
      p.out_ids[static_cast<int64_t>(b) * p.out_s0 + k_emit] = unpack_idx(cta_best);
    } else {
      p.ws_s3_partials[static_cast<int64_t>(b) * p.splits3 + split_id] = cta_best;
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
dspark_rej_logits_stage3b_kernel(LogitsRejectParams p) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const int32_t k_emit = p.out_accepted[b];
  const bool is_bonus = (k_emit == kb);
  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;
  const bool is_greedy = !(temp > 0.0f);

  if ((is_greedy && !is_bonus) || (is_bonus && p.has_bonus != 0u)) {
    pdl_launch_dependents();
    return;
  }

  uint64_t best = 0ull;
  const int64_t row_off = static_cast<int64_t>(b) * p.splits3;
  for (int32_t s = lane; s < p.splits3; s += 32) {
    const uint64_t v = p.ws_s3_partials[row_off + s];
    if (v > best) best = v;
  }
  best = warp_max_u64(best);
  if (lane == 0) {
    p.out_ids[static_cast<int64_t>(b) * p.out_s0 + k_emit] = unpack_idx(best);
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
inline void launch_logits_rejection(
    const LogitsRejectParams& params, cudaStream_t stream, cudaLaunchAttribute* pdl_attr) {
  const bool pure_greedy = (params.has_temperatures == 0u);

  if (params.K_max > 0) {
    cudaLaunchConfig_t cfg1{};
    const uint32_t gy =
        (!pure_greedy && params.has_draft_logits != 0u)
            ? static_cast<uint32_t>(params.K_max * 2)
            : static_cast<uint32_t>(params.K_max);
    cfg1.gridDim = dim3(
        static_cast<uint32_t>(params.B),
        gy,
        static_cast<uint32_t>(params.splits1));
    cfg1.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
    cfg1.dynamicSmemBytes = 0u;
    cfg1.stream = stream;
    cfg1.attrs = pdl_attr;
    cfg1.numAttrs = 1;
    if (pure_greedy) {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg1, dspark_rej_logits_stage1_greedy_kernel<kTargetBf16>, params));
    } else {
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg1, dspark_rej_logits_stage1_kernel<kTargetBf16, kDraftBf16>, params));
    }
  }

  cudaLaunchConfig_t cfg2{};
  cfg2.gridDim = dim3(static_cast<uint32_t>(params.B), 1u, 1u);
  cfg2.blockDim = dim3(32u, 1u, 1u);
  cfg2.dynamicSmemBytes = 0u;
  cfg2.stream = stream;
  cfg2.attrs = pdl_attr;
  cfg2.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg2, dspark_rej_logits_stage2_kernel<kTargetBf16, kDraftBf16>, params));

  if (pure_greedy && params.has_bonus != 0u) {
    return;
  }

  cudaLaunchConfig_t cfg3a{};
  cfg3a.gridDim = dim3(static_cast<uint32_t>(params.B), static_cast<uint32_t>(params.splits3), 1u);
  cfg3a.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg3a.dynamicSmemBytes = 0u;
  cfg3a.stream = stream;
  cfg3a.attrs = pdl_attr;
  cfg3a.numAttrs = 1;
  if (pure_greedy) {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg3a, dspark_rej_logits_stage3a_greedy_kernel<kTargetBf16>, params));
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg3a, dspark_rej_logits_stage3a_kernel<kTargetBf16, kDraftBf16>, params));
  }

  if (params.splits3 > 1) {
    cudaLaunchConfig_t cfg3b{};
    cfg3b.gridDim = dim3(static_cast<uint32_t>(params.B), 1u, 1u);
    cfg3b.blockDim = dim3(32u, 1u, 1u);
    cfg3b.dynamicSmemBytes = 0u;
    cfg3b.stream = stream;
    cfg3b.attrs = pdl_attr;
    cfg3b.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg3b, dspark_rej_logits_stage3b_kernel, params));
  }
}

void RunDsparkRejectionLogits(
    tvm::ffi::TensorView draft_token_ids,
    tvm::ffi::TensorView target_logits,
    tvm::ffi::TensorView draft_logits,
    tvm::ffi::TensorView bonus_token_ids,
    tvm::ffi::TensorView num_draft_tokens,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView seeds,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView uniform_rand,
    tvm::ffi::TensorView out_token_ids,
    tvm::ffi::TensorView out_accepted_counts,
    tvm::ffi::TensorView workspace,
    int32_t has_draft_logits,
    int32_t has_bonus,
    int32_t has_num_draft,
    int32_t has_temperatures,
    int32_t has_uniform_rand,
    int32_t apply_temperature) {
  TVM_FFI_ICHECK_EQ(target_logits.device().device_type, kDLCUDA);
  const int dev_id = target_logits.device().device_id;

  TVM_FFI_ICHECK(is_i32(draft_token_ids) || is_i64(draft_token_ids));
  TVM_FFI_ICHECK(is_bf16(target_logits) || is_f32(target_logits));
  TVM_FFI_ICHECK(is_i32(out_token_ids) && is_i32(out_accepted_counts));
  TVM_FFI_ICHECK(is_u8(workspace) && workspace.ndim() == 1 && workspace.IsContiguous());

  TVM_FFI_ICHECK_EQ(draft_token_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(target_logits.ndim(), 3);
  TVM_FFI_ICHECK_EQ(target_logits.stride(2), 1);

  const int64_t B64 = draft_token_ids.size(0);
  const int64_t K64 = draft_token_ids.size(1);
  const int64_t V64 = target_logits.size(2);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_LE(K64, 65535);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(B64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_EQ(target_logits.size(0), B64);

  if (has_bonus != 0) {
    TVM_FFI_ICHECK(is_i32(bonus_token_ids) || is_i64(bonus_token_ids));
    TVM_FFI_ICHECK(bonus_token_ids.ndim() == 1 && bonus_token_ids.size(0) == B64);
    TVM_FFI_ICHECK(target_logits.size(1) == K64 || target_logits.size(1) == K64 + 1);
  } else {
    TVM_FFI_ICHECK_EQ(target_logits.size(1), K64 + 1);
  }
  if (has_draft_logits != 0) {
    TVM_FFI_ICHECK(is_bf16(draft_logits) || is_f32(draft_logits));
    TVM_FFI_ICHECK(draft_logits.ndim() == 3 && draft_logits.stride(2) == 1 &&
                   draft_logits.size(0) == B64 && draft_logits.size(1) == K64 &&
                   draft_logits.size(2) == V64);
  }
  if (has_num_draft != 0) {
    TVM_FFI_ICHECK(is_i32(num_draft_tokens) && num_draft_tokens.ndim() == 1 &&
                   num_draft_tokens.IsContiguous() && num_draft_tokens.size(0) == B64);
  }
  if (has_temperatures != 0) {
    TVM_FFI_ICHECK(is_f32(temperatures) && temperatures.ndim() == 1 &&
                   temperatures.IsContiguous() && temperatures.size(0) == B64);
    TVM_FFI_ICHECK(is_i64(seeds) && seeds.ndim() == 1 &&
                   seeds.IsContiguous() && seeds.size(0) == B64);
    TVM_FFI_ICHECK((is_i64(pos) || is_i32(pos)) && pos.ndim() == 1 &&
                   pos.IsContiguous() && pos.size(0) == B64);
  }
  if (has_uniform_rand != 0) {
    TVM_FFI_ICHECK(is_f32(uniform_rand) && uniform_rand.ndim() == 2 &&
                   uniform_rand.size(0) == B64 && uniform_rand.size(1) == K64);
  }
  TVM_FFI_ICHECK(out_token_ids.ndim() == 2 && out_token_ids.size(0) == B64 &&
                 out_token_ids.size(1) == K64 + 1 && out_token_ids.stride(1) == 1);
  TVM_FFI_ICHECK(out_accepted_counts.ndim() == 1 && out_accepted_counts.size(0) == B64 &&
                 out_accepted_counts.IsContiguous());

  if (B64 == 0) return;

  const int32_t B = static_cast<int32_t>(B64);
  const int32_t K_max = static_cast<int32_t>(K64);
  const int32_t V = static_cast<int32_t>(V64);

  int32_t splits1 = 1;
  const int64_t bk_eff = B64 * K64 * ((has_draft_logits != 0) ? 2ll : 1ll);
  if (K_max > 0 && bk_eff <= 512 && V >= 2048) {
    int32_t s = static_cast<int32_t>(1024 / bk_eff);
    const int32_t s_v = V / 2048;
    if (s > 80) s = 80;
    if (s > s_v) s = s_v;
    if (s < 1) s = 1;
    splits1 = s;
  }

  int32_t splits3 = 1;
  if (B <= 512 && V >= 2048) {
    int32_t s = 1024 / B;
    const int32_t s_v = V / 2048;
    if (s > 80) s = 80;
    if (s > s_v) s = s_v;
    if (s < 1) s = 1;
    splits3 = s;
  }

  uint8_t* ws_base = static_cast<uint8_t*>(workspace.data_ptr());
  uint64_t off = 0ull;
  const uint64_t n_bk_s =
      static_cast<uint64_t>(B) * static_cast<uint64_t>(K_max) * static_cast<uint64_t>(splits1);

  LogitsRejectParams params{};
  if (K_max > 0) {
    params.ws_argmax = reinterpret_cast<uint64_t*>(ws_base + off);
    off += align256_u64(n_bk_s * sizeof(uint64_t));
    params.ws_t_max = reinterpret_cast<float*>(ws_base + off);
    off += align256_u64(n_bk_s * sizeof(float));
    params.ws_t_sum = reinterpret_cast<float*>(ws_base + off);
    off += align256_u64(n_bk_s * sizeof(float));
    if (has_draft_logits != 0) {
      params.ws_d_max = reinterpret_cast<float*>(ws_base + off);
      off += align256_u64(n_bk_s * sizeof(float));
      params.ws_d_sum = reinterpret_cast<float*>(ws_base + off);
      off += align256_u64(n_bk_s * sizeof(float));
    }
  }
  params.ws_rej_t_lse = reinterpret_cast<float*>(ws_base + off);
  off += align256_u64(static_cast<uint64_t>(B) * sizeof(float));
  params.ws_rej_d_lse = reinterpret_cast<float*>(ws_base + off);
  off += align256_u64(static_cast<uint64_t>(B) * sizeof(float));
  if (splits3 > 1) {
    params.ws_s3_partials = reinterpret_cast<uint64_t*>(ws_base + off);
    off += align256_u64(static_cast<uint64_t>(B) * static_cast<uint64_t>(splits3) * sizeof(uint64_t));
  }
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), off);

  params.draft_ids = draft_token_ids.data_ptr();
  params.draft_id_s0 = draft_token_ids.stride(0);
  params.draft_id_s1 = draft_token_ids.stride(1);
  params.target_logits = target_logits.data_ptr();
  params.tl_s0 = target_logits.stride(0);
  params.tl_s1 = target_logits.stride(1);
  params.draft_logits = (has_draft_logits != 0) ? draft_logits.data_ptr() : nullptr;
  params.dl_s0 = (has_draft_logits != 0) ? draft_logits.stride(0) : 0;
  params.dl_s1 = (has_draft_logits != 0) ? draft_logits.stride(1) : 0;
  params.bonus_ids = (has_bonus != 0) ? bonus_token_ids.data_ptr() : nullptr;
  params.bonus_s0 = (has_bonus != 0) ? bonus_token_ids.stride(0) : 0;
  params.num_draft = (has_num_draft != 0) ? static_cast<const int32_t*>(num_draft_tokens.data_ptr()) : nullptr;
  params.temperatures = (has_temperatures != 0) ? static_cast<const float*>(temperatures.data_ptr()) : nullptr;
  params.seeds = (has_temperatures != 0) ? static_cast<const int64_t*>(seeds.data_ptr()) : nullptr;
  params.pos = (has_temperatures != 0) ? pos.data_ptr() : nullptr;
  params.uniform_rand = (has_uniform_rand != 0) ? static_cast<const float*>(uniform_rand.data_ptr()) : nullptr;
  params.u_s0 = (has_uniform_rand != 0) ? uniform_rand.stride(0) : 0;
  params.u_s1 = (has_uniform_rand != 0) ? uniform_rand.stride(1) : 0;
  params.out_ids = static_cast<int32_t*>(out_token_ids.data_ptr());
  params.out_s0 = out_token_ids.stride(0);
  params.out_accepted = static_cast<int32_t*>(out_accepted_counts.data_ptr());
  params.B = B;
  params.K_max = K_max;
  params.V = V;
  params.splits1 = splits1;
  params.splits3 = splits3;
  params.draft_id_i64 = is_i64(draft_token_ids) ? 1u : 0u;
  params.bonus_i64 = (has_bonus != 0 && is_i64(bonus_token_ids)) ? 1u : 0u;
  params.pos_i64 = (has_temperatures != 0 && is_i64(pos)) ? 1u : 0u;
  params.has_draft_logits = (has_draft_logits != 0) ? 1u : 0u;
  params.has_bonus = (has_bonus != 0) ? 1u : 0u;
  params.has_num_draft = (has_num_draft != 0) ? 1u : 0u;
  params.has_temperatures = (has_temperatures != 0) ? 1u : 0u;
  params.has_uniform_rand = (has_uniform_rand != 0) ? 1u : 0u;
  params.apply_temperature = (apply_temperature != 0) ? 1u : 0u;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  const bool t_bf16 = is_bf16(target_logits);
  const bool d_bf16 = (has_draft_logits != 0) && is_bf16(draft_logits);

  if (t_bf16 && d_bf16) {
    launch_logits_rejection<true, true>(params, stream, &pdl_attr);
  } else if (t_bf16 && !d_bf16) {
    launch_logits_rejection<true, false>(params, stream, &pdl_attr);
  } else if (!t_bf16 && d_bf16) {
    launch_logits_rejection<false, true>(params, stream, &pdl_attr);
  } else {
    launch_logits_rejection<false, false>(params, stream, &pdl_attr);
  }
}

// ===========================================================================
// OP 4: dspark_rejection_sample (mode="probs")
// ===========================================================================
#elif LAOYAO_DSPARK_OP == 4

struct ProbsRejectParams {
  const void* draft_ids;
  int64_t draft_id_s0;
  int64_t draft_id_s1;
  const void* target_probs;
  int64_t tp_s0;
  int64_t tp_s1;
  const void* draft_probs;
  int64_t dp_s0;
  int64_t dp_s1;
  const void* bonus_ids;
  int64_t bonus_s0;
  const int32_t* num_draft;
  const int64_t* seeds;
  const void* pos;
  const float* uniform_rand;
  int64_t u_s0;
  int64_t u_s1;
  int32_t* out_ids;
  int64_t out_s0;
  int32_t* out_accepted;
  uint64_t* ws_partials;

  int32_t B;
  int32_t K_max;
  int32_t V;
  int32_t splits;
  uint8_t draft_id_i64;
  uint8_t bonus_i64;
  uint8_t pos_i64;
  uint8_t has_draft_probs;
  uint8_t has_bonus;
  uint8_t has_num_draft;
  uint8_t has_uniform_rand;
};

__device__ __forceinline__ float clamp_prob(float x) {
  return (isnan(x) || x < 0.0f) ? 0.0f : x;
}

template <bool kTargetBf16, bool kDraftBf16>
__global__ void __launch_bounds__(128)
dspark_rej_probs_stage1_kernel(ProbsRejectParams p) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b < p.B) {
    int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
    if (kb < 0) kb = 0;
    if (kb > p.K_max) kb = p.K_max;

    const int64_t seed = p.seeds[b];
    const int64_t pos0 = load_pos_i64(p.pos, b, p.pos_i64 != 0u);
    int32_t* out_row = p.out_ids + static_cast<int64_t>(b) * p.out_s0;
    int32_t accepted = 0;

    for (int32_t k = 0; k < kb; ++k) {
      const int32_t d = load_token_id(
          p.draft_ids,
          static_cast<int64_t>(b) * p.draft_id_s0 + k * p.draft_id_s1,
          p.draft_id_i64 != 0u);
      if (d < 0 || d >= p.V) break;

      const int64_t t_off = static_cast<int64_t>(b) * p.tp_s0 + static_cast<int64_t>(k) * p.tp_s1;
      const void* t_row = kTargetBf16
          ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_probs) + t_off)
          : static_cast<const void*>(static_cast<const float*>(p.target_probs) + t_off);
      const float pv = clamp_prob(load_elem_f32<kTargetBf16>(t_row, d));

      float qv = 1.0f;
      if (p.has_draft_probs != 0u) {
        const int64_t d_off = static_cast<int64_t>(b) * p.dp_s0 + static_cast<int64_t>(k) * p.dp_s1;
        const void* d_row = kDraftBf16
            ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.draft_probs) + d_off)
            : static_cast<const void*>(static_cast<const float*>(p.draft_probs) + d_off);
        qv = clamp_prob(load_elem_f32<kDraftBf16>(d_row, d));
      }

      const float u_acc = (p.has_uniform_rand != 0u)
          ? p.uniform_rand[static_cast<int64_t>(b) * p.u_s0 + k * p.u_s1]
          : murmur3_uniform32_from_prefix(murmur3_prefix(seed, pos0 + k, kAcceptDomain), 0u);
      const bool acc_k = (u_acc <= 0.0f) ? (pv > 0.0f) : (pv > u_acc * qv);
      if (acc_k) {
        out_row[k] = d;
        accepted = k + 1;
      } else {
        break;
      }
    }

    p.out_accepted[b] = accepted;
    if (accepted == kb && p.has_bonus != 0u) {
      out_row[accepted] = load_token_id(
          p.bonus_ids, static_cast<int64_t>(b) * p.bonus_s0, p.bonus_i64 != 0u);
    }
    for (int32_t j = accepted + 1; j <= p.K_max; ++j) {
      out_row[j] = -1;
    }
  }
  pdl_launch_dependents();
}

__device__ __forceinline__ float prob_ln_upper(float pv) {
  const uint32_t bits = __float_as_uint(pv);
  if (bits >= 0x7F800000u) return INFINITY;
  return static_cast<float>(static_cast<int32_t>(bits) - 1065353216) * kProbBitLnScale;
}

template <bool kTargetBf16, bool kDraftBf16>
__device__ __forceinline__ void eval_rej_probs_hit_mask(
    const void* t_row,
    const void* d_row,
    int32_t base,
    uint32_t hit_mask,
    uint32_t h_prefix,
    bool use_res_draft,
    bool use_res_onehot,
    int32_t rej_draft,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  while (hit_mask != 0u) {
    const int32_t k = __ffs(static_cast<int32_t>(hit_mask)) - 1;
    hit_mask &= (hit_mask - 1u);
    const int32_t v = base + k;
    const float pv = clamp_prob(load_elem_f32<kTargetBf16>(t_row, v));
    if (!(pv > 0.0f) || (use_res_onehot && v == rej_draft)) {
      if (best_idx == INT_MAX) best_idx = v;
      continue;
    }
    const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
    if (best_idx != INT_MAX &&
        fmaf(static_cast<float>(__clz(r)), kLn2Upper, prob_ln_upper(pv)) < thresh_adj) {
      continue;
    }
    float rv = pv;
    if (use_res_draft) {
      const float qv = clamp_prob(load_elem_f32<kDraftBf16>(d_row, v));
      rv = fmaxf(pv - qv, 0.0f);
    }
    if (!(rv > 0.0f)) {
      if (best_idx == INT_MAX) best_idx = v;
      continue;
    }
    const float score = logf(rv) + gumbel_noise_from_r_slow(r);
    update_best(score, v, best_val, best_idx);
    if (best_val > thresh) {
      thresh = best_val;
      thresh_lo = compute_thresh_lo(thresh);
      thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kProbClzOffset) : thresh_lo;
    }
  }
}

template <bool kDraftBf16>
__device__ __forceinline__ void eval_rej_probs_cand(
    float pv_raw,
    int32_t v,
    const void* d_row,
    uint32_t h_prefix,
    bool use_res_draft,
    bool use_res_onehot,
    int32_t rej_draft,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  const float pv = clamp_prob(pv_raw);
  if (!(pv > 0.0f) || (use_res_onehot && v == rej_draft)) {
    if (best_idx == INT_MAX) best_idx = v;
    return;
  }
  const float ln_p_up = prob_ln_upper(pv);
  if (best_idx != INT_MAX && ln_p_up + 23.1f < thresh_lo) {
    return;
  }
  const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(v));
  if (best_idx != INT_MAX && fmaf(static_cast<float>(__clz(r)), kLn2Upper, ln_p_up) < thresh_adj) {
    return;
  }
  float rv = pv;
  if (use_res_draft) {
    const float qv = clamp_prob(load_elem_f32<kDraftBf16>(d_row, v));
    rv = fmaxf(pv - qv, 0.0f);
  }
  if (!(rv > 0.0f)) {
    if (best_idx == INT_MAX) best_idx = v;
    return;
  }
  const float score = logf(rv) + gumbel_noise_from_r_slow(r);
  update_best(score, v, best_val, best_idx);
  if (best_val > thresh) {
    thresh = best_val;
    thresh_lo = compute_thresh_lo(thresh);
    thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kProbClzOffset) : thresh_lo;
  }
}

__device__ __forceinline__ uint32_t check_prob_hit_mul(
    float pv_raw, uint32_t h_prefix, uint32_t mul_offset, float thresh_adj) {
  const uint32_t bits = __float_as_uint(pv_raw);
  const float est = static_cast<float>(static_cast<int32_t>(bits) - 1065353216) * kProbBitLnScale;
  const float ln_p_up = (bits >= 0x7F800000u) ? INFINITY : est;
  const uint32_t r = murmur3_finish_mul(h_prefix, mul_offset);
  return ((pv_raw > 0.0f) && (fmaf(static_cast<float>(__clz(r)), kLn2Upper, ln_p_up) >= thresh_adj))
      ? 1u
      : 0u;
}

template <bool kTargetBf16, bool kDraftBf16>
__global__ void __launch_bounds__(kBlockThreads, 4)
dspark_rej_probs_stage2a_kernel(ProbsRejectParams p) {
  pdl_wait();
  __shared__ uint64_t smem_warp[kNumWarps];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const int32_t k_emit = p.out_accepted[b];
  const bool is_bonus = (k_emit == kb);
  if (is_bonus && p.has_bonus != 0u) {
    pdl_launch_dependents();
    return;
  }

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);

  const int64_t seed = p.seeds[b];
  const int64_t pos_emit = load_pos_i64(p.pos, b, p.pos_i64 != 0u) + k_emit;
  const uint32_t h_prefix = murmur3_prefix(seed, pos_emit, 0u);

  const int32_t rej_draft = is_bonus
      ? -1
      : load_token_id(
            p.draft_ids,
            static_cast<int64_t>(b) * p.draft_id_s0 + k_emit * p.draft_id_s1,
            p.draft_id_i64 != 0u);
  const bool valid_rej_draft = (!is_bonus && rej_draft >= 0 && rej_draft < p.V);
  const bool use_res_draft = valid_rej_draft && (p.has_draft_probs != 0u);
  const bool use_res_onehot = valid_rej_draft && (p.has_draft_probs == 0u);

  const int64_t t_off = static_cast<int64_t>(b) * p.tp_s0 + static_cast<int64_t>(k_emit) * p.tp_s1;
  const void* t_row = kTargetBf16
      ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.target_probs) + t_off)
      : static_cast<const void*>(static_cast<const float*>(p.target_probs) + t_off);

  const void* d_row = nullptr;
  if (use_res_draft) {
    const int64_t d_off = static_cast<int64_t>(b) * p.dp_s0 + static_cast<int64_t>(k_emit) * p.dp_s1;
    d_row = kDraftBf16
        ? static_cast<const void*>(static_cast<const __nv_bfloat16*>(p.draft_probs) + d_off)
        : static_cast<const void*>(static_cast<const float*>(p.draft_probs) + d_off);
  }

  float best_val = -INFINITY;
  int32_t best_idx = INT_MAX;
  float thresh = -INFINITY;
  float thresh_lo = -INFINITY;
  float thresh_adj = -INFINITY;

  if (v_end - v_start >= kBlockThreads) {
    const int32_t seed_idx = v_start + tid;
    eval_rej_probs_cand<kDraftBf16>(
        load_elem_f32<kTargetBf16>(t_row, seed_idx), seed_idx, d_row, h_prefix,
        use_res_draft, use_res_onehot, rej_draft, best_val, best_idx, thresh, thresh_lo, thresh_adj);
    const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
    if (bmax > thresh) {
      thresh = bmax;
      thresh_lo = compute_thresh_lo(thresh);
      thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kProbClzOffset) : thresh_lo;
    }
  }

  auto sync_thresh = [&](int32_t vi, int32_t n_vec, int32_t n_full) {
    if (vi == tid && n_vec > kBlockThreads) {
      const float bmax = block_max_f32(best_val, reinterpret_cast<float*>(smem_warp));
      if (bmax > thresh) {
        thresh = bmax;
        thresh_lo = compute_thresh_lo(thresh);
        thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kProbClzOffset) : thresh_lo;
      }
    } else if (vi < n_full && vi > tid && (((vi >> 8) & 3) == 0)) {
      const float wmax = warp_max_f32(best_val);
      if (wmax > thresh) {
        thresh = wmax;
        thresh_lo = compute_thresh_lo(thresh);
        thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kProbClzOffset) : thresh_lo;
      }
    }
  };

  if constexpr (kTargetBf16) {
    const __nv_bfloat16* tp = static_cast<const __nv_bfloat16*>(t_row);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(tp + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16 * kBlockThreads) {
      const int32_t n_vec = (v_end - v_start) / 16;
      const int32_t n_full = n_vec & ~(kBlockThreads - 1);
      vec_end = v_start + n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 16;
        const u32x8 vec = load_u32x8_l2(tp + base);
        const float vmax = vec8_bf16_max(vec);
        if (!(vmax > 0.0f)) {
          if (best_idx == INT_MAX) best_idx = base;
        } else if (best_idx == INT_MAX || prob_ln_upper(vmax) + 23.1f >= thresh_lo) {
          uint32_t hit_mask = 0u;
          uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
          for (int32_t w = 0; w < 8; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(vec.v[w], f0, f1);
            hit_mask |= check_prob_hit_mul(f0, h_prefix, m, thresh_adj) << (2 * w);
            m += 0xCC9E2D51u;
            hit_mask |= check_prob_hit_mul(f1, h_prefix, m, thresh_adj) << (2 * w + 1);
            m += 0xCC9E2D51u;
          }
          if (__builtin_expect(hit_mask != 0u, 0)) {
            eval_rej_probs_hit_mask<true, kDraftBf16>(
                t_row, d_row, base, hit_mask, h_prefix, use_res_draft, use_res_onehot,
                rej_draft, best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
          if (best_idx == INT_MAX) best_idx = base;
        }
        sync_thresh(vi, n_vec, n_full);
      }
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 8;
      const int32_t n_full = n_vec & ~(kBlockThreads - 1);
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 8;
        const uint4 vec = load_u32x4_l2(tp + base);
        const float vmax = vec4_bf16_max(vec);
        if (!(vmax > 0.0f)) {
          if (best_idx == INT_MAX) best_idx = base;
        } else if (best_idx == INT_MAX || prob_ln_upper(vmax) + 23.1f >= thresh_lo) {
          const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
          uint32_t hit_mask = 0u;
          uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
          for (int32_t w = 0; w < 4; ++w) {
            float f0, f1;
            unpack_bf16x2_u32(words[w], f0, f1);
            hit_mask |= check_prob_hit_mul(f0, h_prefix, m, thresh_adj) << (2 * w);
            m += 0xCC9E2D51u;
            hit_mask |= check_prob_hit_mul(f1, h_prefix, m, thresh_adj) << (2 * w + 1);
            m += 0xCC9E2D51u;
          }
          if (__builtin_expect(hit_mask != 0u, 0)) {
            eval_rej_probs_hit_mask<true, kDraftBf16>(
                t_row, d_row, base, hit_mask, h_prefix, use_res_draft, use_res_onehot,
                rej_draft, best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
          if (best_idx == INT_MAX) best_idx = base;
        }
        sync_thresh(vi, n_vec, n_full);
      }
    }
    for (int32_t v = vec_end + tid; v < v_end; v += kBlockThreads) {
      eval_rej_probs_cand<kDraftBf16>(
          __bfloat162float(tp[v]), v, d_row, h_prefix, use_res_draft, use_res_onehot, rej_draft,
          best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  } else {
    const float* tp = static_cast<const float*>(t_row);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(tp + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8 * kBlockThreads) {
      const int32_t n_vec = (v_end - v_start) / 8;
      const int32_t n_full = n_vec & ~(kBlockThreads - 1);
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 8;
        const u32x8 vec = load_u32x8_l2(tp + base);
        const float vmax = vec8_f32_max(vec);
        if (!(vmax > 0.0f)) {
          if (best_idx == INT_MAX) best_idx = base;
        } else if (best_idx == INT_MAX || prob_ln_upper(vmax) + 23.1f >= thresh_lo) {
          uint32_t hit_mask = 0u;
          uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            hit_mask |= check_prob_hit_mul(__uint_as_float(vec.v[k]), h_prefix, m, thresh_adj) << k;
            m += 0xCC9E2D51u;
          }
          if (__builtin_expect(hit_mask != 0u, 0)) {
            eval_rej_probs_hit_mask<false, kDraftBf16>(
                t_row, d_row, base, hit_mask, h_prefix, use_res_draft, use_res_onehot,
                rej_draft, best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
          if (best_idx == INT_MAX) best_idx = base;
        }
        sync_thresh(vi, n_vec, n_full);
      }
    } else if ((base_addr & 15u) == 0u) {
      const int32_t n_vec = (v_end - v_start) / 4;
      const int32_t n_full = n_vec & ~(kBlockThreads - 1);
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t base = v_start + vi * 4;
        const uint4 vec = load_u32x4_l2(tp + base);
        const float vmax = vec4_f32_max(vec);
        if (!(vmax > 0.0f)) {
          if (best_idx == INT_MAX) best_idx = base;
        } else if (best_idx == INT_MAX || prob_ln_upper(vmax) + 23.1f >= thresh_lo) {
          const float vals[4] = {
              __uint_as_float(vec.x), __uint_as_float(vec.y),
              __uint_as_float(vec.z), __uint_as_float(vec.w)};
          uint32_t hit_mask = 0u;
          uint32_t m = static_cast<uint32_t>(base) * 0xCC9E2D51u;
#pragma unroll
          for (int32_t k = 0; k < 4; ++k) {
            hit_mask |= check_prob_hit_mul(vals[k], h_prefix, m, thresh_adj) << k;
            m += 0xCC9E2D51u;
          }
          if (__builtin_expect(hit_mask != 0u, 0)) {
            eval_rej_probs_hit_mask<false, kDraftBf16>(
                t_row, d_row, base, hit_mask, h_prefix, use_res_draft, use_res_onehot,
                rej_draft, best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
          if (best_idx == INT_MAX) best_idx = base;
        }
        sync_thresh(vi, n_vec, n_full);
      }
    }
    for (int32_t v = vec_end + tid; v < v_end; v += kBlockThreads) {
      eval_rej_probs_cand<kDraftBf16>(
          tp[v], v, d_row, h_prefix, use_res_draft, use_res_onehot, rej_draft,
          best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  }

  const uint64_t local_packed =
      (best_idx == INT_MAX) ? 0ull : pack_val_idx(best_val, best_idx);
  const uint64_t cta_best = block_max_u64(local_packed, smem_warp);

  if (tid == 0) {
    if (p.splits == 1) {
      p.out_ids[static_cast<int64_t>(b) * p.out_s0 + k_emit] = unpack_idx(cta_best);
    } else {
      p.ws_partials[static_cast<int64_t>(b) * p.splits + split_id] = cta_best;
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
dspark_rej_probs_stage2b_kernel(ProbsRejectParams p) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  int32_t kb = (p.has_num_draft != 0u) ? p.num_draft[b] : p.K_max;
  if (kb < 0) kb = 0;
  if (kb > p.K_max) kb = p.K_max;

  const int32_t k_emit = p.out_accepted[b];
  if (k_emit == kb && p.has_bonus != 0u) {
    pdl_launch_dependents();
    return;
  }

  uint64_t best = 0ull;
  const int64_t row_off = static_cast<int64_t>(b) * p.splits;
  for (int32_t s = lane; s < p.splits; s += 32) {
    const uint64_t v = p.ws_partials[row_off + s];
    if (v > best) best = v;
  }
  best = warp_max_u64(best);
  if (lane == 0) {
    p.out_ids[static_cast<int64_t>(b) * p.out_s0 + k_emit] = unpack_idx(best);
  }
  pdl_launch_dependents();
}

template <bool kTargetBf16, bool kDraftBf16>
inline void launch_probs_rejection(
    const ProbsRejectParams& params, cudaStream_t stream, cudaLaunchAttribute* pdl_attr) {
  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(div_ceil_u32(static_cast<uint32_t>(params.B), 128u), 1u, 1u);
  cfg1.blockDim = dim3(128u, 1u, 1u);
  cfg1.dynamicSmemBytes = 0u;
  cfg1.stream = stream;
  cfg1.attrs = pdl_attr;
  cfg1.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg1, dspark_rej_probs_stage1_kernel<kTargetBf16, kDraftBf16>, params));

  cudaLaunchConfig_t cfg2a{};
  cfg2a.gridDim = dim3(static_cast<uint32_t>(params.B), static_cast<uint32_t>(params.splits), 1u);
  cfg2a.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg2a.dynamicSmemBytes = 0u;
  cfg2a.stream = stream;
  cfg2a.attrs = pdl_attr;
  cfg2a.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg2a, dspark_rej_probs_stage2a_kernel<kTargetBf16, kDraftBf16>, params));

  if (params.splits > 1) {
    cudaLaunchConfig_t cfg2b{};
    cfg2b.gridDim = dim3(static_cast<uint32_t>(params.B), 1u, 1u);
    cfg2b.blockDim = dim3(32u, 1u, 1u);
    cfg2b.dynamicSmemBytes = 0u;
    cfg2b.stream = stream;
    cfg2b.attrs = pdl_attr;
    cfg2b.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg2b, dspark_rej_probs_stage2b_kernel, params));
  }
}

void RunDsparkRejectionProbs(
    tvm::ffi::TensorView draft_token_ids,
    tvm::ffi::TensorView target_probs,
    tvm::ffi::TensorView draft_probs,
    tvm::ffi::TensorView bonus_token_ids,
    tvm::ffi::TensorView num_draft_tokens,
    tvm::ffi::TensorView seeds,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView uniform_rand,
    tvm::ffi::TensorView out_token_ids,
    tvm::ffi::TensorView out_accepted_counts,
    tvm::ffi::TensorView workspace,
    int32_t has_draft_probs,
    int32_t has_bonus,
    int32_t has_num_draft,
    int32_t has_uniform_rand) {
  TVM_FFI_ICHECK_EQ(target_probs.device().device_type, kDLCUDA);
  const int dev_id = target_probs.device().device_id;

  TVM_FFI_ICHECK(is_i32(draft_token_ids) || is_i64(draft_token_ids));
  TVM_FFI_ICHECK(is_bf16(target_probs) || is_f32(target_probs));
  TVM_FFI_ICHECK(is_i64(seeds) && seeds.ndim() == 1 && seeds.IsContiguous());
  TVM_FFI_ICHECK((is_i64(pos) || is_i32(pos)) && pos.ndim() == 1 && pos.IsContiguous());
  TVM_FFI_ICHECK(is_i32(out_token_ids) && is_i32(out_accepted_counts));
  TVM_FFI_ICHECK(is_u8(workspace) && workspace.ndim() == 1 && workspace.IsContiguous());

  TVM_FFI_ICHECK_EQ(draft_token_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(target_probs.ndim(), 3);
  TVM_FFI_ICHECK_EQ(target_probs.stride(2), 1);

  const int64_t B64 = draft_token_ids.size(0);
  const int64_t K64 = draft_token_ids.size(1);
  const int64_t V64 = target_probs.size(2);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(B64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_EQ(target_probs.size(0), B64);
  TVM_FFI_ICHECK_EQ(seeds.size(0), B64);
  TVM_FFI_ICHECK_EQ(pos.size(0), B64);

  if (has_bonus != 0) {
    TVM_FFI_ICHECK(is_i32(bonus_token_ids) || is_i64(bonus_token_ids));
    TVM_FFI_ICHECK(bonus_token_ids.ndim() == 1 && bonus_token_ids.size(0) == B64);
    TVM_FFI_ICHECK(target_probs.size(1) == K64 || target_probs.size(1) == K64 + 1);
  } else {
    TVM_FFI_ICHECK_EQ(target_probs.size(1), K64 + 1);
  }
  if (has_draft_probs != 0) {
    TVM_FFI_ICHECK(is_bf16(draft_probs) || is_f32(draft_probs));
    TVM_FFI_ICHECK(draft_probs.ndim() == 3 && draft_probs.stride(2) == 1 &&
                   draft_probs.size(0) == B64 && draft_probs.size(1) == K64 &&
                   draft_probs.size(2) == V64);
  }
  if (has_num_draft != 0) {
    TVM_FFI_ICHECK(is_i32(num_draft_tokens) && num_draft_tokens.ndim() == 1 &&
                   num_draft_tokens.IsContiguous() && num_draft_tokens.size(0) == B64);
  }
  if (has_uniform_rand != 0) {
    TVM_FFI_ICHECK(is_f32(uniform_rand) && uniform_rand.ndim() == 2 &&
                   uniform_rand.size(0) == B64 && uniform_rand.size(1) == K64);
  }
  TVM_FFI_ICHECK(out_token_ids.ndim() == 2 && out_token_ids.size(0) == B64 &&
                 out_token_ids.size(1) == K64 + 1 && out_token_ids.stride(1) == 1);
  TVM_FFI_ICHECK(out_accepted_counts.ndim() == 1 && out_accepted_counts.size(0) == B64 &&
                 out_accepted_counts.IsContiguous());

  if (B64 == 0) return;

  const int32_t B = static_cast<int32_t>(B64);
  const int32_t K_max = static_cast<int32_t>(K64);
  const int32_t V = static_cast<int32_t>(V64);

  int32_t splits = 1;
  if (B <= 512 && V >= 2048) {
    int32_t s = 1024 / B;
    const int32_t s_v = V / 2048;
    if (s > 80) s = 80;
    if (s > s_v) s = s_v;
    if (s < 1) s = 1;
    splits = s;
  }

  uint64_t* ws_partials = nullptr;
  if (splits > 1) {
    const uint64_t needed =
        align256_u64(static_cast<uint64_t>(B) * static_cast<uint64_t>(splits) * sizeof(uint64_t));
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), needed);
    ws_partials = reinterpret_cast<uint64_t*>(workspace.data_ptr());
  }

  ProbsRejectParams params{};
  params.draft_ids = draft_token_ids.data_ptr();
  params.draft_id_s0 = draft_token_ids.stride(0);
  params.draft_id_s1 = draft_token_ids.stride(1);
  params.target_probs = target_probs.data_ptr();
  params.tp_s0 = target_probs.stride(0);
  params.tp_s1 = target_probs.stride(1);
  params.draft_probs = (has_draft_probs != 0) ? draft_probs.data_ptr() : nullptr;
  params.dp_s0 = (has_draft_probs != 0) ? draft_probs.stride(0) : 0;
  params.dp_s1 = (has_draft_probs != 0) ? draft_probs.stride(1) : 0;
  params.bonus_ids = (has_bonus != 0) ? bonus_token_ids.data_ptr() : nullptr;
  params.bonus_s0 = (has_bonus != 0) ? bonus_token_ids.stride(0) : 0;
  params.num_draft = (has_num_draft != 0) ? static_cast<const int32_t*>(num_draft_tokens.data_ptr()) : nullptr;
  params.seeds = static_cast<const int64_t*>(seeds.data_ptr());
  params.pos = pos.data_ptr();
  params.uniform_rand = (has_uniform_rand != 0) ? static_cast<const float*>(uniform_rand.data_ptr()) : nullptr;
  params.u_s0 = (has_uniform_rand != 0) ? uniform_rand.stride(0) : 0;
  params.u_s1 = (has_uniform_rand != 0) ? uniform_rand.stride(1) : 0;
  params.out_ids = static_cast<int32_t*>(out_token_ids.data_ptr());
  params.out_s0 = out_token_ids.stride(0);
  params.out_accepted = static_cast<int32_t*>(out_accepted_counts.data_ptr());
  params.ws_partials = ws_partials;
  params.B = B;
  params.K_max = K_max;
  params.V = V;
  params.splits = splits;
  params.draft_id_i64 = is_i64(draft_token_ids) ? 1u : 0u;
  params.bonus_i64 = (has_bonus != 0 && is_i64(bonus_token_ids)) ? 1u : 0u;
  params.pos_i64 = is_i64(pos) ? 1u : 0u;
  params.has_draft_probs = (has_draft_probs != 0) ? 1u : 0u;
  params.has_bonus = (has_bonus != 0) ? 1u : 0u;
  params.has_num_draft = (has_num_draft != 0) ? 1u : 0u;
  params.has_uniform_rand = (has_uniform_rand != 0) ? 1u : 0u;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  const bool t_bf16 = is_bf16(target_probs);
  const bool d_bf16 = (has_draft_probs != 0) && is_bf16(draft_probs);

  if (t_bf16 && d_bf16) {
    launch_probs_rejection<true, true>(params, stream, &pdl_attr);
  } else if (t_bf16 && !d_bf16) {
    launch_probs_rejection<true, false>(params, stream, &pdl_attr);
  } else if (!t_bf16 && d_bf16) {
    launch_probs_rejection<false, true>(params, stream, &pdl_attr);
  } else {
    launch_probs_rejection<false, false>(params, stream, &pdl_attr);
  }
}

#else
#error "Unknown LAOYAO_DSPARK_OP value"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_DSPARK_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunGumbelNoisedArgmax);
#elif LAOYAO_DSPARK_OP == 2
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsparkRejectionGreedy);
#elif LAOYAO_DSPARK_OP == 3
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsparkRejectionLogits);
#elif LAOYAO_DSPARK_OP == 4
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsparkRejectionProbs);
#endif
