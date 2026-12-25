// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `top_k_top_p_mask_logits`.
//
// Exact NaN-safe Top-K + Top-P logit masking without [N, V] sorting or probability
// materialization (512 threads / 16 warps per CTA):
//   - BF16: 2-level radix histogram (16-copy bank-conflict-free SMEM coarse + 16-slot fine
//     window + zero-atomic df64 register tail + min==max O(1) fast path).
//   - FP32:
//     * Pass 1 (p_active): zero-atomic register (max, min_finite, count_finite) scan ->
//       O(1) fast path for all-zero / all-equal / all--inf / p<=0 / +inf (zero Pass 2).
//       Top-K-only uses a 32-copy bank-conflict-free coarse histogram with warp-uniform dedup.
//     * Pass 2 (p_active, Top-P only & Combined Top-K + Top-P): 256 monotonic linear bins
//       on d = max_scaled - sc (adaptive [0, span] when span <= 18, else [0, 18) + zero-atomic
//       register-reduced tail [18, inf)) with 16 warp-private uint32 copies (5-FFMA Horner
//       q_delta + periodic flush to uint64; zero ATOMS.CAST.SPIN / expf in inner loop) and
//       guarded atomicMin/atomicMax.
//     * Exact resolution: O(1) when bin_min == bin_max; otherwise range-vector-skipped SMEM
//       gather (<=4096 entries) + in-SMEM exact df64 byte-radix (reused when Top-K & Top-P
//       hit the same bin), with exact HBM radix fallback for extreme temps or >4096 entries.
//   - Pass 3: 256-bit vectorized load/store with whole-vector `-inf` fast path.
//   - Adaptive PDL-chained Split-V for small N or wave-quantized medium N (e.g. N=192 -> 3
//     splits = 576 CTAs on 148-SM B300); Single-CTA otherwise.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <climits>
#include <cmath>
#include <cstddef>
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

#ifndef LAOYAO_TOPK_TOPP_BF16
#error "LAOYAO_TOPK_TOPP_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

namespace {

constexpr bool kBf16 = (LAOYAO_TOPK_TOPP_BF16 != 0);
constexpr int32_t kBlockThreads = 512;
constexpr int32_t kNumWarps = kBlockThreads / 32;  // 16
constexpr int32_t kMinBlocksPerSm = 2;

constexpr int32_t kSmCount = 148;
constexpr int32_t kSplitRowThreshold = 128;
constexpr int32_t kSplitMinV = 8192;
constexpr int32_t kSplitWaveMinV = 32768;

// BF16 radix constants
constexpr int32_t kHistCopiesBf16 = 16;  // 256 * 16 * 4B = 16 KiB
constexpr int32_t kFineSlotsBf16 = 16;

// FP32 linear-bin + register-tail + gather constants
constexpr int32_t kHistCopiesFp32 = 32;  // 256 * 32 * 4B = 32 KiB, zero intra-warp conflicts
constexpr int32_t kLinearBins = 256;
constexpr int32_t kLinearSlots = 257;    // [0..255]: linear bins, [256]: register-reduced tail
constexpr int32_t kRefineExpCopies = 8;  // 8 * 256 * 4B = 8 KiB replicated f32 SMEM buffers
constexpr float kTailCutoff = 18.0f;     // exp(-18) = 1.52e-8 (< 0.25% max tail mass even for V=163840)
constexpr uint32_t kGatherCap = 4096u;

constexpr uint32_t kNegInfKey = kBf16 ? 0x007Fu : 0x007FFFFFu;
constexpr uint32_t kMinFiniteKey = kBf16 ? 0x0080u : 0x00800000u;
constexpr uint32_t kPosInfKey = kBf16 ? 0xFF80u : 0xFF800000u;
constexpr uint32_t kAllMaskedKey = kBf16 ? 0xFFFFu : 0xFFFFFFFFu;

constexpr uint32_t kModeDone = 0u;
constexpr uint32_t kModeWriteOnly = 1u;
constexpr uint32_t kModeNeedPass2 = 2u;          // BF16: 2-level fine; FP32: linear 256-bin + tail
constexpr uint32_t kModeTopKOnlyPass2 = 3u;      // FP32 only: vector-skipped c1 for Top-K only
constexpr uint32_t kModeExactRadixFallback = 4u; // FP32 only: extreme temp (+inf / tiny span)

constexpr uint8_t kSlotTailExp = 254u;
constexpr uint8_t kSlotSkip = 255u;

// ---------------------------------------------------------------------------
// Host / Device Utilities & Vectorized Memory / Min-Max Helpers
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t align256_u64(uint64_t n) {
  return (n + 255ull) & ~255ull;
}

inline int32_t wave_eff_bps(int32_t ctas) {
  const int32_t waves = (ctas + kSmCount - 1) / kSmCount;
  return static_cast<int32_t>((static_cast<int64_t>(ctas) * 10000ll) /
                              (static_cast<int64_t>(waves) * kSmCount));
}

// Exact integer Split-V heuristic matching `_choose_splits` in `topk_topp_mask.py`.
inline int32_t choose_splits(int32_t N, int32_t V) {
  if (N <= 0 || V < kSplitMinV) return 1;
  if (N < kSplitRowThreshold) {
    int32_t s = (2 * kSmCount) / N;
    const int32_t s_v = V / 4096;
    if (s > 40) s = 40;
    if (s > s_v) s = s_v;
    return (s < 1) ? 1 : s;
  }
  if (N < 2 * kSmCount && V >= kSplitWaveMinV) {
    const int32_t eff1 = wave_eff_bps(N);
    if (eff1 < 8000) {
      int32_t best_s = 1;
      int32_t best_eff = eff1;
      int32_t max_s = V / 8192;
      if (max_s > 4) max_s = 4;
      for (int32_t s = 2; s <= max_s; ++s) {
        const int32_t eff_s = wave_eff_bps(N * s);
        if (eff_s > best_eff + 100) {
          best_eff = eff_s;
          best_s = s;
        }
      }
      if (best_eff >= eff1 + 1200) {
        return best_s;
      }
    }
  }
  return 1;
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

__device__ __forceinline__ uint32_t ld_shared_u32_relaxed(const uint32_t* ptr) {
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
}

inline bool is_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

struct u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 load_u32x8_l2(const void* ptr) {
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
  out.v[0] = a.x; out.v[1] = a.y; out.v[2] = a.z; out.v[3] = a.w;
  out.v[4] = b.x; out.v[5] = b.y; out.v[6] = b.z; out.v[7] = b.w;
#endif
  return out;
}

__device__ __forceinline__ void store_u32x8(void* ptr, const u32x8& val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :
      : "l"(ptr),
        "r"(val.v[0]), "r"(val.v[1]), "r"(val.v[2]), "r"(val.v[3]),
        "r"(val.v[4]), "r"(val.v[5]), "r"(val.v[6]), "r"(val.v[7])
      : "memory");
#else
  uint4 a{val.v[0], val.v[1], val.v[2], val.v[3]};
  uint4 b{val.v[4], val.v[5], val.v[6], val.v[7]};
  *reinterpret_cast<uint4*>(ptr) = a;
  *(reinterpret_cast<uint4*>(ptr) + 1) = b;
#endif
}

__device__ __forceinline__ uint4 load_u32x4_l2(const void* ptr) {
  uint4 out;
  asm volatile(
      "ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr));
  return out;
}

__device__ __forceinline__ void store_u32x4(void* ptr, const uint4& val) {
  *reinterpret_cast<uint4*>(ptr) = val;
}

__device__ __forceinline__ uint32_t max_bf16x2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ float max_bf16x2_to_f32(uint32_t w) {
  const float lo = __uint_as_float(w << 16);
  const float hi = __uint_as_float(w & 0xFFFF0000u);
  return fmaxf(lo, hi);
}

__device__ __forceinline__ uint32_t vec8_bf16_max_u32(const u32x8& vec) {
  const uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
  const uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
  const uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
  const uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
  return max_bf16x2_u32(max_bf16x2_u32(m0, m1), max_bf16x2_u32(m2, m3));
}

__device__ __forceinline__ uint32_t vec4_bf16_max_u32(const uint4& vec) {
  return max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w));
}

__device__ __forceinline__ float vec8_bf16_max_f32(const u32x8& vec) {
  return max_bf16x2_to_f32(vec8_bf16_max_u32(vec));
}

__device__ __forceinline__ float vec4_bf16_max_f32(const uint4& vec) {
  return max_bf16x2_to_f32(vec4_bf16_max_u32(vec));
}

__device__ __forceinline__ float vec8_f32_max_f32(const u32x8& vec) {
  const float m0 = fmaxf(__uint_as_float(vec.v[0]), __uint_as_float(vec.v[1]));
  const float m1 = fmaxf(__uint_as_float(vec.v[2]), __uint_as_float(vec.v[3]));
  const float m2 = fmaxf(__uint_as_float(vec.v[4]), __uint_as_float(vec.v[5]));
  const float m3 = fmaxf(__uint_as_float(vec.v[6]), __uint_as_float(vec.v[7]));
  return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

__device__ __forceinline__ float vec4_f32_max_f32(const uint4& vec) {
  return fmaxf(
      fmaxf(__uint_as_float(vec.x), __uint_as_float(vec.y)),
      fmaxf(__uint_as_float(vec.z), __uint_as_float(vec.w)));
}

__device__ __forceinline__ float vec8_f32_min_f32(const u32x8& vec) {
  const float m0 = fminf(__uint_as_float(vec.v[0]), __uint_as_float(vec.v[1]));
  const float m1 = fminf(__uint_as_float(vec.v[2]), __uint_as_float(vec.v[3]));
  const float m2 = fminf(__uint_as_float(vec.v[4]), __uint_as_float(vec.v[5]));
  const float m3 = fminf(__uint_as_float(vec.v[6]), __uint_as_float(vec.v[7]));
  return fminf(fminf(m0, m1), fminf(m2, m3));
}

__device__ __forceinline__ float vec4_f32_min_f32(const uint4& vec) {
  return fminf(
      fminf(__uint_as_float(vec.x), __uint_as_float(vec.y)),
      fminf(__uint_as_float(vec.z), __uint_as_float(vec.w)));
}

__device__ __forceinline__ bool vec8_f32_has_special(const u32x8& vec) {
  constexpr uint32_t kExpMask = 0x7F800000u;
  return (((vec.v[0] & kExpMask) == kExpMask) | ((vec.v[1] & kExpMask) == kExpMask) |
          ((vec.v[2] & kExpMask) == kExpMask) | ((vec.v[3] & kExpMask) == kExpMask) |
          ((vec.v[4] & kExpMask) == kExpMask) | ((vec.v[5] & kExpMask) == kExpMask) |
          ((vec.v[6] & kExpMask) == kExpMask) | ((vec.v[7] & kExpMask) == kExpMask));
}

__device__ __forceinline__ bool vec8_all_eq(const u32x8& vec, uint32_t w) {
  return ((vec.v[0] ^ w) | (vec.v[1] ^ w) | (vec.v[2] ^ w) | (vec.v[3] ^ w) |
          (vec.v[4] ^ w) | (vec.v[5] ^ w) | (vec.v[6] ^ w) | (vec.v[7] ^ w)) == 0u;
}

__device__ __forceinline__ bool warp_vec8_all_equal(const u32x8& vec, uint32_t& out_r0) {
  out_r0 = __shfl_sync(0xFFFFFFFFu, vec.v[0], 0);
  return __all_sync(0xFFFFFFFFu, vec8_all_eq(vec, out_r0));
}

// ---------------------------------------------------------------------------
// Order-Preserving Bit Conversions & NaN / Scaling Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool is_nan_bf16_bits(uint16_t raw) {
  return (raw & 0x7FFFu) > 0x7F80u;
}

__device__ __forceinline__ bool is_nan_f32_bits(uint32_t raw) {
  return (raw & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ uint32_t bf16_bits_to_ordered(uint16_t raw) {
  if (is_nan_bf16_bits(raw)) {
    raw = 0xFF80u;
  } else if (raw == 0x8000u) {
    raw = 0x0000u;
  }
  const uint16_t mask = (raw & 0x8000u) ? 0xFFFFu : 0x8000u;
  return static_cast<uint32_t>(static_cast<uint16_t>(raw ^ mask));
}

__device__ __forceinline__ uint32_t f32_bits_to_ordered(uint32_t raw) {
  if (is_nan_f32_bits(raw)) {
    raw = 0xFF800000u;
  } else if (raw == 0x80000000u) {
    raw = 0x00000000u;
  }
  const uint32_t mask = (raw & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return raw ^ mask;
}

__device__ __forceinline__ float ordered_to_f32(uint32_t key) {
  if constexpr (kBf16) {
    const uint16_t k16 = static_cast<uint16_t>(key);
    const uint16_t mask = (k16 & 0x8000u) ? 0x8000u : 0xFFFFu;
    const uint16_t raw = static_cast<uint16_t>(k16 ^ mask);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
  } else {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(key ^ mask);
  }
}

__device__ __forceinline__ float scale_logit(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp) {
  if (!do_scale) return val;
  const float s = use_inv ? (val * inv_temp) : (val / temp);
  return isnan(s) ? -INFINITY : s;
}

__device__ __forceinline__ float exp_weight_f32(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp, float max_scaled) {
  if (!(max_scaled > -INFINITY)) return 0.0f;
  const float sc = scale_logit(val, do_scale, use_inv, inv_temp, temp);
  if (isinf(max_scaled) && max_scaled > 0.0f) {
    return (isinf(sc) && sc > 0.0f) ? 1.0f : 0.0f;
  }
  const float diff = sc - max_scaled;
  if (!(diff > -104.0f)) return 0.0f;
  return expf(diff);
}

__device__ __forceinline__ double exp_weight_f64(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp, float max_scaled) {
  return static_cast<double>(exp_weight_f32(val, do_scale, use_inv, inv_temp, temp, max_scaled));
}

// ---------------------------------------------------------------------------
// Block / Warp Reductions & Split-V Range Helper
// ---------------------------------------------------------------------------

template <typename T, typename Op>
__device__ __forceinline__ T warp_reduce(T val, Op op) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val = op(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

template <typename T, typename Op>
__device__ __forceinline__ T block_reduce(T val, T identity, T* smem_warp, Op op) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const T wr = warp_reduce(val, op);
  if (lane == 0) smem_warp[wid] = wr;
  __syncthreads();
  if (wid == 0) {
    T cur = (lane < kNumWarps) ? smem_warp[lane] : identity;
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      cur = op(cur, __shfl_xor_sync(0xFFFFFFFFu, cur, offset));
    }
    if (lane == 0) smem_warp[0] = cur;
  }
  __syncthreads();
  return smem_warp[0];
}

__device__ __forceinline__ uint32_t block_max_u32(uint32_t val, uint32_t* smem_warp) {
  return block_reduce(val, 0u, smem_warp, [](uint32_t a, uint32_t b) { return a > b ? a : b; });
}

__device__ __forceinline__ uint32_t block_min_u32(uint32_t val, uint32_t* smem_warp) {
  return block_reduce(
      val, 0xFFFFFFFFu, smem_warp, [](uint32_t a, uint32_t b) { return a < b ? a : b; });
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t val, uint32_t* smem_warp) {
  return block_reduce(val, 0u, smem_warp, [](uint32_t a, uint32_t b) { return a + b; });
}

__device__ __forceinline__ double warp_sum_f64(double val) {
  return warp_reduce(val, [](double a, double b) { return a + b; });
}

__device__ __forceinline__ double block_sum_f64(double val, double* smem_warp) {
  return block_reduce(val, 0.0, smem_warp, [](double a, double b) { return a + b; });
}

// ---------------------------------------------------------------------------
// Full-Rate FP32 Double-Float (48-bit mantissa, zero low-rate FP64 DADD!)
// ---------------------------------------------------------------------------

struct df64 {
  float hi;
  float lo;
};

__device__ __forceinline__ df64 df64_from_f32(float x) { return {x, 0.0f}; }

__device__ __forceinline__ df64 df64_add(df64 a, df64 b) {
  const float s = __fadd_rn(a.hi, b.hi);
  const float v = __fsub_rn(s, a.hi);
  const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v));
  const float lo = __fadd_rn(__fadd_rn(a.lo, b.lo), e);
  const float hi2 = __fadd_rn(s, lo);
  return {hi2, __fsub_rn(lo, __fsub_rn(hi2, s))};
}

__device__ __forceinline__ df64 df64_add_f32(df64 a, float b) {
  const float s = __fadd_rn(a.hi, b);
  const float v = __fsub_rn(s, a.hi);
  const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b, v));
  const float lo = __fadd_rn(a.lo, e);
  const float hi2 = __fadd_rn(s, lo);
  return {hi2, __fsub_rn(lo, __fsub_rn(hi2, s))};
}

__device__ __forceinline__ df64 df64_sub(df64 a, df64 b) {
  return df64_add(a, {-b.hi, -b.lo});
}

__device__ __forceinline__ df64 df64_mul_f32(df64 a, float b) {
  const float p_hi = __fmul_rn(a.hi, b);
  const float p_lo = __fadd_rn(fmaf(a.hi, b, -p_hi), __fmul_rn(a.lo, b));
  const float hi2 = __fadd_rn(p_hi, p_lo);
  return {hi2, __fsub_rn(p_lo, __fsub_rn(hi2, p_hi))};
}

__device__ __forceinline__ bool df64_ge(df64 a, df64 b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

__device__ __forceinline__ bool df64_gt_zero(df64 a) {
  return (a.hi > 0.0f) || (a.hi == 0.0f && a.lo > 0.0f);
}

// Reconstruct exact bin exp sum from integer (cnt, q_delta = sum round(2^24*(1 - exp(-r))))
// with zero FP64 instructions: scaled = (cnt << 24) - q_delta, split into 22-bit exact FP32 chunks.
__device__ __forceinline__ df64 reconstruct_bin_exp_df64(
    uint32_t cnt, uint64_t q_delta, int32_t b, float bin_w) {
  if (cnt == 0u) return {0.0f, 0.0f};
  const uint64_t c_shifted = static_cast<uint64_t>(cnt) << 24;
  const uint64_t scaled = (c_shifted > q_delta) ? (c_shifted - q_delta) : 0ull;
  const float t2 = static_cast<float>(static_cast<uint32_t>(scaled >> 44)) * 1048576.0f;
  const float t1 = static_cast<float>(static_cast<uint32_t>((scaled >> 22) & 0x3FFFFFu)) * 0.25f;
  const float t0 = static_cast<float>(static_cast<uint32_t>(scaled & 0x3FFFFFu)) * 5.9604644775390625e-8f;
  const df64 rel = df64_add_f32(df64_add_f32(df64_from_f32(t2), t1), t0);
  const float base = expf(-static_cast<float>(b) * bin_w);
  return df64_mul_f32(rel, base);
}

__device__ __forceinline__ df64 block_sum_df64(df64 cur, df64* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const float hi_o = __shfl_xor_sync(0xFFFFFFFFu, cur.hi, offset);
    const float lo_o = __shfl_xor_sync(0xFFFFFFFFu, cur.lo, offset);
    cur = df64_add(cur, {hi_o, lo_o});
  }
  if (lane == 0) smem_warp[wid] = cur;
  __syncthreads();
  if (wid == 0) {
    df64 wcur = (lane < kNumWarps) ? smem_warp[lane] : df64{0.0f, 0.0f};
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      const float hi_o = __shfl_xor_sync(0xFFFFFFFFu, wcur.hi, offset);
      const float lo_o = __shfl_xor_sync(0xFFFFFFFFu, wcur.lo, offset);
      wcur = df64_add(wcur, {hi_o, lo_o});
    }
    if (lane == 0) smem_warp[0] = wcur;
  }
  __syncthreads();
  return smem_warp[0];
}

__device__ __forceinline__ df64 block_sum_f32_to_df64(float val, df64* smem_warp) {
  return block_sum_df64(df64_from_f32(val), smem_warp);
}

__device__ __forceinline__ df64 block_inclusive_scan_df64(
    df64 val, df64 smem_warp[kNumWarps], df64& out_total) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  df64 cur = val;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float hi_up = __shfl_up_sync(0xFFFFFFFFu, cur.hi, offset);
    const float lo_up = __shfl_up_sync(0xFFFFFFFFu, cur.lo, offset);
    if (lane >= offset) cur = df64_add(cur, {hi_up, lo_up});
  }
  if (lane == 31) smem_warp[wid] = cur;
  __syncthreads();
  if (wid == 0) {
    df64 wcur = (lane < kNumWarps) ? smem_warp[lane] : df64{0.0f, 0.0f};
#pragma unroll
    for (int offset = 1; offset < kNumWarps; offset <<= 1) {
      const float hi_up = __shfl_up_sync(0xFFFFFFFFu, wcur.hi, offset);
      const float lo_up = __shfl_up_sync(0xFFFFFFFFu, wcur.lo, offset);
      if (lane >= offset) wcur = df64_add(wcur, {hi_up, lo_up});
    }
    if (lane < kNumWarps) smem_warp[lane] = wcur;
  }
  __syncthreads();
  out_total = smem_warp[kNumWarps - 1];
  if (wid > 0) cur = df64_add(cur, smem_warp[wid - 1]);
  return cur;
}

__device__ __forceinline__ void block_scan_find_first_ge_df64(
    df64 val,
    int32_t count,
    df64 inc,
    df64 target,
    int32_t& out_chosen,
    df64& out_exc_before) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  __shared__ uint32_t s_hits[kNumWarps];
  __shared__ uint32_t s_nzs[kNumWarps];
  __shared__ int32_t s_chosen;
  __shared__ df64 s_exc;

  const bool nz = (tid < count) && df64_gt_zero(val);
  const bool hit = nz && df64_ge(inc, target);
  const uint32_t w_hit = __ballot_sync(0xFFFFFFFFu, hit);
  const uint32_t w_nz = __ballot_sync(0xFFFFFFFFu, nz);
  if (lane == 0) {
    s_hits[wid] = w_hit;
    s_nzs[wid] = w_nz;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t chosen = -1;
    for (int32_t w = 0; w < kNumWarps; ++w) {
      if (s_hits[w] != 0u) {
        chosen = (w << 5) + (__ffs(s_hits[w]) - 1);
        break;
      }
    }
    if (chosen < 0) {
      for (int32_t w = kNumWarps - 1; w >= 0; --w) {
        if (s_nzs[w] != 0u) {
          chosen = (w << 5) + (31 - __clz(s_nzs[w]));
          break;
        }
      }
    }
    s_chosen = chosen;
    s_exc = {0.0f, 0.0f};
  }
  __syncthreads();
  const int32_t chosen = s_chosen;
  if (tid == chosen) {
    s_exc = df64_sub(inc, val);
  }
  __syncthreads();
  out_chosen = chosen;
  out_exc_before = s_exc;
}

__device__ __forceinline__ void split_range_aligned16(
    int32_t V, int32_t splits, int32_t split_id, int32_t& v_start, int32_t& v_end) {
  const int32_t chunk = (((V + splits - 1) / splits) + 15) & ~15;
  v_start = split_id * chunk;
  if (v_start > V) v_start = V;
  v_end = v_start + chunk;
  if (v_end > V) v_end = V;
}

// ---------------------------------------------------------------------------
// Kernel Parameters & Shared RowState (Exact 512B matching Python sizing)
// ---------------------------------------------------------------------------

struct alignas(64) RowState {
  uint32_t mode;
  uint32_t max_key;
  uint32_t min_finite_key;
  uint32_t final_thresh;
  uint32_t c0_k;
  uint32_t rem_k;
  uint32_t num_fine_slots;
  uint32_t k_trunc;
  uint32_t p_active;
  uint32_t c_win_lo;
  uint32_t k_val;
  float lo_bound_f32;
  float hi_bound_f32;
  float max_scaled;
  float inv_temp;
  float temp;
  float top_p_val;
  float inv_bin_w;
  float bin_w;
  uint8_t do_scale;
  uint8_t use_inv;
  uint8_t use_adaptive;
  uint8_t _pad;
  uint8_t bucket_to_slot[256];
  uint8_t slot_to_bucket[16];
  uint8_t _reserved[512 - (11 * 4 + 8 * 4 + 4 + 256 + 16)];
};
static_assert(sizeof(RowState) == 512, "RowState must be exactly 512 bytes");

__device__ __forceinline__ void copy_row_state(RowState* dst, const RowState* src) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(dst)[tid] = reinterpret_cast<const uint32_t*>(src)[tid];
  }
}

struct MaskParams {
  const void* logits;
  void* out;
  int64_t in_s0;
  int64_t in_s1;
  int64_t out_s0;
  int64_t out_s1;
  const int32_t* top_k;
  const float* top_p;
  const float* temperatures;

  uint32_t* ws_coarse;
  uint32_t* ws_max_key;
  uint32_t* ws_min_key;
  uint32_t* ws_finite_cnt;
  RowState* ws_row_state;
  uint32_t* ws_fine_cnt;    // BF16: [N, 16, 256]; FP32: [N, 257]
  double* ws_tail_exp;      // BF16 only: [N]
  uint64_t* ws_fine_q;      // FP32 only: [N, 257] (u64 q_delta for 0..255, f32 tail at 256)
  uint32_t* ws_fine_min;    // FP32 only: [N, 257]
  uint32_t* ws_fine_max;    // FP32 only: [N, 257]

  int32_t S;
  int32_t V;
  int32_t splits;
  uint8_t has_top_k;
  uint8_t has_top_p;
  uint8_t has_temp;
  uint8_t in_place;
};

__device__ __forceinline__ void get_row_ptrs(
    const MaskParams& p, int32_t row_id, int32_t& b_idx, const void*& in_row, void*& out_row) {
  int32_t s_idx = 0;
  if (p.S == 1) {
    b_idx = row_id;
  } else {
    b_idx = row_id / p.S;
    s_idx = row_id - b_idx * p.S;
  }
  const int64_t in_off = static_cast<int64_t>(b_idx) * p.in_s0 + static_cast<int64_t>(s_idx) * p.in_s1;
  const int64_t out_off = static_cast<int64_t>(b_idx) * p.out_s0 + static_cast<int64_t>(s_idx) * p.out_s1;
  if constexpr (kBf16) {
    in_row = static_cast<const uint16_t*>(p.logits) + in_off;
    out_row = static_cast<uint16_t*>(p.out) + out_off;
  } else {
    in_row = static_cast<const uint32_t*>(p.logits) + in_off;
    out_row = static_cast<uint32_t*>(p.out) + out_off;
  }
}

struct RowConfig {
  bool k_active;
  bool p_active;
  bool do_scale;
  bool use_inv;
  int32_t k_val;
  float p_val;
  float temp;
  float inv_temp;
};

__device__ __forceinline__ RowConfig load_row_config(const MaskParams& p, int32_t b_idx) {
  RowConfig cfg{};
  cfg.temp = (p.has_temp != 0u) ? p.temperatures[b_idx] : 1.0f;
  if ((p.has_temp != 0u) && !(cfg.temp > 0.0f)) {
    cfg.use_inv = true;
    cfg.p_val = 1.0f;
    cfg.inv_temp = 1.0f;
    return cfg;
  }
  cfg.do_scale = (p.has_temp != 0u) && (cfg.temp != 1.0f);
  cfg.inv_temp = cfg.do_scale ? (1.0f / cfg.temp) : 1.0f;
  cfg.use_inv = (!cfg.do_scale) ||
                (isfinite(cfg.inv_temp) && cfg.inv_temp > 0.0f &&
                 cfg.temp > 1e-30f && cfg.temp < 1e30f);
  cfg.k_val = (p.has_top_k != 0u) ? p.top_k[b_idx] : 0;
  cfg.k_active = (p.has_top_k != 0u) && (cfg.k_val > 0) && (cfg.k_val < p.V);
  cfg.p_val = (p.has_top_p != 0u) ? p.top_p[b_idx] : 1.0f;
  cfg.p_active = (p.has_top_p != 0u) && !isnan(cfg.p_val) && !(cfg.p_val >= 1.0f);
  return cfg;
}

// ---------------------------------------------------------------------------
// Fast Vectorized Slice Scanners (With Vector-Max & Range Skip) & Writers
// ---------------------------------------------------------------------------

template <bool kFilterLo, bool kFilterHi = false, typename Fn>
__device__ __forceinline__ void scan_slice_ordered(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    float lo_bound_f32,
    float hi_bound_f32,
    Fn&& fn) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if constexpr (kBf16) {
    const uint16_t* p = static_cast<const uint16_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16) {
      const int32_t n_vec = (v_end - v_start) / 16;
      vec_end = v_start + n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 16);
        if constexpr (kFilterLo) {
          if (!(vec8_bf16_max_f32(vec) >= lo_bound_f32)) continue;
        }
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          const uint32_t word = vec.v[w];
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(word & 0xFFFFu)));
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(word >> 16)));
        }
      }
    } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 8) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + v_start + vi * 8);
        if constexpr (kFilterLo) {
          if (!(vec4_bf16_max_f32(vec) >= lo_bound_f32)) continue;
        }
        const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(words[w] & 0xFFFFu)));
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(words[w] >> 16)));
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      fn(bf16_bits_to_ordered(p[i]));
    }
  } else {
    const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 8);
        if constexpr (kFilterLo) {
          if (!(vec8_f32_max_f32(vec) >= lo_bound_f32)) continue;
        }
        if constexpr (kFilterHi) {
          if (!(vec8_f32_min_f32(vec) <= hi_bound_f32)) continue;
        }
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          fn(f32_bits_to_ordered(vec.v[w]));
        }
      }
    } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 4) {
      const int32_t n_vec = (v_end - v_start) / 4;
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + v_start + vi * 4);
        if constexpr (kFilterLo) {
          if (!(vec4_f32_max_f32(vec) >= lo_bound_f32)) continue;
        }
        if constexpr (kFilterHi) {
          if (!(vec4_f32_min_f32(vec) <= hi_bound_f32)) continue;
        }
        fn(f32_bits_to_ordered(vec.x));
        fn(f32_bits_to_ordered(vec.y));
        fn(f32_bits_to_ordered(vec.z));
        fn(f32_bits_to_ordered(vec.w));
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      fn(f32_bits_to_ordered(p[i]));
    }
  }
}

template <bool kFilterLo, typename Fn>
__device__ __forceinline__ void scan_slice_ordered(
    const void* row_ptr, int32_t v_start, int32_t v_end, float lo_bound_f32, Fn&& fn) {
  scan_slice_ordered<kFilterLo, false>(
      row_ptr, v_start, v_end, lo_bound_f32, INFINITY, static_cast<Fn&&>(fn));
}

__device__ __forceinline__ uint32_t sanitize_bf16x2_word(uint32_t word, bool& changed) {
  uint16_t lo = static_cast<uint16_t>(word & 0xFFFFu);
  uint16_t hi = static_cast<uint16_t>(word >> 16);
  if (is_nan_bf16_bits(lo)) { lo = 0xFF80u; changed = true; }
  if (is_nan_bf16_bits(hi)) { hi = 0xFF80u; changed = true; }
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t mask_bf16x2_word(
    uint32_t word, uint32_t thresh_key, bool& changed) {
  uint16_t lo = static_cast<uint16_t>(word & 0xFFFFu);
  uint16_t hi = static_cast<uint16_t>(word >> 16);
  if (bf16_bits_to_ordered(lo) < thresh_key) {
    if (lo != 0xFF80u) changed = true;
    lo = 0xFF80u;
  }
  if (bf16_bits_to_ordered(hi) < thresh_key) {
    if (hi != 0xFF80u) changed = true;
    hi = 0xFF80u;
  }
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <bool kSanitizeOnly>
__device__ __forceinline__ uint32_t transform_word(
    uint32_t word, uint32_t thresh_key, bool& changed) {
  if constexpr (kBf16) {
    return kSanitizeOnly ? sanitize_bf16x2_word(word, changed)
                         : mask_bf16x2_word(word, thresh_key, changed);
  } else {
    if constexpr (kSanitizeOnly) {
      if (is_nan_f32_bits(word)) { changed = true; return 0xFF800000u; }
      return word;
    } else {
      if (f32_bits_to_ordered(word) < thresh_key) {
        if (word != 0xFF800000u) changed = true;
        return 0xFF800000u;
      }
      return word;
    }
  }
}

template <bool kSanitizeOnly>
__device__ __forceinline__ void write_slice(
    const void* in_row,
    void* out_row,
    int32_t v_start,
    int32_t v_end,
    uint32_t thresh_key,
    bool in_place) {
  using ElemT = std::conditional_t<kBf16, uint16_t, uint32_t>;
  constexpr uint32_t kNegInfWord = kBf16 ? 0xFF80FF80u : 0xFF800000u;
  constexpr ElemT kNegInfElem = static_cast<ElemT>(kBf16 ? 0xFF80u : 0xFF800000u);
  constexpr int32_t kVec8Elems = kBf16 ? 16 : 8;
  constexpr int32_t kVec4Elems = kBf16 ? 8 : 4;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool all_masked = (!kSanitizeOnly) && (thresh_key == kAllMaskedKey);
  const float thresh_f32 = (!kSanitizeOnly && !all_masked) ? ordered_to_f32(thresh_key) : INFINITY;
  const u32x8 kAllNegInfVec{{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord,
                             kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord}};
  const uint4 kAllNegInf4{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord};

  const ElemT* ip = static_cast<const ElemT*>(in_row);
  ElemT* op = static_cast<ElemT*>(out_row);
  const uintptr_t ia = reinterpret_cast<uintptr_t>(ip + v_start);
  const uintptr_t oa = reinterpret_cast<uintptr_t>(op + v_start);
  int32_t vec_end = v_start;

  if (((ia | oa) & 31u) == 0u && (v_end - v_start) >= kVec8Elems) {
    const int32_t n_vec = (v_end - v_start) / kVec8Elems;
    vec_end = v_start + n_vec * kVec8Elems;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const int32_t off = v_start + vi * kVec8Elems;
      if constexpr (!kSanitizeOnly) {
        if (all_masked) {
          store_u32x8(op + off, kAllNegInfVec);
          continue;
        }
      }
      u32x8 vec = load_u32x8_l2(ip + off);
      if constexpr (!kSanitizeOnly) {
        const float vmax = kBf16 ? vec8_bf16_max_f32(vec) : vec8_f32_max_f32(vec);
        if (!(vmax >= thresh_f32)) {
          if (!in_place || !vec8_all_eq(vec, kNegInfWord)) {
            store_u32x8(op + off, kAllNegInfVec);
          }
          continue;
        }
      }
      bool changed = false;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        vec.v[w] = transform_word<kSanitizeOnly>(vec.v[w], thresh_key, changed);
      }
      if (!in_place || changed) {
        store_u32x8(op + off, vec);
      }
    }
  } else if (((ia | oa) & 15u) == 0u && (v_end - v_start) >= kVec4Elems) {
    const int32_t n_vec = (v_end - v_start) / kVec4Elems;
    vec_end = v_start + n_vec * kVec4Elems;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const int32_t off = v_start + vi * kVec4Elems;
      if constexpr (!kSanitizeOnly) {
        if (all_masked) {
          store_u32x4(op + off, kAllNegInf4);
          continue;
        }
      }
      uint4 vec = load_u32x4_l2(ip + off);
      if constexpr (!kSanitizeOnly) {
        const float vmax = kBf16 ? vec4_bf16_max_f32(vec) : vec4_f32_max_f32(vec);
        if (!(vmax >= thresh_f32)) {
          store_u32x4(op + off, kAllNegInf4);
          continue;
        }
      }
      bool changed = false;
      vec.x = transform_word<kSanitizeOnly>(vec.x, thresh_key, changed);
      vec.y = transform_word<kSanitizeOnly>(vec.y, thresh_key, changed);
      vec.z = transform_word<kSanitizeOnly>(vec.z, thresh_key, changed);
      vec.w = transform_word<kSanitizeOnly>(vec.w, thresh_key, changed);
      if (!in_place || changed) {
        store_u32x4(op + off, vec);
      }
    }
  }
  for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
    ElemT raw = ip[i];
    bool changed = false;
    if constexpr (kSanitizeOnly) {
      const bool is_nan = kBf16 ? is_nan_bf16_bits(static_cast<uint16_t>(raw))
                                : is_nan_f32_bits(static_cast<uint32_t>(raw));
      if (is_nan) { raw = kNegInfElem; changed = true; }
    } else {
      const uint32_t key = kBf16 ? bf16_bits_to_ordered(static_cast<uint16_t>(raw))
                                 : f32_bits_to_ordered(static_cast<uint32_t>(raw));
      if (key < thresh_key) {
        if (raw != kNegInfElem) changed = true;
        raw = kNegInfElem;
      }
    }
    if (!in_place || changed) {
      op[i] = raw;
    }
  }
}

// Descending suffix scan over hist[start..0] to locate the bucket containing target_k.
__device__ __forceinline__ void find_kth_bucket_desc(
    const uint32_t* hist, int32_t start, uint32_t target_k, uint32_t& out_b, uint32_t& out_rem) {
  uint32_t suffix = 0u;
  out_b = 0u;
  out_rem = target_k;
  for (int32_t b = start; b >= 0; --b) {
    const uint32_t cnt = hist[b];
    if (suffix + cnt >= target_k) {
      out_b = static_cast<uint32_t>(b);
      out_rem = target_k - suffix;
      return;
    }
    suffix += cnt;
  }
}

// Descending mass scan over mass[hi..lo] to locate first bucket reaching target.
__device__ __forceinline__ void find_mass_bucket_desc_f64(
    const double* mass,
    int32_t hi,
    int32_t lo,
    double target,
    int32_t fallback,
    uint32_t& out_b,
    double& out_acc_before,
    double start_acc = 0.0) {
  double acc = start_acc;
  int32_t chosen = -1;
  int32_t last_nz = -1;
  double acc_before_last = start_acc;
  for (int32_t c = hi; c >= lo; --c) {
    const double ce = mass[c];
    if (ce > 0.0) {
      acc_before_last = acc;
      last_nz = c;
      if (acc + ce >= target) {
        chosen = c;
        break;
      }
      acc += ce;
    }
  }
  if (chosen < 0) {
    chosen = (last_nz >= 0) ? last_nz : fallback;
    acc = acc_before_last;
  }
  out_b = static_cast<uint32_t>(chosen);
  out_acc_before = acc;
}

// Unified Pass 1 analysis for BF16 & FP32: O(1) fast paths + Pass 2 / fallback dispatch.
__device__ __forceinline__ void analyze_pass1_to_state(
    const uint32_t* coarse_cnt,  // BF16: always valid; FP32: valid only when k_active && !p_active
    uint32_t max_key,
    uint32_t min_finite_key,
    uint32_t total_finite,
    int32_t V,
    bool in_place,
    const RowConfig& cfg,
    RowState& st) {
  if (static_cast<int32_t>(threadIdx.x) == 0) {
    const float max_val = (max_key > kNegInfKey) ? ordered_to_f32(max_key) : -INFINITY;
    const float max_scaled = (max_key > kNegInfKey)
        ? scale_logit(max_val, cfg.do_scale, cfg.use_inv, cfg.inv_temp, cfg.temp)
        : -INFINITY;

    st.max_key = max_key;
    st.min_finite_key = min_finite_key;
    st.final_thresh = kMinFiniteKey;
    st.c0_k = 0u;
    st.rem_k = 0u;
    st.num_fine_slots = 0u;
    st.k_trunc = 0u;
    st.p_active = cfg.p_active ? 1u : 0u;
    st.c_win_lo = 0u;
    st.k_val = static_cast<uint32_t>(cfg.k_val > 0 ? cfg.k_val : 0);
    st.lo_bound_f32 = -INFINITY;
    st.hi_bound_f32 = INFINITY;
    st.max_scaled = max_scaled;
    st.inv_temp = cfg.inv_temp;
    st.temp = cfg.temp;
    st.top_p_val = cfg.p_val;
    st.bin_w = kTailCutoff / static_cast<float>(kLinearBins);  // 18/256 = 0.0703125 exact
    st.inv_bin_w = nextafterf(static_cast<float>(kLinearBins) / kTailCutoff, 0.0f);
    st.do_scale = cfg.do_scale ? 1u : 0u;
    st.use_inv = cfg.use_inv ? 1u : 0u;
    st.use_adaptive = 0u;

    if (total_finite == 0u) {
      st.mode = kModeWriteOnly;
      st.final_thresh = kAllMaskedKey;
    } else if (min_finite_key == max_key) {
      st.final_thresh = max_key;
      st.mode = (in_place && total_finite == static_cast<uint32_t>(V)) ? kModeDone : kModeWriteOnly;
    } else if (cfg.p_active && cfg.p_val <= 0.0f) {
      st.mode = kModeWriteOnly;
      st.final_thresh = max_key;
    } else if (cfg.p_active && max_key == kPosInfKey && (!cfg.do_scale || cfg.temp >= 1.0f)) {
      st.mode = kModeWriteOnly;
      st.final_thresh = kPosInfKey;
    } else {
      const bool k_trunc = cfg.k_active && (total_finite > static_cast<uint32_t>(cfg.k_val));
      st.k_trunc = k_trunc ? 1u : 0u;

      if (!k_trunc && !cfg.p_active) {
        st.final_thresh = kMinFiniteKey;
        st.mode = (in_place && total_finite == static_cast<uint32_t>(V)) ? kModeDone : kModeWriteOnly;
      } else if constexpr (kBf16) {
        const uint32_t c_max = max_key >> 8;
        uint32_t c0_k = 0u, rem_k = 0u;
        if (k_trunc) {
          find_kth_bucket_desc(
              coarse_cnt, static_cast<int32_t>(c_max), static_cast<uint32_t>(cfg.k_val), c0_k, rem_k);
          st.c0_k = c0_k;
          st.rem_k = rem_k;
          uint32_t k_lo = c0_k << 8;
          if (k_lo < kMinFiniteKey) k_lo = kMinFiniteKey;
          st.lo_bound_f32 = ordered_to_f32(k_lo);
        }
        st.mode = kModeNeedPass2;
        for (int32_t c = 0; c < 256; ++c) st.bucket_to_slot[c] = kSlotSkip;
        uint32_t num_slots = 0u;
        if (k_trunc) {
          st.bucket_to_slot[c0_k] = 0u;
          st.slot_to_bucket[0] = static_cast<uint8_t>(c0_k);
          num_slots = 1u;
        }
        if (cfg.p_active) {
          uint32_t c_win_lo = c_max;
          int32_t c = static_cast<int32_t>(c_max);
          for (; c >= static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] == 0u) continue;
            if (st.bucket_to_slot[c] != kSlotSkip) {
              c_win_lo = static_cast<uint32_t>(c);
              continue;
            }
            if (num_slots < static_cast<uint32_t>(kFineSlotsBf16)) {
              st.bucket_to_slot[c] = static_cast<uint8_t>(num_slots);
              st.slot_to_bucket[num_slots] = static_cast<uint8_t>(c);
              num_slots++;
              c_win_lo = static_cast<uint32_t>(c);
            } else {
              break;
            }
          }
          for (; c > static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] > 0u) st.bucket_to_slot[c] = kSlotTailExp;
          }
          if (!k_trunc && c == 0 && coarse_cnt[0] > 0u && st.bucket_to_slot[0] == kSlotSkip) {
            st.bucket_to_slot[0] = kSlotTailExp;
          }
          st.c_win_lo = c_win_lo;
        } else {
          st.c_win_lo = c0_k;
        }
        st.num_fine_slots = num_slots;
      } else {
        if (cfg.p_active) {
          const float min_val = ordered_to_f32(min_finite_key);
          const float min_scaled =
              scale_logit(min_val, cfg.do_scale, cfg.use_inv, cfg.inv_temp, cfg.temp);
          const float span = max_scaled - min_scaled;
          if (cfg.use_inv && isfinite(max_scaled) && (span > 1e-30f)) {
            st.mode = kModeNeedPass2;
            if (isfinite(span) && span <= kTailCutoff) {
              const float bw = span / static_cast<float>(kLinearBins - 1);
              const float inv_w = nextafterf(static_cast<float>(kLinearBins - 1) / span, 0.0f);
              if (isfinite(inv_w) && inv_w > 0.0f && isfinite(bw) && bw > 0.0f) {
                st.use_adaptive = 1u;
                st.bin_w = bw;
                st.inv_bin_w = inv_w;
              }
            }
            if (!k_trunc && isfinite(max_val)) {
              const float cand_lo = cfg.do_scale ? (max_val - 105.0f * cfg.temp) : (max_val - 105.0f);
              if (isfinite(cand_lo) && (total_finite < static_cast<uint32_t>(V) || min_val < cand_lo)) {
                const float sc_lo =
                    scale_logit(cand_lo, cfg.do_scale, cfg.use_inv, cfg.inv_temp, cfg.temp);
                if (sc_lo - max_scaled <= -104.5f) st.lo_bound_f32 = cand_lo;
              }
            }
          } else {
            // Extreme temperature (!use_inv, +inf overflow, or span <= 1e-30f): exact radix fallback.
            st.mode = kModeExactRadixFallback;
          }
        } else {
          uint32_t c0_k = 0u, rem_k = 0u;
          find_kth_bucket_desc(
              coarse_cnt, static_cast<int32_t>(max_key >> 24),
              static_cast<uint32_t>(cfg.k_val), c0_k, rem_k);
          st.c0_k = c0_k;
          st.rem_k = rem_k;
          uint32_t k_lo = c0_k << 24;
          if (k_lo < kMinFiniteKey) k_lo = kMinFiniteKey;
          uint32_t k_hi = (c0_k << 24) | 0x00FFFFFFu;
          if (k_hi > kPosInfKey) k_hi = kPosInfKey;
          st.lo_bound_f32 = ordered_to_f32(k_lo);
          st.hi_bound_f32 = ordered_to_f32(k_hi);
          st.mode = kModeTopKOnlyPass2;
        }
      }
    }
  }
  __syncthreads();
}

// ===========================================================================
// BF16 PATH (2-Level Radix Histogram + O(1) Min==Max Fast Path)
// ===========================================================================

__device__ __forceinline__ void smem_red_add1(uint32_t* ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void build_coarse_hist_bf16_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    uint32_t hist_16[257][kHistCopiesBf16],
    uint32_t coarse_out[256],
    uint32_t smem_warp_a[kNumWarps],
    uint32_t smem_warp_b[kNumWarps],
    uint32_t& out_max_key,
    uint32_t& out_min_key,
    uint32_t& out_finite_cnt) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t copy_id = tid & (kHistCopiesBf16 - 1);

  uint32_t* flat = &hist_16[0][0];
#pragma unroll
  for (int32_t i = tid; i < 256 * kHistCopiesBf16; i += kBlockThreads) {
    flat[i] = 0u;
  }
  __syncthreads();

  const uint16_t* p = static_cast<const uint16_t*>(row_ptr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
  int32_t vec_end = v_start;
  uint32_t max_bf16x2 = 0xFF80FF80u;
  uint32_t local_min = 0xFFFFFFFFu;
  uint32_t local_cnt = 0u;

  auto accum_bf16_raw = [&](uint16_t raw) {
    const uint32_t key = bf16_bits_to_ordered(raw);
    const bool finite = (key > kNegInfKey);
    local_min = finite ? ((key < local_min) ? key : local_min) : local_min;
    local_cnt += finite ? 1u : 0u;
    smem_red_add1(&hist_16[finite ? (key >> 8) : 256u][copy_id]);
  };

  if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16) {
    const int32_t n_vec = (v_end - v_start) / 16;
    vec_end = v_start + n_vec * 16;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const u32x8 vec = load_u32x8_l2(p + v_start + vi * 16);
      max_bf16x2 = max_bf16x2_u32(max_bf16x2, vec8_bf16_max_u32(vec));
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        const uint32_t word = vec.v[w];
        accum_bf16_raw(static_cast<uint16_t>(word & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(word >> 16));
      }
    }
  } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 8) {
    const int32_t n_vec = (v_end - v_start) / 8;
    vec_end = v_start + n_vec * 8;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const uint4 vec = load_u32x4_l2(p + v_start + vi * 8);
      max_bf16x2 = max_bf16x2_u32(max_bf16x2, vec4_bf16_max_u32(vec));
      const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        accum_bf16_raw(static_cast<uint16_t>(words[w] & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(words[w] >> 16));
      }
    }
  }
  const uint32_t k_lo = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 & 0xFFFFu));
  const uint32_t k_hi = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 >> 16));
  uint32_t local_max = (k_lo > k_hi) ? k_lo : k_hi;
  for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
    const uint32_t key = bf16_bits_to_ordered(p[i]);
    const bool finite = (key > kNegInfKey);
    local_max = finite ? ((key > local_max) ? key : local_max) : local_max;
    local_min = finite ? ((key < local_min) ? key : local_min) : local_min;
    local_cnt += finite ? 1u : 0u;
    smem_red_add1(&hist_16[finite ? (key >> 8) : 256u][copy_id]);
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t c = 0; c < kHistCopiesBf16; ++c) {
      sum += hist_16[tid][c];
    }
    coarse_out[tid] = sum;
  }
  out_max_key = block_max_u32(local_max, smem_warp_a);
  out_min_key = block_min_u32(local_min, smem_warp_b);
  out_finite_cnt = block_sum_u32(local_cnt, smem_warp_a);
}

__device__ __forceinline__ double build_pass2_bf16_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    uint32_t fine_cnt[kFineSlotsBf16][256],
    double smem_warp_f64[kNumWarps]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t num_slots = st.num_fine_slots;

  if (tid < 256) {
    for (uint32_t s = 0u; s < num_slots; ++s) {
      fine_cnt[s][tid] = 0u;
    }
  }
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  df64 reg_tail_exp = {0.0f, 0.0f};

  auto process = [&](uint32_t key) {
    if (key > kNegInfKey) {
      const uint8_t slot = st.bucket_to_slot[key >> 8];
      if (slot < kFineSlotsBf16) {
        atomicAdd(&fine_cnt[slot][key & 0xFFu], 1u);
      } else if (slot == kSlotTailExp) {
        const float w = exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) reg_tail_exp = df64_add_f32(reg_tail_exp, w);
      }
    }
  };

  if (st.k_trunc != 0u) {
    scan_slice_ordered<true>(row_ptr, v_start, v_end, st.lo_bound_f32, process);
  } else {
    scan_slice_ordered<false>(row_ptr, v_start, v_end, -INFINITY, process);
  }
  __syncthreads();

  return (st.p_active != 0u)
             ? block_sum_f64(
                   static_cast<double>(reg_tail_exp.hi) + static_cast<double>(reg_tail_exp.lo),
                   smem_warp_f64)
             : 0.0;
}

__device__ __forceinline__ void find_tail_coarse_bucket_bf16(
    const void* row_ptr,
    int32_t V,
    uint32_t t_k_key,
    double rem_mass_in_tail,
    const RowState& st,
    double tmp_exp_f64[256],
    uint32_t& out_cp,
    double& out_cum_before_cp_in_tail) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 256) tmp_exp_f64[tid] = 0.0;
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  const uint32_t c_win_lo = st.c_win_lo;

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key) {
      const uint32_t c = key >> 8;
      if (c < c_win_lo && st.bucket_to_slot[c] == kSlotTailExp) {
        const double w = exp_weight_f64(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0) atomicAdd(&tmp_exp_f64[c], w);
      }
    }
  });
  __syncthreads();

  __shared__ uint32_t s_cp;
  __shared__ double s_acc;
  if (tid == 0) {
    const int32_t c_lo_bound = (st.k_trunc != 0u) ? (static_cast<int32_t>(st.c0_k) + 1) : 0;
    uint32_t chosen = 0u;
    double acc = 0.0;
    find_mass_bucket_desc_f64(
        tmp_exp_f64, static_cast<int32_t>(c_win_lo) - 1, c_lo_bound,
        rem_mass_in_tail, c_lo_bound, chosen, acc);
    s_cp = chosen;
    s_acc = acc;
  }
  __syncthreads();
  out_cp = s_cp;
  out_cum_before_cp_in_tail = s_acc;
}

__device__ __forceinline__ uint32_t resolve_bf16_threshold(
    const void* row_ptr,
    int32_t V,
    const RowState& st,
    const uint32_t* fine_cnt_base,
    double tail_exp,
    double coarse_exp[256],
    uint32_t smem_tmp_cnt[256],
    double smem_tmp_w[256]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_tk_key;
  __shared__ uint32_t s_branch;
  __shared__ uint32_t s_cp;
  __shared__ uint32_t s_final_thresh;
  __shared__ double s_target_mass;
  __shared__ double s_cum_above_cp;
  __shared__ double s_sum_top;

  if (tid == 0) {
    if (st.k_trunc != 0u) {
      uint32_t fk = 0u, dummy_rem = 0u;
      find_kth_bucket_desc(fine_cnt_base, 255, st.rem_k, fk, dummy_rem);
      s_tk_key = (st.c0_k << 8) | fk;
    } else {
      s_tk_key = kMinFiniteKey;
    }
  }
  __syncthreads();
  const uint32_t t_k_key = s_tk_key;

  if (st.p_active == 0u) {
    return t_k_key;
  }

  if (tid < 256) coarse_exp[tid] = 0.0;
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  const uint32_t num_slots = st.num_fine_slots;
  const uint32_t wid = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);

  if (wid < num_slots) {
    const uint32_t c = static_cast<uint32_t>(st.slot_to_bucket[wid]);
    const uint32_t* cnt_slot = fine_cnt_base + static_cast<size_t>(wid) * 256u;
    double local_sum = 0.0;
#pragma unroll
    for (uint32_t f = lane; f < 256u; f += 32u) {
      const uint32_t cnt = cnt_slot[f];
      const uint32_t key = (c << 8) | f;
      if (cnt > 0u && key >= t_k_key) {
        local_sum += static_cast<double>(cnt) *
                     exp_weight_f64(ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
    local_sum = warp_sum_f64(local_sum);
    if (lane == 0u) coarse_exp[c] = local_sum;
  }
  __syncthreads();

  if (tid == 0) {
    const uint32_t c_max = st.max_key >> 8;
    const uint32_t c_win_lo = st.c_win_lo;
    double sum_top = 0.0;
    for (int32_t c = static_cast<int32_t>(c_max); c >= static_cast<int32_t>(c_win_lo); --c) {
      sum_top += coarse_exp[c];
    }
    const bool has_sep_c0k = (st.k_trunc != 0u) && (st.c0_k < c_win_lo);
    const double c0k_mass = has_sep_c0k ? coarse_exp[st.c0_k] : 0.0;
    const double Z = sum_top + tail_exp + c0k_mass;
    s_sum_top = sum_top;

    if (!(Z > 0.0)) {
      s_branch = 0u;
      s_final_thresh = (t_k_key > st.max_key) ? t_k_key : st.max_key;
    } else {
      const double target_mass = static_cast<double>(st.top_p_val) * Z;
      s_target_mass = target_mass;
      if (sum_top >= target_mass || (!(tail_exp > 0.0) && !has_sep_c0k)) {
        uint32_t chosen = 0u;
        double acc = 0.0;
        find_mass_bucket_desc_f64(
            coarse_exp, static_cast<int32_t>(c_max), static_cast<int32_t>(c_win_lo),
            target_mass, static_cast<int32_t>(c_max), chosen, acc);
        s_branch = 1u;
        s_cp = chosen;
        s_cum_above_cp = acc;
      } else if (sum_top + tail_exp >= target_mass || !(c0k_mass > 0.0)) {
        s_branch = 2u;
      } else {
        s_branch = 1u;
        s_cp = st.c0_k;
        s_cum_above_cp = sum_top + tail_exp;
      }
    }
  }
  __syncthreads();

  if (s_branch == 0u) return s_final_thresh;

  uint32_t c_p = s_cp;
  double cum_above_cp = s_cum_above_cp;
  if (s_branch == 2u) {
    double tail_acc = 0.0;
    find_tail_coarse_bucket_bf16(
        row_ptr, V, t_k_key, s_target_mass - s_sum_top, st, smem_tmp_w, c_p, tail_acc);
    cum_above_cp = s_sum_top + tail_acc;
  }

  const uint8_t slot_p = st.bucket_to_slot[c_p];
  const uint32_t* cnt_p = nullptr;
  if (slot_p < num_slots) {
    cnt_p = fine_cnt_base + static_cast<size_t>(slot_p) * 256u;
  } else {
    if (tid < 256) smem_tmp_cnt[tid] = 0u;
    __syncthreads();
    scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
      if (key >= t_k_key && (key >> 8) == c_p) {
        atomicAdd(&smem_tmp_cnt[key & 0xFFu], 1u);
      }
    });
    __syncthreads();
    cnt_p = smem_tmp_cnt;
  }

  if (tid < 256) {
    const uint32_t cnt = cnt_p[tid];
    const uint32_t key = (c_p << 8) | static_cast<uint32_t>(tid);
    double w = 0.0;
    if (cnt > 0u && key >= t_k_key) {
      w = static_cast<double>(cnt) *
          exp_weight_f64(ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
    }
    smem_tmp_w[tid] = w;
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t chosen_f = 255u;
    double dummy_acc = 0.0;
    find_mass_bucket_desc_f64(
        smem_tmp_w, 255, 0, s_target_mass, 255, chosen_f, dummy_acc, cum_above_cp);
    const uint32_t t_p_key = (c_p << 8) | chosen_f;
    s_final_thresh = (t_k_key > t_p_key) ? t_k_key : t_p_key;
  }
  __syncthreads();
  return s_final_thresh;
}

// ===========================================================================
// FP32 PATH (Fast Register Pass 1 + 256 Warp-Private Linear Bins + Reg Tail)
// ===========================================================================

// Pass 1 for FP32 p_active (Top-P only & Combined Top-K+Top-P): pure FP32 register scan!
__device__ __forceinline__ void scan_minmax_fp32_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    uint32_t smem_warp_a[kNumWarps],
    uint32_t smem_warp_b[kNumWarps],
    uint32_t& out_max_key,
    uint32_t& out_min_key,
    uint32_t& out_finite_cnt) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
  int32_t vec_end = v_start;

  float fmax_local = -INFINITY;
  float fmin_local = INFINITY;
  uint32_t local_cnt = 0u;

  auto step_f32 = [&](uint32_t raw) {
    const float v = __uint_as_float(raw);
    if (v > -INFINITY) {
      fmin_local = fminf(fmin_local, v);
      local_cnt++;
    }
  };

  if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8) {
    const int32_t n_vec = (v_end - v_start) / 8;
    vec_end = v_start + n_vec * 8;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const u32x8 vec = load_u32x8_l2(p + v_start + vi * 8);
      fmax_local = fmaxf(fmax_local, vec8_f32_max_f32(vec));
      if (!vec8_f32_has_special(vec)) {
        fmin_local = fminf(fmin_local, vec8_f32_min_f32(vec));
        local_cnt += 8u;
      } else {
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          step_f32(vec.v[w]);
        }
      }
    }
  } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 4) {
    const int32_t n_vec = (v_end - v_start) / 4;
    vec_end = v_start + n_vec * 4;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const uint4 vec = load_u32x4_l2(p + v_start + vi * 4);
      fmax_local = fmaxf(fmax_local, vec4_f32_max_f32(vec));
      step_f32(vec.x);
      step_f32(vec.y);
      step_f32(vec.z);
      step_f32(vec.w);
    }
  }
  for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
    const float v = __uint_as_float(p[i]);
    fmax_local = fmaxf(fmax_local, v);
    if (v > -INFINITY) {
      fmin_local = fminf(fmin_local, v);
      local_cnt++;
    }
  }

  const uint32_t local_max = (local_cnt > 0u) ? f32_bits_to_ordered(__float_as_uint(fmax_local)) : kNegInfKey;
  const uint32_t local_min = (local_cnt > 0u) ? f32_bits_to_ordered(__float_as_uint(fmin_local)) : 0xFFFFFFFFu;

  out_max_key = block_max_u32(local_max, smem_warp_a);
  out_min_key = block_min_u32(local_min, smem_warp_b);
  out_finite_cnt = block_sum_u32(local_cnt, smem_warp_a);
}

// Pass 1 for FP32 Top-K ONLY: 32-copy bank-conflict-free coarse histogram + min/max.
__device__ __forceinline__ void build_coarse_hist_fp32_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    uint32_t hist_32[256][kHistCopiesFp32],
    uint32_t coarse_out[256],
    uint32_t smem_warp_a[kNumWarps],
    uint32_t smem_warp_b[kNumWarps],
    uint32_t& out_max_key,
    uint32_t& out_min_key,
    uint32_t& out_finite_cnt) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;

  uint32_t* flat = &hist_32[0][0];
#pragma unroll
  for (int32_t i = tid; i < 256 * kHistCopiesFp32; i += kBlockThreads) {
    flat[i] = 0u;
  }
  __syncthreads();

  uint32_t local_max = kNegInfKey;
  uint32_t local_min = 0xFFFFFFFFu;
  uint32_t local_cnt = 0u;

  auto accum_key = [&](uint32_t key) {
    if (key > kNegInfKey) {
      if (key > local_max) local_max = key;
      if (key < local_min) local_min = key;
      local_cnt++;
      const uint32_t c0 = key >> 24;
      const uint32_t active = __activemask();
      const uint32_t c0_first = __shfl_sync(active, c0, __ffs(active) - 1);
      if (__all_sync(active, c0 == c0_first)) {
        if (lane == (__ffs(active) - 1)) {
          atomicAdd(&hist_32[c0_first][wid], static_cast<uint32_t>(__popc(active)));
        }
      } else {
        atomicAdd(&hist_32[c0][lane], 1u);
      }
    }
  };

  scan_slice_ordered<false>(row_ptr, v_start, v_end, -INFINITY, accum_key);
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t c = 0; c < kHistCopiesFp32; ++c) {
      sum += hist_32[tid][c];
    }
    coarse_out[tid] = sum;
  }
  out_max_key = block_max_u32(local_max, smem_warp_a);
  out_min_key = block_min_u32(local_min, smem_warp_b);
  out_finite_cnt = block_sum_u32(local_cnt, smem_warp_a);
}

struct Fp32Pass2Rep {
  uint32_t bin_q_rep[kNumWarps][kLinearBins];    // 16 KiB (native ATOMS.ADD)
  uint32_t bin_cnt_rep[kNumWarps][kLinearBins];  // 16 KiB (native ATOMS.POPC.INC.32)
};

struct Fp32TailResult {
  df64 exp;
  uint32_t cnt;
  uint32_t min_k;
  uint32_t max_k;
};

// Pass 2 for FP32 Linear 256-bin + Zero-Atomic Register Tail (Top-P only & Combined):
// Uses native 1-cycle uint32 SMEM atomics (ATOMS.POPC.INC.32 + ATOMS.ADD, ZERO ATOMS.CAST.SPIN!)
// via 5-FFMA Horner polynomial for q_delta = round(2^24 * (1 - exp(-r))), r in [0, 0.071]
// (truncation error < 2e-10, 300x tighter than FP32 ULP; ZERO expf/CALL.REL.NOINC in inner loop!).
// Periodic flush every 14 vec8 iters (3,584 elems/warp * 1.15e6 = 4.12e9 < UINT32_MAX) prevents
// uint32 overflow for any V while costing 0 mid-loop flushes at N=192, V=163840, splits=3.
template <bool kAdaptive>
__device__ __forceinline__ Fp32TailResult build_pass2_fp32_linear_impl(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    Fp32Pass2Rep& rep,
    uint64_t flushed_q[kLinearBins],
    uint32_t flushed_cnt[kLinearBins],
    uint32_t bin_min[kLinearBins],
    uint32_t bin_max[kLinearBins],
    uint32_t warp_a[kNumWarps],
    uint32_t warp_b[kNumWarps],
    df64 warp_df64[kNumWarps]) {
  constexpr int32_t kFlushIters8 = 14;   // 14 * 256 = 3584 elems/warp (< UINT32_MAX / 1.15e6)
  constexpr int32_t kFlushIters1 = 112;  // 112 * 32 = 3584 elems/warp
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const bool k_trunc = (st.k_trunc != 0u);

  uint32_t* q_flat = &rep.bin_q_rep[0][0];
  uint32_t* c_flat = &rep.bin_cnt_rep[0][0];
#pragma unroll
  for (int32_t i = tid; i < kNumWarps * kLinearBins; i += kBlockThreads) {
    q_flat[i] = 0u;
    c_flat[i] = 0u;
  }
  if (tid < kLinearBins) {
    flushed_q[tid] = 0ull;
    flushed_cnt[tid] = 0u;
    bin_min[tid] = 0xFFFFFFFFu;
    bin_max[tid] = 0u;
  }
  __syncthreads();

  const float eff_scale = (st.do_scale != 0u) ? st.inv_temp : 1.0f;
  const float max_scaled = st.max_scaled;
  const float inv_bin_w = st.inv_bin_w;
  const float bin_w = st.bin_w;
  const float lo_bound_f32 = st.lo_bound_f32;
  const bool use_lo_skip = (!k_trunc && !kAdaptive && lo_bound_f32 > -INFINITY);
  uint32_t* my_q = &rep.bin_q_rep[wid][0];
  uint32_t* my_cnt = &rep.bin_cnt_rep[wid][0];

  float reg_tail_exp = 0.0f;
  uint32_t reg_tail_cnt = 0u;
  float reg_tail_min_f32 = INFINITY;
  float reg_tail_max_f32 = -INFINITY;

  auto flush_warp_bins = [&]() {
    __syncthreads();
    if (tid < kLinearBins) {
      uint32_t sc = 0u;
      uint64_t sq = 0ull;
#pragma unroll
      for (int32_t w = 0; w < kNumWarps; ++w) {
        sc += rep.bin_cnt_rep[w][tid];
        sq += static_cast<uint64_t>(rep.bin_q_rep[w][tid]);
        rep.bin_cnt_rep[w][tid] = 0u;
        rep.bin_q_rep[w][tid] = 0u;
      }
      flushed_cnt[tid] += sc;
      flushed_q[tid] += sq;
    }
    __syncthreads();
  };

  auto accum_bin = [&](uint32_t raw, float diff, uint32_t cnt) {
    const float d = fmaxf(-diff, 0.0f);
    const uint32_t bi = static_cast<uint32_t>(d * inv_bin_w);
    const uint32_t b = (bi < 255u) ? bi : 255u;
    const float r = fminf(fmaxf(fmaf(-static_cast<float>(b), bin_w, d), 0.0f), 0.071f);
    float p = fmaf(r, 139810.133333f, -699050.666667f);
    p = fmaf(r, p, 2796202.666667f);
    p = fmaf(r, p, -8388608.0f);
    p = fmaf(r, p, 16777216.0f);
    const uint32_t q = __float2uint_rn(r * p) * cnt;
    atomicAdd(&my_cnt[b], cnt);
    if (q > 0u) atomicAdd(&my_q[b], q);
    const uint32_t key = f32_bits_to_ordered(raw);
    if (key < ld_shared_u32_relaxed(&bin_min[b])) atomicMin(&bin_min[b], key);
    if (key > ld_shared_u32_relaxed(&bin_max[b])) atomicMax(&bin_max[b], key);
  };

  auto accum_finite_1 = [&](uint32_t raw) {
    const float val = __uint_as_float(raw);
    const float diff = __fmul_rn(val, eff_scale) - max_scaled;
    if constexpr (kAdaptive) {
      accum_bin(raw, diff, 1u);
    } else if (diff > -kTailCutoff) {
      accum_bin(raw, diff, 1u);
    } else {
      reg_tail_exp += __expf(diff);
      reg_tail_cnt += 1u;
      reg_tail_min_f32 = fminf(reg_tail_min_f32, val);
      reg_tail_max_f32 = fmaxf(reg_tail_max_f32, val);
    }
  };

  auto accum_raw_n = [&](uint32_t raw, uint32_t cnt) {
    const float val = __uint_as_float(raw);
    if (!(val > -INFINITY)) return;
    const float diff = __fmul_rn(val, eff_scale) - max_scaled;
    if (kAdaptive || diff > -kTailCutoff) {
      accum_bin(raw, diff, cnt);
    } else {
      reg_tail_exp += __expf(diff) * static_cast<float>(cnt);
      reg_tail_cnt += cnt;
      reg_tail_min_f32 = fminf(reg_tail_min_f32, val);
      reg_tail_max_f32 = fmaxf(reg_tail_max_f32, val);
    }
  };

  const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
  const int32_t len = v_end - v_start;
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
  const int32_t pro = static_cast<int32_t>(((32u - (base_addr & 31u)) & 31u) >> 2);
  int32_t vec_end = v_start;
  if (len >= pro + 8) {
    if (pro > 0 && tid < pro) {
      accum_raw_n(p[v_start + tid], 1u);
    }
    const int32_t v_vec_start = v_start + pro;
    const int32_t n_vec = (v_end - v_vec_start) / 8;
    vec_end = v_vec_start + n_vec * 8;
    const int32_t full_warp_limit = n_vec & ~31;
    const int32_t n_iters = (n_vec + kBlockThreads - 1) / kBlockThreads;
    for (int32_t iter = 0; iter < n_iters; ++iter) {
      const int32_t vi = iter * kBlockThreads + tid;
      if (vi < n_vec) {
        const u32x8 vec = load_u32x8_l2(p + v_vec_start + vi * 8);
        bool skip = false;
        if (vi < full_warp_limit) {
          uint32_t r0 = 0u;
          if (use_lo_skip && __all_sync(0xFFFFFFFFu, !(vec8_f32_max_f32(vec) >= lo_bound_f32))) {
            skip = true;
          } else if (warp_vec8_all_equal(vec, r0)) {
            if (lane == 0) accum_raw_n(r0, 256u);
            skip = true;
          }
        } else if (use_lo_skip && !(vec8_f32_max_f32(vec) >= lo_bound_f32)) {
          skip = true;
        }
        if (!skip) {
          if (!vec8_f32_has_special(vec)) {
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
              accum_finite_1(vec.v[w]);
            }
          } else {
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
              accum_raw_n(vec.v[w], 1u);
            }
          }
        }
      }
      if ((iter + 1) % kFlushIters8 == 0 && (iter + 1) < n_iters) {
        flush_warp_bins();
      }
    }
  }
  const int32_t tail_len = v_end - vec_end;
  if (tail_len > 0) {
    const int32_t n_tail_iters = (tail_len + kBlockThreads - 1) / kBlockThreads;
    for (int32_t iter = 0; iter < n_tail_iters; ++iter) {
      const int32_t i = vec_end + iter * kBlockThreads + tid;
      if (i < v_end) {
        accum_raw_n(p[i], 1u);
      }
      if ((iter + 1) % kFlushIters1 == 0 && (iter + 1) < n_tail_iters) {
        flush_warp_bins();
      }
    }
  }

  // Final reduction of warp-private uint32 bins into flushed_cnt[256] & flushed_q[256].
  __syncthreads();
  if (tid < kLinearBins) {
    uint32_t sc = 0u;
    uint64_t sq = 0ull;
#pragma unroll
    for (int32_t w = 0; w < kNumWarps; ++w) {
      sc += rep.bin_cnt_rep[w][tid];
      sq += static_cast<uint64_t>(rep.bin_q_rep[w][tid]);
    }
    flushed_cnt[tid] += sc;
    flushed_q[tid] += sq;
  }

  if constexpr (kAdaptive) {
    __syncthreads();
    return {{0.0f, 0.0f}, 0u, 0xFFFFFFFFu, 0u};
  } else {
    const bool has_any = (reg_tail_min_f32 < INFINITY);
    const uint32_t t_min =
        has_any ? f32_bits_to_ordered(__float_as_uint(reg_tail_min_f32)) : 0xFFFFFFFFu;
    const uint32_t t_max =
        has_any ? f32_bits_to_ordered(__float_as_uint(reg_tail_max_f32)) : 0u;
    return {
        block_sum_f32_to_df64(reg_tail_exp, warp_df64),
        k_trunc ? block_sum_u32(reg_tail_cnt, warp_a) : 0u,
        block_min_u32(t_min, warp_a),
        block_max_u32(t_max, warp_b),
    };
  }
}

__device__ __forceinline__ Fp32TailResult build_pass2_fp32_linear_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    Fp32Pass2Rep& rep,
    uint64_t flushed_q[kLinearBins],
    uint32_t flushed_cnt[kLinearBins],
    uint32_t bin_min[kLinearBins],
    uint32_t bin_max[kLinearBins],
    uint32_t warp_a[kNumWarps],
    uint32_t warp_b[kNumWarps],
    df64 warp_df64[kNumWarps]) {
  return (st.use_adaptive != 0u)
      ? build_pass2_fp32_linear_impl<true>(
            row_ptr, v_start, v_end, st, rep, flushed_q, flushed_cnt,
            bin_min, bin_max, warp_a, warp_b, warp_df64)
      : build_pass2_fp32_linear_impl<false>(
            row_ptr, v_start, v_end, st, rep, flushed_q, flushed_cnt,
            bin_min, bin_max, warp_a, warp_b, warp_df64);
}

// Pass 2 for FP32 Top-K ONLY: range-vector-skipped 256-bin c1 histogram (16 warp-private copies).
__device__ __forceinline__ void build_pass2_fp32_topk_only_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    uint32_t bin_cnt_rep[kNumWarps][256],
    uint32_t bin_cnt_out[256],
    uint32_t bin_min[256],
    uint32_t bin_max[256]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const uint32_t c0_k = st.c0_k;

  uint32_t* rep_flat = &bin_cnt_rep[0][0];
#pragma unroll
  for (int32_t i = tid; i < kNumWarps * 256; i += kBlockThreads) {
    rep_flat[i] = 0u;
  }
  if (tid < 256) {
    bin_min[tid] = 0xFFFFFFFFu;
    bin_max[tid] = 0u;
  }
  __syncthreads();

  uint32_t* my_cnt = &bin_cnt_rep[wid][0];

  auto accum_raw = [&](uint32_t raw, uint32_t cnt) {
    const uint32_t key = f32_bits_to_ordered(raw);
    if (key <= kNegInfKey || (key >> 24) != c0_k) return;
    const uint32_t c1 = (key >> 16) & 0xFFu;
    atomicAdd(&my_cnt[c1], cnt);
    if (key < ld_shared_u32_relaxed(&bin_min[c1])) atomicMin(&bin_min[c1], key);
    if (key > ld_shared_u32_relaxed(&bin_max[c1])) atomicMax(&bin_max[c1], key);
  };

  const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
  const float lo_f32 = st.lo_bound_f32;
  const float hi_f32 = st.hi_bound_f32;
  int32_t vec_end = v_start;
  if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8) {
    const int32_t n_vec = (v_end - v_start) / 8;
    vec_end = v_start + n_vec * 8;
    const int32_t full_warp_limit = n_vec & ~31;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const u32x8 vec = load_u32x8_l2(p + v_start + vi * 8);
      const bool in_range = (vec8_f32_max_f32(vec) >= lo_f32) && (vec8_f32_min_f32(vec) <= hi_f32);
      if (vi < full_warp_limit) {
        if (__all_sync(0xFFFFFFFFu, !in_range)) continue;
        uint32_t r0 = 0u;
        if (warp_vec8_all_equal(vec, r0)) {
          if (lane == 0) accum_raw(r0, 256u);
          continue;
        }
      }
      if (!in_range) continue;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        accum_raw(vec.v[w], 1u);
      }
    }
  } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 4) {
    const int32_t n_vec = (v_end - v_start) / 4;
    vec_end = v_start + n_vec * 4;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const uint4 vec = load_u32x4_l2(p + v_start + vi * 4);
      if (!(vec4_f32_max_f32(vec) >= lo_f32) || !(vec4_f32_min_f32(vec) <= hi_f32)) continue;
      accum_raw(vec.x, 1u);
      accum_raw(vec.y, 1u);
      accum_raw(vec.z, 1u);
      accum_raw(vec.w, 1u);
    }
  }
  for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
    accum_raw(p[i], 1u);
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t sum_c = 0u;
#pragma unroll
    for (int32_t w = 0; w < kNumWarps; ++w) {
      sum_c += bin_cnt_rep[w][tid];
    }
    bin_cnt_out[tid] = sum_c;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// FP32 Shared SMEM Sub-Structs & Exact Refinement Helpers
// ---------------------------------------------------------------------------

struct Fp32RefineWork {
  uint32_t gather_keys[kGatherCap];           // 16 KiB
  uint16_t gather_cnts[kGatherCap];           //  8 KiB
  float tmp_exp_rep[kRefineExpCopies][256];   //  8 KiB
};

struct Fp32LinearBinsSmem {
  df64 bin_exp[kLinearSlots];                 // ~2 KiB
  uint32_t bin_cnt[kLinearSlots];             // ~1 KiB (also coarse_cnt[256] for Top-K only)
  uint32_t bin_min[kLinearSlots];             // ~1 KiB
  uint32_t bin_max[kLinearSlots];             // ~1 KiB
};

struct Fp32RefineScratch {
  uint32_t tmp_cnt[256];                      //  1 KiB (also flushed_cnt in Single-CTA Pass 2)
  uint32_t tmp_min[256];                      //  1 KiB
  uint32_t tmp_max[256];                      //  1 KiB
  df64 warp_df64[kNumWarps];                  // 128 B
};

__device__ __forceinline__ df64 sum_refine_exp_bin_df64(
    const float tmp_exp_rep[kRefineExpCopies][256], uint32_t b) {
  df64 sum_e = {0.0f, 0.0f};
#pragma unroll
  for (int32_t c = 0; c < kRefineExpCopies; ++c) {
    sum_e = df64_add_f32(sum_e, tmp_exp_rep[c][b]);
  }
  return sum_e;
}

__device__ __forceinline__ uint32_t gather_fp32_range_to_smem(
    const void* row_ptr,
    int32_t V,
    uint32_t lo_key,
    uint32_t hi_key,
    Fp32RefineWork& refine) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  __shared__ uint32_t s_cnt;
  if (tid == 0) s_cnt = 0u;
  __syncthreads();

  const float lo_f32 = ordered_to_f32(lo_key);
  const float hi_f32 = ordered_to_f32(hi_key);

  auto push_warp_ballot = [&](uint32_t raw) {
    const uint32_t key = f32_bits_to_ordered(raw);
    const bool match = (key >= lo_key && key <= hi_key);
    const uint32_t active = __activemask();
    const uint32_t mask = __ballot_sync(active, match);
    if (mask != 0u) {
      const int32_t leader = __ffs(mask) - 1;
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(&s_cnt, static_cast<uint32_t>(__popc(mask)));
      }
      base = __shfl_sync(active, base, leader);
      if (match) {
        const uint32_t idx = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (idx < kGatherCap) {
          refine.gather_keys[idx] = key;
          refine.gather_cnts[idx] = 1u;
        }
      }
    }
  };

  const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
  int32_t vec_end = 0;
  if ((base_addr & 31u) == 0u && V >= 8) {
    const int32_t n_vec = V / 8;
    vec_end = n_vec * 8;
    const int32_t full_warp_limit = n_vec & ~31;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const u32x8 vec = load_u32x8_l2(p + vi * 8);
      uint32_t hit_mask = 0u;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        const float v = __uint_as_float(vec.v[w]);
        if (v >= lo_f32 && v <= hi_f32) hit_mask |= (1u << w);
      }
      if (vi < full_warp_limit) {
        if (!__any_sync(0xFFFFFFFFu, hit_mask != 0u)) continue;
        uint32_t r0 = 0u;
        if (__all_sync(0xFFFFFFFFu, hit_mask == 0xFFu) && warp_vec8_all_equal(vec, r0)) {
          if (lane == 0) {
            const uint32_t idx = atomicAdd(&s_cnt, 1u);
            if (idx < kGatherCap) {
              refine.gather_keys[idx] = f32_bits_to_ordered(r0);
              refine.gather_cnts[idx] = 256u;
            }
          }
          continue;
        }
      }
      if (hit_mask == 0u) continue;
      // Static unroll keeps vec.v[0..7] in registers (zero local stack frame / STL / LDL!).
      const uint32_t n_hits = static_cast<uint32_t>(__popc(hit_mask));
      uint32_t idx = atomicAdd(&s_cnt, n_hits);
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        if (hit_mask & (1u << w)) {
          if (idx < kGatherCap) {
            refine.gather_keys[idx] = f32_bits_to_ordered(vec.v[w]);
            refine.gather_cnts[idx] = 1u;
          }
          ++idx;
        }
      }
    }
  } else if ((base_addr & 15u) == 0u && V >= 4) {
    const int32_t n_vec = V / 4;
    vec_end = n_vec * 4;
    for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
      const uint4 vec = load_u32x4_l2(p + vi * 4);
      if (!(vec4_f32_max_f32(vec) >= lo_f32) || !(vec4_f32_min_f32(vec) <= hi_f32)) continue;
      push_warp_ballot(vec.x);
      push_warp_ballot(vec.y);
      push_warp_ballot(vec.z);
      push_warp_ballot(vec.w);
    }
  }
  for (int32_t i = vec_end + tid; i < V; i += kBlockThreads) {
    push_warp_ballot(p[i]);
  }
  __syncthreads();
  return s_cnt;
}

template <bool kAccumExp, bool kFilterPosWeight>
__device__ __forceinline__ void fp32_radix_hist_step(
    const void* row_ptr,
    int32_t V,
    uint32_t lo_k,
    uint32_t hi_k,
    int32_t shift,
    uint32_t n_entries,
    const RowState& st,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t copy = (tid >> 5) & (kRefineExpCopies - 1);
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  if (tid < 256) {
    scratch.tmp_cnt[tid] = 0u;
    scratch.tmp_min[tid] = 0xFFFFFFFFu;
    scratch.tmp_max[tid] = 0u;
  }
  if constexpr (kAccumExp) {
    float* rep_flat = &refine.tmp_exp_rep[0][0];
#pragma unroll
    for (int32_t i = tid; i < kRefineExpCopies * 256; i += kBlockThreads) {
      rep_flat[i] = 0.0f;
    }
  }
  __syncthreads();

  float* my_exp = &refine.tmp_exp_rep[copy][0];
  auto accum_entry = [&](uint32_t key, uint32_t cnt) {
    float w = 0.0f;
    if constexpr (kAccumExp) {
      w = exp_weight_f32(ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled) *
          static_cast<float>(cnt);
      if constexpr (kFilterPosWeight) {
        if (!(w > 0.0f)) return;
      }
    }
    const uint32_t b = (key >> shift) & 0xFFu;
    atomicAdd(&scratch.tmp_cnt[b], cnt);
    if (key < ld_shared_u32_relaxed(&scratch.tmp_min[b])) atomicMin(&scratch.tmp_min[b], key);
    if (key > ld_shared_u32_relaxed(&scratch.tmp_max[b])) atomicMax(&scratch.tmp_max[b], key);
    if constexpr (kAccumExp) {
      if (kFilterPosWeight || w > 0.0f) atomicAdd(&my_exp[b], w);
    }
  };

  if (n_entries <= kGatherCap) {
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_entries; i += kBlockThreads) {
      const uint32_t key = refine.gather_keys[i];
      if (key >= lo_k && key <= hi_k) {
        accum_entry(key, static_cast<uint32_t>(refine.gather_cnts[i]));
      }
    }
  } else {
    scan_slice_ordered<true, true>(
        row_ptr, 0, V, ordered_to_f32(lo_k), ordered_to_f32(hi_k), [&](uint32_t key) {
          if (key >= lo_k && key <= hi_k) accum_entry(key, 1u);
        });
  }
  __syncthreads();
}

template <bool kNeedExp>
__device__ __forceinline__ void refine_fp32_topk_range(
    const void* row_ptr,
    int32_t V,
    uint32_t init_lo_key,
    uint32_t init_hi_key,
    uint32_t init_rem_k,
    const RowState& st,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch,
    uint32_t& out_tk_key,
    df64& out_kept_exp,
    uint32_t& out_gathered_n) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  uint32_t n_entries = gather_fp32_range_to_smem(row_ptr, V, init_lo_key, init_hi_key, refine);
  out_gathered_n = (n_entries <= kGatherCap) ? n_entries : 0u;

  uint32_t lo_k = init_lo_key;
  uint32_t hi_k = init_hi_key;
  uint32_t cur_rem = init_rem_k;
  df64 kept_exp = {0.0f, 0.0f};

  __shared__ uint32_t s_done, s_lo, s_hi, s_rem, s_tk, s_sub_cnt, s_bk;

  for (int32_t iter = 0; iter < 4; ++iter) {
    if (lo_k >= hi_k) break;

    const int32_t shift = (31 - __clz(lo_k ^ hi_k)) & ~7;
    fp32_radix_hist_step<kNeedExp, false>(
        row_ptr, V, lo_k, hi_k, shift, n_entries, st, refine, scratch);

    if (tid == 0) {
      uint32_t bk = 0u, next_rem = cur_rem;
      find_kth_bucket_desc(scratch.tmp_cnt, 255, cur_rem, bk, next_rem);
      s_bk = bk;
      const uint32_t bcnt = scratch.tmp_cnt[bk];
      if (bcnt <= 1u || scratch.tmp_min[bk] == scratch.tmp_max[bk] || next_rem == bcnt || shift == 0) {
        s_done = 1u;
        s_tk = (bcnt > 0u) ? scratch.tmp_min[bk] : lo_k;
      } else {
        s_done = 0u;
        s_lo = scratch.tmp_min[bk];
        s_hi = scratch.tmp_max[bk];
        s_rem = next_rem;
        s_sub_cnt = bcnt;
      }
    }
    __syncthreads();

    if constexpr (kNeedExp) {
      const uint32_t bk = s_bk;
      const bool include_bk = (s_done != 0u);
      const uint32_t b_idx = 255u - static_cast<uint32_t>(tid);
      df64 contrib = {0.0f, 0.0f};
      if (tid < 256 && (b_idx > bk || (include_bk && b_idx == bk))) {
        contrib = sum_refine_exp_bin_df64(refine.tmp_exp_rep, b_idx);
      }
      kept_exp = df64_add(kept_exp, block_sum_df64(contrib, scratch.warp_df64));
    }

    if (s_done != 0u) {
      out_tk_key = s_tk;
      out_kept_exp = kept_exp;
      return;
    }

    lo_k = s_lo;
    hi_k = s_hi;
    cur_rem = s_rem;
    if (n_entries > kGatherCap && s_sub_cnt <= kGatherCap) {
      n_entries = gather_fp32_range_to_smem(row_ptr, V, lo_k, hi_k, refine);
    }
  }
  out_tk_key = lo_k;
  out_kept_exp = kept_exp;
}

__device__ __forceinline__ uint32_t refine_fp32_topp_range(
    const void* row_ptr,
    int32_t V,
    uint32_t init_lo_key,
    uint32_t init_hi_key,
    df64 init_rem_mass,
    uint32_t reuse_gathered_n,
    const RowState& st,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  uint32_t n_entries = (reuse_gathered_n > 0u && reuse_gathered_n <= kGatherCap)
      ? reuse_gathered_n
      : gather_fp32_range_to_smem(row_ptr, V, init_lo_key, init_hi_key, refine);

  uint32_t lo_k = init_lo_key;
  uint32_t hi_k = init_hi_key;
  df64 cur_rem = init_rem_mass;

  __shared__ uint32_t s_done, s_lo, s_hi, s_tp, s_sub_cnt;
  __shared__ df64 s_rem;

  for (int32_t iter = 0; iter < 4; ++iter) {
    if (lo_k >= hi_k) return lo_k;

    const int32_t shift = (31 - __clz(lo_k ^ hi_k)) & ~7;
    fp32_radix_hist_step<true, true>(
        row_ptr, V, lo_k, hi_k, shift, n_entries, st, refine, scratch);

    const df64 val_desc = (tid < 256)
        ? sum_refine_exp_bin_df64(refine.tmp_exp_rep, 255u - static_cast<uint32_t>(tid))
        : df64{0.0f, 0.0f};
    df64 total_mass = {0.0f, 0.0f};
    const df64 inc = block_inclusive_scan_df64(val_desc, scratch.warp_df64, total_mass);
    int32_t chosen_desc = -1;
    df64 acc_before = {0.0f, 0.0f};
    block_scan_find_first_ge_df64(val_desc, 256, inc, cur_rem, chosen_desc, acc_before);

    if (tid == 0) {
      if (chosen_desc < 0) {
        s_done = 1u;
        s_tp = lo_k;
      } else {
        const uint32_t bp = 255u - static_cast<uint32_t>(chosen_desc);
        if (scratch.tmp_min[bp] == scratch.tmp_max[bp] || shift == 0) {
          s_done = 1u;
          s_tp = scratch.tmp_min[bp];
        } else {
          s_done = 0u;
          s_lo = scratch.tmp_min[bp];
          s_hi = scratch.tmp_max[bp];
          s_rem = df64_sub(cur_rem, acc_before);
          s_sub_cnt = scratch.tmp_cnt[bp];
        }
      }
    }
    __syncthreads();

    if (s_done != 0u) return s_tp;

    lo_k = s_lo;
    hi_k = s_hi;
    cur_rem = s_rem;
    if (n_entries > kGatherCap && s_sub_cnt <= kGatherCap) {
      n_entries = gather_fp32_range_to_smem(row_ptr, V, lo_k, hi_k, refine);
    }
  }
  return lo_k;
}

// Resolve exact threshold from 257 SMEM slots using parallel full-rate df64 prefix scan.
__device__ __forceinline__ uint32_t resolve_fp32_linear_threshold(
    const void* row_ptr,
    int32_t V,
    const RowState& st,
    const Fp32LinearBinsSmem& bins,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  __shared__ uint32_t s_tk_key, s_bk_limit, s_split_bk, s_rem_k, s_gathered_n;
  __shared__ uint32_t s_bp, s_tp_fast, s_final_thresh;
  __shared__ df64 s_kept_bk, s_rem_mass;

  // Step A: Exact Top-K threshold (if k_trunc)
  if (tid == 0) {
    s_split_bk = 0u;
    s_gathered_n = 0u;
    s_kept_bk = {0.0f, 0.0f};
    s_rem_k = 0u;
    s_tp_fast = 0u;
    if (st.k_trunc != 0u) {
      uint32_t suffix = 0u;
      uint32_t bk = static_cast<uint32_t>(kLinearSlots - 1);
      uint32_t rem_k = st.k_val;
      for (uint32_t b = 0u; b < static_cast<uint32_t>(kLinearSlots); ++b) {
        const uint32_t cnt = bins.bin_cnt[b];
        if (suffix + cnt >= st.k_val) {
          bk = b;
          rem_k = st.k_val - suffix;
          break;
        }
        suffix += cnt;
      }
      s_bk_limit = bk;
      s_rem_k = rem_k;
      const uint32_t cnt_bk = bins.bin_cnt[bk];
      if (cnt_bk <= 1u || bins.bin_min[bk] == bins.bin_max[bk] || rem_k == cnt_bk) {
        s_tk_key = (cnt_bk > 0u) ? bins.bin_min[bk] : kMinFiniteKey;
        s_kept_bk = bins.bin_exp[bk];
      } else {
        s_split_bk = 1u;
      }
    } else {
      s_tk_key = kMinFiniteKey;
      s_bk_limit = static_cast<uint32_t>(kLinearSlots - 1);
    }
  }
  __syncthreads();

  // Squeeze Theorem: if Z_lo and Z_hi = Z_lo + bin_exp[bk] both land on the same singleton
  // bin bp < bk, t_p = bin_min[bp] > bin_max[bk] >= t_k is exact without refining bk.
  if (s_split_bk != 0u) {
    const uint32_t bk = s_bk_limit;
    const df64 val_pre = (static_cast<uint32_t>(tid) < bk) ? bins.bin_exp[tid] : df64{0.0f, 0.0f};
    df64 z_lo = {0.0f, 0.0f};
    const df64 inc_pre = block_inclusive_scan_df64(val_pre, scratch.warp_df64, z_lo);
    if (df64_gt_zero(z_lo)) {
      const df64 z_hi = df64_add(z_lo, bins.bin_exp[bk]);
      const df64 t_lo = df64_mul_f32(z_lo, st.top_p_val);
      const df64 t_hi = df64_mul_f32(z_hi, st.top_p_val);
      if (df64_ge(z_lo, t_hi)) {
        int32_t bp_lo = -1, bp_hi = -1;
        df64 dummy_exc = {0.0f, 0.0f};
        block_scan_find_first_ge_df64(val_pre, static_cast<int32_t>(bk), inc_pre, t_lo, bp_lo, dummy_exc);
        block_scan_find_first_ge_df64(val_pre, static_cast<int32_t>(bk), inc_pre, t_hi, bp_hi, dummy_exc);
        if (tid == 0 && bp_lo >= 0 && bp_lo == bp_hi &&
            bins.bin_min[bp_lo] != 0xFFFFFFFFu && bins.bin_min[bp_lo] == bins.bin_max[bp_lo]) {
          s_tp_fast = 1u;
          s_final_thresh = bins.bin_min[bp_lo];
          s_split_bk = 0u;
        }
        __syncthreads();
      }
    }
  }

  if (s_tp_fast != 0u) return s_final_thresh;

  if (s_split_bk != 0u) {
    const uint32_t bk = s_bk_limit;
    uint32_t tk_ref = kMinFiniteKey;
    df64 kept_exp = {0.0f, 0.0f};
    uint32_t gathered_n = 0u;
    refine_fp32_topk_range<true>(
        row_ptr, V, bins.bin_min[bk], bins.bin_max[bk], s_rem_k, st,
        refine, scratch, tk_ref, kept_exp, gathered_n);
    if (tid == 0) {
      s_tk_key = tk_ref;
      s_kept_bk = kept_exp;
      s_gathered_n = gathered_n;
    }
    __syncthreads();
  }

  // Step B: Parallel df64 prefix scan + ballot find over SMEM slots [0 .. s_bk_limit]
  const uint32_t bk_lim = s_bk_limit;
  const bool split_bk = (s_split_bk != 0u);
  df64 my_val = {0.0f, 0.0f};
  if (static_cast<uint32_t>(tid) <= bk_lim) {
    my_val = (split_bk && static_cast<uint32_t>(tid) == bk_lim) ? s_kept_bk : bins.bin_exp[tid];
  }
  df64 Z = {0.0f, 0.0f};
  const df64 inc = block_inclusive_scan_df64(my_val, scratch.warp_df64, Z);
  const df64 target_mass = df64_mul_f32(Z, st.top_p_val);

  int32_t chosen = -1;
  df64 acc_before = {0.0f, 0.0f};
  block_scan_find_first_ge_df64(
      my_val, static_cast<int32_t>(bk_lim) + 1, inc, target_mass, chosen, acc_before);

  if (tid == 0) {
    const uint32_t t_k = s_tk_key;
    if (!df64_gt_zero(Z) || chosen < 0) {
      s_tp_fast = 1u;
      s_final_thresh = (t_k > st.max_key) ? t_k : st.max_key;
    } else {
      const uint32_t bp = static_cast<uint32_t>(chosen);
      s_bp = bp;
      s_rem_mass = df64_sub(target_mass, acc_before);
      const bool hit_split_k = (split_bk && bp == bk_lim);
      const uint32_t mn = bins.bin_min[bp];
      const uint32_t mx = bins.bin_max[bp];
      if (!hit_split_k && mn == mx) {
        s_tp_fast = 1u;
        const uint32_t tp = (mn != 0xFFFFFFFFu) ? mn : t_k;
        s_final_thresh = (t_k > tp) ? t_k : tp;
      } else {
        const uint32_t lo_k = (t_k > mn) ? t_k : mn;
        if (lo_k >= mx) {
          s_tp_fast = 1u;
          s_final_thresh = (t_k > mx) ? t_k : mx;
        } else {
          s_tp_fast = 0u;
        }
      }
    }
  }
  __syncthreads();

  if (s_tp_fast != 0u) return s_final_thresh;

  const uint32_t bp = s_bp;
  const uint32_t t_k = s_tk_key;
  const uint32_t lo_k = (t_k > bins.bin_min[bp]) ? t_k : bins.bin_min[bp];
  const uint32_t reuse_n = (s_split_bk != 0u && bp == s_bk_limit) ? s_gathered_n : 0u;
  const uint32_t tp_ref = refine_fp32_topp_range(
      row_ptr, V, lo_k, bins.bin_max[bp], s_rem_mass, reuse_n, st, refine, scratch);
  return (t_k > tp_ref) ? t_k : tp_ref;
}

// Resolve exact threshold for FP32 Top-K ONLY from 256 SMEM c1 bins.
__device__ __forceinline__ uint32_t resolve_fp32_topk_only_threshold(
    const void* row_ptr,
    int32_t V,
    const RowState& st,
    const Fp32LinearBinsSmem& bins,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_c1_k, s_rem2, s_fast, s_tk;

  if (tid == 0) {
    uint32_t c1_k = 0u, rem2 = st.rem_k;
    find_kth_bucket_desc(bins.bin_cnt, 255, st.rem_k, c1_k, rem2);
    s_c1_k = c1_k;
    s_rem2 = rem2;
    const uint32_t cnt_c1 = bins.bin_cnt[c1_k];
    if (cnt_c1 <= 1u || bins.bin_min[c1_k] == bins.bin_max[c1_k] || rem2 == cnt_c1) {
      s_fast = 1u;
      s_tk = (cnt_c1 > 0u) ? bins.bin_min[c1_k] : kMinFiniteKey;
    } else {
      s_fast = 0u;
    }
  }
  __syncthreads();

  if (s_fast != 0u) return s_tk;

  uint32_t tk_ref = kMinFiniteKey;
  df64 dummy_exp = {0.0f, 0.0f};
  uint32_t dummy_n = 0u;
  refine_fp32_topk_range<false>(
      row_ptr, V, bins.bin_min[s_c1_k], bins.bin_max[s_c1_k], s_rem2, st,
      refine, scratch, tk_ref, dummy_exp, dummy_n);
  return tk_ref;
}

// Exact radix fallback for FP32 extreme temperatures (+inf overflow or span <= 1e-30f; p_active==1).
__device__ __forceinline__ uint32_t resolve_fp32_exact_radix_fallback(
    const void* row_ptr,
    int32_t V,
    const RowState& st,
    Fp32RefineWork& refine,
    Fp32RefineScratch& scratch) {
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  uint32_t t_k = st.min_finite_key;
  df64 Z = {0.0f, 0.0f};
  uint32_t gathered_n = 0u;

  if (st.k_trunc != 0u) {
    refine_fp32_topk_range<true>(
        row_ptr, V, st.min_finite_key, st.max_key, st.k_val, st,
        refine, scratch, t_k, Z, gathered_n);
  } else {
    float local_z = 0.0f;
    scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
      if (key >= t_k) {
        local_z += exp_weight_f32(ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    });
    Z = block_sum_f32_to_df64(local_z, scratch.warp_df64);
  }

  if (!df64_gt_zero(Z)) {
    return (t_k > st.max_key) ? t_k : st.max_key;
  }
  const df64 target_mass = df64_mul_f32(Z, st.top_p_val);
  const uint32_t tp = refine_fp32_topp_range(
      row_ptr, V, t_k, st.max_key, target_mass, gathered_n, st, refine, scratch);
  return (t_k > tp) ? t_k : tp;
}

// ===========================================================================
// Single-CTA-Per-Row Kernel (1 Launch Total)
// ===========================================================================

struct SingleCtaSmemBf16 {
  union {
    uint32_t hist_16[257][kHistCopiesBf16];  // 16 KiB + 64B sink row for branchless red.shared.add
    uint32_t fine_cnt[kFineSlotsBf16][256];  // 16 KiB
  };
  uint32_t coarse_cnt[256];                  // 1 KiB
  double coarse_exp[256];                    // 2 KiB
  uint32_t tmp_cnt[256];                     // 1 KiB
  double tmp_w[256];                         // 2 KiB
  uint32_t warp_a[kNumWarps];
  uint32_t warp_b[kNumWarps];
  double warp_f64[kNumWarps];
  RowState st;                               // 512 B
};

struct SingleCtaSmemFp32 {
  union {
    uint32_t hist_32[256][kHistCopiesFp32];  // 32 KiB (Top-K only Pass 1)
    Fp32Pass2Rep pass2;                      // 32 KiB
    Fp32RefineWork refine;                   // 32 KiB
  };
  Fp32LinearBinsSmem bins;                   // ~5 KiB
  uint64_t flushed_q[kLinearBins];           //  2 KiB (Pass 2 only)
  Fp32RefineScratch scratch;                 // ~3.1 KiB
  uint32_t warp_a[kNumWarps];
  uint32_t warp_b[kNumWarps];
  RowState st;                               // 512 B
};

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_mask_single_cta_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  const RowConfig cfg = load_row_config(p, b_idx);
  const bool in_place = (p.in_place != 0u);

  if (!cfg.k_active && !cfg.p_active) {
    write_slice<true>(in_row, out_row, 0, p.V, 0u, in_place);
    pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(64) uint8_t raw_smem[];

  if constexpr (kBf16) {
    auto& sm = *reinterpret_cast<SingleCtaSmemBf16*>(raw_smem);
    uint32_t max_key = kNegInfKey, min_key = 0xFFFFFFFFu, total_finite = 0u;
    build_coarse_hist_bf16_slice(
        in_row, 0, p.V, sm.hist_16, sm.coarse_cnt, sm.warp_a, sm.warp_b,
        max_key, min_key, total_finite);
    analyze_pass1_to_state(
        sm.coarse_cnt, max_key, min_key, total_finite, p.V, in_place, cfg, sm.st);

    if (sm.st.mode == kModeDone) {
      pdl_launch_dependents();
      return;
    }
    uint32_t final_thresh = sm.st.final_thresh;
    if (sm.st.mode == kModeNeedPass2) {
      const double tail_exp = build_pass2_bf16_slice(
          in_row, 0, p.V, sm.st, sm.fine_cnt, sm.warp_f64);
      final_thresh = resolve_bf16_threshold(
          in_row, p.V, sm.st, &sm.fine_cnt[0][0], tail_exp, sm.coarse_exp,
          sm.tmp_cnt, sm.tmp_w);
    }
    write_slice<false>(in_row, out_row, 0, p.V, final_thresh, in_place);
  } else {
    auto& sm = *reinterpret_cast<SingleCtaSmemFp32*>(raw_smem);
    uint32_t max_key = kNegInfKey, min_key = 0xFFFFFFFFu, total_finite = 0u;
    if (cfg.p_active) {
      scan_minmax_fp32_slice(
          in_row, 0, p.V, sm.warp_a, sm.warp_b, max_key, min_key, total_finite);
    } else {
      build_coarse_hist_fp32_slice(
          in_row, 0, p.V, sm.hist_32, sm.bins.bin_cnt, sm.warp_a, sm.warp_b,
          max_key, min_key, total_finite);
    }
    analyze_pass1_to_state(
        cfg.p_active ? nullptr : sm.bins.bin_cnt,
        max_key, min_key, total_finite, p.V, in_place, cfg, sm.st);

    if (sm.st.mode == kModeDone) {
      pdl_launch_dependents();
      return;
    }

    uint32_t final_thresh = sm.st.final_thresh;
    if (sm.st.mode == kModeNeedPass2) {
      const Fp32TailResult tail = build_pass2_fp32_linear_slice(
          in_row, 0, p.V, sm.st, sm.pass2, sm.flushed_q, sm.scratch.tmp_cnt,
          sm.bins.bin_min, sm.bins.bin_max, sm.warp_a, sm.warp_b, sm.scratch.warp_df64);
      if (tid < kLinearBins) {
        const uint32_t cnt = sm.scratch.tmp_cnt[tid];
        sm.bins.bin_cnt[tid] = cnt;
        sm.bins.bin_exp[tid] = reconstruct_bin_exp_df64(cnt, sm.flushed_q[tid], tid, sm.st.bin_w);
      }
      if (tid == 0) {
        sm.bins.bin_exp[kLinearBins] = tail.exp;
        sm.bins.bin_cnt[kLinearBins] = tail.cnt;
        sm.bins.bin_min[kLinearBins] = tail.min_k;
        sm.bins.bin_max[kLinearBins] = tail.max_k;
      }
      __syncthreads();
      final_thresh = resolve_fp32_linear_threshold(
          in_row, p.V, sm.st, sm.bins, sm.refine, sm.scratch);
    } else if (sm.st.mode == kModeTopKOnlyPass2) {
      build_pass2_fp32_topk_only_slice(
          in_row, 0, p.V, sm.st, sm.pass2.bin_cnt_rep, sm.bins.bin_cnt,
          sm.bins.bin_min, sm.bins.bin_max);
      final_thresh = resolve_fp32_topk_only_threshold(
          in_row, p.V, sm.st, sm.bins, sm.refine, sm.scratch);
    } else if (sm.st.mode == kModeExactRadixFallback) {
      final_thresh = resolve_fp32_exact_radix_fallback(
          in_row, p.V, sm.st, sm.refine, sm.scratch);
    }

    write_slice<false>(in_row, out_row, 0, p.V, final_thresh, in_place);
  }
  pdl_launch_dependents();
}

// ===========================================================================
// Split-V PDL-Chained Kernels (Small N & Wave-Quantized Medium N)
// ===========================================================================

struct SplitStage1SmemBf16 {
  uint32_t hist_16[257][kHistCopiesBf16];  // 16 KiB + 64B sink row for branchless red.shared.add
  uint32_t coarse_cnt[256];                //  1 KiB
};

struct SplitStage1SmemFp32 {
  uint32_t hist_32[256][kHistCopiesFp32];  // 32 KiB
  uint32_t coarse_cnt[256];                //  1 KiB
};

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_split_stage1_kernel(MaskParams p) {
  pdl_wait();
  __shared__ uint32_t warp_a[kNumWarps];
  __shared__ uint32_t warp_b[kNumWarps];

  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);

  const RowConfig cfg = load_row_config(p, b_idx);
  if (!cfg.k_active && !cfg.p_active) {
    write_slice<true>(in_row, out_row, v_start, v_end, 0u, p.in_place != 0u);
    if (split_id == 0 && tid == 0) {
      p.ws_row_state[row_id].mode = kModeDone;
    }
    pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(64) uint8_t raw_smem[];
  const int64_t slot = static_cast<int64_t>(row_id) * p.splits + split_id;
  uint32_t split_max = kNegInfKey, split_min = 0xFFFFFFFFu, split_cnt = 0u;

  if constexpr (kBf16) {
    auto& sm = *reinterpret_cast<SplitStage1SmemBf16*>(raw_smem);
    build_coarse_hist_bf16_slice(
        in_row, v_start, v_end, sm.hist_16, sm.coarse_cnt, warp_a, warp_b,
        split_max, split_min, split_cnt);
    if (tid < 256) p.ws_coarse[slot * 256 + tid] = sm.coarse_cnt[tid];
  } else if (cfg.p_active) {
    scan_minmax_fp32_slice(
        in_row, v_start, v_end, warp_a, warp_b, split_max, split_min, split_cnt);
  } else {
    auto& sm = *reinterpret_cast<SplitStage1SmemFp32*>(raw_smem);
    build_coarse_hist_fp32_slice(
        in_row, v_start, v_end, sm.hist_32, sm.coarse_cnt, warp_a, warp_b,
        split_max, split_min, split_cnt);
    if (tid < 256) p.ws_coarse[slot * 256 + tid] = sm.coarse_cnt[tid];
  }

  if (tid == 0) {
    p.ws_max_key[slot] = split_max;
    p.ws_min_key[slot] = split_min;
    p.ws_finite_cnt[slot] = split_cnt;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_split_stage1b_kernel(MaskParams p) {
  pdl_wait();
  __shared__ uint32_t coarse_cnt[256];
  __shared__ uint32_t warp_a[kNumWarps];
  __shared__ uint32_t warp_b[kNumWarps];
  __shared__ RowState st;

  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t b_idx = (p.S == 1) ? row_id : (row_id / p.S);
  const RowConfig cfg = load_row_config(p, b_idx);
  if (!cfg.k_active && !cfg.p_active) {
    pdl_launch_dependents();
    return;
  }

  const int64_t base_slot = static_cast<int64_t>(row_id) * p.splits;
  const bool need_coarse = kBf16 || (cfg.k_active && !cfg.p_active);
  if (need_coarse && tid < 256) {
    uint32_t sum = 0u;
    for (int32_t s = 0; s < p.splits; ++s) {
      sum += p.ws_coarse[(base_slot + s) * 256 + tid];
    }
    coarse_cnt[tid] = sum;
  }

  uint32_t local_max = kNegInfKey;
  uint32_t local_min = 0xFFFFFFFFu;
  uint32_t local_cnt = 0u;
  for (int32_t s = tid; s < p.splits; s += kBlockThreads) {
    const uint32_t m = p.ws_max_key[base_slot + s];
    const uint32_t mn = p.ws_min_key[base_slot + s];
    const uint32_t c = p.ws_finite_cnt[base_slot + s];
    if (m > local_max) local_max = m;
    if (mn < local_min) local_min = mn;
    local_cnt += c;
  }
  const uint32_t row_max = block_max_u32(local_max, warp_a);
  const uint32_t row_min = block_min_u32(local_min, warp_b);
  const uint32_t row_finite = block_sum_u32(local_cnt, warp_a);
  __syncthreads();

  analyze_pass1_to_state(
      need_coarse ? coarse_cnt : nullptr,
      row_max, row_min, row_finite, p.V, p.in_place != 0u, cfg, st);

  copy_row_state(&p.ws_row_state[row_id], &st);

  if constexpr (kBf16) {
    if (st.mode == kModeNeedPass2) {
      const uint32_t num_slots = st.num_fine_slots;
      const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlotsBf16 * 256u;
      if (tid < 256) {
        for (uint32_t s = 0u; s < num_slots; ++s) {
          p.ws_fine_cnt[row_fine_off + static_cast<size_t>(s) * 256u + static_cast<uint32_t>(tid)] = 0u;
        }
      }
      if (tid == 0 && st.p_active != 0u) p.ws_tail_exp[row_id] = 0.0;
    }
  } else if (st.mode == kModeNeedPass2 || st.mode == kModeTopKOnlyPass2) {
    const int32_t n_slots = (st.mode == kModeNeedPass2) ? kLinearSlots : 256;
    if (tid < n_slots) {
      const size_t idx = static_cast<size_t>(row_id) * kLinearSlots + static_cast<uint32_t>(tid);
      if (st.mode == kModeNeedPass2) p.ws_fine_q[idx] = 0ull;
      p.ws_fine_cnt[idx] = 0u;
      p.ws_fine_min[idx] = 0xFFFFFFFFu;
      p.ws_fine_max[idx] = 0u;
    }
  }
  pdl_launch_dependents();
}

struct SplitStage2SmemBf16 {
  uint32_t fine_cnt[kFineSlotsBf16][256];
  double warp_f64[kNumWarps];
  RowState st;
};

struct SplitStage2SmemFp32 {
  Fp32Pass2Rep pass2;               // 32 KiB
  uint64_t flushed_q[kLinearBins];  //  2 KiB
  uint32_t flushed_cnt[kLinearBins];//  1 KiB
  uint32_t bin_min[kLinearBins];    //  1 KiB
  uint32_t bin_max[kLinearBins];    //  1 KiB
  uint32_t warp_a[kNumWarps];
  uint32_t warp_b[kNumWarps];
  df64 warp_df64[kNumWarps];
  RowState st;                      // 512 B
};

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_split_stage2_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const uint32_t mode = p.ws_row_state[row_id].mode;
  if (mode != kModeNeedPass2 && mode != kModeTopKOnlyPass2) {
    pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(64) uint8_t raw_smem[];
  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);

  if constexpr (kBf16) {
    auto& sm = *reinterpret_cast<SplitStage2SmemBf16*>(raw_smem);
    copy_row_state(&sm.st, &p.ws_row_state[row_id]);
    __syncthreads();

    const double split_tail = build_pass2_bf16_slice(
        in_row, v_start, v_end, sm.st, sm.fine_cnt, sm.warp_f64);

    const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlotsBf16 * 256u;
    const uint32_t num_slots = sm.st.num_fine_slots;
    if (tid < 256) {
      for (uint32_t s = 0u; s < num_slots; ++s) {
        const uint32_t c = sm.fine_cnt[s][tid];
        if (c > 0u) {
          atomicAdd(&p.ws_fine_cnt[row_fine_off + static_cast<size_t>(s) * 256u + tid], c);
        }
      }
    }
    if (tid == 0 && sm.st.p_active != 0u && split_tail > 0.0) {
      atomicAdd(&p.ws_tail_exp[row_id], split_tail);
    }
  } else {
    auto& sm = *reinterpret_cast<SplitStage2SmemFp32*>(raw_smem);
    copy_row_state(&sm.st, &p.ws_row_state[row_id]);
    __syncthreads();

    const size_t row_fine_off = static_cast<size_t>(row_id) * kLinearSlots;
    if (mode == kModeNeedPass2) {
      const bool k_trunc = (sm.st.k_trunc != 0u);
      const Fp32TailResult tail = build_pass2_fp32_linear_slice(
          in_row, v_start, v_end, sm.st, sm.pass2, sm.flushed_q, sm.flushed_cnt,
          sm.bin_min, sm.bin_max, sm.warp_a, sm.warp_b, sm.warp_df64);

      if (tid < kLinearBins) {
        const uint32_t sum_c = sm.flushed_cnt[tid];
        if (sum_c > 0u) {
          const uint64_t sum_q = sm.flushed_q[tid];
          const size_t idx = row_fine_off + static_cast<uint32_t>(tid);
          atomicMin(&p.ws_fine_min[idx], sm.bin_min[tid]);
          atomicMax(&p.ws_fine_max[idx], sm.bin_max[tid]);
          atomicAdd(&p.ws_fine_cnt[idx], sum_c);
          if (sum_q > 0ull) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&p.ws_fine_q[idx]),
                      static_cast<unsigned long long>(sum_q));
          }
        }
      }
      if (tid == 0 && tail.min_k != 0xFFFFFFFFu) {
        const size_t tidx = row_fine_off + static_cast<uint32_t>(kLinearBins);
        atomicMin(&p.ws_fine_min[tidx], tail.min_k);
        atomicMax(&p.ws_fine_max[tidx], tail.max_k);
        const float te = tail.exp.hi + tail.exp.lo;
        if (te > 0.0f) atomicAdd(reinterpret_cast<float*>(&p.ws_fine_q[tidx]), te);
        if (k_trunc && tail.cnt > 0u) atomicAdd(&p.ws_fine_cnt[tidx], tail.cnt);
      }
    } else {
      build_pass2_fp32_topk_only_slice(
          in_row, v_start, v_end, sm.st, sm.pass2.bin_cnt_rep, sm.flushed_cnt,
          sm.bin_min, sm.bin_max);
      if (tid < 256) {
        const uint32_t sum_c = sm.flushed_cnt[tid];
        if (sum_c > 0u) {
          const size_t idx = row_fine_off + static_cast<uint32_t>(tid);
          atomicAdd(&p.ws_fine_cnt[idx], sum_c);
          atomicMin(&p.ws_fine_min[idx], sm.bin_min[tid]);
          atomicMax(&p.ws_fine_max[idx], sm.bin_max[tid]);
        }
      }
    }
  }
  pdl_launch_dependents();
}

struct SplitStage2bSmemBf16 {
  double coarse_exp[256];
  uint32_t tmp_cnt[256];
  double tmp_w[256];
  RowState st;
};

struct SplitStage2bSmemFp32 {
  Fp32RefineWork refine;      // 32 KiB
  Fp32LinearBinsSmem bins;    // ~5 KiB
  Fp32RefineScratch scratch;  // ~3.1 KiB
  RowState st;                // 512 B
};

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_split_stage2b_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const uint32_t mode = p.ws_row_state[row_id].mode;
  if (mode != kModeNeedPass2 && mode != kModeTopKOnlyPass2 && mode != kModeExactRadixFallback) {
    pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(64) uint8_t raw_smem[];
  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  uint32_t final_thresh = kMinFiniteKey;

  if constexpr (kBf16) {
    auto& sm = *reinterpret_cast<SplitStage2bSmemBf16*>(raw_smem);
    copy_row_state(&sm.st, &p.ws_row_state[row_id]);
    __syncthreads();
    const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlotsBf16 * 256u;
    const double tail_exp = (sm.st.p_active != 0u) ? p.ws_tail_exp[row_id] : 0.0;
    final_thresh = resolve_bf16_threshold(
        in_row, p.V, sm.st, p.ws_fine_cnt + row_fine_off,
        tail_exp, sm.coarse_exp, sm.tmp_cnt, sm.tmp_w);
  } else {
    auto& sm = *reinterpret_cast<SplitStage2bSmemFp32*>(raw_smem);
    copy_row_state(&sm.st, &p.ws_row_state[row_id]);
    __syncthreads();
    const size_t row_fine_off = static_cast<size_t>(row_id) * kLinearSlots;
    if (mode == kModeNeedPass2) {
      if (tid < kLinearBins) {
        const size_t idx = row_fine_off + static_cast<uint32_t>(tid);
        const uint32_t cnt = p.ws_fine_cnt[idx];
        sm.bins.bin_cnt[tid] = cnt;
        sm.bins.bin_exp[tid] = reconstruct_bin_exp_df64(cnt, p.ws_fine_q[idx], tid, sm.st.bin_w);
        sm.bins.bin_min[tid] = p.ws_fine_min[idx];
        sm.bins.bin_max[tid] = p.ws_fine_max[idx];
      } else if (tid == kLinearBins) {
        const size_t idx = row_fine_off + static_cast<uint32_t>(kLinearBins);
        const float te = *reinterpret_cast<const float*>(&p.ws_fine_q[idx]);
        sm.bins.bin_cnt[kLinearBins] = p.ws_fine_cnt[idx];
        sm.bins.bin_exp[kLinearBins] = df64_from_f32(te);
        sm.bins.bin_min[kLinearBins] = p.ws_fine_min[idx];
        sm.bins.bin_max[kLinearBins] = p.ws_fine_max[idx];
      }
      __syncthreads();
      final_thresh = resolve_fp32_linear_threshold(
          in_row, p.V, sm.st, sm.bins, sm.refine, sm.scratch);
    } else if (mode == kModeTopKOnlyPass2) {
      if (tid < 256) {
        const size_t idx = row_fine_off + static_cast<uint32_t>(tid);
        sm.bins.bin_cnt[tid] = p.ws_fine_cnt[idx];
        sm.bins.bin_min[tid] = p.ws_fine_min[idx];
        sm.bins.bin_max[tid] = p.ws_fine_max[idx];
      }
      __syncthreads();
      final_thresh = resolve_fp32_topk_only_threshold(
          in_row, p.V, sm.st, sm.bins, sm.refine, sm.scratch);
    } else {
      final_thresh = resolve_fp32_exact_radix_fallback(
          in_row, p.V, sm.st, sm.refine, sm.scratch);
    }
  }

  if (tid == 0) {
    p.ws_row_state[row_id].final_thresh = final_thresh;
    p.ws_row_state[row_id].mode = kModeWriteOnly;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
topk_topp_split_stage3_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);

  const uint32_t mode = p.ws_row_state[row_id].mode;
  if (mode == kModeDone) {
    pdl_launch_dependents();
    return;
  }
  const uint32_t final_thresh = p.ws_row_state[row_id].final_thresh;

  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  int32_t v_start = 0, v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);
  write_slice<false>(in_row, out_row, v_start, v_end, final_thresh, p.in_place != 0u);
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// TVM-FFI Host Entrypoint
// ---------------------------------------------------------------------------

template <typename KernelFn>
inline void launch_pdl(
    KernelFn kernel,
    dim3 grid,
    size_t dyn_smem,
    cudaStream_t stream,
    cudaLaunchAttribute& pdl_attr,
    const MaskParams& params) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg.dynamicSmemBytes = dyn_smem;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel, params));
}

void RunTopKTopPMaskLogits(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView top_k,
    tvm::ffi::TensorView top_p,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView workspace,
    int32_t has_top_k,
    int32_t has_top_p,
    int32_t has_temp,
    int32_t in_place) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

  constexpr uint8_t kCode = kBf16 ? kDLBfloat : kDLFloat;
  constexpr uint8_t kBits = kBf16 ? 16 : 32;
  TVM_FFI_ICHECK(is_dtype(logits, kCode, kBits) && is_dtype(out, kCode, kBits));
  TVM_FFI_ICHECK(is_dtype(workspace, kDLUInt, 8) && workspace.ndim() == 1 && workspace.IsContiguous());

  const int32_t ndim = logits.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), ndim);
  for (int32_t d = 0; d < ndim; ++d) {
    TVM_FFI_ICHECK_EQ(out.size(d), logits.size(d));
  }
  TVM_FFI_ICHECK_EQ(logits.stride(ndim - 1), 1);
  TVM_FFI_ICHECK_EQ(out.stride(ndim - 1), 1);

  const int64_t B64 = logits.size(0);
  const int64_t S64 = (ndim == 3) ? logits.size(1) : 1;
  const int64_t V64 = logits.size(ndim - 1);
  const int64_t in_s0 = logits.stride(0);
  const int64_t in_s1 = (ndim == 3) ? logits.stride(1) : 0;
  const int64_t out_s0 = out.stride(0);
  const int64_t out_s1 = (ndim == 3) ? out.stride(1) : 0;

  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(S64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  const int64_t N64 = B64 * S64;
  TVM_FFI_ICHECK_LE(N64, static_cast<int64_t>(INT_MAX));

  if (has_top_k != 0) {
    TVM_FFI_ICHECK(is_dtype(top_k, kDLInt, 32) && top_k.ndim() == 1 && top_k.IsContiguous() &&
                   top_k.size(0) == B64);
  }
  if (has_top_p != 0) {
    TVM_FFI_ICHECK(is_dtype(top_p, kDLFloat, 32) && top_p.ndim() == 1 && top_p.IsContiguous() &&
                   top_p.size(0) == B64);
  }
  if (has_temp != 0) {
    TVM_FFI_ICHECK(is_dtype(temperatures, kDLFloat, 32) && temperatures.ndim() == 1 &&
                   temperatures.IsContiguous() && temperatures.size(0) == B64);
  }

  if (N64 == 0) return;

  const int32_t S = static_cast<int32_t>(S64);
  const int32_t N = static_cast<int32_t>(N64);
  const int32_t V = static_cast<int32_t>(V64);
  const int32_t splits = choose_splits(N, V);

  MaskParams params{};
  params.logits = logits.data_ptr();
  params.out = out.data_ptr();
  params.in_s0 = in_s0;
  params.in_s1 = in_s1;
  params.out_s0 = out_s0;
  params.out_s1 = out_s1;
  params.top_k = (has_top_k != 0) ? static_cast<const int32_t*>(top_k.data_ptr()) : nullptr;
  params.top_p = (has_top_p != 0) ? static_cast<const float*>(top_p.data_ptr()) : nullptr;
  params.temperatures = (has_temp != 0) ? static_cast<const float*>(temperatures.data_ptr()) : nullptr;
  params.S = S;
  params.V = V;
  params.splits = splits;
  params.has_top_k = (has_top_k != 0) ? 1u : 0u;
  params.has_top_p = (has_top_p != 0) ? 1u : 0u;
  params.has_temp = (has_temp != 0) ? 1u : 0u;
  params.in_place = (in_place != 0) ? 1u : 0u;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  if (splits == 1) {
    constexpr size_t kDynSmem = kBf16 ? sizeof(SingleCtaSmemBf16) : sizeof(SingleCtaSmemFp32);
    static_assert(kDynSmem <= 49152u, "Single-CTA dynamic SMEM must fit within default 48 KiB");
    launch_pdl(
        topk_topp_mask_single_cta_kernel,
        dim3(static_cast<uint32_t>(N), 1u, 1u), kDynSmem, stream, pdl_attr, params);
    return;
  }

  // Partition workspace (must match topk_topp_mask_workspace_bytes in topk_topp_mask.py).
  uint8_t* ws_base = static_cast<uint8_t*>(workspace.data_ptr());
  uint64_t off = 0ull;
  auto alloc_ws = [&](uint64_t bytes) -> void* {
    void* ptr = ws_base + off;
    off += align256_u64(bytes);
    return ptr;
  };
  const uint64_t n_u64 = static_cast<uint64_t>(N);
  const uint64_t ns_u64 = n_u64 * static_cast<uint64_t>(splits);
  const uint64_t fine_elems = n_u64 * static_cast<uint64_t>(kBf16 ? (kFineSlotsBf16 * 256) : kLinearSlots);

  params.ws_coarse = static_cast<uint32_t*>(alloc_ws(ns_u64 * 256ull * sizeof(uint32_t)));
  params.ws_max_key = static_cast<uint32_t*>(alloc_ws(ns_u64 * sizeof(uint32_t)));
  params.ws_min_key = static_cast<uint32_t*>(alloc_ws(ns_u64 * sizeof(uint32_t)));
  params.ws_finite_cnt = static_cast<uint32_t*>(alloc_ws(ns_u64 * sizeof(uint32_t)));
  params.ws_row_state = static_cast<RowState*>(alloc_ws(n_u64 * sizeof(RowState)));
  params.ws_fine_cnt = static_cast<uint32_t*>(alloc_ws(fine_elems * sizeof(uint32_t)));
  if constexpr (kBf16) {
    params.ws_tail_exp = static_cast<double*>(alloc_ws(n_u64 * sizeof(double)));
  } else {
    params.ws_fine_q = static_cast<uint64_t*>(alloc_ws(fine_elems * sizeof(uint64_t)));
    params.ws_fine_min = static_cast<uint32_t*>(alloc_ws(fine_elems * sizeof(uint32_t)));
    params.ws_fine_max = static_cast<uint32_t*>(alloc_ws(fine_elems * sizeof(uint32_t)));
  }
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), off);

  const dim3 grid_split(static_cast<uint32_t>(N), static_cast<uint32_t>(splits), 1u);
  const dim3 grid_row(static_cast<uint32_t>(N), 1u, 1u);
  const size_t s1_smem = kBf16 ? sizeof(SplitStage1SmemBf16)
                               : ((has_top_k != 0) ? sizeof(SplitStage1SmemFp32) : 0u);
  constexpr size_t kS2Smem = kBf16 ? sizeof(SplitStage2SmemBf16) : sizeof(SplitStage2SmemFp32);
  constexpr size_t kS2bSmem = kBf16 ? sizeof(SplitStage2bSmemBf16) : sizeof(SplitStage2bSmemFp32);
  static_assert(kS2Smem <= 49152u, "Split stage2 dynamic SMEM must fit within default 48 KiB");
  static_assert(kS2bSmem <= 49152u, "Split stage2b dynamic SMEM must fit within default 48 KiB");

  launch_pdl(topk_topp_split_stage1_kernel, grid_split, s1_smem, stream, pdl_attr, params);
  launch_pdl(topk_topp_split_stage1b_kernel, grid_row, 0u, stream, pdl_attr, params);
  launch_pdl(topk_topp_split_stage2_kernel, grid_split, kS2Smem, stream, pdl_attr, params);
  launch_pdl(topk_topp_split_stage2b_kernel, grid_row, kS2bSmem, stream, pdl_attr, params);
  launch_pdl(topk_topp_split_stage3_kernel, grid_split, 0u, stream, pdl_attr, params);
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunTopKTopPMaskLogits);
