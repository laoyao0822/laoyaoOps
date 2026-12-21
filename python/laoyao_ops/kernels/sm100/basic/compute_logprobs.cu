// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `compute_logprobs`.
//
// Zero-materialization single-pass online log_softmax + optional exact Top-K (0..=32):
//   - Streams `logits` (BF16 or FP32, 2D [B, V] or 3D [B, Q, V]) from HBM once via 256-bit
//     streaming loads (`ld.global.nc.L1::no_allocate.L2::256B.v8.u32`).
//   - Online (m, d, inf_cnt) with fast `ex2.approx.ftz.f32((x - m) * log2(e))` and per-vector
//     48-bit FP32 double-float (`df64`) accumulation (zero FP64 in hot loop; < 1e-6 error vs FP64).
//   - When `top_k > 0`: block-wide Top-K threshold seeded on iteration 0 from both ends of the
//     row (`[0..480)` + `[n_vec-32..n_vec)`), pruning >99% of vectors with a single scalar check
//     into a lock-free SMEM candidate queue (`kCandCap=2048`, 0 mid-loop barriers, 0 spills,
//     3 blocks/SM), with exact deterministic lowest-index tie-breaking via a single register-ABI
//     32-lane bitonic merge and exact overflow recovery if `cand_cnt > kCandCap`.
//   - Adaptive PDL-chained Split-V for small/wave-quantized N (< 296, V >= 8192) using a tiny
//     L2-resident workspace (<= ~257 KiB); Single-CTA otherwise (0 workspace).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_COMPUTE_LOGPROBS_BF16
#error "LAOYAO_COMPUTE_LOGPROBS_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

namespace {

constexpr bool kBf16 = (LAOYAO_COMPUTE_LOGPROBS_BF16 != 0);
constexpr int32_t kBlockThreads = 512;
constexpr int32_t kNumWarps = kBlockThreads / 32;  // 16
constexpr int32_t kVecElems = kBf16 ? 16 : 8;      // 32 bytes per vectorized load
constexpr int32_t kCandCap = 2048;

constexpr int32_t kSmCount = 148;
constexpr int32_t kSplitRowThreshold = 112;
constexpr int32_t kSplitMinV = 8192;
constexpr int32_t kSplitWaveMinV = 16384;
constexpr int32_t kMaxSplits = 40;
constexpr int32_t kMaxTopK = 32;

constexpr uint32_t kSentinelIdx = 0xFFFFFFFFu;
constexpr float kLog2E = 1.44269504088896340736f;

// ---------------------------------------------------------------------------
// Host / Device Utilities
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t align256_u64(uint64_t n) {
  return (n + 255ull) & ~255ull;
}

inline int32_t wave_eff_bps(int32_t ctas) {
  const int32_t waves = (ctas + kSmCount - 1) / kSmCount;
  return static_cast<int32_t>((static_cast<int64_t>(ctas) * 10000ll) /
                              (static_cast<int64_t>(waves) * kSmCount));
}

// Exact Split-V heuristic matching `_choose_splits` in `compute_logprobs.py`.
inline int32_t choose_splits(int32_t N, int32_t V) {
  if (N <= 0 || V < kSplitMinV) return 1;
  if (N < kSplitRowThreshold) {
    int32_t s = (2 * kSmCount) / N;
    const int32_t s_v = V / 4096;
    if (s > kMaxSplits) s = kMaxSplits;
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

inline bool is_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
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

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// ---------------------------------------------------------------------------
// Vectorized Loads & Sanitization Helpers
// ---------------------------------------------------------------------------

struct u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 load_u32x8_stream(const void* ptr) {
  u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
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

__device__ __forceinline__ uint32_t max_bf16x2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ float vec8_bf16_max_f32_finite(const u32x8& vec) {
  const uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
  const uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
  const uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
  const uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
  const uint32_t m = max_bf16x2_u32(max_bf16x2_u32(m0, m1), max_bf16x2_u32(m2, m3));
  return fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
}

__device__ __forceinline__ float vec8_f32_max_f32_finite(const u32x8& vec) {
  const float m0 = fmaxf(__uint_as_float(vec.v[0]), __uint_as_float(vec.v[1]));
  const float m1 = fmaxf(__uint_as_float(vec.v[2]), __uint_as_float(vec.v[3]));
  const float m2 = fmaxf(__uint_as_float(vec.v[4]), __uint_as_float(vec.v[5]));
  const float m3 = fmaxf(__uint_as_float(vec.v[6]), __uint_as_float(vec.v[7]));
  return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

// True iff any packed BF16 in `vec` has exponent == 0xFF (NaN or +/-inf).
__device__ __forceinline__ bool vec8_bf16_has_special(const u32x8& vec) {
  uint32_t acc = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc |= (vec.v[i] & 0x7F807F80u) + 0x00800080u;
  }
  return (acc & 0x80008000u) != 0u;
}

// True iff any FP32 in `vec` has exponent == 0xFF (NaN or +/-inf).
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

__device__ __forceinline__ float bf16_bits_to_f32_sanitized(uint16_t raw) {
  if ((raw & 0x7FFFu) > 0x7F80u) return -INFINITY;
  return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float f32_bits_to_f32_sanitized(uint32_t raw) {
  if ((raw & 0x7FFFFFFFu) > 0x7F800000u) return -INFINITY;
  return __uint_as_float(raw);
}

__device__ __forceinline__ float extract_vec_sanitized(const u32x8& vec, int e) {
  if constexpr (kBf16) {
    const uint32_t word = vec.v[e >> 1];
    const uint16_t raw16 = static_cast<uint16_t>((e & 1) ? (word >> 16) : (word & 0xFFFFu));
    return bf16_bits_to_f32_sanitized(raw16);
  } else {
    return f32_bits_to_f32_sanitized(vec.v[e]);
  }
}

__device__ __forceinline__ float load_scalar_sanitized(const void* row_ptr, int64_t idx) {
  if constexpr (kBf16) {
    return bf16_bits_to_f32_sanitized(static_cast<const uint16_t*>(row_ptr)[idx]);
  } else {
    return f32_bits_to_f32_sanitized(static_cast<const uint32_t*>(row_ptr)[idx]);
  }
}

// ---------------------------------------------------------------------------
// 48-Bit FP32 Double-Float (`df64`) & Associative LSE State
// ---------------------------------------------------------------------------

struct df64 {
  float hi;
  float lo;
};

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

__device__ __forceinline__ df64 df64_mul_f32(df64 a, float b) {
  const float p_hi = __fmul_rn(a.hi, b);
  const float p_lo = __fadd_rn(fmaf(a.hi, b, -p_hi), __fmul_rn(a.lo, b));
  const float hi2 = __fadd_rn(p_hi, p_lo);
  return {hi2, __fsub_rn(p_lo, __fsub_rn(hi2, p_hi))};
}

// In-register 3-word LSE accumulator (frees 1 register in hot loops vs 4-word struct):
//   - When `m == +INFINITY`: `d_lo_bits` stores exact `uint32_t inf_cnt` (1..INT_MAX).
//   - Otherwise: `{d_hi, __uint_as_float(d_lo_bits)}` is exact 48-bit `df64`.
struct LseAcc {
  float m;
  float d_hi;
  uint32_t d_lo_bits;
};

struct alignas(16) SplitLse {
  float m;
  float d_hi;
  uint32_t d_lo_bits;
  uint32_t _pad;
};
static_assert(sizeof(SplitLse) == 16, "SplitLse must be exactly 16 bytes");

__device__ __forceinline__ LseAcc make_empty_lse() {
  return {-INFINITY, 0.0f, 0u};
}

__device__ __forceinline__ SplitLse pack_lse(LseAcc a) {
  return {a.m, a.d_hi, a.d_lo_bits, 0u};
}

__device__ __forceinline__ LseAcc unpack_lse(SplitLse s) {
  return {s.m, s.d_hi, s.d_lo_bits};
}

__device__ __forceinline__ LseAcc combine_lse(LseAcc a, LseAcc b) {
  const bool a_inf = (a.m == INFINITY);
  const bool b_inf = (b.m == INFINITY);
  if (a_inf || b_inf) {
    const uint32_t cnt = (a_inf ? a.d_lo_bits : 0u) + (b_inf ? b.d_lo_bits : 0u);
    return {INFINITY, 0.0f, cnt};
  }
  if (a.m == -INFINITY) return b;
  if (b.m == -INFINITY) return a;
  if (a.m >= b.m) {
    const float sc = expf(b.m - a.m);
    const df64 d = df64_add(
        {a.d_hi, __uint_as_float(a.d_lo_bits)},
        df64_mul_f32({b.d_hi, __uint_as_float(b.d_lo_bits)}, sc));
    return {a.m, d.hi, __float_as_uint(d.lo)};
  }
  const float sc = expf(a.m - b.m);
  const df64 d = df64_add(
      {b.d_hi, __uint_as_float(b.d_lo_bits)},
      df64_mul_f32({a.d_hi, __uint_as_float(a.d_lo_bits)}, sc));
  return {b.m, d.hi, __float_as_uint(d.lo)};
}

__device__ __forceinline__ LseAcc warp_reduce_lse(LseAcc st) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    LseAcc o;
    o.m = __shfl_xor_sync(0xFFFFFFFFu, st.m, offset);
    o.d_hi = __shfl_xor_sync(0xFFFFFFFFu, st.d_hi, offset);
    o.d_lo_bits = __shfl_xor_sync(0xFFFFFFFFu, st.d_lo_bits, offset);
    st = combine_lse(st, o);
  }
  return st;
}

__device__ __forceinline__ void lse_add_scalar(LseAcc& st, float x) {
  if (x == -INFINITY) return;
  if (x == INFINITY) {
    st.d_lo_bits = (st.m == INFINITY) ? (st.d_lo_bits + 1u) : 1u;
    st.d_hi = 0.0f;
    st.m = INFINITY;
    return;
  }
  if (st.m == INFINITY) return;
  if (x > st.m) {
    if (st.m > -INFINITY) {
      const df64 scaled = df64_mul_f32({st.d_hi, __uint_as_float(st.d_lo_bits)}, expf(st.m - x));
      st.d_hi = scaled.hi;
      st.d_lo_bits = __float_as_uint(scaled.lo);
    }
    st.m = x;
  }
  const df64 updated =
      df64_add_f32({st.d_hi, __uint_as_float(st.d_lo_bits)}, ex2_approx_ftz((x - st.m) * kLog2E));
  st.d_hi = updated.hi;
  st.d_lo_bits = __float_as_uint(updated.lo);
}

struct FinalLseScalar {
  float m;
  uint32_t inf_cnt;
  double log_term;  // log(d) if finite, or -log(inf_cnt) if inf_cnt > 0
};

__device__ __forceinline__ FinalLseScalar finalize_lse(LseAcc st) {
  FinalLseScalar out{};
  out.m = st.m;
  if (st.m == INFINITY) {
    out.inf_cnt = st.d_lo_bits;
    out.log_term = -log(static_cast<double>(st.d_lo_bits));
  } else if (st.m > -INFINITY) {
    out.inf_cnt = 0u;
    out.log_term =
        log(static_cast<double>(st.d_hi) + static_cast<double>(__uint_as_float(st.d_lo_bits)));
  } else {
    out.inf_cnt = 0u;
    out.log_term = 0.0;
  }
  return out;
}

__device__ __forceinline__ float compute_final_logprob(float x, const FinalLseScalar& row) {
  if (row.inf_cnt > 0u) {
    if (x == INFINITY) {
      const float r = static_cast<float>(row.log_term);
      return (r >= 0.0f) ? 0.0f : r;
    }
    return -INFINITY;
  }
  if (row.m == -INFINITY || x == -INFINITY) {
    return -INFINITY;
  }
  const double lp = (static_cast<double>(x) - static_cast<double>(row.m)) - row.log_term;
  const float lpf = static_cast<float>(lp);
  return (lpf >= 0.0f) ? 0.0f : lpf;
}

// ---------------------------------------------------------------------------
// 32-Lane Bitonic Top-K Primitives & Block SMEM Candidate Compaction
// ---------------------------------------------------------------------------

struct TopKPair {
  float v;
  uint32_t i;
};

__device__ __forceinline__ bool kv_better(float va, uint32_t ia, float vb, uint32_t ib) {
  return (va > vb) || ((va == vb) && (ia < ib));
}

__device__ __forceinline__ bool kv_ge(float va, uint32_t ia, float vb, uint32_t ib) {
  return (va > vb) || ((va == vb) && (ia <= ib));
}

__device__ __forceinline__ void bitonic_cas(
    float& v, uint32_t& idx, int32_t lane, int32_t stride, bool want_better_at_lower) {
  const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
  const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
  const bool is_lower = ((lane & stride) == 0);
  const bool keep_better = (is_lower == want_better_at_lower);
  const bool other_better = kv_better(ov, oi, v, idx);
  if (other_better == keep_better) {
    v = ov;
    idx = oi;
  }
}

__device__ __forceinline__ void warp_merge_presorted_asc_into_desc(
    float& tv, uint32_t& tidx, float cv, uint32_t ci, int32_t lane) {
  if (kv_better(cv, ci, tv, tidx)) {
    tv = cv;
    tidx = ci;
  }
  bitonic_cas(tv, tidx, lane, 16, true);
  bitonic_cas(tv, tidx, lane, 8, true);
  bitonic_cas(tv, tidx, lane, 4, true);
  bitonic_cas(tv, tidx, lane, 2, true);
  bitonic_cas(tv, tidx, lane, 1, true);
}

// Pure register-ABI `__noinline__` 32-lane bitonic sort + merge (0 stack frame, 1 code copy).
__device__ __noinline__ TopKPair warp_merge_topk32_val(
    float tv, uint32_t tidx, float cv, uint32_t ci, int32_t lane) {
  bitonic_cas(cv, ci, lane, 1, (lane & 2) != 0);
  {
    const bool desc = (lane & 4) != 0;
    bitonic_cas(cv, ci, lane, 2, desc);
    bitonic_cas(cv, ci, lane, 1, desc);
  }
  {
    const bool desc = (lane & 8) != 0;
    bitonic_cas(cv, ci, lane, 4, desc);
    bitonic_cas(cv, ci, lane, 2, desc);
    bitonic_cas(cv, ci, lane, 1, desc);
  }
  {
    const bool desc = (lane & 16) != 0;
    bitonic_cas(cv, ci, lane, 8, desc);
    bitonic_cas(cv, ci, lane, 4, desc);
    bitonic_cas(cv, ci, lane, 2, desc);
    bitonic_cas(cv, ci, lane, 1, desc);
  }
  bitonic_cas(cv, ci, lane, 16, false);
  bitonic_cas(cv, ci, lane, 8, false);
  bitonic_cas(cv, ci, lane, 4, false);
  bitonic_cas(cv, ci, lane, 2, false);
  bitonic_cas(cv, ci, lane, 1, false);

  warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
  return {tv, tidx};
}

struct BlockSmemNoTopK {
  LseAcc lse[kNumWarps];
};

struct BlockSmemTopK {
  LseAcc lse[kNumWarps];
  float top_v[kMaxTopK];
  uint32_t top_i[kMaxTopK];
  float w_v[kNumWarps][kMaxTopK];
  uint32_t w_i[kNumWarps][kMaxTopK];
  float cand_v[kCandCap];
  uint32_t cand_i[kCandCap];
  float iter0_v[kBlockThreads];
  uint32_t iter0_i[kBlockThreads];
  uint32_t cand_cnt;
  float kth;
  uint32_t kth_id;
  int32_t pro;
  int32_t v_vec_start;
  int32_t n_vec;
  const void* row_ptr;
  FinalLseScalar final_lse;
};

__device__ __forceinline__ void block_tree_reduce_warps_to_top(
    BlockSmemTopK& sm, float tv, uint32_t tidx, int32_t top_k, int32_t lane, int32_t wid) {
  if (lane < top_k) {
    sm.w_v[wid][lane] = tv;
    sm.w_i[wid][lane] = tidx;
  }
  __syncthreads();
  const int32_t rev = 31 - lane;
  if (wid < 8) {
    const float cv = (rev < top_k) ? sm.w_v[wid + 8][rev] : -INFINITY;
    const uint32_t ci = (rev < top_k) ? sm.w_i[wid + 8][rev] : kSentinelIdx;
    warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
    if (lane < top_k) {
      sm.w_v[wid][lane] = tv;
      sm.w_i[wid][lane] = tidx;
    }
  }
  __syncthreads();
  if (wid < 4) {
    const float cv = (rev < top_k) ? sm.w_v[wid + 4][rev] : -INFINITY;
    const uint32_t ci = (rev < top_k) ? sm.w_i[wid + 4][rev] : kSentinelIdx;
    warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
    if (lane < top_k) {
      sm.w_v[wid][lane] = tv;
      sm.w_i[wid][lane] = tidx;
    }
  }
  __syncthreads();
  if (wid < 2) {
    const float cv = (rev < top_k) ? sm.w_v[wid + 2][rev] : -INFINITY;
    const uint32_t ci = (rev < top_k) ? sm.w_i[wid + 2][rev] : kSentinelIdx;
    warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
    if (lane < top_k) {
      sm.w_v[wid][lane] = tv;
      sm.w_i[wid][lane] = tidx;
    }
  }
  __syncthreads();
  if (wid == 0) {
    const float cv = (rev < top_k) ? sm.w_v[1][rev] : -INFINITY;
    const uint32_t ci = (rev < top_k) ? sm.w_i[1][rev] : kSentinelIdx;
    warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
    if (lane < top_k) {
      sm.top_v[lane] = tv;
      sm.top_i[lane] = tidx;
    }
    if (lane == top_k - 1) {
      sm.kth = tv;
      sm.kth_id = tidx;
      sm.cand_cnt = 0u;
    }
  }
  __syncthreads();
}

__device__ __noinline__ void block_compact_candidates(
    BlockSmemTopK& sm, int32_t count, int32_t top_k, bool merge_existing) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;

  float tv = -INFINITY;
  uint32_t tidx = kSentinelIdx;
  if (merge_existing && wid == 0 && lane < top_k) {
    tv = sm.top_v[lane];
    tidx = sm.top_i[lane];
  }
  for (int32_t base = wid * 32; base < count; base += kBlockThreads) {
    const int32_t idx = base + lane;
    const float cv = (idx < count) ? sm.cand_v[idx] : -INFINITY;
    const uint32_t ci = (idx < count) ? sm.cand_i[idx] : kSentinelIdx;
    const TopKPair r = warp_merge_topk32_val(tv, tidx, cv, ci, lane);
    tv = r.v;
    tidx = r.i;
  }
  block_tree_reduce_warps_to_top(sm, tv, tidx, top_k, lane, wid);
}

// Rare exact recovery if SMEM candidate queue ever exceeded `kCandCap`.
// Processes `[v_start, v_end)` in `kCandCap`-sized chunks (overflow is mathematically impossible
// since each chunk has <= `kCandCap` elements) pruned by `(floor_v, floor_i)` (0 duplicates, 0 spills).
__device__ __noinline__ void block_topk_overflow_recover(
    BlockSmemTopK& sm, const void* row_ptr, int32_t v_start, int32_t v_end, int32_t top_k) {
  block_compact_candidates(sm, kCandCap, top_k, true);
  float kth = sm.kth;
  uint32_t kth_id = sm.kth_id;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < top_k) {
    sm.top_v[tid] = -INFINITY;
    sm.top_i[tid] = kSentinelIdx;
  }
  if (tid == 0) sm.cand_cnt = 0u;
  __syncthreads();

  for (int32_t chunk = v_start; chunk < v_end; chunk += kCandCap) {
    const int32_t c_end = (chunk + kCandCap < v_end) ? (chunk + kCandCap) : v_end;
    for (int32_t idx = chunk + tid; idx < c_end; idx += kBlockThreads) {
      const float val = load_scalar_sanitized(row_ptr, idx);
      if (kv_ge(val, static_cast<uint32_t>(idx), kth, kth_id)) {
        const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
        sm.cand_v[pos] = val;
        sm.cand_i[pos] = static_cast<uint32_t>(idx);
      }
    }
    __syncthreads();
    const uint32_t cnt = sm.cand_cnt;
    if (cnt > 0u) {
      block_compact_candidates(sm, static_cast<int32_t>(cnt), top_k, true);
      if (kv_better(sm.kth, sm.kth_id, kth, kth_id)) {
        kth = sm.kth;
        kth_id = sm.kth_id;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel Parameters & Row / Slice Helpers
// ---------------------------------------------------------------------------

struct LogprobsParams {
  const void* logits;
  const void* sampled_ids;
  float* out_sampled_lp;
  int32_t* out_top_ids;
  float* out_top_lp;

  SplitLse* ws_lse;
  float* ws_top_v;
  uint32_t* ws_top_i;

  int64_t in_s0;
  int64_t in_s1;
  int32_t Q;
  int32_t V;
  int32_t splits;
  int32_t top_k;
  uint8_t sampled_is_i64;
};

__device__ __forceinline__ const void* get_row_ptr(const LogprobsParams& p, int32_t row_id) {
  int32_t b_idx = row_id;
  int32_t q_idx = 0;
  if (p.Q > 1) {
    b_idx = row_id / p.Q;
    q_idx = row_id - b_idx * p.Q;
  }
  const int64_t off = static_cast<int64_t>(b_idx) * p.in_s0 + static_cast<int64_t>(q_idx) * p.in_s1;
  if constexpr (kBf16) {
    return static_cast<const uint16_t*>(p.logits) + off;
  } else {
    return static_cast<const uint32_t*>(p.logits) + off;
  }
}

__device__ __forceinline__ float load_sampled_logit_sanitized(
    const LogprobsParams& p, const void* row_ptr, int32_t row_id) {
  const int64_t tok64 = (p.sampled_is_i64 != 0u)
                            ? static_cast<const int64_t*>(p.sampled_ids)[row_id]
                            : static_cast<int64_t>(static_cast<const int32_t*>(p.sampled_ids)[row_id]);
  if (tok64 < 0 || tok64 >= static_cast<int64_t>(p.V)) {
    return -INFINITY;
  }
  return load_scalar_sanitized(row_ptr, tok64);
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
// Core Vector LSE Processing (Zero-Call Cold Special Path for Zero Spills!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void push_vec_candidates_inline(
    const u32x8& vec,
    uint32_t base_idx,
    float kth,
    uint32_t kth_id,
    BlockSmemTopK& sm) {
  if constexpr (kBf16) {
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float lo = bf16_bits_to_f32_sanitized(static_cast<uint16_t>(vec.v[w] & 0xFFFFu));
      const float hi = bf16_bits_to_f32_sanitized(static_cast<uint16_t>(vec.v[w] >> 16));
      const uint32_t i0 = base_idx + static_cast<uint32_t>(2 * w);
      const uint32_t i1 = i0 + 1u;
      if (kv_better(lo, i0, kth, kth_id)) {
        const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
        if (pos < static_cast<uint32_t>(kCandCap)) {
          sm.cand_v[pos] = lo;
          sm.cand_i[pos] = i0;
        }
      }
      if (kv_better(hi, i1, kth, kth_id)) {
        const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
        if (pos < static_cast<uint32_t>(kCandCap)) {
          sm.cand_v[pos] = hi;
          sm.cand_i[pos] = i1;
        }
      }
    }
  } else {
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float x = f32_bits_to_f32_sanitized(vec.v[w]);
      const uint32_t i0 = base_idx + static_cast<uint32_t>(w);
      if (kv_better(x, i0, kth, kth_id)) {
        const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
        if (pos < static_cast<uint32_t>(kCandCap)) {
          sm.cand_v[pos] = x;
          sm.cand_i[pos] = i0;
        }
      }
    }
  }
}

__device__ __forceinline__ void push_vec_candidates_skip(
    const u32x8& vec,
    uint32_t base_idx,
    uint32_t skip_idx,
    float kth,
    uint32_t kth_id,
    BlockSmemTopK& sm) {
#pragma unroll
  for (int e = 0; e < kVecElems; ++e) {
    const uint32_t ie = base_idx + static_cast<uint32_t>(e);
    if (ie != skip_idx) {
      const float ve = extract_vec_sanitized(vec, e);
      if (kv_better(ve, ie, kth, kth_id)) {
        const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
        if (pos < static_cast<uint32_t>(kCandCap)) {
          sm.cand_v[pos] = ve;
          sm.cand_i[pos] = ie;
        }
      }
    }
  }
}

template <bool kPushTopK>
__device__ __forceinline__ float process_vec_lse(
    const u32x8& vec,
    const void* vec_ptr,
    LseAcc& st,
    uint32_t base_idx,
    float kth,
    uint32_t kth_id,
    BlockSmemTopK* sm) {
  const bool has_special = kBf16 ? vec8_bf16_has_special(vec) : vec8_f32_has_special(vec);
  if (__builtin_expect(!has_special, 1)) {
    const float vec_max = kBf16 ? vec8_bf16_max_f32_finite(vec) : vec8_f32_max_f32_finite(vec);
    if (__builtin_expect(st.m != INFINITY, 1)) {
      if (vec_max > st.m) {
        if (st.m > -INFINITY) {
          const df64 sc =
              df64_mul_f32({st.d_hi, __uint_as_float(st.d_lo_bits)}, expf(st.m - vec_max));
          st.d_hi = sc.hi;
          st.d_lo_bits = __float_as_uint(sc.lo);
        }
        st.m = vec_max;
      }
      float vs0 = 0.0f;
      float vs1 = 0.0f;
      if constexpr (kBf16) {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float lo = __uint_as_float(vec.v[w] << 16);
          const float hi = __uint_as_float(vec.v[w] & 0xFFFF0000u);
          vs0 += ex2_approx_ftz((lo - st.m) * kLog2E);
          vs1 += ex2_approx_ftz((hi - st.m) * kLog2E);
        }
      } else {
#pragma unroll
        for (int w = 0; w < 8; w += 2) {
          const float x0 = __uint_as_float(vec.v[w]);
          const float x1 = __uint_as_float(vec.v[w + 1]);
          vs0 += ex2_approx_ftz((x0 - st.m) * kLog2E);
          vs1 += ex2_approx_ftz((x1 - st.m) * kLog2E);
        }
      }
      const df64 u = df64_add_f32({st.d_hi, __uint_as_float(st.d_lo_bits)}, vs0 + vs1);
      st.d_hi = u.hi;
      st.d_lo_bits = __float_as_uint(u.lo);
    }
    if constexpr (kPushTopK) {
      if (__builtin_expect((vec_max > kth) || ((vec_max == kth) && (base_idx < kth_id)), 0)) {
        push_vec_candidates_inline(vec, base_idx, kth, kth_id, *sm);
      }
    }
    return vec_max;
  }

  constexpr uint32_t kNegInfWord = kBf16 ? 0xFF80FF80u : 0xFF800000u;
  float vec_max = -INFINITY;
  if (!vec8_all_eq(vec, kNegInfWord)) {
#pragma unroll 1
    for (int e = 0; e < kVecElems; ++e) {
      const float x = load_scalar_sanitized(vec_ptr, e);
      vec_max = fmaxf(vec_max, x);
      lse_add_scalar(st, x);
    }
  }
  if constexpr (kPushTopK) {
    if (__builtin_expect((vec_max > kth) || ((vec_max == kth) && (base_idx < kth_id)), 0)) {
#pragma unroll 1
      for (int e = 0; e < kVecElems; ++e) {
        const uint32_t ie = base_idx + static_cast<uint32_t>(e);
        const float ve = load_scalar_sanitized(vec_ptr, e);
        if (kv_better(ve, ie, kth, kth_id)) {
          const uint32_t pos = atomicAdd(&sm->cand_cnt, 1u);
          if (pos < static_cast<uint32_t>(kCandCap)) {
            sm->cand_v[pos] = ve;
            sm->cand_i[pos] = ie;
          }
        }
      }
    }
  }
  return vec_max;
}

// ---------------------------------------------------------------------------
// Single-Pass Slice Scanners (Pure LSE & LSE + Block-Queue Top-K)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void scan_slice_no_topk(
    const void* row_ptr, int32_t v_start, int32_t v_end, LseAcc& st) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t len = v_end - v_start;
  if (len <= 0) return;

  constexpr size_t kElemBytes = kBf16 ? 2u : 4u;
  const uint8_t* slice_bytes =
      static_cast<const uint8_t*>(row_ptr) + static_cast<size_t>(v_start) * kElemBytes;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(slice_bytes);
  const int32_t pro = static_cast<int32_t>(((32u - (addr & 31u)) & 31u) / kElemBytes);

  if (len < pro + kVecElems) {
    const int32_t idx = v_start + tid;
    if (idx < v_end) {
      lse_add_scalar(st, load_scalar_sanitized(row_ptr, idx));
    }
    return;
  }

  if (pro > 0 && tid < pro) {
    lse_add_scalar(st, load_scalar_sanitized(row_ptr, v_start + tid));
  }

  const int32_t v_vec_start = v_start + pro;
  const int32_t n_vec = (v_end - v_vec_start) / kVecElems;
  const uint8_t* vec_base_ptr =
      static_cast<const uint8_t*>(row_ptr) + static_cast<size_t>(v_vec_start) * kElemBytes;

  for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
    const uint8_t* vptr = vec_base_ptr + static_cast<size_t>(vi) * 32u;
    const u32x8 vec = load_u32x8_stream(vptr);
    (void)process_vec_lse<false>(vec, vptr, st, 0u, -INFINITY, kSentinelIdx, nullptr);
  }

  const int32_t vec_end = v_vec_start + n_vec * kVecElems;
  if (vec_end + tid < v_end) {
    lse_add_scalar(st, load_scalar_sanitized(row_ptr, vec_end + tid));
  }
}

__device__ __forceinline__ void scan_slice_topk(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    int32_t top_k,
    LseAcc& st,
    BlockSmemTopK& sm) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t len = v_end - v_start;
  if (len <= 0) {
    if (tid < top_k) {
      sm.top_v[tid] = -INFINITY;
      sm.top_i[tid] = kSentinelIdx;
    }
    __syncthreads();
    return;
  }

  constexpr size_t kElemBytes = kBf16 ? 2u : 4u;
  const uint8_t* slice_bytes =
      static_cast<const uint8_t*>(row_ptr) + static_cast<size_t>(v_start) * kElemBytes;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(slice_bytes);
  const int32_t pro0 = static_cast<int32_t>(((32u - (addr & 31u)) & 31u) / kElemBytes);

  if (len < pro0 + kVecElems) {
    const int32_t idx = v_start + tid;
    float x = -INFINITY;
    uint32_t xi = kSentinelIdx;
    if (idx < v_end) {
      x = load_scalar_sanitized(row_ptr, idx);
      xi = static_cast<uint32_t>(idx);
      lse_add_scalar(st, x);
    }
    sm.cand_v[tid] = x;
    sm.cand_i[tid] = xi;
    __syncthreads();
    block_compact_candidates(sm, len, top_k, false);
    return;
  }

  // Iter 0: seed block-wide Top-K from both ends (`[0..480)` + `[n_vec-32..n_vec)` when n_vec>=512).
  // Stash block-uniform metadata and `(vmax0, bi0)` in SMEM so live register count hits 0 spills.
  int32_t seed_cnt = 0;
  {
    const int32_t v_vec_start0 = v_start + pro0;
    const int32_t n_vec0 = (v_end - v_vec_start0) / kVecElems;
    const bool split_ends0 = (n_vec0 >= kBlockThreads);
    seed_cnt = split_ends0 ? kBlockThreads : n_vec0;
    const uint8_t* vec_base_ptr =
        static_cast<const uint8_t*>(row_ptr) + static_cast<size_t>(v_vec_start0) * kElemBytes;
    const int32_t vi0 = split_ends0
                            ? ((tid < 480) ? tid : (n_vec0 - 32 + (tid - 480)))
                            : ((tid < n_vec0) ? tid : -1);
    float vmax0 = -INFINITY;
    uint32_t bi0 = kSentinelIdx;
    if (vi0 >= 0) {
      const uint8_t* vptr = vec_base_ptr + static_cast<size_t>(vi0) * 32u;
      const u32x8 vec = load_u32x8_l2(vptr);
      const uint32_t base0 = static_cast<uint32_t>(v_vec_start0 + vi0 * kVecElems);
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        const float ve = extract_vec_sanitized(vec, e);
        const uint32_t ie = base0 + static_cast<uint32_t>(e);
        if (kv_better(ve, ie, vmax0, bi0)) {
          vmax0 = ve;
          bi0 = ie;
        }
      }
      (void)process_vec_lse<false>(vec, vptr, st, 0u, -INFINITY, kSentinelIdx, nullptr);
    }
    sm.cand_v[tid] = vmax0;
    sm.cand_i[tid] = bi0;
    sm.iter0_v[tid] = vmax0;
    sm.iter0_i[tid] = bi0;
    if (tid == 0) {
      sm.row_ptr = row_ptr;
      sm.pro = pro0;
      sm.v_vec_start = v_vec_start0;
      sm.n_vec = n_vec0;
    }
  }
  __syncthreads();
  block_compact_candidates(sm, seed_cnt, top_k, false);

  const void* rptr = sm.row_ptr;
  const int32_t pro = sm.pro;
  const int32_t v_vec_start = sm.v_vec_start;
  const int32_t n_vec = sm.n_vec;
  const bool split_ends = (n_vec >= kBlockThreads);
  const float kth = sm.kth;
  const uint32_t kth_id = sm.kth_id;
  const uint8_t* vec_base_ptr =
      static_cast<const uint8_t*>(rptr) + static_cast<size_t>(v_vec_start) * kElemBytes;

  // Re-check only the few L2-hot iter-0 vectors that can beat `(kth, kth_id)`.
  {
    const int32_t vi0 = split_ends
                            ? ((tid < 480) ? tid : (n_vec - 32 + (tid - 480)))
                            : ((tid < n_vec) ? tid : -1);
    if (vi0 >= 0) {
      const uint32_t base0 = static_cast<uint32_t>(v_vec_start + vi0 * kVecElems);
      const float vmax0 = sm.iter0_v[tid];
      if (__builtin_expect((vmax0 > kth) || ((vmax0 == kth) && (base0 < kth_id)), 0)) {
        const u32x8 vec = load_u32x8_l2(vec_base_ptr + static_cast<size_t>(vi0) * 32u);
        push_vec_candidates_skip(vec, base0, sm.iter0_i[tid], kth, kth_id, sm);
      }
    }
  }

  // Optional alignment prologue (0..15 BF16 or 0..7 FP32 elements).
  if (pro > 0 && tid < pro) {
    const int32_t idx = v_start + tid;
    const float x = load_scalar_sanitized(rptr, idx);
    lse_add_scalar(st, x);
    if (kv_better(x, static_cast<uint32_t>(idx), kth, kth_id)) {
      const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
      if (pos < static_cast<uint32_t>(kCandCap)) {
        sm.cand_v[pos] = x;
        sm.cand_i[pos] = static_cast<uint32_t>(idx);
      }
    }
  }

  // Main streaming loop over `[480, n_vec - 32)` (0 mid-loop barriers, 0 spills!).
  if (split_ends) {
    const int32_t main_end = n_vec - 32;
    for (int32_t vi = 480 + tid; vi < main_end; vi += kBlockThreads) {
      const uint8_t* vptr = vec_base_ptr + static_cast<size_t>(vi) * 32u;
      const u32x8 vec = load_u32x8_stream(vptr);
      const uint32_t base_idx = static_cast<uint32_t>(v_vec_start + vi * kVecElems);
      (void)process_vec_lse<true>(vec, vptr, st, base_idx, kth, kth_id, &sm);
    }
  }

  // Optional scalar epilogue (0..15 BF16 or 0..7 FP32 elements).
  const int32_t vec_end = v_vec_start + n_vec * kVecElems;
  if (vec_end + tid < v_end) {
    const int32_t idx = vec_end + tid;
    const float x = load_scalar_sanitized(rptr, idx);
    lse_add_scalar(st, x);
    if (kv_better(x, static_cast<uint32_t>(idx), kth, kth_id)) {
      const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
      if (pos < static_cast<uint32_t>(kCandCap)) {
        sm.cand_v[pos] = x;
        sm.cand_i[pos] = static_cast<uint32_t>(idx);
      }
    }
  }

  __syncthreads();
  const uint32_t total_cand = sm.cand_cnt;
  if (__builtin_expect(total_cand > static_cast<uint32_t>(kCandCap), 0)) {
    block_topk_overflow_recover(sm, rptr, v_start, v_end, top_k);
  } else if (total_cand > 0u) {
    block_compact_candidates(sm, static_cast<int32_t>(total_cand), top_k, true);
  }
}

__device__ __forceinline__ LseAcc block_reduce_lse(
    LseAcc st, LseAcc smem_lse[kNumWarps], int32_t lane, int32_t wid) {
  st = warp_reduce_lse(st);
  if (lane == 0) smem_lse[wid] = st;
  __syncthreads();
  if (wid == 0) {
    LseAcc cur = (lane < kNumWarps) ? smem_lse[lane] : make_empty_lse();
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      LseAcc o;
      o.m = __shfl_xor_sync(0xFFFFFFFFu, cur.m, offset);
      o.d_hi = __shfl_xor_sync(0xFFFFFFFFu, cur.d_hi, offset);
      o.d_lo_bits = __shfl_xor_sync(0xFFFFFFFFu, cur.d_lo_bits, offset);
      cur = combine_lse(cur, o);
    }
    return cur;
  }
  return make_empty_lse();
}

// ---------------------------------------------------------------------------
// Kernel 1: Single-CTA (S == 1) — Zero Workspace, Single HBM Pass
// ---------------------------------------------------------------------------

template <bool kHasTopK>
__global__ void __launch_bounds__(kBlockThreads, 3)
compute_logprobs_single_cta_kernel(LogprobsParams p) {
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;

  const void* row_ptr = get_row_ptr(p, row_id);
  LseAcc st = make_empty_lse();

  pdl_wait();

  if constexpr (!kHasTopK) {
    __shared__ BlockSmemNoTopK sm;
    float x_sampled = -INFINITY;
    if (tid == 0) {
      x_sampled = load_sampled_logit_sanitized(p, row_ptr, row_id);
    }
    scan_slice_no_topk(row_ptr, 0, p.V, st);
    const LseAcc row_lse = block_reduce_lse(st, sm.lse, lane, wid);
    if (tid == 0) {
      const FinalLseScalar fl = finalize_lse(row_lse);
      p.out_sampled_lp[row_id] = compute_final_logprob(x_sampled, fl);
    }
  } else {
    __shared__ BlockSmemTopK sm;
    scan_slice_topk(row_ptr, 0, p.V, p.top_k, st, sm);
    float x_sampled = -INFINITY;
    if (tid == 0) {
      x_sampled = load_sampled_logit_sanitized(p, get_row_ptr(p, row_id), row_id);
    }
    const LseAcc row_lse = block_reduce_lse(st, sm.lse, lane, wid);
    if (tid == 0) {
      const FinalLseScalar fl = finalize_lse(row_lse);
      sm.final_lse = fl;
      p.out_sampled_lp[row_id] = compute_final_logprob(x_sampled, fl);
    }
    __syncthreads();
    if (tid < p.top_k) {
      const FinalLseScalar fl = sm.final_lse;
      const int64_t out_off = static_cast<int64_t>(row_id) * p.top_k + tid;
      p.out_top_ids[out_off] = static_cast<int32_t>(sm.top_i[tid]);
      p.out_top_lp[out_off] = compute_final_logprob(sm.top_v[tid], fl);
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2: Split-V Stage 1 — Single-Pass Partial LSE + Optional Top-K
// ---------------------------------------------------------------------------

template <bool kHasTopK>
__global__ void __launch_bounds__(kBlockThreads, 3)
compute_logprobs_split_stage1_kernel(LogprobsParams p) {
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;

  const void* row_ptr = get_row_ptr(p, row_id);
  int32_t v_start = 0;
  int32_t v_end = 0;
  split_range_aligned16(p.V, p.splits, split_id, v_start, v_end);

  LseAcc st = make_empty_lse();
  const int64_t slot = static_cast<int64_t>(row_id) * p.splits + split_id;

  pdl_wait();

  if constexpr (!kHasTopK) {
    __shared__ BlockSmemNoTopK sm;
    scan_slice_no_topk(row_ptr, v_start, v_end, st);
    pdl_launch_dependents();
    const LseAcc part_lse = block_reduce_lse(st, sm.lse, lane, wid);
    if (tid == 0) {
      p.ws_lse[slot] = pack_lse(part_lse);
    }
  } else {
    __shared__ BlockSmemTopK sm;
    scan_slice_topk(row_ptr, v_start, v_end, p.top_k, st, sm);
    pdl_launch_dependents();
    const LseAcc part_lse = block_reduce_lse(st, sm.lse, lane, wid);
    if (tid == 0) {
      p.ws_lse[slot] = pack_lse(part_lse);
    }
    if (tid < p.top_k) {
      const int64_t off = slot * p.top_k + tid;
      p.ws_top_v[off] = sm.top_v[tid];
      p.ws_top_i[off] = sm.top_i[tid];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Split-V Stage 2 — Tiny PDL Reduce over `S` L2-Hot Partials
// ---------------------------------------------------------------------------

constexpr int32_t kStage2NoTopKThreads = 32;
constexpr int32_t kStage2TopKThreads = 128;
constexpr int32_t kStage2TopKWarps = kStage2TopKThreads / 32;  // 4

template <bool kHasTopK>
__global__ void __launch_bounds__(kHasTopK ? kStage2TopKThreads : kStage2NoTopKThreads)
compute_logprobs_split_stage2_kernel(LogprobsParams p) {
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // Prefetch sampled logit BEFORE pdl_wait (overlaps with Stage 1 tail).
  float x_sampled = -INFINITY;
  if (tid == 0) {
    const void* row_ptr = get_row_ptr(p, row_id);
    x_sampled = load_sampled_logit_sanitized(p, row_ptr, row_id);
  }

  pdl_wait();

  const int64_t row_slot_base = static_cast<int64_t>(row_id) * p.splits;

  if constexpr (!kHasTopK) {
    LseAcc st = make_empty_lse();
    for (int32_t s = tid; s < p.splits; s += kStage2NoTopKThreads) {
      st = combine_lse(st, unpack_lse(p.ws_lse[row_slot_base + s]));
    }
    st = warp_reduce_lse(st);
    if (tid == 0) {
      const FinalLseScalar fl = finalize_lse(st);
      p.out_sampled_lp[row_id] = compute_final_logprob(x_sampled, fl);
    }
  } else {
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    __shared__ LseAcc s_lse[kStage2TopKWarps];
    __shared__ float s_top_v[kStage2TopKWarps][kMaxTopK];
    __shared__ uint32_t s_top_i[kStage2TopKWarps][kMaxTopK];
    __shared__ FinalLseScalar s_final_lse;

    // 1. Reduce S partial LSE states across 4 warps.
    LseAcc st = make_empty_lse();
    for (int32_t s = tid; s < p.splits; s += kStage2TopKThreads) {
      st = combine_lse(st, unpack_lse(p.ws_lse[row_slot_base + s]));
    }
    st = warp_reduce_lse(st);
    if (lane == 0) s_lse[wid] = st;
    __syncthreads();
    if (wid == 0) {
      LseAcc cur = (lane < kStage2TopKWarps) ? s_lse[lane] : make_empty_lse();
#pragma unroll
      for (int offset = kStage2TopKWarps / 2; offset >= 1; offset >>= 1) {
        LseAcc o;
        o.m = __shfl_xor_sync(0xFFFFFFFFu, cur.m, offset);
        o.d_hi = __shfl_xor_sync(0xFFFFFFFFu, cur.d_hi, offset);
        o.d_lo_bits = __shfl_xor_sync(0xFFFFFFFFu, cur.d_lo_bits, offset);
        cur = combine_lse(cur, o);
      }
      if (lane == 0) {
        const FinalLseScalar fl = finalize_lse(cur);
        s_final_lse = fl;
        p.out_sampled_lp[row_id] = compute_final_logprob(x_sampled, fl);
      }
    }

    // 2. Reduce S partial Top-K lists across 4 warps (all inputs pre-sorted descending).
    const int32_t top_k = p.top_k;
    const int32_t rev = 31 - lane;
    float tv = -INFINITY;
    uint32_t tidx = kSentinelIdx;
    for (int32_t s = wid; s < p.splits; s += kStage2TopKWarps) {
      const int64_t base = (row_slot_base + s) * top_k;
      const float cv = (rev < top_k) ? p.ws_top_v[base + rev] : -INFINITY;
      const uint32_t ci = (rev < top_k) ? p.ws_top_i[base + rev] : kSentinelIdx;
      warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
    }
    if (lane < top_k) {
      s_top_v[wid][lane] = tv;
      s_top_i[wid][lane] = tidx;
    }
    __syncthreads();
    if (wid < 2) {
      const float cv = (rev < top_k) ? s_top_v[wid + 2][rev] : -INFINITY;
      const uint32_t ci = (rev < top_k) ? s_top_i[wid + 2][rev] : kSentinelIdx;
      warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
      if (lane < top_k) {
        s_top_v[wid][lane] = tv;
        s_top_i[wid][lane] = tidx;
      }
    }
    __syncthreads();
    if (wid == 0) {
      const float cv = (rev < top_k) ? s_top_v[1][rev] : -INFINITY;
      const uint32_t ci = (rev < top_k) ? s_top_i[1][rev] : kSentinelIdx;
      warp_merge_presorted_asc_into_desc(tv, tidx, cv, ci, lane);
      if (lane < top_k) {
        const FinalLseScalar fl = s_final_lse;
        const int64_t out_off = static_cast<int64_t>(row_id) * top_k + lane;
        p.out_top_ids[out_off] = static_cast<int32_t>(tidx);
        p.out_top_lp[out_off] = compute_final_logprob(tv, fl);
      }
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// TVM-FFI Host Entrypoint
// ---------------------------------------------------------------------------

template <typename KernelFn>
inline void launch_pdl(
    KernelFn kernel,
    dim3 grid,
    int32_t block_threads,
    cudaStream_t stream,
    cudaLaunchAttribute& pdl_attr,
    const LogprobsParams& params) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(static_cast<uint32_t>(block_threads), 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel, params));
}

void RunComputeLogprobs(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView sampled_token_ids,
    tvm::ffi::TensorView out_sampled_logprobs,
    tvm::ffi::TensorView out_top_ids,
    tvm::ffi::TensorView out_top_logprobs,
    tvm::ffi::TensorView workspace,
    int32_t top_k) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;

  constexpr uint8_t kCode = kBf16 ? kDLBfloat : kDLFloat;
  constexpr uint8_t kBits = kBf16 ? 16 : 32;
  TVM_FFI_ICHECK(is_dtype(logits, kCode, kBits));
  TVM_FFI_ICHECK(is_dtype(workspace, kDLUInt, 8) && workspace.ndim() == 1 && workspace.IsContiguous());

  const int32_t ndim = logits.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(logits.stride(ndim - 1), 1);

  const int64_t B64 = logits.size(0);
  const int64_t Q64 = (ndim == 3) ? logits.size(1) : 1;
  const int64_t V64 = logits.size(ndim - 1);
  const int64_t in_s0 = logits.stride(0);
  const int64_t in_s1 = (ndim == 3) ? logits.stride(1) : 0;

  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(Q64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  const int64_t N64 = B64 * Q64;
  TVM_FFI_ICHECK_LE(N64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK(top_k >= 0 && top_k <= kMaxTopK && static_cast<int64_t>(top_k) <= V64);

  const bool sampled_is_i64 = is_dtype(sampled_token_ids, kDLInt, 64);
  TVM_FFI_ICHECK(sampled_is_i64 || is_dtype(sampled_token_ids, kDLInt, 32));
  TVM_FFI_ICHECK_EQ(sampled_token_ids.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(sampled_token_ids.device().device_id, dev_id);
  TVM_FFI_ICHECK(sampled_token_ids.IsContiguous() && sampled_token_ids.ndim() == ndim - 1);
  TVM_FFI_ICHECK_EQ(sampled_token_ids.size(0), B64);
  if (ndim == 3) TVM_FFI_ICHECK_EQ(sampled_token_ids.size(1), Q64);

  TVM_FFI_ICHECK(is_dtype(out_sampled_logprobs, kDLFloat, 32) && out_sampled_logprobs.IsContiguous() &&
                 out_sampled_logprobs.ndim() == ndim - 1);
  TVM_FFI_ICHECK_EQ(out_sampled_logprobs.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_sampled_logprobs.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_sampled_logprobs.size(0), B64);
  if (ndim == 3) TVM_FFI_ICHECK_EQ(out_sampled_logprobs.size(1), Q64);

  if (top_k > 0) {
    TVM_FFI_ICHECK(is_dtype(out_top_ids, kDLInt, 32) && out_top_ids.IsContiguous() &&
                   out_top_ids.ndim() == ndim);
    TVM_FFI_ICHECK(is_dtype(out_top_logprobs, kDLFloat, 32) && out_top_logprobs.IsContiguous() &&
                   out_top_logprobs.ndim() == ndim);
    TVM_FFI_ICHECK_EQ(out_top_ids.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(out_top_ids.device().device_id, dev_id);
    TVM_FFI_ICHECK_EQ(out_top_logprobs.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(out_top_logprobs.device().device_id, dev_id);
    TVM_FFI_ICHECK_EQ(out_top_ids.size(0), B64);
    TVM_FFI_ICHECK_EQ(out_top_logprobs.size(0), B64);
    if (ndim == 3) {
      TVM_FFI_ICHECK_EQ(out_top_ids.size(1), Q64);
      TVM_FFI_ICHECK_EQ(out_top_logprobs.size(1), Q64);
    }
    TVM_FFI_ICHECK_EQ(out_top_ids.size(ndim - 1), top_k);
    TVM_FFI_ICHECK_EQ(out_top_logprobs.size(ndim - 1), top_k);
  }

  if (N64 == 0) return;

  const int32_t Q = static_cast<int32_t>(Q64);
  const int32_t N = static_cast<int32_t>(N64);
  const int32_t V = static_cast<int32_t>(V64);
  const int32_t splits = choose_splits(N, V);

  LogprobsParams params{};
  params.logits = logits.data_ptr();
  params.sampled_ids = sampled_token_ids.data_ptr();
  params.out_sampled_lp = static_cast<float*>(out_sampled_logprobs.data_ptr());
  params.out_top_ids = (top_k > 0) ? static_cast<int32_t*>(out_top_ids.data_ptr()) : nullptr;
  params.out_top_lp = (top_k > 0) ? static_cast<float*>(out_top_logprobs.data_ptr()) : nullptr;
  params.in_s0 = in_s0;
  params.in_s1 = in_s1;
  params.Q = Q;
  params.V = V;
  params.splits = splits;
  params.top_k = top_k;
  params.sampled_is_i64 = sampled_is_i64 ? 1u : 0u;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  if (splits == 1) {
    const dim3 grid(static_cast<uint32_t>(N), 1u, 1u);
    if (top_k == 0) {
      launch_pdl(
          compute_logprobs_single_cta_kernel<false>, grid, kBlockThreads, stream, pdl_attr, params);
    } else {
      launch_pdl(
          compute_logprobs_single_cta_kernel<true>, grid, kBlockThreads, stream, pdl_attr, params);
    }
    return;
  }

  // Partition workspace (must match `compute_logprobs_workspace_bytes` in `compute_logprobs.py`).
  uint8_t* ws_base = static_cast<uint8_t*>(workspace.data_ptr());
  uint64_t off = 0ull;
  auto alloc_ws = [&](uint64_t bytes) -> void* {
    void* ptr = ws_base + off;
    off += align256_u64(bytes);
    return ptr;
  };
  const uint64_t ns_u64 = static_cast<uint64_t>(N) * static_cast<uint64_t>(splits);
  params.ws_lse = static_cast<SplitLse*>(alloc_ws(ns_u64 * sizeof(SplitLse)));
  if (top_k > 0) {
    const uint64_t nsk_u64 = ns_u64 * static_cast<uint64_t>(top_k);
    params.ws_top_v = static_cast<float*>(alloc_ws(nsk_u64 * sizeof(float)));
    params.ws_top_i = static_cast<uint32_t*>(alloc_ws(nsk_u64 * sizeof(uint32_t)));
  }
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), off);

  const dim3 grid_split(static_cast<uint32_t>(N), static_cast<uint32_t>(splits), 1u);
  const dim3 grid_row(static_cast<uint32_t>(N), 1u, 1u);
  if (top_k == 0) {
    launch_pdl(
        compute_logprobs_split_stage1_kernel<false>, grid_split, kBlockThreads, stream, pdl_attr, params);
    launch_pdl(
        compute_logprobs_split_stage2_kernel<false>, grid_row, kStage2NoTopKThreads, stream, pdl_attr, params);
  } else {
    launch_pdl(
        compute_logprobs_split_stage1_kernel<true>, grid_split, kBlockThreads, stream, pdl_attr, params);
    launch_pdl(
        compute_logprobs_split_stage2_kernel<true>, grid_row, kStage2TopKThreads, stream, pdl_attr, params);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunComputeLogprobs);
