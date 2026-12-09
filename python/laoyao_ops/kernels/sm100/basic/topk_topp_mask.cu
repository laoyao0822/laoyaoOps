// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `top_k_top_p_mask_logits`.
//
// Exact NaN-safe Top-K + Top-P logit masking without [N, V] sorting or probability
// materialization:
//   - Pass 1: 256-bit vectorized scan + 16-copy bank-conflict-free SMEM coarse histogram
//     (1-instruction `red.shared.add.u32`, zero `__match_any_sync` stalls) + hardware
//     vector max (`max.bf16x2` / `fmaxf`).
//   - Pass 2: Top-window fine histogram (`16` non-empty coarse buckets for BF16, `8` for FP32,
//     always pinning Top-K pivot bucket `c0_k` to slot 0) + zero-atomic FP64 register tail
//     accumulator (`reg_tail_exp`) + vector-max fast-skip for chunks below `c0_k`.
//   - Exact resolution: 100% bit-exact BF16 & FP32 thresholds (with automatic rare tail /
//     low-16-bit radix refinement inside the same CTA when needed).
//   - Pass 3: 256-bit vectorized load/store with whole-vector `-inf` fast path when
//     `vec_max < thresh_f32`.
//   - Single-CTA-per-row (512 threads, 1 launch) for N >= 128 or V < 8192; lock-free
//     PDL-chained Split-V for N < 128 and V >= 8192 to saturate all 148 B300 SMs.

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

#ifndef LAOYAO_TOPK_TOPP_BF16
#error "LAOYAO_TOPK_TOPP_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

namespace {

constexpr bool kBf16 = (LAOYAO_TOPK_TOPP_BF16 != 0);
constexpr int32_t kBlockThreads = 512;
constexpr int32_t kNumWarps = kBlockThreads / 32;  // 16
constexpr int32_t kHistCopies = 16;                // 256 * 16 * 4B = 16 KiB, zero bank conflicts
constexpr int32_t kSplitRowThreshold = 128;
constexpr int32_t kSplitMinV = 8192;
constexpr int32_t kFineSlots = kBf16 ? 16 : 8;

constexpr uint32_t kNegInfKey = kBf16 ? 0x007Fu : 0x007FFFFFu;
constexpr uint32_t kMinFiniteKey = kBf16 ? 0x0080u : 0x00800000u;
constexpr uint32_t kAllMaskedKey = kBf16 ? 0xFFFFu : 0xFFFFFFFFu;
constexpr int32_t kCoarseShift = kBf16 ? 8 : 24;

constexpr uint32_t kModeDone = 0u;
constexpr uint32_t kModeWriteOnly = 1u;
constexpr uint32_t kModeNeedPass2 = 2u;

constexpr uint8_t kSlotTailExp = 254u;
constexpr uint8_t kSlotSkip = 255u;

// ---------------------------------------------------------------------------
// Host / Device Utilities & Vectorized Memory / Max Helpers
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t align256_u64(uint64_t n) {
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

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_f32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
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

__device__ __forceinline__ float vec8_bf16_max_f32(const u32x8& vec) {
  const uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
  const uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
  const uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
  const uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
  return max_bf16x2_to_f32(max_bf16x2_u32(max_bf16x2_u32(m0, m1), max_bf16x2_u32(m2, m3)));
}

__device__ __forceinline__ float vec4_bf16_max_f32(const uint4& vec) {
  return max_bf16x2_to_f32(
      max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w)));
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

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ uint32_t block_max_u32(uint32_t val, uint32_t* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const uint32_t wm = warp_max_u32(val);
  if (lane == 0) smem_warp[wid] = wm;
  __syncthreads();
  if (wid == 0) {
    uint32_t cur = (lane < kNumWarps) ? smem_warp[lane] : 0u;
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
      if (other > cur) cur = other;
    }
    if (lane == 0) smem_warp[0] = cur;
  }
  __syncthreads();
  return smem_warp[0];
}

__device__ __forceinline__ float warp_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ double block_sum_f32_to_f64(float val, double* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const float ws = warp_sum_f32(val);
  if (lane == 0) smem_warp[wid] = static_cast<double>(ws);
  __syncthreads();
  if (wid == 0) {
    double cur = (lane < kNumWarps) ? smem_warp[lane] : 0.0;
#pragma unroll
    for (int offset = kNumWarps / 2; offset >= 1; offset >>= 1) {
      cur += __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
    }
    if (lane == 0) smem_warp[0] = cur;
  }
  __syncthreads();
  return smem_warp[0];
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
  uint32_t mode;            // kModeDone / kModeWriteOnly / kModeNeedPass2
  uint32_t max_key;
  uint32_t final_thresh;
  uint32_t c0_k;
  uint32_t rem_k;
  uint32_t num_fine_slots;
  uint32_t k_trunc;
  uint32_t p_active;
  uint32_t c_win_lo;        // lowest bucket covered by top-down fine window (>= c0_k)
  float lo_bound_f32;       // ordered_to_f32(c0_k << kCoarseShift) when k_trunc else -INFINITY
  float max_scaled;
  float inv_temp;
  float temp;
  float top_p_val;
  uint8_t do_scale;
  uint8_t use_inv;
  uint8_t _pad[2];
  uint8_t bucket_to_slot[256];
  uint8_t slot_to_bucket[16];
  uint8_t _reserved[512 - (9 * 4 + 5 * 4 + 4 + 256 + 16)];
};
static_assert(sizeof(RowState) == 512, "RowState must be exactly 512 bytes");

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
  RowState* ws_row_state;
  uint32_t* ws_fine_cnt;
  double* ws_tail_exp;      // [N] exact register-summed tail exp per row
  double* ws_fine_exp;      // FP32 only: [N, kFineSlots, 256]
  uint32_t* ws_fine_min;    // FP32 only: [N, kFineSlots, 256]
  uint32_t* ws_fine_max;    // FP32 only: [N, kFineSlots, 256]

  int32_t B;
  int32_t S;
  int32_t N;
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
  bool is_greedy;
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
  cfg.is_greedy = (p.has_temp != 0u) && !(cfg.temp > 0.0f);
  if (cfg.is_greedy) {
    cfg.k_active = false;
    cfg.p_active = false;
    cfg.do_scale = false;
    cfg.use_inv = true;
    cfg.k_val = 0;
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
// Fast Vectorized Slice Scanners (With Optional Vector-Max Skip) & Writers
// ---------------------------------------------------------------------------

template <bool kFilterLo, typename Fn>
__device__ __forceinline__ void scan_slice_ordered(
    const void* row_ptr, int32_t v_start, int32_t v_end, float lo_bound_f32, Fn&& fn) {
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
          const float vmax = vec8_bf16_max_f32(vec);
          if (!(vmax >= lo_bound_f32)) continue;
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
          const float vmax = vec4_bf16_max_f32(vec);
          if (!(vmax >= lo_bound_f32)) continue;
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
          const float vmax = vec8_f32_max_f32(vec);
          if (!(vmax >= lo_bound_f32)) continue;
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
          const float vmax = vec4_f32_max_f32(vec);
          if (!(vmax >= lo_bound_f32)) continue;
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

__device__ __forceinline__ uint32_t sanitize_f32_word(uint32_t word, bool& changed) {
  if (is_nan_f32_bits(word)) {
    changed = true;
    return 0xFF800000u;
  }
  return word;
}

__device__ __forceinline__ uint32_t mask_f32_word(
    uint32_t word, uint32_t thresh_key, bool& changed) {
  if (f32_bits_to_ordered(word) < thresh_key) {
    if (word != 0xFF800000u) changed = true;
    return 0xFF800000u;
  }
  return word;
}

template <bool kSanitizeOnly>
__device__ __forceinline__ void write_slice(
    const void* in_row,
    void* out_row,
    int32_t v_start,
    int32_t v_end,
    uint32_t thresh_key,
    bool in_place) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool all_masked = (!kSanitizeOnly) && (thresh_key == kAllMaskedKey);
  const float thresh_f32 = (!kSanitizeOnly && !all_masked) ? ordered_to_f32(thresh_key) : INFINITY;

  if constexpr (kBf16) {
    constexpr uint32_t kNegInfWord = 0xFF80FF80u;
    const u32x8 kAllNegInfVec{{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord,
                               kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord}};
    const uint4 kAllNegInf4{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord};
    const uint16_t* ip = static_cast<const uint16_t*>(in_row);
    uint16_t* op = static_cast<uint16_t*>(out_row);
    const uintptr_t ia = reinterpret_cast<uintptr_t>(ip + v_start);
    const uintptr_t oa = reinterpret_cast<uintptr_t>(op + v_start);
    int32_t vec_end = v_start;
    if (((ia | oa) & 31u) == 0u && (v_end - v_start) >= 16) {
      const int32_t n_vec = (v_end - v_start) / 16;
      vec_end = v_start + n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t off = v_start + vi * 16;
        if constexpr (!kSanitizeOnly) {
          if (all_masked) {
            store_u32x8(op + off, kAllNegInfVec);
            continue;
          }
        }
        u32x8 vec = load_u32x8_l2(ip + off);
        if constexpr (!kSanitizeOnly) {
          const float vmax = vec8_bf16_max_f32(vec);
          if (!(vmax >= thresh_f32)) {
            if (!in_place ||
                (vec.v[0] | vec.v[1] | vec.v[2] | vec.v[3] |
                 vec.v[4] | vec.v[5] | vec.v[6] | vec.v[7]) != kNegInfWord ||
                (vec.v[0] & vec.v[1] & vec.v[2] & vec.v[3] &
                 vec.v[4] & vec.v[5] & vec.v[6] & vec.v[7]) != kNegInfWord) {
              store_u32x8(op + off, kAllNegInfVec);
            }
            continue;
          }
        }
        bool changed = false;
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          if constexpr (kSanitizeOnly) {
            vec.v[w] = sanitize_bf16x2_word(vec.v[w], changed);
          } else {
            vec.v[w] = mask_bf16x2_word(vec.v[w], thresh_key, changed);
          }
        }
        if (!in_place || changed) {
          store_u32x8(op + off, vec);
        }
      }
    } else if (((ia | oa) & 15u) == 0u && (v_end - v_start) >= 8) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t off = v_start + vi * 8;
        if constexpr (!kSanitizeOnly) {
          if (all_masked) {
            store_u32x4(op + off, kAllNegInf4);
            continue;
          }
        }
        uint4 vec = load_u32x4_l2(ip + off);
        if constexpr (!kSanitizeOnly) {
          if (!(vec4_bf16_max_f32(vec) >= thresh_f32)) {
            store_u32x4(op + off, kAllNegInf4);
            continue;
          }
        }
        bool changed = false;
        if constexpr (kSanitizeOnly) {
          vec.x = sanitize_bf16x2_word(vec.x, changed);
          vec.y = sanitize_bf16x2_word(vec.y, changed);
          vec.z = sanitize_bf16x2_word(vec.z, changed);
          vec.w = sanitize_bf16x2_word(vec.w, changed);
        } else {
          vec.x = mask_bf16x2_word(vec.x, thresh_key, changed);
          vec.y = mask_bf16x2_word(vec.y, thresh_key, changed);
          vec.z = mask_bf16x2_word(vec.z, thresh_key, changed);
          vec.w = mask_bf16x2_word(vec.w, thresh_key, changed);
        }
        if (!in_place || changed) {
          store_u32x4(op + off, vec);
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      uint16_t raw = ip[i];
      bool changed = false;
      if constexpr (kSanitizeOnly) {
        if (is_nan_bf16_bits(raw)) { raw = 0xFF80u; changed = true; }
      } else {
        if (bf16_bits_to_ordered(raw) < thresh_key) {
          if (raw != 0xFF80u) changed = true;
          raw = 0xFF80u;
        }
      }
      if (!in_place || changed) {
        op[i] = raw;
      }
    }
  } else {
    constexpr uint32_t kNegInfWord = 0xFF800000u;
    const u32x8 kAllNegInfVec{{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord,
                               kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord}};
    const uint4 kAllNegInf4{kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord};
    const uint32_t* ip = static_cast<const uint32_t*>(in_row);
    uint32_t* op = static_cast<uint32_t*>(out_row);
    const uintptr_t ia = reinterpret_cast<uintptr_t>(ip + v_start);
    const uintptr_t oa = reinterpret_cast<uintptr_t>(op + v_start);
    int32_t vec_end = v_start;
    if (((ia | oa) & 31u) == 0u && (v_end - v_start) >= 8) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t off = v_start + vi * 8;
        if constexpr (!kSanitizeOnly) {
          if (all_masked) {
            store_u32x8(op + off, kAllNegInfVec);
            continue;
          }
        }
        u32x8 vec = load_u32x8_l2(ip + off);
        if constexpr (!kSanitizeOnly) {
          if (!(vec8_f32_max_f32(vec) >= thresh_f32)) {
            if (!in_place ||
                (vec.v[0] | vec.v[1] | vec.v[2] | vec.v[3] |
                 vec.v[4] | vec.v[5] | vec.v[6] | vec.v[7]) != kNegInfWord ||
                (vec.v[0] & vec.v[1] & vec.v[2] & vec.v[3] &
                 vec.v[4] & vec.v[5] & vec.v[6] & vec.v[7]) != kNegInfWord) {
              store_u32x8(op + off, kAllNegInfVec);
            }
            continue;
          }
        }
        bool changed = false;
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          if constexpr (kSanitizeOnly) {
            vec.v[w] = sanitize_f32_word(vec.v[w], changed);
          } else {
            vec.v[w] = mask_f32_word(vec.v[w], thresh_key, changed);
          }
        }
        if (!in_place || changed) {
          store_u32x8(op + off, vec);
        }
      }
    } else if (((ia | oa) & 15u) == 0u && (v_end - v_start) >= 4) {
      const int32_t n_vec = (v_end - v_start) / 4;
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const int32_t off = v_start + vi * 4;
        if constexpr (!kSanitizeOnly) {
          if (all_masked) {
            store_u32x4(op + off, kAllNegInf4);
            continue;
          }
        }
        uint4 vec = load_u32x4_l2(ip + off);
        if constexpr (!kSanitizeOnly) {
          if (!(vec4_f32_max_f32(vec) >= thresh_f32)) {
            store_u32x4(op + off, kAllNegInf4);
            continue;
          }
        }
        bool changed = false;
        if constexpr (kSanitizeOnly) {
          vec.x = sanitize_f32_word(vec.x, changed);
          vec.y = sanitize_f32_word(vec.y, changed);
          vec.z = sanitize_f32_word(vec.z, changed);
          vec.w = sanitize_f32_word(vec.w, changed);
        } else {
          vec.x = mask_f32_word(vec.x, thresh_key, changed);
          vec.y = mask_f32_word(vec.y, thresh_key, changed);
          vec.z = mask_f32_word(vec.z, thresh_key, changed);
          vec.w = mask_f32_word(vec.w, thresh_key, changed);
        }
        if (!in_place || changed) {
          store_u32x4(op + off, vec);
        }
      }
    }
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      uint32_t raw = ip[i];
      bool changed = false;
      if constexpr (kSanitizeOnly) {
        if (is_nan_f32_bits(raw)) { raw = 0xFF800000u; changed = true; }
      } else {
        if (f32_bits_to_ordered(raw) < thresh_key) {
          if (raw != 0xFF800000u) changed = true;
          raw = 0xFF800000u;
        }
      }
      if (!in_place || changed) {
        op[i] = raw;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pass 1: Bank-Conflict-Free 16-Copy SMEM Coarse Histogram + Max Key
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t build_coarse_hist_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    uint32_t hist_16[256][kHistCopies],
    uint32_t coarse_out[256],
    uint32_t smem_warp_u32[kNumWarps]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t copy_id = tid & (kHistCopies - 1);

  // Zero 256 * 16 = 4096 uint32 entries across 512 threads (8 stores/thread).
  uint32_t* flat = &hist_16[0][0];
#pragma unroll
  for (int32_t i = tid; i < 256 * kHistCopies; i += kBlockThreads) {
    flat[i] = 0u;
  }
  __syncthreads();

  uint32_t local_max = kNegInfKey;

  if constexpr (kBf16) {
    const uint16_t* p = static_cast<const uint16_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    uint32_t max_bf16x2 = 0xFF80FF80u;  // (-inf, -inf)
    auto accum_bf16_raw = [&](uint16_t raw) {
      const uint32_t key = bf16_bits_to_ordered(raw);
      if (key > kNegInfKey) {
        atomicAdd(&hist_16[key >> 8][copy_id], 1u);
      }
    };
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 16) {
      const int32_t n_vec = (v_end - v_start) / 16;
      vec_end = v_start + n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 16);
        uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
        uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
        uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
        uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
        max_bf16x2 = max_bf16x2_u32(max_bf16x2, max_bf16x2_u32(max_bf16x2_u32(m0, m1), max_bf16x2_u32(m2, m3)));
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
        max_bf16x2 = max_bf16x2_u32(
            max_bf16x2, max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w)));
        accum_bf16_raw(static_cast<uint16_t>(vec.x & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(vec.x >> 16));
        accum_bf16_raw(static_cast<uint16_t>(vec.y & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(vec.y >> 16));
        accum_bf16_raw(static_cast<uint16_t>(vec.z & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(vec.z >> 16));
        accum_bf16_raw(static_cast<uint16_t>(vec.w & 0xFFFFu));
        accum_bf16_raw(static_cast<uint16_t>(vec.w >> 16));
      }
    }
    const uint32_t k_lo = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 & 0xFFFFu));
    const uint32_t k_hi = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 >> 16));
    local_max = (k_lo > k_hi) ? k_lo : k_hi;
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      const uint32_t key = bf16_bits_to_ordered(p[i]);
      if (key > kNegInfKey) {
        if (key > local_max) local_max = key;
        atomicAdd(&hist_16[key >> 8][copy_id], 1u);
      }
    }
  } else {
    const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p + v_start);
    int32_t vec_end = v_start;
    float fmax_local = -INFINITY;
    auto accum_f32_raw = [&](uint32_t raw) {
      const uint32_t key = f32_bits_to_ordered(raw);
      if (key > kNegInfKey) {
        atomicAdd(&hist_16[key >> 24][copy_id], 1u);
      }
    };
    if ((base_addr & 31u) == 0u && (v_end - v_start) >= 8) {
      const int32_t n_vec = (v_end - v_start) / 8;
      vec_end = v_start + n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + v_start + vi * 8);
        fmax_local = fmaxf(fmax_local, vec8_f32_max_f32(vec));
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          accum_f32_raw(vec.v[w]);
        }
      }
    } else if ((base_addr & 15u) == 0u && (v_end - v_start) >= 4) {
      const int32_t n_vec = (v_end - v_start) / 4;
      vec_end = v_start + n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + v_start + vi * 4);
        fmax_local = fmaxf(fmax_local, vec4_f32_max_f32(vec));
        accum_f32_raw(vec.x);
        accum_f32_raw(vec.y);
        accum_f32_raw(vec.z);
        accum_f32_raw(vec.w);
      }
    }
    local_max = f32_bits_to_ordered(__float_as_uint(fmax_local));
    for (int32_t i = vec_end + tid; i < v_end; i += kBlockThreads) {
      const uint32_t key = f32_bits_to_ordered(p[i]);
      if (key > kNegInfKey) {
        if (key > local_max) local_max = key;
        atomicAdd(&hist_16[key >> 24][copy_id], 1u);
      }
    }
  }
  __syncthreads();

  if (tid < 256) {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t c = 0; c < kHistCopies; ++c) {
      sum += hist_16[tid][c];
    }
    coarse_out[tid] = sum;
  }
  const uint32_t cta_max = block_max_u32(local_max, smem_warp_u32);
  __syncthreads();
  return cta_max;
}

// ---------------------------------------------------------------------------
// Pass 1b: Analyze Coarse Histogram & Assign Top-Down Fine Window (512 th)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void analyze_coarse_to_state(
    const uint32_t coarse_cnt[256],
    uint32_t max_key,
    const RowConfig& cfg,
    RowState& st) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (tid == 0) {
    const uint32_t c_max = max_key >> kCoarseShift;
    const float max_scaled = (max_key > kNegInfKey)
        ? scale_logit(ordered_to_f32(max_key), cfg.do_scale, cfg.use_inv, cfg.inv_temp, cfg.temp)
        : -INFINITY;

    st.max_key = max_key;
    st.max_scaled = max_scaled;
    st.inv_temp = cfg.inv_temp;
    st.temp = cfg.temp;
    st.top_p_val = cfg.p_val;
    st.do_scale = cfg.do_scale ? 1u : 0u;
    st.use_inv = cfg.use_inv ? 1u : 0u;
    st.p_active = cfg.p_active ? 1u : 0u;
    st.c0_k = 0u;
    st.rem_k = 0u;
    st.k_trunc = 0u;
    st.num_fine_slots = 0u;
    st.c_win_lo = 0u;
    st.lo_bound_f32 = -INFINITY;
    st.final_thresh = kMinFiniteKey;

    uint32_t total_finite = 0u;
    for (int32_t c = static_cast<int32_t>(c_max); c >= 0; --c) {
      total_finite += coarse_cnt[c];
    }

    if (total_finite == 0u) {
      st.mode = kModeWriteOnly;
      st.final_thresh = kAllMaskedKey;
    } else if (cfg.p_active && cfg.p_val <= 0.0f) {
      st.mode = kModeWriteOnly;
      st.final_thresh = max_key;
    } else {
      const bool k_trunc = cfg.k_active && (total_finite > static_cast<uint32_t>(cfg.k_val));
      st.k_trunc = k_trunc ? 1u : 0u;

      uint32_t c0_k = 0u;
      uint32_t rem_k = 0u;
      if (k_trunc) {
        const uint32_t target_k = static_cast<uint32_t>(cfg.k_val);
        uint32_t suffix = 0u;
        for (int32_t c = static_cast<int32_t>(c_max); c >= 0; --c) {
          const uint32_t cnt = coarse_cnt[c];
          if (suffix + cnt >= target_k) {
            c0_k = static_cast<uint32_t>(c);
            rem_k = target_k - suffix;
            break;
          }
          suffix += cnt;
        }
        st.c0_k = c0_k;
        st.rem_k = rem_k;
        uint32_t k_lo = c0_k << kCoarseShift;
        if (k_lo < kMinFiniteKey) k_lo = kMinFiniteKey;
        st.lo_bound_f32 = ordered_to_f32(k_lo);
      }

      if (!k_trunc && !cfg.p_active) {
        st.mode = kModeWriteOnly;
        st.final_thresh = kMinFiniteKey;
      } else {
        st.mode = kModeNeedPass2;
        for (int32_t c = 0; c < 256; ++c) {
          st.bucket_to_slot[c] = kSlotSkip;
        }
        uint32_t num_slots = 0u;
        if (k_trunc) {
          st.bucket_to_slot[c0_k] = 0u;
          st.slot_to_bucket[0] = static_cast<uint8_t>(c0_k);
          num_slots = 1u;
        }

        if (cfg.p_active) {
          // Assign remaining fine slots top-down from c_max down to c0_k:
          // guarantees contiguous top window [c_win_lo .. c_max] with 100% fine coverage
          // and zero-atomic register tail accumulation for (c0_k .. c_win_lo).
          uint32_t c_win_lo = c_max;
          int32_t c = static_cast<int32_t>(c_max);
          for (; c >= static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] == 0u) continue;
            if (st.bucket_to_slot[c] != kSlotSkip) {
              // Reached c0_k (already in slot 0): entire surviving range is fine-covered!
              c_win_lo = static_cast<uint32_t>(c);
              continue;
            }
            if (num_slots < static_cast<uint32_t>(kFineSlots)) {
              st.bucket_to_slot[c] = static_cast<uint8_t>(num_slots);
              st.slot_to_bucket[num_slots] = static_cast<uint8_t>(c);
              num_slots++;
              c_win_lo = static_cast<uint32_t>(c);
            } else {
              break;
            }
          }
          // Remaining non-empty buckets strictly in (c0_k .. c_win_lo) go to zero-atomic reg_tail_exp.
          for (; c > static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] > 0u) {
              st.bucket_to_slot[c] = kSlotTailExp;
            }
          }
          // If !k_trunc and c == 0 is non-empty and still unassigned, include it in tail.
          if (!k_trunc && c == 0 && coarse_cnt[0] > 0u && st.bucket_to_slot[0] == kSlotSkip) {
            st.bucket_to_slot[0] = kSlotTailExp;
          }
          st.c_win_lo = c_win_lo;
        } else {
          st.c_win_lo = c0_k;
        }
        st.num_fine_slots = num_slots;
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Pass 2: Fine Histograms + Zero-Atomic Register Tail Exp Over Slice
// ---------------------------------------------------------------------------

__device__ __forceinline__ double build_pass2_bf16_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    uint32_t fine_cnt[kFineSlots][256],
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
  float reg_tail_exp = 0.0f;

  auto process = [&](uint32_t key) {
    if (key > kNegInfKey) {
      const uint8_t slot = st.bucket_to_slot[key >> 8];
      if (slot < kFineSlots) {
        atomicAdd(&fine_cnt[slot][key & 0xFFu], 1u);
      } else if (slot == kSlotTailExp) {
        reg_tail_exp += exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
  };

  if (st.k_trunc != 0u) {
    scan_slice_ordered<true>(row_ptr, v_start, v_end, st.lo_bound_f32, process);
  } else {
    scan_slice_ordered<false>(row_ptr, v_start, v_end, -INFINITY, process);
  }
  __syncthreads();

  return (st.p_active != 0u) ? block_sum_f32_to_f64(reg_tail_exp, smem_warp_f64) : 0.0;
}

__device__ __forceinline__ double build_pass2_fp32_slice(
    const void* row_ptr,
    int32_t v_start,
    int32_t v_end,
    const RowState& st,
    uint32_t fine_cnt[kFineSlots][256],
    float fine_exp[kFineSlots][256],
    uint32_t fine_min[kFineSlots][256],
    uint32_t fine_max[kFineSlots][256],
    double smem_warp_f64[kNumWarps]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t num_slots = st.num_fine_slots;
  const bool need_exp = (st.p_active != 0u);

  if (tid < 256) {
    for (uint32_t s = 0u; s < num_slots; ++s) {
      fine_cnt[s][tid] = 0u;
      fine_min[s][tid] = 0xFFFFFFFFu;
      fine_max[s][tid] = 0u;
      if (need_exp) fine_exp[s][tid] = 0.0f;
    }
  }
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  float reg_tail_exp = 0.0f;

  auto process = [&](uint32_t key) {
    if (key > kNegInfKey) {
      const uint8_t slot = st.bucket_to_slot[key >> 24];
      if (slot < kFineSlots) {
        const uint32_t c1 = (key >> 16) & 0xFFu;
        atomicAdd(&fine_cnt[slot][c1], 1u);
        atomicMin(&fine_min[slot][c1], key);
        atomicMax(&fine_max[slot][c1], key);
        if (need_exp) {
          const float w = exp_weight_f32(
              ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
          if (w > 0.0f) {
            atomicAdd(&fine_exp[slot][c1], w);
          }
        }
      } else if (slot == kSlotTailExp) {
        reg_tail_exp += exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
  };

  if (st.k_trunc != 0u) {
    scan_slice_ordered<true>(row_ptr, v_start, v_end, st.lo_bound_f32, process);
  } else {
    scan_slice_ordered<false>(row_ptr, v_start, v_end, -INFINITY, process);
  }
  __syncthreads();

  return need_exp ? block_sum_f32_to_f64(reg_tail_exp, smem_warp_f64) : 0.0;
}

// ---------------------------------------------------------------------------
// Exact Threshold Resolution (Pass 2b + Rare Tail / Low-16 Refinement)
// ---------------------------------------------------------------------------

// Rare helper: scan coarse buckets strictly below c_win_lo (and > c0_k if k_trunc)
// to locate c_p when target_mass falls into tail_exp.
__device__ __forceinline__ void find_tail_coarse_bucket(
    const void* row_ptr,
    int32_t V,
    uint32_t t_k_key,
    double rem_mass_in_tail,
    const RowState& st,
    float tmp_exp_f32[256],
    uint32_t& out_cp,
    double& out_cum_before_cp_in_tail) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 256) tmp_exp_f32[tid] = 0.0f;
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  const uint32_t c_win_lo = st.c_win_lo;

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key) {
      const uint32_t c = key >> kCoarseShift;
      if (c < c_win_lo && st.bucket_to_slot[c] == kSlotTailExp) {
        const float w = exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp_f32[c], w);
      }
    }
  });
  __syncthreads();

  __shared__ uint32_t s_cp;
  __shared__ double s_acc;
  if (tid == 0) {
    double acc = 0.0;
    int32_t chosen = -1;
    int32_t last_nz = -1;
    double acc_before_last = 0.0;
    const int32_t c_lo_bound = (st.k_trunc != 0u) ? (static_cast<int32_t>(st.c0_k) + 1) : 0;
    for (int32_t c = static_cast<int32_t>(c_win_lo) - 1; c >= c_lo_bound; --c) {
      const double ce = static_cast<double>(tmp_exp_f32[c]);
      if (ce > 0.0) {
        acc_before_last = acc;
        last_nz = c;
        if (acc + ce >= rem_mass_in_tail) {
          chosen = c;
          break;
        }
        acc += ce;
      }
    }
    if (chosen < 0) {
      chosen = (last_nz >= 0) ? last_nz : c_lo_bound;
      acc = acc_before_last;
    }
    s_cp = static_cast<uint32_t>(chosen);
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
    const uint32_t* fine_cnt_base,  // [num_slots, 256]
    double tail_exp,
    double coarse_exp[256],
    uint32_t smem_tmp_cnt[256],
    double smem_tmp_w[256],
    float smem_tmp_f32[256]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_tk_key;
  __shared__ uint32_t s_branch;     // 0=done, 1=in-fine-slots, 2=in-tail
  __shared__ uint32_t s_cp;
  __shared__ uint32_t s_final_thresh;
  __shared__ double s_target_mass;
  __shared__ double s_cum_above_cp;
  __shared__ double s_sum_top;

  // Step A: Exact Top-K threshold
  if (tid == 0) {
    if (st.k_trunc != 0u) {
      const uint32_t* cnt0 = fine_cnt_base;  // slot 0 == c0_k
      uint32_t suffix = 0u;
      uint32_t fk = 0u;
      for (int32_t f = 255; f >= 0; --f) {
        suffix += cnt0[f];
        if (suffix >= st.rem_k) {
          fk = static_cast<uint32_t>(f);
          break;
        }
      }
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

  // Step B: Exact coarse_exp for all fine slots IN PARALLEL (1 warp per fine slot!).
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
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
    }
    if (lane == 0u) coarse_exp[c] = local_sum;
  }
  __syncthreads();

  // Determine exact coarse bucket c_p using 3-zone partition:
  //   Zone 1: [c_win_lo .. c_max]  (100% in fine_slots)
  //   Zone 2: (c0_k .. c_win_lo)   (total mass == tail_exp)
  //   Zone 3: c0_k (if k_trunc && c0_k < c_win_lo, in slot 0)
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
        double acc = 0.0;
        int32_t chosen = -1;
        int32_t last_nz = -1;
        double acc_before_last = 0.0;
        for (int32_t c = static_cast<int32_t>(c_max); c >= static_cast<int32_t>(c_win_lo); --c) {
          const double ce = coarse_exp[c];
          if (ce > 0.0) {
            acc_before_last = acc;
            last_nz = c;
            if (acc + ce >= target_mass) {
              chosen = c;
              break;
            }
            acc += ce;
          }
        }
        if (chosen < 0) {
          chosen = (last_nz >= 0) ? last_nz : static_cast<int32_t>(c_max);
          acc = acc_before_last;
        }
        s_branch = 1u;
        s_cp = static_cast<uint32_t>(chosen);
        s_cum_above_cp = acc;
      } else if (sum_top + tail_exp >= target_mass || !(c0k_mass > 0.0)) {
        s_branch = 2u;  // rare tail lookup
      } else {
        // Zone 3: c0_k (already in slot 0!)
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
    find_tail_coarse_bucket(
        row_ptr, V, t_k_key, s_target_mass - s_sum_top, st, smem_tmp_f32, c_p, tail_acc);
    cum_above_cp = s_sum_top + tail_acc;
  }

  // Locate fine histogram for c_p (hit in fine_cnt_base for Zones 1 & 3; 1-pass scan for Zone 2)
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
    const double target_mass = s_target_mass;
    double acc = cum_above_cp;
    int32_t chosen_f = -1;
    int32_t last_nz_f = -1;
    for (int32_t f = 255; f >= 0; --f) {
      const double wf = smem_tmp_w[f];
      if (wf > 0.0) {
        last_nz_f = f;
        acc += wf;
        if (acc >= target_mass) {
          chosen_f = f;
          break;
        }
      }
    }
    if (chosen_f < 0) chosen_f = (last_nz_f >= 0) ? last_nz_f : 255;
    const uint32_t t_p_key = (c_p << 8) | static_cast<uint32_t>(chosen_f);
    s_final_thresh = (t_k_key > t_p_key) ? t_k_key : t_p_key;
  }
  __syncthreads();
  return s_final_thresh;
}

// FP32 exact low-16-bit refinement for Top-K (native float SMEM atomics, zero f64 CAS).
[[maybe_unused]] __device__ __forceinline__ void refine_fp32_low16_topk(
    const void* row_ptr,
    int32_t V,
    uint32_t prefix16,
    uint32_t rem_k,
    bool need_exp,
    const RowState& st,
    uint32_t tmp_cnt[256],
    float tmp_exp[256],
    uint32_t tmp_min[256],
    uint32_t tmp_max[256],
    uint32_t& out_tk_key,
    double& out_kept_exp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  __shared__ uint32_t s_c2;
  __shared__ uint32_t s_rem3;
  __shared__ uint32_t s_done;
  __shared__ uint32_t s_tk;
  __shared__ double s_kept;

  if (tid < 256) {
    tmp_cnt[tid] = 0u;
    tmp_min[tid] = 0xFFFFFFFFu;
    tmp_max[tid] = 0u;
    if (need_exp) tmp_exp[tid] = 0.0f;
  }
  __syncthreads();

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if ((key & 0xFFFF0000u) == prefix16) {
      const uint32_t c2 = (key >> 8) & 0xFFu;
      atomicAdd(&tmp_cnt[c2], 1u);
      atomicMin(&tmp_min[c2], key);
      atomicMax(&tmp_max[c2], key);
      if (need_exp) {
        const float w = exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp[c2], w);
      }
    }
  });
  __syncthreads();

  if (tid == 0) {
    uint32_t suffix = 0u;
    double kept = 0.0;
    uint32_t c2_k = 0u;
    uint32_t rem3 = 0u;
    for (int32_t b = 255; b >= 0; --b) {
      const uint32_t cnt = tmp_cnt[b];
      if (suffix + cnt >= rem_k) {
        c2_k = static_cast<uint32_t>(b);
        rem3 = rem_k - suffix;
        break;
      }
      suffix += cnt;
      if (need_exp) kept += static_cast<double>(tmp_exp[b]);
    }
    s_c2 = c2_k;
    s_rem3 = rem3;
    if (tmp_cnt[c2_k] == 1u || tmp_min[c2_k] == tmp_max[c2_k] || rem3 == tmp_cnt[c2_k]) {
      s_done = 1u;
      s_tk = tmp_min[c2_k];
      s_kept = need_exp ? (kept + static_cast<double>(tmp_exp[c2_k])) : 0.0;
    } else {
      s_done = 0u;
      s_kept = kept;
    }
  }
  __syncthreads();

  if (s_done != 0u) {
    out_tk_key = s_tk;
    out_kept_exp = s_kept;
    return;
  }

  const uint32_t prefix24 = prefix16 | (s_c2 << 8);
  if (tid < 256) {
    tmp_cnt[tid] = 0u;
    if (need_exp) tmp_exp[tid] = 0.0f;
  }
  __syncthreads();

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if ((key & 0xFFFFFF00u) == prefix24) {
      const uint32_t c3 = key & 0xFFu;
      atomicAdd(&tmp_cnt[c3], 1u);
      if (need_exp) {
        const float w = exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp[c3], w);
      }
    }
  });
  __syncthreads();

  if (tid == 0) {
    uint32_t suffix = 0u;
    double kept = s_kept;
    uint32_t c3_k = 0u;
    const uint32_t rem3 = s_rem3;
    for (int32_t b = 255; b >= 0; --b) {
      const uint32_t cnt = tmp_cnt[b];
      if (need_exp) kept += static_cast<double>(tmp_exp[b]);
      suffix += cnt;
      if (suffix >= rem3) {
        c3_k = static_cast<uint32_t>(b);
        break;
      }
    }
    s_tk = prefix24 | c3_k;
    s_kept = kept;
  }
  __syncthreads();
  out_tk_key = s_tk;
  out_kept_exp = s_kept;
}

// FP32 exact low-16-bit refinement for Top-P (filtering key >= t_k_key).
[[maybe_unused]] __device__ __forceinline__ uint32_t refine_fp32_low16_topp(
    const void* row_ptr,
    int32_t V,
    uint32_t prefix16,
    uint32_t t_k_key,
    double rem_mass,
    const RowState& st,
    uint32_t tmp_cnt[256],
    float tmp_exp[256],
    uint32_t tmp_min[256],
    uint32_t tmp_max[256]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  __shared__ uint32_t s_c2;
  __shared__ uint32_t s_done;
  __shared__ uint32_t s_tp;
  __shared__ double s_rem3;

  if (tid < 256) {
    tmp_cnt[tid] = 0u;
    tmp_exp[tid] = 0.0f;
    tmp_min[tid] = 0xFFFFFFFFu;
    tmp_max[tid] = 0u;
  }
  __syncthreads();

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key && (key & 0xFFFF0000u) == prefix16) {
      const uint32_t c2 = (key >> 8) & 0xFFu;
      atomicAdd(&tmp_cnt[c2], 1u);
      atomicMin(&tmp_min[c2], key);
      atomicMax(&tmp_max[c2], key);
      const float w = exp_weight_f32(
          ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      if (w > 0.0f) atomicAdd(&tmp_exp[c2], w);
    }
  });
  __syncthreads();

  if (tid == 0) {
    double acc = 0.0;
    int32_t chosen = -1;
    int32_t last_nz = -1;
    double acc_before_last = 0.0;
    for (int32_t b = 255; b >= 0; --b) {
      const double we = static_cast<double>(tmp_exp[b]);
      if (we > 0.0) {
        acc_before_last = acc;
        last_nz = b;
        if (acc + we >= rem_mass) {
          chosen = b;
          break;
        }
        acc += we;
      }
    }
    if (chosen < 0) {
      chosen = (last_nz >= 0) ? last_nz : 255;
      acc = acc_before_last;
    }
    const uint32_t c2_p = static_cast<uint32_t>(chosen);
    s_c2 = c2_p;
    s_rem3 = rem_mass - acc;
    if (tmp_cnt[c2_p] == 1u || tmp_min[c2_p] == tmp_max[c2_p]) {
      s_done = 1u;
      s_tp = (tmp_cnt[c2_p] > 0u) ? tmp_min[c2_p] : t_k_key;
    } else {
      s_done = 0u;
    }
  }
  __syncthreads();

  if (s_done != 0u) return s_tp;

  const uint32_t prefix24 = prefix16 | (s_c2 << 8);
  if (tid < 256) tmp_exp[tid] = 0.0f;
  __syncthreads();

  scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key && (key & 0xFFFFFF00u) == prefix24) {
      const uint32_t c3 = key & 0xFFu;
      const float w = exp_weight_f32(
          ordered_to_f32(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      if (w > 0.0f) atomicAdd(&tmp_exp[c3], w);
    }
  });
  __syncthreads();

  if (tid == 0) {
    const double rem3 = s_rem3;
    double acc = 0.0;
    int32_t chosen = -1;
    int32_t last_nz = -1;
    for (int32_t b = 255; b >= 0; --b) {
      const double we = static_cast<double>(tmp_exp[b]);
      if (we > 0.0) {
        last_nz = b;
        acc += we;
        if (acc >= rem3) {
          chosen = b;
          break;
        }
      }
    }
    if (chosen < 0) chosen = (last_nz >= 0) ? last_nz : 255;
    s_tp = prefix24 | static_cast<uint32_t>(chosen);
  }
  __syncthreads();
  return s_tp;
}

template <typename FineExpT>
__device__ __forceinline__ uint32_t resolve_fp32_threshold(
    const void* row_ptr,
    int32_t V,
    const RowState& st,
    const uint32_t* fine_cnt_base,  // [num_slots, 256]
    FineExpT* fine_exp_base,        // [num_slots, 256] (float in SMEM or double in global)
    const uint32_t* fine_min_base,  // [num_slots, 256]
    const uint32_t* fine_max_base,  // [num_slots, 256]
    double tail_exp,
    double coarse_exp[256],
    uint32_t tmp_cnt[256],
    float tmp_exp[256],
    uint32_t tmp_min[256],
    uint32_t tmp_max[256]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  __shared__ uint32_t s_c1_k;
  __shared__ uint32_t s_rem_k2;
  __shared__ uint32_t s_split_c1k;
  __shared__ uint32_t s_tk_key;
  __shared__ uint32_t s_branch;
  __shared__ uint32_t s_c0_p;
  __shared__ uint32_t s_c1_p;
  __shared__ uint32_t s_tp_fast;
  __shared__ uint32_t s_final_thresh;
  __shared__ double s_target_mass;
  __shared__ double s_cum_above_c0p;
  __shared__ double s_sum_top;
  __shared__ double s_rem_mass2;
  __shared__ double s_kept_c1k;

  // Step A: Exact Top-K threshold
  if (tid == 0) {
    s_split_c1k = 0u;
    s_c1_k = 0u;
    s_rem_k2 = 0u;
    s_kept_c1k = 0.0;
    if (st.k_trunc != 0u) {
      const uint32_t* cnt0 = fine_cnt_base;
      const uint32_t* min0 = fine_min_base;
      const uint32_t* max0 = fine_max_base;
      uint32_t suffix = 0u;
      uint32_t c1_k = 0u;
      uint32_t rem2 = 0u;
      for (int32_t c1 = 255; c1 >= 0; --c1) {
        const uint32_t cnt = cnt0[c1];
        if (suffix + cnt >= st.rem_k) {
          c1_k = static_cast<uint32_t>(c1);
          rem2 = st.rem_k - suffix;
          break;
        }
        suffix += cnt;
      }
      s_c1_k = c1_k;
      s_rem_k2 = rem2;
      if (cnt0[c1_k] == 1u || min0[c1_k] == max0[c1_k] || rem2 == cnt0[c1_k]) {
        s_tk_key = min0[c1_k];
      } else {
        s_split_c1k = 1u;
      }
    } else {
      s_tk_key = kMinFiniteKey;
    }
  }
  __syncthreads();

  if (s_split_c1k != 0u) {
    uint32_t tk_refined = kMinFiniteKey;
    double kept_exp = 0.0;
    refine_fp32_low16_topk(
        row_ptr, V, (st.c0_k << 24) | (s_c1_k << 16), s_rem_k2,
        st.p_active != 0u, st, tmp_cnt, tmp_exp, tmp_min, tmp_max,
        tk_refined, kept_exp);
    if (tid == 0) {
      s_tk_key = tk_refined;
      s_kept_c1k = kept_exp;
    }
    __syncthreads();
  }

  const uint32_t t_k_key = s_tk_key;
  if (st.p_active == 0u) return t_k_key;

  // Step B: Sum exact post-top-k coarse_exp for all fine slots IN PARALLEL (1 warp per slot!).
  if (tid < 256) coarse_exp[tid] = 0.0;
  __syncthreads();

  const uint32_t num_slots = st.num_fine_slots;
  const uint32_t c1_k_val = s_c1_k;
  const bool split_c1k = (s_split_c1k != 0u);
  const uint32_t wid = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);

  if (wid < num_slots) {
    const uint32_t c0 = static_cast<uint32_t>(st.slot_to_bucket[wid]);
    const uint32_t c1_min = (st.k_trunc != 0u && c0 == st.c0_k) ? c1_k_val : 0u;
    const FineExpT* exp_slot = fine_exp_base + static_cast<size_t>(wid) * 256u;
    double local_sum = 0.0;
#pragma unroll
    for (uint32_t c1 = lane; c1 < 256u; c1 += 32u) {
      if (c1 >= c1_min) {
        if (split_c1k && wid == 0u && c1 == c1_k_val) {
          local_sum += s_kept_c1k;
        } else {
          local_sum += static_cast<double>(exp_slot[c1]);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
    }
    if (lane == 0u) coarse_exp[c0] = local_sum;
  }
  __syncthreads();

  // 3-zone partition for c0_p
  if (tid == 0) {
    const uint32_t c_max = st.max_key >> 24;
    const uint32_t c_win_lo = st.c_win_lo;
    double sum_top = 0.0;
    for (int32_t c0 = static_cast<int32_t>(c_max); c0 >= static_cast<int32_t>(c_win_lo); --c0) {
      sum_top += coarse_exp[c0];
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
        double acc = 0.0;
        int32_t chosen = -1;
        int32_t last_nz = -1;
        double acc_before_last = 0.0;
        for (int32_t c0 = static_cast<int32_t>(c_max); c0 >= static_cast<int32_t>(c_win_lo); --c0) {
          const double ce = coarse_exp[c0];
          if (ce > 0.0) {
            acc_before_last = acc;
            last_nz = c0;
            if (acc + ce >= target_mass) {
              chosen = c0;
              break;
            }
            acc += ce;
          }
        }
        if (chosen < 0) {
          chosen = (last_nz >= 0) ? last_nz : static_cast<int32_t>(c_max);
          acc = acc_before_last;
        }
        s_branch = 1u;
        s_c0_p = static_cast<uint32_t>(chosen);
        s_cum_above_c0p = acc;
      } else if (sum_top + tail_exp >= target_mass || !(c0k_mass > 0.0)) {
        s_branch = 2u;
      } else {
        s_branch = 1u;
        s_c0_p = st.c0_k;
        s_cum_above_c0p = sum_top + tail_exp;
      }
    }
  }
  __syncthreads();

  if (s_branch == 0u) return s_final_thresh;

  uint32_t c0_p = s_c0_p;
  double cum_above_c0p = s_cum_above_c0p;
  if (s_branch == 2u) {
    double tail_acc = 0.0;
    find_tail_coarse_bucket(
        row_ptr, V, t_k_key, s_target_mass - s_sum_top, st, tmp_exp, c0_p, tail_acc);
    cum_above_c0p = s_sum_top + tail_acc;
  }

  // Locate Level-1 histograms for c0_p
  const uint8_t slot_p = st.bucket_to_slot[c0_p];
  const bool in_slots = (slot_p < num_slots);
  if (!in_slots) {
    if (tid < 256) {
      tmp_cnt[tid] = 0u;
      tmp_exp[tid] = 0.0f;
      tmp_min[tid] = 0xFFFFFFFFu;
      tmp_max[tid] = 0u;
    }
    __syncthreads();
    const bool do_scale = (st.do_scale != 0u);
    const bool use_inv = (st.use_inv != 0u);
    scan_slice_ordered<false>(row_ptr, 0, V, -INFINITY, [&](uint32_t key) {
      if (key >= t_k_key && (key >> 24) == c0_p) {
        const uint32_t c1 = (key >> 16) & 0xFFu;
        atomicAdd(&tmp_cnt[c1], 1u);
        atomicMin(&tmp_min[c1], key);
        atomicMax(&tmp_max[c1], key);
        const float w = exp_weight_f32(
            ordered_to_f32(key), do_scale, use_inv, st.inv_temp, st.temp, st.max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp[c1], w);
      }
    });
    __syncthreads();
  }

  if (tid == 0) {
    const size_t off = in_slots ? (static_cast<size_t>(slot_p) * 256u) : 0u;
    const uint32_t* cnt_p = in_slots ? (fine_cnt_base + off) : tmp_cnt;
    const uint32_t* min_p = in_slots ? (fine_min_base + off) : tmp_min;
    const uint32_t* max_p = in_slots ? (fine_max_base + off) : tmp_max;
    const double target_mass = s_target_mass;
    double acc = cum_above_c0p;
    const int32_t c1_lo = (st.k_trunc != 0u && c0_p == st.c0_k)
        ? static_cast<int32_t>(c1_k_val)
        : 0;
    int32_t chosen = -1;
    int32_t last_nz = -1;
    double acc_before_last = acc;
    for (int32_t c1 = 255; c1 >= c1_lo; --c1) {
      double we = 0.0;
      if (in_slots) {
        if (split_c1k && slot_p == 0u && c1 == static_cast<int32_t>(c1_k_val)) {
          we = s_kept_c1k;
        } else {
          we = static_cast<double>(fine_exp_base[off + static_cast<size_t>(c1)]);
        }
      } else {
        we = static_cast<double>(tmp_exp[c1]);
      }
      if (we > 0.0) {
        acc_before_last = acc;
        last_nz = c1;
        if (acc + we >= target_mass) {
          chosen = c1;
          break;
        }
        acc += we;
      }
    }
    if (chosen < 0) {
      chosen = (last_nz >= 0) ? last_nz : 255;
      acc = acc_before_last;
    }
    const uint32_t c1_p = static_cast<uint32_t>(chosen);
    s_c1_p = c1_p;
    s_rem_mass2 = target_mass - acc;
    const bool hit_split_k = (split_c1k && c0_p == st.c0_k && c1_p == c1_k_val);
    if (!hit_split_k && (cnt_p[c1_p] == 1u || min_p[c1_p] == max_p[c1_p])) {
      s_tp_fast = 1u;
      const uint32_t tp = (cnt_p[c1_p] > 0u) ? min_p[c1_p] : t_k_key;
      s_final_thresh = (t_k_key > tp) ? t_k_key : tp;
    } else {
      s_tp_fast = 0u;
    }
  }
  __syncthreads();

  if (s_tp_fast != 0u) return s_final_thresh;

  const uint32_t tp_refined = refine_fp32_low16_topp(
      row_ptr, V, (c0_p << 24) | (s_c1_p << 16), t_k_key, s_rem_mass2,
      st, tmp_cnt, tmp_exp, tmp_min, tmp_max);
  return (t_k_key > tp_refined) ? t_k_key : tp_refined;
}

// ---------------------------------------------------------------------------
// Single-CTA-Per-Row Kernel (N >= 128 or V < 8192): 1 Launch Total!
// ---------------------------------------------------------------------------

struct SingleCtaSmemBf16 {
  union {
    uint32_t hist_16[256][kHistCopies];      // 16 KiB
    uint32_t fine_cnt[kFineSlots][256];      // 16 KiB
  };
  uint32_t coarse_cnt[256];                  // 1 KiB
  double coarse_exp[256];                    // 2 KiB
  uint32_t tmp_cnt[256];                     // 1 KiB
  double tmp_w[256];                         // 2 KiB
  float tmp_f32[256];                        // 1 KiB
  uint32_t warp_u32[kNumWarps];
  double warp_f64[kNumWarps];
  RowState st;                               // 512 B
};

struct SingleCtaSmemFp32 {
  union {
    uint32_t hist_16[256][kHistCopies];      // 16 KiB
    struct {
      uint32_t fine_cnt[kFineSlots][256];    // 8 KiB
      float fine_exp[kFineSlots][256];       // 8 KiB
      uint32_t fine_min[kFineSlots][256];    // 8 KiB
      uint32_t fine_max[kFineSlots][256];    // 8 KiB
    };
  };
  uint32_t coarse_cnt[256];                  // 1 KiB
  double coarse_exp[256];                    // 2 KiB
  uint32_t tmp_cnt[256];                     // 1 KiB
  float tmp_exp[256];                        // 1 KiB
  uint32_t tmp_min[256];                     // 1 KiB
  uint32_t tmp_max[256];                     // 1 KiB
  uint32_t warp_u32[kNumWarps];
  double warp_f64[kNumWarps];
  RowState st;                               // 512 B
};

__global__ void __launch_bounds__(kBlockThreads, 2)
topk_topp_mask_single_cta_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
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
    const uint32_t max_key = build_coarse_hist_slice(
        in_row, 0, p.V, sm.hist_16, sm.coarse_cnt, sm.warp_u32);
    analyze_coarse_to_state(sm.coarse_cnt, max_key, cfg, sm.st);

    uint32_t final_thresh = sm.st.final_thresh;
    if (sm.st.mode == kModeNeedPass2) {
      const double tail_exp = build_pass2_bf16_slice(
          in_row, 0, p.V, sm.st, sm.fine_cnt, sm.warp_f64);
      final_thresh = resolve_bf16_threshold(
          in_row, p.V, sm.st, &sm.fine_cnt[0][0], tail_exp, sm.coarse_exp,
          sm.tmp_cnt, sm.tmp_w, sm.tmp_f32);
    }
    write_slice<false>(in_row, out_row, 0, p.V, final_thresh, in_place);
  } else {
    auto& sm = *reinterpret_cast<SingleCtaSmemFp32*>(raw_smem);
    const uint32_t max_key = build_coarse_hist_slice(
        in_row, 0, p.V, sm.hist_16, sm.coarse_cnt, sm.warp_u32);
    analyze_coarse_to_state(sm.coarse_cnt, max_key, cfg, sm.st);

    uint32_t final_thresh = sm.st.final_thresh;
    if (sm.st.mode == kModeNeedPass2) {
      const double tail_exp = build_pass2_fp32_slice(
          in_row, 0, p.V, sm.st, sm.fine_cnt, sm.fine_exp, sm.fine_min, sm.fine_max, sm.warp_f64);
      final_thresh = resolve_fp32_threshold<float>(
          in_row, p.V, sm.st, &sm.fine_cnt[0][0], &sm.fine_exp[0][0],
          &sm.fine_min[0][0], &sm.fine_max[0][0], tail_exp, sm.coarse_exp,
          sm.tmp_cnt, sm.tmp_exp, sm.tmp_min, sm.tmp_max);
    }
    write_slice<false>(in_row, out_row, 0, p.V, final_thresh, in_place);
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Split-V PDL-Chained Kernels (N < 128 and V >= 8192)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kBlockThreads, 2)
topk_topp_split_stage1_kernel(MaskParams p) {
  pdl_wait();
  __shared__ uint32_t hist_16[256][kHistCopies];
  __shared__ uint32_t coarse_cnt[256];
  __shared__ uint32_t warp_u32[kNumWarps];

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

  const uint32_t split_max = build_coarse_hist_slice(
      in_row, v_start, v_end, hist_16, coarse_cnt, warp_u32);
  const int64_t slot = static_cast<int64_t>(row_id) * p.splits + split_id;
  if (tid < 256) {
    p.ws_coarse[slot * 256 + tid] = coarse_cnt[tid];
  }
  if (tid == 0) {
    p.ws_max_key[slot] = split_max;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, 2)
topk_topp_split_stage1b_kernel(MaskParams p) {
  pdl_wait();
  __shared__ uint32_t coarse_cnt[256];
  __shared__ uint32_t warp_u32[kNumWarps];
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
  if (tid < 256) {
    uint32_t sum = 0u;
    for (int32_t s = 0; s < p.splits; ++s) {
      sum += p.ws_coarse[(base_slot + s) * 256 + tid];
    }
    coarse_cnt[tid] = sum;
  }

  uint32_t local_max = kNegInfKey;
  for (int32_t s = tid; s < p.splits; s += kBlockThreads) {
    const uint32_t m = p.ws_max_key[base_slot + s];
    if (m > local_max) local_max = m;
  }
  const uint32_t row_max = block_max_u32(local_max, warp_u32);
  __syncthreads();

  analyze_coarse_to_state(coarse_cnt, row_max, cfg, st);

  if (tid < 128) {
    reinterpret_cast<uint32_t*>(&p.ws_row_state[row_id])[tid] =
        reinterpret_cast<const uint32_t*>(&st)[tid];
  }

  if (st.mode == kModeNeedPass2) {
    const uint32_t num_slots = st.num_fine_slots;
    const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlots * 256u;
    if (tid < 256) {
      for (uint32_t s = 0u; s < num_slots; ++s) {
        const size_t idx = row_fine_off + static_cast<size_t>(s) * 256u + static_cast<uint32_t>(tid);
        p.ws_fine_cnt[idx] = 0u;
        if constexpr (!kBf16) {
          if (st.p_active != 0u) p.ws_fine_exp[idx] = 0.0;
          p.ws_fine_min[idx] = 0xFFFFFFFFu;
          p.ws_fine_max[idx] = 0u;
        }
      }
    }
    if (tid == 0 && st.p_active != 0u) {
      p.ws_tail_exp[row_id] = 0.0;
    }
  }
  pdl_launch_dependents();
}

struct SplitStage2SmemBf16 {
  uint32_t fine_cnt[kFineSlots][256];
  double warp_f64[kNumWarps];
  RowState st;
};

struct SplitStage2SmemFp32 {
  uint32_t fine_cnt[kFineSlots][256];
  float fine_exp[kFineSlots][256];
  uint32_t fine_min[kFineSlots][256];
  uint32_t fine_max[kFineSlots][256];
  double warp_f64[kNumWarps];
  RowState st;
};

__global__ void __launch_bounds__(kBlockThreads, 2)
topk_topp_split_stage2_kernel(MaskParams p) {
  pdl_wait();
  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (p.ws_row_state[row_id].mode != kModeNeedPass2) {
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

  const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlots * 256u;

  if constexpr (kBf16) {
    auto& sm = *reinterpret_cast<SplitStage2SmemBf16*>(raw_smem);
    if (tid < 128) {
      reinterpret_cast<uint32_t*>(&sm.st)[tid] =
          reinterpret_cast<const uint32_t*>(&p.ws_row_state[row_id])[tid];
    }
    __syncthreads();

    const double split_tail = build_pass2_bf16_slice(
        in_row, v_start, v_end, sm.st, sm.fine_cnt, sm.warp_f64);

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
    if (tid < 128) {
      reinterpret_cast<uint32_t*>(&sm.st)[tid] =
          reinterpret_cast<const uint32_t*>(&p.ws_row_state[row_id])[tid];
    }
    __syncthreads();

    const double split_tail = build_pass2_fp32_slice(
        in_row, v_start, v_end, sm.st,
        sm.fine_cnt, sm.fine_exp, sm.fine_min, sm.fine_max, sm.warp_f64);

    const uint32_t num_slots = sm.st.num_fine_slots;
    const bool need_exp = (sm.st.p_active != 0u);
    if (tid < 256) {
      for (uint32_t s = 0u; s < num_slots; ++s) {
        const uint32_t c = sm.fine_cnt[s][tid];
        if (c > 0u) {
          const size_t idx = row_fine_off + static_cast<size_t>(s) * 256u + static_cast<uint32_t>(tid);
          atomicAdd(&p.ws_fine_cnt[idx], c);
          atomicMin(&p.ws_fine_min[idx], sm.fine_min[s][tid]);
          atomicMax(&p.ws_fine_max[idx], sm.fine_max[s][tid]);
          if (need_exp) {
            const float fe = sm.fine_exp[s][tid];
            if (fe > 0.0f) atomicAdd(&p.ws_fine_exp[idx], static_cast<double>(fe));
          }
        }
      }
    }
    if (tid == 0 && need_exp && split_tail > 0.0) {
      atomicAdd(&p.ws_tail_exp[row_id], split_tail);
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, 2)
topk_topp_split_stage2b_kernel(MaskParams p) {
  pdl_wait();
  __shared__ double coarse_exp[256];
  __shared__ uint32_t tmp_cnt[256];
  __shared__ double tmp_w[256];
  __shared__ float tmp_f32[256];
  __shared__ uint32_t tmp_min[256];
  __shared__ uint32_t tmp_max[256];
  __shared__ RowState st;

  const int32_t row_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (p.ws_row_state[row_id].mode != kModeNeedPass2) {
    pdl_launch_dependents();
    return;
  }

  if (tid < 128) {
    reinterpret_cast<uint32_t*>(&st)[tid] =
        reinterpret_cast<const uint32_t*>(&p.ws_row_state[row_id])[tid];
  }
  __syncthreads();

  int32_t b_idx = 0;
  const void* in_row = nullptr;
  void* out_row = nullptr;
  get_row_ptrs(p, row_id, b_idx, in_row, out_row);

  const size_t row_fine_off = static_cast<size_t>(row_id) * kFineSlots * 256u;
  const double tail_exp = (st.p_active != 0u) ? p.ws_tail_exp[row_id] : 0.0;

  uint32_t final_thresh = kMinFiniteKey;
  if constexpr (kBf16) {
    final_thresh = resolve_bf16_threshold(
        in_row, p.V, st,
        p.ws_fine_cnt + row_fine_off,
        tail_exp, coarse_exp, tmp_cnt, tmp_w, tmp_f32);
  } else {
    final_thresh = resolve_fp32_threshold<double>(
        in_row, p.V, st,
        p.ws_fine_cnt + row_fine_off,
        p.ws_fine_exp + row_fine_off,
        p.ws_fine_min + row_fine_off,
        p.ws_fine_max + row_fine_off,
        tail_exp, coarse_exp, tmp_cnt, tmp_f32, tmp_min, tmp_max);
  }

  if (tid == 0) {
    p.ws_row_state[row_id].final_thresh = final_thresh;
    p.ws_row_state[row_id].mode = kModeWriteOnly;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, 2)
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

  if constexpr (kBf16) {
    TVM_FFI_ICHECK(is_bf16(logits) && is_bf16(out));
  } else {
    TVM_FFI_ICHECK(is_f32(logits) && is_f32(out));
  }
  TVM_FFI_ICHECK(is_u8(workspace) && workspace.ndim() == 1 && workspace.IsContiguous());

  const int32_t ndim = logits.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), ndim);

  int64_t B64 = 0, S64 = 1, V64 = 0;
  int64_t in_s0 = 0, in_s1 = 0, out_s0 = 0, out_s1 = 0;
  if (ndim == 2) {
    B64 = logits.size(0);
    S64 = 1;
    V64 = logits.size(1);
    TVM_FFI_ICHECK_EQ(logits.stride(1), 1);
    TVM_FFI_ICHECK_EQ(out.size(0), B64);
    TVM_FFI_ICHECK_EQ(out.size(1), V64);
    TVM_FFI_ICHECK_EQ(out.stride(1), 1);
    in_s0 = logits.stride(0);
    out_s0 = out.stride(0);
  } else {
    B64 = logits.size(0);
    S64 = logits.size(1);
    V64 = logits.size(2);
    TVM_FFI_ICHECK_EQ(logits.stride(2), 1);
    TVM_FFI_ICHECK_EQ(out.size(0), B64);
    TVM_FFI_ICHECK_EQ(out.size(1), S64);
    TVM_FFI_ICHECK_EQ(out.size(2), V64);
    TVM_FFI_ICHECK_EQ(out.stride(2), 1);
    in_s0 = logits.stride(0);
    in_s1 = logits.stride(1);
    out_s0 = out.stride(0);
    out_s1 = out.stride(1);
  }

  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(S64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  const int64_t N64 = B64 * S64;
  TVM_FFI_ICHECK_LE(N64, static_cast<int64_t>(INT_MAX));

  if (has_top_k != 0) {
    TVM_FFI_ICHECK(is_i32(top_k) && top_k.ndim() == 1 && top_k.IsContiguous() &&
                   top_k.size(0) == B64);
  }
  if (has_top_p != 0) {
    TVM_FFI_ICHECK(is_f32(top_p) && top_p.ndim() == 1 && top_p.IsContiguous() &&
                   top_p.size(0) == B64);
  }
  if (has_temp != 0) {
    TVM_FFI_ICHECK(is_f32(temperatures) && temperatures.ndim() == 1 &&
                   temperatures.IsContiguous() && temperatures.size(0) == B64);
  }

  if (N64 == 0) return;

  const int32_t B = static_cast<int32_t>(B64);
  const int32_t S = static_cast<int32_t>(S64);
  const int32_t N = static_cast<int32_t>(N64);
  const int32_t V = static_cast<int32_t>(V64);

  int32_t splits = 1;
  if (N < kSplitRowThreshold && V >= kSplitMinV) {
    int32_t s = 296 / N;
    const int32_t s_v = V / 4096;
    if (s > 40) s = 40;
    if (s > s_v) s = s_v;
    if (s < 1) s = 1;
    splits = s;
  }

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
  params.B = B;
  params.S = S;
  params.N = N;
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
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(N), 1u, 1u);
    cfg.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
    cfg.dynamicSmemBytes = kDynSmem;
    cfg.stream = stream;
    cfg.attrs = &pdl_attr;
    cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, topk_topp_mask_single_cta_kernel, params));
    return;
  }

  // Partition workspace (must match topk_topp_mask_workspace_bytes in topk_topp_mask.py).
  uint8_t* ws_base = static_cast<uint8_t*>(workspace.data_ptr());
  uint64_t off = 0ull;
  const uint64_t n_u64 = static_cast<uint64_t>(N);
  const uint64_t s_u64 = static_cast<uint64_t>(splits);
  const uint64_t fine_elems = n_u64 * static_cast<uint64_t>(kFineSlots) * 256ull;

  params.ws_coarse = reinterpret_cast<uint32_t*>(ws_base + off);
  off += align256_u64(n_u64 * s_u64 * 256ull * sizeof(uint32_t));
  params.ws_max_key = reinterpret_cast<uint32_t*>(ws_base + off);
  off += align256_u64(n_u64 * s_u64 * sizeof(uint32_t));
  params.ws_row_state = reinterpret_cast<RowState*>(ws_base + off);
  off += align256_u64(n_u64 * sizeof(RowState));
  params.ws_fine_cnt = reinterpret_cast<uint32_t*>(ws_base + off);
  off += align256_u64(fine_elems * sizeof(uint32_t));
  params.ws_tail_exp = reinterpret_cast<double*>(ws_base + off);
  off += align256_u64(n_u64 * sizeof(double));
  if constexpr (!kBf16) {
    params.ws_fine_exp = reinterpret_cast<double*>(ws_base + off);
    off += align256_u64(fine_elems * sizeof(double));
    params.ws_fine_min = reinterpret_cast<uint32_t*>(ws_base + off);
    off += align256_u64(fine_elems * sizeof(uint32_t));
    params.ws_fine_max = reinterpret_cast<uint32_t*>(ws_base + off);
    off += align256_u64(fine_elems * sizeof(uint32_t));
  }
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), off);

  cudaLaunchConfig_t cfg1{};
  cfg1.gridDim = dim3(static_cast<uint32_t>(N), static_cast<uint32_t>(splits), 1u);
  cfg1.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg1.dynamicSmemBytes = 0u;
  cfg1.stream = stream;
  cfg1.attrs = &pdl_attr;
  cfg1.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg1, topk_topp_split_stage1_kernel, params));

  cudaLaunchConfig_t cfg1b{};
  cfg1b.gridDim = dim3(static_cast<uint32_t>(N), 1u, 1u);
  cfg1b.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg1b.dynamicSmemBytes = 0u;
  cfg1b.stream = stream;
  cfg1b.attrs = &pdl_attr;
  cfg1b.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg1b, topk_topp_split_stage1b_kernel, params));

  constexpr size_t kS2Smem = kBf16 ? sizeof(SplitStage2SmemBf16) : sizeof(SplitStage2SmemFp32);
  static_assert(kS2Smem <= 49152u, "Split stage2 dynamic SMEM must fit within default 48 KiB");
  cudaLaunchConfig_t cfg2{};
  cfg2.gridDim = dim3(static_cast<uint32_t>(N), static_cast<uint32_t>(splits), 1u);
  cfg2.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg2.dynamicSmemBytes = kS2Smem;
  cfg2.stream = stream;
  cfg2.attrs = &pdl_attr;
  cfg2.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg2, topk_topp_split_stage2_kernel, params));

  cudaLaunchConfig_t cfg2b{};
  cfg2b.gridDim = dim3(static_cast<uint32_t>(N), 1u, 1u);
  cfg2b.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg2b.dynamicSmemBytes = 0u;
  cfg2b.stream = stream;
  cfg2b.attrs = &pdl_attr;
  cfg2b.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg2b, topk_topp_split_stage2b_kernel, params));

  cudaLaunchConfig_t cfg3{};
  cfg3.gridDim = dim3(static_cast<uint32_t>(N), static_cast<uint32_t>(splits), 1u);
  cfg3.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg3.dynamicSmemBytes = 0u;
  cfg3.stream = stream;
  cfg3.attrs = &pdl_attr;
  cfg3.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg3, topk_topp_split_stage3_kernel, params));
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunTopKTopPMaskLogits);
