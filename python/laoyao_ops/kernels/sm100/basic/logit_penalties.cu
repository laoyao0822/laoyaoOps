// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `apply_logit_penalties`.
//
// Sparse-CSR Repetition / Frequency / Presence Penalties + `min_tokens` EOS Masking:
//   - Modifies 2D `[B, V]` or 3D `[B, Q, V]` BF16/FP32 logits in-place (`stride(-1) == 1`,
//     positive non-singleton outer strides), zero [B, V] HBM table materialization.
//   - Zero host sync, 100% CUDA Graph safe: reads `actual_N = min(row_offsets[B_p], N)` on device.
//   - Skew-resilient load balancing: partitions `[start_off, actual_N)` evenly across CTAs using a
//     single `upper_bound` binary search per CTA on `row_offsets[0..B_p]`, saturating all 148 SMs
//     even under extreme 100K:1 prompt-length skew (with single-row fast path & SMEM row cache).
//   - Race-free single-launch fusion when `E <= 32`: caches valid `eos_token_ids` in SMEM +
//     `[eos_min, eos_max]` bounding box so CSR CTAs skip masked EOS tokens while EOS CTAs write
//     `-inf` in the exact same kernel launch (`cudaGraphGetNodes == 1`).
//   - For `E > 32` with CSR: chains a lightweight PDL `logit_penalties_eos_large_kernel` on the
//     same stream for guaranteed zero-race correctness at arbitrary `E`.
//   - Exact OpenAI / vLLM FP32 arithmetic (`div.rn.f32`, NaN/±inf-safe, BF16 RNE rounding).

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

#ifndef LAOYAO_LOGIT_PENALTIES_BF16
#error "LAOYAO_LOGIT_PENALTIES_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

namespace {

constexpr bool kBf16 = (LAOYAO_LOGIT_PENALTIES_BF16 != 0);
using ElemType = std::conditional_t<kBf16, uint16_t, float>;

constexpr int32_t kBlockThreads = 128;
constexpr int32_t kMinBlocksPerSm = 8;      // <= 64 regs target (1024 threads/SM, 0 spills)
constexpr int32_t kSmCount = 148;
constexpr int32_t kMaxCsrCtas = 8192;       // wave-resident L2 locality across 148 SMs
constexpr int32_t kMaxEosCtas = kSmCount * 8;  // 1184 CTAs
constexpr int32_t kMaxFusedEos = 32;
constexpr int32_t kSmemMaxRows = 512;
constexpr int32_t kMaxCoopQ = 1024;

constexpr uint32_t kFlagHasCsr = 1u << 0;
constexpr uint32_t kFlagHasCounts = 1u << 1;
constexpr uint32_t kFlagHasRowIds = 1u << 2;
constexpr uint32_t kFlagHasRp = 1u << 3;
constexpr uint32_t kFlagHasFp = 1u << 4;
constexpr uint32_t kFlagHasPp = 1u << 5;
constexpr uint32_t kFlagHasEos = 1u << 6;

constexpr uint8_t kOpRp = 1u << 0;
constexpr uint8_t kOpSub = 1u << 1;

// ---------------------------------------------------------------------------
// Host / Device Utilities
// ---------------------------------------------------------------------------

inline bool is_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

struct FastDivmodU32 {
  uint32_t d;
  uint32_t mult;
  uint32_t shift;

  static FastDivmodU32 make(uint32_t divisor) {
    FastDivmodU32 f{divisor, 0u, 0u};
    if (divisor <= 1u) {
      return f;
    }
    uint32_t l = 0u;
    uint32_t v = divisor - 1u;
    while (v > 0u) {
      v >>= 1;
      ++l;
    }
    f.shift = l;
    const uint64_t num = ((uint64_t(1u) << l) - divisor) << 32;
    f.mult = static_cast<uint32_t>(num / divisor + 1ull);
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (d == 1u) {
      q = n;
      r = 0u;
      return;
    }
    const uint32_t t = __umulhi(mult, n);
    q = (t + ((n - t) >> 1)) >> (shift - 1u);
    r = n - q * d;
  }
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float load_to_f32(ElemType v) {
  if constexpr (kBf16) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
  } else {
    return v;
  }
}

__device__ __forceinline__ ElemType store_from_f32(float x) {
  if constexpr (kBf16) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
  } else {
    return x;
  }
}

__device__ __forceinline__ void store_neg_inf(ElemType* ptr) {
  if constexpr (kBf16) {
    *ptr = static_cast<uint16_t>(0xFF80u);
  } else {
    *ptr = -INFINITY;
  }
}

// Exact IEEE FP32 penalty update; leaves NaN, +inf, -inf bit-identically untouched.
__device__ __forceinline__ void apply_one_elem(
    ElemType* ptr, ElemType raw, bool do_rp, float rp, bool do_sub, float sub) {
  float x = load_to_f32(raw);
  if (!isfinite(x)) return;
  if (do_rp) {
    x = (x > 0.0f) ? __fdiv_rn(x, rp) : __fmul_rn(x, rp);
  }
  if (do_sub) {
    x = __fsub_rn(x, sub);
  }
  *ptr = store_from_f32(x);
}

// Apply penalty across all Q query positions for a fixed (b, tok) with 4x/2x load pipelining.
__device__ __forceinline__ void apply_across_q(
    ElemType* base_ptr, int32_t Q, int64_t s1, bool do_rp, float rp, bool do_sub, float sub) {
  if (Q == 1) {
    apply_one_elem(base_ptr, *base_ptr, do_rp, rp, do_sub, sub);
    return;
  }
  int32_t q = 0;
  for (; q + 3 < Q; q += 4) {
    ElemType* pq = base_ptr + static_cast<int64_t>(q) * s1;
    const ElemType v0 = pq[0];
    const ElemType v1 = pq[s1];
    const ElemType v2 = pq[2 * s1];
    const ElemType v3 = pq[3 * s1];
    apply_one_elem(pq, v0, do_rp, rp, do_sub, sub);
    apply_one_elem(pq + s1, v1, do_rp, rp, do_sub, sub);
    apply_one_elem(pq + 2 * s1, v2, do_rp, rp, do_sub, sub);
    apply_one_elem(pq + 3 * s1, v3, do_rp, rp, do_sub, sub);
  }
  if (q + 1 < Q) {
    ElemType* pq = base_ptr + static_cast<int64_t>(q) * s1;
    const ElemType v0 = pq[0];
    const ElemType v1 = pq[s1];
    apply_one_elem(pq, v0, do_rp, rp, do_sub, sub);
    apply_one_elem(pq + s1, v1, do_rp, rp, do_sub, sub);
    q += 2;
  }
  if (q < Q) {
    ElemType* pq = base_ptr + static_cast<int64_t>(q) * s1;
    apply_one_elem(pq, *pq, do_rp, rp, do_sub, sub);
  }
}

// Smallest index u in (lo, hi] such that arr[u] > target (precondition: arr[lo] <= target < arr[hi]).
__device__ __forceinline__ int32_t upper_bound_global(
    const int32_t* __restrict__ arr, int32_t lo, int32_t hi, int32_t target) {
  int32_t l = lo + 1;
  int32_t r = hi;
  while (l < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (__ldg(arr + mid) <= target) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return l;
}

__device__ __forceinline__ int32_t upper_bound_smem(
    const int32_t* arr, int32_t lo, int32_t hi, int32_t target) {
  int32_t l = lo + 1;
  int32_t r = hi;
  while (l < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (arr[mid] <= target) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return l;
}

__device__ __forceinline__ bool is_eos_token(
    int32_t tok, const int32_t* s_eos, int32_t E, int32_t eos_min, int32_t eos_max) {
  if (tok < eos_min || tok > eos_max) return false;
  if (eos_min == eos_max) return true;
  for (int32_t i = 0; i < E; ++i) {
    if (s_eos[i] == tok) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Kernel Parameters & Per-Row Penalty Config
// ---------------------------------------------------------------------------

struct PenaltyParams {
  void* logits;
  int64_t s0;
  int64_t s1;

  const int32_t* row_offsets;
  const int32_t* token_ids;
  const int32_t* token_counts;
  const int32_t* row_ids;

  const float* rp;
  const float* fp;
  const float* pp;

  const uint8_t* mask_eos;
  const int32_t* eos_token_ids;

  int32_t B;
  int32_t Q;
  int32_t V;
  int32_t B_p;
  int32_t N;
  int32_t E;

  int32_t grid_csr;
  int32_t grid_eos;
  int32_t min_tok_chunk;

  FastDivmodU32 div_Q;
  FastDivmodU32 div_E;

  uint32_t flags;
};

struct RowPenalty {
  float rp;
  float fp;
  float pp;
  bool do_rp;
  bool do_fp_pp;
  bool active;
};

__device__ __forceinline__ RowPenalty load_row_penalty(const PenaltyParams& p, int32_t b) {
  RowPenalty cfg{};
  const float raw_rp = (p.flags & kFlagHasRp) ? __ldg(p.rp + b) : 1.0f;
  const float raw_fp = (p.flags & kFlagHasFp) ? __ldg(p.fp + b) : 0.0f;
  const float raw_pp = (p.flags & kFlagHasPp) ? __ldg(p.pp + b) : 0.0f;
  cfg.do_rp = (raw_rp != 1.0f) && isfinite(raw_rp) && (raw_rp > 0.0f);
  cfg.rp = cfg.do_rp ? raw_rp : 1.0f;
  cfg.fp = isfinite(raw_fp) ? raw_fp : 0.0f;
  cfg.pp = isfinite(raw_pp) ? raw_pp : 0.0f;
  cfg.do_fp_pp = (cfg.fp != 0.0f) || (cfg.pp != 0.0f);
  cfg.active = cfg.do_rp || cfg.do_fp_pp;
  return cfg;
}

// ---------------------------------------------------------------------------
// EOS Masking Helper & Standalone / PDL-Chained EOS Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ void run_eos_small_cta(
    const PenaltyParams& p, int32_t eos_bid, const int32_t* s_eos) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total_eos = static_cast<int64_t>(p.B) * static_cast<int64_t>(p.Q) * p.E;
  const int64_t stride = static_cast<int64_t>(p.grid_eos) * kBlockThreads;
  const bool fits_u32 = (total_eos <= 0xFFFFFFFFll);
  ElemType* logits_ptr = static_cast<ElemType*>(p.logits);

  for (int64_t item = static_cast<int64_t>(eos_bid) * kBlockThreads + tid;
       item < total_eos;
       item += stride) {
    int64_t row_q;
    int32_t e;
    if (p.E == 1) {
      row_q = item;
      e = 0;
    } else if (fits_u32) {
      uint32_t rq32, e32;
      p.div_E.divmod(static_cast<uint32_t>(item), rq32, e32);
      row_q = static_cast<int64_t>(rq32);
      e = static_cast<int32_t>(e32);
    } else {
      row_q = item / p.E;
      e = static_cast<int32_t>(item - row_q * p.E);
    }

    const int32_t tok = s_eos[e];
    if (tok < 0) continue;

    int32_t b, q;
    if (p.Q == 1) {
      b = static_cast<int32_t>(row_q);
      q = 0;
    } else if (fits_u32) {
      uint32_t b32, q32;
      p.div_Q.divmod(static_cast<uint32_t>(row_q), b32, q32);
      b = static_cast<int32_t>(b32);
      q = static_cast<int32_t>(q32);
    } else {
      b = static_cast<int32_t>(row_q / p.Q);
      q = static_cast<int32_t>(row_q - static_cast<int64_t>(b) * p.Q);
    }

    if (__ldg(p.mask_eos + b) == 0u) continue;
    store_neg_inf(logits_ptr + static_cast<int64_t>(b) * p.s0 + static_cast<int64_t>(q) * p.s1 + tok);
  }
}

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
logit_penalties_eos_small_kernel(PenaltyParams p) {
  pdl_wait();
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t s_eos[kMaxFusedEos];
  __shared__ int32_t s_has_valid;

  int32_t lane_val = -1;
  if (tid < p.E) {
    const int32_t eid = __ldg(p.eos_token_ids + tid);
    lane_val = (eid >= 0 && eid < p.V) ? eid : -1;
    s_eos[tid] = lane_val;
  }
  if (tid < 32) {
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, lane_val >= 0);
    if (tid == 0) s_has_valid = (valid_mask != 0u) ? 1 : 0;
  }
  __syncthreads();

  if (s_has_valid != 0) {
    run_eos_small_cta(p, static_cast<int32_t>(blockIdx.x), s_eos);
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
logit_penalties_eos_large_kernel(PenaltyParams p) {
  pdl_wait();
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t BQ = static_cast<int64_t>(p.B) * p.Q;
  const bool bq_u32 = (BQ <= 0xFFFFFFFFll);
  ElemType* logits_ptr = static_cast<ElemType*>(p.logits);

  for (int64_t rq = static_cast<int64_t>(blockIdx.x); rq < BQ; rq += gridDim.x) {
    int32_t b, q;
    if (p.Q == 1) {
      b = static_cast<int32_t>(rq);
      q = 0;
    } else if (bq_u32) {
      uint32_t b32, q32;
      p.div_Q.divmod(static_cast<uint32_t>(rq), b32, q32);
      b = static_cast<int32_t>(b32);
      q = static_cast<int32_t>(q32);
    } else {
      b = static_cast<int32_t>(rq / p.Q);
      q = static_cast<int32_t>(rq - static_cast<int64_t>(b) * p.Q);
    }
    if (__ldg(p.mask_eos + b) == 0u) continue;
    ElemType* row_ptr =
        logits_ptr + static_cast<int64_t>(b) * p.s0 + static_cast<int64_t>(q) * p.s1;
    const int64_t e_stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;
    for (int64_t e = static_cast<int64_t>(blockIdx.y) * kBlockThreads + tid;
         e < p.E;
         e += e_stride) {
      const int32_t tok = __ldg(p.eos_token_ids + e);
      if (tok >= 0 && tok < p.V) {
        store_neg_inf(row_ptr + tok);
      }
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Main Skew-Resilient CSR Penalty Kernel (Optional Race-Free EOS Fusion)
// ---------------------------------------------------------------------------

template <bool kFusedEos>
__global__ void __launch_bounds__(kBlockThreads, kMinBlocksPerSm)
logit_penalties_csr_kernel(PenaltyParams p) {
  pdl_wait();
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bid = static_cast<int32_t>(blockIdx.x);

  __shared__ int32_t s_eos[kFusedEos ? kMaxFusedEos : 1];
  __shared__ int32_t s_eos_min;
  __shared__ int32_t s_eos_max;

  if constexpr (kFusedEos) {
    int32_t lane_val = -1;
    if (tid < p.E) {
      const int32_t eid = __ldg(p.eos_token_ids + tid);
      lane_val = (eid >= 0 && eid < p.V) ? eid : -1;
      s_eos[tid] = lane_val;
    }
    if (tid < 32) {
      int32_t mn = (lane_val >= 0) ? lane_val : INT32_MAX;
      int32_t mx = lane_val;
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        const int32_t o_mn = __shfl_xor_sync(0xFFFFFFFFu, mn, off);
        const int32_t o_mx = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (o_mn < mn) mn = o_mn;
        if (o_mx > mx) mx = o_mx;
      }
      if (tid == 0) {
        s_eos_min = mn;
        s_eos_max = mx;
      }
    }
    __syncthreads();

    if (bid >= p.grid_csr) {
      if (s_eos_max >= 0) {
        run_eos_small_cta(p, bid - p.grid_csr, s_eos);
      }
      pdl_launch_dependents();
      return;
    }
  }

  // Device-side actual_N: zero host sync, safe for CUDA Graph buffer reuse.
  int32_t actual_N = __ldg(p.row_offsets + p.B_p);
  if (actual_N > p.N) actual_N = p.N;
  int32_t start_off = __ldg(p.row_offsets);
  if (start_off < 0) start_off = 0;
  const int32_t total_work = actual_N - start_off;
  if (total_work <= 0) {
    pdl_launch_dependents();
    return;
  }

  int32_t chunk = (total_work + p.grid_csr - 1) / p.grid_csr;
  if (chunk < p.min_tok_chunk) chunk = p.min_tok_chunk;
  const int64_t cta_start64 = static_cast<int64_t>(start_off) + static_cast<int64_t>(bid) * chunk;
  if (cta_start64 >= actual_N) {
    pdl_launch_dependents();
    return;
  }
  const int32_t cta_start = static_cast<int32_t>(cta_start64);
  const int64_t cta_end64 = cta_start64 + chunk;
  const int32_t cta_end = (cta_end64 < actual_N) ? static_cast<int32_t>(cta_end64) : actual_N;
  const int32_t tok_count = cta_end - cta_start;

  __shared__ int32_t s_r_start;
  __shared__ int32_t s_r_end;
  __shared__ int32_t s_row_off[kSmemMaxRows + 1];
  __shared__ int32_t s_b[kBlockThreads];
  __shared__ int32_t s_tok[kBlockThreads];
  __shared__ float s_rp[kBlockThreads];
  __shared__ float s_sub[kBlockThreads];
  __shared__ uint8_t s_op[kBlockThreads];

  // Single binary search per CTA (plus r_end search only when CTA crosses a row boundary).
  if (tid == 0) {
    const int32_t rs = upper_bound_global(p.row_offsets, 0, p.B_p, cta_start) - 1;
    s_r_start = rs;
    if (cta_end <= __ldg(p.row_offsets + rs + 1)) {
      s_r_end = rs;
    } else {
      s_r_end = upper_bound_global(p.row_offsets, rs, p.B_p, cta_end - 1) - 1;
    }
  }
  __syncthreads();

  const int32_t r_start = s_r_start;
  const int32_t r_end = s_r_end;
  const bool has_counts = (p.flags & kFlagHasCounts) != 0u;
  const bool has_row_ids = (p.flags & kFlagHasRowIds) != 0u;
  ElemType* logits_ptr = static_cast<ElemType*>(p.logits);
  const int32_t eos_min = kFusedEos ? s_eos_min : INT32_MAX;
  const int32_t eos_max = kFusedEos ? s_eos_max : -1;

  // -------------------------------------------------------------------------
  // Fast Path 1: Entire CTA belongs to a single CSR row (skew mega-rows & long prompts)
  // -------------------------------------------------------------------------
  if (r_start == r_end) {
    const int32_t b = has_row_ids ? __ldg(p.row_ids + r_start) : r_start;
    if (b < 0 || b >= p.B) {
      pdl_launch_dependents();
      return;
    }
    const RowPenalty cfg = load_row_penalty(p, b);
    if (!cfg.active) {
      pdl_launch_dependents();
      return;
    }
    bool row_mask_eos = false;
    if constexpr (kFusedEos) {
      row_mask_eos = (eos_max >= 0) && (__ldg(p.mask_eos + b) != 0u);
    }
    ElemType* row_base = logits_ptr + static_cast<int64_t>(b) * p.s0;

    if (p.Q > 1 && p.Q <= kMaxCoopQ && tok_count < kBlockThreads) {
      // Cooperative 2D (tok, q) staging across all threads in CTA.
      if (tid < tok_count) {
        const int32_t idx = cta_start + tid;
        const int32_t tok = __ldg(p.token_ids + idx);
        const int32_t out_cnt = has_counts ? __ldg(p.token_counts + idx) : 0;
        const bool do_sub = cfg.do_fp_pp && (out_cnt > 0);
        uint8_t op = 0u;
        if (tok >= 0 && tok < p.V && out_cnt >= 0 && (cfg.do_rp || do_sub)) {
          bool skip_eos = false;
          if constexpr (kFusedEos) {
            skip_eos = row_mask_eos && is_eos_token(tok, s_eos, p.E, eos_min, eos_max);
          }
          if (!skip_eos) {
            op = static_cast<uint8_t>((cfg.do_rp ? kOpRp : 0u) | (do_sub ? kOpSub : 0u));
          }
        }
        s_tok[tid] = tok;
        s_sub[tid] = do_sub ? __fadd_rn(__fmul_rn(cfg.fp, static_cast<float>(out_cnt)), cfg.pp) : 0.0f;
        s_op[tid] = op;
      }
      __syncthreads();

      const uint32_t total_pairs = static_cast<uint32_t>(tok_count) * static_cast<uint32_t>(p.Q);
      for (uint32_t item = static_cast<uint32_t>(tid); item < total_pairs; item += kBlockThreads) {
        uint32_t t, q;
        p.div_Q.divmod(item, t, q);
        const uint8_t op = s_op[t];
        if (op == 0u) continue;
        ElemType* ptr = row_base + static_cast<int64_t>(q) * p.s1 + s_tok[t];
        apply_one_elem(ptr, *ptr, (op & kOpRp) != 0u, cfg.rp, (op & kOpSub) != 0u, s_sub[t]);
      }
      pdl_launch_dependents();
      return;
    }

    for (int32_t idx = cta_start + tid; idx < cta_end; idx += kBlockThreads) {
      const int32_t tok = __ldg(p.token_ids + idx);
      if (tok < 0 || tok >= p.V) continue;
      const int32_t out_cnt = has_counts ? __ldg(p.token_counts + idx) : 0;
      if (out_cnt < 0) continue;
      const bool do_sub = cfg.do_fp_pp && (out_cnt > 0);
      if (!cfg.do_rp && !do_sub) continue;
      if constexpr (kFusedEos) {
        if (row_mask_eos && is_eos_token(tok, s_eos, p.E, eos_min, eos_max)) continue;
      }
      const float sub =
          do_sub ? __fadd_rn(__fmul_rn(cfg.fp, static_cast<float>(out_cnt)), cfg.pp) : 0.0f;
      apply_across_q(row_base + tok, p.Q, p.s1, cfg.do_rp, cfg.rp, do_sub, sub);
    }
    pdl_launch_dependents();
    return;
  }

  // -------------------------------------------------------------------------
  // Path 2: Multi-row CTA (SMEM cached row_offsets when num_rows <= 512)
  // -------------------------------------------------------------------------
  const int32_t num_rows = r_end - r_start + 1;
  const bool use_smem_rows = (num_rows <= kSmemMaxRows);
  if (use_smem_rows) {
    for (int32_t k = tid; k <= num_rows; k += kBlockThreads) {
      s_row_off[k] = __ldg(p.row_offsets + r_start + k);
    }
    __syncthreads();
  }

  if (p.Q > 1 && p.Q <= kMaxCoopQ && tok_count < kBlockThreads) {
    if (tid < tok_count) {
      const int32_t idx = cta_start + tid;
      const int32_t r = use_smem_rows
                            ? (r_start + upper_bound_smem(s_row_off, 0, num_rows, idx) - 1)
                            : (upper_bound_global(p.row_offsets, r_start, r_end + 1, idx) - 1);
      const int32_t b = has_row_ids ? __ldg(p.row_ids + r) : r;
      uint8_t op = 0u;
      int32_t tok = -1;
      float rp_val = 1.0f;
      float sub_val = 0.0f;
      if (b >= 0 && b < p.B) {
        const RowPenalty cfg = load_row_penalty(p, b);
        if (cfg.active) {
          tok = __ldg(p.token_ids + idx);
          const int32_t out_cnt = has_counts ? __ldg(p.token_counts + idx) : 0;
          const bool do_sub = cfg.do_fp_pp && (out_cnt > 0);
          if (tok >= 0 && tok < p.V && out_cnt >= 0 && (cfg.do_rp || do_sub)) {
            bool skip_eos = false;
            if constexpr (kFusedEos) {
              if (eos_max >= 0 && (__ldg(p.mask_eos + b) != 0u)) {
                skip_eos = is_eos_token(tok, s_eos, p.E, eos_min, eos_max);
              }
            }
            if (!skip_eos) {
              op = static_cast<uint8_t>((cfg.do_rp ? kOpRp : 0u) | (do_sub ? kOpSub : 0u));
              rp_val = cfg.rp;
              sub_val = do_sub ? __fadd_rn(__fmul_rn(cfg.fp, static_cast<float>(out_cnt)), cfg.pp) : 0.0f;
            }
          }
        }
      }
      s_b[tid] = b;
      s_tok[tid] = tok;
      s_rp[tid] = rp_val;
      s_sub[tid] = sub_val;
      s_op[tid] = op;
    }
    __syncthreads();

    const uint32_t total_pairs = static_cast<uint32_t>(tok_count) * static_cast<uint32_t>(p.Q);
    for (uint32_t item = static_cast<uint32_t>(tid); item < total_pairs; item += kBlockThreads) {
      uint32_t t, q;
      p.div_Q.divmod(item, t, q);
      const uint8_t op = s_op[t];
      if (op == 0u) continue;
      ElemType* ptr =
          logits_ptr + static_cast<int64_t>(s_b[t]) * p.s0 + static_cast<int64_t>(q) * p.s1 + s_tok[t];
      apply_one_elem(ptr, *ptr, (op & kOpRp) != 0u, s_rp[t], (op & kOpSub) != 0u, s_sub[t]);
    }
    pdl_launch_dependents();
    return;
  }

  int32_t search_lo = use_smem_rows ? 0 : r_start;
  int32_t cur_row_end = -1;
  int32_t cur_b = -1;
  RowPenalty cur_cfg{};
  bool cur_mask_eos = false;

  for (int32_t idx = cta_start + tid; idx < cta_end; idx += kBlockThreads) {
    if (idx >= cur_row_end) {
      int32_t r;
      if (use_smem_rows) {
        const int32_t k = upper_bound_smem(s_row_off, search_lo, num_rows, idx) - 1;
        search_lo = k;
        cur_row_end = s_row_off[k + 1];
        r = r_start + k;
      } else {
        r = upper_bound_global(p.row_offsets, search_lo, r_end + 1, idx) - 1;
        search_lo = r;
        cur_row_end = __ldg(p.row_offsets + r + 1);
      }
      cur_b = has_row_ids ? __ldg(p.row_ids + r) : r;
      if (cur_b >= 0 && cur_b < p.B) {
        cur_cfg = load_row_penalty(p, cur_b);
        if constexpr (kFusedEos) {
          cur_mask_eos = (eos_max >= 0) && (__ldg(p.mask_eos + cur_b) != 0u);
        }
      } else {
        cur_cfg.active = false;
        cur_mask_eos = false;
      }
    }
    if (!cur_cfg.active) continue;

    const int32_t tok = __ldg(p.token_ids + idx);
    if (tok < 0 || tok >= p.V) continue;
    const int32_t out_cnt = has_counts ? __ldg(p.token_counts + idx) : 0;
    if (out_cnt < 0) continue;
    const bool do_sub = cur_cfg.do_fp_pp && (out_cnt > 0);
    if (!cur_cfg.do_rp && !do_sub) continue;
    if constexpr (kFusedEos) {
      if (cur_mask_eos && is_eos_token(tok, s_eos, p.E, eos_min, eos_max)) continue;
    }
    const float sub =
        do_sub ? __fadd_rn(__fmul_rn(cur_cfg.fp, static_cast<float>(out_cnt)), cur_cfg.pp) : 0.0f;
    ElemType* base_ptr = logits_ptr + static_cast<int64_t>(cur_b) * p.s0 + tok;
    apply_across_q(base_ptr, p.Q, p.s1, cur_cfg.do_rp, cur_cfg.rp, do_sub, sub);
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
    cudaStream_t stream,
    cudaLaunchAttribute& pdl_attr,
    const PenaltyParams& params) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(static_cast<uint32_t>(kBlockThreads), 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel, params));
}

void RunApplyLogitPenalties(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView row_offsets,
    tvm::ffi::TensorView token_ids,
    tvm::ffi::TensorView token_counts,
    tvm::ffi::TensorView row_ids,
    tvm::ffi::TensorView repetition_penalty,
    tvm::ffi::TensorView frequency_penalty,
    tvm::ffi::TensorView presence_penalty,
    tvm::ffi::TensorView mask_eos,
    tvm::ffi::TensorView eos_token_ids,
    int32_t flags_i32) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;

  constexpr uint8_t kCode = kBf16 ? kDLBfloat : kDLFloat;
  constexpr uint8_t kBits = kBf16 ? 16 : 32;
  TVM_FFI_ICHECK(is_dtype(logits, kCode, kBits));

  const int32_t ndim = logits.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(logits.stride(ndim - 1), 1);

  const int64_t B64 = logits.size(0);
  const int64_t Q64 = (ndim == 3) ? logits.size(1) : 1;
  const int64_t V64 = logits.size(ndim - 1);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_LE(B64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_GE(Q64, 0);
  TVM_FFI_ICHECK_LE(Q64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));

  const int64_t s0 = (B64 > 1) ? logits.stride(0) : 0;
  const int64_t s1 = (ndim == 3 && Q64 > 1) ? logits.stride(1) : 0;
  if (B64 > 1) TVM_FFI_ICHECK_GT(s0, 0);
  if (ndim == 3 && Q64 > 1) TVM_FFI_ICHECK_GT(s1, 0);

  const uint32_t flags = static_cast<uint32_t>(flags_i32);
  const bool has_csr = (flags & kFlagHasCsr) != 0u;
  const bool has_counts = (flags & kFlagHasCounts) != 0u;
  const bool has_row_ids = (flags & kFlagHasRowIds) != 0u;
  const bool has_rp = (flags & kFlagHasRp) != 0u;
  const bool has_fp = (flags & kFlagHasFp) != 0u;
  const bool has_pp = (flags & kFlagHasPp) != 0u;
  const bool has_eos = (flags & kFlagHasEos) != 0u;

  if (B64 == 0 || Q64 == 0 || (!has_csr && !has_eos)) return;

  PenaltyParams params{};
  params.logits = logits.data_ptr();
  params.s0 = s0;
  params.s1 = s1;
  params.B = static_cast<int32_t>(B64);
  params.Q = static_cast<int32_t>(Q64);
  params.V = static_cast<int32_t>(V64);
  params.div_Q = FastDivmodU32::make(static_cast<uint32_t>(params.Q));
  params.flags = flags;

  auto check_same_cuda = [&](const tvm::ffi::TensorView& t) {
    TVM_FFI_ICHECK_EQ(t.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(t.device().device_id, dev_id);
  };

  if (has_csr) {
    check_same_cuda(row_offsets);
    check_same_cuda(token_ids);
    TVM_FFI_ICHECK(is_dtype(row_offsets, kDLInt, 32) && row_offsets.ndim() == 1 &&
                   row_offsets.IsContiguous() && row_offsets.size(0) >= 2 &&
                   row_offsets.size(0) <= static_cast<int64_t>(INT_MAX));
    TVM_FFI_ICHECK(is_dtype(token_ids, kDLInt, 32) && token_ids.ndim() == 1 &&
                   token_ids.IsContiguous() && token_ids.size(0) >= 1 &&
                   token_ids.size(0) <= static_cast<int64_t>(INT_MAX));
    const int64_t Bp64 = row_offsets.size(0) - 1;
    const int64_t N64 = token_ids.size(0);
    params.row_offsets = static_cast<const int32_t*>(row_offsets.data_ptr());
    params.token_ids = static_cast<const int32_t*>(token_ids.data_ptr());
    params.B_p = static_cast<int32_t>(Bp64);
    params.N = static_cast<int32_t>(N64);

    if (has_counts) {
      check_same_cuda(token_counts);
      TVM_FFI_ICHECK(is_dtype(token_counts, kDLInt, 32) && token_counts.ndim() == 1 &&
                     token_counts.IsContiguous() && token_counts.size(0) == N64);
      params.token_counts = static_cast<const int32_t*>(token_counts.data_ptr());
    }
    if (has_row_ids) {
      check_same_cuda(row_ids);
      TVM_FFI_ICHECK(is_dtype(row_ids, kDLInt, 32) && row_ids.ndim() == 1 &&
                     row_ids.IsContiguous() && row_ids.size(0) == Bp64);
      params.row_ids = static_cast<const int32_t*>(row_ids.data_ptr());
    } else {
      TVM_FFI_ICHECK_EQ(Bp64, B64);
    }
    if (has_rp) {
      check_same_cuda(repetition_penalty);
      TVM_FFI_ICHECK(is_dtype(repetition_penalty, kDLFloat, 32) && repetition_penalty.ndim() == 1 &&
                     repetition_penalty.IsContiguous() && repetition_penalty.size(0) == B64);
      params.rp = static_cast<const float*>(repetition_penalty.data_ptr());
    }
    if (has_fp) {
      check_same_cuda(frequency_penalty);
      TVM_FFI_ICHECK(is_dtype(frequency_penalty, kDLFloat, 32) && frequency_penalty.ndim() == 1 &&
                     frequency_penalty.IsContiguous() && frequency_penalty.size(0) == B64);
      params.fp = static_cast<const float*>(frequency_penalty.data_ptr());
    }
    if (has_pp) {
      check_same_cuda(presence_penalty);
      TVM_FFI_ICHECK(is_dtype(presence_penalty, kDLFloat, 32) && presence_penalty.ndim() == 1 &&
                     presence_penalty.IsContiguous() && presence_penalty.size(0) == B64);
      params.pp = static_cast<const float*>(presence_penalty.data_ptr());
    }

    const int32_t min_tok =
        (params.Q > 1 && params.Q <= kMaxCoopQ)
            ? ((kBlockThreads + params.Q - 1) / params.Q)
            : kBlockThreads;
    params.min_tok_chunk = (min_tok < 1) ? 1 : min_tok;
    const int64_t need_ctas = (N64 + params.min_tok_chunk - 1) / params.min_tok_chunk;
    params.grid_csr =
        (need_ctas > kMaxCsrCtas) ? kMaxCsrCtas : static_cast<int32_t>(need_ctas < 1 ? 1 : need_ctas);
  }

  if (has_eos) {
    check_same_cuda(mask_eos);
    check_same_cuda(eos_token_ids);
    TVM_FFI_ICHECK((is_dtype(mask_eos, kDLUInt, 8) || is_dtype(mask_eos, kDLBool, 8)) &&
                   mask_eos.ndim() == 1 && mask_eos.IsContiguous() && mask_eos.size(0) == B64);
    TVM_FFI_ICHECK(is_dtype(eos_token_ids, kDLInt, 32) && eos_token_ids.ndim() == 1 &&
                   eos_token_ids.IsContiguous() && eos_token_ids.size(0) >= 1 &&
                   eos_token_ids.size(0) <= static_cast<int64_t>(INT_MAX));
    params.mask_eos = static_cast<const uint8_t*>(mask_eos.data_ptr());
    params.eos_token_ids = static_cast<const int32_t*>(eos_token_ids.data_ptr());
    params.E = static_cast<int32_t>(eos_token_ids.size(0));
    params.div_E = FastDivmodU32::make(static_cast<uint32_t>(params.E));

    const int64_t total_eos = B64 * Q64 * params.E;
    const int64_t eos_ctas = (total_eos + kBlockThreads - 1) / kBlockThreads;
    params.grid_eos =
        (eos_ctas > kMaxEosCtas) ? kMaxEosCtas : static_cast<int32_t>(eos_ctas < 1 ? 1 : eos_ctas);
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  if (has_csr && has_eos && params.E <= kMaxFusedEos) {
    // Race-free single-launch fusion (cudaGraphGetNodes == 1).
    const dim3 grid(static_cast<uint32_t>(params.grid_csr + params.grid_eos), 1u, 1u);
    launch_pdl(logit_penalties_csr_kernel<true>, grid, stream, pdl_attr, params);
    return;
  }

  if (has_csr) {
    const dim3 grid(static_cast<uint32_t>(params.grid_csr), 1u, 1u);
    launch_pdl(logit_penalties_csr_kernel<false>, grid, stream, pdl_attr, params);
  }

  if (has_eos) {
    if (params.E <= kMaxFusedEos) {
      const dim3 grid(static_cast<uint32_t>(params.grid_eos), 1u, 1u);
      launch_pdl(logit_penalties_eos_small_kernel, grid, stream, pdl_attr, params);
    } else {
      const int64_t BQ = B64 * Q64;
      const int64_t e_blocks64 = (static_cast<int64_t>(params.E) + kBlockThreads - 1) / kBlockThreads;
      const int32_t grid_e =
          (e_blocks64 > kMaxEosCtas) ? kMaxEosCtas : static_cast<int32_t>(e_blocks64);
      const int32_t max_bq = (kMaxEosCtas / grid_e > 1) ? (kMaxEosCtas / grid_e) : 1;
      const int32_t grid_bq = (BQ < max_bq) ? static_cast<int32_t>(BQ) : max_bq;
      const dim3 grid(static_cast<uint32_t>(grid_bq), static_cast<uint32_t>(grid_e), 1u);
      launch_pdl(logit_penalties_eos_large_kernel, grid, stream, pdl_attr, params);
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunApplyLogitPenalties);
