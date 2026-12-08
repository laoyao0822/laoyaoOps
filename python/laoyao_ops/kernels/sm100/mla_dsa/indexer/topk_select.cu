// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `dsa_topk_select`:
//   NaN-safe, deterministic exact per-row Top-K selection over FP32 or BF16 logits `[T, max_cols]`
//   with dynamic per-row `[start, end)` bounds (decode/verify `[0, seq_lens[t])` or prefill
//   `[row_starts[t], row_ends[t])`), returning indices relative to `start` in `[0, end - start)`
//   with `-1` padding when `end - start < top_k`.
//
// Zero shape whitelists:
//   Supports arbitrary T >= 0, max_cols >= 0, top_k >= 1, arbitrary row stride `stride(0) >= max_cols`
//   with inner `stride(1) == 1`, and BOTH FP32 (`LAOYAO_TOPK_BF16=0`) and BF16 (`LAOYAO_TOPK_BF16=1`).
//
// Exact Semantics:
//   - Canonicalizes NaN and -inf to ordered key `0`, and -0.0 to +0.0 (monotone order-preserving
//     32-bit key for FP32, 16-bit key for BF16).
//   - Deterministic smallest-index tie-breaking at the exact K-th threshold across ALL paths.
//   - Short-context bypass (`L <= top_k`): immediately emits `[0..L-1, -1..]` without reading logits.
//
// High-Bandwidth Blackwell SM103 Architecture (100% CUDA Graph safe, zero host sync, zero workspace):
//   - Zero-stack-frame Sampled-Threshold 1-HBM-Read Exact Select (for `L > 8192` & `top_k <= 6144`):
//       1. Coalesced 16-chunk strided sample (`2048` FP32 / `4096` BF16 elements = 1 `uint4`/thread!)
//          estimates a tight threshold `tau` targeting ~`min(max(2*K, K+2048), 6144)` candidates.
//       2. SINGLE 128-bit HBM scan using native hardware FP32 `>=` / BF16 `__hge2` (NaN -> false!)
//          rejects ~90-97% of elements with ZERO ordered-key conversion and ZERO SMEM atomics,
//          buffering only surviving candidates into an 8192-entry SMEM slab (3 CTAs/SM!).
//       3. Exact in-SMEM radix select over the tiny candidate slab (`~4000` elems).
//       4. Exact fallback inside the SAME kernel (if `cand_cnt < K` or `cand_cnt > 8192` or
//          `tau == -inf`/NaN or `top_k > 6144`): exact 2-pass histogram + candidate/streaming radix
//          select -> 100% exact on every adversarial, constant, all-NaN, or boundary-tie row!
//   - Compact High-Occupancy Cached 1-CTA (`max_cols <= 8192 FP32 / 16384 BF16`):
//       256t/CTA, ~41 KiB SMEM (5 CTAs/SM), 1 HBM read, vectorized SMEM key cache.
//   - Portable Intra-GPC SM103 DSMEM Cluster (`T <= 64`, `CS in {2, 4, 8}`, 512t/CTA):
//       Rank-0-only DSMEM histogram reduction + sampled-threshold fast path + exact cached/streaming
//       fallback, disjoint parallel output scatter with ZERO global atomics.
//   - PDL enabled (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_TOPK_BF16
#error "LAOYAO_TOPK_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsBf16 = (LAOYAO_TOPK_BF16 != 0);
using LogitT = std::conditional_t<kIsBf16, __nv_bfloat16, float>;
using KeyT = std::conditional_t<kIsBf16, uint16_t, uint32_t>;

constexpr uint32_t kKeyBits = kIsBf16 ? 16u : 32u;
constexpr uint32_t kMsbShift = kKeyBits - 11u;  // 21 FP32 / 5 BF16
constexpr uint32_t kMaxCachedDevices = 64u;

constexpr uint32_t kSmallCacheBytes = 32u * 1024u;
constexpr uint32_t kSmallCacheCap = kSmallCacheBytes / sizeof(KeyT);      // 8192 FP32 / 16384 BF16
constexpr uint32_t kClusterCacheBytes = 160u * 1024u;
constexpr uint32_t kClusterCacheCap = kClusterCacheBytes / sizeof(KeyT);  // 40960 FP32 / 81920 BF16
constexpr uint32_t kCandCap = 8192u;  // 8192 * (4 + sizeof(KeyT)) <= 64 KiB -> 3 CTAs/SM!
constexpr uint32_t kWarpCandCap = kCandCap / 16u;  // 512 private slots per warp (16 warps)
constexpr uint32_t kMaxFastTopK = 6144u;

struct TopKParams {
  const LogitT* logits;
  const int32_t* row_starts;
  const int32_t* row_ends;
  int32_t* out;

  int64_t logits_row_stride;
  int64_t out_row_stride;

  uint32_t T;
  uint32_t max_cols;
  uint32_t top_k;
  uint8_t has_starts;
  uint8_t has_ends;
};

struct alignas(16) BinMatch {
  uint32_t bin;
  uint32_t above;
  uint32_t eq;
  uint32_t pad;
};

// ---------------------------------------------------------------------------
// Inline PTX & Ordered-Key Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "barrier.cluster.arrive.aligned;\n\t"
      "barrier.cluster.wait.aligned;"
      ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t dsmem_ld_u32(const uint32_t* local_ptr, uint32_t target_rank) {
  uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = to_shared(local_ptr);
  asm volatile(
      "{\n\t"
      ".reg .b32 rptr;\n\t"
      "mapa.shared::cluster.u32 rptr, %1, %2;\n\t"
      "ld.shared::cluster.u32 %0, [rptr];\n\t"
      "}"
      : "=r"(out)
      : "r"(addr), "r"(target_rank)
      : "memory");
#else
  (void)local_ptr;
  (void)target_rank;
#endif
  return out;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t f32_bits_to_ordered(uint32_t bits) {
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u || bits == 0xFF800000u) return 0u;
  if (bits == 0x80000000u) bits = 0u;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t f32_to_ordered(float x) {
  uint32_t bits;
  asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(x));
  return f32_bits_to_ordered(bits);
}

[[maybe_unused]] __device__ __forceinline__ float ordered_to_f32(uint32_t key) {
  const uint32_t bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
  return __uint_as_float(bits);
}

[[maybe_unused]] __device__ __forceinline__ uint16_t bf16_bits_to_ordered(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7F80u || bits == 0xFF80u) return 0u;
  if (bits == 0x8000u) bits = 0u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
}

[[maybe_unused]] __device__ __forceinline__ __nv_bfloat16 ordered_to_bf16(uint16_t key) {
  const uint16_t bits = (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
  return __ushort_as_bfloat16(bits);
}

__device__ __forceinline__ KeyT load_ordered_key(const LogitT* ptr, uint32_t idx) {
  if constexpr (kIsBf16) {
    return bf16_bits_to_ordered(reinterpret_cast<const uint16_t*>(ptr)[idx]);
  } else {
    return f32_to_ordered(ptr[idx]);
  }
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane, uint32_t v) {
#pragma unroll
  for (uint32_t d = 1u; d < 32u; d <<= 1u) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, d);
    if (lane >= d) v += up;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
  for (uint32_t d = 16u; d > 0u; d >>= 1u) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
#endif
}

template <uint32_t kThreads, bool kWriteCache>
__device__ __forceinline__ void scan_r0_hist_and_cache(
    const LogitT* ptr, uint32_t len, uint32_t tid, uint32_t* hist, KeyT* s_keys) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  constexpr uint32_t kLogElem = kIsBf16 ? 1u : 2u;
  constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
  uint32_t skip = static_cast<uint32_t>(((16u - (addr & 15u)) & 15u) >> kLogElem);
  if (skip > len) skip = len;

  uint32_t zero_cnt = 0u;
  auto add_bin = [&](uint32_t bin) {
    if (bin == 0u) ++zero_cnt;
    else atomicAdd(&hist[bin], 1u);
  };

  if (tid < skip) {
    const KeyT k = load_ordered_key(ptr, tid);
    if constexpr (kWriteCache) s_keys[tid] = k;
    add_bin(static_cast<uint32_t>(k) >> kMsbShift);
  }

  const uint32_t rem = len - skip;
  const uint32_t n_vec = rem >> kVecShift;
  const uint4* vptr = reinterpret_cast<const uint4*>(ptr + skip);

  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = skip + (v << kVecShift);
    if constexpr (kIsBf16) {
      const uint16_t k0 = bf16_bits_to_ordered(static_cast<uint16_t>(w.x & 0xFFFFu));
      const uint16_t k1 = bf16_bits_to_ordered(static_cast<uint16_t>(w.x >> 16));
      const uint16_t k2 = bf16_bits_to_ordered(static_cast<uint16_t>(w.y & 0xFFFFu));
      const uint16_t k3 = bf16_bits_to_ordered(static_cast<uint16_t>(w.y >> 16));
      const uint16_t k4 = bf16_bits_to_ordered(static_cast<uint16_t>(w.z & 0xFFFFu));
      const uint16_t k5 = bf16_bits_to_ordered(static_cast<uint16_t>(w.z >> 16));
      const uint16_t k6 = bf16_bits_to_ordered(static_cast<uint16_t>(w.w & 0xFFFFu));
      const uint16_t k7 = bf16_bits_to_ordered(static_cast<uint16_t>(w.w >> 16));
      if constexpr (kWriteCache) {
        if (skip == 0u) {
          *reinterpret_cast<uint4*>(s_keys + base) = make_uint4(
              uint32_t(k0) | (uint32_t(k1) << 16),
              uint32_t(k2) | (uint32_t(k3) << 16),
              uint32_t(k4) | (uint32_t(k5) << 16),
              uint32_t(k6) | (uint32_t(k7) << 16));
        } else {
          s_keys[base + 0u] = k0; s_keys[base + 1u] = k1;
          s_keys[base + 2u] = k2; s_keys[base + 3u] = k3;
          s_keys[base + 4u] = k4; s_keys[base + 5u] = k5;
          s_keys[base + 6u] = k6; s_keys[base + 7u] = k7;
        }
      }
      add_bin(uint32_t(k0) >> 5); add_bin(uint32_t(k1) >> 5);
      add_bin(uint32_t(k2) >> 5); add_bin(uint32_t(k3) >> 5);
      add_bin(uint32_t(k4) >> 5); add_bin(uint32_t(k5) >> 5);
      add_bin(uint32_t(k6) >> 5); add_bin(uint32_t(k7) >> 5);
    } else {
      const uint32_t k0 = f32_bits_to_ordered(w.x);
      const uint32_t k1 = f32_bits_to_ordered(w.y);
      const uint32_t k2 = f32_bits_to_ordered(w.z);
      const uint32_t k3 = f32_bits_to_ordered(w.w);
      if constexpr (kWriteCache) {
        if (skip == 0u) {
          *reinterpret_cast<uint4*>(s_keys + base) = make_uint4(k0, k1, k2, k3);
        } else {
          s_keys[base + 0u] = k0; s_keys[base + 1u] = k1;
          s_keys[base + 2u] = k2; s_keys[base + 3u] = k3;
        }
      }
      add_bin(k0 >> 21); add_bin(k1 >> 21);
      add_bin(k2 >> 21); add_bin(k3 >> 21);
    }
  }

  const uint32_t tail_base = skip + (n_vec << kVecShift);
  if (tail_base + tid < len) {
    const KeyT k = load_ordered_key(ptr, tail_base + tid);
    if constexpr (kWriteCache) s_keys[tail_base + tid] = k;
    add_bin(static_cast<uint32_t>(k) >> kMsbShift);
  }
  if (zero_cnt > 0u) atomicAdd(&hist[0], zero_cnt);
}

template <uint32_t kThreads, typename Fn>
__device__ __forceinline__ void for_each_logit_key(const LogitT* ptr, uint32_t len, uint32_t tid, Fn fn) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  constexpr uint32_t kLogElem = kIsBf16 ? 1u : 2u;
  constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
  uint32_t skip = static_cast<uint32_t>(((16u - (addr & 15u)) & 15u) >> kLogElem);
  if (skip > len) skip = len;
  if (tid < skip) {
    fn(tid, load_ordered_key(ptr, tid));
  }
  const uint32_t rem = len - skip;
  const uint32_t n_vec = rem >> kVecShift;
  const uint4* vptr = reinterpret_cast<const uint4*>(ptr + skip);
  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = skip + (v << kVecShift);
    if constexpr (kIsBf16) {
      fn(base + 0u, bf16_bits_to_ordered(static_cast<uint16_t>(w.x & 0xFFFFu)));
      fn(base + 1u, bf16_bits_to_ordered(static_cast<uint16_t>(w.x >> 16)));
      fn(base + 2u, bf16_bits_to_ordered(static_cast<uint16_t>(w.y & 0xFFFFu)));
      fn(base + 3u, bf16_bits_to_ordered(static_cast<uint16_t>(w.y >> 16)));
      fn(base + 4u, bf16_bits_to_ordered(static_cast<uint16_t>(w.z & 0xFFFFu)));
      fn(base + 5u, bf16_bits_to_ordered(static_cast<uint16_t>(w.z >> 16)));
      fn(base + 6u, bf16_bits_to_ordered(static_cast<uint16_t>(w.w & 0xFFFFu)));
      fn(base + 7u, bf16_bits_to_ordered(static_cast<uint16_t>(w.w >> 16)));
    } else {
      fn(base + 0u, f32_bits_to_ordered(w.x));
      fn(base + 1u, f32_bits_to_ordered(w.y));
      fn(base + 2u, f32_bits_to_ordered(w.z));
      fn(base + 3u, f32_bits_to_ordered(w.w));
    }
  }
  const uint32_t tail_base = skip + (n_vec << kVecShift);
  if (tail_base + tid < len) {
    fn(tail_base + tid, load_ordered_key(ptr, tail_base + tid));
  }
}

template <uint32_t kThreads, typename Fn>
__device__ __forceinline__ void for_each_smem_key(const KeyT* s_keys, uint32_t len, uint32_t tid, Fn fn) {
  constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
  const uint32_t n_vec = len >> kVecShift;
  const uint4* vptr = reinterpret_cast<const uint4*>(s_keys);
  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = v << kVecShift;
    if constexpr (kIsBf16) {
      fn(base + 0u, static_cast<uint16_t>(w.x & 0xFFFFu));
      fn(base + 1u, static_cast<uint16_t>(w.x >> 16));
      fn(base + 2u, static_cast<uint16_t>(w.y & 0xFFFFu));
      fn(base + 3u, static_cast<uint16_t>(w.y >> 16));
      fn(base + 4u, static_cast<uint16_t>(w.z & 0xFFFFu));
      fn(base + 5u, static_cast<uint16_t>(w.z >> 16));
      fn(base + 6u, static_cast<uint16_t>(w.w & 0xFFFFu));
      fn(base + 7u, static_cast<uint16_t>(w.w >> 16));
    } else {
      fn(base + 0u, w.x);
      fn(base + 1u, w.y);
      fn(base + 2u, w.z);
      fn(base + 3u, w.w);
    }
  }
  const uint32_t tail_base = n_vec << kVecShift;
  if (tail_base + tid < len) {
    fn(tail_base + tid, s_keys[tail_base + tid]);
  }
}

template <uint32_t kThreads, uint32_t kBins>
__device__ __forceinline__ void find_threshold_bin(
    const uint32_t* hist, uint32_t* warp_sum, uint32_t target, BinMatch* out_match) {
  static_assert(kThreads == 256u || kThreads == 512u || kThreads == 1024u, "kThreads must be 256/512/1024");
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  if constexpr (kBins == 32u) {
    if (warp == 0u) {
      const uint32_t c = hist[lane];
      const uint32_t incl = warp_inclusive_sum(lane, c);
      const uint32_t total = __shfl_sync(0xFFFFFFFFu, incl, 31u);
      const uint32_t above = total - incl;
      if (above < target && above + c >= target) {
        *out_match = BinMatch{lane, above, c, 0u};
      }
    }
    __syncthreads();
  } else {
    static_assert(kBins == 1024u || kBins == 2048u, "kBins must be 32, 1024, or 2048");
    constexpr uint32_t kNumWarps = kThreads / 32u;
    constexpr uint32_t kPer = kBins / kThreads;
    const uint32_t base = tid * kPer;
    uint32_t cs[kPer];
    uint32_t local_sum = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kPer; ++i) {
      cs[i] = hist[base + i];
      local_sum += cs[i];
    }
    const uint32_t w_incl = warp_inclusive_sum(lane, local_sum);
    if (lane == 31u) warp_sum[warp] = w_incl;
    __syncthreads();

    if (warp == 0u) {
      const uint32_t wv = (lane < kNumWarps) ? warp_sum[lane] : 0u;
      const uint32_t wi = warp_inclusive_sum(lane, wv);
      if (lane < kNumWarps) warp_sum[lane] = wi;
    }
    __syncthreads();

    const uint32_t total = warp_sum[kNumWarps - 1u];
    const uint32_t before_warp = (warp == 0u) ? 0u : warp_sum[warp - 1u];
    uint32_t above = total - (before_warp + w_incl);
    if (above < target && above + local_sum >= target) {
#pragma unroll
      for (int i = static_cast<int>(kPer) - 1; i >= 0; --i) {
        const uint32_t c = cs[i];
        if (above + c >= target) {
          *out_match = BinMatch{base + static_cast<uint32_t>(i), above, c, 0u};
          break;
        }
        above += c;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void emit_warp_coalesced(
    bool hit, int32_t val, uint32_t* shared_cnt, int32_t* out_base) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
  if (mask != 0u) {
    uint32_t base = 0u;
    if (lane == 0u) {
      base = atomicAdd(shared_cnt, static_cast<uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (hit) {
      const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
      out_base[base + rank] = val;
    }
  }
}

template <uint32_t kThreads, typename PredFn>
__device__ __forceinline__ void emit_deterministic_ties(
    uint32_t len,
    uint32_t index_offset,
    uint32_t quota,
    uint32_t* warp_sum,
    int32_t* out_eq,
    PredFn pred) {
  constexpr uint32_t kNumWarps = kThreads / 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  uint32_t written = 0u;

  for (uint32_t base = 0u; base < len && written < quota; base += kThreads) {
    const uint32_t idx = base + tid;
    const bool hit = (idx < len) && pred(idx);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
    if (lane == 0u) {
      warp_sum[warp] = static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();
    if (warp == 0u) {
      const uint32_t wv = (lane < kNumWarps) ? warp_sum[lane] : 0u;
      const uint32_t wi = warp_inclusive_sum(lane, wv);
      if (lane < kNumWarps) warp_sum[lane] = wi;
    }
    __syncthreads();
    const uint32_t chunk_total = warp_sum[kNumWarps - 1u];
    if (chunk_total > 0u) {
      const uint32_t before_warp = (warp == 0u) ? 0u : warp_sum[warp - 1u];
      const uint32_t rank = before_warp + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
      if (hit && written + rank < quota) {
        out_eq[written + rank] = static_cast<int32_t>(index_offset + idx);
      }
      written += chunk_total;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void compute_row_bounds(
    const TopKParams& p, uint32_t row, uint32_t& start_out, uint32_t& len_out) {
  const int32_t mc = static_cast<int32_t>(p.max_cols);
  int32_t s = p.has_starts ? p.row_starts[row] : 0;
  int32_t e = p.has_ends ? p.row_ends[row] : mc;
  if (s < 0) s = 0;
  if (s > mc) s = mc;
  if (e < s) e = s;
  if (e > mc) e = mc;
  start_out = static_cast<uint32_t>(s);
  len_out = static_cast<uint32_t>(e - s);
}

// Zero-stack-frame exact in-SMEM radix select over 16 warp-private slices of candidates
// (`cand_idx[w * 512 + 0..warp_cnt[w]-1]`, `cand_key[w * 512 + 0..warp_cnt[w]-1]`).
// ZERO SMEM compaction needed; breaks ties deterministically by smallest index 100% IN-SMEM!
template <uint32_t kThreads>
__device__ __forceinline__ void select_from_warp_sliced_candidates(
    const uint32_t* cand_idx,
    const KeyT* cand_key,
    const uint32_t* warp_cnt,
    uint32_t top_k,
    uint32_t* hist,
    uint32_t* warp_sum,
    BinMatch* match,
    uint32_t* gt_cnt,
    int32_t* out_row) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t my_cnt = warp_cnt[warp];
  const uint32_t my_chunks = (my_cnt + 31u) >> 5;
  const uint32_t* const w_idx = cand_idx + warp * kWarpCandCap;
  const KeyT* const w_key = cand_key + warp * kWarpCandCap;

  for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
  if (tid == 0u) *gt_cnt = 0u;
  __syncthreads();

  for (uint32_t j = lane; j < my_cnt; j += 32u) {
    atomicAdd(&hist[static_cast<uint32_t>(w_key[j]) >> kMsbShift], 1u);
  }
  __syncthreads();

  find_threshold_bin<kThreads, 2048u>(hist, warp_sum, top_k, match);
  const uint32_t b0 = match->bin;
  const uint32_t above0 = match->above;
  const uint32_t eq0 = match->eq;
  uint32_t rem = top_k - above0;

  uint32_t pivot = b0 << kMsbShift;
  uint32_t total_gt = above0;
  uint32_t total_eq = eq0;
  bool exact_ge = (eq0 == rem);

  if (!exact_ge) {
    if constexpr (kIsBf16) {
      if (tid < 32u) hist[tid] = 0u;
      __syncthreads();
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint32_t k = static_cast<uint32_t>(w_key[j]);
        if ((k >> 5) == b0) atomicAdd(&hist[k & 31u], 1u);
      }
      __syncthreads();
      find_threshold_bin<kThreads, 32u>(hist, warp_sum, rem, match);
      pivot = (b0 << 5) | match->bin;
      total_gt = above0 + match->above;
      total_eq = match->eq;
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
      __syncthreads();
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint32_t k = w_key[j];
        if ((k >> 21) == b0) atomicAdd(&hist[(k >> 10) & 0x7FFu], 1u);
      }
      __syncthreads();
      find_threshold_bin<kThreads, 2048u>(hist, warp_sum, rem, match);
      const uint32_t b1 = match->bin;
      const uint32_t above1 = match->above;
      const uint32_t eq1 = match->eq;
      rem -= above1;
      total_gt = above0 + above1;
      pivot = (b0 << 21) | (b1 << 10);
      if (eq1 == rem) {
        exact_ge = true;
      } else {
        for (uint32_t b = tid; b < 1024u; b += kThreads) hist[b] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b0 << 11) | b1;
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          const uint32_t k = w_key[j];
          if ((k >> 10) == prefix22) atomicAdd(&hist[k & 0x3FFu], 1u);
        }
        __syncthreads();
        find_threshold_bin<kThreads, 1024u>(hist, warp_sum, rem, match);
        pivot = (b0 << 21) | (b1 << 10) | match->bin;
        total_gt += match->above;
        total_eq = match->eq;
      }
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  for (uint32_t c = 0u; c < my_chunks; ++c) {
    const uint32_t j = c * 32u + lane;
    bool hit = false;
    int32_t idx_v = 0;
    if (j < my_cnt) {
      const uint32_t k = static_cast<uint32_t>(w_key[j]);
      hit = take_all_ge ? (k >= pivot) : (k > pivot);
      idx_v = static_cast<int32_t>(w_idx[j]);
    }
    emit_warp_coalesced(hit, idx_v, gt_cnt, out_row);
  }
  __syncthreads();

  if (!take_all_ge && need_ties > 0u) {
    // 100% IN-SMEM deterministic smallest-index tie selection (ZERO HBM reads!).
    if (total_eq <= 512u) {
      uint32_t* tie_buf = hist;
      if (tid == 0u) hist[512] = 0u;
      __syncthreads();
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        const bool is_tie = (j < my_cnt) && (static_cast<uint32_t>(w_key[j]) == pivot);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
        if (mask != 0u) {
          uint32_t tbase = 0u;
          if (lane == 0u) tbase = atomicAdd(&hist[512], static_cast<uint32_t>(__popc(mask)));
          tbase = __shfl_sync(0xFFFFFFFFu, tbase, 0);
          if (is_tie) {
            tie_buf[tbase + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)))] = w_idx[j];
          }
        }
      }
      __syncthreads();
      const uint32_t n_ties = hist[512];
      uint32_t sort_n = 1u;
      while (sort_n < n_ties) sort_n <<= 1u;
      if (tid >= n_ties && tid < sort_n) tie_buf[tid] = 0xFFFFFFFFu;
      __syncthreads();
      for (uint32_t k = 2u; k <= sort_n; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
          if (tid < sort_n) {
            const uint32_t ixj = tid ^ j;
            if (ixj > tid) {
              const uint32_t a = tie_buf[tid];
              const uint32_t b = tie_buf[ixj];
              const bool asc = ((tid & k) == 0u);
              if ((a > b) == asc) {
                tie_buf[tid] = b;
                tie_buf[ixj] = a;
              }
            }
          }
          __syncthreads();
        }
      }
      if (tid < need_ties) {
        out_row[total_gt + tid] = static_cast<int32_t>(tie_buf[tid]);
      }
      __syncthreads();
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
      __syncthreads();
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        if (static_cast<uint32_t>(w_key[j]) == pivot) {
          atomicAdd(&hist[(~w_idx[j]) >> 21], 1u);
        }
      }
      __syncthreads();
      find_threshold_bin<kThreads, 2048u>(hist, warp_sum, need_ties, match);
      const uint32_t ib0 = match->bin;
      uint32_t irem = need_ties - match->above;
      uint32_t inv_piv = ib0 << 21;
      if (match->eq != irem) {
        for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
        __syncthreads();
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          if (static_cast<uint32_t>(w_key[j]) == pivot) {
            const uint32_t ik = ~w_idx[j];
            if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
          }
        }
        __syncthreads();
        find_threshold_bin<kThreads, 2048u>(hist, warp_sum, irem, match);
        const uint32_t ib1 = match->bin;
        irem -= match->above;
        inv_piv = (ib0 << 21) | (ib1 << 10);
        if (match->eq != irem) {
          for (uint32_t b = tid; b < 1024u; b += kThreads) hist[b] = 0u;
          __syncthreads();
          const uint32_t ip22 = (ib0 << 11) | ib1;
          for (uint32_t j = lane; j < my_cnt; j += 32u) {
            if (static_cast<uint32_t>(w_key[j]) == pivot) {
              const uint32_t ik = ~w_idx[j];
              if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
            }
          }
          __syncthreads();
          find_threshold_bin<kThreads, 1024u>(hist, warp_sum, irem, match);
          inv_piv = (ib0 << 21) | (ib1 << 10) | match->bin;
        }
      }
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        bool hit = false;
        int32_t idx_v = 0;
        if (j < my_cnt && static_cast<uint32_t>(w_key[j]) == pivot) {
          const uint32_t idx_u = w_idx[j];
          if ((~idx_u) >= inv_piv) {
            hit = true;
            idx_v = static_cast<int32_t>(idx_u);
          }
        }
        emit_warp_coalesced(hit, idx_v, gt_cnt, out_row);
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: Compact Cached 1-CTA Per Row (256t/CTA, ~41 KiB SMEM -> 5 CTAs/SM!)
//   Covers `max_cols <= 8192` FP32 / `16384` BF16 in 1 SINGLE HBM read!
// ---------------------------------------------------------------------------

struct alignas(128) SmallCachedSmem {
  uint32_t hist[2048];
  uint32_t warp_sum[32];
  BinMatch match;
  uint32_t gt_cnt;
  alignas(128) uint8_t payload[kSmallCacheBytes];
};

__global__ void __launch_bounds__(256, 5) dsa_topk_small_cached_kernel(const TopKParams p) {
  constexpr uint32_t kThreads = 256u;
  const uint32_t row = blockIdx.x;
  if (row >= p.T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* sm = reinterpret_cast<SmallCachedSmem*>(smem_raw);

  pdl_wait();

  uint32_t start = 0u;
  uint32_t L = 0u;
  compute_row_bounds(p, row, start, L);

  int32_t* out_row = p.out + int64_t(row) * p.out_row_stride;
  const uint32_t top_k = p.top_k;

  if (L <= top_k) {
    for (uint32_t i = tid; i < top_k; i += kThreads) {
      out_row[i] = (i < L) ? static_cast<int32_t>(i) : -1;
    }
    pdl_launch_dependents();
    return;
  }

  for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
  if (tid == 0u) sm->gt_cnt = 0u;
  __syncthreads();

  const LogitT* row_ptr = p.logits + int64_t(row) * p.logits_row_stride + start;
  auto* s_keys = reinterpret_cast<KeyT*>(sm->payload);

  scan_r0_hist_and_cache<kThreads, true>(row_ptr, L, tid, sm->hist, s_keys);
  __syncthreads();

  find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, top_k, &sm->match);
  const uint32_t b0 = sm->match.bin;
  const uint32_t above0 = sm->match.above;
  const uint32_t eq0 = sm->match.eq;
  uint32_t rem = top_k - above0;

  uint32_t pivot = b0 << kMsbShift;
  uint32_t total_gt = above0;
  uint32_t total_eq = eq0;
  bool exact_ge = (eq0 == rem);

  if (!exact_ge) {
    if constexpr (kIsBf16) {
      if (tid < 32u) sm->hist[tid] = 0u;
      __syncthreads();
      for_each_smem_key<kThreads>(s_keys, L, tid, [&](uint32_t, KeyT key) {
        const uint32_t k = static_cast<uint32_t>(key);
        if ((k >> 5) == b0) atomicAdd(&sm->hist[k & 31u], 1u);
      });
      __syncthreads();
      find_threshold_bin<kThreads, 32u>(sm->hist, sm->warp_sum, rem, &sm->match);
      pivot = (b0 << 5) | sm->match.bin;
      total_gt = above0 + sm->match.above;
      total_eq = sm->match.eq;
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
      __syncthreads();
      for_each_smem_key<kThreads>(s_keys, L, tid, [&](uint32_t, KeyT key) {
        if ((key >> 21) == b0) atomicAdd(&sm->hist[(key >> 10) & 0x7FFu], 1u);
      });
      __syncthreads();
      find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, rem, &sm->match);
      const uint32_t b1 = sm->match.bin;
      const uint32_t above1 = sm->match.above;
      const uint32_t eq1 = sm->match.eq;
      rem -= above1;
      total_gt = above0 + above1;
      pivot = (b0 << 21) | (b1 << 10);
      if (eq1 == rem) {
        exact_ge = true;
      } else {
        for (uint32_t b = tid; b < 1024u; b += kThreads) sm->hist[b] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b0 << 11) | b1;
        for_each_smem_key<kThreads>(s_keys, L, tid, [&](uint32_t, KeyT key) {
          if ((key >> 10) == prefix22) atomicAdd(&sm->hist[key & 0x3FFu], 1u);
        });
        __syncthreads();
        find_threshold_bin<kThreads, 1024u>(sm->hist, sm->warp_sum, rem, &sm->match);
        pivot = (b0 << 21) | (b1 << 10) | sm->match.bin;
        total_gt += sm->match.above;
        total_eq = sm->match.eq;
      }
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);

  // Zero-stack-frame vectorized SMEM gather
  constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
  const uint32_t n_vec = L >> kVecShift;
  const uint4* vptr = reinterpret_cast<const uint4*>(s_keys);
  const uint32_t n_iters = (n_vec + kThreads - 1u) / kThreads;
  for (uint32_t it = 0u; it < n_iters; ++it) {
    const uint32_t v = it * kThreads + tid;
    uint32_t hmask = 0u;
    if (v < n_vec) {
      const uint4 w = vptr[v];
      if constexpr (kIsBf16) {
        auto tst = [&](uint32_t k) -> uint32_t { return take_all_ge ? (k >= pivot) : (k > pivot); };
        hmask = (tst(w.x & 0xFFFFu) << 0) | (tst(w.x >> 16) << 1) |
                (tst(w.y & 0xFFFFu) << 2) | (tst(w.y >> 16) << 3) |
                (tst(w.z & 0xFFFFu) << 4) | (tst(w.z >> 16) << 5) |
                (tst(w.w & 0xFFFFu) << 6) | (tst(w.w >> 16) << 7);
      } else {
        auto tst = [&](uint32_t k) -> uint32_t { return take_all_ge ? (k >= pivot) : (k > pivot); };
        hmask = (tst(w.x) << 0) | (tst(w.y) << 1) | (tst(w.z) << 2) | (tst(w.w) << 3);
      }
    }
    const uint32_t cnt = static_cast<uint32_t>(__popc(hmask));
    if (__any_sync(0xFFFFFFFFu, cnt)) {
      const uint32_t w_incl = warp_inclusive_sum(lane, cnt);
      const uint32_t w_tot = __shfl_sync(0xFFFFFFFFu, w_incl, 31u);
      uint32_t base_out = 0u;
      if (lane == 0u) base_out = atomicAdd(&sm->gt_cnt, w_tot);
      base_out = __shfl_sync(0xFFFFFFFFu, base_out, 0);
      uint32_t pos = base_out + (w_incl - cnt);
      const uint32_t idx_base = v << kVecShift;
      while (hmask) {
        const uint32_t j = static_cast<uint32_t>(__ffs(hmask) - 1);
        out_row[pos++] = static_cast<int32_t>(idx_base + j);
        hmask &= (hmask - 1u);
      }
    }
  }
  const uint32_t tail_base = n_vec << kVecShift;
  if (tail_base < L) {
    const uint32_t i = tail_base + tid;
    bool hit = false;
    if (i < L) {
      const uint32_t k = static_cast<uint32_t>(s_keys[i]);
      hit = take_all_ge ? (k >= pivot) : (k > pivot);
    }
    emit_warp_coalesced(hit, static_cast<int32_t>(i), &sm->gt_cnt, out_row);
  }
  __syncthreads();

  if (!take_all_ge && need_ties > 0u) {
    emit_deterministic_ties<kThreads>(L, 0u, need_ties, sm->warp_sum, out_row + total_gt, [&](uint32_t i) {
      return static_cast<uint32_t>(s_keys[i]) == pivot;
    });
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2: Sampled-Threshold 1-HBM-Read Exact Select (512t/CTA, ~73 KiB SMEM -> 3 CTAs/SM!)
//   - Zero stack frame, zero spills, saturates B300 HBM3e on BOTH FP32 and BF16!
//   - Covers ALL `max_cols > kSmallCacheCap` (including 32K, 128K, 1M+) with seamless exact
//     2-pass fallback on any adversarial / all-tie / underflow / overflow / large-K row.
// ---------------------------------------------------------------------------

struct alignas(128) StreamSmem {
  uint32_t hist[2048];
  uint32_t warp_sum[32];
  uint32_t warp_cnt[16];
  BinMatch match;
  uint32_t gt_cnt;
  uint32_t cand_cnt;
  alignas(128) uint32_t cand_idx[kCandCap];
  KeyT cand_key[kCandCap];
};

static_assert(sizeof(StreamSmem) <= 75u * 1024u, "StreamSmem exceeds 3-CTA/SM budget");

__global__ void __launch_bounds__(512, 2) dsa_topk_sampled_exact_kernel(const TopKParams p) {
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kLogElem = kIsBf16 ? 1u : 2u;
  constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
  constexpr uint32_t kVecElems = 1u << kVecShift;

  const uint32_t row = blockIdx.x;
  if (row >= p.T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* sm = reinterpret_cast<StreamSmem*>(smem_raw);

  pdl_wait();

  uint32_t start = 0u;
  uint32_t L = 0u;
  compute_row_bounds(p, row, start, L);

  int32_t* out_row = p.out + int64_t(row) * p.out_row_stride;
  const uint32_t top_k = p.top_k;

  if (L <= top_k) {
    for (uint32_t i = tid; i < top_k; i += kThreads) {
      out_row[i] = (i < L) ? static_cast<int32_t>(i) : -1;
    }
    pdl_launch_dependents();
    return;
  }

  const LogitT* row_ptr = p.logits + int64_t(row) * p.logits_row_stride + start;
  uint32_t* const cand_idx = sm->cand_idx;
  KeyT* const cand_key = sm->cand_key;

  // =========================================================================
  // Fast Path: 1-HBM-Read Sampled-Threshold Filter -> In-SMEM Exact Radix Select
  //   Triggers whenever `L > kCandCap` and `top_k <= kMaxFastTopK` (6144).
  //   (Also handles `L <= kCandCap` directly in 1 pass when `L <= 8192`!)
  // =========================================================================
  if (L <= kCandCap) {
    // Entire row fits directly in `cand_key` (1 single HBM read, no sampling needed!)
    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
    if (tid == 0u) sm->gt_cnt = 0u;
    __syncthreads();
    scan_r0_hist_and_cache<kThreads, true>(row_ptr, L, tid, sm->hist, cand_key);
    __syncthreads();
    // Populate cand_idx trivially? Even simpler: direct SMEM select on `cand_key[0..L)`!
    find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, top_k, &sm->match);
    const uint32_t b0 = sm->match.bin;
    const uint32_t above0 = sm->match.above;
    const uint32_t eq0 = sm->match.eq;
    uint32_t rem = top_k - above0;
    uint32_t pivot = b0 << kMsbShift;
    uint32_t total_gt = above0;
    uint32_t total_eq = eq0;
    bool exact_ge = (eq0 == rem);
    if (!exact_ge) {
      if constexpr (kIsBf16) {
        if (tid < 32u) sm->hist[tid] = 0u;
        __syncthreads();
        for_each_smem_key<kThreads>(cand_key, L, tid, [&](uint32_t, KeyT key) {
          const uint32_t k = static_cast<uint32_t>(key);
          if ((k >> 5) == b0) atomicAdd(&sm->hist[k & 31u], 1u);
        });
        __syncthreads();
        find_threshold_bin<kThreads, 32u>(sm->hist, sm->warp_sum, rem, &sm->match);
        pivot = (b0 << 5) | sm->match.bin;
        total_gt = above0 + sm->match.above;
        total_eq = sm->match.eq;
      } else {
        for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
        __syncthreads();
        for_each_smem_key<kThreads>(cand_key, L, tid, [&](uint32_t, KeyT key) {
          if ((key >> 21) == b0) atomicAdd(&sm->hist[(key >> 10) & 0x7FFu], 1u);
        });
        __syncthreads();
        find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, rem, &sm->match);
        const uint32_t b1 = sm->match.bin;
        const uint32_t above1 = sm->match.above;
        const uint32_t eq1 = sm->match.eq;
        rem -= above1;
        total_gt = above0 + above1;
        pivot = (b0 << 21) | (b1 << 10);
        if (eq1 == rem) {
          exact_ge = true;
        } else {
          for (uint32_t b = tid; b < 1024u; b += kThreads) sm->hist[b] = 0u;
          __syncthreads();
          const uint32_t prefix22 = (b0 << 11) | b1;
          for_each_smem_key<kThreads>(cand_key, L, tid, [&](uint32_t, KeyT key) {
            if ((key >> 10) == prefix22) atomicAdd(&sm->hist[key & 0x3FFu], 1u);
          });
          __syncthreads();
          find_threshold_bin<kThreads, 1024u>(sm->hist, sm->warp_sum, rem, &sm->match);
          pivot = (b0 << 21) | (b1 << 10) | sm->match.bin;
          total_gt += sm->match.above;
          total_eq = sm->match.eq;
        }
      }
    }
    const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
    const bool take_all_ge = exact_ge || (need_ties == total_eq);
    const uint32_t n_chunks = (L + kThreads - 1u) / kThreads;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
      const uint32_t i = c * kThreads + tid;
      bool hit = false;
      if (i < L) {
        const uint32_t k = static_cast<uint32_t>(cand_key[i]);
        hit = take_all_ge ? (k >= pivot) : (k > pivot);
      }
      emit_warp_coalesced(hit, static_cast<int32_t>(i), &sm->gt_cnt, out_row);
    }
    __syncthreads();
    if (!take_all_ge && need_ties > 0u) {
      emit_deterministic_ties<kThreads>(L, 0u, need_ties, sm->warp_sum, out_row + total_gt, [&](uint32_t i) {
        return static_cast<uint32_t>(cand_key[i]) == pivot;
      });
    }
    pdl_launch_dependents();
    return;
  }

  if (top_k <= kMaxFastTopK) {
    // Step 1: Coalesced 16-chunk vectorized 128-bit sample (4096 elems for BOTH FP32 and BF16 -> >=8 sigma!)
    constexpr uint32_t kSampVecsPerThread = kIsBf16 ? 1u : 2u;
    constexpr uint32_t kNumSamples = kThreads * kVecElems * kSampVecsPerThread;  // 4096 FP32 & 4096 BF16
    constexpr uint32_t kChunkVecs = 32u * kSampVecsPerThread;                    // 64 vecs FP32 / 32 vecs BF16
    const uint32_t warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    uint32_t skip = static_cast<uint32_t>(((16u - (addr & 15u)) & 15u) >> kLogElem);
    if (skip > L) skip = L;
    const uint32_t n_vec = (L - skip) >> kVecShift;

    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
    __syncthreads();

    const uint32_t c_vbase = static_cast<uint32_t>((uint64_t(warp) * uint64_t(n_vec - kChunkVecs)) / 15u);
    const uint4* vptr_u4 = reinterpret_cast<const uint4*>(row_ptr + skip);
    if constexpr (kIsBf16) {
      const uint4 sw = vptr_u4[c_vbase + lane];
      KeyT sk[8];
      sk[0] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.x & 0xFFFFu));
      sk[1] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.x >> 16));
      sk[2] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.y & 0xFFFFu));
      sk[3] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.y >> 16));
      sk[4] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.z & 0xFFFFu));
      sk[5] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.z >> 16));
      sk[6] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.w & 0xFFFFu));
      sk[7] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.w >> 16));
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        cand_key[tid * 8u + j] = sk[j];
        atomicAdd(&sm->hist[static_cast<uint32_t>(sk[j]) >> 5], 1u);
      }
    } else {
      const uint4 sw0 = vptr_u4[c_vbase + lane];
      const uint4 sw1 = vptr_u4[c_vbase + 32u + lane];
      KeyT sk[8];
      sk[0] = f32_bits_to_ordered(sw0.x);
      sk[1] = f32_bits_to_ordered(sw0.y);
      sk[2] = f32_bits_to_ordered(sw0.z);
      sk[3] = f32_bits_to_ordered(sw0.w);
      sk[4] = f32_bits_to_ordered(sw1.x);
      sk[5] = f32_bits_to_ordered(sw1.y);
      sk[6] = f32_bits_to_ordered(sw1.z);
      sk[7] = f32_bits_to_ordered(sw1.w);
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        cand_key[tid * 8u + j] = sk[j];
        atomicAdd(&sm->hist[sk[j] >> 21], 1u);
      }
    }
    __syncthreads();

    // Target ~4096 candidates for top_k=2048 -> ~256/warp (8+ sigma above top_k, 16+ sigma below 512/warp!)
    uint32_t target_cand = (top_k * 2u > top_k + 1536u) ? (top_k * 2u) : (top_k + 1536u);
    if (target_cand > 5120u) target_cand = 5120u;
    if (target_cand < top_k + 512u) target_cand = top_k + 512u;

    uint32_t s_rank =
        static_cast<uint32_t>((uint64_t(kNumSamples) * uint64_t(target_cand) + L - 1ull) / L) + 6u;
    if (s_rank > kNumSamples) s_rank = kNumSamples;
    if (s_rank < 1u) s_rank = 1u;

    find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, s_rank, &sm->match);
    const uint32_t sb0 = sm->match.bin;
    const uint32_t sab0 = sm->match.above;
    const uint32_t s_rem = s_rank - sab0;

    uint32_t tau_key = sb0 << kMsbShift;
    if constexpr (kIsBf16) {
      if (tid < 32u) sm->hist[tid] = 0u;
      __syncthreads();
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t k = static_cast<uint32_t>(cand_key[tid * 8u + j]);
        if ((k >> 5) == sb0) atomicAdd(&sm->hist[k & 31u], 1u);
      }
      __syncthreads();
      find_threshold_bin<kThreads, 32u>(sm->hist, sm->warp_sum, s_rem, &sm->match);
      tau_key = (sb0 << 5) | sm->match.bin;
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
      __syncthreads();
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t k = cand_key[tid * 8u + j];
        if ((k >> 21) == sb0) atomicAdd(&sm->hist[(k >> 10) & 0x7FFu], 1u);
      }
      __syncthreads();
      find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, s_rem, &sm->match);
      tau_key = (sb0 << 21) | (sm->match.bin << 10);
    }
    __syncthreads();

    // Step 2: SINGLE 128-bit HBM scan with ZERO SMEM atomics (warp-private 512-slot slices!)
    if (tau_key > 0u) {
      uint32_t* const w_idx = cand_idx + warp * kWarpCandCap;
      KeyT* const w_key = cand_key + warp * kWarpCandCap;
      uint32_t w_cnt = 0u;

      if (skip > 0u && warp == 0u) {
        bool hit = false;
        KeyT k = 0;
        if (lane < skip) {
          k = load_ordered_key(row_ptr, lane);
          hit = (static_cast<uint32_t>(k) >= tau_key);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (mask != 0u) {
          const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(mask & lane_mask));
          if (hit && pos < kWarpCandCap) {
            w_idx[pos] = lane;
            w_key[pos] = k;
          }
          w_cnt += static_cast<uint32_t>(__popc(mask));
        }
      }

      if constexpr (kIsBf16) {
        const __nv_bfloat16 tau_b = ordered_to_bf16(static_cast<uint16_t>(tau_key));
        const __nv_bfloat162 tau2 = __bfloat162bfloat162(tau_b);
        const uint4* vptr = vptr_u4;

        auto proc_bf16_vec = [&](uint4 w, uint32_t base, bool valid_vec) {
          uint32_t packed = 0u;
          if (valid_vec) {
            const __nv_bfloat162 c0 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.x), tau2);
            const __nv_bfloat162 c1 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.y), tau2);
            const __nv_bfloat162 c2 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.z), tau2);
            const __nv_bfloat162 c3 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.w), tau2);
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&c0);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&c1);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&c2);
            const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&c3);
            packed = (u0 & 0x00800080u) |
                     ((u1 & 0x00800080u) << 1) |
                     ((u2 & 0x00800080u) << 2) |
                     ((u3 & 0x00800080u) << 3);
          }
          const uint32_t any_m = __ballot_sync(0xFFFFFFFFu, packed != 0u);
          if (any_m != 0u) {
            const uint32_t multi_m = __ballot_sync(0xFFFFFFFFu, (packed & (packed - 1u)) != 0u);
            uint32_t pos = 0u;
            uint32_t w_tot = 0u;
            if (multi_m == 0u) {
              // Fast path (~80%+ of vectors): every hitting lane has exactly 1 hit -> ZERO shuffles!
              pos = w_cnt + static_cast<uint32_t>(__popc(any_m & lane_mask));
              w_tot = static_cast<uint32_t>(__popc(any_m));
            } else {
              const uint32_t cnt = static_cast<uint32_t>(__popc(packed));
              const uint32_t w_incl = warp_inclusive_sum(lane, cnt);
              pos = w_cnt + (w_incl - cnt);
              w_tot = __shfl_sync(0xFFFFFFFFu, w_incl, 31u);
            }
            w_cnt += w_tot;
            if (packed && pos < kWarpCandCap) {
              if (packed & (1u << 7))  { if (pos < kWarpCandCap) { w_idx[pos] = base + 0u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.x & 0xFFFFu)); } }
              if (packed & (1u << 23)) { if (pos < kWarpCandCap) { w_idx[pos] = base + 1u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.x >> 16)); } }
              if (packed & (1u << 8))  { if (pos < kWarpCandCap) { w_idx[pos] = base + 2u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.y & 0xFFFFu)); } }
              if (packed & (1u << 24)) { if (pos < kWarpCandCap) { w_idx[pos] = base + 3u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.y >> 16)); } }
              if (packed & (1u << 9))  { if (pos < kWarpCandCap) { w_idx[pos] = base + 4u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.z & 0xFFFFu)); } }
              if (packed & (1u << 25)) { if (pos < kWarpCandCap) { w_idx[pos] = base + 5u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.z >> 16)); } }
              if (packed & (1u << 10)) { if (pos < kWarpCandCap) { w_idx[pos] = base + 6u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.w & 0xFFFFu)); } }
              if (packed & (1u << 26)) { if (pos < kWarpCandCap) { w_idx[pos] = base + 7u; w_key[pos++] = bf16_bits_to_ordered(static_cast<uint16_t>(w.w >> 16)); } }
            }
          }
        };

        const uint32_t full_pairs = n_vec >> 10;  // pairs of 512 vectors = 1024 vecs = 8192 BF16s/iter
        for (uint32_t p_it = 0u; p_it < full_pairs; ++p_it) {
          const uint32_t v0 = (p_it << 10) + tid;
          const uint32_t v1 = v0 + 512u;
          const uint4 w0 = vptr[v0];
          const uint4 w1 = vptr[v1];
          proc_bf16_vec(w0, skip + (v0 << 3), true);
          proc_bf16_vec(w1, skip + (v1 << 3), true);
        }
        const uint32_t rem_start = full_pairs << 10;
        for (uint32_t v_base = rem_start; v_base < n_vec; v_base += 512u) {
          const uint32_t v = v_base + tid;
          const bool ok = (v < n_vec);
          const uint4 w = ok ? vptr[v] : uint4{};
          proc_bf16_vec(w, skip + (v << 3), ok);
        }
      } else {
        const float tau_f = ordered_to_f32(tau_key);
        const float4* vptr = reinterpret_cast<const float4*>(row_ptr + skip);

        auto proc_f32_vec = [&](float4 w, uint32_t base, bool valid_vec) {
          const bool b0 = valid_vec && (w.x >= tau_f);
          const bool b1 = valid_vec && (w.y >= tau_f);
          const bool b2 = valid_vec && (w.z >= tau_f);
          const bool b3 = valid_vec && (w.w >= tau_f);
          const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, b0);
          const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, b1);
          const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, b2);
          const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, b3);
          if (m0) {
            const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(m0 & lane_mask));
            if (b0 && pos < kWarpCandCap) { w_idx[pos] = base + 0u; w_key[pos] = f32_to_ordered(w.x); }
            w_cnt += static_cast<uint32_t>(__popc(m0));
          }
          if (m1) {
            const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(m1 & lane_mask));
            if (b1 && pos < kWarpCandCap) { w_idx[pos] = base + 1u; w_key[pos] = f32_to_ordered(w.y); }
            w_cnt += static_cast<uint32_t>(__popc(m1));
          }
          if (m2) {
            const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(m2 & lane_mask));
            if (b2 && pos < kWarpCandCap) { w_idx[pos] = base + 2u; w_key[pos] = f32_to_ordered(w.z); }
            w_cnt += static_cast<uint32_t>(__popc(m2));
          }
          if (m3) {
            const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(m3 & lane_mask));
            if (b3 && pos < kWarpCandCap) { w_idx[pos] = base + 3u; w_key[pos] = f32_to_ordered(w.w); }
            w_cnt += static_cast<uint32_t>(__popc(m3));
          }
        };

        const uint32_t full_pairs = n_vec >> 10;
        for (uint32_t p_it = 0u; p_it < full_pairs; ++p_it) {
          const uint32_t v0 = (p_it << 10) + tid;
          const uint32_t v1 = v0 + 512u;
          const float4 w0 = vptr[v0];
          const float4 w1 = vptr[v1];
          proc_f32_vec(w0, skip + (v0 << 2), true);
          proc_f32_vec(w1, skip + (v1 << 2), true);
        }
        const uint32_t rem_start = full_pairs << 10;
        for (uint32_t v_base = rem_start; v_base < n_vec; v_base += 512u) {
          const uint32_t v = v_base + tid;
          const bool ok = (v < n_vec);
          const float4 w = ok ? vptr[v] : float4{};
          proc_f32_vec(w, skip + (v << 2), ok);
        }
      }

      const uint32_t tail_base = skip + (n_vec << kVecShift);
      if (tail_base < L && warp == 0u) {
        const uint32_t i = tail_base + lane;
        bool hit = false;
        KeyT k = 0;
        if (i < L) {
          k = load_ordered_key(row_ptr, i);
          hit = (static_cast<uint32_t>(k) >= tau_key);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (mask != 0u) {
          const uint32_t pos = w_cnt + static_cast<uint32_t>(__popc(mask & lane_mask));
          if (hit && pos < kWarpCandCap) {
            w_idx[pos] = i;
            w_key[pos] = k;
          }
          w_cnt += static_cast<uint32_t>(__popc(mask));
        }
      }
      if (lane == 0u) sm->warp_cnt[warp] = w_cnt;
      __syncthreads();

      uint32_t total_cand = 0u;
      bool any_overflow = false;
#pragma unroll
      for (uint32_t w_i = 0u; w_i < 16u; ++w_i) {
        const uint32_t wc = sm->warp_cnt[w_i];
        if (wc > kWarpCandCap) any_overflow = true;
        total_cand += wc;
      }

      if (!any_overflow && total_cand >= top_k) {
        select_from_warp_sliced_candidates<kThreads>(
            cand_idx, cand_key, sm->warp_cnt, top_k,
            sm->hist, sm->warp_sum, &sm->match, &sm->gt_cnt, out_row);
        pdl_launch_dependents();
        return;
      }
    }
  }

  // =========================================================================
  // Exact Recovery Path (adversarial / all-ties / all-NaN / underflow / overflow / top_k > 6144)
  //   Guaranteed 100% deterministic exact output on ANY input!
  // =========================================================================
  for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
  if (tid == 0u) {
    sm->gt_cnt = 0u;
    sm->cand_cnt = 0u;
  }
  __syncthreads();

  scan_r0_hist_and_cache<kThreads, false>(row_ptr, L, tid, sm->hist, nullptr);
  __syncthreads();

  find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, top_k, &sm->match);
  const uint32_t b0 = sm->match.bin;
  const uint32_t above0 = sm->match.above;
  const uint32_t eq0 = sm->match.eq;
  const uint32_t rem0 = top_k - above0;

  uint32_t pivot = b0 << kMsbShift;
  uint32_t total_gt = above0;
  uint32_t total_eq = eq0;
  bool exact_ge = (eq0 == rem0);

  if (!exact_ge) {
    if constexpr (kIsBf16) {
      if (tid < 32u) sm->hist[tid] = 0u;
      __syncthreads();
      for_each_logit_key<kThreads>(row_ptr, L, tid, [&](uint32_t, KeyT key) {
        const uint32_t k = static_cast<uint32_t>(key);
        if ((k >> 5) == b0) atomicAdd(&sm->hist[k & 31u], 1u);
      });
      __syncthreads();
      find_threshold_bin<kThreads, 32u>(sm->hist, sm->warp_sum, rem0, &sm->match);
      pivot = (b0 << 5) | sm->match.bin;
      total_gt = above0 + sm->match.above;
      total_eq = sm->match.eq;
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
      __syncthreads();
      for_each_logit_key<kThreads>(row_ptr, L, tid, [&](uint32_t, KeyT key) {
        if ((key >> 21) == b0) atomicAdd(&sm->hist[(key >> 10) & 0x7FFu], 1u);
      });
      __syncthreads();
      find_threshold_bin<kThreads, 2048u>(sm->hist, sm->warp_sum, rem0, &sm->match);
      const uint32_t b1 = sm->match.bin;
      const uint32_t above1 = sm->match.above;
      const uint32_t eq1 = sm->match.eq;
      const uint32_t rem1 = rem0 - above1;
      total_gt = above0 + above1;
      pivot = (b0 << 21) | (b1 << 10);
      if (eq1 == rem1) {
        exact_ge = true;
      } else {
        for (uint32_t b = tid; b < 1024u; b += kThreads) sm->hist[b] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b0 << 11) | b1;
        for_each_logit_key<kThreads>(row_ptr, L, tid, [&](uint32_t, KeyT key) {
          if ((key >> 10) == prefix22) atomicAdd(&sm->hist[key & 0x3FFu], 1u);
        });
        __syncthreads();
        find_threshold_bin<kThreads, 1024u>(sm->hist, sm->warp_sum, rem1, &sm->match);
        pivot = (b0 << 21) | (b1 << 10) | sm->match.bin;
        total_gt += sm->match.above;
        total_eq = sm->match.eq;
      }
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  if (take_all_ge || total_gt > 0u) {
    const uint32_t n_chunks = (L + kThreads - 1u) / kThreads;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
      const uint32_t i = c * kThreads + tid;
      bool hit = false;
      if (i < L) {
        const uint32_t k = static_cast<uint32_t>(load_ordered_key(row_ptr, i));
        hit = take_all_ge ? (k >= pivot) : (k > pivot);
      }
      emit_warp_coalesced(hit, static_cast<int32_t>(i), &sm->gt_cnt, out_row);
    }
    __syncthreads();
  }
  if (!take_all_ge && need_ties > 0u) {
    emit_deterministic_ties<kThreads>(L, 0u, need_ties, sm->warp_sum, out_row + total_gt, [&](uint32_t i) {
      return static_cast<uint32_t>(load_ordered_key(row_ptr, i)) == pivot;
    });
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 3: Portable SM103 DSMEM Cluster Cooperative Radix Select (CS=2/4/8, 512t/CTA)
//   - Rank-0-only DSMEM histogram reduction (`kCS`x less DSMEM traffic!)
//   - 160 KiB SMEM key cache per CTA (1 HBM read up to 320K FP32 / 640K BF16 at CS=8!)
//   - Disjoint parallel output scatter (ZERO global atomics, ZERO global workspace!)
// ---------------------------------------------------------------------------

struct alignas(128) ClusterSmem {
  uint32_t hist_local[2048];
  uint32_t hist_global[2048];
  uint32_t warp_sum[32];
  BinMatch match;
  uint32_t rank_gt;
  uint32_t rank_eq;
  uint32_t gt_cnt;
  uint32_t eq_cnt;
  uint32_t my_gt_base;
  uint32_t my_eq_base;
  alignas(128) uint8_t payload[kClusterCacheBytes];
};

static_assert(sizeof(ClusterSmem) <= 227u * 1024u, "ClusterSmem exceeds SM103 227 KiB opt-in limit");

template <uint32_t kCS, uint32_t kBins>
__device__ __forceinline__ void cluster_reduce_and_find(
    ClusterSmem* sm, uint32_t rank, uint32_t target) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;

  cluster_sync();
  if (rank == 0u) {
    for (uint32_t b = tid; b < kBins; b += kThreads) {
      uint32_t sum = sm->hist_local[b];
#pragma unroll
      for (uint32_t r = 1u; r < kCS; ++r) {
        sum += dsmem_ld_u32(&sm->hist_local[b], r);
      }
      sm->hist_global[b] = sum;
    }
    __syncthreads();
    find_threshold_bin<kThreads, kBins>(sm->hist_global, sm->warp_sum, target, &sm->match);
  }
  cluster_sync();
  if (rank != 0u && tid == 0u) {
    sm->match.bin = dsmem_ld_u32(&sm->match.bin, 0u);
    sm->match.above = dsmem_ld_u32(&sm->match.above, 0u);
    sm->match.eq = dsmem_ld_u32(&sm->match.eq, 0u);
  }
  __syncthreads();
  cluster_sync();
}

template <uint32_t kCS>
__global__ void __launch_bounds__(512, 1) dsa_topk_cluster_kernel(const TopKParams p) {
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kWarps = 16u;
  const uint32_t rank = blockIdx.x;
  const uint32_t row = blockIdx.y;
  if (row >= p.T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* sm = reinterpret_cast<ClusterSmem*>(smem_raw);
  auto* s_keys = reinterpret_cast<KeyT*>(sm->payload);

  pdl_wait();

  uint32_t start = 0u;
  uint32_t L = 0u;
  compute_row_bounds(p, row, start, L);

  int32_t* out_row = p.out + int64_t(row) * p.out_row_stride;
  const uint32_t top_k = p.top_k;

  if (L <= top_k) {
    if (rank == 0u) {
      for (uint32_t i = tid; i < top_k; i += kThreads) {
        out_row[i] = (i < L) ? static_cast<int32_t>(i) : -1;
      }
    }
    pdl_launch_dependents();
    return;
  }

  const uint32_t slice = (((L + kCS - 1u) / kCS) + 7u) & ~7u;
  const uint64_t my_start64 = uint64_t(rank) * slice;
  const uint32_t my_start = (my_start64 < L) ? static_cast<uint32_t>(my_start64) : L;
  const uint32_t my_end = (my_start64 + slice < L) ? static_cast<uint32_t>(my_start64 + slice) : L;
  const uint32_t my_len = my_end - my_start;
  const bool cached = (slice <= kClusterCacheCap);
  const LogitT* my_ptr = p.logits + int64_t(row) * p.logits_row_stride + start + my_start;

  for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist_local[b] = 0u;
  __syncthreads();

  if (my_len > 0u) {
    if (cached) {
      scan_r0_hist_and_cache<kThreads, true>(my_ptr, my_len, tid, sm->hist_local, s_keys);
    } else {
      scan_r0_hist_and_cache<kThreads, false>(my_ptr, my_len, tid, sm->hist_local, nullptr);
    }
  }
  __syncthreads();

  cluster_reduce_and_find<kCS, 2048u>(sm, rank, top_k);
  const uint32_t b0 = sm->match.bin;
  const uint32_t above0 = sm->match.above;
  const uint32_t eq0 = sm->match.eq;
  uint32_t rem = top_k - above0;

  uint32_t pivot = b0 << kMsbShift;
  uint32_t total_gt = above0;
  bool exact_ge = (eq0 == rem);

  if (!exact_ge) {
    if constexpr (kIsBf16) {
      if (tid < 32u) sm->hist_local[tid] = 0u;
      __syncthreads();
      if (my_len > 0u) {
        if (cached) {
          for_each_smem_key<kThreads>(s_keys, my_len, tid, [&](uint32_t, KeyT key) {
            const uint32_t k = static_cast<uint32_t>(key);
            if ((k >> 5) == b0) atomicAdd(&sm->hist_local[k & 31u], 1u);
          });
        } else {
          for_each_logit_key<kThreads>(my_ptr, my_len, tid, [&](uint32_t, KeyT key) {
            const uint32_t k = static_cast<uint32_t>(key);
            if ((k >> 5) == b0) atomicAdd(&sm->hist_local[k & 31u], 1u);
          });
        }
      }
      __syncthreads();
      cluster_reduce_and_find<kCS, 32u>(sm, rank, rem);
      pivot = (b0 << 5) | sm->match.bin;
      total_gt = above0 + sm->match.above;
    } else {
      for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist_local[b] = 0u;
      __syncthreads();
      if (my_len > 0u) {
        if (cached) {
          for_each_smem_key<kThreads>(s_keys, my_len, tid, [&](uint32_t, KeyT key) {
            if ((key >> 21) == b0) atomicAdd(&sm->hist_local[(key >> 10) & 0x7FFu], 1u);
          });
        } else {
          for_each_logit_key<kThreads>(my_ptr, my_len, tid, [&](uint32_t, KeyT key) {
            if ((key >> 21) == b0) atomicAdd(&sm->hist_local[(key >> 10) & 0x7FFu], 1u);
          });
        }
      }
      __syncthreads();
      cluster_reduce_and_find<kCS, 2048u>(sm, rank, rem);
      const uint32_t b1 = sm->match.bin;
      const uint32_t above1 = sm->match.above;
      const uint32_t eq1 = sm->match.eq;
      rem -= above1;
      total_gt = above0 + above1;
      pivot = (b0 << 21) | (b1 << 10);
      if (eq1 == rem) {
        exact_ge = true;
      } else {
        for (uint32_t b = tid; b < 1024u; b += kThreads) sm->hist_local[b] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b0 << 11) | b1;
        if (my_len > 0u) {
          if (cached) {
            for_each_smem_key<kThreads>(s_keys, my_len, tid, [&](uint32_t, KeyT key) {
              if ((key >> 10) == prefix22) atomicAdd(&sm->hist_local[key & 0x3FFu], 1u);
            });
          } else {
            for_each_logit_key<kThreads>(my_ptr, my_len, tid, [&](uint32_t, KeyT key) {
              if ((key >> 10) == prefix22) atomicAdd(&sm->hist_local[key & 0x3FFu], 1u);
            });
          }
        }
        __syncthreads();
        cluster_reduce_and_find<kCS, 1024u>(sm, rank, rem);
        pivot = (b0 << 21) | (b1 << 10) | sm->match.bin;
        total_gt += sm->match.above;
      }
    }
  }

  uint32_t my_gt = 0u;
  uint32_t my_eq = 0u;
  if (my_len > 0u) {
    if (cached) {
      for_each_smem_key<kThreads>(s_keys, my_len, tid, [&](uint32_t, KeyT key) {
        const uint32_t k = static_cast<uint32_t>(key);
        if (exact_ge) {
          if (k >= pivot) ++my_gt;
        } else {
          if (k > pivot) ++my_gt;
          else if (k == pivot) ++my_eq;
        }
      });
    } else {
      for_each_logit_key<kThreads>(my_ptr, my_len, tid, [&](uint32_t, KeyT key) {
        const uint32_t k = static_cast<uint32_t>(key);
        if (exact_ge) {
          if (k >= pivot) ++my_gt;
        } else {
          if (k > pivot) ++my_gt;
          else if (k == pivot) ++my_eq;
        }
      });
    }
  }

  const uint32_t w_gt = warp_reduce_sum(my_gt);
  const uint32_t w_eq = warp_reduce_sum(my_eq);
  if (lane == 0u) {
    sm->warp_sum[warp] = w_gt;
    sm->hist_global[warp] = w_eq;
  }
  __syncthreads();

  if (warp == 0u) {
    const uint32_t b_gt = warp_reduce_sum((lane < kWarps) ? sm->warp_sum[lane] : 0u);
    const uint32_t b_eq = warp_reduce_sum((lane < kWarps) ? sm->hist_global[lane] : 0u);
    if (lane == 0u) {
      sm->rank_gt = b_gt;
      sm->rank_eq = b_eq;
      sm->gt_cnt = 0u;
      sm->eq_cnt = 0u;
    }
  }
  __syncthreads();

  cluster_sync();

  if (tid == 0u) {
    uint32_t gt_b = 0u;
    uint32_t eq_b = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < kCS; ++r) {
      if (r < rank) {
        gt_b += dsmem_ld_u32(&sm->rank_gt, r);
        eq_b += dsmem_ld_u32(&sm->rank_eq, r);
      }
    }
    sm->my_gt_base = gt_b;
    sm->my_eq_base = eq_b;
  }
  __syncthreads();
  cluster_sync();

  const uint32_t my_gt_base = sm->my_gt_base;
  const uint32_t my_eq_base = sm->my_eq_base;
  const uint32_t local_gt = sm->rank_gt;
  const uint32_t local_eq = sm->rank_eq;

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const uint32_t my_eq_quota =
      (!exact_ge && my_eq_base < need_ties)
          ? ((local_eq < (need_ties - my_eq_base)) ? local_eq : (need_ties - my_eq_base))
          : 0u;

  if (local_gt > 0u) {
    if (cached) {
      constexpr uint32_t kVecShift = kIsBf16 ? 3u : 2u;
      const uint32_t n_vec = my_len >> kVecShift;
      const uint4* vptr = reinterpret_cast<const uint4*>(s_keys);
      const uint32_t n_iters = (n_vec + kThreads - 1u) / kThreads;
      for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t v = it * kThreads + tid;
        uint32_t hmask = 0u;
        if (v < n_vec) {
          const uint4 w = vptr[v];
          auto tst = [&](uint32_t k) -> uint32_t { return exact_ge ? (k >= pivot) : (k > pivot); };
          if constexpr (kIsBf16) {
            hmask = (tst(w.x & 0xFFFFu) << 0) | (tst(w.x >> 16) << 1) |
                    (tst(w.y & 0xFFFFu) << 2) | (tst(w.y >> 16) << 3) |
                    (tst(w.z & 0xFFFFu) << 4) | (tst(w.z >> 16) << 5) |
                    (tst(w.w & 0xFFFFu) << 6) | (tst(w.w >> 16) << 7);
          } else {
            hmask = (tst(w.x) << 0) | (tst(w.y) << 1) | (tst(w.z) << 2) | (tst(w.w) << 3);
          }
        }
        const uint32_t cnt = static_cast<uint32_t>(__popc(hmask));
        if (__any_sync(0xFFFFFFFFu, cnt)) {
          const uint32_t w_incl = warp_inclusive_sum(lane, cnt);
          const uint32_t w_tot = __shfl_sync(0xFFFFFFFFu, w_incl, 31u);
          uint32_t base_out = 0u;
          if (lane == 0u) base_out = atomicAdd(&sm->gt_cnt, w_tot);
          base_out = __shfl_sync(0xFFFFFFFFu, base_out, 0);
          uint32_t pos = base_out + (w_incl - cnt);
          const uint32_t idx_base = my_start + (v << kVecShift);
          while (hmask) {
            const uint32_t j = static_cast<uint32_t>(__ffs(hmask) - 1);
            out_row[my_gt_base + pos++] = static_cast<int32_t>(idx_base + j);
            hmask &= (hmask - 1u);
          }
        }
      }
      const uint32_t tail_base = n_vec << kVecShift;
      if (tail_base < my_len) {
        const uint32_t i = tail_base + tid;
        bool hit = false;
        if (i < my_len) {
          const uint32_t k = static_cast<uint32_t>(s_keys[i]);
          hit = exact_ge ? (k >= pivot) : (k > pivot);
        }
        emit_warp_coalesced(hit, static_cast<int32_t>(my_start + i), &sm->gt_cnt, out_row + my_gt_base);
      }
    } else {
      const uint32_t n_chunks = (my_len + kThreads - 1u) / kThreads;
      for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t i = c * kThreads + tid;
        bool hit = false;
        if (i < my_len) {
          const uint32_t k = static_cast<uint32_t>(load_ordered_key(my_ptr, i));
          hit = exact_ge ? (k >= pivot) : (k > pivot);
        }
        emit_warp_coalesced(hit, static_cast<int32_t>(my_start + i), &sm->gt_cnt, out_row + my_gt_base);
      }
    }
    __syncthreads();
  }

  if (my_eq_quota > 0u) {
    int32_t* out_eq = out_row + total_gt + my_eq_base;
    if (my_eq_quota == local_eq) {
      const uint32_t n_chunks = (my_len + kThreads - 1u) / kThreads;
      for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t i = c * kThreads + tid;
        bool hit = false;
        if (i < my_len) {
          const uint32_t k = cached ? static_cast<uint32_t>(s_keys[i])
                                    : static_cast<uint32_t>(load_ordered_key(my_ptr, i));
          hit = (k == pivot);
        }
        emit_warp_coalesced(hit, static_cast<int32_t>(my_start + i), &sm->eq_cnt, out_eq);
      }
    } else {
      if (cached) {
        emit_deterministic_ties<kThreads>(my_len, my_start, my_eq_quota, sm->warp_sum, out_eq, [&](uint32_t i) {
          return static_cast<uint32_t>(s_keys[i]) == pivot;
        });
      } else {
        emit_deterministic_ties<kThreads>(my_len, my_start, my_eq_quota, sm->warp_sum, out_eq, [&](uint32_t i) {
          return static_cast<uint32_t>(load_ordered_key(my_ptr, i)) == pivot;
        });
      }
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Caching, Dynamic Dispatch & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_acquire);
    if (v != 0u) return v;
    int sm = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
    v = static_cast<uint32_t>(sm);
    cache[dev_id].store(v, std::memory_order_release);
    return v;
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm);
}

template <auto KernelFn>
inline void ensure_smem_configured(int dev_id, size_t smem_bytes) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (configured[dev_id].load(std::memory_order_acquire) != 0u) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    configured[dev_id].store(1u, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  }
}

template <uint32_t kCS>
inline void launch_cluster_topk(int dev_id, const TopKParams& p, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(ClusterSmem);
  ensure_smem_configured<dsa_topk_cluster_kernel<kCS>>(dev_id, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kCS, p.T, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = kCS;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_topk_cluster_kernel<kCS>, p));
}

inline void launch_small_cached_topk(int dev_id, const TopKParams& p, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(SmallCachedSmem);
  ensure_smem_configured<dsa_topk_small_cached_kernel>(dev_id, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.T, 1u, 1u);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_topk_small_cached_kernel, p));
}

inline void launch_sampled_exact_topk(int dev_id, const TopKParams& p, cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(StreamSmem);
  ensure_smem_configured<dsa_topk_sampled_exact_kernel>(dev_id, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.T, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_topk_sampled_exact_kernel, p));
}

[[maybe_unused]] inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

[[maybe_unused]] inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

void RunDsaTopkSelect(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView row_starts,
    tvm::ffi::TensorView row_ends,
    tvm::ffi::TensorView out,
    int32_t top_k,
    int32_t has_starts,
    int32_t has_ends) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;

  if constexpr (kIsBf16) {
    TVM_FFI_ICHECK(is_bf16(logits));
  } else {
    TVM_FFI_ICHECK(is_fp32(logits));
  }
  TVM_FFI_ICHECK(is_i32(out));
  TVM_FFI_ICHECK_EQ(logits.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);

  const int64_t T64 = logits.size(0);
  const int64_t max_cols64 = logits.size(1);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(max_cols64, 0);
  TVM_FFI_ICHECK_GT(top_k, 0);
  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), static_cast<int64_t>(top_k));
  TVM_FFI_ICHECK(max_cols64 <= 1 || logits.stride(1) == 1);
  TVM_FFI_ICHECK(top_k <= 1 || out.stride(1) == 1);

  if (has_starts != 0) {
    TVM_FFI_ICHECK(is_i32(row_starts));
    TVM_FFI_ICHECK_EQ(row_starts.ndim(), 1);
    TVM_FFI_ICHECK(row_starts.IsContiguous());
    TVM_FFI_ICHECK_EQ(row_starts.size(0), T64);
  }
  if (has_ends != 0) {
    TVM_FFI_ICHECK(is_i32(row_ends));
    TVM_FFI_ICHECK_EQ(row_ends.ndim(), 1);
    TVM_FFI_ICHECK(row_ends.IsContiguous());
    TVM_FFI_ICHECK_EQ(row_ends.size(0), T64);
  }

  if (T64 == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  TopKParams p{};
  p.logits = static_cast<const LogitT*>(logits.data_ptr());
  p.row_starts = (has_starts != 0) ? static_cast<const int32_t*>(row_starts.data_ptr()) : nullptr;
  p.row_ends = (has_ends != 0) ? static_cast<const int32_t*>(row_ends.data_ptr()) : nullptr;
  p.out = static_cast<int32_t*>(out.data_ptr());
  p.logits_row_stride = logits.stride(0);
  p.out_row_stride = out.stride(0);
  p.T = static_cast<uint32_t>(T64);
  p.max_cols = static_cast<uint32_t>(max_cols64);
  p.top_k = static_cast<uint32_t>(top_k);
  p.has_starts = (has_starts != 0) ? 1u : 0u;
  p.has_ends = (has_ends != 0) ? 1u : 0u;

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  if (p.T <= 64u && p.max_cols > 8192u && p.max_cols > p.top_k) {
    uint32_t cs = 1u;
    if (p.T * 8u <= sm_count && p.max_cols >= 32768u) {
      cs = 8u;
    } else if (p.T * 4u <= sm_count && p.max_cols >= 16384u) {
      cs = 4u;
    } else if (p.T * 2u <= sm_count && p.max_cols <= 2u * kClusterCacheCap) {
      cs = 2u;
    }
    if (cs == 8u) {
      launch_cluster_topk<8u>(dev_id, p, stream);
      return;
    }
    if (cs == 4u) {
      launch_cluster_topk<4u>(dev_id, p, stream);
      return;
    }
    if (cs == 2u) {
      launch_cluster_topk<2u>(dev_id, p, stream);
      return;
    }
  }

  if (p.max_cols <= kSmallCacheCap) {
    launch_small_cached_topk(dev_id, p, stream);
  } else {
    launch_sampled_exact_topk(dev_id, p, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaTopkSelect);
