// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for Fused PCP DSA
// Workspace Scatter + Owned-Page Persist (`pcp_dsa_ws_scatter_persist`).
//
// Replaces the 6 separate PyTorch index_put_/index_select/index_copy_ ops in
// `pcp_mla_dsa.py` with ONE TVM-FFI call launching two PDL-chained kernels:
//   - Phase 1 (Scatter):
//       * Fast 16B/32B-aligned path (100% of FP8_E4M3 / FP8_DS_MLA / BF16 x MXFP4 / FP8 /
//         no-DSA): 32 tokens/CTA cooperative tile (256 threads/CTA) streaming unified
//         `mla_row + idx_data` via 4x-unrolled 128-bit (`v4`) or 2x-unrolled 256-bit (`v8`)
//         with 100% warp lane utilization, coalesced warp-wide 128B `idx_scale` writes,
//         `L1::no_allocate.L2::evict_first` reads from `global_packed`, and L2-resident
//         `L1::no_allocate` writes to `ws_raw` (`new_ws_pages[t] < 0` skips).
//       * General unaligned path: 1 warp/token exact byte-granular copy for arbitrary
//         byte widths and alignments.
//   - Phase 2 (Persist, PDL-chained immediately inside the same C++ call): reads hot
//     L2 `ws_raw` pages (`L1::no_allocate`) and streams owned pages to `mla_raw_pool`
//     and optional `idx_raw_pool` (`L1::no_allocate.L2::evict_first`) with multi-CTA
//     page splitting when `n_persist < sm_count` to saturate all B300 SMs.
//
// Supports int32 & int64 index tensors seamlessly, arbitrary `mla_row_bytes` /
// `idx_data_bytes` / `idx_scale_bytes`, row-strided inputs & pools, `T_global == 0`,
// `n_persist == 0`, non-DSA layers (`idx_data_bytes == 0`), and 100% CUDA Graph safety.

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <climits>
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

constexpr uint32_t kFastTokPerCta = 32u;
constexpr uint32_t kFastScatterThreads = 256u;
constexpr uint32_t kGenericScatterThreads = 256u;  // 8 warps/CTA -> 8 tokens/CTA
constexpr uint32_t kGenericScatterWarps = kGenericScatterThreads / 32u;
constexpr uint32_t kPersistThreads = 256u;

constexpr uint32_t kMaxCachedDevices = 64u;
std::atomic<int> g_sm_count_cache[kMaxCachedDevices];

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

struct FastDivU32 {
  uint32_t mul;
  uint32_t sh1;
  uint32_t sh2;
};

inline FastDivU32 make_fast_div_u32(uint32_t d) {
  TVM_FFI_ICHECK_GE(d, 1u);
  const uint32_t l = (d == 1u) ? 0u : (32u - static_cast<uint32_t>(__builtin_clz(d - 1u)));
  const uint64_t m64 = ((1ull << 32) * ((1ull << l) - static_cast<uint64_t>(d))) /
                           static_cast<uint64_t>(d) +
                       1ull;
  return {static_cast<uint32_t>(m64), (l < 1u) ? l : 1u, (l > 0u) ? (l - 1u) : 0u};
}

__device__ __forceinline__ uint32_t fast_div_u32(uint32_t n, const FastDivU32& fd) {
  const uint32_t t = __umulhi(n, fd.mul);
  return (t + ((n - t) >> fd.sh1)) >> fd.sh2;
}

struct ScatterParams {
  const uint8_t* global_packed;
  uint8_t* ws_raw;
  const void* new_ws_pages;
  const void* new_tok_offsets;
  uint64_t packed_row_stride;
  uint64_t ws_row_stride;
  uint64_t mla_page_bytes;
  uint64_t idx_scale_base_off;  // mla_page_bytes + page_size * idx_data_bytes
  uint32_t t_global;
  uint32_t mla_row_bytes;
  uint32_t idx_data_bytes;
  uint32_t idx_scale_bytes;
  uint32_t mla_units;           // Fast path: mla_row_bytes / (32 or 16)
  uint32_t total_units;         // Fast path: (mla_row_bytes + idx_data_bytes) / (32 or 16)
  FastDivU32 div_total_units;
  uint32_t ws_pages_is_i64;
  uint32_t tok_offsets_is_i64;
};

struct PersistParams {
  const uint8_t* ws_raw;
  uint8_t* mla_raw_pool;
  uint8_t* idx_raw_pool;
  const void* persist_src_ws;
  const void* persist_dst_phys;
  const void* persist_dst_idx_phys;
  uint64_t ws_row_stride;
  uint64_t mla_pool_row_stride;
  uint64_t idx_pool_row_stride;
  uint64_t mla_page_bytes;
  uint64_t idx_page_bytes;
  uint32_t n_persist;
  uint32_t has_idx_persist;
  uint32_t src_is_i64;
  uint32_t dst_mla_is_i64;
  uint32_t dst_idx_is_i64;
  uint32_t wait_before_idx;
};

// ---------------------------------------------------------------------------
// SM100/SM103 Inline PTX Load/Store & PDL Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ int64_t load_idx(const void* ptr, uint32_t i, uint32_t is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[i]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[i]);
}

// Streaming read-once (evict from L2, bypass L1) for global_packed.
__device__ __forceinline__ void ld_evict_u32x8(const uint4* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(ptr));
#else
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "l"(ptr));
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(ptr + 1));
#endif
}

__device__ __forceinline__ uint4 ld_evict_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_evict_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// L2-resident read (bypass L1, keep hot in L2 for subsequent DSA Indexer & Sparse MLA).
__device__ __forceinline__ void ld_l2keep_u32x8(const uint4* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("ld.global.L1::no_allocate.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z),
                 "=r"(b.w)
               : "l"(ptr));
#else
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "l"(ptr));
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(ptr + 1));
#endif
}

__device__ __forceinline__ uint4 ld_l2keep_u32x4(const uint4* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
#else
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
#endif
  return v;
}

// L2-resident write to ws_raw (bypass L1, keep in L2 for Phase 2 + DSA Indexer + Sparse MLA).
__device__ __forceinline__ void st_l2keep_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               :
               : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z),
                 "r"(b.w)
               : "memory");
#else
  asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
               : "memory");
  asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr + 1), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
               : "memory");
#endif
}

__device__ __forceinline__ void st_l2keep_u32x4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

// Streaming cold write (evict_first) to physical KV pools so ws_raw stays hot in L2.
__device__ __forceinline__ void st_evict_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
               : "memory");
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr + 1), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
               : "memory");
#endif
}

__device__ __forceinline__ void st_evict_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// ---------------------------------------------------------------------------
// Phase 1A: Fast Cooperative 32-Token/CTA Unified Scatter (16B/32B Aligned)
// ---------------------------------------------------------------------------

template <bool kUseV8, bool kHasScale>
__global__ void __launch_bounds__(kFastScatterThreads, 4)
pcp_dsa_ws_scatter_fast_kernel(ScatterParams p) {
  __shared__ const uint4* s_src[kFastTokPerCta];
  __shared__ uint4* s_dst_mla[kFastTokPerCta];
  __shared__ uint4* s_dst_idx[kFastTokPerCta];

  pdl_wait();

  const uint32_t tid = threadIdx.x;
  const uint32_t t_base = blockIdx.x * kFastTokPerCta;
  const uint32_t rem_t = (t_base < p.t_global) ? (p.t_global - t_base) : 0u;
  const uint32_t tile_t = rem_t < kFastTokPerCta ? rem_t : kFastTokPerCta;

  if (tid < kFastTokPerCta) {
    const uint4* sp = nullptr;
    uint4* dm = nullptr;
    uint4* di = nullptr;
    if (tid < tile_t) {
      const uint32_t t = t_base + tid;
      const int64_t page = load_idx(p.new_ws_pages, t, p.ws_pages_is_i64);
      if (page >= 0) {
        const int64_t off = load_idx(p.new_tok_offsets, t, p.tok_offsets_is_i64);
        const uint8_t* const src_tok =
            p.global_packed + static_cast<uint64_t>(t) * p.packed_row_stride;
        uint8_t* const ws_page = p.ws_raw + static_cast<uint64_t>(page) * p.ws_row_stride;
        sp = reinterpret_cast<const uint4*>(src_tok);
        dm = reinterpret_cast<uint4*>(ws_page + static_cast<uint64_t>(off) * p.mla_row_bytes);
        di = reinterpret_cast<uint4*>(
            ws_page + p.mla_page_bytes + static_cast<uint64_t>(off) * p.idx_data_bytes);
        if constexpr (kHasScale) {
          // All 32 lanes of warp 0 issue contiguous 4B scale writes -> 1 coalesced 128B line!
          const uint32_t sc = ld_evict_u32(
              reinterpret_cast<const uint32_t*>(src_tok + p.mla_row_bytes + p.idx_data_bytes));
          *reinterpret_cast<uint32_t*>(
              ws_page + p.idx_scale_base_off + static_cast<uint64_t>(off) * 4ull) = sc;
        }
      }
    }
    s_src[tid] = sp;
    s_dst_mla[tid] = dm;
    s_dst_idx[tid] = di;
  }
  __syncthreads();

  const uint32_t total_u = tile_t * p.total_units;
  const uint32_t mla_u = p.mla_units;
  const uint32_t row_u = p.total_units;
  const FastDivU32 fd = p.div_total_units;

  if constexpr (kUseV8) {
    uint32_t u = tid;
    for (; u + kFastScatterThreads < total_u; u += kFastScatterThreads * 2u) {
      const uint32_t u0 = u;
      const uint32_t u1 = u + kFastScatterThreads;
      const uint32_t k0 = fast_div_u32(u0, fd);
      const uint32_t k1 = fast_div_u32(u1, fd);
      const uint32_t q0 = u0 - k0 * row_u;
      const uint32_t q1 = u1 - k1 * row_u;
      const uint4* const sp0 = s_src[k0];
      const uint4* const sp1 = s_src[k1];
      uint4 a0{}, b0{}, a1{}, b1{};
      if (sp0 != nullptr) ld_evict_u32x8(sp0 + (q0 << 1), a0, b0);
      if (sp1 != nullptr) ld_evict_u32x8(sp1 + (q1 << 1), a1, b1);
      if (sp0 != nullptr) {
        uint4* const dp0 =
            (q0 < mla_u) ? (s_dst_mla[k0] + (q0 << 1)) : (s_dst_idx[k0] + ((q0 - mla_u) << 1));
        st_l2keep_u32x8(dp0, a0, b0);
      }
      if (sp1 != nullptr) {
        uint4* const dp1 =
            (q1 < mla_u) ? (s_dst_mla[k1] + (q1 << 1)) : (s_dst_idx[k1] + ((q1 - mla_u) << 1));
        st_l2keep_u32x8(dp1, a1, b1);
      }
    }
    if (u < total_u) {
      const uint32_t k0 = fast_div_u32(u, fd);
      const uint32_t q0 = u - k0 * row_u;
      const uint4* const sp0 = s_src[k0];
      if (sp0 != nullptr) {
        uint4 a0, b0;
        ld_evict_u32x8(sp0 + (q0 << 1), a0, b0);
        uint4* const dp0 =
            (q0 < mla_u) ? (s_dst_mla[k0] + (q0 << 1)) : (s_dst_idx[k0] + ((q0 - mla_u) << 1));
        st_l2keep_u32x8(dp0, a0, b0);
      }
    }
  } else {
    uint32_t u = tid;
    for (; u + kFastScatterThreads * 3u < total_u; u += kFastScatterThreads * 4u) {
      const uint32_t u0 = u;
      const uint32_t u1 = u + kFastScatterThreads;
      const uint32_t u2 = u + kFastScatterThreads * 2u;
      const uint32_t u3 = u + kFastScatterThreads * 3u;
      const uint32_t k0 = fast_div_u32(u0, fd);
      const uint32_t k1 = fast_div_u32(u1, fd);
      const uint32_t k2 = fast_div_u32(u2, fd);
      const uint32_t k3 = fast_div_u32(u3, fd);
      const uint32_t q0 = u0 - k0 * row_u;
      const uint32_t q1 = u1 - k1 * row_u;
      const uint32_t q2 = u2 - k2 * row_u;
      const uint32_t q3 = u3 - k3 * row_u;
      const uint4* const sp0 = s_src[k0];
      const uint4* const sp1 = s_src[k1];
      const uint4* const sp2 = s_src[k2];
      const uint4* const sp3 = s_src[k3];
      uint4 v0{}, v1{}, v2{}, v3{};
      if (sp0 != nullptr) v0 = ld_evict_u32x4(sp0 + q0);
      if (sp1 != nullptr) v1 = ld_evict_u32x4(sp1 + q1);
      if (sp2 != nullptr) v2 = ld_evict_u32x4(sp2 + q2);
      if (sp3 != nullptr) v3 = ld_evict_u32x4(sp3 + q3);
      if (sp0 != nullptr) {
        uint4* const dp0 = (q0 < mla_u) ? (s_dst_mla[k0] + q0) : (s_dst_idx[k0] + (q0 - mla_u));
        st_l2keep_u32x4(dp0, v0);
      }
      if (sp1 != nullptr) {
        uint4* const dp1 = (q1 < mla_u) ? (s_dst_mla[k1] + q1) : (s_dst_idx[k1] + (q1 - mla_u));
        st_l2keep_u32x4(dp1, v1);
      }
      if (sp2 != nullptr) {
        uint4* const dp2 = (q2 < mla_u) ? (s_dst_mla[k2] + q2) : (s_dst_idx[k2] + (q2 - mla_u));
        st_l2keep_u32x4(dp2, v2);
      }
      if (sp3 != nullptr) {
        uint4* const dp3 = (q3 < mla_u) ? (s_dst_mla[k3] + q3) : (s_dst_idx[k3] + (q3 - mla_u));
        st_l2keep_u32x4(dp3, v3);
      }
    }
    for (; u < total_u; u += kFastScatterThreads) {
      const uint32_t k0 = fast_div_u32(u, fd);
      const uint32_t q0 = u - k0 * row_u;
      const uint4* const sp0 = s_src[k0];
      if (sp0 != nullptr) {
        const uint4 v0 = ld_evict_u32x4(sp0 + q0);
        uint4* const dp0 = (q0 < mla_u) ? (s_dst_mla[k0] + q0) : (s_dst_idx[k0] + (q0 - mla_u));
        st_l2keep_u32x4(dp0, v0);
      }
    }
  }

  pdl_trigger();
}

// ---------------------------------------------------------------------------
// Phase 1B: General Byte-Granular Scatter (Arbitrary Byte Widths / Alignments)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void copy_bytes_warp_generic(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint32_t nbytes,
    uint32_t lane) {
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  uint32_t off = 0u;
  if ((align_mask & 15u) == 0u && nbytes >= 16u) {
    const uint32_t n_v4 = nbytes >> 4;
    const uint4* const s = reinterpret_cast<const uint4*>(src);
    uint4* const d = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = lane; i < n_v4; i += 32u) {
      st_l2keep_u32x4(d + i, ld_evict_u32x4(s + i));
    }
    off = n_v4 << 4;
  } else if ((align_mask & 3u) == 0u && nbytes >= 4u) {
    const uint32_t n_u32 = nbytes >> 2;
    const uint32_t* const s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* const d = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = lane; i < n_u32; i += 32u) {
      d[i] = ld_evict_u32(s + i);
    }
    off = n_u32 << 2;
  }
  if (nbytes - off >= 4u && (align_mask & 3u) == 0u) {
    const uint32_t n_u32 = (nbytes - off) >> 2;
    const uint32_t* const s = reinterpret_cast<const uint32_t*>(src + off);
    uint32_t* const d = reinterpret_cast<uint32_t*>(dst + off);
    if (lane < n_u32) {
      d[lane] = ld_evict_u32(s + lane);
    }
    off += n_u32 << 2;
  }
  for (uint32_t b = off + lane; b < nbytes; b += 32u) {
    dst[b] = src[b];
  }
}

__global__ void __launch_bounds__(kGenericScatterThreads, 4)
pcp_dsa_ws_scatter_generic_kernel(ScatterParams p) {
  pdl_wait();
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x * kGenericScatterWarps + wid;
  if (t < p.t_global) {
    const int64_t page = load_idx(p.new_ws_pages, t, p.ws_pages_is_i64);
    if (page >= 0) {
      const int64_t off = load_idx(p.new_tok_offsets, t, p.tok_offsets_is_i64);
      const uint8_t* const src_tok =
          p.global_packed + static_cast<uint64_t>(t) * p.packed_row_stride;
      uint8_t* const ws_page = p.ws_raw + static_cast<uint64_t>(page) * p.ws_row_stride;

      copy_bytes_warp_generic(
          src_tok,
          ws_page + static_cast<uint64_t>(off) * p.mla_row_bytes,
          p.mla_row_bytes,
          lane);

      if (p.idx_data_bytes > 0u) {
        copy_bytes_warp_generic(
            src_tok + p.mla_row_bytes,
            ws_page + p.mla_page_bytes + static_cast<uint64_t>(off) * p.idx_data_bytes,
            p.idx_data_bytes,
            lane);
      }
      if (p.idx_scale_bytes > 0u) {
        copy_bytes_warp_generic(
            src_tok + p.mla_row_bytes + p.idx_data_bytes,
            ws_page + p.idx_scale_base_off + static_cast<uint64_t>(off) * p.idx_scale_bytes,
            p.idx_scale_bytes,
            lane);
      }
    }
  }
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// Phase 2: PDL-Chained Owned-Page Persist (Hot L2 ws_raw -> MLA & IDX Pools)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void copy_bytes_strided_persist(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t nbytes,
    uint32_t tid,
    uint32_t stride) {
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  uint64_t off = 0ull;
  const uint64_t stride64 = static_cast<uint64_t>(stride);
  if ((align_mask & 31u) == 0u && nbytes >= 32ull) {
    const uint64_t n_v8 = nbytes >> 5;
    const uint4* const s = reinterpret_cast<const uint4*>(src);
    uint4* const d = reinterpret_cast<uint4*>(dst);
    uint64_t i = tid;
    for (; i + stride64 * 3ull < n_v8; i += stride64 * 4ull) {
      uint4 a0, b0, a1, b1, a2, b2, a3, b3;
      ld_l2keep_u32x8(s + (i << 1), a0, b0);
      ld_l2keep_u32x8(s + ((i + stride64) << 1), a1, b1);
      ld_l2keep_u32x8(s + ((i + stride64 * 2ull) << 1), a2, b2);
      ld_l2keep_u32x8(s + ((i + stride64 * 3ull) << 1), a3, b3);
      st_evict_u32x8(d + (i << 1), a0, b0);
      st_evict_u32x8(d + ((i + stride64) << 1), a1, b1);
      st_evict_u32x8(d + ((i + stride64 * 2ull) << 1), a2, b2);
      st_evict_u32x8(d + ((i + stride64 * 3ull) << 1), a3, b3);
    }
    for (; i < n_v8; i += stride64) {
      uint4 a0, b0;
      ld_l2keep_u32x8(s + (i << 1), a0, b0);
      st_evict_u32x8(d + (i << 1), a0, b0);
    }
    off = n_v8 << 5;
  } else if ((align_mask & 15u) == 0u && nbytes >= 16ull) {
    const uint64_t n_v4 = nbytes >> 4;
    const uint4* const s = reinterpret_cast<const uint4*>(src);
    uint4* const d = reinterpret_cast<uint4*>(dst);
    uint64_t i = tid;
    for (; i + stride64 * 3ull < n_v4; i += stride64 * 4ull) {
      const uint4 v0 = ld_l2keep_u32x4(s + i);
      const uint4 v1 = ld_l2keep_u32x4(s + i + stride64);
      const uint4 v2 = ld_l2keep_u32x4(s + i + stride64 * 2ull);
      const uint4 v3 = ld_l2keep_u32x4(s + i + stride64 * 3ull);
      st_evict_u32x4(d + i, v0);
      st_evict_u32x4(d + i + stride64, v1);
      st_evict_u32x4(d + i + stride64 * 2ull, v2);
      st_evict_u32x4(d + i + stride64 * 3ull, v3);
    }
    for (; i < n_v4; i += stride64) {
      st_evict_u32x4(d + i, ld_l2keep_u32x4(s + i));
    }
    off = n_v4 << 4;
  } else if ((align_mask & 3u) == 0u && nbytes >= 4ull) {
    const uint64_t n_u32 = nbytes >> 2;
    const uint32_t* const s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* const d = reinterpret_cast<uint32_t*>(dst);
    for (uint64_t i = tid; i < n_u32; i += stride64) {
      d[i] = s[i];
    }
    off = n_u32 << 2;
  }
  if (nbytes - off >= 16ull && (align_mask & 15u) == 0u) {
    if (tid == 0u) {
      st_evict_u32x4(
          reinterpret_cast<uint4*>(dst + off),
          ld_l2keep_u32x4(reinterpret_cast<const uint4*>(src + off)));
    }
    off += 16ull;
  }
  if (nbytes - off >= 4ull && (align_mask & 3u) == 0u) {
    const uint64_t n_u32 = (nbytes - off) >> 2;
    const uint32_t* const s = reinterpret_cast<const uint32_t*>(src + off);
    uint32_t* const d = reinterpret_cast<uint32_t*>(dst + off);
    for (uint64_t i = tid; i < n_u32; i += stride64) {
      d[i] = s[i];
    }
    off += n_u32 << 2;
  }
  for (uint64_t b = off + tid; b < nbytes; b += stride64) {
    dst[b] = src[b];
  }
}

__global__ void __launch_bounds__(kPersistThreads, 4)
pcp_dsa_ws_persist_kernel(PersistParams p) {
  const uint32_t i = blockIdx.x;
  const uint32_t tid = blockIdx.y * kPersistThreads + threadIdx.x;
  const uint32_t stride = gridDim.y * kPersistThreads;

  if (p.wait_before_idx != 0u) {
    pdl_wait();
  }

  const int64_t src_p = load_idx(p.persist_src_ws, i, p.src_is_i64);
  const int64_t dst_mla = load_idx(p.persist_dst_phys, i, p.dst_mla_is_i64);
  const uint8_t* const ws_page = p.ws_raw + static_cast<uint64_t>(src_p) * p.ws_row_stride;
  uint8_t* const mla_dst = p.mla_raw_pool + static_cast<uint64_t>(dst_mla) * p.mla_pool_row_stride;
  uint8_t* idx_dst = nullptr;
  if (p.has_idx_persist != 0u) {
    const int64_t dst_idx = load_idx(p.persist_dst_idx_phys, i, p.dst_idx_is_i64);
    idx_dst = p.idx_raw_pool + static_cast<uint64_t>(dst_idx) * p.idx_pool_row_stride;
  }

  if (p.wait_before_idx == 0u) {
    pdl_wait();
  }

  copy_bytes_strided_persist(ws_page, mla_dst, p.mla_page_bytes, tid, stride);
  if (p.has_idx_persist != 0u) {
    copy_bytes_strided_persist(ws_page + p.mla_page_bytes, idx_dst, p.idx_page_bytes, tid, stride);
  }

  pdl_trigger();
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_idx_i32_or_i64(const tvm::ffi::TensorView& t, uint32_t& is_i64) {
  const DLDataType dt = t.dtype();
  if (dt.code != kDLInt || dt.lanes != 1 || (dt.bits != 32 && dt.bits != 64)) return false;
  is_i64 = (dt.bits == 64) ? 1u : 0u;
  return true;
}

template <typename KernelFn, typename ParamsT>
inline void launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, const ParamsT& params, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, params);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "pcp_dsa_ws_scatter_persist launch failed: " << cudaGetErrorString(err);
}

void RunPcpDsaWsScatterPersist(
    tvm::ffi::TensorView global_packed,
    tvm::ffi::TensorView ws_raw,
    tvm::ffi::TensorView new_ws_pages,
    tvm::ffi::TensorView new_tok_offsets,
    tvm::ffi::TensorView mla_raw_pool,
    tvm::ffi::TensorView idx_raw_pool,
    tvm::ffi::TensorView persist_src_ws,
    tvm::ffi::TensorView persist_dst_phys,
    tvm::ffi::TensorView persist_dst_idx_phys,
    int64_t page_size,
    int64_t mla_row_bytes,
    int64_t idx_data_bytes,
    int64_t idx_scale_bytes,
    int64_t has_mla_persist,
    int64_t has_idx_persist) {
  TVM_FFI_ICHECK_EQ(ws_raw.device().device_type, kDLCUDA);
  const int dev_id = ws_raw.device().device_id;
  TVM_FFI_ICHECK(global_packed.device().device_type == kDLCUDA &&
                 global_packed.device().device_id == dev_id);
  TVM_FFI_ICHECK(new_ws_pages.device().device_type == kDLCUDA &&
                 new_ws_pages.device().device_id == dev_id);
  TVM_FFI_ICHECK(new_tok_offsets.device().device_type == kDLCUDA &&
                 new_tok_offsets.device().device_id == dev_id);

  TVM_FFI_ICHECK(is_u8(global_packed) && is_u8(ws_raw));
  TVM_FFI_ICHECK(global_packed.ndim() == 2 && global_packed.stride(1) == 1 &&
                 global_packed.stride(0) >= 0);
  TVM_FFI_ICHECK(ws_raw.ndim() == 2 && ws_raw.stride(1) == 1 && ws_raw.stride(0) >= 0);

  TVM_FFI_ICHECK(page_size > 0 && page_size <= INT32_MAX);
  TVM_FFI_ICHECK(mla_row_bytes > 0 && mla_row_bytes <= INT32_MAX);
  TVM_FFI_ICHECK(idx_data_bytes >= 0 && idx_data_bytes <= INT32_MAX);
  TVM_FFI_ICHECK(idx_scale_bytes >= 0 && idx_scale_bytes <= INT32_MAX);
  TVM_FFI_ICHECK(has_mla_persist == 0 || has_mla_persist == 1);
  TVM_FFI_ICHECK(has_idx_persist == 0 || has_idx_persist == 1);

  const uint64_t idx_row_bytes =
      static_cast<uint64_t>(idx_data_bytes) + static_cast<uint64_t>(idx_scale_bytes);
  const uint64_t mla_page_bytes =
      static_cast<uint64_t>(page_size) * static_cast<uint64_t>(mla_row_bytes);
  const uint64_t idx_page_bytes = static_cast<uint64_t>(page_size) * idx_row_bytes;
  const uint64_t page_stride = mla_page_bytes + idx_page_bytes;

  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(global_packed.size(1)),
                    static_cast<uint64_t>(mla_row_bytes) + idx_row_bytes);
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(ws_raw.size(1)), page_stride);

  const int64_t t_global64 = global_packed.size(0);
  TVM_FFI_ICHECK(t_global64 >= 0 && t_global64 <= INT32_MAX);

  uint32_t ws_pages_i64 = 0u;
  uint32_t tok_offsets_i64 = 0u;
  TVM_FFI_ICHECK(new_ws_pages.ndim() == 1 && new_ws_pages.IsContiguous() &&
                 new_ws_pages.size(0) == t_global64 &&
                 is_idx_i32_or_i64(new_ws_pages, ws_pages_i64));
  TVM_FFI_ICHECK(new_tok_offsets.ndim() == 1 && new_tok_offsets.IsContiguous() &&
                 new_tok_offsets.size(0) == t_global64 &&
                 is_idx_i32_or_i64(new_tok_offsets, tok_offsets_i64));

  int64_t n_persist64 = 0;
  uint32_t p_src_i64 = 0u;
  uint32_t p_mla_i64 = 0u;
  uint32_t p_idx_i64 = 0u;
  if (has_mla_persist != 0) {
    TVM_FFI_ICHECK(mla_raw_pool.device().device_type == kDLCUDA &&
                   mla_raw_pool.device().device_id == dev_id && is_u8(mla_raw_pool) &&
                   mla_raw_pool.ndim() == 2 && mla_raw_pool.stride(1) == 1 &&
                   mla_raw_pool.stride(0) >= 0 &&
                   static_cast<uint64_t>(mla_raw_pool.size(1)) >= mla_page_bytes);
    TVM_FFI_ICHECK(persist_src_ws.device().device_type == kDLCUDA &&
                   persist_src_ws.device().device_id == dev_id && persist_src_ws.ndim() == 1 &&
                   persist_src_ws.IsContiguous() && is_idx_i32_or_i64(persist_src_ws, p_src_i64));
    TVM_FFI_ICHECK(persist_dst_phys.device().device_type == kDLCUDA &&
                   persist_dst_phys.device().device_id == dev_id && persist_dst_phys.ndim() == 1 &&
                   persist_dst_phys.IsContiguous() &&
                   is_idx_i32_or_i64(persist_dst_phys, p_mla_i64));
    n_persist64 = persist_src_ws.size(0);
    TVM_FFI_ICHECK(n_persist64 >= 0 && n_persist64 <= INT32_MAX &&
                   persist_dst_phys.size(0) == n_persist64);
    if (has_idx_persist != 0) {
      TVM_FFI_ICHECK_GT(idx_page_bytes, 0ull);
      TVM_FFI_ICHECK(idx_raw_pool.device().device_type == kDLCUDA &&
                     idx_raw_pool.device().device_id == dev_id && is_u8(idx_raw_pool) &&
                     idx_raw_pool.ndim() == 2 && idx_raw_pool.stride(1) == 1 &&
                     idx_raw_pool.stride(0) >= 0 &&
                     static_cast<uint64_t>(idx_raw_pool.size(1)) >= idx_page_bytes);
      TVM_FFI_ICHECK(persist_dst_idx_phys.device().device_type == kDLCUDA &&
                     persist_dst_idx_phys.device().device_id == dev_id &&
                     persist_dst_idx_phys.ndim() == 1 && persist_dst_idx_phys.IsContiguous() &&
                     persist_dst_idx_phys.size(0) == n_persist64 &&
                     is_idx_i32_or_i64(persist_dst_idx_phys, p_idx_i64));
    }
  } else {
    TVM_FFI_ICHECK_EQ(has_idx_persist, 0);
  }

  if (t_global64 == 0 && n_persist64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  if (t_global64 > 0) {
    ScatterParams sp{};
    sp.global_packed = static_cast<const uint8_t*>(global_packed.data_ptr());
    sp.ws_raw = static_cast<uint8_t*>(ws_raw.data_ptr());
    sp.new_ws_pages = new_ws_pages.data_ptr();
    sp.new_tok_offsets = new_tok_offsets.data_ptr();
    sp.packed_row_stride = static_cast<uint64_t>(global_packed.stride(0));
    sp.ws_row_stride = static_cast<uint64_t>(ws_raw.stride(0));
    sp.mla_page_bytes = mla_page_bytes;
    sp.idx_scale_base_off =
        mla_page_bytes + static_cast<uint64_t>(page_size) * static_cast<uint64_t>(idx_data_bytes);
    sp.t_global = static_cast<uint32_t>(t_global64);
    sp.mla_row_bytes = static_cast<uint32_t>(mla_row_bytes);
    sp.idx_data_bytes = static_cast<uint32_t>(idx_data_bytes);
    sp.idx_scale_bytes = static_cast<uint32_t>(idx_scale_bytes);
    sp.ws_pages_is_i64 = ws_pages_i64;
    sp.tok_offsets_is_i64 = tok_offsets_i64;

    const uintptr_t gp_addr = reinterpret_cast<uintptr_t>(sp.global_packed);
    const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(sp.ws_raw);
    const bool fast_16 =
        ((sp.mla_row_bytes & 15u) == 0u) && ((sp.idx_data_bytes & 15u) == 0u) &&
        (sp.idx_scale_bytes == 0u || sp.idx_scale_bytes == 4u) &&
        (((gp_addr | ws_addr) & 15u) == 0u) &&
        (((sp.packed_row_stride | sp.ws_row_stride) & 15ull) == 0ull);
    const uint64_t total_v4 =
        (static_cast<uint64_t>(sp.mla_row_bytes) + static_cast<uint64_t>(sp.idx_data_bytes)) >> 4;

    if (fast_16 && total_v4 >= 1ull && total_v4 * kFastTokPerCta <= 0xFFFFFFFFull) {
      const bool fast_32 =
          ((sp.mla_row_bytes & 31u) == 0u) && ((sp.idx_data_bytes & 31u) == 0u) &&
          (((gp_addr | ws_addr) & 31u) == 0u) &&
          (((sp.packed_row_stride | sp.ws_row_stride) & 31ull) == 0ull);
      const uint32_t shift = fast_32 ? 5u : 4u;
      sp.mla_units = sp.mla_row_bytes >> shift;
      sp.total_units = (sp.mla_row_bytes + sp.idx_data_bytes) >> shift;
      sp.div_total_units = make_fast_div_u32(sp.total_units);
      const uint32_t grid_x = (sp.t_global + kFastTokPerCta - 1u) / kFastTokPerCta;
      const bool has_sc = (sp.idx_scale_bytes == 4u);
      if (fast_32) {
        if (has_sc) {
          launch_pdl(
              pcp_dsa_ws_scatter_fast_kernel<true, true>,
              dim3(grid_x),
              dim3(kFastScatterThreads),
              sp,
              stream);
        } else {
          launch_pdl(
              pcp_dsa_ws_scatter_fast_kernel<true, false>,
              dim3(grid_x),
              dim3(kFastScatterThreads),
              sp,
              stream);
        }
      } else {
        if (has_sc) {
          launch_pdl(
              pcp_dsa_ws_scatter_fast_kernel<false, true>,
              dim3(grid_x),
              dim3(kFastScatterThreads),
              sp,
              stream);
        } else {
          launch_pdl(
              pcp_dsa_ws_scatter_fast_kernel<false, false>,
              dim3(grid_x),
              dim3(kFastScatterThreads),
              sp,
              stream);
        }
      }
    } else {
      const uint32_t grid_x = (sp.t_global + kGenericScatterWarps - 1u) / kGenericScatterWarps;
      launch_pdl(
          pcp_dsa_ws_scatter_generic_kernel,
          dim3(grid_x),
          dim3(kGenericScatterThreads),
          sp,
          stream);
    }
  }

  if (n_persist64 > 0) {
    PersistParams pp{};
    pp.ws_raw = static_cast<const uint8_t*>(ws_raw.data_ptr());
    pp.mla_raw_pool = static_cast<uint8_t*>(mla_raw_pool.data_ptr());
    pp.idx_raw_pool =
        (has_idx_persist != 0) ? static_cast<uint8_t*>(idx_raw_pool.data_ptr()) : nullptr;
    pp.persist_src_ws = persist_src_ws.data_ptr();
    pp.persist_dst_phys = persist_dst_phys.data_ptr();
    pp.persist_dst_idx_phys = (has_idx_persist != 0) ? persist_dst_idx_phys.data_ptr() : nullptr;
    pp.ws_row_stride = static_cast<uint64_t>(ws_raw.stride(0));
    pp.mla_pool_row_stride = static_cast<uint64_t>(mla_raw_pool.stride(0));
    pp.idx_pool_row_stride =
        (has_idx_persist != 0) ? static_cast<uint64_t>(idx_raw_pool.stride(0)) : 0ull;
    pp.mla_page_bytes = mla_page_bytes;
    pp.idx_page_bytes = idx_page_bytes;
    pp.n_persist = static_cast<uint32_t>(n_persist64);
    pp.has_idx_persist = static_cast<uint32_t>(has_idx_persist);
    pp.src_is_i64 = p_src_i64;
    pp.dst_mla_is_i64 = p_mla_i64;
    pp.dst_idx_is_i64 = p_idx_i64;
    pp.wait_before_idx = (t_global64 == 0) ? 1u : 0u;

    const uint32_t sm_count = get_sm_count_cached(dev_id);
    const uint64_t total_page_bytes =
        mla_page_bytes + (has_idx_persist != 0 ? idx_page_bytes : 0ull);
    uint32_t ctas_per_page = 1u;
    if (pp.n_persist < sm_count && total_page_bytes >= 16384ull) {
      const uint32_t want = (sm_count + pp.n_persist - 1u) / pp.n_persist;
      const uint32_t max_by_bytes = static_cast<uint32_t>(total_page_bytes / 8192ull);
      ctas_per_page = want < max_by_bytes ? want : max_by_bytes;
      if (ctas_per_page < 1u) ctas_per_page = 1u;
      if (ctas_per_page > 16u) ctas_per_page = 16u;
    }
    launch_pdl(
        pcp_dsa_ws_persist_kernel,
        dim3(pp.n_persist, ctas_per_page),
        dim3(kPersistThreads),
        pp,
        stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunPcpDsaWsScatterPersist);
