// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Persistent Batched
// 2D-Strided NVSwitch Multicast AllGather (`lamport_all_gather_2d_batch`).
//
// Gathers 1..8 contiguous CUDA tensors (each along dim 0 or 2D dim 1) directly into
// caller-provided NVSwitch multicast-mapped symmetric outputs in ONE persistent launch
// and ONE fused NVSwitch exit barrier, reusing `LamportCommBuffer` (`num_stages` in
// `{2, 3}`, `mc_base != 0`, `world_size` in `{2, 4, 6, 8}`):
//   - Zero entry barrier (absorbs rank skew cleanly with 2-slot PingPongMcBuffer).
//   - Zero device metadata allocation (`Ag2dBatchParams` passed by value -> 100% CUDA Graph safe).
//   - 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.b32` ->
//     `st.global.L1::no_allocate.L2::evict_first.v8.b32` streaming (with 128-bit tail/fallback
//     for odd pack counts or 16B-only alignment).
//   - Linear 2D-strided streaming via precomputed `FastDivU32` for `gather_dim == 1`:
//     100% coalesced reads/writes, 100% warp lane utilization for any row width (including
//     `I_local=384/768` weights & swizzled `SWIZZLE_32_4_4` scales), and even CTA load balance.
//   - Disjoint 128B-isolated exit barrier flags matching `lamport_comm.cu` & `lamport_ag_mxfp8.cu`
//     (`flag_base_bytes + kLargeFlagBytes + {kMcAgBarrierOff, kMcAgLocalDoneOff, kMcAgExpectedOff}`),
//     zero mutation of `epochs[0..6]`, and Blackwell PDL (`pdl_wait` / `pdl_trigger`).

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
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

constexpr uint32_t kMaxSegs = 8u;
constexpr uint32_t kThreads = 512u;

// Must match api/comm.py, lamport_comm.cu & lamport_ag_mxfp8.cu buffer layout:
constexpr uint32_t kLargeCtas = 96u;
constexpr uint32_t kLargeFlagsPerCta = 24u;
constexpr uint32_t kFlagStrideU32 = 32u;
constexpr uint64_t kLargeFlagBytes =
    static_cast<uint64_t>(kLargeCtas) * kLargeFlagsPerCta * kFlagStrideU32 * 4ull;  // 294,912 B

// Dedicated 128B-isolated barrier channels for `lamport_all_gather_2d_batch` inside
// unused words [15360..15935] of the 64 KiB MC flag region (completely disjoint from
// gemm_rs [0..15359, 16000..16192, 16320..16352] and main-stream MC AG [16224..16288]).
constexpr uint32_t kMcAg2dBarrierBase = 15360u;
constexpr uint32_t kMcAg2dBarrierStride = 96u;   // 3 x 128B-isolated uint32s per slot
constexpr uint32_t kMcAg2dMaxBarrierSlots = 6u;  // slots 0..5 -> [15360..15935] < 16000
constexpr uint32_t kBarOffBarrier = 0u;
constexpr uint32_t kBarOffLocalDone = 32u;
constexpr uint32_t kBarOffExpected = 64u;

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

struct AgSeg {
  const uint4* src;
  uint4* dst_mc;
  uint64_t rows;            // 1 for gather_dim=0, R for gather_dim=1
  uint64_t row_packs;       // dim=0: total_packs; dim=1: row_bytes / 16
  uint64_t dst_gap_packs;   // dim=0: 0; dim=1: (W - 1) * row_packs
  uint64_t total_units;     // dim=0: total_packs; dim=1: rows * (use_v8 ? row_packs/2 : row_packs)
  FastDivU32 div_row_units; // valid when rows > 1
  uint32_t use_v8;          // 1 iff rows > 1 && 32B-aligned v8 streaming
};

struct Ag2dBatchParams {
  AgSeg segs[kMaxSegs];
  uint64_t self_base;       // local unicast base of comm_buf
  uint64_t mc_base;         // NVSwitch multicast base of comm_buf
  uint64_t mc_flag_off;     // num_stages * stage_bytes + kLargeFlagBytes
  uint32_t bar_base_u32;    // kMcAg2dBarrierBase + barrier_slot * kMcAg2dBarrierStride
  uint32_t num_segs;
};

// ---------------------------------------------------------------------------
// SM100/SM103 Inline PTX Helpers (exact match with lamport_comm.cu)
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

__device__ __forceinline__ void nanosleep_ns(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("nanosleep.u32 %0;" : : "r"(ns));
#else
  (void)ns;
#endif
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_rlx_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void multimem_red_rel_sys_add1(uint32_t* mc_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.red.release.sys.global.add.s32 [%0], 1;"
               :
               : "l"(mc_ptr)
               : "memory");
#else
  (void)mc_ptr;
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void ld_l2_u32x8(const uint4* ptr, uint4& a, uint4& b) {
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

__device__ __forceinline__ uint4 ld_l2_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_mc_l1na_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  // Keep L2 residency (no L2::evict_first) so freshly multicast weights stay hot in L2
  // for immediate downstream GEMMs; source reads still use L2::evict_first.
  asm volatile(
      "st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
               : "memory");
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr + 1), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
               : "memory");
#else
  (void)ptr;
  (void)a;
  (void)b;
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_mc_l1na_u32x4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  (void)ptr;
  (void)v;
  asm volatile("trap;");
#endif
}

template <uint32_t kBlockThreads>
__device__ __forceinline__ void mc_stream_packs_contig(
    const uint4* __restrict__ src,
    uint4* __restrict__ mc_dst,
    uint64_t n_packs,
    uint32_t tid) {
  if (n_packs == 0ull) return;
  const bool aligned32 =
      ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(mc_dst)) & 31u) == 0u;
  if (aligned32) {
    const uint64_t n_v8 = n_packs >> 1;
    uint64_t j = tid;
    for (; j + static_cast<uint64_t>(kBlockThreads) * 3ull < n_v8;
         j += static_cast<uint64_t>(kBlockThreads) * 4ull) {
      uint4 a0, b0, a1, b1, a2, b2, a3, b3;
      ld_l2_u32x8(src + (j << 1), a0, b0);
      ld_l2_u32x8(src + ((j + kBlockThreads) << 1), a1, b1);
      ld_l2_u32x8(src + ((j + kBlockThreads * 2ull) << 1), a2, b2);
      ld_l2_u32x8(src + ((j + kBlockThreads * 3ull) << 1), a3, b3);
      st_mc_l1na_u32x8(mc_dst + (j << 1), a0, b0);
      st_mc_l1na_u32x8(mc_dst + ((j + kBlockThreads) << 1), a1, b1);
      st_mc_l1na_u32x8(mc_dst + ((j + kBlockThreads * 2ull) << 1), a2, b2);
      st_mc_l1na_u32x8(mc_dst + ((j + kBlockThreads * 3ull) << 1), a3, b3);
    }
    for (; j < n_v8; j += kBlockThreads) {
      uint4 a0, b0;
      ld_l2_u32x8(src + (j << 1), a0, b0);
      st_mc_l1na_u32x8(mc_dst + (j << 1), a0, b0);
    }
    if ((n_packs & 1ull) != 0ull && tid == 0u) {
      st_mc_l1na_u32x4(mc_dst + n_packs - 1ull, ld_l2_u32x4(src + n_packs - 1ull));
    }
  } else {
    uint64_t j = tid;
    for (; j + static_cast<uint64_t>(kBlockThreads) * 3ull < n_packs;
         j += static_cast<uint64_t>(kBlockThreads) * 4ull) {
      const uint4 v0 = ld_l2_u32x4(src + j);
      const uint4 v1 = ld_l2_u32x4(src + j + kBlockThreads);
      const uint4 v2 = ld_l2_u32x4(src + j + kBlockThreads * 2ull);
      const uint4 v3 = ld_l2_u32x4(src + j + kBlockThreads * 3ull);
      st_mc_l1na_u32x4(mc_dst + j, v0);
      st_mc_l1na_u32x4(mc_dst + j + kBlockThreads, v1);
      st_mc_l1na_u32x4(mc_dst + j + kBlockThreads * 2ull, v2);
      st_mc_l1na_u32x4(mc_dst + j + kBlockThreads * 3ull, v3);
    }
    for (; j < n_packs; j += kBlockThreads) {
      st_mc_l1na_u32x4(mc_dst + j, ld_l2_u32x4(src + j));
    }
  }
}

__device__ __forceinline__ void cta_sector_range(
    uint64_t total_units,
    uint32_t bid,
    uint32_t n_ctas,
    uint64_t& beg,
    uint64_t& end) {
  const uint64_t sectors = (total_units + 31ull) >> 5;
  const uint64_t q = sectors / n_ctas;
  const uint64_t rem = sectors - q * n_ctas;
  const uint64_t s_beg = static_cast<uint64_t>(bid) * q +
                         (bid < rem ? static_cast<uint64_t>(bid) : rem);
  const uint64_t s_end = s_beg + q + (bid < rem ? 1ull : 0ull);
  beg = (s_beg << 5) < total_units ? (s_beg << 5) : total_units;
  end = (s_end << 5) < total_units ? (s_end << 5) : total_units;
}

template <int kWorldSize>
__global__ void __launch_bounds__(kThreads, 1)
lamport_all_gather_2d_batch_kernel(Ag2dBatchParams p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t n_ctas = gridDim.x;

  pdl_wait();

  for (uint32_t s = 0u; s < p.num_segs; ++s) {
    const AgSeg& seg = p.segs[s];
    uint32_t bid = blockIdx.x + s;
    if (bid >= n_ctas) bid %= n_ctas;

    uint64_t beg = 0ull, end = 0ull;
    cta_sector_range(seg.total_units, bid, n_ctas, beg, end);
    if (beg >= end) continue;

    if (seg.rows == 1ull) {
      mc_stream_packs_contig<kThreads>(seg.src + beg, seg.dst_mc + beg, end - beg, tid);
    } else if (seg.use_v8 != 0u) {
      const uint4* const src = seg.src;
      uint4* const dst_mc = seg.dst_mc;
      const uint64_t gap = seg.dst_gap_packs;
      const FastDivU32 fd = seg.div_row_units;
      uint64_t u = beg + tid;
      for (; u + static_cast<uint64_t>(kThreads) * 3ull < end;
           u += static_cast<uint64_t>(kThreads) * 4ull) {
        const uint64_t u0 = u;
        const uint64_t u1 = u + kThreads;
        const uint64_t u2 = u + kThreads * 2ull;
        const uint64_t u3 = u + kThreads * 3ull;
        uint4 a0, b0, a1, b1, a2, b2, a3, b3;
        ld_l2_u32x8(src + (u0 << 1), a0, b0);
        ld_l2_u32x8(src + (u1 << 1), a1, b1);
        ld_l2_u32x8(src + (u2 << 1), a2, b2);
        ld_l2_u32x8(src + (u3 << 1), a3, b3);
        const uint64_t r0 = fast_div_u32(static_cast<uint32_t>(u0), fd);
        const uint64_t r1 = fast_div_u32(static_cast<uint32_t>(u1), fd);
        const uint64_t r2 = fast_div_u32(static_cast<uint32_t>(u2), fd);
        const uint64_t r3 = fast_div_u32(static_cast<uint32_t>(u3), fd);
        st_mc_l1na_u32x8(dst_mc + (u0 << 1) + r0 * gap, a0, b0);
        st_mc_l1na_u32x8(dst_mc + (u1 << 1) + r1 * gap, a1, b1);
        st_mc_l1na_u32x8(dst_mc + (u2 << 1) + r2 * gap, a2, b2);
        st_mc_l1na_u32x8(dst_mc + (u3 << 1) + r3 * gap, a3, b3);
      }
      for (; u < end; u += kThreads) {
        uint4 a0, b0;
        ld_l2_u32x8(src + (u << 1), a0, b0);
        const uint64_t r0 = fast_div_u32(static_cast<uint32_t>(u), fd);
        st_mc_l1na_u32x8(dst_mc + (u << 1) + r0 * gap, a0, b0);
      }
    } else {
      const uint4* const src = seg.src;
      uint4* const dst_mc = seg.dst_mc;
      const uint64_t gap = seg.dst_gap_packs;
      const FastDivU32 fd = seg.div_row_units;
      uint64_t u = beg + tid;
      for (; u + static_cast<uint64_t>(kThreads) * 3ull < end;
           u += static_cast<uint64_t>(kThreads) * 4ull) {
        const uint64_t u0 = u;
        const uint64_t u1 = u + kThreads;
        const uint64_t u2 = u + kThreads * 2ull;
        const uint64_t u3 = u + kThreads * 3ull;
        const uint4 v0 = ld_l2_u32x4(src + u0);
        const uint4 v1 = ld_l2_u32x4(src + u1);
        const uint4 v2 = ld_l2_u32x4(src + u2);
        const uint4 v3 = ld_l2_u32x4(src + u3);
        const uint64_t r0 = fast_div_u32(static_cast<uint32_t>(u0), fd);
        const uint64_t r1 = fast_div_u32(static_cast<uint32_t>(u1), fd);
        const uint64_t r2 = fast_div_u32(static_cast<uint32_t>(u2), fd);
        const uint64_t r3 = fast_div_u32(static_cast<uint32_t>(u3), fd);
        st_mc_l1na_u32x4(dst_mc + u0 + r0 * gap, v0);
        st_mc_l1na_u32x4(dst_mc + u1 + r1 * gap, v1);
        st_mc_l1na_u32x4(dst_mc + u2 + r2 * gap, v2);
        st_mc_l1na_u32x4(dst_mc + u3 + r3 * gap, v3);
      }
      for (; u < end; u += kThreads) {
        const uint4 v0 = ld_l2_u32x4(src + u);
        const uint64_t r0 = fast_div_u32(static_cast<uint32_t>(u), fd);
        st_mc_l1na_u32x4(dst_mc + u + r0 * gap, v0);
      }
    }
  }

  // Single fused NVSwitch exit barrier on dedicated barrier channel (disjoint from main-stream MC AG).
  __syncthreads();
  if (tid == 0u) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    uint32_t* const f_uc =
        reinterpret_cast<uint32_t*>(p.self_base + p.mc_flag_off) + p.bar_base_u32;
    uint32_t old_done;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old_done)
                 : "l"(f_uc + kBarOffLocalDone)
                 : "memory");
    if (old_done + 1u == n_ctas) {
      st_relaxed_gpu_u32(f_uc + kBarOffLocalDone, 0u);
      const uint32_t target =
          ld_relaxed_gpu_u32(f_uc + kBarOffExpected) + static_cast<uint32_t>(kWorldSize);
      st_relaxed_gpu_u32(f_uc + kBarOffExpected, target);
      uint32_t* const bar_mc =
          reinterpret_cast<uint32_t*>(p.mc_base + p.mc_flag_off) + p.bar_base_u32 + kBarOffBarrier;
      multimem_red_rel_sys_add1(bar_mc);
      const uint32_t* const bar_uc = f_uc + kBarOffBarrier;
      if (static_cast<int32_t>(ld_acq_u32(bar_uc) - target) < 0) {
        while (static_cast<int32_t>(ld_rlx_sys_u32(bar_uc) - target) < 0) {
          nanosleep_ns(32u);
        }
        (void)ld_acq_u32(bar_uc);
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      pdl_trigger();
    }
  }
}

template <int kWorldSize>
void launch_2d_batch(const Ag2dBatchParams& p, uint32_t grid_ctas, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_all_gather_2d_batch_kernel<kWorldSize>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather_2d_batch launch failed: " << cudaGetErrorString(err);
}

// Host TVM-FFI entrypoint:
//   dev_anchor: CUDA tensor on target device (ensures TVM-FFI syncs PyTorch's active stream
//               for non-default aux streams & CUDA Graph capture; never read/written).
//   seg_meta_cpu: fixed CPU contiguous int64[>=num_segs, 5]:
//     [src_ptr, dst_mc_base, rows, row_packs, dst_stride_packs]
void RunLamportAllGather2dBatch(
    tvm::ffi::TensorView dev_anchor,
    tvm::ffi::TensorView seg_meta_cpu,
    int64_t num_segs,
    int64_t self_base_i64,
    int64_t mc_base,
    int64_t world_size,
    int64_t stage_bytes,
    int64_t num_stages,
    int64_t max_ctas,
    int64_t barrier_slot) {
  TVM_FFI_ICHECK_EQ(dev_anchor.device().device_type, kDLCUDA);
  const int dev_id = dev_anchor.device().device_id;
  TVM_FFI_ICHECK(world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8)
      << "lamport_all_gather_2d_batch supports world_size in {2, 4, 6, 8}, got " << world_size;
  TVM_FFI_ICHECK(num_stages == 2 || num_stages == 3)
      << "lamport_all_gather_2d_batch: num_stages must be 2 or 3, got " << num_stages;
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 && stage_bytes >= world_size * 16);
  TVM_FFI_ICHECK(max_ctas >= 0)
      << "lamport_all_gather_2d_batch: max_ctas must be >= 0, got " << max_ctas;
  TVM_FFI_ICHECK(barrier_slot >= 0 && barrier_slot < static_cast<int64_t>(kMcAg2dMaxBarrierSlots))
      << "lamport_all_gather_2d_batch: barrier_slot must be in [0, 5], got " << barrier_slot;

  const uint64_t self_base = static_cast<uint64_t>(self_base_i64);
  const uint64_t mc_u64 = static_cast<uint64_t>(mc_base);
  TVM_FFI_ICHECK(self_base != 0ull && (self_base & 15ull) == 0ull);
  TVM_FFI_ICHECK(mc_u64 != 0ull && (mc_u64 & 15ull) == 0ull)
      << "lamport_all_gather_2d_batch requires 16B-aligned non-zero mc_base";

  TVM_FFI_ICHECK(seg_meta_cpu.device().device_type == kDLCPU && seg_meta_cpu.ndim() == 2 &&
                 seg_meta_cpu.IsContiguous() && seg_meta_cpu.size(1) == 5);
  TVM_FFI_ICHECK(seg_meta_cpu.dtype().code == kDLInt && seg_meta_cpu.dtype().bits == 64 &&
                 seg_meta_cpu.dtype().lanes == 1);

  TVM_FFI_ICHECK(num_segs >= 1 && num_segs <= static_cast<int64_t>(kMaxSegs) &&
                 num_segs <= seg_meta_cpu.size(0))
      << "lamport_all_gather_2d_batch supports 1..8 segments, got " << num_segs;

  Ag2dBatchParams p{};
  p.self_base = self_base;
  p.mc_base = mc_u64;
  p.mc_flag_off =
      static_cast<uint64_t>(num_stages) * static_cast<uint64_t>(stage_bytes) + kLargeFlagBytes;
  p.bar_base_u32 = kMcAg2dBarrierBase + static_cast<uint32_t>(barrier_slot) * kMcAg2dBarrierStride;

  const int64_t* meta = static_cast<const int64_t*>(seg_meta_cpu.data_ptr());
  uint32_t active = 0u;
  uint64_t total_sectors = 0ull;
  for (int64_t i = 0; i < num_segs; ++i) {
    const uint64_t src_addr = static_cast<uint64_t>(meta[i * 5 + 0]);
    const uint64_t dst_mc_addr = static_cast<uint64_t>(meta[i * 5 + 1]);
    const int64_t rows_i = meta[i * 5 + 2];
    const int64_t row_packs_i = meta[i * 5 + 3];
    const int64_t dst_stride_packs_i = meta[i * 5 + 4];
    TVM_FFI_ICHECK(rows_i >= 0 && row_packs_i >= 0 && dst_stride_packs_i >= row_packs_i);
    if (rows_i == 0 || row_packs_i == 0) continue;

    TVM_FFI_ICHECK(src_addr != 0ull && (src_addr & 15ull) == 0ull)
        << "lamport_all_gather_2d_batch: segment " << i << " src_ptr not 16B aligned";
    TVM_FFI_ICHECK(dst_mc_addr != 0ull && (dst_mc_addr & 15ull) == 0ull)
        << "lamport_all_gather_2d_batch: segment " << i << " dst_mc_ptr not 16B aligned";

    const uint64_t rows = static_cast<uint64_t>(rows_i);
    const uint64_t row_packs = static_cast<uint64_t>(row_packs_i);
    const uint64_t dst_stride_packs = static_cast<uint64_t>(dst_stride_packs_i);
    const uint64_t total_packs = rows * row_packs;
    total_sectors += (total_packs + 31ull) >> 5;

    AgSeg& seg = p.segs[active++];
    seg.src = reinterpret_cast<const uint4*>(src_addr);
    seg.dst_mc = reinterpret_cast<uint4*>(dst_mc_addr);
    seg.rows = rows;
    seg.row_packs = row_packs;
    seg.dst_gap_packs = dst_stride_packs - row_packs;
    if (rows == 1ull) {
      TVM_FFI_ICHECK_EQ(seg.dst_gap_packs, 0ull);
      seg.total_units = row_packs;
      seg.use_v8 = 0u;
    } else {
      const bool can_v8 =
          ((row_packs & 1ull) == 0ull) && ((dst_stride_packs & 1ull) == 0ull) &&
          (((src_addr | dst_mc_addr) & 31ull) == 0ull);
      const uint64_t row_units = can_v8 ? (row_packs >> 1) : row_packs;
      const uint64_t total_units = rows * row_units;
      TVM_FFI_ICHECK(row_units <= 0xFFFFFFFFull && total_units <= 0xFFFFFFFFull)
          << "lamport_all_gather_2d_batch: 2D segment exceeds uint32 unit index limit";
      seg.total_units = total_units;
      seg.div_row_units = make_fast_div_u32(static_cast<uint32_t>(row_units));
      seg.use_v8 = can_v8 ? 1u : 0u;
    }
  }
  if (active == 0u) return;
  p.num_segs = active;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t max_ctas_u32 =
      (max_ctas <= 0)
          ? 0u
          : (static_cast<uint64_t>(max_ctas) > 0xFFFFFFFFull ? 0xFFFFFFFFu
                                                             : static_cast<uint32_t>(max_ctas));
  const uint32_t cap_ctas =
      (max_ctas_u32 > 0u && max_ctas_u32 < sm_count) ? max_ctas_u32 : sm_count;
  const uint32_t grid_ctas = static_cast<uint32_t>(
      total_sectors < cap_ctas ? (total_sectors > 0ull ? total_sectors : 1ull) : cap_ctas);

  switch (world_size) {
    case 2: launch_2d_batch<2>(p, grid_ctas, stream); break;
    case 4: launch_2d_batch<4>(p, grid_ctas, stream); break;
    case 6: launch_2d_batch<6>(p, grid_ctas, stream); break;
    case 8: launch_2d_batch<8>(p, grid_ctas, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportAllGather2dBatch);
