// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for MNNVL Lamport
// AllGather & ReduceScatter (`lamport_all_gather`, `lamport_reduce_scatter`).
//
// Two size-specialized regimes sharing the same 3-stage symmetric allocation
// (`3 * stage_bytes` data + `288 KiB` 128B-isolated per-CTA sync flags):
//   1. Direct 3-Stage Lock-Free Lamport (`total_bytes <= stage_bytes`, Decode &
//      medium payloads): fine-grained 1-pack/thread grid (`128` threads/CTA AG,
//      ring-rotated role-specialized `256` threads/CTA RS), zero entry barrier,
//      zero exit system fence (`red.async.release.global.gpu`), early PDL trigger,
//      direct register write for AG own shard, ready-first out-of-order polling
//      for rank-skew tolerance, 256-bit non-polluting (`L1::no_allocate.L2::evict_first`)
//      `prev1` sentinel clearing with CUDA-Graph-safe minimum CTA floor,
//      and optional fused Direct-Scatter (`dst_row_indices` global `[W*M]` or
//      per-rank local `[M]`).
//   2. Single-Launch CTA-Major Large-Payload Path (`total_bytes > stage_bytes`
//      with `stage_bytes >= 1 MiB`; 96 CTAs):
//      Reuses stages 0+1 (`<= 2 * stage_bytes`, leaving stage 2 clean sentinel for
//      seamless Direct <-> Large transitions), zero sentinel clearing, zero
//      payload sanitization, and unified per-CTA credit/enter sync:
//        - ReduceScatter (`W in {2, 4, 6, 8}`, 512 threads/CTA): 1-Hop peer-by-peer
//          4x-unrolled P2P burst into packed `(W - 1)` slots + 1 fence + 2x-unrolled
//          exact FP32 reduction (0 ULP vs FP32 reference).
//        - AllGather (`W in {2, 4, 6, 8}`):
//            * NVSwitch (`mc_base != 0`, 288 threads/CTA): L2-resident 1-Hop
//              Latin-Square pipelined TMA push (`1` TMA producer warp + `4` zero-wait
//              TMA consumer warps + `4` own-shard warps), `red.async.release.global.sys`
//              signaling (zero `MEMBAR.ALL.SYS` stall), 4-slot pipelining for rank-skew
//              resilience, and zero-overhead fused Direct-Scatter.
//            * Non-Multicast (`mc_base == 0`, 576 threads/CTA): L2-resident 2-Lane
//              Pipelined TMA Ring (`2` async TMA producer warps + `16` consumer warps).
//
// GPU-resident state `epochs[7]` (`uint32_t`):
//   [0] = cur_stage in {0, 1, 2}
//   [1] = cta_done_cnt  (0 between calls)
//   [2..4] = dirty_packs in stage 0..2
//   [5] = large_epoch   (monotonic counter for Large path, starts at 0)
//   [6] = last_was_large (0 after Direct, 1 after Large)
//
// Build macros:
//   LAOYAO_LAMPORT_OP:    0 = all_gather (dtype-agnostic bitwise), 1 = reduce_scatter
//   LAOYAO_LAMPORT_DTYPE: (only when OP == 1) 0 = bf16, 1 = fp16, 2 = fp32

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

#ifndef LAOYAO_LAMPORT_OP
#error "LAOYAO_LAMPORT_OP must be defined (0=all_gather, 1=reduce_scatter)"
#endif

#if LAOYAO_LAMPORT_OP == 1 && !defined(LAOYAO_LAMPORT_DTYPE)
#error "LAOYAO_LAMPORT_DTYPE must be defined for reduce_scatter (0=bf16, 1=fp16, 2=fp32)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kSentinelU32 = 0x80000000u;
constexpr uint32_t kMaxWorldSize = 8u;

// Large-payload CTA-major single-buffer parameters (must match api/comm.py _LARGE_FLAG_BYTES):
constexpr uint32_t kLargeCtas = 96u;             // ~65% of 148 B300 SMs
// CUDA-Graph-safe minimum CTA floor for Direct-path dirty-stage clearing (host cannot read
// GPU-resident `epochs[2..4]`; capped by stage capacity for dedicated tiny buffers).
constexpr uint32_t kMinDirectClearCtas = 64u;
constexpr uint32_t kLargeThreads = 512u;
constexpr uint32_t kLargeFlagsPerCta = 24u;      // [0..7]=data, [8..15]=credit, [16..23]=enter
constexpr uint32_t kFlagStrideU32 = 32u;         // 128B cache-line isolated per flag
constexpr uint64_t kLargeFlagBytes =
    static_cast<uint64_t>(kLargeCtas) * kLargeFlagsPerCta * kFlagStrideU32 * 4ull;  // 294,912 B
constexpr uint64_t kLargeMinStageBytes = 1024ull * 1024ull;  // keep tiny stage_bytes on Direct

// Shared with gemm_rs.cu (64 KiB MC flag region at num_stages*stage_bytes + kLargeFlagBytes):
constexpr uint32_t kMcSlotDone0Off = 16000u;
constexpr uint32_t kMcSlotDone1Off = 16032u;
constexpr uint32_t kMcSlotNeed0Off = 16096u;
constexpr uint32_t kMcSlotNeed1Off = 16128u;
constexpr uint32_t kMcAsyncActiveOff = 16192u;

struct LamportParams {
  const uint4* in_ptr;
  uint4* out_ptr;
  uint64_t peer_ptrs[kMaxWorldSize];  // ring-rotated on host: [0]=self, [s]=(rank+s)%W
  uint64_t mc_base;
  uint64_t out_mc_ptr;                // non-zero for 1-pass Direct Symmetric Output MC AG
  uint64_t flag_base_bytes;           // num_stages * stage_bytes (2* or 3*stage_bytes)
  uint32_t* epochs;
  const void* dst_idx_ptr;            // nullptr if no scatter, else int32_t* or int64_t*
  const void* local_idx_ptr;          // non-null only for Large AG fused local-index gather
  uint64_t stage_packs;
  uint64_t rank_stride_packs;
  uint64_t shard_pack_off;            // pack offset within rank shard (Direct chunked scatter)
  uint64_t ring_slot_stride_bytes;    // per-chunk byte stride for Large AG (MC & Ring, 256B aligned)
  uint64_t mc_idx_region_bytes;       // MC Large disjoint tail local-idx region bytes (256B aligned)
  uint32_t chunk_packs;
  uint32_t rank;
  uint32_t num_rows;                  // M (dim-0 size of x)
  uint32_t row_packs;                 // row_nbytes / 16 (Direct-Scatter)
  uint32_t ring_waves;                // waves per CTA for Large AG (MC & Ring)
  uint32_t ring_lane_units;           // units/lane (Ring) or units/wave (MC)
  uint32_t mc_idx_rank_stride_bytes;  // MC Large per-rank local-idx stride bytes (128B aligned)
  uint32_t local_idx_is_i64;          // 1 if local_idx_ptr points to int64_t, 0 if int32_t
  uint32_t barrier_slot;              // Direct MC AG exit barrier slot in [0, 7]
};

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

__device__ __forceinline__ uint4 sanitize_pack(uint4 v) {
  if (v.x == kSentinelU32) v.x = 0u;
  if (v.y == kSentinelU32) v.y = 0u;
  if (v.z == kSentinelU32) v.z = 0u;
  if (v.w == kSentinelU32) v.w = 0u;
  return v;
}

__device__ __forceinline__ bool is_dirty_pack(const uint4& v) {
  return (v.x == kSentinelU32) | (v.y == kSentinelU32) |
         (v.z == kSentinelU32) | (v.w == kSentinelU32);
}

__device__ __forceinline__ uint4 ld_g_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

#if LAOYAO_LAMPORT_OP == 1
__device__ __forceinline__ uint4 ld_cs_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}
#endif

#if LAOYAO_LAMPORT_OP == 0 || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1000)
__device__ __forceinline__ uint4 ld_volatile_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}
#endif

#if LAOYAO_LAMPORT_OP == 1
__device__ __forceinline__ void st_g_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
#endif

__device__ __forceinline__ void st_cs_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_cs_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "st.global.L1::no_allocate.L2::evict_first.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#else
  st_cs_u32x4(ptr, a);
  st_cs_u32x4(ptr + 1, b);
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void ld_l2_u32x8(const uint4* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(ptr));
#else
  a = ld_g_u32x4(ptr);
  b = ld_g_u32x4(ptr + 1);
#endif
}

#if LAOYAO_LAMPORT_OP == 1
__device__ __forceinline__ void st_rlx_sys_p2p_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  // Keep remote P2P writes L2-resident (no L2::evict_first) so peer's immediate reduce hits L2.
  asm volatile(
      "st.relaxed.sys.global.L1::no_allocate.v8.b32 "
      "[%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#else
  st_relaxed_sys_u32x4(ptr, a);
  st_relaxed_sys_u32x4(ptr + 1, b);
#endif
}

__device__ __forceinline__ uint4 ld_rlx_sys_l1na_u32x4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint4 v;
  asm volatile(
      "ld.relaxed.sys.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr)
      : "memory");
  return v;
#else
  return ld_volatile_u32x4(ptr);
#endif
}

__device__ __forceinline__ void ld_rlx_sys_l1na_u32x8(const uint4* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "ld.relaxed.sys.global.L1::no_allocate.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(ptr)
      : "memory");
#else
  a = ld_volatile_u32x4(ptr);
  b = ld_volatile_u32x4(ptr + 1);
#endif
}
#endif

#if LAOYAO_LAMPORT_OP == 0
__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}
#endif

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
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

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* ptr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

// Drain any in-flight async 2-slot NVSwitch ping-pong `gemm_reduce_scatter` before reusing
// stages 0..1. Fast-path cost is zero when `mc_base == 0` or `kMcAsyncActiveOff == 0`.
__device__ __forceinline__ void drain_mc_async_slots(const LamportParams& p) {
  if (p.mc_base == 0ull) return;
  const uint64_t mc_flag_off = 3ull * p.stage_packs * 16ull + kLargeFlagBytes;
  const uint32_t* const f = reinterpret_cast<const uint32_t*>(p.peer_ptrs[0] + mc_flag_off);
  if (ld_relaxed_gpu_u32(f + kMcAsyncActiveOff) == 0u) return;
  if (threadIdx.x == 0u) {
    const uint32_t n0 = ld_relaxed_gpu_u32(f + kMcSlotNeed0Off);
    if (static_cast<int32_t>(ld_acq_u32(f + kMcSlotDone0Off) - n0) < 0) {
      while (static_cast<int32_t>(ld_rlx_sys_u32(f + kMcSlotDone0Off) - n0) < 0) {
        nanosleep_ns(32u);
      }
      (void)ld_acq_u32(f + kMcSlotDone0Off);
    }
    const uint32_t n1 = ld_relaxed_gpu_u32(f + kMcSlotNeed1Off);
    if (static_cast<int32_t>(ld_acq_u32(f + kMcSlotDone1Off) - n1) < 0) {
      while (static_cast<int32_t>(ld_rlx_sys_u32(f + kMcSlotDone1Off) - n1) < 0) {
        nanosleep_ns(32u);
      }
      (void)ld_acq_u32(f + kMcSlotDone1Off);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void clear_mc_async_active(const LamportParams& p) {
  if (p.mc_base == 0ull) return;
  const uint64_t mc_flag_off = 3ull * p.stage_packs * 16ull + kLargeFlagBytes;
  uint32_t* const f = reinterpret_cast<uint32_t*>(p.peer_ptrs[0] + mc_flag_off);
  if (ld_relaxed_gpu_u32(f + kMcAsyncActiveOff) != 0u) {
    st_relaxed_gpu_u32(f + kMcAsyncActiveOff, 0u);
  }
}

__device__ __forceinline__ void cta_pack_range(
    uint32_t total_packs,
    uint32_t& beg,
    uint32_t& end) {
  // Align CTA boundaries to 32-pack (512B warp-coalesced) sectors for full HBM/NVLink bursts.
  const uint32_t sectors = (total_packs + 31u) >> 5;
  const uint32_t q = sectors / gridDim.x;
  const uint32_t r = sectors - q * gridDim.x;
  const uint32_t s_beg = blockIdx.x * q + (blockIdx.x < r ? blockIdx.x : r);
  const uint32_t s_end = s_beg + q + (blockIdx.x < r ? 1u : 0u);
  beg = s_beg << 5;
  end = s_end << 5;
  if (beg > total_packs) beg = total_packs;
  if (end > total_packs) end = total_packs;
}

__device__ __forceinline__ void clear_stage_sentinel_strided(
    uint4* dst,
    uint32_t packs,
    uint32_t tid,
    uint32_t stride) {
  const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
  const uint64_t stride64 = static_cast<uint64_t>(stride);
  if ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u) {
    const uint32_t n_v8 = packs >> 1;
    const uint64_t step = stride64 << 1;
    uint4* ptr = dst + (static_cast<uint64_t>(tid) << 1);
    uint4* const end = dst + (static_cast<uint64_t>(n_v8) << 1);
    uint4* const end4 = (static_cast<uint64_t>(n_v8) > stride64 * 3ull) ? (end - step * 3ull) : dst;
    for (; ptr < end4; ptr += step * 4ull) {
      st_cs_u32x8(ptr, sentinel, sentinel);
      st_cs_u32x8(ptr + step, sentinel, sentinel);
      st_cs_u32x8(ptr + step * 2ull, sentinel, sentinel);
      st_cs_u32x8(ptr + step * 3ull, sentinel, sentinel);
    }
    for (; ptr < end; ptr += step) {
      st_cs_u32x8(ptr, sentinel, sentinel);
    }
    if ((packs & 1u) != 0u && tid == 0u) {
      st_cs_u32x4(dst + (packs - 1u), sentinel);
    }
  } else {
    uint64_t idx = tid;
    for (; idx + stride64 * 3ull < packs; idx += stride64 * 4ull) {
      st_cs_u32x4(dst + idx, sentinel);
      st_cs_u32x4(dst + idx + stride64, sentinel);
      st_cs_u32x4(dst + idx + stride64 * 2ull, sentinel);
      st_cs_u32x4(dst + idx + stride64 * 3ull, sentinel);
    }
    for (; idx < packs; idx += stride64) {
      st_cs_u32x4(dst + idx, sentinel);
    }
  }
}

template <int kWorldSize>
__device__ __forceinline__ int ring_peer(uint32_t rank, int step) {
  const int dst = static_cast<int>(rank) + step;
  return dst < kWorldSize ? dst : (dst - kWorldSize);
}

// Compile-time unrolled lookup avoids spilling LamportParams to local stack on dynamic indices.
template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_ptr(const LamportParams& p, uint32_t idx) {
  uint64_t ptr = p.peer_ptrs[0];
#pragma unroll
  for (int s = 1; s < kWorldSize; ++s) {
    if (idx == static_cast<uint32_t>(s)) ptr = p.peer_ptrs[s];
  }
  return ptr;
}

__device__ __forceinline__ uint32_t* large_flag_ptr(
    uint64_t base_plus_flag_off,
    uint32_t cta,
    uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_flag_off) +
         (static_cast<uint64_t>(cta) * kLargeFlagsPerCta + idx) * kFlagStrideU32;
}

__device__ __forceinline__ uint64_t compute_cta_cap_packs(uint64_t stage_packs) {
  return ((2ull * stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
}

// Unified entry sync for all Large-path kernels (AG Ring2Lane & RS 1-Hop):
//   - Steady-state Large -> Large: wait per-CTA credit_free from all W-1 peers (0 ns in flight).
//   - First Large or Direct -> Large: 1-hop enter_ready barrier so all peers finish prior Direct
//     reads, and restore stage 2 to sentinel if dirty so Large->Direct always starts clean.
template <int kWorldSize, uint32_t kBlockThreads = kLargeThreads>
__device__ __forceinline__ uint32_t large_enter_sync(
    const LamportParams& p,
    uint64_t flag_off) {
  drain_mc_async_slots(p);
  const uint64_t self_base = p.peer_ptrs[0];
  const uint32_t ep = p.epochs[5] + 1u;
  const uint32_t last_was_large = p.epochs[6];
  if (last_was_large == 0u) {
    if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
      const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
      const int src = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
      for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
        st_release_sys_u32(large_flag_ptr(peer_base + flag_off, c, 16u + p.rank), ep);
        while (static_cast<int32_t>(
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, c, 16u + src)) - ep) < 0) {
        }
      }
    }
    __syncthreads();
    const uint32_t dirty2 = p.epochs[4];
    if (dirty2 > 0u) {
      clear_stage_sentinel_strided(
          reinterpret_cast<uint4*>(self_base) + 2ull * p.stage_packs,
          dirty2,
          blockIdx.x * kBlockThreads + threadIdx.x,
          gridDim.x * kBlockThreads);
      __syncthreads();
      if (threadIdx.x == 0u) {
        __threadfence_system();
      }
      __syncthreads();
    }
  } else {
    if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
      const int peer = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
      for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
        while (static_cast<int32_t>(
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, c, 8u + peer)) - (ep - 1u)) <
               0) {
        }
      }
    }
    __syncthreads();
  }
  return ep;
}

// Unified exit sync for all Large-path kernels:
//   - Fences local out_ptr stores & stage-2 clears, sends credit_free=ep to all W-1 peers,
//     and updates epochs[0..6] on last CTA (marking stages 0 & 1 dirty and pointing cur_stage=2).
template <int kWorldSize>
__device__ __forceinline__ void large_exit_sync(
    const LamportParams& p,
    uint64_t flag_off,
    uint32_t ep,
    uint64_t used_packs) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
    for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
      st_release_sys_u32(large_flag_ptr(peer_base + flag_off, c, 8u + p.rank), ep);
    }
  }
  if (threadIdx.x == 0u) {
    const uint32_t done = atomic_add_acq_rel_gpu(&p.epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      const uint32_t d0 = static_cast<uint32_t>(
          used_packs < p.stage_packs ? used_packs : p.stage_packs);
      const uint32_t d1 = static_cast<uint32_t>(
          used_packs > p.stage_packs ? (used_packs - p.stage_packs) : 0ull);
      if (d0 > p.epochs[2]) p.epochs[2] = d0;
      if (d1 > p.epochs[3]) p.epochs[3] = d1;
      p.epochs[4] = 0u;
      p.epochs[0] = 2u;   // stage 2 is guaranteed clean sentinel for next Direct call
      p.epochs[5] = ep;   // advance monotonic large_epoch
      p.epochs[6] = 1u;   // last_was_large = 1
      p.epochs[1] = 0u;
      clear_mc_async_active(p);
      __threadfence();
    }
  }
  __syncthreads();
  pdl_trigger();
}

struct StageCtx {
  uint32_t cur_stage;
  uint32_t dirty_stage;
  uint32_t next_stage;
  uint32_t dirty_packs;
  uint32_t next_dirty_packs;
  uint64_t cur_off;
  uint64_t rank_off;
  uint4* cur_local;
  uint4* dirty_local;
  uint4* next_local;
};

__device__ __forceinline__ StageCtx load_stage_ctx(const LamportParams& p) {
  if (p.epochs[6] != 0u) {
    drain_mc_async_slots(p);
  }
  StageCtx ctx{};
  ctx.cur_stage = p.epochs[0];
  // Clear `prev1 = (cur_stage + 2) % 3` after send (guaranteed untouched by peers until cur+2).
  // If transitioning directly from Large (stages 0 & 1 dirty, cur_stage = 2), `next_stage = 0`
  // has `next_dirty_packs > 0` and is cleared BEFORE send(cur_stage) (zero race with peers!).
  ctx.dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.next_stage = (ctx.cur_stage + 1u == 3u) ? 0u : (ctx.cur_stage + 1u);
  ctx.dirty_packs = p.epochs[2u + ctx.dirty_stage];
  ctx.next_dirty_packs = p.epochs[2u + ctx.next_stage];
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  const uint64_t dirty_off = static_cast<uint64_t>(ctx.dirty_stage) * p.stage_packs;
  const uint64_t next_off = static_cast<uint64_t>(ctx.next_stage) * p.stage_packs;
  ctx.rank_off = static_cast<uint64_t>(p.rank) * p.chunk_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + dirty_off;
  ctx.next_local = local_base + next_off;
  return ctx;
}

// Lock-free Large->Direct next-stage clear: every sender CTA in [0, send_ctas) clears its slice
// of `next_stage` and system-fences before transmitting its non-empty `cur_stage` packs to peers,
// guaranteeing zero spin-wait and zero cross-stage race even with 1 SM or gridDim.x > max_residency.
__device__ __forceinline__ void clear_next_stage_if_dirty_lockfree(
    const StageCtx& ctx,
    uint32_t sender_id,
    uint32_t send_ctas,
    uint32_t block_threads) {
  if (ctx.next_dirty_packs > 0u && sender_id < send_ctas) {
    clear_stage_sentinel_strided(
        ctx.next_local,
        ctx.next_dirty_packs,
        sender_id * block_threads + threadIdx.x,
        send_ctas * block_threads);
    __syncthreads();
    if (threadIdx.x == 0u) {
      __threadfence_system();
    }
    __syncthreads();
  }
}

// Lock-free last-CTA-wins Direct epoch commit (zero CTA-0 spin-wait, safe under partial SM residency).
__device__ __forceinline__ void finish_direct_epoch(
    const LamportParams& p,
    const StageCtx& ctx,
    uint32_t cur_dirty_packs) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t done = atomic_add_acq_rel_gpu(&p.epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      p.epochs[2u + ctx.dirty_stage] = 0u;
      p.epochs[2u + ctx.next_stage] = 0u;
      p.epochs[2u + ctx.cur_stage] = cur_dirty_packs;
      p.epochs[0] = ctx.next_stage;
      p.epochs[6] = 0u;  // last_was_large = 0
      p.epochs[1] = 0u;
      clear_mc_async_active(p);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Host Utilities & Validation
// ---------------------------------------------------------------------------

#if LAOYAO_LAMPORT_OP == 1
inline uint64_t max_large_chunk_packs(
    uint64_t stage_packs, int64_t world_size, uint32_t large_ctas) {
  const uint64_t cta_cap = ((2ull * stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
  const uint64_t max_cta_packs = (cta_cap / static_cast<uint64_t>(world_size - 1)) & ~31ull;
  const uint64_t packs = max_cta_packs * static_cast<uint64_t>(large_ctas);
  constexpr uint64_t kMaxChunkPacks = 0xFFFFFFE0ull;
  return (packs < kMaxChunkPacks) ? packs : kMaxChunkPacks;
}
#endif

inline uint32_t min_direct_clear_blocks(
    uint64_t stage_packs,
    uint32_t unit_threads,
    uint32_t max_ctas) {
  // Each 256-bit sentinel store clears 2 packs (32 B) per thread.
  const uint64_t stride_packs = static_cast<uint64_t>(unit_threads) * 2ull;
  const uint64_t stage_blocks = (stage_packs + stride_packs - 1ull) / stride_packs;
  const uint64_t capped =
      (stage_blocks < static_cast<uint64_t>(max_ctas)) ? stage_blocks : static_cast<uint64_t>(max_ctas);
  return static_cast<uint32_t>(capped > 1ull ? capped : 1ull);
}

inline cudaLaunchConfig_t make_pdl_launch_cfg(
    uint32_t grid_ctas,
    uint32_t block_threads,
    cudaStream_t stream,
    cudaLaunchAttribute* attr) {
  attr->id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr->val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas);
  cfg.blockDim = dim3(block_threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

inline uint64_t tensor_nbytes(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  TVM_FFI_ICHECK(dt.lanes == 1 && (dt.bits % 8) == 0);
  uint64_t elems = 1;
  for (int i = 0; i < t.ndim(); ++i) {
    elems *= static_cast<uint64_t>(t.size(i));
  }
  return elems * static_cast<uint64_t>(dt.bits / 8);
}

inline void validate_common_comm_args(
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& out,
    const tvm::ffi::TensorView& peer_ptrs_cpu,
    const tvm::ffi::TensorView& epochs,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    LamportParams& base_params) {
  TVM_FFI_ICHECK(x.device().device_type == kDLCUDA && out.device().device_type == kDLCUDA);
  TVM_FFI_ICHECK_EQ(x.device().device_id, out.device().device_id);
  TVM_FFI_ICHECK(x.IsContiguous() && out.IsContiguous());
  TVM_FFI_ICHECK(
      world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8)
      << "lamport comm supports world_size in {2, 4, 6, 8}, got " << world_size;
  TVM_FFI_ICHECK(rank >= 0 && rank < world_size);
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 &&
                 stage_bytes >= world_size * 16);

  TVM_FFI_ICHECK(peer_ptrs_cpu.device().device_type == kDLCPU &&
                 peer_ptrs_cpu.ndim() == 1 && peer_ptrs_cpu.IsContiguous() &&
                 peer_ptrs_cpu.size(0) == world_size);
  const DLDataType p_dt = peer_ptrs_cpu.dtype();
  TVM_FFI_ICHECK(p_dt.code == kDLInt && p_dt.bits == 64 && p_dt.lanes == 1);

  TVM_FFI_ICHECK(epochs.device().device_type == kDLCUDA &&
                 epochs.device().device_id == x.device().device_id &&
                 epochs.ndim() == 1 && epochs.IsContiguous() && epochs.size(0) == 7);
  const DLDataType e_dt = epochs.dtype();
  TVM_FFI_ICHECK((e_dt.code == kDLInt || e_dt.code == kDLUInt) && e_dt.bits == 32 &&
                 e_dt.lanes == 1);

  const uint64_t x_addr = reinterpret_cast<uint64_t>(x.data_ptr());
  const uint64_t out_addr = reinterpret_cast<uint64_t>(out.data_ptr());
  TVM_FFI_ICHECK((x_addr & 15u) == 0u && (out_addr & 15u) == 0u)
      << "lamport comm requires 16-byte aligned input and output pointers";

  const int64_t* peers = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int64_t s = 0; s < world_size; ++s) {
    const int64_t r = (rank + s) % world_size;
    const uint64_t ptr = static_cast<uint64_t>(peers[r]);
    TVM_FFI_ICHECK(ptr != 0u && (ptr & 15u) == 0u);
    base_params.peer_ptrs[s] = ptr;
  }
  for (int64_t s = world_size; s < static_cast<int64_t>(kMaxWorldSize); ++s) {
    base_params.peer_ptrs[s] = 0u;
  }

  const uint64_t mc_u64 = static_cast<uint64_t>(mc_base);
  TVM_FFI_ICHECK(mc_u64 == 0u || (mc_u64 & 15u) == 0u);

  base_params.in_ptr = static_cast<const uint4*>(x.data_ptr());
  base_params.out_ptr = static_cast<uint4*>(out.data_ptr());
  base_params.mc_base = mc_u64;
  base_params.epochs = static_cast<uint32_t*>(epochs.data_ptr());
  base_params.stage_packs = static_cast<uint64_t>(stage_bytes) / 16u;
  base_params.rank = static_cast<uint32_t>(rank);
}

#if LAOYAO_LAMPORT_OP == 0
// ===========================================================================
// Mode 0: MNNVL AllGather
//   - Direct Symmetric Output 1-Pass Hardware Multicast (`out_mc_ptr != 0`)
//   - Direct 3-Stage Lamport (`<= stage_bytes`)
//   - Large L2-Resident 1-Hop Latin-Square TMA (`mc_base != 0`)
//   - Large L2-Resident 2-Lane Pipelined TMA Ring (`mc_base == 0`)
// ===========================================================================

constexpr uint32_t kAgDirectThreads = 128u;
constexpr uint32_t kAgDirectBigThreads = 512u;
constexpr uint32_t kAgDirectMcThreads = 256u;  // 8 warps/CTA for 1-pass Direct MC AG
constexpr uint32_t kAgMcProdChunk = 8192u;     // 8 KiB x 2 producer smem buffers = 16 KiB
constexpr uint32_t kAgMcConsChunk = 16384u;    // 16 KiB x 2 x 4 consumer smem buffers = 128 KiB
constexpr uint32_t kAgMcConsWarps = 4u;        // 4 parallel zero-wait TMA consumer warps
constexpr uint32_t kAgMcOwnThreads = 128u;     // 4 lightweight LSU warps for own shard
constexpr uint32_t kAgMcTmaWarps = 1u + kAgMcConsWarps;
constexpr uint32_t kAgMcThreads = kAgMcTmaWarps * 32u + kAgMcOwnThreads;  // 288 threads/CTA
constexpr uint32_t kAgMcSmemBytes =
    2u * kAgMcProdChunk + 2u * kAgMcConsWarps * kAgMcConsChunk;  // 144 KiB
constexpr uint32_t kAgMcSlots = 4u;
constexpr uint64_t kAgMcTargetSlotBytes = 160ull * 1024ull;  // 4*96*160KiB = 60 MiB < 126.5 MiB L2
constexpr uint64_t kTmaL2EvictFirst = 0x1000000000000000ull;
constexpr uint32_t kAgRingProdThreads = 64u;   // 2 TMA producer warps (lanes 0 & 1)
constexpr uint32_t kAgRingConsThreads = 512u;  // 16 consumer warps
constexpr uint32_t kAgRingThreads = kAgRingProdThreads + kAgRingConsThreads;
constexpr uint32_t kAgRingTmaChunk = 32768u;   // 32 KiB x 4 smem buffers = 128 KiB
constexpr uint32_t kAgRingSmemBytes = 4u * kAgRingTmaChunk;
constexpr uint32_t kAgRingFlagsPerCta = 10u;   // [0..3]=ready, [4..7]=free, [8..9]=idx_done
constexpr uint64_t kAgRingCtaFlagBytes =
    static_cast<uint64_t>(kAgRingFlagsPerCta) * kFlagStrideU32 * sizeof(uint32_t);  // 1280 B/CTA
constexpr uint64_t kAgRingTargetSlotBytes = 210ull * 1024ull;  // 4*96*210KiB ~= 79 MiB < 126MB L2

// Disjoint 128B-isolated flags for Direct Symmetric Output MC AllGather (`out_mc_ptr != 0`):
// Slot 0 keeps legacy offsets [16224, 16256, 16288]; slots 1..7 occupy unused [128..799].
constexpr uint32_t kMcAgNumBarrierSlots = 8u;
constexpr uint32_t kMcAgBarrierOff0 = 16224u;
constexpr uint32_t kMcAgLocalDoneOff0 = 16256u;
constexpr uint32_t kMcAgExpectedOff0 = 16288u;
constexpr uint32_t kMcAgExtraSlotBaseOff = 128u;
constexpr uint32_t kMcAgExtraSlotStride = 96u;  // 3 x 128B-isolated uint32 flags per slot

__device__ __forceinline__ void mc_ag_barrier_offs(
    uint32_t slot, uint32_t& bar_off, uint32_t& done_off, uint32_t& exp_off) {
  if (slot == 0u) {
    bar_off = kMcAgBarrierOff0;
    done_off = kMcAgLocalDoneOff0;
    exp_off = kMcAgExpectedOff0;
  } else {
    const uint32_t base = kMcAgExtraSlotBaseOff + (slot - 1u) * kMcAgExtraSlotStride;
    bar_off = base;
    done_off = base + 32u;
    exp_off = base + 64u;
  }
}

// Sector-isolated (words >= 8 inside 128B lines of kLargeFlagBytes; never touches word +0 used by
// large_enter_sync / large_exit_sync / Large RS / Ring AG / gemm_rs) monotonic 1-hop AG flags:
//   rflag[slot=0..3]:              line [slot],          word +16 (sector 2)
//   fflag[sender_rk][slot=0..2]:   line [16+sender_rk],  word +8/+16/+24 (sectors 1..3)
//   fflag[sender_rk][slot=3]:      line [8+sender_rk],   word +16 (sector 2)
//   lseq[slot=0..3]:               line [slot],          word +24 (sector 3, local-only)
//   idx_rflag[src_rk=0..7]:        line [src_rk],        word +8  (sector 1)
//   idx_seq:                       line [4],             word +24 (sector 3, local-only)
__device__ __forceinline__ uint32_t* mc_rflag(
    uint64_t base_plus_flag_off,
    uint32_t cta,
    uint32_t slot) {
  return large_flag_ptr(base_plus_flag_off, cta, slot) + 16u;
}

__device__ __forceinline__ uint32_t* mc_fflag(
    uint64_t base_plus_flag_off,
    uint32_t cta,
    uint32_t sender_rk,
    uint32_t slot) {
  const uint32_t line = (slot < 3u) ? (16u + sender_rk) : (8u + sender_rk);
  const uint32_t word = (slot < 3u) ? (8u + slot * 8u) : 16u;
  return large_flag_ptr(base_plus_flag_off, cta, line) + word;
}

__device__ __forceinline__ uint32_t* mc_lseq(
    uint64_t self_plus_flag_off,
    uint32_t cta,
    uint32_t slot) {
  return large_flag_ptr(self_plus_flag_off, cta, slot) + 24u;
}

__device__ __forceinline__ uint32_t* mc_idx_rflag(
    uint64_t base_plus_flag_off,
    uint32_t cta,
    uint32_t src_rk) {
  return large_flag_ptr(base_plus_flag_off, cta, src_rk) + 8u;
}

__device__ __forceinline__ uint32_t* mc_idx_seq(
    uint64_t self_plus_flag_off,
    uint32_t cta) {
  return large_flag_ptr(self_plus_flag_off, cta, 4u) + 24u;
}

__device__ __forceinline__ uint32_t select_u32_4(const uint32_t (&a)[4], uint32_t idx) {
  uint32_t v = a[0];
  if (idx == 1u) v = a[1];
  if (idx == 2u) v = a[2];
  if (idx == 3u) v = a[3];
  return v;
}

__device__ __forceinline__ void red_async_rel_sys_add1(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("red.async.release.global.sys.add.u32 [%0], 1;" : : "l"(ptr) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  asm volatile("red.release.global.sys.add.u32 [%0], 1;" : : "l"(ptr) : "memory");
#else
  atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ void multimem_red_rel_sys_add1(uint32_t* mc_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.red.release.sys.global.add.s32 [%0], 1;"
               :
               : "l"(mc_ptr)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_multimem_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_multimem_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(v)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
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
  asm volatile(
      "st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#else
  st_multimem_relaxed_sys_u32x4(ptr, a);
  st_multimem_relaxed_sys_u32x4(ptr + 1, b);
#endif
}

__device__ __forceinline__ void st_mc_l1na_u32x4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  st_multimem_relaxed_sys_u32x4(ptr, v);
#endif
}

__device__ __forceinline__ uint32_t* ring_flag_ptr(
    uint64_t base_plus_cta_flag_off,
    uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_cta_flag_off) +
         static_cast<uint64_t>(idx) * kFlagStrideU32;
}

// --- Direct 3-Stage Lamport Index Gather (for per-rank local dst_row_indices on Direct path) ---

template <int kWorldSize, bool kUseMulticast, typename IdxT>
__global__ void __launch_bounds__(kAgDirectThreads, 1)
lamport_gather_indices_kernel(LamportParams p) {
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t tid = blockIdx.x * kAgDirectThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kAgDirectThreads;
  const uint32_t n_elems = p.chunk_packs;
  const uint32_t rank_packs = (n_elems + 3u) >> 2;
  const uint32_t rank_u32_stride = rank_packs * 4u;

  const uint32_t send_ctas_raw = (n_elems + kAgDirectThreads - 1u) / kAgDirectThreads;
  const uint32_t send_ctas = (send_ctas_raw < gridDim.x) ? send_ctas_raw : gridDim.x;
  clear_next_stage_if_dirty_lockfree(ctx, blockIdx.x, send_ctas, kAgDirectThreads);

  const IdxT* const local_in = reinterpret_cast<const IdxT*>(p.in_ptr);
  int32_t* const full_out = reinterpret_cast<int32_t*>(p.out_ptr);
  const uint64_t cur_u32_off = ctx.cur_off * 4ull;
  const uint64_t my_u32_off = static_cast<uint64_t>(p.rank) * rank_u32_stride;

  for (uint32_t idx = tid; idx < n_elems; idx += stride) {
    const uint32_t val = static_cast<uint32_t>(local_in[idx]);
    if constexpr (kUseMulticast) {
      uint32_t* const mc_dst =
          reinterpret_cast<uint32_t*>(p.mc_base) + cur_u32_off + my_u32_off + idx;
      st_multimem_relaxed_sys_u32(mc_dst, val);
    } else {
      const uint64_t dst_off = cur_u32_off + my_u32_off + idx;
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        st_relaxed_sys_u32(reinterpret_cast<uint32_t*>(p.peer_ptrs[s]) + dst_off, val);
      }
    }
    full_out[static_cast<uint64_t>(p.rank) * p.rank_stride_packs + idx] =
        static_cast<int32_t>(val);
  }

  if (ctx.dirty_packs > 0u) {
    clear_stage_sentinel_strided(ctx.dirty_local, ctx.dirty_packs, tid, stride);
  }

  const uint32_t* const cur_local_u32 = reinterpret_cast<const uint32_t*>(ctx.cur_local);
  const uint32_t init_pending = ((1u << kWorldSize) - 1u) ^ (1u << p.rank);
  for (uint32_t idx = tid; idx < n_elems; idx += stride) {
    uint32_t pending = init_pending;
    while (pending != 0u) {
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
        if (pending & (1u << src)) {
          const uint32_t v =
              ld_volatile_u32(cur_local_u32 + static_cast<uint64_t>(src) * rank_u32_stride + idx);
          if (v != kSentinelU32) {
            full_out[static_cast<uint64_t>(src) * p.rank_stride_packs + idx] =
                static_cast<int32_t>(v);
            pending ^= (1u << src);
          }
        }
      }
    }
  }

  finish_direct_epoch(p, ctx, rank_packs * static_cast<uint32_t>(kWorldSize));
  pdl_trigger();
}

// --- Direct 3-Stage Lamport AllGather (contiguous & fused Direct-Scatter) ---

template <int kWorldSize, bool kUseMulticast, typename IdxT = void, uint32_t kThreads = kAgDirectThreads>
__global__ void __launch_bounds__(kThreads, 1)
lamport_all_gather_kernel(LamportParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t tid = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kThreads;
  const uint32_t n = p.chunk_packs;

  const uint32_t send_ctas_raw = (n + kThreads - 1u) / kThreads;
  const uint32_t send_ctas = (send_ctas_raw < gridDim.x) ? send_ctas_raw : gridDim.x;
  clear_next_stage_if_dirty_lockfree(ctx, blockIdx.x, send_ctas, kThreads);

  for (uint32_t idx = tid; idx < n; idx += stride) {
    const uint4 local_v = ld_g_u32x4(p.in_ptr + idx);
    const uint4 send_v = sanitize_pack(local_v);
    if constexpr (kUseMulticast) {
      uint4* const mc_dst =
          reinterpret_cast<uint4*>(p.mc_base) + ctx.cur_off + ctx.rank_off + idx;
      st_multimem_relaxed_sys_u32x4(mc_dst, send_v);
    } else {
      const uint64_t dst_off = ctx.cur_off + ctx.rank_off + idx;
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        st_relaxed_sys_u32x4(reinterpret_cast<uint4*>(p.peer_ptrs[s]) + dst_off, send_v);
      }
    }
    // Write own shard directly from register (zero loopback poll / zero L2 eviction).
    if constexpr (kHasScatter) {
      const uint64_t global_pack = p.shard_pack_off + idx;
      const uint32_t local_row = static_cast<uint32_t>(global_pack / p.row_packs);
      const uint32_t col_pack = static_cast<uint32_t>(
          global_pack - static_cast<uint64_t>(local_row) * p.row_packs);
      const IdxT* const idx_map = static_cast<const IdxT*>(p.dst_idx_ptr);
      const uint64_t dst_row = static_cast<uint64_t>(
          idx_map[static_cast<uint64_t>(p.rank) * p.num_rows + local_row]);
      st_cs_u32x4(p.out_ptr + dst_row * p.row_packs + col_pack, local_v);
    } else {
      st_cs_u32x4(p.out_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs + idx, local_v);
    }
  }

  if (ctx.dirty_packs > 0u) {
    clear_stage_sentinel_strided(ctx.dirty_local, ctx.dirty_packs, tid, stride);
  }

  const uint32_t init_pending = ((1u << kWorldSize) - 1u) ^ (1u << p.rank);
  for (uint32_t idx = tid; idx < n; idx += stride) {
    uint32_t local_row = 0u;
    uint32_t col_pack = 0u;
    if constexpr (kHasScatter) {
      const uint64_t global_pack = p.shard_pack_off + idx;
      local_row = static_cast<uint32_t>(global_pack / p.row_packs);
      col_pack = static_cast<uint32_t>(
          global_pack - static_cast<uint64_t>(local_row) * p.row_packs);
    }
    // Ready-first single-register sweep drains arrived peers out-of-order under rank skew.
    uint32_t pending = init_pending;
    while (pending != 0u) {
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
        if (pending & (1u << src)) {
          const uint4 v = ld_volatile_u32x4(ctx.cur_local + static_cast<uint64_t>(src) * n + idx);
          if (!is_dirty_pack(v)) {
            if constexpr (kHasScatter) {
              const IdxT* const idx_map = static_cast<const IdxT*>(p.dst_idx_ptr);
              const uint64_t dst_row = static_cast<uint64_t>(
                  idx_map[static_cast<uint64_t>(src) * p.num_rows + local_row]);
              st_cs_u32x4(p.out_ptr + dst_row * p.row_packs + col_pack, v);
            } else {
              st_cs_u32x4(
                  p.out_ptr + static_cast<uint64_t>(src) * p.rank_stride_packs + idx, v);
            }
            pending ^= (1u << src);
          }
        }
      }
    }
  }

  finish_direct_epoch(p, ctx, n * static_cast<uint32_t>(kWorldSize));
  pdl_trigger();
}

// --- Shared L2-Preserving Copy & Direct-Scatter Helpers for Large AG (MC & Ring) ---

template <uint32_t kThreads = kAgRingConsThreads>
__device__ __forceinline__ void copy_packs_l2_to_out(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    uint64_t n_packs,
    uint32_t ctid) {
  if (n_packs == 0ull) return;
  const bool aligned32 =
      ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u;
  if (aligned32) {
    const uint64_t n_v8 = n_packs >> 1;
    uint64_t j = ctid;
    for (; j + static_cast<uint64_t>(kThreads) * 3ull < n_v8;
         j += static_cast<uint64_t>(kThreads) * 4ull) {
      uint4 a0, b0, a1, b1, a2, b2, a3, b3;
      ld_l2_u32x8(src + j * 2ull, a0, b0);
      ld_l2_u32x8(src + (j + kThreads) * 2ull, a1, b1);
      ld_l2_u32x8(src + (j + kThreads * 2ull) * 2ull, a2, b2);
      ld_l2_u32x8(src + (j + kThreads * 3ull) * 2ull, a3, b3);
      st_cs_u32x8(dst + j * 2ull, a0, b0);
      st_cs_u32x8(dst + (j + kThreads) * 2ull, a1, b1);
      st_cs_u32x8(dst + (j + kThreads * 2ull) * 2ull, a2, b2);
      st_cs_u32x8(dst + (j + kThreads * 3ull) * 2ull, a3, b3);
    }
    for (; j < n_v8; j += kThreads) {
      uint4 a0, b0;
      ld_l2_u32x8(src + j * 2ull, a0, b0);
      st_cs_u32x8(dst + j * 2ull, a0, b0);
    }
    if ((n_packs & 1ull) != 0ull && ctid == 0u) {
      st_cs_u32x4(dst + n_packs - 1ull, ld_g_u32x4(src + n_packs - 1ull));
    }
  } else {
    uint64_t j = ctid;
    for (; j + static_cast<uint64_t>(kThreads) * 3ull < n_packs;
         j += static_cast<uint64_t>(kThreads) * 4ull) {
      const uint4 v0 = ld_g_u32x4(src + j);
      const uint4 v1 = ld_g_u32x4(src + j + kThreads);
      const uint4 v2 = ld_g_u32x4(src + j + kThreads * 2ull);
      const uint4 v3 = ld_g_u32x4(src + j + kThreads * 3ull);
      st_cs_u32x4(dst + j, v0);
      st_cs_u32x4(dst + j + kThreads, v1);
      st_cs_u32x4(dst + j + kThreads * 2ull, v2);
      st_cs_u32x4(dst + j + kThreads * 3ull, v3);
    }
    for (; j < n_packs; j += kThreads) {
      st_cs_u32x4(dst + j, ld_g_u32x4(src + j));
    }
  }
}

template <uint32_t kChunkBytes, bool kWaitEnd, bool kEvictFirst>
__device__ __forceinline__ void tma_copy_pipe(
    const char* src_ptr,
    char* dst_ptr,
    uint64_t n_bytes,
    uint32_t s0,
    uint32_t s1,
    uint32_t m0,
    uint32_t m1,
    uint32_t& ph0,
    uint32_t& ph1,
    uint32_t& stg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (n_bytes == 0ull) return;
  uint64_t off = 0ull;
  const uint32_t cur0 = static_cast<uint32_t>(
      kChunkBytes < n_bytes ? static_cast<uint64_t>(kChunkBytes) : n_bytes);
  if constexpr (!kWaitEnd) {
    asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
  }
  {
    const uint32_t m_cur = stg ? m1 : m0;
    const uint32_t s_cur = stg ? s1 : s0;
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(m_cur), "r"(cur0)
                 : "memory");
    if constexpr (kEvictFirst) {
      asm volatile(
          "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
          "[%0], [%1], %2, [%3], %4;"
          :
          : "r"(s_cur), "l"(src_ptr), "r"(cur0), "r"(m_cur), "l"(kTmaL2EvictFirst)
          : "memory");
    } else {
      asm volatile(
          "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
          :
          : "r"(s_cur), "l"(src_ptr), "r"(cur0), "r"(m_cur)
          : "memory");
    }
  }
  while (off < n_bytes) {
    const uint64_t rem_b = n_bytes - off;
    const uint32_t cur = static_cast<uint32_t>(
        kChunkBytes < rem_b ? static_cast<uint64_t>(kChunkBytes) : rem_b);
    const uint64_t nxt_off = off + cur;
    const uint32_t nxt = stg ^ 1u;
    if (nxt_off < n_bytes) {
      const uint64_t nrem = n_bytes - nxt_off;
      const uint32_t ncur = static_cast<uint32_t>(
          kChunkBytes < nrem ? static_cast<uint64_t>(kChunkBytes) : nrem);
      const uint32_t nm = nxt ? m1 : m0;
      const uint32_t ns = nxt ? s1 : s0;
      asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                   :
                   : "r"(nm), "r"(ncur)
                   : "memory");
      if constexpr (kEvictFirst) {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1], %2, [%3], %4;"
            :
            : "r"(ns), "l"(src_ptr + nxt_off), "r"(ncur), "r"(nm), "l"(kTmaL2EvictFirst)
            : "memory");
      } else {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :
            : "r"(ns), "l"(src_ptr + nxt_off), "r"(ncur), "r"(nm)
            : "memory");
      }
    }
    const uint32_t cm = stg ? m1 : m0;
    const uint32_t cs = stg ? s1 : s0;
    const uint32_t cph = stg ? ph1 : ph0;
    uint32_t done = 0u;
    while (!done) {
      asm volatile(
          "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; "
          "selp.u32 %0, 1, 0, p; }"
          : "=r"(done)
          : "r"(cm), "r"(cph));
    }
    if (stg) ph1 ^= 1u;
    else ph0 ^= 1u;
    if constexpr (kEvictFirst) {
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;"
                   :
                   : "l"(dst_ptr + off), "r"(cs), "r"(cur), "l"(kTmaL2EvictFirst)
                   : "memory");
    } else {
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                   :
                   : "l"(dst_ptr + off), "r"(cs), "r"(cur)
                   : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    off = nxt_off;
    stg = nxt;
  }
  if constexpr (kWaitEnd) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
#else
  (void)src_ptr; (void)dst_ptr; (void)n_bytes;
  (void)s0; (void)s1; (void)m0; (void)m1; (void)ph0; (void)ph1; (void)stg;
  asm volatile("trap;");
#endif
}

template <typename IdxT, uint32_t kThreads = kAgRingConsThreads>
__device__ __forceinline__ void scatter_rows_l2_to_out_ptr(
    const uint4* __restrict__ src_base,
    uint4* __restrict__ out_ptr,
    const IdxT* __restrict__ row_idx,
    uint32_t tr_cnt,
    uint32_t row_packs,
    uint32_t ctid) {
  if (tr_cnt == 0u) return;
  const bool aligned32 =
      ((row_packs & 1u) == 0u) &&
      (((reinterpret_cast<uintptr_t>(src_base) | reinterpret_cast<uintptr_t>(out_ptr)) & 31u) ==
       0u);
  if (aligned32) {
    const uint32_t row_v8 = row_packs >> 1;
    if (tr_cnt == 1u) {
      const uint64_t dst_row = static_cast<uint64_t>(row_idx[0]);
      uint4* const dp = out_ptr + dst_row * row_packs;
      uint32_t j = ctid;
      for (; j + kThreads * 3u < row_v8; j += kThreads * 4u) {
        uint4 a0, b0, a1, b1, a2, b2, a3, b3;
        ld_l2_u32x8(src_base + j * 2u, a0, b0);
        ld_l2_u32x8(src_base + (j + kThreads) * 2u, a1, b1);
        ld_l2_u32x8(src_base + (j + kThreads * 2u) * 2u, a2, b2);
        ld_l2_u32x8(src_base + (j + kThreads * 3u) * 2u, a3, b3);
        st_cs_u32x8(dp + j * 2u, a0, b0);
        st_cs_u32x8(dp + (j + kThreads) * 2u, a1, b1);
        st_cs_u32x8(dp + (j + kThreads * 2u) * 2u, a2, b2);
        st_cs_u32x8(dp + (j + kThreads * 3u) * 2u, a3, b3);
      }
      for (; j < row_v8; j += kThreads) {
        uint4 a0, b0;
        ld_l2_u32x8(src_base + j * 2u, a0, b0);
        st_cs_u32x8(dp + j * 2u, a0, b0);
      }
    } else if (tr_cnt == 2u && row_v8 >= (kThreads >> 1)) {
      constexpr uint32_t kGrpT = kThreads >> 1;
      const uint32_t r = ctid / kGrpT;
      const uint32_t gtid = ctid - r * kGrpT;
      const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
      const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
      uint4* const dp = out_ptr + dst_row * row_packs;
      uint32_t j = gtid;
      for (; j + kGrpT < row_v8; j += kGrpT * 2u) {
        uint4 a0, b0, a1, b1;
        ld_l2_u32x8(sp + j * 2u, a0, b0);
        ld_l2_u32x8(sp + (j + kGrpT) * 2u, a1, b1);
        st_cs_u32x8(dp + j * 2u, a0, b0);
        st_cs_u32x8(dp + (j + kGrpT) * 2u, a1, b1);
      }
      for (; j < row_v8; j += kGrpT) {
        uint4 a0, b0;
        ld_l2_u32x8(sp + j * 2u, a0, b0);
        st_cs_u32x8(dp + j * 2u, a0, b0);
      }
    } else if (row_v8 >= 128u && tr_cnt <= 4u) {
      constexpr uint32_t kNumGrps = kThreads / 128u;
      const uint32_t grp = ctid >> 7;
      const uint32_t gtid = ctid & 127u;
      for (uint32_t r = grp; r < tr_cnt; r += kNumGrps) {
        const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
        const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
        uint4* const dp = out_ptr + dst_row * row_packs;
        uint32_t j = gtid;
        for (; j + 128u < row_v8; j += 256u) {
          uint4 a0, b0, a1, b1;
          ld_l2_u32x8(sp + j * 2u, a0, b0);
          ld_l2_u32x8(sp + (j + 128u) * 2u, a1, b1);
          st_cs_u32x8(dp + j * 2u, a0, b0);
          st_cs_u32x8(dp + (j + 128u) * 2u, a1, b1);
        }
        for (; j < row_v8; j += 128u) {
          uint4 a0, b0;
          ld_l2_u32x8(sp + j * 2u, a0, b0);
          st_cs_u32x8(dp + j * 2u, a0, b0);
        }
      }
    } else if (row_v8 >= 64u) {
      constexpr uint32_t kNumGrps = kThreads / 64u;
      const uint32_t grp = ctid >> 6;
      const uint32_t gtid = ctid & 63u;
      for (uint32_t r = grp; r < tr_cnt; r += kNumGrps) {
        const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
        const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
        uint4* const dp = out_ptr + dst_row * row_packs;
        uint32_t j = gtid;
        for (; j + 64u < row_v8; j += 128u) {
          uint4 a0, b0, a1, b1;
          ld_l2_u32x8(sp + j * 2u, a0, b0);
          ld_l2_u32x8(sp + (j + 64u) * 2u, a1, b1);
          st_cs_u32x8(dp + j * 2u, a0, b0);
          st_cs_u32x8(dp + (j + 64u) * 2u, a1, b1);
        }
        for (; j < row_v8; j += 64u) {
          uint4 a0, b0;
          ld_l2_u32x8(sp + j * 2u, a0, b0);
          st_cs_u32x8(dp + j * 2u, a0, b0);
        }
      }
    } else {
      constexpr uint32_t kNumWarps = kThreads / 32u;
      const uint32_t wid = ctid >> 5;
      const uint32_t lane = ctid & 31u;
      for (uint32_t r = wid; r < tr_cnt; r += kNumWarps) {
        const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
        const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
        uint4* const dp = out_ptr + dst_row * row_packs;
        for (uint32_t j = lane; j < row_v8; j += 32u) {
          uint4 a0, b0;
          ld_l2_u32x8(sp + j * 2u, a0, b0);
          st_cs_u32x8(dp + j * 2u, a0, b0);
        }
      }
    }
  } else {
    constexpr uint32_t kNumWarps = kThreads / 32u;
    const uint32_t wid = ctid >> 5;
    const uint32_t lane = ctid & 31u;
    for (uint32_t r = wid; r < tr_cnt; r += kNumWarps) {
      const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
      const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
      uint4* const dp = out_ptr + dst_row * row_packs;
      uint32_t j = lane;
      for (; j + 96u < row_packs; j += 128u) {
        const uint4 v0 = ld_g_u32x4(sp + j);
        const uint4 v1 = ld_g_u32x4(sp + j + 32u);
        const uint4 v2 = ld_g_u32x4(sp + j + 64u);
        const uint4 v3 = ld_g_u32x4(sp + j + 96u);
        st_cs_u32x4(dp + j, v0);
        st_cs_u32x4(dp + j + 32u, v1);
        st_cs_u32x4(dp + j + 64u, v2);
        st_cs_u32x4(dp + j + 96u, v3);
      }
      for (; j < row_packs; j += 32u) {
        st_cs_u32x4(dp + j, ld_g_u32x4(sp + j));
      }
    }
  }
}

template <typename IdxT>
__device__ __forceinline__ void scatter_rows_l2_to_out(
    const uint4* __restrict__ src_base,
    uint4* __restrict__ out_ptr,
    const IdxT* __restrict__ idx_map,
    uint32_t src_rk,
    uint32_t tr_beg,
    uint32_t tr_cnt,
    uint32_t num_rows,
    uint32_t row_packs,
    uint32_t ctid) {
  scatter_rows_l2_to_out_ptr<IdxT, kAgRingConsThreads>(
      src_base,
      out_ptr,
      idx_map + static_cast<uint64_t>(src_rk) * num_rows + tr_beg,
      tr_cnt,
      row_packs,
      ctid);
}

// --- Shared Streaming Multicast Helpers (Path A Direct MC & Path B 1x-MC Staging) ---

template <uint32_t kThreads>
__device__ __forceinline__ void mc_stream_packs(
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
    for (; j + static_cast<uint64_t>(kThreads) * 3ull < n_v8;
         j += static_cast<uint64_t>(kThreads) * 4ull) {
      uint4 a0, b0, a1, b1, a2, b2, a3, b3;
      ld_l2_u32x8(src + j * 2ull, a0, b0);
      ld_l2_u32x8(src + (j + kThreads) * 2ull, a1, b1);
      ld_l2_u32x8(src + (j + kThreads * 2ull) * 2ull, a2, b2);
      ld_l2_u32x8(src + (j + kThreads * 3ull) * 2ull, a3, b3);
      st_mc_l1na_u32x8(mc_dst + j * 2ull, a0, b0);
      st_mc_l1na_u32x8(mc_dst + (j + kThreads) * 2ull, a1, b1);
      st_mc_l1na_u32x8(mc_dst + (j + kThreads * 2ull) * 2ull, a2, b2);
      st_mc_l1na_u32x8(mc_dst + (j + kThreads * 3ull) * 2ull, a3, b3);
    }
    for (; j < n_v8; j += kThreads) {
      uint4 a0, b0;
      ld_l2_u32x8(src + j * 2ull, a0, b0);
      st_mc_l1na_u32x8(mc_dst + j * 2ull, a0, b0);
    }
    if ((n_packs & 1ull) != 0ull && tid == 0u) {
      st_mc_l1na_u32x4(mc_dst + n_packs - 1ull, ld_l2_u32x4(src + n_packs - 1ull));
    }
  } else {
    uint64_t j = tid;
    for (; j + static_cast<uint64_t>(kThreads) * 3ull < n_packs;
         j += static_cast<uint64_t>(kThreads) * 4ull) {
      const uint4 v0 = ld_l2_u32x4(src + j);
      const uint4 v1 = ld_l2_u32x4(src + j + kThreads);
      const uint4 v2 = ld_l2_u32x4(src + j + kThreads * 2ull);
      const uint4 v3 = ld_l2_u32x4(src + j + kThreads * 3ull);
      st_mc_l1na_u32x4(mc_dst + j, v0);
      st_mc_l1na_u32x4(mc_dst + j + kThreads, v1);
      st_mc_l1na_u32x4(mc_dst + j + kThreads * 2ull, v2);
      st_mc_l1na_u32x4(mc_dst + j + kThreads * 3ull, v3);
    }
    for (; j < n_packs; j += kThreads) {
      st_mc_l1na_u32x4(mc_dst + j, ld_l2_u32x4(src + j));
    }
  }
}

// --- Path A: 1-Pass Direct Symmetric Output Hardware Multicast AllGather (`out_mc_ptr != 0`) ---
// Zero entry barrier, 1x Hot-L2 streaming `multimem.st` push, native contiguous/global/local
// scatter (zero index comm even for local [M]!), single fused NVSwitch exit barrier + PDL,
// and zero mutation of `epochs[0..6]` (compatible with both `num_stages=2` and `num_stages=3`).

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kAgDirectMcThreads, 1)
lamport_all_gather_direct_mc_kernel(LamportParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kNumWarps = kAgDirectMcThreads / 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;

  pdl_wait();

  uint4* const mc_out = reinterpret_cast<uint4*>(p.out_mc_ptr);
  if constexpr (kHasScatter) {
    const uint32_t q = p.num_rows / gridDim.x;
    const uint32_t rem = p.num_rows - q * gridDim.x;
    const uint32_t r_beg = blockIdx.x * q + (blockIdx.x < rem ? blockIdx.x : rem);
    const uint32_t r_cnt = q + (blockIdx.x < rem ? 1u : 0u);
    const IdxT* const idx_ptr = static_cast<const IdxT*>(p.dst_idx_ptr);
    const uint64_t rp = p.row_packs;

    if (r_cnt >= kNumWarps) {
      // 1 warp per row: zero idle lanes for H=7168/4096/3584 (row_v8 % 32 == 0) & small rows.
      for (uint32_t i = wid; i < r_cnt; i += kNumWarps) {
        const uint32_t r = r_beg + i;
        const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
        mc_stream_packs<32u>(p.in_ptr + static_cast<uint64_t>(r) * rp, mc_out + dst_row * rp, rp, lane);
      }
    } else {
      for (uint32_t i = 0u; i < r_cnt; ++i) {
        const uint32_t r = r_beg + i;
        const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
        mc_stream_packs<kAgDirectMcThreads>(
            p.in_ptr + static_cast<uint64_t>(r) * rp, mc_out + dst_row * rp, rp, tid);
      }
    }
  } else {
    const uint64_t total_packs = p.rank_stride_packs;
    const uint64_t sectors = (total_packs + 31ull) >> 5;
    const uint64_t q = sectors / gridDim.x;
    const uint64_t rem = sectors - q * gridDim.x;
    const uint64_t s_beg = static_cast<uint64_t>(blockIdx.x) * q +
                           (blockIdx.x < rem ? static_cast<uint64_t>(blockIdx.x) : rem);
    const uint64_t s_end = s_beg + q + (blockIdx.x < rem ? 1ull : 0ull);
    const uint64_t beg = (s_beg << 5) < total_packs ? (s_beg << 5) : total_packs;
    const uint64_t end = (s_end << 5) < total_packs ? (s_end << 5) : total_packs;
    mc_stream_packs<kAgDirectMcThreads>(
        p.in_ptr + beg,
        mc_out + static_cast<uint64_t>(p.rank) * total_packs + beg,
        end - beg,
        tid);
  }

  __syncthreads();
  if (tid == 0u) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    uint32_t bar_off, done_off, exp_off;
    mc_ag_barrier_offs(p.barrier_slot, bar_off, done_off, exp_off);
    uint32_t* const f_uc = reinterpret_cast<uint32_t*>(p.peer_ptrs[0] + mc_flag_off);
    uint32_t old_done;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old_done)
                 : "l"(f_uc + done_off)
                 : "memory");
    if (old_done + 1u == gridDim.x) {
      st_relaxed_gpu_u32(f_uc + done_off, 0u);
      const uint32_t target =
          ld_relaxed_gpu_u32(f_uc + exp_off) + static_cast<uint32_t>(kWorldSize);
      st_relaxed_gpu_u32(f_uc + exp_off, target);
      uint32_t* const bar_mc =
          reinterpret_cast<uint32_t*>(p.mc_base + mc_flag_off) + bar_off;
      multimem_red_rel_sys_add1(bar_mc);
      const uint32_t* const bar_uc = f_uc + bar_off;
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

// --- Path B: Large-Payload L2-Resident 1-Hop Latin-Square TMA AllGather (mc_base != 0) ---

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kAgMcThreads, 1)
lamport_all_gather_mc_kernel(LamportParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kHops = static_cast<uint32_t>(kWorldSize - 1);
  pdl_wait();

  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;
  const uint64_t cta_base_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_bytes;
  const uint64_t self_base = p.peer_ptrs[0];

  const uint32_t ep = large_enter_sync<kWorldSize, kAgMcThreads>(p, flag_off);
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;

  uint32_t u_beg = 0u;
  uint32_t u_cnt = 0u;
  if constexpr (kHasScatter) {
    const uint32_t q = p.num_rows / gridDim.x;
    const uint32_t rem = p.num_rows - q * gridDim.x;
    u_beg = blockIdx.x * q + (blockIdx.x < rem ? blockIdx.x : rem);
    u_cnt = q + (blockIdx.x < rem ? 1u : 0u);
  } else {
    uint32_t u_end = 0u;
    cta_pack_range(p.chunk_packs, u_beg, u_end);
    u_cnt = u_end - u_beg;
  }

  extern __shared__ __align__(128) char smem[];
  __shared__ uint64_t mbar[kAgMcTmaWarps * 2u];

  if (u_cnt > 0u) {
    const uint32_t waves = p.ring_waves;
    const uint32_t wave_units = p.ring_lane_units;
    const uint32_t total_steps = waves * kHops;
    const uint64_t slot_stride_bytes = p.ring_slot_stride_bytes;
    const uint64_t unit_bytes =
        kHasScatter ? (static_cast<uint64_t>(p.row_packs) * 16ull) : 16ull;
    const uint64_t shard_bytes = p.rank_stride_packs * 16ull;
    const uint64_t cta_idx_off = cta_base_off + cta_cap_bytes - p.mc_idx_region_bytes;
    const char* const in_bytes = reinterpret_cast<const char*>(p.in_ptr);
    char* const out_bytes = reinterpret_cast<char*>(p.out_ptr);

    uint32_t base_seq[kAgMcSlots];
#pragma unroll
    for (uint32_t s = 0u; s < kAgMcSlots; ++s) {
      base_seq[s] = *mc_lseq(self_base + flag_off, blockIdx.x, s);
    }

    // Zero-overhead fused local-index exchange into disjoint tail of CTA arena.
    // Unicast stores + red.async.release.global.sys overlap completely with wave 0's TMA flight.
    uint32_t ep_idx = 0u;
    if constexpr (std::is_same_v<IdxT, int32_t>) {
      if (p.local_idx_ptr != nullptr) {
        ep_idx = *mc_idx_seq(self_base + flag_off, blockIdx.x) + 1u;
        for (uint32_t i = tid; i < u_cnt; i += kAgMcThreads) {
          const uint32_t v = p.local_idx_is_i64
                                 ? static_cast<uint32_t>(
                                       static_cast<const int64_t*>(p.local_idx_ptr)[u_beg + i])
                                 : static_cast<uint32_t>(
                                       static_cast<const int32_t*>(p.local_idx_ptr)[u_beg + i]);
#pragma unroll
          for (int s = 1; s < kWorldSize; ++s) {
            uint32_t* const peer_idx = reinterpret_cast<uint32_t*>(
                p.peer_ptrs[s] + cta_idx_off +
                static_cast<uint64_t>(p.rank) * p.mc_idx_rank_stride_bytes);
            st_relaxed_sys_u32(peer_idx + i, v);
          }
        }
        __syncthreads();
        if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
          const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, tid);
          red_async_rel_sys_add1(mc_idx_rflag(peer_base + flag_off, blockIdx.x, p.rank));
        }
      }
    }

    auto delta_fn = [&](uint32_t k) -> uint32_t {
      return 1u + ((blockIdx.x + k) % kHops);
    };

    if (wid == 0u) {
      // Warp 0: 1-Hop Latin-Square TMA Producer (8 KiB double-buffered chunks + red.async.rel.sys)
      if (lane == 0u) {
        const uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[0]));
        const uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[1]));
        const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint32_t s1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem + kAgMcProdChunk));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
        uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;
        for (uint32_t k = 0u; k < total_steps; ++k) {
          const uint32_t w = k / kHops;
          const uint32_t w_rel = w * wave_units;
          const uint32_t w_cnt =
              (w_rel >= u_cnt) ? 0u
                               : ((w_rel + wave_units > u_cnt) ? (u_cnt - w_rel) : wave_units);
          const uint32_t slot = k & (kAgMcSlots - 1u);
          const uint32_t d = delta_fn(k);
          const uint32_t dst_rk = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, static_cast<int>(d)));
          const uint64_t dst_base = select_peer_ptr<kWorldSize>(p, d);

          if (k >= kAgMcSlots) {
            const uint32_t need_f =
                select_u32_4(base_seq, slot) + ((k - kAgMcSlots) / kAgMcSlots) + 1u;
            const uint32_t* const ff = mc_fflag(self_base + flag_off, blockIdx.x, dst_rk, slot);
            while (static_cast<int32_t>(ld_rlx_sys_u32(ff) - need_f) < 0) {
            }
            (void)ld_acq_u32(ff);
          }
          if (w_cnt > 0u) {
            char* const dst_p = reinterpret_cast<char*>(
                dst_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes);
            tma_copy_pipe<kAgMcProdChunk, true, false>(
                in_bytes + static_cast<uint64_t>(u_beg + w_rel) * unit_bytes,
                dst_p,
                static_cast<uint64_t>(w_cnt) * unit_bytes,
                s0, s1, m0, m1, ph0, ph1, stg);
          }
          red_async_rel_sys_add1(mc_rflag(dst_base + flag_off, blockIdx.x, slot));
        }
      }
    } else if (wid < kAgMcTmaWarps) {
      // Warps 1..4: 4 parallel zero-wait TMA Consumers (16 KiB double-buffered, L2 evict_first)
      const uint32_t sub = wid - 1u;
      const uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[wid * 2u]));
      const uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[wid * 2u + 1u]));
      const uint64_t sm_off =
          2ull * kAgMcProdChunk + static_cast<uint64_t>(sub) * 2ull * kAgMcConsChunk;
      const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem + sm_off));
      const uint32_t s1 =
          static_cast<uint32_t>(__cvta_generic_to_shared(smem + sm_off + kAgMcConsChunk));
      if (lane == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
      }
      uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;

      for (uint32_t k = 0u; k < total_steps; ++k) {
        const uint32_t slot = k & (kAgMcSlots - 1u);
        const uint32_t seq = select_u32_4(base_seq, slot) + (k / kAgMcSlots) + 1u;
        const uint32_t d = delta_fn(k);
        const uint32_t src_rk = static_cast<uint32_t>(
            ring_peer<kWorldSize>(p.rank, kWorldSize - static_cast<int>(d)));

        if (sub == 0u && lane == 0u) {
          const uint32_t* const rf = mc_rflag(self_base + flag_off, blockIdx.x, slot);
          while (static_cast<int32_t>(ld_rlx_sys_u32(rf) - seq) < 0) {
          }
          (void)ld_acq_u32(rf);
          if constexpr (std::is_same_v<IdxT, int32_t>) {
            if (p.local_idx_ptr != nullptr && k < kHops) {
              const uint32_t* const irf = mc_idx_rflag(self_base + flag_off, blockIdx.x, src_rk);
              while (static_cast<int32_t>(ld_rlx_sys_u32(irf) - ep_idx) < 0) {
              }
              (void)ld_acq_u32(irf);
            }
          }
        }
        asm volatile("barrier.sync 2, %0;" :: "n"(kAgMcConsWarps * 32u) : "memory");

        if (lane == 0u) {
          const uint32_t w = k / kHops;
          const uint32_t w_rel = w * wave_units;
          const uint32_t w_cnt =
              (w_rel >= u_cnt) ? 0u
                               : ((w_rel + wave_units > u_cnt) ? (u_cnt - w_rel) : wave_units);
          if (w_cnt > 0u) {
            const char* const sp = reinterpret_cast<const char*>(
                self_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes);
            if constexpr (kHasScatter) {
              if constexpr (std::is_same_v<IdxT, int32_t>) {
                const int32_t* const ridx =
                    (p.local_idx_ptr != nullptr)
                        ? (reinterpret_cast<const int32_t*>(
                               self_base + cta_idx_off +
                               static_cast<uint64_t>(src_rk) * p.mc_idx_rank_stride_bytes) +
                           w_rel)
                        : (static_cast<const int32_t*>(p.dst_idx_ptr) +
                           static_cast<uint64_t>(src_rk) * p.num_rows + u_beg + w_rel);
                for (uint32_t r = sub; r < w_cnt; r += kAgMcConsWarps) {
                  const uint64_t dst_row = static_cast<uint64_t>(ridx[r]);
                  tma_copy_pipe<kAgMcConsChunk, false, true>(
                      sp + static_cast<uint64_t>(r) * unit_bytes,
                      out_bytes + dst_row * unit_bytes,
                      unit_bytes,
                      s0, s1, m0, m1, ph0, ph1, stg);
                }
              } else {
                const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                         static_cast<uint64_t>(src_rk) * p.num_rows + u_beg + w_rel;
                for (uint32_t r = sub; r < w_cnt; r += kAgMcConsWarps) {
                  const uint64_t dst_row = static_cast<uint64_t>(ridx[r]);
                  tma_copy_pipe<kAgMcConsChunk, false, true>(
                      sp + static_cast<uint64_t>(r) * unit_bytes,
                      out_bytes + dst_row * unit_bytes,
                      unit_bytes,
                      s0, s1, m0, m1, ph0, ph1, stg);
                }
              }
            } else {
              const uint64_t w_bytes = static_cast<uint64_t>(w_cnt) * 16ull;
              char* const dp =
                  out_bytes + static_cast<uint64_t>(src_rk) * shard_bytes +
                  static_cast<uint64_t>(u_beg + w_rel) * 16ull;
              const uint64_t ch =
                  ((w_bytes + static_cast<uint64_t>(kAgMcConsWarps) - 1ull) / kAgMcConsWarps +
                   15ull) &
                  ~15ull;
              const uint64_t ob = static_cast<uint64_t>(sub) * ch;
              if (ob < w_bytes) {
                const uint64_t ol = (ob + ch > w_bytes) ? (w_bytes - ob) : ch;
                tma_copy_pipe<kAgMcConsChunk, false, true>(
                    sp + ob, dp + ob, ol, s0, s1, m0, m1, ph0, ph1, stg);
              }
            }
          }
        }
        asm volatile("barrier.sync 2, %0;" :: "n"(kAgMcConsWarps * 32u) : "memory");
        if (sub == 0u && lane == 0u && k + kAgMcSlots < total_steps) {
          const uint32_t next_d = delta_fn(k + kAgMcSlots);
          const uint64_t next_w_base =
              select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(kWorldSize) - next_d);
          st_release_sys_u32(mc_fflag(next_w_base + flag_off, blockIdx.x, p.rank, slot), seq);
        }
      }
      if (lane == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
      }
    } else {
      // Warps 5..8 (128T): copy/scatter own shard at t=0 (100% hidden behind wave 0), then idle.
      const uint32_t otid = tid - kAgMcTmaWarps * 32u;
      if constexpr (kHasScatter) {
        const uint4* const src_in = p.in_ptr + static_cast<uint64_t>(u_beg) * p.row_packs;
        if constexpr (std::is_same_v<IdxT, int32_t>) {
          if (p.local_idx_ptr != nullptr) {
            if (p.local_idx_is_i64) {
              scatter_rows_l2_to_out_ptr<int64_t, kAgMcOwnThreads>(
                  src_in, p.out_ptr, static_cast<const int64_t*>(p.local_idx_ptr) + u_beg,
                  u_cnt, p.row_packs, otid);
            } else {
              scatter_rows_l2_to_out_ptr<int32_t, kAgMcOwnThreads>(
                  src_in, p.out_ptr, static_cast<const int32_t*>(p.local_idx_ptr) + u_beg,
                  u_cnt, p.row_packs, otid);
            }
          } else {
            scatter_rows_l2_to_out_ptr<int32_t, kAgMcOwnThreads>(
                src_in, p.out_ptr,
                static_cast<const int32_t*>(p.dst_idx_ptr) +
                    static_cast<uint64_t>(p.rank) * p.num_rows + u_beg,
                u_cnt, p.row_packs, otid);
          }
        } else {
          scatter_rows_l2_to_out_ptr<IdxT, kAgMcOwnThreads>(
              src_in, p.out_ptr,
              static_cast<const IdxT*>(p.dst_idx_ptr) +
                  static_cast<uint64_t>(p.rank) * p.num_rows + u_beg,
              u_cnt, p.row_packs, otid);
        }
      } else {
        copy_packs_l2_to_out<kAgMcOwnThreads>(
            p.in_ptr + u_beg,
            p.out_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs + u_beg,
            u_cnt, otid);
      }
    }

    __syncthreads();
    if (tid == 0u) {
#pragma unroll
      for (uint32_t s = 0u; s < kAgMcSlots; ++s) {
        const uint32_t cnt =
            (total_steps > s) ? ((total_steps - 1u - s) / kAgMcSlots + 1u) : 0u;
        *mc_lseq(self_base + flag_off, blockIdx.x, s) = base_seq[s] + cnt;
      }
      if constexpr (std::is_same_v<IdxT, int32_t>) {
        if (p.local_idx_ptr != nullptr) {
          *mc_idx_seq(self_base + flag_off, blockIdx.x) = ep_idx;
        }
      }
    }
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, static_cast<uint64_t>(gridDim.x) * cta_cap_packs);
}

// --- Large-Payload L2-Resident 2-Lane Pipelined TMA Ring AllGather (mc_base == 0) ---

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kAgRingThreads, 1)
lamport_all_gather_ring_kernel(LamportParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kHops = static_cast<uint32_t>(kWorldSize - 1);
  pdl_wait();

  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  // Strict per-CTA arena `[cta * cta_cap_bytes .. (cta + 1) * cta_cap_bytes)` matching RS Large:
  // data/slots occupy `[0 .. cta_avail_bytes)`, 10 ring flags occupy the final 1280 B of the CTA slice.
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;
  const uint64_t cta_base_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_bytes;
  const uint64_t cta_avail_bytes = (cta_cap_bytes - kAgRingCtaFlagBytes) & ~255ull;
  const uint64_t cta_rflag_off = cta_base_off + cta_cap_bytes - kAgRingCtaFlagBytes;
  const uint64_t self_base = p.peer_ptrs[0];
  const uint64_t next_base = p.peer_ptrs[1];
  const uint64_t prev_base = p.peer_ptrs[kWorldSize - 1];
  const uint32_t next_rk = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, 1));
  const uint32_t prev_rk = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, kWorldSize - 1));

  const uint32_t ep = large_enter_sync<kWorldSize, kAgRingThreads>(p, flag_off);
  const uint32_t tid = threadIdx.x;

  // Zero this CTA's 10 local ring flags before peer handshake.
  if (tid < kAgRingFlagsPerCta) {
    *ring_flag_ptr(self_base + cta_rflag_off, tid) = 0u;
  }
  __syncthreads();

  // Compute CTA's unit slice: rows (scatter) or packs (contiguous).
  uint32_t u_beg = 0u;
  uint32_t u_cnt = 0u;
  if constexpr (kHasScatter) {
    const uint32_t q = p.num_rows / gridDim.x;
    const uint32_t rem = p.num_rows - q * gridDim.x;
    u_beg = blockIdx.x * q + (blockIdx.x < rem ? blockIdx.x : rem);
    u_cnt = q + (blockIdx.x < rem ? 1u : 0u);
  } else {
    uint32_t u_end = 0u;
    cta_pack_range(p.chunk_packs, u_beg, u_end);
    u_cnt = u_end - u_beg;
  }

  // Handshake guaranteeing peers have zeroed their ring_flags (and optional fused local-idx gather).
  bool did_idx_sync = false;
  if constexpr (std::is_same_v<IdxT, int32_t>) {
    if (p.local_idx_ptr != nullptr) {
      did_idx_sync = true;
      const uint64_t cta_idx_cap_u32 =
          ((cta_avail_bytes / static_cast<uint64_t>(kWorldSize)) / 4ull) & ~31ull;
      int32_t* const idx_ws =
          const_cast<int32_t*>(static_cast<const int32_t*>(p.dst_idx_ptr));

      for (uint32_t i = tid; i < u_cnt; i += kAgRingThreads) {
        const uint32_t v = p.local_idx_is_i64
                               ? static_cast<uint32_t>(
                                     static_cast<const int64_t*>(p.local_idx_ptr)[u_beg + i])
                               : static_cast<uint32_t>(
                                     static_cast<const int32_t*>(p.local_idx_ptr)[u_beg + i]);
        idx_ws[static_cast<uint64_t>(p.rank) * p.num_rows + u_beg + i] = static_cast<int32_t>(v);
#pragma unroll
        for (int s = 1; s < kWorldSize; ++s) {
          uint32_t* const peer_idx =
              reinterpret_cast<uint32_t*>(p.peer_ptrs[s] + cta_base_off) +
              static_cast<uint64_t>(p.rank) * cta_idx_cap_u32;
          st_relaxed_sys_u32(peer_idx + i, v);
        }
      }
      __syncthreads();
      if (tid == 0u) __threadfence_system();
      __syncthreads();
      if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
        const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, tid);
        st_release_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, p.rank), ep);
        const int src = ring_peer<kWorldSize>(p.rank, static_cast<int>(tid));
        while (static_cast<int32_t>(
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, src)) - ep) < 0) {
        }
      }
      __syncthreads();
      const uint32_t* const self_idx_base =
          reinterpret_cast<const uint32_t*>(self_base + cta_base_off);
      for (uint32_t i = tid; i < u_cnt; i += kAgRingThreads) {
#pragma unroll
        for (int s = 1; s < kWorldSize; ++s) {
          const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
          const uint32_t v =
              self_idx_base[static_cast<uint64_t>(src) * cta_idx_cap_u32 + i];
          idx_ws[static_cast<uint64_t>(src) * p.num_rows + u_beg + i] = static_cast<int32_t>(v);
        }
      }
      __syncthreads();
      if (tid == 0u) {
        st_release_sys_u32(ring_flag_ptr(prev_base + cta_rflag_off, 8u), 1u);
        while (ld_acq_u32(ring_flag_ptr(self_base + cta_rflag_off, 8u)) < 1u) {
        }
      } else if (tid == 1u) {
        st_release_sys_u32(ring_flag_ptr(next_base + cta_rflag_off, 9u), 1u);
        while (ld_acq_u32(ring_flag_ptr(self_base + cta_rflag_off, 9u)) < 1u) {
        }
      }
      __syncthreads();
    }
  }
  if (!did_idx_sync) {
    if (tid == 0u) __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
      st_release_sys_u32(large_flag_ptr(next_base + flag_off, blockIdx.x, p.rank), ep);
      while (static_cast<int32_t>(
                 ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, prev_rk)) - ep) < 0) {
      }
    }
    if constexpr (kWorldSize > 2) {
      if (tid == 1u) {
        st_release_sys_u32(large_flag_ptr(prev_base + flag_off, blockIdx.x, p.rank), ep);
        while (static_cast<int32_t>(
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, next_rk)) - ep) <
               0) {
        }
      }
    }
    __syncthreads();
  }

  extern __shared__ __align__(128) char smem[];
  __shared__ uint64_t mbar[4];
  __shared__ volatile uint32_t prod_read_done[4];
  if (tid < 4u) prod_read_done[tid] = 0u;
  __syncthreads();

  if (u_cnt > 0u) {
    const uint64_t unit_bytes =
        kHasScatter ? (static_cast<uint64_t>(p.row_packs) * 16ull) : 16ull;
    const uint64_t slot_stride_bytes = p.ring_slot_stride_bytes;
    const uint32_t waves = p.ring_waves;
    const uint32_t lane_units = p.ring_lane_units;
    const char* const in_bytes = reinterpret_cast<const char*>(p.in_ptr);

    if (tid < kAgRingProdThreads) {
      const uint32_t pwid = tid >> 5;
      const uint32_t lane = tid & 31u;
      if (lane == 0u) {
        const uint32_t m0 =
            static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[pwid * 2u]));
        const uint32_t m1 =
            static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[pwid * 2u + 1u]));
        const uint32_t s0 = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem + (pwid * 2u) * kAgRingTmaChunk));
        const uint32_t s1 = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem + (pwid * 2u + 1u) * kAgRingTmaChunk));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
        uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;
        uint32_t sep0 = 0u, sep1 = 0u;
        uint32_t rep0 = 0u, rep1 = 0u;
        uint32_t dcnt0 = 0u, dcnt1 = 0u;

        for (uint32_t w = 0u; w < waves; ++w) {
          const uint32_t lidx = w * 2u + pwid;
          const uint32_t lu_rel = lidx * lane_units;
          const uint32_t lu_cnt =
              (lu_rel >= u_cnt)
                  ? 0u
                  : ((lu_rel + lane_units > u_cnt) ? (u_cnt - lu_rel) : lane_units);
          const uint64_t t_bytes = static_cast<uint64_t>(lu_cnt) * unit_bytes;
          const char* const my_in =
              in_bytes + static_cast<uint64_t>(u_beg + lu_rel) * unit_bytes;

          for (uint32_t s = 0u; s < kHops; ++s) {
            const uint32_t dst_b = s & 1u;
            const uint32_t dst_slot = pwid + dst_b * 2u;
            const uint32_t src_b = (s - 1u) & 1u;
            const uint32_t src_slot = pwid + src_b * 2u;

            const uint32_t prev_use = dst_b ? sep1 : sep0;
            if (prev_use > 0u) {
              const uint32_t* const lf = ring_flag_ptr(self_base + cta_rflag_off, 4u + dst_slot);
              while (static_cast<int32_t>(ld_acq_u32(lf) - prev_use) < 0) {
              }
            }

            const char* src_ptr = my_in;
            if (s >= 1u) {
              const uint32_t need_r = (src_b ? rep1 : rep0) + 1u;
              const uint32_t* const rf = ring_flag_ptr(self_base + cta_rflag_off, src_slot);
              while (static_cast<int32_t>(ld_acq_u32(rf) - need_r) < 0) {
              }
              src_ptr = reinterpret_cast<const char*>(self_base + cta_base_off) +
                        static_cast<uint64_t>(src_slot) * slot_stride_bytes;
            }

            char* const dst_ptr = reinterpret_cast<char*>(next_base + cta_base_off) +
                                  static_cast<uint64_t>(dst_slot) * slot_stride_bytes;
            tma_copy_pipe<kAgRingTmaChunk, true, false>(
                src_ptr, dst_ptr, t_bytes, s0, s1, m0, m1, ph0, ph1, stg);
            __threadfence_system();

            const uint32_t next_ep = prev_use + 1u;
            if (dst_b) sep1 = next_ep;
            else sep0 = next_ep;
            st_release_sys_u32(ring_flag_ptr(next_base + cta_rflag_off, dst_slot), next_ep);

            if (s >= 1u) {
              if (src_b) {
                rep1 += 1u;
                dcnt1 += 1u;
                __threadfence_block();
                prod_read_done[src_slot] = dcnt1;
              } else {
                rep0 += 1u;
                dcnt0 += 1u;
                __threadfence_block();
                prod_read_done[src_slot] = dcnt0;
              }
            }
          }
          // Final hop (kHops - 1, always even for W in {2,4,6,8}) lands in slot pwid and is not forwarded.
          rep0 += 1u;
        }
      }
    } else {
      const uint32_t ctid = tid - kAgRingProdThreads;
      // Copy/scatter own shard immediately while Producer warps push hop 0.
      if constexpr (kHasScatter) {
        const IdxT* const idx_map = static_cast<const IdxT*>(p.dst_idx_ptr);
        scatter_rows_l2_to_out<IdxT>(
            p.in_ptr + static_cast<uint64_t>(u_beg) * p.row_packs,
            p.out_ptr,
            idx_map,
            p.rank,
            u_beg,
            u_cnt,
            p.num_rows,
            p.row_packs,
            ctid);
      } else {
        copy_packs_l2_to_out(
            p.in_ptr + u_beg,
            p.out_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs + u_beg,
            u_cnt,
            ctid);
      }

      uint32_t cep0 = 0u, cep1 = 0u, cep2 = 0u, cep3 = 0u;
      uint32_t pneed0 = 0u, pneed1 = 0u, pneed2 = 0u, pneed3 = 0u;

      for (uint32_t w = 0u; w < waves; ++w) {
        for (uint32_t s = 0u; s < kHops; ++s) {
          const uint32_t src_rk =
              static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, kWorldSize - 1 - static_cast<int>(s)));
          const uint32_t sb = s & 1u;
#pragma unroll
          for (uint32_t pwid = 0u; pwid < 2u; ++pwid) {
            const uint32_t slot = pwid + sb * 2u;
            uint32_t need = 0u;
            if (pwid == 0u) {
              if (sb == 0u) need = ++cep0;
              else need = ++cep2;
            } else {
              if (sb == 0u) need = ++cep1;
              else need = ++cep3;
            }
            if (ctid == 0u) {
              const uint32_t* const rf = ring_flag_ptr(self_base + cta_rflag_off, slot);
              while (static_cast<int32_t>(ld_acq_u32(rf) - need) < 0) {
              }
            }
            asm volatile("barrier.sync 2, 512;" ::: "memory");

            const uint32_t lidx = w * 2u + pwid;
            const uint32_t lu_rel = lidx * lane_units;
            const uint32_t lu_cnt =
                (lu_rel >= u_cnt)
                    ? 0u
                    : ((lu_rel + lane_units > u_cnt) ? (u_cnt - lu_rel) : lane_units);
            const uint4* const s_base = reinterpret_cast<const uint4*>(
                self_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes);

            if constexpr (kHasScatter) {
              const IdxT* const idx_map = static_cast<const IdxT*>(p.dst_idx_ptr);
              scatter_rows_l2_to_out<IdxT>(
                  s_base,
                  p.out_ptr,
                  idx_map,
                  src_rk,
                  u_beg + lu_rel,
                  lu_cnt,
                  p.num_rows,
                  p.row_packs,
                  ctid);
            } else {
              copy_packs_l2_to_out(
                  s_base,
                  p.out_ptr + static_cast<uint64_t>(src_rk) * p.rank_stride_packs + u_beg + lu_rel,
                  lu_cnt,
                  ctid);
            }

            asm volatile("barrier.sync 2, 512;" ::: "memory");
            uint32_t pn = 0u;
            if (s + 1u < kHops) {
              if (pwid == 0u) {
                if (sb == 0u) pn = ++pneed0;
                else pn = ++pneed2;
              } else {
                if (sb == 0u) pn = ++pneed1;
                else pn = ++pneed3;
              }
            }
            if (ctid == 0u) {
              if (s + 1u < kHops) {
                while (prod_read_done[slot] < pn) {
                }
              }
              st_release_sys_u32(ring_flag_ptr(prev_base + cta_rflag_off, 4u + slot), need);
            }
          }
        }
      }
    }
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, static_cast<uint64_t>(gridDim.x) * cta_cap_packs);
}

template <int kWorldSize, typename IdxT>
void launch_ag_gather_idx(const LamportParams& p, uint32_t max_ctas, cudaStream_t stream) {
  const uint32_t data_blocks = (p.chunk_packs + kAgDirectThreads - 1u) / kAgDirectThreads;
  const uint32_t min_clear =
      min_direct_clear_blocks(p.stage_packs, kAgDirectThreads, kMinDirectClearCtas);
  uint32_t blocks = (data_blocks > min_clear) ? data_blocks : min_clear;
  if (max_ctas > 0u && blocks > max_ctas) blocks = max_ctas;
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(blocks, kAgDirectThreads, stream, &attr);
  cudaError_t err =
      (p.mc_base != 0u)
          ? cudaLaunchKernelEx(&cfg, lamport_gather_indices_kernel<kWorldSize, true, IdxT>, p)
          : cudaLaunchKernelEx(&cfg, lamport_gather_indices_kernel<kWorldSize, false, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_gather_indices launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT, uint32_t kThreads>
void launch_ag_direct_impl(const LamportParams& p, uint32_t blocks, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(blocks, kThreads, stream, &attr);
  cudaError_t err =
      (p.mc_base != 0u)
          ? cudaLaunchKernelEx(&cfg, lamport_all_gather_kernel<kWorldSize, true, IdxT, kThreads>, p)
          : cudaLaunchKernelEx(
                &cfg, lamport_all_gather_kernel<kWorldSize, false, IdxT, kThreads>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT>
void launch_ag_direct_t(const LamportParams& p, uint32_t max_ctas, cudaStream_t stream) {
  auto calc_blocks = [&](uint32_t threads) -> uint32_t {
    const uint32_t data_blocks = (p.chunk_packs + threads - 1u) / threads;
    const uint32_t min_clear =
        min_direct_clear_blocks(p.stage_packs, threads, kMinDirectClearCtas);
    uint32_t blocks = (data_blocks > min_clear) ? data_blocks : min_clear;
    if (max_ctas > 0u && blocks > max_ctas) blocks = max_ctas;
    return blocks;
  };
  if (max_ctas > 0u &&
      static_cast<uint64_t>(p.chunk_packs) >
          static_cast<uint64_t>(max_ctas) * static_cast<uint64_t>(kAgDirectThreads)) {
    launch_ag_direct_impl<kWorldSize, IdxT, kAgDirectBigThreads>(
        p, calc_blocks(kAgDirectBigThreads), stream);
  } else {
    launch_ag_direct_impl<kWorldSize, IdxT, kAgDirectThreads>(
        p, calc_blocks(kAgDirectThreads), stream);
  }
}

template <int kWorldSize, typename IdxT>
void launch_ag_direct_mc_t(const LamportParams& p, uint32_t grid_ctas, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kAgDirectMcThreads, stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_all_gather_direct_mc_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather_direct_mc launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT>
void launch_ag_mc_t(const LamportParams& p, uint32_t grid_ctas, int dev_id, cudaStream_t stream) {
  static std::atomic<uint64_t> smem_configured_mask{0ull};
  const uint64_t dev_bit =
      (dev_id >= 0 && dev_id < 64) ? (1ull << static_cast<uint32_t>(dev_id)) : 0ull;
  if (dev_bit == 0ull || (smem_configured_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        lamport_all_gather_mc_kernel<kWorldSize, IdxT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kAgMcSmemBytes));
    TVM_FFI_ICHECK(attr_err == cudaSuccess)
        << "lamport_all_gather_mc smem config failed: " << cudaGetErrorString(attr_err);
    if (dev_bit != 0ull) {
      smem_configured_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kAgMcThreads, stream, &attr);
  cfg.dynamicSmemBytes = kAgMcSmemBytes;
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_all_gather_mc_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather_mc launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT>
void launch_ag_ring_t(const LamportParams& p, uint32_t grid_ctas, int dev_id, cudaStream_t stream) {
  static std::atomic<uint64_t> smem_configured_mask{0ull};
  const uint64_t dev_bit =
      (dev_id >= 0 && dev_id < 64) ? (1ull << static_cast<uint32_t>(dev_id)) : 0ull;
  if (dev_bit == 0ull || (smem_configured_mask.load(std::memory_order_acquire) & dev_bit) == 0ull) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        lamport_all_gather_ring_kernel<kWorldSize, IdxT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kAgRingSmemBytes));
    TVM_FFI_ICHECK(attr_err == cudaSuccess)
        << "lamport_all_gather_ring smem config failed: " << cudaGetErrorString(attr_err);
    if (dev_bit != 0ull) {
      smem_configured_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kAgRingThreads, stream, &attr);
  cfg.dynamicSmemBytes = kAgRingSmemBytes;
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_all_gather_ring_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather_ring launch failed: " << cudaGetErrorString(err);
}

template <typename IdxT>
inline void dispatch_ag_gather_idx_direct(
    const LamportParams& base,
    const IdxT* local_idx,
    int32_t* full_idx_ws,
    uint32_t num_rows,
    int64_t world_size,
    uint32_t max_ctas,
    cudaStream_t stream) {
  const uint64_t max_elems = (base.stage_packs / static_cast<uint64_t>(world_size)) * 4ull;
  TVM_FFI_ICHECK(max_elems >= 4ull);
  for (uint64_t off = 0u; off < num_rows; off += max_elems) {
    LamportParams chunk = base;
    chunk.in_ptr = reinterpret_cast<const uint4*>(local_idx + off);
    chunk.out_ptr = reinterpret_cast<uint4*>(full_idx_ws + off);
    chunk.rank_stride_packs = num_rows;
    const uint64_t rem = num_rows - off;
    chunk.chunk_packs = static_cast<uint32_t>(rem < max_elems ? rem : max_elems);
    switch (world_size) {
      case 2: launch_ag_gather_idx<2, IdxT>(chunk, max_ctas, stream); break;
      case 4: launch_ag_gather_idx<4, IdxT>(chunk, max_ctas, stream); break;
      case 6: launch_ag_gather_idx<6, IdxT>(chunk, max_ctas, stream); break;
      case 8: launch_ag_gather_idx<8, IdxT>(chunk, max_ctas, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

template <typename IdxT>
inline void dispatch_ag_direct(
    const LamportParams& base,
    cudaStream_t stream,
    int64_t world_size,
    uint64_t total_shard_packs,
    uint32_t max_ctas) {
  const uint64_t max_chunk_packs = base.stage_packs / static_cast<uint64_t>(world_size);
  TVM_FFI_ICHECK(max_chunk_packs >= 1u);
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  for (uint64_t off = 0u; off < total_shard_packs; off += max_chunk_packs) {
    LamportParams chunk = base;
    chunk.in_ptr = base.in_ptr + off;
    if constexpr (kHasScatter) {
      chunk.out_ptr = base.out_ptr;
      chunk.shard_pack_off = off;
    } else {
      chunk.out_ptr = base.out_ptr + off;
    }
    const uint64_t rem = total_shard_packs - off;
    chunk.chunk_packs = static_cast<uint32_t>(rem < max_chunk_packs ? rem : max_chunk_packs);
    switch (world_size) {
      case 2: launch_ag_direct_t<2, IdxT>(chunk, max_ctas, stream); break;
      case 4: launch_ag_direct_t<4, IdxT>(chunk, max_ctas, stream); break;
      case 6: launch_ag_direct_t<6, IdxT>(chunk, max_ctas, stream); break;
      case 8: launch_ag_direct_t<8, IdxT>(chunk, max_ctas, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

template <typename IdxT>
inline void dispatch_ag_direct_mc(
    const LamportParams& p,
    int64_t world_size,
    uint32_t grid_ctas,
    cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_ag_direct_mc_t<2, IdxT>(p, grid_ctas, stream); break;
    case 4: launch_ag_direct_mc_t<4, IdxT>(p, grid_ctas, stream); break;
    case 6: launch_ag_direct_mc_t<6, IdxT>(p, grid_ctas, stream); break;
    case 8: launch_ag_direct_mc_t<8, IdxT>(p, grid_ctas, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

template <typename IdxT>
inline void dispatch_ag_mc(
    const LamportParams& p,
    int64_t world_size,
    uint32_t grid_ctas,
    int dev_id,
    cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_ag_mc_t<2, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 4: launch_ag_mc_t<4, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 6: launch_ag_mc_t<6, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 8: launch_ag_mc_t<8, IdxT>(p, grid_ctas, dev_id, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

template <typename IdxT>
inline void dispatch_ag_ring(
    const LamportParams& p,
    int64_t world_size,
    uint32_t grid_ctas,
    int dev_id,
    cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_ag_ring_t<2, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 4: launch_ag_ring_t<4, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 6: launch_ag_ring_t<6, IdxT>(p, grid_ctas, dev_id, stream); break;
    case 8: launch_ag_ring_t<8, IdxT>(p, grid_ctas, dev_id, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

void RunLamportAllGather(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    tvm::ffi::TensorView dst_idx,
    tvm::ffi::TensorView idx_ws,
    int64_t idx_mode,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    int64_t out_mc_ptr,
    int64_t num_stages,
    int64_t max_ctas,
    int64_t barrier_slot) {
  LamportParams base{};
  validate_common_comm_args(
      x, out, peer_ptrs_cpu, epochs, mc_base, rank, world_size, stage_bytes, base);

  TVM_FFI_ICHECK(num_stages == 2 || num_stages == 3)
      << "lamport_all_gather: num_stages must be 2 or 3, got " << num_stages;
  TVM_FFI_ICHECK(max_ctas >= 0)
      << "lamport_all_gather: max_ctas must be >= 0, got " << max_ctas;
  TVM_FFI_ICHECK(barrier_slot >= 0 && barrier_slot < static_cast<int64_t>(kMcAgNumBarrierSlots))
      << "lamport_all_gather: barrier_slot must be in [0, " << (kMcAgNumBarrierSlots - 1u)
      << "], got " << barrier_slot;
  const uint32_t max_ctas_u32 =
      (max_ctas <= 0)
          ? 0u
          : (static_cast<uint64_t>(max_ctas) > 0xFFFFFFFFull ? 0xFFFFFFFFu
                                                             : static_cast<uint32_t>(max_ctas));
  const uint64_t out_mc_u64 = static_cast<uint64_t>(out_mc_ptr);
  if (out_mc_u64 != 0ull) {
    TVM_FFI_ICHECK(base.mc_base != 0ull)
        << "lamport_all_gather: out_mc_ptr requires mc_base != 0";
    TVM_FFI_ICHECK((out_mc_u64 & 15ull) == 0ull)
        << "lamport_all_gather: out_mc_ptr must be 16-byte aligned";
  } else {
    TVM_FFI_ICHECK(num_stages == 3)
        << "lamport_all_gather: requires num_stages == 3 when out_mc_ptr == 0";
  }
  base.out_mc_ptr = out_mc_u64;
  base.flag_base_bytes = static_cast<uint64_t>(num_stages) * static_cast<uint64_t>(stage_bytes);
  base.barrier_slot = static_cast<uint32_t>(barrier_slot);

  const uint64_t x_nbytes = tensor_nbytes(x);
  TVM_FFI_ICHECK((x_nbytes % 16u) == 0u)
      << "lamport_all_gather requires x.nbytes % 16 == 0, got " << x_nbytes;
  TVM_FFI_ICHECK_EQ(tensor_nbytes(out), x_nbytes * static_cast<uint64_t>(world_size));
  TVM_FFI_ICHECK(idx_mode == 0 || idx_mode == 1 || idx_mode == 2)
      << "lamport_all_gather invalid idx_mode=" << idx_mode;

  bool idx_is_i64 = false;
  uint32_t num_rows = 0u;
  uint32_t row_packs = 0u;
  if (idx_mode != 0) {
    TVM_FFI_ICHECK(x.ndim() >= 1);
    const int64_t m64 = x.size(0);
    TVM_FFI_ICHECK(m64 >= 0 && m64 * world_size <= int64_t(INT32_MAX));
    num_rows = static_cast<uint32_t>(m64);
    TVM_FFI_ICHECK(dst_idx.device().device_type == kDLCUDA &&
                   dst_idx.device().device_id == x.device().device_id && dst_idx.IsContiguous());
    const DLDataType idt = dst_idx.dtype();
    TVM_FFI_ICHECK(idt.code == kDLInt && (idt.bits == 32 || idt.bits == 64) && idt.lanes == 1)
        << "dst_row_indices must be int32 or int64";
    idx_is_i64 = (idt.bits == 64);
    const int64_t expected_idx_elems = (idx_mode == 1) ? (world_size * m64) : m64;
    const int64_t actual_idx_elems = static_cast<int64_t>(tensor_nbytes(dst_idx) / (idt.bits / 8));
    TVM_FFI_ICHECK_EQ(actual_idx_elems, expected_idx_elems);
    if (idx_mode == 2 && out_mc_u64 == 0ull) {
      TVM_FFI_ICHECK(idx_ws.device().device_type == kDLCUDA &&
                     idx_ws.device().device_id == x.device().device_id && idx_ws.IsContiguous() &&
                     idx_ws.dtype().code == kDLInt && idx_ws.dtype().bits == 32 &&
                     idx_ws.dtype().lanes == 1);
      TVM_FFI_ICHECK_EQ(static_cast<int64_t>(tensor_nbytes(idx_ws) / 4u), world_size * m64);
    }
    if (m64 > 0) {
      const uint64_t row_nbytes = x_nbytes / static_cast<uint64_t>(m64);
      TVM_FFI_ICHECK(row_nbytes >= 16u && (row_nbytes % 16u) == 0u)
          << "lamport_all_gather Direct-Scatter requires row_nbytes % 16 == 0, got " << row_nbytes;
      TVM_FFI_ICHECK(row_nbytes / 16u <= 0xFFFFFFFFull);
      row_packs = static_cast<uint32_t>(row_nbytes / 16u);
    }
  }
  if (x_nbytes == 0u) return;

  const uint64_t total_shard_packs = x_nbytes / 16u;
  const uint64_t total_bytes = x_nbytes * static_cast<uint64_t>(world_size);
  const int dev_id = x.device().device_id;
  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  base.rank_stride_packs = total_shard_packs;
  base.num_rows = num_rows;
  base.row_packs = row_packs;

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t default_direct_cap = (sm_count > 4u) ? (sm_count - 4u) : sm_count;
  const uint32_t direct_max_ctas =
      (max_ctas_u32 > 0u) ? ((max_ctas_u32 < sm_count) ? max_ctas_u32 : sm_count)
                          : default_direct_cap;

  // Path A: 1-pass Direct Symmetric Output Hardware Multicast (`out_mc_ptr != 0`).
  if (out_mc_u64 != 0ull) {
    const uint32_t cap_ctas =
        (max_ctas_u32 > 0u && max_ctas_u32 < sm_count) ? max_ctas_u32 : sm_count;
    if (idx_mode == 0) {
      const uint64_t sectors = (total_shard_packs + 31ull) >> 5;
      const uint32_t grid_ctas =
          static_cast<uint32_t>(sectors < cap_ctas ? (sectors > 0ull ? sectors : 1ull) : cap_ctas);
      dispatch_ag_direct_mc<void>(base, world_size, grid_ctas, stream);
    } else {
      const uint32_t grid_ctas = (num_rows < cap_ctas) ? num_rows : cap_ctas;
      const uint64_t row_off =
          (idx_mode == 1) ? (static_cast<uint64_t>(rank) * static_cast<uint64_t>(num_rows)) : 0ull;
      if (idx_is_i64) {
        base.dst_idx_ptr = static_cast<const int64_t*>(dst_idx.data_ptr()) + row_off;
        dispatch_ag_direct_mc<int64_t>(base, world_size, grid_ctas, stream);
      } else {
        base.dst_idx_ptr = static_cast<const int32_t*>(dst_idx.data_ptr()) + row_off;
        dispatch_ag_direct_mc<int32_t>(base, world_size, grid_ctas, stream);
      }
    }
    return;
  }

  // Path B: Large path (total_bytes > stage_bytes, stage_bytes >= 1 MiB):
  //   - mc_base != 0: Single-launch L2-resident 1-Hop Latin-Square pipelined TMA AllGather
  //   - mc_base == 0: Single-launch L2-resident 2-Lane Pipelined TMA Ring
  if (static_cast<uint64_t>(stage_bytes) >= kLargeMinStageBytes &&
      total_bytes > static_cast<uint64_t>(stage_bytes) &&
      total_shard_packs <= 0xFFFFFFFFull) {
    const uint32_t large_cap = (kLargeCtas < sm_count) ? kLargeCtas : sm_count;
    uint32_t large_ctas =
        (max_ctas_u32 > 0u && max_ctas_u32 < large_cap) ? max_ctas_u32 : large_cap;
    if (idx_mode == 0) {
      const uint64_t sectors = (total_shard_packs + 31ull) >> 5;
      const uint64_t max_work = (sectors > 0ull) ? sectors : 1ull;
      if (static_cast<uint64_t>(large_ctas) > max_work) {
        large_ctas = static_cast<uint32_t>(max_work);
      }
    } else if (large_ctas > num_rows) {
      large_ctas = num_rows;
    }
    const uint64_t cta_cap_packs =
        ((2ull * base.stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
    const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;

    if (base.mc_base != 0u) {
      if (idx_mode == 0) {
        const uint64_t max_slot_bytes = (cta_cap_bytes / kAgMcSlots) & ~255ull;
        if (max_slot_bytes >= 512ull) {
          const uint64_t eff_slot_bytes =
              max_slot_bytes < kAgMcTargetSlotBytes ? max_slot_bytes : kAgMcTargetSlotBytes;
          const uint64_t sectors = (total_shard_packs + 31ull) >> 5;
          const uint64_t max_cta_packs =
              ((sectors + large_ctas - 1ull) / large_ctas) << 5;
          const uint64_t max_cta_bytes = max_cta_packs * 16ull;
          uint64_t waves = (max_cta_bytes + eff_slot_bytes - 1ull) / eff_slot_bytes;
          if (waves < 1ull) waves = 1ull;
          uint64_t wave_packs = ((max_cta_packs + waves - 1ull) / waves + 1ull) & ~1ull;
          uint64_t slot_stride = ((wave_packs * 16ull) + 255ull) & ~255ull;
          while (slot_stride > max_slot_bytes) {
            ++waves;
            wave_packs = ((max_cta_packs + waves - 1ull) / waves + 1ull) & ~1ull;
            slot_stride = ((wave_packs * 16ull) + 255ull) & ~255ull;
          }
          LamportParams mp = base;
          mp.chunk_packs = static_cast<uint32_t>(total_shard_packs);
          mp.ring_waves = static_cast<uint32_t>(waves);
          mp.ring_lane_units = static_cast<uint32_t>(wave_packs);
          mp.ring_slot_stride_bytes = slot_stride;
          dispatch_ag_mc<void>(mp, world_size, large_ctas, dev_id, stream);
          return;
        }
      } else {
        const uint64_t row_bytes = static_cast<uint64_t>(row_packs) * 16ull;
        const uint64_t max_cta_rows =
            (static_cast<uint64_t>(num_rows) + large_ctas - 1ull) / large_ctas;
        const uint64_t min_slot_bytes = (row_bytes + 255ull) & ~255ull;

        bool fuse_local_idx = false;
        uint64_t idx_rank_stride = 0ull;
        uint64_t idx_region_bytes = 0ull;
        if (idx_mode == 2) {
          idx_rank_stride = ((max_cta_rows * 4ull) + 127ull) & ~127ull;
          idx_region_bytes =
              ((idx_rank_stride * static_cast<uint64_t>(world_size)) + 255ull) & ~255ull;
          if (idx_region_bytes + kAgMcSlots * min_slot_bytes <= cta_cap_bytes) {
            fuse_local_idx = true;
          } else {
            idx_rank_stride = 0ull;
            idx_region_bytes = 0ull;
          }
        }

        const uint64_t data_avail_bytes = cta_cap_bytes - idx_region_bytes;
        const uint64_t max_slot_bytes = (data_avail_bytes / kAgMcSlots) & ~255ull;
        if (min_slot_bytes <= max_slot_bytes) {
          const uint64_t eff_slot_bytes =
              max_slot_bytes < kAgMcTargetSlotBytes ? max_slot_bytes : kAgMcTargetSlotBytes;
          const uint64_t max_rows_per_wave =
              (eff_slot_bytes >= row_bytes) ? (eff_slot_bytes / row_bytes) : 1ull;
          uint64_t waves = (max_cta_rows + max_rows_per_wave - 1ull) / max_rows_per_wave;
          if (waves < 1ull) waves = 1ull;
          uint64_t wave_rows = (max_cta_rows + waves - 1ull) / waves;
          uint64_t slot_stride = ((wave_rows * row_bytes) + 255ull) & ~255ull;
          while (slot_stride > max_slot_bytes) {
            ++waves;
            wave_rows = (max_cta_rows + waves - 1ull) / waves;
            slot_stride = ((wave_rows * row_bytes) + 255ull) & ~255ull;
          }

          LamportParams mp = base;
          mp.chunk_packs = static_cast<uint32_t>(total_shard_packs);
          mp.ring_waves = static_cast<uint32_t>(waves);
          mp.ring_lane_units = static_cast<uint32_t>(wave_rows);
          mp.ring_slot_stride_bytes = slot_stride;

          if (idx_mode == 1) {
            mp.dst_idx_ptr = dst_idx.data_ptr();
            if (idx_is_i64) dispatch_ag_mc<int64_t>(mp, world_size, large_ctas, dev_id, stream);
            else dispatch_ag_mc<int32_t>(mp, world_size, large_ctas, dev_id, stream);
            return;
          }
          if (fuse_local_idx) {
            mp.local_idx_ptr = dst_idx.data_ptr();
            mp.local_idx_is_i64 = idx_is_i64 ? 1u : 0u;
            mp.mc_idx_region_bytes = idx_region_bytes;
            mp.mc_idx_rank_stride_bytes = static_cast<uint32_t>(idx_rank_stride);
            dispatch_ag_mc<int32_t>(mp, world_size, large_ctas, dev_id, stream);
            return;
          }
          if (idx_is_i64) {
            dispatch_ag_gather_idx_direct<int64_t>(
                base, static_cast<const int64_t*>(dst_idx.data_ptr()),
                static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas,
                stream);
          } else {
            dispatch_ag_gather_idx_direct<int32_t>(
                base, static_cast<const int32_t*>(dst_idx.data_ptr()),
                static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas,
                stream);
          }
          mp.dst_idx_ptr = idx_ws.data_ptr();
          dispatch_ag_mc<int32_t>(mp, world_size, large_ctas, dev_id, stream);
          return;
        }
      }
    }
    // Non-multicast (or tiny stage_bytes where 4*row_bytes > cta_cap): 2-Lane Pipelined TMA Ring.
    {
      const uint64_t cta_avail_bytes = (cta_cap_bytes - kAgRingCtaFlagBytes) & ~255ull;
      const uint64_t max_slot_bytes = (cta_avail_bytes / 4ull) & ~255ull;
      const uint64_t target_slot_bytes =
          max_slot_bytes < kAgRingTargetSlotBytes ? max_slot_bytes : kAgRingTargetSlotBytes;

      if (idx_mode == 0) {
        const uint64_t sectors = (total_shard_packs + 31ull) >> 5;
        const uint64_t max_cta_packs =
            ((sectors + large_ctas - 1ull) / large_ctas) << 5;
        const uint64_t max_cta_bytes = max_cta_packs * 16ull;
        if (max_slot_bytes >= 512ull) {
          uint64_t waves =
              (max_cta_bytes + 2ull * target_slot_bytes - 1ull) / (2ull * target_slot_bytes);
          if (waves < 1ull) waves = 1ull;
          uint64_t lane_packs =
              ((max_cta_packs + 2ull * waves - 1ull) / (2ull * waves) + 1ull) & ~1ull;
          uint64_t slot_stride = ((lane_packs * 16ull) + 255ull) & ~255ull;
          while (slot_stride > max_slot_bytes) {
            ++waves;
            lane_packs = ((max_cta_packs + 2ull * waves - 1ull) / (2ull * waves) + 1ull) & ~1ull;
            slot_stride = ((lane_packs * 16ull) + 255ull) & ~255ull;
          }
          LamportParams rp = base;
          rp.chunk_packs = static_cast<uint32_t>(total_shard_packs);
          rp.ring_waves = static_cast<uint32_t>(waves);
          rp.ring_lane_units = static_cast<uint32_t>(lane_packs);
          rp.ring_slot_stride_bytes = slot_stride;
          dispatch_ag_ring<void>(rp, world_size, large_ctas, dev_id, stream);
          return;
        }
      } else {
        const uint64_t row_bytes = static_cast<uint64_t>(row_packs) * 16ull;
        if (row_bytes <= max_slot_bytes) {
          const uint64_t max_cta_rows =
              (static_cast<uint64_t>(num_rows) + large_ctas - 1ull) / large_ctas;
          const uint64_t max_rows_per_lane =
              (target_slot_bytes >= row_bytes) ? (target_slot_bytes / row_bytes) : 1ull;
          uint64_t waves =
              (max_cta_rows + 2ull * max_rows_per_lane - 1ull) / (2ull * max_rows_per_lane);
          if (waves < 1ull) waves = 1ull;
          uint64_t lane_rows = (max_cta_rows + 2ull * waves - 1ull) / (2ull * waves);
          uint64_t slot_stride = ((lane_rows * row_bytes) + 255ull) & ~255ull;
          while (slot_stride > max_slot_bytes) {
            ++waves;
            lane_rows = (max_cta_rows + 2ull * waves - 1ull) / (2ull * waves);
            slot_stride = ((lane_rows * row_bytes) + 255ull) & ~255ull;
          }
          LamportParams rp = base;
          rp.chunk_packs = static_cast<uint32_t>(total_shard_packs);
          rp.ring_waves = static_cast<uint32_t>(waves);
          rp.ring_lane_units = static_cast<uint32_t>(lane_rows);
          rp.ring_slot_stride_bytes = slot_stride;

          if (idx_mode == 1) {
            rp.dst_idx_ptr = dst_idx.data_ptr();
            if (idx_is_i64) dispatch_ag_ring<int64_t>(rp, world_size, large_ctas, dev_id, stream);
            else dispatch_ag_ring<int32_t>(rp, world_size, large_ctas, dev_id, stream);
            return;
          }
          // idx_mode == 2 (per-rank local map): fuse index gather inside Ring prologue if it fits.
          const uint64_t cta_idx_cap_u32 =
              ((cta_avail_bytes / static_cast<uint64_t>(world_size)) / 4ull) & ~31ull;
          if (max_cta_rows <= cta_idx_cap_u32) {
            rp.dst_idx_ptr = idx_ws.data_ptr();
            rp.local_idx_ptr = dst_idx.data_ptr();
            rp.local_idx_is_i64 = idx_is_i64 ? 1u : 0u;
            dispatch_ag_ring<int32_t>(rp, world_size, large_ctas, dev_id, stream);
            return;
          }
          // Very large M on tiny stage_bytes: gather local indices via Direct then Ring scatter.
          if (idx_is_i64) {
            dispatch_ag_gather_idx_direct<int64_t>(
                base, static_cast<const int64_t*>(dst_idx.data_ptr()),
                static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas,
                stream);
          } else {
            dispatch_ag_gather_idx_direct<int32_t>(
                base, static_cast<const int32_t*>(dst_idx.data_ptr()),
                static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas,
                stream);
          }
          rp.dst_idx_ptr = idx_ws.data_ptr();
          dispatch_ag_ring<int32_t>(rp, world_size, large_ctas, dev_id, stream);
          return;
        }
      }
    }
  }

  // Direct 3-Stage Lamport path (<= stage_bytes, or tiny stage_bytes chunked fallback).
  if (idx_mode == 0) {
    dispatch_ag_direct<void>(base, stream, world_size, total_shard_packs, direct_max_ctas);
  } else if (idx_mode == 1) {
    base.dst_idx_ptr = dst_idx.data_ptr();
    if (idx_is_i64) {
      dispatch_ag_direct<int64_t>(base, stream, world_size, total_shard_packs, direct_max_ctas);
    } else {
      dispatch_ag_direct<int32_t>(base, stream, world_size, total_shard_packs, direct_max_ctas);
    }
  } else {
    if (idx_is_i64) {
      dispatch_ag_gather_idx_direct<int64_t>(
          base, static_cast<const int64_t*>(dst_idx.data_ptr()),
          static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas, stream);
    } else {
      dispatch_ag_gather_idx_direct<int32_t>(
          base, static_cast<const int32_t*>(dst_idx.data_ptr()),
          static_cast<int32_t*>(idx_ws.data_ptr()), num_rows, world_size, direct_max_ctas, stream);
    }
    base.dst_idx_ptr = idx_ws.data_ptr();
    dispatch_ag_direct<int32_t>(base, stream, world_size, total_shard_packs, direct_max_ctas);
  }
}

#else
// ===========================================================================
// Mode 1: MNNVL ReduceScatter (Direct 3-Stage Lamport + Large 1-Hop Burst FP32)
// ===========================================================================

#if LAOYAO_LAMPORT_DTYPE == 0 || LAOYAO_LAMPORT_DTYPE == 1
struct ReduceTraits {
  static constexpr int kAccElems = 8;
  static inline bool check_dtype(const DLDataType& dt) {
    constexpr uint8_t kCode = (LAOYAO_LAMPORT_DTYPE == 0) ? kDLBfloat : kDLFloat;
    return dt.code == kCode && dt.bits == 16 && dt.lanes == 1;
  }
  static __device__ __forceinline__ float2 word_to_f2(uint32_t w) {
#if LAOYAO_LAMPORT_DTYPE == 0
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
#else
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
#endif
  }
  static __device__ __forceinline__ uint32_t f2_to_word(float2 f) {
#if LAOYAO_LAMPORT_DTYPE == 0
    const __nv_bfloat162 v = __float22bfloat162_rn(f);
#else
    const __half2 v = __float22half2_rn(f);
#endif
    return *reinterpret_cast<const uint32_t*>(&v);
  }
  static __device__ __forceinline__ void unpack_init(float (&acc)[8], const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = word_to_f2(w[i]);
      acc[2 * i] = f.x;
      acc[2 * i + 1] = f.y;
    }
  }
  static __device__ __forceinline__ void unpack_add(float (&acc)[8], const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = word_to_f2(w[i]);
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }
  static __device__ __forceinline__ uint4 pack_out(const float (&acc)[8]) {
    return make_uint4(
        f2_to_word(make_float2(acc[0], acc[1])),
        f2_to_word(make_float2(acc[2], acc[3])),
        f2_to_word(make_float2(acc[4], acc[5])),
        f2_to_word(make_float2(acc[6], acc[7])));
  }
};
#elif LAOYAO_LAMPORT_DTYPE == 2
struct ReduceTraits {
  static constexpr int kAccElems = 4;
  static inline bool check_dtype(const DLDataType& dt) {
    return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
  }
  static __device__ __forceinline__ void unpack_init(float (&acc)[4], const uint4& v) {
    acc[0] = __uint_as_float(v.x);
    acc[1] = __uint_as_float(v.y);
    acc[2] = __uint_as_float(v.z);
    acc[3] = __uint_as_float(v.w);
  }
  static __device__ __forceinline__ void unpack_add(float (&acc)[4], const uint4& v) {
    acc[0] += __uint_as_float(v.x);
    acc[1] += __uint_as_float(v.y);
    acc[2] += __uint_as_float(v.z);
    acc[3] += __uint_as_float(v.w);
  }
  static __device__ __forceinline__ uint4 pack_out(const float (&acc)[4]) {
    return make_uint4(
        __float_as_uint(acc[0]),
        __float_as_uint(acc[1]),
        __float_as_uint(acc[2]),
        __float_as_uint(acc[3]));
  }
};
#else
#error "LAOYAO_LAMPORT_DTYPE must be 0 (bf16), 1 (fp16), or 2 (fp32)"
#endif

// Self-sufficient 256-bit Direct 3-Stage Lamport ReduceScatter (`<= sm_count - 4` CTAs):
// Every CTA owns a contiguous 32B-pair slice `[u_lo, u_hi)` (collective-uniform independent of
// local pointer alignment; zero pure-receiver CTAs -> deadlock-free under any SM cap):
//   1. Phase 1 (Send): streams `[u_lo, u_hi)` to all `W - 1` peers in 4-peer-batched 256-bit
//      prefetched bursts (`ld_l2_u32x8` -> `st_rlx_sys_p2p_u32x8`), keeping 128 B/thread in flight
//      across multiple peer NVLink credit queues even on single-pass slices (`P=32..512`).
//   2. Phase 2 (Clear): 4x-unrolled L2-bypassing `st_cs_u32x8` contiguous sentinel clear.
//   3. Phase 3 (Reduce): 2-peer-batched L2-hot `ld_rlx_sys_l1na_u32x8` poll + exact-FP32 reduce
//      + L2-bypassing `st_cs_u32x8` output store.
template <int kWorldSize, uint32_t kThreads>
__global__ void __launch_bounds__(kThreads, 1)
lamport_reduce_scatter_kernel(LamportParams p) {
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t tid = threadIdx.x;
  const uint32_t n = p.chunk_packs;
  const uint32_t n_units = (n + 1u) >> 1;

  const uint32_t u_q = n_units / gridDim.x;
  const uint32_t u_rem = n_units - u_q * gridDim.x;
  const uint32_t u_lo = blockIdx.x * u_q + (blockIdx.x < u_rem ? blockIdx.x : u_rem);
  const uint32_t u_hi = u_lo + u_q + (blockIdx.x < u_rem ? 1u : 0u);

  const uint32_t send_ctas = (n_units < gridDim.x) ? n_units : gridDim.x;
  clear_next_stage_if_dirty_lockfree(ctx, blockIdx.x, send_ctas, kThreads);

  const bool stage_al32 = ((p.stage_packs & 1ull) == 0ull) && ((n & 1u) == 0u);
  const bool in_al32 = stage_al32 && ((p.rank_stride_packs & 1ull) == 0ull) &&
                       ((reinterpret_cast<uintptr_t>(p.in_ptr) & 31u) == 0u);
  const bool out_al32 = stage_al32 && ((reinterpret_cast<uintptr_t>(p.out_ptr) & 31u) == 0u);
  const uint64_t dst_stage_off = ctx.cur_off + ctx.rank_off;

  // Phase 1: 4-peer-batched 256-bit prefetched P2P burst (saturates HBM + NVLink TX queues).
  if (u_lo < u_hi) {
    if (in_al32) {
      for (uint32_t u = u_lo + tid; u < u_hi; u += kThreads) {
        const uint32_t p0 = u << 1;
#pragma unroll
        for (int s = 1; s < kWorldSize; s += 4) {
          uint4 a0, b0, a1, b1, a2, b2, a3, b3;
          const uint32_t d0 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
          ld_l2_u32x8(p.in_ptr + static_cast<uint64_t>(d0) * p.rank_stride_packs + p0, a0, b0);
          if (s + 1 < kWorldSize) {
            const uint32_t d1 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s + 1));
            ld_l2_u32x8(p.in_ptr + static_cast<uint64_t>(d1) * p.rank_stride_packs + p0, a1, b1);
          }
          if (s + 2 < kWorldSize) {
            const uint32_t d2 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s + 2));
            ld_l2_u32x8(p.in_ptr + static_cast<uint64_t>(d2) * p.rank_stride_packs + p0, a2, b2);
          }
          if (s + 3 < kWorldSize) {
            const uint32_t d3 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s + 3));
            ld_l2_u32x8(p.in_ptr + static_cast<uint64_t>(d3) * p.rank_stride_packs + p0, a3, b3);
          }
          st_rlx_sys_p2p_u32x8(
              reinterpret_cast<uint4*>(p.peer_ptrs[s]) + dst_stage_off + p0,
              sanitize_pack(a0), sanitize_pack(b0));
          if (s + 1 < kWorldSize) {
            st_rlx_sys_p2p_u32x8(
                reinterpret_cast<uint4*>(p.peer_ptrs[s + 1]) + dst_stage_off + p0,
                sanitize_pack(a1), sanitize_pack(b1));
          }
          if (s + 2 < kWorldSize) {
            st_rlx_sys_p2p_u32x8(
                reinterpret_cast<uint4*>(p.peer_ptrs[s + 2]) + dst_stage_off + p0,
                sanitize_pack(a2), sanitize_pack(b2));
          }
          if (s + 3 < kWorldSize) {
            st_rlx_sys_p2p_u32x8(
                reinterpret_cast<uint4*>(p.peer_ptrs[s + 3]) + dst_stage_off + p0,
                sanitize_pack(a3), sanitize_pack(b3));
          }
        }
      }
    } else {
      for (uint32_t u = u_lo + tid; u < u_hi; u += kThreads) {
        const uint32_t p0 = u << 1;
        const bool has_hi = (p0 + 1u < n);
#pragma unroll
        for (int s = 1; s < kWorldSize; ++s) {
          const uint32_t dst = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
          const uint4* const sp = p.in_ptr + static_cast<uint64_t>(dst) * p.rank_stride_packs + p0;
          uint4* const dp = reinterpret_cast<uint4*>(p.peer_ptrs[s]) + dst_stage_off + p0;
          st_relaxed_sys_u32x4(dp, sanitize_pack(ld_g_u32x4(sp)));
          if (has_hi) {
            st_relaxed_sys_u32x4(dp + 1u, sanitize_pack(ld_g_u32x4(sp + 1u)));
          }
        }
      }
    }
  }

  // Phase 2: Streaming L2-bypassing contiguous sentinel clear of previous dirty stage.
  if (ctx.dirty_packs > 0u) {
    if ((reinterpret_cast<uintptr_t>(ctx.dirty_local) & 31u) == 0u) {
      const uint32_t n_v8 = ctx.dirty_packs >> 1;
      const uint32_t d_q = n_v8 / gridDim.x;
      const uint32_t d_rem = n_v8 - d_q * gridDim.x;
      const uint32_t d_lo = blockIdx.x * d_q + (blockIdx.x < d_rem ? blockIdx.x : d_rem);
      const uint32_t d_hi = d_lo + d_q + (blockIdx.x < d_rem ? 1u : 0u);
      const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
      uint32_t v = d_lo + tid;
      for (; v + kThreads * 3u < d_hi; v += kThreads * 4u) {
        st_cs_u32x8(ctx.dirty_local + (static_cast<uint64_t>(v) << 1), sentinel, sentinel);
        st_cs_u32x8(
            ctx.dirty_local + (static_cast<uint64_t>(v + kThreads) << 1), sentinel, sentinel);
        st_cs_u32x8(
            ctx.dirty_local + (static_cast<uint64_t>(v + kThreads * 2u) << 1), sentinel, sentinel);
        st_cs_u32x8(
            ctx.dirty_local + (static_cast<uint64_t>(v + kThreads * 3u) << 1), sentinel, sentinel);
      }
      for (; v < d_hi; v += kThreads) {
        st_cs_u32x8(ctx.dirty_local + (static_cast<uint64_t>(v) << 1), sentinel, sentinel);
      }
      if ((ctx.dirty_packs & 1u) != 0u && blockIdx.x == 0u && tid == 0u) {
        st_cs_u32x4(ctx.dirty_local + (ctx.dirty_packs - 1u), sentinel);
      }
    } else {
      clear_stage_sentinel_strided(
          ctx.dirty_local, ctx.dirty_packs, blockIdx.x * kThreads + tid, gridDim.x * kThreads);
    }
  }

  // Phase 3: 2-peer-batched L2-hot 256-bit poll + exact-FP32 reduce + L2-evicting output store.
  const uint4* const own_shard = p.in_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs;
  constexpr uint32_t kInitPending = (1u << kWorldSize) - 2u;
  for (uint32_t u = u_lo + tid; u < u_hi; u += kThreads) {
    const uint32_t p0 = u << 1;
    const bool has_hi = (p0 + 1u < n);
    float acc0[ReduceTraits::kAccElems];
    float acc1[ReduceTraits::kAccElems];
    if (in_al32) {
      uint4 oa, ob;
      ld_l2_u32x8(own_shard + p0, oa, ob);
      ReduceTraits::unpack_init(acc0, oa);
      ReduceTraits::unpack_init(acc1, ob);
    } else {
      ReduceTraits::unpack_init(acc0, ld_g_u32x4(own_shard + p0));
      if (has_hi) {
        ReduceTraits::unpack_init(acc1, ld_g_u32x4(own_shard + p0 + 1u));
      }
    }

    uint32_t pending = kInitPending;
    if (stage_al32) {
      // Fast-path speculative parallel 2-peer sweep (covers 99.9%+ already-landed packets in 1 pass).
#pragma unroll
      for (int step = 1; step < kWorldSize; step += 2) {
        uint4 ra0, rb0, ra1, rb1;
        const uint32_t src0 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, step));
        ld_rlx_sys_l1na_u32x8(ctx.cur_local + static_cast<uint64_t>(src0) * n + p0, ra0, rb0);
        if (step + 1 < kWorldSize) {
          const uint32_t src1 = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, step + 1));
          ld_rlx_sys_l1na_u32x8(ctx.cur_local + static_cast<uint64_t>(src1) * n + p0, ra1, rb1);
        }
        if (!is_dirty_pack(ra0) && !is_dirty_pack(rb0)) {
          ReduceTraits::unpack_add(acc0, ra0);
          ReduceTraits::unpack_add(acc1, rb0);
          pending ^= (1u << step);
        }
        if (step + 1 < kWorldSize && !is_dirty_pack(ra1) && !is_dirty_pack(rb1)) {
          ReduceTraits::unpack_add(acc0, ra1);
          ReduceTraits::unpack_add(acc1, rb1);
          pending ^= (1u << (step + 1));
        }
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int step = 1; step < kWorldSize; ++step) {
        const uint32_t bit = 1u << step;
        if (pending & bit) {
          const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, step));
          const uint4* const sp = ctx.cur_local + static_cast<uint64_t>(src) * n + p0;
          if (stage_al32) {
            uint4 ra, rb;
            ld_rlx_sys_l1na_u32x8(sp, ra, rb);
            if (!is_dirty_pack(ra) && !is_dirty_pack(rb)) {
              ReduceTraits::unpack_add(acc0, ra);
              ReduceTraits::unpack_add(acc1, rb);
              pending ^= bit;
            }
          } else {
            const uint4 ra = ld_rlx_sys_l1na_u32x4(sp);
            if (!is_dirty_pack(ra)) {
              if (!has_hi) {
                ReduceTraits::unpack_add(acc0, ra);
                pending ^= bit;
              } else {
                const uint4 rb = ld_rlx_sys_l1na_u32x4(sp + 1u);
                if (!is_dirty_pack(rb)) {
                  ReduceTraits::unpack_add(acc0, ra);
                  ReduceTraits::unpack_add(acc1, rb);
                  pending ^= bit;
                }
              }
            }
          }
        }
      }
    }

    const uint4 out0 = ReduceTraits::pack_out(acc0);
    if (out_al32) {
      st_cs_u32x8(p.out_ptr + p0, out0, ReduceTraits::pack_out(acc1));
    } else {
      st_cs_u32x4(p.out_ptr + p0, out0);
      if (has_hi) {
        st_cs_u32x4(p.out_ptr + p0 + 1u, ReduceTraits::pack_out(acc1));
      }
    }
  }

  finish_direct_epoch(p, ctx, n * static_cast<uint32_t>(kWorldSize));
  pdl_trigger();
}

// --- Large-Payload 1-Hop Peer-Burst Exact-FP32 ReduceScatter (W in {2, 4, 6, 8}) ---

template <int kWorldSize>
__global__ void __launch_bounds__(kLargeThreads, 1)
lamport_reduce_scatter_large_kernel(LamportParams p) {
  pdl_wait();
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_packs;
  const uint64_t self_base = p.peer_ptrs[0];
  const uint32_t ep = large_enter_sync<kWorldSize>(p, flag_off);

  uint32_t beg, end;
  cta_pack_range(p.chunk_packs, beg, end);
  const uint32_t len = end - beg;

  // Peer-by-peer 4x-unrolled P2P burst into packed (W - 1) CTA-major slots.
#pragma unroll
  for (int s = 1; s < kWorldSize; ++s) {
    const int dst = ring_peer<kWorldSize>(p.rank, s);
    const uint32_t slot_on_dst = (static_cast<int>(p.rank) < dst) ? p.rank : (p.rank - 1u);
    const uint4* const src_p = p.in_ptr + static_cast<uint64_t>(dst) * p.rank_stride_packs + beg;
    uint4* const dst_p = reinterpret_cast<uint4*>(p.peer_ptrs[s]) + cta_off +
                         static_cast<uint64_t>(slot_on_dst) * len;
    uint32_t i = threadIdx.x;
    for (; i + kLargeThreads * 3u < len; i += kLargeThreads * 4u) {
      const uint4 v0 = ld_cs_u32x4(src_p + i);
      const uint4 v1 = ld_cs_u32x4(src_p + i + kLargeThreads);
      const uint4 v2 = ld_cs_u32x4(src_p + i + kLargeThreads * 2u);
      const uint4 v3 = ld_cs_u32x4(src_p + i + kLargeThreads * 3u);
      st_g_u32x4(dst_p + i, v0);
      st_g_u32x4(dst_p + i + kLargeThreads, v1);
      st_g_u32x4(dst_p + i + kLargeThreads * 2u, v2);
      st_g_u32x4(dst_p + i + kLargeThreads * 3u, v3);
    }
    for (; i < len; i += kLargeThreads) {
      st_g_u32x4(dst_p + i, ld_cs_u32x4(src_p + i));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0u) {
    __threadfence_system();
  }
  __syncthreads();
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
    st_release_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, p.rank), ep);
    const int src = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
    while (static_cast<int32_t>(
               ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, src)) - ep) < 0) {
    }
  }
  __syncthreads();

  // 2x-unrolled exact FP32 reduction across all W ranks (0 ULP vs FP32 reference).
  const uint4* const self_cta = reinterpret_cast<const uint4*>(self_base) + cta_off;
  const uint4* const in_own = p.in_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs + beg;
  uint4* const out_cta = p.out_ptr + beg;

  uint32_t i = threadIdx.x;
  for (; i + kLargeThreads < len; i += kLargeThreads * 2u) {
    const uint4 l0 = ld_cs_u32x4(in_own + i);
    const uint4 l1 = ld_cs_u32x4(in_own + i + kLargeThreads);
    uint4 r0[kWorldSize - 1], r1[kWorldSize - 1];
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      r0[s] = ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i);
      r1[s] = ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i + kLargeThreads);
    }
    float a0[ReduceTraits::kAccElems], a1[ReduceTraits::kAccElems];
    ReduceTraits::unpack_init(a0, l0);
    ReduceTraits::unpack_init(a1, l1);
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      ReduceTraits::unpack_add(a0, r0[s]);
      ReduceTraits::unpack_add(a1, r1[s]);
    }
    st_cs_u32x4(out_cta + i, ReduceTraits::pack_out(a0));
    st_cs_u32x4(out_cta + i + kLargeThreads, ReduceTraits::pack_out(a1));
  }
  for (; i < len; i += kLargeThreads) {
    float a0[ReduceTraits::kAccElems];
    ReduceTraits::unpack_init(a0, ld_cs_u32x4(in_own + i));
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      ReduceTraits::unpack_add(a0, ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i));
    }
    st_cs_u32x4(out_cta + i, ReduceTraits::pack_out(a0));
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, static_cast<uint64_t>(gridDim.x) * cta_cap_packs);
}

template <int kWorldSize, uint32_t kThreads>
inline void launch_rs_direct_impl(const LamportParams& p, uint32_t blocks, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(blocks, kThreads, stream, &attr);
  cudaError_t err =
      cudaLaunchKernelEx(&cfg, lamport_reduce_scatter_kernel<kWorldSize, kThreads>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_reduce_scatter launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize>
void launch_rs_direct_t(const LamportParams& p, uint32_t eff_max, cudaStream_t stream) {
  const uint32_t n_units = (p.chunk_packs + 1u) >> 1;
  auto calc_blocks = [&](uint32_t threads) -> uint32_t {
    const uint32_t min_clear =
        min_direct_clear_blocks(p.stage_packs, threads, kMinDirectClearCtas);
    const uint32_t work_blocks = (n_units + threads - 1u) / threads;
    const uint32_t natural = (work_blocks > min_clear) ? work_blocks : min_clear;
    const uint32_t capped = (natural < eff_max) ? natural : eff_max;
    return capped > 0u ? capped : 1u;
  };
  if (static_cast<uint64_t>(n_units) <= static_cast<uint64_t>(eff_max) * 128ull) {
    launch_rs_direct_impl<kWorldSize, 128u>(p, calc_blocks(128u), stream);
  } else if (static_cast<uint64_t>(n_units) <= static_cast<uint64_t>(eff_max) * 512ull) {
    launch_rs_direct_impl<kWorldSize, 512u>(p, calc_blocks(512u), stream);
  } else {
    launch_rs_direct_impl<kWorldSize, 1024u>(p, calc_blocks(1024u), stream);
  }
}

template <int kWorldSize>
void launch_rs_large_t(const LamportParams& p, uint32_t max_large_ctas, cudaStream_t stream) {
  const uint32_t sectors = (p.chunk_packs + 31u) >> 5;
  const uint32_t work_ctas = (sectors > 0u) ? sectors : 1u;
  const uint32_t grid_ctas = (work_ctas < max_large_ctas) ? work_ctas : max_large_ctas;
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kLargeThreads, stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_reduce_scatter_large_kernel<kWorldSize>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_reduce_scatter_large launch failed: " << cudaGetErrorString(err);
}

inline void dispatch_rs_chunked(
    LamportParams& base,
    cudaStream_t stream,
    int64_t world_size,
    uint64_t total_shard_packs,
    uint64_t max_chunk_packs,
    uint32_t cta_cap,
    bool is_large) {
  TVM_FFI_ICHECK(max_chunk_packs >= 1u);
  for (uint64_t off = 0u; off < total_shard_packs; off += max_chunk_packs) {
    LamportParams chunk = base;
    chunk.in_ptr = base.in_ptr + off;
    chunk.out_ptr = base.out_ptr + off;
    const uint64_t rem = total_shard_packs - off;
    chunk.chunk_packs = static_cast<uint32_t>(rem < max_chunk_packs ? rem : max_chunk_packs);
    if (is_large) {
      switch (world_size) {
        case 2: launch_rs_large_t<2>(chunk, cta_cap, stream); break;
        case 4: launch_rs_large_t<4>(chunk, cta_cap, stream); break;
        case 6: launch_rs_large_t<6>(chunk, cta_cap, stream); break;
        case 8: launch_rs_large_t<8>(chunk, cta_cap, stream); break;
        default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
      }
    } else {
      switch (world_size) {
        case 2: launch_rs_direct_t<2>(chunk, cta_cap, stream); break;
        case 4: launch_rs_direct_t<4>(chunk, cta_cap, stream); break;
        case 6: launch_rs_direct_t<6>(chunk, cta_cap, stream); break;
        case 8: launch_rs_direct_t<8>(chunk, cta_cap, stream); break;
        default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
      }
    }
  }
}

void RunLamportReduceScatter(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    int64_t max_ctas) {
  TVM_FFI_ICHECK(ReduceTraits::check_dtype(x.dtype()) && ReduceTraits::check_dtype(out.dtype()))
      << "lamport_reduce_scatter dtype mismatch";
  TVM_FFI_ICHECK(max_ctas >= 0)
      << "lamport_reduce_scatter: max_ctas must be >= 0, got " << max_ctas;
  const uint32_t max_ctas_u32 =
      (max_ctas <= 0)
          ? 0u
          : (static_cast<uint64_t>(max_ctas) > 0xFFFFFFFFull ? 0xFFFFFFFFu
                                                             : static_cast<uint32_t>(max_ctas));

  LamportParams base{};
  validate_common_comm_args(
      x, out, peer_ptrs_cpu, epochs, mc_base, rank, world_size, stage_bytes, base);

  const uint64_t out_nbytes = tensor_nbytes(out);
  TVM_FFI_ICHECK((out_nbytes % 16u) == 0u)
      << "lamport_reduce_scatter requires shard nbytes % 16 == 0, got " << out_nbytes;
  const uint64_t total_bytes = out_nbytes * static_cast<uint64_t>(world_size);
  TVM_FFI_ICHECK_EQ(tensor_nbytes(x), total_bytes);
  if (out_nbytes == 0u) return;

  const uint64_t total_shard_packs = out_nbytes / 16u;
  const int dev_id = x.device().device_id;
  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  base.rank_stride_packs = total_shard_packs;

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t default_direct_cap = (sm_count > 4u) ? (sm_count - 4u) : sm_count;
  const uint32_t direct_max_ctas =
      (max_ctas_u32 > 0u) ? ((max_ctas_u32 < sm_count) ? max_ctas_u32 : sm_count)
                          : default_direct_cap;

  // Use 1-Hop Burst Exact-FP32 Large Path when payload exceeds a single Direct stage
  // (avoids 2-chunk split & clear); keep <= stage_bytes on zero-barrier Direct 3-Stage Lamport.
  if (static_cast<uint64_t>(stage_bytes) >= kLargeMinStageBytes &&
      total_bytes > static_cast<uint64_t>(stage_bytes)) {
    const uint32_t large_cap = (kLargeCtas < sm_count) ? kLargeCtas : sm_count;
    const uint32_t large_ctas =
        (max_ctas_u32 > 0u && max_ctas_u32 < large_cap) ? max_ctas_u32 : large_cap;
    const uint64_t max_large = max_large_chunk_packs(base.stage_packs, world_size, large_ctas);
    if (max_large >= 32u) {
      dispatch_rs_chunked(
          base, stream, world_size, total_shard_packs, max_large, large_ctas, true);
      return;
    }
  }

  dispatch_rs_chunked(
      base,
      stream,
      world_size,
      total_shard_packs,
      base.stage_packs / static_cast<uint64_t>(world_size),
      direct_max_ctas,
      false);
}

#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_LAMPORT_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportAllGather);
#else
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportReduceScatter);
#endif
