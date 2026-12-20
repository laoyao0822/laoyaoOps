// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for Native Joint MXFP8
// AllGather (`lamport_all_gather_mxfp8`): FP8 E4M3FN data `[P, K]` + linear UE8M0
// uint8 scales `[P, K // 32]` -> gathered `out_q [W*P, K]` + optional in-place
// `SWIZZLE_32_4_4` (with padding zeroed in-kernel) or linear `out_sf`, plus optional
// fused `dst_row_indices` Direct-Scatter (global `[W*P]` or per-rank local `[P]`).
//
// Reuses `LamportCommBuffer` (`num_stages * stage_bytes` + `288 KiB` large flags + `64 KiB`
// MC flags + `epochs[7]`, supporting `num_stages` in `{2, 3}`) with 100% protocol
// interoperability with `lamport_all_gather`, `lamport_reduce_scatter`, and
// `gemm_reduce_scatter` (Eager & CUDA Graphs):
//   0. Path A — 1-Pass Direct Symmetric Output Hardware Multicast (`out_q_mc_ptr != 0`,
//      `out_sf_mc_ptr != 0`, `num_stages` in `{2, 3}`):
//      Zero entry barrier (absorbs MoE rank skew), 256-bit `LDG.E.NA.EFL2.256` ->
//      `STG.E.NA.EFL2.256` directly to symmetric multicast outputs (including 256-bit
//      packed `SWIZZLE_32_4_4` 128-row tiles for both contiguous and block-aligned scatter,
//      zero index comm even for local `[P]` scatter, rank-0 multicast padding zeroing),
//      single fused NVSwitch `multimem.red.release.sys` exit barrier on disjoint flags
//      (`kMcAgBarrierOff=16224`, `kMcAgLocalDoneOff=16256`, `kMcAgExpectedOff=16288`),
//      Blackwell PDL, and zero mutation of `epochs[0..6]`.
//   1. Path B Direct 3-Stage Lock-Free Lamport (`num_stages == 3`, `<= stage_bytes`):
//      Planar-per-chunk staging (`Q` packs followed by `SF` packs) with `0x7FFFFFFFu`
//      XOR sentinel encoding (100% bit-exact for ALL valid OCP MXFP8 data & UE8M0
//      scales in `[0, 254]`, including `-0.0` FP8 and `[0, 0, 0, 128]` scales, while
//      sharing the exact `0x80000000u` buffer sentinel with BF16 Lamport collectives).
//      Uses `multimem.st` when `mc_base != 0`, direct register write for own shard,
//      ready-first out-of-order polling, 256-bit non-polluting prev1 clear with
//      CUDA-Graph-safe minimum CTA floor, hidden swizzle padding row zeroing,
//      `red.async.release.global.gpu`, and early Blackwell PDL trigger.
//   2. Single-Launch CTA-Major Large-Payload Path (`total_packed_bytes > stage_bytes`
//      with `stage_bytes >= 1 MiB`; 96 CTAs):
//      Planar-per-slot staging (`Q` bytes followed immediately by `SF` bytes, 32B aligned)
//      with zero sentinel clearing and zero payload encoding:
//        - NVSwitch (`mc_base != 0`, 288 threads/CTA, 144 KiB SMEM): L2-resident 1-Hop
//          Latin-Square pipelined TMA push (Warp 0 pushes `Q + SF` with `red.async.rel.sys`),
//          Warps 1..4 zero-wait TMA consumers for `out_q`, Warps 5..6 co-running `out_sf`
//          consumers (linear or `SWIZZLE_32_4_4`, 100% hidden behind TMA), Warps 7..8
//          independent own-shard (`out_q + out_sf`) & swizzle padding workers, plus
//          disjoint CTA-tail fused local-index exchange.
//        - Non-Multicast (`mc_base == 0`, 576 threads/CTA, 128 KiB SMEM): L2-resident
//          2-Lane Pipelined TMA Ring (hop 0 packs `Q + SF`, hops >= 1 forward jointly).

#include <cuda.h>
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

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kSentinelU32 = 0x80000000u;
constexpr uint32_t kXorMaskU32 = 0x7FFFFFFFu;
constexpr uint32_t kMaxWorldSize = 8u;

// Must match api/comm.py & lamport_comm.cu buffer layout:
constexpr uint32_t kLargeCtas = 96u;
// CUDA-Graph-safe minimum CTA floor for Direct-path dirty-stage clearing (host cannot read
// GPU-resident `epochs[2..4]`; capped by stage capacity for dedicated tiny buffers).
constexpr uint32_t kMinDirectClearCtas = 48u;
constexpr uint32_t kLargeFlagsPerCta = 24u;
constexpr uint32_t kFlagStrideU32 = 32u;
constexpr uint64_t kLargeFlagBytes =
    static_cast<uint64_t>(kLargeCtas) * kLargeFlagsPerCta * kFlagStrideU32 * 4ull;  // 294,912 B
constexpr uint64_t kLargeMinStageBytes = 1024ull * 1024ull;

// Shared with gemm_rs.cu & lamport_comm.cu (64 KiB MC flag region at flag_base_bytes + kLargeFlagBytes):
constexpr uint32_t kMcSlotDone0Off = 16000u;
constexpr uint32_t kMcSlotDone1Off = 16032u;
constexpr uint32_t kMcSlotNeed0Off = 16096u;
constexpr uint32_t kMcSlotNeed1Off = 16128u;
constexpr uint32_t kMcAsyncActiveOff = 16192u;
// Disjoint 128B-isolated flags for Path A Direct Symmetric Output MC AllGather:
constexpr uint32_t kMcAgBarrierOff = 16224u;
constexpr uint32_t kMcAgLocalDoneOff = 16256u;
constexpr uint32_t kMcAgExpectedOff = 16288u;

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

// Direct & Large AG tuning parameters:
constexpr uint32_t kDirectThreads = 256u;     // small-payload & fallback Direct AG block size
constexpr uint32_t kDirectMedThreads = 512u;  // medium-payload & scatter Direct AG block size
constexpr uint32_t kDirectBigThreads = 1024u; // Decode BS=256/384 high-MLP Direct AG block size
constexpr uint32_t kDirectMaxCtas = 144u;     // unthrottled Direct AG cap (~1 wave on 148-SM B300)
constexpr uint32_t kDirectMcThreads = 256u;   // 8 warps/CTA for 1-pass Direct MC AG

constexpr uint32_t kMcProdChunk = 8192u;      // 8 KiB x 2 producer smem buffers = 16 KiB
constexpr uint32_t kMcConsChunk = 16384u;     // 16 KiB x 2 x 4 consumer smem buffers = 128 KiB
constexpr uint32_t kMcConsWarps = 4u;         // Warps 1..4: zero-wait TMA out_q consumers
constexpr uint32_t kMcSfWarps = 2u;           // Warps 5..6: co-running out_sf consumers
constexpr uint32_t kMcOwnWarps = 2u;          // Warps 7..8: own-shard + swizzle pad workers
constexpr uint32_t kMcTmaWarps = 1u + kMcConsWarps;
constexpr uint32_t kMcSfThreads = kMcSfWarps * 32u;    // 64 threads
constexpr uint32_t kMcOwnThreads = kMcOwnWarps * 32u;  // 64 threads
constexpr uint32_t kMcConsSyncThreads = (kMcConsWarps + kMcSfWarps) * 32u;  // 192 threads
constexpr uint32_t kMcThreads = (kMcTmaWarps + kMcSfWarps + kMcOwnWarps) * 32u;  // 288 threads
constexpr uint32_t kMcSmemBytes =
    2u * kMcProdChunk + 2u * kMcConsWarps * kMcConsChunk;  // 144 KiB
constexpr uint32_t kMcSlots = 4u;
constexpr uint64_t kMcTargetSlotBytes = 112ull * 1024ull;  // 4*96*112KiB = 42 MiB hot in L2, 3 waves
constexpr uint64_t kTmaL2EvictFirst = 0x1000000000000000ull;

constexpr uint32_t kRingProdThreads = 64u;
constexpr uint32_t kRingConsThreads = 512u;
constexpr uint32_t kRingThreads = kRingProdThreads + kRingConsThreads;  // 576 threads
constexpr uint32_t kRingTmaChunk = 32768u;    // 32 KiB x 4 smem buffers = 128 KiB
constexpr uint32_t kRingSmemBytes = 4u * kRingTmaChunk;
constexpr uint32_t kRingFlagsPerCta = 10u;
constexpr uint64_t kRingCtaFlagBytes =
    static_cast<uint64_t>(kRingFlagsPerCta) * kFlagStrideU32 * sizeof(uint32_t);  // 1280 B/CTA
constexpr uint64_t kRingTargetSlotBytes = 160ull * 1024ull;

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

struct Mxfp8AgParams {
  const uint4* in_q;
  const uint8_t* in_sf;
  uint4* out_q;
  uint8_t* out_sf;
  uint64_t peer_ptrs[kMaxWorldSize];  // ring-rotated on host: [0]=self, [s]=(rank+s)%W
  uint64_t mc_base;
  uint64_t out_q_mc_ptr;              // Path A: 16B-aligned MC VA of out_q (0 = Path B staging)
  uint64_t out_sf_mc_ptr;             // Path A: 16B-aligned MC VA of out_sf (0 = Path B staging)
  uint64_t flag_base_bytes;           // num_stages * stage_bytes (2* or 3*stage_bytes)
  uint32_t* epochs;
  const void* dst_idx_ptr;            // nullptr if no scatter, else int32_t* or int64_t*
  const void* local_idx_ptr;          // non-null only for Large fused local-index gather
  uint64_t stage_packs;
  uint64_t slot_stride_bytes;         // per-slot byte stride for Large AG (MC & Ring, 256B aligned)
  uint64_t mc_idx_region_bytes;       // MC Large disjoint tail local-idx region bytes (256B aligned)
  uint32_t rank;
  uint32_t num_rows;                  // P (rows per rank)
  uint32_t m_total;                   // W * P
  uint32_t padded_m;                  // ceil(W*P / 128) * 128 (used when swizzled != 0)
  uint32_t K;                         // columns of x_q (K > 0, K % 32 == 0)
  uint32_t G;                         // K / 32 (linear scale columns)
  uint32_t q_packs;                   // K / 16 (always even since K % 32 == 0)
  uint32_t q_pair_cols;               // q_packs / 2 (32B pairs per row)
  uint32_t sf_row_packs;              // ceil(G / 16)
  uint32_t n_col_blocks;              // ceil(G / 4)
  uint32_t row_off;                   // Direct chunk starting local row
  uint32_t chunk_rows;                // Direct chunk row count (or index gather count)
  uint32_t chunk_q_packs;             // Direct: chunk_rows * q_packs
  uint32_t chunk_sf_packs;            // Direct: chunk_rows * sf_row_packs
  uint32_t shard_packs;               // Direct: per-rank staging stride in 16B packs
  uint32_t waves;                     // Large AG waves per CTA
  uint32_t wave_rows;                 // Large AG rows per wave (MC) or per lane (Ring)
  uint32_t mc_idx_rank_stride_bytes;  // MC Large per-rank local-idx stride bytes (128B aligned)
  uint32_t swizzled;                  // 1 = SWIZZLE_32_4_4, 0 = linear
  uint32_t zero_pad_rows;             // 1 = zero swizzle padding rows [m_total, padded_m)
  uint32_t local_idx_is_i64;          // 1 if local_idx_ptr points to int64_t
  uint32_t in_sf_aligned16;           // 1 if (G % 16 == 0) && ((in_sf & 15) == 0)
  uint32_t out_sf_aligned16;          // 1 if (G % 16 == 0) && ((out_sf & 15) == 0)
  FastDivU32 div_q_packs;
  FastDivU32 div_q_pair_cols;
  FastDivU32 div_sf_row_packs;
  FastDivU32 div_chunk_rows;
  FastDivU32 div_n_col_blocks;
};

// ---------------------------------------------------------------------------
// SM100/SM103 Inline PTX & Protocol Helpers (exact match with lamport_comm.cu)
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

__device__ __forceinline__ uint32_t encode_u32(uint32_t w) {
  const uint32_t e = w ^ kXorMaskU32;
  return (e == kSentinelU32) ? 0u : e;
}

__device__ __forceinline__ uint4 encode_pack(const uint4& v) {
  return make_uint4(encode_u32(v.x), encode_u32(v.y), encode_u32(v.z), encode_u32(v.w));
}

__device__ __forceinline__ uint4 decode_pack(const uint4& v) {
  return make_uint4(
      v.x ^ kXorMaskU32, v.y ^ kXorMaskU32, v.z ^ kXorMaskU32, v.w ^ kXorMaskU32);
}

__device__ __forceinline__ bool is_dirty_pack(const uint4& v) {
  return (v.x == kSentinelU32) | (v.y == kSentinelU32) |
         (v.z == kSentinelU32) | (v.w == kSentinelU32);
}

__device__ __forceinline__ bool is_dirty_pair(const uint4& a, const uint4& b) {
  return is_dirty_pack(a) | is_dirty_pack(b);
}

__device__ __forceinline__ uint4 ld_g_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_volatile_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_cs_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cs_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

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
  (void)mc_ptr;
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
  (void)ptr;
  (void)v;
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
  (void)ptr;
  (void)v;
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
  a = ld_g_u32x4(ptr);
  b = ld_g_u32x4(ptr + 1);
#endif
}

__device__ __forceinline__ uint4 ld_l2_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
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

__device__ __forceinline__ void st_rlx_sys_mc_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "st.relaxed.sys.global.L1::no_allocate.L2::evict_first.v8.b32 "
      "[%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
      : "memory");
#else
  st_multimem_relaxed_sys_u32x4(ptr, a);
  st_multimem_relaxed_sys_u32x4(ptr + 1, b);
#endif
}

__device__ __forceinline__ void st_rlx_sys_p2p_u32x8(uint4* ptr, const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "st.relaxed.sys.global.L1::no_allocate.L2::evict_first.v8.b32 "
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

__device__ __forceinline__ void ld_rlx_sys_l1na_u32x8(
    const uint4* ptr, uint4& a, uint4& b) {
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

__device__ __forceinline__ void st_mc_l1na_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile("st.global.L1::no_allocate.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(v)
               : "memory");
#else
  st_multimem_relaxed_sys_u32(ptr, v);
#endif
}

__device__ __forceinline__ void st_mc_l1na_u8(uint8_t* ptr, uint8_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const uint32_t v32 = static_cast<uint32_t>(v);
  asm volatile("st.global.L1::no_allocate.u8 [%0], %1;"
               :
               : "l"(ptr), "r"(v32)
               : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t select_u32_4(const uint32_t (&a)[4], uint32_t idx) {
  uint32_t v = a[0];
  if (idx == 1u) v = a[1];
  if (idx == 2u) v = a[2];
  if (idx == 3u) v = a[3];
  return v;
}

template <int kWorldSize>
__device__ __forceinline__ int ring_peer(uint32_t rank, int step) {
  const int dst = static_cast<int>(rank) + step;
  return dst < kWorldSize ? dst : (dst - kWorldSize);
}

template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_ptr(const Mxfp8AgParams& p, uint32_t idx) {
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

__device__ __forceinline__ uint32_t* mc_rflag(
    uint64_t base_plus_flag_off, uint32_t cta, uint32_t slot) {
  return large_flag_ptr(base_plus_flag_off, cta, slot) + 16u;
}

__device__ __forceinline__ uint32_t* mc_fflag(
    uint64_t base_plus_flag_off, uint32_t cta, uint32_t sender_rk, uint32_t slot) {
  const uint32_t line = (slot < 3u) ? (16u + sender_rk) : (8u + sender_rk);
  const uint32_t word = (slot < 3u) ? (8u + slot * 8u) : 16u;
  return large_flag_ptr(base_plus_flag_off, cta, line) + word;
}

__device__ __forceinline__ uint32_t* mc_lseq(
    uint64_t self_plus_flag_off, uint32_t cta, uint32_t slot) {
  return large_flag_ptr(self_plus_flag_off, cta, slot) + 24u;
}

__device__ __forceinline__ uint32_t* mc_idx_rflag(
    uint64_t base_plus_flag_off, uint32_t cta, uint32_t src_rk) {
  return large_flag_ptr(base_plus_flag_off, cta, src_rk) + 8u;
}

__device__ __forceinline__ uint32_t* mc_idx_seq(
    uint64_t self_plus_flag_off, uint32_t cta) {
  return large_flag_ptr(self_plus_flag_off, cta, 4u) + 24u;
}

__device__ __forceinline__ uint32_t* ring_flag_ptr(
    uint64_t base_plus_cta_flag_off, uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_cta_flag_off) +
         static_cast<uint64_t>(idx) * kFlagStrideU32;
}

__device__ __forceinline__ void drain_mc_async_slots(const Mxfp8AgParams& p) {
  if (p.mc_base == 0ull) return;
  const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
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

__device__ __forceinline__ void clear_mc_async_active(const Mxfp8AgParams& p) {
  if (p.mc_base == 0ull) return;
  const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
  uint32_t* const f = reinterpret_cast<uint32_t*>(p.peer_ptrs[0] + mc_flag_off);
  if (ld_relaxed_gpu_u32(f + kMcAsyncActiveOff) != 0u) {
    st_relaxed_gpu_u32(f + kMcAsyncActiveOff, 0u);
  }
}

__device__ __forceinline__ void clear_stage_sentinel_strided(
    uint4* dst, uint32_t packs, uint32_t tid, uint32_t stride) {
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

template <uint32_t kThreads>
__device__ __forceinline__ void clear_stage_sentinel_contig(
    uint4* dst, uint32_t packs, uint32_t bid, uint32_t tid, uint32_t grid_ctas) {
  if ((reinterpret_cast<uintptr_t>(dst) & 31u) != 0u) {
    clear_stage_sentinel_strided(dst, packs, bid * kThreads + tid, grid_ctas * kThreads);
    return;
  }
  // Warp-aligned per-CTA contiguous 256-bit clear: avoids power-of-2 L2/HBM partition aliasing
  // (e.g. 64 * 1024 * 32B = 2 MiB stride) while preserving 100% coalesced 256-bit bursts.
  const uint32_t n_v8 = packs >> 1;
  const uint32_t v_per = (((n_v8 + grid_ctas - 1u) / grid_ctas) + 31u) & ~31u;
  const uint32_t v_lo = bid * v_per;
  const uint32_t v_hi = (v_lo < n_v8) ? ((v_lo + v_per < n_v8) ? (v_lo + v_per) : n_v8) : v_lo;
  const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
  uint32_t v = v_lo + tid;
  for (; v + kThreads * 3u < v_hi; v += kThreads * 4u) {
    st_cs_u32x8(dst + (static_cast<uint64_t>(v) << 1), sentinel, sentinel);
    st_cs_u32x8(dst + (static_cast<uint64_t>(v + kThreads) << 1), sentinel, sentinel);
    st_cs_u32x8(dst + (static_cast<uint64_t>(v + kThreads * 2u) << 1), sentinel, sentinel);
    st_cs_u32x8(dst + (static_cast<uint64_t>(v + kThreads * 3u) << 1), sentinel, sentinel);
  }
  for (; v < v_hi; v += kThreads) {
    st_cs_u32x8(dst + (static_cast<uint64_t>(v) << 1), sentinel, sentinel);
  }
  if ((packs & 1u) != 0u && bid == 0u && tid == 0u) {
    st_cs_u32x4(dst + (packs - 1u), sentinel);
  }
}

template <int kWorldSize, uint32_t kBlockThreads>
__device__ __forceinline__ uint32_t large_enter_sync(
    const Mxfp8AgParams& p, uint64_t flag_off) {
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

template <int kWorldSize>
__device__ __forceinline__ void large_exit_sync(
    const Mxfp8AgParams& p, uint64_t flag_off, uint32_t ep, uint64_t used_packs) {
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
      p.epochs[0] = 2u;
      p.epochs[5] = ep;
      p.epochs[6] = 1u;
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
  uint4* cur_local;
  uint4* dirty_local;
  uint4* next_local;
};

__device__ __forceinline__ StageCtx load_stage_ctx(const Mxfp8AgParams& p) {
  if (p.epochs[6] != 0u) {
    drain_mc_async_slots(p);
  }
  StageCtx ctx{};
  ctx.cur_stage = p.epochs[0];
  ctx.dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.next_stage = (ctx.cur_stage + 1u == 3u) ? 0u : (ctx.cur_stage + 1u);
  ctx.dirty_packs = p.epochs[2u + ctx.dirty_stage];
  ctx.next_dirty_packs = p.epochs[2u + ctx.next_stage];
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  const uint64_t dirty_off = static_cast<uint64_t>(ctx.dirty_stage) * p.stage_packs;
  const uint64_t next_off = static_cast<uint64_t>(ctx.next_stage) * p.stage_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + dirty_off;
  ctx.next_local = local_base + next_off;
  return ctx;
}

// Lock-free AllGather Large->Direct next-stage clear: every active sender CTA (< send_ctas)
// clears its slice of `next_stage` and system-fences before broadcasting its non-empty `cur_stage`
// packs to all W-1 peers (zero spin-wait, safe even with 1 SM free).
__device__ __forceinline__ void clear_next_stage_if_dirty_ag(
    uint4* next_local,
    uint32_t next_dirty_packs,
    uint32_t send_ctas,
    uint32_t block_threads) {
  if (next_dirty_packs > 0u && blockIdx.x < send_ctas) {
    clear_stage_sentinel_strided(
        next_local,
        next_dirty_packs,
        blockIdx.x * block_threads + threadIdx.x,
        send_ctas * block_threads);
    __syncthreads();
    if (threadIdx.x == 0u) {
      __threadfence_system();
    }
    __syncthreads();
  }
}

// Lock-free last-CTA-wins Direct epoch commit (zero CTA-0 spin-wait, safe under partial SM residency).
__device__ __forceinline__ void finish_direct_epoch_reload(
    const Mxfp8AgParams& p, uint32_t cur_dirty_packs) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t done = atomic_add_acq_rel_gpu(&p.epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      const uint32_t cur = p.epochs[0];
      const uint32_t dirty = (cur == 0u) ? 2u : (cur - 1u);
      const uint32_t next = (cur + 1u == 3u) ? 0u : (cur + 1u);
      p.epochs[2u + dirty] = 0u;
      p.epochs[2u + next] = 0u;
      p.epochs[2u + cur] = cur_dirty_packs;
      p.epochs[0] = next;
      p.epochs[6] = 0u;
      p.epochs[1] = 0u;
      clear_mc_async_active(p);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// MXFP8 Scale SWIZZLE_32_4_4 & Linear Load/Store Helpers
// ---------------------------------------------------------------------------

// Returns uint32_t element offset inside SWIZZLE_32_4_4 for row `r` and 4-group col block `gb`.
// Byte offset = swz_u32_off * 4 = ((r>>7)*n_col_blocks + gb)*512 + (r&31)*16 + ((r>>5)&3)*4.
__device__ __forceinline__ uint64_t swz_u32_off(
    uint64_t r, uint32_t gb, uint32_t n_col_blocks) {
  return ((r >> 7) * static_cast<uint64_t>(n_col_blocks) + static_cast<uint64_t>(gb)) * 128ull +
         ((r & 31ull) << 2) + ((r >> 5) & 3ull);
}

__device__ __forceinline__ uint32_t load_u32_tail_zero(
    const uint8_t* row_ptr, uint32_t byte_off, uint32_t G) {
  uint32_t val = 0u;
  if (byte_off < G) val |= static_cast<uint32_t>(row_ptr[byte_off]);
  if (byte_off + 1u < G) val |= static_cast<uint32_t>(row_ptr[byte_off + 1u]) << 8u;
  if (byte_off + 2u < G) val |= static_cast<uint32_t>(row_ptr[byte_off + 2u]) << 16u;
  if (byte_off + 3u < G) val |= static_cast<uint32_t>(row_ptr[byte_off + 3u]) << 24u;
  return val;
}

__device__ __forceinline__ uint4 load_sf_pack_16(
    const uint8_t* row_ptr, uint32_t byte_off, uint32_t G, bool aligned16_row) {
  if (aligned16_row && byte_off + 16u <= G) {
    return ld_g_u32x4(reinterpret_cast<const uint4*>(row_ptr + byte_off));
  }
  return make_uint4(
      load_u32_tail_zero(row_ptr, byte_off, G),
      load_u32_tail_zero(row_ptr, byte_off + 4u, G),
      load_u32_tail_zero(row_ptr, byte_off + 8u, G),
      load_u32_tail_zero(row_ptr, byte_off + 12u, G));
}

__device__ __forceinline__ void store_u32_tail_bytes(
    uint8_t* row_ptr, uint32_t byte_off, uint32_t G, uint32_t val) {
  if (byte_off < G) row_ptr[byte_off] = static_cast<uint8_t>(val & 0xFFu);
  if (byte_off + 1u < G) row_ptr[byte_off + 1u] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
  if (byte_off + 2u < G) row_ptr[byte_off + 2u] = static_cast<uint8_t>((val >> 16u) & 0xFFu);
  if (byte_off + 3u < G) row_ptr[byte_off + 3u] = static_cast<uint8_t>((val >> 24u) & 0xFFu);
}

__device__ __forceinline__ void store_sf_pack_16(
    uint8_t* out_sf,
    uint64_t dst_row,
    uint32_t sf_pack,
    const uint4& v,
    uint32_t G,
    uint32_t n_col_blocks,
    uint32_t swizzled,
    bool out_aligned16_row) {
  if (swizzled != 0u) {
    uint32_t* const out_u32 = reinterpret_cast<uint32_t*>(out_sf);
    const uint32_t gb0 = sf_pack * 4u;
    const uint64_t base = swz_u32_off(dst_row, gb0, n_col_blocks);
    if (gb0 + 3u < n_col_blocks) {
      st_cs_u32(out_u32 + base, v.x);
      st_cs_u32(out_u32 + base + 128ull, v.y);
      st_cs_u32(out_u32 + base + 256ull, v.z);
      st_cs_u32(out_u32 + base + 384ull, v.w);
    } else {
      if (gb0 < n_col_blocks) st_cs_u32(out_u32 + base, v.x);
      if (gb0 + 1u < n_col_blocks) st_cs_u32(out_u32 + base + 128ull, v.y);
      if (gb0 + 2u < n_col_blocks) st_cs_u32(out_u32 + base + 256ull, v.z);
    }
  } else {
    const uint32_t byte_off = sf_pack * 16u;
    uint8_t* const dst_row_ptr = out_sf + dst_row * static_cast<uint64_t>(G);
    if (out_aligned16_row && byte_off + 16u <= G) {
      st_cs_u32x4(reinterpret_cast<uint4*>(dst_row_ptr + byte_off), v);
    } else {
      store_u32_tail_bytes(dst_row_ptr, byte_off, G, v.x);
      store_u32_tail_bytes(dst_row_ptr, byte_off + 4u, G, v.y);
      store_u32_tail_bytes(dst_row_ptr, byte_off + 8u, G, v.z);
      store_u32_tail_bytes(dst_row_ptr, byte_off + 12u, G, v.w);
    }
  }
}

__device__ __forceinline__ void zero_swz_pad_rows(
    uint8_t* out_sf,
    uint32_t m_total,
    uint32_t padded_m,
    uint32_t n_col_blocks,
    const FastDivU32& div_n_col_blocks,
    uint32_t gtid,
    uint32_t gstride) {
  if (padded_m <= m_total) return;
  const uint32_t pad_rows = padded_m - m_total;
  const uint32_t total_u32 = pad_rows * n_col_blocks;
  uint32_t* const out_u32 = reinterpret_cast<uint32_t*>(out_sf);
  for (uint32_t idx = gtid; idx < total_u32; idx += gstride) {
    const uint32_t pr = fast_div_u32(idx, div_n_col_blocks);
    const uint32_t gb = idx - pr * n_col_blocks;
    out_u32[swz_u32_off(static_cast<uint64_t>(m_total + pr), gb, n_col_blocks)] = 0u;
  }
}

// ---------------------------------------------------------------------------
// Direct 3-Stage Local Index Gather (for idx_mode == 2 on Direct / tiny stage)
// ---------------------------------------------------------------------------

template <int kWorldSize, bool kUseMulticast, typename IdxT>
__global__ void __launch_bounds__(kDirectThreads, 2)
lamport_mxfp8_gather_indices_kernel(Mxfp8AgParams p) {
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t tid = blockIdx.x * kDirectThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kDirectThreads;
  const uint32_t n_elems = p.chunk_rows;
  const uint32_t rank_packs = (n_elems + 3u) >> 2;
  const uint32_t rank_u32_stride = rank_packs * 4u;

  const uint32_t send_ctas_raw = (n_elems + kDirectThreads - 1u) / kDirectThreads;
  const uint32_t send_ctas = (send_ctas_raw < gridDim.x) ? send_ctas_raw : gridDim.x;
  clear_next_stage_if_dirty_ag(ctx.next_local, ctx.next_dirty_packs, send_ctas, kDirectThreads);

  const IdxT* const local_in = static_cast<const IdxT*>(p.local_idx_ptr) + p.row_off;
  int32_t* const full_out = const_cast<int32_t*>(static_cast<const int32_t*>(p.dst_idx_ptr)) +
                            p.row_off;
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
    full_out[static_cast<uint64_t>(p.rank) * p.num_rows + idx] = static_cast<int32_t>(val);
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
            full_out[static_cast<uint64_t>(src) * p.num_rows + idx] = static_cast<int32_t>(v);
            pending ^= (1u << src);
          }
        }
      }
    }
  }

  finish_direct_epoch_reload(p, rank_packs * static_cast<uint32_t>(kWorldSize));
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// Direct 3-Stage Joint MXFP8 AllGather (Unified Grid-Stride Planar Q + SF)
// ---------------------------------------------------------------------------

// kIdxMode: 0 = contiguous, 1 = global dst_idx_ptr [W*P], 2 = fused local_idx_ptr [P]
template <int kWorldSize, bool kUseMulticast, int kIdxMode, bool kAligned32, uint32_t kThreads,
          typename IdxT = void>
__global__ void __launch_bounds__(kThreads, 1)
lamport_ag_mxfp8_direct_kernel(Mxfp8AgParams p) {
  constexpr bool kHasScatter = (kIdxMode != 0);
  constexpr bool kLocalIdx = (kIdxMode == 2);
  constexpr int kPollUnroll = (kThreads == kDirectBigThreads) ? 1 : kWorldSize;
  pdl_wait();
  if (p.epochs[6] != 0u) {
    drain_mc_async_slots(p);
  }
  const uint32_t tid = threadIdx.x;
  const uint32_t gtid = blockIdx.x * kThreads + tid;
  const uint32_t gstride = gridDim.x * kThreads;

  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  const uint64_t cur_off = static_cast<uint64_t>(p.epochs[0]) * p.stage_packs;
  uint4* const cur_local = local_base + cur_off;

  const uint32_t q_n = p.chunk_q_packs;
  const uint32_t q_units = kAligned32 ? (q_n >> 1) : q_n;
  const uint32_t sf_n = p.chunk_sf_packs;
  const uint32_t data_n = q_n + sf_n;
  const uint32_t total_units = q_units + sf_n;
  const uint32_t shard_n = p.shard_packs;
  const uint64_t stage_dst_base = cur_off + static_cast<uint64_t>(p.rank) * shard_n;

  // Balanced Q / SF work partitioning:
  // - Unthrottled (`total_units <= gstride`): 1 unit/thread across all active SMs (0 wrap-around).
  // - Throttled (`total_units > gstride`, e.g. max_ctas=48/64): assign warp-aligned contiguous
  //   per-CTA slices for BOTH Q and SF (SF on upper warp-aligned TIDs) so every CTA keeps 1024B
  //   warp coalescing and SF runs across all active SMs without wrap-around tails on CTAs 0..k.
  uint32_t q_u0 = gtid;
  uint32_t q_u1 = q_units;
  uint32_t q_step = gstride;
  uint32_t sf_lo = 0u;
  uint32_t sf_u0 = sf_n;
  uint32_t sf_u1 = sf_n;
  uint32_t sf_step = gstride;
  uint32_t active_send_ctas = gridDim.x;
  if (total_units <= gstride) {
    if (gtid >= q_units) {
      sf_u0 = gtid - q_units;
    }
    const uint32_t send_raw = (total_units + kThreads - 1u) / kThreads;
    active_send_ctas = (send_raw < gridDim.x) ? send_raw : gridDim.x;
  } else {
    const uint32_t q_per = (((q_units + gridDim.x - 1u) / gridDim.x) + 31u) & ~31u;
    const uint32_t q_lo = blockIdx.x * q_per;
    q_u1 = (q_lo < q_units) ? ((q_lo + q_per < q_units) ? (q_lo + q_per) : q_units) : q_lo;
    q_u0 = (q_lo < q_u1) ? (q_lo + tid) : q_u1;
    q_step = kThreads;

    const uint32_t sf_per = (((sf_n + gridDim.x - 1u) / gridDim.x) + 31u) & ~31u;
    sf_lo = blockIdx.x * sf_per;
    sf_u1 = (sf_lo < sf_n) ? ((sf_lo + sf_per < sf_n) ? (sf_lo + sf_per) : sf_n) : sf_lo;
    const uint32_t sf_span = sf_u1 - sf_lo;
    const uint32_t sf_aligned = (sf_span + 31u) & ~31u;
    const uint32_t sf_tid0 = (sf_aligned < kThreads) ? (kThreads - sf_aligned) : 0u;
    sf_u0 = (sf_span > 0u && tid >= sf_tid0) ? (sf_lo + (tid - sf_tid0)) : sf_u1;
    sf_step = kThreads;

    const uint32_t q_active = (q_units + q_per - 1u) / q_per;
    const uint32_t sf_active = (sf_n + sf_per - 1u) / sf_per;
    const uint32_t send_raw = (q_active > sf_active) ? q_active : sf_active;
    active_send_ctas = (send_raw < gridDim.x) ? send_raw : gridDim.x;
  }

  {
    const uint32_t cur_stage = p.epochs[0];
    const uint32_t next_stage = (cur_stage + 1u == 3u) ? 0u : (cur_stage + 1u);
    const uint32_t next_dirty_packs = p.epochs[2u + next_stage];
    clear_next_stage_if_dirty_ag(
        local_base + static_cast<uint64_t>(next_stage) * p.stage_packs,
        next_dirty_packs,
        active_send_ctas,
        kThreads);
  }

  // 1A. Send Q + Own-Shard Q (separate scope so Q & SF register live ranges never overlap!).
  {
    const uint4* const in_q_chunk = p.in_q + static_cast<uint64_t>(p.row_off) * p.q_packs;
    for (uint32_t u = q_u0; u < q_u1; u += q_step) {
      if constexpr (kAligned32) {
        const uint32_t p0 = u << 1;
        uint4 a0, b0;
        ld_l2_u32x8(in_q_chunk + p0, a0, b0);
        const uint4 sa0 = encode_pack(a0), sb0 = encode_pack(b0);
        if constexpr (kUseMulticast) {
          st_rlx_sys_mc_u32x8(reinterpret_cast<uint4*>(p.mc_base) + stage_dst_base + p0, sa0, sb0);
        } else {
          for (int s = 1; s < kWorldSize; ++s) {
            st_rlx_sys_p2p_u32x8(
                reinterpret_cast<uint4*>(select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                    stage_dst_base + p0,
                sa0, sb0);
          }
        }
        if constexpr (kHasScatter) {
          const uint32_t r_rel = fast_div_u32(u, p.div_q_pair_cols);
          const uint32_t pair_col = u - r_rel * p.q_pair_cols;
          const uint32_t local_row = p.row_off + r_rel;
          uint64_t my_dst_row;
          if constexpr (kLocalIdx) {
            const uint32_t my_idx_u32 =
                static_cast<uint32_t>(static_cast<const IdxT*>(p.local_idx_ptr)[local_row]);
            my_dst_row = static_cast<uint64_t>(my_idx_u32);
            if (pair_col == 0u || u == q_u0) {
              const uint64_t idx_u32_off = (stage_dst_base + data_n) * 4ull + r_rel;
              if constexpr (kUseMulticast) {
                st_multimem_relaxed_sys_u32(
                    reinterpret_cast<uint32_t*>(p.mc_base) + idx_u32_off, my_idx_u32);
              } else {
                for (int s = 1; s < kWorldSize; ++s) {
                  st_relaxed_sys_u32(
                      reinterpret_cast<uint32_t*>(
                          select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                          idx_u32_off,
                      my_idx_u32);
                }
              }
            }
          } else {
            my_dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
                p.dst_idx_ptr)[static_cast<uint64_t>(p.rank) * p.num_rows + local_row]);
          }
          st_cs_u32x8(p.out_q + my_dst_row * p.q_packs + (pair_col << 1), a0, b0);
        } else {
          st_cs_u32x8(
              p.out_q + (static_cast<uint64_t>(p.rank) * p.num_rows + p.row_off) * p.q_packs + p0,
              a0, b0);
        }
      } else {
        const uint4 local_v = ld_g_u32x4(in_q_chunk + u);
        const uint4 send_v = encode_pack(local_v);
        if constexpr (kUseMulticast) {
          st_multimem_relaxed_sys_u32x4(
              reinterpret_cast<uint4*>(p.mc_base) + stage_dst_base + u, send_v);
        } else {
          for (int s = 1; s < kWorldSize; ++s) {
            st_relaxed_sys_u32x4(
                reinterpret_cast<uint4*>(select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                    stage_dst_base + u,
                send_v);
          }
        }
        if constexpr (kHasScatter) {
          const uint32_t r_rel = fast_div_u32(u, p.div_q_packs);
          const uint32_t col_pack = u - r_rel * p.q_packs;
          const uint32_t local_row = p.row_off + r_rel;
          uint64_t my_dst_row;
          if constexpr (kLocalIdx) {
            const uint32_t my_idx_u32 =
                static_cast<uint32_t>(static_cast<const IdxT*>(p.local_idx_ptr)[local_row]);
            my_dst_row = static_cast<uint64_t>(my_idx_u32);
            if (col_pack == 0u || u == q_u0) {
              const uint64_t idx_u32_off = (stage_dst_base + data_n) * 4ull + r_rel;
              if constexpr (kUseMulticast) {
                st_multimem_relaxed_sys_u32(
                    reinterpret_cast<uint32_t*>(p.mc_base) + idx_u32_off, my_idx_u32);
              } else {
                for (int s = 1; s < kWorldSize; ++s) {
                  st_relaxed_sys_u32(
                      reinterpret_cast<uint32_t*>(
                          select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                          idx_u32_off,
                      my_idx_u32);
                }
              }
            }
          } else {
            my_dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
                p.dst_idx_ptr)[static_cast<uint64_t>(p.rank) * p.num_rows + local_row]);
          }
          st_cs_u32x4(p.out_q + my_dst_row * p.q_packs + col_pack, local_v);
        } else {
          st_cs_u32x4(
              p.out_q + (static_cast<uint64_t>(p.rank) * p.num_rows + p.row_off) * p.q_packs + u,
              local_v);
        }
      }
    }
  }

  // 1B. Send SF + Own-Shard SF (disjoint warps/CTAs, 1 pack/thread for coalesced SWIZZLE_32_4_4).
  if (sf_u0 < sf_u1) {
    const bool in_sf_al16 = (p.in_sf_aligned16 != 0u);
    const bool out_sf_al16 = (p.out_sf_aligned16 != 0u);
    for (uint32_t sfi = sf_u0; sfi < sf_u1; sfi += sf_step) {
      uint32_t r_rel, col_pack;
      if (p.swizzled != 0u) {
        col_pack = fast_div_u32(sfi, p.div_chunk_rows);
        r_rel = sfi - col_pack * p.chunk_rows;
      } else {
        r_rel = fast_div_u32(sfi, p.div_sf_row_packs);
        col_pack = sfi - r_rel * p.sf_row_packs;
      }
      const uint32_t local_row = p.row_off + r_rel;
      const uint4 local_v = load_sf_pack_16(
          p.in_sf + static_cast<uint64_t>(local_row) * p.G, col_pack * 16u, p.G, in_sf_al16);
      const uint4 send_v = encode_pack(local_v);
      const uint64_t dst_off = stage_dst_base + q_n + sfi;
      if constexpr (kUseMulticast) {
        st_multimem_relaxed_sys_u32x4(reinterpret_cast<uint4*>(p.mc_base) + dst_off, send_v);
      } else {
        for (int s = 1; s < kWorldSize; ++s) {
          st_relaxed_sys_u32x4(
              reinterpret_cast<uint4*>(
                  select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                  dst_off,
              send_v);
        }
      }
      uint64_t dst_row;
      if constexpr (kLocalIdx) {
        const uint32_t my_idx_u32 =
            static_cast<uint32_t>(static_cast<const IdxT*>(p.local_idx_ptr)[local_row]);
        dst_row = static_cast<uint64_t>(my_idx_u32);
        if (col_pack == 0u || sfi == sf_u0 ||
            (p.swizzled != 0u && (sfi - sf_lo) < p.chunk_rows)) {
          const uint64_t idx_u32_off = (stage_dst_base + data_n) * 4ull + r_rel;
          if constexpr (kUseMulticast) {
            st_multimem_relaxed_sys_u32(
                reinterpret_cast<uint32_t*>(p.mc_base) + idx_u32_off, my_idx_u32);
          } else {
            for (int s = 1; s < kWorldSize; ++s) {
              st_relaxed_sys_u32(
                  reinterpret_cast<uint32_t*>(
                      select_peer_ptr<kWorldSize>(p, static_cast<uint32_t>(s))) +
                      idx_u32_off,
                  my_idx_u32);
            }
          }
        }
      } else if constexpr (kHasScatter) {
        dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
            p.dst_idx_ptr)[static_cast<uint64_t>(p.rank) * p.num_rows + local_row]);
      } else {
        dst_row = static_cast<uint64_t>(p.rank) * p.num_rows + local_row;
      }
      store_sf_pack_16(
          p.out_sf, dst_row, col_pack, local_v, p.G, p.n_col_blocks, p.swizzled, out_sf_al16);
    }
  }

  // Clear previous dirty stage; `epochs[0..6]` is committed lock-free by the last CTA at exit.
  {
    const uint32_t cur_stage = p.epochs[0];
    const uint32_t dirty_stage = (cur_stage == 0u) ? 2u : (cur_stage - 1u);
    const uint32_t dirty_packs = p.epochs[2u + dirty_stage];
    if (dirty_packs > 0u) {
      clear_stage_sentinel_contig<kThreads>(
          local_base + static_cast<uint64_t>(dirty_stage) * p.stage_packs,
          dirty_packs, blockIdx.x, tid, gridDim.x);
    }
  }
  if (p.zero_pad_rows != 0u) {
    zero_swz_pad_rows(
        p.out_sf, p.m_total, p.padded_m, p.n_col_blocks, p.div_n_col_blocks, gtid, gstride);
  }

  // For single-pass fused local scatter (`kLocalIdx`), cache this CTA's Q row span in SMEM.
  constexpr uint32_t kSmemIdxCols = kLocalIdx ? 16u : 1u;
  __shared__ uint32_t s_idx[kWorldSize][kSmemIdxCols];
  bool use_smem_idx = false;
  uint32_t cta_r0 = 0u;
  uint32_t n_cta_rows = 0u;
  if constexpr (kLocalIdx) {
    if (total_units <= gstride) {
      const uint32_t cta_u0 = blockIdx.x * kThreads;
      const uint32_t cta_u1_raw = cta_u0 + kThreads - 1u;
      const uint32_t cta_u1 = (cta_u1_raw < q_units) ? cta_u1_raw : (q_units - 1u);
      if (cta_u0 < q_units && cta_u1_raw < q_units) {
        const uint32_t r0 = kAligned32 ? fast_div_u32(cta_u0, p.div_q_pair_cols)
                                       : fast_div_u32(cta_u0, p.div_q_packs);
        const uint32_t r1 = kAligned32 ? fast_div_u32(cta_u1, p.div_q_pair_cols)
                                       : fast_div_u32(cta_u1, p.div_q_packs);
        n_cta_rows = r1 - r0 + 1u;
        if (n_cta_rows <= kSmemIdxCols) {
          use_smem_idx = true;
          cta_r0 = r0;
          if (tid < static_cast<uint32_t>(kWorldSize - 1) * kSmemIdxCols) {
            const uint32_t s = 1u + (tid >> 4);
            const uint32_t dr = tid & 15u;
            if (dr < n_cta_rows) {
              const uint32_t src =
                  static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, static_cast<int>(s)));
              const uint32_t* const src_idx_u32 = reinterpret_cast<const uint32_t*>(
                  cur_local + static_cast<uint64_t>(src) * shard_n + data_n);
              uint32_t dst_u32 = ld_volatile_u32(src_idx_u32 + r0 + dr);
              while (dst_u32 == kSentinelU32) {
                dst_u32 = ld_volatile_u32(src_idx_u32 + r0 + dr);
              }
              s_idx[src][dr] = dst_u32;
            }
          }
          __syncthreads();
        }
      }
    }
  }

  constexpr uint32_t kInitPending = (1u << kWorldSize) - 2u;  // bits 1..W-1 (compile-time mask)

  // 2A. Ready-First Q Poll + Writeback (tight standalone scope -> zero spills at T=1024!).
  {
    const uint64_t out_rk_stride = static_cast<uint64_t>(p.num_rows) * p.q_packs;
    const uint64_t out_row_off = static_cast<uint64_t>(p.row_off) * p.q_packs;
    for (uint32_t u = q_u0; u < q_u1; u += q_step) {
      if constexpr (kAligned32) {
        const uint32_t p0 = u << 1;
        uint32_t r_rel = 0u, col_pack = 0u;
        if constexpr (kHasScatter) {
          r_rel = fast_div_u32(u, p.div_q_pair_cols);
          col_pack = (u - r_rel * p.q_pair_cols) << 1;
        }
        const uint32_t local_row = p.row_off + r_rel;
        uint4* const cur_p0 = cur_local + p0;
        uint4* const out_p0 = p.out_q + out_row_off + p0;
        uint32_t pending = kInitPending;
        while (pending != 0u) {
#pragma unroll
          for (int s = 1; s < kWorldSize; ++s) {
            const uint32_t bit = 1u << s;
            if (pending & bit) {
              const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
              uint4 ra, rb;
              ld_rlx_sys_l1na_u32x8(cur_p0 + static_cast<uint64_t>(src) * shard_n, ra, rb);
              if (!is_dirty_pair(ra, rb)) {
                if constexpr (kLocalIdx) {
                  uint32_t dst_u32;
                  if (use_smem_idx) {
                    dst_u32 = s_idx[src][r_rel - cta_r0];
                  } else {
                    const uint32_t* const src_idx_u32 = reinterpret_cast<const uint32_t*>(
                        cur_local + static_cast<uint64_t>(src) * shard_n + data_n);
                    dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                    while (dst_u32 == kSentinelU32) {
                      dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                    }
                  }
                  st_cs_u32x8(
                      p.out_q + static_cast<uint64_t>(dst_u32) * p.q_packs + col_pack,
                      decode_pack(ra),
                      decode_pack(rb));
                } else if constexpr (kHasScatter) {
                  const uint64_t dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
                      p.dst_idx_ptr)[static_cast<uint64_t>(src) * p.num_rows + local_row]);
                  st_cs_u32x8(
                      p.out_q + dst_row * p.q_packs + col_pack, decode_pack(ra), decode_pack(rb));
                } else {
                  st_cs_u32x8(
                      out_p0 + static_cast<uint64_t>(src) * out_rk_stride,
                      decode_pack(ra),
                      decode_pack(rb));
                }
                pending ^= bit;
              }
            }
          }
        }
      } else {
        uint32_t r_rel = 0u, col_pack = 0u;
        if constexpr (kHasScatter) {
          r_rel = fast_div_u32(u, p.div_q_packs);
          col_pack = u - r_rel * p.q_packs;
        }
        const uint32_t local_row = p.row_off + r_rel;
        uint32_t pending = kInitPending;
        while (pending != 0u) {
#pragma unroll
          for (int s = 1; s < kWorldSize; ++s) {
            const uint32_t bit = 1u << s;
            if (pending & bit) {
              const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
              const uint4 raw_v =
                  ld_volatile_u32x4(cur_local + static_cast<uint64_t>(src) * shard_n + u);
              if (!is_dirty_pack(raw_v)) {
                const uint4 v = decode_pack(raw_v);
                if constexpr (kLocalIdx) {
                  uint32_t dst_u32;
                  if (use_smem_idx) {
                    dst_u32 = s_idx[src][r_rel - cta_r0];
                  } else {
                    const uint32_t* const src_idx_u32 = reinterpret_cast<const uint32_t*>(
                        cur_local + static_cast<uint64_t>(src) * shard_n + data_n);
                    dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                    while (dst_u32 == kSentinelU32) {
                      dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                    }
                  }
                  st_cs_u32x4(p.out_q + static_cast<uint64_t>(dst_u32) * p.q_packs + col_pack, v);
                } else if constexpr (kHasScatter) {
                  const uint64_t dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
                      p.dst_idx_ptr)[static_cast<uint64_t>(src) * p.num_rows + local_row]);
                  st_cs_u32x4(p.out_q + dst_row * p.q_packs + col_pack, v);
                } else {
                  st_cs_u32x4(
                      p.out_q +
                          (static_cast<uint64_t>(src) * p.num_rows + p.row_off) * p.q_packs + u,
                      v);
                }
                pending ^= bit;
              }
            }
          }
        }
      }
    }
  }

  // 2B. Ready-First SF Poll + Writeback (separate scope, coalesced SWIZZLE_32_4_4).
  if (sf_u0 < sf_u1) {
    const bool out_sf_al16 = (p.out_sf_aligned16 != 0u);
    for (uint32_t sfi = sf_u0; sfi < sf_u1; sfi += sf_step) {
      uint32_t r_rel, col_pack;
      if (p.swizzled != 0u) {
        col_pack = fast_div_u32(sfi, p.div_chunk_rows);
        r_rel = sfi - col_pack * p.chunk_rows;
      } else {
        r_rel = fast_div_u32(sfi, p.div_sf_row_packs);
        col_pack = sfi - r_rel * p.sf_row_packs;
      }
      const uint32_t local_row = p.row_off + r_rel;
      const uint32_t pack_idx = q_n + sfi;
      uint32_t pending = kInitPending;
      while (pending != 0u) {
#pragma unroll kPollUnroll
        for (int s = 1; s < kWorldSize; ++s) {
          const uint32_t bit = 1u << s;
          if (pending & bit) {
            const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
            const uint4 raw_v =
                ld_rlx_sys_l1na_u32x4(cur_local + static_cast<uint64_t>(src) * shard_n + pack_idx);
            if (!is_dirty_pack(raw_v)) {
              const uint4 v = decode_pack(raw_v);
              uint64_t dst_row;
              if constexpr (kLocalIdx) {
                uint32_t dst_u32;
                if (use_smem_idx && r_rel >= cta_r0 && r_rel < cta_r0 + n_cta_rows) {
                  dst_u32 = s_idx[src][r_rel - cta_r0];
                } else {
                  const uint32_t* const src_idx_u32 = reinterpret_cast<const uint32_t*>(
                      cur_local + static_cast<uint64_t>(src) * shard_n + data_n);
                  dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                  while (dst_u32 == kSentinelU32) {
                    dst_u32 = ld_volatile_u32(src_idx_u32 + r_rel);
                  }
                }
                dst_row = static_cast<uint64_t>(dst_u32);
              } else if constexpr (kHasScatter) {
                dst_row = static_cast<uint64_t>(static_cast<const IdxT*>(
                    p.dst_idx_ptr)[static_cast<uint64_t>(src) * p.num_rows + local_row]);
              } else {
                dst_row = static_cast<uint64_t>(src) * p.num_rows + local_row;
              }
              store_sf_pack_16(
                  p.out_sf, dst_row, col_pack, v, p.G, p.n_col_blocks, p.swizzled, out_sf_al16);
              pending ^= bit;
            }
          }
        }
      }
    }
  }

  finish_direct_epoch_reload(p, shard_n * static_cast<uint32_t>(kWorldSize));
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// Shared TMA, L2-Copy, Scatter & Scale Writeback Helpers for Large AG
// ---------------------------------------------------------------------------

template <uint32_t kThreads>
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

template <typename IdxT, uint32_t kThreads>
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
  constexpr uint32_t kNumWarps = kThreads / 32u;
  const uint32_t wid = ctid >> 5;
  const uint32_t lane = ctid & 31u;
  if (aligned32) {
    const uint32_t row_v8 = row_packs >> 1;
    for (uint32_t r = wid; r < tr_cnt; r += kNumWarps) {
      const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
      const uint4* const sp = src_base + static_cast<uint64_t>(r) * row_packs;
      uint4* const dp = out_ptr + dst_row * row_packs;
      uint32_t j = lane;
      for (; j + 96u < row_v8; j += 128u) {
        uint4 a0, b0, a1, b1, a2, b2, a3, b3;
        ld_l2_u32x8(sp + j * 2u, a0, b0);
        ld_l2_u32x8(sp + (j + 32u) * 2u, a1, b1);
        ld_l2_u32x8(sp + (j + 64u) * 2u, a2, b2);
        ld_l2_u32x8(sp + (j + 96u) * 2u, a3, b3);
        st_cs_u32x8(dp + j * 2u, a0, b0);
        st_cs_u32x8(dp + (j + 32u) * 2u, a1, b1);
        st_cs_u32x8(dp + (j + 64u) * 2u, a2, b2);
        st_cs_u32x8(dp + (j + 96u) * 2u, a3, b3);
      }
      for (; j < row_v8; j += 32u) {
        uint4 a0, b0;
        ld_l2_u32x8(sp + j * 2u, a0, b0);
        st_cs_u32x8(dp + j * 2u, a0, b0);
      }
    }
  } else {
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

template <uint32_t kChunkBytes, bool kWaitStart, bool kWaitEnd, bool kEvictFirst>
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
  if constexpr (kWaitStart) {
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

// Double-buffered cross-row TMA scatter when row_bytes <= kChunkBytes (e.g. K=7168 <= 16384):
// overlaps row `r + kStep`'s TMA L2->SMEM load with row `r`'s mbarrier wait and SMEM->HBM store!
template <typename IdxT, uint32_t kStep>
__device__ __forceinline__ void tma_scatter_rows_pipe(
    const char* sp_q,
    char* out_q,
    const IdxT* ridx,
    uint32_t r_start,
    uint32_t w_cnt,
    uint32_t row_bytes,
    uint32_t s0,
    uint32_t s1,
    uint32_t m0,
    uint32_t m1,
    uint32_t& ph0,
    uint32_t& ph1,
    uint32_t& stg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (r_start >= w_cnt) return;
  const uint64_t rb64 = static_cast<uint64_t>(row_bytes);
  asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
  {
    const uint32_t m_cur = stg ? m1 : m0;
    const uint32_t s_cur = stg ? s1 : s0;
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(m_cur), "r"(row_bytes)
                 : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;"
        :
        : "r"(s_cur), "l"(sp_q + static_cast<uint64_t>(r_start) * rb64), "r"(row_bytes),
          "r"(m_cur), "l"(kTmaL2EvictFirst)
        : "memory");
  }
  for (uint32_t r = r_start; r < w_cnt; r += kStep) {
    const uint32_t nr = r + kStep;
    const uint32_t nxt = stg ^ 1u;
    if (nr < w_cnt) {
      const uint32_t nm = nxt ? m1 : m0;
      const uint32_t ns = nxt ? s1 : s0;
      asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                   :
                   : "r"(nm), "r"(row_bytes)
                   : "memory");
      asm volatile(
          "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
          "[%0], [%1], %2, [%3], %4;"
          :
          : "r"(ns), "l"(sp_q + static_cast<uint64_t>(nr) * rb64), "r"(row_bytes),
            "r"(nm), "l"(kTmaL2EvictFirst)
          : "memory");
    }
    const uint64_t dst_row = static_cast<uint64_t>(ridx[r]);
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
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;"
        :
        : "l"(out_q + dst_row * rb64), "r"(cs), "r"(row_bytes), "l"(kTmaL2EvictFirst)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    stg = nxt;
  }
#else
  (void)sp_q; (void)out_q; (void)ridx; (void)r_start; (void)w_cnt; (void)row_bytes;
  (void)s0; (void)s1; (void)m0; (void)m1; (void)ph0; (void)ph1; (void)stg;
  asm volatile("trap;");
#endif
}

// Warp-cooperative staging for arbitrary unaligned / non-16B-multiple x_sf into remote 16B-aligned
// slot via TMA (avoids __threadfence_system(); fast path skips this completely when G%16==0).
template <uint32_t kChunkBytes>
__device__ __forceinline__ void warp_stage_sf_tma_push(
    const uint8_t* src_sf,
    char* dst_sf,
    uint64_t n_bytes,
    char* smem_buf,
    uint32_t smem_u32,
    uint32_t lane) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (lane == 0u) {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  __syncwarp();
  for (uint64_t off = 0ull; off < n_bytes; off += kChunkBytes) {
    const uint32_t cur = static_cast<uint32_t>(
        (n_bytes - off) < kChunkBytes ? (n_bytes - off) : static_cast<uint64_t>(kChunkBytes));
    for (uint32_t i = lane; i < cur; i += 32u) {
      smem_buf[i] = static_cast<char>(src_sf[off + i]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0u) {
      const uint32_t aligned_cur = (cur + 15u) & ~15u;
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                   :
                   : "l"(dst_sf + off), "r"(smem_u32), "r"(aligned_cur)
                   : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    __syncwarp();
  }
  if (lane == 0u) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
#else
  (void)src_sf; (void)dst_sf; (void)n_bytes; (void)smem_buf; (void)smem_u32; (void)lane;
  asm volatile("trap;");
#endif
}

// Writes `n_rows` contiguous linear scale rows from `sp_sf [n_rows, G]` into `out_sf`
// (either Blackwell SWIZZLE_32_4_4 or linear), supporting both contiguous and scattered dst rows.
template <typename IdxT, uint32_t kThreads>
__device__ __forceinline__ void write_sf_rows(
    const uint8_t* __restrict__ sp_sf,
    uint8_t* __restrict__ out_sf,
    const IdxT* __restrict__ row_idx,  // nullptr when !kHasScatter
    uint64_t base_dst_row,             // used when !kHasScatter
    uint32_t n_rows,
    uint32_t G,
    uint32_t n_col_blocks,
    const FastDivU32& div_n_col_blocks,
    uint32_t swizzled,
    uint32_t ctid) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  if (n_rows == 0u) return;

  if (swizzled != 0u) {
    uint32_t* const out_u32 = reinterpret_cast<uint32_t*>(out_sf);
    const bool g_mult4_al =
        ((G & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(sp_sf) & 3u) == 0u);
    constexpr uint32_t kNumWarps = kThreads / 32u;
    const uint32_t wid = ctid >> 5;
    const uint32_t lane = ctid & 31u;
    if (n_col_blocks >= kNumWarps) {
      // Coalesced SWIZZLE_32_4_4 writeback for BOTH contiguous and Zigzag scatter:
      // precompute `row_base` once per row-chunk lane, then sweep `gb` across warps with 1 ADD/iter.
      for (uint32_t r = lane; r < n_rows; r += 32u) {
        uint64_t dst_row;
        if constexpr (kHasScatter) {
          dst_row = static_cast<uint64_t>(row_idx[r]);
        } else {
          dst_row = base_dst_row + r;
        }
        const uint64_t row_base =
            ((dst_row >> 7) * static_cast<uint64_t>(n_col_blocks)) * 128ull +
            ((dst_row & 31ull) << 2) + ((dst_row >> 5) & 3ull);
        const uint8_t* const src_row = sp_sf + static_cast<uint64_t>(r) * G;
        if (g_mult4_al) {
          const uint32_t* const src_u32 = reinterpret_cast<const uint32_t*>(src_row);
          for (uint32_t gb = wid; gb < n_col_blocks; gb += kNumWarps) {
            out_u32[row_base + static_cast<uint64_t>(gb) * 128ull] = src_u32[gb];
          }
        } else {
          for (uint32_t gb = wid; gb < n_col_blocks; gb += kNumWarps) {
            out_u32[row_base + static_cast<uint64_t>(gb) * 128ull] =
                load_u32_tail_zero(src_row, gb * 4u, G);
          }
        }
      }
    } else {
      const uint32_t total_u32 = n_rows * n_col_blocks;
      for (uint32_t idx = ctid; idx < total_u32; idx += kThreads) {
        const uint32_t r = fast_div_u32(idx, div_n_col_blocks);
        const uint32_t gb = idx - r * n_col_blocks;
        uint64_t dst_row;
        if constexpr (kHasScatter) {
          dst_row = static_cast<uint64_t>(row_idx[r]);
        } else {
          dst_row = base_dst_row + r;
        }
        const uint8_t* const src_row = sp_sf + static_cast<uint64_t>(r) * G;
        const uint32_t val =
            g_mult4_al ? reinterpret_cast<const uint32_t*>(src_row)[gb]
                       : load_u32_tail_zero(src_row, gb * 4u, G);
        out_u32[swz_u32_off(dst_row, gb, n_col_blocks)] = val;
      }
    }
  } else {
    if constexpr (!kHasScatter) {
      uint8_t* const dst_ptr = out_sf + base_dst_row * static_cast<uint64_t>(G);
      const uint64_t total_b = static_cast<uint64_t>(n_rows) * G;
      if ((total_b & 15ull) == 0ull &&
          ((reinterpret_cast<uintptr_t>(sp_sf) | reinterpret_cast<uintptr_t>(dst_ptr)) & 15u) ==
              0u) {
        copy_packs_l2_to_out<kThreads>(
            reinterpret_cast<const uint4*>(sp_sf),
            reinterpret_cast<uint4*>(dst_ptr),
            total_b >> 4,
            ctid);
      } else {
        for (uint64_t i = ctid; i < total_b; i += kThreads) {
          dst_ptr[i] = sp_sf[i];
        }
      }
    } else {
      if ((G & 15u) == 0u &&
          ((reinterpret_cast<uintptr_t>(sp_sf) | reinterpret_cast<uintptr_t>(out_sf)) & 15u) ==
              0u) {
        scatter_rows_l2_to_out_ptr<IdxT, kThreads>(
            reinterpret_cast<const uint4*>(sp_sf),
            reinterpret_cast<uint4*>(out_sf),
            row_idx,
            n_rows,
            G >> 4,
            ctid);
      } else {
        constexpr uint32_t kNumWarps = kThreads / 32u;
        const uint32_t wid = ctid >> 5;
        const uint32_t lane = ctid & 31u;
        for (uint32_t r = wid; r < n_rows; r += kNumWarps) {
          const uint64_t dst_row = static_cast<uint64_t>(row_idx[r]);
          const uint8_t* const sp = sp_sf + static_cast<uint64_t>(r) * G;
          uint8_t* const dp = out_sf + dst_row * static_cast<uint64_t>(G);
          for (uint32_t i = lane; i < G; i += 32u) {
            dp[i] = sp[i];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Path A: 1-Pass Direct Symmetric Output Hardware Multicast MXFP8 AllGather
// (`out_q_mc_ptr != 0`, `out_sf_mc_ptr != 0`, supports `num_stages` in {2, 3})
// ---------------------------------------------------------------------------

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

// Writes one complete 512B SWIZZLE_32_4_4 tile `(rb_dst, gb)` from 128 consecutive local rows
// `[r_local_base .. r_local_base + 127]` using 16 lanes x 256-bit `STG.E.NA.EFL2.256` stores!
__device__ __forceinline__ void mc_write_swz_tile_128(
    const uint8_t* __restrict__ in_sf,
    uint32_t* __restrict__ mc_sf_u32,
    uint32_t r_local_base,
    uint64_t rb_dst,
    uint32_t gb,
    uint32_t G,
    uint32_t n_col_blocks,
    bool g_mult4_al,
    bool sf_mc_al32,
    uint32_t lane) {
  if (lane >= 16u) return;
  const uint32_t r0 = r_local_base + lane * 2u;
  const uint32_t r1 = r0 + 1u;
  uint4 a, b;
  if (g_mult4_al) {
    const uint32_t* const sf_u32 = reinterpret_cast<const uint32_t*>(in_sf);
    const uint64_t g_u32 = static_cast<uint64_t>(G >> 2);
    a.x = sf_u32[static_cast<uint64_t>(r0) * g_u32 + gb];
    a.y = sf_u32[static_cast<uint64_t>(r0 + 32u) * g_u32 + gb];
    a.z = sf_u32[static_cast<uint64_t>(r0 + 64u) * g_u32 + gb];
    a.w = sf_u32[static_cast<uint64_t>(r0 + 96u) * g_u32 + gb];
    b.x = sf_u32[static_cast<uint64_t>(r1) * g_u32 + gb];
    b.y = sf_u32[static_cast<uint64_t>(r1 + 32u) * g_u32 + gb];
    b.z = sf_u32[static_cast<uint64_t>(r1 + 64u) * g_u32 + gb];
    b.w = sf_u32[static_cast<uint64_t>(r1 + 96u) * g_u32 + gb];
  } else {
    const uint32_t byte_off = gb * 4u;
    const uint64_t g64 = static_cast<uint64_t>(G);
    a.x = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r0) * g64, byte_off, G);
    a.y = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r0 + 32u) * g64, byte_off, G);
    a.z = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r0 + 64u) * g64, byte_off, G);
    a.w = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r0 + 96u) * g64, byte_off, G);
    b.x = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r1) * g64, byte_off, G);
    b.y = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r1 + 32u) * g64, byte_off, G);
    b.z = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r1 + 64u) * g64, byte_off, G);
    b.w = load_u32_tail_zero(in_sf + static_cast<uint64_t>(r1 + 96u) * g64, byte_off, G);
  }
  uint4* const dst_v4 = reinterpret_cast<uint4*>(
      mc_sf_u32 + (rb_dst * static_cast<uint64_t>(n_col_blocks) + gb) * 128ull +
      static_cast<uint64_t>(lane) * 8ull);
  if (sf_mc_al32) {
    st_mc_l1na_u32x8(dst_v4, a, b);
  } else {
    st_mc_l1na_u32x4(dst_v4, a);
    st_mc_l1na_u32x4(dst_v4 + 1, b);
  }
}

template <uint32_t kThreads>
__device__ __forceinline__ void mc_stream_sf_row_linear(
    const uint8_t* __restrict__ src_row,
    uint8_t* __restrict__ dst_row,
    uint32_t G,
    bool g_mult16_al,
    bool g_mult4_al,
    uint32_t tid) {
  if (g_mult16_al) {
    mc_stream_packs<kThreads>(
        reinterpret_cast<const uint4*>(src_row),
        reinterpret_cast<uint4*>(dst_row),
        static_cast<uint64_t>(G >> 4),
        tid);
  } else if (g_mult4_al) {
    const uint32_t n_u32 = G >> 2;
    const uint32_t* const s32 = reinterpret_cast<const uint32_t*>(src_row);
    uint32_t* const d32 = reinterpret_cast<uint32_t*>(dst_row);
    for (uint32_t i = tid; i < n_u32; i += kThreads) {
      st_mc_l1na_u32(d32 + i, s32[i]);
    }
  } else {
    for (uint32_t i = tid; i < G; i += kThreads) {
      st_mc_l1na_u8(dst_row + i, src_row[i]);
    }
  }
}

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kDirectMcThreads, 1)
lamport_ag_mxfp8_direct_mc_kernel(Mxfp8AgParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kNumWarps = kDirectMcThreads / 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gw = blockIdx.x * kNumWarps + wid;
  const uint32_t total_warps = gridDim.x * kNumWarps;
  const uint32_t gtid = blockIdx.x * kDirectMcThreads + tid;
  const uint32_t gstride = gridDim.x * kDirectMcThreads;
  const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;

  pdl_wait();

  uint4* const mc_out_q = reinterpret_cast<uint4*>(p.out_q_mc_ptr);
  const bool g_mult16_al =
      ((p.G & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(p.in_sf) & 15u) == 0u);
  const bool g_mult4_al =
      ((p.G & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(p.in_sf) & 3u) == 0u);

  // 1. Broadcast `x_q` (and linear scattered `x_sf` in the same row loop) via 256-bit EFL2 MC.
  if constexpr (kHasScatter) {
    const uint32_t q = p.num_rows / gridDim.x;
    const uint32_t rem = p.num_rows - q * gridDim.x;
    const uint32_t r_beg = blockIdx.x * q + (blockIdx.x < rem ? blockIdx.x : rem);
    const uint32_t r_cnt = q + (blockIdx.x < rem ? 1u : 0u);
    const IdxT* const idx_ptr = static_cast<const IdxT*>(p.dst_idx_ptr);
    const uint64_t qp = p.q_packs;
    uint8_t* const mc_sf_u8 = reinterpret_cast<uint8_t*>(p.out_sf_mc_ptr);

    if (r_cnt >= kNumWarps) {
      for (uint32_t i = wid; i < r_cnt; i += kNumWarps) {
        const uint32_t r = r_beg + i;
        const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
        mc_stream_packs<32u>(
            p.in_q + static_cast<uint64_t>(r) * qp, mc_out_q + dst_row * qp, qp, lane);
        if (p.swizzled == 0u) {
          mc_stream_sf_row_linear<32u>(
              p.in_sf + static_cast<uint64_t>(r) * p.G,
              mc_sf_u8 + dst_row * p.G,
              p.G,
              g_mult16_al,
              g_mult4_al,
              lane);
        }
      }
    } else {
      for (uint32_t i = 0u; i < r_cnt; ++i) {
        const uint32_t r = r_beg + i;
        const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
        mc_stream_packs<kDirectMcThreads>(
            p.in_q + static_cast<uint64_t>(r) * qp, mc_out_q + dst_row * qp, qp, tid);
        if (p.swizzled == 0u) {
          mc_stream_sf_row_linear<kDirectMcThreads>(
              p.in_sf + static_cast<uint64_t>(r) * p.G,
              mc_sf_u8 + dst_row * p.G,
              p.G,
              g_mult16_al,
              g_mult4_al,
              tid);
        }
      }
    }
  } else {
    const uint64_t total_q_packs = static_cast<uint64_t>(p.num_rows) * p.q_packs;
    const uint64_t sectors = (total_q_packs + 31ull) >> 5;
    const uint64_t q = sectors / gridDim.x;
    const uint64_t rem = sectors - q * gridDim.x;
    const uint64_t s_beg = static_cast<uint64_t>(blockIdx.x) * q +
                           (blockIdx.x < rem ? static_cast<uint64_t>(blockIdx.x) : rem);
    const uint64_t s_end = s_beg + q + (blockIdx.x < rem ? 1ull : 0ull);
    const uint64_t beg = (s_beg << 5) < total_q_packs ? (s_beg << 5) : total_q_packs;
    const uint64_t end = (s_end << 5) < total_q_packs ? (s_end << 5) : total_q_packs;
    mc_stream_packs<kDirectMcThreads>(
        p.in_q + beg,
        mc_out_q + static_cast<uint64_t>(p.rank) * total_q_packs + beg,
        end - beg,
        tid);
  }

  // 2. Broadcast `x_sf` (SWIZZLE_32_4_4 with 256-bit 128-row tiles, or linear contiguous) +
  //    rank-0 multicast padding row zeroing.
  if (p.swizzled != 0u) {
    uint32_t* const mc_sf_u32 = reinterpret_cast<uint32_t*>(p.out_sf_mc_ptr);
    const bool sf_mc_al32 = ((p.out_sf_mc_ptr & 31ull) == 0ull);
    const uint32_t n_cb = p.n_col_blocks;

    auto write_partial_range = [&](uint32_t r_loc_beg, uint32_t cnt, uint64_t r_glob_start) {
      if (cnt == 0u) return;
      const uint32_t total_u32 = cnt * n_cb;
      for (uint32_t idx = gtid; idx < total_u32; idx += gstride) {
        const uint32_t dr = fast_div_u32(idx, p.div_n_col_blocks);
        const uint32_t gb = idx - dr * n_cb;
        const uint32_t r_loc = r_loc_beg + dr;
        const uint8_t* const src_row = p.in_sf + static_cast<uint64_t>(r_loc) * p.G;
        const uint32_t val = g_mult4_al ? reinterpret_cast<const uint32_t*>(src_row)[gb]
                                        : load_u32_tail_zero(src_row, gb * 4u, p.G);
        st_mc_l1na_u32(mc_sf_u32 + swz_u32_off(r_glob_start + dr, gb, n_cb), val);
      }
    };

    if constexpr (!kHasScatter) {
      const uint64_t r_glob_beg = static_cast<uint64_t>(p.rank) * p.num_rows;
      const uint64_t r_glob_end = r_glob_beg + p.num_rows;
      const uint64_t rb_first = (r_glob_beg + 127ull) >> 7;
      const uint64_t rb_last = r_glob_end >> 7;

      if (rb_last > rb_first) {
        const uint32_t n_full = static_cast<uint32_t>(rb_last - rb_first);
        const uint32_t total_tiles = n_full * n_cb;
        for (uint32_t idx = gw; idx < total_tiles; idx += total_warps) {
          const uint32_t t_idx = fast_div_u32(idx, p.div_n_col_blocks);
          const uint32_t gb = idx - t_idx * n_cb;
          const uint64_t rb = rb_first + t_idx;
          const uint32_t r_loc = static_cast<uint32_t>((rb << 7) - r_glob_beg);
          mc_write_swz_tile_128(
              p.in_sf, mc_sf_u32, r_loc, rb, gb, p.G, n_cb, g_mult4_al, sf_mc_al32, lane);
        }
        const uint32_t lead_cnt = static_cast<uint32_t>((rb_first << 7) - r_glob_beg);
        const uint32_t trail_cnt = static_cast<uint32_t>(r_glob_end - (rb_last << 7));
        write_partial_range(0u, lead_cnt, r_glob_beg);
        write_partial_range(static_cast<uint32_t>((rb_last << 7) - r_glob_beg), trail_cnt, rb_last << 7);
      } else {
        write_partial_range(0u, p.num_rows, r_glob_beg);
      }
    } else {
      const IdxT* const idx_ptr = static_cast<const IdxT*>(p.dst_idx_ptr);
      const uint32_t n_chunks = p.num_rows >> 7;
      if (n_chunks > 0u) {
        const uint32_t total_blocks = n_chunks * n_cb;
        for (uint32_t idx = gw; idx < total_blocks; idx += total_warps) {
          const uint32_t c = fast_div_u32(idx, p.div_n_col_blocks);
          const uint32_t gb = idx - c * n_cb;
          const uint32_t r0 = c << 7;
          const uint64_t d0 = static_cast<uint64_t>(idx_ptr[r0]);
          bool is_contig_128 = ((d0 & 127ull) == 0ull);
          if (is_contig_128) {
            const bool ok = (static_cast<uint64_t>(idx_ptr[r0 + lane]) == d0 + lane) &&
                            (static_cast<uint64_t>(idx_ptr[r0 + 32u + lane]) == d0 + 32u + lane) &&
                            (static_cast<uint64_t>(idx_ptr[r0 + 64u + lane]) == d0 + 64u + lane) &&
                            (static_cast<uint64_t>(idx_ptr[r0 + 96u + lane]) == d0 + 96u + lane);
            is_contig_128 = (__all_sync(0xFFFFFFFFu, ok) != 0);
          }
          if (is_contig_128) {
            mc_write_swz_tile_128(
                p.in_sf, mc_sf_u32, r0, d0 >> 7, gb, p.G, n_cb, g_mult4_al, sf_mc_al32, lane);
          } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
              const uint32_t r = r0 + j * 32u + lane;
              const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
              const uint8_t* const src_row = p.in_sf + static_cast<uint64_t>(r) * p.G;
              const uint32_t val = g_mult4_al ? reinterpret_cast<const uint32_t*>(src_row)[gb]
                                              : load_u32_tail_zero(src_row, gb * 4u, p.G);
              st_mc_l1na_u32(mc_sf_u32 + swz_u32_off(dst_row, gb, n_cb), val);
            }
          }
        }
      }
      const uint32_t tail_beg = n_chunks << 7;
      const uint32_t tail_rows = p.num_rows - tail_beg;
      if (tail_rows > 0u) {
        const uint32_t tail_u32 = tail_rows * n_cb;
        for (uint32_t idx = gtid; idx < tail_u32; idx += gstride) {
          const uint32_t dr = fast_div_u32(idx, p.div_n_col_blocks);
          const uint32_t gb = idx - dr * n_cb;
          const uint32_t r = tail_beg + dr;
          const uint64_t dst_row = static_cast<uint64_t>(idx_ptr[r]);
          const uint8_t* const src_row = p.in_sf + static_cast<uint64_t>(r) * p.G;
          const uint32_t val = g_mult4_al ? reinterpret_cast<const uint32_t*>(src_row)[gb]
                                          : load_u32_tail_zero(src_row, gb * 4u, p.G);
          st_mc_l1na_u32(mc_sf_u32 + swz_u32_off(dst_row, gb, n_cb), val);
        }
      }
    }

    // Rank 0 zeroes SWIZZLE_32_4_4 padding rows [W*P, padded_m) across all ranks via multicast.
    if (p.rank == 0u && p.zero_pad_rows != 0u) {
      const uint32_t pad_rows = p.padded_m - p.m_total;
      const uint32_t pad_u32 = pad_rows * n_cb;
      for (uint32_t idx = gtid; idx < pad_u32; idx += gstride) {
        const uint32_t pr = fast_div_u32(idx, p.div_n_col_blocks);
        const uint32_t gb = idx - pr * n_cb;
        st_mc_l1na_u32(
            mc_sf_u32 + swz_u32_off(static_cast<uint64_t>(p.m_total + pr), gb, n_cb), 0u);
      }
    }
  } else if constexpr (!kHasScatter) {
    const uint64_t total_sf_b = static_cast<uint64_t>(p.num_rows) * p.G;
    const uint64_t dst_byte_off = static_cast<uint64_t>(p.rank) * total_sf_b;
    uint8_t* const mc_sf_dst = reinterpret_cast<uint8_t*>(p.out_sf_mc_ptr) + dst_byte_off;
    if ((total_sf_b & 15ull) == 0ull && (dst_byte_off & 15ull) == 0ull &&
        ((reinterpret_cast<uintptr_t>(p.in_sf) & 15u) == 0u)) {
      const uint64_t total_sf_packs = total_sf_b >> 4;
      const uint64_t q = total_sf_packs / gridDim.x;
      const uint64_t rem = total_sf_packs - q * gridDim.x;
      const uint64_t beg = static_cast<uint64_t>(blockIdx.x) * q +
                           (blockIdx.x < rem ? static_cast<uint64_t>(blockIdx.x) : rem);
      const uint64_t cnt = q + (blockIdx.x < rem ? 1ull : 0ull);
      mc_stream_packs<kDirectMcThreads>(
          reinterpret_cast<const uint4*>(p.in_sf) + beg,
          reinterpret_cast<uint4*>(mc_sf_dst) + beg,
          cnt,
          tid);
    } else if ((total_sf_b & 3ull) == 0ull && (dst_byte_off & 3ull) == 0ull &&
               ((reinterpret_cast<uintptr_t>(p.in_sf) & 3u) == 0u)) {
      const uint64_t n_u32 = total_sf_b >> 2;
      const uint32_t* const s32 = reinterpret_cast<const uint32_t*>(p.in_sf);
      uint32_t* const d32 = reinterpret_cast<uint32_t*>(mc_sf_dst);
      for (uint64_t i = gtid; i < n_u32; i += gstride) {
        st_mc_l1na_u32(d32 + i, s32[i]);
      }
    } else {
      for (uint64_t i = gtid; i < total_sf_b; i += gstride) {
        st_mc_l1na_u8(mc_sf_dst + i, p.in_sf[i]);
      }
    }
  }

  // 3. Single fused NVSwitch exit barrier (disjoint from epochs[0..6] & gemm_rs flags) + PDL.
  __syncthreads();
  if (tid == 0u) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    uint32_t* const f_uc = reinterpret_cast<uint32_t*>(p.peer_ptrs[0] + mc_flag_off);
    uint32_t old_done;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old_done)
                 : "l"(f_uc + kMcAgLocalDoneOff)
                 : "memory");
    if (old_done + 1u == gridDim.x) {
      st_relaxed_gpu_u32(f_uc + kMcAgLocalDoneOff, 0u);
      const uint32_t target =
          ld_relaxed_gpu_u32(f_uc + kMcAgExpectedOff) + static_cast<uint32_t>(kWorldSize);
      st_relaxed_gpu_u32(f_uc + kMcAgExpectedOff, target);
      uint32_t* const bar_mc =
          reinterpret_cast<uint32_t*>(p.mc_base + mc_flag_off) + kMcAgBarrierOff;
      multimem_red_rel_sys_add1(bar_mc);
      const uint32_t* const bar_uc = f_uc + kMcAgBarrierOff;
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

// ---------------------------------------------------------------------------
// Large-Payload 1-Hop Latin-Square Pipelined TMA MXFP8 AllGather (mc_base != 0)
// ---------------------------------------------------------------------------

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kMcThreads, 1)
lamport_ag_mxfp8_mc_kernel(Mxfp8AgParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kHops = static_cast<uint32_t>(kWorldSize - 1);
  pdl_wait();

  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;
  const uint64_t cta_base_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_bytes;
  const uint64_t self_base = p.peer_ptrs[0];

  const uint32_t ep = large_enter_sync<kWorldSize, kMcThreads>(p, flag_off);
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t q_div = p.num_rows / gridDim.x;
  const uint32_t q_rem = p.num_rows - q_div * gridDim.x;
  const uint32_t r_beg = blockIdx.x * q_div + (blockIdx.x < q_rem ? blockIdx.x : q_rem);
  const uint32_t r_cnt = q_div + (blockIdx.x < q_rem ? 1u : 0u);

  extern __shared__ __align__(128) char smem[];
  __shared__ uint64_t mbar[kMcTmaWarps * 2u];

  if (r_cnt > 0u) {
    const uint32_t waves = p.waves;
    const uint32_t wave_rows = p.wave_rows;
    const uint32_t total_steps = waves * kHops;
    const uint64_t slot_stride_bytes = p.slot_stride_bytes;
    const uint64_t q_row_bytes = p.K;
    const uint64_t sf_row_bytes = p.G;
    const uint64_t cta_idx_off = cta_base_off + cta_cap_bytes - p.mc_idx_region_bytes;
    const char* const in_q_bytes = reinterpret_cast<const char*>(p.in_q);
    char* const out_q_bytes = reinterpret_cast<char*>(p.out_q);
    const bool sf_tma_fast = (p.in_sf_aligned16 != 0u);

    uint32_t base_seq[kMcSlots];
#pragma unroll
    for (uint32_t s = 0u; s < kMcSlots; ++s) {
      base_seq[s] = *mc_lseq(self_base + flag_off, blockIdx.x, s);
    }

    // Fused local-index exchange into disjoint tail of CTA arena (zero extra launch).
    uint32_t ep_idx = 0u;
    if constexpr (std::is_same_v<IdxT, int32_t>) {
      if (p.local_idx_ptr != nullptr) {
        ep_idx = *mc_idx_seq(self_base + flag_off, blockIdx.x) + 1u;
        for (uint32_t i = tid; i < r_cnt; i += kMcThreads) {
          const uint32_t v = p.local_idx_is_i64
                                 ? static_cast<uint32_t>(
                                       static_cast<const int64_t*>(p.local_idx_ptr)[r_beg + i])
                                 : static_cast<uint32_t>(
                                       static_cast<const int32_t*>(p.local_idx_ptr)[r_beg + i]);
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
      // Warp 0: 1-Hop Latin-Square TMA Producer (pushes planar [Q, SF] per slot + red.async.rel.sys)
      const uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[0]));
      const uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[1]));
      const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const uint32_t s1 = static_cast<uint32_t>(__cvta_generic_to_shared(smem + kMcProdChunk));
      if (lane == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
      }
      uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;
      for (uint32_t k = 0u; k < total_steps; ++k) {
        const uint32_t w = k / kHops;
        const uint32_t w_rel = w * wave_rows;
        const uint32_t w_cnt =
            (w_rel >= r_cnt) ? 0u
                             : ((w_rel + wave_rows > r_cnt) ? (r_cnt - w_rel) : wave_rows);
        const uint32_t slot = k & (kMcSlots - 1u);
        const uint32_t d = delta_fn(k);
        const uint32_t dst_rk =
            static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, static_cast<int>(d)));
        const uint64_t dst_base = select_peer_ptr<kWorldSize>(p, d);

        if (lane == 0u && k >= kMcSlots) {
          const uint32_t need_f =
              select_u32_4(base_seq, slot) + ((k - kMcSlots) / kMcSlots) + 1u;
          const uint32_t* const ff = mc_fflag(self_base + flag_off, blockIdx.x, dst_rk, slot);
          while (static_cast<int32_t>(ld_rlx_sys_u32(ff) - need_f) < 0) {}
          (void)ld_acq_u32(ff);
        }

        if (w_cnt > 0u) {
          char* const dst_q_p = reinterpret_cast<char*>(
              dst_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes);
          const uint64_t q_bytes = static_cast<uint64_t>(w_cnt) * q_row_bytes;
          const uint64_t sf_bytes = static_cast<uint64_t>(w_cnt) * sf_row_bytes;
          if (sf_tma_fast) {
            if (lane == 0u) {
              // Pipeline Q (kWaitStart=false, kWaitEnd=false) straight into SF (kWaitStart=true, kWaitEnd=true).
              tma_copy_pipe<kMcProdChunk, false, false, false>(
                  in_q_bytes + static_cast<uint64_t>(r_beg + w_rel) * q_row_bytes,
                  dst_q_p,
                  q_bytes,
                  s0, s1, m0, m1, ph0, ph1, stg);
              tma_copy_pipe<kMcProdChunk, true, true, false>(
                  reinterpret_cast<const char*>(
                      p.in_sf + static_cast<uint64_t>(r_beg + w_rel) * sf_row_bytes),
                  dst_q_p + q_bytes,
                  sf_bytes,
                  s0, s1, m0, m1, ph0, ph1, stg);
            }
          } else {
            if (lane == 0u) {
              tma_copy_pipe<kMcProdChunk, false, false, false>(
                  in_q_bytes + static_cast<uint64_t>(r_beg + w_rel) * q_row_bytes,
                  dst_q_p,
                  q_bytes,
                  s0, s1, m0, m1, ph0, ph1, stg);
            }
            warp_stage_sf_tma_push<kMcProdChunk>(
                p.in_sf + static_cast<uint64_t>(r_beg + w_rel) * sf_row_bytes,
                dst_q_p + q_bytes,
                sf_bytes,
                smem,
                s0,
                lane);
          }
        }
        if (lane == 0u) {
          red_async_rel_sys_add1(mc_rflag(dst_base + flag_off, blockIdx.x, slot));
        }
      }
    } else if (wid < kMcTmaWarps) {
      // Warps 1..4: 4 parallel zero-wait TMA Consumers for `out_q` (16 KiB x 2, L2 evict_first)
      const uint32_t sub = wid - 1u;
      const uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[wid * 2u]));
      const uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[wid * 2u + 1u]));
      const uint64_t sm_off =
          2ull * kMcProdChunk + static_cast<uint64_t>(sub) * 2ull * kMcConsChunk;
      const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem + sm_off));
      const uint32_t s1 =
          static_cast<uint32_t>(__cvta_generic_to_shared(smem + sm_off + kMcConsChunk));
      if (lane == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
      }
      uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;

      for (uint32_t k = 0u; k < total_steps; ++k) {
        const uint32_t slot = k & (kMcSlots - 1u);
        const uint32_t seq = select_u32_4(base_seq, slot) + (k / kMcSlots) + 1u;
        const uint32_t d = delta_fn(k);
        const uint32_t src_rk = static_cast<uint32_t>(
            ring_peer<kWorldSize>(p.rank, kWorldSize - static_cast<int>(d)));

        if (sub == 0u && lane == 0u) {
          const uint32_t* const rf = mc_rflag(self_base + flag_off, blockIdx.x, slot);
          while (static_cast<int32_t>(ld_rlx_sys_u32(rf) - seq) < 0) {}
          (void)ld_acq_u32(rf);
          if constexpr (std::is_same_v<IdxT, int32_t>) {
            if (p.local_idx_ptr != nullptr && k < kHops) {
              const uint32_t* const irf = mc_idx_rflag(self_base + flag_off, blockIdx.x, src_rk);
              while (static_cast<int32_t>(ld_rlx_sys_u32(irf) - ep_idx) < 0) {}
              (void)ld_acq_u32(irf);
            }
          }
        }
        asm volatile("barrier.sync 2, %0;" :: "n"(kMcConsSyncThreads) : "memory");

        if (lane == 0u) {
          const uint32_t w = k / kHops;
          const uint32_t w_rel = w * wave_rows;
          const uint32_t w_cnt =
              (w_rel >= r_cnt) ? 0u
                               : ((w_rel + wave_rows > r_cnt) ? (r_cnt - w_rel) : wave_rows);
          if (w_cnt > 0u) {
            const char* const sp_q = reinterpret_cast<const char*>(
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
                           static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel);
                if (q_row_bytes <= kMcConsChunk) {
                  tma_scatter_rows_pipe<int32_t, kMcConsWarps>(
                      sp_q, out_q_bytes, ridx, sub, w_cnt, p.K, s0, s1, m0, m1, ph0, ph1, stg);
                } else {
                  for (uint32_t r = sub; r < w_cnt; r += kMcConsWarps) {
                    const uint64_t dst_row = static_cast<uint64_t>(ridx[r]);
                    tma_copy_pipe<kMcConsChunk, true, false, true>(
                        sp_q + static_cast<uint64_t>(r) * q_row_bytes,
                        out_q_bytes + dst_row * q_row_bytes,
                        q_row_bytes,
                        s0, s1, m0, m1, ph0, ph1, stg);
                  }
                }
              } else {
                const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                         static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel;
                if (q_row_bytes <= kMcConsChunk) {
                  tma_scatter_rows_pipe<IdxT, kMcConsWarps>(
                      sp_q, out_q_bytes, ridx, sub, w_cnt, p.K, s0, s1, m0, m1, ph0, ph1, stg);
                } else {
                  for (uint32_t r = sub; r < w_cnt; r += kMcConsWarps) {
                    const uint64_t dst_row = static_cast<uint64_t>(ridx[r]);
                    tma_copy_pipe<kMcConsChunk, true, false, true>(
                        sp_q + static_cast<uint64_t>(r) * q_row_bytes,
                        out_q_bytes + dst_row * q_row_bytes,
                        q_row_bytes,
                        s0, s1, m0, m1, ph0, ph1, stg);
                  }
                }
              }
            } else {
              const uint64_t w_bytes = static_cast<uint64_t>(w_cnt) * q_row_bytes;
              char* const dp =
                  out_q_bytes +
                  (static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel) * q_row_bytes;
              const uint64_t ch =
                  ((w_bytes + static_cast<uint64_t>(kMcConsWarps) - 1ull) / kMcConsWarps + 15ull) &
                  ~15ull;
              const uint64_t ob = static_cast<uint64_t>(sub) * ch;
              if (ob < w_bytes) {
                const uint64_t ol = (ob + ch > w_bytes) ? (w_bytes - ob) : ch;
                tma_copy_pipe<kMcConsChunk, true, false, true>(
                    sp_q + ob, dp + ob, ol, s0, s1, m0, m1, ph0, ph1, stg);
              }
            }
          }
        }
        asm volatile("barrier.sync 2, %0;" :: "n"(kMcConsSyncThreads) : "memory");
        if (sub == 0u && lane == 0u && k + kMcSlots < total_steps) {
          const uint32_t next_d = delta_fn(k + kMcSlots);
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
    } else if (wid < kMcTmaWarps + kMcSfWarps) {
      // Warps 5..6 (64T): Co-running `out_sf` Consumers (SWIZZLE_32_4_4 or linear), 100% overlapped!
      const uint32_t stid = tid - kMcTmaWarps * 32u;
      for (uint32_t k = 0u; k < total_steps; ++k) {
        asm volatile("barrier.sync 2, %0;" :: "n"(kMcConsSyncThreads) : "memory");

        const uint32_t w = k / kHops;
        const uint32_t w_rel = w * wave_rows;
        const uint32_t w_cnt =
            (w_rel >= r_cnt) ? 0u
                             : ((w_rel + wave_rows > r_cnt) ? (r_cnt - w_rel) : wave_rows);
        if (w_cnt > 0u) {
          const uint32_t slot = k & (kMcSlots - 1u);
          const uint32_t d = delta_fn(k);
          const uint32_t src_rk = static_cast<uint32_t>(
              ring_peer<kWorldSize>(p.rank, kWorldSize - static_cast<int>(d)));
          const uint8_t* const sp_sf = reinterpret_cast<const uint8_t*>(
              self_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes +
              static_cast<uint64_t>(w_cnt) * q_row_bytes);
          if constexpr (kHasScatter) {
            if constexpr (std::is_same_v<IdxT, int32_t>) {
              const int32_t* const ridx =
                  (p.local_idx_ptr != nullptr)
                      ? (reinterpret_cast<const int32_t*>(
                             self_base + cta_idx_off +
                             static_cast<uint64_t>(src_rk) * p.mc_idx_rank_stride_bytes) +
                         w_rel)
                      : (static_cast<const int32_t*>(p.dst_idx_ptr) +
                         static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel);
              write_sf_rows<int32_t, kMcSfThreads>(
                  sp_sf, p.out_sf, ridx, 0ull, w_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                  p.swizzled, stid);
            } else {
              const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                       static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel;
              write_sf_rows<IdxT, kMcSfThreads>(
                  sp_sf, p.out_sf, ridx, 0ull, w_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                  p.swizzled, stid);
            }
          } else {
            const uint64_t base_dst_row =
                static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + w_rel;
            write_sf_rows<void, kMcSfThreads>(
                sp_sf, p.out_sf, nullptr, base_dst_row, w_cnt, p.G, p.n_col_blocks,
                p.div_n_col_blocks, p.swizzled, stid);
          }
        }
        asm volatile("barrier.sync 2, %0;" :: "n"(kMcConsSyncThreads) : "memory");
      }
    } else {
      // Warps 7..8 (64T): Copy/scatter own shard (out_q + out_sf) at t=0, fully independent!
      const uint32_t otid = tid - (kMcTmaWarps + kMcSfWarps) * 32u;
      const uint4* const my_in_q = p.in_q + static_cast<uint64_t>(r_beg) * p.q_packs;
      const uint8_t* const my_in_sf = p.in_sf + static_cast<uint64_t>(r_beg) * p.G;
      if constexpr (kHasScatter) {
        if constexpr (std::is_same_v<IdxT, int32_t>) {
          if (p.local_idx_ptr != nullptr) {
            if (p.local_idx_is_i64) {
              const int64_t* const ridx = static_cast<const int64_t*>(p.local_idx_ptr) + r_beg;
              scatter_rows_l2_to_out_ptr<int64_t, kMcOwnThreads>(
                  my_in_q, p.out_q, ridx, r_cnt, p.q_packs, otid);
              write_sf_rows<int64_t, kMcOwnThreads>(
                  my_in_sf, p.out_sf, ridx, 0ull, r_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                  p.swizzled, otid);
            } else {
              const int32_t* const ridx = static_cast<const int32_t*>(p.local_idx_ptr) + r_beg;
              scatter_rows_l2_to_out_ptr<int32_t, kMcOwnThreads>(
                  my_in_q, p.out_q, ridx, r_cnt, p.q_packs, otid);
              write_sf_rows<int32_t, kMcOwnThreads>(
                  my_in_sf, p.out_sf, ridx, 0ull, r_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                  p.swizzled, otid);
            }
          } else {
            const int32_t* const ridx = static_cast<const int32_t*>(p.dst_idx_ptr) +
                                        static_cast<uint64_t>(p.rank) * p.num_rows + r_beg;
            scatter_rows_l2_to_out_ptr<int32_t, kMcOwnThreads>(
                my_in_q, p.out_q, ridx, r_cnt, p.q_packs, otid);
            write_sf_rows<int32_t, kMcOwnThreads>(
                my_in_sf, p.out_sf, ridx, 0ull, r_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                p.swizzled, otid);
          }
        } else {
          const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                   static_cast<uint64_t>(p.rank) * p.num_rows + r_beg;
          scatter_rows_l2_to_out_ptr<IdxT, kMcOwnThreads>(
              my_in_q, p.out_q, ridx, r_cnt, p.q_packs, otid);
          write_sf_rows<IdxT, kMcOwnThreads>(
              my_in_sf, p.out_sf, ridx, 0ull, r_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
              p.swizzled, otid);
        }
      } else {
        const uint64_t base_dst_row = static_cast<uint64_t>(p.rank) * p.num_rows + r_beg;
        copy_packs_l2_to_out<kMcOwnThreads>(
            my_in_q,
            p.out_q + base_dst_row * p.q_packs,
            static_cast<uint64_t>(r_cnt) * p.q_packs,
            otid);
        write_sf_rows<void, kMcOwnThreads>(
            my_in_sf, p.out_sf, nullptr, base_dst_row, r_cnt, p.G, p.n_col_blocks,
            p.div_n_col_blocks, p.swizzled, otid);
      }
      if (p.zero_pad_rows != 0u) {
        zero_swz_pad_rows(
            p.out_sf,
            p.m_total,
            p.padded_m,
            p.n_col_blocks,
            p.div_n_col_blocks,
            blockIdx.x * kMcOwnThreads + otid,
            gridDim.x * kMcOwnThreads);
      }
    }

    __syncthreads();
    if (tid == 0u) {
#pragma unroll
      for (uint32_t s = 0u; s < kMcSlots; ++s) {
        const uint32_t cnt =
            (total_steps > s) ? ((total_steps - 1u - s) / kMcSlots + 1u) : 0u;
        *mc_lseq(self_base + flag_off, blockIdx.x, s) = base_seq[s] + cnt;
      }
      if constexpr (std::is_same_v<IdxT, int32_t>) {
        if (p.local_idx_ptr != nullptr) {
          *mc_idx_seq(self_base + flag_off, blockIdx.x) = ep_idx;
        }
      }
    }
  } else if (p.zero_pad_rows != 0u && wid >= kMcTmaWarps + kMcSfWarps) {
    const uint32_t otid = tid - (kMcTmaWarps + kMcSfWarps) * 32u;
    zero_swz_pad_rows(
        p.out_sf,
        p.m_total,
        p.padded_m,
        p.n_col_blocks,
        p.div_n_col_blocks,
        blockIdx.x * kMcOwnThreads + otid,
        gridDim.x * kMcOwnThreads);
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, static_cast<uint64_t>(gridDim.x) * cta_cap_packs);
}

// ---------------------------------------------------------------------------
// Large-Payload 2-Lane Pipelined TMA Ring MXFP8 AllGather (mc_base == 0)
// ---------------------------------------------------------------------------

template <int kWorldSize, typename IdxT>
__global__ void __launch_bounds__(kRingThreads, 1)
lamport_ag_mxfp8_ring_kernel(Mxfp8AgParams p) {
  constexpr bool kHasScatter = !std::is_same_v<IdxT, void>;
  constexpr uint32_t kHops = static_cast<uint32_t>(kWorldSize - 1);
  pdl_wait();

  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;
  const uint64_t cta_base_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_bytes;
  const uint64_t cta_avail_bytes = (cta_cap_bytes - kRingCtaFlagBytes) & ~255ull;
  const uint64_t cta_rflag_off = cta_base_off + cta_cap_bytes - kRingCtaFlagBytes;
  const uint64_t self_base = p.peer_ptrs[0];
  const uint64_t next_base = p.peer_ptrs[1];
  const uint64_t prev_base = p.peer_ptrs[kWorldSize - 1];
  const uint32_t next_rk = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, 1));
  const uint32_t prev_rk = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, kWorldSize - 1));

  const uint32_t ep = large_enter_sync<kWorldSize, kRingThreads>(p, flag_off);
  const uint32_t tid = threadIdx.x;

  if (tid < kRingFlagsPerCta) {
    *ring_flag_ptr(self_base + cta_rflag_off, tid) = 0u;
  }
  __syncthreads();

  const uint32_t q_div = p.num_rows / gridDim.x;
  const uint32_t q_rem = p.num_rows - q_div * gridDim.x;
  const uint32_t r_beg = blockIdx.x * q_div + (blockIdx.x < q_rem ? blockIdx.x : q_rem);
  const uint32_t r_cnt = q_div + (blockIdx.x < q_rem ? 1u : 0u);

  bool did_idx_sync = false;
  if constexpr (std::is_same_v<IdxT, int32_t>) {
    if (p.local_idx_ptr != nullptr) {
      did_idx_sync = true;
      const uint64_t cta_idx_cap_u32 =
          ((cta_avail_bytes / static_cast<uint64_t>(kWorldSize)) / 4ull) & ~31ull;
      int32_t* const idx_ws =
          const_cast<int32_t*>(static_cast<const int32_t*>(p.dst_idx_ptr));

      for (uint32_t i = tid; i < r_cnt; i += kRingThreads) {
        const uint32_t v = p.local_idx_is_i64
                               ? static_cast<uint32_t>(
                                     static_cast<const int64_t*>(p.local_idx_ptr)[r_beg + i])
                               : static_cast<uint32_t>(
                                     static_cast<const int32_t*>(p.local_idx_ptr)[r_beg + i]);
        idx_ws[static_cast<uint64_t>(p.rank) * p.num_rows + r_beg + i] = static_cast<int32_t>(v);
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
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, src)) - ep) < 0) {}
      }
      __syncthreads();
      const uint32_t* const self_idx_base =
          reinterpret_cast<const uint32_t*>(self_base + cta_base_off);
      for (uint32_t i = tid; i < r_cnt; i += kRingThreads) {
#pragma unroll
        for (int s = 1; s < kWorldSize; ++s) {
          const uint32_t src = static_cast<uint32_t>(ring_peer<kWorldSize>(p.rank, s));
          const uint32_t v = self_idx_base[static_cast<uint64_t>(src) * cta_idx_cap_u32 + i];
          idx_ws[static_cast<uint64_t>(src) * p.num_rows + r_beg + i] = static_cast<int32_t>(v);
        }
      }
      __syncthreads();
      if (tid == 0u) {
        st_release_sys_u32(ring_flag_ptr(prev_base + cta_rflag_off, 8u), 1u);
        while (ld_acq_u32(ring_flag_ptr(self_base + cta_rflag_off, 8u)) < 1u) {}
      } else if (tid == 1u) {
        st_release_sys_u32(ring_flag_ptr(next_base + cta_rflag_off, 9u), 1u);
        while (ld_acq_u32(ring_flag_ptr(self_base + cta_rflag_off, 9u)) < 1u) {}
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
                 ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, prev_rk)) - ep) < 0) {}
    }
    if constexpr (kWorldSize > 2) {
      if (tid == 1u) {
        st_release_sys_u32(large_flag_ptr(prev_base + flag_off, blockIdx.x, p.rank), ep);
        while (static_cast<int32_t>(
                   ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, next_rk)) - ep) <
               0) {}
      }
    }
    __syncthreads();
  }

  extern __shared__ __align__(128) char smem[];
  __shared__ uint64_t mbar[4];
  __shared__ volatile uint32_t prod_read_done[4];
  if (tid < 4u) prod_read_done[tid] = 0u;
  __syncthreads();

  if (p.zero_pad_rows != 0u && tid >= kRingProdThreads) {
    const uint32_t ctid = tid - kRingProdThreads;
    zero_swz_pad_rows(
        p.out_sf,
        p.m_total,
        p.padded_m,
        p.n_col_blocks,
        p.div_n_col_blocks,
        blockIdx.x * kRingConsThreads + ctid,
        gridDim.x * kRingConsThreads);
  }

  if (r_cnt > 0u) {
    const uint64_t q_row_bytes = p.K;
    const uint64_t sf_row_bytes = p.G;
    const uint64_t slot_stride_bytes = p.slot_stride_bytes;
    const uint32_t waves = p.waves;
    const uint32_t lane_rows = p.wave_rows;
    const char* const in_q_bytes = reinterpret_cast<const char*>(p.in_q);
    const bool sf_tma_fast = (p.in_sf_aligned16 != 0u);

    if (tid < kRingProdThreads) {
      const uint32_t pwid = tid >> 5;
      const uint32_t lane = tid & 31u;
      const uint32_t m0 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[pwid * 2u]));
      const uint32_t m1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[pwid * 2u + 1u]));
      char* const s0_ptr = smem + (pwid * 2u) * kRingTmaChunk;
      const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(s0_ptr));
      const uint32_t s1 =
          static_cast<uint32_t>(__cvta_generic_to_shared(smem + (pwid * 2u + 1u) * kRingTmaChunk));
      if (lane == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m0));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m1));
#endif
      }
      uint32_t ph0 = 0u, ph1 = 0u, stg = 0u;
      uint32_t sep0 = 0u, sep1 = 0u;
      uint32_t rep0 = 0u, rep1 = 0u;
      uint32_t dcnt0 = 0u, dcnt1 = 0u;

      for (uint32_t w = 0u; w < waves; ++w) {
        const uint32_t lidx = w * 2u + pwid;
        const uint32_t lr_rel = lidx * lane_rows;
        const uint32_t lr_cnt =
            (lr_rel >= r_cnt)
                ? 0u
                : ((lr_rel + lane_rows > r_cnt) ? (r_cnt - lr_rel) : lane_rows);
        const uint64_t q_bytes = static_cast<uint64_t>(lr_cnt) * q_row_bytes;
        const uint64_t sf_bytes = static_cast<uint64_t>(lr_cnt) * sf_row_bytes;
        const uint64_t total_slot_bytes = q_bytes + ((sf_bytes + 15ull) & ~15ull);
        const char* const my_in_q =
            in_q_bytes + static_cast<uint64_t>(r_beg + lr_rel) * q_row_bytes;
        const uint8_t* const my_in_sf =
            p.in_sf + static_cast<uint64_t>(r_beg + lr_rel) * sf_row_bytes;

        for (uint32_t s = 0u; s < kHops; ++s) {
          const uint32_t dst_b = s & 1u;
          const uint32_t dst_slot = pwid + dst_b * 2u;
          const uint32_t src_b = (s - 1u) & 1u;
          const uint32_t src_slot = pwid + src_b * 2u;

          const uint32_t prev_use = dst_b ? sep1 : sep0;
          if (lane == 0u) {
            if (prev_use > 0u) {
              const uint32_t* const lf = ring_flag_ptr(self_base + cta_rflag_off, 4u + dst_slot);
              while (static_cast<int32_t>(ld_acq_u32(lf) - prev_use) < 0) {}
            }
            if (s >= 1u) {
              const uint32_t need_r = (src_b ? rep1 : rep0) + 1u;
              const uint32_t* const rf = ring_flag_ptr(self_base + cta_rflag_off, src_slot);
              while (static_cast<int32_t>(ld_acq_u32(rf) - need_r) < 0) {}
            }
          }

          char* const dst_ptr = reinterpret_cast<char*>(next_base + cta_base_off) +
                                static_cast<uint64_t>(dst_slot) * slot_stride_bytes;
          if (lr_cnt > 0u) {
            if (s == 0u) {
              if (sf_tma_fast) {
                if (lane == 0u) {
                  tma_copy_pipe<kRingTmaChunk, false, false, false>(
                      my_in_q, dst_ptr, q_bytes, s0, s1, m0, m1, ph0, ph1, stg);
                  tma_copy_pipe<kRingTmaChunk, true, true, false>(
                      reinterpret_cast<const char*>(my_in_sf),
                      dst_ptr + q_bytes,
                      sf_bytes,
                      s0, s1, m0, m1, ph0, ph1, stg);
                }
              } else {
                if (lane == 0u) {
                  tma_copy_pipe<kRingTmaChunk, false, false, false>(
                      my_in_q, dst_ptr, q_bytes, s0, s1, m0, m1, ph0, ph1, stg);
                }
                warp_stage_sf_tma_push<kRingTmaChunk>(
                    my_in_sf, dst_ptr + q_bytes, sf_bytes, s0_ptr, s0, lane);
              }
            } else if (lane == 0u) {
              const char* const src_ptr = reinterpret_cast<const char*>(self_base + cta_base_off) +
                                          static_cast<uint64_t>(src_slot) * slot_stride_bytes;
              tma_copy_pipe<kRingTmaChunk, false, true, false>(
                  src_ptr, dst_ptr, total_slot_bytes, s0, s1, m0, m1, ph0, ph1, stg);
            }
          }

          if (lane == 0u) {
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
        }
        if (lane == 0u) {
          rep0 += 1u;
        }
      }
    } else {
      const uint32_t ctid = tid - kRingProdThreads;
      const uint4* const my_in_q = p.in_q + static_cast<uint64_t>(r_beg) * p.q_packs;
      const uint8_t* const my_in_sf = p.in_sf + static_cast<uint64_t>(r_beg) * p.G;
      if constexpr (kHasScatter) {
        const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                 static_cast<uint64_t>(p.rank) * p.num_rows + r_beg;
        scatter_rows_l2_to_out_ptr<IdxT, kRingConsThreads>(
            my_in_q, p.out_q, ridx, r_cnt, p.q_packs, ctid);
        write_sf_rows<IdxT, kRingConsThreads>(
            my_in_sf, p.out_sf, ridx, 0ull, r_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
            p.swizzled, ctid);
      } else {
        const uint64_t base_dst_row = static_cast<uint64_t>(p.rank) * p.num_rows + r_beg;
        copy_packs_l2_to_out<kRingConsThreads>(
            my_in_q,
            p.out_q + base_dst_row * p.q_packs,
            static_cast<uint64_t>(r_cnt) * p.q_packs,
            ctid);
        write_sf_rows<void, kRingConsThreads>(
            my_in_sf, p.out_sf, nullptr, base_dst_row, r_cnt, p.G, p.n_col_blocks,
            p.div_n_col_blocks, p.swizzled, ctid);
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
              need = (sb == 0u) ? (++cep0) : (++cep2);
            } else {
              need = (sb == 0u) ? (++cep1) : (++cep3);
            }
            if (ctid == 0u) {
              const uint32_t* const rf = ring_flag_ptr(self_base + cta_rflag_off, slot);
              while (static_cast<int32_t>(ld_acq_u32(rf) - need) < 0) {}
            }
            asm volatile("barrier.sync 2, 512;" ::: "memory");

            const uint32_t lidx = w * 2u + pwid;
            const uint32_t lr_rel = lidx * lane_rows;
            const uint32_t lr_cnt =
                (lr_rel >= r_cnt)
                    ? 0u
                    : ((lr_rel + lane_rows > r_cnt) ? (r_cnt - lr_rel) : lane_rows);
            if (lr_cnt > 0u) {
              const uint64_t slot_addr =
                  self_base + cta_base_off + static_cast<uint64_t>(slot) * slot_stride_bytes;
              const uint4* const sp_q = reinterpret_cast<const uint4*>(slot_addr);
              const uint8_t* const sp_sf =
                  reinterpret_cast<const uint8_t*>(slot_addr + static_cast<uint64_t>(lr_cnt) * q_row_bytes);

              if constexpr (kHasScatter) {
                const IdxT* const ridx = static_cast<const IdxT*>(p.dst_idx_ptr) +
                                         static_cast<uint64_t>(src_rk) * p.num_rows + r_beg +
                                         lr_rel;
                scatter_rows_l2_to_out_ptr<IdxT, kRingConsThreads>(
                    sp_q, p.out_q, ridx, lr_cnt, p.q_packs, ctid);
                write_sf_rows<IdxT, kRingConsThreads>(
                    sp_sf, p.out_sf, ridx, 0ull, lr_cnt, p.G, p.n_col_blocks, p.div_n_col_blocks,
                    p.swizzled, ctid);
              } else {
                const uint64_t base_dst_row =
                    static_cast<uint64_t>(src_rk) * p.num_rows + r_beg + lr_rel;
                copy_packs_l2_to_out<kRingConsThreads>(
                    sp_q,
                    p.out_q + base_dst_row * p.q_packs,
                    static_cast<uint64_t>(lr_cnt) * p.q_packs,
                    ctid);
                write_sf_rows<void, kRingConsThreads>(
                    sp_sf, p.out_sf, nullptr, base_dst_row, lr_cnt, p.G, p.n_col_blocks,
                    p.div_n_col_blocks, p.swizzled, ctid);
              }
            }

            asm volatile("barrier.sync 2, 512;" ::: "memory");
            uint32_t pn = 0u;
            if (s + 1u < kHops) {
              if (pwid == 0u) {
                pn = (sb == 0u) ? (++pneed0) : (++pneed2);
              } else {
                pn = (sb == 0u) ? (++pneed1) : (++pneed3);
              }
            }
            if (ctid == 0u) {
              if (s + 1u < kHops) {
                while (prod_read_done[slot] < pn) {}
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

// ---------------------------------------------------------------------------
// Host Launchers, Validation & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline uint32_t min_direct_clear_blocks(
    uint64_t stage_packs, uint32_t unit_threads, uint32_t max_ctas) {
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

template <int kWorldSize, typename IdxT>
void launch_gather_idx_direct(
    const Mxfp8AgParams& p, uint32_t eff_max, cudaStream_t stream) {
  const uint32_t data_blocks = (p.chunk_rows + kDirectThreads - 1u) / kDirectThreads;
  const uint32_t min_clear =
      min_direct_clear_blocks(p.stage_packs, kDirectThreads, kMinDirectClearCtas);
  const uint32_t natural = (data_blocks > min_clear) ? data_blocks : min_clear;
  const uint32_t blocks = (natural < eff_max) ? natural : eff_max;
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(blocks, kDirectThreads, stream, &attr);
  cudaError_t err =
      (p.mc_base != 0u)
          ? cudaLaunchKernelEx(&cfg, lamport_mxfp8_gather_indices_kernel<kWorldSize, true, IdxT>, p)
          : cudaLaunchKernelEx(
                &cfg, lamport_mxfp8_gather_indices_kernel<kWorldSize, false, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_mxfp8_gather_indices launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, int kIdxMode, bool kAligned32, uint32_t kThreads, typename IdxT>
inline void launch_direct_impl(const Mxfp8AgParams& p, uint32_t blocks, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(blocks, kThreads, stream, &attr);
  cudaError_t err =
      (p.mc_base != 0u)
          ? cudaLaunchKernelEx(
                &cfg,
                lamport_ag_mxfp8_direct_kernel<kWorldSize, true, kIdxMode, kAligned32, kThreads, IdxT>,
                p)
          : cudaLaunchKernelEx(
                &cfg,
                lamport_ag_mxfp8_direct_kernel<kWorldSize, false, kIdxMode, kAligned32, kThreads, IdxT>,
                p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_ag_mxfp8_direct launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, int kIdxMode, typename IdxT>
void launch_direct_t(const Mxfp8AgParams& p, uint32_t eff_max, cudaStream_t stream) {
  const bool q_al32 =
      ((p.stage_packs & 1ull) == 0ull) && ((p.shard_packs & 1u) == 0u) &&
      (((reinterpret_cast<uintptr_t>(p.in_q) | reinterpret_cast<uintptr_t>(p.out_q)) & 31u) == 0u);
  auto calc_blocks = [&](uint32_t units, uint32_t threads) -> uint32_t {
    const uint32_t data_blocks = (units + threads - 1u) / threads;
    const uint32_t min_clear =
        min_direct_clear_blocks(p.stage_packs, threads, kMinDirectClearCtas);
    const uint32_t natural = (data_blocks > min_clear) ? data_blocks : min_clear;
    return (natural < eff_max) ? natural : eff_max;
  };
  if (q_al32) {
    const uint32_t q_units = p.chunk_q_packs >> 1;
    const uint32_t total_units = q_units + p.chunk_sf_packs;
    if constexpr (kIdxMode == 0) {
      if (total_units <= eff_max * kDirectThreads) {
        launch_direct_impl<kWorldSize, kIdxMode, true, kDirectThreads, IdxT>(
            p, calc_blocks(total_units, kDirectThreads), stream);
      } else if (total_units <= eff_max * kDirectMedThreads) {
        launch_direct_impl<kWorldSize, kIdxMode, true, kDirectMedThreads, IdxT>(
            p, calc_blocks(total_units, kDirectMedThreads), stream);
      } else {
        launch_direct_impl<kWorldSize, kIdxMode, true, kDirectBigThreads, IdxT>(
            p, calc_blocks(total_units, kDirectBigThreads), stream);
      }
    } else {
      if (total_units <= eff_max * kDirectThreads) {
        launch_direct_impl<kWorldSize, kIdxMode, true, kDirectThreads, IdxT>(
            p, calc_blocks(total_units, kDirectThreads), stream);
      } else {
        launch_direct_impl<kWorldSize, kIdxMode, true, kDirectMedThreads, IdxT>(
            p, calc_blocks(total_units, kDirectMedThreads), stream);
      }
    }
  } else {
    const uint32_t total_units = p.chunk_q_packs + p.chunk_sf_packs;
    launch_direct_impl<kWorldSize, kIdxMode, false, kDirectThreads, IdxT>(
        p, calc_blocks(total_units, kDirectThreads), stream);
  }
}

template <int kWorldSize, typename IdxT>
void launch_direct_mc_t(const Mxfp8AgParams& p, uint32_t grid_ctas, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kDirectMcThreads, stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_ag_mxfp8_direct_mc_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_ag_mxfp8_direct_mc launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT>
void launch_mc_t(const Mxfp8AgParams& p, uint32_t grid_ctas, cudaStream_t stream) {
  static bool smem_configured = false;
  if (!smem_configured) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        lamport_ag_mxfp8_mc_kernel<kWorldSize, IdxT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kMcSmemBytes));
    TVM_FFI_ICHECK(attr_err == cudaSuccess)
        << "lamport_ag_mxfp8_mc smem config failed: " << cudaGetErrorString(attr_err);
    smem_configured = true;
  }
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kMcThreads, stream, &attr);
  cfg.dynamicSmemBytes = kMcSmemBytes;
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_ag_mxfp8_mc_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_ag_mxfp8_mc launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize, typename IdxT>
void launch_ring_t(const Mxfp8AgParams& p, uint32_t grid_ctas, cudaStream_t stream) {
  static bool smem_configured = false;
  if (!smem_configured) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        lamport_ag_mxfp8_ring_kernel<kWorldSize, IdxT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kRingSmemBytes));
    TVM_FFI_ICHECK(attr_err == cudaSuccess)
        << "lamport_ag_mxfp8_ring smem config failed: " << cudaGetErrorString(attr_err);
    smem_configured = true;
  }
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(grid_ctas, kRingThreads, stream, &attr);
  cfg.dynamicSmemBytes = kRingSmemBytes;
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_ag_mxfp8_ring_kernel<kWorldSize, IdxT>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_ag_mxfp8_ring launch failed: " << cudaGetErrorString(err);
}

template <typename IdxT>
inline void dispatch_gather_idx_direct(
    const Mxfp8AgParams& base,
    const IdxT* local_idx,
    int32_t* full_idx_ws,
    uint32_t num_rows,
    int64_t world_size,
    uint32_t max_ctas,
    cudaStream_t stream) {
  const uint64_t max_elems = (base.stage_packs / static_cast<uint64_t>(world_size)) * 4ull;
  TVM_FFI_ICHECK(max_elems >= 4ull);
  for (uint64_t off = 0u; off < num_rows; off += max_elems) {
    Mxfp8AgParams chunk = base;
    chunk.local_idx_ptr = local_idx;
    chunk.dst_idx_ptr = full_idx_ws;
    chunk.row_off = static_cast<uint32_t>(off);
    const uint64_t rem = num_rows - off;
    chunk.chunk_rows = static_cast<uint32_t>(rem < max_elems ? rem : max_elems);
    switch (world_size) {
      case 2: launch_gather_idx_direct<2, IdxT>(chunk, max_ctas, stream); break;
      case 4: launch_gather_idx_direct<4, IdxT>(chunk, max_ctas, stream); break;
      case 6: launch_gather_idx_direct<6, IdxT>(chunk, max_ctas, stream); break;
      case 8: launch_gather_idx_direct<8, IdxT>(chunk, max_ctas, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

template <int kIdxMode, typename IdxT>
inline void dispatch_direct(
    const Mxfp8AgParams& base,
    int64_t world_size,
    uint32_t max_ctas,
    cudaStream_t stream) {
  const uint64_t row_packed_packs =
      static_cast<uint64_t>(base.q_packs) + static_cast<uint64_t>(base.sf_row_packs);
  const uint64_t max_chunk_packs = base.stage_packs / static_cast<uint64_t>(world_size);
  uint64_t max_chunk_rows = max_chunk_packs / row_packed_packs;
  if constexpr (kIdxMode == 2) {
    while (max_chunk_rows > 0ull &&
           max_chunk_rows * row_packed_packs + ((max_chunk_rows + 3ull) >> 2) > max_chunk_packs) {
      --max_chunk_rows;
    }
  }
  TVM_FFI_ICHECK(max_chunk_rows >= 1ull)
      << "stage_bytes too small to hold 1 MXFP8 row per rank";

  for (uint32_t off = 0u; off < base.num_rows; off += static_cast<uint32_t>(max_chunk_rows)) {
    Mxfp8AgParams chunk = base;
    const uint32_t rem = base.num_rows - off;
    const uint32_t cur_rows =
        (static_cast<uint64_t>(rem) < max_chunk_rows) ? rem : static_cast<uint32_t>(max_chunk_rows);
    chunk.row_off = off;
    chunk.chunk_rows = cur_rows;
    chunk.chunk_q_packs = cur_rows * base.q_packs;
    chunk.chunk_sf_packs = cur_rows * base.sf_row_packs;
    const uint32_t idx_packs = (kIdxMode == 2) ? ((cur_rows + 3u) >> 2) : 0u;
    uint32_t shard_n = chunk.chunk_q_packs + chunk.chunk_sf_packs + idx_packs;
    if ((shard_n & 1u) != 0u && static_cast<uint64_t>(shard_n) + 1ull <= max_chunk_packs) {
      ++shard_n;
    }
    chunk.shard_packs = shard_n;
    chunk.div_chunk_rows = make_fast_div_u32(cur_rows);
    chunk.zero_pad_rows = (off == 0u && base.swizzled != 0u && base.padded_m > base.m_total) ? 1u : 0u;
    switch (world_size) {
      case 2: launch_direct_t<2, kIdxMode, IdxT>(chunk, max_ctas, stream); break;
      case 4: launch_direct_t<4, kIdxMode, IdxT>(chunk, max_ctas, stream); break;
      case 6: launch_direct_t<6, kIdxMode, IdxT>(chunk, max_ctas, stream); break;
      case 8: launch_direct_t<8, kIdxMode, IdxT>(chunk, max_ctas, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

template <typename IdxT>
inline void dispatch_direct_mc(
    const Mxfp8AgParams& p, int64_t world_size, uint32_t grid_ctas, cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_direct_mc_t<2, IdxT>(p, grid_ctas, stream); break;
    case 4: launch_direct_mc_t<4, IdxT>(p, grid_ctas, stream); break;
    case 6: launch_direct_mc_t<6, IdxT>(p, grid_ctas, stream); break;
    case 8: launch_direct_mc_t<8, IdxT>(p, grid_ctas, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

template <typename IdxT>
inline void dispatch_mc(
    const Mxfp8AgParams& p, int64_t world_size, uint32_t grid_ctas, cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_mc_t<2, IdxT>(p, grid_ctas, stream); break;
    case 4: launch_mc_t<4, IdxT>(p, grid_ctas, stream); break;
    case 6: launch_mc_t<6, IdxT>(p, grid_ctas, stream); break;
    case 8: launch_mc_t<8, IdxT>(p, grid_ctas, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

template <typename IdxT>
inline void dispatch_ring(
    const Mxfp8AgParams& p, int64_t world_size, uint32_t grid_ctas, cudaStream_t stream) {
  switch (world_size) {
    case 2: launch_ring_t<2, IdxT>(p, grid_ctas, stream); break;
    case 4: launch_ring_t<4, IdxT>(p, grid_ctas, stream); break;
    case 6: launch_ring_t<6, IdxT>(p, grid_ctas, stream); break;
    case 8: launch_ring_t<8, IdxT>(p, grid_ctas, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

void RunLamportAllGatherMxfp8(
    tvm::ffi::TensorView x_q,
    tvm::ffi::TensorView x_sf,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_sf,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    tvm::ffi::TensorView dst_idx,
    tvm::ffi::TensorView idx_ws,
    int64_t swizzled,
    int64_t idx_mode,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    int64_t out_q_mc_ptr,
    int64_t out_sf_mc_ptr,
    int64_t num_stages,
    int64_t max_ctas) {
  TVM_FFI_ICHECK(x_q.device().device_type == kDLCUDA && x_sf.device().device_type == kDLCUDA &&
                 out_q.device().device_type == kDLCUDA && out_sf.device().device_type == kDLCUDA);
  const int dev_id = x_q.device().device_id;
  TVM_FFI_ICHECK(x_sf.device().device_id == dev_id && out_q.device().device_id == dev_id &&
                 out_sf.device().device_id == dev_id);
  TVM_FFI_ICHECK(x_q.IsContiguous() && x_sf.IsContiguous() && out_q.IsContiguous() &&
                 out_sf.IsContiguous());
  TVM_FFI_ICHECK(x_q.ndim() == 2 && x_sf.ndim() == 2 && out_q.ndim() == 2);
  TVM_FFI_ICHECK(x_q.dtype().code == kDLUInt && x_q.dtype().bits == 8 && x_q.dtype().lanes == 1);
  TVM_FFI_ICHECK(x_sf.dtype().code == kDLUInt && x_sf.dtype().bits == 8 && x_sf.dtype().lanes == 1);
  TVM_FFI_ICHECK(out_q.dtype().code == kDLUInt && out_q.dtype().bits == 8 &&
                 out_q.dtype().lanes == 1);
  TVM_FFI_ICHECK(out_sf.dtype().code == kDLUInt && out_sf.dtype().bits == 8 &&
                 out_sf.dtype().lanes == 1);
  TVM_FFI_ICHECK(world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8);
  TVM_FFI_ICHECK(rank >= 0 && rank < world_size);
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 && stage_bytes >= world_size * 16);
  TVM_FFI_ICHECK(num_stages == 2 || num_stages == 3)
      << "lamport_all_gather_mxfp8: num_stages must be 2 or 3, got " << num_stages;
  TVM_FFI_ICHECK(max_ctas >= 0)
      << "lamport_all_gather_mxfp8: max_ctas must be >= 0, got " << max_ctas;
  const uint32_t max_ctas_u32 =
      (max_ctas <= 0)
          ? 0u
          : (static_cast<uint64_t>(max_ctas) > 0xFFFFFFFFull ? 0xFFFFFFFFu
                                                             : static_cast<uint32_t>(max_ctas));
  TVM_FFI_ICHECK(swizzled == 0 || swizzled == 1);
  TVM_FFI_ICHECK(idx_mode == 0 || idx_mode == 1 || idx_mode == 2);

  const uint64_t out_q_mc_u64 = static_cast<uint64_t>(out_q_mc_ptr);
  const uint64_t out_sf_mc_u64 = static_cast<uint64_t>(out_sf_mc_ptr);
  const bool use_direct_mc = (out_q_mc_u64 != 0ull) || (out_sf_mc_u64 != 0ull);
  if (use_direct_mc) {
    TVM_FFI_ICHECK(out_q_mc_u64 != 0ull && out_sf_mc_u64 != 0ull)
        << "lamport_all_gather_mxfp8: out_q_mc_ptr and out_sf_mc_ptr must be set together";
    TVM_FFI_ICHECK((out_q_mc_u64 & 15ull) == 0ull && (out_sf_mc_u64 & 15ull) == 0ull)
        << "lamport_all_gather_mxfp8: out_q_mc_ptr and out_sf_mc_ptr must be 16-byte aligned";
    TVM_FFI_ICHECK(mc_base != 0)
        << "lamport_all_gather_mxfp8: direct MC requires mc_base != 0";
  } else {
    TVM_FFI_ICHECK(num_stages == 3)
        << "lamport_all_gather_mxfp8: requires num_stages == 3 when out_q_mc_ptr == 0";
  }

  const int64_t P64 = x_q.size(0);
  const int64_t K64 = x_q.size(1);
  TVM_FFI_ICHECK(P64 >= 0 && K64 > 0 && (K64 % 32) == 0 && K64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(P64 * world_size <= int64_t(INT32_MAX));
  const int64_t G64 = K64 / 32;
  const int64_t M64 = P64 * world_size;
  const int64_t padded_m64 = ((M64 + 127) / 128) * 128;
  const int64_t padded_g64 = ((G64 + 3) / 4) * 4;
  TVM_FFI_ICHECK(x_sf.size(0) == P64 && x_sf.size(1) == G64);
  TVM_FFI_ICHECK(out_q.size(0) == M64 && out_q.size(1) == K64);
  if (swizzled != 0) {
    TVM_FFI_ICHECK_EQ(tensor_nbytes(out_sf), static_cast<uint64_t>(padded_m64 * padded_g64));
  } else {
    TVM_FFI_ICHECK_EQ(tensor_nbytes(out_sf), static_cast<uint64_t>(M64 * G64));
  }

  TVM_FFI_ICHECK(peer_ptrs_cpu.device().device_type == kDLCPU && peer_ptrs_cpu.ndim() == 1 &&
                 peer_ptrs_cpu.IsContiguous() && peer_ptrs_cpu.size(0) == world_size);
  TVM_FFI_ICHECK(peer_ptrs_cpu.dtype().code == kDLInt && peer_ptrs_cpu.dtype().bits == 64 &&
                 peer_ptrs_cpu.dtype().lanes == 1);
  TVM_FFI_ICHECK(epochs.device().device_type == kDLCUDA && epochs.device().device_id == dev_id &&
                 epochs.ndim() == 1 && epochs.IsContiguous() && epochs.size(0) == 7);
  TVM_FFI_ICHECK((epochs.dtype().code == kDLInt || epochs.dtype().code == kDLUInt) &&
                 epochs.dtype().bits == 32 && epochs.dtype().lanes == 1);

  bool idx_is_i64 = false;
  if (idx_mode != 0) {
    TVM_FFI_ICHECK(dst_idx.device().device_type == kDLCUDA &&
                   dst_idx.device().device_id == dev_id && dst_idx.IsContiguous());
    const DLDataType idt = dst_idx.dtype();
    TVM_FFI_ICHECK(idt.code == kDLInt && (idt.bits == 32 || idt.bits == 64) && idt.lanes == 1);
    idx_is_i64 = (idt.bits == 64);
    const int64_t exp_elems = (idx_mode == 1) ? M64 : P64;
    TVM_FFI_ICHECK_EQ(static_cast<int64_t>(tensor_nbytes(dst_idx) / (idt.bits / 8)), exp_elems);
    if (idx_mode == 2 && !use_direct_mc) {
      TVM_FFI_ICHECK(idx_ws.device().device_type == kDLCUDA &&
                     idx_ws.device().device_id == dev_id && idx_ws.IsContiguous() &&
                     idx_ws.dtype().code == kDLInt && idx_ws.dtype().bits == 32 &&
                     idx_ws.dtype().lanes == 1);
      TVM_FFI_ICHECK_EQ(static_cast<int64_t>(tensor_nbytes(idx_ws) / 4u), M64);
    }
  }
  if (P64 == 0) return;

  const uint64_t xq_addr = reinterpret_cast<uint64_t>(x_q.data_ptr());
  const uint64_t outq_addr = reinterpret_cast<uint64_t>(out_q.data_ptr());
  const uint64_t xsf_addr = reinterpret_cast<uint64_t>(x_sf.data_ptr());
  const uint64_t outsf_addr = reinterpret_cast<uint64_t>(out_sf.data_ptr());
  TVM_FFI_ICHECK((xq_addr & 15u) == 0u && (outq_addr & 15u) == 0u);
  if (swizzled != 0) {
    TVM_FFI_ICHECK((outsf_addr & 15u) == 0u);
  }
  const uint64_t mc_u64 = static_cast<uint64_t>(mc_base);
  TVM_FFI_ICHECK(mc_u64 == 0u || (mc_u64 & 15u) == 0u);

  Mxfp8AgParams base{};
  base.in_q = static_cast<const uint4*>(x_q.data_ptr());
  base.in_sf = static_cast<const uint8_t*>(x_sf.data_ptr());
  base.out_q = static_cast<uint4*>(out_q.data_ptr());
  base.out_sf = static_cast<uint8_t*>(out_sf.data_ptr());
  const int64_t* peers = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int64_t s = 0; s < world_size; ++s) {
    const int64_t r = (rank + s) % world_size;
    const uint64_t ptr = static_cast<uint64_t>(peers[r]);
    TVM_FFI_ICHECK(ptr != 0u && (ptr & 15u) == 0u);
    base.peer_ptrs[s] = ptr;
  }
  base.mc_base = mc_u64;
  base.out_q_mc_ptr = out_q_mc_u64;
  base.out_sf_mc_ptr = out_sf_mc_u64;
  base.flag_base_bytes = static_cast<uint64_t>(num_stages) * static_cast<uint64_t>(stage_bytes);
  base.epochs = static_cast<uint32_t*>(epochs.data_ptr());
  base.stage_packs = static_cast<uint64_t>(stage_bytes) / 16ull;
  base.rank = static_cast<uint32_t>(rank);
  base.num_rows = static_cast<uint32_t>(P64);
  base.m_total = static_cast<uint32_t>(M64);
  base.padded_m = static_cast<uint32_t>(padded_m64);
  base.K = static_cast<uint32_t>(K64);
  base.G = static_cast<uint32_t>(G64);
  base.q_packs = static_cast<uint32_t>(K64 / 16);
  base.q_pair_cols = base.q_packs >> 1;
  base.sf_row_packs = static_cast<uint32_t>((G64 + 15) / 16);
  base.n_col_blocks = static_cast<uint32_t>(padded_g64 / 4);
  base.swizzled = static_cast<uint32_t>(swizzled);
  base.zero_pad_rows = (swizzled != 0 && padded_m64 > M64) ? 1u : 0u;
  base.in_sf_aligned16 = ((G64 % 16) == 0 && (xsf_addr & 15u) == 0u) ? 1u : 0u;
  base.out_sf_aligned16 = ((G64 % 16) == 0 && (outsf_addr & 15u) == 0u) ? 1u : 0u;
  base.div_q_packs = make_fast_div_u32(base.q_packs);
  base.div_q_pair_cols = make_fast_div_u32(base.q_pair_cols);
  base.div_sf_row_packs = make_fast_div_u32(base.sf_row_packs);
  base.div_n_col_blocks = make_fast_div_u32(base.n_col_blocks);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t default_direct_cap =
      (sm_count > 4u && (sm_count - 4u) < kDirectMaxCtas) ? (sm_count - 4u) : kDirectMaxCtas;
  const uint32_t direct_eff_max = (max_ctas_u32 > 0u) ? max_ctas_u32 : default_direct_cap;

  // Path A: 1-pass Direct Symmetric Output Hardware Multicast (`out_q_mc_ptr != 0`).
  if (use_direct_mc) {
    const uint32_t cap_ctas =
        (max_ctas_u32 > 0u && max_ctas_u32 < sm_count) ? max_ctas_u32 : sm_count;
    if (idx_mode == 0) {
      const uint64_t total_q_packs = static_cast<uint64_t>(base.num_rows) * base.q_packs;
      const uint64_t sectors = (total_q_packs + 31ull) >> 5;
      const uint32_t grid_ctas =
          static_cast<uint32_t>(sectors < cap_ctas ? (sectors > 0ull ? sectors : 1ull) : cap_ctas);
      dispatch_direct_mc<void>(base, world_size, grid_ctas, stream);
    } else {
      const uint32_t grid_ctas = (base.num_rows < cap_ctas) ? base.num_rows : cap_ctas;
      const uint64_t row_off =
          (idx_mode == 1) ? (static_cast<uint64_t>(rank) * static_cast<uint64_t>(base.num_rows))
                          : 0ull;
      if (idx_is_i64) {
        base.dst_idx_ptr = static_cast<const int64_t*>(dst_idx.data_ptr()) + row_off;
        dispatch_direct_mc<int64_t>(base, world_size, grid_ctas, stream);
      } else {
        base.dst_idx_ptr = static_cast<const int32_t*>(dst_idx.data_ptr()) + row_off;
        dispatch_direct_mc<int32_t>(base, world_size, grid_ctas, stream);
      }
    }
    return;
  }

  const uint64_t row_packed_bytes =
      (static_cast<uint64_t>(base.q_packs) + static_cast<uint64_t>(base.sf_row_packs)) * 16ull;
  const uint64_t idx_extra_bytes =
      (idx_mode == 2)
          ? (static_cast<uint64_t>(world_size) * ((static_cast<uint64_t>(P64) + 3ull) >> 2) * 16ull)
          : 0ull;
  const uint64_t total_packed_bytes =
      static_cast<uint64_t>(M64) * row_packed_bytes + idx_extra_bytes;

  // Large path (total_packed_bytes > stage_bytes, stage_bytes >= 1 MiB):
  //   - mc_base != 0: 1-Hop Latin-Square Pipelined TMA (planar [Q, SF] per slot)
  //   - mc_base == 0: 2-Lane Pipelined TMA Ring (planar [Q, SF] per slot)
  if (static_cast<uint64_t>(stage_bytes) >= kLargeMinStageBytes &&
      total_packed_bytes > static_cast<uint64_t>(stage_bytes)) {
    const uint32_t large_ctas =
        (max_ctas_u32 > 0u && max_ctas_u32 < kLargeCtas) ? max_ctas_u32 : kLargeCtas;
    const uint64_t cta_cap_packs =
        ((2ull * base.stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
    const uint64_t cta_cap_bytes = cta_cap_packs * 16ull;
    const uint64_t max_cta_rows =
        (static_cast<uint64_t>(base.num_rows) + large_ctas - 1ull) / large_ctas;
    const uint64_t row_slot_bytes =
        static_cast<uint64_t>(base.K) + ((static_cast<uint64_t>(base.G) + 15ull) & ~15ull);
    const uint64_t min_slot_bytes = (row_slot_bytes + 255ull) & ~255ull;

    if (base.mc_base != 0u) {
      bool fuse_local_idx = false;
      uint64_t idx_rank_stride = 0ull;
      uint64_t idx_region_bytes = 0ull;
      if (idx_mode == 2) {
        idx_rank_stride = ((max_cta_rows * 4ull) + 127ull) & ~127ull;
        idx_region_bytes =
            ((idx_rank_stride * static_cast<uint64_t>(world_size)) + 255ull) & ~255ull;
        if (idx_region_bytes + kMcSlots * min_slot_bytes <= cta_cap_bytes) {
          fuse_local_idx = true;
        } else {
          idx_rank_stride = 0ull;
          idx_region_bytes = 0ull;
        }
      }

      const uint64_t data_avail_bytes = cta_cap_bytes - idx_region_bytes;
      const uint64_t max_slot_bytes = (data_avail_bytes / kMcSlots) & ~255ull;
      if (min_slot_bytes <= max_slot_bytes) {
        const uint64_t eff_slot_bytes =
            max_slot_bytes < kMcTargetSlotBytes ? max_slot_bytes : kMcTargetSlotBytes;
        const uint64_t max_rows_per_wave =
            (eff_slot_bytes >= row_slot_bytes) ? (eff_slot_bytes / row_slot_bytes) : 1ull;
        uint64_t waves = (max_cta_rows + max_rows_per_wave - 1ull) / max_rows_per_wave;
        if (waves < 1ull) waves = 1ull;
        uint64_t wave_rows = (max_cta_rows + waves - 1ull) / waves;
        auto calc_slot_stride = [&](uint64_t wr) -> uint64_t {
          const uint64_t qb = wr * static_cast<uint64_t>(base.K);
          const uint64_t sfb = (wr * static_cast<uint64_t>(base.G) + 15ull) & ~15ull;
          return (qb + sfb + 255ull) & ~255ull;
        };
        uint64_t slot_stride = calc_slot_stride(wave_rows);
        while (slot_stride > max_slot_bytes) {
          ++waves;
          wave_rows = (max_cta_rows + waves - 1ull) / waves;
          slot_stride = calc_slot_stride(wave_rows);
        }

        Mxfp8AgParams mp = base;
        mp.waves = static_cast<uint32_t>(waves);
        mp.wave_rows = static_cast<uint32_t>(wave_rows);
        mp.slot_stride_bytes = slot_stride;

        if (idx_mode == 0) {
          dispatch_mc<void>(mp, world_size, large_ctas, stream);
          return;
        }
        if (idx_mode == 1) {
          mp.dst_idx_ptr = dst_idx.data_ptr();
          if (idx_is_i64) dispatch_mc<int64_t>(mp, world_size, large_ctas, stream);
          else dispatch_mc<int32_t>(mp, world_size, large_ctas, stream);
          return;
        }
        if (fuse_local_idx) {
          mp.local_idx_ptr = dst_idx.data_ptr();
          mp.local_idx_is_i64 = idx_is_i64 ? 1u : 0u;
          mp.mc_idx_region_bytes = idx_region_bytes;
          mp.mc_idx_rank_stride_bytes = static_cast<uint32_t>(idx_rank_stride);
          dispatch_mc<int32_t>(mp, world_size, large_ctas, stream);
          return;
        }
        if (idx_is_i64) {
          dispatch_gather_idx_direct<int64_t>(
              base, static_cast<const int64_t*>(dst_idx.data_ptr()),
              static_cast<int32_t*>(idx_ws.data_ptr()), base.num_rows, world_size, direct_eff_max,
              stream);
        } else {
          dispatch_gather_idx_direct<int32_t>(
              base, static_cast<const int32_t*>(dst_idx.data_ptr()),
              static_cast<int32_t*>(idx_ws.data_ptr()), base.num_rows, world_size, direct_eff_max,
              stream);
        }
        mp.dst_idx_ptr = idx_ws.data_ptr();
        dispatch_mc<int32_t>(mp, world_size, large_ctas, stream);
        return;
      }
    } else {
      const uint64_t cta_avail_bytes = (cta_cap_bytes - kRingCtaFlagBytes) & ~255ull;
      const uint64_t max_slot_bytes = (cta_avail_bytes / 4ull) & ~255ull;
      const uint64_t target_slot_bytes =
          max_slot_bytes < kRingTargetSlotBytes ? max_slot_bytes : kRingTargetSlotBytes;

      if (min_slot_bytes <= max_slot_bytes) {
        const uint64_t max_rows_per_lane =
            (target_slot_bytes >= row_slot_bytes) ? (target_slot_bytes / row_slot_bytes) : 1ull;
        uint64_t waves =
            (max_cta_rows + 2ull * max_rows_per_lane - 1ull) / (2ull * max_rows_per_lane);
        if (waves < 1ull) waves = 1ull;
        uint64_t lane_rows = (max_cta_rows + 2ull * waves - 1ull) / (2ull * waves);
        auto calc_slot_stride = [&](uint64_t lr) -> uint64_t {
          const uint64_t qb = lr * static_cast<uint64_t>(base.K);
          const uint64_t sfb = (lr * static_cast<uint64_t>(base.G) + 15ull) & ~15ull;
          return (qb + sfb + 255ull) & ~255ull;
        };
        uint64_t slot_stride = calc_slot_stride(lane_rows);
        while (slot_stride > max_slot_bytes) {
          ++waves;
          lane_rows = (max_cta_rows + 2ull * waves - 1ull) / (2ull * waves);
          slot_stride = calc_slot_stride(lane_rows);
        }

        Mxfp8AgParams rp = base;
        rp.waves = static_cast<uint32_t>(waves);
        rp.wave_rows = static_cast<uint32_t>(lane_rows);
        rp.slot_stride_bytes = slot_stride;

        if (idx_mode == 0) {
          dispatch_ring<void>(rp, world_size, large_ctas, stream);
          return;
        }
        if (idx_mode == 1) {
          rp.dst_idx_ptr = dst_idx.data_ptr();
          if (idx_is_i64) dispatch_ring<int64_t>(rp, world_size, large_ctas, stream);
          else dispatch_ring<int32_t>(rp, world_size, large_ctas, stream);
          return;
        }
        const uint64_t cta_idx_cap_u32 =
            ((cta_avail_bytes / static_cast<uint64_t>(world_size)) / 4ull) & ~31ull;
        if (max_cta_rows <= cta_idx_cap_u32) {
          rp.dst_idx_ptr = idx_ws.data_ptr();
          rp.local_idx_ptr = dst_idx.data_ptr();
          rp.local_idx_is_i64 = idx_is_i64 ? 1u : 0u;
          dispatch_ring<int32_t>(rp, world_size, large_ctas, stream);
          return;
        }
        if (idx_is_i64) {
          dispatch_gather_idx_direct<int64_t>(
              base, static_cast<const int64_t*>(dst_idx.data_ptr()),
              static_cast<int32_t*>(idx_ws.data_ptr()), base.num_rows, world_size, direct_eff_max,
              stream);
        } else {
          dispatch_gather_idx_direct<int32_t>(
              base, static_cast<const int32_t*>(dst_idx.data_ptr()),
              static_cast<int32_t*>(idx_ws.data_ptr()), base.num_rows, world_size, direct_eff_max,
              stream);
        }
        rp.dst_idx_ptr = idx_ws.data_ptr();
        dispatch_ring<int32_t>(rp, world_size, large_ctas, stream);
        return;
      }
    }
  }

  // Direct 3-Stage Lamport path (<= stage_bytes, or tiny stage_bytes row-chunked).
  // Per-rank local indices (idx_mode == 2) are fused directly inside the single Direct launch!
  if (idx_mode == 0) {
    dispatch_direct<0, void>(base, world_size, direct_eff_max, stream);
  } else if (idx_mode == 1) {
    base.dst_idx_ptr = dst_idx.data_ptr();
    if (idx_is_i64) dispatch_direct<1, int64_t>(base, world_size, direct_eff_max, stream);
    else dispatch_direct<1, int32_t>(base, world_size, direct_eff_max, stream);
  } else {
    base.local_idx_ptr = dst_idx.data_ptr();
    if (idx_is_i64) dispatch_direct<2, int64_t>(base, world_size, direct_eff_max, stream);
    else dispatch_direct<2, int32_t>(base, world_size, direct_eff_max, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportAllGatherMxfp8);
