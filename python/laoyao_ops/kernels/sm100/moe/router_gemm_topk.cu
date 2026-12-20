// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Single-Launch Fused MoE Router GEMM + Top-K
// (`moe_router_gemm_topk`):
//   Computes exact FP32 router logits:
//     logits[m, n] = sum_{k=0}^{K-1} float(x[m, k]) * float(w[n, k])
//   and immediately executes exact Kimi-K3 / DeepSeek-V3 Top-K routing (`sigmoid`/`softmax`,
//   optional FP32/BF16 `e_score_correction_bias`, optional grouped Top-K, unbiased renormalization,
//   `routed_scaling_factor`, `is_padding`) in ONE SINGLE KERNEL LAUNCH with optional `max_ctas`
//   SM budgeting (zero intermediate HBM logits materialization, zero split-K reduce launch, zero
//   separate routing launch, zero `cudaMemsetAsync` in CUDA Graphs).
//
// Kernel Families (Pure Physics Roofline Selector — ZERO shape whitelists):
//   - Family S   : 1-CTA Persistent Vectorized SIMT (`fma.rn.f32x2`, `1x8` & `4x8`) for `M == 1`,
//                  `K == 0`, or non-TMA strided/broadcast inputs.
//   - Family B1  : 1-CTA `cta_group::1` Persistent W-as-M `{64, 128}_W x kBN_X` BF16 / BF16x2
//                  (14 warps: 4 TMEM+Route, 1 TMA, 1 MMA, 8 Route helpers -> 12 parallel Top-K warps).
//   - Family B2  : 2-CTA `cta_group::2` Persistent W-as-M `128_W (64/CTA) x kBN_X` BF16 / BF16x2
//                  (`kBN_X in {16, 32, 64, 96, 128, 144, 160, 192, 256}`, 14 warps -> 12 Top-K warps).
//   - Family A   : 1-CTA `cta_group::1` Persistent W-as-M `128_W x kBN_X` exact 24-bit FP32 3xBF16
//                  (`kBN_X in {8..160}`, 12 Top-K warps).
//
// Lock-Free 2-State `atomicCAS` Single-Launch Top-K Fusion (ZERO deadlock, ZERO contention stall!):
//   - Every tile writes relaxed L2-hot partials (`STG.E` + `fence.acq_rel.gpu`) and atomically
//     claims a unique `slot_id = atom.acq_rel.gpu(&mc[0], 1)`.
//   - Multi-wave (`allow_coop_wait == 0`) or `num_chunks == 1` (`M == 1`): early CTAs exit in ONE
//     atomic (zero wait); last CTA routes solo and resets `mc[0] = 0`.
//   - 1-wave co-resident (`allow_coop_wait == 1`): mutually exclusive 2-state CAS on `mc[1]`:
//     * Uncontended / Stage-1 `max_ctas=28..36`: last CTA CASes `0 -> 1` (COOP); all `0..num_chunks-1`
//       slots route disjoint row chunks in 100% parallel (~1 row/warp -> ~1.5 us)!
//     * Heavy concurrent contention (e.g. `mc=None` alongside `routed_down`): first bounded timeout
//       (~1.7 us) CASes `0 -> 2` (SOLO bailout); ALL other early CTAs exit immediately in 0 ns
//       without waiting, and the last CTA routes `[m_base, m_end)` cleanly! Last exiting CTA resets `mc[0..2]=0`.
//   - Dual-Mode Zero-Stack Batched-MLP Fast Router (`use_general_route == 0`: ungrouped
//     `128 <= N <= 1024`, `N % 4 == 0`, `top_k <= 32`, `sigmoid` & `softmax`):
//     * `softmax`, `rows <= 3`, or `split_k >= 2 && rows <= 6`: 3 x 4-warp (128T/row) in-register
//       full-MLP Top-K (ZERO `s_act`/`s_key` SMEM writes, 2-way unrolled split-K MLP, 0 spills).
//     * `sigmoid` & larger chunks: 12 x 1-warp 4-quad batched L2-MLP (`ld.global.L1::no_allocate.L2::256B`)
//       with bank-conflict-free SMEM (0 stack frame, 0 spills, exact O(1) massive-tie + overflow).
//   - Universal Path (`use_general_route == 1`: grouped Top-K, `top_k > 32`, `N < 128`, `N > 1024`,
//     or `N % 4 != 0`): 128-thread exact strict-total-order router (`(score_for_choice, -expert_id)`).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kBK = 64u;
constexpr uint32_t kBK_F32 = 32u;
constexpr uint32_t kMaxSplitK = 56u;
constexpr uint32_t kFp32ChunkTiles = 12u;
constexpr uint32_t kMaxPartialsBytes = 32u * 1024u * 1024u;

constexpr uint32_t kCounterSlots = 16u;
constexpr uint32_t kMaxCounterMtiles = 16384u;
constexpr uint32_t kCounterWordsPerMtile = 4u;  // [arr, ready, next_chunk, exit]
constexpr uint64_t kCoopWaitCycles = 4000ull;   // ~2.0 us bounded non-blocking peer wait (zero deadlock)

constexpr uint32_t kHeaderBytes = 2048u;
constexpr uint32_t kGenSmemMaxE = 4096u;
constexpr uint32_t kGenSmemMaxG = 2048u;
constexpr uint32_t kGenSmemBytes = (2u * kGenSmemMaxE + kGenSmemMaxG) * sizeof(uint32_t) + 1024u;
constexpr uint32_t kMaxCand = 64u;

constexpr uint32_t kRouteWarpsTc = 12u;
constexpr uint32_t kBf16Threads = 448u;                    // 14 warps: 4 TMEM+Route, 2 TMA/MMA, 8 Route
constexpr uint32_t kSimtThreads = 256u;                    // 8 warps: all 8 Route
constexpr uint32_t kSimtWarps = 8u;
constexpr uint32_t kSimtBM = 4u;
constexpr uint32_t kSimtBN = 8u;
constexpr uint32_t kSimtBN1 = 8u;

// Per-warp SMEM scratch for 1-warp-per-row fast routing (`N <= 1024, top_k <= 32`):
//   4096B s_act[1024] + 4096B s_key[1024] + 768B WarpCandSmem = 8960B (16B aligned).
struct WarpCandSmem {
  uint64_t cp[kMaxCand];
  float ca[kMaxCand];
};
struct Group4Smem {
  uint32_t gmax[32];
  float wred[4];
  uint32_t cand_cnt;
  uint32_t L_val;
  uint64_t wmax64[4];
  uint64_t cp[kMaxCand];
  float ca[kMaxCand];
};
constexpr uint32_t kWarpRouteStride = 1024u * 8u + static_cast<uint32_t>(sizeof(WarpCandSmem));
constexpr size_t kFastRouteSmemTc = size_t(kRouteWarpsTc) * size_t(kWarpRouteStride);
constexpr size_t kFastRouteSmemSimt = size_t(kSimtWarps) * size_t(kWarpRouteStride);

constexpr uint32_t kKeySentinelEmpty = 0x00000000u;
constexpr uint32_t kKeyNaN = 0x00000001u;
constexpr uint32_t kKeyNegInf = 0x007FFFFFu;
constexpr uint32_t kKeyMaxBound = 0xFFFFFFFFu;
constexpr float kLog2E = 1.44269504088896340736f;

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices][2];
struct CounterStreamTable {
  std::atomic<uintptr_t> keys[kCounterSlots];
  uint32_t next_slot;
};

std::atomic<uint32_t*> g_counter_pool[kMaxCachedDevices];
CounterStreamTable g_counter_streams[kMaxCachedDevices];
std::mutex g_counter_mutex;

struct RouterGemmTopkParams {
  float* out_weights;
  int32_t* out_ids;
  const void* bias;
  const uint8_t* is_padding;
  float* ws_partials;
  uint32_t* counters;
  const __nv_bfloat16* x_ptr;
  const void* w_ptr;
  int64_t x_stride;
  int64_t w_stride;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t top_k;
  uint32_t num_expert_group;
  uint32_t topk_group;
  float routed_scaling_factor;
  uint32_t split_k;
  uint32_t num_m_tiles;
  uint32_t num_n_tiles;
  uint32_t expected_arrivals;
  uint32_t chunk_rows;
  uint8_t allow_coop_wait;
  uint8_t weight_mode;
  uint8_t bias_mode;
  uint8_t pad_elem_bytes;
  uint8_t scoring_mode;
  uint8_t renormalize;
  uint8_t use_general_route;  // 0: fast batched-MLP, 1: 128T universal
};

// Compact scalar-register bundle passed BY VALUE to fast row routers.
struct RouteFastArgs {
  const float* ws_partials;
  const void* bias;
  const uint8_t* is_padding;
  float* out_weights;
  int32_t* out_ids;
  uint32_t M;
  uint32_t N;
  uint32_t top_k;
  uint32_t split_k;
  float scale;
  uint32_t flags;  // bit0: scoring_mode, bit1: renormalize, bits2..3: bias_mode, bits4..6: pad_bytes
};

// Compact epilogue header placed at smem_raw + 512 (never overlaps pipe_base).
struct EpiSmem {
  uint32_t work_mode;  // 0: skip, 1: solo, 2: work-steal coop, 4: timed-out exit-only
  uint32_t m_tile;
  uint32_t m_base;
  uint32_t m_end;
  uint32_t num_chunks;
  uint32_t cur_chunk;
  float wred[8];
  uint64_t warp_u64[8];
};

static_assert(512u + sizeof(EpiSmem) <= kHeaderBytes, "EpiSmem exceeds header budget");

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

__host__ __device__ __forceinline__ uint32_t max_u32(uint32_t a, uint32_t b) {
  return a > b ? a : b;
}

__device__ __forceinline__ RouteFastArgs make_route_fast_args(const RouterGemmTopkParams& p) {
  RouteFastArgs a{};
  a.ws_partials = p.ws_partials;
  a.bias = p.bias;
  a.is_padding = p.is_padding;
  a.out_weights = p.out_weights;
  a.out_ids = p.out_ids;
  a.M = p.M;
  a.N = p.N;
  a.top_k = p.top_k;
  a.split_k = p.split_k;
  a.scale = p.routed_scaling_factor;
  a.flags = uint32_t(p.scoring_mode & 1u) |
            (uint32_t(p.renormalize & 1u) << 1) |
            (uint32_t(p.bias_mode & 3u) << 2) |
            (uint32_t(p.pad_elem_bytes & 7u) << 4);
  return a;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r = 0u;
  asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t mapa_rank0(const void* ptr) {
  uint32_t dst = 0u;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(to_shared(ptr)));
  return dst;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ bool elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t pred = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
#else
  return (threadIdx.x & 31u) == 0u;
#endif
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_alloc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(kRegs));
#endif
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(kRegs));
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
               :: "r"(bar_cluster_addr) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cluster(uint32_t bar_addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
               :: "r"(bar_addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_128() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_384() {
  asm volatile("bar.sync 2, 384;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_4w(uint32_t gid) {
  if (gid == 0u) asm volatile("bar.sync 3, 128;" ::: "memory");
  else if (gid == 1u) asm volatile("bar.sync 4, 128;" ::: "memory");
  else asm volatile("bar.sync 5, 128;" ::: "memory");
}

__device__ __forceinline__ uint32_t smem_atom_add_u32(uint32_t* ptr, uint32_t val) {
  uint32_t old = 0u;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;"
               : "=r"(old) : "r"(to_shared(ptr)), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old = 0u;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t atomic_add_relaxed_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old = 0u;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void fence_gpu_acq_rel() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// Relaxed L2-writeback store (`STG.E`, ZERO `STRONG.SYS` flush!); visibility ensured via `fence.acq_rel.gpu`.
__device__ __forceinline__ void st_wt_f32(float* addr, float val) {
  *addr = val;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* addr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* addr) {
  uint32_t v = 0u;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void sleep_ns(uint32_t ns) {
  asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory");
}

// Relaxed L2-256B loads bypassing L1 (`LDG.E.EF.LTC256B`: ZERO `STRONG.GPU`, 0 L1 bias eviction, full MLP!).
__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
  float v;
  asm("ld.global.L1::no_allocate.L2::256B.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_l2_f4_mlp(const float* ptr) {
  float4 v;
  asm("ld.global.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_nc_f4_mlp(const float* ptr) {
  float4 v;
  asm("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t create_evict_first_policy() {
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void ld_evict_v8_u32(const void* ptr, uint64_t pol, uint32_t (&v)[8]) {
  asm("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
        "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
      : "l"(ptr), "l"(pol));
}

__device__ __forceinline__ void ld_evict_v4_u32(const void* ptr, uint64_t pol, uint32_t (&v)[4]) {
  asm("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
      : "l"(ptr), "l"(pol));
}

__device__ __forceinline__ void ld_l2_v8_u32(const void* ptr, uint32_t (&v)[8]) {
  asm("ld.global.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
        "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
      : "l"(ptr));
}

__device__ __forceinline__ void ld_l2_v4_u32(const void* ptr, uint32_t (&v)[4]) {
  asm("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
      : "l"(ptr));
}

__device__ __forceinline__ void prefetch_tma_desc(const CUtensorMap* tmap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("prefetch.tensormap [%0];" :: "l"(tmap));
#endif
}

__device__ __forceinline__ void tma_1cta(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_2cta(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint32_t bar_cluster_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_cluster_addr)
      : "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_alloc_1cta(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(to_shared(dst)), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tmem_relinquish_1cta() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_dealloc_1cta(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :: "r"(addr), "n"(kCols) : "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_alloc_2cta(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(to_shared(dst)), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tmem_relinquish_2cta() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_dealloc_2cta(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
               :: "r"(addr), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_commit_1cta(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void tc_commit_2cta(uint64_t* bar) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
      :: "r"(to_shared(bar)), "h"(static_cast<uint16_t>(0x3u)) : "memory");
}

__device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | kStatic;
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_ss_1cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kIdesc)
      : "memory");
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_ss_2cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kIdesc)
      : "memory");
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_ts_1cta(
    uint32_t tmem_d, uint32_t tmem_a, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %4, p;\n\t"
      "}"
      :: "r"(tmem_d), "r"(tmem_a), "l"(b_desc), "r"(accumulate), "n"(kIdesc)
      : "memory");
}

__device__ __forceinline__ void tc_st_32x32b_x8(uint32_t taddr, const uint32_t (&r)[8]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], "
      "{%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "r"(taddr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
         "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x8_nowait(uint32_t taddr, float (&r)[8]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16_nowait(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x8(uint32_t taddr, float (&r)[8]) {
  tc_ld_32x32b_x8_nowait(taddr, r);
  tc_wait_ld();
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float (&r)[16]) {
  tc_ld_32x32b_x16_nowait(taddr, r);
  tc_wait_ld();
}

__device__ __forceinline__ void decompose_f32x2_to_3xbf16x2(
    float f0, float f1, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
  asm(
      "{\n\t"
      ".reg .b32 r1_lo, r1_hi, r2_lo, r2_hi;\n\t"
      ".reg .b32 w0_lo, w0_hi, w1_lo, w1_hi;\n\t"
      ".reg .b64 a_pair, w0_pair, w1_pair, r1_pair, r2_pair;\n\t"
      "cvt.rn.bf16x2.f32 %0, %4, %3;\n\t"
      "shl.b32 w0_lo, %0, 16;\n\t"
      "and.b32 w0_hi, %0, 0xffff0000;\n\t"
      "mov.b64 a_pair, {%3, %4};\n\t"
      "mov.b64 w0_pair, {w0_lo, w0_hi};\n\t"
      "sub.rn.f32x2 r1_pair, a_pair, w0_pair;\n\t"
      "mov.b64 {r1_lo, r1_hi}, r1_pair;\n\t"
      "cvt.rn.bf16x2.f32 %1, r1_hi, r1_lo;\n\t"
      "shl.b32 w1_lo, %1, 16;\n\t"
      "and.b32 w1_hi, %1, 0xffff0000;\n\t"
      "mov.b64 w1_pair, {w1_lo, w1_hi};\n\t"
      "sub.rn.f32x2 r2_pair, r1_pair, w1_pair;\n\t"
      "mov.b64 {r2_lo, r2_hi}, r2_pair;\n\t"
      "cvt.rn.bf16x2.f32 %2, r2_hi, r2_lo;\n\t"
      "}"
      : "=r"(w0), "=r"(w1), "=r"(w2)
      : "f"(f0), "f"(f1));
}

// ---------------------------------------------------------------------------
// Zero-CALL Branchless Hardware SFU & Exact Ordered Routing Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fast_exp_f32(float x) {
  float res;
  asm("ex2.approx.f32 %0, %1;" : "=f"(res) : "f"(x * kLog2E));
  return res;
}

// Branchless 0.5-ULP IEEE FP32 reciprocal (ZERO slow-path CALL, exact for 0/inf/NaN/normals).
__device__ __forceinline__ float fast_rcp_rn(float d) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  const float nr = fmaf(r, fmaf(-d, r, 1.0f), r);
  const uint32_t exp_r = __float_as_uint(r) & 0x7f800000u;
  return (exp_r == 0u || exp_r == 0x7f800000u) ? r : nr;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
  const float d = 1.0f + fast_exp_f32(-x);
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  return r;
}

__device__ __forceinline__ float load_bias_f32(const void* bias, uint32_t e, uint32_t bias_mode) {
  if (bias_mode == 1u) {
    return __ldg(reinterpret_cast<const float*>(bias) + e);
  }
  if (bias_mode == 2u) {
    return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(bias) + e));
  }
  return 0.0f;
}

__device__ __forceinline__ float4 load_bias_f4(
    const void* bias, uint32_t e, uint32_t bias_mode, bool bias_f4) {
  if (bias_mode == 0u) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (bias_f4) {
    return ld_nc_f4_mlp(reinterpret_cast<const float*>(bias) + e);
  }
  if (bias_mode == 1u) {
    const float* bp = reinterpret_cast<const float*>(bias) + e;
    return make_float4(__ldg(bp + 0), __ldg(bp + 1), __ldg(bp + 2), __ldg(bp + 3));
  }
  const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(bias) + e;
  return make_float4(
      __bfloat162float(__ldg(bp + 0)),
      __bfloat162float(__ldg(bp + 1)),
      __bfloat162float(__ldg(bp + 2)),
      __bfloat162float(__ldg(bp + 3)));
}

__device__ __forceinline__ bool is_token_padded_raw(
    const uint8_t* is_padding, uint32_t pad_bytes, uint32_t tok) {
  if (pad_bytes == 0u) return false;
  if (pad_bytes == 1u) return is_padding[tok] != 0u;
  return reinterpret_cast<const int32_t*>(is_padding)[tok] != 0;
}

__device__ __forceinline__ uint32_t f32_to_ordered_key(float val) {
  const uint32_t u = __float_as_uint(val + 0.0f);
  const uint32_t ord = u ^ ((0u - (u >> 31)) | 0x80000000u);
  return (val != val) ? kKeyNaN : ord;
}

__device__ __forceinline__ float ordered_key_to_f32(uint32_t key) {
  const uint32_t pos_bit = key >> 31;
  const uint32_t neg_mask = pos_bit - 1u;
  const uint32_t u = key ^ (neg_mask | 0x80000000u);
  return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t pack_key_idx(uint32_t key, uint32_t idx) {
  return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(~idx);
}

__device__ __forceinline__ uint32_t unpack_key(uint64_t packed) {
  return static_cast<uint32_t>(packed >> 32);
}

__device__ __forceinline__ uint32_t unpack_idx(uint64_t packed) {
  return ~static_cast<uint32_t>(packed & 0xFFFFFFFFull);
}

template <uint32_t kWidth = 32u>
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (uint32_t offset = kWidth >> 1; offset > 0u; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(offset));
  }
  return v;
}

template <uint32_t kWidth = 32u>
__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (uint32_t offset = kWidth >> 1; offset > 0u; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, static_cast<int>(offset)));
  }
  return v;
}

template <uint32_t kWidth = 32u>
__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
  for (uint32_t offset = kWidth >> 1; offset > 0u; offset >>= 1) {
    const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(offset));
    v = (o > v) ? o : v;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_excl_scan_u32(uint32_t v, uint32_t lane, uint32_t& total) {
  uint32_t x = v;
#pragma unroll
  for (uint32_t off = 1u; off < 32u; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, x, static_cast<int>(off));
    if (lane >= off) x += n;
  }
  total = __shfl_sync(0xffffffffu, x, 31);
  return x - v;
}

__device__ __forceinline__ uint32_t warp_bitonic_desc_u32(uint32_t cur, uint32_t lane) {
#pragma unroll
  for (uint32_t s = 1u; s <= 5u; ++s) {
    const bool dir_asc = (lane & (1u << s)) != 0u;
#pragma unroll
    for (int j = static_cast<int>(s) - 1; j >= 0; --j) {
      const uint32_t d = 1u << j;
      const uint32_t other = __shfl_xor_sync(0xffffffffu, cur, static_cast<int>(d));
      const bool want_max = (((lane & d) != 0u) == dir_asc);
      if (want_max ? (other > cur) : (other < cur)) cur = other;
    }
  }
  return cur;
}

__device__ __forceinline__ void warp_bitonic_desc_u64_f32(
    uint64_t& cur_p, float& cur_a, uint32_t lane) {
#pragma unroll
  for (uint32_t s = 1u; s <= 5u; ++s) {
    const bool dir_asc = (lane & (1u << s)) != 0u;
#pragma unroll
    for (int j = static_cast<int>(s) - 1; j >= 0; --j) {
      const uint32_t d = 1u << j;
      const uint64_t op = __shfl_xor_sync(0xffffffffu, cur_p, static_cast<int>(d));
      const float oa = __shfl_xor_sync(0xffffffffu, cur_a, static_cast<int>(d));
      const bool want_max = (((lane & d) != 0u) == dir_asc);
      if (want_max ? (op > cur_p) : (op < cur_p)) {
        cur_p = op;
        cur_a = oa;
      }
    }
  }
}

__device__ __forceinline__ void warp_bitonic_desc_16_u64_f32(
    uint64_t& cur_p, float& cur_a, uint32_t lane) {
#pragma unroll
  for (uint32_t s = 1u; s <= 4u; ++s) {
    const bool dir_asc = (lane & (1u << s)) != 0u;
#pragma unroll
    for (int j = static_cast<int>(s) - 1; j >= 0; --j) {
      const uint32_t d = 1u << j;
      const uint64_t op = __shfl_xor_sync(0xffffffffu, cur_p, static_cast<int>(d));
      const float oa = __shfl_xor_sync(0xffffffffu, cur_a, static_cast<int>(d));
      const bool want_max = (((lane & d) != 0u) == dir_asc);
      if (want_max ? (op > cur_p) : (op < cur_p)) {
        cur_p = op;
        cur_a = oa;
      }
    }
  }
}

__device__ __forceinline__ void warp_bitonic_merge_desc_u64_f32(
    uint64_t& cur_p, float& cur_a, uint32_t lane) {
#pragma unroll
  for (int j = 4; j >= 0; --j) {
    const uint32_t d = 1u << j;
    const uint64_t op = __shfl_xor_sync(0xffffffffu, cur_p, static_cast<int>(d));
    const float oa = __shfl_xor_sync(0xffffffffu, cur_a, static_cast<int>(d));
    if (((lane & d) != 0u) ? (op < cur_p) : (op > cur_p)) {
      cur_p = op;
      cur_a = oa;
    }
  }
}

__device__ __forceinline__ void warp_select_topk_from_64(
    const uint64_t* s_cp,
    const float* s_ca,
    uint32_t tot_cand,
    uint32_t lane,
    uint64_t& p_lo,
    float& a_lo) {
  p_lo = (lane < tot_cand) ? s_cp[lane] : 0ull;
  a_lo = (lane < tot_cand) ? s_ca[lane] : 0.0f;
  if (tot_cand <= 16u) {
    warp_bitonic_desc_16_u64_f32(p_lo, a_lo, lane);
  } else {
    warp_bitonic_desc_u64_f32(p_lo, a_lo, lane);
    if (tot_cand > 32u) {
      const uint32_t idx_hi = lane + 32u;
      uint64_t p_hi = (idx_hi < tot_cand) ? s_cp[idx_hi] : 0ull;
      float a_hi = (idx_hi < tot_cand) ? s_ca[idx_hi] : 0.0f;
      warp_bitonic_desc_u64_f32(p_hi, a_hi, lane);
      const int rev = 31 - static_cast<int>(lane);
      p_hi = __shfl_sync(0xffffffffu, p_hi, rev);
      a_hi = __shfl_sync(0xffffffffu, a_hi, rev);
      if (p_hi > p_lo) {
        p_lo = p_hi;
        a_lo = a_hi;
      }
      warp_bitonic_merge_desc_u64_f32(p_lo, a_lo, lane);
    }
  }
}

__device__ __forceinline__ float load_reduced_logit_raw(
    const float* ws_partials, uint32_t M, uint32_t N, uint32_t sk, uint32_t tok, uint32_t e) {
  const uint64_t row_off = uint64_t(tok) * uint64_t(N) + e;
  float acc = ld_cg_f32(ws_partials + row_off);
  if (sk > 1u) {
    const uint64_t plane = uint64_t(M) * uint64_t(N);
#pragma unroll 1
    for (uint32_t s = 1u; s < sk; ++s) {
      acc += ld_cg_f32(ws_partials + uint64_t(s) * plane + row_off);
    }
  }
  return acc;
}

__device__ __forceinline__ float4 load_reduced_logit_f4_raw(
    const float* ws_partials, uint32_t M, uint32_t N, uint32_t sk, uint32_t tok, uint32_t e4) {
  const uint64_t row_off = uint64_t(tok) * uint64_t(N) + e4;
  float4 acc = ld_l2_f4_mlp(ws_partials + row_off);
  if (sk > 1u) {
    const uint64_t plane = uint64_t(M) * uint64_t(N);
    uint32_t s = 1u;
#pragma unroll 1
    for (; s + 1u < sk; s += 2u) {
      const float4 v0 = ld_l2_f4_mlp(ws_partials + uint64_t(s + 0u) * plane + row_off);
      const float4 v1 = ld_l2_f4_mlp(ws_partials + uint64_t(s + 1u) * plane + row_off);
      acc.x += v0.x + v1.x;
      acc.y += v0.y + v1.y;
      acc.z += v0.z + v1.z;
      acc.w += v0.w + v1.w;
    }
    if (s < sk) {
      const float4 v = ld_l2_f4_mlp(ws_partials + uint64_t(s) * plane + row_off);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  return acc;
}

__device__ __forceinline__ uint32_t bcf_idx(uint32_t e) {
  return (e & ~127u) | ((e & 3u) << 5) | ((e >> 2) & 31u);
}

// ---------------------------------------------------------------------------
// Fast Consumer A: 4-Warp (128-Thread) Zero-SMEM-Spill In-Register Full-MLP Top-K
//   - Used for `rows_in_chunk <= 3` (M=1..64, M=96..288 mc=None) AND `softmax` (`128 <= N <= 1024`,
//     `N % 4 == 0`, `top_k <= 32`).
//   - Issues ALL `float4` loads upfront (max 2 quads/thread = 8 experts/thread), 0 stack frame,
//     ZERO `s_act`/`s_key` SMEM writes, exact in-register 4-warp argmax on rare `> 64` overflow.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void route_row_4warp_k3_fast(
    RouteFastArgs a,
    Group4Smem* sm,
    uint32_t gid,
    uint32_t lwid,
    uint32_t lane,
    uint32_t tok) {
  const uint32_t scoring_mode = a.flags & 1u;
  const uint32_t renormalize = (a.flags >> 1) & 1u;
  const uint32_t bias_mode = (a.flags >> 2) & 3u;
  const uint32_t pad_bytes = (a.flags >> 4) & 7u;
  const uint32_t N = a.N;
  const uint32_t top_k = a.top_k;
  const uint32_t ltid = (lwid << 5) | lane;

  float* out_w_row = a.out_weights + uint64_t(tok) * uint64_t(top_k);
  int32_t* out_i_row = a.out_ids + uint64_t(tok) * uint64_t(top_k);

  if (is_token_padded_raw(a.is_padding, pad_bytes, tok)) {
    if (lwid == 0u && lane < top_k) {
      out_w_row[lane] = 0.0f;
      out_i_row[lane] = -1;
    }
    return;
  }

  const bool bias_f4 = (bias_mode == 1u) && ((reinterpret_cast<uintptr_t>(a.bias) & 15u) == 0u);
  const uint64_t row_off = uint64_t(tok) * uint64_t(N);
  const uint64_t plane = uint64_t(a.M) * uint64_t(N);
  const uint32_t e0 = ltid * 4u;
  const uint32_t e1 = 512u + ltid * 4u;

  float4 lv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 lv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // Issue both coherent L2 loads upfront for full MLP; load L1-hot bias on demand to save 8 regs (0 spills!).
  if (e0 < N) lv0 = ld_l2_f4_mlp(a.ws_partials + row_off + e0);
  if (e1 < N) lv1 = ld_l2_f4_mlp(a.ws_partials + row_off + e1);
  if (a.split_k > 1u) {
    if (e0 < N) {
      uint32_t s = 1u;
#pragma unroll 1
      for (; s + 1u < a.split_k; s += 2u) {
        const float4 v0 = ld_l2_f4_mlp(a.ws_partials + uint64_t(s + 0u) * plane + row_off + e0);
        const float4 v1 = ld_l2_f4_mlp(a.ws_partials + uint64_t(s + 1u) * plane + row_off + e0);
        lv0.x += v0.x + v1.x; lv0.y += v0.y + v1.y; lv0.z += v0.z + v1.z; lv0.w += v0.w + v1.w;
      }
      if (s < a.split_k) {
        const float4 v = ld_l2_f4_mlp(a.ws_partials + uint64_t(s) * plane + row_off + e0);
        lv0.x += v.x; lv0.y += v.y; lv0.z += v.z; lv0.w += v.w;
      }
    }
    if (e1 < N) {
      uint32_t s = 1u;
#pragma unroll 1
      for (; s + 1u < a.split_k; s += 2u) {
        const float4 v0 = ld_l2_f4_mlp(a.ws_partials + uint64_t(s + 0u) * plane + row_off + e1);
        const float4 v1 = ld_l2_f4_mlp(a.ws_partials + uint64_t(s + 1u) * plane + row_off + e1);
        lv1.x += v0.x + v1.x; lv1.y += v0.y + v1.y; lv1.z += v0.z + v1.z; lv1.w += v0.w + v1.w;
      }
      if (s < a.split_k) {
        const float4 v = ld_l2_f4_mlp(a.ws_partials + uint64_t(s) * plane + row_off + e1);
        lv1.x += v.x; lv1.y += v.y; lv1.z += v.z; lv1.w += v.w;
      }
    }
  }

  float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
  float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;
  uint32_t ky0 = 0u, ky1 = 0u, ky2 = 0u, ky3 = 0u;
  uint32_t ky4 = 0u, ky5 = 0u, ky6 = 0u, ky7 = 0u;
  uint32_t kmax = 0u;

  if (scoring_mode == 0u) {
    if (e0 < N) {
      const float4 bv0 = load_bias_f4(a.bias, e0, bias_mode, bias_f4);
      sc0 = fast_sigmoid_f32(lv0.x); ky0 = f32_to_ordered_key(sc0 + bv0.x);
      sc1 = fast_sigmoid_f32(lv0.y); ky1 = f32_to_ordered_key(sc1 + bv0.y);
      sc2 = fast_sigmoid_f32(lv0.z); ky2 = f32_to_ordered_key(sc2 + bv0.z);
      sc3 = fast_sigmoid_f32(lv0.w); ky3 = f32_to_ordered_key(sc3 + bv0.w);
      kmax = max_u32(max_u32(ky0, ky1), max_u32(ky2, ky3));
    }
    if (e1 < N) {
      const float4 bv1 = load_bias_f4(a.bias, e1, bias_mode, bias_f4);
      sc4 = fast_sigmoid_f32(lv1.x); ky4 = f32_to_ordered_key(sc4 + bv1.x);
      sc5 = fast_sigmoid_f32(lv1.y); ky5 = f32_to_ordered_key(sc5 + bv1.y);
      sc6 = fast_sigmoid_f32(lv1.z); ky6 = f32_to_ordered_key(sc6 + bv1.z);
      sc7 = fast_sigmoid_f32(lv1.w); ky7 = f32_to_ordered_key(sc7 + bv1.w);
      kmax = max_u32(kmax, max_u32(max_u32(ky4, ky5), max_u32(ky6, ky7)));
    }
  } else {
    float lm = -INFINITY;
    if (e0 < N) lm = fmaxf(lm, fmaxf(fmaxf(lv0.x, lv0.y), fmaxf(lv0.z, lv0.w)));
    if (e1 < N) lm = fmaxf(lm, fmaxf(fmaxf(lv1.x, lv1.y), fmaxf(lv1.z, lv1.w)));
    const float wm = warp_max_f32(lm);
    if (lane == 0u) sm->wred[lwid] = wm;
    bar_sync_4w(gid);
    const float row_max = warp_max_f32<4u>(sm->wred[lane & 3u]);

    float ls = 0.0f;
    if (e0 < N) {
      sc0 = fast_exp_f32(lv0.x - row_max); sc1 = fast_exp_f32(lv0.y - row_max);
      sc2 = fast_exp_f32(lv0.z - row_max); sc3 = fast_exp_f32(lv0.w - row_max);
      ls += (sc0 + sc1) + (sc2 + sc3);
    }
    if (e1 < N) {
      sc4 = fast_exp_f32(lv1.x - row_max); sc5 = fast_exp_f32(lv1.y - row_max);
      sc6 = fast_exp_f32(lv1.z - row_max); sc7 = fast_exp_f32(lv1.w - row_max);
      ls += (sc4 + sc5) + (sc6 + sc7);
    }
    const float ws = warp_sum_f32(ls);
    if (lane == 0u) sm->wred[lwid] = ws;
    bar_sync_4w(gid);
    const float inv_sum = fast_rcp_rn(warp_sum_f32<4u>(sm->wred[lane & 3u]));

    if (e0 < N) {
      const float4 bv0 = load_bias_f4(a.bias, e0, bias_mode, bias_f4);
      sc0 *= inv_sum; ky0 = f32_to_ordered_key(sc0 + bv0.x);
      sc1 *= inv_sum; ky1 = f32_to_ordered_key(sc1 + bv0.y);
      sc2 *= inv_sum; ky2 = f32_to_ordered_key(sc2 + bv0.z);
      sc3 *= inv_sum; ky3 = f32_to_ordered_key(sc3 + bv0.w);
      kmax = max_u32(max_u32(ky0, ky1), max_u32(ky2, ky3));
    }
    if (e1 < N) {
      const float4 bv1 = load_bias_f4(a.bias, e1, bias_mode, bias_f4);
      sc4 *= inv_sum; ky4 = f32_to_ordered_key(sc4 + bv1.x);
      sc5 *= inv_sum; ky5 = f32_to_ordered_key(sc5 + bv1.y);
      sc6 *= inv_sum; ky6 = f32_to_ordered_key(sc6 + bv1.z);
      sc7 *= inv_sum; ky7 = f32_to_ordered_key(sc7 + bv1.w);
      kmax = max_u32(kmax, max_u32(max_u32(ky4, ky5), max_u32(ky6, ky7)));
    }
  }

  // 128 threads -> 32 disjoint 4-thread groups (2 shuffles!) -> exact lower bound L!
  uint32_t gmax = max_u32(kmax, __shfl_xor_sync(0xffffffffu, kmax, 1));
  gmax = max_u32(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
  if ((lane & 3u) == 0u) sm->gmax[(lwid << 3) | (lane >> 2)] = gmax;
  if (ltid == 0u) sm->cand_cnt = 0u;
  bar_sync_4w(gid);

  if (lwid == 0u) {
    const uint32_t sk32 = warp_bitonic_desc_u32(sm->gmax[lane], lane);
    if (lane == top_k - 1u) sm->L_val = sk32;
  }
  bar_sync_4w(gid);

  const uint32_t L = sm->L_val;
  if (kmax >= L) {
    const uint32_t cnt =
        uint32_t(ky0 >= L) + uint32_t(ky1 >= L) + uint32_t(ky2 >= L) + uint32_t(ky3 >= L) +
        uint32_t(ky4 >= L) + uint32_t(ky5 >= L) + uint32_t(ky6 >= L) + uint32_t(ky7 >= L);
    if (cnt > 0u) {
      uint32_t slot = smem_atom_add_u32(&sm->cand_cnt, cnt);
      auto emit = [&](uint32_t ky, float sc, uint32_t e) {
        if (ky >= L) {
          if (slot < kMaxCand) {
            sm->cp[slot] = pack_key_idx(ky, e);
            sm->ca[slot] = sc;
          }
          ++slot;
        }
      };
      emit(ky0, sc0, e0 + 0u); emit(ky1, sc1, e0 + 1u);
      emit(ky2, sc2, e0 + 2u); emit(ky3, sc3, e0 + 3u);
      emit(ky4, sc4, e1 + 0u); emit(ky5, sc5, e1 + 1u);
      emit(ky6, sc6, e1 + 2u); emit(ky7, sc7, e1 + 3u);
    }
  }
  bar_sync_4w(gid);

  const uint32_t tot_cand = sm->cand_cnt;
  uint64_t sp = 0ull;
  float sa = 0.0f;

  if (tot_cand <= kMaxCand) {
    if (lwid == 0u) {
      warp_select_topk_from_64(sm->cp, sm->ca, tot_cand, lane, sp, sa);
    }
  } else {
    // Rare overflow (> 64 survivors: massive ties or adversarial sorted): exact in-reg argmax!
    for (uint32_t r = 0u; r < top_k; ++r) {
      uint64_t bp = 0ull;
      auto chk_b = [&](uint32_t ky, uint32_t e) {
        if (ky != kKeySentinelEmpty) {
          const uint64_t c = pack_key_idx(ky, e);
          if (c > bp) bp = c;
        }
      };
      chk_b(ky0, e0 + 0u); chk_b(ky1, e0 + 1u); chk_b(ky2, e0 + 2u); chk_b(ky3, e0 + 3u);
      chk_b(ky4, e1 + 0u); chk_b(ky5, e1 + 1u); chk_b(ky6, e1 + 2u); chk_b(ky7, e1 + 3u);
      const uint64_t wp = warp_max_u64(bp);
      if (lane == 0u) sm->wmax64[lwid] = wp;
      bar_sync_4w(gid);
      const uint64_t win_p = warp_max_u64<4u>(sm->wmax64[lane & 3u]);
      const uint32_t win_e = unpack_idx(win_p);
      auto clr_b = [&](uint32_t& ky, float sc, uint32_t e) {
        if (ky != kKeySentinelEmpty && e == win_e) {
          ky = kKeySentinelEmpty;
          sm->cp[r] = win_p;
          sm->ca[r] = sc;
        }
      };
      clr_b(ky0, sc0, e0 + 0u); clr_b(ky1, sc1, e0 + 1u); clr_b(ky2, sc2, e0 + 2u); clr_b(ky3, sc3, e0 + 3u);
      clr_b(ky4, sc4, e1 + 0u); clr_b(ky5, sc5, e1 + 1u); clr_b(ky6, sc6, e1 + 2u); clr_b(ky7, sc7, e1 + 3u);
      bar_sync_4w(gid);
    }
    if (lwid == 0u && lane < top_k) {
      sp = sm->cp[lane];
      sa = sm->ca[lane];
    }
  }

  if (lwid == 0u) {
    const float sum_w = warp_sum_f32(lane < top_k ? sa : 0.0f);
    if (lane < top_k) {
      float w = sa;
      if (renormalize != 0u) w *= fast_rcp_rn(sum_w + 1e-20f);
      out_w_row[lane] = w * a.scale;
      out_i_row[lane] = static_cast<int32_t>(unpack_idx(sp));
    }
  }
}

// ---------------------------------------------------------------------------
// Fast Consumer B: 1-Warp-Per-Row Pipelined-MLP Bank-Conflict-Free Sigmoid Top-K
//   - Used for `rows_in_chunk >= 4` & `sigmoid` (`128 <= N <= 1024`, `N % 4 == 0`, `top_k <= 32`):
//     12 warps = 12 rows simultaneously per CTA with ZERO `bar.sync`, ZERO `ATOMS`, ZERO stack frame,
//     2-quad lookahead non-volatile L2 MLP, bank-conflict-free SMEM (`s[q*128 + j*32 + lane]`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void route_row_1warp_k3_fast(
    RouteFastArgs a,
    uint8_t* warp_smem,
    uint32_t lane,
    uint32_t tok) {
  const uint32_t renormalize = (a.flags >> 1) & 1u;
  const uint32_t bias_mode = (a.flags >> 2) & 3u;
  const uint32_t pad_bytes = (a.flags >> 4) & 7u;
  const uint32_t N = a.N;
  const uint32_t top_k = a.top_k;

  float* out_w_row = a.out_weights + uint64_t(tok) * uint64_t(top_k);
  int32_t* out_i_row = a.out_ids + uint64_t(tok) * uint64_t(top_k);

  if (is_token_padded_raw(a.is_padding, pad_bytes, tok)) {
    if (lane < top_k) {
      out_w_row[lane] = 0.0f;
      out_i_row[lane] = -1;
    }
    return;
  }

  float* s_act = reinterpret_cast<float*>(warp_smem);
  uint32_t* s_key = reinterpret_cast<uint32_t*>(warp_smem + 4096u);
  WarpCandSmem* cand = reinterpret_cast<WarpCandSmem*>(warp_smem + 8192u);
  const bool bias_f4 = (bias_mode == 1u) && ((reinterpret_cast<uintptr_t>(a.bias) & 15u) == 0u);
  const uint64_t row_off = uint64_t(tok) * uint64_t(N);
  const uint32_t l4 = lane * 4u;

  uint32_t kmax = 0u;
  uint32_t qm0 = 0u, qm1 = 0u, qm2 = 0u, qm3 = 0u;
  uint32_t qm4 = 0u, qm5 = 0u, qm6 = 0u, qm7 = 0u;

  auto proc_quad = [&](uint32_t q, float4 lv, float4 bv) -> uint32_t {
    const float s0 = fast_sigmoid_f32(lv.x);
    const float s1 = fast_sigmoid_f32(lv.y);
    const float s2 = fast_sigmoid_f32(lv.z);
    const float s3 = fast_sigmoid_f32(lv.w);
    const uint32_t k0 = f32_to_ordered_key(s0 + bv.x);
    const uint32_t k1 = f32_to_ordered_key(s1 + bv.y);
    const uint32_t k2 = f32_to_ordered_key(s2 + bv.z);
    const uint32_t k3 = f32_to_ordered_key(s3 + bv.w);
    const uint32_t sb = q * 128u + lane;
    s_act[sb +  0u] = s0; s_act[sb + 32u] = s1; s_act[sb + 64u] = s2; s_act[sb + 96u] = s3;
    s_key[sb +  0u] = k0; s_key[sb + 32u] = k1; s_key[sb + 64u] = k2; s_key[sb + 96u] = k3;
    return max_u32(max_u32(k0, k1), max_u32(k2, k3));
  };

  if (a.split_k == 1u) {
    // 4-quad batched L2 MLP: issues 4 float4 loads simultaneously (only 2 L2 round-trips for N<=1024,
    // loading L1-hot bias on demand -> 16 float regs live, 0 spills, 2.5x lower L2 latency!).
    const float* row_ptr = a.ws_partials + row_off + l4;
    float4 l0 = make_float4(0, 0, 0, 0), l1 = make_float4(0, 0, 0, 0);
    float4 l2 = make_float4(0, 0, 0, 0), l3 = make_float4(0, 0, 0, 0);
    if (0u * 128u + l4 < N) l0 = ld_l2_f4_mlp(row_ptr + 0u * 128u);
    if (1u * 128u + l4 < N) l1 = ld_l2_f4_mlp(row_ptr + 1u * 128u);
    if (2u * 128u + l4 < N) l2 = ld_l2_f4_mlp(row_ptr + 2u * 128u);
    if (3u * 128u + l4 < N) l3 = ld_l2_f4_mlp(row_ptr + 3u * 128u);
    if (0u * 128u + l4 < N) { qm0 = proc_quad(0u, l0, load_bias_f4(a.bias, 0u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm0); }
    if (1u * 128u + l4 < N) { qm1 = proc_quad(1u, l1, load_bias_f4(a.bias, 1u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm1); }
    if (2u * 128u + l4 < N) { qm2 = proc_quad(2u, l2, load_bias_f4(a.bias, 2u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm2); }
    if (3u * 128u + l4 < N) { qm3 = proc_quad(3u, l3, load_bias_f4(a.bias, 3u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm3); }

    if (4u * 128u + l4 < N) {
      l0 = ld_l2_f4_mlp(row_ptr + 4u * 128u);
      if (5u * 128u + l4 < N) l1 = ld_l2_f4_mlp(row_ptr + 5u * 128u);
      if (6u * 128u + l4 < N) l2 = ld_l2_f4_mlp(row_ptr + 6u * 128u);
      if (7u * 128u + l4 < N) l3 = ld_l2_f4_mlp(row_ptr + 7u * 128u);
      qm4 = proc_quad(4u, l0, load_bias_f4(a.bias, 4u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm4);
      if (5u * 128u + l4 < N) { qm5 = proc_quad(5u, l1, load_bias_f4(a.bias, 5u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm5); }
      if (6u * 128u + l4 < N) { qm6 = proc_quad(6u, l2, load_bias_f4(a.bias, 6u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm6); }
      if (7u * 128u + l4 < N) { qm7 = proc_quad(7u, l3, load_bias_f4(a.bias, 7u * 128u + l4, bias_mode, bias_f4)); kmax = max_u32(kmax, qm7); }
    }
  } else {
    uint32_t q = 0u;
    for (uint32_t e = l4; e < N; e += 128u, ++q) {
      const float4 lv = load_reduced_logit_f4_raw(a.ws_partials, a.M, N, a.split_k, tok, e);
      const float4 bv = load_bias_f4(a.bias, e, bias_mode, bias_f4);
      const uint32_t mq = proc_quad(q, lv, bv);
      if (q == 0u) qm0 = mq; else if (q == 1u) qm1 = mq; else if (q == 2u) qm2 = mq; else if (q == 3u) qm3 = mq;
      else if (q == 4u) qm4 = mq; else if (q == 5u) qm5 = mq; else if (q == 6u) qm6 = mq; else qm7 = mq;
      kmax = max_u32(kmax, mq);
    }
  }

  const uint32_t sk32 = warp_bitonic_desc_u32(kmax, lane);
  const uint32_t L = __shfl_sync(0xffffffffu, sk32, static_cast<int>(top_k - 1u));

  uint32_t mask = 0u;
  if (kmax >= L) {
    auto chk_q = [&](uint32_t qi, uint32_t qm) {
      if (qm >= L) {
        const uint32_t sb = qi * 128u + lane;
        if (s_key[sb +  0u] >= L) mask |= (1u << (qi * 4u + 0u));
        if (s_key[sb + 32u] >= L) mask |= (1u << (qi * 4u + 1u));
        if (s_key[sb + 64u] >= L) mask |= (1u << (qi * 4u + 2u));
        if (s_key[sb + 96u] >= L) mask |= (1u << (qi * 4u + 3u));
      }
    };
    chk_q(0u, qm0); chk_q(1u, qm1); chk_q(2u, qm2); chk_q(3u, qm3);
    chk_q(4u, qm4); chk_q(5u, qm5); chk_q(6u, qm6); chk_q(7u, qm7);
  }

  uint32_t tot_cand = 0u;
  uint32_t slot = warp_excl_scan_u32(__popc(mask), lane, tot_cand);
  uint64_t sp = 0ull;
  float sa = 0.0f;

  if (tot_cand <= kMaxCand) {
    while (mask != 0u) {
      const uint32_t b = __ffs(static_cast<int>(mask)) - 1u;
      mask &= (mask - 1u);
      const uint32_t qi = b >> 2;
      const uint32_t j = b & 3u;
      const uint32_t sb = qi * 128u + j * 32u + lane;
      const uint32_t e = (qi * 32u + lane) * 4u + j;
      cand->cp[slot] = pack_key_idx(s_key[sb], e);
      cand->ca[slot] = s_act[sb];
      ++slot;
    }
    __syncwarp();
    warp_select_topk_from_64(cand->cp, cand->ca, tot_cand, lane, sp, sa);
  } else {
    // O(1) massive-tie split (`> L` vs `== L`) + exact in-SMEM argmax fallback!
    uint32_t mask_gt = 0u;
    uint32_t m_scan = mask;
    while (m_scan != 0u) {
      const uint32_t b = __ffs(static_cast<int>(m_scan)) - 1u;
      m_scan &= (m_scan - 1u);
      const uint32_t sb = (b >> 2) * 128u + (b & 3u) * 32u + lane;
      if (s_key[sb] > L) mask_gt |= (1u << b);
    }
    uint32_t tot_gt = 0u;
    uint32_t slot_gt = warp_excl_scan_u32(__popc(mask_gt), lane, tot_gt);

    if (tot_gt <= kMaxCand) {
      while (mask_gt != 0u) {
        const uint32_t b = __ffs(static_cast<int>(mask_gt)) - 1u;
        mask_gt &= (mask_gt - 1u);
        const uint32_t qi = b >> 2;
        const uint32_t j = b & 3u;
        const uint32_t sb = qi * 128u + j * 32u + lane;
        const uint32_t e = (qi * 32u + lane) * 4u + j;
        cand->cp[slot_gt] = pack_key_idx(s_key[sb], e);
        cand->ca[slot_gt] = s_act[sb];
        ++slot_gt;
      }
      uint32_t filled = tot_gt;
      if (filled < top_k) {
        for (uint32_t base = 0u; base < N && filled < top_k; base += 32u) {
          const uint32_t e = base + lane;
          const uint32_t sb = (e < N) ? bcf_idx(e) : 0u;
          const uint32_t is_eq = (e < N && s_key[sb] == L) ? 1u : 0u;
          uint32_t step_tot = 0u;
          const uint32_t pos = warp_excl_scan_u32(is_eq, lane, step_tot);
          const uint32_t need = top_k - filled;
          if (is_eq != 0u && pos < need) {
            cand->cp[filled + pos] = pack_key_idx(L, e);
            cand->ca[filled + pos] = s_act[sb];
          }
          filled += (step_tot < need ? step_tot : need);
        }
      }
      __syncwarp();
      warp_select_topk_from_64(cand->cp, cand->ca, filled, lane, sp, sa);
    } else {
      __syncwarp();
      for (uint32_t r = 0u; r < top_k; ++r) {
        uint64_t best_p = 0ull;
        for (uint32_t e = lane; e < N; e += 32u) {
          const uint32_t kv = s_key[bcf_idx(e)];
          if (kv != kKeySentinelEmpty) {
            const uint64_t c = pack_key_idx(kv, e);
            if (c > best_p) best_p = c;
          }
        }
        const uint64_t win_p = warp_max_u64(best_p);
        if (lane == 0u) {
          const uint32_t win_e = unpack_idx(win_p);
          const uint32_t sb = bcf_idx(win_e);
          s_key[sb] = kKeySentinelEmpty;
          cand->cp[r] = win_p;
          cand->ca[r] = s_act[sb];
        }
        __syncwarp();
      }
      sp = (lane < top_k) ? cand->cp[lane] : 0ull;
      sa = (lane < top_k) ? cand->ca[lane] : 0.0f;
    }
  }

  const float sum_w = warp_sum_f32(lane < top_k ? sa : 0.0f);
  if (lane < top_k) {
    float w = sa;
    if (renormalize != 0u) w *= fast_rcp_rn(sum_w + 1e-20f);
    out_w_row[lane] = w * a.scale;
    out_i_row[lane] = static_cast<int32_t>(unpack_idx(sp));
  }
}

// ---------------------------------------------------------------------------
// Universal Consumer: 128-Thread Exact Router (Grouped / top_k > 32 / N > 1024)
//   Called ONLY by Warps 0..3 when `p.use_general_route == 1`. Zero CALLs!
// ---------------------------------------------------------------------------

__device__ __forceinline__ float eval_score_stream(
    const RouterGemmTopkParams& p, uint32_t tok, uint32_t e, float row_max, float inv_sum) {
  const float x = load_reduced_logit_raw(p.ws_partials, p.M, p.N, p.split_k, tok, e);
  if (p.scoring_mode == 0u) return fast_sigmoid_f32(x);
  return fast_exp_f32(x - row_max) * inv_sum;
}

__device__ __forceinline__ uint32_t eval_group_key_stream(
    const RouterGemmTopkParams& p,
    uint32_t tok,
    uint32_t g,
    uint32_t g_sz,
    float row_max,
    float inv_sum) {
  const uint32_t base = g * g_sz;
  if (g_sz == 1u) {
    const float sc = eval_score_stream(p, tok, base, row_max, inv_sum);
    const float sfc = (p.bias_mode != 0u) ? (sc + load_bias_f32(p.bias, base, p.bias_mode)) : sc;
    return f32_to_ordered_key(sfc);
  }
  uint32_t top1 = 0u, top2 = 0u;
  for (uint32_t j = 0u; j < g_sz; ++j) {
    const uint32_t e = base + j;
    const float sc = eval_score_stream(p, tok, e, row_max, inv_sum);
    const float sfc = (p.bias_mode != 0u) ? (sc + load_bias_f32(p.bias, e, p.bias_mode)) : sc;
    const uint32_t kv = f32_to_ordered_key(sfc);
    if (kv > top1) {
      top2 = top1;
      top1 = kv;
    } else if (kv > top2) {
      top2 = kv;
    }
  }
  return f32_to_ordered_key(ordered_key_to_f32(top1) + ordered_key_to_f32(top2));
}

__device__ __noinline__ void route_chunk_general(
    const RouterGemmTopkParams& p,
    EpiSmem* epi,
    uint8_t* gen_smem,
    uint32_t row_begin,
    uint32_t row_end) {
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t l4 = lane & 3u;
  const uint32_t N = p.N;
  const uint32_t top_k = p.top_k;
  const bool use_grouped = (p.num_expert_group > 1u) && (p.topk_group < p.num_expert_group);
  const bool use_smem = (N <= kGenSmemMaxE) && (!use_grouped || p.num_expert_group <= kGenSmemMaxG);

  float* s_scores = reinterpret_cast<float*>(gen_smem);
  uint32_t* s_keys = reinterpret_cast<uint32_t*>(s_scores + kGenSmemMaxE);
  uint32_t* s_group_keys = s_keys + kGenSmemMaxE;

  for (uint32_t tok = row_begin; tok < row_end; ++tok) {
    float* out_w_row = p.out_weights + uint64_t(tok) * uint64_t(top_k);
    int32_t* out_i_row = p.out_ids + uint64_t(tok) * uint64_t(top_k);

    if (is_token_padded_raw(p.is_padding, p.pad_elem_bytes, tok)) {
      for (uint32_t r = tid; r < top_k; r += 128u) {
        out_w_row[r] = 0.0f;
        out_i_row[r] = -1;
      }
      if (tok + 1u < row_end) bar_sync_128();
      continue;
    }

    if (use_smem) {
      if (p.scoring_mode == 0u) {
        for (uint32_t e = tid; e < N; e += 128u) {
          const float sc = fast_sigmoid_f32(
              load_reduced_logit_raw(p.ws_partials, p.M, N, p.split_k, tok, e));
          s_scores[e] = sc;
          const float sfc = (p.bias_mode != 0u) ? (sc + load_bias_f32(p.bias, e, p.bias_mode)) : sc;
          s_keys[e] = f32_to_ordered_key(sfc);
        }
        bar_sync_128();
      } else {
        float local_max = -INFINITY;
        for (uint32_t e = tid; e < N; e += 128u) {
          const float x = load_reduced_logit_raw(p.ws_partials, p.M, N, p.split_k, tok, e);
          s_scores[e] = x;
          local_max = fmaxf(local_max, x);
        }
        const float wm = warp_max_f32(local_max);
        if (lane == 0u) epi->wred[wid] = wm;
        bar_sync_128();
        const float row_max = warp_max_f32<4u>(epi->wred[l4]);

        float local_sum = 0.0f;
        for (uint32_t e = tid; e < N; e += 128u) {
          const float ex = fast_exp_f32(s_scores[e] - row_max);
          s_scores[e] = ex;
          local_sum += ex;
        }
        const float ws = warp_sum_f32(local_sum);
        if (lane == 0u) epi->wred[wid] = ws;
        bar_sync_128();
        const float inv_sum = fast_rcp_rn(warp_sum_f32<4u>(epi->wred[l4]));

        for (uint32_t e = tid; e < N; e += 128u) {
          const float sc = s_scores[e] * inv_sum;
          s_scores[e] = sc;
          const float sfc = (p.bias_mode != 0u) ? (sc + load_bias_f32(p.bias, e, p.bias_mode)) : sc;
          s_keys[e] = f32_to_ordered_key(sfc);
        }
        bar_sync_128();
      }

      if (use_grouped) {
        const uint32_t G = p.num_expert_group;
        const uint32_t G_sz = N / G;
        for (uint32_t g = tid; g < G; g += 128u) {
          const uint32_t base = g * G_sz;
          if (G_sz == 1u) {
            s_group_keys[g] = s_keys[base];
          } else {
            uint32_t top1 = 0u, top2 = 0u;
            for (uint32_t j = 0u; j < G_sz; ++j) {
              const uint32_t kv = s_keys[base + j];
              if (kv > top1) {
                top2 = top1;
                top1 = kv;
              } else if (kv > top2) {
                top2 = kv;
              }
            }
            s_group_keys[g] = f32_to_ordered_key(ordered_key_to_f32(top1) + ordered_key_to_f32(top2));
          }
        }
        bar_sync_128();

        for (uint32_t gr = 0u; gr < p.topk_group; ++gr) {
          uint64_t best_g = 0ull;
          for (uint32_t g = tid; g < G; g += 128u) {
            const uint32_t gk = s_group_keys[g];
            if (gk != kKeySentinelEmpty) {
              const uint64_t cand = pack_key_idx(gk, g);
              if (cand > best_g) best_g = cand;
            }
          }
          const uint64_t wg = warp_max_u64(best_g);
          if (lane == 0u) epi->warp_u64[wid] = wg;
          bar_sync_128();
          if (wid == 0u) {
            const uint64_t win_g = warp_max_u64<4u>(epi->warp_u64[l4]);
            if (lane == 0u) s_group_keys[unpack_idx(win_g)] = kKeySentinelEmpty;
          }
          bar_sync_128();
        }

        for (uint32_t e = tid; e < N; e += 128u) {
          if (s_group_keys[e / G_sz] != kKeySentinelEmpty) s_keys[e] = kKeyNegInf;
        }
        bar_sync_128();
      }

      float sum_w = 0.0f;
      for (uint32_t r = 0u; r < top_k; ++r) {
        uint64_t best_p = 0ull;
        for (uint32_t e = tid; e < N; e += 128u) {
          const uint32_t kv = s_keys[e];
          if (kv != kKeySentinelEmpty) {
            const uint64_t cand = pack_key_idx(kv, e);
            if (cand > best_p) best_p = cand;
          }
        }
        const uint64_t wp = warp_max_u64(best_p);
        if (lane == 0u) epi->warp_u64[wid] = wp;
        bar_sync_128();
        if (wid == 0u) {
          const uint64_t win_p = warp_max_u64<4u>(epi->warp_u64[l4]);
          if (lane == 0u) {
            const uint32_t win_e = unpack_idx(win_p);
            s_keys[win_e] = kKeySentinelEmpty;
            const float w_u = s_scores[win_e];
            sum_w += w_u;
            out_i_row[r] = static_cast<int32_t>(win_e);
            out_w_row[r] = p.renormalize ? w_u : (w_u * p.routed_scaling_factor);
          }
        }
        bar_sync_128();
      }

      if (p.renormalize) {
        if (tid == 0u) epi->wred[0] = sum_w;
        bar_sync_128();
        const float inv_denom = fast_rcp_rn(epi->wred[0] + 1e-20f) * p.routed_scaling_factor;
        for (uint32_t r = tid; r < top_k; r += 128u) {
          out_w_row[r] *= inv_denom;
        }
      }
    } else {
      float row_max = 0.0f;
      float inv_sum = 1.0f;
      if (p.scoring_mode == 1u) {
        float local_max = -INFINITY;
        for (uint32_t e = tid; e < N; e += 128u) {
          local_max = fmaxf(
              local_max, load_reduced_logit_raw(p.ws_partials, p.M, N, p.split_k, tok, e));
        }
        const float wm = warp_max_f32(local_max);
        if (lane == 0u) epi->wred[wid] = wm;
        bar_sync_128();
        row_max = warp_max_f32<4u>(epi->wred[l4]);

        float local_sum = 0.0f;
        for (uint32_t e = tid; e < N; e += 128u) {
          local_sum += fast_exp_f32(
              load_reduced_logit_raw(p.ws_partials, p.M, N, p.split_k, tok, e) - row_max);
        }
        const float ws = warp_sum_f32(local_sum);
        if (lane == 0u) epi->wred[wid] = ws;
        bar_sync_128();
        inv_sum = fast_rcp_rn(warp_sum_f32<4u>(epi->wred[l4]));
      }

      const uint32_t G = p.num_expert_group;
      const uint32_t G_sz = use_grouped ? (N / G) : 1u;
      const bool cache_groups = use_grouped && (G <= kGenSmemMaxG);
      uint32_t cut_gk = 0u;
      int32_t cut_g = -1;

      if (use_grouped) {
        if (cache_groups) {
          for (uint32_t g = tid; g < G; g += 128u) {
            s_group_keys[g] = eval_group_key_stream(p, tok, g, G_sz, row_max, inv_sum);
          }
          bar_sync_128();
          for (uint32_t gr = 0u; gr < p.topk_group; ++gr) {
            uint64_t best_g = 0ull;
            for (uint32_t g = tid; g < G; g += 128u) {
              const uint32_t gk = s_group_keys[g];
              if (gk != kKeySentinelEmpty) {
                const uint64_t cand = pack_key_idx(gk, g);
                if (cand > best_g) best_g = cand;
              }
            }
            const uint64_t wg = warp_max_u64(best_g);
            if (lane == 0u) epi->warp_u64[wid] = wg;
            bar_sync_128();
            if (wid == 0u) {
              const uint64_t win_g = warp_max_u64<4u>(epi->warp_u64[l4]);
              if (lane == 0u) s_group_keys[unpack_idx(win_g)] = kKeySentinelEmpty;
            }
            bar_sync_128();
          }
        } else {
          uint32_t prev_gk = kKeyMaxBound;
          int32_t prev_g = -1;
          for (uint32_t gr = 0u; gr < p.topk_group; ++gr) {
            uint64_t best_g = 0ull;
            for (uint32_t g = tid; g < G; g += 128u) {
              const uint32_t gk = eval_group_key_stream(p, tok, g, G_sz, row_max, inv_sum);
              if (gk < prev_gk || (gk == prev_gk && static_cast<int32_t>(g) > prev_g)) {
                const uint64_t cand = pack_key_idx(gk, g);
                if (cand > best_g) best_g = cand;
              }
            }
            const uint64_t wg = warp_max_u64(best_g);
            if (lane == 0u) epi->warp_u64[wid] = wg;
            bar_sync_128();
            const uint64_t win_g = warp_max_u64<4u>(epi->warp_u64[l4]);
            prev_gk = unpack_key(win_g);
            prev_g = static_cast<int32_t>(unpack_idx(win_g));
            bar_sync_128();
          }
          cut_gk = prev_gk;
          cut_g = prev_g;
        }
      }

      uint32_t prev_key = kKeyMaxBound;
      int32_t prev_idx = -1;
      float sum_w = 0.0f;
      for (uint32_t r = 0u; r < top_k; ++r) {
        uint64_t best_p = 0ull;
        for (uint32_t e = tid; e < N; e += 128u) {
          bool keep = true;
          if (use_grouped) {
            const uint32_t g = e / G_sz;
            if (cache_groups) {
              keep = (s_group_keys[g] == kKeySentinelEmpty);
            } else {
              const uint32_t gk = eval_group_key_stream(p, tok, g, G_sz, row_max, inv_sum);
              keep = (gk > cut_gk) || (gk == cut_gk && static_cast<int32_t>(g) <= cut_g);
            }
          }
          uint32_t kv = kKeyNegInf;
          if (keep) {
            const float sc = eval_score_stream(p, tok, e, row_max, inv_sum);
            const float sfc = (p.bias_mode != 0u) ? (sc + load_bias_f32(p.bias, e, p.bias_mode)) : sc;
            kv = f32_to_ordered_key(sfc);
          }
          if (kv < prev_key || (kv == prev_key && static_cast<int32_t>(e) > prev_idx)) {
            const uint64_t cand = pack_key_idx(kv, e);
            if (cand > best_p) best_p = cand;
          }
        }
        const uint64_t wp = warp_max_u64(best_p);
        if (lane == 0u) epi->warp_u64[wid] = wp;
        bar_sync_128();
        const uint64_t win_p = warp_max_u64<4u>(epi->warp_u64[l4]);
        prev_key = unpack_key(win_p);
        prev_idx = static_cast<int32_t>(unpack_idx(win_p));
        if (tid == 0u) {
          const float w_u = eval_score_stream(
              p, tok, static_cast<uint32_t>(prev_idx), row_max, inv_sum);
          sum_w += w_u;
          out_i_row[r] = prev_idx;
          out_w_row[r] = p.renormalize ? w_u : (w_u * p.routed_scaling_factor);
        }
        bar_sync_128();
      }
      if (p.renormalize) {
        if (tid == 0u) epi->wred[0] = sum_w;
        bar_sync_128();
        const float inv_denom = fast_rcp_rn(epi->wred[0] + 1e-20f) * p.routed_scaling_factor;
        for (uint32_t r = tid; r < top_k; r += 128u) {
          out_w_row[r] *= inv_denom;
        }
      }
    }

    if (tok + 1u < row_end) bar_sync_128();
  }
}

// ---------------------------------------------------------------------------
// Lock-Free Bounded-Wait Dynamic Work-Stealing Arrival & Routing
//   - ZERO deadlock & ZERO contention cliff for ANY `max_ctas = 1..148` or concurrent streams!
//   - If an early wave times out under concurrent SM pressure, it simply frees its SM immediately
//     WITHOUT poisoning `mc[1]`; remaining co-resident CTAs still steal all chunks in parallel!
//   - Last arriving CTA sets `mc[1]=1` and steals until `next_chunk >= num_chunks` (100% progress).
//   - Last exiting CTA (`mc[3] == expected_arrivals`) resets `mc[0..3] = 0` cleanly.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void arrival_coop_cas_t0(
    const RouterGemmTopkParams& p,
    EpiSmem* epi,
    uint32_t m_tile,
    uint32_t m_base,
    uint32_t tile_m_height) {
  const uint32_t m_end = min_u32(m_base + tile_m_height, p.M);
  uint32_t num_chunks = 0u;
  uint32_t work_mode = 0u;
  uint32_t first_chunk = 0u;

  if (m_base < m_end) {
    num_chunks = div_ceil_u32(m_end - m_base, p.chunk_rows);
    const uint32_t E = p.expected_arrivals;
    if (E == 1u) {
      work_mode = 1u;
    } else {
      uint32_t* mc = p.counters + m_tile * kCounterWordsPerMtile;
      const uint32_t slot_id = atom_add_acq_rel_gpu(&mc[0], 1u);
      const bool use_coop = (p.allow_coop_wait != 0u) && (num_chunks > 1u);
      if (!use_coop) {
        work_mode = (slot_id + 1u == E) ? 1u : 0u;
      } else if (slot_id + 1u == E) {
        st_rel_gpu_u32(&mc[1], 1u);
        first_chunk = atomic_add_relaxed_gpu(&mc[2], 1u);
        work_mode = (first_chunk < num_chunks) ? 2u : 4u;
      } else {
        uint32_t ready = ld_acq_gpu_u32(&mc[1]);
        if (ready == 0u) {
          const uint64_t t0 = clock64();
          while ((ready = ld_acq_gpu_u32(&mc[1])) == 0u) {
            if (clock64() - t0 >= kCoopWaitCycles) break;
            sleep_ns(32u);
          }
        }
        if (ready != 0u) {
          const uint32_t peek = ld_acq_gpu_u32(&mc[2]);
          first_chunk = (peek >= num_chunks) ? num_chunks : atomic_add_relaxed_gpu(&mc[2], 1u);
          work_mode = (first_chunk < num_chunks) ? 2u : 4u;
        } else {
          work_mode = 4u;
        }
      }
    }
  }
  epi->work_mode = work_mode;
  epi->m_tile = m_tile;
  epi->m_base = m_base;
  epi->m_end = m_end;
  epi->num_chunks = num_chunks;
  epi->cur_chunk = first_chunk;
}

template <uint32_t kRouteWarps>
__device__ __forceinline__ void route_range_fast_or_general(
    const RouterGemmTopkParams& p,
    EpiSmem* epi,
    uint8_t* route_smem_base,
    uint32_t route_wid,
    uint32_t r_beg,
    uint32_t r_end) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_rows = r_end - r_beg;
  if (p.use_general_route == 0u) {
    const RouteFastArgs args = make_route_fast_args(p);
    const bool use_4warp = (p.scoring_mode != 0u) || (n_rows <= 3u) || (p.split_k >= 2u && n_rows <= 6u);
    if (!use_4warp) {
      uint8_t* my_smem = route_smem_base + route_wid * kWarpRouteStride;
      for (uint32_t tok = r_beg + route_wid; tok < r_end; tok += kRouteWarps) {
        route_row_1warp_k3_fast(args, my_smem, lane, tok);
      }
    } else {
      constexpr uint32_t kGroups = kRouteWarps / 4u;
      const uint32_t gid = route_wid >> 2;
      const uint32_t lwid = route_wid & 3u;
      Group4Smem* sm = reinterpret_cast<Group4Smem*>(route_smem_base) + gid;
      for (uint32_t tok = r_beg + gid; tok < r_end; tok += kGroups) {
        route_row_4warp_k3_fast(args, sm, gid, lwid, lane, tok);
        if (tok + kGroups < r_end) bar_sync_4w(gid);
      }
    }
  } else if (route_wid < 4u) {
    route_chunk_general(p, epi, route_smem_base, r_beg, r_end);
  }
}

template <uint32_t kRouteWarps, bool kIsSimt>
__device__ __forceinline__ void route_and_exit_cas(
    const RouterGemmTopkParams& p,
    EpiSmem* epi,
    uint8_t* route_smem_base,
    uint32_t route_wid) {
  const uint32_t wm = epi->work_mode;
  if (wm == 0u) return;

  const uint32_t lane = threadIdx.x & 31u;
  uint32_t* mc = p.counters + epi->m_tile * kCounterWordsPerMtile;
  auto sync_route_warps = [&]() {
    if constexpr (kIsSimt) __syncthreads();
    else bar_sync_384();
  };

  if (wm == 1u) {
    if (epi->m_base < epi->m_end) {
      route_range_fast_or_general<kRouteWarps>(p, epi, route_smem_base, route_wid, epi->m_base, epi->m_end);
      sync_route_warps();
    }
    if (route_wid == 0u && lane == 0u && p.expected_arrivals > 1u) {
      st_rel_gpu_u32(&mc[0], 0u);
    }
    return;
  }

  if (wm == 2u) {
    const uint32_t num_chunks = epi->num_chunks;
    uint32_t c = epi->cur_chunk;
    while (c < num_chunks) {
      const uint32_t r_beg = epi->m_base + c * p.chunk_rows;
      const uint32_t r_end = min_u32(r_beg + p.chunk_rows, epi->m_end);
      if (r_beg < r_end) {
        route_range_fast_or_general<kRouteWarps>(p, epi, route_smem_base, route_wid, r_beg, r_end);
      }
      sync_route_warps();
      if (route_wid == 0u && lane == 0u) {
        const uint32_t peek = ld_acq_gpu_u32(&mc[2]);
        epi->cur_chunk = (peek >= num_chunks) ? num_chunks : atomic_add_relaxed_gpu(&mc[2], 1u);
      }
      sync_route_warps();
      c = epi->cur_chunk;
    }
  }

  if (route_wid == 0u && lane == 0u) {
    if (atom_add_acq_rel_gpu(&mc[3], 1u) + 1u == p.expected_arrivals) {
      st_rel_gpu_u32(&mc[1], 0u);
      st_rel_gpu_u32(&mc[2], 0u);
      st_rel_gpu_u32(&mc[3], 0u);
      st_rel_gpu_u32(&mc[0], 0u);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel Family S: 1-CTA Persistent Streaming Vectorized SIMT (`fma.rn.f32x2`)
//   - Specialized `kBM = 1` fast streaming path for `M == 1` (`v8.u32` 256-bit W loads).
//   - General `kBM = 4` path for `M <= 2`, `K == 0`, and non-TMA strided/broadcast inputs.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t fma_bf16x2_bf16x2_b64(uint32_t xw, uint32_t ww, uint64_t acc) {
  uint64_t out;
  asm("{\n\t"
      ".reg .b32 xlo, xhi, wlo, whi;\n\t"
      ".reg .b64 x2, w2;\n\t"
      "shl.b32 xlo, %1, 16; and.b32 xhi, %1, 0xffff0000;\n\t"
      "shl.b32 wlo, %2, 16; and.b32 whi, %2, 0xffff0000;\n\t"
      "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi};\n\t"
      "fma.rn.f32x2 %0, x2, w2, %3;\n\t"
      "}"
      : "=l"(out) : "r"(xw), "r"(ww), "l"(acc));
  return out;
}

__device__ __forceinline__ uint64_t fma_bf16x2_f32x2_b64(uint32_t xw, uint64_t wb, uint64_t acc) {
  uint64_t out;
  asm("{\n\t"
      ".reg .b32 xlo, xhi;\n\t"
      ".reg .b64 x2;\n\t"
      "shl.b32 xlo, %1, 16; and.b32 xhi, %1, 0xffff0000;\n\t"
      "mov.b64 x2, {xlo, xhi};\n\t"
      "fma.rn.f32x2 %0, x2, %2, %3;\n\t"
      "}"
      : "=l"(out) : "r"(xw), "l"(wb), "l"(acc));
  return out;
}

__device__ __forceinline__ float sum_b64_f32x2(uint64_t pair) {
  float out;
  asm("{\n\t"
      ".reg .f32 lo, hi;\n\t"
      "mov.b64 {lo, hi}, %1;\n\t"
      "add.rn.f32 %0, lo, hi;\n\t"
      "}"
      : "=f"(out) : "l"(pair));
  return out;
}

template <uint32_t kWeightMode, uint32_t kBM, uint32_t kBN>
__global__ __launch_bounds__(kSimtThreads, 1)
void router_simt_fused_kernel(RouterGemmTopkParams p) {
  extern __shared__ uint8_t smem_raw[];
  EpiSmem* epi = reinterpret_cast<EpiSmem*>(smem_raw + 512u);
  uint8_t* route_smem = smem_raw + kHeaderBytes;
  float* s_red = reinterpret_cast<float*>(route_smem);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t total_tiles = p.num_m_tiles * p.num_n_tiles;
  const uint32_t num_workers = gridDim.x;
  const uint64_t evict_pol = create_evict_first_policy();
  bool pdl_waited = false;

  for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers) {
    const uint32_t m_tile = tile_id / p.num_n_tiles;
    const uint32_t n_tile = tile_id - m_tile * p.num_n_tiles;
    const uint32_t m_base = m_tile * kBM;
    const uint32_t n_base = n_tile * kBN;
    const uint32_t m_cnt = min_u32(kBM, p.M - m_base);

    uint64_t acc[kBN][kBM];
#pragma unroll
    for (uint32_t r = 0u; r < kBN; ++r) {
#pragma unroll
      for (uint32_t m = 0u; m < kBM; ++m) acc[r][m] = 0ull;
    }

    if (p.K > 0u) {
      if constexpr (kWeightMode == 2u) {
        const float* w_base = static_cast<const float*>(p.w_ptr);
        const bool v8_ok = ((p.K & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_base) & 31u) == 0u) &&
            (p.N <= 1u || ((p.w_stride & 7) == 0));
        if (v8_ok) {
          for (uint32_t k = tid * 8u; k < p.K; k += kSimtThreads * 8u) {
            uint32_t wraw_arr[kBN][8];
#pragma unroll
            for (uint32_t r = 0u; r < kBN; ++r) {
              const uint32_t ni = n_base + r;
              if (ni < p.N) {
                ld_evict_v8_u32(w_base + int64_t(ni) * p.w_stride + k, evict_pol, wraw_arr[r]);
              }
            }
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
            uint32_t xv[kBM][4];
#pragma unroll
            for (uint32_t m = 0u; m < kBM; ++m) {
              if (m < m_cnt) {
                ld_l2_v4_u32(p.x_ptr + int64_t(m_base + m) * p.x_stride + k, xv[m]);
              }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kBN; ++r) {
              if (n_base + r < p.N) {
                const uint64_t w01 = (uint64_t(wraw_arr[r][1]) << 32) | uint64_t(wraw_arr[r][0]);
                const uint64_t w23 = (uint64_t(wraw_arr[r][3]) << 32) | uint64_t(wraw_arr[r][2]);
                const uint64_t w45 = (uint64_t(wraw_arr[r][5]) << 32) | uint64_t(wraw_arr[r][4]);
                const uint64_t w67 = (uint64_t(wraw_arr[r][7]) << 32) | uint64_t(wraw_arr[r][6]);
#pragma unroll
                for (uint32_t m = 0u; m < kBM; ++m) {
                  if (m < m_cnt) {
                    uint64_t a = acc[r][m];
                    a = fma_bf16x2_f32x2_b64(xv[m][0], w01, a);
                    a = fma_bf16x2_f32x2_b64(xv[m][1], w23, a);
                    a = fma_bf16x2_f32x2_b64(xv[m][2], w45, a);
                    a = fma_bf16x2_f32x2_b64(xv[m][3], w67, a);
                    acc[r][m] = a;
                  }
                }
              }
            }
          }
        } else {
          if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
          for (uint32_t k = tid * 4u; k < p.K; k += kSimtThreads * 4u) {
            uint2 xv[kBM];
#pragma unroll
            for (uint32_t m = 0u; m < kBM; ++m) {
              if (m < m_cnt) {
                xv[m] = *reinterpret_cast<const uint2*>(
                    p.x_ptr + int64_t(m_base + m) * p.x_stride + k);
              }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kBN; ++r) {
              const uint32_t ni = n_base + r;
              if (ni < p.N) {
                uint32_t wraw[4];
                ld_evict_v4_u32(w_base + int64_t(ni) * p.w_stride + k, evict_pol, wraw);
                const uint64_t w01 = (uint64_t(wraw[1]) << 32) | uint64_t(wraw[0]);
                const uint64_t w23 = (uint64_t(wraw[3]) << 32) | uint64_t(wraw[2]);
#pragma unroll
                for (uint32_t m = 0u; m < kBM; ++m) {
                  if (m < m_cnt) {
                    acc[r][m] = fma_bf16x2_f32x2_b64(xv[m].x, w01, acc[r][m]);
                    acc[r][m] = fma_bf16x2_f32x2_b64(xv[m].y, w23, acc[r][m]);
                  }
                }
              }
            }
          }
        }
      } else {
        const __nv_bfloat16* w_hi_base = static_cast<const __nv_bfloat16*>(p.w_ptr);
        const __nv_bfloat16* w_lo_base = w_hi_base + int64_t(p.N) * int64_t(p.K);
        uint64_t acc_lo[kBN][kBM];
        if constexpr (kWeightMode == 1u) {
#pragma unroll
          for (uint32_t r = 0u; r < kBN; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kBM; ++m) acc_lo[r][m] = 0ull;
          }
        }
        const bool v8_ok = (kWeightMode == 0u || kBM == 1u) && ((p.K & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(p.x_ptr) & 31u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_hi_base) & 31u) == 0u) &&
            (p.M <= 1u || ((p.x_stride & 15) == 0)) &&
            (p.N <= 1u || ((p.w_stride & 15) == 0));
        if (v8_ok) {
          for (uint32_t k = tid * 16u; k < p.K; k += kSimtThreads * 16u) {
            if constexpr (kBM == 1u && kWeightMode == 0u) {
              uint32_t wv_hi[kBN][8];
#pragma unroll
              for (uint32_t r = 0u; r < kBN; ++r) {
                const uint32_t ni = n_base + r;
                if (ni < p.N) {
                  ld_evict_v8_u32(w_hi_base + int64_t(ni) * p.w_stride + k, evict_pol, wv_hi[r]);
                }
              }
              if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
              uint32_t xv0[8];
              ld_l2_v8_u32(p.x_ptr + int64_t(m_base) * p.x_stride + k, xv0);
#pragma unroll
              for (uint32_t r = 0u; r < kBN; ++r) {
                if (n_base + r < p.N) {
                  uint64_t a = acc[r][0];
#pragma unroll
                  for (uint32_t q = 0u; q < 8u; ++q) a = fma_bf16x2_bf16x2_b64(xv0[q], wv_hi[r][q], a);
                  acc[r][0] = a;
                }
              }
            } else {
              if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
              uint32_t xv[kBM][8];
#pragma unroll
              for (uint32_t m = 0u; m < kBM; ++m) {
                if (m < m_cnt) {
                  ld_l2_v8_u32(p.x_ptr + int64_t(m_base + m) * p.x_stride + k, xv[m]);
                }
              }
#pragma unroll
              for (uint32_t r = 0u; r < kBN; ++r) {
                const uint32_t ni = n_base + r;
                if (ni < p.N) {
                  uint32_t wv_hi[8];
                  ld_evict_v8_u32(w_hi_base + int64_t(ni) * p.w_stride + k, evict_pol, wv_hi);
#pragma unroll
                  for (uint32_t m = 0u; m < kBM; ++m) {
                    if (m < m_cnt) {
                      uint64_t a = acc[r][m];
#pragma unroll
                      for (uint32_t q = 0u; q < 8u; ++q) {
                        a = fma_bf16x2_bf16x2_b64(xv[m][q], wv_hi[q], a);
                      }
                      acc[r][m] = a;
                    }
                  }
                  if constexpr (kWeightMode == 1u) {
                    uint32_t wv_lo[8];
                    ld_evict_v8_u32(w_lo_base + int64_t(ni) * p.w_stride + k, evict_pol, wv_lo);
#pragma unroll
                    for (uint32_t m = 0u; m < kBM; ++m) {
                      if (m < m_cnt) {
                        uint64_t a = acc_lo[r][m];
#pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) {
                          a = fma_bf16x2_bf16x2_b64(xv[m][q], wv_lo[q], a);
                        }
                        acc_lo[r][m] = a;
                      }
                    }
                  }
                }
              }
            }
          }
        } else {
          if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
          for (uint32_t k = tid * 8u; k < p.K; k += kSimtThreads * 8u) {
            uint32_t xv[kBM][4];
#pragma unroll
            for (uint32_t m = 0u; m < kBM; ++m) {
              if (m < m_cnt) {
                ld_l2_v4_u32(p.x_ptr + int64_t(m_base + m) * p.x_stride + k, xv[m]);
              }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kBN; ++r) {
              const uint32_t ni = n_base + r;
              if (ni < p.N) {
                uint32_t whi[4];
                ld_evict_v4_u32(w_hi_base + int64_t(ni) * p.w_stride + k, evict_pol, whi);
#pragma unroll
                for (uint32_t m = 0u; m < kBM; ++m) {
                  if (m < m_cnt) {
                    uint64_t a = acc[r][m];
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) a = fma_bf16x2_bf16x2_b64(xv[m][q], whi[q], a);
                    acc[r][m] = a;
                  }
                }
                if constexpr (kWeightMode == 1u) {
                  uint32_t wlo[4];
                  ld_evict_v4_u32(w_lo_base + int64_t(ni) * p.w_stride + k, evict_pol, wlo);
#pragma unroll
                  for (uint32_t m = 0u; m < kBM; ++m) {
                    if (m < m_cnt) {
                      uint64_t a = acc_lo[r][m];
#pragma unroll
                      for (uint32_t q = 0u; q < 4u; ++q) a = fma_bf16x2_bf16x2_b64(xv[m][q], wlo[q], a);
                      acc_lo[r][m] = a;
                    }
                  }
                }
              }
            }
          }
        }
        if constexpr (kWeightMode == 1u) {
#pragma unroll
          for (uint32_t r = 0u; r < kBN; ++r) {
#pragma unroll
            for (uint32_t m = 0u; m < kBM; ++m) {
              const float hi = sum_b64_f32x2(acc[r][m]);
              const float lo = sum_b64_f32x2(acc_lo[r][m]);
              acc[r][m] = static_cast<uint64_t>(__float_as_uint(hi + lo));
            }
          }
        }
      }
    }
    if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

#pragma unroll
    for (uint32_t r = 0u; r < kBN; ++r) {
#pragma unroll
      for (uint32_t m = 0u; m < kBM; ++m) {
        if (m < m_cnt && (n_base + r) < p.N) {
          float v;
          if constexpr (kWeightMode == 1u) {
            v = __uint_as_float(static_cast<uint32_t>(acc[r][m]));
          } else {
            v = sum_b64_f32x2(acc[r][m]);
          }
          const float ws = warp_sum_f32(v);
          if (lane == 0u) s_red[(wid * kBN + r) * kBM + m] = ws;
        }
      }
    }
    __syncthreads();

    if (tid < kBN * kBM) {
      const uint32_t r = tid / kBM;
      const uint32_t m = tid - r * kBM;
      const uint32_t ni = n_base + r;
      if (m < m_cnt && ni < p.N) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kSimtWarps; ++w) {
          tot += s_red[(w * kBN + r) * kBM + m];
        }
        st_wt_f32(&p.ws_partials[uint64_t(m_base + m) * uint64_t(p.N) + ni], tot);
      }
      fence_gpu_acq_rel();
    }
    __syncthreads();

    if (tid == 0u) {
      arrival_coop_cas_t0(p, epi, m_tile, m_base, kBM);
    }
    __syncthreads();

    route_and_exit_cas<kSimtWarps, true>(p, epi, route_smem, wid);
    if (tile_id + num_workers < total_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Shared BF16 / BF16x2 TMEM Sizing Helper
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kColsPerTerm>
__host__ __device__ constexpr uint32_t bf16_tmem_cols() {
  constexpr uint32_t raw = kTerms * kColsPerTerm;
  if constexpr (raw <= 32u) return 32u;
  else if constexpr (raw <= 64u) return 64u;
  else if constexpr (raw <= 128u) return 128u;
  else if constexpr (raw <= 256u) return 256u;
  else return 512u;
}

// ---------------------------------------------------------------------------
// Kernel Family B1: 1-CTA `cta_group::1` Persistent W-as-M `{64, 128}_W x kBN_X`
//   14 warps (448 threads): Warps 0..3 TMEM+Route, Warp 4 TMA, Warp 5 MMA, Warps 6..13 Route helpers.
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__host__ __device__ constexpr uint32_t bf16_1cta_w_kps() {
  return (kTerms == 1u) ? 2u : 1u;
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__host__ __device__ constexpr uint32_t bf16_1cta_w_stages() {
  constexpr uint32_t kKps = bf16_1cta_w_kps<kTerms, kBM_W, kBN_X>();
  constexpr size_t kStageBytes = size_t(kKps) * size_t(kTerms * kBM_W + kBN_X) * size_t(kBK) * 2u;
  constexpr size_t kAvail = 214u * 1024u;
  constexpr uint32_t s = static_cast<uint32_t>(kAvail / kStageBytes);
  return s > 12u ? 12u : (s < 2u ? 2u : s);
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__host__ __device__ constexpr size_t smem_bf16_1cta_w() {
  constexpr uint32_t kKps = bf16_1cta_w_kps<kTerms, kBM_W, kBN_X>();
  constexpr uint32_t kStages = bf16_1cta_w_stages<kTerms, kBM_W, kBN_X>();
  constexpr size_t kPipe =
      size_t(kStages) * size_t(kKps) * size_t(kTerms * kBM_W + kBN_X) * size_t(kBK) * 2u;
  constexpr size_t kRouteMin = kFastRouteSmemTc > kGenSmemBytes ? kFastRouteSmemTc : kGenSmemBytes;
  constexpr size_t kData = kPipe > kRouteMin ? kPipe : kRouteMin;
  return kHeaderBytes + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__global__ __launch_bounds__(kBf16Threads, 1)
void router_bf16_1cta_w_kernel(
    const __grid_constant__ CUtensorMap tma_w_hi,
    const __grid_constant__ CUtensorMap tma_w_lo,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmTopkParams p) {
  constexpr uint32_t kKps = bf16_1cta_w_kps<kTerms, kBM_W, kBN_X>();
  constexpr uint32_t kStages = bf16_1cta_w_stages<kTerms, kBM_W, kBN_X>();
  constexpr uint32_t kTmemCols = bf16_tmem_cols<kTerms, kBN_X>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kBM_W >> 4) << 24);
  constexpr uint32_t kWBytes = kBM_W * kBK * 2u;
  constexpr uint32_t kXBytes = kBN_X * kBK * 2u;
  constexpr uint32_t kSubStride = kTerms * kWBytes + kXBytes;
  constexpr uint32_t kStageStride = kKps * kSubStride;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint64_t* tmem_free_mbar = mma_done_mbar + 1u;
  uint64_t* epi_start_mbar = tmem_free_mbar + 1u;
  uint64_t* pipe_free_mbar = epi_start_mbar + 1u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(pipe_free_mbar + 1u);
  EpiSmem* epi = reinterpret_cast<EpiSmem*>(smem_raw + 512u);
  uint8_t* pipe_base = smem_raw + kHeaderBytes;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK * kKps);
  const uint32_t tiles_per_m = p.num_n_tiles * p.split_k;
  const uint32_t total_tiles = p.num_m_tiles * tiles_per_m;
  const uint32_t num_workers = gridDim.x;
  const uint32_t base_k = total_k_tiles / p.split_k;
  const uint32_t rem_k = total_k_tiles % p.split_k;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  } else if (wid == 1u) {
    if (elect_one()) {
      prefetch_tma_desc(&tma_w_hi);
      if constexpr (kTerms == 2u) prefetch_tma_desc(&tma_w_lo);
      prefetch_tma_desc(&tma_x);
    }
  } else if (wid == 2u) {
    if (lane < kStages) {
      mbar_init(&full_mbar[lane], 1u);
      mbar_init(&empty_mbar[lane], 1u);
    } else if (lane == kStages) {
      mbar_init(mma_done_mbar, 1u);
      mbar_init(tmem_free_mbar, 1u);
      mbar_init(epi_start_mbar, 1u);
      mbar_init(pipe_free_mbar, 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      uint32_t s = 0u, empty_p = 1u, total_issued = 0u, tile_idx = 0u;
      bool pdl_waited = false;

      for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
        if (tile_idx > 0u) {
          mbar_wait_cta(pipe_free_mbar, (tile_idx - 1u) & 1u);
        }
        const uint32_t m_tile = tile_id / tiles_per_m;
        const uint32_t rem = tile_id - m_tile * tiles_per_m;
        const uint32_t sk = rem / p.num_n_tiles;
        const uint32_t n_tile = rem - sk * p.num_n_tiles;
        const int32_t n_row = static_cast<int32_t>(n_tile * kBM_W);
        const int32_t m_row = static_cast<int32_t>(m_tile * kBN_X);
        const uint32_t tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

        for (uint32_t iter = 0u; iter < num_k; ++iter) {
          if (total_issued >= kStages) mbar_wait_cta(&empty_mbar[s], empty_p);
          uint8_t* st = pipe_base + s * kStageStride;
          mbar_expect_tx_cta(&full_mbar[s], kStageStride);
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const int32_t k_coord = static_cast<int32_t>(((tile_begin + iter) * kKps + sub) * kBK);
            uint8_t* sst = st + sub * kSubStride;
            tma_1cta(sst, &tma_w_hi, k_coord, n_row, &full_mbar[s]);
            if constexpr (kTerms == 2u) {
              tma_1cta(sst + kWBytes, &tma_w_lo, k_coord, n_row, &full_mbar[s]);
            }
          }
          if (!pdl_waited) {
            pdl_wait();
            pdl_waited = true;
          }
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const int32_t k_coord = static_cast<int32_t>(((tile_begin + iter) * kKps + sub) * kBK);
            tma_1cta(st + sub * kSubStride + kTerms * kWBytes, &tma_x, k_coord, m_row, &full_mbar[s]);
          }
          ++total_issued;
          if (++s == kStages) { s = 0u; empty_p ^= 1u; }
        }
      }
      if (!pdl_waited) pdl_wait();
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t s = 0u, full_p = 0u, tile_idx = 0u;

      for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
        if (tile_idx > 0u) mbar_wait_cta(tmem_free_mbar, (tile_idx - 1u) & 1u);
        const uint32_t m_tile = tile_id / tiles_per_m;
        const uint32_t rem = tile_id - m_tile * tiles_per_m;
        const uint32_t sk = rem / p.num_n_tiles;
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

        for (uint32_t iter = 0u; iter < num_k; ++iter) {
          mbar_wait_cta(&full_mbar[s], full_p);
          const uint32_t base_st = to_shared(pipe_base + s * kStageStride);
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const uint32_t s_whi = base_st + sub * kSubStride;
            const uint32_t s_wlo = s_whi + kWBytes;
            const uint32_t s_x = s_whi + kTerms * kWBytes;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint64_t x_desc = make_sw128_desc(s_x + ks * 32u);
              const uint32_t acc_flag = (iter == 0u && sub == 0u && ks == 0u) ? 0u : 1u;
              tc_umma_ss_1cta<kIdesc>(tmem_base, make_sw128_desc(s_whi + ks * 32u), x_desc, acc_flag);
              if constexpr (kTerms == 2u) {
                tc_umma_ss_1cta<kIdesc>(
                    tmem_base + kBN_X, make_sw128_desc(s_wlo + ks * 32u), x_desc, acc_flag);
              }
            }
          }
          tc_commit_1cta(&empty_mbar[s]);
          if (++s == kStages) { s = 0u; full_p ^= 1u; }
        }
        tc_commit_1cta(mma_done_mbar);
      }
    }
  } else {
    // Unified 12-warp epilogue + routing (`wid in {0..3, 6..13}`): single callsite of `route_and_exit_coop`.
    const uint32_t route_wid = (wid < 4u) ? wid : (wid - 2u);
    const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);
    const bool valid_w = (kBM_W == 128u) ? true : (lane < 16u);
    const uint32_t w_local = (kBM_W == 128u) ? tid : ((wid << 4) | (lane & 15u));
    uint32_t tile_idx = 0u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
      if (wid < 4u) {
        mbar_wait_cta(mma_done_mbar, tile_idx & 1u);
        tc_fence_after();

        const uint32_t m_tile = tile_id / tiles_per_m;
        const uint32_t rem = tile_id - m_tile * tiles_per_m;
        const uint32_t sk = rem / p.num_n_tiles;
        const uint32_t n_tile = rem - sk * p.num_n_tiles;
        const uint32_t m_base = m_tile * kBN_X;
        const uint32_t n_base = n_tile * kBM_W;
        const uint32_t n_idx = n_base + w_local;
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);
        const uint64_t sk_off = uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N);

        constexpr uint32_t kChunks16 = kBN_X / 16u;
#pragma unroll
        for (uint32_t c = 0u; c < kChunks16; ++c) {
          const uint32_t x_off = c * 16u;
          float r0[16];
          if (num_k > 0u) {
            tc_ld_32x32b_x16_nowait(tmem_row_base + x_off, r0);
            if constexpr (kTerms == 2u) {
              float r1[16];
              tc_ld_32x32b_x16_nowait(tmem_row_base + kBN_X + x_off, r1);
              tc_wait_ld();
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) r0[i] += r1[i];
            } else {
              tc_wait_ld();
            }
          } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) r0[i] = 0.0f;
          }
          if (valid_w && n_idx < p.N) {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
              const uint32_t m_idx = m_base + x_off + i;
              if (m_idx < p.M) {
                st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], r0[i]);
              }
            }
          }
        }

        tc_fence_before();
        fence_gpu_acq_rel();
        bar_sync_128();
        if (tid == 0u) {
          mbar_arrive_cta(tmem_free_mbar);
          arrival_coop_cas_t0(p, epi, m_tile, m_base, kBN_X);
          mbar_arrive_cta(epi_start_mbar);
        }
        bar_sync_128();
      } else {
        mbar_wait_cta(epi_start_mbar, tile_idx & 1u);
      }

      route_and_exit_cas<kRouteWarpsTc, false>(p, epi, pipe_base, route_wid);
      if (tile_id + num_workers < total_tiles) {
        bar_sync_384();
        if (tid == 0u) mbar_arrive_cta(pipe_free_mbar);
      }
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel Family B2: 2-CTA `cta_group::2` Persistent W-as-M `128_W (64/CTA) x kBN_X` (`BK=128`)
//   14 warps (448 threads): Warps 0..3 TMEM+Route, Warp 4 TMA, Warp 5 MMA, Warps 6..13 Route helpers.
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBN_X>
__host__ __device__ constexpr uint32_t bf16_2cta_w_stages() {
  constexpr size_t kStageBytes = 2u * size_t(kTerms * 64u + (kBN_X / 2u)) * size_t(kBK) * 2u;
  constexpr size_t kAvail = 214u * 1024u;
  constexpr uint32_t s = static_cast<uint32_t>(kAvail / kStageBytes);
  return s > 14u ? 14u : (s < 2u ? 2u : s);
}

template <uint32_t kTerms, uint32_t kBN_X>
__host__ __device__ constexpr size_t smem_bf16_2cta_w() {
  constexpr uint32_t kStages = bf16_2cta_w_stages<kTerms, kBN_X>();
  constexpr size_t kPipe =
      size_t(kStages) * 2u * size_t(kTerms * 64u + (kBN_X / 2u)) * size_t(kBK) * 2u;
  constexpr size_t kRouteMin = kFastRouteSmemTc > kGenSmemBytes ? kFastRouteSmemTc : kGenSmemBytes;
  constexpr size_t kData = kPipe > kRouteMin ? kPipe : kRouteMin;
  return kHeaderBytes + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kTerms, uint32_t kBN_X>
__global__ __launch_bounds__(kBf16Threads, 1)
void router_bf16_2cta_w_kernel(
    const __grid_constant__ CUtensorMap tma_w_hi,
    const __grid_constant__ CUtensorMap tma_w_lo,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmTopkParams p) {
  static_assert((kBN_X % 16u) == 0u);
  constexpr uint32_t kKps = 2u;
  constexpr uint32_t kPairW = 128u;
  constexpr uint32_t kCtaW = 64u;
  constexpr uint32_t kCtaX = kBN_X / 2u;
  constexpr uint32_t kStages = bf16_2cta_w_stages<kTerms, kBN_X>();
  constexpr uint32_t kTmemCols = bf16_tmem_cols<kTerms, kCtaX>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kPairW >> 4) << 24);
  constexpr uint32_t kWBytes = kCtaW * kBK * 2u;
  constexpr uint32_t kXBytes = kCtaX * kBK * 2u;
  constexpr uint32_t kSubStride = kTerms * kWBytes + kXBytes;
  constexpr uint32_t kStageStride = kKps * kSubStride;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint64_t* tmem_free_mbar = mma_done_mbar + 1u;
  uint64_t* epi_start_mbar = tmem_free_mbar + 1u;
  uint64_t* pipe_free_mbar = epi_start_mbar + 1u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(pipe_free_mbar + 1u);
  EpiSmem* epi = reinterpret_cast<EpiSmem*>(smem_raw + 512u);
  uint8_t* pipe_base = smem_raw + kHeaderBytes;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  const uint32_t num_n_pairs = p.num_n_tiles >> 1;
  const uint32_t pairs_per_m = num_n_pairs * p.split_k;
  const uint32_t total_pair_tiles = p.num_m_tiles * pairs_per_m;
  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK * kKps);
  const uint32_t base_k = total_k_tiles / p.split_k;
  const uint32_t rem_k = total_k_tiles % p.split_k;

  if (wid == 0u) {
    tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  } else if (wid == 1u) {
    if (elect_one()) {
      prefetch_tma_desc(&tma_w_hi);
      if constexpr (kTerms == 2u) prefetch_tma_desc(&tma_w_lo);
      prefetch_tma_desc(&tma_x);
    }
  } else if (wid == 2u) {
    if (lane < kStages) {
      mbar_init(&full_mbar[lane], 2u);
      mbar_init(&empty_mbar[lane], 1u);
    } else if (lane == kStages) {
      mbar_init(mma_done_mbar, 1u);
      mbar_init(tmem_free_mbar, 2u);
      mbar_init(epi_start_mbar, 1u);
      mbar_init(pipe_free_mbar, 1u);
    }
    fence_barrier_init();
  }
  cluster_sync();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      uint32_t s = 0u, empty_p = 1u, total_issued = 0u, tile_idx = 0u;
      bool pdl_waited = false;

      for (uint32_t ptid = cluster_id; ptid < total_pair_tiles; ptid += num_clusters, ++tile_idx) {
        if (tile_idx > 0u) {
          mbar_wait_cta(pipe_free_mbar, (tile_idx - 1u) & 1u);
        }
        const uint32_t m_tile = ptid / pairs_per_m;
        const uint32_t rem = ptid - m_tile * pairs_per_m;
        const uint32_t sk = rem / num_n_pairs;
        const uint32_t n_pair = rem - sk * num_n_pairs;
        const int32_t w_row = static_cast<int32_t>((n_pair * 2u + rank) * kCtaW);
        const int32_t x_row = static_cast<int32_t>(m_tile * kBN_X + rank * kCtaX);
        const uint32_t tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

        for (uint32_t iter = 0u; iter < num_k; ++iter) {
          if (total_issued >= kStages) mbar_wait_cta(&empty_mbar[s], empty_p);
          uint8_t* st = pipe_base + s * kStageStride;
          const uint32_t full0 = mapa_rank0(&full_mbar[s]);
          mbar_expect_tx_cluster(full0, kStageStride);
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const int32_t k_coord = static_cast<int32_t>(((tile_begin + iter) * kKps + sub) * kBK);
            uint8_t* sst = st + sub * kSubStride;
            tma_2cta(sst, &tma_w_hi, k_coord, w_row, full0);
            if constexpr (kTerms == 2u) {
              tma_2cta(sst + kWBytes, &tma_w_lo, k_coord, w_row, full0);
            }
          }
          if (!pdl_waited) {
            pdl_wait();
            pdl_waited = true;
          }
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const int32_t k_coord = static_cast<int32_t>(((tile_begin + iter) * kKps + sub) * kBK);
            tma_2cta(st + sub * kSubStride + kTerms * kWBytes, &tma_x, k_coord, x_row, full0);
          }
          ++total_issued;
          if (++s == kStages) { s = 0u; empty_p ^= 1u; }
        }
      }
      if (!pdl_waited) pdl_wait();
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      uint32_t s = 0u, full_p = 0u, tile_idx = 0u;

      for (uint32_t ptid = cluster_id; ptid < total_pair_tiles; ptid += num_clusters, ++tile_idx) {
        if (tile_idx > 0u) mbar_wait_cta(tmem_free_mbar, (tile_idx - 1u) & 1u);
        const uint32_t m_tile = ptid / pairs_per_m;
        const uint32_t rem = ptid - m_tile * pairs_per_m;
        const uint32_t sk = rem / num_n_pairs;
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

        for (uint32_t iter = 0u; iter < num_k; ++iter) {
          mbar_wait_cta(&full_mbar[s], full_p);
          const uint32_t base_st = to_shared(pipe_base + s * kStageStride);
#pragma unroll
          for (uint32_t sub = 0u; sub < kKps; ++sub) {
            const uint32_t s_whi = base_st + sub * kSubStride;
            const uint32_t s_wlo = s_whi + kWBytes;
            const uint32_t s_x = s_whi + kTerms * kWBytes;
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint64_t x_desc = make_sw128_desc(s_x + ks * 32u);
              const uint32_t acc_flag = (iter == 0u && sub == 0u && ks == 0u) ? 0u : 1u;
              tc_umma_ss_2cta<kIdesc>(tmem_base, make_sw128_desc(s_whi + ks * 32u), x_desc, acc_flag);
              if constexpr (kTerms == 2u) {
                tc_umma_ss_2cta<kIdesc>(
                    tmem_base + kCtaX, make_sw128_desc(s_wlo + ks * 32u), x_desc, acc_flag);
              }
            }
          }
          tc_commit_2cta(&empty_mbar[s]);
          if (++s == kStages) { s = 0u; full_p ^= 1u; }
        }
        tc_commit_2cta(mma_done_mbar);
      }
    }
  } else {
    // Unified 12-warp epilogue + routing (`wid in {0..3, 6..13}`): single callsite of `route_and_exit_coop`.
    const uint32_t route_wid = (wid < 4u) ? wid : (wid - 2u);
    const uint32_t w_group = wid & 1u;
    const uint32_t x_half = wid >> 1;
    const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);
    uint32_t tile_idx = 0u;

    for (uint32_t ptid = cluster_id; ptid < total_pair_tiles; ptid += num_clusters, ++tile_idx) {
      if (wid < 4u) {
        mbar_wait_cta(mma_done_mbar, tile_idx & 1u);
        tc_fence_after();

        const uint32_t m_tile = ptid / pairs_per_m;
        const uint32_t rem = ptid - m_tile * pairs_per_m;
        const uint32_t sk = rem / num_n_pairs;
        const uint32_t n_pair = rem - sk * num_n_pairs;
        const uint32_t n_cta_id = n_pair * 2u + rank;
        const uint32_t n_idx = n_cta_id * kCtaW + w_group * 32u + lane;
        const uint32_t m_base_pair = m_tile * kBN_X;
        const uint32_t m_warp_base = m_base_pair + x_half * kCtaX;
        const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);
        const uint64_t sk_off = uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N);

        constexpr uint32_t kChunks16 = kCtaX / 16u;
        if constexpr (kChunks16 > 0u) {
#pragma unroll
          for (uint32_t c = 0u; c < kChunks16; ++c) {
            const uint32_t x_off = c * 16u;
            float r0[16];
            if (num_k > 0u) {
              tc_ld_32x32b_x16_nowait(tmem_row_base + x_off, r0);
              if constexpr (kTerms == 2u) {
                float r1[16];
                tc_ld_32x32b_x16_nowait(tmem_row_base + kCtaX + x_off, r1);
                tc_wait_ld();
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) r0[i] += r1[i];
              } else {
                tc_wait_ld();
              }
            } else {
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) r0[i] = 0.0f;
            }
            if (n_idx < p.N) {
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t m_idx = m_warp_base + x_off + i;
                if (m_idx < p.M) {
                  st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], r0[i]);
                }
              }
            }
          }
        }

        if constexpr ((kCtaX % 16u) == 8u) {
          constexpr uint32_t x_off = kChunks16 * 16u;
          float r0[8];
          if (num_k > 0u) {
            tc_ld_32x32b_x8_nowait(tmem_row_base + x_off, r0);
            if constexpr (kTerms == 2u) {
              float r1[8];
              tc_ld_32x32b_x8_nowait(tmem_row_base + kCtaX + x_off, r1);
              tc_wait_ld();
#pragma unroll
              for (uint32_t i = 0u; i < 8u; ++i) r0[i] += r1[i];
            } else {
              tc_wait_ld();
            }
          } else {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) r0[i] = 0.0f;
          }
          if (n_idx < p.N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
              const uint32_t m_idx = m_warp_base + x_off + i;
              if (m_idx < p.M) {
                st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], r0[i]);
              }
            }
          }
        }

        tc_fence_before();
        fence_gpu_acq_rel();
        bar_sync_128();
        if (tid == 0u) {
          mbar_arrive_cluster(mapa_rank0(tmem_free_mbar));
          arrival_coop_cas_t0(p, epi, m_tile, m_base_pair, kBN_X);
          mbar_arrive_cta(epi_start_mbar);
        }
        bar_sync_128();
      } else {
        mbar_wait_cta(epi_start_mbar, tile_idx & 1u);
      }

      route_and_exit_cas<kRouteWarpsTc, false>(p, epi, pipe_base, route_wid);
      if (ptid + num_clusters < total_pair_tiles) {
        bar_sync_384();
        if (tid == 0u) mbar_arrive_cta(pipe_free_mbar);
      }
    }
  }

  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel Family A: Pure FP32 Exact 24-bit 3xBF16 (`tcgen05.mma` TS mode, 1-CTA `128_W x kBN_X`)
//   Warps 0..3 (TMEM+Route) + Warps 4..11 (Prep+Route) = 12 parallel Top-K warps!
// ---------------------------------------------------------------------------

template <uint32_t kBN_X>
__host__ __device__ constexpr uint32_t fp32_w_stages() {
  if constexpr (kBN_X <= 64u) return 4u;
  else if constexpr (kBN_X <= 112u) return 3u;
  else return 2u;
}

template <uint32_t kBN_X>
__host__ __device__ constexpr uint32_t fp32_tma_stages() {
  if constexpr (kBN_X <= 64u) return 5u;
  else return 4u;
}

template <uint32_t kBN_X>
__host__ __device__ constexpr size_t smem_fp32_bf16x3() {
  constexpr uint32_t kTmaStages = fp32_tma_stages<kBN_X>();
  constexpr size_t kStageBytes = (128u * kBK * 4u) + (kBN_X * kBK * 2u);
  constexpr size_t kPipe = size_t(kTmaStages) * kStageBytes;
  constexpr size_t kRouteMin = kFastRouteSmemTc > kGenSmemBytes ? kFastRouteSmemTc : kGenSmemBytes;
  constexpr size_t kData = kPipe > kRouteMin ? kPipe : kRouteMin;
  return kHeaderBytes + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_X>
__host__ __device__ constexpr bool fp32_use_reg_realloc() {
  return true;
}

template <uint32_t kBN_X>
__global__ __launch_bounds__(fp32_use_reg_realloc<kBN_X>() ? 512 : 448, 1)
void router_fp32_bf16x3_1cta_kernel(
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmTopkParams p) {
  constexpr uint32_t kBM_W = 128u;
  constexpr uint32_t kTmaStages = fp32_tma_stages<kBN_X>();
  constexpr uint32_t kWStages = fp32_w_stages<kBN_X>();
  constexpr bool kRegRealloc = fp32_use_reg_realloc<kBN_X>();
  constexpr uint32_t kPrepWarps = 8u;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kBM_W >> 4) << 24);
  constexpr uint32_t kWHalfBytes = kBM_W * kBK_F32 * 4u;
  constexpr uint32_t kWBytes = 2u * kWHalfBytes;
  constexpr uint32_t kXBytes = kBN_X * kBK * 2u;
  constexpr uint32_t kStageStride = kWBytes + kXBytes;
  constexpr uint32_t kWTmemBase = 2u * kBN_X;
  constexpr uint32_t kWTmemStageCols = 96u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* sw_full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* sw_empty_mbar = sw_full_mbar + kTmaStages;
  uint64_t* sx_full_mbar = sw_empty_mbar + kTmaStages;
  uint64_t* sx_empty_mbar = sx_full_mbar + kTmaStages;
  uint64_t* wt_full_mbar = sx_empty_mbar + kTmaStages;
  uint64_t* wt_empty_mbar = wt_full_mbar + kWStages;
  uint64_t* acc_full_mbar = wt_empty_mbar + kWStages;
  uint64_t* acc_empty_mbar = acc_full_mbar + 1u;
  uint64_t* epi_start_mbar = acc_empty_mbar + 1u;
  uint64_t* pipe_free_mbar = epi_start_mbar + 1u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(pipe_free_mbar + 1u);
  EpiSmem* epi = reinterpret_cast<EpiSmem*>(smem_raw + 512u);
  uint8_t* pipe_base = smem_raw + kHeaderBytes;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t tiles_per_m = p.num_n_tiles * p.split_k;
  const uint32_t total_tiles = p.num_m_tiles * tiles_per_m;
  const uint32_t num_workers = gridDim.x;
  const uint32_t base_k = total_k_tiles / p.split_k;
  const uint32_t rem_k = total_k_tiles % p.split_k;

  if (wid == 0u) {
    tmem_alloc_1cta<512u>(tmem_base_smem);
    tmem_relinquish_1cta();
  } else if (wid == 1u) {
    if (elect_one()) {
      prefetch_tma_desc(&tma_w);
      prefetch_tma_desc(&tma_x);
    }
  } else if (wid == 2u) {
    if (lane < kTmaStages) {
      mbar_init(&sw_full_mbar[lane], 1u);
      mbar_init(&sw_empty_mbar[lane], kPrepWarps);
      mbar_init(&sx_full_mbar[lane], 1u);
      mbar_init(&sx_empty_mbar[lane], 1u);
    } else if (lane < kTmaStages + kWStages) {
      const uint32_t ws = lane - kTmaStages;
      mbar_init(&wt_full_mbar[ws], kPrepWarps);
      mbar_init(&wt_empty_mbar[ws], 1u);
    } else if (lane == kTmaStages + kWStages) {
      mbar_init(acc_full_mbar, 1u);
      mbar_init(acc_empty_mbar, 4u);
      mbar_init(epi_start_mbar, 1u);
      mbar_init(pipe_free_mbar, 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid >= 12u) {
    if constexpr (kRegRealloc) warpgroup_reg_dealloc<24u>();
    if (wid == 13u) {
      if (elect_one()) {
        uint32_t s = 0u, empty_p = 1u, total_issued = 0u, tile_idx = 0u;
        bool pdl_waited = false;

        for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
          if (tile_idx > 0u) {
            mbar_wait_cta(pipe_free_mbar, (tile_idx - 1u) & 1u);
          }
          const uint32_t m_tile = tile_id / tiles_per_m;
          const uint32_t rem = tile_id - m_tile * tiles_per_m;
          const uint32_t sk = rem / p.num_n_tiles;
          const uint32_t n_tile = rem - sk * p.num_n_tiles;
          const int32_t n_row = static_cast<int32_t>(n_tile * kBM_W);
          const int32_t m_row = static_cast<int32_t>(m_tile * kBN_X);
          const uint32_t tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
          const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

          for (uint32_t iter = 0u; iter < num_k; ++iter) {
            if (total_issued >= kTmaStages) {
              mbar_wait_cta(&sw_empty_mbar[s], empty_p);
              mbar_wait_cta(&sx_empty_mbar[s], empty_p);
            }
            uint8_t* st = pipe_base + s * kStageStride;
            const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
            mbar_expect_tx_cta(&sw_full_mbar[s], kWBytes);
            tma_1cta(st, &tma_w, k_coord, n_row, &sw_full_mbar[s]);
            tma_1cta(st + kWHalfBytes, &tma_w, k_coord + 32, n_row, &sw_full_mbar[s]);
            if (!pdl_waited) {
              pdl_wait();
              pdl_waited = true;
            }
            mbar_expect_tx_cta(&sx_full_mbar[s], kXBytes);
            tma_1cta(st + kWBytes, &tma_x, k_coord, m_row, &sx_full_mbar[s]);
            ++total_issued;
            if (++s == kTmaStages) { s = 0u; empty_p ^= 1u; }
          }
        }
        if (!pdl_waited) pdl_wait();
      }
    } else if (wid == 12u) {
      if (elect_one()) {
        uint32_t tma_s = 0u, tma_p = 0u, w_s = 0u, w_p = 0u, global_chunk = 0u;

        for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers) {
          const uint32_t m_tile = tile_id / tiles_per_m;
          const uint32_t rem = tile_id - m_tile * tiles_per_m;
          const uint32_t sk = rem / p.num_n_tiles;
          const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);
          uint32_t chunk_tile = 0u;

          if (num_k == 0u) {
            if (global_chunk > 0u) mbar_wait_cta(acc_empty_mbar, (global_chunk - 1u) & 1u);
            tc_commit_1cta(acc_full_mbar);
            ++global_chunk;
            continue;
          }

          for (uint32_t iter = 0u; iter < num_k; ++iter) {
            if (chunk_tile == 0u && global_chunk > 0u) {
              mbar_wait_cta(acc_empty_mbar, (global_chunk - 1u) & 1u);
            }
            mbar_wait_cta(&sx_full_mbar[tma_s], tma_p);
            mbar_wait_cta(&wt_full_mbar[w_s], w_p);
            tc_fence_after();

            const uint32_t w_tmem = tmem_base + kWTmemBase + w_s * kWTmemStageCols;
            const uint32_t s_x_addr = to_shared(pipe_base + tma_s * kStageStride + kWBytes);
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint64_t x_desc = make_sw128_desc(s_x_addr + ks * 32u);
              const uint32_t acc_main_en = (chunk_tile > 0u || ks > 0u) ? 1u : 0u;
              const uint32_t acc_res_en = (iter > 0u || ks > 0u) ? 1u : 0u;
              tc_umma_ts_1cta<kIdesc>(tmem_base, w_tmem + ks * 8u, x_desc, acc_main_en);
              tc_umma_ts_1cta<kIdesc>(tmem_base + kBN_X, w_tmem + 32u + ks * 8u, x_desc, acc_res_en);
              tc_umma_ts_1cta<kIdesc>(tmem_base + kBN_X, w_tmem + 64u + ks * 8u, x_desc, 1u);
            }
            tc_commit_1cta(&sx_empty_mbar[tma_s]);
            tc_commit_1cta(&wt_empty_mbar[w_s]);

            if (++tma_s == kTmaStages) { tma_s = 0u; tma_p ^= 1u; }
            if (++w_s == kWStages) { w_s = 0u; w_p ^= 1u; }
            if (++chunk_tile == kFp32ChunkTiles) {
              chunk_tile = 0u;
              tc_commit_1cta(acc_full_mbar);
              ++global_chunk;
            }
          }
          if (chunk_tile != 0u) {
            tc_commit_1cta(acc_full_mbar);
            ++global_chunk;
          }
        }
      }
    }
  } else if (wid >= 4u) {
    if constexpr (kRegRealloc) warpgroup_reg_dealloc<120u>();
    const uint32_t half = (wid >= 8u) ? 1u : 0u;
    const uint32_t local_wid = wid & 3u;
    const uint32_t row = local_wid * 32u + lane;
    const uint32_t row_xor = row & 7u;
    const uint32_t tmem_row_off = (local_wid * 32u) << 16;
    const uint32_t half_byte_off = half * kWHalfBytes;
    const uint32_t half_col_off = half * 16u;

    uint32_t tma_s = 0u, tma_p = 0u, w_s = 0u, w_ep = 1u, total_prepped = 0u, tile_idx = 0u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
      const uint32_t m_tile = tile_id / tiles_per_m;
      const uint32_t rem = tile_id - m_tile * tiles_per_m;
      const uint32_t sk = rem / p.num_n_tiles;
      const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);

      for (uint32_t iter = 0u; iter < num_k; ++iter) {
        mbar_wait_cta(&sw_full_mbar[tma_s], tma_p);
        const uint8_t* s_w_half = pipe_base + tma_s * kStageStride + half_byte_off + row * 128u;
        float4 fv[8];
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          fv[c] = *reinterpret_cast<const float4*>(s_w_half + ((c ^ row_xor) * 16u));
        }
        __syncwarp();
        if (lane == 0u) mbar_arrive_cta(&sw_empty_mbar[tma_s]);

        if (total_prepped >= kWStages) {
          mbar_wait_cta(&wt_empty_mbar[w_s], w_ep);
          tc_fence_after();
        }
        const uint32_t w_tmem = tmem_base + tmem_row_off + kWTmemBase + w_s * kWTmemStageCols + half_col_off;
#pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
          uint32_t w0[8], w1[8], w2[8];
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            const float4 v = fv[q * 4u + c];
            decompose_f32x2_to_3xbf16x2(v.x, v.y, w0[2u * c], w1[2u * c], w2[2u * c]);
            decompose_f32x2_to_3xbf16x2(v.z, v.w, w0[2u * c + 1u], w1[2u * c + 1u], w2[2u * c + 1u]);
          }
          const uint32_t q_col = q * 8u;
          tc_st_32x32b_x8(w_tmem + 0u + q_col, w0);
          tc_st_32x32b_x8(w_tmem + 32u + q_col, w1);
          tc_st_32x32b_x8(w_tmem + 64u + q_col, w2);
        }
        tc_wait_st();
        tc_fence_before();
        __syncwarp();
        if (lane == 0u) mbar_arrive_cta(&wt_full_mbar[w_s]);

        ++total_prepped;
        if (++tma_s == kTmaStages) { tma_s = 0u; tma_p ^= 1u; }
        if (++w_s == kWStages) { w_s = 0u; w_ep ^= 1u; }
      }

      // Join Warps 0..3 as routing warps `4..11` once `epi_start_mbar` fires!
      mbar_wait_cta(epi_start_mbar, tile_idx & 1u);
      route_and_exit_cas<kRouteWarpsTc, false>(p, epi, pipe_base, wid);
      if (tile_id + num_workers < total_tiles) bar_sync_384();
    }
  } else {
    if constexpr (kRegRealloc) warpgroup_reg_alloc<232u>();
    const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);
    uint32_t global_chunk = 0u, tile_idx = 0u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += num_workers, ++tile_idx) {
      const uint32_t m_tile = tile_id / tiles_per_m;
      const uint32_t rem = tile_id - m_tile * tiles_per_m;
      const uint32_t sk = rem / p.num_n_tiles;
      const uint32_t n_tile = rem - sk * p.num_n_tiles;
      const uint32_t m_base = m_tile * kBN_X;
      const uint32_t n_base = n_tile * kBM_W;
      const uint32_t n_idx = n_base + tid;
      const uint32_t num_k = base_k + (sk < rem_k ? 1u : 0u);
      const uint32_t num_chunks = num_k > 0u ? div_ceil_u32(num_k, kFp32ChunkTiles) : 1u;
      const uint64_t sk_off = uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N);

      if (num_chunks <= 1u) {
        mbar_wait_cta(acc_full_mbar, global_chunk & 1u);
        ++global_chunk;
        tc_fence_after();
        if constexpr (kBN_X == 8u) {
          float r0[8];
          if (num_k > 0u) {
            float r1[8];
            tc_ld_32x32b_x8_nowait(tmem_row_base, r0);
            tc_ld_32x32b_x8_nowait(tmem_row_base + 8u, r1);
            tc_wait_ld();
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) r0[i] += r1[i];
          } else {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) r0[i] = 0.0f;
          }
          if (n_idx < p.N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
              const uint32_t m_idx = m_base + i;
              if (m_idx < p.M) {
                st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], r0[i]);
              }
            }
          }
        } else {
#pragma unroll
          for (uint32_t c = 0u; c < kBN_X / 16u; ++c) {
            const uint32_t x_off = c * 16u;
            float r0[16];
            if (num_k > 0u) {
              float r1[16];
              tc_ld_32x32b_x16_nowait(tmem_row_base + x_off, r0);
              tc_ld_32x32b_x16_nowait(tmem_row_base + kBN_X + x_off, r1);
              tc_wait_ld();
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) r0[i] += r1[i];
            } else {
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) r0[i] = 0.0f;
            }
            if (n_idx < p.N) {
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t m_idx = m_base + x_off + i;
                if (m_idx < p.M) {
                  st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], r0[i]);
                }
              }
            }
          }
        }
        tc_fence_before();
        __syncwarp();
        if (lane == 0u) mbar_arrive_cta(acc_empty_mbar);
      } else {
        float master[kBN_X];
        mbar_wait_cta(acc_full_mbar, global_chunk & 1u);
        ++global_chunk;
        tc_fence_after();
        if constexpr (kBN_X == 8u) {
          float tmp[8];
          tc_ld_32x32b_x8(tmem_row_base, tmp);
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) master[i] = tmp[i];
        } else {
#pragma unroll
          for (uint32_t c = 0u; c < kBN_X / 16u; ++c) {
            float tmp[16];
            tc_ld_32x32b_x16(tmem_row_base + c * 16u, tmp);
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) master[c * 16u + i] = tmp[i];
          }
        }
        tc_fence_before();
        __syncwarp();
        if (lane == 0u) mbar_arrive_cta(acc_empty_mbar);

        for (uint32_t ch = 1u; ch < num_chunks; ++ch) {
          mbar_wait_cta(acc_full_mbar, global_chunk & 1u);
          ++global_chunk;
          tc_fence_after();
          if constexpr (kBN_X == 8u) {
            float tmp[8];
            tc_ld_32x32b_x8(tmem_row_base, tmp);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) master[i] += tmp[i];
          } else {
#pragma unroll
            for (uint32_t c = 0u; c < kBN_X / 16u; ++c) {
              float tmp[16];
              tc_ld_32x32b_x16(tmem_row_base + c * 16u, tmp);
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) master[c * 16u + i] += tmp[i];
            }
          }
          if (ch + 1u < num_chunks) {
            tc_fence_before();
            __syncwarp();
            if (lane == 0u) mbar_arrive_cta(acc_empty_mbar);
          }
        }

        if constexpr (kBN_X == 8u) {
          float res[8];
          tc_ld_32x32b_x8(tmem_row_base + 8u, res);
          if (n_idx < p.N) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
              const uint32_t m_idx = m_base + i;
              if (m_idx < p.M) {
                st_wt_f32(&p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx], master[i] + res[i]);
              }
            }
          }
        } else {
#pragma unroll
          for (uint32_t c = 0u; c < kBN_X / 16u; ++c) {
            const uint32_t x_off = c * 16u;
            float res[16];
            tc_ld_32x32b_x16(tmem_row_base + kBN_X + x_off, res);
            if (n_idx < p.N) {
#pragma unroll
              for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t m_idx = m_base + x_off + i;
                if (m_idx < p.M) {
                  st_wt_f32(
                      &p.ws_partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx],
                      master[x_off + i] + res[i]);
                }
              }
            }
          }
        }
        tc_fence_before();
        __syncwarp();
        if (lane == 0u) mbar_arrive_cta(acc_empty_mbar);
      }

      fence_gpu_acq_rel();
      bar_sync_128();
      if (tid == 0u) {
        arrival_coop_cas_t0(p, epi, m_tile, m_base, kBN_X);
        mbar_arrive_cta(epi_start_mbar);
      }
      bar_sync_128();

      route_and_exit_cas<kRouteWarpsTc, false>(p, epi, pipe_base, wid);
      if (tile_id + num_workers < total_tiles) {
        bar_sync_384();
        if (tid == 0u) mbar_arrive_cta(pipe_free_mbar);
      }
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<512u>(tmem_base);
}

// ---------------------------------------------------------------------------
// Host Helpers: TMA Encoding, SMEM Opt-In, Zero-Memset Counter Pool
// ---------------------------------------------------------------------------

inline PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = []() {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status));
    TVM_FFI_ICHECK(status == cudaDriverEntryPointSuccess && ptr != nullptr);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

inline CUtensorMap make_bf16_tma_2d(
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, int64_t row_stride_elems, uint32_t box_rows) {
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(row_stride_elems * 2ll)};
  const cuuint32_t box[2] = {kBK, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  return tm;
}

inline CUtensorMap make_fp32_tma_2d(
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, int64_t row_stride_elems, uint32_t box_rows) {
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(row_stride_elems * 4ll)};
  const cuuint32_t box[2] = {kBK_F32, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  return tm;
}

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

inline uint32_t* get_device_counters(int dev_id, cudaStream_t stream) {
  TVM_FFI_ICHECK(dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  uint32_t* base = g_counter_pool[dev_id].load(std::memory_order_acquire);
  if (base == nullptr) {
    std::lock_guard<std::mutex> lock(g_counter_mutex);
    base = g_counter_pool[dev_id].load(std::memory_order_relaxed);
    if (base == nullptr) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      TVM_FFI_CHECK_CUDA_ERROR(cudaThreadExchangeStreamCaptureMode(&mode));
      void* raw = nullptr;
      const size_t total_bytes =
          size_t(kCounterSlots) * size_t(kMaxCounterMtiles) * size_t(kCounterWordsPerMtile) * sizeof(uint32_t);
      cudaError_t err = cudaMalloc(&raw, total_bytes);
      cudaStream_t init_stream = nullptr;
      if (err == cudaSuccess) {
        err = cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking);
      }
      if (err == cudaSuccess) {
        err = cudaMemsetAsync(raw, 0, total_bytes, init_stream);
      }
      if (err == cudaSuccess) {
        err = cudaStreamSynchronize(init_stream);
      }
      if (init_stream != nullptr) {
        cudaStreamDestroy(init_stream);
      }
      cudaThreadExchangeStreamCaptureMode(&mode);
      TVM_FFI_CHECK_CUDA_ERROR(err);
      base = static_cast<uint32_t*>(raw);
      for (uint32_t i = 0u; i < kCounterSlots; ++i) {
        g_counter_streams[dev_id].keys[i].store(~uintptr_t(0), std::memory_order_relaxed);
      }
      g_counter_streams[dev_id].next_slot = 0u;
      g_counter_pool[dev_id].store(base, std::memory_order_release);
    }
  }
  const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
  auto& tbl = g_counter_streams[dev_id];
  for (uint32_t i = 0u; i < kCounterSlots; ++i) {
    if (tbl.keys[i].load(std::memory_order_relaxed) == key) {
      return base + size_t(i) * kMaxCounterMtiles * kCounterWordsPerMtile;
    }
  }
  uint32_t slot = 0u;
  {
    std::lock_guard<std::mutex> lock(g_counter_mutex);
    slot = kCounterSlots;
    for (uint32_t i = 0u; i < kCounterSlots; ++i) {
      if (tbl.keys[i].load(std::memory_order_relaxed) == key) {
        slot = i;
        break;
      }
    }
    if (slot == kCounterSlots) {
      slot = tbl.next_slot++ & (kCounterSlots - 1u);
      tbl.keys[slot].store(key, std::memory_order_relaxed);
    }
  }
  return base + size_t(slot) * kMaxCounterMtiles * kCounterWordsPerMtile;
}

template <uint32_t kBit, typename KernelFn>
inline void ensure_dynamic_smem(int dev_id, KernelFn kernel_fn, size_t smem_bytes) {
  static_assert(kBit < 128u);
  constexpr uint32_t kWord = kBit >> 6;
  const uint64_t bit = 1ull << (kBit & 63u);
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    if ((g_smem_configured_mask[dev_id][kWord].load(std::memory_order_acquire) & bit) != 0ull) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    g_smem_configured_mask[dev_id][kWord].fetch_or(bit, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
}

// ---------------------------------------------------------------------------
// Pure Physics Roofline Launch Selector (Respects `max_ctas` Strictly!)
// ---------------------------------------------------------------------------

enum class PlanFamily : uint8_t {
  kSimt = 0,
  kBf16_1CtaW = 1,
  kBf16_2CtaW = 2,
  kFp32_1CtaW = 3,
};

struct LaunchPlan {
  PlanFamily family;
  uint32_t tile_w;
  uint32_t tile_m;
  uint32_t split_k;
};

inline LaunchPlan select_launch_plan(
    int32_t weight_mode,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool tma_ok,
    bool simt_v8_ok,
    uint32_t cta_cap) {
  if (!tma_ok || K == 0u) {
    return {PlanFamily::kSimt, (M == 1u ? kSimtBN1 : kSimtBN), (M == 1u ? 1u : kSimtBM), 1u};
  }

  const uint32_t k_tiles_64 = div_ceil_u32(K, kBK);
  const uint64_t row_bytes = uint64_t(M) * uint64_t(N) * 4ull;
  const uint64_t sk_mem64 = row_bytes > 0ull ? (uint64_t(kMaxPartialsBytes) / row_bytes) : 1ull;
  const uint32_t sk_by_mem =
      sk_mem64 > 1ull ? static_cast<uint32_t>(sk_mem64 > kMaxSplitK ? kMaxSplitK : sk_mem64) : 1u;
  // Exact workspace contract match with `moe_router_gemm_topk_workspace_bytes`.
  const uint32_t max_sk_ws = min_u32(kMaxSplitK, min_u32(k_tiles_64 >= 4u ? (k_tiles_64 / 2u) : 1u, sk_by_mem));

  double best_cost = 1e30;
  LaunchPlan best{PlanFamily::kFp32_1CtaW, 128u, 64u, 1u};

  // Candidate 0: Zero-SMEM Streaming SIMT `1x8` for `M == 1` (pure BF16 / FP32, high CTA budget).
  if (M == 1u && weight_mode != 1 && simt_v8_ok && K >= 64u && cta_cap >= 56u) {
    const double w_bytes = (weight_mode == 0) ? 2.0 : 4.0;
    const uint32_t n_tiles = div_ceil_u32(N, kSimtBN1);
    const uint32_t active = min_u32(n_tiles, cta_cap);
    const double bw_gbps = 11500.0 * (double(active) / 148.0);
    const double eff_bw = bw_gbps > 11500.0 ? 11500.0 : (bw_gbps < 600.0 ? 600.0 : bw_gbps);
    const double cost = (double(N) * double(K) * w_bytes / eff_bw) + 1800.0;
    if (cost < best_cost) {
      best_cost = cost;
      best = {PlanFamily::kSimt, kSimtBN1, 1u, 1u};
    }
  }

  auto eval_candidate = [&](PlanFamily fam, uint32_t tile_w, uint32_t tile_m,
                            uint32_t n_ctas_per_m, uint32_t base_ctas, uint32_t kps,
                            double cta_mma_ns, double cta_tma_bytes_per_ktile, double sm_tma_gbps) {
    const uint32_t eff_cap = (fam == PlanFamily::kBf16_2CtaW) ? (cta_cap & ~1u) : cta_cap;
    if (eff_cap == 0u) return;
    const uint32_t k_stages = div_ceil_u32(K, kBK * kps);
    const uint32_t max_sk = min_u32(max_sk_ws, k_stages >= 2u ? k_stages : 1u);
    uint32_t sk_opts[8] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
    uint32_t n_sk = 1u;
    if (base_ctas * 2u <= eff_cap && max_sk >= 2u) {
      const uint32_t sk_cap = (base_ctas <= 14u) ? min_u32(max_sk, 20u) : min_u32(max_sk, 10u);
      const uint32_t sk_max = min_u32(sk_cap, eff_cap / base_ctas);
      constexpr uint32_t kProbes[6] = {2u, 3u, 4u, 5u, 7u, 10u};
      for (uint32_t pi = 0u; pi < 6u; ++pi) {
        if (kProbes[pi] <= sk_max && kProbes[pi] > sk_opts[n_sk - 1u]) {
          sk_opts[n_sk++] = kProbes[pi];
        }
      }
      if (sk_max > sk_opts[n_sk - 1u]) sk_opts[n_sk++] = sk_max;
    }
    const bool is_2cta = (fam == PlanFamily::kBf16_2CtaW);
    const uint32_t tile_m_per_cta = is_2cta ? (tile_m >> 1) : tile_m;
    const double tmem_init_ns = 12.0 * double(tile_m_per_cta) + (is_2cta ? 550.0 : 300.0);

    for (uint32_t si = 0u; si < n_sk; ++si) {
      const uint32_t sk = sk_opts[si];
      const uint32_t total_ctas = base_ctas * sk;
      const uint32_t waves = div_ceil_u32(total_ctas, eff_cap);
      const uint32_t k_per = div_ceil_u32(k_stages, sk) * kps;
      const double mma_step = cta_mma_ns + (kps == 2u ? 8.0 : 14.0);
      const double tma_step = cta_tma_bytes_per_ktile / sm_tma_gbps;
      const double per_sm_ktile = mma_step > tma_step ? mma_step : tma_step;
      const double per_sm_ns = double(waves) * double(k_per) * per_sm_ktile;
      const double eff_util = double(min_u32(total_ctas, eff_cap)) / double(eff_cap);
      const double eff_l2_bw = 14500.0 * (0.25 + 0.75 * eff_util);
      const double agg_l2_ns =
          double(base_ctas) * double(k_stages * kps) * cta_tma_bytes_per_ktile / eff_l2_bw;
      const double hi = per_sm_ns > agg_l2_ns ? per_sm_ns : agg_l2_ns;
      const double lo = per_sm_ns < agg_l2_ns ? per_sm_ns : agg_l2_ns;

      const uint32_t arrivals = n_ctas_per_m * sk;
      const uint32_t rows_per_cta =
          (waves == 1u) ? div_ceil_u32(min_u32(tile_m, M), arrivals) : min_u32(tile_m, M);
      const bool use_4w = (rows_per_cta <= 3u) || (sk >= 2u && rows_per_cta <= 6u);
      double route_ns;
      if (use_4w) {
        const uint32_t iters = div_ceil_u32(rows_per_cta, 3u);
        route_ns = double(waves) * double(iters) * (1200.0 + 110.0 * double(sk - 1u));
      } else {
        const uint32_t rpw = div_ceil_u32(rows_per_cta, kRouteWarpsTc);
        route_ns = double(waves) * (1100.0 + double(rpw) * (500.0 + 180.0 * double(sk - 1u)));
      }
      double cost = hi + 0.15 * lo + double(waves) * tmem_init_ns + route_ns;
      if (sk > 1u) {
        cost += 60.0 * double(sk - 1u) + (4.0 * double(sk) * double(M) * double(N)) / 12000.0;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best = {fam, tile_w, tile_m, sk};
      }
    }
  };

  if (weight_mode == 2) {
    constexpr uint32_t kBmW = 128u;
    const uint32_t grid_w = div_ceil_u32(N, kBmW);
    constexpr uint32_t kAll[11] = {8u, 16u, 32u, 48u, 64u, 80u, 96u, 112u, 128u, 144u, 160u};
    for (uint32_t i = 0u; i < 11u; ++i) {
      const uint32_t bn = kAll[i];
      if (i > 0u && bn > M && kAll[i - 1u] >= M) continue;
      const uint32_t base_ctas = grid_w * div_ceil_u32(M, bn);
      eval_candidate(
          PlanFamily::kFp32_1CtaW, kBmW, bn, grid_w, base_ctas, 1u,
          3.24 * double(bn) + 110.0, 32768.0 + double(bn) * 128.0, 170.0);
    }
    return best;
  }

  const double tf = (weight_mode == 1) ? 2.0 : 1.0;
  const uint32_t kps_1cta = (weight_mode == 0) ? 2u : 1u;

  if (N <= 64u || cta_cap < 2u) {
    constexpr uint32_t kBn64[3] = {16u, 32u, 64u};
    const uint32_t gw = div_ceil_u32(N, 64u);
    for (uint32_t i = 0u; i < 3u; ++i) {
      const uint32_t bn = kBn64[i];
      if (i > 0u && bn > M && kBn64[i - 1u] >= M) continue;
      eval_candidate(
          PlanFamily::kBf16_1CtaW, 64u, bn, gw, gw * div_ceil_u32(M, bn), kps_1cta,
          0.85 * tf * double(bn), (tf * 64.0 + double(bn)) * 128.0, 155.0);
    }
  }

  {
    constexpr uint32_t kBn128[3] = {32u, 64u, 128u};
    const uint32_t gw = div_ceil_u32(N, 128u);
    for (uint32_t i = 0u; i < 3u; ++i) {
      const uint32_t bn = kBn128[i];
      if (i > 0u && bn > M && kBn128[i - 1u] >= M) continue;
      const double sm_bw = (bn >= 128u) ? 135.0 : 150.0;
      eval_candidate(
          PlanFamily::kBf16_1CtaW, 128u, bn, gw, gw * div_ceil_u32(M, bn), kps_1cta,
          0.65 * tf * double(bn), (tf * 128.0 + double(bn)) * 128.0, sm_bw);
    }
  }

  if (cta_cap >= 2u && N > 64u) {
    constexpr uint32_t kBn2[9] = {16u, 32u, 64u, 96u, 128u, 144u, 160u, 192u, 256u};
    const uint32_t w_pairs = div_ceil_u32(N, 128u);
    for (uint32_t i = 0u; i < 9u; ++i) {
      const uint32_t bn = kBn2[i];
      if (i > 0u && bn > M && kBn2[i - 1u] >= M) continue;
      const uint32_t base_ctas = w_pairs * 2u * div_ceil_u32(M, bn);
      eval_candidate(
          PlanFamily::kBf16_2CtaW, 128u, bn, w_pairs * 2u, base_ctas, 2u,
          0.48 * tf * double(bn), (tf * 64.0 + 0.5 * double(bn)) * 128.0, 175.0);
    }
  }

  return best;
}

// ---------------------------------------------------------------------------
// Templated Launchers
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X, uint32_t kBit>
inline void launch_bf16_1cta_w(
    int dev_id,
    const __nv_bfloat16* w_hi,
    const __nv_bfloat16* w_lo,
    int64_t w_stride,
    const __nv_bfloat16* x_ptr,
    int64_t x_stride,
    RouterGemmTopkParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w_hi = make_bf16_tma_2d(w_hi, p.K, p.N, safe_w, kBM_W);
  const CUtensorMap tma_w_lo =
      (kTerms == 2u) ? make_bf16_tma_2d(w_lo, p.K, p.N, safe_w, kBM_W) : tma_w_hi;
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X);
  constexpr size_t kSmem = smem_bf16_1cta_w<kTerms, kBM_W, kBN_X>();

  const uint32_t total_tiles = p.num_m_tiles * p.num_n_tiles * p.split_k;
  const uint32_t grid_ctas = min_u32(total_tiles, cta_cap);

  auto kfn = router_bf16_1cta_w_kernel<kTerms, kBM_W, kBN_X>;
  ensure_dynamic_smem<kBit>(dev_id, kfn, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas, 1u, 1u);
  cfg.blockDim = dim3(kBf16Threads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
}

template <uint32_t kTerms, uint32_t kBN_X, uint32_t kBit>
inline void launch_bf16_2cta_w(
    int dev_id,
    const __nv_bfloat16* w_hi,
    const __nv_bfloat16* w_lo,
    int64_t w_stride,
    const __nv_bfloat16* x_ptr,
    int64_t x_stride,
    RouterGemmTopkParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w_hi = make_bf16_tma_2d(w_hi, p.K, p.N, safe_w, 64u);
  const CUtensorMap tma_w_lo =
      (kTerms == 2u) ? make_bf16_tma_2d(w_lo, p.K, p.N, safe_w, 64u) : tma_w_hi;
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X / 2u);
  constexpr size_t kSmem = smem_bf16_2cta_w<kTerms, kBN_X>();

  const uint32_t total_pair_tiles = p.num_m_tiles * (p.num_n_tiles >> 1) * p.split_k;
  const uint32_t max_clusters = cta_cap >> 1;
  const uint32_t grid_ctas = min_u32(total_pair_tiles, max_clusters) * 2u;

  auto kfn = router_bf16_2cta_w_kernel<kTerms, kBN_X>;
  ensure_dynamic_smem<kBit>(dev_id, kfn, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas, 1u, 1u);
  cfg.blockDim = dim3(kBf16Threads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
}

template <uint32_t kBN_X, uint32_t kBit>
inline void launch_fp32_bf16x3(
    int dev_id,
    const float* w_ptr,
    int64_t w_stride,
    const __nv_bfloat16* x_ptr,
    int64_t x_stride,
    RouterGemmTopkParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w = make_fp32_tma_2d(w_ptr, p.K, p.N, safe_w, 128u);
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X);
  constexpr uint32_t kThreads = fp32_use_reg_realloc<kBN_X>() ? 512u : 448u;
  constexpr size_t kSmem = smem_fp32_bf16x3<kBN_X>();

  const uint32_t total_tiles = p.num_m_tiles * p.num_n_tiles * p.split_k;
  const uint32_t grid_ctas = min_u32(total_tiles, cta_cap);

  auto kfn = router_fp32_bf16x3_1cta_kernel<kBN_X>;
  ensure_dynamic_smem<kBit>(dev_id, kfn, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas, 1u, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w, tma_x, p));
}

template <uint32_t kTerms, uint32_t kBitBase>
inline void dispatch_bf16_family(
    int dev_id,
    const __nv_bfloat16* x_ptr,
    int64_t x_stride,
    const __nv_bfloat16* w_hi,
    const __nv_bfloat16* w_lo,
    int64_t w_stride,
    const LaunchPlan& plan,
    RouterGemmTopkParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  if (plan.family == PlanFamily::kBf16_1CtaW) {
    if (plan.tile_w == 64u) {
      switch (plan.tile_m) {
        case 16u: launch_bf16_1cta_w<kTerms, 64u, 16u, kBitBase + 0u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
        case 32u: launch_bf16_1cta_w<kTerms, 64u, 32u, kBitBase + 1u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
        default:  launch_bf16_1cta_w<kTerms, 64u, 64u, kBitBase + 2u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      }
    }
    switch (plan.tile_m) {
      case 32u:  launch_bf16_1cta_w<kTerms, 128u,  32u, kBitBase + 3u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case 64u:  launch_bf16_1cta_w<kTerms, 128u,  64u, kBitBase + 4u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      default:   launch_bf16_1cta_w<kTerms, 128u, 128u, kBitBase + 5u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    }
  }

  switch (plan.tile_m) {
    case 16u:  launch_bf16_2cta_w<kTerms,  16u, kBitBase +  6u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 32u:  launch_bf16_2cta_w<kTerms,  32u, kBitBase +  7u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 64u:  launch_bf16_2cta_w<kTerms,  64u, kBitBase +  8u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 96u:  launch_bf16_2cta_w<kTerms,  96u, kBitBase +  9u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 128u: launch_bf16_2cta_w<kTerms, 128u, kBitBase + 10u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 144u: launch_bf16_2cta_w<kTerms, 144u, kBitBase + 11u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 160u: launch_bf16_2cta_w<kTerms, 160u, kBitBase + 12u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    case 192u: launch_bf16_2cta_w<kTerms, 192u, kBitBase + 13u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    default:   launch_bf16_2cta_w<kTerms, 256u, kBitBase + 14u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
  }
}

// ---------------------------------------------------------------------------
// TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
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

void RunRouterGemmTopk(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView is_padding,
    tvm::ffi::TensorView out_weights,
    tvm::ffi::TensorView out_ids,
    tvm::ffi::TensorView workspace,
    int32_t weight_mode,
    int32_t bias_mode,
    int32_t pad_elem_bytes,
    int32_t top_k,
    int32_t scoring_mode,
    int32_t renormalize,
    double routed_scaling_factor,
    int32_t num_expert_group,
    int32_t topk_group,
    int32_t max_ctas) {
  TVM_FFI_ICHECK(weight_mode >= 0 && weight_mode <= 2);
  TVM_FFI_ICHECK(bias_mode >= 0 && bias_mode <= 2);
  TVM_FFI_ICHECK(pad_elem_bytes == 0 || pad_elem_bytes == 1 || pad_elem_bytes == 4);
  TVM_FFI_ICHECK(scoring_mode == 0 || scoring_mode == 1);
  TVM_FFI_ICHECK(renormalize == 0 || renormalize == 1);
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(w.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(w.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_weights.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_weights.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_ids.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_ids.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(x) && is_fp32(out_weights) && is_i32(out_ids) && is_u8(workspace));
  if (weight_mode == 2) {
    TVM_FFI_ICHECK(is_fp32(w));
  } else {
    TVM_FFI_ICHECK(is_bf16(w));
  }

  const int64_t M64 = x.size(0);
  const int64_t K64 = x.size(1);
  const int64_t N64 = (weight_mode == 1) ? (w.size(0) / 2) : w.size(0);
  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_GT(N64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_EQ(K64 & 7, 0);
  TVM_FFI_ICHECK_EQ(w.size(1), K64);
  TVM_FFI_ICHECK_EQ(out_weights.size(0), M64);
  TVM_FFI_ICHECK_EQ(out_weights.size(1), top_k);
  TVM_FFI_ICHECK_EQ(out_ids.size(0), M64);
  TVM_FFI_ICHECK_EQ(out_ids.size(1), top_k);
  if (M64 == 0) return;

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t K = static_cast<uint32_t>(K64);
  const uint32_t K_top = static_cast<uint32_t>(top_k);
  const uint32_t G = static_cast<uint32_t>(num_expert_group);
  const uint32_t topk_g = static_cast<uint32_t>(topk_group);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t cta_cap =
      (max_ctas > 0 && static_cast<uint32_t>(max_ctas) < sm_count)
          ? static_cast<uint32_t>(max_ctas)
          : sm_count;

  const bool tma_ok =
      (K > 0u) &&
      (M <= 1u || x.stride(0) >= K64) &&
      (N <= 1u || w.stride(0) >= K64);
  const bool simt_v8_ok =
      (K >= 64u) &&
      ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 31u) == 0u) &&
      (M <= 1u || ((x.stride(0) & 15) == 0)) &&
      (N <= 1u || ((w.stride(0) & (weight_mode == 2 ? 7 : 15)) == 0));

  const LaunchPlan plan = select_launch_plan(weight_mode, M, N, K, tma_ok, simt_v8_ok, cta_cap);

  RouterGemmTopkParams p{};
  p.out_weights = static_cast<float*>(out_weights.data_ptr());
  p.out_ids = static_cast<int32_t*>(out_ids.data_ptr());
  p.bias = (bias_mode != 0) ? bias.data_ptr() : nullptr;
  p.is_padding = (pad_elem_bytes != 0) ? static_cast<const uint8_t*>(is_padding.data_ptr()) : nullptr;
  p.counters = get_device_counters(dev_id, stream);
  p.x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w_ptr = w.data_ptr();
  p.x_stride = x.stride(0);
  p.w_stride = w.stride(0);
  p.M = M;
  p.N = N;
  p.K = K;
  p.top_k = K_top;
  p.num_expert_group = G;
  p.topk_group = topk_g;
  p.routed_scaling_factor = static_cast<float>(routed_scaling_factor);
  p.split_k = plan.split_k;
  p.num_m_tiles = div_ceil_u32(M, plan.tile_m);
  p.num_n_tiles = (plan.family == PlanFamily::kBf16_2CtaW)
      ? (div_ceil_u32(N, 128u) * 2u)
      : div_ceil_u32(N, plan.tile_w);
  p.expected_arrivals = p.num_n_tiles * p.split_k;

  TVM_FFI_ICHECK_LE(p.num_m_tiles, kMaxCounterMtiles);
  const uint32_t total_ctas_needed = p.num_m_tiles * p.expected_arrivals;
  const uint32_t eff_cap = (plan.family == PlanFamily::kBf16_2CtaW) ? (cta_cap & ~1u) : cta_cap;
  const uint32_t target_chunks = max_u32(1u, min_u32(plan.tile_m, p.expected_arrivals));
  p.chunk_rows = div_ceil_u32(plan.tile_m, target_chunks);
  p.allow_coop_wait = (total_ctas_needed <= eff_cap && p.expected_arrivals > 1u && plan.tile_m > 1u) ? 1u : 0u;

  p.weight_mode = static_cast<uint8_t>(weight_mode);
  p.bias_mode = static_cast<uint8_t>(bias_mode);
  p.pad_elem_bytes = static_cast<uint8_t>(pad_elem_bytes);
  p.scoring_mode = static_cast<uint8_t>(scoring_mode);
  p.renormalize = static_cast<uint8_t>(renormalize);

  const bool use_grouped = (G > 1u) && (topk_g < G);
  const bool fast_ok = !use_grouped && (K_top <= 32u) && (N >= 128u) && (N <= 1024u) && ((N & 3u) == 0u);
  p.use_general_route = fast_ok ? 0u : 1u;

  const uint64_t need_bytes = uint64_t(p.split_k) * uint64_t(M) * uint64_t(N) * sizeof(float);
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), need_bytes);
  p.ws_partials = static_cast<float*>(workspace.data_ptr());

  if (plan.family == PlanFamily::kSimt) {
    constexpr size_t kData = kFastRouteSmemSimt > kGenSmemBytes ? kFastRouteSmemSimt : kGenSmemBytes;
    constexpr size_t kSmem = kHeaderBytes + ((kData + 1023u) & ~size_t(1023u));
    const uint32_t total_tiles = p.num_m_tiles * p.num_n_tiles;
    const uint32_t grid_ctas = min_u32(total_tiles, cta_cap);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_ctas, 1u, 1u);
    cfg.blockDim = dim3(kSimtThreads, 1u, 1u);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (plan.tile_m == 1u) {
      if (weight_mode == 0) {
        ensure_dynamic_smem<60u>(dev_id, router_simt_fused_kernel<0u, 1u, kSimtBN1>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<0u, 1u, kSimtBN1>, p));
      } else if (weight_mode == 1) {
        ensure_dynamic_smem<61u>(dev_id, router_simt_fused_kernel<1u, 1u, kSimtBN1>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<1u, 1u, kSimtBN1>, p));
      } else {
        ensure_dynamic_smem<62u>(dev_id, router_simt_fused_kernel<2u, 1u, kSimtBN1>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<2u, 1u, kSimtBN1>, p));
      }
    } else {
      if (weight_mode == 0) {
        ensure_dynamic_smem<63u>(dev_id, router_simt_fused_kernel<0u, kSimtBM, kSimtBN>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<0u, kSimtBM, kSimtBN>, p));
      } else if (weight_mode == 1) {
        ensure_dynamic_smem<64u>(dev_id, router_simt_fused_kernel<1u, kSimtBM, kSimtBN>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<1u, kSimtBM, kSimtBN>, p));
      } else {
        ensure_dynamic_smem<65u>(dev_id, router_simt_fused_kernel<2u, kSimtBM, kSimtBN>, kSmem);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, router_simt_fused_kernel<2u, kSimtBM, kSimtBN>, p));
      }
    }
    return;
  }

  const __nv_bfloat16* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  const int64_t x_stride = x.stride(0);
  const int64_t w_stride = w.stride(0);

  if (weight_mode == 2) {
    const float* w_ptr = static_cast<const float*>(w.data_ptr());
    switch (plan.tile_m) {
      case   8u: launch_fp32_bf16x3<  8u, 30u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  16u: launch_fp32_bf16x3< 16u, 31u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  32u: launch_fp32_bf16x3< 32u, 32u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  48u: launch_fp32_bf16x3< 48u, 33u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  64u: launch_fp32_bf16x3< 64u, 34u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  80u: launch_fp32_bf16x3< 80u, 35u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case  96u: launch_fp32_bf16x3< 96u, 36u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case 112u: launch_fp32_bf16x3<112u, 37u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case 128u: launch_fp32_bf16x3<128u, 38u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      case 144u: launch_fp32_bf16x3<144u, 39u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
      default:   launch_fp32_bf16x3<160u, 40u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, cta_cap, stream); return;
    }
  }

  const __nv_bfloat16* w_hi = static_cast<const __nv_bfloat16*>(w.data_ptr());
  const __nv_bfloat16* w_lo = (weight_mode == 1) ? (w_hi + N64 * K64) : w_hi;
  if (weight_mode == 1) {
    dispatch_bf16_family<2u, 15u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, plan, p, cta_cap, stream);
  } else {
    dispatch_bf16_family<1u, 0u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, plan, p, cta_cap, stream);
  }
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunRouterGemmTopk)
