// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Low-Latency MXFP8 GEMM (`mxfp8_gemm`):
//   Computes FP32-accumulated OCP MXFP8 GEMM (`group_size=32`, E4M3FN data + SWIZZLE_32_4_4 UE8M0
//   scales) with optional fused beta=1 BF16 residual add (single round-to-nearest-even to BF16):
//     out = bf16(dequant(a_q, a_sf) @ dequant(b_q, b_sf).T + residual.float())  [residual != nullptr]
//     out = bf16(dequant(a_q, a_sf) @ dequant(b_q, b_sf).T)                     [residual == nullptr]
//
// Unified Multi-Tier SM103 Architecture (pure geometric dispatch, zero shape whitelists):
//   1. Small / Medium Decode (`M <= 288`):
//      - 1A: Swapped-AB 1-SM `tcgen05` (`BM_N=128`, exact `BN_M` tiers `{8..256}`, geometric Split-K)
//            for small M (`M <= 128`) and narrow-N edge shapes.
//      - 1B: 1-Wave 2-SM Swapped-AB `256_N x {192_M, 128+160_M}` (reads weight B once, zero Split-K)
//            for wide-N medium-M (`128 < M <= 288`).
//      - 1C: 1-Wave 2-SM `256_M x 64_N` (10-stage, SF-shift warp, zero Split-K) when `256x128`
//            under-fills SMs (`<= 50%`) on `128 < M <= 256`.
//   2. Medium / Large Decode & Prefill (`M > 288`, plus 1-wave 2-SM medium-M reuse):
//      - 2A: 1-Wave 2-SM Fast Path (`256_M x 128_N` 9-stage / `256_M x 256_N` 6-stage, zero-loop,
//            parallel `tmem_alloc`, early dual-rank PDL launch).
//      - 2B: Unified Persistent / Blackwell-CLC 2-SM `256_M x kBN` (`kBN in {128, 192, 224, 256}`):
//            pure geometric cost-model selection `waves * (kBN + 40)`, overlapped 2-stage TMEM
//            for `kBN=256`, 1-arrival SF-shift warp for `192/224`, adaptive L2 pinning + serpentine
//            rasterization, double-buffered `128x32 SWIZZLE_64B` TMA Store (`no_res`) and
//            pre-MMA 32-col pipelined residual prefetch (`kHasRes`), plus 1-SM `128x128` fallback
//            for odd `m_tiles == 3` (`289 <= M <= 384`) or `sm_count < 2`.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI stream lookup, CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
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

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_MXFP8_SM100_ARCH 1
#else
#define LAOYAO_MXFP8_SM100_ARCH 0
#endif

constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kBK = 128u;           // 128 FP8 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kAtomBytes = 512u;    // One 128x4 UE8M0 SWIZZLE_32_4_4 scale atom
constexpr uint32_t kMaxSplitK = 8u;
constexpr uint32_t kSmemBudget = 227u * 1024u;

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

struct Mxfp8GemmParams {
  const uint8_t* a_sf;
  const uint8_t* b_sf;
  const __nv_bfloat16* residual;  // nullptr when no residual
  __nv_bfloat16* out;
  float* workspace;               // [split_k, M, N] FP32 contiguous when split_k > 1
  int64_t res_row_stride;
  int64_t out_row_stride;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t n_tiles;      // ceil(N / 128) (or ceil(N / 256) in 256N kernel)
  uint32_t k_tiles;      // ceil(K / 128)
  uint32_t m_tiles;      // Family 1: 1 or 2 (128-aligned M-tiles)
  uint32_t split_k;      // Family 1: 1..kMaxSplitK
  uint32_t grid_m;         // Family 2: ceil(M / 128) rounded up to cta_group
  uint32_t total_tiles;    // Family 2: (grid_m / cta_group) * n_tiles
  uint32_t swiz_n;         // Family 2: 1 = pin N-dim (sweep M), 0 = pin M-dim (sweep N)
  uint32_t group_sz;       // Family 2: adaptive L2 supergroup width
  uint32_t evict_out;      // Family 2: 1 = L2 EVICT_FIRST / .cs output stores (>= 32 MiB)
  uint32_t use_tma_store;  // Family 2: 1 = 16B-aligned out TMA Store (`kHasRes == false`)
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

// ---------------------------------------------------------------------------
// Common Device Helpers
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ void ld_na_f8(const float* ptr, float (&v)[8]) {
  asm("ld.global.L1::no_allocate.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
        "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
      : "l"(ptr));
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ uint4 pack_8f32_to_bf16_u4(const float* v) {
  uint4 out;
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
  out.x = *reinterpret_cast<const uint32_t*>(&p0);
  out.y = *reinterpret_cast<const uint32_t*>(&p1);
  out.z = *reinterpret_cast<const uint32_t*>(&p2);
  out.w = *reinterpret_cast<const uint32_t*>(&p3);
  return out;
}

__device__ __forceinline__ void add_bf16_u4_to_8f32(uint4 r_u4, float* v) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u4.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u4.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u4.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u4.w));
  v[0] += f0.x; v[1] += f0.y;
  v[2] += f1.x; v[3] += f1.y;
  v[4] += f2.x; v[5] += f2.y;
  v[6] += f3.x; v[7] += f3.y;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (device-only)
// ---------------------------------------------------------------------------

#if LAOYAO_MXFP8_SM100_ARCH

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ void st_na_f8(float* ptr, const float4& lo, const float4& hi) {
  asm volatile(
      "st.global.L1::no_allocate.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "f"(lo.x), "f"(lo.y), "f"(lo.z), "f"(lo.w),
         "f"(hi.x), "f"(hi.y), "f"(hi.z), "f"(hi.w)
      : "memory");
}

__device__ __forceinline__ void ld_256b(const void* ptr, uint4& lo, uint4& hi) {
  asm("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
        "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
      : "l"(ptr));
}

__device__ __forceinline__ void st_256b(void* ptr, const uint4& lo, const uint4& hi) {
  asm volatile(
      "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
}

__device__ __forceinline__ void st_cs_256b(void* ptr, const uint4& lo, const uint4& hi) {
  asm volatile(
      "st.global.cs.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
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

__device__ __forceinline__ void prefetch_tensormap(const CUtensorMap* tmap) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tmap));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
               :: "r"(bar_cluster_addr) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster_rel(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
               :: "r"(bar_cluster_addr) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_sleep_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_SLEEP_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra WAIT_SLEEP_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void mbar_wait_sleep_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CL_SLEEP_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra WAIT_CL_SLEEP_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_epilogue() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_tmem_alloc() {
  asm volatile("bar.sync 3, 160;" ::: "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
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

__device__ __forceinline__ void tma_store_2d(
    const CUtensorMap* tmap, int32_t c0, int32_t c1, const void* src) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
      :: "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(src)) : "memory");
}

__device__ __forceinline__ void tma_store_2d_evict_first(
    const CUtensorMap* tmap, int32_t c0, int32_t c1, const void* src) {
  constexpr uint64_t kEvictFirst = 0x12F0000000000000ull;
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint "
      "[%0, {%1, %2}], [%3], %4;"
      :: "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(src)), "l"(kEvictFirst) : "memory");
}

__device__ __forceinline__ void tma_store_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <uint32_t kRemain>
__device__ __forceinline__ void tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(kRemain) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void clc_try_cancel(void* res, uint64_t* bar) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes."
      "multicast::cluster::all.b128 [%0], [%1];"
      :: "r"(to_shared(res)), "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ bool clc_query_cancel(const uint4& r, uint32_t& bx) {
  uint32_t ok = 0u;
  uint32_t x = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .b128 h;\n\t"
      "mov.b128 h, {%2, %3, %4, %5};\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, h;\n\t"
      "}"
      : "=r"(ok), "=r"(x)
      : "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w));
  bx = x;
  return ok != 0u;
}

__device__ __forceinline__ void bulk_1cta(
    void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      :: "r"(to_shared(dst)), "l"(src), "r"(bytes), "r"(to_shared(bar))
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

__device__ __forceinline__ void tc_commit_1cta(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void tc_commit_2cta(uint64_t* bar) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
      :: "r"(to_shared(bar)), "h"(static_cast<uint16_t>(0x3u)) : "memory");
}

__device__ __forceinline__ void tc_cp_sf_1cta(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               :: "r"(taddr), "l"(sdesc) : "memory");
}

__device__ __forceinline__ void tc_cp_sf_2cta(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
               :: "r"(taddr), "l"(sdesc) : "memory");
}

constexpr uint32_t kSw128DescHi = 0x40004040u;  // SBO=1024B (64<<0), ver=1 (1<<14), sw128 (2<<29)
constexpr uint32_t kSfDescHi = 0x00004008u;     // SBO=128B (8<<0), ver=1 (1<<14), sw=none

__device__ __forceinline__ uint32_t make_desc_lo(uint32_t smem_addr) {
  return (smem_addr >> 4) & 0x3FFFu;
}

__device__ __forceinline__ uint64_t pack_sw128_desc(uint32_t lo) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(kSw128DescHi));
  return d;
}

__device__ __forceinline__ uint64_t pack_sf_desc(uint32_t lo) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(kSfDescHi));
  return d;
}

__host__ __device__ constexpr uint32_t make_mxfp8_idesc_const(uint32_t m, uint32_t n, uint32_t sf_id) {
  return ((sf_id & 3u) << 4) | ((n >> 3) << 17) | (1u << 23) | ((m >> 4) << 24) | ((sf_id & 3u) << 29);
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_mma_mxfp8_1cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc,
    uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %5, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %6, [%3], [%4], p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(sfa_tmem), "r"(sfb_tmem),
         "r"(accumulate), "n"(kIdesc)
      : "memory");
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_mma_mxfp8_2cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc,
    uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %5, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %6, [%3], [%4], p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(sfa_tmem), "r"(sfb_tmem),
         "r"(accumulate), "n"(kIdesc)
      : "memory");
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_mma_mxfp8_2cta_acc1(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc,
    uint32_t sfa_tmem, uint32_t sfb_tmem) {
  asm volatile(
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %5, [%3], [%4], 1;"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(sfa_tmem), "r"(sfb_tmem), "n"(kIdesc)
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x8(uint32_t taddr, float (&r)[8]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x32_issue(uint32_t taddr, float (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
        "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
        "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
        "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
        "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x32(uint32_t taddr, float (&r)[32]) {
  tc_ld_32x32b_x32_issue(taddr, r);
  tc_wait_ld();
}

#endif  // LAOYAO_MXFP8_SM100_ARCH

// ---------------------------------------------------------------------------
// Kernel Family 1: Small / Medium-M (`M <= 288`) Swapped-AB 1-SM `tcgen05`
// ---------------------------------------------------------------------------

template <uint32_t kM, uint32_t kStages>
struct SwappedCfg {
  static constexpr uint32_t kTotalM = kM;
  static constexpr uint32_t kEpiStride = 132u;
  static constexpr uint32_t kSfaAtoms = (kM > 128u) ? 2u : 1u;
  static constexpr uint32_t kTotalSfAtoms = 1u + kSfaAtoms;
  static constexpr uint32_t kBBytes = 128u * kBK;
  static constexpr uint32_t kABytes = kM * kBK;
  static constexpr uint32_t kSfTxBytes = kTotalSfAtoms * kAtomBytes;
  static constexpr uint32_t kSfSlotBytes = ((kSfTxBytes + 1023u) & ~1023u);
  static constexpr uint32_t kStageTxBytes = kBBytes + kABytes + kSfTxBytes;
  static constexpr uint32_t kStageStride = kBBytes + kABytes + kSfSlotBytes;
  static_assert(kStageTxBytes <= kStageStride && (kStageStride % 1024u) == 0u,
                "Stage stride must preserve 1024B SWIZZLE_128B alignment");

  static constexpr uint32_t kSfColsPerSlot = kTotalSfAtoms * 4u;  // 8 or 12 cols
  static constexpr uint32_t kSfTmemSlots =
      (kTotalM + kStages * kSfColsPerSlot <= 512u) ? kStages : 4u;
  static constexpr uint32_t kTmemNeed = kTotalM + kSfTmemSlots * kSfColsPerSlot;
  static constexpr uint32_t kTmemCols =
      (kTmemNeed <= 128u) ? 128u : ((kTmemNeed <= 256u) ? 256u : 512u);
  static_assert(kTmemNeed <= kTmemCols && kTmemCols <= 512u, "Swapped TMEM exceeds 512 cols");

  static constexpr size_t kPipeOff = 1024u;
  static constexpr size_t kPipeBytes = size_t(kStages) * size_t(kStageStride);
  static constexpr size_t kEpiBytes = size_t(kTotalM) * size_t(kEpiStride) * sizeof(float);
  static constexpr size_t kDataBytes = (kPipeBytes > kEpiBytes) ? kPipeBytes : kEpiBytes;
  static constexpr size_t kSmemBytes = kPipeOff + ((kDataBytes + 1023u) & ~size_t(1023u));
  static_assert(kSmemBytes <= kSmemBudget, "Swapped SMEM exceeds Blackwell 227 KiB budget");
};

template <uint32_t kM, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void mxfp8_swapped_1cta_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = SwappedCfg<kM, kStages>;
  constexpr uint32_t kTotalM = Cfg::kTotalM;
  constexpr uint32_t kEpiStride = Cfg::kEpiStride;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + Cfg::kPipeOff;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t tile_n = blockIdx.x;
  const uint32_t sk = kSplitK ? blockIdx.y : 0u;
  const uint32_t m_tile = blockIdx.z;
  const uint32_t n_base = tile_n * 128u;
  const uint32_t m_base = m_tile * 128u;
  const uint32_t m_end = (m_tile + 1u < p.m_tiles) ? (m_base + 128u) : p.M;
  const uint32_t m_len = (m_end > m_base) ? (m_end - m_base) : 0u;
  const uint32_t k_tiles = p.k_tiles;

  uint32_t k_lo = 0u;
  uint32_t k_hi = k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = k_tiles / p.split_k;
    const uint32_t rem_k = k_tiles % p.split_k;
    k_lo = sk * base_k + (sk < rem_k ? sk : rem_k);
    k_hi = k_lo + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_k = k_hi - k_lo;

  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid == 0u) mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_a);
  }
  __syncthreads();

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
      const uint64_t atom_row_stride = uint64_t(k_tiles) * kAtomBytes;
      const uint8_t* const b_sf_row = p.b_sf + uint64_t(tile_n) * atom_row_stride;
      const uint8_t* const a_sf_0 = p.a_sf + uint64_t(m_tile) * atom_row_stride;
      const uint8_t* const a_sf_1 =
          p.a_sf + uint64_t(min_u32(m_tile + 1u, a_r_atoms - 1u)) * atom_row_stride;
      const int32_t a_row = static_cast<int32_t>(m_base);

      auto issue_stage = [&](uint32_t s, uint32_t kt) {
        uint8_t* const sb = pipe_base + s * Cfg::kStageStride;
        uint8_t* const sa = sb + Cfg::kBBytes;
        uint8_t* const ssf = sa + Cfg::kABytes;
        const int32_t kc = static_cast<int32_t>(kt * kBK);
        const uint64_t sf_off = uint64_t(kt) * kAtomBytes;
        mbar_expect_tx_cta(&full_mbar[s], Cfg::kStageTxBytes);
        tma_1cta(sb, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[s]);
        tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[s]);
        bulk_1cta(ssf, b_sf_row + sf_off, kAtomBytes, &full_mbar[s]);
        bulk_1cta(ssf + kAtomBytes, a_sf_0 + sf_off, kAtomBytes, &full_mbar[s]);
        if constexpr (Cfg::kSfaAtoms == 2u) {
          bulk_1cta(ssf + 2u * kAtomBytes, a_sf_1 + sf_off, kAtomBytes, &full_mbar[s]);
        }
      };

      if (num_k > 0u) {
        uint8_t* const sb0 = pipe_base;
        uint8_t* const sa0 = sb0 + Cfg::kBBytes;
        uint8_t* const ssf0 = sa0 + Cfg::kABytes;
        const int32_t k0c = static_cast<int32_t>(k_lo * kBK);
        const uint64_t sf0 = uint64_t(k_lo) * kAtomBytes;
        mbar_expect_tx_cta(&full_mbar[0], Cfg::kStageTxBytes);
        tma_1cta(sb0, &tma_b, k0c, static_cast<int32_t>(n_base), &full_mbar[0]);
        bulk_1cta(ssf0, b_sf_row + sf0, kAtomBytes, &full_mbar[0]);
        pdl_wait();
        tma_1cta(sa0, &tma_a, k0c, a_row, &full_mbar[0]);
        bulk_1cta(ssf0 + kAtomBytes, a_sf_0 + sf0, kAtomBytes, &full_mbar[0]);
        if constexpr (Cfg::kSfaAtoms == 2u) {
          bulk_1cta(ssf0 + 2u * kAtomBytes, a_sf_1 + sf0, kAtomBytes, &full_mbar[0]);
        }
      } else {
        pdl_wait();
      }

      const uint32_t warm_end = min_u32(num_k, kStages);
#pragma unroll 4
      for (uint32_t it = 1u; it < warm_end; ++it) {
        issue_stage(it, k_lo + it);
      }
      uint32_t ep = 0u;
      uint32_t it = warm_end;
#pragma unroll 1
      for (; it + kStages <= num_k; it += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) {
          mbar_wait_sleep_cta(&empty_mbar[s], ep);
          issue_stage(s, k_lo + it + s);
        }
        ep ^= 1u;
      }
      for (uint32_t s = 0u; it < num_k; ++it, ++s) {
        mbar_wait_sleep_cta(&empty_mbar[s], ep);
        issue_stage(s, k_lo + it);
      }
    }
  } else if (wid == 5u) {
    bar_sync_tmem_alloc();
    if (elect_one()) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t base_b_lo = make_desc_lo(to_shared(pipe_base));
      const uint32_t base_a_lo = make_desc_lo(to_shared(pipe_base) + Cfg::kBBytes);
      const uint32_t base_sf_lo = make_desc_lo(to_shared(pipe_base) + Cfg::kBBytes + Cfg::kABytes);
      constexpr uint32_t kStageLoStep = Cfg::kStageStride >> 4;
      constexpr uint32_t kAtomLoStep = kAtomBytes >> 4;
      constexpr uint32_t kId0 = make_mxfp8_idesc_const(128u, kM, 0u);
      constexpr uint32_t kId1 = make_mxfp8_idesc_const(128u, kM, 1u);
      constexpr uint32_t kId2 = make_mxfp8_idesc_const(128u, kM, 2u);
      constexpr uint32_t kId3 = make_mxfp8_idesc_const(128u, kM, 3u);

      auto do_stage = [&](uint32_t s, uint32_t fp, bool first_iter) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t sf_idx = (Cfg::kSfTmemSlots == kStages) ? s : (s & 3u);
        const uint32_t sf_tmem = tmem_base + kTotalM + sf_idx * Cfg::kSfColsPerSlot;
        const uint32_t sfb_tmem = sf_tmem + 0u;
        const uint32_t sfa_tmem = sf_tmem + 4u;

        const uint32_t s_off = s * kStageLoStep;
        const uint32_t sf_lo = base_sf_lo + s_off;
        tc_cp_sf_1cta(sfb_tmem, pack_sf_desc(sf_lo));
        tc_cp_sf_1cta(sfa_tmem, pack_sf_desc(sf_lo + kAtomLoStep));
        if constexpr (Cfg::kSfaAtoms == 2u) {
          tc_cp_sf_1cta(sfa_tmem + 4u, pack_sf_desc(sf_lo + 2u * kAtomLoStep));
        }

        const uint32_t db_lo = base_b_lo + s_off;
        const uint32_t da_lo = base_a_lo + s_off;
        const uint32_t acc0 = first_iter ? 0u : 1u;

        tc_mma_mxfp8_1cta<kId0>(tmem_base, pack_sw128_desc(db_lo + 0u), pack_sw128_desc(da_lo + 0u), sfb_tmem, sfa_tmem, acc0);
        tc_mma_mxfp8_1cta<kId1>(tmem_base, pack_sw128_desc(db_lo + 2u), pack_sw128_desc(da_lo + 2u), sfb_tmem, sfa_tmem, 1u);
        tc_mma_mxfp8_1cta<kId2>(tmem_base, pack_sw128_desc(db_lo + 4u), pack_sw128_desc(da_lo + 4u), sfb_tmem, sfa_tmem, 1u);
        tc_mma_mxfp8_1cta<kId3>(tmem_base, pack_sw128_desc(db_lo + 6u), pack_sw128_desc(da_lo + 6u), sfb_tmem, sfa_tmem, 1u);
        tc_commit_1cta(&empty_mbar[s]);
      };

      uint32_t fp = 0u;
      uint32_t it = 0u;
      if (num_k >= kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, 0u, s == 0u);
        it = kStages;
        fp = 1u;
#pragma unroll 1
        for (; it + kStages <= num_k; it += kStages) {
#pragma unroll
          for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, fp, false);
          fp ^= 1u;
        }
      }
      for (uint32_t s = 0u; it < num_k; ++it, ++s) {
        do_stage(s, fp, it == 0u);
      }
      tc_commit_1cta(mma_done_mbar);
      pdl_launch_dependents();
    }
  } else {
    if (wid == 0u) {
      tmem_alloc_1cta<Cfg::kTmemCols>(tmem_base_smem);
      tmem_relinquish_1cta();
    }
    bar_sync_tmem_alloc();
    const uint32_t tmem_base = *tmem_base_smem;

    mbar_wait_sleep_cta(mma_done_mbar, 0u);
    tc_fence_after();

    float* const s_epi = reinterpret_cast<float*>(pipe_base);
    const bool full_n = (n_base + 128u <= p.N);
    const bool vec32_ok = !kSplitK && full_n &&
        ((reinterpret_cast<uintptr_t>(p.out + n_base) & 31u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 15) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 31u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 15) == 0))));
    const bool vec16_ok = !kSplitK && full_n && !vec32_ok &&
        ((reinterpret_cast<uintptr_t>(p.out + n_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 7) == 0))));

    if constexpr (kTotalM == 8u) {
      float r[8];
      tc_ld_32x32b_x8(tmem_base, r);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) s_epi[i * kEpiStride + tid] = r[i];
    } else if constexpr (kTotalM == 16u) {
      float r[16];
      tc_ld_32x32b_x16(tmem_base, r);
#pragma unroll
      for (uint32_t i = 0u; i < 16u; ++i) s_epi[i * kEpiStride + tid] = r[i];
    } else {
      constexpr uint32_t kFull32 = kTotalM / 32u;
      const uint32_t active_32 = min_u32(kFull32, div_ceil_u32(m_len, 32u));
#pragma unroll 1
      for (uint32_t c = 0u; c < active_32; ++c) {
        float r[32];
        tc_ld_32x32b_x32(tmem_base + c * 32u, r);
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[(c * 32u + i) * kEpiStride + tid] = r[i];
      }
      if constexpr ((kTotalM % 32u) == 16u) {
        constexpr uint32_t kOff = kFull32 * 32u;
        if (kOff < m_len) {
          float r[16];
          tc_ld_32x32b_x16(tmem_base + kOff, r);
#pragma unroll
          for (uint32_t i = 0u; i < 16u; ++i) s_epi[(kOff + i) * kEpiStride + tid] = r[i];
        }
      }
    }
    bar_sync_epilogue();

    if (wid == 0u) tmem_dealloc_1cta<Cfg::kTmemCols>(tmem_base);

    if constexpr (kSplitK) {
      const uint32_t row_w = tid >> 4;
      const uint32_t col8 = (tid & 15u) * 8u;
      if (n_base + col8 < p.N) {
        float* const ws_sk = p.workspace + uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N);
        for (uint32_t ml = row_w; ml < m_len; ml += 8u) {
          const float* src = s_epi + ml * kEpiStride + col8;
          st_na_f8(
              ws_sk + uint64_t(m_base + ml) * uint64_t(p.N) + n_base + col8,
              *reinterpret_cast<const float4*>(src),
              *reinterpret_cast<const float4*>(src + 4u));
        }
      }
    } else if (vec32_ok) {
      const uint32_t row_w = tid >> 3;
      const uint32_t col16 = (tid & 7u) * 16u;
#pragma unroll 1
      for (uint32_t m0 = 0u; m0 < m_len; m0 += 64u) {
        uint4 r_lo[4], r_hi[4];
        if (p.residual != nullptr) {
#pragma unroll
          for (uint32_t ri = 0u; ri < 4u; ++ri) {
            const uint32_t ml = m0 + row_w + ri * 16u;
            if (ml < m_len) {
              ld_256b(
                  p.residual + int64_t(m_base + ml) * p.res_row_stride + n_base + col16,
                  r_lo[ri], r_hi[ri]);
            }
          }
        }
#pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
          const uint32_t ml = m0 + row_w + ri * 16u;
          if (ml < m_len) {
            const float* src = s_epi + ml * kEpiStride + col16;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
            const float4 f2 = *reinterpret_cast<const float4*>(src + 8u);
            const float4 f3 = *reinterpret_cast<const float4*>(src + 12u);
            float v0[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            float v1[8] = {f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
            if (p.residual != nullptr) {
              add_bf16_u4_to_8f32(r_lo[ri], v0);
              add_bf16_u4_to_8f32(r_hi[ri], v1);
            }
            st_256b(
                p.out + int64_t(m_base + ml) * p.out_row_stride + n_base + col16,
                pack_8f32_to_bf16_u4(v0),
                pack_8f32_to_bf16_u4(v1));
          }
        }
      }
    } else if (vec16_ok) {
      const uint32_t row_w = tid >> 4;
      const uint32_t col8 = (tid & 15u) * 8u;
#pragma unroll 1
      for (uint32_t m0 = 0u; m0 < m_len; m0 += 64u) {
        uint4 ru[8];
        if (p.residual != nullptr) {
#pragma unroll
          for (uint32_t ri = 0u; ri < 8u; ++ri) {
            const uint32_t ml = m0 + row_w + ri * 8u;
            if (ml < m_len) {
              ru[ri] = *reinterpret_cast<const uint4*>(
                  p.residual + int64_t(m_base + ml) * p.res_row_stride + n_base + col8);
            }
          }
        }
#pragma unroll
        for (uint32_t ri = 0u; ri < 8u; ++ri) {
          const uint32_t ml = m0 + row_w + ri * 8u;
          if (ml < m_len) {
            const float* src = s_epi + ml * kEpiStride + col8;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
            float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.residual != nullptr) add_bf16_u4_to_8f32(ru[ri], vals);
            *reinterpret_cast<uint4*>(
                p.out + int64_t(m_base + ml) * p.out_row_stride + n_base + col8) =
                pack_8f32_to_bf16_u4(vals);
          }
        }
      }
    } else if (n_base + tid < p.N) {
      for (uint32_t ml = 0u; ml < m_len; ++ml) {
        const uint32_t mg = m_base + ml;
        float val = s_epi[ml * kEpiStride + tid];
        if (p.residual != nullptr) {
          val += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_base + tid]);
        }
        p.out[int64_t(mg) * p.out_row_stride + n_base + tid] = f32_to_bf16(val);
      }
    }
  }
#else
  (void)tma_b; (void)tma_a; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Specialized Vectorized PDL Split-K Reduction Kernel (ALL SMs, 256-bit v8.f32!)
// ---------------------------------------------------------------------------

template <uint32_t kStaticSk>
__global__ __launch_bounds__(256) void mxfp8_splitk_reduce_kernel(Mxfp8GemmParams p) {
  const uint32_t sk_cnt = (kStaticSk > 0u) ? kStaticSk : p.split_k;
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const uint64_t total_v8 = total_elems >> 3;
  const bool contig = (p.M <= 1u || p.out_row_stride == int64_t(p.N)) &&
                      (p.residual == nullptr || p.M <= 1u || p.res_row_stride == int64_t(p.N));
  const bool vec8_ok = contig &&
      ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) &&
      (p.residual == nullptr || ((reinterpret_cast<uintptr_t>(p.residual) & 15u) == 0u));

  const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
  const uint64_t idx0 = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;

  uint4 ru0{};
  if (vec8_ok && p.residual != nullptr && idx0 < total_v8) {
    ru0 = reinterpret_cast<const uint4*>(p.residual)[idx0];
  }
  pdl_wait();

  if (vec8_ok) {
    for (uint64_t idx = idx0; idx < total_v8; idx += stride) {
      uint4 ru{};
      if (p.residual != nullptr) {
        ru = (idx == idx0) ? ru0 : reinterpret_cast<const uint4*>(p.residual)[idx];
      }
      const float* ws_base = p.workspace + (idx << 3);
      float acc[8];
      if constexpr (kStaticSk > 0u) {
        float parts[kStaticSk][8];
#pragma unroll
        for (uint32_t s = 0u; s < kStaticSk; ++s) {
          ld_na_f8(ws_base + uint64_t(s) * total_elems, parts[s]);
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = parts[0][j];
#pragma unroll
        for (uint32_t s = 1u; s < kStaticSk; ++s) {
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) acc[j] += parts[s][j];
        }
      } else {
        ld_na_f8(ws_base, acc);
        for (uint32_t s = 1u; s < sk_cnt; ++s) {
          float pv[8];
          ld_na_f8(ws_base + uint64_t(s) * total_elems, pv);
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) acc[j] += pv[j];
        }
      }
      if (p.residual != nullptr) add_bf16_u4_to_8f32(ru, acc);
      reinterpret_cast<uint4*>(p.out)[idx] = pack_8f32_to_bf16_u4(acc);
    }
  } else {
    const uint32_t n_v8 = p.N >> 3;
    for (uint64_t idx = idx0; idx < total_v8; idx += stride) {
      const uint32_t m = static_cast<uint32_t>(idx / n_v8);
      const uint32_t n0 = static_cast<uint32_t>((idx - uint64_t(m) * n_v8) << 3);
      const float* ws_base = p.workspace + (idx << 3);
      float acc[8];
      ld_na_f8(ws_base, acc);
      for (uint32_t s = 1u; s < sk_cnt; ++s) {
        float pv[8];
        ld_na_f8(ws_base + uint64_t(s) * total_elems, pv);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] += pv[j];
      }
#pragma unroll
      for (uint32_t j = 0u; j < 8u; ++j) {
        if (p.residual != nullptr) {
          acc[j] += bf16_to_f32(p.residual[int64_t(m) * p.res_row_stride + n0 + j]);
        }
        p.out[int64_t(m) * p.out_row_stride + n0 + j] = f32_to_bf16(acc[j]);
      }
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel Family 2A: Persistent 2D-Swizzled `tcgen05` `128_N` (`2-SM 256x128` 8s / `1-SM 128x128` 6s)
//   - 3 TMEM accumulator stages + 8-col SF slots (`448 <= 512`), prologue-unblocked TMA
//   - `kHasRes` specialization with pre-MMA batched residual prefetch overlapping MMA!
//   - Per-warp 4 KiB XOR-swizzled BF16 epilogue (ZERO `bar.sync 1, 128`) + immediate TMEM release.
// ---------------------------------------------------------------------------

template <uint32_t kCtaGroup, uint32_t kStages>
struct Large128NCfg {
  static_assert(kCtaGroup == 1u || kCtaGroup == 2u);
  static constexpr uint32_t kBM = 128u;
  static constexpr uint32_t kBN = 128u;
  static constexpr uint32_t kCtaB = kBN / kCtaGroup;
  static constexpr uint32_t kABytes = kBM * kBK;
  static constexpr uint32_t kBBytes = kCtaB * kBK;
  static constexpr uint32_t kSfBytes = 2u * kAtomBytes;
  static constexpr uint32_t kStageStride = kABytes + kBBytes + kSfBytes;
  static_assert((kStageStride % 1024u) == 0u);

  static constexpr uint32_t kAccStages = 3u;
  static constexpr uint32_t kAccCols = kAccStages * kBN;
  static constexpr uint32_t kSfColsPerSlot = 8u;
  static constexpr uint32_t kTmemCols = 512u;
  static_assert(kAccCols + kStages * kSfColsPerSlot <= kTmemCols && kTmemCols == 512u);

  static constexpr size_t kPipeOff = 1024u;
  static constexpr size_t kEpiOff = kPipeOff + size_t(kStages) * size_t(kStageStride);
  static constexpr size_t kEpiBytes = 4u * 256u * sizeof(uint4);  // 16 KiB
  static constexpr size_t kSmemBytes = ((kEpiOff + kEpiBytes + 255u) & ~size_t(255u));
  static_assert(kSmemBytes <= kSmemBudget, "Large128N SMEM exceeds Blackwell 227 KiB budget");
};

template <uint32_t kCtaGroup, uint32_t kStages, bool kHasRes>
__global__ __launch_bounds__(192, 1) void mxfp8_large_128n_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = Large128NCfg<kCtaGroup, kStages>;
  constexpr bool kIs2Cta = (kCtaGroup == 2u);
  constexpr uint32_t kAccStages = Cfg::kAccStages;
  constexpr uint32_t kMmaM = 128u * kCtaGroup;
  constexpr uint32_t kGroupM = 4u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kAccStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kAccStages);
  uint8_t* pipe_base = smem_raw + Cfg::kPipeOff;
  uint4* s_epi = reinterpret_cast<uint4*>(smem_raw + Cfg::kEpiOff);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = kIs2Cta ? cluster_rank() : 0u;
  const uint32_t cluster_id = blockIdx.x / kCtaGroup;
  const uint32_t num_clusters = gridDim.x / kCtaGroup;
  const uint32_t grid_m_clusters = p.grid_m / kCtaGroup;
  const uint32_t grid_n = p.n_tiles;
  const uint32_t total_tiles = p.total_tiles;
  const uint32_t k_tiles = p.k_tiles;

  if (tid < kStages) {
    mbar_init(&full_mbar[tid], kCtaGroup);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid < kAccStages) {
      mbar_init(&tmem_full_mbar[tid], 1u);
      mbar_init(&tmem_empty_mbar[tid], 128u * kCtaGroup);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  if constexpr (kIs2Cta) {
    cluster_sync();
  } else {
    __syncthreads();
  }

  auto decode_swizzled_tile = [&](uint32_t tile_id, uint32_t& m_cl, uint32_t& n_tile) {
    const uint32_t tiles_per_group = kGroupM * grid_n;
    const uint32_t grp = tile_id / tiles_per_group;
    const uint32_t rem = tile_id - grp * tiles_per_group;
    const uint32_t m_start = grp * kGroupM;
    const uint32_t gm = min_u32(kGroupM, grid_m_clusters - m_start);
    n_tile = rem / gm;
    m_cl = m_start + (rem - n_tile * gm);
  };

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t full0_base = kIs2Cta ? mapa_rank0(full_mbar) : 0u;
      uint32_t st = 0u;
      uint32_t ep = 1u;
      bool first_tile_ever = true;

      auto issue_tma = [&](uint32_t s, uint32_t kt, int32_t a_row, int32_t b_row,
                           uint32_t m_atom, uint32_t n_tile) {
        uint8_t* const sa = pipe_base + s * Cfg::kStageStride;
        uint8_t* const sb = sa + Cfg::kABytes;
        uint8_t* const ssfa = sb + Cfg::kBBytes;
        uint8_t* const ssfb = ssfa + kAtomBytes;
        const int32_t kc = static_cast<int32_t>(kt * kBK);
        const int32_t sf_c0 = static_cast<int32_t>(kt * 64u);
        if constexpr (kIs2Cta) {
          const uint32_t full0 = full0_base + s * 8u;
          mbar_expect_tx_cluster(full0, Cfg::kStageStride);
          tma_2cta(sa, &tma_a, kc, a_row, full0);
          tma_2cta(sb, &tma_b, kc, b_row, full0);
          tma_2cta(ssfa, &tma_sfa, sf_c0, static_cast<int32_t>(m_atom), full0);
          tma_2cta(ssfb, &tma_sfb, sf_c0, static_cast<int32_t>(n_tile), full0);
        } else {
          mbar_expect_tx_cta(&full_mbar[s], Cfg::kStageStride);
          tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[s]);
          tma_1cta(sb, &tma_b, kc, b_row, &full_mbar[s]);
          tma_1cta(ssfa, &tma_sfa, sf_c0, static_cast<int32_t>(m_atom), &full_mbar[s]);
          tma_1cta(ssfb, &tma_sfb, sf_c0, static_cast<int32_t>(n_tile), &full_mbar[s]);
        }
      };

      for (uint32_t tile_id = cluster_id; tile_id < total_tiles; tile_id += num_clusters) {
        uint32_t m_cl = 0u, n_tile = 0u;
        decode_swizzled_tile(tile_id, m_cl, n_tile);
        const uint32_t m_atom = m_cl * kCtaGroup + rank;
        const int32_t a_row = static_cast<int32_t>(m_atom * 128u);
        const int32_t b_row = static_cast<int32_t>(n_tile * 128u + rank * Cfg::kCtaB);

        uint32_t kt = 0u;
        if (first_tile_ever) {
          first_tile_ever = false;
          uint8_t* const sa = pipe_base;
          uint8_t* const sb = sa + Cfg::kABytes;
          uint8_t* const ssfa = sb + Cfg::kBBytes;
          uint8_t* const ssfb = ssfa + kAtomBytes;
          if constexpr (kIs2Cta) {
            mbar_expect_tx_cluster(full0_base, Cfg::kStageStride);
            tma_2cta(sb, &tma_b, 0, b_row, full0_base);
            tma_2cta(ssfb, &tma_sfb, 0, static_cast<int32_t>(n_tile), full0_base);
            pdl_wait();
            tma_2cta(sa, &tma_a, 0, a_row, full0_base);
            tma_2cta(ssfa, &tma_sfa, 0, static_cast<int32_t>(m_atom), full0_base);
          } else {
            mbar_expect_tx_cta(&full_mbar[0], Cfg::kStageStride);
            tma_1cta(sb, &tma_b, 0, b_row, &full_mbar[0]);
            tma_1cta(ssfb, &tma_sfb, 0, static_cast<int32_t>(n_tile), &full_mbar[0]);
            pdl_wait();
            tma_1cta(sa, &tma_a, 0, a_row, &full_mbar[0]);
            tma_1cta(ssfa, &tma_sfa, 0, static_cast<int32_t>(m_atom), &full_mbar[0]);
          }
          st = 1u;
          kt = 1u;
        }
#pragma unroll 1
        for (; kt < k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ep);
          issue_tma(st, kt, a_row, b_row, m_atom, n_tile);
          if (++st == kStages) {
            st = 0u;
            ep ^= 1u;
          }
        }
      }
      if (first_tile_ever) pdl_wait();
    }
  } else if (wid == 5u) {
    bar_sync_tmem_alloc();
    if (elect_one() && rank == 0u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t base_a_lo = make_desc_lo(to_shared(pipe_base));
      const uint32_t base_b_lo = make_desc_lo(to_shared(pipe_base) + Cfg::kABytes);
      const uint32_t base_sf_lo = make_desc_lo(to_shared(pipe_base) + Cfg::kABytes + Cfg::kBBytes);
      constexpr uint32_t kStageLoStep = Cfg::kStageStride >> 4;
      constexpr uint32_t kAtomLoStep = kAtomBytes >> 4;
      constexpr uint32_t kId0 = make_mxfp8_idesc_const(kMmaM, 128u, 0u);
      constexpr uint32_t kId1 = make_mxfp8_idesc_const(kMmaM, 128u, 1u);
      constexpr uint32_t kId2 = make_mxfp8_idesc_const(kMmaM, 128u, 2u);
      constexpr uint32_t kId3 = make_mxfp8_idesc_const(kMmaM, 128u, 3u);

      uint32_t st = 0u;
      uint32_t fp = 0u;
      uint32_t acc_st = 0u;
      uint32_t acc_ep = 1u;

      for (uint32_t tile_id = cluster_id; tile_id < total_tiles; tile_id += num_clusters) {
        mbar_wait_sleep_cta(&tmem_empty_mbar[acc_st], acc_ep);
        tc_fence_after();
        const uint32_t tmem_d = tmem_base + acc_st * 128u;

#pragma unroll 1
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], fp);
          const uint32_t sfa_tmem = tmem_base + Cfg::kAccCols + st * Cfg::kSfColsPerSlot;
          const uint32_t sfb_tmem = sfa_tmem + 4u;
          const uint32_t s_off = st * kStageLoStep;
          const uint32_t sf_lo = base_sf_lo + s_off;
          const uint32_t da_lo = base_a_lo + s_off;
          const uint32_t db_lo = base_b_lo + s_off;
          const uint32_t acc0 = (kt > 0u) ? 1u : 0u;

          if constexpr (kIs2Cta) {
            tc_cp_sf_2cta(sfa_tmem, pack_sf_desc(sf_lo));
            tc_cp_sf_2cta(sfb_tmem, pack_sf_desc(sf_lo + kAtomLoStep));
            tc_mma_mxfp8_2cta<kId0>(tmem_d, pack_sw128_desc(da_lo + 0u), pack_sw128_desc(db_lo + 0u), sfa_tmem, sfb_tmem, acc0);
            tc_mma_mxfp8_2cta<kId1>(tmem_d, pack_sw128_desc(da_lo + 2u), pack_sw128_desc(db_lo + 2u), sfa_tmem, sfb_tmem, 1u);
            tc_mma_mxfp8_2cta<kId2>(tmem_d, pack_sw128_desc(da_lo + 4u), pack_sw128_desc(db_lo + 4u), sfa_tmem, sfb_tmem, 1u);
            tc_mma_mxfp8_2cta<kId3>(tmem_d, pack_sw128_desc(da_lo + 6u), pack_sw128_desc(db_lo + 6u), sfa_tmem, sfb_tmem, 1u);
            tc_commit_2cta(&empty_mbar[st]);
          } else {
            tc_cp_sf_1cta(sfa_tmem, pack_sf_desc(sf_lo));
            tc_cp_sf_1cta(sfb_tmem, pack_sf_desc(sf_lo + kAtomLoStep));
            tc_mma_mxfp8_1cta<kId0>(tmem_d, pack_sw128_desc(da_lo + 0u), pack_sw128_desc(db_lo + 0u), sfa_tmem, sfb_tmem, acc0);
            tc_mma_mxfp8_1cta<kId1>(tmem_d, pack_sw128_desc(da_lo + 2u), pack_sw128_desc(db_lo + 2u), sfa_tmem, sfb_tmem, 1u);
            tc_mma_mxfp8_1cta<kId2>(tmem_d, pack_sw128_desc(da_lo + 4u), pack_sw128_desc(db_lo + 4u), sfa_tmem, sfb_tmem, 1u);
            tc_mma_mxfp8_1cta<kId3>(tmem_d, pack_sw128_desc(da_lo + 6u), pack_sw128_desc(db_lo + 6u), sfa_tmem, sfb_tmem, 1u);
            tc_commit_1cta(&empty_mbar[st]);
          }

          if (++st == kStages) {
            st = 0u;
            fp ^= 1u;
          }
        }
        if constexpr (kIs2Cta) {
          tc_commit_2cta(&tmem_full_mbar[acc_st]);
        } else {
          tc_commit_1cta(&tmem_full_mbar[acc_st]);
        }
        if (++acc_st == kAccStages) {
          acc_st = 0u;
          acc_ep ^= 1u;
        }
      }
    }
  } else {
    if (wid == 0u) {
      if constexpr (kIs2Cta) {
        tmem_alloc_2cta<Cfg::kTmemCols>(tmem_base_smem);
        tmem_relinquish_2cta();
      } else {
        tmem_alloc_1cta<Cfg::kTmemCols>(tmem_base_smem);
        tmem_relinquish_1cta();
      }
    }
    bar_sync_tmem_alloc();
    const uint32_t tmem_base = *tmem_base_smem;
    const uint32_t tmem_empty0_base = kIs2Cta ? mapa_rank0(tmem_empty_mbar) : 0u;
    uint4* const s_warp = s_epi + wid * 256u;
    const uint32_t sw = lane & 7u;
    const uint32_t r_sub = lane >> 2;
    const uint32_t c0 = (lane & 3u) << 1;
    const uint32_t c1 = c0 | 1u;

    // Ensure prior kernel has finished writing residual before pre-MMA prefetch on Tile 0!
    if constexpr (kHasRes) pdl_wait();

    auto release_tmem = [&](uint32_t a_st) {
      tc_fence_before();
      if constexpr (kIs2Cta) {
        mbar_arrive_cluster(tmem_empty0_base + a_st * 8u);
      } else {
        mbar_arrive_cta(&tmem_empty_mbar[a_st]);
      }
    };

    const bool out_stride32 = ((p.out_row_stride & 15) == 0);
    const bool out_stride16 = ((p.out_row_stride & 7) == 0);
    const bool res_stride32 = !kHasRes || ((p.res_row_stride & 15) == 0);
    const bool res_stride16 = !kHasRes || ((p.res_row_stride & 7) == 0);

    uint32_t acc_st = 0u;
    uint32_t acc_fp = 0u;

    for (uint32_t tile_id = cluster_id; tile_id < total_tiles; tile_id += num_clusters) {
      uint32_t m_cl = 0u, n_tile = 0u;
      decode_swizzled_tile(tile_id, m_cl, n_tile);
      const uint32_t gm_row0 = (m_cl * kCtaGroup + rank) * 128u + wid * 32u;
      const uint32_t n_base = n_tile * 128u;
      const bool full_128 = (n_base + 128u <= p.N);
      const bool tile_vec32 = full_128 && out_stride32 && res_stride32 &&
          ((reinterpret_cast<uintptr_t>(p.out + n_base) & 31u) == 0u) &&
          (!kHasRes || ((reinterpret_cast<uintptr_t>(p.residual + n_base) & 31u) == 0u));

      // PRE-MMA RESIDUAL PREFETCH FOR HALF 0 (4x 256-bit loads in flight overlapping MMA!).
      uint4 cur_lo[4], cur_hi[4];
      if constexpr (kHasRes) {
        if (tile_vec32 && gm_row0 < p.M) {
          const uint32_t nc = n_base + c0 * 8u;
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r = i * 8u + r_sub;
            if (gm_row0 + r < p.M) {
              ld_256b(p.residual + int64_t(gm_row0 + r) * p.res_row_stride + nc, cur_lo[i], cur_hi[i]);
            }
          }
        }
      }

      mbar_wait_sleep_cta(&tmem_full_mbar[acc_st], acc_fp);
      tc_fence_after();
      const uint32_t tmem_d = tmem_base + acc_st * 128u;

      if (gm_row0 < p.M) {
        if (tile_vec32) {
          // Fast 256-bit path: Half 0 prefetched pre-MMA, Half 1 prefetched during Half 0 drain!
#pragma unroll 1
          for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t n_col = n_base + h * 64u;
            float r0[32], r1[32];
            tc_ld_32x32b_x32_issue(tmem_d + h * 64u, r0);
            uint4 nxt_lo[4], nxt_hi[4];
            if constexpr (kHasRes) {
              if (h == 0u) {
                const uint32_t nc1 = n_base + 64u + c0 * 8u;
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                  const uint32_t r = i * 8u + r_sub;
                  if (gm_row0 + r < p.M) {
                    ld_256b(p.residual + int64_t(gm_row0 + r) * p.res_row_stride + nc1,
                            nxt_lo[i], nxt_hi[i]);
                  }
                }
              }
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r = i * 8u + r_sub;
                const uint32_t swr = r & 7u;
                s_warp[r * 8u + (c0 ^ swr)] = cur_lo[i];
                s_warp[r * 8u + (c1 ^ swr)] = cur_hi[i];
              }
              __syncwarp();
            }
            tc_wait_ld();
            tc_ld_32x32b_x32_issue(tmem_d + h * 64u + 32u, r1);
            if constexpr (kHasRes) {
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (0u ^ sw)], &r0[0]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (1u ^ sw)], &r0[8]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (2u ^ sw)], &r0[16]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (3u ^ sw)], &r0[24]);
            }
            s_warp[lane * 8u + (0u ^ sw)] = pack_8f32_to_bf16_u4(&r0[0]);
            s_warp[lane * 8u + (1u ^ sw)] = pack_8f32_to_bf16_u4(&r0[8]);
            s_warp[lane * 8u + (2u ^ sw)] = pack_8f32_to_bf16_u4(&r0[16]);
            s_warp[lane * 8u + (3u ^ sw)] = pack_8f32_to_bf16_u4(&r0[24]);
            tc_wait_ld();
            if (h == 1u) release_tmem(acc_st);
            if constexpr (kHasRes) {
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (4u ^ sw)], &r1[0]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (5u ^ sw)], &r1[8]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (6u ^ sw)], &r1[16]);
              add_bf16_u4_to_8f32(s_warp[lane * 8u + (7u ^ sw)], &r1[24]);
            }
            s_warp[lane * 8u + (4u ^ sw)] = pack_8f32_to_bf16_u4(&r1[0]);
            s_warp[lane * 8u + (5u ^ sw)] = pack_8f32_to_bf16_u4(&r1[8]);
            s_warp[lane * 8u + (6u ^ sw)] = pack_8f32_to_bf16_u4(&r1[16]);
            s_warp[lane * 8u + (7u ^ sw)] = pack_8f32_to_bf16_u4(&r1[24]);
            __syncwarp();
            const uint32_t nc = n_col + c0 * 8u;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
              const uint32_t r = i * 8u + r_sub;
              if (gm_row0 + r < p.M) {
                const uint32_t swr = r & 7u;
                st_256b(
                    p.out + int64_t(gm_row0 + r) * p.out_row_stride + nc,
                    s_warp[r * 8u + (c0 ^ swr)],
                    s_warp[r * 8u + (c1 ^ swr)]);
              }
            }
            __syncwarp();
            if constexpr (kHasRes) {
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) { cur_lo[i] = nxt_lo[i]; cur_hi[i] = nxt_hi[i]; }
            }
          }
        } else {
          // Non-32B-aligned / partial-N tail path (16B vectorized or direct scalar).
          const bool has_h1 = (n_base + 64u < p.N);
#pragma unroll 1
          for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t n_col = n_base + h * 64u;
            if (h == 1u && !has_h1) break;
            const bool last_half = (h == 1u) || !has_h1;
            const bool vec16_ok = (n_col + 64u <= p.N) && out_stride16 && res_stride16 &&
                ((reinterpret_cast<uintptr_t>(p.out + n_col) & 15u) == 0u) &&
                (!kHasRes || ((reinterpret_cast<uintptr_t>(p.residual + n_col) & 15u) == 0u));
            float r0[32], r1[32];
            if (vec16_ok) {
              tc_ld_32x32b_x32_issue(tmem_d + h * 64u, r0);
              if constexpr (kHasRes) {
                const uint32_t nc = n_col + c0 * 8u;
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                  const uint32_t r = i * 8u + r_sub;
                  if (gm_row0 + r < p.M) {
                    const __nv_bfloat16* rp = p.residual + int64_t(gm_row0 + r) * p.res_row_stride + nc;
                    const uint32_t swr = r & 7u;
                    s_warp[r * 8u + (c0 ^ swr)] = *reinterpret_cast<const uint4*>(rp);
                    s_warp[r * 8u + (c1 ^ swr)] = *reinterpret_cast<const uint4*>(rp + 8u);
                  }
                }
                __syncwarp();
              }
              tc_wait_ld();
              tc_ld_32x32b_x32_issue(tmem_d + h * 64u + 32u, r1);
              if constexpr (kHasRes) {
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (0u ^ sw)], &r0[0]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (1u ^ sw)], &r0[8]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (2u ^ sw)], &r0[16]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (3u ^ sw)], &r0[24]);
              }
              s_warp[lane * 8u + (0u ^ sw)] = pack_8f32_to_bf16_u4(&r0[0]);
              s_warp[lane * 8u + (1u ^ sw)] = pack_8f32_to_bf16_u4(&r0[8]);
              s_warp[lane * 8u + (2u ^ sw)] = pack_8f32_to_bf16_u4(&r0[16]);
              s_warp[lane * 8u + (3u ^ sw)] = pack_8f32_to_bf16_u4(&r0[24]);
              tc_wait_ld();
              if (last_half) release_tmem(acc_st);
              if constexpr (kHasRes) {
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (4u ^ sw)], &r1[0]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (5u ^ sw)], &r1[8]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (6u ^ sw)], &r1[16]);
                add_bf16_u4_to_8f32(s_warp[lane * 8u + (7u ^ sw)], &r1[24]);
              }
              s_warp[lane * 8u + (4u ^ sw)] = pack_8f32_to_bf16_u4(&r1[0]);
              s_warp[lane * 8u + (5u ^ sw)] = pack_8f32_to_bf16_u4(&r1[8]);
              s_warp[lane * 8u + (6u ^ sw)] = pack_8f32_to_bf16_u4(&r1[16]);
              s_warp[lane * 8u + (7u ^ sw)] = pack_8f32_to_bf16_u4(&r1[24]);
              __syncwarp();
              const uint32_t nc = n_col + c0 * 8u;
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r = i * 8u + r_sub;
                if (gm_row0 + r < p.M) {
                  const uint32_t swr = r & 7u;
                  __nv_bfloat16* op = p.out + int64_t(gm_row0 + r) * p.out_row_stride + nc;
                  *reinterpret_cast<uint4*>(op) = s_warp[r * 8u + (c0 ^ swr)];
                  *reinterpret_cast<uint4*>(op + 8u) = s_warp[r * 8u + (c1 ^ swr)];
                }
              }
              __syncwarp();
            } else {
              tc_ld_32x32b_x32(tmem_d + h * 64u, r0);
              tc_ld_32x32b_x32(tmem_d + h * 64u + 32u, r1);
              if (last_half) release_tmem(acc_st);
              const uint32_t mg = gm_row0 + lane;
              if (mg < p.M) {
                for (uint32_t c = 0u; c < 32u; ++c) {
                  if (n_col + c < p.N) {
                    float v = r0[c];
                    if constexpr (kHasRes) {
                      v += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_col + c]);
                    }
                    p.out[int64_t(mg) * p.out_row_stride + n_col + c] = f32_to_bf16(v);
                  }
                  if (n_col + 32u + c < p.N) {
                    float v = r1[c];
                    if constexpr (kHasRes) {
                      v += bf16_to_f32(
                          p.residual[int64_t(mg) * p.res_row_stride + n_col + 32u + c]);
                    }
                    p.out[int64_t(mg) * p.out_row_stride + n_col + 32u + c] = f32_to_bf16(v);
                  }
                }
              }
            }
          }
        }
      } else {
        release_tmem(acc_st);
      }

      if (++acc_st == kAccStages) {
        acc_st = 0u;
        acc_fp ^= 1u;
      }
    }
  }

  if constexpr (kIs2Cta) {
    cluster_sync();
    if (wid == 0u) tmem_dealloc_2cta<Cfg::kTmemCols>(*tmem_base_smem);
  } else {
    __syncthreads();
    if (wid == 0u) tmem_dealloc_1cta<Cfg::kTmemCols>(*tmem_base_smem);
  }
  pdl_launch_dependents();
#else
  (void)tma_a; (void)tma_b; (void)tma_sfa; (void)tma_sfb; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Shared SM103 Device Epilogue Helpers
//   - 32-col SWIZZLE_64B (`epilogue_drain_32col_tile`): works for arbitrary kBN%32==0 with
//     pre-MMA chunk-0 residual prefetch and chunk s+1 residual overlap with `tcgen05.ld.x32`.
//   - 64-col SWIZZLE_128B (`epilogue_drain_64col_tile`): full 128B cache-line stores and
//     pipelined `tcgen05.ld.x32` overlapped with BF16 packing for `kHasRes == false`, `kBN%64==0`.
// ---------------------------------------------------------------------------

#if LAOYAO_MXFP8_SM100_ARCH
template <uint32_t kBN, bool kHasRes, bool kOverlap>
__device__ __forceinline__ void epilogue_drain_32col_tile(
    uint32_t td,
    uint4* s_warp,  // 128 uint4 (2 KiB) per warp
    const Mxfp8GemmParams& p,
    uint32_t gm_row0,
    uint32_t n_base,
    uint32_t lane,
    bool rev,
    bool tile_vec32,
    bool tile_vec16,
    uint32_t to0_bar,  // 0 if !kOverlap
    uint32_t te0_bar,  // 0 if 1-wave (no t_empty)
    uint64_t* t_full_bar,
    uint32_t t_full_phase) {
  constexpr uint32_t kChunks = kBN / 32u;
  const uint32_t sw = (lane >> 1) & 3u;
  const uint32_t r_sub = lane >> 1;          // 0..15 (2 passes: r_sub, r_sub+16)
  const uint32_t c0_u4 = (lane & 1u) << 1;   // 0 or 2 (each thread loads/stores 16 BF16 = 32B)
  const uint32_t c1_u4 = c0_u4 | 1u;
  const bool row_valid = (gm_row0 < p.M);

  auto load_res_32 = [&](uint32_t c_idx, uint4 (&lo)[2], uint4 (&hi)[2]) {
    const uint32_t n_col = n_base + c_idx * 32u;
    if (n_col + 32u <= p.N && (tile_vec32 || tile_vec16)) {
      const uint32_t nc = n_col + c0_u4 * 8u;
#pragma unroll
      for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t r = i * 16u + r_sub;
        if (gm_row0 + r < p.M) {
          const __nv_bfloat16* rp = p.residual + int64_t(gm_row0 + r) * p.res_row_stride + nc;
          if (tile_vec32) {
            ld_256b(rp, lo[i], hi[i]);
          } else {
            lo[i] = *reinterpret_cast<const uint4*>(rp);
            hi[i] = *reinterpret_cast<const uint4*>(rp + 8u);
          }
        }
      }
    }
  };

  uint4 cur_lo[2], cur_hi[2];
  if constexpr (kHasRes) {
    if (row_valid) {
      const uint32_t c_first = rev ? (kChunks - 1u) : 0u;
      load_res_32(c_first, cur_lo, cur_hi);
    }
  }

  mbar_wait_sleep_cta(t_full_bar, t_full_phase);
  tc_fence_after();

  if (!row_valid) {
    if constexpr (kOverlap) {
      tc_fence_before();
      __syncwarp();
      if (elect_one()) mbar_arrive_cluster(to0_bar);
    }
    if (te0_bar != 0u) {
      tc_fence_before();
      __syncwarp();
      if (elect_one()) mbar_arrive_cluster(te0_bar);
    }
    return;
  }

#pragma unroll 1
  for (uint32_t s = 0u; s < kChunks; ++s) {
    const uint32_t c = rev ? (kChunks - 1u - s) : s;
    const uint32_t n_col = n_base + c * 32u;
    const bool vec_ok = (n_col + 32u <= p.N) && (tile_vec32 || tile_vec16);

    float reg[32];
    tc_ld_32x32b_x32_issue(td + c * 32u, reg);

    uint4 nxt_lo[2], nxt_hi[2];
    if constexpr (kHasRes) {
      if (s + 1u < kChunks) {
        const uint32_t c_next = rev ? (kChunks - 2u - s) : (s + 1u);
        load_res_32(c_next, nxt_lo, nxt_hi);
      }
      if (vec_ok) {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
          const uint32_t r = i * 16u + r_sub;
          const uint32_t swr = (r >> 1) & 3u;
          s_warp[r * 4u + (c0_u4 ^ swr)] = cur_lo[i];
          s_warp[r * 4u + (c1_u4 ^ swr)] = cur_hi[i];
        }
        __syncwarp();
      }
    }

    tc_wait_ld();
    if constexpr (kOverlap) {
      if (s == 0u) {
        tc_fence_before();
        __syncwarp();
        if (elect_one()) mbar_arrive_cluster(to0_bar);
      }
    }
    if (te0_bar != 0u && s == kChunks - 1u) {
      tc_fence_before();
      __syncwarp();
      if (elect_one()) mbar_arrive_cluster(te0_bar);
    }

    if (vec_ok) {
      if constexpr (kHasRes) {
        add_bf16_u4_to_8f32(s_warp[lane * 4u + (0u ^ sw)], &reg[0]);
        add_bf16_u4_to_8f32(s_warp[lane * 4u + (1u ^ sw)], &reg[8]);
        add_bf16_u4_to_8f32(s_warp[lane * 4u + (2u ^ sw)], &reg[16]);
        add_bf16_u4_to_8f32(s_warp[lane * 4u + (3u ^ sw)], &reg[24]);
      }
      s_warp[lane * 4u + (0u ^ sw)] = pack_8f32_to_bf16_u4(&reg[0]);
      s_warp[lane * 4u + (1u ^ sw)] = pack_8f32_to_bf16_u4(&reg[8]);
      s_warp[lane * 4u + (2u ^ sw)] = pack_8f32_to_bf16_u4(&reg[16]);
      s_warp[lane * 4u + (3u ^ sw)] = pack_8f32_to_bf16_u4(&reg[24]);
      __syncwarp();
      const uint32_t nc = n_col + c0_u4 * 8u;
#pragma unroll
      for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t r = i * 16u + r_sub;
        if (gm_row0 + r < p.M) {
          const uint32_t swr = (r >> 1) & 3u;
          const uint4 lo = s_warp[r * 4u + (c0_u4 ^ swr)];
          const uint4 hi = s_warp[r * 4u + (c1_u4 ^ swr)];
          __nv_bfloat16* op = p.out + int64_t(gm_row0 + r) * p.out_row_stride + nc;
          if (tile_vec32) {
            if (p.evict_out != 0u) st_cs_256b(op, lo, hi);
            else st_256b(op, lo, hi);
          } else {
            *reinterpret_cast<uint4*>(op) = lo;
            *reinterpret_cast<uint4*>(op + 8u) = hi;
          }
        }
      }
      __syncwarp();
    } else if (n_col < p.N) {
      const uint32_t mg = gm_row0 + lane;
      if (mg < p.M) {
        for (uint32_t j = 0u; j < 32u; ++j) {
          if (n_col + j < p.N) {
            float v = reg[j];
            if constexpr (kHasRes) {
              v += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_col + j]);
            }
            p.out[int64_t(mg) * p.out_row_stride + n_col + j] = f32_to_bf16(v);
          }
        }
      }
    }

    if constexpr (kHasRes) {
      cur_lo[0] = nxt_lo[0]; cur_hi[0] = nxt_hi[0];
      cur_lo[1] = nxt_lo[1]; cur_hi[1] = nxt_hi[1];
    }
  }
}

template <uint32_t kBN>
__device__ __forceinline__ void epilogue_drain_64col_tile(
    uint32_t td,
    uint4* s_warp,  // 256 uint4 (4 KiB) per warp, SWIZZLE_128B
    const Mxfp8GemmParams& p,
    uint32_t gm_row0,
    uint32_t n_base,
    uint32_t lane,
    bool tile_vec32,
    bool tile_vec16,
    uint64_t* t_full_bar,
    uint32_t t_full_phase) {
  static_assert((kBN % 64u) == 0u);
  constexpr uint32_t kHalves = kBN / 64u;
  const uint32_t sw = lane & 7u;
  const uint32_t r_sub = lane >> 2;          // 0..7 (4 passes: r_sub + i*8)
  const uint32_t c0_u4 = (lane & 3u) << 1;   // 0, 2, 4, 6 (4 threads/row x 32B = full 128B cache line!)
  const uint32_t c1_u4 = c0_u4 | 1u;

  mbar_wait_sleep_cta(t_full_bar, t_full_phase);
  tc_fence_after();
  if (gm_row0 >= p.M) return;

#pragma unroll 1
  for (uint32_t h = 0u; h < kHalves; ++h) {
    const uint32_t n_col = n_base + h * 64u;
    const bool vec_ok = (n_col + 64u <= p.N) && (tile_vec32 || tile_vec16);

    float r0[32], r1[32];
    tc_ld_32x32b_x32_issue(td + h * 64u, r0);
    tc_wait_ld();
    tc_ld_32x32b_x32_issue(td + h * 64u + 32u, r1);

    if (vec_ok) {
      s_warp[lane * 8u + (0u ^ sw)] = pack_8f32_to_bf16_u4(&r0[0]);
      s_warp[lane * 8u + (1u ^ sw)] = pack_8f32_to_bf16_u4(&r0[8]);
      s_warp[lane * 8u + (2u ^ sw)] = pack_8f32_to_bf16_u4(&r0[16]);
      s_warp[lane * 8u + (3u ^ sw)] = pack_8f32_to_bf16_u4(&r0[24]);
      tc_wait_ld();
      s_warp[lane * 8u + (4u ^ sw)] = pack_8f32_to_bf16_u4(&r1[0]);
      s_warp[lane * 8u + (5u ^ sw)] = pack_8f32_to_bf16_u4(&r1[8]);
      s_warp[lane * 8u + (6u ^ sw)] = pack_8f32_to_bf16_u4(&r1[16]);
      s_warp[lane * 8u + (7u ^ sw)] = pack_8f32_to_bf16_u4(&r1[24]);
      __syncwarp();
      const uint32_t nc = n_col + c0_u4 * 8u;
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t r = i * 8u + r_sub;
        if (gm_row0 + r < p.M) {
          const uint32_t swr = r & 7u;
          const uint4 lo = s_warp[r * 8u + (c0_u4 ^ swr)];
          const uint4 hi = s_warp[r * 8u + (c1_u4 ^ swr)];
          __nv_bfloat16* op = p.out + int64_t(gm_row0 + r) * p.out_row_stride + nc;
          if (tile_vec32) {
            if (p.evict_out != 0u) st_cs_256b(op, lo, hi);
            else st_256b(op, lo, hi);
          } else {
            *reinterpret_cast<uint4*>(op) = lo;
            *reinterpret_cast<uint4*>(op + 8u) = hi;
          }
        }
      }
      __syncwarp();
    } else {
      tc_wait_ld();
      if (n_col < p.N) {
        const uint32_t mg = gm_row0 + lane;
        if (mg < p.M) {
          for (uint32_t j = 0u; j < 32u; ++j) {
            if (n_col + j < p.N) {
              p.out[int64_t(mg) * p.out_row_stride + n_col + j] = f32_to_bf16(r0[j]);
            }
            if (n_col + 32u + j < p.N) {
              p.out[int64_t(mg) * p.out_row_stride + n_col + 32u + j] = f32_to_bf16(r1[j]);
            }
          }
        }
      }
    }
  }
}
#endif  // LAOYAO_MXFP8_SM100_ARCH

// ---------------------------------------------------------------------------
// Kernel Family 1B: 1-Wave 2-SM Swapped-AB `256_N x {192_M, 128+160_M}`
//   - Reads large weight B ONCE for all M <= 288 rows (zero Split-K, zero workspace).
//   - Parallel `tmem_alloc` + `mbar_init`, leader-only `expect_tx`, unrolled K-loop, early PDL.
// ---------------------------------------------------------------------------

template <uint32_t kM0, uint32_t kM1, uint32_t kStages>
struct Swapped2CtaCfg {
  static constexpr bool kDual = (kM1 > 0u);
  static constexpr uint32_t kTotalM = kM0 + kM1;
  static constexpr uint32_t kBBytes = 128u * kBK;
  static constexpr uint32_t kA0Bytes = (kM0 / 2u) * kBK;
  static constexpr uint32_t kA1Bytes = (kM1 / 2u) * kBK;
  static constexpr uint32_t kABStride = kBBytes + kA0Bytes + kA1Bytes;
  static constexpr uint32_t kSfa0 = (kM0 > 128u) ? 2u : 1u;
  static constexpr uint32_t kSfa1 = kDual ? ((kM1 > 128u) ? 2u : 1u) : 0u;
  static constexpr uint32_t kSfAtoms = 1u + kSfa0 + kSfa1;
  static constexpr uint32_t kSfStride = kSfAtoms * kAtomBytes;
  static constexpr uint32_t kStageTxBytes = kABStride + kSfStride;
  static constexpr uint32_t kSfCols = kSfAtoms * 4u;
  static constexpr uint32_t kSfSlots = (kTotalM + kStages * kSfCols <= 512u) ? kStages : 4u;
  static constexpr uint32_t kTmemCols = 512u;
  static_assert((kABStride % 1024u) == 0u && (kSfStride % 512u) == 0u);
  static_assert(kTotalM + kSfSlots * kSfCols <= kTmemCols);

  static constexpr size_t kAbOff = 0u;
  static constexpr size_t kSfOff = size_t(kStages) * size_t(kABStride);
  static constexpr size_t kMbarOff = kSfOff + size_t(kStages) * size_t(kSfStride);
  static constexpr size_t kSmemBytes = kMbarOff + 512u;
  static_assert(kSmemBytes <= kSmemBudget, "Swapped2Cta SMEM exceeds Blackwell 227 KiB budget");
};

template <uint32_t kM0, uint32_t kM1, uint32_t kStages, bool kHasRes>
__global__ __launch_bounds__(192, 1) void mxfp8_swapped_2cta_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a0,
    const __grid_constant__ CUtensorMap tma_a1,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_sfa,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = Swapped2CtaCfg<kM0, kM1, kStages>;
  constexpr bool kDual = Cfg::kDual;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* ab_base = smem_raw + Cfg::kAbOff;
  uint8_t* sf_base = smem_raw + Cfg::kSfOff;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kMbarOff);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* t_full_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(t_full_mbar + 1u);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t n_cl = blockIdx.x >> 1;
  const uint32_t n_atom_raw = n_cl * 2u + rank;
  const uint32_t k_tiles = p.k_tiles;

  if (wid == 0u) {
    tmem_alloc_2cta<Cfg::kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  } else if (wid == 1u && lane < kStages) {
    mbar_init(&full_mbar[lane], 1u);
    mbar_init(&empty_mbar[lane], 1u);
    if (lane == 0u) mbar_init(t_full_mbar, 1u);
    fence_barrier_init();
  } else if (wid == 2u && elect_one()) {
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_a0);
    if constexpr (kDual) prefetch_tensormap(&tma_a1);
    prefetch_tensormap(&tma_sfb);
    prefetch_tensormap(&tma_sfa);
  }
  cluster_sync();

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
      const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
      const uint32_t b_atom = min_u32(n_atom_raw, b_r_atoms - 1u);
      const uint32_t ma1 = min_u32(1u, a_r_atoms - 1u);
      const uint32_t ma2 = min_u32(2u, a_r_atoms - 1u);
      const int32_t b_row = static_cast<int32_t>(n_atom_raw * 128u);
      const int32_t a0_row = static_cast<int32_t>(rank * (kM0 / 2u));
      const int32_t a1_row = static_cast<int32_t>(kM0 + rank * (kM1 / 2u));

      auto load_st = [&](uint32_t s, uint32_t kt, bool do_pdl) {
        uint8_t* const sb = ab_base + s * Cfg::kABStride;
        uint8_t* const ssf = sf_base + s * Cfg::kSfStride;
        const uint32_t fb = f0 + s * 8u;
        const int32_t kc = static_cast<int32_t>(kt * kBK);
        const int32_t sc = static_cast<int32_t>(kt * 64u);
        if (rank == 0u) mbar_expect_tx_cta(&full_mbar[s], 2u * Cfg::kStageTxBytes);
        tma_2cta(sb, &tma_b, kc, b_row, fb);
        tma_2cta(ssf, &tma_sfb, sc, static_cast<int32_t>(b_atom), fb);
        if (do_pdl) pdl_wait();
        tma_2cta(sb + Cfg::kBBytes, &tma_a0, kc, a0_row, fb);
        tma_2cta(ssf + kAtomBytes, &tma_sfa, sc, 0, fb);
        if constexpr (Cfg::kSfa0 == 2u) {
          tma_2cta(ssf + 2u * kAtomBytes, &tma_sfa, sc, static_cast<int32_t>(ma1), fb);
        }
        if constexpr (kDual) {
          tma_2cta(sb + Cfg::kBBytes + Cfg::kA0Bytes, &tma_a1, kc, a1_row, fb);
          tma_2cta(ssf + (1u + Cfg::kSfa0) * kAtomBytes, &tma_sfa, sc, static_cast<int32_t>(ma1), fb);
          if constexpr (Cfg::kSfa1 == 2u) {
            tma_2cta(ssf + (2u + Cfg::kSfa0) * kAtomBytes, &tma_sfa, sc, static_cast<int32_t>(ma2), fb);
          }
        }
      };

      load_st(0u, 0u, true);
      const uint32_t pre_end = min_u32(kStages, k_tiles);
      for (uint32_t kt = 1u; kt < pre_end; ++kt) load_st(kt, kt, false);
      uint32_t st = 0u;
      uint32_t ep = 0u;
      for (uint32_t kt = kStages; kt < k_tiles; ++kt) {
        mbar_wait_sleep_cta(&empty_mbar[st], ep);
        load_st(st, kt, false);
        if (++st == kStages) {
          st = 0u;
          ep ^= 1u;
        }
      }
      pdl_launch_dependents();
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      const uint32_t tb = *tmem_base_smem;
      const uint32_t blo = make_desc_lo(to_shared(ab_base));
      const uint32_t a0lo = make_desc_lo(to_shared(ab_base) + Cfg::kBBytes);
      const uint32_t a1lo = make_desc_lo(to_shared(ab_base) + Cfg::kBBytes + Cfg::kA0Bytes);
      const uint32_t sflo = make_desc_lo(to_shared(sf_base));
      constexpr uint32_t kAbStep = Cfg::kABStride >> 4;
      constexpr uint32_t kSfStep = Cfg::kSfStride >> 4;
      constexpr uint32_t kId0_0 = make_mxfp8_idesc_const(256u, kM0, 0u);
      constexpr uint32_t kId0_1 = make_mxfp8_idesc_const(256u, kM0, 1u);
      constexpr uint32_t kId0_2 = make_mxfp8_idesc_const(256u, kM0, 2u);
      constexpr uint32_t kId0_3 = make_mxfp8_idesc_const(256u, kM0, 3u);
      constexpr uint32_t kM1Safe = kDual ? kM1 : 16u;
      constexpr uint32_t kId1_0 = make_mxfp8_idesc_const(256u, kM1Safe, 0u);
      constexpr uint32_t kId1_1 = make_mxfp8_idesc_const(256u, kM1Safe, 1u);
      constexpr uint32_t kId1_2 = make_mxfp8_idesc_const(256u, kM1Safe, 2u);
      constexpr uint32_t kId1_3 = make_mxfp8_idesc_const(256u, kM1Safe, 3u);

      auto run_stage = [&](uint32_t s, uint32_t fp, bool first) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t sf_idx = (Cfg::kSfSlots == kStages) ? s : (s & 3u);
        const uint32_t sft = tb + Cfg::kTotalM + sf_idx * Cfg::kSfCols;
        const uint32_t sl = sflo + s * kSfStep;
#pragma unroll
        for (uint32_t a = 0u; a < Cfg::kSfAtoms; ++a) {
          tc_cp_sf_2cta(sft + a * 4u, pack_sf_desc(sl + a * 32u));
        }
        const uint32_t db = blo + s * kAbStep;
        const uint32_t da0 = a0lo + s * kAbStep;
        const uint32_t acc0 = first ? 0u : 1u;
        tc_mma_mxfp8_2cta<kId0_0>(tb, pack_sw128_desc(db + 0u), pack_sw128_desc(da0 + 0u), sft, sft + 4u, acc0);
        tc_mma_mxfp8_2cta_acc1<kId0_1>(tb, pack_sw128_desc(db + 2u), pack_sw128_desc(da0 + 2u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId0_2>(tb, pack_sw128_desc(db + 4u), pack_sw128_desc(da0 + 4u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId0_3>(tb, pack_sw128_desc(db + 6u), pack_sw128_desc(da0 + 6u), sft, sft + 4u);
        if constexpr (kDual) {
          const uint32_t da1 = a1lo + s * kAbStep;
          const uint32_t sfa1 = sft + (1u + Cfg::kSfa0) * 4u;
          tc_mma_mxfp8_2cta<kId1_0>(tb + kM0, pack_sw128_desc(db + 0u), pack_sw128_desc(da1 + 0u), sft, sfa1, acc0);
          tc_mma_mxfp8_2cta_acc1<kId1_1>(tb + kM0, pack_sw128_desc(db + 2u), pack_sw128_desc(da1 + 2u), sft, sfa1);
          tc_mma_mxfp8_2cta_acc1<kId1_2>(tb + kM0, pack_sw128_desc(db + 4u), pack_sw128_desc(da1 + 4u), sft, sfa1);
          tc_mma_mxfp8_2cta_acc1<kId1_3>(tb + kM0, pack_sw128_desc(db + 6u), pack_sw128_desc(da1 + 6u), sft, sfa1);
        }
        tc_commit_2cta(&empty_mbar[s]);
      };

      uint32_t fp = 0u;
      uint32_t kt = 0u;
#pragma unroll 1
      for (; kt + kStages <= k_tiles; kt += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) run_stage(s, fp, (kt == 0u && s == 0u));
        fp ^= 1u;
      }
      for (uint32_t s = 0u; kt < k_tiles; ++s, ++kt) run_stage(s, fp, kt == 0u);
      tc_commit_2cta(t_full_mbar);
    }
  } else {
    const uint32_t tb = *tmem_base_smem;
    if constexpr (kHasRes) pdl_wait();
    mbar_wait_sleep_cta(t_full_mbar, 0u);
    tc_fence_after();

    const uint32_t n_base = n_atom_raw * 128u;
    if (n_base < p.N) {
      const bool full_n = (n_base + 128u <= p.N);
      const bool vec32_ok = full_n &&
          ((reinterpret_cast<uintptr_t>(p.out + n_base) & 31u) == 0u) &&
          (p.M <= 1u || ((p.out_row_stride & 15) == 0)) &&
          (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 31u) == 0u) &&
                        (p.M <= 1u || ((p.res_row_stride & 15) == 0))));
      const bool vec16_ok = full_n && !vec32_ok &&
          ((reinterpret_cast<uintptr_t>(p.out + n_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
          (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 15u) == 0u) &&
                        (p.M <= 1u || ((p.res_row_stride & 7) == 0))));

      if constexpr (!kHasRes) {
        // Bank-conflict-free 32-bit SMEM BF16x2 transpose via 1-cycle lane-pair shuffle!
        // Stride = 80 u32 (160 BF16, 320 B): even lanes hit banks 0..15, odd lanes hit banks 16..31.
        constexpr uint32_t kBfStrideU32 = 80u;
        constexpr uint32_t kBfStride = kBfStrideU32 * 2u;
        uint32_t* s_u32 = reinterpret_cast<uint32_t*>(smem_raw);
        __nv_bfloat16* s_bf = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        const uint32_t odd = tid & 1u;
        const uint32_t col_u32 = tid >> 1;
        float r_cur[32];
        tc_ld_32x32b_x32_issue(tb, r_cur);
        for (uint32_t m0 = 0u; m0 < p.M; m0 += 32u) {
          tc_wait_ld();
          float r_nxt[32];
          if (m0 + 32u < p.M) tc_ld_32x32b_x32_issue(tb + m0 + 32u, r_nxt);
#pragma unroll
          for (uint32_t i = 0u; i < 32u; i += 2u) {
            uint32_t b01;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b01) : "f"(r_cur[i]), "f"(r_cur[i + 1u]));
            const uint32_t lo = b01 & 0xFFFFu;
            const uint32_t hi = b01 >> 16;
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
            const uint32_t packed = odd ? ((hi << 16) | peer) : ((peer << 16) | lo);
            s_u32[(m0 + i + odd) * kBfStrideU32 + col_u32] = packed;
          }
          if (m0 + 32u < p.M) {
#pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) r_cur[i] = r_nxt[i];
          }
        }
        bar_sync_epilogue();
        if (vec32_ok || vec16_ok) {
          const uint32_t row_w = tid >> 3;
          const uint32_t col16 = (tid & 7u) * 16u;
          for (uint32_t ml = row_w; ml < p.M; ml += 16u) {
            const uint4* sp = reinterpret_cast<const uint4*>(s_bf + ml * kBfStride + col16);
            __nv_bfloat16* op = p.out + int64_t(ml) * p.out_row_stride + n_base + col16;
            if (vec32_ok) {
              st_256b(op, sp[0], sp[1]);
            } else {
              *reinterpret_cast<uint4*>(op) = sp[0];
              *reinterpret_cast<uint4*>(op + 8u) = sp[1];
            }
          }
        } else if (n_base + tid < p.N) {
          for (uint32_t ml = 0u; ml < p.M; ++ml) {
            p.out[int64_t(ml) * p.out_row_stride + n_base + tid] = s_bf[ml * kBfStride + tid];
          }
        }
      } else {
        // Fused residual in FP32 chunks of 32 rows (16.9 KiB in reused pipe SMEM).
        constexpr uint32_t kEpiStride = 132u;
        float* s_epi = reinterpret_cast<float*>(smem_raw);
        for (uint32_t m0 = 0u; m0 < p.M; m0 += 32u) {
          const uint32_t chunk = min_u32(32u, p.M - m0);
          float r[32];
          tc_ld_32x32b_x32(tb + m0, r);
#pragma unroll
          for (uint32_t i = 0u; i < 32u; ++i) s_epi[i * kEpiStride + tid] = r[i];
          bar_sync_epilogue();
          if (vec32_ok || vec16_ok) {
            const uint32_t row_w = tid >> 3;
            const uint32_t col16 = (tid & 7u) * 16u;
            for (uint32_t ml = row_w; ml < chunk; ml += 16u) {
              const __nv_bfloat16* rp =
                  p.residual + int64_t(m0 + ml) * p.res_row_stride + n_base + col16;
              uint4 rlo, rhi;
              if (vec32_ok) {
                ld_256b(rp, rlo, rhi);
              } else {
                rlo = *reinterpret_cast<const uint4*>(rp);
                rhi = *reinterpret_cast<const uint4*>(rp + 8u);
              }
              const float* src = s_epi + ml * kEpiStride + col16;
              const float4 f0 = *reinterpret_cast<const float4*>(src);
              const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
              const float4 f2 = *reinterpret_cast<const float4*>(src + 8u);
              const float4 f3 = *reinterpret_cast<const float4*>(src + 12u);
              float v0[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
              float v1[8] = {f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
              add_bf16_u4_to_8f32(rlo, v0);
              add_bf16_u4_to_8f32(rhi, v1);
              __nv_bfloat16* op = p.out + int64_t(m0 + ml) * p.out_row_stride + n_base + col16;
              if (vec32_ok) {
                st_256b(op, pack_8f32_to_bf16_u4(v0), pack_8f32_to_bf16_u4(v1));
              } else {
                *reinterpret_cast<uint4*>(op) = pack_8f32_to_bf16_u4(v0);
                *reinterpret_cast<uint4*>(op + 8u) = pack_8f32_to_bf16_u4(v1);
              }
            }
          } else if (n_base + tid < p.N) {
            for (uint32_t ml = 0u; ml < chunk; ++ml) {
              const float val = s_epi[ml * kEpiStride + tid] +
                  bf16_to_f32(p.residual[int64_t(m0 + ml) * p.res_row_stride + n_base + tid]);
              p.out[int64_t(m0 + ml) * p.out_row_stride + n_base + tid] = f32_to_bf16(val);
            }
          }
          bar_sync_epilogue();
        }
      }
    }
  }
  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<Cfg::kTmemCols>(*tmem_base_smem);
#else
  (void)tma_b; (void)tma_a0; (void)tma_a1; (void)tma_sfb; (void)tma_sfa; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Kernel Family 1C: 1-Wave 2-SM `256_M x 64_N` (10-Stage, Dedicated SF-Shift Warp)
//   - Doubles active clusters vs `256x128` on medium-M (`128 < M <= 256`) while reading B ONCE!
// ---------------------------------------------------------------------------

struct TwoCta64NCfg {
  static constexpr uint32_t kStages = 10u;
  static constexpr uint32_t kABytes = 128u * kBK;
  static constexpr uint32_t kBBytes = 32u * kBK;
  static constexpr uint32_t kABStride = kABytes + kBBytes;        // 20 KiB
  static constexpr uint32_t kSfStride = 2u * kAtomBytes;          // 1 KiB
  static constexpr uint32_t kTxNoShift = kABStride + kSfStride;   // 21 KiB
  static constexpr uint32_t kTxShift = kABStride + kAtomBytes;    // 20.5 KiB (SFB on local mbar)
  static constexpr uint32_t kTmemCols = 256u;                     // 64 acc + 10*8=80 SF <= 256!
  static_assert((kABStride % 1024u) == 0u && (kSfStride % 512u) == 0u);
  static_assert(64u + kStages * 8u <= kTmemCols);

  static constexpr size_t kAbOff = 0u;
  static constexpr size_t kSfOff = size_t(kStages) * size_t(kABStride);
  static constexpr size_t kMbarOff = kSfOff + size_t(kStages) * size_t(kSfStride);
  static constexpr size_t kSmemBytes = kMbarOff + 512u;
  static_assert(kSmemBytes <= kSmemBudget, "TwoCta64N SMEM exceeds Blackwell 227 KiB budget");
};

template <bool kHasRes>
__global__ __launch_bounds__(224, 1) void mxfp8_2cta_64n_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = TwoCta64NCfg;
  constexpr uint32_t kStages = Cfg::kStages;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* ab_base = smem_raw + Cfg::kAbOff;
  uint8_t* sf_base = smem_raw + Cfg::kSfOff;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kMbarOff);
  uint64_t* sfb_in_mbar = full_mbar + kStages;
  uint64_t* empty_mbar = sfb_in_mbar + kStages;
  uint64_t* t_full_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(t_full_mbar + 1u);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t n_tile = blockIdx.x >> 1;
  const uint32_t m_cl = blockIdx.y;
  const uint32_t k_tiles = p.k_tiles;
  const bool need_shift = (n_tile & 1u) != 0u;

  if (wid == 0u) {
    tmem_alloc_2cta<Cfg::kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  } else if (wid == 1u && lane < kStages) {
    mbar_init(&full_mbar[lane], need_shift ? 3u : 1u);
    mbar_init(&sfb_in_mbar[lane], 1u);
    mbar_init(&empty_mbar[lane], 1u);
    if (lane == 0u) mbar_init(t_full_mbar, 1u);
    fence_barrier_init();
  } else if (wid == 2u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  cluster_sync();

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      const uint32_t m_atom = m_cl * 2u + rank;
      const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
      const uint32_t b_atom = min_u32(n_tile >> 1, b_r_atoms - 1u);
      const int32_t a_row = static_cast<int32_t>(m_atom * 128u);
      const int32_t b_row = static_cast<int32_t>(n_tile * 64u + rank * 32u);

      auto load_st = [&](uint32_t s, uint32_t kt, bool do_pdl) {
        uint8_t* const sa = ab_base + s * Cfg::kABStride;
        uint8_t* const ssf = sf_base + s * Cfg::kSfStride;
        const uint32_t fb = f0 + s * 8u;
        const int32_t kc = static_cast<int32_t>(kt * kBK);
        const int32_t sc = static_cast<int32_t>(kt * 64u);
        if (rank == 0u) {
          mbar_expect_tx_cta(&full_mbar[s], need_shift ? (2u * Cfg::kTxShift) : (2u * Cfg::kTxNoShift));
        }
        tma_2cta(sa + Cfg::kABytes, &tma_b, kc, b_row, fb);
        if (need_shift) {
          mbar_expect_tx_cta(&sfb_in_mbar[s], kAtomBytes);
          tma_1cta(ssf + kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(b_atom), &sfb_in_mbar[s]);
        } else {
          tma_2cta(ssf + kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(b_atom), fb);
        }
        if (do_pdl) pdl_wait();
        tma_2cta(sa, &tma_a, kc, a_row, fb);
        tma_2cta(ssf, &tma_sfa, sc, static_cast<int32_t>(m_atom), fb);
      };

      load_st(0u, 0u, true);
      const uint32_t pre_end = min_u32(kStages, k_tiles);
      for (uint32_t kt = 1u; kt < pre_end; ++kt) load_st(kt, kt, false);
      uint32_t st = 0u;
      uint32_t ep = 0u;
      for (uint32_t kt = kStages; kt < k_tiles; ++kt) {
        mbar_wait_sleep_cta(&empty_mbar[st], ep);
        load_st(st, kt, false);
        if (++st == kStages) {
          st = 0u;
          ep ^= 1u;
        }
      }
      pdl_launch_dependents();
    }
  } else if (wid == 6u) {
    if (need_shift) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      uint32_t st = 0u;
      uint32_t fp = 0u;
      for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        mbar_wait_sleep_cta(&sfb_in_mbar[st], fp);
        uint4* const p_sf = reinterpret_cast<uint4*>(sf_base + st * Cfg::kSfStride + kAtomBytes);
        uint4 v = p_sf[lane];
        v.x = v.z;
        v.y = v.w;
        p_sf[lane] = v;
        fence_proxy_async_shared_cta();
        __syncwarp();
        if (elect_one()) mbar_arrive_cluster(f0 + st * 8u);
        if (++st == kStages) {
          st = 0u;
          fp ^= 1u;
        }
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      const uint32_t tb = *tmem_base_smem;
      const uint32_t alo = make_desc_lo(to_shared(ab_base));
      const uint32_t blo = make_desc_lo(to_shared(ab_base) + Cfg::kABytes);
      const uint32_t sflo = make_desc_lo(to_shared(sf_base));
      constexpr uint32_t kAbStep = Cfg::kABStride >> 4;
      constexpr uint32_t kSfStep = Cfg::kSfStride >> 4;
      constexpr uint32_t kId0 = make_mxfp8_idesc_const(256u, 64u, 0u);
      constexpr uint32_t kId1 = make_mxfp8_idesc_const(256u, 64u, 1u);
      constexpr uint32_t kId2 = make_mxfp8_idesc_const(256u, 64u, 2u);
      constexpr uint32_t kId3 = make_mxfp8_idesc_const(256u, 64u, 3u);

      auto run_stage = [&](uint32_t s, uint32_t fp, bool first) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t sft = tb + 64u + s * 8u;
        const uint32_t sl = sflo + s * kSfStep;
        tc_cp_sf_2cta(sft, pack_sf_desc(sl));
        tc_cp_sf_2cta(sft + 4u, pack_sf_desc(sl + 32u));
        const uint32_t da = alo + s * kAbStep;
        const uint32_t db = blo + s * kAbStep;
        tc_mma_mxfp8_2cta<kId0>(tb, pack_sw128_desc(da + 0u), pack_sw128_desc(db + 0u), sft, sft + 4u, first ? 0u : 1u);
        tc_mma_mxfp8_2cta_acc1<kId1>(tb, pack_sw128_desc(da + 2u), pack_sw128_desc(db + 2u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId2>(tb, pack_sw128_desc(da + 4u), pack_sw128_desc(db + 4u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId3>(tb, pack_sw128_desc(da + 6u), pack_sw128_desc(db + 6u), sft, sft + 4u);
        tc_commit_2cta(&empty_mbar[s]);
      };

      uint32_t fp = 0u;
      uint32_t kt = 0u;
#pragma unroll 1
      for (; kt + kStages <= k_tiles; kt += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) run_stage(s, fp, (kt == 0u && s == 0u));
        fp ^= 1u;
      }
      for (uint32_t s = 0u; kt < k_tiles; ++s, ++kt) run_stage(s, fp, kt == 0u);
      tc_commit_2cta(t_full_mbar);
    }
  } else {
    const uint32_t tb = *tmem_base_smem;
    if constexpr (kHasRes) pdl_wait();
    const uint32_t gm_row0 = (m_cl * 2u + rank) * 128u + wid * 32u;
    const uint32_t n_base = n_tile * 64u;
    const bool vec32_ok =
        ((reinterpret_cast<uintptr_t>(p.out) & 31u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 15) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 31u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 15) == 0))));
    const bool vec16_ok = !vec32_ok &&
        ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 15u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
    if constexpr (!kHasRes) {
      uint4* const s_warp = reinterpret_cast<uint4*>(smem_raw) + wid * 256u;
      epilogue_drain_64col_tile<64u>(
          tb, s_warp, p, gm_row0, n_base, lane, vec32_ok, vec16_ok, t_full_mbar, 0u);
    } else {
      uint4* const s_warp = reinterpret_cast<uint4*>(smem_raw) + wid * 128u;
      epilogue_drain_32col_tile<64u, true, false>(
          tb, s_warp, p, gm_row0, n_base, lane, false, vec32_ok, vec16_ok, 0u, 0u, t_full_mbar, 0u);
    }
  }
  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<Cfg::kTmemCols>(*tmem_base_smem);
#else
  (void)tma_a; (void)tma_b; (void)tma_sfa; (void)tma_sfb; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Kernel Family 2A: 1-Wave 2-SM Fast Path (`256_M x 128_N` 9-stage / `256_M x 256_N` 6-stage)
//   - Zero persistent loop, parallel `tmem_alloc` + `mbar_init`, unrolled K-loop, early PDL.
//   - Reuses pipe SMEM for epilogue after `t_full`, fitting 9 stages in 225.5 KiB for `128_N`!
// ---------------------------------------------------------------------------

template <uint32_t kBN, uint32_t kStages>
struct OneWave2CtaCfg {
  static_assert(kBN == 128u || kBN == 256u);
  static constexpr uint32_t kCtaB = kBN / 2u;
  static constexpr uint32_t kABytes = 128u * kBK;
  static constexpr uint32_t kBBytes = kCtaB * kBK;
  static constexpr uint32_t kABStride = kABytes + kBBytes;
  static constexpr uint32_t kSfbAtoms = kBN / 128u;
  static constexpr uint32_t kSfStride = (1u + kSfbAtoms) * kAtomBytes;
  static constexpr uint32_t kStageTxBytes = kABStride + kSfStride;
  static constexpr uint32_t kSfCols = (1u + kSfbAtoms) * 4u;
  static constexpr uint32_t kTmemCols = (kBN == 128u) ? 256u : 512u;
  static_assert((kABStride % 1024u) == 0u && (kSfStride % 512u) == 0u);
  static_assert(kBN + kStages * kSfCols <= kTmemCols);

  static constexpr size_t kAbOff = 0u;
  static constexpr size_t kSfOff = size_t(kStages) * size_t(kABStride);
  static constexpr size_t kMbarOff = kSfOff + size_t(kStages) * size_t(kSfStride);
  static constexpr size_t kSmemBytes = kMbarOff + 512u;
  static_assert(kSmemBytes <= kSmemBudget, "OneWave2Cta SMEM exceeds Blackwell 227 KiB budget");
};

template <uint32_t kBN, uint32_t kStages, bool kHasRes>
__global__ __launch_bounds__(192, 1) void mxfp8_1wave_2cta_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = OneWave2CtaCfg<kBN, kStages>;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* ab_base = smem_raw + Cfg::kAbOff;
  uint8_t* sf_base = smem_raw + Cfg::kSfOff;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kMbarOff);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* t_full_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(t_full_mbar + 1u);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t cl = blockIdx.x >> 1;
  const uint32_t n_tile = cl % p.n_tiles;
  const uint32_t m_cl = cl / p.n_tiles;
  const uint32_t k_tiles = p.k_tiles;

  if (wid == 0u) {
    tmem_alloc_2cta<Cfg::kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  } else if (wid == 1u && lane < kStages) {
    mbar_init(&full_mbar[lane], 1u);
    mbar_init(&empty_mbar[lane], 1u);
    if (lane == 0u) mbar_init(t_full_mbar, 1u);
    fence_barrier_init();
  } else if (wid == 2u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  cluster_sync();

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      const uint32_t m_atom = m_cl * 2u + rank;
      const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
      const uint32_t ba0 = min_u32(n_tile * Cfg::kSfbAtoms, b_r_atoms - 1u);
      const uint32_t ba1 = min_u32(ba0 + 1u, b_r_atoms - 1u);
      const int32_t a_row = static_cast<int32_t>(m_atom * 128u);
      const int32_t b_row = static_cast<int32_t>(n_tile * kBN + rank * Cfg::kCtaB);

      auto load_st = [&](uint32_t s, uint32_t kt, bool do_pdl) {
        uint8_t* const sa = ab_base + s * Cfg::kABStride;
        uint8_t* const ssf = sf_base + s * Cfg::kSfStride;
        const uint32_t fb = f0 + s * 8u;
        const int32_t kc = static_cast<int32_t>(kt * kBK);
        const int32_t sc = static_cast<int32_t>(kt * 64u);
        if (rank == 0u) mbar_expect_tx_cta(&full_mbar[s], 2u * Cfg::kStageTxBytes);
        tma_2cta(sa + Cfg::kABytes, &tma_b, kc, b_row, fb);
        tma_2cta(ssf + kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba0), fb);
        if constexpr (Cfg::kSfbAtoms == 2u) {
          tma_2cta(ssf + 2u * kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba1), fb);
        }
        if (do_pdl) pdl_wait();
        tma_2cta(sa, &tma_a, kc, a_row, fb);
        tma_2cta(ssf, &tma_sfa, sc, static_cast<int32_t>(m_atom), fb);
      };

      load_st(0u, 0u, true);
      const uint32_t pre_end = min_u32(kStages, k_tiles);
      for (uint32_t kt = 1u; kt < pre_end; ++kt) load_st(kt, kt, false);
      uint32_t st = 0u;
      uint32_t ep = 0u;
      for (uint32_t kt = kStages; kt < k_tiles; ++kt) {
        mbar_wait_sleep_cta(&empty_mbar[st], ep);
        load_st(st, kt, false);
        if (++st == kStages) {
          st = 0u;
          ep ^= 1u;
        }
      }
      pdl_launch_dependents();
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      const uint32_t tb = *tmem_base_smem;
      const uint32_t alo = make_desc_lo(to_shared(ab_base));
      const uint32_t blo = make_desc_lo(to_shared(ab_base) + Cfg::kABytes);
      const uint32_t sflo = make_desc_lo(to_shared(sf_base));
      constexpr uint32_t kAbStep = Cfg::kABStride >> 4;
      constexpr uint32_t kSfStep = Cfg::kSfStride >> 4;
      constexpr uint32_t kId0 = make_mxfp8_idesc_const(256u, kBN, 0u);
      constexpr uint32_t kId1 = make_mxfp8_idesc_const(256u, kBN, 1u);
      constexpr uint32_t kId2 = make_mxfp8_idesc_const(256u, kBN, 2u);
      constexpr uint32_t kId3 = make_mxfp8_idesc_const(256u, kBN, 3u);

      auto run_stage = [&](uint32_t s, uint32_t fp, bool first) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t sft = tb + kBN + s * Cfg::kSfCols;
        const uint32_t sl = sflo + s * kSfStep;
        tc_cp_sf_2cta(sft, pack_sf_desc(sl));
        tc_cp_sf_2cta(sft + 4u, pack_sf_desc(sl + 32u));
        if constexpr (Cfg::kSfbAtoms == 2u) tc_cp_sf_2cta(sft + 8u, pack_sf_desc(sl + 64u));
        const uint32_t da = alo + s * kAbStep;
        const uint32_t db = blo + s * kAbStep;
        tc_mma_mxfp8_2cta<kId0>(tb, pack_sw128_desc(da + 0u), pack_sw128_desc(db + 0u), sft, sft + 4u, first ? 0u : 1u);
        tc_mma_mxfp8_2cta_acc1<kId1>(tb, pack_sw128_desc(da + 2u), pack_sw128_desc(db + 2u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId2>(tb, pack_sw128_desc(da + 4u), pack_sw128_desc(db + 4u), sft, sft + 4u);
        tc_mma_mxfp8_2cta_acc1<kId3>(tb, pack_sw128_desc(da + 6u), pack_sw128_desc(db + 6u), sft, sft + 4u);
        tc_commit_2cta(&empty_mbar[s]);
      };

      uint32_t fp = 0u;
      uint32_t kt = 0u;
#pragma unroll 1
      for (; kt + kStages <= k_tiles; kt += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) run_stage(s, fp, (kt == 0u && s == 0u));
        fp ^= 1u;
      }
      for (uint32_t s = 0u; kt < k_tiles; ++s, ++kt) run_stage(s, fp, kt == 0u);
      tc_commit_2cta(t_full_mbar);
    }
  } else {
    const uint32_t tb = *tmem_base_smem;
    if constexpr (kHasRes) pdl_wait();
    const uint32_t gm_row0 = (m_cl * 2u + rank) * 128u + wid * 32u;
    const uint32_t n_base = n_tile * kBN;
    const bool vec32_ok =
        ((reinterpret_cast<uintptr_t>(p.out) & 31u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 15) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 31u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 15) == 0))));
    const bool vec16_ok = !vec32_ok &&
        ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 15u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
    if constexpr (!kHasRes) {
      uint4* const s_warp = reinterpret_cast<uint4*>(smem_raw) + wid * 256u;
      epilogue_drain_64col_tile<kBN>(
          tb, s_warp, p, gm_row0, n_base, lane, vec32_ok, vec16_ok, t_full_mbar, 0u);
    } else {
      uint4* const s_warp = reinterpret_cast<uint4*>(smem_raw) + wid * 128u;
      epilogue_drain_32col_tile<kBN, true, false>(
          tb, s_warp, p, gm_row0, n_base, lane, false, vec32_ok, vec16_ok, 0u, 0u, t_full_mbar, 0u);
    }
  }
  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<Cfg::kTmemCols>(*tmem_base_smem);
#else
  (void)tma_a; (void)tma_b; (void)tma_sfa; (void)tma_sfb; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Kernel Family 2B: Unified Persistent / Blackwell-CLC 2-SM `256_M x kBN`
//   - Zero-overlap double-buffered TMEM (`kBN in {128, 192, 224}`, 2*kBN <= 448 + >=5 SF slots)
//     and 32-col overlapped 2-stage TMEM (`kBN = 256`, Acc0=[0..255], Acc1=[224..479], SF=[480..503])
//     for massive power-capped Prefill where zero N-padding + zero SF-shift maximizes clocks!
//   - 1-arrival SF-shift warp for `192/224`, double-buffered `128x32 SWIZZLE_64B` TMA Store
//     (`kHasRes == false`), pre-MMA 32-col pipelined residual prefetch (`kHasRes == true`),
//     adaptive L2 pinning + serpentine snake, and race-free Blackwell CLC dynamic scheduling.
// ---------------------------------------------------------------------------

template <uint32_t kBN, uint32_t kStages>
struct Large2CtaCfg {
  static_assert(kBN == 128u || kBN == 192u || kBN == 224u || kBN == 256u);
  static constexpr bool kShiftSf = (kBN == 192u || kBN == 224u);
  static constexpr bool kOverlap = (kBN == 256u);
  static constexpr uint32_t kCtaB = kBN / 2u;
  static constexpr uint32_t kABytes = 128u * kBK;
  static constexpr uint32_t kBBytes = kCtaB * kBK;
  static constexpr uint32_t kABStride = kABytes + kBBytes;
  static constexpr uint32_t kSfbLoadAtoms = kShiftSf ? 3u : (kBN / 128u);
  static constexpr uint32_t kSfbUseAtoms = (kBN == 128u) ? 1u : 2u;
  static constexpr uint32_t kSfStride = (1u + kSfbLoadAtoms) * kAtomBytes;
  static constexpr uint32_t kTxMain = kABStride + (kShiftSf ? kAtomBytes : kSfStride);

  static constexpr uint32_t kAccOff1 = kOverlap ? 224u : kBN;
  static constexpr uint32_t kSfTmemBase = kOverlap ? 480u : (2u * kBN);
  static constexpr uint32_t kSfCols = (1u + kSfbUseAtoms) * 4u;  // 8 or 12
  static constexpr uint32_t kSfSlots = (512u - kSfTmemBase) / kSfCols;  // 32 / 10 / 5 / 2
  static constexpr uint32_t kTmemCols = 512u;
  static_assert((kABStride % 1024u) == 0u && (kSfStride % 512u) == 0u);
  static_assert(kSfSlots >= 2u && kSfTmemBase + kSfSlots * kSfCols <= kTmemCols);

  static constexpr size_t kAbOff = 0u;
  static constexpr size_t kSfOff = size_t(kStages) * size_t(kABStride);
  static constexpr size_t kMbarOff = kSfOff + size_t(kStages) * size_t(kSfStride);
  static constexpr size_t kClcResOff = kMbarOff + 384u;
  static constexpr size_t kEpiOff = kMbarOff + 512u;  // exact multiple of 512B (SWIZZLE_64B!)
  static constexpr size_t kEpiBytes = 16384u;         // 2 x 8 KiB TMA store OR 4 x 4 KiB per-warp
  static constexpr size_t kSmemBytes = kEpiOff + kEpiBytes;
  static_assert((kEpiOff % 512u) == 0u);
  static_assert(kSmemBytes <= kSmemBudget, "Large2Cta SMEM exceeds Blackwell 227 KiB budget");
};

template <uint32_t kBN, uint32_t kStages, bool kHasRes, bool kUseClc>
__global__ __launch_bounds__((kBN == 192u || kBN == 224u) ? 224 : 192, 1)
void mxfp8_large_2cta_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_d,
    Mxfp8GemmParams p) {
#if LAOYAO_MXFP8_SM100_ARCH
  using Cfg = Large2CtaCfg<kBN, kStages>;
  constexpr bool kShiftSf = Cfg::kShiftSf;
  constexpr bool kOverlap = Cfg::kOverlap;
  constexpr uint32_t kWarpConsumers = kShiftSf ? 7u : 6u;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* ab_base = smem_raw + Cfg::kAbOff;
  uint8_t* sf_base = smem_raw + Cfg::kSfOff;
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kMbarOff);
  uint64_t* sfb_in_mbar = full_mbar + kStages;
  uint64_t* empty_mbar = sfb_in_mbar + kStages;
  uint64_t* t_full_mbar = empty_mbar + kStages;
  uint64_t* t_empty_mbar = t_full_mbar + 2u;
  uint64_t* t_ovl_mbar = t_empty_mbar + 2u;
  uint64_t* clc_full_mbar = t_ovl_mbar + 2u;
  uint64_t* clc_empty_mbar = clc_full_mbar + 2u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(clc_empty_mbar + 2u);
  uint4* clc_res = reinterpret_cast<uint4*>(smem_raw + Cfg::kClcResOff);
  uint4* s_epi = reinterpret_cast<uint4*>(smem_raw + Cfg::kEpiOff);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t gm = p.grid_m >> 1;
  const uint32_t gn = p.n_tiles;
  const uint32_t total_tiles = p.total_tiles;
  const uint32_t num_cl = gridDim.x >> 1;
  const uint32_t k_tiles = p.k_tiles;

  if (wid == 0u) {
    tmem_alloc_2cta<Cfg::kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  } else if (wid == 1u && lane < kStages) {
    mbar_init(&full_mbar[lane], kShiftSf ? 3u : 1u);
    mbar_init(&sfb_in_mbar[lane], 1u);
    mbar_init(&empty_mbar[lane], 1u);
    if (lane < 2u) {
      mbar_init(&t_full_mbar[lane], 1u);
      mbar_init(&t_empty_mbar[lane], 8u);  // 1 elected thread per epi warp x 2 CTAs
      mbar_init(&t_ovl_mbar[lane], 8u);
      if constexpr (kUseClc) {
        mbar_init(&clc_full_mbar[lane], 1u);
        // Rank 0 waits on local warps + 1 cluster release from Rank 1 after Rank 1 arms expect_tx!
        mbar_init(&clc_empty_mbar[lane], (rank == 0u) ? (kWarpConsumers + 1u) : kWarpConsumers);
      }
    }
    fence_barrier_init();
    if constexpr (kUseClc) {
      if (lane < 2u) mbar_expect_tx_cta(&clc_full_mbar[lane], 16u);
    }
  } else if (wid == 2u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
    if constexpr (!kHasRes) {
      if (p.use_tma_store != 0u) prefetch_tensormap(&tma_d);
    }
  }
  cluster_sync();

  auto decode_tile = [&](uint32_t tile_id, uint32_t& m_cl, uint32_t& n_tile) {
    const uint32_t gsz_cfg = p.group_sz;
    if (p.swiz_n != 0u) {
      const uint32_t tpg = gsz_cfg * gm;
      const uint32_t grp = tile_id / tpg;
      const uint32_t rem = tile_id - grp * tpg;
      const uint32_t n0 = grp * gsz_cfg;
      const uint32_t gsz = min_u32(gsz_cfg, gn - n0);
      const uint32_t m_raw = rem / gsz;
      const uint32_t n_off = rem - m_raw * gsz;
      m_cl = (grp & 1u) ? (gm - 1u - m_raw) : m_raw;
      n_tile = n0 + n_off;
    } else {
      const uint32_t tpg = gsz_cfg * gn;
      const uint32_t grp = tile_id / tpg;
      const uint32_t rem = tile_id - grp * tpg;
      const uint32_t m0 = grp * gsz_cfg;
      const uint32_t gsz = min_u32(gsz_cfg, gm - m0);
      const uint32_t n_raw = rem / gsz;
      const uint32_t m_off = rem - n_raw * gsz;
      n_tile = (grp & 1u) ? (gn - 1u - n_raw) : n_raw;
      m_cl = m0 + m_off;
    }
  };

  uint32_t cur_tile = blockIdx.x >> 1;
  uint32_t clc_slot = 0u;
  uint32_t clc_ph = 0u;
  const uint32_t ce0 = kUseClc ? mapa_rank0(clc_empty_mbar) : 0u;

  auto clc_arrive_one = [&](uint32_t slot) {
    mbar_arrive_cta(&clc_empty_mbar[slot]);
  };

  auto next_tile_one = [&](uint32_t& tile) -> bool {
    if constexpr (!kUseClc) {
      tile += num_cl;
      return tile < total_tiles;
    } else {
      mbar_wait_sleep_cta(&clc_full_mbar[clc_slot], clc_ph);
      const uint4 r = clc_res[clc_slot];
      clc_arrive_one(clc_slot);
      clc_slot ^= 1u;
      if (clc_slot == 0u) clc_ph ^= 1u;
      uint32_t bx = 0u;
      if (!clc_query_cancel(r, bx)) return false;
      tile = bx >> 1;
      return tile < total_tiles;
    }
  };

  auto next_tile_warp = [&](uint32_t& tile) -> bool {
    if constexpr (!kUseClc) {
      tile += num_cl;
      return tile < total_tiles;
    } else {
      mbar_wait_sleep_cta(&clc_full_mbar[clc_slot], clc_ph);
      const uint4 r = clc_res[clc_slot];
      __syncwarp();
      if (elect_one()) clc_arrive_one(clc_slot);
      clc_slot ^= 1u;
      if (clc_slot == 0u) clc_ph ^= 1u;
      uint32_t bx = 0u;
      if (!clc_query_cancel(r, bx)) return false;
      tile = bx >> 1;
      return tile < total_tiles;
    }
  };

  if (wid == 4u) {
    if (elect_one()) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      const uint32_t max_ba = div_ceil_u32(p.N, 128u);
      uint32_t st = 0u;
      uint32_t ep = 1u;
      uint32_t clc_step = 0u;
      bool first_ever = true;
      uint32_t tile = cur_tile;

      if (tile < total_tiles) {
        if constexpr (kUseClc) {
          if (rank == 0u) clc_try_cancel(&clc_res[0], &clc_full_mbar[0]);
          clc_step = 1u;
        }
        do {
          uint32_t m_cl = 0u;
          uint32_t n_tile = 0u;
          decode_tile(tile, m_cl, n_tile);
          const uint32_t m_atom = m_cl * 2u + rank;
          const int32_t a_row = static_cast<int32_t>(m_atom * 128u);
          const uint32_t n0 = n_tile * kBN;
          const int32_t b_row = static_cast<int32_t>(n0 + rank * Cfg::kCtaB);
          const uint32_t ba0 = min_u32(n0 >> 7, max_ba - 1u);
          const uint32_t ba1 = min_u32(ba0 + 1u, max_ba - 1u);
          const uint32_t ba2 = min_u32(ba0 + 2u, max_ba - 1u);

          for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            if (!first_ever) {
              mbar_wait_sleep_cta(&empty_mbar[st], ep);
            } else if (kt >= kStages) {
              first_ever = false;
              mbar_wait_sleep_cta(&empty_mbar[st], ep);
            }
            uint8_t* const sa = ab_base + st * Cfg::kABStride;
            uint8_t* const ssf = sf_base + st * Cfg::kSfStride;
            const uint32_t fb = f0 + st * 8u;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            const int32_t sc = static_cast<int32_t>(kt * 64u);
            if (rank == 0u) mbar_expect_tx_cta(&full_mbar[st], 2u * Cfg::kTxMain);
            tma_2cta(sa + Cfg::kABytes, &tma_b, kc, b_row, fb);
            if constexpr (kShiftSf) {
              mbar_expect_tx_cta(&sfb_in_mbar[st], 3u * kAtomBytes);
              tma_1cta(ssf + kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba0), &sfb_in_mbar[st]);
              tma_1cta(ssf + 2u * kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba1), &sfb_in_mbar[st]);
              tma_1cta(ssf + 3u * kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba2), &sfb_in_mbar[st]);
            } else {
              tma_2cta(ssf + kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba0), fb);
              if constexpr (Cfg::kSfbUseAtoms == 2u) {
                tma_2cta(ssf + 2u * kAtomBytes, &tma_sfb, sc, static_cast<int32_t>(ba1), fb);
              }
            }
            if (first_ever && kt == 0u) pdl_wait();
            tma_2cta(sa, &tma_a, kc, a_row, fb);
            tma_2cta(ssf, &tma_sfa, sc, static_cast<int32_t>(m_atom), fb);
            if (++st == kStages) {
              st = 0u;
              ep ^= 1u;
              first_ever = false;
            }
          }
          if (!next_tile_one(tile)) break;
          if constexpr (kUseClc) {
            const uint32_t slot = clc_step & 1u;
            if (clc_step >= 2u) {
              const uint32_t ep_clc = ((clc_step >> 1) ^ 1u) & 1u;
              if (rank == 0u) {
                mbar_wait_sleep_cluster(&clc_empty_mbar[slot], ep_clc);
                mbar_expect_tx_cta(&clc_full_mbar[slot], 16u);
                clc_try_cancel(&clc_res[slot], &clc_full_mbar[slot]);
              } else {
                mbar_wait_sleep_cta(&clc_empty_mbar[slot], ep_clc);
                mbar_expect_tx_cta(&clc_full_mbar[slot], 16u);
                mbar_arrive_cluster_rel(ce0 + slot * 8u);
              }
            } else {
              if (rank == 0u) clc_try_cancel(&clc_res[slot], &clc_full_mbar[slot]);
            }
            ++clc_step;
          }
        } while (true);
      } else {
        pdl_wait();
      }
      pdl_launch_dependents();
    }
  } else if (wid == 6u) {
    if constexpr (kShiftSf) {
      const uint32_t f0 = mapa_rank0(full_mbar);
      uint32_t st = 0u;
      uint32_t fp = 0u;
      uint32_t tile = cur_tile;
      if (tile < total_tiles) {
        do {
          uint32_t m_cl = 0u;
          uint32_t n_tile = 0u;
          decode_tile(tile, m_cl, n_tile);
          const uint32_t sh = ((n_tile * kBN) >> 5) & 3u;
          for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            mbar_wait_sleep_cta(&sfb_in_mbar[st], fp);
            if (sh != 0u) {
              uint4* const p0 = reinterpret_cast<uint4*>(sf_base + st * Cfg::kSfStride + kAtomBytes);
              uint4* const p1 = p0 + 32u;
              uint4* const p2 = p1 + 32u;
              const uint4 v0 = p0[lane];
              const uint4 v1 = p1[lane];
              const uint4 v2 = p2[lane];
              uint4 o0, o1;
              if (sh == 1u) {
                o0 = {v0.y, v0.z, v0.w, v1.x};
                o1 = {v1.y, v1.z, v1.w, v2.x};
              } else if (sh == 2u) {
                o0 = {v0.z, v0.w, v1.x, v1.y};
                o1 = {v1.z, v1.w, v2.x, v2.y};
              } else {
                o0 = {v0.w, v1.x, v1.y, v1.z};
                o1 = {v1.w, v2.x, v2.y, v2.z};
              }
              p0[lane] = o0;
              p1[lane] = o1;
              fence_proxy_async_shared_cta();
            }
            __syncwarp();
            if (elect_one()) mbar_arrive_cluster(f0 + st * 8u);
            if (++st == kStages) {
              st = 0u;
              fp ^= 1u;
            }
          }
        } while (next_tile_warp(tile));
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      const uint32_t tb = *tmem_base_smem;
      const uint32_t alo = make_desc_lo(to_shared(ab_base));
      const uint32_t blo = make_desc_lo(to_shared(ab_base) + Cfg::kABytes);
      const uint32_t sflo = make_desc_lo(to_shared(sf_base));
      constexpr uint32_t kAbStep = Cfg::kABStride >> 4;
      constexpr uint32_t kSfStep = Cfg::kSfStride >> 4;
      constexpr uint32_t kId0 = make_mxfp8_idesc_const(256u, kBN, 0u);
      constexpr uint32_t kId1 = make_mxfp8_idesc_const(256u, kBN, 1u);
      constexpr uint32_t kId2 = make_mxfp8_idesc_const(256u, kBN, 2u);
      constexpr uint32_t kId3 = make_mxfp8_idesc_const(256u, kBN, 3u);

      uint32_t st = 0u;
      uint32_t fp = 0u;
      uint32_t sf_idx = 0u;
      uint32_t acc_st = 0u;
      uint32_t acc_ep = 1u;
      uint32_t iter = 0u;
      uint32_t tile = cur_tile;

      if (tile < total_tiles) {
        do {
          if (rank == 0u) {
            mbar_wait_sleep_cta(&t_empty_mbar[acc_st], acc_ep);
            if constexpr (kOverlap) {
              if (iter > 0u) {
                const uint32_t prev_st = acc_st ^ 1u;
                const uint32_t prev_ph = ((iter - 1u) >> 1) & 1u;
                mbar_wait_sleep_cta(&t_ovl_mbar[prev_st], prev_ph);
              }
            }
            tc_fence_after();
            const uint32_t td = tb + (acc_st != 0u ? Cfg::kAccOff1 : 0u);

            auto run_stage = [&](uint32_t s, uint32_t p_cur, bool first) {
              mbar_wait_sleep_cta(&full_mbar[s], p_cur);
              // Monotonic SF TMEM slot guarantees full distance-kSfSlots reuse (zero s=5->s=0 collision!).
              const uint32_t sft = tb + Cfg::kSfTmemBase + sf_idx * Cfg::kSfCols;
              if (++sf_idx == Cfg::kSfSlots) sf_idx = 0u;
              const uint32_t sl = sflo + s * kSfStep;
              tc_cp_sf_2cta(sft, pack_sf_desc(sl));
              tc_cp_sf_2cta(sft + 4u, pack_sf_desc(sl + 32u));
              if constexpr (Cfg::kSfbUseAtoms == 2u) tc_cp_sf_2cta(sft + 8u, pack_sf_desc(sl + 64u));
              const uint32_t da = alo + s * kAbStep;
              const uint32_t db = blo + s * kAbStep;
              tc_mma_mxfp8_2cta<kId0>(td, pack_sw128_desc(da + 0u), pack_sw128_desc(db + 0u), sft, sft + 4u, first ? 0u : 1u);
              tc_mma_mxfp8_2cta_acc1<kId1>(td, pack_sw128_desc(da + 2u), pack_sw128_desc(db + 2u), sft, sft + 4u);
              tc_mma_mxfp8_2cta_acc1<kId2>(td, pack_sw128_desc(da + 4u), pack_sw128_desc(db + 4u), sft, sft + 4u);
              tc_mma_mxfp8_2cta_acc1<kId3>(td, pack_sw128_desc(da + 6u), pack_sw128_desc(db + 6u), sft, sft + 4u);
              tc_commit_2cta(&empty_mbar[s]);
            };

            run_stage(st, fp, true);
            if (++st == kStages) { st = 0u; fp ^= 1u; }
            uint32_t kt = 1u;
            while (kt < k_tiles && st != 0u) {
              run_stage(st, fp, false);
              if (++st == kStages) { st = 0u; fp ^= 1u; }
              ++kt;
            }
#pragma unroll 1
            for (; kt + kStages <= k_tiles; kt += kStages) {
#pragma unroll
              for (uint32_t s = 0u; s < kStages; ++s) run_stage(s, fp, false);
              fp ^= 1u;
            }
            for (; kt < k_tiles; ++kt) {
              run_stage(st, fp, false);
              if (++st == kStages) { st = 0u; fp ^= 1u; }
            }
            tc_commit_2cta(&t_full_mbar[acc_st]);
            acc_st ^= 1u;
            if (acc_st == 0u) acc_ep ^= 1u;
            ++iter;
          }
        } while (next_tile_one(tile));
      }
    }
  } else {
    const uint32_t tb = *tmem_base_smem;
    const uint32_t te0 = mapa_rank0(t_empty_mbar);
    const uint32_t to0 = mapa_rank0(t_ovl_mbar);
    if constexpr (kHasRes) pdl_wait();

    const bool vec32_ok =
        ((reinterpret_cast<uintptr_t>(p.out) & 31u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 15) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 31u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 15) == 0))));
    const bool vec16_ok = !vec32_ok &&
        ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) && (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (!kHasRes || (((reinterpret_cast<uintptr_t>(p.residual) & 15u) == 0u) &&
                      (p.M <= 1u || ((p.res_row_stride & 7) == 0))));

    const uint32_t sw = (lane >> 1) & 3u;
    constexpr uint32_t kChunks = kBN / 32u;
    uint32_t acc_st = 0u;
    uint32_t acc_fp = 0u;
    uint32_t buf_idx = 0u;
    uint32_t tile = cur_tile;

    if (tile < total_tiles) {
      do {
        uint32_t m_cl = 0u;
        uint32_t n_tile = 0u;
        decode_tile(tile, m_cl, n_tile);
        const uint32_t m_row_cta = (m_cl * 2u + rank) * 128u;
        const uint32_t gm_row0 = m_row_cta + wid * 32u;
        const uint32_t n_base = n_tile * kBN;
        const uint32_t td = tb + (acc_st != 0u ? Cfg::kAccOff1 : 0u);
        const bool rev = kOverlap && (acc_st == 0u);

        if constexpr (!kHasRes) {
          if (p.use_tma_store != 0u) {
            mbar_wait_sleep_cta(&t_full_mbar[acc_st], acc_fp);
            tc_fence_after();
            const uint32_t valid_chunks =
                (m_row_cta < p.M && n_base < p.N)
                    ? min_u32(kChunks, div_ceil_u32(p.N - n_base, 32u))
                    : 0u;
            if (valid_chunks == 0u) {
              if constexpr (kOverlap) {
                tc_fence_before();
                __syncwarp();
                if (elect_one()) mbar_arrive_cluster(to0 + acc_st * 8u);
              }
              tc_fence_before();
              __syncwarp();
              if (elect_one()) mbar_arrive_cluster(te0 + acc_st * 8u);
            } else {
              // When rev && valid_chunks < kChunks, overlap chunk c=7 is OOB -> release t_ovl now!
              if constexpr (kOverlap) {
                if (rev && valid_chunks < kChunks) {
                  tc_fence_before();
                  __syncwarp();
                  if (elect_one()) mbar_arrive_cluster(to0 + acc_st * 8u);
                }
              }
              for (uint32_t s = 0u; s < valid_chunks; ++s) {
                const uint32_t c = rev ? (valid_chunks - 1u - s) : s;
                float r[32];
                tc_ld_32x32b_x32(td + c * 32u, r);
                if constexpr (kOverlap) {
                  if (s == 0u && (!rev || valid_chunks == kChunks)) {
                    tc_fence_before();
                    __syncwarp();
                    if (elect_one()) mbar_arrive_cluster(to0 + acc_st * 8u);
                  }
                }
                if (s == valid_chunks - 1u) {
                  tc_fence_before();
                  __syncwarp();
                  if (elect_one()) mbar_arrive_cluster(te0 + acc_st * 8u);
                }
                if (wid == 0u && elect_one()) tma_store_wait_read<1u>();
                bar_sync_epilogue();
                uint4* const s_b = s_epi + buf_idx * 512u;
                uint4* const s_w = s_b + wid * 128u;
                s_w[lane * 4u + (0u ^ sw)] = pack_8f32_to_bf16_u4(&r[0]);
                s_w[lane * 4u + (1u ^ sw)] = pack_8f32_to_bf16_u4(&r[8]);
                s_w[lane * 4u + (2u ^ sw)] = pack_8f32_to_bf16_u4(&r[16]);
                s_w[lane * 4u + (3u ^ sw)] = pack_8f32_to_bf16_u4(&r[24]);
                fence_proxy_async_shared_cta();
                bar_sync_epilogue();
                if (wid == 0u && elect_one()) {
                  if (p.evict_out != 0u) {
                    tma_store_2d_evict_first(&tma_d, static_cast<int32_t>(n_base + c * 32u),
                                             static_cast<int32_t>(m_row_cta), s_b);
                  } else {
                    tma_store_2d(&tma_d, static_cast<int32_t>(n_base + c * 32u),
                                 static_cast<int32_t>(m_row_cta), s_b);
                  }
                  tma_store_commit();
                }
                buf_idx ^= 1u;
              }
            }
          } else {
            uint4* const s_w = s_epi + wid * 128u;
            epilogue_drain_32col_tile<kBN, false, kOverlap>(
                td, s_w, p, gm_row0, n_base, lane, rev, vec32_ok, vec16_ok,
                to0 + acc_st * 8u, te0 + acc_st * 8u, &t_full_mbar[acc_st], acc_fp);
          }
        } else {
          uint4* const s_w = s_epi + wid * 128u;
          epilogue_drain_32col_tile<kBN, true, kOverlap>(
              td, s_w, p, gm_row0, n_base, lane, rev, vec32_ok, vec16_ok,
              to0 + acc_st * 8u, te0 + acc_st * 8u, &t_full_mbar[acc_st], acc_fp);
        }

        acc_st ^= 1u;
        if (acc_st == 0u) acc_fp ^= 1u;
      } while (next_tile_warp(tile));
    }
    if constexpr (!kHasRes) {
      if (p.use_tma_store != 0u && wid == 0u && elect_one()) tma_store_wait_read<0u>();
    }
  }
  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<Cfg::kTmemCols>(*tmem_base_smem);
#else
  (void)tma_a; (void)tma_b; (void)tma_sfa; (void)tma_sfb; (void)tma_d; (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Host Helpers, 8-Entry Thread-Local TMA Cache & Pure Geometric Dispatch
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

inline CUtensorMap make_fp8_tma_2d_cached(
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, uint32_t box_rows) {
  struct Entry {
    const void* ptr = nullptr;
    uint32_t cols_k = 0u;
    uint32_t rows = 0u;
    uint32_t box_rows = 0u;
    CUtensorMap tm{};
  };
  constexpr uint32_t kCacheSize = 8u;
  thread_local Entry cache[kCacheSize];
  thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCacheSize; ++i) {
    if (cache[i].ptr == gmem_ptr && cache[i].cols_k == cols_k &&
        cache[i].rows == rows && cache[i].box_rows == box_rows) {
      return cache[i].tm;
    }
  }
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(cols_k)};
  const cuuint32_t box[2] = {kBK, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  cache[next_slot] = {gmem_ptr, cols_k, rows, box_rows, tm};
  next_slot = (next_slot + 1u) & (kCacheSize - 1u);
  return tm;
}

inline CUtensorMap make_sf_tma_2d_cached(
    const void* gmem_ptr, uint32_t k_atoms, uint32_t r_atoms) {
  struct Entry {
    const void* ptr = nullptr;
    uint32_t k_atoms = 0u;
    uint32_t r_atoms = 0u;
    CUtensorMap tm{};
  };
  constexpr uint32_t kCacheSize = 8u;
  thread_local Entry cache[kCacheSize];
  thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCacheSize; ++i) {
    if (cache[i].ptr == gmem_ptr && cache[i].k_atoms == k_atoms && cache[i].r_atoms == r_atoms) {
      return cache[i].tm;
    }
  }
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {
      static_cast<cuuint64_t>(k_atoms) * 64ull,
      static_cast<cuuint64_t>(r_atoms),
  };
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(k_atoms) * kAtomBytes};
  const cuuint32_t box[2] = {64u, 1u};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  cache[next_slot] = {gmem_ptr, k_atoms, r_atoms, tm};
  next_slot = (next_slot + 1u) & (kCacheSize - 1u);
  return tm;
}

inline CUtensorMap make_bf16_tma_store_2d_cached(
    void* gmem_ptr, uint32_t cols_n, uint32_t rows_m, int64_t row_stride_elems) {
  struct Entry {
    void* ptr = nullptr;
    uint32_t cols_n = 0u;
    uint32_t rows_m = 0u;
    int64_t row_stride_elems = 0;
    CUtensorMap tm{};
  };
  constexpr uint32_t kCacheSize = 8u;
  thread_local Entry cache[kCacheSize];
  thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCacheSize; ++i) {
    if (cache[i].ptr == gmem_ptr && cache[i].cols_n == cols_n &&
        cache[i].rows_m == rows_m && cache[i].row_stride_elems == row_stride_elems) {
      return cache[i].tm;
    }
  }
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_n), static_cast<cuuint64_t>(rows_m)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(row_stride_elems) * 2ull};
  const cuuint32_t box[2] = {32u, 128u};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, gmem_ptr, gdims, gstrides, box, estrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  cache[next_slot] = {gmem_ptr, cols_n, rows_m, row_stride_elems, tm};
  next_slot = (next_slot + 1u) & (kCacheSize - 1u);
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

template <uint32_t kBit, typename KernelFn>
inline void ensure_dynamic_smem(int dev_id, KernelFn kernel_fn, size_t smem_bytes) {
  static_assert(kBit < 64u, "ensure_dynamic_smem bit index out of range");
  if (smem_bytes <= 48u * 1024u) return;
  const uint64_t bit = 1ull << kBit;
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    if ((g_smem_configured_mask[dev_id].load(std::memory_order_acquire) & bit) != 0ull) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    g_smem_configured_mask[dev_id].fetch_or(bit, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
}

enum class MediumRoute : uint8_t {
  kSwapped1Sm,     // 1-SM Swapped-AB (with optional geometric Split-K)
  kTwoCta64N,      // 1-wave 2-SM 256_M x 64_N (10-stage, zero Split-K)
  kOneWave128N,    // 1-wave 2-SM 256_M x 128_N (9-stage, zero Split-K)
  kOneWave256N,    // 1-wave 2-SM 256_M x 256_N (6-stage, zero Split-K)
  kSwapped2Cta192, // 1-wave 2-SM Swapped-AB 256_N x 192_M (7-stage, reads B once)
  kSwapped2Cta288, // 1-wave 2-SM Swapped-AB 256_N x (128+160)_M (6-stage, reads B once)
  kLargeFamily2,   // Persistent Family 2 (ultra-wide N > 256*max_cl)
};

struct MediumPlan {
  MediumRoute route;
  uint32_t m_tiles;  // 1 or 2 (128-aligned M-tiles for 1-SM Swapped)
  uint32_t split_k;  // 1..kMaxSplitK
  uint32_t tile_m;   // Effective max rows per M-tile (<= 256)
};

// Pure geometric plan for Small / Medium Decode (M <= 288); mirrored in mxfp8_gemm.py.
inline MediumPlan plan_medium(uint32_t M, uint32_t N, uint32_t k_tiles, uint32_t sm_count) {
  const uint32_t n_128 = div_ceil_u32(N, 128u);
  if (sm_count >= 2u && M > 128u) {
    const uint32_t max_cl = sm_count / 2u;
    const uint32_t m_cl = (M > 256u) ? 2u : 1u;
    const uint32_t n_64 = div_ceil_u32(N, 64u);
    const uint32_t n_256 = div_ceil_u32(N, 256u);

    // 1-wave 256_M x 64_N: doubles active clusters when 256x128 leaves >= 50% SMs idle.
    if (M <= 256u && N >= 64u && n_64 <= max_cl && 2u * n_128 <= max_cl && 2u * n_64 >= max_cl) {
      return {MediumRoute::kTwoCta64N, 1u, 1u, 128u};
    }
    // 1-wave 256_M x 128_N: saturates >= 50% SMs in 1 wave without Split-K.
    if (m_cl * n_128 <= max_cl && 2u * m_cl * n_128 >= max_cl) {
      return {MediumRoute::kOneWave128N, 1u, 1u, 128u};
    }
    // Wide-N (256x128 spills > 1 wave): choose 1-wave 2-SM route that reads B once or fits 1 wave.
    // For 256 < M <= 288 where 1-SM Swapped (m_tiles=2, tile_m=160) fits 1 wave (`2*n_128 <= sm_count`),
    // prefer zero-waste 1-SM Swapped over 44%-wasted 2-SM `m_cl=2`.
    if (m_cl * n_128 > max_cl) {
      if (M > 256u && 2u * n_128 <= sm_count) {
        // Fall through to 1-SM Swapped-AB (`m_tiles=2, tile_m=160, sk=1`, 0% wasted rows).
      } else if (n_256 <= max_cl) {
        if (M <= 192u) return {MediumRoute::kSwapped2Cta192, 1u, 1u, 192u};
        if (m_cl * n_256 <= max_cl) return {MediumRoute::kOneWave256N, 1u, 1u, 256u};
        return {MediumRoute::kSwapped2Cta288, 1u, 1u, 288u};
      } else {
        return {MediumRoute::kLargeFamily2, 1u, 1u, 128u};
      }
    }
  }

  uint32_t m_tiles = 1u;
  uint32_t tile_m = M;
  if (M > 256u) {
    if (2u * n_128 <= sm_count) {
      m_tiles = 2u;
      tile_m = 160u;
    } else {
      return {MediumRoute::kLargeFamily2, 1u, 1u, 128u};
    }
  }
  const uint32_t ctas_mn = n_128 * m_tiles;
  uint32_t sk = 1u;
  if (ctas_mn > 0u && ctas_mn < sm_count && k_tiles >= 8u) {
    const uint32_t by_sm = sm_count / ctas_mn;
    const uint32_t by_k = k_tiles / 4u;
    sk = min_u32(kMaxSplitK, min_u32(by_sm, by_k));
    if (sk == 2u && M > 16u && k_tiles < 48u) sk = 1u;
    if (sk < 1u) sk = 1u;
  }
  return {MediumRoute::kSwapped1Sm, m_tiles, sk, tile_m};
}

inline void launch_splitk_reduce(const Mxfp8GemmParams& p, uint32_t sm_count, cudaStream_t stream) {
  const uint64_t work_items = (uint64_t(p.M) * uint64_t(p.N)) >> 3;
  const uint32_t blocks = static_cast<uint32_t>(
      min_u32(static_cast<uint32_t>((work_items + 255ull) / 256ull), 4u * sm_count));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t rcfg{};
  rcfg.gridDim = dim3(blocks > 0u ? blocks : 1u, 1u, 1u);
  rcfg.blockDim = dim3(256u, 1u, 1u);
  rcfg.stream = stream;
  rcfg.attrs = &attr;
  rcfg.numAttrs = 1;
  switch (p.split_k) {
    case 2u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<2u>, p)); return;
    case 3u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<3u>, p)); return;
    case 4u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<4u>, p)); return;
    case 5u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<5u>, p)); return;
    case 6u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<6u>, p)); return;
    case 7u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<7u>, p)); return;
    case 8u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<8u>, p)); return;
    default: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, mxfp8_splitk_reduce_kernel<0u>, p)); return;
  }
}

template <uint32_t kM, uint32_t kStages, uint32_t kBitBase>
inline void launch_swapped_1cta(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  using Cfg = SwappedCfg<kM, kStages>;
  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_a = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, kM);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.n_tiles, p.split_k, p.m_tiles);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (p.split_k > 1u) {
    auto kfn = mxfp8_swapped_1cta_kernel<kM, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = mxfp8_swapped_1cta_kernel<kM, kStages, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a, p));
  }
}

template <uint32_t kM0, uint32_t kM1, uint32_t kStages, uint32_t kBitBase>
inline void launch_swapped_2cta(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    cudaStream_t stream) {
  using Cfg = Swapped2CtaCfg<kM0, kM1, kStages>;
  const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
  const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
  const uint32_t n_cl = div_ceil_u32(p.N, 256u);

  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_a0 = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, kM0 / 2u);
  const CUtensorMap tma_a1 =
      (kM1 > 0u) ? make_fp8_tma_2d_cached(a_ptr, p.K, p.M, kM1 / 2u) : tma_a0;
  const CUtensorMap tma_sfb = make_sf_tma_2d_cached(p.b_sf, p.k_tiles, b_r_atoms);
  const CUtensorMap tma_sfa = make_sf_tma_2d_cached(p.a_sf, p.k_tiles, a_r_atoms);

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n_cl * 2u, 1u, 1u);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (p.residual != nullptr) {
    auto kfn = mxfp8_swapped_2cta_kernel<kM0, kM1, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a0, tma_a1, tma_sfb, tma_sfa, p));
  } else {
    auto kfn = mxfp8_swapped_2cta_kernel<kM0, kM1, kStages, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a0, tma_a1, tma_sfb, tma_sfa, p));
  }
}

template <uint32_t kBitBase>
inline void launch_2cta_64n(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    cudaStream_t stream) {
  using Cfg = TwoCta64NCfg;
  const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
  const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
  const uint32_t m_cl = div_ceil_u32(a_r_atoms, 2u);
  const uint32_t n_64 = div_ceil_u32(p.N, 64u);
  p.evict_out = 0u;

  const CUtensorMap tma_a = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, 32u);
  const CUtensorMap tma_sfa = make_sf_tma_2d_cached(p.a_sf, p.k_tiles, a_r_atoms);
  const CUtensorMap tma_sfb = make_sf_tma_2d_cached(p.b_sf, p.k_tiles, b_r_atoms);

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(n_64 * 2u, m_cl, 1u);
  cfg.blockDim = dim3(224u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (p.residual != nullptr) {
    auto kfn = mxfp8_2cta_64n_kernel<true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  } else {
    auto kfn = mxfp8_2cta_64n_kernel<false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  }
}

template <uint32_t kBN, uint32_t kStages, uint32_t kBitBase>
inline void launch_1wave_2cta(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    cudaStream_t stream) {
  using Cfg = OneWave2CtaCfg<kBN, kStages>;
  const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
  const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
  const uint32_t m_cl = div_ceil_u32(a_r_atoms, 2u);
  const uint32_t gn = div_ceil_u32(p.N, kBN);
  p.n_tiles = gn;
  p.evict_out = (uint64_t(p.M) * uint64_t(p.N) * 2ull >= (32ull << 20)) ? 1u : 0u;

  const CUtensorMap tma_a = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, kBN / 2u);
  const CUtensorMap tma_sfa = make_sf_tma_2d_cached(p.a_sf, p.k_tiles, a_r_atoms);
  const CUtensorMap tma_sfb = make_sf_tma_2d_cached(p.b_sf, p.k_tiles, b_r_atoms);

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m_cl * gn * 2u, 1u, 1u);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (p.residual != nullptr) {
    auto kfn = mxfp8_1wave_2cta_kernel<kBN, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  } else {
    auto kfn = mxfp8_1wave_2cta_kernel<kBN, kStages, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  }
}

template <uint32_t kBitBase>
inline void launch_large_128n_1sm(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  using Cfg = Large128NCfg<1u, 6u>;
  const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
  const uint32_t b_r_atoms = p.n_tiles;
  p.grid_m = a_r_atoms;
  p.total_tiles = a_r_atoms * p.n_tiles;

  const uint32_t clusters = min_u32(p.total_tiles, sm_count > 0u ? sm_count : 1u);

  const CUtensorMap tma_a = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_sfa = make_sf_tma_2d_cached(p.a_sf, p.k_tiles, a_r_atoms);
  const CUtensorMap tma_sfb = make_sf_tma_2d_cached(p.b_sf, p.k_tiles, b_r_atoms);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(clusters, 1u, 1u);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (p.residual != nullptr) {
    auto kfn = mxfp8_large_128n_kernel<1u, 6u, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  } else {
    auto kfn = mxfp8_large_128n_kernel<1u, 6u, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, p));
  }
}

template <uint32_t kBN, uint32_t kStages, bool kAllowClc, uint32_t kBitBase>
inline void launch_large_2cta(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  using Cfg = Large2CtaCfg<kBN, kStages>;
  const uint32_t a_r_atoms = div_ceil_u32(p.M, 128u);
  const uint32_t b_r_atoms = div_ceil_u32(p.N, 128u);
  const uint32_t gm = div_ceil_u32(a_r_atoms, 2u);
  const uint32_t gn = div_ceil_u32(p.N, kBN);
  p.grid_m = gm * 2u;
  p.n_tiles = gn;
  p.total_tiles = gm * gn;

  // Adaptive L2 pinning + serpentine rasterization: pin the smaller operand in B300 L2 (<= 56 MiB).
  const uint64_t a_bytes = uint64_t(p.M) * uint64_t(p.K);
  const uint64_t b_bytes = uint64_t(p.N) * uint64_t(p.K);
  p.swiz_n = (b_bytes < a_bytes) ? 1u : 0u;
  const uint64_t small_bytes = (b_bytes < a_bytes) ? b_bytes : a_bytes;
  const uint32_t small_tiles = (p.swiz_n != 0u) ? gn : gm;
  uint32_t gsz = (small_bytes <= (56ull << 20)) ? small_tiles : 8u;
  if (gsz < 1u) gsz = 1u;
  p.group_sz = gsz;
  p.evict_out = (uint64_t(p.M) * uint64_t(p.N) * 2ull >= (32ull << 20)) ? 1u : 0u;

  const bool tma_d_ok = (p.residual == nullptr) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) &&
      ((p.out_row_stride & 7) == 0) &&
      (p.out_row_stride >= int64_t(p.N));
  p.use_tma_store = tma_d_ok ? 1u : 0u;

  uint32_t max_cl = sm_count / 2u;
  if (max_cl < 1u) max_cl = 1u;
  const uint32_t waves = div_ceil_u32(p.total_tiles, max_cl);
  const bool use_clc = kAllowClc && (waves >= 10u);
  const uint32_t grid_cl = use_clc ? p.total_tiles : min_u32(p.total_tiles, max_cl);

  const CUtensorMap tma_a = make_fp8_tma_2d_cached(a_ptr, p.K, p.M, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d_cached(b_ptr, p.K, p.N, kBN / 2u);
  const CUtensorMap tma_sfa = make_sf_tma_2d_cached(p.a_sf, p.k_tiles, a_r_atoms);
  const CUtensorMap tma_sfb = make_sf_tma_2d_cached(p.b_sf, p.k_tiles, b_r_atoms);
  const CUtensorMap tma_d =
      tma_d_ok ? make_bf16_tma_store_2d_cached(p.out, p.N, p.M, p.out_row_stride) : tma_a;

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_cl * 2u, 1u, 1u);
  cfg.blockDim = dim3(Cfg::kShiftSf ? 224u : 192u, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if constexpr (kAllowClc) {
    if (use_clc) {
      if (p.residual != nullptr) {
        auto kfn = mxfp8_large_2cta_kernel<kBN, kStages, true, true>;
        ensure_dynamic_smem<kBitBase + 3u>(dev_id, kfn, Cfg::kSmemBytes);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, tma_d, p));
      } else {
        auto kfn = mxfp8_large_2cta_kernel<kBN, kStages, false, true>;
        ensure_dynamic_smem<kBitBase + 2u>(dev_id, kfn, Cfg::kSmemBytes);
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, tma_d, p));
      }
      return;
    }
  }
  if (p.residual != nullptr) {
    auto kfn = mxfp8_large_2cta_kernel<kBN, kStages, true, false>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, tma_d, p));
  } else {
    auto kfn = mxfp8_large_2cta_kernel<kBN, kStages, false, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, Cfg::kSmemBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, tma_sfa, tma_sfb, tma_d, p));
  }
}

inline void dispatch_large_family2(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    Mxfp8GemmParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  const uint32_t m_tiles_1cta = div_ceil_u32(p.M, 128u);
  const bool use_2cta = (sm_count >= 2u) && (m_tiles_1cta >= 4u || (m_tiles_1cta % 2u == 0u));
  if (!use_2cta) {
    launch_large_128n_1sm<30u>(dev_id, a_ptr, b_ptr, p, sm_count, stream);
    return;
  }

  // Pure geometric tile cost model across kBN in {128, 192, 224, 256}:
  //   cost(bn) = ceil(m_cl * ceil(N / bn) / max_cl) * (bn + 40)
  // Balances wave quantization, A L2 reuse, per-tile epilogue/UTCCP amortization, and N-padding.
  const uint32_t m_cl = div_ceil_u32(m_tiles_1cta, 2u);
  const uint32_t max_cl = sm_count / 2u;
  constexpr uint32_t kCandidates[4] = {128u, 192u, 224u, 256u};
  constexpr uint32_t kOverhead = 40u;
  uint32_t best_bn = 128u;
  uint64_t best_cost = ~0ull;
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t bn = kCandidates[i];
    const uint32_t tiles = m_cl * div_ceil_u32(p.N, bn);
    const uint32_t waves = div_ceil_u32(tiles, max_cl);
    const uint64_t cost = uint64_t(waves) * uint64_t(bn + kOverhead);
    if (cost < best_cost) {
      best_cost = cost;
      best_bn = bn;
    }
  }

  const uint32_t total_tiles = m_cl * div_ceil_u32(p.N, best_bn);
  if (best_bn == 128u) {
    if (total_tiles <= max_cl) {
      launch_1wave_2cta<128u, 8u, 26u>(dev_id, a_ptr, b_ptr, p, stream);
    } else {
      launch_large_2cta<128u, 8u, false, 32u>(dev_id, a_ptr, b_ptr, p, sm_count, stream);
    }
  } else if (best_bn == 192u) {
    launch_large_2cta<192u, 7u, true, 34u>(dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else if (best_bn == 224u) {
    launch_large_2cta<224u, 6u, true, 38u>(dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else {
    if (total_tiles <= max_cl) {
      launch_1wave_2cta<256u, 6u, 28u>(dev_id, a_ptr, b_ptr, p, stream);
    } else {
      launch_large_2cta<256u, 6u, true, 42u>(dev_id, a_ptr, b_ptr, p, sm_count, stream);
    }
  }
}

// ---------------------------------------------------------------------------
// TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunMxfp8Gemm(
    tvm::ffi::TensorView a_q,
    tvm::ffi::TensorView a_sf,
    tvm::ffi::TensorView b_q,
    tvm::ffi::TensorView b_sf,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace,
    int32_t has_residual) {
  TVM_FFI_ICHECK_EQ(a_q.device().device_type, kDLCUDA);
  const int dev_id = a_q.device().device_id;
  TVM_FFI_ICHECK_EQ(a_sf.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(a_sf.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(b_q.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(b_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(b_sf.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(b_sf.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(workspace.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(workspace.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_u8(a_q) && is_u8(a_sf) && is_u8(b_q) && is_u8(b_sf));
  TVM_FFI_ICHECK(is_bf16(out) && is_u8(workspace));
  TVM_FFI_ICHECK(a_q.ndim() == 2 && a_q.IsContiguous());
  TVM_FFI_ICHECK(b_q.ndim() == 2 && b_q.IsContiguous());
  TVM_FFI_ICHECK(a_sf.ndim() == 1 && a_sf.IsContiguous());
  TVM_FFI_ICHECK(b_sf.ndim() == 1 && b_sf.IsContiguous());
  TVM_FFI_ICHECK(workspace.ndim() == 1 && workspace.IsContiguous());
  TVM_FFI_ICHECK(out.ndim() == 2 && out.stride(1) == 1);

  const int64_t M64 = a_q.size(0);
  const int64_t K64 = a_q.size(1);
  const int64_t N64 = b_q.size(0);

  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_LE(M64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK(K64 >= 32 && (K64 % 32) == 0 && K64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(N64 >= 16 && (N64 % 16) == 0 && N64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK_EQ(b_q.size(1), K64);
  TVM_FFI_ICHECK_EQ(out.size(0), M64);
  TVM_FFI_ICHECK_EQ(out.size(1), N64);
  TVM_FFI_ICHECK(M64 <= 1 || out.stride(0) >= N64);

  if (has_residual != 0) {
    TVM_FFI_ICHECK_EQ(residual.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(residual.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(residual) && residual.ndim() == 2);
    TVM_FFI_ICHECK_EQ(residual.size(0), M64);
    TVM_FFI_ICHECK_EQ(residual.size(1), N64);
    TVM_FFI_ICHECK_EQ(residual.stride(1), 1);
    TVM_FFI_ICHECK(M64 <= 1 || residual.stride(0) >= 0);
  }

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t K = static_cast<uint32_t>(K64);
  const uint32_t n_tiles = div_ceil_u32(N, 128u);
  const uint32_t k_tiles = div_ceil_u32(K, 128u);
  const int64_t expected_a_sf = int64_t(div_ceil_u32(M, 128u)) * int64_t(k_tiles) * kAtomBytes;
  const int64_t expected_b_sf = int64_t(n_tiles) * int64_t(k_tiles) * kAtomBytes;
  TVM_FFI_ICHECK_EQ(a_sf.size(0), expected_a_sf);
  TVM_FFI_ICHECK_EQ(b_sf.size(0), expected_b_sf);

  if (M == 0u) return;

  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a_q.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b_q.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a_sf.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b_sf.data_ptr()) & 15u) == 0u);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  Mxfp8GemmParams p{};
  p.a_sf = static_cast<const uint8_t*>(a_sf.data_ptr());
  p.b_sf = static_cast<const uint8_t*>(b_sf.data_ptr());
  p.residual =
      (has_residual != 0) ? static_cast<const __nv_bfloat16*>(residual.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.workspace = static_cast<float*>(workspace.data_ptr());
  p.res_row_stride = (has_residual != 0) ? residual.stride(0) : 0;
  p.out_row_stride = out.stride(0);
  p.M = M;
  p.N = N;
  p.K = K;
  p.n_tiles = n_tiles;
  p.k_tiles = k_tiles;
  p.m_tiles = 1u;
  p.split_k = 1u;

  // Family 1: Small / Medium Decode (M <= 288)
  if (M <= 288u) {
    const MediumPlan plan = plan_medium(M, N, k_tiles, sm_count);
    switch (plan.route) {
      case MediumRoute::kTwoCta64N:
        launch_2cta_64n<24u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, stream);
        return;
      case MediumRoute::kOneWave128N:
        launch_1wave_2cta<128u, 8u, 26u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, stream);
        return;
      case MediumRoute::kOneWave256N:
        launch_1wave_2cta<256u, 6u, 28u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, stream);
        return;
      case MediumRoute::kSwapped2Cta192:
        launch_swapped_2cta<192u, 0u, 7u, 20u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, stream);
        return;
      case MediumRoute::kSwapped2Cta288:
        launch_swapped_2cta<128u, 160u, 6u, 22u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, stream);
        return;
      case MediumRoute::kLargeFamily2:
        dispatch_large_family2(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
        return;
      case MediumRoute::kSwapped1Sm:
        break;
    }

    p.m_tiles = plan.m_tiles;
    p.split_k = plan.split_k;
    if (p.split_k > 1u) {
      const int64_t need_bytes = int64_t(p.split_k) * M64 * N64 * 4ll;
      TVM_FFI_ICHECK_GE(workspace.size(0), need_bytes);
      TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(workspace.data_ptr()) & 31u) == 0u);
    }
    const uint32_t tm = plan.tile_m;
    if (tm <= 8u) {
      launch_swapped_1cta<8u, 12u, 0u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 16u) {
      launch_swapped_1cta<16u, 11u, 2u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 32u) {
      launch_swapped_1cta<32u, 10u, 4u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 48u) {
      launch_swapped_1cta<48u, 9u, 6u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 64u) {
      launch_swapped_1cta<64u, 8u, 8u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 96u) {
      launch_swapped_1cta<96u, 7u, 10u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 128u) {
      launch_swapped_1cta<128u, 6u, 12u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 160u) {
      launch_swapped_1cta<160u, 5u, 14u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else if (tm <= 192u) {
      launch_swapped_1cta<192u, 5u, 16u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    } else {
      launch_swapped_1cta<256u, 4u, 18u>(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
    }
    return;
  }

  // Family 2: Medium / Large Decode & Prefill (M > 288)
  dispatch_large_family2(dev_id, a_q.data_ptr(), b_q.data_ptr(), p, sm_count, stream);
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMxfp8Gemm);
