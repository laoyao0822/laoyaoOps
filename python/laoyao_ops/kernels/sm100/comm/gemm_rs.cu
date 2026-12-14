// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused GEMM + ReduceScatter (`gemm_reduce_scatter`).
//
// Computes on rank r in {0..W-1} (W in {2, 4, 6, 8}):
//   out_r = bf16( sum_{src=0..W-1} bf16(a_src[r*P : (r+1)*P, :] @ b_src^T) )
// with FP32 accumulation in both `tcgen05` GEMM and cross-rank reduction, reusing the
// existing `LamportCommBuffer` (3 * stage_bytes data + 288 KiB flags + `epochs[7]` protocol)
// so it freely interleaves with `lamport_all_gather` and `lamport_reduce_scatter`
// (Direct & Large, Eager & CUDA Graphs) with zero new buffer class.
//
// Architecture (4 pure geometric persistent kernels, zero shape whitelists, coop=0, PDL=1):
//   1. Large / Prefill 2-SM (`cta_group::2`, 256_M x {256,128}_N x 64_K, kStages=5/6 <= 193 KiB):
//      Continuous zero-bubble chunk-pipelined GEMM across 128 SMs + 20 dedicated overlapped
//      reducer SMs (All-SM reduction on final chunk), coprime bijective peer rotation,
//      128B-swizzled bank-free double-buffered `s_epi`, 1D TMA Bulk Store 16 KiB NVLink P2P
//      pushes (`dst == rank` written directly to `out`), up to 4-slot chunk ring in stages 0+1,
//      single sys-fence + relaxed-sys flags per chunk, and software-pipelined 4x-unrolled
//      `ld.global.cg` FP32 reduction (`reduce_chunk_swiz128_pipe`).
//   2. Dual-Rank Direct 3-Stage Lamport (`P == 128` 2-SM 256x256 & `P == 64` 1-SM 128x256):
//      Packs adjacent destination rank pairs (2r, 2r+1) into single `tcgen05` tiles, streams
//      1D TMA Bulk Stores directly into lock-free 3-stage Lamport buffers with `-0.0 -> +0.0`
//      sanitization, and reduces via volatile polling with zero mid-kernel barriers.
//   3. Medium 1-SM (`cta_group::1`, 128_M x 128_N x 64_K, kStages=5 <= 193 KiB):
//      Covers general `64 < P < 256` or tight `stage_bytes` using 128B-swizzled 1D TMA P2P +
//      `reduce_chunk_swiz128_pipe`.
//   4. Small / Decode / Tiny-Buffer 1-SM Swapped (`cta_group::1`, 128_N x {16,64}_M x 64_K):
//      Covers arbitrary small `P >= 1` and tight `stage_bytes` with coalesced row-major P2P.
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

constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kMaxWorldSize = 8u;
constexpr uint32_t kMaxSlots = 4u;        // up to 4-slot chunk ring in stages 0+1
constexpr uint32_t kBK = 64u;             // 64 BF16 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kBlockThreads = 256u;  // 4 epilogue + 1 TMA + 1 MMA + 2 sync/reduce warps
constexpr uint32_t kSentinelU32 = 0x80000000u;
constexpr uint32_t kSubTilePacks = 1024u;  // 128 x 64 BF16 = 16 KiB = 1024 uint4
constexpr uint32_t kHalfSubPacks = 512u;   //  64 x 64 BF16 =  8 KiB =  512 uint4
constexpr uint32_t kOptRedClusters = 10u;  // 20 dedicated reducer SMs on 148-SM B300 (128 GEMM + 20 Red)

// Must match LamportCommBuffer / lamport_comm.cu flag layout:
constexpr uint32_t kLargeCtas = 96u;
constexpr uint32_t kLargeFlagsPerCta = 24u;  // [0..7]=data, [8..15]=credit, [16..23]=enter/slot-credit
constexpr uint32_t kFlagStrideU32 = 32u;     // 128B cache-line isolated per flag

// Local self-resetting GPU workspace offsets (`local_ws[128]` int32, zero-initialized):
//   [0]      = enter_bar_cnt (async credit check / stage-2 clear barrier)
//   [1]      = enter_bar_phase (monotonic ep_base)
//   [2]      = exit_done_cnt
//   [3]      = direct_clear_cnt
//   [4]      = direct_clear_gen (monotonic sense counter)
//   [8..11]  = local_chunk_sent[slot]
//   [16..19] = local_chunk_reduced[slot]
constexpr uint32_t kWsEnterCnt = 0u;
constexpr uint32_t kWsEnterPhase = 1u;
constexpr uint32_t kWsExitCnt = 2u;
constexpr uint32_t kWsDirectClearCnt = 3u;
constexpr uint32_t kWsDirectClearGen = 4u;
constexpr uint32_t kWsSentBase = 8u;
constexpr uint32_t kWsRedDoneBase = 16u;

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

struct GemmRsParams {
  __nv_bfloat16* out;
  uint64_t peer_ptrs[kMaxWorldSize];  // ring-rotated on host: [0]=self, [s]=(rank+s)%W
  uint32_t* epochs;                   // LamportCommBuffer epochs[7]
  uint32_t* local_ws;                 // zero-initialized self-resetting local GPU counters[128]
  uint64_t stage_packs;               // stage_bytes / 16
  uint64_t slice_packs;               // 16B packs per peer slice in a chunk slot (256B aligned)
  uint64_t slot_packs;                // (W - 1) * slice_packs
  uint32_t P;                         // rows per rank
  uint32_t N;                         // output columns (N % 16 == 0)
  uint32_t K;                         // inner dim (K % 16 == 0)
  uint32_t m_chunk;                   // rows per chunk
  uint32_t num_chunks;                // ceil(P / m_chunk)
  uint32_t num_slots;                 // ring slots in [1, kMaxSlots]
  uint32_t m_tiles_per_chunk;         // ceil(m_chunk / BM)
  uint32_t last_m_tiles;              // ceil(last_chunk_rows / BM)
  uint32_t n_tiles;                   // ceil(N / BN)
  uint32_t n_sub64;                   // ceil(N / 64) for contiguous 128x64 sub-tile layout
  uint32_t rank;                      // my_rank in [0, W)
  uint32_t gemm_clusters;             // GEMM clusters in 2-SM continuous pipeline
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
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

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];"
               :: "r"(bar_cluster_addr) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cluster(uint32_t bar_addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
               :: "r"(bar_addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_sleep_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_SLEEP_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra WAIT_SLEEP_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_epilogue() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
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

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tma_store_1d(void* dst_gmem, const void* src_smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(dst_gmem), "r"(to_shared(src_smem)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void tma_store_1d_pair_8k(
    void* dst0, const void* src0, void* dst1, const void* src1) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;"
               :: "l"(dst0), "r"(to_shared(src0)) : "memory");
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;"
               :: "l"(dst1), "r"(to_shared(src1)) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(kN) : "memory");
}

__device__ __forceinline__ void tma_store_wait_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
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

constexpr uint32_t kSw128DescHi = 0x40004040u;

__device__ __forceinline__ uint32_t make_sw128_desc_lo(uint32_t smem_addr) {
  return ((smem_addr >> 4) & 0x3FFFu) | (1u << 16);
}

__device__ __forceinline__ uint64_t pack_sw128_desc(uint32_t lo) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(kSw128DescHi));
  return d;
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_1cta(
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
__device__ __forceinline__ void tc_umma_2cta(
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

__device__ __forceinline__ void tc_ld_32x32b_x32(uint32_t taddr, float (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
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

// Memory & NVLink sync primitives
__device__ __forceinline__ uint4 ld_cg_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_vol_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_g_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void red_async_rel_gpu(uint32_t* addr) {
  asm volatile("red.async.release.global.gpu.add.u32 [%0], 1;" :: "l"(addr) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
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

__device__ __forceinline__ void unpack_bf16_u4_init(float (&acc)[8], const uint4& v) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  acc[0] = f0.x; acc[1] = f0.y;
  acc[2] = f1.x; acc[3] = f1.y;
  acc[4] = f2.x; acc[5] = f2.y;
  acc[6] = f3.x; acc[7] = f3.y;
}

__device__ __forceinline__ void unpack_bf16_u4_add(float (&acc)[8], const uint4& v) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  acc[0] += f0.x; acc[1] += f0.y;
  acc[2] += f1.x; acc[3] += f1.y;
  acc[4] += f2.x; acc[5] += f2.y;
  acc[6] += f3.x; acc[7] += f3.y;
}

// ---------------------------------------------------------------------------
// LamportCommBuffer Interop Helpers (Direct + Large)
// ---------------------------------------------------------------------------

template <int kWorldSize>
__device__ __forceinline__ uint32_t ring_peer(uint32_t rank, uint32_t step) {
  const uint32_t dst = rank + step;
  return dst < static_cast<uint32_t>(kWorldSize) ? dst : (dst - static_cast<uint32_t>(kWorldSize));
}

template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_ptr(const GemmRsParams& p, uint32_t step) {
  uint64_t ptr = p.peer_ptrs[0];
#pragma unroll
  for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
    if (step == s) ptr = p.peer_ptrs[s];
  }
  return ptr;
}

template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_ptr_by_rank(const GemmRsParams& p, uint32_t dst_rank) {
  const uint32_t step = (dst_rank >= p.rank)
                            ? (dst_rank - p.rank)
                            : (dst_rank + static_cast<uint32_t>(kWorldSize) - p.rank);
  return select_peer_ptr<kWorldSize>(p, step);
}

__device__ __forceinline__ uint32_t* large_flag_ptr(
    uint64_t base_plus_flag_off, uint32_t cta, uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_flag_off) +
         (static_cast<uint64_t>(cta) * kLargeFlagsPerCta + idx) * kFlagStrideU32;
}

__device__ __forceinline__ void clear_stage_sentinel_strided(
    uint4* dst, uint32_t packs, uint32_t tid, uint32_t stride) {
  const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
  uint32_t idx = tid;
  for (; idx + stride * 3u < packs; idx += stride * 4u) {
    st_cs_u32x4(dst + idx, sentinel);
    st_cs_u32x4(dst + idx + stride, sentinel);
    st_cs_u32x4(dst + idx + stride * 2u, sentinel);
    st_cs_u32x4(dst + idx + stride * 3u, sentinel);
  }
  for (; idx < packs; idx += stride) {
    st_cs_u32x4(dst + idx, sentinel);
  }
}

// Direct 3-Stage Lamport context matching lamport_comm.cu epochs[0..6] layout verbatim.
struct DirectCtx {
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

__device__ __forceinline__ DirectCtx enter_direct_ctx(const GemmRsParams& p) {
  DirectCtx ctx{};
  ctx.cur_stage = ld_acq_gpu_u32(&p.epochs[0]);
  ctx.dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.next_stage = (ctx.cur_stage + 1u == 3u) ? 0u : (ctx.cur_stage + 1u);
  ctx.dirty_packs = ld_acq_gpu_u32(&p.epochs[2u + ctx.dirty_stage]);
  ctx.next_dirty_packs = ld_acq_gpu_u32(&p.epochs[2u + ctx.next_stage]);
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + static_cast<uint64_t>(ctx.dirty_stage) * p.stage_packs;
  ctx.next_local = local_base + static_cast<uint64_t>(ctx.next_stage) * p.stage_packs;

  // Returning from Large mode leaves stage 0/1 dirty; pre-clear next_stage before any CTA
  // advances `epochs[0]` using a monotonic sense counter in local_ws (zero dependence on epochs[5]).
  if (ctx.next_dirty_packs > 0u) {
    const uint32_t target_gen = ld_acq_gpu_u32(&p.local_ws[kWsDirectClearGen]) + 1u;
    clear_stage_sentinel_strided(
        ctx.next_local,
        ctx.next_dirty_packs,
        blockIdx.x * kBlockThreads + threadIdx.x,
        gridDim.x * kBlockThreads);
    __syncthreads();
    if (threadIdx.x == 0u) {
      fence_acq_rel_sys();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsDirectClearCnt], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsDirectClearCnt], 0u);
        st_release_gpu_u32(&p.local_ws[kWsDirectClearGen], target_gen);
      } else {
        while (ld_acq_gpu_u32(&p.local_ws[kWsDirectClearGen]) != target_gen) {
        }
      }
    }
    __syncthreads();
  }
  return ctx;
}

__device__ __forceinline__ void finish_direct_ctx(
    const GemmRsParams& p, const DirectCtx& ctx, uint32_t cur_dirty_packs) {
  if (ctx.dirty_packs > 0u) {
    clear_stage_sentinel_strided(
        ctx.dirty_local,
        ctx.dirty_packs,
        blockIdx.x * kBlockThreads + threadIdx.x,
        gridDim.x * kBlockThreads);
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    fence_acq_rel_gpu();
    red_async_rel_gpu(&p.epochs[1]);
  }
  if (blockIdx.x == 0u && threadIdx.x == 0u) {
    while (ld_acq_gpu_u32(&p.epochs[1]) < gridDim.x) {
    }
    st_relaxed_gpu_u32(&p.epochs[2u + ctx.dirty_stage], 0u);
    st_relaxed_gpu_u32(&p.epochs[2u + ctx.next_stage], 0u);
    st_relaxed_gpu_u32(&p.epochs[2u + ctx.cur_stage], cur_dirty_packs);
    st_relaxed_gpu_u32(&p.epochs[0], ctx.next_stage);
    st_relaxed_gpu_u32(&p.epochs[6], 0u);
    st_relaxed_gpu_u32(&p.epochs[1], 0u);
    fence_acq_rel_gpu();
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Synchronous Direct -> Large transition (runs ONLY when last_was_large == 0).
template <int kWorldSize>
__device__ __forceinline__ void gemm_rs_enter_from_direct(
    const GemmRsParams& p, uint64_t flag_off, uint32_t ep_base) {
  const uint64_t self_base = p.peer_ptrs[0];
  if (blockIdx.x == 0u && threadIdx.x >= 1u &&
      threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
    st_release_sys_u32(large_flag_ptr(peer_base + flag_off, 0u, 16u + p.rank), ep_base);
  }
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t src = ring_peer<kWorldSize>(p.rank, threadIdx.x);
    const uint32_t* eflag = large_flag_ptr(self_base + flag_off, 0u, 16u + src);
    while (static_cast<int32_t>(ld_acq_sys_u32(eflag) - ep_base) < 0) {
    }
  }
  __syncthreads();

  const uint32_t dirty2 = ld_acq_gpu_u32(&p.epochs[4]);
  if (dirty2 > 0u) {
    clear_stage_sentinel_strided(
        reinterpret_cast<uint4*>(self_base) + 2ull * p.stage_packs,
        dirty2,
        blockIdx.x * kBlockThreads + threadIdx.x,
        gridDim.x * kBlockThreads);
    __syncthreads();
    if (threadIdx.x == 0u) {
      fence_acq_rel_sys();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsEnterCnt], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsEnterCnt], 0u);
        st_release_gpu_u32(&p.local_ws[kWsEnterPhase], ep_base);
      } else {
        while (ld_acq_gpu_u32(&p.local_ws[kWsEnterPhase]) != ep_base) {
        }
      }
    }
    __syncthreads();
  }
}

// Asynchronous steady-state credit check executed by warp 6 in parallel with Tile-0 TMA + MMA.
template <int kWorldSize>
__device__ __forceinline__ void async_verify_prev_credits_warp6(
    const GemmRsParams& p,
    uint64_t flag_off,
    uint32_t prev_ep,
    uint32_t ep_base,
    uint32_t participant_ctas) {
  const uint32_t target_ctas = (participant_ctas < kLargeCtas) ? participant_ctas : kLargeCtas;
  if (blockIdx.x < target_ctas) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t self_base = p.peer_ptrs[0];
    for (uint32_t cta_c = blockIdx.x; cta_c < kLargeCtas; cta_c += participant_ctas) {
      if (lane >= 1u && lane < static_cast<uint32_t>(kWorldSize)) {
        const uint32_t peer = ring_peer<kWorldSize>(p.rank, lane);
        const uint32_t* cflag = large_flag_ptr(self_base + flag_off, cta_c, 8u + peer);
        while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - prev_ep) < 0) {
        }
      }
    }
    __syncwarp();
    if (lane == 0u) {
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsEnterCnt], 1u) + 1u;
      if (done == target_ctas) {
        st_relaxed_gpu_u32(&p.local_ws[kWsEnterCnt], 0u);
        st_release_gpu_u32(&p.local_ws[kWsEnterPhase], ep_base);
      }
    }
  }
}

// Single-thread chunk completion signal (runs after `tma_store_wait_all()` + `bar_sync_epilogue()`).
// Self-synchronizes slot counter reuse via local `self_dflag` so idle CTAs skipping chunks never race.
template <int kWorldSize>
__device__ __forceinline__ void signal_chunk_range_single_thread(
    const GemmRsParams& p,
    uint64_t flag_off,
    uint32_t ep_base,
    uint32_t gemm_ctas,
    uint32_t c_beg,
    uint32_t c_end) {
  fence_acq_rel_sys();
  for (uint32_t cc = c_beg; cc < c_end; ++cc) {
    const uint32_t slot = cc % p.num_slots;
    if (cc >= p.num_slots) {
      const uint32_t prev_ep_c = ep_base + (cc - p.num_slots);
      const uint32_t* self_dflag = large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, p.rank);
      while (static_cast<int32_t>(ld_acq_gpu_u32(self_dflag) - prev_ep_c) < 0) {
      }
    }
    const uint32_t ep_c = ep_base + cc;
    uint32_t* const sent_ptr = &p.local_ws[kWsSentBase + slot];
    const uint32_t done = atomic_add_acq_rel_gpu(sent_ptr, 1u) + 1u;
    if (done == gemm_ctas) {
      st_relaxed_gpu_u32(sent_ptr, 0u);
#pragma unroll
      for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
        st_relaxed_sys_u32(large_flag_ptr(p.peer_ptrs[s] + flag_off, slot, p.rank), ep_c);
      }
      st_release_gpu_u32(large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, p.rank), ep_c);
    }
  }
}

// Unified chunk-end send + wait for 1-SM non-overlapped Large kernels.
template <int kWorldSize>
__device__ __forceinline__ void finish_chunk_send_and_wait_rx(
    const GemmRsParams& p, uint64_t flag_off, uint32_t slot, uint32_t ep_c) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    fence_acq_rel_sys();
    uint32_t* const sent_ptr = &p.local_ws[kWsSentBase + slot];
    const uint32_t done = atomic_add_acq_rel_gpu(sent_ptr, 1u) + 1u;
    if (done == gridDim.x) {
      st_relaxed_gpu_u32(sent_ptr, 0u);
#pragma unroll
      for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
        st_relaxed_sys_u32(large_flag_ptr(p.peer_ptrs[s] + flag_off, slot, p.rank), ep_c);
      }
      st_release_gpu_u32(large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, p.rank), ep_c);
    }
  }
  if (threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t* dflag = large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, threadIdx.x);
    while (static_cast<int32_t>(ld_acq_sys_u32(dflag) - ep_c) < 0) {
    }
  }
  __syncthreads();
}

template <int kWorldSize>
__device__ __forceinline__ void finish_chunk_reduce_credit(
    const GemmRsParams& p, uint64_t flag_off, uint32_t c, uint32_t slot, uint32_t ep_c) {
  if (c + p.num_slots < p.num_chunks) {
    __syncthreads();
    if (threadIdx.x == 0u) {
      fence_acq_rel_sys();
      uint32_t* const rdone_ptr = &p.local_ws[kWsRedDoneBase + slot];
      const uint32_t done = atomic_add_acq_rel_gpu(rdone_ptr, 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(rdone_ptr, 0u);
#pragma unroll
        for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
          st_relaxed_sys_u32(
              large_flag_ptr(p.peer_ptrs[s] + flag_off, 1u + slot, 16u + p.rank), ep_c);
        }
      }
    }
    __syncthreads();
  }
}

// Unified LamportCommBuffer Large exit sync (broadcasts 96*(W-1) credit flags & updates epochs[0..6]).
template <int kWorldSize>
__device__ __forceinline__ void gemm_rs_exit_sync(
    const GemmRsParams& p, uint64_t flag_off, uint32_t ep_base, uint32_t* s_is_last) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    fence_acq_rel_sys();
    const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsExitCnt], 1u) + 1u;
    *s_is_last = (done == gridDim.x) ? 1u : 0u;
  }
  __syncthreads();

  if (*s_is_last != 0u) {
    const uint32_t ep_out = ep_base + p.num_chunks;
    if (threadIdx.x == 0u) {
      st_relaxed_gpu_u32(&p.local_ws[kWsExitCnt], 0u);
    }
    constexpr uint32_t kTotalCredits = kLargeCtas * static_cast<uint32_t>(kWorldSize - 1);
    for (uint32_t idx = threadIdx.x; idx < kTotalCredits; idx += kBlockThreads) {
      const uint32_t cta_c = idx / static_cast<uint32_t>(kWorldSize - 1);
      const uint32_t step = (idx % static_cast<uint32_t>(kWorldSize - 1)) + 1u;
      const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, step);
      st_relaxed_sys_u32(large_flag_ptr(peer_base + flag_off, cta_c, 8u + p.rank), ep_out);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
      const uint64_t used_packs = static_cast<uint64_t>(p.num_slots) * p.slot_packs;
      const uint32_t d0 = static_cast<uint32_t>(
          used_packs < p.stage_packs ? used_packs : p.stage_packs);
      const uint32_t d1 = static_cast<uint32_t>(
          used_packs > p.stage_packs ? (used_packs - p.stage_packs) : 0ull);
      if (d0 > ld_acq_gpu_u32(&p.epochs[2])) st_relaxed_gpu_u32(&p.epochs[2], d0);
      if (d1 > ld_acq_gpu_u32(&p.epochs[3])) st_relaxed_gpu_u32(&p.epochs[3], d1);
      st_relaxed_gpu_u32(&p.epochs[4], 0u);
      st_relaxed_gpu_u32(&p.epochs[0], 2u);       // stage 2 is guaranteed clean sentinel
      st_relaxed_gpu_u32(&p.epochs[5], ep_out);   // advance monotonic large_epoch
      st_relaxed_gpu_u32(&p.epochs[6], 1u);       // last_was_large = 1
      st_relaxed_gpu_u32(&p.epochs[1], 0u);
      fence_acq_rel_gpu();
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Shared Reduction & Epilogue Helpers
// ---------------------------------------------------------------------------

// Software-pipelined 4x-unrolled `ld.global.cg` FP32 reducer for 128B-swizzled 16 KiB sub-tiles.
// Un-swizzles `s_buf[tid * 8 + (col ^ (tid & 7))]` with a single XOR (`rx_tid`) per thread.
template <int kWorldSize>
__device__ __forceinline__ void reduce_chunk_swiz128_pipe(
    const GemmRsParams& p, uint32_t c, uint32_t slot, uint32_t worker_id, uint32_t num_workers) {
  const uint32_t row_beg = c * p.m_chunk;
  const uint32_t m_rem = p.P - row_beg;
  const uint32_t m_rows = (m_rem < p.m_chunk) ? m_rem : p.m_chunk;
  const uint32_t active_m_strips = div_ceil_u32(m_rows, 128u);
  const uint32_t num_blocks = active_m_strips * p.n_sub64;
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint4* const rx_slot_base =
      reinterpret_cast<const uint4*>(p.peer_ptrs[0]) +
      static_cast<uint64_t>(slot) * p.slot_packs;
  uint4* const out_base = reinterpret_cast<uint4*>(p.out);

  const uint32_t tid = threadIdx.x;
  const uint32_t r_off0 = tid >> 3;
  const uint32_t col_v = tid & 7u;
  const uint32_t rx_tid = (r_off0 << 3) | (col_v ^ (r_off0 & 7u));

  for (uint32_t blk = worker_id; blk < num_blocks; blk += num_workers) {
    const uint32_t m_strip = blk / p.n_sub64;
    const uint32_t n_sub = blk - m_strip * p.n_sub64;
    const uint32_t strip_row0 = m_strip * 128u;
    const uint32_t out_row0 = row_beg + strip_row0;
    const uint32_t out_col_pack = n_sub * 8u + col_v;
    const uint4* const blk_rx = rx_slot_base + static_cast<uint64_t>(blk) * kSubTilePacks;

    const bool full_block = (strip_row0 + 128u <= m_rows) && ((n_sub + 1u) * 64u <= p.N);
    if (full_block) {
      uint4* const o0_base =
          out_base + static_cast<uint64_t>(out_row0 + r_off0) * n_packs + out_col_pack;
      const uint64_t row32_stride = 32ull * n_packs;
      uint4* const op0 = o0_base;
      uint4* const op1 = o0_base + row32_stride;
      uint4* const op2 = o0_base + 2ull * row32_stride;
      uint4* const op3 = o0_base + 3ull * row32_stride;

      const uint4 l0 = ld_cg_u32x4(op0);
      const uint4 l1 = ld_cg_u32x4(op1);
      const uint4 l2 = ld_cg_u32x4(op2);
      const uint4 l3 = ld_cg_u32x4(op3);
      uint4 r0 = ld_cg_u32x4(blk_rx + rx_tid);
      uint4 r1 = ld_cg_u32x4(blk_rx + rx_tid + 256u);
      uint4 r2 = ld_cg_u32x4(blk_rx + rx_tid + 512u);
      uint4 r3 = ld_cg_u32x4(blk_rx + rx_tid + 768u);

      float a0[8], a1[8], a2[8], a3[8];
      unpack_bf16_u4_init(a0, l0);
      unpack_bf16_u4_init(a1, l1);
      unpack_bf16_u4_init(a2, l2);
      unpack_bf16_u4_init(a3, l3);
#pragma unroll
      for (int s = 0; s < kWorldSize - 1; ++s) {
        uint4 n0{}, n1{}, n2{}, n3{};
        if (s + 1 < kWorldSize - 1) {
          const uint4* const sp_nxt = blk_rx + static_cast<uint64_t>(s + 1) * p.slice_packs;
          n0 = ld_cg_u32x4(sp_nxt + rx_tid);
          n1 = ld_cg_u32x4(sp_nxt + rx_tid + 256u);
          n2 = ld_cg_u32x4(sp_nxt + rx_tid + 512u);
          n3 = ld_cg_u32x4(sp_nxt + rx_tid + 768u);
        }
        unpack_bf16_u4_add(a0, r0);
        unpack_bf16_u4_add(a1, r1);
        unpack_bf16_u4_add(a2, r2);
        unpack_bf16_u4_add(a3, r3);
        r0 = n0;
        r1 = n1;
        r2 = n2;
        r3 = n3;
      }
      st_cs_u32x4(op0, pack_8f32_to_bf16_u4(a0));
      st_cs_u32x4(op1, pack_8f32_to_bf16_u4(a1));
      st_cs_u32x4(op2, pack_8f32_to_bf16_u4(a2));
      st_cs_u32x4(op3, pack_8f32_to_bf16_u4(a3));
    } else if ((out_col_pack << 3) < p.N) {
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r_in_strip = r_off0 + q * 32u;
        if (strip_row0 + r_in_strip < m_rows) {
          const uint32_t i = rx_tid + q * 256u;
          uint4* const op =
              out_base + static_cast<uint64_t>(out_row0 + r_in_strip) * n_packs + out_col_pack;
          float a0[8];
          unpack_bf16_u4_init(a0, ld_cg_u32x4(op));
#pragma unroll
          for (int s = 0; s < kWorldSize - 1; ++s) {
            unpack_bf16_u4_add(
                a0, ld_cg_u32x4(blk_rx + static_cast<uint64_t>(s) * p.slice_packs + i));
          }
          st_cs_u32x4(op, pack_8f32_to_bf16_u4(a0));
        }
      }
    }
  }
}

// Full-SM Zero-Atomic FP32 Reduction for row-major symmetric layout (Small-P Swapped regime).
template <int kWorldSize>
__device__ __forceinline__ void reduce_chunk_rowmajor(
    const GemmRsParams& p, uint32_t c, uint32_t slot) {
  const uint32_t row_beg = c * p.m_chunk;
  const uint32_t m_rem = p.P - row_beg;
  const uint32_t m_rows = (m_rem < p.m_chunk) ? m_rem : p.m_chunk;
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t chunk_packs = static_cast<uint32_t>(static_cast<uint64_t>(m_rows) * n_packs);

  uint32_t beg, end;
  if (chunk_packs >= 32u * gridDim.x) {
    const uint32_t sectors = (chunk_packs + 31u) >> 5;
    const uint32_t q = sectors / gridDim.x;
    const uint32_t r = sectors - q * gridDim.x;
    const uint32_t s_beg = blockIdx.x * q + (blockIdx.x < r ? blockIdx.x : r);
    const uint32_t s_end = s_beg + q + (blockIdx.x < r ? 1u : 0u);
    beg = s_beg << 5;
    end = s_end << 5;
    if (beg > chunk_packs) beg = chunk_packs;
    if (end > chunk_packs) end = chunk_packs;
  } else {
    const uint32_t q = chunk_packs / gridDim.x;
    const uint32_t r = chunk_packs - q * gridDim.x;
    beg = blockIdx.x * q + (blockIdx.x < r ? blockIdx.x : r);
    end = beg + q + (blockIdx.x < r ? 1u : 0u);
  }

  const uint32_t len = end - beg;
  if (len == 0u) return;

  const uint4* const rx_slot =
      reinterpret_cast<const uint4*>(p.peer_ptrs[0]) +
      static_cast<uint64_t>(slot) * p.slot_packs + beg;
  uint4* const out_slice =
      reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg) * n_packs + beg;

  uint32_t i = threadIdx.x;
  for (; i + kBlockThreads < len; i += kBlockThreads * 2u) {
    const uint4 l0 = ld_cg_u32x4(out_slice + i);
    const uint4 l1 = ld_cg_u32x4(out_slice + i + kBlockThreads);
    uint4 r0[kWorldSize - 1], r1[kWorldSize - 1];
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      const uint4* const sp = rx_slot + static_cast<uint64_t>(s) * p.slice_packs;
      r0[s] = ld_cg_u32x4(sp + i);
      r1[s] = ld_cg_u32x4(sp + i + kBlockThreads);
    }
    float a0[8], a1[8];
    unpack_bf16_u4_init(a0, l0);
    unpack_bf16_u4_init(a1, l1);
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      unpack_bf16_u4_add(a0, r0[s]);
      unpack_bf16_u4_add(a1, r1[s]);
    }
    st_cs_u32x4(out_slice + i, pack_8f32_to_bf16_u4(a0));
    st_cs_u32x4(out_slice + i + kBlockThreads, pack_8f32_to_bf16_u4(a1));
  }
  for (; i < len; i += kBlockThreads) {
    float a0[8];
    unpack_bf16_u4_init(a0, ld_cg_u32x4(out_slice + i));
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      unpack_bf16_u4_add(
          a0, ld_cg_u32x4(rx_slot + static_cast<uint64_t>(s) * p.slice_packs + i));
    }
    st_cs_u32x4(out_slice + i, pack_8f32_to_bf16_u4(a0));
  }
}

// Pack 128x64 BF16 into bank-free 128B-swizzled `s_buf` and issue 16 KiB 1D TMA Bulk Store P2P.
__device__ __forceinline__ void emit_128x64_remote_tma(
    uint4* __restrict__ s_epi,
    uint32_t& epi_iter,
    const float (&r0)[32],
    const float (&r1)[32],
    uint4* __restrict__ dst_blk) {
  const uint32_t tid = threadIdx.x;
  if (tid == 0u) tma_store_wait_read<1>();
  bar_sync_epilogue();
  uint4* const s_buf = s_epi + (epi_iter & 1u) * kSubTilePacks;
#pragma unroll
  for (uint32_t g2 = 0u; g2 < 4u; ++g2) {
    s_buf[tid * 8u + (g2 ^ (tid & 7u))] = pack_8f32_to_bf16_u4(&r0[g2 * 8u]);
    s_buf[tid * 8u + ((g2 + 4u) ^ (tid & 7u))] = pack_8f32_to_bf16_u4(&r1[g2 * 8u]);
  }
  fence_proxy_async_cta();
  bar_sync_epilogue();
  if (tid == 0u) tma_store_1d(dst_blk, s_buf, 16384u);
  ++epi_iter;
}

// Pack 128x64 BF16 into bank-free `s_buf` and write coalesced directly to local `out`.
__device__ __forceinline__ void emit_128x64_local_out(
    uint4* __restrict__ s_epi,
    uint32_t epi_iter,
    const float (&r0)[32],
    const float (&r1)[32],
    uint4* __restrict__ out_row0,
    uint64_t n_packs,
    uint32_t col_pack_base,
    uint32_t m_rows_this_cta,
    uint32_t N) {
  const uint32_t tid = threadIdx.x;
  if (tid == 0u) tma_store_wait_read<1>();
  bar_sync_epilogue();
  uint4* const s_buf = s_epi + (epi_iter & 1u) * kSubTilePacks;
#pragma unroll
  for (uint32_t g2 = 0u; g2 < 4u; ++g2) {
    s_buf[tid * 8u + (g2 ^ (tid & 7u))] = pack_8f32_to_bf16_u4(&r0[g2 * 8u]);
    s_buf[tid * 8u + ((g2 + 4u) ^ (tid & 7u))] = pack_8f32_to_bf16_u4(&r1[g2 * 8u]);
  }
  bar_sync_epilogue();

  const uint32_t row_w = tid >> 3;
  const uint32_t col_v = tid & 7u;
  if (((col_pack_base + col_v) << 3) < N) {
    uint4* dst = out_row0 + static_cast<uint64_t>(row_w) * n_packs + col_pack_base + col_v;
    const uint64_t row16_stride = 16ull * n_packs;
    if (m_rows_this_cta >= 128u) {
#pragma unroll
      for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t row = row_w + it * 16u;
        st_g_u32x4(dst, s_buf[row * 8u + (col_v ^ (row & 7u))]);
        dst += row16_stride;
      }
    } else {
#pragma unroll
      for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t row = row_w + it * 16u;
        if (row < m_rows_this_cta) {
          st_g_u32x4(dst, s_buf[row * 8u + (col_v ^ (row & 7u))]);
        }
        dst += row16_stride;
      }
    }
  }
  bar_sync_epilogue();
}

// Coprime bijective tile decoder for continuous multi-chunk 2-SM pipeline.
// Breaks gcd(gemm_clusters, W) resonance so every cluster spreads P2P TX evenly across all peers.
template <int kWorldSize>
__device__ __forceinline__ void decode_global_tile(
    uint32_t g_tile,
    const GemmRsParams& p,
    uint32_t& c,
    uint32_t& dst_step,
    uint32_t& dst_rank,
    uint32_t& m_tile,
    uint32_t& n_tile) {
  const uint32_t tiles_per_full =
      static_cast<uint32_t>(kWorldSize) * p.m_tiles_per_chunk * p.n_tiles;
  c = g_tile / tiles_per_full;
  if (c >= p.num_chunks) c = p.num_chunks - 1u;
  const uint32_t tile_in_chunk = g_tile - c * tiles_per_full;
  const uint32_t m_stride = static_cast<uint32_t>(kWorldSize) * p.n_tiles;
  m_tile = tile_in_chunk / m_stride;
  const uint32_t rem = tile_in_chunk - m_tile * m_stride;
  n_tile = rem / static_cast<uint32_t>(kWorldSize);
  const uint32_t raw_s = rem - n_tile * static_cast<uint32_t>(kWorldSize);
  dst_step = (raw_s + n_tile + (n_tile >> 2) + (n_tile >> 3) + m_tile + c) %
             static_cast<uint32_t>(kWorldSize);
  dst_rank = ring_peer<kWorldSize>(p.rank, dst_step);
}

// Coprime bijective per-chunk tile decoder for 1-SM kernels.
template <int kWorldSize>
__device__ __forceinline__ void decode_chunk_tile(
    uint32_t tile_in_chunk,
    uint32_t m_tiles_in_chunk,
    uint32_t n_tiles,
    uint32_t c,
    uint32_t rank,
    uint32_t& dst_step,
    uint32_t& dst_rank,
    uint32_t& m_tile,
    uint32_t& n_tile) {
  (void)m_tiles_in_chunk;
  const uint32_t m_stride = static_cast<uint32_t>(kWorldSize) * n_tiles;
  m_tile = tile_in_chunk / m_stride;
  const uint32_t rem = tile_in_chunk - m_tile * m_stride;
  n_tile = rem / static_cast<uint32_t>(kWorldSize);
  const uint32_t raw_s = rem - n_tile * static_cast<uint32_t>(kWorldSize);
  dst_step = (raw_s + n_tile + (n_tile >> 2) + (n_tile >> 3) + m_tile + c) %
             static_cast<uint32_t>(kWorldSize);
  dst_rank = ring_peer<kWorldSize>(rank, dst_step);
}

// ---------------------------------------------------------------------------
// Kernel Family 1: Continuous Pipelined 2-SM `cta_group::2` (256_M x {256,128}_N x 64_K)
// ---------------------------------------------------------------------------

template <uint32_t kBN_N, uint32_t kStages>
constexpr size_t smem_2sm_gemm_rs() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBN_N / 2u) * size_t(kBK) * 2u;
  constexpr size_t kEpi = 2u * 128u * 64u * 2u;  // 32 KiB double-buffered TMA staging
  return 1024u + ((kPipe + kEpi + 1023u) & ~size_t(1023u));
}

template <int kWorldSize, uint32_t kBN_N, uint32_t kStages>
__global__ __launch_bounds__(kBlockThreads, 1) void gemm_rs_2sm_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmRsParams p) {
  static_assert(kBN_N == 128u || kBN_N == 256u);
  constexpr uint32_t kPairM = 256u;
  constexpr uint32_t kCtaM = 128u;
  constexpr uint32_t kCtaB = kBN_N / 2u;
  constexpr uint32_t kEpiStages = 2u;
  constexpr uint32_t kTmemCols = kEpiStages * kBN_N;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kPairM >> 4) << 24);
  constexpr uint32_t kABytes = kCtaM * kBK * 2u;
  constexpr uint32_t kBBytes = kCtaB * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;
  constexpr uint32_t kNumSub = kBN_N / 64u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kEpiStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kEpiStages);
  uint32_t* s_is_last = tmem_base_smem + 1u;
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + size_t(kStages) * size_t(kStageStride));

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t c_rank = cluster_rank();
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t gemm_clusters = p.gemm_clusters;
  const uint32_t gemm_ctas = gemm_clusters * 2u;
  const uint32_t red_ctas = gridDim.x - gemm_ctas;
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const bool is_gemm = (cluster_id < gemm_clusters);

  if (is_gemm) {
    if (wid == 0u) {
      tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
      tmem_relinquish_2cta();
    }
    if (wid == 1u && elect_one()) {
#pragma unroll
      for (uint32_t s = 0u; s < kStages; ++s) {
        mbar_init(&full_mbar[s], 2u);
        mbar_init(&empty_mbar[s], 1u);
      }
#pragma unroll
      for (uint32_t e = 0u; e < kEpiStages; ++e) {
        mbar_init(&tmem_full_mbar[e], 1u);
        mbar_init(&tmem_empty_mbar[e], 2u);
      }
      fence_barrier_init();
    }
    cluster_sync();
  }

  pdl_wait();
  const uint32_t prev_ep = ld_acq_gpu_u32(&p.epochs[5]);
  const uint32_t last_was_large = ld_acq_gpu_u32(&p.epochs[6]);
  const uint32_t ep_base = prev_ep + 1u;
  if (last_was_large == 0u) {
    gemm_rs_enter_from_direct<kWorldSize>(p, flag_off, ep_base);
  }

  if (is_gemm) {
    const uint32_t tmem_base = *tmem_base_smem;
    const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
    const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
    const uint32_t full0_base = mapa_rank0(full_mbar);
    const uint32_t tmem_empty0_base = mapa_rank0(tmem_empty_mbar);
    const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
    const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);
    const uint32_t tiles_per_full =
        static_cast<uint32_t>(kWorldSize) * p.m_tiles_per_chunk * p.n_tiles;
    const uint32_t total_tiles =
        (p.num_chunks - 1u) * tiles_per_full +
        static_cast<uint32_t>(kWorldSize) * p.last_m_tiles * p.n_tiles;

    uint32_t st = 0u;
    uint32_t ph = 0u;
    uint32_t iter = 0u;

    if (wid == 6u) {
      if (last_was_large != 0u) {
        async_verify_prev_credits_warp6<kWorldSize>(p, flag_off, prev_ep, ep_base, gemm_ctas);
      }
    } else if (wid == 4u) {
      if (elect_one()) {
        for (uint32_t g = cluster_id; g < total_tiles; g += gemm_clusters) {
          uint32_t c, dst_step, dst_rank, m_tile, n_tile;
          decode_global_tile<kWorldSize>(g, p, c, dst_step, dst_rank, m_tile, n_tile);
          const int32_t a_row = static_cast<int32_t>(
              dst_rank * p.P + c * p.m_chunk + (m_tile * 2u + c_rank) * kCtaM);
          const int32_t b_row = static_cast<int32_t>(n_tile * kBN_N + c_rank * kCtaB);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sa = pipe_base + st * kStageStride;
            const uint32_t full0 = full0_base + st * 8u;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            mbar_expect_tx_cluster(full0, kStageStride);
            tma_2cta(sa, &tma_a, kc, a_row, full0);
            tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid == 5u) {
      if (elect_one() && c_rank == 0u) {
        for (uint32_t g = cluster_id; g < total_tiles; g += gemm_clusters, ++iter) {
          const uint32_t acc_s = iter & 1u;
          const uint32_t acc_ph = (iter >> 1) & 1u;
          if (iter >= kEpiStages) {
            mbar_wait_sleep_cta(&tmem_empty_mbar[acc_s], acc_ph ^ 1u);
            tc_fence_after();
          }
          const uint32_t tmem_d = tmem_base + acc_s * kBN_N;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t da_lo = base_a + st * (kStageStride >> 4);
            const uint32_t db_lo = base_b + st * (kStageStride >> 4);
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              tc_umma_2cta<kIdesc>(
                  tmem_d,
                  pack_sw128_desc(da_lo + ks * 2u),
                  pack_sw128_desc(db_lo + ks * 2u),
                  (kt == 0u && ks == 0u) ? 0u : 1u);
            }
            tc_commit_2cta(&empty_mbar[st]);
            if (kt + 1u == num_k_tiles) {
              tc_commit_2cta(&tmem_full_mbar[acc_s]);
            }
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
        if (iter >= 1u) {
          const uint32_t last = iter - 1u;
          mbar_wait_sleep_cta(&tmem_empty_mbar[last & 1u], (last >> 1) & 1u);
        }
        if (iter >= 2u) {
          const uint32_t prev = iter - 2u;
          mbar_wait_sleep_cta(&tmem_empty_mbar[prev & 1u], (prev >> 1) & 1u);
        }
      }
    } else if (wid < 4u) {
      uint32_t signaled_chunk = 0u;
      uint32_t last_checked_c = ~0u;
      bool checked_enter = (last_was_large == 0u);
      uint32_t epi_iter = 0u;

      for (uint32_t g = cluster_id; g < total_tiles; g += gemm_clusters, ++iter) {
        uint32_t c, dst_step, dst_rank, m_tile, n_tile;
        decode_global_tile<kWorldSize>(g, p, c, dst_step, dst_rank, m_tile, n_tile);

        if (c > signaled_chunk) {
          if (tid == 0u) tma_store_wait_all();
          bar_sync_epilogue();
          if (tid == 0u) {
            signal_chunk_range_single_thread<kWorldSize>(
                p, flag_off, ep_base, gemm_ctas, signaled_chunk, c);
          }
          signaled_chunk = c;
        }

        const uint32_t acc_s = iter & 1u;
        const uint32_t acc_ph = (iter >> 1) & 1u;
        mbar_wait_sleep_cta(&tmem_full_mbar[acc_s], acc_ph);
        tc_fence_after();

        if (!checked_enter) {
          if (tid == 0u) {
            while (ld_acq_gpu_u32(&p.local_ws[kWsEnterPhase]) != ep_base) {
            }
          }
          bar_sync_epilogue();
          checked_enter = true;
        }
        if (c != last_checked_c) {
          if (c >= p.num_slots) {
            const uint32_t wait_slot = c % p.num_slots;
            if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
              const uint32_t need_ep = ep_base + (c - p.num_slots);
              const uint32_t peer = ring_peer<kWorldSize>(p.rank, tid);
              const uint32_t* cflag =
                  large_flag_ptr(p.peer_ptrs[0] + flag_off, 1u + wait_slot, 16u + peer);
              while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - need_ep) < 0) {
              }
            }
            bar_sync_epilogue();
          }
          last_checked_c = c;
        }

        const uint32_t slot = c % p.num_slots;
        const uint32_t row_beg = c * p.m_chunk;
        const uint32_t m_rem = p.P - row_beg;
        const uint32_t m_chunk_rows = (m_rem < p.m_chunk) ? m_rem : p.m_chunk;
        const uint32_t m_strip = m_tile * 2u + c_rank;
        const uint32_t cta_m_off = m_strip * kCtaM;
        const uint32_t m_rows_this_cta =
            (m_chunk_rows > cta_m_off)
                ? ((m_chunk_rows - cta_m_off < kCtaM) ? (m_chunk_rows - cta_m_off) : kCtaM)
                : 0u;
        const uint32_t tmem_d = tmem_base + acc_s * kBN_N;

        if (dst_step != 0u) {
          const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, dst_step);
          const uint32_t slot_on_dst = (p.rank < dst_rank) ? p.rank : (p.rank - 1u);
          uint4* const peer_slice = reinterpret_cast<uint4*>(peer_base) +
                                    static_cast<uint64_t>(slot) * p.slot_packs +
                                    static_cast<uint64_t>(slot_on_dst) * p.slice_packs;
          const uint32_t blk_base = m_strip * p.n_sub64 + n_tile * kNumSub;
#pragma unroll
          for (uint32_t sub = 0u; sub < kNumSub; ++sub) {
            float r0[32], r1[32];
            tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
            tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
            if (sub + 1u == kNumSub) {
              tc_fence_before();
              bar_sync_epilogue();
              if (tid == 0u) mbar_arrive_cluster(tmem_empty0_base + acc_s * 8u);
            }
            if (m_rows_this_cta > 0u && (n_tile * kNumSub + sub) < p.n_sub64) {
              emit_128x64_remote_tma(
                  s_epi, epi_iter, r0, r1,
                  peer_slice + static_cast<uint64_t>(blk_base + sub) * kSubTilePacks);
            }
          }
        } else {
          uint4* const out_row0 =
              reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg + cta_m_off) * n_packs;
          const uint32_t n_pack_tile = (n_tile * kBN_N) >> 3;
#pragma unroll
          for (uint32_t sub = 0u; sub < kNumSub; ++sub) {
            float r0[32], r1[32];
            tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
            tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
            if (sub + 1u == kNumSub) {
              tc_fence_before();
              bar_sync_epilogue();
              if (tid == 0u) mbar_arrive_cluster(tmem_empty0_base + acc_s * 8u);
            }
            if (m_rows_this_cta > 0u) {
              emit_128x64_local_out(
                  s_epi, epi_iter, r0, r1, out_row0, n_packs,
                  n_pack_tile + sub * 8u, m_rows_this_cta, p.N);
            }
          }
        }
      }

      if (tid == 0u) tma_store_wait_all();
      bar_sync_epilogue();
      if (tid == 0u && signaled_chunk < p.num_chunks) {
        signal_chunk_range_single_thread<kWorldSize>(
            p, flag_off, ep_base, gemm_ctas, signaled_chunk, p.num_chunks);
      }
    }

    cluster_sync();
    if (wid == 0u) {
      tmem_dealloc_2cta<kTmemCols>(tmem_base);
    }
  } else {
    // Dedicated overlapped reducer CTAs process chunks 0 .. num_chunks - 2 while GEMM runs ahead.
    const uint32_t red_id = blockIdx.x - gemm_ctas;
    for (uint32_t c = 0u; c + 1u < p.num_chunks; ++c) {
      const uint32_t slot = c % p.num_slots;
      const uint32_t ep_c = ep_base + c;
      if (tid < static_cast<uint32_t>(kWorldSize)) {
        const uint32_t* dflag = large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, tid);
        while (static_cast<int32_t>(ld_acq_sys_u32(dflag) - ep_c) < 0) {
        }
      }
      __syncthreads();
      reduce_chunk_swiz128_pipe<kWorldSize>(p, c, slot, red_id, red_ctas);
      if (c + p.num_slots < p.num_chunks) {
        __syncthreads();
        if (tid == 0u) {
          fence_acq_rel_sys();
          uint32_t* const rdone_ptr = &p.local_ws[kWsRedDoneBase + slot];
          const uint32_t done = atomic_add_acq_rel_gpu(rdone_ptr, 1u) + 1u;
          if (done == red_ctas) {
            st_relaxed_gpu_u32(rdone_ptr, 0u);
#pragma unroll
            for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
              st_relaxed_sys_u32(
                  large_flag_ptr(p.peer_ptrs[s] + flag_off, 1u + slot, 16u + p.rank), ep_c);
            }
          }
        }
      }
    }
  }

  // All SMs cooperatively reduce the final chunk (`c_last = num_chunks - 1`).
  {
    const uint32_t c_last = p.num_chunks - 1u;
    const uint32_t slot = c_last % p.num_slots;
    const uint32_t ep_last = ep_base + c_last;
    if (tid < static_cast<uint32_t>(kWorldSize)) {
      const uint32_t* dflag = large_flag_ptr(p.peer_ptrs[0] + flag_off, slot, tid);
      while (static_cast<int32_t>(ld_acq_sys_u32(dflag) - ep_last) < 0) {
      }
    }
    __syncthreads();
    reduce_chunk_swiz128_pipe<kWorldSize>(p, c_last, slot, blockIdx.x, gridDim.x);
  }

  gemm_rs_exit_sync<kWorldSize>(p, flag_off, ep_base, s_is_last);
}

// ---------------------------------------------------------------------------
// Kernel Family 2A: P == 128 Dual-Rank 2-SM Direct 3-Stage Lamport (256x256x64)
// ---------------------------------------------------------------------------

template <int kWorldSize, uint32_t kStages>
__global__ __launch_bounds__(kBlockThreads, 1) void gemm_rs_direct_dual128_2sm_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmRsParams p) {
  constexpr uint32_t kPairM = 256u;
  constexpr uint32_t kCtaM = 128u;
  constexpr uint32_t kBN_N = 256u;
  constexpr uint32_t kCtaB = 128u;
  constexpr uint32_t kEpiStages = 2u;
  constexpr uint32_t kTmemCols = kEpiStages * kBN_N;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kPairM >> 4) << 24);
  constexpr uint32_t kABytes = kCtaM * kBK * 2u;
  constexpr uint32_t kBBytes = kCtaB * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kEpiStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kEpiStages);
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + size_t(kStages) * size_t(kStageStride));

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t c_rank = cluster_rank();
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  if (wid == 0u) {
    tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_2cta();
  }
  if (wid == 1u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 2u);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kEpiStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 2u);
    }
    fence_barrier_init();
  }
  cluster_sync();

  pdl_wait();
  const DirectCtx ctx = enter_direct_ctx(p);
  const uint32_t tmem_base = *tmem_base_smem;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t full0_base = mapa_rank0(full_mbar);
  const uint32_t tmem_empty0_base = mapa_rank0(tmem_empty_mbar);
  const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
  const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);
  constexpr uint32_t kPairs = static_cast<uint32_t>(kWorldSize) / 2u;
  const uint32_t total_tiles = kPairs * p.n_tiles;
  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t iter = 0u;

  if (wid == 4u) {
    if (elect_one()) {
      for (uint32_t g = cluster_id; g < total_tiles; g += num_clusters) {
        const uint32_t n_tile = g / kPairs;
        const uint32_t pair_idx = (g - n_tile * kPairs + n_tile) % kPairs;
        const uint32_t dst_pair = (pair_idx + (p.rank >> 1)) % kPairs;
        const uint32_t dst_rank = dst_pair * 2u + c_rank;
        const int32_t a_row = static_cast<int32_t>(dst_rank * 128u);
        const int32_t b_row = static_cast<int32_t>(n_tile * kBN_N + c_rank * kCtaB);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
          uint8_t* const sa = pipe_base + st * kStageStride;
          const uint32_t full0 = full0_base + st * 8u;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          mbar_expect_tx_cluster(full0, kStageStride);
          tma_2cta(sa, &tma_a, kc, a_row, full0);
          tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && c_rank == 0u) {
      for (uint32_t g = cluster_id; g < total_tiles; g += num_clusters, ++iter) {
        const uint32_t acc_s = iter & 1u;
        const uint32_t acc_ph = (iter >> 1) & 1u;
        if (iter >= kEpiStages) {
          mbar_wait_sleep_cta(&tmem_empty_mbar[acc_s], acc_ph ^ 1u);
          tc_fence_after();
        }
        const uint32_t tmem_d = tmem_base + acc_s * kBN_N;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], ph);
          tc_fence_after();
          const uint32_t da_lo = base_a + st * (kStageStride >> 4);
          const uint32_t db_lo = base_b + st * (kStageStride >> 4);
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            tc_umma_2cta<kIdesc>(
                tmem_d,
                pack_sw128_desc(da_lo + ks * 2u),
                pack_sw128_desc(db_lo + ks * 2u),
                (kt == 0u && ks == 0u) ? 0u : 1u);
          }
          tc_commit_2cta(&empty_mbar[st]);
          if (kt + 1u == num_k_tiles) tc_commit_2cta(&tmem_full_mbar[acc_s]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
      if (iter >= 1u) {
        const uint32_t last = iter - 1u;
        mbar_wait_sleep_cta(&tmem_empty_mbar[last & 1u], (last >> 1) & 1u);
      }
      if (iter >= 2u) {
        const uint32_t prev = iter - 2u;
        mbar_wait_sleep_cta(&tmem_empty_mbar[prev & 1u], (prev >> 1) & 1u);
      }
    }
  } else if (wid < 4u) {
    uint32_t epi_iter = 0u;
    for (uint32_t g = cluster_id; g < total_tiles; g += num_clusters, ++iter) {
      const uint32_t n_tile = g / kPairs;
      const uint32_t pair_idx = (g - n_tile * kPairs + n_tile) % kPairs;
      const uint32_t dst_pair = (pair_idx + (p.rank >> 1)) % kPairs;
      const uint32_t dst_rank = dst_pair * 2u + c_rank;
      const uint64_t peer_base = select_peer_ptr_by_rank<kWorldSize>(p, dst_rank);
      uint4* const peer_slice = reinterpret_cast<uint4*>(peer_base) + ctx.cur_off +
                                static_cast<uint64_t>(p.rank) * p.slice_packs;
      const uint32_t acc_s = iter & 1u;
      const uint32_t acc_ph = (iter >> 1) & 1u;
      mbar_wait_sleep_cta(&tmem_full_mbar[acc_s], acc_ph);
      tc_fence_after();
      const uint32_t tmem_d = tmem_base + acc_s * kBN_N;
      const uint32_t blk_base = n_tile * 4u;
#pragma unroll
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        float r0[32], r1[32];
        tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
        tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
        if (sub == 3u) {
          tc_fence_before();
          bar_sync_epilogue();
          if (tid == 0u) mbar_arrive_cluster(tmem_empty0_base + acc_s * 8u);
        }
        if ((blk_base + sub) < p.n_sub64) {
          if (tid == 0u) tma_store_wait_read<1>();
          bar_sync_epilogue();
          uint4* const s_buf = s_epi + (epi_iter & 1u) * kSubTilePacks;
#pragma unroll
          for (uint32_t g2 = 0u; g2 < 4u; ++g2) {
            s_buf[tid * 8u + (g2 ^ (tid & 7u))] =
                sanitize_pack(pack_8f32_to_bf16_u4(&r0[g2 * 8u]));
            s_buf[tid * 8u + ((g2 + 4u) ^ (tid & 7u))] =
                sanitize_pack(pack_8f32_to_bf16_u4(&r1[g2 * 8u]));
          }
          fence_proxy_async_cta();
          bar_sync_epilogue();
          if (tid == 0u) {
            tma_store_1d(
                peer_slice + static_cast<uint64_t>(blk_base + sub) * kSubTilePacks, s_buf, 16384u);
          }
          ++epi_iter;
        }
      }
    }
    if (tid == 0u) tma_store_wait_read<0>();
  }

  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(tmem_base);

  uint4* const out_base = reinterpret_cast<uint4*>(p.out);
  const uint32_t r_off0 = tid >> 3;
  const uint32_t col_v = tid & 7u;
  const uint32_t rx_tid = (r_off0 << 3) | (col_v ^ (r_off0 & 7u));
  for (uint32_t blk = blockIdx.x; blk < p.n_sub64; blk += gridDim.x) {
    const uint32_t out_col_pack = blk * 8u + col_v;
    const uint4* const blk_rx = ctx.cur_local + static_cast<uint64_t>(blk) * kSubTilePacks;
    if ((out_col_pack << 3) < p.N) {
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t row = r_off0 + q * 32u;
        const uint32_t idx = rx_tid + q * 256u;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t pending = (1u << kWorldSize) - 1u;
        while (pending != 0u) {
#pragma unroll
          for (int src = 0; src < kWorldSize; ++src) {
            if (pending & (1u << src)) {
              const uint4 v = ld_vol_u32x4(
                  blk_rx + static_cast<uint64_t>(src) * p.slice_packs + idx);
              if (!is_dirty_pack(v)) {
                unpack_bf16_u4_add(acc, v);
                pending ^= (1u << src);
              }
            }
          }
        }
        st_cs_u32x4(
            out_base + static_cast<uint64_t>(row) * n_packs + out_col_pack,
            pack_8f32_to_bf16_u4(acc));
      }
    }
  }
  if (tid == 0u) tma_store_wait_all();
  finish_direct_ctx(p, ctx, static_cast<uint32_t>(static_cast<uint64_t>(kWorldSize) * p.slice_packs));
}

// ---------------------------------------------------------------------------
// Kernel Family 2B: P == 64 Dual-Rank 1-SM Direct 3-Stage Lamport (128x256x64)
// ---------------------------------------------------------------------------

template <uint32_t kStages>
constexpr size_t smem_direct_dual64() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + 256u) * size_t(kBK) * 2u;
  constexpr size_t kEpi = 2u * 128u * 64u * 2u;  // 32 KiB double-buffered TMA staging
  return 1024u + ((kPipe + kEpi + 1023u) & ~size_t(1023u));
}

template <int kWorldSize, uint32_t kStages>
__global__ __launch_bounds__(kBlockThreads, 1) void gemm_rs_direct_dual64_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmRsParams p) {
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 256u;
  constexpr uint32_t kEpiStages = 2u;
  constexpr uint32_t kTmemCols = kEpiStages * kBN;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN >> 3) << 17) | ((kBM >> 4) << 24);
  constexpr uint32_t kABytes = kBM * kBK * 2u;
  constexpr uint32_t kBBytes = kBN * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kEpiStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kEpiStages);
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + size_t(kStages) * size_t(kStageStride));

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t cta_id = blockIdx.x;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (wid == 1u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kEpiStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  pdl_wait();
  const DirectCtx ctx = enter_direct_ctx(p);
  const uint32_t tmem_base = *tmem_base_smem;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
  const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);
  constexpr uint32_t kPairs = static_cast<uint32_t>(kWorldSize) / 2u;
  const uint32_t tiles = kPairs * p.n_tiles;
  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t iter = 0u;

  if (wid == 4u) {
    if (elect_one()) {
      for (uint32_t g = cta_id; g < tiles; g += gridDim.x) {
        const uint32_t n_tile = g / kPairs;
        const uint32_t pair_idx = (g - n_tile * kPairs + n_tile) % kPairs;
        const uint32_t dst_pair = (pair_idx + (p.rank >> 1)) % kPairs;
        const int32_t a_row = static_cast<int32_t>(dst_pair * 128u);
        const int32_t b_row = static_cast<int32_t>(n_tile * kBN);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
          uint8_t* const sa = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          mbar_expect_tx_cta(&full_mbar[st], kStageStride);
          tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
          tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      for (uint32_t g = cta_id; g < tiles; g += gridDim.x, ++iter) {
        const uint32_t acc_s = iter & 1u;
        const uint32_t acc_ph = (iter >> 1) & 1u;
        if (iter >= kEpiStages) {
          mbar_wait_sleep_cta(&tmem_empty_mbar[acc_s], acc_ph ^ 1u);
          tc_fence_after();
        }
        const uint32_t tmem_d = tmem_base + acc_s * kBN;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], ph);
          tc_fence_after();
          const uint32_t da_lo = base_a + st * (kStageStride >> 4);
          const uint32_t db_lo = base_b + st * (kStageStride >> 4);
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            tc_umma_1cta<kIdesc>(
                tmem_d,
                pack_sw128_desc(da_lo + ks * 2u),
                pack_sw128_desc(db_lo + ks * 2u),
                (kt == 0u && ks == 0u) ? 0u : 1u);
          }
          tc_commit_1cta(&empty_mbar[st]);
          if (kt + 1u == num_k_tiles) tc_commit_1cta(&tmem_full_mbar[acc_s]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
    }
  } else if (wid < 4u) {
    uint32_t epi_iter = 0u;
    for (uint32_t g = cta_id; g < tiles; g += gridDim.x, ++iter) {
      const uint32_t n_tile = g / kPairs;
      const uint32_t pair_idx = (g - n_tile * kPairs + n_tile) % kPairs;
      const uint32_t dst_pair = (pair_idx + (p.rank >> 1)) % kPairs;
      const uint32_t dst_r0 = dst_pair * 2u;
      const uint32_t dst_r1 = dst_r0 + 1u;
      const uint64_t peer0 = select_peer_ptr_by_rank<kWorldSize>(p, dst_r0);
      const uint64_t peer1 = select_peer_ptr_by_rank<kWorldSize>(p, dst_r1);
      uint4* const slice0 = reinterpret_cast<uint4*>(peer0) + ctx.cur_off +
                            static_cast<uint64_t>(p.rank) * p.slice_packs;
      uint4* const slice1 = reinterpret_cast<uint4*>(peer1) + ctx.cur_off +
                            static_cast<uint64_t>(p.rank) * p.slice_packs;
      const uint32_t acc_s = iter & 1u;
      const uint32_t acc_ph = (iter >> 1) & 1u;
      mbar_wait_sleep_cta(&tmem_full_mbar[acc_s], acc_ph);
      tc_fence_after();
      const uint32_t tmem_d = tmem_base + acc_s * kBN;
      const uint32_t blk_base = n_tile * 4u;
#pragma unroll
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        float r0[32], r1[32];
        tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
        tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
        if (sub == 3u) {
          tc_fence_before();
          bar_sync_epilogue();
          if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[acc_s]);
        }
        if ((blk_base + sub) < p.n_sub64) {
          if (tid == 0u) tma_store_wait_read<1>();
          bar_sync_epilogue();
          uint4* const s_buf = s_epi + (epi_iter & 1u) * kSubTilePacks;
#pragma unroll
          for (uint32_t g2 = 0u; g2 < 4u; ++g2) {
            s_buf[tid * 8u + (g2 ^ (tid & 7u))] =
                sanitize_pack(pack_8f32_to_bf16_u4(&r0[g2 * 8u]));
            s_buf[tid * 8u + ((g2 + 4u) ^ (tid & 7u))] =
                sanitize_pack(pack_8f32_to_bf16_u4(&r1[g2 * 8u]));
          }
          fence_proxy_async_cta();
          bar_sync_epilogue();
          if (tid == 0u) {
            const uint64_t boff = static_cast<uint64_t>(blk_base + sub) * kHalfSubPacks;
            tma_store_1d_pair_8k(slice0 + boff, s_buf, slice1 + boff, s_buf + kHalfSubPacks);
          }
          ++epi_iter;
        }
      }
    }
    if (tid == 0u) tma_store_wait_read<0>();
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);

  uint4* const out_base = reinterpret_cast<uint4*>(p.out);
  const uint32_t r_off0 = tid >> 3;
  const uint32_t col_v = tid & 7u;
  const uint32_t rx_tid = (r_off0 << 3) | (col_v ^ (r_off0 & 7u));
  for (uint32_t blk = blockIdx.x; blk < p.n_sub64; blk += gridDim.x) {
    const uint32_t out_col_pack = blk * 8u + col_v;
    const uint4* const blk_rx = ctx.cur_local + static_cast<uint64_t>(blk) * kHalfSubPacks;
    if ((out_col_pack << 3) < p.N) {
#pragma unroll
      for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t row = r_off0 + q * 32u;
        const uint32_t idx = rx_tid + q * 256u;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t pending = (1u << kWorldSize) - 1u;
        while (pending != 0u) {
#pragma unroll
          for (int src = 0; src < kWorldSize; ++src) {
            if (pending & (1u << src)) {
              const uint4 v = ld_vol_u32x4(
                  blk_rx + static_cast<uint64_t>(src) * p.slice_packs + idx);
              if (!is_dirty_pack(v)) {
                unpack_bf16_u4_add(acc, v);
                pending ^= (1u << src);
              }
            }
          }
        }
        st_cs_u32x4(
            out_base + static_cast<uint64_t>(row) * n_packs + out_col_pack,
            pack_8f32_to_bf16_u4(acc));
      }
    }
  }
  if (tid == 0u) tma_store_wait_all();
  finish_direct_ctx(p, ctx, static_cast<uint32_t>(static_cast<uint64_t>(kWorldSize) * p.slice_packs));
}

// ---------------------------------------------------------------------------
// Kernel Family 3: Persistent 1-SM `cta_group::1` (128_M x 128_N x 64_K)
// ---------------------------------------------------------------------------

template <uint32_t kStages>
constexpr size_t smem_1sm_128m() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + 128u) * size_t(kBK) * 2u;
  constexpr size_t kEpi = 2u * 128u * 64u * 2u;  // 32 KiB double-buffered TMA staging
  return 1024u + ((kPipe + kEpi + 1023u) & ~size_t(1023u));
}

template <int kWorldSize, uint32_t kStages>
__global__ __launch_bounds__(kBlockThreads, 1) void gemm_rs_1sm_128m_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmRsParams p) {
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kEpiStages = 2u;
  constexpr uint32_t kTmemCols = kEpiStages * kBN;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN >> 3) << 17) | ((kBM >> 4) << 24);
  constexpr uint32_t kABytes = kBM * kBK * 2u;
  constexpr uint32_t kBBytes = kBN * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kEpiStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kEpiStages);
  uint32_t* s_is_last = tmem_base_smem + 1u;
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + size_t(kStages) * size_t(kStageStride));

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t cta_id = blockIdx.x;
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (wid == 1u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kEpiStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  pdl_wait();
  const uint32_t prev_ep = ld_acq_gpu_u32(&p.epochs[5]);
  const uint32_t last_was_large = ld_acq_gpu_u32(&p.epochs[6]);
  const uint32_t ep_base = prev_ep + 1u;
  if (last_was_large == 0u) {
    gemm_rs_enter_from_direct<kWorldSize>(p, flag_off, ep_base);
  }

  const uint32_t tmem_base = *tmem_base_smem;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
  const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);

  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t iter = 0u;

  for (uint32_t c = 0u; c < p.num_chunks; ++c) {
    const uint32_t slot = c % p.num_slots;
    const uint32_t ep_c = ep_base + c;
    const uint32_t row_beg = c * p.m_chunk;
    const uint32_t m_rem = p.P - row_beg;
    const uint32_t m_chunk_rows = (m_rem < p.m_chunk) ? m_rem : p.m_chunk;
    const uint32_t active_m_tiles = div_ceil_u32(m_chunk_rows, kBM);
    const uint32_t tiles_in_chunk =
        static_cast<uint32_t>(kWorldSize) * active_m_tiles * p.n_tiles;

    if (wid == 6u) {
      if (c == 0u && last_was_large != 0u) {
        async_verify_prev_credits_warp6<kWorldSize>(p, flag_off, prev_ep, ep_base, gridDim.x);
      }
    } else if (wid == 4u) {
      if (elect_one()) {
        for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
             tile_in_chunk += gridDim.x) {
          uint32_t dst_step, dst_rank, m_tile, n_tile;
          decode_chunk_tile<kWorldSize>(
              tile_in_chunk, active_m_tiles, p.n_tiles, c, p.rank,
              dst_step, dst_rank, m_tile, n_tile);
          const int32_t a_row = static_cast<int32_t>(dst_rank * p.P + row_beg + m_tile * kBM);
          const int32_t b_row = static_cast<int32_t>(n_tile * kBN);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sa = pipe_base + st * kStageStride;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            mbar_expect_tx_cta(&full_mbar[st], kStageStride);
            tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
            tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid == 5u) {
      if (elect_one()) {
        for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
             tile_in_chunk += gridDim.x, ++iter) {
          const uint32_t acc_s = iter & 1u;
          const uint32_t acc_ph = (iter >> 1) & 1u;
          if (iter >= kEpiStages) {
            mbar_wait_sleep_cta(&tmem_empty_mbar[acc_s], acc_ph ^ 1u);
            tc_fence_after();
          }
          const uint32_t tmem_d = tmem_base + acc_s * kBN;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t da_lo = base_a + st * (kStageStride >> 4);
            const uint32_t db_lo = base_b + st * (kStageStride >> 4);
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              tc_umma_1cta<kIdesc>(
                  tmem_d,
                  pack_sw128_desc(da_lo + ks * 2u),
                  pack_sw128_desc(db_lo + ks * 2u),
                  (kt == 0u && ks == 0u) ? 0u : 1u);
            }
            tc_commit_1cta(&empty_mbar[st]);
            if (kt + 1u == num_k_tiles) tc_commit_1cta(&tmem_full_mbar[acc_s]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid < 4u) {
      bool checked_chunk_gate = false;
      uint32_t epi_iter = 0u;
      for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
           tile_in_chunk += gridDim.x, ++iter) {
        uint32_t dst_step, dst_rank, m_tile, n_tile;
        decode_chunk_tile<kWorldSize>(
            tile_in_chunk, active_m_tiles, p.n_tiles, c, p.rank,
            dst_step, dst_rank, m_tile, n_tile);
        const uint32_t acc_s = iter & 1u;
        const uint32_t acc_ph = (iter >> 1) & 1u;
        mbar_wait_sleep_cta(&tmem_full_mbar[acc_s], acc_ph);
        tc_fence_after();

        if (!checked_chunk_gate) {
          if (c == 0u && last_was_large != 0u) {
            if (tid == 0u) {
              while (ld_acq_gpu_u32(&p.local_ws[kWsEnterPhase]) != ep_base) {
              }
            }
            bar_sync_epilogue();
          } else if (c >= p.num_slots) {
            if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
              const uint32_t need_ep = ep_base + (c - p.num_slots);
              const uint32_t peer = ring_peer<kWorldSize>(p.rank, tid);
              const uint32_t* cflag =
                  large_flag_ptr(p.peer_ptrs[0] + flag_off, 1u + slot, 16u + peer);
              while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - need_ep) < 0) {
              }
            }
            bar_sync_epilogue();
          }
          checked_chunk_gate = true;
        }

        const uint32_t cta_m_off = m_tile * kBM;
        const uint32_t m_rows_this_cta =
            (m_chunk_rows - cta_m_off < kBM) ? (m_chunk_rows - cta_m_off) : kBM;
        const uint32_t tmem_d = tmem_base + acc_s * kBN;

        if (dst_step != 0u) {
          const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, dst_step);
          const uint32_t slot_on_dst = (p.rank < dst_rank) ? p.rank : (p.rank - 1u);
          uint4* const peer_slice = reinterpret_cast<uint4*>(peer_base) +
                                    static_cast<uint64_t>(slot) * p.slot_packs +
                                    static_cast<uint64_t>(slot_on_dst) * p.slice_packs;
          const uint32_t blk_base = m_tile * p.n_sub64 + n_tile * 2u;
#pragma unroll
          for (uint32_t sub = 0u; sub < 2u; ++sub) {
            float r0[32], r1[32];
            tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
            tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
            if (sub == 1u) {
              tc_fence_before();
              bar_sync_epilogue();
              if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[acc_s]);
            }
            if ((n_tile * 2u + sub) < p.n_sub64) {
              emit_128x64_remote_tma(
                  s_epi, epi_iter, r0, r1,
                  peer_slice + static_cast<uint64_t>(blk_base + sub) * kSubTilePacks);
            }
          }
        } else {
          uint4* const out_row0 =
              reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg + cta_m_off) * n_packs;
          const uint32_t n_pack_tile = (n_tile * kBN) >> 3;
#pragma unroll
          for (uint32_t sub = 0u; sub < 2u; ++sub) {
            float r0[32], r1[32];
            tc_ld_32x32b_x32(tmem_d + sub * 64u, r0);
            tc_ld_32x32b_x32(tmem_d + sub * 64u + 32u, r1);
            if (sub == 1u) {
              tc_fence_before();
              bar_sync_epilogue();
              if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[acc_s]);
            }
            emit_128x64_local_out(
                s_epi, epi_iter, r0, r1, out_row0, n_packs,
                n_pack_tile + sub * 8u, m_rows_this_cta, p.N);
          }
        }
      }
      if (tid == 0u) tma_store_wait_all();
    }

    finish_chunk_send_and_wait_rx<kWorldSize>(p, flag_off, slot, ep_c);
    reduce_chunk_swiz128_pipe<kWorldSize>(p, c, slot, blockIdx.x, gridDim.x);
    finish_chunk_reduce_credit<kWorldSize>(p, flag_off, c, slot, ep_c);
  }

  __syncthreads();
  if (wid == 0u) {
    tmem_dealloc_1cta<kTmemCols>(tmem_base);
  }
  gemm_rs_exit_sync<kWorldSize>(p, flag_off, ep_base, s_is_last);
}

// ---------------------------------------------------------------------------
// Kernel Family 4: Persistent 1-SM Swapped `cta_group::1` (128_N x {16,64}_M x 64_K)
// ---------------------------------------------------------------------------

template <uint32_t kBM_P, uint32_t kStages>
constexpr size_t smem_1sm_swapped() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBM_P) * size_t(kBK) * 2u;
  constexpr size_t kEpi = size_t(kBM_P) * 136u * 2u;
  return 1024u + ((kPipe + kEpi + 1023u) & ~size_t(1023u));
}

template <int kWorldSize, uint32_t kBM_P, uint32_t kStages>
__global__ __launch_bounds__(kBlockThreads, 1) void gemm_rs_1sm_swapped_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a,
    GemmRsParams p) {
  static_assert(kBM_P == 16u || kBM_P == 64u);
  constexpr uint32_t kBN_N = 128u;
  constexpr uint32_t kEpiStages = 2u;
  constexpr uint32_t kTmemCols = kEpiStages * kBM_P;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBM_P >> 3) << 17) | ((kBN_N >> 4) << 24);
  constexpr uint32_t kBBytes = kBN_N * kBK * 2u;
  constexpr uint32_t kABytes = kBM_P * kBK * 2u;
  constexpr uint32_t kStageStride = kBBytes + kABytes;
  constexpr uint32_t kEpiRowStride = 136u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kEpiStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kEpiStages);
  uint32_t* s_is_last = tmem_base_smem + 1u;
  uint8_t* pipe_base = smem_raw + 1024u;
  __nv_bfloat16* s_epi =
      reinterpret_cast<__nv_bfloat16*>(pipe_base + size_t(kStages) * size_t(kStageStride));

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t cta_id = blockIdx.x;
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (wid == 1u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kEpiStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  pdl_wait();
  const uint32_t prev_ep = ld_acq_gpu_u32(&p.epochs[5]);
  const uint32_t last_was_large = ld_acq_gpu_u32(&p.epochs[6]);
  const uint32_t ep_base = prev_ep + 1u;
  if (last_was_large == 0u) {
    gemm_rs_enter_from_direct<kWorldSize>(p, flag_off, ep_base);
  }

  const uint32_t tmem_base = *tmem_base_smem;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base));
  const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base) + kBBytes);

  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t iter = 0u;

  for (uint32_t c = 0u; c < p.num_chunks; ++c) {
    const uint32_t slot = c % p.num_slots;
    const uint32_t ep_c = ep_base + c;
    const uint32_t row_beg = c * p.m_chunk;
    const uint32_t m_rem = p.P - row_beg;
    const uint32_t m_rows = (m_rem < p.m_chunk) ? m_rem : p.m_chunk;
    const uint32_t tiles_in_chunk = static_cast<uint32_t>(kWorldSize) * p.n_tiles;

    if (wid == 6u) {
      if (c == 0u && last_was_large != 0u) {
        async_verify_prev_credits_warp6<kWorldSize>(p, flag_off, prev_ep, ep_base, gridDim.x);
      }
    } else if (wid == 4u) {
      if (elect_one()) {
        for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
             tile_in_chunk += gridDim.x) {
          uint32_t dst_step, dst_rank, m_tile, n_tile;
          decode_chunk_tile<kWorldSize>(
              tile_in_chunk, 1u, p.n_tiles, c, p.rank, dst_step, dst_rank, m_tile, n_tile);
          const int32_t b_row = static_cast<int32_t>(n_tile * kBN_N);
          const int32_t a_row = static_cast<int32_t>(dst_rank * p.P + row_beg);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sb = pipe_base + st * kStageStride;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            mbar_expect_tx_cta(&full_mbar[st], kStageStride);
            tma_1cta(sb, &tma_b, kc, b_row, &full_mbar[st]);
            tma_1cta(sb + kBBytes, &tma_a, kc, a_row, &full_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid == 5u) {
      if (elect_one()) {
        for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
             tile_in_chunk += gridDim.x, ++iter) {
          const uint32_t acc_s = iter & 1u;
          const uint32_t acc_ph = (iter >> 1) & 1u;
          if (iter >= kEpiStages) {
            mbar_wait_sleep_cta(&tmem_empty_mbar[acc_s], acc_ph ^ 1u);
            tc_fence_after();
          }
          const uint32_t tmem_d = tmem_base + acc_s * kBM_P;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t db_lo = base_b + st * (kStageStride >> 4);
            const uint32_t da_lo = base_a + st * (kStageStride >> 4);
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              tc_umma_1cta<kIdesc>(
                  tmem_d,
                  pack_sw128_desc(db_lo + ks * 2u),
                  pack_sw128_desc(da_lo + ks * 2u),
                  (kt == 0u && ks == 0u) ? 0u : 1u);
            }
            tc_commit_1cta(&empty_mbar[st]);
            if (kt + 1u == num_k_tiles) tc_commit_1cta(&tmem_full_mbar[acc_s]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid < 4u) {
      bool checked_chunk_gate = false;
      for (uint32_t tile_in_chunk = cta_id; tile_in_chunk < tiles_in_chunk;
           tile_in_chunk += gridDim.x, ++iter) {
        uint32_t dst_step, dst_rank, m_tile, n_tile;
        decode_chunk_tile<kWorldSize>(
            tile_in_chunk, 1u, p.n_tiles, c, p.rank, dst_step, dst_rank, m_tile, n_tile);
        const uint32_t acc_s = iter & 1u;
        const uint32_t acc_ph = (iter >> 1) & 1u;
        mbar_wait_sleep_cta(&tmem_full_mbar[acc_s], acc_ph);
        tc_fence_after();

        if (!checked_chunk_gate) {
          if (c == 0u && last_was_large != 0u) {
            if (tid == 0u) {
              while (ld_acq_gpu_u32(&p.local_ws[kWsEnterPhase]) != ep_base) {
              }
            }
            bar_sync_epilogue();
          } else if (c >= p.num_slots) {
            if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
              const uint32_t need_ep = ep_base + (c - p.num_slots);
              const uint32_t peer = ring_peer<kWorldSize>(p.rank, tid);
              const uint32_t* cflag =
                  large_flag_ptr(p.peer_ptrs[0] + flag_off, 1u + slot, 16u + peer);
              while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - need_ep) < 0) {
              }
            }
            bar_sync_epilogue();
          }
          checked_chunk_gate = true;
        }

        const uint32_t tmem_d = tmem_base + acc_s * kBM_P;
        if constexpr (kBM_P == 16u) {
          float r[16];
          tc_ld_32x32b_x16(tmem_d, r);
          tc_fence_before();
          bar_sync_epilogue();
          if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[acc_s]);
#pragma unroll
          for (uint32_t m = 0u; m < 16u; ++m) {
            s_epi[m * kEpiRowStride + tid] = __float2bfloat16_rn(r[m]);
          }
        } else {
          float r0[32], r1[32];
          tc_ld_32x32b_x32(tmem_d, r0);
          tc_ld_32x32b_x32(tmem_d + 32u, r1);
          tc_fence_before();
          bar_sync_epilogue();
          if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[acc_s]);
#pragma unroll
          for (uint32_t m = 0u; m < 32u; ++m) {
            s_epi[m * kEpiRowStride + tid] = __float2bfloat16_rn(r0[m]);
            s_epi[(32u + m) * kEpiRowStride + tid] = __float2bfloat16_rn(r1[m]);
          }
        }
        bar_sync_epilogue();

        uint4* dst_base;
        if (dst_step == 0u) {
          dst_base = reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg) * n_packs;
        } else {
          const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, dst_step);
          const uint32_t slot_on_dst = (p.rank < dst_rank) ? p.rank : (p.rank - 1u);
          dst_base = reinterpret_cast<uint4*>(peer_base) +
                     static_cast<uint64_t>(slot) * p.slot_packs +
                     static_cast<uint64_t>(slot_on_dst) * p.slice_packs;
        }
        const uint32_t row_w = tid >> 4;
        const uint32_t col_v = tid & 15u;
        const uint32_t n_pack_tile = (n_tile * kBN_N) >> 3;
        if (((n_pack_tile + col_v) << 3) < p.N) {
#pragma unroll
          for (uint32_t row = row_w; row < kBM_P; row += 8u) {
            if (row < m_rows) {
              const uint4 v =
                  *reinterpret_cast<const uint4*>(&s_epi[row * kEpiRowStride + col_v * 8u]);
              st_g_u32x4(
                  dst_base + static_cast<uint64_t>(row) * n_packs + n_pack_tile + col_v, v);
            }
          }
        }
        bar_sync_epilogue();
      }
    }

    finish_chunk_send_and_wait_rx<kWorldSize>(p, flag_off, slot, ep_c);
    reduce_chunk_rowmajor<kWorldSize>(p, c, slot);
    finish_chunk_reduce_credit<kWorldSize>(p, flag_off, c, slot, ep_c);
  }

  __syncthreads();
  if (wid == 0u) {
    tmem_dealloc_1cta<kTmemCols>(tmem_base);
  }
  gemm_rs_exit_sync<kWorldSize>(p, flag_off, ep_base, s_is_last);
}

// ---------------------------------------------------------------------------
// Host Helpers & Pure Geometric Dispatch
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
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, uint32_t box_rows) {
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(cols_k) * 2ull};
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

// Configure continuous 2-SM chunk plan (`m_chunk = 256`, up to 4-slot chunk ring in stages 0+1).
inline void configure_2sm_chunk_plan(
    GemmRsParams& p,
    uint64_t avail_bytes,
    int64_t world_size,
    uint32_t bn,
    uint32_t total_clusters) {
  const uint64_t w_rem = static_cast<uint64_t>(world_size - 1);
  p.n_sub64 = div_ceil_u32(p.N, 64u);
  p.n_tiles = div_ceil_u32(p.N, bn);
  const uint64_t bm_bytes = 2ull * static_cast<uint64_t>(p.n_sub64) * 16384ull;
  const uint64_t slot_bytes = w_rem * bm_bytes;
  TVM_FFI_ICHECK_LE(slot_bytes, avail_bytes);

  p.m_chunk = 256u;
  p.m_tiles_per_chunk = 1u;
  p.last_m_tiles = 1u;
  p.num_chunks = div_ceil_u32(p.P, 256u);
  uint32_t slots = static_cast<uint32_t>(avail_bytes / slot_bytes);
  if (slots > kMaxSlots) slots = kMaxSlots;
  if (slots > p.num_chunks) slots = p.num_chunks;
  p.num_slots = (slots >= 1u) ? slots : 1u;
  p.slice_packs = bm_bytes / 16ull;
  p.slot_packs = slot_bytes / 16ull;

  uint32_t red_clusters = 0u;
  if (p.num_chunks >= 2u && total_clusters >= 16u) {
    const uint32_t cap = total_clusters / 4u;
    red_clusters = (kOptRedClusters < cap) ? kOptRedClusters : cap;
  }
  p.gemm_clusters = total_clusters - red_clusters;
}

// Configure 1-SM 128_M tiled chunk plan.
inline void configure_1sm_128m_chunk_plan(
    GemmRsParams& p, uint64_t avail_bytes, int64_t world_size) {
  const uint64_t w_rem = static_cast<uint64_t>(world_size - 1);
  p.n_sub64 = div_ceil_u32(p.N, 64u);
  p.n_tiles = div_ceil_u32(p.N, 128u);
  const uint64_t strip_bytes = static_cast<uint64_t>(p.n_sub64) * 16384ull;
  const uint32_t p_m_tiles = div_ceil_u32(p.P, 128u);
  const uint64_t full_slice_bytes = static_cast<uint64_t>(p_m_tiles) * strip_bytes;

  if (w_rem * full_slice_bytes <= avail_bytes) {
    p.m_chunk = p.P;
    p.num_chunks = 1u;
    p.num_slots = 1u;
    p.m_tiles_per_chunk = p_m_tiles;
    p.last_m_tiles = p_m_tiles;
    p.slice_packs = full_slice_bytes / 16ull;
    p.slot_packs = (w_rem * full_slice_bytes) / 16ull;
    return;
  }

  const uint64_t slot_bytes = w_rem * strip_bytes;
  TVM_FFI_ICHECK_LE(slot_bytes, avail_bytes);
  p.m_chunk = 128u;
  p.m_tiles_per_chunk = 1u;
  p.last_m_tiles = 1u;
  p.num_chunks = p_m_tiles;
  uint32_t slots = static_cast<uint32_t>(avail_bytes / slot_bytes);
  if (slots > kMaxSlots) slots = kMaxSlots;
  if (slots > p.num_chunks) slots = p.num_chunks;
  p.num_slots = (slots >= 1u) ? slots : 1u;
  p.slice_packs = strip_bytes / 16ull;
  p.slot_packs = slot_bytes / 16ull;
}

// Configure row-major chunk plan for Small-P Swapped kernel (kBM_P in {16, 64}).
inline void configure_rowmajor_chunk_plan(
    GemmRsParams& p, uint64_t avail_bytes, int64_t world_size, uint32_t bm_p) {
  const uint64_t w_rem = static_cast<uint64_t>(world_size - 1);
  uint32_t max_rows = bm_p;
  while (max_rows > 1u) {
    if (w_rem * align_up_256(static_cast<uint64_t>(max_rows) * p.N * 2ull) <= avail_bytes) break;
    max_rows >>= 1;
  }
  if (w_rem * align_up_256(static_cast<uint64_t>(max_rows) * p.N * 2ull) > avail_bytes) {
    max_rows = static_cast<uint32_t>(
        avail_bytes / (w_rem * align_up_256(static_cast<uint64_t>(p.N) * 2ull)));
  }
  TVM_FFI_ICHECK_GE(max_rows, 1u)
      << "gemm_reduce_scatter: comm_buf.stage_bytes too small to hold a single row";

  p.m_chunk = (p.P < max_rows) ? p.P : max_rows;
  p.num_chunks = div_ceil_u32(p.P, p.m_chunk);
  const uint64_t slice_bytes = align_up_256(static_cast<uint64_t>(p.m_chunk) * p.N * 2ull);
  const uint64_t slot_bytes = w_rem * slice_bytes;
  uint32_t slots = static_cast<uint32_t>(avail_bytes / slot_bytes);
  if (slots > kMaxSlots) slots = kMaxSlots;
  if (slots > p.num_chunks) slots = p.num_chunks;
  p.num_slots = (slots >= 1u) ? slots : 1u;
  p.slice_packs = slice_bytes / 16ull;
  p.slot_packs = slot_bytes / 16ull;
  p.m_tiles_per_chunk = 1u;
  p.last_m_tiles = 1u;
  p.n_tiles = div_ceil_u32(p.N, 128u);
  p.n_sub64 = div_ceil_u32(p.N, 64u);
}

template <uint32_t kBit, bool kCluster2, typename KernelFn>
inline void launch_gemm_rs_kernel(
    int dev_id,
    KernelFn kfn,
    uint32_t grid_x,
    size_t smem,
    cudaStream_t stream,
    const CUtensorMap& tma0,
    const CUtensorMap& tma1,
    const GemmRsParams& p) {
  ensure_dynamic_smem<kBit>(dev_id, kfn, smem);

  cudaLaunchAttribute attrs[2]{};
  int num_attrs = 0;
  if constexpr (kCluster2) {
    attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim = {2u, 1u, 1u};
    ++num_attrs;
  }
  attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
  ++num_attrs;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(kBlockThreads, 1u, 1u);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = num_attrs;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma0, tma1, p));
}

template <int kWorldSize, uint32_t kBN_N, uint32_t kStages, uint32_t kBit>
inline void launch_2sm_impl(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  const uint32_t total_clusters = sm_count >> 1;
  configure_2sm_chunk_plan(p, 2ull * p.stage_packs * 16ull, kWorldSize, kBN_N, total_clusters);
  const CUtensorMap tma_a =
      make_bf16_tma_2d(a_ptr, p.K, static_cast<uint32_t>(kWorldSize) * p.P, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, kBN_N / 2u);
  launch_gemm_rs_kernel<kBit, true>(
      dev_id, gemm_rs_2sm_kernel<kWorldSize, kBN_N, kStages>,
      total_clusters * 2u, smem_2sm_gemm_rs<kBN_N, kStages>(), stream, tma_a, tma_b, p);
}

template <int kWorldSize, uint32_t kStages, uint32_t kBit>
inline void launch_direct_dual128_impl(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  const uint32_t total_clusters = sm_count >> 1;
  p.n_sub64 = div_ceil_u32(p.N, 64u);
  p.n_tiles = div_ceil_u32(p.N, 256u);
  p.slice_packs = static_cast<uint64_t>(p.n_sub64) * kSubTilePacks;
  const CUtensorMap tma_a =
      make_bf16_tma_2d(a_ptr, p.K, static_cast<uint32_t>(kWorldSize) * p.P, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, 128u);
  launch_gemm_rs_kernel<kBit, true>(
      dev_id, gemm_rs_direct_dual128_2sm_kernel<kWorldSize, kStages>,
      total_clusters * 2u, smem_2sm_gemm_rs<256u, kStages>(), stream, tma_a, tma_b, p);
}

template <int kWorldSize, uint32_t kStages, uint32_t kBit>
inline void launch_direct_dual64_impl(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  p.n_sub64 = div_ceil_u32(p.N, 64u);
  p.n_tiles = div_ceil_u32(p.N, 256u);
  p.slice_packs = static_cast<uint64_t>(p.n_sub64) * kHalfSubPacks;
  const CUtensorMap tma_a =
      make_bf16_tma_2d(a_ptr, p.K, static_cast<uint32_t>(kWorldSize) * p.P, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, 256u);
  launch_gemm_rs_kernel<kBit, false>(
      dev_id, gemm_rs_direct_dual64_kernel<kWorldSize, kStages>,
      sm_count, smem_direct_dual64<kStages>(), stream, tma_a, tma_b, p);
}

template <int kWorldSize, uint32_t kStages, uint32_t kBit>
inline void launch_1sm_128m_impl(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  configure_1sm_128m_chunk_plan(p, 2ull * p.stage_packs * 16ull, kWorldSize);
  const CUtensorMap tma_a =
      make_bf16_tma_2d(a_ptr, p.K, static_cast<uint32_t>(kWorldSize) * p.P, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, 128u);
  launch_gemm_rs_kernel<kBit, false>(
      dev_id, gemm_rs_1sm_128m_kernel<kWorldSize, kStages>,
      sm_count, smem_1sm_128m<kStages>(), stream, tma_a, tma_b, p);
}

template <int kWorldSize, uint32_t kBM_P, uint32_t kStages, uint32_t kBit>
inline void launch_1sm_swapped_impl(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams p,
    uint32_t sm_count,
    cudaStream_t stream) {
  configure_rowmajor_chunk_plan(p, 2ull * p.stage_packs * 16ull, kWorldSize, kBM_P);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_a =
      make_bf16_tma_2d(a_ptr, p.K, static_cast<uint32_t>(kWorldSize) * p.P, kBM_P);
  launch_gemm_rs_kernel<kBit, false>(
      dev_id, gemm_rs_1sm_swapped_kernel<kWorldSize, kBM_P, kStages>,
      sm_count, smem_1sm_swapped<kBM_P, kStages>(), stream, tma_b, tma_a, p);
}

template <int kWorldSize, uint32_t kBitBase>
inline void dispatch_for_world(
    int dev_id,
    const void* a_ptr,
    const void* b_ptr,
    GemmRsParams& p,
    uint32_t sm_count,
    cudaStream_t stream) {
  const uint64_t stage_bytes = p.stage_packs * 16ull;
  const uint64_t avail_bytes = 2ull * stage_bytes;
  const uint64_t w64 = static_cast<uint64_t>(kWorldSize);
  const uint64_t w_rem = w64 - 1ull;
  const uint64_t n_sub64 = static_cast<uint64_t>(div_ceil_u32(p.N, 64u));
  const uint64_t strip128_bytes = n_sub64 * 16384ull;
  const uint64_t strip64_bytes = n_sub64 * 8192ull;

  const bool fits_256 = (w_rem * 2ull * strip128_bytes <= avail_bytes);
  const bool fits_128 = (w_rem * strip128_bytes <= avail_bytes);
  const bool fits_64_row = (w_rem * align_up_256(64ull * p.N * 2ull) <= avail_bytes);
  const bool fits_direct_128 = (w64 * strip128_bytes <= stage_bytes);
  const bool fits_direct_64 = (w64 * strip64_bytes <= stage_bytes);

  if (p.P >= 256u && fits_256 && sm_count >= 4u) {
    const uint32_t tiles_256 =
        div_ceil_u32(p.P, 256u) * static_cast<uint32_t>(kWorldSize) * div_ceil_u32(p.N, 256u);
    if (p.N >= 256u && tiles_256 >= (sm_count >> 1)) {
      launch_2sm_impl<kWorldSize, 256u, 5u, kBitBase + 0u>(
          dev_id, a_ptr, b_ptr, p, sm_count, stream);
    } else {
      launch_2sm_impl<kWorldSize, 128u, 6u, kBitBase + 1u>(
          dev_id, a_ptr, b_ptr, p, sm_count, stream);
    }
  } else if (p.P == 128u && fits_direct_128 && sm_count >= 4u) {
    launch_direct_dual128_impl<kWorldSize, 5u, kBitBase + 2u>(
        dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else if (p.P == 64u && fits_direct_64) {
    launch_direct_dual64_impl<kWorldSize, 4u, kBitBase + 3u>(
        dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else if (p.P > 64u && fits_128) {
    launch_1sm_128m_impl<kWorldSize, 5u, kBitBase + 4u>(
        dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else if (p.P > 16u && fits_64_row) {
    launch_1sm_swapped_impl<kWorldSize, 64u, 6u, kBitBase + 5u>(
        dev_id, a_ptr, b_ptr, p, sm_count, stream);
  } else {
    launch_1sm_swapped_impl<kWorldSize, 16u, 8u, kBitBase + 6u>(
        dev_id, a_ptr, b_ptr, p, sm_count, stream);
  }
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunGemmReduceScatter(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    tvm::ffi::TensorView local_ws,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes) {
  TVM_FFI_ICHECK(a.device().device_type == kDLCUDA && b.device().device_type == kDLCUDA &&
                 out.device().device_type == kDLCUDA);
  const int dev_id = a.device().device_id;
  TVM_FFI_ICHECK_EQ(b.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);
  TVM_FFI_ICHECK(is_bf16(a) && is_bf16(b) && is_bf16(out));
  TVM_FFI_ICHECK(a.ndim() == 2 && b.ndim() == 2 && out.ndim() == 2);
  TVM_FFI_ICHECK(a.IsContiguous() && b.IsContiguous() && out.IsContiguous());

  TVM_FFI_ICHECK(
      world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8)
      << "gemm_reduce_scatter supports world_size in {2, 4, 6, 8}, got " << world_size;
  TVM_FFI_ICHECK(rank >= 0 && rank < world_size);
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 && stage_bytes >= world_size * 16);

  const int64_t M_total = a.size(0);
  const int64_t K64 = a.size(1);
  const int64_t N64 = b.size(0);
  TVM_FFI_ICHECK_EQ(b.size(1), K64);
  TVM_FFI_ICHECK((M_total % world_size) == 0);
  const int64_t P64 = M_total / world_size;
  TVM_FFI_ICHECK_EQ(out.size(0), P64);
  TVM_FFI_ICHECK_EQ(out.size(1), N64);
  TVM_FFI_ICHECK(K64 >= 16 && (K64 % 16) == 0 && K64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(N64 >= 16 && (N64 % 16) == 0 && N64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(P64 >= 0 && M_total <= int64_t(INT32_MAX));

  TVM_FFI_ICHECK(peer_ptrs_cpu.device().device_type == kDLCPU && peer_ptrs_cpu.ndim() == 1 &&
                 peer_ptrs_cpu.IsContiguous() && peer_ptrs_cpu.size(0) == world_size);
  const DLDataType p_dt = peer_ptrs_cpu.dtype();
  TVM_FFI_ICHECK(p_dt.code == kDLInt && p_dt.bits == 64 && p_dt.lanes == 1);

  TVM_FFI_ICHECK(epochs.device().device_type == kDLCUDA && epochs.device().device_id == dev_id &&
                 epochs.ndim() == 1 && epochs.IsContiguous() && epochs.size(0) == 7);
  const DLDataType e_dt = epochs.dtype();
  TVM_FFI_ICHECK((e_dt.code == kDLInt || e_dt.code == kDLUInt) && e_dt.bits == 32 &&
                 e_dt.lanes == 1);

  TVM_FFI_ICHECK(local_ws.device().device_type == kDLCUDA &&
                 local_ws.device().device_id == dev_id && local_ws.ndim() == 1 &&
                 local_ws.IsContiguous() && local_ws.size(0) >= 64);
  const DLDataType w_dt = local_ws.dtype();
  TVM_FFI_ICHECK((w_dt.code == kDLInt || w_dt.code == kDLUInt) && w_dt.bits == 32 &&
                 w_dt.lanes == 1);

  if (P64 == 0) return;

  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u);

  GemmRsParams p{};
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  const int64_t* peers = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int64_t s = 0; s < world_size; ++s) {
    const int64_t r = (rank + s) % world_size;
    const uint64_t ptr = static_cast<uint64_t>(peers[r]);
    TVM_FFI_ICHECK(ptr != 0u && (ptr & 255u) == 0u);
    p.peer_ptrs[s] = ptr;
  }
  for (int64_t s = world_size; s < static_cast<int64_t>(kMaxWorldSize); ++s) {
    p.peer_ptrs[s] = 0u;
  }
  p.epochs = static_cast<uint32_t*>(epochs.data_ptr());
  p.local_ws = static_cast<uint32_t*>(local_ws.data_ptr());
  p.stage_packs = static_cast<uint64_t>(stage_bytes) / 16ull;
  p.P = static_cast<uint32_t>(P64);
  p.N = static_cast<uint32_t>(N64);
  p.K = static_cast<uint32_t>(K64);
  p.rank = static_cast<uint32_t>(rank);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  switch (world_size) {
    case 2: dispatch_for_world<2, 0u>(dev_id, a.data_ptr(), b.data_ptr(), p, sm_count, stream); break;
    case 4: dispatch_for_world<4, 7u>(dev_id, a.data_ptr(), b.data_ptr(), p, sm_count, stream); break;
    case 6: dispatch_for_world<6, 14u>(dev_id, a.data_ptr(), b.data_ptr(), p, sm_count, stream); break;
    case 8: dispatch_for_world<8, 21u>(dev_id, a.data_ptr(), b.data_ptr(), p, sm_count, stream); break;
    default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunGemmReduceScatter);
