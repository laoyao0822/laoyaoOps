// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused MXFP8 GEMM + ReduceScatter
// (`mxfp8_gemm_reduce_scatter`).
//
// Computes on rank r in {0..W-1} (W in {2, 4, 6, 8}):
//   out_r = bf16( sum_{src=0..W-1} bf16(dequant(a_q_src, a_sf_src)[r*P : (r+1)*P, :] @
//                                       dequant(b_q_src, b_sf_src)^T) )
// using SM100/SM103 `tcgen05` block-scaled MXFP8 (`E4M3FN` + `UE8M0` `SWIZZLE_32_4_4`, group=32)
// with FP32 accumulation in both `tcgen05` GEMM and cross-rank reduction, reusing
// `LamportCommBuffer` (3 * stage_bytes + 288 KiB large flags + 64 KiB MC flags + `epochs[7]`)
// so it freely interleaves with `lamport_all_gather`, `lamport_reduce_scatter`, and BF16
// `gemm_reduce_scatter` (Direct & Large, Eager & CUDA Graphs).
//
// Unified 3-Regime Direct 3-Stage Lamport Architecture (pure geometric dispatch, coop=0):
//   1. Small Decode (`M <= 64`, fits in 1 stage):
//      Swapped 1-SM `tcgen05` MXFP8 (`128_N x {16,32,48,64}_M`, `BK=128`, `kStages=8`,
//      conflict-free per-stage SF TMEM slots, prologue-unblocked TMA/MMA) +
//      Zero-Exit-Barrier Direct 3-Stage Lamport (CTA-major contiguous NVLink bursts).
//   2. Persistent Decode Single-Shot (`M > 64`, fits in `min(stage_bytes, 32 MiB)`):
//      10-warp persistent `tcgen05` MXFP8 (`2-SM 256x128 kStages=8` / `1-SM 128x128 kStages=6`,
//      `BK=128`, 3-stage TMEM accumulators + dedicated per-stage SF TMEM slots `384+st*8` with
//      zero WAR hazard) tiling `M_total = W*P` contiguously + ring-rotated `bid_m` + per-warp
//      zero-bank-conflict SMEM transpose -> 1024B coalesced `(bid_n, half)`-major NVLink P2P
//      bursts + High-MLP batched parallel-rank FP32 reduction + ZERO entry/exit barriers!
//   3. L2-Resident Multi-Chunk Direct 3-Stage Lamport (Prefill / Large, `> min(stage_bytes, 32 MiB)`):
//      Single-launch persistent `2-SM 256x128 kStages=8` / `1-SM 128x128 kStages=6` MXFP8 with
//      L2-resident `<= 32 MiB` chunks (`p_chunk = 256..512`), 128-row-aligned `gtile` tiling
//      (zero overhead for `P%128==0`, exact arbitrary `P`), Latin-Square `owner_rank` rotation,
//      1024B/warp coalesced NVLink P2P bursts, High-MLP batched FP32 reduction, local GPU-only
//      inter-chunk barrier (ZERO cross-GPU barriers, ZERO SHARP bottleneck, continuous TMA/MMA
//      cross-chunk prefetch, works identically for both `mc_base != 0` and `mc_base == 0`), plus
//      a compact P2P fallback when even 1 row exceeds `stage_bytes`.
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
constexpr uint32_t kBK = 128u;       // 128 FP8 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kSfAtomBytes = 512u;  // 128 rows x 4 K-groups (SWIZZLE_32_4_4)
constexpr uint32_t kSentinelU32 = 0x80000000u;

// Must match api/comm.py & gemm_rs.cu buffer layout:
constexpr uint32_t kLargeCtas = 96u;
constexpr uint32_t kLargeFlagsPerCta = 24u;
constexpr uint32_t kFlagStrideU32 = 32u;
constexpr uint64_t kLargeFlagBytes =
    static_cast<uint64_t>(kLargeCtas) * kLargeFlagsPerCta * kFlagStrideU32 * 4ull;  // 294,912 B

// Dedicated 64 KiB (16,384 int32s) MC flag region at offset `flag_base_bytes + kLargeFlagBytes`:
constexpr uint32_t kMcSlotFlagStride = 7680u;
constexpr uint32_t kMcSlotDone0Off = 16000u;
constexpr uint32_t kMcSlotDone1Off = 16032u;
constexpr uint32_t kMcEnterSyncOff = 16064u;
constexpr uint32_t kMcSlotNeed0Off = 16096u;
constexpr uint32_t kMcSlotNeed1Off = 16128u;
constexpr uint32_t kMcPingSlotOff = 16160u;
constexpr uint32_t kMcAsyncActiveOff = 16192u;

// Local self-resetting GPU workspace offsets (`local_ws[128]` uint32, zero-initialized):
constexpr uint32_t kWsLastLargeEp = 0u;
constexpr uint32_t kWsEnterCnt = 1u;
constexpr uint32_t kWsEnterGen = 2u;
constexpr uint32_t kWsChunkDone0 = 3u;
constexpr uint32_t kWsChunkDone1 = 4u;
constexpr uint32_t kWsExitDone = 5u;
constexpr uint32_t kWsDirectClearCnt = 6u;
constexpr uint32_t kWsDirectClearGen = 7u;
constexpr uint32_t kWsP2pEnterCnt = 8u;
constexpr uint32_t kWsP2pEnterPhase = 9u;
constexpr uint32_t kWsP2pExitCnt = 10u;
constexpr uint32_t kWsChunkBarCnt = 11u;
constexpr uint32_t kWsChunkBarGen = 12u;
constexpr uint32_t kWsP2pSentBase = 16u;     // [16..19]
constexpr uint32_t kWsP2pRedDoneBase = 24u;  // [24..27]

constexpr uint32_t kP2pMaxSlots = 4u;
constexpr uint32_t kSmallThreads = 192u;    // 4 epilogue/comm + 1 TMA + 1 MMA
constexpr uint32_t kP2pThreads = 192u;      // 4 epilogue + 1 TMA + 1 MMA (all 192 reduce)
constexpr uint32_t kPersistThreads = 320u;  // 4 epilogue + 4 comm + 1 MMA + 1 TMA

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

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

struct Mxfp8GemmRsParams {
  __nv_bfloat16* out;
  uint64_t peer_ptrs[kMaxWorldSize];  // rank-indexed: peer_ptrs[r] = rank r base (256B aligned)
  uint64_t self_base;                 // peer_ptrs[rank]
  uint64_t mc_base;                   // NVSwitch multicast base (256B aligned) or 0
  uint32_t* epochs;                   // LamportCommBuffer epochs[7]
  uint32_t* local_ws;                 // zero-initialized self-resetting local GPU counters[128]
  uint64_t stage_packs;               // stage_bytes / 16
  uint64_t flag_base_bytes;           // num_stages * stage_bytes (large flags start here)
  uint64_t slice_packs;               // P2P: 16B packs per peer slice
  uint64_t slot_packs;                // P2P: (W - 1) * slice_packs
  uint32_t num_stages;                // 2 (MC-only) or 3 (full Direct + MC/Large)
  uint32_t P;                         // rows per rank
  uint32_t N;                         // output columns (N >= 16, N % 16 == 0)
  uint32_t K;                         // inner dim (K >= 32, K % 32 == 0)
  uint32_t m_chunk;                   // rows per rank per chunk (Chunked MC & P2P)
  uint32_t num_chunks;                // ceil(P / m_chunk)
  uint32_t num_slots;                 // ring slots (1 or 2 for MC; 1..4 for P2P)
  uint32_t grid_m;                    // MC Single-Shot: round_up(ceil(W*P/128), cta_group)
  uint32_t grid_n;                    // ceil(N / 128)
  uint32_t step_n;                    // MC Single-Shot: grid_x / grid_m
  uint32_t step_m;                    // MC Single-Shot: grid_x % grid_m
  FastDivU32 div_P;                   // exact fast division by P
  FastDivU32 div_grid_m;              // exact fast division by grid_m
  FastDivU32 div_tile_vecs;           // Direct COMM: fast division by (P or m_chunk) * 8
  FastDivU32 div_tail_vecs;           // Direct Chunked COMM: fast division by tail_rows * 8
  uint32_t rank;                      // my_rank in [0, W)
  uint32_t stream_out;                // 1 = use st.global.cs for output (large Prefill)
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

__device__ __forceinline__ void nanosleep_ns(uint32_t ns) {
  asm volatile("nanosleep.u32 %0;" :: "r"(ns));
}

__device__ __forceinline__ void prefetch_tensormap(const CUtensorMap* tmap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("prefetch.tensormap [%0];" :: "l"(tmap));
#else
  (void)tmap;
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
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];"
               :: "r"(bar_cluster_addr) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cluster(uint32_t bar_addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;"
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

__device__ __forceinline__ void bar_sync_comm() {
  asm volatile("bar.sync 2, 128;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_tmem_alloc() {
  asm volatile("bar.sync 3, 160;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_epi_comm() {
  asm volatile("bar.sync 4, 256;" ::: "memory");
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

// K-major SWIZZLE_128B descriptor: layout_type=2 (bits 61..63), version=1 (bit 46), SBO=1024B>>4=64.
constexpr uint32_t kSw128DescHi = 0x40004040u;
// Unswizzled SF 32x128b descriptor: layout_type=0, version=1 (bit 46), SBO=128B>>4=8.
constexpr uint32_t kSfDescHi = 0x00004008u;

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

__host__ __device__ constexpr uint32_t make_mxfp8_idesc(uint32_t mma_m, uint32_t mma_n) {
  return ((mma_n >> 3) << 17) | (1u << 23) | ((mma_m >> 4) << 24);
}

__device__ __forceinline__ void tc_mma_mxfp8_1cta(
    uint32_t tmem_d,
    uint64_t a_desc,
    uint64_t b_desc,
    uint32_t idesc,
    uint32_t sfa_tmem,
    uint32_t sfb_tmem,
    uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc),
         "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
      : "memory");
}

__device__ __forceinline__ void tc_mma_mxfp8_2cta(
    uint32_t tmem_d,
    uint64_t a_desc,
    uint64_t b_desc,
    uint32_t idesc,
    uint32_t sfa_tmem,
    uint32_t sfb_tmem,
    uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc),
         "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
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

// Memory, NVLink & NVSwitch Multimem Primitives
__device__ __forceinline__ uint4 multimem_ld_reduce_bf16x8(const void* mc_ptr) {
  uint4 v;
  asm volatile(
      "multimem.ld_reduce.relaxed.gpu.global.add.acc::f32.v4.bf16x2 "
      "{%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(mc_ptr)
      : "memory");
  return v;
}

__device__ __forceinline__ void multimem_red_add1_rel_gpu(uint32_t* mc_ptr) {
  asm volatile("multimem.red.release.gpu.global.add.s32 [%0], 1;"
               :: "l"(mc_ptr) : "memory");
}

__device__ __forceinline__ void red_async_rel_gpu(uint32_t* ptr) {
  asm volatile("red.async.release.global.gpu.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
}

__device__ __forceinline__ void st_l1noalloc_256b(
    void* dst, const uint4& lo, const uint4& hi) {
  asm volatile(
      "st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_l1na_256b(
    void* dst, const uint4& lo, const uint4& hi) {
  asm volatile(
      "st.relaxed.sys.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_256b(
    void* dst, const uint4& lo, const uint4& hi) {
  asm volatile(
      "st.relaxed.gpu.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
}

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
               : "l"(ptr)
               : "memory");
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

__device__ __forceinline__ void st_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t atomic_add_relaxed_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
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

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t atomic_add_rel_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t atomic_sub_acq_gpu(uint32_t* addr, uint32_t val) {
  const uint32_t neg = 0u - val;
  uint32_t old;
  asm volatile("atom.acquire.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(addr), "r"(neg) : "memory");
  return old;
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
// LamportCommBuffer Interop Helpers
// ---------------------------------------------------------------------------

template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_by_rank(const Mxfp8GemmRsParams& p, uint32_t r) {
  uint64_t ptr = p.peer_ptrs[0];
#pragma unroll
  for (uint32_t i = 1u; i < static_cast<uint32_t>(kWorldSize); ++i) {
    if (r == i) ptr = p.peer_ptrs[i];
  }
  return ptr;
}

template <int kWorldSize>
__device__ __forceinline__ uint32_t ring_peer(uint32_t rank, uint32_t step) {
  const uint32_t dst = rank + step;
  return dst < static_cast<uint32_t>(kWorldSize) ? dst : (dst - static_cast<uint32_t>(kWorldSize));
}

__device__ __forceinline__ uint32_t* large_flag_ptr(
    uint64_t base_plus_large_flag_off, uint32_t cta, uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_large_flag_off) +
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

__device__ __forceinline__ void wait_ge_s32_gpu_sleep(
    const uint32_t* ptr, uint32_t target, uint32_t sleep_ns = 64u) {
  if (static_cast<int32_t>(ld_relaxed_gpu_u32(ptr) - target) >= 0) return;
  while (static_cast<int32_t>(ld_relaxed_gpu_u32(ptr) - target) < 0) {
    nanosleep_ns(sleep_ns);
  }
}

__device__ __forceinline__ void wait_ge_s32_gpu_tight(const uint32_t* ptr, uint32_t target) {
  while (static_cast<int32_t>(ld_relaxed_gpu_u32(ptr) - target) < 0) {
  }
}

__device__ __forceinline__ void wait_ge_u32_gpu_sleep(
    const uint32_t* ptr, uint32_t target, uint32_t sleep_ns = 64u) {
  if (ld_relaxed_gpu_u32(ptr) >= target) return;
  while (ld_relaxed_gpu_u32(ptr) < target) {
    nanosleep_ns(sleep_ns);
  }
}

__device__ __forceinline__ void wait_ge_u32_gpu_tight(const uint32_t* ptr, uint32_t target) {
  while (ld_relaxed_gpu_u32(ptr) < target) {
  }
}

template <uint32_t kSyncThreads>
__device__ __forceinline__ void drain_mc_async_slots(const Mxfp8GemmRsParams& p) {
  if (p.mc_base == 0ull) return;
  const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
  uint32_t* const flags_uc = reinterpret_cast<uint32_t*>(p.self_base + mc_flag_off);
  if (ld_relaxed_gpu_u32(flags_uc + kMcAsyncActiveOff) == 0u) return;
  if (threadIdx.x == 0u) {
    const uint32_t n0 = ld_relaxed_gpu_u32(flags_uc + kMcSlotNeed0Off);
    if (n0 != 0u) wait_ge_s32_gpu_tight(flags_uc + kMcSlotDone0Off, n0);
    const uint32_t n1 = ld_relaxed_gpu_u32(flags_uc + kMcSlotNeed1Off);
    if (n1 != 0u) wait_ge_s32_gpu_tight(flags_uc + kMcSlotDone1Off, n1);
  }
  if constexpr (kSyncThreads == 128u) {
    bar_sync_epilogue();
  } else {
    bar_sync_epi_comm();
  }
}

struct DirectStageCtx {
  uint32_t cur_stage;
  uint32_t dirty_stage;
  uint32_t next_stage;
  uint32_t dirty_packs;
  uint64_t cur_off;
  uint4* cur_local;
  uint4* dirty_local;
};

// Runs across warps 0..3 (128 threads) or warps 0..7 (256 threads) so TMA/MMA stay unblocked.
template <uint32_t kSyncThreads>
__device__ __forceinline__ DirectStageCtx enter_direct_stage(const Mxfp8GemmRsParams& p) {
  drain_mc_async_slots<kSyncThreads>(p);
  auto sync_fn = []() {
    if constexpr (kSyncThreads == 128u) {
      bar_sync_epilogue();
    } else {
      bar_sync_epi_comm();
    }
  };
  DirectStageCtx ctx{};
  ctx.cur_stage = ld_relaxed_gpu_u32(&p.epochs[0]);
  ctx.dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.next_stage = (ctx.cur_stage + 1u == 3u) ? 0u : (ctx.cur_stage + 1u);
  ctx.dirty_packs = ld_relaxed_gpu_u32(&p.epochs[2u + ctx.dirty_stage]);
  const uint32_t next_dirty_packs = ld_relaxed_gpu_u32(&p.epochs[2u + ctx.next_stage]);
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.self_base);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + static_cast<uint64_t>(ctx.dirty_stage) * p.stage_packs;

  if (next_dirty_packs > 0u) {
    uint4* const next_local = local_base + static_cast<uint64_t>(ctx.next_stage) * p.stage_packs;
    const uint32_t target_gen = ld_acq_gpu_u32(&p.local_ws[kWsDirectClearGen]) + 1u;
    clear_stage_sentinel_strided(
        next_local, next_dirty_packs,
        blockIdx.x * kSyncThreads + threadIdx.x, gridDim.x * kSyncThreads);
    sync_fn();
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
    sync_fn();
  }
  return ctx;
}

__device__ __forceinline__ void finish_direct_stage(
    const Mxfp8GemmRsParams& p, const DirectStageCtx& ctx, uint32_t cur_dirty_packs) {
  if (threadIdx.x == 0u) {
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
    if (p.mc_base != 0ull) {
      const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
      st_relaxed_gpu_u32(
          reinterpret_cast<uint32_t*>(p.self_base + mc_flag_off) + kMcAsyncActiveOff, 0u);
    }
    fence_acq_rel_gpu();
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: Small Decode (`M <= 64`, fits in 1 stage) — Swapped 1-SM `tcgen05` MXFP8
//   `kBM_N = 128`, `kBN_M in {16, 32, 48, 64}`, `kBK = 128`, `kStages = 8` +
//   Zero-Exit-Barrier Direct 3-Stage Lamport.
// ---------------------------------------------------------------------------

template <uint32_t kBN_M, uint32_t kStages>
constexpr size_t smem_direct_small128n() {
  constexpr size_t kStageBytes = size_t(128u + kBN_M) * size_t(kBK) + 2u * size_t(kSfAtomBytes);
  constexpr size_t kPipe = size_t(kStages) * kStageBytes;
  constexpr size_t kEpi = size_t(kBN_M) * 136u * sizeof(__nv_bfloat16);
  constexpr size_t kData = (kPipe > kEpi) ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <int kWorldSize, uint32_t kBN_M, uint32_t kStages>
__global__ __launch_bounds__(kSmallThreads, 1) void mxfp8_gemm_rs_direct_small128n_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_sfa,
    Mxfp8GemmRsParams p) {
  constexpr uint32_t kBM_N = 128u;
  constexpr uint32_t kTmemCols = 128u;
  constexpr uint32_t kSfTmemBase = (kBN_M <= 48u) ? 48u : 64u;
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 128 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kBM_N, kBN_M);
  constexpr uint32_t kBBytes = kBM_N * kBK;
  constexpr uint32_t kABytes = kBN_M * kBK;
  constexpr uint32_t kSfbOff = kBBytes + kABytes;
  constexpr uint32_t kSfaOff = kSfbOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfaOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u, "stage stride must preserve 1024B SW128 alignment");
  constexpr uint32_t kEpiStride = 136u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint64_t* epi_done_mbar = mma_done_mbar + 1u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(epi_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;
  __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(pipe_base);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;

  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid == 0u) {
      mbar_init(mma_done_mbar, 1u);
      mbar_init(epi_done_mbar, 1u);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_sfb);
    prefetch_tensormap(&tma_sfa);
  }
  __syncthreads();

  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t grid_n = p.grid_n;
  const uint32_t n_packs = p.N >> 3;
  const uint32_t tile_peer_packs = p.P * 16u;
  const uint32_t tile_total_packs = static_cast<uint32_t>(kWorldSize) * tile_peer_packs;

  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t tile_iter = 0u;

  if (wid == 4u) {
    pdl_wait();
    if (elect_one()) {
      for (uint32_t bid_n = blockIdx.x; bid_n < grid_n; bid_n += gridDim.x, ++tile_iter) {
        if (tile_iter > 0u) {
          mbar_wait_sleep_cta(epi_done_mbar, (tile_iter - 1u) & 1u);
        }
        const int32_t b_row = static_cast<int32_t>(bid_n * kBM_N);
        const int32_t sfb_r = static_cast<int32_t>(bid_n);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
          uint8_t* const sb = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
          mbar_expect_tx_cta(&full_mbar[st], kStageStride);
          tma_1cta(sb, &tma_b, kc, b_row, &full_mbar[st]);
          tma_1cta(sb + kBBytes, &tma_a, kc, 0, &full_mbar[st]);
          tma_1cta(sb + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
          tma_1cta(sb + kSfaOff, &tma_sfa, sf_c0, 0, &full_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
    }
  } else if (wid == 5u) {
    bar_sync_tmem_alloc();
    if (elect_one()) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t pbase = to_shared(pipe_base);
      const uint32_t base_b = make_desc_lo(pbase);
      const uint32_t base_a = make_desc_lo(pbase + kBBytes);
      const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
      const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
      for (uint32_t bid_n = blockIdx.x; bid_n < grid_n; bid_n += gridDim.x, ++tile_iter) {
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], ph);
          tc_fence_after();
          const uint32_t st_off = st * (kStageStride >> 4);
          const uint32_t db_lo = base_b + st_off;
          const uint32_t da_lo = base_a + st_off;
          const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
          const uint32_t sfb_col = sfa_col + 4u;
          tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfb + st_off));
          tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfa + st_off));
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
            tc_mma_mxfp8_1cta(
                tmem_base,
                pack_sw128_desc(db_lo + ks * 2u),
                pack_sw128_desc(da_lo + ks * 2u),
                kIdescK,
                sfa_col,
                sfb_col,
                (kt == 0u && ks == 0u) ? 0u : 1u);
          }
          tc_commit_1cta(&empty_mbar[st]);
          if (kt + 1u == num_k_tiles) tc_commit_1cta(mma_done_mbar);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
      }
    }
  } else {
    // Allocate TMEM first so MMA unblocks at t=0, hiding Direct entry checks behind Tile-0 GEMM.
    if (wid == 0u) {
      tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
      tmem_relinquish_1cta();
    }
    bar_sync_tmem_alloc();
    const uint32_t tmem_base = *tmem_base_smem;

    pdl_wait();
    const DirectStageCtx ctx = enter_direct_stage<128u>(p);

    uint4* const out_u4 = reinterpret_cast<uint4*>(p.out);
    bool dirty_cleared = (ctx.dirty_packs == 0u);

    for (uint32_t bid_n = blockIdx.x; bid_n < grid_n; bid_n += gridDim.x, ++tile_iter) {
      mbar_wait_sleep_cta(mma_done_mbar, tile_iter & 1u);
      tc_fence_after();

      if constexpr (kBN_M == 16u) {
        float r[16];
        tc_ld_32x32b_x16(tmem_base, r);
#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) s_epi[m * kEpiStride + tid] = __float2bfloat16_rn(r[m]);
      } else if constexpr (kBN_M == 32u) {
        float r[32];
        tc_ld_32x32b_x32(tmem_base, r);
#pragma unroll
        for (uint32_t m = 0u; m < 32u; ++m) s_epi[m * kEpiStride + tid] = __float2bfloat16_rn(r[m]);
      } else if constexpr (kBN_M == 48u) {
        float r0[32], r1[16];
        tc_ld_32x32b_x32(tmem_base, r0);
        tc_ld_32x32b_x16(tmem_base + 32u, r1);
#pragma unroll
        for (uint32_t m = 0u; m < 32u; ++m) s_epi[m * kEpiStride + tid] = __float2bfloat16_rn(r0[m]);
#pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) s_epi[(32u + m) * kEpiStride + tid] = __float2bfloat16_rn(r1[m]);
      } else {
        float r0[32], r1[32];
        tc_ld_32x32b_x32(tmem_base, r0);
        tc_ld_32x32b_x32(tmem_base + 32u, r1);
#pragma unroll
        for (uint32_t m = 0u; m < 32u; ++m) {
          s_epi[m * kEpiStride + tid] = __float2bfloat16_rn(r0[m]);
          s_epi[(32u + m) * kEpiStride + tid] = __float2bfloat16_rn(r1[m]);
        }
      }
      bar_sync_epilogue();

      const bool is_last_tile = (bid_n + gridDim.x >= grid_n);
      if (is_last_tile && wid == 0u) {
        tmem_dealloc_1cta<kTmemCols>(tmem_base);
      }

      const uint32_t n_vec_base = (bid_n * kBM_N) >> 3;
      const uint64_t tile_stage_off = static_cast<uint64_t>(bid_n) * tile_total_packs;

      for (uint32_t v = tid; v < tile_peer_packs; v += 128u) {
        const uint32_t row = v >> 4;
        const uint32_t vc = v & 15u;
        if (n_vec_base + vc < n_packs) {
          const uint64_t dst_off =
              tile_stage_off + static_cast<uint64_t>(p.rank) * tile_peer_packs + v;
#pragma unroll
          for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
            const uint32_t dst_rank = ring_peer<kWorldSize>(p.rank, s);
            const uint4 val = sanitize_pack(*reinterpret_cast<const uint4*>(
                &s_epi[(dst_rank * p.P + row) * kEpiStride + vc * 8u]));
            uint4* const peer_cur =
                reinterpret_cast<uint4*>(select_peer_by_rank<kWorldSize>(p, dst_rank)) + ctx.cur_off;
            st_relaxed_sys_u32x4(peer_cur + dst_off, val);
          }
        }
      }

      if (!dirty_cleared) {
        clear_stage_sentinel_strided(
            ctx.dirty_local, ctx.dirty_packs, blockIdx.x * 128u + tid, gridDim.x * 128u);
        dirty_cleared = true;
      }

      const uint4* const tile_local = ctx.cur_local + tile_stage_off;
      for (uint32_t v = tid; v < tile_peer_packs; v += 128u) {
        const uint32_t row = v >> 4;
        const uint32_t vc = v & 15u;
        const uint32_t col_v = n_vec_base + vc;
        if (col_v < n_packs) {
          float acc[8];
          const uint4 own = *reinterpret_cast<const uint4*>(
              &s_epi[(p.rank * p.P + row) * kEpiStride + vc * 8u]);
          unpack_bf16_u4_init(acc, own);

          uint32_t rem_mask = ((1u << kWorldSize) - 1u) & ~(1u << p.rank);
          while (rem_mask != 0u) {
#pragma unroll
            for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
              const uint32_t src = ring_peer<kWorldSize>(p.rank, s);
              const uint32_t bit = 1u << src;
              if ((rem_mask & bit) != 0u) {
                const uint4 pv = ld_vol_u32x4(
                    tile_local + static_cast<uint64_t>(src) * tile_peer_packs + v);
                if (!is_dirty_pack(pv)) {
                  unpack_bf16_u4_add(acc, pv);
                  rem_mask &= ~bit;
                }
              }
            }
          }
          st_g_u32x4(out_u4 + static_cast<uint64_t>(row) * n_packs + col_v,
                     pack_8f32_to_bf16_u4(acc));
        }
      }

      if (!is_last_tile) {
        bar_sync_epilogue();
        if (tid == 0u) {
          tc_fence_before();
          mbar_arrive_cta(epi_done_mbar);
        }
      }
    }

    bar_sync_epilogue();
    const uint32_t cur_dirty =
        static_cast<uint32_t>(static_cast<uint64_t>(grid_n) * tile_total_packs);
    finish_direct_stage(p, ctx, cur_dirty);
    pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Shared Direct Persistent SMEM Size & Epilogue Helpers
// ---------------------------------------------------------------------------

template <uint32_t kCtaGroup, uint32_t kStages>
constexpr size_t smem_p2p_mxfp8() {
  constexpr size_t kABytes = 128u * kBK;
  constexpr size_t kBBytes = (128u / kCtaGroup) * kBK;
  constexpr size_t kStageBytes = kABytes + kBBytes + 2u * kSfAtomBytes;
  return 1024u + ((size_t(kStages) * kStageBytes + 1023u) & ~size_t(1023u));
}

template <uint32_t kCtaGroup, uint32_t kStages>
constexpr size_t smem_direct_persist_mxfp8() {
  constexpr size_t kABytes = 128u * kBK;
  constexpr size_t kBBytes = (128u / kCtaGroup) * kBK;
  constexpr size_t kStageBytes = kABytes + kBBytes + 2u * kSfAtomBytes;
  constexpr size_t kPipeBytes = (size_t(kStages) * kStageBytes + 1023u) & ~size_t(1023u);
  // 4 epilogue warps x 32 rows x 64 BF16 (8 uint4s) = 16 KiB private per-warp transpose buffers.
  constexpr size_t kEpiBytes = 4u * 32u * 8u * sizeof(uint4);
  return 1024u + kPipeBytes + kEpiBytes;
}

template <int kWorldSize>
__device__ __forceinline__ void direct_comm_reduce_shard(
    const uint4* cur_local,
    uint4* out_u4,
    const Mxfp8GemmRsParams& p,
    const FastDivU32& div_half,
    uint32_t half_packs,
    uint64_t shard_packs,
    uint32_t n_packs,
    uint32_t row_off,
    uint32_t raw_bid,
    uint32_t num_ctas,
    uint32_t ctid,
    bool do_stream) {
  // High-MLP batched parallel-rank FP32 reduction: issues kBatch x W loads back-to-back.
  constexpr uint32_t kBatch = (kWorldSize <= 4) ? 3u : 2u;
  const uint64_t c_stride = static_cast<uint64_t>(num_ctas) * (128ull * kBatch);
  for (uint64_t g_base = static_cast<uint64_t>(raw_bid) * (128ull * kBatch) + ctid;
       g_base < shard_packs; g_base += c_stride) {
    uint32_t row_b[kBatch];
    uint32_t col_v_b[kBatch];
    uint32_t rem_mask[kBatch];
    float acc[kBatch][8];
    uint32_t any_rem = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < kBatch; ++b) {
      const uint64_t g = g_base + static_cast<uint64_t>(b) * 128ull;
      if (g < shard_packs) {
        const uint32_t g32 = static_cast<uint32_t>(g);
        const uint32_t h = fast_div_u32(g32, div_half);
        const uint32_t rem = g32 - h * half_packs;
        row_b[b] = row_off + (rem >> 3);
        col_v_b[b] = (h << 3) | (rem & 7u);
        if (col_v_b[b] < n_packs) {
          rem_mask[b] = (1u << kWorldSize) - 1u;
          any_rem = 1u;
        } else {
          rem_mask[b] = 0u;
        }
      } else {
        row_b[b] = 0u;
        col_v_b[b] = n_packs;
        rem_mask[b] = 0u;
      }
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) acc[b][i] = 0.0f;
    }
    while (any_rem != 0u) {
      uint4 vals[kBatch][kWorldSize];
#pragma unroll
      for (uint32_t b = 0u; b < kBatch; ++b) {
        const uint32_t rm = rem_mask[b];
        if (rm != 0u) {
          const uint64_t g = g_base + static_cast<uint64_t>(b) * 128ull;
#pragma unroll
          for (uint32_t s = 0u; s < static_cast<uint32_t>(kWorldSize); ++s) {
            const uint32_t src = ring_peer<kWorldSize>(p.rank, s);
            if ((rm & (1u << src)) != 0u) {
              vals[b][s] = ld_vol_u32x4(
                  cur_local + static_cast<uint64_t>(src) * shard_packs + g);
            }
          }
        }
      }
      any_rem = 0u;
#pragma unroll
      for (uint32_t b = 0u; b < kBatch; ++b) {
        uint32_t rm = rem_mask[b];
        if (rm != 0u) {
#pragma unroll
          for (uint32_t s = 0u; s < static_cast<uint32_t>(kWorldSize); ++s) {
            const uint32_t src = ring_peer<kWorldSize>(p.rank, s);
            const uint32_t bit = 1u << src;
            if ((rm & bit) != 0u && !is_dirty_pack(vals[b][s])) {
              unpack_bf16_u4_add(acc[b], vals[b][s]);
              rm &= ~bit;
            }
          }
          rem_mask[b] = rm;
          any_rem |= rm;
        }
      }
    }
#pragma unroll
    for (uint32_t b = 0u; b < kBatch; ++b) {
      if (col_v_b[b] < n_packs) {
        uint4* const dst = out_u4 + static_cast<uint64_t>(row_b[b]) * n_packs + col_v_b[b];
        if (do_stream) st_cs_u32x4(dst, pack_8f32_to_bf16_u4(acc[b]));
        else st_g_u32x4(dst, pack_8f32_to_bf16_u4(acc[b]));
      }
    }
  }
}

template <int kWorldSize>
__device__ __forceinline__ void push_half64_smem_to_lamport(
    const uint4* s_warp,
    const Mxfp8GemmRsParams& p,
    uint64_t rank_off,
    uint64_t h_off,
    uint32_t gm_row0,
    uint32_t dst_r0,
    uint32_t local_r0,
    bool uniform_rank,
    uint32_t M_total,
    bool col_ok,
    uint32_t lane) {
  // 256-bit (32B) stores: 4 threads/row x 8 rows = 1024 contiguous bytes per warp instruction!
  const uint32_t r_sub = lane >> 2;
  const uint32_t c0 = (lane & 3u) << 1;
  const uint32_t c1 = c0 | 1u;
  if (uniform_rank) {
    if (col_ok) {
      const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_r0);
      uint4* const dst_base =
          reinterpret_cast<uint4*>(peer_base) + rank_off + h_off +
          static_cast<uint64_t>(local_r0) * 8ull + (lane << 1);
      if (dst_r0 == p.rank) {
#pragma unroll
        for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
          const uint32_t r = rb + r_sub;
          const uint32_t sw = r & 7u;
          st_relaxed_gpu_256b(
              dst_base + rb * 8u, s_warp[r * 8u + (c0 ^ sw)], s_warp[r * 8u + (c1 ^ sw)]);
        }
      } else {
#pragma unroll
        for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
          const uint32_t r = rb + r_sub;
          const uint32_t sw = r & 7u;
          st_relaxed_sys_l1na_256b(
              dst_base + rb * 8u, s_warp[r * 8u + (c0 ^ sw)], s_warp[r * 8u + (c1 ^ sw)]);
        }
      }
    }
  } else {
    if (col_ok) {
#pragma unroll
      for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
        const uint32_t r = rb + r_sub;
        const uint32_t rg = gm_row0 + r;
        if (rg < M_total) {
          const uint32_t dst_r = fast_div_u32(rg, p.div_P);
          const uint32_t lr = rg - dst_r * p.P;
          const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_r);
          uint4* const dst =
              reinterpret_cast<uint4*>(peer_base) + rank_off + h_off +
              static_cast<uint64_t>(lr) * 8ull + c0;
          const uint32_t sw = r & 7u;
          const uint4 lo = s_warp[r * 8u + (c0 ^ sw)];
          const uint4 hi = s_warp[r * 8u + (c1 ^ sw)];
          if (dst_r == p.rank) st_relaxed_gpu_256b(dst, lo, hi);
          else st_relaxed_sys_l1na_256b(dst, lo, hi);
        }
      }
    }
  }
}

template <int kWorldSize, uint32_t kCtaGroup>
__device__ __forceinline__ void drain_tmem_tile_128_lamport_smem(
    uint32_t tmem_d,
    uint32_t tmem_empty0_base,
    uint64_t* tmem_empty_mbar,
    uint32_t t_st,
    uint4* s_warp,
    const Mxfp8GemmRsParams& p,
    uint64_t rank_off,
    uint64_t half_packs,
    uint32_t eff_bid_m,
    uint32_t bid_n,
    uint32_t M_total,
    uint32_t n_packs,
    uint32_t wid,
    uint32_t lane) {
  const uint32_t gm_row0 = eff_bid_m * 128u + wid * 32u;
  const uint32_t dst_r0 = (gm_row0 < M_total) ? fast_div_u32(gm_row0, p.div_P) : 0u;
  const uint32_t local_r0 = gm_row0 - dst_r0 * p.P;
  const bool uniform_rank = (gm_row0 + 32u <= M_total) && (local_r0 + 32u <= p.P);
  const uint32_t c0 = (lane & 3u) << 1;
  const uint32_t sw = lane & 7u;
  const uint32_t h0 = bid_n * 2u;
  const uint32_t h1 = h0 + 1u;

  float r0[32], r1[32];
  // Half 0 (cols 0..63): pipelined LDTM.x32 -> zero-bank-conflict SMEM -> 1024B coalesced NVLink.
  tc_ld_32x32b_x32_issue(tmem_d + 0u, r0);
  tc_wait_ld();
  tc_ld_32x32b_x32_issue(tmem_d + 32u, r1);
  s_warp[lane * 8u + (0u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[0]));
  s_warp[lane * 8u + (1u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[8]));
  s_warp[lane * 8u + (2u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[16]));
  s_warp[lane * 8u + (3u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[24]));
  tc_wait_ld();
  s_warp[lane * 8u + (4u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[0]));
  s_warp[lane * 8u + (5u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[8]));
  s_warp[lane * 8u + (6u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[16]));
  s_warp[lane * 8u + (7u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[24]));
  __syncwarp();
  push_half64_smem_to_lamport<kWorldSize>(
      s_warp, p, rank_off, static_cast<uint64_t>(h0) * half_packs,
      gm_row0, dst_r0, local_r0, uniform_rank, M_total, ((h0 << 3) + c0 < n_packs), lane);
  __syncwarp();

  if ((h1 << 3) < n_packs) {
    // Half 1 (cols 64..127): release TMEM immediately after final tc_wait_ld()!
    tc_ld_32x32b_x32_issue(tmem_d + 64u, r0);
    tc_wait_ld();
    tc_ld_32x32b_x32_issue(tmem_d + 96u, r1);
    s_warp[lane * 8u + (0u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[0]));
    s_warp[lane * 8u + (1u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[8]));
    s_warp[lane * 8u + (2u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[16]));
    s_warp[lane * 8u + (3u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[24]));
    tc_wait_ld();
    tc_fence_before();
    if constexpr (kCtaGroup == 2u) {
      mbar_arrive_cluster(tmem_empty0_base + t_st * 8u);
    } else {
      mbar_arrive_cta(&tmem_empty_mbar[t_st]);
    }
    s_warp[lane * 8u + (4u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[0]));
    s_warp[lane * 8u + (5u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[8]));
    s_warp[lane * 8u + (6u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[16]));
    s_warp[lane * 8u + (7u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[24]));
    __syncwarp();
    push_half64_smem_to_lamport<kWorldSize>(
        s_warp, p, rank_off, static_cast<uint64_t>(h1) * half_packs,
        gm_row0, dst_r0, local_r0, uniform_rank, M_total, ((h1 << 3) + c0 < n_packs), lane);
    __syncwarp();
  } else {
    tc_fence_before();
    if constexpr (kCtaGroup == 2u) {
      mbar_arrive_cluster(tmem_empty0_base + t_st * 8u);
    } else {
      mbar_arrive_cta(&tmem_empty_mbar[t_st]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Persistent Direct 3-Stage Lamport P2P Push (`M > 64`, fits in 1 stage)
//   10-warp persistent `2-SM 256x128 kStages=8` / `1-SM 128x128 kStages=6` MXFP8 with
//   ring-rotated `bid_m` (zero NVLink RX incast), per-warp zero-bank-conflict SMEM
//   transpose -> 512-byte coalesced `(bid_n, half)`-major NVLink P2P bursts (zero local
//   partial HBM write, zero flags, zero SHARP bottleneck!), wave-locked ready-first
//   FP32 reduction, and ZERO entry/exit barriers!
// ---------------------------------------------------------------------------

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages>
__global__ __launch_bounds__(kPersistThreads, 1) void mxfp8_gemm_rs_direct_persist_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmRsParams p) {
  static_assert(kCtaGroup == 1u || kCtaGroup == 2u);
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kMmaM = kBM * kCtaGroup;
  constexpr uint32_t kCtaB = kBN / kCtaGroup;
  constexpr uint32_t kTmemStages = 3u;
  constexpr uint32_t kTmemCols = 512u;
  constexpr uint32_t kSfTmemBase = kTmemStages * kBN;  // 384 (16 SF slots -> zero WAR hazard)
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 512 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kMmaM, kBN);
  constexpr uint32_t kABytes = kBM * kBK;
  constexpr uint32_t kBBytes = kCtaB * kBK;
  constexpr uint32_t kSfaOff = kABytes + kBBytes;
  constexpr uint32_t kSfbOff = kSfaOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfbOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u, "stage stride must preserve 1024B SW128 alignment");
  constexpr size_t kPipeBytes = (size_t(kStages) * kStageStride + 1023u) & ~size_t(1023u);

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kTmemStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kTmemStages);
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + kPipeBytes);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t raw_bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t c_rank = (kCtaGroup == 2u) ? cluster_rank() : 0u;

  if (wid == 0u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], kCtaGroup);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kTmemStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 128u * kCtaGroup);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
  } else {
    __syncthreads();
  }

  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t grid_m = p.grid_m;
  const uint32_t grid_n = p.grid_n;
  const uint32_t total_tiles = grid_m * grid_n;
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_halves = div_ceil_u32(p.N, 64u);
  const uint32_t half_packs = p.P * 8u;
  const uint64_t shard_packs = static_cast<uint64_t>(num_halves) * half_packs;
  const uint32_t step_n = p.step_n;
  const uint32_t step_m = p.step_m;
  // Cluster-preserving ring rotation across ranks eliminates NVLink RX incast.
  const uint32_t bid_m_rot =
      ((p.rank * grid_m) / static_cast<uint32_t>(kWorldSize)) & ~(kCtaGroup - 1u);

  DirectStageCtx ctx{};

  if (wid == 9u) {
    pdl_wait();
    if (elect_one()) {
      const uint32_t full0_base = (kCtaGroup == 2u) ? mapa_rank0(full_mbar) : 0u;
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t bid_n = fast_div_u32(raw_bid, p.div_grid_m);
      uint32_t bid_m = raw_bid - bid_n * grid_m;
      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        const uint32_t eff_bid_m =
            (bid_m + bid_m_rot >= grid_m) ? (bid_m + bid_m_rot - grid_m) : (bid_m + bid_m_rot);
        const int32_t a_row = static_cast<int32_t>(eff_bid_m * kBM);
        const int32_t b_row = static_cast<int32_t>(bid_n * kBN + c_rank * kCtaB);
        const int32_t sfa_r = static_cast<int32_t>(eff_bid_m);
        const int32_t sfb_r = static_cast<int32_t>(bid_n);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
          uint8_t* const sa = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
          if constexpr (kCtaGroup == 2u) {
            const uint32_t full0 = full0_base + st * 8u;
            mbar_expect_tx_cluster(full0, kStageStride);
            tma_2cta(sa, &tma_a, kc, a_row, full0);
            tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
            tma_2cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, full0);
            tma_2cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, full0);
          } else {
            mbar_expect_tx_cta(&full_mbar[st], kStageStride);
            tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
            tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
            tma_1cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, &full_mbar[st]);
            tma_1cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
          }
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
        bid_m += step_m;
        bid_n += step_n;
        if (bid_m >= grid_m) {
          bid_m -= grid_m;
          ++bid_n;
        }
      }
    }
  } else if (wid == 8u) {
    bar_sync_tmem_alloc();
    if (elect_one() && c_rank == 0u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t pbase = to_shared(pipe_base);
      const uint32_t base_a = make_desc_lo(pbase);
      const uint32_t base_b = make_desc_lo(pbase + kABytes);
      const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
      const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t t_st = 0u;
      uint32_t t_emp_ph = 1u;

      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        mbar_wait_sleep_cta(&tmem_empty_mbar[t_st], t_emp_ph);
        tc_fence_after();
        const uint32_t tmem_d = tmem_base + t_st * kBN;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], ph);
          tc_fence_after();
          const uint32_t st_off = st * (kStageStride >> 4);
          const uint32_t da_lo = base_a + st_off;
          const uint32_t db_lo = base_b + st_off;
          const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
          const uint32_t sfb_col = sfa_col + 4u;
          if constexpr (kCtaGroup == 2u) {
            tc_cp_sf_2cta(sfa_col, pack_sf_desc(base_sfa + st_off));
            tc_cp_sf_2cta(sfb_col, pack_sf_desc(base_sfb + st_off));
          } else {
            tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfa + st_off));
            tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfb + st_off));
          }
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
            if constexpr (kCtaGroup == 2u) {
              tc_mma_mxfp8_2cta(
                  tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                  kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
            } else {
              tc_mma_mxfp8_1cta(
                  tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                  kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
            }
          }
          if constexpr (kCtaGroup == 2u) tc_commit_2cta(&empty_mbar[st]);
          else tc_commit_1cta(&empty_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
        if constexpr (kCtaGroup == 2u) tc_commit_2cta(&tmem_full_mbar[t_st]);
        else tc_commit_1cta(&tmem_full_mbar[t_st]);
        if (++t_st == kTmemStages) {
          t_st = 0u;
          t_emp_ph ^= 1u;
        }
      }
    }
  } else {
    if (wid == 0u) {
      if constexpr (kCtaGroup == 2u) {
        tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_2cta();
      } else {
        tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_1cta();
      }
    }
    if (wid < 4u) bar_sync_tmem_alloc();

    pdl_wait();
    ctx = enter_direct_stage<256u>(p);

    const uint32_t n_packs = p.N >> 3;

    if (wid < 4u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t tmem_empty0_base = (kCtaGroup == 2u) ? mapa_rank0(tmem_empty_mbar) : 0u;
      const uint64_t rank_off = ctx.cur_off + static_cast<uint64_t>(p.rank) * shard_packs;
      uint4* const s_warp = s_epi + wid * 256u;
      uint32_t t_st = 0u;
      uint32_t t_ph = 0u;

      uint32_t bid_n = fast_div_u32(raw_bid, p.div_grid_m);
      uint32_t bid_m = raw_bid - bid_n * grid_m;
      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        const uint32_t eff_bid_m =
            (bid_m + bid_m_rot >= grid_m) ? (bid_m + bid_m_rot - grid_m) : (bid_m + bid_m_rot);
        if (wid == 0u) mbar_wait_sleep_cta(&tmem_full_mbar[t_st], t_ph);
        bar_sync_epilogue();
        tc_fence_after();
        drain_tmem_tile_128_lamport_smem<kWorldSize, kCtaGroup>(
            tmem_base + t_st * kBN, tmem_empty0_base, tmem_empty_mbar, t_st,
            s_warp, p, rank_off, half_packs, eff_bid_m, bid_n, M_total, n_packs, wid, lane);
        if (++t_st == kTmemStages) {
          t_st = 0u;
          t_ph ^= 1u;
        }
        bid_m += step_m;
        bid_n += step_n;
        if (bid_m >= grid_m) {
          bid_m -= grid_m;
          ++bid_n;
        }
      }
    } else {
      const uint32_t ctid = tid - 128u;
      // Clear previous stage while Tile-0 GEMM is computing (completely hidden!).
      if (ctx.dirty_packs > 0u) {
        clear_stage_sentinel_strided(
            ctx.dirty_local, ctx.dirty_packs, raw_bid * 128u + ctid, num_ctas * 128u);
      }

      // Wave-locked `(bid_n, half)`-major high-MLP batched ready-first FP32 reduction.
      direct_comm_reduce_shard<kWorldSize>(
          ctx.cur_local, reinterpret_cast<uint4*>(p.out), p, p.div_tile_vecs,
          half_packs, shard_packs, n_packs, 0u, raw_bid, num_ctas, ctid, p.stream_out != 0u);
    }
  }

  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
    if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(*tmem_base_smem);
  } else {
    __syncthreads();
    if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(*tmem_base_smem);
  }

  const uint32_t cur_dirty = static_cast<uint32_t>(static_cast<uint64_t>(kWorldSize) * shard_packs);
  finish_direct_stage(p, ctx, cur_dirty);
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 3: L2-Resident Multi-Chunk Direct 3-Stage Lamport (Prefill / Large)
//   Single-launch persistent `2-SM 256x128 kStages=8` / `1-SM 128x128 kStages=6` MXFP8
//   with L2-resident <= 32 MiB chunks, 128-row-aligned `gtile` tiling, Latin-Square
//   `owner_rank` rotation, 1024B/warp coalesced NVLink P2P bursts, High-MLP batched FP32
//   reduction, and local GPU-only inter-chunk barrier (ZERO cross-GPU barriers, continuous
//   cross-chunk TMA/MMA prefetch, identical speed for both `mc_base != 0` and `mc_base == 0`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void push_half64_smem_to_lamport_chunked(
    const uint4* s_warp,
    uint64_t peer_base,
    bool is_self,
    uint64_t rank_off,
    uint64_t h_off,
    uint32_t gm_row0,
    uint32_t g_lo,
    uint32_t g_hi,
    bool full_warp,
    bool tile_valid,
    bool col_ok,
    uint32_t lane) {
  if (!col_ok || !tile_valid) return;
  const uint32_t r_sub = lane >> 2;
  const uint32_t c0 = (lane & 3u) << 1;
  const uint32_t c1 = c0 | 1u;
  if (full_warp) {
    const uint32_t local_r0 = gm_row0 - g_lo;
    uint4* const dst_base =
        reinterpret_cast<uint4*>(peer_base) + rank_off + h_off +
        static_cast<uint64_t>(local_r0) * 8ull + (lane << 1);
    if (is_self) {
#pragma unroll
      for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
        const uint32_t r = rb + r_sub;
        const uint32_t sw = r & 7u;
        st_relaxed_gpu_256b(
            dst_base + rb * 8u, s_warp[r * 8u + (c0 ^ sw)], s_warp[r * 8u + (c1 ^ sw)]);
      }
    } else {
#pragma unroll
      for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
        const uint32_t r = rb + r_sub;
        const uint32_t sw = r & 7u;
        st_relaxed_sys_l1na_256b(
            dst_base + rb * 8u, s_warp[r * 8u + (c0 ^ sw)], s_warp[r * 8u + (c1 ^ sw)]);
      }
    }
  } else {
#pragma unroll
    for (uint32_t rb = 0u; rb < 32u; rb += 8u) {
      const uint32_t r = rb + r_sub;
      const uint32_t rg = gm_row0 + r;
      if (rg >= g_lo && rg < g_hi) {
        const uint32_t lr = rg - g_lo;
        uint4* const dst =
            reinterpret_cast<uint4*>(peer_base) + rank_off + h_off +
            static_cast<uint64_t>(lr) * 8ull + c0;
        const uint32_t sw = r & 7u;
        const uint4 lo = s_warp[r * 8u + (c0 ^ sw)];
        const uint4 hi = s_warp[r * 8u + (c1 ^ sw)];
        if (is_self) st_relaxed_gpu_256b(dst, lo, hi);
        else st_relaxed_sys_l1na_256b(dst, lo, hi);
      }
    }
  }
}

template <uint32_t kCtaGroup>
__device__ __forceinline__ void drain_tmem_tile_128_lamport_chunked(
    uint32_t tmem_d,
    uint32_t tmem_empty0_base,
    uint64_t* tmem_empty_mbar,
    uint32_t t_st,
    uint4* s_warp,
    uint64_t peer_base,
    bool is_self,
    uint64_t rank_off,
    uint64_t half_packs,
    uint32_t gm_row0,
    uint32_t g_lo,
    uint32_t g_hi,
    bool tile_valid,
    uint32_t bid_n,
    uint32_t n_packs,
    uint32_t lane) {
  const bool full_warp = tile_valid && (gm_row0 >= g_lo) && (gm_row0 + 32u <= g_hi);
  const uint32_t c0 = (lane & 3u) << 1;
  const uint32_t sw = lane & 7u;
  const uint32_t h0 = bid_n * 2u;
  const uint32_t h1 = h0 + 1u;

  float r0[32], r1[32];
  tc_ld_32x32b_x32_issue(tmem_d + 0u, r0);
  tc_wait_ld();
  tc_ld_32x32b_x32_issue(tmem_d + 32u, r1);
  s_warp[lane * 8u + (0u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[0]));
  s_warp[lane * 8u + (1u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[8]));
  s_warp[lane * 8u + (2u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[16]));
  s_warp[lane * 8u + (3u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[24]));
  tc_wait_ld();
  s_warp[lane * 8u + (4u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[0]));
  s_warp[lane * 8u + (5u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[8]));
  s_warp[lane * 8u + (6u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[16]));
  s_warp[lane * 8u + (7u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[24]));
  __syncwarp();
  push_half64_smem_to_lamport_chunked(
      s_warp, peer_base, is_self, rank_off, static_cast<uint64_t>(h0) * half_packs,
      gm_row0, g_lo, g_hi, full_warp, tile_valid, ((h0 << 3) + c0 < n_packs), lane);
  __syncwarp();

  if ((h1 << 3) < n_packs) {
    tc_ld_32x32b_x32_issue(tmem_d + 64u, r0);
    tc_wait_ld();
    tc_ld_32x32b_x32_issue(tmem_d + 96u, r1);
    s_warp[lane * 8u + (0u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[0]));
    s_warp[lane * 8u + (1u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[8]));
    s_warp[lane * 8u + (2u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[16]));
    s_warp[lane * 8u + (3u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r0[24]));
    tc_wait_ld();
    tc_fence_before();
    if constexpr (kCtaGroup == 2u) {
      mbar_arrive_cluster(tmem_empty0_base + t_st * 8u);
    } else {
      mbar_arrive_cta(&tmem_empty_mbar[t_st]);
    }
    s_warp[lane * 8u + (4u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[0]));
    s_warp[lane * 8u + (5u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[8]));
    s_warp[lane * 8u + (6u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[16]));
    s_warp[lane * 8u + (7u ^ sw)] = sanitize_pack(pack_8f32_to_bf16_u4(&r1[24]));
    __syncwarp();
    push_half64_smem_to_lamport_chunked(
        s_warp, peer_base, is_self, rank_off, static_cast<uint64_t>(h1) * half_packs,
        gm_row0, g_lo, g_hi, full_warp, tile_valid, ((h1 << 3) + c0 < n_packs), lane);
    __syncwarp();
  } else {
    tc_fence_before();
    if constexpr (kCtaGroup == 2u) {
      mbar_arrive_cluster(tmem_empty0_base + t_st * 8u);
    } else {
      mbar_arrive_cta(&tmem_empty_mbar[t_st]);
    }
  }
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages>
__global__ __launch_bounds__(kPersistThreads, 1) void mxfp8_gemm_rs_direct_chunked_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmRsParams p) {
  static_assert(kCtaGroup == 1u || kCtaGroup == 2u);
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kMmaM = kBM * kCtaGroup;
  constexpr uint32_t kCtaB = kBN / kCtaGroup;
  constexpr uint32_t kTmemStages = 3u;
  constexpr uint32_t kTmemCols = 512u;
  constexpr uint32_t kSfTmemBase = kTmemStages * kBN;  // 384
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 512 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kMmaM, kBN);
  constexpr uint32_t kABytes = kBM * kBK;
  constexpr uint32_t kBBytes = kCtaB * kBK;
  constexpr uint32_t kSfaOff = kABytes + kBBytes;
  constexpr uint32_t kSfbOff = kSfaOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfbOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u, "stage stride must preserve 1024B SW128 alignment");
  constexpr size_t kPipeBytes = (size_t(kStages) * kStageStride + 1023u) & ~size_t(1023u);

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kTmemStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kTmemStages);
  uint8_t* pipe_base = smem_raw + 1024u;
  uint4* s_epi = reinterpret_cast<uint4*>(pipe_base + kPipeBytes);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t raw_bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t c_rank = (kCtaGroup == 2u) ? cluster_rank() : 0u;

  if (wid == 0u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], kCtaGroup);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kTmemStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 128u * kCtaGroup);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
  } else {
    __syncthreads();
  }

  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t grid_n = p.grid_n;
  const bool aligned_chunk = ((p.P & 127u) == 0u) && ((p.m_chunk & 127u) == 0u);
  DirectStageCtx ctx{};
  uint32_t final_cur_dirty = 0u;

  if (wid == 9u) {
    pdl_wait();
    if (elect_one()) {
      const uint32_t full0_base = (kCtaGroup == 2u) ? mapa_rank0(full_mbar) : 0u;
      uint32_t st = 0u;
      uint32_t ph = 0u;
      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t grid_m_c = static_cast<uint32_t>(kWorldSize) * max_span;
        const uint32_t total_tiles = grid_m_c * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);

        const uint32_t step_n = num_ctas / grid_m_c;
        const uint32_t step_m = num_ctas - step_n * grid_m_c;
        uint32_t bid_n = eff_bid / grid_m_c;
        uint32_t gm = eff_bid - bid_n * grid_m_c;
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          const uint32_t step_r =
              (max_span == 4u) ? (gm >> 2)
                               : ((max_span == 2u) ? (gm >> 1)
                                                   : ((max_span == 1u) ? gm : (gm / max_span)));
          const uint32_t lt =
              (max_span == 4u) ? (gm & 3u)
                               : ((max_span == 2u) ? (gm & 1u)
                                                   : ((max_span == 1u) ? 0u : (gm - step_r * max_span)));
          const uint32_t owner_rank = ring_peer<kWorldSize>(p.rank, step_r);
          const uint32_t gtile = ((owner_rank * p.P + row_off) >> 7) + lt;
          const int32_t a_row = static_cast<int32_t>(gtile << 7);
          const int32_t b_row = static_cast<int32_t>(bid_n * kBN + c_rank * kCtaB);
          const int32_t sfa_r = static_cast<int32_t>(gtile);
          const int32_t sfb_r = static_cast<int32_t>(bid_n);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sa = pipe_base + st * kStageStride;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
            if constexpr (kCtaGroup == 2u) {
              const uint32_t full0 = full0_base + st * 8u;
              mbar_expect_tx_cluster(full0, kStageStride);
              tma_2cta(sa, &tma_a, kc, a_row, full0);
              tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
              tma_2cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, full0);
              tma_2cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, full0);
            } else {
              mbar_expect_tx_cta(&full_mbar[st], kStageStride);
              tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
              tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
              tma_1cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, &full_mbar[st]);
              tma_1cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
            }
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
          gm += step_m;
          bid_n += step_n;
          if (gm >= grid_m_c) {
            gm -= grid_m_c;
            ++bid_n;
          }
        }
      }
    }
  } else if (wid == 8u) {
    bar_sync_tmem_alloc();
    if (elect_one() && c_rank == 0u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t pbase = to_shared(pipe_base);
      const uint32_t base_a = make_desc_lo(pbase);
      const uint32_t base_b = make_desc_lo(pbase + kABytes);
      const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
      const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t t_st = 0u;
      uint32_t t_emp_ph = 1u;

      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t total_tiles = static_cast<uint32_t>(kWorldSize) * max_span * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          mbar_wait_sleep_cta(&tmem_empty_mbar[t_st], t_emp_ph);
          tc_fence_after();
          const uint32_t tmem_d = tmem_base + t_st * kBN;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t st_off = st * (kStageStride >> 4);
            const uint32_t da_lo = base_a + st_off;
            const uint32_t db_lo = base_b + st_off;
            const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
            const uint32_t sfb_col = sfa_col + 4u;
            if constexpr (kCtaGroup == 2u) {
              tc_cp_sf_2cta(sfa_col, pack_sf_desc(base_sfa + st_off));
              tc_cp_sf_2cta(sfb_col, pack_sf_desc(base_sfb + st_off));
            } else {
              tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfa + st_off));
              tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfb + st_off));
            }
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
              if constexpr (kCtaGroup == 2u) {
                tc_mma_mxfp8_2cta(
                    tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                    kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
              } else {
                tc_mma_mxfp8_1cta(
                    tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                    kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
              }
            }
            if constexpr (kCtaGroup == 2u) tc_commit_2cta(&empty_mbar[st]);
            else tc_commit_1cta(&empty_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
          if constexpr (kCtaGroup == 2u) tc_commit_2cta(&tmem_full_mbar[t_st]);
          else tc_commit_1cta(&tmem_full_mbar[t_st]);
          if (++t_st == kTmemStages) {
            t_st = 0u;
            t_emp_ph ^= 1u;
          }
        }
      }
    }
  } else {
    if (wid == 0u) {
      if constexpr (kCtaGroup == 2u) {
        tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_2cta();
      } else {
        tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_1cta();
      }
    }
    if (wid < 4u) bar_sync_tmem_alloc();

    pdl_wait();
    ctx = enter_direct_stage<256u>(p);

    const uint32_t n_packs = p.N >> 3;
    const uint32_t num_halves = div_ceil_u32(p.N, 64u);
    uint4* const local_base = reinterpret_cast<uint4*>(p.self_base);
    uint4* const out_u4 = reinterpret_cast<uint4*>(p.out);
    const bool do_stream = (p.stream_out != 0u);

    const uint32_t tmem_base = (wid < 4u) ? *tmem_base_smem : 0u;
    const uint32_t tmem_empty0_base =
        (wid < 4u && kCtaGroup == 2u) ? mapa_rank0(tmem_empty_mbar) : 0u;
    uint4* const s_warp = (wid < 4u) ? (s_epi + wid * 256u) : nullptr;
    uint32_t t_st = 0u;
    uint32_t t_ph = 0u;

    uint32_t cur_s = ctx.cur_stage;
    uint32_t dirty_s = ctx.dirty_stage;
    uint32_t next_s = ctx.next_stage;
    uint32_t dirty_packs_c = ctx.dirty_packs;

    for (uint32_t c = 0u; c < p.num_chunks; ++c) {
      const uint32_t row_off = c * p.m_chunk;
      const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
      const uint32_t half_packs_c = rows_c * 8u;
      const uint64_t shard_packs_c = static_cast<uint64_t>(num_halves) * half_packs_c;
      const uint32_t cur_dirty_c =
          static_cast<uint32_t>(static_cast<uint64_t>(kWorldSize) * shard_packs_c);
      const uint64_t cur_off_c = static_cast<uint64_t>(cur_s) * p.stage_packs;
      const uint4* const cur_local_c = local_base + cur_off_c;
      uint4* const dirty_local_c = local_base + static_cast<uint64_t>(dirty_s) * p.stage_packs;

      if (wid < 4u) {
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t grid_m_c = static_cast<uint32_t>(kWorldSize) * max_span;
        const uint32_t total_tiles = grid_m_c * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);
        const uint64_t rank_off_c = cur_off_c + static_cast<uint64_t>(p.rank) * shard_packs_c;

        const uint32_t step_n = num_ctas / grid_m_c;
        const uint32_t step_m = num_ctas - step_n * grid_m_c;
        uint32_t bid_n = eff_bid / grid_m_c;
        uint32_t gm = eff_bid - bid_n * grid_m_c;
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          const uint32_t step_r =
              (max_span == 4u) ? (gm >> 2)
                               : ((max_span == 2u) ? (gm >> 1)
                                                   : ((max_span == 1u) ? gm : (gm / max_span)));
          const uint32_t lt =
              (max_span == 4u) ? (gm & 3u)
                               : ((max_span == 2u) ? (gm & 1u)
                                                   : ((max_span == 1u) ? 0u : (gm - step_r * max_span)));
          const uint32_t owner_rank = ring_peer<kWorldSize>(p.rank, step_r);
          const uint32_t g_lo = owner_rank * p.P + row_off;
          const uint32_t g_hi = g_lo + rows_c;
          const uint32_t t_beg = g_lo >> 7;
          const uint32_t t_end = (g_hi + 127u) >> 7;
          const uint32_t gtile = t_beg + lt;
          const uint32_t gm_row0 = (gtile << 7) + wid * 32u;
          const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, owner_rank);

          if (wid == 0u) mbar_wait_sleep_cta(&tmem_full_mbar[t_st], t_ph);
          bar_sync_epilogue();
          tc_fence_after();
          drain_tmem_tile_128_lamport_chunked<kCtaGroup>(
              tmem_base + t_st * kBN, tmem_empty0_base, tmem_empty_mbar, t_st,
              s_warp, peer_base, (owner_rank == p.rank), rank_off_c, half_packs_c,
              gm_row0, g_lo, g_hi, (gtile < t_end), bid_n, n_packs, lane);
          if (++t_st == kTmemStages) {
            t_st = 0u;
            t_ph ^= 1u;
          }
          gm += step_m;
          bid_n += step_n;
          if (gm >= grid_m_c) {
            gm -= grid_m_c;
            ++bid_n;
          }
        }
      } else {
        const uint32_t ctid = tid - 128u;
        if (dirty_packs_c > 0u) {
          clear_stage_sentinel_strided(
              dirty_local_c, dirty_packs_c, raw_bid * 128u + ctid, num_ctas * 128u);
        }
        const FastDivU32& div_cur =
            (rows_c == p.m_chunk) ? p.div_tile_vecs : p.div_tail_vecs;
        direct_comm_reduce_shard<kWorldSize>(
            cur_local_c, out_u4, p, div_cur, half_packs_c, shard_packs_c, n_packs,
            row_off, raw_bid, num_ctas, ctid, do_stream);
      }

      if (c + 1u < p.num_chunks) {
        // Local GPU-only grid barrier (ZERO cross-GPU sync!): guarantees chunk c's dirty clear
        // & reduction finish before chunk c+1 pushes (preserving 3-stage Lamport safety).
        bar_sync_epi_comm();
        if (tid == 0u) {
          fence_acq_rel_gpu();
          const uint32_t target_gen = ld_acq_gpu_u32(&p.local_ws[kWsChunkBarGen]) + 1u;
          const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsChunkBarCnt], 1u) + 1u;
          if (done == num_ctas) {
            st_relaxed_gpu_u32(&p.local_ws[kWsChunkBarCnt], 0u);
            st_release_gpu_u32(&p.local_ws[kWsChunkBarGen], target_gen);
          } else {
            while (ld_acq_gpu_u32(&p.local_ws[kWsChunkBarGen]) != target_gen) {
            }
          }
        }
        bar_sync_epi_comm();
        dirty_packs_c = cur_dirty_c;
        dirty_s = cur_s;
        cur_s = next_s;
        next_s = (cur_s + 1u == 3u) ? 0u : (cur_s + 1u);
      } else {
        ctx.cur_stage = cur_s;
        ctx.dirty_stage = dirty_s;
        ctx.next_stage = next_s;
        final_cur_dirty = cur_dirty_c;
      }
    }
  }

  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
    if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(*tmem_base_smem);
  } else {
    __syncthreads();
    if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(*tmem_base_smem);
  }

  finish_direct_stage(p, ctx, final_cur_dirty);
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 4 & 5: NVSwitch Multicast 2-Slot Async Ping-Pong (`mc_single` & `mc_chunked`)
//   Used for `num_stages == 2` (MC-only 2-stage buffer) and `W >= 6` Large Prefill (`mc_base != 0`).
// ---------------------------------------------------------------------------

template <int kWorldSize, uint32_t kSyncThreads = kPersistThreads>
__device__ __forceinline__ void mc_enter_two_stage(const Mxfp8GemmRsParams& p) {
  const uint64_t large_flag_off = p.flag_base_bytes;
  const uint64_t mc_flag_off = large_flag_off + kLargeFlagBytes;
  const uint32_t ep6_snap = ld_relaxed_gpu_u32(&p.epochs[6]);
  const uint32_t ep5_snap = ld_relaxed_gpu_u32(&p.epochs[5]);
  if (ep6_snap != 0u && ld_relaxed_gpu_u32(&p.local_ws[kWsLastLargeEp]) == ep5_snap) {
    return;
  }

  auto sync_enter = []() {
    if constexpr (kSyncThreads == 256u) {
      bar_sync_epi_comm();
    } else {
      __syncthreads();
    }
  };

  const uint32_t target_gen = ld_acq_gpu_u32(&p.local_ws[kWsEnterGen]) + 1u;
  if (ep6_snap != 0u) {
    if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
      const uint32_t peer = ring_peer<kWorldSize>(p.rank, threadIdx.x);
      for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
        const uint32_t* cflag = large_flag_ptr(p.self_base + large_flag_off, c, 8u + peer);
        while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - ep5_snap) < 0) {
          nanosleep_ns(32u);
        }
      }
    }
    sync_enter();
    if (threadIdx.x == 0u) {
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsEnterCnt], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsEnterCnt], 0u);
        st_relaxed_gpu_u32(&p.local_ws[kWsLastLargeEp], ep5_snap);
        st_release_gpu_u32(&p.local_ws[kWsEnterGen], target_gen);
      } else {
        while (ld_acq_gpu_u32(&p.local_ws[kWsEnterGen]) != target_gen) {
          nanosleep_ns(32u);
        }
      }
    }
    sync_enter();
  } else {
    const uint32_t dirty2 = (p.num_stages >= 3u) ? ld_acq_gpu_u32(&p.epochs[4]) : 0u;
    if (dirty2 > 0u) {
      clear_stage_sentinel_strided(
          reinterpret_cast<uint4*>(p.self_base) + 2ull * p.stage_packs,
          dirty2,
          blockIdx.x * kSyncThreads + threadIdx.x,
          gridDim.x * kSyncThreads);
    }
    sync_enter();
    if (threadIdx.x == 0u) {
      if (dirty2 > 0u) fence_acq_rel_sys();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsEnterCnt], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsEnterCnt], 0u);
        uint32_t* const enter_mc =
            reinterpret_cast<uint32_t*>(p.mc_base + mc_flag_off) + kMcEnterSyncOff;
        uint32_t* const enter_uc =
            reinterpret_cast<uint32_t*>(p.self_base + mc_flag_off) + kMcEnterSyncOff;
        multimem_red_add1_rel_gpu(enter_mc);
        wait_ge_u32_gpu_tight(enter_uc, static_cast<uint32_t>(kWorldSize));
        (void)atomic_sub_acq_gpu(enter_uc, static_cast<uint32_t>(kWorldSize));
        st_relaxed_gpu_u32(&p.epochs[4], 0u);
        st_relaxed_gpu_u32(&p.local_ws[kWsLastLargeEp], ep5_snap);
        st_release_gpu_u32(&p.local_ws[kWsEnterGen], target_gen);
      } else {
        while (ld_acq_gpu_u32(&p.local_ws[kWsEnterGen]) != target_gen) {
          nanosleep_ns(32u);
        }
      }
    }
    sync_enter();
  }
}

__device__ __forceinline__ void store_32_bf16_l1na(
    __nv_bfloat16* row_ptr, uint32_t col0, const float (&r)[32], bool row_valid, uint32_t N) {
  if (row_valid && col0 < N) {
    st_l1noalloc_256b(row_ptr + col0, pack_8f32_to_bf16_u4(&r[0]), pack_8f32_to_bf16_u4(&r[8]));
    if (col0 + 16u < N) {
      st_l1noalloc_256b(
          row_ptr + col0 + 16u, pack_8f32_to_bf16_u4(&r[16]), pack_8f32_to_bf16_u4(&r[24]));
    }
  }
}

template <uint32_t kCtaGroup>
__device__ __forceinline__ void drain_tmem_tile_128_l1na(
    uint32_t tmem_d,
    uint32_t tmem_empty0_base,
    uint64_t* tmem_empty_mbar,
    uint32_t t_st,
    __nv_bfloat16* row_ptr,
    uint32_t col_base,
    bool row_valid,
    uint32_t N) {
  float r0[32], r1[32];
  tc_ld_32x32b_x32_issue(tmem_d, r0);
  tc_wait_ld();
  tc_ld_32x32b_x32_issue(tmem_d + 32u, r1);
  store_32_bf16_l1na(row_ptr, col_base, r0, row_valid, N);
  tc_wait_ld();
  tc_ld_32x32b_x32_issue(tmem_d + 64u, r0);
  store_32_bf16_l1na(row_ptr, col_base + 32u, r1, row_valid, N);
  tc_wait_ld();
  tc_ld_32x32b_x32_issue(tmem_d + 96u, r1);
  store_32_bf16_l1na(row_ptr, col_base + 64u, r0, row_valid, N);
  tc_wait_ld();
  tc_fence_before();
  if constexpr (kCtaGroup == 2u) {
    mbar_arrive_cluster(tmem_empty0_base + t_st * 8u);
  } else {
    mbar_arrive_cta(&tmem_empty_mbar[t_st]);
  }
  store_32_bf16_l1na(row_ptr, col_base + 96u, r1, row_valid, N);
}

template <int kWorldSize>
__device__ __forceinline__ void release_single_gemm_tile(
    uint32_t gemm_bid_m,
    uint32_t bid_n,
    uint32_t grid_m,
    uint32_t M_total,
    uint32_t rank_start,
    uint32_t rank_end,
    uint32_t P,
    const FastDivU32& div_P,
    uint32_t* flags_uc_base) {
  const uint32_t gemm_start = gemm_bid_m * 128u;
  const uint32_t gemm_end = (gemm_start + 128u < M_total) ? (gemm_start + 128u) : M_total;
  const uint32_t local_start = ((gemm_start > rank_start) ? gemm_start : rank_start) - rank_start;
  const uint32_t local_end = ((gemm_end < rank_end) ? gemm_end : rank_end) - rank_start;
  const uint32_t first_rs = fast_div_u32((local_start + 1u) * grid_m + P - 1u, div_P) - 1u;
  const uint32_t last_rs = fast_div_u32(local_end * grid_m + P - 1u, div_P) - 1u;
  const uint32_t num_consumers = last_rs - first_rs + 1u;
  uint32_t* const fptr = flags_uc_base + bid_n * grid_m + gemm_bid_m;
  const uint32_t old = atomic_add_relaxed_gpu(fptr, 1u);
  if (old == static_cast<uint32_t>(kWorldSize) + num_consumers - 1u) {
    st_relaxed_gpu_u32(fptr, 0u);
  }
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages>
__global__ __launch_bounds__(kPersistThreads, 1) void mxfp8_gemm_rs_mc_single_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmRsParams p) {
  static_assert(kCtaGroup == 1u || kCtaGroup == 2u);
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kMmaM = kBM * kCtaGroup;
  constexpr uint32_t kCtaB = kBN / kCtaGroup;
  constexpr uint32_t kTmemStages = 3u;
  constexpr uint32_t kTmemCols = 512u;
  constexpr uint32_t kSfTmemBase = kTmemStages * kBN;  // 384
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 512 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kMmaM, kBN);
  constexpr uint32_t kABytes = kBM * kBK;
  constexpr uint32_t kBBytes = kCtaB * kBK;
  constexpr uint32_t kSfaOff = kABytes + kBBytes;
  constexpr uint32_t kSfbOff = kSfaOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfbOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u);
  constexpr uint32_t kMaxTileRows = (kBM + static_cast<uint32_t>(kWorldSize) - 1u) /
                                    static_cast<uint32_t>(kWorldSize);
  constexpr uint32_t kVecIters = (kMaxTileRows * 16u + 127u) / 128u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kTmemStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kTmemStages);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t raw_bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t c_rank = (kCtaGroup == 2u) ? cluster_rank() : 0u;

  if (wid == 0u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], kCtaGroup);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kTmemStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 128u * kCtaGroup);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
  } else {
    __syncthreads();
  }

  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t grid_m = p.grid_m;
  const uint32_t grid_n = p.grid_n;
  const uint32_t total_tiles = grid_m * grid_n;
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t step_n = p.step_n;
  const uint32_t step_m = p.step_m;

  uint32_t slot = 0u;
  uint32_t need = 0u;
  uint32_t* flags_uc_base = nullptr;
  uint32_t* done_mc = nullptr;

  if (wid == 9u) {
    pdl_wait();
    if (elect_one()) {
      const uint32_t full0_base = (kCtaGroup == 2u) ? mapa_rank0(full_mbar) : 0u;
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t bid_n = fast_div_u32(raw_bid, p.div_grid_m);
      uint32_t bid_m = raw_bid - bid_n * grid_m;
      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        const int32_t a_row = static_cast<int32_t>(bid_m * kBM);
        const int32_t b_row = static_cast<int32_t>(bid_n * kBN + c_rank * kCtaB);
        const int32_t sfa_r = static_cast<int32_t>(bid_m);
        const int32_t sfb_r = static_cast<int32_t>(bid_n);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
          uint8_t* const sa = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
          if constexpr (kCtaGroup == 2u) {
            const uint32_t full0 = full0_base + st * 8u;
            mbar_expect_tx_cluster(full0, kStageStride);
            tma_2cta(sa, &tma_a, kc, a_row, full0);
            tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
            tma_2cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, full0);
            tma_2cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, full0);
          } else {
            mbar_expect_tx_cta(&full_mbar[st], kStageStride);
            tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
            tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
            tma_1cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, &full_mbar[st]);
            tma_1cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
          }
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
        bid_m += step_m;
        bid_n += step_n;
        if (bid_m >= grid_m) {
          bid_m -= grid_m;
          ++bid_n;
        }
      }
    }
  } else if (wid == 8u) {
    bar_sync_tmem_alloc();
    if (elect_one() && c_rank == 0u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t pbase = to_shared(pipe_base);
      const uint32_t base_a = make_desc_lo(pbase);
      const uint32_t base_b = make_desc_lo(pbase + kABytes);
      const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
      const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t t_st = 0u;
      uint32_t t_emp_ph = 1u;

      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        mbar_wait_sleep_cta(&tmem_empty_mbar[t_st], t_emp_ph);
        tc_fence_after();
        const uint32_t tmem_d = tmem_base + t_st * kBN;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], ph);
          tc_fence_after();
          const uint32_t st_off = st * (kStageStride >> 4);
          const uint32_t da_lo = base_a + st_off;
          const uint32_t db_lo = base_b + st_off;
          const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
          const uint32_t sfb_col = sfa_col + 4u;
          if constexpr (kCtaGroup == 2u) {
            tc_cp_sf_2cta(sfa_col, pack_sf_desc(base_sfa + st_off));
            tc_cp_sf_2cta(sfb_col, pack_sf_desc(base_sfb + st_off));
          } else {
            tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfa + st_off));
            tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfb + st_off));
          }
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
            if constexpr (kCtaGroup == 2u) {
              tc_mma_mxfp8_2cta(
                  tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                  kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
            } else {
              tc_mma_mxfp8_1cta(
                  tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                  kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
            }
          }
          if constexpr (kCtaGroup == 2u) tc_commit_2cta(&empty_mbar[st]);
          else tc_commit_1cta(&empty_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            ph ^= 1u;
          }
        }
        if constexpr (kCtaGroup == 2u) tc_commit_2cta(&tmem_full_mbar[t_st]);
        else tc_commit_1cta(&tmem_full_mbar[t_st]);
        if (++t_st == kTmemStages) {
          t_st = 0u;
          t_emp_ph ^= 1u;
        }
      }
    }
  } else {
    if (wid == 0u) {
      if constexpr (kCtaGroup == 2u) {
        tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_2cta();
      } else {
        tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_1cta();
      }
    }
    if (wid < 4u) bar_sync_tmem_alloc();

    pdl_wait();
    mc_enter_two_stage<kWorldSize, 256u>(p);

    const uint64_t stage_bytes = p.stage_packs * 16ull;
    const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
    flags_uc_base = reinterpret_cast<uint32_t*>(p.self_base + mc_flag_off);
    uint32_t* const flags_mc_base = reinterpret_cast<uint32_t*>(p.mc_base + mc_flag_off);
    slot = ld_relaxed_gpu_u32(flags_uc_base + kMcPingSlotOff) & 1u;
    need = ld_relaxed_gpu_u32(
        flags_uc_base + ((slot == 0u) ? kMcSlotNeed0Off : kMcSlotNeed1Off));
    const uint32_t slot_flag_base = slot * kMcSlotFlagStride;
    uint32_t* const slot_flags_uc = flags_uc_base + slot_flag_base;
    const uint32_t* const done_uc =
        flags_uc_base + ((slot == 0u) ? kMcSlotDone0Off : kMcSlotDone1Off);
    done_mc = flags_mc_base + ((slot == 0u) ? kMcSlotDone0Off : kMcSlotDone1Off);

    if (need != 0u) {
      if (tid == 0u) wait_ge_s32_gpu_tight(done_uc, need);
      bar_sync_epi_comm();
    }

    if (wid < 4u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t tmem_empty0_base = (kCtaGroup == 2u) ? mapa_rank0(tmem_empty_mbar) : 0u;
      __nv_bfloat16* const partial_uc = reinterpret_cast<__nv_bfloat16*>(
          p.self_base + static_cast<uint64_t>(slot) * stage_bytes);
      uint32_t t_st = 0u;
      uint32_t t_ph = 0u;

      uint32_t bid_n = fast_div_u32(raw_bid, p.div_grid_m);
      uint32_t bid_m = raw_bid - bid_n * grid_m;
      for (uint32_t bid = raw_bid; bid < total_tiles; bid += num_ctas) {
        const uint32_t m_base = bid_m * kBM;
        const uint32_t gm_row = m_base + tid;
        const bool row_valid = (gm_row < M_total);
        __nv_bfloat16* const row_ptr = partial_uc + static_cast<uint64_t>(gm_row) * p.N;

        if (wid == 0u) mbar_wait_sleep_cta(&tmem_full_mbar[t_st], t_ph);
        bar_sync_epilogue();
        tc_fence_after();
        drain_tmem_tile_128_l1na<kCtaGroup>(
            tmem_base + t_st * kBN, tmem_empty0_base, tmem_empty_mbar, t_st,
            row_ptr, bid_n * kBN, row_valid, p.N);
        bar_sync_epilogue();
        if (++t_st == kTmemStages) {
          t_st = 0u;
          t_ph ^= 1u;
        }

        if (m_base < M_total && tid < static_cast<uint32_t>(kWorldSize)) {
          const uint32_t m_end = (m_base + kBM < M_total) ? (m_base + kBM) : M_total;
          const uint32_t r_lo = fast_div_u32(m_base, p.div_P);
          const uint32_t r_hi = fast_div_u32(m_end - 1u, p.div_P);
          if (tid <= (r_hi - r_lo)) {
            const uint32_t owner = r_lo + tid;
            uint32_t* const fptr = reinterpret_cast<uint32_t*>(
                select_peer_by_rank<kWorldSize>(p, owner) + mc_flag_off) +
                (slot_flag_base + bid_n * grid_m + bid_m);
            red_async_rel_gpu(fptr);
          }
        }
        bid_m += step_m;
        bid_n += step_n;
        if (bid_m >= grid_m) {
          bid_m -= grid_m;
          ++bid_n;
        }
      }
    } else {
      const uint32_t ctid = tid - 128u;
      const uint32_t n_packs = p.N >> 3;
      const uint4* const mc_u4 = reinterpret_cast<const uint4*>(
          p.mc_base + static_cast<uint64_t>(slot) * stage_bytes);
      uint4* const out_u4 = reinterpret_cast<uint4*>(p.out);
      const uint32_t rank_start = p.rank * p.P;
      const uint32_t rank_end = rank_start + p.P;

      uint32_t bid_n = fast_div_u32(raw_bid, p.div_grid_m);
      uint32_t rs_bid_m = raw_bid - bid_n * grid_m;
      for (uint32_t tile_id = raw_bid; tile_id < total_tiles; tile_id += num_ctas) {
        const uint32_t local_row_start = fast_div_u32(rs_bid_m * p.P, p.div_grid_m);
        const uint32_t local_row_end = fast_div_u32((rs_bid_m + 1u) * p.P, p.div_grid_m);
        if (local_row_start < local_row_end) {
          const uint32_t global_row_start = rank_start + local_row_start;
          const uint32_t global_row_end = rank_start + local_row_end;
          const uint32_t gemm_bid_m0 = global_row_start / kBM;
          const uint32_t gemm_bid_m1 = (global_row_end - 1u) / kBM;

          if (ctid == 0u) {
            wait_ge_u32_gpu_sleep(
                slot_flags_uc + bid_n * grid_m + gemm_bid_m0,
                static_cast<uint32_t>(kWorldSize), 64u);
          } else if (ctid == 32u && gemm_bid_m1 != gemm_bid_m0) {
            wait_ge_u32_gpu_sleep(
                slot_flags_uc + bid_n * grid_m + gemm_bid_m1,
                static_cast<uint32_t>(kWorldSize), 64u);
          }
          bar_sync_comm();

          const uint32_t n_vec_base = (bid_n * kBN) >> 3;
          uint4 tmp[kVecIters];
#pragma unroll
          for (uint32_t it = 0u; it < kVecIters; ++it) {
            const uint32_t v = ctid + it * 128u;
            const uint32_t lr = local_row_start + (v >> 4);
            const uint32_t col_v = n_vec_base + (v & 15u);
            if (lr < local_row_end && col_v < n_packs) {
              tmp[it] = multimem_ld_reduce_bf16x8(
                  mc_u4 + static_cast<uint64_t>(rank_start + lr) * n_packs + col_v);
            }
          }
#pragma unroll
          for (uint32_t it = 0u; it < kVecIters; ++it) {
            const uint32_t v = ctid + it * 128u;
            const uint32_t lr = local_row_start + (v >> 4);
            const uint32_t col_v = n_vec_base + (v & 15u);
            if (lr < local_row_end && col_v < n_packs) {
              st_g_u32x4(out_u4 + static_cast<uint64_t>(lr) * n_packs + col_v, tmp[it]);
            }
          }
          bar_sync_comm();

          if (ctid == 0u) {
            release_single_gemm_tile<kWorldSize>(
                gemm_bid_m0, bid_n, grid_m, M_total, rank_start, rank_end, p.P, p.div_P,
                slot_flags_uc);
          } else if (ctid == 32u && gemm_bid_m1 != gemm_bid_m0) {
            release_single_gemm_tile<kWorldSize>(
                gemm_bid_m1, bid_n, grid_m, M_total, rank_start, rank_end, p.P, p.div_P,
                slot_flags_uc);
          }
        }
        rs_bid_m += step_m;
        bid_n += step_n;
        if (rs_bid_m >= grid_m) {
          rs_bid_m -= grid_m;
          ++bid_n;
        }
      }
    }
  }

  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
    if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(*tmem_base_smem);
  } else {
    __syncthreads();
    if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(*tmem_base_smem);
  }

  if (tid == 0u) {
    pdl_launch_dependents();
    const uint32_t done = atomic_add_rel_gpu(&p.local_ws[kWsExitDone], 1u) + 1u;
    if (done == num_ctas) {
      fence_acq_rel_gpu();
      st_relaxed_gpu_u32(&p.local_ws[kWsExitDone], 0u);
      multimem_red_add1_rel_gpu(done_mc);
      st_relaxed_gpu_u32(
          flags_uc_base + ((slot == 0u) ? kMcSlotNeed0Off : kMcSlotNeed1Off),
          need + static_cast<uint32_t>(kWorldSize));
      st_relaxed_gpu_u32(flags_uc_base + kMcPingSlotOff, slot ^ 1u);
      st_relaxed_gpu_u32(flags_uc_base + kMcAsyncActiveOff, 1u);
      const uint32_t used_packs = static_cast<uint32_t>(
          (static_cast<uint64_t>(M_total) * p.N) >> 3);
      if (used_packs > p.epochs[2u + slot]) st_relaxed_gpu_u32(&p.epochs[2u + slot], used_packs);
      st_relaxed_gpu_u32(&p.epochs[4], 0u);
      st_relaxed_gpu_u32(&p.epochs[0], (p.num_stages >= 3u) ? 2u : 0u);
      st_relaxed_gpu_u32(&p.epochs[6], 1u);
    }
  }
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages>
__global__ __launch_bounds__(kPersistThreads, 1) void mxfp8_gemm_rs_mc_chunked_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmRsParams p) {
  static_assert(kCtaGroup == 1u || kCtaGroup == 2u);
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kMmaM = kBM * kCtaGroup;
  constexpr uint32_t kCtaB = kBN / kCtaGroup;
  constexpr uint32_t kTmemStages = 3u;
  constexpr uint32_t kTmemCols = 512u;
  constexpr uint32_t kSfTmemBase = kTmemStages * kBN;  // 384
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 512 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kMmaM, kBN);
  constexpr uint32_t kABytes = kBM * kBK;
  constexpr uint32_t kBBytes = kCtaB * kBK;
  constexpr uint32_t kSfaOff = kABytes + kBBytes;
  constexpr uint32_t kSfbOff = kSfaOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfbOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u);
  constexpr uint32_t kMaxTileRows = (kBM + static_cast<uint32_t>(kWorldSize) - 1u) /
                                    static_cast<uint32_t>(kWorldSize);
  constexpr uint32_t kVecIters = (kMaxTileRows * 16u + 127u) / 128u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kTmemStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kTmemStages);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t raw_bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t c_rank = (kCtaGroup == 2u) ? cluster_rank() : 0u;

  if (wid == 0u && elect_one()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], kCtaGroup);
      mbar_init(&empty_mbar[s], 1u);
    }
#pragma unroll
    for (uint32_t e = 0u; e < kTmemStages; ++e) {
      mbar_init(&tmem_full_mbar[e], 1u);
      mbar_init(&tmem_empty_mbar[e], 128u * kCtaGroup);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
  } else {
    __syncthreads();
  }

  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint32_t grid_n = p.grid_n;
  const bool aligned_chunk = ((p.P & 127u) == 0u) && ((p.m_chunk & 127u) == 0u);
  uint32_t* flags_uc_base = nullptr;
  uint32_t base_need0 = 0u;
  uint32_t base_need1 = 0u;

  if (wid == 9u) {
    pdl_wait();
    if (elect_one()) {
      const uint32_t full0_base = (kCtaGroup == 2u) ? mapa_rank0(full_mbar) : 0u;
      uint32_t st = 0u;
      uint32_t ph = 0u;
      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t grid_m_c = static_cast<uint32_t>(kWorldSize) * max_span;
        const uint32_t total_tiles = grid_m_c * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);

        const uint32_t step_n = num_ctas / grid_m_c;
        const uint32_t step_m = num_ctas - step_n * grid_m_c;
        uint32_t bid_n = eff_bid / grid_m_c;
        uint32_t gm = eff_bid - bid_n * grid_m_c;
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          const uint32_t owner_rank =
              (max_span == 2u) ? (gm >> 1) : ((max_span == 1u) ? gm : (gm / max_span));
          const uint32_t lt =
              (max_span == 2u) ? (gm & 1u) : ((max_span == 1u) ? 0u : (gm - owner_rank * max_span));
          const uint32_t gtile = ((owner_rank * p.P + row_off) >> 7) + lt;
          const int32_t a_row = static_cast<int32_t>(gtile << 7);
          const int32_t b_row = static_cast<int32_t>(bid_n * kBN + c_rank * kCtaB);
          const int32_t sfa_r = static_cast<int32_t>(gtile);
          const int32_t sfb_r = static_cast<int32_t>(bid_n);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sa = pipe_base + st * kStageStride;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
            if constexpr (kCtaGroup == 2u) {
              const uint32_t full0 = full0_base + st * 8u;
              mbar_expect_tx_cluster(full0, kStageStride);
              tma_2cta(sa, &tma_a, kc, a_row, full0);
              tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
              tma_2cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, full0);
              tma_2cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, full0);
            } else {
              mbar_expect_tx_cta(&full_mbar[st], kStageStride);
              tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
              tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
              tma_1cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, &full_mbar[st]);
              tma_1cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
            }
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
          gm += step_m;
          bid_n += step_n;
          if (gm >= grid_m_c) {
            gm -= grid_m_c;
            ++bid_n;
          }
        }
      }
    }
  } else if (wid == 8u) {
    bar_sync_tmem_alloc();
    if (elect_one() && c_rank == 0u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t pbase = to_shared(pipe_base);
      const uint32_t base_a = make_desc_lo(pbase);
      const uint32_t base_b = make_desc_lo(pbase + kABytes);
      const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
      const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
      uint32_t st = 0u;
      uint32_t ph = 0u;
      uint32_t t_st = 0u;
      uint32_t t_emp_ph = 1u;

      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t total_tiles = static_cast<uint32_t>(kWorldSize) * max_span * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          mbar_wait_sleep_cta(&tmem_empty_mbar[t_st], t_emp_ph);
          tc_fence_after();
          const uint32_t tmem_d = tmem_base + t_st * kBN;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t st_off = st * (kStageStride >> 4);
            const uint32_t da_lo = base_a + st_off;
            const uint32_t db_lo = base_b + st_off;
            const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
            const uint32_t sfb_col = sfa_col + 4u;
            if constexpr (kCtaGroup == 2u) {
              tc_cp_sf_2cta(sfa_col, pack_sf_desc(base_sfa + st_off));
              tc_cp_sf_2cta(sfb_col, pack_sf_desc(base_sfb + st_off));
            } else {
              tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfa + st_off));
              tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfb + st_off));
            }
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
              if constexpr (kCtaGroup == 2u) {
                tc_mma_mxfp8_2cta(
                    tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                    kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
              } else {
                tc_mma_mxfp8_1cta(
                    tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                    kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
              }
            }
            if constexpr (kCtaGroup == 2u) tc_commit_2cta(&empty_mbar[st]);
            else tc_commit_1cta(&empty_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
          if constexpr (kCtaGroup == 2u) tc_commit_2cta(&tmem_full_mbar[t_st]);
          else tc_commit_1cta(&tmem_full_mbar[t_st]);
          if (++t_st == kTmemStages) {
            t_st = 0u;
            t_emp_ph ^= 1u;
          }
        }
      }
    }
  } else {
    if (wid == 0u) {
      if constexpr (kCtaGroup == 2u) {
        tmem_alloc_2cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_2cta();
      } else {
        tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
        tmem_relinquish_1cta();
      }
    }
    if (wid < 4u) bar_sync_tmem_alloc();

    pdl_wait();
    mc_enter_two_stage<kWorldSize, 256u>(p);

    const uint64_t stage_bytes = p.stage_packs * 16ull;
    const uint64_t mc_flag_off = p.flag_base_bytes + kLargeFlagBytes;
    flags_uc_base = reinterpret_cast<uint32_t*>(p.self_base + mc_flag_off);
    uint32_t* const flags_mc_base = reinterpret_cast<uint32_t*>(p.mc_base + mc_flag_off);
    uint32_t* const done0_mc = flags_mc_base + kMcSlotDone0Off;
    uint32_t* const done1_mc = flags_mc_base + kMcSlotDone1Off;
    uint32_t* const done0_uc = flags_uc_base + kMcSlotDone0Off;
    uint32_t* const done1_uc = flags_uc_base + kMcSlotDone1Off;
    base_need0 = ld_relaxed_gpu_u32(flags_uc_base + kMcSlotNeed0Off);
    base_need1 = ld_relaxed_gpu_u32(flags_uc_base + kMcSlotNeed1Off);

    if (p.num_slots == 1u && base_need1 != 0u) {
      if (tid == 0u) wait_ge_s32_gpu_sleep(done1_uc, base_need1);
      bar_sync_epi_comm();
    }

    if (wid < 4u) {
      const uint32_t tmem_base = *tmem_base_smem;
      const uint32_t tmem_empty0_base = (kCtaGroup == 2u) ? mapa_rank0(tmem_empty_mbar) : 0u;
      uint32_t t_st = 0u;
      uint32_t t_ph = 0u;

      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t slot = (p.num_slots == 2u) ? (c & 1u) : 0u;
        const uint32_t wait_target =
            ((slot == 0u) ? base_need0 : base_need1) +
            ((p.num_slots == 2u) ? (c >> 1) : c) * static_cast<uint32_t>(kWorldSize);
        if (wait_target != 0u) {
          if (tid == 0u) {
            wait_ge_s32_gpu_sleep((slot == 0u) ? done0_uc : done1_uc, wait_target);
          }
          bar_sync_epilogue();
        }

        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t grid_m_c = static_cast<uint32_t>(kWorldSize) * max_span;
        const uint32_t total_tiles = grid_m_c * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);
        const uint32_t slot_flag_base = slot * kMcSlotFlagStride;
        __nv_bfloat16* const partial_uc = reinterpret_cast<__nv_bfloat16*>(
            p.self_base + static_cast<uint64_t>(slot) * stage_bytes);

        const uint32_t step_n = num_ctas / grid_m_c;
        const uint32_t step_m = num_ctas - step_n * grid_m_c;
        uint32_t bid_n = eff_bid / grid_m_c;
        uint32_t gm = eff_bid - bid_n * grid_m_c;
        for (uint32_t bid = eff_bid; bid < total_tiles; bid += num_ctas) {
          const uint32_t owner_rank =
              (max_span == 2u) ? (gm >> 1) : ((max_span == 1u) ? gm : (gm / max_span));
          const uint32_t lt =
              (max_span == 2u) ? (gm & 1u) : ((max_span == 1u) ? 0u : (gm - owner_rank * max_span));
          const uint32_t g_lo = owner_rank * p.P + row_off;
          const uint32_t g_hi = g_lo + rows_c;
          const uint32_t t_beg = g_lo >> 7;
          const uint32_t t_end = (g_hi + 127u) >> 7;
          const uint32_t gtile = t_beg + lt;
          const uint32_t gm_row = (gtile << 7) + tid;
          const bool row_valid = (gtile < t_end) && (gm_row >= g_lo) && (gm_row < g_hi);
          const uint32_t local_row = row_valid ? (gm_row - g_lo) : 0u;
          __nv_bfloat16* const row_ptr =
              partial_uc + static_cast<uint64_t>(owner_rank * rows_c + local_row) * p.N;

          if (wid == 0u) mbar_wait_sleep_cta(&tmem_full_mbar[t_st], t_ph);
          bar_sync_epilogue();
          tc_fence_after();
          drain_tmem_tile_128_l1na<kCtaGroup>(
              tmem_base + t_st * kBN, tmem_empty0_base, tmem_empty_mbar, t_st,
              row_ptr, bid_n * kBN, row_valid, p.N);
          bar_sync_epilogue();
          if (++t_st == kTmemStages) {
            t_st = 0u;
            t_ph ^= 1u;
          }

          if (gtile < t_end && tid < 2u) {
            const uint32_t t_lo = gtile << 7;
            const uint32_t t_hi = t_lo + kBM;
            const uint32_t ov_lo = ((t_lo > g_lo) ? t_lo : g_lo) - g_lo;
            const uint32_t ov_hi = ((t_hi < g_hi) ? t_hi : g_hi) - g_lo;
            const uint32_t lm0 = ov_lo >> 7;
            const uint32_t lm1 = (ov_hi - 1u) >> 7;
            if (tid == 0u) {
              const uint32_t flag_idx = slot_flag_base + bid_n * m_tiles_r + lm0;
              uint32_t* const fptr = reinterpret_cast<uint32_t*>(
                  select_peer_by_rank<kWorldSize>(p, owner_rank) + mc_flag_off) + flag_idx;
              red_async_rel_gpu(fptr);
            } else if (lm1 != lm0) {
              const uint32_t flag_idx = slot_flag_base + bid_n * m_tiles_r + lm1;
              uint32_t* const fptr = reinterpret_cast<uint32_t*>(
                  select_peer_by_rank<kWorldSize>(p, owner_rank) + mc_flag_off) + flag_idx;
              red_async_rel_gpu(fptr);
            }
          }
          gm += step_m;
          bid_n += step_n;
          if (gm >= grid_m_c) {
            gm -= grid_m_c;
            ++bid_n;
          }
        }
      }
    } else {
      const uint32_t ctid = tid - 128u;
      const uint32_t n_packs = p.N >> 3;
      uint4* const out_u4 = reinterpret_cast<uint4*>(p.out);
      const bool do_stream = (p.stream_out != 0u);

      for (uint32_t c = 0u; c < p.num_chunks; ++c) {
        const uint32_t slot = (p.num_slots == 2u) ? (c & 1u) : 0u;
        const uint32_t wait_target =
            ((slot == 0u) ? base_need0 : base_need1) +
            ((p.num_slots == 2u) ? (c >> 1) : c) * static_cast<uint32_t>(kWorldSize);
        if (wait_target != 0u) {
          if (ctid == 0u) {
            wait_ge_s32_gpu_sleep((slot == 0u) ? done0_uc : done1_uc, wait_target);
          }
          bar_sync_comm();
        }

        const uint32_t row_off = c * p.m_chunk;
        const uint32_t rows_c = (p.P - row_off < p.m_chunk) ? (p.P - row_off) : p.m_chunk;
        const uint32_t m_tiles_r = div_ceil_u32(rows_c, kBM);
        const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
        const uint32_t grid_m_c = static_cast<uint32_t>(kWorldSize) * max_span;
        const uint32_t total_tiles = grid_m_c * grid_n;
        const uint32_t rot = (c * (total_tiles % num_ctas)) % num_ctas;
        const uint32_t eff_bid =
            (raw_bid + rot >= num_ctas) ? (raw_bid + rot - num_ctas) : (raw_bid + rot);
        const uint32_t slot_flag_base = slot * kMcSlotFlagStride;
        uint32_t* const slot_flags_uc = flags_uc_base + slot_flag_base;
        const uint4* const mc_u4 = reinterpret_cast<const uint4*>(
            p.mc_base + static_cast<uint64_t>(slot) * stage_bytes);
        const uint32_t rank_partial_row_base = p.rank * rows_c;

        auto lm_prod_count = [&](uint32_t lm) -> uint32_t {
          const uint32_t lm_lo = lm << 7;
          const uint32_t lm_hi = (lm_lo + kBM < rows_c) ? (lm_lo + kBM) : rows_c;
          const uint32_t rg0 = p.rank * p.P + row_off + lm_lo;
          const uint32_t rg1 = p.rank * p.P + row_off + lm_hi;
          const uint32_t n_hit = ((rg1 - 1u) >> 7) - (rg0 >> 7) + 1u;
          return static_cast<uint32_t>(kWorldSize) * n_hit;
        };
        auto release_chunk_lm = [&](uint32_t bid_n_cur, uint32_t lm) {
          const uint32_t lm_lo = lm << 7;
          const uint32_t lm_hi = (lm_lo + kBM < rows_c) ? (lm_lo + kBM) : rows_c;
          const uint32_t n_prod = lm_prod_count(lm);
          uint32_t n_cons;
          if (rows_c < grid_m_c) {
            n_cons = lm_hi - lm_lo;
          } else {
            const uint32_t first_rs = ((lm_lo + 1u) * grid_m_c + rows_c - 1u) / rows_c - 1u;
            const uint32_t last_rs = (lm_hi * grid_m_c + rows_c - 1u) / rows_c - 1u;
            n_cons = last_rs - first_rs + 1u;
          }
          uint32_t* const fptr = slot_flags_uc + bid_n_cur * m_tiles_r + lm;
          const uint32_t old = atomic_add_relaxed_gpu(fptr, 1u);
          if (old == n_prod + n_cons - 1u) {
            st_relaxed_gpu_u32(fptr, 0u);
          }
        };

        const uint32_t step_n = num_ctas / grid_m_c;
        const uint32_t step_m = num_ctas - step_n * grid_m_c;
        uint32_t bid_n = eff_bid / grid_m_c;
        uint32_t rs_gm = eff_bid - bid_n * grid_m_c;
        for (uint32_t tile_id = eff_bid; tile_id < total_tiles; tile_id += num_ctas) {
          const uint32_t local_row_start = (rs_gm * rows_c) / grid_m_c;
          const uint32_t local_row_end = ((rs_gm + 1u) * rows_c) / grid_m_c;
          if (local_row_start < local_row_end) {
            const uint32_t lm0 = local_row_start >> 7;
            const uint32_t lm1 = (local_row_end - 1u) >> 7;

            if (ctid == 0u) {
              wait_ge_u32_gpu_sleep(
                  slot_flags_uc + bid_n * m_tiles_r + lm0, lm_prod_count(lm0), 64u);
            } else if (ctid == 32u && lm1 != lm0) {
              wait_ge_u32_gpu_sleep(
                  slot_flags_uc + bid_n * m_tiles_r + lm1, lm_prod_count(lm1), 64u);
            }
            bar_sync_comm();

            const uint32_t n_vec_base = (bid_n * kBN) >> 3;
            uint4 tmp[kVecIters];
#pragma unroll
            for (uint32_t it = 0u; it < kVecIters; ++it) {
              const uint32_t v = ctid + it * 128u;
              const uint32_t lr = local_row_start + (v >> 4);
              const uint32_t col_v = n_vec_base + (v & 15u);
              if (lr < local_row_end && col_v < n_packs) {
                tmp[it] = multimem_ld_reduce_bf16x8(
                    mc_u4 + static_cast<uint64_t>(rank_partial_row_base + lr) * n_packs + col_v);
              }
            }
#pragma unroll
            for (uint32_t it = 0u; it < kVecIters; ++it) {
              const uint32_t v = ctid + it * 128u;
              const uint32_t lr = local_row_start + (v >> 4);
              const uint32_t col_v = n_vec_base + (v & 15u);
              if (lr < local_row_end && col_v < n_packs) {
                uint4* const dst = out_u4 + static_cast<uint64_t>(row_off + lr) * n_packs + col_v;
                if (do_stream) st_cs_u32x4(dst, tmp[it]);
                else st_g_u32x4(dst, tmp[it]);
              }
            }
            bar_sync_comm();

            if (ctid == 0u) {
              release_chunk_lm(bid_n, lm0);
            } else if (ctid == 32u && lm1 != lm0) {
              release_chunk_lm(bid_n, lm1);
            }
          }
          rs_gm += step_m;
          bid_n += step_n;
          if (rs_gm >= grid_m_c) {
            rs_gm -= grid_m_c;
            ++bid_n;
          }
        }

        bar_sync_comm();
        if (ctid == 0u) {
          uint32_t* const lcnt = &p.local_ws[(slot == 0u) ? kWsChunkDone0 : kWsChunkDone1];
          const uint32_t done = atomic_add_rel_gpu(lcnt, 1u) + 1u;
          if (done == num_ctas) {
            fence_acq_rel_gpu();
            st_relaxed_gpu_u32(lcnt, 0u);
            multimem_red_add1_rel_gpu((slot == 0u) ? done0_mc : done1_mc);
          }
        }
      }
    }
  }

  if constexpr (kCtaGroup == 2u) {
    cluster_sync();
    if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(*tmem_base_smem);
  } else {
    __syncthreads();
    if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(*tmem_base_smem);
  }

  if (tid == 0u) {
    pdl_launch_dependents();
    const uint32_t done = atomic_add_rel_gpu(&p.local_ws[kWsExitDone], 1u) + 1u;
    if (done == num_ctas) {
      fence_acq_rel_gpu();
      st_relaxed_gpu_u32(&p.local_ws[kWsExitDone], 0u);
      const uint32_t add0 = (p.num_slots == 2u)
                                ? (((p.num_chunks + 1u) >> 1) * static_cast<uint32_t>(kWorldSize))
                                : (p.num_chunks * static_cast<uint32_t>(kWorldSize));
      const uint32_t add1 = (p.num_slots == 2u && p.num_chunks >= 2u)
                                ? ((p.num_chunks >> 1) * static_cast<uint32_t>(kWorldSize))
                                : 0u;
      st_relaxed_gpu_u32(flags_uc_base + kMcSlotNeed0Off, base_need0 + add0);
      if (add1 != 0u) {
        st_relaxed_gpu_u32(flags_uc_base + kMcSlotNeed1Off, base_need1 + add1);
      }
      st_relaxed_gpu_u32(flags_uc_base + kMcPingSlotOff, (p.num_slots == 2u) ? (p.num_chunks & 1u) : 0u);
      st_relaxed_gpu_u32(flags_uc_base + kMcAsyncActiveOff, 1u);
      const uint64_t used_packs =
          (p.num_slots == 2u && p.num_chunks >= 2u)
              ? (p.stage_packs + ((static_cast<uint64_t>(kWorldSize) * p.m_chunk * p.N) >> 3))
              : ((static_cast<uint64_t>(kWorldSize) * p.m_chunk * p.N) >> 3);
      const uint32_t d0 = static_cast<uint32_t>(
          used_packs < p.stage_packs ? used_packs : p.stage_packs);
      const uint32_t d1 = static_cast<uint32_t>(
          used_packs > p.stage_packs ? (used_packs - p.stage_packs) : 0ull);
      if (d0 > p.epochs[2]) st_relaxed_gpu_u32(&p.epochs[2], d0);
      if (d1 > p.epochs[3]) st_relaxed_gpu_u32(&p.epochs[3], d1);
      st_relaxed_gpu_u32(&p.epochs[4], 0u);
      st_relaxed_gpu_u32(&p.epochs[0], (p.num_stages >= 3u) ? 2u : 0u);
      st_relaxed_gpu_u32(&p.epochs[6], 1u);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 6: Tiny-Stage P2P Fallback (when 1 row exceeds `stage_bytes`)
//   1-SM `128_M x 128_N` MXFP8 with 128-row-aligned `gtile` tiling, zero SMEM
//   epilogue buffer (direct TMEM -> global/peer P2P), multi-slot ring + FP32 RS.
// ---------------------------------------------------------------------------

template <int kWorldSize>
__device__ __forceinline__ void p2p_enter_from_direct(
    const Mxfp8GemmRsParams& p, uint64_t flag_off, uint32_t ep_base) {
  if (blockIdx.x == 0u && threadIdx.x >= 1u &&
      threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t dst_rank = ring_peer<kWorldSize>(p.rank, threadIdx.x);
    const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_rank);
    st_release_sys_u32(large_flag_ptr(peer_base + flag_off, 0u, 16u + p.rank), ep_base);
  }
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t src = ring_peer<kWorldSize>(p.rank, threadIdx.x);
    const uint32_t* eflag = large_flag_ptr(p.self_base + flag_off, 0u, 16u + src);
    while (static_cast<int32_t>(ld_acq_sys_u32(eflag) - ep_base) < 0) {
    }
  }
  __syncthreads();
  const uint32_t dirty2 = (p.num_stages >= 3u) ? ld_acq_gpu_u32(&p.epochs[4]) : 0u;
  if (dirty2 > 0u) {
    clear_stage_sentinel_strided(
        reinterpret_cast<uint4*>(p.self_base) + 2ull * p.stage_packs,
        dirty2,
        blockIdx.x * kP2pThreads + threadIdx.x,
        gridDim.x * kP2pThreads);
    __syncthreads();
    if (threadIdx.x == 0u) {
      fence_acq_rel_sys();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsP2pEnterCnt], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsP2pEnterCnt], 0u);
        st_release_gpu_u32(&p.local_ws[kWsP2pEnterPhase], ep_base);
      } else {
        while (static_cast<int32_t>(ld_acq_gpu_u32(&p.local_ws[kWsP2pEnterPhase]) - ep_base) < 0) {
        }
      }
    }
    __syncthreads();
  }
}

template <int kWorldSize>
__device__ __forceinline__ void p2p_enter_from_large(
    const Mxfp8GemmRsParams& p, uint64_t flag_off, uint32_t prev_ep, uint32_t ep_base) {
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t peer = ring_peer<kWorldSize>(p.rank, threadIdx.x);
    for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
      const uint32_t* cflag = large_flag_ptr(p.self_base + flag_off, c, 8u + peer);
      while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - prev_ep) < 0) {
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsP2pEnterCnt], 1u) + 1u;
    if (done == gridDim.x) {
      st_relaxed_gpu_u32(&p.local_ws[kWsP2pEnterCnt], 0u);
      st_release_gpu_u32(&p.local_ws[kWsP2pEnterPhase], ep_base);
    } else {
      while (static_cast<int32_t>(ld_acq_gpu_u32(&p.local_ws[kWsP2pEnterPhase]) - ep_base) < 0) {
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void store_32_bf16_g(
    uint4* row_u4, uint32_t vec_col0, const float (&r)[32], bool row_valid, uint64_t n_packs) {
  if (!row_valid) return;
  if (vec_col0 + 0u < n_packs) st_g_u32x4(row_u4 + vec_col0 + 0u, pack_8f32_to_bf16_u4(&r[0]));
  if (vec_col0 + 1u < n_packs) st_g_u32x4(row_u4 + vec_col0 + 1u, pack_8f32_to_bf16_u4(&r[8]));
  if (vec_col0 + 2u < n_packs) st_g_u32x4(row_u4 + vec_col0 + 2u, pack_8f32_to_bf16_u4(&r[16]));
  if (vec_col0 + 3u < n_packs) st_g_u32x4(row_u4 + vec_col0 + 3u, pack_8f32_to_bf16_u4(&r[24]));
}

template <int kWorldSize, uint32_t kStages>
__global__ __launch_bounds__(kP2pThreads, 1) void mxfp8_gemm_rs_p2p_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    Mxfp8GemmRsParams p) {
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kTmemStages = 3u;
  constexpr uint32_t kTmemCols = 512u;
  constexpr uint32_t kSfTmemBase = kTmemStages * kBN;  // 384
  static_assert(kSfTmemBase + kStages * 8u <= kTmemCols, "SF TMEM slots exceed 512 cols");
  constexpr uint32_t kIdesc = make_mxfp8_idesc(kBM, kBN);
  constexpr uint32_t kABytes = kBM * kBK;
  constexpr uint32_t kBBytes = kBN * kBK;
  constexpr uint32_t kSfaOff = kABytes + kBBytes;
  constexpr uint32_t kSfbOff = kSfaOff + kSfAtomBytes;
  constexpr uint32_t kStageStride = kSfbOff + kSfAtomBytes;
  static_assert((kStageStride & 1023u) == 0u);

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + kTmemStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + kTmemStages);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint64_t flag_off = p.flag_base_bytes;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid < kTmemStages) {
      mbar_init(&tmem_full_mbar[tid], 1u);
      mbar_init(&tmem_empty_mbar[tid], 128u);
    }
    fence_barrier_init();
  } else if (wid == 1u && elect_one()) {
    prefetch_tensormap(&tma_a);
    prefetch_tensormap(&tma_b);
    prefetch_tensormap(&tma_sfa);
    prefetch_tensormap(&tma_sfb);
  }
  __syncthreads();

  pdl_wait();
  const uint32_t prev_ep = ld_acq_gpu_u32(&p.epochs[5]);
  const uint32_t last_was_large = ld_acq_gpu_u32(&p.epochs[6]);
  const uint32_t ep_base = prev_ep + 1u;
  if (last_was_large == 0u) {
    p2p_enter_from_direct<kWorldSize>(p, flag_off, ep_base);
  } else {
    p2p_enter_from_large<kWorldSize>(p, flag_off, prev_ep, ep_base);
  }

  const uint32_t tmem_base = *tmem_base_smem;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const uint64_t n_packs = static_cast<uint64_t>(p.N) >> 3;
  const uint32_t pbase = to_shared(pipe_base);
  const uint32_t base_a = make_desc_lo(pbase);
  const uint32_t base_b = make_desc_lo(pbase + kABytes);
  const uint32_t base_sfa = make_desc_lo(pbase + kSfaOff);
  const uint32_t base_sfb = make_desc_lo(pbase + kSfbOff);
  const bool aligned_chunk = ((p.P & 127u) == 0u) && ((p.m_chunk & 127u) == 0u);
  const uint32_t max_span = aligned_chunk ? 1u : 2u;  // p.m_chunk <= 128 -> m_tiles_r == 1
  const uint32_t tiles_per_chunk = static_cast<uint32_t>(kWorldSize) * max_span * p.grid_n;

  uint32_t st = 0u;
  uint32_t ph = 0u;
  uint32_t t_st = 0u;
  uint32_t t_emp_ph = 1u;
  uint32_t t_full_ph = 0u;

  for (uint32_t c = 0u; c < p.num_chunks; ++c) {
    const uint32_t slot = c % p.num_slots;
    const uint32_t ep_c = ep_base + c;
    const uint32_t row_beg = c * p.m_chunk;
    const uint32_t m_rows = (p.P - row_beg < p.m_chunk) ? (p.P - row_beg) : p.m_chunk;

    if (c >= p.num_slots) {
      if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
        const uint32_t peer = ring_peer<kWorldSize>(p.rank, tid);
        const uint32_t* cflag = large_flag_ptr(p.self_base + flag_off, 1u + slot, 16u + peer);
        const uint32_t need = ep_c - p.num_slots;
        while (static_cast<int32_t>(ld_acq_sys_u32(cflag) - need) < 0) {
        }
      }
      __syncthreads();
    }

    if (wid == 4u) {
      if (elect_one()) {
        for (uint32_t t = blockIdx.x; t < tiles_per_chunk; t += gridDim.x) {
          const uint32_t span_n = max_span * p.grid_n;
          const uint32_t dst_step = t / span_n;
          const uint32_t rem = t - dst_step * span_n;
          const uint32_t n_tile = (max_span == 1u) ? rem : (rem >> 1);
          const uint32_t lt = (max_span == 1u) ? 0u : (rem & 1u);
          const uint32_t dst_rank = ring_peer<kWorldSize>(p.rank, dst_step);
          const uint32_t gtile = ((dst_rank * p.P + row_beg) >> 7) + lt;
          const int32_t a_row = static_cast<int32_t>(gtile << 7);
          const int32_t b_row = static_cast<int32_t>(n_tile * kBN);
          const int32_t sfa_r = static_cast<int32_t>(gtile);
          const int32_t sfb_r = static_cast<int32_t>(n_tile);
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&empty_mbar[st], ph ^ 1u);
            uint8_t* const sa = pipe_base + st * kStageStride;
            const int32_t kc = static_cast<int32_t>(kt * kBK);
            const int32_t sf_c0 = static_cast<int32_t>(kt * 128u);
            mbar_expect_tx_cta(&full_mbar[st], kStageStride);
            tma_1cta(sa, &tma_a, kc, a_row, &full_mbar[st]);
            tma_1cta(sa + kABytes, &tma_b, kc, b_row, &full_mbar[st]);
            tma_1cta(sa + kSfaOff, &tma_sfa, sf_c0, sfa_r, &full_mbar[st]);
            tma_1cta(sa + kSfbOff, &tma_sfb, sf_c0, sfb_r, &full_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
        }
      }
    } else if (wid == 5u) {
      if (elect_one()) {
        for (uint32_t t = blockIdx.x; t < tiles_per_chunk; t += gridDim.x) {
          mbar_wait_sleep_cta(&tmem_empty_mbar[t_st], t_emp_ph);
          tc_fence_after();
          const uint32_t tmem_d = tmem_base + t_st * kBN;
#pragma unroll 1
          for (uint32_t kt = 0u; kt < num_k_tiles; ++kt) {
            mbar_wait_sleep_cta(&full_mbar[st], ph);
            tc_fence_after();
            const uint32_t st_off = st * (kStageStride >> 4);
            const uint32_t da_lo = base_a + st_off;
            const uint32_t db_lo = base_b + st_off;
            const uint32_t sfa_col = tmem_base + kSfTmemBase + st * 8u;
            const uint32_t sfb_col = sfa_col + 4u;
            tc_cp_sf_1cta(sfa_col, pack_sf_desc(base_sfa + st_off));
            tc_cp_sf_1cta(sfb_col, pack_sf_desc(base_sfb + st_off));
#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
              const uint32_t kIdescK = kIdesc | (ks << 4) | (ks << 29);
              tc_mma_mxfp8_1cta(
                  tmem_d, pack_sw128_desc(da_lo + ks * 2u), pack_sw128_desc(db_lo + ks * 2u),
                  kIdescK, sfa_col, sfb_col, (kt == 0u && ks == 0u) ? 0u : 1u);
            }
            tc_commit_1cta(&empty_mbar[st]);
            if (++st == kStages) {
              st = 0u;
              ph ^= 1u;
            }
          }
          tc_commit_1cta(&tmem_full_mbar[t_st]);
          if (++t_st == kTmemStages) {
            t_st = 0u;
            t_emp_ph ^= 1u;
          }
        }
      }
    } else {
      for (uint32_t t = blockIdx.x; t < tiles_per_chunk; t += gridDim.x) {
        const uint32_t span_n = max_span * p.grid_n;
        const uint32_t dst_step = t / span_n;
        const uint32_t rem = t - dst_step * span_n;
        const uint32_t n_tile = (max_span == 1u) ? rem : (rem >> 1);
        const uint32_t lt = (max_span == 1u) ? 0u : (rem & 1u);
        const uint32_t dst_rank = ring_peer<kWorldSize>(p.rank, dst_step);
        const uint32_t g_lo = dst_rank * p.P + row_beg;
        const uint32_t g_hi = g_lo + m_rows;
        const uint32_t t_beg = g_lo >> 7;
        const uint32_t t_end = (g_hi + 127u) >> 7;
        const uint32_t gtile = t_beg + lt;
        const uint32_t gm_row = (gtile << 7) + tid;
        const bool row_valid = (gtile < t_end) && (gm_row >= g_lo) && (gm_row < g_hi);
        const uint32_t local_row = row_valid ? (gm_row - g_lo) : 0u;

        uint4* dst_base;
        if (dst_step == 0u) {
          dst_base = reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg) * n_packs;
        } else {
          const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_rank);
          const uint32_t slot_on_dst = (p.rank < dst_rank) ? p.rank : (p.rank - 1u);
          dst_base = reinterpret_cast<uint4*>(peer_base) +
                     static_cast<uint64_t>(slot) * p.slot_packs +
                     static_cast<uint64_t>(slot_on_dst) * p.slice_packs;
        }
        uint4* const row_u4 = dst_base + static_cast<uint64_t>(local_row) * n_packs;
        const uint32_t vec_base = (n_tile * kBN) >> 3;

        if (wid == 0u) mbar_wait_sleep_cta(&tmem_full_mbar[t_st], t_full_ph);
        bar_sync_epilogue();
        tc_fence_after();
        const uint32_t tmem_d = tmem_base + t_st * kBN;
        float r0[32], r1[32];
        tc_ld_32x32b_x32_issue(tmem_d, r0);
        tc_wait_ld();
        tc_ld_32x32b_x32_issue(tmem_d + 32u, r1);
        store_32_bf16_g(row_u4, vec_base + 0u, r0, row_valid, n_packs);
        tc_wait_ld();
        tc_ld_32x32b_x32_issue(tmem_d + 64u, r0);
        store_32_bf16_g(row_u4, vec_base + 4u, r1, row_valid, n_packs);
        tc_wait_ld();
        tc_ld_32x32b_x32_issue(tmem_d + 96u, r1);
        store_32_bf16_g(row_u4, vec_base + 8u, r0, row_valid, n_packs);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_cta(&tmem_empty_mbar[t_st]);
        store_32_bf16_g(row_u4, vec_base + 12u, r1, row_valid, n_packs);
        bar_sync_epilogue();

        if (++t_st == kTmemStages) {
          t_st = 0u;
          t_full_ph ^= 1u;
        }
      }
    }

    __syncthreads();
    if (tid == 0u) {
      fence_acq_rel_sys();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsP2pSentBase + slot], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsP2pSentBase + slot], 0u);
#pragma unroll
        for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
          const uint32_t dst_r = ring_peer<kWorldSize>(p.rank, s);
          const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_r);
          st_relaxed_sys_u32(large_flag_ptr(peer_base + flag_off, 1u + slot, p.rank), ep_c);
        }
      }
    }
    if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
      const uint32_t src = ring_peer<kWorldSize>(p.rank, tid);
      const uint32_t* dflag = large_flag_ptr(p.self_base + flag_off, 1u + slot, src);
      while (static_cast<int32_t>(ld_acq_sys_u32(dflag) - ep_c) < 0) {
      }
    }
    __syncthreads();

    const uint64_t total_packs = static_cast<uint64_t>(m_rows) * n_packs;
    uint4* const out_u4 =
        reinterpret_cast<uint4*>(p.out) + static_cast<uint64_t>(row_beg) * n_packs;
    const uint4* const slot_base =
        reinterpret_cast<const uint4*>(p.self_base) + static_cast<uint64_t>(slot) * p.slot_packs;
    const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * kP2pThreads + tid;
    const uint64_t gstride = static_cast<uint64_t>(gridDim.x) * kP2pThreads;
    for (uint64_t idx = gtid; idx < total_packs; idx += gstride) {
      float acc[8];
      unpack_bf16_u4_init(acc, ld_cg_u32x4(out_u4 + idx));
#pragma unroll
      for (uint32_t s = 0u; s < static_cast<uint32_t>(kWorldSize - 1); ++s) {
        unpack_bf16_u4_add(
            acc, ld_cg_u32x4(slot_base + static_cast<uint64_t>(s) * p.slice_packs + idx));
      }
      st_g_u32x4(out_u4 + idx, pack_8f32_to_bf16_u4(acc));
    }

    __syncthreads();
    if (tid == 0u) {
      fence_acq_rel_gpu();
      const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsP2pRedDoneBase + slot], 1u) + 1u;
      if (done == gridDim.x) {
        st_relaxed_gpu_u32(&p.local_ws[kWsP2pRedDoneBase + slot], 0u);
#pragma unroll
        for (uint32_t s = 1u; s < static_cast<uint32_t>(kWorldSize); ++s) {
          const uint32_t dst_r = ring_peer<kWorldSize>(p.rank, s);
          const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_r);
          st_relaxed_sys_u32(large_flag_ptr(peer_base + flag_off, 1u + slot, 16u + p.rank), ep_c);
        }
      }
    }
    __syncthreads();
  }

  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
  const uint32_t ep_final = ep_base + p.num_chunks - 1u;
  if (tid >= 1u && tid < static_cast<uint32_t>(kWorldSize)) {
    const uint32_t dst_r = ring_peer<kWorldSize>(p.rank, tid);
    const uint64_t peer_base = select_peer_by_rank<kWorldSize>(p, dst_r);
    for (uint32_t c = blockIdx.x; c < kLargeCtas; c += gridDim.x) {
      st_relaxed_sys_u32(large_flag_ptr(peer_base + flag_off, c, 8u + p.rank), ep_final);
    }
  }
  __syncthreads();
  if (tid == 0u) {
    fence_acq_rel_gpu();
    const uint32_t done = atomic_add_acq_rel_gpu(&p.local_ws[kWsP2pExitCnt], 1u) + 1u;
    if (done == gridDim.x) {
      st_relaxed_gpu_u32(&p.local_ws[kWsP2pExitCnt], 0u);
      const uint64_t used_packs = static_cast<uint64_t>(p.num_slots) * p.slot_packs;
      const uint32_t d0 = static_cast<uint32_t>(
          used_packs < p.stage_packs ? used_packs : p.stage_packs);
      const uint32_t d1 = static_cast<uint32_t>(
          used_packs > p.stage_packs ? (used_packs - p.stage_packs) : 0ull);
      if (d0 > p.epochs[2]) st_relaxed_gpu_u32(&p.epochs[2], d0);
      if (d1 > p.epochs[3]) st_relaxed_gpu_u32(&p.epochs[3], d1);
      st_relaxed_gpu_u32(&p.epochs[4], 0u);
      st_relaxed_gpu_u32(&p.epochs[0], (p.num_stages >= 3u) ? 2u : 0u);
      st_relaxed_gpu_u32(&p.epochs[5], ep_final);
      st_relaxed_gpu_u32(&p.epochs[6], 1u);
      fence_acq_rel_gpu();
      pdl_launch_dependents();
    }
  }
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

inline CUtensorMap make_fp8_tma_2d(
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, uint32_t box_rows) {
  struct TmaCacheEntry {
    const void* ptr = nullptr;
    uint32_t cols_k = 0u;
    uint32_t rows = 0u;
    uint32_t box_rows = 0u;
    CUtensorMap tm{};
  };
  constexpr uint32_t kCacheSize = 16u;
  thread_local TmaCacheEntry cache[kCacheSize];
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

inline CUtensorMap make_sf_tma_2d(
    const void* gmem_ptr, uint32_t num_k_tiles, uint32_t num_r_tiles) {
  struct SfTmaCacheEntry {
    const void* ptr = nullptr;
    uint32_t num_k_tiles = 0u;
    uint32_t num_r_tiles = 0u;
    CUtensorMap tm{};
  };
  constexpr uint32_t kCacheSize = 16u;
  thread_local SfTmaCacheEntry cache[kCacheSize];
  thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCacheSize; ++i) {
    if (cache[i].ptr == gmem_ptr && cache[i].num_k_tiles == num_k_tiles &&
        cache[i].num_r_tiles == num_r_tiles) {
      return cache[i].tm;
    }
  }
  CUtensorMap tm{};
  // Each 512B SWIZZLE_32_4_4 atom = 128 int32s; layout is [num_r_tiles, num_k_tiles * 128] int32.
  const cuuint64_t gdims[2] = {
      static_cast<cuuint64_t>(num_k_tiles) * 128ull,
      static_cast<cuuint64_t>(num_r_tiles),
  };
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(num_k_tiles) * 512ull};
  const cuuint32_t box[2] = {128u, 1u};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_INT32, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  cache[next_slot] = {gmem_ptr, num_k_tiles, num_r_tiles, tm};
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

template <uint32_t kBit, bool kCluster2, uint32_t kThreads, bool kUsePdl = true, typename KernelFn>
inline void launch_mxfp8_gemm_rs_kernel(
    int dev_id,
    KernelFn kfn,
    uint32_t grid_x,
    size_t smem,
    cudaStream_t stream,
    const CUtensorMap& tma0,
    const CUtensorMap& tma1,
    const CUtensorMap& tma2,
    const CUtensorMap& tma3,
    const Mxfp8GemmRsParams& p) {
  ensure_dynamic_smem<kBit>(dev_id, kfn, smem);

  cudaLaunchAttribute attrs[2]{};
  int num_attrs = 0;
  if constexpr (kCluster2) {
    attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim = {2u, 1u, 1u};
    ++num_attrs;
  }
  if constexpr (kUsePdl) {
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
  }

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = (num_attrs > 0) ? attrs : nullptr;
  cfg.numAttrs = num_attrs;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma0, tma1, tma2, tma3, p));
}

template <int kWorldSize, uint32_t kBN_M, uint32_t kStages, uint32_t kBit>
inline void launch_direct_small128n(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  p.grid_m = 1u;
  p.grid_n = div_ceil_u32(p.N, 128u);
  p.num_chunks = 1u;
  p.num_slots = 1u;
  const uint32_t grid_x = (p.grid_n < cta_cap) ? p.grid_n : cta_cap;
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, kBN_M);
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  launch_mxfp8_gemm_rs_kernel<kBit, false, kSmallThreads>(
      dev_id, mxfp8_gemm_rs_direct_small128n_kernel<kWorldSize, kBN_M, kStages>,
      grid_x, smem_direct_small128n<kBN_M, kStages>(), stream,
      tma_b, tma_a, tma_sfb, tma_sfa, p);
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages, uint32_t kBit>
inline void launch_direct_persist(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  p.grid_m = div_ceil_u32(div_ceil_u32(M_total, 128u), kCtaGroup) * kCtaGroup;
  p.grid_n = div_ceil_u32(p.N, 128u);
  p.num_chunks = 1u;
  p.num_slots = 1u;
  const uint32_t total_tiles = p.grid_m * p.grid_n;
  uint32_t max_grid = (total_tiles < cta_cap) ? total_tiles : cta_cap;
  max_grid = (max_grid / kCtaGroup) * kCtaGroup;
  if (max_grid < kCtaGroup) max_grid = kCtaGroup;
  const uint32_t num_waves = div_ceil_u32(total_tiles, max_grid);
  uint32_t grid_x = div_ceil_u32(div_ceil_u32(total_tiles, num_waves), kCtaGroup) * kCtaGroup;
  if (grid_x > max_grid) grid_x = max_grid;
  if (grid_x < kCtaGroup) grid_x = kCtaGroup;
  p.step_n = grid_x / p.grid_m;
  p.step_m = grid_x - p.step_n * p.grid_m;
  p.div_grid_m = make_fast_div_u32(p.grid_m);
  p.div_tile_vecs = make_fast_div_u32(p.P * 8u);
  p.stream_out = (static_cast<uint64_t>(p.P) * p.N * 2ull >= 8ull * 1024ull * 1024ull) ? 1u : 0u;

  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u / kCtaGroup);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  launch_mxfp8_gemm_rs_kernel<kBit, (kCtaGroup == 2u), kPersistThreads, true>(
      dev_id, mxfp8_gemm_rs_direct_persist_kernel<kWorldSize, kCtaGroup, kStages>,
      grid_x, smem_direct_persist_mxfp8<kCtaGroup, kStages>(), stream,
      tma_a, tma_b, tma_sfa, tma_sfb, p);
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages, uint32_t kBit>
inline void launch_direct_chunked(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint64_t stage_bytes = p.stage_packs * 16ull;
  const uint32_t num_halves = div_ceil_u32(p.N, 64u);
  const uint64_t row_set_bytes =
      static_cast<uint64_t>(kWorldSize) * static_cast<uint64_t>(num_halves) * 128ull;
  p.grid_n = div_ceil_u32(p.N, 128u);

  uint32_t max_rows = static_cast<uint32_t>(stage_bytes / row_set_bytes);
  if (max_rows >= 128u) max_rows = (max_rows / 128u) * 128u;
  if (max_rows > p.P) max_rows = p.P;
  TVM_FFI_ICHECK_GE(max_rows, 1u);

  // Balance chunk sizes evenly across the minimum number of chunks (minimizing barriers & wave tails).
  const uint32_t num_chunks = div_ceil_u32(p.P, max_rows);
  uint32_t p_chunk = div_ceil_u32(p.P, num_chunks);
  if (p_chunk >= 128u) {
    const uint32_t aligned = div_ceil_u32(p_chunk, 128u) * 128u;
    if (aligned <= max_rows) p_chunk = aligned;
  }
  if (p_chunk > max_rows) p_chunk = max_rows;
  if (p_chunk > p.P) p_chunk = p.P;

  p.m_chunk = p_chunk;
  p.num_chunks = div_ceil_u32(p.P, p_chunk);
  p.num_slots = 3u;
  const uint32_t tail_rows = p.P - (p.num_chunks - 1u) * p_chunk;
  p.div_tile_vecs = make_fast_div_u32(p_chunk * 8u);
  p.div_tail_vecs = make_fast_div_u32(tail_rows * 8u);
  p.stream_out = (static_cast<uint64_t>(p.P) * p.N * 2ull >= 8ull * 1024ull * 1024ull) ? 1u : 0u;

  const bool aligned_chunk = ((p.P & 127u) == 0u) && ((p.m_chunk & 127u) == 0u);
  const uint32_t m_tiles_r = div_ceil_u32(p_chunk, 128u);
  const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
  const uint32_t total_tiles = static_cast<uint32_t>(kWorldSize) * max_span * p.grid_n;
  uint32_t grid_x = (total_tiles < cta_cap) ? total_tiles : cta_cap;
  grid_x = (grid_x / kCtaGroup) * kCtaGroup;
  if (grid_x < kCtaGroup) grid_x = kCtaGroup;

  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u / kCtaGroup);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  launch_mxfp8_gemm_rs_kernel<kBit, (kCtaGroup == 2u), kPersistThreads, true>(
      dev_id, mxfp8_gemm_rs_direct_chunked_kernel<kWorldSize, kCtaGroup, kStages>,
      grid_x, smem_direct_persist_mxfp8<kCtaGroup, kStages>(), stream,
      tma_a, tma_b, tma_sfa, tma_sfb, p);
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages, uint32_t kBit>
inline void launch_mc_single(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  p.grid_m = div_ceil_u32(div_ceil_u32(M_total, 128u), kCtaGroup) * kCtaGroup;
  p.grid_n = div_ceil_u32(p.N, 128u);
  p.num_chunks = 1u;
  p.num_slots = 1u;
  const uint32_t total_tiles = p.grid_m * p.grid_n;
  // Cap default CTAs to 112 for M <= 1536 (avoids NVSwitch SHARP contention while reserving SMs);
  // larger M (e.g. BS=384, M=2304 -> 7 vs 9 waves) uses full SM count unless max_ctas is passed.
  const uint32_t eff_cap = (M_total <= 1536u && cta_cap > 112u) ? 112u : cta_cap;
  uint32_t max_grid = (total_tiles < eff_cap) ? total_tiles : eff_cap;
  max_grid = (max_grid / kCtaGroup) * kCtaGroup;
  if (max_grid < kCtaGroup) max_grid = kCtaGroup;
  const uint32_t num_waves = div_ceil_u32(total_tiles, max_grid);
  uint32_t grid_x = div_ceil_u32(div_ceil_u32(total_tiles, num_waves), kCtaGroup) * kCtaGroup;
  if (p.grid_m > kCtaGroup && (grid_x % p.grid_m) == 0u && grid_x + kCtaGroup <= max_grid) {
    grid_x += kCtaGroup;
  }
  if (grid_x > max_grid) grid_x = max_grid;
  if (grid_x < kCtaGroup) grid_x = kCtaGroup;
  p.step_n = grid_x / p.grid_m;
  p.step_m = grid_x - p.step_n * p.grid_m;
  p.div_grid_m = make_fast_div_u32(p.grid_m);

  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u / kCtaGroup);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  launch_mxfp8_gemm_rs_kernel<kBit, (kCtaGroup == 2u), kPersistThreads, true>(
      dev_id, mxfp8_gemm_rs_mc_single_kernel<kWorldSize, kCtaGroup, kStages>,
      grid_x, smem_p2p_mxfp8<kCtaGroup, kStages>(), stream,
      tma_a, tma_b, tma_sfa, tma_sfb, p);
}

template <int kWorldSize, uint32_t kCtaGroup, uint32_t kStages, uint32_t kBit>
inline void launch_mc_chunked(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint64_t stage_bytes = p.stage_packs * 16ull;
  const uint64_t row_set_bytes =
      static_cast<uint64_t>(kWorldSize) * static_cast<uint64_t>(p.N) * 2ull;
  p.grid_n = div_ceil_u32(p.N, 128u);
  const uint32_t max_m_tiles_r = kMcSlotFlagStride / p.grid_n;
  TVM_FFI_ICHECK_GE(max_m_tiles_r, kCtaGroup);

  const uint32_t num_slots = (row_set_bytes <= stage_bytes) ? 2u : 1u;
  const uint64_t slot_cap_bytes = (num_slots == 2u) ? stage_bytes : (2ull * stage_bytes);
  const uint64_t l2_slot_cap = 32ull * 1024ull * 1024ull;
  const uint64_t eff_cap =
      (num_slots == 2u && slot_cap_bytes > l2_slot_cap && 256ull * row_set_bytes <= l2_slot_cap)
          ? l2_slot_cap
          : slot_cap_bytes;
  const uint32_t max_rows_mem = static_cast<uint32_t>(eff_cap / row_set_bytes);
  const uint32_t max_rows_flag = max_m_tiles_r * 128u;
  uint32_t p_chunk = (max_rows_mem < max_rows_flag) ? max_rows_mem : max_rows_flag;
  if (p_chunk >= 128u) p_chunk = (p_chunk / 128u) * 128u;
  if (p_chunk > p.P) p_chunk = p.P;
  TVM_FFI_ICHECK_GE(p_chunk, 1u);

  p.m_chunk = p_chunk;
  p.num_chunks = div_ceil_u32(p.P, p_chunk);
  p.num_slots = (p.num_chunks >= 2u) ? num_slots : 1u;
  p.stream_out = (static_cast<uint64_t>(p.P) * p.N * 2ull >= 8ull * 1024ull * 1024ull) ? 1u : 0u;

  const bool aligned_chunk = ((p.P & 127u) == 0u) && ((p.m_chunk & 127u) == 0u);
  const uint32_t m_tiles_r = div_ceil_u32(p_chunk, 128u);
  const uint32_t max_span = aligned_chunk ? m_tiles_r : (m_tiles_r + 1u);
  const uint32_t total_tiles = static_cast<uint32_t>(kWorldSize) * max_span * p.grid_n;
  uint32_t grid_x = (total_tiles < cta_cap) ? total_tiles : cta_cap;
  grid_x = (grid_x / kCtaGroup) * kCtaGroup;
  if (grid_x < kCtaGroup) grid_x = kCtaGroup;

  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u / kCtaGroup);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  launch_mxfp8_gemm_rs_kernel<kBit, (kCtaGroup == 2u), kPersistThreads, true>(
      dev_id, mxfp8_gemm_rs_mc_chunked_kernel<kWorldSize, kCtaGroup, kStages>,
      grid_x, smem_p2p_mxfp8<kCtaGroup, kStages>(), stream,
      tma_a, tma_b, tma_sfa, tma_sfb, p);
}

template <int kWorldSize, uint32_t kStages, uint32_t kBit>
inline void launch_p2p(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint64_t avail_bytes = 2ull * p.stage_packs * 16ull;
  const uint64_t w_rem = static_cast<uint64_t>(kWorldSize - 1);
  uint32_t max_rows = 128u;
  while (max_rows > 1u) {
    if (w_rem * align_up_256(static_cast<uint64_t>(max_rows) * p.N * 2ull) <= avail_bytes) break;
    max_rows >>= 1;
  }
  if (w_rem * align_up_256(static_cast<uint64_t>(max_rows) * p.N * 2ull) > avail_bytes) {
    max_rows = static_cast<uint32_t>(
        avail_bytes / (w_rem * align_up_256(static_cast<uint64_t>(p.N) * 2ull)));
  }
  TVM_FFI_ICHECK_GE(max_rows, 1u);

  p.m_chunk = (p.P < max_rows) ? p.P : max_rows;
  p.num_chunks = div_ceil_u32(p.P, p.m_chunk);
  const uint64_t slice_bytes = align_up_256(static_cast<uint64_t>(p.m_chunk) * p.N * 2ull);
  const uint64_t slot_bytes = w_rem * slice_bytes;
  uint32_t slots = static_cast<uint32_t>(avail_bytes / slot_bytes);
  if (slots > kP2pMaxSlots) slots = kP2pMaxSlots;
  if (slots > p.num_chunks) slots = p.num_chunks;
  p.num_slots = (slots >= 1u) ? slots : 1u;
  p.slice_packs = slice_bytes / 16ull;
  p.slot_packs = slot_bytes / 16ull;
  p.grid_n = div_ceil_u32(p.N, 128u);

  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint32_t num_k_tiles = div_ceil_u32(p.K, kBK);
  const CUtensorMap tma_a = make_fp8_tma_2d(a_ptr, p.K, M_total, 128u);
  const CUtensorMap tma_b = make_fp8_tma_2d(b_ptr, p.K, p.N, 128u);
  const CUtensorMap tma_sfa = make_sf_tma_2d(a_sf_ptr, num_k_tiles, div_ceil_u32(M_total, 128u));
  const CUtensorMap tma_sfb = make_sf_tma_2d(b_sf_ptr, num_k_tiles, p.grid_n);
  launch_mxfp8_gemm_rs_kernel<kBit, false, kP2pThreads>(
      dev_id, mxfp8_gemm_rs_p2p_kernel<kWorldSize, kStages>,
      cta_cap, smem_p2p_mxfp8<1u, kStages>(), stream,
      tma_a, tma_b, tma_sfa, tma_sfb, p);
}

template <int kWorldSize, uint32_t kBitBase>
inline void dispatch_for_world(
    int dev_id,
    const void* a_ptr,
    const void* a_sf_ptr,
    const void* b_ptr,
    const void* b_sf_ptr,
    Mxfp8GemmRsParams& p,
    uint32_t cta_cap,
    cudaStream_t stream) {
  const uint64_t stage_bytes = p.stage_packs * 16ull;
  const uint32_t M_total = static_cast<uint32_t>(kWorldSize) * p.P;
  const uint64_t total_partial_bytes =
      static_cast<uint64_t>(M_total) * static_cast<uint64_t>(p.N) * 2ull;
  const uint32_t grid_m_1cta = div_ceil_u32(M_total, 128u);
  const uint32_t grid_m_2cta = div_ceil_u32(grid_m_1cta, 2u) * 2u;
  const uint32_t grid_n128 = div_ceil_u32(p.N, 128u);
  const bool can_2cta = (cta_cap >= 2u);

  if (p.num_stages == 3u) {
    const uint64_t small_stage_packs =
        static_cast<uint64_t>(grid_n128) * 16ull * static_cast<uint64_t>(M_total);
    // 1. Small Decode M <= 64: Swapped 1-SM 128_N x {16,32,48,64}_M + Zero-Exit-Barrier Direct 3-Stage.
    if (M_total <= 64u && small_stage_packs <= p.stage_packs) {
      if (M_total <= 16u) {
        launch_direct_small128n<kWorldSize, 16u, 8u, kBitBase + 0u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else if (M_total <= 32u) {
        launch_direct_small128n<kWorldSize, 32u, 8u, kBitBase + 1u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else if (M_total <= 48u) {
        launch_direct_small128n<kWorldSize, 48u, 8u, kBitBase + 2u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else {
        launch_direct_small128n<kWorldSize, 64u, 8u, kBitBase + 3u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      }
      return;
    }

    const uint64_t num_halves = static_cast<uint64_t>(div_ceil_u32(p.N, 64u));
    const uint64_t row_set_packs = static_cast<uint64_t>(kWorldSize) * num_halves * 8ull;
    const uint64_t direct_shard_packs = num_halves * static_cast<uint64_t>(p.P) * 8ull;
    const uint64_t direct_stage_packs = static_cast<uint64_t>(kWorldSize) * direct_shard_packs;

    // 2. Single-Shot Direct 3-Stage Lamport (`M > 64`, fits in 1 stage):
    //    Contiguous `M_total` tiling + 1024B/warp coalesced NVLink P2P + High-MLP COMM.
    if ((p.stage_packs & 1ull) == 0ull && direct_stage_packs <= p.stage_packs &&
        direct_shard_packs <= 0xFFFFFFFFull) {
      const bool use_2cta_direct = can_2cta && (grid_m_1cta >= 2u);
      if (use_2cta_direct) {
        launch_direct_persist<kWorldSize, 2u, 8u, kBitBase + 4u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else {
        launch_direct_persist<kWorldSize, 1u, 6u, kBitBase + 5u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      }
      return;
    }

    // 3. Multi-Chunk Prefill / Large (`direct_stage_packs > stage_packs`):
    //    - W >= 6 with NVSwitch: 2-Slot Async Ping-Pong `mc_chunked` (1/W read traffic vs W/W).
    //    - W <= 4 or non-multicast (`mc_base == 0`): balanced full-stage `direct_chunked`.
    if (kWorldSize >= 6 && p.mc_base != 0ull) {
      const uint64_t row_set_bytes =
          static_cast<uint64_t>(kWorldSize) * static_cast<uint64_t>(p.N) * 2ull;
      if (can_2cta && (128ull * row_set_bytes <= stage_bytes) &&
          (grid_n128 <= kMcSlotFlagStride)) {
        launch_mc_chunked<kWorldSize, 2u, 9u, kBitBase + 10u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else {
        launch_mc_chunked<kWorldSize, 1u, 6u, kBitBase + 11u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      }
      return;
    }

    if ((p.stage_packs & 1ull) == 0ull && row_set_packs <= p.stage_packs) {
      if (can_2cta) {
        launch_direct_chunked<kWorldSize, 2u, 8u, kBitBase + 6u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else {
        launch_direct_chunked<kWorldSize, 1u, 6u, kBitBase + 7u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      }
      return;
    }
  }

  // MC-only 2-stage buffer (`num_stages == 2`) or tiny-stage MC fallback:
  if (p.mc_base != 0ull) {
    const bool use_2cta_single = can_2cta && (M_total >= 1024u || (grid_m_1cta % 2u == 0u));
    const uint32_t eff_grid_m = use_2cta_single ? grid_m_2cta : grid_m_1cta;
    if (total_partial_bytes <= stage_bytes &&
        static_cast<uint64_t>(eff_grid_m) * grid_n128 <= kMcSlotFlagStride) {
      if (use_2cta_single) {
        launch_mc_single<kWorldSize, 2u, 9u, kBitBase + 8u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      } else {
        launch_mc_single<kWorldSize, 1u, 6u, kBitBase + 9u>(
            dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
      }
      return;
    }
    const uint64_t row_set_bytes =
        static_cast<uint64_t>(kWorldSize) * static_cast<uint64_t>(p.N) * 2ull;
    if (can_2cta && (128ull * row_set_bytes <= stage_bytes) &&
        (grid_n128 <= kMcSlotFlagStride)) {
      launch_mc_chunked<kWorldSize, 2u, 9u, kBitBase + 10u>(
          dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
    } else {
      launch_mc_chunked<kWorldSize, 1u, 6u, kBitBase + 11u>(
          dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
    }
    return;
  }

  // Fallback when even 1 row exceeds `stage_bytes` (uses 2*stage_bytes multi-slot P2P).
  launch_p2p<kWorldSize, 6u, kBitBase + 12u>(
      dev_id, a_ptr, a_sf_ptr, b_ptr, b_sf_ptr, p, cta_cap, stream);
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_8bit(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.bits == 8 && dt.lanes == 1;
}

inline int64_t sf_numel(const tvm::ffi::TensorView& t) {
  return (t.ndim() == 1) ? t.size(0) : (t.size(0) * t.size(1));
}

void RunMxfp8GemmReduceScatter(
    tvm::ffi::TensorView a_q,
    tvm::ffi::TensorView a_sf,
    tvm::ffi::TensorView b_q,
    tvm::ffi::TensorView b_sf,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    tvm::ffi::TensorView local_ws,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    int64_t max_ctas,
    int64_t num_stages) {
  TVM_FFI_ICHECK(a_q.device().device_type == kDLCUDA && a_sf.device().device_type == kDLCUDA &&
                 b_q.device().device_type == kDLCUDA && b_sf.device().device_type == kDLCUDA &&
                 out.device().device_type == kDLCUDA);
  const int dev_id = a_q.device().device_id;
  TVM_FFI_ICHECK_EQ(a_sf.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(b_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(b_sf.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_8bit(a_q) && is_8bit(a_sf) && is_8bit(b_q) && is_8bit(b_sf) && is_bf16(out));
  TVM_FFI_ICHECK(a_q.ndim() == 2 && b_q.ndim() == 2 && out.ndim() == 2);
  TVM_FFI_ICHECK((a_sf.ndim() == 1 || a_sf.ndim() == 2) && (b_sf.ndim() == 1 || b_sf.ndim() == 2));
  TVM_FFI_ICHECK(a_q.IsContiguous() && a_sf.IsContiguous() &&
                 b_q.IsContiguous() && b_sf.IsContiguous() && out.IsContiguous());

  TVM_FFI_ICHECK(
      world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8)
      << "mxfp8_gemm_reduce_scatter supports world_size in {2, 4, 6, 8}, got " << world_size;
  TVM_FFI_ICHECK(rank >= 0 && rank < world_size);
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 && stage_bytes >= world_size * 16);
  TVM_FFI_ICHECK(max_ctas >= 0);
  TVM_FFI_ICHECK(num_stages == 2 || num_stages == 3)
      << "mxfp8_gemm_reduce_scatter: num_stages must be 2 or 3, got " << num_stages;
  if (num_stages == 2) {
    TVM_FFI_ICHECK(mc_base != 0)
        << "mxfp8_gemm_reduce_scatter: num_stages=2 (MC-only mode) requires mc_base != 0";
  }

  const int64_t M_total = a_q.size(0);
  const int64_t K64 = a_q.size(1);
  const int64_t N64 = b_q.size(0);
  TVM_FFI_ICHECK_EQ(b_q.size(1), K64);
  TVM_FFI_ICHECK((M_total % world_size) == 0);
  const int64_t P64 = M_total / world_size;
  TVM_FFI_ICHECK_EQ(out.size(0), P64);
  TVM_FFI_ICHECK_EQ(out.size(1), N64);
  TVM_FFI_ICHECK(K64 >= 32 && (K64 % 32) == 0 && K64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(N64 >= 16 && (N64 % 16) == 0 && N64 <= int64_t(INT32_MAX));
  TVM_FFI_ICHECK(P64 >= 0 && M_total <= int64_t(INT32_MAX));

  const int64_t padded_g = (((K64 / 32) + 3) / 4) * 4;
  const int64_t padded_m = ((M_total + 127) / 128) * 128;
  const int64_t padded_n = ((N64 + 127) / 128) * 128;
  TVM_FFI_ICHECK_EQ(sf_numel(a_sf), padded_m * padded_g);
  TVM_FFI_ICHECK_EQ(sf_numel(b_sf), padded_n * padded_g);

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

  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a_q.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a_sf.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b_q.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b_sf.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u);

  Mxfp8GemmRsParams p{};
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  const int64_t* peers = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int64_t r = 0; r < world_size; ++r) {
    const uint64_t ptr = static_cast<uint64_t>(peers[r]);
    TVM_FFI_ICHECK(ptr != 0u && (ptr & 255u) == 0u);
    p.peer_ptrs[r] = ptr;
  }
  for (int64_t r = world_size; r < static_cast<int64_t>(kMaxWorldSize); ++r) {
    p.peer_ptrs[r] = 0u;
  }
  p.self_base = p.peer_ptrs[rank];
  p.mc_base = static_cast<uint64_t>(mc_base);
  TVM_FFI_ICHECK(p.mc_base == 0ull || (p.mc_base & 255ull) == 0ull);
  p.epochs = static_cast<uint32_t*>(epochs.data_ptr());
  p.local_ws = static_cast<uint32_t*>(local_ws.data_ptr());
  p.stage_packs = static_cast<uint64_t>(stage_bytes) / 16ull;
  p.flag_base_bytes = static_cast<uint64_t>(num_stages) * static_cast<uint64_t>(stage_bytes);
  p.num_stages = static_cast<uint32_t>(num_stages);
  p.P = static_cast<uint32_t>(P64);
  p.N = static_cast<uint32_t>(N64);
  p.K = static_cast<uint32_t>(K64);
  p.div_P = make_fast_div_u32(p.P);
  p.rank = static_cast<uint32_t>(rank);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t cta_cap =
      (max_ctas > 0 && static_cast<uint32_t>(max_ctas) < sm_count)
          ? static_cast<uint32_t>(max_ctas)
          : sm_count;

  switch (world_size) {
    case 2:
      dispatch_for_world<2, 0u>(
          dev_id, a_q.data_ptr(), a_sf.data_ptr(), b_q.data_ptr(), b_sf.data_ptr(),
          p, cta_cap, stream);
      break;
    case 4:
      dispatch_for_world<4, 16u>(
          dev_id, a_q.data_ptr(), a_sf.data_ptr(), b_q.data_ptr(), b_sf.data_ptr(),
          p, cta_cap, stream);
      break;
    case 6:
      dispatch_for_world<6, 32u>(
          dev_id, a_q.data_ptr(), a_sf.data_ptr(), b_q.data_ptr(), b_sf.data_ptr(),
          p, cta_cap, stream);
      break;
    case 8:
      dispatch_for_world<8, 48u>(
          dev_id, a_q.data_ptr(), a_sf.data_ptr(), b_q.data_ptr(), b_sf.data_ptr(),
          p, cta_cap, stream);
      break;
    default:
      TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMxfp8GemmReduceScatter);
