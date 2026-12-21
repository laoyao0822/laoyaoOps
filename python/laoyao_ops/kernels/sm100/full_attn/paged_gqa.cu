// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Standard Paged GQA &
// Sliding-Window Attention (`paged_gqa_fwd`, BF16 Q/Out, BF16 or FP8 E4M3 KV cache,
// FP32 accumulation & natural-log LSE).
//
// Compile-time specialization:
//   -DLAOYAO_PAGED_GQA_HEAD_DIM=64  : head_dim = 64
//       * BM=64  (decode / M_eff <= 64): 128 TMEM cols,  49 KiB SMEM -> 4 CTAs/SM (592 CTAs/wave)
//       * BM=128 (prefill / M_eff > 64): 256 TMEM cols,  99 KiB SMEM -> 2 CTAs/SM (296 CTAs/wave)
//   -DLAOYAO_PAGED_GQA_HEAD_DIM=128 : head_dim = 128
//       * BM=64  (decode / M_eff <= 64): 256 TMEM cols, 105 KiB SMEM -> 2 CTAs/SM (296 CTAs/wave)
//       * BM=128 (prefill / M_eff > 64): 512 TMEM cols, 194 KiB SMEM -> 1 CTA/SM  (148 CTAs/wave)
//   -DLAOYAO_PAGED_GQA_KV_FP8=0|1   : 0 = BF16 KV cache (default), 1 = native FP8 E4M3 KV cache
//       * Reads FP8 E4M3 K/V at 1 B/elem (half HBM bandwidth) directly via 4D TMA UINT8
//         SWIZZLE_64B (D=64, L2_PROMOTION_NONE) / SWIZZLE_128B (D=128) with ZERO producer-side
//         unpack, feeding native SM103 `tcgen05.mma.cta_group::1.kind::f8f6f4` (K=32, 2x MMA).
//       * Dynamic per-row FP8 E4M3 quantization of BF16 Q (fold `q_row_scale` into per-row
//         `sm_scale_log2`), `P * 2^5` E4M3 SMEM staging (SW64, zero overflow under delayed
//         rescale `delta=3.0`, cancels in `O / l_run`), deferred rescale `alpha`, and
//         `k_scale`/`v_scale` folded at zero inner-loop cost.
//       * Halved SMEM enables double-buffered SMEM `P` + 4K/5V ring on BM=64 D=64 (53 KiB,
//         4 CTAs/SM, templated `kHasHi` loop skip + precomputed XOR SW64 addressing), 4K/4V on
//         BM=64 D=128 (85 KiB, 2 CTAs/SM), and 2 CTAs/SM on BM=128 for both D=64 & D=128.
//
// Architecture (Native SM103 `tcgen05.mma.cta_group::1.kind::f16` + 4D TMA SW128):
//   - Folds `(q_idx, g)` across `M_eff = q_len * gqa` into `BM=64` (decode/draft, e.g.,
//     DSpark `Q=7, GQA=6 -> M_eff=42`) or `BM=128` (prefill) Tensor Core M-tiles, so every
//     KV page is read from HBM ONLY ONCE per `(b, h_kv, split)` and shared across all `Q * GQA`
//     queries; inactive WG0 warps are excluded from softmax mbarriers and skip all TMEM/SFU work.
//   - Dual 6-warp (192-thread) 3-way asynchronous warp-specialized kernels:
//       * `paged_gqa_bm64_kernel`: zero-bubble persistent multi-wave scheduler (caps uniform
//         single-split grid to `sm_count * ctas_per_sm` with NO `__syncthreads()` between work
//         items!), `16x256b.x8`/`16x128b.x8` TMEM layout, 2K+3V independent K/V TMA ring with
//         `L2::evict_first` streaming cache hints, item-level 32-lane `block_table` pre-scan for
//         zero-divergence single-lane hot TMA issuance, fused `fma.rn.f32x2` softmax, and
//         `smem.q`-reused epilogue (leaving `smem.k`/`smem.v` free for next-item TMA prefetch).
//       * `paged_gqa_tcgen05_kernel`: `BM=128` prefill/mixed kernel with 5-stage 4D TMA SW128
//         KV ring buffer (preserving L2 reuse across M-tiles) and double-buffered `S[0..1]`/`P[0..1]`.
//       * Both share 32-lane `block_table` pre-scan, 4D TMA (`page_size % 8 == 0`, NaN-safe
//         partial/negative-block zeroing), and general `cp.async` SW128 (`page_size >= 1`).
//   - Window-aware Split-KV + conditional PDL-chained Stage-2 warp-shuffle LSE reduction:
//     computes exact active `[cta_k_lo, cta_k_hi)` FIRST (aligned down to `tma_rows` inside the
//     same physical page!) so `sliding_window=2048` on `seq_len=65536` only touches ~2048 tokens;
//     omits PDL launch attributes when `!kVarlen && num_splits == 1`.
//   - Varlen Prefill / Chunked Prefill / Mixed Decode+Prefill via 1-CTA PDL GPU tile builder
//     (`build_varlen_tiles_kernel`) with exact packed tile count and zero host `.item()`.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI stream lookup,
// zero `.item()`, and 100% CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_PAGED_GQA_HEAD_DIM
#error "LAOYAO_PAGED_GQA_HEAD_DIM must be defined (64 or 128)"
#endif

#if LAOYAO_PAGED_GQA_HEAD_DIM != 64 && LAOYAO_PAGED_GQA_HEAD_DIM != 128
#error "LAOYAO_PAGED_GQA_HEAD_DIM must be 64 or 128"
#endif

#ifndef LAOYAO_PAGED_GQA_KV_FP8
#define LAOYAO_PAGED_GQA_KV_FP8 0
#endif

#if LAOYAO_PAGED_GQA_KV_FP8 != 0 && LAOYAO_PAGED_GQA_KV_FP8 != 1
#error "LAOYAO_PAGED_GQA_KV_FP8 must be 0 (bf16) or 1 (fp8_e4m3)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kKvFp8 = (LAOYAO_PAGED_GQA_KV_FP8 != 0);
constexpr uint32_t kKvElemBytes = kKvFp8 ? 1u : 2u;
constexpr uint32_t kKvElemsPerVec16 = 16u / kKvElemBytes;  // 8 (BF16) or 16 (FP8)
constexpr uint32_t kHeadDim = static_cast<uint32_t>(LAOYAO_PAGED_GQA_HEAD_DIM);
constexpr uint32_t kAtoms = kHeadDim / 64u;                // 1 (D=64) or 2 (D=128) BF16 SW128 atoms
constexpr uint32_t kKvAtoms = kKvFp8 ? 1u : kAtoms;        // FP8: 1 (SW64/SW128); BF16: 1 or 2 (SW128)
constexpr uint32_t kKvRowVecs = kKvFp8 ? (kHeadDim / 16u) : 8u;  // uint4s per atom row: 4 (FP8 D=64) or 8
constexpr uint32_t kKvRowBytes = kKvRowVecs * 16u;               // 64 (FP8 D=64) or 128
constexpr uint32_t kKvSmemLayout = (kKvFp8 && kHeadDim == 64u) ? 4u : 2u;  // 4=SW64, 2=SW128
constexpr uint32_t kKvSmemSbo = (kKvFp8 && kHeadDim == 64u) ? 512u : 1024u;
constexpr uint32_t kVecD = kHeadDim / 8u;                  // 8 (D=64) or 16 (D=128) uint4s per BF16 row
constexpr uint32_t kKvVecD = kHeadDim / kKvElemsPerVec16;  // uint4s per KV cache row
constexpr uint32_t kD16 = kHeadDim / 16u;                  // 4 (D=64) or 8 (D=128) BF16 tcgen05 K-steps
constexpr uint32_t kD32 = kHeadDim / 32u;                  // 2 (D=64) or 4 (D=128) FP8 tcgen05 K-steps
constexpr uint32_t kVecF4 = kHeadDim / 4u;                 // 16 (D=64) or 32 (D=128) float4s per row
constexpr uint32_t kBM = 128u;
constexpr uint32_t kBM64 = 64u;
constexpr uint32_t kBN = 64u;
constexpr uint32_t kKvStages = (kKvFp8 && kHeadDim == 128u) ? 4u : 5u;
constexpr uint32_t kStageBytes = kKvAtoms * kBN * kKvRowBytes;         // 4 KiB (FP8 D=64), 8 KiB, or 16 KiB
constexpr uint32_t kNumThreads = 192u;                                 // 6 warps: WG0 (4w) + Prod (w4) + MMA (w5)
constexpr uint32_t kProdWarp = 4u;
constexpr uint32_t kMmaWarp = 5u;
constexpr uint32_t kMinBlocksPerSm = (kHeadDim == 64u || kKvFp8) ? 2u : 1u;
constexpr uint32_t kBm64MinBlocksPerSm = (kHeadDim == 64u) ? 4u : 2u;
constexpr uint32_t kBm64KStages = kKvFp8 ? 4u : 2u;
constexpr uint32_t kBm64VStages = (kKvFp8 && kHeadDim == 64u) ? 5u : (kKvFp8 ? 4u : 3u);
constexpr bool kBm64PinSmem = kKvFp8 || (kHeadDim == 128u);
constexpr bool kBm64DoubleP = (kKvFp8 && kHeadDim == 64u);
constexpr uint32_t kBm64PBufs = kBm64DoubleP ? 2u : 1u;
constexpr uint32_t kBm64PinSmemRows = kBm64PinSmem ? kBM64 : 1u;
constexpr uint32_t kBm64PRowVecs = kKvFp8 ? 4u : 8u;                   // 64B (SW64) or 128B (SW128)
constexpr uint32_t kBm64TmemCols = (kHeadDim == 64u) ? 128u : 256u;
constexpr uint32_t kBm64TmemS = kHeadDim;  // D=64: O[0..63], S[64..127] (128 cols, 4 CTAs/SM!)
constexpr uint32_t kMaxSplits = 64u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kReduceRowThreads = (kHeadDim == 64u) ? 16u : 32u;
constexpr uint32_t kReduceThreads = kReduceRowThreads * 4u;

// BM=128 TMEM column layout (128 lanes x kTmemCols cols):
//   BF16 D=64  : O[0..63], S0[64..127], S1[128..191], P0[192..223], P1[224..255] -> 256 cols (2 CTAs/SM)
//   BF16 D=128 : O[0..127], S0[128..191], S1[192..255], P0[256..287], P1[288..319] -> 512 cols (1 CTA/SM)
//   FP8  D=64  : O[0..63], S0[64..127], S1[128..191] (P0/P1 in SMEM SW64) -> 256 cols (2 CTAs/SM)
//   FP8  D=128 : O[0..127], S0[128..191], S1[192..255] (P0/P1 in SMEM SW64) -> 256 cols (2 CTAs/SM!)
constexpr uint32_t kTmemCols = (kHeadDim == 64u || kKvFp8) ? 256u : 512u;
constexpr uint32_t kTmemO = 0u;
constexpr uint32_t kTmemS0 = kHeadDim;
constexpr uint32_t kTmemS1 = kHeadDim + 64u;
[[maybe_unused]] constexpr uint32_t kTmemP0 = kHeadDim + 128u;
[[maybe_unused]] constexpr uint32_t kTmemP1 = kHeadDim + 160u;

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
// FP8 uses delta=3.0 + PShift=5.0 so exp2(S - m_new + 5) <= 256 < 448 (zero E4M3 overflow,
// full normal precision down to 2^-11 relative weight; cuts TMEM O-rescaling frequency sharply;
// constant factor 2^5 cancels identically in O / l_run and is subtracted in LSE).
constexpr float kRescaleDeltaLog2 = kKvFp8 ? 3.0f : 8.0f;
constexpr float kPShiftLog2 = kKvFp8 ? 5.0f : 0.0f;

struct alignas(16) VarlenHeader {
  uint32_t total_tiles;
  uint32_t active_tokens;
};
static_assert(sizeof(VarlenHeader) == 16u, "VarlenHeader must match _VARLEN_HDR_BYTES");

struct alignas(16) VarlenTileMeta {
  uint32_t req_idx;
  uint32_t q_tok_base;
  uint32_t q_len;
  uint32_t m_start;
};

using KvElemT = typename std::conditional<kKvFp8, uint8_t, __nv_bfloat16>::type;

struct PagedGqaParams {
  const __nv_bfloat16* q;
  const KvElemT* k_cache;
  const KvElemT* v_cache;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* cu_seqlens_q;
  __nv_bfloat16* out;
  float* out_lse;
  float* partial_o;
  float* partial_lse;
  VarlenHeader* varlen_hdr;
  VarlenTileMeta* varlen_tiles;
#if LAOYAO_PAGED_GQA_KV_FP8
  const float* k_scale_ptr;
  const float* v_scale_ptr;
#endif

  int64_t q_req_stride;
  int64_t q_tok_stride;
  int64_t q_head_stride;
  int64_t k_block_stride;
  int64_t k_tok_stride;
  int64_t k_head_stride;
  int64_t v_block_stride;
  int64_t v_tok_stride;
  int64_t v_head_stride;
  int64_t bt_req_stride;
  int64_t out_req_stride;
  int64_t out_tok_stride;
  int64_t out_head_stride;
  int64_t lse_req_stride;
  int64_t lse_tok_stride;
  int64_t lse_head_stride;

  uint32_t B;
  uint32_t T;
  uint32_t Q;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t gqa;
  uint32_t max_blocks;
  uint32_t page_size;
  int32_t page_size_shift;  // >= 0 if power-of-2, else -1
  uint32_t page_size_mask;
  uint32_t tma_rows;        // 64/32/16/8 when 4D TMA active, 0 for general cp.async path
  int32_t sliding_window;   // <= 0 for full attention, > 0 for window size W
  uint32_t num_splits;
  uint32_t bm;              // 64 or 128
  uint32_t num_m_tiles;     // uniform mode tiles per (b, h_kv)
  uint32_t total_flat_x;    // total (tile_pos * H_kv + h_kv) work items in grid_x
  uint32_t total_work;      // flattened (flat_x, split_id) count for persistent BM=64 Split-KV
  float sm_scale_log2;
#if LAOYAO_PAGED_GQA_KV_FP8
  float k_scale_val;
  float v_scale_val;
#endif
  uint8_t causal;
  uint8_t is_varlen;
  uint8_t is_4d;
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX, 4D TMA & tcgen05 Primitives
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one_lane() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  // 1-CTA (cta_group::1) CTA-local arrive: use .release.cta so ptxas does not emit
  // MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR (.release.cluster) inside the hot KV-tile loop.
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_MB_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra WAIT_MB_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    void* smem_dst, const void* gmem_src, bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
               ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <uint32_t kN>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kN) : "memory");
}

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_dst,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    int32_t c2,
    int32_t c3,
    uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_4d_evict(
    void* smem_dst,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    int32_t c2,
    int32_t c3,
    uint64_t* bar,
    uint64_t cache_hint) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar)), "l"(cache_hint)
      : "memory");
}

// ---- tcgen05 (cta_group::1) ----

__device__ __forceinline__ void tcgen05_alloc(uint32_t* smem_taddr, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(to_shared(smem_taddr)), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               ::"r"(taddr), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_commit_arrive(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
               ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void tcgen05_ld_16x256b_x8(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
        "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
}

__device__ __forceinline__ void tcgen05_st_16x256b_x8(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x256b.x8.b32 [%32], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
        "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]),
        "r"(taddr)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_st_16x128b_x8(
    uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x128b.x8.b32 [%16], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x64(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31,"
      " %32, %33, %34, %35, %36, %37, %38, %39,"
      " %40, %41, %42, %43, %44, %45, %46, %47,"
      " %48, %49, %50, %51, %52, %53, %54, %55,"
      " %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
      : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
        "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
        "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
        "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
        "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
        "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
      : "r"(taddr));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_st_32x32b_x32(
    uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
        "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]),
        "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tcgen05_st_32x32b_x64(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x64.b32 [%64], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31,"
      " %32, %33, %34, %35, %36, %37, %38, %39,"
      " %40, %41, %42, %43, %44, %45, %46, %47,"
      " %48, %49, %50, %51, %52, %53, %54, %55,"
      " %56, %57, %58, %59, %60, %61, %62, %63};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
        "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]),
        "r"(r[32]), "r"(r[33]), "r"(r[34]), "r"(r[35]), "r"(r[36]), "r"(r[37]), "r"(r[38]), "r"(r[39]),
        "r"(r[40]), "r"(r[41]), "r"(r[42]), "r"(r[43]), "r"(r[44]), "r"(r[45]), "r"(r[46]), "r"(r[47]),
        "r"(r[48]), "r"(r[49]), "r"(r[50]), "r"(r[51]), "r"(r[52]), "r"(r[53]), "r"(r[54]), "r"(r[55]),
        "r"(r[56]), "r"(r[57]), "r"(r[58]), "r"(r[59]), "r"(r[60]), "r"(r[61]), "r"(r[62]), "r"(r[63]),
        "r"(taddr)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_f16_ss(
    uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_f16_ts(
    uint32_t d, uint32_t a_tmem, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
      "}"
      ::"r"(d), "r"(a_tmem), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_f8_ss(
    uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
}

enum class Major : uint8_t { K = 0, MN = 1 };

__device__ __forceinline__ constexpr uint64_t make_mma_smem_desc(
    uint32_t matrix_addr, uint32_t lbo, uint32_t sbo, uint32_t layout_code = 2u) {
  auto enc = [](uint32_t x) -> uint64_t { return static_cast<uint64_t>((x & 0x3FFFFu) >> 4); };
  return enc(matrix_addr) | (enc(lbo) << 16) | (enc(sbo) << 32) | (uint64_t(1u) << 46) |
         (static_cast<uint64_t>(layout_code & 0x7u) << 61);
}

[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_mma_inst_desc_bf16(
    uint32_t M, uint32_t N, Major a_major, Major b_major) {
  return (1u << 4) | (1u << 7) | (1u << 10) |
         ((static_cast<uint32_t>(a_major) & 1u) << 15) |
         ((static_cast<uint32_t>(b_major) & 1u) << 16) |
         (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_mma_inst_desc_e4m3(
    uint32_t M, uint32_t N, Major a_major, Major b_major) {
  return (1u << 4) | (0u << 7) | (0u << 10) |
         ((static_cast<uint32_t>(a_major) & 1u) << 15) |
         ((static_cast<uint32_t>(b_major) & 1u) << 16) |
         (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ uint32_t swizzle_vec16(uint32_t r, uint32_t v_in) {
  if constexpr (kKvRowVecs == 4u) {
    return v_in ^ ((r >> 1) & 3u);  // SWIZZLE_64B
  } else {
    return v_in ^ (r & 7u);         // SWIZZLE_128B
  }
}

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

#if LAOYAO_PAGED_GQA_KV_FP8
__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  const uint16_t lo = pack_e4m3x2(a, b);
  const uint16_t hi = pack_e4m3x2(c, d);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t b) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
}

__device__ __forceinline__ float bf16x8_amax(uint4 v, float amax) {
  const float2 f0 = bf16x2_to_f32x2(v.x);
  const float2 f1 = bf16x2_to_f32x2(v.y);
  const float2 f2 = bf16x2_to_f32x2(v.z);
  const float2 f3 = bf16x2_to_f32x2(v.w);
  amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
  amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
  return amax;
}
#endif

__device__ __forceinline__ float load_eff_sm_scale_log2(const PagedGqaParams& p) {
#if LAOYAO_PAGED_GQA_KV_FP8
  const float ks = (p.k_scale_ptr != nullptr) ? __ldg(p.k_scale_ptr) : p.k_scale_val;
  return p.sm_scale_log2 * ks;
#else
  return p.sm_scale_log2;
#endif
}

__device__ __forceinline__ float load_v_scale(const PagedGqaParams& p) {
#if LAOYAO_PAGED_GQA_KV_FP8
  return (p.v_scale_ptr != nullptr) ? __ldg(p.v_scale_ptr) : p.v_scale_val;
#else
  return 1.0f;
#endif
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  return d;
}

struct PageTok {
  int32_t pb;
  uint32_t toff;
};

struct PageSpec {
  const int32_t* bt_row;
  uint32_t max_blocks;
  uint32_t page_size;
  int32_t page_size_shift;
  uint32_t page_size_mask;
};

__device__ __noinline__ PageTok resolve_page_tok_nonpow2(
    uint32_t page_size, uint32_t max_blocks, const int32_t* bt_row, uint32_t k_pos) {
  const uint32_t lb = k_pos / page_size;
  if (lb >= max_blocks) return {-1, 0u};
  return {__ldg(bt_row + lb), k_pos - lb * page_size};
}

template <bool kOutlineNonPow2 = true>
__device__ __forceinline__ int32_t resolve_page_tok_spec(
    PageSpec ps, uint32_t k_pos, uint32_t cta_k_hi, uint32_t& tok_off) {
  if (k_pos >= cta_k_hi) {
    tok_off = 0u;
    return -1;
  }
  if (ps.page_size_shift >= 0) {
    const uint32_t lb = k_pos >> ps.page_size_shift;
    tok_off = k_pos & ps.page_size_mask;
    if (lb >= ps.max_blocks) {
      tok_off = 0u;
      return -1;
    }
    return __ldg(ps.bt_row + lb);
  }
  if constexpr (kOutlineNonPow2) {
    const PageTok pt = resolve_page_tok_nonpow2(ps.page_size, ps.max_blocks, ps.bt_row, k_pos);
    tok_off = pt.toff;
    return pt.pb;
  } else {
    const uint32_t lb = k_pos / ps.page_size;
    tok_off = k_pos - lb * ps.page_size;
    if (lb >= ps.max_blocks) {
      tok_off = 0u;
      return -1;
    }
    return __ldg(ps.bt_row + lb);
  }
}

__device__ __forceinline__ int32_t resolve_page_tok(
    const PagedGqaParams& p,
    const int32_t* bt_row,
    uint32_t k_pos,
    uint32_t cta_k_hi,
    uint32_t& tok_off) {
  return resolve_page_tok_spec<true>(
      {bt_row, p.max_blocks, p.page_size, p.page_size_shift, p.page_size_mask},
      k_pos, cta_k_hi, tok_off);
}

__device__ __forceinline__ void compute_row_k_bounds(
    int32_t kv_len,
    int32_t q_len,
    int32_t qi,
    int32_t sliding_window,
    uint8_t causal,
    int32_t& out_lo,
    int32_t& out_hi) {
  const int64_t q_pos = int64_t(kv_len) - int64_t(q_len) + int64_t(qi);
  int64_t lo = 0;
  if (sliding_window > 0) {
    const int64_t cand = q_pos - int64_t(sliding_window) + 1;
    lo = cand > 0 ? cand : 0;
  }
  int64_t hi;
  if (causal != 0u) {
    const int64_t cand = q_pos + 1;
    hi = cand < int64_t(kv_len) ? cand : int64_t(kv_len);
  } else if (sliding_window > 0) {
    const int64_t cand = q_pos + int64_t(sliding_window);
    hi = cand < int64_t(kv_len) ? cand : int64_t(kv_len);
  } else {
    hi = int64_t(kv_len);
  }
  if (hi < lo) hi = lo;
  out_lo = static_cast<int32_t>(lo);
  out_hi = static_cast<int32_t>(hi);
}

__device__ __forceinline__ bool compute_cta_split_k_range(
    const PagedGqaParams& p,
    uint32_t b,
    uint32_t q_len,
    uint32_t q_first,
    uint32_t q_last,
    uint32_t split_id,
    int32_t& kv_len,
    uint32_t& cta_k_lo,
    uint32_t& cta_k_hi,
    uint32_t& split_tile_start,
    uint32_t& num_k_tiles) {
  const int32_t seq_len_raw = __ldg(p.seq_lens + b);
  kv_len = (seq_len_raw > 0) ? seq_len_raw : 0;
  if (kv_len <= 0) {
    num_k_tiles = 0u;
    return false;
  }
  int32_t dummy_hi, dummy_lo, cta_k_lo_i, cta_k_hi_i;
  compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(q_first),
                       p.sliding_window, p.causal, cta_k_lo_i, dummy_hi);
  compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(q_last),
                       p.sliding_window, p.causal, dummy_lo, cta_k_hi_i);
  const int64_t max_kv_cap = int64_t(p.max_blocks) * int64_t(p.page_size);
  if (int64_t(cta_k_hi_i) > max_kv_cap) {
    cta_k_hi_i = static_cast<int32_t>(max_kv_cap);
  }
  if (cta_k_lo_i >= cta_k_hi_i) {
    num_k_tiles = 0u;
    return false;
  }
  // Align down to `tma_rows` (divides `page_size`, so stays inside the first active physical page).
  cta_k_lo = (p.tma_rows > 0u) ? (static_cast<uint32_t>(cta_k_lo_i) & ~(p.tma_rows - 1u))
                               : static_cast<uint32_t>(cta_k_lo_i);
  cta_k_hi = static_cast<uint32_t>(cta_k_hi_i);
  const uint32_t total_k_tiles = div_ceil_u32(cta_k_hi - cta_k_lo, kBN);
  const uint32_t tiles_per_split = div_ceil_u32(total_k_tiles, p.num_splits);
  split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);
  if (split_tile_start >= split_tile_end) {
    num_k_tiles = 0u;
    return false;
  }
  num_k_tiles = split_tile_end - split_tile_start;
  return true;
}

__device__ __forceinline__ void apply_interval_mask_64(
    uint32_t& m0, uint32_t& m1, int32_t rel_lo, int32_t rel_hi) {
  if (rel_hi <= 0 || rel_lo >= 64 || rel_lo >= rel_hi) {
    m0 = 0u;
    m1 = 0u;
    return;
  }
  if (rel_lo > 0) {
    if (rel_lo >= 32) {
      m0 = 0u;
      m1 &= (~0u) << static_cast<uint32_t>(rel_lo - 32);
    } else {
      m0 &= (~0u) << static_cast<uint32_t>(rel_lo);
    }
  }
  if (rel_hi < 64) {
    if (rel_hi <= 32) {
      m0 &= (rel_hi == 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(rel_hi)) - 1u);
      m1 = 0u;
    } else {
      m1 &= (1u << static_cast<uint32_t>(rel_hi - 32)) - 1u;
    }
  }
}

__device__ __forceinline__ void decode_m_row(
    uint32_t m_start, uint32_t r, uint32_t h_kv, uint32_t gqa, uint32_t& qi, uint32_t& h_q) {
  const uint32_t mg = m_start + r;
  qi = mg / gqa;
  h_q = h_kv * gqa + (mg - qi * gqa);
}

template <typename T>
__device__ __forceinline__ T* index_qol_ptr(
    T* base,
    uint8_t is_4d,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t qi,
    uint32_t h_q,
    int64_t req_stride,
    int64_t tok_stride,
    int64_t head_stride) {
  const int64_t tok_off = (is_4d != 0u) ? (int64_t(b) * req_stride + int64_t(qi) * tok_stride)
                                        : (int64_t(q_tok_base + qi) * tok_stride);
  return base + tok_off + int64_t(h_q) * head_stride;
}

__device__ __forceinline__ const __nv_bfloat16* get_q_row_ptr(
    const PagedGqaParams& p, uint32_t b, uint32_t q_tok_base, uint32_t qi, uint32_t h_q) {
  return index_qol_ptr(p.q, p.is_4d, b, q_tok_base, qi, h_q,
                       p.q_req_stride, p.q_tok_stride, p.q_head_stride);
}

__device__ __forceinline__ __nv_bfloat16* get_out_row_ptr(
    const PagedGqaParams& p, uint32_t b, uint32_t q_tok_base, uint32_t qi, uint32_t h_q) {
  return index_qol_ptr(p.out, p.is_4d, b, q_tok_base, qi, h_q,
                       p.out_req_stride, p.out_tok_stride, p.out_head_stride);
}

__device__ __forceinline__ float* get_lse_ptr(
    const PagedGqaParams& p, uint32_t b, uint32_t q_tok_base, uint32_t qi, uint32_t h_q) {
  return index_qol_ptr(p.out_lse, p.is_4d, b, q_tok_base, qi, h_q,
                       p.lse_req_stride, p.lse_tok_stride, p.lse_head_stride);
}

// ---- Shared BM=64 / BM=128 Attention Device Primitives ----

template <uint32_t kStages>
__device__ __forceinline__ void advance_ring(uint32_t& st, uint32_t& par) {
  if (++st == kStages) {
    st = 0u;
    par ^= 1u;
  }
}

template <uint32_t kStages>
__device__ __forceinline__ void advance_ring_after_warmup(
    uint32_t& st, uint32_t& par, uint32_t count_after) {
  if (++st == kStages) {
    st = 0u;
    if (count_after > kStages) par ^= 1u;
  }
}

__device__ __forceinline__ void warp_reduce_inner_bounds(int32_t& lo, int32_t& hi) {
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    const int32_t o_lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
    const int32_t o_hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
    if (o_lo > lo) lo = o_lo;
    if (o_hi < hi) hi = o_hi;
  }
}

__device__ __forceinline__ bool check_running_max_delayed(
    float tile_m, float m_run, float& m_new) {
  const bool update = (tile_m > m_run + kRescaleDeltaLog2);
  m_new = update ? tile_m : m_run;
  return update && (m_run > -INFINITY);
}

__device__ __forceinline__ bool update_running_max_delayed(
    float tile_m, float m_run, float& m_new, float& alpha) {
  const bool jump = check_running_max_delayed(tile_m, m_run, m_new);
  alpha = jump ? exp2_fast(m_run - m_new) : 1.0f;
  return jump;
}

template <bool kEvict>
__device__ __forceinline__ void tma_load_4d_atoms(
    uint4 (&smem_plane)[kKvAtoms][kBN][kKvRowVecs],
    const CUtensorMap* tmap,
    uint32_t row_off,
    uint32_t h_kv,
    int32_t toff,
    int32_t pb,
    uint64_t* bar,
    uint64_t cache_hint = 0ull) {
#pragma unroll
  for (uint32_t atom = 0u; atom < kKvAtoms; ++atom) {
    if constexpr (kEvict) {
      tma_load_4d_evict(
          &smem_plane[atom][row_off][0], tmap,
          static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
          toff, pb, bar, cache_hint);
    } else {
      tma_load_4d(
          &smem_plane[atom][row_off][0], tmap,
          static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
          toff, pb, bar);
    }
  }
}

// 32-lane warp-parallel pre-scan of direct-TMA full tiles' block_table slice (L1 prefetch + neg check).
__device__ __forceinline__ uint32_t prod_prescan_direct_bt(
    const PagedGqaParams& p,
    const int32_t* bt_row,
    uint32_t k_split_base,
    uint32_t cta_k_hi,
    uint32_t num_k_tiles,
    uint32_t n_sub,
    uint32_t lane,
    uint32_t& lb_start) {
  lb_start = 0u;
  if (p.page_size_shift < 0 || p.tma_rows != p.page_size || cta_k_hi <= k_split_base) {
    return 0u;
  }
  const uint32_t max_full = min_u32(num_k_tiles, (cta_k_hi - k_split_base) / kBN);
  lb_start = k_split_base >> p.page_size_shift;
  const uint32_t lb_end = lb_start + max_full * n_sub;
  if (max_full == 0u || lb_end > p.max_blocks) return 0u;
  bool my_neg = false;
  for (uint32_t lb = lb_start + lane; lb < lb_end; lb += 32u) {
    if (__ldg(bt_row + lb) < 0) my_neg = true;
  }
  return (__any_sync(0xFFFFFFFFu, my_neg) == 0) ? max_full : 0u;
}

template <typename ResolveFn>
__device__ __forceinline__ void prod_cpasync_kv_tile(
    uint4 (&smem_k)[kKvAtoms][kBN][kKvRowVecs],
    uint4 (&smem_v)[kKvAtoms][kBN][kKvRowVecs],
    uint32_t (&valid_mask)[2],
    const KvElemT* k_head_base,
    const KvElemT* v_head_base,
    const __nv_bfloat16* q_dummy,
    int64_t k_block_stride,
    int64_t k_tok_stride,
    int64_t v_block_stride,
    int64_t v_tok_stride,
    uint32_t k_base,
    uint32_t lane,
    ResolveFn&& resolve_tok) {
  const uint32_t kv_v = lane & (kKvVecD - 1u);
  const uint32_t kv_atom = kv_v / kKvRowVecs;
  const uint32_t kv_vin = kv_v & (kKvRowVecs - 1u);
  const uint32_t kv_r0 = lane / kKvVecD;
  constexpr uint32_t kRowsPerIter = 32u / kKvVecD;  // BF16: 4/2, FP8: 8/4
  constexpr uint32_t kIters = kBN / kRowsPerIter;

  uint32_t dummy_t;
  const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_tok(k_base + lane, dummy_t) >= 0);
  const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_tok(k_base + 32u + lane, dummy_t) >= 0);
  if (lane == 0u) {
    valid_mask[0] = m0;
    valid_mask[1] = m1;
  }
#pragma unroll 1
  for (uint32_t it = 0u; it < kIters; ++it) {
    const uint32_t r = kv_r0 + it * kRowsPerIter;
    uint32_t toff;
    const int32_t pb = resolve_tok(k_base + r, toff);
    const bool valid = (pb >= 0);
    const void* kptr =
        valid ? static_cast<const void*>(
                    k_head_base + int64_t(pb) * k_block_stride +
                    int64_t(toff) * k_tok_stride + kv_v * kKvElemsPerVec16)
              : static_cast<const void*>(q_dummy);
    const void* vptr =
        valid ? static_cast<const void*>(
                    v_head_base + int64_t(pb) * v_block_stride +
                    int64_t(toff) * v_tok_stride + kv_v * kKvElemsPerVec16)
              : static_cast<const void*>(q_dummy);
    const uint32_t swz = swizzle_vec16(r, kv_vin);
    cp_async_cg_16_zfill(&smem_k[kv_atom][r][swz], kptr, valid);
    cp_async_cg_16_zfill(&smem_v[kv_atom][r][swz], vptr, valid);
  }
  cp_async_commit();
  cp_async_wait_group<0u>();
  fence_proxy_async_shared();
}

template <uint32_t kM>
__device__ __forceinline__ void tcgen05_issue_qk(uint32_t s_tmem, uint32_t q_base, uint32_t kb) {
  if constexpr (kKvFp8) {
    constexpr uint32_t idesc_qk = make_mma_inst_desc_e4m3(kM, kBN, Major::K, Major::K);
#pragma unroll
    for (uint32_t k32 = 0u; k32 < kD32; ++k32) {
      const uint64_t da = make_mma_smem_desc(q_base + k32 * 32u, 0u, kKvSmemSbo, kKvSmemLayout);
      const uint64_t db = make_mma_smem_desc(kb + k32 * 32u, 0u, kKvSmemSbo, kKvSmemLayout);
      tcgen05_mma_f8_ss(s_tmem, da, db, idesc_qk, k32 ? 1u : 0u);
    }
  } else {
    constexpr uint32_t idesc_qk = make_mma_inst_desc_bf16(kM, kBN, Major::K, Major::K);
    constexpr uint32_t kQAtomBytes = kM * 128u;
#pragma unroll
    for (uint32_t k16 = 0u; k16 < kD16; ++k16) {
      const uint32_t atom = k16 >> 2;
      const uint32_t kin = k16 & 3u;
      const uint64_t da = make_mma_smem_desc(q_base + atom * kQAtomBytes + kin * 32u, 0u, 1024u);
      const uint64_t db = make_mma_smem_desc(kb + atom * 8192u + kin * 32u, 0u, 1024u);
      tcgen05_mma_f16_ss(s_tmem, da, db, idesc_qk, k16 ? 1u : 0u);
    }
  }
}

template <uint32_t kM>
__device__ __forceinline__ void tcgen05_issue_pv_ss(
    uint32_t o_tmem, uint32_t p_base, uint32_t vb, bool accum_o) {
  if constexpr (kKvFp8) {
    constexpr uint32_t idesc_pv = make_mma_inst_desc_e4m3(kM, kHeadDim, Major::K, Major::MN);
#pragma unroll
    for (uint32_t k32 = 0u; k32 < 2u; ++k32) {
      const uint64_t da = make_mma_smem_desc(p_base + k32 * 32u, 0u, 512u, 4u);  // SW64
      const uint64_t db =
          make_mma_smem_desc(vb + k32 * 32u * kHeadDim, 0u, kKvSmemSbo, kKvSmemLayout);
      tcgen05_mma_f8_ss(o_tmem, da, db, idesc_pv, (accum_o || k32 != 0u) ? 1u : 0u);
    }
  } else {
    constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(kM, kHeadDim, Major::K, Major::MN);
#pragma unroll
    for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
      const uint64_t da = make_mma_smem_desc(p_base + k16 * 32u, 0u, 1024u);
      const uint64_t db = make_mma_smem_desc(vb + k16 * 2048u, 8192u, 1024u);
      tcgen05_mma_f16_ss(o_tmem, da, db, idesc_pv, (accum_o || k16 != 0u) ? 1u : 0u);
    }
  }
}

template <uint32_t kM>
[[maybe_unused]] __device__ __forceinline__ void tcgen05_issue_pv_ts(
    uint32_t o_tmem, uint32_t p_tmem, uint32_t vb, bool accum_o) {
  constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(kM, kHeadDim, Major::K, Major::MN);
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
    const uint64_t db = make_mma_smem_desc(vb + k16 * 2048u, 8192u, 1024u);
    tcgen05_mma_f16_ts(o_tmem, p_tmem + k16 * 8u, db, idesc_pv, (accum_o || k16 != 0u) ? 1u : 0u);
  }
}

#if LAOYAO_PAGED_GQA_KV_FP8
__device__ __forceinline__ uint32_t quant_bf16x4_to_e4m3x4(
    uint32_t b0, uint32_t b1, float2 inv_sc2) {
  const float2 f0 = mul_f32x2(bf16x2_to_f32x2(b0), inv_sc2);
  const float2 f1 = mul_f32x2(bf16x2_to_f32x2(b1), inv_sc2);
  return pack_e4m3x4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint4 quant_bf16x16_to_e4m3x16(
    uint4 v0, uint4 v1, float2 inv_sc2) {
  return make_uint4(
      quant_bf16x4_to_e4m3x4(v0.x, v0.y, inv_sc2),
      quant_bf16x4_to_e4m3x4(v0.z, v0.w, inv_sc2),
      quant_bf16x4_to_e4m3x4(v1.x, v1.y, inv_sc2),
      quant_bf16x4_to_e4m3x4(v1.z, v1.w, inv_sc2));
}

// BM=64 FP8 dynamic per-row Q quantizer (2 threads/row; warp w owns rows w*16..w*16+15).
// Uses L1-cached 2-pass load so D=64 BM=64 stays strictly within 80 regs (STACK:0, 4 CTAs/SM).
__device__ __forceinline__ void wg0_load_q_fp8_bm64(
    uint4 (&smem_q)[kKvAtoms][kBM64][kKvRowVecs],
    float (&q_row_scale)[kBM64],
    uint64_t* mbar_q_ready,
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t lane,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid) {
  constexpr uint32_t kHalfVecs = kVecD / 2u;        // 4 (D=64) or 8 (D=128) BF16 uint4s
  constexpr uint32_t kHalfKvVecs = kKvRowVecs / 2u; // 2 (D=64) or 4 (D=128) FP8 uint4s
  const uint32_t r = tid >> 1;
  const uint32_t half = tid & 1u;
  const bool valid = (r < m_valid);

  const uint4* src = nullptr;
  float amax = 0.0f;
  if (valid) {
    uint32_t qi, h_q;
    decode_m_row(m_start, r, h_kv, p.gqa, qi, h_q);
    src = reinterpret_cast<const uint4*>(get_q_row_ptr(p, b, q_tok_base, qi, h_q)) + half * kHalfVecs;
#pragma unroll
    for (uint32_t i = 0u; i < kHalfVecs; ++i) {
      amax = bf16x8_amax(__ldg(src + i), amax);
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  const bool nz = valid && (amax > 1e-30f);
  const float q_scale = nz ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv_sc = nz ? (448.0f / amax) : 0.0f;
  const float2 inv_sc2 = make_float2(inv_sc, inv_sc);
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (uint32_t j = 0u; j < kHalfKvVecs; ++j) {
    const uint32_t c = half * kHalfKvVecs + j;
    smem_q[0][r][swizzle_vec16(r, c)] =
        nz ? quant_bf16x16_to_e4m3x16(__ldg(src + 2u * j), __ldg(src + 2u * j + 1u), inv_sc2) : zero4;
  }
  if (half == 0u) q_row_scale[r] = q_scale;
  fence_proxy_async_shared();
  __syncwarp();
  if (lane == 0u) mbar_arrive(mbar_q_ready);
}

// BM=128 FP8 dynamic per-row Q quantizer (1 thread/row; returns per-row q_scale in register).
__device__ __forceinline__ float wg0_load_q_fp8_bm128(
    uint4 (&smem_q)[kKvAtoms][kBM][kKvRowVecs],
    uint64_t* mbar_q_ready,
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t lane,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid) {
  float q_scale = 1.0f;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if (tid < m_valid) {
    uint32_t qi, h_q;
    decode_m_row(m_start, tid, h_kv, p.gqa, qi, h_q);
    const uint4* src = reinterpret_cast<const uint4*>(get_q_row_ptr(p, b, q_tok_base, qi, h_q));
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kVecD; ++i) {
      amax = bf16x8_amax(__ldg(src + i), amax);
    }
    const bool nz = (amax > 1e-30f);
    q_scale = nz ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_sc = nz ? (448.0f / amax) : 0.0f;
    const float2 inv_sc2 = make_float2(inv_sc, inv_sc);
#pragma unroll
    for (uint32_t c = 0u; c < kKvRowVecs; ++c) {
      const uint4 v0 = __ldg(src + 2u * c);
      const uint4 v1 = __ldg(src + 2u * c + 1u);
      smem_q[0][tid][swizzle_vec16(tid, c)] =
          nz ? quant_bf16x16_to_e4m3x16(v0, v1, inv_sc2) : zero4;
    }
  } else {
#pragma unroll
    for (uint32_t c = 0u; c < kKvRowVecs; ++c) {
      smem_q[0][tid][c] = zero4;
    }
  }
  fence_proxy_async_shared();
  __syncwarp();
  if (lane == 0u) mbar_arrive(mbar_q_ready);
  return q_scale;
}
#else
template <uint32_t kRows>
__device__ __forceinline__ void wg0_load_q_sw128(
    uint4 (&smem_q)[kAtoms][kRows][8],
    uint64_t* mbar_q_ready,
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t lane,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid) {
  constexpr uint32_t kQRowsPerIter = 128u / kVecD;  // 16 (D=64) or 8 (D=128)
  constexpr uint32_t kQIters = kRows / kQRowsPerIter;
  const uint32_t qv = tid & (kVecD - 1u);
  const uint32_t q_atom = qv >> 3;
  const uint32_t q_vin = qv & 7u;
  const uint32_t qr0 = tid / kVecD;
#pragma unroll
  for (uint32_t it = 0u; it < kQIters; ++it) {
    const uint32_t r = qr0 + it * kQRowsPerIter;
    const bool valid = (r < m_valid);
    const void* gptr = p.q;
    if (valid) {
      uint32_t qi, h_q;
      decode_m_row(m_start, r, h_kv, p.gqa, qi, h_q);
      gptr = get_q_row_ptr(p, b, q_tok_base, qi, h_q) + qv * 8u;
    }
    cp_async_cg_16_zfill(&smem_q[q_atom][r][q_vin ^ (r & 7u)], gptr, valid);
  }
  cp_async_commit();
  cp_async_wait_group<0u>();
  fence_proxy_async_shared();
  __syncwarp();
  if (lane == 0u) mbar_arrive(mbar_q_ready);
}
#endif

template <uint32_t kRows>
__device__ __forceinline__ void wg0_store_out_sw128(
    const uint4 (&smem_q)[kAtoms][kRows][8],
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid) {
  const uint32_t total_vec = m_valid * kVecD;
  for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
    const uint32_t r = idx / kVecD;
    const uint32_t v = idx - r * kVecD;
    uint32_t qi, h_q;
    decode_m_row(m_start, r, h_kv, p.gqa, qi, h_q);
    *reinterpret_cast<uint4*>(get_out_row_ptr(p, b, q_tok_base, qi, h_q) + v * 8u) =
        smem_q[v >> 3][r][(v & 7u) ^ (r & 7u)];
  }
}

#endif  // __CUDA_ARCH__ >= 1000

// ---------------------------------------------------------------------------
// Kernel 0: Varlen GPU Tile Builder (1 CTA, 256 threads, zero host .item())
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256, 1) void build_varlen_tiles_kernel(PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ uint32_t s_warp_sums[8];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  if (p.B == 1u) {
    const int32_t bos_i = __ldg(p.cu_seqlens_q + 0);
    const int32_t eos_i = __ldg(p.cu_seqlens_q + 1);
    const uint32_t bos = (bos_i > 0) ? static_cast<uint32_t>(bos_i) : 0u;
    const uint32_t eos = (eos_i > bos_i) ? static_cast<uint32_t>(eos_i) : bos;
    const uint32_t q_len = eos - bos;
    const uint32_t nt = (q_len > 0u) ? div_ceil_u32(q_len * p.gqa, p.bm) : 0u;
    for (uint32_t t = tid; t < nt; t += 256u) {
      VarlenTileMeta m;
      m.req_idx = 0u;
      m.q_tok_base = bos;
      m.q_len = q_len;
      m.m_start = t * p.bm;
      p.varlen_tiles[t] = m;
    }
    if (tid == 0u) {
      p.varlen_hdr->total_tiles = nt;
      p.varlen_hdr->active_tokens = eos;
    }
    pdl_launch_dependents();
    return;
  }

  uint32_t running_tiles = 0u;
  for (uint32_t b_base = 0u; b_base < p.B; b_base += 256u) {
    const uint32_t b = b_base + tid;
    uint32_t bos = 0u;
    uint32_t q_len = 0u;
    uint32_t nt = 0u;
    if (b < p.B) {
      const int32_t bos_i = __ldg(p.cu_seqlens_q + b);
      const int32_t eos_i = __ldg(p.cu_seqlens_q + b + 1u);
      bos = (bos_i > 0) ? static_cast<uint32_t>(bos_i) : 0u;
      q_len = (eos_i > bos_i) ? static_cast<uint32_t>(eos_i - bos_i) : 0u;
      nt = (q_len > 0u) ? div_ceil_u32(q_len * p.gqa, p.bm) : 0u;
    }

    uint32_t val = nt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
      if (lane >= off) val += up;
    }
    if (lane == 31u) {
      s_warp_sums[warp] = val;
    }
    __syncthreads();

    if (warp == 0u) {
      uint32_t ws = (lane < 8u) ? s_warp_sums[lane] : 0u;
#pragma unroll
      for (uint32_t off = 1u; off < 8u; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
        if (lane >= off) ws += up;
      }
      if (lane < 8u) s_warp_sums[lane] = ws;
    }
    __syncthreads();

    const uint32_t warp_excl = (warp > 0u) ? s_warp_sums[warp - 1u] : 0u;
    const uint32_t global_excl = running_tiles + warp_excl + (val - nt);
    if (b < p.B && nt > 0u) {
      for (uint32_t t = 0u; t < nt; ++t) {
        VarlenTileMeta m;
        m.req_idx = b;
        m.q_tok_base = bos;
        m.q_len = q_len;
        m.m_start = t * p.bm;
        p.varlen_tiles[global_excl + t] = m;
      }
    }
    running_tiles += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0u) {
    const int32_t tot_tok_i = __ldg(p.cu_seqlens_q + p.B);
    p.varlen_hdr->total_tiles = running_tiles;
    p.varlen_hdr->active_tokens = (tot_tok_i > 0) ? static_cast<uint32_t>(tot_tok_i) : 0u;
  }
  pdl_launch_dependents();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: SM103 `tcgen05` + 4D TMA SW128 Warp-Specialized Paged GQA Stage 1
// ---------------------------------------------------------------------------

struct alignas(1024) PagedGqaTcgen05Smem {
  union {
    struct {
      alignas(1024) uint4 q[kKvAtoms][kBM][kKvRowVecs];  // FP8: 8/16 KiB; BF16: 16/32 KiB
#if LAOYAO_PAGED_GQA_KV_FP8
      alignas(1024) uint4 p[2][kBM][4];                  // 16 KiB SW64 double-buffered P
#endif
    } qp;
    alignas(1024) uint4 epi_bf16[kAtoms][kBM][8];        // 16 KiB (D=64) / 32 KiB (D=128)
  };
  union {
    struct {
      alignas(1024) uint4 k[kKvStages][kKvAtoms][kBN][kKvRowVecs];
      alignas(1024) uint4 v[kKvStages][kKvAtoms][kBN][kKvRowVecs];
    } kv;
    alignas(1024) uint4 epi_f4[kBM * kVecF4];            // 32 KiB (D=64) / 64 KiB (D=128)
  };
  alignas(16) int32_t tmp_pbs[8];                        // 32 B scratch (cold boundary path)
  alignas(16) uint32_t tmp_toffs[8];                     // 32 B scratch (cold boundary path)
  alignas(16) uint32_t valid_mask[kKvStages][2];         // 32..40 B
  alignas(8) uint64_t mbar_q_ready;                      //  8 B
  alignas(8) uint64_t mbar_kv_full[kKvStages];           // 32..40 B
  alignas(8) uint64_t mbar_kv_free[kKvStages];           // 32..40 B
  alignas(8) uint64_t mbar_tma_tmp;                      //  8 B (partial/invalid boundary chunk)
  alignas(8) uint64_t mbar_qk_done[2];                   // 16 B
  alignas(8) uint64_t mbar_s_free[2];                    // 16 B
  alignas(8) uint64_t mbar_p_ready[2];                   // 16 B
  alignas(8) uint64_t mbar_pv_done[2];                   // 16 B
  uint32_t tmem_addr;                                    //  4 B
};
static_assert(sizeof(PagedGqaTcgen05Smem) <= ((kHeadDim == 64u || kKvFp8) ? 113u : 227u) * 1024u,
              "PagedGqaTcgen05Smem exceeds per-CTA SMEM budget");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <uint32_t kThreads>
__device__ __forceinline__ void paged_gqa_empty_exit(
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid,
    uint32_t split_id) {
  if (p.num_splits == 1u) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t total_vec = m_valid * kVecD;
    for (uint32_t idx = tid; idx < total_vec; idx += kThreads) {
      const uint32_t r = idx / kVecD;
      const uint32_t v = idx - r * kVecD;
      uint32_t qi, h_q;
      decode_m_row(m_start, r, h_kv, p.gqa, qi, h_q);
      *reinterpret_cast<uint4*>(get_out_row_ptr(p, b, q_tok_base, qi, h_q) + v * 8u) = zero4;
    }
    if (p.out_lse != nullptr && tid < m_valid) {
      uint32_t qi, h_q;
      decode_m_row(m_start, tid, h_kv, p.gqa, qi, h_q);
      *get_lse_ptr(p, b, q_tok_base, qi, h_q) = -INFINITY;
    }
  } else if (tid < m_valid) {
    uint32_t qi, h_q;
    decode_m_row(m_start, tid, h_kv, p.gqa, qi, h_q);
    const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
    p.partial_lse[row_id * int64_t(p.num_splits) + int64_t(split_id)] = -INFINITY;
  }
}
#endif

template <bool kVarlen>
__global__ __launch_bounds__(kNumThreads, kMinBlocksPerSm)
void paged_gqa_tcgen05_kernel(
    __grid_constant__ const CUtensorMap k_tmap,
    __grid_constant__ const CUtensorMap v_tmap,
    PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<PagedGqaTcgen05Smem*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t split_id = blockIdx.z;
  const bool use_pdl = kVarlen || (p.num_splits > 1u);

  if (use_pdl) pdl_wait();

  const uint32_t flat_x = blockIdx.x;
  const uint32_t tile_pos = flat_x / p.H_kv;
  const uint32_t h_kv = flat_x - tile_pos * p.H_kv;

  uint32_t b, q_tok_base, q_len, m_start;
  if constexpr (kVarlen) {
    const uint32_t tot_tiles = p.varlen_hdr->total_tiles;
    if (tile_pos >= tot_tiles) {
      if (use_pdl) pdl_launch_dependents();
      return;
    }
    const uint32_t tile_idx = (p.causal != 0u) ? (tot_tiles - 1u - tile_pos) : tile_pos;
    const VarlenTileMeta meta = p.varlen_tiles[tile_idx];
    b = meta.req_idx;
    q_tok_base = meta.q_tok_base;
    q_len = meta.q_len;
    m_start = meta.m_start;
  } else {
    b = tile_pos / p.num_m_tiles;
    const uint32_t m_tile = tile_pos - b * p.num_m_tiles;
    q_tok_base = b * p.Q;
    q_len = p.Q;
    m_start = m_tile * kBM;
  }

  const uint32_t m_valid = min_u32(kBM, q_len * p.gqa - m_start);
  const uint32_t q_first = m_start / p.gqa;
  const uint32_t q_last = (m_start + m_valid - 1u) / p.gqa;

  int32_t kv_len;
  uint32_t cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles;
  if (!compute_cta_split_k_range(p, b, q_len, q_first, q_last, split_id,
                                 kv_len, cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles)) {
    paged_gqa_empty_exit<kNumThreads>(p, tid, b, q_tok_base, h_kv, m_start, m_valid, split_id);
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    const uint32_t num_active_warps = min_u32(4u, div_ceil_u32(m_valid, 32u));
    mbar_init(&smem.mbar_q_ready, 4u);
#pragma unroll
    for (uint32_t s = 0u; s < kKvStages; ++s) {
      mbar_init(&smem.mbar_kv_full[s], (p.tma_rows > 0u) ? 1u : 32u);
      mbar_init(&smem.mbar_kv_free[s], 1u);
    }
    mbar_init(&smem.mbar_tma_tmp, 1u);
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
      mbar_init(&smem.mbar_qk_done[s], 1u);
      mbar_init(&smem.mbar_s_free[s], num_active_warps);
      mbar_init(&smem.mbar_p_ready[s], num_active_warps);
      mbar_init(&smem.mbar_pv_done[s], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;
  const uint32_t k_split_base = cta_k_lo + split_tile_start * kBN;

  // =========================================================================
  // ROLE 1: Warp 5 (1 elected lane) — Double-Buffered tcgen05 QK + PV Issuer
  // =========================================================================
  if (warp == kMmaWarp) {
    if (elect_one_lane()) {
      const uint32_t q_base = to_shared(&smem.qp.q[0][0][0]);
      const uint32_t k0_base = to_shared(&smem.kv.k[0][0][0][0]);
      const uint32_t v0_base = to_shared(&smem.kv.v[0][0][0][0]);
#if LAOYAO_PAGED_GQA_KV_FP8
      const uint32_t p0_base = to_shared(&smem.qp.p[0][0][0]);
#endif

      auto issue_qk = [&](uint32_t kv_st, uint32_t sp) {
        tcgen05_issue_qk<kBM>(tmem_base + (sp == 0u ? kTmemS0 : kTmemS1),
                              q_base, k0_base + kv_st * kStageBytes);
        tcgen05_commit_arrive(&smem.mbar_qk_done[sp]);
      };

      auto issue_pv = [&](uint32_t kv_st, uint32_t sp, bool accum_o) {
        const uint32_t vb = v0_base + kv_st * kStageBytes;
#if LAOYAO_PAGED_GQA_KV_FP8
        tcgen05_issue_pv_ss<kBM>(tmem_base + kTmemO, p0_base + sp * (kBM * 64u), vb, accum_o);
#else
        tcgen05_issue_pv_ts<kBM>(tmem_base + kTmemO,
                                 tmem_base + (sp == 0u ? kTmemP0 : kTmemP1), vb, accum_o);
#endif
        tcgen05_commit_arrive(&smem.mbar_pv_done[sp]);
        tcgen05_commit_arrive(&smem.mbar_kv_free[kv_st]);
      };

      mbar_wait_parity(&smem.mbar_q_ready, 0u);
      mbar_wait_parity(&smem.mbar_kv_full[0], 0u);
      tcgen05_fence_after_thread_sync();
      issue_qk(0u, 0u);

      uint32_t prev_kv_st = 0u;
      uint32_t cur_kv_st = 1u;
      uint32_t cur_kv_par = 0u;

      for (uint32_t c = 1u; c < num_k_tiles; ++c) {
        const uint32_t cur_sp = c & 1u;
        const uint32_t prev_sp = (c - 1u) & 1u;

        mbar_wait_parity(&smem.mbar_kv_full[cur_kv_st], cur_kv_par);
        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_s_free[cur_sp], ((c - 2u) >> 1) & 1u);
        }
        tcgen05_fence_after_thread_sync();
        issue_qk(cur_kv_st, cur_sp);

        mbar_wait_parity(&smem.mbar_p_ready[prev_sp], ((c - 1u) >> 1) & 1u);
        tcgen05_fence_after_thread_sync();
        issue_pv(prev_kv_st, prev_sp, c > 1u);

        prev_kv_st = cur_kv_st;
        advance_ring<kKvStages>(cur_kv_st, cur_kv_par);
      }

      const uint32_t last = num_k_tiles - 1u;
      const uint32_t last_sp = last & 1u;
      mbar_wait_parity(&smem.mbar_p_ready[last_sp], (last >> 1) & 1u);
      tcgen05_fence_after_thread_sync();
      issue_pv(prev_kv_st, last_sp, last > 0u);
    }
  }
  // =========================================================================
  // ROLE 2: Warp 4 (32t) — 5-Stage 4D TMA SW128 Producer (+ cp.async path)
  // =========================================================================
  else if (warp == kProdWarp) {
    if (p.tma_rows > 0u) {
      const uint32_t tma_r = p.tma_rows;
      const uint32_t n_sub = kBN / tma_r;
      const uint32_t sub_kv_bytes = 2u * kKvAtoms * kKvRowBytes * tma_r;
      uint32_t lb_start = 0u;
      const uint32_t fast_tiles = prod_prescan_direct_bt(
          p, bt_row, k_split_base, cta_k_hi, num_k_tiles, n_sub, lane, lb_start);

      // HOT PATH: elected single-lane direct-TMA full tiles (zero per-tile validation, zero unpack)
      if (elect_one_lane()) {
        uint32_t st = 0u, free_par = 0u, lb_cur = lb_start;
        for (uint32_t c = 0u; c < fast_tiles; ++c) {
          if (c >= kKvStages) mbar_wait_parity(&smem.mbar_kv_free[st], free_par);
          smem.valid_mask[st][0] = 0xFFFFFFFFu;
          smem.valid_mask[st][1] = 0xFFFFFFFFu;
          mbar_arrive_expect_tx(&smem.mbar_kv_full[st], 2u * kStageBytes);
#pragma unroll 1
          for (uint32_t s = 0u; s < n_sub; ++s) {
            const int32_t pb = __ldg(bt_row + lb_cur + s);
            const uint32_t row_off = s * tma_r;
            tma_load_4d_atoms<false>(smem.kv.k[st], &k_tmap, row_off, h_kv, 0, pb, &smem.mbar_kv_full[st]);
            tma_load_4d_atoms<false>(smem.kv.v[st], &v_tmap, row_off, h_kv, 0, pb, &smem.mbar_kv_full[st]);
          }
          lb_cur += n_sub;
          advance_ring_after_warmup<kKvStages>(st, free_par, c + 1u);
        }
      }
      __syncwarp();

      // COLD TAIL: partial boundary tile, non-direct TMA (tma_r < page_size), or pb < 0
      if (fast_tiles < num_k_tiles) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t st = fast_tiles % kKvStages;
        uint32_t free_par =
            (fast_tiles >= kKvStages) ? (((fast_tiles - kKvStages) / kKvStages) & 1u) : 0u;
        uint32_t tmp_par = 0u;

        for (uint32_t c = fast_tiles; c < num_k_tiles; ++c) {
          if (c >= kKvStages) {
            if (lane == 0u) mbar_wait_parity(&smem.mbar_kv_free[st], free_par);
            __syncwarp();
          }
          const uint32_t k_base = k_split_base + c * kBN;
          uint32_t is_fast = 0u;
          if (lane == 0u) {
            bool ok = (k_base + kBN <= cta_k_hi);
#pragma unroll 1
            for (uint32_t s = 0u; s < n_sub; ++s) {
              uint32_t toff = 0u;
              const int32_t pb = resolve_page_tok(p, bt_row, k_base + s * tma_r, cta_k_hi, toff);
              smem.tmp_pbs[s] = pb;
              smem.tmp_toffs[s] = toff;
              if (pb < 0) ok = false;
            }
            is_fast = ok ? 1u : 0u;
          }
          is_fast = __shfl_sync(0xFFFFFFFFu, is_fast, 0);

          if (is_fast != 0u) {
            if (lane == 0u) {
              smem.valid_mask[st][0] = 0xFFFFFFFFu;
              smem.valid_mask[st][1] = 0xFFFFFFFFu;
              mbar_arrive_expect_tx(&smem.mbar_kv_full[st], 2u * kStageBytes);
#pragma unroll 1
              for (uint32_t s = 0u; s < n_sub; ++s) {
                const uint32_t row_off = s * tma_r;
                const int32_t pb = smem.tmp_pbs[s];
                const int32_t toff = static_cast<int32_t>(smem.tmp_toffs[s]);
                tma_load_4d_atoms<false>(smem.kv.k[st], &k_tmap, row_off, h_kv, toff, pb, &smem.mbar_kv_full[st]);
                tma_load_4d_atoms<false>(smem.kv.v[st], &v_tmap, row_off, h_kv, toff, pb, &smem.mbar_kv_full[st]);
              }
            }
          } else {
            uint32_t dummy_t;
            const uint32_t m0 = __ballot_sync(
                0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + lane, cta_k_hi, dummy_t) >= 0);
            const uint32_t m1 = __ballot_sync(
                0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + 32u + lane, cta_k_hi, dummy_t) >= 0);
            uint32_t tx_bytes = 0u;
            if (lane == 0u) {
              smem.valid_mask[st][0] = m0;
              smem.valid_mask[st][1] = m1;
              for (uint32_t s = 0u; s < n_sub; ++s) {
                if (smem.tmp_pbs[s] >= 0) tx_bytes += sub_kv_bytes;
              }
              if (tx_bytes > 0u) {
                mbar_arrive_expect_tx(&smem.mbar_tma_tmp, tx_bytes);
                for (uint32_t s = 0u; s < n_sub; ++s) {
                  const int32_t pb = smem.tmp_pbs[s];
                  if (pb >= 0) {
                    const uint32_t row_off = s * tma_r;
                    const int32_t toff = static_cast<int32_t>(smem.tmp_toffs[s]);
                    tma_load_4d_atoms<false>(smem.kv.k[st], &k_tmap, row_off, h_kv, toff, pb, &smem.mbar_tma_tmp);
                    tma_load_4d_atoms<false>(smem.kv.v[st], &v_tmap, row_off, h_kv, toff, pb, &smem.mbar_tma_tmp);
                  }
                }
              }
            }
            tx_bytes = __shfl_sync(0xFFFFFFFFu, tx_bytes, 0);
            if (tx_bytes > 0u) {
              if (lane == 0u) mbar_wait_parity(&smem.mbar_tma_tmp, tmp_par);
              tmp_par ^= 1u;
              __syncwarp();
            }
            const uint32_t z_v = lane & (kKvVecD - 1u);
            const uint32_t z_atom = z_v / kKvRowVecs;
            const uint32_t z_vin = z_v & (kKvRowVecs - 1u);
            constexpr uint32_t z_r_step = 32u / kKvVecD;
            for (uint32_t r = lane / kKvVecD; r < kBN; r += z_r_step) {
              const uint32_t mw = (r < 32u) ? m0 : m1;
              if (((mw >> (r & 31u)) & 1u) == 0u) {
                const uint32_t swz = swizzle_vec16(r, z_vin);
                smem.kv.k[st][z_atom][r][swz] = zero4;
                smem.kv.v[st][z_atom][r][swz] = zero4;
              }
            }
            fence_proxy_async_shared();
            __syncwarp();
            if (lane == 0u) mbar_arrive_expect_tx(&smem.mbar_kv_full[st], 0u);
          }
          advance_ring_after_warmup<kKvStages>(st, free_par, c + 1u);
        }
      }
    } else {
      const KvElemT* k_head_base = p.k_cache + int64_t(h_kv) * p.k_head_stride;
      const KvElemT* v_head_base = p.v_cache + int64_t(h_kv) * p.v_head_stride;
      uint32_t st = 0u, free_par = 0u;
      for (uint32_t c = 0u; c < num_k_tiles; ++c) {
        if (c >= kKvStages) {
          if (lane == 0u) mbar_wait_parity(&smem.mbar_kv_free[st], free_par);
          __syncwarp();
        }
        prod_cpasync_kv_tile(
            smem.kv.k[st], smem.kv.v[st], smem.valid_mask[st],
            k_head_base, v_head_base, p.q,
            p.k_block_stride, p.k_tok_stride, p.v_block_stride, p.v_tok_stride,
            k_split_base + c * kBN, lane,
            [&](uint32_t tok, uint32_t& toff) {
              return resolve_page_tok(p, bt_row, tok, cta_k_hi, toff);
            });
        mbar_arrive(&smem.mbar_kv_full[st]);
        advance_ring_after_warmup<kKvStages>(st, free_par, c + 1u);
      }
    }
  }
  // =========================================================================
  // ROLE 3: WG0 (Warps 0..3, 128t) — Q Loader + Delayed-Rescale Softmax + Epilogue
  // =========================================================================
  else {
    const bool warp_active = ((warp * 32u) < m_valid);
#if LAOYAO_PAGED_GQA_KV_FP8
    if (!warp_active) {
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (uint32_t c = 0u; c < 4u; ++c) {
        smem.qp.p[0][tid][c] = zero4;
        smem.qp.p[1][tid][c] = zero4;
      }
    }
    const float q_scale = wg0_load_q_fp8_bm128(
        smem.qp.q, &smem.mbar_q_ready, p, tid, lane, b, q_tok_base, h_kv, m_start, m_valid);
#else
    wg0_load_q_sw128<kBM>(smem.qp.q, &smem.mbar_q_ready, p, tid, lane, b, q_tok_base, h_kv, m_start, m_valid);
#endif

    const uint32_t lane_hi = (warp * 32u) << 16;
    int32_t row_lo = 0, row_hi = 0;
    if (tid < m_valid) {
      const uint32_t qi = (m_start + tid) / p.gqa;
      compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(qi),
                           p.sliding_window, p.causal, row_lo, row_hi);
    }
    int32_t warp_inner_lo = (tid < m_valid) ? row_lo : 0;
    int32_t warp_inner_hi = (tid < m_valid) ? row_hi : 0x7FFFFFFF;
    warp_reduce_inner_bounds(warp_inner_lo, warp_inner_hi);

    const float base_sc_log2 = load_eff_sm_scale_log2(p);
#if LAOYAO_PAGED_GQA_KV_FP8
    const float sc_log2 = base_sc_log2 * q_scale;
#else
    const float sc_log2 = base_sc_log2;
#endif
    const float2 sc2 = make_float2(sc_log2, sc_log2);
    const bool pos_scale = (base_sc_log2 > 0.0f);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    uint32_t kv_st = 0u;
    if (warp_active) {
      for (uint32_t c = 0u; c < num_k_tiles; ++c) {
        const uint32_t sp = c & 1u;
        const uint32_t sp_par = (c >> 1) & 1u;
        const int32_t k_base = static_cast<int32_t>(k_split_base + c * kBN);

        mbar_wait_parity(&smem.mbar_qk_done[sp], sp_par);
        tcgen05_fence_after_thread_sync();

        const uint32_t vm0 = smem.valid_mask[kv_st][0];
        const uint32_t vm1 = smem.valid_mask[kv_st][1];
        const uint32_t s_tmem = tmem_base + lane_hi + (sp == 0u ? kTmemS0 : kTmemS1);
#if !LAOYAO_PAGED_GQA_KV_FP8
        const uint32_t p_tmem = tmem_base + lane_hi + (sp == 0u ? kTmemP0 : kTmemP1);
#endif

        uint32_t s_buf[64];
        tcgen05_ld_32x32b_x64(s_tmem, s_buf);
        tcgen05_wait_ld();
        tcgen05_fence_before_thread_sync();
        __syncwarp();
        if (lane == 0u) mbar_arrive(&smem.mbar_s_free[sp]);

        const bool unscaled =
            pos_scale && (k_base >= warp_inner_lo) && (k_base + 64 <= warp_inner_hi) &&
            ((vm0 & vm1) == 0xFFFFFFFFu);
        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if (unscaled) {
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            tm0 = fmaxf(tm0, __uint_as_float(s_buf[j + 0u]));
            tm1 = fmaxf(tm1, __uint_as_float(s_buf[j + 1u]));
            tm2 = fmaxf(tm2, __uint_as_float(s_buf[j + 2u]));
            tm3 = fmaxf(tm3, __uint_as_float(s_buf[j + 3u]));
          }
        } else {
          uint32_t cm0 = vm0, cm1 = vm1;
          apply_interval_mask_64(cm0, cm1, row_lo - k_base, row_hi - k_base);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const uint32_t mw = (j < 32u) ? cm0 : cm1;
            const uint32_t sh = j & 31u;
            const float v0 = ((mw >> (sh + 0u)) & 1u) ? (__uint_as_float(s_buf[j + 0u]) * sc_log2) : -INFINITY;
            const float v1 = ((mw >> (sh + 1u)) & 1u) ? (__uint_as_float(s_buf[j + 1u]) * sc_log2) : -INFINITY;
            const float v2 = ((mw >> (sh + 2u)) & 1u) ? (__uint_as_float(s_buf[j + 2u]) * sc_log2) : -INFINITY;
            const float v3 = ((mw >> (sh + 3u)) & 1u) ? (__uint_as_float(s_buf[j + 3u]) * sc_log2) : -INFINITY;
            s_buf[j + 0u] = __float_as_uint(v0);
            s_buf[j + 1u] = __float_as_uint(v1);
            s_buf[j + 2u] = __float_as_uint(v2);
            s_buf[j + 3u] = __float_as_uint(v3);
            tm0 = fmaxf(tm0, v0);
            tm1 = fmaxf(tm1, v1);
            tm2 = fmaxf(tm2, v2);
            tm3 = fmaxf(tm3, v3);
          }
        }
        float tile_m = fmaxf(fmaxf(tm0, tm1), fmaxf(tm2, tm3));
        if (unscaled) tile_m *= sc_log2;

        float m_new, alpha;
        const bool do_rescale = update_running_max_delayed(tile_m, m_run, m_new, alpha);

#if LAOYAO_PAGED_GQA_KV_FP8
        uint4 p_u4[4];
        if (tile_m > -INFINITY) {
          const float2 eff_sc2 = unscaled ? sc2 : make_float2(1.0f, 1.0f);
          const float2 neg_m2 = make_float2(kPShiftLog2 - m_new, kPShiftLog2 - m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
            uint32_t w[4];
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j = c4 * 16u + q4 * 4u;
              const float2 d01 = fma_f32x2(
                  make_float2(__uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u])), eff_sc2, neg_m2);
              const float2 d23 = fma_f32x2(
                  make_float2(__uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u])), eff_sc2, neg_m2);
              const float p0 = exp2_fast(d01.x);
              const float p1 = exp2_fast(d01.y);
              const float p2 = exp2_fast(d23.x);
              const float p3 = exp2_fast(d23.y);
              l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
              l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
              w[q4] = pack_e4m3x4(p0, p1, p2, p3);
            }
            p_u4[c4] = make_uint4(w[0], w[1], w[2], w[3]);
          }
          const float2 l_tot = add_f32x2(l_acc0, l_acc1);
          l_run = l_run * alpha + (l_tot.x + l_tot.y);
          m_run = m_new;
        } else {
          const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (uint32_t c4 = 0u; c4 < 4u; ++c4) p_u4[c4] = zero4;
        }

        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_pv_done[sp], ((c - 2u) >> 1) & 1u);
        }
        const uint32_t swz_r = (tid >> 1) & 3u;
#pragma unroll
        for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
          smem.qp.p[sp][tid][c4 ^ swz_r] = p_u4[c4];
        }
        fence_proxy_async_shared();
#else
        if (tile_m > -INFINITY) {
          const float2 eff_sc2 = unscaled ? sc2 : make_float2(1.0f, 1.0f);
          const float2 neg_m2 = make_float2(-m_new, -m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 d01 = fma_f32x2(
                make_float2(__uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u])), eff_sc2, neg_m2);
            const float2 d23 = fma_f32x2(
                make_float2(__uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u])), eff_sc2, neg_m2);
            const float p0 = exp2_fast(d01.x);
            const float p1 = exp2_fast(d01.y);
            const float p2 = exp2_fast(d23.x);
            const float p3 = exp2_fast(d23.y);
            l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
            l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
            s_buf[(j >> 1) + 0u] = pack_bf16x2(p0, p1);
            s_buf[(j >> 1) + 1u] = pack_bf16x2(p2, p3);
          }
          const float2 l_tot = add_f32x2(l_acc0, l_acc1);
          l_run = l_run * alpha + (l_tot.x + l_tot.y);
          m_run = m_new;
        } else {
#pragma unroll
          for (uint32_t k = 0u; k < 32u; ++k) s_buf[k] = 0u;
        }

        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_pv_done[sp], ((c - 2u) >> 1) & 1u);
          tcgen05_fence_after_thread_sync();
        }
        tcgen05_st_32x32b_x32(p_tmem, s_buf);
#endif

        if (c > 0u && __any_sync(0xFFFFFFFFu, do_rescale)) {
          mbar_wait_parity(&smem.mbar_pv_done[(c - 1u) & 1u], ((c - 1u) >> 1) & 1u);
          tcgen05_fence_after_thread_sync();
          const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
            uint32_t o_buf[64];
            tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
            tcgen05_wait_ld();
#pragma unroll
            for (uint32_t k = 0u; k < 64u; k += 2u) {
              const float2 r = mul_f32x2(
                  make_float2(__uint_as_float(o_buf[k]), __uint_as_float(o_buf[k + 1u])), a2);
              o_buf[k] = __float_as_uint(r.x);
              o_buf[k + 1u] = __float_as_uint(r.y);
            }
            tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          }
#if LAOYAO_PAGED_GQA_KV_FP8
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
#endif
        }
#if !LAOYAO_PAGED_GQA_KV_FP8
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
#endif
        __syncwarp();
        if (lane == 0u) mbar_arrive(&smem.mbar_p_ready[sp]);

        if (++kv_st == kKvStages) kv_st = 0u;
      }
    }

    const uint32_t last = num_k_tiles - 1u;
    mbar_wait_parity(&smem.mbar_pv_done[last & 1u], (last >> 1) & 1u);
    tcgen05_fence_after_thread_sync();

    const bool valid_out = (tid < m_valid) && (l_run > 0.0f) && (m_run > -INFINITY);
    const float inv_l = valid_out ? (load_v_scale(p) / l_run) : 0.0f;
    const float lse_e = valid_out ? ((m_run + log2f(l_run) - kPShiftLog2) * kLn2) : -INFINITY;
    const float2 inv_l2 = make_float2(inv_l, inv_l);

    if (p.num_splits == 1u) {
      if (warp_active) {
#pragma unroll
        for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
          uint32_t o_buf[64];
          tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t j = v * 8u;
            const float2 f0 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f1 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f2 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 4u]), __uint_as_float(o_buf[j + 5u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f3 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 6u]), __uint_as_float(o_buf[j + 7u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            smem.epi_bf16[sub][tid][v ^ (tid & 7u)] = make_uint4(
                pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y),
                pack_bf16x2(f2.x, f2.y), pack_bf16x2(f3.x, f3.y));
          }
        }
      }
      bar_sync(2u, 128u);

      wg0_store_out_sw128<kBM>(smem.epi_bf16, p, tid, b, q_tok_base, h_kv, m_start, m_valid);
      if (p.out_lse != nullptr && tid < m_valid) {
        uint32_t qi, h_q;
        decode_m_row(m_start, tid, h_kv, p.gqa, qi, h_q);
        *get_lse_ptr(p, b, q_tok_base, qi, h_q) = lse_e;
      }
    } else {
      uint4* stage_f4 = &smem.epi_f4[0];
      if (warp_active) {
#pragma unroll
        for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
          uint32_t o_buf[64];
          tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t v = 0u; v < 16u; ++v) {
            const uint32_t j = v * 4u;
            const float2 f0 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f1 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const uint32_t fv = sub * 16u + v;
            stage_f4[tid * kVecF4 + (fv ^ (tid & 7u))] = make_uint4(
                __float_as_uint(f0.x), __float_as_uint(f0.y),
                __float_as_uint(f1.x), __float_as_uint(f1.y));
          }
        }
      }
      bar_sync(2u, 128u);

      const uint32_t total_f4 = m_valid * kVecF4;
      for (uint32_t idx = tid; idx < total_f4; idx += 128u) {
        const uint32_t r = idx / kVecF4;
        const uint32_t fv = idx - r * kVecF4;
        uint32_t qi, h_q;
        decode_m_row(m_start, r, h_kv, p.gqa, qi, h_q);
        const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
        float* po = p.partial_o +
                    (row_id * int64_t(p.num_splits) + int64_t(split_id)) * int64_t(kHeadDim) +
                    fv * 4u;
        *reinterpret_cast<uint4*>(po) = stage_f4[r * kVecF4 + (fv ^ (r & 7u))];
      }
      if (tid < m_valid) {
        uint32_t qi, h_q;
        decode_m_row(m_start, tid, h_kv, p.gqa, qi, h_q);
        const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
        p.partial_lse[row_id * int64_t(p.num_splits) + int64_t(split_id)] = lse_e;
      }
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kTmemCols);
    if (use_pdl && lane == 0u) pdl_launch_dependents();
  }
#else
  (void)k_tmap;
  (void)v_tmap;
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1B: SM103 `tcgen05` M=64 (`16x256b`/`16x128b`) Zero-Bubble Persistent
//            6-Warp Warp-Specialized Kernel
//   - D=64  : 128 TMEM cols, 49 KiB SMEM (2K + 3V, in-place TMEM P) -> 4 CTAs/SM (592 CTAs/wave!)
//   - D=128 : 256 TMEM cols, 105 KiB SMEM (2K + 3V + 8 KiB SMEM P)  -> 2 CTAs/SM (296 CTAs/wave!)
//   - Zero-bubble persistent scheduling across multi-wave uniform decode (`num_m_tiles==1, splits==1`):
//       * Warp 4 (TMA Producer): continuously prefetches K/V of next `(b, h_kv)` item into free
//         ring slots with `L2::evict_first` streaming cache hints while WG0 & Warp 5 finish the
//         current item's tail & epilogue (ZERO `__syncthreads()` between work items!).
//       * Warp 5 (MMA Issuer, 1 elected lane): `tcgen05.mma` M=64 QK + PV with independent K/V free.
//       * WG0 (Warps 0..3, 128t): `16x256b.x8` load, fused `fma_f32x2` 32-`ex2` softmax (active warps
//         only!), and SW128 `smem.q`-reused epilogue (leaving `smem.k`/`smem.v` untouched for Warp 4!).
// ---------------------------------------------------------------------------

struct alignas(1024) PagedGqaBm64Smem {
  union {
    alignas(1024) uint4 q[kKvAtoms][kBM64][kKvRowVecs];      // FP8: 4/8 KiB; BF16: 8/16 KiB
    alignas(1024) uint4 epi[kAtoms][kBM64][8];               // 8 KiB (D=64) / 16 KiB (D=128) epilogue
  };
  alignas(1024) uint4 p[kBm64PBufs][kBm64PinSmemRows][kBm64PRowVecs];  // FP8 D=64: 2x4 KiB SW64; FP8 D=128: 4 KiB SW64; BF16: 128B/8 KiB
  alignas(1024) uint4 k[kBm64KStages][kKvAtoms][kBN][kKvRowVecs];
  alignas(1024) uint4 v[kBm64VStages][kKvAtoms][kBN][kKvRowVecs];
#if LAOYAO_PAGED_GQA_KV_FP8
  alignas(16) float q_row_scale[kBM64];                      // 256 B (dynamic per-row Q scale)
#endif
  alignas(16) int32_t tmp_pbs[8];                            // 32 B scratch (cold path only)
  alignas(16) uint32_t tmp_toffs[8];                         // 32 B scratch (cold path only)
  alignas(16) uint32_t valid_mask[8][2];                     // 64 B (indexed by global_tile & 7u)
  alignas(16) VarlenTileMeta var_meta;                       // 16 B (kVarlen only; avoids live regs across loop)
  alignas(8) uint64_t mbar_q_ready;                          //  8 B
  alignas(8) uint64_t mbar_k_full[kBm64KStages];             // 16..40 B
  alignas(8) uint64_t mbar_k_free[kBm64KStages];             // 16..40 B
  alignas(8) uint64_t mbar_v_full[kBm64VStages];             // 24..40 B
  alignas(8) uint64_t mbar_v_free[kBm64VStages];             // 24..40 B
  alignas(8) uint64_t mbar_tma_tmp;                          //  8 B
  alignas(8) uint64_t mbar_qk_done;                          //  8 B
  alignas(8) uint64_t mbar_s_free;                           //  8 B
  alignas(8) uint64_t mbar_p_ready[kBm64PBufs];              // 8..16 B
  alignas(8) uint64_t mbar_pv_done[kBm64PBufs];              // 8..16 B
  uint32_t tmem_addr;                                        //  4 B
  uint32_t var_h_kv;                                         //  4 B (kVarlen only)
};
static_assert(sizeof(PagedGqaBm64Smem) <= (kBm64MinBlocksPerSm == 4u ? 56u : 113u) * 1024u,
              "PagedGqaBm64Smem exceeds per-CTA SMEM budget for target occupancy");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Cold helper: 32-lane warp-parallel handler for non-direct TMA (`tma_r < page_size`),
// boundary/partial tiles (`k_base + kBN > cta_k_hi`), or negative block_table entries.
// Kept `__noinline__` so the hot persistent TMA loop stays tiny in L0/L1 I-cache.
__device__ __noinline__ uint32_t bm64_prod_tma_slow_tile(
    PagedGqaBm64Smem* smem,
    const CUtensorMap* k_tmap,
    const CUtensorMap* v_tmap,
    PageSpec ps,
    uint32_t h_kv,
    uint32_t k_base,
    uint32_t cta_k_hi,
    uint32_t tma_r,
    uint64_t l2_policy,
    uint32_t lane,
    uint32_t prod_total,
    uint32_t k_st,
    uint32_t k_free_par,
    uint32_t v_st,
    uint32_t v_free_par,
    uint32_t tmp_par) {
  const uint32_t n_sub = kBN / tma_r;
  const uint32_t sub_bytes = kKvAtoms * kKvRowBytes * tma_r;
  const uint32_t vm_slot = prod_total & 7u;
  auto resolve_tok = [&](uint32_t tok, uint32_t& toff) -> int32_t {
    return resolve_page_tok_spec<false>(ps, tok, cta_k_hi, toff);
  };

  uint32_t ok_u = 0u;
  if (lane == 0u) {
    bool ok = (k_base + kBN <= cta_k_hi);
#pragma unroll 1
    for (uint32_t s = 0u; s < n_sub; ++s) {
      uint32_t toff = 0u;
      const int32_t pb = resolve_tok(k_base + s * tma_r, toff);
      smem->tmp_pbs[s] = pb;
      smem->tmp_toffs[s] = toff;
      if (pb < 0) ok = false;
    }
    ok_u = ok ? 1u : 0u;
  }
  ok_u = __shfl_sync(0xFFFFFFFFu, ok_u, 0);

  if (ok_u != 0u) {
    if (lane == 0u) {
      auto issue_full_plane = [&](uint4 (&plane)[kKvAtoms][kBN][kKvRowVecs], const CUtensorMap* tmap,
                                  uint64_t* mbar_free, uint64_t* mbar_full,
                                  uint32_t stages, uint32_t free_par) {
        if (prod_total >= stages) mbar_wait_parity(mbar_free, free_par);
        mbar_arrive_expect_tx(mbar_full, kStageBytes);
#pragma unroll 1
        for (uint32_t s = 0u; s < n_sub; ++s) {
          tma_load_4d_atoms<true>(plane, tmap, s * tma_r, h_kv,
                                  static_cast<int32_t>(smem->tmp_toffs[s]), smem->tmp_pbs[s],
                                  mbar_full, l2_policy);
        }
      };
      smem->valid_mask[vm_slot][0] = 0xFFFFFFFFu;
      smem->valid_mask[vm_slot][1] = 0xFFFFFFFFu;
      issue_full_plane(smem->k[k_st], k_tmap, &smem->mbar_k_free[k_st], &smem->mbar_k_full[k_st],
                       kBm64KStages, k_free_par);
      issue_full_plane(smem->v[v_st], v_tmap, &smem->mbar_v_free[v_st], &smem->mbar_v_full[v_st],
                       kBm64VStages, v_free_par);
    }
    __syncwarp();
    return tmp_par;
  }

  // Partial / boundary / negative-pb tile:
  // When every valid sub-chunk (pb >= 0) lies fully inside [0, cta_k_hi), TMA-written rows and
  // zeroed rows are strictly disjoint, so we zero invalid sub-chunks first and launch K/V TMA
  // asynchronously directly onto mbar_k_full / mbar_v_full with ZERO mbar_tma_tmp HBM stall!
  uint32_t dummy_t;
  const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_tok(k_base + lane, dummy_t) >= 0);
  const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_tok(k_base + 32u + lane, dummy_t) >= 0);

  uint32_t tx_bytes = 0u;
  uint32_t disjoint_u = 1u;
  if (lane == 0u) {
    smem->valid_mask[vm_slot][0] = m0;
    smem->valid_mask[vm_slot][1] = m1;
    if (prod_total >= kBm64KStages) mbar_wait_parity(&smem->mbar_k_free[k_st], k_free_par);
    if (prod_total >= kBm64VStages) mbar_wait_parity(&smem->mbar_v_free[v_st], v_free_par);
    for (uint32_t s = 0u; s < n_sub; ++s) {
      if (smem->tmp_pbs[s] >= 0) {
        tx_bytes += sub_bytes;
        if (k_base + (s + 1u) * tma_r > cta_k_hi) disjoint_u = 0u;
      }
    }
  }
  tx_bytes = __shfl_sync(0xFFFFFFFFu, tx_bytes, 0);
  disjoint_u = __shfl_sync(0xFFFFFFFFu, disjoint_u, 0);

  auto zero_invalid_rows = [&]() {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t z_v = lane & (kKvVecD - 1u);
    const uint32_t z_atom = z_v / kKvRowVecs;
    const uint32_t z_vin = z_v & (kKvRowVecs - 1u);
    constexpr uint32_t z_r_step = 32u / kKvVecD;
    for (uint32_t r = lane / kKvVecD; r < kBN; r += z_r_step) {
      const uint32_t mw = (r < 32u) ? m0 : m1;
      if (((mw >> (r & 31u)) & 1u) == 0u) {
        const uint32_t swz = swizzle_vec16(r, z_vin);
        smem->k[k_st][z_atom][r][swz] = zero4;
        smem->v[v_st][z_atom][r][swz] = zero4;
      }
    }
    fence_proxy_async_shared();
    __syncwarp();
  };

  if (disjoint_u != 0u || tx_bytes == 0u) {
    zero_invalid_rows();
    if (lane == 0u) {
      mbar_arrive_expect_tx(&smem->mbar_k_full[k_st], tx_bytes);
      mbar_arrive_expect_tx(&smem->mbar_v_full[v_st], tx_bytes);
      if (tx_bytes > 0u) {
        for (uint32_t s = 0u; s < n_sub; ++s) {
          const int32_t pb = smem->tmp_pbs[s];
          if (pb >= 0) {
            const uint32_t row_off = s * tma_r;
            const int32_t toff = static_cast<int32_t>(smem->tmp_toffs[s]);
            tma_load_4d_atoms<true>(smem->k[k_st], k_tmap, row_off, h_kv, toff, pb,
                                    &smem->mbar_k_full[k_st], l2_policy);
            tma_load_4d_atoms<true>(smem->v[v_st], v_tmap, row_off, h_kv, toff, pb,
                                    &smem->mbar_v_full[v_st], l2_policy);
          }
        }
      }
    }
    return tmp_par;
  }

  // Non-disjoint partial sub-chunk (cta_k_hi ends mid-sub-chunk): load first, then zero NaN tail.
  if (lane == 0u) {
    mbar_arrive_expect_tx(&smem->mbar_tma_tmp, 2u * tx_bytes);
    for (uint32_t s = 0u; s < n_sub; ++s) {
      const int32_t pb = smem->tmp_pbs[s];
      if (pb >= 0) {
        const uint32_t row_off = s * tma_r;
        const int32_t toff = static_cast<int32_t>(smem->tmp_toffs[s]);
        tma_load_4d_atoms<true>(smem->k[k_st], k_tmap, row_off, h_kv, toff, pb,
                                &smem->mbar_tma_tmp, l2_policy);
        tma_load_4d_atoms<true>(smem->v[v_st], v_tmap, row_off, h_kv, toff, pb,
                                &smem->mbar_tma_tmp, l2_policy);
      }
    }
    mbar_wait_parity(&smem->mbar_tma_tmp, tmp_par);
  }
  tmp_par ^= 1u;
  __syncwarp();

  zero_invalid_rows();
  if (lane == 0u) {
    mbar_arrive_expect_tx(&smem->mbar_k_full[k_st], 0u);
    mbar_arrive_expect_tx(&smem->mbar_v_full[v_st], 0u);
  }
  return tmp_par;
}

// Cold helper: 32-lane cp.async SW128 tile loader for non-multiple-of-8 `page_size >= 1`.
__device__ __noinline__ void bm64_prod_cpasync_tile(
    PagedGqaBm64Smem* smem,
    const KvElemT* k_head_base,
    const KvElemT* v_head_base,
    const __nv_bfloat16* q_dummy,
    PageSpec ps,
    int64_t k_block_stride,
    int64_t k_tok_stride,
    int64_t v_block_stride,
    int64_t v_tok_stride,
    uint32_t k_base,
    uint32_t cta_k_hi,
    uint32_t lane,
    uint32_t prod_total,
    uint32_t k_st,
    uint32_t k_free_par,
    uint32_t v_st,
    uint32_t v_free_par) {
  if (prod_total >= kBm64KStages) {
    if (lane == 0u) mbar_wait_parity(&smem->mbar_k_free[k_st], k_free_par);
    __syncwarp();
  }
  if (prod_total >= kBm64VStages) {
    if (lane == 0u) mbar_wait_parity(&smem->mbar_v_free[v_st], v_free_par);
    __syncwarp();
  }
  prod_cpasync_kv_tile(
      smem->k[k_st], smem->v[v_st], smem->valid_mask[prod_total & 7u],
      k_head_base, v_head_base, q_dummy,
      k_block_stride, k_tok_stride, v_block_stride, v_tok_stride,
      k_base, lane,
      [&](uint32_t tok, uint32_t& toff) { return resolve_page_tok_spec<false>(ps, tok, cta_k_hi, toff); });
  mbar_arrive(&smem->mbar_k_full[k_st]);
  mbar_arrive(&smem->mbar_v_full[v_st]);
}

// Direct register-to-global FP32 split-KV epilogue (zero SMEM bounce, zero bar_sync, 32B-sector coalesced STG.64).
__device__ __noinline__ void bm64_wg0_split_epilogue(
    float* partial_o,
    float* partial_lse,
    uint32_t tmem_base,
    uint32_t tid,
    uint32_t m_start_0,
    uint32_t m_valid,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t gqa,
    uint32_t H_q,
    uint32_t num_splits,
    uint32_t split_id,
    float m_run_lo,
    float l_run_lo,
    float m_run_hi,
    float l_run_hi,
    float v_sc) {
  const uint32_t warp = tid >> 5;
  if ((warp * 16u) >= m_valid) return;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_hi = (warp * 32u) << 16;
  const uint32_t r_lo = warp * 16u + (lane >> 2);
  const uint32_t r_hi = r_lo + 8u;
  const bool in_lo = (r_lo < m_valid);
  const bool in_hi = (r_hi < m_valid);
  const bool valid_lo = in_lo && (l_run_lo > 0.0f) && (m_run_lo > -INFINITY);
  const bool valid_hi = in_hi && (l_run_hi > 0.0f) && (m_run_hi > -INFINITY);
  const float inv_l_lo = valid_lo ? (v_sc / l_run_lo) : 0.0f;
  const float inv_l_hi = valid_hi ? (v_sc / l_run_hi) : 0.0f;
  const float2 inv_l2_lo = make_float2(inv_l_lo, inv_l_lo);
  const float2 inv_l2_hi = make_float2(inv_l_hi, inv_l_hi);
  const uint32_t col_in8 = (lane & 3u) * 2u;

  int64_t slot_lo = 0, slot_hi = 0;
  float* po_lo = nullptr;
  float* po_hi = nullptr;
  if (in_lo) {
    uint32_t qi, h_q;
    decode_m_row(m_start_0, r_lo, h_kv, gqa, qi, h_q);
    slot_lo = (int64_t(q_tok_base + qi) * int64_t(H_q) + int64_t(h_q)) * int64_t(num_splits) +
              int64_t(split_id);
    po_lo = partial_o + slot_lo * int64_t(kHeadDim) + col_in8;
  }
  if (in_hi) {
    uint32_t qi, h_q;
    decode_m_row(m_start_0, r_hi, h_kv, gqa, qi, h_q);
    slot_hi = (int64_t(q_tok_base + qi) * int64_t(H_q) + int64_t(h_q)) * int64_t(num_splits) +
              int64_t(split_id);
    po_hi = partial_o + slot_hi * int64_t(kHeadDim) + col_in8;
  }

#pragma unroll
  for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
    uint32_t o_buf[32];
    tcgen05_ld_16x256b_x8(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
    tcgen05_wait_ld();
    const uint32_t sub_off = sub * 64u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t off = sub_off + j * 8u;
      if (in_lo) {
        *reinterpret_cast<float2*>(po_lo + off) =
            valid_lo
                ? mul_f32x2(make_float2(__uint_as_float(o_buf[4u * j + 0u]), __uint_as_float(o_buf[4u * j + 1u])), inv_l2_lo)
                : make_float2(0.0f, 0.0f);
      }
      if (in_hi) {
        *reinterpret_cast<float2*>(po_hi + off) =
            valid_hi
                ? mul_f32x2(make_float2(__uint_as_float(o_buf[4u * j + 2u]), __uint_as_float(o_buf[4u * j + 3u])), inv_l2_hi)
                : make_float2(0.0f, 0.0f);
      }
    }
  }

  if ((lane & 3u) == 0u) {
    if (in_lo) {
      partial_lse[slot_lo] =
          valid_lo ? ((m_run_lo + log2f(l_run_lo) - kPShiftLog2) * kLn2) : -INFINITY;
    }
    if (in_hi) {
      partial_lse[slot_hi] =
          valid_hi ? ((m_run_hi + log2f(l_run_hi) - kPShiftLog2) * kLn2) : -INFINITY;
    }
  }
}

__device__ __forceinline__ void bm64_rescale_o(
    uint32_t o_tmem_base, float alpha_lo, float alpha_hi) {
  const float2 a2_lo = make_float2(alpha_lo, alpha_lo);
  const float2 a2_hi = make_float2(alpha_hi, alpha_hi);
#pragma unroll 1
  for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
    uint32_t o_buf[32];
    const uint32_t o_addr = o_tmem_base + sub * 64u;
    tcgen05_ld_16x256b_x8(o_addr, o_buf);
    tcgen05_wait_ld();
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const float2 rlo = mul_f32x2(
          make_float2(__uint_as_float(o_buf[4u * j + 0u]), __uint_as_float(o_buf[4u * j + 1u])), a2_lo);
      const float2 rhi = mul_f32x2(
          make_float2(__uint_as_float(o_buf[4u * j + 2u]), __uint_as_float(o_buf[4u * j + 3u])), a2_hi);
      o_buf[4u * j + 0u] = __float_as_uint(rlo.x);
      o_buf[4u * j + 1u] = __float_as_uint(rlo.y);
      o_buf[4u * j + 2u] = __float_as_uint(rhi.x);
      o_buf[4u * j + 3u] = __float_as_uint(rhi.y);
    }
    tcgen05_st_16x256b_x8(o_addr, o_buf);
  }
}
#endif

template <bool kVarlen>
__global__ __launch_bounds__(kNumThreads, kBm64MinBlocksPerSm)
void paged_gqa_bm64_kernel(
    __grid_constant__ const CUtensorMap k_tmap,
    __grid_constant__ const CUtensorMap v_tmap,
    PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<PagedGqaBm64Smem*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const bool flat_splits = (!kVarlen && p.num_m_tiles == 1u);
  const uint32_t total_flat_x = p.total_flat_x;
  const uint32_t total_work = flat_splits ? p.total_work : total_flat_x;
  const bool use_pdl = kVarlen || (p.num_splits > 1u);

  if (use_pdl) pdl_wait();

  if (blockIdx.x >= total_work) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  uint32_t m_start_u = 0u;
  uint32_t m_valid_u = 0u;
  if constexpr (kVarlen) {
    const uint32_t tile_pos = blockIdx.x / p.H_kv;
    const uint32_t tot_tiles = p.varlen_hdr->total_tiles;
    if (tile_pos >= tot_tiles) {
      if (use_pdl) pdl_launch_dependents();
      return;
    }
    if (tid == 0u) {
      const uint32_t tile_idx = (p.causal != 0u) ? (tot_tiles - 1u - tile_pos) : tile_pos;
      smem.var_meta = p.varlen_tiles[tile_idx];
      smem.var_h_kv = blockIdx.x - tile_pos * p.H_kv;
    }
  } else {
    if (p.num_m_tiles > 1u) {
      const uint32_t tile_pos = blockIdx.x / p.H_kv;
      const uint32_t b0 = tile_pos / p.num_m_tiles;
      m_start_u = (tile_pos - b0 * p.num_m_tiles) * kBM64;
    }
    m_valid_u = min_u32(kBM64, p.Q * p.gqa - m_start_u);
  }

  // Allocate TMEM once per persistent CTA and initialize mbarriers once
  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kBm64TmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    const uint32_t mv =
        kVarlen ? min_u32(kBM64, smem.var_meta.q_len * p.gqa - smem.var_meta.m_start) : m_valid_u;
    const uint32_t num_active_warps = min_u32(4u, div_ceil_u32(mv, 16u));
    mbar_init(&smem.mbar_q_ready, 4u);
#pragma unroll
    for (uint32_t s = 0u; s < kBm64KStages; ++s) {
      mbar_init(&smem.mbar_k_full[s], (p.tma_rows > 0u) ? 1u : 32u);
      mbar_init(&smem.mbar_k_free[s], 1u);
    }
#pragma unroll
    for (uint32_t s = 0u; s < kBm64VStages; ++s) {
      mbar_init(&smem.mbar_v_full[s], (p.tma_rows > 0u) ? 1u : 32u);
      mbar_init(&smem.mbar_v_free[s], 1u);
    }
    mbar_init(&smem.mbar_tma_tmp, 1u);
    mbar_init(&smem.mbar_qk_done, 1u);
    if constexpr (kBm64PinSmem) {
      mbar_init(&smem.mbar_s_free, num_active_warps);
    }
#pragma unroll
    for (uint32_t pb = 0u; pb < kBm64PBufs; ++pb) {
      mbar_init(&smem.mbar_p_ready[pb], num_active_warps);
      mbar_init(&smem.mbar_pv_done[pb], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t grid_stride = gridDim.x;
  const uint32_t q_len_0 = kVarlen ? smem.var_meta.q_len : p.Q;
  const uint32_t m_start_0 = kVarlen ? smem.var_meta.m_start : m_start_u;
  const uint32_t m_valid = min_u32(kBM64, q_len_0 * p.gqa - m_start_0);
  const uint32_t q_first = m_start_0 / p.gqa;
  const uint32_t q_last = (m_start_0 + m_valid - 1u) / p.gqa;

  auto resolve_item = [&](uint32_t work_id,
                          uint32_t& b,
                          uint32_t& q_tok_base,
                          uint32_t& h_kv,
                          uint32_t& split_id,
                          int32_t& kv_len,
                          uint32_t& cta_k_lo,
                          uint32_t& cta_k_hi,
                          uint32_t& split_tile_start,
                          uint32_t& num_k_tiles) -> bool {
    if constexpr (kVarlen) {
      b = smem.var_meta.req_idx;
      q_tok_base = smem.var_meta.q_tok_base;
      h_kv = smem.var_h_kv;
      split_id = blockIdx.z;
    } else {
      uint32_t flat_x = work_id;
      if (flat_splits && p.num_splits > 1u) {
        split_id = work_id / total_flat_x;
        flat_x = work_id - split_id * total_flat_x;
      } else {
        split_id = blockIdx.z;
      }
      const uint32_t tile_pos = flat_x / p.H_kv;
      h_kv = flat_x - tile_pos * p.H_kv;
      b = (p.num_m_tiles == 1u) ? tile_pos : (tile_pos / p.num_m_tiles);
      q_tok_base = b * p.Q;
    }
    return compute_cta_split_k_range(p, b, q_len_0, q_first, q_last, split_id,
                                     kv_len, cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles);
  };

  // =========================================================================
  // ROLE 1: Warp 5 (1 elected lane) — Persistent M=64 tcgen05 QK + PV Issuer
  // =========================================================================
  if (warp == kMmaWarp) {
    if (elect_one_lane()) {
      const uint32_t q_base = to_shared(&smem.q[0][0][0]);
      const uint32_t k0_base = to_shared(&smem.k[0][0][0][0]);
      const uint32_t v0_base = to_shared(&smem.v[0][0][0][0]);
      const uint32_t p0_base = kBm64PinSmem ? to_shared(&smem.p[0][0][0]) : 0u;

      auto issue_qk = [&](uint32_t st) {
        tcgen05_issue_qk<kBM64>(tmem_base + kBm64TmemS, q_base, k0_base + st * kStageBytes);
        tcgen05_commit_arrive(&smem.mbar_qk_done);
        tcgen05_commit_arrive(&smem.mbar_k_free[st]);
      };

      auto issue_pv = [&](uint32_t st, uint32_t sp, bool accum_o) {
        const uint32_t vb = v0_base + st * kStageBytes;
        if constexpr (kBm64PinSmem) {
          const uint32_t pb = kBm64DoubleP ? (p0_base + sp * (kBM64 * kBN)) : p0_base;
          tcgen05_issue_pv_ss<kBM64>(tmem_base + kTmemO, pb, vb, accum_o);
        } else {
          tcgen05_issue_pv_ts<kBM64>(tmem_base + kTmemO, tmem_base + kBm64TmemS, vb, accum_o);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done[kBm64DoubleP ? sp : 0u]);
        tcgen05_commit_arrive(&smem.mbar_v_free[st]);
      };

      uint32_t q_par = 0u;
      uint32_t k_st = 0u, k_par = 0u;
      uint32_t v_st = 0u, v_par = 0u;
      uint32_t s_free_par = 0u, pv_g = 0u;
      bool has_prev = false;

      for (uint32_t work_id = blockIdx.x; work_id < total_work;
           work_id = kVarlen ? total_work : (work_id + grid_stride)) {
        uint32_t b, q_tok_base, h_kv, split_id, cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles;
        int32_t kv_len;
        if (!resolve_item(work_id, b, q_tok_base, h_kv, split_id, kv_len,
                          cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles)) {
          continue;
        }

        mbar_wait_parity(&smem.mbar_q_ready, q_par);
        q_par ^= 1u;

        if constexpr (kBm64PinSmem) {
          mbar_wait_parity(&smem.mbar_k_full[k_st], k_par);
          if (has_prev) {
            mbar_wait_parity(&smem.mbar_s_free, s_free_par);
            s_free_par ^= 1u;
          }
          has_prev = true;
          tcgen05_fence_after_thread_sync();
          issue_qk(k_st);
          advance_ring<kBm64KStages>(k_st, k_par);

          for (uint32_t c = 1u; c < num_k_tiles; ++c) {
            mbar_wait_parity(&smem.mbar_k_full[k_st], k_par);
            mbar_wait_parity(&smem.mbar_s_free, s_free_par);
            s_free_par ^= 1u;
            tcgen05_fence_after_thread_sync();
            issue_qk(k_st);
            advance_ring<kBm64KStages>(k_st, k_par);

            const uint32_t pv_sp = kBm64DoubleP ? (pv_g & 1u) : 0u;
            const uint32_t pv_par = kBm64DoubleP ? ((pv_g >> 1) & 1u) : (pv_g & 1u);
            mbar_wait_parity(&smem.mbar_p_ready[pv_sp], pv_par);
            mbar_wait_parity(&smem.mbar_v_full[v_st], v_par);
            tcgen05_fence_after_thread_sync();
            issue_pv(v_st, pv_sp, c > 1u);
            advance_ring<kBm64VStages>(v_st, v_par);
            ++pv_g;
          }

          const uint32_t pv_sp = kBm64DoubleP ? (pv_g & 1u) : 0u;
          const uint32_t pv_par = kBm64DoubleP ? ((pv_g >> 1) & 1u) : (pv_g & 1u);
          mbar_wait_parity(&smem.mbar_p_ready[pv_sp], pv_par);
          mbar_wait_parity(&smem.mbar_v_full[v_st], v_par);
          tcgen05_fence_after_thread_sync();
          issue_pv(v_st, pv_sp, num_k_tiles > 1u);
          advance_ring<kBm64VStages>(v_st, v_par);
          ++pv_g;
        } else {
          for (uint32_t c = 0u; c < num_k_tiles; ++c) {
            if (has_prev) {
              mbar_wait_parity(&smem.mbar_pv_done[0], (pv_g - 1u) & 1u);
            }
            has_prev = true;

            mbar_wait_parity(&smem.mbar_k_full[k_st], k_par);
            tcgen05_fence_after_thread_sync();
            issue_qk(k_st);
            advance_ring<kBm64KStages>(k_st, k_par);

            mbar_wait_parity(&smem.mbar_p_ready[0], pv_g & 1u);
            mbar_wait_parity(&smem.mbar_v_full[v_st], v_par);
            tcgen05_fence_after_thread_sync();
            issue_pv(v_st, 0u, c > 0u);
            advance_ring<kBm64VStages>(v_st, v_par);
            ++pv_g;
          }
        }
      }
    }
  }
  // =========================================================================
  // ROLE 2: Warp 4 (32t) — Continuous Cross-Item 4D TMA Producer (+ cp.async)
  // =========================================================================
  else if (warp == kProdWarp) {
    const uint32_t tma_r = p.tma_rows;
    const uint32_t n_sub = (tma_r > 0u) ? (kBN / tma_r) : 0u;
    const uint64_t l2_policy = (tma_r > 0u) ? make_l2_evict_first_policy() : 0ull;
    uint32_t k_st = 0u, k_free_par = 0u;
    uint32_t v_st = 0u, v_free_par = 0u;
    uint32_t tmp_par = 0u, prod_total = 0u;

    auto advance_kv_prod = [&]() {
      ++prod_total;
      advance_ring_after_warmup<kBm64KStages>(k_st, k_free_par, prod_total);
      advance_ring_after_warmup<kBm64VStages>(v_st, v_free_par, prod_total);
    };

    for (uint32_t work_id = blockIdx.x; work_id < total_work;
         work_id = kVarlen ? total_work : (work_id + grid_stride)) {
      uint32_t b, q_tok_base, h_kv, split_id, cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles;
      int32_t kv_len;
      if (!resolve_item(work_id, b, q_tok_base, h_kv, split_id, kv_len,
                        cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles)) {
        continue;
      }
      const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;
      const PageSpec ps{bt_row, p.max_blocks, p.page_size, p.page_size_shift, p.page_size_mask};
      const uint32_t k_split_base = cta_k_lo + split_tile_start * kBN;

      if (tma_r > 0u) {
        uint32_t lb_start = 0u;
        const uint32_t fast_tiles = prod_prescan_direct_bt(
            p, bt_row, k_split_base, cta_k_hi, num_k_tiles, n_sub, lane, lb_start);

        // Full-warp convergence after prod_prescan_direct_bt guarantees elect_one_lane() picks lane 0.
        // Interleave K(pb) and V(pb) per physical block to preserve DRAM row-buffer & TLB locality.
        if (elect_one_lane()) {
          uint32_t lb_cur = lb_start;
          auto issue_sub = [&](uint32_t row_off, int32_t pb) {
            tma_load_4d_atoms<true>(smem.k[k_st], &k_tmap, row_off, h_kv, 0, pb,
                                    &smem.mbar_k_full[k_st], l2_policy);
            tma_load_4d_atoms<true>(smem.v[v_st], &v_tmap, row_off, h_kv, 0, pb,
                                    &smem.mbar_v_full[v_st], l2_policy);
          };
          auto run_hot = [&](auto&& emit_subs) {
            for (uint32_t c = 0u; c < fast_tiles; ++c) {
              if (prod_total >= kBm64KStages) mbar_wait_parity(&smem.mbar_k_free[k_st], k_free_par);
              if (prod_total >= kBm64VStages) mbar_wait_parity(&smem.mbar_v_free[v_st], v_free_par);
              const uint32_t vm_slot = prod_total & 7u;
              smem.valid_mask[vm_slot][0] = 0xFFFFFFFFu;
              smem.valid_mask[vm_slot][1] = 0xFFFFFFFFu;
              mbar_arrive_expect_tx(&smem.mbar_k_full[k_st], kStageBytes);
              mbar_arrive_expect_tx(&smem.mbar_v_full[v_st], kStageBytes);
              emit_subs();
              advance_kv_prod();
            }
          };
          if (n_sub == 1u) {
            run_hot([&]() { issue_sub(0u, __ldg(bt_row + lb_cur++)); });
          } else if (n_sub == 2u) {
            run_hot([&]() {
              const int32_t pb0 = __ldg(bt_row + lb_cur + 0u);
              const int32_t pb1 = __ldg(bt_row + lb_cur + 1u);
              issue_sub(0u, pb0);
              issue_sub(32u, pb1);
              lb_cur += 2u;
            });
          } else if (n_sub == 4u) {
            run_hot([&]() {
              const int32_t pb0 = __ldg(bt_row + lb_cur + 0u);
              const int32_t pb1 = __ldg(bt_row + lb_cur + 1u);
              const int32_t pb2 = __ldg(bt_row + lb_cur + 2u);
              const int32_t pb3 = __ldg(bt_row + lb_cur + 3u);
              issue_sub(0u, pb0);
              issue_sub(16u, pb1);
              issue_sub(32u, pb2);
              issue_sub(48u, pb3);
              lb_cur += 4u;
            });
          } else {
            run_hot([&]() {
#pragma unroll 1
              for (uint32_t s = 0u; s < n_sub; ++s) {
                issue_sub(s * tma_r, __ldg(bt_row + lb_cur + s));
              }
              lb_cur += n_sub;
            });
          }
        }
        // COLD TAIL: partial boundary tile (at most 1 per split), tma_r < page_size, or pb < 0
        if (fast_tiles < num_k_tiles) {
          prod_total = __shfl_sync(0xFFFFFFFFu, prod_total, 0);
          k_st = __shfl_sync(0xFFFFFFFFu, k_st, 0);
          k_free_par = __shfl_sync(0xFFFFFFFFu, k_free_par, 0);
          v_st = __shfl_sync(0xFFFFFFFFu, v_st, 0);
          v_free_par = __shfl_sync(0xFFFFFFFFu, v_free_par, 0);
          for (uint32_t c = fast_tiles; c < num_k_tiles; ++c) {
            tmp_par = bm64_prod_tma_slow_tile(
                &smem, &k_tmap, &v_tmap, ps, h_kv, k_split_base + c * kBN, cta_k_hi,
                tma_r, l2_policy, lane, prod_total, k_st, k_free_par, v_st, v_free_par, tmp_par);
            advance_kv_prod();
          }
        }
        __syncwarp();
      } else {
        const KvElemT* k_head_base = p.k_cache + int64_t(h_kv) * p.k_head_stride;
        const KvElemT* v_head_base = p.v_cache + int64_t(h_kv) * p.v_head_stride;
        for (uint32_t c = 0u; c < num_k_tiles; ++c) {
          bm64_prod_cpasync_tile(
              &smem, k_head_base, v_head_base, p.q, ps, p.k_block_stride, p.k_tok_stride,
              p.v_block_stride, p.v_tok_stride, k_split_base + c * kBN, cta_k_hi,
              lane, prod_total, k_st, k_free_par, v_st, v_free_par);
          advance_kv_prod();
        }
      }
    }
  }
  // =========================================================================
  // ROLE 3: WG0 (Warps 0..3, 128t) — Persistent Q Loader + Softmax + Epilogue
  // =========================================================================
  else {
    const bool warp_active = ((warp * 16u) < m_valid);
    const bool warp_has_hi = ((warp * 16u + 8u) < m_valid);
    if constexpr (kBm64PinSmem) {
      if (!warp_active) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kBm64PRowVecs == 4u) {
          const uint32_t pr0 = warp * 16u + (lane >> 2);
          const uint32_t pc = lane & 3u;
#pragma unroll
          for (uint32_t pb = 0u; pb < kBm64PBufs; ++pb) {
            smem.p[pb][pr0][pc] = zero4;
            smem.p[pb][pr0 + 8u][pc] = zero4;
          }
        } else {
          const uint32_t pr0 = warp * 16u + (lane >> 3);
          const uint32_t pc = lane & 7u;
#pragma unroll
          for (uint32_t pb = 0u; pb < kBm64PBufs; ++pb) {
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) smem.p[pb][pr0 + it * 4u][pc] = zero4;
          }
        }
        fence_proxy_async_shared();
      } else if constexpr (kKvFp8 && kHeadDim == 64u) {
        if (!warp_has_hi) {
          const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
          const uint32_t pr_hi = warp * 16u + 8u + (lane >> 2);
          const uint32_t pc = lane & 3u;
#pragma unroll
          for (uint32_t pb = 0u; pb < kBm64PBufs; ++pb) {
            smem.p[pb][pr_hi][pc] = zero4;
          }
          fence_proxy_async_shared();
        }
      }
      bar_sync(1u, 128u);
    }

    const uint32_t lane_hi = (warp * 32u) << 16;
    const uint32_t r_lo = warp * 16u + (lane >> 2);
    const uint32_t r_hi = r_lo + 8u;
    const uint32_t col_in8 = (lane & 3u) * 2u;
    const uint32_t swz_row_mask = lane >> 2;
    const uint32_t lane_mod4 = lane & 3u;
    const uint32_t qi_lo = (r_lo < m_valid) ? ((m_start_0 + r_lo) / p.gqa) : 0u;
    const uint32_t qi_hi = (r_hi < m_valid) ? ((m_start_0 + r_hi) / p.gqa) : 0u;

    const float base_sc_log2 = load_eff_sm_scale_log2(p);
    const float v_sc = load_v_scale(p);
    const bool pos_scale = (base_sc_log2 > 0.0f);

    uint32_t wg_tile_total = 0u;

    for (uint32_t work_id = blockIdx.x; work_id < total_work;
         work_id = kVarlen ? total_work : (work_id + grid_stride)) {
      uint32_t b, q_tok_base, h_kv, split_id, cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles;
      int32_t kv_len;
      if (!resolve_item(work_id, b, q_tok_base, h_kv, split_id, kv_len,
                        cta_k_lo, cta_k_hi, split_tile_start, num_k_tiles)) {
        paged_gqa_empty_exit<128u>(p, tid, b, q_tok_base, h_kv, m_start_0, m_valid, split_id);
        continue;
      }

      // Load Q into smem.q (safe: prior item ended with bar_sync(1, 128))
#if LAOYAO_PAGED_GQA_KV_FP8
      wg0_load_q_fp8_bm64(smem.q, smem.q_row_scale, &smem.mbar_q_ready, p, tid, lane, b,
                          q_tok_base, h_kv, m_start_0, m_valid);
      const float sc_log2_lo = base_sc_log2 * smem.q_row_scale[r_lo];
      const float sc_log2_hi = base_sc_log2 * smem.q_row_scale[r_hi];
#else
      wg0_load_q_sw128<kBM64>(smem.q, &smem.mbar_q_ready, p, tid, lane, b, q_tok_base, h_kv,
                              m_start_0, m_valid);
      const float sc_log2_lo = base_sc_log2;
      const float sc_log2_hi = base_sc_log2;
#endif
      const float2 sc2_lo = make_float2(sc_log2_lo, sc_log2_lo);
      const float2 sc2_hi = make_float2(sc_log2_hi, sc_log2_hi);

      int32_t row_lo_lo = 0, row_hi_lo = 0;
      int32_t row_lo_hi = 0, row_hi_hi = 0;
      int32_t warp_inner_lo = 0, warp_inner_hi = 0x7FFFFFFF;
      auto init_row_bounds = [&](uint32_t r, uint32_t qi, int32_t& rlo, int32_t& rhi) {
        if (r < m_valid) {
          compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len_0), static_cast<int32_t>(qi),
                               p.sliding_window, p.causal, rlo, rhi);
          if (rlo > warp_inner_lo) warp_inner_lo = rlo;
          if (rhi < warp_inner_hi) warp_inner_hi = rhi;
        }
      };
      init_row_bounds(r_lo, qi_lo, row_lo_lo, row_hi_lo);
      init_row_bounds(r_hi, qi_hi, row_lo_hi, row_hi_hi);
      warp_reduce_inner_bounds(warp_inner_lo, warp_inner_hi);

      float m_run_lo = -INFINITY, l_run_lo = 0.0f;
      float m_run_hi = -INFINITY, l_run_hi = 0.0f;

      if (warp_active) {
        const uint32_t k_split_base = cta_k_lo + split_tile_start * kBN;
        const uint32_t s_tmem = tmem_base + lane_hi + kBm64TmemS;
#if LAOYAO_PAGED_GQA_KV_FP8
        const uint32_t swz_p_mask = (r_lo >> 1) & 3u;
        const uint32_t p_off0 = r_lo * 64u + (swz_p_mask << 4) + (lane_mod4 << 1);
#endif

        auto run_k_loop = [&](auto has_hi_tag) {
          constexpr bool kHasHi = decltype(has_hi_tag)::value;
          for (uint32_t c = 0u; c < num_k_tiles; ++c) {
            const int32_t k_base = static_cast<int32_t>(k_split_base + c * kBN);
            const uint32_t g_tile = wg_tile_total++;
            const uint32_t vm_slot = g_tile & 7u;

            mbar_wait_parity(&smem.mbar_qk_done, g_tile & 1u);
            tcgen05_fence_after_thread_sync();

            const uint32_t vm0 = smem.valid_mask[vm_slot][0];
            const uint32_t vm1 = smem.valid_mask[vm_slot][1];

            uint32_t s_buf[32];
            tcgen05_ld_16x256b_x8(s_tmem, s_buf);
            tcgen05_wait_ld();
            if constexpr (kBm64PinSmem) {
              tcgen05_fence_before_thread_sync();
              __syncwarp();
              if (lane == 0u) mbar_arrive(&smem.mbar_s_free);
            }

            const bool unscaled =
                pos_scale && (k_base >= warp_inner_lo) && (k_base + 64 <= warp_inner_hi) &&
                ((vm0 & vm1) == 0xFFFFFFFFu);
            float tm_lo0 = -INFINITY, tm_lo1 = -INFINITY;
            float tm_hi0 = -INFINITY, tm_hi1 = -INFINITY;
            if (unscaled) {
#pragma unroll
              for (uint32_t j = 0u; j < 8u; ++j) {
                tm_lo0 = fmaxf(tm_lo0, __uint_as_float(s_buf[4u * j + 0u]));
                tm_lo1 = fmaxf(tm_lo1, __uint_as_float(s_buf[4u * j + 1u]));
                if constexpr (kHasHi) {
                  tm_hi0 = fmaxf(tm_hi0, __uint_as_float(s_buf[4u * j + 2u]));
                  tm_hi1 = fmaxf(tm_hi1, __uint_as_float(s_buf[4u * j + 3u]));
                }
              }
            } else {
              uint32_t cm0_lo = vm0, cm1_lo = vm1;
              apply_interval_mask_64(cm0_lo, cm1_lo, row_lo_lo - k_base, row_hi_lo - k_base);
              uint32_t cm0_hi = vm0, cm1_hi = vm1;
              if constexpr (kHasHi) {
                apply_interval_mask_64(cm0_hi, cm1_hi, row_lo_hi - k_base, row_hi_hi - k_base);
              }
#pragma unroll
              for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t col = j * 8u + col_in8;
                const uint32_t sh = col & 31u;
                const uint32_t mw_lo = (col < 32u) ? cm0_lo : cm1_lo;
                const float lo0 = ((mw_lo >> (sh + 0u)) & 1u) ? (__uint_as_float(s_buf[4u * j + 0u]) * sc_log2_lo) : -INFINITY;
                const float lo1 = ((mw_lo >> (sh + 1u)) & 1u) ? (__uint_as_float(s_buf[4u * j + 1u]) * sc_log2_lo) : -INFINITY;
                s_buf[4u * j + 0u] = __float_as_uint(lo0);
                s_buf[4u * j + 1u] = __float_as_uint(lo1);
                tm_lo0 = fmaxf(tm_lo0, lo0);
                tm_lo1 = fmaxf(tm_lo1, lo1);
                if constexpr (kHasHi) {
                  const uint32_t mw_hi = (col < 32u) ? cm0_hi : cm1_hi;
                  const float hi0 = ((mw_hi >> (sh + 0u)) & 1u) ? (__uint_as_float(s_buf[4u * j + 2u]) * sc_log2_hi) : -INFINITY;
                  const float hi1 = ((mw_hi >> (sh + 1u)) & 1u) ? (__uint_as_float(s_buf[4u * j + 3u]) * sc_log2_hi) : -INFINITY;
                  s_buf[4u * j + 2u] = __float_as_uint(hi0);
                  s_buf[4u * j + 3u] = __float_as_uint(hi1);
                  tm_hi0 = fmaxf(tm_hi0, hi0);
                  tm_hi1 = fmaxf(tm_hi1, hi1);
                }
              }
            }

            float tile_m_lo = fmaxf(tm_lo0, tm_lo1);
            tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_m_lo, 1));
            tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_m_lo, 2));
            if (unscaled) tile_m_lo *= sc_log2_lo;

            float tile_m_hi = -INFINITY;
            if constexpr (kHasHi) {
              tile_m_hi = fmaxf(tm_hi0, tm_hi1);
              tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_m_hi, 1));
              tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_m_hi, 2));
              if (unscaled) tile_m_hi *= sc_log2_hi;
            }

            float m_new_lo;
            const bool has_v_lo = (tile_m_lo > -INFINITY);
            const bool do_rescale_lo = check_running_max_delayed(tile_m_lo, m_run_lo, m_new_lo);
            float m_new_hi = -INFINITY;
            bool has_v_hi = false, do_rescale_hi = false;
            if constexpr (kHasHi) {
              has_v_hi = (tile_m_hi > -INFINITY);
              do_rescale_hi = check_running_max_delayed(tile_m_hi, m_run_hi, m_new_hi);
            }

            const float2 eff_sc2_lo = unscaled ? sc2_lo : make_float2(1.0f, 1.0f);
            const float2 eff_sc2_hi = unscaled ? sc2_hi : make_float2(1.0f, 1.0f);
            const float neg_m_lo_s = has_v_lo ? (kPShiftLog2 - m_new_lo) : 0.0f;
            const float neg_m_hi_s = has_v_hi ? (kPShiftLog2 - m_new_hi) : 0.0f;
            const float2 neg_m_lo = make_float2(neg_m_lo_s, neg_m_lo_s);
            const float2 neg_m_hi = make_float2(neg_m_hi_s, neg_m_hi_s);
            float2 l_acc_lo = make_float2(0.0f, 0.0f);
            float2 l_acc_hi = make_float2(0.0f, 0.0f);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
              const float2 dlo = fma_f32x2(
                  make_float2(__uint_as_float(s_buf[4u * j + 0u]), __uint_as_float(s_buf[4u * j + 1u])), eff_sc2_lo, neg_m_lo);
              const float plo0 = exp2_fast(dlo.x);
              const float plo1 = exp2_fast(dlo.y);
              l_acc_lo = add_f32x2(l_acc_lo, make_float2(plo0, plo1));
              if constexpr (kHasHi) {
                const float2 dhi = fma_f32x2(
                    make_float2(__uint_as_float(s_buf[4u * j + 2u]), __uint_as_float(s_buf[4u * j + 3u])), eff_sc2_hi, neg_m_hi);
                const float phi0 = exp2_fast(dhi.x);
                const float phi1 = exp2_fast(dhi.y);
                l_acc_hi = add_f32x2(l_acc_hi, make_float2(phi0, phi1));
#if LAOYAO_PAGED_GQA_KV_FP8
                s_buf[j] = pack_e4m3x4(plo0, plo1, phi0, phi1);
#else
                s_buf[2u * j + 0u] = pack_bf16x2(plo0, plo1);
                s_buf[2u * j + 1u] = pack_bf16x2(phi0, phi1);
#endif
              } else {
#if LAOYAO_PAGED_GQA_KV_FP8
                s_buf[j] = static_cast<uint32_t>(pack_e4m3x2(plo0, plo1));
#else
                s_buf[2u * j + 0u] = pack_bf16x2(plo0, plo1);
                s_buf[2u * j + 1u] = 0u;
#endif
              }
            }

            float l_tile_lo = l_acc_lo.x + l_acc_lo.y;
            l_tile_lo += __shfl_xor_sync(0xFFFFFFFFu, l_tile_lo, 1);
            l_tile_lo += __shfl_xor_sync(0xFFFFFFFFu, l_tile_lo, 2);
            float l_tile_hi = 0.0f;
            if constexpr (kHasHi) {
              l_tile_hi = l_acc_hi.x + l_acc_hi.y;
              l_tile_hi += __shfl_xor_sync(0xFFFFFFFFu, l_tile_hi, 1);
              l_tile_hi += __shfl_xor_sync(0xFFFFFFFFu, l_tile_hi, 2);
            }

            const uint32_t sp = kBm64DoubleP ? (g_tile & 1u) : 0u;
            if constexpr (kBm64PinSmem) {
              if constexpr (kBm64DoubleP) {
                if (g_tile >= 2u) {
                  mbar_wait_parity(&smem.mbar_pv_done[sp], ((g_tile - 2u) >> 1) & 1u);
                }
              } else {
                if (c > 0u) {
                  mbar_wait_parity(&smem.mbar_pv_done[0], (g_tile - 1u) & 1u);
                }
              }
#if LAOYAO_PAGED_GQA_KV_FP8
              uint8_t* p_base_b = reinterpret_cast<uint8_t*>(&smem.p[sp][0][0]);
#pragma unroll
              for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(p_base_b + (p_off0 ^ (c4 << 4)));
                const uint32_t p0 = s_buf[2u * c4 + 0u];
                const uint32_t p1 = s_buf[2u * c4 + 1u];
                dst[0] = static_cast<uint16_t>(p0);
                dst[4] = static_cast<uint16_t>(p1);
                if constexpr (kHasHi) {
                  dst[256] = static_cast<uint16_t>(p0 >> 16);
                  dst[260] = static_cast<uint16_t>(p1 >> 16);
                }
              }
#else
              uint32_t* p_u32 = reinterpret_cast<uint32_t*>(&smem.p[0][0][0]);
#pragma unroll
              for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t swz4 = ((j ^ swz_row_mask) << 2) + lane_mod4;
                p_u32[r_lo * 32u + swz4] = s_buf[2u * j + 0u];
                p_u32[r_hi * 32u + swz4] = s_buf[2u * j + 1u];
              }
#endif
            } else {
              tcgen05_st_16x128b_x8(s_tmem, s_buf);
            }

            if (c > 0u && __any_sync(0xFFFFFFFFu, do_rescale_lo || do_rescale_hi)) {
              const float alpha_lo = do_rescale_lo ? exp2_fast(m_run_lo - m_new_lo) : 1.0f;
              const float alpha_hi =
                  (kHasHi && do_rescale_hi) ? exp2_fast(m_run_hi - m_new_hi) : 1.0f;
              l_run_lo *= alpha_lo;
              if constexpr (kHasHi) l_run_hi *= alpha_hi;
              if constexpr (kBm64DoubleP) {
                const uint32_t prev_g = g_tile - 1u;
                mbar_wait_parity(&smem.mbar_pv_done[prev_g & 1u], (prev_g >> 1) & 1u);
              }
              if constexpr (kBm64PinSmem) tcgen05_fence_after_thread_sync();
              bm64_rescale_o(tmem_base + lane_hi + kTmemO, alpha_lo, alpha_hi);
              if constexpr (kBm64PinSmem) {
                tcgen05_wait_st();
                tcgen05_fence_before_thread_sync();
              }
            }
            if (has_v_lo) {
              l_run_lo += l_tile_lo;
              m_run_lo = m_new_lo;
            }
            if constexpr (kHasHi) {
              if (has_v_hi) {
                l_run_hi += l_tile_hi;
                m_run_hi = m_new_hi;
              }
            }
            if constexpr (kBm64PinSmem) {
              fence_proxy_async_shared();
            } else {
              tcgen05_wait_st();
              tcgen05_fence_before_thread_sync();
            }
            __syncwarp();
            if (lane == 0u) mbar_arrive(&smem.mbar_p_ready[sp]);
          }
        };

        if constexpr (kKvFp8 && kHeadDim == 64u) {
          if (warp_has_hi) {
            run_k_loop(std::true_type{});
          } else {
            run_k_loop(std::false_type{});
          }
        } else {
          run_k_loop(std::true_type{});
        }

        const uint32_t last_g = wg_tile_total - 1u;
        mbar_wait_parity(&smem.mbar_pv_done[kBm64DoubleP ? (last_g & 1u) : 0u],
                         kBm64DoubleP ? ((last_g >> 1) & 1u) : (last_g & 1u));
        tcgen05_fence_after_thread_sync();
      }

      // Re-derive epilogue coordinates from work_id (or smem.var_meta) so b/q_tok_base/h_kv/split_id
      // are NOT kept live in registers across the entire inner K-tile loop!
      uint32_t epi_b, epi_q_tok_base, epi_h_kv, epi_split_id, epi_m_start;
      if constexpr (kVarlen) {
        epi_b = smem.var_meta.req_idx;
        epi_q_tok_base = smem.var_meta.q_tok_base;
        epi_h_kv = smem.var_h_kv;
        epi_split_id = blockIdx.z;
        epi_m_start = smem.var_meta.m_start;
      } else {
        uint32_t flat_x = work_id;
        if (flat_splits && p.num_splits > 1u) {
          epi_split_id = work_id / total_flat_x;
          flat_x = work_id - epi_split_id * total_flat_x;
        } else {
          epi_split_id = blockIdx.z;
        }
        const uint32_t tile_pos = flat_x / p.H_kv;
        epi_h_kv = flat_x - tile_pos * p.H_kv;
        epi_b = (p.num_m_tiles == 1u) ? tile_pos : (tile_pos / p.num_m_tiles);
        epi_q_tok_base = epi_b * p.Q;
        epi_m_start = m_start_0;
      }
      const bool has_next_item = (!kVarlen) && (work_id + grid_stride < total_work);

      if (p.num_splits == 1u) {
        // Sync WG0 so PV(last) & QK(last) are done before reusing smem.epi for BF16 staging
        bar_sync(1u, 128u);
        const bool valid_lo = (r_lo < m_valid) && (l_run_lo > 0.0f) && (m_run_lo > -INFINITY);
        const bool valid_hi = (r_hi < m_valid) && (l_run_hi > 0.0f) && (m_run_hi > -INFINITY);
        const float inv_l_lo = valid_lo ? (v_sc / l_run_lo) : 0.0f;
        const float inv_l_hi = valid_hi ? (v_sc / l_run_hi) : 0.0f;
        const float2 inv_l2_lo = make_float2(inv_l_lo, inv_l_lo);
        const float2 inv_l2_hi = make_float2(inv_l_hi, inv_l_hi);

        if (warp_active) {
#pragma unroll
          for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
            uint32_t o_buf[32];
            tcgen05_ld_16x256b_x8(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
            tcgen05_wait_ld();
            uint32_t* epi_u32 = reinterpret_cast<uint32_t*>(&smem.epi[sub][0][0]);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
              const uint32_t swz4 = ((j ^ swz_row_mask) << 2) + lane_mod4;
              const float2 flo = valid_lo
                                     ? mul_f32x2(make_float2(__uint_as_float(o_buf[4u * j + 0u]), __uint_as_float(o_buf[4u * j + 1u])), inv_l2_lo)
                                     : make_float2(0.0f, 0.0f);
              const float2 fhi = valid_hi
                                     ? mul_f32x2(make_float2(__uint_as_float(o_buf[4u * j + 2u]), __uint_as_float(o_buf[4u * j + 3u])), inv_l2_hi)
                                     : make_float2(0.0f, 0.0f);
              epi_u32[r_lo * 32u + swz4] = pack_bf16x2(flo.x, flo.y);
              epi_u32[r_hi * 32u + swz4] = pack_bf16x2(fhi.x, fhi.y);
            }
          }
        }
        bar_sync(1u, 128u);

        wg0_store_out_sw128<kBM64>(
            smem.epi, p, tid, epi_b, epi_q_tok_base, epi_h_kv, epi_m_start, m_valid);
        if (p.out_lse != nullptr && warp_active && (lane & 3u) == 0u) {
          auto store_lse = [&](uint32_t r, bool ok, float mr, float lr) {
            if (r < m_valid) {
              uint32_t qi, h_q;
              decode_m_row(epi_m_start, r, epi_h_kv, p.gqa, qi, h_q);
              *get_lse_ptr(p, epi_b, epi_q_tok_base, qi, h_q) =
                  ok ? ((mr + log2f(lr) - kPShiftLog2) * kLn2) : -INFINITY;
            }
          };
          store_lse(r_lo, valid_lo, m_run_lo, l_run_lo);
          store_lse(r_hi, valid_hi, m_run_hi, l_run_hi);
        }
        if (has_next_item) bar_sync(1u, 128u);
      } else {
        bm64_wg0_split_epilogue(
            p.partial_o, p.partial_lse, tmem_base, tid, epi_m_start, m_valid,
            epi_q_tok_base, epi_h_kv, p.gqa, p.H_q, p.num_splits, epi_split_id,
            m_run_lo, l_run_lo, m_run_hi, l_run_hi, v_sc);
        if (has_next_item) bar_sync(1u, 128u);
      }
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kBm64TmemCols);
    if (use_pdl && lane == 0u) pdl_launch_dependents();
  }
#else
  (void)k_tmap;
  (void)v_tmap;
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: PDL Stage-2 Split-KV LSE Combine (4 rows/CTA, float4 LDG.128, zero SMEM)
//   - D=64  : 64 threads/CTA (16 threads/row x float4 = 64 floats, 144 CTAs @ B=1 Q=6 H=96)
//   - D=128 : 128 threads/CTA (32 threads/row x float4 = 128 floats)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kReduceThreads, 8) void paged_gqa_split_reduce_kernel(PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint32_t row_in_cta = threadIdx.x / kReduceRowThreads;
  const uint32_t rlane = threadIdx.x & (kReduceRowThreads - 1u);
  const uint32_t sub_mask =
      (kReduceRowThreads == 16u) ? ((threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu) : 0xFFFFFFFFu;
  const int64_t row_id = int64_t(blockIdx.x) * 4LL + int64_t(row_in_cta);
  const int64_t cap_rows = int64_t(p.T) * int64_t(p.H_q);
  if (row_id >= cap_rows) return;

  // Hide all pure-parameter row address math behind Stage 1's tail before pdl_wait()
  const uint32_t t_idx = static_cast<uint32_t>(row_id / int64_t(p.H_q));
  const uint32_t h_q = static_cast<uint32_t>(row_id - int64_t(t_idx) * int64_t(p.H_q));
  const uint32_t b = (p.is_4d != 0u) ? (t_idx / p.Q) : 0u;
  const uint32_t qi = (p.is_4d != 0u) ? (t_idx - b * p.Q) : t_idx;
  __nv_bfloat16* out_row = get_out_row_ptr(p, b, 0u, qi, h_q);
  float* lse_dst = (p.out_lse != nullptr) ? get_lse_ptr(p, b, 0u, qi, h_q) : nullptr;
  const float* lse_row = p.partial_lse + row_id * int64_t(p.num_splits);
  const float* po_base = p.partial_o + row_id * int64_t(p.num_splits) * int64_t(kHeadDim);
  const uint32_t d_off = rlane * 4u;

  pdl_wait();

  if (p.is_varlen != 0u) {
    const int64_t active_rows = int64_t(p.varlen_hdr->active_tokens) * int64_t(p.H_q);
    if (row_id >= active_rows) return;
  }

  // Zero-shuffle fast path for wave-balanced 2-split reduction
  if (p.num_splits == 2u) {
    const float l0 = __ldg(lse_row + 0);
    const float l1 = __ldg(lse_row + 1);
    const float f0 = isfinite(l0) ? l0 : -INFINITY;
    const float f1 = isfinite(l1) ? l1 : -INFINITY;
    const float max_lse = fmaxf(f0, f1);
    if (!isfinite(max_lse)) {
      *reinterpret_cast<uint2*>(out_row + d_off) = make_uint2(0u, 0u);
      if (rlane == 0u && lse_dst != nullptr) *lse_dst = -INFINITY;
      return;
    }
    const float w0 = isfinite(l0) ? exp2_fast((l0 - max_lse) * kLog2E) : 0.0f;
    const float w1 = isfinite(l1) ? exp2_fast((l1 - max_lse) * kLog2E) : 0.0f;
    const float denom = w0 + w1;
    const float inv_d = 1.0f / denom;
    const float s0 = w0 * inv_d;
    const float s1 = w1 * inv_d;
    const float4 v0 = (s0 != 0.0f) ? __ldg(reinterpret_cast<const float4*>(po_base + d_off))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 v1 =
        (s1 != 0.0f)
            ? __ldg(reinterpret_cast<const float4*>(po_base + int64_t(kHeadDim) + d_off))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<uint2*>(out_row + d_off) = make_uint2(
        pack_bf16x2(fmaf(s0, v0.x, s1 * v1.x), fmaf(s0, v0.y, s1 * v1.y)),
        pack_bf16x2(fmaf(s0, v0.z, s1 * v1.z), fmaf(s0, v0.w, s1 * v1.w)));
    if (rlane == 0u && lse_dst != nullptr) *lse_dst = max_lse + logf(denom);
    return;
  }

  constexpr uint32_t kChunks = kMaxSplits / kReduceRowThreads;  // 4 (D=64) or 2 (D=128)
  float l_vals[kChunks];
  float max_lse = -INFINITY;
#pragma unroll
  for (uint32_t c = 0u; c < kChunks; ++c) {
    const uint32_t s = rlane + c * kReduceRowThreads;
    const float lv = (s < p.num_splits) ? __ldg(lse_row + s) : -INFINITY;
    l_vals[c] = isfinite(lv) ? lv : -INFINITY;
    max_lse = fmaxf(max_lse, l_vals[c]);
  }
#pragma unroll
  for (uint32_t off = kReduceRowThreads >> 1; off > 0u; off >>= 1) {
    max_lse = fmaxf(max_lse, __shfl_xor_sync(sub_mask, max_lse, off, kReduceRowThreads));
  }

  if (!isfinite(max_lse)) {
    *reinterpret_cast<uint2*>(out_row + d_off) = make_uint2(0u, 0u);
    if (rlane == 0u && lse_dst != nullptr) *lse_dst = -INFINITY;
    return;
  }

  float w_vals[kChunks];
  float denom = 0.0f;
#pragma unroll
  for (uint32_t c = 0u; c < kChunks; ++c) {
    w_vals[c] = isfinite(l_vals[c]) ? exp2_fast((l_vals[c] - max_lse) * kLog2E) : 0.0f;
    denom += w_vals[c];
  }
#pragma unroll
  for (uint32_t off = kReduceRowThreads >> 1; off > 0u; off >>= 1) {
    denom += __shfl_xor_sync(sub_mask, denom, off, kReduceRowThreads);
  }
  const float inv_denom = 1.0f / denom;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  auto accum_one = [&](uint32_t s, float w) {
    if (w == 0.0f) return;
    const float4 v =
        __ldg(reinterpret_cast<const float4*>(po_base + int64_t(s) * int64_t(kHeadDim) + d_off));
    acc0 = fmaf(w, v.x, acc0);
    acc1 = fmaf(w, v.y, acc1);
    acc2 = fmaf(w, v.z, acc2);
    acc3 = fmaf(w, v.w, acc3);
  };

#pragma unroll
  for (uint32_t c = 0u; c < kChunks; ++c) {
    const uint32_t base_s = c * kReduceRowThreads;
    if (base_s >= p.num_splits) break;
    const uint32_t end_s = min_u32(p.num_splits - base_s, kReduceRowThreads);
    const float wc = w_vals[c];
    uint32_t k = 0u;
    // 2x unrolled split accumulation overlaps LDG.128 latency across consecutive splits
    for (; k + 1u < end_s; k += 2u) {
      const float wa = __shfl_sync(sub_mask, wc, k, kReduceRowThreads);
      const float wb = __shfl_sync(sub_mask, wc, k + 1u, kReduceRowThreads);
      const float4 va =
          (wa != 0.0f)
              ? __ldg(reinterpret_cast<const float4*>(
                    po_base + int64_t(base_s + k) * int64_t(kHeadDim) + d_off))
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 vb =
          (wb != 0.0f)
              ? __ldg(reinterpret_cast<const float4*>(
                    po_base + int64_t(base_s + k + 1u) * int64_t(kHeadDim) + d_off))
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      acc0 = fmaf(wb, vb.x, fmaf(wa, va.x, acc0));
      acc1 = fmaf(wb, vb.y, fmaf(wa, va.y, acc1));
      acc2 = fmaf(wb, vb.z, fmaf(wa, va.z, acc2));
      acc3 = fmaf(wb, vb.w, fmaf(wa, va.w, acc3));
    }
    if (k < end_s) {
      accum_one(base_s + k, __shfl_sync(sub_mask, wc, k, kReduceRowThreads));
    }
  }

  *reinterpret_cast<uint2*>(out_row + d_off) = make_uint2(
      pack_bf16x2(acc0 * inv_denom, acc1 * inv_denom),
      pack_bf16x2(acc2 * inv_denom, acc3 * inv_denom));

  if (rlane == 0u && lse_dst != nullptr) {
    *lse_dst = max_lse + logf(denom);
  }
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Caching, 4D TMA Descriptor Builder, Launch Dispatch & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

template <auto KernelFn>
inline void ensure_smem_configured(int dev_id, size_t smem_bytes) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  const bool cacheable = (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  if (cacheable && configured[dev_id].load(std::memory_order_acquire) != 0u) return;
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  if (cacheable) configured[dev_id].store(1u, std::memory_order_release);
}

inline uint32_t select_tma_rows(uint32_t page_size) {
  if ((page_size & 63u) == 0u) return 64u;
  if ((page_size & 31u) == 0u) return 32u;
  if ((page_size & 15u) == 0u) return 16u;
  if ((page_size & 7u) == 0u) return 8u;
  return 0u;
}

inline bool make_kv_tmap_4d(
    CUtensorMap& tmap,
    const void* base,
    int64_t num_blocks,
    int64_t cache_page_size,
    int64_t H_kv,
    int64_t head_stride_elems,
    int64_t tok_stride_elems,
    int64_t block_stride_elems,
    uint32_t tma_rows) {
  tmap = CUtensorMap{};
  if (tma_rows == 0u || num_blocks <= 0 || cache_page_size <= 0 || H_kv <= 0) return false;
  constexpr int64_t kElemB = static_cast<int64_t>(kKvElemBytes);
  const int64_t gs0 = (H_kv > 1 ? head_stride_elems : int64_t(kHeadDim)) * kElemB;
  const int64_t gs1 = (cache_page_size > 1 ? tok_stride_elems : (H_kv * int64_t(kHeadDim))) * kElemB;
  const int64_t gs2 = block_stride_elems * kElemB;
  if (gs0 <= 0 || gs1 <= 0 || gs2 <= 0 || (gs0 & 15LL) != 0 || (gs1 & 15LL) != 0 ||
      (gs2 & 15LL) != 0) {
    return false;
  }
  const cuuint64_t gdim[4] = {
      static_cast<cuuint64_t>(kHeadDim),
      static_cast<cuuint64_t>(H_kv),
      static_cast<cuuint64_t>(cache_page_size),
      static_cast<cuuint64_t>(num_blocks),
  };
  const cuuint64_t gstride[3] = {
      static_cast<cuuint64_t>(gs0),
      static_cast<cuuint64_t>(gs1),
      static_cast<cuuint64_t>(gs2),
  };
  const cuuint32_t bdim[4] = {kKvFp8 ? kHeadDim : 64u, 1u, tma_rows, 1u};
  const cuuint32_t estride[4] = {1u, 1u, 1u, 1u};
  const CUtensorMapSwizzle swizzle =
      (kKvFp8 && kHeadDim == 64u) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      kKvFp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      4u,
      const_cast<void*>(base),
      gdim,
      gstride,
      bdim,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      (kKvFp8 && kHeadDim == 64u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return res == CUDA_SUCCESS;
}

inline bool make_kv_tmap_4d_cached(
    CUtensorMap& tmap,
    const void* base,
    int64_t num_blocks,
    int64_t cache_page_size,
    int64_t H_kv,
    int64_t head_stride_elems,
    int64_t tok_stride_elems,
    int64_t block_stride_elems,
    uint32_t tma_rows) {
  struct CacheEntry {
    const void* base = nullptr;
    int64_t num_blocks = 0;
    int64_t cache_page_size = 0;
    int64_t H_kv = 0;
    int64_t head_stride = 0;
    int64_t tok_stride = 0;
    int64_t block_stride = 0;
    uint32_t tma_rows = 0;
    bool ok = false;
    CUtensorMap tmap{};
  };
  constexpr uint32_t kCap = 16u;
  static thread_local CacheEntry cache[kCap]{};
  static thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCap; ++i) {
    const auto& e = cache[i];
    if (e.base == base && e.tma_rows == tma_rows && e.num_blocks == num_blocks &&
        e.cache_page_size == cache_page_size && e.H_kv == H_kv &&
        e.head_stride == head_stride_elems && e.tok_stride == tok_stride_elems &&
        e.block_stride == block_stride_elems) {
      tmap = e.tmap;
      return e.ok;
    }
  }
  const bool ok = make_kv_tmap_4d(
      tmap, base, num_blocks, cache_page_size, H_kv, head_stride_elems, tok_stride_elems,
      block_stride_elems, tma_rows);
  auto& dst = cache[next_slot & (kCap - 1u)];
  ++next_slot;
  dst.base = base;
  dst.num_blocks = num_blocks;
  dst.cache_page_size = cache_page_size;
  dst.H_kv = H_kv;
  dst.head_stride = head_stride_elems;
  dst.tok_stride = tok_stride_elems;
  dst.block_stride = block_stride_elems;
  dst.tma_rows = tma_rows;
  dst.ok = ok;
  dst.tmap = tmap;
  return ok;
}

inline bool has_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

inline uint32_t get_sm_count(int dev_id) {
  static std::atomic<uint32_t> cached[kMaxCachedDevices]{};
  const bool cacheable = (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  if (cacheable) {
    const uint32_t v = cached[dev_id].load(std::memory_order_acquire);
    if (v != 0u) return v;
  }
  int n = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev_id));
  const uint32_t v = static_cast<uint32_t>(n > 0 ? n : 1);
  if (cacheable) cached[dev_id].store(v, std::memory_order_release);
  return v;
}

inline cudaLaunchConfig_t make_launch_cfg(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    cudaLaunchAttribute& pdl_attr,
    bool use_pdl) {
  pdl_attr = cudaLaunchAttribute{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = use_pdl ? &pdl_attr : nullptr;
  cfg.numAttrs = use_pdl ? 1 : 0;
  return cfg;
}

template <bool kVarlen>
inline void launch_stage1(
    int dev_id,
    const CUtensorMap& k_tmap,
    const CUtensorMap& v_tmap,
    PagedGqaParams params,
    uint32_t grid_x,
    cudaStream_t stream) {
  const uint32_t total_flat_x = grid_x * params.H_kv;
  params.total_flat_x = total_flat_x;
  const bool use_pdl = kVarlen || (params.num_splits > 1u);
  cudaLaunchAttribute attr{};

  if (params.bm == kBM64) {
    constexpr size_t kSmem64 = sizeof(PagedGqaBm64Smem);
    ensure_smem_configured<paged_gqa_bm64_kernel<kVarlen>>(dev_id, kSmem64);
    const uint32_t grid_cap = get_sm_count(dev_id) * kBm64MinBlocksPerSm;
    if (!kVarlen && params.num_m_tiles == 1u) {
      const uint32_t total_work = total_flat_x * params.num_splits;
      params.total_work = total_work;
      const uint32_t launch_x = (total_work > grid_cap) ? grid_cap : total_work;
      auto cfg = make_launch_cfg(
          dim3(launch_x, 1u, 1u), dim3(kNumThreads, 1u, 1u), kSmem64, stream, attr, use_pdl);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, paged_gqa_bm64_kernel<kVarlen>, k_tmap, v_tmap, params));
    } else {
      params.total_work = total_flat_x;
      auto cfg = make_launch_cfg(
          dim3(total_flat_x, 1u, params.num_splits), dim3(kNumThreads, 1u, 1u), kSmem64, stream,
          attr, use_pdl);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, paged_gqa_bm64_kernel<kVarlen>, k_tmap, v_tmap, params));
    }
  } else {
    constexpr size_t kSmem128 = sizeof(PagedGqaTcgen05Smem);
    ensure_smem_configured<paged_gqa_tcgen05_kernel<kVarlen>>(dev_id, kSmem128);
    auto cfg = make_launch_cfg(
        dim3(total_flat_x, 1u, params.num_splits), dim3(kNumThreads, 1u, 1u), kSmem128, stream, attr, use_pdl);
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, paged_gqa_tcgen05_kernel<kVarlen>, k_tmap, v_tmap, params));
  }
}

void RunPagedGqaFwd(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView cu_seqlens_q,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    int64_t k_block_stride,
    int64_t v_block_stride,
    int32_t page_size,
    int32_t sliding_window,
    int32_t causal,
    int32_t is_varlen,
    int32_t has_out_lse,
    int32_t bm_choice,
    int32_t num_splits
#if LAOYAO_PAGED_GQA_KV_FP8
    ,
    tvm::ffi::TensorView k_scale_t,
    double k_scale_val,
    int32_t use_k_scale_t,
    tvm::ffi::TensorView v_scale_t,
    double v_scale_val,
    int32_t use_v_scale_t
#endif
) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK(has_dtype(q, kDLBfloat, 16) && has_dtype(out, kDLBfloat, 16));
#if LAOYAO_PAGED_GQA_KV_FP8
  TVM_FFI_ICHECK(has_dtype(k_cache, kDLUInt, 8) && has_dtype(v_cache, kDLUInt, 8));
  auto parse_scale = [&](const tvm::ffi::TensorView& sc_t, double sc_v, int32_t use_t) -> const float* {
    if (use_t != 0) {
      TVM_FFI_ICHECK(sc_t.device().device_type == kDLCUDA && sc_t.device().device_id == dev_id &&
                     has_dtype(sc_t, kDLFloat, 32) && sc_t.numel() == 1);
      TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(sc_t.data_ptr()) & 3ull, 0ull);
      return static_cast<const float*>(sc_t.data_ptr());
    }
    TVM_FFI_ICHECK(std::isfinite(sc_v));
    return nullptr;
  };
  const float* k_scale_ptr = parse_scale(k_scale_t, k_scale_val, use_k_scale_t);
  const float* v_scale_ptr = parse_scale(v_scale_t, v_scale_val, use_v_scale_t);
#else
  TVM_FFI_ICHECK(has_dtype(k_cache, kDLBfloat, 16) && has_dtype(v_cache, kDLBfloat, 16));
#endif
  TVM_FFI_ICHECK(has_dtype(block_table, kDLInt, 32) && has_dtype(seq_lens, kDLInt, 32));
  TVM_FFI_ICHECK(has_dtype(workspace_u8, kDLUInt, 8));
  TVM_FFI_ICHECK(bm_choice == static_cast<int32_t>(kBM64) ||
                 bm_choice == static_cast<int32_t>(kBM));
  const uint32_t bm_u = static_cast<uint32_t>(bm_choice);
  TVM_FFI_ICHECK_GE(num_splits, 1);
  TVM_FFI_ICHECK_LE(num_splits, static_cast<int32_t>(kMaxSplits));
  TVM_FFI_ICHECK(std::isfinite(sm_scale));
  TVM_FFI_ICHECK_GE(page_size, 1);

  TVM_FFI_ICHECK_EQ(seq_lens.ndim(), 1);
  TVM_FFI_ICHECK(seq_lens.IsContiguous());
  const int64_t B64 = seq_lens.size(0);
  TVM_FFI_ICHECK_GE(B64, 0);

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(block_table.size(0), B64);
  const int64_t max_blk64 = block_table.size(1);
  TVM_FFI_ICHECK_GE(max_blk64, 0);
  TVM_FFI_ICHECK(max_blk64 <= 1 || block_table.stride(1) == 1);

  TVM_FFI_ICHECK_EQ(k_cache.ndim(), 4);
  TVM_FFI_ICHECK_EQ(v_cache.ndim(), 4);
  TVM_FFI_ICHECK_EQ(k_cache.size(0), v_cache.size(0));
  TVM_FFI_ICHECK_EQ(k_cache.size(1), v_cache.size(1));
  TVM_FFI_ICHECK_EQ(k_cache.size(2), v_cache.size(2));
  TVM_FFI_ICHECK_EQ(k_cache.size(3), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(v_cache.size(3), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(k_cache.stride(3), 1);
  TVM_FFI_ICHECK_EQ(v_cache.stride(3), 1);
  TVM_FFI_ICHECK_LE(static_cast<int64_t>(page_size), k_cache.size(1));
  const int64_t num_blocks64 = k_cache.size(0);
  const int64_t cache_ps64 = k_cache.size(1);
  const int64_t H_kv64 = k_cache.size(2);
  TVM_FFI_ICHECK_GE(H_kv64, 1);
  TVM_FFI_ICHECK_LE(H_kv64, 65535);
  constexpr int64_t kBlkAlignMask = static_cast<int64_t>(kKvElemsPerVec16 - 1u);
  TVM_FFI_ICHECK_EQ(k_block_stride & kBlkAlignMask, 0LL);
  TVM_FFI_ICHECK_EQ(v_block_stride & kBlkAlignMask, 0LL);

  int64_t T64 = 0, Q64 = 0, H_q64 = 0;
  int64_t q_req_s = 0, q_tok_s = 0, q_head_s = 0;
  const bool is_4d = (q.ndim() == 4);
  if (is_4d) {
    TVM_FFI_ICHECK_EQ(is_varlen, 0);
    TVM_FFI_ICHECK_EQ(q.size(0), B64);
    Q64 = q.size(1);
    H_q64 = q.size(2);
    TVM_FFI_ICHECK_EQ(q.size(3), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(q.stride(3), 1);
    T64 = B64 * Q64;
    q_req_s = q.stride(0);
    q_tok_s = q.stride(1);
    q_head_s = q.stride(2);
  } else {
    TVM_FFI_ICHECK_EQ(q.ndim(), 3);
    T64 = q.size(0);
    H_q64 = q.size(1);
    TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(q.stride(2), 1);
    q_tok_s = q.stride(0);
    q_head_s = q.stride(1);
    if (is_varlen != 0) {
      TVM_FFI_ICHECK(has_dtype(cu_seqlens_q, kDLInt, 32) && cu_seqlens_q.ndim() == 1 &&
                     cu_seqlens_q.IsContiguous());
      TVM_FFI_ICHECK_EQ(cu_seqlens_q.size(0), B64 + 1);
      Q64 = 0;
      q_req_s = 0;
    } else {
      if (B64 == 0) {
        TVM_FFI_ICHECK_EQ(T64, 0);
        Q64 = 0;
      } else {
        TVM_FFI_ICHECK_EQ(T64 % B64, 0);
        Q64 = T64 / B64;
      }
      q_req_s = Q64 * q_tok_s;
    }
  }
  TVM_FFI_ICHECK_GE(H_q64, 1);
  TVM_FFI_ICHECK_EQ(H_q64 % H_kv64, 0);
  const int64_t gqa64 = H_q64 / H_kv64;

  auto extract_qol_strides = [&](const tvm::ffi::TensorView& t,
                                 bool has_head_dim,
                                 int64_t& req_s,
                                 int64_t& tok_s,
                                 int64_t& head_s) {
    const int expected_ndim = (is_4d ? 3 : 2) + (has_head_dim ? 1 : 0);
    TVM_FFI_ICHECK_EQ(t.ndim(), expected_ndim);
    if (is_4d) {
      TVM_FFI_ICHECK_EQ(t.size(0), B64);
      TVM_FFI_ICHECK_EQ(t.size(1), Q64);
      TVM_FFI_ICHECK_EQ(t.size(2), H_q64);
      req_s = t.stride(0);
      tok_s = t.stride(1);
      head_s = t.stride(2);
    } else {
      TVM_FFI_ICHECK_EQ(t.size(0), T64);
      TVM_FFI_ICHECK_EQ(t.size(1), H_q64);
      tok_s = t.stride(0);
      req_s = (is_varlen == 0) ? (Q64 * tok_s) : 0;
      head_s = t.stride(1);
    }
    if (has_head_dim) {
      const int last = expected_ndim - 1;
      TVM_FFI_ICHECK_EQ(t.size(last), static_cast<int64_t>(kHeadDim));
      TVM_FFI_ICHECK_EQ(t.stride(last), 1);
    }
  };

  int64_t out_req_s = 0, out_tok_s = 0, out_head_s = 0;
  extract_qol_strides(out, true, out_req_s, out_tok_s, out_head_s);

  int64_t lse_req_s = 0, lse_tok_s = 0, lse_head_s = 0;
  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(has_dtype(out_lse, kDLFloat, 32));
    extract_qol_strides(out_lse, false, lse_req_s, lse_tok_s, lse_head_s);
  }

  if (B64 == 0 || T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15ull, 0ull);
  if (k_cache.numel() > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15ull, 0ull);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 15ull, 0ull);
  }

  const uint64_t max_varlen_tiles64 =
      (is_varlen != 0)
          ? ((static_cast<uint64_t>(T64) * static_cast<uint64_t>(gqa64) +
              (uint64_t(bm_u) - 1ull) * static_cast<uint64_t>(B64)) /
             uint64_t(bm_u))
          : 0ull;

  uint64_t ws_off = 0ull;
  uint64_t hdr_off = 0ull, tiles_off = 0ull, po_off = 0ull, plse_off = 0ull;
  if (is_varlen != 0) {
    hdr_off = ws_off;
    ws_off = align_up_256(ws_off + sizeof(VarlenHeader));
    tiles_off = ws_off;
    ws_off = align_up_256(ws_off + max_varlen_tiles64 * sizeof(VarlenTileMeta));
  }
  if (num_splits > 1) {
    const uint64_t total_rows64 = static_cast<uint64_t>(T64) * static_cast<uint64_t>(H_q64);
    po_off = ws_off;
    ws_off = align_up_256(
        ws_off + total_rows64 * static_cast<uint64_t>(num_splits) * kHeadDim * sizeof(float));
    plse_off = ws_off;
    ws_off = align_up_256(ws_off + total_rows64 * static_cast<uint64_t>(num_splits) * sizeof(float));
  }

  VarlenHeader* varlen_hdr_ptr = nullptr;
  VarlenTileMeta* varlen_tiles_ptr = nullptr;
  float* partial_o_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (ws_off > 0ull) {
    TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), ws_off + 256ull);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t base = (raw_addr + 255ull) & ~uintptr_t(255ull);
    if (is_varlen != 0) {
      varlen_hdr_ptr = reinterpret_cast<VarlenHeader*>(base + hdr_off);
      varlen_tiles_ptr = reinterpret_cast<VarlenTileMeta*>(base + tiles_off);
    }
    if (num_splits > 1) {
      partial_o_ptr = reinterpret_cast<float*>(base + po_off);
      partial_lse_ptr = reinterpret_cast<float*>(base + plse_off);
    }
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t ps = static_cast<uint32_t>(page_size);
  int32_t ps_shift = -1;
  uint32_t ps_mask = 0u;
  if ((ps & (ps - 1u)) == 0u) {
    ps_shift = __builtin_ctz(ps);
    ps_mask = ps - 1u;
  }

  const int64_t k_tok_s = (cache_ps64 > 1) ? k_cache.stride(1) : 0LL;
  const int64_t k_head_s = (H_kv64 > 1) ? k_cache.stride(2) : 0LL;
  const int64_t v_tok_s = (cache_ps64 > 1) ? v_cache.stride(1) : 0LL;
  const int64_t v_head_s = (H_kv64 > 1) ? v_cache.stride(2) : 0LL;

  uint32_t tma_rows = (num_blocks64 > 0) ? select_tma_rows(ps) : 0u;
  CUtensorMap k_tmap{};
  CUtensorMap v_tmap{};
  if (tma_rows > 0u) {
    const bool ok_k = make_kv_tmap_4d_cached(
        k_tmap, k_cache.data_ptr(), num_blocks64, cache_ps64, H_kv64,
        k_head_s, k_tok_s, k_block_stride, tma_rows);
    const bool ok_v = ok_k && make_kv_tmap_4d_cached(
        v_tmap, v_cache.data_ptr(), num_blocks64, cache_ps64, H_kv64,
        v_head_s, v_tok_s, v_block_stride, tma_rows);
    if (!ok_v) {
      tma_rows = 0u;
    }
  }

  PagedGqaParams params{};
  params.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  params.k_cache = static_cast<const KvElemT*>(k_cache.data_ptr());
  params.v_cache = static_cast<const KvElemT*>(v_cache.data_ptr());
#if LAOYAO_PAGED_GQA_KV_FP8
  params.k_scale_ptr = k_scale_ptr;
  params.v_scale_ptr = v_scale_ptr;
  params.k_scale_val = static_cast<float>(k_scale_val);
  params.v_scale_val = static_cast<float>(v_scale_val);
#endif
  params.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
  params.cu_seqlens_q =
      (is_varlen != 0) ? static_cast<const int32_t*>(cu_seqlens_q.data_ptr()) : nullptr;
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  params.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  params.partial_o = partial_o_ptr;
  params.partial_lse = partial_lse_ptr;
  params.varlen_hdr = varlen_hdr_ptr;
  params.varlen_tiles = varlen_tiles_ptr;

  params.q_req_stride = q_req_s;
  params.q_tok_stride = q_tok_s;
  params.q_head_stride = q_head_s;
  params.k_block_stride = k_block_stride;
  params.k_tok_stride = k_tok_s;
  params.k_head_stride = k_head_s;
  params.v_block_stride = v_block_stride;
  params.v_tok_stride = v_tok_s;
  params.v_head_stride = v_head_s;
  params.bt_req_stride = block_table.stride(0);
  params.out_req_stride = out_req_s;
  params.out_tok_stride = out_tok_s;
  params.out_head_stride = out_head_s;
  params.lse_req_stride = lse_req_s;
  params.lse_tok_stride = lse_tok_s;
  params.lse_head_stride = lse_head_s;

  params.B = static_cast<uint32_t>(B64);
  params.T = static_cast<uint32_t>(T64);
  params.Q = static_cast<uint32_t>(Q64);
  params.H_q = static_cast<uint32_t>(H_q64);
  params.H_kv = static_cast<uint32_t>(H_kv64);
  params.gqa = static_cast<uint32_t>(gqa64);
  params.max_blocks = static_cast<uint32_t>(max_blk64);
  params.page_size = ps;
  params.page_size_shift = ps_shift;
  params.page_size_mask = ps_mask;
  params.tma_rows = tma_rows;
  params.sliding_window = (sliding_window > 0) ? sliding_window : 0;
  params.num_splits = static_cast<uint32_t>(num_splits);
  params.bm = bm_u;
  params.num_m_tiles = (is_varlen == 0) ? div_ceil_u32(params.Q * params.gqa, bm_u) : 0u;
  params.sm_scale_log2 = static_cast<float>(sm_scale * static_cast<double>(kLog2E));
  params.causal = (causal != 0) ? 1u : 0u;
  params.is_varlen = (is_varlen != 0) ? 1u : 0u;
  params.is_4d = is_4d ? 1u : 0u;

  cudaLaunchAttribute pdl_attr{};
  if (is_varlen != 0) {
    auto mcfg = make_launch_cfg(dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, stream, pdl_attr, true);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&mcfg, build_varlen_tiles_kernel, params));
    launch_stage1<true>(
        dev_id, k_tmap, v_tmap, params, static_cast<uint32_t>(max_varlen_tiles64), stream);
  } else {
    launch_stage1<false>(dev_id, k_tmap, v_tmap, params, params.B * params.num_m_tiles, stream);
  }

  if (params.num_splits > 1u) {
    const uint64_t total_rows = static_cast<uint64_t>(params.T) * static_cast<uint64_t>(params.H_q);
    const uint32_t reduce_blocks = static_cast<uint32_t>((total_rows + 3ull) / 4ull);
    auto rcfg = make_launch_cfg(
        dim3(reduce_blocks, 1u, 1u), dim3(kReduceThreads, 1u, 1u), 0, stream, pdl_attr, true);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, paged_gqa_split_reduce_kernel, params));
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunPagedGqaFwd);
