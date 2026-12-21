// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `dsa_fused_mqa_topk_paged`:
//   2-Stage PDL-Chained L2-Hot Thread-Private Zero-Sync Paged Decode/Verify MQA Indexer + Exact Top-K
//   + Optional Fused BF16 Q Quantization/Weight Folding + Optional Direct Physical MLA KV
//   Block-Table Remap & `valid_counts`.
//
// Compile-time specialization:
//   -DLAOYAO_DSA_MXFP4=0 : KVCacheFormat.FP8_E4M3 (132 B/tok block-planar: 64*128B E4M3 + 64*4B UE8M0x4|FP32)
//                          SM103 tcgen05.mma.cta_group::1.kind::f8f6f4 (M=128, N=kQ*32, K=32), SWIZZLE_128B
//   -DLAOYAO_DSA_MXFP4=1 : KVCacheFormat.MXFP4 (68 B/tok block-planar: 64*64B E2M1 + 64*4B UE8M0x4)
//                          SM103 tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X
//                          (M=128, N=kQ*32, K=64), SWIZZLE_64B + tcgen05.cp 32x128b.warpx4 TMEM scales
//
// Architecture (100% standalone SM103 AOT, zero JIT, zero libtorch, zero host sync, 100% CUDA Graph safe):
//   1. Production Fast Path (`H == 32`, `block_size == 64`, 16B-aligned `kv_cache` & pre-quantized `q`):
//      Macro-batched into L2-hot chunks (`<= 80 MiB` workspace, <= 512 reqs, Q tiled in chunks of `<= 8`):
//      - Optional Q Quant+Fold (`q_quant_fold_ws_kernel`, PDL, launched ONLY when `q` is BF16):
//          * Dedicated 1-token/CTA warp-level quantizer (MXFP4 128t / FP8 256t, ~2 us) writing
//            contiguous `(ws_q, ws_qsc, ws_w)` into L2-hot workspace, bit-exact with
//            `dsa_indexer_q_quant_fold` and PDL-chained into Stage 1.
//      - Stage 1 (`fused_mqa_paged_fast_kernel<kQ>`, kQ in 1..8, PDL):
//          * Pure peak SM103 Dual-Producer + UTCCP + BF16x2 `HFMA2` `tcgen05` engine with
//            `L2::evict_first` streaming KV TMA loads (preventing KV streaming from evicting L2-hot
//            scores!), short-request skip (`max valid_len <= top_k` -> 0 MMA), and ZERO `-inf`
//            tail clean writes.
//      - Stage 2 (PDL-chained L2-hot exact Top-K + inline MLA block-table remap, 0 stack, 0 spills):
//          * `fill_short_rows_only_kernel`: static short-context bypass (`max_k_cap <= top_k` -> 0 MMA).
//          * `topk_tp_exact_remap_kernel` (512t/CTA, 3 CTAs/SM = 444 concurrent CTAs): 4096-elem
//            sample -> 2x-unrolled `uint4` `__hge2` scan into bank-conflict-free thread-private
//            SMEM (ZERO ballots / shuffles / atomics during scan!) -> 1-pass direct 512-bin exact
//            histogram + zero-atomic prefix-sum emit + inline MLA remap + seamless 2-pass exact recovery.
//          * `topk_cluster_remap_kernel<kCS>` (`chunk_rows <= 64`, `CS in {2, 4, 8}`): portable
//            intra-GPC SM103 DSMEM cluster with inline MLA remap for small-batch full SM saturation.
//   2. General SM103 `tcgen05` Path (arbitrary `H >= 1`, `Q >= 1`, `block_size >= 1`, arbitrary strides/alignment):
//      - 1 CTA (128 threads) per `(b, q_idx)` row, exact 2-pass 256-bin coarse + fine BF16-ordered
//        radix Top-K + optional fused BF16 Q quant & inline MLA remap. Zero workspace!

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_DSA_MXFP4
#error "LAOYAO_DSA_MXFP4 must be defined (0 for fp8_e4m3, 1 for mxfp4)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsFp4 = (LAOYAO_DSA_MXFP4 != 0);
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kFastHeads = 32u;
constexpr uint32_t kFastPage = 64u;
constexpr uint32_t kTileK = 128u;
constexpr uint32_t kRowBytes = kIsFp4 ? (kHeadDim / 2u) : kHeadDim;  // 64 (MXFP4) or 128 (FP8)
constexpr uint32_t kEntryBytes = kRowBytes + 4u;                     // 68 (MXFP4) or 132 (FP8)
constexpr uint32_t kTileDataBytes = kTileK * kRowBytes;              // 8192 (MXFP4) or 16384 (FP8)
[[maybe_unused]] constexpr uint32_t kPageDataBytes = kFastPage * kRowBytes;           // 4096 (MXFP4) or 8192 (FP8)
[[maybe_unused]] constexpr uint32_t kPageScaleBytes = kFastPage * 4u;                 // 256
constexpr uint32_t kMaxChunkReqs = 512u;
constexpr uint32_t kClusterCacheBytes = 160u * 1024u;
constexpr uint32_t kClusterCacheCap = kClusterCacheBytes / sizeof(uint16_t); // 81920 BF16 keys
constexpr uint32_t kClusterTpSlots = 48u;                                    // 512 * 48 = 24576 slots (144 KiB <= 160 KiB union!)
[[maybe_unused]] constexpr uint32_t kTpSlots = 22u;                          // 512 * 22 = 11264 slots -> 3 CTAs/SM!
[[maybe_unused]] constexpr uint32_t kTpDirectCacheCap = 16384u;              // L <= 16384 direct SMEM cache (aliased in union!)
[[maybe_unused]] constexpr uint32_t kMaxFastTopK = 6144u;
constexpr uint64_t kMaxMacroBytes = 80ull * 1024ull * 1024ull;               // <= 80 MiB -> 100% L2-hot on B300
constexpr uint64_t kQWsPerRowBytes = 32ull * (128ull + 4ull + 4ull);         // upper bound FP8/MXFP4 Q scratch
[[maybe_unused]] constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kNonPow2Shift = 0xFFFFFFFFu;
constexpr uint32_t kGenThreads = 128u;

[[maybe_unused]] constexpr float kInvFp8Max = 1.0f / 448.0f;
[[maybe_unused]] constexpr float kInvMxfp4Max = 1.0f / 6.0f;
[[maybe_unused]] constexpr float kIdxQFp8Floor = 1.0e-10f;

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

// ---------------------------------------------------------------------------
// Compile-Time Fast Stage-1 Configuration (mirrors mqa_logits_paged.cu peak layout)
// ---------------------------------------------------------------------------

[[maybe_unused]] __host__ __device__ constexpr uint32_t next_pow2_u32(uint32_t x) {
  uint32_t p = 32u;
  while (p < x) p <<= 1;
  return p;
}

template <uint32_t kQ>
__host__ __device__ constexpr bool fast_split_n() {
  return kIsFp4 && (kQ >= 8u);
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_tok0() {
  return fast_split_n<kQ>() ? ((kQ + 1u) / 2u) : kQ;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_ctas_per_sm() {
  if constexpr (kIsFp4) {
    return (kQ <= 3u) ? 2u : 1u;
  } else {
    return (kQ <= 2u) ? 2u : 1u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_epi_wgs() {
  if constexpr (fast_ctas_per_sm<kQ>() == 2u) {
    return 1u;
  } else if constexpr (kIsFp4) {
    return (kQ == 4u || kQ == 8u) ? 3u : 2u;  // 3-WG (152r) Q=4,8; 2-WG non-split (224r) Q=5,6,7
  } else if constexpr (kQ <= 4u) {
    return 3u;
  } else {
    return 2u;  // FP8 Q=5..8: 2-WG 224r without Split-N
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_spec_warps() {
  return ((kIsFp4 && kQ >= 4u) || fast_epi_wgs<kQ>() == 3u) ? 4u : 2u;
}

template <uint32_t kQ>
__host__ __device__ constexpr bool fast_has_dual_prod() {
  return kIsFp4 && (kQ >= 4u);
}

template <uint32_t kQ>
__host__ __device__ constexpr bool fast_has_utccp_warp() {
  return kIsFp4 && (kQ >= 4u);
}

template <uint32_t kQ>
__host__ __device__ constexpr bool fast_use_reg_reconfig() {
  return fast_spec_warps<kQ>() == 4u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_math_regs() {
  return (fast_epi_wgs<kQ>() == 2u) ? 224u : 152u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_threads() {
  return (fast_epi_wgs<kQ>() * 4u + fast_spec_warps<kQ>()) * 32u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_stages() {
  if constexpr (kIsFp4) {
    if constexpr (kQ == 1u) return 11u;
    if constexpr (kQ <= 3u) return 10u;
    if constexpr (kQ == 4u) return 22u;
    if constexpr (kQ == 5u) return 21u;
    if constexpr (kQ == 6u) return 20u;
    if constexpr (kQ == 7u) return 12u;
    return 20u;
  } else {
    if constexpr (kQ == 1u) return 5u;
    if constexpr (kQ == 2u) return 4u;
    if constexpr (kQ == 3u) return 10u;
    if constexpr (kQ == 4u) return 10u;
    if constexpr (kQ <= 6u) return 9u;
    return 8u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_chunk_tiles() {
  return fast_split_n<kQ>() ? 12u : 1u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_acc_cols() {
  return fast_tok0<kQ>() * kFastHeads;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_accs() {
  return (fast_epi_wgs<kQ>() == 1u) ? 2u : fast_epi_wgs<kQ>();
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_sfb_chunks() {
  return fast_split_n<kQ>() ? 2u : (((kQ * kFastHeads) + 127u) / 128u);
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_tmem_cols() {
  constexpr uint32_t kAccTotal = fast_accs<kQ>() * fast_acc_cols<kQ>();
  if constexpr (kIsFp4) {
    constexpr uint32_t kSfaCols = 4u * fast_stages<kQ>();
    constexpr uint32_t kSfbCols = 4u * fast_sfb_chunks<kQ>();
    return next_pow2_u32(kAccTotal + kSfaCols + 2u * kSfbCols);
  } else {
    return next_pow2_u32(kAccTotal);
  }
}

// ---------------------------------------------------------------------------
// Host Workspace & Alignment Helpers (must match fused_mqa_topk_paged.py)
// ---------------------------------------------------------------------------

inline uint64_t align_up_16(uint64_t x) { return (x + 15ull) & ~15ull; }
inline uint64_t align_up_256(uint64_t x) { return (x + 255ull) & ~255ull; }

inline uint32_t compute_pow2_shift(uint32_t val) {
  if (val > 0u && (val & (val - 1u)) == 0u) {
    return static_cast<uint32_t>(__builtin_ctz(val));
  }
  return kNonPow2Shift;
}

inline uint32_t compute_macro_b(uint32_t B, uint32_t max_qc, uint32_t score_stride) {
  if (B == 0u) return 0u;
  const uint64_t bytes_per_req =
      uint64_t(max_qc) * (uint64_t(score_stride) * sizeof(uint16_t) + kQWsPerRowBytes);
  uint64_t mb = (bytes_per_req > 0ull) ? (kMaxMacroBytes / bytes_per_req) : uint64_t(B);
  if (mb < 1ull) mb = 1ull;
  if (mb > kMaxChunkReqs) mb = kMaxChunkReqs;
  if (mb > B) mb = B;
  return static_cast<uint32_t>(mb);
}

inline uint64_t compute_paged_workspace_bytes(
    uint32_t B, uint32_t Q_total, uint32_t max_num_blocks, uint32_t block_size, uint32_t top_k) {
  if (B == 0u || max_num_blocks == 0u || block_size == 0u) return 0ull;
  const uint64_t raw_max_k = uint64_t(max_num_blocks) * uint64_t(block_size);
  const uint32_t max_k_cap =
      (raw_max_k > 0x7FFFFFFFull) ? 0x7FFFFFFFu : static_cast<uint32_t>(raw_max_k);
  if (max_k_cap <= top_k) return 256ull;
  const uint32_t max_qc = (Q_total < 8u) ? Q_total : 8u;
  const uint32_t score_stride = static_cast<uint32_t>(align_up_16(max_k_cap));
  const uint32_t macro_b = compute_macro_b(B, max_qc, score_stride);
  const uint64_t rows = uint64_t(macro_b) * uint64_t(max_qc);
  const uint64_t score_bytes = align_up_256(rows * uint64_t(score_stride) * sizeof(uint16_t));
  const uint64_t q_bytes =
      align_up_256(rows * 32ull * 128ull) +
      align_up_256(rows * 32ull * 4ull) +
      align_up_256(rows * 32ull * 4ull);
  return score_bytes + q_bytes + 512ull;
}

enum Stage2Mode : uint32_t {
  kStage2Tp = 1u,
  kStage2Cluster2 = 2u,
  kStage2Cluster4 = 4u,
  kStage2Cluster8 = 8u,
};

inline Stage2Mode choose_stage2_mode(
    uint32_t chunk_rows, uint32_t max_k_cap, uint32_t top_k, uint32_t sm_count) {
  if (chunk_rows <= 64u && max_k_cap >= 8192u && max_k_cap > top_k) {
    if (chunk_rows * 8u <= sm_count && max_k_cap >= 32768u) return kStage2Cluster8;
    if (chunk_rows * 4u <= sm_count && (max_k_cap >= 16384u || chunk_rows <= 16u)) return kStage2Cluster4;
    if (chunk_rows * 2u <= sm_count && max_k_cap > 8192u) return kStage2Cluster2;
  }
  return kStage2Tp;
}

// ---------------------------------------------------------------------------
// Kernel Parameter Struct (100% dynamic strides & lengths)
// ---------------------------------------------------------------------------

struct PagedFusedParams {
  const uint8_t* q_u8;
  const __nv_bfloat16* q_bf16;
  const uint32_t* q_scales;
  const uint8_t* kv_cache;
  const void* weights;
  const int32_t* context_lens;
  const int32_t* per_token_lens;
  const int32_t* block_table;
  const int32_t* mla_block_table;
  int32_t* out_indices;
  int32_t* out_valid_counts;

  uint16_t* scores;               // [chunk_B * q_chunk, score_stride] raw BF16 (L2-hot workspace)
  uint8_t* ws_q;                  // [chunk_B * q_chunk, 32, kRowBytes] quantized Q scratch (BF16 q only)
  uint32_t* ws_qsc;               // [chunk_B * q_chunk, 32] MXFP4 Q scales scratch (BF16 q only)
  float* ws_w;                    // [chunk_B * q_chunk, 32] folded FP32 weights scratch (BF16 q only)

  int64_t q_stride_b;             // elements (bf16) or bytes (u8)
  int64_t q_stride_q;
  int64_t q_stride_h;
  int64_t qsc_stride_b;           // uint32 elements
  int64_t qsc_stride_q;
  int64_t block_stride_bytes;     // bytes
  int64_t w_stride_b;             // weight elements
  int64_t w_stride_q;
  int64_t ptl_row_stride;         // int32 elements
  int64_t bt_row_stride;          // int32 elements
  int64_t mla_bt_stride0;         // int32 elements
  int64_t mla_bt_stride1;         // int32 elements
  int64_t out_idx_stride;         // int32 elements

  uint32_t B;
  uint32_t req_base;              // Macro-batch start request index
  uint32_t chunk_B;               // Macro-batch request count (<= 512)
  uint32_t Q_total;
  uint32_t q_offset;
  uint32_t q_chunk;
  uint32_t H;
  uint32_t block_size;
  int32_t num_blocks;
  uint32_t max_num_blocks;
  uint32_t max_k_cap;
  uint32_t score_stride;          // aligned to 16 uint16_t (32 bytes)
  uint32_t top_k;
  uint32_t max_mla_blocks;
  uint32_t mla_block_size;
  uint32_t mla_bs_shift;
  uint32_t mla_bs_mask;
  float weight_scale;

  uint32_t q_is_bf16;
  uint32_t q_is_ws;               // 1 when Stage 1 reads quantized Q/scales/weights from workspace
  uint32_t q_bf16_16b_aligned;    // 1 when q_bf16 base & strides are 16B-aligned
  uint32_t weights_bf16;
  uint32_t mx_scale;
  uint32_t causal_verify;
  uint32_t use_per_token_lens;
  uint32_t has_mla_bt;
  uint32_t compact_to_front;
};

struct alignas(16) BinMatch {
  uint32_t bin;
  uint32_t above;
  uint32_t eq;
  uint32_t pad;
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX & Device Primitives
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pdl_wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger_secondary() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t bar_id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile(
      "barrier.cluster.arrive.aligned;\n\t"
      "barrier.cluster.wait.aligned;"
      ::: "memory");
}

__device__ __forceinline__ uint32_t dsmem_ld_u32(const uint32_t* local_ptr, uint32_t target_rank) {
  uint32_t out = 0u;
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
  return out;
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
}

__device__ __forceinline__ uint32_t get_lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %lanemask_lt;" : "=r"(m));
  return m;
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ uint32_t warp_inclusive_sum_u32(uint32_t val, uint32_t lane) {
#pragma unroll
  for (uint32_t off = 1u; off < 32u; off <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, val, static_cast<int>(off));
    if (lane >= off) val += up;
  }
  return val;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
  return __reduce_add_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_addr(uint32_t addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_cta_addr(uint32_t addr, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_MB_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra WAIT_MB_%=;\n\t"
      "}"
      ::"r"(addr), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  mbar_wait_cta_addr(to_shared(bar), parity);
}

__device__ __forceinline__ uint32_t ld_shared_volatile_u32(uint32_t addr) {
  uint32_t val;
  asm volatile("ld.volatile.shared::cta.u32 %0, [%1];" : "=r"(val) : "r"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
  uint64_t pol = 0ull;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void bulk_load_1d_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar, uint64_t l2_pol) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar)), "l"(l2_pol)
      : "memory");
}

__device__ __forceinline__ void tma_load_3d_evict_first(
    void* smem_dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2,
    uint64_t* bar, uint64_t l2_pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6;"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar)), "l"(l2_pol)
      : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_dst, const CUtensorMap* tmap,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tmem_alloc(uint32_t* dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(to_shared(dst)), "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               ::"r"(taddr), "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               ::"r"(to_shared(bar))
               : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tc_cp_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               ::"r"(taddr), "l"(sdesc)
               : "memory");
}

[[maybe_unused]] __device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

[[maybe_unused]] __device__ __forceinline__ uint64_t make_sw64_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (32ull << 32) | (1ull << 46) | (4ull << 61);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

[[maybe_unused]] __device__ __forceinline__ uint64_t make_scale_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (8ull << 32) | (1ull << 46);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_fp8_idesc(uint32_t n_dim) {
  return (1u << 4) | ((n_dim >> 3) << 17) | (8u << 24);
}

[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_mxf4_idesc(uint32_t n_dim, uint32_t kb) {
  const uint32_t sf = 2u * kb;
  return (1u << 7) | (1u << 10) | ((n_dim >> 3) << 17) | (1u << 23) | (8u << 24) | (sf << 29) | (sf << 4);
}

[[maybe_unused]] __device__ __forceinline__ void tc_mma_fp8(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tc_mma_mxf4(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc,
    uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
      "[%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}"
      ::"r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc),
        "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x32(uint32_t taddr, float (&r)[32]) {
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
      : "r"(taddr)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void transpose_scales_128(uint32_t* words, uint32_t lane) {
  const uint32_t v0 = words[lane];
  const uint32_t v1 = words[32u + lane];
  const uint32_t v2 = words[64u + lane];
  const uint32_t v3 = words[96u + lane];
  __syncwarp();
  *reinterpret_cast<uint4*>(words + lane * 4u) = make_uint4(v0, v1, v2, v3);
}

[[maybe_unused]] __device__ __forceinline__ float decode_fp8_k_scale(uint32_t raw_word, uint32_t mx_scale) {
  if (mx_scale != 0u) {
    const uint32_t e = raw_word & 0xFFu;
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(e << 23);
  }
  return __uint_as_float(raw_word);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint16_t bits;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
  return bits;
}

// Branchless NaN-safe order-preserving BF16 -> uint16_t key (bit-exact with topk_select.cu):
//   NaN / -inf -> 0; -0.0 -> 0x8000 (+0.0 ordered); negative flips all bits; positive sets bit 15.
__device__ __forceinline__ uint16_t bf16_bits_to_ordered(uint16_t bits) {
  const uint32_t b = bits;
  const uint32_t is_nan_or_ninf = ((b & 0x7FFFu) > 0x7F80u) | (b == 0xFF80u);
  const uint32_t nb = (b == 0x8000u) ? 0u : b;
  const uint32_t ord = nb ^ ((nb & 0x8000u) ? 0xFFFFu : 0x8000u);
  return static_cast<uint16_t>(is_nan_or_ninf ? 0u : ord);
}

__device__ __forceinline__ __nv_bfloat16 ordered_to_bf16(uint16_t key) {
  const uint16_t bits =
      (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
  return __ushort_as_bfloat16(bits);
}

// ---------------------------------------------------------------------------
// Quantization Helpers (bit-exact with dsa_indexer_q_quant_fold)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t load_u32_any(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
  }
  const uint32_t b0 = __ldg(ptr + 0);
  const uint32_t b1 = __ldg(ptr + 1);
  const uint32_t b2 = __ldg(ptr + 2);
  const uint32_t b3 = __ldg(ptr + 3);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint4 load_u128_any(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
  }
  return make_uint4(
      load_u32_any(ptr + 0), load_u32_any(ptr + 4),
      load_u32_any(ptr + 8), load_u32_any(ptr + 12));
}

__device__ __forceinline__ uint4 load_bf16x8_raw(const __nv_bfloat16* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(src));
  }
  uint4 out;
  __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = __ldg(src + i);
  return out;
}

__device__ __forceinline__ float bf16x8_amax(const uint4& raw) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const __nv_bfloat162 m0 = __hmax2(__habs2(b2[0]), __habs2(b2[1]));
  const __nv_bfloat162 m1 = __hmax2(__habs2(b2[2]), __habs2(b2[3]));
  const float2 f = __bfloat1622float2(__hmax2(m0, m1));
  return fmaxf(f.x, f.y);
}

__device__ __forceinline__ uint32_t ceil_log2_biased_exp(float d) {
  const uint32_t u = __float_as_uint(d);
  const uint32_t e = (u + 0x007FFFFFu) >> 23;
  return (e > 254u) ? 254u : e;
}

__device__ __forceinline__ float inv_pow2_from_exp(uint32_t e) {
  return (e < 254u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
}

[[maybe_unused]] __device__ __forceinline__ void mxfp4_group_scale(
    float amax, float& inv_scale, uint8_t& ue8m0) {
  const float floor_val = __uint_as_float(0x01C00000u);  // 6.0 * 2^-126 exact
  const float d = fmaxf(amax, floor_val) * kInvMxfp4Max;
  const uint32_t e = ceil_log2_biased_exp(d);
  inv_scale = inv_pow2_from_exp(e);
  ue8m0 = static_cast<uint8_t>(e);
}

[[maybe_unused]] __device__ __forceinline__ void ue8m0_fp8_scale_and_inv(
    float amax, float& scale, float& inv_scale) {
  const float d = fmaxf(amax, kIdxQFp8Floor) * kInvFp8Max;
  const uint32_t e = ceil_log2_biased_exp(d);
  scale = __uint_as_float(e << 23);
  inv_scale = inv_pow2_from_exp(e);
}

[[maybe_unused]] __device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t packed;
  asm(
      "{\n\t"
      ".reg .b8 tmp;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n\t"
      "cvt.u32.u8 %0, tmp;\n\t"
      "}"
      : "=r"(packed)
      : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(packed);
}

[[maybe_unused]] __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t pack_bf16x8_to_e2m1x8(const uint4& raw, float inv_scale) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);
  const float2 f2 = __bfloat1622float2(b2[2]);
  const float2 f3 = __bfloat1622float2(b2[3]);
  const uint32_t p0 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f0.x * inv_scale, f0.y * inv_scale));
  const uint32_t p1 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f1.x * inv_scale, f1.y * inv_scale));
  const uint32_t p2 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f2.x * inv_scale, f2.y * inv_scale));
  const uint32_t p3 = static_cast<uint32_t>(cvt_f32x2_to_e2m1x2(f3.x * inv_scale, f3.y * inv_scale));
  return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
}

[[maybe_unused]] __device__ __forceinline__ uint2 pack_bf16x8_to_e4m3x8(const uint4& raw, float inv_scale) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);
  const float2 f2 = __bfloat1622float2(b2[2]);
  const float2 f3 = __bfloat1622float2(b2[3]);
  const uint16_t q01 = cvt_f32x2_to_e4m3x2(f0.x * inv_scale, f0.y * inv_scale);
  const uint16_t q23 = cvt_f32x2_to_e4m3x2(f1.x * inv_scale, f1.y * inv_scale);
  const uint16_t q45 = cvt_f32x2_to_e4m3x2(f2.x * inv_scale, f2.y * inv_scale);
  const uint16_t q67 = cvt_f32x2_to_e4m3x2(f3.x * inv_scale, f3.y * inv_scale);
  return make_uint2(
      static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16),
      static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16));
}

// ---------------------------------------------------------------------------
// Weight Loaders, Length Helpers & Blackwell BF16x2 ReLU Head Reduction
// ---------------------------------------------------------------------------

__device__ __forceinline__ float load_weight_f32(
    const PagedFusedParams& p, uint32_t req, uint32_t q_idx, uint32_t head) {
  const int64_t off = int64_t(req) * p.w_stride_b + int64_t(q_idx) * p.w_stride_q + head;
  if (p.weights_bf16 != 0u) {
    const uint16_t raw = __ldg(static_cast<const uint16_t*>(p.weights) + off);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
  }
  return __ldg(static_cast<const float*>(p.weights) + off);
}

template <uint32_t kQ>
__device__ __forceinline__ void load_q_weights_bf16x2_to_smem(
    const PagedFusedParams& p, nv_bfloat162* __restrict__ sw_bf16,
    uint32_t q_req, uint32_t q_off, uint32_t lane) {
  const int64_t w_off0 =
      int64_t(q_req) * p.w_stride_b + int64_t(q_off) * p.w_stride_q + int64_t(lane);
  const int64_t w_sq = p.w_stride_q;
  if (p.weights_bf16 != 0u) {
    const uint16_t* wp = static_cast<const uint16_t*>(p.weights) + w_off0;
#pragma unroll
    for (uint32_t t = 0u; t < kQ; ++t) {
      const uint32_t w_even = static_cast<uint32_t>(__ldg(wp));
      const uint32_t w_odd = __shfl_xor_sync(0xFFFFFFFFu, w_even, 1);
      if ((lane & 1u) == 0u) {
        const uint32_t packed = w_even | (w_odd << 16);
        sw_bf16[t * 16u + (lane >> 1)] = *reinterpret_cast<const nv_bfloat162*>(&packed);
      }
      wp += w_sq;
    }
  } else {
    const float* wp = static_cast<const float*>(p.weights) + w_off0;
#pragma unroll
    for (uint32_t t = 0u; t < kQ; ++t) {
      const float w_even = __ldg(wp);
      const float w_odd = __shfl_xor_sync(0xFFFFFFFFu, w_even, 1);
      if ((lane & 1u) == 0u) {
        sw_bf16[t * 16u + (lane >> 1)] = __floats2bfloat162_rn(w_even, w_odd);
      }
      wp += w_sq;
    }
  }
}

__device__ __forceinline__ nv_bfloat162 cvt_relu_bf16x2_f32(float lo, float hi) {
  uint32_t packed;
  asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
  return *reinterpret_cast<const nv_bfloat162*>(&packed);
}

__device__ __forceinline__ void cvt_32_f32_to_bf16x2(const float (&d)[32], nv_bfloat162 (&out16)[16]) {
#pragma unroll
  for (uint32_t j = 0u; j < 16u; ++j) {
    out16[j] = cvt_relu_bf16x2_f32(d[2u * j], d[2u * j + 1u]);
  }
}

__device__ __forceinline__ nv_bfloat16 finish_4_bf16x2(
    nv_bfloat162 s0, nv_bfloat162 s1, nv_bfloat162 s2, nv_bfloat162 s3) {
  const nv_bfloat162 sum = __hadd2_rn(__hadd2_rn(s0, s1), __hadd2_rn(s2, s3));
  return __hadd_rn(__low2bfloat16(sum), __high2bfloat16(sum));
}

[[maybe_unused]] __device__ __forceinline__ nv_bfloat16 reduce_16_bf16x2_reg(
    const nv_bfloat162 (&r)[16], const nv_bfloat162* w_bf16, nv_bfloat162 z0) {
  nv_bfloat162 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma unroll
  for (uint32_t p = 0u; p < 16u; p += 4u) {
    s0 = __hfma2(r[p + 0u], w_bf16[p + 0u], s0);
    s1 = __hfma2(r[p + 1u], w_bf16[p + 1u], s1);
    s2 = __hfma2(r[p + 2u], w_bf16[p + 2u], s2);
    s3 = __hfma2(r[p + 3u], w_bf16[p + 3u], s3);
  }
  return finish_4_bf16x2(s0, s1, s2, s3);
}

__device__ __forceinline__ nv_bfloat16 reduce_32_heads_relu_reg_bf16(
    const float (&d)[32], const nv_bfloat162* w_bf16, nv_bfloat162 z0) {
  nv_bfloat162 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma unroll
  for (uint32_t h = 0u; h < 32u; h += 8u) {
    const uint32_t p = h >> 1;
    s0 = __hfma2(cvt_relu_bf16x2_f32(d[h + 0u], d[h + 1u]), w_bf16[p + 0u], s0);
    s1 = __hfma2(cvt_relu_bf16x2_f32(d[h + 2u], d[h + 3u]), w_bf16[p + 1u], s1);
    s2 = __hfma2(cvt_relu_bf16x2_f32(d[h + 4u], d[h + 5u]), w_bf16[p + 2u], s2);
    s3 = __hfma2(cvt_relu_bf16x2_f32(d[h + 6u], d[h + 7u]), w_bf16[p + 3u], s3);
  }
  return finish_4_bf16x2(s0, s1, s2, s3);
}

[[maybe_unused]] __device__ __forceinline__ nv_bfloat16 reduce_32_heads_relu_smem_bf16_packed(
    const float (&d)[32], const uint4* __restrict__ w_u4, nv_bfloat162 z0) {
  nv_bfloat162 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma unroll
  for (uint32_t g = 0u; g < 4u; ++g) {
    const uint32_t h = g * 8u;
    const uint4 wv = w_u4[g];
    s0 = __hfma2(cvt_relu_bf16x2_f32(d[h + 0u], d[h + 1u]), *reinterpret_cast<const nv_bfloat162*>(&wv.x), s0);
    s1 = __hfma2(cvt_relu_bf16x2_f32(d[h + 2u], d[h + 3u]), *reinterpret_cast<const nv_bfloat162*>(&wv.y), s1);
    s2 = __hfma2(cvt_relu_bf16x2_f32(d[h + 4u], d[h + 5u]), *reinterpret_cast<const nv_bfloat162*>(&wv.z), s2);
    s3 = __hfma2(cvt_relu_bf16x2_f32(d[h + 6u], d[h + 7u]), *reinterpret_cast<const nv_bfloat162*>(&wv.w), s3);
  }
  return finish_4_bf16x2(s0, s1, s2, s3);
}

__device__ __forceinline__ uint32_t get_token_valid_len(
    const PagedFusedParams& p, uint32_t req, uint32_t q_idx) {
  int32_t vlen = 0;
  if (p.use_per_token_lens != 0u) {
    vlen = __ldg(p.per_token_lens + int64_t(req) * p.ptl_row_stride + q_idx);
  } else {
    const int32_t ctx = __ldg(p.context_lens + req);
    vlen = (p.causal_verify != 0u)
        ? (ctx - static_cast<int32_t>(p.Q_total) + 1 + static_cast<int32_t>(q_idx))
        : ctx;
  }
  if (vlen < 0) return 0u;
  const uint32_t u = static_cast<uint32_t>(vlen);
  return (u > p.max_k_cap) ? p.max_k_cap : u;
}

__device__ __forceinline__ uint32_t get_request_chunk_tiles(const PagedFusedParams& p, uint32_t req) {
  uint32_t chunk_max = 0u;
  if (p.use_per_token_lens != 0u) {
    const int32_t* row = p.per_token_lens + int64_t(req) * p.ptl_row_stride;
    for (uint32_t r = 0u; r < p.q_chunk; ++r) {
      const int32_t v = __ldg(row + p.q_offset + r);
      if (v > 0 && static_cast<uint32_t>(v) > chunk_max) chunk_max = static_cast<uint32_t>(v);
    }
  } else {
    const int32_t ctx = __ldg(p.context_lens + req);
    int32_t cm = (ctx > 0) ? ctx : 0;
    if (p.causal_verify != 0u) {
      const int32_t last_q = static_cast<int32_t>(p.q_offset + p.q_chunk - 1u);
      const int32_t c = ctx - static_cast<int32_t>(p.Q_total) + 1 + last_q;
      cm = (c > 0) ? c : 0;
    }
    chunk_max = static_cast<uint32_t>(cm);
  }
  if (chunk_max > p.max_k_cap) chunk_max = p.max_k_cap;
  // Short-request bypass: when ALL tokens in this Q-chunk have valid_len <= top_k, skip all MMA!
  if (chunk_max <= p.top_k) return 0u;
  return (chunk_max + kTileK - 1u) >> 7;
}

__device__ __forceinline__ uint32_t binary_search_request(
    const int32_t* __restrict__ sStart, uint32_t num_reqs, uint32_t g) {
  uint32_t lo = 0u;
  uint32_t hi = num_reqs;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (static_cast<uint32_t>(sStart[mid + 1u]) > g) hi = mid;
    else lo = mid + 1u;
  }
  return lo;
}

__device__ __forceinline__ void next_work_item(
    const int32_t* __restrict__ sStart, uint32_t num_reqs, uint32_t hi,
    uint32_t& g, uint32_t& r, uint32_t& out_req_local, uint32_t& out_k0, uint32_t& out_ntile) {
  const uint32_t r_end = static_cast<uint32_t>(sStart[r + 1u]);
  const uint32_t bound = (hi < r_end) ? hi : r_end;
  out_ntile = bound - g;
  out_k0 = (g - static_cast<uint32_t>(sStart[r])) * kTileK;
  out_req_local = r;
  g += out_ntile;
  while (r < num_reqs && static_cast<uint32_t>(sStart[r + 1u]) <= g) ++r;
}

__device__ __forceinline__ void next_work_item_reg(
    uint32_t s_beg_lane, uint32_t s_end_lane, uint32_t chunk_B, uint32_t lane, uint32_t hi,
    uint32_t& g, uint32_t& out_req_local, uint32_t& out_k0, uint32_t& out_ntile) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, (lane < chunk_B) && (s_end_lane > g));
  const uint32_t r = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
  const uint32_t r_beg = __shfl_sync(0xFFFFFFFFu, s_beg_lane, static_cast<int>(r));
  const uint32_t r_end = __shfl_sync(0xFFFFFFFFu, s_end_lane, static_cast<int>(r));
  const uint32_t bound = (hi < r_end) ? hi : r_end;
  out_ntile = bound - g;
  out_k0 = (g - r_beg) * kTileK;
  out_req_local = r;
  g += out_ntile;
}

// Inline logical -> physical MLA KV index remap (matches sparse_mla_index_remap bit-for-bit).
__device__ __forceinline__ int32_t remap_logical_tok(
    const PagedFusedParams& p, const int32_t* mla_bt_row, int32_t logical_idx, bool& is_valid) {
  if (logical_idx < 0) {
    is_valid = false;
    return -1;
  }
  const uint32_t u = static_cast<uint32_t>(logical_idx);
  uint32_t blk, off;
  if (p.mla_bs_shift != kNonPow2Shift) {
    blk = u >> p.mla_bs_shift;
    off = u & p.mla_bs_mask;
  } else {
    blk = u / p.mla_block_size;
    off = u - blk * p.mla_block_size;
  }
  if (blk >= p.max_mla_blocks) {
    is_valid = false;
    return -1;
  }
  const int32_t phys_blk = __ldg(mla_bt_row + int64_t(blk) * p.mla_bt_stride1);
  if (phys_blk < 0) {
    is_valid = false;
    return -1;
  }
  is_valid = true;
  return static_cast<int32_t>(uint32_t(phys_blk) * p.mla_block_size + off);
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Dedicated Fast PDL-Chained Q Quantization & Weight Folding Kernel (~1.5-2 us)
//   Launched ONLY when `q` is BF16; writes contiguous L2-hot `(ws_q, ws_qsc, ws_w)`
//   matching `dsa_indexer_q_quant_fold` bit-for-bit, 0 spills, 1 CTA = 1 token (32 heads).
// ---------------------------------------------------------------------------

constexpr uint32_t kQQuantThreads = kIsFp4 ? 128u : 256u;

__global__ void __launch_bounds__(kQQuantThreads, kIsFp4 ? 12 : 6)
    q_quant_fold_ws_kernel(const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  pdl_wait_primary();

  const uint32_t tok_l = blockIdx.x;
  const uint32_t total_toks = p.chunk_B * p.q_chunk;
  if (tok_l >= total_toks) {
    pdl_trigger_secondary();
    return;
  }

  const uint32_t req_l = tok_l / p.q_chunk;
  const uint32_t tq = tok_l - req_l * p.q_chunk;
  const uint32_t req_abs = p.req_base + req_l;
  const uint32_t q_abs = p.q_offset + tq;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const bool fast_aligned = (p.q_bf16_16b_aligned != 0u);
  const __nv_bfloat16* const q_tok =
      p.q_bf16 + int64_t(req_abs) * p.q_stride_b + int64_t(q_abs) * p.q_stride_q;

  if constexpr (kIsFp4) {
    // 4 warps x 8 heads/warp = 32 heads (1 thread = 1 full 32-elem MXFP4 group).
    const uint32_t head = wid * 8u + (lane >> 2);
    const uint32_t grp = lane & 3u;
    const __nv_bfloat16* const qp = q_tok + int64_t(head) * p.q_stride_h + int64_t(grp) * 32;

    uint4 r0, r1, r2, r3;
    if (fast_aligned) {
      const uint4* q4 = reinterpret_cast<const uint4*>(qp);
      r0 = q4[0]; r1 = q4[1]; r2 = q4[2]; r3 = q4[3];
    } else {
      r0 = load_bf16x8_raw(qp + 0);
      r1 = load_bf16x8_raw(qp + 8);
      r2 = load_bf16x8_raw(qp + 16);
      r3 = load_bf16x8_raw(qp + 24);
    }

    const float amax = fmaxf(fmaxf(bf16x8_amax(r0), bf16x8_amax(r1)),
                             fmaxf(bf16x8_amax(r2), bf16x8_amax(r3)));
    float inv_scale;
    uint8_t ue8m0;
    mxfp4_group_scale(amax, inv_scale, ue8m0);

    const uint4 out_u4 = make_uint4(
        pack_bf16x8_to_e2m1x8(r0, inv_scale),
        pack_bf16x8_to_e2m1x8(r1, inv_scale),
        pack_bf16x8_to_e2m1x8(r2, inv_scale),
        pack_bf16x8_to_e2m1x8(r3, inv_scale));
    const int64_t out_row = int64_t(tok_l) * 32 + int64_t(head);
    reinterpret_cast<uint4*>(p.ws_q + out_row * 64)[grp] = out_u4;
    reinterpret_cast<uint8_t*>(p.ws_qsc)[out_row * 4 + int64_t(grp)] = ue8m0;

    if (lane < 8u) {
      const uint32_t wh = wid * 8u + lane;
      p.ws_w[int64_t(tok_l) * 32 + int64_t(wh)] =
          load_weight_f32(p, req_abs, q_abs, wh) * p.weight_scale;
    }
  } else {
    // 8 warps x 4 heads/warp = 32 heads (8 lanes/head, 16 BF16 elems/lane).
    const uint32_t head = wid * 4u + (lane >> 3);
    const uint32_t l_in_h = lane & 7u;
    const __nv_bfloat16* const qp = q_tok + int64_t(head) * p.q_stride_h + int64_t(l_in_h) * 16;

    uint4 r0, r1;
    if (fast_aligned) {
      const uint4* q4 = reinterpret_cast<const uint4*>(qp);
      r0 = q4[0]; r1 = q4[1];
    } else {
      r0 = load_bf16x8_raw(qp + 0);
      r1 = load_bf16x8_raw(qp + 8);
    }

    float amax = fmaxf(bf16x8_amax(r0), bf16x8_amax(r1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));

    float scale, inv_scale;
    ue8m0_fp8_scale_and_inv(amax, scale, inv_scale);

    const uint2 lo = pack_bf16x8_to_e4m3x8(r0, inv_scale);
    const uint2 hi = pack_bf16x8_to_e4m3x8(r1, inv_scale);
    const int64_t out_row = int64_t(tok_l) * 32 + int64_t(head);
    reinterpret_cast<uint4*>(p.ws_q + out_row * 128)[l_in_h] = make_uint4(lo.x, lo.y, hi.x, hi.y);

    const float h_scale = __shfl_sync(0xFFFFFFFFu, scale, static_cast<int>((lane & 3u) * 8u));
    if (lane < 4u) {
      const uint32_t wh = wid * 4u + lane;
      p.ws_w[int64_t(tok_l) * 32 + int64_t(wh)] =
          (load_weight_f32(p, req_abs, q_abs, wh) * h_scale) * p.weight_scale;
    }
  }

  __syncthreads();
  if (threadIdx.x == 0u) pdl_trigger_secondary();
#else
  (void)p;
  __trap();
#endif
}

__global__ void __launch_bounds__(256u, 4) fill_empty_topk_kernel(
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_valid_counts,
    int64_t out_stride,
    uint32_t total_rows,
    uint32_t top_k) {
  const uint32_t row = blockIdx.x;
  if (row >= total_rows) return;
  int32_t* const out_row = out_indices + int64_t(row) * out_stride;
  for (uint32_t c = threadIdx.x; c < top_k; c += 256u) out_row[c] = -1;
  if (threadIdx.x == 0u) out_valid_counts[row] = 0;
}

// ---------------------------------------------------------------------------
// Stage 1: Peak SM103 tcgen05 Paged MQA BF16x2 Scorer
//   - Zero SMEM/global histogram overhead, zero `-inf` tail writes, `L2::evict_first` KV TMA!
// ---------------------------------------------------------------------------

template <uint32_t kQ>
struct alignas(1024) FastMqaSmem {
  static constexpr uint32_t kN = kQ * kFastHeads;
  static constexpr uint32_t kStages = fast_stages<kQ>();
  static constexpr uint32_t kAccs = fast_accs<kQ>();
  static constexpr uint32_t kSfbChunks = fast_sfb_chunks<kQ>();
  static constexpr uint32_t kBStageBytes = kN * kRowBytes;
  static constexpr bool kHasUtccp = fast_has_utccp_warp<kQ>();

  alignas(1024) uint8_t sA[kStages * kTileDataBytes];
  alignas(1024) uint8_t sB[2u * kBStageBytes];
  alignas(128) uint32_t sSc[kStages * kTileK];
  alignas(128) uint32_t sQsc[kIsFp4 ? (2u * kSfbChunks * 128u) : 4u];
  alignas(16) nv_bfloat162 sW[2u * (kN / 2u)];
  alignas(16) uint32_t sEnd[2u * 8u];
  alignas(16) int32_t sStart[kMaxChunkReqs + 1u];
  alignas(8) uint64_t kv_full[kStages];
  alignas(8) uint64_t kv_empty[kStages];
  alignas(8) uint64_t kv_sf_full[kHasUtccp ? kStages : 1u];
  alignas(8) uint64_t sc_empty[kIsFp4 ? 1u : kStages];
  alignas(8) uint64_t q_full[2u];
  alignas(8) uint64_t q_empty[2u];
  alignas(8) uint64_t q_sf_full[kHasUtccp ? 2u : 1u];
  alignas(8) uint64_t acc_full[kAccs];
  alignas(8) uint64_t acc_empty[kAccs];
  uint32_t tmem_base;
  uint32_t zero_u32;
};

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kQ, uint32_t kTokCount>
__device__ __forceinline__ void fast_mqa_epilogue_pass(
    FastMqaSmem<kQ>& smem,
    const PagedFusedParams& p,
    uint32_t tmem,
    uint32_t my_acc,
    uint32_t warp_in_wg,
    uint32_t lt,
    uint32_t req_l,
    uint32_t tok_lo,
    uint32_t k0,
    uint32_t ntile,
    uint32_t qs,
    uint32_t& kv_stage,
    uint32_t& acc_turn,
    uint32_t& epi_acc_phases) {
  constexpr uint32_t kN = kQ * kFastHeads;
  constexpr uint32_t kStages = fast_stages<kQ>();
  constexpr uint32_t kAccCols = fast_acc_cols<kQ>();
  constexpr uint32_t kEpiWgs = fast_epi_wgs<kQ>();
  constexpr bool kSingleWg = (kEpiWgs == 1u);
  constexpr bool kBigRegBudget = fast_use_reg_reconfig<kQ>() && (fast_math_regs<kQ>() >= 224u);
  constexpr bool kBf16FourTail = kIsFp4 && kBigRegBudget && (kTokCount == 5u || kTokCount == 6u);
  constexpr bool kBf16TwoTail =
      (kTokCount >= 3u) && !kBf16FourTail && kBigRegBudget && (kIsFp4 ? (kTokCount <= 7u) : (kTokCount <= 6u));
  constexpr uint32_t kRegBf16Tokens = kBigRegBudget
      ? ((kIsFp4 || kTokCount <= 6u) ? kTokCount : 4u)
      : ((kTokCount <= 3u) ? kTokCount : ((kIsFp4 && !fast_split_n<kQ>()) ? 4u : (kIsFp4 ? 3u : 2u)));
  constexpr uint32_t kStep = kEpiWgs;
  constexpr uint32_t kStepK = kStep * kTileK;

  const uint32_t dp_base_fixed = (tmem + my_acc * kAccCols) + ((warp_in_wg * 32u) << 16);
  const uint32_t acc_full_base = to_shared(smem.acc_full);
  const uint32_t acc_empty_base = to_shared(smem.acc_empty);
  uint32_t acc_full_fixed = acc_full_base + my_acc * 8u;
  uint32_t acc_empty_fixed = acc_empty_base + my_acc * 8u;
  [[maybe_unused]] const uint32_t sc_empty_base = to_shared(smem.sc_empty);
  uint32_t zero_addr = to_shared(&smem.zero_u32);
  if constexpr (kBigRegBudget) {
    asm volatile("" : "+r"(acc_full_fixed), "+r"(acc_empty_fixed), "+r"(zero_addr));
  }

  uint32_t u_min_end = p.max_k_cap;
#pragma unroll
  for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
    const uint32_t e = smem.sEnd[qs * 8u + tok_lo + ti];
    if (e < u_min_end) u_min_end = e;
  }

  const uint32_t t0 = kSingleWg
      ? 0u
      : ((my_acc >= acc_turn) ? (my_acc - acc_turn) : (my_acc + kEpiWgs - acc_turn));
  [[maybe_unused]] uint32_t st = kv_stage + t0;
  if constexpr (!kIsFp4) {
    if (st >= kStages) st -= kStages;
  }

  const uint32_t local_row0 = req_l * kQ + tok_lo;
  const int64_t sc_stride = static_cast<int64_t>(p.score_stride);
  uint32_t tile_k_base = k0 + t0 * kTileK;
  uint32_t my_phase = (epi_acc_phases >> my_acc) & 1u;

  const uint4* sw_bf16_base = reinterpret_cast<const uint4*>(&smem.sW[qs * (kN / 2u)]) + tok_lo * 4u;
  nv_bfloat162 w_bf16[(kRegBf16Tokens > 0u) ? kRegBf16Tokens : 1u][16u];
  if constexpr (kRegBf16Tokens > 0u) {
#pragma unroll
    for (uint32_t ti = 0u; ti < kRegBf16Tokens; ++ti) {
#pragma unroll
      for (uint32_t g = 0u; g < 4u; ++g) {
        const uint4 v = sw_bf16_base[ti * 4u + g];
        w_bf16[ti][4u * g + 0u] = *reinterpret_cast<const nv_bfloat162*>(&v.x);
        w_bf16[ti][4u * g + 1u] = *reinterpret_cast<const nv_bfloat162*>(&v.y);
        w_bf16[ti][4u * g + 2u] = *reinterpret_cast<const nv_bfloat162*>(&v.z);
        w_bf16[ti][4u * g + 3u] = *reinterpret_cast<const nv_bfloat162*>(&v.w);
      }
    }
  }

  uint16_t* out_bf16_ptr = p.scores + int64_t(local_row0) * sc_stride + int64_t(tile_k_base + lt);

  auto wait_tile_acc = [&](uint32_t& out_acc_empty_addr) -> uint32_t {
    if constexpr (kSingleWg) {
      const uint32_t cur_acc = acc_turn;
      mbar_wait_cta_addr(acc_full_base + cur_acc * 8u, (epi_acc_phases >> cur_acc) & 1u);
      epi_acc_phases ^= (1u << cur_acc);
      acc_turn ^= 1u;
      out_acc_empty_addr = acc_empty_base + cur_acc * 8u;
      return cur_acc;
    } else {
      mbar_wait_cta_addr(acc_full_fixed, my_phase);
      my_phase ^= 1u;
      out_acc_empty_addr = acc_empty_fixed;
      return my_acc;
    }
  };

  for (uint32_t t = t0; t < ntile; t += kStep) {
    uint32_t cur_empty_addr = 0u;
    const uint32_t cur_acc = wait_tile_acc(cur_empty_addr);
    const uint32_t dp_base = kSingleWg
        ? ((tmem + cur_acc * kAccCols) + ((warp_in_wg * 32u) << 16))
        : dp_base_fixed;
    __syncwarp();
    tc_fence_after();

    [[maybe_unused]] float kscale = 1.0f;
    if constexpr (!kIsFp4) {
      const uint32_t raw_sc = smem.sSc[st * kTileK + lt];
      fence_proxy_async_shared();
      __syncwarp();
      if (elect_one()) mbar_arrive_addr(sc_empty_base + st * 8u);
      kscale = decode_fp8_k_scale(raw_sc, p.mx_scale);
    }

    uint16_t bits[kTokCount];
    auto pack_bf16 = [&](nv_bfloat16 bval) -> uint16_t {
      if constexpr (kIsFp4) {
        return *reinterpret_cast<const uint16_t*>(&bval);
      } else {
        return f32_to_bf16_bits(__bfloat162float(bval) * kscale);
      }
    };

    if constexpr (kTokCount == 1u) {
      float d[32];
      tc_ld_32x32b_x32(dp_base, d);
      tc_wait_ld();
      tc_fence_before();
      mbar_arrive_addr(cur_empty_addr);
      const uint32_t zb = ld_shared_volatile_u32(zero_addr);
      const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
      bits[0] = pack_bf16(reduce_32_heads_relu_reg_bf16(d, w_bf16[0], z0));
    } else if constexpr (kTokCount == 2u) {
      float d0[32], d1[32];
      tc_ld_32x32b_x32(dp_base, d0);
      tc_ld_32x32b_x32(dp_base + kFastHeads, d1);
      tc_wait_ld();
      tc_fence_before();
      mbar_arrive_addr(cur_empty_addr);
      const uint32_t zb = ld_shared_volatile_u32(zero_addr);
      const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
      bits[0] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[0], z0));
      bits[1] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[1], z0));
    } else if constexpr (kBf16FourTail) {
      constexpr uint32_t kHead = kTokCount - 4u;
      float d0[32], d1[32];
      nv_bfloat162 r_mid0[16], r_mid1[16], r_mid2[16];
      const nv_bfloat162 zero_init = __floats2bfloat162_rn(0.0f, 0.0f);
      if constexpr (kHead == 1u) {
        tc_ld_32x32b_x32(dp_base, d0);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + kFastHeads, d1);
        bits[0] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[0], zero_init));
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 2u * kFastHeads, d0);
        cvt_32_f32_to_bf16x2(d1, r_mid0);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 3u * kFastHeads, d1);
        cvt_32_f32_to_bf16x2(d0, r_mid1);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 4u * kFastHeads, d0);
        cvt_32_f32_to_bf16x2(d1, r_mid2);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const uint32_t zb = ld_shared_volatile_u32(zero_addr);
        const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
        bits[1] = pack_bf16(reduce_16_bf16x2_reg(r_mid0, w_bf16[1], z0));
        bits[2] = pack_bf16(reduce_16_bf16x2_reg(r_mid1, w_bf16[2], z0));
        bits[3] = pack_bf16(reduce_16_bf16x2_reg(r_mid2, w_bf16[3], z0));
        bits[4] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[4], z0));
      } else {
        tc_ld_32x32b_x32(dp_base, d0);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + kFastHeads, d1);
        bits[0] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[0], zero_init));
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 2u * kFastHeads, d0);
        bits[1] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[1], zero_init));
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 3u * kFastHeads, d1);
        cvt_32_f32_to_bf16x2(d0, r_mid0);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 4u * kFastHeads, d0);
        cvt_32_f32_to_bf16x2(d1, r_mid1);
        tc_wait_ld();
        tc_ld_32x32b_x32(dp_base + 5u * kFastHeads, d1);
        cvt_32_f32_to_bf16x2(d0, r_mid2);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const uint32_t zb = ld_shared_volatile_u32(zero_addr);
        const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
        bits[2] = pack_bf16(reduce_16_bf16x2_reg(r_mid0, w_bf16[2], z0));
        bits[3] = pack_bf16(reduce_16_bf16x2_reg(r_mid1, w_bf16[3], z0));
        bits[4] = pack_bf16(reduce_16_bf16x2_reg(r_mid2, w_bf16[4], z0));
        bits[5] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[5], z0));
      }
    } else if constexpr (kBf16TwoTail) {
      float d0[32], d1[32];
      const nv_bfloat162 zero_init = __floats2bfloat162_rn(0.0f, 0.0f);
      tc_ld_32x32b_x32(dp_base, d0);
      tc_wait_ld();
#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount - 2u; ++ti) {
        if ((ti & 1u) == 0u) {
          tc_ld_32x32b_x32(dp_base + (ti + 1u) * kFastHeads, d1);
          bits[ti] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[ti], zero_init));
        } else {
          tc_ld_32x32b_x32(dp_base + (ti + 1u) * kFastHeads, d0);
          bits[ti] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[ti], zero_init));
        }
        tc_wait_ld();
      }
      if constexpr (((kTokCount - 2u) & 1u) == 0u) {
        tc_ld_32x32b_x32(dp_base + (kTokCount - 1u) * kFastHeads, d1);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const uint32_t zb = ld_shared_volatile_u32(zero_addr);
        const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
        bits[kTokCount - 2u] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[kTokCount - 2u], z0));
        bits[kTokCount - 1u] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[kTokCount - 1u], z0));
      } else {
        tc_ld_32x32b_x32(dp_base + (kTokCount - 1u) * kFastHeads, d0);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const uint32_t zb = ld_shared_volatile_u32(zero_addr);
        const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
        bits[kTokCount - 2u] = pack_bf16(reduce_32_heads_relu_reg_bf16(d1, w_bf16[kTokCount - 2u], z0));
        bits[kTokCount - 1u] = pack_bf16(reduce_32_heads_relu_reg_bf16(d0, w_bf16[kTokCount - 1u], z0));
      }
    } else {
      float d[32];
      const nv_bfloat162 zero_init = __floats2bfloat162_rn(0.0f, 0.0f);
      auto reduce_flex = [&](uint32_t ti, const float (&dv)[32], nv_bfloat162 z0) -> uint16_t {
        if constexpr (kRegBf16Tokens == kTokCount) {
          return pack_bf16(reduce_32_heads_relu_reg_bf16(dv, w_bf16[ti], z0));
        } else if constexpr (kRegBf16Tokens > 0u) {
          if (ti < kRegBf16Tokens) return pack_bf16(reduce_32_heads_relu_reg_bf16(dv, w_bf16[ti], z0));
          return pack_bf16(reduce_32_heads_relu_smem_bf16_packed(dv, sw_bf16_base + ti * 4u, z0));
        } else {
          return pack_bf16(reduce_32_heads_relu_smem_bf16_packed(dv, sw_bf16_base + ti * 4u, z0));
        }
      };
#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
        tc_ld_32x32b_x32(dp_base + ti * kFastHeads, d);
        tc_wait_ld();
        if (ti + 1u == kTokCount) {
          tc_fence_before();
          mbar_arrive_addr(cur_empty_addr);
          const uint32_t zb = ld_shared_volatile_u32(zero_addr);
          const nv_bfloat162 z0 = *reinterpret_cast<const nv_bfloat162*>(&zb);
          bits[ti] = reduce_flex(ti, d, z0);
        } else {
          bits[ti] = reduce_flex(ti, d, zero_init);
        }
      }
    }

    // Pure L2-hot writeback store (zero `-inf` clean writes, zero overhead over mqa_logits_paged!).
    if (tile_k_base + kTileK <= u_min_end) {
      uint16_t* cur_out = out_bf16_ptr;
#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
        *cur_out = bits[ti];
        cur_out += sc_stride;
      }
    } else {
      const uint32_t key = tile_k_base + lt;
      uint16_t* cur_out = out_bf16_ptr;
#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
        if (key < smem.sEnd[qs * 8u + tok_lo + ti]) *cur_out = bits[ti];
        cur_out += sc_stride;
      }
    }

    tile_k_base += kStepK;
    out_bf16_ptr += kStepK;
    if constexpr (!kIsFp4) {
      st += kStep;
      if (st >= kStages) st -= kStages;
    }
  }

  if constexpr (!kSingleWg) {
    epi_acc_phases = (epi_acc_phases & ~(1u << my_acc)) | (my_phase << my_acc);
  }
  if constexpr (!kIsFp4) {
    kv_stage = (kv_stage + ntile) % kStages;
  }
  if constexpr (!kSingleWg) {
    acc_turn = (acc_turn + ntile) % kEpiWgs;
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kQ>
__global__ void __launch_bounds__(fast_threads<kQ>(), fast_ctas_per_sm<kQ>()) fused_mqa_paged_fast_kernel(
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = FastMqaSmem<kQ>;
  static_assert(sizeof(S) * fast_ctas_per_sm<kQ>() <= kSmemBudget, "FastMqaSmem exceeds SM103 budget");
  extern __shared__ __align__(1024) uint8_t smem_fast_raw[];
  S& smem = *reinterpret_cast<S*>(smem_fast_raw);

  constexpr uint32_t kN = S::kN;
  constexpr uint32_t kStages = S::kStages;
  constexpr uint32_t kAccs = S::kAccs;
  constexpr uint32_t kAccCols = fast_acc_cols<kQ>();
  constexpr bool kSplitN = fast_split_n<kQ>();
  constexpr uint32_t kTok0 = fast_tok0<kQ>();
  [[maybe_unused]] constexpr uint32_t kTok1 = kQ - kTok0;
  [[maybe_unused]] constexpr uint32_t kChunkTiles = fast_chunk_tiles<kQ>();
  constexpr uint32_t kEpiWgs = fast_epi_wgs<kQ>();
  constexpr uint32_t kMathThreads = kEpiWgs * 128u;
  constexpr uint32_t kNumThreads = fast_threads<kQ>();
  constexpr bool kHasDualProd = fast_has_dual_prod<kQ>();
  constexpr bool kHasUtccp = fast_has_utccp_warp<kQ>();
  constexpr bool kUseRegReconfig = fast_use_reg_reconfig<kQ>();
  constexpr uint32_t kSpecWarp0 = kEpiWgs * 4u;
  constexpr uint32_t kProdKvWarp = kSpecWarp0;
  [[maybe_unused]] constexpr uint32_t kProdScWarp = kSpecWarp0 + 1u;
  [[maybe_unused]] constexpr uint32_t kUtccpWarp = kSpecWarp0 + 2u;
  constexpr uint32_t kMmaWarp = kHasDualProd ? (kSpecWarp0 + 3u) : (kSpecWarp0 + 1u);
  constexpr uint32_t kSfbChunks = S::kSfbChunks;
  constexpr uint32_t kTmemCols = fast_tmem_cols<kQ>();

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t req_base = p.req_base;
  const uint32_t chunk_B = p.chunk_B;
  const bool use_reg_sched = (chunk_B <= 32u);

  if (warp == 0u) {
    constexpr uint32_t kQFullCnt = kHasUtccp ? 3u : 2u;
    if (lane < kStages) {
      mbar_init(&smem.kv_full[lane], kHasDualProd ? 2u : 1u);
      mbar_init(&smem.kv_empty[lane], 1u);
      if constexpr (kHasUtccp) mbar_init(&smem.kv_sf_full[lane], 1u);
      if constexpr (!kIsFp4) mbar_init(&smem.sc_empty[lane], 4u);
    }
    if (lane < 2u) {
      mbar_init(&smem.q_full[lane], kQFullCnt);
      mbar_init(&smem.q_empty[lane], 1u + kEpiWgs * 4u);
      if constexpr (kHasUtccp) mbar_init(&smem.q_sf_full[lane], 1u);
    }
    if (lane < kAccs) {
      mbar_init(&smem.acc_full[lane], 1u);
      mbar_init(&smem.acc_empty[lane], 128u);
    }
    if (lane == 0u) smem.zero_u32 = 0u;
    __syncwarp();
    fence_barrier_init();
  }
  if (warp == kProdKvWarp && elect_one()) {
    prefetch_tensormap(&tmap_k);
    if constexpr (!kHasDualProd) prefetch_tensormap(&tmap_q);
  }
  if constexpr (kHasDualProd) {
    if (warp == kProdScWarp && elect_one()) prefetch_tensormap(&tmap_q);
  }
  pdl_wait_primary();
  if (warp == kMmaWarp) {
    __syncwarp();
    tmem_alloc(&smem.tmem_base, kTmemCols);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = smem.tmem_base;

  uint32_t kv_stage = 0u;
  uint32_t kv_phase = 0u;
  uint32_t q_stage = 0u;
  uint32_t q_phase = 0u;
  uint32_t acc_turn = 0u;

  if (warp >= kSpecWarp0) {
    if constexpr (kUseRegReconfig) {
      warpgroup_reg_dealloc<56u>();
    }

    uint32_t mma_acc_phases = 0u;
    uint32_t s_beg_lane = 0u;
    uint32_t s_end_lane = 0u;
    uint32_t total_tiles = 0u;

    if (use_reg_sched) {
      if (warp == kProdKvWarp || warp == kMmaWarp ||
          (kHasDualProd && (warp == kProdScWarp || warp == kUtccpWarp))) {
        const uint32_t tiles = (lane < chunk_B) ? get_request_chunk_tiles(p, req_base + lane) : 0u;
        s_end_lane = warp_inclusive_sum_u32(tiles, lane);
        s_beg_lane = s_end_lane - tiles;
        total_tiles = __shfl_sync(0xFFFFFFFFu, s_end_lane, static_cast<int>(chunk_B - 1u));
      }
    } else {
      bar_sync(0u, kNumThreads);
      total_tiles = static_cast<uint32_t>(smem.sStart[chunk_B]);
    }

    const uint32_t lo = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid)) / uint64_t(num_ctas));
    const uint32_t hi = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid + 1u)) / uint64_t(num_ctas));
    uint32_t g = lo;
    uint32_t r = (!use_reg_sched && lo < hi) ? binary_search_request(smem.sStart, chunk_B, lo) : chunk_B;

    auto fetch_work_item = [&](uint32_t& out_req_l, uint32_t& out_k0, uint32_t& out_ntile) {
      if (use_reg_sched) {
        next_work_item_reg(s_beg_lane, s_end_lane, chunk_B, lane, hi, g, out_req_l, out_k0, out_ntile);
      } else {
        next_work_item(smem.sStart, chunk_B, hi, g, r, out_req_l, out_k0, out_ntile);
      }
    };

    auto load_pages_32 = [&](uint32_t req_abs, uint32_t page_base) -> int32_t {
      const uint32_t col = page_base + lane;
      if (col < p.max_num_blocks) {
        const int32_t raw_p = __ldg(p.block_table + int64_t(req_abs) * p.bt_row_stride + col);
        return (raw_p >= 0 && raw_p < p.num_blocks) ? raw_p : 0;
      }
      return 0;
    };

    if (warp == kProdKvWarp) {
      const uint64_t l2_pol = make_l2_evict_first_policy();
      if constexpr (kHasDualProd) {
        while (g < hi) {
          uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
          fetch_work_item(req_l, k0, ntile);
          const uint32_t req_abs = req_base + req_l;
          const uint32_t page_base = k0 >> 6;
          int32_t cur_pages = load_pages_32(req_abs, page_base);
          int32_t next_pages = 0;

          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t slot = t & 15u;
            if (slot == 0u && (t + 16u) < ntile) {
              next_pages = load_pages_32(req_abs, page_base + 2u * (t + 16u));
            }
            const int32_t p0 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot));
            const int32_t p1 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot + 1u));
            if (slot == 15u && (t + 1u) < ntile) cur_pages = next_pages;
            const uint32_t st = kv_stage;
            if (elect_one()) {
              mbar_wait_cta(&smem.kv_empty[st], kv_phase ^ 1u);
              mbar_arrive_expect_tx(&smem.kv_full[st], kTileDataBytes);
              tma_load_3d_evict_first(&smem.sA[st * kTileDataBytes], &tmap_k, 0, 0, p0, &smem.kv_full[st], l2_pol);
              tma_load_3d_evict_first(&smem.sA[st * kTileDataBytes + kPageDataBytes], &tmap_k, 0, 0, p1, &smem.kv_full[st], l2_pol);
            }
            __syncwarp();
            if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
          }
        }
      } else {
        while (g < hi) {
          uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
          fetch_work_item(req_l, k0, ntile);
          const uint32_t req_abs = req_base + req_l;
          const uint32_t page_base = k0 >> 6;
          const uint32_t q_req = (p.q_is_ws != 0u) ? req_l : req_abs;
          const uint32_t q_off = (p.q_is_ws != 0u) ? 0u : p.q_offset;

          const uint32_t qs = q_stage;
          mbar_wait_cta(&smem.q_empty[qs], q_phase ^ 1u);

          if (lane < kQ) smem.sEnd[qs * 8u + lane] = get_token_valid_len(p, req_abs, p.q_offset + lane);

          if (elect_one()) {
            mbar_arrive_expect_tx(&smem.q_full[qs], S::kBStageBytes);
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              tma_load_4d(
                  &smem.sB[qs * S::kBStageBytes + t * kFastHeads * kRowBytes],
                  &tmap_q, 0, 0,
                  static_cast<int32_t>(q_off + t),
                  static_cast<int32_t>(q_req),
                  &smem.q_full[qs]);
            }
          }
          load_q_weights_bf16x2_to_smem<kQ>(p, &smem.sW[qs * (kN / 2u)], q_req, q_off, lane);
          if constexpr (kIsFp4) {
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              smem.sQsc[qs * 128u + t * kFastHeads + lane] = __ldg(
                  p.q_scales + int64_t(q_req) * p.qsc_stride_b +
                  int64_t(q_off + t) * p.qsc_stride_q + lane);
            }
#pragma unroll
            for (uint32_t t = kQ; t < 4u; ++t) smem.sQsc[qs * 128u + t * kFastHeads + lane] = 0u;
          }
          __syncwarp();
          if (elect_one()) mbar_arrive(&smem.q_full[qs]);

          if (++q_stage == 2u) { q_stage = 0u; q_phase ^= 1u; }

          int32_t cur_pages = load_pages_32(req_abs, page_base);
          int32_t next_pages = 0;
          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t slot = t & 15u;
            if (slot == 0u && (t + 16u) < ntile) {
              next_pages = load_pages_32(req_abs, page_base + 2u * (t + 16u));
            }
            const int32_t p0 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot));
            const int32_t p1 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot + 1u));
            if (slot == 15u && (t + 1u) < ntile) cur_pages = next_pages;
            const uint32_t st = kv_stage;
            const uint32_t empty_ph = kv_phase ^ 1u;
            mbar_wait_cta(&smem.kv_empty[st], empty_ph);
            if constexpr (!kIsFp4) mbar_wait_cta(&smem.sc_empty[st], empty_ph);
            __syncwarp();
            if (elect_one()) {
              mbar_arrive_expect_tx(&smem.kv_full[st], kTileDataBytes + 2u * kPageScaleBytes);
              const uint8_t* sc0 = p.kv_cache + int64_t(p0) * p.block_stride_bytes + kPageDataBytes;
              const uint8_t* sc1 = p.kv_cache + int64_t(p1) * p.block_stride_bytes + kPageDataBytes;
              bulk_load_1d_evict_first(&smem.sSc[st * kTileK], sc0, kPageScaleBytes, &smem.kv_full[st], l2_pol);
              bulk_load_1d_evict_first(&smem.sSc[st * kTileK + kFastPage], sc1, kPageScaleBytes, &smem.kv_full[st], l2_pol);
              tma_load_3d_evict_first(&smem.sA[st * kTileDataBytes], &tmap_k, 0, 0, p0, &smem.kv_full[st], l2_pol);
              tma_load_3d_evict_first(&smem.sA[st * kTileDataBytes + kPageDataBytes], &tmap_k, 0, 0, p1, &smem.kv_full[st], l2_pol);
            }
            if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
          }
        }
      }
    } else if (kHasDualProd && warp == kProdScWarp) {
      if constexpr (kHasDualProd) {
        const uint64_t l2_pol = make_l2_evict_first_policy();
        while (g < hi) {
          uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
          fetch_work_item(req_l, k0, ntile);
          const uint32_t req_abs = req_base + req_l;
          const uint32_t page_base = k0 >> 6;
          const uint32_t q_req = (p.q_is_ws != 0u) ? req_l : req_abs;
          const uint32_t q_off = (p.q_is_ws != 0u) ? 0u : p.q_offset;

          const uint32_t qs = q_stage;
          mbar_wait_cta(&smem.q_empty[qs], q_phase ^ 1u);

          if (lane < kQ) smem.sEnd[qs * 8u + lane] = get_token_valid_len(p, req_abs, p.q_offset + lane);

          if (elect_one()) {
            mbar_arrive_expect_tx(&smem.q_full[qs], S::kBStageBytes);
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              tma_load_4d(
                  &smem.sB[qs * S::kBStageBytes + t * kFastHeads * kRowBytes],
                  &tmap_q, 0, 0,
                  static_cast<int32_t>(q_off + t),
                  static_cast<int32_t>(q_req),
                  &smem.q_full[qs]);
            }
          }
          load_q_weights_bf16x2_to_smem<kQ>(p, &smem.sW[qs * (kN / 2u)], q_req, q_off, lane);
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = __ldg(
                p.q_scales + int64_t(q_req) * p.qsc_stride_b +
                int64_t(q_off + t) * p.qsc_stride_q + lane);
          }
#pragma unroll
          for (uint32_t t = kQ; t < kSfbChunks * 4u; ++t) {
            smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = 0u;
          }
          __syncwarp();
          if (elect_one()) {
            mbar_arrive(&smem.q_sf_full[qs]);
            mbar_arrive(&smem.q_full[qs]);
          }

          if (++q_stage == 2u) { q_stage = 0u; q_phase ^= 1u; }

          int32_t cur_pages = load_pages_32(req_abs, page_base);
          int32_t next_pages = 0;
          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t slot = t & 15u;
            if (slot == 0u && (t + 16u) < ntile) {
              next_pages = load_pages_32(req_abs, page_base + 2u * (t + 16u));
            }
            const int32_t p0 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot));
            const int32_t p1 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot + 1u));
            if (slot == 15u && (t + 1u) < ntile) cur_pages = next_pages;
            const uint32_t st = kv_stage;
            if (elect_one()) {
              mbar_wait_cta(&smem.kv_empty[st], kv_phase ^ 1u);
              mbar_arrive_expect_tx(&smem.kv_sf_full[st], 2u * kPageScaleBytes);
              const uint8_t* sc0 = p.kv_cache + int64_t(p0) * p.block_stride_bytes + kPageDataBytes;
              const uint8_t* sc1 = p.kv_cache + int64_t(p1) * p.block_stride_bytes + kPageDataBytes;
              bulk_load_1d_evict_first(&smem.sSc[st * kTileK], sc0, kPageScaleBytes, &smem.kv_sf_full[st], l2_pol);
              bulk_load_1d_evict_first(&smem.sSc[st * kTileK + kFastPage], sc1, kPageScaleBytes, &smem.kv_sf_full[st], l2_pol);
            }
            __syncwarp();
            if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
          }
        }
      }
    } else if (kHasUtccp && warp == kUtccpWarp) {
      if constexpr (kHasUtccp) {
        const uint32_t sc_smem_base = to_shared(smem.sSc);
        const uint32_t qsc_smem_base = to_shared(smem.sQsc);
        constexpr uint32_t kSfaCol = kAccs * kAccCols;
        constexpr uint32_t kSfbCol = kSfaCol + 4u * kStages;
        constexpr uint32_t kSfbCols = 4u * kSfbChunks;

        while (g < hi) {
          uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
          fetch_work_item(req_l, k0, ntile);

          const uint32_t qs = q_stage;
          mbar_wait_cta(&smem.q_sf_full[qs], q_phase);
          __syncwarp();
          tc_fence_after();
          if (++q_stage == 2u) { q_stage = 0u; q_phase ^= 1u; }

#pragma unroll
          for (uint32_t c = 0u; c < kSfbChunks; ++c) {
            transpose_scales_128(&smem.sQsc[(qs * kSfbChunks + c) * 128u], lane);
          }
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one()) {
            const uint32_t q_sf = tmem + kSfbCol + qs * kSfbCols;
#pragma unroll
            for (uint32_t c = 0u; c < kSfbChunks; ++c) {
              const uint32_t s_addr = qsc_smem_base + (qs * kSfbChunks + c) * 512u;
              tc_cp_32x128b_warpx4(q_sf + 4u * c, make_scale_desc(s_addr));
            }
            tc_fence_before();
            mbar_arrive(&smem.q_full[qs]);
          }

          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t st = kv_stage;
            mbar_wait_cta(&smem.kv_sf_full[st], kv_phase);
            __syncwarp();
            tc_fence_after();
            transpose_scales_128(&smem.sSc[st * kTileK], lane);
            fence_proxy_async_shared();
            __syncwarp();
            if (elect_one()) {
              const uint32_t k_sf = tmem + kSfaCol + 4u * st;
              tc_cp_32x128b_warpx4(k_sf, make_scale_desc(sc_smem_base + st * 512u));
              tc_fence_before();
              mbar_arrive(&smem.kv_full[st]);
            }
            if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
          }
        }
      }
    } else if (warp == kMmaWarp) {
      const uint32_t a_smem_base = to_shared(smem.sA);
      const uint32_t b_smem_base = to_shared(smem.sB);
      [[maybe_unused]] const uint32_t sc_smem_base = to_shared(smem.sSc);
      [[maybe_unused]] const uint32_t qsc_smem_base = to_shared(smem.sQsc);
      [[maybe_unused]] constexpr uint32_t kSfaCol = kAccs * kAccCols;
      [[maybe_unused]] constexpr uint32_t kSfbCol = kSfaCol + 4u * kStages;
      [[maybe_unused]] constexpr uint32_t kSfbCols = 4u * kSfbChunks;

      auto issue_mma_one = [&](uint32_t acc_idx, uint32_t st, uint32_t qs_cur, uint64_t b_desc,
                               uint32_t q_sf_addr, uint32_t n_dim, bool rel_kv, bool rel_q) {
        const uint64_t a_desc = kIsFp4
            ? make_sw64_desc(a_smem_base + st * kTileDataBytes)
            : make_sw128_desc(a_smem_base + st * kTileDataBytes);
        if constexpr (kIsFp4) {
          const uint32_t k_sf = tmem + kSfaCol + 4u * st;
#pragma unroll
          for (uint32_t kb = 0u; kb < 2u; ++kb) {
            tc_mma_mxf4(
                tmem + acc_idx * kAccCols, a_desc + uint64_t(2u * kb), b_desc + uint64_t(2u * kb),
                make_mxf4_idesc(n_dim, kb), k_sf, q_sf_addr, kb);
          }
        } else {
          const uint32_t idesc = make_fp8_idesc(n_dim);
#pragma unroll
          for (uint32_t kb = 0u; kb < 4u; ++kb) {
            tc_mma_fp8(
                tmem + acc_idx * kAccCols, a_desc + uint64_t(2u * kb), b_desc + uint64_t(2u * kb),
                idesc, kb);
          }
        }
        if (rel_kv) tc_commit(&smem.kv_empty[st]);
        if (rel_q) tc_commit(&smem.q_empty[qs_cur]);
        tc_commit(&smem.acc_full[acc_idx]);
      };

      while (g < hi) {
        uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
        fetch_work_item(req_l, k0, ntile);

        const uint32_t qs = q_stage;
        const uint32_t q_ph = q_phase;
        if (++q_stage == 2u) { q_stage = 0u; q_phase ^= 1u; }

        [[maybe_unused]] const uint32_t q_sf = tmem + kSfbCol + qs * kSfbCols;
        const uint64_t b_desc0 = kIsFp4
            ? make_sw64_desc(b_smem_base + qs * S::kBStageBytes)
            : make_sw128_desc(b_smem_base + qs * S::kBStageBytes);
        [[maybe_unused]] const uint64_t b_desc1 = kIsFp4
            ? make_sw64_desc(b_smem_base + qs * S::kBStageBytes + kTok0 * kFastHeads * kRowBytes)
            : make_sw128_desc(b_smem_base + qs * S::kBStageBytes + kTok0 * kFastHeads * kRowBytes);

        if constexpr (kSplitN) {
          __syncwarp();
          if (elect_one()) {
            mbar_wait_cta(&smem.q_full[qs], q_ph);
            tc_fence_after();
            for (uint32_t base = 0u; base < ntile; base += kChunkTiles) {
              const uint32_t c_tiles = ((ntile - base) < kChunkTiles) ? (ntile - base) : kChunkTiles;
              const bool is_last_chunk = (base + c_tiles == ntile);
              const uint32_t chunk_st0 = kv_stage;
              const uint32_t chunk_ph0 = kv_phase;

              uint32_t st = chunk_st0;
              uint32_t ph = chunk_ph0;
              for (uint32_t u = 0u; u < c_tiles; ++u) {
                const uint32_t a = acc_turn;
                mbar_wait_cta(&smem.kv_full[st], ph);
                mbar_wait_cta(&smem.acc_empty[a], ((mma_acc_phases >> a) & 1u) ^ 1u);
                tc_fence_after();
                issue_mma_one(a, st, qs, b_desc0, q_sf, kTok0 * kFastHeads, false, false);
                mma_acc_phases ^= (1u << a);
                if (++acc_turn == kAccs) acc_turn = 0u;
                if (++st == kStages) { st = 0u; ph ^= 1u; }
              }
              const uint32_t next_st = st;
              const uint32_t next_ph = ph;

              st = chunk_st0;
              for (uint32_t u = 0u; u < c_tiles; ++u) {
                const uint32_t a = acc_turn;
                mbar_wait_cta(&smem.acc_empty[a], ((mma_acc_phases >> a) & 1u) ^ 1u);
                tc_fence_after();
                issue_mma_one(
                    a, st, qs, b_desc1, q_sf + 4u, kTok1 * kFastHeads, true,
                    is_last_chunk && (u + 1u == c_tiles));
                mma_acc_phases ^= (1u << a);
                if (++acc_turn == kAccs) acc_turn = 0u;
                if (++st == kStages) st = 0u;
              }
              kv_stage = next_st;
              kv_phase = next_ph;
            }
          }
          __syncwarp();
        } else if constexpr (kHasUtccp) {
          __syncwarp();
          if (elect_one()) {
            mbar_wait_cta(&smem.q_full[qs], q_ph);
            tc_fence_after();
            for (uint32_t t = 0u; t < ntile; ++t) {
              const uint32_t st = kv_stage;
              const uint32_t a = acc_turn;
              mbar_wait_cta(&smem.acc_empty[a], ((mma_acc_phases >> a) & 1u) ^ 1u);
              mbar_wait_cta(&smem.kv_full[st], kv_phase);
              tc_fence_after();
              issue_mma_one(a, st, qs, b_desc0, q_sf, kN, true, (t + 1u == ntile));
              mma_acc_phases ^= (1u << a);
              if (++acc_turn == kAccs) acc_turn = 0u;
              if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
            }
          }
          __syncwarp();
        } else {
          mbar_wait_cta(&smem.q_full[qs], q_ph);
          __syncwarp();
          tc_fence_after();
          if constexpr (kIsFp4) {
            transpose_scales_128(&smem.sQsc[qs * 128u], lane);
            fence_proxy_async_shared();
            __syncwarp();
            if (elect_one()) tc_cp_32x128b_warpx4(q_sf, make_scale_desc(qsc_smem_base + qs * 512u));
          }
          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t st = kv_stage;
            const uint32_t a = acc_turn;
            if constexpr (kIsFp4) {
              mbar_wait_cta(&smem.kv_full[st], kv_phase);
              __syncwarp();
              transpose_scales_128(&smem.sSc[st * kTileK], lane);
              fence_proxy_async_shared();
              __syncwarp();
              if (elect_one()) {
                const uint32_t k_sf = tmem + kSfaCol + 4u * st;
                tc_cp_32x128b_warpx4(k_sf, make_scale_desc(sc_smem_base + st * 512u));
              }
              mbar_wait_cta(&smem.acc_empty[a], ((mma_acc_phases >> a) & 1u) ^ 1u);
              __syncwarp();
              tc_fence_after();
            } else {
              mbar_wait_cta(&smem.acc_empty[a], ((mma_acc_phases >> a) & 1u) ^ 1u);
              mbar_wait_cta(&smem.kv_full[st], kv_phase);
              __syncwarp();
              tc_fence_after();
            }
            if (elect_one()) issue_mma_one(a, st, qs, b_desc0, q_sf, kN, true, (t + 1u == ntile));
            mma_acc_phases ^= (1u << a);
            if (++acc_turn == kAccs) acc_turn = 0u;
            if (++kv_stage == kStages) { kv_stage = 0u; kv_phase ^= 1u; }
          }
        }
      }
    }

    tc_fence_before();
    bar_sync(0u, kNumThreads);
    if (warp == kMmaWarp) {
      tc_fence_after();
      tmem_dealloc(tmem, kTmemCols);
      if (elect_one()) {
        pdl_trigger_secondary();
      }
    }
    return;
  } else {
    if constexpr (kUseRegReconfig) {
      warpgroup_reg_alloc<fast_math_regs<kQ>()>();
    }

    const uint32_t wg = warp >> 2;
    const uint32_t warp_in_wg = warp & 3u;
    const uint32_t lt = (warp_in_wg << 5) | lane;
    const uint32_t my_acc = wg;
    uint32_t epi_acc_phases = 0u;

    uint32_t s_beg_lane = 0u;
    uint32_t s_end_lane = 0u;
    uint32_t total_tiles = 0u;

    if (use_reg_sched) {
      const uint32_t tiles = (lane < chunk_B) ? get_request_chunk_tiles(p, req_base + lane) : 0u;
      s_end_lane = warp_inclusive_sum_u32(tiles, lane);
      s_beg_lane = s_end_lane - tiles;
      total_tiles = __shfl_sync(0xFFFFFFFFu, s_end_lane, static_cast<int>(chunk_B - 1u));
    } else {
      for (uint32_t req_i = tid; req_i < chunk_B; req_i += kMathThreads) {
        smem.sStart[req_i + 1u] = static_cast<int32_t>(get_request_chunk_tiles(p, req_base + req_i));
      }
      bar_sync(1u, kMathThreads);
      if (warp == 0u) {
        uint32_t carry = 0u;
        for (uint32_t base = 0u; base < chunk_B; base += 32u) {
          const uint32_t req_i = base + lane;
          uint32_t val = (req_i < chunk_B) ? static_cast<uint32_t>(smem.sStart[req_i + 1u]) : 0u;
          val = warp_inclusive_sum_u32(val, lane);
          if (req_i < chunk_B) smem.sStart[req_i + 1u] = static_cast<int32_t>(carry + val);
          carry += __shfl_sync(0xFFFFFFFFu, val, 31);
        }
        if (lane == 0u) smem.sStart[0] = 0;
      }
      bar_sync(0u, kNumThreads);
      total_tiles = static_cast<uint32_t>(smem.sStart[chunk_B]);
    }

    const uint32_t lo = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid)) / uint64_t(num_ctas));
    const uint32_t hi = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid + 1u)) / uint64_t(num_ctas));
    uint32_t g = lo;
    uint32_t r = (!use_reg_sched && lo < hi) ? binary_search_request(smem.sStart, chunk_B, lo) : chunk_B;

    auto fetch_work_item = [&](uint32_t& out_req_l, uint32_t& out_k0, uint32_t& out_ntile) {
      if (use_reg_sched) {
        next_work_item_reg(s_beg_lane, s_end_lane, chunk_B, lane, hi, g, out_req_l, out_k0, out_ntile);
      } else {
        next_work_item(smem.sStart, chunk_B, hi, g, r, out_req_l, out_k0, out_ntile);
      }
    };

    while (g < hi) {
      uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
      fetch_work_item(req_l, k0, ntile);

      const uint32_t qs = q_stage;
      mbar_wait_cta(kHasUtccp ? &smem.q_sf_full[qs] : &smem.q_full[qs], q_phase);
      __syncwarp();
      tc_fence_after();
      if (++q_stage == 2u) { q_stage = 0u; q_phase ^= 1u; }

      if constexpr (!kSplitN) {
        fast_mqa_epilogue_pass<kQ, kQ>(
            smem, p, tmem, my_acc, warp_in_wg, lt, req_l, 0u, k0, ntile, qs,
            kv_stage, acc_turn, epi_acc_phases);
      } else {
        for (uint32_t base = 0u; base < ntile; base += kChunkTiles) {
          const uint32_t c_tiles = ((ntile - base) < kChunkTiles) ? (ntile - base) : kChunkTiles;
          const uint32_t chunk_k0 = k0 + base * kTileK;
          for (uint32_t half = 0u; half < 2u; ++half) {
            fast_mqa_epilogue_pass<kQ, kTok0>(
                smem, p, tmem, my_acc, warp_in_wg, lt, req_l, half * kTok0,
                chunk_k0, c_tiles, qs, kv_stage, acc_turn, epi_acc_phases);
          }
        }
      }

      __syncwarp();
      if (elect_one()) mbar_arrive(&smem.q_empty[qs]);
    }

    tc_fence_before();
    bar_sync(0u, kNumThreads);
    return;
  }
#else
  (void)tmap_k;
  (void)tmap_q;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Stage 2: Zero-Stack-Frame, Zero-Spill L2-Hot BF16 Exact Top-K + Inline MLA Remap
//   - `fill_short_rows_only_kernel`: static short-context bypass (`max_k_cap <= top_k`)
//   - `topk_tp_exact_remap_kernel`: 512t/CTA (3 CTAs/SM = 444 concurrent CTAs):
//       * Direct SMEM union path (`L <= 16384`): 1 L2 read + exact histogram + `uint4` SMEM emit
//       * Sampled TP path (`L > 16384`): 4096-elem sample -> warp-coalesced XOR-swizzled `uint4`
//         `__hge2` scan into bank-conflict-free thread-private SMEM (22 slots/thread, 0 atomics) ->
//         exact 512-bin selection + inline MLA remap + seamless `uint4` 2-pass exact recovery
//   - `topk_cluster_remap_kernel<kCS>`: portable intra-GPC SM103 DSMEM Cluster (`CS in {2, 4, 8}`)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ uint16_t load_ordered_bf16(const uint16_t* ptr, uint32_t idx) {
  return bf16_bits_to_ordered(ptr[idx]);
}

__device__ __forceinline__ int32_t map_logical_inline(
    const PagedFusedParams& p, const int32_t* mla_bt_row, uint32_t idx, uint32_t& any_inv) {
  if (p.has_mla_bt == 0u) return static_cast<int32_t>(idx);
  uint32_t blk, off;
  if (p.mla_bs_shift != kNonPow2Shift) {
    blk = idx >> p.mla_bs_shift;
    off = idx & p.mla_bs_mask;
  } else {
    blk = idx / p.mla_block_size;
    off = idx - blk * p.mla_block_size;
  }
  if (blk >= p.max_mla_blocks) {
    any_inv = 1u;
    return -1;
  }
  const int32_t pb = __ldg(mla_bt_row + int64_t(blk) * p.mla_bt_stride1);
  if (pb < 0) {
    any_inv = 1u;
    return -1;
  }
  return static_cast<int32_t>(uint32_t(pb) * p.mla_block_size + off);
}

// Rare OOB / `-1`-MLA-block-table finalizer (0 stack frame, uses SMEM `scratch_i32[kThreads]`!).
template <uint32_t kThreads>
__device__ __forceinline__ void compact_and_count_remapped_row(
    int32_t* out_row,
    uint32_t top_k,
    bool compact,
    int32_t* scratch_i32,
    uint32_t* warp_sum,
    int32_t* out_vc_ptr) {
  constexpr uint32_t kNumWarps = kThreads / 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t lmask = (1u << lane) - 1u;

  uint32_t running_valid = 0u;
  if (compact) {
    for (uint32_t base = 0u; base < top_k; base += kThreads) {
      const uint32_t col = base + tid;
      const int32_t v = (col < top_k) ? out_row[col] : -1;
      const bool ok = (col < top_k) && (v >= 0);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, ok);
      if (lane == 0u) warp_sum[warp] = static_cast<uint32_t>(__popc(mask));
      __syncthreads();
      if (warp == 0u) {
        const uint32_t wv = (lane < kNumWarps) ? warp_sum[lane] : 0u;
        const uint32_t wi = warp_inclusive_sum_u32(wv, lane);
        if (lane < kNumWarps) warp_sum[lane] = wi;
      }
      __syncthreads();
      const uint32_t chunk_tot = warp_sum[kNumWarps - 1u];
      if (chunk_tot > 0u) {
        const uint32_t before_w = (warp == 0u) ? 0u : warp_sum[warp - 1u];
        const uint32_t rank = before_w + static_cast<uint32_t>(__popc(mask & lmask));
        if (ok) scratch_i32[rank] = v;
        __syncthreads();
        if (tid < chunk_tot) out_row[running_valid + tid] = scratch_i32[tid];
        running_valid += chunk_tot;
        __syncthreads();
      }
    }
    for (uint32_t c = running_valid + tid; c < top_k; c += kThreads) out_row[c] = -1;
    if (tid == 0u) *out_vc_ptr = static_cast<int32_t>(running_valid);
  } else {
    for (uint32_t col = tid; col < top_k; col += kThreads) {
      if (out_row[col] >= 0) ++running_valid;
    }
    const uint32_t ws = warp_reduce_sum_u32(running_valid);
    if (lane == 0u) warp_sum[warp] = ws;
    __syncthreads();
    if (warp == 0u) {
      const uint32_t tot = warp_reduce_sum_u32((lane < kNumWarps) ? warp_sum[lane] : 0u);
      if (lane == 0u) *out_vc_ptr = static_cast<int32_t>(tot);
    }
  }
}

template <uint32_t kThreads>
__device__ __forceinline__ void finish_short_row_remap(
    const PagedFusedParams& p,
    uint32_t row_global,
    uint32_t L,
    const int32_t* mla_bt_row,
    int32_t* out_row,
    int32_t* scratch_i32,
    uint32_t* warp_sum) {
  const uint32_t tid = threadIdx.x;
  const uint32_t top_k = p.top_k;
  uint32_t any_inv = 0u;
  for (uint32_t i = tid; i < top_k; i += kThreads) {
    out_row[i] = (i < L) ? map_logical_inline(p, mla_bt_row, i, any_inv) : -1;
  }
  if (p.has_mla_bt != 0u && __syncthreads_or(static_cast<int>(any_inv)) != 0) {
    compact_and_count_remapped_row<kThreads>(
        out_row, top_k, p.compact_to_front != 0u, scratch_i32, warp_sum,
        &p.out_valid_counts[row_global]);
  } else if (tid == 0u) {
    p.out_valid_counts[row_global] = static_cast<int32_t>(L);
  }
}

template <uint32_t kThreads, bool kWriteCache>
__device__ __forceinline__ void scan_r0_hist_and_cache_bf16(
    const uint16_t* ptr, uint32_t len, uint32_t tid, uint32_t* hist, uint16_t* s_keys) {
  // Workspace `scores` rows and cluster slices are ALWAYS 16-byte aligned (skip == 0!).
  // Accumulate hot bins in registers (bin 0 = NaN/-inf, bin 1024 = +0.0/-0.0 after ReLU) and
  // reduce once per warp to eliminate SMEM atomic serialization on plateau / ReLU-zero rows!
  uint32_t zero_cnt = 0u;
  uint32_t pos0_cnt = 0u;
  auto add_bin = [&](uint32_t bin) {
    if (bin == 0u) ++zero_cnt;
    else if (bin == 1024u) ++pos0_cnt;
    else atomicAdd(&hist[bin], 1u);
  };

  const uint32_t n_vec = len >> 3;
  const uint4* vptr = reinterpret_cast<const uint4*>(ptr);

  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = v << 3;
    const uint16_t k0 = bf16_bits_to_ordered(static_cast<uint16_t>(w.x & 0xFFFFu));
    const uint16_t k1 = bf16_bits_to_ordered(static_cast<uint16_t>(w.x >> 16));
    const uint16_t k2 = bf16_bits_to_ordered(static_cast<uint16_t>(w.y & 0xFFFFu));
    const uint16_t k3 = bf16_bits_to_ordered(static_cast<uint16_t>(w.y >> 16));
    const uint16_t k4 = bf16_bits_to_ordered(static_cast<uint16_t>(w.z & 0xFFFFu));
    const uint16_t k5 = bf16_bits_to_ordered(static_cast<uint16_t>(w.z >> 16));
    const uint16_t k6 = bf16_bits_to_ordered(static_cast<uint16_t>(w.w & 0xFFFFu));
    const uint16_t k7 = bf16_bits_to_ordered(static_cast<uint16_t>(w.w >> 16));
    if constexpr (kWriteCache) {
      *reinterpret_cast<uint4*>(s_keys + base) = make_uint4(
          uint32_t(k0) | (uint32_t(k1) << 16),
          uint32_t(k2) | (uint32_t(k3) << 16),
          uint32_t(k4) | (uint32_t(k5) << 16),
          uint32_t(k6) | (uint32_t(k7) << 16));
    }
    add_bin(uint32_t(k0) >> 5); add_bin(uint32_t(k1) >> 5);
    add_bin(uint32_t(k2) >> 5); add_bin(uint32_t(k3) >> 5);
    add_bin(uint32_t(k4) >> 5); add_bin(uint32_t(k5) >> 5);
    add_bin(uint32_t(k6) >> 5); add_bin(uint32_t(k7) >> 5);
  }

  const uint32_t tail_base = n_vec << 3;
  if (tail_base + tid < len) {
    const uint16_t k = load_ordered_bf16(ptr, tail_base + tid);
    if constexpr (kWriteCache) s_keys[tail_base + tid] = k;
    add_bin(uint32_t(k) >> 5);
  }
  const uint32_t wz = warp_reduce_sum_u32(zero_cnt);
  const uint32_t wp = warp_reduce_sum_u32(pos0_cnt);
  if ((tid & 31u) == 0u) {
    if (wz > 0u) atomicAdd(&hist[0], wz);
    if (wp > 0u) atomicAdd(&hist[1024u], wp);
  }
}

template <uint32_t kThreads, typename Fn>
__device__ __forceinline__ void for_each_logit_bf16(
    const uint16_t* ptr, uint32_t len, uint32_t tid, Fn fn) {
  const uint32_t n_vec = len >> 3;
  const uint4* vptr = reinterpret_cast<const uint4*>(ptr);
  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = v << 3;
    fn(base + 0u, bf16_bits_to_ordered(static_cast<uint16_t>(w.x & 0xFFFFu)));
    fn(base + 1u, bf16_bits_to_ordered(static_cast<uint16_t>(w.x >> 16)));
    fn(base + 2u, bf16_bits_to_ordered(static_cast<uint16_t>(w.y & 0xFFFFu)));
    fn(base + 3u, bf16_bits_to_ordered(static_cast<uint16_t>(w.y >> 16)));
    fn(base + 4u, bf16_bits_to_ordered(static_cast<uint16_t>(w.z & 0xFFFFu)));
    fn(base + 5u, bf16_bits_to_ordered(static_cast<uint16_t>(w.z >> 16)));
    fn(base + 6u, bf16_bits_to_ordered(static_cast<uint16_t>(w.w & 0xFFFFu)));
    fn(base + 7u, bf16_bits_to_ordered(static_cast<uint16_t>(w.w >> 16)));
  }
  const uint32_t tail_base = n_vec << 3;
  if (tail_base + tid < len) {
    fn(tail_base + tid, load_ordered_bf16(ptr, tail_base + tid));
  }
}

template <uint32_t kThreads, typename Fn>
__device__ __forceinline__ void for_each_smem_bf16(
    const uint16_t* s_keys, uint32_t len, uint32_t tid, Fn fn) {
  const uint32_t n_vec = len >> 3;
  const uint4* vptr = reinterpret_cast<const uint4*>(s_keys);
  for (uint32_t v = tid; v < n_vec; v += kThreads) {
    const uint4 w = vptr[v];
    const uint32_t base = v << 3;
    fn(base + 0u, static_cast<uint16_t>(w.x & 0xFFFFu));
    fn(base + 1u, static_cast<uint16_t>(w.x >> 16));
    fn(base + 2u, static_cast<uint16_t>(w.y & 0xFFFFu));
    fn(base + 3u, static_cast<uint16_t>(w.y >> 16));
    fn(base + 4u, static_cast<uint16_t>(w.z & 0xFFFFu));
    fn(base + 5u, static_cast<uint16_t>(w.z >> 16));
    fn(base + 6u, static_cast<uint16_t>(w.w & 0xFFFFu));
    fn(base + 7u, static_cast<uint16_t>(w.w >> 16));
  }
  const uint32_t tail_base = n_vec << 3;
  if (tail_base + tid < len) {
    fn(tail_base + tid, s_keys[tail_base + tid]);
  }
}

template <uint32_t kThreads, uint32_t kBins>
__device__ __forceinline__ void find_threshold_bin_bf16(
    const uint32_t* hist, uint32_t* warp_sum, uint32_t target, BinMatch* out_match) {
  static_assert(kThreads == 256u || kThreads == 512u, "kThreads must be 256 or 512");
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  if constexpr (kBins == 32u) {
    if (warp == 0u) {
      const uint32_t c = hist[lane];
      const uint32_t incl = warp_inclusive_sum_u32(c, lane);
      const uint32_t total = __shfl_sync(0xFFFFFFFFu, incl, 31u);
      const uint32_t above = total - incl;
      if (above < target && above + c >= target) {
        *out_match = BinMatch{lane, above, c, 0u};
      }
    }
    __syncthreads();
  } else if constexpr (kBins == kThreads) {
    constexpr uint32_t kNumWarps = kThreads / 32u;
    const uint32_t c = hist[tid];
    const uint32_t w_incl = warp_inclusive_sum_u32(c, lane);
    if (lane == 31u) warp_sum[warp] = w_incl;
    __syncthreads();
    if (warp == 0u) {
      const uint32_t wv = (lane < kNumWarps) ? warp_sum[lane] : 0u;
      const uint32_t wi = warp_inclusive_sum_u32(wv, lane);
      if (lane < kNumWarps) warp_sum[lane] = wi;
    }
    __syncthreads();
    const uint32_t total = warp_sum[kNumWarps - 1u];
    const uint32_t before_warp = (warp == 0u) ? 0u : warp_sum[warp - 1u];
    const uint32_t above = total - (before_warp + w_incl);
    if (above < target && above + c >= target) {
      *out_match = BinMatch{tid, above, c, 0u};
    }
    __syncthreads();
  } else {
    static_assert(kBins == 1024u || kBins == 2048u, "kBins must be 32, kThreads, 1024, or 2048");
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
    const uint32_t w_incl = warp_inclusive_sum_u32(local_sum, lane);
    if (lane == 31u) warp_sum[warp] = w_incl;
    __syncthreads();

    if (warp == 0u) {
      const uint32_t wv = (lane < kNumWarps) ? warp_sum[lane] : 0u;
      const uint32_t wi = warp_inclusive_sum_u32(wv, lane);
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

__device__ __forceinline__ void emit_warp_coalesced_i32(
    bool hit, int32_t val, uint32_t* shared_cnt, int32_t* out_base) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
  if (mask != 0u) {
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(shared_cnt, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (hit) {
      const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
      out_base[base + rank] = val;
    }
  }
}

// Prefix-sum helper across 512 threads (16 warps): returns thread's exclusive offset + CTA total.
__device__ __forceinline__ uint32_t cta_exclusive_sum_512(
    uint32_t my_val, uint32_t* warp_sum, uint32_t lane, uint32_t warp, uint32_t& out_total) {
  const uint32_t w_incl = warp_inclusive_sum_u32(my_val, lane);
  if (lane == 31u) warp_sum[warp] = w_incl;
  __syncthreads();
  if (warp == 0u) {
    const uint32_t wv = (lane < 16u) ? warp_sum[lane] : 0u;
    const uint32_t wi = warp_inclusive_sum_u32(wv, lane);
    if (lane < 16u) warp_sum[lane] = wi;
  }
  __syncthreads();
  out_total = warp_sum[15];
  return ((warp > 0u) ? warp_sum[warp - 1u] : 0u) + (w_incl - my_val);
}

// Vectorized 128-bit (`uint4`, 8 BF16/thread) warp-coalesced emit for 16B-aligned ordered/raw BF16.
template <bool kIsOrdered, typename PredKeyFn, typename MapFn>
__device__ __forceinline__ void emit_vec_512(
    const uint16_t* ptr,
    uint32_t len,
    uint32_t index_offset,
    uint32_t* shared_cnt,
    int32_t* out_base,
    PredKeyFn pred_key,
    MapFn map_fn) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t n_vec = len >> 3;
  const uint4* const vptr = reinterpret_cast<const uint4*>(ptr);
  const uint32_t n_iters = (n_vec + kThreads - 1u) / kThreads;

  auto tst = [&](uint16_t raw) -> uint32_t {
    const uint32_t k = kIsOrdered
        ? static_cast<uint32_t>(raw)
        : static_cast<uint32_t>(bf16_bits_to_ordered(raw));
    return pred_key(k) ? 1u : 0u;
  };

  for (uint32_t it = 0u; it < n_iters; ++it) {
    const uint32_t v = it * kThreads + tid;
    uint32_t hmask = 0u;
    if (v < n_vec) {
      const uint4 w = vptr[v];
      hmask = (tst(static_cast<uint16_t>(w.x & 0xFFFFu)) << 0) |
              (tst(static_cast<uint16_t>(w.x >> 16)) << 1) |
              (tst(static_cast<uint16_t>(w.y & 0xFFFFu)) << 2) |
              (tst(static_cast<uint16_t>(w.y >> 16)) << 3) |
              (tst(static_cast<uint16_t>(w.z & 0xFFFFu)) << 4) |
              (tst(static_cast<uint16_t>(w.z >> 16)) << 5) |
              (tst(static_cast<uint16_t>(w.w & 0xFFFFu)) << 6) |
              (tst(static_cast<uint16_t>(w.w >> 16)) << 7);
    }
    const uint32_t cnt = static_cast<uint32_t>(__popc(hmask));
    if (__any_sync(0xFFFFFFFFu, cnt)) {
      const uint32_t w_incl = warp_inclusive_sum_u32(cnt, lane);
      const uint32_t w_tot = __shfl_sync(0xFFFFFFFFu, w_incl, 31u);
      uint32_t base_out = 0u;
      if (lane == 0u) base_out = atomicAdd(shared_cnt, w_tot);
      base_out = __shfl_sync(0xFFFFFFFFu, base_out, 0);
      uint32_t pos = base_out + (w_incl - cnt);
      const uint32_t idx_base = index_offset + (v << 3);
      while (hmask) {
        const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(hmask)) - 1);
        out_base[pos++] = map_fn(idx_base + j);
        hmask &= (hmask - 1u);
      }
    }
  }

  const uint32_t tail_base = n_vec << 3;
  if (tail_base < len) {
    const uint32_t i = tail_base + tid;
    bool hit = false;
    int32_t mapped = 0;
    if (i < len) {
      hit = (tst(ptr[i]) != 0u);
      if (hit) mapped = map_fn(index_offset + i);
    }
    emit_warp_coalesced_i32(hit, mapped, shared_cnt, out_base);
  }
}

// Vectorized 128-bit (`uint4`, 4096 elems/step) deterministic smallest-index tie emitter.
// Empty 4096-element chunks execute only 1 `__syncthreads_or` (24x fewer barriers than scalar!).
template <bool kIsOrdered, typename MapFn>
__device__ __forceinline__ void emit_deterministic_ties_vec_512(
    const uint16_t* ptr,
    uint32_t len,
    uint32_t index_offset,
    uint32_t pivot,
    uint32_t quota,
    uint32_t* warp_sum,
    int32_t* out_eq,
    MapFn map_fn) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t n_vec = len >> 3;
  const uint4* const vptr = reinterpret_cast<const uint4*>(ptr);
  uint32_t written = 0u;

  auto eq_key = [&](uint16_t raw) -> uint32_t {
    const uint32_t k = kIsOrdered
        ? static_cast<uint32_t>(raw)
        : static_cast<uint32_t>(bf16_bits_to_ordered(raw));
    return (k == pivot) ? 1u : 0u;
  };

  for (uint32_t v_base = 0u; v_base < n_vec && written < quota; v_base += kThreads) {
    const uint32_t v = v_base + tid;
    uint32_t hmask = 0u;
    if (v < n_vec) {
      const uint4 w = vptr[v];
      hmask = (eq_key(static_cast<uint16_t>(w.x & 0xFFFFu)) << 0) |
              (eq_key(static_cast<uint16_t>(w.x >> 16)) << 1) |
              (eq_key(static_cast<uint16_t>(w.y & 0xFFFFu)) << 2) |
              (eq_key(static_cast<uint16_t>(w.y >> 16)) << 3) |
              (eq_key(static_cast<uint16_t>(w.z & 0xFFFFu)) << 4) |
              (eq_key(static_cast<uint16_t>(w.z >> 16)) << 5) |
              (eq_key(static_cast<uint16_t>(w.w & 0xFFFFu)) << 6) |
              (eq_key(static_cast<uint16_t>(w.w >> 16)) << 7);
    }
    if (__syncthreads_or(hmask != 0u) != 0) {
      const uint32_t cnt = static_cast<uint32_t>(__popc(hmask));
      uint32_t chunk_total = 0u;
      uint32_t pos = written + cta_exclusive_sum_512(cnt, warp_sum, lane, warp, chunk_total);
      const uint32_t idx_base = index_offset + (v << 3);
      while (hmask && pos < quota) {
        const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(hmask)) - 1);
        out_eq[pos++] = map_fn(idx_base + j);
        hmask &= (hmask - 1u);
      }
      written += chunk_total;
      __syncthreads();
    }
  }

  const uint32_t tail_base = n_vec << 3;
  if (written < quota && tail_base < len) {
    const uint32_t idx = tail_base + tid;
    const bool hit = (idx < len) && (eq_key(ptr[idx]) != 0u);
    uint32_t chunk_total = 0u;
    const uint32_t pos = written + cta_exclusive_sum_512(hit ? 1u : 0u, warp_sum, lane, warp, chunk_total);
    if (hit && pos < quota) {
      out_eq[pos] = map_fn(index_offset + idx);
    }
    __syncthreads();
  }
}

// Stratified 4096-BF16 sample (`n_vec >= 32`) into `cand_key[0..4095]` + 2048-bin coarse hist.
__device__ __forceinline__ void sample_4096_hist_bf16(
    const uint16_t* ptr, uint32_t len, uint32_t* hist, uint16_t* cand_key) {
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kChunkVecs = 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t n_vec = len >> 3;

  const uint32_t c_vbase = static_cast<uint32_t>((uint64_t(warp) * uint64_t(n_vec - kChunkVecs)) / 15u);
  const uint4 sw = reinterpret_cast<const uint4*>(ptr)[c_vbase + lane];
  uint16_t sk[8];
  sk[0] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.x & 0xFFFFu));
  sk[1] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.x >> 16));
  sk[2] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.y & 0xFFFFu));
  sk[3] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.y >> 16));
  sk[4] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.z & 0xFFFFu));
  sk[5] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.z >> 16));
  sk[6] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.w & 0xFFFFu));
  sk[7] = bf16_bits_to_ordered(static_cast<uint16_t>(sw.w >> 16));
  uint32_t s_z0 = 0u, s_p0 = 0u;
#pragma unroll
  for (uint32_t j = 0u; j < 8u; ++j) {
    cand_key[j * kThreads + tid] = sk[j];
    const uint32_t b = static_cast<uint32_t>(sk[j]) >> 5;
    if (b == 0u) ++s_z0;
    else if (b == 1024u) ++s_p0;
    else atomicAdd(&hist[b], 1u);
  }
  const uint32_t ws_z0 = warp_reduce_sum_u32(s_z0);
  const uint32_t ws_p0 = warp_reduce_sum_u32(s_p0);
  if (lane == 0u) {
    if (ws_z0 > 0u) atomicAdd(&hist[0u], ws_z0);
    if (ws_p0 > 0u) atomicAdd(&hist[1024u], ws_p0);
  }
}

// 2x-unrolled XOR-swizzled `uint4` `__hge2` scan into thread-private SMEM (0 atomics/barriers).
template <uint32_t kSlots>
__device__ __forceinline__ uint32_t scan_tp_candidates_512(
    const uint16_t* ptr,
    uint32_t len,
    uint32_t index_offset,
    uint32_t tau_key,
    uint32_t* my_idx,
    uint16_t* my_key) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;
  const uint32_t n_vec = len >> 3;
  const uint4* const vptr = reinterpret_cast<const uint4*>(ptr);
  const __nv_bfloat16 tau_b = ordered_to_bf16(static_cast<uint16_t>(tau_key));
  const __nv_bfloat162 tau2 = __bfloat162bfloat162(tau_b);
  uint32_t r_cnt = 0u;

  auto proc_tp_vec = [&](uint4 w, uint32_t base) {
    const __nv_bfloat162 c0 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.x), tau2);
    const __nv_bfloat162 c1 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.y), tau2);
    const __nv_bfloat162 c2 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.z), tau2);
    const __nv_bfloat162 c3 = __hge2(*reinterpret_cast<const __nv_bfloat162*>(&w.w), tau2);
    const uint32_t packed = ((*reinterpret_cast<const uint32_t*>(&c0)) & 0x00800080u) |
                            (((*reinterpret_cast<const uint32_t*>(&c1)) & 0x00800080u) << 1) |
                            (((*reinterpret_cast<const uint32_t*>(&c2)) & 0x00800080u) << 2) |
                            (((*reinterpret_cast<const uint32_t*>(&c3)) & 0x00800080u) << 3);
    if (packed != 0u) {
      if (packed & 0x0780u) {
        if (packed & (1u << 7))  { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 0u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.x & 0xFFFFu); } ++r_cnt; }
        if (packed & (1u << 8))  { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 2u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.y & 0xFFFFu); } ++r_cnt; }
        if (packed & (1u << 9))  { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 4u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.z & 0xFFFFu); } ++r_cnt; }
        if (packed & (1u << 10)) { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 6u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.w & 0xFFFFu); } ++r_cnt; }
      }
      if (packed & 0x07800000u) {
        if (packed & (1u << 23)) { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 1u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.x >> 16); } ++r_cnt; }
        if (packed & (1u << 24)) { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 3u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.y >> 16); } ++r_cnt; }
        if (packed & (1u << 25)) { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 5u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.z >> 16); } ++r_cnt; }
        if (packed & (1u << 26)) { if (r_cnt < kSlots) { my_idx[r_cnt * kThreads] = base + 7u; my_key[r_cnt * kThreads] = static_cast<uint16_t>(w.w >> 16); } ++r_cnt; }
      }
    }
  };

  const uint32_t full_pairs = n_vec >> 10;
  for (uint32_t p_it = 0u; p_it < full_pairs; ++p_it) {
    // Warp-coalesced XOR bijection breaks page-periodic (mod 64/512) load imbalance across threads!
    const uint32_t swz0 = (p_it * 37u) & 511u;
    const uint32_t swz1 = (p_it * 37u + 19u) & 511u;
    const uint32_t v0 = (p_it << 10) + (tid ^ swz0);
    const uint32_t v1 = (p_it << 10) + kThreads + (tid ^ swz1);
    const uint4 w0 = vptr[v0];
    const uint4 w1 = vptr[v1];
    proc_tp_vec(w0, index_offset + (v0 << 3));
    proc_tp_vec(w1, index_offset + (v1 << 3));
  }
  const uint32_t rem_start = full_pairs << 10;
  for (uint32_t v_base = rem_start; v_base < n_vec; v_base += kThreads) {
    const uint32_t v = v_base + tid;
    if (v < n_vec) proc_tp_vec(vptr[v], index_offset + (v << 3));
  }
  const uint32_t tail_base = n_vec << 3;
  if (tail_base + tid < len) {
    const uint16_t raw = ptr[tail_base + tid];
    if (static_cast<uint32_t>(bf16_bits_to_ordered(raw)) >= tau_key) {
      if (r_cnt < kSlots) {
        my_idx[r_cnt * kThreads] = index_offset + tail_base + tid;
        my_key[r_cnt * kThreads] = raw;
      }
      ++r_cnt;
    }
  }
  return r_cnt;
}

// Exact deterministic smallest-index tie emitter over thread-private SMEM candidates (0 GMEM reads).
template <typename MapFn>
__device__ __forceinline__ void emit_tp_deterministic_ties_512(
    const uint32_t* my_idx,
    const uint16_t* my_key,
    uint32_t r_cnt,
    uint32_t pivot,
    uint32_t local_eq,
    uint32_t quota,
    uint32_t* hist,
    uint32_t* warp_sum,
    BinMatch* match,
    int32_t* out_eq,
    MapFn map_fn) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  if (local_eq <= 64u) {
    // Zero-atomic gather into SMEM `hist[0..n_ties)` + zero-barrier exact rank-count select.
    // All logical indices are strictly distinct, so `rank(v) = count(hist[m] < v)` is exact & unique!
    uint32_t my_eq = 0u;
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot) ++my_eq;
    }
    uint32_t n_ties = 0u;
    uint32_t tpos = cta_exclusive_sum_512(my_eq, warp_sum, lane, warp, n_ties);
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot) {
        hist[tpos++] = my_idx[s * kThreads];
      }
    }
    __syncthreads();
    if (tid < n_ties) {
      const uint32_t v = hist[tid];
      uint32_t rnk = 0u;
      for (uint32_t m = 0u; m < n_ties; ++m) {
        if (hist[m] < v) ++rnk;
      }
      if (rnk < quota) {
        out_eq[rnk] = map_fn(v);
      }
    }
    __syncthreads();
  } else {
    // Large plateau inside candidates: 3-pass inverted-index radix select on `~idx` (100% exact!).
    for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
    __syncthreads();
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot) {
        atomicAdd(&hist[(~my_idx[s * kThreads]) >> 21], 1u);
      }
    }
    __syncthreads();
    find_threshold_bin_bf16<kThreads, 2048u>(hist, warp_sum, quota, match);
    const uint32_t ib0 = match->bin;
    uint32_t irem = quota - match->above;
    uint32_t inv_piv = ib0 << 21;
    if (match->eq != irem) {
      for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
      __syncthreads();
      for (uint32_t s = 0u; s < r_cnt; ++s) {
        if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot) {
          const uint32_t ik = ~my_idx[s * kThreads];
          if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
        }
      }
      __syncthreads();
      find_threshold_bin_bf16<kThreads, 2048u>(hist, warp_sum, irem, match);
      const uint32_t ib1 = match->bin;
      irem -= match->above;
      inv_piv = (ib0 << 21) | (ib1 << 10);
      if (match->eq != irem) {
        for (uint32_t b = tid; b < 1024u; b += kThreads) hist[b] = 0u;
        __syncthreads();
        const uint32_t ip22 = (ib0 << 11) | ib1;
        for (uint32_t s = 0u; s < r_cnt; ++s) {
          if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot) {
            const uint32_t ik = ~my_idx[s * kThreads];
            if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
          }
        }
        __syncthreads();
        find_threshold_bin_bf16<kThreads, 1024u>(hist, warp_sum, irem, match);
        inv_piv = (ib0 << 21) | (ib1 << 10) | match->bin;
      }
    }
    uint32_t my_t = 0u;
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot && (~my_idx[s * kThreads]) >= inv_piv) {
        ++my_t;
      }
    }
    uint32_t t_tot_unused = 0u;
    uint32_t tpos = cta_exclusive_sum_512(my_t, warp_sum, lane, warp, t_tot_unused);
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      if (static_cast<uint32_t>(my_key[s * kThreads]) == pivot && (~my_idx[s * kThreads]) >= inv_piv) {
        out_eq[tpos++] = map_fn(my_idx[s * kThreads]);
      }
    }
    __syncthreads();
  }
}

// Zero-stack-frame exact in-SMEM selection over thread-private strided candidates
// (`my_idx[s * 512]`, `my_key[s * 512]` for `s in [0, r_cnt)`):
//   1. 1-pass direct 512-bin exact histogram `[tau_key .. tau_key+510]` (99.99% of rows!),
//      with seamless in-SMEM 2048+32 radix fallback if `hist[511] >= top_k`.
//   2. Zero-atomic prefix-sum contiguous emit + inline MLA block-table remap.
//   3. Exact deterministic smallest-index tie-breaking (<=512 bitonic sort / >512 3-pass radix).
template <typename MapFn>
__device__ __forceinline__ void select_from_tp_candidates_512(
    uint32_t* my_idx,
    uint16_t* my_key,
    uint32_t r_cnt,
    uint32_t tau_key,
    uint32_t top_k,
    uint32_t* hist,
    uint32_t* warp_sum,
    BinMatch* match,
    int32_t* out_row,
    MapFn map_fn) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  // 1-pass direct 512-bin histogram over `delta = ordered_key - tau_key` (clamped at 511).
  // Accumulate hot endpoint bins (`0` and `511`) in registers + warp-reduce to avoid bank contention!
  hist[tid] = 0u;
  __syncthreads();
  uint32_t d0_cnt = 0u;
  uint32_t ov_cnt = 0u;
  for (uint32_t s = 0u; s < r_cnt; ++s) {
    const uint16_t ok = bf16_bits_to_ordered(my_key[s * kThreads]);
    my_key[s * kThreads] = ok;
    const uint32_t k_u = static_cast<uint32_t>(ok);
    const uint32_t d = (k_u >= tau_key) ? (k_u - tau_key) : 0u;
    if (d == 0u) ++d0_cnt;
    else if (d >= 511u) ++ov_cnt;
    else atomicAdd(&hist[d], 1u);
  }
  const uint32_t wd0 = warp_reduce_sum_u32(d0_cnt);
  const uint32_t wov = warp_reduce_sum_u32(ov_cnt);
  if (lane == 0u) {
    if (wd0 > 0u) atomicAdd(&hist[0u], wd0);
    if (wov > 0u) atomicAdd(&hist[511u], wov);
  }
  __syncthreads();

  uint32_t pivot = 0u;
  uint32_t total_gt = 0u;
  uint32_t total_eq = 0u;

  const uint32_t overflow_bin = hist[511u];
  __syncthreads();

  if (overflow_bin < top_k) {
    // Fast 1-pass exact resolution (no fine pass needed!).
    find_threshold_bin_bf16<kThreads, 512u>(hist, warp_sum, top_k, match);
    pivot = tau_key + match->bin;
    total_gt = match->above;
    total_eq = match->eq;
  } else {
    // Extreme dynamic range (>16x span above tau_key): seamless in-SMEM 2048+32 radix select!
    for (uint32_t b = tid; b < 2048u; b += kThreads) hist[b] = 0u;
    __syncthreads();
    for (uint32_t s = 0u; s < r_cnt; ++s) {
      atomicAdd(&hist[static_cast<uint32_t>(my_key[s * kThreads]) >> 5], 1u);
    }
    __syncthreads();
    find_threshold_bin_bf16<kThreads, 2048u>(hist, warp_sum, top_k, match);
    const uint32_t b0 = match->bin;
    const uint32_t above0 = match->above;
    const uint32_t eq0 = match->eq;
    const uint32_t rem = top_k - above0;
    if (eq0 == rem) {
      pivot = b0 << 5;
      total_gt = above0;
      total_eq = eq0;
    } else {
      if (tid < 32u) hist[tid] = 0u;
      __syncthreads();
      for (uint32_t s = 0u; s < r_cnt; ++s) {
        const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
        if ((k >> 5) == b0) atomicAdd(&hist[k & 31u], 1u);
      }
      __syncthreads();
      find_threshold_bin_bf16<kThreads, 32u>(hist, warp_sum, rem, match);
      pivot = (b0 << 5) | match->bin;
      total_gt = above0 + match->above;
      total_eq = match->eq;
    }
  }

  const uint32_t need_ties = top_k - total_gt;
  const bool take_all_ge = (need_ties == total_eq);

  // Zero-atomic prefix-sum contiguous emit of all `gt` (or `>=` when `take_all_ge`).
  uint32_t my_gt = 0u;
  for (uint32_t s = 0u; s < r_cnt; ++s) {
    const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
    if (take_all_ge ? (k >= pivot) : (k > pivot)) ++my_gt;
  }
  uint32_t gt_tot_unused = 0u;
  uint32_t pos = cta_exclusive_sum_512(my_gt, warp_sum, lane, warp, gt_tot_unused);
  for (uint32_t s = 0u; s < r_cnt; ++s) {
    const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
    if (take_all_ge ? (k >= pivot) : (k > pivot)) {
      out_row[pos++] = map_fn(my_idx[s * kThreads]);
    }
  }
  __syncthreads();

  if (!take_all_ge && need_ties > 0u) {
    emit_tp_deterministic_ties_512(
        my_idx, my_key, r_cnt, pivot, total_eq, need_ties,
        hist, warp_sum, match, out_row + total_gt, map_fn);
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// Kernel 2.0: Static short-context bypass (`max_k_cap <= top_k` -> zero MMA, zero workspace).
__global__ void __launch_bounds__(256u, 4) fill_short_rows_only_kernel(
    const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  __shared__ int32_t s_scratch[256u];
  __shared__ uint32_t s_warp_sum[8u];
  const uint32_t row_global = blockIdx.x;
  if (row_global >= p.B * p.Q_total) return;
  const uint32_t req_b = row_global / p.Q_total;
  const uint32_t q_idx = row_global - req_b * p.Q_total;
  const uint32_t L = get_token_valid_len(p, req_b, q_idx);
  const int32_t* const mla_bt_row =
      (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;
  int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
  finish_short_row_remap<256u>(p, row_global, L, mla_bt_row, out_row, s_scratch, s_warp_sum);
#else
  (void)p;
  __trap();
#endif
}

// Kernel 2A: Thread-Private Zero-Sync L2-Hot Exact Select + Inline MLA Remap
//   (512t/CTA, 20 slots/thread = 10,240 slots, ~68.3 KiB SMEM -> 3 CTAs/SM = 444 concurrent CTAs!)
//   - Zero ballots / shuffles / atomics / bank conflicts during the entire 2x-unrolled `uint4` scan!
//   - 1-pass direct 512-bin exact histogram + zero-atomic prefix-sum emit + seamless 2-pass recovery!
struct alignas(128) TpRemapSmem {
  uint32_t hist[2048u];
  uint32_t warp_sum[32u];
  BinMatch match;
  uint32_t gt_cnt;
  uint32_t meta_req_b;
  uint32_t meta_row_global;
  uint32_t meta_L;
  uint32_t meta_total_gt;
  alignas(128) union {
    struct {
      uint32_t cand_idx[kTpSlots * 512u];
      uint16_t cand_key[kTpSlots * 512u];
    } tp;
    uint16_t direct_keys[kTpDirectCacheCap];
  } buf;
};

static_assert(sizeof(TpRemapSmem) * 3u <= 227u * 1024u, "TpRemapSmem exceeds 3-CTA/SM SM103 budget");

__global__ void __launch_bounds__(512u, 3) topk_tp_exact_remap_kernel(
    const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kThreads = 512u;
  const uint32_t row_l = blockIdx.x;
  const uint32_t chunk_rows = p.chunk_B * p.q_chunk;
  if (row_l >= chunk_rows) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* sm = reinterpret_cast<TpRemapSmem*>(smem_raw);

  pdl_wait_primary();

  // Keep row metadata in SMEM instead of holding 6+ regs live across the 2x-unrolled `uint4` scan
  // -> guarantees 0 stack frame, 0 spills at `__launch_bounds__(512u, 3)` (444 concurrent CTAs!).
  if (tid == 0u) {
    const uint32_t req_l = row_l / p.q_chunk;
    const uint32_t tq = row_l - req_l * p.q_chunk;
    const uint32_t req_b = p.req_base + req_l;
    const uint32_t q_idx = p.q_offset + tq;
    sm->meta_req_b = req_b;
    sm->meta_row_global = req_b * p.Q_total + q_idx;
    sm->meta_L = get_token_valid_len(p, req_b, q_idx);
  }
  __syncthreads();
  const uint32_t L = sm->meta_L;
  const uint32_t top_k = p.top_k;

  if (L <= top_k) {
    const uint32_t req_b = sm->meta_req_b;
    const uint32_t row_global = sm->meta_row_global;
    int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
    const int32_t* const mla_bt_row =
        (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;
    finish_short_row_remap<kThreads>(
        p, row_global, L, mla_bt_row, out_row,
        reinterpret_cast<int32_t*>(sm->hist), sm->warp_sum);
    __syncthreads();
    if (tid == 0u) pdl_trigger_secondary();
    return;
  }

  auto get_row_ptr = [&]() -> const uint16_t* {
    return p.scores + int64_t(row_l) * p.score_stride;
  };

  // Fast Path 1: `L <= 16384` -> 1-read direct SMEM cache in `sm->buf.direct_keys` (zero sampling!).
  if (L <= kTpDirectCacheCap) {
    const uint16_t* const row_ptr = get_row_ptr();
    const uint32_t req_b = sm->meta_req_b;
    const uint32_t row_global = sm->meta_row_global;
    int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
    const int32_t* const mla_bt_row =
        (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;
    uint32_t any_inv = 0u;
    auto map_fn = [&](uint32_t idx) -> int32_t {
      return map_logical_inline(p, mla_bt_row, idx, any_inv);
    };
    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
    if (tid == 0u) sm->gt_cnt = 0u;
    __syncthreads();
    scan_r0_hist_and_cache_bf16<kThreads, true>(row_ptr, L, tid, sm->hist, sm->buf.direct_keys);
    __syncthreads();

    find_threshold_bin_bf16<kThreads, 2048u>(sm->hist, sm->warp_sum, top_k, &sm->match);
    const uint32_t b0 = sm->match.bin;
    const uint32_t above0 = sm->match.above;
    const uint32_t eq0 = sm->match.eq;
    const uint32_t rem = top_k - above0;
    uint32_t pivot = b0 << 5;
    uint32_t total_gt = above0;
    uint32_t total_eq = eq0;
    const bool exact_ge = (eq0 == rem);
    if (!exact_ge) {
      if (tid < 32u) sm->hist[tid] = 0u;
      __syncthreads();
      uint32_t f0_cnt = 0u;
      for_each_smem_bf16<kThreads>(sm->buf.direct_keys, L, tid, [&](uint32_t, uint16_t key) {
        const uint32_t k = static_cast<uint32_t>(key);
        if ((k >> 5) == b0) {
          const uint32_t lo = k & 31u;
          if (lo == 0u) ++f0_cnt;
          else atomicAdd(&sm->hist[lo], 1u);
        }
      });
      const uint32_t wf0 = warp_reduce_sum_u32(f0_cnt);
      if (lane == 0u && wf0 > 0u) atomicAdd(&sm->hist[0u], wf0);
      __syncthreads();
      find_threshold_bin_bf16<kThreads, 32u>(sm->hist, sm->warp_sum, rem, &sm->match);
      pivot = (b0 << 5) | sm->match.bin;
      total_gt = above0 + sm->match.above;
      total_eq = sm->match.eq;
    }
    const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
    const bool take_all_ge = exact_ge || (need_ties == total_eq);
    // Vectorized `uint4` SMEM emit (8 keys/thread/iter -> 2 iters for L=8192!).
    emit_vec_512<true>(
        sm->buf.direct_keys, L, 0u, &sm->gt_cnt, out_row,
        [&](uint32_t k) { return take_all_ge ? (k >= pivot) : (k > pivot); },
        map_fn);
    __syncthreads();
    if (!take_all_ge && need_ties > 0u) {
      emit_deterministic_ties_vec_512<true>(
          sm->buf.direct_keys, L, 0u, pivot, need_ties, sm->warp_sum, out_row + total_gt, map_fn);
    }
    if (p.has_mla_bt != 0u && __syncthreads_or(static_cast<int>(any_inv)) != 0) {
      compact_and_count_remapped_row<kThreads>(
          out_row, top_k, p.compact_to_front != 0u,
          reinterpret_cast<int32_t*>(sm->hist), sm->warp_sum,
          &p.out_valid_counts[row_global]);
    } else if (tid == 0u) {
      p.out_valid_counts[row_global] = static_cast<int32_t>(top_k);
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger_secondary();
    return;
  }

  // Fast Path 2: Sampled-Threshold Thread-Private Zero-Sync Scan (`L > 16384`, `top_k <= 6144`)!
  if (top_k <= kMaxFastTopK) {
    constexpr uint32_t kNumSamples = kThreads * 8u;  // 4096 BF16 samples

    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
    __syncthreads();

    sample_4096_hist_bf16(get_row_ptr(), L, sm->hist, sm->buf.tp.cand_key);
    __syncthreads();

    // Target ~2816 candidates (~5.5/thread vs 22 slots -> P(any thread > 22) ~ 3e-5!).
    uint32_t target_cand = top_k + 768u;
    if (target_cand < top_k + (top_k >> 2) + 256u) target_cand = top_k + (top_k >> 2) + 256u;
    if (target_cand > 7680u) target_cand = 7680u;
    if (target_cand < top_k + 512u) target_cand = top_k + 512u;

    uint32_t s_rank =
        static_cast<uint32_t>((uint64_t(kNumSamples) * uint64_t(target_cand) + L - 1ull) / L) + 4u;
    if (s_rank > kNumSamples) s_rank = kNumSamples;
    if (s_rank < 1u) s_rank = 1u;

    find_threshold_bin_bf16<kThreads, 2048u>(sm->hist, sm->warp_sum, s_rank, &sm->match);
    const uint32_t sb0 = sm->match.bin;
    const uint32_t s_rem = s_rank - sm->match.above;

    if (tid < 32u) sm->hist[tid] = 0u;
    __syncthreads();
    uint32_t sf0 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t k = static_cast<uint32_t>(sm->buf.tp.cand_key[j * kThreads + tid]);
      if ((k >> 5) == sb0) {
        const uint32_t lo = k & 31u;
        if (lo == 0u) ++sf0;
        else atomicAdd(&sm->hist[lo], 1u);
      }
    }
    const uint32_t wsf0 = warp_reduce_sum_u32(sf0);
    if (lane == 0u && wsf0 > 0u) atomicAdd(&sm->hist[0u], wsf0);
    __syncthreads();
    find_threshold_bin_bf16<kThreads, 32u>(sm->hist, sm->warp_sum, s_rem, &sm->match);
    const uint32_t tau_key = (sb0 << 5) | sm->match.bin;
    __syncthreads();

    if (tau_key > 0u) {
      uint32_t* const my_idx = sm->buf.tp.cand_idx + tid;
      uint16_t* const my_key = sm->buf.tp.cand_key + tid;
      const uint32_t r_cnt = scan_tp_candidates_512<kTpSlots>(
          get_row_ptr(), L, 0u, tau_key, my_idx, my_key);

      const bool any_overflow = (__syncthreads_or(r_cnt > kTpSlots) != 0);
      uint32_t total_cand = 0u;
      if (!any_overflow) {
        const uint32_t ws = warp_reduce_sum_u32(r_cnt);
        if (lane == 0u) sm->warp_sum[warp] = ws;
        __syncthreads();
        total_cand = warp_reduce_sum_u32((lane < 16u) ? sm->warp_sum[lane] : 0u);
        __syncthreads();
      }

      if (!any_overflow && total_cand >= top_k) {
        const uint32_t req_b = sm->meta_req_b;
        const uint32_t row_global = sm->meta_row_global;
        int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
        const int32_t* const mla_bt_row =
            (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;
        uint32_t any_inv = 0u;
        auto map_fn = [&](uint32_t idx) -> int32_t {
          return map_logical_inline(p, mla_bt_row, idx, any_inv);
        };
        select_from_tp_candidates_512(
            my_idx, my_key, r_cnt, tau_key, top_k,
            sm->hist, sm->warp_sum, &sm->match, out_row, map_fn);
        if (p.has_mla_bt != 0u && __syncthreads_or(static_cast<int>(any_inv)) != 0) {
          compact_and_count_remapped_row<kThreads>(
              out_row, top_k, p.compact_to_front != 0u,
              reinterpret_cast<int32_t*>(sm->hist), sm->warp_sum,
              &p.out_valid_counts[row_global]);
        } else if (tid == 0u) {
          p.out_valid_counts[row_global] = static_cast<int32_t>(top_k);
        }
        __syncthreads();
        if (tid == 0u) pdl_trigger_secondary();
        return;
      }
    }
  }

  // Exact Recovery Path (adversarial / all-ties / all-NaN / overflow / underflow / top_k > 6144).
  for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist[b] = 0u;
  if (tid == 0u) sm->gt_cnt = 0u;
  __syncthreads();

  scan_r0_hist_and_cache_bf16<kThreads, false>(get_row_ptr(), L, tid, sm->hist, nullptr);
  __syncthreads();

  find_threshold_bin_bf16<kThreads, 2048u>(sm->hist, sm->warp_sum, top_k, &sm->match);
  const uint32_t b0 = sm->match.bin;
  const uint32_t above0 = sm->match.above;
  const uint32_t eq0 = sm->match.eq;
  const uint32_t rem0 = top_k - above0;

  uint32_t pivot = b0 << 5;
  uint32_t total_gt = above0;
  uint32_t total_eq = eq0;
  const bool exact_ge = (eq0 == rem0);

  if (!exact_ge) {
    if (tid < 32u) sm->hist[tid] = 0u;
    __syncthreads();
    uint32_t f0_cnt = 0u;
    for_each_logit_bf16<kThreads>(get_row_ptr(), L, tid, [&](uint32_t, uint16_t key) {
      const uint32_t k = static_cast<uint32_t>(key);
      if ((k >> 5) == b0) {
        const uint32_t lo = k & 31u;
        if (lo == 0u) ++f0_cnt;
        else atomicAdd(&sm->hist[lo], 1u);
      }
    });
    const uint32_t wf0 = warp_reduce_sum_u32(f0_cnt);
    if (lane == 0u && wf0 > 0u) atomicAdd(&sm->hist[0u], wf0);
    __syncthreads();
    find_threshold_bin_bf16<kThreads, 32u>(sm->hist, sm->warp_sum, rem0, &sm->match);
    pivot = (b0 << 5) | sm->match.bin;
    total_gt = above0 + sm->match.above;
    total_eq = sm->match.eq;
  }

  if (tid == 0u) sm->meta_total_gt = total_gt;
  __syncthreads();

  const uint32_t req_b = sm->meta_req_b;
  const uint32_t row_global = sm->meta_row_global;
  int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
  const int32_t* const mla_bt_row =
      (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;
  uint32_t any_inv = 0u;
  auto map_fn = [&](uint32_t idx) -> int32_t {
    return map_logical_inline(p, mla_bt_row, idx, any_inv);
  };

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  if (take_all_ge || total_gt > 0u) {
    emit_vec_512<false>(
        get_row_ptr(), L, 0u, &sm->gt_cnt, out_row,
        [&](uint32_t k) { return take_all_ge ? (k >= pivot) : (k > pivot); },
        map_fn);
    __syncthreads();
  }
  if (!take_all_ge && need_ties > 0u) {
    emit_deterministic_ties_vec_512<false>(
        get_row_ptr(), L, 0u, pivot, need_ties, sm->warp_sum, out_row + sm->meta_total_gt, map_fn);
  }

  if (p.has_mla_bt != 0u && __syncthreads_or(static_cast<int>(any_inv)) != 0) {
    compact_and_count_remapped_row<kThreads>(
        out_row, top_k, p.compact_to_front != 0u,
        reinterpret_cast<int32_t*>(sm->hist), sm->warp_sum,
        &p.out_valid_counts[sm->meta_row_global]);
  } else if (tid == 0u) {
    p.out_valid_counts[sm->meta_row_global] = static_cast<int32_t>(top_k);
  }
  __syncthreads();
  if (tid == 0u) pdl_trigger_secondary();
#else
  (void)p;
  __trap();
#endif
}

// Kernel 2C: Portable SM103 DSMEM Cluster Cooperative Select + Inline MLA Remap
//   (CS in {2, 4, 8}, 512t/CTA, 160 KiB SMEM union/CTA):
//   - Cached (`slice <= 81920`): 1 L2 read into SMEM key cache + histogram-derived rank counts (no Pass 3)
//     + single-scan `uint4` emit.
//   - Uncached (`slice > 81920`, e.g. L = 328K..1M+): Cluster Sampled-Threshold Single-Pass `__hge2` scan
//     into 48-slot/thread SMEM union (0 atomics, 1 L2/HBM read, full cluster SM occupancy!) + seamless
//     vectorized `uint4` exact radix recovery.
struct alignas(128) ClusterRemapSmem {
  uint32_t hist_local[2048u];
  uint32_t hist_global[2048u];
  uint32_t warp_sum[32u];
  BinMatch match;
  uint32_t rank_gt;
  uint32_t rank_eq;
  uint32_t gt_cnt;
  uint32_t eq_cnt;
  uint32_t my_gt_base;
  uint32_t my_eq_base;
  uint32_t rank_any_inv;
  uint32_t rank_cand_cnt;
  uint32_t rank_overflow;
  alignas(128) union {
    uint16_t s_keys[kClusterCacheCap];
    struct {
      uint32_t cand_idx[kClusterTpSlots * 512u];
      uint16_t cand_key[kClusterTpSlots * 512u];
    } tp;
  } buf;
};

static_assert(sizeof(ClusterRemapSmem) <= 227u * 1024u, "ClusterRemapSmem exceeds SM103 227 KiB limit");

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kCS, uint32_t kBins>
__device__ __forceinline__ void cluster_reduce_and_find_bf16(
    ClusterRemapSmem* sm, uint32_t rank, uint32_t target) {
  constexpr uint32_t kThreads = 512u;
  const uint32_t tid = threadIdx.x;

  cluster_sync();
  if (rank == 0u) {
    for (uint32_t b = tid; b < kBins; b += kThreads) {
      uint32_t sum = sm->hist_local[b];
#pragma unroll
      for (uint32_t r = 1u; r < kCS; ++r) sum += dsmem_ld_u32(&sm->hist_local[b], r);
      sm->hist_global[b] = sum;
    }
    __syncthreads();
    find_threshold_bin_bf16<kThreads, kBins>(sm->hist_global, sm->warp_sum, target, &sm->match);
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
__device__ __forceinline__ void cluster_prefix_gt_eq(
    ClusterRemapSmem* sm, uint32_t rank, uint32_t tid) {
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
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kCS>
__global__ void __launch_bounds__(512u, 1) topk_cluster_remap_kernel(
    const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kWarps = 16u;
  const uint32_t rank = blockIdx.x;
  const uint32_t row_l = blockIdx.y;
  const uint32_t chunk_rows = p.chunk_B * p.q_chunk;
  if (row_l >= chunk_rows) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* sm = reinterpret_cast<ClusterRemapSmem*>(smem_raw);
  uint16_t* const s_keys = sm->buf.s_keys;

  pdl_wait_primary();

  const uint32_t req_l = row_l / p.q_chunk;
  const uint32_t tq = row_l - req_l * p.q_chunk;
  const uint32_t req_b = p.req_base + req_l;
  const uint32_t q_idx = p.q_offset + tq;
  const uint32_t row_global = req_b * p.Q_total + q_idx;
  const uint32_t L = get_token_valid_len(p, req_b, q_idx);
  const uint32_t top_k = p.top_k;
  int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
  const int32_t* const mla_bt_row =
      (p.has_mla_bt != 0u) ? (p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0) : nullptr;

  if (L <= top_k) {
    if (rank == 0u) {
      finish_short_row_remap<kThreads>(
          p, row_global, L, mla_bt_row, out_row,
          reinterpret_cast<int32_t*>(sm->hist_local), sm->warp_sum);
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger_secondary();
    return;
  }

  const uint32_t slice = (((L + kCS - 1u) / kCS) + 7u) & ~7u;
  const uint64_t my_start64 = uint64_t(rank) * slice;
  const uint32_t my_start = (my_start64 < L) ? static_cast<uint32_t>(my_start64) : L;
  const uint32_t my_end = (my_start64 + slice < L) ? static_cast<uint32_t>(my_start64 + slice) : L;
  const uint32_t my_len = my_end - my_start;
  const bool cached = (slice <= kClusterCacheCap);
  const uint16_t* const my_ptr = p.scores + int64_t(row_l) * p.score_stride + my_start;

  uint32_t any_inv = 0u;
  auto map_fn = [&](uint32_t idx) -> int32_t {
    return map_logical_inline(p, mla_bt_row, idx, any_inv);
  };

  bool tp_done = false;

  // Uncached Fast Path (`slice > 81920`, e.g. L = 328K..1M+):
  //   Cluster Sampled-Threshold Single-Pass `uint4` `__hge2` scan into 48-slot/thread SMEM union.
  //   1 L2/HBM read, 0 atomics during scan, 0 GMEM re-reads, full cluster SM occupancy!
  if (!cached && top_k <= kMaxFastTopK) {
    constexpr uint32_t kRankSamples = kThreads * 8u;         // 4096 samples / rank
    constexpr uint32_t kTotalSamples = kCS * kRankSamples;   // 8192 / 16384 / 32768 total

    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist_local[b] = 0u;
    __syncthreads();
    sample_4096_hist_bf16(my_ptr, my_len, sm->hist_local, sm->buf.tp.cand_key);
    __syncthreads();

    uint32_t target_cand = top_k + 1536u;
    if (target_cand < top_k + (top_k >> 2) + 512u) target_cand = top_k + (top_k >> 2) + 512u;
    const uint32_t max_target = kCS * 4096u;
    if (target_cand > max_target) target_cand = max_target;
    if (target_cand < top_k + 512u) target_cand = top_k + 512u;

    uint32_t s_rank = static_cast<uint32_t>(
        (uint64_t(kTotalSamples) * uint64_t(target_cand) + L - 1ull) / L) + 8u;
    if (s_rank > kTotalSamples) s_rank = kTotalSamples;
    if (s_rank < 1u) s_rank = 1u;

    cluster_reduce_and_find_bf16<kCS, 2048u>(sm, rank, s_rank);
    const uint32_t sb0 = sm->match.bin;
    const uint32_t s_rem = s_rank - sm->match.above;

    if (tid < 32u) sm->hist_local[tid] = 0u;
    __syncthreads();
    uint32_t sf0 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t k = static_cast<uint32_t>(sm->buf.tp.cand_key[j * kThreads + tid]);
      if ((k >> 5) == sb0) {
        const uint32_t lo = k & 31u;
        if (lo == 0u) ++sf0;
        else atomicAdd(&sm->hist_local[lo], 1u);
      }
    }
    const uint32_t wsf0 = warp_reduce_sum_u32(sf0);
    if (lane == 0u && wsf0 > 0u) atomicAdd(&sm->hist_local[0u], wsf0);
    __syncthreads();
    cluster_reduce_and_find_bf16<kCS, 32u>(sm, rank, s_rem);
    const uint32_t tau_key = (sb0 << 5) | sm->match.bin;

    if (tau_key > 0u) {
      uint32_t* const my_idx = sm->buf.tp.cand_idx + tid;
      uint16_t* const my_key = sm->buf.tp.cand_key + tid;
      const uint32_t r_cnt = scan_tp_candidates_512<kClusterTpSlots>(
          my_ptr, my_len, my_start, tau_key, my_idx, my_key);

      const uint32_t my_ov = (__syncthreads_or(r_cnt > kClusterTpSlots) != 0) ? 1u : 0u;
      const uint32_t ws_c = warp_reduce_sum_u32(r_cnt);
      if (lane == 0u) sm->warp_sum[warp] = ws_c;
      __syncthreads();
      if (warp == 0u) {
        const uint32_t b_cand = warp_reduce_sum_u32((lane < kWarps) ? sm->warp_sum[lane] : 0u);
        if (lane == 0u) {
          sm->rank_cand_cnt = b_cand;
          sm->rank_overflow = my_ov;
        }
      }
      __syncthreads();
      cluster_sync();
      if (tid == 0u) {
        uint32_t tot_c = 0u;
        uint32_t any_ov = 0u;
#pragma unroll
        for (uint32_t r = 0u; r < kCS; ++r) {
          tot_c += dsmem_ld_u32(&sm->rank_cand_cnt, r);
          any_ov |= dsmem_ld_u32(&sm->rank_overflow, r);
        }
        sm->gt_cnt = tot_c;
        sm->eq_cnt = any_ov;
      }
      __syncthreads();
      cluster_sync();

      if (sm->eq_cnt == 0u && sm->gt_cnt >= top_k) {
        // Exact in-SMEM cluster selection over ~2 candidates/thread (ZERO GMEM reads!).
        sm->hist_local[tid] = 0u;
        __syncthreads();
        uint32_t d0_cnt = 0u;
        uint32_t ov_cnt = 0u;
        for (uint32_t s = 0u; s < r_cnt; ++s) {
          const uint16_t ok = bf16_bits_to_ordered(my_key[s * kThreads]);
          my_key[s * kThreads] = ok;
          const uint32_t k_u = static_cast<uint32_t>(ok);
          const uint32_t d = (k_u >= tau_key) ? (k_u - tau_key) : 0u;
          if (d == 0u) ++d0_cnt;
          else if (d >= 511u) ++ov_cnt;
          else atomicAdd(&sm->hist_local[d], 1u);
        }
        const uint32_t wd0 = warp_reduce_sum_u32(d0_cnt);
        const uint32_t wov = warp_reduce_sum_u32(ov_cnt);
        if (lane == 0u) {
          if (wd0 > 0u) atomicAdd(&sm->hist_local[0u], wd0);
          if (wov > 0u) atomicAdd(&sm->hist_local[511u], wov);
        }
        __syncthreads();

        cluster_reduce_and_find_bf16<kCS, 512u>(sm, rank, top_k);

        uint32_t pivot = 0u;
        uint32_t total_gt = 0u;
        uint32_t total_eq = 0u;
        bool take_all_ge = false;

        if (sm->match.bin < 511u) {
          pivot = tau_key + sm->match.bin;
          total_gt = sm->match.above;
          total_eq = sm->match.eq;
          take_all_ge = ((top_k - total_gt) == total_eq);
        } else {
          // Extreme dynamic range (>16x span above tau_key): in-SMEM 2048+32 cluster radix select.
          for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist_local[b] = 0u;
          __syncthreads();
          for (uint32_t s = 0u; s < r_cnt; ++s) {
            atomicAdd(&sm->hist_local[static_cast<uint32_t>(my_key[s * kThreads]) >> 5], 1u);
          }
          __syncthreads();
          cluster_reduce_and_find_bf16<kCS, 2048u>(sm, rank, top_k);
          const uint32_t b0 = sm->match.bin;
          const uint32_t above0 = sm->match.above;
          const uint32_t eq0 = sm->match.eq;
          const uint32_t rem = top_k - above0;
          if (eq0 == rem) {
            pivot = b0 << 5;
            total_gt = above0;
            total_eq = eq0;
            take_all_ge = true;
          } else {
            if (tid < 32u) sm->hist_local[tid] = 0u;
            __syncthreads();
            for (uint32_t s = 0u; s < r_cnt; ++s) {
              const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
              if ((k >> 5) == b0) atomicAdd(&sm->hist_local[k & 31u], 1u);
            }
            __syncthreads();
            cluster_reduce_and_find_bf16<kCS, 32u>(sm, rank, rem);
            pivot = (b0 << 5) | sm->match.bin;
            total_gt = above0 + sm->match.above;
            total_eq = sm->match.eq;
            take_all_ge = ((top_k - total_gt) == total_eq);
          }
        }

        uint32_t my_gt = 0u;
        uint32_t my_eq = 0u;
        for (uint32_t s = 0u; s < r_cnt; ++s) {
          const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
          if (take_all_ge) {
            if (k >= pivot) ++my_gt;
          } else {
            if (k > pivot) ++my_gt;
            else if (k == pivot) ++my_eq;
          }
        }
        const uint32_t w_gt = warp_reduce_sum_u32(my_gt);
        const uint32_t w_eq = warp_reduce_sum_u32(my_eq);
        if (lane == 0u) {
          sm->warp_sum[warp] = w_gt;
          sm->hist_global[warp] = w_eq;
        }
        __syncthreads();
        if (warp == 0u) {
          const uint32_t b_gt = warp_reduce_sum_u32((lane < kWarps) ? sm->warp_sum[lane] : 0u);
          const uint32_t b_eq = warp_reduce_sum_u32((lane < kWarps) ? sm->hist_global[lane] : 0u);
          if (lane == 0u) {
            sm->rank_gt = b_gt;
            sm->rank_eq = b_eq;
          }
        }
        cluster_prefix_gt_eq<kCS>(sm, rank, tid);

        const uint32_t my_gt_base = sm->my_gt_base;
        const uint32_t my_eq_base = sm->my_eq_base;
        const uint32_t local_gt = sm->rank_gt;
        const uint32_t local_eq = sm->rank_eq;
        const uint32_t need_ties = take_all_ge ? 0u : (top_k - total_gt);
        const uint32_t my_eq_quota =
            (!take_all_ge && my_eq_base < need_ties)
                ? ((local_eq < (need_ties - my_eq_base)) ? local_eq : (need_ties - my_eq_base))
                : 0u;
        const uint32_t my_eq_before = (my_eq_base < need_ties) ? my_eq_base : need_ties;
        const uint32_t my_out_base = my_gt_base + my_eq_before;
        const bool rank_emit_ge = take_all_ge || (my_eq_quota == local_eq && local_eq > 0u);
        const uint32_t rank_emit_cnt = rank_emit_ge ? (local_gt + local_eq) : local_gt;

        if (rank_emit_cnt > 0u) {
          const uint32_t my_emit = rank_emit_ge ? (my_gt + my_eq) : my_gt;
          uint32_t tot_unused = 0u;
          uint32_t pos = my_out_base + cta_exclusive_sum_512(my_emit, sm->warp_sum, lane, warp, tot_unused);
          for (uint32_t s = 0u; s < r_cnt; ++s) {
            const uint32_t k = static_cast<uint32_t>(my_key[s * kThreads]);
            if (rank_emit_ge ? (k >= pivot) : (k > pivot)) {
              out_row[pos++] = map_fn(my_idx[s * kThreads]);
            }
          }
          __syncthreads();
        }
        if (!take_all_ge && my_eq_quota > 0u && my_eq_quota < local_eq) {
          emit_tp_deterministic_ties_512(
              my_idx, my_key, r_cnt, pivot, local_eq, my_eq_quota,
              sm->hist_local, sm->warp_sum, &sm->match,
              out_row + my_out_base + local_gt, map_fn);
        }
        tp_done = true;
      }
    }
  }

  // Exact Radix Path (`cached == true` OR uncached adversarial recovery):
  //   Pass 3 is eliminated completely by deriving per-rank `(rank_gt, rank_eq)` from `sm->hist_local`.
  //   Pass 4/5 use vectorized 128-bit `uint4` loads and fused `>=` emit on non-splitting ranks.
  if (!tp_done) {
    for (uint32_t b = tid; b < 2048u; b += kThreads) sm->hist_local[b] = 0u;
    __syncthreads();

    if (my_len > 0u) {
      if (cached) {
        scan_r0_hist_and_cache_bf16<kThreads, true>(my_ptr, my_len, tid, sm->hist_local, s_keys);
      } else {
        scan_r0_hist_and_cache_bf16<kThreads, false>(my_ptr, my_len, tid, sm->hist_local, nullptr);
      }
    }
    __syncthreads();

    cluster_reduce_and_find_bf16<kCS, 2048u>(sm, rank, top_k);
    const uint32_t b0 = sm->match.bin;
    const uint32_t above0 = sm->match.above;
    const uint32_t eq0 = sm->match.eq;
    const uint32_t rem = top_k - above0;

    uint32_t pivot = b0 << 5;
    uint32_t total_gt = above0;
    const bool exact_ge = (eq0 == rem);

    // Derive rank's coarse > (or >= if exact_ge) count directly from `sm->hist_local` (eliminates Pass 3!).
    uint32_t c_gt = 0u;
    const uint32_t b_min = exact_ge ? b0 : (b0 + 1u);
    for (uint32_t b = tid; b < 2048u; b += kThreads) {
      if (b >= b_min) c_gt += sm->hist_local[b];
    }
    const uint32_t w_cgt = warp_reduce_sum_u32(c_gt);
    if (lane == 0u) sm->warp_sum[warp] = w_cgt;
    __syncthreads();
    uint32_t rank_gt_coarse = 0u;
    if (warp == 0u) {
      rank_gt_coarse = warp_reduce_sum_u32((lane < kWarps) ? sm->warp_sum[lane] : 0u);
    }
    __syncthreads();

    if (!exact_ge) {
      if (tid < 32u) sm->hist_local[tid] = 0u;
      __syncthreads();
      uint32_t f0_cnt = 0u;
      if (my_len > 0u) {
        auto accum_fine = [&](uint32_t, uint16_t key) {
          const uint32_t k = static_cast<uint32_t>(key);
          if ((k >> 5) == b0) {
            const uint32_t lo = k & 31u;
            if (lo == 0u) ++f0_cnt;
            else atomicAdd(&sm->hist_local[lo], 1u);
          }
        };
        if (cached) {
          for_each_smem_bf16<kThreads>(s_keys, my_len, tid, accum_fine);
        } else {
          for_each_logit_bf16<kThreads>(my_ptr, my_len, tid, accum_fine);
        }
      }
      const uint32_t wf0 = warp_reduce_sum_u32(f0_cnt);
      if (lane == 0u && wf0 > 0u) atomicAdd(&sm->hist_local[0u], wf0);
      __syncthreads();
      cluster_reduce_and_find_bf16<kCS, 32u>(sm, rank, rem);
      const uint32_t b1 = sm->match.bin;
      pivot = (b0 << 5) | b1;
      total_gt = above0 + sm->match.above;

      if (warp == 0u) {
        const uint32_t f_gt = warp_reduce_sum_u32((lane > b1) ? sm->hist_local[lane] : 0u);
        if (lane == 0u) {
          sm->rank_gt = rank_gt_coarse + f_gt;
          sm->rank_eq = sm->hist_local[b1];
          sm->gt_cnt = 0u;
          sm->eq_cnt = 0u;
        }
      }
    } else if (tid == 0u) {
      sm->rank_gt = rank_gt_coarse;
      sm->rank_eq = 0u;
      sm->gt_cnt = 0u;
      sm->eq_cnt = 0u;
    }

    cluster_prefix_gt_eq<kCS>(sm, rank, tid);

    const uint32_t my_gt_base = sm->my_gt_base;
    const uint32_t my_eq_base = sm->my_eq_base;
    const uint32_t local_gt = sm->rank_gt;
    const uint32_t local_eq = sm->rank_eq;

    const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
    const uint32_t my_eq_quota =
        (!exact_ge && my_eq_base < need_ties)
            ? ((local_eq < (need_ties - my_eq_base)) ? local_eq : (need_ties - my_eq_base))
            : 0u;
    const uint32_t my_eq_before = (my_eq_base < need_ties) ? my_eq_base : need_ties;
    const uint32_t my_out_base = my_gt_base + my_eq_before;
    const bool rank_emit_ge = exact_ge || (my_eq_quota == local_eq && local_eq > 0u);
    const uint32_t rank_emit_cnt = rank_emit_ge ? (local_gt + local_eq) : local_gt;

    if (rank_emit_cnt > 0u) {
      auto pred_gt = [&](uint32_t k) { return rank_emit_ge ? (k >= pivot) : (k > pivot); };
      if (cached) {
        emit_vec_512<true>(s_keys, my_len, my_start, &sm->gt_cnt, out_row + my_out_base, pred_gt, map_fn);
      } else {
        emit_vec_512<false>(my_ptr, my_len, my_start, &sm->gt_cnt, out_row + my_out_base, pred_gt, map_fn);
      }
      __syncthreads();
    }

    if (!exact_ge && my_eq_quota > 0u && my_eq_quota < local_eq) {
      int32_t* const out_eq = out_row + my_out_base + local_gt;
      if (cached) {
        emit_deterministic_ties_vec_512<true>(
            s_keys, my_len, my_start, pivot, my_eq_quota, sm->warp_sum, out_eq, map_fn);
      } else {
        emit_deterministic_ties_vec_512<false>(
            my_ptr, my_len, my_start, pivot, my_eq_quota, sm->warp_sum, out_eq, map_fn);
      }
    }
  }

  if (p.has_mla_bt != 0u) {
    const uint32_t my_inv = (__syncthreads_or(static_cast<int>(any_inv)) != 0) ? 1u : 0u;
    if (tid == 0u) sm->rank_any_inv = my_inv;
    __threadfence();
    cluster_sync();
    if (rank == 0u) {
      uint32_t any_r = sm->rank_any_inv;
#pragma unroll
      for (uint32_t r = 1u; r < kCS; ++r) any_r |= dsmem_ld_u32(&sm->rank_any_inv, r);
      if (any_r != 0u) {
        compact_and_count_remapped_row<kThreads>(
            out_row, top_k, p.compact_to_front != 0u,
            reinterpret_cast<int32_t*>(sm->hist_local), sm->warp_sum,
            &p.out_valid_counts[row_global]);
      } else if (tid == 0u) {
        p.out_valid_counts[row_global] = static_cast<int32_t>(top_k);
      }
    }
    cluster_sync();
  } else if (rank == 0u && tid == 0u) {
    p.out_valid_counts[row_global] = static_cast<int32_t>(top_k);
  }
  __syncthreads();
  if (tid == 0u) pdl_trigger_secondary();
#else
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Path 2: General SM103 tcgen05 Kernel (arbitrary H, block_size, alignment, strides)
//   1 CTA (128 threads, 4 warps) per `(b, q_idx)` row, exact 2-pass 256-bin coarse +
//   256-bin fine BF16-ordered radix Top-K + optional fused BF16 Q quant & inline MLA remap.
//   Zero workspace required!
// ---------------------------------------------------------------------------

struct alignas(1024) GenTopkSmem {
  alignas(1024) uint8_t sA[kTileK * kRowBytes];        // 8 KiB MXFP4 / 16 KiB FP8
  alignas(1024) uint8_t sB[kFastHeads * kRowBytes];    // 2 KiB MXFP4 / 4 KiB FP8
  alignas(128) uint32_t sSc[kTileK];                   // 512 B
  alignas(128) uint32_t sQsc[kTileK];                  // 512 B
  alignas(128) float sW[kFastHeads];                   // 128 B
  alignas(128) uint32_t hist[256u];                    // 1 KiB
  alignas(128) int32_t remap_buf[1024u];               // 4 KiB
  uint32_t warp_sum[4u];
  uint32_t match_bin;
  uint32_t match_above;
  uint32_t match_eq;
  uint32_t gt_off;
  uint32_t eq_off;
  alignas(8) uint64_t mma_done;
  uint32_t tmem_base;
};

static_assert(sizeof(GenTopkSmem) <= 48u * 1024u, "GenTopkSmem fits in 48 KiB SMEM");

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ void find_bin_256_128(
    const uint32_t* hist256, uint32_t* warp_sum, uint32_t target,
    uint32_t& out_bin, uint32_t& out_above, uint32_t& out_eq, uint32_t tid) {
  const uint32_t lane = tid & 31u;
  const uint32_t w = tid >> 5;
  const uint32_t c0 = hist256[tid * 2u + 0u];
  const uint32_t c1 = hist256[tid * 2u + 1u];
  const uint32_t s = c0 + c1;
  const uint32_t w_incl = warp_inclusive_sum_u32(s, lane);
  if (lane == 31u) warp_sum[w] = w_incl;
  __syncthreads();

  const uint32_t w0 = warp_sum[0], w1 = warp_sum[1], w2 = warp_sum[2], w3 = warp_sum[3];
  const uint32_t tot = w0 + w1 + w2 + w3;
  const uint32_t bw = (w == 0u) ? 0u : ((w == 1u) ? w0 : ((w == 2u) ? (w0 + w1) : (w0 + w1 + w2)));
  uint32_t above = tot - (bw + w_incl);
  if (above < target && above + s >= target) {
    if (above + c1 >= target) {
      out_bin = tid * 2u + 1u;
      out_above = above;
      out_eq = c1;
    } else {
      out_bin = tid * 2u + 0u;
      out_above = above + c1;
      out_eq = c0;
    }
  }
  __syncthreads();
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

__global__ void __launch_bounds__(kGenThreads, 1) fused_mqa_topk_paged_general_kernel(
    const __grid_constant__ PagedFusedParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kGenTmemCols = 64u;
  constexpr uint32_t kChunksPerRow = kRowBytes / 16u;
  extern __shared__ __align__(1024) uint8_t gen_raw[];
  GenTopkSmem& smem = *reinterpret_cast<GenTopkSmem*>(gen_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lmask = get_lanemask_lt();

  pdl_wait_primary();
  if (warp == 0u) {
    if (lane == 0u) {
      mbar_init(&smem.mma_done, 1u);
      fence_barrier_init();
    }
    __syncwarp();
    tmem_alloc(&smem.tmem_base, kGenTmemCols);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = smem.tmem_base;
  const uint64_t a_desc = kIsFp4 ? make_sw64_desc(to_shared(smem.sA)) : make_sw128_desc(to_shared(smem.sA));
  const uint64_t b_desc = kIsFp4 ? make_sw64_desc(to_shared(smem.sB)) : make_sw128_desc(to_shared(smem.sB));

  uint32_t mma_phase = 0u;
  const uint32_t total_rows = p.B * p.Q_total;
  const uint32_t top_k = p.top_k;

  auto load_q_chunk = [&](uint32_t req_b, uint32_t q_idx, uint32_t h0, uint32_t nh) {
    if (p.q_is_bf16 != 0u) {
      const __nv_bfloat16* const q_tok =
          p.q_bf16 + int64_t(req_b) * p.q_stride_b + int64_t(q_idx) * p.q_stride_q;
      if constexpr (kIsFp4) {
        const uint32_t h = tid >> 2;
        const uint32_t grp = tid & 3u;
        uint8_t ue8m0 = 127u;
        uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (h < nh) {
          const __nv_bfloat16* const qp = q_tok + int64_t(h0 + h) * p.q_stride_h + int64_t(grp) * 32;
          const uint4 r0 = load_bf16x8_raw(qp + 0);
          const uint4 r1 = load_bf16x8_raw(qp + 8);
          const uint4 r2 = load_bf16x8_raw(qp + 16);
          const uint4 r3 = load_bf16x8_raw(qp + 24);
          const float amax = fmaxf(fmaxf(bf16x8_amax(r0), bf16x8_amax(r1)),
                                   fmaxf(bf16x8_amax(r2), bf16x8_amax(r3)));
          float inv_scale;
          mxfp4_group_scale(amax, inv_scale, ue8m0);
          out_u4 = make_uint4(
              pack_bf16x8_to_e2m1x8(r0, inv_scale),
              pack_bf16x8_to_e2m1x8(r1, inv_scale),
              pack_bf16x8_to_e2m1x8(r2, inv_scale),
              pack_bf16x8_to_e2m1x8(r3, inv_scale));
        }
        const uint32_t dst_c = grp ^ ((h >> 1) & 3u);
        *reinterpret_cast<uint4*>(smem.sB + h * 64u + dst_c * 16u) = out_u4;
        const uint32_t base_l = (lane & ~3u);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(ue8m0), static_cast<int>(base_l + 0u));
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(ue8m0), static_cast<int>(base_l + 1u));
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(ue8m0), static_cast<int>(base_l + 2u));
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(ue8m0), static_cast<int>(base_l + 3u));
        if (grp == 0u) {
          smem.sQsc[h] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
          smem.sW[h] = (h < nh) ? (load_weight_f32(p, req_b, q_idx, h0 + h) * p.weight_scale) : 0.0f;
        }
        if (tid >= kFastHeads && tid < 128u) smem.sQsc[tid] = 0u;
      } else {
        for (uint32_t h_base = 0u; h_base < kFastHeads; h_base += 16u) {
          const uint32_t h = h_base + (tid >> 3);
          const uint32_t l = tid & 7u;
          uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
          uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
          float amax = 0.0f;
          if (h < nh) {
            const __nv_bfloat16* const qp = q_tok + int64_t(h0 + h) * p.q_stride_h + int64_t(l) * 16;
            r0 = load_bf16x8_raw(qp + 0);
            r1 = load_bf16x8_raw(qp + 8);
            amax = fmaxf(bf16x8_amax(r0), bf16x8_amax(r1));
          }
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
          uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
          float scale = 1.0f;
          if (h < nh) {
            float inv_scale;
            ue8m0_fp8_scale_and_inv(amax, scale, inv_scale);
            const uint2 lo = pack_bf16x8_to_e4m3x8(r0, inv_scale);
            const uint2 hi = pack_bf16x8_to_e4m3x8(r1, inv_scale);
            out_u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
          }
          const uint32_t dst_c = l ^ (h & 7u);
          *reinterpret_cast<uint4*>(smem.sB + h * 128u + dst_c * 16u) = out_u4;
          if (l == 0u) {
            smem.sW[h] = (h < nh) ? ((load_weight_f32(p, req_b, q_idx, h0 + h) * scale) * p.weight_scale) : 0.0f;
          }
        }
      }
    } else {
      const uint8_t* const q_tok =
          p.q_u8 + int64_t(req_b) * p.q_stride_b + int64_t(q_idx) * p.q_stride_q;
      for (uint32_t idx = tid; idx < kFastHeads * kChunksPerRow; idx += kGenThreads) {
        const uint32_t h = idx / kChunksPerRow;
        const uint32_t c = idx - h * kChunksPerRow;
        const uint32_t dst_c = kIsFp4 ? (c ^ ((h >> 1) & 3u)) : (c ^ (h & 7u));
        const uint4 v = (h < nh)
            ? load_u128_any(q_tok + int64_t(h0 + h) * p.q_stride_h + int64_t(c) * 16)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem.sB + h * kRowBytes + dst_c * 16u) = v;
      }
      if (tid < kFastHeads) {
        smem.sW[tid] = (tid < nh) ? load_weight_f32(p, req_b, q_idx, h0 + tid) : 0.0f;
      }
      if constexpr (kIsFp4) {
        if (tid < kFastHeads) {
          smem.sQsc[tid] = (tid < nh)
              ? __ldg(p.q_scales + int64_t(req_b) * p.qsc_stride_b + int64_t(q_idx) * p.qsc_stride_q + h0 + tid)
              : 0u;
        } else {
          smem.sQsc[tid] = 0u;
        }
      }
    }
    __syncthreads();
    if constexpr (kIsFp4) {
      if (warp == 0u) {
        transpose_scales_128(smem.sQsc, lane);
        fence_proxy_async_shared();
        __syncwarp();
        if (elect_one()) tc_cp_32x128b_warpx4(tmem + 36u, make_scale_desc(to_shared(smem.sQsc)));
      }
    } else {
      fence_proxy_async_shared();
    }
    __syncthreads();
  };

  auto score_tile_ordered_u16 = [&](uint32_t req_b, uint32_t q_idx, uint32_t k0, uint32_t vlen) -> uint16_t {
    const int32_t* const bt_row = p.block_table + int64_t(req_b) * p.bt_row_stride;
    const uint32_t k_idx = k0 + tid;
    const uint32_t page_idx = k_idx / p.block_size;
    const uint32_t tok_in_page = k_idx - page_idx * p.block_size;
    int32_t phys_p = 0;
    if (k_idx < vlen && page_idx < p.max_num_blocks) {
      const int32_t raw_p = __ldg(bt_row + page_idx);
      if (raw_p >= 0 && raw_p < p.num_blocks) phys_p = raw_p;
    }
    const uint8_t* const page_ptr = p.kv_cache + int64_t(phys_p) * p.block_stride_bytes;
    const uint8_t* const k_row_ptr = page_ptr + int64_t(tok_in_page) * kRowBytes;
    const uint8_t* const sc_ptr = page_ptr + int64_t(p.block_size) * kRowBytes + int64_t(tok_in_page) * 4;
    for (uint32_t c = 0u; c < kChunksPerRow; ++c) {
      const uint32_t dst_c = kIsFp4 ? (c ^ ((tid >> 1) & 3u)) : (c ^ (tid & 7u));
      *reinterpret_cast<uint4*>(smem.sA + tid * kRowBytes + dst_c * 16u) = load_u128_any(k_row_ptr + c * 16u);
    }
    smem.sSc[tid] = load_u32_any(sc_ptr);
    __syncthreads();
    if constexpr (kIsFp4) {
      if (warp == 0u) {
        transpose_scales_128(smem.sSc, lane);
        fence_proxy_async_shared();
        __syncwarp();
        if (elect_one()) tc_cp_32x128b_warpx4(tmem + 32u, make_scale_desc(to_shared(smem.sSc)));
      }
    } else {
      fence_proxy_async_shared();
    }
    __syncthreads();

    float acc = 0.0f;
    for (uint32_t h0 = 0u; h0 < p.H; h0 += kFastHeads) {
      const uint32_t nh = ((p.H - h0) < kFastHeads) ? (p.H - h0) : kFastHeads;
      if (p.H > kFastHeads) load_q_chunk(req_b, q_idx, h0, nh);
      if (warp == 0u && elect_one()) {
        if constexpr (kIsFp4) {
          for (uint32_t kb = 0u; kb < 2u; ++kb) {
            tc_mma_mxf4(tmem, a_desc + uint64_t(2u * kb), b_desc + uint64_t(2u * kb),
                        make_mxf4_idesc(kFastHeads, kb), tmem + 32u, tmem + 36u, kb);
          }
        } else {
          const uint32_t idesc = make_fp8_idesc(kFastHeads);
          for (uint32_t kb = 0u; kb < 4u; ++kb) {
            tc_mma_fp8(tmem, a_desc + uint64_t(2u * kb), b_desc + uint64_t(2u * kb), idesc, kb);
          }
        }
        tc_commit(&smem.mma_done);
      }
      mbar_wait_cta(&smem.mma_done, mma_phase);
      mma_phase ^= 1u;
      __syncwarp();
      tc_fence_after();
      float d[32];
      tc_ld_32x32b_x32(tmem + ((warp * 32u) << 16), d);
      tc_wait_ld();
      tc_fence_before();
      float chunk_sum = 0.0f;
#pragma unroll
      for (uint32_t h = 0u; h < kFastHeads; ++h) {
        chunk_sum += fmaxf(d[h], 0.0f) * smem.sW[h];
      }
      acc += chunk_sum;
      __syncthreads();
    }
    if constexpr (!kIsFp4) acc *= decode_fp8_k_scale(smem.sSc[tid], p.mx_scale);
    return bf16_bits_to_ordered(f32_to_bf16_bits(acc));
  };

  auto finalize_gen_remap = [&](uint32_t req_b, uint32_t row_global, uint32_t vlen) {
    int32_t* const out_row = p.out_indices + int64_t(row_global) * p.out_idx_stride;
    if (p.has_mla_bt == 0u) {
      if (tid == 0u) p.out_valid_counts[row_global] = static_cast<int32_t>((vlen < top_k) ? vlen : top_k);
      return;
    }
    const int32_t* const mla_bt_row = p.mla_block_table + int64_t(req_b) * p.mla_bt_stride0;
    const uint64_t max_mla_tok = uint64_t(p.max_mla_blocks) * uint64_t(p.mla_block_size);
    const uint32_t k_eff = (vlen < top_k) ? vlen : top_k;
    const bool need_remap = (uint64_t(vlen) > max_mla_tok);
    if (!need_remap) {
      uint32_t any_inv = 0u;
      for (uint32_t c = tid; c < k_eff; c += kGenThreads) {
        bool ok = false;
        out_row[c] = remap_logical_tok(p, mla_bt_row, out_row[c], ok);
        if (!ok) any_inv = 1u;
      }
      if (__syncthreads_or(any_inv) == 0) {
        if (tid == 0u) p.out_valid_counts[row_global] = static_cast<int32_t>(k_eff);
        return;
      }
    }
    uint32_t running_valid = 0u;
    for (uint32_t base = 0u; base < k_eff; base += 1024u) {
      if (p.compact_to_front != 0u) {
        uint32_t local_valid = 0u;
        int32_t vals[8];
        uint32_t ok_mask = 0u;
        const uint32_t c0 = base + tid * 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          vals[j] = -1;
          if (c0 + j < k_eff) {
            bool ok = false;
            int32_t pv = out_row[c0 + j];
            if (need_remap) {
              pv = remap_logical_tok(p, mla_bt_row, pv, ok);
            } else {
              ok = (pv >= 0);
            }
            vals[j] = pv;
            if (ok) { ok_mask |= (1u << j); ++local_valid; }
          }
        }
        const uint32_t wi = warp_inclusive_sum_u32(local_valid, lane);
        if (lane == 31u) smem.warp_sum[warp] = wi;
        __syncthreads();
        const uint32_t w0 = smem.warp_sum[0], w1 = smem.warp_sum[1], w2 = smem.warp_sum[2], w3 = smem.warp_sum[3];
        const uint32_t ctot = w0 + w1 + w2 + w3;
        const uint32_t wb = (warp == 0u) ? 0u : ((warp == 1u) ? w0 : ((warp == 2u) ? (w0 + w1) : (w0 + w1 + w2)));
        uint32_t off = wb + (wi - local_valid);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          if (((ok_mask >> j) & 1u) != 0u) smem.remap_buf[off++] = vals[j];
        }
        __syncthreads();
        for (uint32_t i = tid; i < ctot; i += kGenThreads) out_row[running_valid + i] = smem.remap_buf[i];
        running_valid += ctot;
        __syncthreads();
      } else {
        for (uint32_t c = base + tid; c < k_eff && c < base + 1024u; c += kGenThreads) {
          bool ok = false;
          int32_t pv = out_row[c];
          if (need_remap) {
            pv = remap_logical_tok(p, mla_bt_row, pv, ok);
            out_row[c] = pv;
          } else {
            ok = (pv >= 0);
          }
          if (ok) ++running_valid;
        }
      }
    }
    if (p.compact_to_front != 0u) {
      for (uint32_t c = running_valid + tid; c < top_k; c += kGenThreads) out_row[c] = -1;
      if (tid == 0u) p.out_valid_counts[row_global] = static_cast<int32_t>(running_valid);
    } else {
      const uint32_t ws = warp_reduce_sum_u32(running_valid);
      if (lane == 0u) smem.warp_sum[warp] = ws;
      __syncthreads();
      if (tid == 0u) {
        p.out_valid_counts[row_global] =
            static_cast<int32_t>(smem.warp_sum[0] + smem.warp_sum[1] + smem.warp_sum[2] + smem.warp_sum[3]);
      }
    }
  };

  for (uint32_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const uint32_t req_b = row / p.Q_total;
    const uint32_t q_idx = row - req_b * p.Q_total;
    const uint32_t vlen = get_token_valid_len(p, req_b, q_idx);
    int32_t* const out_row = p.out_indices + int64_t(row) * p.out_idx_stride;

    if (vlen <= top_k) {
      for (uint32_t c = tid; c < top_k; c += kGenThreads) {
        out_row[c] = (c < vlen) ? static_cast<int32_t>(c) : -1;
      }
      __syncthreads();
      finalize_gen_remap(req_b, row, vlen);
      __syncthreads();
      continue;
    }

    if (p.H <= kFastHeads) load_q_chunk(req_b, q_idx, 0u, p.H);
    const uint32_t ntiles = (vlen + kTileK - 1u) >> 7;

    // Pass 1: 256-bin coarse histogram (`ord >> 8`).
    smem.hist[tid] = 0u;
    smem.hist[128u + tid] = 0u;
    __syncthreads();
    for (uint32_t t = 0u; t < ntiles; ++t) {
      const uint32_t k0 = t * kTileK;
      const uint16_t ok = score_tile_ordered_u16(req_b, q_idx, k0, vlen);
      if (k0 + tid < vlen) atomicAdd(&smem.hist[static_cast<uint32_t>(ok) >> 8], 1u);
    }
    __syncthreads();
    find_bin_256_128(smem.hist, smem.warp_sum, top_k, smem.match_bin, smem.match_above, smem.match_eq, tid);
    const uint32_t b_thr = smem.match_bin;
    uint32_t total_gt = smem.match_above;
    uint32_t rem = top_k - total_gt;
    uint32_t pivot_u16 = b_thr << 8;

    // Pass 2: 256-bin fine histogram (`ord & 0xFF`) if coarse bin needs splitting.
    const bool exact_ge = (smem.match_eq == rem);
    if (!exact_ge) {
      smem.hist[tid] = 0u;
      smem.hist[128u + tid] = 0u;
      __syncthreads();
      for (uint32_t t = 0u; t < ntiles; ++t) {
        const uint32_t k0 = t * kTileK;
        const uint16_t ok = score_tile_ordered_u16(req_b, q_idx, k0, vlen);
        if (k0 + tid < vlen && (static_cast<uint32_t>(ok) >> 8) == b_thr) {
          atomicAdd(&smem.hist[static_cast<uint32_t>(ok) & 0xFFu], 1u);
        }
      }
      __syncthreads();
      find_bin_256_128(smem.hist, smem.warp_sum, rem, smem.match_bin, smem.match_above, smem.match_eq, tid);
      pivot_u16 = (b_thr << 8) | smem.match_bin;
      total_gt += smem.match_above;
    }
    const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);

    // Pass 3: Emit `ok > pivot_u16` (or `>= pivot_u16` when exact_ge) and first `need_ties` ties.
    if (tid == 0u) {
      smem.gt_off = 0u;
      smem.eq_off = 0u;
    }
    __syncthreads();
    for (uint32_t t = 0u; t < ntiles; ++t) {
      const uint32_t k0 = t * kTileK;
      const uint16_t ok = score_tile_ordered_u16(req_b, q_idx, k0, vlen);
      const bool valid = (k0 + tid < vlen);
      const bool is_gt = valid && (exact_ge ? (static_cast<uint32_t>(ok) >= pivot_u16)
                                            : (static_cast<uint32_t>(ok) > pivot_u16));
      const bool is_eq = !exact_ge && valid && (static_cast<uint32_t>(ok) == pivot_u16);

      const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
      if (m_gt != 0u) {
        uint32_t bpos = 0u;
        if (lane == 0u) bpos = atomicAdd(&smem.gt_off, static_cast<uint32_t>(__popc(m_gt)));
        bpos = __shfl_sync(0xFFFFFFFFu, bpos, 0);
        if (is_gt) out_row[bpos + static_cast<uint32_t>(__popc(m_gt & lmask))] = static_cast<int32_t>(k0 + tid);
      }

      const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
      if (lane == 0u) smem.warp_sum[warp] = static_cast<uint32_t>(__popc(m_eq));
      __syncthreads();
      const uint32_t w0 = smem.warp_sum[0], w1 = smem.warp_sum[1], w2 = smem.warp_sum[2], w3 = smem.warp_sum[3];
      const uint32_t etot = w0 + w1 + w2 + w3;
      if (etot > 0u) {
        const uint32_t ebase = smem.eq_off;
        if (is_eq && ebase < need_ties) {
          const uint32_t wb = (warp == 0u) ? 0u : ((warp == 1u) ? w0 : ((warp == 2u) ? (w0 + w1) : (w0 + w1 + w2)));
          const uint32_t rank = ebase + wb + static_cast<uint32_t>(__popc(m_eq & lmask));
          if (rank < need_ties) out_row[total_gt + rank] = static_cast<int32_t>(k0 + tid);
        }
        __syncthreads();
        if (tid == 0u) smem.eq_off = ebase + etot;
        __syncthreads();
      }
    }
    __syncthreads();
    finalize_gen_remap(req_b, row, vlen);
    __syncthreads();
  }

  tc_fence_before();
  __syncthreads();
  if (warp == 0u) {
    tc_fence_after();
    tmem_dealloc(tmem, kGenTmemCols);
    if (elect_one()) pdl_trigger_secondary();
  }
#else
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Host Launchers, TMA Descriptor Caches & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<int> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) return static_cast<uint32_t>(v);
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess && sm > 0) {
      cache[dev_id].store(sm, std::memory_order_relaxed);
      return static_cast<uint32_t>(sm);
    }
  }
  return 148u;
}

template <typename KernelFn>
inline void ensure_smem_configured_fn(
    KernelFn fn, std::atomic<uint8_t> (&configured)[kMaxCachedDevices], int dev_id, size_t smem_bytes) {
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices) &&
      configured[dev_id].load(std::memory_order_acquire) != 0u) {
    return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    configured[dev_id].store(1u, std::memory_order_release);
  }
}

struct TmaKCache {
  const uint8_t* ptr = nullptr;
  uint64_t num_blocks = 0;
  uint64_t block_stride = 0;
  CUtensorMap tmap{};
};

inline CUtensorMap make_tma_k_3d(const uint8_t* kv_ptr, uint64_t num_blocks, uint64_t block_stride) {
  thread_local TmaKCache c;
  if (c.ptr == kv_ptr && c.num_blocks == num_blocks && c.block_stride == block_stride) {
    return c.tmap;
  }
  CUtensorMap tmap{};
  cuuint64_t global_dim[3] = {static_cast<cuuint64_t>(kRowBytes), static_cast<cuuint64_t>(kFastPage),
                              static_cast<cuuint64_t>(num_blocks)};
  cuuint64_t global_strides[2] = {static_cast<cuuint64_t>(kRowBytes), static_cast<cuuint64_t>(block_stride)};
  cuuint32_t box_dim[3] = {kRowBytes, kFastPage, 1u};
  cuuint32_t elem_strides[3] = {1u, 1u, 1u};
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint8_t*>(kv_ptr),
      global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, kSwizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled(tmap_k) failed: CUresult=" << int(res);
  c = {kv_ptr, num_blocks, block_stride, tmap};
  return tmap;
}

struct TmaQCache {
  const uint8_t* ptr = nullptr;
  uint64_t Q_total = 0;
  uint64_t B = 0;
  uint64_t stride_q = 0;
  uint64_t stride_b = 0;
  CUtensorMap tmap{};
};

inline CUtensorMap make_tma_q_4d(
    const uint8_t* q_ptr, uint64_t Q_total, uint64_t B, uint64_t q_stride_q, uint64_t q_stride_b) {
  thread_local TmaQCache c;
  if (c.ptr == q_ptr && c.Q_total == Q_total && c.B == B &&
      c.stride_q == q_stride_q && c.stride_b == q_stride_b) {
    return c.tmap;
  }
  CUtensorMap tmap{};
  cuuint64_t global_dim[4] = {
      static_cast<cuuint64_t>(kRowBytes), static_cast<cuuint64_t>(kFastHeads),
      static_cast<cuuint64_t>(Q_total), static_cast<cuuint64_t>(B)};
  cuuint64_t global_strides[3] = {
      static_cast<cuuint64_t>(kRowBytes),
      static_cast<cuuint64_t>((Q_total > 1ull) ? q_stride_q : (kFastHeads * kRowBytes)),
      static_cast<cuuint64_t>((B > 1ull) ? q_stride_b : (Q_total * kFastHeads * kRowBytes))};
  cuuint32_t box_dim[4] = {kRowBytes, kFastHeads, 1u, 1u};
  cuuint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, const_cast<uint8_t*>(q_ptr),
      global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, kSwizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled(tmap_q) failed: CUresult=" << int(res);
  c = {q_ptr, Q_total, B, q_stride_q, q_stride_b, tmap};
  return tmap;
}

template <uint32_t kQ>
inline void launch_stage1_fast_q(
    int dev_id, uint32_t sm_count, uint64_t max_tiles_total,
    const CUtensorMap& tmap_k, const CUtensorMap& tmap_q,
    const PagedFusedParams& p, cudaStream_t stream) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  constexpr size_t kSmemBytes = sizeof(FastMqaSmem<kQ>);
  ensure_smem_configured_fn(fused_mqa_paged_fast_kernel<kQ>, configured, dev_id, kSmemBytes);

  const uint64_t max_ctas = uint64_t(sm_count) * uint64_t(fast_ctas_per_sm<kQ>());
  const uint32_t grid = static_cast<uint32_t>(
      std::max<uint64_t>(1ull, std::min<uint64_t>(max_ctas, max_tiles_total)));

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid, 1u, 1u);
  cfg.blockDim = dim3(fast_threads<kQ>(), 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, fused_mqa_paged_fast_kernel<kQ>, tmap_k, tmap_q, p));
}

inline void launch_stage1_dispatch(
    int dev_id, uint32_t sm_count, uint64_t max_tiles_total,
    const CUtensorMap& tmap_k, const CUtensorMap& tmap_q,
    const PagedFusedParams& p, cudaStream_t stream) {
  switch (p.q_chunk) {
    case 1u: launch_stage1_fast_q<1u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 2u: launch_stage1_fast_q<2u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 3u: launch_stage1_fast_q<3u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 4u: launch_stage1_fast_q<4u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 5u: launch_stage1_fast_q<5u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 6u: launch_stage1_fast_q<6u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 7u: launch_stage1_fast_q<7u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    case 8u: launch_stage1_fast_q<8u>(dev_id, sm_count, max_tiles_total, tmap_k, tmap_q, p, stream); break;
    default: TVM_FFI_ICHECK(false) << "Unsupported q_chunk=" << p.q_chunk;
  }
}

inline void launch_q_quant_fold_ws(
    uint32_t chunk_rows, const PagedFusedParams& p, cudaStream_t stream) {
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(chunk_rows, 1u, 1u);
  cfg.blockDim = dim3(kQQuantThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, q_quant_fold_ws_kernel, p));
}

inline void launch_stage2_tp_exact(
    int dev_id, uint32_t chunk_rows, const PagedFusedParams& p, cudaStream_t stream) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  constexpr size_t kSmemBytes = sizeof(TpRemapSmem);
  ensure_smem_configured_fn(topk_tp_exact_remap_kernel, configured, dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(chunk_rows, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, topk_tp_exact_remap_kernel, p));
}

template <uint32_t kCS>
inline void launch_stage2_cluster(
    int dev_id, uint32_t chunk_rows, const PagedFusedParams& p, cudaStream_t stream) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  constexpr size_t kSmemBytes = sizeof(ClusterRemapSmem);
  ensure_smem_configured_fn(topk_cluster_remap_kernel<kCS>, configured, dev_id, kSmemBytes);

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {kCS, 1u, 1u};
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kCS, chunk_rows, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, topk_cluster_remap_kernel<kCS>, p));
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_f32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunDsaFusedMqaTopkPaged(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView q_scales,
    tvm::ffi::TensorView kv_cache_u8,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView context_lens,
    tvm::ffi::TensorView per_token_lens,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView mla_block_table,
    tvm::ffi::TensorView out_indices,
    tvm::ffi::TensorView out_valid_counts,
    tvm::ffi::TensorView workspace_u8,
    int32_t top_k,
    int32_t mx_scale,
    int32_t causal_verify,
    int32_t use_per_token_lens,
    int32_t has_mla_bt,
    int32_t mla_block_size,
    int32_t compact_to_front,
    double weight_scale) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  const bool q_is_bf16 = is_bf16(q);
  TVM_FFI_ICHECK(q_is_bf16 || is_u8(q));
  TVM_FFI_ICHECK_EQ(q.ndim(), 4);
  const int64_t B64 = q.size(0);
  const int64_t Q64 = q.size(1);
  const int64_t H64 = q.size(2);
  const int64_t expected_q_last = q_is_bf16 ? static_cast<int64_t>(kHeadDim) : static_cast<int64_t>(kRowBytes);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(Q64, 1);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_EQ(q.size(3), expected_q_last);
  TVM_FFI_ICHECK_EQ(q.stride(3), 1);

  TVM_FFI_ICHECK_EQ(kv_cache_u8.ndim(), 3);
  TVM_FFI_ICHECK(is_u8(kv_cache_u8));
  const int64_t num_blocks64 = kv_cache_u8.size(0);
  const int64_t block_size64 = kv_cache_u8.size(1);
  TVM_FFI_ICHECK_GE(num_blocks64, 1);
  TVM_FFI_ICHECK_GE(block_size64, 1);
  TVM_FFI_ICHECK_EQ(kv_cache_u8.size(2), static_cast<int64_t>(kEntryBytes));
  TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(2), 1);
  if (block_size64 > 1) TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(1), static_cast<int64_t>(kEntryBytes));
  const int64_t block_stride_bytes = kv_cache_u8.stride(0);
  if (num_blocks64 > 1) TVM_FFI_ICHECK_GE(block_stride_bytes, block_size64 * static_cast<int64_t>(kEntryBytes));

  TVM_FFI_ICHECK_EQ(weights.ndim(), 3);
  const bool weights_bf16 = is_bf16(weights);
  TVM_FFI_ICHECK(is_f32(weights) || weights_bf16);
  TVM_FFI_ICHECK_EQ(weights.size(0), B64);
  TVM_FFI_ICHECK_EQ(weights.size(1), Q64);
  TVM_FFI_ICHECK_EQ(weights.size(2), H64);
  if (H64 > 1) TVM_FFI_ICHECK_EQ(weights.stride(2), 1);

  if constexpr (kIsFp4) {
    if (!q_is_bf16) {
      TVM_FFI_ICHECK_EQ(q_scales.ndim(), 3);
      TVM_FFI_ICHECK(is_i32(q_scales));
      TVM_FFI_ICHECK_EQ(q_scales.size(0), B64);
      TVM_FFI_ICHECK_EQ(q_scales.size(1), Q64);
      TVM_FFI_ICHECK_EQ(q_scales.size(2), H64);
      if (H64 > 1) TVM_FFI_ICHECK_EQ(q_scales.stride(2), 1);
    }
  }

  if (use_per_token_lens != 0) {
    TVM_FFI_ICHECK_EQ(per_token_lens.ndim(), 2);
    TVM_FFI_ICHECK(is_i32(per_token_lens));
    TVM_FFI_ICHECK_EQ(per_token_lens.size(0), B64);
    TVM_FFI_ICHECK_EQ(per_token_lens.size(1), Q64);
    if (Q64 > 1) TVM_FFI_ICHECK_EQ(per_token_lens.stride(1), 1);
  } else {
    TVM_FFI_ICHECK_EQ(context_lens.ndim(), 1);
    TVM_FFI_ICHECK(is_i32(context_lens));
    TVM_FFI_ICHECK_EQ(context_lens.size(0), B64);
    if (B64 > 1) TVM_FFI_ICHECK_EQ(context_lens.stride(0), 1);
  }

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK(is_i32(block_table));
  TVM_FFI_ICHECK_EQ(block_table.size(0), B64);
  TVM_FFI_ICHECK_GE(block_table.size(1), 0);
  if (block_table.size(1) > 1) TVM_FFI_ICHECK_EQ(block_table.stride(1), 1);

  if (has_mla_bt != 0) {
    TVM_FFI_ICHECK_EQ(mla_block_table.ndim(), 2);
    TVM_FFI_ICHECK(is_i32(mla_block_table));
    TVM_FFI_ICHECK_EQ(mla_block_table.size(0), B64);
    TVM_FFI_ICHECK_GE(mla_block_table.size(1), 0);
    TVM_FFI_ICHECK_GT(mla_block_size, 0);
  }

  TVM_FFI_ICHECK_GT(top_k, 0);
  TVM_FFI_ICHECK_EQ(out_indices.ndim(), 2);
  TVM_FFI_ICHECK(is_i32(out_indices));
  TVM_FFI_ICHECK_EQ(out_indices.size(0), B64 * Q64);
  TVM_FFI_ICHECK_EQ(out_indices.size(1), static_cast<int64_t>(top_k));
  if (top_k > 1) TVM_FFI_ICHECK_EQ(out_indices.stride(1), 1);

  TVM_FFI_ICHECK_EQ(out_valid_counts.ndim(), 1);
  TVM_FFI_ICHECK(is_i32(out_valid_counts) && out_valid_counts.IsContiguous());
  TVM_FFI_ICHECK_EQ(out_valid_counts.size(0), B64 * Q64);
  TVM_FFI_ICHECK(is_u8(workspace_u8) && workspace_u8.IsContiguous());

  if (B64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t B = static_cast<uint32_t>(B64);
  const uint32_t Q_total = static_cast<uint32_t>(Q64);
  const uint32_t tk = static_cast<uint32_t>(top_k);
  const uint32_t max_num_blocks = static_cast<uint32_t>(block_table.size(1));

  if (max_num_blocks == 0u) {
    fill_empty_topk_kernel<<<B * Q_total, 256u, 0, stream>>>(
        static_cast<int32_t*>(out_indices.data_ptr()),
        static_cast<int32_t*>(out_valid_counts.data_ptr()),
        out_indices.stride(0), B * Q_total, tk);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint64_t raw_max_k = uint64_t(max_num_blocks) * uint64_t(block_size64);
  const uint32_t max_k_cap =
      (raw_max_k > 0x7FFFFFFFull) ? 0x7FFFFFFFu : static_cast<uint32_t>(raw_max_k);

  PagedFusedParams p{};
  p.q_u8 = q_is_bf16 ? nullptr : static_cast<const uint8_t*>(q.data_ptr());
  p.q_bf16 = q_is_bf16 ? static_cast<const __nv_bfloat16*>(q.data_ptr()) : nullptr;
  p.q_scales = (kIsFp4 && !q_is_bf16) ? static_cast<const uint32_t*>(q_scales.data_ptr()) : nullptr;
  p.kv_cache = static_cast<const uint8_t*>(kv_cache_u8.data_ptr());
  p.weights = weights.data_ptr();
  p.context_lens = (use_per_token_lens == 0) ? static_cast<const int32_t*>(context_lens.data_ptr()) : nullptr;
  p.per_token_lens = (use_per_token_lens != 0) ? static_cast<const int32_t*>(per_token_lens.data_ptr()) : nullptr;
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.mla_block_table = (has_mla_bt != 0) ? static_cast<const int32_t*>(mla_block_table.data_ptr()) : nullptr;
  p.out_indices = static_cast<int32_t*>(out_indices.data_ptr());
  p.out_valid_counts = static_cast<int32_t*>(out_valid_counts.data_ptr());

  p.q_stride_b = q.stride(0);
  p.q_stride_q = q.stride(1);
  p.q_stride_h = q.stride(2);
  p.qsc_stride_b = (kIsFp4 && !q_is_bf16) ? q_scales.stride(0) : 0;
  p.qsc_stride_q = (kIsFp4 && !q_is_bf16) ? q_scales.stride(1) : 0;
  p.block_stride_bytes = block_stride_bytes;
  p.w_stride_b = weights.stride(0);
  p.w_stride_q = weights.stride(1);
  p.ptl_row_stride = (use_per_token_lens != 0) ? per_token_lens.stride(0) : 0;
  p.bt_row_stride = block_table.stride(0);
  p.mla_bt_stride0 = (has_mla_bt != 0) ? mla_block_table.stride(0) : 0;
  p.mla_bt_stride1 = (has_mla_bt != 0) ? mla_block_table.stride(1) : 0;
  p.out_idx_stride = out_indices.stride(0);

  p.B = B;
  p.req_base = 0u;
  p.chunk_B = B;
  p.Q_total = Q_total;
  p.q_offset = 0u;
  p.q_chunk = Q_total;
  p.H = static_cast<uint32_t>(H64);
  p.block_size = static_cast<uint32_t>(block_size64);
  p.num_blocks = static_cast<int32_t>(num_blocks64);
  p.max_num_blocks = max_num_blocks;
  p.max_k_cap = max_k_cap;
  p.score_stride = static_cast<uint32_t>(align_up_16(max_k_cap));
  p.top_k = tk;
  p.max_mla_blocks = (has_mla_bt != 0) ? static_cast<uint32_t>(mla_block_table.size(1)) : 0u;
  p.mla_block_size = (has_mla_bt != 0) ? static_cast<uint32_t>(mla_block_size) : 1u;
  p.mla_bs_shift = compute_pow2_shift(p.mla_block_size);
  p.mla_bs_mask = (p.mla_bs_shift != kNonPow2Shift) ? (p.mla_block_size - 1u) : 0u;
  p.weight_scale = static_cast<float>(weight_scale);

  p.q_is_bf16 = q_is_bf16 ? 1u : 0u;
  p.q_is_ws = 0u;
  p.q_bf16_16b_aligned = (q_is_bf16 &&
                          ((reinterpret_cast<uintptr_t>(p.q_bf16) & 15u) == 0u) &&
                          ((p.q_stride_b & 7) == 0) &&
                          ((p.q_stride_q & 7) == 0) &&
                          ((p.q_stride_h & 7) == 0))
      ? 1u : 0u;
  p.weights_bf16 = weights_bf16 ? 1u : 0u;
  p.mx_scale = (mx_scale != 0) ? 1u : 0u;
  p.causal_verify = (causal_verify != 0) ? 1u : 0u;
  p.use_per_token_lens = (use_per_token_lens != 0) ? 1u : 0u;
  p.has_mla_bt = (has_mla_bt != 0) ? 1u : 0u;
  p.compact_to_front = (compact_to_front != 0) ? 1u : 0u;

  // Static short-context short-circuit: all rows guaranteed `valid_len <= top_k` -> zero MMA!
  if (max_k_cap <= tk) {
    fill_short_rows_only_kernel<<<B * Q_total, 256u, 0, stream>>>(p);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }

  constexpr uint64_t kTmaMaxStride = (1ull << 40);
  const bool kv_tma_ok =
      (block_size64 == static_cast<int64_t>(kFastPage)) &&
      ((reinterpret_cast<uintptr_t>(p.kv_cache) & 15u) == 0u) &&
      (num_blocks64 == 1 ||
       ((block_stride_bytes & 15) == 0 && static_cast<uint64_t>(block_stride_bytes) < kTmaMaxStride));
  const bool q_fast_ok =
      (H64 == static_cast<int64_t>(kFastHeads)) &&
      (q_is_bf16 || (
          (p.q_stride_h == static_cast<int64_t>(kRowBytes)) &&
          ((reinterpret_cast<uintptr_t>(p.q_u8) & 15u) == 0u) &&
          (Q64 == 1 || ((p.q_stride_q & 15) == 0 && p.q_stride_q > 0 && static_cast<uint64_t>(p.q_stride_q) < kTmaMaxStride)) &&
          (B64 == 1 || ((p.q_stride_b & 15) == 0 && p.q_stride_b > 0 && static_cast<uint64_t>(p.q_stride_b) < kTmaMaxStride))));

  if (kv_tma_ok && q_fast_ok) {
    const uint64_t need_ws = compute_paged_workspace_bytes(B, Q_total, max_num_blocks, p.block_size, tk);
    TVM_FFI_ICHECK_GE(uint64_t(workspace_u8.numel()), need_ws)
        << "workspace_u8 too small: got " << workspace_u8.numel() << ", need " << need_ws;

    const uint32_t max_qc = (Q_total < 8u) ? Q_total : 8u;
    const uint32_t macro_b = compute_macro_b(B, max_qc, p.score_stride);
    const uint64_t max_rows = uint64_t(macro_b) * uint64_t(max_qc);
    const uintptr_t ws_base = align_up_256(reinterpret_cast<uintptr_t>(workspace_u8.data_ptr()));
    const uint64_t score_bytes = align_up_256(max_rows * uint64_t(p.score_stride) * sizeof(uint16_t));
    const uint64_t ws_q_bytes = align_up_256(max_rows * 32ull * uint64_t(kRowBytes));
    const uint64_t ws_qsc_bytes = align_up_256(max_rows * 32ull * sizeof(uint32_t));

    p.scores = reinterpret_cast<uint16_t*>(ws_base);
    p.ws_q = reinterpret_cast<uint8_t*>(ws_base + score_bytes);
    p.ws_qsc = reinterpret_cast<uint32_t*>(ws_base + score_bytes + ws_q_bytes);
    p.ws_w = reinterpret_cast<float*>(ws_base + score_bytes + ws_q_bytes + ws_qsc_bytes);

    const CUtensorMap tmap_k = make_tma_k_3d(
        p.kv_cache, static_cast<uint64_t>(num_blocks64), static_cast<uint64_t>(block_stride_bytes));
    CUtensorMap tmap_q{};
    if (!q_is_bf16) {
      tmap_q = make_tma_q_4d(
          p.q_u8, static_cast<uint64_t>(Q64), static_cast<uint64_t>(B64),
          static_cast<uint64_t>(p.q_stride_q), static_cast<uint64_t>(p.q_stride_b));
    }

    const uint64_t max_tiles_per_req = (uint64_t(max_k_cap) + kTileK - 1ull) / kTileK;

    for (uint32_t q_off = 0u; q_off < Q_total; q_off += 8u) {
      const uint32_t qc = ((Q_total - q_off) < 8u) ? (Q_total - q_off) : 8u;
      for (uint32_t rb = 0u; rb < B; rb += macro_b) {
        const uint32_t cb = ((B - rb) < macro_b) ? (B - rb) : macro_b;
        const uint32_t chunk_rows = cb * qc;
        const Stage2Mode s2_mode = choose_stage2_mode(chunk_rows, max_k_cap, tk, sm_count);

        PagedFusedParams cp = p;
        cp.req_base = rb;
        cp.chunk_B = cb;
        cp.q_offset = q_off;
        cp.q_chunk = qc;

        // 1. Optional BF16 Q quant + weight fold into L2-hot workspace (~1.5-2 us, PDL-chained!).
        CUtensorMap tmap_q_use = tmap_q;
        if (q_is_bf16) {
          launch_q_quant_fold_ws(chunk_rows, cp, stream);
          cp.q_is_ws = 1u;
          cp.q_scales = cp.ws_qsc;
          cp.qsc_stride_b = int64_t(qc) * 32;
          cp.qsc_stride_q = 32;
          cp.weights = cp.ws_w;
          cp.w_stride_b = int64_t(qc) * 32;
          cp.w_stride_q = 32;
          cp.weights_bf16 = 0u;
          tmap_q_use = make_tma_q_4d(
              cp.ws_q, static_cast<uint64_t>(qc), static_cast<uint64_t>(cb),
              static_cast<uint64_t>(kFastHeads * kRowBytes),
              static_cast<uint64_t>(qc) * uint64_t(kFastHeads * kRowBytes));
        }

        // 2. Stage 1: Peak SM103 BF16x2 MQA + L2::evict_first KV (zero clean_logits, zero overhead!).
        launch_stage1_dispatch(
            dev_id, sm_count, uint64_t(cb) * max_tiles_per_req, tmap_k, tmap_q_use, cp, stream);

        // 3. Stage 2: Thread-Private Zero-Sync L2-Hot Exact Top-K + Inline MLA Remap (PDL-chained).
        switch (s2_mode) {
          case kStage2Cluster8: launch_stage2_cluster<8u>(dev_id, chunk_rows, cp, stream); break;
          case kStage2Cluster4: launch_stage2_cluster<4u>(dev_id, chunk_rows, cp, stream); break;
          case kStage2Cluster2: launch_stage2_cluster<2u>(dev_id, chunk_rows, cp, stream); break;
          case kStage2Tp:       launch_stage2_tp_exact(dev_id, chunk_rows, cp, stream); break;
        }
      }
    }
    return;
  }

  // General SM103 tcgen05 path (arbitrary H, block_size, alignment/strides; zero workspace).
  constexpr uint32_t kGenSmemBytes = static_cast<uint32_t>(sizeof(GenTopkSmem));
  const uint32_t total_rows = B * Q_total;
  const uint32_t gen_grid = std::min<uint32_t>(total_rows, sm_count * 4u);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(gen_grid, 1u, 1u);
  cfg.blockDim = dim3(kGenThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kGenSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, fused_mqa_topk_paged_general_kernel, p));
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaFusedMqaTopkPaged);
