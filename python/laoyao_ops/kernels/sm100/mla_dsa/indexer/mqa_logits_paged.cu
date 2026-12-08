// Blackwell SM100/SM103 DSA Indexer Paged Decode & Verify MQA Logits (`dsa_indexer_mqa_logits_paged`).
//
// Compile-time specialization:
//   -DLAOYAO_DSA_MQA_FP4=0 : KVCacheFormat.FP8_E4M3 (132 B/tok block-planar: 64*128B E4M3 + 64*4B UE8M0x4|FP32)
//                            SM103 tcgen05.mma.cta_group::1.kind::f8f6f4 (M=128, N=kQ*32, K=32), SWIZZLE_128B
//   -DLAOYAO_DSA_MQA_FP4=1 : KVCacheFormat.MXFP4 (68 B/tok block-planar: 64*64B E2M1 + 64*4B UE8M0x4)
//                            SM103 tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X
//                            (M=128, N=kQ*32, K=64), SWIZZLE_64B + tcgen05.cp 32x128b.warpx4 TMEM scales
//
// Architecture (zero shape whitelists, zero host sync, 100% CUDA Graph safe):
//   1. Production Fast Path (H == 32, block_size == 64, 16B-aligned q & kv_cache):
//        - Persistent Warp-Specialized SM103 tcgen05 kernel (2 CTAs/SM 6-warp for decode Q=1 & MXFP4 Q=2;
//          1 CTA/SM 10-warp for verify Q=2..8; key-balanced across all SMs, macro-batched in chunks of 1024
//          requests so arbitrary B >= 0 requires zero workspace).
//        - Packs Q verify tokens (kQ in 1..8; Q > 8 tiled in chunks of <= 8) into N = kQ * 32 tcgen05 columns
//          (with Split-N 2x128 ping-pong for MXFP4 Q=8) so every 128-key (2-page) KV tile is read from HBM
//          ONLY ONCE across all Q verify tokens and Q is loaded ONLY ONCE per request span.
//        - 3D TMA (SWIZZLE_128B / SWIZZLE_64B, L2 256B promotion) for KV pages with arbitrary 64-bit
//          block_stride_bytes (contiguous pools, HiSparse 4608B stride, packed [MLA | Indexer] pools).
//        - 4D TMA for Q tokens (supports arbitrary 16B-aligned q_stride_q and q_stride_b).
//        - Deep multi-stage KV SMEM pipeline (5..12 FP8 / 10..20 MXFP4 stages), double-buffered Q & TMEM accs,
//          CTA-scoped mbarrier waits (zero L1 invalidations), 4-arrival WG mbarriers, pipelined tcgen05.ld +
//          4-chain dual-rate FADD2/FFMA2 ReLU reduction, branchless full-tile stores, zero-cost load-balanced
//          prefix-summed clean_logits (-inf tail), optional 8-key max `out_tops`, skip_short_threshold, PDL.
//   2. General SM103 tcgen05 Path (arbitrary H >= 1, arbitrary block_size >= 1, arbitrary alignment/strides):
//        - Persistent 4-warp SM103 tcgen05 kernel reading each 128-key tile ONCE per request and scoring all
//          Q tokens and 32-head chunks through tcgen05 Tensor Cores without TMA alignment constraints.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_DSA_MQA_FP4
#error "LAOYAO_DSA_MQA_FP4 must be defined (0 for fp8_e4m3, 1 for mxfp4)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsFp4 = (LAOYAO_DSA_MQA_FP4 != 0);
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kFastHeads = 32u;
constexpr uint32_t kFastPage = 64u;
constexpr uint32_t kTileK = 128u;
constexpr uint32_t kRowBytes = kIsFp4 ? (kHeadDim / 2u) : kHeadDim;  // 64 (MXFP4) or 128 (FP8)
constexpr uint32_t kEntryBytes = kRowBytes + 4u;                     // 68 (MXFP4) or 132 (FP8)
constexpr uint32_t kTileDataBytes = kTileK * kRowBytes;              // 8192 (MXFP4) or 16384 (FP8)
constexpr uint32_t kPageDataBytes = kFastPage * kRowBytes;           // 4096 (MXFP4) or 8192 (FP8)
constexpr uint32_t kPageScaleBytes = kFastPage * 4u;                 // 256
constexpr uint32_t kMaxChunkReqs = 1024u;                            // Macro-batch size in SMEM (4 KiB)
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kGenThreads = 128u;

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

__host__ __device__ constexpr uint32_t next_pow2_u32(uint32_t x) {
  uint32_t p = 32u;
  while (p < x) p <<= 1;
  return p;
}

template <uint32_t kQ>
__host__ __device__ constexpr bool fast_split_n() {
  return kIsFp4 && (kQ == 8u);
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_ctas_per_sm() {
  if constexpr (kQ == 1u) {
    return 2u;  // 2 CTAs/SM (6 warps/CTA = 12 warps/SM): 2x MMA + 2x TMA + 2x load balance
  } else if constexpr (kIsFp4 && kQ == 2u) {
    return 2u;
  } else {
    return 1u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_epi_wgs() {
  return (fast_ctas_per_sm<kQ>() == 2u) ? 1u : 2u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_threads() {
  return (fast_epi_wgs<kQ>() * 4u + 2u) * 32u;  // 192 (2 CTAs/SM) or 320 (1 CTA/SM)
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_stages() {
  if constexpr (kIsFp4) {
    if constexpr (kQ == 1u) return 11u;  // 2 CTAs/SM -> 22 stages/SM (108 KiB/CTA)
    if constexpr (kQ == 2u) return 10u;  // 2 CTAs/SM -> 20 stages/SM (106 KiB/CTA)
    if constexpr (kQ == 7u) return 12u;
    return 20u;
  } else {
    if constexpr (kQ == 1u) return 5u;   // 2 CTAs/SM -> 10 stages/SM (100 KiB/CTA)
    if constexpr (kQ <= 3u) return 11u;
    if constexpr (kQ <= 5u) return 10u;
    if constexpr (kQ <= 7u) return 9u;
    return 8u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_accs() {
  return 2u;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_acc_cols() {
  if constexpr (fast_split_n<kQ>()) {
    return (kQ / 2u) * kFastHeads;  // 128 cols per ping-pong half
  } else {
    return kQ * kFastHeads;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_sfb_chunks() {
  return ((kQ * kFastHeads) + 127u) / 128u;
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
// Kernel Parameters (100% dynamic strides & lengths)
// ---------------------------------------------------------------------------

struct DsaMqaParams {
  const uint8_t* q_u8;            // [B, Q_total, H, kRowBytes] uint8
  const uint32_t* q_scales;       // [B, Q_total, H] uint32 (MXFP4 UE8M0x4; nullptr for FP8)
  const uint8_t* kv_cache;        // [num_blocks, block_size, kEntryBytes] uint8
  const void* weights;            // [B, Q_total, H] fp32 or bf16
  const int32_t* context_lens;    // [B] int32
  const int32_t* per_token_lens;  // [B, Q_total] int32
  const int32_t* block_table;     // [B, max_num_blocks] int32
  void* out;                      // [B * Q_total, max_logits_len] fp32 or bf16
  uint16_t* out_tops;             // [B * Q_total, tops_cols] uint16

  int64_t q_stride_b;             // bytes
  int64_t q_stride_q;             // bytes
  int64_t qsc_stride_b;           // uint32 elements
  int64_t qsc_stride_q;           // uint32 elements
  int64_t block_stride_bytes;     // bytes
  int64_t w_stride_b;             // weight elements
  int64_t w_stride_q;             // weight elements
  int64_t ptl_row_stride;         // int32 elements
  int64_t bt_row_stride;          // int32 elements
  int64_t out_row_stride;         // out elements
  int64_t tops_row_stride;        // uint16 elements

  uint32_t B;
  uint32_t Q_total;
  uint32_t q_offset;
  uint32_t q_chunk;
  uint32_t H;
  uint32_t block_size;
  int32_t num_blocks;
  uint32_t max_num_blocks;
  uint32_t max_logits_len;
  uint32_t tops_cols;
  int32_t skip_short_threshold;

  uint32_t mx_scale;
  uint32_t causal_verify;
  uint32_t use_per_token_lens;
  uint32_t clean_logits;
  uint32_t has_tops;
  uint32_t out_bf16;
  uint32_t weights_bf16;
  uint32_t out_16b_aligned;       // 1 if out base & row stride bytes are multiples of 16
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives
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

__device__ __forceinline__ void add2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}

__device__ __forceinline__ void fma2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_MB_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_MB_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity)
      : "memory");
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

__device__ __forceinline__ void bulk_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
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

__device__ __forceinline__ uint32_t u32_max(uint32_t a, uint32_t b) {
  return (a > b) ? a : b;
}

// K-major 128B-swizzled SMEM descriptor (SBO = 1024B, version = 1, layout = 2).
[[maybe_unused]] __device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

// K-major 64B-swizzled SMEM descriptor (SBO = 512B, version = 1, layout = 4).
[[maybe_unused]] __device__ __forceinline__ uint64_t make_sw64_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (32ull << 32) | (1ull << 46) | (4ull << 61);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

// Unswizzled 32x128b scale SMEM descriptor (SBO = 128B, version = 1, layout = 0).
[[maybe_unused]] __device__ __forceinline__ uint64_t make_scale_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (8ull << 32) | (1ull << 46);
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | kStatic;
}

// Dense FP8 E4M3 x E4M3 -> FP32 instruction descriptor (M=128, N, K=32, K-major A & B).
[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_fp8_idesc(uint32_t n_dim) {
  return (1u << 4) | ((n_dim >> 3) << 17) | (8u << 24);
}

// Block-scaled MXFP4 E2M1 x E2M1 -> FP32 instruction descriptor (M=128, N, K=64, UE8M0, scale_vec::2X).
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

// In-place transpose of 128 contiguous UE8M0x4 words [row 0..127] into 32x128b layout for tcgen05.cp:
// lane l holds 16 bytes = {row l, row 32+l, row 64+l, row 96+l}.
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
    if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    if (e == 255u) return __uint_as_float(0x7FC00000u);  // NaN
    return __uint_as_float(e << 23);
  }
  return __uint_as_float(raw_word);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_no_neg0(float x) {
  uint16_t bits;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
  if (bits == 0x8000u) bits = 0x0000u;
  return bits;
}

__device__ __forceinline__ uint16_t order16_from_bf16_bits(uint16_t bits) {
  const uint16_t flip = ((bits & 0x8000u) != 0u) ? 0xFFFFu : 0x8000u;
  return static_cast<uint16_t>(bits ^ flip);
}

__device__ __forceinline__ float load_weight_f32(
    const DsaMqaParams& p, uint32_t req, uint32_t q_idx, uint32_t head) {
  const int64_t off = int64_t(req) * p.w_stride_b + int64_t(q_idx) * p.w_stride_q + head;
  if (p.weights_bf16 != 0u) {
    const uint16_t raw = __ldg(static_cast<const uint16_t*>(p.weights) + off);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
  }
  return __ldg(static_cast<const float*>(p.weights) + off);
}

// Packed Blackwell dual-rate FADD2 + FFMA2 weighted ReLU head reduction:
//   sum_{h=0}^{31} w[h] * relu(d[h]) = sum_{h=0}^{31} (0.5 * w[h]) * (d[h] + |d[h]|)
// Uses 4 independent F32x2 accumulator chains to completely hide FFMA2 pipeline latency.
__device__ __forceinline__ float reduce_32_heads_relu_halfw_f32(
    const float (&d)[32], const float* __restrict__ hw) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
  for (uint32_t h = 0u; h < 32u; h += 8u) {
    const float4 w0 = *reinterpret_cast<const float4*>(hw + h);
    const float4 w1 = *reinterpret_cast<const float4*>(hw + h + 4u);
    float r0, r1, r2, r3, r4, r5, r6, r7;
    add2_rn(d[h + 0u], d[h + 1u], fabsf(d[h + 0u]), fabsf(d[h + 1u]), r0, r1);
    add2_rn(d[h + 2u], d[h + 3u], fabsf(d[h + 2u]), fabsf(d[h + 3u]), r2, r3);
    add2_rn(d[h + 4u], d[h + 5u], fabsf(d[h + 4u]), fabsf(d[h + 5u]), r4, r5);
    add2_rn(d[h + 6u], d[h + 7u], fabsf(d[h + 6u]), fabsf(d[h + 7u]), r6, r7);
    fma2_rn(r0, r1, w0.x, w0.y, s0, s1);
    fma2_rn(r2, r3, w0.z, w0.w, s2, s3);
    fma2_rn(r4, r5, w1.x, w1.y, s4, s5);
    fma2_rn(r6, r7, w1.z, w1.w, s6, s7);
  }
  float a0, a1, a2, a3, o0, o1;
  add2_rn(s0, s1, s2, s3, a0, a1);
  add2_rn(s4, s5, s6, s7, a2, a3);
  add2_rn(a0, a1, a2, a3, o0, o1);
  return o0 + o1;
}

__device__ __forceinline__ float reduce_32_heads_relu_halfw_reg_f32(
    const float (&d)[32], const float4 (&hw4)[8]) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; g += 2u) {
    const uint32_t h = g * 4u;
    float r0, r1, r2, r3, r4, r5, r6, r7;
    add2_rn(d[h + 0u], d[h + 1u], fabsf(d[h + 0u]), fabsf(d[h + 1u]), r0, r1);
    add2_rn(d[h + 2u], d[h + 3u], fabsf(d[h + 2u]), fabsf(d[h + 3u]), r2, r3);
    add2_rn(d[h + 4u], d[h + 5u], fabsf(d[h + 4u]), fabsf(d[h + 5u]), r4, r5);
    add2_rn(d[h + 6u], d[h + 7u], fabsf(d[h + 6u]), fabsf(d[h + 7u]), r6, r7);
    fma2_rn(r0, r1, hw4[g].x, hw4[g].y, s0, s1);
    fma2_rn(r2, r3, hw4[g].z, hw4[g].w, s2, s3);
    fma2_rn(r4, r5, hw4[g + 1u].x, hw4[g + 1u].y, s4, s5);
    fma2_rn(r6, r7, hw4[g + 1u].z, hw4[g + 1u].w, s6, s7);
  }
  float a0, a1, a2, a3, o0, o1;
  add2_rn(s0, s1, s2, s3, a0, a1);
  add2_rn(s4, s5, s6, s7, a2, a3);
  add2_rn(a0, a1, a2, a3, o0, o1);
  return o0 + o1;
}

__device__ __forceinline__ int32_t get_token_valid_len(
    const DsaMqaParams& p, uint32_t req, uint32_t q_idx) {
  int32_t vlen = 0;
  if (p.use_per_token_lens != 0u) {
    vlen = __ldg(p.per_token_lens + int64_t(req) * p.ptl_row_stride + q_idx);
  } else {
    const int32_t ctx = __ldg(p.context_lens + req);
    vlen = (p.causal_verify != 0u)
        ? (ctx - static_cast<int32_t>(p.Q_total) + 1 + static_cast<int32_t>(q_idx))
        : ctx;
  }
  if (vlen < 0) vlen = 0;
  if (vlen > static_cast<int32_t>(p.max_logits_len)) {
    vlen = static_cast<int32_t>(p.max_logits_len);
  }
  return vlen;
}

__device__ __forceinline__ void get_request_chunk_tiles(
    const DsaMqaParams& p, uint32_t req, uint32_t& out_tiles, uint32_t& out_bypass) {
  int32_t full_max = 0;
  int32_t chunk_max = 0;
  if (p.use_per_token_lens != 0u) {
    const int32_t* row = p.per_token_lens + int64_t(req) * p.ptl_row_stride;
    for (uint32_t q = 0u; q < p.Q_total; ++q) {
      const int32_t v = __ldg(row + q);
      if (v > full_max) full_max = v;
      if (q >= p.q_offset && q < p.q_offset + p.q_chunk && v > chunk_max) {
        chunk_max = v;
      }
    }
  } else {
    const int32_t ctx = __ldg(p.context_lens + req);
    full_max = (ctx > 0) ? ctx : 0;
    if (p.causal_verify != 0u) {
      const int32_t last_q = static_cast<int32_t>(p.q_offset + p.q_chunk - 1u);
      const int32_t c = ctx - static_cast<int32_t>(p.Q_total) + 1 + last_q;
      chunk_max = (c > 0) ? c : 0;
    } else {
      chunk_max = full_max;
    }
  }
  if (p.skip_short_threshold > 0 && full_max <= p.skip_short_threshold) {
    out_tiles = 0u;
    out_bypass = 1u;
    return;
  }
  out_bypass = 0u;
  if (chunk_max > static_cast<int32_t>(p.max_logits_len)) {
    chunk_max = static_cast<int32_t>(p.max_logits_len);
  }
  out_tiles = (chunk_max > 0) ? ((static_cast<uint32_t>(chunk_max) + 127u) >> 7) : 0u;
}

__device__ __forceinline__ uint32_t binary_search_request(
    const int32_t* __restrict__ sStart, uint32_t num_reqs, uint32_t g) {
  uint32_t lo = 0u;
  uint32_t hi = num_reqs;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (static_cast<uint32_t>(sStart[mid + 1u]) > g) {
      hi = mid;
    } else {
      lo = mid + 1u;
    }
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
  while (r < num_reqs && static_cast<uint32_t>(sStart[r + 1u]) <= g) {
    ++r;
  }
}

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
      load_u32_any(ptr + 0),
      load_u32_any(ptr + 4),
      load_u32_any(ptr + 8),
      load_u32_any(ptr + 12));
}

// Load-balanced tail clean: fill [scored_tiles * 128, max_logits_len) with -inf (and out_tops
// with 0) using prefix-summed tail chunks `sCleanStart[0..chunk_B]`. Zero cost when empty.
__device__ __forceinline__ void clean_tail_chunk(
    const DsaMqaParams& p,
    const int32_t* __restrict__ sStart,
    const int32_t* __restrict__ sCleanStart,
    uint32_t req_base,
    uint32_t chunk_B,
    uint32_t tid,
    uint32_t bid,
    uint32_t num_ctas) {
  const uint32_t total_clean = static_cast<uint32_t>(sCleanStart[chunk_B]);
  const uint32_t c_lo =
      static_cast<uint32_t>((uint64_t(total_clean) * uint64_t(bid)) / uint64_t(num_ctas));
  const uint32_t c_hi =
      static_cast<uint32_t>((uint64_t(total_clean) * uint64_t(bid + 1u)) / uint64_t(num_ctas));
  if (c_lo >= c_hi) return;

  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_warps = blockDim.x >> 5;
  const float neg_inf_f32 = -__int_as_float(0x7F800000);
  const uint4 neg_inf_f32x4 = make_uint4(0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u);
  const uint4 neg_inf_bf16x8 = make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);

  uint32_t r = binary_search_request(sCleanStart, chunk_B, c_lo);
  for (uint32_t g = c_lo; g < c_hi; ++g) {
    while (r < chunk_B && static_cast<uint32_t>(sCleanStart[r + 1u]) <= g) {
      ++r;
    }
    const uint32_t scored_tiles = static_cast<uint32_t>(sStart[r + 1u] - sStart[r]);
    const uint32_t c = g - static_cast<uint32_t>(sCleanStart[r]);
    const uint32_t c_base = (scored_tiles + c) << 7;
    const bool full128 = (c_base + 128u <= p.max_logits_len);
    const uint32_t req_abs = req_base + r;

    for (uint32_t tok = warp; tok < p.q_chunk; tok += num_warps) {
      const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
      const int64_t row_off = int64_t(row_idx) * p.out_row_stride;

      if (full128 && p.out_16b_aligned != 0u) {
        if (p.out_bf16 != 0u) {
          if (lane < 16u) {
            uint16_t* dst = static_cast<uint16_t*>(p.out) + row_off + c_base + lane * 8u;
            *reinterpret_cast<uint4*>(dst) = neg_inf_bf16x8;
          }
        } else {
          float* dst = static_cast<float*>(p.out) + row_off + c_base + lane * 4u;
          *reinterpret_cast<uint4*>(dst) = neg_inf_f32x4;
        }
      } else {
        if (p.out_bf16 != 0u) {
          uint16_t* dst = static_cast<uint16_t*>(p.out) + row_off;
#pragma unroll
          for (uint32_t s = 0u; s < 128u; s += 32u) {
            const uint32_t col = c_base + s + lane;
            if (col < p.max_logits_len) dst[col] = 0xFF80u;
          }
        } else {
          float* dst = static_cast<float*>(p.out) + row_off;
#pragma unroll
          for (uint32_t s = 0u; s < 128u; s += 32u) {
            const uint32_t col = c_base + s + lane;
            if (col < p.max_logits_len) dst[col] = neg_inf_f32;
          }
        }
      }

      if (p.has_tops != 0u && lane < 16u) {
        const uint32_t v = (c_base >> 3) + lane;
        if (v < p.tops_cols) {
          p.out_tops[int64_t(row_idx) * p.tops_row_stride + v] = 0u;
        }
      }
    }
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Path 1: Production Fast Persistent Warp-Specialized SM103 tcgen05 Scorer
//         (H == 32, block_size == 64, 16B-aligned q & kv_cache, kQ in 1..8)
// ---------------------------------------------------------------------------

template <uint32_t kQ>
struct alignas(1024) FastSmem {
  static constexpr uint32_t kN = kQ * kFastHeads;
  static constexpr uint32_t kStages = fast_stages<kQ>();
  static constexpr uint32_t kAccs = fast_accs<kQ>();
  static constexpr uint32_t kSfbChunks = fast_sfb_chunks<kQ>();
  static constexpr uint32_t kBStageBytes = kN * kRowBytes;

  alignas(1024) uint8_t sA[kStages * kTileDataBytes];
  alignas(1024) uint8_t sB[2u * kBStageBytes];
  alignas(128) uint32_t sSc[kStages * kTileK];
  alignas(128) uint32_t sQsc[kIsFp4 ? (2u * kSfbChunks * 128u) : 4u];
  alignas(16) float sW[2u * kN];
  alignas(16) int32_t sEnd[2u * 8u];
  alignas(16) int32_t sStart[kMaxChunkReqs + 1u];
  alignas(16) int32_t sCleanStart[kMaxChunkReqs + 1u];
  alignas(8) uint64_t kv_full[kStages];
  alignas(8) uint64_t kv_empty[kStages];
  alignas(8) uint64_t sc_empty[kIsFp4 ? 1u : kStages];
  alignas(8) uint64_t q_full[2u];
  alignas(8) uint64_t q_empty[2u];
  alignas(8) uint64_t acc_full[kAccs];
  alignas(8) uint64_t acc_empty[kAccs];
  uint32_t tmem_base;
};

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kQ, uint32_t kTokLo, uint32_t kTokHi>
__device__ __forceinline__ void fast_epilogue_item(
    FastSmem<kQ>& smem,
    const DsaMqaParams& p,
    uint32_t tmem,
    uint32_t my_acc,
    uint32_t warp_in_wg,
    uint32_t lt,
    uint32_t req_abs,
    uint32_t k0,
    uint32_t ntile,
    uint32_t qs,
    uint32_t& kv_stage,
    uint32_t& kv_phase,
    uint32_t& acc_turn,
    uint32_t& epi_acc_phase0,
    uint32_t& epi_acc_phase1) {
  constexpr uint32_t kN = kQ * kFastHeads;
  constexpr uint32_t kStages = fast_stages<kQ>();
  constexpr uint32_t kAccCols = fast_acc_cols<kQ>();
  constexpr bool kSplitN = fast_split_n<kQ>();
  constexpr uint32_t kEpiWgs = fast_epi_wgs<kQ>();
  constexpr bool kSingleWg = (kEpiWgs == 1u);
  constexpr uint32_t kTokCount = kTokHi - kTokLo;
  constexpr uint32_t kStep = (kSingleWg || kSplitN) ? 1u : 2u;
  constexpr uint32_t kStepK = kStep * kTileK;

  const uint32_t dp_base_fixed = (tmem + my_acc * kAccCols) + ((warp_in_wg * 32u) << 16);
  const float neg_inf_f32 = -__int_as_float(0x7F800000);
  const float* sw_base = &smem.sW[qs * kN + kTokLo * kFastHeads];

  // Preload pre-halved head weights into registers for Q=1 (eliminates all LDS in tile loop).
  float4 hw_reg[kTokCount == 1u ? 8u : 1u];
  if constexpr (kTokCount == 1u) {
#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
      hw_reg[g] = *reinterpret_cast<const float4*>(sw_base + g * 4u);
    }
  }

  // Uniform minimum valid key end across this warpgroup's tokens (enables branchless full-tile stores).
  int32_t min_end = static_cast<int32_t>(p.max_logits_len);
#pragma unroll
  for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
    const int32_t e = smem.sEnd[qs * 8u + kTokLo + ti];
    if (e < min_end) min_end = e;
  }
  const uint32_t u_min_end = (min_end > 0) ? static_cast<uint32_t>(min_end) : 0u;

  const uint32_t t0 = (kSingleWg || kSplitN) ? 0u : ((acc_turn == my_acc) ? 0u : 1u);
  uint32_t st = kv_stage;
  uint32_t ph = kv_phase;
  if constexpr (!kSingleWg && !kSplitN) {
    if (t0 != 0u) {
      if (++st == kStages) {
        st = 0u;
        ph ^= 1u;
      }
    }
  }

  const uint32_t row0 = req_abs * p.Q_total + p.q_offset + kTokLo;
  const int64_t out_stride = p.out_row_stride;
  const int64_t tops_stride = p.tops_row_stride;
  uint32_t tile_k_base = k0 + t0 * kTileK;
  float* out_f32_ptr =
      static_cast<float*>(p.out) + int64_t(row0) * out_stride + int64_t(tile_k_base + lt);
  uint16_t* out_bf16_ptr =
      static_cast<uint16_t*>(p.out) + int64_t(row0) * out_stride + int64_t(tile_k_base + lt);

  // Step directly over this warpgroup's owned tiles (kStep=1 for single-WG/Split-N, 2 for dual-WG).
  for (uint32_t t = t0; t < ntile; t += kStep) {
    [[maybe_unused]] float kscale = 1.0f;
    if constexpr (!kIsFp4) {
      mbar_wait_cta(&smem.kv_full[st], ph);
      const uint32_t raw_sc = smem.sSc[st * kTileK + lt];
      __syncwarp();
      if (elect_one()) {
        mbar_arrive(&smem.sc_empty[st]);
      }
      kscale = decode_fp8_k_scale(raw_sc, p.mx_scale);
    }

    const uint32_t cur_acc = kSingleWg ? acc_turn : my_acc;
    const uint32_t dp_base =
        kSingleWg ? ((tmem + cur_acc * kAccCols) + ((warp_in_wg * 32u) << 16)) : dp_base_fixed;
    if constexpr (kSingleWg) {
      if (cur_acc == 0u) {
        mbar_wait_cta(&smem.acc_full[0], epi_acc_phase0);
        epi_acc_phase0 ^= 1u;
      } else {
        mbar_wait_cta(&smem.acc_full[1], epi_acc_phase1);
        epi_acc_phase1 ^= 1u;
      }
    } else {
      mbar_wait_cta(&smem.acc_full[cur_acc], epi_acc_phase0);
      epi_acc_phase0 ^= 1u;
    }
    __syncwarp();
    tc_fence_after();

    float scores[kTokCount];
    if constexpr (kTokCount == 1u) {
      float d[32];
      tc_ld_32x32b_x32(dp_base, d);
      tc_wait_ld();
      tc_fence_before();
      __syncwarp();
      if (elect_one()) {
        mbar_arrive(&smem.acc_empty[cur_acc]);
      }
      scores[0] = reduce_32_heads_relu_halfw_reg_f32(d, hw_reg);
    } else if constexpr (kTokCount == 2u) {
      float d[2][32];
      tc_ld_32x32b_x32(dp_base, d[0]);
      tc_ld_32x32b_x32(dp_base + kFastHeads, d[1]);
      tc_wait_ld();
      tc_fence_before();
      __syncwarp();
      if (elect_one()) {
        mbar_arrive(&smem.acc_empty[cur_acc]);
      }
      scores[0] = reduce_32_heads_relu_halfw_f32(d[0], sw_base);
      scores[1] = reduce_32_heads_relu_halfw_f32(d[1], sw_base + kFastHeads);
    } else {
      float d[2][32];
      tc_ld_32x32b_x32(dp_base, d[0]);
      tc_wait_ld();
#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
        if (ti + 1u < kTokCount) {
          tc_ld_32x32b_x32(dp_base + (ti + 1u) * kFastHeads, d[(ti + 1u) & 1u]);
        } else {
          // All TMEM loads for this tile completed before the final token reduction.
          tc_fence_before();
          __syncwarp();
          if (elect_one()) {
            mbar_arrive(&smem.acc_empty[cur_acc]);
          }
        }
        scores[ti] = reduce_32_heads_relu_halfw_f32(d[ti & 1u], sw_base + ti * kFastHeads);
        if (ti + 1u < kTokCount) {
          tc_wait_ld();
        }
      }
    }

    // Uniform full-tile fast path (>99% of tiles): zero per-token validity branches / BSSY / BSYNC.
    if (tile_k_base + kTileK <= u_min_end) {
      if (p.has_tops == 0u) {
        if (p.out_bf16 == 0u) {
#pragma unroll
          for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
            float val = scores[ti];
            if constexpr (!kIsFp4) val *= kscale;
            out_f32_ptr[int64_t(ti) * out_stride] = val;
          }
        } else {
#pragma unroll
          for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
            float val = scores[ti];
            if constexpr (!kIsFp4) val *= kscale;
            out_bf16_ptr[int64_t(ti) * out_stride] = f32_to_bf16_bits_no_neg0(val);
          }
        }
      } else {
        const uint32_t v_idx = (tile_k_base + lt) >> 3;
        const bool write_top = ((lt & 7u) == 0u);
        uint16_t* tops_ptr = p.out_tops + int64_t(row0) * tops_stride + v_idx;
#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
          float val = scores[ti];
          if constexpr (!kIsFp4) val *= kscale;
          const uint16_t bits = f32_to_bf16_bits_no_neg0(val);
          if (p.out_bf16 == 0u) {
            out_f32_ptr[int64_t(ti) * out_stride] = val;
          } else {
            out_bf16_ptr[int64_t(ti) * out_stride] = bits;
          }
          uint32_t top = order16_from_bf16_bits(bits);
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
          if (write_top) {
            tops_ptr[int64_t(ti) * tops_stride] = static_cast<uint16_t>(top);
          }
        }
      }
    } else {
      // Partial boundary tile (at most 1 per request).
      const uint32_t key = tile_k_base + lt;
      const uint32_t v_idx = key >> 3;
      const bool in_bounds = (key < p.max_logits_len);
      const bool write_top = (p.has_tops != 0u) && ((lt & 7u) == 0u) && (v_idx < p.tops_cols);

#pragma unroll
      for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
        const int32_t end_len = smem.sEnd[qs * 8u + kTokLo + ti];
        const bool valid = (static_cast<int32_t>(key) < end_len) && in_bounds;
        float val = scores[ti];
        if constexpr (!kIsFp4) {
          val *= kscale;
        }

        uint32_t top = 0u;
        if (valid) {
          if (p.out_bf16 != 0u) {
            const uint16_t bits = f32_to_bf16_bits_no_neg0(val);
            out_bf16_ptr[int64_t(ti) * out_stride] = bits;
            if (p.has_tops != 0u) {
              top = order16_from_bf16_bits(bits);
            }
          } else {
            out_f32_ptr[int64_t(ti) * out_stride] = val;
            if (p.has_tops != 0u) {
              top = order16_from_bf16_bits(f32_to_bf16_bits_no_neg0(val));
            }
          }
        } else if (in_bounds && p.clean_logits != 0u) {
          if (p.out_bf16 != 0u) {
            out_bf16_ptr[int64_t(ti) * out_stride] = 0xFF80u;
          } else {
            out_f32_ptr[int64_t(ti) * out_stride] = neg_inf_f32;
          }
        }

        if (p.has_tops != 0u) {
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
          if (write_top) {
            p.out_tops[int64_t(row0 + ti) * tops_stride + v_idx] = static_cast<uint16_t>(top);
          }
        }
      }
    }

    tile_k_base += kStepK;
    out_f32_ptr += kStepK;
    out_bf16_ptr += kStepK;
    if constexpr (!kIsFp4) {
      st += kStep;
      if (st >= kStages) {
        st -= kStages;
        ph ^= 1u;
      }
    }
    if constexpr (kSingleWg) {
      acc_turn ^= 1u;
    }
  }

  // Advance persistent ring state across all `ntile` tiles in O(1).
  if constexpr (!kIsFp4) {
    const uint32_t adv = kv_stage + ntile;
    const uint32_t wraps = adv / kStages;
    kv_stage = adv - wraps * kStages;
    kv_phase ^= (wraps & 1u);
  }
  if constexpr (!kSingleWg && !kSplitN) {
    acc_turn ^= (ntile & 1u);
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kQ>
__global__ void __launch_bounds__(fast_threads<kQ>(), fast_ctas_per_sm<kQ>()) dsa_mqa_paged_fast_kernel(
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_q,
    const DsaMqaParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = FastSmem<kQ>;
  extern __shared__ __align__(1024) uint8_t smem_fast_raw[];
  S& smem = *reinterpret_cast<S*>(smem_fast_raw);

  constexpr uint32_t kN = S::kN;
  constexpr uint32_t kStages = S::kStages;
  constexpr uint32_t kAccs = S::kAccs;
  constexpr uint32_t kAccCols = fast_acc_cols<kQ>();
  constexpr bool kSplitN = fast_split_n<kQ>();
  constexpr uint32_t kEpiWgs = fast_epi_wgs<kQ>();
  constexpr uint32_t kNumThreads = fast_threads<kQ>();
  constexpr uint32_t kProdWarp = kEpiWgs * 4u;
  constexpr uint32_t kMmaWarp = kProdWarp + 1u;
  constexpr uint32_t kSfbChunks = S::kSfbChunks;
  constexpr uint32_t kTmemCols = fast_tmem_cols<kQ>();

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;

  if (tid == 0u) {
#pragma unroll
    for (uint32_t i = 0u; i < kStages; ++i) {
      mbar_init(&smem.kv_full[i], 1u);
      mbar_init(&smem.kv_empty[i], 1u);
      if constexpr (!kIsFp4) {
        mbar_init(&smem.sc_empty[i], 4u);  // 4 warps in owning epilogue WG
      }
    }
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
      mbar_init(&smem.q_full[i], 1u);
      mbar_init(&smem.q_empty[i], 1u + kEpiWgs * 4u);  // 1 MMA commit + epilogue warps
    }
#pragma unroll
    for (uint32_t i = 0u; i < kAccs; ++i) {
      mbar_init(&smem.acc_full[i], 1u);
      mbar_init(&smem.acc_empty[i], 4u);  // 4 warps in owning epilogue WG
    }
    fence_barrier_init();
  }
  if (warp == kProdWarp && elect_one()) {
    prefetch_tensormap(&tmap_k);
    prefetch_tensormap(&tmap_q);
  }
  if (warp == kMmaWarp) {
    __syncwarp();
    tmem_alloc(&smem.tmem_base, kTmemCols);
    tmem_relinquish();
  }
  if constexpr (kIsFp4) {
    // Zero-initialize sQsc padding words (for kQ % 4 != 0).
    for (uint32_t i = tid; i < 2u * kSfbChunks * 128u; i += kNumThreads) {
      smem.sQsc[i] = 0u;
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = smem.tmem_base;

  pdl_wait_primary();

  // Persistent pipeline counters carried cleanly across macro-batches (arbitrary B >= 0).
  uint32_t kv_stage = 0u;
  uint32_t kv_phase = 0u;
  uint32_t q_stage = 0u;
  uint32_t q_phase = 0u;
  uint32_t acc_turn = 0u;
  uint32_t mma_acc_phase0 = 0u;
  uint32_t mma_acc_phase1 = 0u;
  uint32_t epi_acc_phase0 = 0u;
  uint32_t epi_acc_phase1 = 0u;

  for (uint32_t req_base = 0u; req_base < p.B; req_base += kMaxChunkReqs) {
    const uint32_t chunk_B = ((p.B - req_base) < kMaxChunkReqs) ? (p.B - req_base) : kMaxChunkReqs;

    // 1. Build key-balanced prefix sums sStart and sCleanStart in SMEM (zero global workspace).
    for (uint32_t r = tid; r < chunk_B; r += kNumThreads) {
      uint32_t tiles = 0u;
      uint32_t bypass = 0u;
      get_request_chunk_tiles(p, req_base + r, tiles, bypass);
      smem.sStart[r + 1u] = static_cast<int32_t>(tiles);
      uint32_t c_chunks = 0u;
      if (p.clean_logits != 0u && bypass == 0u) {
        const uint32_t col0 = tiles * kTileK;
        if (col0 < p.max_logits_len) {
          c_chunks = (p.max_logits_len - col0 + 127u) >> 7;
        }
      }
      smem.sCleanStart[r + 1u] = static_cast<int32_t>(c_chunks);
    }
    __syncthreads();

    if (warp == 0u) {
      uint32_t carry = 0u;
      uint32_t c_carry = 0u;
      for (uint32_t base = 0u; base < chunk_B; base += 32u) {
        const uint32_t r = base + lane;
        uint32_t val = (r < chunk_B) ? static_cast<uint32_t>(smem.sStart[r + 1u]) : 0u;
        val = warp_inclusive_sum_u32(val, lane);
        if (r < chunk_B) {
          smem.sStart[r + 1u] = static_cast<int32_t>(carry + val);
        }
        carry += __shfl_sync(0xFFFFFFFFu, val, 31);
        if (p.clean_logits != 0u) {
          uint32_t cval = (r < chunk_B) ? static_cast<uint32_t>(smem.sCleanStart[r + 1u]) : 0u;
          cval = warp_inclusive_sum_u32(cval, lane);
          if (r < chunk_B) {
            smem.sCleanStart[r + 1u] = static_cast<int32_t>(c_carry + cval);
          }
          c_carry += __shfl_sync(0xFFFFFFFFu, cval, 31);
        }
      }
      if (lane == 0u) {
        smem.sStart[0] = 0;
        smem.sCleanStart[0] = 0;
      }
    }
    __syncthreads();

    const uint32_t total_tiles = static_cast<uint32_t>(smem.sStart[chunk_B]);
    const uint32_t lo = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid)) / uint64_t(num_ctas));
    const uint32_t hi = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid + 1u)) / uint64_t(num_ctas));
    uint32_t g = lo;
    uint32_t r = (lo < hi) ? binary_search_request(smem.sStart, chunk_B, lo) : chunk_B;

    // 2. Three-role warp-specialized scoring loop over [lo, hi).
    if (warp == kProdWarp) {
      auto load_pages_32 = [&](uint32_t req_abs, uint32_t page_base) -> int32_t {
        if (p.max_num_blocks > 0u) {
          const uint32_t col = page_base + lane;
          if (col < p.max_num_blocks) {
            const int32_t raw_p = __ldg(p.block_table + int64_t(req_abs) * p.bt_row_stride + col);
            return (raw_p >= 0 && raw_p < p.num_blocks) ? raw_p : 0;
          }
        }
        return 0;
      };

      while (g < hi) {
        uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
        next_work_item(smem.sStart, chunk_B, hi, g, r, req_l, k0, ntile);
        const uint32_t req_abs = req_base + req_l;
        const uint32_t page_base = k0 >> 6;
        int32_t cur_pages = load_pages_32(req_abs, page_base);
        int32_t next_pages = 0;
        int32_t my_end = (lane < kQ) ? get_token_valid_len(p, req_abs, p.q_offset + lane) : 0;

        const uint32_t qs = q_stage;
        mbar_wait_cta(&smem.q_empty[qs], q_phase ^ 1u);

        // Load per-token ends, pre-halved FP32 weights, and (MXFP4) Q scales across all 32 lanes.
        if (lane < kQ) {
          smem.sEnd[qs * 8u + lane] = my_end;
        }
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          smem.sW[qs * kN + t * kFastHeads + lane] = 0.5f * load_weight_f32(p, req_abs, p.q_offset + t, lane);
          if constexpr (kIsFp4) {
            smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = __ldg(
                p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                int64_t(p.q_offset + t) * p.qsc_stride_q + lane);
          }
        }
        if constexpr (kIsFp4 && (kQ < kSfbChunks * 4u)) {
#pragma unroll
          for (uint32_t t = kQ; t < kSfbChunks * 4u; ++t) {
            smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = 0u;
          }
        }
        __syncwarp();

        if (elect_one()) {
          mbar_arrive_expect_tx(&smem.q_full[qs], S::kBStageBytes);
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            tma_load_4d(
                &smem.sB[qs * S::kBStageBytes + t * kFastHeads * kRowBytes],
                &tmap_q,
                0,
                0,
                static_cast<int32_t>(p.q_offset + t),
                static_cast<int32_t>(req_abs),
                &smem.q_full[qs]);
          }
        }

        if (++q_stage == 2u) {
          q_stage = 0u;
          q_phase ^= 1u;
        }

        for (uint32_t t = 0u; t < ntile; ++t) {
          const uint32_t slot = t & 15u;
          if (slot == 0u && (t + 16u) < ntile) {
            next_pages = load_pages_32(req_abs, page_base + 2u * (t + 16u));
          }
          const int32_t p0 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot));
          const int32_t p1 = __shfl_sync(0xFFFFFFFFu, cur_pages, static_cast<int>(2u * slot + 1u));
          if (slot == 15u && (t + 1u) < ntile) {
            cur_pages = next_pages;
          }
          const uint32_t st = kv_stage;
          const uint32_t empty_ph = kv_phase ^ 1u;

          mbar_wait_cta(&smem.kv_empty[st], empty_ph);
          if constexpr (!kIsFp4) {
            mbar_wait_cta(&smem.sc_empty[st], empty_ph);
          }
          __syncwarp();

          if (elect_one()) {
            mbar_arrive_expect_tx(&smem.kv_full[st], kTileDataBytes + 2u * kPageScaleBytes);
            const uint8_t* sc0 = p.kv_cache + int64_t(p0) * p.block_stride_bytes + kPageDataBytes;
            const uint8_t* sc1 = p.kv_cache + int64_t(p1) * p.block_stride_bytes + kPageDataBytes;
            bulk_load_1d(&smem.sSc[st * kTileK], sc0, kPageScaleBytes, &smem.kv_full[st]);
            bulk_load_1d(&smem.sSc[st * kTileK + kFastPage], sc1, kPageScaleBytes, &smem.kv_full[st]);
            tma_load_3d(&smem.sA[st * kTileDataBytes], &tmap_k, 0, 0, p0, &smem.kv_full[st]);
            tma_load_3d(
                &smem.sA[st * kTileDataBytes + kPageDataBytes], &tmap_k, 0, 0, p1, &smem.kv_full[st]);
          }

          if (++kv_stage == kStages) {
            kv_stage = 0u;
            kv_phase ^= 1u;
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

      while (g < hi) {
        uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
        next_work_item(smem.sStart, chunk_B, hi, g, r, req_l, k0, ntile);

        const uint32_t qs = q_stage;
        mbar_wait_cta(&smem.q_full[qs], q_phase);
        __syncwarp();
        tc_fence_after();
        if (++q_stage == 2u) {
          q_stage = 0u;
          q_phase ^= 1u;
        }

        if constexpr (kIsFp4) {
#pragma unroll
          for (uint32_t c = 0u; c < kSfbChunks; ++c) {
            transpose_scales_128(&smem.sQsc[(qs * kSfbChunks + c) * 128u], lane);
          }
          fence_proxy_async_shared();
          __syncwarp();
          const uint32_t q_sf = tmem + kSfbCol + qs * kSfbCols;
          const uint64_t b_desc = make_sw64_desc(b_smem_base + qs * S::kBStageBytes);
          [[maybe_unused]] const uint64_t b_desc_hi =
              make_sw64_desc(b_smem_base + qs * S::kBStageBytes + 128u * kRowBytes);
          if (elect_one()) {
#pragma unroll
            for (uint32_t c = 0u; c < kSfbChunks; ++c) {
              const uint32_t s_addr = qsc_smem_base + (qs * kSfbChunks + c) * 512u;
              tc_cp_32x128b_warpx4(q_sf + 4u * c, make_scale_desc(s_addr));
            }
          }

          if constexpr (kSplitN) {
            for (uint32_t t = 0u; t < ntile; ++t) {
              const uint32_t st = kv_stage;
              mbar_wait_cta(&smem.kv_full[st], kv_phase);
              __syncwarp();
              transpose_scales_128(&smem.sSc[st * kTileK], lane);
              fence_proxy_async_shared();
              __syncwarp();

              const uint32_t k_sf = tmem + kSfaCol + 4u * st;
              const uint64_t a_desc = make_sw64_desc(a_smem_base + st * kTileDataBytes);
              if (elect_one()) {
                tc_cp_32x128b_warpx4(k_sf, make_scale_desc(sc_smem_base + st * 512u));
              }

              mbar_wait_cta(&smem.acc_empty[0], mma_acc_phase0 ^ 1u);
              __syncwarp();
              tc_fence_after();
              if (elect_one()) {
#pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                  tc_mma_mxf4(
                      tmem,
                      a_desc + uint64_t(2u * kb),
                      b_desc + uint64_t(2u * kb),
                      make_mxf4_idesc(128u, kb),
                      k_sf,
                      q_sf,
                      kb);
                }
                tc_commit(&smem.acc_full[0]);
              }
              mma_acc_phase0 ^= 1u;

              mbar_wait_cta(&smem.acc_empty[1], mma_acc_phase1 ^ 1u);
              __syncwarp();
              tc_fence_after();
              if (elect_one()) {
#pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                  tc_mma_mxf4(
                      tmem + 128u,
                      a_desc + uint64_t(2u * kb),
                      b_desc_hi + uint64_t(2u * kb),
                      make_mxf4_idesc(128u, kb),
                      k_sf,
                      q_sf + 4u,
                      kb);
                }
                tc_commit(&smem.kv_empty[st]);
                if (t + 1u == ntile) {
                  tc_commit(&smem.q_empty[qs]);
                }
                tc_commit(&smem.acc_full[1]);
              }
              mma_acc_phase1 ^= 1u;

              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
            }
          } else {
            for (uint32_t t = 0u; t < ntile; ++t) {
              const uint32_t st = kv_stage;
              const uint32_t a = acc_turn;
              mbar_wait_cta(&smem.kv_full[st], kv_phase);
              __syncwarp();
              transpose_scales_128(&smem.sSc[st * kTileK], lane);
              fence_proxy_async_shared();
              __syncwarp();

              const uint32_t k_sf = tmem + kSfaCol + 4u * st;
              const uint64_t a_desc = make_sw64_desc(a_smem_base + st * kTileDataBytes);
              if (elect_one()) {
                tc_cp_32x128b_warpx4(k_sf, make_scale_desc(sc_smem_base + st * 512u));
              }

              const uint32_t acc_ph = (a == 0u) ? mma_acc_phase0 : mma_acc_phase1;
              mbar_wait_cta(&smem.acc_empty[a], acc_ph ^ 1u);
              __syncwarp();
              tc_fence_after();

              if (elect_one()) {
#pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                  tc_mma_mxf4(
                      tmem + a * kAccCols,
                      a_desc + uint64_t(2u * kb),
                      b_desc + uint64_t(2u * kb),
                      make_mxf4_idesc(kN, kb),
                      k_sf,
                      q_sf,
                      kb);
                }
                tc_commit(&smem.kv_empty[st]);
                if (t + 1u == ntile) {
                  tc_commit(&smem.q_empty[qs]);
                }
                tc_commit(&smem.acc_full[a]);
              }

              if (a == 0u) {
                mma_acc_phase0 ^= 1u;
              } else {
                mma_acc_phase1 ^= 1u;
              }
              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
              acc_turn ^= 1u;
            }
          }
        } else {
          const uint64_t b_desc = make_sw128_desc(b_smem_base + qs * S::kBStageBytes);
          constexpr uint32_t kIdesc = make_fp8_idesc(kN);

          for (uint32_t t = 0u; t < ntile; ++t) {
            const uint32_t st = kv_stage;
            const uint32_t a = acc_turn;
            const uint32_t acc_ph = (a == 0u) ? mma_acc_phase0 : mma_acc_phase1;
            mbar_wait_cta(&smem.acc_empty[a], acc_ph ^ 1u);
            mbar_wait_cta(&smem.kv_full[st], kv_phase);
            __syncwarp();
            tc_fence_after();

            const uint64_t a_desc = make_sw128_desc(a_smem_base + st * kTileDataBytes);
            if (elect_one()) {
#pragma unroll
              for (uint32_t kb = 0u; kb < 4u; ++kb) {
                tc_mma_fp8(
                    tmem + a * kAccCols,
                    a_desc + uint64_t(2u * kb),
                    b_desc + uint64_t(2u * kb),
                    kIdesc,
                    kb);
              }
              tc_commit(&smem.kv_empty[st]);
              if (t + 1u == ntile) {
                tc_commit(&smem.q_empty[qs]);
              }
              tc_commit(&smem.acc_full[a]);
            }

            if (a == 0u) {
              mma_acc_phase0 ^= 1u;
            } else {
              mma_acc_phase1 ^= 1u;
            }
            if (++kv_stage == kStages) {
              kv_stage = 0u;
              kv_phase ^= 1u;
            }
            acc_turn ^= 1u;
          }
        }
      }
    } else {
      // Epilogue warps 0..7 (two 4-warp warpgroups).
      const uint32_t wg = warp >> 2;
      const uint32_t warp_in_wg = warp & 3u;
      const uint32_t lt = (warp_in_wg << 5) | lane;
      const uint32_t my_acc = wg;

      while (g < hi) {
        uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
        next_work_item(smem.sStart, chunk_B, hi, g, r, req_l, k0, ntile);

        const uint32_t qs = q_stage;
        mbar_wait_cta(&smem.q_full[qs], q_phase);
        __syncwarp();
        tc_fence_after();
        if (++q_stage == 2u) {
          q_stage = 0u;
          q_phase ^= 1u;
        }

        if constexpr (!kSplitN) {
          fast_epilogue_item<kQ, 0u, kQ>(
              smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, k0, ntile, qs,
              kv_stage, kv_phase, acc_turn, epi_acc_phase0, epi_acc_phase1);
        } else {
          constexpr uint32_t kMid = kQ / 2u;
          if (wg == 0u) {
            fast_epilogue_item<kQ, 0u, kMid>(
                smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, k0, ntile, qs,
                kv_stage, kv_phase, acc_turn, epi_acc_phase0, epi_acc_phase1);
          } else {
            fast_epilogue_item<kQ, kMid, kQ>(
                smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, k0, ntile, qs,
                kv_stage, kv_phase, acc_turn, epi_acc_phase0, epi_acc_phase1);
          }
        }

        __syncwarp();
        if (elect_one()) {
          mbar_arrive(&smem.q_empty[qs]);
        }
      }
    }

    // 3. Load-balanced tail clean for [scored_tiles * 128, max_logits_len) (zero cost when empty).
    if (p.clean_logits != 0u && smem.sCleanStart[chunk_B] > 0) {
      __syncthreads();
      clean_tail_chunk(p, smem.sStart, smem.sCleanStart, req_base, chunk_B, tid, bid, num_ctas);
    }

    if (req_base + kMaxChunkReqs < p.B) {
      __syncthreads();
    }
  }

  tc_fence_before();
  __syncthreads();
  pdl_trigger_secondary();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_dealloc(tmem, kTmemCols);
  }
#endif  // LAOYAO_SM100_SPECIFIC_ARCH
}

// ---------------------------------------------------------------------------
// Path 2: General SM103 tcgen05 Scorer
//         (Arbitrary H >= 1, arbitrary Q >= 1, arbitrary block_size >= 1, arbitrary strides/alignment)
// ---------------------------------------------------------------------------

struct alignas(1024) GenSmem {
  alignas(1024) uint8_t sA[kTileDataBytes];                 // 128 x row_bytes (SW128 or SW64)
  alignas(1024) uint8_t sB[kFastHeads * kRowBytes];         // 32 x row_bytes (SW128 or SW64)
  alignas(128) uint32_t sSc[kTileK];                        // 128 scale words
  alignas(128) uint32_t sQsc[kIsFp4 ? 128u : 4u];           // 128 Q scale words
  alignas(16) float sW[kFastHeads];                         // 32 head weights
  alignas(16) int32_t sStart[kMaxChunkReqs + 1u];
  alignas(16) int32_t sCleanStart[kMaxChunkReqs + 1u];
  alignas(8) uint64_t mma_done;
  uint32_t tmem_base;
};

__global__ void __launch_bounds__(kGenThreads, 1) dsa_mqa_paged_general_kernel(const DsaMqaParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(1024) uint8_t smem_gen_raw[];
  GenSmem& smem = *reinterpret_cast<GenSmem*>(smem_gen_raw);

  constexpr uint32_t kGenTmemCols = kIsFp4 ? 64u : 32u;
  constexpr uint32_t kChunksPerRow = kRowBytes / 16u;  // 8 (FP8) or 4 (MXFP4)

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t bid = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const float neg_inf_f32 = -__int_as_float(0x7F800000);

  if (tid == 0u) {
    mbar_init(&smem.mma_done, 1u);
    fence_barrier_init();
  }
  if (warp == 0u) {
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

  pdl_wait_primary();

  uint32_t mma_phase = 0u;

  for (uint32_t req_base = 0u; req_base < p.B; req_base += kMaxChunkReqs) {
    const uint32_t chunk_B = ((p.B - req_base) < kMaxChunkReqs) ? (p.B - req_base) : kMaxChunkReqs;

    for (uint32_t r = tid; r < chunk_B; r += kGenThreads) {
      uint32_t tiles = 0u;
      uint32_t bypass = 0u;
      get_request_chunk_tiles(p, req_base + r, tiles, bypass);
      smem.sStart[r + 1u] = static_cast<int32_t>(tiles);
      uint32_t c_chunks = 0u;
      if (p.clean_logits != 0u && bypass == 0u) {
        const uint32_t col0 = tiles * kTileK;
        if (col0 < p.max_logits_len) {
          c_chunks = (p.max_logits_len - col0 + 127u) >> 7;
        }
      }
      smem.sCleanStart[r + 1u] = static_cast<int32_t>(c_chunks);
    }
    __syncthreads();

    if (warp == 0u) {
      uint32_t carry = 0u;
      uint32_t c_carry = 0u;
      for (uint32_t base = 0u; base < chunk_B; base += 32u) {
        const uint32_t r = base + lane;
        uint32_t val = (r < chunk_B) ? static_cast<uint32_t>(smem.sStart[r + 1u]) : 0u;
        val = warp_inclusive_sum_u32(val, lane);
        if (r < chunk_B) {
          smem.sStart[r + 1u] = static_cast<int32_t>(carry + val);
        }
        carry += __shfl_sync(0xFFFFFFFFu, val, 31);
        if (p.clean_logits != 0u) {
          uint32_t cval = (r < chunk_B) ? static_cast<uint32_t>(smem.sCleanStart[r + 1u]) : 0u;
          cval = warp_inclusive_sum_u32(cval, lane);
          if (r < chunk_B) {
            smem.sCleanStart[r + 1u] = static_cast<int32_t>(c_carry + cval);
          }
          c_carry += __shfl_sync(0xFFFFFFFFu, cval, 31);
        }
      }
      if (lane == 0u) {
        smem.sStart[0] = 0;
        smem.sCleanStart[0] = 0;
      }
    }
    __syncthreads();

    const uint32_t total_tiles = static_cast<uint32_t>(smem.sStart[chunk_B]);
    const uint32_t lo = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid)) / uint64_t(num_ctas));
    const uint32_t hi = static_cast<uint32_t>((uint64_t(total_tiles) * uint64_t(bid + 1u)) / uint64_t(num_ctas));

    uint32_t r = (lo < hi) ? binary_search_request(smem.sStart, chunk_B, lo) : chunk_B;

    for (uint32_t g = lo; g < hi; ++g) {
      while (r < chunk_B && static_cast<uint32_t>(smem.sStart[r + 1u]) <= g) {
        ++r;
      }
      const uint32_t req_abs = req_base + r;
      const uint32_t tile_k = g - static_cast<uint32_t>(smem.sStart[r]);
      const uint32_t key = tile_k * kTileK + tid;
      const uint32_t v_idx = key >> 3;
      const bool in_bounds = (key < p.max_logits_len);
      const bool write_top = (p.has_tops != 0u) && ((tid & 7u) == 0u) && (v_idx < p.tops_cols);

      // Load 128 keys (one key per thread) into swizzled SMEM sA and scales into sSc.
      const uint32_t page_idx = key / p.block_size;
      const uint32_t tok_off = key - page_idx * p.block_size;
      const bool key_has_page = in_bounds && (page_idx < p.max_num_blocks);

      const uint32_t sw_mask = kIsFp4 ? ((tid >> 1) & 3u) : (tid & 7u);
      if (key_has_page) {
        const int32_t raw_p = __ldg(p.block_table + int64_t(req_abs) * p.bt_row_stride + page_idx);
        const int32_t phys_p = (raw_p >= 0 && raw_p < p.num_blocks) ? raw_p : 0;
        const uint8_t* blk = p.kv_cache + int64_t(phys_p) * p.block_stride_bytes;
        const uint8_t* data_src = blk + int64_t(tok_off) * kRowBytes;
#pragma unroll
        for (uint32_t c = 0u; c < kChunksPerRow; ++c) {
          const uint4 v = load_u128_any(data_src + c * 16u);
          const uint32_t dst_off = tid * kRowBytes + (c ^ sw_mask) * 16u;
          *reinterpret_cast<uint4*>(smem.sA + dst_off) = v;
        }
        smem.sSc[tid] = load_u32_any(blk + int64_t(p.block_size) * kRowBytes + int64_t(tok_off) * 4);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t c = 0u; c < kChunksPerRow; ++c) {
          const uint32_t dst_off = tid * kRowBytes + (c ^ sw_mask) * 16u;
          *reinterpret_cast<uint4*>(smem.sA + dst_off) = z;
        }
        smem.sSc[tid] = 0u;
      }

      [[maybe_unused]] float kscale = 1.0f;
      if constexpr (!kIsFp4) {
        kscale = decode_fp8_k_scale(smem.sSc[tid], p.mx_scale);
      }
      fence_proxy_async_shared();
      __syncthreads();

      if constexpr (kIsFp4) {
        if (warp == 0u) {
          transpose_scales_128(smem.sSc, lane);
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one()) {
            tc_cp_32x128b_warpx4(tmem + 32u, make_scale_desc(to_shared(smem.sSc)));
          }
        }
      }

      // Score ALL Q tokens of this request while sA (and tmem sfa) stays resident!
      for (uint32_t q_idx = 0u; q_idx < p.Q_total; ++q_idx) {
        float score = 0.0f;

        for (uint32_t h0 = 0u; h0 < p.H; h0 += kFastHeads) {
          const uint32_t h_cnt = ((p.H - h0) < kFastHeads) ? (p.H - h0) : kFastHeads;
          const uint32_t brow = tid >> 2;  // 0..31
          const uint32_t c_sub = tid & 3u;
          const uint32_t b_sw = kIsFp4 ? ((brow >> 1) & 3u) : (brow & 7u);

          if (brow < h_cnt) {
            const uint8_t* q_src =
                p.q_u8 + int64_t(req_abs) * p.q_stride_b + int64_t(q_idx) * p.q_stride_q +
                int64_t(h0 + brow) * kRowBytes;
            *reinterpret_cast<uint4*>(smem.sB + brow * kRowBytes + (c_sub ^ b_sw) * 16u) =
                load_u128_any(q_src + c_sub * 16u);
            if constexpr (!kIsFp4) {
              const uint32_t c2 = c_sub + 4u;
              *reinterpret_cast<uint4*>(smem.sB + brow * kRowBytes + (c2 ^ b_sw) * 16u) =
                  load_u128_any(q_src + c2 * 16u);
            }
          } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(smem.sB + brow * kRowBytes + (c_sub ^ b_sw) * 16u) = z;
            if constexpr (!kIsFp4) {
              const uint32_t c2 = c_sub + 4u;
              *reinterpret_cast<uint4*>(smem.sB + brow * kRowBytes + (c2 ^ b_sw) * 16u) = z;
            }
          }

          if (tid < kFastHeads) {
            smem.sW[tid] = (tid < h_cnt) ? (0.5f * load_weight_f32(p, req_abs, q_idx, h0 + tid)) : 0.0f;
            if constexpr (kIsFp4) {
              smem.sQsc[tid] = (tid < h_cnt)
                  ? __ldg(p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                          int64_t(q_idx) * p.qsc_stride_q + (h0 + tid))
                  : 0u;
            }
          } else if constexpr (kIsFp4) {
            smem.sQsc[tid] = 0u;
          }

          fence_proxy_async_shared();
          __syncthreads();

          if (warp == 0u) {
            if constexpr (kIsFp4) {
              transpose_scales_128(smem.sQsc, lane);
              fence_proxy_async_shared();
              __syncwarp();
            }
            tc_fence_after();
            if (elect_one()) {
              if constexpr (kIsFp4) {
                tc_cp_32x128b_warpx4(tmem + 36u, make_scale_desc(to_shared(smem.sQsc)));
#pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                  tc_mma_mxf4(
                      tmem,
                      a_desc + uint64_t(2u * kb),
                      b_desc + uint64_t(2u * kb),
                      make_mxf4_idesc(kFastHeads, kb),
                      tmem + 32u,
                      tmem + 36u,
                      kb);
                }
              } else {
                constexpr uint32_t kIdesc = make_fp8_idesc(kFastHeads);
#pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                  tc_mma_fp8(
                      tmem,
                      a_desc + uint64_t(2u * kb),
                      b_desc + uint64_t(2u * kb),
                      kIdesc,
                      kb);
                }
              }
              tc_commit(&smem.mma_done);
            }
          }

          mbar_wait_cta(&smem.mma_done, mma_phase);
          mma_phase ^= 1u;
          __syncwarp();
          tc_fence_after();

          float d[32];
          tc_ld_32x32b_x32(tmem + ((warp * 32u) << 16), d);
          tc_wait_ld();
          tc_fence_before();
          score += reduce_32_heads_relu_halfw_f32(d, smem.sW);
          __syncthreads();
        }

        if constexpr (!kIsFp4) {
          score *= kscale;
        }

        const int32_t end_len = get_token_valid_len(p, req_abs, q_idx);
        const uint32_t row_idx = req_abs * p.Q_total + q_idx;
        const bool valid = (static_cast<int32_t>(key) < end_len) && in_bounds;
        uint32_t top = 0u;
        if (valid) {
          if (p.out_bf16 != 0u) {
            const uint16_t bits = f32_to_bf16_bits_no_neg0(score);
            static_cast<uint16_t*>(p.out)[int64_t(row_idx) * p.out_row_stride + key] = bits;
            if (p.has_tops != 0u) top = order16_from_bf16_bits(bits);
          } else {
            static_cast<float*>(p.out)[int64_t(row_idx) * p.out_row_stride + key] = score;
            if (p.has_tops != 0u) top = order16_from_bf16_bits(f32_to_bf16_bits_no_neg0(score));
          }
        } else if (in_bounds && p.clean_logits != 0u) {
          if (p.out_bf16 != 0u) {
            static_cast<uint16_t*>(p.out)[int64_t(row_idx) * p.out_row_stride + key] = 0xFF80u;
          } else {
            static_cast<float*>(p.out)[int64_t(row_idx) * p.out_row_stride + key] = neg_inf_f32;
          }
        }

        if (p.has_tops != 0u) {
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
          top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
          if (write_top) {
            p.out_tops[int64_t(row_idx) * p.tops_row_stride + v_idx] = static_cast<uint16_t>(top);
          }
        }
      }

      __syncthreads();
    }

    if (p.clean_logits != 0u && smem.sCleanStart[chunk_B] > 0) {
      __syncthreads();
      clean_tail_chunk(p, smem.sStart, smem.sCleanStart, req_base, chunk_B, tid, bid, num_ctas);
    }

    if (req_base + kMaxChunkReqs < p.B) {
      __syncthreads();
    }
  }

  tc_fence_before();
  __syncthreads();
  pdl_trigger_secondary();
  if (warp == 0u) {
    tc_fence_after();
    tmem_dealloc(tmem, kGenTmemCols);
  }
#endif  // LAOYAO_SM100_SPECIFIC_ARCH
}

// ---------------------------------------------------------------------------
// Host Helpers, TMA Descriptor Builders & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_relaxed);
    if (v != 0u) return v;
    int sm_count = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
    v = static_cast<uint32_t>(sm_count);
    cache[dev_id].store(v, std::memory_order_relaxed);
    return v;
  }
  int sm_count = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm_count);
}

template <uint32_t kQ>
inline void ensure_fast_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      dsa_mqa_paged_fast_kernel<kQ>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

inline CUtensorMap make_tma_k_3d(
    const void* kv_ptr, uint64_t num_blocks, uint64_t block_stride_bytes) {
  CUtensorMap tmap{};
  const uint64_t global_dim[3] = {kRowBytes, kFastPage, num_blocks};
  const uint64_t safe_blk_stride =
      (num_blocks > 1ull) ? block_stride_bytes : (((kFastPage * kEntryBytes) + 15ull) & ~15ull);
  const uint64_t global_strides[2] = {kRowBytes, safe_blk_stride};
  const uint32_t box_dim[3] = {kRowBytes, kFastPage, 1u};
  const uint32_t elem_strides[3] = {1u, 1u, 1u};
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      3u,
      const_cast<void*>(kv_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      kSwizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled(tmap_k) failed: CUresult=" << int(res);
  return tmap;
}

inline CUtensorMap make_tma_q_4d(
    const void* q_ptr, uint64_t Q_total, uint64_t B, uint64_t q_stride_q, uint64_t q_stride_b) {
  CUtensorMap tmap{};
  const uint64_t safe_sq = (Q_total > 1ull) ? q_stride_q : (kFastHeads * kRowBytes);
  const uint64_t safe_sb = (B > 1ull) ? q_stride_b : (Q_total * safe_sq);
  const uint64_t global_dim[4] = {kRowBytes, kFastHeads, Q_total, B};
  const uint64_t global_strides[3] = {kRowBytes, safe_sq, safe_sb};
  const uint32_t box_dim[4] = {kRowBytes, kFastHeads, 1u, 1u};
  const uint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      4u,
      const_cast<void*>(q_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      kSwizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled(tmap_q) failed: CUresult=" << int(res);
  return tmap;
}

template <uint32_t kQ>
inline void launch_fast_impl(
    const CUtensorMap& tmap_k,
    const CUtensorMap& tmap_q,
    const DsaMqaParams& p,
    uint32_t sm_count,
    int dev_id,
    cudaStream_t stream) {
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(FastSmem<kQ>));
  constexpr uint32_t kCtasPerSm = fast_ctas_per_sm<kQ>();
  static_assert(kSmemBytes * kCtasPerSm <= kSmemBudget, "FastSmem exceeds Blackwell 227 KiB budget");
  static_assert(fast_tmem_cols<kQ>() * kCtasPerSm <= 512u, "Fast TMEM allocation exceeds 512 columns");

  ensure_fast_smem_configured<kQ>(dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(sm_count * kCtasPerSm, 1u, 1u);
  cfg.blockDim = dim3(fast_threads<kQ>(), 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_mqa_paged_fast_kernel<kQ>, tmap_k, tmap_q, p));
}

inline void dispatch_fast_chunk(
    const CUtensorMap& tmap_k,
    const CUtensorMap& tmap_q,
    const DsaMqaParams& p,
    uint32_t sm_count,
    int dev_id,
    cudaStream_t stream) {
  switch (p.q_chunk) {
    case 1u: launch_fast_impl<1u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 2u: launch_fast_impl<2u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 3u: launch_fast_impl<3u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 4u: launch_fast_impl<4u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 5u: launch_fast_impl<5u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 6u: launch_fast_impl<6u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 7u: launch_fast_impl<7u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    case 8u: launch_fast_impl<8u>(tmap_k, tmap_q, p, sm_count, dev_id, stream); break;
    default: TVM_FFI_ICHECK(false) << "Invalid fast q_chunk=" << p.q_chunk;
  }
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

inline bool is_b16_int(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return (dt.code == kDLUInt || dt.code == kDLInt) && dt.bits == 16 && dt.lanes == 1;
}

void RunDsaMqaLogitsPaged(
    tvm::ffi::TensorView q_u8,
    tvm::ffi::TensorView q_scales,
    tvm::ffi::TensorView kv_cache_u8,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView context_lens,
    tvm::ffi::TensorView per_token_lens,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_tops,
    int32_t mx_scale,
    int32_t causal_verify,
    int32_t use_per_token_lens,
    int32_t clean_logits,
    int32_t has_tops,
    int32_t skip_short_threshold) {
  TVM_FFI_ICHECK_EQ(q_u8.device().device_type, kDLCUDA);
  const int dev_id = q_u8.device().device_id;

  TVM_FFI_ICHECK_EQ(q_u8.ndim(), 4);
  TVM_FFI_ICHECK(is_u8(q_u8));
  const int64_t B64 = q_u8.size(0);
  const int64_t Q64 = q_u8.size(1);
  const int64_t H64 = q_u8.size(2);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(Q64, 1);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_EQ(q_u8.size(3), static_cast<int64_t>(kRowBytes));
  TVM_FFI_ICHECK_EQ(q_u8.stride(3), 1);
  if (H64 > 1) {
    TVM_FFI_ICHECK_EQ(q_u8.stride(2), static_cast<int64_t>(kRowBytes));
  }

  TVM_FFI_ICHECK_EQ(kv_cache_u8.ndim(), 3);
  TVM_FFI_ICHECK(is_u8(kv_cache_u8));
  const int64_t num_blocks64 = kv_cache_u8.size(0);
  const int64_t block_size64 = kv_cache_u8.size(1);
  TVM_FFI_ICHECK_GE(num_blocks64, 1);
  TVM_FFI_ICHECK_GE(block_size64, 1);
  TVM_FFI_ICHECK_EQ(kv_cache_u8.size(2), static_cast<int64_t>(kEntryBytes));
  TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(2), 1);
  if (block_size64 > 1) {
    TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(1), static_cast<int64_t>(kEntryBytes));
  }
  const int64_t block_stride_bytes = kv_cache_u8.stride(0);
  if (num_blocks64 > 1) {
    TVM_FFI_ICHECK_GE(block_stride_bytes, block_size64 * static_cast<int64_t>(kEntryBytes));
  }

  TVM_FFI_ICHECK_EQ(weights.ndim(), 3);
  const bool weights_bf16 = is_bf16(weights);
  TVM_FFI_ICHECK(is_f32(weights) || weights_bf16);
  TVM_FFI_ICHECK_EQ(weights.size(0), B64);
  TVM_FFI_ICHECK_EQ(weights.size(1), Q64);
  TVM_FFI_ICHECK_EQ(weights.size(2), H64);
  if (H64 > 1) {
    TVM_FFI_ICHECK_EQ(weights.stride(2), 1);
  }

  if constexpr (kIsFp4) {
    TVM_FFI_ICHECK_EQ(q_scales.ndim(), 3);
    TVM_FFI_ICHECK(is_i32(q_scales));
    TVM_FFI_ICHECK_EQ(q_scales.size(0), B64);
    TVM_FFI_ICHECK_EQ(q_scales.size(1), Q64);
    TVM_FFI_ICHECK_EQ(q_scales.size(2), H64);
    if (H64 > 1) {
      TVM_FFI_ICHECK_EQ(q_scales.stride(2), 1);
    }
  }

  if (use_per_token_lens != 0) {
    TVM_FFI_ICHECK_EQ(per_token_lens.ndim(), 2);
    TVM_FFI_ICHECK(is_i32(per_token_lens));
    TVM_FFI_ICHECK_EQ(per_token_lens.size(0), B64);
    TVM_FFI_ICHECK_EQ(per_token_lens.size(1), Q64);
    if (Q64 > 1) {
      TVM_FFI_ICHECK_EQ(per_token_lens.stride(1), 1);
    }
  } else {
    TVM_FFI_ICHECK_EQ(context_lens.ndim(), 1);
    TVM_FFI_ICHECK(is_i32(context_lens));
    TVM_FFI_ICHECK_EQ(context_lens.size(0), B64);
    if (B64 > 1) {
      TVM_FFI_ICHECK_EQ(context_lens.stride(0), 1);
    }
  }

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK(is_i32(block_table));
  TVM_FFI_ICHECK_EQ(block_table.size(0), B64);
  TVM_FFI_ICHECK_GE(block_table.size(1), 0);
  if (block_table.size(1) > 1) {
    TVM_FFI_ICHECK_EQ(block_table.stride(1), 1);
  }

  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  const bool out_bf16 = is_bf16(out);
  TVM_FFI_ICHECK(is_f32(out) || out_bf16);
  TVM_FFI_ICHECK_EQ(out.size(0), B64 * Q64);
  TVM_FFI_ICHECK_GE(out.size(1), 0);
  if (out.size(1) > 1) {
    TVM_FFI_ICHECK_EQ(out.stride(1), 1);
  }

  const int64_t max_logits_len64 = out.size(1);
  const int64_t tops_cols64 = (max_logits_len64 + 7) / 8;
  if (has_tops != 0) {
    TVM_FFI_ICHECK_EQ(out_tops.ndim(), 2);
    TVM_FFI_ICHECK(is_b16_int(out_tops));
    TVM_FFI_ICHECK_EQ(out_tops.size(0), B64 * Q64);
    TVM_FFI_ICHECK_EQ(out_tops.size(1), tops_cols64);
    if (tops_cols64 > 1) {
      TVM_FFI_ICHECK_EQ(out_tops.stride(1), 1);
    }
  }

  if (B64 == 0 || max_logits_len64 == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  const int64_t out_elem_bytes = out_bf16 ? 2 : 4;
  const bool out_16b =
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) &&
      (((out.stride(0) * out_elem_bytes) & 15) == 0);

  DsaMqaParams p{};
  p.q_u8 = static_cast<const uint8_t*>(q_u8.data_ptr());
  p.q_scales = kIsFp4 ? static_cast<const uint32_t*>(q_scales.data_ptr()) : nullptr;
  p.kv_cache = static_cast<const uint8_t*>(kv_cache_u8.data_ptr());
  p.weights = weights.data_ptr();
  p.context_lens = (use_per_token_lens == 0) ? static_cast<const int32_t*>(context_lens.data_ptr()) : nullptr;
  p.per_token_lens = (use_per_token_lens != 0) ? static_cast<const int32_t*>(per_token_lens.data_ptr()) : nullptr;
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.out = out.data_ptr();
  p.out_tops = (has_tops != 0) ? static_cast<uint16_t*>(out_tops.data_ptr()) : nullptr;

  p.q_stride_b = q_u8.stride(0);
  p.q_stride_q = q_u8.stride(1);
  p.qsc_stride_b = kIsFp4 ? q_scales.stride(0) : 0;
  p.qsc_stride_q = kIsFp4 ? q_scales.stride(1) : 0;
  p.block_stride_bytes = block_stride_bytes;
  p.w_stride_b = weights.stride(0);
  p.w_stride_q = weights.stride(1);
  p.ptl_row_stride = (use_per_token_lens != 0) ? per_token_lens.stride(0) : 0;
  p.bt_row_stride = block_table.stride(0);
  p.out_row_stride = out.stride(0);
  p.tops_row_stride = (has_tops != 0) ? out_tops.stride(0) : 0;

  p.B = static_cast<uint32_t>(B64);
  p.Q_total = static_cast<uint32_t>(Q64);
  p.q_offset = 0u;
  p.q_chunk = static_cast<uint32_t>(Q64);
  p.H = static_cast<uint32_t>(H64);
  p.block_size = static_cast<uint32_t>(block_size64);
  p.num_blocks = static_cast<int32_t>(num_blocks64);
  p.max_num_blocks = static_cast<uint32_t>(block_table.size(1));
  p.max_logits_len = static_cast<uint32_t>(max_logits_len64);
  p.tops_cols = static_cast<uint32_t>(tops_cols64);
  p.skip_short_threshold = skip_short_threshold;

  p.mx_scale = (mx_scale != 0) ? 1u : 0u;
  p.causal_verify = (causal_verify != 0) ? 1u : 0u;
  p.use_per_token_lens = (use_per_token_lens != 0) ? 1u : 0u;
  p.clean_logits = (clean_logits != 0) ? 1u : 0u;
  p.has_tops = (has_tops != 0) ? 1u : 0u;
  p.out_bf16 = out_bf16 ? 1u : 0u;
  p.weights_bf16 = weights_bf16 ? 1u : 0u;
  p.out_16b_aligned = out_16b ? 1u : 0u;

  constexpr uint64_t kTmaMaxStride = (1ull << 40);
  const bool kv_tma_ok =
      (block_size64 == static_cast<int64_t>(kFastPage)) &&
      ((reinterpret_cast<uintptr_t>(p.kv_cache) & 15u) == 0u) &&
      (num_blocks64 == 1 ||
       ((block_stride_bytes & 15) == 0 && static_cast<uint64_t>(block_stride_bytes) < kTmaMaxStride));
  const bool q_tma_ok =
      (H64 == static_cast<int64_t>(kFastHeads)) &&
      ((reinterpret_cast<uintptr_t>(p.q_u8) & 15u) == 0u) &&
      (Q64 == 1 || ((p.q_stride_q & 15) == 0 && p.q_stride_q > 0 && static_cast<uint64_t>(p.q_stride_q) < kTmaMaxStride)) &&
      (B64 == 1 || ((p.q_stride_b & 15) == 0 && p.q_stride_b > 0 && static_cast<uint64_t>(p.q_stride_b) < kTmaMaxStride));

  if (kv_tma_ok && q_tma_ok) {
    const CUtensorMap tmap_k = make_tma_k_3d(
        p.kv_cache, static_cast<uint64_t>(num_blocks64), static_cast<uint64_t>(block_stride_bytes));
    const CUtensorMap tmap_q = make_tma_q_4d(
        p.q_u8,
        static_cast<uint64_t>(Q64),
        static_cast<uint64_t>(B64),
        static_cast<uint64_t>(p.q_stride_q),
        static_cast<uint64_t>(p.q_stride_b));

    for (uint32_t q_off = 0u; q_off < p.Q_total; q_off += 8u) {
      DsaMqaParams chunk_p = p;
      chunk_p.q_offset = q_off;
      chunk_p.q_chunk = ((p.Q_total - q_off) < 8u) ? (p.Q_total - q_off) : 8u;
      dispatch_fast_chunk(tmap_k, tmap_q, chunk_p, sm_count, dev_id, stream);
    }
    return;
  }

  // General SM103 tcgen05 path (arbitrary H, arbitrary block_size, arbitrary alignment).
  constexpr uint32_t kGenSmemBytes = static_cast<uint32_t>(sizeof(GenSmem));
  static_assert(kGenSmemBytes <= 48u * 1024u, "GenSmem should fit in standard 48 KiB SMEM");

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(sm_count, 1u, 1u);
  cfg.blockDim = dim3(kGenThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kGenSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dsa_mqa_paged_general_kernel, p));
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaMqaLogitsPaged);
