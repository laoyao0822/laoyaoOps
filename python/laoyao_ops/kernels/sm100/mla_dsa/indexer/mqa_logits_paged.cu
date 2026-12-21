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
//        - Persistent Warp-Specialized SM103 tcgen05 kernel:
//            * 2 CTAs/SM 6-warp for MXFP4 Q=1..3 & FP8 Q=1..2;
//            * 1 CTA/SM Dual-Producer + decoupled UTCCP + single-thread MMA (4-warp Spec WG @ 56 regs) +
//              2-WG (224 regs, Q=5..7) or 3-WG (152 regs, Q=4, Q=8 Split-N) Math WGs for MXFP4 Q=4..8;
//            * 1 CTA/SM 3-WG (Q=3..4) or 2-WG (Q=5..8) for FP8 Q=3..8.
//          Key-balanced across all SMs, zero-sync warp-register schedule for chunk_B <= 32 (clean_logits=0),
//          and macro-batched in chunks of 512 requests so arbitrary B >= 0 requires zero workspace.
//        - Packs Q verify tokens (kQ in 1..8; Q > 8 tiled in chunks of <= 8) into N = kQ * 32 tcgen05 columns
//          (with 3-WG chunk-reuse Split-N 2x128 for MXFP4 Q=8) so every 128-key (2-page) KV tile is read
//          from HBM ONLY ONCE across all Q verify tokens and Q is loaded ONLY ONCE per request span.
//        - 3D TMA (SWIZZLE_128B / SWIZZLE_64B, L2 256B promotion) for KV pages with arbitrary 64-bit
//          block_stride_bytes (contiguous pools, HiSparse 4608B stride, packed [MLA | Indexer] pools).
//        - 4D TMA for Q tokens (supports arbitrary 16B-aligned q_stride_q and q_stride_b), thread-local cached.
//        - Deep multi-stage KV SMEM pipeline (4..10 FP8 / 10..22 MXFP4 stages), double-buffered Q & TMEM accs,
//          CTA-scoped mbarrier waits with hardware-sleep timeout, 128-thread early acc_empty arrive + volatile
//          zero-word scheduling barrier, pipelined tcgen05.ld.x32, Blackwell BF16x2 (cvt.rn.relu.bf16x2.f32 +
//          4-chain HFMA2) & FP32 (FADD2/FFMA2) ReLU reductions, branchless full-tile stores, vectorized 128-bit
//          load-balanced clean_logits (-inf tail), optional 8-key max `out_tops`, skip_short_threshold, PDL.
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
constexpr uint32_t kMaxChunkReqs = 512u;                             // Macro-batch size in SMEM (2 KiB)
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
  return kIsFp4 && (kQ >= 8u);
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_tok0() {
  return fast_split_n<kQ>() ? ((kQ + 1u) / 2u) : kQ;
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_ctas_per_sm() {
  if constexpr (kIsFp4) {
    return (kQ <= 3u) ? 2u : 1u;  // 2 CTAs/SM for Q=1..3; 1 CTA/SM Dual-Prod+UTCCP for Q=4..8
  } else {
    return (kQ <= 2u) ? 2u : 1u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_epi_wgs() {
  if constexpr (fast_ctas_per_sm<kQ>() == 2u) {
    return 1u;
  } else if constexpr (kIsFp4) {
    return (kQ == 4u || kQ == 8u) ? 3u : 2u;  // 3-WG (152r) for Q=4,8; 2-WG non-split (224r) for Q=5,6,7
  } else if constexpr (kQ <= 4u) {
    return 3u;
  } else {
    return 2u;  // FP8 Q=5..8: 2 accs * Q*32 <= 512 TMEM cols without Split-N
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
  return (fast_epi_wgs<kQ>() * 4u + fast_spec_warps<kQ>()) * 32u;  // 192, 320, 384, or 512
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_stages() {
  if constexpr (kIsFp4) {
    if constexpr (kQ == 1u) return 11u;  // 2 CTAs/SM -> 22 stages/SM
    if constexpr (kQ <= 3u) return 10u;  // 2 CTAs/SM -> 20 stages/SM
    if constexpr (kQ == 4u) return 22u;  // 1 CTA/SM 3-WG, NO Split-N (384+88+8=480 <= 512 TMEM)
    if constexpr (kQ == 5u) return 21u;  // 1 CTA/SM 2-WG, NO Split-N (320+84+16=420 <= 512 TMEM)
    if constexpr (kQ == 6u) return 20u;  // 1 CTA/SM 2-WG, NO Split-N (384+80+16=480 <= 512 TMEM)
    if constexpr (kQ == 7u) return 12u;  // 1 CTA/SM 2-WG, NO Split-N (448+48+16=512 <= 512 TMEM)
    return 20u;                          // 1 CTA/SM 3-WG Split-N (Q=8: 384+80+16=480 <= 512 TMEM)
  } else {
    if constexpr (kQ == 1u) return 5u;   // 2 CTAs/SM -> 10 stages/SM
    if constexpr (kQ == 2u) return 4u;   // 2 CTAs/SM -> 8 stages/SM
    if constexpr (kQ == 3u) return 10u;
    if constexpr (kQ <= 6u) return 9u;
    return 8u;
  }
}

template <uint32_t kQ>
__host__ __device__ constexpr uint32_t fast_chunk_tiles() {
  return fast_split_n<kQ>() ? 12u : 1u;  // Q=8 3-WG Split-N: 12 = 4 tiles/WG, 8 prefetch stages ahead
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

__device__ __forceinline__ void bar_sync(uint32_t bar_id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(count) : "memory");
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
}

template <uint32_t kRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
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

__device__ __forceinline__ void st_global_cs_f32(float* ptr, float val) {
  asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void st_global_cs_u16(uint16_t* ptr, uint16_t val) {
  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(ptr), "h"(val) : "memory");
}

__device__ __forceinline__ void st_global_cs_v4(void* ptr, uint4 val) {
  asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};"
               ::"l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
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

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint16_t bits;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
  return bits;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_no_neg0(float x) {
  uint16_t bits = f32_to_bf16_bits(x);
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

template <uint32_t kQ>
__device__ __forceinline__ void load_q_weights_to_smem(
    const DsaMqaParams& p, float* __restrict__ sw_dst, uint32_t req_abs, uint32_t lane) {
  if constexpr (kIsFp4) {
    const int64_t w_off0 =
        int64_t(req_abs) * p.w_stride_b + int64_t(p.q_offset) * p.w_stride_q + int64_t(lane);
    const int64_t w_sq = p.w_stride_q;
    if (p.out_bf16 != 0u && p.has_tops == 0u) {
      nv_bfloat162* sw_bf16 = reinterpret_cast<nv_bfloat162*>(sw_dst);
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
    } else {
      if (p.weights_bf16 != 0u) {
        const uint16_t* wp = static_cast<const uint16_t*>(p.weights) + w_off0;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          const float w_raw = __uint_as_float(static_cast<uint32_t>(__ldg(wp)) << 16);
          sw_dst[t * kFastHeads + lane] = 0.5f * w_raw;
          wp += w_sq;
        }
      } else {
        const float* wp = static_cast<const float*>(p.weights) + w_off0;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          sw_dst[t * kFastHeads + lane] = 0.5f * __ldg(wp);
          wp += w_sq;
        }
      }
    }
  } else {
    if (p.out_bf16 != 0u && p.has_tops == 0u) {
      nv_bfloat162* sw_bf16 = reinterpret_cast<nv_bfloat162*>(sw_dst);
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        const float w_even = load_weight_f32(p, req_abs, p.q_offset + t, lane);
        const float w_odd = __shfl_xor_sync(0xFFFFFFFFu, w_even, 1);
        if ((lane & 1u) == 0u) {
          sw_bf16[t * 16u + (lane >> 1)] = __floats2bfloat162_rn(w_even, w_odd);
        }
      }
    } else {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        sw_dst[t * kFastHeads + lane] = 0.5f * load_weight_f32(p, req_abs, p.q_offset + t, lane);
      }
    }
  }
}

__device__ __forceinline__ nv_bfloat162 cvt_relu_bf16x2_f32(float lo, float hi) {
  uint32_t packed;
  asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
  return *reinterpret_cast<const nv_bfloat162*>(&packed);
}

// Packed Blackwell dual-rate FADD2 + FFMA2 weighted ReLU head reduction:
//   sum_{h=0}^{31} w[h] * relu(d[h]) = sum_{h=0}^{31} (0.5 * w[h]) * (d[h] + |d[h]|)
// 16x FADD2 + 16x FFMA2 across 4 independent F32x2 accumulator chains (minimum issue slots).
__device__ __forceinline__ float finish_8_f32(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7) {
  float a0, a1, a2, a3, o0, o1;
  add2_rn(s0, s1, s2, s3, a0, a1);
  add2_rn(s4, s5, s6, s7, a2, a3);
  add2_rn(a0, a1, a2, a3, o0, o1);
  return o0 + o1;
}

__device__ __forceinline__ float reduce_32_heads_relu_smem_f32(
    const float (&d)[32], const float* __restrict__ hw, float z0 = 0.0f) {
  float s0 = z0, s1 = z0, s2 = z0, s3 = z0;
  float s4 = z0, s5 = z0, s6 = z0, s7 = z0;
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
  return finish_8_f32(s0, s1, s2, s3, s4, s5, s6, s7);
}

__device__ __forceinline__ float reduce_32_heads_relu_reg_f32(
    const float (&d)[32], const float4* hw4, float z0 = 0.0f) {
  float s0 = z0, s1 = z0, s2 = z0, s3 = z0;
  float s4 = z0, s5 = z0, s6 = z0, s7 = z0;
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
  return finish_8_f32(s0, s1, s2, s3, s4, s5, s6, s7);
}

// Ultra-fast Blackwell BF16x2 weighted ReLU head reduction (for BF16 output without out_tops):
// 16x cvt.rn.relu.bf16x2.f32 + 16x HFMA2 across 4 independent chains (~4x fewer FMA cycles).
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
    uint32_t num_threads,
    uint32_t bid,
    uint32_t num_ctas) {
  const uint32_t total_clean = static_cast<uint32_t>(sCleanStart[chunk_B]);
  const uint32_t c_lo =
      static_cast<uint32_t>((uint64_t(total_clean) * uint64_t(bid)) / uint64_t(num_ctas));
  const uint32_t c_hi =
      static_cast<uint32_t>((uint64_t(total_clean) * uint64_t(bid + 1u)) / uint64_t(num_ctas));
  if (c_lo >= c_hi) return;

  const float neg_inf_f32 = -__int_as_float(0x7F800000);
  const uint4 neg_inf_f32x4 = make_uint4(0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u);
  const uint4 neg_inf_bf16x8 = make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);

  uint32_t g = c_lo;
  uint32_t r = binary_search_request(sCleanStart, chunk_B, c_lo);
  while (g < c_hi) {
    const uint32_t r_end = static_cast<uint32_t>(sCleanStart[r + 1u]);
    const uint32_t bound = (c_hi < r_end) ? c_hi : r_end;
    const uint32_t span = bound - g;
    const uint32_t scored_tiles = static_cast<uint32_t>(sStart[r + 1u] - sStart[r]);
    const uint32_t c_start = (scored_tiles + (g - static_cast<uint32_t>(sCleanStart[r]))) << 7;
    const uint32_t c_raw_end = c_start + (span << 7);
    const uint32_t c_end = (c_raw_end < p.max_logits_len) ? c_raw_end : p.max_logits_len;
    const uint32_t req_abs = req_base + r;
    const uint32_t n_elems = (c_end > c_start) ? (c_end - c_start) : 0u;

    if (n_elems > 0u) {
      if (p.out_bf16 != 0u) {
        if (p.out_16b_aligned != 0u) {
          const uint32_t n_vec = n_elems >> 3;
          const uint32_t vec_end = c_start + (n_vec << 3);
          for (uint32_t tok = 0u; tok < p.q_chunk; ++tok) {
            const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
            uint16_t* row = static_cast<uint16_t*>(p.out) + int64_t(row_idx) * p.out_row_stride;
            for (uint32_t v = tid; v < n_vec; v += num_threads) {
              st_global_cs_v4(row + c_start + (v << 3), neg_inf_bf16x8);
            }
            if (vec_end + tid < c_end) {
              st_global_cs_u16(row + vec_end + tid, 0xFF80u);
            }
          }
        } else {
          for (uint32_t tok = 0u; tok < p.q_chunk; ++tok) {
            const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
            uint16_t* row = static_cast<uint16_t*>(p.out) + int64_t(row_idx) * p.out_row_stride;
            for (uint32_t col = c_start + tid; col < c_end; col += num_threads) {
              st_global_cs_u16(row + col, 0xFF80u);
            }
          }
        }
      } else {
        if (p.out_16b_aligned != 0u) {
          const uint32_t n_vec = n_elems >> 2;
          const uint32_t vec_end = c_start + (n_vec << 2);
          for (uint32_t tok = 0u; tok < p.q_chunk; ++tok) {
            const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
            float* row = static_cast<float*>(p.out) + int64_t(row_idx) * p.out_row_stride;
            for (uint32_t v = tid; v < n_vec; v += num_threads) {
              st_global_cs_v4(row + c_start + (v << 2), neg_inf_f32x4);
            }
            if (vec_end + tid < c_end) {
              st_global_cs_f32(row + vec_end + tid, neg_inf_f32);
            }
          }
        } else {
          for (uint32_t tok = 0u; tok < p.q_chunk; ++tok) {
            const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
            float* row = static_cast<float*>(p.out) + int64_t(row_idx) * p.out_row_stride;
            for (uint32_t col = c_start + tid; col < c_end; col += num_threads) {
              st_global_cs_f32(row + col, neg_inf_f32);
            }
          }
        }
      }

      if (p.has_tops != 0u) {
        const uint32_t t_start = c_start >> 3;
        const uint32_t t_raw_end = (c_end + 7u) >> 3;
        const uint32_t t_end = (t_raw_end < p.tops_cols) ? t_raw_end : p.tops_cols;
        for (uint32_t tok = 0u; tok < p.q_chunk; ++tok) {
          const uint32_t row_idx = req_abs * p.Q_total + p.q_offset + tok;
          uint16_t* trow = p.out_tops + int64_t(row_idx) * p.tops_row_stride;
          for (uint32_t v = t_start + tid; v < t_end; v += num_threads) {
            st_global_cs_u16(trow + v, 0u);
          }
        }
      }
    }

    g = bound;
    while (r < chunk_B && static_cast<uint32_t>(sCleanStart[r + 1u]) <= g) {
      ++r;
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
  static constexpr bool kHasUtccp = fast_has_utccp_warp<kQ>();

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
__device__ __forceinline__ void fast_epilogue_pass(
    FastSmem<kQ>& smem,
    const DsaMqaParams& p,
    uint32_t tmem,
    uint32_t my_acc,
    uint32_t warp_in_wg,
    uint32_t lt,
    uint32_t req_abs,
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
      : ((kTokCount <= 3u) ? kTokCount : (kIsFp4 ? 4u : 2u));
  constexpr bool kF32DoubleBuf =
      kBigRegBudget && (kTokCount >= 3u) && (kIsFp4 ? (kTokCount <= 7u) : (kTokCount <= 6u));
  constexpr uint32_t kRegF32Tokens = kBigRegBudget
      ? ((kTokCount <= 4u) ? kTokCount
                           : ((kTokCount <= 6u) ? 4u : ((kIsFp4 && kTokCount == 7u) ? 3u : 0u)))
      : ((kTokCount <= 2u)
             ? kTokCount
             : ((kSingleWg && kIsFp4 && kTokCount == 3u) ? 3u : (kIsFp4 ? 2u : 0u)));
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
    // Prevent ptxas from rematerializing cvta.to.shared (S2R SR_CgaCtaId) inside the hot tile loop.
    asm volatile("" : "+r"(acc_full_fixed), "+r"(acc_empty_fixed), "+r"(zero_addr));
  }
  const float neg_inf_f32 = -__int_as_float(0x7F800000);
  const float* sw_base = &smem.sW[qs * kN + tok_lo * kFastHeads];

  // Uniform minimum valid key end across this pass's tokens (branchless full-tile fast path).
  int32_t min_end = static_cast<int32_t>(p.max_logits_len);
#pragma unroll
  for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
    const int32_t e = smem.sEnd[qs * 8u + tok_lo + ti];
    if (e < min_end) min_end = e;
  }
  const uint32_t u_min_end = (min_end > 0) ? static_cast<uint32_t>(min_end) : 0u;

  const uint32_t t0 = kSingleWg
      ? 0u
      : ((my_acc >= acc_turn) ? (my_acc - acc_turn) : (my_acc + kEpiWgs - acc_turn));
  [[maybe_unused]] uint32_t st = kv_stage + t0;
  if constexpr (!kIsFp4) {
    if (st >= kStages) st -= kStages;
  }

  const uint32_t row0 = req_abs * p.Q_total + p.q_offset + tok_lo;
  const int64_t out_stride = p.out_row_stride;
  const int64_t tops_stride = p.tops_row_stride;
  uint32_t tile_k_base = k0 + t0 * kTileK;
  uint32_t my_phase = (epi_acc_phases >> my_acc) & 1u;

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

  if (p.out_bf16 != 0u && p.has_tops == 0u) {
    // Ultra-fast Blackwell BF16x2 epilogue:
    // - Pre-packed bf16x2 weights loaded in 4 LDS.128/token (zero F2FP, zero inner-loop LDS),
    // - Double-buffered LDTM.x16 (32 regs total, zero LDTM stalls),
    // - Early 128-thread acc_empty arrive + volatile zero_u32 dependency locking kTailBf16 full tokens
    //   of HFMA2 + STG strictly after SYNCS.ARRIVE (hides 100% of MMA latency),
    // - Sequential cur_out += out_stride pointer walk (zero inner-loop multiplies, zero pointer arrays).
    const uint4* sw_bf16_base = reinterpret_cast<const uint4*>(&smem.sW[qs * kN]) + tok_lo * 4u;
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

    uint16_t* out_bf16_ptr =
        static_cast<uint16_t*>(p.out) + int64_t(row0) * out_stride + int64_t(tile_k_base + lt);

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
        __syncwarp();
        if (elect_one()) {
          mbar_arrive_addr(sc_empty_base + st * 8u);
        }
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
        // Fully overlapped LDTM.x32 with 4 full tokens strictly after SYNCS.ARRIVE (hides 100% of MMA):
        // head [0..kHead) reduced while loading next, mid [kHead..kTokCount-2] converted to bf16x2[16]
        // (with last mid conversion overlapping the final LDTM.x32 -> zero unhidden LDTM stall!).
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
          // kTokCount == 6 (kHead == 2)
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
        // Double-buffered LDTM.x32 with 2 full tokens strictly after SYNCS.ARRIVE.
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
        // Single-buffered LDTM.x32 (3-WG 152-reg Q=4/8 & FP8 Q=7/8) with last token strictly after SYNCS.ARRIVE.
        float d[32];
        const nv_bfloat162 zero_init = __floats2bfloat162_rn(0.0f, 0.0f);
        auto reduce_one_bf16_flex = [&](uint32_t ti, const float (&dv)[32], nv_bfloat162 z0) -> uint16_t {
          if constexpr (kRegBf16Tokens == kTokCount) {
            return pack_bf16(reduce_32_heads_relu_reg_bf16(dv, w_bf16[ti], z0));
          } else if constexpr (kRegBf16Tokens > 0u) {
            if (ti < kRegBf16Tokens) {
              return pack_bf16(reduce_32_heads_relu_reg_bf16(dv, w_bf16[ti], z0));
            }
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
            bits[ti] = reduce_one_bf16_flex(ti, d, z0);
          } else {
            bits[ti] = reduce_one_bf16_flex(ti, d, zero_init);
          }
        }
      }

      if (tile_k_base + kTileK <= u_min_end) {
        uint16_t* cur_out = out_bf16_ptr;
#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
          *cur_out = bits[ti];
          cur_out += out_stride;
        }
      } else {
        const uint32_t key = tile_k_base + lt;
        const bool in_bounds = (key < p.max_logits_len);
        uint16_t* cur_out = out_bf16_ptr;
#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
          if ((static_cast<int32_t>(key) < smem.sEnd[qs * 8u + tok_lo + ti]) && in_bounds) {
            *cur_out = bits[ti];
          } else if (in_bounds && p.clean_logits != 0u) {
            *cur_out = 0xFF80u;
          }
          cur_out += out_stride;
        }
      }

      tile_k_base += kStepK;
      out_bf16_ptr += kStepK;
      if constexpr (!kIsFp4) {
        st += kStep;
        if (st >= kStages) st -= kStages;
      }
    }
  } else {
    // High-precision FP32 epilogue (and out_tops):
    // - Register-resident half-weights for up to kRegF32Tokens,
    // - Double-buffered LDTM.x16 for head tokens + early 128-thread acc_empty arrive
    //   locked by volatile zero_u32 dependency,
    // - Single branchless full-tile store block with sequential cur_out += out_stride walk.
    float4 w_reg[(kRegF32Tokens > 0u) ? kRegF32Tokens : 1u][(kRegF32Tokens > 0u) ? 8u : 1u];
    if constexpr (kRegF32Tokens > 0u) {
#pragma unroll
      for (uint32_t ti = 0u; ti < kRegF32Tokens; ++ti) {
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
          w_reg[ti][g] = *reinterpret_cast<const float4*>(sw_base + ti * kFastHeads + g * 4u);
        }
      }
    }

    float* out_f32_ptr =
        static_cast<float*>(p.out) + int64_t(row0) * out_stride + int64_t(tile_k_base + lt);
    uint16_t* out_bf16_ptr =
        static_cast<uint16_t*>(p.out) + int64_t(row0) * out_stride + int64_t(tile_k_base + lt);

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
        __syncwarp();
        if (elect_one()) {
          mbar_arrive_addr(sc_empty_base + st * 8u);
        }
        kscale = decode_fp8_k_scale(raw_sc, p.mx_scale);
      }

      float scores[kTokCount];
      auto reduce_one_f32 = [&](uint32_t ti, const float (&dv)[32], float z0) -> float {
        if constexpr (kRegF32Tokens == kTokCount) {
          return reduce_32_heads_relu_reg_f32(dv, w_reg[ti], z0);
        } else if constexpr (kRegF32Tokens > 0u) {
          if (ti < kRegF32Tokens) {
            return reduce_32_heads_relu_reg_f32(dv, w_reg[ti], z0);
          }
          return reduce_32_heads_relu_smem_f32(dv, sw_base + ti * kFastHeads, z0);
        } else {
          return reduce_32_heads_relu_smem_f32(dv, sw_base + ti * kFastHeads, z0);
        }
      };

      if constexpr (kTokCount == 1u) {
        float d[32];
        tc_ld_32x32b_x32(dp_base, d);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const float z0 = __uint_as_float(ld_shared_volatile_u32(zero_addr));
        scores[0] = reduce_one_f32(0u, d, z0);
      } else if constexpr (kTokCount == 2u) {
        float d0[32], d1[32];
        tc_ld_32x32b_x32(dp_base, d0);
        tc_ld_32x32b_x32(dp_base + kFastHeads, d1);
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const float z0 = __uint_as_float(ld_shared_volatile_u32(zero_addr));
        scores[0] = reduce_one_f32(0u, d0, z0);
        scores[1] = reduce_one_f32(1u, d1, z0);
      } else if constexpr (kF32DoubleBuf) {
        // Fully overlapped double-buffered LDTM.x32 across tokens [0..kTokCount-1),
        // freeing d0/d1 before SYNCS.ARRIVE + 1 full FP32 token + all STGs strictly after SYNCS.ARRIVE!
        float d0[32], d1[32];
        tc_ld_32x32b_x32(dp_base, d0);
        tc_wait_ld();
#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount - 1u; ++ti) {
          if ((ti & 1u) == 0u) {
            tc_ld_32x32b_x32(dp_base + (ti + 1u) * kFastHeads, d1);
            scores[ti] = reduce_one_f32(ti, d0, 0.0f);
          } else {
            tc_ld_32x32b_x32(dp_base + (ti + 1u) * kFastHeads, d0);
            scores[ti] = reduce_one_f32(ti, d1, 0.0f);
          }
          tc_wait_ld();
        }
        tc_fence_before();
        mbar_arrive_addr(cur_empty_addr);
        const float z0 = __uint_as_float(ld_shared_volatile_u32(zero_addr));
        if constexpr (((kTokCount - 1u) & 1u) == 0u) {
          scores[kTokCount - 1u] = reduce_one_f32(kTokCount - 1u, d0, z0);
        } else {
          scores[kTokCount - 1u] = reduce_one_f32(kTokCount - 1u, d1, z0);
        }
      } else {
        // Single-buffered LDTM.x32 (3-WG 152-reg Q=4/8 & FP8 Q=8) with last token strictly after SYNCS.ARRIVE.
        float d[32];
#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
          tc_ld_32x32b_x32(dp_base + ti * kFastHeads, d);
          tc_wait_ld();
          if (ti + 1u == kTokCount) {
            tc_fence_before();
            mbar_arrive_addr(cur_empty_addr);
            const float z0 = __uint_as_float(ld_shared_volatile_u32(zero_addr));
            scores[ti] = reduce_one_f32(ti, d, z0);
          } else {
            scores[ti] = reduce_one_f32(ti, d, 0.0f);
          }
        }
      }

      // Uniform full-tile fast path (>99% of tiles): zero per-token validity branches / BSSY / BSYNC.
      if (tile_k_base + kTileK <= u_min_end) {
        if (p.has_tops == 0u) {
          float* cur_f32 = out_f32_ptr;
#pragma unroll
          for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
            float val = scores[ti];
            if constexpr (!kIsFp4) val *= kscale;
            *cur_f32 = val;
            cur_f32 += out_stride;
          }
        } else {
          const uint32_t v_idx = (tile_k_base + lt) >> 3;
          const bool write_top = ((lt & 7u) == 0u);
          float* cur_f32 = out_f32_ptr;
          uint16_t* cur_bf16 = out_bf16_ptr;
          uint16_t* cur_tops = p.out_tops + int64_t(row0) * tops_stride + v_idx;
#pragma unroll
          for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
            float val = scores[ti];
            if constexpr (!kIsFp4) val *= kscale;
            const uint16_t bits = f32_to_bf16_bits_no_neg0(val);
            if (p.out_bf16 == 0u) {
              *cur_f32 = val;
            } else {
              *cur_bf16 = bits;
            }
            uint32_t top = order16_from_bf16_bits(bits);
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
            if (write_top) {
              *cur_tops = static_cast<uint16_t>(top);
            }
            cur_f32 += out_stride;
            cur_bf16 += out_stride;
            cur_tops += tops_stride;
          }
        }
      } else {
        const uint32_t key = tile_k_base + lt;
        const uint32_t v_idx = key >> 3;
        const bool in_bounds = (key < p.max_logits_len);
        const bool write_top = (p.has_tops != 0u) && ((lt & 7u) == 0u) && (v_idx < p.tops_cols);
        float* cur_f32 = out_f32_ptr;
        uint16_t* cur_bf16 = out_bf16_ptr;
        uint16_t* cur_tops = p.out_tops + int64_t(row0) * tops_stride + v_idx;

#pragma unroll
        for (uint32_t ti = 0u; ti < kTokCount; ++ti) {
          const int32_t end_len = smem.sEnd[qs * 8u + tok_lo + ti];
          const bool valid = (static_cast<int32_t>(key) < end_len) && in_bounds;
          float val = scores[ti];
          if constexpr (!kIsFp4) val *= kscale;

          uint32_t top = 0u;
          if (valid) {
            if (p.out_bf16 != 0u) {
              const uint16_t bits = f32_to_bf16_bits_no_neg0(val);
              *cur_bf16 = bits;
              if (p.has_tops != 0u) top = order16_from_bf16_bits(bits);
            } else {
              *cur_f32 = val;
              if (p.has_tops != 0u) top = order16_from_bf16_bits(f32_to_bf16_bits_no_neg0(val));
            }
          } else if (in_bounds && p.clean_logits != 0u) {
            if (p.out_bf16 != 0u) {
              *cur_bf16 = 0xFF80u;
            } else {
              *cur_f32 = neg_inf_f32;
            }
          }

          if (p.has_tops != 0u) {
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
            top = u32_max(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
            if (write_top) {
              *cur_tops = static_cast<uint16_t>(top);
            }
          }
          cur_f32 += out_stride;
          cur_bf16 += out_stride;
          cur_tops += tops_stride;
        }
      }

      tile_k_base += kStepK;
      out_f32_ptr += kStepK;
      out_bf16_ptr += kStepK;
      if constexpr (!kIsFp4) {
        st += kStep;
        if (st >= kStages) st -= kStages;
      }
    }
  }

  // Advance persistent ring state across all `ntile` tiles in O(1).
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

  if (warp == 0u) {
    if (lane < kStages) {
      mbar_init(&smem.kv_full[lane], kHasDualProd ? 2u : 1u);
      mbar_init(&smem.kv_empty[lane], 1u);
      if constexpr (kHasUtccp) {
        mbar_init(&smem.kv_sf_full[lane], 1u);
      }
      if constexpr (!kIsFp4) {
        mbar_init(&smem.sc_empty[lane], 4u);  // 4 warps in owning epilogue WG
      }
    }
    if (lane < 2u) {
      mbar_init(&smem.q_full[lane], kHasUtccp ? 3u : 2u);
      mbar_init(&smem.q_empty[lane], 1u + kEpiWgs * 4u);  // 1 MMA commit + epilogue warps
      if constexpr (kHasUtccp) {
        mbar_init(&smem.q_sf_full[lane], 1u);
      }
    }
    if (lane < kAccs) {
      mbar_init(&smem.acc_full[lane], 1u);
      mbar_init(&smem.acc_empty[lane], 128u);  // all 128 threads in owning epilogue WG
    }
    if (lane == 0u) {
      smem.zero_u32 = 0u;
    }
    __syncwarp();
    fence_barrier_init();
  }
  if (warp == kProdKvWarp && elect_one()) {
    prefetch_tensormap(&tmap_k);
    if constexpr (!kHasDualProd) {
      prefetch_tensormap(&tmap_q);
    }
  }
  if constexpr (kHasDualProd) {
    if (warp == kProdScWarp && elect_one()) {
      prefetch_tensormap(&tmap_q);
    }
  }
  if (warp == kMmaWarp) {
    __syncwarp();
    tmem_alloc(&smem.tmem_base, kTmemCols);
    tmem_relinquish();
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

  if (warp >= kSpecWarp0) {
    if constexpr (kUseRegReconfig) {
      warpgroup_reg_dealloc<56u>();
    }

    uint32_t mma_acc_phases = 0u;

    for (uint32_t req_base = 0u; req_base < p.B; req_base += kMaxChunkReqs) {
      const uint32_t chunk_B = ((p.B - req_base) < kMaxChunkReqs) ? (p.B - req_base) : kMaxChunkReqs;
      const bool use_reg_sched = (chunk_B <= 32u) && (p.clean_logits == 0u);
      uint32_t s_beg_lane = 0u;
      uint32_t s_end_lane = 0u;
      uint32_t total_tiles = 0u;

      if (use_reg_sched) {
        if (warp == kProdKvWarp || warp == kMmaWarp || (kHasDualProd && (warp == kProdScWarp || warp == kUtccpWarp))) {
          uint32_t tiles = 0u;
          uint32_t bypass = 0u;
          if (lane < chunk_B) {
            get_request_chunk_tiles(p, req_base + lane, tiles, bypass);
          }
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
        if (p.max_num_blocks > 0u) {
          const uint32_t col = page_base + lane;
          if (col < p.max_num_blocks) {
            const int32_t raw_p = __ldg(p.block_table + int64_t(req_abs) * p.bt_row_stride + col);
            return (raw_p >= 0 && raw_p < p.num_blocks) ? raw_p : 0;
          }
        }
        return 0;
      };

      if (warp == kProdKvWarp) {
        if constexpr (kHasDualProd) {
          // Dedicated KV data TMA producer warp: starts fetching KV immediately without Q wait.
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
              if (slot == 15u && (t + 1u) < ntile) {
                cur_pages = next_pages;
              }
              const uint32_t st = kv_stage;
              if (elect_one()) {
                mbar_wait_cta(&smem.kv_empty[st], kv_phase ^ 1u);
                mbar_arrive_expect_tx(&smem.kv_full[st], kTileDataBytes);
                tma_load_3d(&smem.sA[st * kTileDataBytes], &tmap_k, 0, 0, p0, &smem.kv_full[st]);
                tma_load_3d(
                    &smem.sA[st * kTileDataBytes + kPageDataBytes], &tmap_k, 0, 0, p1, &smem.kv_full[st]);
              }
              __syncwarp();
              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
            }
          }
        } else {
          // Unified single producer warp (MXFP4 Q=1..3, FP8 Q=1..8).
          while (g < hi) {
            uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
            fetch_work_item(req_l, k0, ntile);
            const uint32_t req_abs = req_base + req_l;
            const uint32_t page_base = k0 >> 6;

            const uint32_t qs = q_stage;
            mbar_wait_cta(&smem.q_empty[qs], q_phase ^ 1u);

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

            int32_t cur_pages = load_pages_32(req_abs, page_base);
            int32_t next_pages = 0;
            const int32_t my_end = (lane < kQ) ? get_token_valid_len(p, req_abs, p.q_offset + lane) : 0;

            if (lane < kQ) {
              smem.sEnd[qs * 8u + lane] = my_end;
            }
            load_q_weights_to_smem<kQ>(p, &smem.sW[qs * kN], req_abs, lane);

            if constexpr (kIsFp4) {
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                smem.sQsc[qs * 128u + t * kFastHeads + lane] = __ldg(
                    p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                    int64_t(p.q_offset + t) * p.qsc_stride_q + lane);
              }
#pragma unroll
              for (uint32_t t = kQ; t < 4u; ++t) {
                smem.sQsc[qs * 128u + t * kFastHeads + lane] = 0u;
              }
            }
            __syncwarp();
            if (elect_one()) {
              mbar_arrive(&smem.q_full[qs]);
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
        }
      } else if (kHasDualProd && warp == kProdScWarp) {
        if constexpr (kHasDualProd) {
          // Dedicated Q + KV-Scale producer warp: overlaps Q setup & scale bulk loads with KV data TMA.
          while (g < hi) {
            uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
            fetch_work_item(req_l, k0, ntile);
            const uint32_t req_abs = req_base + req_l;
            const uint32_t page_base = k0 >> 6;

            const uint32_t qs = q_stage;
            mbar_wait_cta(&smem.q_empty[qs], q_phase ^ 1u);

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

            const int32_t my_end = (lane < kQ) ? get_token_valid_len(p, req_abs, p.q_offset + lane) : 0;

            if (lane < kQ) {
              smem.sEnd[qs * 8u + lane] = my_end;
            }
            load_q_weights_to_smem<kQ>(p, &smem.sW[qs * kN], req_abs, lane);
            if constexpr (kSplitN) {
#pragma unroll
              for (uint32_t t = 0u; t < kTok0; ++t) {
                smem.sQsc[(qs * 2u) * 128u + t * kFastHeads + lane] = __ldg(
                    p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                    int64_t(p.q_offset + t) * p.qsc_stride_q + lane);
              }
#pragma unroll
              for (uint32_t t = kTok0; t < 4u; ++t) {
                smem.sQsc[(qs * 2u) * 128u + t * kFastHeads + lane] = 0u;
              }
#pragma unroll
              for (uint32_t t = 0u; t < kTok1; ++t) {
                smem.sQsc[(qs * 2u + 1u) * 128u + t * kFastHeads + lane] = __ldg(
                    p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                    int64_t(p.q_offset + kTok0 + t) * p.qsc_stride_q + lane);
              }
#pragma unroll
              for (uint32_t t = kTok1; t < 4u; ++t) {
                smem.sQsc[(qs * 2u + 1u) * 128u + t * kFastHeads + lane] = 0u;
              }
            } else {
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = __ldg(
                    p.q_scales + int64_t(req_abs) * p.qsc_stride_b +
                    int64_t(p.q_offset + t) * p.qsc_stride_q + lane);
              }
#pragma unroll
              for (uint32_t t = kQ; t < kSfbChunks * 4u; ++t) {
                smem.sQsc[qs * kSfbChunks * 128u + t * kFastHeads + lane] = 0u;
              }
            }
            __syncwarp();
            if (elect_one()) {
              mbar_arrive(&smem.q_sf_full[qs]);
              mbar_arrive(&smem.q_full[qs]);
            }

            if (++q_stage == 2u) {
              q_stage = 0u;
              q_phase ^= 1u;
            }

            int32_t cur_pages = load_pages_32(req_abs, page_base);
            int32_t next_pages = 0;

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
              if (elect_one()) {
                mbar_wait_cta(&smem.kv_empty[st], kv_phase ^ 1u);
                mbar_arrive_expect_tx(&smem.kv_sf_full[st], 2u * kPageScaleBytes);
                const uint8_t* sc0 = p.kv_cache + int64_t(p0) * p.block_stride_bytes + kPageDataBytes;
                const uint8_t* sc1 = p.kv_cache + int64_t(p1) * p.block_stride_bytes + kPageDataBytes;
                bulk_load_1d(&smem.sSc[st * kTileK], sc0, kPageScaleBytes, &smem.kv_sf_full[st]);
                bulk_load_1d(&smem.sSc[st * kTileK + kFastPage], sc1, kPageScaleBytes, &smem.kv_sf_full[st]);
              }
              __syncwarp();
              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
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
            if (++q_stage == 2u) {
              q_stage = 0u;
              q_phase ^= 1u;
            }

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
              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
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
                  tmem + acc_idx * kAccCols,
                  a_desc + uint64_t(2u * kb),
                  b_desc + uint64_t(2u * kb),
                  make_mxf4_idesc(n_dim, kb),
                  k_sf,
                  q_sf_addr,
                  kb);
            }
          } else {
            const uint32_t idesc = make_fp8_idesc(n_dim);
#pragma unroll
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
              tc_mma_fp8(
                  tmem + acc_idx * kAccCols,
                  a_desc + uint64_t(2u * kb),
                  b_desc + uint64_t(2u * kb),
                  idesc,
                  kb);
            }
          }
          if (rel_kv) {
            tc_commit(&smem.kv_empty[st]);
          }
          if (rel_q) {
            tc_commit(&smem.q_empty[qs_cur]);
          }
          tc_commit(&smem.acc_full[acc_idx]);
        };

        while (g < hi) {
          uint32_t req_l = 0u, k0 = 0u, ntile = 0u;
          fetch_work_item(req_l, k0, ntile);

          const uint32_t qs = q_stage;
          const uint32_t q_ph = q_phase;
          if (++q_stage == 2u) {
            q_stage = 0u;
            q_phase ^= 1u;
          }

          [[maybe_unused]] const uint32_t q_sf = tmem + kSfbCol + qs * kSfbCols;
          const uint64_t b_desc0 = kIsFp4
              ? make_sw64_desc(b_smem_base + qs * S::kBStageBytes)
              : make_sw128_desc(b_smem_base + qs * S::kBStageBytes);
          [[maybe_unused]] const uint64_t b_desc1 = kIsFp4
              ? make_sw64_desc(b_smem_base + qs * S::kBStageBytes + kTok0 * kFastHeads * kRowBytes)
              : make_sw128_desc(b_smem_base + qs * S::kBStageBytes + kTok0 * kFastHeads * kRowBytes);

          if constexpr (kSplitN) {
            // 3-WG Chunk-Reuse Split-N (MXFP4 Q=5..8): kChunkTiles=9 leaves 11..12 prefetch stages ahead!
            __syncwarp();
            if (elect_one()) {
              mbar_wait_cta(&smem.q_full[qs], q_ph);
              tc_fence_after();
              for (uint32_t base = 0u; base < ntile; base += kChunkTiles) {
                const uint32_t c_tiles = ((ntile - base) < kChunkTiles) ? (ntile - base) : kChunkTiles;
                const bool is_last_chunk = (base + c_tiles == ntile);
                const uint32_t chunk_st0 = kv_stage;
                const uint32_t chunk_ph0 = kv_phase;

                // Pass 0: Half 0 [0..kTok0) — waits kv_full (KV TMA + UTCCP); keeps stages resident.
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
                  if (++st == kStages) {
                    st = 0u;
                    ph ^= 1u;
                  }
                }
                const uint32_t next_st = st;
                const uint32_t next_ph = ph;

                // Pass 1: Half 1 [kTok0..kQ) — zero KV waits (reuses SMEM + TMEM scales); releases kv_empty.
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
            // Non-split Dual-Prod + UTCCP (MXFP4 Q=4, 5, 6): 1 MMA/tile, zero scale transpose on MMA warp!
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
                if (++kv_stage == kStages) {
                  kv_stage = 0u;
                  kv_phase ^= 1u;
                }
              }
            }
            __syncwarp();
          } else {
            mbar_wait_cta(&smem.q_full[qs], q_ph);
            __syncwarp();
            tc_fence_after();

            // Inline Q scale transpose + tc_cp for 2-CTA MXFP4 Q=1..3 (no dedicated UTCCP warp).
            if constexpr (kIsFp4) {
              transpose_scales_128(&smem.sQsc[qs * 128u], lane);
              fence_proxy_async_shared();
              __syncwarp();
              if (elect_one()) {
                tc_cp_32x128b_warpx4(q_sf, make_scale_desc(qsc_smem_base + qs * 512u));
              }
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
              if (elect_one()) {
                issue_mma_one(a, st, qs, b_desc0, q_sf, kN, true, (t + 1u == ntile));
              }
              mma_acc_phases ^= (1u << a);
              if (++acc_turn == kAccs) acc_turn = 0u;
              if (++kv_stage == kStages) {
                kv_stage = 0u;
                kv_phase ^= 1u;
              }
            }
          }
        }
      }

      if (req_base + kMaxChunkReqs < p.B) {
        bar_sync(0u, kNumThreads);
      }
    }

    tc_fence_before();
    bar_sync(0u, kNumThreads);
    if (warp == kMmaWarp) {
      tc_fence_after();
      tmem_dealloc(tmem, kTmemCols);
      if (elect_one()) pdl_trigger_secondary();
    }
    return;
  } else {
    // Epilogue Math Warpgroups.
    if constexpr (kUseRegReconfig) {
      warpgroup_reg_alloc<fast_math_regs<kQ>()>();
    }

    const uint32_t wg = warp >> 2;
    const uint32_t warp_in_wg = warp & 3u;
    const uint32_t lt = (warp_in_wg << 5) | lane;
    const uint32_t my_acc = wg;
    uint32_t epi_acc_phases = 0u;

    for (uint32_t req_base = 0u; req_base < p.B; req_base += kMaxChunkReqs) {
      const uint32_t chunk_B = ((p.B - req_base) < kMaxChunkReqs) ? (p.B - req_base) : kMaxChunkReqs;
      const bool use_reg_sched = (chunk_B <= 32u) && (p.clean_logits == 0u);
      uint32_t s_beg_lane = 0u;
      uint32_t s_end_lane = 0u;
      uint32_t total_tiles = 0u;

      if (use_reg_sched) {
        uint32_t tiles = 0u;
        uint32_t bypass = 0u;
        if (lane < chunk_B) {
          get_request_chunk_tiles(p, req_base + lane, tiles, bypass);
        }
        s_end_lane = warp_inclusive_sum_u32(tiles, lane);
        s_beg_lane = s_end_lane - tiles;
        total_tiles = __shfl_sync(0xFFFFFFFFu, s_end_lane, static_cast<int>(chunk_B - 1u));
      } else if (chunk_B <= 32u) {
        if (warp == 0u) {
          uint32_t tiles = 0u;
          uint32_t bypass = 0u;
          uint32_t c_chunks = 0u;
          if (lane < chunk_B) {
            get_request_chunk_tiles(p, req_base + lane, tiles, bypass);
            if (bypass == 0u) {
              const uint32_t col0 = tiles * kTileK;
              if (col0 < p.max_logits_len) {
                c_chunks = (p.max_logits_len - col0 + 127u) >> 7;
              }
            }
          }
          const uint32_t val = warp_inclusive_sum_u32(tiles, lane);
          const uint32_t cval = warp_inclusive_sum_u32(c_chunks, lane);
          if (lane < chunk_B) {
            smem.sStart[lane + 1u] = static_cast<int32_t>(val);
            smem.sCleanStart[lane + 1u] = static_cast<int32_t>(cval);
          }
          if (lane == 0u) {
            smem.sStart[0] = 0;
            smem.sCleanStart[0] = 0;
          }
        }
        bar_sync(0u, kNumThreads);
        total_tiles = static_cast<uint32_t>(smem.sStart[chunk_B]);
      } else {
        for (uint32_t r = tid; r < chunk_B; r += kMathThreads) {
          uint32_t tiles = 0u;
          uint32_t bypass = 0u;
          get_request_chunk_tiles(p, req_base + r, tiles, bypass);
          smem.sStart[r + 1u] = static_cast<int32_t>(tiles);
          if (p.clean_logits != 0u) {
            uint32_t c_chunks = 0u;
            if (bypass == 0u) {
              const uint32_t col0 = tiles * kTileK;
              if (col0 < p.max_logits_len) {
                c_chunks = (p.max_logits_len - col0 + 127u) >> 7;
              }
            }
            smem.sCleanStart[r + 1u] = static_cast<int32_t>(c_chunks);
          }
        }
        bar_sync(1u, kMathThreads);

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
        if (++q_stage == 2u) {
          q_stage = 0u;
          q_phase ^= 1u;
        }

        if constexpr (!kSplitN) {
          fast_epilogue_pass<kQ, kQ>(
              smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, 0u, k0, ntile, qs,
              kv_stage, acc_turn, epi_acc_phases);
        } else {
          for (uint32_t base = 0u; base < ntile; base += kChunkTiles) {
            const uint32_t c_tiles = ((ntile - base) < kChunkTiles) ? (ntile - base) : kChunkTiles;
            const uint32_t chunk_k0 = k0 + base * kTileK;
            if constexpr (kTok0 == kTok1) {
              for (uint32_t half = 0u; half < 2u; ++half) {
                fast_epilogue_pass<kQ, kTok0>(
                    smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, half * kTok0,
                    chunk_k0, c_tiles, qs, kv_stage, acc_turn, epi_acc_phases);
              }
            } else {
              fast_epilogue_pass<kQ, kTok0>(
                  smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, 0u,
                  chunk_k0, c_tiles, qs, kv_stage, acc_turn, epi_acc_phases);
              fast_epilogue_pass<kQ, kTok1>(
                  smem, p, tmem, my_acc, warp_in_wg, lt, req_base + req_l, kTok0,
                  chunk_k0, c_tiles, qs, kv_stage, acc_turn, epi_acc_phases);
            }
          }
        }

        __syncwarp();
        if (elect_one()) {
          mbar_arrive(&smem.q_empty[qs]);
        }
      }

      // 3. Load-balanced tail clean for [scored_tiles * 128, max_logits_len) (zero cost when empty).
      if (p.clean_logits != 0u && smem.sCleanStart[chunk_B] > 0) {
        bar_sync(1u, kMathThreads);
        clean_tail_chunk(
            p, smem.sStart, smem.sCleanStart, req_base, chunk_B, tid, kMathThreads, bid, num_ctas);
      }

      if (req_base + kMaxChunkReqs < p.B) {
        bar_sync(0u, kNumThreads);
      }
    }

    tc_fence_before();
    bar_sync(0u, kNumThreads);
    return;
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
          score += reduce_32_heads_relu_smem_f32(d, smem.sW);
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
      clean_tail_chunk(p, smem.sStart, smem.sCleanStart, req_base, chunk_B, tid, kGenThreads, bid, num_ctas);
    }

    if (req_base + kMaxChunkReqs < p.B) {
      __syncthreads();
    }
  }

  tc_fence_before();
  __syncthreads();
  if (warp == 0u) {
    tc_fence_after();
    tmem_dealloc(tmem, kGenTmemCols);
    if (elect_one()) pdl_trigger_secondary();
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
  struct Cache {
    const void* ptr = nullptr;
    uint64_t nb = 0;
    uint64_t stride = 0;
    CUtensorMap tmap{};
  };
  thread_local Cache c{};
  if (c.ptr == kv_ptr && c.nb == num_blocks && c.stride == block_stride_bytes) {
    return c.tmap;
  }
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
  c = {kv_ptr, num_blocks, block_stride_bytes, tmap};
  return tmap;
}

inline CUtensorMap make_tma_q_4d(
    const void* q_ptr, uint64_t Q_total, uint64_t B, uint64_t q_stride_q, uint64_t q_stride_b) {
  struct Cache {
    const void* ptr = nullptr;
    uint64_t Q = 0;
    uint64_t B = 0;
    uint64_t sq = 0;
    uint64_t sb = 0;
    CUtensorMap tmap{};
  };
  thread_local Cache c{};
  if (c.ptr == q_ptr && c.Q == Q_total && c.B == B && c.sq == q_stride_q && c.sb == q_stride_b) {
    return c.tmap;
  }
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
  c = {q_ptr, Q_total, B, q_stride_q, q_stride_b, tmap};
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
