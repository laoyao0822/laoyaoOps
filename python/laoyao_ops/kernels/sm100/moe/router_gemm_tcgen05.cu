// Blackwell SM100/SM103 Offline-Compiled CUDA AOT MoE Router GEMM (`router_gemm_tcgen05`):
//   Computes FP32-accumulated router logits:
//     out[m, n] = sum_{k=0}^{K-1} float(x[m, k]) * float(w[n, k])
//   for x: [M, K] BF16, out: [M, N] FP32, across three modes in ONE standalone AOT module:
//     - mode 0 (bf16)   : w [N, K] BF16
//     - mode 1 (bf16x2) : w [2*N, K] BF16 [w_hi; w_lo] fused into separate TMEM cols (zero 2N buf)
//     - mode 2 (fp32)   : w [N, K] FP32 exact 24-bit 3xBF16 on-the-fly TMEM decomposition
//                         (2 prep warpgroups, tcgen05.st.x8, chunked acc_main + acc_res)
//
// Kernel Families (Pure Physics Roofline Selector — ZERO shape whitelists):
//   - Family A  : 1-CTA W-as-M 128_W x BN_X FP32 exact 3xBF16 TS (pre-PDL W TMA + prep overlap)
//   - Family B1 : 1-CTA W-as-M 64_W x {16,32,64}_X BF16 / BF16x2 SS (small N <= 64)
//   - Family B2 : 2-CTA cta_group::2 W-as-M 128_W (64/CTA) x {32,64,96,128,160}_X BF16 / BF16x2 SS
//                 (100% full 128-row TC datapath, halves X TMA, all 128 epilogue threads coalesced!)
//   - Family B3 : 2-CTA cta_group::2 X-as-M 256_M (128/CTA) x {64,96,128,192,256}_W BF16 / BF16x2 SS
//   - All-SM vectorized 4x-unrolled PDL Split-K reduction when split_k > 1 (split_k up to 56).
//
// Zero L2::evict_first, zero spills, zero libtorch, zero cutlass runtime, TVM-FFI stream lookup,
// 100% deterministic & CUDA Graph safe.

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
constexpr uint32_t kBK = 64u;       // 64 BF16 = 128B SW128; 2 x 32 FP32 = 2 x 128B SW128
constexpr uint32_t kBK_F32 = 32u;   // 32 FP32 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kMaxSplitK = 56u;
constexpr uint32_t kFp32ChunkTiles = 12u;  // Bounds tcgen05 RZ drift to rel_l2 < 1.7e-6 for any K

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices][2];  // up to 128 kernels

struct RouterGemmParams {
  float* out;
  float* partials;  // [split_k, M, N] FP32 contiguous when split_k > 1
  int64_t out_row_stride;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t split_k;
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (PDL, TMA 1CTA/2CTA, mbarrier, tcgen05)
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
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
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

__device__ __forceinline__ void bar_sync_epilogue() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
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

// K-major 128B swizzle SMEM descriptor (SBO = 1024B = 64 * 16B, LBO = 1, ver = 1, swizzle = 2).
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

__device__ __forceinline__ void tc_ld_32x32b_x32_nowait(uint32_t taddr, float (&r)[32]) {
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

__device__ __forceinline__ void tc_ld_32x32b_x8(uint32_t taddr, float (&r)[8]) {
  tc_ld_32x32b_x8_nowait(taddr, r);
  tc_wait_ld();
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float (&r)[16]) {
  tc_ld_32x32b_x16_nowait(taddr, r);
  tc_wait_ld();
}

// Lossless 24-bit IEEE FP32 -> 3 x BF16x2 decomposition using packed sub.rn.f32x2.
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
// Direct Coalesced W-as-M & SMEM-Transposed X-as-M Epilogue Helpers
// ---------------------------------------------------------------------------

template <uint32_t kBM_W, uint32_t kBN_X, bool kHasRes, bool kSplitK>
__device__ __forceinline__ void emit_w_as_m_1cta_epilogue(
    uint32_t tmem_base,
    uint32_t m_base,
    uint32_t n_base,
    uint32_t sk,
    uint32_t num_tiles,
    const RouterGemmParams& p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);

  const bool valid_w = (kBM_W == 128u) ? true : (lane < 16u);
  const uint32_t w_local = (kBM_W == 128u) ? tid : ((wid << 4) | (lane & 15u));
  const uint32_t n_idx = n_base + w_local;
  const uint64_t sk_off = kSplitK ? (uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N)) : 0ull;

  if constexpr (kBN_X == 8u) {
    float r0[8];
    if (num_tiles > 0u) {
      tc_ld_32x32b_x8_nowait(tmem_row_base, r0);
      if constexpr (kHasRes) {
        float r1[8];
        tc_ld_32x32b_x8_nowait(tmem_row_base + kBN_X, r1);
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
    if (valid_w && n_idx < p.N) {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t m_idx = m_base + i;
        if (m_idx < p.M) {
          if constexpr (kSplitK) {
            p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = r0[i];
          } else {
            p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = r0[i];
          }
        }
      }
    }
  } else if constexpr (kBN_X == 32u) {
    float r0[32];
    if (num_tiles > 0u) {
      tc_ld_32x32b_x32_nowait(tmem_row_base, r0);
      if constexpr (kHasRes) {
        float r1[32];
        tc_ld_32x32b_x32_nowait(tmem_row_base + 32u, r1);
        tc_wait_ld();
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) r0[i] += r1[i];
      } else {
        tc_wait_ld();
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 32u; ++i) r0[i] = 0.0f;
    }
    if (valid_w && n_idx < p.N) {
#pragma unroll
      for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t m_idx = m_base + i;
        if (m_idx < p.M) {
          if constexpr (kSplitK) {
            p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = r0[i];
          } else {
            p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = r0[i];
          }
        }
      }
    }
  } else {
    constexpr uint32_t kChunks = kBN_X / 16u;
#pragma unroll
    for (uint32_t c = 0u; c < kChunks; ++c) {
      const uint32_t x_off = c * 16u;
      float r0[16];
      if (num_tiles > 0u) {
        tc_ld_32x32b_x16_nowait(tmem_row_base + x_off, r0);
        if constexpr (kHasRes) {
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
            if constexpr (kSplitK) {
              p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = r0[i];
            } else {
              p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = r0[i];
            }
          }
        }
      }
    }
  }
  pdl_launch_dependents();
}

// Coalesced 128-row x 64-col FP32 epilogue for X-as-M row-major TMEM (`tid -> M-row`).
template <bool kSplitK>
__device__ __forceinline__ void emit_tile64_fp32_coalesced(
    float* __restrict__ s_epi,
    const float (&r0)[32],
    const float (&r1)[32],
    uint32_t m_base,
    uint32_t n_col_base,
    uint32_t sk,
    const RouterGemmParams& p) {
  constexpr uint32_t kRowStride = 68u;
  const uint32_t tid = threadIdx.x;
  float* my_row = s_epi + tid * kRowStride;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    *reinterpret_cast<float4*>(my_row + g * 4u) =
        make_float4(r0[g * 4u], r0[g * 4u + 1u], r0[g * 4u + 2u], r0[g * 4u + 3u]);
    *reinterpret_cast<float4*>(my_row + 32u + g * 4u) =
        make_float4(r1[g * 4u], r1[g * 4u + 1u], r1[g * 4u + 2u], r1[g * 4u + 3u]);
  }
  bar_sync_epilogue();

  const uint32_t row_w = tid >> 4;
  const uint32_t col4 = (tid & 15u) * 4u;
  if constexpr (kSplitK) {
    const bool vec_ok = (n_col_base + 64u <= p.N) && ((p.N & 3u) == 0u) && ((n_col_base & 3u) == 0u);
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 8u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.partials +
              (uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) + n_col_base + col4;
          *reinterpret_cast<float4*>(dst) =
              *reinterpret_cast<const float4*>(s_epi + row * kRowStride + col4);
        }
      }
    } else {
      const uint32_t col = tid & 63u;
      const uint32_t rw = tid >> 6;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 2u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            p.partials[(uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) +
                       n_col_base + col] = s_epi[row * kRowStride + col];
          }
        }
      }
    }
  } else {
    const bool vec_ok = (n_col_base + 64u <= p.N) &&
        ((reinterpret_cast<uintptr_t>(p.out + n_col_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 3) == 0));
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 8u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.out + int64_t(mg) * p.out_row_stride + n_col_base + col4;
          *reinterpret_cast<float4*>(dst) =
              *reinterpret_cast<const float4*>(s_epi + row * kRowStride + col4);
        }
      }
    } else {
      const uint32_t col = tid & 63u;
      const uint32_t rw = tid >> 6;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 2u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            p.out[int64_t(mg) * p.out_row_stride + n_col_base + col] =
                s_epi[row * kRowStride + col];
          }
        }
      }
    }
  }
  bar_sync_epilogue();
}

template <bool kSplitK>
__device__ __forceinline__ void emit_tile32_fp32_coalesced(
    float* __restrict__ s_epi,
    const float (&r)[32],
    uint32_t m_base,
    uint32_t n_col_base,
    uint32_t sk,
    const RouterGemmParams& p) {
  constexpr uint32_t kRowStride = 36u;
  const uint32_t tid = threadIdx.x;
  float* my_row = s_epi + tid * kRowStride;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    *reinterpret_cast<float4*>(my_row + g * 4u) =
        make_float4(r[g * 4u], r[g * 4u + 1u], r[g * 4u + 2u], r[g * 4u + 3u]);
  }
  bar_sync_epilogue();

  const uint32_t row_w = tid >> 3;
  const uint32_t col4 = (tid & 7u) * 4u;
  if constexpr (kSplitK) {
    const bool vec_ok = (n_col_base + 32u <= p.N) && ((p.N & 3u) == 0u) && ((n_col_base & 3u) == 0u);
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 16u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.partials +
              (uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) + n_col_base + col4;
          *reinterpret_cast<float4*>(dst) =
              *reinterpret_cast<const float4*>(s_epi + row * kRowStride + col4);
        }
      }
    } else {
      const uint32_t col = tid & 31u;
      const uint32_t rw = tid >> 5;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 4u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            p.partials[(uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) +
                       n_col_base + col] = s_epi[row * kRowStride + col];
          }
        }
      }
    }
  } else {
    const bool vec_ok = (n_col_base + 32u <= p.N) &&
        ((reinterpret_cast<uintptr_t>(p.out + n_col_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 3) == 0));
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 16u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.out + int64_t(mg) * p.out_row_stride + n_col_base + col4;
          *reinterpret_cast<float4*>(dst) =
              *reinterpret_cast<const float4*>(s_epi + row * kRowStride + col4);
        }
      }
    } else {
      const uint32_t col = tid & 31u;
      const uint32_t rw = tid >> 5;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 4u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            p.out[int64_t(mg) * p.out_row_stride + n_col_base + col] =
                s_epi[row * kRowStride + col];
          }
        }
      }
    }
  }
  bar_sync_epilogue();
}

template <uint32_t kTerms, uint32_t kBN_W, bool kSplitK>
__device__ __forceinline__ void emit_x_as_m_epilogue(
    float* __restrict__ s_epi,
    uint32_t tmem_base,
    uint32_t m_base,
    uint32_t n_base,
    uint32_t sk,
    uint32_t num_tiles,
    const RouterGemmParams& p) {
  if constexpr (!kSplitK) pdl_launch_dependents();
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);

#pragma unroll
  for (uint32_t c = 0u; c < kBN_W / 64u; ++c) {
    float r0[32], r1[32];
    if (num_tiles > 0u) {
      tc_ld_32x32b_x32_nowait(tmem_row_base + c * 64u, r0);
      tc_ld_32x32b_x32_nowait(tmem_row_base + c * 64u + 32u, r1);
      if constexpr (kTerms == 2u) {
        float q0[32], q1[32];
        tc_ld_32x32b_x32_nowait(tmem_row_base + kBN_W + c * 64u, q0);
        tc_ld_32x32b_x32_nowait(tmem_row_base + kBN_W + c * 64u + 32u, q1);
        tc_wait_ld();
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) { r0[i] += q0[i]; r1[i] += q1[i]; }
      } else {
        tc_wait_ld();
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 32u; ++i) { r0[i] = 0.0f; r1[i] = 0.0f; }
    }
    emit_tile64_fp32_coalesced<kSplitK>(s_epi, r0, r1, m_base, n_base + c * 64u, sk, p);
  }

  if constexpr ((kBN_W % 64u) == 32u) {
    constexpr uint32_t kRem = (kBN_W / 64u) * 64u;
    float r[32];
    if (num_tiles > 0u) {
      tc_ld_32x32b_x32_nowait(tmem_row_base + kRem, r);
      if constexpr (kTerms == 2u) {
        float q[32];
        tc_ld_32x32b_x32_nowait(tmem_row_base + kBN_W + kRem, q);
        tc_wait_ld();
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) r[i] += q[i];
      } else {
        tc_wait_ld();
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 32u; ++i) r[i] = 0.0f;
    }
    emit_tile32_fp32_coalesced<kSplitK>(s_epi, r, m_base, n_base + kRem, sk, p);
  }

  if constexpr (kSplitK) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel Family A: Pure FP32 Exact 3xBF16 (`tcgen05.mma` TS mode, BM_W=128)
//   - Pre-PDL Tile-0 W TMA prefetch + decoupled FP32->3xBF16 prep overlap!
//   - 448 threads + ZERO setmaxnreg for BN_X <= 64 (zero stall on short-K Split-K!)
//   - 512 threads + setmaxnreg<240> for BN_X >= 80 (zero spills on large master[])
// ---------------------------------------------------------------------------

template <uint32_t kBN_X, bool kSplitK>
__host__ __device__ constexpr uint32_t fp32_w_stages() {
  if constexpr (kBN_X <= 64u) return (kSplitK && kBN_X <= 32u) ? 3u : 4u;
  else if constexpr (kBN_X <= 112u) return 3u;
  else return 2u;
}

template <uint32_t kBN_X, bool kSplitK>
__host__ __device__ constexpr uint32_t fp32_tma_stages() {
  if constexpr (kBN_X <= 32u) return kSplitK ? 4u : 6u;
  else if constexpr (kBN_X <= 64u) return 5u;
  else return 4u;
}

template <uint32_t kBN_X, bool kSplitK>
__host__ __device__ constexpr size_t smem_fp32_bf16x3() {
  constexpr uint32_t kTmaStages = fp32_tma_stages<kBN_X, kSplitK>();
  constexpr size_t kStageBytes = (128u * kBK * 4u) + (kBN_X * kBK * 2u);
  constexpr size_t kPipe = size_t(kTmaStages) * kStageBytes;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_X>
__host__ __device__ constexpr bool fp32_use_reg_realloc() {
  return kBN_X >= 80u;
}

template <uint32_t kBN_X, bool kSplitK>
__global__ __launch_bounds__(fp32_use_reg_realloc<kBN_X>() ? 512 : 448, 1)
void router_fp32_bf16x3_1cta_kernel(
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmParams p) {
  constexpr uint32_t kBM_W = 128u;
  constexpr uint32_t kTmaStages = fp32_tma_stages<kBN_X, kSplitK>();
  constexpr uint32_t kWStages = fp32_w_stages<kBN_X, kSplitK>();
  constexpr bool kRegRealloc = fp32_use_reg_realloc<kBN_X>();
  constexpr uint32_t kPrepWarps = 8u;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kBM_W >> 4) << 24);
  constexpr uint32_t kWHalfBytes = kBM_W * kBK_F32 * 4u;  // 16384 B
  constexpr uint32_t kWBytes = 2u * kWHalfBytes;          // 32768 B
  constexpr uint32_t kXBytes = kBN_X * kBK * 2u;
  constexpr uint32_t kStageStride = kWBytes + kXBytes;
  constexpr uint32_t kWTmemBase = 2u * kBN_X;
  constexpr uint32_t kWTmemStageCols = 96u;  // 3 terms x 32 u32 cols

  extern __shared__ uint8_t smem_raw[];
  uint64_t* sw_full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* sw_empty_mbar = sw_full_mbar + kTmaStages;
  uint64_t* sx_full_mbar = sw_empty_mbar + kTmaStages;
  uint64_t* sx_empty_mbar = sx_full_mbar + kTmaStages;
  uint64_t* wt_full_mbar = sx_empty_mbar + kTmaStages;
  uint64_t* wt_empty_mbar = wt_full_mbar + kWStages;
  uint64_t* acc_full_mbar = wt_empty_mbar + kWStages;
  uint64_t* acc_empty_mbar = acc_full_mbar + 1u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(acc_empty_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n_base = blockIdx.x * kBM_W;
  const uint32_t m_base = blockIdx.y * kBN_X;
  const uint32_t sk = kSplitK ? blockIdx.z : 0u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  uint32_t tile_begin = 0u;
  uint32_t tile_end = total_k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = total_k_tiles / p.split_k;
    const uint32_t rem_k = total_k_tiles % p.split_k;
    tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
    tile_end = tile_begin + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_tiles = tile_end - tile_begin;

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
    }
    __syncwarp();
    if (lane == 0u) fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid >= 12u) {
    if constexpr (kRegRealloc) warpgroup_reg_dealloc<32u>();
    if (wid == 13u) {
      if (elect_one()) {
        uint32_t s = 0u;
        uint32_t empty_p = 1u;
        // Pre-PDL Tile-0 W TMA prefetch: overlaps FP32 W load + 3xBF16 prep with previous kernel!
        if (num_tiles > 0u) {
          const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
          mbar_expect_tx_cta(&sw_full_mbar[0], kWBytes);
          tma_1cta(pipe_base, &tma_w, k0, static_cast<int32_t>(n_base), &sw_full_mbar[0]);
          tma_1cta(
              pipe_base + kWHalfBytes, &tma_w, k0 + 32, static_cast<int32_t>(n_base),
              &sw_full_mbar[0]);
          pdl_wait();
          mbar_expect_tx_cta(&sx_full_mbar[0], kXBytes);
          tma_1cta(pipe_base + kWBytes, &tma_x, k0, static_cast<int32_t>(m_base), &sx_full_mbar[0]);
          s = 1u;
        } else {
          pdl_wait();
        }
        for (uint32_t iter = 1u; iter < num_tiles; ++iter) {
          if (iter >= kTmaStages) {
            mbar_wait_cta(&sw_empty_mbar[s], empty_p);
            mbar_wait_cta(&sx_empty_mbar[s], empty_p);
          }
          uint8_t* stage_ptr = pipe_base + s * kStageStride;
          const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
          mbar_expect_tx_cta(&sw_full_mbar[s], kWBytes);
          tma_1cta(stage_ptr, &tma_w, k_coord, static_cast<int32_t>(n_base), &sw_full_mbar[s]);
          tma_1cta(
              stage_ptr + kWHalfBytes, &tma_w, k_coord + 32, static_cast<int32_t>(n_base),
              &sw_full_mbar[s]);
          mbar_expect_tx_cta(&sx_full_mbar[s], kXBytes);
          tma_1cta(stage_ptr + kWBytes, &tma_x, k_coord, static_cast<int32_t>(m_base), &sx_full_mbar[s]);
          if (++s == kTmaStages) { s = 0u; empty_p ^= 1u; }
        }
      }
    } else if (wid == 12u) {
      if (elect_one()) {
        uint32_t tma_s = 0u;
        uint32_t tma_p = 0u;
        uint32_t w_s = 0u;
        uint32_t w_p = 0u;
        uint32_t chunk_tile = 0u;
        uint32_t acc_empty_p = 0u;
        for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
          if (chunk_tile == 0u && iter > 0u) {
            mbar_wait_cta(acc_empty_mbar, acc_empty_p);
            acc_empty_p ^= 1u;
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
          }
        }
        if (chunk_tile != 0u) {
          tc_commit_1cta(acc_full_mbar);
        }
      }
    }
  } else if (wid >= 4u) {
    if constexpr (kRegRealloc) warpgroup_reg_dealloc<96u>();
    const uint32_t half = (wid >= 8u) ? 1u : 0u;
    const uint32_t local_wid = wid & 3u;
    const uint32_t row = local_wid * 32u + lane;
    const uint32_t row_xor = row & 7u;
    const uint32_t tmem_row_off = (local_wid * 32u) << 16;
    const uint32_t half_byte_off = half * kWHalfBytes;
    const uint32_t half_col_off = half * 16u;

    uint32_t tma_s = 0u;
    uint32_t tma_p = 0u;
    uint32_t w_s = 0u;
    uint32_t w_ep = 1u;

    for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
      mbar_wait_cta(&sw_full_mbar[tma_s], tma_p);
      const uint8_t* s_w_half = pipe_base + tma_s * kStageStride + half_byte_off + row * 128u;
      float4 fv[8];
#pragma unroll
      for (uint32_t c = 0u; c < 8u; ++c) {
        fv[c] = *reinterpret_cast<const float4*>(s_w_half + ((c ^ row_xor) * 16u));
      }
      __syncwarp();
      if (lane == 0u) mbar_arrive_cta(&sw_empty_mbar[tma_s]);

      if (iter >= kWStages) {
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

      if (++tma_s == kTmaStages) { tma_s = 0u; tma_p ^= 1u; }
      if (++w_s == kWStages) { w_s = 0u; w_ep ^= 1u; }
    }
  } else {
    if constexpr (kRegRealloc) warpgroup_reg_alloc<240u>();
    const uint32_t num_chunks = div_ceil_u32(num_tiles, kFp32ChunkTiles);
    if (num_chunks <= 1u) {
      if (num_tiles > 0u) {
        mbar_wait_cta(acc_full_mbar, 0u);
        tc_fence_after();
      }
      emit_w_as_m_1cta_epilogue<kBM_W, kBN_X, true, kSplitK>(
          tmem_base, m_base, n_base, sk, num_tiles, p);
    } else {
      const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);
      float master[kBN_X];

      mbar_wait_cta(acc_full_mbar, 0u);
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
        mbar_wait_cta(acc_full_mbar, ch & 1u);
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

      const uint32_t n_idx = n_base + tid;
      const uint64_t sk_off = kSplitK ? (uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N)) : 0ull;
      if constexpr (kBN_X == 8u) {
        float res[8];
        tc_ld_32x32b_x8(tmem_row_base + kBN_X, res);
        if (n_idx < p.N) {
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m_idx = m_base + i;
            if (m_idx < p.M) {
              const float v = master[i] + res[i];
              if constexpr (kSplitK) {
                p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = v;
              } else {
                p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = v;
              }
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
                const float v = master[x_off + i] + res[i];
                if constexpr (kSplitK) {
                  p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = v;
                } else {
                  p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = v;
                }
              }
            }
          }
        }
      }
      pdl_launch_dependents();
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<512u>(tmem_base);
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
// Kernel Family B1: 1-CTA W-as-M `64_W x {16, 32, 64}_X` Pure BF16 & BF16x2
//   Used for small N <= 64 where 1-CTA avoids an idle 2nd cluster CTA.
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__host__ __device__ constexpr uint32_t bf16_1cta_w_stages() {
  constexpr size_t kStageBytes = size_t(kTerms * kBM_W + kBN_X) * size_t(kBK) * 2u;
  constexpr size_t kAvail = 216u * 1024u;
  constexpr uint32_t s = static_cast<uint32_t>(kAvail / kStageBytes);
  return s > 12u ? 12u : (s < 2u ? 2u : s);
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X>
__host__ __device__ constexpr size_t smem_bf16_1cta_w() {
  constexpr uint32_t kStages = bf16_1cta_w_stages<kTerms, kBM_W, kBN_X>();
  constexpr size_t kPipe = size_t(kStages) * size_t(kTerms * kBM_W + kBN_X) * size_t(kBK) * 2u;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X, bool kSplitK>
__global__ __launch_bounds__(192, 1) void router_bf16_1cta_w_kernel(
    const __grid_constant__ CUtensorMap tma_w_hi,
    const __grid_constant__ CUtensorMap tma_w_lo,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmParams p) {
  constexpr uint32_t kStages = bf16_1cta_w_stages<kTerms, kBM_W, kBN_X>();
  constexpr uint32_t kTmemCols = bf16_tmem_cols<kTerms, kBN_X>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kBM_W >> 4) << 24);
  constexpr uint32_t kWBytes = kBM_W * kBK * 2u;
  constexpr uint32_t kXBytes = kBN_X * kBK * 2u;
  constexpr uint32_t kStageStride = kTerms * kWBytes + kXBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t n_base = blockIdx.x * kBM_W;
  const uint32_t m_base = blockIdx.y * kBN_X;
  const uint32_t sk = kSplitK ? blockIdx.z : 0u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  uint32_t tile_begin = 0u;
  uint32_t tile_end = total_k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = total_k_tiles / p.split_k;
    const uint32_t rem_k = total_k_tiles % p.split_k;
    tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
    tile_end = tile_begin + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_tiles = tile_end - tile_begin;

  if (wid == 0u) {
    tmem_alloc_1cta<kTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 1u);
      mbar_init(&empty_mbar[s], 1u);
    }
    mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      uint32_t s = 0u;
      uint32_t empty_p = 1u;
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        mbar_expect_tx_cta(&full_mbar[0], kStageStride);
        tma_1cta(pipe_base, &tma_w_hi, k0, static_cast<int32_t>(n_base), &full_mbar[0]);
        if constexpr (kTerms == 2u) {
          tma_1cta(pipe_base + kWBytes, &tma_w_lo, k0, static_cast<int32_t>(n_base), &full_mbar[0]);
        }
        pdl_wait();
        tma_1cta(pipe_base + kTerms * kWBytes, &tma_x, k0, static_cast<int32_t>(m_base), &full_mbar[0]);
        s = 1u;
      } else {
        pdl_wait();
      }
      for (uint32_t iter = 1u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[s], empty_p);
        uint8_t* st = pipe_base + s * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        mbar_expect_tx_cta(&full_mbar[s], kStageStride);
        tma_1cta(st, &tma_w_hi, k_coord, static_cast<int32_t>(n_base), &full_mbar[s]);
        if constexpr (kTerms == 2u) {
          tma_1cta(st + kWBytes, &tma_w_lo, k_coord, static_cast<int32_t>(n_base), &full_mbar[s]);
        }
        tma_1cta(st + kTerms * kWBytes, &tma_x, k_coord, static_cast<int32_t>(m_base), &full_mbar[s]);
        if (++s == kStages) { s = 0u; empty_p ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t s = 0u;
      uint32_t full_p = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[s], full_p);
        const uint32_t s_whi = to_shared(pipe_base + s * kStageStride);
        const uint32_t s_wlo = s_whi + kWBytes;
        const uint32_t s_x = s_whi + kTerms * kWBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          const uint64_t x_desc = make_sw128_desc(s_x + ks * 32u);
          const uint32_t acc_flag = (iter == 0u && ks == 0u) ? 0u : 1u;
          tc_umma_ss_1cta<kIdesc>(tmem_base, make_sw128_desc(s_whi + ks * 32u), x_desc, acc_flag);
          if constexpr (kTerms == 2u) {
            tc_umma_ss_1cta<kIdesc>(
                tmem_base + kBN_X, make_sw128_desc(s_wlo + ks * 32u), x_desc, acc_flag);
          }
        }
        tc_commit_1cta(&empty_mbar[s]);
        if (++s == kStages) { s = 0u; full_p ^= 1u; }
      }
      if (num_tiles > 0u) tc_commit_1cta(mma_done_mbar);
    }
  } else {
    if (num_tiles > 0u) {
      mbar_wait_cta(mma_done_mbar, 0u);
      tc_fence_after();
    }
    emit_w_as_m_1cta_epilogue<kBM_W, kBN_X, (kTerms == 2u), kSplitK>(
        tmem_base, m_base, n_base, sk, num_tiles, p);
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel Family B2: 2-CTA `cta_group::2` W-as-M `128_W (64/CTA) x {32,64,96,128,160}_X`
//   - Full 128-row Tensor Core array (2x throughput vs 1-CTA 64_W!)
//   - Halves X TMA bandwidth per CTA (`kCtaX = kBN_X / 2` rows per CTA!)
//   - Hardware-verified 2-CTA M=128 TMEM layout:
//       * wid 0 (rows 0..31), wid 1 (rows 32..63) -> cols 0 .. kCtaX - 1
//       * wid 2 (rows 0..31), wid 3 (rows 32..63) -> cols kCtaX .. kBN_X - 1
//       -> ALL 128 epilogue threads 100% active, full-warp 128B coalesced stores, ZERO SMEM transpose!
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBN_X>
__host__ __device__ constexpr uint32_t bf16_2cta_w_stages() {
  constexpr size_t kStageBytes = size_t(kTerms * 64u + (kBN_X / 2u)) * size_t(kBK) * 2u;
  constexpr size_t kAvail = 216u * 1024u;
  constexpr uint32_t s = static_cast<uint32_t>(kAvail / kStageBytes);
  return s > 14u ? 14u : (s < 2u ? 2u : s);
}

template <uint32_t kTerms, uint32_t kBN_X>
__host__ __device__ constexpr size_t smem_bf16_2cta_w() {
  constexpr uint32_t kStages = bf16_2cta_w_stages<kTerms, kBN_X>();
  constexpr size_t kPipe = size_t(kStages) * size_t(kTerms * 64u + (kBN_X / 2u)) * size_t(kBK) * 2u;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kTerms, uint32_t kBN_X, bool kSplitK>
__global__ __launch_bounds__(192, 1) void router_bf16_2cta_w_kernel(
    const __grid_constant__ CUtensorMap tma_w_hi,
    const __grid_constant__ CUtensorMap tma_w_lo,
    const __grid_constant__ CUtensorMap tma_x,
    RouterGemmParams p) {
  static_assert((kBN_X % 32u) == 0u);
  constexpr uint32_t kPairW = 128u;
  constexpr uint32_t kCtaW = 64u;
  constexpr uint32_t kCtaX = kBN_X / 2u;
  constexpr uint32_t kStages = bf16_2cta_w_stages<kTerms, kBN_X>();
  constexpr uint32_t kTmemCols = bf16_tmem_cols<kTerms, kCtaX>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_X >> 3) << 17) | ((kPairW >> 4) << 24);
  constexpr uint32_t kWBytes = kCtaW * kBK * 2u;   // 8192 B
  constexpr uint32_t kXBytes = kCtaX * kBK * 2u;   // 2048..10240 B
  constexpr uint32_t kStageStride = kTerms * kWBytes + kXBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t n_base_cta = blockIdx.x * kCtaW;
  const uint32_t m_base_pair = blockIdx.y * kBN_X;
  const uint32_t sk = kSplitK ? blockIdx.z : 0u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  uint32_t tile_begin = 0u;
  uint32_t tile_end = total_k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = total_k_tiles / p.split_k;
    const uint32_t rem_k = total_k_tiles % p.split_k;
    tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
    tile_end = tile_begin + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_tiles = tile_end - tile_begin;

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
    }
    __syncwarp();
    if (lane == 0u) fence_barrier_init();
  }
  cluster_sync();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      uint32_t s = 0u;
      uint32_t empty_p = 1u;
      const int32_t w_row = static_cast<int32_t>(n_base_cta);
      const int32_t x_row = static_cast<int32_t>(m_base_pair + rank * kCtaX);
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        const uint32_t full0 = mapa_rank0(&full_mbar[0]);
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(pipe_base, &tma_w_hi, k0, w_row, full0);
        if constexpr (kTerms == 2u) {
          tma_2cta(pipe_base + kWBytes, &tma_w_lo, k0, w_row, full0);
        }
        pdl_wait();
        tma_2cta(pipe_base + kTerms * kWBytes, &tma_x, k0, x_row, full0);
        s = 1u;
      } else {
        pdl_wait();
      }
      for (uint32_t iter = 1u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[s], empty_p);
        uint8_t* st = pipe_base + s * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        const uint32_t full0 = mapa_rank0(&full_mbar[s]);
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(st, &tma_w_hi, k_coord, w_row, full0);
        if constexpr (kTerms == 2u) {
          tma_2cta(st + kWBytes, &tma_w_lo, k_coord, w_row, full0);
        }
        tma_2cta(st + kTerms * kWBytes, &tma_x, k_coord, x_row, full0);
        if (++s == kStages) { s = 0u; empty_p ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      uint32_t s = 0u;
      uint32_t full_p = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[s], full_p);
        const uint32_t s_whi = to_shared(pipe_base + s * kStageStride);
        const uint32_t s_wlo = s_whi + kWBytes;
        const uint32_t s_x = s_whi + kTerms * kWBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          const uint64_t x_desc = make_sw128_desc(s_x + ks * 32u);
          const uint32_t acc_flag = (iter == 0u && ks == 0u) ? 0u : 1u;
          tc_umma_ss_2cta<kIdesc>(tmem_base, make_sw128_desc(s_whi + ks * 32u), x_desc, acc_flag);
          if constexpr (kTerms == 2u) {
            tc_umma_ss_2cta<kIdesc>(
                tmem_base + kCtaX, make_sw128_desc(s_wlo + ks * 32u), x_desc, acc_flag);
          }
        }
        tc_commit_2cta(&empty_mbar[s]);
        if (++s == kStages) { s = 0u; full_p ^= 1u; }
      }
      if (num_tiles > 0u) tc_commit_2cta(mma_done_mbar);
    }
  } else {
    if (num_tiles > 0u) {
      mbar_wait_cta(mma_done_mbar, 0u);
      tc_fence_after();
    }
    const uint32_t w_group = wid & 1u;   // 0: rows 0..31, 1: rows 32..63
    const uint32_t x_half = wid >> 1;    // 0: M-cols 0..kCtaX-1, 1: M-cols kCtaX..kBN_X-1
    const uint32_t n_idx = n_base_cta + w_group * 32u + lane;
    const uint32_t m_warp_base = m_base_pair + x_half * kCtaX;
    const uint32_t tmem_row_base = tmem_base + ((wid * 32u) << 16);
    const uint64_t sk_off = kSplitK ? (uint64_t(sk) * uint64_t(p.M) * uint64_t(p.N)) : 0ull;

    constexpr uint32_t kChunks = kCtaX / 16u;
#pragma unroll
    for (uint32_t c = 0u; c < kChunks; ++c) {
      const uint32_t x_off = c * 16u;
      float r0[16];
      if (num_tiles > 0u) {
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
            if constexpr (kSplitK) {
              p.partials[sk_off + uint64_t(m_idx) * uint64_t(p.N) + n_idx] = r0[i];
            } else {
              p.out[int64_t(m_idx) * p.out_row_stride + n_idx] = r0[i];
            }
          }
        }
      }
    }
    pdl_launch_dependents();
  }

  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel Family B3: 2-CTA `cta_group::2` X-as-M `256_M x {64,96,128,192,256}_W`
//   BOTH Pure BF16 (`kTerms=1`) AND Fused BF16x2 (`kTerms=2`), pre-PDL W TMA prefetch!
// ---------------------------------------------------------------------------

template <uint32_t kTerms, uint32_t kBN_W>
__host__ __device__ constexpr uint32_t bf16_2cta_m_stages() {
  constexpr size_t kStageBytes = size_t(128u + kTerms * (kBN_W / 2u)) * size_t(kBK) * 2u;
  constexpr size_t kAvail = 216u * 1024u;
  constexpr uint32_t s = static_cast<uint32_t>(kAvail / kStageBytes);
  return s > 10u ? 10u : (s < 2u ? 2u : s);
}

template <uint32_t kTerms, uint32_t kBN_W>
__host__ __device__ constexpr size_t smem_bf16_2cta_m() {
  constexpr uint32_t kStages = bf16_2cta_m_stages<kTerms, kBN_W>();
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kTerms * (kBN_W / 2u)) * size_t(kBK) * 2u;
  constexpr size_t kEpi = 128u * 68u * sizeof(float);
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kTerms, uint32_t kBN_W, bool kSplitK>
__global__ __launch_bounds__(192, 1) void router_bf16_2cta_256m_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w_hi,
    const __grid_constant__ CUtensorMap tma_w_lo,
    RouterGemmParams p) {
  constexpr uint32_t kPairM = 256u;
  constexpr uint32_t kCtaM = 128u;
  constexpr uint32_t kCtaW = kBN_W / 2u;
  constexpr uint32_t kStages = bf16_2cta_m_stages<kTerms, kBN_W>();
  constexpr uint32_t kTmemCols = bf16_tmem_cols<kTerms, kBN_W>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_W >> 3) << 17) | ((kPairM >> 4) << 24);
  constexpr uint32_t kXBytes = kCtaM * kBK * 2u;
  constexpr uint32_t kWBytes = kCtaW * kBK * 2u;
  constexpr uint32_t kStageStride = kXBytes + kTerms * kWBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = cluster_rank();
  const uint32_t m_base = blockIdx.x * kCtaM;
  const uint32_t n_base = blockIdx.y * kBN_W;
  const uint32_t sk = kSplitK ? blockIdx.z : 0u;

  const uint32_t total_k_tiles = div_ceil_u32(p.K, kBK);
  uint32_t tile_begin = 0u;
  uint32_t tile_end = total_k_tiles;
  if constexpr (kSplitK) {
    const uint32_t base_k = total_k_tiles / p.split_k;
    const uint32_t rem_k = total_k_tiles % p.split_k;
    tile_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
    tile_end = tile_begin + base_k + (sk < rem_k ? 1u : 0u);
  }
  const uint32_t num_tiles = tile_end - tile_begin;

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
    }
    __syncwarp();
    if (lane == 0u) fence_barrier_init();
  }
  cluster_sync();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      uint32_t s = 0u;
      uint32_t empty_p = 1u;
      const int32_t x_row = static_cast<int32_t>(m_base);
      const int32_t w_row = static_cast<int32_t>(n_base + rank * kCtaW);
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        const uint32_t full0 = mapa_rank0(&full_mbar[0]);
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(pipe_base + kXBytes, &tma_w_hi, k0, w_row, full0);
        if constexpr (kTerms == 2u) {
          tma_2cta(pipe_base + kXBytes + kWBytes, &tma_w_lo, k0, w_row, full0);
        }
        pdl_wait();
        tma_2cta(pipe_base, &tma_x, k0, x_row, full0);
        s = 1u;
      } else {
        pdl_wait();
      }
      for (uint32_t iter = 1u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[s], empty_p);
        uint8_t* st = pipe_base + s * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        const uint32_t full0 = mapa_rank0(&full_mbar[s]);
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(st, &tma_x, k_coord, x_row, full0);
        tma_2cta(st + kXBytes, &tma_w_hi, k_coord, w_row, full0);
        if constexpr (kTerms == 2u) {
          tma_2cta(st + kXBytes + kWBytes, &tma_w_lo, k_coord, w_row, full0);
        }
        if (++s == kStages) { s = 0u; empty_p ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      uint32_t s = 0u;
      uint32_t full_p = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[s], full_p);
        const uint32_t s_x = to_shared(pipe_base + s * kStageStride);
        const uint32_t s_whi = s_x + kXBytes;
        const uint32_t s_wlo = s_whi + kWBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          const uint64_t x_desc = make_sw128_desc(s_x + ks * 32u);
          const uint32_t acc_flag = (iter == 0u && ks == 0u) ? 0u : 1u;
          tc_umma_ss_2cta<kIdesc>(tmem_base, x_desc, make_sw128_desc(s_whi + ks * 32u), acc_flag);
          if constexpr (kTerms == 2u) {
            tc_umma_ss_2cta<kIdesc>(
                tmem_base + kBN_W, x_desc, make_sw128_desc(s_wlo + ks * 32u), acc_flag);
          }
        }
        tc_commit_2cta(&empty_mbar[s]);
        if (++s == kStages) { s = 0u; full_p ^= 1u; }
      }
      if (num_tiles > 0u) tc_commit_2cta(mma_done_mbar);
    }
  } else {
    if (num_tiles > 0u) {
      mbar_wait_cta(mma_done_mbar, 0u);
      tc_fence_after();
    }
    emit_x_as_m_epilogue<kTerms, kBN_W, kSplitK>(
        reinterpret_cast<float*>(pipe_base), tmem_base, m_base, n_base, sk, num_tiles, p);
  }

  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// All-SM Vectorized PDL Split-K Reduction Kernels
//   - 2D Parallel-S (8 or 16 warps x 32 lanes) for split_k >= 8: 8x-16x fewer
//     serial L2 loads per warp, 512B coalesced per warp, full SM saturation!
//   - 1D Templated (kStaticSk = 2..7) + general fallback for odd/strided out.
// ---------------------------------------------------------------------------

template <uint32_t kWarps>
__global__ __launch_bounds__(kWarps * 32u) void router_splitk_reduce_2d_kernel(RouterGemmParams p) {
  static_assert(kWarps == 4u || kWarps == 8u);
  __shared__ float4 s_acc[kWarps][32];
  const uint64_t total_v4 = (uint64_t(p.M) * uint64_t(p.N)) >> 2;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sk = p.split_k;

  pdl_wait();

  const uint64_t grid_v4 = uint64_t(gridDim.x) * 32ull;
  for (uint64_t base = uint64_t(blockIdx.x) * 32ull; base < total_v4; base += grid_v4) {
    const uint64_t idx = base + lane;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (idx < total_v4) {
      const float4* ws4 = reinterpret_cast<const float4*>(p.partials) + idx;
      for (uint32_t s = wid; s < sk; s += kWarps) {
        const float4 v = ws4[uint64_t(s) * total_v4];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
    }
    s_acc[wid][lane] = acc;
    __syncthreads();

    if (wid == 0u && idx < total_v4) {
#pragma unroll
      for (uint32_t w = 1u; w < kWarps; ++w) {
        const float4 v = s_acc[w][lane];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      reinterpret_cast<float4*>(p.out)[idx] = acc;
    }
    if (base + grid_v4 < total_v4) __syncthreads();
  }

  pdl_launch_dependents();
}

template <uint32_t kStaticSk>
__global__ __launch_bounds__(256) void router_splitk_reduce_fp32_kernel(RouterGemmParams p) {
  const uint32_t sk_cnt = (kStaticSk > 0u) ? kStaticSk : p.split_k;
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const bool vec_ok = ((p.N & 3u) == 0u) &&
      (p.M <= 1u || p.out_row_stride == int64_t(p.N)) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u);

  pdl_wait();

  if (vec_ok) {
    const uint64_t total_v4 = total_elems >> 2;
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v4; idx += stride) {
      const float4* ws4 = reinterpret_cast<const float4*>(p.partials) + idx;
      float4 acc = ws4[0];
      if constexpr (kStaticSk > 0u) {
#pragma unroll
        for (uint32_t s = 1u; s < kStaticSk; ++s) {
          const float4 v = ws4[uint64_t(s) * total_v4];
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
      } else {
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t s = 1u;
        for (; s + 3u < sk_cnt; s += 4u) {
          const float4 v0 = ws4[uint64_t(s) * total_v4];
          const float4 v1 = ws4[uint64_t(s + 1u) * total_v4];
          const float4 v2 = ws4[uint64_t(s + 2u) * total_v4];
          const float4 v3 = ws4[uint64_t(s + 3u) * total_v4];
          acc.x += v0.x; acc.y += v0.y; acc.z += v0.z; acc.w += v0.w;
          a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
          a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
          a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
        }
        acc.x = (acc.x + a1.x) + (a2.x + a3.x);
        acc.y = (acc.y + a1.y) + (a2.y + a3.y);
        acc.z = (acc.z + a1.z) + (a2.z + a3.z);
        acc.w = (acc.w + a1.w) + (a2.w + a3.w);
        for (; s < sk_cnt; ++s) {
          const float4 v = ws4[uint64_t(s) * total_v4];
          acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
      }
      reinterpret_cast<float4*>(p.out)[idx] = acc;
    }
  } else {
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += stride) {
      float acc = p.partials[idx];
      for (uint32_t s = 1u; s < sk_cnt; ++s) {
        acc += p.partials[uint64_t(s) * total_elems + idx];
      }
      const uint32_t m = static_cast<uint32_t>(idx / p.N);
      const uint32_t n = static_cast<uint32_t>(idx - uint64_t(m) * p.N);
      p.out[int64_t(m) * p.out_row_stride + n] = acc;
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Helpers: TMA Encoding, SMEM Opt-In, PDL Split-K Reduce Launcher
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

inline void launch_splitk_reduce(const RouterGemmParams& p, uint32_t sm_count, cudaStream_t stream) {
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const bool vec_ok = ((p.N & 3u) == 0u) &&
      (p.M <= 1u || p.out_row_stride == int64_t(p.N)) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u);

  cudaLaunchConfig_t rcfg{};
  rcfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  rcfg.attrs = &attr;
  rcfg.numAttrs = 1;

  if (vec_ok && p.split_k >= 8u) {
    const uint64_t total_v4 = total_elems >> 2;
    const uint64_t need_blocks = (total_v4 + 31ull) >> 5;
    const uint64_t max_blocks = uint64_t(16u * sm_count);
    const uint32_t blocks = static_cast<uint32_t>(
        need_blocks > max_blocks ? max_blocks : (need_blocks > 0ull ? need_blocks : 1ull));
    rcfg.gridDim = dim3(blocks, 1u, 1u);
    rcfg.blockDim = dim3(256u, 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_2d_kernel<8u>, p));
    return;
  }

  const uint64_t work_items = vec_ok ? (total_elems >> 2) : total_elems;
  const uint32_t threads = (work_items <= uint64_t(sm_count) * 256ull) ? 128u : 256u;
  const uint64_t need_blocks = (work_items + uint64_t(threads) - 1ull) / uint64_t(threads);
  const uint32_t blocks = static_cast<uint32_t>(
      need_blocks > uint64_t(4u * sm_count) ? uint64_t(4u * sm_count) : (need_blocks > 0ull ? need_blocks : 1ull));
  rcfg.gridDim = dim3(blocks, 1u, 1u);
  rcfg.blockDim = dim3(threads, 1u, 1u);

  switch (p.split_k) {
    case 2u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<2u>, p)); return;
    case 3u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<3u>, p)); return;
    case 4u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<4u>, p)); return;
    case 5u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<5u>, p)); return;
    case 6u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<6u>, p)); return;
    case 7u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<7u>, p)); return;
    default: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, router_splitk_reduce_fp32_kernel<0u>, p)); return;
  }
}

// ---------------------------------------------------------------------------
// Pure Physics Roofline Launch Selector (Zero Shape Whitelists!)
// ---------------------------------------------------------------------------

enum class PlanFamily : uint8_t {
  kFp32_1CtaW = 0,
  kBf16_1CtaW = 1,
  kBf16_2CtaW = 2,
  kBf16_2CtaM = 3,
};

struct LaunchPlan {
  PlanFamily family;
  uint32_t tile_a;
  uint32_t tile_b;
  uint32_t split_k;
};

inline LaunchPlan select_launch_plan(
    int32_t mode, uint32_t M, uint32_t N, uint32_t K, uint32_t sm_count) {
  const uint32_t k_tiles = div_ceil_u32(K, kBK);
  const uint32_t max_sk = min_u32(kMaxSplitK, k_tiles >= 4u ? (k_tiles / 2u) : 1u);

  double best_cost = 1e30;
  LaunchPlan best{PlanFamily::kFp32_1CtaW, 128u, 128u, 1u};

  auto eval_candidate = [&](PlanFamily fam, uint32_t tile_a, uint32_t tile_b,
                            uint32_t base_ctas, double cta_mma_ns,
                            double cta_tma_bytes_per_ktile, double epi_ns) {
    uint32_t sk_opts[2] = {1u, 1u};
    uint32_t n_sk = 1u;
    if (base_ctas * 2u <= sm_count && max_sk >= 2u) {
      const uint32_t sk = min_u32(max_sk, sm_count / base_ctas);
      if (sk >= 2u) { sk_opts[1] = sk; n_sk = 2u; }
    }
    for (uint32_t si = 0u; si < n_sk; ++si) {
      const uint32_t sk = sk_opts[si];
      const uint32_t total_ctas = base_ctas * sk;
      const uint32_t waves = div_ceil_u32(total_ctas, sm_count);
      const uint32_t k_per = div_ceil_u32(k_tiles, sk);
      const double per_sm_ktile =
          (cta_mma_ns + 14.0) > (cta_tma_bytes_per_ktile / 145.0)
              ? (cta_mma_ns + 14.0)
              : (cta_tma_bytes_per_ktile / 145.0);
      const double per_sm_ns = double(waves) * double(k_per) * per_sm_ktile;
      const double eff_util = double(min_u32(total_ctas, sm_count)) / double(sm_count);
      const double eff_l2_bw = 14500.0 * (0.25 + 0.75 * eff_util);
      const double agg_l2_ns = double(base_ctas) * double(k_tiles) * cta_tma_bytes_per_ktile / eff_l2_bw;
      const double hi = per_sm_ns > agg_l2_ns ? per_sm_ns : agg_l2_ns;
      const double lo = per_sm_ns < agg_l2_ns ? per_sm_ns : agg_l2_ns;
      double cost = hi + 0.15 * lo + epi_ns;
      if (sk > 1u) {
        cost += 2400.0 + (8.0 * double(sk) * double(M) * double(N)) / 6500.0;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best = {fam, tile_a, tile_b, sk};
      }
    }
  };

  if (mode == 2) {
    constexpr uint32_t kBmW = 128u;
    const uint32_t grid_w = div_ceil_u32(N, kBmW);
    if (M <= 128u) {
      uint32_t bn = 128u;
      if (M <= 8u) bn = 8u;
      else if (M <= 16u) bn = 16u;
      else if (M <= 32u) bn = 32u;
      else if (M <= 48u) bn = 48u;
      else if (M <= 64u) bn = 64u;
      else if (M <= 80u) bn = 80u;
      else if (M <= 96u) bn = 96u;
      else if (M <= 112u) bn = 112u;
      eval_candidate(
          PlanFamily::kFp32_1CtaW, kBmW, bn, grid_w,
          3.24 * double(bn) + 110.0, 32768.0 + double(bn) * 128.0, 200.0);
      return best;
    }

    constexpr uint32_t kAll[7] = {64u, 80u, 96u, 112u, 128u, 144u, 160u};
    for (uint32_t i = 0u; i < 7u; ++i) {
      const uint32_t bn = kAll[i];
      if (i > 0u && bn > M && kAll[i - 1u] >= M) continue;
      const uint32_t base_ctas = grid_w * div_ceil_u32(M, bn);
      eval_candidate(
          PlanFamily::kFp32_1CtaW, kBmW, bn, base_ctas,
          3.24 * double(bn) + 110.0, 32768.0 + double(bn) * 128.0, 200.0);
    }
    return best;
  }

  // Mode 0 (pure BF16) and Mode 1 (fused BF16x2): evaluate B1, B2, B3 uniformly.
  const double tf = (mode == 1) ? 2.0 : 1.0;

  // Family B1: 1-CTA W-as-M 64_W x {16, 32, 64}_X (ideal for N <= 64 or M <= 16)
  if (M <= 64u) {
    uint32_t bn_x = 64u;
    if (M <= 16u) bn_x = 16u;
    else if (M <= 32u) bn_x = 32u;
    const uint32_t base_ctas = div_ceil_u32(N, 64u);
    eval_candidate(
        PlanFamily::kBf16_1CtaW, 64u, bn_x, base_ctas,
        0.85 * tf * double(bn_x), (tf * 64.0 + double(bn_x)) * 128.0, 150.0);
  }

  // Family B2: 2-CTA W-as-M 128_W (64/CTA) x {32, 64, 96, 128, 160}_X
  {
    const uint32_t w_pairs = div_ceil_u32(N, 128u);
    constexpr uint32_t kBnX[5] = {32u, 64u, 96u, 128u, 160u};
    for (uint32_t i = 0u; i < 5u; ++i) {
      const uint32_t bn_x = kBnX[i];
      if (i > 0u && bn_x > M && kBnX[i - 1u] >= M) continue;
      const uint32_t base_ctas = w_pairs * 2u * div_ceil_u32(M, bn_x);
      eval_candidate(
          PlanFamily::kBf16_2CtaW, 128u, bn_x, base_ctas,
          0.48 * tf * double(bn_x), (tf * 64.0 + 0.5 * double(bn_x)) * 128.0, 150.0);
    }
  }

  // Family B3: 2-CTA X-as-M 256_M (128/CTA) x {64, 96, 128, 192, 256}_W (M > 128)
  if (M > 128u) {
    const uint32_t m_ctas = div_ceil_u32(M, 256u) * 2u;
    constexpr uint32_t kBnW[5] = {64u, 96u, 128u, 192u, 256u};
    for (uint32_t i = 0u; i < 5u; ++i) {
      const uint32_t bn_w = kBnW[i];
      const uint32_t base_ctas = m_ctas * div_ceil_u32(N, bn_w);
      eval_candidate(
          PlanFamily::kBf16_2CtaM, 256u, bn_w, base_ctas,
          0.96 * tf * double(bn_w), (128.0 + 0.5 * tf * double(bn_w)) * 128.0, 700.0);
    }
  }

  return best;
}

// ---------------------------------------------------------------------------
// Templated Launchers
// ---------------------------------------------------------------------------

template <uint32_t kBN_X, uint32_t kBitBase>
inline void launch_fp32_bf16x3(
    int dev_id, const float* w_ptr, int64_t w_stride, const __nv_bfloat16* x_ptr, int64_t x_stride,
    RouterGemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, 128u);
  const uint32_t gy = div_ceil_u32(p.M, kBN_X);
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w = make_fp32_tma_2d(w_ptr, p.K, p.N, safe_w, 128u);
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X);
  constexpr uint32_t kThreads = fp32_use_reg_realloc<kBN_X>() ? 512u : 448u;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(gx, gy, p.split_k);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (p.split_k > 1u) {
    constexpr size_t kSmem = smem_fp32_bf16x3<kBN_X, true>();
    cfg.dynamicSmemBytes = kSmem;
    auto kfn = router_fp32_bf16x3_1cta_kernel<kBN_X, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w, tma_x, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    constexpr size_t kSmem = smem_fp32_bf16x3<kBN_X, false>();
    cfg.dynamicSmemBytes = kSmem;
    auto kfn = router_fp32_bf16x3_1cta_kernel<kBN_X, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w, tma_x, p));
  }
}

template <uint32_t kTerms, uint32_t kBM_W, uint32_t kBN_X, uint32_t kBitBase>
inline void launch_bf16_1cta_w(
    int dev_id, const __nv_bfloat16* w_hi, const __nv_bfloat16* w_lo, int64_t w_stride,
    const __nv_bfloat16* x_ptr, int64_t x_stride, RouterGemmParams p, uint32_t sm_count,
    cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, kBM_W);
  const uint32_t gy = div_ceil_u32(p.M, kBN_X);
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w_hi = make_bf16_tma_2d(w_hi, p.K, p.N, safe_w, kBM_W);
  const CUtensorMap tma_w_lo =
      (kTerms == 2u) ? make_bf16_tma_2d(w_lo, p.K, p.N, safe_w, kBM_W) : tma_w_hi;
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X);
  constexpr size_t kSmem = smem_bf16_1cta_w<kTerms, kBM_W, kBN_X>();

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(gx, gy, p.split_k);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (p.split_k > 1u) {
    auto kfn = router_bf16_1cta_w_kernel<kTerms, kBM_W, kBN_X, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = router_bf16_1cta_w_kernel<kTerms, kBM_W, kBN_X, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
  }
}

template <uint32_t kTerms, uint32_t kBN_X, uint32_t kBitBase>
inline void launch_bf16_2cta_w(
    int dev_id, const __nv_bfloat16* w_hi, const __nv_bfloat16* w_lo, int64_t w_stride,
    const __nv_bfloat16* x_ptr, int64_t x_stride, RouterGemmParams p, uint32_t sm_count,
    cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, 128u) * 2u;
  const uint32_t gy = div_ceil_u32(p.M, kBN_X);
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const CUtensorMap tma_w_hi = make_bf16_tma_2d(w_hi, p.K, p.N, safe_w, 64u);
  const CUtensorMap tma_w_lo =
      (kTerms == 2u) ? make_bf16_tma_2d(w_lo, p.K, p.N, safe_w, 64u) : tma_w_hi;
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, kBN_X / 2u);
  constexpr size_t kSmem = smem_bf16_2cta_w<kTerms, kBN_X>();

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(gx, gy, p.split_k);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (p.split_k > 1u) {
    auto kfn = router_bf16_2cta_w_kernel<kTerms, kBN_X, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = router_bf16_2cta_w_kernel<kTerms, kBN_X, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w_hi, tma_w_lo, tma_x, p));
  }
}

template <uint32_t kTerms, uint32_t kBN_W, uint32_t kBitBase>
inline void launch_bf16_2cta_m(
    int dev_id, const __nv_bfloat16* x_ptr, int64_t x_stride,
    const __nv_bfloat16* w_hi, const __nv_bfloat16* w_lo, int64_t w_stride,
    RouterGemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.M, 256u) * 2u;
  const uint32_t gy = div_ceil_u32(p.N, kBN_W);
  const int64_t safe_x = (p.M > 1u) ? x_stride : int64_t(p.K);
  const int64_t safe_w = (p.N > 1u) ? w_stride : int64_t(p.K);
  const CUtensorMap tma_x = make_bf16_tma_2d(x_ptr, p.K, p.M, safe_x, 128u);
  const CUtensorMap tma_w_hi = make_bf16_tma_2d(w_hi, p.K, p.N, safe_w, kBN_W / 2u);
  const CUtensorMap tma_w_lo =
      (kTerms == 2u) ? make_bf16_tma_2d(w_lo, p.K, p.N, safe_w, kBN_W / 2u) : tma_w_hi;
  constexpr size_t kSmem = smem_bf16_2cta_m<kTerms, kBN_W>();

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(gx, gy, p.split_k);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2u, 1u, 1u};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (p.split_k > 1u) {
    auto kfn = router_bf16_2cta_256m_kernel<kTerms, kBN_W, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_x, tma_w_hi, tma_w_lo, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = router_bf16_2cta_256m_kernel<kTerms, kBN_W, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_x, tma_w_hi, tma_w_lo, p));
  }
}

template <uint32_t kTerms, uint32_t kBitBase>
inline void dispatch_bf16_mode(
    int dev_id, const __nv_bfloat16* x_ptr, int64_t x_stride,
    const __nv_bfloat16* w_hi, const __nv_bfloat16* w_lo, int64_t w_stride,
    const LaunchPlan& plan, RouterGemmParams p, uint32_t sm_count, cudaStream_t stream) {
  // 26 bits per mode: B1 (3x2=6) + B2 (5x2=10) + B3 (5x2=10) = 26 bits!
  if (plan.family == PlanFamily::kBf16_1CtaW) {
    switch (plan.tile_b) {
      case 16u: launch_bf16_1cta_w<kTerms, 64u, 16u, kBitBase + 0u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 32u: launch_bf16_1cta_w<kTerms, 64u, 32u, kBitBase + 2u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      default:  launch_bf16_1cta_w<kTerms, 64u, 64u, kBitBase + 4u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
    }
  }

  if (plan.family == PlanFamily::kBf16_2CtaW) {
    switch (plan.tile_b) {
      case 32u:  launch_bf16_2cta_w<kTerms,  32u, kBitBase +  6u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 64u:  launch_bf16_2cta_w<kTerms,  64u, kBitBase +  8u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 96u:  launch_bf16_2cta_w<kTerms,  96u, kBitBase + 10u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 128u: launch_bf16_2cta_w<kTerms, 128u, kBitBase + 12u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      default:   launch_bf16_2cta_w<kTerms, 160u, kBitBase + 14u>(dev_id, w_hi, w_lo, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
    }
  }

  switch (plan.tile_b) {
    case 64u:  launch_bf16_2cta_m<kTerms,  64u, kBitBase + 16u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, p, sm_count, stream); return;
    case 96u:  launch_bf16_2cta_m<kTerms,  96u, kBitBase + 18u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, p, sm_count, stream); return;
    case 128u: launch_bf16_2cta_m<kTerms, 128u, kBitBase + 20u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, p, sm_count, stream); return;
    case 192u: launch_bf16_2cta_m<kTerms, 192u, kBitBase + 22u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, p, sm_count, stream); return;
    default:   launch_bf16_2cta_m<kTerms, 256u, kBitBase + 24u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, p, sm_count, stream); return;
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

void RunRouterGemmTcgen05(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView partials,
    int32_t mode) {
  TVM_FFI_ICHECK(mode == 0 || mode == 1 || mode == 2);
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(w.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(w.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(x) && is_fp32(out));
  if (mode == 2) {
    TVM_FFI_ICHECK(is_fp32(w));
  } else {
    TVM_FFI_ICHECK(is_bf16(w));
  }
  TVM_FFI_ICHECK_EQ(x.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);

  const int64_t M64 = x.size(0);
  const int64_t K64 = x.size(1);
  const int64_t N64 = out.size(1);

  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_GT(N64, 0);
  TVM_FFI_ICHECK_GT(K64, 0);
  TVM_FFI_ICHECK_EQ(K64 & 7, 0);
  TVM_FFI_ICHECK_EQ(w.size(1), K64);
  TVM_FFI_ICHECK_EQ(w.size(0), (mode == 1) ? (2 * N64) : N64);
  TVM_FFI_ICHECK_EQ(out.size(0), M64);
  if (M64 == 0) return;

  TVM_FFI_ICHECK_EQ(x.stride(1), 1);
  TVM_FFI_ICHECK(M64 <= 1 || (x.stride(0) >= K64 && (x.stride(0) & 7) == 0));
  TVM_FFI_ICHECK_EQ(w.stride(1), 1);
  if (mode == 1) {
    TVM_FFI_ICHECK(w.IsContiguous());
  } else if (mode == 2) {
    TVM_FFI_ICHECK(N64 <= 1 || (w.stride(0) >= K64 && (w.stride(0) & 3) == 0));
  } else {
    TVM_FFI_ICHECK(N64 <= 1 || (w.stride(0) >= K64 && (w.stride(0) & 7) == 0));
  }
  TVM_FFI_ICHECK_EQ(out.stride(1), 1);
  TVM_FFI_ICHECK(M64 <= 1 || out.stride(0) >= N64);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u);

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t K = static_cast<uint32_t>(K64);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  const LaunchPlan plan = select_launch_plan(mode, M, N, K, sm_count);

  RouterGemmParams p{};
  p.out = static_cast<float*>(out.data_ptr());
  p.out_row_stride = out.stride(0);
  p.M = M;
  p.N = N;
  p.K = K;
  p.split_k = plan.split_k;

  if (plan.split_k > 1u) {
    const int64_t need_elems = int64_t(plan.split_k) * M64 * N64;
    TVM_FFI_ICHECK_EQ(partials.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(partials.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_fp32(partials) && partials.ndim() == 1 && partials.IsContiguous());
    TVM_FFI_ICHECK_GE(partials.size(0), need_elems);
    p.partials = static_cast<float*>(partials.data_ptr());
  }

  const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  const int64_t x_stride = x.stride(0);

  if (mode == 2) {
    // Bits 0..21 for FP32 (11 BN_X x 2 = 22 bits)
    const auto* w_ptr = static_cast<const float*>(w.data_ptr());
    const int64_t w_stride = w.stride(0);
    switch (plan.tile_b) {
      case 8u:   launch_fp32_bf16x3<  8u,  0u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 16u:  launch_fp32_bf16x3< 16u,  2u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 32u:  launch_fp32_bf16x3< 32u,  4u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 48u:  launch_fp32_bf16x3< 48u,  6u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 64u:  launch_fp32_bf16x3< 64u,  8u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 80u:  launch_fp32_bf16x3< 80u, 10u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 96u:  launch_fp32_bf16x3< 96u, 12u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 112u: launch_fp32_bf16x3<112u, 14u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 128u: launch_fp32_bf16x3<128u, 16u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      case 144u: launch_fp32_bf16x3<144u, 18u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
      default:   launch_fp32_bf16x3<160u, 20u>(dev_id, w_ptr, w_stride, x_ptr, x_stride, p, sm_count, stream); return;
    }
  }

  const auto* w_hi = static_cast<const __nv_bfloat16*>(w.data_ptr());
  const auto* w_lo = (mode == 1) ? (w_hi + N64 * K64) : w_hi;
  const int64_t w_stride = w.stride(0);

  if (mode == 1) {
    // Bits 32..57 for BF16x2 (26 bits)
    dispatch_bf16_mode<2u, 32u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, plan, p, sm_count, stream);
  } else {
    // Bits 64..89 for pure BF16 (26 bits)
    dispatch_bf16_mode<1u, 64u>(dev_id, x_ptr, x_stride, w_hi, w_lo, w_stride, plan, p, sm_count, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunRouterGemmTcgen05);
