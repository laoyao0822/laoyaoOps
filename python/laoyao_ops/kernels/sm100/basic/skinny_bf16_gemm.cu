// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Dense BF16 GEMM (`skinny_bf16_gemm`):
//   Computes FP32-accumulated BF16 GEMM with optional fused residual add:
//     out = bf16(a.float() @ b.float().T + residual.float())   [residual != nullptr]
//     out = bf16(a.float() @ b.float().T)                      [residual == nullptr]
//
// Zero shape-specific kernels (NO shape whitelists):
//   Pure geometric SM100/SM103 dispatch on (M, N, K, sm_count):
//     1. M <= 4    : Register-FMA (`fma.rn.f32.bf16`) skinny GEMV (1-kernel, pre-PDL B prefetch)
//     2. M <= 16 & sm/2 <= ceil(N/16) <= sm:
//                    1-kernel deep-stage (12-16 stages) 4-warp intra-CTA Split-K `mma.sync.m16n8k16`
//                    (single base pointer + constant col, pre-PDL B load, try_wait lookahead)
//     3. M <= 64   : 2-CTA/SM co-resident stage-unrolled `cta_group::1` `tcgen05` 64_N x {8..64}_M
//                    (<= 109 KiB SMEM, L2_256B TMA, pre-PDL B prefetch, early TMEM dealloc,
//                    upfront residual prefetch, wave-balanced PDL Split-K)
//     4. M > 64    : Stage-unrolled `cta_group::1` 128_M and `cta_group::2` 256_M `tcgen05`
//                    with specialized vectorized PDL Split-K (used for direct AOT & stride-0).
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
constexpr uint32_t kMaxSplitK = 12u;
constexpr uint32_t kBK = 64u;  // 64 BF16 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

struct GemmParams {
  const __nv_bfloat16* residual;  // nullptr when no residual
  __nv_bfloat16* out;
  float* workspace;  // [split_k, M, N] FP32 contiguous when split_k > 1
  int64_t res_row_stride;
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
// SM100 / SM103 Inline PTX Primitives (PDL, cp.async, MMA, TMA, mbarrier, tcgen05)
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
  asm volatile("{\n\t.reg .b64 state;\n\tmbarrier.arrive.shared::cta.b64 state, [%0];\n\t}"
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

__device__ __forceinline__ bool mbar_try_wait_cta(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(done) : "r"(to_shared(bar)), "r"(parity) : "memory");
  return done != 0u;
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

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_epilogue() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
               :: "r"(to_shared(smem_ptr)), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    void* smem_ptr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
               :: "r"(to_shared(smem_ptr)), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(const void* smem_ptr, uint32_t (&reg)[4]) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
      : "r"(to_shared(smem_ptr)));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ float fma_f32_bf16_bits(uint16_t a, uint16_t b, float acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float out;
  asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(out) : "h"(a), "h"(b), "f"(acc));
  return out;
#else
  return fmaf(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a)),
              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b)), acc);
#endif
}

union Bf16Vec8 {
  uint4 u4;
  uint16_t h[8];
};

__device__ __forceinline__ float dot8_bf16_f32(uint4 a, uint4 b, float acc) {
  Bf16Vec8 av, bv;
  av.u4 = a;
  bv.u4 = b;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = fma_f32_bf16_bits(av.h[i], bv.h[i], acc);
  }
  return acc;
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
// Kernel Family 1: M <= 4 -> Native SM100 `fma.rn.f32.bf16` Skinny GEMV
// ---------------------------------------------------------------------------

template <uint32_t kM, uint32_t kOut, uint32_t kThreads>
__global__ __launch_bounds__(kThreads) void bf16_skinny_gemv_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    int64_t a_stride,
    GemmParams p) {
  constexpr uint32_t kWarps = kThreads / 32u;
  constexpr uint32_t kKStep = kThreads * 8u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n_base = blockIdx.x * kOut;
  const bool full_n = (n_base + kOut <= p.N);

  float acc[kM][kOut];
#pragma unroll
  for (uint32_t mi = 0u; mi < kM; ++mi)
#pragma unroll
    for (uint32_t ni = 0u; ni < kOut; ++ni) acc[mi][ni] = 0.0f;

  const uint32_t k0 = tid * 8u;
  const bool k0_ok = (k0 < p.K);
  uint4 b_pref[kOut];
  if (k0_ok) {
    if (full_n) {
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) {
        b_pref[ni] = *reinterpret_cast<const uint4*>(
            b_ptr + uint64_t(n_base + ni) * p.K + k0);
      }
    } else {
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) {
        if (n_base + ni < p.N) {
          b_pref[ni] = *reinterpret_cast<const uint4*>(
              b_ptr + uint64_t(n_base + ni) * p.K + k0);
        }
      }
    }
  }

  pdl_wait();

  if (k0_ok) {
    uint4 a_vec[kM];
#pragma unroll
    for (uint32_t mi = 0u; mi < kM; ++mi) {
      a_vec[mi] = *reinterpret_cast<const uint4*>(a_ptr + int64_t(mi) * a_stride + k0);
    }
#pragma unroll
    for (uint32_t mi = 0u; mi < kM; ++mi) {
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) {
        if (full_n || (n_base + ni < p.N)) {
          acc[mi][ni] = dot8_bf16_f32(a_vec[mi], b_pref[ni], acc[mi][ni]);
        }
      }
    }
  }

  if (full_n) {
#pragma unroll 2
    for (uint32_t k_off = k0 + kKStep; k_off < p.K; k_off += kKStep) {
      uint4 a_vec[kM];
      uint4 b_vec[kOut];
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) {
        b_vec[ni] = *reinterpret_cast<const uint4*>(
            b_ptr + uint64_t(n_base + ni) * p.K + k_off);
      }
#pragma unroll
      for (uint32_t mi = 0u; mi < kM; ++mi) {
        a_vec[mi] = *reinterpret_cast<const uint4*>(a_ptr + int64_t(mi) * a_stride + k_off);
      }
#pragma unroll
      for (uint32_t mi = 0u; mi < kM; ++mi) {
#pragma unroll
        for (uint32_t ni = 0u; ni < kOut; ++ni) {
          acc[mi][ni] = dot8_bf16_f32(a_vec[mi], b_vec[ni], acc[mi][ni]);
        }
      }
    }
  } else {
    for (uint32_t k_off = k0 + kKStep; k_off < p.K; k_off += kKStep) {
      uint4 a_vec[kM];
#pragma unroll
      for (uint32_t mi = 0u; mi < kM; ++mi) {
        a_vec[mi] = *reinterpret_cast<const uint4*>(a_ptr + int64_t(mi) * a_stride + k_off);
      }
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) {
        if (n_base + ni < p.N) {
          const uint4 bv = *reinterpret_cast<const uint4*>(
              b_ptr + uint64_t(n_base + ni) * p.K + k_off);
#pragma unroll
          for (uint32_t mi = 0u; mi < kM; ++mi) {
            acc[mi][ni] = dot8_bf16_f32(a_vec[mi], bv, acc[mi][ni]);
          }
        }
      }
    }
  }

#pragma unroll
  for (uint32_t mi = 0u; mi < kM; ++mi) {
#pragma unroll
    for (uint32_t ni = 0u; ni < kOut; ++ni) {
      float v = acc[mi][ni];
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      acc[mi][ni] = v;
    }
  }

  __shared__ float s_part[kWarps][kM * kOut];
  if (lane == 0u) {
#pragma unroll
    for (uint32_t mi = 0u; mi < kM; ++mi)
#pragma unroll
      for (uint32_t ni = 0u; ni < kOut; ++ni) s_part[wid][mi * kOut + ni] = acc[mi][ni];
  }
  __syncthreads();

  if (tid < kM * kOut) {
    const uint32_t mi = tid / kOut;
    const uint32_t ni = tid % kOut;
    const uint32_t n_idx = n_base + ni;
    if (n_idx < p.N) {
      float total = 0.0f;
#pragma unroll
      for (uint32_t w = 0u; w < kWarps; ++w) total += s_part[w][tid];
      if (p.residual != nullptr) {
        total += bf16_to_f32(p.residual[int64_t(mi) * p.res_row_stride + n_idx]);
      }
      p.out[int64_t(mi) * p.out_row_stride + n_idx] = f32_to_bf16(total);
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel Family 2: Deep-Stage 1-Kernel Warp Split-K `mma.sync.m16n8k16`
//   For 5 <= M <= 16 when 16-row N tiles fit in <= 1 wave (e.g. N <= 16 * sm_count).
//   16 stages (M<=8) / 12 stages (M<=16) -> 192 KiB ring buffer, precomputed GMEM
//   pointers (zero 64-bit mul in K-loop), fast 3-arg cp.async, try_wait lookahead,
//   Tile-0 weight prefetch before PDL wait, arbitrary dynamic (M, N, K), fused residual!
// ---------------------------------------------------------------------------

template <uint32_t kTileN, uint32_t kTileM, uint32_t kTileK, uint32_t kStages>
constexpr size_t smem_warp_splitk() {
  constexpr size_t kPipe = size_t(kStages) * size_t(kTileN + kTileM) * size_t(kTileK) * 2u;
  constexpr size_t kRed = 4u * size_t(kTileM) * size_t(kTileN + 4u) * sizeof(float);
  constexpr size_t kData = kPipe > kRed ? kPipe : kRed;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

__device__ __forceinline__ uint32_t swizzle_343(uint32_t row, uint32_t col) {
  return col ^ ((row & 7u) << 3);
}

template <uint32_t kTileN, uint32_t kTileM, uint32_t kTileK, uint32_t kStages>
__global__ __launch_bounds__(256, 1) void bf16_warp_splitk_mma_kernel(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    int64_t a_stride,
    GemmParams p) {
  static_assert(kTileN == 16u);
  static_assert(kTileM == 8u || kTileM == 16u);
  static_assert(kTileK == 128u || kTileK == 256u);
  static_assert(kStages >= 2u);

  constexpr uint32_t kPerWarpK = kTileK / 4u;
  constexpr uint32_t kPhases = kPerWarpK / 16u;       // 2 or 4
  constexpr uint32_t kPairs = kPhases / 2u;           // 1 or 2
  constexpr uint32_t kNIters = kTileM / 8u;           // 1 or 2
  constexpr uint32_t kWStageElems = kTileN * kTileK;
  constexpr uint32_t kXStageElems = kTileM * kTileK;
  constexpr uint32_t kRowsPerInst = 512u / kTileK;    // 2 for kTileK=256, 4 for kTileK=128
  constexpr uint32_t kWInsts = kTileN / kRowsPerInst; // 8 or 4
  constexpr uint32_t kXInsts = kTileM / kRowsPerInst; // 4/8 or 2/4
  constexpr uint32_t kRedStride = kTileN + 4u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_bar = full_bar + kStages;
  __nv_bfloat16* s_w = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024u);
  __nv_bfloat16* s_x = s_w + kStages * kWStageElems;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const uint32_t lane = tid & 31u;
  const uint32_t n_base = blockIdx.x * kTileN;
  const uint32_t m_base = blockIdx.y * kTileM;

  const uint32_t k_iters = div_ceil_u32(p.K, kTileK);
  const uint32_t full_k_iters = p.K / kTileK;

  if (wid == 4u && lane < kStages) {
    mbar_init(&full_bar[lane], 128u);
    mbar_init(&empty_bar[lane], 128u);
    fence_barrier_init();
  }
  __syncthreads();

  if (wid < 2u) {
    const uint32_t ltid = tid & 63u;
    const uint32_t r0 = (ltid * 8u) / kTileK;
    const uint32_t c0 = (ltid * 8u) % kTileK;
    const bool full_n = (n_base + kTileN <= p.N);
    uint32_t offs[kWInsts];
#pragma unroll
    for (uint32_t i = 0u; i < kWInsts; ++i) {
      const uint32_t r = r0 + i * kRowsPerInst;
      offs[i] = r * kTileK + swizzle_343(r, c0);
    }
    const __nv_bfloat16* g0 = b_ptr + uint64_t(n_base + r0) * p.K + c0;
    const int64_t row_step = int64_t(p.K) * int64_t(kRowsPerInst);

    uint32_t st = 0u;
    uint32_t ph = 1u;
    bool nw = false;
    uint32_t valid_mask = 0u;
    if (full_n) {
#pragma unroll 1
      for (uint32_t it = 0u; it < full_k_iters; ++it) {
        if (nw) mbar_wait_cta(&empty_bar[st], ph);
        const uint32_t ns = (st + 1u == kStages) ? 0u : (st + 1u);
        const uint32_t np = (st + 1u == kStages) ? (ph ^ 1u) : ph;
        if (it + 1u >= kStages && it + 1u < k_iters) {
          nw = !mbar_try_wait_cta(&empty_bar[ns], np);
        }
        __nv_bfloat16* dst = s_w + st * kWStageElems;
        const __nv_bfloat16* g = g0;
#pragma unroll
        for (uint32_t i = 0u; i < kWInsts; ++i) {
          cp_async_cg_16(dst + offs[i], g);
          g += row_step;
        }
        cp_async_mbar_arrive(&full_bar[st]);
        st = ns;
        ph = np;
        g0 += kTileK;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < kWInsts; ++i) {
        if (n_base + r0 + i * kRowsPerInst < p.N) valid_mask |= (1u << i);
      }
#pragma unroll 1
      for (uint32_t it = 0u; it < full_k_iters; ++it) {
        if (nw) mbar_wait_cta(&empty_bar[st], ph);
        const uint32_t ns = (st + 1u == kStages) ? 0u : (st + 1u);
        const uint32_t np = (st + 1u == kStages) ? (ph ^ 1u) : ph;
        if (it + 1u >= kStages && it + 1u < k_iters) {
          nw = !mbar_try_wait_cta(&empty_bar[ns], np);
        }
        __nv_bfloat16* dst = s_w + st * kWStageElems;
        const __nv_bfloat16* g = g0;
#pragma unroll
        for (uint32_t i = 0u; i < kWInsts; ++i) {
          const bool ok = ((valid_mask >> i) & 1u) != 0u;
          cp_async_cg_16_zfill(dst + offs[i], ok ? g : b_ptr, ok ? 16u : 0u);
          g += row_step;
        }
        cp_async_mbar_arrive(&full_bar[st]);
        st = ns;
        ph = np;
        g0 += kTileK;
      }
    }
    if (full_k_iters < k_iters) {
      if (full_k_iters >= kStages && nw) mbar_wait_cta(&empty_bar[st], ph);
      __nv_bfloat16* dst = s_w + st * kWStageElems;
      const bool k_ok = (full_k_iters * kTileK + c0 < p.K);
      const __nv_bfloat16* g = g0;
#pragma unroll
      for (uint32_t i = 0u; i < kWInsts; ++i) {
        const bool ok = k_ok && (full_n || (((valid_mask >> i) & 1u) != 0u));
        cp_async_cg_16_zfill(dst + offs[i], ok ? g : b_ptr, ok ? 16u : 0u);
        g += row_step;
      }
      cp_async_mbar_arrive(&full_bar[st]);
    }
  } else if (wid < 4u) {
    const uint32_t ltid = tid & 63u;
    const uint32_t r0 = (ltid * 8u) / kTileK;
    const uint32_t c0 = (ltid * 8u) % kTileK;
    const bool full_m = (m_base + kTileM <= p.M);
    uint32_t offs[kXInsts];
#pragma unroll
    for (uint32_t i = 0u; i < kXInsts; ++i) {
      const uint32_t r = r0 + i * kRowsPerInst;
      offs[i] = r * kTileK + swizzle_343(r, c0);
    }
    const __nv_bfloat16* g0 = a_ptr + int64_t(m_base + r0) * a_stride + c0;
    const int64_t row_step = a_stride * int64_t(kRowsPerInst);

    pdl_wait();

    uint32_t st = 0u;
    uint32_t ph = 1u;
    bool nw = false;
    uint32_t valid_mask = 0u;
    if (full_m) {
#pragma unroll 1
      for (uint32_t it = 0u; it < full_k_iters; ++it) {
        if (nw) mbar_wait_cta(&empty_bar[st], ph);
        const uint32_t ns = (st + 1u == kStages) ? 0u : (st + 1u);
        const uint32_t np = (st + 1u == kStages) ? (ph ^ 1u) : ph;
        if (it + 1u >= kStages && it + 1u < k_iters) {
          nw = !mbar_try_wait_cta(&empty_bar[ns], np);
        }
        __nv_bfloat16* dst = s_x + st * kXStageElems;
        const __nv_bfloat16* g = g0;
#pragma unroll
        for (uint32_t i = 0u; i < kXInsts; ++i) {
          cp_async_cg_16(dst + offs[i], g);
          g += row_step;
        }
        cp_async_mbar_arrive(&full_bar[st]);
        st = ns;
        ph = np;
        g0 += kTileK;
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < kXInsts; ++i) {
        if (m_base + r0 + i * kRowsPerInst < p.M) valid_mask |= (1u << i);
      }
#pragma unroll 1
      for (uint32_t it = 0u; it < full_k_iters; ++it) {
        if (nw) mbar_wait_cta(&empty_bar[st], ph);
        const uint32_t ns = (st + 1u == kStages) ? 0u : (st + 1u);
        const uint32_t np = (st + 1u == kStages) ? (ph ^ 1u) : ph;
        if (it + 1u >= kStages && it + 1u < k_iters) {
          nw = !mbar_try_wait_cta(&empty_bar[ns], np);
        }
        __nv_bfloat16* dst = s_x + st * kXStageElems;
        const __nv_bfloat16* g = g0;
#pragma unroll
        for (uint32_t i = 0u; i < kXInsts; ++i) {
          const bool ok = ((valid_mask >> i) & 1u) != 0u;
          cp_async_cg_16_zfill(dst + offs[i], ok ? g : a_ptr, ok ? 16u : 0u);
          g += row_step;
        }
        cp_async_mbar_arrive(&full_bar[st]);
        st = ns;
        ph = np;
        g0 += kTileK;
      }
    }
    if (full_k_iters < k_iters) {
      if (full_k_iters >= kStages && nw) mbar_wait_cta(&empty_bar[st], ph);
      __nv_bfloat16* dst = s_x + st * kXStageElems;
      const bool k_ok = (full_k_iters * kTileK + c0 < p.K);
      const __nv_bfloat16* g = g0;
#pragma unroll
      for (uint32_t i = 0u; i < kXInsts; ++i) {
        const bool ok = k_ok && (full_m || (((valid_mask >> i) & 1u) != 0u));
        cp_async_cg_16_zfill(dst + offs[i], ok ? g : a_ptr, ok ? 16u : 0u);
        g += row_step;
      }
      cp_async_mbar_arrive(&full_bar[st]);
    }
  } else {
    const uint32_t cw = wid - 4u;
    const uint32_t wk_off = cw * kPerWarpK;

    uint32_t w_frag_off[kPhases];
#pragma unroll
    for (uint32_t ph = 0u; ph < kPhases; ++ph) {
      const uint32_t row = (lane & 15u);
      const uint32_t col = ((lane >> 4) * 8u) + ph * 16u + wk_off;
      w_frag_off[ph] = row * kTileK + swizzle_343(row, col);
    }

    uint32_t x_frag_off[kNIters][kPairs];
#pragma unroll
    for (uint32_t ni = 0u; ni < kNIters; ++ni) {
#pragma unroll
      for (uint32_t pr = 0u; pr < kPairs; ++pr) {
        const uint32_t row = (lane & 7u) + ni * 8u;
        const uint32_t col = ((lane >> 3) * 8u) + pr * 32u + wk_off;
        x_frag_off[ni][pr] = row * kTileK + swizzle_343(row, col);
      }
    }

    float acc[kNIters][4];
#pragma unroll
    for (uint32_t ni = 0u; ni < kNIters; ++ni)
#pragma unroll
      for (uint32_t a = 0u; a < 4u; ++a) acc[ni][a] = 0.0f;

    uint32_t st = 0u;
    uint32_t fp = 0u;
#pragma unroll 1
    for (uint32_t it = 0u; it < k_iters; ++it) {
      mbar_wait_cta(&full_bar[st], fp);
      const __nv_bfloat16* sw_st = s_w + st * kWStageElems;
      const __nv_bfloat16* sx_st = s_x + st * kXStageElems;

      uint32_t w_reg[kPhases][4];
      uint32_t x_reg[kNIters][kPairs][4];
#pragma unroll
      for (uint32_t ph = 0u; ph < kPhases; ++ph) {
        ldmatrix_x4(sw_st + w_frag_off[ph], w_reg[ph]);
      }
#pragma unroll
      for (uint32_t ni = 0u; ni < kNIters; ++ni) {
#pragma unroll
        for (uint32_t pr = 0u; pr < kPairs; ++pr) {
          ldmatrix_x4(sx_st + x_frag_off[ni][pr], x_reg[ni][pr]);
        }
      }
#pragma unroll
      for (uint32_t pr = 0u; pr < kPairs; ++pr) {
#pragma unroll
        for (uint32_t ni = 0u; ni < kNIters; ++ni) {
          mma_m16n8k16_bf16(acc[ni], w_reg[pr * 2u], x_reg[ni][pr][0], x_reg[ni][pr][1]);
          mma_m16n8k16_bf16(acc[ni], w_reg[pr * 2u + 1u], x_reg[ni][pr][2], x_reg[ni][pr][3]);
        }
      }

      mbar_arrive_cta(&empty_bar[st]);
      if (++st == kStages) {
        st = 0u;
        fp ^= 1u;
      }
    }

    bar_sync_epilogue();

    const uint32_t ctid = tid - 128u;
    const bool full_n = (n_base + kTileN <= p.N);
    const bool vec_ok = full_n &&
        ((reinterpret_cast<uintptr_t>(p.out + n_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 7) == 0))));

    // Prefetch residual uint4 BEFORE SMEM warp-reduce store + barrier (zero overhead when residual==nullptr).
    constexpr uint32_t kThrPerRow = kTileN / 8u;  // 2
    constexpr uint32_t kActiveThr = kTileM * kThrPerRow;
    uint4 res_pref{};
    if (p.residual != nullptr) {
      if (vec_ok && ctid < kActiveThr) {
        const uint32_t ml = ctid >> 1;
        const uint32_t col8 = (ctid & 1u) * 8u;
        const uint32_t mg = m_base + ml;
        if (mg < p.M) {
          res_pref = *reinterpret_cast<const uint4*>(
              p.residual + int64_t(mg) * p.res_row_stride + n_base + col8);
        }
      }
    }

    float* s_red = reinterpret_cast<float*>(s_w);
    constexpr uint32_t kWarpStride = kTileM * kRedStride;
    float* my_red = s_red + cw * kWarpStride;

    const uint32_t r0 = lane >> 2;
    const uint32_t c0 = (lane & 3u) << 1;
#pragma unroll
    for (uint32_t ni = 0u; ni < kNIters; ++ni) {
      const uint32_t ml0 = ni * 8u + c0;
      const uint32_t ml1 = ml0 + 1u;
      my_red[ml0 * kRedStride + r0] = acc[ni][0];
      my_red[ml1 * kRedStride + r0] = acc[ni][1];
      my_red[ml0 * kRedStride + r0 + 8u] = acc[ni][2];
      my_red[ml1 * kRedStride + r0 + 8u] = acc[ni][3];
    }
    bar_sync_epilogue();

    if (vec_ok) {
      if (ctid < kActiveThr) {
        const uint32_t ml = ctid >> 1;
        const uint32_t col8 = (ctid & 1u) * 8u;
        const uint32_t mg = m_base + ml;
        if (mg < p.M) {
          const uint32_t off = ml * kRedStride + col8;
          float4 f0 = *reinterpret_cast<const float4*>(s_red + off);
          float4 f1 = *reinterpret_cast<const float4*>(s_red + off + 4u);
#pragma unroll
          for (uint32_t w = 1u; w < 4u; ++w) {
            const float4 w0 = *reinterpret_cast<const float4*>(s_red + w * kWarpStride + off);
            const float4 w1 = *reinterpret_cast<const float4*>(s_red + w * kWarpStride + off + 4u);
            f0.x += w0.x; f0.y += w0.y; f0.z += w0.z; f0.w += w0.w;
            f1.x += w1.x; f1.y += w1.y; f1.z += w1.z; f1.w += w1.w;
          }
          float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
          if (p.residual != nullptr) {
            add_bf16_u4_to_8f32(res_pref, vals);
          }
          *reinterpret_cast<uint4*>(p.out + int64_t(mg) * p.out_row_stride + n_base + col8) =
              pack_8f32_to_bf16_u4(vals);
        }
      }
    } else {
      constexpr uint32_t kTotalOut = kTileM * kTileN;
      for (uint32_t idx = ctid; idx < kTotalOut; idx += 128u) {
        const uint32_t ml = idx / kTileN;
        const uint32_t nl = idx % kTileN;
        const uint32_t mg = m_base + ml;
        const uint32_t ng = n_base + nl;
        if (mg < p.M && ng < p.N) {
          const uint32_t off = ml * kRedStride + nl;
          float v = s_red[off] + s_red[kWarpStride + off] +
                    s_red[2u * kWarpStride + off] + s_red[3u * kWarpStride + off];
          if (p.residual != nullptr) {
            v += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + ng]);
          }
          p.out[int64_t(mg) * p.out_row_stride + ng] = f32_to_bf16(v);
        }
      }
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Coalesced Epilogue Helpers for `tcgen05` Kernels
// ---------------------------------------------------------------------------

template <bool kSplitK>
__device__ __forceinline__ void emit_tile64_coalesced(
    float* __restrict__ s_epi,
    const float (&r0)[32],
    const float (&r1)[32],
    uint32_t m_base,
    uint32_t n_col_base,
    uint32_t sk,
    uint32_t num_tiles,
    const GemmParams& p) {
  constexpr uint32_t kRowStride = 68u;
  const uint32_t tid = threadIdx.x;
  float* my_row = s_epi + tid * kRowStride;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    *reinterpret_cast<float4*>(my_row + g * 4u) = (num_tiles > 0u)
        ? make_float4(r0[g * 4u], r0[g * 4u + 1u], r0[g * 4u + 2u], r0[g * 4u + 3u])
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(my_row + 32u + g * 4u) = (num_tiles > 0u)
        ? make_float4(r1[g * 4u], r1[g * 4u + 1u], r1[g * 4u + 2u], r1[g * 4u + 3u])
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  bar_sync_epilogue();

  if constexpr (kSplitK) {
    const uint32_t row_w = tid >> 4;
    const uint32_t col4 = (tid & 15u) * 4u;
    const bool vec_ok = (n_col_base + 64u <= p.N) && ((p.N & 3u) == 0u) && ((n_col_base & 3u) == 0u);
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 8u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.workspace +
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
            p.workspace[(uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) +
                        n_col_base + col] = s_epi[row * kRowStride + col];
          }
        }
      }
    }
  } else {
    const bool full_64 = (n_col_base + 64u <= p.N);
    const bool vec_ok = full_64 &&
        ((reinterpret_cast<uintptr_t>(p.out + n_col_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_col_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
    if (vec_ok) {
      const uint32_t row_w = tid >> 3;
      const uint32_t col8 = (tid & 7u) * 8u;
      uint4 ru[8];
      if (p.residual != nullptr) {
#pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
          const uint32_t mg = m_base + row_w + it * 16u;
          if (mg < p.M) {
            ru[it] = *reinterpret_cast<const uint4*>(
                p.residual + int64_t(mg) * p.res_row_stride + n_col_base + col8);
          }
        }
      }
#pragma unroll
      for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t row = row_w + it * 16u;
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          const float* src = s_epi + row * kRowStride + col8;
          const float4 f0 = *reinterpret_cast<const float4*>(src);
          const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
          float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
          if (p.residual != nullptr) {
            add_bf16_u4_to_8f32(ru[it], vals);
          }
          *reinterpret_cast<uint4*>(p.out + int64_t(mg) * p.out_row_stride + n_col_base + col8) =
              pack_8f32_to_bf16_u4(vals);
        }
      }
    } else {
      const uint32_t col = tid & 63u;
      const uint32_t rw = tid >> 6;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 2u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            float v = s_epi[row * kRowStride + col];
            if (p.residual != nullptr) {
              v += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_col_base + col]);
            }
            p.out[int64_t(mg) * p.out_row_stride + n_col_base + col] = f32_to_bf16(v);
          }
        }
      }
    }
  }
  bar_sync_epilogue();
}

template <bool kSplitK>
__device__ __forceinline__ void emit_tile32_coalesced(
    float* __restrict__ s_epi,
    const float (&r)[32],
    uint32_t m_base,
    uint32_t n_col_base,
    uint32_t sk,
    uint32_t num_tiles,
    const GemmParams& p) {
  constexpr uint32_t kRowStride = 36u;
  const uint32_t tid = threadIdx.x;
  float* my_row = s_epi + tid * kRowStride;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    *reinterpret_cast<float4*>(my_row + g * 4u) = (num_tiles > 0u)
        ? make_float4(r[g * 4u], r[g * 4u + 1u], r[g * 4u + 2u], r[g * 4u + 3u])
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  bar_sync_epilogue();

  if constexpr (kSplitK) {
    const uint32_t row_w = tid >> 3;
    const uint32_t col4 = (tid & 7u) * 4u;
    const bool vec_ok = (n_col_base + 32u <= p.N) && ((p.N & 3u) == 0u) && ((n_col_base & 3u) == 0u);
    if (vec_ok) {
      for (uint32_t row = row_w; row < 128u; row += 16u) {
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          float* dst = p.workspace +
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
            p.workspace[(uint64_t(sk) * uint64_t(p.M) + uint64_t(mg)) * uint64_t(p.N) +
                        n_col_base + col] = s_epi[row * kRowStride + col];
          }
        }
      }
    }
  } else {
    const bool full_32 = (n_col_base + 32u <= p.N);
    const bool vec_ok = full_32 &&
        ((reinterpret_cast<uintptr_t>(p.out + n_col_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_col_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
    if (vec_ok) {
      const uint32_t row_w = tid >> 2;
      const uint32_t col8 = (tid & 3u) * 8u;
      uint4 ru[4];
      if (p.residual != nullptr) {
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
          const uint32_t mg = m_base + row_w + it * 32u;
          if (mg < p.M) {
            ru[it] = *reinterpret_cast<const uint4*>(
                p.residual + int64_t(mg) * p.res_row_stride + n_col_base + col8);
          }
        }
      }
#pragma unroll
      for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t row = row_w + it * 32u;
        const uint32_t mg = m_base + row;
        if (mg < p.M) {
          const float* src = s_epi + row * kRowStride + col8;
          const float4 f0 = *reinterpret_cast<const float4*>(src);
          const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
          float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
          if (p.residual != nullptr) {
            add_bf16_u4_to_8f32(ru[it], vals);
          }
          *reinterpret_cast<uint4*>(p.out + int64_t(mg) * p.out_row_stride + n_col_base + col8) =
              pack_8f32_to_bf16_u4(vals);
        }
      }
    } else {
      const uint32_t col = tid & 31u;
      const uint32_t rw = tid >> 5;
      if (n_col_base + col < p.N) {
        for (uint32_t row = rw; row < 128u; row += 4u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            float v = s_epi[row * kRowStride + col];
            if (p.residual != nullptr) {
              v += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_col_base + col]);
            }
            p.out[int64_t(mg) * p.out_row_stride + n_col_base + col] = f32_to_bf16(v);
          }
        }
      }
    }
  }
  bar_sync_epilogue();
}

// ---------------------------------------------------------------------------
// Kernel Family 3A: M <= 64 -> `cta_group::1` 64_N x {8,16,32,64}_M
//   - ZERO L2::evict_first (full 10+ TB/s L2 bandwidth on Warm-Graph + full HBM3e Cold!)
//   - Pre-PDL Tile-0 Weight TMA prefetch (overlaps B fetch with previous kernel!)
//   - Supports BOTH 1-CTA/SM deep ring (12-16 stages) and 2-CTA/SM co-resident ring
//     (6-10 stages, kMinBlocks=2 -> eliminates 2-wave stalls on Split-K!)
// ---------------------------------------------------------------------------

template <uint32_t kBN_M, uint32_t kStages>
constexpr size_t smem_1cta_64n() {
  constexpr size_t kPipe = size_t(kStages) * size_t(64u + kBN_M) * size_t(kBK) * 2u;
  constexpr size_t kEpi = size_t(kBN_M) * 68u * sizeof(float);
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_M, uint32_t kStages, uint32_t kChunk, uint32_t kMinBlocks, bool kSplitK>
__global__ __launch_bounds__(192, kMinBlocks) void bf16_gemm_1cta_64n_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a,
    GemmParams p) {
  static_assert(kStages >= 2u && (kStages % kChunk) == 0u);
  constexpr uint32_t kBM_N = 64u;
  constexpr uint32_t kTmemCols = (kBN_M <= 32u) ? 32u : kBN_M;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_M >> 3) << 17) | ((kBM_N >> 4) << 24);
  constexpr uint32_t kBBytes = kBM_N * kBK * 2u;  // 8192 B
  constexpr uint32_t kABytes = kBN_M * kBK * 2u;
  constexpr uint32_t kStageStride = kBBytes + kABytes;
  constexpr uint32_t kEpiStride = 68u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t n_base = blockIdx.x * kBM_N;
  const uint32_t m_base = blockIdx.y * kBN_M;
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
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid == 0u) mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      auto issue_tma = [&](uint32_t s, uint32_t tile_idx, uint32_t ep) {
        mbar_wait_sleep_cta(&empty_mbar[s], ep);
        uint8_t* sb = pipe_base + s * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + tile_idx) * kBK);
        mbar_expect_tx_cta(&full_mbar[s], kStageStride);
        tma_1cta(sb, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[s]);
        tma_1cta(sb + kBBytes, &tma_a, kc, static_cast<int32_t>(m_base), &full_mbar[s]);
      };
      // Prefetch tile 0 weight B BEFORE pdl_wait so A(0) launches immediately on pdl_wait release.
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        mbar_expect_tx_cta(&full_mbar[0], kStageStride);
        tma_1cta(pipe_base, &tma_b, k0, static_cast<int32_t>(n_base), &full_mbar[0]);
        pdl_wait();
        tma_1cta(pipe_base + kBBytes, &tma_a, k0, static_cast<int32_t>(m_base), &full_mbar[0]);
      } else {
        pdl_wait();
      }
      const uint32_t warm_end = min_u32(num_tiles, kStages);
#pragma unroll 4
      for (uint32_t it = 1u; it < warm_end; ++it) {
        uint8_t* sb = pipe_base + it * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + it) * kBK);
        mbar_expect_tx_cta(&full_mbar[it], kStageStride);
        tma_1cta(sb, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[it]);
        tma_1cta(sb + kBBytes, &tma_a, kc, static_cast<int32_t>(m_base), &full_mbar[it]);
      }
      uint32_t ep = 0u;
      uint32_t it = warm_end;
      if constexpr (kChunk == kStages) {
#pragma unroll 1
        for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
          for (uint32_t s = 0u; s < kStages; ++s) issue_tma(s, it + s, ep);
          ep ^= 1u;
        }
        for (uint32_t s = 0u; it < num_tiles; ++it, ++s) issue_tma(s, it, ep);
      } else {
        static_assert(kStages == 2u * kChunk);
        uint32_t half = 0u;
#pragma unroll 1
        for (; it + kChunk <= num_tiles; it += kChunk) {
          if (half == 0u) {
#pragma unroll
            for (uint32_t s = 0u; s < kChunk; ++s) issue_tma(s, it + s, ep);
            half = 1u;
          } else {
#pragma unroll
            for (uint32_t s = kChunk; s < kStages; ++s) issue_tma(s, it + (s - kChunk), ep);
            half = 0u;
            ep ^= 1u;
          }
        }
        uint32_t st = half ? kChunk : 0u;
        for (; it < num_tiles; ++it) {
          issue_tma(st, it, ep);
          if (++st == kStages) { st = 0u; ep ^= 1u; }
        }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base));
      const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base) + kBBytes);
      auto do_stage = [&](uint32_t s, uint32_t fp, bool first_iter) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t db_lo = base_b + s * (kStageStride >> 4);
        const uint32_t da_lo = base_a + s * (kStageStride >> 4);
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_1cta<kIdesc>(
              tmem_base, pack_sw128_desc(db_lo + ks * 2u),
              pack_sw128_desc(da_lo + ks * 2u), (first_iter && ks == 0u) ? 0u : 1u);
        }
        tc_commit_1cta(&empty_mbar[s]);
      };
      if constexpr (kChunk == kStages) {
        uint32_t fp = 0u;
        uint32_t it = 0u;
        if (num_tiles >= kStages) {
#pragma unroll
          for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, 0u, s == 0u);
          it = kStages;
          fp = 1u;
#pragma unroll 1
          for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
            for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, fp, false);
            fp ^= 1u;
          }
        }
        for (uint32_t s = 0u; it < num_tiles; ++it, ++s) do_stage(s, fp, it == 0u);
      } else {
        static_assert(kStages == 2u * kChunk);
        if (num_tiles >= kChunk) {
#pragma unroll
          for (uint32_t s = 0u; s < kChunk; ++s) do_stage(s, 0u, s == 0u);
          uint32_t it = kChunk;
          uint32_t half = 1u;
          uint32_t fp = 0u;
#pragma unroll 1
          for (; it + kChunk <= num_tiles; it += kChunk) {
            if (half == 0u) {
#pragma unroll
              for (uint32_t s = 0u; s < kChunk; ++s) do_stage(s, fp, false);
              half = 1u;
            } else {
#pragma unroll
              for (uint32_t s = kChunk; s < kStages; ++s) do_stage(s, fp, false);
              half = 0u;
              fp ^= 1u;
            }
          }
          uint32_t st = half ? kChunk : 0u;
          for (; it < num_tiles; ++it) {
            do_stage(st, fp, false);
            if (++st == kStages) { st = 0u; fp ^= 1u; }
          }
        } else {
          for (uint32_t s = 0u; s < num_tiles; ++s) do_stage(s, 0u, s == 0u);
        }
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_sleep_cta(mma_done_mbar, 0u);
    tc_fence_after();
    if constexpr (!kSplitK) pdl_launch_dependents();

    const bool full_n = (n_base + kBM_N <= p.N);
    const bool vec_ok = !kSplitK && full_n &&
        ((reinterpret_cast<uintptr_t>(p.out + n_base) & 15u) == 0u) &&
        (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
        (p.residual == nullptr ||
         (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
    constexpr uint32_t kResIters = (kBN_M <= 16u) ? 1u : (kBN_M / 16u);
    uint4 res_pref[kResIters];
    if constexpr (!kSplitK) {
      if (p.residual != nullptr) {
        if (vec_ok) {
          const uint32_t row_w = tid >> 3;
          const uint32_t n_col = (tid & 7u) * 8u;
#pragma unroll
          for (uint32_t ri = 0u; ri < kResIters; ++ri) {
            const uint32_t row = row_w + ri * 16u;
            if (row < kBN_M) {
              const uint32_t mg = m_base + row;
              if (mg < p.M) {
                res_pref[ri] = *reinterpret_cast<const uint4*>(
                    p.residual + int64_t(mg) * p.res_row_stride + n_base + n_col);
              }
            }
          }
        }
      }
    }

    float* s_epi = reinterpret_cast<float*>(pipe_base);
    const uint32_t lane = tid & 31u;
    const uint32_t n_local = (wid << 4) | (lane & 15u);

    if constexpr (kBN_M == 8u) {
      float r[8];
      tc_ld_32x32b_x8(tmem_base, r);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) s_epi[i * kEpiStride + n_local] = r[i];
      }
    } else if constexpr (kBN_M == 16u) {
      float r[16];
      tc_ld_32x32b_x16(tmem_base, r);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s_epi[i * kEpiStride + n_local] = r[i];
      }
    } else if constexpr (kBN_M == 32u) {
      float r[32];
      tc_ld_32x32b_x32(tmem_base, r);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[i * kEpiStride + n_local] = r[i];
      }
    } else {
      float r0[32], r1[32];
      tc_ld_32x32b_x32(tmem_base, r0);
      tc_ld_32x32b_x32(tmem_base + 32u, r1);
      if (lane < 16u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[i * kEpiStride + n_local] = r0[i];
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) s_epi[(32u + i) * kEpiStride + n_local] = r1[i];
      }
    }
    bar_sync_epilogue();
    // All tcgen05.mma (via mma_done_mbar) and tcgen05.ld (via bar_sync_epilogue) have completed;
    // release TMEM before GMEM stores so a co-resident PDL successor CTA can allocate immediately.
    if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);

    if constexpr (kSplitK) {
      const uint32_t row_w = tid >> 4;
      const uint32_t col4 = (tid & 15u) * 4u;
      if (full_n && ((p.N & 3u) == 0u) && ((n_base & 3u) == 0u)) {
        for (uint32_t row = row_w; row < kBN_M; row += 8u) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            float* dst = p.workspace +
                (uint64_t(sk) * uint64_t(p.M) + mg) * uint64_t(p.N) + n_base + col4;
            float4 fv = (num_tiles > 0u)
                ? *reinterpret_cast<const float4*>(s_epi + row * kEpiStride + col4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(dst) = fv;
          }
        }
      } else if (tid < kBM_N && n_base + tid < p.N) {
        for (uint32_t row = 0u; row < kBN_M; ++row) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            p.workspace[(uint64_t(sk) * uint64_t(p.M) + mg) * uint64_t(p.N) + n_base + tid] =
                (num_tiles > 0u) ? s_epi[row * kEpiStride + tid] : 0.0f;
          }
        }
      }
      pdl_launch_dependents();
    } else {
      if (vec_ok) {
        const uint32_t row_w = tid >> 3;
        const uint32_t n_col = (tid & 7u) * 8u;
#pragma unroll
        for (uint32_t ri = 0u; ri < kResIters; ++ri) {
          const uint32_t row = row_w + ri * 16u;
          if (row < kBN_M) {
            const uint32_t mg = m_base + row;
            if (mg < p.M) {
              const float* src = s_epi + row * kEpiStride + n_col;
              const float4 f0 = *reinterpret_cast<const float4*>(src);
              const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
              float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
              if (p.residual != nullptr) {
                add_bf16_u4_to_8f32(res_pref[ri], vals);
              }
              *reinterpret_cast<uint4*>(p.out + int64_t(mg) * p.out_row_stride + n_base + n_col) =
                  pack_8f32_to_bf16_u4(vals);
            }
          }
        }
      } else if (tid < kBM_N && n_base + tid < p.N) {
        for (uint32_t row = 0u; row < kBN_M; ++row) {
          const uint32_t mg = m_base + row;
          if (mg < p.M) {
            float val = (num_tiles > 0u) ? s_epi[row * kEpiStride + tid] : 0.0f;
            if (p.residual != nullptr) {
              val += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_base + tid]);
            }
            p.out[int64_t(mg) * p.out_row_stride + n_base + tid] = f32_to_bf16(val);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel Family 3B: `cta_group::1` 128_M x {64,96,128,192,256}_N (A x B^T)
// ---------------------------------------------------------------------------

template <uint32_t kBN_N, uint32_t kStages>
constexpr size_t smem_1cta_128m() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBN_N) * size_t(kBK) * 2u;
  constexpr size_t kEpi = 128u * 68u * sizeof(float);
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kDim>
__host__ __device__ constexpr uint32_t tmem_cols_128m() {
  if constexpr (kDim <= 64u) return 64u;
  else if constexpr (kDim <= 128u) return 128u;
  else return 256u;
}

template <uint32_t kBN_N, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void bf16_gemm_1cta_128m_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmParams p) {
  constexpr uint32_t kBM_M = 128u;
  constexpr uint32_t kTmemCols = tmem_cols_128m<kBN_N>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kBM_M >> 4) << 24);
  constexpr uint32_t kABytes = kBM_M * kBK * 2u;
  constexpr uint32_t kBBytes = kBN_N * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t n_base = blockIdx.x * kBN_N;
  const uint32_t m_base = blockIdx.y * kBM_M;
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
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid == 0u) mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        mbar_expect_tx_cta(&full_mbar[0], kStageStride);
        tma_1cta(pipe_base + kABytes, &tma_b, k0, static_cast<int32_t>(n_base), &full_mbar[0]);
        pdl_wait();
        tma_1cta(pipe_base, &tma_a, k0, static_cast<int32_t>(m_base), &full_mbar[0]);
      } else {
        pdl_wait();
      }
      const uint32_t warm_end = min_u32(num_tiles, kStages);
#pragma unroll 4
      for (uint32_t it = 1u; it < warm_end; ++it) {
        uint8_t* sa = pipe_base + it * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + it) * kBK);
        mbar_expect_tx_cta(&full_mbar[it], kStageStride);
        tma_1cta(sa, &tma_a, kc, static_cast<int32_t>(m_base), &full_mbar[it]);
        tma_1cta(sa + kABytes, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[it]);
      }
      uint32_t ep = 0u;
      uint32_t it = warm_end;
#pragma unroll 1
      for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) {
          mbar_wait_sleep_cta(&empty_mbar[s], ep);
          uint8_t* sa = pipe_base + s * kStageStride;
          const int32_t kc = static_cast<int32_t>((tile_begin + it + s) * kBK);
          mbar_expect_tx_cta(&full_mbar[s], kStageStride);
          tma_1cta(sa, &tma_a, kc, static_cast<int32_t>(m_base), &full_mbar[s]);
          tma_1cta(sa + kABytes, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[s]);
        }
        ep ^= 1u;
      }
      for (uint32_t s = 0u; it < num_tiles; ++it, ++s) {
        mbar_wait_sleep_cta(&empty_mbar[s], ep);
        uint8_t* sa = pipe_base + s * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + it) * kBK);
        mbar_expect_tx_cta(&full_mbar[s], kStageStride);
        tma_1cta(sa, &tma_a, kc, static_cast<int32_t>(m_base), &full_mbar[s]);
        tma_1cta(sa + kABytes, &tma_b, kc, static_cast<int32_t>(n_base), &full_mbar[s]);
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
      const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);
      auto do_stage = [&](uint32_t s, uint32_t fp, bool first_iter) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t da_lo = base_a + s * (kStageStride >> 4);
        const uint32_t db_lo = base_b + s * (kStageStride >> 4);
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_1cta<kIdesc>(
              tmem_base, pack_sw128_desc(da_lo + ks * 2u),
              pack_sw128_desc(db_lo + ks * 2u), (first_iter && ks == 0u) ? 0u : 1u);
        }
        tc_commit_1cta(&empty_mbar[s]);
      };
      uint32_t fp = 0u;
      uint32_t it = 0u;
      if (num_tiles >= kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, 0u, s == 0u);
        it = kStages;
        fp = 1u;
#pragma unroll 1
        for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
          for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, fp, false);
          fp ^= 1u;
        }
      }
      for (uint32_t s = 0u; it < num_tiles; ++it, ++s) {
        do_stage(s, fp, it == 0u);
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_sleep_cta(mma_done_mbar, 0u);
    tc_fence_after();
    if constexpr (!kSplitK) pdl_launch_dependents();
    float* s_epi = reinterpret_cast<float*>(pipe_base);
#pragma unroll
    for (uint32_t c = 0u; c < kBN_N / 64u; ++c) {
      float r0[32], r1[32];
      tc_ld_32x32b_x32(tmem_base + c * 64u, r0);
      tc_ld_32x32b_x32(tmem_base + c * 64u + 32u, r1);
      emit_tile64_coalesced<kSplitK>(s_epi, r0, r1, m_base, n_base + c * 64u, sk, num_tiles, p);
    }
    if constexpr ((kBN_N % 64u) == 32u) {
      constexpr uint32_t kRem = (kBN_N / 64u) * 64u;
      float r[32];
      tc_ld_32x32b_x32(tmem_base + kRem, r);
      emit_tile32_coalesced<kSplitK>(s_epi, r, m_base, n_base + kRem, sk, num_tiles, p);
    }
    if constexpr (kSplitK) pdl_launch_dependents();
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel Family 4: `cta_group::2` 256_M x {64,96,128,192,256}_N (A x B^T)
// ---------------------------------------------------------------------------

template <uint32_t kBN_N, uint32_t kStages>
constexpr size_t smem_2cta_256m() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBN_N / 2u) * size_t(kBK) * 2u;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_N, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void bf16_gemm_2cta_256m_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmParams p) {
  constexpr uint32_t kPairM = 256u;
  constexpr uint32_t kCtaM = 128u;
  constexpr uint32_t kCtaB = kBN_N / 2u;
  constexpr uint32_t kTmemCols = tmem_cols_128m<kBN_N>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kPairM >> 4) << 24);
  constexpr uint32_t kABytes = kCtaM * kBK * 2u;
  constexpr uint32_t kBBytes = kCtaB * kBK * 2u;
  constexpr uint32_t kStageStride = kABytes + kBBytes;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* mma_done_mbar = empty_mbar + kStages;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(mma_done_mbar + 1u);
  uint8_t* pipe_base = smem_raw + 1024u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t rank = cluster_rank();
  const uint32_t m_base = blockIdx.x * kCtaM;
  const uint32_t n_base = blockIdx.y * kBN_N;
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
  }
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 2u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid == 0u) mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  cluster_sync();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      const int32_t b_row = static_cast<int32_t>(n_base + rank * kCtaB);
      const int32_t a_row = static_cast<int32_t>(m_base);
      const uint32_t full0_base = mapa_rank0(full_mbar);
      if (num_tiles > 0u) {
        const int32_t k0 = static_cast<int32_t>(tile_begin * kBK);
        mbar_expect_tx_cluster(full0_base, kStageStride);
        tma_2cta(pipe_base + kABytes, &tma_b, k0, b_row, full0_base);
        pdl_wait();
        tma_2cta(pipe_base, &tma_a, k0, a_row, full0_base);
      } else {
        pdl_wait();
      }
      const uint32_t warm_end = min_u32(num_tiles, kStages);
#pragma unroll 4
      for (uint32_t it = 1u; it < warm_end; ++it) {
        uint8_t* sa = pipe_base + it * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + it) * kBK);
        const uint32_t full0 = full0_base + it * 8u;
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(sa, &tma_a, kc, a_row, full0);
        tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
      }
      uint32_t ep = 0u;
      uint32_t it = warm_end;
#pragma unroll 1
      for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) {
          mbar_wait_sleep_cta(&empty_mbar[s], ep);
          uint8_t* sa = pipe_base + s * kStageStride;
          const int32_t kc = static_cast<int32_t>((tile_begin + it + s) * kBK);
          const uint32_t full0 = full0_base + s * 8u;
          mbar_expect_tx_cluster(full0, kStageStride);
          tma_2cta(sa, &tma_a, kc, a_row, full0);
          tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
        }
        ep ^= 1u;
      }
      for (uint32_t s = 0u; it < num_tiles; ++it, ++s) {
        mbar_wait_sleep_cta(&empty_mbar[s], ep);
        uint8_t* sa = pipe_base + s * kStageStride;
        const int32_t kc = static_cast<int32_t>((tile_begin + it) * kBK);
        const uint32_t full0 = full0_base + s * 8u;
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(sa, &tma_a, kc, a_row, full0);
        tma_2cta(sa + kABytes, &tma_b, kc, b_row, full0);
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      const uint32_t base_a = make_sw128_desc_lo(to_shared(pipe_base));
      const uint32_t base_b = make_sw128_desc_lo(to_shared(pipe_base) + kABytes);
      auto do_stage = [&](uint32_t s, uint32_t fp, bool first_iter) {
        mbar_wait_sleep_cta(&full_mbar[s], fp);
        const uint32_t da_lo = base_a + s * (kStageStride >> 4);
        const uint32_t db_lo = base_b + s * (kStageStride >> 4);
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_2cta<kIdesc>(
              tmem_base, pack_sw128_desc(da_lo + ks * 2u),
              pack_sw128_desc(db_lo + ks * 2u), (first_iter && ks == 0u) ? 0u : 1u);
        }
        tc_commit_2cta(&empty_mbar[s]);
      };
      uint32_t fp = 0u;
      uint32_t it = 0u;
      if (num_tiles >= kStages) {
#pragma unroll
        for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, 0u, s == 0u);
        it = kStages;
        fp = 1u;
#pragma unroll 1
        for (; it + kStages <= num_tiles; it += kStages) {
#pragma unroll
          for (uint32_t s = 0u; s < kStages; ++s) do_stage(s, fp, false);
          fp ^= 1u;
        }
      }
      for (uint32_t s = 0u; it < num_tiles; ++it, ++s) {
        do_stage(s, fp, it == 0u);
      }
      tc_commit_2cta(mma_done_mbar);
    }
  } else {
    mbar_wait_sleep_cta(mma_done_mbar, 0u);
    tc_fence_after();
    if constexpr (!kSplitK) pdl_launch_dependents();
    float* s_epi = reinterpret_cast<float*>(pipe_base);
#pragma unroll
    for (uint32_t c = 0u; c < kBN_N / 64u; ++c) {
      float r0[32], r1[32];
      tc_ld_32x32b_x32(tmem_base + c * 64u, r0);
      tc_ld_32x32b_x32(tmem_base + c * 64u + 32u, r1);
      emit_tile64_coalesced<kSplitK>(s_epi, r0, r1, m_base, n_base + c * 64u, sk, num_tiles, p);
    }
    if constexpr ((kBN_N % 64u) == 32u) {
      constexpr uint32_t kRem = (kBN_N / 64u) * 64u;
      float r[32];
      tc_ld_32x32b_x32(tmem_base + kRem, r);
      emit_tile32_coalesced<kSplitK>(s_epi, r, m_base, n_base + kRem, sk, num_tiles, p);
    }
    if constexpr (kSplitK) pdl_launch_dependents();
  }

  cluster_sync();
  if (wid == 0u) tmem_dealloc_2cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Specialized Vectorized PDL Split-K Reduction Kernel (kStaticSk = 2, 3, 4, or 0)
//   Uses 8-element uint4 BF16 stores when N % 8 == 0, else 4-element uint2, else scalar.
// ---------------------------------------------------------------------------

template <uint32_t kStaticSk>
__global__ __launch_bounds__(256) void bf16_gemm_splitk_reduce_kernel(GemmParams p) {
  const uint32_t sk_cnt = (kStaticSk > 0u) ? kStaticSk : p.split_k;
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const bool contig = (p.M <= 1u || p.out_row_stride == int64_t(p.N)) &&
                      (p.residual == nullptr || p.M <= 1u || p.res_row_stride == int64_t(p.N));
  const bool vec8_ok = contig && ((p.N & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 15u) == 0u) &&
      (p.residual == nullptr || ((reinterpret_cast<uintptr_t>(p.residual) & 15u) == 0u));
  const bool vec4_ok = !vec8_ok && contig && ((p.N & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 7u) == 0u) &&
      (p.residual == nullptr || ((reinterpret_cast<uintptr_t>(p.residual) & 7u) == 0u));

  pdl_wait();

  if (vec8_ok) {
    const uint64_t total_v8 = total_elems >> 3;
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v8; idx += stride) {
      uint4 ru{};
      if (p.residual != nullptr) {
        ru = reinterpret_cast<const uint4*>(p.residual)[idx];
      }
      const float4* ws4 = reinterpret_cast<const float4*>(p.workspace) + (idx << 1);
      float4 a0 = ws4[0];
      float4 a1 = ws4[1];
      if constexpr (kStaticSk > 0u) {
#pragma unroll
        for (uint32_t s = 1u; s < kStaticSk; ++s) {
          const float4* sp = ws4 + uint64_t(s) * (total_v8 << 1);
          const float4 b0 = sp[0], b1 = sp[1];
          a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
          a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
        }
      } else {
        for (uint32_t s = 1u; s < sk_cnt; ++s) {
          const float4* sp = ws4 + uint64_t(s) * (total_v8 << 1);
          const float4 b0 = sp[0], b1 = sp[1];
          a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
          a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
        }
      }
      float vals[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      if (p.residual != nullptr) {
        add_bf16_u4_to_8f32(ru, vals);
      }
      reinterpret_cast<uint4*>(p.out)[idx] = pack_8f32_to_bf16_u4(vals);
    }
  } else if (vec4_ok) {
    const uint64_t total_v4 = total_elems >> 2;
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v4; idx += stride) {
      const float4* ws4 = reinterpret_cast<const float4*>(p.workspace) + idx;
      float4 acc = ws4[0];
      for (uint32_t s = 1u; s < sk_cnt; ++s) {
        const float4 v = ws4[uint64_t(s) * total_v4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      if (p.residual != nullptr) {
        const uint2 ru = reinterpret_cast<const uint2*>(p.residual)[idx];
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        acc.x += r0.x; acc.y += r0.y; acc.z += r1.x; acc.w += r1.y;
      }
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
      uint2 ou;
      ou.x = *reinterpret_cast<const uint32_t*>(&o0);
      ou.y = *reinterpret_cast<const uint32_t*>(&o1);
      reinterpret_cast<uint2*>(p.out)[idx] = ou;
    }
  } else {
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += stride) {
      float acc = p.workspace[idx];
      for (uint32_t s = 1u; s < sk_cnt; ++s) {
        acc += p.workspace[uint64_t(s) * total_elems + idx];
      }
      const uint32_t m = static_cast<uint32_t>(idx / p.N);
      const uint32_t n = static_cast<uint32_t>(idx - uint64_t(m) * p.N);
      if (p.residual != nullptr) {
        acc += bf16_to_f32(p.residual[int64_t(m) * p.res_row_stride + n]);
      }
      p.out[int64_t(m) * p.out_row_stride + n] = f32_to_bf16(acc);
    }
  }
  pdl_launch_dependents();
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
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, int64_t row_stride_elems,
    uint32_t box_rows,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(row_stride_elems * 2ll)};
  const cuuint32_t box[2] = {kBK, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, l2_promo,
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

inline void launch_splitk_reduce(const GemmParams& p, uint32_t sm_count, cudaStream_t stream) {
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const uint64_t work_items =
      ((p.N & 7u) == 0u) ? (total_elems >> 3) : (((p.N & 3u) == 0u) ? (total_elems >> 2) : total_elems);
  const uint32_t blocks = static_cast<uint32_t>(
      min_u32(static_cast<uint32_t>((work_items + 255ull) / 256ull), 4u * sm_count));
  cudaLaunchConfig_t rcfg{};
  rcfg.gridDim = dim3(blocks > 0u ? blocks : 1u, 1u, 1u);
  rcfg.blockDim = dim3(256u, 1u, 1u);
  rcfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  rcfg.attrs = &attr;
  rcfg.numAttrs = 1;
  switch (p.split_k) {
    case 2u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel<2u>, p)); return;
    case 3u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel<3u>, p)); return;
    case 4u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel<4u>, p)); return;
    case 5u: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel<5u>, p)); return;
    default: TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel<0u>, p)); return;
  }
}

inline uint32_t compute_wave_split_k(
    uint64_t ctas_xy, uint32_t M, uint32_t N, uint32_t K, uint32_t sm_count, uint64_t max_waves) {
  (void)N;
  const uint32_t total_k_tiles = div_ceil_u32(K, kBK);
  if (total_k_tiles < 6u || ctas_xy >= uint64_t(sm_count)) return 1u;
  const uint32_t max_sk = min_u32(kMaxSplitK, total_k_tiles / 3u);
  if (max_sk < 2u) return 1u;

  const double base_util = double(ctas_xy) / double(sm_count);
  if (base_util >= 0.72) return 1u;

  uint32_t best_sk = 1u;
  double best_score = 1.0 / base_util;
  const double reduce_pen = 0.08 + 1.5 * (double(M) / double(K));

  for (uint32_t sk = 2u; sk <= max_sk; ++sk) {
    const uint64_t tot = ctas_xy * uint64_t(sk);
    const uint64_t waves = (tot + uint64_t(sm_count) - 1ull) / uint64_t(sm_count);
    if (waves > max_waves) continue;
    const double util = double(tot) / double(waves * uint64_t(sm_count));
    const double score = (1.0 / util) + reduce_pen * (1.0 + 0.04 * double(sk)) + 0.04 * double(waves - 1ull);
    if (score < best_score) {
      best_score = score;
      best_sk = sk;
    }
  }
  return best_sk;
}

// --- Launchers ---

template <uint32_t kM, uint32_t kOut, uint32_t kThreads>
inline void launch_gemv_impl(
    const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(div_ceil_u32(p.N, kOut), 1u, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, bf16_skinny_gemv_kernel<kM, kOut, kThreads>, a_ptr, b_ptr, a_stride, p));
}

template <uint32_t kM>
inline void launch_gemv_for_m(
    const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, uint32_t sm_count, cudaStream_t stream) {
  if (p.N >= 4u * sm_count) {
    if (p.K >= 2048u && (p.K % 1024u) == 0u) {
      launch_gemv_impl<kM, 4u, 128u>(a_ptr, b_ptr, a_stride, p, stream);
    } else if ((p.K % 768u) == 0u && p.K >= 768u) {
      launch_gemv_impl<kM, 4u, 96u>(a_ptr, b_ptr, a_stride, p, stream);
    } else {
      launch_gemv_impl<kM, 4u, 64u>(a_ptr, b_ptr, a_stride, p, stream);
    }
  } else if (p.N >= 2u * sm_count) {
    if (p.K >= 2048u) {
      launch_gemv_impl<kM, 2u, 128u>(a_ptr, b_ptr, a_stride, p, stream);
    } else {
      launch_gemv_impl<kM, 2u, 64u>(a_ptr, b_ptr, a_stride, p, stream);
    }
  } else {
    if (p.K >= 2048u) {
      launch_gemv_impl<kM, 1u, 256u>(a_ptr, b_ptr, a_stride, p, stream);
    } else {
      launch_gemv_impl<kM, 1u, 128u>(a_ptr, b_ptr, a_stride, p, stream);
    }
  }
}

template <uint32_t kTileM, uint32_t kTileK, uint32_t kStages, uint32_t kBit>
inline void launch_warp_splitk(
    int dev_id, const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, cudaStream_t stream) {
  constexpr size_t kSmem = smem_warp_splitk<16u, kTileM, kTileK, kStages>();
  auto kfn = bf16_warp_splitk_mma_kernel<16u, kTileM, kTileK, kStages>;
  ensure_dynamic_smem<kBit>(dev_id, kfn, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(div_ceil_u32(p.N, 16u), div_ceil_u32(p.M, kTileM), 1u);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, a_ptr, b_ptr, a_stride, p));
}

template <uint32_t kBN_M, uint32_t kStages, uint32_t kChunk, uint32_t kBitBase>
inline void launch_1cta_64n(
    int dev_id, const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, 64u);
  const uint32_t gy = div_ceil_u32(p.M, kBN_M);
  const int64_t safe_a = (p.M > 1u) ? a_stride : int64_t(p.K);
  const CUtensorMap tma_b = make_bf16_tma_2d(
      b_ptr, p.K, p.N, int64_t(p.K), 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap tma_a = make_bf16_tma_2d(
      a_ptr, p.K, p.M, safe_a, kBN_M, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

  constexpr size_t kSmem = smem_1cta_64n<kBN_M, kStages>();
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
    auto kfn = bf16_gemm_1cta_64n_kernel<kBN_M, kStages, kChunk, 2u, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = bf16_gemm_1cta_64n_kernel<kBN_M, kStages, kChunk, 2u, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a, p));
  }
}

template <uint32_t kBN_N, uint32_t kStages, uint32_t kBitBase>
inline void launch_1cta_128m(
    int dev_id, const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, kBN_N);
  const uint32_t gy = div_ceil_u32(p.M, 128u);
  const int64_t safe_a = (p.M > 1u) ? a_stride : int64_t(p.K);
  const CUtensorMap tma_a = make_bf16_tma_2d(a_ptr, p.K, p.M, safe_a, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, int64_t(p.K), kBN_N);
  constexpr size_t kSmem = smem_1cta_128m<kBN_N, kStages>();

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
    auto kfn = bf16_gemm_1cta_128m_kernel<kBN_N, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = bf16_gemm_1cta_128m_kernel<kBN_N, kStages, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, p));
  }
}

template <uint32_t kBN_N, uint32_t kStages, uint32_t kBitBase>
inline void launch_2cta_256m(
    int dev_id, const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.M, 256u) * 2u;
  const uint32_t gy = div_ceil_u32(p.N, kBN_N);
  const int64_t safe_a = (p.M > 1u) ? a_stride : int64_t(p.K);
  const CUtensorMap tma_a = make_bf16_tma_2d(a_ptr, p.K, p.M, safe_a, 128u);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, int64_t(p.K), kBN_N / 2u);
  constexpr size_t kSmem = smem_2cta_256m<kBN_N, kStages>();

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
    auto kfn = bf16_gemm_2cta_256m_kernel<kBN_N, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = bf16_gemm_2cta_256m_kernel<kBN_N, kStages, false>;
    ensure_dynamic_smem<kBitBase>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_a, tma_b, p));
  }
}

struct LargeTileChoice {
  bool is_2cta;
  uint32_t bn_n;
};

inline LargeTileChoice select_large_tile(uint32_t M, uint32_t N, uint32_t sm_count) {
  LargeTileChoice best{false, 128u};
  double best_cost = 1e30;
  auto consider = [&](bool is_2cta, uint32_t bn_n) {
    const uint32_t tm = is_2cta ? 256u : 128u;
    const uint32_t gm = div_ceil_u32(M, tm);
    const uint32_t gn = div_ceil_u32(N, bn_n);
    const uint32_t ctas = gm * gn * (is_2cta ? 2u : 1u);
    const uint32_t waves = div_ceil_u32(ctas, sm_count);
    const double area_per_cta = (double(tm) * double(bn_n)) / (is_2cta ? 2.0 : 1.0);
    const double util = double(ctas) / double(waves * sm_count);
    const double underfill = (util < 0.75) ? (1.0 + 0.40 * (0.75 - util)) : 1.0;
    const double wave_pen = 1.0 + 0.08 * double(waves - 1u);
    const double bonus = is_2cta ? ((bn_n >= 128u) ? 1.15 : 1.08) : 1.00;
    const double cost = double(waves) * area_per_cta * underfill * wave_pen / bonus;
    if (cost < best_cost) {
      best_cost = cost;
      best = {is_2cta, bn_n};
    }
  };
  constexpr uint32_t kCands[5] = {64u, 96u, 128u, 192u, 256u};
  for (uint32_t bn : kCands) consider(false, bn);
  if (M > 128u) {
    for (uint32_t bn : kCands) consider(true, bn);
  }
  return best;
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

void RunSkinnyBf16Gemm(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace,
    int32_t has_residual) {
  TVM_FFI_ICHECK_EQ(a.device().device_type, kDLCUDA);
  const int dev_id = a.device().device_id;
  TVM_FFI_ICHECK_EQ(b.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(b.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(workspace.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(workspace.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(a) && is_bf16(b) && is_bf16(out));
  TVM_FFI_ICHECK(is_fp32(workspace) && workspace.ndim() == 1 && workspace.IsContiguous());
  TVM_FFI_ICHECK_EQ(a.ndim(), 2);
  TVM_FFI_ICHECK_EQ(b.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);

  const int64_t M64 = a.size(0);
  const int64_t K64 = a.size(1);
  const int64_t N64 = b.size(0);

  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_GT(N64, 0);
  TVM_FFI_ICHECK_GT(K64, 0);
  TVM_FFI_ICHECK_LE(M64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_LE(N64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_LE(K64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_EQ(K64 & 7, 0);
  TVM_FFI_ICHECK_EQ(b.size(1), K64);
  TVM_FFI_ICHECK_EQ(out.size(0), M64);
  TVM_FFI_ICHECK_EQ(out.size(1), N64);

  TVM_FFI_ICHECK_EQ(a.stride(1), 1);
  TVM_FFI_ICHECK(M64 <= 1 || (a.stride(0) >= 0 && (a.stride(0) & 7) == 0));
  TVM_FFI_ICHECK(b.IsContiguous());
  TVM_FFI_ICHECK_EQ(out.stride(1), 1);
  TVM_FFI_ICHECK(M64 <= 1 || out.stride(0) >= N64);

  if (has_residual != 0) {
    TVM_FFI_ICHECK_EQ(residual.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(residual.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(residual));
    TVM_FFI_ICHECK_EQ(residual.ndim(), 2);
    TVM_FFI_ICHECK_EQ(residual.size(0), M64);
    TVM_FFI_ICHECK_EQ(residual.size(1), N64);
    TVM_FFI_ICHECK_EQ(residual.stride(1), 1);
    TVM_FFI_ICHECK(M64 <= 1 || residual.stride(0) >= 0);
  }

  if (M64 == 0) return;

  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) & uintptr_t(15)) == uintptr_t(0));
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(b.data_ptr()) & uintptr_t(15)) == uintptr_t(0));

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t K = static_cast<uint32_t>(K64);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  GemmParams p{};
  p.residual =
      (has_residual != 0) ? static_cast<const __nv_bfloat16*>(residual.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.workspace = static_cast<float*>(workspace.data_ptr());
  p.res_row_stride = (has_residual != 0) ? residual.stride(0) : 0;
  p.out_row_stride = out.stride(0);
  p.M = M;
  p.N = N;
  p.K = K;
  p.split_k = 1u;

  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* b_ptr = static_cast<const __nv_bfloat16*>(b.data_ptr());
  const int64_t a_stride = (M > 1u) ? a.stride(0) : int64_t(K);

  // Regime 1: M <= 4 -> SM100 register-FMA skinny GEMV (1 kernel, zero workspace).
  if (M <= 4u) {
    if (M == 1u) launch_gemv_for_m<1u>(a_ptr, b_ptr, a_stride, p, sm_count, stream);
    else if (M == 2u) launch_gemv_for_m<2u>(a_ptr, b_ptr, a_stride, p, sm_count, stream);
    else if (M == 3u) launch_gemv_for_m<3u>(a_ptr, b_ptr, a_stride, p, sm_count, stream);
    else launch_gemv_for_m<4u>(a_ptr, b_ptr, a_stride, p, sm_count, stream);
    return;
  }

  // Regime 2: 5 <= M <= 16 when 16-row N tiles fill 50%..100% of SMs in 1 single wave
  //   (e.g. N in [1184..2368] on 148-SM B300): deep 12-16 stage 1-kernel warp split-K MMA!
  if (M <= 16u) {
    const uint32_t ctas16 = div_ceil_u32(N, 16u);
    const uint32_t min_ctas16 = (sm_count / 2u) > 1u ? (sm_count / 2u) : 1u;
    if (ctas16 >= min_ctas16 && ctas16 <= sm_count) {
      const bool use_k256 = (K >= 256u) && ((K % 256u) == 0u || K >= 1024u);
      if (M <= 8u) {
        if (use_k256) launch_warp_splitk<8u, 256u, 16u, 0u>(dev_id, a_ptr, b_ptr, a_stride, p, stream);
        else          launch_warp_splitk<8u, 128u, 16u, 1u>(dev_id, a_ptr, b_ptr, a_stride, p, stream);
      } else {
        if (use_k256) launch_warp_splitk<16u, 256u, 12u, 2u>(dev_id, a_ptr, b_ptr, a_stride, p, stream);
        else          launch_warp_splitk<16u, 128u, 16u, 3u>(dev_id, a_ptr, b_ptr, a_stride, p, stream);
      }
      return;
    }
  }

  // Regime 3: M <= 64 -> 2-CTA/SM co-resident stage-unrolled `cta_group::1` tcgen05 64_N x {8..64}_M
  //   (<= 109 KiB SMEM & <= 168 regs/thr -> enables 2-CTA/SM PDL overlap AND multi-wave Split-K!).
  if (M <= 64u) {
    const uint64_t ctas_xy = uint64_t(div_ceil_u32(N, 64u));
    p.split_k = compute_wave_split_k(ctas_xy, M, N, K, sm_count, 2ull);
    if (p.split_k > 1u) {
      TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
    }
    if (M <= 8u) {
      launch_1cta_64n<8u, 12u, 6u, 4u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else if (M <= 16u) {
      launch_1cta_64n<16u, 10u, 5u, 6u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else if (M <= 32u) {
      launch_1cta_64n<32u, 8u, 8u, 8u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else {
      launch_1cta_64n<64u, 6u, 6u, 10u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    }
    return;
  }

  // Regime 4: M > 64 -> Pure geometric selector across stage-unrolled 1-CTA 128_M & 2-CTA 256_M.
  const LargeTileChoice choice = select_large_tile(M, N, sm_count);
  if (!choice.is_2cta) {
    const uint64_t ctas_xy =
        uint64_t(div_ceil_u32(N, choice.bn_n)) * uint64_t(div_ceil_u32(M, 128u));
    p.split_k = compute_wave_split_k(ctas_xy, M, N, K, sm_count, 1ull);
    if (p.split_k > 1u) {
      TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
    }
    switch (choice.bn_n) {
      case 64u:  launch_1cta_128m<64u, 8u, 16u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
      case 96u:  launch_1cta_128m<96u, 7u, 18u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
      case 128u: launch_1cta_128m<128u, 6u, 20u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
      case 192u: launch_1cta_128m<192u, 5u, 22u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
      default:   launch_1cta_128m<256u, 4u, 24u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
    }
  }

  const uint64_t ctas_xy =
      uint64_t(div_ceil_u32(N, choice.bn_n)) * uint64_t(div_ceil_u32(M, 256u) * 2u);
  p.split_k = compute_wave_split_k(ctas_xy, M, N, K, sm_count, 1ull);
  if (p.split_k > 1u) {
    TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
  }
  switch (choice.bn_n) {
    case 64u:  launch_2cta_256m<64u, 8u, 26u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
    case 96u:  launch_2cta_256m<96u, 8u, 28u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
    case 128u: launch_2cta_256m<128u, 8u, 30u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
    case 192u: launch_2cta_256m<192u, 7u, 32u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
    default:   launch_2cta_256m<256u, 6u, 34u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream); return;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSkinnyBf16Gemm);
