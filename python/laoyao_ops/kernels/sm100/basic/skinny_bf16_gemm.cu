// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Dense BF16 GEMM (`skinny_bf16_gemm`):
//   Computes FP32-accumulated BF16 GEMM with optional fused residual add:
//     out = bf16(a.float() @ b.float().T + residual.float())   [residual != nullptr]
//     out = bf16(a.float() @ b.float().T)                      [residual == nullptr]
//
// Zero shape-specific kernels (NO M==1 / N==7168 / K==3584 whitelists):
//   Pure geometric SM103 `tcgen05.mma.kind::f16` + 2D TMA dispatch across dynamic (M, N, K):
//     1. M <= 64  : `cta_group::1` 64_N x {8,16,32,64}_M (12-16 stage pipeline, L2::evict_first B)
//     2. 64<M<=128: `cta_group::1` 128_M x 64_N (full 128 datapaths, zero-SMEM direct-reg epilogue)
//     3. M > 128  : `cta_group::2` 256_M x {64,96,128,192,256}_N (full 128 datapaths/SM, half B
//                   TMA per CTA, zero-SMEM direct-reg 128-bit uint4 epilogue, single-wave sizing)
//   + Fast PDL-pipelined parallel vectorized Split-K reduction across all SMs ONLY when the 2D
//     tile grid under-fills the GPU (e.g. narrow N=144/256/1536), zero cudaMemsetAsync.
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

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cluster(uint32_t bar_addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
               :: "r"(bar_addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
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

__device__ __forceinline__ void tma_1cta(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_1cta_evict(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], pol;\n\t"
      "}"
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

__device__ __forceinline__ void tma_2cta_evict(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint32_t bar_cluster_addr) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], pol;\n\t"
      "}"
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

// K-major 128B swizzle SMEM descriptor (SBO = 1024B = 64 * 16B, LBO = 1, ver = 1, swizzle = 2).
__device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | kStatic;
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

// Coalesced 128-row x 64-col epilogue for row-major TMEM (A x B^T layout: tid -> M-row).
// Reuses pipe_base (128 x 68 floats = 34.8 KiB, zero extra SMEM): 16 rows x 8 threads/row
// -> 8 x uint4 = 64 BF16 = 128B FULL CACHELINE coalesced writes & half the CTA barriers!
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
  constexpr uint32_t kRowStride = 68u;  // 68 floats = 272B (16B aligned & bank-conflict-free)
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
    // 128 threads -> 8 rows x 16 threads/row (16 x float4 = 64 floats = 256B coalesced!).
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
      // 128 threads -> 16 rows x 8 threads/row (8 x uint4 = 64 BF16 = 128B full cacheline!).
      const uint32_t row_w = tid >> 3;        // 0..15
      const uint32_t col8 = (tid & 7u) * 8u;  // 0, 8, ..., 56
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

// Coalesced 128-row x 32-col epilogue for row-major TMEM (remainder when kBN_N % 64 == 32).
// Reuses pipe_base (128 x 36 floats = 18 KiB, zero extra SMEM) to transpose thread mapping from
// 128 rows x 1 thread (uncoalesced stride=N) -> 32 rows x 4 threads (64B/row coalesced uint4/float4!).
template <bool kSplitK>
__device__ __forceinline__ void emit_tile32_coalesced(
    float* __restrict__ s_epi,
    const float (&r)[32],
    uint32_t m_base,
    uint32_t n_col_base,
    uint32_t sk,
    uint32_t num_tiles,
    const GemmParams& p) {
  constexpr uint32_t kRowStride = 36u;  // 36 floats = 144B (16B aligned & bank-conflict-free)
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
    // 128 threads -> 16 rows in parallel x 8 threads/row (8 x float4 = 32 floats = 128B coalesced!).
    const uint32_t row_w = tid >> 3;           // 0..15
    const uint32_t col4 = (tid & 7u) * 4u;     // 0, 4, ..., 28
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
      // 128 threads -> 32 rows in parallel x 4 threads/row (4 x uint4 = 32 BF16 = 64B coalesced!).
      // Issue all 4 residual loads upfront to hide L2/HBM latency across all 4 row iterations.
      const uint32_t row_w = tid >> 2;        // 0..31
      const uint32_t col8 = (tid & 3u) * 8u;  // 0, 8, 16, 24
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
      // Coalesced scalar fallback: 32 threads/row x 4 rows in parallel.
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
// Kernel 1: M <= 64 -> `cta_group::1` 64_N x {8,16,32,64}_M (12-16 stage deep TMA)
//   B is M_mma=64 (112 tiles for N=7168 -> 1 wave, zero Split-K!).
//   TMEM M_mma=64 layout (verified on SM103): warp w, lane l in 0..15 holds n_local = w*16 + l.
// ---------------------------------------------------------------------------

template <uint32_t kBN_M, uint32_t kStages>
constexpr size_t smem_1cta_64n() {
  constexpr size_t kPipe = size_t(kStages) * size_t(64u + kBN_M) * size_t(kBK) * 2u;
  constexpr size_t kEpi = size_t(kBN_M) * 68u * sizeof(float);  // stride=68 (16B aligned, no bank conflicts)
  constexpr size_t kData = kPipe > kEpi ? kPipe : kEpi;
  return 1024u + ((kData + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_M, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void bf16_gemm_1cta_64n_kernel(
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_a,
    GemmParams p) {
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
      pdl_wait();
      uint32_t stage = 0u;
      uint32_t empty_parity = 1u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[stage], empty_parity);
        uint8_t* s_b = pipe_base + stage * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        mbar_expect_tx_cta(&full_mbar[stage], kStageStride);
        if (gridDim.y == 1u) {
          tma_1cta_evict(s_b, &tma_b, k_coord, static_cast<int32_t>(n_base), &full_mbar[stage]);
        } else {
          tma_1cta(s_b, &tma_b, k_coord, static_cast<int32_t>(n_base), &full_mbar[stage]);
        }
        tma_1cta(s_b + kBBytes, &tma_a, k_coord, static_cast<int32_t>(m_base), &full_mbar[stage]);
        if (++stage == kStages) { stage = 0u; empty_parity ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t stage = 0u;
      uint32_t full_parity = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[stage], full_parity);
        const uint32_t s_b_addr = to_shared(pipe_base + stage * kStageStride);
        const uint32_t s_a_addr = s_b_addr + kBBytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_1cta<kIdesc>(
              tmem_base, make_sw128_desc(s_b_addr + ks * 32u),
              make_sw128_desc(s_a_addr + ks * 32u), (iter == 0u && ks == 0u) ? 0u : 1u);
        }
        tc_commit_1cta(&empty_mbar[stage]);
        if (++stage == kStages) { stage = 0u; full_parity ^= 1u; }
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_cta(mma_done_mbar, 0u);
    tc_fence_after();
    if constexpr (!kSplitK) pdl_launch_dependents();

    float* s_epi = reinterpret_cast<float*>(pipe_base);
    const uint32_t lane = tid & 31u;
    const uint32_t n_local = (wid << 4) | (lane & 15u);  // 0..63 for lane < 16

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

    // 128 threads -> 16 rows in parallel x 8 threads/row (8 x 8 BF16 = 64 cols) when vectorized.
    if constexpr (kSplitK) {
      // 128 threads -> 8 rows in parallel x 16 threads/row (16 x float4 = 64 floats).
      const uint32_t row_w = tid >> 4;
      const uint32_t col4 = (tid & 15u) * 4u;
      const bool full_n = (n_base + kBM_N <= p.N);
      if (full_n && ((p.N & 3u) == 0u) && ((n_base & 3u) == 0u)) {
        for (uint32_t r = row_w; r < kBN_M; r += 8u) {
          const uint32_t mg = m_base + r;
          if (mg < p.M) {
            float* dst = p.workspace + (uint64_t(sk) * uint64_t(p.M) + mg) * uint64_t(p.N) + n_base + col4;
            float4 fv = (num_tiles > 0u) ? *reinterpret_cast<const float4*>(s_epi + r * kEpiStride + col4)
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(dst) = fv;
          }
        }
      } else if (tid < kBM_N && n_base + tid < p.N) {
        for (uint32_t r = 0u; r < kBN_M; ++r) {
          const uint32_t mg = m_base + r;
          if (mg < p.M) {
            p.workspace[(uint64_t(sk) * uint64_t(p.M) + mg) * uint64_t(p.N) + n_base + tid] =
                (num_tiles > 0u) ? s_epi[r * kEpiStride + tid] : 0.0f;
          }
        }
      }
      pdl_launch_dependents();
    } else {
      const bool full_n = (n_base + kBM_N <= p.N);
      const bool vec_ok = full_n &&
          ((reinterpret_cast<uintptr_t>(p.out + n_base) & 15u) == 0u) &&
          (p.M <= 1u || ((p.out_row_stride & 7) == 0)) &&
          (p.residual == nullptr ||
           (((reinterpret_cast<uintptr_t>(p.residual + n_base) & 15u) == 0u) &&
            (p.M <= 1u || ((p.res_row_stride & 7) == 0))));
      if (vec_ok) {
        const uint32_t row_w = tid >> 3;          // 0..15
        const uint32_t n_col = (tid & 7u) * 8u;   // 0, 8, ..., 56
        for (uint32_t r = row_w; r < kBN_M; r += 16u) {
          const uint32_t mg = m_base + r;
          if (mg < p.M) {
            const float* src = s_epi + r * kEpiStride + n_col;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
            float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.residual != nullptr) {
              const uint4 ru = *reinterpret_cast<const uint4*>(
                  p.residual + int64_t(mg) * p.res_row_stride + n_base + n_col);
              add_bf16_u4_to_8f32(ru, vals);
            }
            *reinterpret_cast<uint4*>(p.out + int64_t(mg) * p.out_row_stride + n_base + n_col) =
                pack_8f32_to_bf16_u4(vals);
          }
        }
      } else if (tid < kBM_N && n_base + tid < p.N) {
        for (uint32_t r = 0u; r < kBN_M; ++r) {
          const uint32_t mg = m_base + r;
          if (mg < p.M) {
            float val = (num_tiles > 0u) ? s_epi[r * kEpiStride + tid] : 0.0f;
            if (p.residual != nullptr) {
              val += bf16_to_f32(p.residual[int64_t(mg) * p.res_row_stride + n_base + tid]);
            }
            p.out[int64_t(mg) * p.out_row_stride + n_base + tid] = f32_to_bf16(val);
          }
        }
      }
    }
  }

  __syncthreads();
  if (wid == 0u) tmem_dealloc_1cta<kTmemCols>(tmem_base);
}

// ---------------------------------------------------------------------------
// Kernel 2: 64 < M <= 128 -> `cta_group::1` 128_M x 64_N (A x B^T row-major TMEM!)
//   Full 128 Tensor Core datapaths, 8 stages, zero-SMEM direct-register epilogue!
// ---------------------------------------------------------------------------

template <uint32_t kBN_N, uint32_t kStages>
constexpr size_t smem_1cta_128m() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBN_N) * size_t(kBK) * 2u;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_N, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void bf16_gemm_1cta_128m_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmParams p) {
  constexpr uint32_t kBM_M = 128u;
  constexpr uint32_t kTmemCols = (kBN_N <= 64u) ? 64u : 128u;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kBM_M >> 4) << 24);
  constexpr uint32_t kABytes = kBM_M * kBK * 2u;  // 16384 B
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
      pdl_wait();
      uint32_t stage = 0u;
      uint32_t empty_parity = 1u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[stage], empty_parity);
        uint8_t* s_a = pipe_base + stage * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        mbar_expect_tx_cta(&full_mbar[stage], kStageStride);
        tma_1cta(s_a, &tma_a, k_coord, static_cast<int32_t>(m_base), &full_mbar[stage]);
        if (gridDim.y == 1u) {
          tma_1cta_evict(s_a + kABytes, &tma_b, k_coord, static_cast<int32_t>(n_base), &full_mbar[stage]);
        } else {
          tma_1cta(s_a + kABytes, &tma_b, k_coord, static_cast<int32_t>(n_base), &full_mbar[stage]);
        }
        if (++stage == kStages) { stage = 0u; empty_parity ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one()) {
      uint32_t stage = 0u;
      uint32_t full_parity = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[stage], full_parity);
        const uint32_t s_a_addr = to_shared(pipe_base + stage * kStageStride);
        const uint32_t s_b_addr = s_a_addr + kABytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_1cta<kIdesc>(
              tmem_base, make_sw128_desc(s_a_addr + ks * 32u),
              make_sw128_desc(s_b_addr + ks * 32u), (iter == 0u && ks == 0u) ? 0u : 1u);
        }
        tc_commit_1cta(&empty_mbar[stage]);
        if (++stage == kStages) { stage = 0u; full_parity ^= 1u; }
      }
      tc_commit_1cta(mma_done_mbar);
    }
  } else {
    mbar_wait_cta(mma_done_mbar, 0u);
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
// Kernel 3: M > 128 -> `cta_group::2` 256_M x {64,96,128,192,256}_N (A x B^T!)
//   Cluster dim = (1, 2, 1): CTA 0 holds A[0..127] + B[0..BN/2], CTA 1 holds A[128..255] + B[BN/2..BN].
//   Full 128 Tensor Core datapaths per SM, HALF B TMA per CTA, ZERO SMEM epilogue transpose!
// ---------------------------------------------------------------------------

template <uint32_t kBN_N, uint32_t kStages>
constexpr size_t smem_2cta_256m() {
  constexpr size_t kPipe = size_t(kStages) * size_t(128u + kBN_N / 2u) * size_t(kBK) * 2u;
  return 1024u + ((kPipe + 1023u) & ~size_t(1023u));
}

template <uint32_t kBN_N>
__host__ __device__ constexpr uint32_t tmem_cols_2cta() {
  if constexpr (kBN_N <= 64u) return 64u;
  else if constexpr (kBN_N <= 128u) return 128u;
  else return 256u;
}

template <uint32_t kBN_N, uint32_t kStages, bool kSplitK>
__global__ __launch_bounds__(192, 1) void bf16_gemm_2cta_256m_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    GemmParams p) {
  constexpr uint32_t kPairM = 256u;
  constexpr uint32_t kCtaM = 128u;
  constexpr uint32_t kCtaB = kBN_N / 2u;
  constexpr uint32_t kTmemCols = tmem_cols_2cta<kBN_N>();
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBN_N >> 3) << 17) | ((kPairM >> 4) << 24);
  constexpr uint32_t kABytes = kCtaM * kBK * 2u;  // 16384 B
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
  const uint32_t m_base = blockIdx.x * kCtaM;  // gridDim.x = 2 * grid_m_pairs -> pair*256 + rank*128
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
  if (tid == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&full_mbar[s], 2u);
      mbar_init(&empty_mbar[s], 1u);
    }
    mbar_init(mma_done_mbar, 1u);
    fence_barrier_init();
  }
  cluster_sync();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == 4u) {
    if (elect_one()) {
      pdl_wait();
      uint32_t stage = 0u;
      uint32_t empty_parity = 1u;
      const int32_t b_row = static_cast<int32_t>(n_base + rank * kCtaB);
      const int32_t a_row = static_cast<int32_t>(m_base);
      const bool evict_b = (gridDim.x == 2u);
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        if (iter >= kStages) mbar_wait_cta(&empty_mbar[stage], empty_parity);
        uint8_t* s_a = pipe_base + stage * kStageStride;
        const int32_t k_coord = static_cast<int32_t>((tile_begin + iter) * kBK);
        const uint32_t full0 = mapa_rank0(&full_mbar[stage]);
        mbar_expect_tx_cluster(full0, kStageStride);
        tma_2cta(s_a, &tma_a, k_coord, a_row, full0);
        if (evict_b) {
          tma_2cta_evict(s_a + kABytes, &tma_b, k_coord, b_row, full0);
        } else {
          tma_2cta(s_a + kABytes, &tma_b, k_coord, b_row, full0);
        }
        if (++stage == kStages) { stage = 0u; empty_parity ^= 1u; }
      }
    }
  } else if (wid == 5u) {
    if (elect_one() && rank == 0u) {
      uint32_t stage = 0u;
      uint32_t full_parity = 0u;
      for (uint32_t iter = 0u; iter < num_tiles; ++iter) {
        mbar_wait_cta(&full_mbar[stage], full_parity);
        const uint32_t s_a_addr = to_shared(pipe_base + stage * kStageStride);
        const uint32_t s_b_addr = s_a_addr + kABytes;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          tc_umma_2cta<kIdesc>(
              tmem_base, make_sw128_desc(s_a_addr + ks * 32u),
              make_sw128_desc(s_b_addr + ks * 32u), (iter == 0u && ks == 0u) ? 0u : 1u);
        }
        tc_commit_2cta(&empty_mbar[stage]);
        if (++stage == kStages) { stage = 0u; full_parity ^= 1u; }
      }
      tc_commit_2cta(mma_done_mbar);
    }
  } else {
    mbar_wait_cta(mma_done_mbar, 0u);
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
// Fast Parallel Vectorized Split-K Reduction Kernel (PDL-pipelined across all SMs)
//   Reduces workspace[split_k, M, N] FP32 -> out[M, N] BF16 (+ optional residual)
//   using 128-bit float4 loads when contiguous & N%4==0, else coalesced scalar.
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void bf16_gemm_splitk_reduce_kernel(GemmParams p) {
  const uint64_t total_elems = uint64_t(p.M) * uint64_t(p.N);
  const bool vec_ok = ((p.N & 3u) == 0u) &&
      (p.M <= 1u || p.out_row_stride == int64_t(p.N)) &&
      ((reinterpret_cast<uintptr_t>(p.out) & 7u) == 0u) &&
      (p.residual == nullptr ||
       ((p.M <= 1u || p.res_row_stride == int64_t(p.N)) &&
        ((reinterpret_cast<uintptr_t>(p.residual) & 7u) == 0u)));

  pdl_wait();

  if (vec_ok) {
    const uint64_t total_v4 = total_elems >> 2;
    const uint64_t stride = uint64_t(gridDim.x) * uint64_t(blockDim.x);
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v4; idx += stride) {
      const float4* ws4 = reinterpret_cast<const float4*>(p.workspace) + idx;
      float4 acc = ws4[0];
      for (uint32_t s = 1u; s < p.split_k; ++s) {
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
      for (uint32_t s = 1u; s < p.split_k; ++s) {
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
// Host Helpers: TMA Encoding, SMEM Opt-In, Pure Geometric Launch Dispatch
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
  const uint64_t work_items = ((p.N & 3u) == 0u) ? (total_elems >> 2) : total_elems;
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
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, bf16_gemm_splitk_reduce_kernel, p));
}

// Pure geometric Split-K factor matching Python `skinny_bf16_gemm_workspace_elems`.
inline uint32_t compute_split_k(uint64_t ctas_xy, uint32_t K, uint32_t sm_count) {
  const uint32_t total_k_tiles = div_ceil_u32(K, kBK);
  // Trigger Split-K only when the 2D CTA grid leaves > 35% of SMs idle and K is deep enough.
  const uint64_t thresh = (uint64_t(sm_count) * 65ull) / 100ull;  // ~96 CTAs on 148-SM B300
  if (ctas_xy >= thresh || total_k_tiles < 6u) return 1u;
  const uint32_t max_sk = min_u32(kMaxSplitK, total_k_tiles / 3u);
  const uint32_t target_sk = static_cast<uint32_t>(uint64_t(sm_count) / ctas_xy);
  const uint32_t sk = min_u32(max_sk, target_sk);
  return sk >= 2u ? sk : 1u;
}

// Pure geometric 2-CTA N-tile selection for M > 128 (maximize single-wave SM occupancy).
inline uint32_t select_2cta_bn_n(uint32_t M, uint32_t N, uint32_t sm_count) {
  const uint32_t grid_m_pairs = div_ceil_u32(M, 256u);
  const uint32_t m_ctas = grid_m_pairs * 2u;
  const uint32_t max_n_tiles = sm_count / m_ctas;
  constexpr uint32_t kCands[5] = {64u, 96u, 128u, 192u, 256u};
  for (uint32_t bn_n : kCands) {
    if (div_ceil_u32(N, bn_n) <= max_n_tiles) return bn_n;
  }
  return 256u;
}

template <uint32_t kBN_M, uint32_t kStages, uint32_t kBitBase>
inline void launch_1cta_64n(
    int dev_id, const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, int64_t a_stride,
    GemmParams p, uint32_t sm_count, cudaStream_t stream) {
  const uint32_t gx = div_ceil_u32(p.N, 64u);
  const uint32_t gy = div_ceil_u32(p.M, kBN_M);
  const int64_t safe_a = (p.M > 1u) ? a_stride : int64_t(p.K);
  const CUtensorMap tma_b = make_bf16_tma_2d(b_ptr, p.K, p.N, int64_t(p.K), 64u);
  const CUtensorMap tma_a = make_bf16_tma_2d(a_ptr, p.K, p.M, safe_a, kBN_M);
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
    auto kfn = bf16_gemm_1cta_64n_kernel<kBN_M, kStages, true>;
    ensure_dynamic_smem<kBitBase + 1u>(dev_id, kfn, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_b, tma_a, p));
    launch_splitk_reduce(p, sm_count, stream);
  } else {
    auto kfn = bf16_gemm_1cta_64n_kernel<kBN_M, kStages, false>;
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
  const uint32_t gx = div_ceil_u32(p.M, 256u) * 2u;  // exact multiple of clusterDim.x == 2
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

  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* b_ptr = static_cast<const __nv_bfloat16*>(b.data_ptr());
  const int64_t a_stride = a.stride(0);

  if (M <= 64u) {
    const uint64_t ctas_xy = uint64_t(div_ceil_u32(N, 64u));
    p.split_k = compute_split_k(ctas_xy, K, sm_count);
    if (p.split_k > 1u) {
      TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
    }
    if (M <= 8u) {
      launch_1cta_64n<8u, 16u, 0u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else if (M <= 16u) {
      launch_1cta_64n<16u, 16u, 2u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else if (M <= 32u) {
      launch_1cta_64n<32u, 14u, 4u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    } else {
      launch_1cta_64n<64u, 12u, 6u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    }
    return;
  }

  if (M <= 128u) {
    const uint64_t ctas_xy = uint64_t(div_ceil_u32(N, 64u));
    p.split_k = compute_split_k(ctas_xy, K, sm_count);
    if (p.split_k > 1u) {
      TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
    }
    launch_1cta_128m<64u, 8u, 8u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
    return;
  }

  // M > 128: Blackwell 2-CTA cta_group::2 256_M x {64,96,128,192,256}_N
  const uint32_t bn_n = select_2cta_bn_n(M, N, sm_count);
  const uint64_t ctas_xy = uint64_t(div_ceil_u32(N, bn_n)) * uint64_t(div_ceil_u32(M, 256u) * 2u);
  p.split_k = compute_split_k(ctas_xy, K, sm_count);
  if (p.split_k > 1u) {
    TVM_FFI_ICHECK_GE(workspace.size(0), int64_t(p.split_k) * M64 * N64);
  }
  switch (bn_n) {
    case 64u:
      launch_2cta_256m<64u, 10u, 10u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
      return;
    case 96u:
      launch_2cta_256m<96u, 9u, 12u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
      return;
    case 128u:
      launch_2cta_256m<128u, 8u, 14u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
      return;
    case 192u:
      launch_2cta_256m<192u, 7u, 16u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
      return;
    default:
      launch_2cta_256m<256u, 6u, 18u>(dev_id, a_ptr, b_ptr, a_stride, p, sm_count, stream);
      return;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSkinnyBf16Gemm);
