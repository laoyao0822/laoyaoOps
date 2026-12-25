// Blackwell SM100/SM103 DSA Indexer Prefill Ragged MQA Logits (`dsa_indexer_mqa_logits_prefill`).
//
// Computes ragged compressed causal/windowed MQA indexer scores for arbitrary dynamic
// M >= 0, N >= 0, max_seqlen_k >= 0, H >= 1, D >= 128 (D % 128 == 0):
//   For each query row t in [0, M) and output column j in [0, max_seqlen_k):
//     k_idx = cu_seqlen_ks[t] + j
//     if 0 <= k_idx < min(cu_seqlen_ke[t], N):
//       out[t, j] = sum_{h=0}^{H-1} weights[t, h] * relu(dot(dequant(q[t, h, :]), dequant(k[k_idx, :])))
//     elif clean_logits:
//       out[t, j] = -inf
//
// Compile-time specializations (4 AOT build units via CudaAotSpec):
//   -DLAOYAO_DSA_IS_FP4=0 : FP8 E4M3 / MXFP8
//       - k_scales float32 [N]      -> tcgen05.mma.cta_group::1.kind::f8f6f4 (SW128), k_scale in epilogue
//       - k_scales int32 UE8M0x4    -> tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale (SW128),
//                                      with optional q_scales int32 UE8M0x4 (or unit 0x7F7F7F7F in TMEM)
//   -DLAOYAO_DSA_IS_FP4=1 : MXFP4 packed E2M1FN + UE8M0x4
//       - tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X (SW64, 2 K=64 MMAs per D=128)
//   -DLAOYAO_DSA_OUT_BF16={0, 1} : FP32 or BF16 output (reduction always in FP32).
//
// Microarchitecture (Fast Path: H == 32, D == 128 — Kimi K3.1 Pro & DeepSeek-V3.2):
//   - Persistent 512-thread (4-warpgroup) Warp-Specialized SM103 tcgen05 kernel with setmaxnreg:
//       WG0..WG2 (Warps 0..11, 152 regs): 3 Epilogue WGs, each owning 2 Q rows (64 TMEM cols).
//         Each WG loads BOTH rows in a single `tcgen05.ld.32x32b.x64` and immediately releases
//         `acc_empty` BEFORE FP32 ReLU reduction (100% MMA/Epilogue overlap, 3 warps/sub-part).
//       WG3 (Warps 12..15, 56 regs):
//         Warp 12: 2D TMA Q producer + pre-scaled weights + pre-transposed q_scales (kQStages = 2)
//         Warp 13: 2D TMA KV producer + pre-transposed k_scales (kKVStages = 8 MXFP4, 6 FP8)
//         Warp 14: TMEM alloc/dealloc + tcgen05.cp + single unified M=128, N=192 tcgen05.mma
//                  across 2 full TMEM accumulator stages (2*192 = 384 cols + 128 cols SFA/SFB = 512)
//         Warp 15: Idle (participates in setmaxnreg.dec + CTA sync)
//   - Scheduler (zero host-device sync, zero workspace, 100% CUDA Graph safe):
//       - Adaptive wave-optimal KV-splitting keeps >=92-99% SM occupancy across arbitrary M, N.
//       - Heaviest-First Snake wave pairing balances causal triangles and places lightest blocks
//         in any partial final wave.
//       - Contiguous-union fast path skips per-tile hole scans and per-row bounds checks on interior tiles.
//   - Epilogue: single tcgen05.ld.32x32b.x64 -> packed FADD2/FFMA2 (0.5*w)*(s+|s|) -> streaming
//     coalesced stores (st.global.cs) + vectorized 128-bit -inf tail cleaner (clean_logits=True).
//
// General Path (any H >= 1, any D >= 128 with D % 128 == 0):
//   - 192-thread (6-warp) Warp-Specialized SM103 tcgen05 kernel (M=128, N=128) looping over
//     head chunks of 128 (3D TMA Q) and dim chunks of 128 (accumulating in TMEM). Zero shape whitelists.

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

#ifndef LAOYAO_DSA_IS_FP4
#error "LAOYAO_DSA_IS_FP4 must be defined (0 for fp8_e4m3, 1 for mxfp4)"
#endif

#ifndef LAOYAO_DSA_OUT_BF16
#error "LAOYAO_DSA_OUT_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsFp4 = (LAOYAO_DSA_IS_FP4 != 0);
constexpr bool kOutBf16 = (LAOYAO_DSA_OUT_BF16 != 0);

constexpr uint32_t kTileK = 128u;
constexpr uint32_t kFastHeads = 32u;
constexpr uint32_t kFastBlockQ = 6u;
constexpr uint32_t kFastWgRows = 2u;
constexpr uint32_t kFastWgCols = kFastWgRows * kFastHeads;  // 64
constexpr uint32_t kFastN = kFastBlockQ * kFastHeads;       // 192
constexpr uint32_t kFastTmemStages = 2u;
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kUnitUe8m0x4 = 0x7F7F7F7Fu;

using OutElemT = std::conditional_t<kOutBf16, __nv_bfloat16, float>;

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

// ---------------------------------------------------------------------------
// Kernel Parameters (100% dynamic, zero host-device sync)
// ---------------------------------------------------------------------------

struct FastParams {
  const uint32_t* __restrict__ q_scales_u32;  // [M, 32] int32 (when kUseMxScale && has_q_scales != 0)
  const void* __restrict__ k_scales;          // [N] int32 (kUseMxScale) or float32 (!kUseMxScale)
  const float* __restrict__ weights;          // [M, 32] float32
  const int32_t* __restrict__ cu_seqlen_ks;   // [M]
  const int32_t* __restrict__ cu_seqlen_ke;   // [M]
  OutElemT* __restrict__ out;                 // [M, max_seqlen_k] (row-strided)
  int64_t out_row_stride;
  uint32_t M;
  uint32_t N;
  uint32_t max_seqlen_k;
  uint32_t kv_splits;
  uint32_t has_q_scales;
  uint32_t clean_logits;
};

struct GenParams {
  const uint32_t* __restrict__ q_scales;     // [M, H, num_d_chunks] int32 (when has_q_scales != 0)
  const void* __restrict__ k_scales;         // [N, num_d_chunks] int32 or [N] float32
  const float* __restrict__ weights;         // [M, H] float32
  const int32_t* __restrict__ cu_seqlen_ks;  // [M]
  const int32_t* __restrict__ cu_seqlen_ke;  // [M]
  OutElemT* __restrict__ out;                // [M, max_seqlen_k] (row-strided)
  int64_t out_row_stride;
  uint32_t M;
  uint32_t N;
  uint32_t H;
  uint32_t num_d_chunks;
  uint32_t max_seqlen_k;
  uint32_t kv_splits;
  uint32_t has_q_scales;
  uint32_t clean_logits;
};

// ---------------------------------------------------------------------------
// Device Helpers (Output Formatting & Clean Fill — runs on all CUDA archs)
// ---------------------------------------------------------------------------

__device__ __forceinline__ OutElemT neg_inf_elem() {
  if constexpr (kOutBf16) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(0xFF80u));
  } else {
    return __uint_as_float(0xFF800000u);
  }
}

__device__ __forceinline__ uint4 neg_inf_vec4() {
  if constexpr (kOutBf16) {
    return make_uint4(0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u);
  } else {
    return make_uint4(0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u);
  }
}

__device__ __forceinline__ OutElemT to_out_elem(float v) {
  if constexpr (kOutBf16) {
    return __float2bfloat16_rn(v);
  } else {
    return v;
  }
}

__device__ __forceinline__ void fill_row_neg_inf(
    OutElemT* __restrict__ row_ptr, uint32_t lo, uint32_t hi, uint32_t lane_idx, uint32_t stride) {
  if (lo >= hi) return;
  const OutElemT ninf = neg_inf_elem();
  constexpr uint32_t kElemBytes = sizeof(OutElemT);
  constexpr uint32_t kVecElems = 16u / kElemBytes;  // 4 for fp32, 8 for bf16

  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr + lo);
  const uint32_t misalign = static_cast<uint32_t>(base_addr & 15u);
  const uint32_t head_elems = (misalign == 0u) ? 0u : ((16u - misalign) / kElemBytes);
  const uint32_t lo_vec = (lo + head_elems < hi) ? (lo + head_elems) : hi;
  const uint32_t num_vecs = (hi - lo_vec) / kVecElems;
  const uint32_t hi_vec = lo_vec + num_vecs * kVecElems;

  for (uint32_t j = lo + lane_idx; j < lo_vec; j += stride) {
    row_ptr[j] = ninf;
  }
  if (num_vecs > 0u) {
    const uint4 ninf4 = neg_inf_vec4();
    uint4* vptr = reinterpret_cast<uint4*>(row_ptr + lo_vec);
    for (uint32_t v = lane_idx; v < num_vecs; v += stride) {
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   ::"l"(vptr + v), "r"(ninf4.x), "r"(ninf4.y), "r"(ninf4.z), "r"(ninf4.w)
                   : "memory");
    }
  }
  for (uint32_t j = hi_vec + lane_idx; j < hi; j += stride) {
    row_ptr[j] = ninf;
  }
}

// Standalone -inf fill kernel used only when N == 0 && M > 0 && max_seqlen_k > 0 && clean_logits != 0.
__global__ void fill_neg_inf_kernel(
    OutElemT* __restrict__ out, int64_t out_row_stride, uint32_t M, uint32_t max_seqlen_k) {
  for (uint32_t row = blockIdx.x; row < M; row += gridDim.x) {
    fill_row_neg_inf(out + int64_t(row) * out_row_stride, 0u, max_seqlen_k, threadIdx.x, blockDim.x);
  }
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t get_lane_id() {
  uint32_t lane;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

__device__ __forceinline__ bool elect_one_lane() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .b32 r;\n\t"
      "elect.sync r|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ void pdl_wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger_secondary() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void store_out_cs(OutElemT* dst, float v) {
  if constexpr (kOutBf16) {
    const __nv_bfloat16 bv = __float2bfloat16_rn(v);
    const uint16_t raw = __bfloat16_as_ushort(bv);
    asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(dst), "h"(raw) : "memory");
  } else {
    asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(dst), "f"(v) : "memory");
  }
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra WAIT_%=;\n\t"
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

__device__ __forceinline__ void tma_load_2d(
    uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
      : "memory");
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

// Packed FP32 weighted ReLU head reduction:
//   sum_{h=0}^{31} w[h] * relu(s[h]) = sum_{h=0}^{31} (0.5 * w[h]) * (s[h] + |s[h]|)
// Uses Blackwell dual-rate FADD2 + FFMA2 with two independent accumulator chains.
__device__ __forceinline__ float reduce_heads_32(const float (&s)[32], const float (&hw)[32]) {
  float sum0_x = 0.0f, sum0_y = 0.0f;
  float sum1_x = 0.0f, sum1_y = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 32u; j += 4u) {
    float r0, r1, r2, r3;
    add2_rn(s[j + 0u], s[j + 1u], fabsf(s[j + 0u]), fabsf(s[j + 1u]), r0, r1);
    add2_rn(s[j + 2u], s[j + 3u], fabsf(s[j + 2u]), fabsf(s[j + 3u]), r2, r3);
    fma2_rn(r0, r1, hw[j + 0u], hw[j + 1u], sum0_x, sum0_y);
    fma2_rn(r2, r3, hw[j + 2u], hw[j + 3u], sum1_x, sum1_y);
  }
  float out_x, out_y;
  add2_rn(sum0_x, sum0_y, sum1_x, sum1_y, out_x, out_y);
  return out_x + out_y;
}

template <uint32_t kStages>
struct Ring {
  uint32_t stage = 0u;
  uint32_t phase = 0u;

  __device__ __forceinline__ void advance() {
    ++stage;
    if (stage == kStages) {
      stage = 0u;
      phase ^= 1u;
    }
  }
};

// ---------------------------------------------------------------------------
// tcgen05 Primitives (SM100/SM103 Tensor Core, cta_group::1)
// ---------------------------------------------------------------------------

struct TCGen05 {
  __device__ __forceinline__ static uint64_t make_smem_desc(
      uint32_t layout_type, const void* smem, uint32_t sbo_bytes) {
    const uint64_t addr = static_cast<uint64_t>((to_shared(smem) & 0x3FFFFu) >> 4);
    const uint64_t sbo = static_cast<uint64_t>(sbo_bytes >> 4) << 32;
    const uint64_t ver = uint64_t(1u) << 46;
    const uint64_t lay = static_cast<uint64_t>(layout_type & 7u) << 61;
    return addr | sbo | ver | lay;
  }

  __device__ __forceinline__ static uint64_t make_sw128_desc(const void* smem) {
    return make_smem_desc(2u, smem, 1024u);  // K-major 128B swizzle: 8 rows x 128B = 1024B
  }

  __device__ __forceinline__ static uint64_t make_sw64_desc(const void* smem) {
    return make_smem_desc(4u, smem, 512u);   // K-major 64B swizzle: 8 rows x 64B = 512B
  }

  __device__ __forceinline__ static uint64_t make_sf_desc(const void* smem) {
    return make_smem_desc(0u, smem, 128u);   // Unswizzled 32x16B scale chunk: 8 rows x 16B = 128B
  }

  // Instruction descriptors for M = 128, N = 128, K-major A & B, FP32 D:
  __device__ __forceinline__ static constexpr uint32_t idesc_f8f6f4(uint32_t N) {
    // D=FP32 (1<<4), A=E4M3 (0<<7), B=E4M3 (0<<10), N>>3 @ [17:22], M=128 (8<<24)
    return (1u << 4) | ((N >> 3) << 17) | (8u << 24);
  }

  __device__ __forceinline__ static constexpr uint32_t idesc_mxf8(uint32_t N, uint32_t kb) {
    // A=E4M3 (0<<7), B=E4M3 (0<<10), N>>3 @ [17:22], UE8M0 (1<<23), M=128 (8<<24), sf_id=kb
    return ((N >> 3) << 17) | (1u << 23) | (8u << 24) | (kb << 29) | (kb << 4);
  }

  __device__ __forceinline__ static constexpr uint32_t idesc_mxf4(uint32_t N, uint32_t kb) {
    // kind::mxf4.scale_vec::2X: A=E2M1 (1<<7), B=E2M1 (1<<10), N>>3 @ [17:22], UE8M0 (1<<23),
    // M=128 (8<<24), sf_id = 2*kb (consumes scale bytes 2*kb and 2*kb+1 per K=64 step).
    const uint32_t sf = 2u * kb;
    return (1u << 7) | (1u << 10) | ((N >> 3) << 17) | (1u << 23) | (8u << 24) | (sf << 29) | (sf << 4);
  }

  __device__ __forceinline__ static void alloc(uint32_t* dst, uint32_t n_cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(to_shared(dst)), "r"(n_cols)
                 : "memory");
  }

  __device__ __forceinline__ static void relinquish_alloc_permit() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  __device__ __forceinline__ static void dealloc(uint32_t taddr, uint32_t n_cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 ::"r"(taddr), "r"(n_cols)
                 : "memory");
  }

  __device__ __forceinline__ static void fence_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }

  __device__ __forceinline__ static void fence_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }

  __device__ __forceinline__ static void wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  }

  __device__ __forceinline__ static void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 ::"r"(to_shared(bar))
                 : "memory");
  }

  __device__ __forceinline__ static void cp_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 ::"r"(taddr), "l"(sdesc)
                 : "memory");
  }

  __device__ __forceinline__ static void mma_f8f6f4_ss(
      uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void mma_mxf8_ss(
      uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc,
      uint32_t taddr_sfa, uint32_t taddr_sfb, uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(taddr_sfa), "r"(taddr_sfb), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void mma_mxf4_ss(
      uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc,
      uint32_t taddr_sfa, uint32_t taddr_sfb, uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(taddr_sfa), "r"(taddr_sfb), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x32(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
          "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr)
        : "memory");
  }
  __device__ __forceinline__ static void ld_32x32b_x64(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
          "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
          "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]),
          "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
          "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]),
          "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
          "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]),
          "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
          "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]),
          "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
        : "r"(taddr)
        : "memory");
  }
};

template <bool kFp4, bool kUseMxScale, uint32_t kMmaN = 128u>
__device__ __forceinline__ void issue_mma_d128(
    uint32_t taddr_d,
    uint64_t a_desc_base,
    uint64_t b_desc_base,
    uint32_t k_sf_col,
    uint32_t q_sf_col,
    bool init_accumulate) {
  if constexpr (kFp4) {
    // 2 x K=64 MXFP4 MMAs cover D=128 (+32 bytes = +2 descriptor units per step).
#pragma unroll
    for (uint32_t kb = 0u; kb < 2u; ++kb) {
      TCGen05::mma_mxf4_ss(
          taddr_d,
          a_desc_base + uint64_t(2u * kb),
          b_desc_base + uint64_t(2u * kb),
          TCGen05::idesc_mxf4(kMmaN, kb),
          k_sf_col,
          q_sf_col,
          (init_accumulate || kb > 0u) ? 1u : 0u);
    }
  } else if constexpr (kUseMxScale) {
    // 4 x K=32 MXFP8 MMAs cover D=128 (+32 bytes = +2 descriptor units per step).
#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
      TCGen05::mma_mxf8_ss(
          taddr_d,
          a_desc_base + uint64_t(2u * kb),
          b_desc_base + uint64_t(2u * kb),
          TCGen05::idesc_mxf8(kMmaN, kb),
          k_sf_col,
          q_sf_col,
          (init_accumulate || kb > 0u) ? 1u : 0u);
    }
  } else {
    (void)k_sf_col;
    (void)q_sf_col;
    // 4 x K=32 FP8 E4M3 MMAs cover D=128 (k_scale applied in epilogue).
#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
      TCGen05::mma_f8f6f4_ss(
          taddr_d,
          a_desc_base + uint64_t(2u * kb),
          b_desc_base + uint64_t(2u * kb),
          TCGen05::idesc_f8f6f4(kMmaN),
          (init_accumulate || kb > 0u) ? 1u : 0u);
    }
  }
}

// ---------------------------------------------------------------------------
// Work Schedulers & Range Computations (Deterministic Across All Warps)
// ---------------------------------------------------------------------------

struct FastWorkIter {
  uint32_t kv_splits;
  uint64_t total_items;
  uint32_t num_ctas;
  uint32_t cta_id;
  uint32_t wave;

  __device__ __forceinline__ FastWorkIter(uint32_t M, uint32_t splits, uint32_t grid, uint32_t bid)
      : kv_splits(splits),
        total_items(uint64_t(div_ceil_u32(M, kFastBlockQ)) * uint64_t(splits)),
        num_ctas(grid),
        cta_id(bid),
        wave(0u) {}

  __device__ __forceinline__ bool next(uint32_t& q_block, uint32_t& split_id) {
    const uint64_t wave_base = uint64_t(wave) * uint64_t(num_ctas);
    if (wave_base >= total_items) return false;
    const uint64_t rem = total_items - wave_base;
    const uint32_t wave_len = (rem < uint64_t(num_ctas)) ? static_cast<uint32_t>(rem) : num_ctas;
    if (cta_id >= wave_len) return false;
    // Heaviest-First Snake pairing: highest q_blocks run in wave 0, alternating wave directions
    // balance causal triangle load across SMs, and any partial final wave contains only the
    // lightest low-q_block items. Zero atomics, zero workspace, 100% CUDA Graph safe.
    const uint64_t lin = wave_base + ((wave & 1u) ? uint64_t(wave_len - 1u - cta_id) : uint64_t(cta_id));
    const uint64_t rev = total_items - 1ull - lin;
    if (kv_splits == 1u) {
      q_block = static_cast<uint32_t>(rev);
      split_id = 0u;
    } else {
      q_block = static_cast<uint32_t>(rev / kv_splits);
      split_id = static_cast<uint32_t>(rev - uint64_t(q_block) * kv_splits);
    }
    ++wave;
    return true;
  }
};

struct BlockRange {
  uint32_t q_base;
  int32_t ks[kFastBlockQ];
  int32_t ke_c[kFastBlockQ];  // effective exclusive key bound clamped to [0, min(N, ks + max_seqlen_k)]
  uint32_t kv_base;
  uint32_t t_begin;
  uint32_t t_end;
  bool has_holes;
};

__device__ __forceinline__ BlockRange compute_block_range(
    const FastParams& p, uint32_t q_block, uint32_t split_id) {
  BlockRange br{};
  br.q_base = q_block * kFastBlockQ;

  uint32_t min_ks = p.N;
  uint32_t max_ks = 0u;
  uint32_t min_ke = p.N;
  uint32_t max_ke = 0u;
  const int32_t n_i32 = static_cast<int32_t>(p.N);

#pragma unroll
  for (uint32_t r = 0u; r < kFastBlockQ; ++r) {
    const uint32_t row = br.q_base + r;
    if (row < p.M) {
      const int32_t s = __ldg(p.cu_seqlen_ks + row);
      const int32_t e = __ldg(p.cu_seqlen_ke + row);
      br.ks[r] = s;
      const int32_t s_c = (s < 0) ? 0 : ((s > n_i32) ? n_i32 : s);
      int32_t e_c = (e < 0) ? 0 : ((e > n_i32) ? n_i32 : e);
      const int64_t max_k64 = int64_t(s) + int64_t(p.max_seqlen_k);
      if (int64_t(e_c) > max_k64) {
        e_c = (max_k64 <= 0) ? 0 : static_cast<int32_t>(max_k64);
      }
      if (e_c > s_c) {
        br.ke_c[r] = e_c;
        const uint32_t s_u = static_cast<uint32_t>(s_c);
        const uint32_t e_u = static_cast<uint32_t>(e_c);
        if (s_u < min_ks) min_ks = s_u;
        if (s_u > max_ks) max_ks = s_u;
        if (e_u < min_ke) min_ke = e_u;
        if (e_u > max_ke) max_ke = e_u;
      } else {
        br.ke_c[r] = s_c;
      }
    } else {
      br.ks[r] = 0;
      br.ke_c[r] = 0;
    }
  }

  if (min_ks >= max_ke) {
    br.kv_base = 0u;
    br.t_begin = 0u;
    br.t_end = 0u;
    br.has_holes = false;
  } else {
    br.kv_base = min_ks;
    const uint32_t total_tiles = (max_ke - br.kv_base + (kTileK - 1u)) >> 7;
    br.t_begin = static_cast<uint32_t>((uint64_t(total_tiles) * split_id) / p.kv_splits);
    br.t_end = static_cast<uint32_t>((uint64_t(total_tiles) * (split_id + 1u)) / p.kv_splits);
    // If max_ks <= min_ke, every valid row contains the point max_ks, so their union is the single
    // contiguous interval [min_ks, max_ke) with zero inter-sequence holes.
    br.has_holes = (max_ks > min_ke);
  }
  return br;
}

__device__ __forceinline__ bool tile_is_active(const BlockRange& br, uint32_t k0) {
  const uint32_t tile_lo = k0;
  const uint32_t tile_hi = k0 + kTileK;
  bool active = false;
#pragma unroll
  for (uint32_t r = 0u; r < kFastBlockQ; ++r) {
    const uint32_t s_c = (br.ks[r] < 0) ? 0u : static_cast<uint32_t>(br.ks[r]);
    const uint32_t e_c = static_cast<uint32_t>(br.ke_c[r]);
    if (e_c > s_c && s_c < tile_hi && e_c > tile_lo) {
      active = true;
    }
  }
  return active;
}

__device__ __forceinline__ void clean_row_split(
    OutElemT* __restrict__ row_ptr,
    int32_t ks,
    int32_t ke_c,
    uint32_t max_seqlen_k,
    uint32_t split_id,
    uint32_t kv_splits,
    uint32_t tid_wg) {
  const uint32_t c_lo = static_cast<uint32_t>((uint64_t(max_seqlen_k) * split_id) / kv_splits);
  const uint32_t c_hi = static_cast<uint32_t>((uint64_t(max_seqlen_k) * (split_id + 1u)) / kv_splits);
  if (c_lo >= c_hi) return;

  const int32_t s_c = (ks < 0) ? 0 : ks;
  uint32_t j_lo = 0u;
  uint32_t j_hi = 0u;
  if (ke_c > s_c) {
    const int64_t lo64 = int64_t(s_c) - int64_t(ks);
    const int64_t hi64 = int64_t(ke_c) - int64_t(ks);
    j_lo = (lo64 >= int64_t(max_seqlen_k)) ? max_seqlen_k : static_cast<uint32_t>(lo64);
    j_hi = (hi64 >= int64_t(max_seqlen_k)) ? max_seqlen_k : static_cast<uint32_t>(hi64);
  }
  // Fill invalid prefix [c_lo, min(c_hi, j_lo)) (non-empty only if ks < 0)
  const uint32_t pre_hi = (c_hi < j_lo) ? c_hi : j_lo;
  if (c_lo < pre_hi) {
    fill_row_neg_inf(row_ptr, c_lo, pre_hi, tid_wg, 128u);
  }
  // Fill invalid causal/ragged tail [max(c_lo, j_hi), c_hi)
  const uint32_t tail_lo = (c_lo > j_hi) ? c_lo : j_hi;
  if (tail_lo < c_hi) {
    fill_row_neg_inf(row_ptr, tail_lo, c_hi, tid_wg, 128u);
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Fast Kernel: H == 32, D == 128 (512 Threads = 4 WGs, BLOCK_Q = 6, N = 192)
// ---------------------------------------------------------------------------

template <bool kFp4>
struct alignas(1024) FastSmem {
  static constexpr uint32_t kRowBytes = kFp4 ? 64u : 128u;
  static constexpr uint32_t kQStages = 2u;
  static constexpr uint32_t kKVStages = kFp4 ? 8u : 6u;
  static constexpr uint32_t kQTileBytes = kFastN * kRowBytes;
  static constexpr uint32_t kKVTileBytes = kTileK * kRowBytes;

  uint8_t q[kQStages][kQTileBytes];
  uint8_t kv[kKVStages][kKVTileBytes];
  alignas(128) float weights[kQStages][kFastN];
  alignas(128) uint32_t k_sf[kKVStages][kTileK];
  alignas(128) uint32_t q_sf[kQStages][256];  // 2 x 128 pre-transposed 32x128b blocks for N=192
  alignas(128) uint32_t unit_sf[kTileK];
  alignas(8) uint64_t q_full[kQStages];
  alignas(8) uint64_t q_empty[kQStages];
  alignas(8) uint64_t kv_full[kKVStages];
  alignas(8) uint64_t kv_empty[kKVStages];
  alignas(8) uint64_t acc_full[kFastTmemStages];
  alignas(8) uint64_t acc_empty[kFastTmemStages];
  alignas(8) uint64_t drain_bar;
  uint32_t tmem_base;
};

template <bool kFp4, bool kUseMxScale>
__global__ void __launch_bounds__(512, 1) dsa_mqa_prefill_h32_d128_kernel(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const FastParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = FastSmem<kFp4>;
  constexpr uint32_t kQStages = S::kQStages;
  constexpr uint32_t kKVStages = S::kKVStages;
  constexpr uint32_t kTmemCols = 512u;
  [[maybe_unused]] constexpr uint32_t kSfaColBase = kFastTmemStages * kFastN;  // 384
  [[maybe_unused]] constexpr uint32_t kSfbColBase = kSfaColBase + 4u * kKVStages;
  static_assert(!kUseMxScale || (kSfbColBase + 8u * kQStages <= kTmemCols), "TMEM column budget exceeded");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& smem = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();

  // Prologue: barrier init + tensormap prefetch before PDL wait; TMEM alloc after PDL wait.
  if (warp_id == 13u && lane_id == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kQStages; ++s) {
      mbar_init(&smem.q_full[s], 2u);    // 1 TMA Q expect_tx + 1 Warp 12 weights/q_sf arrive
      mbar_init(&smem.q_empty[s], 13u);  // 12 math warps (3 WGs) + 1 tcgen05.commit (Warp 14)
    }
#pragma unroll
    for (uint32_t s = 0u; s < kKVStages; ++s) {
      mbar_init(&smem.kv_full[s], kUseMxScale ? 2u : 1u);  // 1 TMA K expect_tx (+ 1 Warp 13 k_sf arrive)
      mbar_init(&smem.kv_empty[s], 1u);
    }
#pragma unroll
    for (uint32_t a = 0u; a < kFastTmemStages; ++a) {
      mbar_init(&smem.acc_full[a], 1u);
      mbar_init(&smem.acc_empty[a], 12u);  // 12 math warps (3 WGs)
    }
    mbar_init(&smem.drain_bar, 1u);
    fence_barrier_init();
  } else if (warp_id == 12u && lane_id == 0u) {
    prefetch_tensormap(&tmap_q);
    prefetch_tensormap(&tmap_k);
  }

  pdl_wait_primary();
  if (warp_id == 14u) {
    TCGen05::alloc(&smem.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  }
  __syncthreads();
  TCGen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id < 12u) {
    // 3 Epilogue Warpgroups (WG0..WG2, 128 threads each): 152 regs/thread (3*152 + 56 = 512).
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");

    const uint32_t wg = warp_id >> 2;          // 0, 1, 2
    const uint32_t warp_in_wg = warp_id & 3u;  // 0..3
    const uint32_t tid_wg = warp_in_wg * 32u + lane_id;
    const uint32_t q_row_off = wg * kFastWgRows;
    const uint32_t wg_tmem_off = wg * kFastWgCols + ((warp_in_wg * 32u) << 16);

    FastWorkIter iter(p.M, p.kv_splits, gridDim.x, blockIdx.x);
    Ring<kQStages> q_ring;
    Ring<kFastTmemStages> acc_ring;

    uint32_t q_block = 0u, split_id = 0u;
    while (iter.next(q_block, split_id)) {
      const BlockRange br = compute_block_range(p, q_block, split_id);

      // Extract this WG's 2 rows with compile-time constant indices into br -> 0 stack frame.
      const int32_t ks0 = (wg == 0u) ? br.ks[0] : ((wg == 1u) ? br.ks[2] : br.ks[4]);
      const int32_t ks1 = (wg == 0u) ? br.ks[1] : ((wg == 1u) ? br.ks[3] : br.ks[5]);
      const int32_t ke0 = (wg == 0u) ? br.ke_c[0] : ((wg == 1u) ? br.ke_c[2] : br.ke_c[4]);
      const int32_t ke1 = (wg == 0u) ? br.ke_c[1] : ((wg == 1u) ? br.ke_c[3] : br.ke_c[5]);
      const int32_t sc0 = (ks0 < 0) ? 0 : ks0;
      const int32_t sc1 = (ks1 < 0) ? 0 : ks1;

      const uint32_t row0 = br.q_base + q_row_off;
      const uint32_t row1 = row0 + 1u;
      const uint32_t len0 = (row0 < p.M && ke0 > sc0) ? static_cast<uint32_t>(ke0 - sc0) : 0u;
      const uint32_t len1 = (row1 < p.M && ke1 > sc1) ? static_cast<uint32_t>(ke1 - sc1) : 0u;

      if (br.t_begin < br.t_end) {
        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&smem.q_full[qs], q_ring.phase);

        float hw[kFastWgRows][kFastHeads];
        const float* w_src0 = smem.weights[qs] + q_row_off * kFastHeads;
        const float* w_src1 = w_src0 + kFastHeads;
#pragma unroll
        for (uint32_t j = 0u; j < kFastHeads; j += 4u) {
          const float4 v0 = *reinterpret_cast<const float4*>(w_src0 + j);
          hw[0][j + 0u] = v0.x;
          hw[0][j + 1u] = v0.y;
          hw[0][j + 2u] = v0.z;
          hw[0][j + 3u] = v0.w;
          const float4 v1 = *reinterpret_cast<const float4*>(w_src1 + j);
          hw[1][j + 0u] = v1.x;
          hw[1][j + 1u] = v1.y;
          hw[1][j + 2u] = v1.z;
          hw[1][j + 3u] = v1.w;
        }
        __syncwarp();
        if (lane_id == 0u) {
          mbar_arrive(&smem.q_empty[qs]);
        }
        q_ring.advance();

        OutElemT* const ptr0 = (len0 > 0u) ? (p.out + int64_t(row0) * p.out_row_stride) : nullptr;
        OutElemT* const ptr1 = (len1 > 0u) ? (p.out + int64_t(row1) * p.out_row_stride) : nullptr;

        for (uint32_t t = br.t_begin; t < br.t_end; ++t) {
          const uint32_t k0 = br.kv_base + t * kTileK;
          if (br.has_holes && !tile_is_active(br, k0)) continue;

          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&smem.acc_full[as], acc_ring.phase);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          // Load BOTH rows in a single x64 instruction and immediately release TMEM for next MMA.
          float s_vals[kFastWgRows][kFastHeads];
          TCGen05::ld_32x32b_x64(tmem_base + as * kFastN + wg_tmem_off, reinterpret_cast<uint32_t*>(s_vals));
          TCGen05::wait_ld();
          TCGen05::fence_before_thread_sync();
          __syncwarp();
          if (lane_id == 0u) {
            mbar_arrive(&smem.acc_empty[as]);
          }
          acc_ring.advance();

          const int32_t k_idx = static_cast<int32_t>(k0 + tid_wg);
          [[maybe_unused]] float ksf = 1.0f;
          if constexpr (!kUseMxScale) {
            ksf = (static_cast<uint32_t>(k_idx) < p.N) ? __ldg(static_cast<const float*>(p.k_scales) + k_idx) : 0.0f;
          }

          // Single branchless reduction per row (no duplicated code, optimal register allocation);
          // row 0's streaming store overlaps row 1's FADD2/FFMA2 reduction.
          float val0 = reduce_heads_32(s_vals[0], hw[0]);
          if constexpr (!kUseMxScale) val0 *= ksf;
          if (static_cast<uint32_t>(k_idx) - static_cast<uint32_t>(sc0) < len0) {
            store_out_cs(ptr0 + (static_cast<uint32_t>(k_idx) - static_cast<uint32_t>(ks0)), val0);
          }

          float val1 = reduce_heads_32(s_vals[1], hw[1]);
          if constexpr (!kUseMxScale) val1 *= ksf;
          if (static_cast<uint32_t>(k_idx) - static_cast<uint32_t>(sc1) < len1) {
            store_out_cs(ptr1 + (static_cast<uint32_t>(k_idx) - static_cast<uint32_t>(ks1)), val1);
          }
        }
      }

      if (p.clean_logits != 0u) {
        if (row0 < p.M) {
          clean_row_split(
              p.out + int64_t(row0) * p.out_row_stride, ks0, ke0, p.max_seqlen_k, split_id, p.kv_splits, tid_wg);
        }
        if (row1 < p.M) {
          clean_row_split(
              p.out + int64_t(row1) * p.out_row_stride, ks1, ke1, p.max_seqlen_k, split_id, p.kv_splits, tid_wg);
        }
      }
    }
  } else {
    // Specialization Warpgroup 3 (Warps 12..15): 56 regs/thread.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");

    if (warp_id == 12u) {
      // Warp 12: Q TMA Producer + pre-scaled weights + pre-transposed q_scales
      FastWorkIter iter(p.M, p.kv_splits, gridDim.x, blockIdx.x);
      Ring<kQStages> q_ring;
      const uint32_t total_qh = p.M * kFastHeads;

      uint32_t q_block = 0u, split_id = 0u;
      while (iter.next(q_block, split_id)) {
        const BlockRange br = compute_block_range(p, q_block, split_id);
        if (br.t_begin >= br.t_end) continue;

        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&smem.q_empty[qs], q_ring.phase ^ 1u);
        __syncwarp();

        const uint32_t qh0 = br.q_base * kFastHeads;
        uint64_t* const bar = &smem.q_full[qs];
        // Launch TMA Q immediately so it overlaps with weights + q_scales loads below.
        if (elect_one_lane()) {
          mbar_arrive_expect_tx(bar, S::kQTileBytes);
          tma_load_2d(to_shared(smem.q[qs]), &tmap_q, 0, static_cast<int32_t>(qh0), bar);
        }
#pragma unroll
        for (uint32_t r = 0u; r < kFastBlockQ; ++r) {
          const uint32_t idx = qh0 + r * kFastHeads + lane_id;
          smem.weights[qs][r * kFastHeads + lane_id] = (idx < total_qh) ? (0.5f * __ldg(p.weights + idx)) : 0.0f;
        }
        if constexpr (kUseMxScale) {
          if (p.has_q_scales != 0u) {
            const uint32_t i0 = qh0 + lane_id;
            const uint32_t a0 = (i0 + 0u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 0u) : 0u;
            const uint32_t a1 = (i0 + 32u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 32u) : 0u;
            const uint32_t a2 = (i0 + 64u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 64u) : 0u;
            const uint32_t a3 = (i0 + 96u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 96u) : 0u;
            reinterpret_cast<uint4*>(smem.q_sf[qs])[lane_id] = make_uint4(a0, a1, a2, a3);

            const uint32_t b0 = (i0 + 128u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 128u) : 0u;
            const uint32_t b1 = (i0 + 160u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 160u) : 0u;
            reinterpret_cast<uint4*>(smem.q_sf[qs] + 128u)[lane_id] = make_uint4(b0, b1, 0u, 0u);
            fence_proxy_async_shared();
          }
        }
        __syncwarp();
        if (elect_one_lane()) {
          mbar_arrive(bar);
        }
        q_ring.advance();
      }
    } else if (warp_id == 13u) {
      // Warp 13: KV TMA Producer + overlapped pre-transposed k_scales (zero transpose work in MMA warp)
      FastWorkIter iter(p.M, p.kv_splits, gridDim.x, blockIdx.x);
      Ring<kKVStages> kv_ring;

      uint32_t q_block = 0u, split_id = 0u;
      while (iter.next(q_block, split_id)) {
        const BlockRange br = compute_block_range(p, q_block, split_id);
        for (uint32_t t = br.t_begin; t < br.t_end; ++t) {
          const uint32_t k0 = br.kv_base + t * kTileK;
          if (br.has_holes && !tile_is_active(br, k0)) continue;

          const uint32_t s = kv_ring.stage;
          mbar_wait_parity(&smem.kv_empty[s], kv_ring.phase ^ 1u);
          __syncwarp();
          uint64_t* const bar = &smem.kv_full[s];
          // Launch TMA K immediately so it overlaps with k_scales __ldg + transpose.
          if (elect_one_lane()) {
            mbar_arrive_expect_tx(bar, S::kKVTileBytes);
            tma_load_2d(to_shared(smem.kv[s]), &tmap_k, 0, static_cast<int32_t>(k0), bar);
          }
          if constexpr (kUseMxScale) {
            const uint32_t* ksf_ptr = static_cast<const uint32_t*>(p.k_scales);
            const uint32_t ki = k0 + lane_id;
            const uint32_t v0 = (ki + 0u < p.N) ? __ldg(ksf_ptr + ki + 0u) : 0u;
            const uint32_t v1 = (ki + 32u < p.N) ? __ldg(ksf_ptr + ki + 32u) : 0u;
            const uint32_t v2 = (ki + 64u < p.N) ? __ldg(ksf_ptr + ki + 64u) : 0u;
            const uint32_t v3 = (ki + 96u < p.N) ? __ldg(ksf_ptr + ki + 96u) : 0u;
            reinterpret_cast<uint4*>(smem.k_sf[s])[lane_id] = make_uint4(v0, v1, v2, v3);
            fence_proxy_async_shared();
            __syncwarp();
            if (elect_one_lane()) {
              mbar_arrive(bar);
            }
          }
          kv_ring.advance();
        }
      }
    } else if (warp_id == 14u) {
      // Warp 14: Pure tcgen05.cp + Unified M=128, N=192 tcgen05.mma Issuer (2 Full TMEM Stages)
      if constexpr (kUseMxScale && !kFp4) {
        if (p.has_q_scales == 0u) {
          // Initialize 8 unit UE8M0 scale columns (0x7F7F7F7F = 1.0) in TMEM once for N=192.
          reinterpret_cast<uint4*>(smem.unit_sf)[lane_id] =
              make_uint4(kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4);
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one_lane()) {
            const uint64_t udesc = TCGen05::make_sf_desc(smem.unit_sf);
            TCGen05::cp_32x128b_warpx4(tmem_base + kSfbColBase, udesc);
            TCGen05::cp_32x128b_warpx4(tmem_base + kSfbColBase + 4u, udesc);
          }
        }
      }

      FastWorkIter iter(p.M, p.kv_splits, gridDim.x, blockIdx.x);
      Ring<kQStages> q_ring;
      Ring<kKVStages> kv_ring;
      Ring<kFastTmemStages> acc_ring;

      uint32_t q_block = 0u, split_id = 0u;
      while (iter.next(q_block, split_id)) {
        const BlockRange br = compute_block_range(p, q_block, split_id);
        if (br.t_begin >= br.t_end) continue;

        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&smem.q_full[qs], q_ring.phase);
        __syncwarp();

        uint32_t q_sf_col = tmem_base + kSfbColBase;
        if constexpr (kUseMxScale) {
          if (p.has_q_scales != 0u) {
            q_sf_col = tmem_base + kSfbColBase + qs * 8u;
            if (elect_one_lane()) {
              TCGen05::cp_32x128b_warpx4(q_sf_col, TCGen05::make_sf_desc(smem.q_sf[qs]));
              TCGen05::cp_32x128b_warpx4(q_sf_col + 4u, TCGen05::make_sf_desc(smem.q_sf[qs] + 128u));
            }
          }
        }

        const uint64_t b_desc = kFp4 ? TCGen05::make_sw64_desc(smem.q[qs])
                                     : TCGen05::make_sw128_desc(smem.q[qs]);

        for (uint32_t t = br.t_begin; t < br.t_end; ++t) {
          const uint32_t k0 = br.kv_base + t * kTileK;
          if (br.has_holes && !tile_is_active(br, k0)) continue;

          const uint32_t kv_s = kv_ring.stage;
          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&smem.kv_full[kv_s], kv_ring.phase);
          mbar_wait_parity(&smem.acc_empty[as], acc_ring.phase ^ 1u);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          if (elect_one_lane()) {
            const uint32_t k_sf_col = tmem_base + kSfaColBase + kv_s * 4u;
            if constexpr (kUseMxScale) {
              TCGen05::cp_32x128b_warpx4(k_sf_col, TCGen05::make_sf_desc(smem.k_sf[kv_s]));
            }
            const uint64_t a_desc = kFp4 ? TCGen05::make_sw64_desc(smem.kv[kv_s])
                                         : TCGen05::make_sw128_desc(smem.kv[kv_s]);
            issue_mma_d128<kFp4, kUseMxScale, kFastN>(
                tmem_base + as * kFastN, a_desc, b_desc, k_sf_col, q_sf_col, false);
            TCGen05::commit(&smem.acc_full[as]);
            TCGen05::commit(&smem.kv_empty[kv_s]);
          }
          acc_ring.advance();
          kv_ring.advance();
        }

        __syncwarp();
        if (elect_one_lane()) {
          TCGen05::commit(&smem.q_empty[qs]);
        }
        q_ring.advance();
      }

      // Ensure all async tcgen05 commits have retired before TMEM dealloc & SMEM exit.
      __syncwarp();
      if (elect_one_lane()) {
        TCGen05::commit(&smem.drain_bar);
      }
      mbar_wait_parity(&smem.drain_bar, 0u);
    }
  }

  __syncthreads();
  if (warp_id == 14u) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
    if (elect_one_lane()) {
      pdl_trigger_secondary();
    }
  }
#else
  (void)tmap_q;
  (void)tmap_k;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// General Kernel: Arbitrary H >= 1, D >= 128 (D % 128 == 0) via SM103 tcgen05
//   192 threads = 6 warps: Warps 0..3 = Epilogue WG, Warp 4 = Producer, Warp 5 = MMA
// ---------------------------------------------------------------------------

template <bool kFp4>
struct alignas(1024) GenSmem {
  static constexpr uint32_t kRowBytes = kFp4 ? 64u : 128u;
  static constexpr uint32_t kStages = 4u;
  static constexpr uint32_t kTileBytes = 128u * kRowBytes;  // 8 KiB (FP4) / 16 KiB (FP8)

  uint8_t kv[kStages][kTileBytes];
  uint8_t q[kStages][kTileBytes];
  alignas(128) uint32_t k_sf[kStages][128];
  alignas(128) uint32_t q_sf[kStages][128];
  alignas(8) uint64_t stage_full[kStages];
  alignas(8) uint64_t stage_empty[kStages];
  alignas(8) uint64_t acc_full[2];
  alignas(8) uint64_t acc_empty[2];
  alignas(8) uint64_t drain_bar;
  uint32_t tmem_base;
};

template <bool kFp4, bool kUseMxScale>
__global__ void __launch_bounds__(192, 1) dsa_mqa_prefill_general_kernel(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const GenParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = GenSmem<kFp4>;
  constexpr uint32_t kStages = S::kStages;
  constexpr uint32_t kTmemCols = kUseMxScale ? 512u : 256u;
  [[maybe_unused]] constexpr uint32_t kSfaColBase = 256u;
  [[maybe_unused]] constexpr uint32_t kSfbColBase = kSfaColBase + 4u * kStages;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& smem = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();

  if (warp_id == 4u && lane_id == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&smem.stage_full[s], 1u);
      mbar_init(&smem.stage_empty[s], 1u);
    }
#pragma unroll
    for (uint32_t a = 0u; a < 2u; ++a) {
      mbar_init(&smem.acc_full[a], 1u);
      mbar_init(&smem.acc_empty[a], 4u);
    }
    mbar_init(&smem.drain_bar, 1u);
    fence_barrier_init();
    prefetch_tensormap(&tmap_q);
    prefetch_tensormap(&tmap_k);
  }

  pdl_wait_primary();
  if (warp_id == 5u) {
    TCGen05::alloc(&smem.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  }
  __syncthreads();
  TCGen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;

  const uint32_t num_h_chunks = div_ceil_u32(p.H, 128u);
  const uint32_t num_d_chunks = p.num_d_chunks;
  const int32_t n_i32 = static_cast<int32_t>(p.N);
  const uint64_t total_items = uint64_t(p.M) * uint64_t(p.kv_splits);

  struct RowRange {
    int32_t ks;
    int32_t ke_c;
    uint32_t kv_base;
    uint32_t t_begin;
    uint32_t t_end;
  };
  auto compute_row_range = [&](uint32_t row, uint32_t split_id) -> RowRange {
    RowRange rr{};
    const int32_t s = __ldg(p.cu_seqlen_ks + row);
    const int32_t e = __ldg(p.cu_seqlen_ke + row);
    rr.ks = s;
    const int32_t s_c = (s < 0) ? 0 : ((s > n_i32) ? n_i32 : s);
    int32_t e_c = (e < 0) ? 0 : ((e > n_i32) ? n_i32 : e);
    const int64_t max_k64 = int64_t(s) + int64_t(p.max_seqlen_k);
    if (int64_t(e_c) > max_k64) {
      e_c = (max_k64 <= 0) ? 0 : static_cast<int32_t>(max_k64);
    }
    if (e_c > s_c) {
      rr.ke_c = e_c;
      rr.kv_base = static_cast<uint32_t>(s_c) & ~3u;
      const uint32_t total_tiles = (static_cast<uint32_t>(e_c) - rr.kv_base + (kTileK - 1u)) >> 7;
      rr.t_begin = static_cast<uint32_t>((uint64_t(total_tiles) * split_id) / p.kv_splits);
      rr.t_end = static_cast<uint32_t>((uint64_t(total_tiles) * (split_id + 1u)) / p.kv_splits);
    } else {
      rr.ke_c = s_c;
    }
    return rr;
  };

  if (warp_id < 4u) {
    // Epilogue WG (128 threads, tid == tid_wg)
    const uint32_t tmem_row_off = (warp_id * 32u) << 16;
    Ring<2u> acc_ring;

    for (uint64_t item = blockIdx.x; item < total_items; item += gridDim.x) {
      const uint32_t row = static_cast<uint32_t>(item / p.kv_splits);
      const uint32_t split_id = static_cast<uint32_t>(item - uint64_t(row) * p.kv_splits);
      const RowRange rr = compute_row_range(row, split_id);
      const int32_t s_c = (rr.ks < 0) ? 0 : rr.ks;

      for (uint32_t t = rr.t_begin; t < rr.t_end; ++t) {
        const uint32_t k0 = rr.kv_base + t * kTileK;
        float row_logit = 0.0f;

        for (uint32_t hc = 0u; hc < num_h_chunks; ++hc) {
          const uint32_t h0 = hc * 128u;
          const uint32_t h_cnt = (p.H - h0 < 128u) ? (p.H - h0) : 128u;
          const uint32_t a = acc_ring.stage;

          mbar_wait_parity(&smem.acc_full[a], acc_ring.phase);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          for (uint32_t c = 0u; c < h_cnt; c += 32u) {
            float s_vals[32];
            TCGen05::ld_32x32b_x32(
                tmem_base + a * 128u + c + tmem_row_off, reinterpret_cast<uint32_t*>(s_vals));
            TCGen05::wait_ld();
            const uint32_t lim = (h_cnt - c < 32u) ? (h_cnt - c) : 32u;
            const float* w_base = p.weights + int64_t(row) * int64_t(p.H) + int64_t(h0 + c);
            if (lim == 32u) {
#pragma unroll
              for (uint32_t j = 0u; j < 32u; ++j) {
                const float relu_s = (s_vals[j] > 0.0f) ? s_vals[j] : 0.0f;
                row_logit = fmaf(relu_s, __ldg(w_base + j), row_logit);
              }
            } else {
#pragma unroll
              for (uint32_t j = 0u; j < 32u; ++j) {
                if (j < lim) {
                  const float relu_s = (s_vals[j] > 0.0f) ? s_vals[j] : 0.0f;
                  row_logit = fmaf(relu_s, __ldg(w_base + j), row_logit);
                }
              }
            }
          }
          TCGen05::fence_before_thread_sync();
          __syncwarp();
          if (lane_id == 0u) {
            mbar_arrive(&smem.acc_empty[a]);
          }
          acc_ring.advance();
        }

        const int32_t k_idx = static_cast<int32_t>(k0 + tid);
        if (k_idx >= s_c && k_idx < rr.ke_c) {
          const uint32_t col = static_cast<uint32_t>(k_idx - rr.ks);
          if (col < p.max_seqlen_k) {
            if constexpr (!kUseMxScale) {
              row_logit *= __ldg(static_cast<const float*>(p.k_scales) + k_idx);
            }
            p.out[int64_t(row) * p.out_row_stride + int64_t(col)] = to_out_elem(row_logit);
          }
        }
      }

      if (p.clean_logits != 0u) {
        clean_row_split(
            p.out + int64_t(row) * p.out_row_stride, rr.ks, rr.ke_c, p.max_seqlen_k, split_id, p.kv_splits, tid);
      }
    }
  } else if (warp_id == 4u) {
    // Warp 4: Producer (3D TMA Q + 2D TMA K + direct pre-transposed MX scale loads)
    Ring<kStages> ring;
    constexpr uint32_t kStageTx = 2u * S::kTileBytes;

    for (uint64_t item = blockIdx.x; item < total_items; item += gridDim.x) {
      const uint32_t row = static_cast<uint32_t>(item / p.kv_splits);
      const uint32_t split_id = static_cast<uint32_t>(item - uint64_t(row) * p.kv_splits);
      const RowRange rr = compute_row_range(row, split_id);

      for (uint32_t t = rr.t_begin; t < rr.t_end; ++t) {
        const uint32_t k0 = rr.kv_base + t * kTileK;
        for (uint32_t hc = 0u; hc < num_h_chunks; ++hc) {
          const uint32_t h0 = hc * 128u;
          const uint32_t h_cnt = (p.H - h0 < 128u) ? (p.H - h0) : 128u;
          for (uint32_t dc = 0u; dc < num_d_chunks; ++dc) {
            const uint32_t s = ring.stage;
            mbar_wait_parity(&smem.stage_empty[s], ring.phase ^ 1u);
            __syncwarp();

            if constexpr (kUseMxScale) {
              const uint32_t* k_sf_ptr = static_cast<const uint32_t*>(p.k_scales);
              // Load directly into transposed tcgen05.cp 32x128b layout: uint4[lane] = {lane, +32, +64, +96}.
              uint32_t kv_w[4];
              uint32_t qv_w[4];
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t ki = k0 + lane_id + i * 32u;
                kv_w[i] = (ki < p.N) ? __ldg(k_sf_ptr + int64_t(ki) * int64_t(num_d_chunks) + dc) : 0u;
                const uint32_t hl = lane_id + i * 32u;
                if (p.has_q_scales != 0u) {
                  qv_w[i] = (hl < h_cnt)
                                ? __ldg(p.q_scales + (int64_t(row) * int64_t(p.H) + int64_t(h0 + hl)) *
                                                         int64_t(num_d_chunks) +
                                        dc)
                                : 0u;
                } else {
                  qv_w[i] = kUnitUe8m0x4;
                }
              }
              reinterpret_cast<uint4*>(smem.k_sf[s])[lane_id] =
                  make_uint4(kv_w[0], kv_w[1], kv_w[2], kv_w[3]);
              reinterpret_cast<uint4*>(smem.q_sf[s])[lane_id] =
                  make_uint4(qv_w[0], qv_w[1], qv_w[2], qv_w[3]);
              fence_proxy_async_shared();
              __syncwarp();
            }

            if (elect_one_lane()) {
              uint64_t* bar = &smem.stage_full[s];
              mbar_arrive_expect_tx(bar, kStageTx);
              const int32_t d_byte = static_cast<int32_t>(dc * S::kRowBytes);
              tma_load_2d(to_shared(smem.kv[s]), &tmap_k, d_byte, static_cast<int32_t>(k0), bar);
              tma_load_3d(
                  to_shared(smem.q[s]), &tmap_q, d_byte, static_cast<int32_t>(h0), static_cast<int32_t>(row), bar);
            }
            ring.advance();
          }
        }
      }
    }
  } else if (warp_id == 5u) {
    // Warp 5: MMA Issuer
    Ring<kStages> ring;
    Ring<2u> acc_ring;

    for (uint64_t item = blockIdx.x; item < total_items; item += gridDim.x) {
      const uint32_t row = static_cast<uint32_t>(item / p.kv_splits);
      const uint32_t split_id = static_cast<uint32_t>(item - uint64_t(row) * p.kv_splits);
      const RowRange rr = compute_row_range(row, split_id);

      for (uint32_t t = rr.t_begin; t < rr.t_end; ++t) {
        for (uint32_t hc = 0u; hc < num_h_chunks; ++hc) {
          const uint32_t a = acc_ring.stage;
          mbar_wait_parity(&smem.acc_empty[a], acc_ring.phase ^ 1u);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          for (uint32_t dc = 0u; dc < num_d_chunks; ++dc) {
            const uint32_t s = ring.stage;
            mbar_wait_parity(&smem.stage_full[s], ring.phase);
            __syncwarp();

            if (elect_one_lane()) {
              const uint32_t k_sf_col = tmem_base + kSfaColBase + s * 4u;
              const uint32_t q_sf_col = tmem_base + kSfbColBase + s * 4u;
              if constexpr (kUseMxScale) {
                TCGen05::cp_32x128b_warpx4(k_sf_col, TCGen05::make_sf_desc(smem.k_sf[s]));
                TCGen05::cp_32x128b_warpx4(q_sf_col, TCGen05::make_sf_desc(smem.q_sf[s]));
              }
              const uint64_t a_desc = kFp4 ? TCGen05::make_sw64_desc(smem.kv[s])
                                           : TCGen05::make_sw128_desc(smem.kv[s]);
              const uint64_t b_desc = kFp4 ? TCGen05::make_sw64_desc(smem.q[s])
                                           : TCGen05::make_sw128_desc(smem.q[s]);
              issue_mma_d128<kFp4, kUseMxScale>(
                  tmem_base + a * 128u, a_desc, b_desc, k_sf_col, q_sf_col, dc > 0u);
              TCGen05::commit(&smem.stage_empty[s]);
            }
            ring.advance();
          }

          __syncwarp();
          if (elect_one_lane()) {
            TCGen05::commit(&smem.acc_full[a]);
          }
          acc_ring.advance();
        }
      }
    }

    __syncwarp();
    if (elect_one_lane()) {
      TCGen05::commit(&smem.drain_bar);
    }
    mbar_wait_parity(&smem.drain_bar, 0u);
  }

  __syncthreads();
  if (warp_id == 5u) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
    if (elect_one_lane()) {
      pdl_trigger_secondary();
    }
  }
#else
  (void)tmap_q;
  (void)tmap_k;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Host Launch Helpers (100% CUDA Graph Safe, Zero Host-Device Sync)
// ---------------------------------------------------------------------------

inline CUtensorMap make_tma_2d(
    const void* base,
    CUtensorMapDataType dtype,
    CUtensorMapSwizzle swizzle,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride1_bytes,
    uint32_t box0,
    uint32_t box1) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {stride1_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  CUtensorMap tmap{};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      dtype,
      2u,
      const_cast<void*>(base),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS)
      << "cuTensorMapEncodeTiled (2D) failed with CUresult=" << static_cast<int>(res);
  return tmap;
}

inline CUtensorMap make_tma_3d(
    const void* base,
    CUtensorMapDataType dtype,
    CUtensorMapSwizzle swizzle,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t dim2,
    uint64_t stride1_bytes,
    uint64_t stride2_bytes,
    uint32_t box0,
    uint32_t box1,
    uint32_t box2) {
  const cuuint64_t global_dim[3] = {dim0, dim1, dim2};
  const cuuint64_t global_strides[2] = {stride1_bytes, stride2_bytes};
  const cuuint32_t box_dim[3] = {box0, box1, box2};
  const cuuint32_t elem_strides[3] = {1u, 1u, 1u};
  CUtensorMap tmap{};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      dtype,
      3u,
      const_cast<void*>(base),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS)
      << "cuTensorMapEncodeTiled (3D) failed with CUresult=" << static_cast<int>(res);
  return tmap;
}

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

template <bool kFp4, bool kUseMxScale>
inline void ensure_fast_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      dsa_mqa_prefill_h32_d128_kernel<kFp4, kUseMxScale>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <bool kFp4, bool kUseMxScale>
inline void ensure_gen_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      dsa_mqa_prefill_general_kernel<kFp4, kUseMxScale>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

inline uint32_t choose_fast_kv_splits(uint32_t num_q_blocks, uint32_t max_kv_tiles, uint32_t sm_count) {
  if (max_kv_tiles <= 1u) return 1u;
  if (num_q_blocks < sm_count) {
    const uint32_t min_s = std::min(max_kv_tiles, div_ceil_u32(sm_count, num_q_blocks));
    const uint32_t max_s = std::min(max_kv_tiles, std::max(min_s, max_kv_tiles / 8u));
    const uint32_t hi_s = std::min(max_s, min_s * 4u);
    uint32_t best_s = min_s;
    double best_eff = 0.0;
    for (uint32_t s = min_s; s <= hi_s; ++s) {
      const uint64_t items = uint64_t(num_q_blocks) * uint64_t(s);
      const uint64_t waves = (items + sm_count - 1u) / sm_count;
      const double eff = double(items) / double(waves * sm_count);
      if (eff > best_eff + 0.02) {
        best_eff = eff;
        best_s = s;
        if (best_eff >= 0.96) break;
      }
    }
    return best_s;
  }
  if (num_q_blocks < sm_count * 12u && max_kv_tiles >= 32u) {
    const uint32_t max_s = std::min(4u, max_kv_tiles / 16u);
    uint32_t best_s = 1u;
    const uint64_t w1 = (uint64_t(num_q_blocks) + sm_count - 1u) / sm_count;
    double best_eff = double(num_q_blocks) / double(w1 * sm_count);
    if (best_eff < 0.96) {
      for (uint32_t s = 2u; s <= max_s; ++s) {
        const uint64_t items = uint64_t(num_q_blocks) * uint64_t(s);
        const uint64_t waves = (items + sm_count - 1u) / sm_count;
        const double eff = double(items) / double(waves * sm_count);
        if (eff > best_eff + 0.03) {
          best_eff = eff;
          best_s = s;
          if (best_eff >= 0.96) break;
        }
      }
    }
    return best_s;
  }
  return 1u;
}

template <bool kUseMxScale>
inline void launch_fast_h32_d128(
    const void* q_ptr,
    const uint32_t* q_scales_ptr,
    const void* k_ptr,
    const void* k_scales_ptr,
    const float* weights_ptr,
    const int32_t* ks_ptr,
    const int32_t* ke_ptr,
    OutElemT* out_ptr,
    int64_t out_row_stride,
    uint32_t M,
    uint32_t N,
    uint32_t max_seqlen_k,
    bool has_q_scales,
    bool clean_logits,
    int dev_id,
    cudaStream_t stream) {
  using S = FastSmem<kIsFp4>;
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(S)) + 1024u;
  static_assert(kSmemBytes <= kSmemBudget, "FastSmem exceeds Blackwell 227 KiB dynamic SMEM budget");
  constexpr uint32_t kRowBytes = S::kRowBytes;
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;

  ensure_fast_smem_configured<kIsFp4, kUseMxScale>(dev_id, kSmemBytes);

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t num_q_blocks = div_ceil_u32(M, kFastBlockQ);
  const uint32_t max_kv_tiles = std::max(1u, div_ceil_u32(N, kTileK));
  const uint32_t kv_splits = choose_fast_kv_splits(num_q_blocks, max_kv_tiles, sm_count);
  const uint64_t total_items = uint64_t(num_q_blocks) * uint64_t(kv_splits);
  const uint32_t grid_x = static_cast<uint32_t>(std::min<uint64_t>(sm_count, total_items));

  const CUtensorMap tmap_q = make_tma_2d(
      q_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, kSwizzle,
      uint64_t(kRowBytes), uint64_t(M) * uint64_t(kFastHeads), uint64_t(kRowBytes),
      kRowBytes, kFastN);
  const CUtensorMap tmap_k = make_tma_2d(
      k_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, kSwizzle,
      uint64_t(kRowBytes), uint64_t(N), uint64_t(kRowBytes),
      kRowBytes, kTileK);

  FastParams fp{};
  fp.q_scales_u32 = q_scales_ptr;
  fp.k_scales = k_scales_ptr;
  fp.weights = weights_ptr;
  fp.cu_seqlen_ks = ks_ptr;
  fp.cu_seqlen_ke = ke_ptr;
  fp.out = out_ptr;
  fp.out_row_stride = out_row_stride;
  fp.M = M;
  fp.N = N;
  fp.max_seqlen_k = max_seqlen_k;
  fp.kv_splits = kv_splits;
  fp.has_q_scales = has_q_scales ? 1u : 0u;
  fp.clean_logits = clean_logits ? 1u : 0u;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, dsa_mqa_prefill_h32_d128_kernel<kIsFp4, kUseMxScale>, tmap_q, tmap_k, fp));
}

template <bool kUseMxScale>
inline void launch_general(
    const void* q_ptr,
    const uint32_t* q_scales_ptr,
    const void* k_ptr,
    const void* k_scales_ptr,
    const float* weights_ptr,
    const int32_t* ks_ptr,
    const int32_t* ke_ptr,
    OutElemT* out_ptr,
    int64_t out_row_stride,
    uint32_t M,
    uint32_t N,
    uint32_t H,
    uint32_t num_d_chunks,
    uint32_t max_seqlen_k,
    bool has_q_scales,
    bool clean_logits,
    int dev_id,
    cudaStream_t stream) {
  using S = GenSmem<kIsFp4>;
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(S)) + 1024u;
  static_assert(kSmemBytes <= kSmemBudget, "GenSmem exceeds Blackwell 227 KiB dynamic SMEM budget");
  constexpr uint32_t kRowBytes = S::kRowBytes;
  constexpr CUtensorMapSwizzle kSwizzle =
      kIsFp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;

  ensure_gen_smem_configured<kIsFp4, kUseMxScale>(dev_id, kSmemBytes);

  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t max_kv_tiles = std::max(1u, div_ceil_u32(N, kTileK));
  uint32_t kv_splits = 1u;
  if (M < sm_count && max_kv_tiles > 1u) {
    kv_splits = std::min(sm_count / M, max_kv_tiles);
    if (kv_splits < 1u) kv_splits = 1u;
  }
  const uint64_t total_items = uint64_t(M) * uint64_t(kv_splits);
  const uint32_t grid_x = static_cast<uint32_t>(std::min<uint64_t>(sm_count, total_items));

  const uint64_t d_bytes = uint64_t(num_d_chunks) * uint64_t(kRowBytes);
  const CUtensorMap tmap_q = make_tma_3d(
      q_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, kSwizzle,
      d_bytes, uint64_t(H), uint64_t(M),
      d_bytes, uint64_t(H) * d_bytes,
      kRowBytes, 128u, 1u);
  const CUtensorMap tmap_k = make_tma_2d(
      k_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, kSwizzle,
      d_bytes, uint64_t(N), d_bytes,
      kRowBytes, kTileK);

  GenParams gp{};
  gp.q_scales = q_scales_ptr;
  gp.k_scales = k_scales_ptr;
  gp.weights = weights_ptr;
  gp.cu_seqlen_ks = ks_ptr;
  gp.cu_seqlen_ke = ke_ptr;
  gp.out = out_ptr;
  gp.out_row_stride = out_row_stride;
  gp.M = M;
  gp.N = N;
  gp.H = H;
  gp.num_d_chunks = num_d_chunks;
  gp.max_seqlen_k = max_seqlen_k;
  gp.kv_splits = kv_splits;
  gp.has_q_scales = has_q_scales ? 1u : 0u;
  gp.clean_logits = clean_logits ? 1u : 0u;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(192u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, dsa_mqa_prefill_general_kernel<kIsFp4, kUseMxScale>, tmap_q, tmap_k, gp));
}

// ---------------------------------------------------------------------------
// TVM-FFI Dtype Helpers & Entrypoint (`RunDsaMqaLogitsPrefill`)
// ---------------------------------------------------------------------------

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunDsaMqaLogitsPrefill(
    tvm::ffi::TensorView q_u8,
    tvm::ffi::TensorView q_scales,
    tvm::ffi::TensorView k_u8,
    tvm::ffi::TensorView k_scales,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView cu_seqlen_ks,
    tvm::ffi::TensorView cu_seqlen_ke,
    tvm::ffi::TensorView out,
    int32_t has_q_scales_i32,
    int32_t clean_logits_i32) {
  TVM_FFI_ICHECK_EQ(q_u8.device().device_type, kDLCUDA);
  const int dev_id = q_u8.device().device_id;
  auto check_same_cuda = [dev_id](const tvm::ffi::TensorView& t, const char* name) {
    TVM_FFI_ICHECK(t.device().device_type == kDLCUDA && t.device().device_id == dev_id)
        << name << " must reside on the same CUDA device as q";
  };
  check_same_cuda(k_u8, "k");
  check_same_cuda(k_scales, "k_scales");
  check_same_cuda(weights, "weights");
  check_same_cuda(cu_seqlen_ks, "cu_seqlen_ks");
  check_same_cuda(cu_seqlen_ke, "cu_seqlen_ke");
  check_same_cuda(out, "out");
  if (has_q_scales_i32 != 0) {
    check_same_cuda(q_scales, "q_scales");
  }

  TVM_FFI_ICHECK_EQ(q_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k_u8.ndim(), 2);
  TVM_FFI_ICHECK_EQ(weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ks.ndim(), 1);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ke.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);

  TVM_FFI_ICHECK(is_u8(q_u8) && q_u8.IsContiguous());
  TVM_FFI_ICHECK(is_u8(k_u8) && k_u8.IsContiguous());
  TVM_FFI_ICHECK(is_fp32(weights) && weights.IsContiguous());
  TVM_FFI_ICHECK(is_i32(cu_seqlen_ks) && cu_seqlen_ks.IsContiguous());
  TVM_FFI_ICHECK(is_i32(cu_seqlen_ke) && cu_seqlen_ke.IsContiguous());
  TVM_FFI_ICHECK(k_scales.IsContiguous());
  if constexpr (kOutBf16) {
    TVM_FFI_ICHECK(is_bf16(out));
  } else {
    TVM_FFI_ICHECK(is_fp32(out));
  }
  TVM_FFI_ICHECK_EQ(out.stride(1), 1);

  const int64_t M64 = q_u8.size(0);
  const int64_t H64 = q_u8.size(1);
  const int64_t D_bytes64 = q_u8.size(2);
  const int64_t N64 = k_u8.size(0);
  const int64_t max_k64 = out.size(1);

  constexpr int64_t kRowBytes = kIsFp4 ? 64 : 128;
  constexpr int64_t kI32Max = 0x7FFFFFFFLL;

  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_LE(M64, kI32Max);
  TVM_FFI_ICHECK_GE(N64, 0);
  TVM_FFI_ICHECK_LE(N64, kI32Max);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_LE(H64, kI32Max);
  TVM_FFI_ICHECK_LE(M64 * H64, kI32Max) << "M * H exceeds int32 TMA coordinate range";
  TVM_FFI_ICHECK_GE(D_bytes64, kRowBytes);
  TVM_FFI_ICHECK_EQ(D_bytes64 % kRowBytes, 0);
  TVM_FFI_ICHECK_EQ(k_u8.size(1), D_bytes64);
  TVM_FFI_ICHECK_EQ(weights.size(0), M64);
  TVM_FFI_ICHECK_EQ(weights.size(1), H64);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ks.size(0), M64);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ke.size(0), M64);
  TVM_FFI_ICHECK_EQ(out.size(0), M64);
  TVM_FFI_ICHECK_GE(max_k64, 0);
  TVM_FFI_ICHECK_LE(max_k64, kI32Max);
  if (M64 > 1) {
    TVM_FFI_ICHECK_GE(out.stride(0), max_k64);
  }

  const int64_t num_d_chunks64 = D_bytes64 / kRowBytes;
  const bool k_scales_is_i32 = is_i32(k_scales);
  const bool k_scales_is_fp32 = is_fp32(k_scales);
  const bool has_q_scales = (has_q_scales_i32 != 0);
  const bool clean_logits = (clean_logits_i32 != 0);

  if constexpr (kIsFp4) {
    TVM_FFI_ICHECK(k_scales_is_i32) << "MXFP4 requires int32 UE8M0x4 k_scales";
    TVM_FFI_ICHECK(has_q_scales) << "MXFP4 requires int32 UE8M0x4 q_scales";
  } else {
    TVM_FFI_ICHECK(k_scales_is_i32 || k_scales_is_fp32) << "FP8 requires int32 or float32 k_scales";
    if (k_scales_is_fp32) {
      TVM_FFI_ICHECK(!has_q_scales) << "FP8 with float32 k_scales does not accept q_scales";
    }
  }

  if (k_scales_is_i32) {
    if (num_d_chunks64 == 1) {
      TVM_FFI_ICHECK((k_scales.ndim() == 1 && k_scales.size(0) == N64) ||
                     (k_scales.ndim() == 2 && k_scales.size(0) == N64 && k_scales.size(1) == 1));
    } else {
      TVM_FFI_ICHECK(k_scales.ndim() == 2 && k_scales.size(0) == N64 && k_scales.size(1) == num_d_chunks64);
    }
  } else {
    TVM_FFI_ICHECK((k_scales.ndim() == 1 && k_scales.size(0) == N64) ||
                   (k_scales.ndim() == 2 && k_scales.size(0) == N64 && k_scales.size(1) == 1));
  }

  if (has_q_scales) {
    TVM_FFI_ICHECK(is_i32(q_scales) && q_scales.IsContiguous());
    if (num_d_chunks64 == 1) {
      TVM_FFI_ICHECK((q_scales.ndim() == 2 && q_scales.size(0) == M64 && q_scales.size(1) == H64) ||
                     (q_scales.ndim() == 3 && q_scales.size(0) == M64 && q_scales.size(1) == H64 &&
                      q_scales.size(2) == 1));
    } else {
      TVM_FFI_ICHECK(q_scales.ndim() == 3 && q_scales.size(0) == M64 && q_scales.size(1) == H64 &&
                     q_scales.size(2) == num_d_chunks64);
    }
  }

  if (M64 == 0 || max_k64 == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  auto* out_ptr = static_cast<OutElemT*>(out.data_ptr());
  const int64_t out_row_stride = out.stride(0);
  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t num_d_chunks = static_cast<uint32_t>(num_d_chunks64);
  const uint32_t max_seqlen_k = static_cast<uint32_t>(max_k64);

  if (N == 0u) {
    if (clean_logits) {
      const uint32_t sm_count = get_sm_count_cached(dev_id);
      const uint32_t grid_x = std::min<uint32_t>(M, sm_count * 4u);
      fill_neg_inf_kernel<<<grid_x, 256u, 0, stream>>>(out_ptr, out_row_stride, M, max_seqlen_k);
      TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    }
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q_u8.data_ptr()) & 15u, 0u) << "q must be 16-byte aligned";
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k_u8.data_ptr()) & 15u, 0u) << "k must be 16-byte aligned";

  const bool use_fast = (H == kFastHeads && num_d_chunks == 1u);
  const auto* ks_ptr = static_cast<const int32_t*>(cu_seqlen_ks.data_ptr());
  const auto* ke_ptr = static_cast<const int32_t*>(cu_seqlen_ke.data_ptr());
  const auto* q_sf_ptr = has_q_scales ? static_cast<const uint32_t*>(q_scales.data_ptr()) : nullptr;
  const auto* w_ptr = static_cast<const float*>(weights.data_ptr());

  if constexpr (kIsFp4) {
    if (use_fast) {
      launch_fast_h32_d128<true>(
          q_u8.data_ptr(), q_sf_ptr, k_u8.data_ptr(), k_scales.data_ptr(), w_ptr,
          ks_ptr, ke_ptr, out_ptr, out_row_stride, M, N, max_seqlen_k, true, clean_logits, dev_id, stream);
    } else {
      launch_general<true>(
          q_u8.data_ptr(), q_sf_ptr, k_u8.data_ptr(), k_scales.data_ptr(),
          w_ptr, ks_ptr, ke_ptr, out_ptr, out_row_stride,
          M, N, H, num_d_chunks, max_seqlen_k, true, clean_logits, dev_id, stream);
    }
  } else {
    if (k_scales_is_i32) {
      if (use_fast) {
        launch_fast_h32_d128<true>(
            q_u8.data_ptr(), q_sf_ptr, k_u8.data_ptr(), k_scales.data_ptr(), w_ptr,
            ks_ptr, ke_ptr, out_ptr, out_row_stride, M, N, max_seqlen_k, has_q_scales, clean_logits, dev_id, stream);
      } else {
        launch_general<true>(
            q_u8.data_ptr(), q_sf_ptr, k_u8.data_ptr(), k_scales.data_ptr(),
            w_ptr, ks_ptr, ke_ptr, out_ptr, out_row_stride,
            M, N, H, num_d_chunks, max_seqlen_k, has_q_scales, clean_logits, dev_id, stream);
      }
    } else {
      if (use_fast) {
        launch_fast_h32_d128<false>(
            q_u8.data_ptr(), nullptr, k_u8.data_ptr(), k_scales.data_ptr(), w_ptr,
            ks_ptr, ke_ptr, out_ptr, out_row_stride, M, N, max_seqlen_k, false, clean_logits, dev_id, stream);
      } else {
        launch_general<false>(
            q_u8.data_ptr(), nullptr, k_u8.data_ptr(), k_scales.data_ptr(),
            w_ptr, ks_ptr, ke_ptr, out_ptr, out_row_stride,
            M, N, H, num_d_chunks, max_seqlen_k, false, clean_logits, dev_id, stream);
      }
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaMqaLogitsPrefill);
