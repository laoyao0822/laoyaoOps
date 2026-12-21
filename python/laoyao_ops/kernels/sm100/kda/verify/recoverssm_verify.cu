// Blackwell SM100/SM103 KDA RecoverSSM Verify & Deferred Fused Verify (`kda_recoverssm_verify`).
//
// Compile-time specialization:
//   -DLAOYAO_KDA_STATE_BF16=0 : FP32 ssm_state
//       - Low/medium B*H: Cluster-Split (1/2/4/8 CTAs per head, DSMEM RMSNorm exchange,
//                         release/acquire cluster barrier ordering peer reads before rank-0 writes)
//       - Medium/large:   Persistent Head-Partitioned Strided-K Warp-Specialized (256 scan @ 160 regs +
//                         2x128 prep @ 96 regs, cp.async.L2::128B staging, L2::evict_first 64 KB
//                         state page, L1::no_allocate.L2::evict_first state writeback, bulk-stored DS conv_state)
//   -DLAOYAO_KDA_STATE_BF16=1 : BF16 ssm_state
//       - Contiguous DS (Standard & Deferred): Persistent 5-warp Head-Partitioned Warp-Specialized SM103
//                         tcgen05 (4 compute warps + 1 producer warp, 1D bulk activation/weight/bias/cache
//                         staging, 4D SWIZZLE_128B TMA state load & overlapped half-0/half-1 TMA store,
//                         4x(M=128,N=32,K=16) ping-pong tcgen05 fold, bulk-stored rolled DS conv_state)
//       - SD / General:   Persistent 4-warp SM103 tcgen05 (cta_group::1, kind::f16, M=128 N=16 K=16,
//                         4D SWIZZLE_128B TMA load & overlapped 4D TMA store, immediate unnormalized
//                         bf16_split UMMA overlapping couplings, conv roll, and kg writes)
//
// 100% general dynamic across arbitrary B >= 0, H >= 1, 1 <= qlen <= max_Q <= 8 (uniform & varlen),
// SD & DS conv_state (BF16|FP32), bounded & unbounded gates, optional fused f_b_proj (mma.sync),
// optional fused sigmoid-gated RMSNorm, optional fused token_indx (int32|int64) gather/scatter
// + in-kernel trailing padding zero-fill, slot-0 padding sink, rec < 0 scratch safety, PDL, and
// zero Host-Device synchronization (100% CUDA Graph safe).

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

#ifndef LAOYAO_KDA_STATE_BF16
#error "LAOYAO_KDA_STATE_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_KDA_OUT_MXFP8
#define LAOYAO_KDA_OUT_MXFP8 0
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kStateBf16 = (LAOYAO_KDA_STATE_BF16 != 0);
[[maybe_unused]] constexpr bool kOutMxfp8 = (LAOYAO_KDA_OUT_MXFP8 != 0);
constexpr uint32_t kHeadDim = 128u;
[[maybe_unused]] constexpr float kL2NormEps = 1e-6f;
constexpr uint32_t kMaxCachedDevices = 64u;

#if LAOYAO_KDA_STATE_BF16
constexpr uint32_t kProbes = 16u;
constexpr uint32_t kBKGroupBytes = kProbes * 16u + 16u;  // 272 bytes (136 bf16, bank-conflict-free)
constexpr uint32_t kBKGroupBf16 = kBKGroupBytes / 2u;    // 136 bf16
// tcgen05.mma kind::f16 idesc: D=F32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10), N=16 (2<<17), M=128 (8<<24)
[[maybe_unused]] constexpr uint32_t kTcF16Idesc =
    (1u << 4) | (1u << 7) | (1u << 10) | ((kProbes >> 3) << 17) | ((kHeadDim >> 4) << 24);
// tcgen05.mma kind::f16 idesc for M=128, N=8, K=16 (TMEM-pinned f_b_proj TS mode)
[[maybe_unused]] constexpr uint32_t kTcF16IdescN8 =
    (1u << 4) | (1u << 7) | (1u << 10) | ((8u >> 3) << 17) | ((kHeadDim >> 4) << 24);
// tcgen05.mma kind::f16 idesc for M=128, N=64, K=16 (Deferred 2-pass half-tile fold)
[[maybe_unused]] constexpr uint32_t kTcF16IdescN64 =
    (1u << 4) | (1u << 7) | (1u << 10) | ((64u >> 3) << 17) | ((kHeadDim >> 4) << 24);
#endif

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

// ---------------------------------------------------------------------------
// Kernel Parameters (100% dynamic strides & flags, zero shape whitelists)
// ---------------------------------------------------------------------------

struct VerifyParams {
  const __nv_bfloat16* qkv;            // [T, 3*H*128] bf16 (row-strided)
  const __nv_bfloat16* raw_g_or_fa;    // [T, H*128] or [T, 128] bf16 (row-strided)
  const __nv_bfloat16* f_b_weight;     // [H*128, 128] bf16 (contiguous when fuse_fb != 0)
  const __nv_bfloat16* raw_beta;       // [T, H] bf16 (row-strided)
  const __nv_bfloat16* o_gate;         // [T, H*128] bf16 (row-strided when fuse_onorm != 0)
  const float* conv_weight;            // [3*H*128, 4] fp32
  const float* a_log;                  // [H] fp32
  const float* dt_bias;                // [H*128] fp32
  const void* norm_weight;             // [128] bf16|fp32 (when fuse_onorm != 0)
  void* conv_state;                    // [num_slots, ...] bf16|fp32
  void* ssm_state;                     // [num_slots, H, 128, 128] fp32|bf16
  const int32_t* state_indices;        // [B]
  const int32_t* query_start_loc;      // [B+1]
  const int32_t* record_rows;          // [B]
  const int32_t* pending_accepted;     // [pending_len]
  const void* token_indx;              // [token_indx_len] int32|int64 (nullptr when unindexed)
  float* correction_cache;             // [max_reqs, H, max_Q, 128] fp32
  __nv_bfloat16* key_gate_cache;       // [max_reqs, H, max_Q, 256] bf16
#if LAOYAO_KDA_OUT_MXFP8
  uint8_t* out_q;                      // [T, H*128] float8_e4m3fn contiguous (16B aligned)
  uint8_t* out_sf;                     // SWIZZLE_32_4_4 [padded_T*H*4] or linear [T, H*4] uint8
#else
  __nv_bfloat16* out;                  // [T, H*128] bf16 (row-strided)
#endif

  int64_t qkv_row_stride;
  int64_t g_row_stride;
  int64_t beta_row_stride;
  int64_t ogate_row_stride;
#if !LAOYAO_KDA_OUT_MXFP8
  int64_t out_row_stride;
#endif

  int64_t conv_stride_slot;
  int64_t conv_stride_dim;
  int64_t conv_stride_tap;

  int64_t ssm_stride_slot;
  int64_t ssm_stride_head;

  int64_t corr_stride_req;
  int64_t corr_stride_head;
  int64_t corr_stride_pos;

  int64_t kg_stride_req;
  int64_t kg_stride_head;
  int64_t kg_stride_pos;

  uint32_t B;
  uint32_t H;
#if LAOYAO_KDA_OUT_MXFP8
  uint32_t T;
  uint32_t swizzled;
#endif
  uint32_t max_Q;
  uint32_t conv_state_len;
  float scale;
  float lower_bound;
  float norm_eps;

  uint32_t use_lower_bound;
  uint32_t fuse_fb;
  uint32_t fuse_onorm;
  uint32_t conv_is_fp32;
  uint32_t norm_w_is_fp32;
  uint32_t fa_aligned_8b;
  uint32_t prefetch_flags;  // bit0=qkv_16b, bit1=g_16b, bit2=conv_sd_16b
  uint32_t token_indx_is_i64;
  uint32_t token_indx_len;
  uint32_t sm_count;
};

struct HeadPartition {
  uint32_t head;
  uint32_t req_first;
  uint32_t req_stride;
  uint32_t count;
  uint32_t lin_first;
  uint32_t lin_stride;
  bool head_sticky;
};

// ---------------------------------------------------------------------------
// Compile-time helpers & Device Primitives
// ---------------------------------------------------------------------------

__host__ __device__ constexpr uint32_t next_pow2_u32(uint32_t x) {
  uint32_t p = 1u;
  while (p < x) p <<= 1;
  return p;
}

__host__ __device__ [[maybe_unused]] constexpr uint32_t a_pair_idx(uint32_t t, uint32_t s) {
  return (t * (t - 1u)) / 2u + s;
}

__host__ __device__ [[maybe_unused]] constexpr uint32_t b_pair_idx(uint32_t Q, uint32_t t, uint32_t s) {
  return (Q * (Q - 1u)) / 2u + (t * (t + 1u)) / 2u + s;
}

// Encodes (is_b | (norm_a << 8) | (norm_b << 16)) for fused norm+coupling index `idx < Q*Q`.
__host__ __device__ [[maybe_unused]] constexpr uint32_t encode_pair_norm_meta(uint32_t Q, uint32_t idx) {
  const uint32_t n_a = (Q * (Q - 1u)) / 2u;
  const uint32_t nc = Q * Q;
  if (idx < n_a) {
    for (uint32_t t = 1u; t < Q; ++t) {
      const uint32_t row_start = (t * (t - 1u)) / 2u;
      if (idx < row_start + t) {
        const uint32_t s = idx - row_start;
        return ((nc + s) << 8) | ((nc + t) << 16);
      }
    }
  } else {
    const uint32_t rem = idx - n_a;
    for (uint32_t t = 0u; t < Q; ++t) {
      const uint32_t row_start = (t * (t + 1u)) / 2u;
      if (rem < row_start + t + 1u) {
        const uint32_t s = rem - row_start;
        return 1u | ((nc + s) << 8) | ((nc + Q + t) << 16);
      }
    }
  }
  return 0u;
}

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kBegin, uint32_t kEnd, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
  if constexpr (kBegin < kEnd) {
    fn(std::integral_constant<uint32_t, kBegin>{});
    static_for<kBegin + 1u, kEnd>(fn);
  }
}

template <bool kIndexed>
__device__ __forceinline__ int64_t map_tok_row(const VerifyParams& p, int32_t logical_idx) {
  if constexpr (kIndexed) {
    if (p.token_indx_is_i64 != 0u) {
      return static_cast<const int64_t*>(p.token_indx)[logical_idx];
    }
    return static_cast<int64_t>(static_cast<const int32_t*>(p.token_indx)[logical_idx]);
  } else {
    (void)p;
    return static_cast<int64_t>(logical_idx);
  }
}

__device__ __forceinline__ void pdl_wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger_secondary() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ float shfl_xor_f32(float v, uint32_t offset) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(offset));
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

#if !LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    v += shfl_xor_f32(v, off);
  }
  return v;
}
#endif

__device__ __forceinline__ float quad_sum_f32(const float r[4]) {
  return (r[0] + r[2]) + (r[1] + r[3]);
}

template <uint32_t kStage, uint32_t kRem, uint32_t kMax>
__device__ __forceinline__ void scatter_reduce_step(
    float (&vals)[kMax], uint32_t lane, uint32_t& selected) {
  constexpr uint32_t kOffset = 16u >> kStage;
  if constexpr (kRem > 1u) {
    constexpr uint32_t kHalf = kRem >> 1;
    const bool upper = (lane & kOffset) != 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kHalf; ++i) {
      const float send = upper ? vals[i] : vals[i + kHalf];
      const float keep = upper ? vals[i + kHalf] : vals[i];
      vals[i] = keep + shfl_xor_f32(send, kOffset);
    }
    if (upper) selected += kHalf;
  } else {
    vals[0] += shfl_xor_f32(vals[0], kOffset);
  }
  if constexpr (kStage + 1u < 5u) {
    scatter_reduce_step<kStage + 1u, (kRem > 1u ? (kRem >> 1) : 1u)>(vals, lane, selected);
  }
}

template <uint32_t kCount>
__device__ __forceinline__ void warp_scatter_reduce(
    float (&vals)[kCount], uint32_t lane, float& out_val, uint32_t& out_idx) {
  uint32_t sel = 0u;
  scatter_reduce_step<0u, kCount>(vals, lane, sel);
  out_val = vals[0];
  out_idx = sel;
}

// Fast SM103 SFU math (compact: zero libdevice log1pf bloat / register explosion!).
__device__ __forceinline__ float fast_exp(float x) {
  float out;
  asm("{\n\t"
      ".reg .f32 t;\n\t"
      "mul.f32 t, %1, 0f3FB8AA3B;\n\t"
      "ex2.approx.ftz.f32 %0, t;\n\t"
      "}"
      : "=f"(out)
      : "f"(x));
  return out;
}

__device__ __forceinline__ float fast_rsqrt(float x) {
  float out;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ float fast_tanh(float x) {
  float out;
  asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return fmaf(0.5f, fast_tanh(0.5f * x), 0.5f);
}

__device__ __forceinline__ float fast_silu(float x) {
  const float hx = 0.5f * x;
  return fmaf(hx, fast_tanh(hx), hx);
}
#else
__device__ __forceinline__ float fast_rcp(float x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return fast_rcp(1.0f + fast_exp(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
  return x * fast_sigmoid(x);
}
#endif

__device__ __forceinline__ float fast_softplus(float s) {
  if (s > 20.0f) return s;
  const float t = 1.0f + fast_exp(s);
  float l2;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(l2) : "f"(t));
  return l2 * 0.6931471805599453f;
}

__device__ __forceinline__ float kda_gate_decay(
    float raw_g, float a_exp, float bias, float lower_bound, uint32_t use_lower_bound) {
  const float s = raw_g + bias;
  const float g = (use_lower_bound != 0u) ? (lower_bound * fast_sigmoid(a_exp * s)) : (-a_exp * fast_softplus(s));
  return fast_exp(g);
}

__device__ __forceinline__ float load_norm_w(const void* base, uint32_t idx, uint32_t is_fp32) {
  if (is_fp32 != 0u) {
    return static_cast<const float*>(base)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
}

#if !LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ uint2 load_u32x2_nc(const void* ptr) {
  return __ldg(reinterpret_cast<const uint2*>(ptr));
}
#endif

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if !LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ uint2 load_smem_u32x2(const void* ptr) {
  return *reinterpret_cast<const uint2*>(ptr);
}
#endif

__device__ __forceinline__ float4 load_smem_f32x4(const void* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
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

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ void mul2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
#endif

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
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

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ void bulk_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void bulk_load_1d_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;\n\t"
      "}"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar))
      : "memory");
}
#endif

__device__ __forceinline__ void bulk_store_1d_evict_first(
    void* gmem_dst, const void* smem_src, uint32_t bytes) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, pol;\n\t"
      "}"
      ::"l"(gmem_dst), "r"(to_shared(smem_src)), "r"(bytes)
      : "memory");
}

__device__ __forceinline__ void st_global_na_bf16(__nv_bfloat16* ptr, __nv_bfloat16 val) {
  const uint16_t raw = *reinterpret_cast<const uint16_t*>(&val);
  asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(ptr), "h"(raw) : "memory");
}

__device__ __forceinline__ void st_global_na_f32(float* ptr, float val) {
  asm volatile("st.global.L1::no_allocate.f32 [%0], %1;" ::"l"(ptr), "f"(val) : "memory");
}

// Head-Partitioned Stride-K assignment: when gridDim.x >= H, each CTA owns a single head
// (zero f_b_weight/conv_weight/dt_bias reloads) and strides through req = k, k+K, ...
// Guarantees optimal active-request balance (max - min <= 1) for any CUDA-Graph padding
// B_active <= B_pad, processes all active items before padding, and keeps adjacent CTAs on
// contiguous requests for L1/L2 spatial locality.
__device__ __forceinline__ HeadPartition make_head_partition(
    uint32_t B, uint32_t H, uint32_t sm_count) {
  HeadPartition hp{};
  const uint32_t total_items = B * H;
  if (H > 0u && gridDim.x >= H) {
    const uint32_t ctas_per_sm = (sm_count > 0u) ? (gridDim.x / sm_count) : 1u;
    const uint32_t lin_cta =
        (ctas_per_sm > 1u && gridDim.x == ctas_per_sm * sm_count)
            ? ((blockIdx.x % sm_count) * ctas_per_sm + (blockIdx.x / sm_count))
            : blockIdx.x;
    const uint32_t base_k = gridDim.x / H;
    const uint32_t rem_k = gridDim.x - base_k * H;
    const uint32_t split_cta = rem_k * (base_k + 1u);
    uint32_t my_k, my_K;
    if (lin_cta < split_cta) {
      hp.head = lin_cta / (base_k + 1u);
      my_k = lin_cta - hp.head * (base_k + 1u);
      my_K = base_k + 1u;
    } else {
      const uint32_t r2 = lin_cta - split_cta;
      hp.head = rem_k + r2 / base_k;
      my_k = r2 - (hp.head - rem_k) * base_k;
      my_K = base_k;
    }
    hp.req_first = my_k;
    hp.req_stride = my_K;
    hp.count = (my_k < B) ? ((B - my_k + my_K - 1u) / my_K) : 0u;
    hp.head_sticky = true;
  } else {
    hp.lin_first = blockIdx.x;
    hp.lin_stride = gridDim.x;
    hp.count = (blockIdx.x < total_items) ? ((total_items - blockIdx.x + gridDim.x - 1u) / gridDim.x) : 0u;
    hp.head_sticky = false;
  }
  return hp;
}

__device__ __forceinline__ void head_partition_item(
    const HeadPartition& hp, uint32_t j, uint32_t B, uint32_t& head_out, uint32_t& req_out) {
  if (hp.head_sticky) {
    head_out = hp.head;
    req_out = hp.req_first + j * hp.req_stride;
  } else {
    const uint32_t item = hp.lin_first + j * hp.lin_stride;
    head_out = item / B;
    req_out = item - head_out * B;
  }
}

__device__ __forceinline__ void bulk_store_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void bulk_store_wait_read0() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

__device__ __forceinline__ void bulk_store_wait_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void prefetch_bulk_l2(const void* ptr, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ptr), "r"(bytes));
}

#if LAOYAO_KDA_STATE_BF16

// ---------------------------------------------------------------------------
// SM103 tcgen05 & 4D TMA Primitives (BF16 ssm_state)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void unpack_bf16x2_to_f32(uint32_t word, float& lo, float& hi) {
  // Use prmt.b32 (pipe_alu) instead of shl.b32 (which nvcc lowers to IMAD on pipe_fmaheavy)!
  asm("prmt.b32 %0, %2, 0, 0x1044; and.b32 %1, %2, 0xffff0000;" : "=f"(lo), "=f"(hi) : "r"(word));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ void tmem_alloc_32(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"
               ::"r"(to_shared(dst))
               : "memory");
}

__device__ __forceinline__ void tmem_alloc_64(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;"
               ::"r"(to_shared(dst))
               : "memory");
}

__device__ __forceinline__ void tmem_alloc_128(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
               ::"r"(to_shared(dst))
               : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_dealloc_32(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void tmem_dealloc_64(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void tmem_dealloc_128(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ uint64_t make_sw128_desc(uint32_t smem_addr) {
  constexpr uint64_t kStatic = (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | kStatic;
}

__device__ __forceinline__ uint64_t make_nosw_desc(uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
  const uint64_t st =
      (static_cast<uint64_t>(lbo_bytes >> 4) << 16) | (static_cast<uint64_t>(sbo_bytes >> 4) << 32) | (1ull << 46);
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | st;
}

__device__ __forceinline__ void tc_umma_f16(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      ::"r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kTcF16Idesc)
      : "memory");
}

__device__ __forceinline__ void tc_umma_f16_n64(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      ::"r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kTcF16IdescN64)
      : "memory");
}

__device__ __forceinline__ void tc_umma_f16_ts_n8(
    uint32_t tmem_d, uint32_t tmem_a, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %4, p;\n\t"
      "}"
      ::"r"(tmem_d), "r"(tmem_a), "l"(b_desc), "r"(accumulate), "n"(kTcF16IdescN8)
      : "memory");
}

__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               ::"r"(to_shared(bar))
               : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x8(uint32_t taddr, float (&r)[8]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void load_fb_weight_to_tmem(
    const __nv_bfloat16* f_b_weight, uint32_t head, uint32_t c, uint32_t warp, uint32_t tmem) {
  const uint4* const row =
      reinterpret_cast<const uint4*>(f_b_weight + (size_t(head) * kHeadDim + c) * kHeadDim);
  const uint32_t row_tmem = tmem + ((warp * 32u) << 16) + 64u;
#pragma unroll 1
  for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
    const uint32_t g = g2 * 2u;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    asm volatile(
        "ld.global.L1::evict_first.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3), "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7)
        : "l"(row + 4u * g));
    asm volatile(
        "ld.global.L1::evict_first.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3), "=r"(b4), "=r"(b5), "=r"(b6), "=r"(b7)
        : "l"(row + 4u * g + 2u));
    asm volatile(
        "ld.global.L1::evict_first.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3), "=r"(c4), "=r"(c5), "=r"(c6), "=r"(c7)
        : "l"(row + 4u * g + 4u));
    asm volatile(
        "ld.global.L1::evict_first.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7)
        : "l"(row + 4u * g + 6u));
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
        ::"r"(row_tmem + g * 16u),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7)
        : "memory");
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 "
        "[%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
        ::"r"(row_tmem + (g + 1u) * 16u),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5), "r"(c6), "r"(c7),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(d4), "r"(d5), "r"(d6), "r"(d7)
        : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16_nowait(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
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
      : "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tma_load_4d_evict_first(
    void* smem_dst, const CUtensorMap* tmap,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t* bar) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4, %5}], [%6], pol;\n\t"
      "}"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_store_4d_evict_first(
    const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, int32_t c3, const void* smem_src) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%1, %2, %3, %4}], [%5], pol;\n\t"
      "}"
      ::"l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(smem_src))
      : "memory");
}

__device__ __forceinline__ void bf16_split(float v, __nv_bfloat16& hi, __nv_bfloat16& lo) {
  hi = __float2bfloat16_rn(v);
  lo = __float2bfloat16_rn(v - __bfloat162float(hi));
}

#else  // !LAOYAO_KDA_STATE_BF16

// ---------------------------------------------------------------------------
// FP32 ssm_state Primitives (Cluster DSMEM + cp.async + Conv Helpers)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void bulk_load_1d_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;\n\t"
      "}"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ float kda_gate_decay_bounded(
    float raw_g, float a_exp, float bias, float lower_bound) {
  return fast_exp(lower_bound * fast_sigmoid(a_exp * (raw_g + bias)));
}

__device__ __forceinline__ float load_conv_elem(const void* base, int64_t idx, uint32_t is_fp32) {
  if (is_fp32 != 0u) {
    return static_cast<const float*>(base)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
}

__device__ __forceinline__ void store_conv_elem(void* base, int64_t idx, float val, uint32_t is_fp32) {
  if (is_fp32 != 0u) {
    static_cast<float*>(base)[idx] = val;
  } else {
    static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(val);
  }
}

template <bool kConvBf16>
__device__ __forceinline__ float load_conv_typed(const void* base, int64_t idx, uint32_t is_fp32) {
  if constexpr (kConvBf16) {
    (void)is_fp32;
    return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
  } else {
    return load_conv_elem(base, idx, is_fp32);
  }
}

template <bool kConvBf16>
__device__ __forceinline__ void store_conv_typed(void* base, int64_t idx, float val, uint32_t is_fp32) {
  if constexpr (kConvBf16) {
    (void)is_fp32;
    static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(val);
  } else {
    store_conv_elem(base, idx, val, is_fp32);
  }
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CL_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CL_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
               ::"r"(to_shared(smem_dst)), "l"(gmem_src)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void store_global_f32x4(float* ptr, float a, float b, float c, float d) {
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, pol;\n\t"
      "}"
      ::"l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d)
      : "memory");
}

__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void push_float_dsmem(
    float* local_dst, float val, uint64_t* local_bar, uint32_t peer_rank) {
  asm volatile(
      "{\n\t"
      ".reg .b32 dst, bar;\n\t"
      "mapa.shared::cluster.u32 dst, %0, %3;\n\t"
      "mapa.shared::cluster.u32 bar, %2, %3;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [dst], %1, [bar];\n\t"
      "}"
      ::"r"(to_shared(local_dst)), "f"(val), "r"(to_shared(local_bar)), "r"(peer_rank)
      : "memory");
}

#endif  // LAOYAO_KDA_STATE_BF16

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

#if LAOYAO_KDA_OUT_MXFP8
// ---------------------------------------------------------------------------
// Direct OCP MXFP8 (1x32 E4M3FN + UE8M0 RCEIL, SWIZZLE_32_4_4 / linear) Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void st_global_u8(void* ptr, uint32_t val) {
  asm volatile("st.global.u8 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_global_na_u8(void* ptr, uint32_t val) {
  asm volatile("st.global.L1::no_allocate.u8 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_global_na_u32(void* ptr, uint32_t val) {
  asm volatile("st.global.L1::no_allocate.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_global_na_u32x2(void* ptr, uint32_t v0, uint32_t v1) {
  asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1, %2};"
               :: "l"(ptr), "r"(v0), "r"(v1)
               : "memory");
}

__device__ __forceinline__ void st_global_na_u32x4(
    void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}

__device__ __forceinline__ uint64_t swizzle_d128_head_offset(uint32_t row, uint32_t head, uint32_t H) {
  const uint32_t tile_idx = (row >> 7) * H + head;
  const uint32_t in_tile = ((row & 31u) << 4) | ((row & 96u) >> 3);
  return (static_cast<uint64_t>(tile_idx) << 9) | static_cast<uint64_t>(in_tile);
}

__device__ __forceinline__ void zero_d128_head_mxfp8(
    const VerifyParams& p, int64_t row, uint32_t head, uint32_t tid128) {
  if (tid128 < 8u) {
    uint8_t* qp = p.out_q + ((row * int64_t(p.H) + int64_t(head)) << 7) + (tid128 << 4);
    st_global_na_u32x4(qp, 0u, 0u, 0u, 0u);
  }
  if (tid128 < 4u) {
    const uint64_t off = (p.swizzled != 0u)
        ? (swizzle_d128_head_offset(static_cast<uint32_t>(row), head, p.H) + tid128)
        : (((static_cast<uint64_t>(row) * p.H + head) << 2) + tid128);
    st_global_na_u8(p.out_sf + off, 0u);
  }
}

__device__ __forceinline__ void zero_swizzled_pad_head(
    uint8_t* __restrict__ s_base,
    uint32_t head,
    uint32_t r0,
    uint32_t H,
    uint32_t rb_last,
    uint32_t m_rem) {
  const int64_t tile_idx = int64_t(rb_last) * int64_t(H) + int64_t(head);
  uint8_t* dst = s_base + (tile_idx << 9) + (int64_t(r0) << 4);
  if (r0 >= m_rem) {
    st_global_na_u32x4(dst, 0u, 0u, 0u, 0u);
  } else if (r0 + 32u >= m_rem) {
    st_global_na_u32(dst + 4, 0u);
    st_global_na_u32x2(dst + 8, 0u, 0u);
  } else if (r0 + 64u >= m_rem) {
    st_global_na_u32x2(dst + 8, 0u, 0u);
  } else if (r0 + 96u >= m_rem) {
    st_global_na_u32(dst + 12, 0u);
  }
}

__device__ __forceinline__ void zero_swizzled_pad_grid(const VerifyParams& p, uint32_t tid) {
  if (p.swizzled != 0u && (p.T & 127u) != 0u && tid < 32u) {
    const uint32_t rb_last = p.T >> 7;
    const uint32_t m_rem = p.T & 127u;
    for (uint32_t h_pad = blockIdx.x; h_pad < p.H; h_pad += gridDim.x) {
      zero_swizzled_pad_head(p.out_sf, h_pad, tid, p.H, rb_last, m_rem);
    }
  }
}

#if LAOYAO_SM100_SPECIFIC_ARCH
__device__ __forceinline__ float abs_f32_nan0(float x) {
  float r;
  asm("{ .reg .f32 a; abs.f32 a, %1; max.f32 %0, a, 0f00000000; }" : "=f"(r) : "f"(x));
  return r;
}

#if !LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ float max_f32(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
#endif

template <int kWidth>
__device__ __forceinline__ float warp_reduce_amax_f32(float y) {
  static_assert(kWidth == 16 || kWidth == 32);
  constexpr uint32_t kMask = (kWidth == 16) ? 0x0000FFFFu : 0xFFFFFFFFu;
  const float a = abs_f32_nan0(y);
  uint32_t m;
  asm("redux.sync.max.u32 %0, %1, %2;" : "=r"(m) : "r"(__float_as_uint(a)), "n"(kMask));
  return __uint_as_float(m);
}

// Exact bit-level OCP MXFP8 UE8M0 RCEIL scale byte sf in [0, 254] & inv_scale = 2^(127 - sf)
// via Blackwell SM100/SM103 native cvt.rp.satfinite.ue8m0x2.f32 + cvt.rn.bf16x2.ue8m0x2.
__device__ __forceinline__ void compute_mxfp8_scale(float amax, uint32_t& sf, float& inv_scale) {
  asm("{ .reg .f32 norm, z; "
      ".reg .b16 ue2, inv_u16; "
      ".reg .b32 bf2, inv_bits; "
      ".reg .u32 s, inv_u32; "
      "mov.f32 z, 0f00000000; "
      "mul.rn.f32 norm, %2, 0f3b124925; "
      "cvt.rp.satfinite.ue8m0x2.f32 ue2, z, norm; "
      "cvt.u32.u16 s, ue2; "
      "sub.u32 inv_u32, 254, s; "
      "cvt.u16.u32 inv_u16, inv_u32; "
      "cvt.rn.bf16x2.ue8m0x2 bf2, inv_u16; "
      "prmt.b32 inv_bits, bf2, 0, 0x1044; "
      "mov.u32 %0, s; "
      "mov.b32 %1, inv_bits; }"
      : "=r"(sf), "=f"(inv_scale)
      : "f"(amax));
}

// Non-FTZ FP32 scaling + native cvt.rn.satfinite.e4m3x2.f32 (low 8 bits = E4M3FN(y * inv_scale)).
__device__ __forceinline__ uint32_t scale_cvt_e4m3x1(float y, float inv_scale) {
  uint32_t out;
  asm("{ .reg .f32 q; .reg .b16 h; "
      "mul.rn.f32 q, %1, %2; "
      "cvt.rn.satfinite.e4m3x2.f32 h, q, q; "
      "cvt.u32.u16 %0, h; }"
      : "=r"(out)
      : "f"(y), "f"(inv_scale));
  return out;
}

__device__ __forceinline__ void store_d128_group_scale1(
    const VerifyParams& p, uint32_t sf_byte, uint32_t row, uint32_t head, uint32_t grp_in_head) {
  const uint64_t off = (p.swizzled != 0u)
      ? (swizzle_d128_head_offset(row, head, p.H) + grp_in_head)
      : ((static_cast<uint64_t>(row) * p.H + head) << 2) + grp_in_head;
  st_global_u8(p.out_sf + off, sf_byte);
}

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ uint32_t scale_cvt_e4m3x2_pair(float y0, float y1, float inv0, float inv1) {
  uint32_t out;
  asm("{ .reg .b64 y2, s2, q2; .reg .f32 q0, q1; .reg .b16 h; "
      "mov.b64 y2, {%1, %2}; "
      "mov.b64 s2, {%3, %4}; "
      "mul.rn.f32x2 q2, y2, s2; "
      "mov.b64 {q0, q1}, q2; "
      "cvt.rn.satfinite.e4m3x2.f32 h, q1, q0; "
      "cvt.u32.u16 %0, h; }"
      : "=r"(out)
      : "f"(y0), "f"(y1), "f"(inv0), "f"(inv1));
  return out;
}

__device__ __forceinline__ uint32_t quant_store_q_only_get_sf(uint8_t* q_ptr, float y) {
  const float amax = warp_reduce_amax_f32<32>(y);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  st_global_na_u8(q_ptr, scale_cvt_e4m3x1(y, inv_scale));
  return sf;
}

template <uint32_t kQ, bool kIndexed>
__device__ __forceinline__ void quant_store_kq_mxfp8(
    const VerifyParams& p,
    const float (&y_val)[kQ],
    uint32_t qlen_u,
    int32_t bos,
    uint32_t head,
    uint32_t tid,
    uint32_t warp,
    uint32_t lane,
    const int32_t* rows_s) {
  constexpr uint32_t kPairs = (kQ + 1u) / 2u;
  float amax[kQ];
  static_for<0u, kQ>([&](auto t_c) {
    constexpr uint32_t t = decltype(t_c)::value;
    amax[t] = warp_reduce_amax_f32<32>(y_val[t]);
  });

  float amax_lane = amax[0];
  static_for<1u, kQ>([&](auto t_c) {
    constexpr uint32_t t = decltype(t_c)::value;
    if (lane == t) amax_lane = amax[t];
  });
  uint32_t sf_lane = 0u;
  float inv_lane = 0.0f;
  compute_mxfp8_scale(amax_lane, sf_lane, inv_lane);

  uint32_t q_pairs[kPairs];
  static_for<0u, kPairs>([&](auto q_c) {
    constexpr uint32_t qi = decltype(q_c)::value;
    constexpr uint32_t t0 = 2u * qi;
    constexpr uint32_t t1 = 2u * qi + 1u;
    const float inv0 = __shfl_sync(0xFFFFFFFFu, inv_lane, t0);
    const float inv1 = (t1 < kQ) ? __shfl_sync(0xFFFFFFFFu, inv_lane, t1) : 0.0f;
    const float y0 = y_val[t0];
    const float y1 = (t1 < kQ) ? y_val[t1] : 0.0f;
    q_pairs[qi] = scale_cvt_e4m3x2_pair(y0, y1, inv0, inv1);
  });

  uint8_t* const out_q_col_base = p.out_q + head * kHeadDim + tid;
  const int64_t q_row_stride = int64_t(p.H) << 7;
  [[maybe_unused]] uint8_t* out_qp = out_q_col_base + int64_t(bos) * q_row_stride;
  static_for<0u, kPairs>([&](auto q_c) {
    constexpr uint32_t qi = decltype(q_c)::value;
    constexpr uint32_t t0 = 2u * qi;
    constexpr uint32_t t1 = 2u * qi + 1u;
    if constexpr (!kIndexed) {
      if (t0 < qlen_u) {
        st_global_na_u8(out_qp, q_pairs[qi]);
      }
      if constexpr (t1 < kQ) {
        if (t1 < qlen_u) {
          st_global_na_u8(out_qp + q_row_stride, q_pairs[qi] >> 8);
        }
      }
      out_qp += 2 * q_row_stride;
    } else {
      if (t0 < qlen_u) {
        const uint32_t r0 = static_cast<uint32_t>(rows_s[t0]);
        st_global_na_u8(out_q_col_base + int64_t(r0) * q_row_stride, q_pairs[qi]);
      }
      if constexpr (t1 < kQ) {
        if (t1 < qlen_u) {
          const uint32_t r1 = static_cast<uint32_t>(rows_s[t1]);
          st_global_na_u8(out_q_col_base + int64_t(r1) * q_row_stride, q_pairs[qi] >> 8);
        }
      }
    }
  });

  if (lane < qlen_u) {
    const uint32_t o_row = kIndexed ? static_cast<uint32_t>(rows_s[lane])
                                    : (static_cast<uint32_t>(bos) + lane);
    store_d128_group_scale1(p, sf_lane, o_row, head, warp);
  }
}
#endif

#if !LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ void quant_store_warp_mxfp8(
    const VerifyParams& p, uint8_t* q_ptr, uint32_t row, uint32_t head, float y, uint32_t grp_in_head, uint32_t lane) {
  const float amax = warp_reduce_amax_f32<32>(y);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  st_global_na_u8(q_ptr, scale_cvt_e4m3x1(y, inv_scale));
  if (lane == 0u) {
    store_d128_group_scale1(p, sf, row, head, grp_in_head);
  }
}

__device__ __forceinline__ void quant_store_warp_mxfp8_row(
    const VerifyParams& p, int64_t row, uint32_t head, float y, uint32_t grp_in_head, uint32_t lane) {
  uint8_t* q_ptr = p.out_q + ((row * int64_t(p.H) + int64_t(head)) << 7) + (grp_in_head << 5) + lane;
  quant_store_warp_mxfp8(p, q_ptr, static_cast<uint32_t>(row), head, y, grp_in_head, lane);
}
#endif
#endif  // LAOYAO_SM100_SPECIFIC_ARCH
#endif  // LAOYAO_KDA_OUT_MXFP8

// Standalone zero-fill for B == 0 indexed batches with trailing padding rows (and swizzle padding).
__global__ void kda_verify_zero_indexed_rows_kernel(const VerifyParams p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t pad_items = p.token_indx_len * p.H;
#if !LAOYAO_KDA_OUT_MXFP8
  const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#endif
  for (uint32_t pi = blockIdx.x; pi < pad_items; pi += gridDim.x) {
    const uint32_t p_tok = pi / p.H;
    const uint32_t p_head = pi - p_tok * p.H;
    const int64_t p_row = (p.token_indx_is_i64 != 0u)
        ? static_cast<const int64_t*>(p.token_indx)[p_tok]
        : static_cast<int64_t>(static_cast<const int32_t*>(p.token_indx)[p_tok]);
#if LAOYAO_KDA_OUT_MXFP8
    zero_d128_head_mxfp8(p, p_row, p_head, tid);
#else
    p.out[p_row * p.out_row_stride + p_head * kHeadDim + tid] = z;
#endif
  }
#if LAOYAO_KDA_OUT_MXFP8
  zero_swizzled_pad_grid(p, tid);
#endif
}

// ---------------------------------------------------------------------------
// Variant 1A: BF16 ssm_state — Persistent 4-Warp SM103 tcgen05 (SD / Deferred / General)
//   Immediate unnormalized probe UMMA overlaps couplings, conv roll, and kg writes!
// ---------------------------------------------------------------------------

#if LAOYAO_KDA_STATE_BF16

template <uint32_t kQ, bool kDeferred, bool kStdFast = false>
struct alignas(1024) Bf16VerifySmem {
  static constexpr uint32_t kNP = kQ * kQ;
  static constexpr uint32_t kNV = kStdFast ? (kNP + 2u * kQ) : kNP;
  static constexpr uint32_t kRounds = (kNV + 31u) / 32u;
  static constexpr uint32_t kNormCount = kDeferred ? (3u * kQ) : (2u * kQ);
  static constexpr uint32_t kNS = next_pow2_u32(kNormCount);

  alignas(1024) __nv_bfloat16 a_tile[kHeadDim * kHeadDim];          // 32,768 B (two 16KB SW128 halves)
  alignas(128) __nv_bfloat16 b_hi[(kHeadDim / 8u) * kBKGroupBf16];  // 4,352 B
  alignas(128) __nv_bfloat16 b_lo[(kHeadDim / 8u) * kBKGroupBf16];  // 4,352 B
  float norm_partials[kStdFast ? 1u : kNS][4];
  float inv_k[kQ];
  float inv_q[kQ];
  float partial[kRounds][4][32];
  float pair_sums[kNP];
  uint32_t pair_meta[kStdFast ? kNP : 1u];
  float betas[8];
  int32_t tok_rows[2][8];
  float out_sums[kStdFast ? 1u : next_pow2_u32(kQ)][4];
  alignas(8) uint64_t state_full;
  alignas(8) uint64_t mma_done;
  uint32_t tmem_base;
  // Deferred-only staging (tiny placeholder when !kDeferred -> <= 43 KiB total, 4-5 CTAs/SM!)
  alignas(16) float kp_s[kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
  alignas(16) float u_old_s[kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
  alignas(16) float dn_s[kDeferred ? kHeadDim : 4u];
  // Optional `fa_s[kQ][128]` follows dynamically at 16B-aligned tail ONLY when fuse_fb != 0.
};

template <uint32_t kQ, bool kDeferred, bool kStdFast = false, bool kIndexed = false>
#if LAOYAO_KDA_OUT_MXFP8
__global__ void __launch_bounds__(128, !kDeferred ? ((kStdFast && kQ <= 6u) ? 5 : ((kQ <= 6u) ? 4 : 3)) : 2)
#else
__global__ void __launch_bounds__(128, !kDeferred ? ((kStdFast && kQ <= 6u) ? 5 : 4) : 2)
#endif
kda_verify_bf16_tcgen05_kernel(
    const __grid_constant__ CUtensorMap tmap_state,
    const VerifyParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = Bf16VerifySmem<kQ, kDeferred, kStdFast>;
  extern __shared__ __align__(1024) uint8_t smem_bf16_raw[];
  S& smem = *reinterpret_cast<S*>(smem_bf16_raw);

  constexpr uint32_t kNP = S::kNP;
  constexpr uint32_t kNV = S::kNV;
  constexpr uint32_t kRounds = S::kRounds;
  constexpr uint32_t kNS = S::kNS;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t c = tid;
  const uint32_t total_items = p.B * p.H;
  const uint32_t ctas_per_sm = (p.sm_count > 0u) ? (gridDim.x / p.sm_count) : 1u;
  const uint32_t first = (ctas_per_sm > 1u && gridDim.x == ctas_per_sm * p.sm_count)
      ? ((blockIdx.x % ctas_per_sm) * p.sm_count + (blockIdx.x / ctas_per_sm))
      : blockIdx.x;
  const uint32_t b_offset = (c >> 3) * kBKGroupBf16 + (c & 7u);
  __nv_bfloat16* const fa_s_base =
      reinterpret_cast<__nv_bfloat16*>(smem_bf16_raw + ((sizeof(S) + 15u) & ~15u));

  pdl_wait_primary();
  if (warp == 0u) {
    __syncwarp();
    tmem_alloc_32(&smem.tmem_base);
    tmem_relinquish();
  }
  if (tid == 0u) {
    mbar_init(&smem.state_full, 1u);
    mbar_init(&smem.mma_done, 1u);
    fence_barrier_init();
  }
  if constexpr (2u * kQ < kProbes) {
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
    for (uint32_t n = 2u * kQ; n < kProbes; ++n) {
      smem.b_hi[b_offset + n * 8u] = z;
      smem.b_lo[b_offset + n * 8u] = z;
    }
  }
  if constexpr (kStdFast) {
    if (tid < kNP) {
      smem.pair_meta[tid] = encode_pair_norm_meta(kQ, tid);
    }
  }
  fence_proxy_async_shared();
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = smem.tmem_base;

  // Warp-0 helper: TMA-loads next item's 32KB state (L2::evict_first) + parallel L2-prefetches
  // next item's qkv, raw_g, and SD conv_state rows while warps 1..3 run TMEM load + solve!
  auto issue_state_tma_warp0 = [&](uint32_t item_idx, bool prefetch_next) {
    if (item_idx >= total_items) return;
    const uint32_t req = item_idx / p.H;
    const uint32_t head = item_idx - req * p.H;
    const int32_t slot = p.state_indices[req];
    const int32_t bos = p.query_start_loc[req];
    const int32_t qlen_r = p.query_start_loc[req + 1u] - bos;
    if (qlen_r > static_cast<int32_t>(p.max_Q)) __trap();
    if (slot > 0 && qlen_r > 0) {
      if (elect_one()) {
        mbar_arrive_expect_tx(&smem.state_full, kHeadDim * kHeadDim * 2u);
        tma_load_4d_evict_first(&smem.a_tile[0], &tmap_state, 0, 0, static_cast<int32_t>(head), slot, &smem.state_full);
        tma_load_4d_evict_first(&smem.a_tile[8192], &tmap_state, 64, 0, static_cast<int32_t>(head), slot, &smem.state_full);
      }
      if (prefetch_next) {
        const uint32_t qlen_u = static_cast<uint32_t>(qlen_r);
        const uint32_t d_proj = p.H * kHeadDim;
        if (lane < 4u * kQ) {
          const uint32_t x = lane / kQ;
          const uint32_t t = lane - x * kQ;
          if (t < qlen_u) {
            const int64_t tok_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
            if (x < 3u) {
              if ((p.prefetch_flags & 1u) != 0u) {
                prefetch_bulk_l2(
                    p.qkv + tok_row * p.qkv_row_stride + x * d_proj + head * kHeadDim,
                    kHeadDim * 2u);
              }
            } else if ((kStdFast || p.fuse_fb == 0u) && ((p.prefetch_flags & 2u) != 0u)) {
              prefetch_bulk_l2(
                  p.raw_g_or_fa + tok_row * p.g_row_stride + head * kHeadDim,
                  kHeadDim * 2u);
            }
          }
        }
        if ((p.prefetch_flags & 4u) != 0u && lane < 9u) {
          const uint32_t part = lane / 3u;
          const uint32_t tap = lane - part * 3u;
          const uint32_t elem_b = (kStdFast || p.conv_is_fp32 == 0u) ? 2u : 4u;
          const uint32_t ch0 = part * d_proj + head * kHeadDim;
          const uint8_t* cs_ptr = static_cast<const uint8_t*>(p.conv_state) +
              (int64_t(slot) * p.conv_stride_slot + int64_t(tap) * p.conv_stride_tap + int64_t(ch0)) * elem_b;
          prefetch_bulk_l2(cs_ptr, kHeadDim * elem_b);
        }
      }
    }
  };

  if (warp == 0u) {
    issue_state_tma_warp0(first, false);
  }

  uint32_t state_phase = 0u;
  uint32_t mma_phase = 0u;
  uint32_t tok_par = 0u;

  for (uint32_t item = first; item < total_items; item += gridDim.x) {
    const uint32_t tr_slot = tok_par;
    tok_par ^= 1u;
    const uint32_t req = item / p.H;
    const uint32_t head = item - req * p.H;
    const int32_t slot = p.state_indices[req];
    const int32_t bos = p.query_start_loc[req];
    const int32_t eos = p.query_start_loc[req + 1u];
    const int32_t qlen_raw = eos - bos;
    const uint32_t qlen = (qlen_raw > 0) ? static_cast<uint32_t>(qlen_raw) : 0u;
    if (qlen > p.max_Q) __trap();
    const bool live = (__any_sync(0xFFFFFFFFu, (slot > 0) && (qlen > 0u)) != 0);
    const int32_t rec = p.record_rows[req];

    if constexpr (kStdFast) {
      // ================= FAST STANDARD BF16 SD PATH (~72 regs, 5 CTAs/SM, 2 barriers/item!) =================
      if (live) {
        const uint32_t d_proj = p.H * kHeadDim;
        constexpr uint32_t kBetaTid = kHeadDim - kQ;
        const float a_exp = fast_exp(p.a_log[head]);
        const float bias = p.dt_bias[head * kHeadDim + c];
        float beta_raw = 0.0f;
        if (tid >= kBetaTid && (tid - kBetaTid) < qlen) {
          const int64_t b_row = map_tok_row<kIndexed>(p, bos + int32_t(tid - kBetaTid));
          beta_raw = __bfloat162float(p.raw_beta[b_row * p.beta_row_stride + head]);
        }

        // 1. Batch-load BF16 conv_state, qkv, raw_g -> write rolled conv_state -> Conv1D+SiLU in-place!
        __nv_bfloat16 hist_b[3][3];
        __nv_bfloat16 raw_b[3][kQ];
        __nv_bfloat16 g_b[kQ];
        __nv_bfloat16* const cs_slot =
            static_cast<__nv_bfloat16*>(p.conv_state) + int64_t(slot) * p.conv_stride_slot;
#pragma unroll
        for (uint32_t part = 0u; part < 3u; ++part) {
          const uint32_t ch = part * d_proj + head * kHeadDim + c;
          const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
          hist_b[part][0] = cs_slot[ch_off + 0 * p.conv_stride_tap];
          hist_b[part][1] = cs_slot[ch_off + 1 * p.conv_stride_tap];
          hist_b[part][2] = cs_slot[ch_off + 2 * p.conv_stride_tap];
        }
        if constexpr (!kIndexed) {
          const __nv_bfloat16* qkv_p = p.qkv + int64_t(bos) * p.qkv_row_stride + head * kHeadDim + c;
          const __nv_bfloat16* g_p = p.raw_g_or_fa + int64_t(bos) * p.g_row_stride + head * kHeadDim + c;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              raw_b[0][t] = qkv_p[0];
              raw_b[1][t] = qkv_p[d_proj];
              raw_b[2][t] = qkv_p[2u * d_proj];
              g_b[t] = *g_p;
            } else {
              const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
              raw_b[0][t] = z;
              raw_b[1][t] = z;
              raw_b[2][t] = z;
              g_b[t] = z;
            }
            qkv_p += p.qkv_row_stride;
            g_p += p.g_row_stride;
          }
        } else {
          if (tid < kQ && tid < qlen) {
            smem.tok_rows[tr_slot][tid] = static_cast<int32_t>(map_tok_row<true>(p, bos + int32_t(tid)));
          }
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const int64_t row = map_tok_row<true>(p, bos + int32_t(t));
              const __nv_bfloat16* qkv_p = p.qkv + row * p.qkv_row_stride + head * kHeadDim + c;
              raw_b[0][t] = qkv_p[0];
              raw_b[1][t] = qkv_p[d_proj];
              raw_b[2][t] = qkv_p[2u * d_proj];
              g_b[t] = p.raw_g_or_fa[row * p.g_row_stride + head * kHeadDim + c];
            } else {
              const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
              raw_b[0][t] = z;
              raw_b[1][t] = z;
              raw_b[2][t] = z;
              g_b[t] = z;
            }
          }
        }
#pragma unroll
        for (uint32_t part = 0u; part < 3u; ++part) {
          const uint32_t ch = part * d_proj + head * kHeadDim + c;
          const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
          cs_slot[ch_off + 0 * p.conv_stride_tap] = hist_b[part][1];
          cs_slot[ch_off + 1 * p.conv_stride_tap] = hist_b[part][2];
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) cs_slot[ch_off + int64_t(2u + t) * p.conv_stride_tap] = raw_b[part][t];
          }
        }
#pragma unroll
        for (uint32_t part = 0u; part < 3u; ++part) {
          const uint32_t ch = part * d_proj + head * kHeadDim + c;
          const float4 w4 = __ldg(&reinterpret_cast<const float4*>(p.conv_weight)[ch]);
          float win[kQ + 3u];
          win[0] = __bfloat162float(hist_b[part][0]);
          win[1] = __bfloat162float(hist_b[part][1]);
          win[2] = __bfloat162float(hist_b[part][2]);
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            win[3u + t] = __bfloat162float(raw_b[part][t]);
          }
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            float acc = fmaf(win[t], w4.x, 0.0f);
            acc = fmaf(win[t + 1u], w4.y, acc);
            acc = fmaf(win[t + 2u], w4.z, acc);
            acc = fmaf(win[t + 3u], w4.w, acc);
            const float y = (t < qlen) ? fast_silu(acc) : 0.0f;
            raw_b[part][t] = __float2bfloat16_rn(y);
          }
        }

        // 2. Decays, kg writes, unnormalized probes into b_hi/b_lo
        float qv[kQ], kv[kQ], vv[kQ], ev[kQ], wv[kQ];
        float cum = 0.0f;
        __nv_bfloat16* kg_p =
            p.key_gate_cache + int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head + c;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          vv[t] = (t < qlen) ? __bfloat162float(raw_b[2][t]) : 0.0f;
          qv[t] = 0.0f;
          kv[t] = 0.0f;
          if (t < qlen) {
            if (rec >= 0) {
              kg_p[0] = raw_b[1][t];
              kg_p[kHeadDim] = g_b[t];
            }
            qv[t] = __bfloat162float(raw_b[0][t]);
            kv[t] = __bfloat162float(raw_b[1][t]);
            cum += p.lower_bound * fast_sigmoid(a_exp * (__bfloat162float(g_b[t]) + bias));
          }
          kg_p += p.kg_stride_pos;
          ev[t] = fast_exp(cum);
          wv[t] = fast_exp(-cum) * kv[t];
          bf16_split(ev[t] * kv[t], smem.b_hi[b_offset + t * 8u], smem.b_lo[b_offset + t * 8u]);
          bf16_split(ev[t] * qv[t], smem.b_hi[b_offset + (kQ + t) * 8u], smem.b_lo[b_offset + (kQ + t) * 8u]);
        }

        // 3. Fused unnormalized couplings + Q/K squared norms in ONE scatter-reduce pass!
        static_for<0u, kRounds>([&](auto rnd_c) {
          constexpr uint32_t rnd = decltype(rnd_c)::value;
          constexpr uint32_t kRem = (kNV - 32u * rnd < 32u) ? (kNV - 32u * rnd) : 32u;
          constexpr uint32_t kChunk = next_pow2_u32(kRem);
          float prods[kChunk];
#pragma unroll
          for (uint32_t jj = 0u; jj < kChunk; ++jj) prods[jj] = 0.0f;
          static_for<0u, kQ>([&](auto s_c) {
            constexpr uint32_t s = decltype(s_c)::value;
            static_for<s, kQ>([&](auto t_c) {
              constexpr uint32_t t = decltype(t_c)::value;
              if constexpr (t > s) {
                constexpr uint32_t a_i = a_pair_idx(t, s);
                if constexpr (a_i >= 32u * rnd && a_i < 32u * rnd + kChunk) {
                  prods[a_i - 32u * rnd] = wv[s] * (ev[t] * kv[t]);
                }
              }
              constexpr uint32_t b_i = b_pair_idx(kQ, t, s);
              if constexpr (b_i >= 32u * rnd && b_i < 32u * rnd + kChunk) {
                prods[b_i - 32u * rnd] = wv[s] * (ev[t] * qv[t]);
              }
            });
          });
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            constexpr uint32_t nk_i = kNP + t;
            constexpr uint32_t nq_i = kNP + kQ + t;
            if constexpr (nk_i >= 32u * rnd && nk_i < 32u * rnd + kChunk) {
              prods[nk_i - 32u * rnd] = kv[t] * kv[t];
            }
            if constexpr (nq_i >= 32u * rnd && nq_i < 32u * rnd + kChunk) {
              prods[nq_i - 32u * rnd] = qv[t] * qv[t];
            }
          });
          float tot;
          uint32_t sel;
          warp_scatter_reduce<kChunk>(prods, lane, tot, sel);
          if ((lane & (32u / kChunk - 1u)) == 0u) {
            smem.partial[rnd][warp][sel] = tot;
          }
        });

        fence_proxy_async_shared();
        tc_fence_before();
        __syncthreads();  // Barrier #1

        if (warp == 0u && elect_one()) {
          mbar_wait_cta(&smem.state_full, state_phase);
          tc_fence_after();
          const uint32_t a_base = to_shared(smem.a_tile);
          const uint32_t hi_base = to_shared(smem.b_hi);
          const uint32_t lo_base = to_shared(smem.b_lo);
#pragma unroll
          for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint64_t a_desc = make_sw128_desc(a_base + (kt >> 2) * 16384u + (kt & 3u) * 32u);
            const uint64_t b_hi_d = make_nosw_desc(hi_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
            const uint64_t b_lo_d = make_nosw_desc(lo_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
            tc_umma_f16(tmem, a_desc, b_hi_d, (kt == 0u) ? 0u : 1u);
            tc_umma_f16(tmem, a_desc, b_lo_d, 1u);
          }
          tc_commit(&smem.mma_done);
        }
        state_phase ^= 1u;

        // 4. Overlapped underneath UMMA: Warps 1..3 normalize couplings, inv_k/inv_q & betas
        //    in TRUE PARALLEL with Warp 0 waiting on state_full & launching 16 UMMAs!
        if (tid >= 32u && tid < 32u + kNV) {
          const uint32_t idx = tid - 32u;
          const uint32_t r0 = idx >> 5;
          const uint32_t j0 = idx & 31u;
          const float tot = (smem.partial[r0][0][j0] + smem.partial[r0][1][j0]) +
                            (smem.partial[r0][2][j0] + smem.partial[r0][3][j0]);
          if (idx < kNP) {
            const uint32_t meta_w = smem.pair_meta[idx];
            const uint32_t na = (meta_w >> 8) & 0xFFu;
            const uint32_t nb = (meta_w >> 16) & 0xFFu;
            const float sa = (smem.partial[na >> 5][0][na & 31u] + smem.partial[na >> 5][1][na & 31u]) +
                             (smem.partial[na >> 5][2][na & 31u] + smem.partial[na >> 5][3][na & 31u]);
            const float sb = (smem.partial[nb >> 5][0][nb & 31u] + smem.partial[nb >> 5][1][nb & 31u]) +
                             (smem.partial[nb >> 5][2][nb & 31u] + smem.partial[nb >> 5][3][nb & 31u]);
            float sc = fast_rsqrt(sa + kL2NormEps) * fast_rsqrt(sb + kL2NormEps);
            if ((meta_w & 1u) != 0u) sc *= p.scale;
            smem.pair_sums[idx] = tot * sc;
          } else {
            const uint32_t idx_n = idx - kNP;
            const float inv = fast_rsqrt(tot + kL2NormEps);
            if (idx_n < kQ) smem.inv_k[idx_n] = inv;
            else smem.inv_q[idx_n - kQ] = inv * p.scale;
          }
        } else if (tid >= kBetaTid) {
          const uint32_t bt = tid - kBetaTid;
          smem.betas[bt] = (bt < qlen) ? fast_sigmoid(beta_raw) : 0.0f;
        }
        __syncthreads();  // Barrier #2

        // 5. Wait UMMA -> immediately launch next TMA + parallel L2 prefetches (NO extra barrier!) -> solve!
        mbar_wait_cta(&smem.mma_done, mma_phase);
        mma_phase ^= 1u;
        if (warp == 0u) {
          issue_state_tma_warp0(item + gridDim.x, true);
        }
        tc_fence_after();
        __syncwarp();
        float proj[kProbes];
        tc_ld_32x32b_x16(tmem + ((warp * 32u) << 16), proj);

        float u_new[kQ];
        u_new[0] = 0.0f;
#if LAOYAO_KDA_OUT_MXFP8
        float (*const o_smem)[kHeadDim] = reinterpret_cast<float (*)[kHeadDim]>(smem.b_hi);
#else
        [[maybe_unused]] __nv_bfloat16* out_p =
            p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + tid;
#endif
        float* corr_p = p.correction_cache + int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head + tid;
        static_for<0u, kQ>([&](auto t_c) {
          constexpr uint32_t t = decltype(t_c)::value;
          float acc = proj[t] * smem.inv_k[t];
          if constexpr (t > 0u) {
            static_for<0u, t>([&](auto s_c) {
              constexpr uint32_t s = decltype(s_c)::value;
              acc = fmaf(smem.pair_sums[a_pair_idx(t, s)], u_new[s], acc);
            });
          }
          u_new[t] = (vv[t] - acc) * smem.betas[t];
          float o = proj[kQ + t] * smem.inv_q[t];
          static_for<0u, t + 1u>([&](auto s_c) {
            constexpr uint32_t s = decltype(s_c)::value;
            o = fmaf(smem.pair_sums[b_pair_idx(kQ, t, s)], u_new[s], o);
          });
          if (t < qlen) {
#if LAOYAO_KDA_OUT_MXFP8
            o_smem[t][tid] = o;
#else
            if constexpr (!kIndexed) {
              *out_p = __float2bfloat16_rn(o);
            } else {
              const int64_t o_row = static_cast<int64_t>(smem.tok_rows[tr_slot][t]);
              p.out[o_row * p.out_row_stride + head * kHeadDim + tid] = __float2bfloat16_rn(o);
            }
#endif
            if (rec >= 0) *corr_p = u_new[t];
          }
#if !LAOYAO_KDA_OUT_MXFP8
          if constexpr (!kIndexed) {
            out_p += p.out_row_stride;
          }
#endif
          corr_p += p.corr_stride_pos;
        });
#if LAOYAO_KDA_OUT_MXFP8
        asm volatile("" ::: "memory");
#pragma unroll 1
        for (uint32_t t = 0u; t < qlen; ++t) {
          const uint32_t o_row =
              kIndexed ? static_cast<uint32_t>(smem.tok_rows[tr_slot][t]) : (static_cast<uint32_t>(bos) + t);
          uint8_t* qp = p.out_q + ((int64_t(o_row) * int64_t(p.H) + int64_t(head)) << 7) + tid;
          const uint32_t sf = quant_store_q_only_get_sf(qp, o_smem[t][tid]);
          if (lane == 0u) store_d128_group_scale1(p, sf, o_row, head, warp);
        }
        __syncthreads();
#endif
      } else {
        if (slot <= 0 && qlen > 0u) {
#if LAOYAO_KDA_OUT_MXFP8
#pragma unroll 1
          for (uint32_t t = 0u; t < qlen; ++t) {
            const int64_t z_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
            zero_d128_head_mxfp8(p, z_row, head, tid);
          }
#else
          const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
          if constexpr (!kIndexed) {
            __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + tid;
#pragma unroll 1
            for (uint32_t t = 0u; t < qlen; ++t) {
              *out_p = z;
              out_p += p.out_row_stride;
            }
          } else {
#pragma unroll 1
            for (uint32_t t = 0u; t < qlen; ++t) {
              const int64_t z_row = map_tok_row<true>(p, bos + int32_t(t));
              p.out[z_row * p.out_row_stride + head * kHeadDim + tid] = z;
            }
          }
#endif
        }
        __syncthreads();
        if (warp == 0u) {
          issue_state_tma_warp0(item + gridDim.x, true);
        }
      }
    } else {
    uint32_t n_pend = 0u;
    if constexpr (kDeferred) {
      if (live && rec >= 0) {
        int32_t np = p.pending_accepted[rec];
        if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
        if (np > 0) n_pend = static_cast<uint32_t>(np);
      }
    }
    const bool do_fold = kDeferred && (n_pend > 0u);

    float vv[kQ];
    if (live) {
      const uint32_t first_tap = do_fold ? (n_pend - 1u) : 0u;
      const uint32_t d_proj = p.H * kHeadDim;
      const float a_exp = fast_exp(p.a_log[head]);
      const float bias = p.dt_bias[head * kHeadDim + c];
      float beta_raw = 0.0f;
      if (tid < kQ && tid < qlen) {
        const int64_t b_row = map_tok_row<kIndexed>(p, bos + int32_t(tid));
        beta_raw = __bfloat162float(p.raw_beta[b_row * p.beta_row_stride + head]);
      }

      // 1. Read old records BEFORE any new record writes (Deferred mode)
      float old_k[kDeferred ? kQ : 1u];
      float old_d[kDeferred ? kQ : 1u];
      if constexpr (kDeferred) {
        if (do_fold) {
          const int64_t kg_base = int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head;
          const int64_t corr_base = int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < n_pend) {
              const int64_t kg_off = kg_base + int64_t(t) * p.kg_stride_pos;
              const float ok = __bfloat162float(p.key_gate_cache[kg_off + c]);
              const float og = __bfloat162float(p.key_gate_cache[kg_off + kHeadDim + c]);
              old_k[t] = ok;
              old_d[t] = kda_gate_decay(og, a_exp, bias, p.lower_bound, p.use_lower_bound);
              smem.u_old_s[t][c] = p.correction_cache[corr_base + int64_t(t) * p.corr_stride_pos + c];
            } else {
              old_k[t] = 0.0f;
              old_d[t] = 1.0f;
            }
          }
        }
      }

      // 2. Batch ALL upfront GMEM loads (conv_state, conv_weight, qkv, raw_g/f_a) for full MLP,
      //    then write rolled conv_state IMMEDIATELY so hist/cw/x_raw die before UMMA (<= 96 regs -> 5 CTAs/SM!).
      float qv[kQ];
      float kv[kQ];
      __nv_bfloat16 g_bf16[kQ];
      const int64_t conv_slot_off = int64_t(slot) * p.conv_stride_slot;
      {
        float hist[3][3];
        float4 cw[3];
        __nv_bfloat16 x_raw[3][kQ];
        if (p.conv_is_fp32 == 0u) {
          const __nv_bfloat16* cs_bf = static_cast<const __nv_bfloat16*>(p.conv_state) + conv_slot_off;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch = part * d_proj + head * kHeadDim + c;
            const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
            hist[part][0] = __bfloat162float(cs_bf[ch_off + int64_t(first_tap) * p.conv_stride_tap]);
            hist[part][1] = __bfloat162float(cs_bf[ch_off + int64_t(first_tap + 1u) * p.conv_stride_tap]);
            hist[part][2] = __bfloat162float(cs_bf[ch_off + int64_t(first_tap + 2u) * p.conv_stride_tap]);
            cw[part] = reinterpret_cast<const float4*>(p.conv_weight)[ch];
          }
        } else {
          const float* cs_f = static_cast<const float*>(p.conv_state) + conv_slot_off;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch = part * d_proj + head * kHeadDim + c;
            const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
            hist[part][0] = cs_f[ch_off + int64_t(first_tap) * p.conv_stride_tap];
            hist[part][1] = cs_f[ch_off + int64_t(first_tap + 1u) * p.conv_stride_tap];
            hist[part][2] = cs_f[ch_off + int64_t(first_tap + 2u) * p.conv_stride_tap];
            cw[part] = reinterpret_cast<const float4*>(p.conv_weight)[ch];
          }
        }
        if constexpr (!kIndexed) {
          const __nv_bfloat16* qkv_p = p.qkv + int64_t(bos) * p.qkv_row_stride + head * kHeadDim + c;
          const __nv_bfloat16* g_p =
              p.raw_g_or_fa + int64_t(bos) * p.g_row_stride + ((p.fuse_fb == 0u) ? (head * kHeadDim) : 0u) + c;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              x_raw[0][t] = qkv_p[0];
              x_raw[1][t] = qkv_p[d_proj];
              x_raw[2][t] = qkv_p[2u * d_proj];
              if (p.fuse_fb == 0u) {
                g_bf16[t] = *g_p;
              } else {
                fa_s_base[t * kHeadDim + c] = *g_p;
                g_bf16[t] = __float2bfloat16_rn(0.0f);
              }
            } else {
              const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
              x_raw[0][t] = z;
              x_raw[1][t] = z;
              x_raw[2][t] = z;
              g_bf16[t] = z;
            }
            qkv_p += p.qkv_row_stride;
            g_p += p.g_row_stride;
          }
        } else {
          if (tid < kQ && tid < qlen) {
            smem.tok_rows[tr_slot][tid] = static_cast<int32_t>(map_tok_row<true>(p, bos + int32_t(tid)));
          }
          const uint32_t g_col = ((p.fuse_fb == 0u) ? (head * kHeadDim) : 0u) + c;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const int64_t row = map_tok_row<true>(p, bos + int32_t(t));
              const __nv_bfloat16* qkv_p = p.qkv + row * p.qkv_row_stride + head * kHeadDim + c;
              x_raw[0][t] = qkv_p[0];
              x_raw[1][t] = qkv_p[d_proj];
              x_raw[2][t] = qkv_p[2u * d_proj];
              const __nv_bfloat16 gv = p.raw_g_or_fa[row * p.g_row_stride + g_col];
              if (p.fuse_fb == 0u) {
                g_bf16[t] = gv;
              } else {
                fa_s_base[t * kHeadDim + c] = gv;
                g_bf16[t] = __float2bfloat16_rn(0.0f);
              }
            } else {
              const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
              x_raw[0][t] = z;
              x_raw[1][t] = z;
              x_raw[2][t] = z;
              g_bf16[t] = z;
            }
          }
        }
        if (p.conv_is_fp32 == 0u) {
          __nv_bfloat16* cs_bf = static_cast<__nv_bfloat16*>(p.conv_state) + conv_slot_off;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch = part * d_proj + head * kHeadDim + c;
            const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
            cs_bf[ch_off + 0 * p.conv_stride_tap] = __float2bfloat16_rn(hist[part][1]);
            cs_bf[ch_off + 1 * p.conv_stride_tap] = __float2bfloat16_rn(hist[part][2]);
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) cs_bf[ch_off + int64_t(2u + t) * p.conv_stride_tap] = x_raw[part][t];
            }
          }
        } else {
          float* cs_f = static_cast<float*>(p.conv_state) + conv_slot_off;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch = part * d_proj + head * kHeadDim + c;
            const int64_t ch_off = int64_t(ch) * p.conv_stride_dim;
            cs_f[ch_off + 0 * p.conv_stride_tap] = hist[part][1];
            cs_f[ch_off + 1 * p.conv_stride_tap] = hist[part][2];
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) cs_f[ch_off + int64_t(2u + t) * p.conv_stride_tap] = __bfloat162float(x_raw[part][t]);
            }
          }
        }
#pragma unroll
        for (uint32_t part = 0u; part < 3u; ++part) {
          float win[kQ + 3u];
          win[0] = hist[part][0];
          win[1] = hist[part][1];
          win[2] = hist[part][2];
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            win[3u + t] = __bfloat162float(x_raw[part][t]);
          }
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            float y = 0.0f;
            if (t < qlen) {
              float acc = fmaf(win[t], cw[part].x, 0.0f);
              acc = fmaf(win[t + 1u], cw[part].y, acc);
              acc = fmaf(win[t + 2u], cw[part].z, acc);
              acc = fmaf(win[t + 3u], cw[part].w, acc);
              y = fast_silu(acc);
            }
            if (part == 0u) qv[t] = y;
            else if (part == 1u) kv[t] = y;
            else vv[t] = y;
          }
        }
      }

      // 3. Optional fused f_b_proj via 128-bit vectorized mma.sync + in-warp shuffle transpose (0 extra SMEM, 1 barrier!)
      if (p.fuse_fb != 0u) {
        __syncthreads();
        const uint32_t group = lane >> 2;
        const uint32_t quarter = lane & 3u;
        const uint32_t feat0 = head * kHeadDim + 32u * warp + group;
        const uint32_t feat1 = feat0 + 16u;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ch2 = 0u; ch2 < 4u; ++ch2) {
          const uint32_t col = 32u * ch2 + 8u * quarter;
          const uint4 ab = (group < kQ && group < qlen)
              ? *reinterpret_cast<const uint4*>(&fa_s_base[group * kHeadDim + col])
              : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a0_lo = __ldg(reinterpret_cast<const uint4*>(&p.f_b_weight[size_t(feat0) * kHeadDim + col]));
          const uint4 a0_hi = __ldg(reinterpret_cast<const uint4*>(&p.f_b_weight[size_t(feat0 + 8u) * kHeadDim + col]));
          const uint4 a1_lo = __ldg(reinterpret_cast<const uint4*>(&p.f_b_weight[size_t(feat1) * kHeadDim + col]));
          const uint4 a1_hi = __ldg(reinterpret_cast<const uint4*>(&p.f_b_weight[size_t(feat1 + 8u) * kHeadDim + col]));
          mma_m16n8k16_bf16(acc0, a0_lo.x, a0_hi.x, a0_lo.y, a0_hi.y, ab.x, ab.y);
          mma_m16n8k16_bf16(acc0, a0_lo.z, a0_hi.z, a0_lo.w, a0_hi.w, ab.z, ab.w);
          mma_m16n8k16_bf16(acc1, a1_lo.x, a1_hi.x, a1_lo.y, a1_hi.y, ab.x, ab.y);
          mma_m16n8k16_bf16(acc1, a1_lo.z, a1_hi.z, a1_lo.w, a1_hi.w, ab.z, ab.w);
        }
        const uint32_t p00 = pack_f32x2_to_bf16x2(acc0[0], acc0[1]);
        const uint32_t p01 = pack_f32x2_to_bf16x2(acc0[2], acc0[3]);
        const uint32_t p10 = pack_f32x2_to_bf16x2(acc1[0], acc1[1]);
        const uint32_t p11 = pack_f32x2_to_bf16x2(acc1[2], acc1[3]);
        const uint32_t row_grp = lane & 7u;
        const uint32_t row_blk = lane >> 3;
        static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
          constexpr uint32_t qi = decltype(q_c)::value;
          const uint32_t src_lane = (row_grp << 2) | qi;
          const uint32_t v00 = __shfl_sync(0xFFFFFFFFu, p00, src_lane);
          const uint32_t v01 = __shfl_sync(0xFFFFFFFFu, p01, src_lane);
          const uint32_t v10 = __shfl_sync(0xFFFFFFFFu, p10, src_lane);
          const uint32_t v11 = __shfl_sync(0xFFFFFFFFu, p11, src_lane);
          const uint32_t v_lo = (row_blk & 1u) ? v01 : v00;
          const uint32_t v_hi = (row_blk & 1u) ? v11 : v10;
          const uint32_t v = (row_blk & 2u) ? v_hi : v_lo;
          const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&v);
          g_bf16[2u * qi] = (2u * qi < qlen) ? v2.x : __float2bfloat16_rn(0.0f);
          if constexpr (2u * qi + 1u < kQ) {
            g_bf16[2u * qi + 1u] = (2u * qi + 1u < qlen) ? v2.y : __float2bfloat16_rn(0.0f);
          }
        });
      }

      // 4. Decays & UNNORMALIZED probes -> bf16_split into b_hi/b_lo (launch UMMA immediately!)
      float ds[kQ];
      float gamma = 1.0f;
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (t < qlen) {
          ds[t] = kda_gate_decay(__bfloat162float(g_bf16[t]), a_exp, bias, p.lower_bound, p.use_lower_bound);
        } else {
          ds[t] = 1.0f;
        }
        gamma *= ds[t];
        bf16_split(gamma * kv[t], smem.b_hi[b_offset + t * 8u], smem.b_lo[b_offset + t * 8u]);
        bf16_split(gamma * qv[t], smem.b_hi[b_offset + (kQ + t) * 8u], smem.b_lo[b_offset + (kQ + t) * 8u]);
      }

      // Fast warp scatter-reduce for Q, K, and (when deferred) old_K squared norms
      {
        float sq_vals[kNS];
#pragma unroll
        for (uint32_t i = 0u; i < kNS; ++i) sq_vals[i] = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          sq_vals[2u * t] = kv[t] * kv[t];
          sq_vals[2u * t + 1u] = qv[t] * qv[t];
        }
        if constexpr (kDeferred) {
          if (do_fold) {
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              sq_vals[2u * kQ + t] = old_k[t] * old_k[t];
            }
          }
        }
        float tot;
        uint32_t sel;
        warp_scatter_reduce<kNS>(sq_vals, lane, tot, sel);
        if ((lane & (32u / kNS - 1u)) == 0u) {
          smem.norm_partials[sel][warp] = tot;
        }
      }

      fence_proxy_async_shared();
      tc_fence_before();
      __syncthreads();

      // 5. Optional in-place deferred fold of a_tile + direct coalesced 16B GMEM store
      if constexpr (kDeferred) {
        if (do_fold) {
          float fd = 1.0f;
#pragma unroll
          for (uint32_t r_idx = 0u; r_idx < kQ; ++r_idx) {
            const uint32_t t = kQ - 1u - r_idx;
            float weighted = 0.0f;
            if (t < n_pend) {
              const float ok_sq = quad_sum_f32(smem.norm_partials[2u * kQ + t]);
              weighted = (old_k[t] * fast_rsqrt(ok_sq + kL2NormEps)) * fd;
              fd *= old_d[t];
            }
            smem.kp_s[t][c] = weighted;
          }
          smem.dn_s[c] = fd;
          __syncthreads();

          mbar_wait_cta(&smem.state_full, state_phase);
          const uint32_t lane_k = tid & 7u;
          const uint32_t row_base = tid >> 3;
#pragma unroll
          for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t k_base = half * 64u + lane_k * 8u;
            const float4 d_lo = load_smem_f32x4(&smem.dn_s[k_base]);
            const float4 d_hi = load_smem_f32x4(&smem.dn_s[k_base + 4u]);
#pragma unroll
            for (uint32_t pass = 0u; pass < 8u; pass += 2u) {
              const uint32_t row0 = pass * 16u + row_base;
              const uint32_t row1 = row0 + 16u;
              const uint32_t sw_c0 = lane_k ^ (row0 & 7u);
              const uint32_t sw_c1 = lane_k ^ (row1 & 7u);
              uint4* tile_ptr0 = reinterpret_cast<uint4*>(
                  reinterpret_cast<uint8_t*>(smem.a_tile) + half * 16384u + row0 * 128u + sw_c0 * 16u);
              uint4* tile_ptr1 = reinterpret_cast<uint4*>(
                  reinterpret_cast<uint8_t*>(smem.a_tile) + half * 16384u + row1 * 128u + sw_c1 * 16u);
              const uint4 raw0 = *tile_ptr0;
              const uint4 raw1 = *tile_ptr1;
              float s0[8], s1[8];
              unpack_bf16x2_to_f32(raw0.x, s0[0], s0[1]);
              unpack_bf16x2_to_f32(raw0.y, s0[2], s0[3]);
              unpack_bf16x2_to_f32(raw0.z, s0[4], s0[5]);
              unpack_bf16x2_to_f32(raw0.w, s0[6], s0[7]);
              unpack_bf16x2_to_f32(raw1.x, s1[0], s1[1]);
              unpack_bf16x2_to_f32(raw1.y, s1[2], s1[3]);
              unpack_bf16x2_to_f32(raw1.z, s1[4], s1[5]);
              unpack_bf16x2_to_f32(raw1.w, s1[6], s1[7]);
              float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
              float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
              for (uint32_t s_i = 0u; s_i < n_pend; ++s_i) {
                const float4 k_lo = load_smem_f32x4(&smem.kp_s[s_i][k_base]);
                const float4 k_hi = load_smem_f32x4(&smem.kp_s[s_i][k_base + 4u]);
                const float u0 = smem.u_old_s[s_i][row0];
                const float u1 = smem.u_old_s[s_i][row1];
                fma2_rn(u0, u0, k_lo.x, k_lo.y, a0[0], a0[1]);
                fma2_rn(u0, u0, k_lo.z, k_lo.w, a0[2], a0[3]);
                fma2_rn(u0, u0, k_hi.x, k_hi.y, a0[4], a0[5]);
                fma2_rn(u0, u0, k_hi.z, k_hi.w, a0[6], a0[7]);
                fma2_rn(u1, u1, k_lo.x, k_lo.y, a1[0], a1[1]);
                fma2_rn(u1, u1, k_lo.z, k_lo.w, a1[2], a1[3]);
                fma2_rn(u1, u1, k_hi.x, k_hi.y, a1[4], a1[5]);
                fma2_rn(u1, u1, k_hi.z, k_hi.w, a1[6], a1[7]);
              }
              fma2_rn(s0[0], s0[1], d_lo.x, d_lo.y, a0[0], a0[1]);
              fma2_rn(s0[2], s0[3], d_lo.z, d_lo.w, a0[2], a0[3]);
              fma2_rn(s0[4], s0[5], d_hi.x, d_hi.y, a0[4], a0[5]);
              fma2_rn(s0[6], s0[7], d_hi.z, d_hi.w, a0[6], a0[7]);
              fma2_rn(s1[0], s1[1], d_lo.x, d_lo.y, a1[0], a1[1]);
              fma2_rn(s1[2], s1[3], d_lo.z, d_lo.w, a1[2], a1[3]);
              fma2_rn(s1[4], s1[5], d_hi.x, d_hi.y, a1[4], a1[5]);
              fma2_rn(s1[6], s1[7], d_hi.z, d_hi.w, a1[6], a1[7]);
              uint4 p0, p1;
              p0.x = pack_f32x2_to_bf16x2(a0[0], a0[1]);
              p0.y = pack_f32x2_to_bf16x2(a0[2], a0[3]);
              p0.z = pack_f32x2_to_bf16x2(a0[4], a0[5]);
              p0.w = pack_f32x2_to_bf16x2(a0[6], a0[7]);
              p1.x = pack_f32x2_to_bf16x2(a1[0], a1[1]);
              p1.y = pack_f32x2_to_bf16x2(a1[2], a1[3]);
              p1.z = pack_f32x2_to_bf16x2(a1[4], a1[5]);
              p1.w = pack_f32x2_to_bf16x2(a1[6], a1[7]);
              *tile_ptr0 = p0;
              *tile_ptr1 = p1;
            }
          }
          fence_proxy_async_shared();
          tc_fence_before();
          __syncthreads();
        }
      }

      if (warp == 0u && elect_one()) {
        if (!do_fold) {
          mbar_wait_cta(&smem.state_full, state_phase);
        } else if constexpr (kDeferred) {
          // Async 4D SWIZZLE_128B TMA store overlaps 100% with UMMA reading smem.a_tile!
          tma_store_4d_evict_first(&tmap_state, 0, 0, static_cast<int32_t>(head), slot, &smem.a_tile[0]);
          tma_store_4d_evict_first(&tmap_state, 64, 0, static_cast<int32_t>(head), slot, &smem.a_tile[8192]);
          bulk_store_commit();
        }
        tc_fence_after();
        const uint32_t a_base = to_shared(smem.a_tile);
        const uint32_t hi_base = to_shared(smem.b_hi);
        const uint32_t lo_base = to_shared(smem.b_lo);
#pragma unroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
          const uint64_t a_desc = make_sw128_desc(a_base + (kt >> 2) * 16384u + (kt & 3u) * 32u);
          const uint64_t b_hi_d = make_nosw_desc(hi_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
          const uint64_t b_lo_d = make_nosw_desc(lo_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
          tc_umma_f16(tmem, a_desc, b_hi_d, (kt == 0u) ? 0u : 1u);
          tc_umma_f16(tmem, a_desc, b_lo_d, 1u);
        }
        tc_commit(&smem.mma_done);
      }
      state_phase ^= 1u;

      // 6. OVERLAPPED UNDERNEATH UMMA: couplings, conv_state roll, key_gate_cache, betas!
      float qs[kQ];
      float ks[kQ];
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        const float ik = fast_rsqrt(quad_sum_f32(smem.norm_partials[2u * t]) + kL2NormEps);
        const float iq = fast_rsqrt(quad_sum_f32(smem.norm_partials[2u * t + 1u]) + kL2NormEps) * p.scale;
        ks[t] = kv[t] * ik;
        qs[t] = qv[t] * iq;
        if (tid == 1u) {
          smem.inv_k[t] = ik;
          smem.inv_q[t] = iq;
        }
      }
      static_for<0u, kRounds>([&](auto rnd_c) {
        constexpr uint32_t rnd = decltype(rnd_c)::value;
        constexpr uint32_t kRem = (kNP - 32u * rnd < 32u) ? (kNP - 32u * rnd) : 32u;
        constexpr uint32_t kChunk = next_pow2_u32(kRem);
        float prods[kChunk];
#pragma unroll
        for (uint32_t j = 0u; j < kChunk; ++j) prods[j] = 0.0f;
        static_for<0u, kQ>([&](auto s_c) {
          constexpr uint32_t s = decltype(s_c)::value;
          float p_st = 1.0f;
          static_for<s, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            if constexpr (t > s) p_st *= ds[t];
            const float w_s = ks[s] * p_st;
            if constexpr (t > s) {
              constexpr uint32_t a_i = a_pair_idx(t, s);
              if constexpr (a_i >= 32u * rnd && a_i < 32u * rnd + kChunk) {
                prods[a_i - 32u * rnd] = w_s * ks[t];
              }
            }
            constexpr uint32_t b_i = b_pair_idx(kQ, t, s);
            if constexpr (b_i >= 32u * rnd && b_i < 32u * rnd + kChunk) {
              prods[b_i - 32u * rnd] = w_s * qs[t];
            }
          });
        });
        float tot;
        uint32_t sel;
        warp_scatter_reduce<kChunk>(prods, lane, tot, sel);
        if ((lane & (32u / kChunk - 1u)) == 0u) {
          smem.partial[rnd][warp][sel] = tot;
        }
      });

      if (rec >= 0) {
        __nv_bfloat16* kg_p =
            p.key_gate_cache + int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head + c;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          if (t < qlen) {
            kg_p[0] = __float2bfloat16_rn(kv[t]);
            kg_p[kHeadDim] = g_bf16[t];
          }
          kg_p += p.kg_stride_pos;
        }
      }
      if (tid < kQ) {
        smem.betas[tid] = (tid < qlen) ? fast_sigmoid(beta_raw) : 0.0f;
      }
      __syncthreads();

      if (tid < kNP) {
        const uint32_t r0 = tid >> 5;
        const uint32_t j0 = tid & 31u;
        smem.pair_sums[tid] = (smem.partial[r0][0][j0] + smem.partial[r0][1][j0]) +
                              (smem.partial[r0][2][j0] + smem.partial[r0][3][j0]);
      }

      // 7. Wait UMMA (cta-scope: zero CCTL.IVALL!) -> drain TMA store SMEM read -> release a_tile -> solve
      mbar_wait_cta(&smem.mma_done, mma_phase);
      mma_phase ^= 1u;
      if constexpr (kDeferred) {
        if (do_fold && warp == 0u && elect_one()) {
          bulk_store_wait_read0();
        }
      }
      __syncthreads();
      if (warp == 0u) {
        issue_state_tma_warp0(item + gridDim.x, true);
      }
      tc_fence_after();
      __syncwarp();
      float proj[kProbes];
      tc_ld_32x32b_x16(tmem + ((warp * 32u) << 16), proj);

      float u_new[kQ];
#if LAOYAO_KDA_OUT_MXFP8
      float (*const o_smem)[kHeadDim] = reinterpret_cast<float (*)[kHeadDim]>(smem.b_hi);
#else
      float o_val[kQ];
#endif
      u_new[0] = 0.0f;
      static_for<0u, kQ>([&](auto t_c) {
        constexpr uint32_t t = decltype(t_c)::value;
        float acc = proj[t] * smem.inv_k[t];
        if constexpr (t > 0u) {
          static_for<0u, t>([&](auto s_c) {
            constexpr uint32_t s = decltype(s_c)::value;
            acc = fmaf(smem.pair_sums[a_pair_idx(t, s)], u_new[s], acc);
          });
        }
        u_new[t] = (vv[t] - acc) * smem.betas[t];
      });
      float* corr_p = p.correction_cache + int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head + tid;
      static_for<0u, kQ>([&](auto t_c) {
        constexpr uint32_t t = decltype(t_c)::value;
        float o = proj[kQ + t] * smem.inv_q[t];
        static_for<0u, t + 1u>([&](auto s_c) {
          constexpr uint32_t s = decltype(s_c)::value;
          o = fmaf(smem.pair_sums[b_pair_idx(kQ, t, s)], u_new[s], o);
        });
#if LAOYAO_KDA_OUT_MXFP8
        o_smem[t][tid] = o;
#else
        o_val[t] = o;
#endif
        if (t < qlen && rec >= 0) {
          *corr_p = u_new[t];
        }
        corr_p += p.corr_stride_pos;
      });

#if LAOYAO_KDA_OUT_MXFP8
      asm volatile("" ::: "memory");
#endif
      if (p.fuse_onorm != 0u) {
        constexpr uint32_t kP2Q = next_pow2_u32(kQ);
        float o_sq[kP2Q];
#pragma unroll
        for (uint32_t t = 0u; t < kP2Q; ++t) {
#if LAOYAO_KDA_OUT_MXFP8
          const float ov = (t < kQ) ? o_smem[t][tid] : 0.0f;
          o_sq[t] = ov * ov;
#else
          o_sq[t] = (t < kQ) ? (o_val[t] * o_val[t]) : 0.0f;
#endif
        }
        float sq_tot;
        uint32_t sq_sel;
        warp_scatter_reduce<kP2Q>(o_sq, lane, sq_tot, sq_sel);
        if ((lane & (32u / kP2Q - 1u)) == 0u && sq_sel < kQ) {
          smem.out_sums[sq_sel][warp] = sq_tot;
        }
        __syncthreads();
        const float nw = load_norm_w(p.norm_weight, tid, p.norm_w_is_fp32);
#if LAOYAO_KDA_OUT_MXFP8
#pragma unroll 1
        for (uint32_t t = 0u; t < qlen; ++t) {
          const int64_t row = kIndexed ? static_cast<int64_t>(smem.tok_rows[tr_slot][t]) : (int64_t(bos) + int64_t(t));
          const float sumsq = quad_sum_f32(smem.out_sums[t]);
          const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
          const float og = __bfloat162float(p.o_gate[row * p.ogate_row_stride + head * kHeadDim + tid]);
          o_smem[t][tid] = (o_smem[t][tid] * rstd * nw) * fast_sigmoid(og);
        }
#else
        if constexpr (!kIndexed) {
          const __nv_bfloat16* og_p = p.o_gate + int64_t(bos) * p.ogate_row_stride + head * kHeadDim + tid;
          __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + tid;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const float sumsq = quad_sum_f32(smem.out_sums[t]);
              const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
              const float og = __bfloat162float(*og_p);
              const float y = (o_val[t] * rstd * nw) * fast_sigmoid(og);
              *out_p = __float2bfloat16_rn(y);
            }
            og_p += p.ogate_row_stride;
            out_p += p.out_row_stride;
          }
        } else {
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const int64_t row = static_cast<int64_t>(smem.tok_rows[tr_slot][t]);
              const float sumsq = quad_sum_f32(smem.out_sums[t]);
              const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
              const float og = __bfloat162float(p.o_gate[row * p.ogate_row_stride + head * kHeadDim + tid]);
              const float y = (o_val[t] * rstd * nw) * fast_sigmoid(og);
              p.out[row * p.out_row_stride + head * kHeadDim + tid] = __float2bfloat16_rn(y);
            }
          }
        }
#endif
      }
#if LAOYAO_KDA_OUT_MXFP8
      {
#pragma unroll 1
        for (uint32_t t = 0u; t < qlen; ++t) {
          const uint32_t o_row =
              kIndexed ? static_cast<uint32_t>(smem.tok_rows[tr_slot][t]) : (static_cast<uint32_t>(bos) + t);
          uint8_t* qp = p.out_q + ((int64_t(o_row) * int64_t(p.H) + int64_t(head)) << 7) + tid;
          const uint32_t sf = quant_store_q_only_get_sf(qp, o_smem[t][tid]);
          if (lane == 0u) store_d128_group_scale1(p, sf, o_row, head, warp);
        }
        __syncthreads();
      }
#else
      else {
        if constexpr (!kIndexed) {
          __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + tid;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              *out_p = __float2bfloat16_rn(o_val[t]);
            }
            out_p += p.out_row_stride;
          }
        } else {
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const int64_t row = static_cast<int64_t>(smem.tok_rows[tr_slot][t]);
              p.out[row * p.out_row_stride + head * kHeadDim + tid] = __float2bfloat16_rn(o_val[t]);
            }
          }
        }
      }
#endif
    } else {
      if (slot <= 0 && qlen > 0u) {
#if LAOYAO_KDA_OUT_MXFP8
#pragma unroll 1
        for (uint32_t t = 0u; t < qlen; ++t) {
          const int64_t z_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
          zero_d128_head_mxfp8(p, z_row, head, tid);
        }
#else
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        if constexpr (!kIndexed) {
          __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + tid;
#pragma unroll 1
          for (uint32_t t = 0u; t < qlen; ++t) {
            *out_p = z;
            out_p += p.out_row_stride;
          }
        } else {
#pragma unroll 1
          for (uint32_t t = 0u; t < qlen; ++t) {
            const int64_t z_row = map_tok_row<true>(p, bos + int32_t(t));
            p.out[z_row * p.out_row_stride + head * kHeadDim + tid] = z;
          }
        }
#endif
      }
      __syncthreads();
      if (warp == 0u) {
        issue_state_tma_warp0(item + gridDim.x, true);
      }
    }
    }  // end if constexpr (kStdFast)
  }

  if constexpr (kIndexed) {
    const int32_t real_tokens = p.query_start_loc[p.B];
    const int32_t pad_tokens = static_cast<int32_t>(p.token_indx_len) - real_tokens;
    if (pad_tokens > 0) {
      const uint32_t pad_items = static_cast<uint32_t>(pad_tokens) * p.H;
#if !LAOYAO_KDA_OUT_MXFP8
      const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#endif
      for (uint32_t pi = blockIdx.x; pi < pad_items; pi += gridDim.x) {
        const uint32_t p_tok = pi / p.H;
        const uint32_t p_head = pi - p_tok * p.H;
        const int64_t p_row = map_tok_row<true>(p, real_tokens + static_cast<int32_t>(p_tok));
#if LAOYAO_KDA_OUT_MXFP8
        zero_d128_head_mxfp8(p, p_row, p_head, tid);
#else
        p.out[p_row * p.out_row_stride + p_head * kHeadDim + tid] = z;
#endif
      }
    }
  }
#if LAOYAO_KDA_OUT_MXFP8
  zero_swizzled_pad_grid(p, tid);
#endif

  tc_fence_before();
  __syncthreads();
  if (warp == 0u) {
    if constexpr (kDeferred) {
      if (elect_one()) {
        bulk_store_wait_all();
      }
    }
    tc_fence_after();
    __syncwarp();
    tmem_dealloc_32(tmem);
    if (elect_one()) {
      pdl_trigger_secondary();
    }
  }
#else
  (void)tmap_state;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Variant 1B: BF16 ssm_state — 5-Warp Warp-Specialized Bulk DS Kernel (3 CTAs/SM)
//   160 threads = 4 compute warps (0..3) + 1 producer warp (4, pure elect_one()).
//   Supports full standard verify + optional fused f_b_proj (TMEM-pinned f_b_weight
//   via LDG.256 + tcgen05.mma TS mode overlapped with Conv1D) + optional fused
//   sigmoid-gated RMSNorm + zero-overhead token_indx (pre-resolved & pointer-cached
//   in Producer warp, stored in meta[2].rows) + L1::no_allocate streaming stores.
// ---------------------------------------------------------------------------

struct alignas(16) Bf16DsMeta {
  int32_t live;
  int32_t slot;
  int32_t bos;
  int32_t rec;
  uint32_t head;
  uint32_t qlen;
  float a_exp;
  uint32_t n_pend;
  int32_t rows[8];
};

template <uint32_t kQ, bool kFuseOnorm = false, bool kDeferred = false, bool kIndexed = false>
struct alignas(128) Bf16DsWsSmem {
  static constexpr uint32_t kNC = kQ * kQ;
  static constexpr uint32_t kNVNew = kNC + 2u * kQ;
  static constexpr uint32_t kNV = kNVNew;
  static constexpr uint32_t kRounds = (kNV + 31u) / 32u;
  static constexpr uint32_t kP2Q = next_pow2_u32(kQ);
  static constexpr bool kHalfBFold = kDeferred && (kQ == 6u);
  static constexpr uint32_t kBFoldRows = kHalfBFold ? 64u : kHeadDim;
  static constexpr uint32_t kRemTerms = (kDeferred && kQ > 5u) ? (kQ - 5u) : 1u;

  // 3 CTAs/SM layout (444 CTAs on B300):
  // - VerifyStd (!kDeferred): <= 64 KiB (196 KiB SMEM / 60 KiB L1 carveout, zero regression!)
  // - Deferred (kDeferred): <= 75 KiB (3 CTAs/SM), with w_s in SMEM, act+cache strictly disjoint
  //   from fold (a_fold + streaming b_fold_half), so act_empty fires BEFORE fold with zero Producer
  //   wait on fold_done[1] and zero extra CTA barriers!
  __nv_bfloat16 a_tile[kHeadDim * kHeadDim];                        // 32,768 B (1024B aligned via smem_ds_raw)
  alignas(128) __nv_bfloat16 b_hi[(kHeadDim / 8u) * kBKGroupBf16];  // 4,352 B (zero bank conflicts!)
  alignas(128) __nv_bfloat16 b_lo[(kHeadDim / 8u) * kBKGroupBf16];  // 4,352 B (zero bank conflicts!)
  struct {
    alignas(16) __nv_bfloat16 qkv_s[3][kQ][kHeadDim];               // 4,608 B (kQ=6)
    alignas(16) __nv_bfloat16 g_s[kQ][kHeadDim];                    // 1,536 B (kQ=6; raw_g or f_a)
    alignas(16) __nv_bfloat16 og_s[kFuseOnorm ? kQ : 1u][kFuseOnorm ? kHeadDim : 1u];
    alignas(16) float u_old_s[kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
    alignas(16) __nv_bfloat16 kg_old_s[kDeferred ? kQ : 1u][kDeferred ? (2u * kHeadDim) : 1u];
  } act;
  struct alignas(kDeferred ? 128 : 16) {
    alignas(kDeferred ? 128 : 16) __nv_bfloat16 a_fold[kDeferred ? 2u : 1u][kDeferred ? kHeadDim : 1u][kDeferred ? 8u : 1u];
    alignas(kDeferred ? 128 : 16) __nv_bfloat16 b_fold[kDeferred ? 2u : 1u][kDeferred ? kBFoldRows : 1u][kDeferred ? 8u : 1u];
  } fold;
  alignas(128) float w_s[3][kHeadDim][4];                           // 6,144 B (head-cached once/head)
  alignas(16) float bias_s[kHeadDim];                               // 512 B (head-cached once/head)
  union alignas(16) {
    struct {
      alignas(16) float dn_s[kDeferred ? kHeadDim : 4u];
      alignas(16) float kp_rem[kRemTerms][(kDeferred && kQ > 5u) ? kHeadDim : 4u];
    } fold_v;
    struct {
      alignas(16) float out_sums[kFuseOnorm ? 2u : 1u][kFuseOnorm ? kP2Q : 1u][4];
      float pair_sums[kNC];
      float inv_k[kQ];
      float inv_q[kQ];
      float betas[8];
    } epi_v;
  } scratch;
  alignas(16) float ok_sums[kDeferred ? kQ : 1u][4];                // 96 B (kQ=6, dedicated, race-free!)
  float partial[4][kNV];
  uint32_t pair_meta[kNC];
  Bf16DsMeta meta[2];
  struct alignas(16) {
    alignas(16) int32_t next_rows[kIndexed ? 8u : 1u];
    const __nv_bfloat16* q[kIndexed ? kQ : 1u];
    const __nv_bfloat16* g[kIndexed ? kQ : 1u];
    const __nv_bfloat16* og[(kIndexed && kFuseOnorm) ? kQ : 1u];
  } idx_s;
  alignas(8) uint64_t act_full;
  alignas(8) uint64_t act_empty;
  alignas(8) uint64_t state_full;
  alignas(8) uint64_t mma_done;
  alignas(8) uint64_t fb_done;
  // Deferred-only mbarriers: [0]=state_empty, [1]=state_half0_ready, [2..3]=fold_done[0..1]
  alignas(8) uint64_t def_mbar[kDeferred ? 4u : 1u];
  uint32_t tmem_base;
  // Followed at 128B-aligned dynamic offset by `conv_s[3][128 * conv_state_len]` (BF16).
};

static_assert(
    ((sizeof(Bf16DsWsSmem<6u, true, false, true>) + 127u) & ~127u) + 3u * kHeadDim * 8u * 2u <= 65536u,
    "VerifyStd Bf16DsWsSmem<6, true, false, true> + conv_s(len=8) must fit <= 65536 B (3 CTAs/SM, 60 KiB L1)!");
static_assert(
    ((sizeof(Bf16DsWsSmem<6u, true, true, true>) + 127u) & ~127u) + 3u * kHeadDim * 8u * 2u <= 76800u,
    "Deferred Bf16DsWsSmem<6, true, true, true> + conv_s(len=8) must fit <= 76800 B (75 KiB -> 3 CTAs/SM on B300)!");

template <uint32_t kQ, bool kIndexed = false, bool kFuseFb = false, bool kFuseOnorm = false, bool kDeferred = false>
__global__ void __launch_bounds__(160, (kQ <= 6u) ? 3 : 2) kda_verify_bf16_ds_ws_kernel(
    const __grid_constant__ CUtensorMap tmap_state,
    const VerifyParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = Bf16DsWsSmem<kQ, kFuseOnorm, kDeferred, kIndexed>;
  extern __shared__ __align__(1024) uint8_t smem_ds_raw[];
  S& smem = *reinterpret_cast<S*>(smem_ds_raw);

  constexpr uint32_t kConsumers = 128u;
  constexpr uint32_t kProducerWarp = 4u;
  constexpr uint32_t kNC = S::kNC;
  constexpr uint32_t kNVNew = S::kNVNew;
  constexpr uint32_t kNV = S::kNV;
  constexpr uint32_t kRounds = S::kRounds;
  constexpr uint32_t kNumActTensors = kFuseOnorm ? 5u : 4u;
  constexpr uint32_t kHeadWeightBytes = 3u * kHeadDim * 4u * 4u + kHeadDim * 4u;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const HeadPartition hp = make_head_partition(p.B, p.H, p.sm_count);
  const uint32_t count = hp.count;

  const uint32_t conv_len = p.conv_state_len;
  const uint32_t conv_part_bytes = kHeadDim * conv_len * 2u;
  const uint32_t conv_all_bytes = 3u * conv_part_bytes;
  __nv_bfloat16* const conv_s_base =
      reinterpret_cast<__nv_bfloat16*>(smem_ds_raw + ((sizeof(S) + 127u) & ~127u));

  auto load_tok_rows_smem = [&](int32_t bos_i, uint32_t qlen_i, int32_t* dst) {
    if constexpr (kIndexed) {
      int32_t tmp[kQ];
      if (p.token_indx_is_i64 != 0u) {
        const int64_t* tp = static_cast<const int64_t*>(p.token_indx) + bos_i;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          tmp[t] = (t < qlen_i) ? static_cast<int32_t>(__ldg(&tp[t])) : 0;
        }
      } else {
        const int32_t* tp = static_cast<const int32_t*>(p.token_indx) + bos_i;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          tmp[t] = (t < qlen_i) ? __ldg(&tp[t]) : 0;
        }
      }
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        dst[t] = tmp[t];
      }
    }
  };

  // Preload static item-0 head index + read-only weights BEFORE __syncthreads() / pdl_wait_primary()
  uint32_t pre_head = 0u, pre_req0 = 0u;
  float pre_a_exp = 0.0f;
  if (warp == kProducerWarp && count > 0u && elect_one()) {
    head_partition_item(hp, 0u, p.B, pre_head, pre_req0);
    pre_a_exp = fast_exp(p.a_log[pre_head]);
    if constexpr (kFuseFb) {
      prefetch_bulk_l2(
          p.f_b_weight + size_t(pre_head) * (kHeadDim * kHeadDim),
          kHeadDim * kHeadDim * 2u);
    }
  }

  pdl_wait_primary();
  if (warp == 0u) {
    __syncwarp();
    if constexpr (kFuseFb) {
      tmem_alloc_128(&smem.tmem_base);
    } else if constexpr (kDeferred) {
      tmem_alloc_64(&smem.tmem_base);
    } else {
      tmem_alloc_32(&smem.tmem_base);
    }
    tmem_relinquish();
  }
  if (tid == 0u) {
    mbar_init(&smem.act_full, 2u);
    mbar_init(&smem.act_empty, 1u);
    mbar_init(&smem.state_full, 1u);
    mbar_init(&smem.mma_done, 1u);
    if constexpr (kFuseFb) {
      mbar_init(&smem.fb_done, 1u);
    }
    if constexpr (kDeferred) {
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        mbar_init(&smem.def_mbar[i], 1u);
      }
    }
    fence_barrier_init();
  }
  if (tid < kConsumers) {
    if constexpr (2u * kQ < kProbes) {
      const uint32_t b_off = (tid >> 3) * kBKGroupBf16 + (tid & 7u);
      const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
      for (uint32_t n = 2u * kQ; n < kProbes; ++n) {
        smem.b_hi[b_off + n * 8u] = z;
        smem.b_lo[b_off + n * 8u] = z;
      }
    }
    if (tid < kNC) {
      smem.pair_meta[tid] = encode_pair_norm_meta(kQ, tid);
    }
  }
  fence_proxy_async_shared();
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = smem.tmem_base;

  if (warp == kProducerWarp) {
    // ================= PRODUCER WARP (warp 4, pure elect_one() -> ZERO ELECT peel loops, ZERO BRA.DIV!) =================
    if (elect_one()) {
      const uint32_t d_proj = p.H * kHeadDim;
      uint32_t live_loads = 0u;
      [[maybe_unused]] uint32_t store_phase = 0u;
      [[maybe_unused]] bool prev_fold_pending = false;
      [[maybe_unused]] bool pending_a_store = false;
      [[maybe_unused]] int32_t prev_fold_slot = 0;
      [[maybe_unused]] uint32_t prev_fold_head = 0u;
      bool prev_live = false;
      int32_t prev_slot = 0;
      uint32_t prev_head = 0u;
      uint32_t cached_head = 0xFFFFFFFFu;

      uint32_t c_head = pre_head, c_qlen = 0u;
      [[maybe_unused]] uint32_t c_n_pend = 0u;
      int32_t c_slot = 0, c_bos = 0, c_rec = -1;
      float c_a_exp = pre_a_exp;

      auto issue_act_loads = [&](uint32_t head, int32_t bos, uint32_t qlen) {
        if constexpr (!kIndexed) {
          const __nv_bfloat16* q_src = p.qkv + int64_t(bos) * p.qkv_row_stride + head * kHeadDim;
          const __nv_bfloat16* g_src =
              p.raw_g_or_fa + int64_t(bos) * p.g_row_stride + (kFuseFb ? 0u : (head * kHeadDim));
          [[maybe_unused]] const __nv_bfloat16* og_src =
              kFuseOnorm ? (p.o_gate + int64_t(bos) * p.ogate_row_stride + head * kHeadDim) : nullptr;
          const bool fa_contig = kFuseFb && (p.g_row_stride == kHeadDim);
          if (fa_contig) {
            bulk_load_1d(&smem.act.g_s[0][0], g_src, qlen * (kHeadDim * 2u), &smem.act_full);
          }
#pragma unroll 1
          for (uint32_t t = 0u; t < qlen; ++t) {
            bulk_load_1d(&smem.act.qkv_s[0][t][0], q_src, kHeadDim * 2u, &smem.act_full);
            bulk_load_1d(&smem.act.qkv_s[1][t][0], q_src + d_proj, kHeadDim * 2u, &smem.act_full);
            bulk_load_1d(&smem.act.qkv_s[2][t][0], q_src + 2u * d_proj, kHeadDim * 2u, &smem.act_full);
            if (!fa_contig) {
              bulk_load_1d(&smem.act.g_s[t][0], g_src, kHeadDim * 2u, &smem.act_full);
            }
            if constexpr (kFuseOnorm) {
              bulk_load_1d(&smem.act.og_s[t][0], og_src, kHeadDim * 2u, &smem.act_full);
              og_src += p.ogate_row_stride;
            }
            q_src += p.qkv_row_stride;
            g_src += p.g_row_stride;
          }
        } else {
          (void)head;
          (void)bos;
#pragma unroll 1
          for (uint32_t t = 0u; t < qlen; ++t) {
            const __nv_bfloat16* q_src = smem.idx_s.q[t];
            bulk_load_1d(&smem.act.qkv_s[0][t][0], q_src, kHeadDim * 2u, &smem.act_full);
            bulk_load_1d(&smem.act.qkv_s[1][t][0], q_src + d_proj, kHeadDim * 2u, &smem.act_full);
            bulk_load_1d(&smem.act.qkv_s[2][t][0], q_src + 2u * d_proj, kHeadDim * 2u, &smem.act_full);
            bulk_load_1d(&smem.act.g_s[t][0], smem.idx_s.g[t], kHeadDim * 2u, &smem.act_full);
            if constexpr (kFuseOnorm) {
              bulk_load_1d(&smem.act.og_s[t][0], smem.idx_s.og[t], kHeadDim * 2u, &smem.act_full);
            }
          }
        }
      };

      auto issue_def_loads = [&](uint32_t head_i, int32_t rec_i, uint32_t np_i) {
        if constexpr (kDeferred) {
          const float* u_src =
              p.correction_cache + int64_t(rec_i) * p.corr_stride_req + int64_t(head_i) * p.corr_stride_head;
          const __nv_bfloat16* kg_src =
              p.key_gate_cache + int64_t(rec_i) * p.kg_stride_req + int64_t(head_i) * p.kg_stride_head;
          if (p.corr_stride_pos == kHeadDim) {
            bulk_load_1d_evict_first(&smem.act.u_old_s[0][0], u_src, np_i * (kHeadDim * 4u), &smem.act_full);
          } else {
            for (uint32_t t = 0u; t < np_i; ++t) {
              bulk_load_1d_evict_first(
                  &smem.act.u_old_s[t][0], u_src + int64_t(t) * p.corr_stride_pos, kHeadDim * 4u, &smem.act_full);
            }
          }
          if (p.kg_stride_pos == 2u * kHeadDim) {
            bulk_load_1d_evict_first(&smem.act.kg_old_s[0][0], kg_src, np_i * (2u * kHeadDim * 2u), &smem.act_full);
          } else {
            for (uint32_t t = 0u; t < np_i; ++t) {
              bulk_load_1d_evict_first(
                  &smem.act.kg_old_s[t][0], kg_src + int64_t(t) * p.kg_stride_pos, 2u * kHeadDim * 2u, &smem.act_full);
            }
          }
        }
      };

      auto flush_prev_fold_tma_store = [&]() {
        if constexpr (kDeferred) {
          if (prev_fold_pending) {
            mbar_wait_cta(&smem.def_mbar[1], store_phase);
            tma_store_4d_evict_first(
                &tmap_state, 0, 0, static_cast<int32_t>(prev_fold_head), prev_fold_slot, &smem.a_tile[0]);
            bulk_store_commit();
            mbar_wait_cta(&smem.def_mbar[0], store_phase);
            tma_store_4d_evict_first(
                &tmap_state, 64, 0, static_cast<int32_t>(prev_fold_head), prev_fold_slot, &smem.a_tile[8192]);
            bulk_store_commit();
            store_phase ^= 1u;
            prev_fold_pending = false;
            pending_a_store = true;
          }
        }
      };

      for (uint32_t j = 0u; j < count; ++j) {
        const uint32_t mi = j & 1u;
        uint32_t head = c_head;
        int32_t slot = c_slot;
        int32_t bos = c_bos;
        uint32_t qlen = c_qlen;
        int32_t rec = c_rec;
        float a_exp = c_a_exp;
        bool live = (slot > 0) && (qlen > 0u);
        const bool need_head_w = live && (head != cached_head);
        uint32_t n_pend = kDeferred ? c_n_pend : 0u;
        bool do_fold = kDeferred && live && (n_pend > 0u);

        if (j == 0u) {
          // j == 0 Wave 1: load item-0 static weights (conv_weight + dt_bias)
          mbar_arrive_expect_tx(&smem.act_full, kHeadWeightBytes);
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch0 = part * d_proj + head * kHeadDim;
            bulk_load_1d(
                &smem.w_s[part][0][0],
                p.conv_weight + size_t(ch0) * 4u,
                kHeadDim * 4u * 4u,
                &smem.act_full);
          }
          bulk_load_1d(&smem.bias_s[0], p.dt_bias + size_t(head) * kHeadDim, kHeadDim * 4u, &smem.act_full);
          cached_head = head;

          // Read mutable item-0 metadata, ssm_state, conv_state, token_indx & activations
          slot = p.state_indices[pre_req0];
          bos = p.query_start_loc[pre_req0];
          const int32_t qlen_r0 = p.query_start_loc[pre_req0 + 1u] - bos;
          if (qlen_r0 > static_cast<int32_t>(p.max_Q)) __trap();
          qlen = (qlen_r0 > 0) ? static_cast<uint32_t>(qlen_r0) : 0u;
          rec = p.record_rows[pre_req0];
          live = (slot > 0) && (qlen > 0u);
          a_exp = live ? pre_a_exp : 0.0f;

          if constexpr (kDeferred) {
            if (live && rec >= 0) {
              int32_t np = p.pending_accepted[rec];
              if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
              if (np > 0) n_pend = static_cast<uint32_t>(np);
            }
            do_fold = live && (n_pend > 0u);
            if (do_fold) {
              prev_fold_pending = true;
              prev_fold_slot = slot;
              prev_fold_head = head;
            }
          }

          if (live) {
            mbar_arrive_expect_tx(&smem.state_full, kHeadDim * kHeadDim * 2u);
            tma_load_4d_evict_first(&smem.a_tile[0], &tmap_state, 0, 0, static_cast<int32_t>(head), slot, &smem.state_full);
            tma_load_4d_evict_first(&smem.a_tile[8192], &tmap_state, 64, 0, static_cast<int32_t>(head), slot, &smem.state_full);
            ++live_loads;
          }
          if constexpr (kIndexed) {
            load_tok_rows_smem(bos, qlen, smem.meta[mi].rows);
            if (live) {
              const uint32_t g_col0 = kFuseFb ? 0u : (head * kHeadDim);
#pragma unroll 1
              for (uint32_t t = 0u; t < qlen; ++t) {
                const int64_t r = static_cast<int64_t>(smem.meta[mi].rows[t]);
                smem.idx_s.q[t] = p.qkv + r * p.qkv_row_stride + head * kHeadDim;
                smem.idx_s.g[t] = p.raw_g_or_fa + r * p.g_row_stride + g_col0;
                if constexpr (kFuseOnorm) {
                  smem.idx_s.og[t] = p.o_gate + r * p.ogate_row_stride + head * kHeadDim;
                }
              }
            }
          }

          smem.meta[mi].live = live ? 1 : 0;
          smem.meta[mi].slot = slot;
          smem.meta[mi].bos = bos;
          smem.meta[mi].rec = rec;
          smem.meta[mi].head = head;
          smem.meta[mi].qlen = qlen;
          smem.meta[mi].a_exp = a_exp;
          smem.meta[mi].n_pend = n_pend;
          const uint32_t wave2_bytes =
              (live ? (conv_all_bytes + kNumActTensors * qlen * (kHeadDim * 2u)) : 0u) +
              (do_fold ? (n_pend * (kHeadDim * 4u + 2u * kHeadDim * 2u)) : 0u);
          mbar_arrive_expect_tx_cta(&smem.act_full, wave2_bytes);
          if (live) {
            const __nv_bfloat16* src_slot =
                static_cast<const __nv_bfloat16*>(p.conv_state) + int64_t(slot) * p.conv_stride_slot;
#pragma unroll
            for (uint32_t part = 0u; part < 3u; ++part) {
              const uint32_t ch0 = part * d_proj + head * kHeadDim;
              bulk_load_1d(
                  conv_s_base + part * (kHeadDim * conv_len),
                  src_slot + int64_t(ch0) * p.conv_stride_dim,
                  conv_part_bytes,
                  &smem.act_full);
            }
            issue_act_loads(head, bos, qlen);
            if (do_fold) {
              issue_def_loads(head, rec, n_pend);
            }
          }
        } else {
          // j > 0 (post-PDL): launch prev conv_s bulk-store, overlap SMEM read drain with disjoint
          // act/def/weight loads, drain conv_s (read 0) & load conv_s, THEN wait state_empty/mma_done & load a_tile!
          mbar_wait_cta(&smem.act_empty, (j - 1u) & 1u);
          if (prev_live) {
            __nv_bfloat16* dst_slot =
                static_cast<__nv_bfloat16*>(p.conv_state) + int64_t(prev_slot) * p.conv_stride_slot;
#pragma unroll
            for (uint32_t part = 0u; part < 3u; ++part) {
              const uint32_t ch0 = part * d_proj + prev_head * kHeadDim;
              bulk_store_1d_evict_first(
                  dst_slot + int64_t(ch0) * p.conv_stride_dim,
                  conv_s_base + part * (kHeadDim * conv_len),
                  conv_part_bytes);
            }
            bulk_store_commit();
          }

          smem.meta[mi].live = live ? 1 : 0;
          smem.meta[mi].slot = slot;
          smem.meta[mi].bos = bos;
          smem.meta[mi].rec = rec;
          smem.meta[mi].head = head;
          smem.meta[mi].qlen = qlen;
          smem.meta[mi].a_exp = a_exp;
          smem.meta[mi].n_pend = n_pend;
          if constexpr (kIndexed) {
            *reinterpret_cast<uint4*>(&smem.meta[mi].rows[0]) =
                *reinterpret_cast<const uint4*>(&smem.idx_s.next_rows[0]);
            if constexpr (kQ > 4u) {
              *reinterpret_cast<uint4*>(&smem.meta[mi].rows[4]) =
                  *reinterpret_cast<const uint4*>(&smem.idx_s.next_rows[4]);
            }
          }
          const uint32_t act_w_bytes =
              (live ? (kNumActTensors * qlen * (kHeadDim * 2u)) : 0u) +
              (do_fold ? (n_pend * (kHeadDim * 4u + 2u * kHeadDim * 2u)) : 0u) +
              (need_head_w ? kHeadWeightBytes : 0u);
          mbar_arrive_expect_tx_cta(&smem.act_full, act_w_bytes);
          if (live) {
            issue_act_loads(head, bos, qlen);
            if (do_fold) {
              issue_def_loads(head, rec, n_pend);
            }
            if (need_head_w) {
#pragma unroll
              for (uint32_t part = 0u; part < 3u; ++part) {
                const uint32_t ch0 = part * d_proj + head * kHeadDim;
                bulk_load_1d(
                    &smem.w_s[part][0][0],
                    p.conv_weight + size_t(ch0) * 4u,
                    kHeadDim * 4u * 4u,
                    &smem.act_full);
              }
              bulk_load_1d(&smem.bias_s[0], p.dt_bias + size_t(head) * kHeadDim, kHeadDim * 4u, &smem.act_full);
              cached_head = head;
            }
          }
          if (prev_live) {
            bulk_store_wait_read0();
            if constexpr (kDeferred) pending_a_store = false;
          }
          mbar_arrive_expect_tx(&smem.act_full, live ? conv_all_bytes : 0u);
          if (live) {
            const __nv_bfloat16* src_slot =
                static_cast<const __nv_bfloat16*>(p.conv_state) + int64_t(slot) * p.conv_stride_slot;
#pragma unroll
            for (uint32_t part = 0u; part < 3u; ++part) {
              const uint32_t ch0 = part * d_proj + head * kHeadDim;
              bulk_load_1d(
                  conv_s_base + part * (kHeadDim * conv_len),
                  src_slot + int64_t(ch0) * p.conv_stride_dim,
                  conv_part_bytes,
                  &smem.act_full);
            }
          }
          flush_prev_fold_tma_store();
          if (live) {
            if (live_loads > 0u) {
              mbar_wait_cta(&smem.mma_done, (live_loads - 1u) & 1u);
            }
            if constexpr (kDeferred) {
              if (pending_a_store) {
                bulk_store_wait_read0();
                pending_a_store = false;
              }
            }
            mbar_arrive_expect_tx(&smem.state_full, kHeadDim * kHeadDim * 2u);
            tma_load_4d_evict_first(&smem.a_tile[0], &tmap_state, 0, 0, static_cast<int32_t>(head), slot, &smem.state_full);
            tma_load_4d_evict_first(&smem.a_tile[8192], &tmap_state, 64, 0, static_cast<int32_t>(head), slot, &smem.state_full);
            ++live_loads;
            if constexpr (kDeferred) {
              if (do_fold) {
                prev_fold_pending = true;
                prev_fold_slot = slot;
                prev_fold_head = head;
              }
            }
          }
        }

        // Preload next item's metadata & issue L2 prefetches (ssm_state, conv_state, deferred caches, f_b_weight, qkv/g/og)!
        if (j + 1u < count) {
          uint32_t n_req;
          head_partition_item(hp, j + 1u, p.B, c_head, n_req);
          c_slot = p.state_indices[n_req];
          c_bos = p.query_start_loc[n_req];
          const int32_t n_qlen_r = p.query_start_loc[n_req + 1u] - c_bos;
          if (n_qlen_r > static_cast<int32_t>(p.max_Q)) __trap();
          c_qlen = (n_qlen_r > 0) ? static_cast<uint32_t>(n_qlen_r) : 0u;
          c_rec = p.record_rows[n_req];
          c_a_exp = (c_slot > 0 && c_qlen > 0u) ? fast_exp(p.a_log[c_head]) : 0.0f;
          if (c_slot > 0 && c_qlen > 0u) {
            prefetch_bulk_l2(
                static_cast<const __nv_bfloat16*>(p.ssm_state) +
                    int64_t(c_slot) * p.ssm_stride_slot + int64_t(c_head) * p.ssm_stride_head,
                kHeadDim * kHeadDim * 2u);
            const __nv_bfloat16* nc =
                static_cast<const __nv_bfloat16*>(p.conv_state) + int64_t(c_slot) * p.conv_stride_slot;
#pragma unroll
            for (uint32_t part = 0u; part < 3u; ++part) {
              const uint32_t ch0 = part * d_proj + c_head * kHeadDim;
              prefetch_bulk_l2(nc + int64_t(ch0) * p.conv_stride_dim, conv_part_bytes);
            }
            if constexpr (kDeferred) {
              c_n_pend = 0u;
              if (c_rec >= 0) {
                int32_t np = p.pending_accepted[c_rec];
                if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
                if (np > 0) c_n_pend = static_cast<uint32_t>(np);
              }
              if (c_n_pend > 0u) {
                const float* nu =
                    p.correction_cache + int64_t(c_rec) * p.corr_stride_req + int64_t(c_head) * p.corr_stride_head;
                const __nv_bfloat16* nkg =
                    p.key_gate_cache + int64_t(c_rec) * p.kg_stride_req + int64_t(c_head) * p.kg_stride_head;
                if (p.corr_stride_pos == kHeadDim) {
                  prefetch_bulk_l2(nu, c_n_pend * (kHeadDim * 4u));
                }
                if (p.kg_stride_pos == 2u * kHeadDim) {
                  prefetch_bulk_l2(nkg, c_n_pend * (2u * kHeadDim * 2u));
                }
              }
            }
            if constexpr (kFuseFb) {
              if (c_head != head) {
                prefetch_bulk_l2(
                    p.f_b_weight + size_t(c_head) * (kHeadDim * kHeadDim),
                    kHeadDim * kHeadDim * 2u);
              }
            }
          } else if constexpr (kDeferred) {
            c_n_pend = 0u;
          }
          load_tok_rows_smem(c_bos, c_qlen, smem.idx_s.next_rows);
          if (c_slot > 0 && c_qlen > 0u) {
            if constexpr (!kIndexed) {
              const __nv_bfloat16* nq = p.qkv + int64_t(c_bos) * p.qkv_row_stride + c_head * kHeadDim;
              const __nv_bfloat16* ng =
                  p.raw_g_or_fa + int64_t(c_bos) * p.g_row_stride + (kFuseFb ? 0u : (c_head * kHeadDim));
              [[maybe_unused]] const __nv_bfloat16* nog =
                  kFuseOnorm ? (p.o_gate + int64_t(c_bos) * p.ogate_row_stride + c_head * kHeadDim) : nullptr;
              const bool fa_contig = kFuseFb && (p.g_row_stride == kHeadDim);
              if (fa_contig) {
                prefetch_bulk_l2(ng, c_qlen * (kHeadDim * 2u));
              }
#pragma unroll 1
              for (uint32_t t = 0u; t < c_qlen; ++t) {
                prefetch_bulk_l2(nq, kHeadDim * 2u);
                prefetch_bulk_l2(nq + d_proj, kHeadDim * 2u);
                prefetch_bulk_l2(nq + 2u * d_proj, kHeadDim * 2u);
                if (!fa_contig) prefetch_bulk_l2(ng, kHeadDim * 2u);
                if constexpr (kFuseOnorm) prefetch_bulk_l2(nog, kHeadDim * 2u);
                nq += p.qkv_row_stride;
                ng += p.g_row_stride;
                if constexpr (kFuseOnorm) nog += p.ogate_row_stride;
              }
            } else {
              const uint32_t g_col = kFuseFb ? 0u : (c_head * kHeadDim);
#pragma unroll 1
              for (uint32_t t = 0u; t < c_qlen; ++t) {
                const int64_t nrow = static_cast<int64_t>(smem.idx_s.next_rows[t]);
                const __nv_bfloat16* nq = p.qkv + nrow * p.qkv_row_stride + c_head * kHeadDim;
                const __nv_bfloat16* ng = p.raw_g_or_fa + nrow * p.g_row_stride + g_col;
                smem.idx_s.q[t] = nq;
                smem.idx_s.g[t] = ng;
                prefetch_bulk_l2(nq, kHeadDim * 2u);
                prefetch_bulk_l2(nq + d_proj, kHeadDim * 2u);
                prefetch_bulk_l2(nq + 2u * d_proj, kHeadDim * 2u);
                prefetch_bulk_l2(ng, kHeadDim * 2u);
                if constexpr (kFuseOnorm) {
                  const __nv_bfloat16* nog = p.o_gate + nrow * p.ogate_row_stride + c_head * kHeadDim;
                  smem.idx_s.og[t] = nog;
                  prefetch_bulk_l2(nog, kHeadDim * 2u);
                }
              }
            }
          }
        }

        prev_live = live;
        prev_slot = slot;
        prev_head = head;
      }

      if (count > 0u) {
        mbar_wait_cta(&smem.act_empty, (count - 1u) & 1u);
        if (prev_live) {
          __nv_bfloat16* dst_slot =
              static_cast<__nv_bfloat16*>(p.conv_state) + int64_t(prev_slot) * p.conv_stride_slot;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch0 = part * d_proj + prev_head * kHeadDim;
            bulk_store_1d_evict_first(
                dst_slot + int64_t(ch0) * p.conv_stride_dim,
                conv_s_base + part * (kHeadDim * conv_len),
                conv_part_bytes);
          }
          bulk_store_commit();
        }
        flush_prev_fold_tma_store();
        if (prev_live || (kDeferred && pending_a_store)) {
          bulk_store_wait_all();
        }
      }
    }
  } else {
    // ================= 4 COMPUTE WARPS (warps 0..3) =================
    const uint32_t c = tid;
    const uint32_t b_offset = (c >> 3) * kBKGroupBf16 + (c & 7u);
    const uint32_t ch_s = c * conv_len;
    const uint32_t conv_part_elems = kHeadDim * conv_len;
    [[maybe_unused]] const float half_nw =
        kFuseOnorm ? (0.5f * load_norm_w(p.norm_weight, c, p.norm_w_is_fp32)) : 0.0f;
    // Preload item-0 head's f_b_weight (32 KB) ONCE into TMEM cols [64..127]
    [[maybe_unused]] uint32_t cached_fb_head = 0xFFFFFFFFu;
    [[maybe_unused]] uint32_t fb_phase = 0u;
    if constexpr (kFuseFb) {
      if (count > 0u) {
        uint32_t head0, req0_unused;
        head_partition_item(hp, 0u, p.B, head0, req0_unused);
        load_fb_weight_to_tmem(p.f_b_weight, head0, c, warp, tmem);
        tc_fence_before();
        cached_fb_head = head0;
      }
    }
    [[maybe_unused]] const int32_t real_tokens_pre = kIndexed ? __ldg(&p.query_start_loc[p.B]) : 0;

    uint32_t state_phase = 0u;
    uint32_t mma_phase = 0u;
    [[maybe_unused]] uint32_t fold_phase = 0u;

    for (uint32_t j = 0u; j < count; ++j) {
      const uint32_t mi = j & 1u;
      mbar_wait_cta(&smem.act_full, mi);
      const int32_t m_live = smem.meta[mi].live;

      if (__builtin_expect(__any_sync(0xFFFFFFFFu, m_live != 0) != 0, 1)) {
        const uint32_t head = smem.meta[mi].head;
        const int32_t bos = smem.meta[mi].bos;
        const uint32_t qlen = smem.meta[mi].qlen;
        const int32_t rec = smem.meta[mi].rec;
        const float a_exp = smem.meta[mi].a_exp;
        [[maybe_unused]] const uint32_t n_pend = kDeferred ? smem.meta[mi].n_pend : 0u;
        [[maybe_unused]] const bool do_fold = kDeferred && (n_pend > 0u);

        // 0. Fire TMEM-pinned f_b_proj tcgen05.mma TS mode IMMEDIATELY after act_full so it overlaps
        //    with bias, raw_beta, o_gate packing, AND the entire 3-part Conv1D + SiLU + conv_s roll!
        if constexpr (kFuseFb) {
          if (head != cached_fb_head) {
            load_fb_weight_to_tmem(p.f_b_weight, head, c, warp, tmem);
            tc_fence_before();
            cached_fb_head = head;
          }
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            smem.b_hi[b_offset + t * 8u] = smem.act.g_s[t][c];
          }
          fence_proxy_async_shared();
          bar_sync(1u, kConsumers);
          if (warp == 0u && elect_one()) {
            tc_fence_after();
            const uint32_t hi_base = to_shared(smem.b_hi);
#pragma unroll
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
              const uint64_t b_desc = make_nosw_desc(hi_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
              tc_umma_f16_ts_n8(tmem + 16u, tmem + 64u + kt * 8u, b_desc, (kt == 0u) ? 0u : 1u);
            }
            tc_commit(&smem.fb_done);
          }
        }

        const float bias = smem.bias_s[c];

        constexpr uint32_t kBetaTid = kHeadDim - kQ;
        float beta_raw = 0.0f;
        if (tid >= kBetaTid && (tid - kBetaTid) < qlen) {
          const uint32_t bt = tid - kBetaTid;
          const int64_t b_row = kIndexed ? static_cast<int64_t>(smem.meta[mi].rows[bt]) : (int64_t(bos) + int64_t(bt));
          beta_raw = __bfloat162float(p.raw_beta[b_row * p.beta_row_stride + head]);
        }

        // 1. Streaming per-part Conv1D + SiLU + vectorized in-place conv_s roll!
        //    Also streams k_bf16 directly to key_gate_cache in part==1 (saves kQ regs -> STACK:0 even at kQ=8!).
        float qv[kQ];
        float kv[kQ];
        float vv[kQ];
        __nv_bfloat16* const kg_head_p =
            p.key_gate_cache + int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head + c;
        const uint32_t first_tap = (kDeferred && do_fold) ? (n_pend - 1u) : 0u;
        const bool conv_aligned4 = ((conv_len & 3u) == 0u);
        const bool conv_vec_k6 = (kQ == 6u) && ((conv_len & 7u) == 0u) && (qlen == 6u);
#pragma unroll
        for (uint32_t part = 0u; part < 3u; ++part) {
          const float4 w4 = load_smem_f32x4(&smem.w_s[part][c][0]);
          __nv_bfloat16* const cs_b = conv_s_base + part * conv_part_elems + ch_s;
          __nv_bfloat16 h0, h1, h2;
          if ((!kDeferred || (first_tap & 3u) == 0u) && conv_aligned4) {
            const uint2 h_raw = *reinterpret_cast<const uint2*>(cs_b + (kDeferred ? first_tap : 0u));
            const __nv_bfloat162 h01 = *reinterpret_cast<const __nv_bfloat162*>(&h_raw.x);
            const __nv_bfloat162 h23 = *reinterpret_cast<const __nv_bfloat162*>(&h_raw.y);
            h0 = h01.x;
            h1 = h01.y;
            h2 = h23.x;
          } else if (kDeferred && ((first_tap & 3u) == 1u) && conv_aligned4) {
            const uint2 h_raw = *reinterpret_cast<const uint2*>(cs_b + (first_tap - 1u));
            const __nv_bfloat162 h01 = *reinterpret_cast<const __nv_bfloat162*>(&h_raw.x);
            const __nv_bfloat162 h23 = *reinterpret_cast<const __nv_bfloat162*>(&h_raw.y);
            h0 = h01.y;
            h1 = h23.x;
            h2 = h23.y;
          } else {
            h0 = cs_b[first_tap];
            h1 = cs_b[first_tap + 1u];
            h2 = cs_b[first_tap + 2u];
          }
          __nv_bfloat16 raw_p[kQ];
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            raw_p[t] = smem.act.qkv_s[part][t][c];
          }
          if constexpr (kQ == 6u) {
            if (conv_vec_k6) {
              const __nv_bfloat162 w0 = __halves2bfloat162(h1, h2);
              const __nv_bfloat162 w1 = __halves2bfloat162(raw_p[0], raw_p[1]);
              const __nv_bfloat162 w2 = __halves2bfloat162(raw_p[2], raw_p[3]);
              const __nv_bfloat162 w3 = __halves2bfloat162(raw_p[4], raw_p[5]);
              uint4 rolled;
              rolled.x = *reinterpret_cast<const uint32_t*>(&w0);
              rolled.y = *reinterpret_cast<const uint32_t*>(&w1);
              rolled.z = *reinterpret_cast<const uint32_t*>(&w2);
              rolled.w = *reinterpret_cast<const uint32_t*>(&w3);
              *reinterpret_cast<uint4*>(cs_b) = rolled;
            } else {
              cs_b[0] = h1;
              cs_b[1] = h2;
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                if (t < qlen) cs_b[2u + t] = raw_p[t];
              }
            }
          } else {
            cs_b[0] = h1;
            cs_b[1] = h2;
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) cs_b[2u + t] = raw_p[t];
            }
          }
          float win[kQ + 3u];
          win[0] = __bfloat162float(h0);
          win[1] = __bfloat162float(h1);
          win[2] = __bfloat162float(h2);
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            win[3u + t] = (t < qlen) ? __bfloat162float(raw_p[t]) : 0.0f;
          }
          static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
            constexpr uint32_t qi = decltype(q_c)::value;
            constexpr uint32_t t0 = 2u * qi;
            constexpr uint32_t t1 = 2u * qi + 1u;
            float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f;
            if constexpr (t1 < kQ) {
              w10 = win[t1];
              w11 = win[t1 + 1u];
              w12 = win[t1 + 2u];
              w13 = win[t1 + 3u];
            }
            float a0, a1;
            mul2_rn(win[t0], w10, w4.x, w4.x, a0, a1);
            fma2_rn(win[t0 + 1u], w11, w4.y, w4.y, a0, a1);
            fma2_rn(win[t0 + 2u], w12, w4.z, w4.z, a0, a1);
            fma2_rn(win[t0 + 3u], w13, w4.w, w4.w, a0, a1);
            float h0, h1;
            mul2_rn(a0, a1, 0.5f, 0.5f, h0, h1);
            const float th0 = fast_tanh(h0);
            const float th1 = (t1 < kQ) ? fast_tanh(h1) : 0.0f;
            float y0 = h0, y1 = h1;
            fma2_rn(h0, h1, th0, th1, y0, y1);
            const float y0_m = (t0 < qlen) ? y0 : 0.0f;
            const float y1_m = (t1 < kQ && t1 < qlen) ? y1 : 0.0f;
            const uint32_t y_pk = pack_f32x2_to_bf16x2(y0_m, y1_m);
            float yf0, yf1;
            unpack_bf16x2_to_f32(y_pk, yf0, yf1);
            const __nv_bfloat162 yb2 = *reinterpret_cast<const __nv_bfloat162*>(&y_pk);
            if (part == 0u) {
              qv[t0] = yf0;
              if constexpr (t1 < kQ) qv[t1] = yf1;
            } else if (part == 1u) {
              kv[t0] = yf0;
              if constexpr (t1 < kQ) kv[t1] = yf1;
              if (rec >= 0) {
                if (t0 < qlen) st_global_na_bf16(kg_head_p + int64_t(t0) * p.kg_stride_pos, yb2.x);
                if constexpr (t1 < kQ) {
                  if (t1 < qlen) st_global_na_bf16(kg_head_p + int64_t(t1) * p.kg_stride_pos, yb2.y);
                }
              }
            } else {
              vv[t0] = yf0;
              if constexpr (t1 < kQ) vv[t1] = yf1;
            }
          });
        }

        // Retrieve raw_g from SMEM g_s or TMEM [16..23] and immediately compute bounded log-decays,
        // L1::no_allocate gate cache writes, and unnormalized bf16_split probes!
        [[maybe_unused]] float g_f[kFuseFb ? 8u : 1u];
        if constexpr (kFuseFb) {
          mbar_wait_cta(&smem.fb_done, fb_phase);
          fb_phase ^= 1u;
          tc_fence_after();
          __syncwarp();
          tc_ld_32x32b_x8(tmem + ((warp * 32u) << 16) + 16u, g_f);
        }

        // 2. Bounded log-decays (`ev = e^{L_t}`, `wv = e^{-L_t} k_t`), L1::no_allocate gate writes, unnormalized probes!
        float ev[kQ];
        float wv[kQ];
        float cum = 0.0f;
        __nv_bfloat16* kg_g_p = kg_head_p + kHeadDim;
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          if (t < qlen) {
            __nv_bfloat16 gb;
            if constexpr (kFuseFb) {
              gb = __float2bfloat16_rn(g_f[t]);
            } else {
              gb = smem.act.g_s[t][c];
            }
            if (rec >= 0) {
              st_global_na_bf16(kg_g_p, gb);
            }
            cum += p.lower_bound * fast_sigmoid(a_exp * (__bfloat162float(gb) + bias));
          }
          kg_g_p += p.kg_stride_pos;
          ev[t] = fast_exp(cum);
          wv[t] = fast_exp(-cum) * kv[t];
          bf16_split(ev[t] * kv[t], smem.b_hi[b_offset + t * 8u], smem.b_lo[b_offset + t * 8u]);
          bf16_split(ev[t] * qv[t], smem.b_hi[b_offset + (kQ + t) * 8u], smem.b_lo[b_offset + (kQ + t) * 8u]);
        }

        // 3. Fused unnormalized couplings + Q/K (+ old_K when Deferred) squared norms in warp scatter-reduce!
        static_for<0u, kRounds>([&](auto rnd_c) {
          constexpr uint32_t rnd = decltype(rnd_c)::value;
          constexpr uint32_t kRem = (kNV - 32u * rnd < 32u) ? (kNV - 32u * rnd) : 32u;
          constexpr uint32_t kChunk = next_pow2_u32(kRem);
          float prods[kChunk];
#pragma unroll
          for (uint32_t jj = 0u; jj < kChunk; ++jj) prods[jj] = 0.0f;
          static_for<0u, kQ>([&](auto s_c) {
            constexpr uint32_t s = decltype(s_c)::value;
            static_for<s, kQ>([&](auto t_c) {
              constexpr uint32_t t = decltype(t_c)::value;
              if constexpr (t > s) {
                constexpr uint32_t a_i = a_pair_idx(t, s);
                if constexpr (a_i >= 32u * rnd && a_i < 32u * rnd + kChunk) {
                  prods[a_i - 32u * rnd] = wv[s] * (ev[t] * kv[t]);
                }
              }
              constexpr uint32_t b_i = b_pair_idx(kQ, t, s);
              if constexpr (b_i >= 32u * rnd && b_i < 32u * rnd + kChunk) {
                prods[b_i - 32u * rnd] = wv[s] * (ev[t] * qv[t]);
              }
            });
          });
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            constexpr uint32_t nk_i = kNC + t;
            constexpr uint32_t nq_i = kNC + kQ + t;
            if constexpr (nk_i >= 32u * rnd && nk_i < 32u * rnd + kChunk) {
              prods[nk_i - 32u * rnd] = kv[t] * kv[t];
            }
            if constexpr (nq_i >= 32u * rnd && nq_i < 32u * rnd + kChunk) {
              prods[nq_i - 32u * rnd] = qv[t] * qv[t];
            }
          });
          float tot;
          uint32_t sel;
          warp_scatter_reduce<kChunk>(prods, lane, tot, sel);
          if ((lane & (32u / kChunk - 1u)) == 0u) {
            const uint32_t dst_idx = 32u * rnd + sel;
            if (dst_idx < kNV) {
              smem.partial[warp][dst_idx] = tot;
            }
          }
        });

        // Dedicated race-free ok_sums[kQ][4] (96 B)!
        if constexpr (kDeferred) {
          if (do_fold) {
            constexpr uint32_t kP2Q = S::kP2Q;
            float ok_sq[kP2Q];
#pragma unroll
            for (uint32_t t = 0u; t < kP2Q; ++t) {
              if (t < n_pend) {
                const float ok = __bfloat162float(smem.act.kg_old_s[t][c]);
                ok_sq[t] = ok * ok;
              } else {
                ok_sq[t] = 0.0f;
              }
            }
            float ok_tot;
            uint32_t ok_sel;
            warp_scatter_reduce<kP2Q>(ok_sq, lane, ok_tot, ok_sel);
            if ((lane & (32u / kP2Q - 1u)) == 0u && ok_sel < kQ) {
              smem.ok_sums[ok_sel][warp] = ok_tot;
            }
          }
        }

        // Pack TMA-staged o_gate from SMEM into <= 4 regs RIGHT BEFORE Barrier #1 (after qv/kv/ev/wv die -> ZERO peak reg pressure!)
        [[maybe_unused]] uint32_t og_pk[kFuseOnorm ? ((kQ + 1u) / 2u) : 1u];
        if constexpr (kFuseOnorm) {
          static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
            constexpr uint32_t qi = decltype(q_c)::value;
            const __nv_bfloat16 lo = smem.act.og_s[2u * qi][c];
            const __nv_bfloat16 hi =
                (2u * qi + 1u < kQ) ? smem.act.og_s[2u * qi + 1u][c] : __float2bfloat16_rn(0.0f);
            const __nv_bfloat162 v2 = __halves2bfloat162(lo, hi);
            og_pk[qi] = *reinterpret_cast<const uint32_t*>(&v2);
          });
        }

        fence_proxy_async_shared();
        tc_fence_before();
        bar_sync(1u, kConsumers);  // Barrier #1

        // 3b. Deferred in-place SWIZZLE_128B fold of a_tile via 2x(M=128, N=64, K=16) tcgen05 UMMAs!
        //     - act (qkv_s, g_s, og_s, u_old_s, kg_old_s) is strictly disjoint from fold (a_fold, b_fold_half):
        //       single barrier before fold_done[0], and act_empty fires BEFORE fold!
        if constexpr (kDeferred) {
          if (do_fold) {
            float u_reg[kQ];
            float kp_reg[kQ];
            float fd = 1.0f;
            static_for<0u, kQ>([&](auto r_c) {
              constexpr uint32_t r_idx = decltype(r_c)::value;
              constexpr uint32_t t = kQ - 1u - r_idx;
              if (t < n_pend) {
                const float ok_sq = quad_sum_f32(smem.ok_sums[t]);
                const float ok = __bfloat162float(smem.act.kg_old_s[t][c]);
                const float og = __bfloat162float(smem.act.kg_old_s[t][kHeadDim + c]);
                const float od = fast_exp(p.lower_bound * fast_sigmoid(a_exp * (og + bias)));
                u_reg[t] = smem.act.u_old_s[t][c];
                kp_reg[t] = (ok * fast_rsqrt(ok_sq + kL2NormEps)) * fd;
                fd *= od;
              } else {
                u_reg[t] = 0.0f;
                kp_reg[t] = 0.0f;
              }
            });

            const __nv_bfloat16 z_bf = __float2bfloat16_rn(0.0f);
            __nv_bfloat16 uh[5], ul[5], kh[5], kl[5];
            static_for<0u, 5u>([&](auto i_c) {
              constexpr uint32_t i = decltype(i_c)::value;
              if constexpr (i < kQ) {
                bf16_split(u_reg[i], uh[i], ul[i]);
                bf16_split(kp_reg[i], kh[i], kl[i]);
              } else {
                uh[i] = z_bf;
                ul[i] = z_bf;
                kh[i] = z_bf;
                kl[i] = z_bf;
              }
            });
            auto pack8 = [](__nv_bfloat16 a0, __nv_bfloat16 a1, __nv_bfloat16 a2, __nv_bfloat16 a3,
                            __nv_bfloat16 b0, __nv_bfloat16 b1, __nv_bfloat16 b2, __nv_bfloat16 b3) -> uint4 {
              const __nv_bfloat162 v0 = __halves2bfloat162(a0, a1);
              const __nv_bfloat162 v1 = __halves2bfloat162(a2, a3);
              const __nv_bfloat162 v2 = __halves2bfloat162(b0, b1);
              const __nv_bfloat162 v3 = __halves2bfloat162(b2, b3);
              return make_uint4(
                  *reinterpret_cast<const uint32_t*>(&v0),
                  *reinterpret_cast<const uint32_t*>(&v1),
                  *reinterpret_cast<const uint32_t*>(&v2),
                  *reinterpret_cast<const uint32_t*>(&v3));
            };
            *reinterpret_cast<uint4*>(&smem.fold.a_fold[0][c][0]) =
                pack8(uh[0], uh[1], uh[2], uh[3], uh[4], ul[0], ul[1], ul[2]);
            *reinterpret_cast<uint4*>(&smem.fold.a_fold[1][c][0]) =
                pack8(ul[3], ul[4], uh[0], uh[1], uh[2], uh[3], uh[4], z_bf);
            const uint4 bf0 = pack8(kh[0], kh[1], kh[2], kh[3], kh[4], kh[0], kh[1], kh[2]);
            const uint4 bf1 = pack8(kh[3], kh[4], kl[0], kl[1], kl[2], kl[3], kl[4], z_bf);
            if constexpr (S::kHalfBFold) {
              if (c < 64u) {
                *reinterpret_cast<uint4*>(&smem.fold.b_fold[0][c][0]) = bf0;
                *reinterpret_cast<uint4*>(&smem.fold.b_fold[1][c][0]) = bf1;
              }
            } else {
              *reinterpret_cast<uint4*>(&smem.fold.b_fold[0][c][0]) = bf0;
              *reinterpret_cast<uint4*>(&smem.fold.b_fold[1][c][0]) = bf1;
            }
            smem.scratch.fold_v.dn_s[c] = fd;

            [[maybe_unused]] float u_rem[S::kRemTerms];
            if constexpr (kQ > 5u) {
              if (n_pend > 5u) {
                static_for<5u, kQ>([&](auto rt_c) {
                  constexpr uint32_t rt = decltype(rt_c)::value;
                  u_rem[rt - 5u] = u_reg[rt];
                  smem.scratch.fold_v.kp_rem[rt - 5u][c] = kp_reg[rt];
                });
              }
            }

            fence_proxy_async_shared();
            tc_fence_before();
            bar_sync(1u, kConsumers);

            constexpr uint32_t kBFoldPlaneBytes = S::kBFoldRows * 16u;
            if (warp == 0u && elect_one()) {
              mbar_arrive(&smem.act_empty);  // Producer stores conv_s & loads next act+def+conv_s under fold!
              tc_fence_after();
              const uint64_t a0 = make_nosw_desc(to_shared(&smem.fold.a_fold[0][0][0]), 2048u, 128u);
              const uint64_t b0 = make_nosw_desc(to_shared(&smem.fold.b_fold[0][0][0]), kBFoldPlaneBytes, 128u);
              tc_umma_f16_n64(tmem + 0u, a0, b0, 0u);
              tc_commit(&smem.def_mbar[2]);
            }

            uint8_t* const a_row_base = reinterpret_cast<uint8_t*>(smem.a_tile) + c * 128u;
            const uint32_t c_sw = c & 7u;
            const uint32_t tmem_row = tmem + ((warp * 32u) << 16);

            auto apply_fold_half64 = [&](uint32_t half) {
              uint8_t* const half_row_base = a_row_base + half * 16384u;
              const uint32_t half_col_base = half * 64u;
              uint4* ptr0 = reinterpret_cast<uint4*>(half_row_base + (0u ^ c_sw) * 16u);
              uint4* ptr1 = reinterpret_cast<uint4*>(half_row_base + (1u ^ c_sw) * 16u);
              uint4 raw0 = *ptr0;
              uint4 raw1 = *ptr1;
              float delta[16];
              tc_ld_32x32b_x16_nowait(tmem_row, delta);
#pragma unroll 1
              for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t col_base = half_col_base + q * 16u;
                const float4 d0 = load_smem_f32x4(&smem.scratch.fold_v.dn_s[col_base + 0u]);
                const float4 d1 = load_smem_f32x4(&smem.scratch.fold_v.dn_s[col_base + 4u]);
                const float4 d2 = load_smem_f32x4(&smem.scratch.fold_v.dn_s[col_base + 8u]);
                const float4 d3 = load_smem_f32x4(&smem.scratch.fold_v.dn_s[col_base + 12u]);
                uint4* nptr0 = nullptr;
                uint4* nptr1 = nullptr;
                uint4 nraw0, nraw1;
                if (q < 3u) {
                  const uint32_t nk = 2u * (q + 1u);
                  nptr0 = reinterpret_cast<uint4*>(half_row_base + (nk ^ c_sw) * 16u);
                  nptr1 = reinterpret_cast<uint4*>(half_row_base + ((nk + 1u) ^ c_sw) * 16u);
                  nraw0 = *nptr0;
                  nraw1 = *nptr1;
                }
                tc_wait_ld();
                if constexpr (kQ > 5u) {
                  if (n_pend > 5u) {
                    static_for<5u, kQ>([&](auto rt_c) {
                      constexpr uint32_t rt = decltype(rt_c)::value;
                      if (rt < n_pend) {
                        const float ur = u_rem[rt - 5u];
                        const float4 k0 = load_smem_f32x4(&smem.scratch.fold_v.kp_rem[rt - 5u][col_base + 0u]);
                        const float4 k1 = load_smem_f32x4(&smem.scratch.fold_v.kp_rem[rt - 5u][col_base + 4u]);
                        const float4 k2 = load_smem_f32x4(&smem.scratch.fold_v.kp_rem[rt - 5u][col_base + 8u]);
                        const float4 k3 = load_smem_f32x4(&smem.scratch.fold_v.kp_rem[rt - 5u][col_base + 12u]);
                        fma2_rn(ur, ur, k0.x, k0.y, delta[0], delta[1]);
                        fma2_rn(ur, ur, k0.z, k0.w, delta[2], delta[3]);
                        fma2_rn(ur, ur, k1.x, k1.y, delta[4], delta[5]);
                        fma2_rn(ur, ur, k1.z, k1.w, delta[6], delta[7]);
                        fma2_rn(ur, ur, k2.x, k2.y, delta[8], delta[9]);
                        fma2_rn(ur, ur, k2.z, k2.w, delta[10], delta[11]);
                        fma2_rn(ur, ur, k3.x, k3.y, delta[12], delta[13]);
                        fma2_rn(ur, ur, k3.z, k3.w, delta[14], delta[15]);
                      }
                    });
                  }
                }
                float s0, s1;
                uint4 p0, p1;
                unpack_bf16x2_to_f32(raw0.x, s0, s1);
                fma2_rn(s0, s1, d0.x, d0.y, delta[0], delta[1]);
                p0.x = pack_f32x2_to_bf16x2(delta[0], delta[1]);
                unpack_bf16x2_to_f32(raw0.y, s0, s1);
                fma2_rn(s0, s1, d0.z, d0.w, delta[2], delta[3]);
                p0.y = pack_f32x2_to_bf16x2(delta[2], delta[3]);
                unpack_bf16x2_to_f32(raw0.z, s0, s1);
                fma2_rn(s0, s1, d1.x, d1.y, delta[4], delta[5]);
                p0.z = pack_f32x2_to_bf16x2(delta[4], delta[5]);
                unpack_bf16x2_to_f32(raw0.w, s0, s1);
                fma2_rn(s0, s1, d1.z, d1.w, delta[6], delta[7]);
                p0.w = pack_f32x2_to_bf16x2(delta[6], delta[7]);
                *ptr0 = p0;
                unpack_bf16x2_to_f32(raw1.x, s0, s1);
                fma2_rn(s0, s1, d2.x, d2.y, delta[8], delta[9]);
                p1.x = pack_f32x2_to_bf16x2(delta[8], delta[9]);
                unpack_bf16x2_to_f32(raw1.y, s0, s1);
                fma2_rn(s0, s1, d2.z, d2.w, delta[10], delta[11]);
                p1.y = pack_f32x2_to_bf16x2(delta[10], delta[11]);
                unpack_bf16x2_to_f32(raw1.z, s0, s1);
                fma2_rn(s0, s1, d3.x, d3.y, delta[12], delta[13]);
                p1.z = pack_f32x2_to_bf16x2(delta[12], delta[13]);
                unpack_bf16x2_to_f32(raw1.w, s0, s1);
                fma2_rn(s0, s1, d3.z, d3.w, delta[14], delta[15]);
                p1.w = pack_f32x2_to_bf16x2(delta[14], delta[15]);
                *ptr1 = p1;
                if (q < 3u) {
                  tc_ld_32x32b_x16_nowait(tmem_row + (q + 1u) * 16u, delta);
                  ptr0 = nptr0;
                  ptr1 = nptr1;
                  raw0 = nraw0;
                  raw1 = nraw1;
                }
              }
            };

            mbar_wait_cta(&smem.state_full, state_phase);
#pragma unroll 1
            for (uint32_t half = 0u; half < 2u; ++half) {
              if (half == 0u) {
                mbar_wait_cta(&smem.def_mbar[2], fold_phase);
                if constexpr (S::kHalfBFold) {
                  // Half-0 UMMA finished reading b_fold: warps 2..3 immediately stage Half-1 b_fold!
                  if (c >= 64u) {
                    *reinterpret_cast<uint4*>(&smem.fold.b_fold[0][c - 64u][0]) = bf0;
                    *reinterpret_cast<uint4*>(&smem.fold.b_fold[1][c - 64u][0]) = bf1;
                  }
                }
              } else {
                mbar_wait_cta(&smem.def_mbar[3], fold_phase);
                fold_phase ^= 1u;
              }
              tc_fence_after();
              __syncwarp();
              apply_fold_half64(half);
              fence_proxy_async_shared();
              tc_fence_before();
              bar_sync(1u, kConsumers);
              if (half == 0u && warp == 0u && elect_one()) {
                mbar_arrive(&smem.def_mbar[1]);  // Producer immediately fires Half-0 TMA 4D store!
                tc_fence_after();
                const uint64_t a0 = make_nosw_desc(to_shared(&smem.fold.a_fold[0][0][0]), 2048u, 128u);
                const uint32_t b1_addr = S::kHalfBFold
                    ? to_shared(&smem.fold.b_fold[0][0][0])
                    : to_shared(&smem.fold.b_fold[0][64][0]);
                const uint64_t b1 = make_nosw_desc(b1_addr, kBFoldPlaneBytes, 128u);
                tc_umma_f16_n64(tmem + 0u, a0, b1, 0u);
                tc_commit(&smem.def_mbar[3]);
              }
            }
          }
        }

        if (warp == 0u && elect_one()) {
          if (do_fold) {
            mbar_arrive(&smem.def_mbar[0]);  // Producer fires Half-1 TMA 4D store (Compute NEVER waits!)
          } else {
            mbar_arrive(&smem.act_empty);  // Producer bulk-stores conv_s & loads next act under UMMA!
            mbar_wait_cta(&smem.state_full, state_phase);
          }
          tc_fence_after();
          const uint32_t a_base = to_shared(smem.a_tile);
          const uint32_t hi_base = to_shared(smem.b_hi);
          const uint32_t lo_base = to_shared(smem.b_lo);
#pragma unroll
          for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint64_t a_desc = make_sw128_desc(a_base + (kt >> 2) * 16384u + (kt & 3u) * 32u);
            const uint64_t b_hi_d = make_nosw_desc(hi_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
            const uint64_t b_lo_d = make_nosw_desc(lo_base + kt * (2u * kBKGroupBytes), kBKGroupBytes, 128u);
            tc_umma_f16(tmem, a_desc, b_hi_d, (kt == 0u) ? 0u : 1u);
            tc_umma_f16(tmem, a_desc, b_lo_d, 1u);
          }
          tc_commit(&smem.mma_done);
        }
        state_phase ^= 1u;

        // 4. Overlapped underneath UMMA: Warps 1..3 normalize couplings, inv_k/inv_q & betas!
        if (tid >= 32u && tid < 32u + kNVNew) {
          const uint32_t idx = tid - 32u;
          const float tot = (smem.partial[0][idx] + smem.partial[1][idx]) +
                            (smem.partial[2][idx] + smem.partial[3][idx]);
          if (idx < kNC) {
            const uint32_t meta_w = smem.pair_meta[idx];
            const uint32_t na = (meta_w >> 8) & 0xFFu;
            const uint32_t nb = (meta_w >> 16) & 0xFFu;
            const float sa = (smem.partial[0][na] + smem.partial[1][na]) +
                             (smem.partial[2][na] + smem.partial[3][na]);
            const float sb = (smem.partial[0][nb] + smem.partial[1][nb]) +
                             (smem.partial[2][nb] + smem.partial[3][nb]);
            float sc = fast_rsqrt(sa + kL2NormEps) * fast_rsqrt(sb + kL2NormEps);
            if ((meta_w & 1u) != 0u) sc *= p.scale;
            smem.scratch.epi_v.pair_sums[idx] = tot * sc;
          } else {
            const uint32_t idx_n = idx - kNC;
            const float inv = fast_rsqrt(tot + kL2NormEps);
            if (idx_n < kQ) {
              smem.scratch.epi_v.inv_k[idx_n] = inv;
            } else {
              smem.scratch.epi_v.inv_q[idx_n - kQ] = inv * p.scale;
            }
          }
        } else if (tid >= kBetaTid) {
          const uint32_t bt = tid - kBetaTid;
          smem.scratch.epi_v.betas[bt] = (bt < qlen) ? fast_sigmoid(beta_raw) : 0.0f;
        }
        bar_sync(1u, kConsumers);  // Barrier #2

        // 5. Wait UMMA -> load TMEM row -> triangular solve -> [optional fused sigmoid-gated RMSNorm] -> store!
        mbar_wait_cta(&smem.mma_done, mma_phase);
        mma_phase ^= 1u;
        tc_fence_after();
        __syncwarp();
        float proj[kProbes];
        tc_ld_32x32b_x16(tmem + ((warp * 32u) << 16), proj);

        float u_new[kQ];
        u_new[0] = 0.0f;
        float o_val[kQ];
        float* corr_p =
            p.correction_cache + int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head + tid;
        if constexpr (kQ <= 6u) {
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            float acc = proj[t] * smem.scratch.epi_v.inv_k[t];
            if constexpr (t > 0u) {
              static_for<0u, t>([&](auto s_c) {
                constexpr uint32_t s = decltype(s_c)::value;
                acc = fmaf(smem.scratch.epi_v.pair_sums[a_pair_idx(t, s)], u_new[s], acc);
              });
            }
            u_new[t] = (vv[t] - acc) * smem.scratch.epi_v.betas[t];
            if (t < qlen && rec >= 0) {
              st_global_na_f32(corr_p, u_new[t]);
            }
            corr_p += p.corr_stride_pos;
          });
          static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
            constexpr uint32_t qi = decltype(q_c)::value;
            constexpr uint32_t t0 = 2u * qi;
            constexpr uint32_t t1 = 2u * qi + 1u;
            if constexpr (t1 < kQ) {
              float o0, o1;
              mul2_rn(
                  proj[kQ + t0], proj[kQ + t1],
                  smem.scratch.epi_v.inv_q[t0], smem.scratch.epi_v.inv_q[t1],
                  o0, o1);
              static_for<0u, t0 + 1u>([&](auto s_c) {
                constexpr uint32_t s = decltype(s_c)::value;
                fma2_rn(
                    smem.scratch.epi_v.pair_sums[b_pair_idx(kQ, t0, s)],
                    smem.scratch.epi_v.pair_sums[b_pair_idx(kQ, t1, s)],
                    u_new[s], u_new[s], o0, o1);
              });
              o_val[t0] = o0;
              o_val[t1] = fmaf(smem.scratch.epi_v.pair_sums[b_pair_idx(kQ, t1, t1)], u_new[t1], o1);
            } else {
              float o0 = proj[kQ + t0] * smem.scratch.epi_v.inv_q[t0];
              static_for<0u, t0 + 1u>([&](auto s_c) {
                constexpr uint32_t s = decltype(s_c)::value;
                o0 = fmaf(smem.scratch.epi_v.pair_sums[b_pair_idx(kQ, t0, s)], u_new[s], o0);
              });
              o_val[t0] = o0;
            }
          });
        } else {
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            float acc = proj[t] * smem.scratch.epi_v.inv_k[t];
            if constexpr (t > 0u) {
              static_for<0u, t>([&](auto s_c) {
                constexpr uint32_t s = decltype(s_c)::value;
                acc = fmaf(smem.scratch.epi_v.pair_sums[a_pair_idx(t, s)], u_new[s], acc);
              });
            }
            u_new[t] = (vv[t] - acc) * smem.scratch.epi_v.betas[t];
            if (t < qlen && rec >= 0) {
              st_global_na_f32(corr_p, u_new[t]);
            }
            corr_p += p.corr_stride_pos;
            float o = proj[kQ + t] * smem.scratch.epi_v.inv_q[t];
            static_for<0u, t + 1u>([&](auto s_c) {
              constexpr uint32_t s = decltype(s_c)::value;
              o = fmaf(smem.scratch.epi_v.pair_sums[b_pair_idx(kQ, t, s)], u_new[s], o);
            });
            o_val[t] = o;
          });
        }

        if constexpr (!kFuseOnorm) {
#if LAOYAO_KDA_OUT_MXFP8
          quant_store_kq_mxfp8<kQ, kIndexed>(
              p, o_val, qlen, bos, head, tid, warp, lane, smem.meta[mi].rows);
#else
          __nv_bfloat16* const out_col_base = p.out + head * kHeadDim + tid;
          [[maybe_unused]] __nv_bfloat16* out_p = out_col_base + int64_t(bos) * p.out_row_stride;
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            if (t < qlen) {
              if constexpr (!kIndexed) {
                st_global_na_bf16(out_p, __float2bfloat16_rn(o_val[t]));
              } else {
                const int64_t o_row = static_cast<int64_t>(smem.meta[mi].rows[t]);
                st_global_na_bf16(out_col_base + o_row * p.out_row_stride, __float2bfloat16_rn(o_val[t]));
              }
            }
            if constexpr (!kIndexed) {
              out_p += p.out_row_stride;
            }
          });
#endif
        } else {
          // Single warp scatter-reduce for all kQ RMSNorm squared norms (double-buffered across items)!
          constexpr uint32_t kP2Q = S::kP2Q;
          const uint32_t os_buf = j & 1u;
          if constexpr (kQ == 6u) {
            float v0, v1, v2, v3, v4, v5;
            mul2_rn(o_val[0], o_val[1], o_val[0], o_val[1], v0, v1);
            mul2_rn(o_val[2], o_val[3], o_val[2], o_val[3], v2, v3);
            mul2_rn(o_val[4], o_val[5], o_val[4], o_val[5], v4, v5);
            const bool hi16 = (lane & 16u) != 0u;
            const bool hi8 = (lane & 8u) != 0u;
            const bool hi4 = (lane & 4u) != 0u;
            const float a0 = (hi16 ? v3 : v0) + shfl_xor_f32(hi16 ? v0 : v3, 16u);
            const float a1 = (hi16 ? v4 : v1) + shfl_xor_f32(hi16 ? v1 : v4, 16u);
            const float a2 = (hi16 ? v5 : v2) + shfl_xor_f32(hi16 ? v2 : v5, 16u);
            const float b0 = (hi8 ? a2 : a0) + shfl_xor_f32(hi8 ? a0 : a2, 8u);
            const float b1 = a1 + shfl_xor_f32(a1, 8u);
            float c0 = ((!hi8 && hi4) ? b1 : b0) + shfl_xor_f32((!hi8 && !hi4) ? b1 : b0, 4u);
            c0 += shfl_xor_f32(c0, 2u);
            c0 += shfl_xor_f32(c0, 1u);
            const uint32_t g4 = (lane >> 2) & 3u;
            if ((lane & 3u) == 0u && g4 < 3u) {
              smem.scratch.epi_v.out_sums[os_buf][(hi16 ? 3u : 0u) + g4][warp] = c0;
            }
          } else {
            float o_sq[kP2Q];
            if constexpr (kP2Q == 1u) {
              o_sq[0] = o_val[0] * o_val[0];
            } else {
#pragma unroll
              for (uint32_t qi = 0u; qi < kP2Q / 2u; ++qi) {
                const uint32_t t0 = 2u * qi;
                const uint32_t t1 = 2u * qi + 1u;
                const float v0 = (t0 < kQ) ? o_val[t0] : 0.0f;
                const float v1 = (t1 < kQ) ? o_val[t1] : 0.0f;
                mul2_rn(v0, v1, v0, v1, o_sq[t0], o_sq[t1]);
              }
            }
            float sq_tot;
            uint32_t sq_sel;
            warp_scatter_reduce<kP2Q>(o_sq, lane, sq_tot, sq_sel);
            if ((lane & (32u / kP2Q - 1u)) == 0u && sq_sel < kQ) {
              smem.scratch.epi_v.out_sums[os_buf][sq_sel][warp] = sq_tot;
            }
          }
          bar_sync(1u, kConsumers);  // Barrier #3 (final barrier; Producer unblocked!)
          // Compute all kQ rstd values ONCE in lanes [0..kQ-1] (1 MUFU.RSQ/warp instead of kQ!) and broadcast!
          float rstd_lane = 0.0f;
          if (lane < kQ) {
            const float sumsq = quad_sum_f32(smem.scratch.epi_v.out_sums[os_buf][lane]);
            rstd_lane = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
          }
#if LAOYAO_KDA_OUT_MXFP8
          float y_val[kQ];
          static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
            constexpr uint32_t qi = decltype(q_c)::value;
            constexpr uint32_t t0 = 2u * qi;
            constexpr uint32_t t1 = 2u * qi + 1u;
            float og0, og1;
            unpack_bf16x2_to_f32(og_pk[qi], og0, og1);
            const float r0 = __shfl_sync(0xFFFFFFFFu, rstd_lane, t0);
            const float r1 = (t1 < kQ) ? __shfl_sync(0xFFFFFFFFu, rstd_lane, t1) : 0.0f;
            float h0, h1, hr0, hr1;
            mul2_rn(og0, og1, 0.5f, 0.5f, h0, h1);
            mul2_rn(r0, r1, half_nw, half_nw, hr0, hr1);
            float s0 = hr0, s1 = hr1;
            const float th0 = fast_tanh(h0);
            const float th1 = (t1 < kQ) ? fast_tanh(h1) : 0.0f;
            fma2_rn(hr0, hr1, th0, th1, s0, s1);
            float ov1 = 0.0f;
            if constexpr (t1 < kQ) ov1 = o_val[t1];
            float y0, y1;
            mul2_rn(o_val[t0], ov1, s0, s1, y0, y1);
            y_val[t0] = y0;
            if constexpr (t1 < kQ) {
              y_val[t1] = y1;
            }
          });
          quant_store_kq_mxfp8<kQ, kIndexed>(
              p, y_val, qlen, bos, head, tid, warp, lane, smem.meta[mi].rows);
#else
          __nv_bfloat16* const out_col_base = p.out + head * kHeadDim + tid;
          [[maybe_unused]] __nv_bfloat16* out_p = out_col_base + int64_t(bos) * p.out_row_stride;
          static_for<0u, (kQ + 1u) / 2u>([&](auto q_c) {
            constexpr uint32_t qi = decltype(q_c)::value;
            constexpr uint32_t t0 = 2u * qi;
            constexpr uint32_t t1 = 2u * qi + 1u;
            float og0, og1;
            unpack_bf16x2_to_f32(og_pk[qi], og0, og1);
            const float r0 = __shfl_sync(0xFFFFFFFFu, rstd_lane, t0);
            const float r1 = (t1 < kQ) ? __shfl_sync(0xFFFFFFFFu, rstd_lane, t1) : 0.0f;
            float h0, h1, hr0, hr1;
            mul2_rn(og0, og1, 0.5f, 0.5f, h0, h1);
            mul2_rn(r0, r1, half_nw, half_nw, hr0, hr1);
            float s0 = hr0, s1 = hr1;
            const float th0 = fast_tanh(h0);
            const float th1 = (t1 < kQ) ? fast_tanh(h1) : 0.0f;
            fma2_rn(hr0, hr1, th0, th1, s0, s1);
            float ov1 = 0.0f;
            if constexpr (t1 < kQ) ov1 = o_val[t1];
            float y0, y1;
            mul2_rn(o_val[t0], ov1, s0, s1, y0, y1);
            if constexpr (!kIndexed) {
              if (t0 < qlen) {
                st_global_na_bf16(out_p, __float2bfloat16_rn(y0));
              }
              if constexpr (t1 < kQ) {
                if (t1 < qlen) {
                  st_global_na_bf16(out_p + p.out_row_stride, __float2bfloat16_rn(y1));
                }
              }
              out_p += 2 * p.out_row_stride;
            } else {
              if (t0 < qlen) {
                const int64_t o_row0 = static_cast<int64_t>(smem.meta[mi].rows[t0]);
                st_global_na_bf16(out_col_base + o_row0 * p.out_row_stride, __float2bfloat16_rn(y0));
              }
              if constexpr (t1 < kQ) {
                if (t1 < qlen) {
                  const int64_t o_row1 = static_cast<int64_t>(smem.meta[mi].rows[t1]);
                  st_global_na_bf16(out_col_base + o_row1 * p.out_row_stride, __float2bfloat16_rn(y1));
                }
              }
            }
          });
#endif
        }
      } else {
        const int32_t m_slot = smem.meta[mi].slot;
        const uint32_t m_qlen = smem.meta[mi].qlen;
        if (m_slot <= 0 && m_qlen > 0u) {
          const uint32_t m_head = smem.meta[mi].head;
#if LAOYAO_KDA_OUT_MXFP8
          const int32_t m_bos = smem.meta[mi].bos;
#pragma unroll 1
          for (uint32_t t = 0u; t < m_qlen; ++t) {
            const int64_t z_row = kIndexed ? static_cast<int64_t>(smem.meta[mi].rows[t]) : (int64_t(m_bos) + int64_t(t));
            zero_d128_head_mxfp8(p, z_row, m_head, tid);
          }
#else
          const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
          if constexpr (!kIndexed) {
            __nv_bfloat16* out_p =
                p.out + int64_t(smem.meta[mi].bos) * p.out_row_stride + m_head * kHeadDim + tid;
#pragma unroll 1
            for (uint32_t t = 0u; t < m_qlen; ++t) {
              *out_p = z;
              out_p += p.out_row_stride;
            }
          } else {
#pragma unroll 1
            for (uint32_t t = 0u; t < m_qlen; ++t) {
              const int64_t z_row = static_cast<int64_t>(smem.meta[mi].rows[t]);
              p.out[z_row * p.out_row_stride + m_head * kHeadDim + tid] = z;
            }
          }
#endif
        }
        bar_sync(1u, kConsumers);
        if (warp == 0u && elect_one()) {
          mbar_arrive(&smem.act_empty);
        }
      }
    }
    if constexpr (kIndexed) {
      const int32_t real_tokens = real_tokens_pre;
      const int32_t pad_tokens = static_cast<int32_t>(p.token_indx_len) - real_tokens;
      if (pad_tokens > 0) {
        const uint32_t pad_items = static_cast<uint32_t>(pad_tokens) * p.H;
#if !LAOYAO_KDA_OUT_MXFP8
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#endif
        for (uint32_t pi = blockIdx.x; pi < pad_items; pi += gridDim.x) {
          const uint32_t p_tok = pi / p.H;
          const uint32_t p_head = pi - p_tok * p.H;
          const int64_t p_row = map_tok_row<true>(p, real_tokens + static_cast<int32_t>(p_tok));
#if LAOYAO_KDA_OUT_MXFP8
          zero_d128_head_mxfp8(p, p_row, p_head, tid);
#else
          p.out[p_row * p.out_row_stride + p_head * kHeadDim + tid] = z;
#endif
        }
      }
    }
#if LAOYAO_KDA_OUT_MXFP8
    zero_swizzled_pad_grid(p, tid);
#endif
    if constexpr (kDeferred) {
      if (warp == 0u && elect_one()) {
        bulk_store_wait_all();
      }
    }
    tc_fence_before();
  }

  __syncthreads();
  if (warp == 0u) {
    tc_fence_after();
    __syncwarp();
    if constexpr (kFuseFb) {
      tmem_dealloc_128(tmem);
    } else if constexpr (kDeferred) {
      tmem_dealloc_64(tmem);
    } else {
      tmem_dealloc_32(tmem);
    }
    if (elect_one()) {
      pdl_trigger_secondary();
    }
  }
#else
  (void)tmap_state;
  (void)p;
  __trap();
#endif
}

#else  // !LAOYAO_KDA_STATE_BF16 (FP32 ssm_state)

// ---------------------------------------------------------------------------
// Variant 2A: FP32 ssm_state — Cluster-Split Kernel (kSplit in {1, 2, 4, 8})
// ---------------------------------------------------------------------------

template <uint32_t kQ, uint32_t kSplit, bool kDeferred>
struct alignas(128) Fp32SplitSmem {
  static constexpr uint32_t kRC = kHeadDim / kSplit;
  static constexpr uint32_t kNP = kQ * kQ;
  static constexpr uint32_t kP2 = next_pow2_u32(kNP);

  alignas(128) float staged[kRC][kHeadDim];
  alignas(16) float xvec[2u * kQ][kHeadDim];
  alignas(16) float decays[kQ][kHeadDim];
  alignas(16) __nv_bfloat16 fa_s[kQ][kHeadDim];
  alignas(16) __nv_bfloat16 raw_gates[kQ][kHeadDim];
  alignas(16) float shared_v[kQ][kHeadDim];
  float shared_o[kQ][kRC];
  float dots[kRC][2u * kQ + 1u];
  float pairs[kP2][4];
  float pair_sums[kP2];
  float sums[kQ][3][4];
  float shared_beta[8];
  float out_sums[kQ][4];
  float received[kSplit][kQ];
  alignas(8) uint64_t state_full;
  alignas(8) uint64_t exchange;
#if LAOYAO_KDA_OUT_MXFP8
  alignas(16) float local_amax_s[kSplit == 8u ? kQ : 1u];
  alignas(16) float peer_amax[kSplit == 8u ? kQ : 1u];
  alignas(8) uint64_t amax_exchange;
#endif
  alignas(16) float kp[kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
  alignas(16) float u_old_s[kDeferred ? kQ : 1u][kDeferred ? kRC : 1u];
  alignas(16) float decay_n[kDeferred ? kHeadDim : 4u];
};

template <uint32_t kQ, uint32_t kSplit, bool kDeferred, bool kIndexed = false>
__global__ void __launch_bounds__(256, (kQ <= 5u) ? 2 : 1) kda_verify_fp32_split_kernel(const VerifyParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = Fp32SplitSmem<kQ, kSplit, kDeferred>;
  extern __shared__ __align__(128) uint8_t smem_split_raw[];
  S& smem = *reinterpret_cast<S*>(smem_split_raw);

  constexpr uint32_t kRC = kHeadDim / kSplit;
  constexpr uint32_t kRPT = (kRC > 64u) ? (kRC / 64u) : 1u;
  constexpr uint32_t kG = kRC / kRPT;
  constexpr uint32_t kLanes = 256u / kG;
  constexpr uint32_t kKch = kHeadDim / (kLanes * 4u);
  constexpr uint32_t kNP = S::kNP;
  constexpr uint32_t kP2 = S::kP2;
  constexpr uint32_t kChunk = (kP2 < 32u) ? kP2 : 32u;
  constexpr uint32_t kRounds = (kP2 + 31u) / 32u;
  constexpr uint32_t kWR = (kRC + 31u) / 32u;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t rank = blockIdx.x;
  const uint32_t head = blockIdx.y;
  const uint32_t req = blockIdx.z;
  const uint32_t row0 = rank * kRC;

  pdl_wait_primary();

  const int32_t slot = p.state_indices[req];
  const int32_t bos = p.query_start_loc[req];
  const int32_t eos = p.query_start_loc[req + 1u];
  const int32_t qlen_raw = eos - bos;
  const uint32_t qlen = (qlen_raw > 0) ? static_cast<uint32_t>(qlen_raw) : 0u;
  if (qlen > p.max_Q) __trap();

  auto zero_trailing_pad_split = [&]() {
    if constexpr (kIndexed) {
      const int32_t real_tokens = p.query_start_loc[p.B];
      const int32_t pad_tokens = static_cast<int32_t>(p.token_indx_len) - real_tokens;
      if (pad_tokens > 0 && tid < kRC) {
#if LAOYAO_KDA_OUT_MXFP8
        for (int32_t p_i = static_cast<int32_t>(req); p_i < pad_tokens; p_i += static_cast<int32_t>(p.B)) {
          const int64_t p_row = map_tok_row<true>(p, real_tokens + p_i);
          if (tid < kRC / 16u) {
            uint8_t* qp = p.out_q + ((p_row * int64_t(p.H) + int64_t(head)) << 7) + row0 + (tid << 4);
            st_global_na_u32x4(qp, 0u, 0u, 0u, 0u);
          }
          if (rank == 0u && tid < 4u) {
            store_d128_group_scale1(p, 0u, static_cast<uint32_t>(p_row), head, tid);
          }
        }
#else
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int32_t p_i = static_cast<int32_t>(req); p_i < pad_tokens; p_i += static_cast<int32_t>(p.B)) {
          const int64_t p_row = map_tok_row<true>(p, real_tokens + p_i);
          p.out[p_row * p.out_row_stride + head * kHeadDim + row0 + tid] = z;
        }
#endif
      }
    }
#if LAOYAO_KDA_OUT_MXFP8
    if (p.swizzled != 0u && (p.T & 127u) != 0u && rank == 0u && req == 0u && tid < 32u) {
      zero_swizzled_pad_head(p.out_sf, head, tid, p.H, p.T >> 7, p.T & 127u);
    }
#endif
  };

  if (slot <= 0 || qlen == 0u) {
    if (slot <= 0 && qlen > 0u && tid < kRC) {
#if LAOYAO_KDA_OUT_MXFP8
      for (uint32_t t = 0u; t < qlen; ++t) {
        const int64_t z_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
        if (tid < kRC / 16u) {
          uint8_t* qp = p.out_q + ((z_row * int64_t(p.H) + int64_t(head)) << 7) + row0 + (tid << 4);
          st_global_na_u32x4(qp, 0u, 0u, 0u, 0u);
        }
        if (rank == 0u && tid < 4u) {
          store_d128_group_scale1(p, 0u, static_cast<uint32_t>(z_row), head, tid);
        }
      }
#else
      const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
      for (uint32_t t = 0u; t < qlen; ++t) {
        const int64_t z_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
        p.out[z_row * p.out_row_stride + head * kHeadDim + row0 + tid] = z;
      }
#endif
    }
    zero_trailing_pad_split();
    pdl_trigger_secondary();
    return;
  }

  float* const state_head_ptr =
      static_cast<float*>(p.ssm_state) + int64_t(slot) * p.ssm_stride_slot + int64_t(head) * p.ssm_stride_head;

  // 1. Initialize barriers and immediately launch hardware bulk copy of kRC FP32 state rows!
  if (warp == 0u && elect_one()) {
    mbar_init(&smem.state_full, 1u);
    if constexpr (kSplit > 1u) {
      mbar_init(&smem.exchange, 1u);
    }
#if LAOYAO_KDA_OUT_MXFP8
    if constexpr (kSplit == 8u) {
      mbar_init(&smem.amax_exchange, 1u);
    }
#endif
    fence_barrier_init();
    if constexpr (kSplit > 1u) {
      mbar_arrive_expect_tx(&smem.exchange, kSplit * kQ * sizeof(float));
    }
#if LAOYAO_KDA_OUT_MXFP8
    if constexpr (kSplit == 8u) {
      mbar_arrive_expect_tx(&smem.amax_exchange, kQ * sizeof(float));
    }
#endif
    constexpr uint32_t kTotalBytes = kRC * kHeadDim * sizeof(float);
    mbar_arrive_expect_tx(&smem.state_full, kTotalBytes);
    if constexpr (kTotalBytes <= 16384u) {
      bulk_load_1d_evict_first(
          &smem.staged[0][0], state_head_ptr + size_t(row0) * kHeadDim, kTotalBytes, &smem.state_full);
    } else {
      constexpr uint32_t kParts = kTotalBytes / 16384u;
      constexpr uint32_t kRowsPerPart = kRC / kParts;
#pragma unroll
      for (uint32_t i = 0u; i < kParts; ++i) {
        bulk_load_1d_evict_first(
            &smem.staged[i * kRowsPerPart][0],
            state_head_ptr + size_t(row0 + i * kRowsPerPart) * kHeadDim,
            16384u,
            &smem.state_full);
      }
    }
  }

  const int32_t rec = p.record_rows[req];
  uint32_t n_pend = 0u;
  if constexpr (kDeferred) {
    if (rec >= 0) {
      int32_t np = p.pending_accepted[rec];
      if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
      if (np > 0) n_pend = static_cast<uint32_t>(np);
    }
  }
  const bool do_fold = kDeferred && (n_pend > 0u);
  const uint32_t first_tap = do_fold ? (n_pend - 1u) : 0u;

  // 2. Load old corrections (into SMEM u_old_s -> frees regs & allows runtime n_pend loop!), conv_state, conv_weight, qkv, old_kg, beta
  const uint32_t base_row = tid / kLanes;
  const uint32_t lane_in = tid % kLanes;
  if constexpr (kDeferred) {
    if (do_fold && tid < kRC) {
      const int64_t corr_base = int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head;
#pragma unroll 1
      for (uint32_t t = 0u; t < n_pend; ++t) {
        smem.u_old_s[t][tid] = p.correction_cache[corr_base + int64_t(t) * p.corr_stride_pos + row0 + tid];
      }
    }
  }

  const uint32_t channel = tid & 127u;
  const uint32_t section = tid >> 7;
  const uint32_t d_proj = p.H * kHeadDim;
  const int64_t conv_slot_off = int64_t(slot) * p.conv_stride_slot;

  float taps[2][3];
  float coeff[2][4];
  float x_in[2][kQ];
#pragma unroll
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (section == 0u || s == 0u) {
      const uint32_t part = 2u * section + s;
      const uint32_t ch = part * d_proj + head * kHeadDim + channel;
      const int64_t ch_off = conv_slot_off + int64_t(ch) * p.conv_stride_dim;
      taps[s][0] = load_conv_elem(p.conv_state, ch_off + int64_t(first_tap) * p.conv_stride_tap, p.conv_is_fp32);
      taps[s][1] = load_conv_elem(p.conv_state, ch_off + int64_t(first_tap + 1u) * p.conv_stride_tap, p.conv_is_fp32);
      taps[s][2] = load_conv_elem(p.conv_state, ch_off + int64_t(first_tap + 2u) * p.conv_stride_tap, p.conv_is_fp32);
      const float4 w4 = reinterpret_cast<const float4*>(p.conv_weight)[ch];
      coeff[s][0] = w4.x;
      coeff[s][1] = w4.y;
      coeff[s][2] = w4.z;
      coeff[s][3] = w4.w;
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        x_in[s][t] = (t < qlen)
            ? __bfloat162float(p.qkv[map_tok_row<kIndexed>(p, bos + int32_t(t)) * p.qkv_row_stride + ch])
            : 0.0f;
      }
    }
  }

  const float a_exp = fast_exp(p.a_log[head]);
  const float dt_c = p.dt_bias[head * kHeadDim + channel];

  float old_keys[kDeferred ? kQ : 1u];
  float old_decays[kDeferred ? kQ : 1u];
  if constexpr (kDeferred) {
    if (section == 1u) {
      const int64_t kg_base = int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head;
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (do_fold && t < n_pend) {
          const int64_t kg_off = kg_base + int64_t(t) * p.kg_stride_pos;
          old_keys[t] = __bfloat162float(p.key_gate_cache[kg_off + channel]);
          const float og = __bfloat162float(p.key_gate_cache[kg_off + kHeadDim + channel]);
          old_decays[t] = kda_gate_decay(og, a_exp, dt_c, p.lower_bound, p.use_lower_bound);
        } else {
          old_keys[t] = 0.0f;
          old_decays[t] = 1.0f;
        }
      }
    }
  }

  if (section == 1u && channel < kQ) {
    smem.shared_beta[channel] = (channel < qlen)
        ? fast_sigmoid(__bfloat162float(
              p.raw_beta[map_tok_row<kIndexed>(p, bos + int32_t(channel)) * p.beta_row_stride + head]))
        : 0.0f;
  }

  // 3. Conv1D + SiLU + Q/K/old-K warp norm sums
  float values_q[kQ];
  float values_k[kQ];
#pragma unroll
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (section == 0u || s == 0u) {
      float win[kQ + 3u];
      win[0] = taps[s][0];
      win[1] = taps[s][1];
      win[2] = taps[s][2];
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) win[3u + t] = x_in[s][t];
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        float y = 0.0f;
        if (t < qlen) {
          float acc = fmaf(win[t], coeff[s][0], 0.0f);
          acc = fmaf(win[t + 1u], coeff[s][1], acc);
          acc = fmaf(win[t + 2u], coeff[s][2], acc);
          acc = fmaf(win[t + 3u], coeff[s][3], acc);
          y = fast_silu(acc);
        }
        if (section == 0u) {
          if (s == 0u) {
            values_q[t] = y;
            const float sq = warp_sum_f32(y * y);
            if (lane == 0u) smem.sums[t][0][warp] = sq;
          } else {
            values_k[t] = y;
            const float sk = warp_sum_f32(y * y);
            if (lane == 0u) smem.sums[t][1][warp] = sk;
          }
        } else {
          smem.shared_v[t][channel] = y;
        }
      }
    }
  }

  if constexpr (kDeferred) {
    if (section == 1u) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        const float ok_sq = (do_fold && t < n_pend) ? warp_sum_f32(old_keys[t] * old_keys[t]) : 0.0f;
        if (lane == 0u) smem.sums[t][2][warp - 4u] = ok_sq;
      }
    }
  }

  // 4. Gate projection (stream f_b_weight per chunk -> frees 32 regs for STACK:0!)
  if (p.fuse_fb != 0u) {
    const uint32_t group = lane >> 2;
    const uint32_t quarter = lane & 3u;
    const uint32_t feat = head * kHeadDim + 16u * warp + group;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p.fa_aligned_8b != 0u) {
#pragma unroll
      for (uint32_t chunk = 0u; chunk < 8u; ++chunk) {
        const uint32_t col = 16u * chunk + 4u * quarter;
        const uint2 wl = load_u32x2_nc(&p.f_b_weight[size_t(feat) * kHeadDim + col]);
        const uint2 wh = load_u32x2_nc(&p.f_b_weight[size_t(feat + 8u) * kHeadDim + col]);
        const uint2 ab = (group < kQ && group < qlen)
            ? load_u32x2_nc(&p.raw_g_or_fa[map_tok_row<kIndexed>(p, bos + int32_t(group)) * p.g_row_stride + col])
            : make_uint2(0u, 0u);
        mma_m16n8k16_bf16(acc, wl.x, wh.x, wl.y, wh.y, ab.x, ab.y);
      }
    } else {
      if (section == 0u) {
        if constexpr (!kIndexed) {
          const __nv_bfloat16* fa_p = p.raw_g_or_fa + int64_t(bos) * p.g_row_stride + channel;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) smem.fa_s[t][channel] = *fa_p;
            fa_p += p.g_row_stride;
          }
        } else {
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (t < qlen) {
              const int64_t row = map_tok_row<true>(p, bos + int32_t(t));
              smem.fa_s[t][channel] = p.raw_g_or_fa[row * p.g_row_stride + channel];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (uint32_t chunk = 0u; chunk < 8u; ++chunk) {
        const uint32_t col = 16u * chunk + 4u * quarter;
        const uint2 wl = load_u32x2_nc(&p.f_b_weight[size_t(feat) * kHeadDim + col]);
        const uint2 wh = load_u32x2_nc(&p.f_b_weight[size_t(feat + 8u) * kHeadDim + col]);
        const uint2 ab = (group < kQ && group < qlen) ? load_smem_u32x2(&smem.fa_s[group][col]) : make_uint2(0u, 0u);
        mma_m16n8k16_bf16(acc, wl.x, wh.x, wl.y, wh.y, ab.x, ab.y);
      }
    }
    const float dt0 = p.dt_bias[head * kHeadDim + 16u * warp + group];
    const float dt1 = p.dt_bias[head * kHeadDim + 16u * warp + group + 8u];
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      const uint32_t t = 2u * quarter + (e & 1u);
      const uint32_t f = 16u * warp + group + 8u * (e >> 1);
      if (t < kQ) {
        if (t < qlen) {
          const __nv_bfloat16 rg_bf = __float2bfloat16_rn(acc[e]);
          smem.raw_gates[t][f] = rg_bf;
          smem.decays[t][f] = kda_gate_decay(
              __bfloat162float(rg_bf), a_exp, (e < 2u) ? dt0 : dt1, p.lower_bound, p.use_lower_bound);
        } else {
          smem.raw_gates[t][f] = __float2bfloat16_rn(0.0f);
          smem.decays[t][f] = 1.0f;
        }
      }
    }
  } else {
    if (section == 0u) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (t < qlen) {
          const __nv_bfloat16 rg_bf =
              p.raw_g_or_fa[map_tok_row<kIndexed>(p, bos + int32_t(t)) * p.g_row_stride + head * kHeadDim + channel];
          smem.raw_gates[t][channel] = rg_bf;
          smem.decays[t][channel] =
              kda_gate_decay(__bfloat162float(rg_bf), a_exp, dt_c, p.lower_bound, p.use_lower_bound);
        } else {
          smem.raw_gates[t][channel] = __float2bfloat16_rn(0.0f);
          smem.decays[t][channel] = 1.0f;
        }
      }
    }
  }
  __syncthreads();

  // 5. Section 0: probes xvec & pairwise couplings; Section 1: deferred replay keys kp & decay_n
  if (section == 0u) {
    float qs[kQ];
    float ks[kQ];
    float ds[kQ];
    float gamma = 1.0f;
#pragma unroll
    for (uint32_t t = 0u; t < kQ; ++t) {
      const float qn = quad_sum_f32(smem.sums[t][0]) + kL2NormEps;
      const float kn = quad_sum_f32(smem.sums[t][1]) + kL2NormEps;
      qs[t] = (values_q[t] * fast_rsqrt(qn)) * p.scale;
      ks[t] = values_k[t] * fast_rsqrt(kn);
      ds[t] = smem.decays[t][channel];
      gamma *= ds[t];
      smem.xvec[t][channel] = gamma * ks[t];
      smem.xvec[kQ + t][channel] = gamma * qs[t];
    }
    static_for<0u, kRounds>([&](auto rnd_c) {
      constexpr uint32_t rnd = decltype(rnd_c)::value;
      float prods[kChunk];
#pragma unroll
      for (uint32_t j = 0u; j < kChunk; ++j) prods[j] = 0.0f;
      static_for<0u, kQ>([&](auto s_c) {
        constexpr uint32_t s = decltype(s_c)::value;
        float p_st = 1.0f;
        static_for<s, kQ>([&](auto t_c) {
          constexpr uint32_t t = decltype(t_c)::value;
          if constexpr (t > s) p_st *= ds[t];
          const float w_s = ks[s] * p_st;
          if constexpr (t > s) {
            constexpr uint32_t a_i = a_pair_idx(t, s);
            if constexpr (a_i >= 32u * rnd && a_i < 32u * rnd + kChunk) {
              prods[a_i - 32u * rnd] = w_s * ks[t];
            }
          }
          constexpr uint32_t b_i = b_pair_idx(kQ, t, s);
          if constexpr (b_i >= 32u * rnd && b_i < 32u * rnd + kChunk) {
            prods[b_i - 32u * rnd] = w_s * qs[t];
          }
        });
      });
      float tot;
      uint32_t sel;
      warp_scatter_reduce<kChunk>(prods, lane, tot, sel);
      if ((lane & (32u / kChunk - 1u)) == 0u) {
        smem.pairs[32u * rnd + sel][warp] = tot;
      }
    });
  } else if constexpr (kDeferred) {
    if (do_fold) {
      float fd = 1.0f;
#pragma unroll
      for (uint32_t r_idx = 0u; r_idx < kQ; ++r_idx) {
        const uint32_t t = kQ - 1u - r_idx;
        float weighted = 0.0f;
        if (t < n_pend) {
          const float ok_sq = quad_sum_f32(smem.sums[t][2]) + kL2NormEps;
          weighted = (old_keys[t] * fast_rsqrt(ok_sq)) * fd;
          fd *= old_decays[t];
        }
        smem.kp[t][channel] = weighted;
      }
      smem.decay_n[channel] = fd;
    }
  }
  __syncthreads();

  auto write_conv_and_kg = [&]() {
    if (rec >= 0) {
      const int64_t kg_base = int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head;
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (t < qlen) {
          const int64_t kg_off = kg_base + int64_t(t) * p.kg_stride_pos;
          if (section == 0u) {
            st_global_na_bf16(&p.key_gate_cache[kg_off + channel], __float2bfloat16_rn(values_k[t]));
          } else {
            st_global_na_bf16(&p.key_gate_cache[kg_off + kHeadDim + channel], smem.raw_gates[t][channel]);
          }
        }
      }
    }
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
      if (section == 0u || s == 0u) {
        const uint32_t ch = (2u * section + s) * d_proj + head * kHeadDim + channel;
        const int64_t ch_off = conv_slot_off + int64_t(ch) * p.conv_stride_dim;
        store_conv_elem(p.conv_state, ch_off + 0 * p.conv_stride_tap, taps[s][1], p.conv_is_fp32);
        store_conv_elem(p.conv_state, ch_off + 1 * p.conv_stride_tap, taps[s][2], p.conv_is_fp32);
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          if (t < qlen) {
            store_conv_elem(p.conv_state, ch_off + int64_t(2u + t) * p.conv_stride_tap, x_in[s][t], p.conv_is_fp32);
          }
        }
      }
    }
  };

  // P0-2: Release-ordered cluster arrive AFTER all taps[s], old_keys[t], and old_decays[t] have been
  // read AND consumed, preventing any WAR data race before rank 0 writes conv_state / key_gate_cache!
  // For kSplit == 1 (no cluster peers), write conv_state & key_gate_cache NOW so taps/x_in/values_k
  // registers die BEFORE the 64KB scan (`dot[2][2*kQ][2]`), guaranteeing STACK:0 LOCAL:0!
  if constexpr (kSplit > 1u) {
    cluster_arrive_release();
  } else {
    write_conv_and_kg();
  }

  if (tid < kNP) {
    smem.pair_sums[tid] = quad_sum_f32(smem.pairs[tid]);
  }

  // 6. Wait for FP32 state bulk load -> single pass replay + 2*kQ dot products (fma.rn.f32x2)
  mbar_wait_cta(&smem.state_full, 0u);

  float dot[kRPT][2u * kQ][2];
#pragma unroll
  for (uint32_t r = 0u; r < kRPT; ++r) {
#pragma unroll
    for (uint32_t j = 0u; j < 2u * kQ; ++j) {
      dot[r][j][0] = 0.0f;
      dot[r][j][1] = 0.0f;
    }
  }

#pragma unroll 1
  for (uint32_t c_idx = 0u; c_idx < kKch; ++c_idx) {
    const uint32_t key = 4u * (lane_in + kLanes * c_idx);
    float rows_now[kRPT][4];
#pragma unroll
    for (uint32_t r = 0u; r < kRPT; ++r) {
      const float4 v4 = load_smem_f32x4(&smem.staged[base_row + kG * r][key]);
      rows_now[r][0] = v4.x;
      rows_now[r][1] = v4.y;
      rows_now[r][2] = v4.z;
      rows_now[r][3] = v4.w;
    }

    if constexpr (kDeferred) {
      if (do_fold) {
        const float4 d4 = load_smem_f32x4(&smem.decay_n[key]);
        float final_r[kRPT][4];
#pragma unroll
        for (uint32_t r = 0u; r < kRPT; ++r) {
          final_r[r][0] = 0.0f;
          final_r[r][1] = 0.0f;
          final_r[r][2] = 0.0f;
          final_r[r][3] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t t = 0u; t < n_pend; ++t) {
          const float4 k4 = load_smem_f32x4(&smem.kp[t][key]);
#pragma unroll
          for (uint32_t r = 0u; r < kRPT; ++r) {
            const float u = smem.u_old_s[t][base_row + kG * r];
            fma2_rn(u, u, k4.x, k4.y, final_r[r][0], final_r[r][1]);
            fma2_rn(u, u, k4.z, k4.w, final_r[r][2], final_r[r][3]);
          }
        }
#pragma unroll
        for (uint32_t r = 0u; r < kRPT; ++r) {
          fma2_rn(rows_now[r][0], rows_now[r][1], d4.x, d4.y, final_r[r][0], final_r[r][1]);
          fma2_rn(rows_now[r][2], rows_now[r][3], d4.z, d4.w, final_r[r][2], final_r[r][3]);
          rows_now[r][0] = final_r[r][0];
          rows_now[r][1] = final_r[r][1];
          rows_now[r][2] = final_r[r][2];
          rows_now[r][3] = final_r[r][3];
          const uint32_t g_row = row0 + base_row + kG * r;
          store_global_f32x4(
              state_head_ptr + size_t(g_row) * kHeadDim + key,
              rows_now[r][0], rows_now[r][1], rows_now[r][2], rows_now[r][3]);
        }
      }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 2u * kQ; ++j) {
      const float4 x4 = load_smem_f32x4(&smem.xvec[j][key]);
#pragma unroll
      for (uint32_t r = 0u; r < kRPT; ++r) {
        fma2_rn(rows_now[r][0], rows_now[r][1], x4.x, x4.y, dot[r][j][0], dot[r][j][1]);
        fma2_rn(rows_now[r][2], rows_now[r][3], x4.z, x4.w, dot[r][j][0], dot[r][j][1]);
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0u; r < kRPT; ++r) {
#pragma unroll
    for (uint32_t j = 0u; j < 2u * kQ; ++j) {
      float val = dot[r][j][0] + dot[r][j][1];
#pragma unroll
      for (uint32_t sh = 1u; sh < kLanes; sh <<= 1) {
        val += shfl_xor_f32(val, sh);
      }
      if (lane_in == (j % kLanes)) {
        smem.dots[base_row + kG * r][j] = val;
      }
    }
  }
  __syncthreads();

  // 7. Per-row triangular solve (threads 0..kRC-1)
  if (tid < kRC) {
    const uint32_t g_row = row0 + tid;
    float us[kQ];
    us[0] = 0.0f;
    static_for<0u, kQ>([&](auto t_c) {
      constexpr uint32_t t = decltype(t_c)::value;
      float tot = smem.dots[tid][t];
      if constexpr (t > 0u) {
        static_for<0u, t>([&](auto s_c) {
          constexpr uint32_t s = decltype(s_c)::value;
          tot = fmaf(smem.pair_sums[a_pair_idx(t, s)], us[s], tot);
        });
      }
      us[t] = (smem.shared_v[t][g_row] - tot) * smem.shared_beta[t];
    });
    float* corr_p = p.correction_cache + int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head + g_row;
#if !LAOYAO_KDA_OUT_MXFP8
    [[maybe_unused]] __nv_bfloat16* out_p =
        p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + g_row;
#endif
    static_for<0u, kQ>([&](auto t_c) {
      constexpr uint32_t t = decltype(t_c)::value;
      float o = smem.dots[tid][kQ + t];
      static_for<0u, t + 1u>([&](auto s_c) {
        constexpr uint32_t s = decltype(s_c)::value;
        o = fmaf(smem.pair_sums[b_pair_idx(kQ, t, s)], us[s], o);
      });
      if (t < qlen && rec >= 0) {
        *corr_p = us[t];
      }
#if LAOYAO_KDA_OUT_MXFP8
      smem.shared_o[t][tid] = o;
#else
      if (p.fuse_onorm != 0u) {
        smem.shared_o[t][tid] = o;
      } else if (t < qlen) {
        if constexpr (!kIndexed) {
          *out_p = __float2bfloat16_rn(o);
        } else {
          const int64_t o_row = map_tok_row<true>(p, bos + int32_t(t));
          p.out[o_row * p.out_row_stride + head * kHeadDim + g_row] = __float2bfloat16_rn(o);
        }
      }
      if constexpr (!kIndexed) {
        out_p += p.out_row_stride;
      }
#endif
      corr_p += p.corr_stride_pos;
    });
  }

  // 8. Optional fused sigmoid-gated RMSNorm (with DSMEM exchange when kSplit > 1)
  if (p.fuse_onorm != 0u) {
    __syncthreads();
    if (tid < kWR * 32u) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        const float o = (tid < kRC) ? smem.shared_o[t][tid] : 0.0f;
        const float sq = warp_sum_f32(o * o);
        if (lane == 0u) smem.out_sums[t][warp] = sq;
      }
    }
    __syncthreads();
    if constexpr (kSplit > 1u) {
      cluster_wait();
      if (tid < kQ) {
        float local = smem.out_sums[tid][0];
#pragma unroll
        for (uint32_t w_i = 1u; w_i < kWR; ++w_i) local += smem.out_sums[tid][w_i];
#pragma unroll
        for (uint32_t peer = 0u; peer < kSplit; ++peer) {
          push_float_dsmem(&smem.received[rank][tid], local, &smem.exchange, peer);
        }
      }
      mbar_wait_cluster(&smem.exchange, 0u);
    }
    if (tid < kRC) {
      const uint32_t g_row = row0 + tid;
      const float nw = load_norm_w(p.norm_weight, g_row, p.norm_w_is_fp32);
      if constexpr (!kIndexed) {
        const __nv_bfloat16* og_p = p.o_gate + int64_t(bos) * p.ogate_row_stride + head * kHeadDim + g_row;
#if !LAOYAO_KDA_OUT_MXFP8
        __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + g_row;
#endif
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          if (t < qlen) {
            float sumsq;
            if constexpr (kSplit == 1u) {
              sumsq = quad_sum_f32(smem.out_sums[t]);
            } else {
              sumsq = smem.received[0][t];
#pragma unroll
              for (uint32_t peer = 1u; peer < kSplit; ++peer) sumsq += smem.received[peer][t];
            }
            const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
            const float og = __bfloat162float(*og_p);
            const float y = (smem.shared_o[t][tid] * rstd * nw) * fast_sigmoid(og);
#if LAOYAO_KDA_OUT_MXFP8
            smem.shared_o[t][tid] = y;
#else
            *out_p = __float2bfloat16_rn(y);
#endif
          }
          og_p += p.ogate_row_stride;
#if !LAOYAO_KDA_OUT_MXFP8
          out_p += p.out_row_stride;
#endif
        }
      } else {
#pragma unroll
        for (uint32_t t = 0u; t < kQ; ++t) {
          if (t < qlen) {
            const int64_t row = map_tok_row<true>(p, bos + int32_t(t));
            float sumsq;
            if constexpr (kSplit == 1u) {
              sumsq = quad_sum_f32(smem.out_sums[t]);
            } else {
              sumsq = smem.received[0][t];
#pragma unroll
              for (uint32_t peer = 1u; peer < kSplit; ++peer) sumsq += smem.received[peer][t];
            }
            const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
            const float og = __bfloat162float(p.o_gate[row * p.ogate_row_stride + head * kHeadDim + g_row]);
            const float y = (smem.shared_o[t][tid] * rstd * nw) * fast_sigmoid(og);
#if LAOYAO_KDA_OUT_MXFP8
            smem.shared_o[t][tid] = y;
#else
            p.out[row * p.out_row_stride + head * kHeadDim + g_row] = __float2bfloat16_rn(y);
#endif
          }
        }
      }
    }
  } else if constexpr (kSplit > 1u) {
    cluster_wait();
  }

#if LAOYAO_KDA_OUT_MXFP8
  if constexpr (kSplit == 8u) {
    float y_r[kQ];
    float local_amax[kQ];
    if (tid < 16u) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        y_r[t] = (t < qlen) ? smem.shared_o[t][tid] : 0.0f;
        local_amax[t] = warp_reduce_amax_f32<16>(y_r[t]);
        if (tid == 0u) {
          smem.local_amax_s[t] = local_amax[t];
        }
      }
    }
    __syncthreads();
    if (tid < kQ) {
      push_float_dsmem(&smem.peer_amax[tid], smem.local_amax_s[tid], &smem.amax_exchange, rank ^ 1u);
    }
    mbar_wait_cluster(&smem.amax_exchange, 0u);
    if (tid < 16u) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (t < qlen) {
          const int64_t o_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
          const float amax = max_f32(local_amax[t], smem.peer_amax[t]);
          uint32_t sf = 0u;
          float inv_scale = 0.0f;
          compute_mxfp8_scale(amax, sf, inv_scale);
          uint8_t* q_ptr = p.out_q + ((o_row * int64_t(p.H) + int64_t(head)) << 7) + row0 + lane;
          st_global_na_u8(q_ptr, scale_cvt_e4m3x1(y_r[t], inv_scale));
          if ((rank & 1u) == 0u && tid == 0u) {
            store_d128_group_scale1(p, sf, static_cast<uint32_t>(o_row), head, rank >> 1);
          }
        }
      }
    }
  } else {
    if (tid < kRC) {
#pragma unroll
      for (uint32_t t = 0u; t < kQ; ++t) {
        if (t < qlen) {
          const int64_t o_row = map_tok_row<kIndexed>(p, bos + int32_t(t));
          const float y = smem.shared_o[t][tid];
          quant_store_warp_mxfp8_row(p, o_row, head, y, (row0 >> 5) + warp, lane);
        }
      }
    }
  }
#endif

  // 9. For kSplit > 1, rank 0 writes rolled conv_state and new key_gate_cache (ordered after cluster_wait!)
  if constexpr (kSplit > 1u) {
    if (rank == 0u) {
      write_conv_and_kg();
    }
  }

  zero_trailing_pad_split();
  pdl_trigger_secondary();
#else
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Variant 2B: FP32 ssm_state — Persistent Strided-Walk Warp-Specialized Kernel
//   512 threads = 256 scan (168 regs) + 2 x 128 prep warpgroups (88 regs)
//   - Compact single-copy `cp.async.cg.L2::128B` staging (zero L1 I-Cache thrashing!)
//   - Compile-time `kConvDS` & `kFusedFull` specialization cuts SASS by >2x (~7.5K lines)
//   - Branchless replay loop in Scan (`fma.rn.f32x2`), bulk-stored DS conv_state in Prep
// ---------------------------------------------------------------------------

struct WsMeta {
  int32_t live;
  uint32_t head;
  int32_t bos;
  uint32_t qlen;
  uint32_t n_pend;
  int32_t rec;
  int32_t slot;
  int32_t pad;
  int32_t rows[8];
};

template <uint32_t kQ, bool kDeferred>
struct alignas(1024) Fp32WsSmem {
  static constexpr uint32_t kNP = kQ * kQ;
  static constexpr uint32_t kP2 = next_pow2_u32(kNP);

  alignas(1024) float page[kHeadDim * kHeadDim];          // 65,536 B
  alignas(16) float xv_s[4][2u * kQ][kHeadDim];           // Probes (reused for o_s in epilogue)
  alignas(16) float v_s[4][kQ][kHeadDim];                 // Post-conv V
  alignas(16) __nv_bfloat16 g_s[4][kQ][kHeadDim];         // o_gate when fuse_onorm
  alignas(16) float kp_s[4][kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
  alignas(16) float u_s[4][kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 1u];
  alignas(16) float dn_s[4][kDeferred ? kHeadDim : 4u];
  float beta_s[4][8];
  float pr_s[4][kP2];
  WsMeta meta[4];
  int32_t stage_rows[2][8];
  int32_t page_live[2];
  HeadPartition hp;

  // Per-WG cp.async staging areas (w = 0, 1)
  alignas(16) __nv_bfloat16 xs[2][kQ][3][kHeadDim];       // Raw Q, K, V tokens
  alignas(16) __nv_bfloat16 gs[2][kQ][kHeadDim];          // Raw o_gate tokens
  alignas(16) __nv_bfloat16 fas[2][kQ][kHeadDim];         // Raw f_a or raw_g tokens
  alignas(16) __nv_bfloat16 kgs[2][kDeferred ? kQ : 1u][kDeferred ? (2u * kHeadDim) : 8u];
  alignas(16) float us[2][kDeferred ? kQ : 1u][kDeferred ? kHeadDim : 4u];

  float sums[2][32][4];                                   // Per-WG norm reductions
  float psums[2][64][4];                                  // Per-WG pair reductions
  float out_sums[2][8][4];                                // Scan epilogue RMSNorm reductions
  float dots[kHeadDim][2u * kQ + 1u];                     // Scan row dot products

  alignas(8) uint64_t state_full;
  alignas(8) uint64_t state_half0_ready;
  alignas(8) uint64_t state_empty;
  alignas(8) uint64_t ops_full[4];
  alignas(8) uint64_t done[4];
  // Followed at 128B-aligned dynamic offset by `convs[2][3][kConvDS ? (128*conv_state_len) : (3*128)]`.
};

template <uint32_t kQ, bool kDeferred, bool kConvDS, bool kFusedFull, bool kIndexed = false>
__global__ void __launch_bounds__(512, 1) kda_verify_fp32_ws_kernel(const VerifyParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = Fp32WsSmem<kQ, kDeferred>;
  extern __shared__ __align__(1024) uint8_t smem_ws_raw[];
  S& smem = *reinterpret_cast<S*>(smem_ws_raw);

  constexpr uint32_t kGroupThreads = 256u;
  constexpr uint32_t kPrepThreads = 128u;
  constexpr uint32_t kRows = 4u;
  constexpr uint32_t kLanes = 8u;
  constexpr uint32_t kChunks = 4u;
  constexpr uint32_t kNP = S::kNP;
  constexpr uint32_t kP2 = S::kP2;
  constexpr uint32_t kChunk = (kQ <= 6u) ? ((kP2 < 32u) ? kP2 : 32u) : 16u;
  constexpr uint32_t kRounds = (kP2 + kChunk - 1u) / kChunk;
  constexpr uint32_t kNormCount = kDeferred ? (3u * kQ) : (2u * kQ);
  constexpr uint32_t kNS = next_pow2_u32(kNormCount);

  const uint32_t tid = threadIdx.x;

  if (tid == 0u) {
    smem.hp = make_head_partition(p.B, p.H, p.sm_count);
    mbar_init(&smem.state_full, 1u);
    mbar_init(&smem.state_empty, kGroupThreads);
#pragma unroll
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
      mbar_init(&smem.ops_full[blk], kPrepThreads);
      mbar_init(&smem.done[blk], kGroupThreads);
    }
    fence_barrier_init();
  }
  __syncthreads();
  pdl_wait_primary();

  if (tid >= kGroupThreads) {
    // ================= 2 PREP WARPGROUPS (128 threads each -> STACK:0 across all kQ!) =================
    if constexpr (kQ <= 6u && kFusedFull && !(kOutMxfp8 && kQ == 5u)) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 96;" ::: "memory");
    } else if constexpr (kQ > 6u && !kFusedFull) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 112;" ::: "memory");
    } else {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 104;" ::: "memory");
    }
    const uint32_t count = smem.hp.count;
    const uint32_t conv_len = p.conv_state_len;
    const uint32_t conv_elem_bytes = kFusedFull ? 2u : ((p.conv_is_fp32 != 0u) ? 4u : 2u);
    const uint32_t conv_part_bytes =
        (kConvDS ? (kHeadDim * conv_len) : (3u * kHeadDim)) * conv_elem_bytes;
    const uint32_t w = (tid - kGroupThreads) >> 7;   // 0 or 1
    const uint32_t c = (tid - kGroupThreads) & 127u; // 0..127
    const uint32_t warp = c >> 5;                    // 0..3
    const uint32_t lane = c & 31u;
    const uint32_t bar_id = 1u + w;
    const uint32_t d_proj = p.H * kHeadDim;
    uint8_t* const my_convs =
        smem_ws_raw + ((sizeof(S) + 127u) & ~127u) + w * (3u * conv_part_bytes);

    // Single unified loop so stage_item is emitted ONCE in SASS (fits 100% in L1 I-Cache!)
    bool has_pending = false;
    for (uint32_t j_st = w; j_st < count + 2u; j_st += 2u) {
      if (has_pending) {
        const uint32_t j = j_st - 2u;
        uint32_t head, req;
        head_partition_item(smem.hp, j, p.B, head, req);
        const int32_t slot = p.state_indices[req];
        const int32_t bos = p.query_start_loc[req];
        const int32_t eos = p.query_start_loc[req + 1u];
        const int32_t qlen_raw = eos - bos;
        const uint32_t qlen = (qlen_raw > 0) ? static_cast<uint32_t>(qlen_raw) : 0u;
        if (qlen > p.max_Q) __trap();
        const int32_t rec = p.record_rows[req];
        const uint32_t blk = 2u * w + ((j >> 1) & 1u);

        cp_async_wait_all();
        bar_sync(bar_id, kPrepThreads);
        if (j >= 4u) {
          mbar_wait_cta(&smem.done[blk], ((j - 4u) >> 2) & 1u);
        }

        if (__any_sync(0xFFFFFFFFu, slot > 0 && qlen > 0u) != 0) {
          uint32_t n_pend = 0u;
          if constexpr (kDeferred) {
            if (rec >= 0) {
              int32_t np = p.pending_accepted[rec];
              if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
              if (np > 0) n_pend = static_cast<uint32_t>(np);
            }
          }
          const bool do_fold = kDeferred && (n_pend > 0u);
          const uint32_t first_tap = do_fold ? (n_pend - 1u) : 0u;

          const float a_exp = fast_exp(p.a_log[head]);
          float beta_val = 0.0f;
          if (c < kQ && c < qlen) {
            const int64_t b_row =
                kIndexed ? static_cast<int64_t>(smem.stage_rows[w][c]) : (int64_t(bos) + int64_t(c));
            beta_val = __bfloat162float(p.raw_beta[b_row * p.beta_row_stride + head]);
          }

          // 1. Compact Conv1D + SiLU from SMEM `my_convs` & `smem.xs[w]`, then roll conv_state (zero LDS/STS hazard!)
          float qv[kQ];
          float kv[kQ];
          const int64_t conv_slot_off = int64_t(slot) * p.conv_stride_slot;
#pragma unroll
          for (uint32_t part = 0u; part < 3u; ++part) {
            const uint32_t ch = part * d_proj + head * kHeadDim + c;
            const float4 w4 = __ldg(&reinterpret_cast<const float4*>(p.conv_weight)[ch]);
            void* part_s = my_convs + part * conv_part_bytes;
            float win[kQ + 3u];
            if constexpr (kConvDS) {
              const uint32_t row_off = c * conv_len;
              win[0] = load_conv_typed<kFusedFull>(part_s, row_off + first_tap + 0u, p.conv_is_fp32);
              win[1] = load_conv_typed<kFusedFull>(part_s, row_off + first_tap + 1u, p.conv_is_fp32);
              win[2] = load_conv_typed<kFusedFull>(part_s, row_off + first_tap + 2u, p.conv_is_fp32);
              store_conv_typed<kFusedFull>(part_s, row_off + 0u, win[1], p.conv_is_fp32);
              store_conv_typed<kFusedFull>(part_s, row_off + 1u, win[2], p.conv_is_fp32);
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                if (t < qlen) {
                  const float xv = __bfloat162float(smem.xs[w][t][part][c]);
                  win[3u + t] = xv;
                  store_conv_typed<kFusedFull>(part_s, row_off + 2u + t, xv, p.conv_is_fp32);
                } else {
                  win[3u + t] = 0.0f;
                }
              }
            } else {
              const int64_t ch_off = conv_slot_off + int64_t(ch) * p.conv_stride_dim;
              win[0] = load_conv_typed<kFusedFull>(part_s, int64_t(0u * kHeadDim + c), p.conv_is_fp32);
              win[1] = load_conv_typed<kFusedFull>(part_s, int64_t(1u * kHeadDim + c), p.conv_is_fp32);
              win[2] = load_conv_typed<kFusedFull>(part_s, int64_t(2u * kHeadDim + c), p.conv_is_fp32);
              store_conv_typed<kFusedFull>(p.conv_state, ch_off + 0 * p.conv_stride_tap, win[1], p.conv_is_fp32);
              store_conv_typed<kFusedFull>(p.conv_state, ch_off + 1 * p.conv_stride_tap, win[2], p.conv_is_fp32);
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                if (t < qlen) {
                  const float xv = __bfloat162float(smem.xs[w][t][part][c]);
                  win[3u + t] = xv;
                  store_conv_typed<kFusedFull>(
                      p.conv_state, ch_off + int64_t(2u + t) * p.conv_stride_tap, xv, p.conv_is_fp32);
                } else {
                  win[3u + t] = 0.0f;
                }
              }
            }
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              float acc = fmaf(win[t], w4.x, 0.0f);
              acc = fmaf(win[t + 1u], w4.y, acc);
              acc = fmaf(win[t + 2u], w4.z, acc);
              acc = fmaf(win[t + 3u], w4.w, acc);
              const float y = (t < qlen) ? fast_silu(acc) : 0.0f;
              if (part == 0u) qv[t] = y;
              else if (part == 1u) kv[t] = y;
              else smem.v_s[blk][t][c] = y;
            }
          }

          if constexpr (kConvDS) {
            fence_proxy_async_shared();
          }
          if (kFusedFull || p.fuse_onorm != 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) {
                smem.g_s[blk][t][c] = smem.gs[w][t][c];
              }
            }
          }
          if (c < kQ) {
            smem.beta_s[blk][c] = (c < qlen) ? fast_sigmoid(beta_val) : 0.0f;
          }
          if constexpr (kDeferred) {
            if (do_fold) {
#pragma unroll
              for (uint32_t t = 0u; t < kQ; ++t) {
                if (t < n_pend) {
                  smem.u_s[blk][t][c] = smem.us[w][t][c];
                }
              }
            }
          }

          const int64_t kg_base = int64_t(rec) * p.kg_stride_req + int64_t(head) * p.kg_stride_head;
          if (rec >= 0) {
            __nv_bfloat16* kg_p = p.key_gate_cache + kg_base + c;
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) st_global_na_bf16(kg_p, __float2bfloat16_rn(kv[t]));
              kg_p += p.kg_stride_pos;
            }
          }

          // 2. Single warp scatter-reduce for Q, K, and old_K squared norms (read kgs directly from SMEM!)
          {
            float sq_vals[kNS];
#pragma unroll
            for (uint32_t i = 0u; i < kNS; ++i) sq_vals[i] = 0.0f;
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              sq_vals[2u * t] = qv[t] * qv[t];
              sq_vals[2u * t + 1u] = kv[t] * kv[t];
            }
            if constexpr (kDeferred) {
              if (do_fold) {
#pragma unroll
                for (uint32_t t = 0u; t < kQ; ++t) {
                  if (t < n_pend) {
                    const float ok = __bfloat162float(smem.kgs[w][t][c]);
                    sq_vals[2u * kQ + t] = ok * ok;
                  }
                }
              }
            }
            float tot;
            uint32_t sel;
            warp_scatter_reduce<kNS>(sq_vals, lane, tot, sel);
            if ((lane & (32u / kNS - 1u)) == 0u) {
              smem.sums[w][sel][warp] = tot;
            }
          }

          // 3. Gate projection (head-sticky f_b_weight stays L1-hot; streaming per chunk -> 0 spills!)
          if (kFusedFull || p.fuse_fb != 0u) {
            const uint32_t group_id = lane >> 2;
            const uint32_t quarter = lane & 3u;
#pragma unroll
            for (uint32_t m = 0u; m < 2u; ++m) {
              const uint32_t feat = head * kHeadDim + 32u * warp + 16u * m + group_id;
              float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
              for (uint32_t chunk = 0u; chunk < 8u; ++chunk) {
                const uint32_t col = 16u * chunk + 4u * quarter;
                const uint2 wl = load_u32x2_nc(&p.f_b_weight[size_t(feat) * kHeadDim + col]);
                const uint2 wh = load_u32x2_nc(&p.f_b_weight[size_t(feat + 8u) * kHeadDim + col]);
                const uint2 ab = (group_id < kQ && group_id < qlen)
                    ? load_smem_u32x2(&smem.fas[w][group_id][col]) : make_uint2(0u, 0u);
                mma_m16n8k16_bf16(acc, wl.x, wh.x, wl.y, wh.y, ab.x, ab.y);
              }
              const uint32_t f0 = 32u * warp + 16u * m + group_id;
              const float dt0 = p.dt_bias[head * kHeadDim + f0];
              const float dt1 = p.dt_bias[head * kHeadDim + f0 + 8u];
#pragma unroll
              for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t t = 2u * quarter + (e & 1u);
                const uint32_t f = f0 + 8u * (e >> 1);
                if (t < kQ) {
                  if (t < qlen) {
                    const __nv_bfloat16 rg_bf = __float2bfloat16_rn(acc[e]);
                    const float dt_f = (e < 2u) ? dt0 : dt1;
                    smem.xv_s[blk][t][f] = kFusedFull
                        ? kda_gate_decay_bounded(__bfloat162float(rg_bf), a_exp, dt_f, p.lower_bound)
                        : kda_gate_decay(__bfloat162float(rg_bf), a_exp, dt_f, p.lower_bound, p.use_lower_bound);
                    if (rec >= 0) {
                      st_global_na_bf16(
                          &p.key_gate_cache[kg_base + int64_t(t) * p.kg_stride_pos + kHeadDim + f], rg_bf);
                    }
                  } else {
                    smem.xv_s[blk][t][f] = 1.0f;
                  }
                }
              }
            }
          } else {
            const float dt_c = p.dt_bias[head * kHeadDim + c];
            __nv_bfloat16* kg_g_p = p.key_gate_cache + kg_base + kHeadDim + c;
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if (t < qlen) {
                const __nv_bfloat16 rg_bf = smem.fas[w][t][c];
                smem.xv_s[blk][t][c] =
                    kda_gate_decay(__bfloat162float(rg_bf), a_exp, dt_c, p.lower_bound, p.use_lower_bound);
                if (rec >= 0) st_global_na_bf16(kg_g_p, rg_bf);
              } else {
                smem.xv_s[blk][t][c] = 1.0f;
              }
              kg_g_p += p.kg_stride_pos;
            }
          }
          bar_sync(bar_id, kPrepThreads);

          // Bulk-store rolled DS conv_state (L2::evict_first!) while Prep finishes couplings!
          if constexpr (kConvDS) {
            if (warp == 0u && elect_one()) {
              uint8_t* dst_slot = static_cast<uint8_t*>(p.conv_state) +
                  int64_t(slot) * p.conv_stride_slot * conv_elem_bytes;
#pragma unroll
              for (uint32_t part = 0u; part < 3u; ++part) {
                const uint32_t ch0 = part * d_proj + head * kHeadDim;
                bulk_store_1d_evict_first(
                    dst_slot + int64_t(ch0) * p.conv_stride_dim * conv_elem_bytes,
                    my_convs + part * conv_part_bytes,
                    conv_part_bytes);
              }
              bulk_store_commit();
            }
          }

          // 4. Normalized probes & deferred replay keys & pairwise couplings
          float ds[kQ];
          float qs[kQ];
          float ks[kQ];
          float gamma = 1.0f;
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            ds[t] = smem.xv_s[blk][t][c];
            const float qn = quad_sum_f32(smem.sums[w][2u * t]) + kL2NormEps;
            const float kn = quad_sum_f32(smem.sums[w][2u * t + 1u]) + kL2NormEps;
            qs[t] = (qv[t] * fast_rsqrt(qn)) * p.scale;
            ks[t] = kv[t] * fast_rsqrt(kn);
            gamma *= ds[t];
            smem.xv_s[blk][t][c] = gamma * ks[t];
            smem.xv_s[blk][kQ + t][c] = gamma * qs[t];
          }

          if constexpr (kDeferred) {
            if (do_fold) {
              const float dt_c = p.dt_bias[head * kHeadDim + c];
              float fd = 1.0f;
#pragma unroll
              for (uint32_t r_idx = 0u; r_idx < kQ; ++r_idx) {
                const uint32_t t = kQ - 1u - r_idx;
                if (t < n_pend) {
                  const float ok = __bfloat162float(smem.kgs[w][t][c]);
                  const float og = __bfloat162float(smem.kgs[w][t][kHeadDim + c]);
                  const float od = kFusedFull
                      ? kda_gate_decay_bounded(og, a_exp, dt_c, p.lower_bound)
                      : kda_gate_decay(og, a_exp, dt_c, p.lower_bound, p.use_lower_bound);
                  const float ok_sq = quad_sum_f32(smem.sums[w][2u * kQ + t]) + kL2NormEps;
                  smem.kp_s[blk][t][c] = (ok * fast_rsqrt(ok_sq)) * fd;
                  fd *= od;
                }
              }
              smem.dn_s[blk][c] = fd;
            }
          }

          static_for<0u, kRounds>([&](auto rnd_c) {
            constexpr uint32_t rnd = decltype(rnd_c)::value;
            float prods[kChunk];
#pragma unroll
            for (uint32_t i = 0u; i < kChunk; ++i) prods[i] = 0.0f;
            static_for<0u, kQ>([&](auto s_c) {
              constexpr uint32_t s = decltype(s_c)::value;
              float p_st = 1.0f;
              static_for<s, kQ>([&](auto t_c) {
                constexpr uint32_t t = decltype(t_c)::value;
                if constexpr (t > s) p_st *= ds[t];
                const float w_s = ks[s] * p_st;
                if constexpr (t > s) {
                  constexpr uint32_t a_i = a_pair_idx(t, s);
                  if constexpr (a_i >= kChunk * rnd && a_i < kChunk * rnd + kChunk) {
                    prods[a_i - kChunk * rnd] = w_s * ks[t];
                  }
                }
                constexpr uint32_t b_i = b_pair_idx(kQ, t, s);
                if constexpr (b_i >= kChunk * rnd && b_i < kChunk * rnd + kChunk) {
                  prods[b_i - kChunk * rnd] = w_s * qs[t];
                }
              });
            });
            float tot;
            uint32_t sel;
            warp_scatter_reduce<kChunk>(prods, lane, tot, sel);
            if ((lane & (32u / kChunk - 1u)) == 0u) {
              smem.psums[w][kChunk * rnd + sel][warp] = tot;
            }
          });
          bar_sync(bar_id, kPrepThreads);
          if (c < kNP) {
            smem.pr_s[blk][c] = quad_sum_f32(smem.psums[w][c]);
          }
          if (c == 0u) {
            smem.meta[blk].live = 1;
            smem.meta[blk].head = head;
            smem.meta[blk].bos = bos;
            smem.meta[blk].qlen = qlen;
            smem.meta[blk].n_pend = n_pend;
            smem.meta[blk].rec = rec;
            smem.meta[blk].slot = slot;
          }
          if constexpr (kIndexed) {
            if (c < kQ) {
              smem.meta[blk].rows[c] = smem.stage_rows[w][c];
            }
          }
        } else {
          if (c == 0u) {
            smem.meta[blk].live = 0;
          }
          if (slot <= 0 && qlen > 0u) {
#if LAOYAO_KDA_OUT_MXFP8
#pragma unroll 1
            for (uint32_t t = 0u; t < qlen; ++t) {
              const int64_t z_row = kIndexed ? static_cast<int64_t>(smem.stage_rows[w][t]) : (int64_t(bos) + int64_t(t));
              zero_d128_head_mxfp8(p, z_row, head, c);
            }
#else
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            if constexpr (!kIndexed) {
              __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + c;
#pragma unroll 1
              for (uint32_t t = 0u; t < qlen; ++t) {
                st_global_na_bf16(out_p, z);
                out_p += p.out_row_stride;
              }
            } else {
#pragma unroll 1
              for (uint32_t t = 0u; t < qlen; ++t) {
                const int64_t z_row = static_cast<int64_t>(smem.stage_rows[w][t]);
                st_global_na_bf16(&p.out[z_row * p.out_row_stride + head * kHeadDim + c], z);
              }
            }
#endif
          }
        }
        mbar_arrive(&smem.ops_full[blk]);

        if constexpr (kConvDS) {
          if (warp == 0u && elect_one()) {
            bulk_store_wait_read0();
          }
        }
        bar_sync(bar_id, kPrepThreads);
      }

      // Single inlined stage block for item `j_st` (cached stage_rows -> 1 token_indx read/token!)
      if (j_st < count) {
        uint32_t s_head, s_req;
        head_partition_item(smem.hp, j_st, p.B, s_head, s_req);
        const int32_t s_slot = p.state_indices[s_req];
        const int32_t s_bos = p.query_start_loc[s_req];
        const int32_t s_eos = p.query_start_loc[s_req + 1u];
        const int32_t s_qlen_raw = s_eos - s_bos;
        const uint32_t s_qlen = (s_qlen_raw > 0) ? static_cast<uint32_t>(s_qlen_raw) : 0u;
        if (s_qlen > p.max_Q) __trap();
        if constexpr (kIndexed) {
          if (s_qlen > 0u && c < kQ) {
            smem.stage_rows[w][c] = (c < s_qlen) ? static_cast<int32_t>(map_tok_row<true>(p, s_bos + int32_t(c))) : 0;
          }
          bar_sync(bar_id, kPrepThreads);
        }
        if (s_slot > 0 && s_qlen > 0u) {
          // Hardware L2 prefetch of this head's contiguous 32KB f_b_weight on initial item (or non-sticky head)
          if (warp == 0u && lane == 0u && (kFusedFull || p.fuse_fb != 0u) && (j_st < 2u || !smem.hp.head_sticky)) {
            prefetch_bulk_l2(&p.f_b_weight[size_t(s_head) * kHeadDim * kHeadDim], kHeadDim * kHeadDim * 2u);
          }
          const int32_t s_rec = p.record_rows[s_req];
          uint32_t s_np = 0u;
          if constexpr (kDeferred) {
            if (s_rec >= 0) {
              int32_t np = p.pending_accepted[s_rec];
              if (np > static_cast<int32_t>(p.max_Q)) np = static_cast<int32_t>(p.max_Q);
              if (np > 0) s_np = static_cast<uint32_t>(np);
            }
          }
          const uint32_t s_first_tap = (kDeferred && s_np > 0u) ? (s_np - 1u) : 0u;

          const uint8_t* conv_slot_ptr =
              static_cast<const uint8_t*>(p.conv_state) + int64_t(s_slot) * p.conv_stride_slot * conv_elem_bytes;
          if constexpr (kConvDS) {
            const uint32_t part_gran = conv_part_bytes >> 4;
#pragma unroll
            for (uint32_t part = 0u; part < 3u; ++part) {
              const uint32_t ch0 = part * d_proj + s_head * kHeadDim;
              const uint8_t* src_g =
                  conv_slot_ptr + int64_t(ch0) * p.conv_stride_dim * conv_elem_bytes + (c << 4);
              uint8_t* dst_g = my_convs + part * conv_part_bytes + (c << 4);
              if (c < part_gran) {
                cp_async_cg_16(dst_g, src_g);
              }
              if (c + kPrepThreads < part_gran) {
                cp_async_cg_16(dst_g + kPrepThreads * 16u, src_g + kPrepThreads * 16u);
              }
              if (part_gran > 2u * kPrepThreads) {
                dst_g += 2u * kPrepThreads * 16u;
                src_g += 2u * kPrepThreads * 16u;
                for (uint32_t g = c + 2u * kPrepThreads; g < part_gran; g += kPrepThreads) {
                  cp_async_cg_16(dst_g, src_g);
                  dst_g += kPrepThreads * 16u;
                  src_g += kPrepThreads * 16u;
                }
              }
            }
          } else {
            const uint32_t row_bytes = kHeadDim * conv_elem_bytes;
            const uint32_t row_gran = row_bytes >> 4;
            if (c < row_gran) {
#pragma unroll
              for (uint32_t part = 0u; part < 3u; ++part) {
                const uint32_t ch0 = part * d_proj + s_head * kHeadDim;
                uint8_t* dst_p = my_convs + part * conv_part_bytes + (c << 4);
                const uint8_t* src_base = conv_slot_ptr +
                    (int64_t(s_first_tap) * p.conv_stride_tap + int64_t(ch0)) * conv_elem_bytes + (c << 4);
                const int64_t tap_step = p.conv_stride_tap * conv_elem_bytes;
#pragma unroll
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                  cp_async_cg_16(dst_p + tap * row_bytes, src_base + int64_t(tap) * tap_step);
                }
              }
            }
          }

          const uint32_t k16 = c & 15u;
          const uint32_t kind = c >> 4;
          if (kind < 5u) {
            if (kind < 3u) {
              if constexpr (!kIndexed) {
                const __nv_bfloat16* src_p =
                    p.qkv + int64_t(s_bos) * p.qkv_row_stride + kind * d_proj + s_head * kHeadDim + 8u * k16;
#pragma unroll
                for (uint32_t t = 0u; t < kQ; ++t) {
                  if (t < s_qlen) cp_async_cg_16(&smem.xs[w][t][kind][8u * k16], src_p);
                  src_p += p.qkv_row_stride;
                }
              } else {
                const int64_t col_off = int64_t(kind) * d_proj + int64_t(s_head) * kHeadDim + 8u * k16;
#pragma unroll
                for (uint32_t t = 0u; t < kQ; ++t) {
                  if (t < s_qlen) {
                    const int64_t row = static_cast<int64_t>(smem.stage_rows[w][t]);
                    cp_async_cg_16(&smem.xs[w][t][kind][8u * k16], p.qkv + row * p.qkv_row_stride + col_off);
                  }
                }
              }
            } else if (kind == 3u) {
              if (kFusedFull || p.fuse_onorm != 0u) {
                if constexpr (!kIndexed) {
                  const __nv_bfloat16* src_p =
                      p.o_gate + int64_t(s_bos) * p.ogate_row_stride + s_head * kHeadDim + 8u * k16;
#pragma unroll
                  for (uint32_t t = 0u; t < kQ; ++t) {
                    if (t < s_qlen) cp_async_cg_16(&smem.gs[w][t][8u * k16], src_p);
                    src_p += p.ogate_row_stride;
                  }
                } else {
                  const int64_t col_off = int64_t(s_head) * kHeadDim + 8u * k16;
#pragma unroll
                  for (uint32_t t = 0u; t < kQ; ++t) {
                    if (t < s_qlen) {
                      const int64_t row = static_cast<int64_t>(smem.stage_rows[w][t]);
                      cp_async_cg_16(&smem.gs[w][t][8u * k16], p.o_gate + row * p.ogate_row_stride + col_off);
                    }
                  }
                }
              }
            } else {
              const int64_t g_col = (kFusedFull || p.fuse_fb != 0u) ? 0 : int64_t(s_head) * kHeadDim;
              if constexpr (!kIndexed) {
                const __nv_bfloat16* src_p = p.raw_g_or_fa + int64_t(s_bos) * p.g_row_stride + g_col + 8u * k16;
#pragma unroll
                for (uint32_t t = 0u; t < kQ; ++t) {
                  if (t < s_qlen) cp_async_cg_16(&smem.fas[w][t][8u * k16], src_p);
                  src_p += p.g_row_stride;
                }
              } else {
                const int64_t col_off = g_col + 8u * k16;
#pragma unroll
                for (uint32_t t = 0u; t < kQ; ++t) {
                  if (t < s_qlen) {
                    const int64_t row = static_cast<int64_t>(smem.stage_rows[w][t]);
                    cp_async_cg_16(&smem.fas[w][t][8u * k16], p.raw_g_or_fa + row * p.g_row_stride + col_off);
                  }
                }
              }
            }
          }

          if constexpr (kDeferred) {
            if (s_rec >= 0 && s_np > 0u) {
              const int64_t kg_b = int64_t(s_rec) * p.kg_stride_req + int64_t(s_head) * p.kg_stride_head;
              const int64_t co_b = int64_t(s_rec) * p.corr_stride_req + int64_t(s_head) * p.corr_stride_head;
              constexpr uint32_t kRecIters = (kQ * 32u + kPrepThreads - 1u) / kPrepThreads;
              const uint32_t total_g = s_np * 32u;
#pragma unroll
              for (uint32_t it = 0u; it < kRecIters; ++it) {
                const uint32_t g = c + it * kPrepThreads;
                if (g < total_g) {
                  const uint32_t t = g >> 5;
                  const uint32_t k32 = g & 31u;
                  cp_async_cg_16(
                      &smem.kgs[w][t][8u * k32], &p.key_gate_cache[kg_b + int64_t(t) * p.kg_stride_pos + 8u * k32]);
                  cp_async_cg_16(
                      &smem.us[w][t][4u * k32], &p.correction_cache[co_b + int64_t(t) * p.corr_stride_pos + 4u * k32]);
                }
              }
            }
          }
        }
        cp_async_commit();
        has_pending = true;
      } else {
        has_pending = false;
      }
    }
    if constexpr (kConvDS) {
      if (warp == 0u && elect_one()) {
        bulk_store_wait_all();
      }
    }
  } else {
    // ================= SCAN GROUP (256 threads -> STACK:0 across all kQ!) =================
    if constexpr (kQ <= 6u && kFusedFull && !(kOutMxfp8 && kQ == 5u)) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    } else if constexpr (kQ > 6u && !kFusedFull) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 144;" ::: "memory");
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    }
    const uint32_t count = smem.hp.count;
    const uint32_t t_g = tid;
    const uint32_t lane_in = t_g & (kLanes - 1u);
    const uint32_t base_row = t_g / kLanes;
    const uint32_t warp = t_g >> 5;
    const uint32_t lane = t_g & 31u;
    const float nw = (kFusedFull || p.fuse_onorm != 0u) ? load_norm_w(p.norm_weight, t_g & 127u, p.norm_w_is_fp32) : 0.0f;

    auto issue_page_bulk = [&](uint32_t j_idx) {
      uint32_t head, req;
      head_partition_item(smem.hp, j_idx, p.B, head, req);
      const int32_t slot = p.state_indices[req];
      const int32_t qlen_r = p.query_start_loc[req + 1u] - p.query_start_loc[req];
      if (qlen_r > static_cast<int32_t>(p.max_Q)) __trap();
      const bool live_p = (slot > 0) && (qlen_r > 0);
      smem.page_live[j_idx & 1u] = live_p ? 1 : 0;
      if (live_p) {
        constexpr uint32_t kPageBytes = kHeadDim * kHeadDim * sizeof(float);
        mbar_arrive_expect_tx_cta(&smem.state_full, kPageBytes);
        const float* src =
            static_cast<const float*>(p.ssm_state) + int64_t(slot) * p.ssm_stride_slot + int64_t(head) * p.ssm_stride_head;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          bulk_load_1d_evict_first(
              &smem.page[i * 32u * kHeadDim], src + size_t(i * 32u) * kHeadDim, 16384u, &smem.state_full);
        }
      } else {
        mbar_arrive_expect_tx_cta(&smem.state_full, 0u);
      }
      if (j_idx + 1u < count) {
        uint32_t n_head, n_req;
        head_partition_item(smem.hp, j_idx + 1u, p.B, n_head, n_req);
        const int32_t n_slot = p.state_indices[n_req];
        const int32_t n_qlen = p.query_start_loc[n_req + 1u] - p.query_start_loc[n_req];
        if (n_slot > 0 && n_qlen > 0) {
          const float* n_src =
              static_cast<const float*>(p.ssm_state) + int64_t(n_slot) * p.ssm_stride_slot + int64_t(n_head) * p.ssm_stride_head;
          prefetch_bulk_l2(n_src, kHeadDim * kHeadDim * sizeof(float));
        }
      }
    };

    if (count > 0u && warp == 0u && elect_one()) {
      issue_page_bulk(0u);
    }

    for (uint32_t j = 0u; j < count; ++j) {
      const uint32_t blk = 2u * (j & 1u) + ((j >> 1) & 1u);
      const uint32_t par = j & 1u;

      mbar_wait_cta(&smem.state_full, par);
      float history[kRows][kChunks][4];
      if (smem.page_live[par] != 0) {
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
          const uint32_t row = base_row + 32u * r;
#pragma unroll
          for (uint32_t c_i = 0u; c_i < kChunks; ++c_i) {
            const float4 v4 = load_smem_f32x4(&smem.page[row * kHeadDim + 4u * (lane_in + kLanes * c_i)]);
            history[r][c_i][0] = v4.x;
            history[r][c_i][1] = v4.y;
            history[r][c_i][2] = v4.z;
            history[r][c_i][3] = v4.w;
          }
        }
        // Drain LDS.128 register scoreboard and order generic->async proxy before releasing smem.page!
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
          asm volatile("" ::"f"(history[r][0][0]), "f"(history[r][1][0]),
                           "f"(history[r][2][0]), "f"(history[r][3][0]) : "memory");
        }
        fence_proxy_async_shared();
      }
      mbar_arrive(&smem.state_empty);
      if (warp == 0u && elect_one()) {
        mbar_wait_cta(&smem.state_empty, par);
        if (j + 1u < count) {
          issue_page_bulk(j + 1u);
        }
      }

      mbar_wait_cta(&smem.ops_full[blk], (j >> 2) & 1u);
      const int32_t m_live = smem.meta[blk].live;
      if (__builtin_expect(__any_sync(0xFFFFFFFFu, m_live != 0) != 0, 1)) {
        const uint32_t head = smem.meta[blk].head;
        const int32_t bos = smem.meta[blk].bos;
        const uint32_t qlen = smem.meta[blk].qlen;
        const uint32_t n_pend = smem.meta[blk].n_pend;
        const int32_t rec = smem.meta[blk].rec;
        const int32_t slot = smem.meta[blk].slot;

        // 1. Runtime-bounded deferred replay (reads u_s via zero-conflict SMEM broadcast -> frees 24-32 regs!)
        //    + L1::no_allocate.L2::evict_first coalesced streaming writeback to ssm_state[slot]!
        if constexpr (kDeferred) {
          if (n_pend > 0u) {
            float* const dst_head =
                static_cast<float*>(p.ssm_state) + int64_t(slot) * p.ssm_stride_slot + int64_t(head) * p.ssm_stride_head;
#pragma unroll
            for (uint32_t c_i = 0u; c_i < kChunks; ++c_i) {
              const uint32_t key = 4u * (lane_in + kLanes * c_i);
              const float4 d4 = load_smem_f32x4(&smem.dn_s[blk][key]);
              float final_r[kRows][4];
#pragma unroll
              for (uint32_t r = 0u; r < kRows; ++r) {
                final_r[r][0] = 0.0f;
                final_r[r][1] = 0.0f;
                final_r[r][2] = 0.0f;
                final_r[r][3] = 0.0f;
              }
#pragma unroll 1
              for (uint32_t t = 0u; t < n_pend; ++t) {
                const float4 k4 = load_smem_f32x4(&smem.kp_s[blk][t][key]);
#pragma unroll
                for (uint32_t r = 0u; r < kRows; ++r) {
                  const float uv = smem.u_s[blk][t][base_row + 32u * r];
                  fma2_rn(uv, uv, k4.x, k4.y, final_r[r][0], final_r[r][1]);
                  fma2_rn(uv, uv, k4.z, k4.w, final_r[r][2], final_r[r][3]);
                }
              }
#pragma unroll
              for (uint32_t r = 0u; r < kRows; ++r) {
                fma2_rn(history[r][c_i][0], history[r][c_i][1], d4.x, d4.y, final_r[r][0], final_r[r][1]);
                fma2_rn(history[r][c_i][2], history[r][c_i][3], d4.z, d4.w, final_r[r][2], final_r[r][3]);
                history[r][c_i][0] = final_r[r][0];
                history[r][c_i][1] = final_r[r][1];
                history[r][c_i][2] = final_r[r][2];
                history[r][c_i][3] = final_r[r][3];
                store_global_f32x4(
                    dst_head + size_t(base_row + 32u * r) * kHeadDim + key,
                    final_r[r][0], final_r[r][1], final_r[r][2], final_r[r][3]);
              }
            }
          }
        }

        // 2. 2*kQ dot products of each row (2 rows/pass for kQ<=6, 1 row/pass for kQ=8 -> STACK:0 everywhere!)
        constexpr uint32_t kDotBatch = (kQ <= 6u) ? 2u : 1u;
        static_for<0u, kRows / kDotBatch>([&](auto pass_c) {
          constexpr uint32_t pass = decltype(pass_c)::value;
          float acc[kDotBatch][2u * kQ][2];
#pragma unroll
          for (uint32_t rr = 0u; rr < kDotBatch; ++rr) {
#pragma unroll
            for (uint32_t jj = 0u; jj < 2u * kQ; ++jj) {
              acc[rr][jj][0] = 0.0f;
              acc[rr][jj][1] = 0.0f;
            }
          }
#pragma unroll
          for (uint32_t c_i = 0u; c_i < kChunks; ++c_i) {
            const uint32_t key = 4u * (lane_in + kLanes * c_i);
#pragma unroll
            for (uint32_t jj = 0u; jj < 2u * kQ; ++jj) {
              const float4 x4 = load_smem_f32x4(&smem.xv_s[blk][jj][key]);
#pragma unroll
              for (uint32_t rr = 0u; rr < kDotBatch; ++rr) {
                const uint32_t r = kDotBatch * pass + rr;
                fma2_rn(history[r][c_i][0], history[r][c_i][1], x4.x, x4.y, acc[rr][jj][0], acc[rr][jj][1]);
                fma2_rn(history[r][c_i][2], history[r][c_i][3], x4.z, x4.w, acc[rr][jj][0], acc[rr][jj][1]);
              }
            }
          }
#pragma unroll
          for (uint32_t rr = 0u; rr < kDotBatch; ++rr) {
            float red[16];
#pragma unroll
            for (uint32_t jj = 0u; jj < 16u; ++jj) {
              red[jj] = (jj < 2u * kQ) ? (acc[rr][jj][0] + acc[rr][jj][1]) : 0.0f;
            }
            uint32_t selected = 0u;
            {
              const bool up = (lane_in & 4u) != 0u;
#pragma unroll
              for (uint32_t i = 0u; i < 8u; ++i) {
                const float send = up ? red[i] : red[i + 8u];
                const float keep = up ? red[i + 8u] : red[i];
                red[i] = keep + shfl_xor_f32(send, 4u);
              }
              if (up) selected += 8u;
            }
            {
              const bool up = (lane_in & 2u) != 0u;
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) {
                const float send = up ? red[i] : red[i + 4u];
                const float keep = up ? red[i + 4u] : red[i];
                red[i] = keep + shfl_xor_f32(send, 2u);
              }
              if (up) selected += 4u;
            }
            {
              const bool up = (lane_in & 1u) != 0u;
#pragma unroll
              for (uint32_t i = 0u; i < 2u; ++i) {
                const float send = up ? red[i] : red[i + 2u];
                const float keep = up ? red[i + 2u] : red[i];
                red[i] = keep + shfl_xor_f32(send, 1u);
              }
              if (up) selected += 2u;
            }
            const uint32_t row = base_row + 32u * (kDotBatch * pass + rr);
            if (selected < 2u * kQ) smem.dots[row][selected] = red[0];
            if (selected + 1u < 2u * kQ) smem.dots[row][selected + 1u] = red[1];
          }
          if constexpr (kQ > 6u) {
            // Keep passes non-overlapping in register allocation so acc[] reuses the same regs (STACK:0 at kQ=8!).
            asm volatile("" ::: "memory");
          }
        });
        bar_sync(3u, kGroupThreads);

        // 3. Per-row triangular solve (threads 0..127)
        if (t_g < kHeadDim) {
          float us_new[kQ];
          us_new[0] = 0.0f;
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            float tot = smem.dots[t_g][t];
            if constexpr (t > 0u) {
              static_for<0u, t>([&](auto s_c) {
                constexpr uint32_t s = decltype(s_c)::value;
                tot = fmaf(smem.pr_s[blk][a_pair_idx(t, s)], us_new[s], tot);
              });
            }
            us_new[t] = (smem.v_s[blk][t][t_g] - tot) * smem.beta_s[blk][t];
          });
          float* corr_p = p.correction_cache + int64_t(rec) * p.corr_stride_req + int64_t(head) * p.corr_stride_head + t_g;
#if !LAOYAO_KDA_OUT_MXFP8
          [[maybe_unused]] __nv_bfloat16* out_p =
              p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + t_g;
#endif
          static_for<0u, kQ>([&](auto t_c) {
            constexpr uint32_t t = decltype(t_c)::value;
            float o = smem.dots[t_g][kQ + t];
            static_for<0u, t + 1u>([&](auto s_c) {
              constexpr uint32_t s = decltype(s_c)::value;
              o = fmaf(smem.pr_s[blk][b_pair_idx(kQ, t, s)], us_new[s], o);
            });
            if (t < qlen && rec >= 0) {
              st_global_na_f32(corr_p, us_new[t]);
            }
            if (kFusedFull || p.fuse_onorm != 0u) {
              smem.xv_s[blk][t][t_g] = o;
            } else if (t < qlen) {
#if LAOYAO_KDA_OUT_MXFP8
              const int64_t o_row = kIndexed ? static_cast<int64_t>(smem.meta[blk].rows[t]) : (int64_t(bos) + int64_t(t));
              quant_store_warp_mxfp8_row(p, o_row, head, o, warp, lane);
#else
              if constexpr (!kIndexed) {
                st_global_na_bf16(out_p, __float2bfloat16_rn(o));
              } else {
                const int64_t o_row = static_cast<int64_t>(smem.meta[blk].rows[t]);
                st_global_na_bf16(&p.out[o_row * p.out_row_stride + head * kHeadDim + t_g], __float2bfloat16_rn(o));
              }
#endif
            }
            corr_p += p.corr_stride_pos;
#if !LAOYAO_KDA_OUT_MXFP8
            if constexpr (!kIndexed) {
              out_p += p.out_row_stride;
            }
#endif
          });
        }

        // 4. Optional fused sigmoid-gated RMSNorm (all 256 scan threads, even/odd tokens in parallel!)
        if (kFusedFull || p.fuse_onorm != 0u) {
          const uint32_t c_ch = t_g & 127u;
          const uint32_t half_g = t_g >> 7;
          const uint32_t os_buf = j & 1u;
          bar_sync(3u, kGroupThreads);
#pragma unroll
          for (uint32_t t = 0u; t < kQ; ++t) {
            if (__any_sync(0xFFFFFFFFu, (t & 1u) == half_g) != 0) {
              const float o = smem.xv_s[blk][t][c_ch];
              const float sq = warp_sum_f32(o * o);
              if (lane == 0u) smem.out_sums[os_buf][t][warp & 3u] = sq;
            }
          }
          bar_sync(3u, kGroupThreads);
#if LAOYAO_KDA_OUT_MXFP8
#pragma unroll 1
          for (uint32_t t = half_g; t < qlen; t += 2u) {
            const int64_t o_row =
                kIndexed ? static_cast<int64_t>(smem.meta[blk].rows[t]) : (int64_t(bos) + int64_t(t));
            const float sumsq = quad_sum_f32(smem.out_sums[os_buf][t]);
            const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
            const float og = __bfloat162float(smem.g_s[blk][t][c_ch]);
            const float y = (smem.xv_s[blk][t][c_ch] * rstd * nw) * fast_sigmoid(og);
            quant_store_warp_mxfp8_row(p, o_row, head, y, warp & 3u, lane);
          }
#else
          if constexpr (!kIndexed) {
            __nv_bfloat16* out_p = p.out + int64_t(bos) * p.out_row_stride + head * kHeadDim + c_ch;
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if ((t & 1u) == half_g && t < qlen) {
                const float sumsq = quad_sum_f32(smem.out_sums[os_buf][t]);
                const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
                const float og = __bfloat162float(smem.g_s[blk][t][c_ch]);
                const float y = (smem.xv_s[blk][t][c_ch] * rstd * nw) * fast_sigmoid(og);
                st_global_na_bf16(out_p, __float2bfloat16_rn(y));
              }
              out_p += p.out_row_stride;
            }
          } else {
#pragma unroll
            for (uint32_t t = 0u; t < kQ; ++t) {
              if ((t & 1u) == half_g && t < qlen) {
                const int64_t o_row = static_cast<int64_t>(smem.meta[blk].rows[t]);
                const float sumsq = quad_sum_f32(smem.out_sums[os_buf][t]);
                const float rstd = fast_rsqrt(sumsq * (1.0f / 128.0f) + p.norm_eps);
                const float og = __bfloat162float(smem.g_s[blk][t][c_ch]);
                const float y = (smem.xv_s[blk][t][c_ch] * rstd * nw) * fast_sigmoid(og);
                st_global_na_bf16(&p.out[o_row * p.out_row_stride + head * kHeadDim + c_ch], __float2bfloat16_rn(y));
              }
            }
          }
#endif
        } else {
          bar_sync(3u, kGroupThreads);
        }
      }
      mbar_arrive(&smem.done[blk]);
    }
    if constexpr (kIndexed) {
      if (t_g < kHeadDim) {
        const int32_t real_tokens = p.query_start_loc[p.B];
        const int32_t pad_tokens = static_cast<int32_t>(p.token_indx_len) - real_tokens;
        if (pad_tokens > 0) {
          const uint32_t pad_items = static_cast<uint32_t>(pad_tokens) * p.H;
#if !LAOYAO_KDA_OUT_MXFP8
          const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#endif
          for (uint32_t pi = blockIdx.x; pi < pad_items; pi += gridDim.x) {
            const uint32_t p_tok = pi / p.H;
            const uint32_t p_head = pi - p_tok * p.H;
            const int64_t p_row = map_tok_row<true>(p, real_tokens + static_cast<int32_t>(p_tok));
#if LAOYAO_KDA_OUT_MXFP8
            zero_d128_head_mxfp8(p, p_row, p_head, t_g);
#else
            p.out[p_row * p.out_row_stride + p_head * kHeadDim + t_g] = z;
#endif
          }
        }
      }
    }
#if LAOYAO_KDA_OUT_MXFP8
    zero_swizzled_pad_grid(p, t_g);
#endif
  }
  __syncthreads();
  if (tid == 0u) {
    pdl_trigger_secondary();
  }
#else
  (void)p;
  __trap();
#endif
}

#endif  // LAOYAO_KDA_STATE_BF16

// ---------------------------------------------------------------------------
// Host Launch & Dispatch Helpers (100% CUDA Graph Safe)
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

inline uint32_t get_max_smem_optin_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_relaxed);
    if (v != 0u) return v;
    int max_smem = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
    v = static_cast<uint32_t>(max_smem);
    cache[dev_id].store(v, std::memory_order_relaxed);
    return v;
  }
  int max_smem = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
  return static_cast<uint32_t>(max_smem);
}

#if LAOYAO_KDA_STATE_BF16

template <auto KernelFn, uint32_t kThreads, uint32_t kMaxCtas>
inline uint32_t ensure_bf16_kernel_occupancy(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> configured_cache[kMaxCachedDevices]{};
  static std::atomic<uint32_t> regs_cache[kMaxCachedDevices]{};
  uint32_t num_regs = 0u;
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    num_regs = regs_cache[dev_id].load(std::memory_order_acquire);
    if (configured_cache[dev_id].load(std::memory_order_acquire) == 0u || num_regs == 0u) {
      cudaFuncAttributes attr{};
      TVM_FFI_CHECK_CUDA_ERROR(cudaFuncGetAttributes(&attr, KernelFn));
      const int max_dyn_smem =
          static_cast<int>(get_max_smem_optin_cached(dev_id)) - static_cast<int>(attr.sharedSizeBytes);
      TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
          KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn_smem));
      num_regs = static_cast<uint32_t>(attr.numRegs);
      regs_cache[dev_id].store(num_regs, std::memory_order_release);
      configured_cache[dev_id].store(1u, std::memory_order_release);
    }
  } else {
    cudaFuncAttributes attr{};
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncGetAttributes(&attr, KernelFn));
    const int max_dyn_smem =
        static_cast<int>(get_max_smem_optin_cached(dev_id)) - static_cast<int>(attr.sharedSizeBytes);
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn_smem));
    num_regs = static_cast<uint32_t>(attr.numRegs);
  }
  const uint32_t regs_aligned = (num_regs + 7u) & ~7u;
  const uint32_t ctas_by_reg = (regs_aligned > 0u) ? (65536u / (regs_aligned * kThreads)) : (kMaxCtas - 1u);
  const uint32_t total_smem_per_sm = get_max_smem_optin_cached(dev_id) + 1024u;
  const uint32_t per_cta_smem = ((smem_bytes + 1023u) & ~1023u) + 1024u;
  const uint32_t ctas_by_smem = total_smem_per_sm / per_cta_smem;
  uint32_t res = (ctas_by_reg < ctas_by_smem) ? ctas_by_reg : ctas_by_smem;
  if (res > kMaxCtas) res = kMaxCtas;
  if (res < 1u) res = 1u;
  return res;
}

inline CUtensorMap make_tma_state_4d(
    void* base, uint64_t num_slots, uint64_t H, uint64_t stride_head_elems, uint64_t stride_slot_elems) {
  const cuuint64_t global_dim[4] = {128ull, 128ull, H, num_slots};
  const cuuint64_t global_strides[3] = {
      128ull * 2ull,
      stride_head_elems * 2ull,
      stride_slot_elems * 2ull,
  };
  const cuuint32_t box_dim[4] = {64u, 128u, 1u, 1u};
  const cuuint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  CUtensorMap tmap{};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      4u,
      base,
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS)
      << "cuTensorMapEncodeTiled(4D BF16 ssm_state) failed with CUresult=" << static_cast<int>(res);
  return tmap;
}

template <uint32_t kQ, bool kDeferred, bool kStdFast = false, bool kIndexed = false>
inline void launch_bf16_impl(
    const CUtensorMap& tmap_state, const VerifyParams& p, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  constexpr uint32_t kBaseBytes = (static_cast<uint32_t>(sizeof(Bf16VerifySmem<kQ, kDeferred, kStdFast>)) + 15u) & ~15u;
  const uint32_t smem_bytes =
      (!kStdFast && p.fuse_fb != 0u)
          ? (kBaseBytes + kQ * kHeadDim * 2u)
          : static_cast<uint32_t>(sizeof(Bf16VerifySmem<kQ, kDeferred, kStdFast>));
  TVM_FFI_ICHECK_LE(smem_bytes, 227u * 1024u);
  const uint32_t ctas_per_sm =
      ensure_bf16_kernel_occupancy<kda_verify_bf16_tcgen05_kernel<kQ, kDeferred, kStdFast, kIndexed>, 128u, 5u>(
          dev_id, smem_bytes);

  const uint32_t total_items = p.B * p.H;
  const uint32_t max_grid = sm_count * ctas_per_sm;
  const uint32_t grid_x = (total_items < max_grid) ? total_items : max_grid;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(128u, 1u, 1u);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, kda_verify_bf16_tcgen05_kernel<kQ, kDeferred, kStdFast, kIndexed>, tmap_state, p));
}

template <uint32_t kQ, bool kIndexed = false, bool kFuseFb = false, bool kFuseOnorm = false, bool kDeferred = false>
inline void launch_bf16_ds_ws_impl(
    const CUtensorMap& tmap_state, const VerifyParams& p, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  const uint32_t base_bytes =
      (static_cast<uint32_t>(sizeof(Bf16DsWsSmem<kQ, kFuseOnorm, kDeferred, kIndexed>)) + 127u) & ~127u;
  const uint32_t conv_bytes = 3u * kHeadDim * p.conv_state_len * 2u;
  const uint32_t smem_bytes = base_bytes + conv_bytes;
  if (smem_bytes > 112u * 1024u) {
    launch_bf16_impl<kQ, kDeferred, (!kDeferred && !kFuseFb && !kFuseOnorm), kIndexed>(
        tmap_state, p, sm_count, dev_id, stream);
    return;
  }

  const uint32_t ctas_per_sm =
      ensure_bf16_kernel_occupancy<
          kda_verify_bf16_ds_ws_kernel<kQ, kIndexed, kFuseFb, kFuseOnorm, kDeferred>, 160u, 3u>(dev_id, smem_bytes);
  const uint32_t total_items = p.B * p.H;
  const uint32_t max_grid = sm_count * ctas_per_sm;
  const uint32_t grid_x = (total_items < max_grid) ? total_items : max_grid;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(160u, 1u, 1u);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, kda_verify_bf16_ds_ws_kernel<kQ, kIndexed, kFuseFb, kFuseOnorm, kDeferred>, tmap_state, p));
}

#else  // !LAOYAO_KDA_STATE_BF16

template <uint32_t kQ, uint32_t kSplit, bool kDeferred, bool kIndexed = false>
inline void ensure_fp32_split_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_verify_fp32_split_kernel<kQ, kSplit, kDeferred, kIndexed>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kQ, bool kDeferred, bool kConvDS, bool kFusedFull, bool kIndexed = false>
inline void ensure_fp32_ws_smem_configured(int dev_id, uint32_t smem_bytes) {
  (void)smem_bytes;
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  constexpr auto kFn = kda_verify_fp32_ws_kernel<kQ, kDeferred, kConvDS, kFusedFull, kIndexed>;
  cudaFuncAttributes attr{};
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncGetAttributes(&attr, kFn));
  const int max_dyn_smem =
      static_cast<int>(get_max_smem_optin_cached(dev_id)) - static_cast<int>(attr.sharedSizeBytes);
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kFn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn_smem));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kQ, uint32_t kSplit, bool kDeferred, bool kIndexed = false>
inline void launch_fp32_split_impl(const VerifyParams& p, int dev_id, cudaStream_t stream) {
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(Fp32SplitSmem<kQ, kSplit, kDeferred>));
  static_assert(kSmemBytes <= 227u * 1024u, "FP32 split SMEM exceeds 227 KiB");
  ensure_fp32_split_smem_configured<kQ, kSplit, kDeferred, kIndexed>(dev_id, kSmemBytes);

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  uint32_t num_attrs = 1u;
  if constexpr (kSplit > 1u) {
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = kSplit;
    attrs[1].val.clusterDim.y = 1u;
    attrs[1].val.clusterDim.z = 1u;
    num_attrs = 2u;
  }

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kSplit, p.H, p.B);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = num_attrs;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_verify_fp32_split_kernel<kQ, kSplit, kDeferred, kIndexed>, p));
}

template <uint32_t kQ, bool kDeferred, bool kConvDS, bool kFusedFull, bool kIndexed = false>
inline void launch_fp32_ws_typed(
    const VerifyParams& p, uint32_t smem_bytes, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  ensure_fp32_ws_smem_configured<kQ, kDeferred, kConvDS, kFusedFull, kIndexed>(dev_id, smem_bytes);

  const uint32_t total_items = p.B * p.H;
  const uint32_t grid_x = (total_items < sm_count) ? total_items : sm_count;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, kda_verify_fp32_ws_kernel<kQ, kDeferred, kConvDS, kFusedFull, kIndexed>, p));
}

template <uint32_t kQ, bool kDeferred, bool kIndexed = false>
inline void dispatch_fp32_impl(
    const VerifyParams& p, bool ws_aligned, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  const uint64_t items = uint64_t(p.B) * uint64_t(p.H);
  const uint64_t sms = uint64_t(sm_count);
  const bool conv_dim_first = (p.conv_stride_tap == 1);
  const uint32_t conv_elem_bytes = (p.conv_is_fp32 != 0u) ? 4u : 2u;
  const uint32_t base_bytes = (static_cast<uint32_t>(sizeof(Fp32WsSmem<kQ, kDeferred>)) + 127u) & ~127u;
  const uint32_t conv_bytes =
      2u * 3u * (conv_dim_first ? (kHeadDim * p.conv_state_len) : (3u * kHeadDim)) * conv_elem_bytes;
  const uint32_t ws_smem_bytes = base_bytes + conv_bytes;
  const bool ws_ok = ws_aligned && (ws_smem_bytes <= 227u * 1024u);

  if (items * 8ull <= sms) {
    launch_fp32_split_impl<kQ, 8u, kDeferred, kIndexed>(p, dev_id, stream);
  } else if (items * 4ull <= (sms * 3ull) / 2ull) {
    launch_fp32_split_impl<kQ, 4u, kDeferred, kIndexed>(p, dev_id, stream);
  } else if (items * 2ull <= (sms * 3ull) / 2ull) {
    launch_fp32_split_impl<kQ, 2u, kDeferred, kIndexed>(p, dev_id, stream);
  } else if (ws_ok && items >= sms) {
    const bool fused_full_bf16 =
        (p.fuse_fb != 0u) && (p.fuse_onorm != 0u) && (p.use_lower_bound != 0u) && (p.conv_is_fp32 == 0u);
    if (conv_dim_first) {
      if (fused_full_bf16) {
        launch_fp32_ws_typed<kQ, kDeferred, true, true, kIndexed>(p, ws_smem_bytes, sm_count, dev_id, stream);
      } else {
        launch_fp32_ws_typed<kQ, kDeferred, true, false, kIndexed>(p, ws_smem_bytes, sm_count, dev_id, stream);
      }
    } else {
      launch_fp32_ws_typed<kQ, kDeferred, false, false, kIndexed>(p, ws_smem_bytes, sm_count, dev_id, stream);
    }
  } else {
    launch_fp32_split_impl<kQ, 1u, kDeferred, kIndexed>(p, dev_id, stream);
  }
}

#endif  // LAOYAO_KDA_STATE_BF16

// ---------------------------------------------------------------------------
// TVM-FFI Dtype Helpers & Entrypoint (`RunKdaRecoverSsmVerify`)
// ---------------------------------------------------------------------------

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

#if LAOYAO_KDA_OUT_MXFP8
inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}
#endif

void RunKdaRecoverSsmVerify(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView raw_g_or_fa,
    tvm::ffi::TensorView f_b_weight,
    tvm::ffi::TensorView raw_beta,
    tvm::ffi::TensorView o_gate,
    tvm::ffi::TensorView conv_weight,
    tvm::ffi::TensorView a_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView conv_state,
    tvm::ffi::TensorView ssm_state,
    tvm::ffi::TensorView state_indices,
    tvm::ffi::TensorView query_start_loc,
    tvm::ffi::TensorView record_rows,
    tvm::ffi::TensorView pending_accepted,
    tvm::ffi::TensorView correction_cache,
    tvm::ffi::TensorView key_gate_cache,
    tvm::ffi::TensorView token_indx,
#if LAOYAO_KDA_OUT_MXFP8
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_sf,
#else
    tvm::ffi::TensorView out,
#endif
    double scale,
    double lower_bound,
    double norm_eps,
    int32_t use_lower_bound,
    int32_t fuse_fb,
    int32_t fuse_onorm,
    int32_t use_deferred,
    int32_t has_token_indx
#if LAOYAO_KDA_OUT_MXFP8
    , int32_t swizzled
#endif
    ) {
  TVM_FFI_ICHECK_EQ(qkv.device().device_type, kDLCUDA);
  const int dev_id = qkv.device().device_id;

  TVM_FFI_ICHECK_EQ(a_log.ndim(), 1);
  TVM_FFI_ICHECK(is_fp32(a_log) && a_log.IsContiguous());
  const int64_t H64 = a_log.size(0);
  TVM_FFI_ICHECK_GE(H64, 1);
  const int64_t d_proj = H64 * 128;
  const int64_t conv_dim = 3 * d_proj;

  TVM_FFI_ICHECK_EQ(state_indices.ndim(), 1);
  TVM_FFI_ICHECK(is_i32(state_indices) && state_indices.IsContiguous());
  const int64_t B64 = state_indices.size(0);
  TVM_FFI_ICHECK_GE(B64, 0);

  TVM_FFI_ICHECK_EQ(query_start_loc.ndim(), 1);
  TVM_FFI_ICHECK(is_i32(query_start_loc) && query_start_loc.IsContiguous());
  TVM_FFI_ICHECK_EQ(query_start_loc.size(0), B64 + 1);

  TVM_FFI_ICHECK_EQ(record_rows.ndim(), 1);
  TVM_FFI_ICHECK(is_i32(record_rows) && record_rows.IsContiguous());
  TVM_FFI_ICHECK_EQ(record_rows.size(0), B64);

  TVM_FFI_ICHECK_EQ(qkv.ndim(), 2);
  TVM_FFI_ICHECK(is_bf16(qkv) && qkv.stride(1) == 1 && qkv.size(1) == conv_dim);
  const int64_t T64 = qkv.size(0);
  TVM_FFI_ICHECK_GE(T64, 0);

  TVM_FFI_ICHECK_EQ(raw_beta.ndim(), 2);
  TVM_FFI_ICHECK(is_bf16(raw_beta) && raw_beta.stride(1) == 1);
  TVM_FFI_ICHECK_EQ(raw_beta.size(0), T64);
  TVM_FFI_ICHECK_EQ(raw_beta.size(1), H64);

  TVM_FFI_ICHECK(is_fp32(conv_weight) && conv_weight.IsContiguous());
  TVM_FFI_ICHECK_EQ(conv_weight.numel(), conv_dim * 4);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(conv_weight.data_ptr()) & 15u, 0u)
      << "conv_weight must be 16-byte aligned";

  TVM_FFI_ICHECK(is_fp32(dt_bias) && dt_bias.IsContiguous());
  TVM_FFI_ICHECK_EQ(dt_bias.numel(), d_proj);

  TVM_FFI_ICHECK_EQ(conv_state.ndim(), 3);
  TVM_FFI_ICHECK_GE(conv_state.size(0), 1);
  const bool conv_fp32 = is_fp32(conv_state);
  TVM_FFI_ICHECK(conv_fp32 || is_bf16(conv_state));
  int64_t conv_stride_slot = conv_state.stride(0);
  int64_t conv_stride_dim = 0;
  int64_t conv_stride_tap = 0;
  int64_t conv_state_len = 0;
  if (conv_state.size(1) == conv_dim) {
    conv_stride_dim = conv_state.stride(1);
    conv_stride_tap = conv_state.stride(2);
    conv_state_len = conv_state.size(2);
  } else {
    TVM_FFI_ICHECK_EQ(conv_state.size(2), conv_dim);
    conv_stride_tap = conv_state.stride(1);
    conv_stride_dim = conv_state.stride(2);
    conv_state_len = conv_state.size(1);
  }

  TVM_FFI_ICHECK_EQ(ssm_state.ndim(), 4);
  TVM_FFI_ICHECK_GE(ssm_state.size(0), 1);
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK(is_bf16(ssm_state)) << "kda_recoverssm_verify[bf16] requires bf16 ssm_state";
  } else {
    TVM_FFI_ICHECK(is_fp32(ssm_state)) << "kda_recoverssm_verify[fp32] requires fp32 ssm_state";
  }
  TVM_FFI_ICHECK_EQ(ssm_state.size(1), H64);
  TVM_FFI_ICHECK_EQ(ssm_state.size(2), 128);
  TVM_FFI_ICHECK_EQ(ssm_state.size(3), 128);
  TVM_FFI_ICHECK_EQ(ssm_state.stride(2), 128);
  TVM_FFI_ICHECK_EQ(ssm_state.stride(3), 1);

  TVM_FFI_ICHECK_EQ(correction_cache.ndim(), 4);
  TVM_FFI_ICHECK(is_fp32(correction_cache) && correction_cache.stride(3) == 1);
  TVM_FFI_ICHECK_EQ(correction_cache.size(1), H64);
  TVM_FFI_ICHECK_EQ(correction_cache.size(3), 128);
  const int64_t max_Q64 = correction_cache.size(2);
  TVM_FFI_ICHECK_GE(max_Q64, 1);
  TVM_FFI_ICHECK_LE(max_Q64, 8);
  TVM_FFI_ICHECK_GE(conv_state_len, max_Q64 + 2);

  TVM_FFI_ICHECK_EQ(key_gate_cache.ndim(), 4);
  TVM_FFI_ICHECK(is_bf16(key_gate_cache) && key_gate_cache.stride(3) == 1);
  TVM_FFI_ICHECK_EQ(key_gate_cache.size(1), H64);
  TVM_FFI_ICHECK_EQ(key_gate_cache.size(2), max_Q64);
  TVM_FFI_ICHECK_EQ(key_gate_cache.size(3), 256);

#if LAOYAO_KDA_OUT_MXFP8
  TVM_FFI_ICHECK(is_u8(out_q) && out_q.IsContiguous());
  TVM_FFI_ICHECK_EQ(out_q.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_q.size(0), T64);
  TVM_FFI_ICHECK_EQ(out_q.size(1), d_proj);
  TVM_FFI_ICHECK(is_u8(out_sf) && out_sf.IsContiguous());
  if (swizzled != 0) {
    const int64_t padded_T = ((T64 + 127) / 128) * 128;
    TVM_FFI_ICHECK_EQ(out_sf.numel(), padded_T * H64 * 4);
  } else {
    TVM_FFI_ICHECK_EQ(out_sf.ndim(), 2);
    TVM_FFI_ICHECK_EQ(out_sf.size(0), T64);
    TVM_FFI_ICHECK_EQ(out_sf.size(1), H64 * 4);
  }
#else
  TVM_FFI_ICHECK(is_bf16(out));
  if (out.ndim() == 3) {
    TVM_FFI_ICHECK_EQ(out.size(0), T64);
    TVM_FFI_ICHECK_EQ(out.size(1), H64);
    TVM_FFI_ICHECK_EQ(out.size(2), 128);
    TVM_FFI_ICHECK_EQ(out.stride(1), 128);
    TVM_FFI_ICHECK_EQ(out.stride(2), 1);
  } else {
    TVM_FFI_ICHECK_EQ(out.ndim(), 2);
    TVM_FFI_ICHECK_EQ(out.size(0), T64);
    TVM_FFI_ICHECK_EQ(out.size(1), d_proj);
    TVM_FFI_ICHECK_EQ(out.stride(1), 1);
  }
#endif

  TVM_FFI_ICHECK(is_bf16(raw_g_or_fa));
  if (fuse_fb != 0) {
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 2);
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), T64);
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), 128);
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 1);
    TVM_FFI_ICHECK_EQ(f_b_weight.ndim(), 2);
    TVM_FFI_ICHECK(is_bf16(f_b_weight) && f_b_weight.IsContiguous());
    TVM_FFI_ICHECK_EQ(f_b_weight.size(0), d_proj);
    TVM_FFI_ICHECK_EQ(f_b_weight.size(1), 128);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(f_b_weight.data_ptr()) & 15u, 0u)
        << "f_b_weight must be 16-byte aligned";
  } else {
    if (raw_g_or_fa.ndim() == 3) {
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), T64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), H64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(2), 128);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 128);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(2), 1);
    } else {
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 2);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), T64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), d_proj);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 1);
    }
  }

  bool norm_w_fp32 = false;
  int64_t ogate_row_stride = 0;
  if (fuse_onorm != 0) {
    TVM_FFI_ICHECK(is_bf16(o_gate));
    if (o_gate.ndim() == 3) {
      TVM_FFI_ICHECK_EQ(o_gate.size(0), T64);
      TVM_FFI_ICHECK_EQ(o_gate.size(1), H64);
      TVM_FFI_ICHECK_EQ(o_gate.size(2), 128);
      TVM_FFI_ICHECK_EQ(o_gate.stride(1), 128);
      TVM_FFI_ICHECK_EQ(o_gate.stride(2), 1);
    } else {
      TVM_FFI_ICHECK_EQ(o_gate.ndim(), 2);
      TVM_FFI_ICHECK_EQ(o_gate.size(0), T64);
      TVM_FFI_ICHECK_EQ(o_gate.size(1), d_proj);
      TVM_FFI_ICHECK_EQ(o_gate.stride(1), 1);
    }
    ogate_row_stride = o_gate.stride(0);
    TVM_FFI_ICHECK_EQ(norm_weight.ndim(), 1);
    TVM_FFI_ICHECK_EQ(norm_weight.size(0), 128);
    TVM_FFI_ICHECK(norm_weight.IsContiguous());
    norm_w_fp32 = is_fp32(norm_weight);
    TVM_FFI_ICHECK(norm_w_fp32 || is_bf16(norm_weight));
  }

  if (use_deferred != 0) {
    TVM_FFI_ICHECK_EQ(pending_accepted.ndim(), 1);
    TVM_FFI_ICHECK(is_i32(pending_accepted) && pending_accepted.IsContiguous());
  }

  bool token_indx_i64 = false;
  int64_t token_indx_len = 0;
  if (has_token_indx != 0) {
    TVM_FFI_ICHECK_EQ(token_indx.ndim(), 1);
    TVM_FFI_ICHECK(token_indx.IsContiguous());
    token_indx_i64 = is_i64(token_indx);
    TVM_FFI_ICHECK(token_indx_i64 || is_i32(token_indx))
        << "token_indx must be int32 or int64";
    token_indx_len = token_indx.size(0);
    TVM_FFI_ICHECK_LE(token_indx_len, T64);
  }

  if (T64 == 0) {
    return;
  }
#if LAOYAO_KDA_OUT_MXFP8
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out_q.data_ptr()) & 15u, 0u)
      << "out_q must be 16-byte aligned";
  if (swizzled != 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out_sf.data_ptr()) & 15u, 0u)
        << "swizzled out_sf must be 16-byte aligned";
  }
#endif
  if (B64 == 0) {
#if LAOYAO_KDA_OUT_MXFP8
    const bool need_idx_zero = (has_token_indx != 0 && token_indx_len > 0);
    const bool need_swz_pad = (swizzled != 0 && (T64 & 127) != 0);
    if (need_idx_zero || need_swz_pad) {
      tvm::ffi::CUDADeviceGuard guard(dev_id);
      cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
      const uint32_t sm_count = get_sm_count_cached(dev_id);
      VerifyParams zp{};
      zp.out_q = static_cast<uint8_t*>(out_q.data_ptr());
      zp.out_sf = static_cast<uint8_t*>(out_sf.data_ptr());
      zp.token_indx = need_idx_zero ? token_indx.data_ptr() : nullptr;
      zp.token_indx_is_i64 = token_indx_i64 ? 1u : 0u;
      zp.token_indx_len = need_idx_zero ? static_cast<uint32_t>(token_indx_len) : 0u;
      zp.H = static_cast<uint32_t>(H64);
      zp.T = static_cast<uint32_t>(T64);
      zp.swizzled = (swizzled != 0) ? 1u : 0u;
      const uint32_t pad_items = zp.token_indx_len * zp.H;
      const uint32_t work = (pad_items > zp.H) ? pad_items : zp.H;
      const uint32_t max_grid = sm_count * 4u;
      const uint32_t grid_x = (work < max_grid) ? work : max_grid;
      kda_verify_zero_indexed_rows_kernel<<<grid_x, 128u, 0u, stream>>>(zp);
      TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    }
#else
    if (has_token_indx != 0 && token_indx_len > 0) {
      tvm::ffi::CUDADeviceGuard guard(dev_id);
      cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
      const uint32_t sm_count = get_sm_count_cached(dev_id);
      VerifyParams zp{};
      zp.out = static_cast<__nv_bfloat16*>(out.data_ptr());
      zp.out_row_stride = out.stride(0);
      zp.token_indx = token_indx.data_ptr();
      zp.token_indx_is_i64 = token_indx_i64 ? 1u : 0u;
      zp.token_indx_len = static_cast<uint32_t>(token_indx_len);
      zp.H = static_cast<uint32_t>(H64);
      const uint32_t pad_items = zp.token_indx_len * zp.H;
      const uint32_t max_grid = sm_count * 4u;
      const uint32_t grid_x = (pad_items < max_grid) ? pad_items : max_grid;
      kda_verify_zero_indexed_rows_kernel<<<grid_x, 128u, 0u, stream>>>(zp);
      TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    }
#endif
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) & 15u, 0u)
      << "ssm_state base pointer must be 16-byte aligned";
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK_EQ(ssm_state.stride(0) & 7, 0) << "bf16 ssm_state stride(0) must be a multiple of 8";
    TVM_FFI_ICHECK_EQ(ssm_state.stride(1) & 7, 0) << "bf16 ssm_state stride(1) must be a multiple of 8";
  } else {
    TVM_FFI_ICHECK_EQ(ssm_state.stride(0) & 3, 0) << "fp32 ssm_state stride(0) must be a multiple of 4";
    TVM_FFI_ICHECK_EQ(ssm_state.stride(1) & 3, 0) << "fp32 ssm_state stride(1) must be a multiple of 4";
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  VerifyParams p{};
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.raw_g_or_fa = static_cast<const __nv_bfloat16*>(raw_g_or_fa.data_ptr());
  p.f_b_weight = static_cast<const __nv_bfloat16*>(f_b_weight.data_ptr());
  p.raw_beta = static_cast<const __nv_bfloat16*>(raw_beta.data_ptr());
  p.o_gate = static_cast<const __nv_bfloat16*>(o_gate.data_ptr());
  p.conv_weight = static_cast<const float*>(conv_weight.data_ptr());
  p.a_log = static_cast<const float*>(a_log.data_ptr());
  p.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
  p.norm_weight = norm_weight.data_ptr();
  p.conv_state = conv_state.data_ptr();
  p.ssm_state = ssm_state.data_ptr();
  p.state_indices = static_cast<const int32_t*>(state_indices.data_ptr());
  p.query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr());
  p.record_rows = static_cast<const int32_t*>(record_rows.data_ptr());
  p.pending_accepted = static_cast<const int32_t*>(pending_accepted.data_ptr());
  p.token_indx = (has_token_indx != 0) ? token_indx.data_ptr() : nullptr;
  p.correction_cache = static_cast<float*>(correction_cache.data_ptr());
  p.key_gate_cache = static_cast<__nv_bfloat16*>(key_gate_cache.data_ptr());
#if LAOYAO_KDA_OUT_MXFP8
  p.out_q = static_cast<uint8_t*>(out_q.data_ptr());
  p.out_sf = static_cast<uint8_t*>(out_sf.data_ptr());
#else
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
#endif

  p.qkv_row_stride = qkv.stride(0);
  p.g_row_stride = raw_g_or_fa.stride(0);
  p.beta_row_stride = raw_beta.stride(0);
  p.ogate_row_stride = ogate_row_stride;
#if !LAOYAO_KDA_OUT_MXFP8
  p.out_row_stride = out.stride(0);
#endif

  p.conv_stride_slot = conv_stride_slot;
  p.conv_stride_dim = conv_stride_dim;
  p.conv_stride_tap = conv_stride_tap;

  p.ssm_stride_slot = ssm_state.stride(0);
  p.ssm_stride_head = ssm_state.stride(1);

  p.corr_stride_req = correction_cache.stride(0);
  p.corr_stride_head = correction_cache.stride(1);
  p.corr_stride_pos = correction_cache.stride(2);

  p.kg_stride_req = key_gate_cache.stride(0);
  p.kg_stride_head = key_gate_cache.stride(1);
  p.kg_stride_pos = key_gate_cache.stride(2);

  p.B = static_cast<uint32_t>(B64);
  p.H = static_cast<uint32_t>(H64);
#if LAOYAO_KDA_OUT_MXFP8
  p.T = static_cast<uint32_t>(T64);
  p.swizzled = (swizzled != 0) ? 1u : 0u;
#endif
  p.max_Q = static_cast<uint32_t>(max_Q64);
  p.conv_state_len = static_cast<uint32_t>(conv_state_len);
  p.scale = static_cast<float>(scale);
  p.lower_bound = static_cast<float>(lower_bound);
  p.norm_eps = static_cast<float>(norm_eps);

  p.use_lower_bound = (use_lower_bound != 0) ? 1u : 0u;
  p.fuse_fb = (fuse_fb != 0) ? 1u : 0u;
  p.fuse_onorm = (fuse_onorm != 0) ? 1u : 0u;
  p.conv_is_fp32 = conv_fp32 ? 1u : 0u;
  p.norm_w_is_fp32 = norm_w_fp32 ? 1u : 0u;
  p.fa_aligned_8b =
      (((reinterpret_cast<uintptr_t>(raw_g_or_fa.data_ptr()) & 7u) == 0u) && ((raw_g_or_fa.stride(0) & 3) == 0))
          ? 1u : 0u;
  p.token_indx_is_i64 = token_indx_i64 ? 1u : 0u;
  p.token_indx_len = static_cast<uint32_t>(token_indx_len);
  p.sm_count = sm_count;

  const int64_t conv_elem_bytes = conv_fp32 ? 4 : 2;
  const bool qkv_16b =
      ((reinterpret_cast<uintptr_t>(qkv.data_ptr()) & 15u) == 0u) && ((qkv.stride(0) & 7) == 0);
  const bool g_16b =
      ((reinterpret_cast<uintptr_t>(raw_g_or_fa.data_ptr()) & 15u) == 0u) && ((raw_g_or_fa.stride(0) & 7) == 0);
  const bool conv_ds_16b =
      (conv_stride_tap == 1) && (conv_stride_dim == conv_state_len) &&
      ((reinterpret_cast<uintptr_t>(conv_state.data_ptr()) & 15u) == 0u) &&
      (((conv_stride_slot * conv_elem_bytes) & 15) == 0);
  const bool conv_sd_16b =
      (conv_stride_dim == 1) &&
      ((reinterpret_cast<uintptr_t>(conv_state.data_ptr()) & 15u) == 0u) &&
      (((conv_stride_slot * conv_elem_bytes) & 15) == 0) &&
      (((conv_stride_tap * conv_elem_bytes) & 15) == 0);
  p.prefetch_flags = (qkv_16b ? 1u : 0u) | (g_16b ? 2u : 0u) | (conv_sd_16b ? 4u : 0u);

#if LAOYAO_KDA_STATE_BF16
  const CUtensorMap tmap_state = make_tma_state_4d(
      ssm_state.data_ptr(),
      static_cast<uint64_t>(ssm_state.size(0)),
      static_cast<uint64_t>(H64),
      static_cast<uint64_t>(ssm_state.stride(1)),
      static_cast<uint64_t>(ssm_state.stride(0)));
  const bool og_16b =
      (fuse_onorm == 0) ||
      (((reinterpret_cast<uintptr_t>(o_gate.data_ptr()) & 15u) == 0u) && ((ogate_row_stride & 7) == 0));
  const bool rec_16b =
      (use_deferred == 0) ||
      (((reinterpret_cast<uintptr_t>(key_gate_cache.data_ptr()) & 15u) == 0u) &&
       ((key_gate_cache.stride(0) & 7) == 0) &&
       ((key_gate_cache.stride(1) & 7) == 0) &&
       ((key_gate_cache.stride(2) & 7) == 0) &&
       ((reinterpret_cast<uintptr_t>(correction_cache.data_ptr()) & 15u) == 0u) &&
       ((correction_cache.stride(0) & 3) == 0) &&
       ((correction_cache.stride(1) & 3) == 0) &&
       ((correction_cache.stride(2) & 3) == 0));
  const bool bounded_bf16_conv =
      (!conv_fp32) &&
      (use_lower_bound != 0) && (lower_bound >= -10.0) &&
      (lower_bound * static_cast<double>(max_Q64) >= -50.0);
  const bool std_fast = (use_deferred == 0) && bounded_bf16_conv && (fuse_fb == 0) && (fuse_onorm == 0);
  const bool dt_16b = ((reinterpret_cast<uintptr_t>(dt_bias.data_ptr()) & 15u) == 0u);
  const bool fb_32b = (fuse_fb == 0) || ((reinterpret_cast<uintptr_t>(f_b_weight.data_ptr()) & 31u) == 0u);
  const bool use_ds_ws =
      bounded_bf16_conv && conv_ds_16b && qkv_16b && g_16b && og_16b && dt_16b && fb_32b && rec_16b;
  auto dispatch = [&](auto q_tag, auto def_tag, auto idx_tag) {
    constexpr uint32_t kQ = decltype(q_tag)::value;
    constexpr bool kDef = decltype(def_tag)::value;
    constexpr bool kIdx = decltype(idx_tag)::value;
    if (use_ds_ws) {
      if (fuse_fb != 0) {
        if (fuse_onorm != 0) {
          launch_bf16_ds_ws_impl<kQ, kIdx, true, true, kDef>(tmap_state, p, sm_count, dev_id, stream);
        } else {
          launch_bf16_ds_ws_impl<kQ, kIdx, true, false, kDef>(tmap_state, p, sm_count, dev_id, stream);
        }
      } else {
        if (fuse_onorm != 0) {
          launch_bf16_ds_ws_impl<kQ, kIdx, false, true, kDef>(tmap_state, p, sm_count, dev_id, stream);
        } else {
          launch_bf16_ds_ws_impl<kQ, kIdx, false, false, kDef>(tmap_state, p, sm_count, dev_id, stream);
        }
      }
      return;
    }
    if constexpr (!kDef) {
      if (std_fast) {
        launch_bf16_impl<kQ, false, true, kIdx>(tmap_state, p, sm_count, dev_id, stream);
        return;
      }
    }
    launch_bf16_impl<kQ, kDef, false, kIdx>(tmap_state, p, sm_count, dev_id, stream);
  };
#else
  const bool og_16b =
      (fuse_onorm == 0) ||
      (((reinterpret_cast<uintptr_t>(o_gate.data_ptr()) & 15u) == 0u) && ((ogate_row_stride & 7) == 0));
  const bool rec_16b =
      (use_deferred == 0) ||
      (((reinterpret_cast<uintptr_t>(key_gate_cache.data_ptr()) & 15u) == 0u) &&
       ((key_gate_cache.stride(0) & 7) == 0) &&
       ((key_gate_cache.stride(1) & 7) == 0) &&
       ((key_gate_cache.stride(2) & 7) == 0) &&
       ((reinterpret_cast<uintptr_t>(correction_cache.data_ptr()) & 15u) == 0u) &&
       ((correction_cache.stride(0) & 3) == 0) &&
       ((correction_cache.stride(1) & 3) == 0) &&
       ((correction_cache.stride(2) & 3) == 0));
  const bool ws_aligned = (conv_ds_16b || conv_sd_16b) && qkv_16b && g_16b && og_16b && rec_16b;
  auto dispatch = [&](auto q_tag, auto def_tag, auto idx_tag) {
    dispatch_fp32_impl<decltype(q_tag)::value, decltype(def_tag)::value, decltype(idx_tag)::value>(
        p, ws_aligned, sm_count, dev_id, stream);
  };
#endif

  auto dispatch_idx = [&](auto q_tag, auto def_tag) {
    if (has_token_indx != 0) {
      dispatch(q_tag, def_tag, std::true_type{});
    } else {
      dispatch(q_tag, def_tag, std::false_type{});
    }
  };

  auto dispatch_def = [&](auto q_tag) {
    if (use_deferred != 0) {
      dispatch_idx(q_tag, std::true_type{});
    } else {
      dispatch_idx(q_tag, std::false_type{});
    }
  };

  if (max_Q64 == 1) {
    dispatch_def(std::integral_constant<uint32_t, 1u>{});
  } else if (max_Q64 == 2) {
    dispatch_def(std::integral_constant<uint32_t, 2u>{});
  } else if (max_Q64 <= 4) {
    dispatch_def(std::integral_constant<uint32_t, 4u>{});
  } else if (max_Q64 == 5) {
    dispatch_def(std::integral_constant<uint32_t, 5u>{});
  } else if (max_Q64 == 6) {
    dispatch_def(std::integral_constant<uint32_t, 6u>{});
  } else {
    dispatch_def(std::integral_constant<uint32_t, 8u>{});
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaRecoverSsmVerify);
