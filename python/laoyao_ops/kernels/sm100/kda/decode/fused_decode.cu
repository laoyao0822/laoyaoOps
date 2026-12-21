// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Fused 1-Step KDA Decode (`kda_fused_decode`):
//   Fuses in ONE kernel launch:
//     [optional f_b_proj via mma.sync.m16n8k16] + depthwise causal conv1d (d_conv=4, SiLU)
//     + KDA log-decay gate (bounded or unbounded) + beta sigmoid + Q/K L2Norm (eps=1e-6)
//     + 1-step delta-rule recurrence + sigmoid-gated RMSNorm (norm_before_gate=True)
//
// Unified zero-repack contract:
//   - conv_weight : [3*H*128, 4] FP32 compact (shared with Prefill/Verify; 1 float4 load/channel)
//   - norm_weight : [128] BF16 or FP32 (runtime dtype)
//   - conv_state  : [num_slots, 3*H*128, state_len] BF16 or FP32, dynamic strides (SD stride(1)==1 & DS stride(2)==1)
//   - ssm_state   : [num_slots, H, 128, 128] FP32 (LAOYAO_KDA_STATE_BF16=0) or BF16 (LAOYAO_KDA_STATE_BF16=1)
//   - Dual-slot zero-copy COW & slot-0 padding sink:
//       out_slot <= 0 -> zero out[b, h, :] and skip all conv_state / ssm_state reads & writes.
//       use_init = (in_slot > 0) && (!use_has_init || has_initial_state[b] != 0)
//       use_init ? read from in_slot (read-only if in_slot != out_slot) : zero initial state; write to out_slot.
//
// Zero shape whitelists (100% general dynamic for arbitrary B >= 0, H >= 1, K = V = 128, d_conv = 4):
//   Dynamic multi-regime dispatch selected purely from (B, H, sm_count):
//     1. Low concurrency   : Hardware Thread-Block Cluster-Split
//                              - cluster=8 / 4 (register-resident state, 4-chain parallel MMA, publish-before-store)
//                              - cluster=2     (SMEM-staged state & f_b_weight, 16 lanes/row, 4 CTAs/SM, evict_first)
//     2. Mid concurrency   : 1-CTA-per-head Chunked Wide (256 threads, 3 CTAs/SM, double-buffered 32-row cp.async.bulk)
//     3. High concurrency  : Persistent Warp-Specialized (1 CTA/SM, 512 threads, <= 125 regs / 0 spills, multi-buffered
//                            bulk state pages 2x64KiB FP32 / 4x32KiB BF16, strided (b, h) walk with 2 alternating Prep
//                            warpgroups, SMEM-staged f_a, f32x2 vector math)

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
using StateT = std::conditional_t<kStateBf16, __nv_bfloat16, float>;

constexpr uint32_t kDim = 128;
constexpr uint32_t kPageElems = kDim * kDim;
constexpr uint32_t kPageBytes = kPageElems * sizeof(StateT);
constexpr uint32_t kMaxCachedDevices = 64;
constexpr float kL2NormEps = 1.0e-6f;

// ---------------------------------------------------------------------------
// Kernel Parameter Struct
// ---------------------------------------------------------------------------

struct KdaDecodeParams {
  const __nv_bfloat16* qkv;
  const __nv_bfloat16* raw_g_or_fa;
  const __nv_bfloat16* f_b_weight;
  const __nv_bfloat16* raw_beta;
  const __nv_bfloat16* o_gate;
  const float4* conv_weight;
  const float* a_log;
  const float* dt_bias;
  const void* norm_weight;
  void* conv_state;
  StateT* ssm_state;
  const int32_t* in_state_indices;
  const int32_t* out_state_indices;
  const uint8_t* has_initial_state;
#if LAOYAO_KDA_OUT_MXFP8
  uint8_t* out_q;
  uint8_t* out_sf;
#else
  __nv_bfloat16* out;
#endif

  int64_t qkv_row_stride;
  int64_t g_row_stride;
  int64_t g_head_stride;
  int64_t beta_row_stride;
  int64_t og_row_stride;
  int64_t og_head_stride;
#if !LAOYAO_KDA_OUT_MXFP8
  int64_t out_row_stride;
  int64_t out_head_stride;
#endif
  int64_t conv_slot_stride;
  int64_t conv_ch_stride;
  int64_t conv_tap_stride;
  int64_t ssm_slot_stride;

  uint32_t B;
  uint32_t H;
  float scale;
  float lower_bound;
  float norm_eps;
  uint8_t use_lower_bound;
  uint8_t use_has_init;
  uint8_t conv_is_fp32;
  uint8_t nw_is_fp32;
  uint8_t fa_aligned_16;
#if LAOYAO_KDA_OUT_MXFP8
  uint8_t swizzled;
#endif
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX & Device Math Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ float exp_fast(float x) {
  float y;
  asm("{\n\t"
      ".reg .f32 t;\n\t"
      "mul.f32 t, %1, 0f3FB8AA3B;\n\t"
      "ex2.approx.ftz.f32 %0, t;\n\t"
      "}"
      : "=f"(y)
      : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_fast(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rsqrt_fast(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_fast(float x) {
  return rcp_fast(1.0f + exp_fast(-x));
}

__device__ __forceinline__ float silu_fast(float x) {
  return x * sigmoid_fast(x);
}

__device__ __forceinline__ float compute_decay(
    float a_exp, float raw_g, float dt, float lower_bound, uint8_t use_lower_bound) {
  const float s = raw_g + dt;
  float g;
  if (use_lower_bound) {
    g = lower_bound * sigmoid_fast(a_exp * s);
  } else {
    const float sp = (s > 20.0f) ? s : log1pf(exp_fast(s));
    g = -a_exp * sp;
  }
  return exp_fast(g);
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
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
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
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
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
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
#else
  return make_float2(a.x + b.x, a.y + b.y);
#endif
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
  float lo, hi;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(lo), "=f"(hi) : "r"(w));
  return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  float out;
  uint32_t u = static_cast<uint32_t>(bits);
  asm("shl.b32 %0, %1, 16;" : "=f"(out) : "r"(u));
  return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint4 ld_nc_u32x4(const void* ptr) {
  uint4 v;
  asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_nc_f32x4(const void* ptr) {
  float4 v;
  asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_u32x4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_cg_f32x4(const void* ptr) {
  float4 v;
  asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_cg_u32x4(const void* ptr) {
  uint4 v;
  asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ void st_global_f32x4(void* ptr, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_global_u32x4(void* ptr, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_evict_f32x4_pol(void* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
               : "memory");
#else
  *reinterpret_cast<float4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_evict_u32x4_pol(void* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(to_shared(smem_dst)), "l"(gmem_src)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(to_shared(bar)), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void mbar_init_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void drain_reg_f32x2_8(const float2 h[8]) {
  asm volatile("" :: "f"(h[0].x), "f"(h[1].y), "f"(h[2].x), "f"(h[3].y),
                     "f"(h[4].x), "f"(h[5].y), "f"(h[6].x), "f"(h[7].y)
               : "memory");
}

__device__ __forceinline__ void fence_async_shared_cta() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_async_shared_read_drain(const float2 h[8]) {
  // Drain generic-proxy LDS.128 register scoreboard BEFORE BAR.SYNC.DEFER_BLOCKING / mbarrier.arrive
  // so a subsequent async-proxy cp.async.bulk cannot overwrite SMEM while LDS.128 is still in flight!
  drain_reg_f32x2_8(h);
  fence_async_shared_cta();
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(to_shared(bar)) : "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(tx_bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cta(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(tx_bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t addr = to_shared(bar);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra LAB_WAIT_CTA_%=;\n\t"
      "}"
      :: "r"(addr), "r"(phase) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t addr = to_shared(bar);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT_CL_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra LAB_WAIT_CL_%=;\n\t"
      "}"
      :: "r"(addr), "r"(phase) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_bulk_evict(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t dst_addr = to_shared(smem_dst);
  uint32_t bar_addr = to_shared(mbar);
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(bar_addr), "l"(pol)
      : "memory");
#endif
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void dsmem_st_async_f32(
    float* local_dst, float val, uint64_t* local_bar, uint32_t dst_cta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t dst_addr = to_shared(local_dst);
  uint32_t bar_addr = to_shared(local_bar);
  uint32_t bits = __float_as_uint(val);
  asm volatile(
      "{\n\t"
      ".reg .b32 rdst, rbar;\n\t"
      "mapa.shared::cluster.u32 rdst, %0, %3;\n\t"
      "mapa.shared::cluster.u32 rbar, %2, %3;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [rdst], %1, [rbar];\n\t"
      "}"
      :: "r"(dst_addr), "r"(bits), "r"(bar_addr), "r"(dst_cta) : "memory");
#endif
}

__device__ __forceinline__ void dsmem_st_async_f32x4(
    float* local_dst, float4 val, uint64_t* local_bar, uint32_t dst_cta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t dst_addr = to_shared(local_dst);
  uint32_t bar_addr = to_shared(local_bar);
  uint32_t b0 = __float_as_uint(val.x);
  uint32_t b1 = __float_as_uint(val.y);
  uint32_t b2 = __float_as_uint(val.z);
  uint32_t b3 = __float_as_uint(val.w);
  asm volatile(
      "{\n\t"
      ".reg .b32 rdst, rbar;\n\t"
      "mapa.shared::cluster.u32 rdst, %0, %6;\n\t"
      "mapa.shared::cluster.u32 rbar, %5, %6;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
      "[rdst], {%1, %2, %3, %4}, [rbar];\n\t"
      "}"
      :: "r"(dst_addr), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bar_addr), "r"(dst_cta) : "memory");
#endif
}

template <uint32_t kBarId, uint32_t kCount>
__device__ __forceinline__ void named_bar_sync() {
  asm volatile("bar.sync %0, %1;" :: "n"(kBarId), "n"(kCount) : "memory");
}

__device__ __forceinline__ void named_bar_sync_dyn(uint32_t bar_id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float reduce8_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float reduce8_4rows(float p0, float p1, float p2, float p3, uint32_t lane_in) {
  const bool u4 = (lane_in & 4u) != 0u;
  const float a0 = (u4 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, u4 ? p0 : p2, 4);
  const float a1 = (u4 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, u4 ? p1 : p3, 4);
  const bool u2 = (lane_in & 2u) != 0u;
  const float b = (u2 ? a1 : a0) + __shfl_xor_sync(0xFFFFFFFFu, u2 ? a0 : a1, 2);
  return b + __shfl_xor_sync(0xFFFFFFFFu, b, 1);
}

__device__ __forceinline__ void reduce8_2rows(float p0, float p1, float& out0, float& out1, uint32_t lane) {
  const uint32_t lane_in = lane & 7u;
  const bool u4 = (lane_in & 4u) != 0u;
  float a = (u4 ? p1 : p0) + __shfl_xor_sync(0xFFFFFFFFu, u4 ? p0 : p1, 4);
  a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
  a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
  const uint32_t base = lane & ~7u;
  out0 = __shfl_sync(0xFFFFFFFFu, a, base);
  out1 = __shfl_sync(0xFFFFFFFFu, a, base | 4u);
}

__device__ __forceinline__ float load_norm_weight(const KdaDecodeParams& p, uint32_t d) {
  if (p.nw_is_fp32) {
    return __ldg(static_cast<const float*>(p.norm_weight) + d);
  }
  return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(p.norm_weight) + d));
}

#if LAOYAO_KDA_OUT_MXFP8
// ---------------------------------------------------------------------------
// Direct OCP MXFP8 (1x32 E4M3FN + UE8M0 RCEIL, SWIZZLE_32_4_4 / linear) Epilogue
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ float abs_f32_nan0(float x) {
  float r;
  asm("{ .reg .f32 a; abs.f32 a, %1; max.f32 %0, a, 0f00000000; }" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float warp_reduce_amax_32(float y) {
  const float a = abs_f32_nan0(y);
  uint32_t m;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(__float_as_uint(a)));
  return __uint_as_float(m);
}

// Exact bit-level OCP MXFP8 UE8M0 RCEIL scale byte sf in [0, 254] & inv_scale = 2^(127 - sf)
// via Blackwell SM100/SM103 native cvt.rp.satfinite.ue8m0x2.f32 + cvt.rn.bf16x2.ue8m0x2.
__device__ __forceinline__ void compute_mxfp8_scale(float amax, uint32_t& sf, float& inv_scale) {
  asm("{ .reg .f32 norm; "
      ".reg .b16 ue2, inv_u16; "
      ".reg .b32 bf2, inv_bits; "
      ".reg .u32 s, inv_u32; "
      "mul.rn.f32 norm, %2, 0f3b124925; "
      "cvt.rp.satfinite.ue8m0x2.f32 ue2, norm, norm; "
      "cvt.u32.u16 s, ue2; "
      "and.b32 s, s, 0xff; "
      "sub.u32 inv_u32, 254, s; "
      "cvt.u16.u32 inv_u16, inv_u32; "
      "cvt.rn.bf16x2.ue8m0x2 bf2, inv_u16; "
      "shl.b32 inv_bits, bf2, 16; "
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

__device__ __forceinline__ uint64_t swizzle_d128_head_offset(uint32_t row, uint32_t head, uint32_t H) {
  const uint32_t tile_idx = (row >> 7) * H + head;
  const uint32_t in_tile = ((row & 31u) << 4) | ((row & 96u) >> 3);
  return (static_cast<uint64_t>(tile_idx) << 9) | static_cast<uint64_t>(in_tile);
}

__device__ __forceinline__ void store_d128_head_scale4(
    const KdaDecodeParams& p, uint32_t packed4, uint32_t row, uint32_t head) {
  if (p.swizzled != 0u) {
    st_global_na_u32(p.out_sf + swizzle_d128_head_offset(row, head, p.H), packed4);
  } else {
    uint8_t* sp = p.out_sf + ((static_cast<uint64_t>(row) * p.H + head) << 2);
    if ((reinterpret_cast<uintptr_t>(p.out_sf) & 3u) == 0u) {
      st_global_na_u32(sp, packed4);
    } else {
      st_global_na_u8(sp + 0, packed4 & 0xffu);
      st_global_na_u8(sp + 1, (packed4 >> 8) & 0xffu);
      st_global_na_u8(sp + 2, (packed4 >> 16) & 0xffu);
      st_global_na_u8(sp + 3, (packed4 >> 24) & 0xffu);
    }
  }
}

__device__ __forceinline__ void zero_d128_head_mxfp8(
    const KdaDecodeParams& p, int64_t row, uint32_t head, uint32_t tid128) {
  if (tid128 < 8u) {
    uint8_t* qp = p.out_q + ((row * int64_t(p.H) + int64_t(head)) << 7) + (tid128 << 4);
    st_global_na_u32x4(qp, 0u, 0u, 0u, 0u);
  }
  if (tid128 == 0u) {
    store_d128_head_scale4(p, 0u, static_cast<uint32_t>(row), head);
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

__device__ __forceinline__ void maybe_zero_swizzled_pad_single_head(
    const KdaDecodeParams& p, uint32_t head, uint32_t tid) {
  if (p.swizzled != 0u && (p.B & 127u) != 0u && tid < 32u) {
    zero_swizzled_pad_head(p.out_sf, head, tid, p.H, p.B >> 7, p.B & 127u);
  }
}

template <uint32_t kBarId>
__device__ __forceinline__ void store_head_mxfp8_128(
    const KdaDecodeParams& p, uint8_t* s_sf4, float y, int64_t row, uint32_t head, uint32_t tid128) {
  const uint32_t w = tid128 >> 5;
  const uint32_t ln = tid128 & 31u;
  const float amax = warp_reduce_amax_32(y);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  uint8_t* q_ptr = p.out_q + ((row * int64_t(p.H) + int64_t(head)) << 7) + tid128;
  st_global_na_u8(q_ptr, scale_cvt_e4m3x1(y, inv_scale));
  if (ln == 0u) {
    s_sf4[w] = static_cast<uint8_t>(sf);
  }
  named_bar_sync<kBarId, 128>();
  if (tid128 == 0u) {
    const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(s_sf4);
    store_d128_head_scale4(p, packed4, static_cast<uint32_t>(row), head);
  }
}
#endif  // LAOYAO_KDA_OUT_MXFP8

__device__ __forceinline__ void load_conv_taps(
    const KdaDecodeParams& p, int32_t in_slot, int64_t ch, bool use_init,
    float& h0, float& h1, float& h2) {
  if (!use_init) {
    h0 = 0.0f;
    h1 = 0.0f;
    h2 = 0.0f;
    return;
  }
  const int64_t base = int64_t(in_slot) * p.conv_slot_stride + ch * p.conv_ch_stride;
  const int64_t ts = p.conv_tap_stride;
  if (p.conv_is_fp32) {
    const float* cs = static_cast<const float*>(p.conv_state);
    h0 = cs[base];
    h1 = cs[base + ts];
    h2 = cs[base + 2 * ts];
  } else {
    const __nv_bfloat16* cs = static_cast<const __nv_bfloat16*>(p.conv_state);
    h0 = __bfloat162float(cs[base]);
    h1 = __bfloat162float(cs[base + ts]);
    h2 = __bfloat162float(cs[base + 2 * ts]);
  }
}

__device__ __forceinline__ void store_conv_taps(
    const KdaDecodeParams& p, int32_t out_slot, int64_t ch, float h1, float h2, __nv_bfloat16 x_cur) {
  const int64_t base = int64_t(out_slot) * p.conv_slot_stride + ch * p.conv_ch_stride;
  const int64_t ts = p.conv_tap_stride;
  if (p.conv_is_fp32) {
    float* cs = static_cast<float*>(p.conv_state);
    cs[base] = h1;
    cs[base + ts] = h2;
    cs[base + 2 * ts] = __bfloat162float(x_cur);
  } else {
    __nv_bfloat16* cs = static_cast<__nv_bfloat16*>(p.conv_state);
    cs[base] = __float2bfloat16(h1);
    cs[base + ts] = __float2bfloat16(h2);
    cs[base + 2 * ts] = x_cur;
  }
}

__device__ __forceinline__ void load_state_row_smem(const StateT* row_ptr, uint32_t lane_in, float2 h[8]) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      const float4 v = *reinterpret_cast<const float4*>(row_ptr + 4u * (lane_in + 8u * c));
      h[2 * c + 0] = make_float2(v.x, v.y);
      h[2 * c + 1] = make_float2(v.z, v.w);
    }
  } else {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + 8u * (lane_in + 8u * c));
      h[4 * c + 0] = unpack_bf16x2(v.x);
      h[4 * c + 1] = unpack_bf16x2(v.y);
      h[4 * c + 2] = unpack_bf16x2(v.z);
      h[4 * c + 3] = unpack_bf16x2(v.w);
    }
  }
}

__device__ __forceinline__ void store_state_row_gmem_plain(StateT* row_ptr, uint32_t lane_in, const float2 h[8]) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      st_global_f32x4(
          row_ptr + 4u * (lane_in + 8u * c),
          make_float4(h[2 * c + 0].x, h[2 * c + 0].y, h[2 * c + 1].x, h[2 * c + 1].y));
    }
  } else {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const uint4 packed = make_uint4(
          pack_bf16x2(h[4 * c + 0].x, h[4 * c + 0].y),
          pack_bf16x2(h[4 * c + 1].x, h[4 * c + 1].y),
          pack_bf16x2(h[4 * c + 2].x, h[4 * c + 2].y),
          pack_bf16x2(h[4 * c + 3].x, h[4 * c + 3].y));
      st_global_u32x4(row_ptr + 8u * (lane_in + 8u * c), packed);
    }
  }
}

__device__ __forceinline__ void store_state_row_gmem_evict(
    StateT* row_ptr, uint32_t lane_in, const float2 h[8], uint64_t pol) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      st_evict_f32x4_pol(
          row_ptr + 4u * (lane_in + 8u * c),
          make_float4(h[2 * c + 0].x, h[2 * c + 0].y, h[2 * c + 1].x, h[2 * c + 1].y),
          pol);
    }
  } else {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const uint4 packed = make_uint4(
          pack_bf16x2(h[4 * c + 0].x, h[4 * c + 0].y),
          pack_bf16x2(h[4 * c + 1].x, h[4 * c + 1].y),
          pack_bf16x2(h[4 * c + 2].x, h[4 * c + 2].y),
          pack_bf16x2(h[4 * c + 3].x, h[4 * c + 3].y));
      st_evict_u32x4_pol(row_ptr + 8u * (lane_in + 8u * c), packed, pol);
    }
  }
}

__device__ __forceinline__ void load_vec16_smem(const float* s_vec, uint32_t lane_in, float2 v[8]) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(s_vec + 4u * (lane_in + 8u * c));
      v[2 * c + 0] = make_float2(x.x, x.y);
      v[2 * c + 1] = make_float2(x.z, x.w);
    }
  } else {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const uint32_t base = 8u * (lane_in + 8u * c);
      const float4 lo = *reinterpret_cast<const float4*>(s_vec + base);
      const float4 hi = *reinterpret_cast<const float4*>(s_vec + base + 4u);
      v[4 * c + 0] = make_float2(lo.x, lo.y);
      v[4 * c + 1] = make_float2(lo.z, lo.w);
      v[4 * c + 2] = make_float2(hi.x, hi.y);
      v[4 * c + 3] = make_float2(hi.z, hi.w);
    }
  }
}

__device__ __forceinline__ void load_vec8_smem_l16(const float* s_vec, uint32_t lane16, float2 v[4]) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(s_vec + 4u * (lane16 + 16u * c));
      v[2 * c + 0] = make_float2(x.x, x.y);
      v[2 * c + 1] = make_float2(x.z, x.w);
    }
  } else {
    const uint32_t base = 8u * lane16;
    const float4 lo = *reinterpret_cast<const float4*>(s_vec + base);
    const float4 hi = *reinterpret_cast<const float4*>(s_vec + base + 4u);
    v[0] = make_float2(lo.x, lo.y);
    v[1] = make_float2(lo.z, lo.w);
    v[2] = make_float2(hi.x, hi.y);
    v[3] = make_float2(hi.z, hi.w);
  }
}

__device__ __forceinline__ void load_state_row_smem_l16(const StateT* row_ptr, uint32_t lane16, float2 h[4]) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      const float4 v = *reinterpret_cast<const float4*>(row_ptr + 4u * (lane16 + 16u * c));
      h[2 * c + 0] = make_float2(v.x, v.y);
      h[2 * c + 1] = make_float2(v.z, v.w);
    }
  } else {
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + 8u * lane16);
    h[0] = unpack_bf16x2(v.x);
    h[1] = unpack_bf16x2(v.y);
    h[2] = unpack_bf16x2(v.z);
    h[3] = unpack_bf16x2(v.w);
  }
}

__device__ __forceinline__ void store_state_row_gmem_l16_evict(
    StateT* row_ptr, uint32_t lane16, const float2 h[4], uint64_t pol) {
  if constexpr (!kStateBf16) {
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
      st_evict_f32x4_pol(
          row_ptr + 4u * (lane16 + 16u * c),
          make_float4(h[2 * c + 0].x, h[2 * c + 0].y, h[2 * c + 1].x, h[2 * c + 1].y),
          pol);
    }
  } else {
    const uint4 packed = make_uint4(
        pack_bf16x2(h[0].x, h[0].y),
        pack_bf16x2(h[1].x, h[1].y),
        pack_bf16x2(h[2].x, h[2].y),
        pack_bf16x2(h[3].x, h[3].y));
    st_evict_u32x4_pol(row_ptr + 8u * lane16, packed, pol);
  }
}

__device__ __forceinline__ void load_vec4_chunk_smem(
    const float* s_vec, uint32_t lane_in, uint32_t c, float2& p0, float2& p1) {
  const uint32_t base = (!kStateBf16)
                            ? (4u * (lane_in + 8u * c))
                            : (8u * (lane_in + 8u * (c >> 1)) + 4u * (c & 1u));
  const float4 x = *reinterpret_cast<const float4*>(s_vec + base);
  p0 = make_float2(x.x, x.y);
  p1 = make_float2(x.z, x.w);
}

__device__ __forceinline__ float compute_sumsq_128_nobar(const float* s_o, uint32_t lane) {
  const uint32_t off = (lane & 7u) * 4u;
  float2 acc0 = make_float2(0.0f, 0.0f);
  float2 acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
  for (uint32_t g = 0; g < 4; ++g) {
    const float4 v = *reinterpret_cast<const float4*>(s_o + g * 32u + off);
    const float2 p0 = make_float2(v.x, v.y);
    const float2 p1 = make_float2(v.z, v.w);
    acc0 = fma_f32x2(p0, p0, acc0);
    acc1 = fma_f32x2(p1, p1, acc1);
  }
  const float2 sum2 = add_f32x2(acc0, acc1);
  return reduce8_sum(sum2.x + sum2.y);
}

__device__ __forceinline__ void load_fa_warp(
    const KdaDecodeParams& p, uint32_t b, uint32_t lane, __nv_bfloat16* s_fa, uint4 fa_chunks[4]) {
  const __nv_bfloat16* fa_row = p.raw_g_or_fa + int64_t(b) * p.g_row_stride;
  const uint32_t quarter = lane & 3u;
  if (p.fa_aligned_16) {
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      fa_chunks[c] = ld_global_u32x4(fa_row + 32u * c + 8u * quarter);
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      s_fa[lane + 32u * i] = fa_row[lane + 32u * i];
    }
    __syncwarp();
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      fa_chunks[c] = *reinterpret_cast<const uint4*>(s_fa + 32u * c + 8u * quarter);
    }
  }
}

__device__ __forceinline__ void run_fb_tile_mma_single(
    const uint4 w_lo[4], const uint4 w_hi[4], const uint4 fa_chunks[4],
    float& out_d0, float& out_d2) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (uint32_t c = 0; c < 4; ++c) {
    mma_m16n8k16_bf16(d0, d1, d2, d3, w_lo[c].x, w_hi[c].x, w_lo[c].y, w_hi[c].y, fa_chunks[c].x, fa_chunks[c].y);
    mma_m16n8k16_bf16(d0, d1, d2, d3, w_lo[c].z, w_hi[c].z, w_lo[c].w, w_hi[c].w, fa_chunks[c].z, fa_chunks[c].w);
  }
  out_d0 = d0;
  out_d2 = d2;
}

__device__ __forceinline__ void run_fb_tile_mma_4chain(
    const uint4 w_lo[4], const uint4 w_hi[4], const uint4 fa_chunks[4],
    float& out_d0, float& out_d2) {
  float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
  float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
  float c2_0 = 0.0f, c2_1 = 0.0f, c2_2 = 0.0f, c2_3 = 0.0f;
  float c3_0 = 0.0f, c3_1 = 0.0f, c3_2 = 0.0f, c3_3 = 0.0f;
  mma_m16n8k16_bf16(c0_0, c0_1, c0_2, c0_3, w_lo[0].x, w_hi[0].x, w_lo[0].y, w_hi[0].y, fa_chunks[0].x, fa_chunks[0].y);
  mma_m16n8k16_bf16(c1_0, c1_1, c1_2, c1_3, w_lo[1].x, w_hi[1].x, w_lo[1].y, w_hi[1].y, fa_chunks[1].x, fa_chunks[1].y);
  mma_m16n8k16_bf16(c2_0, c2_1, c2_2, c2_3, w_lo[2].x, w_hi[2].x, w_lo[2].y, w_hi[2].y, fa_chunks[2].x, fa_chunks[2].y);
  mma_m16n8k16_bf16(c3_0, c3_1, c3_2, c3_3, w_lo[3].x, w_hi[3].x, w_lo[3].y, w_hi[3].y, fa_chunks[3].x, fa_chunks[3].y);
  mma_m16n8k16_bf16(c0_0, c0_1, c0_2, c0_3, w_lo[0].z, w_hi[0].z, w_lo[0].w, w_hi[0].w, fa_chunks[0].z, fa_chunks[0].w);
  mma_m16n8k16_bf16(c1_0, c1_1, c1_2, c1_3, w_lo[1].z, w_hi[1].z, w_lo[1].w, w_hi[1].w, fa_chunks[1].z, fa_chunks[1].w);
  mma_m16n8k16_bf16(c2_0, c2_1, c2_2, c2_3, w_lo[2].z, w_hi[2].z, w_lo[2].w, w_hi[2].w, fa_chunks[2].z, fa_chunks[2].w);
  mma_m16n8k16_bf16(c3_0, c3_1, c3_2, c3_3, w_lo[3].z, w_hi[3].z, w_lo[3].w, w_hi[3].w, fa_chunks[3].z, fa_chunks[3].w);
  out_d0 = (c0_0 + c1_0) + (c2_0 + c3_0);
  out_d2 = (c0_2 + c1_2) + (c2_2 + c3_2);
}

// ---------------------------------------------------------------------------
// Regime 1a: Hardware Cluster-Split Kernel (cluster_size in {4, 8})
//   Zero serialized Cold-L2 weight/tap stalls, 4-chain parallel MMA,
//   publish o via DSMEM before state store, write output before Q/K conv writeback.
// ---------------------------------------------------------------------------

template <uint32_t kCluster, bool kFuseFb>
__global__ __launch_bounds__(kFuseFb ? 160 : 128, 3)
void kda_decode_cluster_kernel(const __grid_constant__ KdaDecodeParams p) {
  static_assert(kCluster == 4 || kCluster == 8);
  constexpr uint32_t kRows = kDim / kCluster;
  constexpr uint32_t kPasses = kRows / 16u;

  const uint32_t partition = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t value_base = partition * kRows;
  const int64_t d_proj = int64_t(p.H) * kDim;

  struct alignas(128) ClusterSmem {
    alignas(16) float s_q[kDim];
    alignas(16) float s_k[kDim];
    alignas(16) float s_decay[kDim];
    alignas(16) float s_v[kRows];
    alignas(16) float s_o[kDim];
    alignas(16) __nv_bfloat16 s_fa[kFuseFb ? kDim : 1];
    float s_red[8];
    float s_beta;
#if LAOYAO_KDA_OUT_MXFP8
    alignas(4) uint8_t s_sf[4];
#endif
    alignas(8) uint64_t out_mbar;
    alignas(8) uint64_t decay_mbar;
  };
  __shared__ ClusterSmem sm;

  // Pre-PDL read-only static weight loads (NO conversions or transcendentals before pdl_wait!)
  float4 wq, wk, wv;
  uint16_t nw_bf_raw = 0u;
  float nw_f_raw = 0.0f;
  float a_log_raw = 0.0f;
  float dt_scalar = 0.0f;
  uint4 fb_lo0[4], fb_hi0[4];
  uint4 fb_lo1[4], fb_hi1[4];

  if constexpr (kFuseFb) {
    if (tid >= 128u) {
      const uint32_t group = lane >> 2;
      const uint32_t quarter = lane & 3u;
      a_log_raw = __ldg(p.a_log + h);
      const uint32_t f0 = (kCluster == 8)
                              ? (((quarter & 1u) << 3) | group)
                              : (((quarter >> 1) << 4) | ((quarter & 1u) << 3) | group);
      dt_scalar = __ldg(p.dt_bias + int64_t(h) * kDim + value_base + f0);
      const int64_t row0 = int64_t(h * kDim + value_base + group) * kDim;
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t col = 32u * c + 8u * quarter;
        fb_lo0[c] = ld_nc_u32x4(p.f_b_weight + row0 + col);
        fb_hi0[c] = ld_nc_u32x4(p.f_b_weight + row0 + 8 * kDim + col);
      }
      if constexpr (kCluster == 4) {
        const int64_t row1 = int64_t(h * kDim + value_base + 16u + group) * kDim;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t col = 32u * c + 8u * quarter;
          fb_lo1[c] = ld_nc_u32x4(p.f_b_weight + row1 + col);
          fb_hi1[c] = ld_nc_u32x4(p.f_b_weight + row1 + 8 * kDim + col);
        }
      }
    }
  }

  if (tid < 128u) {
    const int64_t q_ch = int64_t(h) * kDim + tid;
    const int64_t k_ch = d_proj + q_ch;
    wq = ld_nc_f32x4(p.conv_weight + q_ch);
    wk = ld_nc_f32x4(p.conv_weight + k_ch);
    if (tid < kRows) {
      const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
      wv = ld_nc_f32x4(p.conv_weight + v_ch);
    }
    if (partition == 0u) {
      if (p.nw_is_fp32) {
        nw_f_raw = __ldg(static_cast<const float*>(p.norm_weight) + tid);
      } else {
        nw_bf_raw = __ldg(reinterpret_cast<const uint16_t*>(p.norm_weight) + tid);
      }
    }
    if constexpr (!kFuseFb) {
      a_log_raw = __ldg(p.a_log + h);
      dt_scalar = __ldg(p.dt_bias + int64_t(h) * kDim + tid);
    }
  }

  pdl_wait();

  const int32_t out_slot = p.out_state_indices[b];
  const int32_t in_slot = p.in_state_indices[b];
  const uint8_t has_init_byte = p.use_has_init ? p.has_initial_state[b] : 1u;
  if (out_slot <= 0) {
    if (partition == 0u && tid < 128u) {
#if LAOYAO_KDA_OUT_MXFP8
      zero_d128_head_mxfp8(p, int64_t(b), h, tid);
      if (b == 0u) {
        maybe_zero_swizzled_pad_single_head(p, h, tid);
      }
#else
      p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(0.0f);
#endif
    }
    if (tid == 0u) {
      pdl_launch_dependents();
    }
    return;
  }

  if (tid == 0u) {
    if (partition == 0u) {
      mbar_init(&sm.out_mbar, 1u);
    }
    if constexpr (kFuseFb) {
      mbar_init(&sm.decay_mbar, 1u);
    }
    mbar_init_fence();
    if (partition == 0u) {
      mbar_arrive_expect_tx(&sm.out_mbar, kDim * sizeof(float));
    }
    if constexpr (kFuseFb) {
      mbar_arrive_expect_tx(&sm.decay_mbar, kDim * sizeof(float));
    }
  }
  cluster_arrive_relaxed();

  if constexpr (kFuseFb) {
    if (tid >= 128u) {
      const uint32_t quarter = lane & 3u;
      uint4 fa_chunks[4];
      load_fa_warp(p, b, lane, sm.s_fa, fa_chunks);

      float d0_0, d2_0, d0_1 = 0.0f, d2_1 = 0.0f;
      if constexpr (kCluster == 8) {
        run_fb_tile_mma_4chain(fb_lo0, fb_hi0, fa_chunks, d0_0, d2_0);
      } else {
        // Interleave 2 parallel chains across tile 0 and tile 1 (4 active MMA chains, low reg pressure!)
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < 2; ++s) {
          const uint32_t i0 = s;
          const uint32_t i1 = s + 2u;
          mma_m16n8k16_bf16(a0, a1, a2, a3, fb_lo0[i0].x, fb_hi0[i0].x, fb_lo0[i0].y, fb_hi0[i0].y, fa_chunks[i0].x, fa_chunks[i0].y);
          mma_m16n8k16_bf16(b0, b1, b2, b3, fb_lo0[i1].x, fb_hi0[i1].x, fb_lo0[i1].y, fb_hi0[i1].y, fa_chunks[i1].x, fa_chunks[i1].y);
          mma_m16n8k16_bf16(c0, c1, c2, c3, fb_lo1[i0].x, fb_hi1[i0].x, fb_lo1[i0].y, fb_hi1[i0].y, fa_chunks[i0].x, fa_chunks[i0].y);
          mma_m16n8k16_bf16(e0, e1, e2, e3, fb_lo1[i1].x, fb_hi1[i1].x, fb_lo1[i1].y, fb_hi1[i1].y, fa_chunks[i1].x, fa_chunks[i1].y);
          mma_m16n8k16_bf16(a0, a1, a2, a3, fb_lo0[i0].z, fb_hi0[i0].z, fb_lo0[i0].w, fb_hi0[i0].w, fa_chunks[i0].z, fa_chunks[i0].w);
          mma_m16n8k16_bf16(b0, b1, b2, b3, fb_lo0[i1].z, fb_hi0[i1].z, fb_lo0[i1].w, fb_hi0[i1].w, fa_chunks[i1].z, fa_chunks[i1].w);
          mma_m16n8k16_bf16(c0, c1, c2, c3, fb_lo1[i0].z, fb_hi1[i0].z, fb_lo1[i0].w, fb_hi1[i0].w, fa_chunks[i0].z, fa_chunks[i0].w);
          mma_m16n8k16_bf16(e0, e1, e2, e3, fb_lo1[i1].z, fb_hi1[i1].z, fb_lo1[i1].w, fb_hi1[i1].w, fa_chunks[i1].z, fa_chunks[i1].w);
        }
        d0_0 = a0 + b0;
        d2_0 = a2 + b2;
        d0_1 = c0 + e0;
        d2_1 = c2 + e2;
      }

      const float a_exp = exp_fast(a_log_raw);
      const float raw_v = (kCluster == 8)
                              ? ((quarter & 1u) ? d2_0 : d0_0)
                              : ((quarter >> 1) ? ((quarter & 1u) ? d2_1 : d0_1)
                                                : ((quarter & 1u) ? d2_0 : d0_0));
      const float raw_g = __bfloat162float(__float2bfloat16(raw_v));
      const float dec = compute_decay(a_exp, raw_g, dt_scalar, p.lower_bound, p.use_lower_bound);

      constexpr uint32_t kPackets = kRows / 4u;
      const uint32_t packet = lane & (kPackets - 1u);
      const uint32_t dst_cta = lane / kPackets;
      float pkt[4];
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        const uint32_t f = (4u * packet + e) & 31u;
        const uint32_t src = ((f & 7u) << 2) | ((f >> 3) & 3u);
        pkt[e] = __shfl_sync(0xFFFFFFFFu, dec, src);
      }

      cluster_wait();
      dsmem_st_async_f32x4(
          &sm.s_decay[value_base + 4u * packet],
          make_float4(pkt[0], pkt[1], pkt[2], pkt[3]),
          &sm.decay_mbar,
          dst_cta);
      return;
    }
  }

  const bool use_init = (in_slot > 0) && (has_init_byte != 0u);
  const StateT* ssm_in_base =
      use_init ? (p.ssm_state + int64_t(in_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems +
                  int64_t(value_base) * kDim)
               : nullptr;
  StateT* ssm_out_base =
      p.ssm_state + int64_t(out_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems +
      int64_t(value_base) * kDim;

  const uint32_t group_row = tid >> 3;
  const uint32_t lane_in = tid & 7u;

  // Issue ALL Cold-L2 global loads in one straight-line wave BEFORE any conversion or SFU math!
  float4 state_f32_raw[kPasses][kStateBf16 ? 1 : 4];
  uint4 state_bf16_raw[kPasses][kStateBf16 ? 2 : 1];
  if (use_init) {
#pragma unroll
    for (uint32_t pp = 0; pp < kPasses; ++pp) {
      const StateT* row_ptr = ssm_in_base + int64_t(pp * 16u + group_row) * kDim;
      if constexpr (!kStateBf16) {
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          state_f32_raw[pp][c] = ld_cg_f32x4(row_ptr + 4u * (lane_in + 8u * c));
        }
      } else {
#pragma unroll
        for (uint32_t c = 0; c < 2; ++c) {
          state_bf16_raw[pp][c] = ld_cg_u32x4(row_ptr + 8u * (lane_in + 8u * c));
        }
      }
    }
  }

  const int64_t q_ch = int64_t(h) * kDim + tid;
  const int64_t k_ch = d_proj + q_ch;
  const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
  const int64_t x_row_base = int64_t(b) * p.qkv_row_stride;

  // Load raw conv taps (single dtype branch, zero premature bf16->f32 conversions!)
  uint16_t q_b0 = 0, q_b1 = 0, q_b2 = 0, k_b0 = 0, k_b1 = 0, k_b2 = 0, v_b0 = 0, v_b1 = 0, v_b2 = 0;
  float q_h0 = 0.0f, q_h1 = 0.0f, q_h2 = 0.0f;
  float k_h0 = 0.0f, k_h1 = 0.0f, k_h2 = 0.0f;
  float v_h0 = 0.0f, v_h1 = 0.0f, v_h2 = 0.0f;
  if (use_init) {
    const int64_t slot_off = int64_t(in_slot) * p.conv_slot_stride;
    const int64_t cs_s = p.conv_ch_stride;
    const int64_t ts = p.conv_tap_stride;
    const int64_t qb = slot_off + q_ch * cs_s;
    const int64_t kb = slot_off + k_ch * cs_s;
    const int64_t vb = slot_off + v_ch * cs_s;
    if (p.conv_is_fp32) {
      const float* cs = static_cast<const float*>(p.conv_state);
      q_h0 = cs[qb];
      q_h1 = cs[qb + ts];
      q_h2 = cs[qb + 2 * ts];
      k_h0 = cs[kb];
      k_h1 = cs[kb + ts];
      k_h2 = cs[kb + 2 * ts];
      if (tid < kRows) {
        v_h0 = cs[vb];
        v_h1 = cs[vb + ts];
        v_h2 = cs[vb + 2 * ts];
      }
    } else {
      const uint16_t* cs = static_cast<const uint16_t*>(p.conv_state);
      q_b0 = cs[qb];
      q_b1 = cs[qb + ts];
      q_b2 = cs[qb + 2 * ts];
      k_b0 = cs[kb];
      k_b1 = cs[kb + ts];
      k_b2 = cs[kb + 2 * ts];
      if (tid < kRows) {
        v_b0 = cs[vb];
        v_b1 = cs[vb + ts];
        v_b2 = cs[vb + 2 * ts];
      }
    }
  }

  const uint16_t xq_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + q_ch];
  const uint16_t xk_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + k_ch];
  uint16_t xv_raw = 0u;
  if (tid < kRows) {
    xv_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + v_ch];
  }
  uint16_t og_raw = 0u;
  if (partition == 0u) {
    og_raw = reinterpret_cast<const uint16_t*>(p.o_gate)[
        int64_t(b) * p.og_row_stride + int64_t(h) * p.og_head_stride + tid];
  }
  uint16_t beta_raw = 0u;
  if (tid == 0u) {
    beta_raw = reinterpret_cast<const uint16_t*>(p.raw_beta)[int64_t(b) * p.beta_row_stride + h];
  }
  uint16_t g_raw = 0u;
  if constexpr (!kFuseFb) {
    g_raw = reinterpret_cast<const uint16_t*>(p.raw_g_or_fa)[
        int64_t(b) * p.g_row_stride + int64_t(h) * p.g_head_stride + tid];
  }

  // Convert conv taps at first use
  if (use_init && !p.conv_is_fp32) {
    q_h0 = bf16_bits_to_f32(q_b0);
    q_h1 = bf16_bits_to_f32(q_b1);
    q_h2 = bf16_bits_to_f32(q_b2);
    k_h0 = bf16_bits_to_f32(k_b0);
    k_h1 = bf16_bits_to_f32(k_b1);
    k_h2 = bf16_bits_to_f32(k_b2);
    if (tid < kRows) {
      v_h0 = bf16_bits_to_f32(v_b0);
      v_h1 = bf16_bits_to_f32(v_b1);
      v_h2 = bf16_bits_to_f32(v_b2);
    }
  }

  const float q_val = silu_fast(fmaf(q_h0, wq.x, fmaf(q_h1, wq.y, fmaf(q_h2, wq.z, bf16_bits_to_f32(xq_raw) * wq.w))));
  const float k_val = silu_fast(fmaf(k_h0, wk.x, fmaf(k_h1, wk.y, fmaf(k_h2, wk.z, bf16_bits_to_f32(xk_raw) * wk.w))));
  sm.s_q[tid] = q_val;
  sm.s_k[tid] = k_val;

  if (tid < kRows) {
    sm.s_v[tid] = silu_fast(fmaf(v_h0, wv.x, fmaf(v_h1, wv.y, fmaf(v_h2, wv.z, bf16_bits_to_f32(xv_raw) * wv.w))));
  }
  if (tid == 0u) {
    sm.s_beta = sigmoid_fast(bf16_bits_to_f32(beta_raw));
  }
  if constexpr (!kFuseFb) {
    sm.s_decay[tid] = compute_decay(exp_fast(a_log_raw), bf16_bits_to_f32(g_raw), dt_scalar, p.lower_bound, p.use_lower_bound);
  }

  const float q_wsum = warp_reduce_sum(q_val * q_val);
  const float k_wsum = warp_reduce_sum(k_val * k_val);
  if (lane == 0u) {
    sm.s_red[warp] = q_wsum;
    sm.s_red[4u + warp] = k_wsum;
  }

  named_bar_sync<1, 128>();

  const float q_sum = (sm.s_red[0] + sm.s_red[2]) + (sm.s_red[1] + sm.s_red[3]);
  const float k_sum = (sm.s_red[4] + sm.s_red[6]) + (sm.s_red[5] + sm.s_red[7]);
  const float fq = rsqrt_fast(q_sum + kL2NormEps) * p.scale;
  const float fk = rsqrt_fast(k_sum + kL2NormEps);
  const float beta = sm.s_beta;
  const float2 fq2 = make_float2(fq, fq);
  const float2 fk2 = make_float2(fk, fk);

  float2 rk[8], rd[8];
  load_vec16_smem(sm.s_k, lane_in, rk);
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    rk[i] = mul_f32x2(rk[i], fk2);
  }

  // Unpack state into float2 registers right before recurrence
  float2 hist_reg[kPasses][8];
  if (use_init) {
#pragma unroll
    for (uint32_t pp = 0; pp < kPasses; ++pp) {
      if constexpr (!kStateBf16) {
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          hist_reg[pp][2 * c + 0] = make_float2(state_f32_raw[pp][c].x, state_f32_raw[pp][c].y);
          hist_reg[pp][2 * c + 1] = make_float2(state_f32_raw[pp][c].z, state_f32_raw[pp][c].w);
        }
      } else {
#pragma unroll
        for (uint32_t c = 0; c < 2; ++c) {
          hist_reg[pp][4 * c + 0] = unpack_bf16x2(state_bf16_raw[pp][c].x);
          hist_reg[pp][4 * c + 1] = unpack_bf16x2(state_bf16_raw[pp][c].y);
          hist_reg[pp][4 * c + 2] = unpack_bf16x2(state_bf16_raw[pp][c].z);
          hist_reg[pp][4 * c + 3] = unpack_bf16x2(state_bf16_raw[pp][c].w);
        }
      }
    }
  } else {
#pragma unroll
    for (uint32_t pp = 0; pp < kPasses; ++pp) {
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        hist_reg[pp][i] = make_float2(0.0f, 0.0f);
      }
    }
  }

  if constexpr (kFuseFb) {
    mbar_wait_cluster(&sm.decay_mbar, 0u);
  }
  load_vec16_smem(sm.s_decay, lane_in, rd);

  cluster_wait();

  if constexpr (kCluster == 8) {
    float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      hist_reg[0][i] = mul_f32x2(hist_reg[0][i], rd[i]);
      if ((i & 1u) == 0u) {
        dot0 = fma_f32x2(hist_reg[0][i], rk[i], dot0);
      } else {
        dot1 = fma_f32x2(hist_reg[0][i], rk[i], dot1);
      }
    }
    const float2 dsum = add_f32x2(dot0, dot1);
    const float pred = reduce8_sum(dsum.x + dsum.y);
    const float u = (sm.s_v[group_row] - pred) * beta;
    const float2 u2 = make_float2(u, u);

    float2 rq[8];
    load_vec16_smem(sm.s_q, lane_in, rq);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      rq[i] = mul_f32x2(rq[i], fq2);
    }

    float2 out0 = make_float2(0.0f, 0.0f), out1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      hist_reg[0][i] = fma_f32x2(rk[i], u2, hist_reg[0][i]);
      if ((i & 1u) == 0u) {
        out0 = fma_f32x2(hist_reg[0][i], rq[i], out0);
      } else {
        out1 = fma_f32x2(hist_reg[0][i], rq[i], out1);
      }
    }
    // Publish o_val to CTA 0 BEFORE state writeback to minimize CTA 0 critical path!
    const float2 osum = add_f32x2(out0, out1);
    const float o_val = reduce8_sum(osum.x + osum.y);
    if (lane_in == 0u) {
      dsmem_st_async_f32(&sm.s_o[value_base + group_row], o_val, &sm.out_mbar, 0u);
    }
    store_state_row_gmem_plain(ssm_out_base + int64_t(group_row) * kDim, lane_in, hist_reg[0]);
  } else {
    float2 dot_a0 = make_float2(0.0f, 0.0f), dot_a1 = make_float2(0.0f, 0.0f);
    float2 dot_b0 = make_float2(0.0f, 0.0f), dot_b1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      hist_reg[0][i] = mul_f32x2(hist_reg[0][i], rd[i]);
      hist_reg[1][i] = mul_f32x2(hist_reg[1][i], rd[i]);
      if ((i & 1u) == 0u) {
        dot_a0 = fma_f32x2(hist_reg[0][i], rk[i], dot_a0);
        dot_b0 = fma_f32x2(hist_reg[1][i], rk[i], dot_b0);
      } else {
        dot_a1 = fma_f32x2(hist_reg[0][i], rk[i], dot_a1);
        dot_b1 = fma_f32x2(hist_reg[1][i], rk[i], dot_b1);
      }
    }
    const float2 sa = add_f32x2(dot_a0, dot_a1);
    const float2 sb = add_f32x2(dot_b0, dot_b1);
    float pred0, pred1;
    reduce8_2rows(sa.x + sa.y, sb.x + sb.y, pred0, pred1, lane);
    const float u0_s = (sm.s_v[group_row] - pred0) * beta;
    const float u1_s = (sm.s_v[16u + group_row] - pred1) * beta;
    const float2 u0 = make_float2(u0_s, u0_s);
    const float2 u1 = make_float2(u1_s, u1_s);

    float2 rq[8];
    load_vec16_smem(sm.s_q, lane_in, rq);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      rq[i] = mul_f32x2(rq[i], fq2);
    }

    float2 out_a0 = make_float2(0.0f, 0.0f), out_a1 = make_float2(0.0f, 0.0f);
    float2 out_b0 = make_float2(0.0f, 0.0f), out_b1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      hist_reg[0][i] = fma_f32x2(rk[i], u0, hist_reg[0][i]);
      hist_reg[1][i] = fma_f32x2(rk[i], u1, hist_reg[1][i]);
      if ((i & 1u) == 0u) {
        out_a0 = fma_f32x2(hist_reg[0][i], rq[i], out_a0);
        out_b0 = fma_f32x2(hist_reg[1][i], rq[i], out_b0);
      } else {
        out_a1 = fma_f32x2(hist_reg[0][i], rq[i], out_a1);
        out_b1 = fma_f32x2(hist_reg[1][i], rq[i], out_b1);
      }
    }
    const float2 oa = add_f32x2(out_a0, out_a1);
    const float2 ob = add_f32x2(out_b0, out_b1);
    float o0, o1;
    reduce8_2rows(oa.x + oa.y, ob.x + ob.y, o0, o1, lane);
    if (lane_in == 0u) {
      dsmem_st_async_f32(&sm.s_o[value_base + group_row], o0, &sm.out_mbar, 0u);
      dsmem_st_async_f32(&sm.s_o[value_base + 16u + group_row], o1, &sm.out_mbar, 0u);
    }
    store_state_row_gmem_plain(ssm_out_base + int64_t(group_row) * kDim, lane_in, hist_reg[0]);
    store_state_row_gmem_plain(ssm_out_base + int64_t(16u + group_row) * kDim, lane_in, hist_reg[1]);
  }

  if (tid < kRows) {
    const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
    store_conv_taps(p, out_slot, v_ch, v_h1, v_h2, *reinterpret_cast<const __nv_bfloat16*>(&xv_raw));
  }

  if (partition == 0u) {
    mbar_wait_cluster(&sm.out_mbar, 0u);
#if LAOYAO_KDA_OUT_MXFP8
    // Commit Q/K conv_state taps after mbar_wait_cluster (peer CTAs finished reading conv_state)
    // and before MXFP8 epilogue so tap registers die early (0 spills!).
    const int64_t q_ch = int64_t(h) * kDim + tid;
    store_conv_taps(p, out_slot, q_ch, q_h1, q_h2, *reinterpret_cast<const __nv_bfloat16*>(&xq_raw));
    store_conv_taps(p, out_slot, d_proj + q_ch, k_h1, k_h2, *reinterpret_cast<const __nv_bfloat16*>(&xk_raw));
#endif
    const float sumsq = compute_sumsq_128_nobar(sm.s_o, lane);
    const float rstd = rsqrt_fast(sumsq * (1.0f / 128.0f) + p.norm_eps);
    const float nw = p.nw_is_fp32 ? nw_f_raw : bf16_bits_to_f32(nw_bf_raw);
    const float og_sig = sigmoid_fast(bf16_bits_to_f32(og_raw));
    const float y = sm.s_o[tid] * rstd * nw * og_sig;
#if LAOYAO_KDA_OUT_MXFP8
    store_head_mxfp8_128<1>(p, sm.s_sf, y, int64_t(b), h, tid);
    if (b == 0u) {
      maybe_zero_swizzled_pad_single_head(p, h, tid);
    }
#else
    p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(y);
    const int64_t q_ch = int64_t(h) * kDim + tid;
    store_conv_taps(p, out_slot, q_ch, q_h1, q_h2, *reinterpret_cast<const __nv_bfloat16*>(&xq_raw));
    store_conv_taps(p, out_slot, d_proj + q_ch, k_h1, k_h2, *reinterpret_cast<const __nv_bfloat16*>(&xk_raw));
#endif
  }
  named_bar_sync<1, 128>();
  if (tid == 0u) {
    pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Regime 1b: 2-CTA Hardware Cluster-Split Kernel (cluster=2, 4 CTAs/SM)
//   - Bulk-stages 64 rows of ssm_state in SMEM (32 KiB FP32 / 16 KiB BF16) with L2::evict_first.
//   - Pre-PDL cp.async stages all 4 F_B tiles into SMEM (16 KiB) for low-register 4 CTAs/SM occupancy.
//   - 16 lanes per state row, 2 waves of 4 rows -> <= 96 regs/thread, 0 spills!
// ---------------------------------------------------------------------------

template <bool kFuseFb>
struct alignas(128) Cluster2SmemT {
  StateT s_state[64u * kDim];
  uint4 s_fb[kFuseFb ? 32u : 1u][32u];
  alignas(16) float s_q[kDim];
  alignas(16) float s_k[kDim];
  alignas(16) float s_decay[kDim];
  alignas(16) float s_v[64u];
  alignas(16) float s_o[kDim];
  alignas(16) __nv_bfloat16 s_fa[kFuseFb ? kDim : 1u];
  float s_red[8];
  float s_beta;
#if LAOYAO_KDA_OUT_MXFP8
  alignas(4) uint8_t s_sf[4];
#endif
  alignas(8) uint64_t state_mbar;
  alignas(8) uint64_t out_mbar;
  alignas(8) uint64_t decay_mbar;
};

template <bool kFuseFb>
__global__ __launch_bounds__(kFuseFb ? 160 : 128, 4)
void kda_decode_cluster2_kernel(const __grid_constant__ KdaDecodeParams p) {
  constexpr uint32_t kRows = 64u;
  constexpr uint32_t kStateBytes = kRows * kDim * sizeof(StateT);

  const uint32_t partition = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t value_base = partition * kRows;
  const int64_t d_proj = int64_t(p.H) * kDim;

  extern __shared__ uint8_t smem_raw[];
  Cluster2SmemT<kFuseFb>& sm = *reinterpret_cast<Cluster2SmemT<kFuseFb>*>(smem_raw);

  float4 wq, wk, wv;
  uint16_t nw_bf_raw = 0u;
  float nw_f_raw = 0.0f;
  float a_log_raw = 0.0f;
  float dt0 = 0.0f, dt1 = 0.0f;

  // Pre-PDL read-only static weight staging
  if constexpr (kFuseFb) {
    if (tid >= 128u) {
      const uint32_t group = lane >> 2;
      const uint32_t quarter = lane & 3u;
      const uint32_t f0 = ((quarter >> 1) << 4) | ((quarter & 1u) << 3) | group;
      a_log_raw = __ldg(p.a_log + h);
      dt0 = __ldg(p.dt_bias + int64_t(h) * kDim + value_base + f0);
      dt1 = __ldg(p.dt_bias + int64_t(h) * kDim + value_base + 32u + f0);
#pragma unroll
      for (uint32_t tile = 0; tile < 4; ++tile) {
        const int64_t row = int64_t(h * kDim + value_base + 16u * tile + group) * kDim;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t col = 32u * c + 8u * quarter;
          const uint32_t slot = (tile * 4u + c) * 2u;
          cp_async_cg_16(&sm.s_fb[slot][lane], p.f_b_weight + row + col);
          cp_async_cg_16(&sm.s_fb[slot + 1u][lane], p.f_b_weight + row + 8 * kDim + col);
        }
      }
      cp_async_commit();
    }
  }

  if (tid < 128u) {
    const int64_t q_ch = int64_t(h) * kDim + tid;
    const int64_t k_ch = d_proj + q_ch;
    wq = ld_nc_f32x4(p.conv_weight + q_ch);
    wk = ld_nc_f32x4(p.conv_weight + k_ch);
    if (tid < kRows) {
      const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
      wv = ld_nc_f32x4(p.conv_weight + v_ch);
    }
    if (partition == 0u) {
      if (p.nw_is_fp32) {
        nw_f_raw = __ldg(static_cast<const float*>(p.norm_weight) + tid);
      } else {
        nw_bf_raw = __ldg(reinterpret_cast<const uint16_t*>(p.norm_weight) + tid);
      }
    }
    if constexpr (!kFuseFb) {
      a_log_raw = __ldg(p.a_log + h);
      dt0 = __ldg(p.dt_bias + int64_t(h) * kDim + tid);
    }
  }

  pdl_wait();

  const int32_t out_slot = p.out_state_indices[b];
  if (out_slot <= 0) {
    if constexpr (kFuseFb) {
      if (tid >= 128u) {
        cp_async_wait_all();
      }
    }
    if (partition == 0u && tid < 128u) {
#if LAOYAO_KDA_OUT_MXFP8
      zero_d128_head_mxfp8(p, int64_t(b), h, tid);
      if (b == 0u) {
        maybe_zero_swizzled_pad_single_head(p, h, tid);
      }
#else
      p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(0.0f);
#endif
    }
    if (tid == 0u) {
      pdl_launch_dependents();
    }
    return;
  }

  const int32_t in_slot = p.in_state_indices[b];
  const bool use_init = (in_slot > 0) && (!p.use_has_init || p.has_initial_state[b] != 0u);
  const StateT* ssm_in_base =
      use_init ? (p.ssm_state + int64_t(in_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems +
                  int64_t(value_base) * kDim)
               : nullptr;
  StateT* ssm_out_base =
      p.ssm_state + int64_t(out_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems +
      int64_t(value_base) * kDim;
  const uint64_t evict_pol = make_evict_first_policy();

  if (tid == 0u) {
    if (partition == 0u) {
      mbar_init(&sm.out_mbar, 1u);
    }
    if constexpr (kFuseFb) {
      mbar_init(&sm.decay_mbar, 1u);
    }
    if (use_init) {
      mbar_init(&sm.state_mbar, 1u);
    }
    mbar_init_fence();
    if (partition == 0u) {
      mbar_arrive_expect_tx(&sm.out_mbar, kDim * sizeof(float));
    }
    if constexpr (kFuseFb) {
      mbar_arrive_expect_tx(&sm.decay_mbar, kDim * sizeof(float));
    }
    if (use_init) {
      mbar_arrive_expect_tx(&sm.state_mbar, kStateBytes);
      cp_async_bulk_evict(sm.s_state, ssm_in_base, kStateBytes, &sm.state_mbar, evict_pol);
    }
  }
  cluster_arrive_relaxed();

  if constexpr (kFuseFb) {
    if (tid >= 128u) {
      const uint32_t quarter = lane & 3u;
      uint4 fa_chunks[4];
      load_fa_warp(p, b, lane, sm.s_fa, fa_chunks);
      cp_async_wait_all();

      float d0_arr[4], d2_arr[4];
#pragma unroll
      for (uint32_t tile = 0; tile < 4; ++tile) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t slot = (tile * 4u + c) * 2u;
          const uint4 wlo = sm.s_fb[slot][lane];
          const uint4 whi = sm.s_fb[slot + 1u][lane];
          mma_m16n8k16_bf16(d0, d1, d2, d3, wlo.x, whi.x, wlo.y, whi.y, fa_chunks[c].x, fa_chunks[c].y);
          mma_m16n8k16_bf16(d0, d1, d2, d3, wlo.z, whi.z, wlo.w, whi.w, fa_chunks[c].z, fa_chunks[c].w);
        }
        d0_arr[tile] = d0;
        d2_arr[tile] = d2;
      }

      const float a_exp = exp_fast(a_log_raw);
      const float rv0 = (quarter >> 1) ? ((quarter & 1u) ? d2_arr[1] : d0_arr[1])
                                       : ((quarter & 1u) ? d2_arr[0] : d0_arr[0]);
      const float rv1 = (quarter >> 1) ? ((quarter & 1u) ? d2_arr[3] : d0_arr[3])
                                       : ((quarter & 1u) ? d2_arr[2] : d0_arr[2]);
      const float dec0 = compute_decay(a_exp, __bfloat162float(__float2bfloat16(rv0)), dt0, p.lower_bound, p.use_lower_bound);
      const float dec1 = compute_decay(a_exp, __bfloat162float(__float2bfloat16(rv1)), dt1, p.lower_bound, p.use_lower_bound);

      const uint32_t packet = lane & 15u;
      const uint32_t dst_cta = lane >> 4;
      float pkt[4];
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        const uint32_t f = (4u * packet + e) & 31u;
        const uint32_t src = ((f & 7u) << 2) | ((f >> 3) & 3u);
        const float lo = __shfl_sync(0xFFFFFFFFu, dec0, src);
        const float hi = __shfl_sync(0xFFFFFFFFu, dec1, src);
        pkt[e] = (packet >= 8u) ? hi : lo;
      }

      cluster_wait();
      dsmem_st_async_f32x4(
          &sm.s_decay[value_base + 4u * packet],
          make_float4(pkt[0], pkt[1], pkt[2], pkt[3]),
          &sm.decay_mbar,
          dst_cta);
      return;
    }
  }

  const int64_t x_row_base = int64_t(b) * p.qkv_row_stride;

  uint16_t q_b0 = 0, q_b1 = 0, q_b2 = 0, k_b0 = 0, k_b1 = 0, k_b2 = 0, v_b0 = 0, v_b1 = 0, v_b2 = 0;
  float q_h0 = 0.0f, q_h1 = 0.0f, q_h2 = 0.0f;
  float k_h0 = 0.0f, k_h1 = 0.0f, k_h2 = 0.0f;
  float v_h0 = 0.0f, v_h1 = 0.0f, v_h2 = 0.0f;
  {
    const int64_t q_ch = int64_t(h) * kDim + tid;
    const int64_t k_ch = d_proj + q_ch;
    const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
    if (use_init) {
      const int64_t slot_off = int64_t(in_slot) * p.conv_slot_stride;
      const int64_t cs_s = p.conv_ch_stride;
      const int64_t ts = p.conv_tap_stride;
      const int64_t qb = slot_off + q_ch * cs_s;
      const int64_t kb = slot_off + k_ch * cs_s;
      const int64_t vb = slot_off + v_ch * cs_s;
      if (p.conv_is_fp32) {
        const float* cs = static_cast<const float*>(p.conv_state);
        q_h0 = cs[qb];
        q_h1 = cs[qb + ts];
        q_h2 = cs[qb + 2 * ts];
        k_h0 = cs[kb];
        k_h1 = cs[kb + ts];
        k_h2 = cs[kb + 2 * ts];
        if (tid < kRows) {
          v_h0 = cs[vb];
          v_h1 = cs[vb + ts];
          v_h2 = cs[vb + 2 * ts];
        }
      } else {
        const uint16_t* cs = static_cast<const uint16_t*>(p.conv_state);
        q_b0 = cs[qb];
        q_b1 = cs[qb + ts];
        q_b2 = cs[qb + 2 * ts];
        k_b0 = cs[kb];
        k_b1 = cs[kb + ts];
        k_b2 = cs[kb + 2 * ts];
        if (tid < kRows) {
          v_b0 = cs[vb];
          v_b1 = cs[vb + ts];
          v_b2 = cs[vb + 2 * ts];
        }
      }
    }
  }

  const uint16_t xq_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + int64_t(h) * kDim + tid];
  const uint16_t xk_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + d_proj + int64_t(h) * kDim + tid];
  uint16_t xv_raw = 0u;
  if (tid < kRows) {
    xv_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + 2 * d_proj + int64_t(h) * kDim + value_base + tid];
  }
  uint16_t og_raw = 0u;
  if (partition == 0u) {
    og_raw = reinterpret_cast<const uint16_t*>(p.o_gate)[
        int64_t(b) * p.og_row_stride + int64_t(h) * p.og_head_stride + tid];
  }
  uint16_t beta_raw = 0u;
  if (tid == 0u) {
    beta_raw = reinterpret_cast<const uint16_t*>(p.raw_beta)[int64_t(b) * p.beta_row_stride + h];
  }
  uint16_t g_raw = 0u;
  if constexpr (!kFuseFb) {
    g_raw = reinterpret_cast<const uint16_t*>(p.raw_g_or_fa)[
        int64_t(b) * p.g_row_stride + int64_t(h) * p.g_head_stride + tid];
  }

  if (use_init && !p.conv_is_fp32) {
    q_h0 = bf16_bits_to_f32(q_b0);
    q_h1 = bf16_bits_to_f32(q_b1);
    q_h2 = bf16_bits_to_f32(q_b2);
    k_h0 = bf16_bits_to_f32(k_b0);
    k_h1 = bf16_bits_to_f32(k_b1);
    k_h2 = bf16_bits_to_f32(k_b2);
    if (tid < kRows) {
      v_h0 = bf16_bits_to_f32(v_b0);
      v_h1 = bf16_bits_to_f32(v_b1);
      v_h2 = bf16_bits_to_f32(v_b2);
    }
  }

  const float q_val = silu_fast(fmaf(q_h0, wq.x, fmaf(q_h1, wq.y, fmaf(q_h2, wq.z, bf16_bits_to_f32(xq_raw) * wq.w))));
  const float k_val = silu_fast(fmaf(k_h0, wk.x, fmaf(k_h1, wk.y, fmaf(k_h2, wk.z, bf16_bits_to_f32(xk_raw) * wk.w))));
  sm.s_q[tid] = q_val;
  sm.s_k[tid] = k_val;
  if (tid < kRows) {
    sm.s_v[tid] = silu_fast(fmaf(v_h0, wv.x, fmaf(v_h1, wv.y, fmaf(v_h2, wv.z, bf16_bits_to_f32(xv_raw) * wv.w))));
  }
  if (tid == 0u) {
    sm.s_beta = sigmoid_fast(bf16_bits_to_f32(beta_raw));
  }
  if constexpr (!kFuseFb) {
    sm.s_decay[tid] = compute_decay(exp_fast(a_log_raw), bf16_bits_to_f32(g_raw), dt0, p.lower_bound, p.use_lower_bound);
  }

  const float q_wsum = warp_reduce_sum(q_val * q_val);
  const float k_wsum = warp_reduce_sum(k_val * k_val);
  if (lane == 0u) {
    sm.s_red[warp] = q_wsum;
    sm.s_red[4u + warp] = k_wsum;
  }

  named_bar_sync<1, 128>();

  const float q_sum = (sm.s_red[0] + sm.s_red[2]) + (sm.s_red[1] + sm.s_red[3]);
  const float k_sum = (sm.s_red[4] + sm.s_red[6]) + (sm.s_red[5] + sm.s_red[7]);
  const float fq = rsqrt_fast(q_sum + kL2NormEps) * p.scale;
  const float fk = rsqrt_fast(k_sum + kL2NormEps);
  const float beta = sm.s_beta;
  const float2 fq2 = make_float2(fq, fq);
  const float2 fk2 = make_float2(fk, fk);

  const uint32_t group8 = tid >> 4;
  const uint32_t lane16 = tid & 15u;

  float2 rk[4], rq[4];
  load_vec8_smem_l16(sm.s_k, lane16, rk);
  load_vec8_smem_l16(sm.s_q, lane16, rq);
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    rk[i] = mul_f32x2(rk[i], fk2);
    rq[i] = mul_f32x2(rq[i], fq2);
  }

  if constexpr (kFuseFb) {
    mbar_wait_cluster(&sm.decay_mbar, 0u);
  }

  if (use_init) {
    mbar_wait_cta(&sm.state_mbar, 0u);
  }

  // 2 waves x 4 passes x 8 groups = 64 rows; low register footprint (<= 96 regs, 0 spills -> 4 CTAs/SM!)
  constexpr int kWaveUnroll = (kFuseFb || !kStateBf16) ? 2 : 1;
#pragma unroll kWaveUnroll
  for (uint32_t wave = 0; wave < 2; ++wave) {
    float2 rd[4];
    load_vec8_smem_l16(sm.s_decay, lane16, rd);
    float2 hist[4][4];
    float dot[4];
#pragma unroll
    for (uint32_t pp = 0; pp < 4; ++pp) {
      const uint32_t row = (wave * 4u + pp) * 8u + group8;
      if (use_init) {
        load_state_row_smem_l16(sm.s_state + row * kDim, lane16, hist[pp]);
      } else {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          hist[pp][i] = make_float2(0.0f, 0.0f);
        }
      }
      float2 d0 = make_float2(0.0f, 0.0f), d1 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        hist[pp][i] = mul_f32x2(hist[pp][i], rd[i]);
        if ((i & 1u) == 0u) {
          d0 = fma_f32x2(hist[pp][i], rk[i], d0);
        } else {
          d1 = fma_f32x2(hist[pp][i], rk[i], d1);
        }
      }
      const float2 ds = add_f32x2(d0, d1);
      dot[pp] = ds.x + ds.y;
    }

#pragma unroll
    for (int shift = 8; shift >= 1; shift >>= 1) {
#pragma unroll
      for (uint32_t pp = 0; pp < 4; ++pp) {
        dot[pp] += __shfl_xor_sync(0xFFFFFFFFu, dot[pp], shift);
      }
    }

    float o_val[4];
#pragma unroll
    for (uint32_t pp = 0; pp < 4; ++pp) {
      const uint32_t row = (wave * 4u + pp) * 8u + group8;
      const float u = (sm.s_v[row] - dot[pp]) * beta;
      const float2 u2 = make_float2(u, u);
      float2 o0 = make_float2(0.0f, 0.0f), o1 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        hist[pp][i] = fma_f32x2(rk[i], u2, hist[pp][i]);
        if ((i & 1u) == 0u) {
          o0 = fma_f32x2(hist[pp][i], rq[i], o0);
        } else {
          o1 = fma_f32x2(hist[pp][i], rq[i], o1);
        }
      }
      const float2 os = add_f32x2(o0, o1);
      o_val[pp] = os.x + os.y;
    }

#pragma unroll
    for (int shift = 8; shift >= 1; shift >>= 1) {
#pragma unroll
      for (uint32_t pp = 0; pp < 4; ++pp) {
        o_val[pp] += __shfl_xor_sync(0xFFFFFFFFu, o_val[pp], shift);
      }
    }

    if (wave == 0u) {
      cluster_wait();
    }

    if (lane16 == 0u) {
#pragma unroll
      for (uint32_t pp = 0; pp < 4; ++pp) {
        const uint32_t row = (wave * 4u + pp) * 8u + group8;
        dsmem_st_async_f32(&sm.s_o[value_base + row], o_val[pp], &sm.out_mbar, 0u);
      }
    }
#pragma unroll
    for (uint32_t pp = 0; pp < 4; ++pp) {
      const uint32_t row = (wave * 4u + pp) * 8u + group8;
      store_state_row_gmem_l16_evict(ssm_out_base + int64_t(row) * kDim, lane16, hist[pp], evict_pol);
    }
  }

  if (tid < kRows) {
    const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + value_base + tid;
    store_conv_taps(p, out_slot, v_ch, v_h1, v_h2, *reinterpret_cast<const __nv_bfloat16*>(&xv_raw));
  }

  if (partition == 0u) {
    mbar_wait_cluster(&sm.out_mbar, 0u);
#if LAOYAO_KDA_OUT_MXFP8
    // Commit Q/K conv_state taps after mbar_wait_cluster (peer CTAs finished reading conv_state)
    // and before MXFP8 epilogue so tap registers die early (0 spills!).
    const int64_t q_ch = int64_t(h) * kDim + tid;
    store_conv_taps(p, out_slot, q_ch, q_h1, q_h2, *reinterpret_cast<const __nv_bfloat16*>(&xq_raw));
    store_conv_taps(p, out_slot, d_proj + q_ch, k_h1, k_h2, *reinterpret_cast<const __nv_bfloat16*>(&xk_raw));
#endif
    const float sumsq = compute_sumsq_128_nobar(sm.s_o, lane);
    const float rstd = rsqrt_fast(sumsq * (1.0f / 128.0f) + p.norm_eps);
    const float nw = p.nw_is_fp32 ? nw_f_raw : bf16_bits_to_f32(nw_bf_raw);
    const float og_sig = sigmoid_fast(bf16_bits_to_f32(og_raw));
    const float y = sm.s_o[tid] * rstd * nw * og_sig;
#if LAOYAO_KDA_OUT_MXFP8
    store_head_mxfp8_128<1>(p, sm.s_sf, y, int64_t(b), h, tid);
    if (b == 0u) {
      maybe_zero_swizzled_pad_single_head(p, h, tid);
    }
#else
    p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(y);
    const int64_t q_ch = int64_t(h) * kDim + tid;
    store_conv_taps(p, out_slot, q_ch, q_h1, q_h2, *reinterpret_cast<const __nv_bfloat16*>(&xq_raw));
    store_conv_taps(p, out_slot, d_proj + q_ch, k_h1, k_h2, *reinterpret_cast<const __nv_bfloat16*>(&xk_raw));
#endif
  }
  named_bar_sync<1, 128>();
  if (tid == 0u) {
    pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Regime 2: 1-CTA-per-Head Chunked Wide Kernel (256 threads, 3 CTAs/SM, 0 spills!)
//   Double-buffers 32-row chunks via cp.async.bulk; streams q/k/decay per chunk.
// ---------------------------------------------------------------------------

template <bool kFuseFb>
__global__ __launch_bounds__(256, 3)
void kda_decode_wide_kernel(const __grid_constant__ KdaDecodeParams p) {
  constexpr uint32_t kChunkV = 32u;
  constexpr uint32_t kNumChunks = kDim / kChunkV;  // 4
  constexpr uint32_t kChunkElems = kChunkV * kDim;
  constexpr uint32_t kChunkBytes = kChunkElems * sizeof(StateT);

  const uint32_t h = blockIdx.x;
  const uint32_t b = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ch = tid & 127u;
  const uint32_t section = tid >> 7;
  const int64_t d_proj = int64_t(p.H) * kDim;

  struct alignas(128) ChunkWideSmem {
    StateT s_chunk[2][kChunkElems];
    alignas(16) float s_q[kDim];
    alignas(16) float s_k[kDim];
    alignas(16) float s_v[kDim];
    alignas(16) float s_decay[kDim];
    alignas(16) float s_o[kDim];
    alignas(16) __nv_bfloat16 s_fa[kFuseFb ? kDim : 1];
    float s_red[8];
    float s_beta;
#if LAOYAO_KDA_OUT_MXFP8
    alignas(4) uint8_t s_sf[4];
#endif
    alignas(8) uint64_t chunk_mbar[2];
  };
  __shared__ ChunkWideSmem sm;

  float4 w0, w1;
  uint16_t nw_bf_raw = 0u;
  float nw_f_raw = 0.0f;
  const float a_log_raw = __ldg(p.a_log + h);
  float dt0 = 0.0f;
  uint4 fb_lo[4], fb_hi[4];

  if (section == 0u) {
    w0 = ld_nc_f32x4(p.conv_weight + int64_t(h) * kDim + ch);
    w1 = ld_nc_f32x4(p.conv_weight + d_proj + int64_t(h) * kDim + ch);
    if (p.nw_is_fp32) {
      nw_f_raw = __ldg(static_cast<const float*>(p.norm_weight) + ch);
    } else {
      nw_bf_raw = __ldg(reinterpret_cast<const uint16_t*>(p.norm_weight) + ch);
    }
    if constexpr (!kFuseFb) {
      dt0 = __ldg(p.dt_bias + int64_t(h) * kDim + ch);
    }
  } else {
    w0 = ld_nc_f32x4(p.conv_weight + 2 * d_proj + int64_t(h) * kDim + ch);
  }
  if constexpr (kFuseFb) {
    const uint32_t group = lane >> 2;
    const uint32_t quarter = lane & 3u;
    const int64_t row_w = int64_t(h * kDim + warp * 16u + group) * kDim;
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t col = 32u * c + 8u * quarter;
      fb_lo[c] = ld_nc_u32x4(p.f_b_weight + row_w + col);
      fb_hi[c] = ld_nc_u32x4(p.f_b_weight + row_w + 8 * kDim + col);
    }
    if (quarter < 2u) {
      dt0 = __ldg(p.dt_bias + int64_t(h) * kDim + warp * 16u + quarter * 8u + group);
    }
  }

  pdl_wait();

  const int32_t out_slot = p.out_state_indices[b];
  if (out_slot <= 0) {
    if (tid < 128u) {
#if LAOYAO_KDA_OUT_MXFP8
      zero_d128_head_mxfp8(p, int64_t(b), h, tid);
      if (b == 0u) {
        maybe_zero_swizzled_pad_single_head(p, h, tid);
      }
#else
      p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(0.0f);
#endif
    }
    if (tid == 0u) {
      pdl_launch_dependents();
    }
    return;
  }

  const int32_t in_slot = p.in_state_indices[b];
  const bool use_init = (in_slot > 0) && (!p.use_has_init || p.has_initial_state[b] != 0u);
  const StateT* ssm_in_base =
      use_init ? (p.ssm_state + int64_t(in_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems)
               : nullptr;
  StateT* ssm_out_base =
      p.ssm_state + int64_t(out_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems;
  const uint64_t evict_pol = make_evict_first_policy();

  if (tid == 0u && use_init) {
    mbar_init(&sm.chunk_mbar[0], 1u);
    mbar_init(&sm.chunk_mbar[1], 1u);
    mbar_init_fence();
    mbar_arrive_expect_tx(&sm.chunk_mbar[0], kChunkBytes);
    cp_async_bulk_evict(sm.s_chunk[0], ssm_in_base, kChunkBytes, &sm.chunk_mbar[0], evict_pol);
    mbar_arrive_expect_tx(&sm.chunk_mbar[1], kChunkBytes);
    cp_async_bulk_evict(sm.s_chunk[1], ssm_in_base + kChunkElems, kChunkBytes, &sm.chunk_mbar[1], evict_pol);
  }

  if constexpr (kFuseFb) {
    if (!p.fa_aligned_16 && tid < 128u) {
      sm.s_fa[tid] = p.raw_g_or_fa[int64_t(b) * p.g_row_stride + tid];
    }
  }

  const int64_t x_row_base = int64_t(b) * p.qkv_row_stride;
  uint16_t og_raw = 0u;
  if (section == 0u) {
    const int64_t q_ch = int64_t(h) * kDim + ch;
    const int64_t k_ch = d_proj + q_ch;
    float q0, q1, q2, k0, k1, k2;
    load_conv_taps(p, in_slot, q_ch, use_init, q0, q1, q2);
    load_conv_taps(p, in_slot, k_ch, use_init, k0, k1, k2);
    const __nv_bfloat16 xq_bf = p.qkv[x_row_base + q_ch];
    const __nv_bfloat16 xk_bf = p.qkv[x_row_base + k_ch];
    og_raw = reinterpret_cast<const uint16_t*>(p.o_gate)[
        int64_t(b) * p.og_row_stride + int64_t(h) * p.og_head_stride + ch];
    const float qv = silu_fast(fmaf(q0, w0.x, fmaf(q1, w0.y, fmaf(q2, w0.z, __bfloat162float(xq_bf) * w0.w))));
    const float kv = silu_fast(fmaf(k0, w1.x, fmaf(k1, w1.y, fmaf(k2, w1.z, __bfloat162float(xk_bf) * w1.w))));
    store_conv_taps(p, out_slot, q_ch, q1, q2, xq_bf);
    store_conv_taps(p, out_slot, k_ch, k1, k2, xk_bf);
    sm.s_q[ch] = qv;
    sm.s_k[ch] = kv;
    const float qw = warp_reduce_sum(qv * qv);
    const float kw = warp_reduce_sum(kv * kv);
    if (lane == 0u) {
      sm.s_red[warp] = qw;
      sm.s_red[4u + warp] = kw;
    }
    if constexpr (!kFuseFb) {
      const float raw_g = __bfloat162float(
          p.raw_g_or_fa[int64_t(b) * p.g_row_stride + int64_t(h) * p.g_head_stride + ch]);
      sm.s_decay[ch] = compute_decay(exp_fast(a_log_raw), raw_g, dt0, p.lower_bound, p.use_lower_bound);
    }
  } else {
    const int64_t v_ch = 2 * d_proj + int64_t(h) * kDim + ch;
    float v0, v1, v2;
    load_conv_taps(p, in_slot, v_ch, use_init, v0, v1, v2);
    const __nv_bfloat16 xv_bf = p.qkv[x_row_base + v_ch];
    const float vv = silu_fast(fmaf(v0, w0.x, fmaf(v1, w0.y, fmaf(v2, w0.z, __bfloat162float(xv_bf) * w0.w))));
    store_conv_taps(p, out_slot, v_ch, v1, v2, xv_bf);
    sm.s_v[ch] = vv;
    if (ch == 0u) {
      sm.s_beta = sigmoid_fast(__bfloat162float(p.raw_beta[int64_t(b) * p.beta_row_stride + h]));
    }
  }

  if constexpr (kFuseFb) {
    if (!p.fa_aligned_16) {
      __syncthreads();
    }
    const uint32_t group = lane >> 2;
    const uint32_t quarter = lane & 3u;
    uint4 fa_chunks[4];
    if (p.fa_aligned_16) {
      const __nv_bfloat16* fa_row = p.raw_g_or_fa + int64_t(b) * p.g_row_stride;
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        fa_chunks[c] = ld_global_u32x4(fa_row + 32u * c + 8u * quarter);
      }
    } else {
#pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        fa_chunks[c] = *reinterpret_cast<const uint4*>(sm.s_fa + 32u * c + 8u * quarter);
      }
    }
    float d0, d2;
    run_fb_tile_mma_single(fb_lo, fb_hi, fa_chunks, d0, d2);
    if (quarter < 2u) {
      const float raw_g = __bfloat162float(__float2bfloat16((quarter == 0u) ? d0 : d2));
      sm.s_decay[warp * 16u + quarter * 8u + group] =
          compute_decay(exp_fast(a_log_raw), raw_g, dt0, p.lower_bound, p.use_lower_bound);
    }
  }

  __syncthreads();

  if (section == 0u) {
    const float q_sum = (sm.s_red[0] + sm.s_red[2]) + (sm.s_red[1] + sm.s_red[3]);
    const float k_sum = (sm.s_red[4] + sm.s_red[6]) + (sm.s_red[5] + sm.s_red[7]);
    sm.s_q[ch] *= rsqrt_fast(q_sum + kL2NormEps) * p.scale;
    sm.s_k[ch] *= rsqrt_fast(k_sum + kL2NormEps);
  }
  __syncthreads();

  const float beta = sm.s_beta;
  const uint32_t row_in_chunk = tid >> 3;
  const uint32_t lane_in = tid & 7u;

  float2 rk[8];
  load_vec16_smem(sm.s_k, lane_in, rk);

#pragma unroll
  for (uint32_t chunk = 0; chunk < kNumChunks; ++chunk) {
    const uint32_t stage = chunk & 1u;
    const uint32_t phase = (chunk >> 1) & 1u;
    const uint32_t v_row = chunk * kChunkV + row_in_chunk;

    float2 h_reg[8];
    if (use_init) {
      mbar_wait_cta(&sm.chunk_mbar[stage], phase);
      load_state_row_smem(sm.s_chunk[stage] + row_in_chunk * kDim, lane_in, h_reg);
      if (chunk + 2u < kNumChunks) {
        fence_async_shared_read_drain(h_reg);
        __syncthreads();
        if (tid == 0u) {
          mbar_arrive_expect_tx(&sm.chunk_mbar[stage], kChunkBytes);
          cp_async_bulk_evict(
              sm.s_chunk[stage],
              ssm_in_base + (chunk + 2u) * kChunkElems,
              kChunkBytes,
              &sm.chunk_mbar[stage],
              evict_pol);
        }
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        h_reg[i] = make_float2(0.0f, 0.0f);
      }
    }

    float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      float2 d0, d1;
      load_vec4_chunk_smem(sm.s_decay, lane_in, c, d0, d1);
      h_reg[2 * c + 0] = mul_f32x2(h_reg[2 * c + 0], d0);
      h_reg[2 * c + 1] = mul_f32x2(h_reg[2 * c + 1], d1);
      dot0 = fma_f32x2(h_reg[2 * c + 0], rk[2 * c + 0], dot0);
      dot1 = fma_f32x2(h_reg[2 * c + 1], rk[2 * c + 1], dot1);
    }
    const float2 dsum = add_f32x2(dot0, dot1);
    const float pred = reduce8_sum(dsum.x + dsum.y);
    const float u = (sm.s_v[v_row] - pred) * beta;
    const float2 u2 = make_float2(u, u);

    float2 out0 = make_float2(0.0f, 0.0f), out1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      float2 q0, q1;
      load_vec4_chunk_smem(sm.s_q, lane_in, c, q0, q1);
      h_reg[2 * c + 0] = fma_f32x2(rk[2 * c + 0], u2, h_reg[2 * c + 0]);
      h_reg[2 * c + 1] = fma_f32x2(rk[2 * c + 1], u2, h_reg[2 * c + 1]);
      out0 = fma_f32x2(h_reg[2 * c + 0], q0, out0);
      out1 = fma_f32x2(h_reg[2 * c + 1], q1, out1);
    }
    store_state_row_gmem_evict(ssm_out_base + int64_t(v_row) * kDim, lane_in, h_reg, evict_pol);
    const float2 osum = add_f32x2(out0, out1);
    const float o_val = reduce8_sum(osum.x + osum.y);
    if (lane_in == 0u) {
      sm.s_o[v_row] = o_val;
    }
  }

  __syncthreads();

  if (section == 0u) {
    const float sumsq = compute_sumsq_128_nobar(sm.s_o, lane);
    const float rstd = rsqrt_fast(sumsq * (1.0f / 128.0f) + p.norm_eps);
    const float nw = p.nw_is_fp32 ? nw_f_raw : bf16_bits_to_f32(nw_bf_raw);
    const float og_sig = sigmoid_fast(bf16_bits_to_f32(og_raw));
    const float y = sm.s_o[ch] * rstd * nw * og_sig;
#if LAOYAO_KDA_OUT_MXFP8
    store_head_mxfp8_128<1>(p, sm.s_sf, y, int64_t(b), h, ch);
    if (b == 0u) {
      maybe_zero_swizzled_pad_single_head(p, h, ch);
    }
#else
    p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + ch] = __float2bfloat16(y);
#endif
  }
  __syncthreads();
  if (tid == 0u) {
    pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Regime 3: Persistent Warp-Specialized Kernel (1 CTA/SM, 512 threads, <= 125 regs, 0 spills!)
//   - Strided (b, h) scheduling across SMs -> zero DRAM channel camping!
//   - Multi-buffered SMEM state pages: 2x64KiB (FP32) / 4x32KiB (BF16) = 128 KiB concurrent DMA!
//   - Scan drains state_full & launches next page DMA BEFORE waiting on ops_full!
//   - 2 alternating Prep warpgroups with SMEM-staged f_a and zero register spills.
// ---------------------------------------------------------------------------

constexpr uint32_t kWsPageStages = kStateBf16 ? 4u : 2u;
constexpr uint32_t kWsPageMask = kWsPageStages - 1u;
constexpr uint32_t kWsPageShift = kStateBf16 ? 2u : 1u;

struct alignas(16) WsPageMeta {
  uint32_t b;
  uint32_t h;
  int32_t out_slot;
  uint32_t use_init;
};

template <bool kFuseFb>
struct alignas(16) WsOpsBlockT {
  float q[kDim];
  float k[kDim];
  float v[kDim];
  float decay[kDim];
  float o[kDim];
  __nv_bfloat16 o_gate[kDim];
  alignas(16) __nv_bfloat16 fa_buf[kFuseFb ? kDim : 1];
  float prep_sums[8];
  float beta;
#if LAOYAO_KDA_OUT_MXFP8
  alignas(4) uint8_t s_sf[4];
#endif
};

template <bool kFuseFb>
struct alignas(128) WsSmemT {
  StateT page[kWsPageStages][kPageElems];
  WsPageMeta page_meta[kWsPageStages];
  WsOpsBlockT<kFuseFb> ops[2][2];
  alignas(8) uint64_t state_full[kWsPageStages];
  alignas(8) uint64_t state_empty[kWsPageStages];
  alignas(8) uint64_t ops_full[2][2];
  alignas(8) uint64_t ops_done[2][2];
};

__device__ __forceinline__ void ws_load_page_hb(
    const KdaDecodeParams& p, uint32_t h, uint32_t b, StateT* page_dst,
    WsPageMeta* meta_dst, uint64_t* mbar, uint64_t pol) {
  const int32_t out_slot = p.out_state_indices[b];
  const int32_t in_slot = p.in_state_indices[b];
  const bool use_init = (out_slot > 0) && (in_slot > 0) && (!p.use_has_init || p.has_initial_state[b] != 0u);
  meta_dst->b = b;
  meta_dst->h = h;
  meta_dst->out_slot = out_slot;
  meta_dst->use_init = use_init ? 1u : 0u;
  if (use_init) {
    mbar_arrive_expect_tx_cta(mbar, kPageBytes);
    const StateT* src = p.ssm_state + int64_t(in_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems;
    constexpr uint32_t kChunkBytes = 16384u;
    constexpr uint32_t kNumChunks = kPageBytes / kChunkBytes;
    constexpr uint32_t kElemsPerChunk = kChunkBytes / sizeof(StateT);
#pragma unroll
    for (uint32_t i = 0; i < kNumChunks; ++i) {
      cp_async_bulk_evict(page_dst + i * kElemsPerChunk, src + i * kElemsPerChunk, kChunkBytes, mbar, pol);
    }
  } else {
    mbar_arrive_expect_tx_cta(mbar, 0u);
  }
}

template <bool kFuseFb>
__global__ __launch_bounds__(512, 1)
void kda_decode_ws_kernel(const __grid_constant__ KdaDecodeParams p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t cta = blockIdx.x;
  const uint32_t num_ctas = gridDim.x;
  const uint32_t total_items = p.B * p.H;
  if (cta >= total_items) {
    if (tid == 0u) {
      pdl_launch_dependents();
    }
    return;
  }
  const uint32_t count = (total_items - 1u - cta) / num_ctas + 1u;

  extern __shared__ uint8_t smem_raw[];
  WsSmemT<kFuseFb>& sm = *reinterpret_cast<WsSmemT<kFuseFb>*>(smem_raw);

  if (tid == 0u) {
#pragma unroll
    for (uint32_t i = 0; i < kWsPageStages; ++i) {
      mbar_init(&sm.state_full[i], 1u);
      mbar_init(&sm.state_empty[i], 256u);
    }
#pragma unroll
    for (uint32_t w = 0; w < 2; ++w) {
#pragma unroll
      for (uint32_t s = 0; s < 2; ++s) {
        mbar_init(&sm.ops_full[w][s], 128u);
        mbar_init(&sm.ops_done[w][s], 256u);
      }
    }
    mbar_init_fence();
  }
  __syncthreads();
  pdl_wait();

  if (tid < 256u) {
    // --- Scan Group (256 threads = 8 warps) ---
    const uint32_t lane = tid & 31u;
    const uint32_t base_row = tid >> 3;
    const uint32_t lane_in = tid & 7u;
    const uint32_t own_row = base_row + 32u * (lane_in >> 1);
    const float nw = (tid < 128u) ? load_norm_weight(p, tid) : 0.0f;

    if (tid == 0u) {
      const uint64_t pol = make_evict_first_policy();
#pragma unroll
      for (uint32_t s = 0; s < kWsPageStages; ++s) {
        if (s < count) {
          const uint32_t item = cta + s * num_ctas;
          const uint32_t pb = item / p.H;
          const uint32_t ph = item - pb * p.H;
          ws_load_page_hb(p, ph, pb, sm.page[s], &sm.page_meta[s], &sm.state_full[s], pol);
        }
      }
    }

    for (uint32_t j = 0u; j < count; ++j) {
      const uint32_t pbuf = j & kWsPageMask;
      const uint32_t pphase = (j >> kWsPageShift) & 1u;
      const uint32_t w = j & 1u;
      const uint32_t oslot = (j >> 1) & 1u;
      const uint32_t ophase = (j >> 2) & 1u;

      // Drain state_full & kick off next page DMA BEFORE waiting on ops_full!
      mbar_wait_cta(&sm.state_full[pbuf], pphase);
      const uint4 meta = *reinterpret_cast<const uint4*>(&sm.page_meta[pbuf]);
      asm volatile("" :: "r"(meta.x), "r"(meta.y), "r"(meta.z), "r"(meta.w) : "memory");
      const uint32_t b = meta.x;
      const uint32_t h = meta.y;
      const int32_t out_slot = static_cast<int32_t>(meta.z);
      const bool use_init = (meta.w != 0u);

      float2 hist[4][8];
      if (out_slot > 0) {
        if (use_init) {
#pragma unroll
          for (uint32_t r = 0; r < 4; ++r) {
            load_state_row_smem(sm.page[pbuf] + (base_row + 32u * r) * kDim, lane_in, hist[r]);
          }
#pragma unroll
          for (uint32_t r = 0; r < 4; ++r) {
            drain_reg_f32x2_8(hist[r]);
          }
          fence_async_shared_cta();
        } else {
#pragma unroll
          for (uint32_t r = 0; r < 4; ++r) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
              hist[r][i] = make_float2(0.0f, 0.0f);
            }
          }
        }
      }

      mbar_arrive(&sm.state_empty[pbuf]);
      if (tid == 0u && j + kWsPageStages < count) {
        mbar_wait_cta(&sm.state_empty[pbuf], pphase);
        const uint32_t next_item = cta + (j + kWsPageStages) * num_ctas;
        const uint32_t pb = next_item / p.H;
        const uint32_t ph = next_item - pb * p.H;
        ws_load_page_hb(p, ph, pb, sm.page[pbuf], &sm.page_meta[pbuf], &sm.state_full[pbuf], make_evict_first_policy());
      }

      mbar_wait_cta(&sm.ops_full[w][oslot], ophase);

      if (out_slot > 0) {
        WsOpsBlockT<kFuseFb>& op = sm.ops[w][oslot];
        float2 rk[8];
        load_vec16_smem(op.k, lane_in, rk);

        float2 dot0[4], dot1[4];
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          dot0[r] = make_float2(0.0f, 0.0f);
          dot1[r] = make_float2(0.0f, 0.0f);
        }
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          float2 d0, d1;
          load_vec4_chunk_smem(op.decay, lane_in, c, d0, d1);
#pragma unroll
          for (uint32_t r = 0; r < 4; ++r) {
            hist[r][2 * c + 0] = mul_f32x2(hist[r][2 * c + 0], d0);
            hist[r][2 * c + 1] = mul_f32x2(hist[r][2 * c + 1], d1);
            dot0[r] = fma_f32x2(hist[r][2 * c + 0], rk[2 * c + 0], dot0[r]);
            dot1[r] = fma_f32x2(hist[r][2 * c + 1], rk[2 * c + 1], dot1[r]);
          }
        }

        float p_row[4];
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          const float2 s = add_f32x2(dot0[r], dot1[r]);
          p_row[r] = s.x + s.y;
        }
        const float pred = reduce8_4rows(p_row[0], p_row[1], p_row[2], p_row[3], lane_in);
        const float u_own = (op.v[own_row] - pred) * op.beta;
        float u_s[4];
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          u_s[r] = __shfl_sync(0xFFFFFFFFu, u_own, (lane & ~7u) | (2u * r));
        }

        float2 out0[4], out1[4];
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          out0[r] = make_float2(0.0f, 0.0f);
          out1[r] = make_float2(0.0f, 0.0f);
        }
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          float2 q0, q1;
          load_vec4_chunk_smem(op.q, lane_in, c, q0, q1);
#pragma unroll
          for (uint32_t r = 0; r < 4; ++r) {
            const float2 ur2 = make_float2(u_s[r], u_s[r]);
            hist[r][2 * c + 0] = fma_f32x2(rk[2 * c + 0], ur2, hist[r][2 * c + 0]);
            hist[r][2 * c + 1] = fma_f32x2(rk[2 * c + 1], ur2, hist[r][2 * c + 1]);
            out0[r] = fma_f32x2(hist[r][2 * c + 0], q0, out0[r]);
            out1[r] = fma_f32x2(hist[r][2 * c + 1], q1, out1[r]);
          }
        }

#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          const float2 s = add_f32x2(out0[r], out1[r]);
          p_row[r] = s.x + s.y;
        }
        const float o_own = reduce8_4rows(p_row[0], p_row[1], p_row[2], p_row[3], lane_in);
        if ((lane_in & 1u) == 0u) {
          op.o[own_row] = o_own;
        }

        const uint64_t evict_pol = make_evict_first_policy();
        StateT* ssm_out_base =
            p.ssm_state + int64_t(out_slot) * p.ssm_slot_stride + int64_t(h) * kPageElems;
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          store_state_row_gmem_evict(ssm_out_base + int64_t(base_row + 32u * r) * kDim, lane_in, hist[r], evict_pol);
        }

        named_bar_sync<3, 256>();
        if (tid < 128u) {
          const float sumsq = compute_sumsq_128_nobar(op.o, lane);
          const float rstd = rsqrt_fast(sumsq * (1.0f / 128.0f) + p.norm_eps);
          const float og_sig = sigmoid_fast(__bfloat162float(op.o_gate[tid]));
          const float y = op.o[tid] * rstd * nw * og_sig;
#if LAOYAO_KDA_OUT_MXFP8
          store_head_mxfp8_128<4>(p, op.s_sf, y, int64_t(b), h, tid);
#else
          p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + tid] = __float2bfloat16(y);
#endif
        }
      }

      mbar_arrive(&sm.ops_done[w][oslot]);
    }
#if LAOYAO_KDA_OUT_MXFP8
    if (p.swizzled != 0u && (p.B & 127u) != 0u && tid < 32u) {
      const uint32_t rb_last = p.B >> 7;
      const uint32_t m_rem = p.B & 127u;
      for (uint32_t h_pad = cta; h_pad < p.H; h_pad += num_ctas) {
        zero_swizzled_pad_head(p.out_sf, h_pad, tid, p.H, rb_last, m_rem);
      }
    }
#endif
  } else {
    // --- 2 Prep Warpgroups (128 threads each, alternating every item!) ---
    const uint32_t w = (tid - 256u) >> 7;
    const uint32_t pt = (tid - 256u) & 127u;
    const uint32_t pwarp = pt >> 5;
    const uint32_t plane = pt & 31u;
    const uint32_t bar_id = 1u + w;
    const uint32_t d_proj = p.H * kDim;
    const uint32_t group = plane >> 2;
    const uint32_t quarter = plane & 3u;

    for (uint32_t j = w; j < count; j += 2u) {
      const uint32_t oslot = (j >> 1) & 1u;
      if (j >= 4u) {
        mbar_wait_cta(&sm.ops_done[w][oslot], ((j - 4u) >> 2) & 1u);
      }

      const uint32_t item = cta + j * num_ctas;
      const uint32_t b = item / p.H;
      const uint32_t h = item - b * p.H;
      const int32_t out_slot = p.out_state_indices[b];
      const int32_t in_slot = p.in_state_indices[b];
      const bool use_init = (out_slot > 0) && (in_slot > 0) && (!p.use_has_init || p.has_initial_state[b] != 0u);

      WsOpsBlockT<kFuseFb>& op = sm.ops[w][oslot];
      if (out_slot <= 0) {
#if LAOYAO_KDA_OUT_MXFP8
        zero_d128_head_mxfp8(p, int64_t(b), h, pt);
#else
        p.out[int64_t(b) * p.out_row_stride + int64_t(h) * p.out_head_stride + pt] = __float2bfloat16(0.0f);
#endif
        mbar_arrive(&sm.ops_full[w][oslot]);
        continue;
      }

      // Issue all Cold-L2 loads in parallel before any conversion or SFU math
      const float a_log_raw = __ldg(p.a_log + h);
      {
        const int64_t q_ch = int64_t(h) * kDim + pt;
        const int64_t k_ch = d_proj + q_ch;
        const int64_t v_ch = 2 * d_proj + q_ch;
        const int64_t x_row_base = int64_t(b) * p.qkv_row_stride;

        const float4 wq = ld_nc_f32x4(p.conv_weight + q_ch);
        const float4 wk = ld_nc_f32x4(p.conv_weight + k_ch);
        const float4 wv = ld_nc_f32x4(p.conv_weight + v_ch);
        const uint16_t xq_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + q_ch];
        const uint16_t xk_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + k_ch];
        const uint16_t xv_raw = reinterpret_cast<const uint16_t*>(p.qkv)[x_row_base + v_ch];
        op.o_gate[pt] = p.o_gate[int64_t(b) * p.og_row_stride + int64_t(h) * p.og_head_stride + pt];

        uint16_t qb0 = 0, qb1 = 0, qb2 = 0, kb0 = 0, kb1 = 0, kb2 = 0, vb0 = 0, vb1 = 0, vb2 = 0;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        if (use_init) {
          const int64_t slot_off = int64_t(in_slot) * p.conv_slot_stride;
          const int64_t cs_s = p.conv_ch_stride;
          const int64_t ts = p.conv_tap_stride;
          const int64_t qb = slot_off + q_ch * cs_s;
          const int64_t kb = slot_off + k_ch * cs_s;
          const int64_t vb = slot_off + v_ch * cs_s;
          if (p.conv_is_fp32) {
            const float* cs = static_cast<const float*>(p.conv_state);
            q0 = cs[qb];
            q1 = cs[qb + ts];
            q2 = cs[qb + 2 * ts];
            k0 = cs[kb];
            k1 = cs[kb + ts];
            k2 = cs[kb + 2 * ts];
            v0 = cs[vb];
            v1 = cs[vb + ts];
            v2 = cs[vb + 2 * ts];
          } else {
            const uint16_t* cs = static_cast<const uint16_t*>(p.conv_state);
            qb0 = cs[qb];
            qb1 = cs[qb + ts];
            qb2 = cs[qb + 2 * ts];
            kb0 = cs[kb];
            kb1 = cs[kb + ts];
            kb2 = cs[kb + 2 * ts];
            vb0 = cs[vb];
            vb1 = cs[vb + ts];
            vb2 = cs[vb + 2 * ts];
          }
        }
        uint16_t beta_raw = 0u;
        if (pt == 0u) {
          beta_raw = reinterpret_cast<const uint16_t*>(p.raw_beta)[int64_t(b) * p.beta_row_stride + h];
        }
        if (use_init && !p.conv_is_fp32) {
          q0 = bf16_bits_to_f32(qb0);
          q1 = bf16_bits_to_f32(qb1);
          q2 = bf16_bits_to_f32(qb2);
          k0 = bf16_bits_to_f32(kb0);
          k1 = bf16_bits_to_f32(kb1);
          k2 = bf16_bits_to_f32(kb2);
          v0 = bf16_bits_to_f32(vb0);
          v1 = bf16_bits_to_f32(vb1);
          v2 = bf16_bits_to_f32(vb2);
        }

        const float q_val = silu_fast(fmaf(q0, wq.x, fmaf(q1, wq.y, fmaf(q2, wq.z, bf16_bits_to_f32(xq_raw) * wq.w))));
        const float k_val = silu_fast(fmaf(k0, wk.x, fmaf(k1, wk.y, fmaf(k2, wk.z, bf16_bits_to_f32(xk_raw) * wk.w))));
        const float v_val = silu_fast(fmaf(v0, wv.x, fmaf(v1, wv.y, fmaf(v2, wv.z, bf16_bits_to_f32(xv_raw) * wv.w))));

        op.q[pt] = q_val;
        op.k[pt] = k_val;
        op.v[pt] = v_val;

        const float qw = warp_reduce_sum(q_val * q_val);
        const float kw = warp_reduce_sum(k_val * k_val);
        if (plane == 0u) {
          op.prep_sums[pwarp] = qw;
          op.prep_sums[4u + pwarp] = kw;
        }
        if (pt == 0u) {
          op.beta = sigmoid_fast(bf16_bits_to_f32(beta_raw));
        }

        // Write updated conv_state taps immediately so tap registers do not stay live across f_b_proj MMA
        store_conv_taps(p, out_slot, q_ch, q1, q2, *reinterpret_cast<const __nv_bfloat16*>(&xq_raw));
        store_conv_taps(p, out_slot, k_ch, k1, k2, *reinterpret_cast<const __nv_bfloat16*>(&xk_raw));
        store_conv_taps(p, out_slot, v_ch, v1, v2, *reinterpret_cast<const __nv_bfloat16*>(&xv_raw));
      }

      const float a_exp = exp_fast(a_log_raw);
      if constexpr (kFuseFb) {
        // Stage f_a into SMEM once across all 128 threads (eliminates 4x redundant gmem loads & frees 16 regs -> 0 spills!)
        op.fa_buf[pt] = p.raw_g_or_fa[int64_t(b) * p.g_row_stride + pt];
        named_bar_sync_dyn(bar_id, 128u);

        float rv0, rv1;
        {
          const int64_t row0 = int64_t(h * kDim + pwarp * 32u + group) * kDim;
          uint4 wlo[4], whi[4];
#pragma unroll
          for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t col = 32u * c + 8u * quarter;
            wlo[c] = ld_nc_u32x4(p.f_b_weight + row0 + col);
            whi[c] = ld_nc_u32x4(p.f_b_weight + row0 + 8 * kDim + col);
          }
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
          for (uint32_t c = 0; c < 4; ++c) {
            const uint4 fa = *reinterpret_cast<const uint4*>(op.fa_buf + 32u * c + 8u * quarter);
            mma_m16n8k16_bf16(d0, d1, d2, d3, wlo[c].x, whi[c].x, wlo[c].y, whi[c].y, fa.x, fa.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, wlo[c].z, whi[c].z, wlo[c].w, whi[c].w, fa.z, fa.w);
          }
          rv0 = (quarter & 1u) ? d2 : d0;
        }
        {
          const int64_t row1 = int64_t(h * kDim + pwarp * 32u + 16u + group) * kDim;
          uint4 wlo[4], whi[4];
#pragma unroll
          for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t col = 32u * c + 8u * quarter;
            wlo[c] = ld_nc_u32x4(p.f_b_weight + row1 + col);
            whi[c] = ld_nc_u32x4(p.f_b_weight + row1 + 8 * kDim + col);
          }
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
          for (uint32_t c = 0; c < 4; ++c) {
            const uint4 fa = *reinterpret_cast<const uint4*>(op.fa_buf + 32u * c + 8u * quarter);
            mma_m16n8k16_bf16(d0, d1, d2, d3, wlo[c].x, whi[c].x, wlo[c].y, whi[c].y, fa.x, fa.y);
            mma_m16n8k16_bf16(d0, d1, d2, d3, wlo[c].z, whi[c].z, wlo[c].w, whi[c].w, fa.z, fa.w);
          }
          rv1 = (quarter & 1u) ? d2 : d0;
        }
        const float raw_v = (quarter >> 1) ? rv1 : rv0;
        const float raw_g = __bfloat162float(__float2bfloat16(raw_v));
        const uint32_t fb_feat = (pwarp << 5) | ((quarter >> 1) << 4) | ((quarter & 1u) << 3) | group;
        const float dt = __ldg(p.dt_bias + int64_t(h) * kDim + fb_feat);
        op.decay[fb_feat] = compute_decay(a_exp, raw_g, dt, p.lower_bound, p.use_lower_bound);
      } else {
        const float raw_g = __bfloat162float(
            p.raw_g_or_fa[int64_t(b) * p.g_row_stride + int64_t(h) * p.g_head_stride + pt]);
        const float dt = __ldg(p.dt_bias + int64_t(h) * kDim + pt);
        op.decay[pt] = compute_decay(a_exp, raw_g, dt, p.lower_bound, p.use_lower_bound);
        named_bar_sync_dyn(bar_id, 128u);
      }

      const float q_sum = (op.prep_sums[0] + op.prep_sums[2]) + (op.prep_sums[1] + op.prep_sums[3]);
      const float k_sum = (op.prep_sums[4] + op.prep_sums[6]) + (op.prep_sums[5] + op.prep_sums[7]);
      op.q[pt] *= rsqrt_fast(q_sum + kL2NormEps) * p.scale;
      op.k[pt] *= rsqrt_fast(k_sum + kL2NormEps);

      mbar_arrive(&sm.ops_full[w][oslot]);
    }
  }
  __syncthreads();
  if (tid == 0u) {
    pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Host Caching & Launch Helpers (100% CUDA Graph Safe)
// ---------------------------------------------------------------------------

std::atomic<int> g_sm_count_cache[kMaxCachedDevices]{};

template <auto KernelFn>
inline void ensure_decode_smem_configured(int dev_id, size_t smem_bytes) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    if (configured[dev_id].load(std::memory_order_acquire) != 0u) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    configured[dev_id].store(1u, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  }
}

inline uint32_t get_sm_count_cached(int dev_id) {
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    int cached = g_sm_count_cache[dev_id].load(std::memory_order_acquire);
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

template <bool kFuseFb>
inline void launch_cluster_regime(
    int dev_id, uint32_t cluster_size, const KdaDecodeParams& params, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(cluster_size, params.H, params.B);
  cfg.blockDim = dim3(kFuseFb ? 160u : 128u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = cluster_size;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  if (cluster_size == 8u) {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_decode_cluster_kernel<8u, kFuseFb>, params));
  } else if (cluster_size == 4u) {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_decode_cluster_kernel<4u, kFuseFb>, params));
  } else {
    constexpr size_t kC2SmemBytes = sizeof(Cluster2SmemT<kFuseFb>);
    static_assert(kC2SmemBytes <= 56u * 1024u, "Cluster2Smem exceeds 4 CTAs/SM budget");
    ensure_decode_smem_configured<kda_decode_cluster2_kernel<kFuseFb>>(dev_id, kC2SmemBytes);
    cfg.dynamicSmemBytes = kC2SmemBytes;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_decode_cluster2_kernel<kFuseFb>, params));
  }
}

template <bool kFuseFb>
inline void launch_wide_regime(const KdaDecodeParams& params, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(params.H, params.B, 1u);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_decode_wide_kernel<kFuseFb>, params));
}

template <bool kFuseFb>
inline void launch_ws_regime(int dev_id, uint32_t sm_count, const KdaDecodeParams& params, cudaStream_t stream) {
  constexpr size_t kWsSmemBytes = sizeof(WsSmemT<kFuseFb>);
  static_assert(kWsSmemBytes <= 227u * 1024u, "WsSmem exceeds Blackwell 227 KiB budget");
  ensure_decode_smem_configured<kda_decode_ws_kernel<kFuseFb>>(dev_id, kWsSmemBytes);

  const uint64_t items = uint64_t(params.B) * uint64_t(params.H);
  const uint32_t grid_ctas = (items < uint64_t(sm_count)) ? static_cast<uint32_t>(items) : sm_count;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kWsSmemBytes;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kda_decode_ws_kernel<kFuseFb>, params));
}

template <bool kFuseFb>
inline void dispatch_kda_decode(int dev_id, const KdaDecodeParams& params, cudaStream_t stream) {
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint64_t items = uint64_t(params.B) * uint64_t(params.H);

  // Dynamic multi-regime selection purely from (B, H, sm_count) — zero shape whitelists:
  //   - Low concurrency  : Cluster-Split 8 (items*4 <= S) -> Cluster-Split 4 (items*4 <= 3*S)
  //                        -> Cluster-Split 2 (items*2 <= 3*S, 1-wave @ 3-4 CTAs/SM)
  //   - Mid concurrency  : Chunked 32-row Wide (3 CTAs/SM, 1-wave up to 3*S items)
  //   - High concurrency : Persistent Warp-Specialized (1 CTA/SM, multi-buffered bulk + dual-Prep warpgroups)
  if (items * 4ull <= uint64_t(sm_count)) {
    launch_cluster_regime<kFuseFb>(dev_id, 8u, params, stream);
  } else if (items * 4ull <= uint64_t(sm_count) * 3ull) {
    launch_cluster_regime<kFuseFb>(dev_id, 4u, params, stream);
  } else if (items * 2ull <= uint64_t(sm_count) * 3ull) {
    launch_cluster_regime<kFuseFb>(dev_id, 2u, params, stream);
  } else if (items <= uint64_t(sm_count) * 3ull) {
    launch_wide_regime<kFuseFb>(params, stream);
  } else {
    launch_ws_regime<kFuseFb>(dev_id, sm_count, params, stream);
  }
}

// ---------------------------------------------------------------------------
// DType Helpers & TVM-FFI Entrypoint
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

inline bool is_u8_or_bool(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return (dt.code == kDLUInt || dt.code == kDLBool) && dt.bits == 8 && dt.lanes == 1;
}

#if LAOYAO_KDA_OUT_MXFP8
inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}
#endif

void RunKdaFusedDecode(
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
    tvm::ffi::TensorView in_state_indices,
    tvm::ffi::TensorView out_state_indices,
    tvm::ffi::TensorView has_initial_state,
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
    int32_t use_has_init
#if LAOYAO_KDA_OUT_MXFP8
    , int32_t swizzled
#endif
    ) {
  TVM_FFI_ICHECK_EQ(qkv.device().device_type, kDLCUDA);
  const int dev_id = qkv.device().device_id;

#if LAOYAO_KDA_OUT_MXFP8
  TVM_FFI_ICHECK(is_bf16(qkv) && is_bf16(raw_g_or_fa) && is_bf16(raw_beta) && is_bf16(o_gate));
  TVM_FFI_ICHECK(is_u8(out_q) && is_u8(out_sf));
#else
  TVM_FFI_ICHECK(is_bf16(qkv) && is_bf16(raw_g_or_fa) && is_bf16(raw_beta) && is_bf16(o_gate) && is_bf16(out));
#endif
  TVM_FFI_ICHECK(is_fp32(conv_weight) && is_fp32(a_log) && is_fp32(dt_bias));
  TVM_FFI_ICHECK(is_bf16(norm_weight) || is_fp32(norm_weight));
  TVM_FFI_ICHECK(is_bf16(conv_state) || is_fp32(conv_state));
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK(is_bf16(ssm_state));
  } else {
    TVM_FFI_ICHECK(is_fp32(ssm_state));
  }
  TVM_FFI_ICHECK(is_i32(in_state_indices) && is_i32(out_state_indices));

  TVM_FFI_ICHECK_EQ(qkv.ndim(), 2);
  const int64_t B64 = qkv.size(0);
  const int64_t dim3 = qkv.size(1);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GT(dim3, 0);
  TVM_FFI_ICHECK_EQ(dim3 % (3 * kDim), 0);
  const int64_t H64 = dim3 / (3 * kDim);
  const int64_t D64 = H64 * kDim;

  TVM_FFI_ICHECK_EQ(qkv.stride(1), 1);
  TVM_FFI_ICHECK_EQ(raw_beta.ndim(), 2);
  TVM_FFI_ICHECK_EQ(raw_beta.size(0), B64);
  TVM_FFI_ICHECK_EQ(raw_beta.size(1), H64);
  TVM_FFI_ICHECK(H64 == 1 || raw_beta.stride(1) == 1);

  int64_t og_row_stride = 0;
  int64_t og_head_stride = kDim;
  if (o_gate.ndim() == 3) {
    TVM_FFI_ICHECK_EQ(o_gate.size(0), B64);
    TVM_FFI_ICHECK_EQ(o_gate.size(1), H64);
    TVM_FFI_ICHECK_EQ(o_gate.size(2), static_cast<int64_t>(kDim));
    TVM_FFI_ICHECK_EQ(o_gate.stride(2), 1);
    og_row_stride = o_gate.stride(0);
    og_head_stride = o_gate.stride(1);
  } else {
    TVM_FFI_ICHECK_EQ(o_gate.ndim(), 2);
    TVM_FFI_ICHECK_EQ(o_gate.size(0), B64);
    TVM_FFI_ICHECK_EQ(o_gate.size(1), D64);
    TVM_FFI_ICHECK_EQ(o_gate.stride(1), 1);
    og_row_stride = o_gate.stride(0);
  }

  int64_t g_row_stride = 0;
  int64_t g_head_stride = kDim;
  if (fuse_fb != 0) {
    TVM_FFI_ICHECK(is_bf16(f_b_weight) && f_b_weight.ndim() == 2 && f_b_weight.IsContiguous());
    TVM_FFI_ICHECK_EQ(f_b_weight.size(0), D64);
    TVM_FFI_ICHECK_EQ(f_b_weight.size(1), static_cast<int64_t>(kDim));
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 2);
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), B64);
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), static_cast<int64_t>(kDim));
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 1);
    g_row_stride = raw_g_or_fa.stride(0);
  } else {
    if (raw_g_or_fa.ndim() == 3) {
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), B64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), H64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(2), static_cast<int64_t>(kDim));
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(2), 1);
      g_row_stride = raw_g_or_fa.stride(0);
      g_head_stride = raw_g_or_fa.stride(1);
    } else {
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 2);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(0), B64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.size(1), D64);
      TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 1);
      g_row_stride = raw_g_or_fa.stride(0);
    }
  }

  TVM_FFI_ICHECK_EQ(conv_weight.ndim(), 2);
  TVM_FFI_ICHECK(conv_weight.IsContiguous());
  TVM_FFI_ICHECK_EQ(conv_weight.size(0), dim3);
  TVM_FFI_ICHECK_EQ(conv_weight.size(1), 4);

  TVM_FFI_ICHECK_EQ(a_log.ndim(), 1);
  TVM_FFI_ICHECK(a_log.IsContiguous());
  TVM_FFI_ICHECK_EQ(a_log.size(0), H64);

  TVM_FFI_ICHECK(dt_bias.IsContiguous());
  TVM_FFI_ICHECK(
      (dt_bias.ndim() == 2 && dt_bias.size(0) == H64 && dt_bias.size(1) == static_cast<int64_t>(kDim)) ||
      (dt_bias.ndim() == 1 && dt_bias.size(0) == D64));

  TVM_FFI_ICHECK_EQ(norm_weight.ndim(), 1);
  TVM_FFI_ICHECK(norm_weight.IsContiguous());
  TVM_FFI_ICHECK_EQ(norm_weight.size(0), static_cast<int64_t>(kDim));

  TVM_FFI_ICHECK_EQ(conv_state.ndim(), 3);
  TVM_FFI_ICHECK_GE(conv_state.size(0), 1);
  TVM_FFI_ICHECK_EQ(conv_state.size(1), dim3);
  TVM_FFI_ICHECK_GE(conv_state.size(2), 3);
  TVM_FFI_ICHECK(conv_state.stride(1) == 1 || conv_state.stride(2) == 1);

  TVM_FFI_ICHECK_EQ(ssm_state.ndim(), 4);
  TVM_FFI_ICHECK_GE(ssm_state.size(0), 1);
  TVM_FFI_ICHECK_EQ(ssm_state.size(1), H64);
  TVM_FFI_ICHECK_EQ(ssm_state.size(2), static_cast<int64_t>(kDim));
  TVM_FFI_ICHECK_EQ(ssm_state.size(3), static_cast<int64_t>(kDim));
  TVM_FFI_ICHECK_EQ(ssm_state.stride(3), 1);
  TVM_FFI_ICHECK_EQ(ssm_state.stride(2), static_cast<int64_t>(kDim));
  TVM_FFI_ICHECK(H64 == 1 || ssm_state.stride(1) == static_cast<int64_t>(kPageElems));

  TVM_FFI_ICHECK_EQ(in_state_indices.ndim(), 1);
  TVM_FFI_ICHECK(in_state_indices.IsContiguous());
  TVM_FFI_ICHECK_EQ(in_state_indices.size(0), B64);

  TVM_FFI_ICHECK_EQ(out_state_indices.ndim(), 1);
  TVM_FFI_ICHECK(out_state_indices.IsContiguous());
  TVM_FFI_ICHECK_EQ(out_state_indices.size(0), B64);

  if (use_has_init != 0) {
    TVM_FFI_ICHECK(is_u8_or_bool(has_initial_state));
    TVM_FFI_ICHECK_EQ(has_initial_state.ndim(), 1);
    TVM_FFI_ICHECK(has_initial_state.IsContiguous());
    TVM_FFI_ICHECK_EQ(has_initial_state.size(0), B64);
  }

#if LAOYAO_KDA_OUT_MXFP8
  TVM_FFI_ICHECK_EQ(out_q.ndim(), 2);
  TVM_FFI_ICHECK(out_q.IsContiguous());
  TVM_FFI_ICHECK_EQ(out_q.size(0), B64);
  TVM_FFI_ICHECK_EQ(out_q.size(1), D64);
  TVM_FFI_ICHECK(out_sf.IsContiguous());
  if (swizzled != 0) {
    const int64_t padded_B = ((B64 + 127) / 128) * 128;
    TVM_FFI_ICHECK_EQ(out_sf.numel(), padded_B * H64 * 4);
  } else {
    TVM_FFI_ICHECK_EQ(out_sf.ndim(), 2);
    TVM_FFI_ICHECK_EQ(out_sf.size(0), B64);
    TVM_FFI_ICHECK_EQ(out_sf.size(1), H64 * 4);
  }

  if (B64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out_q.data_ptr()) & 15u, 0u);
  if (swizzled != 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out_sf.data_ptr()) & 15u, 0u);
  }
#else
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.size(0), B64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kDim));
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  if (B64 == 0) {
    return;
  }
#endif

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(conv_weight.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ((static_cast<uint64_t>(ssm_state.stride(0)) * sizeof(StateT)) & 15ull, 0ull);
  if (fuse_fb != 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(f_b_weight.data_ptr()) & 15u, 0u);
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  KdaDecodeParams params{};
  params.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  params.raw_g_or_fa = static_cast<const __nv_bfloat16*>(raw_g_or_fa.data_ptr());
  params.f_b_weight = (fuse_fb != 0) ? static_cast<const __nv_bfloat16*>(f_b_weight.data_ptr()) : nullptr;
  params.raw_beta = static_cast<const __nv_bfloat16*>(raw_beta.data_ptr());
  params.o_gate = static_cast<const __nv_bfloat16*>(o_gate.data_ptr());
  params.conv_weight = static_cast<const float4*>(conv_weight.data_ptr());
  params.a_log = static_cast<const float*>(a_log.data_ptr());
  params.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
  params.norm_weight = norm_weight.data_ptr();
  params.conv_state = conv_state.data_ptr();
  params.ssm_state = static_cast<StateT*>(ssm_state.data_ptr());
  params.in_state_indices = static_cast<const int32_t*>(in_state_indices.data_ptr());
  params.out_state_indices = static_cast<const int32_t*>(out_state_indices.data_ptr());
  params.has_initial_state =
      (use_has_init != 0) ? static_cast<const uint8_t*>(has_initial_state.data_ptr()) : nullptr;
#if LAOYAO_KDA_OUT_MXFP8
  params.out_q = static_cast<uint8_t*>(out_q.data_ptr());
  params.out_sf = static_cast<uint8_t*>(out_sf.data_ptr());
#else
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
#endif

  params.qkv_row_stride = qkv.stride(0);
  params.g_row_stride = g_row_stride;
  params.g_head_stride = g_head_stride;
  params.beta_row_stride = raw_beta.stride(0);
  params.og_row_stride = og_row_stride;
  params.og_head_stride = og_head_stride;
#if !LAOYAO_KDA_OUT_MXFP8
  params.out_row_stride = out.stride(0);
  params.out_head_stride = out.stride(1);
#endif
  params.conv_slot_stride = conv_state.stride(0);
  params.conv_ch_stride = conv_state.stride(1);
  params.conv_tap_stride = conv_state.stride(2);
  params.ssm_slot_stride = ssm_state.stride(0);

  params.B = static_cast<uint32_t>(B64);
  params.H = static_cast<uint32_t>(H64);
  params.scale = static_cast<float>(scale);
  params.lower_bound = static_cast<float>(lower_bound);
  params.norm_eps = static_cast<float>(norm_eps);
  params.use_lower_bound = (use_lower_bound != 0) ? 1u : 0u;
  params.use_has_init = (use_has_init != 0) ? 1u : 0u;
  params.conv_is_fp32 = is_fp32(conv_state) ? 1u : 0u;
  params.nw_is_fp32 = is_fp32(norm_weight) ? 1u : 0u;
  params.fa_aligned_16 =
      (((reinterpret_cast<uintptr_t>(raw_g_or_fa.data_ptr()) & 15u) == 0u) &&
       ((static_cast<uint64_t>(g_row_stride) & 7ull) == 0ull))
          ? 1u
          : 0u;
#if LAOYAO_KDA_OUT_MXFP8
  params.swizzled = (swizzled != 0) ? 1u : 0u;
#endif

  if (fuse_fb != 0) {
    dispatch_kda_decode<true>(dev_id, params, stream);
  } else {
    dispatch_kda_decode<false>(dev_id, params, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaFusedDecode);
