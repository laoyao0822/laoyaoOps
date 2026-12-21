// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for `attn_residual_mxfp8_quant`
// (Fused Kimi-K3.1-Pro Attention Residual + Output RMSNorm + OCP MXFP8 1x32 UE8M0 RCEIL Quant).
//
// Three compile-time AOT build units (selected via -DLAOYAO_ATTN_RES_MODE=...):
//   - MODE == 0 : Universal Dynamic-H (`hidden_size="dynamic"`): any H > 0 (H % 32 == 0),
//                 any T >= 0, 0 <= nvb <= 255, full delta/block_write_idx/aux_out/out_norm_w/
//                 return_bf16, linear & SWIZZLE_32_4_4 in-kernel zero-padding.
//   - MODE == 1 : H=7168 Decode / Small-T Cooperative 128-bit Scatter-Reduce Cluster Kernel
//                 (`hidden_size=7168, phase="decode"`): adaptive C=7 (128t, T*7<=SMs) & C=4
//                 (224t, T*7>SMs), 8 elems/thread (4 lanes/MXFP8 group, 2 warp shuffles for amax,
//                 2 shuffles for 4-byte packed st.global.u32 scale), zero-CTA padding zeroing
//                 overlapped with DSMEM flight, compile-time N=1..9, zero spills.
//   - MODE == 2 : H=7168 Prefill Persistent Warp-Specialized 1D TMA + TMEM Online-Softmax Kernel
//                 (`hidden_size=7168, phase="prefill"`): dedicated zero-TMEM 256-bit v8 `nvb==0`
//                 (adaptive 14w x 1c for T<=SMs, 7w x 2c for T>SMs) + persistent TMA+TMEM for
//                 N=2..9 with zero-SMEM warp-native MXFP8 epilogue (4 lanes/group on slices 0..2,
//                 8 lanes/group on slice 3), warp-packed 32-bit scale stores, zero-CTA padding
//                 zeroing on trailing CTAs, zero spills.
//
// All MXFP8 scale & quantization math uses explicit non-FTZ inline PTX (`mul.rn.f32`,
// `mul.rn.f32x2`, `abs.f32`, `max.f32`, `cvt.rn.satfinite.e4m3x2.f32`).
// Zero libtorch, zero cutlass runtime, TVM-FFI env stream, CUDA Graph & PDL enabled.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_ATTN_RES_MODE
#error "LAOYAO_ATTN_RES_MODE must be defined (0=dynamic, 1=decode, 2=prefill)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

using bf16_t = __nv_bfloat16;
constexpr float kLog2E = 1.4426950408889634f;

#if LAOYAO_ATTN_RES_MODE == 1 || LAOYAO_ATTN_RES_MODE == 2
constexpr int kFastH = 7168;
constexpr int kFastG = 224;           // 7168 / 32
constexpr int kFastColBlocks = 56;    // 224 / 4 (exact, zero col padding)
constexpr float kInvFastH = 1.0f / 7168.0f;
constexpr int kMaxCachedDevices = 64;

inline int get_device_sm_count(int dev_id) {
  static std::atomic<int> cached[kMaxCachedDevices]{};
  if (dev_id >= 0 && dev_id < kMaxCachedDevices) {
    int sm = cached[dev_id].load(std::memory_order_acquire);
    if (sm > 0) return sm;
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
    cached[dev_id].store(sm, std::memory_order_release);
    return sm;
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  return sm;
}
#endif

#if LAOYAO_ATTN_RES_MODE == 2
template <auto KernelFn>
inline void ensure_smem_configured(int dev_id, size_t smem_bytes) {
  if (smem_bytes <= 48 * 1024) return;
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && dev_id < kMaxCachedDevices) {
    if (configured[dev_id].load(std::memory_order_acquire) != 0u) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    configured[dev_id].store(1u, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
}
#endif

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

#if LAOYAO_ATTN_RES_MODE == 2
template <int Begin, int End, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
  if constexpr (Begin < End) {
    fn(std::integral_constant<int, Begin>{});
    static_for<Begin + 1, End>(fn);
  }
}
#endif

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (Memory, BF16x2, FP32x2, Non-FTZ MXFP8)
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
  float lo, hi;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;"
      : "=f"(lo), "=f"(hi)
      : "r"(w));
  return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

__device__ __forceinline__ float2 f32x2_add(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 r;
  asm("add.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t&>(r))
      : "l"(reinterpret_cast<const uint64_t&>(a)),
        "l"(reinterpret_cast<const uint64_t&>(b)));
  return r;
#else
  return make_float2(a.x + b.x, a.y + b.y);
#endif
}

__device__ __forceinline__ uint32_t add3_bf16x2_f32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t out;
  asm("{ .reg .b32 alo, ahi, blo, bhi; .reg .b64 f0, f1; "
      "shl.b32 alo, %1, 16; and.b32 ahi, %1, 0xffff0000; "
      "shl.b32 blo, %2, 16; and.b32 bhi, %2, 0xffff0000; "
      "mov.b64 f0, {alo, ahi}; mov.b64 f1, {blo, bhi}; "
      "add.rn.f32x2 f0, f0, f1; "
      "shl.b32 blo, %3, 16; and.b32 bhi, %3, 0xffff0000; "
      "mov.b64 f1, {blo, bhi}; "
      "add.rn.f32x2 f0, f0, f1; "
      "mov.b64 {alo, ahi}, f0; "
      "cvt.rn.bf16x2.f32 %0, ahi, alo; }"
      : "=r"(out)
      : "r"(a), "r"(b), "r"(c));
  return out;
#else
  const float2 s = f32x2_add(f32x2_add(unpack_bf16x2(a), unpack_bf16x2(b)), unpack_bf16x2(c));
  return pack_bf16x2(s.x, s.y);
#endif
}

__device__ __forceinline__ void add_bf16x8_inplace(uint4& a, uint4 b) {
  a.x = add_bf16x2(a.x, b.x);
  a.y = add_bf16x2(a.y, b.y);
  a.z = add_bf16x2(a.z, b.z);
  a.w = add_bf16x2(a.w, b.w);
}

__device__ __forceinline__ void add3_bf16x8_f32_inplace(uint4& a, uint4 b, uint4 c) {
  a.x = add3_bf16x2_f32(a.x, b.x, c.x);
  a.y = add3_bf16x2_f32(a.y, b.y, c.y);
  a.z = add3_bf16x2_f32(a.z, b.z, c.z);
  a.w = add3_bf16x2_f32(a.w, b.w, c.w);
}

// Explicit non-FTZ FP32x2 multiply (safe even under --use_fast_math).
__device__ __forceinline__ float2 f32x2_mul(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 r;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t&>(r))
      : "l"(reinterpret_cast<const uint64_t&>(a)),
        "l"(reinterpret_cast<const uint64_t&>(b)));
  return r;
#else
  float rx, ry;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(rx) : "f"(a.x), "f"(b.x));
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(ry) : "f"(a.y), "f"(b.y));
  return make_float2(rx, ry);
#endif
}

__device__ __forceinline__ float2 f32x2_fma(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 r;
  asm("fma.rn.f32x2 %0, %1, %2, %3;"
      : "=l"(reinterpret_cast<uint64_t&>(r))
      : "l"(reinterpret_cast<const uint64_t&>(a)),
        "l"(reinterpret_cast<const uint64_t&>(b)),
        "l"(reinterpret_cast<const uint64_t&>(c)));
  return r;
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_rcpf(float x) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float max_f32(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

#if LAOYAO_ATTN_RES_MODE == 1 || LAOYAO_ATTN_RES_MODE == 2
__device__ __forceinline__ float mul_rn_f32_noftz(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
#endif

#if LAOYAO_ATTN_RES_MODE == 2
__device__ __forceinline__ void sq_accum_and_mul_w_bf16x2(
    uint32_t xw, uint32_t ww, float& a0, float& a1, float& hw0, float& hw1) {
  asm("{ .reg .b32 xlo, xhi, wlo, whi; .reg .b64 x2, w2, c2, d2, hw2; "
      "shl.b32 xlo, %4, 16; and.b32 xhi, %4, 0xffff0000; "
      "shl.b32 wlo, %5, 16; and.b32 whi, %5, 0xffff0000; "
      "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi}; mov.b64 c2, {%6, %7}; "
      "fma.rn.f32x2 d2, x2, x2, c2; "
      "mul.rn.f32x2 hw2, x2, w2; "
      "mov.b64 {%0, %1}, d2; mov.b64 {%2, %3}, hw2; }"
      : "=f"(a0), "=f"(a1), "=f"(hw0), "=f"(hw1)
      : "r"(xw), "r"(ww), "f"(a0), "f"(a1));
}

__device__ __forceinline__ void mul_f32x2_scalar(
    float x0, float x1, float s, float& y0, float& y1) {
  asm("{ .reg .b64 x2, s2, y2; "
      "mov.b64 x2, {%2, %3}; mov.b64 s2, {%4, %4}; "
      "mul.rn.f32x2 y2, x2, s2; mov.b64 {%0, %1}, y2; }"
      : "=f"(y0), "=f"(y1)
      : "f"(x0), "f"(x1), "f"(s));
}

__device__ __forceinline__ float absmax4_f32(float v0, float v1, float v2, float v3) {
  float out;
  asm("{ .reg .f32 a0, a1, a2, a3, m0, m1, r; "
      "abs.f32 a0, %1; abs.f32 a1, %2; abs.f32 a2, %3; abs.f32 a3, %4; "
      "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
      "max.f32 r, m0, m1; "
      "max.f32 %0, r, 0f00000000; }"
      : "=f"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
}
#endif

__device__ __forceinline__ float absmax8_f32(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
  float out;
  asm("{ .reg .f32 a<8>, m<6>, r; "
      "abs.f32 a0, %1; abs.f32 a1, %2; abs.f32 a2, %3; abs.f32 a3, %4; "
      "abs.f32 a4, %5; abs.f32 a5, %6; abs.f32 a6, %7; abs.f32 a7, %8; "
      "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
      "max.f32 m2, a4, a5; max.f32 m3, a6, a7; "
      "max.f32 m4, m0, m1; max.f32 m5, m2, m3; "
      "max.f32 r, m4, m5; "
      "max.f32 %0, r, 0f00000000; }"
      : "=f"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  return out;
}

// Exact bit-level OCP MXFP8 UE8M0 RCEIL scale (non-FTZ, matches `mxfp8_quant` bit-for-bit).
__device__ __forceinline__ void compute_mxfp8_scale(float amax, uint32_t& sf, float& inv_scale) {
  asm("{ .reg .f32 norm; "
      ".reg .u32 bits, exp, mant, bump, sf_r, inv_bits; "
      ".reg .pred p_pos, p_m_nz, p_exp_nz, p_m_gt, p_ok, p_bump, p_sf254; "
      "mul.rn.f32 norm, %2, 0f3b124925; "
      "setp.gt.f32 p_pos, norm, 0f00000000; "
      "mov.b32 bits, norm; "
      "bfe.u32 exp, bits, 23, 8; "
      "and.b32 mant, bits, 0x007fffff; "
      "setp.ne.u32 p_m_nz, mant, 0; "
      "setp.ne.u32 p_exp_nz, exp, 0; "
      "setp.gt.u32 p_m_gt, mant, 0x00400000; "
      "or.pred p_ok, p_exp_nz, p_m_gt; "
      "and.pred p_bump, p_m_nz, p_ok; "
      "selp.u32 bump, 1, 0, p_bump; "
      "add.u32 sf_r, exp, bump; "
      "min.u32 sf_r, sf_r, 254; "
      "selp.u32 sf_r, sf_r, 0, p_pos; "
      "setp.eq.u32 p_sf254, sf_r, 254; "
      "sub.u32 inv_bits, 254, sf_r; "
      "shl.b32 inv_bits, inv_bits, 23; "
      "selp.u32 inv_bits, 0x00400000, inv_bits, p_sf254; "
      "mov.u32 %0, sf_r; "
      "mov.b32 %1, inv_bits; }"
      : "=r"(sf), "=f"(inv_scale)
      : "f"(amax));
}

// Non-FTZ 2-wide FP32 scale + E4M3FN satfinite conversion + 64-bit store (8 x fp8).
__device__ __forceinline__ void quant_store_e4m3x8(
    void* ptr,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float inv_scale) {
  asm volatile(
      "{ .reg .b64 s2, p<4>; .reg .f32 z<8>; .reg .b16 q<4>; .reg .b32 w0, w1; "
      "mov.b64 s2, {%9, %9}; "
      "mov.b64 p0, {%1, %2}; mul.rn.f32x2 p0, p0, s2; mov.b64 {z0, z1}, p0; "
      "mov.b64 p1, {%3, %4}; mul.rn.f32x2 p1, p1, s2; mov.b64 {z2, z3}, p1; "
      "mov.b64 p2, {%5, %6}; mul.rn.f32x2 p2, p2, s2; mov.b64 {z4, z5}, p2; "
      "mov.b64 p3, {%7, %8}; mul.rn.f32x2 p3, p3, s2; mov.b64 {z6, z7}, p3; "
      "cvt.rn.satfinite.e4m3x2.f32 q0, z1, z0; "
      "cvt.rn.satfinite.e4m3x2.f32 q1, z3, z2; "
      "cvt.rn.satfinite.e4m3x2.f32 q2, z5, z4; "
      "cvt.rn.satfinite.e4m3x2.f32 q3, z7, z6; "
      "mov.b32 w0, {q0, q1}; mov.b32 w1, {q2, q3}; "
      "st.global.v2.b32 [%0], {w0, w1}; }"
      :
      : "l"(ptr),
        "f"(y0), "f"(y1), "f"(y2), "f"(y3),
        "f"(y4), "f"(y5), "f"(y6), "f"(y7),
        "f"(inv_scale)
      : "memory");
}

#if LAOYAO_ATTN_RES_MODE == 2
// Non-FTZ 2-wide FP32 scale + E4M3FN satfinite conversion + 128-bit store (16 x fp8).
__device__ __forceinline__ void quant_store_e4m3x16(
    void* ptr, const float (&y)[16], float inv_scale) {
  asm volatile(
      "{ .reg .b64 s2, p<8>; .reg .f32 z<16>; .reg .b16 q<8>; .reg .b32 w<4>; "
      "mov.b64 s2, {%17, %17}; "
      "mov.b64 p0, {%1, %2};   mul.rn.f32x2 p0, p0, s2; mov.b64 {z0, z1}, p0; "
      "mov.b64 p1, {%3, %4};   mul.rn.f32x2 p1, p1, s2; mov.b64 {z2, z3}, p1; "
      "mov.b64 p2, {%5, %6};   mul.rn.f32x2 p2, p2, s2; mov.b64 {z4, z5}, p2; "
      "mov.b64 p3, {%7, %8};   mul.rn.f32x2 p3, p3, s2; mov.b64 {z6, z7}, p3; "
      "mov.b64 p4, {%9, %10};  mul.rn.f32x2 p4, p4, s2; mov.b64 {z8, z9}, p4; "
      "mov.b64 p5, {%11, %12}; mul.rn.f32x2 p5, p5, s2; mov.b64 {z10, z11}, p5; "
      "mov.b64 p6, {%13, %14}; mul.rn.f32x2 p6, p6, s2; mov.b64 {z12, z13}, p6; "
      "mov.b64 p7, {%15, %16}; mul.rn.f32x2 p7, p7, s2; mov.b64 {z14, z15}, p7; "
      "cvt.rn.satfinite.e4m3x2.f32 q0, z1, z0; "
      "cvt.rn.satfinite.e4m3x2.f32 q1, z3, z2; "
      "cvt.rn.satfinite.e4m3x2.f32 q2, z5, z4; "
      "cvt.rn.satfinite.e4m3x2.f32 q3, z7, z6; "
      "cvt.rn.satfinite.e4m3x2.f32 q4, z9, z8; "
      "cvt.rn.satfinite.e4m3x2.f32 q5, z11, z10; "
      "cvt.rn.satfinite.e4m3x2.f32 q6, z13, z12; "
      "cvt.rn.satfinite.e4m3x2.f32 q7, z15, z14; "
      "mov.b32 w0, {q0, q1}; mov.b32 w1, {q2, q3}; "
      "mov.b32 w2, {q4, q5}; mov.b32 w3, {q6, q7}; "
      "st.global.v4.b32 [%0], {w0, w1, w2, w3}; }"
      :
      : "l"(ptr),
        "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]),
        "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]),
        "f"(y[8]), "f"(y[9]), "f"(y[10]), "f"(y[11]),
        "f"(y[12]), "f"(y[13]), "f"(y[14]), "f"(y[15]),
        "f"(inv_scale)
      : "memory");
}

// Non-FTZ 2-wide FP32 scale + E4M3FN satfinite conversion + 32-bit store (4 x fp8).
__device__ __forceinline__ void quant_store_e4m3x4(
    void* ptr, float y0, float y1, float y2, float y3, float inv_scale) {
  asm volatile(
      "{ .reg .b64 s2, p0, p1; .reg .f32 z<4>; .reg .b16 q0, q1; .reg .b32 w0; "
      "mov.b64 s2, {%5, %5}; "
      "mov.b64 p0, {%1, %2}; mul.rn.f32x2 p0, p0, s2; mov.b64 {z0, z1}, p0; "
      "mov.b64 p1, {%3, %4}; mul.rn.f32x2 p1, p1, s2; mov.b64 {z2, z3}, p1; "
      "cvt.rn.satfinite.e4m3x2.f32 q0, z1, z0; "
      "cvt.rn.satfinite.e4m3x2.f32 q1, z3, z2; "
      "mov.b32 w0, {q0, q1}; "
      "st.global.u32 [%0], w0; }"
      :
      : "l"(ptr), "f"(y0), "f"(y1), "f"(y2), "f"(y3), "f"(inv_scale)
      : "memory");
}
#endif

__device__ __forceinline__ void st_u32(void* ptr, uint32_t val) {
  asm volatile("st.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_u8(void* ptr, uint32_t val) {
  asm volatile("st.global.u8 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

#if LAOYAO_ATTN_RES_MODE == 0
__device__ __forceinline__ uint4 ld_global_cg_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}
#endif

__device__ __forceinline__ uint4 ld_global_nc_v4(const void* ptr) {
  uint4 r;
  asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_global_v4(void* ptr, uint4 r) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               ::"l"(ptr), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w)
               : "memory");
}

#if LAOYAO_ATTN_RES_MODE == 1 || LAOYAO_ATTN_RES_MODE == 2
__device__ __forceinline__ uint4 ld_global_cs_v4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 r;
  asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
#else
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
#endif
}
#endif

#if LAOYAO_ATTN_RES_MODE == 2
struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ uint2 ld_global_nc_v2(const void* ptr) {
  uint2 r;
  asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
      : "=r"(r.x), "=r"(r.y)
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_global_v2(void* ptr, uint2 r) {
  asm volatile("st.global.v2.u32 [%0], {%1, %2};"
               ::"l"(ptr), "r"(r.x), "r"(r.y)
               : "memory");
}

__device__ __forceinline__ u32x8 ld_global_cs_v8(const void* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.cs.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = ld_global_cs_v4(p4);
  const uint4 b = ld_global_cs_v4(p4 + 1);
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
  r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
  return r;
}

__device__ __forceinline__ u32x8 ld_global_nc_v8(const void* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("ld.global.nc.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = ld_global_nc_v4(p4);
  const uint4 b = ld_global_nc_v4(p4 + 1);
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
  r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
  return r;
}

__device__ __forceinline__ void st_global_v8(void* ptr, const u32x8& r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("st.global.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               ::"l"(ptr),
                 "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
                 "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
               : "memory");
#else
  uint4* p4 = reinterpret_cast<uint4*>(ptr);
  st_global_v4(p4, make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]));
  st_global_v4(p4 + 1, make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]));
#endif
}

template <bool VEC32>
__device__ __forceinline__ u32x8 ld_row_16(const bf16_t* ptr) {
  if constexpr (VEC32) {
    return ld_global_cs_v8(ptr);
  } else {
    u32x8 r;
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = ld_global_cs_v4(p4);
    const uint4 b = ld_global_cs_v4(p4 + 1);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
    return r;
  }
}

template <bool VEC32>
__device__ __forceinline__ u32x8 ld_nc_16(const bf16_t* ptr) {
  if constexpr (VEC32) {
    return ld_global_nc_v8(ptr);
  } else {
    u32x8 r;
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = ld_global_nc_v4(p4);
    const uint4 b = ld_global_nc_v4(p4 + 1);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
    return r;
  }
}

template <bool VEC32>
__device__ __forceinline__ void st_row_16(bf16_t* ptr, const u32x8& r) {
  if constexpr (VEC32) {
    st_global_v8(ptr, r);
  } else {
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    st_global_v4(p4, make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]));
    st_global_v4(p4 + 1, make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]));
  }
}
#endif

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float2 warp_reduce_sum_f32x2(float2 v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    uint64_t packed = reinterpret_cast<uint64_t&>(v);
    packed = __shfl_xor_sync(0xffffffffu, packed, off);
    v = f32x2_add(v, reinterpret_cast<float2&>(packed));
  }
  return v;
}

// ---------------------------------------------------------------------------
// Shared MXFP8 Scale Stores & Coalesced SWIZZLE_32_4_4 Padding-Row Zeroer
// ---------------------------------------------------------------------------

// Zeroes all padding rows r_local in [m_rem, 128) for a single (gb, line) in the last 128-row band.
// `band_base` must be 16B-aligned (`out_scale + ((T >> 7) * n_col_blocks) * 512`).
// `line in [0..31]` covers the 4 contiguous uint32_t words for r_local = line, line+32, line+64, line+96.
__device__ __forceinline__ void zero_swizzle_tile_line(
    char* band_base, int gb, int line, int m_rem) {
  char* ptr = band_base + (static_cast<int64_t>(gb) << 9) + (static_cast<int64_t>(line) << 4);
  if (line >= m_rem) {
    st_global_v4(ptr, make_uint4(0u, 0u, 0u, 0u));
  } else {
    if (line + 32 >= m_rem) st_u32(ptr + 4, 0u);
    if (line + 64 >= m_rem) st_u32(ptr + 8, 0u);
    if (line + 96 >= m_rem) st_u32(ptr + 12, 0u);
  }
}

#if LAOYAO_ATTN_RES_MODE == 0
// 4 lanes per 32-element group, 8 groups per warp (2 exact 4-group chunks).
// For OOB groups (g >= G), caller passes sf == 0u so swizzle column padding is auto-zeroed.
__device__ __forceinline__ void store_scale_4lanes(
    uint32_t sf,
    int g,
    int G,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_scale,
    int lane) {
  if (__builtin_expect(swizzled | pack_scale4, 1)) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 4);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 8);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 15) == 0 && g < G) {
      const int64_t off = swizzled
          ? (((tile_row + static_cast<int64_t>(g >> 2)) << 9) + in_tile)
          : (lin_row_off + static_cast<int64_t>(g));
      st_u32(out_scale + off, packed4);
    }
  } else {
    if ((lane & 3) == 0 && g < G) {
      st_u8(out_scale + lin_row_off + static_cast<int64_t>(g), sf);
    }
  }
}
#endif

#if LAOYAO_ATTN_RES_MODE == 1 || LAOYAO_ATTN_RES_MODE == 2
// Compact H=7168 (G=224, always mult of 4) 4-lanes/group scale store.
__device__ __forceinline__ void store_scale_4lanes_fast(
    uint32_t sf,
    int g,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_scale,
    int lane) {
  if (__builtin_expect(swizzled | pack_scale4, 1)) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 4);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 8);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 15) == 0) {
      const int64_t off = swizzled
          ? (((tile_row + static_cast<int64_t>(g >> 2)) << 9) + in_tile)
          : (lin_row_off + static_cast<int64_t>(g));
      st_u32(out_scale + off, packed4);
    }
  } else {
    if ((lane & 3) == 0) {
      st_u8(out_scale + lin_row_off + static_cast<int64_t>(g), sf);
    }
  }
}
#endif

#if LAOYAO_ATTN_RES_MODE == 2
// 2 lanes per 32-element group, 16 groups per warp (4 exact 4-group chunks, H=7168).
__device__ __forceinline__ void store_scale_2lanes_fast(
    uint32_t sf,
    int g,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_scale,
    int lane) {
  if (__builtin_expect(swizzled | pack_scale4, 1)) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 2);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 7) == 0) {
      const int64_t off = swizzled
          ? (((tile_row + static_cast<int64_t>(g >> 2)) << 9) + in_tile)
          : (lin_row_off + static_cast<int64_t>(g));
      st_u32(out_scale + off, packed4);
    }
  } else {
    if ((lane & 1) == 0) {
      st_u8(out_scale + lin_row_off + static_cast<int64_t>(g), sf);
    }
  }
}

// 8 lanes per 32-element group, 4 groups per warp (1 exact 4-group chunk, H=7168 slice 3).
__device__ __forceinline__ void store_scale_8lanes_fast(
    uint32_t sf,
    int g,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_scale,
    int lane) {
  if (__builtin_expect(swizzled | pack_scale4, 1)) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 8);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 16);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if (lane == 0) {
      const int64_t off = swizzled
          ? (((tile_row + static_cast<int64_t>(g >> 2)) << 9) + in_tile)
          : (lin_row_off + static_cast<int64_t>(g));
      st_u32(out_scale + off, packed4);
    }
  } else {
    if ((lane & 7) == 0) {
      st_u8(out_scale + lin_row_off + static_cast<int64_t>(g), sf);
    }
  }
}
#endif

// ===========================================================================
// MODE 0: Universal Dynamic-H Kernel (any H % 32 == 0, 0 <= nvb <= 255)
// ===========================================================================

#if LAOYAO_ATTN_RES_MODE == 0

constexpr int kDynThreads = 256;
constexpr int kDynWarps = 8;
constexpr int kDynMaxNvb = 255;

struct DynMxfp8Params {
  bf16_t* prefix;
  const bf16_t* delta;
  const bf16_t* delta2;
  bf16_t* bank;
  const bf16_t* cw;
  const bf16_t* ow;
  char* out_q;
  char* out_scale;
  bf16_t* out_bf16;
  bf16_t* aux_out;
  int64_t bank_stride_m;
  int64_t bank_stride_r;
  int32_t T;
  int32_t H;
  int32_t G;
  int32_t n_col_blocks;
  int32_t nvb;
  float eps;
  float out_norm_eps;
  int32_t block_write_idx;
  int32_t has_delta;
  int32_t has_delta2;
  int32_t has_out_norm;
  int32_t has_aux_out;
  int32_t has_bf16;
  int32_t swizzled;
  int32_t pack_scale4;
};

__device__ __forceinline__ void dyn_quant_store_8(
    const float2 (&y)[4],
    bool ib,
    int64_t col,
    int G,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4,
    char* out_q_tok,
    char* out_scale,
    bf16_t* out_bf16_tok,
    int lane) {
  float lm = 0.0f;
  if (ib) {
    if (has_bf16) {
      st_global_v4(
          out_bf16_tok + col,
          make_uint4(
              pack_bf16x2(y[0].x, y[0].y), pack_bf16x2(y[1].x, y[1].y),
              pack_bf16x2(y[2].x, y[2].y), pack_bf16x2(y[3].x, y[3].y)));
    }
    lm = absmax8_f32(y[0].x, y[0].y, y[1].x, y[1].y, y[2].x, y[2].y, y[3].x, y[3].y);
  }
  float amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
  amax = max_f32(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  if (!ib) sf = 0u;
  if (ib) {
    quant_store_e4m3x8(
        out_q_tok + col,
        y[0].x, y[0].y, y[1].x, y[1].y, y[2].x, y[2].y, y[3].x, y[3].y,
        inv_scale);
  }
  store_scale_4lanes(
      sf, static_cast<int>(col >> 5), G, tile_row, in_tile, lin_row_off,
      swizzled, pack_scale4, out_scale, lane);
}

__device__ __forceinline__ void dyn_zero_pad_rows(const DynMxfp8Params& p, int tid) {
  if (p.swizzled && (p.T & 127) != 0) {
    const int pad_ctas = (p.T < 8) ? p.T : 8;
    const int pad_rank = static_cast<int>(blockIdx.x) - (p.T - pad_ctas);
    if (pad_rank >= 0) {
      const int m_rem = p.T & 127;
      char* band_base =
          p.out_scale + (static_cast<int64_t>(p.T >> 7) * static_cast<int64_t>(p.n_col_blocks)) * 512LL;
      const int64_t total_lines = static_cast<int64_t>(p.n_col_blocks) * 32LL;
      const int64_t stride = static_cast<int64_t>(pad_ctas) * static_cast<int64_t>(kDynThreads);
      for (int64_t idx = static_cast<int64_t>(pad_rank) * kDynThreads + tid;
           idx < total_lines;
           idx += stride) {
        zero_swizzle_tile_line(band_base, static_cast<int>(idx >> 5), static_cast<int>(idx & 31), m_rem);
      }
    }
  }
}

__global__ __launch_bounds__(kDynThreads, 4) void attn_res_mxfp8_dynamic_kernel(DynMxfp8Params p) {
  pdl_wait();

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t H64 = static_cast<int64_t>(p.H);
  const float inv_h = 1.0f / static_cast<float>(p.H);
  constexpr int64_t kStride = static_cast<int64_t>(kDynThreads * 8);

  __shared__ float s_wsq[kDynWarps];
  __shared__ float s_wdot[kDynWarps];
  __shared__ float s_weights[kDynMaxNvb + 1];
  __shared__ float s_scalar;

  bf16_t* const prefix_tok = p.prefix + tok * H64;
  const bf16_t* const delta_tok = p.delta + tok * H64;
  const bf16_t* const delta2_tok = p.delta2 + tok * H64;
  bf16_t* const bank_tok = p.bank + tok * p.bank_stride_m;
  char* const out_q_tok = p.out_q + tok * H64;
  bf16_t* const out_bf16_tok = p.out_bf16 + tok * H64;
  bf16_t* const aux_tok = p.aux_out + tok * H64;

  const int64_t tile_row = (tok >> 7) * static_cast<int64_t>(p.n_col_blocks);
  const int64_t in_tile = ((tok & 31LL) << 4) + (((tok >> 5) & 3LL) << 2);
  const int64_t lin_row_off = tok * static_cast<int64_t>(p.G);
  const bool has_bf16 = (p.has_bf16 != 0);
  const bool swizzled = (p.swizzled != 0);
  const bool pack_scale4 = (p.pack_scale4 != 0);

  // Pass 0: optional in-place prefix += delta (+ delta2) and snapshots before AttnRes reads bank.
  if (p.has_delta || p.block_write_idx >= 0 || p.has_aux_out) {
    for (int64_t col = static_cast<int64_t>(tid) * 8; col < H64; col += kStride) {
      uint4 pv = ld_global_cg_v4(prefix_tok + col);
      if (p.has_delta) {
        uint4 dv = ld_global_cg_v4(delta_tok + col);
        if (p.has_delta2) {
          uint4 d2v = ld_global_cg_v4(delta2_tok + col);
          add3_bf16x8_f32_inplace(pv, dv, d2v);
        } else {
          add_bf16x8_inplace(pv, dv);
        }
        st_global_v4(prefix_tok + col, pv);
      }
      if (p.block_write_idx >= 0) {
        st_global_v4(bank_tok + static_cast<int64_t>(p.block_write_idx) * p.bank_stride_r + col, pv);
      }
      if (p.has_aux_out) {
        st_global_v4(aux_tok + col, pv);
      }
    }
    __syncthreads();
  }

  if (p.nvb == 0) {
    if (!p.has_out_norm) {
      for (int64_t base = 0; base < H64; base += kStride) {
        const int64_t col = base + static_cast<int64_t>(tid) * 8;
        const bool ib = (col < H64);
        float2 y[4];
        if (ib) {
          uint4 pv = ld_global_cg_v4(prefix_tok + col);
          y[0] = unpack_bf16x2(pv.x);
          y[1] = unpack_bf16x2(pv.y);
          y[2] = unpack_bf16x2(pv.z);
          y[3] = unpack_bf16x2(pv.w);
        }
        dyn_quant_store_8(
            y, ib, col, p.G, tile_row, in_tile, lin_row_off,
            has_bf16, swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
      }
    } else {
      float2 sq2 = make_float2(0.0f, 0.0f);
      for (int64_t col = static_cast<int64_t>(tid) * 8; col < H64; col += kStride) {
        uint4 v = ld_global_cg_v4(prefix_tok + col);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = unpack_bf16x2(words[j]);
          sq2 = f32x2_fma(f, f, sq2);
        }
      }
      float ws = warp_reduce_sum_f32(sq2.x + sq2.y);
      if (lane == 0) s_wsq[wid] = ws;
      __syncthreads();
      if (tid == 0) {
        float tot = ((s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])) +
                    ((s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7]));
        s_scalar = fast_rsqrtf(tot * inv_h + p.out_norm_eps);
      }
      __syncthreads();
      const float2 sc2 = make_float2(s_scalar, s_scalar);
      for (int64_t base = 0; base < H64; base += kStride) {
        const int64_t col = base + static_cast<int64_t>(tid) * 8;
        const bool ib = (col < H64);
        float2 y[4];
        if (ib) {
          uint4 v = ld_global_cg_v4(prefix_tok + col);
          uint4 ow = ld_global_nc_v4(p.ow + col);
          y[0] = f32x2_mul(f32x2_mul(unpack_bf16x2(v.x), sc2), unpack_bf16x2(ow.x));
          y[1] = f32x2_mul(f32x2_mul(unpack_bf16x2(v.y), sc2), unpack_bf16x2(ow.y));
          y[2] = f32x2_mul(f32x2_mul(unpack_bf16x2(v.z), sc2), unpack_bf16x2(ow.z));
          y[3] = f32x2_mul(f32x2_mul(unpack_bf16x2(v.w), sc2), unpack_bf16x2(ow.w));
        }
        dyn_quant_store_8(
            y, ib, col, p.G, tile_row, in_tile, lin_row_off,
            has_bf16, swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
      }
    }
    dyn_zero_pad_rows(p, tid);
    pdl_launch_dependents();
    return;
  }

  // Pass 1: score every source row r in 0..nvb.
  for (int r = 0; r <= p.nvb; ++r) {
    const bf16_t* row_ptr = (r == p.nvb) ? prefix_tok
                                         : (bank_tok + static_cast<int64_t>(r) * p.bank_stride_r);
    float2 sq2 = make_float2(0.0f, 0.0f);
    float2 dt2 = make_float2(0.0f, 0.0f);
    for (int64_t col = static_cast<int64_t>(tid) * 8; col < H64; col += kStride) {
      uint4 v = ld_global_cg_v4(row_ptr + col);
      uint4 c = ld_global_nc_v4(p.cw + col);
      const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
      const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 x = unpack_bf16x2(vw[j]);
        float2 q = unpack_bf16x2(cw[j]);
        sq2 = f32x2_fma(x, x, sq2);
        dt2 = f32x2_fma(x, q, dt2);
      }
    }
    float2 rp = warp_reduce_sum_f32x2(make_float2(sq2.x + sq2.y, dt2.x + dt2.y));
    if (lane == 0) {
      s_wsq[wid] = rp.x;
      s_wdot[wid] = rp.y;
    }
    __syncthreads();
    if (tid == 0) {
      float tsq = ((s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])) +
                  ((s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7]));
      float tdot = ((s_wdot[0] + s_wdot[1]) + (s_wdot[2] + s_wdot[3])) +
                   ((s_wdot[4] + s_wdot[5]) + (s_wdot[6] + s_wdot[7]));
      s_weights[r] = tdot * fast_rsqrtf(tsq * inv_h + p.eps);
    }
    __syncthreads();
  }

  // Softmax over 0..nvb.
  if (tid == 0) {
    float max_s = s_weights[0];
    for (int k = 1; k <= p.nvb; ++k) max_s = fmaxf(max_s, s_weights[k]);
    float sum_e = 0.0f;
    for (int k = 0; k <= p.nvb; ++k) {
      float ev = fast_exp2f((s_weights[k] - max_s) * kLog2E);
      s_weights[k] = ev;
      sum_e += ev;
    }
    float inv_sum = fast_rcpf(sum_e);
    for (int k = 0; k <= p.nvb; ++k) s_weights[k] *= inv_sum;
  }
  __syncthreads();

  float2 acc[4];
  if (!p.has_out_norm) {
    for (int64_t base = 0; base < H64; base += kStride) {
      const int64_t col = base + static_cast<int64_t>(tid) * 8;
      const bool ib = (col < H64);
      if (ib) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = make_float2(0.0f, 0.0f);
        for (int r = 0; r <= p.nvb; ++r) {
          const float2 w2 = make_float2(s_weights[r], s_weights[r]);
          const bf16_t* row_ptr = (r == p.nvb) ? prefix_tok
                                               : (bank_tok + static_cast<int64_t>(r) * p.bank_stride_r);
          uint4 v = ld_global_cg_v4(row_ptr + col);
          acc[0] = f32x2_fma(unpack_bf16x2(v.x), w2, acc[0]);
          acc[1] = f32x2_fma(unpack_bf16x2(v.y), w2, acc[1]);
          acc[2] = f32x2_fma(unpack_bf16x2(v.z), w2, acc[2]);
          acc[3] = f32x2_fma(unpack_bf16x2(v.w), w2, acc[3]);
        }
      }
      dyn_quant_store_8(
          acc, ib, col, p.G, tile_row, in_tile, lin_row_off,
          has_bf16, swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
    }
  } else {
    float2 sq2 = make_float2(0.0f, 0.0f);
    for (int64_t col = static_cast<int64_t>(tid) * 8; col < H64; col += kStride) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] = make_float2(0.0f, 0.0f);
      for (int r = 0; r <= p.nvb; ++r) {
        const float2 w2 = make_float2(s_weights[r], s_weights[r]);
        const bf16_t* row_ptr = (r == p.nvb) ? prefix_tok
                                             : (bank_tok + static_cast<int64_t>(r) * p.bank_stride_r);
        uint4 v = ld_global_cg_v4(row_ptr + col);
        acc[0] = f32x2_fma(unpack_bf16x2(v.x), w2, acc[0]);
        acc[1] = f32x2_fma(unpack_bf16x2(v.y), w2, acc[1]);
        acc[2] = f32x2_fma(unpack_bf16x2(v.z), w2, acc[2]);
        acc[3] = f32x2_fma(unpack_bf16x2(v.w), w2, acc[3]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) sq2 = f32x2_fma(acc[j], acc[j], sq2);
    }
    float ws = warp_reduce_sum_f32(sq2.x + sq2.y);
    if (lane == 0) s_wsq[wid] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = ((s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3])) +
                  ((s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7]));
      s_scalar = fast_rsqrtf(tot * inv_h + p.out_norm_eps);
    }
    __syncthreads();
    const float2 sc2 = make_float2(s_scalar, s_scalar);

    if (H64 <= kStride) {
      const int64_t col = static_cast<int64_t>(tid) * 8;
      const bool ib = (col < H64);
      float2 y[4];
      if (ib) {
        uint4 ow = ld_global_nc_v4(p.ow + col);
        y[0] = f32x2_mul(f32x2_mul(acc[0], sc2), unpack_bf16x2(ow.x));
        y[1] = f32x2_mul(f32x2_mul(acc[1], sc2), unpack_bf16x2(ow.y));
        y[2] = f32x2_mul(f32x2_mul(acc[2], sc2), unpack_bf16x2(ow.z));
        y[3] = f32x2_mul(f32x2_mul(acc[3], sc2), unpack_bf16x2(ow.w));
      }
      dyn_quant_store_8(
          y, ib, col, p.G, tile_row, in_tile, lin_row_off,
          has_bf16, swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
    } else {
      for (int64_t base = 0; base < H64; base += kStride) {
        const int64_t col = base + static_cast<int64_t>(tid) * 8;
        const bool ib = (col < H64);
        float2 y[4];
        if (ib) {
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[j] = make_float2(0.0f, 0.0f);
          for (int r = 0; r <= p.nvb; ++r) {
            const float2 w2 = make_float2(s_weights[r], s_weights[r]);
            const bf16_t* row_ptr = (r == p.nvb) ? prefix_tok
                                                 : (bank_tok + static_cast<int64_t>(r) * p.bank_stride_r);
            uint4 v = ld_global_cg_v4(row_ptr + col);
            acc[0] = f32x2_fma(unpack_bf16x2(v.x), w2, acc[0]);
            acc[1] = f32x2_fma(unpack_bf16x2(v.y), w2, acc[1]);
            acc[2] = f32x2_fma(unpack_bf16x2(v.z), w2, acc[2]);
            acc[3] = f32x2_fma(unpack_bf16x2(v.w), w2, acc[3]);
          }
          uint4 ow = ld_global_nc_v4(p.ow + col);
          y[0] = f32x2_mul(f32x2_mul(acc[0], sc2), unpack_bf16x2(ow.x));
          y[1] = f32x2_mul(f32x2_mul(acc[1], sc2), unpack_bf16x2(ow.y));
          y[2] = f32x2_mul(f32x2_mul(acc[2], sc2), unpack_bf16x2(ow.z));
          y[3] = f32x2_mul(f32x2_mul(acc[3], sc2), unpack_bf16x2(ow.w));
        }
        dyn_quant_store_8(
            y, ib, col, p.G, tile_row, in_tile, lin_row_off,
            has_bf16, swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
      }
    }
  }

  dyn_zero_pad_rows(p, tid);
  pdl_launch_dependents();
}

#endif  // LAOYAO_ATTN_RES_MODE == 0

// ===========================================================================
// Shared Fast-Path Barrier & Param Helpers (H = 7168, MODE 1 & MODE 2)
// ===========================================================================

#if LAOYAO_ATTN_RES_MODE == 1 || LAOYAO_ATTN_RES_MODE == 2

__device__ __forceinline__ void mbarrier_init(uint64_t& bar, int count) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

struct FastMxfp8Params {
  bf16_t* prefix;
  const bf16_t* delta;      // nullptr if !has_delta
  const bf16_t* delta2;     // nullptr if !has_delta2
  bf16_t* bank;
  const bf16_t* cw;
  const bf16_t* ow;         // nullptr if !has_out_norm
  char* out_q;              // [T, 7168] float8_e4m3fn bytes
  char* out_scale;          // swizzled flat or [T, 224] uint8
  bf16_t* out_bf16;         // nullptr if !has_bf16
  bf16_t* aux_out;          // nullptr if !has_aux_out
  int64_t bank_stride_m;
  int64_t bank_stride_r;
  int32_t T;
  float eps;
  float out_norm_eps;
  int32_t block_write_idx;
  int32_t swizzled;
  int32_t pack_scale4;
};

__device__ __forceinline__ void fast_quant_store_8_4lanes(
    float2 y0, float2 y1, float2 y2, float2 y3,
    int col,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_q_tok,
    char* out_scale,
    bf16_t* out_bf16_tok,
    int lane) {
  if (out_bf16_tok != nullptr) {
    st_global_v4(
        out_bf16_tok + col,
        make_uint4(
            pack_bf16x2(y0.x, y0.y), pack_bf16x2(y1.x, y1.y),
            pack_bf16x2(y2.x, y2.y), pack_bf16x2(y3.x, y3.y)));
  }
  const float lm = absmax8_f32(y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y);
  float amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
  amax = max_f32(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  quant_store_e4m3x8(
      out_q_tok + col, y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y, inv_scale);
  store_scale_4lanes_fast(
      sf, col >> 5, tile_row, in_tile, lin_row_off,
      swizzled, pack_scale4, out_scale, lane);
}

#if LAOYAO_ATTN_RES_MODE == 1
// Single-multiply fused-hw epilogue (hw = acc * ow, hw_amax pre-reduced before barrier/DSMEM wait).
__device__ __forceinline__ void fast_quant_hw_store_8_4lanes(
    float2 hw0, float2 hw1, float2 hw2, float2 hw3,
    float hw_amax,
    float out_rsig,
    int col,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_q_tok,
    char* out_scale,
    bf16_t* out_bf16_tok,
    int lane) {
  const float amax = mul_rn_f32_noftz(hw_amax, out_rsig);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  if (out_bf16_tok != nullptr) {
    const float2 sc2 = make_float2(out_rsig, out_rsig);
    const float2 y0 = f32x2_mul(hw0, sc2);
    const float2 y1 = f32x2_mul(hw1, sc2);
    const float2 y2 = f32x2_mul(hw2, sc2);
    const float2 y3 = f32x2_mul(hw3, sc2);
    st_global_v4(
        out_bf16_tok + col,
        make_uint4(
            pack_bf16x2(y0.x, y0.y), pack_bf16x2(y1.x, y1.y),
            pack_bf16x2(y2.x, y2.y), pack_bf16x2(y3.x, y3.y)));
    quant_store_e4m3x8(
        out_q_tok + col, y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y, inv_scale);
  } else {
    const float comb = mul_rn_f32_noftz(out_rsig, inv_scale);
    const uint32_t comb_exp = (__float_as_uint(comb) >> 23) & 0xffu;
    if (__builtin_expect((comb_exp - 1u) < 254u, 1)) {
      quant_store_e4m3x8(
          out_q_tok + col, hw0.x, hw0.y, hw1.x, hw1.y, hw2.x, hw2.y, hw3.x, hw3.y, comb);
    } else {
      const float2 sc2 = make_float2(out_rsig, out_rsig);
      const float2 y0 = f32x2_mul(hw0, sc2);
      const float2 y1 = f32x2_mul(hw1, sc2);
      const float2 y2 = f32x2_mul(hw2, sc2);
      const float2 y3 = f32x2_mul(hw3, sc2);
      quant_store_e4m3x8(
          out_q_tok + col, y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y, inv_scale);
    }
  }
  store_scale_4lanes_fast(
      sf, col >> 5, tile_row, in_tile, lin_row_off,
      swizzled, pack_scale4, out_scale, lane);
}
#endif

#endif  // MODE == 1 || MODE == 2

// ===========================================================================
// MODE 1: H=7168 Decode / Small-T Cooperative 128-bit Scatter-Reduce Cluster
// ===========================================================================

#if LAOYAO_ATTN_RES_MODE == 1

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t& bar, uint32_t bytes) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(addr), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait_cluster(uint64_t& bar, int phase) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "L_WAIT_CL_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra L_WAIT_CL_%=;\n\t"
      "}"
      ::"r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void dsmem_push_f32(
    void* local_dst, float val, uint64_t& local_bar, uint32_t peer) {
  uint32_t const s_dst = static_cast<uint32_t>(__cvta_generic_to_shared(local_dst));
  uint32_t const s_bar = static_cast<uint32_t>(__cvta_generic_to_shared(&local_bar));
  asm volatile(
      "{\n\t"
      ".reg .b32 rd, rb;\n\t"
      "mapa.shared::cluster.u32 rd, %0, %3;\n\t"
      "mapa.shared::cluster.u32 rb, %2, %3;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [rd], %1, [rb];\n\t"
      "}"
      ::"r"(s_dst), "f"(val), "r"(s_bar), "r"(peer)
      : "memory");
}

// Zeroes SWIZZLE_32_4_4 padding rows across the 896 threads (56 * 16) of cluster tok == T - 1.
// Zero extra CTAs, called AFTER pdl_wait() and overlapped with DSMEM flight when applicable.
template <int THREADS>
__device__ __forceinline__ void decode_zero_pad_rows(
    const FastMxfp8Params& p, int64_t tok, int rank, int tid) {
  if (p.swizzled && (p.T & 127) != 0 && tok == static_cast<int64_t>(p.T - 1)) {
    const int gtid = rank * THREADS + tid;  // 0..895 == 56 * 16
    const int gb = gtid >> 4;
    const int sub = gtid & 15;
    const int m_rem = p.T & 127;
    char* band_base =
        p.out_scale + (static_cast<int64_t>(p.T >> 7) * static_cast<int64_t>(kFastColBlocks)) * 512LL;
    zero_swizzle_tile_line(band_base, gb, sub, m_rem);
    zero_swizzle_tile_line(band_base, gb, sub + 16, m_rem);
  }
}

// Scatter-reduce 16 FP32 values across a 32-lane warp in 16 shuffles (vs 80).
// After completion, lanes 2*k and 2*k+1 hold sum(vals[k]) with out_idx == k.
__device__ __forceinline__ void scatter_reduce_16(
    float* vals, int lane, float& out_val, int& out_idx) {
  int sel = 0;
  {
    const bool u = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float s = u ? vals[i] : vals[i + 8];
      float k = u ? vals[i + 8] : vals[i];
      vals[i] = k + __shfl_xor_sync(0xffffffffu, s, 16);
    }
    if (u) sel += 8;
  }
  {
    const bool u = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float s = u ? vals[i] : vals[i + 4];
      float k = u ? vals[i + 4] : vals[i];
      vals[i] = k + __shfl_xor_sync(0xffffffffu, s, 8);
    }
    if (u) sel += 4;
  }
  {
    const bool u = (lane & 4) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float s = u ? vals[i] : vals[i + 2];
      float k = u ? vals[i + 2] : vals[i];
      vals[i] = k + __shfl_xor_sync(0xffffffffu, s, 4);
    }
    if (u) sel += 2;
  }
  {
    const bool u = (lane & 2) != 0;
    float s = u ? vals[0] : vals[1];
    float k = u ? vals[1] : vals[0];
    vals[0] = k + __shfl_xor_sync(0xffffffffu, s, 2);
    if (u) sel += 1;
  }
  vals[0] += __shfl_xor_sync(0xffffffffu, vals[0], 1);
  out_val = vals[0];
  out_idx = sel;
}

// Dedicated zero-softmax cooperative v4 kernel for nvb == 0 (C in {4, 7}).
template <int C, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM>
__global__ __launch_bounds__(896 / C)
void attn_res_mxfp8_decode_nvb0_kernel(FastMxfp8Params p) {
  static_assert(C == 4 || C == 7);
  constexpr int THREADS = 896 / C;
  constexpr int WARPS = THREADS / 32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int rank = blockIdx.x % C;
  const int64_t tok = static_cast<int64_t>(blockIdx.x / C);
  const int col = (rank * THREADS + tid) * 8;

  __shared__ float s_wsq[WARPS];
  __shared__ float s_peer[C];
  __shared__ uint64_t s_bar;

  if constexpr (HAS_OUT_NORM) {
    if (tid == 0) {
      mbarrier_init(s_bar, 1);
      fence_mbarrier_init();
      mbarrier_expect_tx(s_bar, static_cast<uint32_t>(C * 4));
    }
    cluster_arrive_relaxed();
  }

  uint4 ow_v{};
  if constexpr (HAS_OUT_NORM) {
    ow_v = ld_global_nc_v4(p.ow + col);
  }

  pdl_wait();

  const bool has_delta = STATIC_COMMON_PATH || (p.delta != nullptr);
  const int write_idx = STATIC_COMMON_PATH ? -1 : p.block_write_idx;
  bf16_t* const aux_ptr = STATIC_COMMON_PATH ? nullptr : p.aux_out;
  const int64_t row_off = tok * kFastH + col;
  char* const out_q_tok = p.out_q + tok * kFastH;
  bf16_t* const out_bf16_tok = (p.out_bf16 != nullptr) ? (p.out_bf16 + tok * kFastH) : nullptr;
  const int64_t tile_row = (tok >> 7) * static_cast<int64_t>(kFastColBlocks);
  const int64_t in_tile = ((tok & 31LL) << 4) + (((tok >> 5) & 3LL) << 2);
  const int64_t lin_row_off = tok * static_cast<int64_t>(kFastG);

  uint4 pv = ld_global_cs_v4(p.prefix + row_off);
  if (has_delta) {
    uint4 dv = ld_global_cs_v4(p.delta + row_off);
    if (p.delta2 != nullptr) {
      uint4 d2v = ld_global_cs_v4(p.delta2 + row_off);
      add3_bf16x8_f32_inplace(pv, dv, d2v);
    } else {
      add_bf16x8_inplace(pv, dv);
    }
    st_global_v4(p.prefix + row_off, pv);
  }
  if (write_idx >= 0) {
    st_global_v4(p.bank + tok * p.bank_stride_m + static_cast<int64_t>(write_idx) * p.bank_stride_r + col, pv);
  }
  if (aux_ptr != nullptr) {
    st_global_v4(aux_ptr + row_off, pv);
  }

  const float2 xf[4] = {
      unpack_bf16x2(pv.x), unpack_bf16x2(pv.y),
      unpack_bf16x2(pv.z), unpack_bf16x2(pv.w)};

  if constexpr (!HAS_OUT_NORM) {
    fast_quant_store_8_4lanes(
        xf[0], xf[1], xf[2], xf[3],
        col, tile_row, in_tile, lin_row_off,
        p.swizzled != 0, p.pack_scale4 != 0,
        out_q_tok, p.out_scale, out_bf16_tok, lane);
    decode_zero_pad_rows<THREADS>(p, tok, rank, tid);
  } else {
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sq2 = f32x2_fma(xf[j], xf[j], sq2);
    float ws = warp_reduce_sum_f32(sq2.x + sq2.y);
    if (lane == 0) s_wsq[wid] = ws;
    __syncthreads();
    cluster_wait();
    if (tid == 0) {
      float csq = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) csq += s_wsq[w];
#pragma unroll
      for (int peer = 0; peer < C; ++peer) {
        dsmem_push_f32(&s_peer[rank], csq, s_bar, static_cast<uint32_t>(peer));
      }
    }
    // Overlap hw = xf * ow, hw_amax reduction, and padding-row zeroing with cluster DSMEM flight!
    const float2 hw0 = f32x2_mul(xf[0], unpack_bf16x2(ow_v.x));
    const float2 hw1 = f32x2_mul(xf[1], unpack_bf16x2(ow_v.y));
    const float2 hw2 = f32x2_mul(xf[2], unpack_bf16x2(ow_v.z));
    const float2 hw3 = f32x2_mul(xf[3], unpack_bf16x2(ow_v.w));
    const float lm = absmax8_f32(hw0.x, hw0.y, hw1.x, hw1.y, hw2.x, hw2.y, hw3.x, hw3.y);
    float hw_amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
    hw_amax = max_f32(hw_amax, __shfl_xor_sync(0xffffffffu, hw_amax, 2));
    decode_zero_pad_rows<THREADS>(p, tok, rank, tid);
    mbarrier_wait_cluster(s_bar, 0);
    float tot_sq = 0.0f;
#pragma unroll
    for (int peer = 0; peer < C; ++peer) tot_sq += s_peer[peer];
    const float sc = fast_rsqrtf(tot_sq * kInvFastH + p.out_norm_eps);
    fast_quant_hw_store_8_4lanes(
        hw0, hw1, hw2, hw3, hw_amax, sc,
        col, tile_row, in_tile, lin_row_off,
        p.swizzled != 0, p.pack_scale4 != 0,
        out_q_tok, p.out_scale, out_bf16_tok, lane);
  }

  pdl_launch_dependents();
}

// Cooperative v4 scatter-reduce cluster kernel for H=7168, N = nvb + 1 in [2..9], C in {4, 7}.
template <int C, int N, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM>
__global__ __launch_bounds__(896 / C, 1)
void attn_res_mxfp8_decode_coop_v4_kernel(FastMxfp8Params p) {
  static_assert(C == 4 || C == 7);
  static_assert(N >= 2 && N <= 9);
  constexpr int THREADS = 896 / C;
  constexpr int WARPS = THREADS / 32;
  constexpr int NVB = N - 1;
  constexpr int N_STATS = 2 * N;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int rank = blockIdx.x % C;
  const int64_t tok = static_cast<int64_t>(blockIdx.x / C);
  const int col = (rank * THREADS + tid) * 8;

  __shared__ float s_wstats[WARPS][32];
  __shared__ float s_peer0[C][32];
  __shared__ float s_peer1[C];
  __shared__ uint64_t s_bars[2];

  if (tid == 0) {
    mbarrier_init(s_bars[0], 1);
    if constexpr (HAS_OUT_NORM) {
      mbarrier_init(s_bars[1], 1);
    }
    fence_mbarrier_init();
    mbarrier_expect_tx(s_bars[0], static_cast<uint32_t>(C * N_STATS * 4));
    if constexpr (HAS_OUT_NORM) {
      mbarrier_expect_tx(s_bars[1], static_cast<uint32_t>(C * 4));
    }
  }
  cluster_arrive_relaxed();

  // Preload static weights BEFORE PDL wait.
  const uint4 cw_v = ld_global_nc_v4(p.cw + col);
  uint4 ow_v{};
  if constexpr (HAS_OUT_NORM) {
    ow_v = ld_global_nc_v4(p.ow + col);
  }

  const int64_t bank_tok_off = tok * p.bank_stride_m + col;
  const int64_t row_off = tok * kFastH + col;
  const bool has_delta = STATIC_COMMON_PATH || (p.delta != nullptr);
  const int write_idx = STATIC_COMMON_PATH ? -1 : p.block_write_idx;
  bf16_t* const aux_ptr = STATIC_COMMON_PATH ? nullptr : p.aux_out;

  pdl_wait();

  uint4 rows[N];
#pragma unroll
  for (int r = 0; r < NVB; ++r) {
    rows[r] = ld_global_cs_v4(p.bank + bank_tok_off + static_cast<int64_t>(r) * p.bank_stride_r);
  }

  {
    uint4 pv = ld_global_cs_v4(p.prefix + row_off);
    if (has_delta) {
      uint4 dv = ld_global_cs_v4(p.delta + row_off);
      if (p.delta2 != nullptr) {
        uint4 d2v = ld_global_cs_v4(p.delta2 + row_off);
        add3_bf16x8_f32_inplace(pv, dv, d2v);
      } else {
        add_bf16x8_inplace(pv, dv);
      }
      st_global_v4(p.prefix + row_off, pv);
    }
    rows[NVB] = pv;
    if (write_idx >= 0) {
      st_global_v4(p.bank + bank_tok_off + static_cast<int64_t>(write_idx) * p.bank_stride_r, pv);
    }
    if (aux_ptr != nullptr) {
      st_global_v4(aux_ptr + row_off, pv);
    }
  }

  const float2 qf[4] = {
      unpack_bf16x2(cw_v.x), unpack_bf16x2(cw_v.y),
      unpack_bf16x2(cw_v.z), unpack_bf16x2(cw_v.w)};

  float vals[16] = {};
#pragma unroll
  for (int r = 0; r < NVB; ++r) {
    float2 sq = make_float2(0.0f, 0.0f);
    float2 dt = make_float2(0.0f, 0.0f);
    const uint32_t w[4] = {rows[r].x, rows[r].y, rows[r].z, rows[r].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 x = unpack_bf16x2(w[j]);
      sq = f32x2_fma(x, x, sq);
      dt = f32x2_fma(x, qf[j], dt);
    }
    vals[r] = sq.x + sq.y;
    vals[8 + r] = dt.x + dt.y;
  }

  float2 prp;
  {
    float2 sq = make_float2(0.0f, 0.0f);
    float2 dt = make_float2(0.0f, 0.0f);
    const uint32_t w[4] = {rows[NVB].x, rows[NVB].y, rows[NVB].z, rows[NVB].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 x = unpack_bf16x2(w[j]);
      sq = f32x2_fma(x, x, sq);
      dt = f32x2_fma(x, qf[j], dt);
    }
    prp = warp_reduce_sum_f32x2(make_float2(sq.x + sq.y, dt.x + dt.y));
  }

  float red = 0.0f;
  int idx = 0;
  scatter_reduce_16(vals, lane, red, idx);
  if ((lane & 1) == 0) {
    if (idx < NVB) {
      s_wstats[wid][idx] = red;
    } else if (idx >= 8 && idx < 8 + NVB) {
      s_wstats[wid][N + (idx - 8)] = red;
    }
  }
  if (lane == 0) {
    s_wstats[wid][NVB] = prp.x;
    s_wstats[wid][N + NVB] = prp.y;
  }
  __syncthreads();
  cluster_wait();

  if (tid < N_STATS) {
    float cta_v = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) cta_v += s_wstats[w][tid];
#pragma unroll
    for (int peer = 0; peer < C; ++peer) {
      dsmem_push_f32(&s_peer0[rank][tid], cta_v, s_bars[0], static_cast<uint32_t>(peer));
    }
  }
  // Overlap SWIZZLE_32_4_4 padding-row zeroing with s_bars[0] cluster DSMEM flight!
  decode_zero_pad_rows<THREADS>(p, tok, rank, tid);
  mbarrier_wait_cluster(s_bars[0], 0);

  float my_logit = -FLT_MAX;
  if (lane < N) {
    float sq_tot = 0.0f;
    float dt_tot = 0.0f;
#pragma unroll
    for (int peer = 0; peer < C; ++peer) {
      sq_tot += s_peer0[peer][lane];
      dt_tot += s_peer0[peer][N + lane];
    }
    my_logit = dt_tot * fast_rsqrtf(sq_tot * kInvFastH + p.eps);
  }

  float max_logit = my_logit;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffffu, max_logit, off));
  }
  const float my_exp = (lane < N) ? fast_exp2f((my_logit - max_logit) * kLog2E) : 0.0f;
  float sum_exp = my_exp;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
  }
  sum_exp = __shfl_sync(0xffffffffu, sum_exp, 0);

  float w_r[N];
#pragma unroll
  for (int r = 0; r < N; ++r) w_r[r] = __shfl_sync(0xffffffffu, my_exp, r);

  float2 acc[4];
  {
    const float2 w0 = make_float2(w_r[0], w_r[0]);
    acc[0] = f32x2_mul(unpack_bf16x2(rows[0].x), w0);
    acc[1] = f32x2_mul(unpack_bf16x2(rows[0].y), w0);
    acc[2] = f32x2_mul(unpack_bf16x2(rows[0].z), w0);
    acc[3] = f32x2_mul(unpack_bf16x2(rows[0].w), w0);
  }
#pragma unroll
  for (int r = 1; r < N; ++r) {
    const float2 wr = make_float2(w_r[r], w_r[r]);
    acc[0] = f32x2_fma(unpack_bf16x2(rows[r].x), wr, acc[0]);
    acc[1] = f32x2_fma(unpack_bf16x2(rows[r].y), wr, acc[1]);
    acc[2] = f32x2_fma(unpack_bf16x2(rows[r].z), wr, acc[2]);
    acc[3] = f32x2_fma(unpack_bf16x2(rows[r].w), wr, acc[3]);
  }

  char* const out_q_tok = p.out_q + tok * kFastH;
  bf16_t* const out_bf16_tok = (p.out_bf16 != nullptr) ? (p.out_bf16 + tok * kFastH) : nullptr;
  const int64_t tile_row = (tok >> 7) * static_cast<int64_t>(kFastColBlocks);
  const int64_t in_tile = ((tok & 31LL) << 4) + (((tok >> 5) & 3LL) << 2);
  const int64_t lin_row_off = tok * static_cast<int64_t>(kFastG);

  if constexpr (HAS_OUT_NORM) {
    float2 asq = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) asq = f32x2_fma(acc[j], acc[j], asq);
    float ws = warp_reduce_sum_f32(asq.x + asq.y);
    if (lane == 0) s_wstats[wid][0] = ws;
    __syncthreads();
    if (tid == 0) {
      float cta_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) cta_sq += s_wstats[w][0];
#pragma unroll
      for (int peer = 0; peer < C; ++peer) {
        dsmem_push_f32(&s_peer1[rank], cta_sq, s_bars[1], static_cast<uint32_t>(peer));
      }
    }
    // Overlap hw = acc * ow + hw_amax warp reduction with s_bars[1] cluster DSMEM flight!
    const float2 hw0 = f32x2_mul(acc[0], unpack_bf16x2(ow_v.x));
    const float2 hw1 = f32x2_mul(acc[1], unpack_bf16x2(ow_v.y));
    const float2 hw2 = f32x2_mul(acc[2], unpack_bf16x2(ow_v.z));
    const float2 hw3 = f32x2_mul(acc[3], unpack_bf16x2(ow_v.w));
    const float lm = absmax8_f32(hw0.x, hw0.y, hw1.x, hw1.y, hw2.x, hw2.y, hw3.x, hw3.y);
    float hw_amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
    hw_amax = max_f32(hw_amax, __shfl_xor_sync(0xffffffffu, hw_amax, 2));
    mbarrier_wait_cluster(s_bars[1], 0);
    float tot_sq = 0.0f;
#pragma unroll
    for (int peer = 0; peer < C; ++peer) tot_sq += s_peer1[peer];

    const float out_scale = fast_rsqrtf(tot_sq * kInvFastH + p.out_norm_eps * sum_exp * sum_exp);
    fast_quant_hw_store_8_4lanes(
        hw0, hw1, hw2, hw3, hw_amax, out_scale,
        col, tile_row, in_tile, lin_row_off,
        p.swizzled != 0, p.pack_scale4 != 0,
        out_q_tok, p.out_scale, out_bf16_tok, lane);
  } else {
    const float inv_s = fast_rcpf(sum_exp);
    const float2 inv2 = make_float2(inv_s, inv_s);
    fast_quant_store_8_4lanes(
        f32x2_mul(acc[0], inv2),
        f32x2_mul(acc[1], inv2),
        f32x2_mul(acc[2], inv2),
        f32x2_mul(acc[3], inv2),
        col, tile_row, in_tile, lin_row_off,
        p.swizzled != 0, p.pack_scale4 != 0,
        out_q_tok, p.out_scale, out_bf16_tok, lane);
  }

  pdl_launch_dependents();
}

template <int C, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM>
inline void launch_decode_nvb0(const FastMxfp8Params& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(p.T * C), 1u, 1u);
  cfg.blockDim = dim3(static_cast<uint32_t>(896 / C), 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {C, 1, 1};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, attn_res_mxfp8_decode_nvb0_kernel<C, STATIC_COMMON_PATH, HAS_OUT_NORM>, p));
}

template <int C, int N, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM>
inline void launch_decode_coop(const FastMxfp8Params& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(p.T * C), 1u, 1u);
  cfg.blockDim = dim3(static_cast<uint32_t>(896 / C), 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {C, 1, 1};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, attn_res_mxfp8_decode_coop_v4_kernel<C, N, STATIC_COMMON_PATH, HAS_OUT_NORM>, p));
}

template <int C, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM>
inline void dispatch_decode_n(const FastMxfp8Params& p, int nvb, cudaStream_t stream) {
  switch (nvb) {
    case 0: launch_decode_nvb0<C, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 1: launch_decode_coop<C, 2, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 2: launch_decode_coop<C, 3, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 3: launch_decode_coop<C, 4, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 4: launch_decode_coop<C, 5, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 5: launch_decode_coop<C, 6, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 6: launch_decode_coop<C, 7, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 7: launch_decode_coop<C, 8, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    case 8: launch_decode_coop<C, 9, STATIC_COMMON_PATH, HAS_OUT_NORM>(p, stream); break;
    default: TVM_FFI_ICHECK(false) << "Invalid nvb for fast H=7168 Decode AttnRes MXFP8: " << nvb;
  }
}

template <int C>
inline void dispatch_decode_flags(
    const FastMxfp8Params& p, int nvb, bool static_common, bool has_out_norm, cudaStream_t stream) {
  if (static_common) {
    dispatch_decode_n<C, true, true>(p, nvb, stream);
  } else if (has_out_norm) {
    dispatch_decode_n<C, false, true>(p, nvb, stream);
  } else {
    dispatch_decode_n<C, false, false>(p, nvb, stream);
  }
}

#endif  // LAOYAO_ATTN_RES_MODE == 1

// ===========================================================================
// MODE 2: H=7168 Prefill Persistent Warp-Specialized TMA + TMEM Kernel
// ===========================================================================

#if LAOYAO_ATTN_RES_MODE == 2

constexpr int kTile = 1024;
constexpr int kChunkDepth = 2;
constexpr int kPrefillBlk = 288;            // 1 producer warp + 8 consumer warps
constexpr int kConsumerThreads = 256;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerGroupThreads = 128;
constexpr int kFirstUserBar = 8;

__device__ __forceinline__ void mbarrier_expect_tx_cta(uint64_t& bar, uint32_t bytes) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(addr), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cta(uint64_t& bar) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
               ::"r"(addr)
               : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tmem_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void mbarrier_wait_cta(uint64_t& bar, int phase) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "L_WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra L_WAIT_CTA_%=;\n\t"
      "}"
      ::"r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ uint32_t elect_one_sync() {
  uint32_t pred = 0;
  asm volatile(
      "{\n\t"
      ".reg .b32 rx;\n\t"
      ".reg .pred px;\n\t"
      "elect.sync rx|px, 0xffffffff;\n\t"
      "selp.u32 %0, 1, 0, px;\n\t"
      "}"
      : "=r"(pred));
  return pred;
}

__device__ __forceinline__ void named_barrier_sync(uint32_t num_threads, uint32_t bar_id) {
  asm volatile("bar.sync %0, %1;" ::"r"(bar_id + kFirstUserBar), "r"(num_threads) : "memory");
}

__device__ __forceinline__ void cp_async_bulk(
    void* smem_dst, const void* gmem_src, int bytes, uint64_t& mbar) {
  uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  uint32_t const m = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(s), "l"(gmem_src), "r"(bytes), "r"(m)
      : "memory");
}

__device__ __forceinline__ void tmem_allocate(int num_cols, uint32_t* dst) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(addr), "r"(num_cols)
               : "memory");
}

__device__ __forceinline__ void tmem_free(uint32_t tmem_ptr, int num_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               ::"r"(tmem_ptr), "r"(num_cols)
               : "memory");
}

__device__ __forceinline__ void tmem_release_alloc_permit() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_store_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_load_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template <size_t BYTE_OFFSET>
__device__ __forceinline__ uint4 ld_smem_off_v4(const void* smem_base) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_base));
  uint4 r;
  asm("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + %5];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "r"(addr), "n"(static_cast<int>(BYTE_OFFSET)));
  return r;
}

template <size_t BYTE_OFFSET>
__device__ __forceinline__ uint2 ld_smem_off_v2(const void* smem_base) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_base));
  uint2 r;
  asm("ld.shared.v2.u32 {%0, %1}, [%2 + %3];"
      : "=r"(r.x), "=r"(r.y)
      : "r"(addr), "n"(static_cast<int>(BYTE_OFFSET)));
  return r;
}

template <int N_WORDS>
__device__ __forceinline__ void tmem_store_f32(uint32_t base, uint32_t col_off, const float2* src) {
  const uint32_t* v = reinterpret_cast<const uint32_t*>(src);
  if constexpr (N_WORDS == 8) {
    asm volatile(
        "{ .reg .u32 a; add.u32 a, %8, %9; "
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [a], {%0, %1, %2, %3, %4, %5, %6, %7}; }"
        ::"r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
          "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(base), "r"(col_off));
  } else {
    static_assert(N_WORDS == 4);
    asm volatile(
        "{ .reg .u32 a; add.u32 a, %4, %5; "
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [a], {%0, %1, %2, %3}; }"
        ::"r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(base), "r"(col_off));
  }
}

template <int N_WORDS>
__device__ __forceinline__ void tmem_load_f32(uint32_t base, uint32_t col_off, float2* dst) {
  uint32_t* v = reinterpret_cast<uint32_t*>(dst);
  if constexpr (N_WORDS == 8) {
    asm volatile(
        "{ .reg .u32 a; add.u32 a, %8, %9; "
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [a]; }"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
          "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(base), "r"(col_off));
  } else {
    static_assert(N_WORDS == 4);
    asm volatile(
        "{ .reg .u32 a; add.u32 a, %4, %5; "
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [a]; }"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
        : "r"(base), "r"(col_off));
  }
}

// 4-element epilogue for H=7168 slice 3 (8 lanes/group, 4 groups/warp).
__device__ __forceinline__ void fast_quant_store_4_8lanes(
    float2 y0, float2 y1,
    int col,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_q_tok,
    char* out_scale,
    bf16_t* out_bf16_tok,
    int lane) {
  if (out_bf16_tok != nullptr) {
    st_global_v2(
        out_bf16_tok + col,
        make_uint2(pack_bf16x2(y0.x, y0.y), pack_bf16x2(y1.x, y1.y)));
  }
  const float lm = absmax4_f32(y0.x, y0.y, y1.x, y1.y);
  float amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
  amax = max_f32(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = max_f32(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  quant_store_e4m3x4(out_q_tok + col, y0.x, y0.y, y1.x, y1.y, inv_scale);
  store_scale_8lanes_fast(
      sf, col >> 5, tile_row, in_tile, lin_row_off,
      swizzled, pack_scale4, out_scale, lane);
}

template <bool VEC32>
__device__ __forceinline__ u32x8 load_update_prefix_16(
    bf16_t* prefix_ptr,
    const bf16_t* delta_ptr,
    const bf16_t* delta2_base,
    int64_t row_off,
    bool has_delta) {
  u32x8 pv = ld_row_16<VEC32>(prefix_ptr);
  if (has_delta) {
    u32x8 dv = ld_row_16<VEC32>(delta_ptr);
    if (delta2_base != nullptr) {
      u32x8 d2v = ld_row_16<VEC32>(delta2_base + row_off);
#pragma unroll
      for (int i = 0; i < 8; ++i) pv.v[i] = add3_bf16x2_f32(pv.v[i], dv.v[i], d2v.v[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) pv.v[i] = add_bf16x2(pv.v[i], dv.v[i]);
    }
    st_row_16<VEC32>(prefix_ptr, pv);
  }
  return pv;
}

// Dedicated zero-TMEM 256-bit v8 fast path for nvb == 0 in Prefill:
//   - WARPS=14, CHUNKS=1 (448 threads, T <= SMs): minimal single-wave latency.
//   - WARPS=7,  CHUNKS=2 (224 threads, T >  SMs): halves CTA barrier overhead -> peak HBM3e BW.
// Uses fused `hw = x * w` + `hw_amax` before `__syncthreads()`, matching `rmsnorm_mxfp8_quant`!
template <int WARPS, int CHUNKS, bool STATIC_COMMON_PATH, bool HAS_OUT_NORM, bool VEC32>
__global__ __launch_bounds__(WARPS * 32)
void attn_res_mxfp8_prefill_nvb0_kernel(FastMxfp8Params p) {
  static_assert((WARPS == 14 && CHUNKS == 1) || (WARPS == 7 && CHUNKS == 2));
  constexpr int THREADS = WARPS * 32;
  constexpr int CHUNK_ELEMS = THREADS * 16;  // 7168 for 14w, 3584 for 7w

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x);

  __shared__ float s_wsq[WARPS];

  u32x8 ow_v[CHUNKS];
  if constexpr (HAS_OUT_NORM) {
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      ow_v[c] = ld_nc_16<VEC32>(p.ow + c * CHUNK_ELEMS + tid * 16);
    }
  }

  pdl_wait();

  const bool has_delta = STATIC_COMMON_PATH || (p.delta != nullptr);
  const int write_idx = STATIC_COMMON_PATH ? -1 : p.block_write_idx;
  bf16_t* const aux_ptr = STATIC_COMMON_PATH ? nullptr : p.aux_out;
  bf16_t* const prefix_tok = p.prefix + tok * kFastH;
  const bf16_t* const delta_tok = p.delta + tok * kFastH;
  bf16_t* const bank_write_tok =
      p.bank + tok * p.bank_stride_m + static_cast<int64_t>(write_idx) * p.bank_stride_r;
  bf16_t* const aux_tok = aux_ptr + tok * kFastH;
  char* const out_q_tok = p.out_q + tok * kFastH;
  bf16_t* const out_bf16_tok = (p.out_bf16 != nullptr) ? (p.out_bf16 + tok * kFastH) : nullptr;
  const int64_t tile_row = (tok >> 7) * static_cast<int64_t>(kFastColBlocks);
  const int64_t in_tile = ((tok & 31LL) << 4) + (((tok >> 5) & 3LL) << 2);
  const int64_t lin_row_off = tok * static_cast<int64_t>(kFastG);
  const bool swizzled = (p.swizzled != 0);
  const bool pack_scale4 = (p.pack_scale4 != 0);

  if constexpr (!HAS_OUT_NORM) {
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = c * CHUNK_ELEMS + tid * 16;
      u32x8 pv = load_update_prefix_16<VEC32>(
          prefix_tok + col, delta_tok + col, p.delta2, tok * kFastH + col, has_delta);
      if (write_idx >= 0) st_row_16<VEC32>(bank_write_tok + col, pv);
      if (aux_ptr != nullptr) st_row_16<VEC32>(aux_tok + col, pv);
      if (out_bf16_tok != nullptr) st_row_16<VEC32>(out_bf16_tok + col, pv);

      float y[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 f = unpack_bf16x2(pv.v[i]);
        y[2 * i] = f.x;
        y[2 * i + 1] = f.y;
      }
      const float m0 = absmax8_f32(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
      const float m1 = absmax8_f32(y[8], y[9], y[10], y[11], y[12], y[13], y[14], y[15]);
      const float lm = max_f32(m0, m1);
      const float amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
      uint32_t sf = 0u;
      float inv_scale = 0.0f;
      compute_mxfp8_scale(amax, sf, inv_scale);
      quant_store_e4m3x16(out_q_tok + col, y, inv_scale);
      store_scale_2lanes_fast(
          sf, col >> 5, tile_row, in_tile, lin_row_off, swizzled, pack_scale4, p.out_scale, lane);
    }
  } else {
    float hw[CHUNKS][16];
    float hw_amax[CHUNKS];
    float a0 = 0.0f, a1 = 0.0f;

#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = c * CHUNK_ELEMS + tid * 16;
      u32x8 pv = load_update_prefix_16<VEC32>(
          prefix_tok + col, delta_tok + col, p.delta2, tok * kFastH + col, has_delta);
      if (write_idx >= 0) st_row_16<VEC32>(bank_write_tok + col, pv);
      if (aux_ptr != nullptr) st_row_16<VEC32>(aux_tok + col, pv);

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq_accum_and_mul_w_bf16x2(pv.v[i], ow_v[c].v[i], a0, a1, hw[c][2 * i], hw[c][2 * i + 1]);
      }
      const float m0 = absmax8_f32(
          hw[c][0], hw[c][1], hw[c][2], hw[c][3], hw[c][4], hw[c][5], hw[c][6], hw[c][7]);
      const float m1 = absmax8_f32(
          hw[c][8], hw[c][9], hw[c][10], hw[c][11], hw[c][12], hw[c][13], hw[c][14], hw[c][15]);
      const float lm = max_f32(m0, m1);
      hw_amax[c] = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
    }

    float ws = warp_reduce_sum_f32(a0 + a1);
    if (lane == 0) s_wsq[wid] = ws;
    __syncthreads();
    float tot_sq = (lane < WARPS) ? s_wsq[lane] : 0.0f;
#pragma unroll
    for (int off = (WARPS > 8 ? 8 : 4); off > 0; off >>= 1) {
      tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, off);
    }
    if (lane == 0) {
      tot_sq = fast_rsqrtf(tot_sq * kInvFastH + p.out_norm_eps);
    }
    const float inv_rms = __shfl_sync(0xffffffffu, tot_sq, 0);

#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = c * CHUNK_ELEMS + tid * 16;
      const float amax = mul_rn_f32_noftz(hw_amax[c], inv_rms);
      uint32_t sf = 0u;
      float inv_scale = 0.0f;
      compute_mxfp8_scale(amax, sf, inv_scale);
      if (out_bf16_tok != nullptr) {
        float y[16];
        u32x8 rOut;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          mul_f32x2_scalar(hw[c][2 * i], hw[c][2 * i + 1], inv_rms, y[2 * i], y[2 * i + 1]);
          rOut.v[i] = pack_bf16x2(y[2 * i], y[2 * i + 1]);
        }
        st_row_16<VEC32>(out_bf16_tok + col, rOut);
        quant_store_e4m3x16(out_q_tok + col, y, inv_scale);
      } else {
        const float comb = mul_rn_f32_noftz(inv_rms, inv_scale);
        const uint32_t comb_exp = (__float_as_uint(comb) >> 23) & 0xffu;
        if (__builtin_expect((comb_exp - 1u) < 254u, 1)) {
          quant_store_e4m3x16(out_q_tok + col, hw[c], comb);
        } else {
          float y[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            mul_f32x2_scalar(hw[c][2 * i], hw[c][2 * i + 1], inv_rms, y[2 * i], y[2 * i + 1]);
          }
          quant_store_e4m3x16(out_q_tok + col, y, inv_scale);
        }
      }
      store_scale_2lanes_fast(
          sf, col >> 5, tile_row, in_tile, lin_row_off, swizzled, pack_scale4, p.out_scale, lane);
    }
  }

  // Zero SWIZZLE_32_4_4 padding rows across trailing CTAs (zero extra CTAs!).
  if (swizzled && (p.T & 127) != 0) {
    constexpr int kMaxPadCtas = (WARPS == 14) ? 4 : 8;
    const int pad_ctas = (p.T < kMaxPadCtas) ? p.T : kMaxPadCtas;
    const int pad_rank = static_cast<int>(blockIdx.x) - (p.T - pad_ctas);
    if (pad_rank >= 0) {
      const int m_rem = p.T & 127;
      char* band_base =
          p.out_scale + (static_cast<int64_t>(p.T >> 7) * static_cast<int64_t>(kFastColBlocks)) * 512LL;
      constexpr int kTotalLines = kFastColBlocks * 32;  // 1792
      for (int idx = pad_rank * THREADS + tid; idx < kTotalLines; idx += pad_ctas * THREADS) {
        zero_swizzle_tile_line(band_base, idx >> 5, idx & 31, m_rem);
      }
    }
  }

  pdl_launch_dependents();
}

template <int NC>
struct PrefillSmemPlan {
  alignas(16) uint64_t bar_ready[kChunkDepth];
  alignas(16) uint64_t bar_consumed[kChunkDepth];
  alignas(16) float2 ws_stats[kConsumerWarps][NC];
  uint32_t tmem_base;
};

__host__ __device__ constexpr int select_tmem_alloc_cols(int nc) {
  const int need = 2 * 28 * nc;  // 2 consumer groups x 28 cols/row x nc rows
  if (need <= 128) return 128;
  if (need <= 256) return 256;
  return 512;
}

template <int N, int NC, bool RELEASE_TMEM, bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
struct PrefillConfig {
  static_assert(N >= 2 && N <= 9);
  static_assert(NC >= 2 && NC <= 5);
  static constexpr int NUM_CHUNKS = (N + NC - 1) / NC;
  static constexpr int DELTA_SLOTS = (NUM_CHUNKS == 1 && !RELEASE_TMEM) ? kChunkDepth : 1;
  static constexpr bool OW_IN_SMEM = HAS_OUTPUT_NORM && (RELEASE_TMEM || !STATIC_COMMON_PATH || NUM_CHUNKS >= 2);
  static constexpr bool CW_IN_SMEM = RELEASE_TMEM || !STATIC_COMMON_PATH || (NC >= 5 && NUM_CHUNKS >= 2);
  static constexpr bool ACC_IN_TMEM = RELEASE_TMEM && (NUM_CHUNKS >= 2);
  static constexpr int TMEM_COLS_PER_GROUP = ACC_IN_TMEM ? 128 : (28 * NC);
  static constexpr int TMEM_COLS_ALLOC = ACC_IN_TMEM ? 256 : select_tmem_alloc_cols(NC);
  static constexpr size_t PLAN_BYTES = (sizeof(PrefillSmemPlan<NC>) + 127u) & ~size_t(127u);
  static constexpr size_t V_BYTES = static_cast<size_t>(kChunkDepth * NC) * kFastH * sizeof(bf16_t);
  static constexpr size_t DELTA_BYTES = static_cast<size_t>(DELTA_SLOTS) * kFastH * sizeof(bf16_t);
  static constexpr size_t DELTA2_BYTES = static_cast<size_t>(DELTA_SLOTS) * kFastH * sizeof(bf16_t);
  static constexpr size_t OW_BYTES = OW_IN_SMEM ? (static_cast<size_t>(kFastH) * sizeof(bf16_t)) : 0u;
  static constexpr size_t CW_BYTES = CW_IN_SMEM ? (static_cast<size_t>(kFastH) * sizeof(bf16_t)) : 0u;
  static constexpr size_t SMEM_BYTES =
      ((PLAN_BYTES + V_BYTES + DELTA_BYTES + DELTA2_BYTES + OW_BYTES + CW_BYTES + 127u) & ~size_t(127u));

  static_assert(2 * TMEM_COLS_PER_GROUP <= TMEM_COLS_ALLOC);
  static_assert(!RELEASE_TMEM || TMEM_COLS_ALLOC <= 256);
  static_assert(!ACC_IN_TMEM || (28 * NC <= 64 && 92 + 28 <= 128));
  static_assert(SMEM_BYTES <= (RELEASE_TMEM ? 116736u : 232448u));
};

template <int N, int NC, bool RELEASE_TMEM, bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
__global__ __launch_bounds__(kPrefillBlk, RELEASE_TMEM ? 2 : 1)
void attn_res_mxfp8_prefill_tma_tmem_kernel(FastMxfp8Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  using Cfg = PrefillConfig<N, NC, RELEASE_TMEM, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int num_ctas = gridDim.x;
  const int T = p.T;
  const bool has_delta = STATIC_COMMON_PATH || (p.delta != nullptr);
  const int write_idx = STATIC_COMMON_PATH ? -1 : p.block_write_idx;
  bf16_t* const aux_out = STATIC_COMMON_PATH ? nullptr : p.aux_out;

  extern __shared__ __align__(128) char smem_raw[];
  PrefillSmemPlan<NC>& plan = *reinterpret_cast<PrefillSmemPlan<NC>*>(smem_raw);
  bf16_t* const v_bufs = reinterpret_cast<bf16_t*>(smem_raw + Cfg::PLAN_BYTES);
  bf16_t* const delta_bufs = reinterpret_cast<bf16_t*>(smem_raw + Cfg::PLAN_BYTES + Cfg::V_BYTES);
  bf16_t* const ow_smem = reinterpret_cast<bf16_t*>(
      smem_raw + Cfg::PLAN_BYTES + Cfg::V_BYTES + Cfg::DELTA_BYTES + Cfg::DELTA2_BYTES);
  bf16_t* const cw_smem = reinterpret_cast<bf16_t*>(
      smem_raw + Cfg::PLAN_BYTES + Cfg::V_BYTES + Cfg::DELTA_BYTES + Cfg::DELTA2_BYTES + Cfg::OW_BYTES);

  auto buf_ptr = [&](int chunk_slot, int n) -> bf16_t* {
    return v_bufs + static_cast<size_t>(chunk_slot * NC + n) * kFastH;
  };
  auto delta_ptr_smem = [&](int chunk_slot) -> bf16_t* {
    return (Cfg::DELTA_SLOTS == 1) ? delta_bufs : (delta_bufs + static_cast<size_t>(chunk_slot) * kFastH);
  };
  auto delta2_ptr_smem = [&](int chunk_slot) -> bf16_t* {
    return delta_ptr_smem(chunk_slot) + static_cast<size_t>(Cfg::DELTA_SLOTS) * kFastH;
  };

  if (wid == 0 && elect_one_sync()) {
#pragma unroll
    for (int i = 0; i < kChunkDepth; ++i) {
      mbarrier_init(plan.bar_ready[i], 1);
      mbarrier_init(plan.bar_consumed[i], kConsumerWarps);
    }
    fence_mbarrier_init();
  }
  pdl_wait();
  if (wid == 1) {
    tmem_allocate(Cfg::TMEM_COLS_ALLOC, &plan.tmem_base);
    tmem_release_alloc_permit();
  }
  __syncthreads();

  if (wid == 0) {
    // --- Producer Warp: single elected lane drives 1D TMA ---
    if (elect_one_sync()) {
      int gci = 0;
      for (int t = blockIdx.x; t < T; t += num_ctas) {
        const int64_t tok64 = static_cast<int64_t>(t);
        const bf16_t* const bank_tok = p.bank + tok64 * p.bank_stride_m;
        const bf16_t* const prefix_tok = p.prefix + tok64 * kFastH;
        const bf16_t* const delta_tok = p.delta + tok64 * kFastH;
        const bf16_t* const delta2_tok = p.delta2 + tok64 * kFastH;

        static_for<0, Cfg::NUM_CHUNKS>([&](auto ci_tok) {
          constexpr int CI = ci_tok.value;
          constexpr int NS = CI * NC;
          constexpr int AN = (N - NS < NC) ? (N - NS) : NC;
          constexpr bool HAS_PREFIX_ROW = (NS + AN == N);
          const int chunk_slot = gci & 1;

          if constexpr (Cfg::NUM_CHUNKS == 1 && Cfg::DELTA_SLOTS == 1) {
            if (gci >= 1) {
              mbarrier_wait_cta(plan.bar_consumed[(gci - 1) & 1], ((gci - 1) >> 1) & 1);
            }
          } else {
            const int pc = (gci >> 1) & 1;
            if (gci >= kChunkDepth) {
              mbarrier_wait_cta(plan.bar_consumed[chunk_slot], pc ^ 1);
            }
          }

          int tx_bytes = AN * kFastH * static_cast<int>(sizeof(bf16_t));
          if constexpr (HAS_PREFIX_ROW) {
            if (has_delta) {
              tx_bytes += kFastH * static_cast<int>(sizeof(bf16_t));
              if (p.delta2 != nullptr) tx_bytes += kFastH * static_cast<int>(sizeof(bf16_t));
            }
          }
          const bool load_weights = (gci == 0) && (Cfg::OW_IN_SMEM || Cfg::CW_IN_SMEM);
          if (load_weights) {
            if constexpr (Cfg::OW_IN_SMEM) tx_bytes += kFastH * static_cast<int>(sizeof(bf16_t));
            if constexpr (Cfg::CW_IN_SMEM) tx_bytes += kFastH * static_cast<int>(sizeof(bf16_t));
          }
          mbarrier_expect_tx_cta(plan.bar_ready[chunk_slot], static_cast<uint32_t>(tx_bytes));

          if (load_weights) {
            if constexpr (Cfg::OW_IN_SMEM) {
              cp_async_bulk(ow_smem, p.ow, kFastH * static_cast<int>(sizeof(bf16_t)), plan.bar_ready[chunk_slot]);
            }
            if constexpr (Cfg::CW_IN_SMEM) {
              cp_async_bulk(cw_smem, p.cw, kFastH * static_cast<int>(sizeof(bf16_t)), plan.bar_ready[chunk_slot]);
            }
          }

          static_for<0, AN>([&](auto n_tok) {
            constexpr int n = n_tok.value;
            constexpr int src_idx = NS + n;
            if constexpr (src_idx < N - 1) {
              cp_async_bulk(
                  buf_ptr(chunk_slot, n),
                  bank_tok + static_cast<int64_t>(src_idx) * p.bank_stride_r,
                  kFastH * static_cast<int>(sizeof(bf16_t)),
                  plan.bar_ready[chunk_slot]);
            } else {
              cp_async_bulk(
                  buf_ptr(chunk_slot, n),
                  prefix_tok,
                  kFastH * static_cast<int>(sizeof(bf16_t)),
                  plan.bar_ready[chunk_slot]);
            }
          });

          if constexpr (HAS_PREFIX_ROW) {
            if (has_delta) {
              cp_async_bulk(
                  delta_ptr_smem(chunk_slot),
                  delta_tok,
                  kFastH * static_cast<int>(sizeof(bf16_t)),
                  plan.bar_ready[chunk_slot]);
              if (p.delta2 != nullptr) {
                cp_async_bulk(
                    delta2_ptr_smem(chunk_slot),
                    delta2_tok,
                    kFastH * static_cast<int>(sizeof(bf16_t)),
                    plan.bar_ready[chunk_slot]);
              }
            }
          }
          ++gci;
        });
      }
    }
  } else {
    // --- 8 Consumer Warps (2 groups x 128 threads, 28 elems/thread) ---
    const int comp_wid = wid - 1;
    const int comp_tid = tid - 32;
    const int group = (comp_wid >= 4) ? 1 : 0;
    const int ct = comp_tid & (kConsumerGroupThreads - 1);
    const uint32_t my_v_tmem = plan.tmem_base + static_cast<uint32_t>(group * Cfg::TMEM_COLS_PER_GROUP);

    const int h0 = group * kTile + ct * 8;
    const int h3 = 6 * kTile + group * (kTile / 2) + ct * 4;

    float2 q_f[Cfg::CW_IN_SMEM ? 1 : 14];
    if constexpr (!Cfg::CW_IN_SMEM) {
      uint4 c0 = ld_global_nc_v4(p.cw + h0);
      uint4 c1 = ld_global_nc_v4(p.cw + h0 + 2 * kTile);
      uint4 c2 = ld_global_nc_v4(p.cw + h0 + 4 * kTile);
      uint2 c3 = ld_global_nc_v2(p.cw + h3);
      q_f[0] = unpack_bf16x2(c0.x); q_f[1] = unpack_bf16x2(c0.y);
      q_f[2] = unpack_bf16x2(c0.z); q_f[3] = unpack_bf16x2(c0.w);
      q_f[4] = unpack_bf16x2(c1.x); q_f[5] = unpack_bf16x2(c1.y);
      q_f[6] = unpack_bf16x2(c1.z); q_f[7] = unpack_bf16x2(c1.w);
      q_f[8] = unpack_bf16x2(c2.x); q_f[9] = unpack_bf16x2(c2.y);
      q_f[10] = unpack_bf16x2(c2.z); q_f[11] = unpack_bf16x2(c2.w);
      q_f[12] = unpack_bf16x2(c3.x); q_f[13] = unpack_bf16x2(c3.y);
    }

    constexpr bool OW_IN_REG = HAS_OUTPUT_NORM && !Cfg::OW_IN_SMEM;
    [[maybe_unused]] uint32_t ow_r[OW_IN_REG ? 14 : 1];
    if constexpr (OW_IN_REG) {
      uint4 o0 = ld_global_nc_v4(p.ow + h0);
      uint4 o1 = ld_global_nc_v4(p.ow + h0 + 2 * kTile);
      uint4 o2 = ld_global_nc_v4(p.ow + h0 + 4 * kTile);
      uint2 o3 = ld_global_nc_v2(p.ow + h3);
      ow_r[0] = o0.x; ow_r[1] = o0.y; ow_r[2] = o0.z; ow_r[3] = o0.w;
      ow_r[4] = o1.x; ow_r[5] = o1.y; ow_r[6] = o1.z; ow_r[7] = o1.w;
      ow_r[8] = o2.x; ow_r[9] = o2.y; ow_r[10] = o2.z; ow_r[11] = o2.w;
      ow_r[12] = o3.x; ow_r[13] = o3.y;
    }

    float2 acc32[14];
    int gci = 0;

    for (int t = blockIdx.x; t < T; t += num_ctas) {
      const int64_t tok64 = static_cast<int64_t>(t);
      bf16_t* const prefix_tok = p.prefix + tok64 * kFastH;

      float m_running = -FLT_MAX;
      float s_running = 0.0f;

      static_for<0, Cfg::NUM_CHUNKS>([&](auto ci_tok) {
        constexpr int CI = ci_tok.value;
        constexpr int NS = CI * NC;
        constexpr int AN = (N - NS < NC) ? (N - NS) : NC;
        constexpr bool IS_FIRST = (CI == 0);
        constexpr int PREFIX_LOCAL = (NS + AN == N) ? (N - 1 - NS) : -1;
        const int chunk_slot = gci & 1;
        const int pr = (gci >> 1) & 1;
        mbarrier_wait_cta(plan.bar_ready[chunk_slot], pr);

        float2 sq_local[AN];
        float2 dot_local[AN];
#pragma unroll
        for (int n = 0; n < AN; ++n) {
          sq_local[n] = make_float2(0.0f, 0.0f);
          dot_local[n] = make_float2(0.0f, 0.0f);
        }

        // Pass A: SI outer, n inner -> max SMEM/TMEM ILP & zero intra-pass shuffle stalls.
        auto run_pass_a_slice = [&](int si_idx, auto get_q4) {
          const int h_base = h0 + si_idx * (2 * kTile);
          [[maybe_unused]] uint4 cw_raw{};
          if constexpr (Cfg::CW_IN_SMEM) {
            cw_raw = *reinterpret_cast<const uint4*>(cw_smem + h_base);
          }
          static_for<0, AN>([&](auto n_tok) {
            constexpr int n = n_tok.value;
            uint4 vp = *reinterpret_cast<const uint4*>(buf_ptr(chunk_slot, n) + h_base);
            if constexpr (n == PREFIX_LOCAL) {
              if (has_delta) {
                const bf16_t* d_smem = delta_ptr_smem(chunk_slot) + h_base;
                uint4 dv = *reinterpret_cast<const uint4*>(d_smem);
                if (p.delta2 != nullptr) {
                  uint4 d2v = ld_smem_off_v4<Cfg::DELTA_BYTES>(d_smem);
                  add3_bf16x8_f32_inplace(vp, dv, d2v);
                } else {
                  add_bf16x8_inplace(vp, dv);
                }
                st_global_v4(prefix_tok + h_base, vp);
              }
              if constexpr (!STATIC_COMMON_PATH) {
                if (write_idx >= 0) {
                  st_global_v4(
                      p.bank + tok64 * p.bank_stride_m + static_cast<int64_t>(write_idx) * p.bank_stride_r + h_base,
                      vp);
                }
                if (aux_out != nullptr) st_global_v4(aux_out + tok64 * kFastH + h_base, vp);
              }
            }
            float2 f[4] = {
                unpack_bf16x2(vp.x), unpack_bf16x2(vp.y),
                unpack_bf16x2(vp.z), unpack_bf16x2(vp.w)};
            tmem_store_f32<8>(my_v_tmem, static_cast<uint32_t>((si_idx * NC + n) * 8), f);
            if constexpr (Cfg::CW_IN_SMEM) {
              sq_local[n] = f32x2_fma(f[0], f[0], sq_local[n]);
              dot_local[n] = f32x2_fma(f[0], unpack_bf16x2(cw_raw.x), dot_local[n]);
              sq_local[n] = f32x2_fma(f[1], f[1], sq_local[n]);
              dot_local[n] = f32x2_fma(f[1], unpack_bf16x2(cw_raw.y), dot_local[n]);
              sq_local[n] = f32x2_fma(f[2], f[2], sq_local[n]);
              dot_local[n] = f32x2_fma(f[2], unpack_bf16x2(cw_raw.z), dot_local[n]);
              sq_local[n] = f32x2_fma(f[3], f[3], sq_local[n]);
              dot_local[n] = f32x2_fma(f[3], unpack_bf16x2(cw_raw.w), dot_local[n]);
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                sq_local[n] = f32x2_fma(f[j], f[j], sq_local[n]);
                dot_local[n] = f32x2_fma(f[j], get_q4(j), dot_local[n]);
              }
            }
          });
        };

        if constexpr ((!STATIC_COMMON_PATH && Cfg::NUM_CHUNKS >= 2) || (Cfg::ACC_IN_TMEM && N == 4)) {
#pragma unroll 1
          for (int si = 0; si < 3; ++si) {
            run_pass_a_slice(si, [&](int) { return make_float2(0.0f, 0.0f); });
          }
        } else {
          static_for<0, 3>([&](auto si_tok) {
            constexpr int SI = si_tok.value;
            run_pass_a_slice(SI, [&](int j) -> float2 {
              if constexpr (!Cfg::CW_IN_SMEM) {
                return q_f[SI * 4 + j];
              } else {
                return make_float2(0.0f, 0.0f);
              }
            });
          });
        }

        // Slice 3 (tail 4 elements = 2 float2 pairs)
        {
          [[maybe_unused]] uint2 cw_raw{};
          if constexpr (Cfg::CW_IN_SMEM) {
            cw_raw = *reinterpret_cast<const uint2*>(cw_smem + h3);
          }
          static_for<0, AN>([&](auto n_tok) {
            constexpr int n = n_tok.value;
            uint2 vp = *reinterpret_cast<const uint2*>(buf_ptr(chunk_slot, n) + h3);
            if constexpr (n == PREFIX_LOCAL) {
              if (has_delta) {
                const bf16_t* d_smem = delta_ptr_smem(chunk_slot) + h3;
                uint2 dv = *reinterpret_cast<const uint2*>(d_smem);
                if (p.delta2 != nullptr) {
                  uint2 d2v = ld_smem_off_v2<Cfg::DELTA_BYTES>(d_smem);
                  vp.x = add3_bf16x2_f32(vp.x, dv.x, d2v.x);
                  vp.y = add3_bf16x2_f32(vp.y, dv.y, d2v.y);
                } else {
                  vp.x = add_bf16x2(vp.x, dv.x);
                  vp.y = add_bf16x2(vp.y, dv.y);
                }
                st_global_v2(prefix_tok + h3, vp);
              }
              if constexpr (!STATIC_COMMON_PATH) {
                if (write_idx >= 0) {
                  st_global_v2(
                      p.bank + tok64 * p.bank_stride_m + static_cast<int64_t>(write_idx) * p.bank_stride_r + h3,
                      vp);
                }
                if (aux_out != nullptr) st_global_v2(aux_out + tok64 * kFastH + h3, vp);
              }
            }
            float2 f[2] = {unpack_bf16x2(vp.x), unpack_bf16x2(vp.y)};
            tmem_store_f32<4>(my_v_tmem, static_cast<uint32_t>((3 * NC) * 8 + n * 4), f);
            sq_local[n] = f32x2_fma(f[0], f[0], sq_local[n]);
            sq_local[n] = f32x2_fma(f[1], f[1], sq_local[n]);
            if constexpr (Cfg::CW_IN_SMEM) {
              dot_local[n] = f32x2_fma(f[0], unpack_bf16x2(cw_raw.x), dot_local[n]);
              dot_local[n] = f32x2_fma(f[1], unpack_bf16x2(cw_raw.y), dot_local[n]);
            } else {
              dot_local[n] = f32x2_fma(f[0], q_f[12], dot_local[n]);
              dot_local[n] = f32x2_fma(f[1], q_f[13], dot_local[n]);
            }
          });
        }

        // Release SMEM stage immediately so producer TMA overlaps with reductions & Pass B.
        fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) mbarrier_arrive_cta(plan.bar_consumed[chunk_slot]);

        // Warp + CTA reduction of (sq, dot) across 8 consumer warps (overlaps with TMEM store!).
        float2 reduce_pair[AN];
#pragma unroll
        for (int n = 0; n < AN; ++n) {
          reduce_pair[n] = warp_reduce_sum_f32x2(
              make_float2(sq_local[n].x + sq_local[n].y, dot_local[n].x + dot_local[n].y));
        }
        if (lane == 0) {
#pragma unroll
          for (int n = 0; n < AN; ++n) plan.ws_stats[comp_wid][n] = reduce_pair[n];
        }
        named_barrier_sync(kConsumerThreads, 0);

        // 1-pass cross-warp reduction (4 lanes/row -> handles AN <= 8 in 1 pass, 2 shuffles!).
        float logit_n[AN];
        {
          const int stat_n = lane >> 2;
          const int stat_p = lane & 3;
          float2 totals = make_float2(0.0f, 0.0f);
          if (stat_n < AN) {
            float2 a = plan.ws_stats[stat_p][stat_n];
            float2 b = plan.ws_stats[stat_p + 4][stat_n];
            totals = make_float2(a.x + b.x, a.y + b.y);
          }
          totals.x += __shfl_down_sync(0xffffffffu, totals.x, 2, 4);
          totals.y += __shfl_down_sync(0xffffffffu, totals.y, 2, 4);
          totals.x += __shfl_down_sync(0xffffffffu, totals.x, 1, 4);
          totals.y += __shfl_down_sync(0xffffffffu, totals.y, 1, 4);
          float local_logit = 0.0f;
          if (stat_n < AN && stat_p == 0) {
            local_logit = totals.y * fast_rsqrtf(totals.x * kInvFastH + p.eps);
          }
#pragma unroll
          for (int n = 0; n < AN; ++n) {
            logit_n[n] = __shfl_sync(0xffffffffu, local_logit, n * 4);
          }
        }

        float m_chunk = logit_n[0];
#pragma unroll
        for (int n = 1; n < AN; ++n) m_chunk = fmaxf(m_chunk, logit_n[n]);

        float m_new;
        float corr;
        if constexpr (IS_FIRST) {
          m_new = m_chunk;
          corr = 0.0f;
        } else {
          m_new = fmaxf(m_running, m_chunk);
          corr = (m_running == m_new) ? 1.0f : fast_exp2f((m_running - m_new) * kLog2E);
        }
        float w_n[AN];
        float w_sum = 0.0f;
#pragma unroll
        for (int n = 0; n < AN; ++n) {
          w_n[n] = fast_exp2f((logit_n[n] - m_new) * kLog2E);
          w_sum += w_n[n];
        }

        // Wait for TMEM stores right before Pass B loads (latency hidden behind reductions!).
        tmem_store_wait();

        // Pass B: TMEM loads -> FP32x2 FMA into acc32 (or ping-pong TMEM acc on 2-CTA/SM!).
        if constexpr (Cfg::ACC_IN_TMEM) {
          constexpr bool IS_LAST = (CI == Cfg::NUM_CHUNKS - 1);
          constexpr uint32_t READ_ACC_OFF = ((CI & 1) == 1) ? 64u : 92u;
          constexpr uint32_t WRITE_ACC_OFF = ((CI & 1) == 0) ? 64u : 92u;

          static_for<0, 3>([&](auto si_tok) {
            constexpr int SI = si_tok.value;
            if constexpr (IS_LAST) {
              tmem_load_f32<8>(my_v_tmem, READ_ACC_OFF + static_cast<uint32_t>(SI * 8), acc32 + SI * 4);
              const float2 corr2 = make_float2(corr, corr);
#pragma unroll
              for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_mul(acc32[SI * 4 + j], corr2);
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[4];
                tmem_load_f32<8>(my_v_tmem, static_cast<uint32_t>((SI * NC + n) * 8), f_cur);
                const float2 wn = make_float2(w_n[n], w_n[n]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_fma(wn, f_cur[j], acc32[SI * 4 + j]);
              });
            } else {
              float2 cur[4];
              if constexpr (!IS_FIRST) {
                tmem_load_f32<8>(my_v_tmem, READ_ACC_OFF + static_cast<uint32_t>(SI * 8), cur);
                const float2 corr2 = make_float2(corr, corr);
#pragma unroll
                for (int j = 0; j < 4; ++j) cur[j] = f32x2_mul(cur[j], corr2);
              }
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[4];
                tmem_load_f32<8>(my_v_tmem, static_cast<uint32_t>((SI * NC + n) * 8), f_cur);
                const float2 wn = make_float2(w_n[n], w_n[n]);
                if constexpr (IS_FIRST && n == 0) {
#pragma unroll
                  for (int j = 0; j < 4; ++j) cur[j] = f32x2_mul(wn, f_cur[j]);
                } else {
#pragma unroll
                  for (int j = 0; j < 4; ++j) cur[j] = f32x2_fma(wn, f_cur[j], cur[j]);
                }
              });
              tmem_store_f32<8>(my_v_tmem, WRITE_ACC_OFF + static_cast<uint32_t>(SI * 8), cur);
            }
          });

          // Slice 3 Pass B (ACC_IN_TMEM)
          {
            if constexpr (IS_LAST) {
              tmem_load_f32<4>(my_v_tmem, READ_ACC_OFF + 24u, acc32 + 12);
              const float2 corr2 = make_float2(corr, corr);
              acc32[12] = f32x2_mul(acc32[12], corr2);
              acc32[13] = f32x2_mul(acc32[13], corr2);
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[2];
                tmem_load_f32<4>(my_v_tmem, static_cast<uint32_t>((3 * NC) * 8 + n * 4), f_cur);
                const float2 wn = make_float2(w_n[n], w_n[n]);
                acc32[12] = f32x2_fma(wn, f_cur[0], acc32[12]);
                acc32[13] = f32x2_fma(wn, f_cur[1], acc32[13]);
              });
              tmem_load_wait();
            } else {
              float2 cur[2];
              if constexpr (!IS_FIRST) {
                tmem_load_f32<4>(my_v_tmem, READ_ACC_OFF + 24u, cur);
                const float2 corr2 = make_float2(corr, corr);
                cur[0] = f32x2_mul(cur[0], corr2);
                cur[1] = f32x2_mul(cur[1], corr2);
              }
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[2];
                tmem_load_f32<4>(my_v_tmem, static_cast<uint32_t>((3 * NC) * 8 + n * 4), f_cur);
                const float2 wn = make_float2(w_n[n], w_n[n]);
                if constexpr (IS_FIRST && n == 0) {
                  cur[0] = f32x2_mul(wn, f_cur[0]);
                  cur[1] = f32x2_mul(wn, f_cur[1]);
                } else {
                  cur[0] = f32x2_fma(wn, f_cur[0], cur[0]);
                  cur[1] = f32x2_fma(wn, f_cur[1], cur[1]);
                }
              });
              tmem_store_f32<4>(my_v_tmem, WRITE_ACC_OFF + 24u, cur);
            }
          }
        } else {
          constexpr bool STREAM_PASSB = (!STATIC_COMMON_PATH && NC >= 3);
          static_for<0, 3>([&](auto si_tok) {
            constexpr int SI = si_tok.value;
            if constexpr (STREAM_PASSB) {
              if constexpr (!IS_FIRST) {
                const float2 corr2 = make_float2(corr, corr);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_mul(acc32[SI * 4 + j], corr2);
              }
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[4];
                tmem_load_f32<8>(my_v_tmem, static_cast<uint32_t>((SI * NC + n) * 8), f_cur);
                tmem_load_wait();
                const float2 wn = make_float2(w_n[n], w_n[n]);
                if constexpr (IS_FIRST && n == 0) {
#pragma unroll
                  for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_mul(wn, f_cur[j]);
                } else {
#pragma unroll
                  for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_fma(wn, f_cur[j], acc32[SI * 4 + j]);
                }
              });
            } else {
              float2 f_cache[AN][4];
#pragma unroll
              for (int n = 0; n < AN; ++n) {
                tmem_load_f32<8>(my_v_tmem, static_cast<uint32_t>((SI * NC + n) * 8), f_cache[n]);
              }
              tmem_load_wait();
              if constexpr (IS_FIRST) {
                const float2 w0 = make_float2(w_n[0], w_n[0]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_mul(w0, f_cache[0][j]);
#pragma unroll
                for (int n = 1; n < AN; ++n) {
                  const float2 wn = make_float2(w_n[n], w_n[n]);
#pragma unroll
                  for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_fma(wn, f_cache[n][j], acc32[SI * 4 + j]);
                }
              } else {
                const float2 corr2 = make_float2(corr, corr);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_mul(acc32[SI * 4 + j], corr2);
#pragma unroll
                for (int n = 0; n < AN; ++n) {
                  const float2 wn = make_float2(w_n[n], w_n[n]);
#pragma unroll
                  for (int j = 0; j < 4; ++j) acc32[SI * 4 + j] = f32x2_fma(wn, f_cache[n][j], acc32[SI * 4 + j]);
                }
              }
            }
          });

          // Slice 3 Pass B
          {
            if constexpr (STREAM_PASSB) {
              if constexpr (!IS_FIRST) {
                const float2 corr2 = make_float2(corr, corr);
                acc32[12] = f32x2_mul(acc32[12], corr2);
                acc32[13] = f32x2_mul(acc32[13], corr2);
              }
              static_for<0, AN>([&](auto n_tok) {
                constexpr int n = n_tok.value;
                float2 f_cur[2];
                tmem_load_f32<4>(my_v_tmem, static_cast<uint32_t>((3 * NC) * 8 + n * 4), f_cur);
                tmem_load_wait();
                const float2 wn = make_float2(w_n[n], w_n[n]);
                if constexpr (IS_FIRST && n == 0) {
                  acc32[12] = f32x2_mul(wn, f_cur[0]);
                  acc32[13] = f32x2_mul(wn, f_cur[1]);
                } else {
                  acc32[12] = f32x2_fma(wn, f_cur[0], acc32[12]);
                  acc32[13] = f32x2_fma(wn, f_cur[1], acc32[13]);
                }
              });
            } else {
              float2 f_cache[AN][2];
#pragma unroll
              for (int n = 0; n < AN; ++n) {
                tmem_load_f32<4>(my_v_tmem, static_cast<uint32_t>((3 * NC) * 8 + n * 4), f_cache[n]);
              }
              tmem_load_wait();
              if constexpr (IS_FIRST) {
                const float2 w0 = make_float2(w_n[0], w_n[0]);
                acc32[12] = f32x2_mul(w0, f_cache[0][0]);
                acc32[13] = f32x2_mul(w0, f_cache[0][1]);
#pragma unroll
                for (int n = 1; n < AN; ++n) {
                  const float2 wn = make_float2(w_n[n], w_n[n]);
                  acc32[12] = f32x2_fma(wn, f_cache[n][0], acc32[12]);
                  acc32[13] = f32x2_fma(wn, f_cache[n][1], acc32[13]);
                }
              } else {
                const float2 corr2 = make_float2(corr, corr);
                acc32[12] = f32x2_mul(acc32[12], corr2);
                acc32[13] = f32x2_mul(acc32[13], corr2);
#pragma unroll
                for (int n = 0; n < AN; ++n) {
                  const float2 wn = make_float2(w_n[n], w_n[n]);
                  acc32[12] = f32x2_fma(wn, f_cache[n][0], acc32[12]);
                  acc32[13] = f32x2_fma(wn, f_cache[n][1], acc32[13]);
                }
              }
            }
          }
        }

        if constexpr (IS_FIRST) {
          s_running = w_sum;
        } else {
          s_running = s_running * corr + w_sum;
        }
        m_running = m_new;
        ++gci;
      });

      // Epilogue: fused output RMSNorm (optional) + OCP MXFP8 1x32 UE8M0 quantization (+ optional BF16).
      char* const out_q_tok = p.out_q + tok64 * kFastH;
      bf16_t* const out_bf16_tok = (p.out_bf16 != nullptr) ? (p.out_bf16 + tok64 * kFastH) : nullptr;
      const int64_t tile_row = (tok64 >> 7) * static_cast<int64_t>(kFastColBlocks);
      const int64_t in_tile = ((tok64 & 31LL) << 4) + (((tok64 >> 5) & 3LL) << 2);
      const int64_t lin_row_off = tok64 * static_cast<int64_t>(kFastG);
      const bool swizzled = (p.swizzled != 0);
      const bool pack_scale4 = (p.pack_scale4 != 0);

      if constexpr (HAS_OUTPUT_NORM) {
        // Pre-barrier fused-hw: accumulate sq_pair + overwrite acc32 in-place with hw = acc32 * ow
        // + reduce all 4 slices' hw_amax before named_barrier_sync -> 4-slice ILP single-mul epilogue!
        float2 sq_pair = make_float2(0.0f, 0.0f);
        float hw_amax[4];
        static_for<0, 3>([&](auto si_tok) {
          constexpr int SI = si_tok.value;
          uint4 owv;
          if constexpr (Cfg::OW_IN_SMEM) {
            owv = *reinterpret_cast<const uint4*>(ow_smem + h0 + SI * (2 * kTile));
          } else {
            owv = make_uint4(ow_r[SI * 4 + 0], ow_r[SI * 4 + 1], ow_r[SI * 4 + 2], ow_r[SI * 4 + 3]);
          }
          const uint32_t oww[4] = {owv.x, owv.y, owv.z, owv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 a = acc32[SI * 4 + j];
            sq_pair = f32x2_fma(a, a, sq_pair);
            acc32[SI * 4 + j] = f32x2_mul(a, unpack_bf16x2(oww[j]));
          }
          const float lm = absmax8_f32(
              acc32[SI * 4 + 0].x, acc32[SI * 4 + 0].y, acc32[SI * 4 + 1].x, acc32[SI * 4 + 1].y,
              acc32[SI * 4 + 2].x, acc32[SI * 4 + 2].y, acc32[SI * 4 + 3].x, acc32[SI * 4 + 3].y);
          float am = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
          hw_amax[SI] = max_f32(am, __shfl_xor_sync(0xffffffffu, am, 2));
        });
        {
          uint2 owv;
          if constexpr (Cfg::OW_IN_SMEM) {
            owv = *reinterpret_cast<const uint2*>(ow_smem + h3);
          } else {
            owv = make_uint2(ow_r[12], ow_r[13]);
          }
          sq_pair = f32x2_fma(acc32[12], acc32[12], sq_pair);
          sq_pair = f32x2_fma(acc32[13], acc32[13], sq_pair);
          acc32[12] = f32x2_mul(acc32[12], unpack_bf16x2(owv.x));
          acc32[13] = f32x2_mul(acc32[13], unpack_bf16x2(owv.y));
          const float lm = absmax4_f32(acc32[12].x, acc32[12].y, acc32[13].x, acc32[13].y);
          float am = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
          am = max_f32(am, __shfl_xor_sync(0xffffffffu, am, 2));
          hw_amax[3] = max_f32(am, __shfl_xor_sync(0xffffffffu, am, 4));
        }

        float wsq = warp_reduce_sum_f32(sq_pair.x + sq_pair.y);
        if (lane == 0) plan.ws_stats[comp_wid][0] = make_float2(wsq, 0.0f);
        named_barrier_sync(kConsumerThreads, 0);

        float tot_sq = (lane < kConsumerWarps) ? plan.ws_stats[lane][0].x : 0.0f;
#pragma unroll
        for (int off = kConsumerWarps / 2; off > 0; off >>= 1) {
          tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, off, kConsumerWarps);
        }
        if (lane == 0) {
          tot_sq = fast_rsqrtf(tot_sq * kInvFastH + p.out_norm_eps * s_running * s_running);
        }
        const float out_rsig = __shfl_sync(0xffffffffu, tot_sq, 0);

        // Compute all 4 slices' UE8M0 scales & inv_scales back-to-back (4x ILP, zero branches!).
        uint32_t sf[4];
        float inv_scale[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          compute_mxfp8_scale(mul_rn_f32_noftz(hw_amax[s], out_rsig), sf[s], inv_scale[s]);
        }

        // Hoist out_bf16 & comb_exp check ONCE across all 4 slices -> straight-line FP8 stores!
        if (__builtin_expect(out_bf16_tok == nullptr, 1)) {
          float comb[4];
          uint32_t ok = 1u;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            comb[s] = mul_rn_f32_noftz(out_rsig, inv_scale[s]);
            const uint32_t e = (__float_as_uint(comb[s]) >> 23) & 0xffu;
            ok &= static_cast<uint32_t>((e - 1u) < 254u);
          }
          if (__builtin_expect(ok != 0u, 1)) {
            static_for<0, 3>([&](auto si_tok) {
              constexpr int SI = si_tok.value;
              quant_store_e4m3x8(
                  out_q_tok + h0 + SI * (2 * kTile),
                  acc32[SI * 4 + 0].x, acc32[SI * 4 + 0].y, acc32[SI * 4 + 1].x, acc32[SI * 4 + 1].y,
                  acc32[SI * 4 + 2].x, acc32[SI * 4 + 2].y, acc32[SI * 4 + 3].x, acc32[SI * 4 + 3].y,
                  comb[SI]);
            });
            quant_store_e4m3x4(
                out_q_tok + h3, acc32[12].x, acc32[12].y, acc32[13].x, acc32[13].y, comb[3]);
          } else {
            const float2 sc2 = make_float2(out_rsig, out_rsig);
            static_for<0, 3>([&](auto si_tok) {
              constexpr int SI = si_tok.value;
              const float2 y0 = f32x2_mul(acc32[SI * 4 + 0], sc2);
              const float2 y1 = f32x2_mul(acc32[SI * 4 + 1], sc2);
              const float2 y2 = f32x2_mul(acc32[SI * 4 + 2], sc2);
              const float2 y3 = f32x2_mul(acc32[SI * 4 + 3], sc2);
              quant_store_e4m3x8(
                  out_q_tok + h0 + SI * (2 * kTile),
                  y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y, inv_scale[SI]);
            });
            const float2 y0 = f32x2_mul(acc32[12], sc2);
            const float2 y1 = f32x2_mul(acc32[13], sc2);
            quant_store_e4m3x4(out_q_tok + h3, y0.x, y0.y, y1.x, y1.y, inv_scale[3]);
          }
        } else {
          const float2 sc2 = make_float2(out_rsig, out_rsig);
          static_for<0, 3>([&](auto si_tok) {
            constexpr int SI = si_tok.value;
            const int h_base = h0 + SI * (2 * kTile);
            const float2 y0 = f32x2_mul(acc32[SI * 4 + 0], sc2);
            const float2 y1 = f32x2_mul(acc32[SI * 4 + 1], sc2);
            const float2 y2 = f32x2_mul(acc32[SI * 4 + 2], sc2);
            const float2 y3 = f32x2_mul(acc32[SI * 4 + 3], sc2);
            st_global_v4(
                out_bf16_tok + h_base,
                make_uint4(
                    pack_bf16x2(y0.x, y0.y), pack_bf16x2(y1.x, y1.y),
                    pack_bf16x2(y2.x, y2.y), pack_bf16x2(y3.x, y3.y)));
            quant_store_e4m3x8(
                out_q_tok + h_base,
                y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y, inv_scale[SI]);
          });
          const float2 y0 = f32x2_mul(acc32[12], sc2);
          const float2 y1 = f32x2_mul(acc32[13], sc2);
          st_global_v2(
              out_bf16_tok + h3,
              make_uint2(pack_bf16x2(y0.x, y0.y), pack_bf16x2(y1.x, y1.y)));
          quant_store_e4m3x4(out_q_tok + h3, y0.x, y0.y, y1.x, y1.y, inv_scale[3]);
        }

        // All 4 scale stores back-to-back (4x ILP on shuffles + st_u32).
        static_for<0, 3>([&](auto si_tok) {
          constexpr int SI = si_tok.value;
          store_scale_4lanes_fast(
              sf[SI], (h0 + SI * (2 * kTile)) >> 5, tile_row, in_tile, lin_row_off,
              swizzled, pack_scale4, p.out_scale, lane);
        });
        store_scale_8lanes_fast(
            sf[3], h3 >> 5, tile_row, in_tile, lin_row_off,
            swizzled, pack_scale4, p.out_scale, lane);
      } else {
        const float inv_s = fast_rcpf(s_running);
        const float2 inv2 = make_float2(inv_s, inv_s);
        static_for<0, 3>([&](auto si_tok) {
          constexpr int SI = si_tok.value;
          const int h_base = h0 + SI * (2 * kTile);
          fast_quant_store_8_4lanes(
              f32x2_mul(acc32[SI * 4 + 0], inv2),
              f32x2_mul(acc32[SI * 4 + 1], inv2),
              f32x2_mul(acc32[SI * 4 + 2], inv2),
              f32x2_mul(acc32[SI * 4 + 3], inv2),
              h_base, tile_row, in_tile, lin_row_off,
              swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
        });
        {
          fast_quant_store_4_8lanes(
              f32x2_mul(acc32[12], inv2),
              f32x2_mul(acc32[13], inv2),
              h3, tile_row, in_tile, lin_row_off,
              swizzled, pack_scale4, out_q_tok, p.out_scale, out_bf16_tok, lane);
        }
      }
    }

    // Zero SWIZZLE_32_4_4 padding rows on the lightest trailing CTAs (zero extra CTAs!).
    if (p.swizzled && (T & 127) != 0) {
      const int pad_ctas = (num_ctas < 7) ? num_ctas : 7;
      const int pad_rank = static_cast<int>(blockIdx.x) - (num_ctas - pad_ctas);
      if (pad_rank >= 0) {
        const int m_rem = T & 127;
        char* band_base =
            p.out_scale + (static_cast<int64_t>(T >> 7) * static_cast<int64_t>(kFastColBlocks)) * 512LL;
        constexpr int kTotalLines = kFastColBlocks * 32;  // 1792 == 7 * 256
#pragma unroll 1
        for (int idx = pad_rank * kConsumerThreads + comp_tid;
             idx < kTotalLines;
             idx += pad_ctas * kConsumerThreads) {
          zero_swizzle_tile_line(band_base, idx >> 5, idx & 31, m_rem);
        }
      }
    }
    tmem_fence_before_sync();
  }

  __syncthreads();
  if (wid == 1) {
    tmem_free(plan.tmem_base, Cfg::TMEM_COLS_ALLOC);
    if (lane == 0) {
      pdl_launch_dependents();
    }
  }
#else
  (void)p;
#endif
}

template <int N, int NC, bool RELEASE_TMEM, bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
inline void launch_prefill_tma(const FastMxfp8Params& p, int dev_id, int sm_count, cudaStream_t stream) {
  using Cfg = PrefillConfig<N, NC, RELEASE_TMEM, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>;

  constexpr auto kFn =
      attn_res_mxfp8_prefill_tma_tmem_kernel<N, NC, RELEASE_TMEM, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>;
  ensure_smem_configured<kFn>(dev_id, Cfg::SMEM_BYTES);

  const int max_ctas = RELEASE_TMEM ? (sm_count * 2) : sm_count;
  const int grid = (p.T < max_ctas) ? p.T : max_ctas;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(grid), 1u, 1u);
  cfg.blockDim = dim3(kPrefillBlk, 1u, 1u);
  cfg.dynamicSmemBytes = Cfg::SMEM_BYTES;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kFn, p));
}

template <int WARPS, int CHUNKS, bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
inline void launch_prefill_nvb0_cfg(const FastMxfp8Params& p, bool vec32, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(p.T), 1u, 1u);
  cfg.blockDim = dim3(static_cast<uint32_t>(WARPS * 32), 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  if (vec32) {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, attn_res_mxfp8_prefill_nvb0_kernel<WARPS, CHUNKS, STATIC_COMMON_PATH, HAS_OUTPUT_NORM, true>, p));
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, attn_res_mxfp8_prefill_nvb0_kernel<WARPS, CHUNKS, STATIC_COMMON_PATH, HAS_OUTPUT_NORM, false>, p));
  }
}

template <bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
inline void launch_prefill_nvb0(const FastMxfp8Params& p, bool vec32, int sm_count, cudaStream_t stream) {
  if (p.T <= sm_count) {
    launch_prefill_nvb0_cfg<14, 1, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, vec32, stream);
  } else {
    launch_prefill_nvb0_cfg<7, 2, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, vec32, stream);
  }
}

template <bool STATIC_COMMON_PATH, bool HAS_OUTPUT_NORM>
inline void dispatch_prefill_n(
    const FastMxfp8Params& p, int nvb, bool vec32, int dev_id, int sm_count, cudaStream_t stream) {
  const int T = p.T;
  const bool wave2 = (T > sm_count) && (T <= sm_count * 2);
  switch (nvb) {
    case 0:
      launch_prefill_nvb0<STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, vec32, sm_count, stream);
      break;
    case 1:
      if (wave2) {
        launch_prefill_tma<2, 2, true, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      } else {
        launch_prefill_tma<2, 2, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      }
      break;
    case 2:
      if (T > sm_count && T <= 1536) {
        launch_prefill_tma<3, 2, true, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      } else {
        launch_prefill_tma<3, 3, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      }
      break;
    case 3:
      if (wave2) {
        launch_prefill_tma<4, 2, true, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      } else {
        launch_prefill_tma<4, 4, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      }
      break;
    case 4:
      if (wave2) {
        launch_prefill_tma<5, 2, true, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      } else if (T <= sm_count) {
        launch_prefill_tma<5, 4, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      } else {
        launch_prefill_tma<5, 5, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      }
      break;
    case 5:
      launch_prefill_tma<6, 3, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      break;
    case 6:
      launch_prefill_tma<7, 5, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      break;
    case 7:
      launch_prefill_tma<8, 5, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      break;
    case 8:
      launch_prefill_tma<9, 5, false, STATIC_COMMON_PATH, HAS_OUTPUT_NORM>(p, dev_id, sm_count, stream);
      break;
    default:
      TVM_FFI_ICHECK(false) << "Invalid nvb for fast H=7168 Prefill AttnRes MXFP8: " << nvb;
  }
}

#endif  // LAOYAO_ATTN_RES_MODE == 2

// ===========================================================================
// TVM-FFI Entrypoint
// ===========================================================================

void RunAttnResidualMxfp8Quant(
    tvm::ffi::TensorView prefix,
    tvm::ffi::TensorView delta,
    tvm::ffi::TensorView delta2,
    tvm::ffi::TensorView bank,
    tvm::ffi::TensorView cw,
    tvm::ffi::TensorView ow,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_scale,
    tvm::ffi::TensorView out_bf16,
    tvm::ffi::TensorView aux_out,
    int32_t nvb,
    double eps,
    double out_norm_eps,
    int32_t block_write_idx,
    int32_t has_delta,
    int32_t has_delta2,
    int32_t has_out_norm,
    int32_t has_aux_out,
    int32_t has_bf16,
    int32_t swizzled) {
  TVM_FFI_ICHECK_EQ(prefix.device().device_type, kDLCUDA);
  const int dev_id = prefix.device().device_id;
  TVM_FFI_ICHECK(is_bf16(prefix) && is_bf16(bank) && is_bf16(cw) && is_u8(out_q) && is_u8(out_scale));
  if (has_delta != 0) TVM_FFI_ICHECK(is_bf16(delta));
  if (has_delta2 != 0) {
    TVM_FFI_ICHECK(has_delta != 0) << "delta2 requires delta";
    TVM_FFI_ICHECK(is_bf16(delta2));
  }
  if (has_out_norm != 0) TVM_FFI_ICHECK(is_bf16(ow));
  if (has_aux_out != 0) TVM_FFI_ICHECK(is_bf16(aux_out));
  if (has_bf16 != 0) TVM_FFI_ICHECK(is_bf16(out_bf16));

  TVM_FFI_ICHECK_EQ(prefix.ndim(), 2);
  const int64_t T64 = prefix.size(0);
  const int64_t H64 = prefix.size(1);
  if (T64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  char* const out_scale_ptr = static_cast<char*>(out_scale.data_ptr());
  const int32_t G = static_cast<int32_t>(H64 / 32);
  const int32_t pack_scale4 =
      (((G & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_scale_ptr) & 3u) == 0u)) ? 1 : 0;

#if LAOYAO_ATTN_RES_MODE == 0
  TVM_FFI_ICHECK(H64 > 0 && (H64 % 32) == 0);
  TVM_FFI_ICHECK(nvb >= 0 && nvb <= kDynMaxNvb);

  DynMxfp8Params p{};
  p.prefix = static_cast<bf16_t*>(prefix.data_ptr());
  p.delta = static_cast<const bf16_t*>(delta.data_ptr());
  p.delta2 = static_cast<const bf16_t*>(delta2.data_ptr());
  p.bank = static_cast<bf16_t*>(bank.data_ptr());
  p.cw = static_cast<const bf16_t*>(cw.data_ptr());
  p.ow = static_cast<const bf16_t*>(ow.data_ptr());
  p.out_q = static_cast<char*>(out_q.data_ptr());
  p.out_scale = out_scale_ptr;
  p.out_bf16 = static_cast<bf16_t*>(out_bf16.data_ptr());
  p.aux_out = static_cast<bf16_t*>(aux_out.data_ptr());
  p.bank_stride_m = bank.stride(0);
  p.bank_stride_r = bank.stride(1);
  p.T = static_cast<int32_t>(T64);
  p.H = static_cast<int32_t>(H64);
  p.G = G;
  p.n_col_blocks = (G + 3) / 4;
  p.nvb = nvb;
  p.eps = static_cast<float>(eps);
  p.out_norm_eps = static_cast<float>(out_norm_eps);
  p.block_write_idx = block_write_idx;
  p.has_delta = has_delta;
  p.has_delta2 = has_delta2;
  p.has_out_norm = has_out_norm;
  p.has_aux_out = has_aux_out;
  p.has_bf16 = has_bf16;
  p.swizzled = swizzled;
  p.pack_scale4 = pack_scale4;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<uint32_t>(T64), 1u, 1u);
  cfg.blockDim = dim3(kDynThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, attn_res_mxfp8_dynamic_kernel, p));

#else  // MODE == 1 || MODE == 2
  TVM_FFI_ICHECK_EQ(H64, kFastH);
  TVM_FFI_ICHECK(nvb >= 0 && nvb <= 8);

  FastMxfp8Params p{};
  p.prefix = static_cast<bf16_t*>(prefix.data_ptr());
  p.delta = (has_delta != 0) ? static_cast<const bf16_t*>(delta.data_ptr()) : nullptr;
  p.delta2 = (has_delta2 != 0) ? static_cast<const bf16_t*>(delta2.data_ptr()) : nullptr;
  p.bank = static_cast<bf16_t*>(bank.data_ptr());
  p.cw = static_cast<const bf16_t*>(cw.data_ptr());
  p.ow = (has_out_norm != 0) ? static_cast<const bf16_t*>(ow.data_ptr()) : nullptr;
  p.out_q = static_cast<char*>(out_q.data_ptr());
  p.out_scale = out_scale_ptr;
  p.out_bf16 = (has_bf16 != 0) ? static_cast<bf16_t*>(out_bf16.data_ptr()) : nullptr;
  p.aux_out = (has_aux_out != 0) ? static_cast<bf16_t*>(aux_out.data_ptr()) : nullptr;
  p.bank_stride_m = bank.stride(0);
  p.bank_stride_r = bank.stride(1);
  p.T = static_cast<int32_t>(T64);
  p.eps = static_cast<float>(eps);
  p.out_norm_eps = static_cast<float>(out_norm_eps);
  p.block_write_idx = block_write_idx;
  p.swizzled = swizzled;
  p.pack_scale4 = pack_scale4;

  const bool static_common =
      (has_delta != 0) && (has_out_norm != 0) && (block_write_idx < 0) && (has_aux_out == 0);
  const int sm_count = get_device_sm_count(dev_id);

#if LAOYAO_ATTN_RES_MODE == 1
  if (static_cast<int64_t>(p.T) * 7LL <= static_cast<int64_t>(sm_count)) {
    dispatch_decode_flags<7>(p, nvb, static_common, has_out_norm != 0, stream);
  } else {
    dispatch_decode_flags<4>(p, nvb, static_common, has_out_norm != 0, stream);
  }
#else  // LAOYAO_ATTN_RES_MODE == 2
  const bool bank_used = (nvb > 0) || (block_write_idx >= 0);
  const int64_t nb_total = bank.size(1);
  const bool vec32 =
      ((reinterpret_cast<uintptr_t>(p.prefix) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(p.cw) & 31u) == 0u) &&
      (p.delta == nullptr || (reinterpret_cast<uintptr_t>(p.delta) & 31u) == 0u) &&
      (p.delta2 == nullptr || (reinterpret_cast<uintptr_t>(p.delta2) & 31u) == 0u) &&
      (p.ow == nullptr || (reinterpret_cast<uintptr_t>(p.ow) & 31u) == 0u) &&
      (p.out_bf16 == nullptr || (reinterpret_cast<uintptr_t>(p.out_bf16) & 31u) == 0u) &&
      (p.aux_out == nullptr || (reinterpret_cast<uintptr_t>(p.aux_out) & 31u) == 0u) &&
      (!bank_used || (
          ((reinterpret_cast<uintptr_t>(p.bank) & 31u) == 0u) &&
          (T64 <= 1 || ((static_cast<uint64_t>(p.bank_stride_m) * 2ull) & 31ull) == 0ull) &&
          (nb_total <= 1 || ((static_cast<uint64_t>(p.bank_stride_r) * 2ull) & 31ull) == 0ull)));

  if (static_common) {
    dispatch_prefill_n<true, true>(p, nvb, vec32, dev_id, sm_count, stream);
  } else if (has_out_norm != 0) {
    dispatch_prefill_n<false, true>(p, nvb, vec32, dev_id, sm_count, stream);
  } else {
    dispatch_prefill_n<false, false>(p, nvb, vec32, dev_id, sm_count, stream);
  }
#endif

#endif
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunAttnResidualMxfp8Quant);
