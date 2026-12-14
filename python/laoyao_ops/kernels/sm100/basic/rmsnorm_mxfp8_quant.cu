// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused RMSNorm + OCP MXFP8 Quantization
// (`rmsnorm_mxfp8_quant` & `fused_add_rmsnorm_mxfp8_quant`).
//
// Fuses in a single AOT kernel launch:
//   1. Optional in-place residual add (matching `laoyao_ops.fused_add_rmsnorm`):
//        h = bf16(x + residual), residual = h  (native `add.rn.bf16x2`)
//   2. FP32 RMSNorm (single-cast FP32):
//        inv_rms = rsqrt(mean(float(h)^2) + eps)
//        y_f32   = (float(h) * inv_rms) * float(weight)
//   3. Optional BF16 normed output write (`out_bf16 = bf16(y_f32)`).
//   4. OCP MXFP8 quantization (`group_size=32`, E4M3FN data + exact UE8M0 RCEIL scales):
//        - `swizzled=true`:  Blackwell `tcgen05` `SWIZZLE_32_4_4` 128x4 layout with ALL
//          row and column padding bytes zeroed in-kernel (zero memset launch).
//        - `swizzled=false`: contiguous `[M, K // 32]` uint8 layout.
//
// Pure geometric SM100/SM103 wave-aware dispatch (zero shape whitelists):
//   - 32B-aligned `K <= 512`: zero-SMEM, zero-barrier 1-warp-per-row `v8` (1 row/CTA Decode,
//     4 rows/CTA Prefill).
//   - 32B-aligned `512 < K <= 3584`:
//       * Decode / Prefill (`M <= 64*SM`, or with residual / BF16 output): single-pass
//         `fused_hw` block `v8` (`WARPS in {4, 7}`) fusing `h^2` accumulation + `hw = h * w`
//         + group `absmax` in a single unpack before the CTA barrier, then single-multiply
//         `hw * (inv_rms * inv_scale)` quantization!
//       * Very-Large Prefill (`M > 64*SM`, no residual, no BF16): zero-barrier, zero-SMEM
//         1-warp-per-row multi-chunk `v8` (`4 rows/CTA`, `CHUNKS in {4, 7}`).
//   - 32B-aligned `3584 < K <= 8192`:
//       * Single-wave Decode (`M <= SM`): `CHUNKS=1` `fused_hw` block `v8` (`WARPS in {8, 14, 16}`)
//         for minimal critical-path latency.
//       * Multi-wave / Prefill (`M > SM`): `CHUNKS=2` `fused_hw` block `v8` (`WARPS in {4, 7, 8}`)
//         halving CTA reduction & barrier overhead to saturate B300 HBM3e.
//   - 32B-aligned `8192 < K <= 16384`: single-pass compact-BF16 register-resident `v8` (`16w x 2c`).
//   - 16B-only aligned `K <= 16384`: single-pass register-resident 128-bit `v4` (`16w x {1,2,4}c`).
//   - Arbitrary `K > 16384`: universal 2-pass `v8` (32B-aligned) / `v4` (16B-aligned).
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI env stream lookup,
// Blackwell PDL, CUDA Graph safe, zero register spills (`STACK:0 LOCAL:0`).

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

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_RNMX8_USE_PDL
#define LAOYAO_RNMX8_USE_PDL 1
#endif

namespace {

constexpr uint32_t kMaxCachedDevices = 64u;
std::atomic<int> g_sm_count_cache[kMaxCachedDevices];

int get_sm_count_cached(int dev_id) {
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    int cached = g_sm_count_cache[dev_id].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sm_count = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id);
  TVM_FFI_ICHECK(err == cudaSuccess && sm_count > 0)
      << "cudaDeviceGetAttribute(MultiProcessorCount) failed: " << cudaGetErrorString(err);
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    g_sm_count_cache[dev_id].store(sm_count, std::memory_order_relaxed);
  }
  return sm_count;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline int div_ceil(int a, int b) {
  return static_cast<int>((static_cast<int64_t>(a) + b - 1) / b);
}

__host__ __device__ __forceinline__ int64_t div_ceil_i64(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Vector Memory, BF16x2, FP32x2 & OCP MXFP8 Inline PTX Primitives
// ---------------------------------------------------------------------------

struct alignas(32) u32x8 {
  uint32_t v[8];
};

struct alignas(16) u32x4 {
  uint32_t v[4];
};

__device__ __forceinline__ u32x8 ld_v8(const void* ptr) {
  u32x8 r;
  asm volatile("ld.global.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x8 ld_v8_nc(const void* ptr) {
  u32x8 r;
  asm volatile("ld.global.nc.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_v8(void* ptr, const u32x8& r) {
  asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
                 "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
               : "memory");
}

__device__ __forceinline__ u32x4 ld_v4(const void* ptr) {
  u32x4 r;
  asm volatile("ld.global.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x4 ld_v4_nc(const void* ptr) {
  u32x4 r;
  asm volatile("ld.global.nc.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_v4(void* ptr, const u32x4& r) {
  asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3])
               : "memory");
}

__device__ __forceinline__ void st_u32(void* ptr, uint32_t val) {
  asm volatile("st.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_u8(void* ptr, uint32_t val) {
  asm volatile("st.global.u8 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void sq_accum_bf16x2(uint32_t word, float& a0, float& a1) {
  asm("{ .reg .b32 lo, hi; .reg .b64 x2, c2, d2; "
      "shl.b32 lo, %2, 16; and.b32 hi, %2, 0xffff0000; "
      "mov.b64 x2, {lo, hi}; mov.b64 c2, {%3, %4}; "
      "fma.rn.f32x2 d2, x2, x2, c2; mov.b64 {%0, %1}, d2; }"
      : "=f"(a0), "=f"(a1)
      : "r"(word), "f"(a0), "f"(a1));
}

// Single-unpack fused x^2 accumulate + hw = float(x) * float(w).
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

__device__ __forceinline__ void unpack_norm_mul_f32x2(
    uint32_t xw, uint32_t ww, float inv_rms, float& y0, float& y1) {
  asm("{ .reg .b32 xlo, xhi, wlo, whi; .reg .b64 x2, w2, s2, y2; "
      "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
      "shl.b32 wlo, %3, 16; and.b32 whi, %3, 0xffff0000; "
      "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi}; mov.b64 s2, {%4, %4}; "
      "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
      "mov.b64 {%0, %1}, y2; }"
      : "=f"(y0), "=f"(y1)
      : "r"(xw), "r"(ww), "f"(inv_rms));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float y0, float y1) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(y0), "f"(y1));
  return out;
}

__device__ __forceinline__ float compute_inv_rms(float total, float eps, float inv_k) {
  float out;
  asm("{ .reg .f32 m; fma.rn.f32 m, %1, %3, %2; rsqrt.approx.f32 %0, m; }"
      : "=f"(out)
      : "f"(total), "f"(eps), "f"(inv_k));
  return out;
}

__device__ __forceinline__ float max_f32(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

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

// Exact bit-level OCP MXFP8 UE8M0 RCEIL scale matching `laoyao_ops.mxfp8_quant` bit-for-bit.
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

// Non-FTZ 2-wide FP32 scale + E4M3FN satfinite conversion + 64-bit store (8 x fp8).
__device__ __forceinline__ void quant_store_e4m3x8(
    void* ptr, const float (&y)[8], float inv_scale) {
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
        "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]),
        "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]),
        "f"(inv_scale)
      : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

template <int N>
__device__ __forceinline__ float sum_smem_warps(const float* s) {
  if constexpr (N == 1) {
    return s[0];
  } else if constexpr (N == 2) {
    return s[0] + s[1];
  } else if constexpr (N == 4) {
    return (s[0] + s[1]) + (s[2] + s[3]);
  } else if constexpr (N == 7) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + s[6]);
  } else if constexpr (N == 8) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  } else if constexpr (N == 14) {
    float lo = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    float hi = ((s[8] + s[9]) + (s[10] + s[11])) + (s[12] + s[13]);
    return lo + hi;
  } else {
    static_assert(N == 16, "Unsupported warp reduction fan-in");
    float lo = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    float hi = ((s[8] + s[9]) + (s[10] + s[11])) + ((s[12] + s[13]) + (s[14] + s[15]));
    return lo + hi;
  }
}

__device__ __forceinline__ void pdl_wait() {
#if LAOYAO_RNMX8_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if LAOYAO_RNMX8_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Shared MXFP8 Scale Store & Coalesced SWIZZLE_32_4_4 Padding-Row Zeroing
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_scale_v8_hoisted(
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
  if (swizzled) {
    // Warp-packed 32-bit SWIZZLE_32_4_4 store: 4 consecutive groups sit in 4 contiguous bytes.
    // OOB groups (g >= G) hold sf == 0, automatically zeroing swizzle column padding!
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 2);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 7) == 0 && g < G) {
      st_u32(out_scale + ((tile_row + int64_t(g >> 2)) << 9) + in_tile, packed4);
    }
  } else if (pack_scale4) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 2);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 7) == 0 && g < G) {
      st_u32(out_scale + lin_row_off + int64_t(g), packed4);
    }
  } else {
    if ((lane & 1) == 0 && g < G) {
      st_u8(out_scale + lin_row_off + int64_t(g), sf);
    }
  }
}

__device__ __forceinline__ void store_scale_v4(
    uint32_t sf,
    int row,
    int g,
    int G,
    int n_col_blocks,
    bool swizzled,
    bool pack_scale4,
    char* out_scale,
    int lane) {
  if (swizzled) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 4);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 8);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 15) == 0 && g < G) {
      const int64_t tile_idx = int64_t(row >> 7) * int64_t(n_col_blocks) + int64_t(g >> 2);
      const int64_t in_tile = int64_t(((row & 31) << 4) + (((row >> 5) & 3) << 2));
      st_u32(out_scale + (tile_idx << 9) + in_tile, packed4);
    }
  } else if (pack_scale4) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 4);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 8);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if ((lane & 15) == 0 && g < G) {
      st_u32(out_scale + int64_t(row) * int64_t(G) + int64_t(g), packed4);
    }
  } else {
    if ((lane & 3) == 0 && g < G) {
      st_u8(out_scale + int64_t(row) * int64_t(G) + int64_t(g), sf);
    }
  }
}

// Coalesced, division-free zeroing of SWIZZLE_32_4_4 padding rows r in [M, ceil(M/128)*128).
__device__ __forceinline__ void zero_swizzled_pad_rows(
    char* out_scale,
    int M,
    int n_col_blocks,
    int64_t pad_tid) {
  pdl_wait();
  const int m_rem = M & 127;
  const int rb_last = M >> 7;
  char* band_base = out_scale + (int64_t(rb_last) * int64_t(n_col_blocks)) * 512;
  if (m_rem >= 96) {
    const int64_t total_items = int64_t(n_col_blocks) * 32;
    if (pad_tid < total_items) {
      const int64_t gb = pad_tid >> 5;
      const int line = static_cast<int>(pad_tid & 31);
      if (96 + line >= m_rem) {
        const int64_t w = (line << 2) | 3;
        st_u32(band_base + (gb << 9) + (w << 2), 0u);
      }
    }
  } else {
    const int64_t total_items = int64_t(n_col_blocks) * 128;
    if (pad_tid < total_items) {
      const int64_t gb = pad_tid >> 7;
      const int w = static_cast<int>(pad_tid & 127);
      const int r_local = ((w & 3) << 5) | (w >> 2);
      if (r_local >= m_rem) {
        st_u32(band_base + (gb << 9) + (int64_t(w) << 2), 0u);
      }
    }
  }
  pdl_launch_dependents();
}

inline int compute_pad_ctas(int M, int n_col_blocks, bool swizzled, int block_threads) {
  if (!swizzled) return 0;
  const int m_rem = M & 127;
  if (m_rem == 0) return 0;
  const int64_t items = (m_rem >= 96) ? (int64_t(n_col_blocks) * 32) : (int64_t(n_col_blocks) * 128);
  return static_cast<int>(div_ceil_i64(items, int64_t(block_threads)));
}

// Epilogue from pre-multiplied `hw = float(h) * float(w)` and pre-reduced `hw_amax`!
// IEEE-exact for all values (normal fast path uses single multiply `hw * (inv_rms * inv_scale)`,
// non-normal/zero/NaN/Inf comb falls back to exact 2-step `(hw * inv_rms) * inv_scale`).
template <bool HAS_BF16>
__device__ __forceinline__ void quantize_hw_and_store_v8(
    const float (&hw)[16],
    float hw_amax,
    float inv_rms,
    bool ib,
    int g,
    int G,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_q_row,
    char* out_scale,
    char* out_bf16_row,
    int64_t col_elem,
    int lane) {
  const float amax = hw_amax * inv_rms;
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  if (!ib) sf = 0u;
  if (ib) {
    if constexpr (HAS_BF16) {
      float y[16];
      u32x8 rOut;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mul_f32x2_scalar(hw[2 * i], hw[2 * i + 1], inv_rms, y[2 * i], y[2 * i + 1]);
        rOut.v[i] = pack_bf16x2(y[2 * i], y[2 * i + 1]);
      }
      st_v8(out_bf16_row + col_elem * 2, rOut);
      quant_store_e4m3x16(out_q_row + col_elem, y, inv_scale);
    } else {
      const float comb = inv_rms * inv_scale;
      const uint32_t comb_exp = (__float_as_uint(comb) >> 23) & 0xffu;
      if (__builtin_expect((comb_exp - 1u) < 254u, 1)) {
        quant_store_e4m3x16(out_q_row + col_elem, hw, comb);
      } else {
        float y[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          mul_f32x2_scalar(hw[2 * i], hw[2 * i + 1], inv_rms, y[2 * i], y[2 * i + 1]);
        }
        quant_store_e4m3x16(out_q_row + col_elem, y, inv_scale);
      }
    }
  }
  store_scale_v8_hoisted(
      sf, g, G, tile_row, in_tile, lin_row_off, swizzled, pack_scale4, out_scale, lane);
}

// Epilogue from packed bf16x2 `rH` and `rW` (used by compact multi-chunk & 2-pass kernels).
template <bool HAS_BF16>
__device__ __forceinline__ void quantize_packed_and_store_v8(
    const u32x8& rH,
    const u32x8& rW,
    float inv_rms,
    bool ib,
    int g,
    int G,
    int64_t tile_row,
    int64_t in_tile,
    int64_t lin_row_off,
    bool swizzled,
    bool pack_scale4,
    char* out_q_row,
    char* out_scale,
    char* out_bf16_row,
    int64_t col_elem,
    int lane) {
  float y[16];
  float local_max = 0.0f;
  if (ib) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      unpack_norm_mul_f32x2(rH.v[i], rW.v[i], inv_rms, y[2 * i], y[2 * i + 1]);
    }
    if constexpr (HAS_BF16) {
      u32x8 rOut;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        rOut.v[i] = pack_bf16x2(y[2 * i], y[2 * i + 1]);
      }
      st_v8(out_bf16_row + col_elem * 2, rOut);
    }
    const float m0 = absmax8_f32(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    const float m1 = absmax8_f32(y[8], y[9], y[10], y[11], y[12], y[13], y[14], y[15]);
    local_max = max_f32(m0, m1);
  }
  const float amax = max_f32(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  if (!ib) sf = 0u;
  if (ib) {
    quant_store_e4m3x16(out_q_row + col_elem, y, inv_scale);
  }
  store_scale_v8_hoisted(
      sf, g, G, tile_row, in_tile, lin_row_off, swizzled, pack_scale4, out_scale, lane);
}

__device__ __forceinline__ void quantize_and_store_v4_dyn(
    const u32x4& rH,
    const u32x4& rW,
    float inv_rms,
    bool ib,
    bool has_bf16,
    int row,
    int g,
    int G,
    int n_col_blocks,
    bool swizzled,
    bool pack_scale4,
    char* out_q_row,
    char* out_scale,
    char* out_bf16_row,
    int64_t col_elem,
    int lane) {
  float y[8];
  float local_max = 0.0f;
  if (ib) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unpack_norm_mul_f32x2(rH.v[i], rW.v[i], inv_rms, y[2 * i], y[2 * i + 1]);
    }
    if (has_bf16) {
      u32x4 rOut;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        rOut.v[i] = pack_bf16x2(y[2 * i], y[2 * i + 1]);
      }
      st_v4(out_bf16_row + col_elem * 2, rOut);
    }
    local_max = absmax8_f32(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
  }
  float amax = max_f32(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
  amax = max_f32(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);
  if (!ib) sf = 0u;
  if (ib) {
    quant_store_e4m3x8(out_q_row + col_elem, y, inv_scale);
  }
  store_scale_v4(sf, row, g, G, n_col_blocks, swizzled, pack_scale4, out_scale, lane);
}

// ---------------------------------------------------------------------------
// Kernel 1: Zero-Barrier 1-Warp-Per-Row Multi-Chunk Single-Pass v8
//   - CHUNKS=1 (K <= 512):  ROWS_PER_CTA=1 (Decode) or 4 (Prefill), fused_hw!
//   - CHUNKS=4 (K <= 2048): ROWS_PER_CTA=4 (Large Prefill), compact rH[4], 0 barriers!
//   - CHUNKS=7 (K <= 3584): ROWS_PER_CTA=4 (Large Prefill), compact rH[7], 0 barriers!
// ---------------------------------------------------------------------------

template <int ROWS_PER_CTA, int CHUNKS, bool HAS_RESIDUAL, bool HAS_BF16>
__global__ void rmsnorm_mxfp8_1w_v8_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int row_ctas,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool swizzled,
    bool pack_scale4) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (bx >= row_ctas) {
    const int64_t pad_tid = int64_t(bx - row_ctas) * int64_t(ROWS_PER_CTA * 32) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int col0 = lane * 16;

  // For CHUNKS==1 preload weight before PDL wait; for CHUNKS>1 load weight from L1 in epilogue.
  u32x8 rW0{};
  if constexpr (CHUNKS == 1) {
    if (col0 < K) rW0 = ld_v8_nc(w_ptr + int64_t(col0) * 2);
  }

  pdl_wait();

  const int row = bx * ROWS_PER_CTA + wid;
  if (row < M) {
    const char* x_row = x_ptr + int64_t(row) * sx_bytes;
    char* res_row = HAS_RESIDUAL ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;
    char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
    char* out_bf16_row = HAS_BF16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
    const int64_t tile_row = int64_t(row >> 7) * int64_t(n_col_blocks);
    const int64_t in_tile = int64_t(((row & 31) << 4) + (((row >> 5) & 3) << 2));
    const int64_t lin_row_off = int64_t(row) * int64_t(G);

    if constexpr (CHUNKS == 1) {
      const bool ib = (col0 < K);
      const int64_t cb = int64_t(col0) * 2;
      float hw[16];
      float a0 = 0.0f, a1 = 0.0f;
      float lm = 0.0f;
      if (ib) {
        u32x8 rH = ld_v8(x_row + cb);
        if constexpr (HAS_RESIDUAL) {
          u32x8 rR = ld_v8(res_row + cb);
#pragma unroll
          for (int i = 0; i < 8; ++i) rH.v[i] = add_bf16x2(rH.v[i], rR.v[i]);
          st_v8(res_row + cb, rH);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sq_accum_and_mul_w_bf16x2(rH.v[i], rW0.v[i], a0, a1, hw[2 * i], hw[2 * i + 1]);
        }
        const float m0 = absmax8_f32(hw[0], hw[1], hw[2], hw[3], hw[4], hw[5], hw[6], hw[7]);
        const float m1 = absmax8_f32(hw[8], hw[9], hw[10], hw[11], hw[12], hw[13], hw[14], hw[15]);
        lm = max_f32(m0, m1);
      }
      const float hw_amax = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
      const float inv_rms = compute_inv_rms(warp_sum(a0 + a1), eps, inv_k);
      quantize_hw_and_store_v8<HAS_BF16>(
          hw, hw_amax, inv_rms, ib, lane >> 1, G, tile_row, in_tile, lin_row_off,
          swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, int64_t(col0), lane);
    } else {
      static_assert(!HAS_RESIDUAL && !HAS_BF16, "CHUNKS > 1 is specialized for !residual && !bf16");
      u32x8 rH[CHUNKS];
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        const int col = col0 + c * 512;
        if (col < K) rH[c] = ld_v8(x_row + int64_t(col) * 2);
      }
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        const int col = col0 + c * 512;
        if (col < K) {
#pragma unroll
          for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rH[c].v[i], a0, a1);
        }
      }
      const float inv_rms = compute_inv_rms(warp_sum(a0 + a1), eps, inv_k);
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        const int col = col0 + c * 512;
        const bool ib = (col < K);
        u32x8 rW{};
        if (ib) rW = ld_v8_nc(w_ptr + int64_t(col) * 2);
        quantize_packed_and_store_v8<false>(
            rH[c], rW, inv_rms, ib, (lane >> 1) + c * 16, G, tile_row, in_tile, lin_row_off,
            swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, int64_t(col), lane);
      }
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2a: Fused-HW Single-Pass Register-Resident Block v8 (512 < K <= 8192)
// Single unpack before CTA barrier computes BOTH x^2 and hw = x * w + group absmax,
// cutting epilogue compute in half and keeping zero register spills (`STACK:0 LOCAL:0`)!
//   (WARPS, CHUNKS) in {(4,1), (7,1), (8,1), (4,2), (7,2), (8,2), (14,1), (16,1)}.
// ---------------------------------------------------------------------------

template <int WARPS, int CHUNKS, bool HAS_RESIDUAL, bool HAS_BF16>
__global__ void rmsnorm_mxfp8_fused_hw_v8_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool swizzled,
    bool pack_scale4) {
  constexpr int kBlockThreads = WARPS * 32;
  constexpr int kChunkElems = kBlockThreads * 16;
  constexpr int kChunkGroups = WARPS * 16;

  __shared__ float s_warp[WARPS];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (row >= M) {
    const int64_t pad_tid = int64_t(row - M) * int64_t(kBlockThreads) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int col0 = tid * 16;

  // Phase 0: Preload read-only weight(s) before PDL wait.
  u32x8 rW[CHUNKS];
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int col = col0 + c * kChunkElems;
    if (col < K) {
      rW[c] = ld_v8_nc(w_ptr + int64_t(col) * 2);
    }
  }

  pdl_wait();

  // Phase 1: Issue ALL global loads upfront for peak MLP, compute fused residual add +
  //          sum_sq + hw = h * w + pre-barrier group absmax (single unpack of x and w!).
  const char* x_row = x_ptr + int64_t(row) * sx_bytes;
  char* res_row = HAS_RESIDUAL ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;

  u32x8 rH[CHUNKS];
  if constexpr (HAS_RESIDUAL) {
    u32x8 rR[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = col0 + c * kChunkElems;
      if (col < K) {
        const int64_t cb = int64_t(col) * 2;
        rH[c] = ld_v8(x_row + cb);
        rR[c] = ld_v8(res_row + cb);
      }
    }
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = col0 + c * kChunkElems;
      if (col < K) {
#pragma unroll
        for (int i = 0; i < 8; ++i) rH[c].v[i] = add_bf16x2(rH[c].v[i], rR[c].v[i]);
        st_v8(res_row + int64_t(col) * 2, rH[c]);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int col = col0 + c * kChunkElems;
      if (col < K) {
        rH[c] = ld_v8(x_row + int64_t(col) * 2);
      }
    }
  }

  float a0 = 0.0f, a1 = 0.0f;
  float hw[CHUNKS][16];
  float hw_amax[CHUNKS];
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int col = col0 + c * kChunkElems;
    float lm = 0.0f;
    if (col < K) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq_accum_and_mul_w_bf16x2(
            rH[c].v[i], rW[c].v[i], a0, a1, hw[c][2 * i], hw[c][2 * i + 1]);
      }
      const float m0 = absmax8_f32(
          hw[c][0], hw[c][1], hw[c][2], hw[c][3], hw[c][4], hw[c][5], hw[c][6], hw[c][7]);
      const float m1 = absmax8_f32(
          hw[c][8], hw[c][9], hw[c][10], hw[c][11], hw[c][12], hw[c][13], hw[c][14], hw[c][15]);
      lm = max_f32(m0, m1);
    }
    hw_amax[c] = max_f32(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
  }

  // Phase 2: Single-barrier block reduction -> inv_rms.
  const float wsum = warp_sum(a0 + a1);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<WARPS>(s_warp), eps, inv_k);

  // Phase 3: Scale + optional BF16 store + MXFP8 quant & warp-packed scale store.
  char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
  char* out_bf16_row = HAS_BF16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
  const int64_t tile_row = int64_t(row >> 7) * int64_t(n_col_blocks);
  const int64_t in_tile = int64_t(((row & 31) << 4) + (((row >> 5) & 3) << 2));
  const int64_t lin_row_off = int64_t(row) * int64_t(G);
  const int g0 = (tid >> 1);

#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int col = col0 + c * kChunkElems;
    const bool ib = (col < K);
    const int g = g0 + c * kChunkGroups;
    quantize_hw_and_store_v8<HAS_BF16>(
        hw[c], hw_amax[c], inv_rms, ib, g, G, tile_row, in_tile, lin_row_off,
        swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, int64_t(col), lane);
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2b: Compact Single-Pass Block v8 for 8192 < K <= 16384 (`16w x 2c`)
// Keeps packed bf16x2 `rH[2]` across the barrier (~52 regs, 0 spills).
// ---------------------------------------------------------------------------

template <bool HAS_RESIDUAL, bool HAS_BF16>
__global__ void rmsnorm_mxfp8_block_16w2c_v8_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool swizzled,
    bool pack_scale4) {
  constexpr int kWarps = 16;
  constexpr int kBlockThreads = kWarps * 32;
  constexpr int kChunkElems = kBlockThreads * 16;
  constexpr int kChunkGroups = kWarps * 16;

  __shared__ float s_warp[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (row >= M) {
    const int64_t pad_tid = int64_t(row - M) * int64_t(kBlockThreads) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int col0 = tid * 16;

  u32x8 rW0{};
  if (col0 < K) rW0 = ld_v8_nc(w_ptr + int64_t(col0) * 2);

  pdl_wait();

  const char* x_row = x_ptr + int64_t(row) * sx_bytes;
  char* res_row = HAS_RESIDUAL ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;

  u32x8 rH[2];
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int col = col0 + c * kChunkElems;
    if (col < K) {
      const int64_t cb = int64_t(col) * 2;
      rH[c] = ld_v8(x_row + cb);
      if constexpr (HAS_RESIDUAL) {
        u32x8 rR = ld_v8(res_row + cb);
#pragma unroll
        for (int i = 0; i < 8; ++i) rH[c].v[i] = add_bf16x2(rH[c].v[i], rR.v[i]);
        st_v8(res_row + cb, rH[c]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rH[c].v[i], a0, a1);
    }
  }

  const float wsum = warp_sum(a0 + a1);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<kWarps>(s_warp), eps, inv_k);

  char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
  char* out_bf16_row = HAS_BF16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
  const int64_t tile_row = int64_t(row >> 7) * int64_t(n_col_blocks);
  const int64_t in_tile = int64_t(((row & 31) << 4) + (((row >> 5) & 3) << 2));
  const int64_t lin_row_off = int64_t(row) * int64_t(G);
  const int g0 = (tid >> 1);

#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int col = col0 + c * kChunkElems;
    const bool ib = (col < K);
    u32x8 w_cur{};
    if (c == 0) {
      w_cur = rW0;
    } else if (ib) {
      w_cur = ld_v8_nc(w_ptr + int64_t(col) * 2);
    }
    quantize_packed_and_store_v8<HAS_BF16>(
        rH[c], w_cur, inv_rms, ib, g0 + c * kChunkGroups, G, tile_row, in_tile, lin_row_off,
        swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, int64_t(col), lane);
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 3: Single-Pass 128-bit v4 (16B-only aligned inputs, K <= 16384)
// ---------------------------------------------------------------------------

template <int CHUNKS>
__global__ void rmsnorm_mxfp8_single_v4_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4) {
  constexpr int kWarps = 16;
  constexpr int kBlockThreads = kWarps * 32;
  constexpr int kChunkElems = kBlockThreads * 8;
  constexpr int kChunkGroups = kWarps * 8;

  __shared__ float s_warp[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (row >= M) {
    const int64_t pad_tid = int64_t(row - M) * int64_t(kBlockThreads) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int col0 = tid * 8;

  u32x4 rW0{};
  if (col0 < K) rW0 = ld_v4_nc(w_ptr + int64_t(col0) * 2);

  pdl_wait();

  const char* x_row = x_ptr + int64_t(row) * sx_bytes;
  char* res_row = has_residual ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;

  u32x4 rH[CHUNKS];
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int col = col0 + c * kChunkElems;
    if (col < K) {
      const int64_t cb = int64_t(col) * 2;
      u32x4 rX = ld_v4(x_row + cb);
      if (has_residual) {
        u32x4 rR = ld_v4(res_row + cb);
#pragma unroll
        for (int i = 0; i < 4; ++i) rH[c].v[i] = add_bf16x2(rX.v[i], rR.v[i]);
        st_v4(res_row + cb, rH[c]);
      } else {
        rH[c] = rX;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) sq_accum_bf16x2(rH[c].v[i], a0, a1);
    }
  }

  const float wsum = warp_sum(a0 + a1);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<kWarps>(s_warp), eps, inv_k);

  char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
  char* out_bf16_row = has_bf16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
  const int g0 = (tid >> 2);

#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int col = col0 + c * kChunkElems;
    const bool ib = (col < K);
    const int g = g0 + c * kChunkGroups;
    u32x4 w_cur{};
    if (c == 0) {
      w_cur = rW0;
    } else if (ib) {
      w_cur = ld_v4_nc(w_ptr + int64_t(col) * 2);
    }
    quantize_and_store_v4_dyn(
        rH[c], w_cur, inv_rms, ib, has_bf16, row, g, G, n_col_blocks,
        swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, int64_t(col), lane);
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 4: Universal 2-Pass Large-K (K > 16384 up to INT32_MAX, v8 & v4)
// ---------------------------------------------------------------------------

__global__ void rmsnorm_mxfp8_twopass_v8_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4) {
  constexpr int kWarps = 16;
  constexpr int kBlockThreads = kWarps * 32;
  constexpr int64_t kStrideElems = kBlockThreads * 16;
  constexpr int kStrideGroups = kWarps * 16;

  __shared__ float s_warp[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (row >= M) {
    const int64_t pad_tid = int64_t(row - M) * int64_t(kBlockThreads) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  pdl_wait();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int64_t k64 = int64_t(K);
  const char* x_row = x_ptr + int64_t(row) * sx_bytes;
  char* res_row = has_residual ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;

  float a0 = 0.0f, a1 = 0.0f;
  for (int64_t col = int64_t(tid) * 16; col < k64; col += kStrideElems) {
    const int64_t cb = col * 2;
    u32x8 rH = ld_v8(x_row + cb);
    if (has_residual) {
      u32x8 rR = ld_v8(res_row + cb);
#pragma unroll
      for (int i = 0; i < 8; ++i) rH.v[i] = add_bf16x2(rH.v[i], rR.v[i]);
      st_v8(res_row + cb, rH);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rH.v[i], a0, a1);
  }

  const float wsum = warp_sum(a0 + a1);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<kWarps>(s_warp), eps, inv_k);

  const char* h_row = has_residual ? res_row : x_row;
  char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
  char* out_bf16_row = has_bf16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
  const int64_t tile_row = int64_t(row >> 7) * int64_t(n_col_blocks);
  const int64_t in_tile = int64_t(((row & 31) << 4) + (((row >> 5) & 3) << 2));
  const int64_t lin_row_off = int64_t(row) * int64_t(G);
  const int64_t num_iters = div_ceil_i64(k64, kStrideElems);

  for (int64_t it = 0; it < num_iters; ++it) {
    const int64_t col = it * kStrideElems + int64_t(tid) * 16;
    const bool ib = (col < k64);
    const int g = static_cast<int>(it) * kStrideGroups + (tid >> 1);
    u32x8 rH{}, rW{};
    if (ib) {
      const int64_t cb = col * 2;
      rH = ld_v8(h_row + cb);
      rW = ld_v8_nc(w_ptr + cb);
    }
    if (has_bf16) {
      quantize_packed_and_store_v8<true>(
          rH, rW, inv_rms, ib, g, G, tile_row, in_tile, lin_row_off,
          swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, col, lane);
    } else {
      quantize_packed_and_store_v8<false>(
          rH, rW, inv_rms, ib, g, G, tile_row, in_tile, lin_row_off,
          swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, col, lane);
    }
  }

  pdl_launch_dependents();
}

__global__ void rmsnorm_mxfp8_twopass_v4_kernel(
    const char* __restrict__ x_ptr,
    const char* __restrict__ w_ptr,
    char* __restrict__ res_ptr,
    char* __restrict__ out_q_ptr,
    char* __restrict__ out_scale_ptr,
    char* __restrict__ out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4) {
  constexpr int kWarps = 16;
  constexpr int kBlockThreads = kWarps * 32;
  constexpr int64_t kStrideElems = kBlockThreads * 8;
  constexpr int kStrideGroups = kWarps * 8;

  __shared__ float s_warp[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (row >= M) {
    const int64_t pad_tid = int64_t(row - M) * int64_t(kBlockThreads) + int64_t(tid);
    zero_swizzled_pad_rows(out_scale_ptr, M, n_col_blocks, pad_tid);
    return;
  }

  pdl_wait();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int64_t k64 = int64_t(K);
  const char* x_row = x_ptr + int64_t(row) * sx_bytes;
  char* res_row = has_residual ? (res_ptr + int64_t(row) * sr_bytes) : nullptr;

  float a0 = 0.0f, a1 = 0.0f;
  for (int64_t col = int64_t(tid) * 8; col < k64; col += kStrideElems) {
    const int64_t cb = col * 2;
    u32x4 rH = ld_v4(x_row + cb);
    if (has_residual) {
      u32x4 rR = ld_v4(res_row + cb);
#pragma unroll
      for (int i = 0; i < 4; ++i) rH.v[i] = add_bf16x2(rH.v[i], rR.v[i]);
      st_v4(res_row + cb, rH);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sq_accum_bf16x2(rH.v[i], a0, a1);
  }

  const float wsum = warp_sum(a0 + a1);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<kWarps>(s_warp), eps, inv_k);

  const char* h_row = has_residual ? res_row : x_row;
  char* out_q_row = out_q_ptr + int64_t(row) * sq_bytes;
  char* out_bf16_row = has_bf16 ? (out_bf16_ptr + int64_t(row) * sb_bytes) : nullptr;
  const int64_t num_iters = div_ceil_i64(k64, kStrideElems);

  for (int64_t it = 0; it < num_iters; ++it) {
    const int64_t col = it * kStrideElems + int64_t(tid) * 8;
    const bool ib = (col < k64);
    const int g = static_cast<int>(it) * kStrideGroups + (tid >> 2);
    u32x4 rH{}, rW{};
    if (ib) {
      const int64_t cb = col * 2;
      rH = ld_v4(h_row + cb);
      rW = ld_v4_nc(w_ptr + cb);
    }
    quantize_and_store_v4_dyn(
        rH, rW, inv_rms, ib, has_bf16, row, g, G, n_col_blocks,
        swizzled, pack_scale4, out_q_row, out_scale_ptr, out_bf16_row, col, lane);
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & Geometric Wave-Aware Dispatch
// ---------------------------------------------------------------------------

template <typename KernelFn, typename... Args>
inline void launch_with_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
#if LAOYAO_RNMX8_USE_PDL
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
#endif
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "rmsnorm_mxfp8_quant launch failed: " << cudaGetErrorString(err);
}

template <int ROWS_PER_CTA, int CHUNKS>
void launch_1w_v8(
    const char* x_ptr,
    const char* w_ptr,
    char* res_ptr,
    char* out_q_ptr,
    char* out_scale_ptr,
    char* out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4,
    cudaStream_t stream) {
  constexpr int kBlockThreads = ROWS_PER_CTA * 32;
  const int row_ctas = div_ceil(M, ROWS_PER_CTA);
  const int pad_ctas = compute_pad_ctas(M, n_col_blocks, swizzled, kBlockThreads);
  const dim3 grid(static_cast<unsigned int>(row_ctas + pad_ctas), 1u, 1u);
  const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
  if constexpr (CHUNKS > 1) {
    launch_with_pdl(
        rmsnorm_mxfp8_1w_v8_kernel<ROWS_PER_CTA, CHUNKS, false, false>, grid, block, stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, row_ctas, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, swizzled, pack_scale4);
    return;
  } else {
    const int mode = (has_residual ? 2 : 0) | (has_bf16 ? 1 : 0);
    switch (mode) {
      case 0:
        launch_with_pdl(
            rmsnorm_mxfp8_1w_v8_kernel<ROWS_PER_CTA, CHUNKS, false, false>, grid, block, stream,
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, row_ctas, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, swizzled, pack_scale4);
        return;
      case 1:
        launch_with_pdl(
            rmsnorm_mxfp8_1w_v8_kernel<ROWS_PER_CTA, CHUNKS, false, true>, grid, block, stream,
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, row_ctas, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, swizzled, pack_scale4);
        return;
      case 2:
        launch_with_pdl(
            rmsnorm_mxfp8_1w_v8_kernel<ROWS_PER_CTA, CHUNKS, true, false>, grid, block, stream,
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, row_ctas, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, swizzled, pack_scale4);
        return;
      default:
        launch_with_pdl(
            rmsnorm_mxfp8_1w_v8_kernel<ROWS_PER_CTA, CHUNKS, true, true>, grid, block, stream,
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, row_ctas, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, swizzled, pack_scale4);
        return;
    }
  }
}

template <int WARPS, int CHUNKS>
void launch_fused_hw_v8(
    const char* x_ptr,
    const char* w_ptr,
    char* res_ptr,
    char* out_q_ptr,
    char* out_scale_ptr,
    char* out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4,
    cudaStream_t stream) {
  constexpr int kBlockThreads = WARPS * 32;
  const int pad_ctas = compute_pad_ctas(M, n_col_blocks, swizzled, kBlockThreads);
  const dim3 grid(static_cast<unsigned int>(M + pad_ctas), 1u, 1u);
  const dim3 block(static_cast<unsigned int>(kBlockThreads), 1u, 1u);
  const int mode = (has_residual ? 2 : 0) | (has_bf16 ? 1 : 0);
  switch (mode) {
    case 0:
      launch_with_pdl(
          rmsnorm_mxfp8_fused_hw_v8_kernel<WARPS, CHUNKS, false, false>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    case 1:
      launch_with_pdl(
          rmsnorm_mxfp8_fused_hw_v8_kernel<WARPS, CHUNKS, false, true>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    case 2:
      launch_with_pdl(
          rmsnorm_mxfp8_fused_hw_v8_kernel<WARPS, CHUNKS, true, false>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    default:
      launch_with_pdl(
          rmsnorm_mxfp8_fused_hw_v8_kernel<WARPS, CHUNKS, true, true>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
  }
}

void launch_block_16w2c_v8(
    const char* x_ptr,
    const char* w_ptr,
    char* res_ptr,
    char* out_q_ptr,
    char* out_scale_ptr,
    char* out_bf16_ptr,
    int M,
    int K,
    int G,
    int n_col_blocks,
    int64_t sx_bytes,
    int64_t sr_bytes,
    int64_t sq_bytes,
    int64_t sb_bytes,
    float eps,
    float inv_k,
    bool has_residual,
    bool has_bf16,
    bool swizzled,
    bool pack_scale4,
    cudaStream_t stream) {
  const int pad_ctas = compute_pad_ctas(M, n_col_blocks, swizzled, 512);
  const dim3 grid(static_cast<unsigned int>(M + pad_ctas), 1u, 1u);
  const dim3 block(512u, 1u, 1u);
  const int mode = (has_residual ? 2 : 0) | (has_bf16 ? 1 : 0);
  switch (mode) {
    case 0:
      launch_with_pdl(
          rmsnorm_mxfp8_block_16w2c_v8_kernel<false, false>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    case 1:
      launch_with_pdl(
          rmsnorm_mxfp8_block_16w2c_v8_kernel<false, true>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    case 2:
      launch_with_pdl(
          rmsnorm_mxfp8_block_16w2c_v8_kernel<true, false>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
    default:
      launch_with_pdl(
          rmsnorm_mxfp8_block_16w2c_v8_kernel<true, true>, grid, block, stream,
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, swizzled, pack_scale4);
      return;
  }
}

void RunRmsNormMxfp8Quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_scale,
    tvm::ffi::TensorView out_bf16,
    double eps_f64,
    int has_residual_i,
    int has_bf16_i,
    int swizzled_i) {
  const bool has_residual = (has_residual_i != 0);
  const bool has_bf16 = (has_bf16_i != 0);
  const bool swizzled = (swizzled_i != 0);

  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(weight.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(weight.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_q.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(x) && is_bf16(weight) && is_u8(out_q) && is_u8(out_scale));
  if (has_residual) {
    TVM_FFI_ICHECK_EQ(residual.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(residual.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(residual));
  }
  if (has_bf16) {
    TVM_FFI_ICHECK_EQ(out_bf16.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(out_bf16.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(out_bf16));
  }

  const int64_t M64 = x.size(0);
  const int64_t K64 = x.size(1);
  if (M64 <= 0 || K64 <= 0) return;

  const int M = static_cast<int>(M64);
  const int K = static_cast<int>(K64);
  const int G = K / 32;
  const int n_col_blocks = div_ceil(G, 4);
  const float eps = static_cast<float>(eps_f64);
  const float inv_k = static_cast<float>(1.0 / static_cast<double>(K));

  const auto* x_ptr = static_cast<const char*>(x.data_ptr());
  const auto* w_ptr = static_cast<const char*>(weight.data_ptr());
  char* res_ptr = has_residual ? static_cast<char*>(residual.data_ptr()) : nullptr;
  auto* out_q_ptr = static_cast<char*>(out_q.data_ptr());
  auto* out_scale_ptr = static_cast<char*>(out_scale.data_ptr());
  char* out_bf16_ptr = has_bf16 ? static_cast<char*>(out_bf16.data_ptr()) : nullptr;

  const int64_t sx_bytes = x.stride(0) * 2;
  const int64_t sr_bytes = has_residual ? (residual.stride(0) * 2) : 0;
  const int64_t sq_bytes = int64_t(K);
  const int64_t sb_bytes = has_bf16 ? (out_bf16.stride(0) * 2) : 0;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_sm_count_cached(dev_id);

  const bool pack_scale4 =
      ((G & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_scale_ptr) & 3u) == 0u);

  const bool align_32b =
      ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u) &&
      (!has_residual || ((reinterpret_cast<uintptr_t>(res_ptr) & 31u) == 0u)) &&
      (!has_bf16 || ((reinterpret_cast<uintptr_t>(out_bf16_ptr) & 31u) == 0u)) &&
      (M <= 1 ||
       (((sx_bytes & 31) == 0) &&
        (!has_residual || ((sr_bytes & 31) == 0)) &&
        (!has_bf16 || ((sb_bytes & 31) == 0))));

  if (align_32b) {
    const int w8 = div_ceil(K, 512);
    if (w8 <= 1) {
      if (M <= sm_count * 2) {
        launch_1w_v8<1, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_1w_v8<4, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 <= 4) {
      if (M > sm_count * 64 && !has_residual && !has_bf16) {
        launch_1w_v8<4, 4>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_fused_hw_v8<4, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 <= 7) {
      if (M > sm_count * 64 && !has_residual && !has_bf16) {
        // Very-large Prefill zero-barrier 1-warp-per-row (4 rows/CTA, 7 chunks, 0 SMEM, 0 barriers).
        launch_1w_v8<4, 7>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_fused_hw_v8<7, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 == 8) {
      if (M <= sm_count) {
        launch_fused_hw_v8<8, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_fused_hw_v8<4, 2>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 <= 14) {
      // Single-wave Decode (M <= SM): 14w x 1c fused_hw (lowest critical-path latency).
      // Multi-wave / Prefill (M > SM): 7w x 2c fused_hw (halves barrier & reduction work -> peak BW).
      if (M <= sm_count) {
        launch_fused_hw_v8<14, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_fused_hw_v8<7, 2>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 <= 16) {
      if (M <= sm_count) {
        launch_fused_hw_v8<16, 1>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      } else {
        launch_fused_hw_v8<8, 2>(
            x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
            M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
            eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      }
      return;
    }
    if (w8 <= 32) {
      launch_block_16w2c_v8(
          x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
          M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
          eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4, stream);
      return;
    }

    // Universal 2-pass 256-bit v8 for arbitrarily large 32B-aligned K > 16384.
    const int pad_ctas = compute_pad_ctas(M, n_col_blocks, swizzled, 512);
    launch_with_pdl(
        rmsnorm_mxfp8_twopass_v8_kernel,
        dim3(static_cast<unsigned int>(M + pad_ctas), 1u, 1u),
        dim3(512u, 1u, 1u),
        stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4);
    return;
  }

  // 16B-only aligned path: single-pass v4 up to K <= 16384, 2-pass v4 for K > 16384.
  const int pad_ctas = compute_pad_ctas(M, n_col_blocks, swizzled, 512);
  const dim3 grid(static_cast<unsigned int>(M + pad_ctas), 1u, 1u);
  const dim3 block(512u, 1u, 1u);
  if (K <= 4096) {
    launch_with_pdl(
        rmsnorm_mxfp8_single_v4_kernel<1>, grid, block, stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4);
  } else if (K <= 8192) {
    launch_with_pdl(
        rmsnorm_mxfp8_single_v4_kernel<2>, grid, block, stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4);
  } else if (K <= 16384) {
    launch_with_pdl(
        rmsnorm_mxfp8_single_v4_kernel<4>, grid, block, stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4);
  } else {
    launch_with_pdl(
        rmsnorm_mxfp8_twopass_v4_kernel, grid, block, stream,
        x_ptr, w_ptr, res_ptr, out_q_ptr, out_scale_ptr, out_bf16_ptr,
        M, K, G, n_col_blocks, sx_bytes, sr_bytes, sq_bytes, sb_bytes,
        eps, inv_k, has_residual, has_bf16, swizzled, pack_scale4);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunRmsNormMxfp8Quant);
