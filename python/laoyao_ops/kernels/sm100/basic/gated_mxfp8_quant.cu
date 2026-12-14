// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Gated MXFP8 Quantization Kernels.
//
// Provides two standalone TVM-FFI AOT operators sharing inline OCP MXFP8 UE8M0 RCEIL +
// Blackwell tcgen05/cuBLASLt SWIZZLE_32_4_4 (128x4) device primitives:
//
//   LAOYAO_GATED_MXFP8_OP == 0: `fused_rmsnorm_gated_mxfp8_quant` (KDA o_proj input prep)
//     Per-head RMSNorm over D + sigmoid/silu gate + OCP MXFP8 (group_size=32) quantization
//     writing contiguous 2D float8_e4m3fn [M, H*D] and uint8 scales (SWIZZLE_32_4_4 or linear).
//     - Fast D == 128 path: 0 SMEM, 0 CTA barriers, exact `fma(total, 1/128, eps) + rsqrt`,
//       1-SFU-op `0.5 + 0.5*tanh.approx(0.5*g)` sigmoid, packed `mul.rn.f32x2` non-FTZ quant,
//       16t/head (v4, 32 regs) for Decode & 16B-aligned, 8t/head 2D head-grid (v8 256b load,
//       128b FP8 store, zero FastDivmod, coalesced per-head scale tile writes, 38 regs) for
//       32B-aligned Prefill, and 1 warp-packed 32-bit `st.global.u32` scale store per head.
//     - General dynamic D % 32 == 0 path: 1 CTA/head (256 threads), 2-pass L1/L2 cached v4,
//       arbitrary H >= 1, strided 3D x/gate, BF16/FP32 weight, sigmoid/silu, linear/swizzled.
//
//   LAOYAO_GATED_MXFP8_OP == 1: `mla_output_gate_mxfp8_quant` (DSA o_proj input prep)
//     Fused `y = x_f32 * sigmoid(gate_f32)` + OCP MXFP8 (group_size=32) quantization
//     eliminating the [M, K] BF16 HBM round-trip and separate mxfp8_quant launch.
//     - Wave-aware 256-bit v8 (2t/group, 1 shuffle, 128b FP8 store, 32 regs, 100% occupancy)
//       & 128-bit v4 (4t/group, 2 shuffles, 64b FP8 store) streaming loads (`L2::evict_first`),
//       1-SFU-op sigmoid, packed `mul.rn.f32x2` quant, warp-packed 32-bit scale stores,
//       2D row-strided & 3D [M, H, D] support.
//
// Both operators zero all SWIZZLE_32_4_4 padding bytes in-kernel via zero-divmod 128-bit
// coalesced `st.global.v4.u32` stores (r in [M, padded_m)) and column-tail zeroing
// (g in [G, padded_g)), support M == 0, Blackwell PDL, and 100% CUDA Graph capture/replay.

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

#ifndef LAOYAO_GATED_MXFP8_OP
#error "LAOYAO_GATED_MXFP8_OP must be defined (0=rmsnorm_gated_mxfp8, 1=mla_output_gate_mxfp8)"
#endif

#ifndef LAOYAO_GATED_MXFP8_USE_PDL
#define LAOYAO_GATED_MXFP8_USE_PDL 1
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

inline int32_t div_ceil(int32_t a, int32_t b) {
  return static_cast<int32_t>((static_cast<int64_t>(a) + b - 1) / b);
}

// Exact unsigned 32-bit Granlund-Montgomery divmod for all 1 <= d <= INT32_MAX, 0 <= n <= INT32_MAX.
struct FastDivmod {
  int32_t d;
  uint32_t mul;
  uint32_t sh;

  static FastDivmod create(int32_t divisor) {
    FastDivmod f{};
    if (divisor <= 1) {
      f.d = 1;
      f.mul = 0u;
      f.sh = 0u;
      return f;
    }
    f.d = divisor;
    const uint32_t ud = static_cast<uint32_t>(divisor);
    uint32_t l = 1u;
    while (l < 31u && (1u << l) < ud) ++l;
    const uint64_t diff = (uint64_t(1) << l) - uint64_t(ud);
    f.mul = static_cast<uint32_t>(((diff << 32) / ud) + 1u);
    f.sh = l - 1u;
    return f;
  }

  __device__ __forceinline__ void divmod(int32_t n, int32_t& q, int32_t& r) const {
    if (d == 1) {
      q = n;
      r = 0;
      return;
    }
    const uint32_t un = static_cast<uint32_t>(n);
    const uint32_t t = __umulhi(un, mul);
    const uint32_t uq = (t + ((un - t) >> 1)) >> sh;
    q = static_cast<int32_t>(uq);
    r = n - q * d;
  }
};

// ---------------------------------------------------------------------------
// Shared SM100 / SM103 Vector Memory, PDL, and OCP MXFP8 PTX Primitives
// ---------------------------------------------------------------------------

struct alignas(16) u32x4 {
  uint32_t v[4];
};

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ void pdl_wait() {
#if LAOYAO_GATED_MXFP8_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if LAOYAO_GATED_MXFP8_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ u32x4 ld_v4_cached(const void* ptr) {
  u32x4 r;
  asm volatile("ld.global.nc.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x4 ld_v4_evict(const void* ptr) {
  u32x4 r;
  asm volatile(
      "{ .reg .b64 pol; "
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 "
      "{%0,%1,%2,%3}, [%4], pol; }"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x8 ld_v8_evict(const void* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "{ .reg .b64 pol; "
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.u32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], pol; }"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#else
  const auto* p = static_cast<const char*>(ptr);
  u32x4 lo = ld_v4_evict(p);
  u32x4 hi = ld_v4_evict(p + 16);
  for (int i = 0; i < 4; ++i) {
    r.v[i] = lo.v[i];
    r.v[i + 4] = hi.v[i];
  }
#endif
  return r;
}

__device__ __forceinline__ void st_u8(void* ptr, uint32_t val) {
  asm volatile("st.global.u8 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_u32(void* ptr, uint32_t val) {
  asm volatile("st.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_u32x2(void* ptr, uint32_t v0, uint32_t v1) {
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" : : "l"(ptr), "r"(v0), "r"(v1) : "memory");
}

__device__ __forceinline__ void st_u32x4(
    void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}

__device__ __forceinline__ float max_f32(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float absmax8_f32(const float y[8]) {
  float out;
  asm("{ .reg .f32 a<8>, m<6>; "
      "abs.f32 a0, %1; abs.f32 a1, %2; abs.f32 a2, %3; abs.f32 a3, %4; "
      "abs.f32 a4, %5; abs.f32 a5, %6; abs.f32 a6, %7; abs.f32 a7, %8; "
      "max.f32 m0, a0, a1; max.f32 m1, a2, a3; "
      "max.f32 m2, a4, a5; max.f32 m3, a6, a7; "
      "max.f32 m4, m0, m1; max.f32 m5, m2, m3; "
      "max.f32 %0, m4, m5; }"
      : "=f"(out)
      : "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]),
        "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]));
  return out;
}

template <int kWidth>
__device__ __forceinline__ float warp_reduce_max(float v) {
  static_assert(kWidth == 2 || kWidth == 4 || kWidth == 8 || kWidth == 16 || kWidth == 32);
#pragma unroll
  for (int off = kWidth >> 1; off >= 1; off >>= 1) {
    v = max_f32(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

// Exact bit-level OCP MXFP8 UE8M0 RCEIL scale byte sf in [0, 254] & inv_scale = 2^(127 - sf).
// Matches `laoyao_ops/kernels/sm100/basic/quant.py:_compute_mxfp8_scale` bit-for-bit.
__device__ __forceinline__ void compute_mxfp8_scale(float amax, uint32_t& sf, float& inv_scale) {
  asm("{ .reg .f32 norm; "
      ".reg .u32 bits, exp, mant, bump, s, inv_bits; "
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
      "add.u32 s, exp, bump; "
      "min.u32 s, s, 254; "
      "selp.u32 s, s, 0, p_pos; "
      "setp.eq.u32 p_sf254, s, 254; "
      "sub.u32 inv_bits, 254, s; "
      "shl.b32 inv_bits, inv_bits, 23; "
      "selp.u32 inv_bits, 0x00400000, inv_bits, p_sf254; "
      "mov.u32 %0, s; "
      "mov.b32 %1, inv_bits; }"
      : "=r"(sf), "=f"(inv_scale)
      : "f"(amax));
}

// Non-FTZ packed FP32x2 scaling + native cvt.rn.satfinite.e4m3x2.f32 + 64-bit coalesced store.
__device__ __forceinline__ void scale_quant_store_e4m3x8(
    void* ptr, const float y[8], float inv_scale) {
  asm volatile(
      "{ .reg .b64 y2, s2, q2; .reg .f32 q0, q1; .reg .b16 h<4>; .reg .b32 w0, w1; "
      "mov.b64 s2, {%9, %9}; "
      "mov.b64 y2, {%1, %2}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h0, q1, q0; "
      "mov.b64 y2, {%3, %4}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h1, q1, q0; "
      "mov.b64 y2, {%5, %6}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h2, q1, q0; "
      "mov.b64 y2, {%7, %8}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h3, q1, q0; "
      "mov.b32 w0, {h0, h1}; mov.b32 w1, {h2, h3}; "
      "st.global.v2.b32 [%0], {w0, w1}; }"
      :
      : "l"(ptr),
        "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]),
        "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]),
        "f"(inv_scale)
      : "memory");
}

// Non-FTZ packed FP32x2 scaling + native cvt.rn.satfinite.e4m3x2.f32 + 128-bit coalesced store.
__device__ __forceinline__ void scale_quant_store_e4m3x16(
    void* ptr, const float y[16], float inv_scale) {
  asm volatile(
      "{ .reg .b64 y2, s2, q2; .reg .f32 q0, q1; .reg .b16 h<8>; .reg .b32 w<4>; "
      "mov.b64 s2, {%17, %17}; "
      "mov.b64 y2, {%1,  %2};  mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h0, q1, q0; "
      "mov.b64 y2, {%3,  %4};  mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h1, q1, q0; "
      "mov.b64 y2, {%5,  %6};  mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h2, q1, q0; "
      "mov.b64 y2, {%7,  %8};  mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h3, q1, q0; "
      "mov.b64 y2, {%9,  %10}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h4, q1, q0; "
      "mov.b64 y2, {%11, %12}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h5, q1, q0; "
      "mov.b64 y2, {%13, %14}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h6, q1, q0; "
      "mov.b64 y2, {%15, %16}; mul.rn.f32x2 q2, y2, s2; mov.b64 {q0, q1}, q2; cvt.rn.satfinite.e4m3x2.f32 h7, q1, q0; "
      "mov.b32 w0, {h0, h1}; mov.b32 w1, {h2, h3}; "
      "mov.b32 w2, {h4, h5}; mov.b32 w3, {h6, h7}; "
      "st.global.v4.b32 [%0], {w0, w1, w2, w3}; }"
      :
      : "l"(ptr),
        "f"(y[0]),  "f"(y[1]),  "f"(y[2]),  "f"(y[3]),
        "f"(y[4]),  "f"(y[5]),  "f"(y[6]),  "f"(y[7]),
        "f"(y[8]),  "f"(y[9]),  "f"(y[10]), "f"(y[11]),
        "f"(y[12]), "f"(y[13]), "f"(y[14]), "f"(y[15]),
        "f"(inv_scale)
      : "memory");
}

// Blackwell tcgen05 / cuBLASLt SWIZZLE_32_4_4 byte offset for logical scale (row, g).
__device__ __forceinline__ int64_t swizzle_32_4_4_offset(
    int64_t row, int64_t g, int32_t n_col_blocks) {
  const int64_t tile_idx = (row >> 7) * int64_t(n_col_blocks) + (g >> 2);
  const int64_t in_tile = ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (g & 3);
  return (tile_idx << 9) + in_tile;
}

// Coalesced 128-bit SWIZZLE_32_4_4 row-padding zeroing for 1 column block `gb`, lane `r0 in [0,32)`.
__device__ __forceinline__ void zero_swizzled_pad_gb(
    char* __restrict__ s_base,
    int32_t gb,
    int32_t r0,
    int32_t n_col_blocks,
    int32_t rb_last,
    int32_t m_rem) {
  const int64_t tile_idx = int64_t(rb_last) * int64_t(n_col_blocks) + int64_t(gb);
  char* p = s_base + (tile_idx << 9) + (int64_t(r0) << 4);
  if (r0 >= m_rem) {
    st_u32x4(p, 0u, 0u, 0u, 0u);
  } else if (r0 + 32 >= m_rem) {
    st_u32(p + 4, 0u);
    st_u32x2(p + 8, 0u, 0u);
  } else if (r0 + 64 >= m_rem) {
    st_u32x2(p + 8, 0u, 0u);
  } else if (r0 + 96 >= m_rem) {
    st_u32(p + 12, 0u);
  }
}

__device__ __forceinline__ void zero_swizzled_pad_rows(
    char* __restrict__ s_base,
    int32_t pad_tid,
    int32_t n_col_blocks,
    int32_t rb_last,
    int32_t m_rem) {
  const int32_t gb = pad_tid >> 5;
  if (gb >= n_col_blocks) return;
  zero_swizzled_pad_gb(s_base, gb, pad_tid & 31, n_col_blocks, rb_last, m_rem);
}

template <typename KernelFn, typename... Args>
void launch_with_pdl(
    KernelFn kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
#if LAOYAO_GATED_MXFP8_USE_PDL
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
#endif
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "gated_mxfp8_quant kernel launch failed: " << cudaGetErrorString(err);
}

// ===========================================================================
// OP 0: `fused_rmsnorm_gated_mxfp8_quant` (P0-3b, KDA o_proj input prep)
// ===========================================================================
#if LAOYAO_GATED_MXFP8_OP == 0

struct alignas(16) f32x4 {
  float v[4];
};

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

__device__ __forceinline__ u32x8 ld_v8_cached(const void* ptr) {
  u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.nc.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr));
#else
  const auto* p = static_cast<const char*>(ptr);
  u32x4 lo = ld_v4_cached(p);
  u32x4 hi = ld_v4_cached(p + 16);
  for (int i = 0; i < 4; ++i) {
    r.v[i] = lo.v[i];
    r.v[i + 4] = hi.v[i];
  }
#endif
  return r;
}

__device__ __forceinline__ f32x4 ld_f32x4_nc(const void* ptr) {
  f32x4 r;
  asm volatile("ld.global.nc.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.v[0]), "=f"(r.v[1]), "=f"(r.v[2]), "=f"(r.v[3])
               : "l"(ptr));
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

// Exact bit-identical 1-FMA inv_rms for D == 128 (0f3c000000 = 1/128 = 2^-7).
__device__ __forceinline__ float compute_inv_rms_128(float total, float eps) {
  float out;
  asm("{ .reg .f32 m; fma.rn.f32 m, %1, 0f3c000000, %2; rsqrt.approx.f32 %0, m; }"
      : "=f"(out)
      : "f"(total), "f"(eps));
  return out;
}

__device__ __forceinline__ float compute_inv_rms(float total, float eps, float d_f32) {
  float out;
  asm("{ .reg .f32 m; div.rn.f32 m, %1, %3; add.rn.f32 m, m, %2; rsqrt.approx.f32 %0, m; }"
      : "=f"(out)
      : "f"(total), "f"(eps), "f"(d_f32));
  return out;
}

template <int kWidth>
__device__ __forceinline__ float warp_reduce_sum(float v) {
  static_assert(kWidth == 8 || kWidth == 16 || kWidth == 32);
#pragma unroll
  for (int off = kWidth >> 1; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Packed FP32x2 norm * bf16_weight * act(gate) using 1 native MUFU tanh.approx per element
// (sigmoid(g) = 0.5 + 0.5 * tanh(0.5 * g), matching activation_quant.py).
template <bool kIsSilu>
__device__ __forceinline__ void norm_w_bf16_gate_f32x2(
    uint32_t xw, uint32_t gw, uint32_t ww, float inv_rms, float& y0, float& y1) {
  if constexpr (kIsSilu) {
    asm("{ .reg .b32 xlo, xhi, wlo, whi, glo, ghi; "
        ".reg .f32 h0, h1, t0, t1; "
        ".reg .b64 x2, s2, w2, y2, g2, half2, h2, t2; "
        "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
        "shl.b32 wlo, %4, 16; and.b32 whi, %4, 0xffff0000; "
        "shl.b32 glo, %3, 16; and.b32 ghi, %3, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {%5, %5}; mov.b64 w2, {wlo, whi}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 half2, 0x3f0000003f000000; "
        "mul.rn.f32x2 h2, g2, half2; mov.b64 {h0, h1}, h2; "
        "tanh.approx.f32 t0, h0; tanh.approx.f32 t1, h1; "
        "mov.b64 t2, {t0, t1}; fma.rn.f32x2 t2, t2, half2, half2; "
        "mul.rn.f32x2 t2, g2, t2; mul.rn.f32x2 y2, y2, t2; "
        "mov.b64 {%0, %1}, y2; }"
        : "=f"(y0), "=f"(y1)
        : "r"(xw), "r"(gw), "r"(ww), "f"(inv_rms));
  } else {
    asm("{ .reg .b32 xlo, xhi, wlo, whi, glo, ghi; "
        ".reg .f32 h0, h1, t0, t1; "
        ".reg .b64 x2, s2, w2, y2, g2, half2, h2, t2; "
        "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
        "shl.b32 wlo, %4, 16; and.b32 whi, %4, 0xffff0000; "
        "shl.b32 glo, %3, 16; and.b32 ghi, %3, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {%5, %5}; mov.b64 w2, {wlo, whi}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 half2, 0x3f0000003f000000; "
        "mul.rn.f32x2 h2, g2, half2; mov.b64 {h0, h1}, h2; "
        "tanh.approx.f32 t0, h0; tanh.approx.f32 t1, h1; "
        "mov.b64 t2, {t0, t1}; fma.rn.f32x2 t2, t2, half2, half2; "
        "mul.rn.f32x2 y2, y2, t2; "
        "mov.b64 {%0, %1}, y2; }"
        : "=f"(y0), "=f"(y1)
        : "r"(xw), "r"(gw), "r"(ww), "f"(inv_rms));
  }
}

template <bool kIsSilu>
__device__ __forceinline__ void norm_w_f32_gate_f32x2(
    uint32_t xw, uint32_t gw, float w0, float w1, float inv_rms, float& y0, float& y1) {
  if constexpr (kIsSilu) {
    asm("{ .reg .b32 xlo, xhi, glo, ghi; "
        ".reg .f32 h0, h1, t0, t1; "
        ".reg .b64 x2, s2, w2, y2, g2, half2, h2, t2; "
        "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
        "shl.b32 glo, %3, 16; and.b32 ghi, %3, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {%6, %6}; mov.b64 w2, {%4, %5}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 half2, 0x3f0000003f000000; "
        "mul.rn.f32x2 h2, g2, half2; mov.b64 {h0, h1}, h2; "
        "tanh.approx.f32 t0, h0; tanh.approx.f32 t1, h1; "
        "mov.b64 t2, {t0, t1}; fma.rn.f32x2 t2, t2, half2, half2; "
        "mul.rn.f32x2 t2, g2, t2; mul.rn.f32x2 y2, y2, t2; "
        "mov.b64 {%0, %1}, y2; }"
        : "=f"(y0), "=f"(y1)
        : "r"(xw), "r"(gw), "f"(w0), "f"(w1), "f"(inv_rms));
  } else {
    asm("{ .reg .b32 xlo, xhi, glo, ghi; "
        ".reg .f32 h0, h1, t0, t1; "
        ".reg .b64 x2, s2, w2, y2, g2, half2, h2, t2; "
        "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
        "shl.b32 glo, %3, 16; and.b32 ghi, %3, 0xffff0000; "
        "mov.b64 x2, {xlo, xhi}; mov.b64 s2, {%6, %6}; mov.b64 w2, {%4, %5}; "
        "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
        "mov.b64 g2, {glo, ghi}; mov.b64 half2, 0x3f0000003f000000; "
        "mul.rn.f32x2 h2, g2, half2; mov.b64 {h0, h1}, h2; "
        "tanh.approx.f32 t0, h0; tanh.approx.f32 t1, h1; "
        "mov.b64 t2, {t0, t1}; fma.rn.f32x2 t2, t2, half2, half2; "
        "mul.rn.f32x2 y2, y2, t2; "
        "mov.b64 {%0, %1}, y2; }"
        : "=f"(y0), "=f"(y1)
        : "r"(xw), "r"(gw), "f"(w0), "f"(w1), "f"(inv_rms));
  }
}

template <bool kSwizzled>
__device__ __forceinline__ void store_d128_head_scale4(
    char* __restrict__ s_base,
    uint32_t packed4,
    int32_t tok,
    int32_t head,
    int32_t H,
    int64_t row,
    int32_t s_align4) {
  if constexpr (kSwizzled) {
    const int64_t tile_idx = (int64_t(tok) >> 7) * int64_t(H) + int64_t(head);
    const int64_t in_tile = ((int64_t(tok) & 31) << 4) + (((int64_t(tok) & 127) >> 5) << 2);
    st_u32(s_base + (tile_idx << 9) + in_tile, packed4);
  } else {
    char* sp = s_base + (row << 2);
    if (s_align4) {
      st_u32(sp, packed4);
    } else {
      st_u8(sp + 0, packed4 & 0xffu);
      st_u8(sp + 1, (packed4 >> 8) & 0xffu);
      st_u8(sp + 2, (packed4 >> 16) & 0xffu);
      st_u8(sp + 3, (packed4 >> 24) & 0xffu);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 0A: D == 128 Decode & 16B-aligned Path (16 threads/head, 32 regs, 100% occ)
// ---------------------------------------------------------------------------
template <bool kWeightFp32, bool kIsSilu, bool kSwizzled, int kHeadsPerCta, bool kEvict>
__global__ void rmsnorm_gated_mxfp8_d128_v4_kernel(
    const char* __restrict__ x_base,
    const char* __restrict__ g_base,
    const char* __restrict__ w_base,
    char* __restrict__ q_base,
    char* __restrict__ s_base,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int32_t H,
    int32_t total_heads,
    int32_t quant_ctas,
    int32_t rb_last,
    int32_t m_rem,
    int32_t s_align4,
    FastDivmod fdd_h,
    float eps) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if constexpr (kSwizzled) {
    if (bx >= quant_ctas) {
      pdl_wait();
      pdl_launch_dependents();
      const int32_t pad_tid = (bx - quant_ctas) * (kHeadsPerCta * 16) + tid;
      zero_swizzled_pad_rows(s_base, pad_tid, H, rb_last, m_rem);
      return;
    }
  }

  const int32_t row = bx * kHeadsPerCta + (tid >> 4);
  const int32_t rtid = tid & 15;
  const bool in_bounds = (row < total_heads);

  // PDL optimization: preload static weight before waiting on producer kernel.
  u32x4 rW_bf16{};
  f32x4 rW_f32_lo{};
  f32x4 rW_f32_hi{};
  if constexpr (!kWeightFp32) {
    rW_bf16 = ld_v4_cached(w_base + int64_t(rtid) * 16);
  } else {
    const char* wp = w_base + int64_t(rtid) * 32;
    rW_f32_lo = ld_f32x4_nc(wp);
    rW_f32_hi = ld_f32x4_nc(wp + 16);
  }

  int32_t tok = 0, head = 0;
  fdd_h.divmod(in_bounds ? row : 0, tok, head);

  pdl_wait();

  u32x4 rX{}, rG{};
  float a0 = 0.0f, a1 = 0.0f;
  if (in_bounds) {
    const int64_t col_b = int64_t(rtid) * 16;
    const char* xp = x_base + int64_t(tok) * sx_tok + int64_t(head) * sx_head + col_b;
    const char* gp = g_base + int64_t(tok) * sg_tok + int64_t(head) * sg_head + col_b;
    if constexpr (kEvict) {
      rX = ld_v4_evict(xp);
      rG = ld_v4_evict(gp);
    } else {
      rX = ld_v4_cached(xp);
      rG = ld_v4_cached(gp);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sq_accum_bf16x2(rX.v[i], a0, a1);
    }
  }

  pdl_launch_dependents();

  const float total = warp_reduce_sum<16>(a0 + a1);
  const float inv_rms = compute_inv_rms_128(total, eps);

  float y[8];
  float local_max = 0.0f;
  if (in_bounds) {
    if constexpr (!kWeightFp32) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        norm_w_bf16_gate_f32x2<kIsSilu>(
            rX.v[i], rG.v[i], rW_bf16.v[i], inv_rms, y[2 * i], y[2 * i + 1]);
      }
    } else {
      norm_w_f32_gate_f32x2<kIsSilu>(rX.v[0], rG.v[0], rW_f32_lo.v[0], rW_f32_lo.v[1], inv_rms, y[0], y[1]);
      norm_w_f32_gate_f32x2<kIsSilu>(rX.v[1], rG.v[1], rW_f32_lo.v[2], rW_f32_lo.v[3], inv_rms, y[2], y[3]);
      norm_w_f32_gate_f32x2<kIsSilu>(rX.v[2], rG.v[2], rW_f32_hi.v[0], rW_f32_hi.v[1], inv_rms, y[4], y[5]);
      norm_w_f32_gate_f32x2<kIsSilu>(rX.v[3], rG.v[3], rW_f32_hi.v[2], rW_f32_hi.v[3], inv_rms, y[6], y[7]);
    }
    local_max = absmax8_f32(y);
  }

  const float amax = warp_reduce_max<4>(local_max);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);

  if (in_bounds) {
    char* qp = q_base + (int64_t(row) << 7) + (int64_t(rtid) << 3);
    scale_quant_store_e4m3x8(qp, y, inv_scale);
  }

  const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 4);
  const uint32_t pair = sf | (sf1 << 8);
  const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 8);
  const uint32_t packed4 = pair | (pair_hi << 16);

  if (in_bounds && rtid == 0) {
    store_d128_head_scale4<kSwizzled>(s_base, packed4, tok, head, H, int64_t(row), s_align4);
  }
}

// ---------------------------------------------------------------------------
// Kernel 0B: D == 128 Prefill 256-bit 2D Head-Grid Path (8t/head, 16 toks/CTA = 128t)
// Zero FastDivmod, late L1-hot weight load (~38 regs), 1-shuffle amax, 128b FP8 store,
// coalesced per-head SWIZZLE_32_4_4 tile scale writes (~6.44 TB/s on B300!).
// ---------------------------------------------------------------------------
template <bool kWeightFp32, bool kIsSilu, bool kSwizzled>
__global__ void rmsnorm_gated_mxfp8_d128_v8_2d_kernel(
    const char* __restrict__ x_base,
    const char* __restrict__ g_base,
    const char* __restrict__ w_base,
    char* __restrict__ q_base,
    char* __restrict__ s_base,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int32_t M,
    int32_t H,
    int32_t quant_ctas_x,
    int32_t rb_last,
    int32_t m_rem,
    int32_t s_align4,
    float eps) {
  constexpr int32_t kToksPerCta = 16;  // 16 toks * 8 threads/tok = 128 threads/CTA
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if constexpr (kSwizzled) {
    if (bx >= quant_ctas_x) {
      pdl_wait();
      pdl_launch_dependents();
      if (tid < 32) {
        zero_swizzled_pad_gb(s_base, head, tid, H, rb_last, m_rem);
      }
      return;
    }
  }

  const int32_t tok = bx * kToksPerCta + (tid >> 3);
  const int32_t rtid = tid & 7;
  const bool in_bounds = (tok < M);
  const int64_t row = int64_t(tok) * int64_t(H) + int64_t(head);

  pdl_wait();

  u32x8 rX{}, rG{};
  float a0 = 0.0f, a1 = 0.0f;
  if (in_bounds) {
    const int64_t col_b = int64_t(rtid) * 32;
    const char* xp = x_base + int64_t(tok) * sx_tok + int64_t(head) * sx_head + col_b;
    const char* gp = g_base + int64_t(tok) * sg_tok + int64_t(head) * sg_head + col_b;
    rX = ld_v8_evict(xp);
    rG = ld_v8_evict(gp);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sq_accum_bf16x2(rX.v[i], a0, a1);
    }
  }

  pdl_launch_dependents();

  const float total = warp_reduce_sum<8>(a0 + a1);
  const float inv_rms = compute_inv_rms_128(total, eps);

  // Late L1-hot weight load keeps live registers <= 38 across RMS reduction.
  float y[16];
  float local_max = 0.0f;
  if (in_bounds) {
    if constexpr (!kWeightFp32) {
      const u32x8 rW_bf16 = ld_v8_cached(w_base + int64_t(rtid) * 32);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        norm_w_bf16_gate_f32x2<kIsSilu>(
            rX.v[i], rG.v[i], rW_bf16.v[i], inv_rms, y[2 * i], y[2 * i + 1]);
      }
    } else {
      const char* wp = w_base + int64_t(rtid) * 64;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const f32x4 w4 = ld_f32x4_nc(wp + i * 16);
        norm_w_f32_gate_f32x2<kIsSilu>(
            rX.v[2 * i + 0], rG.v[2 * i + 0], w4.v[0], w4.v[1], inv_rms,
            y[4 * i + 0], y[4 * i + 1]);
        norm_w_f32_gate_f32x2<kIsSilu>(
            rX.v[2 * i + 1], rG.v[2 * i + 1], w4.v[2], w4.v[3], inv_rms,
            y[4 * i + 2], y[4 * i + 3]);
      }
    }
    local_max = max_f32(absmax8_f32(y), absmax8_f32(y + 8));
  }

  const float amax = warp_reduce_max<2>(local_max);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);

  if (in_bounds) {
    char* qp = q_base + (row << 7) + (int64_t(rtid) << 4);
    scale_quant_store_e4m3x16(qp, y, inv_scale);
  }

  const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, 2);
  const uint32_t pair = sf | (sf1 << 8);
  const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
  const uint32_t packed4 = pair | (pair_hi << 16);

  if (in_bounds && rtid == 0) {
    store_d128_head_scale4<kSwizzled>(s_base, packed4, tok, head, H, row, s_align4);
  }
}

// ---------------------------------------------------------------------------
// Kernel 0C: Universal Dynamic-D Path (any D > 0, D % 32 == 0, any H >= 1, any M >= 0)
// ---------------------------------------------------------------------------
template <bool kWeightFp32, bool kIsSilu, bool kSwizzled>
__global__ void rmsnorm_gated_mxfp8_dynamic_kernel(
    const char* __restrict__ x_base,
    const char* __restrict__ g_base,
    const char* __restrict__ w_base,
    char* __restrict__ q_base,
    char* __restrict__ s_base,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int32_t D,
    int32_t G_head,
    int32_t G_total,
    int32_t n_col_blocks,
    int32_t pad_g,
    int32_t quant_ctas,
    int32_t rb_last,
    int32_t m_rem,
    FastDivmod fdd_h,
    float eps) {
  constexpr int32_t kThreads = 256;
  constexpr int32_t kWarps = kThreads / 32;
  constexpr int32_t kGroupsPerIter = kThreads / 4;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if constexpr (kSwizzled) {
    if (bx >= quant_ctas) {
      pdl_wait();
      pdl_launch_dependents();
      const int32_t pad_tid = (bx - quant_ctas) * kThreads + tid;
      zero_swizzled_pad_rows(s_base, pad_tid, n_col_blocks, rb_last, m_rem);
      return;
    }
  }

  __shared__ float s_warp[kWarps];

  int32_t tok = 0, head = 0;
  fdd_h.divmod(bx, tok, head);

  const char* x_row = x_base + int64_t(tok) * sx_tok + int64_t(head) * sx_head;
  const char* g_row = g_base + int64_t(tok) * sg_tok + int64_t(head) * sg_head;
  char* q_row = q_base + int64_t(bx) * int64_t(D);

  pdl_wait();

  float a0 = 0.0f, a1 = 0.0f;
  for (int32_t col = tid * 8; col < D; col += kThreads * 8) {
    u32x4 rX = ld_v4_cached(x_row + int64_t(col) * 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sq_accum_bf16x2(rX.v[i], a0, a1);
    }
  }

  const float wsum = warp_reduce_sum<32>(a0 + a1);
  if ((tid & 31) == 0) {
    s_warp[tid >> 5] = wsum;
  }
  __syncthreads();

  const float total =
      ((s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3])) +
      ((s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]));
  const float inv_rms = compute_inv_rms(total, eps, static_cast<float>(D));

  const int32_t lane_in_group = tid & 3;
  const int32_t group_in_cta = tid >> 2;
  const int32_t head_g_base = head * G_head;

  for (int32_t g_iter = 0; g_iter < G_head; g_iter += kGroupsPerIter) {
    const int32_t g_in_head = g_iter + group_in_cta;
    const bool in_group = (g_in_head < G_head);

    float y[8];
    float local_max = 0.0f;
    if (in_group) {
      const int32_t col = (g_in_head << 5) + (lane_in_group << 3);
      const int64_t col_b = int64_t(col) * 2;
      const u32x4 rX = ld_v4_cached(x_row + col_b);
      const u32x4 rG = ld_v4_evict(g_row + col_b);
      if constexpr (!kWeightFp32) {
        const u32x4 rW = ld_v4_cached(w_base + col_b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          norm_w_bf16_gate_f32x2<kIsSilu>(
              rX.v[i], rG.v[i], rW.v[i], inv_rms, y[2 * i], y[2 * i + 1]);
        }
      } else {
        const char* wp = w_base + int64_t(col) * 4;
        const f32x4 w_lo = ld_f32x4_nc(wp);
        const f32x4 w_hi = ld_f32x4_nc(wp + 16);
        norm_w_f32_gate_f32x2<kIsSilu>(rX.v[0], rG.v[0], w_lo.v[0], w_lo.v[1], inv_rms, y[0], y[1]);
        norm_w_f32_gate_f32x2<kIsSilu>(rX.v[1], rG.v[1], w_lo.v[2], w_lo.v[3], inv_rms, y[2], y[3]);
        norm_w_f32_gate_f32x2<kIsSilu>(rX.v[2], rG.v[2], w_hi.v[0], w_hi.v[1], inv_rms, y[4], y[5]);
        norm_w_f32_gate_f32x2<kIsSilu>(rX.v[3], rG.v[3], w_hi.v[2], w_hi.v[3], inv_rms, y[6], y[7]);
      }
      local_max = absmax8_f32(y);
    }

    const float amax = warp_reduce_max<4>(local_max);
    uint32_t sf = 0u;
    float inv_scale = 0.0f;
    compute_mxfp8_scale(amax, sf, inv_scale);

    if (in_group) {
      const int32_t col = (g_in_head << 5) + (lane_in_group << 3);
      scale_quant_store_e4m3x8(q_row + col, y, inv_scale);
      if (lane_in_group == 0) {
        const int32_t g = head_g_base + g_in_head;
        if constexpr (kSwizzled) {
          char* sp = s_base + swizzle_32_4_4_offset(int64_t(tok), int64_t(g), n_col_blocks);
          st_u8(sp, sf);
          if (pad_g > 0 && g == G_total - 1) {
            st_u8(sp + 1, 0u);
            if (pad_g >= 2) st_u8(sp + 2, 0u);
            if (pad_g >= 3) st_u8(sp + 3, 0u);
          }
        } else {
          st_u8(s_base + int64_t(tok) * int64_t(G_total) + int64_t(g), sf);
        }
      }
    }
  }

  pdl_launch_dependents();
}

template <bool kWeightFp32, bool kIsSilu, bool kSwizzled>
void dispatch_rmsnorm_gated_mxfp8_typed(
    const char* x_ptr,
    const char* g_ptr,
    const char* w_ptr,
    char* q_ptr,
    char* s_ptr,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int32_t M,
    int32_t H,
    int32_t D,
    int32_t sm_count,
    float eps,
    cudaStream_t stream) {
  const int32_t G_head = D >> 5;
  const int32_t G_total = H * G_head;
  const int32_t n_col_blocks = (G_total + 3) >> 2;
  const int32_t pad_g = (n_col_blocks << 2) - G_total;
  const int32_t rb_last = M >> 7;
  const int32_t m_rem = M & 127;
  const int32_t total_heads = M * H;
  const int32_t s_align4 = ((reinterpret_cast<uintptr_t>(s_ptr) & 3u) == 0u) ? 1 : 0;
  const FastDivmod fdd_h = FastDivmod::create(H);

  if (D == 128) {
    const bool w_align_v8 =
        kWeightFp32 ? ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)
                    : ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u);
    const bool align_32b =
        ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(g_ptr) & 31u) == 0u) &&
        w_align_v8 &&
        ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) &&
        (M <= 1 || (((sx_tok & 31) == 0) && ((sg_tok & 31) == 0))) &&
        (H <= 1 || (((sx_head & 31) == 0) && ((sg_head & 31) == 0)));

    if (total_heads <= sm_count * 8) {
      // Decode low-latency regime: 4 heads/CTA (64t, 32 regs) fills all 148 SMs at M=48..96.
      constexpr int kHeads = 4;
      constexpr int kBlock = kHeads * 16;
      const int32_t quant_ctas = div_ceil(total_heads, kHeads);
      const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(H * 32, kBlock) : 0;
      launch_with_pdl(
          rmsnorm_gated_mxfp8_d128_v4_kernel<kWeightFp32, kIsSilu, kSwizzled, kHeads, false>,
          dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
          dim3(static_cast<unsigned int>(kBlock), 1u, 1u),
          stream,
          x_ptr, g_ptr, w_ptr, q_ptr, s_ptr,
          sx_tok, sx_head, sg_tok, sg_head,
          H, total_heads, quant_ctas, rb_last, m_rem, s_align4, fdd_h, eps);
      return;
    }

    if (total_heads <= sm_count * 32) {
      // Mid-Decode regime (M=192..288 at H=12): 8 heads/CTA (128t, 32 regs).
      constexpr int kHeads = 8;
      constexpr int kBlock = kHeads * 16;
      const int32_t quant_ctas = div_ceil(total_heads, kHeads);
      const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(H * 32, kBlock) : 0;
      launch_with_pdl(
          rmsnorm_gated_mxfp8_d128_v4_kernel<kWeightFp32, kIsSilu, kSwizzled, kHeads, false>,
          dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
          dim3(static_cast<unsigned int>(kBlock), 1u, 1u),
          stream,
          x_ptr, g_ptr, w_ptr, q_ptr, s_ptr,
          sx_tok, sx_head, sg_tok, sg_head,
          H, total_heads, quant_ctas, rb_last, m_rem, s_align4, fdd_h, eps);
      return;
    }

    if (align_32b && H <= 65535) {
      // Prefill regime (M >= 512 at H=12): 256-bit v8 2D head-grid (128t/CTA, 38 regs, ~6.44 TB/s).
      const int32_t quant_ctas_x = div_ceil(M, 16);
      const int32_t grid_x = quant_ctas_x + ((kSwizzled && m_rem > 0) ? 1 : 0);
      launch_with_pdl(
          rmsnorm_gated_mxfp8_d128_v8_2d_kernel<kWeightFp32, kIsSilu, kSwizzled>,
          dim3(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(H), 1u),
          dim3(128u, 1u, 1u),
          stream,
          x_ptr, g_ptr, w_ptr, q_ptr, s_ptr,
          sx_tok, sx_head, sg_tok, sg_head,
          M, H, quant_ctas_x, rb_last, m_rem, s_align4, eps);
      return;
    }

    // 16B-only aligned large prefill fallback (v4, 256t/CTA).
    constexpr int kHeads = 16;
    constexpr int kBlock = kHeads * 16;
    const int32_t quant_ctas = div_ceil(total_heads, kHeads);
    const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(H * 32, kBlock) : 0;
    launch_with_pdl(
        rmsnorm_gated_mxfp8_d128_v4_kernel<kWeightFp32, kIsSilu, kSwizzled, kHeads, true>,
        dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
        dim3(static_cast<unsigned int>(kBlock), 1u, 1u),
        stream,
        x_ptr, g_ptr, w_ptr, q_ptr, s_ptr,
        sx_tok, sx_head, sg_tok, sg_head,
        H, total_heads, quant_ctas, rb_last, m_rem, s_align4, fdd_h, eps);
    return;
  }

  // Universal dynamic D % 32 == 0 path.
  constexpr int32_t kDynBlock = 256;
  const int32_t quant_ctas = total_heads;
  const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(n_col_blocks * 32, kDynBlock) : 0;
  launch_with_pdl(
      rmsnorm_gated_mxfp8_dynamic_kernel<kWeightFp32, kIsSilu, kSwizzled>,
      dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
      dim3(static_cast<unsigned int>(kDynBlock), 1u, 1u),
      stream,
      x_ptr, g_ptr, w_ptr, q_ptr, s_ptr,
      sx_tok, sx_head, sg_tok, sg_head,
      D, G_head, G_total, n_col_blocks, pad_g, quant_ctas, rb_last, m_rem, fdd_h, eps);
}

void RunFusedRmsNormGatedMxfp8Quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_scale,
    double eps_f64,
    int64_t act_id,
    int64_t swizzled_flag) {
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(gate.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(gate.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(weight.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(weight.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_q.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_id, dev_id);

  const bool w_fp32 = is_fp32(weight);
  TVM_FFI_ICHECK(is_bf16(x) && is_bf16(gate) && (is_bf16(weight) || w_fp32) &&
                 is_u8(out_q) && is_u8(out_scale));
  TVM_FFI_ICHECK_EQ(x.ndim(), 3);
  TVM_FFI_ICHECK_EQ(gate.ndim(), 3);

  const int64_t M64 = x.size(0);
  const int64_t H64 = x.size(1);
  const int64_t D64 = x.size(2);
  if (M64 <= 0 || H64 <= 0 || D64 <= 0) return;

  const int32_t M = static_cast<int32_t>(M64);
  const int32_t H = static_cast<int32_t>(H64);
  const int32_t D = static_cast<int32_t>(D64);
  const float eps = static_cast<float>(eps_f64);
  const bool is_silu = (act_id != 0);
  const bool swizzled = (swizzled_flag != 0);

  const auto* x_ptr = static_cast<const char*>(x.data_ptr());
  const auto* g_ptr = static_cast<const char*>(gate.data_ptr());
  const auto* w_ptr = static_cast<const char*>(weight.data_ptr());
  auto* q_ptr = static_cast<char*>(out_q.data_ptr());
  auto* s_ptr = static_cast<char*>(out_scale.data_ptr());

  const int64_t sx_tok = x.stride(0) * 2;
  const int64_t sx_head = x.stride(1) * 2;
  const int64_t sg_tok = gate.stride(0) * 2;
  const int64_t sg_head = gate.stride(1) * 2;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int32_t sm_count = get_sm_count_cached(dev_id);

  const int mode = (int(w_fp32) << 2) | (int(is_silu) << 1) | int(swizzled);
  switch (mode) {
    case 0: dispatch_rmsnorm_gated_mxfp8_typed<false, false, false>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 1: dispatch_rmsnorm_gated_mxfp8_typed<false, false, true>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 2: dispatch_rmsnorm_gated_mxfp8_typed<false, true, false>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 3: dispatch_rmsnorm_gated_mxfp8_typed<false, true, true>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 4: dispatch_rmsnorm_gated_mxfp8_typed<true, false, false>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 5: dispatch_rmsnorm_gated_mxfp8_typed<true, false, true>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    case 6: dispatch_rmsnorm_gated_mxfp8_typed<true, true, false>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
    default: dispatch_rmsnorm_gated_mxfp8_typed<true, true, true>(x_ptr, g_ptr, w_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head, M, H, D, sm_count, eps, stream); return;
  }
}

#elif LAOYAO_GATED_MXFP8_OP == 1
// ===========================================================================
// OP 1: `mla_output_gate_mxfp8_quant` (P1-4, DSA o_proj input prep)
// ===========================================================================

// Compute 2 FP32 outputs: y_i = x_f32 * (0.5 + 0.5 * tanh.approx(0.5 * g_f32)) (1 SFU op/elem).
__device__ __forceinline__ void sigmoid_bf16x2_mul(
    uint32_t xw, uint32_t gw, float& y0, float& y1) {
  asm("{ .reg .b32 xlo, xhi, glo, ghi; "
      ".reg .f32 h0, h1, t0, t1; "
      ".reg .b64 x2, g2, half2, h2, t2, y2; "
      "shl.b32 xlo, %2, 16; and.b32 xhi, %2, 0xffff0000; "
      "shl.b32 glo, %3, 16; and.b32 ghi, %3, 0xffff0000; "
      "mov.b64 x2, {xlo, xhi}; mov.b64 g2, {glo, ghi}; "
      "mov.b64 half2, 0x3f0000003f000000; "
      "mul.rn.f32x2 h2, g2, half2; mov.b64 {h0, h1}, h2; "
      "tanh.approx.f32 t0, h0; tanh.approx.f32 t1, h1; "
      "mov.b64 t2, {t0, t1}; fma.rn.f32x2 t2, t2, half2, half2; "
      "mul.rn.f32x2 y2, x2, t2; mov.b64 {%0, %1}, y2; }"
      : "=f"(y0), "=f"(y1)
      : "r"(xw), "r"(gw));
}

template <bool kSwizzled, int kTpg>
__device__ __forceinline__ void store_mxfp8_scale_group(
    char* __restrict__ s_ptr,
    uint32_t sf,
    bool in_bounds,
    int32_t tx,
    int32_t lane_in_group,
    int32_t g,
    int32_t last_g,
    int32_t pad_g,
    int32_t pack_scale4) {
  if (pack_scale4 != 0) {
    const uint32_t sf1 = __shfl_xor_sync(0xffffffffu, sf, kTpg);
    const uint32_t pair = sf | (sf1 << 8);
    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, kTpg * 2);
    const uint32_t packed4 = pair | (pair_hi << 16);
    if (in_bounds && ((tx & (kTpg * 4 - 1)) == 0)) {
      st_u32(s_ptr, packed4);
    }
  } else if (in_bounds && lane_in_group == 0) {
    st_u8(s_ptr, sf);
    if constexpr (kSwizzled) {
      if (pad_g > 0 && g == last_g) {
        st_u8(s_ptr + 1, 0u);
        if (pad_g >= 2) st_u8(s_ptr + 2, 0u);
        if (pad_g >= 3) st_u8(s_ptr + 3, 0u);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1A: 256-bit v8 Path (2t/group x 16 bf16, 1 shuffle, 128b FP8 store, 32 regs, ~7.05 TB/s)
// ---------------------------------------------------------------------------
template <bool kSwizzled, int kThreads>
__global__ void mla_gate_mxfp8_v256_kernel(
    const char* __restrict__ x_base,
    const char* __restrict__ g_base,
    char* __restrict__ q_base,
    char* __restrict__ s_base,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int64_t stride_q_bytes,
    int32_t G,
    int32_t last_g,
    int32_t pad_g,
    int32_t pack_scale4,
    int32_t n_col_blocks,
    int32_t rb_last,
    int32_t m_rem,
    int32_t quant_ctas,
    int32_t total_groups,
    int32_t is_strided_3d,
    FastDivmod fdd_g,
    FastDivmod fdd_g_head) {
  constexpr int32_t kTpg = 2;
  constexpr int32_t kGroupsPerCta = kThreads / kTpg;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tx = static_cast<int32_t>(threadIdx.x);

  if constexpr (kSwizzled) {
    if (bx >= quant_ctas) {
      pdl_wait();
      pdl_launch_dependents();
      const int32_t pad_tid = (bx - quant_ctas) * kThreads + tx;
      zero_swizzled_pad_rows(s_base, pad_tid, n_col_blocks, rb_last, m_rem);
      return;
    }
  }

  const int32_t lane_in_group = tx & 1;
  const int32_t gid = bx * kGroupsPerCta + (tx >> 1);
  const bool in_bounds = (gid < total_groups);

  int32_t row = 0, g = 0;
  fdd_g.divmod(in_bounds ? gid : 0, row, g);

  const int64_t elem_off = (int64_t(g) << 5) + (int64_t(lane_in_group) << 4);
  const char* xp = nullptr;
  const char* gp = nullptr;
  if (is_strided_3d == 0) {
    xp = x_base + int64_t(row) * sx_tok + (elem_off << 1);
    gp = g_base + int64_t(row) * sg_tok + (elem_off << 1);
  } else {
    int32_t head = 0, g_in_head = 0;
    fdd_g_head.divmod(g, head, g_in_head);
    const int64_t head_elem = (int64_t(g_in_head) << 5) + (int64_t(lane_in_group) << 4);
    xp = x_base + int64_t(row) * sx_tok + int64_t(head) * sx_head + (head_elem << 1);
    gp = g_base + int64_t(row) * sg_tok + int64_t(head) * sg_head + (head_elem << 1);
  }

  char* qp = q_base + int64_t(row) * stride_q_bytes + elem_off;
  char* sp = kSwizzled
                 ? (s_base + swizzle_32_4_4_offset(int64_t(row), int64_t(g), n_col_blocks))
                 : (s_base + int64_t(row) * int64_t(G) + int64_t(g));

  pdl_wait();

  float y[16];
  float local_max = 0.0f;
  if (in_bounds) {
    const u32x8 rX = ld_v8_evict(xp);
    const u32x8 rG = ld_v8_evict(gp);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sigmoid_bf16x2_mul(rX.v[i], rG.v[i], y[2 * i], y[2 * i + 1]);
    }
    local_max = max_f32(absmax8_f32(y), absmax8_f32(y + 8));
  }

  pdl_launch_dependents();

  const float amax = warp_reduce_max<2>(local_max);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);

  if (in_bounds) {
    scale_quant_store_e4m3x16(qp, y, inv_scale);
  }
  store_mxfp8_scale_group<kSwizzled, kTpg>(
      sp, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4);
}

// ---------------------------------------------------------------------------
// Kernel 1B: 128-bit v4 Path (4t/group x 8 bf16, 2 shuffles, 64b FP8 store, 32 regs)
// ---------------------------------------------------------------------------
template <bool kSwizzled, int kThreads, bool kEvict>
__global__ void mla_gate_mxfp8_v128_kernel(
    const char* __restrict__ x_base,
    const char* __restrict__ g_base,
    char* __restrict__ q_base,
    char* __restrict__ s_base,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int64_t stride_q_bytes,
    int32_t G,
    int32_t last_g,
    int32_t pad_g,
    int32_t pack_scale4,
    int32_t n_col_blocks,
    int32_t rb_last,
    int32_t m_rem,
    int32_t quant_ctas,
    int32_t total_groups,
    int32_t is_strided_3d,
    FastDivmod fdd_g,
    FastDivmod fdd_g_head) {
  constexpr int32_t kTpg = 4;
  constexpr int32_t kGroupsPerCta = kThreads / kTpg;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tx = static_cast<int32_t>(threadIdx.x);

  if constexpr (kSwizzled) {
    if (bx >= quant_ctas) {
      pdl_wait();
      pdl_launch_dependents();
      const int32_t pad_tid = (bx - quant_ctas) * kThreads + tx;
      zero_swizzled_pad_rows(s_base, pad_tid, n_col_blocks, rb_last, m_rem);
      return;
    }
  }

  const int32_t lane_in_group = tx & 3;
  const int32_t gid = bx * kGroupsPerCta + (tx >> 2);
  const bool in_bounds = (gid < total_groups);

  int32_t row = 0, g = 0;
  fdd_g.divmod(in_bounds ? gid : 0, row, g);

  const int64_t elem_off = (int64_t(g) << 5) + (int64_t(lane_in_group) << 3);
  const char* xp = nullptr;
  const char* gp = nullptr;
  if (is_strided_3d == 0) {
    xp = x_base + int64_t(row) * sx_tok + (elem_off << 1);
    gp = g_base + int64_t(row) * sg_tok + (elem_off << 1);
  } else {
    int32_t head = 0, g_in_head = 0;
    fdd_g_head.divmod(g, head, g_in_head);
    const int64_t head_elem = (int64_t(g_in_head) << 5) + (int64_t(lane_in_group) << 3);
    xp = x_base + int64_t(row) * sx_tok + int64_t(head) * sx_head + (head_elem << 1);
    gp = g_base + int64_t(row) * sg_tok + int64_t(head) * sg_head + (head_elem << 1);
  }

  char* qp = q_base + int64_t(row) * stride_q_bytes + elem_off;
  char* sp = kSwizzled
                 ? (s_base + swizzle_32_4_4_offset(int64_t(row), int64_t(g), n_col_blocks))
                 : (s_base + int64_t(row) * int64_t(G) + int64_t(g));

  pdl_wait();

  float y[8];
  float local_max = 0.0f;
  if (in_bounds) {
    const u32x4 rX = kEvict ? ld_v4_evict(xp) : ld_v4_cached(xp);
    const u32x4 rG = kEvict ? ld_v4_evict(gp) : ld_v4_cached(gp);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sigmoid_bf16x2_mul(rX.v[i], rG.v[i], y[2 * i], y[2 * i + 1]);
    }
    local_max = absmax8_f32(y);
  }

  pdl_launch_dependents();

  const float amax = warp_reduce_max<4>(local_max);
  uint32_t sf = 0u;
  float inv_scale = 0.0f;
  compute_mxfp8_scale(amax, sf, inv_scale);

  if (in_bounds) {
    scale_quant_store_e4m3x8(qp, y, inv_scale);
  }
  store_mxfp8_scale_group<kSwizzled, kTpg>(
      sp, sf, in_bounds, tx, lane_in_group, g, last_g, pad_g, pack_scale4);
}

template <bool kSwizzled>
void dispatch_mla_gate_mxfp8_typed(
    const char* x_ptr,
    const char* g_ptr,
    char* q_ptr,
    char* s_ptr,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sg_tok,
    int64_t sg_head,
    int32_t M,
    int32_t K,
    int32_t is_strided_3d,
    int32_t g_per_head,
    int32_t sm_count,
    cudaStream_t stream) {
  const int32_t G = K >> 5;
  const int32_t total_groups = M * G;
  const int32_t last_g = G - 1;
  const int32_t n_col_blocks = (G + 3) >> 2;
  const int32_t pad_g = (n_col_blocks << 2) - G;
  const int32_t rb_last = M >> 7;
  const int32_t m_rem = M & 127;
  const int64_t stride_q_bytes = int64_t(K);
  const int32_t pack_scale4 =
      (((G & 3) == 0) && ((reinterpret_cast<uintptr_t>(s_ptr) & 3u) == 0u)) ? 1 : 0;

  const FastDivmod fdd_g = FastDivmod::create(G);
  const FastDivmod fdd_g_head = FastDivmod::create(g_per_head > 0 ? g_per_head : 1);

  const bool align_32b =
      ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(g_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) &&
      (M <= 1 || (((sx_tok & 31) == 0) && ((sg_tok & 31) == 0))) &&
      (is_strided_3d == 0 || (((sx_head & 31) == 0) && ((sg_head & 31) == 0)));

  if (total_groups <= sm_count * 32) {
    // Small Decode (e.g. M=6, K=12288 -> 2304 groups -> 144 CTAs across 148 SMs).
    constexpr int32_t kThreads = 64;
    constexpr int32_t kGroupsPerCta = kThreads / 4;
    const int32_t quant_ctas = div_ceil(total_groups, kGroupsPerCta);
    const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(n_col_blocks * 32, kThreads) : 0;
    launch_with_pdl(
        mla_gate_mxfp8_v128_kernel<kSwizzled, kThreads, false>,
        dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
        dim3(static_cast<unsigned int>(kThreads), 1u, 1u),
        stream,
        x_ptr, g_ptr, q_ptr, s_ptr,
        sx_tok, sx_head, sg_tok, sg_head, stride_q_bytes,
        G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last, m_rem,
        quant_ctas, total_groups, is_strided_3d, fdd_g, fdd_g_head);
    return;
  }

  if (align_32b) {
    if (total_groups <= sm_count * 1024) {
      // Mid Decode / Mid Prefill (M=48..288 at K=12288): 128t/CTA v256.
      constexpr int32_t kThreads = 128;
      constexpr int32_t kGroupsPerCta = kThreads / 2;
      const int32_t quant_ctas = div_ceil(total_groups, kGroupsPerCta);
      const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(n_col_blocks * 32, kThreads) : 0;
      launch_with_pdl(
          mla_gate_mxfp8_v256_kernel<kSwizzled, kThreads>,
          dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
          dim3(static_cast<unsigned int>(kThreads), 1u, 1u),
          stream,
          x_ptr, g_ptr, q_ptr, s_ptr,
          sx_tok, sx_head, sg_tok, sg_head, stride_q_bytes,
          G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last, m_rem,
          quant_ctas, total_groups, is_strided_3d, fdd_g, fdd_g_head);
      return;
    }
    // Large Prefill (M >= 512 at K=12288): 256t/CTA v256 (~7.05 TB/s on B300).
    constexpr int32_t kThreads = 256;
    constexpr int32_t kGroupsPerCta = kThreads / 2;
    const int32_t quant_ctas = div_ceil(total_groups, kGroupsPerCta);
    const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(n_col_blocks * 32, kThreads) : 0;
    launch_with_pdl(
        mla_gate_mxfp8_v256_kernel<kSwizzled, kThreads>,
        dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
        dim3(static_cast<unsigned int>(kThreads), 1u, 1u),
        stream,
        x_ptr, g_ptr, q_ptr, s_ptr,
        sx_tok, sx_head, sg_tok, sg_head, stride_q_bytes,
        G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last, m_rem,
        quant_ctas, total_groups, is_strided_3d, fdd_g, fdd_g_head);
    return;
  }

  // 16B-only aligned fallback (v128, 256t/CTA).
  constexpr int32_t kThreads = 256;
  constexpr int32_t kGroupsPerCta = kThreads / 4;
  const int32_t quant_ctas = div_ceil(total_groups, kGroupsPerCta);
  const int32_t pad_ctas = (kSwizzled && m_rem > 0) ? div_ceil(n_col_blocks * 32, kThreads) : 0;
  launch_with_pdl(
      mla_gate_mxfp8_v128_kernel<kSwizzled, kThreads, true>,
      dim3(static_cast<unsigned int>(quant_ctas + pad_ctas), 1u, 1u),
      dim3(static_cast<unsigned int>(kThreads), 1u, 1u),
      stream,
      x_ptr, g_ptr, q_ptr, s_ptr,
      sx_tok, sx_head, sg_tok, sg_head, stride_q_bytes,
      G, last_g, pad_g, pack_scale4, n_col_blocks, rb_last, m_rem,
      quant_ctas, total_groups, is_strided_3d, fdd_g, fdd_g_head);
}

void RunMlaOutputGateMxfp8Quant(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_scale,
    int64_t swizzled_flag) {
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(gate.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(gate.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_q.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_scale.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(x) && is_bf16(gate) && is_u8(out_q) && is_u8(out_scale));
  const int ndim = x.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(gate.ndim(), ndim);

  const int64_t M64 = x.size(0);
  int64_t K64 = 0;
  int64_t sx_tok = 0, sx_head = 0, sg_tok = 0, sg_head = 0;
  int32_t is_strided_3d = 0;
  int32_t g_per_head = 1;

  if (ndim == 2) {
    K64 = x.size(1);
    sx_tok = x.stride(0) * 2;
    sg_tok = gate.stride(0) * 2;
  } else {
    const int64_t H64 = x.size(1);
    const int64_t D64 = x.size(2);
    K64 = H64 * D64;
    sx_tok = x.stride(0) * 2;
    sg_tok = gate.stride(0) * 2;
    if (H64 > 1 && (x.stride(1) != D64 || gate.stride(1) != D64)) {
      is_strided_3d = 1;
      sx_head = x.stride(1) * 2;
      sg_head = gate.stride(1) * 2;
      g_per_head = static_cast<int32_t>(D64 >> 5);
    }
  }
  if (M64 <= 0 || K64 <= 0) return;

  const int32_t M = static_cast<int32_t>(M64);
  const int32_t K = static_cast<int32_t>(K64);
  const bool swizzled = (swizzled_flag != 0);

  const auto* x_ptr = static_cast<const char*>(x.data_ptr());
  const auto* g_ptr = static_cast<const char*>(gate.data_ptr());
  auto* q_ptr = static_cast<char*>(out_q.data_ptr());
  auto* s_ptr = static_cast<char*>(out_scale.data_ptr());

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int32_t sm_count = get_sm_count_cached(dev_id);

  if (swizzled) {
    dispatch_mla_gate_mxfp8_typed<true>(
        x_ptr, g_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head,
        M, K, is_strided_3d, g_per_head, sm_count, stream);
  } else {
    dispatch_mla_gate_mxfp8_typed<false>(
        x_ptr, g_ptr, q_ptr, s_ptr, sx_tok, sx_head, sg_tok, sg_head,
        M, K, is_strided_3d, g_per_head, sm_count, stream);
  }
}

#else
#error "Unsupported LAOYAO_GATED_MXFP8_OP value (expected 0 or 1)"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_GATED_MXFP8_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunFusedRmsNormGatedMxfp8Quant);
#else
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMlaOutputGateMxfp8Quant);
#endif
