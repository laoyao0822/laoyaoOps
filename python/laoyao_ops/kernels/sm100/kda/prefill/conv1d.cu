// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for KDA Prefill Causal Conv1D
// (`kda_causal_conv1d_prefill`).
//
// 1-launch packed QKV varlen depthwise causal Conv1D (`d_conv=4`, oldest-tap-first):
//   - Direct packed `[T, 3*D_proj]` BF16 input (arbitrary row stride for zero-copy `in_proj`
//     slices) split directly into 3 contiguous `[T, D_proj]` BF16 output planes (`out_q/k/v`).
//   - Device-side warp-parallel radix-32 search (`__ballot_sync` + `__popc`) over `cu_seqlens`
//     (zero host chunk table, zero D2H sync, 100% CUDA Graph compatible across arbitrary N).
//   - 1-warp/CTA 64-register kernel (32 warps/SM = 100% Blackwell occupancy) with 8-row register
//     prefetch queue, streaming cache hints (`ld.global.cs.L2::256B` + `st.global.cs`), paired
//     SM100/SM103 FP32 FMA (`fma.rn.f32x2` / `FFMA2`), and 1-MUFU SiLU (`0.5*y*(1 + tanh(0.5*y))`).
//   - Identical fast path for BOTH SD and DS `conv_state` layouts, bias and no-bias, SiLU and
//     no-activation, BF16 and FP32 `conv_state`, dual-slot COW, slot-0 padding sink, and
//     optional mid-sequence prefix-cache checkpoint export.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_KDA_CONV_STATE_BF16
#error "LAOYAO_KDA_CONV_STATE_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_KDA_CONV_USE_PDL
#define LAOYAO_KDA_CONV_USE_PDL 1
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kStateBf16 = (LAOYAO_KDA_CONV_STATE_BF16 != 0);
constexpr bool kUsePdl = (LAOYAO_KDA_CONV_USE_PDL != 0);
constexpr int kPrefetch = 8;

// ---------------------------------------------------------------------------
// Fast 32-bit Unsigned Divmod (exact for all uint32_t n and d >= 1)
// ---------------------------------------------------------------------------

struct FastDivmod {
  uint32_t divisor;
  uint32_t magic;
  uint32_t shift;

  __host__ static FastDivmod make(uint32_t d) {
    FastDivmod f{d, 0u, 0u};
    if (d <= 1u) return f;
    uint32_t s = 0u;
    while ((1u << s) < d) ++s;
    const uint64_t m = ((uint64_t(1) << (32u + s)) + d - 1u) / d - (uint64_t(1) << 32u);
    f.magic = static_cast<uint32_t>(m);
    f.shift = s;
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (divisor == 1u) {
      q = n;
      r = 0u;
      return;
    }
    const uint32_t t = __umulhi(n, magic);
    q = (t + ((n - t) >> 1u)) >> (shift - 1u);
    r = n - q * divisor;
  }
};

// ---------------------------------------------------------------------------
// Inline PTX Primitives (SM100/SM103 Blackwell)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

__device__ __forceinline__ int32_t ld_i32_l2(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.L2::256B.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ld_u8_l2(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.L2::256B.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ld_u16_l2(const void* p) {
  uint32_t v;
  asm volatile("ld.global.L2::256B.u16 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float ld_f32_l2(const void* p) {
  float v;
  asm volatile("ld.global.L2::256B.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float2 ld_f32x2_l2(const void* p) {
  float2 v;
  asm volatile("ld.global.L2::256B.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float4 ld_f32x4_l2(const void* p) {
  float4 v;
  asm volatile("ld.global.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float2 ld_f32x2_nc(const void* p) {
  float2 v;
  asm volatile("ld.global.nc.L2::256B.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 ld_f32x4_nc(const void* p) {
  float4 v;
  asm volatile("ld.global.nc.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ld_u32_stream(const void* p) {
  uint32_t v;
  asm volatile("ld.global.cs.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ld_u32x2_stream(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_u32_out(void* p, uint32_t v) {
  asm volatile("st.global.cs.b32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ void st_u32x2_out(void* p, uint2 v) {
  asm volatile("st.global.cs.v2.b32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y));
}

[[maybe_unused]] __device__ __forceinline__ void st_u16_mem(void* p, uint32_t v) {
  asm volatile("st.global.b16 [%0], %1;" :: "l"(p), "h"(static_cast<uint16_t>(v)) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void st_u32_mem(void* p, uint32_t v) {
  asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void st_u32x2_mem(void* p, uint2 v) {
  asm volatile("st.global.v2.b32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void st_f32_mem(void* p, float v) {
  asm volatile("st.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void st_f32x2_mem(void* p, float2 v) {
  asm volatile("st.global.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v.x), "f"(v.y) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void st_f32x4_mem(void* p, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
  float2 out;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(out.x), "=f"(out.y) : "r"(w));
  return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float2 v) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(v.x), "f"(v.y));
  return out;
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t r;
  const uint64_t a64 = *reinterpret_cast<const uint64_t*>(&a);
  const uint64_t b64 = *reinterpret_cast<const uint64_t*>(&b);
  const uint64_t c64 = *reinterpret_cast<const uint64_t*>(&c);
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(r) : "l"(a64), "l"(b64), "l"(c64));
  return *reinterpret_cast<const float2*>(&r);
#else
  return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t r;
  const uint64_t a64 = *reinterpret_cast<const uint64_t*>(&a);
  const uint64_t b64 = *reinterpret_cast<const uint64_t*>(&b);
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(a64), "l"(b64));
  return *reinterpret_cast<const float2*>(&r);
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float2 silu_f32x2(float2 y) {
  // silu(y) = 0.5*y * (1 + tanh(0.5*y)) = fma(0.5*y, tanh(0.5*y), 0.5*y):
  // 1 MUFU op per element (half of ex2+rcp) and NaN-free for extreme negative y.
  const float2 half = make_float2(0.5f, 0.5f);
  const float2 h = mul_f32x2(y, half);
  float2 t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t.x) : "f"(h.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t.y) : "f"(h.y));
  return fma_f32x2(h, t, h);
}

// ---------------------------------------------------------------------------
// Templated Vector Helpers (`kPairs` in {1, 2} => BLOCK_N in {64, 128})
// ---------------------------------------------------------------------------

template <int kPairs>
struct RawVec {
  uint32_t w[kPairs];
};

template <int kPairs>
struct FpVec {
  float2 p[kPairs];
};

template <int kPairs>
__device__ __forceinline__ RawVec<kPairs> zero_raw() {
  RawVec<kPairs> r;
#pragma unroll
  for (int k = 0; k < kPairs; ++k) r.w[k] = 0u;
  return r;
}

template <int kPairs>
__device__ __forceinline__ FpVec<kPairs> zero_fp() {
  FpVec<kPairs> f;
#pragma unroll
  for (int k = 0; k < kPairs; ++k) f.p[k] = make_float2(0.0f, 0.0f);
  return f;
}

// kQkvAlign: 2 = 8-byte aligned (64-bit ld_u32x2_stream), 1 = 4-byte aligned (32-bit ld_u32_stream),
//            0 = 2-byte aligned (16-bit ld_u16_l2).
template <int kPairs, int kQkvAlign>
__device__ __forceinline__ RawVec<kPairs> load_qkv_raw(const uint8_t* addr) {
  RawVec<kPairs> r;
  if constexpr (kQkvAlign == 2) {
    if constexpr (kPairs == 2) {
      const uint2 v = ld_u32x2_stream(addr);
      r.w[0] = v.x;
      r.w[1] = v.y;
    } else {
      r.w[0] = ld_u32_stream(addr);
    }
  } else if constexpr (kQkvAlign == 1) {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      r.w[k] = ld_u32_stream(addr + k * 4);
    }
  } else {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const uint32_t lo = ld_u16_l2(addr + k * 4);
      const uint32_t hi = ld_u16_l2(addr + k * 4 + 2);
      r.w[k] = lo | (hi << 16u);
    }
  }
  return r;
}

template <int kPairs, int kQkvAlign>
__device__ __forceinline__ RawVec<kPairs> load_qkv_raw_lt(
    const uint8_t* addr, int32_t idx, int32_t bound) {
  if (idx < bound) {
    return load_qkv_raw<kPairs, kQkvAlign>(addr);
  }
  return zero_raw<kPairs>();
}

template <int kPairs>
__device__ __forceinline__ void store_out_raw(uint8_t* addr, const RawVec<kPairs>& r) {
  if constexpr (kPairs == 2) {
    st_u32x2_out(addr, make_uint2(r.w[0], r.w[1]));
  } else {
    st_u32_out(addr, r.w[0]);
  }
}

template <int kPairs>
__device__ __forceinline__ FpVec<kPairs> unpack_raw(const RawVec<kPairs>& r) {
  FpVec<kPairs> f;
#pragma unroll
  for (int k = 0; k < kPairs; ++k) {
    f.p[k] = unpack_bf16x2(r.w[k]);
  }
  return f;
}

// ---------------------------------------------------------------------------
// Conv State Tap I/O (unified fast SD vectorized + DS per-channel contiguous)
// ---------------------------------------------------------------------------

template <int kPairs>
__device__ __forceinline__ RawVec<kPairs> load_state_tap_bf16_raw(
    const uint8_t* cs_base, int64_t s_dim_bytes, int64_t tap_bytes, bool cs_vec_sd) {
  const uint8_t* p = cs_base + tap_bytes;
  RawVec<kPairs> r;
  if (cs_vec_sd) {
    if constexpr (kPairs == 2) {
      const uint2 v = ld_u32x2_stream(p);
      r.w[0] = v.x;
      r.w[1] = v.y;
    } else {
      r.w[0] = ld_u32_stream(p);
    }
  } else {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const uint32_t lo = ld_u16_l2(p + int64_t(2 * k) * s_dim_bytes);
      const uint32_t hi = ld_u16_l2(p + int64_t(2 * k + 1) * s_dim_bytes);
      r.w[k] = lo | (hi << 16u);
    }
  }
  return r;
}

template <int kPairs>
__device__ __forceinline__ FpVec<kPairs> load_state_tap_fp32(
    const uint8_t* cs_base, int64_t s_dim_bytes, int64_t tap_bytes, bool cs_vec_sd) {
  const uint8_t* p = cs_base + tap_bytes;
  FpVec<kPairs> f;
  if (cs_vec_sd) {
    if constexpr (kPairs == 2) {
      const float4 a = ld_f32x4_l2(p);
      f.p[0] = make_float2(a.x, a.y);
      f.p[1] = make_float2(a.z, a.w);
    } else {
      f.p[0] = ld_f32x2_l2(p);
    }
  } else {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const float lo = ld_f32_l2(p + int64_t(2 * k) * s_dim_bytes);
      const float hi = ld_f32_l2(p + int64_t(2 * k + 1) * s_dim_bytes);
      f.p[k] = make_float2(lo, hi);
    }
  }
  return f;
}

template <int kPairs>
__device__ __forceinline__ FpVec<kPairs> load_state_tap_as_fp32(
    const uint8_t* cs_base, int64_t s_dim_bytes, int64_t tap_bytes, bool cs_vec_sd) {
  if constexpr (kStateBf16) {
    return unpack_raw<kPairs>(
        load_state_tap_bf16_raw<kPairs>(cs_base, s_dim_bytes, tap_bytes, cs_vec_sd));
  } else {
    return load_state_tap_fp32<kPairs>(cs_base, s_dim_bytes, tap_bytes, cs_vec_sd);
  }
}

template <int kPairs>
__device__ __forceinline__ void store_state_3taps_bf16(
    uint8_t* cs_dst,
    int64_t s_dim_bytes,
    int64_t s_tap_bytes,
    bool cs_vec_sd,
    const RawVec<kPairs>& n0,
    const RawVec<kPairs>& n1,
    const RawVec<kPairs>& n2) {
  if (cs_vec_sd) {
    auto store_one = [&](uint8_t* p, const RawVec<kPairs>& r) {
      if constexpr (kPairs == 2) {
        st_u32x2_mem(p, make_uint2(r.w[0], r.w[1]));
      } else {
        st_u32_mem(p, r.w[0]);
      }
    };
    store_one(cs_dst, n0);
    store_one(cs_dst + s_tap_bytes, n1);
    store_one(cs_dst + 2 * s_tap_bytes, n2);
  } else {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      uint8_t* c0 = cs_dst + int64_t(2 * k) * s_dim_bytes;
      st_u16_mem(c0, n0.w[k] & 0xffffu);
      st_u16_mem(c0 + s_tap_bytes, n1.w[k] & 0xffffu);
      st_u16_mem(c0 + 2 * s_tap_bytes, n2.w[k] & 0xffffu);
      uint8_t* c1 = cs_dst + int64_t(2 * k + 1) * s_dim_bytes;
      st_u16_mem(c1, n0.w[k] >> 16u);
      st_u16_mem(c1 + s_tap_bytes, n1.w[k] >> 16u);
      st_u16_mem(c1 + 2 * s_tap_bytes, n2.w[k] >> 16u);
    }
  }
}

template <int kPairs>
__device__ __forceinline__ void store_state_3taps_fp32(
    uint8_t* cs_dst,
    int64_t s_dim_bytes,
    int64_t s_tap_bytes,
    bool cs_vec_sd,
    const FpVec<kPairs>& p0,
    const FpVec<kPairs>& p1,
    const FpVec<kPairs>& p2) {
  if (cs_vec_sd) {
    auto store_one = [&](uint8_t* p, const FpVec<kPairs>& f) {
      if constexpr (kPairs == 2) {
        st_f32x4_mem(p, make_float4(f.p[0].x, f.p[0].y, f.p[1].x, f.p[1].y));
      } else {
        st_f32x2_mem(p, f.p[0]);
      }
    };
    store_one(cs_dst, p0);
    store_one(cs_dst + s_tap_bytes, p1);
    store_one(cs_dst + 2 * s_tap_bytes, p2);
  } else {
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      uint8_t* c0 = cs_dst + int64_t(2 * k) * s_dim_bytes;
      st_f32_mem(c0, p0.p[k].x);
      st_f32_mem(c0 + s_tap_bytes, p1.p[k].x);
      st_f32_mem(c0 + 2 * s_tap_bytes, p2.p[k].x);
      uint8_t* c1 = cs_dst + int64_t(2 * k + 1) * s_dim_bytes;
      st_f32_mem(c1, p0.p[k].y);
      st_f32_mem(c1 + s_tap_bytes, p1.p[k].y);
      st_f32_mem(c1 + 2 * s_tap_bytes, p2.p[k].y);
    }
  }
}

// ---------------------------------------------------------------------------
// Warp-Parallel Radix-32 Sequence Locator
// ---------------------------------------------------------------------------

__device__ __forceinline__ void radix32_locate(
    const int32_t* cu_seqlens,
    int32_t pid,
    int32_t lane,
    int32_t num_seqs,
    int32_t search_steps,
    int32_t search_stride,
    int32_t log2_chunk,
    int32_t& seq,
    int32_t& seq_start,
    int32_t& seqlen,
    int32_t& chunk,
    int32_t& row0) {
  int32_t lo = 0;
  int32_t qsl0 = 0;
  int32_t seq_end = 0;
  if (search_steps == 0) {
    qsl0 = __shfl_sync(0xffffffffu, ld_i32_l2(cu_seqlens), 0);
    seq_start = qsl0;
    seq_end = __shfl_sync(0xffffffffu, ld_i32_l2(cu_seqlens + 1), 0);
  } else {
    int32_t stride = search_stride;
    int32_t last_v = 0;
    int32_t last_cnt = 1;
    for (int32_t step = 0; step < search_steps; ++step) {
      const int32_t idx = lo + lane * stride;
      const int32_t v = (idx <= num_seqs) ? ld_i32_l2(cu_seqlens + idx) : 0;
      if (step == 0) {
        qsl0 = __shfl_sync(0xffffffffu, v, 0);
      }
      bool cond = false;
      if (idx < num_seqs) {
        const int32_t g = ((v - qsl0) >> log2_chunk) + idx;
        cond = (g <= pid);
      }
      const uint32_t mask = __ballot_sync(0xffffffffu, cond);
      const int32_t cnt = __popc(mask);
      lo += (cnt - 1) * stride;
      last_v = v;
      last_cnt = cnt;
      stride >>= 5;
    }
    seq_start = __shfl_sync(0xffffffffu, last_v, last_cnt - 1);
    if (last_cnt < 32) {
      seq_end = __shfl_sync(0xffffffffu, last_v, last_cnt);
    } else {
      seq_end = __shfl_sync(0xffffffffu, ld_i32_l2(cu_seqlens + lo + 1), 0);
    }
  }
  seq = lo;
  chunk = pid - (((seq_start - qsl0) >> log2_chunk) + seq);
  seqlen = seq_end - seq_start;
  row0 = chunk << log2_chunk;
}

// ---------------------------------------------------------------------------
// Kernel Parameters
// ---------------------------------------------------------------------------

struct Conv1dParams {
  const uint8_t* qkv;
  const float* conv_weight;
  const float* bias;
  uint8_t* conv_state;
  const int32_t* cu_seqlens;
  const int32_t* in_state_indices;
  const int32_t* out_state_indices;
  const uint8_t* has_initial_state;
  const int32_t* checkpoint_offsets;
  const int32_t* checkpoint_state_indices;
  uint8_t* out_q;
  uint8_t* out_k;
  uint8_t* out_v;
  int64_t s_qkv_bytes;
  int64_t s_out_bytes;
  int64_t s_slot_bytes;
  int64_t s_dim_bytes;
  int64_t s_tap_bytes;
  FastDivmod fdd_col;
  int32_t d_proj;
  int32_t num_seqs;
  int32_t search_steps;
  int32_t search_stride;
  int32_t log2_chunk;
  int32_t chunk_size;
  int32_t cs_vec_sd;
  int32_t use_has_init;
  int32_t has_ckpts;
};

// ---------------------------------------------------------------------------
// Unified High-Throughput 1-Warp/CTA 64-Register Causal Conv1D Kernel
// ---------------------------------------------------------------------------

template <int kPairs, bool kApplySilu, bool kHasBias, int kQkvAlign>
__global__ void __launch_bounds__(32, 32)
    kda_causal_conv1d_prefill_kernel(const __grid_constant__ Conv1dParams p) {
  constexpr int kElems = kPairs * 2;
  constexpr int kBlockN = 32 * kElems;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const uint32_t work_id = blockIdx.x;

  pdl_wait();

  uint32_t pid_u = 0u;
  uint32_t col_block_u = 0u;
  p.fdd_col.divmod(work_id, pid_u, col_block_u);
  const int32_t pid = static_cast<int32_t>(pid_u);
  const int32_t col_block = static_cast<int32_t>(col_block_u);

  int32_t seq = 0;
  int32_t seq_start = 0;
  int32_t seqlen = 0;
  int32_t chunk = 0;
  int32_t row0 = 0;
  radix32_locate(
      p.cu_seqlens,
      pid,
      lane,
      p.num_seqs,
      p.search_steps,
      p.search_stride,
      p.log2_chunk,
      seq,
      seq_start,
      seqlen,
      chunk,
      row0);

  if (row0 < seqlen) {
    const int32_t end = (seqlen < row0 + p.chunk_size) ? seqlen : (row0 + p.chunk_size);
    const int32_t n_rows = end - row0;

    const int32_t col0 = col_block * kBlockN;
    const int32_t my_col = col0 + lane * kElems;
    const uint8_t* x_seq = p.qkv + int64_t(seq_start) * p.s_qkv_bytes + int64_t(my_col) * 2;

    uint8_t* out_base = p.out_q;
    int32_t local_col = my_col;
    if (col0 >= p.d_proj) {
      if (col0 < 2 * p.d_proj) {
        out_base = p.out_k;
        local_col = my_col - p.d_proj;
      } else {
        out_base = p.out_v;
        local_col = my_col - 2 * p.d_proj;
      }
    }
    uint8_t* op = out_base + int64_t(seq_start + row0) * p.s_out_bytes + int64_t(local_col) * 2;

    int32_t in_slot = 0;
    uint32_t has_init_flag = 1u;
    if (chunk == 0) {
      in_slot = __shfl_sync(0xffffffffu, ld_i32_l2(p.in_state_indices + seq), 0);
      if (p.use_has_init != 0) {
        has_init_flag = __shfl_sync(0xffffffffu, ld_u8_l2(p.has_initial_state + seq), 0);
      }
    }

    // Prologue prefetch of first 8 input rows (hides full HBM3e latency).
    RawVec<kPairs> q_buf[kPrefetch];
    const uint8_t* xp = x_seq + int64_t(row0) * p.s_qkv_bytes;
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i) {
      q_buf[i] = load_qkv_raw_lt<kPairs, kQkvAlign>(xp, i, n_rows);
      xp += p.s_qkv_bytes;
    }

    // Load 3 history rows into registers.
    FpVec<kPairs> h0 = zero_fp<kPairs>();
    FpVec<kPairs> h1 = zero_fp<kPairs>();
    FpVec<kPairs> h2 = zero_fp<kPairs>();
    const bool cs_vec_sd = (p.cs_vec_sd != 0);
    if (chunk > 0) {
      h0 = unpack_raw<kPairs>(
          load_qkv_raw<kPairs, kQkvAlign>(x_seq + int64_t(row0 - 3) * p.s_qkv_bytes));
      h1 = unpack_raw<kPairs>(
          load_qkv_raw<kPairs, kQkvAlign>(x_seq + int64_t(row0 - 2) * p.s_qkv_bytes));
      h2 = unpack_raw<kPairs>(
          load_qkv_raw<kPairs, kQkvAlign>(x_seq + int64_t(row0 - 1) * p.s_qkv_bytes));
    } else if (in_slot > 0 && has_init_flag != 0u) {
      const uint8_t* cs_in =
          p.conv_state + int64_t(in_slot) * p.s_slot_bytes + int64_t(my_col) * p.s_dim_bytes;
      h0 = load_state_tap_as_fp32<kPairs>(cs_in, p.s_dim_bytes, 0, cs_vec_sd);
      h1 = load_state_tap_as_fp32<kPairs>(cs_in, p.s_dim_bytes, p.s_tap_bytes, cs_vec_sd);
      h2 = load_state_tap_as_fp32<kPairs>(cs_in, p.s_dim_bytes, 2 * p.s_tap_bytes, cs_vec_sd);
    }

    // Load static weights (128-bit read-only .nc loads) and optional bias.
    FpVec<kPairs> w0, w1, w2, w3;
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const float4 wa = ld_f32x4_nc(p.conv_weight + int64_t(my_col + 2 * k) * 4);
      const float4 wb = ld_f32x4_nc(p.conv_weight + int64_t(my_col + 2 * k + 1) * 4);
      w0.p[k] = make_float2(wa.x, wb.x);
      w1.p[k] = make_float2(wa.y, wb.y);
      w2.p[k] = make_float2(wa.z, wb.z);
      w3.p[k] = make_float2(wa.w, wb.w);
    }

    FpVec<kPairs> b_vec = zero_fp<kPairs>();
    if constexpr (kHasBias) {
      const float* bp = p.bias + my_col;
      if constexpr (kPairs == 2) {
        const float4 ba = ld_f32x4_nc(bp);
        b_vec.p[0] = make_float2(ba.x, ba.y);
        b_vec.p[1] = make_float2(ba.z, ba.w);
      } else {
        b_vec.p[0] = ld_f32x2_nc(bp);
      }
    }

    // Unified 8-row ring-buffer token loop (zero spills, <=64 regs = 32 warps/SM).
    const int32_t num_sub = (n_rows + kPrefetch - 1) >> 3;
    int32_t r_off = 0;
#pragma unroll 1
    for (int32_t b = 0; b < num_sub; ++b) {
#pragma unroll
      for (int i = 0; i < kPrefetch; ++i) {
        const int32_t ri = r_off + i;
        const FpVec<kPairs> cur = unpack_raw<kPairs>(q_buf[i]);
        q_buf[i] = load_qkv_raw_lt<kPairs, kQkvAlign>(xp, ri + kPrefetch, n_rows);
        xp += p.s_qkv_bytes;

        RawVec<kPairs> ow;
#pragma unroll
        for (int k = 0; k < kPairs; ++k) {
          float2 acc;
          if constexpr (kHasBias) {
            acc = fma_f32x2(h0.p[k], w0.p[k], b_vec.p[k]);
          } else {
            acc = mul_f32x2(h0.p[k], w0.p[k]);
          }
          acc = fma_f32x2(h1.p[k], w1.p[k], acc);
          acc = fma_f32x2(h2.p[k], w2.p[k], acc);
          acc = fma_f32x2(cur.p[k], w3.p[k], acc);
          if constexpr (kApplySilu) {
            acc = silu_f32x2(acc);
          }
          ow.w[k] = pack_bf16x2(acc);
        }
        h0 = h1;
        h1 = h2;
        h2 = cur;

        if (ri < n_rows) {
          store_out_raw<kPairs>(op, ow);
        }
        op += p.s_out_bytes;
      }
      r_off += kPrefetch;
    }

    // Epilogue: only chunk == 0 (iff end <= chunk_size) writes conv_state & optional checkpoint.
    if (end <= p.chunk_size) {
      const int32_t out_slot = __shfl_sync(0xffffffffu, ld_i32_l2(p.out_state_indices + seq), 0);
      int32_t ckpt_off = 0;
      int32_t ckpt_slot = 0;
      bool do_ckpt = false;
      if (p.has_ckpts != 0) {
        ckpt_off = __shfl_sync(0xffffffffu, ld_i32_l2(p.checkpoint_offsets + seq), 0);
        ckpt_slot = __shfl_sync(0xffffffffu, ld_i32_l2(p.checkpoint_state_indices + seq), 0);
        do_ckpt = (ckpt_slot > 0) && (ckpt_off > 0) && (ckpt_off <= seqlen);
      }
      const bool do_out = (out_slot > 0);
      if (do_ckpt || do_out) {
        uint32_t pid_e = 0u;
        uint32_t col_b_e = 0u;
        p.fdd_col.divmod(blockIdx.x, pid_e, col_b_e);
        const int32_t my_col_e =
            static_cast<int32_t>(col_b_e) * kBlockN + static_cast<int32_t>(threadIdx.x) * kElems;
        const int32_t seq_start_e = __shfl_sync(0xffffffffu, ld_i32_l2(p.cu_seqlens + seq), 0);
        const uint8_t* x_seq_e =
            p.qkv + int64_t(seq_start_e) * p.s_qkv_bytes + int64_t(my_col_e) * 2;
        uint8_t* cs_col_base = p.conv_state + int64_t(my_col_e) * p.s_dim_bytes;
        const bool need_init = (do_ckpt && ckpt_off < 3) || (do_out && seqlen < 3);

        if constexpr (kStateBf16) {
          RawVec<kPairs> it1 = zero_raw<kPairs>();
          RawVec<kPairs> it2 = zero_raw<kPairs>();
          if (need_init) {
            const int32_t in_s = __shfl_sync(0xffffffffu, ld_i32_l2(p.in_state_indices + seq), 0);
            uint32_t hi_s = 1u;
            if (p.use_has_init != 0) {
              hi_s = __shfl_sync(0xffffffffu, ld_u8_l2(p.has_initial_state + seq), 0);
            }
            if (in_s > 0 && hi_s != 0u) {
              const uint8_t* cs_in_s = cs_col_base + int64_t(in_s) * p.s_slot_bytes;
              it1 = load_state_tap_bf16_raw<kPairs>(cs_in_s, p.s_dim_bytes, p.s_tap_bytes, cs_vec_sd);
              it2 = load_state_tap_bf16_raw<kPairs>(
                  cs_in_s, p.s_dim_bytes, 2 * p.s_tap_bytes, cs_vec_sd);
            }
          }
          auto write_bf16_taps = [&](int32_t dst_slot, int32_t end_off) {
            RawVec<kPairs> n0, n1, n2;
            if (end_off >= 3) {
              n0 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 3) * p.s_qkv_bytes);
              n1 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 2) * p.s_qkv_bytes);
              n2 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 1) * p.s_qkv_bytes);
            } else if (end_off == 1) {
              n0 = it1;
              n1 = it2;
              n2 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e);
            } else {
              n0 = it2;
              n1 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e);
              n2 = load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + p.s_qkv_bytes);
            }
            store_state_3taps_bf16<kPairs>(
                cs_col_base + int64_t(dst_slot) * p.s_slot_bytes,
                p.s_dim_bytes,
                p.s_tap_bytes,
                cs_vec_sd,
                n0,
                n1,
                n2);
          };
          if (do_ckpt) write_bf16_taps(ckpt_slot, ckpt_off);
          if (do_out) write_bf16_taps(out_slot, seqlen);
        } else {
          FpVec<kPairs> fp1 = zero_fp<kPairs>();
          FpVec<kPairs> fp2 = zero_fp<kPairs>();
          if (need_init) {
            const int32_t in_s = __shfl_sync(0xffffffffu, ld_i32_l2(p.in_state_indices + seq), 0);
            uint32_t hi_s = 1u;
            if (p.use_has_init != 0) {
              hi_s = __shfl_sync(0xffffffffu, ld_u8_l2(p.has_initial_state + seq), 0);
            }
            if (in_s > 0 && hi_s != 0u) {
              const uint8_t* cs_in_s = cs_col_base + int64_t(in_s) * p.s_slot_bytes;
              fp1 = load_state_tap_fp32<kPairs>(cs_in_s, p.s_dim_bytes, p.s_tap_bytes, cs_vec_sd);
              fp2 = load_state_tap_fp32<kPairs>(
                  cs_in_s, p.s_dim_bytes, 2 * p.s_tap_bytes, cs_vec_sd);
            }
          }
          auto write_fp32_taps = [&](int32_t dst_slot, int32_t end_off) {
            FpVec<kPairs> p0, p1, p2;
            if (end_off >= 3) {
              p0 = unpack_raw<kPairs>(
                  load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 3) * p.s_qkv_bytes));
              p1 = unpack_raw<kPairs>(
                  load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 2) * p.s_qkv_bytes));
              p2 = unpack_raw<kPairs>(
                  load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + int64_t(end_off - 1) * p.s_qkv_bytes));
            } else if (end_off == 1) {
              p0 = fp1;
              p1 = fp2;
              p2 = unpack_raw<kPairs>(load_qkv_raw<kPairs, kQkvAlign>(x_seq_e));
            } else {
              p0 = fp2;
              p1 = unpack_raw<kPairs>(load_qkv_raw<kPairs, kQkvAlign>(x_seq_e));
              p2 = unpack_raw<kPairs>(load_qkv_raw<kPairs, kQkvAlign>(x_seq_e + p.s_qkv_bytes));
            }
            store_state_3taps_fp32<kPairs>(
                cs_col_base + int64_t(dst_slot) * p.s_slot_bytes,
                p.s_dim_bytes,
                p.s_tap_bytes,
                cs_vec_sd,
                p0,
                p1,
                p2);
          };
          if (do_ckpt) write_fp32_taps(ckpt_slot, ckpt_off);
          if (do_out) write_fp32_taps(out_slot, seqlen);
        }
      }
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Dispatch Helpers
// ---------------------------------------------------------------------------

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}
inline bool is_f32(const tvm::ffi::TensorView& t) {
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

template <int kPairs, int kQkvAlign, bool kAllowBias = true>
inline void launch_dispatch_silu(
    const Conv1dParams& p,
    uint32_t grid_x,
    cudaStream_t stream,
    bool apply_silu,
    bool has_bias) {
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(32u, 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;
  cfg.attrs = kUsePdl ? &pdl_attr : nullptr;
  cfg.numAttrs = kUsePdl ? 1u : 0u;

  if (apply_silu) {
    if constexpr (kAllowBias) {
      if (has_bias) {
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
            &cfg, kda_causal_conv1d_prefill_kernel<kPairs, true, true, kQkvAlign>, p));
        return;
      }
    }
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, kda_causal_conv1d_prefill_kernel<kPairs, true, false, kQkvAlign>, p));
  } else {
    if constexpr (kAllowBias) {
      if (has_bias) {
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
            &cfg, kda_causal_conv1d_prefill_kernel<kPairs, false, true, kQkvAlign>, p));
        return;
      }
    }
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, kda_causal_conv1d_prefill_kernel<kPairs, false, false, kQkvAlign>, p));
  }
}

void RunKdaCausalConv1dPrefill(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView conv_weight,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView conv_state,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView in_state_indices,
    tvm::ffi::TensorView out_state_indices,
    tvm::ffi::TensorView has_initial_state,
    tvm::ffi::TensorView checkpoint_offsets,
    tvm::ffi::TensorView checkpoint_state_indices,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_k,
    tvm::ffi::TensorView out_v,
    int32_t has_bias,
    int32_t apply_silu,
    int32_t use_has_init,
    int32_t has_ckpts) {
  TVM_FFI_ICHECK_EQ(qkv.device().device_type, kDLCUDA);
  const int dev_id = qkv.device().device_id;

  TVM_FFI_ICHECK_EQ(qkv.ndim(), 2);
  TVM_FFI_ICHECK(is_bf16(qkv) && qkv.stride(1) == 1);
  TVM_FFI_ICHECK(is_f32(conv_weight) && conv_weight.IsContiguous());
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK(is_bf16(conv_state));
  } else {
    TVM_FFI_ICHECK(is_f32(conv_state));
  }
  TVM_FFI_ICHECK(is_i32(cu_seqlens) && is_i32(in_state_indices) && is_i32(out_state_indices));
  TVM_FFI_ICHECK(is_bf16(out_q) && is_bf16(out_k) && is_bf16(out_v));
  if (has_bias != 0) TVM_FFI_ICHECK(is_f32(bias));
  if (use_has_init != 0) TVM_FFI_ICHECK(is_u8_or_bool(has_initial_state));
  if (has_ckpts != 0) {
    TVM_FFI_ICHECK(is_i32(checkpoint_offsets) && is_i32(checkpoint_state_indices));
  }

  const int32_t T = static_cast<int32_t>(qkv.size(0));
  const int32_t dim = static_cast<int32_t>(qkv.size(1));
  const int32_t d_proj = static_cast<int32_t>(out_q.size(1));
  const int32_t num_seqs = static_cast<int32_t>(cu_seqlens.size(0)) - 1;
  if (T <= 0 || num_seqs <= 0 || d_proj <= 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  int32_t search_steps = 0;
  int32_t search_stride = 1;
  int64_t limit = 1;
  while (limit < int64_t(num_seqs)) {
    ++search_steps;
    search_stride = static_cast<int32_t>(limit);
    limit *= 32;
  }

  const int64_t elem_cs_bytes = kStateBf16 ? 2 : 4;
  const int64_t s_qkv_bytes = qkv.stride(0) * 2;
  const int64_t s_out_bytes = int64_t(d_proj) * 2;
  const int64_t s_slot_bytes = conv_state.stride(0) * elem_cs_bytes;
  const int64_t s_dim_bytes = conv_state.stride(1) * elem_cs_bytes;
  const int64_t s_tap_bytes = conv_state.stride(2) * elem_cs_bytes;

  const uintptr_t base_qkv = reinterpret_cast<uintptr_t>(qkv.data_ptr());
  const uintptr_t base_cs = reinterpret_cast<uintptr_t>(conv_state.data_ptr());
  const bool is_sd_contig = (conv_state.stride(1) == 1);

  const bool qkv_align8 = ((base_qkv & 7u) == 0u) && (T <= 1 || ((s_qkv_bytes & 7) == 0));
  const bool qkv_align4 = ((base_qkv & 3u) == 0u) && (T <= 1 || ((s_qkv_bytes & 3) == 0));

  // Tile & chunk dispatch tuned for B300 (SM103, 148 SMs, 32 warps/SM, 126 MB L2):
  //   - Tiny T (<= 256, small batch): BLOCK_N=64 + CHUNK=8 maximizes SM spread.
  //   - Medium T (257..8192): BLOCK_N=128 + CHUNK=16 (T<=1024) or CHUNK=32 (1-2 exact waves).
  //   - Long T (> 8192): BLOCK_N=128 + CHUNK=16 keeps active working set <= 40 MB (L2/TLB hit -> 6.7 TB/s).
  const bool silu = (apply_silu != 0);
  const bool bias_flag = (has_bias != 0);
  const bool use_n128 =
      ((d_proj & 127) == 0) && (qkv_align8 || (qkv_align4 && !bias_flag)) && (T > 256 || num_seqs > 8);
  const int32_t block_n = use_n128 ? 128 : 64;
  const int32_t num_col_blocks = dim / block_n;

  int32_t log2_chunk = 4;  // 16
  if (!use_n128) {
    log2_chunk = (T <= 256) ? 3 : ((T <= 8192) ? 5 : 4);
  } else {
    log2_chunk = (T > 1024 && T <= 8192) ? 5 : 4;
  }

  const int32_t chunk_size = 1 << log2_chunk;
  const int32_t num_chunks_ub =
      (num_seqs == 1) ? ((T + chunk_size - 1) >> log2_chunk) : ((T >> log2_chunk) + num_seqs);
  const uint32_t total_work = static_cast<uint32_t>(num_chunks_ub) * static_cast<uint32_t>(num_col_blocks);

  const int64_t cs_align_mask = use_n128 ? (kStateBf16 ? 7 : 15) : (kStateBf16 ? 3 : 7);
  const int32_t cs_vec_sd =
      (is_sd_contig && ((base_cs & static_cast<uintptr_t>(cs_align_mask)) == 0u) &&
       ((s_slot_bytes & cs_align_mask) == 0) && ((s_tap_bytes & cs_align_mask) == 0))
          ? 1
          : 0;

  Conv1dParams params{};
  params.qkv = static_cast<const uint8_t*>(qkv.data_ptr());
  params.conv_weight = static_cast<const float*>(conv_weight.data_ptr());
  params.bias = (has_bias != 0) ? static_cast<const float*>(bias.data_ptr()) : nullptr;
  params.conv_state = static_cast<uint8_t*>(conv_state.data_ptr());
  params.cu_seqlens = static_cast<const int32_t*>(cu_seqlens.data_ptr());
  params.in_state_indices = static_cast<const int32_t*>(in_state_indices.data_ptr());
  params.out_state_indices = static_cast<const int32_t*>(out_state_indices.data_ptr());
  params.has_initial_state =
      (use_has_init != 0) ? static_cast<const uint8_t*>(has_initial_state.data_ptr()) : nullptr;
  params.checkpoint_offsets =
      (has_ckpts != 0) ? static_cast<const int32_t*>(checkpoint_offsets.data_ptr()) : nullptr;
  params.checkpoint_state_indices =
      (has_ckpts != 0) ? static_cast<const int32_t*>(checkpoint_state_indices.data_ptr()) : nullptr;
  params.out_q = static_cast<uint8_t*>(out_q.data_ptr());
  params.out_k = static_cast<uint8_t*>(out_k.data_ptr());
  params.out_v = static_cast<uint8_t*>(out_v.data_ptr());
  params.s_qkv_bytes = s_qkv_bytes;
  params.s_out_bytes = s_out_bytes;
  params.s_slot_bytes = s_slot_bytes;
  params.s_dim_bytes = s_dim_bytes;
  params.s_tap_bytes = s_tap_bytes;
  params.fdd_col = FastDivmod::make(static_cast<uint32_t>(num_col_blocks));
  params.d_proj = d_proj;
  params.num_seqs = num_seqs;
  params.search_steps = search_steps;
  params.search_stride = search_stride;
  params.log2_chunk = log2_chunk;
  params.chunk_size = chunk_size;
  params.cs_vec_sd = cs_vec_sd;
  params.use_has_init = use_has_init;
  params.has_ckpts = has_ckpts;

  if (use_n128) {
    if (qkv_align8) {
      launch_dispatch_silu<2, 2>(params, total_work, stream, silu, bias_flag);
    } else {
      // use_n128 with !qkv_align8 implies qkv_align4 && !bias_flag (0-spill 64-reg path).
      launch_dispatch_silu<2, 1, false>(params, total_work, stream, silu, false);
    }
  } else if (qkv_align4) {
    launch_dispatch_silu<1, 1>(params, total_work, stream, silu, bias_flag);
  } else {
    launch_dispatch_silu<1, 0>(params, total_work, stream, silu, bias_flag);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaCausalConv1dPrefill);
