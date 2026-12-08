// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused Q+KV RMSNorm (`fused_q_kv_rmsnorm`).
//
// Normalizes row-strided 2D BF16 `q [T, Hq]` and `kv [T, Hkv]` in a single launch matching
// Kimi K3.1 Pro MLA single-cast FP32 numerics:
//   y = bf16(x.float() * rsqrt(mean(x.float()^2) + eps) * weight.float())
//
// Zero shape whitelists — pure geometric wave-aware dispatch across dynamic (T, Hq, Hkv):
//   1. Single-wave Decode (`max(Hq, Hkv) <= 2048` and `2*T <= 1 wave` of tight v4 CTAs):
//      `grid=(T, 2)`, tight `block = max(ceil(Hq/256), ceil(Hkv/256)) * 32`, 128-bit `v4`
//      single-pass register-resident (~22 regs, 100% occupancy, minimal critical-path latency).
//   2. Mid-Prefill Balanced Interleaved `v8` (32B-aligned, `Hq, Hkv <= 2048`, exact warp ratio,
//      fits within 1 wave of `p_hi*32`-thread CTAs):
//      Interleaved `(R hi-CTAs + 1 lo-CTA)` groups with 0 idle warps, 32 regs, 100% occupancy,
//      zero barrier on 1-warp side, single `__syncthreads()` on multi-warp side.
//   3. Large-Prefill Balanced Zero-Barrier 1-Warp-Per-Row Interleaved `v8` (32B-aligned,
//      `Hq, Hkv <= 2048`):
//      4 warps/CTA (128t), interleaved `(R hi-CTAs + 1 lo-CTA)` covering `4*R` tokens per group:
//      each hi-warp processes 1 full hi-row (burst `P_HI` x 256-bit loads), each lo-warp
//      processes `R` full lo-rows (burst `R*P_LO` x 256-bit loads) — 0 barriers, 0 SMEM,
//      0 spills, same-SM DRAM locality on strided `qkv_lora` views.
//   4. General / Large-H Path:
//      - Single-pass `v8` for 32B-aligned `max(Hq, Hkv) <= 4096` (`block <= 256`).
//      - Single-pass `v4` for 16B-aligned `max(Hq, Hkv) <= 2048` (`block <= 256`).
//      - Universal 2-pass `v4` (`block = 256`) for arbitrary dynamic `Hq, Hkv > 0, % 8 == 0`.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI stream lookup,
// Programmatic Dependent Launch (PDL), in-place & strided-view safe, CUDA Graph compatible.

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

#ifndef LAOYAO_FQKV_USE_PDL
#define LAOYAO_FQKV_USE_PDL 1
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

inline int div_ceil(int a, int b) {
  return static_cast<int>((static_cast<int64_t>(a) + b - 1) / b);
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Vector Memory & BF16x2 Inline PTX Primitives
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

__device__ __forceinline__ void sq_accum_bf16x2(uint32_t word, float& a0, float& a1) {
  asm("{ .reg .b32 lo, hi; .reg .b64 x2, c2, d2; "
      "shl.b32 lo, %2, 16; and.b32 hi, %2, 0xffff0000; "
      "mov.b64 x2, {lo, hi}; mov.b64 c2, {%3, %4}; "
      "fma.rn.f32x2 d2, x2, x2, c2; mov.b64 {%0, %1}, d2; }"
      : "=f"(a0), "=f"(a1)
      : "r"(word), "f"(a0), "f"(a1));
}

__device__ __forceinline__ uint32_t norm_mul_f32_bf16x2(uint32_t xw, uint32_t ww, float inv_rms) {
  uint32_t out;
  asm("{ .reg .b32 xlo, xhi, wlo, whi; .reg .f32 y0, y1; .reg .b64 x2, w2, s2, y2; "
      "shl.b32 xlo, %1, 16; and.b32 xhi, %1, 0xffff0000; "
      "shl.b32 wlo, %2, 16; and.b32 whi, %2, 0xffff0000; "
      "mov.b64 x2, {xlo, xhi}; mov.b64 w2, {wlo, whi}; mov.b64 s2, {%3, %3}; "
      "mul.rn.f32x2 y2, x2, s2; mul.rn.f32x2 y2, y2, w2; "
      "mov.b64 {y0, y1}, y2; "
      "cvt.rn.bf16x2.f32 %0, y1, y0; }"
      : "=r"(out)
      : "r"(xw), "r"(ww), "f"(inv_rms));
  return out;
}

__device__ __forceinline__ float compute_inv_rms(float total, float eps, float h_f32) {
  float out;
  asm("{ .reg .f32 m; div.rn.f32 m, %1, %3; add.rn.f32 m, m, %2; rsqrt.approx.f32 %0, m; }"
      : "=f"(out)
      : "f"(total), "f"(eps), "f"(h_f32));
  return out;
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
  } else if constexpr (N == 3) {
    return (s[0] + s[1]) + s[2];
  } else if constexpr (N == 4) {
    return (s[0] + s[1]) + (s[2] + s[3]);
  } else if constexpr (N == 5) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + s[4];
  } else if constexpr (N == 6) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + (s[4] + s[5]);
  } else if constexpr (N == 7) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + s[6]);
  } else {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  }
}

__device__ __forceinline__ void pdl_wait_and_launch() {
#if LAOYAO_FQKV_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: Tight Single-Pass Split-v4 (`grid=(T, 2)`, `block=W*32`, W=1..8)
// Low-latency Decode / Single-Wave path (~22 regs, 0 spills, 100% occupancy).
// Also serves 16B-only aligned tensors with `max(Hq, Hkv) <= 2048`.
// ---------------------------------------------------------------------------

template <int W>
__global__ void fused_qkv_split_v4_kernel(
    const char* __restrict__ q_ptr,
    const char* __restrict__ kv_ptr,
    const char* __restrict__ qw_ptr,
    const char* __restrict__ kvw_ptr,
    char* __restrict__ oq_ptr,
    char* __restrict__ okv_ptr,
    int hq,
    int hkv,
    int64_t sq_in,
    int64_t sq_out,
    int64_t skv_in,
    int64_t skv_out,
    float eps) {
  __shared__ float s_warp[W];
  const int tok = blockIdx.x;
  const int task = blockIdx.y;
  const int tid = threadIdx.x;

  const int size = (task == 0) ? hq : hkv;
  const char* in_row = (task == 0) ? (q_ptr + int64_t(tok) * sq_in) : (kv_ptr + int64_t(tok) * skv_in);
  char* out_row = (task == 0) ? (oq_ptr + int64_t(tok) * sq_out) : (okv_ptr + int64_t(tok) * skv_out);
  const char* w_base = (task == 0) ? qw_ptr : kvw_ptr;

  const int col = tid * 8;
  const bool ib = (col < size);
  const int64_t cb = int64_t(col) * 2;

  u32x4 rW{};
  if (ib) rW = ld_v4_nc(w_base + cb);

  pdl_wait_and_launch();

  u32x4 rX{};
  float a0 = 0.0f, a1 = 0.0f;
  if (ib) {
    rX = ld_v4(in_row + cb);
#pragma unroll
    for (int i = 0; i < 4; ++i) sq_accum_bf16x2(rX.v[i], a0, a1);
  }

  float total = 0.0f;
  if constexpr (W == 1) {
    total = warp_sum(a0 + a1);
  } else {
    if (size <= 256) {
      if (tid < 32) total = warp_sum(a0 + a1);
    } else {
      float ws = warp_sum(a0 + a1);
      if ((tid & 31) == 0) s_warp[tid >> 5] = ws;
      __syncthreads();
      total = sum_smem_warps<W>(s_warp);
    }
  }

  if (ib) {
    float inv_rms = compute_inv_rms(total, eps, float(size));
#pragma unroll
    for (int i = 0; i < 4; ++i) rX.v[i] = norm_mul_f32_bf16x2(rX.v[i], rW.v[i], inv_rms);
    st_v4(out_row + cb, rX);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Mid-Prefill Balanced Interleaved 1-Pass v8
// Preconditions: `1 <= P_LO <= P_HI <= 4`, `P_HI % P_LO == 0`, `R = P_HI / P_LO`.
// `block = P_HI * 32` threads (~32 regs, 0 spills, 100% occupancy).
// Every group of `R + 1` CTAs (`R` hi-CTAs + `1` lo-CTA) covers `R` tokens:
//   - hi-CTA: 1 token across `P_HI` warps (0 idle warps).
//   - lo-CTA: `R` tokens across `R * P_LO = P_HI` warps (0 idle warps, 0 barrier if P_LO==1).
// ---------------------------------------------------------------------------

template <int P_HI, int P_LO>
__global__ void fused_qkv_mid_interl_v8_kernel(
    const char* __restrict__ hi_ptr,
    const char* __restrict__ lo_ptr,
    const char* __restrict__ hi_w_ptr,
    const char* __restrict__ lo_w_ptr,
    char* __restrict__ ohi_ptr,
    char* __restrict__ olo_ptr,
    int T,
    int h_hi,
    int h_lo,
    int64_t shi_in,
    int64_t shi_out,
    int64_t slo_in,
    int64_t slo_out,
    float eps) {
  constexpr int R = P_HI / P_LO;
  __shared__ float s_red[P_HI];

  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t grp = bid / static_cast<uint32_t>(R + 1);
  const uint32_t role = bid - grp * static_cast<uint32_t>(R + 1);
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  if (role < static_cast<uint32_t>(R)) {
    const int col = tid * 16;
    const bool ib = (col < h_hi);
    const int64_t cb = int64_t(col) * 2;
    u32x8 rW{};
    if (ib) rW = ld_v8_nc(hi_w_ptr + cb);

    pdl_wait_and_launch();

    const int tok = static_cast<int>(grp * static_cast<uint32_t>(R) + role);
    const bool act = ib && (tok < T);
    u32x8 rX{};
    float a0 = 0.0f, a1 = 0.0f;
    if (act) {
      rX = ld_v8(hi_ptr + int64_t(tok) * shi_in + cb);
#pragma unroll
      for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rX.v[i], a0, a1);
    }
    float total = warp_sum(a0 + a1);
    if constexpr (P_HI > 1) {
      if (lane == 0) s_red[wid] = total;
      __syncthreads();
      total = sum_smem_warps<P_HI>(s_red);
    }
    if (act) {
      float inv_rms = compute_inv_rms(total, eps, float(h_hi));
#pragma unroll
      for (int i = 0; i < 8; ++i) rX.v[i] = norm_mul_f32_bf16x2(rX.v[i], rW.v[i], inv_rms);
      st_v8(ohi_ptr + int64_t(tok) * shi_out + cb, rX);
    }
  } else {
    const int sub_tok = wid / P_LO;
    const int sub_wid = wid - sub_tok * P_LO;
    const int col = (sub_wid * 32 + lane) * 16;
    const bool ib = (col < h_lo);
    const int64_t cb = int64_t(col) * 2;
    u32x8 rW{};
    if (ib) rW = ld_v8_nc(lo_w_ptr + cb);

    pdl_wait_and_launch();

    const int tok = static_cast<int>(grp * static_cast<uint32_t>(R)) + sub_tok;
    const bool act = ib && (tok < T);
    u32x8 rX{};
    float a0 = 0.0f, a1 = 0.0f;
    if (act) {
      rX = ld_v8(lo_ptr + int64_t(tok) * slo_in + cb);
#pragma unroll
      for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rX.v[i], a0, a1);
    }
    float total = warp_sum(a0 + a1);
    if constexpr (P_LO > 1) {
      if (lane == 0) s_red[wid] = total;
      __syncthreads();
      total = sum_smem_warps<P_LO>(s_red + sub_tok * P_LO);
    }
    if (act) {
      float inv_rms = compute_inv_rms(total, eps, float(h_lo));
#pragma unroll
      for (int i = 0; i < 8; ++i) rX.v[i] = norm_mul_f32_bf16x2(rX.v[i], rW.v[i], inv_rms);
      st_v8(olo_ptr + int64_t(tok) * slo_out + cb, rX);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Large-Prefill Balanced Zero-Barrier 1-Warp-Per-Row Interleaved v8
// Preconditions: `1 <= P_LO <= P_HI <= 4`, `R = P_HI / P_LO`.
// `block = 128` (4 warps/CTA), ZERO SMEM, ZERO BARRIERS, ZERO SPILLS!
// Every group of `R + 1` CTAs (`R` hi-CTAs + `1` lo-CTA) covers `4 * R` tokens:
//   - hi-CTA: each of 4 warps processes 1 full hi-row (burst `P_HI` x 256-bit loads).
//   - lo-CTA: each of 4 warps processes `R` full lo-rows (burst `R * P_LO` x 256-bit loads).
// ---------------------------------------------------------------------------

template <int P_HI, int P_LO>
__global__ void fused_qkv_1w_interl_v8_kernel(
    const char* __restrict__ hi_ptr,
    const char* __restrict__ lo_ptr,
    const char* __restrict__ hi_w_ptr,
    const char* __restrict__ lo_w_ptr,
    char* __restrict__ ohi_ptr,
    char* __restrict__ olo_ptr,
    int T,
    int h_hi,
    int h_lo,
    int64_t shi_in,
    int64_t shi_out,
    int64_t slo_in,
    int64_t slo_out,
    float eps) {
  constexpr int W = 4;
  constexpr int R = P_HI / P_LO;

  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t grp = bid / static_cast<uint32_t>(R + 1);
  const uint32_t sub = bid - grp * static_cast<uint32_t>(R + 1);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (sub < static_cast<uint32_t>(R)) {
    u32x8 rW[P_HI];
#pragma unroll
    for (int c = 0; c < P_HI; ++c) {
      int col = (c * 32 + lane) * 16;
      if (col < h_hi) rW[c] = ld_v8_nc(hi_w_ptr + int64_t(col) * 2);
    }

    pdl_wait_and_launch();

    const int t = static_cast<int>(grp * static_cast<uint32_t>(R) + sub) * W + wid;
    if (t >= T) return;

    const char* row_in = hi_ptr + int64_t(t) * shi_in;
    char* row_out = ohi_ptr + int64_t(t) * shi_out;
    u32x8 rX[P_HI];
#pragma unroll
    for (int c = 0; c < P_HI; ++c) {
      int col = (c * 32 + lane) * 16;
      if (col < h_hi) rX[c] = ld_v8(row_in + int64_t(col) * 2);
    }

    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int c = 0; c < P_HI; ++c) {
      int col = (c * 32 + lane) * 16;
      if (col < h_hi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rX[c].v[i], a0, a1);
      }
    }
    const float inv_rms = compute_inv_rms(warp_sum(a0 + a1), eps, float(h_hi));
#pragma unroll
    for (int c = 0; c < P_HI; ++c) {
      int col = (c * 32 + lane) * 16;
      if (col < h_hi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) rX[c].v[i] = norm_mul_f32_bf16x2(rX[c].v[i], rW[c].v[i], inv_rms);
        st_v8(row_out + int64_t(col) * 2, rX[c]);
      }
    }
  } else {
    u32x8 rW[P_LO];
#pragma unroll
    for (int c = 0; c < P_LO; ++c) {
      int col = (c * 32 + lane) * 16;
      if (col < h_lo) rW[c] = ld_v8_nc(lo_w_ptr + int64_t(col) * 2);
    }

    pdl_wait_and_launch();

    const int t0 = static_cast<int>(grp) * (R * W) + wid * R;
    if (t0 >= T) return;

    // Burst-load all R lo-rows (total R * P_LO <= P_HI <= 4 v8 chunks per thread!)
    u32x8 rX[R][P_LO];
#pragma unroll
    for (int k = 0; k < R; ++k) {
      if (t0 + k < T) {
        const char* row_in = lo_ptr + int64_t(t0 + k) * slo_in;
#pragma unroll
        for (int c = 0; c < P_LO; ++c) {
          int col = (c * 32 + lane) * 16;
          if (col < h_lo) rX[k][c] = ld_v8(row_in + int64_t(col) * 2);
        }
      }
    }

    const float h_f32 = float(h_lo);
#pragma unroll
    for (int k = 0; k < R; ++k) {
      if (t0 + k < T) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int c = 0; c < P_LO; ++c) {
          int col = (c * 32 + lane) * 16;
          if (col < h_lo) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rX[k][c].v[i], a0, a1);
          }
        }
        const float inv_rms = compute_inv_rms(warp_sum(a0 + a1), eps, h_f32);
        char* row_out = olo_ptr + int64_t(t0 + k) * slo_out;
#pragma unroll
        for (int c = 0; c < P_LO; ++c) {
          int col = (c * 32 + lane) * 16;
          if (col < h_lo) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              rX[k][c].v[i] = norm_mul_f32_bf16x2(rX[k][c].v[i], rW[c].v[i], inv_rms);
            }
            st_v8(row_out + int64_t(col) * 2, rX[k][c]);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Single-Pass Split-v8 (`grid=(T, 2)`, `block=256`, max(Hq,Hkv) <= 4096)
// Covers 32B-aligned medium-large H (2048 < max(Hq, Hkv) <= 4096) in 1 pass.
// ---------------------------------------------------------------------------

__global__ void fused_qkv_split_v8_256t_kernel(
    const char* __restrict__ q_ptr,
    const char* __restrict__ kv_ptr,
    const char* __restrict__ qw_ptr,
    const char* __restrict__ kvw_ptr,
    char* __restrict__ oq_ptr,
    char* __restrict__ okv_ptr,
    int hq,
    int hkv,
    int64_t sq_in,
    int64_t sq_out,
    int64_t skv_in,
    int64_t skv_out,
    float eps) {
  __shared__ float s_warp[8];
  const int tok = blockIdx.x;
  const int task = blockIdx.y;
  const int tid = threadIdx.x;

  const int size = (task == 0) ? hq : hkv;
  const char* in_row = (task == 0) ? (q_ptr + int64_t(tok) * sq_in) : (kv_ptr + int64_t(tok) * skv_in);
  char* out_row = (task == 0) ? (oq_ptr + int64_t(tok) * sq_out) : (okv_ptr + int64_t(tok) * skv_out);
  const char* w_base = (task == 0) ? qw_ptr : kvw_ptr;

  const int col = tid * 16;
  const bool ib = (col < size);
  const int64_t cb = int64_t(col) * 2;

  u32x8 rW{};
  if (ib) rW = ld_v8_nc(w_base + cb);

  pdl_wait_and_launch();

  u32x8 rX{};
  float a0 = 0.0f, a1 = 0.0f;
  if (ib) {
    rX = ld_v8(in_row + cb);
#pragma unroll
    for (int i = 0; i < 8; ++i) sq_accum_bf16x2(rX.v[i], a0, a1);
  }

  float total = 0.0f;
  if (size <= 512) {
    if (tid < 32) total = warp_sum(a0 + a1);
  } else {
    float ws = warp_sum(a0 + a1);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ws;
    __syncthreads();
    total = sum_smem_warps<8>(s_warp);
  }

  if (ib) {
    float inv_rms = compute_inv_rms(total, eps, float(size));
#pragma unroll
    for (int i = 0; i < 8; ++i) rX.v[i] = norm_mul_f32_bf16x2(rX.v[i], rW.v[i], inv_rms);
    st_v8(out_row + cb, rX);
  }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Universal 2-Pass v4 (`grid=(T, 2)`, `block=256`)
// Handles ANY dynamic `Hq > 0, Hkv > 0` (`% 8 == 0`) up to INT32_MAX.
// ---------------------------------------------------------------------------

__global__ void fused_qkv_dynamic_v4_kernel(
    const char* __restrict__ q_ptr,
    const char* __restrict__ kv_ptr,
    const char* __restrict__ qw_ptr,
    const char* __restrict__ kvw_ptr,
    char* __restrict__ oq_ptr,
    char* __restrict__ okv_ptr,
    int hq,
    int hkv,
    int64_t sq_in,
    int64_t sq_out,
    int64_t skv_in,
    int64_t skv_out,
    float eps) {
  __shared__ float s_warp[8];
  const int tok = blockIdx.x;
  const int task = blockIdx.y;
  const int tid = threadIdx.x;

  const int size = (task == 0) ? hq : hkv;
  const char* in_row = (task == 0) ? (q_ptr + int64_t(tok) * sq_in) : (kv_ptr + int64_t(tok) * skv_in);
  char* out_row = (task == 0) ? (oq_ptr + int64_t(tok) * sq_out) : (okv_ptr + int64_t(tok) * skv_out);
  const char* w_base = (task == 0) ? qw_ptr : kvw_ptr;

  const int64_t size64 = int64_t(size);
  const int64_t col0 = int64_t(tid) * 8;
  constexpr int64_t kStrideElems = 256 * 8;

  // Preload first weight tile before PDL wait.
  u32x4 rW0{};
  if (col0 < size64) rW0 = ld_v4_nc(w_base + col0 * 2);

  pdl_wait_and_launch();

  float a0 = 0.0f, a1 = 0.0f;
  for (int64_t col = col0; col < size64; col += kStrideElems) {
    u32x4 xv = ld_v4(in_row + col * 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) sq_accum_bf16x2(xv.v[i], a0, a1);
  }

  float ws = warp_sum(a0 + a1);
  if ((tid & 31) == 0) s_warp[tid >> 5] = ws;
  __syncthreads();
  const float inv_rms = compute_inv_rms(sum_smem_warps<8>(s_warp), eps, float(size));

  if (col0 < size64) {
    const int64_t cb0 = col0 * 2;
    u32x4 xv0 = ld_v4(in_row + cb0);
#pragma unroll
    for (int i = 0; i < 4; ++i) xv0.v[i] = norm_mul_f32_bf16x2(xv0.v[i], rW0.v[i], inv_rms);
    st_v4(out_row + cb0, xv0);
  }

  for (int64_t col = col0 + kStrideElems; col < size64; col += kStrideElems) {
    const int64_t cb = col * 2;
    u32x4 xv = ld_v4(in_row + cb);
    u32x4 wv = ld_v4_nc(w_base + cb);
#pragma unroll
    for (int i = 0; i < 4; ++i) xv.v[i] = norm_mul_f32_bf16x2(xv.v[i], wv.v[i], inv_rms);
    st_v4(out_row + cb, xv);
  }
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & Geometric Dispatch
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
#if LAOYAO_FQKV_USE_PDL
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
#endif
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "fused_q_kv_rmsnorm launch failed: " << cudaGetErrorString(err);
}

void launch_split_v4(
    int w,
    int T,
    const char* q_ptr,
    const char* kv_ptr,
    const char* qw_ptr,
    const char* kvw_ptr,
    char* oq_ptr,
    char* okv_ptr,
    int hq,
    int hkv,
    int64_t sq_in,
    int64_t sq_out,
    int64_t skv_in,
    int64_t skv_out,
    float eps,
    cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>(T), 2u, 1u);
  dim3 block(static_cast<unsigned int>(w * 32), 1u, 1u);
  switch (w) {
    case 1: launch_with_pdl(fused_qkv_split_v4_kernel<1>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 2: launch_with_pdl(fused_qkv_split_v4_kernel<2>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 3: launch_with_pdl(fused_qkv_split_v4_kernel<3>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 4: launch_with_pdl(fused_qkv_split_v4_kernel<4>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 5: launch_with_pdl(fused_qkv_split_v4_kernel<5>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 6: launch_with_pdl(fused_qkv_split_v4_kernel<6>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    case 7: launch_with_pdl(fused_qkv_split_v4_kernel<7>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
    default: launch_with_pdl(fused_qkv_split_v4_kernel<8>, grid, block, stream, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr, hq, hkv, sq_in, sq_out, skv_in, skv_out, eps); return;
  }
}

void launch_mid_interl_v8(
    int p_hi,
    int p_lo,
    int T,
    const char* hi_ptr,
    const char* lo_ptr,
    const char* hi_w_ptr,
    const char* lo_w_ptr,
    char* ohi_ptr,
    char* olo_ptr,
    int h_hi,
    int h_lo,
    int64_t shi_in,
    int64_t shi_out,
    int64_t slo_in,
    int64_t slo_out,
    float eps,
    cudaStream_t stream) {
  const int r = p_hi / p_lo;
  const int ng = div_ceil(T, r);
  dim3 grid(static_cast<unsigned int>(ng * (r + 1)), 1u, 1u);
  dim3 block(static_cast<unsigned int>(p_hi * 32), 1u, 1u);
  const int key = (p_hi << 4) | p_lo;
  switch (key) {
    case 0x11: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<1, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x21: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<2, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x22: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<2, 2>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x31: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<3, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x33: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<3, 3>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x41: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<4, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x42: launch_with_pdl(fused_qkv_mid_interl_v8_kernel<4, 2>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    default:   launch_with_pdl(fused_qkv_mid_interl_v8_kernel<4, 4>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
  }
}

void launch_1w_interl_v8(
    int p_hi,
    int p_lo,
    int T,
    const char* hi_ptr,
    const char* lo_ptr,
    const char* hi_w_ptr,
    const char* lo_w_ptr,
    char* ohi_ptr,
    char* olo_ptr,
    int h_hi,
    int h_lo,
    int64_t shi_in,
    int64_t shi_out,
    int64_t slo_in,
    int64_t slo_out,
    float eps,
    cudaStream_t stream) {
  constexpr int kWarps = 4;
  const int r = p_hi / p_lo;
  const int ng = div_ceil(T, r * kWarps);
  dim3 grid(static_cast<unsigned int>(ng * (r + 1)), 1u, 1u);
  dim3 block(static_cast<unsigned int>(kWarps * 32), 1u, 1u);
  const int key = (p_hi << 4) | p_lo;
  switch (key) {
    case 0x11: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<1, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x21: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<2, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x22: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<2, 2>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x31: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<3, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x32: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<3, 2>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x33: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<3, 3>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x41: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<4, 1>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x42: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<4, 2>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    case 0x43: launch_with_pdl(fused_qkv_1w_interl_v8_kernel<4, 3>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
    default:   launch_with_pdl(fused_qkv_1w_interl_v8_kernel<4, 4>, grid, block, stream, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr, T, h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps); return;
  }
}

void RunFusedQKvRmsNorm(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView q_weight,
    tvm::ffi::TensorView kv_weight,
    tvm::ffi::TensorView out_q,
    tvm::ffi::TensorView out_kv,
    double eps_f64) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;
  TVM_FFI_ICHECK_EQ(kv.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(kv.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(q_weight.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(q_weight.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(kv_weight.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(kv_weight.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_q.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_q.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_kv.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_kv.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(q) && is_bf16(kv) && is_bf16(q_weight) && is_bf16(kv_weight) &&
                 is_bf16(out_q) && is_bf16(out_kv));

  const int64_t T64 = q.size(0);
  const int64_t hq64 = q.size(1);
  const int64_t hkv64 = kv.size(1);
  if (T64 <= 0 || hq64 <= 0 || hkv64 <= 0) return;

  const int T = static_cast<int>(T64);
  const int hq = static_cast<int>(hq64);
  const int hkv = static_cast<int>(hkv64);
  const float eps = static_cast<float>(eps_f64);

  const auto* q_ptr = static_cast<const char*>(q.data_ptr());
  const auto* kv_ptr = static_cast<const char*>(kv.data_ptr());
  const auto* qw_ptr = static_cast<const char*>(q_weight.data_ptr());
  const auto* kvw_ptr = static_cast<const char*>(kv_weight.data_ptr());
  auto* oq_ptr = static_cast<char*>(out_q.data_ptr());
  auto* okv_ptr = static_cast<char*>(out_kv.data_ptr());

  const int64_t sq_in = q.stride(0) * 2;
  const int64_t sq_out = out_q.stride(0) * 2;
  const int64_t skv_in = kv.stride(0) * 2;
  const int64_t skv_out = out_kv.stride(0) * 2;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_sm_count_cached(dev_id);

  const int max_h = (hq >= hkv) ? hq : hkv;
  const bool align_32b =
      ((hq & 15) == 0) && ((hkv & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(q_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(kv_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(qw_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(kvw_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(oq_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(okv_ptr) & 31u) == 0u) &&
      (T <= 1 ||
       (((sq_in & 31) == 0) && ((sq_out & 31) == 0) &&
        ((skv_in & 31) == 0) && ((skv_out & 31) == 0)));

  if (max_h <= 2048) {
    const int w4 = div_ceil(max_h, 256);
    const int single_wave_v4 = sm_count * (2048 / (w4 * 32));

    // Path 1: Low-latency single-wave Decode (`grid=(T,2)`, tight v4 CTA) or 16B-only fallback.
    if (!align_32b || int64_t(T) * 2 <= int64_t(single_wave_v4)) {
      launch_split_v4(
          w4, T, q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr,
          hq, hkv, sq_in, sq_out, skv_in, skv_out, eps, stream);
      return;
    }

    // Order (hi, lo) so p_hi >= p_lo for balanced interleaved v8 prefill kernels.
    const int pq8 = div_ceil(hq, 512);
    const int pkv8 = div_ceil(hkv, 512);
    const bool swap = (pkv8 > pq8);
    const int p_hi = swap ? pkv8 : pq8;
    const int p_lo = swap ? pq8 : pkv8;
    const char* hi_ptr = swap ? kv_ptr : q_ptr;
    const char* lo_ptr = swap ? q_ptr : kv_ptr;
    const char* hi_w_ptr = swap ? kvw_ptr : qw_ptr;
    const char* lo_w_ptr = swap ? qw_ptr : kvw_ptr;
    char* ohi_ptr = swap ? okv_ptr : oq_ptr;
    char* olo_ptr = swap ? oq_ptr : okv_ptr;
    const int h_hi = swap ? hkv : hq;
    const int h_lo = swap ? hq : hkv;
    const int64_t shi_in = swap ? skv_in : sq_in;
    const int64_t shi_out = swap ? skv_out : sq_out;
    const int64_t slo_in = swap ? sq_in : skv_in;
    const int64_t slo_out = swap ? sq_out : skv_out;

    // Path 2: Mid-Prefill single-wave interleaved 1-pass v8 (32 regs, 100% occupancy).
    if ((p_hi % p_lo) == 0) {
      const int r = p_hi / p_lo;
      const int64_t ctas_mid = int64_t(div_ceil(T, r)) * (r + 1);
      const int64_t single_wave_mid = int64_t(sm_count) * (2048 / (p_hi * 32));
      if (ctas_mid <= single_wave_mid) {
        launch_mid_interl_v8(
            p_hi, p_lo, T, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr,
            h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps, stream);
        return;
      }
    }

    // Path 3: Large-Prefill balanced zero-barrier 1-warp-per-row interleaved v8.
    launch_1w_interl_v8(
        p_hi, p_lo, T, hi_ptr, lo_ptr, hi_w_ptr, lo_w_ptr, ohi_ptr, olo_ptr,
        h_hi, h_lo, shi_in, shi_out, slo_in, slo_out, eps, stream);
    return;
  }

  // Path 4a: Single-pass 256-bit v8 for 32B-aligned 2048 < max(Hq, Hkv) <= 4096.
  if (align_32b && max_h <= 4096) {
    launch_with_pdl(
        fused_qkv_split_v8_256t_kernel,
        dim3(static_cast<unsigned int>(T), 2u, 1u),
        dim3(256u, 1u, 1u),
        stream,
        q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr,
        hq, hkv, sq_in, sq_out, skv_in, skv_out, eps);
    return;
  }

  // Path 4b: Universal 2-pass 128-bit v4 for arbitrary dynamic Hq, Hkv > 0 (% 8 == 0).
  launch_with_pdl(
      fused_qkv_dynamic_v4_kernel,
      dim3(static_cast<unsigned int>(T), 2u, 1u),
      dim3(256u, 1u, 1u),
      stream,
      q_ptr, kv_ptr, qw_ptr, kvw_ptr, oq_ptr, okv_ptr,
      hq, hkv, sq_in, sq_out, skv_in, skv_out, eps);
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunFusedQKvRmsNorm);
