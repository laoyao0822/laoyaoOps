// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for KDA RecoverSSM Multi-Layer Commit:
//   `kda_recoverssm_commit`
//
// Commits all L KDA layers in 1 launch (fused DS fast path, `max_q <= 8`) or 2 PDL-chained launches:
//   1. Multi-layer 3-tap `conv_state` compaction (`BF16` or `FP32`, `SD` or `DS` layout):
//      - SD (`conv_dim_stride == 1`): 128-bit coalesced `compact_conv_sd_kernel`.
//      - DS (`conv_tap_stride == 1`, `max_q <= 8`, `W <= 10`): fused directly into
//        `commit_ssm_fast_kernel` via 1D TMA `cp.async.bulk` + `L2::evict_first`, overlapping
//        conv load underneath `prepare_chunk_256` + SSM fold and async conv store at CTA tail.
//      - DS (`max_q > 8` or `11 <= W <= max_ds_w`): 2-stage double-buffered TMA 1D
//        `compact_conv_ds_kernel` with `L2::evict_first` stores.
//      - General strided fallback: `compact_conv_general_kernel`.
//   2. Multi-layer closed-form `ssm_state` fold:
//        S_m = S_0 * diag(D_m) + sum_{t=0}^{m-1} u_t * (k_hat_t * P_t^{(m)})^T
//      with per-head L2-normalized keys, bounded or unbounded KDA gate, reverse-accumulated
//      suffix decays, and optional align-mode boundary snapshot write before final write.
//
// Architecture:
//   - Fast path (`max_q <= 8`): 256 threads/CTA (8 warps), 1 warp = 1 full 128-element state row,
//     4-row loop-interchanged streaming with bank-conflict-free SMEM `scaled` & uniform-broadcast
//     `u_smem`, concurrent warps 0..3 (`kg`/gate/norm/suffix) + warps 4..7 (`u` load), packed
//     SM100/SM103 `mul.rn.f32x2` / `fma.rn.f32x2`, and `cp.async.bulk.prefetch.L2.global` for BF16.
//   - General path (`max_q > 8`): single GMEM state read into 64 KiB FP32 SMEM accumulator with
//     chunked 8-token folds and exact single-round write(s), supporting arbitrary `commit_len <= max_q`.
//
// Compile-time specialization (2 AOT specs):
//   - LAOYAO_KDA_STATE_BF16=0 : FP32 ssm_state (`float4` 512B/warp coalesced streaming)
//   - LAOYAO_KDA_STATE_BF16=1 : BF16 ssm_state (`uint2` 256B/warp coalesced streaming + L2 bulk prefetch)
//
// 100% dynamic across arbitrary L >= 1, B >= 0, H >= 1, and arbitrary 0 <= commit_len <= max_q.
// 100% CUDA Graph safe (uses TVMFFIEnvGetStream, zero host sync, zero shape whitelists).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_KDA_STATE_BF16
#error "LAOYAO_KDA_STATE_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kStateBf16 = (LAOYAO_KDA_STATE_BF16 != 0);
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kPageElems = kHeadDim * kHeadDim;  // 16384
constexpr uint32_t kFastMaxQ = 8u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr float kL2NormEps = 1e-6f;

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX & Math Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger_secondary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void bar_sync_128() {
  asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ uint32_t to_shared_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared_u32(bar)), "r"(count) : "memory");
#else
  (void)bar;
  (void)count;
#endif
}

__device__ __forceinline__ void fence_barrier_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared_u32(bar)), "r"(bytes)
               : "memory");
#else
  (void)bar;
  (void)bytes;
#endif
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
      "}"
      ::"r"(to_shared_u32(bar)), "r"(parity)
      : "memory");
#else
  (void)bar;
  (void)parity;
#endif
}

__device__ __forceinline__ void fence_proxy_async_shared() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void bulk_load_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_shared_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared_u32(bar))
      : "memory");
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)bytes;
  (void)bar;
#endif
}

__device__ __forceinline__ void bulk_store_1d_evict_first(void* gmem_dst, const void* smem_src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n\t"
      ".reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, pol;\n\t"
      "}"
      ::"l"(gmem_dst), "r"(to_shared_u32(smem_src)), "r"(bytes)
      : "memory");
#else
  (void)gmem_dst;
  (void)smem_src;
  (void)bytes;
#endif
}

__device__ __forceinline__ void bulk_store_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void bulk_store_wait_read0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#endif
}

__device__ __forceinline__ void bulk_store_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ void prefetch_l2_bulk(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" : : "l"(ptr), "r"(bytes));
#else
  (void)ptr;
  (void)bytes;
#endif
}
#endif

__device__ __forceinline__ float fast_expf(float x) {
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

__device__ __forceinline__ float fast_sigmoidf(float x) {
  float out;
  asm("{\n\t"
      ".reg .f32 nx, t, e, d;\n\t"
      "neg.f32 nx, %1;\n\t"
      "mul.f32 t, nx, 0f3FB8AA3B;\n\t"
      "ex2.approx.ftz.f32 e, t;\n\t"
      "add.f32 d, e, 0f3F800000;\n\t"
      "rcp.approx.ftz.f32 %0, d;\n\t"
      "}"
      : "=f"(out)
      : "f"(x));
  return out;
}

template <bool kBounded>
__device__ __forceinline__ float compute_kda_decay(float raw_g, float dt_bias, float a, float lower_bound) {
  const float s = raw_g + dt_bias;
  float g;
  if constexpr (kBounded) {
    g = lower_bound * fast_sigmoidf(a * s);
  } else {
    const float sp = (s > 20.0f) ? s : log1pf(fast_expf(s));
    g = -a * sp;
  }
  return fast_expf(g);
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

#if LAOYAO_KDA_STATE_BF16
__device__ __forceinline__ float2 unpack_bf16x2(uint32_t word) {
  float2 res;
  asm("shl.b32 %0, %2, 16;\n\tand.b32 %1, %2, 0xffff0000;" : "=f"(res.x), "=f"(res.y) : "r"(word));
  return res;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float2 v) {
  uint32_t word;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(word) : "f"(v.x), "f"(v.y));
  return word;
}

__device__ __forceinline__ uint2 ld_global_u32x2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_u32x2(void* ptr, uint2 v) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" : : "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}
#else
__device__ __forceinline__ float4 ld_global_f32x4(const float* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_f32x4(float* ptr, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
#endif

__device__ __forceinline__ uint4 ld_global_u32x4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_u32x4(void* ptr, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// ---------------------------------------------------------------------------
// Request Target Collapse Helper (Exact `kda_recoverssm_commit_ref` Semantics)
// ---------------------------------------------------------------------------

struct CommitPlan {
  int32_t src_slot;
  int32_t rec;
  int32_t main_slot;
  int32_t main_len;
  int32_t bnd_slot;
  int32_t bnd_len;
  bool do_main;
  bool do_bnd;
};

template <bool kAlign>
__device__ __forceinline__ CommitPlan load_commit_plan(
    const int32_t* __restrict__ src_indices,
    const int32_t* __restrict__ dst_indices,
    const int32_t* __restrict__ record_rows,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ bnd_indices,
    const int32_t* __restrict__ bnd_lens,
    uint32_t req,
    uint32_t max_q) {
  CommitPlan p{};
  const int32_t n_commit = commit_lens[req];
  const int32_t src_slot = src_indices[req];
  const int32_t dst_slot = dst_indices[req];
  const int32_t rec = record_rows[req];

  p.src_slot = src_slot;
  p.rec = rec;
  const bool active = (n_commit > 0) && (src_slot > 0) && (rec >= 0);
  if (active && n_commit > static_cast<int32_t>(max_q)) {
    __trap();
  }
  p.do_main = active && (dst_slot > 0);
  p.main_slot = dst_slot;
  p.main_len = n_commit;
  p.do_bnd = false;
  p.bnd_slot = 0;
  p.bnd_len = 0;

  if constexpr (kAlign) {
    const int32_t b_slot = bnd_indices[req];
    const int32_t b_len = bnd_lens[req];
    const bool bnd_valid = active && (b_slot > 0) && (b_len > 0);
    if (bnd_valid && b_len > n_commit) {
      __trap();
    }
    if (p.do_main) {
      // When bnd_slot == dst_slot, final write overwrites boundary write cleanly.
      if (bnd_valid && b_slot != dst_slot) {
        p.do_bnd = true;
        p.bnd_slot = b_slot;
        p.bnd_len = b_len;
      }
    } else if (bnd_valid) {
      // Final skipped (dst_slot <= 0) while boundary is active: write only boundary.
      p.do_main = true;
      p.main_slot = b_slot;
      p.main_len = b_len;
    }
  }
  return p;
}

// ---------------------------------------------------------------------------
// Kernel 1: Multi-Layer `conv_state` 3-Tap Compaction
// ---------------------------------------------------------------------------

template <typename ElemT>
__device__ __forceinline__ void store_ds_3_taps(ElemT* dst_d, ElemT t0, ElemT t1, ElemT t2) {
  if constexpr (sizeof(ElemT) == 2) {
    if ((reinterpret_cast<uintptr_t>(dst_d) & 3u) == 0u) {
      *reinterpret_cast<uint32_t*>(dst_d) = uint32_t(t0) | (uint32_t(t1) << 16);
      dst_d[2] = t2;
    } else {
      dst_d[0] = t0;
      dst_d[1] = t1;
      dst_d[2] = t2;
    }
  } else {
    dst_d[0] = t0;
    dst_d[1] = t1;
    dst_d[2] = t2;
  }
}

struct ConvCompactParams {
  const int64_t* conv_ptrs;
  const int64_t* conv_slot_strides;
  const int32_t* src_indices;
  const int32_t* dst_indices;
  const int32_t* record_rows;
  const int32_t* commit_lens;
  const int32_t* bnd_indices;
  const int32_t* bnd_lens;
  int64_t conv_dim_stride;
  int64_t conv_tap_stride;
  uint32_t conv_dim;
  uint32_t max_q;
};

// Vectorized SD compaction (`conv_dim_stride == 1`): 128-bit loads/stores along channel dim.
template <typename ElemT, bool kAlign>
__global__ void __launch_bounds__(256) compact_conv_sd_kernel(ConvCompactParams p) {
  pdl_wait_primary();

  const uint32_t req = blockIdx.y;
  const uint32_t layer = blockIdx.z;
  const CommitPlan plan = load_commit_plan<kAlign>(
      p.src_indices, p.dst_indices, p.record_rows, p.commit_lens, p.bnd_indices, p.bnd_lens, req, p.max_q);
  if (!plan.do_main) {
    pdl_trigger_secondary();
    return;
  }

  const bool do_bnd = kAlign && plan.do_bnd;
  const bool skip_main =
      (plan.main_slot == plan.src_slot) && (plan.main_len == 1) && (!do_bnd || plan.bnd_slot != plan.src_slot);
  if (!do_bnd && skip_main) {
    pdl_trigger_secondary();
    return;
  }

  constexpr uint32_t kVecElems = 16u / sizeof(ElemT);  // 8 for BF16, 4 for FP32
  const uint32_t d0 = (blockIdx.x * 256u + threadIdx.x) * kVecElems;
  const bool in_bounds = (d0 < p.conv_dim);

  auto* base = reinterpret_cast<ElemT*>(static_cast<uintptr_t>(p.conv_ptrs[layer]));
  const int64_t slot_stride = p.conv_slot_strides[layer];
  const int64_t tap_stride = p.conv_tap_stride;

  const ElemT* src_ptr = base + int64_t(plan.src_slot) * slot_stride + d0;
  ElemT* main_ptr = base + int64_t(plan.main_slot) * slot_stride + d0;
  ElemT* bnd_ptr = nullptr;
  if constexpr (kAlign) {
    if (plan.do_bnd) {
      bnd_ptr = base + int64_t(plan.bnd_slot) * slot_stride + d0;
    }
  }

  uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(main_ptr) |
      (static_cast<uintptr_t>(tap_stride) * sizeof(ElemT));
  if constexpr (kAlign) {
    if (plan.do_bnd) {
      align_mask |= reinterpret_cast<uintptr_t>(bnd_ptr);
    }
  }
  const bool aligned16 = ((align_mask & 15u) == 0u);

  if (aligned16) {
    uint4 m0{}, m1{}, m2{};
    uint4 b0{}, b1{}, b2{};
    if (in_bounds) {
      if (!skip_main) {
        const int64_t mo = int64_t(plan.main_len - 1) * tap_stride;
        m0 = ld_global_u32x4(src_ptr + mo);
        m1 = ld_global_u32x4(src_ptr + mo + tap_stride);
        m2 = ld_global_u32x4(src_ptr + mo + 2 * tap_stride);
      }
      if constexpr (kAlign) {
        if (do_bnd) {
          const int64_t bo = int64_t(plan.bnd_len - 1) * tap_stride;
          b0 = ld_global_u32x4(src_ptr + bo);
          b1 = ld_global_u32x4(src_ptr + bo + tap_stride);
          b2 = ld_global_u32x4(src_ptr + bo + 2 * tap_stride);
        }
      }
    }
    pdl_trigger_secondary();
    if (in_bounds) {
      if constexpr (kAlign) {
        if (do_bnd) {
          st_global_u32x4(bnd_ptr, b0);
          st_global_u32x4(bnd_ptr + tap_stride, b1);
          st_global_u32x4(bnd_ptr + 2 * tap_stride, b2);
        }
      }
      if (!skip_main) {
        st_global_u32x4(main_ptr, m0);
        st_global_u32x4(main_ptr + tap_stride, m1);
        st_global_u32x4(main_ptr + 2 * tap_stride, m2);
      }
    }
  } else {
    ElemT mf[3][kVecElems];
    ElemT mb[3][kVecElems];
    if (in_bounds) {
      if (!skip_main) {
        const int64_t mo = int64_t(plan.main_len - 1) * tap_stride;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
#pragma unroll
          for (uint32_t i = 0; i < kVecElems; ++i) {
            mf[tap][i] = src_ptr[mo + tap * tap_stride + i];
          }
        }
      }
      if constexpr (kAlign) {
        if (do_bnd) {
          const int64_t bo = int64_t(plan.bnd_len - 1) * tap_stride;
#pragma unroll
          for (int tap = 0; tap < 3; ++tap) {
#pragma unroll
            for (uint32_t i = 0; i < kVecElems; ++i) {
              mb[tap][i] = src_ptr[bo + tap * tap_stride + i];
            }
          }
        }
      }
    }
    pdl_trigger_secondary();
    if (in_bounds) {
      if constexpr (kAlign) {
        if (do_bnd) {
#pragma unroll
          for (int tap = 0; tap < 3; ++tap) {
#pragma unroll
            for (uint32_t i = 0; i < kVecElems; ++i) {
              bnd_ptr[tap * tap_stride + i] = mb[tap][i];
            }
          }
        }
      }
      if (!skip_main) {
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
#pragma unroll
          for (uint32_t i = 0; i < kVecElems; ++i) {
            main_ptr[tap * tap_stride + i] = mf[tap][i];
          }
        }
      }
    }
  }
}

// Vectorized DS compaction (`conv_tap_stride == 1`, `3 <= conv_dim_stride <= max_ds_w`):
// Variant 2C: Double-buffered TMA 1D `cp.async.bulk` GMEM<->SMEM with L2::evict_first stores
// for in-place `main_slot == src_slot` (and W==3), plus direct packed 3-tap stores for cold slots.
template <typename ElemT, bool kAlign>
__global__ void __launch_bounds__(256, 6) compact_conv_ds_kernel(ConvCompactParams p) {
  constexpr uint32_t kStageBytes = 8192u;
  __shared__ alignas(128) uint8_t smem_buf[2][kStageBytes];
  __shared__ alignas(8) uint64_t smem_bar[2];

  pdl_wait_primary();

  const uint32_t req = blockIdx.y;
  const uint32_t layer = blockIdx.z;
  const CommitPlan plan = load_commit_plan<kAlign>(
      p.src_indices, p.dst_indices, p.record_rows, p.commit_lens, p.bnd_indices, p.bnd_lens, req, p.max_q);
  if (!plan.do_main) {
    pdl_trigger_secondary();
    return;
  }

  const bool do_bnd = kAlign && plan.do_bnd;
  const bool main_is_src = (plan.main_slot == plan.src_slot);
  const bool skip_main = main_is_src && (plan.main_len == 1) && (!do_bnd || plan.bnd_slot != plan.src_slot);
  if (!do_bnd && skip_main) {
    pdl_trigger_secondary();
    return;
  }

  auto* base = reinterpret_cast<ElemT*>(static_cast<uintptr_t>(p.conv_ptrs[layer]));
  const int64_t slot_stride = p.conv_slot_strides[layer];
  const uint32_t W = static_cast<uint32_t>(p.conv_dim_stride);

  const ElemT* src_slot_ptr = base + int64_t(plan.src_slot) * slot_stride;
  ElemT* main_slot_ptr = base + int64_t(plan.main_slot) * slot_stride;
  ElemT* bnd_slot_ptr = do_bnd ? (base + int64_t(plan.bnd_slot) * slot_stride) : nullptr;

  const uint32_t mo = static_cast<uint32_t>(plan.main_len - 1);
  const uint32_t bo = do_bnd ? static_cast<uint32_t>(plan.bnd_len - 1) : 0u;

  const uint32_t row_bytes = W * static_cast<uint32_t>(sizeof(ElemT));
  const uint32_t d_tile =
      (384u * row_bytes <= kStageBytes) ? 384u : ((192u * row_bytes <= kStageBytes) ? 192u : 128u);
  const uint32_t tile_elems = d_tile * W;
  const uint32_t tile_bytes = tile_elems * static_cast<uint32_t>(sizeof(ElemT));
  const uint32_t num_tiles = p.conv_dim / d_tile;

  if (blockIdx.x >= num_tiles) {
    pdl_trigger_secondary();
    return;
  }
  const uint32_t n_iter = 1u + (num_tiles - 1u - blockIdx.x) / gridDim.x;
  const bool src_aligned16 = ((reinterpret_cast<uintptr_t>(src_slot_ptr) & 15u) == 0u);
  const bool main_bulk_ok =
      !skip_main && (main_is_src || W == 3u) && ((reinterpret_cast<uintptr_t>(main_slot_ptr) & 15u) == 0u);

  if (src_aligned16) {
    if (threadIdx.x == 0u) {
      mbar_init(&smem_bar[0], 1u);
      mbar_init(&smem_bar[1], 1u);
      fence_barrier_init();
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
      const uint64_t off0 = uint64_t(blockIdx.x) * tile_elems;
      mbar_arrive_expect_tx(&smem_bar[0], tile_bytes);
      bulk_load_1d(smem_buf[0], src_slot_ptr + off0, tile_bytes, &smem_bar[0]);
      if (n_iter > 1u) {
        const uint64_t off1 = uint64_t(blockIdx.x + gridDim.x) * tile_elems;
        mbar_arrive_expect_tx(&smem_bar[1], tile_bytes);
        bulk_load_1d(smem_buf[1], src_slot_ptr + off1, tile_bytes, &smem_bar[1]);
      }
    }

    for (uint32_t iter = 0u; iter < n_iter; ++iter) {
      const uint32_t stage = iter & 1u;
      const uint32_t phase = (iter >> 1u) & 1u;
      const uint32_t tile = blockIdx.x + iter * gridDim.x;
      const uint64_t off_elems = uint64_t(tile) * tile_elems;
      ElemT* buf = reinterpret_cast<ElemT*>(smem_buf[stage]);

      mbar_wait_cta(&smem_bar[stage], phase);

      if constexpr (kAlign) {
        if (do_bnd) {
          ElemT* bnd_base = bnd_slot_ptr + off_elems;
          for (uint32_t d = threadIdx.x; d < d_tile; d += 256u) {
            const ElemT* row = buf + d * W;
            store_ds_3_taps(bnd_base + d * W, row[bo], row[bo + 1u], row[bo + 2u]);
          }
        }
      }

      if (main_bulk_ok) {
        for (uint32_t d = threadIdx.x; d < d_tile; d += 256u) {
          ElemT* row = buf + d * W;
          const ElemT t0 = row[mo];
          const ElemT t1 = row[mo + 1u];
          const ElemT t2 = row[mo + 2u];
          row[0] = t0;
          row[1] = t1;
          row[2] = t2;
        }
        fence_proxy_async_shared();
        __syncthreads();
        if (iter + 1u == n_iter) {
          pdl_trigger_secondary();
        }
        if (threadIdx.x == 0u) {
          bulk_store_1d_evict_first(main_slot_ptr + off_elems, smem_buf[stage], tile_bytes);
          bulk_store_commit();
        }
      } else {
        if (iter + 1u == n_iter) {
          pdl_trigger_secondary();
        }
        if (!skip_main) {
          ElemT* main_base = main_slot_ptr + off_elems;
          for (uint32_t d = threadIdx.x; d < d_tile; d += 256u) {
            const ElemT* row = buf + d * W;
            store_ds_3_taps(main_base + d * W, row[mo], row[mo + 1u], row[mo + 2u]);
          }
        }
        __syncthreads();
      }

      if (iter + 2u < n_iter) {
        if (threadIdx.x == 0u) {
          if (main_bulk_ok) {
            bulk_store_wait_read0();
          }
          const uint64_t off_next = uint64_t(blockIdx.x + (iter + 2u) * gridDim.x) * tile_elems;
          mbar_arrive_expect_tx(&smem_bar[stage], tile_bytes);
          bulk_load_1d(smem_buf[stage], src_slot_ptr + off_next, tile_bytes, &smem_bar[stage]);
        }
      }
    }

    if (main_bulk_ok && threadIdx.x == 0u) {
      bulk_store_wait_all();
    }
    return;
  }

  // Unaligned DS scalar path (channels are disjoint, so 1-channel register buffering is exact)
  for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const uint32_t d0 = tile * d_tile;
    for (uint32_t d = threadIdx.x; d < d_tile; d += 256u) {
      const ElemT* src_d = src_slot_ptr + int64_t(d0 + d) * W;
      const ElemT f0 = src_d[mo];
      const ElemT f1 = src_d[mo + 1u];
      const ElemT f2 = src_d[mo + 2u];
      ElemT b0{}, b1{}, b2{};
      if constexpr (kAlign) {
        if (do_bnd) {
          b0 = src_d[bo];
          b1 = src_d[bo + 1u];
          b2 = src_d[bo + 2u];
        }
      }
      if constexpr (kAlign) {
        if (do_bnd) {
          store_ds_3_taps(bnd_slot_ptr + int64_t(d0 + d) * W, b0, b1, b2);
        }
      }
      if (!skip_main) {
        store_ds_3_taps(main_slot_ptr + int64_t(d0 + d) * W, f0, f1, f2);
      }
    }
  }
  pdl_trigger_secondary();
}

// General compaction (`conv_dim_stride != 1` and non-DS or wide DS):
// 256 threads x 4 channels/thread = 1024 channels/CTA, full register buffering before writes.
template <typename ElemT, bool kAlign>
__global__ void __launch_bounds__(256) compact_conv_general_kernel(ConvCompactParams p) {
  pdl_wait_primary();

  const uint32_t req = blockIdx.y;
  const uint32_t layer = blockIdx.z;
  const CommitPlan plan = load_commit_plan<kAlign>(
      p.src_indices, p.dst_indices, p.record_rows, p.commit_lens, p.bnd_indices, p.bnd_lens, req, p.max_q);
  if (!plan.do_main) {
    pdl_trigger_secondary();
    return;
  }

  auto* base = reinterpret_cast<ElemT*>(static_cast<uintptr_t>(p.conv_ptrs[layer]));
  const int64_t slot_stride = p.conv_slot_strides[layer];
  const int64_t dim_stride = p.conv_dim_stride;
  const int64_t tap_stride = p.conv_tap_stride;

  const ElemT* src_slot_ptr = base + int64_t(plan.src_slot) * slot_stride;
  ElemT* main_slot_ptr = base + int64_t(plan.main_slot) * slot_stride;
  ElemT* bnd_slot_ptr = nullptr;
  if constexpr (kAlign) {
    if (plan.do_bnd) {
      bnd_slot_ptr = base + int64_t(plan.bnd_slot) * slot_stride;
    }
  }

  constexpr uint32_t kChansPerThread = 4u;
  const uint32_t d_base = blockIdx.x * (256u * kChansPerThread) + threadIdx.x;
  const int64_t mo = int64_t(plan.main_len - 1) * tap_stride;
  const int64_t bo = kAlign ? int64_t(plan.bnd_len - 1) * tap_stride : 0;

  ElemT mf[kChansPerThread][3];
  ElemT mb[kChansPerThread][3];

#pragma unroll
  for (uint32_t i = 0; i < kChansPerThread; ++i) {
    const uint32_t d = d_base + i * 256u;
    if (d < p.conv_dim) {
      const ElemT* src_d = src_slot_ptr + int64_t(d) * dim_stride;
      mf[i][0] = src_d[mo];
      mf[i][1] = src_d[mo + tap_stride];
      mf[i][2] = src_d[mo + 2 * tap_stride];
      if constexpr (kAlign) {
        if (plan.do_bnd) {
          mb[i][0] = src_d[bo];
          mb[i][1] = src_d[bo + tap_stride];
          mb[i][2] = src_d[bo + 2 * tap_stride];
        }
      }
    }
  }

  pdl_trigger_secondary();

#pragma unroll
  for (uint32_t i = 0; i < kChansPerThread; ++i) {
    const uint32_t d = d_base + i * 256u;
    if (d < p.conv_dim) {
      if constexpr (kAlign) {
        if (plan.do_bnd) {
          ElemT* bnd_d = bnd_slot_ptr + int64_t(d) * dim_stride;
          bnd_d[0] = mb[i][0];
          bnd_d[tap_stride] = mb[i][1];
          bnd_d[2 * tap_stride] = mb[i][2];
        }
      }
      ElemT* main_d = main_slot_ptr + int64_t(d) * dim_stride;
      main_d[0] = mf[i][0];
      main_d[tap_stride] = mf[i][1];
      main_d[2 * tap_stride] = mf[i][2];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Multi-Layer Closed-Form `ssm_state` Fold
// ---------------------------------------------------------------------------

enum ConvFuseMode : int {
  kConvNone = 0,
  kConvDsBf16 = 1,
  kConvDsFp32 = 2,
};

struct SsmCommitParams {
  const int64_t* conv_ptrs;
  const int64_t* conv_slot_strides;
  const int64_t* ssm_ptrs;
  const int64_t* ssm_slot_strides;
  const int64_t* u_ptrs;
  const int64_t* kg_ptrs;
  const float* a_logs;
  const float* dt_biases;
  const int32_t* src_indices;
  const int32_t* dst_indices;
  const int32_t* record_rows;
  const int32_t* commit_lens;
  const int32_t* bnd_indices;
  const int32_t* bnd_lens;
  int64_t conv_dim_stride;
  int64_t conv_tap_stride;
  float lower_bound;
  uint32_t num_heads;
  uint32_t max_q;
};

// Shared-memory setup helper: warps 0..3 build `scaled[0..len-1][128]` and `d_tot[128]`
// (and optional boundary `scaled_b`, `d_tot_b`), while warps 4..7 concurrently load
// `u_smem[0..len-1][128]`. All GMEM loads are hoisted back-to-back before shuffles/math.
template <bool kAlign, bool kBounded>
__device__ __forceinline__ void prepare_chunk_256(
    const float* __restrict__ u_head,
    const __nv_bfloat16* __restrict__ kg_head,
    float a,
    const float* __restrict__ dt_bias_head,
    float lower_bound,
    int32_t t_offset,
    int32_t chunk_len,
    bool do_bnd,
    int32_t bnd_len_in_chunk,
    float (*scaled)[128],
    float* d_tot,
    float (*scaled_b)[128],
    float* d_tot_b,
    float (*u_smem)[128],
    float (*norms)[4]) {
  const uint32_t tid = threadIdx.x;
  if (tid < 128u) {
    const uint32_t c = tid;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float bias = dt_bias_head[c];

    float kv[kFastMaxQ];
    float dec[kFastMaxQ];

#pragma unroll
    for (int t = 0; t < static_cast<int>(kFastMaxQ); ++t) {
      if (t < chunk_len) {
        const __nv_bfloat16* kg_t = kg_head + (t_offset + t) * 256;
        kv[t] = __bfloat162float(kg_t[c]);
        dec[t] = __bfloat162float(kg_t[128 + c]);
      }
    }

#pragma unroll
    for (int t = 0; t < static_cast<int>(kFastMaxQ); ++t) {
      if (t < chunk_len) {
        dec[t] = compute_kda_decay<kBounded>(dec[t], bias, a, lower_bound);

        float sq = kv[t] * kv[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        if (lane == 0u) {
          norms[t][warp] = sq;
        }
      }
    }

    bar_sync_128();

    float fd = 1.0f;
    float fd_b = 1.0f;
#pragma unroll
    for (int r = 0; r < static_cast<int>(kFastMaxQ); ++r) {
      const int t = static_cast<int>(kFastMaxQ) - 1 - r;
      if (t < chunk_len) {
        const float total = (norms[t][0] + norms[t][1]) + (norms[t][2] + norms[t][3]);
        const float kn = kv[t] * rsqrtf(total + kL2NormEps);
        scaled[t][c] = kn * fd;
        fd *= dec[t];
        if constexpr (kAlign) {
          if (do_bnd) {
            if (t < bnd_len_in_chunk) {
              scaled_b[t][c] = kn * fd_b;
              fd_b *= dec[t];
            } else {
              scaled_b[t][c] = 0.0f;
            }
          }
        }
      }
    }
    d_tot[c] = fd;
    if constexpr (kAlign) {
      if (do_bnd) {
        d_tot_b[c] = fd_b;
      }
    }
  } else {
    const uint32_t v = tid - 128u;
    float u_tmp[kFastMaxQ];
#pragma unroll
    for (int t = 0; t < static_cast<int>(kFastMaxQ); ++t) {
      if (t < chunk_len) {
        u_tmp[t] = u_head[(t_offset + t) * 128 + v];
      }
    }
#pragma unroll
    for (int t = 0; t < static_cast<int>(kFastMaxQ); ++t) {
      if (t < chunk_len) {
        u_smem[t][v] = u_tmp[t];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Fast Path (`max_q <= 8`, unified 1-warp-per-row 4-row streaming for FP32 & BF16)
// ---------------------------------------------------------------------------

template <bool kAlign, uint32_t kConvBufBytes>
struct SmemFast;

template <>
struct SmemFast<false, 0u> {
  alignas(16) float scaled[kFastMaxQ][128];
  alignas(16) float d_tot[128];
  alignas(16) float u_smem[kFastMaxQ][128];
  float norms[kFastMaxQ][4];
};

template <>
struct SmemFast<true, 0u> {
  alignas(16) float scaled[kFastMaxQ][128];
  alignas(16) float d_tot[128];
  alignas(16) float scaled_b[kFastMaxQ][128];
  alignas(16) float d_tot_b[128];
  alignas(16) float u_smem[kFastMaxQ][128];
  float norms[kFastMaxQ][4];
};

template <bool kAlign>
struct ConvPlanSmem;

template <>
struct ConvPlanSmem<false> {
  uint64_t src_addr;
  uint64_t main_addr;
  uint32_t mo;
  uint32_t flags;  // bit 0: tma_loaded, bit 2: main_bulk_ok, bit 3: skip_main
};

template <>
struct ConvPlanSmem<true> {
  int32_t src_slot;
  int32_t main_slot;
  int32_t main_len;
  int32_t bnd_slot;
  int32_t bnd_len;
  uint32_t flags;  // bit 0: tma_loaded, bit 1: do_bnd
};

template <uint32_t kConvBufBytes>
struct SmemFast<false, kConvBufBytes> {
  alignas(16) float scaled[kFastMaxQ][128];
  alignas(16) float d_tot[128];
  alignas(16) float u_smem[kFastMaxQ][128];
  float norms[kFastMaxQ][4];
  alignas(8) uint64_t conv_bar;
  alignas(8) ConvPlanSmem<false> conv_plan;
  alignas(128) uint8_t conv_buf[kConvBufBytes];
};

template <uint32_t kConvBufBytes>
struct SmemFast<true, kConvBufBytes> {
  alignas(16) float scaled[kFastMaxQ][128];
  alignas(16) float d_tot[128];
  alignas(16) float scaled_b[kFastMaxQ][128];
  alignas(16) float d_tot_b[128];
  alignas(16) float u_smem[kFastMaxQ][128];
  float norms[kFastMaxQ][4];
  alignas(8) uint64_t conv_bar;
  alignas(8) ConvPlanSmem<true> conv_plan;
  alignas(128) uint8_t conv_buf[kConvBufBytes];
};

template <typename ConvElemT, bool kAlign>
__device__ __forceinline__ void compact_conv_ds_head_finish(
    const SsmCommitParams& p,
    uint8_t* conv_buf,
    uint64_t* conv_bar,
    const volatile ConvPlanSmem<kAlign>* cplan) {
  constexpr uint32_t kHeadChans = 3u * kHeadDim;  // 384
  const uint32_t W = static_cast<uint32_t>(p.conv_dim_stride);
  const uint32_t slice_bytes = kHeadChans * W * static_cast<uint32_t>(sizeof(ConvElemT));
  const uint32_t flags = cplan->flags;

  bool do_bnd = false;
  bool skip_main = false;
  bool main_bulk_ok = false;
  uint32_t mo = 0u;
  uint32_t bo = 0u;
  const ConvElemT* src_ptr = nullptr;
  ConvElemT* main_ptr = nullptr;
  ConvElemT* bnd_ptr = nullptr;

  if constexpr (!kAlign) {
    skip_main = ((flags & 8u) != 0u);
    if (skip_main) {
      return;
    }
    main_bulk_ok = ((flags & 4u) != 0u);
    mo = cplan->mo;
    src_ptr = reinterpret_cast<const ConvElemT*>(static_cast<uintptr_t>(cplan->src_addr));
    main_ptr = reinterpret_cast<ConvElemT*>(static_cast<uintptr_t>(cplan->main_addr));
  } else {
    do_bnd = ((flags & 2u) != 0u);
    const int32_t src_slot = cplan->src_slot;
    const int32_t main_slot = cplan->main_slot;
    const int32_t main_len = cplan->main_len;
    const int32_t bnd_slot = cplan->bnd_slot;
    const int32_t bnd_len = cplan->bnd_len;
    const bool main_is_src = (main_slot == src_slot);
    skip_main = main_is_src && (main_len == 1) && (!do_bnd || bnd_slot != src_slot);
    if (!do_bnd && skip_main) {
      return;
    }
    const uint32_t head = blockIdx.x;
    const uint32_t layer = blockIdx.z;
    auto* base = reinterpret_cast<ConvElemT*>(static_cast<uintptr_t>(p.conv_ptrs[layer]));
    const int64_t slot_stride = p.conv_slot_strides[layer];
    const uint64_t head_off_elems = uint64_t(head) * kHeadChans * W;
    src_ptr = base + int64_t(src_slot) * slot_stride + head_off_elems;
    main_ptr = base + int64_t(main_slot) * slot_stride + head_off_elems;
    bnd_ptr = do_bnd ? (base + int64_t(bnd_slot) * slot_stride + head_off_elems) : nullptr;
    mo = static_cast<uint32_t>(main_len - 1);
    bo = do_bnd ? static_cast<uint32_t>(bnd_len - 1) : 0u;
    main_bulk_ok = !skip_main && (main_is_src || W == 3u) && ((reinterpret_cast<uintptr_t>(main_ptr) & 15u) == 0u);
  }

  if ((flags & 1u) != 0u) {
    mbar_wait_cta(conv_bar, 0u);
    auto* buf = reinterpret_cast<ConvElemT*>(conv_buf);
    if constexpr (kAlign) {
      if (do_bnd) {
        for (uint32_t d = threadIdx.x; d < kHeadChans; d += 256u) {
          const ConvElemT* row = buf + d * W;
          store_ds_3_taps(bnd_ptr + d * W, row[bo], row[bo + 1u], row[bo + 2u]);
        }
      }
    }
    if (main_bulk_ok) {
      for (uint32_t d = threadIdx.x; d < kHeadChans; d += 256u) {
        ConvElemT* row = buf + d * W;
        const ConvElemT t0 = row[mo];
        const ConvElemT t1 = row[mo + 1u];
        const ConvElemT t2 = row[mo + 2u];
        row[0] = t0;
        row[1] = t1;
        row[2] = t2;
      }
      fence_proxy_async_shared();
      __syncthreads();
      if (threadIdx.x == 0u) {
        bulk_store_1d_evict_first(main_ptr, conv_buf, slice_bytes);
        bulk_store_commit();
        bulk_store_wait_read0();
      }
    } else if (!skip_main) {
      for (uint32_t d = threadIdx.x; d < kHeadChans; d += 256u) {
        const ConvElemT* row = buf + d * W;
        store_ds_3_taps(main_ptr + d * W, row[mo], row[mo + 1u], row[mo + 2u]);
      }
    }
    return;
  }

  // Unaligned rare DS scalar path (channels are disjoint -> 1-channel buffering is exact)
  for (uint32_t d = threadIdx.x; d < kHeadChans; d += 256u) {
    const ConvElemT* src_d = src_ptr + int64_t(d) * W;
    const ConvElemT f0 = src_d[mo];
    const ConvElemT f1 = src_d[mo + 1u];
    const ConvElemT f2 = src_d[mo + 2u];
    ConvElemT b0{}, b1{}, b2{};
    if constexpr (kAlign) {
      if (do_bnd) {
        b0 = src_d[bo];
        b1 = src_d[bo + 1u];
        b2 = src_d[bo + 2u];
      }
    }
    if constexpr (kAlign) {
      if (do_bnd) {
        store_ds_3_taps(bnd_ptr + int64_t(d) * W, b0, b1, b2);
      }
    }
    if (!skip_main) {
      store_ds_3_taps(main_ptr + int64_t(d) * W, f0, f1, f2);
    }
  }
}

template <bool kAlign, bool kBounded, ConvFuseMode kConvMode = kConvNone>
__global__ void __launch_bounds__(256, kAlign ? 4 : 5) commit_ssm_fast_kernel(SsmCommitParams p) {
  constexpr bool kHasDsConv = (kConvMode == kConvDsBf16 || kConvMode == kConvDsFp32);
  constexpr uint32_t kConvBufBytes =
      (kConvMode == kConvDsBf16) ? 8192u : ((kConvMode == kConvDsFp32) ? 16384u : 0u);
  __shared__ SmemFast<kAlign, kConvBufBytes> smem;

  pdl_wait_primary();

  const uint32_t head = blockIdx.x;
  const uint32_t req = blockIdx.y;
  const uint32_t layer = blockIdx.z;

  const CommitPlan plan = load_commit_plan<kAlign>(
      p.src_indices, p.dst_indices, p.record_rows, p.commit_lens, p.bnd_indices, p.bnd_lens, req, p.max_q);
  if (!plan.do_main) {
    pdl_trigger_secondary();
    return;
  }

  constexpr uint64_t kElemBytes = kStateBf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  constexpr uint32_t kPageBytes = static_cast<uint32_t>(kPageElems * kElemBytes);
  const uint64_t state_base = static_cast<uint64_t>(p.ssm_ptrs[layer]);
  const uint64_t slot_bytes = static_cast<uint64_t>(p.ssm_slot_strides[layer]) * kElemBytes;
  const uint64_t head_bytes = static_cast<uint64_t>(head) * kPageBytes;
  const uint64_t src_head_addr = state_base + static_cast<uint64_t>(plan.src_slot) * slot_bytes + head_bytes;

  if (threadIdx.x == 0u) {
#if LAOYAO_KDA_STATE_BF16
    if ((src_head_addr & 15ull) == 0ull) {
      prefetch_l2_bulk(reinterpret_cast<const void*>(src_head_addr), kPageBytes);
    }
#endif
    if constexpr (kHasDsConv) {
      constexpr uint32_t kConvElemBytes = (kConvMode == kConvDsFp32) ? 4u : 2u;
      const bool do_bnd = kAlign && plan.do_bnd;
      const bool main_is_src = (plan.main_slot == plan.src_slot);
      const bool skip_main = main_is_src && (plan.main_len == 1) && (!do_bnd || plan.bnd_slot != plan.src_slot);
      if constexpr (!kAlign) {
        uint32_t flags = skip_main ? 8u : 0u;
        uint64_t src_conv_addr = 0ull;
        uint64_t main_conv_addr = 0ull;
        if (!skip_main) {
          const uint32_t W = static_cast<uint32_t>(p.conv_dim_stride);
          const uint64_t conv_base = static_cast<uint64_t>(p.conv_ptrs[layer]);
          const uint64_t conv_slot_bytes = static_cast<uint64_t>(p.conv_slot_strides[layer]) * kConvElemBytes;
          const uint32_t slice_bytes = (3u * kHeadDim) * W * kConvElemBytes;
          const uint64_t head_conv_bytes = uint64_t(head) * slice_bytes;
          src_conv_addr = conv_base + static_cast<uint64_t>(plan.src_slot) * conv_slot_bytes + head_conv_bytes;
          main_conv_addr = conv_base + static_cast<uint64_t>(plan.main_slot) * conv_slot_bytes + head_conv_bytes;
          if ((src_conv_addr & 15ull) == 0ull) {
            mbar_init(&smem.conv_bar, 1u);
            fence_barrier_init();
            mbar_arrive_expect_tx(&smem.conv_bar, slice_bytes);
            bulk_load_1d(smem.conv_buf, reinterpret_cast<const void*>(src_conv_addr), slice_bytes, &smem.conv_bar);
            flags |= 1u;
            if ((main_is_src || W == 3u) && ((main_conv_addr & 15ull) == 0ull)) {
              flags |= 4u;
            }
          }
        }
        smem.conv_plan.src_addr = src_conv_addr;
        smem.conv_plan.main_addr = main_conv_addr;
        smem.conv_plan.mo = static_cast<uint32_t>(plan.main_len - 1);
        smem.conv_plan.flags = flags;
      } else {
        uint32_t flags = do_bnd ? 2u : 0u;
        if (do_bnd || !skip_main) {
          const uint32_t W = static_cast<uint32_t>(p.conv_dim_stride);
          const uint64_t conv_base = static_cast<uint64_t>(p.conv_ptrs[layer]);
          const uint64_t conv_slot_bytes = static_cast<uint64_t>(p.conv_slot_strides[layer]) * kConvElemBytes;
          const uint32_t slice_bytes = (3u * kHeadDim) * W * kConvElemBytes;
          const uint64_t src_conv_addr =
              conv_base + static_cast<uint64_t>(plan.src_slot) * conv_slot_bytes + uint64_t(head) * slice_bytes;
          if ((src_conv_addr & 15ull) == 0ull) {
            mbar_init(&smem.conv_bar, 1u);
            fence_barrier_init();
            mbar_arrive_expect_tx(&smem.conv_bar, slice_bytes);
            bulk_load_1d(smem.conv_buf, reinterpret_cast<const void*>(src_conv_addr), slice_bytes, &smem.conv_bar);
            flags |= 1u;
          }
        }
        smem.conv_plan.src_slot = plan.src_slot;
        smem.conv_plan.main_slot = plan.main_slot;
        smem.conv_plan.main_len = plan.main_len;
        smem.conv_plan.bnd_slot = plan.bnd_slot;
        smem.conv_plan.bnd_len = plan.bnd_len;
        smem.conv_plan.flags = flags;
      }
    }
  }

  const int64_t lh = int64_t(layer) * p.num_heads + head;
  const int64_t rec_head = int64_t(plan.rec) * p.num_heads + head;
  const float* u_head =
      reinterpret_cast<const float*>(static_cast<uintptr_t>(p.u_ptrs[layer])) +
      rec_head * int64_t(p.max_q) * 128;
  const __nv_bfloat16* kg_head =
      reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(p.kg_ptrs[layer])) +
      rec_head * int64_t(p.max_q) * 256;

  const float a = (threadIdx.x < 128u) ? fast_expf(p.a_logs[lh]) : 0.0f;
  const float* dt_bias_head = p.dt_biases + lh * 128;

  float (*scaled_b_ptr)[128] = nullptr;
  float* d_tot_b_ptr = nullptr;
  if constexpr (kAlign) {
    scaled_b_ptr = smem.scaled_b;
    d_tot_b_ptr = smem.d_tot_b;
  }

  prepare_chunk_256<kAlign, kBounded>(
      u_head,
      kg_head,
      a,
      dt_bias_head,
      p.lower_bound,
      0,
      plan.main_len,
      plan.do_bnd,
      plan.bnd_len,
      smem.scaled,
      smem.d_tot,
      scaled_b_ptr,
      d_tot_b_ptr,
      smem.u_smem,
      smem.norms);

  __syncthreads();

  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t col = lane * 4u;

  const float4 dt4 = *reinterpret_cast<const float4*>(&smem.d_tot[col]);
  float4 dt4_b{};
  if constexpr (kAlign) {
    if (plan.do_bnd) {
      dt4_b = *reinterpret_cast<const float4*>(&smem.d_tot_b[col]);
    }
  }

  const uint64_t main_head_addr = state_base + static_cast<uint64_t>(plan.main_slot) * slot_bytes + head_bytes;
  const uint64_t bnd_head_addr =
      (kAlign && plan.do_bnd) ? (state_base + static_cast<uint64_t>(plan.bnd_slot) * slot_bytes + head_bytes) : 0ull;

  // Keep 4 rows in flight per warp (2 rows for FP32 align to maintain 0 spills at 64 regs).
  constexpr uint32_t kBatchRows = (kAlign && !kStateBf16) ? 2u : 4u;

#if !LAOYAO_KDA_STATE_BF16
  const auto* src_page = reinterpret_cast<const float*>(src_head_addr) + col;
  auto* main_page = reinterpret_cast<float*>(main_head_addr) + col;
  auto* bnd_page = (kAlign && plan.do_bnd) ? (reinterpret_cast<float*>(bnd_head_addr) + col) : nullptr;
#else
  const auto* src_page = reinterpret_cast<const uint32_t*>(src_head_addr) + lane * 2u;
  auto* main_page = reinterpret_cast<uint32_t*>(main_head_addr) + lane * 2u;
  auto* bnd_page = (kAlign && plan.do_bnd) ? (reinterpret_cast<uint32_t*>(bnd_head_addr) + lane * 2u) : nullptr;
#endif

#pragma unroll
  for (uint32_t pass = 0u; pass < 16u; pass += kBatchRows) {
#if !LAOYAO_KDA_STATE_BF16
    float4 s[kBatchRows];
#pragma unroll
    for (uint32_t k = 0u; k < kBatchRows; ++k) {
      const uint32_t row = (pass + k) * 8u + warp;
      s[k] = ld_global_f32x4(src_page + row * kHeadDim);
    }
#else
    uint2 w[kBatchRows];
#pragma unroll
    for (uint32_t k = 0u; k < kBatchRows; ++k) {
      const uint32_t row = (pass + k) * 8u + warp;
      w[k] = ld_global_u32x2(src_page + row * 64u);
    }
#endif

    if constexpr (kAlign) {
      if (plan.do_bnd) {
        float2 blo[kBatchRows], bhi[kBatchRows];
#pragma unroll
        for (uint32_t k = 0u; k < kBatchRows; ++k) {
#if !LAOYAO_KDA_STATE_BF16
          blo[k] = mul_f32x2(make_float2(s[k].x, s[k].y), make_float2(dt4_b.x, dt4_b.y));
          bhi[k] = mul_f32x2(make_float2(s[k].z, s[k].w), make_float2(dt4_b.z, dt4_b.w));
#else
          blo[k] = mul_f32x2(unpack_bf16x2(w[k].x), make_float2(dt4_b.x, dt4_b.y));
          bhi[k] = mul_f32x2(unpack_bf16x2(w[k].y), make_float2(dt4_b.z, dt4_b.w));
#endif
        }
        for (int t = 0; t < plan.bnd_len; ++t) {
          const float4 sb = *reinterpret_cast<const float4*>(&smem.scaled_b[t][col]);
          const float2 sblo = make_float2(sb.x, sb.y);
          const float2 sbhi = make_float2(sb.z, sb.w);
#pragma unroll
          for (uint32_t k = 0u; k < kBatchRows; ++k) {
            const float ut = smem.u_smem[t][(pass + k) * 8u + warp];
            const float2 u2 = make_float2(ut, ut);
            blo[k] = fma_f32x2(u2, sblo, blo[k]);
            bhi[k] = fma_f32x2(u2, sbhi, bhi[k]);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kBatchRows; ++k) {
          const uint32_t row = (pass + k) * 8u + warp;
#if !LAOYAO_KDA_STATE_BF16
          st_global_f32x4(bnd_page + row * kHeadDim, make_float4(blo[k].x, blo[k].y, bhi[k].x, bhi[k].y));
#else
          st_global_u32x2(bnd_page + row * 64u, uint2{pack_bf16x2(blo[k]), pack_bf16x2(bhi[k])});
#endif
        }
      }
    }

    float2 lo[kBatchRows], hi[kBatchRows];
#pragma unroll
    for (uint32_t k = 0u; k < kBatchRows; ++k) {
#if !LAOYAO_KDA_STATE_BF16
      lo[k] = mul_f32x2(make_float2(s[k].x, s[k].y), make_float2(dt4.x, dt4.y));
      hi[k] = mul_f32x2(make_float2(s[k].z, s[k].w), make_float2(dt4.z, dt4.w));
#else
      lo[k] = mul_f32x2(unpack_bf16x2(w[k].x), make_float2(dt4.x, dt4.y));
      hi[k] = mul_f32x2(unpack_bf16x2(w[k].y), make_float2(dt4.z, dt4.w));
#endif
    }
    for (int t = 0; t < plan.main_len; ++t) {
      const float4 sct = *reinterpret_cast<const float4*>(&smem.scaled[t][col]);
      const float2 sclo = make_float2(sct.x, sct.y);
      const float2 schi = make_float2(sct.z, sct.w);
#pragma unroll
      for (uint32_t k = 0u; k < kBatchRows; ++k) {
        const float ut = smem.u_smem[t][(pass + k) * 8u + warp];
        const float2 u2 = make_float2(ut, ut);
        lo[k] = fma_f32x2(u2, sclo, lo[k]);
        hi[k] = fma_f32x2(u2, schi, hi[k]);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kBatchRows; ++k) {
      const uint32_t row = (pass + k) * 8u + warp;
#if !LAOYAO_KDA_STATE_BF16
      st_global_f32x4(main_page + row * kHeadDim, make_float4(lo[k].x, lo[k].y, hi[k].x, hi[k].y));
#else
      st_global_u32x2(main_page + row * 64u, uint2{pack_bf16x2(lo[k]), pack_bf16x2(hi[k])});
#endif
    }
  }

  if constexpr (kConvMode == kConvDsBf16) {
    compact_conv_ds_head_finish<uint16_t, kAlign>(p, smem.conv_buf, &smem.conv_bar, &smem.conv_plan);
  } else if constexpr (kConvMode == kConvDsFp32) {
    compact_conv_ds_head_finish<float, kAlign>(p, smem.conv_buf, &smem.conv_bar, &smem.conv_plan);
  }
  pdl_trigger_secondary();
}

// ---------------------------------------------------------------------------
// General Arbitrary-Q Path (`max_q > 8`, both FP32 & BF16):
// Single GMEM read, full FP32 SMEM accumulator (73 KiB), chunked 8-token folds,
// exact single-round GMEM write(s). Zero upper bound on `commit_len` / `max_q`.
// ---------------------------------------------------------------------------

struct SmemGeneral {
  alignas(128) float state[kHeadDim][kHeadDim];  // 64 KiB
  alignas(16) float scaled[kFastMaxQ][128];      //  4 KiB
  alignas(16) float d_tot[128];                  // 512 B
  alignas(16) float u_smem[kFastMaxQ][128];      //  4 KiB
  float norms[kFastMaxQ][4];                     // 128 B
};

template <bool kAlign, bool kBounded>
__global__ void __launch_bounds__(256, 2) commit_ssm_general_kernel(SsmCommitParams p) {
  extern __shared__ uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SmemGeneral*>(smem_raw);

  pdl_wait_primary();

  const uint32_t head = blockIdx.x;
  const uint32_t req = blockIdx.y;
  const uint32_t layer = blockIdx.z;

  const CommitPlan plan = load_commit_plan<kAlign>(
      p.src_indices, p.dst_indices, p.record_rows, p.commit_lens, p.bnd_indices, p.bnd_lens, req, p.max_q);
  if (!plan.do_main) {
    pdl_trigger_secondary();
    return;
  }

  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t col4 = lane * 4u;

  constexpr uint64_t kElemBytes = kStateBf16 ? sizeof(__nv_bfloat16) : sizeof(float);
  const uint64_t state_base = static_cast<uint64_t>(p.ssm_ptrs[layer]);
  const uint64_t slot_bytes = static_cast<uint64_t>(p.ssm_slot_strides[layer]) * kElemBytes;
  const uint64_t head_bytes = static_cast<uint64_t>(head) * kPageElems * kElemBytes;

  auto page_ptr = [&](int32_t slot) -> uint64_t {
    return state_base + static_cast<uint64_t>(slot) * slot_bytes + head_bytes;
  };

  auto load_state_to_smem = [&](uint64_t gmem_addr) {
#if !LAOYAO_KDA_STATE_BF16
    const auto* src = reinterpret_cast<const float*>(gmem_addr) + col4;
#pragma unroll
    for (uint32_t pass = 0u; pass < 16u; ++pass) {
      const uint32_t row = pass * 8u + warp;
      *reinterpret_cast<float4*>(&smem.state[row][col4]) = ld_global_f32x4(src + row * kHeadDim);
    }
#else
    const auto* src = reinterpret_cast<const uint32_t*>(gmem_addr) + lane * 2u;
#pragma unroll
    for (uint32_t pass = 0u; pass < 16u; ++pass) {
      const uint32_t row = pass * 8u + warp;
      const uint2 w = ld_global_u32x2(src + row * 64u);
      const float2 f0 = unpack_bf16x2(w.x);
      const float2 f1 = unpack_bf16x2(w.y);
      *reinterpret_cast<float4*>(&smem.state[row][col4]) = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
#endif
  };

  auto store_smem_to_state = [&](uint64_t gmem_addr) {
#if !LAOYAO_KDA_STATE_BF16
    auto* dst = reinterpret_cast<float*>(gmem_addr) + col4;
#pragma unroll
    for (uint32_t pass = 0u; pass < 16u; ++pass) {
      const uint32_t row = pass * 8u + warp;
      st_global_f32x4(dst + row * kHeadDim, *reinterpret_cast<const float4*>(&smem.state[row][col4]));
    }
#else
    auto* dst = reinterpret_cast<uint32_t*>(gmem_addr) + lane * 2u;
#pragma unroll
    for (uint32_t pass = 0u; pass < 16u; ++pass) {
      const uint32_t row = pass * 8u + warp;
      const float4 s = *reinterpret_cast<const float4*>(&smem.state[row][col4]);
      st_global_u32x2(
          dst + row * 64u,
          uint2{pack_bf16x2(make_float2(s.x, s.y)), pack_bf16x2(make_float2(s.z, s.w))});
    }
#endif
  };

  load_state_to_smem(page_ptr(plan.src_slot));
  __syncthreads();

  const int64_t lh = int64_t(layer) * p.num_heads + head;
  const int64_t rec_head = int64_t(plan.rec) * p.num_heads + head;
  const float* u_head =
      reinterpret_cast<const float*>(static_cast<uintptr_t>(p.u_ptrs[layer])) +
      rec_head * int64_t(p.max_q) * 128;
  const __nv_bfloat16* kg_head =
      reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(p.kg_ptrs[layer])) +
      rec_head * int64_t(p.max_q) * 256;
  const float a = (threadIdx.x < 128u) ? fast_expf(p.a_logs[lh]) : 0.0f;
  const float* dt_bias_head = p.dt_biases + lh * 128;

  auto apply_range = [&](int32_t t_start, int32_t t_end) {
    for (int32_t c0 = t_start; c0 < t_end; c0 += static_cast<int32_t>(kFastMaxQ)) {
      const int32_t clen = (t_end - c0 < static_cast<int32_t>(kFastMaxQ))
                               ? (t_end - c0)
                               : static_cast<int32_t>(kFastMaxQ);
      prepare_chunk_256<false, kBounded>(
          u_head,
          kg_head,
          a,
          dt_bias_head,
          p.lower_bound,
          c0,
          clen,
          false,
          0,
          smem.scaled,
          smem.d_tot,
          nullptr,
          nullptr,
          smem.u_smem,
          smem.norms);
      __syncthreads();

      const float4 dt4 = *reinterpret_cast<const float4*>(&smem.d_tot[col4]);
#pragma unroll
      for (uint32_t pass = 0u; pass < 16u; pass += 4u) {
        float2 lo[4], hi[4];
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
          const uint32_t row = (pass + k) * 8u + warp;
          const float4 s_in = *reinterpret_cast<const float4*>(&smem.state[row][col4]);
          lo[k] = mul_f32x2(make_float2(s_in.x, s_in.y), make_float2(dt4.x, dt4.y));
          hi[k] = mul_f32x2(make_float2(s_in.z, s_in.w), make_float2(dt4.z, dt4.w));
        }
        for (int t = 0; t < clen; ++t) {
          const float4 sct = *reinterpret_cast<const float4*>(&smem.scaled[t][col4]);
          const float2 sclo = make_float2(sct.x, sct.y);
          const float2 schi = make_float2(sct.z, sct.w);
#pragma unroll
          for (uint32_t k = 0u; k < 4u; ++k) {
            const float ut = smem.u_smem[t][(pass + k) * 8u + warp];
            const float2 u2 = make_float2(ut, ut);
            lo[k] = fma_f32x2(u2, sclo, lo[k]);
            hi[k] = fma_f32x2(u2, schi, hi[k]);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
          const uint32_t row = (pass + k) * 8u + warp;
          *reinterpret_cast<float4*>(&smem.state[row][col4]) =
              make_float4(lo[k].x, lo[k].y, hi[k].x, hi[k].y);
        }
      }
      __syncthreads();
    }
  };

  if constexpr (kAlign) {
    if (plan.do_bnd) {
      apply_range(0, plan.bnd_len);
      store_smem_to_state(page_ptr(plan.bnd_slot));
      if (plan.main_len > plan.bnd_len) {
        apply_range(plan.bnd_len, plan.main_len);
      }
      store_smem_to_state(page_ptr(plan.main_slot));
      pdl_trigger_secondary();
      return;
    }
  }

  apply_range(0, plan.main_len);
  store_smem_to_state(page_ptr(plan.main_slot));
  pdl_trigger_secondary();
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

template <void (*KernelFn)(SsmCommitParams)>
inline void ensure_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <bool kAlign>
inline void launch_conv_compact(
    const ConvCompactParams& cp,
    uint32_t B,
    uint32_t L,
    bool conv_is_fp32,
    cudaStream_t stream,
    cudaLaunchAttribute* pdl_attr) {
  cudaLaunchConfig_t cfg{};
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;
  cfg.attrs = pdl_attr;
  cfg.numAttrs = 1;

  if (cp.conv_dim_stride == 1) {
    if (conv_is_fp32) {
      cfg.gridDim = dim3(div_ceil_u32(cp.conv_dim, 256u * 4u), B, L);
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_sd_kernel<float, kAlign>, cp));
    } else {
      cfg.gridDim = dim3(div_ceil_u32(cp.conv_dim, 256u * 8u), B, L);
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_sd_kernel<uint16_t, kAlign>, cp));
    }
  } else if (cp.conv_tap_stride == 1 && cp.conv_dim_stride >= 3 &&
             cp.conv_dim_stride <= (conv_is_fp32 ? 16 : 21)) {
    const uint32_t row_bytes = static_cast<uint32_t>(cp.conv_dim_stride) * (conv_is_fp32 ? 4u : 2u);
    const uint32_t d_tile =
        (384u * row_bytes <= 8192u) ? 384u : ((192u * row_bytes <= 8192u) ? 192u : 128u);
    const uint32_t num_tiles = cp.conv_dim / d_tile;
    const uint32_t bl = B * L;
    const uint32_t gx = (bl >= 592u) ? 1u : ((div_ceil_u32(592u, bl) < num_tiles) ? div_ceil_u32(592u, bl) : num_tiles);
    cfg.gridDim = dim3(gx, B, L);
    if (conv_is_fp32) {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_ds_kernel<float, kAlign>, cp));
    } else {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_ds_kernel<uint16_t, kAlign>, cp));
    }
  } else {
    cfg.gridDim = dim3(div_ceil_u32(cp.conv_dim, 256u * 4u), B, L);
    if (conv_is_fp32) {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_general_kernel<float, kAlign>, cp));
    } else {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, compact_conv_general_kernel<uint16_t, kAlign>, cp));
    }
  }
}

template <bool kAlign, bool kBounded>
inline void launch_ssm_commit(
    const SsmCommitParams& sp,
    uint32_t H,
    uint32_t B,
    uint32_t L,
    ConvFuseMode fuse_mode,
    int dev_id,
    cudaStream_t stream,
    cudaLaunchAttribute* pdl_attr) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(H, B, L);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.stream = stream;
  cfg.attrs = pdl_attr;
  cfg.numAttrs = 1;

  if (sp.max_q <= kFastMaxQ) {
    cfg.dynamicSmemBytes = 0u;
    switch (fuse_mode) {
      case kConvDsBf16:
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, commit_ssm_fast_kernel<kAlign, kBounded, kConvDsBf16>, sp));
        break;
      case kConvDsFp32:
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, commit_ssm_fast_kernel<kAlign, kBounded, kConvDsFp32>, sp));
        break;
      default:
        TVM_FFI_CHECK_CUDA_ERROR(
            cudaLaunchKernelEx(&cfg, commit_ssm_fast_kernel<kAlign, kBounded, kConvNone>, sp));
        break;
    }
  } else {
    constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(SmemGeneral));
    ensure_smem_configured<commit_ssm_general_kernel<kAlign, kBounded>>(dev_id, kSmemBytes);
    cfg.dynamicSmemBytes = kSmemBytes;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, commit_ssm_general_kernel<kAlign, kBounded>, sp));
  }
}

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_f32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

void RunKdaRecoverSsmCommit(
    tvm::ffi::TensorView conv_ptrs,
    tvm::ffi::TensorView conv_slot_strides_elems,
    tvm::ffi::TensorView ssm_ptrs,
    tvm::ffi::TensorView ssm_slot_strides_elems,
    tvm::ffi::TensorView u_ptrs,
    tvm::ffi::TensorView kg_ptrs,
    tvm::ffi::TensorView a_logs,
    tvm::ffi::TensorView dt_biases,
    tvm::ffi::TensorView src_state_indices,
    tvm::ffi::TensorView final_state_indices,
    tvm::ffi::TensorView record_rows,
    tvm::ffi::TensorView commit_lens,
    tvm::ffi::TensorView boundary_state_indices,
    tvm::ffi::TensorView boundary_recovery_lens,
    int64_t conv_dim_stride,
    int64_t conv_tap_stride,
    int32_t max_q,
    int32_t conv_is_fp32,
    int32_t has_boundary,
    int32_t use_lower_bound,
    double lower_bound) {
  TVM_FFI_ICHECK_EQ(a_logs.device().device_type, kDLCUDA);
  const int dev_id = a_logs.device().device_id;

  TVM_FFI_ICHECK_EQ(conv_ptrs.ndim(), 1);
  TVM_FFI_ICHECK_EQ(conv_slot_strides_elems.ndim(), 1);
  TVM_FFI_ICHECK_EQ(ssm_ptrs.ndim(), 1);
  TVM_FFI_ICHECK_EQ(ssm_slot_strides_elems.ndim(), 1);
  TVM_FFI_ICHECK_EQ(u_ptrs.ndim(), 1);
  TVM_FFI_ICHECK_EQ(kg_ptrs.ndim(), 1);
  TVM_FFI_ICHECK_EQ(a_logs.ndim(), 2);
  TVM_FFI_ICHECK_EQ(dt_biases.ndim(), 3);
  TVM_FFI_ICHECK_EQ(src_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(final_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(record_rows.ndim(), 1);
  TVM_FFI_ICHECK_EQ(commit_lens.ndim(), 1);
  TVM_FFI_ICHECK_EQ(boundary_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(boundary_recovery_lens.ndim(), 1);

  TVM_FFI_ICHECK(is_i64(conv_ptrs) && is_i64(conv_slot_strides_elems));
  TVM_FFI_ICHECK(is_i64(ssm_ptrs) && is_i64(ssm_slot_strides_elems));
  TVM_FFI_ICHECK(is_i64(u_ptrs) && is_i64(kg_ptrs));
  TVM_FFI_ICHECK(is_f32(a_logs) && is_f32(dt_biases));
  TVM_FFI_ICHECK(is_i32(src_state_indices) && is_i32(final_state_indices));
  TVM_FFI_ICHECK(is_i32(record_rows) && is_i32(commit_lens));
  TVM_FFI_ICHECK(is_i32(boundary_state_indices) && is_i32(boundary_recovery_lens));

  TVM_FFI_ICHECK(conv_ptrs.IsContiguous() && conv_slot_strides_elems.IsContiguous());
  TVM_FFI_ICHECK(ssm_ptrs.IsContiguous() && ssm_slot_strides_elems.IsContiguous());
  TVM_FFI_ICHECK(u_ptrs.IsContiguous() && kg_ptrs.IsContiguous());
  TVM_FFI_ICHECK(a_logs.IsContiguous() && dt_biases.IsContiguous());
  TVM_FFI_ICHECK(src_state_indices.IsContiguous() && final_state_indices.IsContiguous());
  TVM_FFI_ICHECK(record_rows.IsContiguous() && commit_lens.IsContiguous());
  TVM_FFI_ICHECK(boundary_state_indices.IsContiguous() && boundary_recovery_lens.IsContiguous());

  const int64_t L64 = a_logs.size(0);
  const int64_t H64 = a_logs.size(1);
  const int64_t B64 = commit_lens.size(0);

  TVM_FFI_ICHECK_GE(L64, 1);
  TVM_FFI_ICHECK_LE(L64, 65535);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_LE(B64, 65535);
  TVM_FFI_ICHECK_EQ(conv_ptrs.size(0), L64);
  TVM_FFI_ICHECK_EQ(conv_slot_strides_elems.size(0), L64);
  TVM_FFI_ICHECK_EQ(ssm_ptrs.size(0), L64);
  TVM_FFI_ICHECK_EQ(ssm_slot_strides_elems.size(0), L64);
  TVM_FFI_ICHECK_EQ(u_ptrs.size(0), L64);
  TVM_FFI_ICHECK_EQ(kg_ptrs.size(0), L64);
  TVM_FFI_ICHECK_EQ(dt_biases.size(0), L64);
  TVM_FFI_ICHECK_EQ(dt_biases.size(1), H64);
  TVM_FFI_ICHECK_EQ(dt_biases.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(src_state_indices.size(0), B64);
  TVM_FFI_ICHECK_EQ(final_state_indices.size(0), B64);
  TVM_FFI_ICHECK_EQ(record_rows.size(0), B64);
  if (has_boundary != 0) {
    TVM_FFI_ICHECK_EQ(boundary_state_indices.size(0), B64);
    TVM_FFI_ICHECK_EQ(boundary_recovery_lens.size(0), B64);
  }
  TVM_FFI_ICHECK_GE(conv_dim_stride, 1);
  TVM_FFI_ICHECK_GE(conv_tap_stride, 1);
  TVM_FFI_ICHECK_GE(max_q, 1);
  TVM_FFI_ICHECK(conv_is_fp32 == 0 || conv_is_fp32 == 1);
  TVM_FFI_ICHECK(has_boundary == 0 || has_boundary == 1);
  TVM_FFI_ICHECK(use_lower_bound == 0 || use_lower_bound == 1);

  if (B64 == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t L = static_cast<uint32_t>(L64);
  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t B = static_cast<uint32_t>(B64);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  ConvCompactParams cp{};
  cp.conv_ptrs = static_cast<const int64_t*>(conv_ptrs.data_ptr());
  cp.conv_slot_strides = static_cast<const int64_t*>(conv_slot_strides_elems.data_ptr());
  cp.src_indices = static_cast<const int32_t*>(src_state_indices.data_ptr());
  cp.dst_indices = static_cast<const int32_t*>(final_state_indices.data_ptr());
  cp.record_rows = static_cast<const int32_t*>(record_rows.data_ptr());
  cp.commit_lens = static_cast<const int32_t*>(commit_lens.data_ptr());
  cp.bnd_indices = static_cast<const int32_t*>(boundary_state_indices.data_ptr());
  cp.bnd_lens = static_cast<const int32_t*>(boundary_recovery_lens.data_ptr());
  cp.conv_dim_stride = conv_dim_stride;
  cp.conv_tap_stride = conv_tap_stride;
  cp.conv_dim = 3u * H * kHeadDim;
  cp.max_q = static_cast<uint32_t>(max_q);

  SsmCommitParams sp{};
  sp.conv_ptrs = static_cast<const int64_t*>(conv_ptrs.data_ptr());
  sp.conv_slot_strides = static_cast<const int64_t*>(conv_slot_strides_elems.data_ptr());
  sp.ssm_ptrs = static_cast<const int64_t*>(ssm_ptrs.data_ptr());
  sp.ssm_slot_strides = static_cast<const int64_t*>(ssm_slot_strides_elems.data_ptr());
  sp.u_ptrs = static_cast<const int64_t*>(u_ptrs.data_ptr());
  sp.kg_ptrs = static_cast<const int64_t*>(kg_ptrs.data_ptr());
  sp.a_logs = static_cast<const float*>(a_logs.data_ptr());
  sp.dt_biases = static_cast<const float*>(dt_biases.data_ptr());
  sp.src_indices = static_cast<const int32_t*>(src_state_indices.data_ptr());
  sp.dst_indices = static_cast<const int32_t*>(final_state_indices.data_ptr());
  sp.record_rows = static_cast<const int32_t*>(record_rows.data_ptr());
  sp.commit_lens = static_cast<const int32_t*>(commit_lens.data_ptr());
  sp.bnd_indices = static_cast<const int32_t*>(boundary_state_indices.data_ptr());
  sp.bnd_lens = static_cast<const int32_t*>(boundary_recovery_lens.data_ptr());
  sp.conv_dim_stride = conv_dim_stride;
  sp.conv_tap_stride = conv_tap_stride;
  sp.lower_bound = static_cast<float>(lower_bound);
  sp.num_heads = H;
  sp.max_q = static_cast<uint32_t>(max_q);

  const bool align = (has_boundary != 0);
  const bool bounded = (use_lower_bound != 0);
  const bool conv_fp32 = (conv_is_fp32 != 0);

  ConvFuseMode fuse_mode = kConvNone;
  if (sp.max_q <= kFastMaxQ) {
    if (conv_tap_stride == 1 && conv_dim_stride >= 3 && conv_dim_stride <= 10) {
      fuse_mode = conv_fp32 ? kConvDsFp32 : kConvDsBf16;
    }
  }

  if (align) {
    if (fuse_mode == kConvNone) {
      launch_conv_compact<true>(cp, B, L, conv_fp32, stream, &pdl_attr);
    }
    if (bounded) {
      launch_ssm_commit<true, true>(sp, H, B, L, fuse_mode, dev_id, stream, &pdl_attr);
    } else {
      launch_ssm_commit<true, false>(sp, H, B, L, fuse_mode, dev_id, stream, &pdl_attr);
    }
  } else {
    if (fuse_mode == kConvNone) {
      launch_conv_compact<false>(cp, B, L, conv_fp32, stream, &pdl_attr);
    }
    if (bounded) {
      launch_ssm_commit<false, true>(sp, H, B, L, fuse_mode, dev_id, stream, &pdl_attr);
    } else {
      launch_ssm_commit<false, false>(sp, H, B, L, fuse_mode, dev_id, stream, &pdl_attr);
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaRecoverSsmCommit);
