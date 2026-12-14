// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused Vision Patch Merge (`vision_patch_merge`).
//
// Fuses MoonViT3d `sd2_tpool` spatial gather-concat + temporal mean-pooling into a single
// CUDA-Graph-safe kernel launch:
//   - 2D `merge_idx [N_merged, S]` (`counts=None`): bit-exact BF16 spatial gather-concat
//       out[m, s*D : (s+1)*D] = x[merge_idx[m, s], :]
//   - 3D `merge_idx [N_merged, S, max_t]` (`counts` optional `[N_merged]` or `[N_merged, S]` int32):
//       c <= 0 -> 0.0 (BF16)
//       c == 1 -> bit-exact direct BF16 copy (skips FP32 conversion)
//       c >= 2 -> FP32 accumulation `sum_{ti=0..c-1} float(x[merge_idx[m, s, ti], d]) * (1.0f / c)`
//                 rounded RN to BF16.
//
// Blackwell SM100/SM103 optimizations:
//   - 256-bit `ld.global.nc.L1::no_allocate.L2::256B.v8.b32` / `st.global.v8.b32` (16 BF16 / thread)
//     when D % 16 == 0 and 32B-aligned; 128-bit `v4.b32` (8 BF16 / thread) for D % 8 == 0 or
//     16B-only alignment.
//   - Zero inter-thread sync (`__syncthreads` never needed), warp-uniform index & count loads.
//   - Primary MoonViT3d shape (`D = 1024, S = 4`): 64 threads (2 warps) per `(m, s)` slot,
//     4 slots per 256-thread CTA (1 full merged token per CTA for large batches; scales down to
//     1-2 slots/CTA on tiny batches to saturate all SMs).
//   - Dedicated tight-register pure-copy kernel (`REG:18..22`, 100% occupancy) for 2D image batches
//     and 2x frame-unrolled temporal-pool kernel (`REG:46..60`, `STACK:0 LOCAL:0`) for 3D video /
//     mixed batches with strict sequential FP32 accumulation order.
//   - Blackwell Programmatic Dependent Launch (PDL) via
//     `cudaLaunchAttributeProgrammaticStreamSerialization` +
//     `cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion`.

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

#ifndef LAOYAO_VPM_USE_PDL
#define LAOYAO_VPM_USE_PDL 1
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

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

inline int64_t div_ceil_i64(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// Branchless unsigned 32-bit exact integer division (Granlund-Montgomery).
struct FastDivU32 {
  uint32_t mul;
  uint32_t shift1;
  uint32_t shift2;

  static FastDivU32 make(uint32_t d) {
    if (d <= 1u) {
      return FastDivU32{0u, 0u, 0u};
    }
    const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(d - 1u));
    const uint64_t num = ((uint64_t(1) << l) - uint64_t(d)) << 32;
    const uint32_t m = static_cast<uint32_t>(num / d) + 1u;
    return FastDivU32{m, 1u, l - 1u};
  }

  __device__ __forceinline__ uint32_t div(uint32_t n) const {
    const uint32_t t = __umulhi(mul, n);
    return (t + ((n - t) >> shift1)) >> shift2;
  }
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Vector Memory, BF16x2 Arithmetic & PDL Primitives
// ---------------------------------------------------------------------------

struct alignas(32) u32x8 {
  uint32_t v[8];
};

struct alignas(16) u32x4 {
  uint32_t v[4];
};

template <bool UseV8>
struct VecTraits;

template <>
struct VecTraits<true> {
  using Type = u32x8;
};

template <>
struct VecTraits<false> {
  using Type = u32x4;
};

__device__ __forceinline__ u32x8 ld_v8(const void* ptr) {
  u32x8 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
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
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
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

template <bool UseV8>
__device__ __forceinline__ typename VecTraits<UseV8>::Type ld_vec(const void* ptr) {
  if constexpr (UseV8) {
    return ld_v8(ptr);
  } else {
    return ld_v4(ptr);
  }
}

template <bool UseV8>
__device__ __forceinline__ void st_vec(void* ptr, const typename VecTraits<UseV8>::Type& r) {
  if constexpr (UseV8) {
    st_v8(ptr, r);
  } else {
    st_v4(ptr, r);
  }
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t word, float& a0, float& a1) {
  a0 = __uint_as_float(word << 16);
  a1 = __uint_as_float(word & 0xffff0000u);
}

__device__ __forceinline__ void accum_bf16x2(uint32_t word, float& a0, float& a1) {
  asm("{ .reg .b32 lo, hi; .reg .b64 x2, c2, d2; "
      "shl.b32 lo, %2, 16; and.b32 hi, %2, 0xffff0000; "
      "mov.b64 x2, {lo, hi}; mov.b64 c2, {%3, %4}; "
      "add.rn.f32x2 d2, x2, c2; mov.b64 {%0, %1}, d2; }"
      : "=f"(a0), "=f"(a1)
      : "r"(word), "f"(a0), "f"(a1));
}

__device__ __forceinline__ uint32_t scale_pack_bf16x2(float a0, float a1, float inv_c) {
  uint32_t out;
  asm("{ .reg .b64 a2, s2, y2; .reg .f32 y0, y1; "
      "mov.b64 a2, {%1, %2}; mov.b64 s2, {%3, %3}; "
      "mul.rn.f32x2 y2, a2, s2; mov.b64 {y0, y1}, y2; "
      "cvt.rn.bf16x2.f32 %0, y1, y0; }"
      : "=r"(out)
      : "f"(a0), "f"(a1), "f"(inv_c));
  return out;
}

__device__ __forceinline__ void pdl_wait() {
#if LAOYAO_VPM_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if LAOYAO_VPM_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: Pure Spatial Gather-Concat (2D merge_idx or 3D max_t==1, counts==None)
// Bit-exact BF16 copy with zero FP32 accumulators (18-22 regs, 100% occupancy).
// ---------------------------------------------------------------------------

template <typename IdxT, bool UseV8, int GroupShift>
__global__ __launch_bounds__(256) void vision_patch_copy_kernel(
    const char* __restrict__ x_ptr,
    const IdxT* __restrict__ merge_idx_ptr,
    char* __restrict__ out_ptr,
    int64_t total_slots,
    int64_t row_bytes,
    int vec_cols) {
  constexpr int kGroupSize = 1 << GroupShift;
  constexpr int kVecBytes = UseV8 ? 32 : 16;
  using VecT = typename VecTraits<UseV8>::Type;

  const int slots_per_cta = static_cast<int>(blockDim.x) >> GroupShift;
  const int slot_in_cta = static_cast<int>(threadIdx.x) >> GroupShift;
  const int lane = static_cast<int>(threadIdx.x) & (kGroupSize - 1);
  const int64_t slot = static_cast<int64_t>(blockIdx.x) * slots_per_cta + slot_in_cta;

  pdl_wait();

  if (slot < total_slots) {
    const int64_t p = static_cast<int64_t>(__ldg(merge_idx_ptr + slot));
    const char* __restrict__ in_row = x_ptr + p * row_bytes;
    char* __restrict__ out_row = out_ptr + slot * row_bytes;

#pragma unroll 1
    for (int col = lane; col < vec_cols; col += kGroupSize) {
      const int64_t cb = static_cast<int64_t>(col) * kVecBytes;
      const VecT v = ld_vec<UseV8>(in_row + cb);
      st_vec<UseV8>(out_row + cb, v);
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Temporal Mean-Pool + Spatial Gather-Concat (3D merge_idx)
// Supports uniform counts=None (mode 0), per-token counts[m] (mode 1), and
// per-slot counts[m, s] (mode 2). Mixed c==0 (zero), c==1 (bit-exact copy),
// and c>=2 (FP32 accum + RN BF16) coexist warp-independently with 0 barriers.
// ---------------------------------------------------------------------------

template <typename IdxT, bool UseV8, int GroupShift>
__global__ __launch_bounds__(256, 4) void vision_patch_tpool_kernel(
    const char* __restrict__ x_ptr,
    const IdxT* __restrict__ merge_idx_ptr,
    const int32_t* __restrict__ counts_ptr,
    char* __restrict__ out_ptr,
    int64_t total_slots,
    int64_t row_bytes,
    int vec_cols,
    int max_t,
    int counts_mode,
    FastDivU32 s_div) {
  constexpr int kGroupSize = 1 << GroupShift;
  constexpr int kVecBytes = UseV8 ? 32 : 16;
  constexpr int kVecWords = UseV8 ? 8 : 4;
  constexpr int kElems = UseV8 ? 16 : 8;
  using VecT = typename VecTraits<UseV8>::Type;

  const int slots_per_cta = static_cast<int>(blockDim.x) >> GroupShift;
  const int slot_in_cta = static_cast<int>(threadIdx.x) >> GroupShift;
  const int lane = static_cast<int>(threadIdx.x) & (kGroupSize - 1);
  const int64_t slot = static_cast<int64_t>(blockIdx.x) * slots_per_cta + slot_in_cta;

  pdl_wait();

  if (slot < total_slots) {
    int c;
    if (counts_mode == 0) {
      c = max_t;
    } else if (counts_mode == 1) {
      c = __ldg(counts_ptr + s_div.div(static_cast<uint32_t>(slot)));
    } else {
      c = __ldg(counts_ptr + slot);
    }

    char* __restrict__ out_row = out_ptr + slot * row_bytes;

    if (c <= 0) {
      const VecT zero_v{};
#pragma unroll 1
      for (int col = lane; col < vec_cols; col += kGroupSize) {
        st_vec<UseV8>(out_row + static_cast<int64_t>(col) * kVecBytes, zero_v);
      }
    } else if (c == 1) {
      const int64_t p = static_cast<int64_t>(__ldg(merge_idx_ptr + slot * max_t));
      const char* __restrict__ in_row = x_ptr + p * row_bytes;
#pragma unroll 1
      for (int col = lane; col < vec_cols; col += kGroupSize) {
        const int64_t cb = static_cast<int64_t>(col) * kVecBytes;
        const VecT v = ld_vec<UseV8>(in_row + cb);
        st_vec<UseV8>(out_row + cb, v);
      }
    } else {
      const IdxT* __restrict__ idx_row = merge_idx_ptr + slot * max_t;
      const float inv_c = __fdiv_rn(1.0f, static_cast<float>(c));
#pragma unroll 1
      for (int col = lane; col < vec_cols; col += kGroupSize) {
        const int64_t cb = static_cast<int64_t>(col) * kVecBytes;
        float acc[kElems];

        const int64_t p0 = static_cast<int64_t>(__ldg(idx_row));
        const int64_t p1 = static_cast<int64_t>(__ldg(idx_row + 1));
        const VecT v0 = ld_vec<UseV8>(x_ptr + p0 * row_bytes + cb);
        const VecT v1 = ld_vec<UseV8>(x_ptr + p1 * row_bytes + cb);
#pragma unroll
        for (int i = 0; i < kVecWords; ++i) {
          unpack_bf16x2(v0.v[i], acc[2 * i], acc[2 * i + 1]);
        }
#pragma unroll
        for (int i = 0; i < kVecWords; ++i) {
          accum_bf16x2(v1.v[i], acc[2 * i], acc[2 * i + 1]);
        }

        int ti = 2;
#pragma unroll 1
        for (; ti + 1 < c; ti += 2) {
          const int64_t pa = static_cast<int64_t>(__ldg(idx_row + ti));
          const int64_t pb = static_cast<int64_t>(__ldg(idx_row + ti + 1));
          const VecT va = ld_vec<UseV8>(x_ptr + pa * row_bytes + cb);
          const VecT vb = ld_vec<UseV8>(x_ptr + pb * row_bytes + cb);
#pragma unroll
          for (int i = 0; i < kVecWords; ++i) {
            accum_bf16x2(va.v[i], acc[2 * i], acc[2 * i + 1]);
          }
#pragma unroll
          for (int i = 0; i < kVecWords; ++i) {
            accum_bf16x2(vb.v[i], acc[2 * i], acc[2 * i + 1]);
          }
        }
        if (ti < c) {
          const int64_t pa = static_cast<int64_t>(__ldg(idx_row + ti));
          const VecT va = ld_vec<UseV8>(x_ptr + pa * row_bytes + cb);
#pragma unroll
          for (int i = 0; i < kVecWords; ++i) {
            accum_bf16x2(va.v[i], acc[2 * i], acc[2 * i + 1]);
          }
        }

        VecT out_v;
#pragma unroll
        for (int i = 0; i < kVecWords; ++i) {
          out_v.v[i] = scale_pack_bf16x2(acc[2 * i], acc[2 * i + 1], inv_c);
        }
        st_vec<UseV8>(out_row + cb, out_v);
      }
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & TVM-FFI Entry Point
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
#if LAOYAO_VPM_USE_PDL
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
#endif
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "vision_patch_merge launch failed: " << cudaGetErrorString(err);
}

template <typename IdxT, bool UseV8, int GroupShift>
void dispatch_kernel(
    const char* x_ptr,
    const IdxT* merge_idx_ptr,
    const int32_t* counts_ptr,
    char* out_ptr,
    int64_t total_slots,
    int64_t row_bytes,
    int vec_cols,
    int max_t,
    int counts_mode,
    uint32_t S,
    int sm_count,
    cudaStream_t stream) {
  constexpr int kGroupSize = 1 << GroupShift;
  int slots_per_cta;
  if constexpr (GroupShift == 6) {
    if (total_slots <= static_cast<int64_t>(sm_count) * 4) {
      slots_per_cta = 1;
    } else if (total_slots <= static_cast<int64_t>(sm_count) * 16) {
      slots_per_cta = 2;
    } else {
      slots_per_cta = 4;
    }
  } else {
    if (total_slots <= static_cast<int64_t>(sm_count) * 8) {
      slots_per_cta = 2;
    } else if (total_slots <= static_cast<int64_t>(sm_count) * 32) {
      slots_per_cta = 4;
    } else {
      slots_per_cta = 8;
    }
  }

  const dim3 block(static_cast<unsigned int>(slots_per_cta * kGroupSize), 1u, 1u);
  const dim3 grid(static_cast<unsigned int>(div_ceil_i64(total_slots, slots_per_cta)), 1u, 1u);

  if (counts_mode == 0 && max_t == 1) {
    launch_with_pdl(
        vision_patch_copy_kernel<IdxT, UseV8, GroupShift>,
        grid, block, stream,
        x_ptr, merge_idx_ptr, out_ptr, total_slots, row_bytes, vec_cols);
  } else {
    const FastDivU32 s_div = FastDivU32::make(S);
    launch_with_pdl(
        vision_patch_tpool_kernel<IdxT, UseV8, GroupShift>,
        grid, block, stream,
        x_ptr, merge_idx_ptr, counts_ptr, out_ptr,
        total_slots, row_bytes, vec_cols, max_t, counts_mode, s_div);
  }
}

template <typename IdxT>
void dispatch_idx_type(
    const char* x_ptr,
    const IdxT* merge_idx_ptr,
    const int32_t* counts_ptr,
    char* out_ptr,
    int64_t total_slots,
    int64_t row_bytes,
    int D,
    bool use_v8,
    int max_t,
    int counts_mode,
    uint32_t S,
    int sm_count,
    cudaStream_t stream) {
  if (use_v8) {
    const int vec_cols = D >> 4;
    if ((vec_cols & 63) == 0) {
      dispatch_kernel<IdxT, true, 6>(
          x_ptr, merge_idx_ptr, counts_ptr, out_ptr,
          total_slots, row_bytes, vec_cols, max_t, counts_mode, S, sm_count, stream);
    } else {
      dispatch_kernel<IdxT, true, 5>(
          x_ptr, merge_idx_ptr, counts_ptr, out_ptr,
          total_slots, row_bytes, vec_cols, max_t, counts_mode, S, sm_count, stream);
    }
  } else {
    const int vec_cols = D >> 3;
    if ((vec_cols & 63) == 0) {
      dispatch_kernel<IdxT, false, 6>(
          x_ptr, merge_idx_ptr, counts_ptr, out_ptr,
          total_slots, row_bytes, vec_cols, max_t, counts_mode, S, sm_count, stream);
    } else {
      dispatch_kernel<IdxT, false, 5>(
          x_ptr, merge_idx_ptr, counts_ptr, out_ptr,
          total_slots, row_bytes, vec_cols, max_t, counts_mode, S, sm_count, stream);
    }
  }
}

void RunVisionPatchMerge(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView merge_idx,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView out,
    int64_t counts_mode_i64) {
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA);
  const int dev_id = x.device().device_id;
  TVM_FFI_ICHECK_EQ(merge_idx.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(merge_idx.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(x) && is_bf16(out));
  const bool idx_is_i32 = is_i32(merge_idx);
  const bool idx_is_i64 = is_i64(merge_idx);
  TVM_FFI_ICHECK(idx_is_i32 || idx_is_i64);

  const int counts_mode = static_cast<int>(counts_mode_i64);
  TVM_FFI_ICHECK(counts_mode >= 0 && counts_mode <= 2);

  TVM_FFI_ICHECK_EQ(x.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK(merge_idx.ndim() == 2 || merge_idx.ndim() == 3);

  const int64_t n_merged = merge_idx.size(0);
  const int64_t s64 = merge_idx.size(1);
  const int64_t max_t64 = (merge_idx.ndim() == 3) ? merge_idx.size(2) : 1;
  const int64_t d64 = x.size(1);

  TVM_FFI_ICHECK(s64 > 0 && max_t64 > 0 && d64 > 0 && (d64 & 7) == 0);
  TVM_FFI_ICHECK_EQ(out.size(0), n_merged);
  TVM_FFI_ICHECK_EQ(out.size(1), s64 * d64);

  const int32_t* counts_ptr = nullptr;
  if (counts_mode != 0) {
    TVM_FFI_ICHECK_EQ(counts.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(counts.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_i32(counts));
    if (counts_mode == 1) {
      TVM_FFI_ICHECK(counts.ndim() == 1 && counts.size(0) == n_merged);
    } else {
      TVM_FFI_ICHECK(counts.ndim() == 2 && counts.size(0) == n_merged && counts.size(1) == s64);
    }
    counts_ptr = static_cast<const int32_t*>(counts.data_ptr());
  }

  if (n_merged <= 0) return;

  const auto* x_ptr = static_cast<const char*>(x.data_ptr());
  auto* out_ptr = static_cast<char*>(out.data_ptr());
  const int D = static_cast<int>(d64);
  const int max_t = static_cast<int>(max_t64);
  const uint32_t S = static_cast<uint32_t>(s64);
  const int64_t total_slots = n_merged * s64;
  const int64_t row_bytes = d64 * 2;

  const bool use_v8 =
      ((D & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_ptr) & 31u) == 0u);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_sm_count_cached(dev_id);

  if (idx_is_i32) {
    dispatch_idx_type<int32_t>(
        x_ptr, static_cast<const int32_t*>(merge_idx.data_ptr()), counts_ptr, out_ptr,
        total_slots, row_bytes, D, use_v8, max_t, counts_mode, S, sm_count, stream);
  } else {
    dispatch_idx_type<int64_t>(
        x_ptr, static_cast<const int64_t*>(merge_idx.data_ptr()), counts_ptr, out_ptr,
        total_slots, row_bytes, D, use_v8, max_t, counts_mode, S, sm_count, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunVisionPatchMerge);
