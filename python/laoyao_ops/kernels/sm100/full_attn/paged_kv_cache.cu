// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for Standard GQA Paged KV Cache Insert:
//   - Mode 0 (`LAOYAO_PAGED_KV_MODE == 0`): `paged_kv_cache_insert[mode=copy]`
//       Zero-overhead paired K+V 256-bit/128-bit streaming paged copy.
//       Specialized D=64 (4 threads/head @ 256b) & D=128 (8 threads/head @ 256b) + general D%8==0.
//   - Mode 1 (`LAOYAO_PAGED_KV_MODE == 1`): `paged_kv_cache_insert[mode=fused]`
//       Single-launch paired K+V in-register fused K-RMSNorm (exact laoyao_ops.rmsnorm BF16 rounding)
//       + RoPE (NeoX & GPT-J interleaved, full & partial rotary_dim, BF16/FP32 cos_sin_cache)
//       + optional V scaling (`v_scale`) + paged KV cache insert.
//       Single pass over interleaved `[T, L, 2, H_kv, D]` HBM, zero SMEM & zero CTA barriers.
//
// Supports all 4 input layouts directly (zero Python view allocation):
//   - Single-layer separated `k [T, H_kv, D], v [T, H_kv, D]` (arbitrary strided qkv.split views)
//   - Single-layer merged `kv [T, 2, H_kv, D]`
//   - Multi-layer grouped separated `k [L, T, H_kv, D], v [L, T, H_kv, D]`
//   - Multi-layer grouped token-major merged `kv [T, L, 2, H_kv, D]`
// Supports unified `[num_blocks, 2, page_size, H_kv, D]` / `[L, num_blocks, 2, page_size, H_kv, D]`
// and separated `k_cache, v_cache`, explicit `block_stride`, `int32`/`int64` `slot_mapping`
// (`slot < 0` skips, `slot == 0` padding sink), and `pos < 0` RoPE skip.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI env stream, PDL-enabled,
// zero shape whitelists, and CUDA Graph safe.

#include <cuda.h>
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

#ifndef LAOYAO_PAGED_KV_MODE
#error "LAOYAO_PAGED_KV_MODE must be defined (0=copy, 1=fused)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

// ---------------------------------------------------------------------------
// Device & Host Utilities
// ---------------------------------------------------------------------------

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

#if LAOYAO_PAGED_KV_MODE == 1
inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}
#endif

struct FastDivU32 {
  uint32_t mul;
  uint32_t shift;
  uint32_t d;
};

inline FastDivU32 make_fast_div(uint32_t d) {
  FastDivU32 fd{};
  fd.d = d;
  if (d <= 1u) {
    fd.mul = 0u;
    fd.shift = 0u;
    return fd;
  }
  uint32_t shift = 0u;
  uint32_t tmp = d >> 1;
  while (tmp > 0u) {
    ++shift;
    tmp >>= 1;
  }
  fd.shift = shift;
  if ((d & (d - 1u)) == 0u) {
    fd.mul = 0u;
  } else {
    const uint64_t num = (1ull << (32u + shift)) + static_cast<uint64_t>(d) - 1ull;
    fd.mul = static_cast<uint32_t>(num / static_cast<uint64_t>(d));
  }
  return fd;
}

__device__ __forceinline__ uint32_t fast_div_u32(uint32_t n, const FastDivU32& fd) {
  return (fd.mul == 0u) ? (n >> fd.shift) : (__umulhi(n, fd.mul) >> fd.shift);
}

__device__ __forceinline__ void resolve_slot(
    int64_t slot, uint32_t page_size, const FastDivU32& page_fd, int64_t& blk, int64_t& tok_off) {
  if (page_fd.mul == 0u) {
    blk = slot >> page_fd.shift;
    tok_off = slot & static_cast<int64_t>(page_size - 1u);
  } else if (static_cast<uint64_t>(slot) < 0x80000000ull) {
    const uint32_t s32 = static_cast<uint32_t>(slot);
    const uint32_t b32 = fast_div_u32(s32, page_fd);
    blk = static_cast<int64_t>(b32);
    tok_off = static_cast<int64_t>(s32 - b32 * page_size);
  } else {
    const int64_t ps64 = static_cast<int64_t>(page_size);
    blk = slot / ps64;
    tok_off = slot - blk * ps64;
  }
}

__device__ __forceinline__ int64_t load_index(const void* ptr, int64_t idx, bool is_i64_flag) {
  if (is_i64_flag) {
    return __ldg(static_cast<const int64_t*>(ptr) + idx);
  }
  return static_cast<int64_t>(__ldg(static_cast<const int32_t*>(ptr) + idx));
}

// ---------------------------------------------------------------------------
// SM100 / SM103 PDL & Vector Memory Primitives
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

struct alignas(32) U32x8 {
  uint32_t u[8];
};

__device__ __forceinline__ uint4 ld_cs_u32x4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_u32x4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ U32x8 ld_cs_u32x8(const void* ptr) {
  U32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
        "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
      : "l"(ptr));
#else
  const uint4 lo = ld_cs_u32x4(ptr);
  const uint4 hi = ld_cs_u32x4(static_cast<const uint8_t*>(ptr) + 16);
  v.u[0] = lo.x; v.u[1] = lo.y; v.u[2] = lo.z; v.u[3] = lo.w;
  v.u[4] = hi.x; v.u[5] = hi.y; v.u[6] = hi.z; v.u[7] = hi.w;
#endif
  return v;
}

__device__ __forceinline__ void st_cs_u32x8(void* ptr, const U32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(v.u[0]), "r"(v.u[1]), "r"(v.u[2]), "r"(v.u[3]),
         "r"(v.u[4]), "r"(v.u[5]), "r"(v.u[6]), "r"(v.u[7])
      : "memory");
#else
  st_cs_u32x4(ptr, make_uint4(v.u[0], v.u[1], v.u[2], v.u[3]));
  st_cs_u32x4(static_cast<uint8_t*>(ptr) + 16, make_uint4(v.u[4], v.u[5], v.u[6], v.u[7]));
#endif
}

template <typename KernelFn, typename ParamsT>
inline void launch_pdl(
    KernelFn kernel_fn, dim3 grid, dim3 block, const ParamsT& params, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel_fn, params));
}

inline uint32_t select_block_threads(uint64_t total_threads, int sm_count) {
  const uint64_t sm = static_cast<uint64_t>(sm_count);
  if (total_threads <= sm * 64ull) return 32u;
  if (total_threads <= sm * 256ull) return 64u;
  if (total_threads <= sm * 512ull) return 128u;
  return 256u;
}

inline bool ptr_and_strides_aligned(
    const void* ptr,
    int64_t s0,
    int64_t s1,
    int64_t s2,
    int64_t s3,
    uintptr_t align_bytes) {
  const int64_t align_elems = static_cast<int64_t>(align_bytes >> 1);
  return ((reinterpret_cast<uintptr_t>(ptr) & (align_bytes - 1u)) == 0u) &&
         ((s0 & (align_elems - 1)) == 0) &&
         ((s1 & (align_elems - 1)) == 0) &&
         ((s2 & (align_elems - 1)) == 0) &&
         ((s3 & (align_elems - 1)) == 0);
}

// ---------------------------------------------------------------------------
// Shared Parameter Block Base & Direct Multi-Layout Descriptor Decoding
// ---------------------------------------------------------------------------

struct PagedKvBaseParams {
  const __nv_bfloat16* k_src;
  const __nv_bfloat16* v_src;
  __nv_bfloat16* k_dst;
  __nv_bfloat16* v_dst;
  const void* slot_mapping;

  int64_t k_src_l_stride;
  int64_t k_src_t_stride;
  int64_t k_src_h_stride;
  int64_t v_src_l_stride;
  int64_t v_src_t_stride;
  int64_t v_src_h_stride;

  int64_t k_dst_l_stride;
  int64_t k_dst_b_stride;
  int64_t k_dst_p_stride;
  int64_t k_dst_h_stride;
  int64_t v_dst_l_stride;
  int64_t v_dst_b_stride;
  int64_t v_dst_p_stride;
  int64_t v_dst_h_stride;

  int64_t slot_l_stride;
  int64_t slot_t_stride;

  uint64_t total_heads;  // L * T * H
  uint32_t L;
  uint32_t T;
  uint32_t H;
  uint32_t D;
  uint32_t page_size;
  FastDivU32 h_fd;
  FastDivU32 lt_fd;  // divisor = L (if token_major) or T (if layer_major)
  FastDivU32 page_fd;
  uint8_t token_major;
  uint8_t slot_is_i64;
};

__device__ __forceinline__ void decode_lth(
    uint64_t head_idx,
    const PagedKvBaseParams& p,
    int64_t& l,
    int64_t& t,
    int64_t& h) {
  if (p.total_heads < 0x80000000ull) {
    const uint32_t idx32 = static_cast<uint32_t>(head_idx);
    const uint32_t lt = fast_div_u32(idx32, p.h_fd);
    h = static_cast<int64_t>(idx32 - lt * p.H);
    if (p.L == 1u) {
      l = 0;
      t = static_cast<int64_t>(lt);
    } else if (p.token_major) {
      const uint32_t t32 = fast_div_u32(lt, p.lt_fd);
      t = static_cast<int64_t>(t32);
      l = static_cast<int64_t>(lt - t32 * p.L);
    } else {
      const uint32_t l32 = fast_div_u32(lt, p.lt_fd);
      l = static_cast<int64_t>(l32);
      t = static_cast<int64_t>(lt - l32 * p.T);
    }
  } else {
    const uint64_t H64 = static_cast<uint64_t>(p.H);
    const uint64_t lt = head_idx / H64;
    h = static_cast<int64_t>(head_idx - lt * H64);
    if (p.L == 1u) {
      l = 0;
      t = static_cast<int64_t>(lt);
    } else if (p.token_major) {
      const uint64_t L64 = static_cast<uint64_t>(p.L);
      const uint64_t t64 = lt / L64;
      t = static_cast<int64_t>(t64);
      l = static_cast<int64_t>(lt - t64 * L64);
    } else {
      const uint64_t T64 = static_cast<uint64_t>(p.T);
      const uint64_t l64 = lt / T64;
      l = static_cast<int64_t>(l64);
      t = static_cast<int64_t>(lt - l64 * T64);
    }
  }
}

inline int validate_and_fill_base(
    const tvm::ffi::TensorView& k_in,
    const tvm::ffi::TensorView& v_in,
    const tvm::ffi::TensorView& k_cache_in,
    const tvm::ffi::TensorView& v_cache_in,
    const tvm::ffi::TensorView& slot_mapping,
    int64_t block_stride_override,  // < 0 means use cache tensor's block-dim stride
    int32_t is_merged_in,
    int32_t is_unified_cache,
    PagedKvBaseParams& p,
    int64_t& num_blocks_out,
    bool& grouped_out) {
  TVM_FFI_ICHECK_EQ(k_in.device().device_type, kDLCUDA);
  const int dev_id = k_in.device().device_id;
  TVM_FFI_ICHECK_EQ(k_cache_in.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(k_cache_in.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(slot_mapping.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(slot_mapping.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(k_in) && is_bf16(k_cache_in));
  TVM_FFI_ICHECK(is_i32(slot_mapping) || is_i64(slot_mapping));

  // Decode input layout directly (zero temporary views)
  int64_t L64 = 1, T64 = 0, H64 = 0, D64 = 0;
  bool grouped = false;
  if (is_merged_in != 0) {
    if (k_in.ndim() == 4) {
      // Single-layer merged [T, 2, H_kv, D]
      grouped = false;
      L64 = 1;
      T64 = k_in.size(0);
      TVM_FFI_ICHECK_EQ(k_in.size(1), 2);
      H64 = k_in.size(2);
      D64 = k_in.size(3);
      TVM_FFI_ICHECK_EQ(k_in.stride(3), 1);
      TVM_FFI_ICHECK_GE(k_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(2), 0);
      const __nv_bfloat16* base = static_cast<const __nv_bfloat16*>(k_in.data_ptr());
      p.k_src = base;
      p.v_src = base + k_in.stride(1);
      p.k_src_l_stride = 0;
      p.k_src_t_stride = (T64 > 1) ? k_in.stride(0) : 0;
      p.k_src_h_stride = (H64 > 1) ? k_in.stride(2) : 0;
      p.v_src_l_stride = 0;
      p.v_src_t_stride = p.k_src_t_stride;
      p.v_src_h_stride = p.k_src_h_stride;
    } else {
      // Multi-layer grouped token-major merged [T, L, 2, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_in.ndim(), 5);
      grouped = true;
      T64 = k_in.size(0);
      L64 = k_in.size(1);
      TVM_FFI_ICHECK_EQ(k_in.size(2), 2);
      H64 = k_in.size(3);
      D64 = k_in.size(4);
      TVM_FFI_ICHECK_EQ(k_in.stride(4), 1);
      TVM_FFI_ICHECK_GE(k_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(3), 0);
      const __nv_bfloat16* base = static_cast<const __nv_bfloat16*>(k_in.data_ptr());
      p.k_src = base;
      p.v_src = base + k_in.stride(2);
      p.k_src_l_stride = (L64 > 1) ? k_in.stride(1) : 0;
      p.k_src_t_stride = (T64 > 1) ? k_in.stride(0) : 0;
      p.k_src_h_stride = (H64 > 1) ? k_in.stride(3) : 0;
      p.v_src_l_stride = p.k_src_l_stride;
      p.v_src_t_stride = p.k_src_t_stride;
      p.v_src_h_stride = p.k_src_h_stride;
    }
  } else {
    TVM_FFI_ICHECK_EQ(v_in.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(v_in.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(v_in));
    TVM_FFI_ICHECK_EQ(v_in.ndim(), k_in.ndim());
    if (k_in.ndim() == 3) {
      // Single-layer separated [T, H_kv, D]
      grouped = false;
      L64 = 1;
      T64 = k_in.size(0);
      H64 = k_in.size(1);
      D64 = k_in.size(2);
      TVM_FFI_ICHECK_EQ(v_in.size(0), T64);
      TVM_FFI_ICHECK_EQ(v_in.size(1), H64);
      TVM_FFI_ICHECK_EQ(v_in.size(2), D64);
      TVM_FFI_ICHECK_EQ(k_in.stride(2), 1);
      TVM_FFI_ICHECK_EQ(v_in.stride(2), 1);
      TVM_FFI_ICHECK_GE(k_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(v_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(v_in.stride(1), 0);
      p.k_src = static_cast<const __nv_bfloat16*>(k_in.data_ptr());
      p.v_src = static_cast<const __nv_bfloat16*>(v_in.data_ptr());
      p.k_src_l_stride = 0;
      p.k_src_t_stride = (T64 > 1) ? k_in.stride(0) : 0;
      p.k_src_h_stride = (H64 > 1) ? k_in.stride(1) : 0;
      p.v_src_l_stride = 0;
      p.v_src_t_stride = (T64 > 1) ? v_in.stride(0) : 0;
      p.v_src_h_stride = (H64 > 1) ? v_in.stride(1) : 0;
    } else {
      // Multi-layer grouped separated [L, T, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_in.ndim(), 4);
      grouped = true;
      L64 = k_in.size(0);
      T64 = k_in.size(1);
      H64 = k_in.size(2);
      D64 = k_in.size(3);
      TVM_FFI_ICHECK_EQ(v_in.size(0), L64);
      TVM_FFI_ICHECK_EQ(v_in.size(1), T64);
      TVM_FFI_ICHECK_EQ(v_in.size(2), H64);
      TVM_FFI_ICHECK_EQ(v_in.size(3), D64);
      TVM_FFI_ICHECK_EQ(k_in.stride(3), 1);
      TVM_FFI_ICHECK_EQ(v_in.stride(3), 1);
      TVM_FFI_ICHECK_GE(k_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(v_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(v_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(v_in.stride(2), 0);
      p.k_src = static_cast<const __nv_bfloat16*>(k_in.data_ptr());
      p.v_src = static_cast<const __nv_bfloat16*>(v_in.data_ptr());
      p.k_src_l_stride = (L64 > 1) ? k_in.stride(0) : 0;
      p.k_src_t_stride = (T64 > 1) ? k_in.stride(1) : 0;
      p.k_src_h_stride = (H64 > 1) ? k_in.stride(2) : 0;
      p.v_src_l_stride = (L64 > 1) ? v_in.stride(0) : 0;
      p.v_src_t_stride = (T64 > 1) ? v_in.stride(1) : 0;
      p.v_src_h_stride = (H64 > 1) ? v_in.stride(2) : 0;
    }
  }

  // Decode cache layout directly (zero temporary views)
  int64_t num_blocks64 = 0, page_size64 = 0;
  if (is_unified_cache != 0) {
    if (!grouped) {
      // Single-layer unified [num_blocks, 2, page_size, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_cache_in.ndim(), 5);
      num_blocks64 = k_cache_in.size(0);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(1), 2);
      page_size64 = k_cache_in.size(2);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(3), H64);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(4), D64);
      TVM_FFI_ICHECK_EQ(k_cache_in.stride(4), 1);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(3), 0);
      __nv_bfloat16* cbase = static_cast<__nv_bfloat16*>(k_cache_in.data_ptr());
      p.k_dst = cbase;
      p.v_dst = cbase + k_cache_in.stride(1);
      p.k_dst_l_stride = 0;
      p.k_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : k_cache_in.stride(0);
      p.k_dst_p_stride = (page_size64 > 1) ? k_cache_in.stride(2) : 0;
      p.k_dst_h_stride = (H64 > 1) ? k_cache_in.stride(3) : 0;
      p.v_dst_l_stride = 0;
      p.v_dst_b_stride = p.k_dst_b_stride;
      p.v_dst_p_stride = p.k_dst_p_stride;
      p.v_dst_h_stride = p.k_dst_h_stride;
    } else {
      // Multi-layer unified [L, num_blocks, 2, page_size, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_cache_in.ndim(), 6);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(0), L64);
      num_blocks64 = k_cache_in.size(1);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(2), 2);
      page_size64 = k_cache_in.size(3);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(4), H64);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(5), D64);
      TVM_FFI_ICHECK_EQ(k_cache_in.stride(5), 1);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(3), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(4), 0);
      __nv_bfloat16* cbase = static_cast<__nv_bfloat16*>(k_cache_in.data_ptr());
      p.k_dst = cbase;
      p.v_dst = cbase + k_cache_in.stride(2);
      p.k_dst_l_stride = (L64 > 1) ? k_cache_in.stride(0) : 0;
      p.k_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : k_cache_in.stride(1);
      p.k_dst_p_stride = (page_size64 > 1) ? k_cache_in.stride(3) : 0;
      p.k_dst_h_stride = (H64 > 1) ? k_cache_in.stride(4) : 0;
      p.v_dst_l_stride = p.k_dst_l_stride;
      p.v_dst_b_stride = p.k_dst_b_stride;
      p.v_dst_p_stride = p.k_dst_p_stride;
      p.v_dst_h_stride = p.k_dst_h_stride;
    }
  } else {
    TVM_FFI_ICHECK_EQ(v_cache_in.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(v_cache_in.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(v_cache_in));
    TVM_FFI_ICHECK_EQ(v_cache_in.ndim(), k_cache_in.ndim());
    if (!grouped) {
      // Single-layer separated [num_blocks, page_size, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_cache_in.ndim(), 4);
      num_blocks64 = k_cache_in.size(0);
      page_size64 = k_cache_in.size(1);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(2), H64);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(3), D64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(0), num_blocks64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(1), page_size64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(2), H64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(3), D64);
      TVM_FFI_ICHECK_EQ(k_cache_in.stride(3), 1);
      TVM_FFI_ICHECK_EQ(v_cache_in.stride(3), 1);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(2), 0);
      p.k_dst = static_cast<__nv_bfloat16*>(k_cache_in.data_ptr());
      p.v_dst = static_cast<__nv_bfloat16*>(v_cache_in.data_ptr());
      p.k_dst_l_stride = 0;
      p.k_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : k_cache_in.stride(0);
      p.k_dst_p_stride = (page_size64 > 1) ? k_cache_in.stride(1) : 0;
      p.k_dst_h_stride = (H64 > 1) ? k_cache_in.stride(2) : 0;
      p.v_dst_l_stride = 0;
      p.v_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : v_cache_in.stride(0);
      p.v_dst_p_stride = (page_size64 > 1) ? v_cache_in.stride(1) : 0;
      p.v_dst_h_stride = (H64 > 1) ? v_cache_in.stride(2) : 0;
    } else {
      // Multi-layer separated [L, num_blocks, page_size, H_kv, D]
      TVM_FFI_ICHECK_EQ(k_cache_in.ndim(), 5);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(0), L64);
      num_blocks64 = k_cache_in.size(1);
      page_size64 = k_cache_in.size(2);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(3), H64);
      TVM_FFI_ICHECK_EQ(k_cache_in.size(4), D64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(0), L64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(1), num_blocks64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(2), page_size64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(3), H64);
      TVM_FFI_ICHECK_EQ(v_cache_in.size(4), D64);
      TVM_FFI_ICHECK_EQ(k_cache_in.stride(4), 1);
      TVM_FFI_ICHECK_EQ(v_cache_in.stride(4), 1);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(k_cache_in.stride(3), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(0), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(1), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(2), 0);
      TVM_FFI_ICHECK_GE(v_cache_in.stride(3), 0);
      p.k_dst = static_cast<__nv_bfloat16*>(k_cache_in.data_ptr());
      p.v_dst = static_cast<__nv_bfloat16*>(v_cache_in.data_ptr());
      p.k_dst_l_stride = (L64 > 1) ? k_cache_in.stride(0) : 0;
      p.k_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : k_cache_in.stride(1);
      p.k_dst_p_stride = (page_size64 > 1) ? k_cache_in.stride(2) : 0;
      p.k_dst_h_stride = (H64 > 1) ? k_cache_in.stride(3) : 0;
      p.v_dst_l_stride = (L64 > 1) ? v_cache_in.stride(0) : 0;
      p.v_dst_b_stride = (block_stride_override >= 0) ? block_stride_override : v_cache_in.stride(1);
      p.v_dst_p_stride = (page_size64 > 1) ? v_cache_in.stride(2) : 0;
      p.v_dst_h_stride = (H64 > 1) ? v_cache_in.stride(3) : 0;
    }
  }

  TVM_FFI_ICHECK_GE(L64, 0);
  TVM_FFI_ICHECK_LE(L64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_LE(T64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_LE(H64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GT(D64, 0);
  TVM_FFI_ICHECK_EQ(D64 % 8, 0);
  TVM_FFI_ICHECK_LE(D64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GE(num_blocks64, 1);
  TVM_FFI_ICHECK_GE(page_size64, 1);
  TVM_FFI_ICHECK_LE(page_size64, static_cast<int64_t>(INT32_MAX));

  if (slot_mapping.ndim() == 1) {
    TVM_FFI_ICHECK_EQ(slot_mapping.size(0), T64);
    TVM_FFI_ICHECK_GE(slot_mapping.stride(0), 0);
    p.slot_l_stride = 0;
    p.slot_t_stride = (T64 > 1) ? slot_mapping.stride(0) : 0;
  } else {
    TVM_FFI_ICHECK(grouped && slot_mapping.ndim() == 2);
    TVM_FFI_ICHECK_EQ(slot_mapping.size(0), L64);
    TVM_FFI_ICHECK_EQ(slot_mapping.size(1), T64);
    TVM_FFI_ICHECK_GE(slot_mapping.stride(0), 0);
    TVM_FFI_ICHECK_GE(slot_mapping.stride(1), 0);
    p.slot_l_stride = (L64 > 1) ? slot_mapping.stride(0) : 0;
    p.slot_t_stride = (T64 > 1) ? slot_mapping.stride(1) : 0;
  }

  p.slot_mapping = slot_mapping.data_ptr();
  p.L = static_cast<uint32_t>(L64);
  p.T = static_cast<uint32_t>(T64);
  p.H = static_cast<uint32_t>(H64);
  p.D = static_cast<uint32_t>(D64);
  p.page_size = static_cast<uint32_t>(page_size64);
  p.total_heads = static_cast<uint64_t>(L64) * static_cast<uint64_t>(T64) * static_cast<uint64_t>(H64);
  p.token_major = (L64 > 1 && T64 > 1 && p.k_src_l_stride < p.k_src_t_stride) ? 1u : 0u;
  p.slot_is_i64 = is_i64(slot_mapping) ? 1u : 0u;

  p.h_fd = make_fast_div(p.H);
  p.lt_fd = make_fast_div(p.token_major ? p.L : (p.T > 0u ? p.T : 1u));
  p.page_fd = make_fast_div(p.page_size);

  num_blocks_out = num_blocks64;
  grouped_out = grouped;
  return dev_id;
}

// ===========================================================================
// MODE 0: Pure Streaming Copy (`paged_kv_cache_insert[mode=copy]`)
// Paired K+V per thread: 2x MLP (back-to-back v8/v4 loads -> stores),
// 1x slot load & address decode per (l, t, h), zero warp divergence.
// ===========================================================================
#if LAOYAO_PAGED_KV_MODE == 0

template <uint32_t D_SPEC>
__global__ void paged_kv_copy_fixed_v8_kernel(PagedKvBaseParams p) {
  constexpr uint32_t kTph = D_SPEC >> 4;  // 4 for D=64, 8 for D=128
  const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t head_idx = gtid / kTph;
  const uint32_t elem_off = static_cast<uint32_t>(gtid & (kTph - 1u)) << 4;

  pdl_wait();

  if (head_idx >= p.total_heads) {
    pdl_launch_dependents();
    return;
  }

  int64_t l, t, h;
  decode_lth(head_idx, p, l, t, h);

  const int64_t slot = load_index(
      p.slot_mapping, l * p.slot_l_stride + t * p.slot_t_stride, p.slot_is_i64 != 0u);
  if (slot < 0) {
    pdl_launch_dependents();
    return;
  }

  int64_t blk, tok_off;
  resolve_slot(slot, p.page_size, p.page_fd, blk, tok_off);

  const __nv_bfloat16* k_src =
      p.k_src + l * p.k_src_l_stride + t * p.k_src_t_stride + h * p.k_src_h_stride + elem_off;
  const __nv_bfloat16* v_src =
      p.v_src + l * p.v_src_l_stride + t * p.v_src_t_stride + h * p.v_src_h_stride + elem_off;
  __nv_bfloat16* k_dst =
      p.k_dst + l * p.k_dst_l_stride + blk * p.k_dst_b_stride + tok_off * p.k_dst_p_stride +
      h * p.k_dst_h_stride + elem_off;
  __nv_bfloat16* v_dst =
      p.v_dst + l * p.v_dst_l_stride + blk * p.v_dst_b_stride + tok_off * p.v_dst_p_stride +
      h * p.v_dst_h_stride + elem_off;

  const U32x8 kv_k = ld_cs_u32x8(k_src);
  const U32x8 kv_v = ld_cs_u32x8(v_src);
  st_cs_u32x8(k_dst, kv_k);
  st_cs_u32x8(v_dst, kv_v);

  pdl_launch_dependents();
}

template <uint32_t D_SPEC>
__global__ void paged_kv_copy_fixed_v4_kernel(PagedKvBaseParams p) {
  constexpr uint32_t kTph = D_SPEC >> 3;  // 8 for D=64, 16 for D=128
  const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t head_idx = gtid / kTph;
  const uint32_t elem_off = static_cast<uint32_t>(gtid & (kTph - 1u)) << 3;

  pdl_wait();

  if (head_idx >= p.total_heads) {
    pdl_launch_dependents();
    return;
  }

  int64_t l, t, h;
  decode_lth(head_idx, p, l, t, h);

  const int64_t slot = load_index(
      p.slot_mapping, l * p.slot_l_stride + t * p.slot_t_stride, p.slot_is_i64 != 0u);
  if (slot < 0) {
    pdl_launch_dependents();
    return;
  }

  int64_t blk, tok_off;
  resolve_slot(slot, p.page_size, p.page_fd, blk, tok_off);

  const __nv_bfloat16* k_src =
      p.k_src + l * p.k_src_l_stride + t * p.k_src_t_stride + h * p.k_src_h_stride + elem_off;
  const __nv_bfloat16* v_src =
      p.v_src + l * p.v_src_l_stride + t * p.v_src_t_stride + h * p.v_src_h_stride + elem_off;
  __nv_bfloat16* k_dst =
      p.k_dst + l * p.k_dst_l_stride + blk * p.k_dst_b_stride + tok_off * p.k_dst_p_stride +
      h * p.k_dst_h_stride + elem_off;
  __nv_bfloat16* v_dst =
      p.v_dst + l * p.v_dst_l_stride + blk * p.v_dst_b_stride + tok_off * p.v_dst_p_stride +
      h * p.v_dst_h_stride + elem_off;

  const uint4 kv_k = ld_cs_u32x4(k_src);
  const uint4 kv_v = ld_cs_u32x4(v_src);
  st_cs_u32x4(k_dst, kv_k);
  st_cs_u32x4(v_dst, kv_v);

  pdl_launch_dependents();
}

template <int VEC_MODE>
__global__ void paged_kv_copy_generic_kernel(PagedKvBaseParams p) {
  constexpr uint32_t kTph = (VEC_MODE == 2) ? 16u : 32u;
  const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t head_idx = gtid / kTph;
  const uint32_t sub_lane = static_cast<uint32_t>(gtid & (kTph - 1u));

  pdl_wait();

  if (head_idx >= p.total_heads) {
    pdl_launch_dependents();
    return;
  }

  int64_t l, t, h;
  decode_lth(head_idx, p, l, t, h);

  const int64_t slot = load_index(
      p.slot_mapping, l * p.slot_l_stride + t * p.slot_t_stride, p.slot_is_i64 != 0u);
  if (slot < 0) {
    pdl_launch_dependents();
    return;
  }

  int64_t blk, tok_off;
  resolve_slot(slot, p.page_size, p.page_fd, blk, tok_off);

  const __nv_bfloat16* k_src =
      p.k_src + l * p.k_src_l_stride + t * p.k_src_t_stride + h * p.k_src_h_stride;
  const __nv_bfloat16* v_src =
      p.v_src + l * p.v_src_l_stride + t * p.v_src_t_stride + h * p.v_src_h_stride;
  __nv_bfloat16* k_dst =
      p.k_dst + l * p.k_dst_l_stride + blk * p.k_dst_b_stride + tok_off * p.k_dst_p_stride +
      h * p.k_dst_h_stride;
  __nv_bfloat16* v_dst =
      p.v_dst + l * p.v_dst_l_stride + blk * p.v_dst_b_stride + tok_off * p.v_dst_p_stride +
      h * p.v_dst_h_stride;

  if constexpr (VEC_MODE == 2) {
    const uint32_t n_vecs = p.D >> 4;
    const U32x8* ks = reinterpret_cast<const U32x8*>(k_src);
    const U32x8* vs = reinterpret_cast<const U32x8*>(v_src);
    U32x8* kd = reinterpret_cast<U32x8*>(k_dst);
    U32x8* vd = reinterpret_cast<U32x8*>(v_dst);
    for (uint32_t i = sub_lane; i < n_vecs; i += kTph) {
      const U32x8 kv_k = ld_cs_u32x8(ks + i);
      const U32x8 kv_v = ld_cs_u32x8(vs + i);
      st_cs_u32x8(kd + i, kv_k);
      st_cs_u32x8(vd + i, kv_v);
    }
  } else if constexpr (VEC_MODE == 1) {
    const uint32_t n_vecs = p.D >> 3;
    const uint4* ks = reinterpret_cast<const uint4*>(k_src);
    const uint4* vs = reinterpret_cast<const uint4*>(v_src);
    uint4* kd = reinterpret_cast<uint4*>(k_dst);
    uint4* vd = reinterpret_cast<uint4*>(v_dst);
    for (uint32_t i = sub_lane; i < n_vecs; i += kTph) {
      const uint4 kv_k = ld_cs_u32x4(ks + i);
      const uint4 kv_v = ld_cs_u32x4(vs + i);
      st_cs_u32x4(kd + i, kv_k);
      st_cs_u32x4(vd + i, kv_v);
    }
  } else {
    const uint16_t* ks = reinterpret_cast<const uint16_t*>(k_src);
    const uint16_t* vs = reinterpret_cast<const uint16_t*>(v_src);
    uint16_t* kd = reinterpret_cast<uint16_t*>(k_dst);
    uint16_t* vd = reinterpret_cast<uint16_t*>(v_dst);
    for (uint32_t i = sub_lane; i < p.D; i += kTph) {
      const uint16_t kv_k = __ldg(ks + i);
      const uint16_t kv_v = __ldg(vs + i);
      kd[i] = kv_k;
      vd[i] = kv_v;
    }
  }

  pdl_launch_dependents();
}

void RunPagedKvCacheCopy(
    tvm::ffi::TensorView k_in,
    tvm::ffi::TensorView v_in,
    tvm::ffi::TensorView k_cache_in,
    tvm::ffi::TensorView v_cache_in,
    tvm::ffi::TensorView slot_mapping,
    int64_t block_stride_override,
    int32_t is_merged_in,
    int32_t is_unified_cache) {
  PagedKvBaseParams p{};
  int64_t num_blocks = 0;
  bool grouped = false;
  const int dev_id = validate_and_fill_base(
      k_in,
      v_in,
      k_cache_in,
      v_cache_in,
      slot_mapping,
      block_stride_override,
      is_merged_in,
      is_unified_cache,
      p,
      num_blocks,
      grouped);
  (void)grouped;

  if (p.total_heads == 0ull) {
    return;
  }

  const int64_t k_bs_chk = (num_blocks > 1) ? p.k_dst_b_stride : 0;
  const int64_t v_bs_chk = (num_blocks > 1) ? p.v_dst_b_stride : 0;

  const bool align32 =
      ((p.D & 15u) == 0u) &&
      ptr_and_strides_aligned(p.k_src, p.k_src_l_stride, p.k_src_t_stride, p.k_src_h_stride, 0, 32u) &&
      ptr_and_strides_aligned(p.v_src, p.v_src_l_stride, p.v_src_t_stride, p.v_src_h_stride, 0, 32u) &&
      ptr_and_strides_aligned(p.k_dst, p.k_dst_l_stride, k_bs_chk, p.k_dst_p_stride, p.k_dst_h_stride, 32u) &&
      ptr_and_strides_aligned(p.v_dst, p.v_dst_l_stride, v_bs_chk, p.v_dst_p_stride, p.v_dst_h_stride, 32u);

  const bool align16 =
      align32 ||
      (ptr_and_strides_aligned(p.k_src, p.k_src_l_stride, p.k_src_t_stride, p.k_src_h_stride, 0, 16u) &&
       ptr_and_strides_aligned(p.v_src, p.v_src_l_stride, p.v_src_t_stride, p.v_src_h_stride, 0, 16u) &&
       ptr_and_strides_aligned(p.k_dst, p.k_dst_l_stride, k_bs_chk, p.k_dst_p_stride, p.k_dst_h_stride, 16u) &&
       ptr_and_strides_aligned(p.v_dst, p.v_dst_l_stride, v_bs_chk, p.v_dst_p_stride, p.v_dst_h_stride, 16u));

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_sm_count_cached(dev_id);

  auto dispatch = [&](auto kernel_fn, uint32_t tph) {
    const uint64_t total_threads = p.total_heads * static_cast<uint64_t>(tph);
    const uint32_t block = select_block_threads(total_threads, sm_count);
    const uint64_t grid_x = (total_threads + block - 1ull) / block;
    TVM_FFI_ICHECK_LE(grid_x, 0x7FFFFFFFull);
    launch_pdl(kernel_fn, dim3(static_cast<uint32_t>(grid_x), 1u, 1u), dim3(block), p, stream);
  };

  if (align32) {
    if (p.D == 64u) {
      dispatch(paged_kv_copy_fixed_v8_kernel<64u>, 4u);
    } else if (p.D == 128u) {
      dispatch(paged_kv_copy_fixed_v8_kernel<128u>, 8u);
    } else {
      dispatch(paged_kv_copy_generic_kernel<2>, 16u);
    }
  } else if (align16) {
    if (p.D == 64u) {
      dispatch(paged_kv_copy_fixed_v4_kernel<64u>, 8u);
    } else if (p.D == 128u) {
      dispatch(paged_kv_copy_fixed_v4_kernel<128u>, 16u);
    } else {
      dispatch(paged_kv_copy_generic_kernel<1>, 32u);
    }
  } else {
    dispatch(paged_kv_copy_generic_kernel<0>, 32u);
  }
}

// ===========================================================================
// MODE 1: Fused K-RMSNorm + RoPE + v_scale + Insert (`mode=fused`)
// Paired K+V per thread (`grid.y = 1`): single pass over interleaved
// `[T, L, 2, H_kv, D]` HBM, 2x load MLP (v_src + k_src back-to-back, v_dst
// stored early to free regs before norm/rope), exact sub-warp shuffles,
// zero warp divergence, zero SMEM & zero CTA barriers.
// ===========================================================================
#elif LAOYAO_PAGED_KV_MODE == 1

struct alignas(32) F32x8 {
  float f[8];
};

__device__ __forceinline__ U32x8 ld_nc_u32x8(const void* ptr) {
  U32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.nc.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
        "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
      : "l"(ptr));
#else
  uint4 lo, hi;
  asm volatile("ld.global.nc.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w)
               : "l"(ptr));
  asm volatile("ld.global.nc.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
               : "l"(static_cast<const uint8_t*>(ptr) + 16));
  v.u[0] = lo.x; v.u[1] = lo.y; v.u[2] = lo.z; v.u[3] = lo.w;
  v.u[4] = hi.x; v.u[5] = hi.y; v.u[6] = hi.z; v.u[7] = hi.w;
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_nc_u32x4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ F32x8 ld_nc_f32x8(const void* ptr) {
  F32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.nc.L2::256B.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=f"(v.f[0]), "=f"(v.f[1]), "=f"(v.f[2]), "=f"(v.f[3]),
        "=f"(v.f[4]), "=f"(v.f[5]), "=f"(v.f[6]), "=f"(v.f[7])
      : "l"(ptr));
#else
  float4 lo, hi;
  asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w)
               : "l"(ptr));
  asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
               : "l"(static_cast<const uint8_t*>(ptr) + 16));
  v.f[0] = lo.x; v.f[1] = lo.y; v.f[2] = lo.z; v.f[3] = lo.w;
  v.f[4] = hi.x; v.f[5] = hi.y; v.f[6] = hi.z; v.f[7] = hi.w;
#endif
  return v;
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

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint16_t out;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ void sq_accum_bf16x2(uint32_t word, float& a0, float& a1) {
  asm("{ .reg .b32 lo, hi; .reg .b64 x2, c2, d2; "
      "shl.b32 lo, %2, 16; and.b32 hi, %2, 0xffff0000; "
      "mov.b64 x2, {lo, hi}; mov.b64 c2, {%3, %4}; "
      "fma.rn.f32x2 d2, x2, x2, c2; mov.b64 {%0, %1}, d2; }"
      : "=f"(a0), "=f"(a1)
      : "r"(word), "f"(a0), "f"(a1));
}

__device__ __forceinline__ float compute_inv_rms(float total, float eps, float d_f32) {
  float out;
  asm("{ .reg .f32 m; div.rn.f32 m, %1, %3; add.rn.f32 m, m, %2; rsqrt.approx.f32 %0, m; }"
      : "=f"(out)
      : "f"(total), "f"(eps), "f"(d_f32));
  return out;
}

// Exact laoyao_ops.rmsnorm BF16 rounding: bf16(bf16(x_f32 * inv_rms) * w_bf16).
__device__ __forceinline__ uint32_t norm_mul_bf16x2(uint32_t xw, uint32_t ww, float inv_rms) {
  uint32_t out;
  asm("{ .reg .b32 lo, hi, norm; .reg .f32 y0, y1; .reg .b64 x2, s2, y2; "
      "shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; "
      "mov.b64 x2, {lo, hi}; mov.b64 s2, {%3, %3}; "
      "mul.rn.f32x2 y2, x2, s2; mov.b64 {y0, y1}, y2; "
      "cvt.rn.bf16x2.f32 norm, y1, y0; "
      "mul.rn.bf16x2 %0, norm, %2; }"
      : "=r"(out)
      : "r"(xw), "r"(ww), "f"(inv_rms));
  return out;
}

__device__ __forceinline__ uint16_t norm_mul_bf16_scalar(
    uint16_t x_bits, uint16_t w_bits, float inv_rms) {
  return static_cast<uint16_t>(
      norm_mul_bf16x2(static_cast<uint32_t>(x_bits), static_cast<uint32_t>(w_bits), inv_rms) &
      0xFFFFu);
}

// Exact PyTorch bf16.mul_(float) rounding: bf16(v_f32 * scale_f32).
__device__ __forceinline__ uint32_t scale_bf16x2_f32(uint32_t vw, float s) {
  uint32_t out;
  asm("{ .reg .b32 lo, hi; .reg .f32 y0, y1; .reg .b64 v2, s2, y2; "
      "shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; "
      "mov.b64 v2, {lo, hi}; mov.b64 s2, {%2, %2}; "
      "mul.rn.f32x2 y2, v2, s2; mov.b64 {y0, y1}, y2; "
      "cvt.rn.bf16x2.f32 %0, y1, y0; }"
      : "=r"(out)
      : "r"(vw), "f"(s));
  return out;
}

__device__ __forceinline__ uint16_t scale_bf16_scalar(uint16_t v_bits, float s) {
  return static_cast<uint16_t>(scale_bf16x2_f32(static_cast<uint32_t>(v_bits), s) & 0xFFFFu);
}

__device__ __forceinline__ void load_cache_f32x8(
    const uint8_t* cache_row, uint32_t elem_off, bool cache_is_bf16, float out[8]) {
  if (cache_is_bf16) {
    const uint4 raw = ld_nc_u32x4(cache_row + static_cast<int64_t>(elem_off) * 2);
    const float2 p0 = unpack_bf16x2(raw.x);
    const float2 p1 = unpack_bf16x2(raw.y);
    const float2 p2 = unpack_bf16x2(raw.z);
    const float2 p3 = unpack_bf16x2(raw.w);
    out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
    out[4] = p2.x; out[5] = p2.y; out[6] = p3.x; out[7] = p3.y;
  } else {
    const F32x8 raw = ld_nc_f32x8(cache_row + static_cast<int64_t>(elem_off) * 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = raw.f[i];
    }
  }
}

__device__ __forceinline__ float load_cache_scalar(
    const uint8_t* cache_row, uint32_t elem_off, bool cache_is_bf16) {
  if (cache_is_bf16) {
    const uint16_t h = __ldg(reinterpret_cast<const uint16_t*>(cache_row) + elem_off);
    return bf16_bits_to_f32(h);
  }
  return __ldg(reinterpret_cast<const float*>(cache_row) + elem_off);
}

__device__ __forceinline__ uint32_t rope_neox_pair_bf16x2(
    uint32_t mine_w, uint32_t partner_w, float c0, float c1, float s0, float s1, bool is_hi) {
  const float2 m = unpack_bf16x2(mine_w);
  const float2 p = unpack_bf16x2(partner_w);
  const float o0 = is_hi ? (m.x * c0 + p.x * s0) : (m.x * c0 - p.x * s0);
  const float o1 = is_hi ? (m.y * c1 + p.y * s1) : (m.y * c1 - p.y * s1);
  return pack_bf16x2(o0, o1);
}

__device__ __forceinline__ uint32_t rope_gptj_bf16x2(uint32_t w, float c, float s) {
  const float2 xy = unpack_bf16x2(w);
  return pack_bf16x2(xy.x * c - xy.y * s, xy.y * c + xy.x * s);
}

struct PagedKvFusedParams : PagedKvBaseParams {
  const __nv_bfloat16* k_norm_weight;
  int64_t w_l_stride;
  float rms_norm_eps;

  const void* positions;
  int64_t pos_t_stride;
  const uint8_t* cos_sin_cache;
  int64_t cache_row_stride_bytes;
  uint32_t rotary_dim;
  uint32_t rope_half;

  float v_scale;

  uint8_t has_k_norm;
  uint8_t has_rope;
  uint8_t is_neox;
  uint8_t pos_is_i64;
  uint8_t cache_is_bf16;
  uint8_t has_v_scale;
};

// Hot-path paired K+V register-resident fused kernel for D in {64, 128}, 32B-aligned.
// ROPE_MODE: 0=none, 1=NeoX (half in {16, 32, 64}), 2=GPT-J interleaved (rotary_dim % 16 == 0).
template <uint32_t D_SPEC, bool HAS_NORM, int ROPE_MODE>
__global__ void paged_kv_fused_fast_kernel(PagedKvFusedParams p) {
  constexpr uint32_t kTph = D_SPEC >> 4;  // 4 for D=64, 8 for D=128
  const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t head_idx = gtid / kTph;
  const uint32_t sub_lane = static_cast<uint32_t>(gtid & (kTph - 1u));
  const uint32_t elem_off = sub_lane << 4;
  const bool active = (head_idx < p.total_heads);

  int64_t l = 0, t = 0, h = 0;
  U32x8 rW{};
  if (active) {
    decode_lth(head_idx, p, l, t, h);
    if constexpr (HAS_NORM) {
      rW = ld_nc_u32x8(p.k_norm_weight + l * p.w_l_stride + elem_off);
    }
  }

  pdl_wait();

  if (!active) {
    pdl_launch_dependents();
    return;
  }

  const int64_t slot = load_index(
      p.slot_mapping, l * p.slot_l_stride + t * p.slot_t_stride, p.slot_is_i64 != 0u);
  if (slot < 0) {
    pdl_launch_dependents();
    return;
  }

  int64_t blk, tok_off;
  resolve_slot(slot, p.page_size, p.page_fd, blk, tok_off);

  const __nv_bfloat16* v_src =
      p.v_src + l * p.v_src_l_stride + t * p.v_src_t_stride + h * p.v_src_h_stride + elem_off;
  const __nv_bfloat16* k_src =
      p.k_src + l * p.k_src_l_stride + t * p.k_src_t_stride + h * p.k_src_h_stride + elem_off;
  __nv_bfloat16* v_dst =
      p.v_dst + l * p.v_dst_l_stride + blk * p.v_dst_b_stride + tok_off * p.v_dst_p_stride +
      h * p.v_dst_h_stride + elem_off;
  __nv_bfloat16* k_dst =
      p.k_dst + l * p.k_dst_l_stride + blk * p.k_dst_b_stride + tok_off * p.k_dst_p_stride +
      h * p.k_dst_h_stride + elem_off;

  // Issue both 256-bit loads back-to-back (2x MLP, single pass over interleaved [T, L, 2, H, D]),
  // then immediately retire V store to release V registers before K-RMSNorm + RoPE.
  U32x8 rV = ld_cs_u32x8(v_src);
  U32x8 rK = ld_cs_u32x8(k_src);
  if (p.has_v_scale != 0u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      rV.u[i] = scale_bf16x2_f32(rV.u[i], p.v_scale);
    }
  }
  st_cs_u32x8(v_dst, rV);

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_mask = ((1u << kTph) - 1u) << (lane & ~(kTph - 1u));

  if constexpr (HAS_NORM) {
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sq_accum_bf16x2(rK.u[i], a0, a1);
    }
    float sum = a0 + a1;
#pragma unroll
    for (uint32_t off = kTph >> 1; off >= 1u; off >>= 1) {
      sum += __shfl_xor_sync(sub_mask, sum, static_cast<int>(off), static_cast<int>(kTph));
    }
    const float inv_rms = compute_inv_rms(sum, p.rms_norm_eps, static_cast<float>(D_SPEC));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      rK.u[i] = norm_mul_bf16x2(rK.u[i], rW.u[i], inv_rms);
    }
  }

  if constexpr (ROPE_MODE == 1) {
    const int64_t pos = load_index(p.positions, t * p.pos_t_stride, p.pos_is_i64 != 0u);
    if (pos >= 0) {
      const uint32_t half_lanes = p.rope_half >> 4;  // in {1, 2, 4}
      const bool in_rope = (sub_lane < (half_lanes << 1));
      const bool is_hi = ((sub_lane & half_lanes) != 0u);
      const uint32_t c_off = (sub_lane & (half_lanes - 1u)) << 4;
      const uint8_t* cache_row = p.cos_sin_cache + pos * p.cache_row_stride_bytes;
      const bool cache_bf16 = (p.cache_is_bf16 != 0u);

      const uint32_t p0 =
          __shfl_xor_sync(sub_mask, rK.u[0], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p1 =
          __shfl_xor_sync(sub_mask, rK.u[1], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p2 =
          __shfl_xor_sync(sub_mask, rK.u[2], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p3 =
          __shfl_xor_sync(sub_mask, rK.u[3], static_cast<int>(half_lanes), static_cast<int>(kTph));
      if (in_rope) {
        float c[8], s[8];
        load_cache_f32x8(cache_row, c_off, cache_bf16, c);
        load_cache_f32x8(cache_row, p.rope_half + c_off, cache_bf16, s);
        rK.u[0] = rope_neox_pair_bf16x2(rK.u[0], p0, c[0], c[1], s[0], s[1], is_hi);
        rK.u[1] = rope_neox_pair_bf16x2(rK.u[1], p1, c[2], c[3], s[2], s[3], is_hi);
        rK.u[2] = rope_neox_pair_bf16x2(rK.u[2], p2, c[4], c[5], s[4], s[5], is_hi);
        rK.u[3] = rope_neox_pair_bf16x2(rK.u[3], p3, c[6], c[7], s[6], s[7], is_hi);
      }

      const uint32_t p4 =
          __shfl_xor_sync(sub_mask, rK.u[4], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p5 =
          __shfl_xor_sync(sub_mask, rK.u[5], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p6 =
          __shfl_xor_sync(sub_mask, rK.u[6], static_cast<int>(half_lanes), static_cast<int>(kTph));
      const uint32_t p7 =
          __shfl_xor_sync(sub_mask, rK.u[7], static_cast<int>(half_lanes), static_cast<int>(kTph));
      if (in_rope) {
        float c[8], s[8];
        load_cache_f32x8(cache_row, c_off + 8u, cache_bf16, c);
        load_cache_f32x8(cache_row, p.rope_half + c_off + 8u, cache_bf16, s);
        rK.u[4] = rope_neox_pair_bf16x2(rK.u[4], p4, c[0], c[1], s[0], s[1], is_hi);
        rK.u[5] = rope_neox_pair_bf16x2(rK.u[5], p5, c[2], c[3], s[2], s[3], is_hi);
        rK.u[6] = rope_neox_pair_bf16x2(rK.u[6], p6, c[4], c[5], s[4], s[5], is_hi);
        rK.u[7] = rope_neox_pair_bf16x2(rK.u[7], p7, c[6], c[7], s[6], s[7], is_hi);
      }
    }
  } else if constexpr (ROPE_MODE == 2) {
    const int64_t pos = load_index(p.positions, t * p.pos_t_stride, p.pos_is_i64 != 0u);
    if (pos >= 0 && elem_off < p.rotary_dim) {
      const uint32_t c_off = sub_lane << 3;
      const uint8_t* cache_row = p.cos_sin_cache + pos * p.cache_row_stride_bytes;
      const bool cache_bf16 = (p.cache_is_bf16 != 0u);
      float c[8], s[8];
      load_cache_f32x8(cache_row, c_off, cache_bf16, c);
      load_cache_f32x8(cache_row, p.rope_half + c_off, cache_bf16, s);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        rK.u[i] = rope_gptj_bf16x2(rK.u[i], c[i], s[i]);
      }
    }
  }

  st_cs_u32x8(k_dst, rK);
  pdl_launch_dependents();
}

// Universal paired K+V warp-per-head fused kernel (zero SMEM): covers arbitrary D % 8 == 0,
// arbitrary even rotary_dim <= D, and arbitrary 2B+ alignment.
__global__ void paged_kv_fused_generic_kernel(PagedKvFusedParams p) {
  const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t head_idx = gtid >> 5;
  const uint32_t lane = threadIdx.x & 31u;

  pdl_wait();

  if (head_idx >= p.total_heads) {
    pdl_launch_dependents();
    return;
  }

  int64_t l, t, h;
  decode_lth(head_idx, p, l, t, h);

  const int64_t slot = load_index(
      p.slot_mapping, l * p.slot_l_stride + t * p.slot_t_stride, p.slot_is_i64 != 0u);
  if (slot < 0) {
    pdl_launch_dependents();
    return;
  }

  int64_t blk, tok_off;
  resolve_slot(slot, p.page_size, p.page_fd, blk, tok_off);

  // V head
  {
    const __nv_bfloat16* v_src =
        p.v_src + l * p.v_src_l_stride + t * p.v_src_t_stride + h * p.v_src_h_stride;
    __nv_bfloat16* v_dst =
        p.v_dst + l * p.v_dst_l_stride + blk * p.v_dst_b_stride + tok_off * p.v_dst_p_stride +
        h * p.v_dst_h_stride;
    const bool vec16 =
        ((reinterpret_cast<uintptr_t>(v_src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_dst) & 15u) == 0u);
    if (vec16) {
      const uint32_t n_vecs = p.D >> 3;
      const uint4* vs = reinterpret_cast<const uint4*>(v_src);
      uint4* vd = reinterpret_cast<uint4*>(v_dst);
      for (uint32_t i = lane; i < n_vecs; i += 32u) {
        uint4 v = ld_cs_u32x4(vs + i);
        if (p.has_v_scale != 0u) {
          v.x = scale_bf16x2_f32(v.x, p.v_scale);
          v.y = scale_bf16x2_f32(v.y, p.v_scale);
          v.z = scale_bf16x2_f32(v.z, p.v_scale);
          v.w = scale_bf16x2_f32(v.w, p.v_scale);
        }
        st_cs_u32x4(vd + i, v);
      }
    } else {
      const uint16_t* vs = reinterpret_cast<const uint16_t*>(v_src);
      uint16_t* vd = reinterpret_cast<uint16_t*>(v_dst);
      for (uint32_t d = lane; d < p.D; d += 32u) {
        uint16_t val = __ldg(vs + d);
        if (p.has_v_scale != 0u) {
          val = scale_bf16_scalar(val, p.v_scale);
        }
        vd[d] = val;
      }
    }
  }

  // K head
  const __nv_bfloat16* k_src =
      p.k_src + l * p.k_src_l_stride + t * p.k_src_t_stride + h * p.k_src_h_stride;
  __nv_bfloat16* k_dst =
      p.k_dst + l * p.k_dst_l_stride + blk * p.k_dst_b_stride + tok_off * p.k_dst_p_stride +
      h * p.k_dst_h_stride;
  const uint16_t* ks_u16 = reinterpret_cast<const uint16_t*>(k_src);
  uint16_t* kd_u16 = reinterpret_cast<uint16_t*>(k_dst);
  const uint16_t* w_u16 =
      (p.has_k_norm != 0u) ? reinterpret_cast<const uint16_t*>(p.k_norm_weight + l * p.w_l_stride)
                           : nullptr;

  float inv_rms = 1.0f;
  if (p.has_k_norm != 0u) {
    float a0 = 0.0f, a1 = 0.0f;
    if ((reinterpret_cast<uintptr_t>(k_src) & 15u) == 0u) {
      const uint32_t n_vecs = p.D >> 3;
      const uint4* ks_v4 = reinterpret_cast<const uint4*>(k_src);
      for (uint32_t i = lane; i < n_vecs; i += 32u) {
        const uint4 v = ld_cs_u32x4(ks_v4 + i);
        sq_accum_bf16x2(v.x, a0, a1);
        sq_accum_bf16x2(v.y, a0, a1);
        sq_accum_bf16x2(v.z, a0, a1);
        sq_accum_bf16x2(v.w, a0, a1);
      }
    } else {
      for (uint32_t d = lane; d < p.D; d += 32u) {
        const float xf = bf16_bits_to_f32(__ldg(ks_u16 + d));
        a0 = fmaf(xf, xf, a0);
      }
    }
    float sum = a0 + a1;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    inv_rms = compute_inv_rms(sum, p.rms_norm_eps, static_cast<float>(p.D));
  }

  bool do_rope = false;
  int64_t pos = -1;
  if (p.has_rope != 0u) {
    pos = load_index(p.positions, t * p.pos_t_stride, p.pos_is_i64 != 0u);
    do_rope = (pos >= 0);
  }

  if (do_rope) {
    const uint8_t* cache_row = p.cos_sin_cache + pos * p.cache_row_stride_bytes;
    const bool cache_bf16 = (p.cache_is_bf16 != 0u);
    if (p.is_neox != 0u) {
      for (uint32_t i = lane; i < p.rope_half; i += 32u) {
        uint16_t x1_b = __ldg(ks_u16 + i);
        uint16_t x2_b = __ldg(ks_u16 + i + p.rope_half);
        if (p.has_k_norm != 0u) {
          x1_b = norm_mul_bf16_scalar(x1_b, __ldg(w_u16 + i), inv_rms);
          x2_b = norm_mul_bf16_scalar(x2_b, __ldg(w_u16 + i + p.rope_half), inv_rms);
        }
        const float c = load_cache_scalar(cache_row, i, cache_bf16);
        const float s = load_cache_scalar(cache_row, p.rope_half + i, cache_bf16);
        const float x1 = bf16_bits_to_f32(x1_b);
        const float x2 = bf16_bits_to_f32(x2_b);
        kd_u16[i] = f32_to_bf16_bits(x1 * c - x2 * s);
        kd_u16[i + p.rope_half] = f32_to_bf16_bits(x2 * c + x1 * s);
      }
    } else {
      for (uint32_t i = lane; i < p.rope_half; i += 32u) {
        const uint32_t i0 = i << 1;
        uint16_t x1_b = __ldg(ks_u16 + i0);
        uint16_t x2_b = __ldg(ks_u16 + i0 + 1u);
        if (p.has_k_norm != 0u) {
          x1_b = norm_mul_bf16_scalar(x1_b, __ldg(w_u16 + i0), inv_rms);
          x2_b = norm_mul_bf16_scalar(x2_b, __ldg(w_u16 + i0 + 1u), inv_rms);
        }
        const float c = load_cache_scalar(cache_row, i, cache_bf16);
        const float s = load_cache_scalar(cache_row, p.rope_half + i, cache_bf16);
        const float x1 = bf16_bits_to_f32(x1_b);
        const float x2 = bf16_bits_to_f32(x2_b);
        kd_u16[i0] = f32_to_bf16_bits(x1 * c - x2 * s);
        kd_u16[i0 + 1u] = f32_to_bf16_bits(x2 * c + x1 * s);
      }
    }
    for (uint32_t d = p.rotary_dim + lane; d < p.D; d += 32u) {
      uint16_t xb = __ldg(ks_u16 + d);
      if (p.has_k_norm != 0u) {
        xb = norm_mul_bf16_scalar(xb, __ldg(w_u16 + d), inv_rms);
      }
      kd_u16[d] = xb;
    }
  } else {
    const bool vec16 =
        ((reinterpret_cast<uintptr_t>(k_src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k_dst) & 15u) == 0u) &&
        (p.has_k_norm == 0u || ((reinterpret_cast<uintptr_t>(w_u16) & 15u) == 0u));
    if (vec16) {
      const uint32_t n_vecs = p.D >> 3;
      const uint4* ks_v4 = reinterpret_cast<const uint4*>(k_src);
      const uint4* w_v4 = reinterpret_cast<const uint4*>(w_u16);
      uint4* kd_v4 = reinterpret_cast<uint4*>(k_dst);
      for (uint32_t i = lane; i < n_vecs; i += 32u) {
        uint4 v = ld_cs_u32x4(ks_v4 + i);
        if (p.has_k_norm != 0u) {
          const uint4 wv = ld_nc_u32x4(w_v4 + i);
          v.x = norm_mul_bf16x2(v.x, wv.x, inv_rms);
          v.y = norm_mul_bf16x2(v.y, wv.y, inv_rms);
          v.z = norm_mul_bf16x2(v.z, wv.z, inv_rms);
          v.w = norm_mul_bf16x2(v.w, wv.w, inv_rms);
        }
        st_cs_u32x4(kd_v4 + i, v);
      }
    } else {
      for (uint32_t d = lane; d < p.D; d += 32u) {
        uint16_t xb = __ldg(ks_u16 + d);
        if (p.has_k_norm != 0u) {
          xb = norm_mul_bf16_scalar(xb, __ldg(w_u16 + d), inv_rms);
        }
        kd_u16[d] = xb;
      }
    }
  }

  pdl_launch_dependents();
}

void RunPagedKvCacheFused(
    tvm::ffi::TensorView k_in,
    tvm::ffi::TensorView v_in,
    tvm::ffi::TensorView k_cache_in,
    tvm::ffi::TensorView v_cache_in,
    tvm::ffi::TensorView slot_mapping,
    int64_t block_stride_override,
    int32_t is_merged_in,
    int32_t is_unified_cache,
    tvm::ffi::TensorView k_norm_weight,
    int32_t has_k_norm,
    double rms_norm_eps,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView cos_sin_cache,
    int32_t has_rope,
    int32_t is_neox,
    int32_t has_v_scale,
    double v_scale) {
  PagedKvFusedParams p{};
  int64_t num_blocks = 0;
  bool grouped = false;
  const int dev_id = validate_and_fill_base(
      k_in,
      v_in,
      k_cache_in,
      v_cache_in,
      slot_mapping,
      block_stride_override,
      is_merged_in,
      is_unified_cache,
      p,
      num_blocks,
      grouped);

  p.has_k_norm = (has_k_norm != 0) ? 1u : 0u;
  p.has_rope = (has_rope != 0) ? 1u : 0u;
  p.is_neox = (is_neox != 0) ? 1u : 0u;
  p.has_v_scale = (has_v_scale != 0) ? 1u : 0u;

  if (p.has_k_norm != 0u) {
    TVM_FFI_ICHECK_EQ(k_norm_weight.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(k_norm_weight.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(k_norm_weight) && k_norm_weight.IsContiguous());
    TVM_FFI_ICHECK(std::isfinite(rms_norm_eps) && rms_norm_eps >= 0.0);
    if (!grouped) {
      TVM_FFI_ICHECK_EQ(k_norm_weight.ndim(), 1);
      TVM_FFI_ICHECK_EQ(k_norm_weight.size(0), static_cast<int64_t>(p.D));
      p.w_l_stride = 0;
    } else {
      TVM_FFI_ICHECK_EQ(k_norm_weight.ndim(), 2);
      TVM_FFI_ICHECK_EQ(k_norm_weight.size(0), static_cast<int64_t>(p.L));
      TVM_FFI_ICHECK_EQ(k_norm_weight.size(1), static_cast<int64_t>(p.D));
      p.w_l_stride = static_cast<int64_t>(p.D);
    }
    p.k_norm_weight = static_cast<const __nv_bfloat16*>(k_norm_weight.data_ptr());
    p.rms_norm_eps = static_cast<float>(rms_norm_eps);
  }

  int64_t cache_max_pos = 0;
  if (p.has_rope != 0u) {
    TVM_FFI_ICHECK_EQ(positions.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(positions.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_i32(positions) || is_i64(positions));
    TVM_FFI_ICHECK_EQ(positions.ndim(), 1);
    TVM_FFI_ICHECK_EQ(positions.size(0), static_cast<int64_t>(p.T));
    TVM_FFI_ICHECK_GE(positions.stride(0), 0);

    TVM_FFI_ICHECK_EQ(cos_sin_cache.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(cos_sin_cache.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_bf16(cos_sin_cache) || is_fp32(cos_sin_cache));
    TVM_FFI_ICHECK_EQ(cos_sin_cache.ndim(), 2);
    TVM_FFI_ICHECK_EQ(cos_sin_cache.stride(1), 1);
    TVM_FFI_ICHECK_GE(cos_sin_cache.stride(0), 0);
    cache_max_pos = cos_sin_cache.size(0);
    const int64_t rotary_dim64 = cos_sin_cache.size(1);
    TVM_FFI_ICHECK_GT(rotary_dim64, 0);
    TVM_FFI_ICHECK_EQ(rotary_dim64 % 2, 0);
    TVM_FFI_ICHECK_LE(rotary_dim64, static_cast<int64_t>(p.D));

    p.positions = positions.data_ptr();
    p.pos_t_stride = (p.T > 1u) ? positions.stride(0) : 0;
    p.pos_is_i64 = is_i64(positions) ? 1u : 0u;
    p.cache_is_bf16 = is_bf16(cos_sin_cache) ? 1u : 0u;
    const int64_t cache_elem_bytes = p.cache_is_bf16 ? 2 : 4;
    p.cos_sin_cache = static_cast<const uint8_t*>(cos_sin_cache.data_ptr());
    p.cache_row_stride_bytes = cos_sin_cache.stride(0) * cache_elem_bytes;
    p.rotary_dim = static_cast<uint32_t>(rotary_dim64);
    p.rope_half = static_cast<uint32_t>(rotary_dim64 >> 1);
  }

  if (p.has_v_scale != 0u) {
    TVM_FFI_ICHECK(std::isfinite(v_scale));
    p.v_scale = static_cast<float>(v_scale);
  }

  if (p.total_heads == 0ull) {
    return;
  }
  if (p.has_rope != 0u) {
    TVM_FFI_ICHECK_GE(cache_max_pos, 1);
  }

  const int64_t k_bs_chk = (num_blocks > 1) ? p.k_dst_b_stride : 0;
  const int64_t v_bs_chk = (num_blocks > 1) ? p.v_dst_b_stride : 0;

  const bool io_align32 =
      (p.D == 64u || p.D == 128u) &&
      ptr_and_strides_aligned(p.k_src, p.k_src_l_stride, p.k_src_t_stride, p.k_src_h_stride, 0, 32u) &&
      ptr_and_strides_aligned(p.v_src, p.v_src_l_stride, p.v_src_t_stride, p.v_src_h_stride, 0, 32u) &&
      ptr_and_strides_aligned(p.k_dst, p.k_dst_l_stride, k_bs_chk, p.k_dst_p_stride, p.k_dst_h_stride, 32u) &&
      ptr_and_strides_aligned(p.v_dst, p.v_dst_l_stride, v_bs_chk, p.v_dst_p_stride, p.v_dst_h_stride, 32u) &&
      (p.has_k_norm == 0u || ((reinterpret_cast<uintptr_t>(p.k_norm_weight) & 31u) == 0u));

  bool rope_fast_ok = true;
  if (p.has_rope != 0u) {
    const uintptr_t cache_align = p.cache_is_bf16 ? 16u : 32u;
    const bool cache_aligned =
        ((reinterpret_cast<uintptr_t>(p.cos_sin_cache) & (cache_align - 1u)) == 0u) &&
        (cache_max_pos <= 1 || ((p.cache_row_stride_bytes & static_cast<int64_t>(cache_align - 1u)) == 0));
    if (p.is_neox != 0u) {
      rope_fast_ok = cache_aligned && (p.rope_half == 16u || p.rope_half == 32u || p.rope_half == 64u);
    } else {
      rope_fast_ok = cache_aligned && ((p.rotary_dim & 15u) == 0u);
    }
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const int sm_count = get_sm_count_cached(dev_id);

  auto launch_paired = [&](auto kernel_fn, uint32_t tph) {
    const uint64_t total_threads = p.total_heads * static_cast<uint64_t>(tph);
    const uint32_t block = select_block_threads(total_threads, sm_count);
    const uint64_t grid_x = (total_threads + block - 1ull) / block;
    TVM_FFI_ICHECK_LE(grid_x, 0x7FFFFFFFull);
    launch_pdl(kernel_fn, dim3(static_cast<uint32_t>(grid_x), 1u, 1u), dim3(block), p, stream);
  };

  if (io_align32 && rope_fast_ok) {
    const int rope_mode = (p.has_rope == 0u) ? 0 : (p.is_neox != 0u ? 1 : 2);
    const uint32_t tph = p.D >> 4;
    if (p.D == 64u) {
      if (p.has_k_norm != 0u) {
        if (rope_mode == 0) launch_paired(paged_kv_fused_fast_kernel<64u, true, 0>, tph);
        else if (rope_mode == 1) launch_paired(paged_kv_fused_fast_kernel<64u, true, 1>, tph);
        else launch_paired(paged_kv_fused_fast_kernel<64u, true, 2>, tph);
      } else {
        if (rope_mode == 0) launch_paired(paged_kv_fused_fast_kernel<64u, false, 0>, tph);
        else if (rope_mode == 1) launch_paired(paged_kv_fused_fast_kernel<64u, false, 1>, tph);
        else launch_paired(paged_kv_fused_fast_kernel<64u, false, 2>, tph);
      }
    } else {
      if (p.has_k_norm != 0u) {
        if (rope_mode == 0) launch_paired(paged_kv_fused_fast_kernel<128u, true, 0>, tph);
        else if (rope_mode == 1) launch_paired(paged_kv_fused_fast_kernel<128u, true, 1>, tph);
        else launch_paired(paged_kv_fused_fast_kernel<128u, true, 2>, tph);
      } else {
        if (rope_mode == 0) launch_paired(paged_kv_fused_fast_kernel<128u, false, 0>, tph);
        else if (rope_mode == 1) launch_paired(paged_kv_fused_fast_kernel<128u, false, 1>, tph);
        else launch_paired(paged_kv_fused_fast_kernel<128u, false, 2>, tph);
      }
    }
  } else {
    launch_paired(paged_kv_fused_generic_kernel, 32u);
  }
}

#else
#error "Invalid LAOYAO_PAGED_KV_MODE"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_PAGED_KV_MODE == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunPagedKvCacheCopy);
#elif LAOYAO_PAGED_KV_MODE == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunPagedKvCacheFused);
#endif
