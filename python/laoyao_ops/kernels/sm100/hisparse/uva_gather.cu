// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for HiSparse UVA Host->GPU Gather:
//   - LAOYAO_HISPARSE_GATHER_OP == 0: `hisparse_gather_compact`
//       Copies compact miss rows `(miss_host_rows[r, :miss_counts[r]], miss_gpu_rows[r, :miss_counts[r]])`
//       from pinned & device-mapped CPU DRAM directly into GPU paged hot cache via UVA.
//   - LAOYAO_HISPARSE_GATHER_OP == 1: `hisparse_gather_plan`
//       Copies masked rows `(miss_mask[r, c] != 0)` from pinned & device-mapped CPU DRAM into
//       2D linear or 3D paged staged GPU cache via UVA.
//
// Shared microarchitecture:
//   - Authoritative C++ UVA validation via `cudaPointerGetAttributes` (`cudaMemoryTypeHost`) +
//     `cudaHostGetDevicePointer` (Fail-Fast error if host_cache is not pinned & device-mapped).
//   - 1 warp per row (`copy_row_warp`), 4-way pipelined 128-bit `uint4` L1-bypass loads
//     (`ld.global.cg.v4.u32`) + L1-bypass stores (`st.global.cg.v4.u32`) to maximize in-flight
//     PCIe/NVLink-C2C read transactions while keeping register usage minimal (STACK:0, LOCAL:0).
//   - Bounds-safe: `g < 0 || dst < 0 || dst >= gpu_total_rows` -> skip; `g >= host_num_rows` ->
//     16B vectorized zero-fill (`zero_row_warp`).
//   - Static CUDA-Graph-safe grid, zero D2H sync, PDL-enabled, 100% standalone TVM-FFI AOT.

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_HISPARSE_GATHER_OP
#error "LAOYAO_HISPARSE_GATHER_OP must be defined (0=gather_compact, 1=gather_plan)"
#endif

namespace {

constexpr int kWarpSize = 32;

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

__device__ __forceinline__ uint4 ldcg_u128(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stcg_u128(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// 1 warp copies one 16B-aligned row (`num_vec = row_bytes / 16` uint4 vectors).
// Issues up to 4 uint4 UVA loads per lane ahead of stores to hide PCIe/NVLink-C2C latency.
__device__ __forceinline__ void copy_row_warp(
    int lane_id, const char* __restrict__ src, char* __restrict__ dst, int64_t num_vec) {
  const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
  uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
  constexpr int64_t kBatch = 4;
  constexpr int64_t kStep = kBatch * kWarpSize;  // 128 vectors = 2048 B

  int64_t base = 0;
  for (; base + kStep <= num_vec; base += kStep) {
    uint4 v[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      v[b] = ldcg_u128(src4 + base + b * kWarpSize + lane_id);
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      stcg_u128(dst4 + base + b * kWarpSize + lane_id, v[b]);
    }
  }

  // Tail (< 128 vectors; covers 576B=36, 656B=41, 1152B=72 in a single pipelined pass!).
  const int64_t rem = num_vec - base;
  if (rem > 0) {
    uint4 v[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int64_t j = base + b * kWarpSize + lane_id;
      if (j < num_vec) {
        v[b] = ldcg_u128(src4 + j);
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int64_t j = base + b * kWarpSize + lane_id;
      if (j < num_vec) {
        stcg_u128(dst4 + j, v[b]);
      }
    }
  }
}

__device__ __forceinline__ void zero_row_warp(int lane_id, char* __restrict__ dst, int64_t num_vec) {
  uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int64_t j = lane_id; j < num_vec; j += kWarpSize) {
    stcg_u128(dst4 + j, z);
  }
}

template <bool kLinearDst, bool kPow2Block>
__device__ __forceinline__ char* dst_row_ptr(
    char* gpu_cache,
    int32_t dst,
    int32_t block_size,
    int32_t block_shift,
    int32_t block_mask,
    int64_t gpu_block_stride_bytes,
    int64_t row_bytes) {
  if constexpr (kLinearDst) {
    return gpu_cache + int64_t(dst) * row_bytes;
  } else {
    const int32_t blk = kPow2Block ? (dst >> block_shift) : (dst / block_size);
    const int32_t off = kPow2Block ? (dst & block_mask) : (dst - blk * block_size);
    return gpu_cache + int64_t(blk) * gpu_block_stride_bytes + int64_t(off) * row_bytes;
  }
}

template <bool kLinearDst, bool kPow2Block>
__device__ __forceinline__ void load_row_warp(
    int lane_id,
    const char* __restrict__ host_dev_cache,
    char* __restrict__ gpu_cache,
    int32_t g,
    int32_t dst,
    int64_t host_num_rows,
    int64_t gpu_total_rows,
    int64_t row_bytes,
    int64_t num_vec,
    int64_t gpu_block_stride_bytes,
    int32_t block_size,
    int32_t block_shift,
    int32_t block_mask) {
  if (g < 0 || dst < 0 || int64_t(dst) >= gpu_total_rows) {
    return;
  }
  char* dst_ptr = dst_row_ptr<kLinearDst, kPow2Block>(
      gpu_cache, dst, block_size, block_shift, block_mask, gpu_block_stride_bytes, row_bytes);
  if (int64_t(g) < host_num_rows) {
    copy_row_warp(lane_id, host_dev_cache + int64_t(g) * row_bytes, dst_ptr, num_vec);
  } else {
    zero_row_warp(lane_id, dst_ptr, num_vec);
  }
}

inline bool is_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) { return is_dtype(t, kDLUInt, 8); }
inline bool is_i32(const tvm::ffi::TensorView& t) { return is_dtype(t, kDLInt, 32); }

// Authoritative CUDA UVA check: host_cache must be pinned (cudaMemoryTypeHost) & device-mapped.
inline const char* validate_uva_host_ptr(const tvm::ffi::TensorView& host_cache, int64_t host_num_rows) {
  const auto dev_type = host_cache.device().device_type;
  if (dev_type != kDLCPU && dev_type != kDLCUDAHost) {
    TVM_FFI_THROW(ValueError)
        << "host_cache must be pinned CPU memory (kDLCPU or kDLCUDAHost), got device_type="
        << static_cast<int>(dev_type);
  }
  const void* host_ptr = host_cache.data_ptr();
  if (host_num_rows == 0) {
    return nullptr;
  }
  TVM_FFI_ICHECK(host_ptr != nullptr) << "host_cache has null data_ptr for non-empty tensor";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(host_ptr) & 15u) == 0u)
      << "host_cache data_ptr must be 16-byte aligned";

  cudaPointerAttributes attr{};
  cudaError_t err = cudaPointerGetAttributes(&attr, host_ptr);
  if (err != cudaSuccess) {
    cudaGetLastError();
    TVM_FFI_THROW(ValueError)
        << "host_cache must be pinned & device-mapped CPU memory "
           "(cudaPointerGetAttributes failed: "
        << cudaGetErrorString(err) << ")";
  }
  if (attr.type != cudaMemoryTypeHost) {
    TVM_FFI_THROW(ValueError)
        << "host_cache must be pinned & device-mapped CPU memory (cudaMemoryTypeHost), "
           "got cudaMemoryType="
        << static_cast<int>(attr.type);
  }
  void* dev_ptr = nullptr;
  err = cudaHostGetDevicePointer(&dev_ptr, const_cast<void*>(host_ptr), 0);
  if (err != cudaSuccess || dev_ptr == nullptr) {
    cudaGetLastError();
    TVM_FFI_THROW(ValueError)
        << "host_cache is not mapped to CUDA device address space "
           "(cudaHostGetDevicePointer failed: "
        << cudaGetErrorString(err) << ")";
  }
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(dev_ptr) & 15u) == 0u)
      << "host_cache mapped device pointer must be 16-byte aligned";
  return static_cast<const char*>(dev_ptr);
}

// ===========================================================================
// OP 0: hisparse_gather_compact
// ===========================================================================
#if LAOYAO_HISPARSE_GATHER_OP == 0

constexpr int kCompactThreads = 512;  // 16 warps/CTA
constexpr int kCompactWarps = kCompactThreads / kWarpSize;

struct GatherCompactParams {
  const char* host_dev_cache;
  char* gpu_cache;
  const int32_t* miss_host_rows;
  const int32_t* miss_gpu_rows;
  const int32_t* miss_counts;

  int64_t host_num_rows;
  int64_t gpu_total_rows;
  int64_t row_bytes;
  int64_t num_vec;
  int64_t gpu_block_stride_bytes;
  int64_t mh_stride0;
  int64_t mg_stride0;

  int32_t T;
  int32_t K;
  int32_t block_size;
  int32_t block_shift;
  int32_t block_mask;
};

template <bool kLinearDst, bool kPow2Block>
__global__ __launch_bounds__(kCompactThreads) void hisparse_gather_compact_kernel(
    const GatherCompactParams p) {
  pdl_wait();

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  const int col_start = static_cast<int>(blockIdx.y) * kCompactWarps + warp_id;
  const int col_stride = static_cast<int>(gridDim.y) * kCompactWarps;

  for (int row = static_cast<int>(blockIdx.x); row < p.T; row += static_cast<int>(gridDim.x)) {
    const int mc = min(max(p.miss_counts[row], 0), p.K);
    if (mc == 0) continue;
    const int32_t* mh_row = p.miss_host_rows + int64_t(row) * p.mh_stride0;
    const int32_t* mg_row = p.miss_gpu_rows + int64_t(row) * p.mg_stride0;
    for (int col = col_start; col < mc; col += col_stride) {
      load_row_warp<kLinearDst, kPow2Block>(
          lane_id,
          p.host_dev_cache,
          p.gpu_cache,
          mh_row[col],
          mg_row[col],
          p.host_num_rows,
          p.gpu_total_rows,
          p.row_bytes,
          p.num_vec,
          p.gpu_block_stride_bytes,
          p.block_size,
          p.block_shift,
          p.block_mask);
    }
  }
  pdl_launch_dependents();
}

template <bool kLinearDst, bool kPow2Block>
inline void launch_gather_compact(const GatherCompactParams& p, dim3 grid, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(kCompactThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, hisparse_gather_compact_kernel<kLinearDst, kPow2Block>, p));
}

void RunHisparseGatherCompact(
    tvm::ffi::TensorView host_cache,
    tvm::ffi::TensorView gpu_cache,
    tvm::ffi::TensorView miss_host_rows,
    tvm::ffi::TensorView miss_gpu_rows,
    tvm::ffi::TensorView miss_counts,
    int32_t block_size,
    int64_t gpu_block_stride_bytes) {
  TVM_FFI_ICHECK_EQ(gpu_cache.device().device_type, kDLCUDA);
  const int dev_id = gpu_cache.device().device_id;
  TVM_FFI_ICHECK_EQ(miss_host_rows.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(miss_host_rows.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(miss_gpu_rows.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(miss_gpu_rows.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(miss_counts.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(miss_counts.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_u8(host_cache) && is_u8(gpu_cache));
  TVM_FFI_ICHECK(is_i32(miss_host_rows) && is_i32(miss_gpu_rows) && is_i32(miss_counts));
  TVM_FFI_ICHECK_EQ(host_cache.ndim(), 2);
  TVM_FFI_ICHECK(host_cache.IsContiguous());
  TVM_FFI_ICHECK_EQ(gpu_cache.ndim(), 3);
  TVM_FFI_ICHECK_EQ(miss_host_rows.ndim(), 2);
  TVM_FFI_ICHECK_EQ(miss_gpu_rows.ndim(), 2);
  TVM_FFI_ICHECK_EQ(miss_counts.ndim(), 1);
  TVM_FFI_ICHECK(miss_counts.IsContiguous());

  const int64_t host_num_rows = host_cache.size(0);
  const int64_t row_bytes = host_cache.size(1);
  const int64_t gpu_num_blocks = gpu_cache.size(0);
  const int64_t T64 = miss_host_rows.size(0);
  const int64_t K64 = miss_host_rows.size(1);

  TVM_FFI_ICHECK_GT(block_size, 0);
  TVM_FFI_ICHECK_EQ(gpu_cache.size(1), static_cast<int64_t>(block_size));
  TVM_FFI_ICHECK_EQ(gpu_cache.size(2), row_bytes);
  TVM_FFI_ICHECK_GT(row_bytes, 0);
  TVM_FFI_ICHECK_EQ(row_bytes & 15, 0);
  TVM_FFI_ICHECK_EQ(gpu_cache.stride(2), 1);
  TVM_FFI_ICHECK_EQ(gpu_cache.stride(1), row_bytes);
  TVM_FFI_ICHECK_GE(gpu_block_stride_bytes, static_cast<int64_t>(block_size) * row_bytes);
  TVM_FFI_ICHECK_EQ(gpu_block_stride_bytes & 15, 0);

  TVM_FFI_ICHECK_EQ(miss_gpu_rows.size(0), T64);
  TVM_FFI_ICHECK_EQ(miss_gpu_rows.size(1), K64);
  TVM_FFI_ICHECK_EQ(miss_counts.size(0), T64);
  TVM_FFI_ICHECK(K64 <= 1 || (miss_host_rows.stride(1) == 1 && miss_gpu_rows.stride(1) == 1));
  if (gpu_num_blocks > 0) {
    TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(gpu_cache.data_ptr()) & 15u) == 0u);
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  const char* host_dev_ptr = validate_uva_host_ptr(host_cache, host_num_rows);

  if (T64 == 0 || K64 == 0 || gpu_num_blocks == 0) return;

  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  // Give each row its own blockIdx.x (up to a prime cap) so empty rows (mc == 0) exit
  // immediately without even/odd or stride-q CTA aliasing when misses concentrate on
  // first_row = q * r (e.g. q = 6 for K=5 MTP). Keep grid_y high enough to saturate
  // PCIe Gen5 in-flight UVA reads across bs=1..48 (T=6..288).
  constexpr int32_t kMaxGridX = 1021;
  const int32_t T = static_cast<int32_t>(T64);
  const int32_t K = static_cast<int32_t>(K64);
  const int32_t grid_x = std::min(T, kMaxGridX);
  const int32_t target_y = (T <= 64) ? 8 : 4;
  const int64_t max_chunks = (K64 + kCompactWarps - 1) / kCompactWarps;
  const int32_t grid_y = static_cast<int32_t>(std::min<int64_t>(target_y, max_chunks));
  const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y), 1u);

  const uint32_t bs = static_cast<uint32_t>(block_size);
  const bool is_pow2 = (bs & (bs - 1u)) == 0u;
  const bool linear_dst = (gpu_block_stride_bytes == static_cast<int64_t>(block_size) * row_bytes);

  GatherCompactParams p{};
  p.host_dev_cache = host_dev_ptr;
  p.gpu_cache = static_cast<char*>(gpu_cache.data_ptr());
  p.miss_host_rows = static_cast<const int32_t*>(miss_host_rows.data_ptr());
  p.miss_gpu_rows = static_cast<const int32_t*>(miss_gpu_rows.data_ptr());
  p.miss_counts = static_cast<const int32_t*>(miss_counts.data_ptr());
  p.host_num_rows = host_num_rows;
  p.gpu_total_rows = gpu_num_blocks * static_cast<int64_t>(block_size);
  p.row_bytes = row_bytes;
  p.num_vec = row_bytes >> 4;
  p.gpu_block_stride_bytes = gpu_block_stride_bytes;
  p.mh_stride0 = miss_host_rows.stride(0);
  p.mg_stride0 = miss_gpu_rows.stride(0);
  p.T = T;
  p.K = K;
  p.block_size = block_size;
  p.block_shift = is_pow2 ? static_cast<int32_t>(__builtin_ctz(bs)) : 0;
  p.block_mask = is_pow2 ? static_cast<int32_t>(bs - 1u) : 0;

  if (linear_dst) {
    launch_gather_compact<true, true>(p, grid, stream);
  } else if (is_pow2) {
    launch_gather_compact<false, true>(p, grid, stream);
  } else {
    launch_gather_compact<false, false>(p, grid, stream);
  }
}

// ===========================================================================
// OP 1: hisparse_gather_plan
// ===========================================================================
#elif LAOYAO_HISPARSE_GATHER_OP == 1

constexpr int kPlanThreads = 1024;  // 32 warps/CTA
constexpr int kPlanWarps = kPlanThreads / kWarpSize;

struct GatherPlanParams {
  const char* host_dev_cache;
  char* staged_gpu_cache;
  const void* miss_mask;
  const int32_t* host_rows;
  const int32_t* dst_rows;

  int64_t host_num_rows;
  int64_t staged_total_rows;
  int64_t row_bytes;
  int64_t num_vec;
  int64_t gpu_block_stride_bytes;
  int64_t mask_stride0;
  int64_t hr_stride0;
  int64_t dr_stride0;

  int32_t R;
  int32_t K;
  int32_t block_size;
  int32_t block_shift;
  int32_t block_mask;
};

template <bool kMaskI32, bool kLinearDst, bool kPow2Block>
__global__ __launch_bounds__(kPlanThreads) void hisparse_gather_plan_kernel(
    const GatherPlanParams p) {
  pdl_wait();

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  const int col_start = static_cast<int>(blockIdx.y) * kPlanWarps + warp_id;
  const int col_stride = static_cast<int>(gridDim.y) * kPlanWarps;

  for (int row = static_cast<int>(blockIdx.x); row < p.R; row += static_cast<int>(gridDim.x)) {
    const int32_t* hr_row = p.host_rows + int64_t(row) * p.hr_stride0;
    const int32_t* dr_row = p.dst_rows + int64_t(row) * p.dr_stride0;
    const int64_t mask_off = int64_t(row) * p.mask_stride0;

    for (int col = col_start; col < p.K; col += col_stride) {
      bool active;
      if constexpr (kMaskI32) {
        active = (static_cast<const int32_t*>(p.miss_mask)[mask_off + col] != 0);
      } else {
        active = (static_cast<const uint8_t*>(p.miss_mask)[mask_off + col] != 0u);
      }
      if (!active) continue;
      load_row_warp<kLinearDst, kPow2Block>(
          lane_id,
          p.host_dev_cache,
          p.staged_gpu_cache,
          hr_row[col],
          dr_row[col],
          p.host_num_rows,
          p.staged_total_rows,
          p.row_bytes,
          p.num_vec,
          p.gpu_block_stride_bytes,
          p.block_size,
          p.block_shift,
          p.block_mask);
    }
  }
  pdl_launch_dependents();
}

template <bool kMaskI32, bool kLinearDst, bool kPow2Block>
inline void launch_gather_plan(const GatherPlanParams& p, dim3 grid, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(kPlanThreads, 1u, 1u);
  cfg.dynamicSmemBytes = 0u;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, hisparse_gather_plan_kernel<kMaskI32, kLinearDst, kPow2Block>, p));
}

void RunHisparseGatherPlan(
    tvm::ffi::TensorView host_cache,
    tvm::ffi::TensorView staged_gpu_cache,
    tvm::ffi::TensorView miss_mask,
    tvm::ffi::TensorView host_rows,
    tvm::ffi::TensorView dst_rows,
    int32_t block_size,
    int64_t gpu_block_stride_bytes) {
  TVM_FFI_ICHECK_EQ(staged_gpu_cache.device().device_type, kDLCUDA);
  const int dev_id = staged_gpu_cache.device().device_id;
  TVM_FFI_ICHECK_EQ(miss_mask.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(miss_mask.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(host_rows.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(host_rows.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(dst_rows.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(dst_rows.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_u8(host_cache) && is_u8(staged_gpu_cache));
  const bool mask_i32 = is_i32(miss_mask);
  const bool mask_u8 = is_u8(miss_mask);
  TVM_FFI_ICHECK(mask_i32 || mask_u8);
  TVM_FFI_ICHECK(is_i32(host_rows) && is_i32(dst_rows));
  TVM_FFI_ICHECK_EQ(host_cache.ndim(), 2);
  TVM_FFI_ICHECK(host_cache.IsContiguous());
  TVM_FFI_ICHECK(staged_gpu_cache.ndim() == 2 || staged_gpu_cache.ndim() == 3);
  TVM_FFI_ICHECK_EQ(miss_mask.ndim(), 2);
  TVM_FFI_ICHECK_EQ(host_rows.ndim(), 2);
  TVM_FFI_ICHECK_EQ(dst_rows.ndim(), 2);

  const int64_t host_num_rows = host_cache.size(0);
  const int64_t row_bytes = host_cache.size(1);
  const int64_t R64 = host_rows.size(0);
  const int64_t K64 = host_rows.size(1);

  TVM_FFI_ICHECK_GT(block_size, 0);
  TVM_FFI_ICHECK_GT(row_bytes, 0);
  TVM_FFI_ICHECK_EQ(row_bytes & 15, 0);

  int64_t staged_total_rows = 0;
  if (staged_gpu_cache.ndim() == 2) {
    staged_total_rows = staged_gpu_cache.size(0);
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.size(1), row_bytes);
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.stride(1), 1);
  } else {
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.size(1), static_cast<int64_t>(block_size));
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.size(2), row_bytes);
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.stride(2), 1);
    TVM_FFI_ICHECK_EQ(staged_gpu_cache.stride(1), row_bytes);
    staged_total_rows = staged_gpu_cache.size(0) * static_cast<int64_t>(block_size);
  }
  TVM_FFI_ICHECK_GE(gpu_block_stride_bytes, static_cast<int64_t>(block_size) * row_bytes);
  TVM_FFI_ICHECK_EQ(gpu_block_stride_bytes & 15, 0);
  if (staged_total_rows > 0) {
    TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(staged_gpu_cache.data_ptr()) & 15u) == 0u);
  }

  TVM_FFI_ICHECK_EQ(miss_mask.size(0), R64);
  TVM_FFI_ICHECK_EQ(miss_mask.size(1), K64);
  TVM_FFI_ICHECK_EQ(dst_rows.size(0), R64);
  TVM_FFI_ICHECK_EQ(dst_rows.size(1), K64);
  TVM_FFI_ICHECK(K64 <= 1 ||
                 (miss_mask.stride(1) == 1 && host_rows.stride(1) == 1 && dst_rows.stride(1) == 1));

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  const char* host_dev_ptr = validate_uva_host_ptr(host_cache, host_num_rows);

  if (R64 == 0 || K64 == 0 || staged_total_rows == 0) return;

  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const int32_t R = static_cast<int32_t>(R64);
  const int32_t K = static_cast<int32_t>(K64);
  constexpr int32_t kTargetBlocks = 256;
  const int32_t max_chunks = std::max(1, (K + kPlanWarps - 1) / kPlanWarps);
  const int32_t grid_x = std::min(R, kTargetBlocks);
  const int32_t grid_y = std::min(max_chunks, std::max(1, kTargetBlocks / std::max(1, grid_x)));
  const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y), 1u);

  const uint32_t bs = static_cast<uint32_t>(block_size);
  const bool is_pow2 = (bs & (bs - 1u)) == 0u;
  const bool linear_dst = (gpu_block_stride_bytes == static_cast<int64_t>(block_size) * row_bytes);

  GatherPlanParams p{};
  p.host_dev_cache = host_dev_ptr;
  p.staged_gpu_cache = static_cast<char*>(staged_gpu_cache.data_ptr());
  p.miss_mask = miss_mask.data_ptr();
  p.host_rows = static_cast<const int32_t*>(host_rows.data_ptr());
  p.dst_rows = static_cast<const int32_t*>(dst_rows.data_ptr());
  p.host_num_rows = host_num_rows;
  p.staged_total_rows = staged_total_rows;
  p.row_bytes = row_bytes;
  p.num_vec = row_bytes >> 4;
  p.gpu_block_stride_bytes = gpu_block_stride_bytes;
  p.mask_stride0 = miss_mask.stride(0);
  p.hr_stride0 = host_rows.stride(0);
  p.dr_stride0 = dst_rows.stride(0);
  p.R = R;
  p.K = K;
  p.block_size = block_size;
  p.block_shift = is_pow2 ? static_cast<int32_t>(__builtin_ctz(bs)) : 0;
  p.block_mask = is_pow2 ? static_cast<int32_t>(bs - 1u) : 0;

  if (mask_i32) {
    if (linear_dst) {
      launch_gather_plan<true, true, true>(p, grid, stream);
    } else if (is_pow2) {
      launch_gather_plan<true, false, true>(p, grid, stream);
    } else {
      launch_gather_plan<true, false, false>(p, grid, stream);
    }
  } else {
    if (linear_dst) {
      launch_gather_plan<false, true, true>(p, grid, stream);
    } else if (is_pow2) {
      launch_gather_plan<false, false, true>(p, grid, stream);
    } else {
      launch_gather_plan<false, false, false>(p, grid, stream);
    }
  }
}

#else
#error "Invalid LAOYAO_HISPARSE_GATHER_OP (expected 0 or 1)"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_HISPARSE_GATHER_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunHisparseGatherCompact);
#elif LAOYAO_HISPARSE_GATHER_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunHisparseGatherPlan);
#endif
