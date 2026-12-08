// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `sparse_mla_index_remap`:
//   Remaps logical per-request Top-K token indices `[T, K]` through a paged KV `block_table`
//   `[num_reqs, max_blocks_per_req]` into physical cache row indices `[T, K]` + `valid_counts [T]`.
//
// Features:
//   - Zero shape whitelists: supports arbitrary T >= 0, K >= 0, block_size >= 1 (fast shift/mask
//     for power-of-2 block_size + general div/mod otherwise), custom block_stride_rows >= 1,
//     arbitrary 2D strides on block_table / topk_indices / out_indices (inner stride == 1 on
//     topk_indices and out_indices), and optional `idx_mapping` indirection.
//   - 1 CTA (256 threads, <=32 regs -> 8 CTAs/SM full occupancy) per token row, 4 elements/thread
//     (coalesced 128-bit `int4` loads + `__ldg` block-table lookups + 100% coalesced `int4` stores
//     via fast-path bypass when all-valid or 4 KiB SMEM staging when compacting sparse `-1`s).
//     Safe for exact in-place aliasing (`out_indices == topk_indices`).
//   - PDL enabled (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`).
//   - 100% standalone TVM-FFI AOT export (zero libtorch, zero host sync, 100% CUDA Graph safe).

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kNumWarps = kThreads / 32u;
constexpr uint32_t kChunk = kThreads * 4u;  // 1024

struct IndexRemapParams {
  const int32_t* req_ids;
  const int32_t* block_table;
  const int32_t* topk_indices;
  const int32_t* idx_mapping;
  int32_t* out_indices;
  int32_t* out_valid_counts;

  int64_t bt_stride0;
  int64_t bt_stride1;
  int64_t in_stride0;
  int64_t out_stride0;

  uint32_t T;
  uint32_t K;
  uint32_t num_bt_rows;
  uint32_t max_blocks_per_req;
  uint32_t idx_mapping_len;
  uint32_t block_size;
  uint32_t block_shift;
  uint32_t block_mask;
  uint32_t block_stride_rows;
};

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

template <bool kCompact, bool kHasIdxMap, bool kPow2Block>
__global__ void __launch_bounds__(kThreads) index_remap_kernel(const IndexRemapParams p) {
  const uint32_t t = blockIdx.x;
  if (t >= p.T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  __shared__ uint32_t s_warp_counts[kNumWarps];
  extern __shared__ int32_t s_compact[];  // 4 KiB when kCompact, 0 when !kCompact

  pdl_wait();

  const int32_t req = __ldg(p.req_ids + t);
  int32_t bt_row = -1;
  if constexpr (kHasIdxMap) {
    if (req >= 0 && static_cast<uint32_t>(req) < p.idx_mapping_len) {
      bt_row = __ldg(p.idx_mapping + req);
    }
  } else {
    bt_row = req;
  }

  const bool valid_bt_row = (bt_row >= 0 && static_cast<uint32_t>(bt_row) < p.num_bt_rows);
  const int32_t* bt_ptr = valid_bt_row ? (p.block_table + int64_t(bt_row) * p.bt_stride0) : nullptr;
  const bool unit_bt_s1 = (p.bt_stride1 == 1);
  const int32_t* in_row = p.topk_indices + int64_t(t) * p.in_stride0;
  int32_t* out_row = p.out_indices + int64_t(t) * p.out_stride0;

  const bool in_aligned16 = ((reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u);
  const bool out_aligned16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
  const int32_t stride_rows_i32 = static_cast<int32_t>(p.block_stride_rows);

  uint32_t running_valid = 0u;

  for (uint32_t base = 0u; base < p.K; base += kChunk) {
    const uint32_t col0 = base + tid * 4u;
    int32_t toks[4] = {-1, -1, -1, -1};
    if (col0 + 3u < p.K) {
      if (in_aligned16) {
        const int4 v = *reinterpret_cast<const int4*>(in_row + col0);
        toks[0] = v.x;
        toks[1] = v.y;
        toks[2] = v.z;
        toks[3] = v.w;
      } else {
        toks[0] = in_row[col0 + 0u];
        toks[1] = in_row[col0 + 1u];
        toks[2] = in_row[col0 + 2u];
        toks[3] = in_row[col0 + 3u];
      }
    } else {
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        if (col0 + j < p.K) {
          toks[j] = in_row[col0 + j];
        }
      }
    }

    int32_t vals[4] = {0, 0, 0, 0};
    uint32_t local_valid = 0u;

    if constexpr (kCompact) {
      if (valid_bt_row) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const int32_t tok = toks[j];
          if (tok >= 0) {
            const uint32_t utok = static_cast<uint32_t>(tok);
            const uint32_t bid = kPow2Block ? (utok >> p.block_shift) : (utok / p.block_size);
            if (bid < p.max_blocks_per_req) {
              const uint32_t off = kPow2Block ? (utok & p.block_mask) : (utok - bid * p.block_size);
              const int64_t b_off = unit_bt_s1 ? int64_t(bid) : (int64_t(bid) * p.bt_stride1);
              const int32_t phys_blk = __ldg(bt_ptr + b_off);
              vals[local_valid++] = phys_blk * stride_rows_i32 + static_cast<int32_t>(off);
            }
          }
        }
      }

      uint32_t w_incl = local_valid;
#pragma unroll
      for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, d);
        if (lane >= d) w_incl += up;
      }
      if (lane == 31u) {
        s_warp_counts[warp] = w_incl;
      }
      __syncthreads();

      uint32_t warp_base = 0u;
      uint32_t chunk_total = 0u;
#pragma unroll
      for (uint32_t w = 0u; w < kNumWarps; ++w) {
        if (w == warp) warp_base = chunk_total;
        chunk_total += s_warp_counts[w];
      }

      if (chunk_total == kChunk && ((running_valid & 3u) == 0u) && out_aligned16) {
        // Fast path: all 1024 elements valid -> direct coalesced 128-bit `int4` store!
        *reinterpret_cast<int4*>(out_row + running_valid + tid * 4u) =
            make_int4(vals[0], vals[1], vals[2], vals[3]);
      } else if (chunk_total > 0u) {
        // General compaction: stage into 4 KiB SMEM, then emit 100% coalesced stores!
        const uint32_t s_off = warp_base + (w_incl - local_valid);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          if (j < local_valid) s_compact[s_off + j] = vals[j];
        }
        __syncthreads();

        int32_t* dst = out_row + running_valid;
        if (((running_valid & 3u) == 0u) && out_aligned16) {
          const uint32_t n_vec = chunk_total >> 2;
          if (tid < n_vec) {
            *reinterpret_cast<int4*>(dst + (tid << 2)) =
                *reinterpret_cast<const int4*>(s_compact + (tid << 2));
          }
          const uint32_t tail = n_vec << 2;
          if (tail + tid < chunk_total) {
            dst[tail + tid] = s_compact[tail + tid];
          }
        } else {
          for (uint32_t i = tid; i < chunk_total; i += kThreads) {
            dst[i] = s_compact[i];
          }
        }
      }
      running_valid += chunk_total;
      if (base + kChunk < p.K) {
        __syncthreads();
      }
    } else {
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        int32_t out_v = -1;
        const int32_t tok = toks[j];
        if (valid_bt_row && tok >= 0) {
          const uint32_t utok = static_cast<uint32_t>(tok);
          const uint32_t bid = kPow2Block ? (utok >> p.block_shift) : (utok / p.block_size);
          if (bid < p.max_blocks_per_req) {
            const uint32_t off = kPow2Block ? (utok & p.block_mask) : (utok - bid * p.block_size);
            const int64_t b_off = unit_bt_s1 ? int64_t(bid) : (int64_t(bid) * p.bt_stride1);
            const int32_t phys_blk = __ldg(bt_ptr + b_off);
            out_v = phys_blk * stride_rows_i32 + static_cast<int32_t>(off);
            ++local_valid;
          }
        }
        vals[j] = out_v;
      }

      if (col0 + 3u < p.K) {
        if (out_aligned16) {
          *reinterpret_cast<int4*>(out_row + col0) = make_int4(vals[0], vals[1], vals[2], vals[3]);
        } else {
          out_row[col0 + 0u] = vals[0];
          out_row[col0 + 1u] = vals[1];
          out_row[col0 + 2u] = vals[2];
          out_row[col0 + 3u] = vals[3];
        }
      } else {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          if (col0 + j < p.K) {
            out_row[col0 + j] = vals[j];
          }
        }
      }
      running_valid += local_valid;
    }
  }

  if constexpr (kCompact) {
    for (uint32_t i = running_valid + tid; i < p.K; i += kThreads) {
      out_row[i] = -1;
    }
    if (tid == 0u) {
      p.out_valid_counts[t] = static_cast<int32_t>(running_valid);
    }
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t w_sum = __reduce_add_sync(0xFFFFFFFFu, running_valid);
#else
    uint32_t w_sum = running_valid;
#pragma unroll
    for (uint32_t d = 16u; d > 0u; d >>= 1u) {
      w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, d);
    }
#endif
    if (lane == 0u) {
      s_warp_counts[warp] = w_sum;
    }
    __syncthreads();
    if (tid == 0u) {
      uint32_t total = 0u;
#pragma unroll
      for (uint32_t w = 0u; w < kNumWarps; ++w) {
        total += s_warp_counts[w];
      }
      p.out_valid_counts[t] = static_cast<int32_t>(total);
    }
  }

  pdl_launch_dependents();
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

template <bool kCompact, bool kHasIdxMap, bool kPow2Block>
inline void launch_remap(const IndexRemapParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.T, 1u, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kCompact ? (kChunk * sizeof(int32_t)) : 0u;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, index_remap_kernel<kCompact, kHasIdxMap, kPow2Block>, p));
}

void RunSparseMlaIndexRemap(
    tvm::ffi::TensorView req_ids,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView topk_indices,
    tvm::ffi::TensorView idx_mapping,
    tvm::ffi::TensorView out_indices,
    tvm::ffi::TensorView out_valid_counts,
    int32_t block_size,
    int32_t block_stride_rows,
    int32_t compact_to_front,
    int32_t has_idx_mapping) {
  TVM_FFI_ICHECK_EQ(req_ids.device().device_type, kDLCUDA);
  const int dev_id = req_ids.device().device_id;

  TVM_FFI_ICHECK(is_i32(req_ids) && is_i32(block_table) && is_i32(topk_indices));
  TVM_FFI_ICHECK(is_i32(out_indices) && is_i32(out_valid_counts));
  TVM_FFI_ICHECK_EQ(req_ids.ndim(), 1);
  TVM_FFI_ICHECK(req_ids.IsContiguous());
  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_indices.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_indices.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_valid_counts.ndim(), 1);
  TVM_FFI_ICHECK(out_valid_counts.IsContiguous());

  const int64_t T64 = req_ids.size(0);
  const int64_t K64 = topk_indices.size(1);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_EQ(topk_indices.size(0), T64);
  TVM_FFI_ICHECK_EQ(out_indices.size(0), T64);
  TVM_FFI_ICHECK_EQ(out_indices.size(1), K64);
  TVM_FFI_ICHECK_EQ(out_valid_counts.size(0), T64);
  TVM_FFI_ICHECK(K64 <= 1 || topk_indices.stride(1) == 1);
  TVM_FFI_ICHECK(K64 <= 1 || out_indices.stride(1) == 1);
  TVM_FFI_ICHECK_GT(block_size, 0);
  TVM_FFI_ICHECK_GT(block_stride_rows, 0);

  if (has_idx_mapping != 0) {
    TVM_FFI_ICHECK(is_i32(idx_mapping));
    TVM_FFI_ICHECK_EQ(idx_mapping.ndim(), 1);
    TVM_FFI_ICHECK(idx_mapping.IsContiguous());
  }

  if (T64 == 0) {
    return;
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t bs = static_cast<uint32_t>(block_size);
  const bool is_pow2 = ((bs & (bs - 1u)) == 0u);

  IndexRemapParams p{};
  p.req_ids = static_cast<const int32_t*>(req_ids.data_ptr());
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.topk_indices = static_cast<const int32_t*>(topk_indices.data_ptr());
  p.idx_mapping = (has_idx_mapping != 0) ? static_cast<const int32_t*>(idx_mapping.data_ptr()) : nullptr;
  p.out_indices = static_cast<int32_t*>(out_indices.data_ptr());
  p.out_valid_counts = static_cast<int32_t*>(out_valid_counts.data_ptr());

  p.bt_stride0 = block_table.stride(0);
  p.bt_stride1 = block_table.stride(1);
  p.in_stride0 = topk_indices.stride(0);
  p.out_stride0 = out_indices.stride(0);

  p.T = static_cast<uint32_t>(T64);
  p.K = static_cast<uint32_t>(K64);
  p.num_bt_rows = static_cast<uint32_t>(block_table.size(0));
  p.max_blocks_per_req = static_cast<uint32_t>(block_table.size(1));
  p.idx_mapping_len = (has_idx_mapping != 0) ? static_cast<uint32_t>(idx_mapping.size(0)) : 0u;
  p.block_size = bs;
  p.block_shift = is_pow2 ? static_cast<uint32_t>(__builtin_ctz(bs)) : 0u;
  p.block_mask = is_pow2 ? (bs - 1u) : 0u;
  p.block_stride_rows = static_cast<uint32_t>(block_stride_rows);

  const bool compact = (compact_to_front != 0);
  const bool has_map = (has_idx_mapping != 0);

  if (compact) {
    if (has_map) {
      if (is_pow2) launch_remap<true, true, true>(p, stream);
      else         launch_remap<true, true, false>(p, stream);
    } else {
      if (is_pow2) launch_remap<true, false, true>(p, stream);
      else         launch_remap<true, false, false>(p, stream);
    }
  } else {
    if (has_map) {
      if (is_pow2) launch_remap<false, true, true>(p, stream);
      else         launch_remap<false, true, false>(p, stream);
    } else {
      if (is_pow2) launch_remap<false, false, true>(p, stream);
      else         launch_remap<false, false, false>(p, stream);
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSparseMlaIndexRemap);
