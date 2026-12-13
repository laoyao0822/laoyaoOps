// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for HiSparse Residency & Invalidation:
//   - LAOYAO_HISPARSE_OP == 0: `hisparse_resolve_residency`
//       Fused GPU-resident (ring tail + resident block table) + on-chip SMEM hot-LRU residency
//       resolver with deterministic per-row compact miss plan, order-preserving `out_physical_topk`
//       compaction (only when scattered `-1` holes exist), and PDL.
//   - LAOYAO_HISPARSE_OP == 1: `hisparse_invalidate_written_slots`
//       Multi-group SMEM hash-set written-slot invalidator with vectorized 128-bit `int4` scans
//       over `device_global_indices` buffers, CUDA Graph `valid_written` support, and PDL.
//
// 100% standalone TVM-FFI AOT (zero libtorch, zero cutlass runtime, zero host sync, CUDA Graph safe).

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_HISPARSE_OP
#error "LAOYAO_HISPARSE_OP must be defined (0=resolve_residency, 1=invalidate_written_slots)"
#endif

namespace {

constexpr int32_t kHashEmpty = -1;
constexpr uint32_t kMaxCachedDevices = 64u;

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

inline bool is_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) { return is_dtype(t, kDLInt, 32); }
#if LAOYAO_HISPARSE_OP == 0
inline bool is_i16(const tvm::ffi::TensorView& t) { return is_dtype(t, kDLInt, 16); }

inline uint32_t get_max_smem_optin_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_relaxed);
    if (v != 0u) return v;
    int max_smem = 0;
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
    v = static_cast<uint32_t>(max_smem);
    cache[dev_id].store(v, std::memory_order_relaxed);
    return v;
  }
  int max_smem = 0;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
  return static_cast<uint32_t>(max_smem);
}
#elif LAOYAO_HISPARSE_OP == 1
inline bool is_i64(const tvm::ffi::TensorView& t) { return is_dtype(t, kDLInt, 64); }
#endif

template <auto KernelFn>
inline void ensure_dynamic_smem(int dev_id, size_t smem_bytes) {
  if (smem_bytes <= 48u * 1024u) return;
  static std::atomic<size_t> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (smem_bytes <= configured[dev_id].load(std::memory_order_acquire)) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    size_t prev = configured[dev_id].load(std::memory_order_relaxed);
    while (smem_bytes > prev && !configured[dev_id].compare_exchange_weak(prev, smem_bytes)) {}
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  }
}

// ===========================================================================
// OP 0: hisparse_resolve_residency
// ===========================================================================
#if LAOYAO_HISPARSE_OP == 0

constexpr int kWarpSize = 32;
constexpr int kResThreads = 1024;
constexpr int kResNumWarps = kResThreads / kWarpSize;  // 32
constexpr int kPrefetchedTopK = 2;
constexpr int kHashLoadInverse = 4;
constexpr int kResCounters = 8;
constexpr int kFixedWarpScratchWords = 33 + 33 + 32 + kResCounters;  // 106 int32s

// Tag bits on s_hash_vals[h] (lower 16 bits hold hot slot < 32768).
constexpr int32_t kEntryHit = 1 << 30;
constexpr int32_t kEntryMiss = 1 << 29;
constexpr int32_t kEntrySlotMask = 0xFFFF;

struct ResolveParams {
  const int32_t* logical_topk;
  const int32_t* req_slots;
  const int32_t* host_block_table;
  const int32_t* hot_block_table;
  int32_t* device_global_indices;
  int16_t* lru_slots;
  const int32_t* tail_min_page;
  const int32_t* tail_gpu_blocks;
  const int32_t* resident_block_table;
  const int32_t* valid_tokens;
  int32_t* out_physical_topk;
  int32_t* out_valid_counts;
  int32_t* out_miss_host_rows;
  int32_t* out_miss_gpu_rows;
  int32_t* out_miss_counts;
  unsigned long long* out_stats;

  int64_t in_stride0;
  int64_t host_bt_stride0;
  int64_t hot_bt_stride0;
  int64_t tail_bt_stride0;
  int64_t res_bt_stride0;
  int64_t out_phys_stride0;
  int64_t out_mh_stride0;
  int64_t out_mg_stride0;
  int64_t host_num_rows;

  int32_t T;
  int32_t K;
  int32_t max_reqs;
  int32_t max_host_blocks;
  int32_t max_res_blocks;
  int32_t tail_pages;
  int32_t tail_mask;
  int32_t tail_is_pow2;
  int32_t hot_size;
  int32_t hash_size;
  int32_t max_union_rows;
  int32_t block_size;
  int32_t block_shift;
  int32_t block_mask;
  int32_t block_is_pow2;
  int32_t gpu_block_stride_rows;
};

__device__ __forceinline__ int32_t hash_slot(int32_t key, int size) {
  return static_cast<int32_t>(__umulhi(static_cast<uint32_t>(key) * 2654435761u, static_cast<uint32_t>(size)));
}

__device__ __forceinline__ int next_slot(int h, int size) {
  return (h + 1 == size) ? 0 : (h + 1);
}

__device__ __forceinline__ int32_t encode_host_row(int32_t g) {
  return -2 - g;
}

template <int kBlockSize>
__device__ __forceinline__ int32_t block_div(int32_t x, const ResolveParams& p) {
  if constexpr (kBlockSize == 64) {
    return x >> 6;
  } else if constexpr (kBlockSize == 16) {
    return x >> 4;
  } else {
    return p.block_is_pow2 ? (x >> p.block_shift) : (x / p.block_size);
  }
}

template <int kBlockSize>
__device__ __forceinline__ int32_t block_mod(int32_t x, const ResolveParams& p) {
  if constexpr (kBlockSize == 64) {
    return x & 63;
  } else if constexpr (kBlockSize == 16) {
    return x & 15;
  } else {
    return p.block_is_pow2 ? (x & p.block_mask) : (x % p.block_size);
  }
}

__device__ __forceinline__ int warp_reduce_sum(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
#endif
}

__device__ __forceinline__ int warp_reduce_max(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
  }
  return v;
#endif
}

__device__ __forceinline__ void warp_inclusive_scan_32(int32_t* s_arr, int lane_id, int base) {
  int val = s_arr[lane_id];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int up = __shfl_up_sync(0xFFFFFFFFu, val, d);
    if (lane_id >= d) val += up;
  }
  s_arr[lane_id] = val + base;
}

__device__ __forceinline__ void compact_row_inplace(
    int32_t* out_row,
    const int K,
    const int tid,
    const int warp_id,
    const int lane_id,
    const unsigned int lanes_before,
    int32_t* s_compact,
    int32_t* s_warp) {
  int running_valid = 0;
  for (int base = 0; base < K; base += kResThreads) {
    const int col = base + tid;
    const int32_t val = (col < K) ? out_row[col] : -1;
    const bool is_valid = (val >= 0);
    const unsigned int mask = __ballot_sync(0xFFFFFFFFu, is_valid);
    const int local_off = __popc(mask & lanes_before);
    if (lane_id == 0) {
      s_warp[warp_id + 1] = __popc(mask);
    }
    if (tid == 0) {
      s_warp[0] = 0;
    }
    __syncthreads();
    if (warp_id == 0) {
      warp_inclusive_scan_32(s_warp + 1, lane_id, 0);
    }
    __syncthreads();
    const int chunk_valid = s_warp[kResNumWarps];
    if (chunk_valid > 0) {
      if (is_valid) {
        s_compact[s_warp[warp_id] + local_off] = val;
      }
      __syncthreads();
      if (tid < chunk_valid) {
        out_row[running_valid + tid] = s_compact[tid];
      }
      running_valid += chunk_valid;
    }
    __syncthreads();
  }
  for (int col = running_valid + tid; col < K; col += kResThreads) {
    out_row[col] = -1;
  }
}

template <int kBlockSize>
__global__ __launch_bounds__(kResThreads) void hisparse_resolve_residency_kernel(
    const ResolveParams p) {
  const int first_row = static_cast<int>(blockIdx.x);
  if (first_row >= p.T) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const unsigned int lanes_before = (1u << lane_id) - 1u;

  pdl_wait();

  // Prefetch first row's top-k before req_slots resolves to hide latency on the fast path.
  const int32_t* first_in_row = p.logical_topk + int64_t(first_row) * p.in_stride0;
  int32_t first_topk[kPrefetchedTopK];
#pragma unroll
  for (int k = 0; k < kPrefetchedTopK; ++k) {
    const int col = tid + k * kResThreads;
    first_topk[k] = (col < p.K) ? first_in_row[col] : -1;
  }

  int valid_rows = p.T;
  if (p.valid_tokens != nullptr) {
    const int vt = p.valid_tokens[0];
    valid_rows = max(0, min(vt, p.T));
  }

  auto active_slot_of = [&](int r) -> int32_t {
    if (r >= valid_rows) return -1;
    const int32_t s = p.req_slots[r];
    return (s >= 0 && s < p.max_reqs) ? s : -1;
  };

  const int32_t req_slot = active_slot_of(first_row);
  if (req_slot < 0) {
    int32_t* out_row = p.out_physical_topk + int64_t(first_row) * p.out_phys_stride0;
    for (int col = tid; col < p.K; col += kResThreads) {
      out_row[col] = -1;
    }
    if (tid == 0) {
      p.out_valid_counts[first_row] = 0;
      p.out_miss_counts[first_row] = 0;
    }
    pdl_launch_dependents();
    return;
  }

  // Only the first row of each contiguous request run resolves the request.
  if (first_row > 0 && active_slot_of(first_row - 1) == req_slot) {
    pdl_launch_dependents();
    return;
  }

  int end_row = first_row + 1;
  while (end_row < valid_rows && active_slot_of(end_row) == req_slot) {
    ++end_row;
  }

  const int K = p.K;
  const int hot_size = p.hot_size;
  const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;

  // Dynamic SMEM layout (0 static SMEM -> full device optin dynamic SMEM available):
  //   s_hash_keys[hash_size]
  //   s_hash_vals[hash_size]
  //   s_done[num_buffer_chunks]
  //   s_warp_a[33], s_warp_b[33], s_warp_c[32], s_counters[8]
  //   s_lru_out[hot_size] (int16)
  extern __shared__ char smem_raw[];
  int32_t* s_hash_keys = reinterpret_cast<int32_t*>(smem_raw);
  int32_t* s_hash_vals = s_hash_keys + p.hash_size;
  uint32_t* s_done = reinterpret_cast<uint32_t*>(s_hash_vals + p.hash_size);
  int32_t* s_warp_a = reinterpret_cast<int32_t*>(s_done + num_buffer_chunks);
  int32_t* s_warp_b = s_warp_a + 33;
  int32_t* s_warp_c = s_warp_b + 33;
  int32_t* s_counters = s_warp_c + 32;
  int16_t* s_lru_out = reinterpret_cast<int16_t*>(s_counters + kResCounters);

  if (tid < kResCounters) {
    s_counters[tid] = 0;
  }
  __syncthreads();

  const int32_t* row_host_bt = p.host_block_table + int64_t(req_slot) * p.host_bt_stride0;
  const int32_t* row_hot_bt = p.hot_block_table + int64_t(req_slot) * p.hot_bt_stride0;
  const int32_t* row_res_bt =
      (p.resident_block_table != nullptr)
          ? (p.resident_block_table + int64_t(req_slot) * p.res_bt_stride0)
          : nullptr;
  const int32_t* row_tail_bt =
      (p.tail_gpu_blocks != nullptr)
          ? (p.tail_gpu_blocks + int64_t(req_slot) * p.tail_bt_stride0)
          : nullptr;
  const int32_t tail_min =
      (p.tail_min_page != nullptr) ? p.tail_min_page[req_slot] : INT32_MAX;

  // =========================================================================
  // Phase 1: Resident-first lookup & host-block translation (row by row).
  // =========================================================================
  for (int row = first_row; row < end_row; ++row) {
    const int32_t* in_row = p.logical_topk + int64_t(row) * p.in_stride0;
    int32_t* out_row = p.out_physical_topk + int64_t(row) * p.out_phys_stride0;
    int local_valid = 0;
    int local_host = 0;
    int local_max_valid = -1;

    auto handle_col = [&](int col, int32_t tok) {
      if (tok < 0) {
        out_row[col] = -1;
        return;
      }
      const int32_t page = block_div<kBlockSize>(tok, p);
      const int32_t off = block_mod<kBlockSize>(tok, p);

      int32_t res_gpu_blk = 0;
      if (row_tail_bt != nullptr && page >= tail_min) {
        const int32_t tail_idx = p.tail_is_pow2 ? (page & p.tail_mask) : (page % p.tail_pages);
        res_gpu_blk = row_tail_bt[tail_idx];
      }
      if (res_gpu_blk <= 0 && row_res_bt != nullptr && page < p.max_res_blocks) {
        res_gpu_blk = row_res_bt[page];
      }
      if (res_gpu_blk > 0) {
        out_row[col] = res_gpu_blk * p.gpu_block_stride_rows + off;
        ++local_valid;
        local_max_valid = col;
        return;
      }
      if (page < p.max_host_blocks) {
        const int32_t host_blk = row_host_bt[page];
        if (host_blk > 0) {
          const int64_t g64 = int64_t(host_blk) * p.block_size + off;
          if (g64 < p.host_num_rows) {
            out_row[col] = encode_host_row(static_cast<int32_t>(g64));
            ++local_valid;
            ++local_host;
            local_max_valid = col;
            return;
          }
        }
      }
      out_row[col] = -1;
    };

    if (row == first_row) {
#pragma unroll
      for (int k = 0; k < kPrefetchedTopK; ++k) {
        const int col = tid + k * kResThreads;
        if (col < K) handle_col(col, first_topk[k]);
      }
      for (int col = tid + kPrefetchedTopK * kResThreads; col < K; col += kResThreads) {
        handle_col(col, in_row[col]);
      }
    } else {
      for (int col = tid; col < K; col += kResThreads) {
        handle_col(col, in_row[col]);
      }
    }

    const int w_valid = warp_reduce_sum(local_valid);
    const int w_host = warp_reduce_sum(local_host);
    const int w_max_valid = warp_reduce_max(local_max_valid);
    if (lane_id == 0) {
      s_warp_a[warp_id] = w_valid;
      s_warp_b[warp_id] = w_host;
      s_warp_c[warp_id] = w_max_valid;
    }
    __syncthreads();
    if (warp_id == 0) {
      const int row_valid = warp_reduce_sum(s_warp_a[lane_id]);
      const int row_host = warp_reduce_sum(s_warp_b[lane_id]);
      const int row_max_valid = warp_reduce_max(s_warp_c[lane_id]);
      if (tid == 0) {
        p.out_valid_counts[row] = row_valid;
        s_counters[3] += row_host;
        if (row_valid > 0 && row_valid < K && row_max_valid >= row_valid) {
          s_counters[7] = 1;
        }
      }
    }
    __syncthreads();
  }

  const int host_positions = s_counters[3];
  const int any_hole = s_counters[7];

  // Fast path: 100% GPU resident (or all invalid) -> skip hash table, dgi, LRU, stats!
  if (host_positions == 0) {
    for (int row = first_row + tid; row < end_row; row += kResThreads) {
      p.out_miss_counts[row] = 0;
    }
    if (any_hole != 0) {
      __syncthreads();
      const int compact_cap = min(K, kResThreads);
      int32_t* s_compact = reinterpret_cast<int32_t*>(smem_raw);
      int32_t* s_compact_warp = s_compact + compact_cap;
      for (int row = first_row; row < end_row; ++row) {
        const int vc = p.out_valid_counts[row];
        if (vc > 0 && vc < K) {
          compact_row_inplace(
              p.out_physical_topk + int64_t(row) * p.out_phys_stride0,
              K, tid, warp_id, lane_id, lanes_before, s_compact, s_compact_warp);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  // =========================================================================
  // Phase 1b: Build SMEM open-addressing hash table of unique host rows.
  // =========================================================================
  const int64_t desired_table = int64_t(kHashLoadInverse) * int64_t(host_positions) + 1;
  const int64_t clamped_table = desired_table > 2 ? desired_table : 2;
  const int table_size = static_cast<int>(clamped_table < p.hash_size ? clamped_table : p.hash_size);
  for (int i = tid; i < table_size; i += kResThreads) {
    s_hash_keys[i] = kHashEmpty;
    s_hash_vals[i] = INT32_MAX;
  }
  __syncthreads();

  for (int row = first_row; row < end_row; ++row) {
    const int32_t* out_row = p.out_physical_topk + int64_t(row) * p.out_phys_stride0;
    const int row_pos_base = (row - first_row) * K;
    for (int col = tid; col < K; col += kResThreads) {
      const int32_t stashed = out_row[col];
      if (stashed > -2) continue;
      const int32_t g = encode_host_row(stashed);
      int h = hash_slot(g, table_size);
      bool inserted = false;
      for (int probe = 0; probe < table_size; ++probe) {
        const int32_t old = atomicCAS(&s_hash_keys[h], kHashEmpty, g);
        if (old == kHashEmpty) {
          atomicAdd(&s_counters[1], 1);
          inserted = true;
          break;
        }
        if (old == g) {
          inserted = true;
          break;
        }
        h = next_slot(h, table_size);
      }
      if (inserted) {
        atomicMin(&s_hash_vals[h], row_pos_base + col);
      } else {
        atomicAdd(&s_counters[1], p.max_union_rows + 1);
      }
    }
  }
  __syncthreads();

  if (s_counters[1] > p.max_union_rows) {
    __trap();
  }

  // =========================================================================
  // Phase 2: Coalesced probe of device_global_indices[req_slot, 0..hot_size).
  // =========================================================================
  int32_t* row_dgi = p.device_global_indices + int64_t(req_slot) * hot_size;
  int16_t* row_lru = p.lru_slots + int64_t(req_slot) * hot_size;

  constexpr int kSlotBatch = 4;
  for (int base = 0; base < hot_size; base += kSlotBatch * kResThreads) {
    int32_t cached_g[kSlotBatch];
#pragma unroll
    for (int b = 0; b < kSlotBatch; ++b) {
      const int slot = base + b * kResThreads + tid;
      cached_g[b] = (slot < hot_size) ? row_dgi[slot] : -1;
    }
#pragma unroll
    for (int b = 0; b < kSlotBatch; ++b) {
      const int slot = base + b * kResThreads + tid;
      const int32_t g = cached_g[b];
      // Lockstep warp-converged probing so all lanes reconverge before __ballot_sync on SM100/SM103.
      int h = (g >= 0) ? hash_slot(g, table_size) : 0;
      int32_t k = (g >= 0) ? s_hash_keys[h] : kHashEmpty;
      bool is_hit = (g >= 0) && (k == g);
      bool probing = (g >= 0) && !is_hit && (k != kHashEmpty);
      while (__any_sync(0xFFFFFFFFu, probing)) {
        if (probing) h = next_slot(h, table_size);
        k = probing ? s_hash_keys[h] : kHashEmpty;
        const bool found = probing && (k == g);
        is_hit |= found;
        probing = probing && !found && (k != kHashEmpty);
      }
      if (is_hit) {
        s_hash_vals[h] = kEntryHit | slot;
      }
      const unsigned int hit_bits = __ballot_sync(0xFFFFFFFFu, is_hit);
      if (lane_id == 0 && slot < hot_size) {
        s_done[slot >> 5] = hit_bits;
      }
    }
  }
  __syncthreads();

  // =========================================================================
  // Phase 2b: Warp-scan LRU compaction into s_lru_out [hits fwd | evict bwd].
  // =========================================================================
  const int iters_lru = (hot_size + kResThreads - 1) / kResThreads;
  int total_hits = 0;
  int total_evictable = 0;
  int16_t prefetched_lru = (tid < hot_size) ? row_lru[tid] : int16_t(-1);

  for (int iter = 0; iter < iters_lru; ++iter) {
    const int pos = iter * kResThreads + tid;
    const bool has_valid_pos = (pos < hot_size);
    const int16_t slot = has_valid_pos ? prefetched_lru : int16_t(-1);
    const int next_pos = pos + kResThreads;
    prefetched_lru = (next_pos < hot_size) ? row_lru[next_pos] : int16_t(-1);

    const bool is_hit =
        has_valid_pos && ((s_done[slot >> 5] >> (slot & 31)) & 1u);
    const bool is_evictable = has_valid_pos && !is_hit;

    const unsigned int hit_mask = __ballot_sync(0xFFFFFFFFu, is_hit);
    const unsigned int evict_mask = __ballot_sync(0xFFFFFFFFu, is_evictable);
    const int local_hit_off = __popc(hit_mask & lanes_before);
    const int local_evict_off = __popc(evict_mask & lanes_before);

    if (lane_id == 0) {
      s_warp_a[warp_id + 1] = __popc(hit_mask);
      s_warp_b[warp_id + 1] = __popc(evict_mask);
    }
    if (tid == 0) {
      s_warp_a[0] = total_hits;
      s_warp_b[0] = total_evictable;
    }
    __syncthreads();

    if (warp_id == 0) {
      warp_inclusive_scan_32(s_warp_a + 1, lane_id, total_hits);
      warp_inclusive_scan_32(s_warp_b + 1, lane_id, total_evictable);
    }
    __syncthreads();

    if (is_hit) {
      s_lru_out[s_warp_a[warp_id] + local_hit_off] = slot;
    }
    if (is_evictable) {
      s_lru_out[hot_size - 1 - (s_warp_b[warp_id] + local_evict_off)] = slot;
    }
    total_hits = s_warp_a[kResNumWarps];
    total_evictable = s_warp_b[kResNumWarps];
    __syncthreads();
  }

  // =========================================================================
  // Phase 3: Deterministic (row, col) miss assignment & per-row miss compaction.
  // =========================================================================
  int total_misses = 0;
  int entry_hits = 0;
  int entry_misses = 0;

  for (int row = first_row; row < end_row; ++row) {
    int32_t* out_row = p.out_physical_topk + int64_t(row) * p.out_phys_stride0;
    int32_t* miss_host_row = p.out_miss_host_rows + int64_t(row) * p.out_mh_stride0;
    int32_t* miss_gpu_row = p.out_miss_gpu_rows + int64_t(row) * p.out_mg_stride0;
    const int row_pos_base = (row - first_row) * K;
    int row_miss_running = 0;

    for (int col_base = 0; col_base < K; col_base += kResThreads) {
      const int col = col_base + tid;
      int32_t g = -1;
      int h = 0;
      int32_t entry = 0;
      bool is_host_pos = false;
      if (col < K) {
        const int32_t stashed = out_row[col];
        if (stashed < -1) {
          is_host_pos = true;
          g = encode_host_row(stashed);
        }
      }

      // Warp-converged hash lookup before __ballot_sync (SM100/SM103 safe).
      bool probing = is_host_pos;
      if (probing) {
        h = hash_slot(g, table_size);
        if (s_hash_keys[h] == g) probing = false;
      }
      while (__any_sync(0xFFFFFFFFu, probing)) {
        if (probing) {
          h = next_slot(h, table_size);
          if (s_hash_keys[h] == g) probing = false;
        }
      }

      bool is_miss = false;
      if (is_host_pos) {
        entry = s_hash_vals[h];
        is_miss = (entry == (row_pos_base + col));
      }

      const unsigned int miss_mask_bits = __ballot_sync(0xFFFFFFFFu, is_miss);
      const int local_miss_off = __popc(miss_mask_bits & lanes_before);
      if (lane_id == 0) {
        s_warp_a[warp_id + 1] = __popc(miss_mask_bits);
      }
      if (tid == 0) {
        s_warp_a[0] = row_miss_running;
      }
      __syncthreads();  // All s_hash_vals[h] reads in this chunk complete before any writes.

      if (warp_id == 0) {
        warp_inclusive_scan_32(s_warp_a + 1, lane_id, row_miss_running);
      }
      __syncthreads();

      const int chunk_miss_base = s_warp_a[warp_id];
      const int new_row_miss_running = s_warp_a[kResNumWarps];

      if (is_miss) {
        const int row_m = chunk_miss_base + local_miss_off;
        const int global_m = total_misses + row_m;
        const int16_t evict_slot = s_lru_out[hot_size - 1 - global_m];
        s_hash_vals[h] = kEntryMiss | static_cast<int32_t>(evict_slot);
        row_dgi[evict_slot] = g;
        const int32_t hot_blk = block_div<kBlockSize>(evict_slot, p);
        const int32_t hot_off = block_mod<kBlockSize>(evict_slot, p);
        const int32_t gpu_blk = row_hot_bt[hot_blk];
        miss_host_row[row_m] = g;
        miss_gpu_row[row_m] = gpu_blk * p.block_size + hot_off;
        out_row[col] = gpu_blk * p.gpu_block_stride_rows + hot_off;
        ++entry_misses;
      } else if (is_host_pos) {
        if (entry & (kEntryHit | kEntryMiss)) {
          const int32_t slot = entry & kEntrySlotMask;
          const int32_t hot_blk = block_div<kBlockSize>(slot, p);
          const int32_t hot_off = block_mod<kBlockSize>(slot, p);
          const int32_t gpu_blk = row_hot_bt[hot_blk];
          out_row[col] = gpu_blk * p.gpu_block_stride_rows + hot_off;
          ++entry_hits;
        } else {
          // Same-chunk duplicate reference to a miss resolved above; finish in Phase 4.
          s_counters[5] = 1;
        }
      }

      row_miss_running = new_row_miss_running;
      __syncthreads();
    }

    if (tid == 0) {
      p.out_miss_counts[row] = row_miss_running;
    }
    total_misses += row_miss_running;
  }

  // =========================================================================
  // Phase 4: Resolve any same-chunk intra-row duplicate references.
  // =========================================================================
  if (s_counters[5] != 0) {
    for (int row = first_row; row < end_row; ++row) {
      int32_t* out_row = p.out_physical_topk + int64_t(row) * p.out_phys_stride0;
      for (int col = tid; col < K; col += kResThreads) {
        const int32_t stashed = out_row[col];
        if (stashed > -2) continue;
        const int32_t g = encode_host_row(stashed);
        int h = hash_slot(g, table_size);
        while (s_hash_keys[h] != g) {
          h = next_slot(h, table_size);
        }
        const int32_t slot = s_hash_vals[h] & kEntrySlotMask;
        const int32_t hot_blk = block_div<kBlockSize>(slot, p);
        const int32_t hot_off = block_mod<kBlockSize>(slot, p);
        const int32_t gpu_blk = row_hot_bt[hot_blk];
        out_row[col] = gpu_blk * p.gpu_block_stride_rows + hot_off;
        ++entry_hits;
      }
    }
  }

  if (p.out_stats != nullptr) {
    const int w_hits = warp_reduce_sum(entry_hits);
    const int w_misses = warp_reduce_sum(entry_misses);
    if (lane_id == 0) {
      s_warp_a[warp_id] = w_hits;
      s_warp_b[warp_id] = w_misses;
    }
    __syncthreads();
    if (warp_id == 0) {
      const int req_hits = warp_reduce_sum(s_warp_a[lane_id]);
      const int req_misses = warp_reduce_sum(s_warp_b[lane_id]);
      if (tid == 0) {
        atomicAdd(&p.out_stats[0], static_cast<unsigned long long>(req_hits));
        atomicAdd(&p.out_stats[1], static_cast<unsigned long long>(req_misses));
      }
    }
  }

  // Trigger secondary grid preamble while Phase 5 writes back LRU order.
  pdl_launch_dependents();

  // =========================================================================
  // Phase 5: Write back LRU order: [untouched evictables | misses | hits].
  // =========================================================================
  const int remaining_evictable = total_evictable - total_misses;
  for (int i = tid; i < hot_size; i += kResThreads) {
    if (i < remaining_evictable) {
      row_lru[i] = s_lru_out[hot_size - 1 - total_misses - i];
    } else if (i < remaining_evictable + total_misses) {
      row_lru[i] = s_lru_out[hot_size - 1 - (i - remaining_evictable)];
    } else {
      row_lru[i] = s_lru_out[i - remaining_evictable - total_misses];
    }
  }

  // Compact scattered `-1` holes in out_physical_topk[row] only if Phase 1 saw a hole.
  if (any_hole != 0) {
    __syncthreads();
    const int compact_cap = min(K, kResThreads);
    int32_t* s_compact = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_compact_warp = s_compact + compact_cap;
    for (int row = first_row; row < end_row; ++row) {
      const int vc = p.out_valid_counts[row];
      if (vc > 0 && vc < K) {
        compact_row_inplace(
            p.out_physical_topk + int64_t(row) * p.out_phys_stride0,
            K, tid, warp_id, lane_id, lanes_before, s_compact, s_compact_warp);
      }
    }
  }
}

template <int kBlockSize>
inline void launch_resolve(const ResolveParams& p, size_t smem_bytes, int dev_id, cudaStream_t stream) {
  ensure_dynamic_smem<hisparse_resolve_residency_kernel<kBlockSize>>(dev_id, smem_bytes);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned int>(p.T), 1u, 1u);
  cfg.blockDim = dim3(kResThreads, 1u, 1u);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, hisparse_resolve_residency_kernel<kBlockSize>, p));
}

void RunHisparseResolveResidency(
    tvm::ffi::TensorView logical_topk,
    tvm::ffi::TensorView req_slots,
    tvm::ffi::TensorView host_block_table,
    tvm::ffi::TensorView hot_block_table,
    tvm::ffi::TensorView device_global_indices,
    tvm::ffi::TensorView lru_slots,
    tvm::ffi::TensorView tail_min_page,
    tvm::ffi::TensorView tail_gpu_blocks,
    tvm::ffi::TensorView resident_block_table,
    tvm::ffi::TensorView valid_tokens,
    tvm::ffi::TensorView out_physical_topk,
    tvm::ffi::TensorView out_valid_counts,
    tvm::ffi::TensorView out_miss_host_rows,
    tvm::ffi::TensorView out_miss_gpu_rows,
    tvm::ffi::TensorView out_miss_counts,
    tvm::ffi::TensorView out_stats,
    int32_t block_size,
    int64_t host_num_rows,
    int32_t gpu_block_stride_rows,
    int32_t max_union_rows,
    int32_t has_tail,
    int32_t has_resident,
    int32_t has_valid_tokens,
    int32_t has_stats) {
  TVM_FFI_ICHECK_EQ(logical_topk.device().device_type, kDLCUDA);
  const int dev_id = logical_topk.device().device_id;

  TVM_FFI_ICHECK(is_i32(logical_topk) && is_i32(req_slots));
  TVM_FFI_ICHECK(is_i32(host_block_table) && is_i32(hot_block_table));
  TVM_FFI_ICHECK(is_i32(device_global_indices) && is_i16(lru_slots));
  TVM_FFI_ICHECK(is_i32(out_physical_topk) && is_i32(out_valid_counts));
  TVM_FFI_ICHECK(is_i32(out_miss_host_rows) && is_i32(out_miss_gpu_rows) && is_i32(out_miss_counts));

  TVM_FFI_ICHECK_EQ(logical_topk.ndim(), 2);
  TVM_FFI_ICHECK_EQ(req_slots.ndim(), 1);
  TVM_FFI_ICHECK(req_slots.IsContiguous());
  TVM_FFI_ICHECK_EQ(host_block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(hot_block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(device_global_indices.ndim(), 2);
  TVM_FFI_ICHECK(device_global_indices.IsContiguous());
  TVM_FFI_ICHECK_EQ(lru_slots.ndim(), 2);
  TVM_FFI_ICHECK(lru_slots.IsContiguous());

  const int64_t T64 = logical_topk.size(0);
  const int64_t K64 = logical_topk.size(1);
  const int64_t max_reqs64 = device_global_indices.size(0);
  const int64_t hot_size64 = device_global_indices.size(1);

  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(K64, 0);
  TVM_FFI_ICHECK_GT(block_size, 0);
  TVM_FFI_ICHECK_GE(gpu_block_stride_rows, block_size);
  TVM_FFI_ICHECK_GE(host_num_rows, 0);
  TVM_FFI_ICHECK_LE(host_num_rows, static_cast<int64_t>(INT32_MAX) - 1);
  TVM_FFI_ICHECK_GE(hot_size64, 1);
  TVM_FFI_ICHECK_LE(hot_size64, 32768);
  TVM_FFI_ICHECK_EQ(lru_slots.size(0), max_reqs64);
  TVM_FFI_ICHECK_EQ(lru_slots.size(1), hot_size64);
  TVM_FFI_ICHECK_GE(max_union_rows, 1);
  TVM_FFI_ICHECK_LE(static_cast<int64_t>(max_union_rows), hot_size64);

  if (T64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const int32_t hot_size = static_cast<int32_t>(hot_size64);
  const int32_t K = static_cast<int32_t>(K64);
  const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;

  const size_t fixed_smem_bytes =
      sizeof(int32_t) * static_cast<size_t>(num_buffer_chunks + kFixedWarpScratchWords) +
      sizeof(int16_t) * static_cast<size_t>(hot_size);
  const size_t min_hash_smem_bytes =
      fixed_smem_bytes + 2u * sizeof(int32_t) * static_cast<size_t>(max_union_rows + 1);
  const size_t compact_min_bytes =
      sizeof(int32_t) * static_cast<size_t>(std::min<int32_t>(K, kResThreads) + kResNumWarps + 1);
  const size_t min_smem_bytes = std::max(min_hash_smem_bytes, compact_min_bytes);
  const size_t max_smem_bytes = static_cast<size_t>(get_max_smem_optin_cached(dev_id));

  if (min_smem_bytes > max_smem_bytes) {
    TVM_FFI_THROW(ValueError)
        << "hisparse_resolve_residency: hot_size=" << hot_size
        << ", max_union_rows=" << max_union_rows << " requires " << min_smem_bytes
        << " B dynamic SMEM, exceeding device optin limit " << max_smem_bytes << " B";
  }

  const int64_t desired_hash = int64_t(kHashLoadInverse) * int64_t(max_union_rows) + 1;
  const int64_t avail_hash =
      static_cast<int64_t>((max_smem_bytes - fixed_smem_bytes) / (2u * sizeof(int32_t)));
  const int32_t hash_size = static_cast<int32_t>(std::min(desired_hash, avail_hash));
  const size_t smem_bytes =
      ((std::max(fixed_smem_bytes + 2u * sizeof(int32_t) * static_cast<size_t>(hash_size),
                 compact_min_bytes) +
        15u) &
       ~size_t(15u));

  const uint32_t bs = static_cast<uint32_t>(block_size);
  const bool bs_pow2 = (bs & (bs - 1u)) == 0u;

  ResolveParams p{};
  p.logical_topk = static_cast<const int32_t*>(logical_topk.data_ptr());
  p.req_slots = static_cast<const int32_t*>(req_slots.data_ptr());
  p.host_block_table = static_cast<const int32_t*>(host_block_table.data_ptr());
  p.hot_block_table = static_cast<const int32_t*>(hot_block_table.data_ptr());
  p.device_global_indices = static_cast<int32_t*>(device_global_indices.data_ptr());
  p.lru_slots = static_cast<int16_t*>(lru_slots.data_ptr());
  p.tail_min_page = (has_tail != 0) ? static_cast<const int32_t*>(tail_min_page.data_ptr()) : nullptr;
  p.tail_gpu_blocks = (has_tail != 0) ? static_cast<const int32_t*>(tail_gpu_blocks.data_ptr()) : nullptr;
  p.resident_block_table =
      (has_resident != 0) ? static_cast<const int32_t*>(resident_block_table.data_ptr()) : nullptr;
  p.valid_tokens =
      (has_valid_tokens != 0) ? static_cast<const int32_t*>(valid_tokens.data_ptr()) : nullptr;
  p.out_physical_topk = static_cast<int32_t*>(out_physical_topk.data_ptr());
  p.out_valid_counts = static_cast<int32_t*>(out_valid_counts.data_ptr());
  p.out_miss_host_rows = static_cast<int32_t*>(out_miss_host_rows.data_ptr());
  p.out_miss_gpu_rows = static_cast<int32_t*>(out_miss_gpu_rows.data_ptr());
  p.out_miss_counts = static_cast<int32_t*>(out_miss_counts.data_ptr());
  p.out_stats = (has_stats != 0) ? static_cast<unsigned long long*>(out_stats.data_ptr()) : nullptr;

  p.in_stride0 = logical_topk.stride(0);
  p.host_bt_stride0 = host_block_table.stride(0);
  p.hot_bt_stride0 = hot_block_table.stride(0);
  p.tail_bt_stride0 = (has_tail != 0) ? tail_gpu_blocks.stride(0) : 0;
  p.res_bt_stride0 = (has_resident != 0) ? resident_block_table.stride(0) : 0;
  p.out_phys_stride0 = out_physical_topk.stride(0);
  p.out_mh_stride0 = out_miss_host_rows.stride(0);
  p.out_mg_stride0 = out_miss_gpu_rows.stride(0);
  p.host_num_rows = host_num_rows;

  p.T = static_cast<int32_t>(T64);
  p.K = K;
  p.max_reqs = static_cast<int32_t>(max_reqs64);
  p.max_host_blocks = static_cast<int32_t>(host_block_table.size(1));
  p.max_res_blocks = (has_resident != 0) ? static_cast<int32_t>(resident_block_table.size(1)) : 0;
  if (has_tail != 0) {
    const uint32_t tp = static_cast<uint32_t>(tail_gpu_blocks.size(1));
    p.tail_pages = static_cast<int32_t>(tp);
    p.tail_is_pow2 = ((tp & (tp - 1u)) == 0u) ? 1 : 0;
    p.tail_mask = p.tail_is_pow2 ? static_cast<int32_t>(tp - 1u) : 0;
  } else {
    p.tail_pages = 0;
    p.tail_is_pow2 = 0;
    p.tail_mask = 0;
  }

  p.hot_size = hot_size;
  p.hash_size = hash_size;
  p.max_union_rows = max_union_rows;
  p.block_size = block_size;
  p.block_is_pow2 = bs_pow2 ? 1 : 0;
  p.block_shift = bs_pow2 ? static_cast<int32_t>(__builtin_ctz(bs)) : 0;
  p.block_mask = bs_pow2 ? static_cast<int32_t>(bs - 1u) : 0;
  p.gpu_block_stride_rows = gpu_block_stride_rows;

  if (block_size == 64) {
    launch_resolve<64>(p, smem_bytes, dev_id, stream);
  } else if (block_size == 16) {
    launch_resolve<16>(p, smem_bytes, dev_id, stream);
  } else {
    launch_resolve<0>(p, smem_bytes, dev_id, stream);
  }
}

// ===========================================================================
// OP 1: hisparse_invalidate_written_slots
// ===========================================================================
#elif LAOYAO_HISPARSE_OP == 1

constexpr int kInvThreads = 256;
constexpr int kSmallMaxSlots = 4;
constexpr int kHashChunkMax = 8192;

struct InvalidateParams {
  int32_t* const* dgi_ptrs;
  const int32_t* written_host_slots;
  const int32_t* valid_written;
  int64_t dgi_numel;
  int32_t num_groups;
  int32_t num_written;
  int32_t hash_size;
  int32_t hash_mask;
};

__device__ __forceinline__ int hash_pow2(int32_t key, int mask) {
  return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) >> 16) & mask;
}

__device__ __forceinline__ bool hash_contains(const int32_t* s_hash, int mask, int32_t key) {
  int h = hash_pow2(key, mask);
  while (true) {
    const int32_t k = s_hash[h];
    if (k == key) return true;
    if (k == kHashEmpty) return false;
    h = (h + 1) & mask;
  }
}

__global__ __launch_bounds__(kInvThreads) void hisparse_invalidate_small_kernel(
    const InvalidateParams p) {
  pdl_wait();

  const int n_valid =
      (p.valid_written != nullptr) ? max(0, min(p.valid_written[0], p.num_written)) : p.num_written;
  if (n_valid <= 0) {
    pdl_launch_dependents();
    return;
  }

  int32_t s0 = -1, s1 = -1, s2 = -1, s3 = -1;
  int cnt = 0;
  for (int i = 0; i < n_valid; ++i) {
    const int32_t v = p.written_host_slots[i];
    if (v >= 0) {
      if (cnt == 0) s0 = v;
      else if (cnt == 1) s1 = v;
      else if (cnt == 2) s2 = v;
      else s3 = v;
      ++cnt;
    }
  }
  if (cnt == 0) {
    pdl_launch_dependents();
    return;
  }

  auto matches = [&](int32_t val) -> bool {
    return (val >= 0) && (val == s0 || val == s1 || val == s2 || val == s3);
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t tid_x = int64_t(blockIdx.x) * kInvThreads + tid;
  const int64_t stride_x = int64_t(gridDim.x) * kInvThreads;

  for (int g = static_cast<int>(blockIdx.y); g < p.num_groups; g += static_cast<int>(gridDim.y)) {
    int32_t* dgi = p.dgi_ptrs[g];
    if (dgi == nullptr) continue;

    if ((p.dgi_numel & 3) == 0 && (reinterpret_cast<uintptr_t>(dgi) & 15u) == 0u) {
      const int64_t num_vec = p.dgi_numel >> 2;
      const int4* dgi4 = reinterpret_cast<const int4*>(dgi);
      for (int64_t idx = tid_x; idx < num_vec; idx += stride_x) {
        const int4 v = dgi4[idx];
        const int64_t base = idx << 2;
        if (matches(v.x)) dgi[base + 0] = -1;
        if (matches(v.y)) dgi[base + 1] = -1;
        if (matches(v.z)) dgi[base + 2] = -1;
        if (matches(v.w)) dgi[base + 3] = -1;
      }
    } else {
      for (int64_t idx = tid_x; idx < p.dgi_numel; idx += stride_x) {
        if (matches(dgi[idx])) dgi[idx] = -1;
      }
    }
  }
  pdl_launch_dependents();
}

__global__ __launch_bounds__(kInvThreads) void hisparse_invalidate_hash_kernel(
    const InvalidateParams p) {
  pdl_wait();

  const int n_valid =
      (p.valid_written != nullptr) ? max(0, min(p.valid_written[0], p.num_written)) : p.num_written;
  if (n_valid <= 0) {
    pdl_launch_dependents();
    return;
  }

  extern __shared__ int32_t s_mem[];
  int32_t* s_hash = s_mem;
  int32_t* s_has_any = s_mem + p.hash_size;

  const int tid = static_cast<int>(threadIdx.x);
  const int mask = p.hash_mask;
  const int64_t tid_x = int64_t(blockIdx.x) * kInvThreads + tid;
  const int64_t stride_x = int64_t(gridDim.x) * kInvThreads;

  for (int chunk_start = 0; chunk_start < n_valid; chunk_start += kHashChunkMax) {
    const int chunk_end = min(n_valid, chunk_start + kHashChunkMax);
    for (int i = tid; i < p.hash_size; i += kInvThreads) {
      s_hash[i] = kHashEmpty;
    }
    if (tid == 0) *s_has_any = 0;
    __syncthreads();

    int local_any = 0;
    for (int i = chunk_start + tid; i < chunk_end; i += kInvThreads) {
      const int32_t key = p.written_host_slots[i];
      if (key < 0) continue;
      local_any = 1;
      int h = hash_pow2(key, mask);
      while (true) {
        const int32_t old = atomicCAS(&s_hash[h], kHashEmpty, key);
        if (old == kHashEmpty || old == key) break;
        h = (h + 1) & mask;
      }
    }
    if (local_any != 0) {
      *s_has_any = 1;
    }
    __syncthreads();

    if (*s_has_any == 0) continue;

    for (int g = static_cast<int>(blockIdx.y); g < p.num_groups; g += static_cast<int>(gridDim.y)) {
      int32_t* dgi = p.dgi_ptrs[g];
      if (dgi == nullptr) continue;

      if ((p.dgi_numel & 3) == 0 && (reinterpret_cast<uintptr_t>(dgi) & 15u) == 0u) {
        const int64_t num_vec = p.dgi_numel >> 2;
        const int4* dgi4 = reinterpret_cast<const int4*>(dgi);
        for (int64_t idx = tid_x; idx < num_vec; idx += stride_x) {
          const int4 v = dgi4[idx];
          const int64_t base = idx << 2;
          if (v.x >= 0 && hash_contains(s_hash, mask, v.x)) dgi[base + 0] = -1;
          if (v.y >= 0 && hash_contains(s_hash, mask, v.y)) dgi[base + 1] = -1;
          if (v.z >= 0 && hash_contains(s_hash, mask, v.z)) dgi[base + 2] = -1;
          if (v.w >= 0 && hash_contains(s_hash, mask, v.w)) dgi[base + 3] = -1;
        }
      } else {
        for (int64_t idx = tid_x; idx < p.dgi_numel; idx += stride_x) {
          const int32_t v = dgi[idx];
          if (v >= 0 && hash_contains(s_hash, mask, v)) dgi[idx] = -1;
        }
      }
    }
    if (chunk_end < n_valid) {
      __syncthreads();
    }
  }
  pdl_launch_dependents();
}

void RunHisparseInvalidateWrittenSlots(
    tvm::ffi::TensorView dgi_ptrs,
    tvm::ffi::TensorView written_host_slots,
    tvm::ffi::TensorView valid_written,
    int64_t dgi_numel,
    int32_t has_valid_written) {
  TVM_FFI_ICHECK_EQ(dgi_ptrs.device().device_type, kDLCUDA);
  const int dev_id = dgi_ptrs.device().device_id;
  TVM_FFI_ICHECK_EQ(written_host_slots.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(written_host_slots.device().device_id, dev_id);
  TVM_FFI_ICHECK(is_i64(dgi_ptrs) && dgi_ptrs.ndim() == 1 && dgi_ptrs.IsContiguous());
  TVM_FFI_ICHECK(is_i32(written_host_slots) && written_host_slots.ndim() == 1 &&
                 written_host_slots.IsContiguous());
  TVM_FFI_ICHECK_GE(dgi_numel, 0);

  if (has_valid_written != 0) {
    TVM_FFI_ICHECK_EQ(valid_written.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(valid_written.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_i32(valid_written) && valid_written.ndim() == 1 &&
                   valid_written.size(0) == 1 && valid_written.IsContiguous());
  }

  const int64_t G64 = dgi_ptrs.size(0);
  const int64_t T64 = written_host_slots.size(0);
  if (G64 == 0 || T64 == 0 || dgi_numel == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const int32_t G = static_cast<int32_t>(G64);
  const int32_t T = static_cast<int32_t>(T64);
  const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(G, 65535));
  const int64_t elems_per_cta = 4096;
  const int64_t max_tiles = (dgi_numel + elems_per_cta - 1) / elems_per_cta;

  InvalidateParams p{};
  p.dgi_ptrs = reinterpret_cast<int32_t* const*>(dgi_ptrs.data_ptr());
  p.written_host_slots = static_cast<const int32_t*>(written_host_slots.data_ptr());
  p.valid_written =
      (has_valid_written != 0) ? static_cast<const int32_t*>(valid_written.data_ptr()) : nullptr;
  p.dgi_numel = dgi_numel;
  p.num_groups = G;
  p.num_written = T;

  cudaLaunchConfig_t cfg{};
  cfg.blockDim = dim3(kInvThreads, 1u, 1u);
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  if (T <= kSmallMaxSlots) {
    const int64_t target_x = std::max<int64_t>(1, 1184 / static_cast<int64_t>(grid_y));
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(max_tiles, target_x));
    cfg.gridDim = dim3(grid_x, grid_y, 1u);
    cfg.dynamicSmemBytes = 0u;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, hisparse_invalidate_small_kernel, p));
  } else {
    const int chunk_cap = std::min<int>(T, kHashChunkMax);
    int h_sz = 32;
    const int target_h = std::min(16384, chunk_cap * 4);
    while (h_sz < target_h) h_sz <<= 1;
    p.hash_size = h_sz;
    p.hash_mask = h_sz - 1;
    const size_t smem_bytes = sizeof(int32_t) * static_cast<size_t>(h_sz + 1);
    const int64_t ctas_per_sm = (smem_bytes <= 24u * 1024u) ? 8 : (smem_bytes <= 48u * 1024u ? 4 : 2);
    const int64_t target_x = std::max<int64_t>(1, (148 * ctas_per_sm) / static_cast<int64_t>(grid_y));
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(max_tiles, target_x));
    ensure_dynamic_smem<hisparse_invalidate_hash_kernel>(dev_id, smem_bytes);
    cfg.gridDim = dim3(grid_x, grid_y, 1u);
    cfg.dynamicSmemBytes = smem_bytes;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, hisparse_invalidate_hash_kernel, p));
  }
}

#else
#error "Invalid LAOYAO_HISPARSE_OP (expected 0 or 1)"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_HISPARSE_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunHisparseResolveResidency);
#elif LAOYAO_HISPARSE_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunHisparseInvalidateWrittenSlots);
#endif
