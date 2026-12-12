// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for Lock-Free 3-Stage
// MNNVL Lamport AllGather & ReduceScatter (`lamport_all_gather`, `lamport_reduce_scatter`).
//
// Protocol invariants:
//   - Symmetric buffer: 3 contiguous stages of `stage_bytes` per rank (16B aligned),
//     pre-filled with 32-bit sentinel `0x80000000U` (-0.0 in FP32 / high half BF16/FP16).
//   - GPU-resident state `epochs[5]` (`uint32_t`):
//       [0] = current_stage in {0, 1, 2}
//       [1] = cta_done_cnt  (0 between calls)
//       [2..4] = dirty_packs written in stage 0..2
//   - Payload sanitization replaces any 32-bit word `0x80000000U` with `0x00000000U`
//     before NVLink/NVSwitch transmit so legitimate data never collides with the sentinel.
//   - Bounded CTA grid (`32/64/128` CTAs @ 256 threads, 0 SMEM, 0 stack/spills) with
//     symmetric 512B-aligned contiguous CTA-to-CTA ownership, `st/ld.global.cs` streaming
//     hints, `nanosleep(64)` retry backoff, and last-CTA-wins epoch advance
//     (`atomicAdd(&epochs[1], 1) == gridDim.x - 1`): zero grid-wide spin-waiting,
//     deadlock-free even under heavy dual-stream GEMM contention.
//   - Blackwell PDL: `cudaGridDependencySynchronize()` before reading input/epochs, and
//     `cudaTriggerProgrammaticLaunchCompletion()` strictly after all outputs, dirty-stage
//     sentinel refills, and last-CTA epoch updates are globally fenced.
//   - Large tensors exceeding `stage_bytes` are chunked automatically in 16B pack units
//     inside the host launcher using `rank_stride_packs` (zero temporary copies, CUDA Graph safe).
//
// Build macros:
//   LAOYAO_LAMPORT_OP:    0 = all_gather (dtype-agnostic bitwise), 1 = reduce_scatter
//   LAOYAO_LAMPORT_DTYPE: (only when OP == 1) 0 = bf16, 1 = fp16, 2 = fp32

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_LAMPORT_OP
#error "LAOYAO_LAMPORT_OP must be defined (0=all_gather, 1=reduce_scatter)"
#endif

#if LAOYAO_LAMPORT_OP == 1 && !defined(LAOYAO_LAMPORT_DTYPE)
#error "LAOYAO_LAMPORT_DTYPE must be defined for reduce_scatter (0=bf16, 1=fp16, 2=fp32)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kSentinelU32 = 0x80000000u;
constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxWorldSize = 8u;
constexpr uint32_t kMaxCtasSmall = 32u;         // <= 512 KiB/rank (~22% of 148 B300 SMs)
constexpr uint32_t kMaxCtasMed = 64u;           // <= 1 MiB/rank   (t_ep=64)
constexpr uint32_t kMaxCtasLarge = 128u;        // >  1 MiB/rank   (saturates B300 NVLink 5 @ 800 GB/s)
constexpr uint32_t kSmallPacksThresh = 32768u;  // 512 KiB / 16 B
constexpr uint32_t kMedPacksThresh = 65536u;    // 1 MiB / 16 B
constexpr uint32_t kPollSleepNs = 64u;          // throttle retry polls to protect L2/NVLink RX port

struct LamportParams {
  const uint4* in_ptr;
  uint4* out_ptr;
  uint64_t peer_ptrs[kMaxWorldSize];  // ring-rotated on host: [0]=self, [s]=(rank+s)%W
  uint64_t mc_base;
  uint32_t* epochs;
  uint64_t stage_packs;
  uint64_t rank_stride_packs;
  uint32_t chunk_packs;
  uint32_t rank;
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ uint4 sanitize_pack(uint4 v) {
  if (v.x == kSentinelU32) v.x = 0u;
  if (v.y == kSentinelU32) v.y = 0u;
  if (v.z == kSentinelU32) v.z = 0u;
  if (v.w == kSentinelU32) v.w = 0u;
  return v;
}

__device__ __forceinline__ bool is_dirty_pack(const uint4& v) {
  return (v.x == kSentinelU32) | (v.y == kSentinelU32) |
         (v.z == kSentinelU32) | (v.w == kSentinelU32);
}

__device__ __forceinline__ uint4 ld_cs_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_volatile_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_cs_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void cta_pack_range(
    uint32_t total_packs,
    uint32_t& beg,
    uint32_t& end) {
  // Align CTA boundaries to 32-pack (512B warp-coalesced) sectors for full HBM/NVLink bursts.
  const uint32_t sectors = (total_packs + 31u) >> 5;
  const uint32_t q = sectors / gridDim.x;
  const uint32_t r = sectors - q * gridDim.x;
  const uint32_t s_beg = blockIdx.x * q + (blockIdx.x < r ? blockIdx.x : r);
  const uint32_t s_end = s_beg + q + (blockIdx.x < r ? 1u : 0u);
  beg = s_beg << 5;
  end = s_end << 5;
  if (beg > total_packs) beg = total_packs;
  if (end > total_packs) end = total_packs;
}

__device__ __forceinline__ void clear_dirty_stage(
    uint4* dirty_local,
    uint32_t dirty_packs) {
  uint32_t beg, end;
  cta_pack_range(dirty_packs, beg, end);
  const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
  uint32_t i = beg + threadIdx.x;
  for (; i + kBlockThreads * 3u < end; i += kBlockThreads * 4u) {
    st_cs_u32x4(dirty_local + i, sentinel);
    st_cs_u32x4(dirty_local + i + kBlockThreads, sentinel);
    st_cs_u32x4(dirty_local + i + kBlockThreads * 2u, sentinel);
    st_cs_u32x4(dirty_local + i + kBlockThreads * 3u, sentinel);
  }
  for (; i < end; i += kBlockThreads) {
    st_cs_u32x4(dirty_local + i, sentinel);
  }
}

__device__ __forceinline__ void finish_cta_and_advance_epoch(
    uint32_t* epochs,
    uint32_t cur_stage,
    uint32_t total_packs) {
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0u) {
    const uint32_t done = atomicAdd(&epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      epochs[2u + cur_stage] = total_packs;
      epochs[0] = (cur_stage + 1u == 3u) ? 0u : (cur_stage + 1u);
      epochs[1] = 0u;
      __threadfence();
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int kWorldSize>
__device__ __forceinline__ int ring_peer(uint32_t rank, int step) {
  const int dst = static_cast<int>(rank) + step;
  return dst < kWorldSize ? dst : (dst - kWorldSize);
}

struct StageCtx {
  uint32_t cur_stage;
  uint32_t dirty_packs;
  uint32_t beg;
  uint32_t end;
  uint64_t cur_off;
  uint64_t rank_off;
  const uint4* cur_local;
  uint4* dirty_local;
};

__device__ __forceinline__ StageCtx load_stage_ctx(const LamportParams& p) {
  StageCtx ctx{};
  ctx.cur_stage = p.epochs[0];
  const uint32_t dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.dirty_packs = p.epochs[2u + dirty_stage];
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  const uint64_t dirty_off = static_cast<uint64_t>(dirty_stage) * p.stage_packs;
  ctx.rank_off = static_cast<uint64_t>(p.rank) * p.chunk_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + dirty_off;
  cta_pack_range(p.chunk_packs, ctx.beg, ctx.end);
  return ctx;
}

template <int kWorldSize>
__device__ __forceinline__ void poll_peers_batch(
    const uint4* cur_local,
    uint32_t rank,
    uint32_t n,
    uint32_t i,
    uint4 (&vals)[kWorldSize - 1]) {
#pragma unroll
  for (int s = 1; s < kWorldSize; ++s) {
    const int src = ring_peer<kWorldSize>(rank, s);
    vals[s - 1] = ld_volatile_u32x4(cur_local + static_cast<uint64_t>(src) * n + i);
  }
}

template <void (*LaunchChunk2)(const LamportParams&, cudaStream_t),
          void (*LaunchChunk4)(const LamportParams&, cudaStream_t),
          void (*LaunchChunk6)(const LamportParams&, cudaStream_t),
          void (*LaunchChunk8)(const LamportParams&, cudaStream_t)>
inline void dispatch_lamport_chunks(
    LamportParams& base,
    int dev_id,
    int64_t world_size,
    uint64_t total_shard_packs) {
  const uint64_t max_chunk_packs = base.stage_packs / static_cast<uint64_t>(world_size);
  TVM_FFI_ICHECK(max_chunk_packs >= 1u);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  base.rank_stride_packs = total_shard_packs;
  for (uint64_t off = 0u; off < total_shard_packs; off += max_chunk_packs) {
    LamportParams chunk = base;
    chunk.in_ptr = base.in_ptr + off;
    chunk.out_ptr = base.out_ptr + off;
    const uint64_t rem = total_shard_packs - off;
    chunk.chunk_packs = static_cast<uint32_t>(rem < max_chunk_packs ? rem : max_chunk_packs);
    switch (world_size) {
      case 2: LaunchChunk2(chunk, stream); break;
      case 4: LaunchChunk4(chunk, stream); break;
      case 6: LaunchChunk6(chunk, stream); break;
      case 8: LaunchChunk8(chunk, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

// ---------------------------------------------------------------------------
// Host Utilities & Validation
// ---------------------------------------------------------------------------

inline uint32_t choose_grid_ctas(uint32_t chunk_packs) {
  const uint32_t max_ctas = (chunk_packs <= kSmallPacksThresh)
                                ? kMaxCtasSmall
                                : (chunk_packs <= kMedPacksThresh ? kMaxCtasMed : kMaxCtasLarge);
  const uint32_t needed = (chunk_packs + kBlockThreads - 1u) / kBlockThreads;
  return needed < 1u ? 1u : (needed < max_ctas ? needed : max_ctas);
}

inline cudaLaunchConfig_t make_pdl_launch_cfg(
    uint32_t grid_ctas,
    cudaStream_t stream,
    cudaLaunchAttribute* attr) {
  attr->id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr->val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas);
  cfg.blockDim = dim3(kBlockThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

inline uint64_t tensor_nbytes(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  TVM_FFI_ICHECK(dt.lanes == 1 && (dt.bits % 8) == 0);
  uint64_t elems = 1;
  for (int i = 0; i < t.ndim(); ++i) {
    elems *= static_cast<uint64_t>(t.size(i));
  }
  return elems * static_cast<uint64_t>(dt.bits / 8);
}

inline void validate_common_comm_args(
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& out,
    const tvm::ffi::TensorView& peer_ptrs_cpu,
    const tvm::ffi::TensorView& epochs,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes,
    LamportParams& base_params) {
  TVM_FFI_ICHECK(x.device().device_type == kDLCUDA && out.device().device_type == kDLCUDA);
  TVM_FFI_ICHECK_EQ(x.device().device_id, out.device().device_id);
  TVM_FFI_ICHECK(x.IsContiguous() && out.IsContiguous());
  TVM_FFI_ICHECK(
      world_size == 2 || world_size == 4 || world_size == 6 || world_size == 8)
      << "lamport comm supports world_size in {2, 4, 6, 8}, got " << world_size;
  TVM_FFI_ICHECK(rank >= 0 && rank < world_size);
  TVM_FFI_ICHECK(stage_bytes > 0 && (stage_bytes % 16) == 0 &&
                 stage_bytes >= world_size * 16);

  TVM_FFI_ICHECK(peer_ptrs_cpu.device().device_type == kDLCPU &&
                 peer_ptrs_cpu.ndim() == 1 && peer_ptrs_cpu.IsContiguous() &&
                 peer_ptrs_cpu.size(0) == world_size);
  const DLDataType p_dt = peer_ptrs_cpu.dtype();
  TVM_FFI_ICHECK(p_dt.code == kDLInt && p_dt.bits == 64 && p_dt.lanes == 1);

  TVM_FFI_ICHECK(epochs.device().device_type == kDLCUDA &&
                 epochs.device().device_id == x.device().device_id &&
                 epochs.ndim() == 1 && epochs.IsContiguous() && epochs.size(0) == 5);
  const DLDataType e_dt = epochs.dtype();
  TVM_FFI_ICHECK((e_dt.code == kDLInt || e_dt.code == kDLUInt) && e_dt.bits == 32 &&
                 e_dt.lanes == 1);

  const uint64_t x_addr = reinterpret_cast<uint64_t>(x.data_ptr());
  const uint64_t out_addr = reinterpret_cast<uint64_t>(out.data_ptr());
  TVM_FFI_ICHECK((x_addr & 15u) == 0u && (out_addr & 15u) == 0u)
      << "lamport comm requires 16-byte aligned input and output pointers";

  const int64_t* peers = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int64_t s = 0; s < world_size; ++s) {
    const int64_t r = (rank + s) % world_size;
    const uint64_t ptr = static_cast<uint64_t>(peers[r]);
    TVM_FFI_ICHECK(ptr != 0u && (ptr & 15u) == 0u);
    base_params.peer_ptrs[s] = ptr;
  }
  for (int64_t s = world_size; s < static_cast<int64_t>(kMaxWorldSize); ++s) {
    base_params.peer_ptrs[s] = 0u;
  }

  const uint64_t mc_u64 = static_cast<uint64_t>(mc_base);
  TVM_FFI_ICHECK(mc_u64 == 0u || (mc_u64 & 15u) == 0u);

  base_params.in_ptr = static_cast<const uint4*>(x.data_ptr());
  base_params.out_ptr = static_cast<uint4*>(out.data_ptr());
  base_params.mc_base = mc_u64;
  base_params.epochs = static_cast<uint32_t*>(epochs.data_ptr());
  base_params.stage_packs = static_cast<uint64_t>(stage_bytes) / 16u;
  base_params.rank = static_cast<uint32_t>(rank);
}

#if LAOYAO_LAMPORT_OP == 0
// ===========================================================================
// Mode 0: MNNVL Lamport AllGather (dtype-agnostic 128-bit bitwise + sanitize)
// ===========================================================================

__device__ __forceinline__ void st_multimem_relaxed_sys_u32x4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

template <int kWorldSize, bool kUseMulticast>
__device__ __forceinline__ void ag_send_pack(
    const LamportParams& p,
    uint4* mc_rank_base,
    uint64_t stage_off_packs,
    uint64_t rank_off_packs,
    uint32_t idx,
    const uint4& v) {
  if constexpr (kUseMulticast) {
    st_multimem_relaxed_sys_u32x4(mc_rank_base + idx, v);
  } else {
    const uint64_t dst_off = stage_off_packs + rank_off_packs + idx;
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s) {
      uint4* peer_dst = reinterpret_cast<uint4*>(p.peer_ptrs[s]) + dst_off;
      st_relaxed_sys_u32x4(peer_dst, v);
    }
  }
}

template <int kWorldSize, bool kUseMulticast>
__device__ __forceinline__ void ag_send_tile(
    const LamportParams& p,
    uint4* mc_rank_base,
    uint4* out_own,
    uint64_t cur_off,
    uint64_t rank_off,
    uint32_t beg,
    uint32_t end) {
  uint32_t idx = beg + threadIdx.x;
  for (; idx + kBlockThreads < end; idx += kBlockThreads * 2u) {
    const uint4 v0 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx));
    const uint4 v1 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx + kBlockThreads));
    ag_send_pack<kWorldSize, kUseMulticast>(p, mc_rank_base, cur_off, rank_off, idx, v0);
    ag_send_pack<kWorldSize, kUseMulticast>(
        p, mc_rank_base, cur_off, rank_off, idx + kBlockThreads, v1);
    st_cs_u32x4(out_own + idx, v0);
    st_cs_u32x4(out_own + idx + kBlockThreads, v1);
  }
  for (; idx < end; idx += kBlockThreads) {
    const uint4 v = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx));
    ag_send_pack<kWorldSize, kUseMulticast>(p, mc_rank_base, cur_off, rank_off, idx, v);
    st_cs_u32x4(out_own + idx, v);
  }
}

template <int kWorldSize>
__device__ __forceinline__ void ag_poll_tile(
    const LamportParams& p,
    const uint4* cur_local,
    uint32_t n,
    uint32_t beg,
    uint32_t end) {
  for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
    uint4 vals[kWorldSize - 1];
    poll_peers_batch<kWorldSize>(cur_local, p.rank, n, i, vals);

    uint32_t pending = 0u;
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s) {
      if (!is_dirty_pack(vals[s - 1])) {
        const int src = ring_peer<kWorldSize>(p.rank, s);
        st_cs_u32x4(p.out_ptr + static_cast<uint64_t>(src) * p.rank_stride_packs + i,
                    vals[s - 1]);
      } else {
        pending |= (1u << s);
      }
    }

    while (pending != 0u) {
      asm volatile("nanosleep.u32 %0;" ::"r"(kPollSleepNs));
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        if (pending & (1u << s)) {
          const int src = ring_peer<kWorldSize>(p.rank, s);
          const uint4 v = ld_volatile_u32x4(cur_local + static_cast<uint64_t>(src) * n + i);
          if (!is_dirty_pack(v)) {
            st_cs_u32x4(p.out_ptr + static_cast<uint64_t>(src) * p.rank_stride_packs + i, v);
            pending ^= (1u << s);
          }
        }
      }
    }
  }
}

template <int kWorldSize, bool kUseMulticast>
__global__ void __launch_bounds__(kBlockThreads, 2)
lamport_all_gather_kernel(LamportParams p) {
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t n = p.chunk_packs;
  uint4* const mc_rank_base =
      kUseMulticast ? (reinterpret_cast<uint4*>(p.mc_base) + ctx.cur_off + ctx.rank_off) : nullptr;
  uint4* const out_own = p.out_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs;

  ag_send_tile<kWorldSize, kUseMulticast>(
      p, mc_rank_base, out_own, ctx.cur_off, ctx.rank_off, ctx.beg, ctx.end);
  if (ctx.dirty_packs > 0u) {
    clear_dirty_stage(ctx.dirty_local, ctx.dirty_packs);
  }
  ag_poll_tile<kWorldSize>(p, ctx.cur_local, n, ctx.beg, ctx.end);

  finish_cta_and_advance_epoch(p.epochs, ctx.cur_stage, n * static_cast<uint32_t>(kWorldSize));
}

template <int kWorldSize>
void launch_ag_chunk(const LamportParams& p, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(choose_grid_ctas(p.chunk_packs), stream, &attr);
  cudaError_t err = (p.mc_base != 0u)
                        ? cudaLaunchKernelEx(&cfg, lamport_all_gather_kernel<kWorldSize, true>, p)
                        : cudaLaunchKernelEx(&cfg, lamport_all_gather_kernel<kWorldSize, false>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather launch failed: " << cudaGetErrorString(err);
}

void RunLamportAllGather(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes) {
  LamportParams base{};
  validate_common_comm_args(
      x, out, peer_ptrs_cpu, epochs, mc_base, rank, world_size, stage_bytes, base);

  const uint64_t x_nbytes = tensor_nbytes(x);
  TVM_FFI_ICHECK((x_nbytes % 16u) == 0u)
      << "lamport_all_gather requires x.nbytes % 16 == 0, got " << x_nbytes;
  TVM_FFI_ICHECK_EQ(tensor_nbytes(out), x_nbytes * static_cast<uint64_t>(world_size));
  if (x_nbytes == 0u) return;

  dispatch_lamport_chunks<
      launch_ag_chunk<2>, launch_ag_chunk<4>, launch_ag_chunk<6>, launch_ag_chunk<8>>(
      base, x.device().device_id, world_size, x_nbytes / 16u);
}

#else
// ===========================================================================
// Mode 1: MNNVL Lamport ReduceScatter (P2P one-shot + FP32 accumulation)
// ===========================================================================

#if LAOYAO_LAMPORT_DTYPE == 0 || LAOYAO_LAMPORT_DTYPE == 1
struct ReduceTraits {
  static constexpr int kAccElems = 8;
  static inline bool check_dtype(const DLDataType& dt) {
    constexpr uint8_t kCode = (LAOYAO_LAMPORT_DTYPE == 0) ? kDLBfloat : kDLFloat;
    return dt.code == kCode && dt.bits == 16 && dt.lanes == 1;
  }
  static __device__ __forceinline__ float2 word_to_f2(uint32_t w) {
#if LAOYAO_LAMPORT_DTYPE == 0
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
#else
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
#endif
  }
  static __device__ __forceinline__ uint32_t f2_to_word(float2 f) {
#if LAOYAO_LAMPORT_DTYPE == 0
    const __nv_bfloat162 v = __float22bfloat162_rn(f);
#else
    const __half2 v = __float22half2_rn(f);
#endif
    return *reinterpret_cast<const uint32_t*>(&v);
  }
  static __device__ __forceinline__ void unpack_init(float (&acc)[8], const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = word_to_f2(w[i]);
      acc[2 * i] = f.x;
      acc[2 * i + 1] = f.y;
    }
  }
  static __device__ __forceinline__ void unpack_add(float (&acc)[8], const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = word_to_f2(w[i]);
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }
  static __device__ __forceinline__ uint4 pack_out(const float (&acc)[8]) {
    return make_uint4(
        f2_to_word(make_float2(acc[0], acc[1])),
        f2_to_word(make_float2(acc[2], acc[3])),
        f2_to_word(make_float2(acc[4], acc[5])),
        f2_to_word(make_float2(acc[6], acc[7])));
  }
};
#elif LAOYAO_LAMPORT_DTYPE == 2
struct ReduceTraits {
  static constexpr int kAccElems = 4;
  static inline bool check_dtype(const DLDataType& dt) {
    return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
  }
  static __device__ __forceinline__ void unpack_init(float (&acc)[4], const uint4& v) {
    acc[0] = __uint_as_float(v.x);
    acc[1] = __uint_as_float(v.y);
    acc[2] = __uint_as_float(v.z);
    acc[3] = __uint_as_float(v.w);
  }
  static __device__ __forceinline__ void unpack_add(float (&acc)[4], const uint4& v) {
    acc[0] += __uint_as_float(v.x);
    acc[1] += __uint_as_float(v.y);
    acc[2] += __uint_as_float(v.z);
    acc[3] += __uint_as_float(v.w);
  }
  static __device__ __forceinline__ uint4 pack_out(const float (&acc)[4]) {
    return make_uint4(
        __float_as_uint(acc[0]),
        __float_as_uint(acc[1]),
        __float_as_uint(acc[2]),
        __float_as_uint(acc[3]));
  }
};
#else
#error "LAOYAO_LAMPORT_DTYPE must be 0 (bf16), 1 (fp16), or 2 (fp32)"
#endif

template <int kWorldSize>
__device__ __forceinline__ void rs_send_tile(
    const LamportParams& p,
    uint64_t cur_off,
    uint64_t rank_off,
    uint32_t beg,
    uint32_t end) {
  // Batch-load all (W-1) remote shards in parallel before issuing P2P stores so
  // `st.relaxed.sys` memory clobbers never serialize DRAM loads across peers.
  for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
    uint4 sv[kWorldSize - 1];
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s) {
      const int dst = ring_peer<kWorldSize>(p.rank, s);
      sv[s - 1] = ld_cs_u32x4(
          p.in_ptr + static_cast<uint64_t>(dst) * p.rank_stride_packs + i);
    }
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s) {
      uint4* peer_dst = reinterpret_cast<uint4*>(p.peer_ptrs[s]) + cur_off + rank_off + i;
      st_relaxed_sys_u32x4(peer_dst, sanitize_pack(sv[s - 1]));
    }
  }
}

template <int kWorldSize>
__device__ __forceinline__ void rs_poll_tile(
    const LamportParams& p,
    const uint4* cur_local,
    const uint4* in_own,
    uint32_t n,
    uint32_t beg,
    uint32_t end) {
  for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
    const uint4 local_v = ld_cs_u32x4(in_own + i);
    uint4 vals[kWorldSize - 1];
    poll_peers_batch<kWorldSize>(cur_local, p.rank, n, i, vals);

    float acc[ReduceTraits::kAccElems];
    ReduceTraits::unpack_init(acc, local_v);

    uint32_t pending = 0u;
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s) {
      if (!is_dirty_pack(vals[s - 1])) {
        ReduceTraits::unpack_add(acc, vals[s - 1]);
      } else {
        pending |= (1u << s);
      }
    }

    while (pending != 0u) {
      asm volatile("nanosleep.u32 %0;" ::"r"(kPollSleepNs));
#pragma unroll
      for (int s = 1; s < kWorldSize; ++s) {
        if (pending & (1u << s)) {
          const int src = ring_peer<kWorldSize>(p.rank, s);
          const uint4 v = ld_volatile_u32x4(cur_local + static_cast<uint64_t>(src) * n + i);
          if (!is_dirty_pack(v)) {
            ReduceTraits::unpack_add(acc, v);
            pending ^= (1u << s);
          }
        }
      }
    }

    st_cs_u32x4(p.out_ptr + i, ReduceTraits::pack_out(acc));
  }
}

template <int kWorldSize>
__global__ void __launch_bounds__(kBlockThreads, 2)
lamport_reduce_scatter_kernel(LamportParams p) {
  pdl_wait();
  const StageCtx ctx = load_stage_ctx(p);
  const uint32_t n = p.chunk_packs;
  const uint4* const in_own = p.in_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs;

  rs_send_tile<kWorldSize>(p, ctx.cur_off, ctx.rank_off, ctx.beg, ctx.end);
  if (ctx.dirty_packs > 0u) {
    clear_dirty_stage(ctx.dirty_local, ctx.dirty_packs);
  }
  rs_poll_tile<kWorldSize>(p, ctx.cur_local, in_own, n, ctx.beg, ctx.end);

  finish_cta_and_advance_epoch(p.epochs, ctx.cur_stage, n * static_cast<uint32_t>(kWorldSize));
}

template <int kWorldSize>
void launch_rs_chunk(const LamportParams& p, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(choose_grid_ctas(p.chunk_packs), stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_reduce_scatter_kernel<kWorldSize>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_reduce_scatter launch failed: " << cudaGetErrorString(err);
}

void RunLamportReduceScatter(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView epochs,
    int64_t mc_base,
    int64_t rank,
    int64_t world_size,
    int64_t stage_bytes) {
  TVM_FFI_ICHECK(ReduceTraits::check_dtype(x.dtype()) && ReduceTraits::check_dtype(out.dtype()))
      << "lamport_reduce_scatter dtype mismatch";

  LamportParams base{};
  validate_common_comm_args(
      x, out, peer_ptrs_cpu, epochs, mc_base, rank, world_size, stage_bytes, base);

  const uint64_t out_nbytes = tensor_nbytes(out);
  TVM_FFI_ICHECK((out_nbytes % 16u) == 0u)
      << "lamport_reduce_scatter requires shard nbytes % 16 == 0, got " << out_nbytes;
  TVM_FFI_ICHECK_EQ(tensor_nbytes(x), out_nbytes * static_cast<uint64_t>(world_size));
  if (out_nbytes == 0u) return;

  dispatch_lamport_chunks<
      launch_rs_chunk<2>, launch_rs_chunk<4>, launch_rs_chunk<6>, launch_rs_chunk<8>>(
      base, x.device().device_id, world_size, out_nbytes / 16u);
}

#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_LAMPORT_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportAllGather);
#else
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunLamportReduceScatter);
#endif
