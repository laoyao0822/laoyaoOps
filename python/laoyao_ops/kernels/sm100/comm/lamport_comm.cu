// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for MNNVL Lamport
// AllGather & ReduceScatter (`lamport_all_gather`, `lamport_reduce_scatter`).
//
// Two size-specialized regimes sharing the same 3-stage symmetric allocation
// (`3 * stage_bytes` data + `288 KiB` 128B-isolated per-CTA sync flags):
//   1. Direct 3-Stage Lock-Free Lamport (Decode / small & medium payloads):
//      256 threads/CTA, bounded SM footprint (<= 32/64 CTAs for <= 1 MiB/rk),
//      zero entry barrier, sentinel `0x80000000U`, overlapped `prev1` dirty-stage
//      clearing, NVSwitch `multimem.st` broadcast for AG (+ loopback poll).
//   2. Single-Launch CTA-Major Large-Payload Path (`total_bytes >= 48 MiB` RS,
//      `total_bytes > stage_bytes` AG; `stage_bytes >= 1 MiB`; 96 CTAs x 512 threads):
//      Reuses stages 0+1 (`<= 2 * stage_bytes`, leaving stage 2 clean sentinel for
//      seamless Direct <-> Large transitions) with disjoint CTA-major slices
//      (`cta_cap_packs = (2 * stage_packs / 96) & ~31`), zero sentinel clearing,
//      zero payload sanitization, and unified per-CTA credit/enter sync:
//        - ReduceScatter (`W in {2, 4, 6, 8}`): 1-Hop peer-by-peer 4x-unrolled P2P
//          burst into packed `(W - 1)` slots + 1 fence + 2x-unrolled exact FP32
//          reduction (0 ULP vs FP32 reference).
//        - AllGather (`W in {2, 4, 8}`): log2(W)-Hop Recursive-Doubling Hypercube
//          (3 hops on W=8) with fused single-read `out` stores and `ld.cs` on dead RX
//          (bit-exact with `dist.all_gather_single`).
//
// GPU-resident state `epochs[7]` (`uint32_t`):
//   [0] = cur_stage in {0, 1, 2}
//   [1] = cta_done_cnt  (0 between calls)
//   [2..4] = dirty_packs in stage 0..2
//   [5] = large_epoch   (monotonic counter for Large path, starts at 0)
//   [6] = last_was_large (0 after Direct, 1 after Large)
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
constexpr uint32_t kMaxCtasSmall = 32u;          // <= 512 KiB/rank (~22% of 148 B300 SMs)
constexpr uint32_t kMaxCtasMed = 64u;            // <= 1 MiB/rank
constexpr uint32_t kMaxCtasLarge = 148u;         // >  1 MiB/rank (Direct mode)
constexpr uint32_t kSmallPacksThresh = 32768u;   // 512 KiB / 16 B
constexpr uint32_t kMedPacksThresh = 65536u;     // 1 MiB / 16 B
constexpr uint32_t kPollSleepNs = 64u;           // throttle retry polls to protect L2/NVLink RX

// Large-payload CTA-major single-buffer parameters (must match api/comm.py _LARGE_FLAG_BYTES):
constexpr uint32_t kLargeCtas = 96u;             // ~65% of 148 B300 SMs
constexpr uint32_t kLargeThreads = 512u;
constexpr uint32_t kLargeFlagsPerCta = 24u;      // [0..7]=data, [8..15]=credit, [16..23]=enter
constexpr uint32_t kFlagStrideU32 = 32u;         // 128B cache-line isolated per flag
constexpr uint64_t kLargeMinStageBytes = 1024ull * 1024ull;  // keep tiny stage_bytes on Direct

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

__device__ __forceinline__ void st_g_u32x4(uint4* ptr, const uint4& v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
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

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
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

template <uint32_t kThreads>
__device__ __forceinline__ void clear_stage_sentinel(
    uint4* dirty_local,
    uint32_t dirty_packs) {
  uint32_t beg, end;
  cta_pack_range(dirty_packs, beg, end);
  const uint4 sentinel = make_uint4(kSentinelU32, kSentinelU32, kSentinelU32, kSentinelU32);
  uint32_t i = beg + threadIdx.x;
  for (; i + kThreads * 3u < end; i += kThreads * 4u) {
    st_cs_u32x4(dirty_local + i, sentinel);
    st_cs_u32x4(dirty_local + i + kThreads, sentinel);
    st_cs_u32x4(dirty_local + i + kThreads * 2u, sentinel);
    st_cs_u32x4(dirty_local + i + kThreads * 3u, sentinel);
  }
  for (; i < end; i += kThreads) {
    st_cs_u32x4(dirty_local + i, sentinel);
  }
}

__device__ __forceinline__ void finish_direct_cta_and_advance_epoch(
    uint32_t* epochs,
    uint32_t cur_stage,
    uint32_t dirty_stage,
    uint32_t next_stage,
    uint32_t cur_dirty_packs) {
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0u) {
    const uint32_t done = atomicAdd(&epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      epochs[2u + dirty_stage] = 0u;
      epochs[2u + next_stage] = 0u;
      epochs[2u + cur_stage] = cur_dirty_packs;
      epochs[0] = next_stage;
      epochs[6] = 0u;  // last_was_large = 0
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

// Compile-time unrolled lookup avoids spilling LamportParams to local stack on dynamic indices.
template <int kWorldSize>
__device__ __forceinline__ uint64_t select_peer_ptr(const LamportParams& p, uint32_t idx) {
  uint64_t ptr = p.peer_ptrs[0];
#pragma unroll
  for (int s = 1; s < kWorldSize; ++s) {
    if (idx == static_cast<uint32_t>(s)) ptr = p.peer_ptrs[s];
  }
  return ptr;
}

template <int kWorldSize>
__device__ __forceinline__ uint64_t peer_base_of(const LamportParams& p, uint32_t target) {
  const uint32_t diff =
      (target >= p.rank) ? (target - p.rank) : (target + static_cast<uint32_t>(kWorldSize) - p.rank);
  return select_peer_ptr<kWorldSize>(p, diff);
}

__device__ __forceinline__ uint32_t* large_flag_ptr(
    uint64_t base_plus_flag_off,
    uint32_t cta,
    uint32_t idx) {
  return reinterpret_cast<uint32_t*>(base_plus_flag_off) +
         (static_cast<uint64_t>(cta) * kLargeFlagsPerCta + idx) * kFlagStrideU32;
}

__device__ __forceinline__ uint64_t compute_cta_cap_packs(uint64_t stage_packs) {
  return ((2ull * stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
}

// Unified entry sync for all Large-path kernels (AG Hypercube & RS 1-Hop):
//   - Steady-state Large -> Large: wait per-CTA credit_free from all W-1 peers (0 ns in flight).
//   - First Large or Direct -> Large: 1-hop enter_ready barrier so all peers finish prior Direct
//     reads, and restore stage 2 to sentinel if dirty so Large->Direct always starts clean.
template <int kWorldSize>
__device__ __forceinline__ uint32_t large_enter_sync(
    const LamportParams& p,
    uint64_t flag_off) {
  const uint64_t self_base = p.peer_ptrs[0];
  const uint32_t ep = p.epochs[5] + 1u;
  const uint32_t last_was_large = p.epochs[6];
  if (last_was_large == 0u) {
    if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
      const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
      st_rel_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, 16u + p.rank), ep);
      const int src = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
      while (static_cast<int32_t>(
                 ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, 16u + src)) - ep) <
             0) {
      }
    }
    __syncthreads();
    const uint32_t dirty2 = p.epochs[4];
    if (dirty2 > 0u) {
      clear_stage_sentinel<kLargeThreads>(
          reinterpret_cast<uint4*>(self_base) + 2ull * p.stage_packs, dirty2);
    }
  } else {
    if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
      const int peer = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
      while (static_cast<int32_t>(
                 ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, 8u + peer)) -
                 (ep - 1u)) < 0) {
      }
    }
    __syncthreads();
  }
  return ep;
}

// Unified exit sync for all Large-path kernels:
//   - Fences local out_ptr stores & stage-2 clears, sends credit_free=ep to all W-1 peers,
//     and updates epochs[0..6] on last CTA (marking stages 0 & 1 dirty and pointing cur_stage=2).
template <int kWorldSize>
__device__ __forceinline__ void large_exit_sync(
    const LamportParams& p,
    uint64_t flag_off,
    uint32_t ep,
    uint64_t cta_cap_packs) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
    st_rel_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, 8u + p.rank), ep);
  }
  if (threadIdx.x == 0u) {
    const uint32_t done = atomicAdd(&p.epochs[1], 1u) + 1u;
    if (done == gridDim.x) {
      const uint64_t used_packs = static_cast<uint64_t>(kLargeCtas) * cta_cap_packs;
      const uint32_t d0 = static_cast<uint32_t>(
          used_packs < p.stage_packs ? used_packs : p.stage_packs);
      const uint32_t d1 = static_cast<uint32_t>(
          used_packs > p.stage_packs ? (used_packs - p.stage_packs) : 0ull);
      if (d0 > p.epochs[2]) p.epochs[2] = d0;
      if (d1 > p.epochs[3]) p.epochs[3] = d1;
      p.epochs[4] = 0u;
      p.epochs[0] = 2u;   // stage 2 is guaranteed clean sentinel for next Direct call
      p.epochs[5] = ep;   // advance monotonic large_epoch
      p.epochs[6] = 1u;   // last_was_large = 1
      p.epochs[1] = 0u;
      __threadfence();
    }
  }
  __syncthreads();
  pdl_trigger();
}

struct StageCtx {
  uint32_t cur_stage;
  uint32_t dirty_stage;
  uint32_t next_stage;
  uint32_t dirty_packs;
  uint32_t next_dirty_packs;
  uint32_t beg;
  uint32_t end;
  uint64_t cur_off;
  uint64_t rank_off;
  uint4* cur_local;
  uint4* dirty_local;
  uint4* next_local;
};

__device__ __forceinline__ StageCtx load_stage_ctx(const LamportParams& p) {
  StageCtx ctx{};
  ctx.cur_stage = p.epochs[0];
  // Clear `prev1 = (cur_stage + 2) % 3` after send (guaranteed untouched by peers until cur+2).
  // If transitioning directly from Large (stages 0 & 1 dirty, cur_stage = 2), `next_stage = 0`
  // has `next_dirty_packs > 0` and is cleared BEFORE send(cur_stage) (zero race with peers!).
  ctx.dirty_stage = (ctx.cur_stage == 0u) ? 2u : (ctx.cur_stage - 1u);
  ctx.next_stage = (ctx.cur_stage + 1u == 3u) ? 0u : (ctx.cur_stage + 1u);
  ctx.dirty_packs = p.epochs[2u + ctx.dirty_stage];
  ctx.next_dirty_packs = p.epochs[2u + ctx.next_stage];
  ctx.cur_off = static_cast<uint64_t>(ctx.cur_stage) * p.stage_packs;
  const uint64_t dirty_off = static_cast<uint64_t>(ctx.dirty_stage) * p.stage_packs;
  const uint64_t next_off = static_cast<uint64_t>(ctx.next_stage) * p.stage_packs;
  ctx.rank_off = static_cast<uint64_t>(p.rank) * p.chunk_packs;
  uint4* const local_base = reinterpret_cast<uint4*>(p.peer_ptrs[0]);
  ctx.cur_local = local_base + ctx.cur_off;
  ctx.dirty_local = local_base + dirty_off;
  ctx.next_local = local_base + next_off;
  cta_pack_range(p.chunk_packs, ctx.beg, ctx.end);
  return ctx;
}

// On first Direct call after Large, restore next_stage (stage 0) BEFORE send(cur_stage)
// so peers cannot enter next_stage before our local sentinel refill is globally visible.
__device__ __forceinline__ void clear_next_stage_if_dirty(const StageCtx& ctx) {
  if (ctx.next_dirty_packs > 0u) {
    clear_stage_sentinel<kBlockThreads>(ctx.next_local, ctx.next_dirty_packs);
    __syncthreads();
    if (threadIdx.x == 0u) {
      __threadfence_system();
    }
    __syncthreads();
  }
}

template <int kWorldSize, int kStartStep>
__device__ __forceinline__ void poll_peers_batch(
    const uint4* base,
    uint32_t rank,
    uint64_t rank_stride,
    uint32_t i,
    uint4 (&vals)[kWorldSize - kStartStep]) {
#pragma unroll
  for (int s = kStartStep; s < kWorldSize; ++s) {
    const int src = ring_peer<kWorldSize>(rank, s);
    vals[s - kStartStep] = ld_volatile_u32x4(base + static_cast<uint64_t>(src) * rank_stride + i);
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

inline uint64_t max_large_chunk_packs(uint64_t stage_packs, int64_t world_size) {
  const uint64_t cta_cap = ((2ull * stage_packs) / static_cast<uint64_t>(kLargeCtas)) & ~31ull;
  const uint64_t max_cta_packs = (cta_cap / static_cast<uint64_t>(world_size - 1)) & ~31ull;
  return max_cta_packs * static_cast<uint64_t>(kLargeCtas);
}

inline cudaLaunchConfig_t make_pdl_launch_cfg(
    uint32_t grid_ctas,
    uint32_t block_threads,
    cudaStream_t stream,
    cudaLaunchAttribute* attr) {
  attr->id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr->val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_ctas);
  cfg.blockDim = dim3(block_threads);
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
                 epochs.ndim() == 1 && epochs.IsContiguous() && epochs.size(0) == 7);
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

template <void (*Launch2)(const LamportParams&, cudaStream_t),
          void (*Launch4)(const LamportParams&, cudaStream_t),
          void (*Launch6)(const LamportParams&, cudaStream_t),
          void (*Launch8)(const LamportParams&, cudaStream_t)>
inline void dispatch_chunked(
    LamportParams& base,
    cudaStream_t stream,
    int64_t world_size,
    uint64_t total_shard_packs,
    uint64_t max_chunk_packs) {
  TVM_FFI_ICHECK(max_chunk_packs >= 1u);
  for (uint64_t off = 0u; off < total_shard_packs; off += max_chunk_packs) {
    LamportParams chunk = base;
    chunk.in_ptr = base.in_ptr + off;
    chunk.out_ptr = base.out_ptr + off;
    const uint64_t rem = total_shard_packs - off;
    chunk.chunk_packs = static_cast<uint32_t>(rem < max_chunk_packs ? rem : max_chunk_packs);
    switch (world_size) {
      case 2: Launch2(chunk, stream); break;
      case 4: Launch4(chunk, stream); break;
      case 6: Launch6(chunk, stream); break;
      case 8: Launch8(chunk, stream); break;
      default: TVM_FFI_THROW(ValueError) << "unsupported world_size=" << world_size;
    }
  }
}

#if LAOYAO_LAMPORT_OP == 0
// ===========================================================================
// Mode 0: MNNVL AllGather (Direct 3-Stage Lamport + Large Hypercube)
// ===========================================================================

__device__ __forceinline__ uint4 ld_g_u32x4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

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
    uint64_t dst_off_packs,
    uint32_t idx,
    const uint4& v) {
  if constexpr (kUseMulticast) {
    st_multimem_relaxed_sys_u32x4(mc_rank_base + idx, v);
  } else {
    const uint64_t dst_off = dst_off_packs + idx;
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
  const uint64_t dst_base = cur_off + rank_off;
  uint32_t idx = beg + threadIdx.x;
  for (; idx + kBlockThreads * 3u < end; idx += kBlockThreads * 4u) {
    const uint4 v0 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx));
    const uint4 v1 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx + kBlockThreads));
    const uint4 v2 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx + kBlockThreads * 2u));
    const uint4 v3 = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx + kBlockThreads * 3u));
    ag_send_pack<kWorldSize, kUseMulticast>(p, mc_rank_base, dst_base, idx, v0);
    ag_send_pack<kWorldSize, kUseMulticast>(p, mc_rank_base, dst_base, idx + kBlockThreads, v1);
    ag_send_pack<kWorldSize, kUseMulticast>(
        p, mc_rank_base, dst_base, idx + kBlockThreads * 2u, v2);
    ag_send_pack<kWorldSize, kUseMulticast>(
        p, mc_rank_base, dst_base, idx + kBlockThreads * 3u, v3);
    if constexpr (!kUseMulticast) {
      st_cs_u32x4(out_own + idx, v0);
      st_cs_u32x4(out_own + idx + kBlockThreads, v1);
      st_cs_u32x4(out_own + idx + kBlockThreads * 2u, v2);
      st_cs_u32x4(out_own + idx + kBlockThreads * 3u, v3);
    }
  }
  for (; idx < end; idx += kBlockThreads) {
    const uint4 v = sanitize_pack(ld_cs_u32x4(p.in_ptr + idx));
    ag_send_pack<kWorldSize, kUseMulticast>(p, mc_rank_base, dst_base, idx, v);
    if constexpr (!kUseMulticast) {
      st_cs_u32x4(out_own + idx, v);
    }
  }
}

template <int kWorldSize, bool kUseMulticast>
__device__ __forceinline__ void ag_poll_tile(
    const LamportParams& p,
    const uint4* cur_local,
    uint32_t n,
    uint32_t beg,
    uint32_t end) {
  constexpr int kStartStep = kUseMulticast ? 0 : 1;
  for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
    uint4 vals[kWorldSize - kStartStep];
    poll_peers_batch<kWorldSize, kStartStep>(cur_local, p.rank, n, i, vals);

    uint32_t pending = 0u;
#pragma unroll
    for (int s = kStartStep; s < kWorldSize; ++s) {
      if (!is_dirty_pack(vals[s - kStartStep])) {
        const int src = ring_peer<kWorldSize>(p.rank, s);
        st_cs_u32x4(p.out_ptr + static_cast<uint64_t>(src) * p.rank_stride_packs + i,
                    vals[s - kStartStep]);
      } else {
        pending |= (1u << s);
      }
    }

    while (pending != 0u) {
      asm volatile("nanosleep.u32 %0;" ::"r"(kPollSleepNs));
#pragma unroll
      for (int s = kStartStep; s < kWorldSize; ++s) {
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

  clear_next_stage_if_dirty(ctx);

  ag_send_tile<kWorldSize, kUseMulticast>(
      p, mc_rank_base, out_own, ctx.cur_off, ctx.rank_off, ctx.beg, ctx.end);
  if (ctx.dirty_packs > 0u) {
    clear_stage_sentinel<kBlockThreads>(ctx.dirty_local, ctx.dirty_packs);
  }
  ag_poll_tile<kWorldSize, kUseMulticast>(p, ctx.cur_local, n, ctx.beg, ctx.end);

  finish_direct_cta_and_advance_epoch(
      p.epochs, ctx.cur_stage, ctx.dirty_stage, ctx.next_stage,
      n * static_cast<uint32_t>(kWorldSize));
}

// --- Large-Payload log2(W)-Hop Recursive-Doubling Hypercube AllGather (W in {2, 4, 8}) ---

template <bool kStreamingLoad>
__device__ __forceinline__ void copy_slice_to_peer_and_out(
    const uint4* src,
    uint4* dst_peer,
    uint4* dst_out,
    uint32_t len) {
  uint32_t i = threadIdx.x;
  for (; i + kLargeThreads * 3u < len; i += kLargeThreads * 4u) {
    const uint4 v0 = kStreamingLoad ? ld_cs_u32x4(src + i) : ld_g_u32x4(src + i);
    const uint4 v1 = kStreamingLoad ? ld_cs_u32x4(src + i + kLargeThreads)
                                    : ld_g_u32x4(src + i + kLargeThreads);
    const uint4 v2 = kStreamingLoad ? ld_cs_u32x4(src + i + kLargeThreads * 2u)
                                    : ld_g_u32x4(src + i + kLargeThreads * 2u);
    const uint4 v3 = kStreamingLoad ? ld_cs_u32x4(src + i + kLargeThreads * 3u)
                                    : ld_g_u32x4(src + i + kLargeThreads * 3u);
    if (dst_peer != nullptr) {
      st_g_u32x4(dst_peer + i, v0);
      st_g_u32x4(dst_peer + i + kLargeThreads, v1);
      st_g_u32x4(dst_peer + i + kLargeThreads * 2u, v2);
      st_g_u32x4(dst_peer + i + kLargeThreads * 3u, v3);
    }
    if (dst_out != nullptr) {
      st_cs_u32x4(dst_out + i, v0);
      st_cs_u32x4(dst_out + i + kLargeThreads, v1);
      st_cs_u32x4(dst_out + i + kLargeThreads * 2u, v2);
      st_cs_u32x4(dst_out + i + kLargeThreads * 3u, v3);
    }
  }
  for (; i < len; i += kLargeThreads) {
    const uint4 v = kStreamingLoad ? ld_cs_u32x4(src + i) : ld_g_u32x4(src + i);
    if (dst_peer != nullptr) st_g_u32x4(dst_peer + i, v);
    if (dst_out != nullptr) st_cs_u32x4(dst_out + i, v);
  }
}

__device__ __forceinline__ void cube_hop_sync(
    uint64_t self_base,
    uint64_t peer_base,
    uint64_t flag_off,
    uint32_t hop_idx,
    uint32_t ep) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    __threadfence_system();
    st_rel_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, hop_idx), ep);
    while (static_cast<int32_t>(
               ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, hop_idx)) - ep) < 0) {
    }
  }
  __syncthreads();
}

template <int kWorldSize>
__global__ void __launch_bounds__(kLargeThreads, 1)
lamport_all_gather_cube_kernel(LamportParams p) {
  static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8,
                "Hypercube AG requires power-of-2 world_size");
  pdl_wait();
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_packs;
  const uint64_t self_base = p.peer_ptrs[0];
  const uint32_t ep = large_enter_sync<kWorldSize>(p, flag_off);

  uint32_t beg, end;
  cta_pack_range(p.chunk_packs, beg, end);
  const uint32_t len = end - beg;

  const uint32_t r = p.rank;
  const uint32_t p0 = r ^ 1u;
  const uint64_t p0_base = peer_base_of<kWorldSize>(p, p0);
  const uint4* const in_cta = p.in_ptr + beg;
  const uint4* const self_cta = reinterpret_cast<const uint4*>(self_base) + cta_off;

  // --- Hop 0 (peer = r ^ 1): send own shard -> p0[0..len) + fused out[r] ---
  copy_slice_to_peer_and_out<false>(
      in_cta,
      reinterpret_cast<uint4*>(p0_base) + cta_off,
      p.out_ptr + static_cast<uint64_t>(r) * p.rank_stride_packs + beg,
      len);
  cube_hop_sync(self_base, p0_base, flag_off, 0u, ep);

  if constexpr (kWorldSize == 2) {
    copy_slice_to_peer_and_out<true>(
        self_cta, nullptr, p.out_ptr + static_cast<uint64_t>(p0) * p.rank_stride_packs + beg, len);
  } else {
    // --- Hop 1 (peer = r ^ 2): forward {own, p0} -> p1[len..3*len) + fused out[p0] ---
    const uint32_t p1 = r ^ 2u;
    const uint64_t p1_base = peer_base_of<kWorldSize>(p, p1);
    uint4* const dst_s0 = reinterpret_cast<uint4*>(p1_base) + cta_off + len;
    uint4* const dst_s1 = dst_s0 + len;
    uint4* const dst_own = (r & 1u) ? dst_s1 : dst_s0;
    uint4* const dst_p0 = (r & 1u) ? dst_s0 : dst_s1;
    uint4* const out_p0 = p.out_ptr + static_cast<uint64_t>(p0) * p.rank_stride_packs + beg;

    uint32_t i = threadIdx.x;
    for (; i + kLargeThreads * 3u < len; i += kLargeThreads * 4u) {
      const uint4 a0 = ld_g_u32x4(in_cta + i);
      const uint4 a1 = ld_g_u32x4(in_cta + i + kLargeThreads);
      const uint4 a2 = ld_g_u32x4(in_cta + i + kLargeThreads * 2u);
      const uint4 a3 = ld_g_u32x4(in_cta + i + kLargeThreads * 3u);
      const uint4 b0 = ld_g_u32x4(self_cta + i);
      const uint4 b1 = ld_g_u32x4(self_cta + i + kLargeThreads);
      const uint4 b2 = ld_g_u32x4(self_cta + i + kLargeThreads * 2u);
      const uint4 b3 = ld_g_u32x4(self_cta + i + kLargeThreads * 3u);
      st_g_u32x4(dst_own + i, a0);
      st_g_u32x4(dst_own + i + kLargeThreads, a1);
      st_g_u32x4(dst_own + i + kLargeThreads * 2u, a2);
      st_g_u32x4(dst_own + i + kLargeThreads * 3u, a3);
      st_g_u32x4(dst_p0 + i, b0);
      st_g_u32x4(dst_p0 + i + kLargeThreads, b1);
      st_g_u32x4(dst_p0 + i + kLargeThreads * 2u, b2);
      st_g_u32x4(dst_p0 + i + kLargeThreads * 3u, b3);
      st_cs_u32x4(out_p0 + i, b0);
      st_cs_u32x4(out_p0 + i + kLargeThreads, b1);
      st_cs_u32x4(out_p0 + i + kLargeThreads * 2u, b2);
      st_cs_u32x4(out_p0 + i + kLargeThreads * 3u, b3);
    }
    for (; i < len; i += kLargeThreads) {
      const uint4 a = ld_g_u32x4(in_cta + i);
      const uint4 b = ld_g_u32x4(self_cta + i);
      st_g_u32x4(dst_own + i, a);
      st_g_u32x4(dst_p0 + i, b);
      st_cs_u32x4(out_p0 + i, b);
    }
    cube_hop_sync(self_base, p1_base, flag_off, 1u, ep);

    const uint32_t grp1_base = p1 & ~1u;
    if constexpr (kWorldSize == 4) {
      for (uint32_t k = 0u; k < 2u; ++k) {
        copy_slice_to_peer_and_out<true>(
            self_cta + static_cast<uint64_t>(1u + k) * len,
            nullptr,
            p.out_ptr + static_cast<uint64_t>(grp1_base + k) * p.rank_stride_packs + beg,
            len);
      }
    } else {
      // --- Hop 2 (peer = r ^ 4, W == 8): forward 4 shards -> p2[3*len..7*len) + fused out[grp1] ---
      const uint32_t p2 = r ^ 4u;
      const uint64_t p2_base = peer_base_of<kWorldSize>(p, p2);
      uint4* const dst_p2 = reinterpret_cast<uint4*>(p2_base) + cta_off + 3ull * len;
      const uint32_t my_quad = r & ~3u;
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t rank_q = my_quad + q;
        const uint4* const src_q =
            (rank_q == r)
                ? in_cta
                : ((rank_q == p0) ? self_cta
                                  : ((rank_q == grp1_base) ? (self_cta + len)
                                                           : (self_cta + 2ull * len)));
        const bool write_out = (rank_q == grp1_base || rank_q == grp1_base + 1u);
        uint4* const o_q =
            write_out ? (p.out_ptr + static_cast<uint64_t>(rank_q) * p.rank_stride_packs + beg)
                      : nullptr;
        copy_slice_to_peer_and_out<true>(
            src_q, dst_p2 + static_cast<uint64_t>(q) * len, o_q, len);
      }
      cube_hop_sync(self_base, p2_base, flag_off, 2u, ep);

      const uint32_t peer_quad = p2 & ~3u;
      const uint4* const rx_base = self_cta + 3ull * len;
      for (uint32_t q = 0u; q < 4u; ++q) {
        copy_slice_to_peer_and_out<true>(
            rx_base + static_cast<uint64_t>(q) * len,
            nullptr,
            p.out_ptr + static_cast<uint64_t>(peer_quad + q) * p.rank_stride_packs + beg,
            len);
      }
    }
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, cta_cap_packs);
}

template <int kWorldSize>
void launch_ag_direct(const LamportParams& p, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg =
      make_pdl_launch_cfg(choose_grid_ctas(p.chunk_packs), kBlockThreads, stream, &attr);
  cudaError_t err = (p.mc_base != 0u)
                        ? cudaLaunchKernelEx(&cfg, lamport_all_gather_kernel<kWorldSize, true>, p)
                        : cudaLaunchKernelEx(&cfg, lamport_all_gather_kernel<kWorldSize, false>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_all_gather launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize>
void launch_ag_large(const LamportParams& p, cudaStream_t stream) {
  if constexpr (kWorldSize == 6) {
    launch_ag_direct<6>(p, stream);
  } else {
    cudaLaunchAttribute attr{};
    cudaLaunchConfig_t cfg = make_pdl_launch_cfg(kLargeCtas, kLargeThreads, stream, &attr);
    cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_all_gather_cube_kernel<kWorldSize>, p);
    TVM_FFI_ICHECK(err == cudaSuccess)
        << "lamport_all_gather_cube launch failed: " << cudaGetErrorString(err);
  }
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

  const uint64_t total_shard_packs = x_nbytes / 16u;
  const uint64_t total_bytes = x_nbytes * static_cast<uint64_t>(world_size);
  tvm::ffi::CUDADeviceGuard guard(x.device().device_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, x.device().device_id));
  base.rank_stride_packs = total_shard_packs;

  // Use Hypercube AG when payload exceeds a single Direct stage (avoids 2-chunk split & clear);
  // keep <= stage_bytes on Direct 3-Stage Lamport multicast (fastest for Decode & t_ep <= 512).
  if (world_size != 6 && static_cast<uint64_t>(stage_bytes) >= kLargeMinStageBytes &&
      total_bytes > static_cast<uint64_t>(stage_bytes)) {
    const uint64_t max_large = max_large_chunk_packs(base.stage_packs, world_size);
    if (max_large >= 32u) {
      dispatch_chunked<
          launch_ag_large<2>, launch_ag_large<4>, launch_ag_large<6>, launch_ag_large<8>>(
          base, stream, world_size, total_shard_packs, max_large);
      return;
    }
  }

  dispatch_chunked<
      launch_ag_direct<2>, launch_ag_direct<4>, launch_ag_direct<6>, launch_ag_direct<8>>(
      base, stream, world_size, total_shard_packs,
      base.stage_packs / static_cast<uint64_t>(world_size));
}

#else
// ===========================================================================
// Mode 1: MNNVL ReduceScatter (Direct 3-Stage Lamport + Large 1-Hop Burst FP32)
// ===========================================================================

constexpr uint64_t kLargeRsMinTotalBytes = 48ull * 1024ull * 1024ull;  // t_ep >= 512 @ H=7168 BF16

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
    poll_peers_batch<kWorldSize, 1>(cur_local, p.rank, n, i, vals);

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

  clear_next_stage_if_dirty(ctx);

  rs_send_tile<kWorldSize>(p, ctx.cur_off, ctx.rank_off, ctx.beg, ctx.end);
  if (ctx.dirty_packs > 0u) {
    clear_stage_sentinel<kBlockThreads>(ctx.dirty_local, ctx.dirty_packs);
  }
  rs_poll_tile<kWorldSize>(p, ctx.cur_local, in_own, n, ctx.beg, ctx.end);

  finish_direct_cta_and_advance_epoch(
      p.epochs, ctx.cur_stage, ctx.dirty_stage, ctx.next_stage,
      n * static_cast<uint32_t>(kWorldSize));
}

// --- Large-Payload 1-Hop Peer-Burst Exact-FP32 ReduceScatter (W in {2, 4, 6, 8}) ---

template <int kWorldSize>
__global__ void __launch_bounds__(kLargeThreads, 1)
lamport_reduce_scatter_large_kernel(LamportParams p) {
  pdl_wait();
  const uint64_t flag_off = 3ull * p.stage_packs * 16ull;
  const uint64_t cta_cap_packs = compute_cta_cap_packs(p.stage_packs);
  const uint64_t cta_off = static_cast<uint64_t>(blockIdx.x) * cta_cap_packs;
  const uint64_t self_base = p.peer_ptrs[0];
  const uint32_t ep = large_enter_sync<kWorldSize>(p, flag_off);

  uint32_t beg, end;
  cta_pack_range(p.chunk_packs, beg, end);
  const uint32_t len = end - beg;

  // Peer-by-peer 4x-unrolled P2P burst into packed (W - 1) CTA-major slots.
#pragma unroll
  for (int s = 1; s < kWorldSize; ++s) {
    const int dst = ring_peer<kWorldSize>(p.rank, s);
    const uint32_t slot_on_dst = (static_cast<int>(p.rank) < dst) ? p.rank : (p.rank - 1u);
    const uint4* const src_p = p.in_ptr + static_cast<uint64_t>(dst) * p.rank_stride_packs + beg;
    uint4* const dst_p = reinterpret_cast<uint4*>(p.peer_ptrs[s]) + cta_off +
                         static_cast<uint64_t>(slot_on_dst) * len;
    uint32_t i = threadIdx.x;
    for (; i + kLargeThreads * 3u < len; i += kLargeThreads * 4u) {
      const uint4 v0 = ld_cs_u32x4(src_p + i);
      const uint4 v1 = ld_cs_u32x4(src_p + i + kLargeThreads);
      const uint4 v2 = ld_cs_u32x4(src_p + i + kLargeThreads * 2u);
      const uint4 v3 = ld_cs_u32x4(src_p + i + kLargeThreads * 3u);
      st_g_u32x4(dst_p + i, v0);
      st_g_u32x4(dst_p + i + kLargeThreads, v1);
      st_g_u32x4(dst_p + i + kLargeThreads * 2u, v2);
      st_g_u32x4(dst_p + i + kLargeThreads * 3u, v3);
    }
    for (; i < len; i += kLargeThreads) {
      st_g_u32x4(dst_p + i, ld_cs_u32x4(src_p + i));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0u) {
    __threadfence_system();
  }
  __syncthreads();
  if (threadIdx.x >= 1u && threadIdx.x < static_cast<uint32_t>(kWorldSize)) {
    const uint64_t peer_base = select_peer_ptr<kWorldSize>(p, threadIdx.x);
    st_rel_sys_u32(large_flag_ptr(peer_base + flag_off, blockIdx.x, p.rank), ep);
    const int src = ring_peer<kWorldSize>(p.rank, static_cast<int>(threadIdx.x));
    while (static_cast<int32_t>(
               ld_acq_u32(large_flag_ptr(self_base + flag_off, blockIdx.x, src)) - ep) < 0) {
    }
  }
  __syncthreads();

  // 2x-unrolled exact FP32 reduction across all W ranks (0 ULP vs FP32 reference).
  const uint4* const self_cta = reinterpret_cast<const uint4*>(self_base) + cta_off;
  const uint4* const in_own = p.in_ptr + static_cast<uint64_t>(p.rank) * p.rank_stride_packs + beg;
  uint4* const out_cta = p.out_ptr + beg;

  uint32_t i = threadIdx.x;
  for (; i + kLargeThreads < len; i += kLargeThreads * 2u) {
    const uint4 l0 = ld_cs_u32x4(in_own + i);
    const uint4 l1 = ld_cs_u32x4(in_own + i + kLargeThreads);
    uint4 r0[kWorldSize - 1], r1[kWorldSize - 1];
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      r0[s] = ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i);
      r1[s] = ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i + kLargeThreads);
    }
    float a0[ReduceTraits::kAccElems], a1[ReduceTraits::kAccElems];
    ReduceTraits::unpack_init(a0, l0);
    ReduceTraits::unpack_init(a1, l1);
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      ReduceTraits::unpack_add(a0, r0[s]);
      ReduceTraits::unpack_add(a1, r1[s]);
    }
    st_cs_u32x4(out_cta + i, ReduceTraits::pack_out(a0));
    st_cs_u32x4(out_cta + i + kLargeThreads, ReduceTraits::pack_out(a1));
  }
  for (; i < len; i += kLargeThreads) {
    float a0[ReduceTraits::kAccElems];
    ReduceTraits::unpack_init(a0, ld_cs_u32x4(in_own + i));
#pragma unroll
    for (int s = 0; s < kWorldSize - 1; ++s) {
      ReduceTraits::unpack_add(a0, ld_cs_u32x4(self_cta + static_cast<uint64_t>(s) * len + i));
    }
    st_cs_u32x4(out_cta + i, ReduceTraits::pack_out(a0));
  }

  large_exit_sync<kWorldSize>(p, flag_off, ep, cta_cap_packs);
}

template <int kWorldSize>
void launch_rs_direct(const LamportParams& p, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg =
      make_pdl_launch_cfg(choose_grid_ctas(p.chunk_packs), kBlockThreads, stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_reduce_scatter_kernel<kWorldSize>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_reduce_scatter launch failed: " << cudaGetErrorString(err);
}

template <int kWorldSize>
void launch_rs_large(const LamportParams& p, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  cudaLaunchConfig_t cfg = make_pdl_launch_cfg(kLargeCtas, kLargeThreads, stream, &attr);
  cudaError_t err = cudaLaunchKernelEx(&cfg, lamport_reduce_scatter_large_kernel<kWorldSize>, p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "lamport_reduce_scatter_large launch failed: " << cudaGetErrorString(err);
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
  const uint64_t total_bytes = out_nbytes * static_cast<uint64_t>(world_size);
  TVM_FFI_ICHECK_EQ(tensor_nbytes(x), total_bytes);
  if (out_nbytes == 0u) return;

  const uint64_t total_shard_packs = out_nbytes / 16u;
  tvm::ffi::CUDADeviceGuard guard(x.device().device_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, x.device().device_id));
  base.rank_stride_packs = total_shard_packs;

  // Use 1-Hop Burst Exact-FP32 Large Path for >= 48 MiB (t_ep >= 512 @ H=7168 BF16) when
  // stage_bytes >= 1 MiB; keep smaller Decode payloads on zero-barrier Direct 3-Stage Lamport.
  if (static_cast<uint64_t>(stage_bytes) >= kLargeMinStageBytes &&
      total_bytes >= kLargeRsMinTotalBytes) {
    const uint64_t max_large = max_large_chunk_packs(base.stage_packs, world_size);
    if (max_large >= 32u) {
      dispatch_chunked<
          launch_rs_large<2>, launch_rs_large<4>, launch_rs_large<6>, launch_rs_large<8>>(
          base, stream, world_size, total_shard_packs, max_large);
      return;
    }
  }

  dispatch_chunked<
      launch_rs_direct<2>, launch_rs_direct<4>, launch_rs_direct<6>, launch_rs_direct<8>>(
      base, stream, world_size, total_shard_packs,
      base.stage_packs / static_cast<uint64_t>(world_size));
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
