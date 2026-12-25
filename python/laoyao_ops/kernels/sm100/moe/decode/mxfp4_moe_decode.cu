// Blackwell SM100/SM103 Fused Decode Routed MoE (`mxfp4_moe_decode`):
//   Swap-AB tcgen05 (MXFP4 weight A x MXFP8 activation B) FC1 (fused gate + up)
//   + FP32 SiTU / SiLU activation + online OCP MXFP8 requantization
//   + Swap-AB tcgen05 FC2 -> deferred-finalize BF16 slots + token_map.
//
// Unified non-interleaved [gate; up] weight layout (100% shared with Prefill, zero repacking):
//   w13_q  : [E_local, 2 * I_local, H / 2]   uint8 packed E2M1FN (low nibble=2k, high nibble=2k+1)
//   w13_sf : [E_local, 2 * I_local, H / 32]  uint8 UE8M0 in Blackwell SWIZZLE_32_4_4 (128x4 atoms)
//   w2_q   : [E_local, H, I_local / 2]       uint8 packed E2M1FN
//   w2_sf  : [E_local, H, I_local / 32]      uint8 UE8M0 in Blackwell SWIZZLE_32_4_4 (128x4 atoms)
//
// Zero shape whitelists and zero token-count cap:
//   Runtime T >= 0, K >= 1, E_local >= 1, H >= 128 (H % 128 == 0), I_local >= 128 (I_local % 128 == 0).
//   Compile-time specialization: LAOYAO_MOE_ACTIVATION_SITU in {0, 1}.
//   Host selects kBlockN in {8, 16, 32, 64, 96, 112} statically from (T, K, num_global_experts) (100% CUDA Graph safe),
//   and moe_kernel selects runtime dynamic FC1/FC2 Split-K automatically from active virtual experts vs SMs.
//
// Two PDL-chained kernels launched by RunMxfp4MoeDecode:
//   1. route_kernel (2 CTAs): CTA 0 counts local experts, builds compact virtual-expert tables,
//      and writes out_token_map; CTA 1 zeroes MoE & dynamic Split-K counters.
//   2. moe_kernel (persistent, 1 CTA/SM, 256 threads = 8 warps):
//        Warp 0: TMA producer (16U4_ALIGN16B weights, weight SF, gather4 X / tiled act)
//        Warp 1: tcgen05 MMA issuer (cta_group::1, kind::mxf8f6f4.block_scale)
//        Warp 2: Dynamic FC1 -> FC2 work scheduler (with runtime Split-K1/Split-K2 & 2-tile chunking)
//        Warp 3: TMEM alloc/dealloc + token/intermediate SF producer
//        Warps 4-7: 4 epilogue warps (1 TMEM 32-lane quadrant = 1 full 32-ch MXFP8 group each!)

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_MOE_ACTIVATION_SITU
#error "LAOYAO_MOE_ACTIVATION_SITU must be defined (0 for silu, 1 for situ)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsSitu = (LAOYAO_MOE_ACTIVATION_SITU != 0);

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

constexpr uint32_t kAtomBytes = 512;              // One 128x4 UE8M0 scale atom
[[maybe_unused]] constexpr uint32_t kWeightBoxTx = 128 * 128 / 2;   // 8192 global bytes for 128x128 packed FP4
[[maybe_unused]] constexpr uint32_t kWeightBoxTx64 = 64 * 128 / 2;  // 4096 global bytes for 64x128 packed FP4
constexpr uint32_t kInfoDepth = 6;
constexpr uint32_t kNumThreads = 256;
constexpr uint32_t kRouteThreads = 1024;
constexpr uint32_t kRouteFastMaxE = 1024;
constexpr uint32_t kRoutePartCtas = 16;
constexpr uint32_t kRouteRegMaxSlots = 4u * kRouteThreads;
constexpr uint32_t kSmemBudget = 227 * 1024;
constexpr uint32_t kMaxCachedDevices = 64;
[[maybe_unused]] constexpr uint32_t kMaxSfRegVecs = 8;  // Caches up to 32 K=128 x_sf atoms (H <= 4096) in WARP_SF regs
constexpr uint32_t kSplitKMaxSk = 6;              // Max runtime 1-wave Split-K factor for FC1 & FC2
constexpr uint32_t kSplitKMaxW1 = 128;            // Max active FC1 (v, tile) items eligible for 1-wave Split-K1
constexpr uint32_t kSplitKMaxTasks1 = 256;        // Max FC1 split-K partial slots (<= gridDim.x)
constexpr uint32_t kSplitKMaxW2 = 128;            // Max active FC2 (v, mt) items eligible for 1-wave Split-K2
constexpr uint32_t kSplitKMaxTasks2 = 256;        // Max FC2 split-K partial slots (<= gridDim.x)

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

__host__ __device__ __forceinline__ uint32_t compute_max_v(
    uint32_t T, uint32_t K, uint32_t E_local, uint32_t block_n) {
  const uint64_t slots = uint64_t(T) * uint64_t(K);
  if (slots == 0) return 0u;
  const uint64_t nonempty = slots < uint64_t(E_local) ? slots : uint64_t(E_local);
  return static_cast<uint32_t>(nonempty + slots / uint64_t(block_n));
}

// Packed virtual-expert descriptor (8 bytes = 1 vectorized global load, zero E or T*K cap):
//   expert_and_count: [0..24) local expert id (< 16.7M, since E*2*I <= INT32_MAX => E <= 8.38M),
//                     [24..31) (token count n - 1) in [0..kBlockN-1] (supports n in [1..128]),
//                     [31]     multi-chunk weight-reuse flag (1 if expert has nv > 1 chunks)
//   row_base        : compact first row in act [T*K + kBlockN, I] and out_slots [T*K, H]
struct alignas(8) VInfo {
  uint32_t expert_and_count;
  uint32_t row_base;

  __device__ __forceinline__ static VInfo pack(uint32_t e, uint32_t n, uint32_t rb, bool reused) {
    return VInfo{(e & 0x00FFFFFFu) | (((n - 1u) & 0x7Fu) << 24) | (reused ? 0x80000000u : 0u), rb};
  }
#if LAOYAO_SM100_SPECIFIC_ARCH
  __device__ __forceinline__ uint32_t expert() const { return expert_and_count & 0x00FFFFFFu; }
  __device__ __forceinline__ uint32_t count() const { return ((expert_and_count >> 24) & 0x7Fu) + 1u; }
  __device__ __forceinline__ bool reused() const { return (expert_and_count & 0x80000000u) != 0u; }
#endif
};

struct WorkspaceLayout {
  uint64_t counters_off;
  uint64_t vinfo_off;
  uint64_t row_tokens_off;
  uint64_t act_sf_off;
  uint64_t act_off;
  uint64_t fc1_partials_off;
  uint64_t fc2_partials_off;
  uint64_t route_scratch_off;
  uint64_t x_perm_off;
  uint64_t x_sf_perm_off;
  uint64_t total_bytes;
  uint32_t max_v;
  uint32_t split1_words;
  uint32_t max_w1;
  uint32_t max_sk1_slots;
  uint32_t max_w2;
  uint32_t max_sk2_slots;
  uint32_t zero_words;     // [0..max_v) fc1_done, +0: claim1, +1: claim2, split1_state[split1_words], split2_done[max_w2]
  uint32_t counter_words;  // zero_words + 2 (counters[zero_words] = num_v, counters[zero_words + 1] = total_rows)
};

inline WorkspaceLayout compute_workspace_layout(
    uint32_t T, uint32_t K, uint32_t E_local, uint32_t H, uint32_t I_local, uint32_t block_n, bool fused64) {
  WorkspaceLayout l{};
  l.max_v = compute_max_v(T, K, E_local, block_n);
  const uint64_t max_v64 = l.max_v;
  const uint64_t slots = uint64_t(T) * uint64_t(K);
  const uint64_t act_sf_atoms = I_local / 128u;
  const uint64_t fc1_tiles = fused64 ? (I_local / 64u) : (I_local / 128u);
  const uint64_t h_tiles = H / 128u;
  const uint64_t act_rows = slots + uint64_t(block_n);

  const bool enable_splitk = fused64 && (block_n <= 32u);
  const uint64_t w1_cap = enable_splitk ? uint64_t(kSplitKMaxW1) : 0ull;
  const uint64_t t1_cap = enable_splitk ? uint64_t(kSplitKMaxTasks1) : 0ull;
  const uint64_t w2_cap = enable_splitk ? uint64_t(kSplitKMaxW2) : 0ull;
  const uint64_t t2_cap = enable_splitk ? uint64_t(kSplitKMaxTasks2) : 0ull;

  const uint64_t max_w1_64 = (max_v64 * fc1_tiles < w1_cap) ? (max_v64 * fc1_tiles) : w1_cap;
  const uint64_t max_w2_64 = (max_v64 * h_tiles < w2_cap) ? (max_v64 * h_tiles) : w2_cap;
  const uint64_t max_sk1_64 =
      (max_w1_64 * uint64_t(kSplitKMaxSk) < t1_cap) ? (max_w1_64 * uint64_t(kSplitKMaxSk)) : t1_cap;
  const uint64_t max_sk2_64 =
      (max_w2_64 * uint64_t(kSplitKMaxSk) < t2_cap) ? (max_w2_64 * uint64_t(kSplitKMaxSk)) : t2_cap;

  l.split1_words = static_cast<uint32_t>(max_w1_64);
  l.max_w1 = static_cast<uint32_t>(max_w1_64);
  l.max_sk1_slots = static_cast<uint32_t>(max_sk1_64);
  l.max_w2 = static_cast<uint32_t>(max_w2_64);
  l.max_sk2_slots = static_cast<uint32_t>(max_sk2_64);
  l.zero_words = l.max_v + 2u + l.split1_words + l.max_w2;
  l.counter_words = l.zero_words + 2u;

  uint64_t off = 0;
  l.counters_off = off;
  off = align_up_256(off + uint64_t(l.counter_words) * sizeof(uint32_t));

  l.vinfo_off = off;
  off = align_up_256(off + max_v64 * sizeof(VInfo));

  l.row_tokens_off = off;
  off = align_up_256(off + (slots + 4ull) * sizeof(int32_t));

  l.act_sf_off = off;
  off = align_up_256(off + max_v64 * act_sf_atoms * kAtomBytes);

  l.act_off = off;
  off = align_up_256(off + act_rows * uint64_t(I_local));

  l.fc1_partials_off = off;
  if (max_sk1_64 > 0ull) {
    off = align_up_256(off + max_sk1_64 * uint64_t(block_n) * 128ull * sizeof(float));
  }

  l.fc2_partials_off = off;
  if (max_sk2_64 > 0ull) {
    off = align_up_256(off + max_sk2_64 * uint64_t(block_n) * 128ull * sizeof(float));
  }

  l.route_scratch_off = off;
  if (E_local > kRouteFastMaxE) {
    off = align_up_256(off + uint64_t(E_local) * 2ull * sizeof(uint32_t));
  } else if (slots > kRouteRegMaxSlots) {
    off = align_up_256(off + uint64_t(kRoutePartCtas) * uint64_t(E_local) * sizeof(uint32_t));
  }

  l.x_perm_off = off;
  l.x_sf_perm_off = off;
  if (block_n >= 64u) {
    off = align_up_256(off + act_rows * uint64_t(H));
    l.x_sf_perm_off = off;
    off = align_up_256(off + max_v64 * h_tiles * kAtomBytes);
  }
  l.total_bytes = off;
  return l;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives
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

__device__ __forceinline__ uint64_t warp_inclusive_sum_u64(uint64_t val, uint32_t lane_id) {
#pragma unroll
  for (uint32_t off = 1; off < 32; off <<= 1) {
    uint64_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane_id >= off) val += up;
  }
  return val;
}

#if LAOYAO_SM100_SPECIFIC_ARCH

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t get_lane_id() {
  uint32_t lane;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

__device__ __forceinline__ bool elect_one_lane() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .b32 r;\n\t"
      "elect.sync r|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ uint64_t make_evict_normal_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      ::"r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(to_shared(bar)), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_gather4(
    uint32_t dst, const CUtensorMap* tmap, int32_t x,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
      ::"r"(dst), "l"(tmap), "r"(x), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void bulk_load_hint(
    void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      ::"r"(to_shared(dst)), "l"(src), "r"(bytes), "r"(to_shared(bar)), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      ::"r"(to_shared(dst)), "l"(src), "r"(bytes), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void red_async_release_add(uint32_t* addr, uint32_t value) {
  asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" ::"l"(addr), "r"(value) : "memory");
}

__device__ __forceinline__ void nanosleep_ns(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("nanosleep.u32 %0;" ::"r"(ns));
#else
  (void)ns;
#endif
}

__device__ __forceinline__ uint32_t load_acquire_u32(const uint32_t* addr) {
  uint32_t res;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(res) : "l"(addr) : "memory");
  return res;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void st_cg_f32(float* addr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* addr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(addr));
  return val;
}

// Unrolled L2-coherent Split-K1 partial reduction for fused [gate_64; up_64] layout (128 floats/split).
__device__ __forceinline__ void load_fc1_partial_sum64_cg(
    const float* __restrict__ pbase, uint32_t sk1, float& g, float& u) {
  switch (sk1) {
    case 2u: {
      const float g0 = ld_cg_f32(pbase + 0), u0 = ld_cg_f32(pbase + 64);
      const float g1 = ld_cg_f32(pbase + 128), u1 = ld_cg_f32(pbase + 192);
      g = g0 + g1;
      u = u0 + u1;
      break;
    }
    case 3u: {
      const float g0 = ld_cg_f32(pbase + 0), u0 = ld_cg_f32(pbase + 64);
      const float g1 = ld_cg_f32(pbase + 128), u1 = ld_cg_f32(pbase + 192);
      const float g2 = ld_cg_f32(pbase + 256), u2 = ld_cg_f32(pbase + 320);
      g = (g0 + g1) + g2;
      u = (u0 + u1) + u2;
      break;
    }
    case 4u: {
      const float g0 = ld_cg_f32(pbase + 0), u0 = ld_cg_f32(pbase + 64);
      const float g1 = ld_cg_f32(pbase + 128), u1 = ld_cg_f32(pbase + 192);
      const float g2 = ld_cg_f32(pbase + 256), u2 = ld_cg_f32(pbase + 320);
      const float g3 = ld_cg_f32(pbase + 384), u3 = ld_cg_f32(pbase + 448);
      g = (g0 + g1) + (g2 + g3);
      u = (u0 + u1) + (u2 + u3);
      break;
    }
    case 5u: {
      const float g0 = ld_cg_f32(pbase + 0), u0 = ld_cg_f32(pbase + 64);
      const float g1 = ld_cg_f32(pbase + 128), u1 = ld_cg_f32(pbase + 192);
      const float g2 = ld_cg_f32(pbase + 256), u2 = ld_cg_f32(pbase + 320);
      const float g3 = ld_cg_f32(pbase + 384), u3 = ld_cg_f32(pbase + 448);
      const float g4 = ld_cg_f32(pbase + 512), u4 = ld_cg_f32(pbase + 576);
      g = ((g0 + g1) + (g2 + g3)) + g4;
      u = ((u0 + u1) + (u2 + u3)) + u4;
      break;
    }
    default: {
      const float g0 = ld_cg_f32(pbase + 0), u0 = ld_cg_f32(pbase + 64);
      const float g1 = ld_cg_f32(pbase + 128), u1 = ld_cg_f32(pbase + 192);
      const float g2 = ld_cg_f32(pbase + 256), u2 = ld_cg_f32(pbase + 320);
      const float g3 = ld_cg_f32(pbase + 384), u3 = ld_cg_f32(pbase + 448);
      const float g4 = ld_cg_f32(pbase + 512), u4 = ld_cg_f32(pbase + 576);
      const float g5 = ld_cg_f32(pbase + 640), u5 = ld_cg_f32(pbase + 704);
      g = ((g0 + g1) + (g2 + g3)) + (g4 + g5);
      u = ((u0 + u1) + (u2 + u3)) + (u4 + u5);
      break;
    }
  }
}

__device__ __forceinline__ float load_fc2_partial_sum_cg(const float* __restrict__ pbase, uint32_t sk2) {
  switch (sk2) {
    case 2u: {
      const float v0 = ld_cg_f32(pbase + 0), v1 = ld_cg_f32(pbase + 128);
      return v0 + v1;
    }
    case 3u: {
      const float v0 = ld_cg_f32(pbase + 0), v1 = ld_cg_f32(pbase + 128), v2 = ld_cg_f32(pbase + 256);
      return (v0 + v1) + v2;
    }
    case 4u: {
      const float v0 = ld_cg_f32(pbase + 0), v1 = ld_cg_f32(pbase + 128);
      const float v2 = ld_cg_f32(pbase + 256), v3 = ld_cg_f32(pbase + 384);
      return (v0 + v1) + (v2 + v3);
    }
    case 5u: {
      const float v0 = ld_cg_f32(pbase + 0), v1 = ld_cg_f32(pbase + 128);
      const float v2 = ld_cg_f32(pbase + 256), v3 = ld_cg_f32(pbase + 384), v4 = ld_cg_f32(pbase + 512);
      return ((v0 + v1) + (v2 + v3)) + v4;
    }
    default: {
      const float v0 = ld_cg_f32(pbase + 0), v1 = ld_cg_f32(pbase + 128);
      const float v2 = ld_cg_f32(pbase + 256), v3 = ld_cg_f32(pbase + 384);
      const float v4 = ld_cg_f32(pbase + 512), v5 = ld_cg_f32(pbase + 640);
      return ((v0 + v1) + (v2 + v3)) + (v4 + v5);
    }
  }
}

// ---------------------------------------------------------------------------
// tcgen05 (SM100/SM103 Tensor Core, cta_group::1)
// ---------------------------------------------------------------------------

struct TCGen05 {
  union SmemDesc {
    struct {
      uint64_t start_address : 14;        // [ 0,14)
      uint64_t : 2;                       // [14,16)
      uint64_t leading_byte_offset : 14;  // [16,30)
      uint64_t : 2;                       // [30,32)
      uint64_t stride_byte_offset : 14;   // [32,46)
      uint64_t version : 2;               // [46,48) 1 on Blackwell
      uint64_t : 13;                      // [48,61)
      uint64_t layout_type : 3;           // [61,64) 0: none, 2: 128B swizzle
    };
    struct {
      uint32_t lo_bits;
      uint32_t hi_bits;
    };
    uint64_t bits;

    __device__ __forceinline__ SmemDesc advance_bytes(uint32_t bytes) const {
      SmemDesc d = *this;
      d.lo_bits += (bytes >> 4);
      return d;
    }
  };
  static_assert(sizeof(SmemDesc) == 8, "SmemDesc must be 64-bit");

  __device__ __forceinline__ static SmemDesc make_smem_desc(
      uint32_t layout_type, const void* smem, uint32_t sbo_bytes) {
    SmemDesc d{};
    d.start_address = to_shared(smem) >> 4;
    d.stride_byte_offset = sbo_bytes >> 4;
    d.version = 1;
    d.layout_type = layout_type;
    return d;
  }

  __device__ __forceinline__ static SmemDesc make_desc_kmajor_sw128(const void* smem) {
    return make_smem_desc(2u, smem, 1024u);
  }

  __device__ __forceinline__ static SmemDesc make_desc_sf_chunk(const void* smem) {
    return make_smem_desc(0u, smem, 128u);
  }

  union MxInstrDesc {
    struct {
      uint32_t : 4;               // [ 0, 4) dense
      uint32_t b_sf_id : 2;       // [ 4, 6)
      uint32_t : 1;               // [ 6, 7)
      uint32_t a_format : 3;      // [ 7,10) 5: e2m1
      uint32_t b_format : 3;      // [10,13) 0: e4m3
      uint32_t : 4;               // [13,17) no negate, K-major
      uint32_t n_dim : 6;         // [17,23) N >> 3
      uint32_t scale_format : 1;  // [23,24) 1: UE8M0
      uint32_t m_dim : 5;         // [24,29) M >> 4
      uint32_t a_sf_id : 2;       // [29,31)
      uint32_t : 1;               // [31,32)
    };
    uint32_t bits;

    __device__ __forceinline__ MxInstrDesc with_sf_id(uint32_t sf_id) const {
      MxInstrDesc d = *this;
      d.a_sf_id = sf_id;
      d.b_sf_id = sf_id;
      return d;
    }
  };
  static_assert(sizeof(MxInstrDesc) == 4, "MxInstrDesc must be 32-bit");

  __device__ __forceinline__ static void alloc(uint32_t* dst, uint32_t n_cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(to_shared(dst)), "r"(n_cols)
                 : "memory");
  }

  __device__ __forceinline__ static void relinquish_alloc_permit() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  __device__ __forceinline__ static void dealloc(uint32_t taddr, uint32_t n_cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 ::"r"(taddr), "r"(n_cols)
                 : "memory");
  }

  __device__ __forceinline__ static void fence_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }

  __device__ __forceinline__ static void fence_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }

  __device__ __forceinline__ static void wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  }

  __device__ __forceinline__ static void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 ::"r"(to_shared(bar))
                 : "memory");
  }

  __device__ __forceinline__ static void cp_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 ::"r"(taddr), "l"(sdesc)
                 : "memory");
  }

  __device__ __forceinline__ static void mma_mxf8f6f4_ss(
      uint32_t taddr_d,
      uint64_t adesc,
      uint64_t bdesc,
      uint32_t idesc,
      uint32_t taddr_sfa,
      uint32_t taddr_sfb,
      uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(taddr_sfa), "r"(taddr_sfb), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x8(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "r"(taddr)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x16(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x32(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
          "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
        : "r"(taddr)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x64(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
          "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
          "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
          "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
          "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
          "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]),
          "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
          "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]),
          "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
          "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]),
          "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
          "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]),
          "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
        : "r"(taddr)
        : "memory");
  }

  template <uint32_t kCols>
  __device__ __forceinline__ static void ld_32x32b(uint32_t taddr, void* dst) {
    uint32_t* r = reinterpret_cast<uint32_t*>(dst);
    if constexpr (kCols == 8) {
      ld_32x32b_x8(taddr, r);
    } else if constexpr (kCols == 16) {
      ld_32x32b_x16(taddr, r);
    } else if constexpr (kCols == 32) {
      ld_32x32b_x32(taddr, r);
    } else {
      static_assert(kCols == 64, "Unsupported TMEM load width");
      ld_32x32b_x64(taddr, r);
    }
  }
};

// ---------------------------------------------------------------------------
// Activation & Exact OCP MXFP8 Quantization Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ float eval_activation(
    float g, float u, float half_beta, float inv_beta, float linear_beta, float inv_linear_beta, bool has_linear_beta) {
  if constexpr (kIsSitu) {
    float out;
    if (has_linear_beta) {
      // SiTU: (0.5 * beta * tanh(g * inv_beta) * (1 + tanh(0.5 * g))) * (linear_beta * tanh(u * inv_linear_beta))
      // Uses 3 tanh.approx SFU ops (identical to sigmoid(g) = 0.5 * (1 + tanh(0.5 * g)), zero ex2/rcp).
      asm(
          "{\n\t"
          ".reg .f32 tg, sg, tu, z;\n\t"
          "mul.rn.f32 tg, %1, %4;\n\t"
          "tanh.approx.f32 tg, tg;\n\t"
          "mul.rn.f32 sg, %1, 0f3f000000;\n\t"
          "tanh.approx.f32 sg, sg;\n\t"
          "add.rn.f32 sg, sg, 0f3f800000;\n\t"
          "mul.rn.f32 tu, %2, %6;\n\t"
          "tanh.approx.f32 tu, tu;\n\t"
          "mul.rn.f32 z, %3, tg;\n\t"
          "mul.rn.f32 z, z, sg;\n\t"
          "mul.rn.f32 tu, %5, tu;\n\t"
          "mul.rn.f32 %0, z, tu;\n\t"
          "}"
          : "=f"(out)
          : "f"(g), "f"(u), "f"(half_beta), "f"(inv_beta), "f"(linear_beta), "f"(inv_linear_beta));
    } else {
      asm(
          "{\n\t"
          ".reg .f32 tg, sg, z;\n\t"
          "mul.rn.f32 tg, %1, %4;\n\t"
          "tanh.approx.f32 tg, tg;\n\t"
          "mul.rn.f32 sg, %1, 0f3f000000;\n\t"
          "tanh.approx.f32 sg, sg;\n\t"
          "add.rn.f32 sg, sg, 0f3f800000;\n\t"
          "mul.rn.f32 z, %3, tg;\n\t"
          "mul.rn.f32 z, z, sg;\n\t"
          "mul.rn.f32 %0, z, %2;\n\t"
          "}"
          : "=f"(out)
          : "f"(g), "f"(u), "f"(half_beta), "f"(inv_beta));
    }
    return out;
  } else {
    // SwiGLU: (g * sigmoid(g)) * u
    float out;
    asm(
        "{\n\t"
        ".reg .f32 z, ex, rc;\n\t"
        "mul.rn.f32 z, %1, 0fbfb8aa3b;\n\t"
        "ex2.approx.ftz.f32 ex, z;\n\t"
        "add.rn.f32 ex, ex, 0f3f800000;\n\t"
        "rcp.approx.ftz.f32 rc, ex;\n\t"
        "mul.rn.f32 z, %1, rc;\n\t"
        "mul.rn.f32 %0, z, %2;\n\t"
        "}"
        : "=f"(out)
        : "f"(g), "f"(u));
    return out;
  }
}

__device__ __forceinline__ float warp_reduce_max_abs_f32(float x) {
  float ax = fabsf(x);
  // NaN-safe: replace NaN with 0 before hardware redux
  if (isnan(ax)) ax = 0.0f;
  float res;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(res) : "f"(ax));
  return res;
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint32_t& sf_out, float& inv_scale) {
  // Bit-exact OCP MXFP8 UE8M0 scale & inv_scale = 2^(127 - sf) matching ref/basic.py & activation_quant.py.
  uint32_t sf;
  float inv;
  asm(
      "{\n\t"
      ".reg .f32 norm;\n\t"
      ".reg .u32 bits, expo, mant, bump, sf_tmp, sf_v, inv_bits;\n\t"
      ".reg .pred p_pos, p_mant_nz, p_gt_sub, p_bump, p_sf254;\n\t"
      "mul.rn.f32 norm, %2, 0f3b124925;\n\t"
      "mov.b32 bits, norm;\n\t"
      "shr.u32 expo, bits, 23;\n\t"
      "and.b32 expo, expo, 0xff;\n\t"
      "and.b32 mant, bits, 0x7fffff;\n\t"
      "setp.gt.f32 p_pos, norm, 0f00000000;\n\t"
      "setp.ne.u32 p_mant_nz, mant, 0;\n\t"
      "setp.gt.u32 p_gt_sub, bits, 0x00400000;\n\t"
      "and.pred p_bump, p_mant_nz, p_gt_sub;\n\t"
      "selp.u32 bump, 1, 0, p_bump;\n\t"
      "add.u32 sf_tmp, expo, bump;\n\t"
      "min.u32 sf_tmp, sf_tmp, 254;\n\t"
      "selp.u32 sf_v, sf_tmp, 0, p_pos;\n\t"
      "sub.u32 inv_bits, 254, sf_v;\n\t"
      "shl.b32 inv_bits, inv_bits, 23;\n\t"
      "setp.eq.u32 p_sf254, sf_v, 254;\n\t"
      "selp.u32 inv_bits, 0x00400000, inv_bits, p_sf254;\n\t"
      "mov.u32 %0, sf_v;\n\t"
      "mov.b32 %1, inv_bits;\n\t"
      "}"
      : "=r"(sf), "=f"(inv)
      : "f"(amax));
  sf_out = sf;
  inv_scale = inv;
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Stage 1: Routing Kernel (Arbitrary T, K, E_local; Zero kMaxM Cap!)
// ---------------------------------------------------------------------------

struct RouteParams {
  const int32_t* __restrict__ topk_ids;      // [T, K]
  int32_t* __restrict__ out_token_map;       // [T, K] -> compact row index in [0, T*K) or -1
  uint32_t* __restrict__ counters;           // [zero_words + 1]: fc1_done, claim1, claim2, split_done..., num_v
  VInfo* __restrict__ vinfo;                 // [max_v]
  int32_t* __restrict__ row_tokens;          // [T * K] compact token id per active row
  uint32_t* __restrict__ route_scratch;      // [2 * E_local] only when E_local > kRouteFastMaxE
  uint32_t num_tokens;
  uint32_t top_k;
  uint32_t num_local_experts;
  uint32_t expert_offset;
  uint32_t zero_words;
};

template <uint32_t kBlockN>
__global__ void __launch_bounds__(kRouteThreads, 1) route_kernel_fast(const RouteParams p) {
  const uint32_t tid = threadIdx.x;
  if (blockIdx.x == 1) {
    pdl_wait_primary();
    // Zero fc1_done, claim1, claim2, split1_done, split2_done via vectorized 16B stores (CTA 0 writes num_v).
    const uint32_t n_zero = p.zero_words;
    const uint32_t n_vec = n_zero >> 2;
    uint4* c4 = reinterpret_cast<uint4*>(p.counters);
    for (uint32_t i = tid; i < n_vec; i += kRouteThreads) {
      c4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (uint32_t i = (n_vec << 2) + tid; i < n_zero; i += kRouteThreads) {
      p.counters[i] = 0u;
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger_secondary();
    return;
  }

  // CTA 0: build compact virtual-expert tables & coalesced row_tokens in 24.3 KiB static SMEM (E_local <= 1024).
  __shared__ uint32_t s_count[kRouteFastMaxE];
  __shared__ uint32_t s_roff[kRouteFastMaxE];
  __shared__ alignas(16) int32_t s_row_tokens[4u * kRouteThreads];
  __shared__ uint64_t s_scan[32];
  __shared__ uint32_t s_total_rows;

  const uint32_t E = p.num_local_experts;
  const uint32_t lane_id = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  if (tid < E) {
    s_count[tid] = 0u;
  }
  pdl_wait_primary();
  __syncthreads();

  const uint32_t total_slots = p.num_tokens * p.top_k;
  const uint32_t K = p.top_k;
  const int32_t offset_i32 = static_cast<int32_t>(p.expert_offset);

  // Fast register-cached + SMEM-staged path when total_slots <= 4096 (covers T <= 256 at K=16):
  // Zero global scatter writes; skip out-of-range threads to avoid serialized dummy SMEM atomics!
  const bool use_reg_cache = (total_slots <= 4u * kRouteThreads);
  const bool aligned16_in = ((reinterpret_cast<uintptr_t>(p.topk_ids) & 15u) == 0u);
  const bool aligned16_out = ((reinterpret_cast<uintptr_t>(p.out_token_map) & 15u) == 0u);
  uint32_t cached_le[4];
  uint32_t cached_pos[4];
  bool cached_valid[4];
  const uint32_t base_slot = tid * 4u;

  if (use_reg_cache) {
    if (base_slot < total_slots) {
      int32_t raw[4];
      const bool full4 = (base_slot + 3u) < total_slots;
      if (full4 && aligned16_in) {
        const int4 v = reinterpret_cast<const int4*>(p.topk_ids)[tid];
        raw[0] = v.x;
        raw[1] = v.y;
        raw[2] = v.z;
        raw[3] = v.w;
      } else {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          const uint32_t s = base_slot + j;
          raw[j] = (s < total_slots) ? p.topk_ids[s] : 0;
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t s = base_slot + j;
        const bool in_bounds = (s < total_slots);
        const bool ge_off = (raw[j] >= offset_i32);
        const uint32_t le = (in_bounds && ge_off) ? static_cast<uint32_t>(raw[j] - offset_i32) : E;
        const bool valid = (le < E);
        cached_valid[j] = valid;
        cached_le[j] = le;
        cached_pos[j] = valid ? atomicAdd(&s_count[le], 1u) : 0u;
      }
    }
  } else {
    for (uint32_t slot = tid; slot < total_slots; slot += kRouteThreads) {
      const int32_t raw_id = p.topk_ids[slot];
      const bool ge_off = (raw_id >= offset_i32);
      const uint32_t le = ge_off ? static_cast<uint32_t>(raw_id - offset_i32) : E;
      if (le < E) {
        atomicAdd(&s_count[le], 1u);
      }
    }
  }
  __syncthreads();

  // Single 32-bit exclusive scan of (cnt << 16) | nv when total_slots < 65536 (covers T <= 4095 at K=16),
  // falling back to 64-bit scan for gigantic T*K >= 65536.
  const uint32_t cnt = (tid < E) ? s_count[tid] : 0u;
  const uint32_t nv = (cnt > 0u) ? div_ceil_u32(cnt, kBlockN) : 0u;
  uint32_t v0, r0;
  if (total_slots < 65536u) {
    const uint32_t packed32 = nv | (cnt << 16);
    uint32_t warp_incl = packed32;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, warp_incl, off);
      if (lane_id >= off) warp_incl += up;
    }
    if (lane_id == 31u) reinterpret_cast<uint32_t*>(s_scan)[warp_id] = warp_incl;
    __syncthreads();
    uint32_t warp_prefix = reinterpret_cast<uint32_t*>(s_scan)[lane_id];
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, warp_prefix, off);
      if (lane_id >= off) warp_prefix += up;
    }
    const uint32_t block_base = (warp_id == 0u) ? 0u : __shfl_sync(0xFFFFFFFFu, warp_prefix, warp_id - 1u);
    const uint32_t excl32 = block_base + warp_incl - packed32;
    v0 = excl32 & 0xFFFFu;
    r0 = excl32 >> 16;
  } else {
    const uint64_t packed = (uint64_t(cnt) << 32) | uint64_t(nv);
    const uint64_t warp_incl = warp_inclusive_sum_u64(packed, lane_id);
    if (lane_id == 31u) s_scan[warp_id] = warp_incl;
    __syncthreads();
    const uint64_t warp_prefix = warp_inclusive_sum_u64(s_scan[lane_id], lane_id);
    const uint64_t block_base = (warp_id == 0u) ? 0ull : __shfl_sync(0xFFFFFFFFu, warp_prefix, warp_id - 1u);
    const uint64_t excl = block_base + warp_incl - packed;
    v0 = static_cast<uint32_t>(excl & 0xFFFFFFFFull);
    r0 = static_cast<uint32_t>(excl >> 32);
  }

  if (tid < E) {
    s_roff[tid] = r0;
    if (!use_reg_cache) s_count[tid] = 0u;
    const bool reused = (nv > 1u);
    for (uint32_t c = 0; c < nv; ++c) {
      const uint32_t rem = cnt - c * kBlockN;
      const uint32_t n = rem < kBlockN ? rem : kBlockN;
      p.vinfo[v0 + c] = VInfo::pack(tid, n, r0 + c * kBlockN, reused);
    }
  }
  if (tid == E - 1u) {
    p.counters[p.zero_words] = v0 + nv;
    p.counters[p.zero_words + 1u] = r0 + cnt;
    s_total_rows = r0 + cnt;
  }
  __syncthreads();

  if (use_reg_cache) {
    const bool direct_row_tok = (total_slots <= 256u);
    if (base_slot < total_slots) {
      const bool k_mult4 = ((K & 3u) == 0u);
      const int32_t tok_shared = k_mult4 ? static_cast<int32_t>(base_slot / K) : 0;
      int32_t out_row[4];
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        if (cached_valid[j]) {
          const uint32_t row = s_roff[cached_le[j]] + cached_pos[j];
          const int32_t tok = k_mult4 ? tok_shared : static_cast<int32_t>((base_slot + j) / K);
          if (direct_row_tok) {
            p.row_tokens[row] = tok;
          } else {
            s_row_tokens[row] = tok;
          }
          out_row[j] = static_cast<int32_t>(row);
        } else {
          out_row[j] = -1;
        }
      }
      if ((base_slot + 3u) < total_slots && aligned16_out) {
        reinterpret_cast<int4*>(p.out_token_map)[tid] = make_int4(out_row[0], out_row[1], out_row[2], out_row[3]);
      } else {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
          const uint32_t s = base_slot + j;
          if (s < total_slots) p.out_token_map[s] = out_row[j];
        }
      }
    }
    if (!direct_row_tok) {
      __syncthreads();
      // Coalesced 16-byte global flush of row_tokens[0..total_rows) (<= 16 KiB = <= 1024 int4 stores).
      const uint32_t n_vec = (s_total_rows + 3u) >> 2;
      if (tid < n_vec) {
        reinterpret_cast<int4*>(p.row_tokens)[tid] = reinterpret_cast<const int4*>(s_row_tokens)[tid];
      }
    }
  } else {
    for (uint32_t slot = tid; slot < total_slots; slot += kRouteThreads) {
      const int32_t raw_id = p.topk_ids[slot];
      int32_t mapped = -1;
      if (raw_id >= offset_i32) {
        const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
        if (le < E) {
          const uint32_t pos = atomicAdd(&s_count[le], 1u);
          const uint32_t row = s_roff[le] + pos;
          p.row_tokens[row] = static_cast<int32_t>(slot / K);
          mapped = static_cast<int32_t>(row);
        }
      }
      p.out_token_map[slot] = mapped;
    }
  }
  __syncthreads();
  if (tid == 0u) pdl_trigger_secondary();
}

// General routing kernel for arbitrary E_local > 1024 using workspace scratch.
template <uint32_t kBlockN>
__global__ void __launch_bounds__(kRouteThreads, 1) route_kernel_large_e(const RouteParams p) {
  const uint32_t tid = threadIdx.x;
  if (blockIdx.x == 1) {
    pdl_wait_primary();
    const uint32_t n_zero = p.zero_words;
    const uint32_t n_vec = n_zero >> 2;
    uint4* c4 = reinterpret_cast<uint4*>(p.counters);
    for (uint32_t i = tid; i < n_vec; i += kRouteThreads) {
      c4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (uint32_t i = (n_vec << 2) + tid; i < n_zero; i += kRouteThreads) {
      p.counters[i] = 0u;
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger_secondary();
    return;
  }

  __shared__ uint64_t s_scan[32];
  pdl_wait_primary();

  const uint32_t E = p.num_local_experts;
  uint32_t* g_count = p.route_scratch;
  uint32_t* g_roff = p.route_scratch + E;

  for (uint32_t e = tid; e < E; e += kRouteThreads) {
    g_count[e] = 0u;
  }
  __syncthreads();

  const uint32_t total_slots = p.num_tokens * p.top_k;
  const uint32_t K = p.top_k;
  const int32_t offset_i32 = static_cast<int32_t>(p.expert_offset);

  for (uint32_t slot = tid; slot < total_slots; slot += kRouteThreads) {
    const int32_t raw_id = p.topk_ids[slot];
    const bool ge_off = (raw_id >= offset_i32);
    const uint32_t le = ge_off ? static_cast<uint32_t>(raw_id - offset_i32) : E;
    if (le < E) {
      atomicAdd(&g_count[le], 1u);
    }
  }
  __syncthreads();

  const uint32_t lane_id = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  uint64_t carry = 0ull;
  for (uint32_t base_e = 0; base_e < E; base_e += kRouteThreads) {
    const uint32_t e = base_e + tid;
    const uint32_t cnt = (e < E) ? g_count[e] : 0u;
    const uint32_t nv = (cnt > 0u) ? div_ceil_u32(cnt, kBlockN) : 0u;
    const uint64_t packed = (uint64_t(cnt) << 32) | uint64_t(nv);
    const uint64_t warp_incl = warp_inclusive_sum_u64(packed, lane_id);
    if (lane_id == 31u) s_scan[warp_id] = warp_incl;
    __syncthreads();
    const uint64_t warp_prefix = warp_inclusive_sum_u64(s_scan[lane_id], lane_id);
    const uint64_t block_base = (warp_id == 0u) ? 0ull : __shfl_sync(0xFFFFFFFFu, warp_prefix, warp_id - 1u);
    const uint64_t excl = carry + block_base + warp_incl - packed;
    const uint32_t v0 = static_cast<uint32_t>(excl & 0xFFFFFFFFull);
    const uint32_t r0 = static_cast<uint32_t>(excl >> 32);
    if (e < E) {
      g_roff[e] = r0;
      g_count[e] = 0u;
      const bool reused = (nv > 1u);
      for (uint32_t c = 0; c < nv; ++c) {
        const uint32_t rem = cnt - c * kBlockN;
        const uint32_t n = rem < kBlockN ? rem : kBlockN;
        p.vinfo[v0 + c] = VInfo::pack(e, n, r0 + c * kBlockN, reused);
      }
    }
    carry += __shfl_sync(0xFFFFFFFFu, warp_prefix, 31u);
    __syncthreads();
  }
  if (tid == 0u) {
    p.counters[p.zero_words] = static_cast<uint32_t>(carry & 0xFFFFFFFFull);
    p.counters[p.zero_words + 1u] = static_cast<uint32_t>(carry >> 32);
  }
  __syncthreads();

  for (uint32_t slot = tid; slot < total_slots; slot += kRouteThreads) {
    const int32_t raw_id = p.topk_ids[slot];
    int32_t mapped = -1;
    if (raw_id >= offset_i32) {
      const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
      if (le < E) {
        const uint32_t pos = atomicAdd(&g_count[le], 1u);
        const uint32_t row = g_roff[le] + pos;
        p.row_tokens[row] = static_cast<int32_t>(slot / K);
        mapped = static_cast<int32_t>(row);
      }
    }
    p.out_token_map[slot] = mapped;
  }
  __syncthreads();
  if (tid == 0u) pdl_trigger_secondary();
}

// Fast 3-stage P=16 partitioned zero-global-atomic router for E_local <= 1024 and total_slots > 4096.
__global__ void __launch_bounds__(kRouteThreads, 1) route_part_hist_kernel(const RouteParams p) {
  __shared__ uint32_t s_count[kRouteFastMaxE];
  const uint32_t tid = threadIdx.x;
  const uint32_t E = p.num_local_experts;
  if (tid < E) s_count[tid] = 0u;
  pdl_wait_primary();
  __syncthreads();

  const uint32_t total_slots = p.num_tokens * p.top_k;
  const uint32_t per_p = div_ceil_u32(total_slots, kRoutePartCtas);
  const uint32_t s_beg = blockIdx.x * per_p;
  const uint32_t s_end = (s_beg + per_p < total_slots) ? (s_beg + per_p) : total_slots;
  const int32_t offset_i32 = static_cast<int32_t>(p.expert_offset);

  for (uint32_t slot = s_beg + tid; slot < s_end; slot += kRouteThreads) {
    const int32_t raw_id = p.topk_ids[slot];
    if (raw_id >= offset_i32) {
      const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
      if (le < E) {
        atomicAdd(&s_count[le], 1u);
      }
    }
  }
  __syncthreads();
  if (tid < E) {
    p.route_scratch[size_t(blockIdx.x) * E + tid] = s_count[tid];
  }
  pdl_trigger_secondary();
}

template <uint32_t kBlockN>
__global__ void __launch_bounds__(kRouteThreads, 1) route_part_scan_kernel(const RouteParams p) {
  const uint32_t tid = threadIdx.x;
  if (blockIdx.x == 1) {
    pdl_wait_primary();
    const uint32_t n_zero = p.zero_words;
    const uint32_t n_vec = n_zero >> 2;
    uint4* c4 = reinterpret_cast<uint4*>(p.counters);
    for (uint32_t i = tid; i < n_vec; i += kRouteThreads) {
      c4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (uint32_t i = (n_vec << 2) + tid; i < n_zero; i += kRouteThreads) {
      p.counters[i] = 0u;
    }
    pdl_trigger_secondary();
    return;
  }

  __shared__ uint64_t s_scan[32];
  pdl_wait_primary();
  const uint32_t E = p.num_local_experts;
  const uint32_t lane_id = tid & 31u;
  const uint32_t warp_id = tid >> 5;

  uint32_t p_off[kRoutePartCtas];
  uint32_t cnt = 0u;
  if (tid < E) {
#pragma unroll
    for (uint32_t pp = 0u; pp < kRoutePartCtas; ++pp) {
      const uint32_t c = p.route_scratch[size_t(pp) * E + tid];
      p_off[pp] = cnt;
      cnt += c;
    }
  }

  const uint32_t nv = (cnt > 0u) ? div_ceil_u32(cnt, kBlockN) : 0u;
  const uint64_t packed = (uint64_t(cnt) << 32) | uint64_t(nv);
  const uint64_t warp_incl = warp_inclusive_sum_u64(packed, lane_id);
  if (lane_id == 31u) s_scan[warp_id] = warp_incl;
  __syncthreads();
  const uint64_t warp_prefix = warp_inclusive_sum_u64(s_scan[lane_id], lane_id);
  const uint64_t block_base = (warp_id == 0u) ? 0ull : __shfl_sync(0xFFFFFFFFu, warp_prefix, warp_id - 1u);
  const uint64_t excl = block_base + warp_incl - packed;
  const uint32_t v0 = static_cast<uint32_t>(excl & 0xFFFFFFFFull);
  const uint32_t r0 = static_cast<uint32_t>(excl >> 32);

  if (tid < E) {
#pragma unroll
    for (uint32_t pp = 0u; pp < kRoutePartCtas; ++pp) {
      p.route_scratch[size_t(pp) * E + tid] = r0 + p_off[pp];
    }
    const bool reused = (nv > 1u);
    for (uint32_t c = 0u; c < nv; ++c) {
      const uint32_t rem = cnt - c * kBlockN;
      const uint32_t n = rem < kBlockN ? rem : kBlockN;
      p.vinfo[v0 + c] = VInfo::pack(tid, n, r0 + c * kBlockN, reused);
    }
  }
  if (tid == E - 1u) {
    p.counters[p.zero_words] = v0 + nv;
    p.counters[p.zero_words + 1u] = r0 + cnt;
  }
  pdl_trigger_secondary();
}

__global__ void __launch_bounds__(kRouteThreads, 1) route_part_scatter_kernel(const RouteParams p) {
  __shared__ uint32_t s_off[kRouteFastMaxE];
  const uint32_t tid = threadIdx.x;
  const uint32_t E = p.num_local_experts;
  pdl_wait_primary();
  if (tid < E) {
    s_off[tid] = p.route_scratch[size_t(blockIdx.x) * E + tid];
  }
  __syncthreads();

  const uint32_t total_slots = p.num_tokens * p.top_k;
  const uint32_t K = p.top_k;
  const bool k_pow2 = ((K & (K - 1u)) == 0u);
  const uint32_t k_shift = k_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(K)) - 1) : 0u;
  const uint32_t per_p = div_ceil_u32(total_slots, kRoutePartCtas);
  const uint32_t s_beg = blockIdx.x * per_p;
  const uint32_t s_end = (s_beg + per_p < total_slots) ? (s_beg + per_p) : total_slots;
  const int32_t offset_i32 = static_cast<int32_t>(p.expert_offset);

  for (uint32_t slot = s_beg + tid; slot < s_end; slot += kRouteThreads) {
    const int32_t raw_id = p.topk_ids[slot];
    int32_t mapped = -1;
    if (raw_id >= offset_i32) {
      const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
      if (le < E) {
        const uint32_t row = atomicAdd(&s_off[le], 1u);
        p.row_tokens[row] = static_cast<int32_t>(k_pow2 ? (slot >> k_shift) : (slot / K));
        mapped = static_cast<int32_t>(row);
      }
    }
    p.out_token_map[slot] = mapped;
  }
  pdl_trigger_secondary();
}

// Stage 1.5 (for kBlockN >= 64): compact contiguous x_perm [total_rows, H] + SWIZZLE_32_4_4 x_sf_perm [num_v, H/128, 512].
// Eliminates per-K-tile TMA gather4 issue bottleneck in large-T FC1 by enabling single 2D TMA 128xkBlockN loads!
struct GatherXParams {
  const uint8_t* __restrict__ x_fp8;
  const uint8_t* __restrict__ x_sf;
  const VInfo* __restrict__ vinfo;
  const int32_t* __restrict__ row_tokens;
  const uint32_t* __restrict__ counters;
  uint8_t* __restrict__ x_perm;
  uint8_t* __restrict__ x_sf_perm;
  uint32_t H;
  uint32_t zero_words;
};

template <uint32_t kBlockN>
__global__ void __launch_bounds__(kNumThreads, 4) gather_x_perm_kernel(const GatherXParams p) {
  pdl_wait_primary();
  const uint32_t num_v = p.counters[p.zero_words];
  const uint32_t total_rows = p.counters[p.zero_words + 1u];
  const uint32_t warp_in_cta = threadIdx.x >> 5;
  const uint32_t lane_id = threadIdx.x & 31u;
  const uint32_t warps_per_cta = kNumThreads >> 5;
  const uint32_t gwarp = blockIdx.x * warps_per_cta + warp_in_cta;
  const uint32_t total_warps = gridDim.x * warps_per_cta;
  const uint32_t H = p.H;

  // Phase A: vectorized 16B copy x_fp8[row_tokens[row], :] -> x_perm[row, :]
  const uint32_t vec_cols = H >> 4;  // H / 16
  for (uint32_t row = gwarp; row < total_rows; row += total_warps) {
    const uint32_t tok = static_cast<uint32_t>(p.row_tokens[row]);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(p.x_fp8 + size_t(tok) * H);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(p.x_perm + size_t(row) * H);
#pragma unroll 4
    for (uint32_t c = lane_id; c < vec_cols; c += 32u) {
      dst[c] = src[c];
    }
  }

  // Phase B: pack linear x_sf into SWIZZLE_32_4_4 512B atoms x_sf_perm[v, k128]
  // One warp per virtual expert v: loads row_tokens ONCE per expert instead of num_k128 times!
  constexpr uint32_t kQuads = (kBlockN + 31u) / 32u;
  const uint32_t num_k128 = H >> 7;
  const uint32_t sf_row_stride = H >> 5;  // H / 32
  for (uint32_t v = gwarp; v < num_v; v += total_warps) {
    const VInfo vi = p.vinfo[v];
    const uint32_t n_tok = ((vi.expert_and_count >> 24) & 0x7Fu) + 1u;
    const uint32_t rb = vi.row_base;
    bool valid_q[kQuads];
    const uint32_t* sf_src_q[kQuads];
#pragma unroll
    for (uint32_t q = 0u; q < kQuads; ++q) {
      const uint32_t r = q * 32u + lane_id;
      valid_q[q] = (r < n_tok);
      const uint32_t tok = valid_q[q] ? static_cast<uint32_t>(p.row_tokens[size_t(rb) + r]) : 0u;
      sf_src_q[q] = reinterpret_cast<const uint32_t*>(p.x_sf + size_t(tok) * sf_row_stride);
    }
    uint8_t* dst_v = p.x_sf_perm + size_t(v) * size_t(num_k128) * kAtomBytes + lane_id * 16u;
    for (uint32_t st = 0u; st < num_k128; ++st) {
      uint4 sfb_vec = make_uint4(0u, 0u, 0u, 0u);
      if (valid_q[0]) sfb_vec.x = sf_src_q[0][st];
      if constexpr (kQuads >= 2u) {
        if (valid_q[1]) sfb_vec.y = sf_src_q[1][st];
      }
      if constexpr (kQuads >= 3u) {
        if (valid_q[2]) sfb_vec.z = sf_src_q[2][st];
      }
      if constexpr (kQuads >= 4u) {
        if (valid_q[3]) sfb_vec.w = sf_src_q[3][st];
      }
      *reinterpret_cast<uint4*>(dst_v + size_t(st) * kAtomBytes) = sfb_vec;
    }
  }
  pdl_trigger_secondary();
}

// ---------------------------------------------------------------------------
// Stage 2: Persistent Blackwell tcgen05 MoE Kernel (FC1 + Act/MXFP8 + FC2)
// ---------------------------------------------------------------------------

struct MoeParams {
  const uint8_t* __restrict__ w13_sf;    // [E_local, 2 * I_local, H / 32] SWIZZLE_32_4_4
  const uint8_t* __restrict__ w2_sf;     // [E_local, H, I_local / 32] SWIZZLE_32_4_4
  const uint8_t* __restrict__ x_sf;      // [T, H / 32] linear UE8M0 (kBlockN <= 32)
  const uint8_t* __restrict__ x_sf_perm; // [max_v * (H / 128), 512] SWIZZLE_32_4_4 atoms (kBlockN >= 64)
  const VInfo* __restrict__ vinfo;       // [max_v] packed (expert, count, row_base)
  const int32_t* __restrict__ row_tokens;// [T * K] compact token id per active row
  uint8_t* __restrict__ act;             // [T * K + kBlockN, I_local] compact E4M3
  uint8_t* __restrict__ act_sf;          // [max_v * (I_local / 128), 512] SWIZZLE_32_4_4 atoms
  float* __restrict__ fc1_partials;      // [max_sk1_slots, kBlockN, 128] FP32 (used when runtime sk1 > 1)
  float* __restrict__ fc2_partials;      // [max_sk2_slots, kBlockN, 128] FP32 (used when runtime sk2 > 1)
  __nv_bfloat16* __restrict__ out_slots; // [T * K, H] compact BF16
  uint32_t* __restrict__ counters;       // [zero_words + 2]
  uint32_t H;
  uint32_t I_local;
  uint32_t max_v;
  uint32_t split1_words;
  uint32_t max_w1;
  uint32_t max_sk1_slots;
  uint32_t max_w2;
  uint32_t max_sk2_slots;
  uint32_t zero_words;
  float half_beta;
  float inv_beta;
  float linear_beta;
  float inv_linear_beta;
  uint32_t has_linear_beta;
};

template <uint32_t N>
struct Ring {
  uint32_t stage = 0;
  uint32_t phase = 0;

  __device__ __forceinline__ void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

template <uint32_t kBlockN, uint32_t kStages, bool kFused64>
struct Smem {
  // Unified stage slot shared between FC1 and FC2:
  //   kFused64    (kBlockN in {8, 16})         : K=256 fused [gate_64; up_64], 2 A-boxes + 2 B-boxes + 1-wave Split-K
  //   !kFused64   (kBlockN in {16,32,64,96,112}): K=128 dual [gate_128, up_128], 2 A-boxes + 1 B-box, 2-stage TMEM
  //   kPreGatherX (kBlockN >= 64)              : uses pre-gathered contiguous x_perm + x_sf_perm (no idx[] in SMEM!)
  static_assert(!kFused64 || kBlockN <= 16u, "kFused64 is only used for kBlockN in {8, 16}");
  static constexpr bool kPreGatherX = (kBlockN >= 64u);

  static constexpr uint32_t kABoxBytes = 128u * 128u;
  static constexpr uint32_t kBBoxBytes = kBlockN * 128u;
  static constexpr uint32_t kNumBBoxes = kFused64 ? 2u : 1u;
  static constexpr uint32_t kNumSfaAtoms = kFused64 ? 4u : 2u;
  static constexpr uint32_t kSlotBytes =
      2u * kABoxBytes + kNumBBoxes * kBBoxBytes + kNumSfaAtoms * kAtomBytes + 2u * kAtomBytes;
  static_assert(kSlotBytes % 1024u == 0u, "kSlotBytes must preserve 1024B SWIZZLE_128B alignment");
  static constexpr uint32_t kUpBufCols = kFused64 ? kBlockN : 1u;
  static constexpr uint32_t kInfoIdxLen = kPreGatherX ? 1u : kBlockN;
  static constexpr uint32_t kAccStages = 2u;

  struct alignas(16) Info {
    int32_t idx[kInfoIdxLen];  // FC1: token index t (unused when kPreGatherX or FC2)
    uint32_t v;
    uint32_t tile;             // FC1: 64-ch (kFused64) or 128-ch tile; FC2: 2-tile pair or mt0 (sk2 > 1)
    uint32_t e;
    uint32_t row_base;
    uint16_t k_start;
    uint16_t k_end;
    uint8_t sk;                // Split-K index in [0..sk1) or [0..sk2)
    uint8_t w_reused;          // 1 if expert has >1 virtual chunks (use L2::evict_normal for weights)
    uint8_t n_fc1;             // >0 for FC1 item, 0 otherwise
    uint8_t n_fc2;             // >0 for FC2 item, 0 otherwise
  };

  uint8_t slots[kStages][kSlotBytes];
  alignas(16) Info info[kInfoDepth];
  alignas(16) float up_buf[2][kUpBufCols][32];  // Bank-conflict-free warps (2,3)->(0,1) up handoff (2-4 KiB)
  uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t tmem_full[kAccStages];
  uint64_t tmem_empty[kAccStages];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint32_t tmem_base;
  uint32_t epi_is_last;

  __device__ __forceinline__ uint8_t* a(uint32_t s) { return slots[s]; }
  __device__ __forceinline__ uint8_t* b(uint32_t s) { return slots[s] + 2u * kABoxBytes; }
  __device__ __forceinline__ uint8_t* sfa(uint32_t s) {
    return slots[s] + 2u * kABoxBytes + kNumBBoxes * kBBoxBytes;
  }
  __device__ __forceinline__ uint8_t* sfb(uint32_t s) { return sfa(s) + kNumSfaAtoms * kAtomBytes; }
};

template <uint32_t kBlockN, bool kFused64>
__host__ __device__ constexpr uint32_t compute_num_stages() {
  using S1 = Smem<kBlockN, 1, kFused64>;
  constexpr uint32_t kPerStage = S1::kSlotBytes + 2u * sizeof(uint64_t);
  constexpr uint32_t kFixed = sizeof(S1) - kPerStage;
  constexpr uint32_t kStages = (kSmemBudget - 1024u - kFixed) / kPerStage;
  static_assert(kStages >= 2u, "Need at least 2 pipeline stages");
  static_assert(sizeof(Smem<kBlockN, kStages, kFused64>) + 1024u <= kSmemBudget, "SMEM budget exceeded");
  static_assert(sizeof(Smem<kBlockN, kStages + 1u, kFused64>) + 1024u > kSmemBudget, "Stages not maximized");
  return kStages;
}

enum WarpRole : uint32_t {
  WARP_TMA = 0,
  WARP_MMA = 1,
  WARP_SCHED = 2,
  WARP_SF = 3,
  WARP_EPI_START = 4,
};

[[maybe_unused]] constexpr uint32_t kBarEpiAll = 3u;

template <uint32_t kBlockN, bool kFused64, bool kActSitu>
__global__ void __launch_bounds__(kNumThreads, 1) moe_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const MoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kStages = compute_num_stages<kBlockN, kFused64>();
  using S = Smem<kBlockN, kStages, kFused64>;
  constexpr bool kPreGatherX = S::kPreGatherX;
  constexpr bool kEnableSplitK = kFused64;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& smem = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, threadIdx.x >> 5, 0);
  const uint32_t lane_id = get_lane_id();

  // TMEM layout (128 cols for kBlockN=8, 256 cols for kBlockN=16/32, 512 cols for kBlockN=64/96/112):
  //   [0, kAccStages * kAccCols)           : kAccStages accumulator slots of kAccCols cols
  //   [kAccStages * kAccCols + s*16, +16)  : stage s scale atoms (SFA0=+0, SFA1=+4, SFB0=+8, SFB1=+12)
  constexpr uint32_t kAccStages = S::kAccStages;
  constexpr uint32_t kAccCols = 2u * kBlockN;
  constexpr uint32_t kSfCol = kAccStages * kAccCols;
  constexpr uint32_t kTmemNeed = kSfCol + 16u * kStages;
  constexpr uint32_t kTmemCols = (kTmemNeed <= 128u) ? 128u : ((kTmemNeed <= 256u) ? 256u : 512u);
  static_assert(kTmemNeed <= 512u, "TMEM requirement exceeds Blackwell 512-column limit");

  // Prologue runs ahead of PDL wait (touches nothing from route_kernel); TMEM alloc runs after PDL wait.
  if (warp_id == WARP_MMA && lane_id == 0u) {
    for (uint32_t s = 0; s < kStages; ++s) {
      mbar_init(&smem.full[s], 2u);   // WARP_TMA + WARP_SF
      mbar_init(&smem.empty[s], 1u);  // WARP_MMA tcgen05::commit
    }
    for (uint32_t i = 0; i < kAccStages; ++i) {
      mbar_init(&smem.tmem_full[i], 1u);  // WARP_MMA tcgen05::commit
      mbar_init(&smem.tmem_empty[i], 4u); // 4 epilogue warps
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      mbar_init(&smem.info_full[i], 1u);  // WARP_SCHED
      mbar_init(&smem.info_empty[i], 2u); // WARP_MMA + WARP_EPI
    }
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
  }

  pdl_wait_primary();
  if (warp_id == WARP_SF) {
    TCGen05::alloc(&smem.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  }
  __syncthreads();
  TCGen05::fence_after_thread_sync();

  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_v = p.counters[p.zero_words];
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;
  const uint32_t num_m128 = I_local >> 7;                               // I_local / 128
  const uint32_t num_fc1_tiles = kFused64 ? (I_local >> 6) : num_m128;  // I/64 (kFused64) or I/128
  const uint32_t num_fc1_k128 = H >> 7;                                 // H / 128
  const uint32_t num_fc1_stages = kFused64 ? (num_fc1_k128 >> 1) : num_fc1_k128;
  const uint32_t num_h_tiles = H >> 7;                                  // H / 128 M-tiles in W2
  const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;               // 2-tile chunking across H
  const uint32_t num_fc2_stages = num_m128;                             // I_local / 128 K-atoms in FC2
  const size_t w13_sf_expert_bytes = size_t(2) * size_t(I_local) * size_t(H >> 5);
  const size_t w2_sf_expert_bytes = size_t(H) * size_t(I_local >> 5);

  // Runtime dynamic 1-wave Split-K selection from exact active virtual experts vs SMs (100% general!).
  // Only split when ALL splits fit in 1 single wave (W * sk <= gridDim.x) so slowest-SM stages drop by ~sk!
  uint32_t sk1 = 1u;
  uint32_t sk2 = 1u;
  if constexpr (kEnableSplitK) {
    const uint64_t W1_64 = uint64_t(num_v) * uint64_t(num_fc1_tiles);
    if (W1_64 > 0ull && W1_64 * 2ull <= uint64_t(gridDim.x) && W1_64 <= uint64_t(p.max_w1) && num_fc1_stages >= 4u) {
      const uint32_t W1 = static_cast<uint32_t>(W1_64);
      uint32_t max_s1 = gridDim.x / W1;
      if (max_s1 > kSplitKMaxSk) max_s1 = kSplitKMaxSk;
      if (max_s1 > (num_fc1_stages >> 1)) max_s1 = num_fc1_stages >> 1;
      while (max_s1 > 1u && uint64_t(W1) * uint64_t(max_s1) > uint64_t(p.max_sk1_slots)) {
        --max_s1;
      }
      if (max_s1 > 1u) sk1 = max_s1;
    }
    const uint64_t W2_64 = uint64_t(num_v) * uint64_t(num_h_tiles);
    if (W2_64 > 0ull && W2_64 * 2ull <= uint64_t(gridDim.x) && W2_64 <= uint64_t(p.max_w2) && num_fc2_stages >= 4u) {
      const uint32_t W2_single = static_cast<uint32_t>(W2_64);
      uint32_t max_s2 = gridDim.x / W2_single;
      if (max_s2 > kSplitKMaxSk) max_s2 = kSplitKMaxSk;
      if (max_s2 > (num_fc2_stages >> 1)) max_s2 = num_fc2_stages >> 1;
      while (max_s2 > 1u && uint64_t(W2_single) * uint64_t(max_s2) > uint64_t(p.max_sk2_slots)) {
        --max_s2;
      }
      if (max_s2 > 1u) sk2 = max_s2;
    }
  }

  if (warp_id == WARP_TMA) {
    if (elect_one_lane()) {
      const uint64_t policy_evict_first = make_evict_first_policy();
      const uint64_t policy_evict_normal = make_evict_normal_policy();
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;

      // ---- FC1 TMA Producer ----
      while (true) {
        mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        const uint32_t n_tok = inf.n_fc1;
        if (n_tok == 0u) break;

        const uint32_t e = inf.e;
        const uint32_t tile = inf.tile;
        const uint32_t k_start = inf.k_start;
        const uint32_t k_end = inf.k_end;
        const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;

        if constexpr (kFused64) {
          const uint32_t num_groups = (n_tok + 3u) >> 2;  // ceil(n_tok / 4)
          int32_t r_idx[kBlockN];
#pragma unroll
          for (uint32_t i = 0; i < kBlockN; ++i) {
            r_idx[i] = inf.idx[i < n_tok ? i : (n_tok - 1u)];
          }
          // Double-width K=256 fused [gate_64; up_64]: 4 x 4KiB W13 TMA tiles + 2 x 1KiB W13_SF bulk loads + 2 x gather4 X.
          const uint32_t m128 = tile >> 1;
          const int32_t y_gate = static_cast<int32_t>(e * 2u * I_local + tile * 64u);
          const int32_t y_up = y_gate + static_cast<int32_t>(I_local);
          const uint8_t* sfa_gate_base = p.w13_sf + size_t(e) * w13_sf_expert_bytes +
                                         size_t(m128) * size_t(num_fc1_k128) * kAtomBytes;
          const uint8_t* sfa_up_base = sfa_gate_base + size_t(num_m128) * size_t(num_fc1_k128) * kAtomBytes;
          const uint32_t stage_tx = 4u * kWeightBoxTx64 + 4u * kAtomBytes + 2u * num_groups * 512u;

          for (uint32_t st = k_start; st < k_end; ++st) {
            mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint64_t* bar = &smem.full[ring.stage];
            const uint32_t a = to_shared(smem.a(ring.stage));
            const uint32_t b = to_shared(smem.b(ring.stage));
            const int32_t x0 = static_cast<int32_t>((2u * st) << 7);
            const int32_t x1 = x0 + 128;

            mbar_arrive_expect_tx(bar, stage_tx);
            tma_load_2d_hint(a + 0u, &tmap_w13, x0, y_gate, bar, policy);
            tma_load_2d_hint(a + 8192u, &tmap_w13, x0, y_up, bar, policy);
            tma_load_2d_hint(a + S::kABoxBytes + 0u, &tmap_w13, x1, y_gate, bar, policy);
            tma_load_2d_hint(a + S::kABoxBytes + 8192u, &tmap_w13, x1, y_up, bar, policy);
            bulk_load_hint(
                smem.sfa(ring.stage), sfa_gate_base + size_t(st) * (2u * kAtomBytes), 2u * kAtomBytes, bar, policy);
            bulk_load_hint(
                smem.sfa(ring.stage) + 2u * kAtomBytes,
                sfa_up_base + size_t(st) * (2u * kAtomBytes),
                2u * kAtomBytes,
                bar,
                policy);

#pragma unroll
            for (uint32_t g = 0; g < kBlockN / 4u; ++g) {
              if (g < num_groups) {
                tma_gather4(
                    b + g * 512u,
                    &tmap_x,
                    x0,
                    r_idx[4u * g + 0u],
                    r_idx[4u * g + 1u],
                    r_idx[4u * g + 2u],
                    r_idx[4u * g + 3u],
                    bar);
                tma_gather4(
                    b + S::kBBoxBytes + g * 512u,
                    &tmap_x,
                    x1,
                    r_idx[4u * g + 0u],
                    r_idx[4u * g + 1u],
                    r_idx[4u * g + 2u],
                    r_idx[4u * g + 3u],
                    bar);
              }
            }
            ring.advance();
          }
        } else {
          // Fused 128-ch K=128 stage (kBlockN in {16, 32, 64, 96, 112}).
          const int32_t y_gate = static_cast<int32_t>(e * 2u * I_local + tile * 128u);
          const int32_t y_up = y_gate + static_cast<int32_t>(I_local);
          const uint8_t* sfa_gate_base = p.w13_sf + size_t(e) * w13_sf_expert_bytes +
                                         size_t(tile) * size_t(num_fc1_k128) * kAtomBytes;
          const uint8_t* sfa_up_base = sfa_gate_base + size_t(num_m128) * size_t(num_fc1_k128) * kAtomBytes;

          if constexpr (kPreGatherX) {
            const int32_t x_row = static_cast<int32_t>(inf.row_base);
            const uint32_t stage_tx = 2u * (kWeightBoxTx + kAtomBytes) + S::kBBoxBytes;
            for (uint32_t st = k_start; st < k_end; ++st) {
              mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
              uint64_t* bar = &smem.full[ring.stage];
              const uint32_t a = to_shared(smem.a(ring.stage));
              const uint32_t b = to_shared(smem.b(ring.stage));
              const int32_t x_coord = static_cast<int32_t>(st << 7);

              mbar_arrive_expect_tx(bar, stage_tx);
              tma_load_2d_hint(a, &tmap_w13, x_coord, y_gate, bar, policy);
              tma_load_2d_hint(a + S::kABoxBytes, &tmap_w13, x_coord, y_up, bar, policy);
              bulk_load_hint(smem.sfa(ring.stage), sfa_gate_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              bulk_load_hint(
                  smem.sfa(ring.stage) + kAtomBytes, sfa_up_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              tma_load_2d(b, &tmap_x, x_coord, x_row, bar);
              ring.advance();
            }
          } else {
            const uint32_t num_groups = (n_tok + 3u) >> 2;  // ceil(n_tok / 4)
            const uint32_t stage_tx = 2u * (kWeightBoxTx + kAtomBytes) + num_groups * 512u;
            int32_t r_idx[kBlockN];
#pragma unroll
            for (uint32_t i = 0; i < kBlockN; ++i) {
              r_idx[i] = inf.idx[i < n_tok ? i : (n_tok - 1u)];
            }
            for (uint32_t st = k_start; st < k_end; ++st) {
              mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
              uint64_t* bar = &smem.full[ring.stage];
              const uint32_t a = to_shared(smem.a(ring.stage));
              const uint32_t b = to_shared(smem.b(ring.stage));
              const int32_t x_coord = static_cast<int32_t>(st << 7);

              mbar_arrive_expect_tx(bar, stage_tx);
              tma_load_2d_hint(a, &tmap_w13, x_coord, y_gate, bar, policy);
              tma_load_2d_hint(a + S::kABoxBytes, &tmap_w13, x_coord, y_up, bar, policy);
              bulk_load_hint(smem.sfa(ring.stage), sfa_gate_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              bulk_load_hint(
                  smem.sfa(ring.stage) + kAtomBytes, sfa_up_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);

#pragma unroll
              for (uint32_t g = 0; g < kBlockN / 4u; ++g) {
                if (g < num_groups) {
                  tma_gather4(
                      b + g * 512u,
                      &tmap_x,
                      x_coord,
                      r_idx[4u * g + 0u],
                      r_idx[4u * g + 1u],
                      r_idx[4u * g + 2u],
                      r_idx[4u * g + 3u],
                      bar);
                }
              }
              ring.advance();
            }
          }
        }
        iring.advance();
      }

      // ---- FC2 TMA Producer ----
      uint32_t cur_v_fc2 = 0xFFFFFFFFu;
      while (true) {
        mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.n_fc2 == 0u) break;

        const uint32_t v = inf.v;
        const uint32_t e = inf.e;
        const uint32_t mt0 = (sk2 > 1u) ? inf.tile : (2u * inf.tile);
        const bool has_m1 = (sk2 == 1u) && ((mt0 + 1u) < num_h_tiles);
        const uint32_t row_base = inf.row_base;
        const uint32_t k_start = inf.k_start;
        const uint32_t k_end = inf.k_end;
        const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
        const int32_t y_m0 = static_cast<int32_t>(e * H + mt0 * 128u);
        const int32_t y_m1 = y_m0 + 128;
        const int32_t act_row = static_cast<int32_t>(row_base);
        const uint8_t* sfa_m0_base = p.w2_sf + size_t(e) * w2_sf_expert_bytes +
                                     size_t(mt0) * size_t(num_fc2_stages) * kAtomBytes;
        const uint8_t* sfa_m1_base = sfa_m0_base + size_t(num_fc2_stages) * kAtomBytes;
        const uint32_t stage_tx = (has_m1 ? 2u : 1u) * (kWeightBoxTx + kAtomBytes) + S::kBBoxBytes;
        iring.advance();

        if (v != cur_v_fc2) {
          fence_proxy_async_global();
          cur_v_fc2 = v;
        }

        for (uint32_t st = k_start; st < k_end; ++st) {
          mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
          uint64_t* bar = &smem.full[ring.stage];
          const uint32_t a = to_shared(smem.a(ring.stage));
          const int32_t x_coord = static_cast<int32_t>(st << 7);

          mbar_arrive_expect_tx(bar, stage_tx);
          tma_load_2d_hint(a, &tmap_w2, x_coord, y_m0, bar, policy);
          bulk_load_hint(smem.sfa(ring.stage), sfa_m0_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
          if (has_m1) {
            tma_load_2d_hint(a + S::kABoxBytes, &tmap_w2, x_coord, y_m1, bar, policy);
            bulk_load_hint(
                smem.sfa(ring.stage) + kAtomBytes, sfa_m1_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
          }
          tma_load_2d(to_shared(smem.b(ring.stage)), &tmap_act, x_coord, act_row, bar);
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_SCHED) {
    // Scheduler: FC1 converged across warp 2 (populates token list), FC2 single-lane (zero token list!).
    Ring<kInfoDepth> iring;
    Ring<kInfoDepth> prev_ring;
    bool has_prev = false;

    const uint32_t claim1_word = p.max_v;
    const uint32_t claim2_word = p.max_v + 1u;

    // ---- FC1 Scheduler (expert-major, tile-major, optional 1-wave Split-K1) ----
    {
      const uint32_t num_items = num_fc1_tiles * num_v * sk1;
      uint32_t claim_next = 0u;
      if (lane_id == 0u) {
        claim_next = (num_items > 0u) ? atomicAdd(p.counters + claim1_word, 1u) : 0u;
      }
      while (true) {
        const uint32_t i = __shfl_sync(0xFFFFFFFFu, claim_next, 0);
        uint32_t v, tile, sk = 0u, k_start = 0u, k_end = num_fc1_stages;
        if (sk1 == 1u) {
          v = i / num_fc1_tiles;
          tile = i % num_fc1_tiles;
        } else {
          const uint32_t vt = i / sk1;
          sk = i % sk1;
          v = vt / num_fc1_tiles;
          tile = vt % num_fc1_tiles;
          k_start = (num_fc1_stages * sk) / sk1;
          k_end = (num_fc1_stages * (sk + 1u)) / sk1;
        }
        const VInfo vi = p.vinfo[(v < p.max_v) ? v : 0u];
        if (i >= num_items) break;

        const uint32_t e = vi.expert();
        const uint32_t n = vi.count();
        const uint32_t rb = vi.row_base;
        const bool reused = vi.reused();
        const int32_t tok_i = (!kPreGatherX && lane_id < n) ? p.row_tokens[size_t(rb) + lane_id] : 0;

        mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
        auto& inf = smem.info[iring.stage];
        if (lane_id == 0u) {
          inf.v = v;
          inf.tile = tile;
          inf.e = e;
          inf.row_base = rb;
          inf.k_start = static_cast<uint16_t>(k_start);
          inf.k_end = static_cast<uint16_t>(k_end);
          inf.sk = static_cast<uint8_t>(sk);
          inf.w_reused = reused ? 1u : 0u;
          inf.n_fc1 = static_cast<uint8_t>(n);
          inf.n_fc2 = 0u;
        }
        if constexpr (!kPreGatherX) {
          if (lane_id < n) {
            inf.idx[lane_id] = tok_i;
          }
        }
        __syncwarp();
        if (lane_id == 0u) {
          mbar_arrive(&smem.info_full[iring.stage]);
          if (has_prev) {
            mbar_wait_parity(&smem.info_empty[prev_ring.stage], prev_ring.phase);
          }
          claim_next = atomicAdd(p.counters + claim1_word, 1u);
        }
        prev_ring = iring;
        has_prev = true;
        iring.advance();
      }
    }

    // ---- FC2 Scheduler (single-lane! Groups of 8 virtual experts, tile-major; optional 1-wave Split-K2) ----
    if (lane_id == 0u) {
      if (sk2 > 1u) {
        const uint32_t num_claims = num_v * num_h_tiles * sk2;
        uint32_t claim_next = (num_claims > 0u) ? atomicAdd(p.counters + claim2_word, 1u) : 0u;
        while (claim_next < num_claims) {
          const uint32_t j = claim_next;
          claim_next = atomicAdd(p.counters + claim2_word, 1u);
          const uint32_t vh = j / sk2;
          const uint32_t s2 = j % sk2;
          const uint32_t v = vh / num_h_tiles;
          const uint32_t mt0 = vh % num_h_tiles;
          const uint32_t k_start = (num_fc2_stages * s2) / sk2;
          const uint32_t k_end = (num_fc2_stages * (s2 + 1u)) / sk2;

          const VInfo vi = p.vinfo[v];
          while (load_acquire_u32(p.counters + v) < num_fc1_tiles) {
            nanosleep_ns(64u);
          }

          mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
          auto& inf = smem.info[iring.stage];
          inf.v = v;
          inf.tile = mt0;
          inf.e = vi.expert();
          inf.row_base = vi.row_base;
          inf.k_start = static_cast<uint16_t>(k_start);
          inf.k_end = static_cast<uint16_t>(k_end);
          inf.sk = static_cast<uint8_t>(s2);
          inf.w_reused = vi.reused() ? 1u : 0u;
          inf.n_fc1 = 0u;
          inf.n_fc2 = static_cast<uint8_t>(vi.count());
          mbar_arrive(&smem.info_full[iring.stage]);
          prev_ring = iring;
          has_prev = true;
          iring.advance();
        }
      } else {
        const uint32_t num_claims = num_fc2_items * num_v;
        const uint32_t num_full = num_v >> 3;
        const uint32_t num_rest = num_v & 7u;
        const uint32_t full_claims = num_full * 8u * num_fc2_items;
        const bool gate_fc2 = (num_fc2_stages > 4u) && (num_claims <= 12u * gridDim.x);

        uint32_t claim_next = (num_claims > 0u) ? atomicAdd(p.counters + claim2_word, 1u) : 0u;

        while (claim_next < num_claims) {
          const uint32_t j = claim_next;
          const Ring<kInfoDepth> wait_ring = prev_ring;
          const bool wait_has_prev = has_prev;
          if (!gate_fc2) {
            claim_next = atomicAdd(p.counters + claim2_word, 1u);
          }

          uint32_t v, tile;
          if (j < full_claims) {
            const uint32_t blk_size = 8u * num_fc2_items;
            const uint32_t r = j % blk_size;
            v = (j / blk_size) * 8u + (r & 7u);
            tile = r >> 3;
          } else {
            const uint32_t r = j - full_claims;
            v = (num_full << 3) + (r % num_rest);
            tile = r / num_rest;
          }

          const VInfo vi = p.vinfo[v];
          const uint32_t e = vi.expert();
          const uint32_t n = vi.count();
          const uint32_t rb = vi.row_base;

          while (load_acquire_u32(p.counters + v) < num_fc1_tiles) {
            nanosleep_ns(64u);
          }

          mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
          auto& inf = smem.info[iring.stage];
          inf.v = v;
          inf.tile = tile;
          inf.e = e;
          inf.row_base = rb;
          inf.k_start = 0u;
          inf.k_end = static_cast<uint16_t>(num_fc2_stages);
          inf.sk = 0u;
          inf.w_reused = vi.reused() ? 1u : 0u;
          inf.n_fc1 = 0u;
          inf.n_fc2 = static_cast<uint8_t>(n);
          mbar_arrive(&smem.info_full[iring.stage]);
          prev_ring = iring;
          has_prev = true;
          iring.advance();

          if (gate_fc2) {
            if (wait_has_prev) {
              mbar_wait_parity(&smem.info_empty[wait_ring.stage], wait_ring.phase);
            }
            claim_next = atomicAdd(p.counters + claim2_word, 1u);
          }
        }
      }

      // Publish end-of-work sentinel (n_fc1 = 0, n_fc2 = 0).
      mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      smem.info[iring.stage].n_fc1 = 0u;
      smem.info[iring.stage].n_fc2 = 0u;
      mbar_arrive(&smem.info_full[iring.stage]);
    }
  } else if (warp_id == WARP_SF) {
    // Token / weight SF producer (FC1) and intermediate SF producer (FC2).
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    const uint32_t sf_row_stride = H >> 5;  // H / 32 (multiple of 4)

    // ---- FC1 Scale Producer ----
    if constexpr (!kPreGatherX) {
      const bool aligned16_xsf = ((sf_row_stride & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(p.x_sf) & 15u) == 0u);
      const bool use_sf_reg = (num_fc1_k128 <= 4u * kMaxSfRegVecs) && aligned16_xsf;
      uint4 sf_reg[kMaxSfRegVecs];

      uint32_t cur_v = 0xFFFFFFFFu;
      bool valid_lane = false;
      const uint32_t* sf_src = nullptr;
      while (true) {
        mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        const uint32_t n_tok = inf.n_fc1;
        if (n_tok == 0u) break;

        const uint32_t v = inf.v;
        const uint32_t k_start = inf.k_start;
        const uint32_t k_end = inf.k_end;
        if (v != cur_v) {
          valid_lane = (lane_id < n_tok);
          const uint32_t tok = valid_lane ? static_cast<uint32_t>(inf.idx[lane_id]) : 0u;
          sf_src = reinterpret_cast<const uint32_t*>(p.x_sf + size_t(tok) * sf_row_stride);
          if (use_sf_reg) {
            const uint32_t num_vecs = num_fc1_k128 >> 2;
            const uint4* src4 = reinterpret_cast<const uint4*>(sf_src);
#pragma unroll
            for (uint32_t a = 0; a < kMaxSfRegVecs; ++a) {
              if (a < num_vecs) {
                sf_reg[a] = (lane_id < kBlockN && valid_lane) ? src4[a] : make_uint4(0u, 0u, 0u, 0u);
              }
            }
          }
          cur_v = v;
        }
        iring.advance();

        if constexpr (kFused64) {
          for (uint32_t st = k_start; st < k_end; ++st) {
            mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint32_t sf0 = 0u, sf1 = 0u;
            if (lane_id < kBlockN) {
              if (use_sf_reg) {
                uint4 vec = make_uint4(0u, 0u, 0u, 0u);
                switch (st >> 1) {
                  case 0u: vec = sf_reg[0]; break;
                  case 1u: vec = sf_reg[1]; break;
                  case 2u: vec = sf_reg[2]; break;
                  case 3u: vec = sf_reg[3]; break;
                  case 4u: vec = sf_reg[4]; break;
                  case 5u: vec = sf_reg[5]; break;
                  case 6u: vec = sf_reg[6]; break;
                  case 7u: vec = sf_reg[7]; break;
                  default: break;
                }
                if ((st & 1u) == 0u) {
                  sf0 = vec.x;
                  sf1 = vec.y;
                } else {
                  sf0 = vec.z;
                  sf1 = vec.w;
                }
              } else if (valid_lane) {
                sf0 = sf_src[2u * st];
                sf1 = sf_src[2u * st + 1u];
              }
            }
            uint8_t* sfb_base = smem.sfb(ring.stage);
            *reinterpret_cast<uint4*>(sfb_base + lane_id * 16u) = make_uint4(sf0, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sfb_base + kAtomBytes + lane_id * 16u) = make_uint4(sf1, 0u, 0u, 0u);
            fence_proxy_async_shared();
            __syncwarp();
            if (lane_id == 0u) {
              mbar_arrive(&smem.full[ring.stage]);
            }
            ring.advance();
          }
        } else {
          for (uint32_t st = k_start; st < k_end; ++st) {
            mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
            const uint32_t sf_word = (lane_id < kBlockN && valid_lane) ? sf_src[st] : 0u;
            *reinterpret_cast<uint4*>(smem.sfb(ring.stage) + lane_id * 16u) = make_uint4(sf_word, 0u, 0u, 0u);
            fence_proxy_async_shared();
            __syncwarp();
            if (lane_id == 0u) {
              mbar_arrive(&smem.full[ring.stage]);
            }
            ring.advance();
          }
        }
      }
    }

    // ---- Pre-gathered FC1 Scales (kPreGatherX) + FC2 Intermediate Scales ----
    if (elect_one_lane()) {
      if constexpr (kPreGatherX) {
        while (true) {
          mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
          const auto& inf = smem.info[iring.stage];
          if (inf.n_fc1 == 0u) break;
          const uint32_t v = inf.v;
          const uint32_t k_start = inf.k_start;
          const uint32_t k_end = inf.k_end;
          iring.advance();

          const uint8_t* sfb_v_base = p.x_sf_perm + size_t(v) * size_t(num_fc1_k128) * kAtomBytes;
          for (uint32_t st = k_start; st < k_end; ++st) {
            mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint64_t* bar = &smem.full[ring.stage];
            mbar_arrive_expect_tx(bar, kAtomBytes);
            bulk_load(smem.sfb(ring.stage), sfb_v_base + size_t(st) * kAtomBytes, kAtomBytes, bar);
            ring.advance();
          }
        }
      }

      uint32_t cur_v_fc2 = 0xFFFFFFFFu;
      while (true) {
        mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.n_fc2 == 0u) break;
        const uint32_t v = inf.v;
        const uint32_t k_start = inf.k_start;
        const uint32_t k_end = inf.k_end;
        iring.advance();

        if (v != cur_v_fc2) {
          fence_proxy_async_global();
          cur_v_fc2 = v;
        }

        for (uint32_t st = k_start; st < k_end; ++st) {
          mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1u);
          uint64_t* bar = &smem.full[ring.stage];
          mbar_arrive_expect_tx(bar, kAtomBytes);
          bulk_load(
              smem.sfb(ring.stage),
              p.act_sf + (size_t(v) * size_t(num_fc2_stages) + size_t(st)) * kAtomBytes,
              kAtomBytes,
              bar);
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_MMA) {
    // Converged waits across warp 1; single elected lane issues tcgen05.cp + tcgen05.mma + commit.
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    Ring<kAccStages> acc;

    TCGen05::MxInstrDesc idesc{};
    idesc.a_format = 5u;      // E2M1 (b4x16_p64 unpacked via 16U4_ALIGN16B)
    idesc.b_format = 0u;      // E4M3
    idesc.n_dim = kBlockN >> 3;
    idesc.scale_format = 1u;  // UE8M0
    idesc.m_dim = 128u >> 4;

    // ---- FC1 MMA ----
    while (true) {
      mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.n_fc1 == 0u) break;
      const uint32_t k_start = inf.k_start;
      const uint32_t k_end = inf.k_end;

      mbar_wait_parity(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
      TCGen05::fence_after_thread_sync();
      const uint32_t taddr_d = tmem_base + acc.stage * kAccCols;

      for (uint32_t st = k_start; st < k_end; ++st) {
        const uint32_t rel_st = st - k_start;
        mbar_wait_parity(&smem.full[ring.stage], ring.phase);
        if constexpr (kFused64) {
          // Merge 64-row gate & up halves from 2x1KiB TMA bulk-loaded SWIZZLE_32_4_4 atoms in-place!
          // Each lane strictly reads & overwrites its own lane_id * 16 row -> zero pre-store sync needed!
          const uint32_t half_off = (inf.tile & 1u) * 8u;
          uint8_t* sfa_base = smem.sfa(ring.stage);
          const uint8_t* g_ptr = sfa_base + lane_id * 16u + half_off;
          const uint8_t* u_ptr = g_ptr + 2u * kAtomBytes;
          const uint64_t g0 = *reinterpret_cast<const uint64_t*>(g_ptr);
          const uint64_t u0 = *reinterpret_cast<const uint64_t*>(u_ptr);
          const uint64_t g1 = *reinterpret_cast<const uint64_t*>(g_ptr + kAtomBytes);
          const uint64_t u1 = *reinterpret_cast<const uint64_t*>(u_ptr + kAtomBytes);
          *reinterpret_cast<ulonglong2*>(sfa_base + lane_id * 16u) = make_ulonglong2(g0, u0);
          *reinterpret_cast<ulonglong2*>(sfa_base + kAtomBytes + lane_id * 16u) = make_ulonglong2(g1, u1);
          fence_proxy_async_shared();
          __syncwarp();
        }
        TCGen05::fence_after_thread_sync();
        if (elect_one_lane()) {
          const uint32_t sf_col = tmem_base + kSfCol + ring.stage * 16u;
          const auto a0 = TCGen05::make_desc_kmajor_sw128(smem.a(ring.stage));
          const auto b0 = TCGen05::make_desc_kmajor_sw128(smem.b(ring.stage));

          if constexpr (kFused64) {
            // Double-width K=256 fused [gate_64; up_64]: 2 K-atoms into single 128xN accumulator!
            TCGen05::cp_32x128b_warpx4(sf_col + 0u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
            TCGen05::cp_32x128b_warpx4(
                sf_col + 4u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage) + kAtomBytes).bits);
            TCGen05::cp_32x128b_warpx4(sf_col + 8u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
            TCGen05::cp_32x128b_warpx4(
                sf_col + 12u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage) + kAtomBytes).bits);
#pragma unroll
            for (uint32_t box = 0u; box < 2u; ++box) {
#pragma unroll
              for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t id = idesc.with_sf_id(kk).bits;
                const uint32_t accum = (rel_st | box | kk) != 0u;
                TCGen05::mma_mxf8f6f4_ss(
                    taddr_d,
                    a0.advance_bytes(box * S::kABoxBytes + kk * 32u).bits,
                    b0.advance_bytes(box * S::kBBoxBytes + kk * 32u).bits,
                    id,
                    sf_col + box * 4u,
                    sf_col + 8u + box * 4u,
                    accum);
              }
            }
          } else {
            TCGen05::cp_32x128b_warpx4(sf_col + 0u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
            TCGen05::cp_32x128b_warpx4(
                sf_col + 4u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage) + kAtomBytes).bits);
            TCGen05::cp_32x128b_warpx4(sf_col + 8u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
              const auto b = b0.advance_bytes(kk * 32u);
              const uint32_t id = idesc.with_sf_id(kk).bits;
              const uint32_t accum = (rel_st | kk) != 0u;
              TCGen05::mma_mxf8f6f4_ss(
                  taddr_d, a0.advance_bytes(kk * 32u).bits, b.bits, id, sf_col + 0u, sf_col + 8u, accum);
              TCGen05::mma_mxf8f6f4_ss(
                  taddr_d + kBlockN,
                  a0.advance_bytes(S::kABoxBytes + kk * 32u).bits,
                  b.bits,
                  id,
                  sf_col + 4u,
                  sf_col + 8u,
                  accum);
            }
          }
          TCGen05::commit(&smem.empty[ring.stage]);
        }
        ring.advance();
      }

      if (lane_id == 0u) {
        mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (elect_one_lane()) {
        TCGen05::commit(&smem.tmem_full[acc.stage]);
      }
      acc.advance();
    }

    // ---- FC2 MMA: per stage, 1 K-atom (4x K=32) for 2 M-tiles (or 1 on odd H/128 / sk2 > 1) ----
    while (true) {
      mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.n_fc2 == 0u) break;
      const uint32_t mt0 = (sk2 > 1u) ? inf.tile : (2u * inf.tile);
      const bool has_m1 = (sk2 == 1u) && ((mt0 + 1u) < num_h_tiles);
      const uint32_t k_start = inf.k_start;
      const uint32_t k_end = inf.k_end;

      mbar_wait_parity(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
      TCGen05::fence_after_thread_sync();
      const uint32_t taddr_d = tmem_base + acc.stage * kAccCols;

      for (uint32_t st = k_start; st < k_end; ++st) {
        const uint32_t rel_st = st - k_start;
        mbar_wait_parity(&smem.full[ring.stage], ring.phase);
        TCGen05::fence_after_thread_sync();
        if (elect_one_lane()) {
          const uint32_t sf_col = tmem_base + kSfCol + ring.stage * 16u;
          TCGen05::cp_32x128b_warpx4(sf_col + 0u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
          if (has_m1) {
            TCGen05::cp_32x128b_warpx4(
                sf_col + 4u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage) + kAtomBytes).bits);
          }
          TCGen05::cp_32x128b_warpx4(sf_col + 8u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);

          const auto a0 = TCGen05::make_desc_kmajor_sw128(smem.a(ring.stage));
          const auto b0 = TCGen05::make_desc_kmajor_sw128(smem.b(ring.stage));

#pragma unroll
          for (uint32_t kk = 0; kk < 4u; ++kk) {
            const auto b = b0.advance_bytes(kk * 32u);
            const uint32_t id = idesc.with_sf_id(kk).bits;
            const uint32_t accum = (rel_st | kk) != 0u;
            TCGen05::mma_mxf8f6f4_ss(
                taddr_d, a0.advance_bytes(kk * 32u).bits, b.bits, id, sf_col + 0u, sf_col + 8u, accum);
            if (has_m1) {
              TCGen05::mma_mxf8f6f4_ss(
                  taddr_d + kBlockN,
                  a0.advance_bytes(S::kABoxBytes + kk * 32u).bits,
                  b.bits,
                  id,
                  sf_col + 4u,
                  sf_col + 8u,
                  accum);
            }
          }
          TCGen05::commit(&smem.empty[ring.stage]);
        }
        ring.advance();
      }

      if (lane_id == 0u) {
        mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (elect_one_lane()) {
        TCGen05::commit(&smem.tmem_full[acc.stage]);
      }
      acc.advance();
    }
  } else {
    // Epilogue warps 4..7: quadrant q = warp_id - 4 holds TMEM rows [32*q, 32*q + 32).
    // Each 32-lane warp owns ONE full 32-ch MXFP8 quantization block -> ZERO cross-warp amax barriers!
    const uint32_t q = warp_id - WARP_EPI_START;
    const bool has_lb = (p.has_linear_beta != 0u);
    uint32_t* const split1_done = p.counters + p.max_v + 2u;
    uint32_t* const split2_done = split1_done + p.split1_words;
    Ring<kAccStages> acc;
    Ring<kInfoDepth> iring;

    // ---- FC1 Epilogue ----
    while (true) {
      mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t v = inf.v;
      const uint32_t tile = inf.tile;
      const uint32_t row_base = inf.row_base;
      const uint32_t n_tok = inf.n_fc1;
      const uint32_t sk = inf.sk;
      if (n_tok == 0u) break;

      bar_sync(kBarEpiAll, 128u);
      if (q == 0u && lane_id == 0u) {
        mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();

      mbar_wait_parity(&smem.tmem_full[acc.stage], acc.phase);
      TCGen05::fence_after_thread_sync();
      const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);

      if constexpr (kFused64) {
        // Fused [gate_64; up_64]: warps 0,1 = gate[0..63], warps 2,3 = up[0..63].
        // Load ONLY kBlockN columns (HALF TMEM load, HALF registers!).
        float d[kBlockN];
        TCGen05::ld_32x32b<kBlockN>(taddr, d);
        TCGen05::wait_ld();
        TCGen05::fence_before_thread_sync();
        if (lane_id == 0u) {
          mbar_arrive(&smem.tmem_empty[acc.stage]);
        }

        const uint32_t blk = q & 1u;  // 0: ch 0..31 (warps 0,2); 1: ch 32..63 (warps 1,3)
        uint8_t* act_ptr =
            p.act + size_t(row_base) * size_t(I_local) + size_t(tile) * 64u + size_t(blk) * 32u + lane_id;

        if (sk1 == 1u) {
          // ZERO global partial traffic AND ALL 4 epilogue warps active in parallel!
          // Even tokens (0,2,...) handled by warps (0,1); odd tokens (1,3,...) handled by warps (2,3).
          // Separate q<2 / q>=2 branches keep EVERY d[...] index a compile-time constant (0 stack frame!).
          static_assert(S::kUpBufCols == kBlockN, "kFused64 requires kBlockN <= 16");
          uint32_t my_sf = 0u;

          if (q < 2u) {
            // Warps 0, 1 send gate[odd] to warps 2, 3.
#pragma unroll
            for (uint32_t n = 1u; n < kBlockN; n += 2u) {
              if (n < n_tok) {
                smem.up_buf[blk][n][lane_id] = d[n];
              }
            }
          } else {
            // Warps 2, 3 send up[even] to warps 0, 1.
#pragma unroll
            for (uint32_t n = 0u; n < kBlockN; n += 2u) {
              if (n < n_tok) {
                smem.up_buf[blk][n][lane_id] = d[n];
              }
            }
          }
          if (blk == 0u) {
            bar_sync(1u, 64u);
          } else {
            bar_sync(2u, 64u);
          }

          if (q < 2u) {
            // Warps 0, 1 process even tokens (0, 2, 4, ...); d[p4] and d[p4+2] are gate.
#pragma unroll
            for (uint32_t p4 = 0u; p4 < kBlockN; p4 += 4u) {
              if (p4 < n_tok) {
                const bool has_n1 = (p4 + 2u) < n_tok;
                const float y0 = eval_activation(
                    d[p4],
                    smem.up_buf[blk][p4][lane_id],
                    p.half_beta,
                    p.inv_beta,
                    p.linear_beta,
                    p.inv_linear_beta,
                    has_lb);
                const float amax0 = warp_reduce_max_abs_f32(y0);
                uint32_t sf0;
                float inv0;
                ue8m0_from_amax(amax0, sf0, inv0);
                if (lane_id == p4) my_sf = sf0;

                float s0 = y0 * inv0;
                float s1 = 0.0f;
                if (has_n1) {
                  const float y1 = eval_activation(
                      d[p4 + 2u],
                      smem.up_buf[blk][p4 + 2u][lane_id],
                      p.half_beta,
                      p.inv_beta,
                      p.linear_beta,
                      p.inv_linear_beta,
                      has_lb);
                  const float amax1 = warp_reduce_max_abs_f32(y1);
                  uint32_t sf1;
                  float inv1;
                  ue8m0_from_amax(amax1, sf1, inv1);
                  if (lane_id == p4 + 2u) my_sf = sf1;
                  s1 = y1 * inv1;
                }
                const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                act_ptr[size_t(p4) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                if (has_n1) {
                  act_ptr[size_t(p4 + 2u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                }
              }
            }
            if (lane_id < n_tok && (lane_id & 1u) == 0u) {
              const uint32_t kb = 2u * tile + blk;
              p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(kb >> 2)) * kAtomBytes + lane_id * 16u +
                       (kb & 3u)] = static_cast<uint8_t>(my_sf);
            }
            fence_proxy_async_global();
          } else if (n_tok > 1u) {
            // Warps 2, 3 process odd tokens (1, 3, 5, ...); d[p4+1] and d[p4+3] are up.
#pragma unroll
            for (uint32_t p4 = 0u; p4 < kBlockN; p4 += 4u) {
              if ((p4 + 1u) < n_tok) {
                const bool has_n1 = (p4 + 3u) < n_tok;
                const float y0 = eval_activation(
                    smem.up_buf[blk][p4 + 1u][lane_id],
                    d[p4 + 1u],
                    p.half_beta,
                    p.inv_beta,
                    p.linear_beta,
                    p.inv_linear_beta,
                    has_lb);
                const float amax0 = warp_reduce_max_abs_f32(y0);
                uint32_t sf0;
                float inv0;
                ue8m0_from_amax(amax0, sf0, inv0);
                if (lane_id == p4 + 1u) my_sf = sf0;

                float s0 = y0 * inv0;
                float s1 = 0.0f;
                if (has_n1) {
                  const float y1 = eval_activation(
                      smem.up_buf[blk][p4 + 3u][lane_id],
                      d[p4 + 3u],
                      p.half_beta,
                      p.inv_beta,
                      p.linear_beta,
                      p.inv_linear_beta,
                      has_lb);
                  const float amax1 = warp_reduce_max_abs_f32(y1);
                  uint32_t sf1;
                  float inv1;
                  ue8m0_from_amax(amax1, sf1, inv1);
                  if (lane_id == p4 + 3u) my_sf = sf1;
                  s1 = y1 * inv1;
                }
                const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                act_ptr[size_t(p4 + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                if (has_n1) {
                  act_ptr[size_t(p4 + 3u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                }
              }
            }
            if (lane_id < n_tok && (lane_id & 1u) == 1u) {
              const uint32_t kb = 2u * tile + blk;
              p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(kb >> 2)) * kAtomBytes + lane_id * 16u +
                       (kb & 3u)] = static_cast<uint8_t>(my_sf);
            }
            fence_proxy_async_global();
          }
          bar_sync(kBarEpiAll, 128u);
          if (q == 0u && elect_one_lane()) {
            red_async_release_add(p.counters + v, 1u);
          }
        } else {
          // Runtime 1-wave Split-K1 (sk1 > 1): all 4 warps write [gate_64; up_64] partials; last split reduces.
          const uint32_t vt = v * num_fc1_tiles + tile;
          const uint32_t ch_in_128 = q * 32u + lane_id;
          const size_t vt_base = size_t(vt) * size_t(kBlockN) * size_t(sk1) * 128ull;
          const size_t n_stride = size_t(sk1) * 128ull;
          const size_t sk_off = size_t(sk) * 128ull;
#pragma unroll
          for (uint32_t c = 0; c < kBlockN / 4u; ++c) {
            if (4u * c < n_tok) {
#pragma unroll
              for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t n = 4u * c + i;
                if (n < n_tok) {
                  st_cg_f32(p.fc1_partials + vt_base + size_t(n) * n_stride + sk_off + ch_in_128, d[4u * c + i]);
                }
              }
            }
          }
          fence_acq_rel_gpu();
          bar_sync(kBarEpiAll, 128u);
          if (q == 0u && lane_id == 0u) {
            const uint32_t old = atomic_add_acq_rel_gpu(split1_done + vt, 1u);
            smem.epi_is_last = (old + 1u == sk1) ? 1u : 0u;
          }
          bar_sync(kBarEpiAll, 128u);
          const uint32_t is_last = smem.epi_is_last;

          if (is_last != 0u) {
            if (q < 2u) {
              fence_acq_rel_gpu();
              const uint32_t ch_in_64 = q * 32u + lane_id;
              uint32_t my_sf = 0u;
              for (uint32_t p2 = 0u; p2 < n_tok; p2 += 2u) {
                const bool has_n1 = (p2 + 1u) < n_tok;
                float g0, u0;
                load_fc1_partial_sum64_cg(p.fc1_partials + vt_base + size_t(p2) * n_stride + ch_in_64, sk1, g0, u0);
                const float y0 = eval_activation(
                    g0, u0, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb);
                const float amax0 = warp_reduce_max_abs_f32(y0);
                uint32_t sf0;
                float inv0;
                ue8m0_from_amax(amax0, sf0, inv0);
                if (lane_id == p2) my_sf = sf0;

                float s0 = y0 * inv0;
                float s1 = 0.0f;
                if (has_n1) {
                  float g1, u1;
                  load_fc1_partial_sum64_cg(
                      p.fc1_partials + vt_base + size_t(p2 + 1u) * n_stride + ch_in_64, sk1, g1, u1);
                  const float y1 = eval_activation(
                      g1, u1, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb);
                  const float amax1 = warp_reduce_max_abs_f32(y1);
                  uint32_t sf1;
                  float inv1;
                  ue8m0_from_amax(amax1, sf1, inv1);
                  if (lane_id == p2 + 1u) my_sf = sf1;
                  s1 = y1 * inv1;
                }
                const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                act_ptr[size_t(p2) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                if (has_n1) {
                  act_ptr[size_t(p2 + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                }
              }
              if (lane_id < n_tok) {
                const uint32_t kb = 2u * tile + q;
                p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(kb >> 2)) * kAtomBytes + lane_id * 16u +
                         (kb & 3u)] = static_cast<uint8_t>(my_sf);
              }
              fence_proxy_async_global();
            }
            bar_sync(kBarEpiAll, 128u);
            if (q == 0u && elect_one_lane()) {
              red_async_release_add(p.counters + v, 1u);
            }
          }
        }
      } else {
        const uint32_t ch = tile * 128u + q * 32u + lane_id;
        uint8_t* act_ptr = p.act + size_t(row_base) * size_t(I_local) + ch;
        if constexpr (kBlockN <= 32u) {
          float d[2][kBlockN];
          TCGen05::ld_32x32b<2u * kBlockN>(taddr, d);
          TCGen05::wait_ld();
          TCGen05::fence_before_thread_sync();
          if (lane_id == 0u) {
            mbar_arrive(&smem.tmem_empty[acc.stage]);
          }

          uint32_t my_sf = 0u;
#pragma unroll
          for (uint32_t c = 0; c < kBlockN / 4u; ++c) {
            if (4u * c < n_tok) {
#pragma unroll
              for (uint32_t p2 = 0; p2 < 4u; p2 += 2u) {
                const uint32_t n = 4u * c + p2;
                if (n < n_tok) {
                  const bool has_n1 = (n + 1u) < n_tok;

                  const float y0 = eval_activation(
                      d[0][4u * c + p2],
                      d[1][4u * c + p2],
                      p.half_beta,
                      p.inv_beta,
                      p.linear_beta,
                      p.inv_linear_beta,
                      has_lb);
                  const float amax0 = warp_reduce_max_abs_f32(y0);
                  uint32_t sf0;
                  float inv0;
                  ue8m0_from_amax(amax0, sf0, inv0);
                  if (lane_id == n) {
                    my_sf = sf0;
                  }

                  float s0 = y0 * inv0;
                  float s1 = 0.0f;
                  if (has_n1) {
                    const float y1 = eval_activation(
                        d[0][4u * c + p2 + 1u],
                        d[1][4u * c + p2 + 1u],
                        p.half_beta,
                        p.inv_beta,
                        p.linear_beta,
                        p.inv_linear_beta,
                        has_lb);
                    const float amax1 = warp_reduce_max_abs_f32(y1);
                    uint32_t sf1;
                    float inv1;
                    ue8m0_from_amax(amax1, sf1, inv1);
                    if (lane_id == n + 1u) {
                      my_sf = sf1;
                    }
                    s1 = y1 * inv1;
                  }

                  const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                  act_ptr[size_t(n) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                  if (has_n1) {
                    act_ptr[size_t(n + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                  }
                }
              }
            }
          }
          if (lane_id < n_tok) {
            p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(tile)) * kAtomBytes + lane_id * 16u + q] =
                static_cast<uint8_t>(my_sf);
          }
        } else {
          // kBlockN in {64, 96, 112}: drain TMEM in 32-token quadrants (+ 16-token tail for 112, zero spills!)
          // and pack all quadrants into ONE 512B SWIZZLE_32_4_4 atom in act_sf.
          constexpr uint32_t kFullQuads = kBlockN / 32u;
          constexpr uint32_t kRem = kBlockN % 32u;
          uint8_t* const act_sf_atom = p.act_sf + (size_t(v) * size_t(num_fc2_stages) + size_t(tile)) * kAtomBytes;
          for (uint32_t quad = 0u; quad < kFullQuads; ++quad) {
            const uint32_t n_base = quad * 32u;
            if (n_base >= n_tok) break;
            float d0[32];
            float d1[32];
            TCGen05::ld_32x32b<32u>(taddr + n_base, d0);
            TCGen05::ld_32x32b<32u>(taddr + kBlockN + n_base, d1);
            TCGen05::wait_ld();
            if (n_base + 32u >= n_tok) {
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                mbar_arrive(&smem.tmem_empty[acc.stage]);
              }
            }

            uint32_t my_sf = 0u;
#pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
              if (n_base + 4u * c < n_tok) {
#pragma unroll
                for (uint32_t p2 = 0u; p2 < 4u; p2 += 2u) {
                  const uint32_t loc = 4u * c + p2;
                  const uint32_t n = n_base + loc;
                  if (n < n_tok) {
                    const bool has_n1 = (n + 1u) < n_tok;
                    const float y0 = eval_activation(
                        d0[loc],
                        d1[loc],
                        p.half_beta,
                        p.inv_beta,
                        p.linear_beta,
                        p.inv_linear_beta,
                        has_lb);
                    const float amax0 = warp_reduce_max_abs_f32(y0);
                    uint32_t sf0;
                    float inv0;
                    ue8m0_from_amax(amax0, sf0, inv0);
                    if (lane_id == loc) {
                      my_sf = sf0;
                    }

                    float s0 = y0 * inv0;
                    float s1 = 0.0f;
                    if (has_n1) {
                      const float y1 = eval_activation(
                          d0[loc + 1u],
                          d1[loc + 1u],
                          p.half_beta,
                          p.inv_beta,
                          p.linear_beta,
                          p.inv_linear_beta,
                          has_lb);
                      const float amax1 = warp_reduce_max_abs_f32(y1);
                      uint32_t sf1;
                      float inv1;
                      ue8m0_from_amax(amax1, sf1, inv1);
                      if (lane_id == loc + 1u) {
                        my_sf = sf1;
                      }
                      s1 = y1 * inv1;
                    }

                    const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                    act_ptr[size_t(n) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                    if (has_n1) {
                      act_ptr[size_t(n + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                    }
                  }
                }
              }
            }
            if (n_base + lane_id < n_tok) {
              act_sf_atom[lane_id * 16u + quad * 4u + q] = static_cast<uint8_t>(my_sf);
            }
          }
          if constexpr (kRem > 0u) {
            constexpr uint32_t n_base = kFullQuads * 32u;
            if (n_base < n_tok) {
              float d0[kRem];
              float d1[kRem];
              TCGen05::ld_32x32b<kRem>(taddr + n_base, d0);
              TCGen05::ld_32x32b<kRem>(taddr + kBlockN + n_base, d1);
              TCGen05::wait_ld();
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                mbar_arrive(&smem.tmem_empty[acc.stage]);
              }

              uint32_t my_sf = 0u;
#pragma unroll
              for (uint32_t c = 0u; c < kRem / 4u; ++c) {
                if (n_base + 4u * c < n_tok) {
#pragma unroll
                  for (uint32_t p2 = 0u; p2 < 4u; p2 += 2u) {
                    const uint32_t loc = 4u * c + p2;
                    const uint32_t n = n_base + loc;
                    if (n < n_tok) {
                      const bool has_n1 = (n + 1u) < n_tok;
                      const float y0 = eval_activation(
                          d0[loc],
                          d1[loc],
                          p.half_beta,
                          p.inv_beta,
                          p.linear_beta,
                          p.inv_linear_beta,
                          has_lb);
                      const float amax0 = warp_reduce_max_abs_f32(y0);
                      uint32_t sf0;
                      float inv0;
                      ue8m0_from_amax(amax0, sf0, inv0);
                      if (lane_id == loc) {
                        my_sf = sf0;
                      }

                      float s0 = y0 * inv0;
                      float s1 = 0.0f;
                      if (has_n1) {
                        const float y1 = eval_activation(
                            d0[loc + 1u],
                            d1[loc + 1u],
                            p.half_beta,
                            p.inv_beta,
                            p.linear_beta,
                            p.inv_linear_beta,
                            has_lb);
                        const float amax1 = warp_reduce_max_abs_f32(y1);
                        uint32_t sf1;
                        float inv1;
                        ue8m0_from_amax(amax1, sf1, inv1);
                        if (lane_id == loc + 1u) {
                          my_sf = sf1;
                        }
                        s1 = y1 * inv1;
                      }

                      const uint16_t q01 = cvt_f32x2_to_e4m3x2(s0, s1);
                      act_ptr[size_t(n) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
                      if (has_n1) {
                        act_ptr[size_t(n + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
                      }
                    }
                  }
                }
              }
              if (lane_id < kRem && (n_base + lane_id) < n_tok) {
                act_sf_atom[lane_id * 16u + kFullQuads * 4u + q] = static_cast<uint8_t>(my_sf);
              }
            }
          }
        }
        fence_proxy_async_global();
        bar_sync(kBarEpiAll, 128u);
        if (q == 0u && elect_one_lane()) {
          red_async_release_add(p.counters + v, 1u);
        }
      }
      acc.advance();
    }

    // ---- FC2 Epilogue: store BF16 results contiguously to out_slots[row_base + n, h] ----
    while (true) {
      mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t v = inf.v;
      const uint32_t tile = inf.tile;
      const uint32_t row_base = inf.row_base;
      const uint32_t n_tok = inf.n_fc2;
      const uint32_t s2 = inf.sk;
      bar_sync(kBarEpiAll, 128u);
      if (q == 0u && lane_id == 0u) {
        mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (n_tok == 0u) break;

      const uint32_t mt0 = (sk2 > 1u) ? tile : (2u * tile);
      const bool has_m1 = (sk2 == 1u) && ((mt0 + 1u) < num_h_tiles);

      mbar_wait_parity(&smem.tmem_full[acc.stage], acc.phase);
      TCGen05::fence_after_thread_sync();
      const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);

      const uint32_t ch_in_tile = q * 32u + lane_id;
      const uint32_t o0 = mt0 * 128u + ch_in_tile;
      __nv_bfloat16* out_base = p.out_slots + size_t(row_base) * size_t(H) + o0;

      if constexpr (kBlockN <= 32u) {
        float d[2][kBlockN];
        TCGen05::ld_32x32b<2u * kBlockN>(taddr, d);
        TCGen05::wait_ld();
        TCGen05::fence_before_thread_sync();
        if (lane_id == 0u) {
          mbar_arrive(&smem.tmem_empty[acc.stage]);
        }

        if (sk2 == 1u || !kEnableSplitK) {
#pragma unroll
          for (uint32_t c = 0; c < kBlockN / 4u; ++c) {
            if (4u * c < n_tok) {
#pragma unroll
              for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t n = 4u * c + i;
                if (n < n_tok) {
                  __nv_bfloat16* dst = out_base + size_t(n) * size_t(H);
                  dst[0] = __float2bfloat16_rn(d[0][4u * c + i]);
                  if (has_m1) {
                    dst[128] = __float2bfloat16_rn(d[1][4u * c + i]);
                  }
                }
              }
            }
          }
        } else {
          if constexpr (kEnableSplitK) {
            const uint32_t vh = v * num_h_tiles + mt0;
            const size_t vh_base = size_t(vh) * size_t(kBlockN) * size_t(sk2) * 128ull + ch_in_tile;
            const size_t n_stride = size_t(sk2) * 128ull;
            const size_t sk_off = size_t(s2) * 128ull;
#pragma unroll
            for (uint32_t c = 0; c < kBlockN / 4u; ++c) {
              if (4u * c < n_tok) {
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                  const uint32_t n = 4u * c + i;
                  if (n < n_tok) {
                    st_cg_f32(p.fc2_partials + vh_base + size_t(n) * n_stride + sk_off, d[0][4u * c + i]);
                  }
                }
              }
            }
            fence_acq_rel_gpu();
            bar_sync(kBarEpiAll, 128u);
            if (q == 0u && lane_id == 0u) {
              const uint32_t old = atomic_add_acq_rel_gpu(split2_done + vh, 1u);
              smem.epi_is_last = (old + 1u == sk2) ? 1u : 0u;
            }
            bar_sync(kBarEpiAll, 128u);
            const uint32_t is_last = smem.epi_is_last;

            if (is_last != 0u) {
              fence_acq_rel_gpu();
              for (uint32_t n = 0u; n < n_tok; ++n) {
                const float acc_f = load_fc2_partial_sum_cg(p.fc2_partials + vh_base + size_t(n) * n_stride, sk2);
                out_base[size_t(n) * size_t(H)] = __float2bfloat16_rn(acc_f);
              }
            }
          }
        }
      } else {
        // kBlockN in {64, 96, 112} (sk2 == 1): drain TMEM in 32-token quadrants (+ 16-token tail for 112, zero spills!).
        constexpr uint32_t kFullQuads = kBlockN / 32u;
        constexpr uint32_t kRem = kBlockN % 32u;
        for (uint32_t quad = 0u; quad < kFullQuads; ++quad) {
          const uint32_t n_base = quad * 32u;
          if (n_base >= n_tok) break;
          float d0[32];
          float d1[32];
          TCGen05::ld_32x32b<32u>(taddr + n_base, d0);
          if (has_m1) {
            TCGen05::ld_32x32b<32u>(taddr + kBlockN + n_base, d1);
          }
          TCGen05::wait_ld();
          if (n_base + 32u >= n_tok) {
            TCGen05::fence_before_thread_sync();
            if (lane_id == 0u) {
              mbar_arrive(&smem.tmem_empty[acc.stage]);
            }
          }
#pragma unroll
          for (uint32_t c = 0u; c < 8u; ++c) {
            if (n_base + 4u * c < n_tok) {
#pragma unroll
              for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t loc = 4u * c + i;
                const uint32_t n = n_base + loc;
                if (n < n_tok) {
                  __nv_bfloat16* dst = out_base + size_t(n) * size_t(H);
                  dst[0] = __float2bfloat16_rn(d0[loc]);
                  if (has_m1) {
                    dst[128] = __float2bfloat16_rn(d1[loc]);
                  }
                }
              }
            }
          }
        }
        if constexpr (kRem > 0u) {
          constexpr uint32_t n_base = kFullQuads * 32u;
          if (n_base < n_tok) {
            float d0[kRem];
            float d1[kRem];
            TCGen05::ld_32x32b<kRem>(taddr + n_base, d0);
            if (has_m1) {
              TCGen05::ld_32x32b<kRem>(taddr + kBlockN + n_base, d1);
            }
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            if (lane_id == 0u) {
              mbar_arrive(&smem.tmem_empty[acc.stage]);
            }
#pragma unroll
            for (uint32_t c = 0u; c < kRem / 4u; ++c) {
              if (n_base + 4u * c < n_tok) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                  const uint32_t loc = 4u * c + i;
                  const uint32_t n = n_base + loc;
                  if (n < n_tok) {
                    __nv_bfloat16* dst = out_base + size_t(n) * size_t(H);
                    dst[0] = __float2bfloat16_rn(d0[loc]);
                    if (has_m1) {
                      dst[128] = __float2bfloat16_rn(d1[loc]);
                    }
                  }
                }
              }
            }
          }
        }
      }
      acc.advance();
    }
  }

  __syncthreads();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
    if (lane_id == 0u) pdl_trigger_secondary();
  }
#else
  (void)tmap_w13;
  (void)tmap_w2;
  (void)tmap_x;
  (void)tmap_act;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Host Launch Helpers (100% CUDA Graph Safe)
// ---------------------------------------------------------------------------

inline CUtensorMap make_tma_2d(
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride1_bytes,
    uint32_t box0,
    uint32_t box1) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {stride1_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  CUtensorMap tmap{};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      dtype,
      2u,
      const_cast<void*>(base),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with CUresult=" << static_cast<int>(res);
  return tmap;
}

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_relaxed);
    if (v != 0u) return v;
    int sm_count = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
    v = static_cast<uint32_t>(sm_count);
    cache[dev_id].store(v, std::memory_order_relaxed);
    return v;
  }
  int sm_count = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm_count);
}

template <uint32_t kBlockN, bool kFused64>
inline void ensure_moe_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      moe_kernel<kBlockN, kFused64, kIsSitu>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kBlockN, bool kFused64>
inline void launch_decode_moe_impl(
    const void* x_fp8_ptr,
    const uint8_t* x_sf_ptr,
    const int32_t* topk_ids_ptr,
    const void* w13_q_ptr,
    const uint8_t* w13_sf_ptr,
    const void* w2_q_ptr,
    const uint8_t* w2_sf_ptr,
    __nv_bfloat16* out_slots_ptr,
    int32_t* out_token_map_ptr,
    uint8_t* ws_raw,
    uint64_t ws_bytes,
    uint32_t T,
    uint32_t K,
    uint32_t E_local,
    uint32_t H,
    uint32_t I_local,
    uint32_t expert_offset,
    double beta_d,
    double linear_beta_d,
    int dev_id,
    cudaStream_t stream) {
  const WorkspaceLayout layout = compute_workspace_layout(T, K, E_local, H, I_local, kBlockN, kFused64);
  const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws_raw);
  const uintptr_t ws_aligned_addr = (ws_addr + 255ull) & ~255ull;
  const uint64_t align_pad = static_cast<uint64_t>(ws_aligned_addr - ws_addr);
  TVM_FFI_ICHECK_GE(ws_bytes, align_pad + layout.total_bytes)
      << "workspace_u8 too small: got " << ws_bytes << " bytes, need " << (align_pad + layout.total_bytes);

  uint8_t* ws = reinterpret_cast<uint8_t*>(ws_aligned_addr);
  auto* counters = reinterpret_cast<uint32_t*>(ws + layout.counters_off);
  auto* vinfo = reinterpret_cast<VInfo*>(ws + layout.vinfo_off);
  auto* row_tokens = reinterpret_cast<int32_t*>(ws + layout.row_tokens_off);
  uint8_t* act_sf = ws + layout.act_sf_off;
  uint8_t* act = ws + layout.act_off;
  auto* fc1_partials = (layout.max_sk1_slots > 0u)
                           ? reinterpret_cast<float*>(ws + layout.fc1_partials_off)
                           : nullptr;
  auto* fc2_partials = (layout.max_sk2_slots > 0u)
                           ? reinterpret_cast<float*>(ws + layout.fc2_partials_off)
                           : nullptr;
  const bool use_part_route = (E_local <= kRouteFastMaxE) && (uint64_t(T) * uint64_t(K) > kRouteRegMaxSlots);
  auto* route_scratch = (E_local > kRouteFastMaxE || use_part_route)
                            ? reinterpret_cast<uint32_t*>(ws + layout.route_scratch_off)
                            : nullptr;
  uint8_t* x_perm = (kBlockN >= 64u) ? (ws + layout.x_perm_off) : nullptr;
  uint8_t* x_sf_perm = (kBlockN >= 64u) ? (ws + layout.x_sf_perm_off) : nullptr;

  // Stage 1: Routing kernel (PDL enabled; 16-CTA partitioned for large slots, 2-CTA fused for small/medium)
  RouteParams rp{};
  rp.topk_ids = topk_ids_ptr;
  rp.out_token_map = out_token_map_ptr;
  rp.counters = counters;
  rp.vinfo = vinfo;
  rp.row_tokens = row_tokens;
  rp.route_scratch = route_scratch;
  rp.num_tokens = T;
  rp.top_k = K;
  rp.num_local_experts = E_local;
  rp.expert_offset = expert_offset;
  rp.zero_words = layout.zero_words;

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t route_cfg{};
  route_cfg.gridDim = dim3(2u, 1u, 1u);
  route_cfg.blockDim = dim3(kRouteThreads, 1u, 1u);
  route_cfg.dynamicSmemBytes = 0;
  route_cfg.stream = stream;
  route_cfg.attrs = &pdl_attr;
  route_cfg.numAttrs = 1;

  if (use_part_route) {
    cudaLaunchConfig_t part_cfg = route_cfg;
    part_cfg.gridDim = dim3(kRoutePartCtas, 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&part_cfg, route_part_hist_kernel, rp));
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&route_cfg, route_part_scan_kernel<kBlockN>, rp));
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&part_cfg, route_part_scatter_kernel, rp));
  } else if (E_local <= kRouteFastMaxE) {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&route_cfg, route_kernel_fast<kBlockN>, rp));
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&route_cfg, route_kernel_large_e<kBlockN>, rp));
  }

  const uint32_t grid_sms = get_sm_count_cached(dev_id);

  // Stage 1.5 (kBlockN >= 64): compact contiguous x_perm + SWIZZLE_32_4_4 x_sf_perm for fast 2D TMA loads!
  if constexpr (kBlockN >= 64u) {
    GatherXParams gp{};
    gp.x_fp8 = static_cast<const uint8_t*>(x_fp8_ptr);
    gp.x_sf = x_sf_ptr;
    gp.vinfo = vinfo;
    gp.row_tokens = row_tokens;
    gp.counters = counters;
    gp.x_perm = x_perm;
    gp.x_sf_perm = x_sf_perm;
    gp.H = H;
    gp.zero_words = layout.zero_words;

    cudaLaunchConfig_t gather_cfg{};
    gather_cfg.gridDim = dim3(grid_sms * 4u, 1u, 1u);
    gather_cfg.blockDim = dim3(kNumThreads, 1u, 1u);
    gather_cfg.dynamicSmemBytes = 0;
    gather_cfg.stream = stream;
    gather_cfg.attrs = &pdl_attr;
    gather_cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&gather_cfg, gather_x_perm_kernel<kBlockN>, gp));
  }

  // Stage 2: Persistent tcgen05 MoE kernel (1 CTA per SM, PDL enabled)
  constexpr uint32_t kStages = compute_num_stages<kBlockN, kFused64>();
  constexpr uint32_t kSmemBytes = sizeof(Smem<kBlockN, kStages, kFused64>) + 1024u;
  static_assert(kSmemBytes <= kSmemBudget, "Dynamic SMEM exceeds Blackwell 227 KiB budget");

  ensure_moe_smem_configured<kBlockN, kFused64>(dev_id, kSmemBytes);

  const CUtensorMap tmap_w13 = make_tma_2d(
      w13_q_ptr,
      CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      uint64_t(H),
      uint64_t(E_local) * 2ull * uint64_t(I_local),
      uint64_t(H / 2u),
      128u,
      kFused64 ? 64u : 128u);
  const CUtensorMap tmap_w2 = make_tma_2d(
      w2_q_ptr,
      CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      uint64_t(I_local),
      uint64_t(E_local) * uint64_t(H),
      uint64_t(I_local / 2u),
      128u,
      128u);
  const CUtensorMap tmap_x = (kBlockN >= 64u)
                                 ? make_tma_2d(
                                       x_perm,
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                       uint64_t(H),
                                       uint64_t(T) * uint64_t(K) + uint64_t(kBlockN),
                                       uint64_t(H),
                                       128u,
                                       kBlockN)
                                 : make_tma_2d(
                                       x_fp8_ptr,
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                       uint64_t(H),
                                       uint64_t(T),
                                       uint64_t(H),
                                       128u,
                                       1u);
  const CUtensorMap tmap_act = make_tma_2d(
      act,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      uint64_t(I_local),
      uint64_t(T) * uint64_t(K) + uint64_t(kBlockN),
      uint64_t(I_local),
      128u,
      kBlockN);

  const float beta_f = static_cast<float>(beta_d);
  const float linear_beta_f = static_cast<float>(linear_beta_d);
  const bool has_lb = (linear_beta_f > 0.0f);

  MoeParams mp{};
  mp.w13_sf = w13_sf_ptr;
  mp.w2_sf = w2_sf_ptr;
  mp.x_sf = x_sf_ptr;
  mp.x_sf_perm = x_sf_perm;
  mp.vinfo = vinfo;
  mp.row_tokens = row_tokens;
  mp.act = act;
  mp.act_sf = act_sf;
  mp.fc1_partials = fc1_partials;
  mp.fc2_partials = fc2_partials;
  mp.out_slots = out_slots_ptr;
  mp.counters = counters;
  mp.H = H;
  mp.I_local = I_local;
  mp.max_v = layout.max_v;
  mp.split1_words = layout.split1_words;
  mp.max_w1 = layout.max_w1;
  mp.max_sk1_slots = layout.max_sk1_slots;
  mp.max_w2 = layout.max_w2;
  mp.max_sk2_slots = layout.max_sk2_slots;
  mp.zero_words = layout.zero_words;
  mp.half_beta = kIsSitu ? (0.5f * beta_f) : 0.0f;
  mp.inv_beta = kIsSitu ? (1.0f / beta_f) : 0.0f;
  mp.linear_beta = linear_beta_f;
  mp.inv_linear_beta = (kIsSitu && has_lb) ? (1.0f / linear_beta_f) : 0.0f;
  mp.has_linear_beta = has_lb ? 1u : 0u;

  cudaLaunchConfig_t moe_cfg{};
  moe_cfg.gridDim = dim3(grid_sms, 1u, 1u);
  moe_cfg.blockDim = dim3(kNumThreads, 1u, 1u);
  moe_cfg.dynamicSmemBytes = kSmemBytes;
  moe_cfg.stream = stream;
  moe_cfg.attrs = &pdl_attr;
  moe_cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &moe_cfg, moe_kernel<kBlockN, kFused64, kIsSitu>, tmap_w13, tmap_w2, tmap_x, tmap_act, mp));
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunMxfp4MoeDecode(
    tvm::ffi::TensorView x_fp8_u8,
    tvm::ffi::TensorView x_sf_lin_u8,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView w13_q_u8,
    tvm::ffi::TensorView w13_sf_u8,
    tvm::ffi::TensorView w2_q_u8,
    tvm::ffi::TensorView w2_sf_u8,
    tvm::ffi::TensorView out_slots,
    tvm::ffi::TensorView out_token_map,
    tvm::ffi::TensorView workspace_u8,
    int32_t expert_offset,
    int32_t num_global_experts,
    double beta,
    double linear_beta) {
  TVM_FFI_ICHECK_EQ(x_fp8_u8.device().device_type, kDLCUDA);
  const int dev_id = x_fp8_u8.device().device_id;

  TVM_FFI_ICHECK_EQ(x_fp8_u8.ndim(), 2);
  TVM_FFI_ICHECK_EQ(x_sf_lin_u8.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w13_q_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w13_sf_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2_q_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2_sf_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out_slots.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out_token_map.ndim(), 2);
  TVM_FFI_ICHECK_EQ(workspace_u8.ndim(), 1);

  TVM_FFI_ICHECK(is_u8(x_fp8_u8) && is_u8(x_sf_lin_u8));
  TVM_FFI_ICHECK(is_i32(topk_ids) && is_i32(out_token_map));
  TVM_FFI_ICHECK(is_u8(w13_q_u8) && is_u8(w13_sf_u8) && is_u8(w2_q_u8) && is_u8(w2_sf_u8));
  TVM_FFI_ICHECK(is_bf16(out_slots) && is_u8(workspace_u8));

  TVM_FFI_ICHECK(x_fp8_u8.IsContiguous() && x_sf_lin_u8.IsContiguous());
  TVM_FFI_ICHECK(topk_ids.IsContiguous() && out_token_map.IsContiguous());
  TVM_FFI_ICHECK(w13_q_u8.IsContiguous() && w13_sf_u8.IsContiguous());
  TVM_FFI_ICHECK(w2_q_u8.IsContiguous() && w2_sf_u8.IsContiguous());
  TVM_FFI_ICHECK(out_slots.IsContiguous() && workspace_u8.IsContiguous());

  const int64_t T64 = x_fp8_u8.size(0);
  const int64_t H64 = x_fp8_u8.size(1);
  const int64_t K64 = topk_ids.size(1);
  const int64_t E64 = w13_q_u8.size(0);
  const int64_t two_I64 = w13_q_u8.size(1);

  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(K64, 1);
  TVM_FFI_ICHECK_GE(E64, 1);
  TVM_FFI_ICHECK_GE(H64, 128);
  TVM_FFI_ICHECK_EQ(H64 % 128, 0);
  TVM_FFI_ICHECK_EQ(two_I64 % 256, 0);
  const int64_t I64 = two_I64 / 2;
  TVM_FFI_ICHECK_GE(I64, 128);
  TVM_FFI_ICHECK_GE(expert_offset, 0);
  TVM_FFI_ICHECK_GE(static_cast<int64_t>(num_global_experts), static_cast<int64_t>(expert_offset) + E64);
  constexpr int64_t kI32Max = 0x7FFFFFFFLL;
  const int64_t slots64 = T64 * K64;
  const uint64_t max_v_8 = static_cast<uint64_t>(std::min(slots64, E64) + (slots64 / 8));
  const uint64_t max_tiles = static_cast<uint64_t>(std::max(I64 / 64, H64 / 128));
  TVM_FFI_ICHECK_LE(slots64, kI32Max) << "T * K exceeds int32 range";
  TVM_FFI_ICHECK_LE(E64 * two_I64, kI32Max) << "E * 2 * I exceeds int32 TMA coordinate range";
  TVM_FFI_ICHECK_LE(E64 * H64, kI32Max) << "E * H exceeds int32 TMA coordinate range";
  TVM_FFI_ICHECK_LE(max_v_8 * max_tiles, uint64_t(0xFFFFFFFFu) / uint64_t(kSplitKMaxSk))
      << "virtual expert tiles exceed uint32 scheduler range";
  if constexpr (kIsSitu) {
    TVM_FFI_ICHECK(std::isfinite(beta) && beta > 0.0 && beta <= 3.4028234e38) << "SiTU requires finite FP32 beta > 0";
    TVM_FFI_ICHECK(std::isfinite(linear_beta) && linear_beta <= 3.4028234e38) << "SiTU requires finite linear_beta";
  }

  TVM_FFI_ICHECK_EQ(x_sf_lin_u8.size(0), T64);
  TVM_FFI_ICHECK_EQ(x_sf_lin_u8.size(1), H64 / 32);
  TVM_FFI_ICHECK_EQ(topk_ids.size(0), T64);
  TVM_FFI_ICHECK_EQ(w13_q_u8.size(2), H64 / 2);
  TVM_FFI_ICHECK_EQ(w13_sf_u8.size(0), E64);
  TVM_FFI_ICHECK_EQ(w13_sf_u8.size(1), two_I64);
  TVM_FFI_ICHECK_EQ(w13_sf_u8.size(2), H64 / 32);
  TVM_FFI_ICHECK_EQ(w2_q_u8.size(0), E64);
  TVM_FFI_ICHECK_EQ(w2_q_u8.size(1), H64);
  TVM_FFI_ICHECK_EQ(w2_q_u8.size(2), I64 / 2);
  TVM_FFI_ICHECK_EQ(w2_sf_u8.size(0), E64);
  TVM_FFI_ICHECK_EQ(w2_sf_u8.size(1), H64);
  TVM_FFI_ICHECK_EQ(w2_sf_u8.size(2), I64 / 32);
  TVM_FFI_ICHECK_EQ(out_slots.size(0), T64 * K64);
  TVM_FFI_ICHECK_EQ(out_slots.size(1), H64);
  TVM_FFI_ICHECK_EQ(out_token_map.size(0), T64);
  TVM_FFI_ICHECK_EQ(out_token_map.size(1), K64);

  if (T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(x_fp8_u8.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(x_sf_lin_u8.data_ptr()) & 3u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w13_q_u8.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w13_sf_u8.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w2_q_u8.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(w2_sf_u8.data_ptr()) & 15u, 0u);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t T = static_cast<uint32_t>(T64);
  const uint32_t K = static_cast<uint32_t>(K64);
  const uint32_t E_local = static_cast<uint32_t>(E64);
  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t I_local = static_cast<uint32_t>(I64);
  const uint32_t offset = static_cast<uint32_t>(expert_offset);

  // General dynamic kBlockN in {8, 16, 32, 64, 96, 112} + K=256 Fused [gate_64; up_64] selection (100% CUDA Graph safe):
  //   - Uses caller-supplied num_global_experts so all EP ranks (including rank 0) choose identically.
  //   - kBlockN in {8, 16} with H % 256 == 0: 64-ch fused [gate_64; up_64] K=256 double-width stages,
  //     in-place SWIZZLE_32_4_4 weight-SF merge, 4-warp parallel FC1 epilogue, plus 1-wave dynamic Split-K.
  //   - kBlockN in {32, 64, 96, 112} (medium/heavy/large-batch load): 128-ch dual [gate_128, up_128] K=128
  //     with 2-stage TMEM and pre-gathered contiguous x_perm/x_sf_perm for kBlockN >= 64 (prevents multi-chunk
  //     weight re-reads as tokens/expert grows to 32..112+).
  //   - Odd H/128 (H % 256 != 0): 128-ch dual K=128 path.
  const uint64_t total_slots64 = uint64_t(T) * uint64_t(K);
  const uint64_t e_global64 = static_cast<uint64_t>(num_global_experts);
  const bool use_n8 = (T <= 8u) || (total_slots64 <= e_global64 * 3ull);
  const bool use_n16 = !use_n8 && ((T <= 32u) || (total_slots64 <= e_global64 * 12ull));
  const bool use_n32 = !use_n8 && !use_n16 && ((T <= 64u) || (total_slots64 <= e_global64 * 24ull));
  const bool can_fused64 = ((H & 255u) == 0u);

  // For large loads (avg > 24 tok/expert), pick kBlockN in {64, 96, 112} by minimizing expected
  // weight-read + padded-column work via 2-point Poisson quadrature: E[ceil(N / bn)] * (160 + bn).
  uint32_t large_bn = 64u;
  if (!use_n8 && !use_n16 && !use_n32 && (T > 128u)) {
    const double avg = static_cast<double>(total_slots64) / static_cast<double>(e_global64);
    const double hi = avg + std::sqrt(avg);
    auto score_bn = [&](uint32_t bn) -> double {
      const double b = static_cast<double>(bn);
      return (std::ceil(avg / b) + std::ceil(hi / b)) * (160.0 + b);
    };
    const double s64 = score_bn(64u);
    const double s96 = score_bn(96u);
    const double s112 = score_bn(112u);
    if (s112 < s96 && s112 < s64) {
      large_bn = 112u;
    } else if (s96 < s64) {
      large_bn = 96u;
    }
  }

  auto dispatch = [&](auto bn_tag, auto fused_tag) {
    launch_decode_moe_impl<decltype(bn_tag)::value, decltype(fused_tag)::value>(
        x_fp8_u8.data_ptr(),
        static_cast<const uint8_t*>(x_sf_lin_u8.data_ptr()),
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        w13_q_u8.data_ptr(),
        static_cast<const uint8_t*>(w13_sf_u8.data_ptr()),
        w2_q_u8.data_ptr(),
        static_cast<const uint8_t*>(w2_sf_u8.data_ptr()),
        static_cast<__nv_bfloat16*>(out_slots.data_ptr()),
        static_cast<int32_t*>(out_token_map.data_ptr()),
        static_cast<uint8_t*>(workspace_u8.data_ptr()),
        static_cast<uint64_t>(workspace_u8.size(0)),
        T, K, E_local, H, I_local, offset, beta, linear_beta, dev_id, stream);
  };

  if (can_fused64 && use_n8) {
    dispatch(std::integral_constant<uint32_t, 8u>{}, std::true_type{});
  } else if (use_n8 || use_n16) {
    if (can_fused64) {
      dispatch(std::integral_constant<uint32_t, 16u>{}, std::true_type{});
    } else {
      dispatch(std::integral_constant<uint32_t, 16u>{}, std::false_type{});
    }
  } else if (use_n32) {
    dispatch(std::integral_constant<uint32_t, 32u>{}, std::false_type{});
  } else if (large_bn == 64u) {
    dispatch(std::integral_constant<uint32_t, 64u>{}, std::false_type{});
  } else if (large_bn == 96u) {
    dispatch(std::integral_constant<uint32_t, 96u>{}, std::false_type{});
  } else {
    dispatch(std::integral_constant<uint32_t, 112u>{}, std::false_type{});
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMxfp4MoeDecode);
