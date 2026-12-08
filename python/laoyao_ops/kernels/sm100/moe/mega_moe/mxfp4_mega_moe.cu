// Blackwell SM100/SM103 Fused EP NVLink + MXFP4xMXFP8 MegaMoE (`mxfp4_mega_moe`):
//   Covers BOTH Decode (T_local=1..256) AND Prefill (T_local=512..4096+) across EP in [1..8]!
//   - Small/Medium Decode (kBlockN <= 32): single-launch persistent 1-CTA/SM kernel fusing:
//       Phase 0: OCP MXFP8 quant + NVSwitch Multicast / P2P Dispatch + fast_sys_barrier #1
//       Phase 1: Local routing + pre-packed (dst_rank << 24 | dst_tok)
//       Phase 2: Persistent Swap-AB tcgen05 FC1 + FP32 SiTU/SiLU + online MXFP8 requant -> FC2
//                with 100% overlapped NVLink P2P FP32-v4 atomic combine + fast_sys_barrier #2
//       Phase 3: L2-hot FP32 -> BF16 (+ optional residual) output
//   - Large Batch & Prefill (kBlockN >= 64): high-occupancy 8-CTA/SM (6.15 TB/s) pre/post EP pipeline:
//       1. 8-CTA/SM OCP MXFP8 quant + NVSwitch Multicast / P2P Dispatch
//       2. EP Barrier #1 + 16-CTA parallel partitioned routing -> vinfo, row_tokens, out_token_map
//       3. 8-CTA/SM x_perm + SWIZZLE_32_4_4 x_sf_perm gather (PDL overlaps TMEM/mbar init)
//       4. Pure persistent Swap-AB tcgen05 FC1 + SiTU/SiLU/MXFP8 + FC2 -> contiguous BF16 out_slots
//       5. 8-CTA/SM zero-atomic __ballot_sync local gather-reduce -> local partial_bf16 (or P2P push)
//       6. EP Barrier #2 + GPU-resident monotonic generation advance (100% CUDA Graph safe)
//       7. 8-CTA/SM Blackwell NVSwitch SHARP `multimem.ld_reduce` (or P2P reduce) (+ residual) -> out
//
// Unified non-interleaved [gate; up] weight layout (100% shared with mxfp4_moe_decode & mxfp4_moe_prefill):
//   w13_q  : [E_local, 2 * I_local, H / 2]   uint8 packed E2M1FN
//   w13_sf : [E_local, 2 * I_local, H / 32]  uint8 UE8M0 in Blackwell SWIZZLE_32_4_4 (128x4 atoms)
//   w2_q   : [E_local, H, I_local / 2]       uint8 packed E2M1FN
//   w2_sf  : [E_local, H, I_local / 32]      uint8 UE8M0 in Blackwell SWIZZLE_32_4_4 (128x4 atoms)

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

constexpr uint32_t kMaxEpSize = 8;
constexpr uint32_t kAtomBytes = 512;
[[maybe_unused]] constexpr uint32_t kWeightBoxTx = 128 * 128 / 2;
[[maybe_unused]] constexpr uint32_t kWeightBoxTx64 = 64 * 128 / 2;
constexpr uint32_t kInfoDepth = 6;
constexpr uint32_t kNumThreads = 256;
constexpr uint32_t kRouteFastMaxE = 1024;
constexpr uint32_t kRoutePartCtas = 16;
constexpr uint32_t kRoutePartThresh = 8192;
constexpr uint32_t kSmemBudget = 227 * 1024;
constexpr uint32_t kMaxCachedDevices = 64;
[[maybe_unused]] constexpr uint32_t kMaxSfRegVecs = 8;
constexpr uint32_t kSplitKMaxSk = 6;
constexpr uint32_t kSplitKMaxW1 = 128;
constexpr uint32_t kSplitKMaxTasks1 = 256;
constexpr uint32_t kSplitKMaxW2 = 128;
constexpr uint32_t kSplitKMaxTasks2 = 256;

[[maybe_unused]] __host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

__host__ __device__ __forceinline__ uint64_t align_up_1024(uint64_t x) {
  return (x + 1023ull) & ~1023ull;
}

__host__ __device__ __forceinline__ uint32_t compute_max_v(
    uint32_t T_recv, uint32_t K, uint32_t E_local, uint32_t block_n) {
  const uint64_t slots = uint64_t(T_recv) * uint64_t(K);
  if (slots == 0) return 0u;
  const uint64_t nonempty = slots < uint64_t(E_local) ? slots : uint64_t(E_local);
  return static_cast<uint32_t>(nonempty + slots / uint64_t(block_n));
}

struct SymmLayout {
  uint64_t dispatch_x_off;
  uint64_t dispatch_sf_off;
  uint64_t dispatch_ids_off;
  uint64_t dispatch_w_off;
  uint64_t combine_buf_off;  // aliased: combine_acc[2, max_T, H] fp32 (bn<=32) OR recv_bf16[2, ep, max_T, H] bf16 (bn>=64)
  uint64_t recv_valid_off;   // [2, ep_size, max_T_local] uint8
  uint64_t signals_off;      // [16] uint64
  uint64_t total_bytes;
  uint32_t slot_tokens;      // ep_size * max_T_local
};

inline SymmLayout compute_symm_layout(uint32_t ep_size, uint32_t max_T_local, uint32_t H, uint32_t K) {
  SymmLayout s{};
  s.slot_tokens = ep_size * max_T_local;
  const uint64_t two_st = 2ull * uint64_t(s.slot_tokens);
  const uint64_t recv_bf16_bytes = two_st * uint64_t(H) * sizeof(__nv_bfloat16);
  const uint64_t comb_acc_bytes = 2ull * uint64_t(max_T_local) * uint64_t(H) * sizeof(float);
  const uint64_t comb_bytes = (recv_bf16_bytes > comb_acc_bytes) ? recv_bf16_bytes : comb_acc_bytes;
  uint64_t off = 0;
  s.dispatch_x_off = off;
  off = align_up_1024(off + two_st * uint64_t(H));
  s.dispatch_sf_off = off;
  off = align_up_1024(off + two_st * uint64_t(H / 32u));
  s.dispatch_ids_off = off;
  off = align_up_1024(off + two_st * uint64_t(K) * sizeof(int32_t));
  s.dispatch_w_off = off;
  off = align_up_1024(off + two_st * uint64_t(K) * sizeof(float));
  s.combine_buf_off = off;
  off = align_up_1024(off + comb_bytes);
  s.recv_valid_off = off;
  off = align_up_1024(off + two_st);
  s.signals_off = off;
  off = align_up_1024(off + 16ull * sizeof(uint64_t));
  s.total_bytes = off;
  return s;
}

struct alignas(8) VInfo {
  uint32_t expert_and_count;
  uint32_t row_base;

  [[maybe_unused]] __device__ __forceinline__ static VInfo pack(uint32_t e, uint32_t n, uint32_t rb, bool reused) {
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
  uint64_t row_tokens_off;     // [T_recv * K] int32 (row in dispatch_x)
  uint64_t row_dst_off;        // [T_recv * K] uint32 ((dst_rank << 24) | dst_tok, bn <= 32)
  uint64_t row_weight_off;     // [T_recv * K] float (bn <= 32)
  uint64_t out_token_map_off;  // [T_recv * K] int32 (bn >= 64)
  uint64_t act_sf_off;
  uint64_t act_off;
  uint64_t fc1_partials_off;
  uint64_t fc2_partials_off;
  uint64_t route_scratch_off;
  uint64_t x_perm_off;
  uint64_t x_sf_perm_off;
  uint64_t out_slots_off;      // [T_recv * K, H] bf16 (bn >= 64)
  uint64_t total_bytes;
  uint32_t max_v;
  uint32_t split1_words;
  uint32_t max_w1;
  uint32_t max_sk1_slots;
  uint32_t max_w2;
  uint32_t max_sk2_slots;
  uint32_t zero_words;
  uint32_t counter_words;
};

inline WorkspaceLayout compute_workspace_layout(
    uint32_t T_recv, uint32_t K, uint32_t E_local, uint32_t H, uint32_t I_local, uint32_t block_n, bool fused64) {
  WorkspaceLayout l{};
  l.max_v = compute_max_v(T_recv, K, E_local, block_n);
  const uint64_t max_v64 = l.max_v;
  const uint64_t slots = uint64_t(T_recv) * uint64_t(K);
  const uint64_t act_sf_atoms = I_local / 128u;
  const uint64_t fc1_tiles = fused64 ? (I_local / 64u) : (I_local / 128u);
  const uint64_t h_tiles = H / 128u;
  const uint64_t act_rows = slots + uint64_t(block_n);

  const bool enable_splitk = fused64 && (block_n <= 16u);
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

  l.row_dst_off = off;
  l.row_weight_off = off;
  l.out_token_map_off = off;
  if (block_n < 64u) {
    l.row_dst_off = off;
    off = align_up_256(off + (slots + 4ull) * sizeof(uint32_t));
    l.row_weight_off = off;
    off = align_up_256(off + (slots + 4ull) * sizeof(float));
  } else {
    l.out_token_map_off = off;
    off = align_up_256(off + (slots + 4ull) * sizeof(int32_t));
  }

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
  } else if (slots > kRoutePartThresh) {
    off = align_up_256(off + uint64_t(kRoutePartCtas) * uint64_t(E_local) * sizeof(uint32_t));
  }

  l.x_perm_off = off;
  l.x_sf_perm_off = off;
  l.out_slots_off = off;
  if (block_n >= 64u) {
    off = align_up_1024(off);
    l.x_perm_off = off;
    off = align_up_256(off + act_rows * uint64_t(H));
    l.x_sf_perm_off = off;
    off = align_up_256(off + max_v64 * h_tiles * kAtomBytes);
    l.out_slots_off = off;
    off = align_up_256(off + slots * uint64_t(H) * sizeof(__nv_bfloat16));
  }
  l.total_bytes = off;
  return l;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (NVLink sys-scope + TMA + tcgen05)
// ---------------------------------------------------------------------------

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
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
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

__device__ __forceinline__ void pdl_trigger_secondary() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void pdl_wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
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

__device__ __forceinline__ uint32_t load_acquire_u32(const uint32_t* addr) {
  uint32_t res;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(res) : "l"(addr) : "memory");
  return res;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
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

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* addr) {
  int32_t val;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ uint8_t ld_cg_u8(const uint8_t* addr) {
  uint32_t val;
  asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(val) : "l"(addr));
  return static_cast<uint8_t>(val);
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* addr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr));
  return v;
}

__device__ __forceinline__ float4 ld_cg_f4(const float* addr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(addr));
  return v;
}

__device__ __forceinline__ void st_sys_u8(uint64_t addr, uint8_t v, bool is_ep) {
  if (is_ep) {
    asm volatile("st.relaxed.sys.global.u8 [%0], %1;" ::"l"(addr), "r"(uint32_t(v)) : "memory");
  } else {
    *reinterpret_cast<uint8_t*>(addr) = v;
  }
}

__device__ __forceinline__ void st_sys_v4_u32(uint64_t addr, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, bool is_remote) {
  if (is_remote) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 ::"l"(addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                 : "memory");
  } else {
    *reinterpret_cast<uint4*>(addr) = make_uint4(w0, w1, w2, w3);
  }
}

__device__ __forceinline__ void red_sys_v4_f32(uint64_t addr, float x0, float x1, float x2, float x3, bool is_remote) {
  if (is_remote) {
    asm volatile("red.relaxed.sys.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 ::"l"(addr), "f"(x0), "f"(x1), "f"(x2), "f"(x3)
                 : "memory");
  } else {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 ::"l"(addr), "f"(x0), "f"(x1), "f"(x2), "f"(x3)
                 : "memory");
  }
}

__device__ __forceinline__ uint4 multimem_ld_reduce_v4_bf16x2(uint64_t mc_addr) {
  uint4 res;
  asm volatile(
      "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
      : "=r"(res.x), "=r"(res.y), "=r"(res.z), "=r"(res.w)
      : "l"(mc_addr)
      : "memory");
  return res;
}

__device__ __forceinline__ void st_sys_mc_or_p2p_v4(
    uint64_t mc_base,
    const uint64_t* peer_bases,
    uint64_t byte_off,
    uint32_t ep,
    uint4 v) {
  if (mc_base != 0ull) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 ::"l"(mc_base + byte_off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
  } else if (ep > 1u) {
    for (uint32_t p = 0u; p < ep; ++p) {
      asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                   ::"l"(peer_bases[p] + byte_off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else {
    *reinterpret_cast<uint4*>(peer_bases[0] + byte_off) = v;
  }
}

__device__ __forceinline__ void st_sys_mc_or_p2p_u32(
    uint64_t mc_base,
    const uint64_t* peer_bases,
    uint64_t byte_off,
    uint32_t ep,
    uint32_t v) {
  if (mc_base != 0ull) {
    asm volatile("multimem.st.relaxed.sys.global.b32 [%0], %1;"
                 ::"l"(mc_base + byte_off), "r"(v)
                 : "memory");
  } else if (ep > 1u) {
    for (uint32_t p = 0u; p < ep; ++p) {
      asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                   ::"l"(peer_bases[p] + byte_off), "r"(v)
                   : "memory");
    }
  } else {
    *reinterpret_cast<uint32_t*>(peer_bases[0] + byte_off) = v;
  }
}

// Local-only 148-CTA grid barrier (zero NVLink traffic).
__device__ __forceinline__ void local_grid_barrier(
    uint32_t* local_grid_cnt, uint32_t* local_phase_flag, uint32_t next_seq) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    fence_acq_rel_gpu();
    const uint32_t old = atomic_add_acq_rel_gpu(local_grid_cnt, 1u);
    if (old + 1u == gridDim.x) {
      *local_grid_cnt = 0u;
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(local_phase_flag), "r"(next_seq) : "memory");
    } else {
      uint32_t v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(local_phase_flag) : "memory");
      } while (v < next_seq);
    }
  }
  __syncthreads();
}

// Warp-level NVLink sys-scope EP rank signal + acquire spin-wait (lane < ep).
__device__ __forceinline__ void ep_sys_signal_wait(
    const uint64_t* peer_bases,
    uint64_t signals_off,
    uint32_t rank,
    uint32_t ep,
    uint32_t lane,
    uint64_t sys_sig_val) {
  if (lane < ep) {
    uint64_t* dst = reinterpret_cast<uint64_t*>(peer_bases[lane] + signals_off) + rank;
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(sys_sig_val) : "memory");
    uint64_t* my_sig = reinterpret_cast<uint64_t*>(peer_bases[rank] + signals_off) + lane;
    uint64_t v;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(my_sig) : "memory");
    } while (v < sys_sig_val);
  }
  __syncwarp();
}

// Persistent 148-CTA + EP-rank NVLink sys-scope barrier (ABA-free, 100% CUDA Graph safe).
__device__ __forceinline__ void fast_sys_barrier(
    uint32_t* local_grid_cnt,
    uint32_t* local_phase_flag,
    const uint64_t* peer_bases,
    uint64_t signals_off,
    uint32_t rank,
    uint32_t ep,
    uint32_t next_seq,
    uint64_t sys_sig_val) {
  if (ep <= 1u) {
    local_grid_barrier(local_grid_cnt, local_phase_flag, next_seq);
    return;
  }
  __syncthreads();
  if (threadIdx.x < 32u) {
    uint32_t is_last = 0u;
    if (threadIdx.x == 0u) {
      fence_acq_rel_sys();
      const uint32_t old = atomic_add_acq_rel_gpu(local_grid_cnt, 1u);
      if (old + 1u == gridDim.x) {
        *local_grid_cnt = 0u;
        is_last = 1u;
      }
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (is_last != 0u) {
      ep_sys_signal_wait(peer_bases, signals_off, rank, ep, threadIdx.x, sys_sig_val);
      if (threadIdx.x == 0u) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(local_phase_flag), "r"(next_seq) : "memory");
      }
    } else if (threadIdx.x == 0u) {
      uint32_t v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(local_phase_flag) : "memory");
      } while (v < next_seq);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void fma_bf16x8(
    uint4 raw, float w, float2& a01, float2& a23, float2& a45, float2& a67) {
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
  const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
  a01.x = fmaf(f01.x, w, a01.x);
  a01.y = fmaf(f01.y, w, a01.y);
  a23.x = fmaf(f23.x, w, a23.x);
  a23.y = fmaf(f23.y, w, a23.y);
  a45.x = fmaf(f45.x, w, a45.x);
  a45.y = fmaf(f45.y, w, a45.y);
  a67.x = fmaf(f67.x, w, a67.x);
  a67.y = fmaf(f67.y, w, a67.y);
}

__device__ __forceinline__ void add_bf16x8(
    uint4 raw, float2& a01, float2& a23, float2& a45, float2& a67) {
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
  const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
  a01.x += f01.x;
  a01.y += f01.y;
  a23.x += f23.x;
  a23.y += f23.y;
  a45.x += f45.x;
  a45.y += f45.y;
  a67.x += f67.x;
  a67.y += f67.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(float2 a01, float2 a23, float2 a45, float2 a67) {
  const __nv_bfloat162 b01 = __float22bfloat162_rn(a01);
  const __nv_bfloat162 b23 = __float22bfloat162_rn(a23);
  const __nv_bfloat162 b45 = __float22bfloat162_rn(a45);
  const __nv_bfloat162 b67 = __float22bfloat162_rn(a67);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&b01),
      *reinterpret_cast<const uint32_t*>(&b23),
      *reinterpret_cast<const uint32_t*>(&b45),
      *reinterpret_cast<const uint32_t*>(&b67));
}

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
      uint64_t start_address : 14;
      uint64_t : 2;
      uint64_t leading_byte_offset : 14;
      uint64_t : 2;
      uint64_t stride_byte_offset : 14;
      uint64_t version : 2;
      uint64_t : 13;
      uint64_t layout_type : 3;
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
      uint32_t : 4;
      uint32_t b_sf_id : 2;
      uint32_t : 1;
      uint32_t a_format : 3;
      uint32_t b_format : 3;
      uint32_t : 4;
      uint32_t n_dim : 6;
      uint32_t scale_format : 1;
      uint32_t m_dim : 5;
      uint32_t a_sf_id : 2;
      uint32_t : 1;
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
    if constexpr (kCols == 16) {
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
  if (isnan(ax)) ax = 0.0f;
  float res;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(res) : "f"(ax));
  return res;
}

__device__ __forceinline__ float safe_abs_f32(float x) {
  float ax = fabsf(x);
  return isnan(ax) ? 0.0f : ax;
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint32_t& sf_out, float& inv_scale) {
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

__device__ __forceinline__ uint4 select_sf_reg(const uint4 (&sf_reg)[kMaxSfRegVecs], uint32_t idx) {
  switch (idx) {
    case 0u: return sf_reg[0];
    case 1u: return sf_reg[1];
    case 2u: return sf_reg[2];
    case 3u: return sf_reg[3];
    case 4u: return sf_reg[4];
    case 5u: return sf_reg[5];
    case 6u: return sf_reg[6];
    case 7u: return sf_reg[7];
    default: return make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void emit_act_quant_pair(
    float g0,
    float u0,
    uint32_t sf_lane0,
    bool has_n1,
    float g1,
    float u1,
    uint32_t sf_lane1,
    float half_beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_lb,
    uint32_t lane_id,
    uint32_t& my_sf,
    uint8_t* dst0,
    uint8_t* dst1) {
  const float y0 = eval_activation(g0, u0, half_beta, inv_beta, linear_beta, inv_linear_beta, has_lb);
  uint32_t sf0;
  float inv0;
  ue8m0_from_amax(warp_reduce_max_abs_f32(y0), sf0, inv0);
  if (lane_id == sf_lane0) my_sf = sf0;

  float s1 = 0.0f;
  if (has_n1) {
    const float y1 = eval_activation(g1, u1, half_beta, inv_beta, linear_beta, inv_linear_beta, has_lb);
    uint32_t sf1;
    float inv1;
    ue8m0_from_amax(warp_reduce_max_abs_f32(y1), sf1, inv1);
    if (lane_id == sf_lane1) my_sf = sf1;
    s1 = y1 * inv1;
  }
  const uint16_t q01 = cvt_f32x2_to_e4m3x2(y0 * inv0, s1);
  *dst0 = static_cast<uint8_t>(q01 & 0xFFu);
  if (has_n1) *dst1 = static_cast<uint8_t>(q01 >> 8);
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Kernel Parameters & Shared Memory Layout
// ---------------------------------------------------------------------------

struct MegaMoeParams {
  // Local inputs / outputs
  const __nv_bfloat16* __restrict__ x_bf16;
  const void* __restrict__ topk_ids;
  const void* __restrict__ topk_weights;
  const void* __restrict__ is_padding;
  const __nv_bfloat16* __restrict__ residual;
  __nv_bfloat16* __restrict__ out;
  uint64_t x_row_stride;
  uint64_t res_row_stride;
  uint64_t out_row_stride;

  // Local MXFP4 expert weights (SWIZZLE_32_4_4 scales)
  const uint8_t* __restrict__ w13_sf;
  const uint8_t* __restrict__ w2_sf;

  // Symmetric memory addressing (static across CUDA Graph replays!)
  uint64_t peer_bases[kMaxEpSize];
  uint64_t mc_base;
  uint64_t dispatch_x_off;
  uint64_t dispatch_sf_off;
  uint64_t dispatch_ids_off;
  uint64_t dispatch_w_off;
  uint64_t combine_buf_off;
  uint64_t recv_valid_off;
  uint64_t signals_off;
  uint32_t slot_tokens;
  uint32_t max_T_local;
  uint32_t ep_rank;
  uint32_t ep_size;

  // Persistent local state (zero-initialized once at buffer creation)
  uint32_t* __restrict__ local_state;     // [0]=grid_cnt, [1]=phase_flag, [2]=gen

  // Local scratch workspace
  uint32_t* __restrict__ counters;
  VInfo* __restrict__ vinfo;
  int32_t* __restrict__ row_tokens;
  uint32_t* __restrict__ row_dst;         // (dst_rank << 24) | dst_tok (bn <= 32)
  float* __restrict__ row_weight;         // (bn <= 32)
  int32_t* __restrict__ out_token_map;    // [T_recv * K] (bn >= 64)
  uint8_t* __restrict__ act;
  uint8_t* __restrict__ act_sf;
  float* __restrict__ fc1_partials;
  float* __restrict__ fc2_partials;
  uint32_t* __restrict__ route_scratch;
  uint8_t* __restrict__ x_perm;
  uint8_t* __restrict__ x_sf_perm;
  __nv_bfloat16* __restrict__ out_slots;  // [T_recv * K, H] (bn >= 64)

  // Dimensions & flags
  uint32_t T_local;
  uint32_t K;
  uint32_t E_local;
  uint32_t expert_offset;
  uint32_t H;
  uint32_t I_local;
  uint32_t max_v;
  uint32_t split1_words;
  uint32_t max_w1;
  uint32_t max_sk1_slots;
  uint32_t max_w2;
  uint32_t max_sk2_slots;
  uint32_t zero_words;
  uint32_t flags;
  float routed_scaling_factor;
  float half_beta;
  float inv_beta;
  float linear_beta;
  float inv_linear_beta;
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
  static_assert(!kFused64 || kBlockN <= 16u, "kFused64 is only used for kBlockN <= 16");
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
    int32_t idx[kInfoIdxLen];
    uint32_t v;
    uint32_t tile;
    uint32_t e;
    uint32_t row_base;
    uint16_t k_start;
    uint16_t k_end;
    uint8_t sk;
    uint8_t w_reused;
    uint8_t n_fc1;
    uint8_t n_fc2;
  };

  uint8_t slots[kStages][kSlotBytes];
  alignas(16) Info info[kInfoDepth];
  alignas(16) float up_buf[2][kUpBufCols][32];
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

// ---------------------------------------------------------------------------
// Shared Inline Device Helpers (Phase 0 Dispatch & Phase 1 Routing)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

template <bool kZeroCombAcc>
__device__ __forceinline__ void exec_phase0_dispatch(
    const MegaMoeParams& p,
    uint32_t slot,
    uint32_t gwarp,
    uint32_t total_warps,
    uint32_t gtid,
    uint32_t gstride,
    uint32_t lane_id) {
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t T_local = p.T_local;
  const uint32_t K = p.K;
  const uint32_t H = p.H;
  const uint32_t my_disp_row_base = slot * p.slot_tokens + rank * T_local;
  const uint64_t mc_base = p.mc_base;

  const uint32_t num_k128 = H >> 7;
  const uint32_t total_q_warps = T_local * num_k128;
  const uint32_t sf_row_stride = H >> 5;

  for (uint32_t wi = gwarp; wi < total_q_warps; wi += total_warps) {
    const uint32_t t = wi / num_k128;
    const uint32_t kblk = wi - t * num_k128;
    const uint32_t col_base = (kblk << 7) + (lane_id << 2);

    const uint2 raw_bf16 = *reinterpret_cast<const uint2*>(p.x_bf16 + size_t(t) * p.x_row_stride + col_base);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf16.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf16.y));

    float amax = fmaxf(fmaxf(safe_abs_f32(f01.x), safe_abs_f32(f01.y)),
                       fmaxf(safe_abs_f32(f23.x), safe_abs_f32(f23.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    uint32_t sf_u32;
    float inv_s;
    ue8m0_from_amax(amax, sf_u32, inv_s);

    const uint16_t q01 = cvt_f32x2_to_e4m3x2(f01.x * inv_s, f01.y * inv_s);
    const uint16_t q23 = cvt_f32x2_to_e4m3x2(f23.x * inv_s, f23.y * inv_s);
    const uint32_t q4 = uint32_t(q01) | (uint32_t(q23) << 16);

    const uint32_t q_w1 = __shfl_down_sync(0xFFFFFFFFu, q4, 1);
    const uint32_t q_w2 = __shfl_down_sync(0xFFFFFFFFu, q4, 2);
    const uint32_t q_w3 = __shfl_down_sync(0xFFFFFFFFu, q4, 3);
    if ((lane_id & 3u) == 0u) {
      const uint64_t dst_off =
          p.dispatch_x_off + (uint64_t(my_disp_row_base + t) * uint64_t(H) + uint64_t(col_base));
      st_sys_mc_or_p2p_v4(mc_base, p.peer_bases, dst_off, ep, make_uint4(q4, q_w1, q_w2, q_w3));
    }

    const uint32_t sf0 = __shfl_sync(0xFFFFFFFFu, sf_u32, 0);
    const uint32_t sf1 = __shfl_sync(0xFFFFFFFFu, sf_u32, 8);
    const uint32_t sf2 = __shfl_sync(0xFFFFFFFFu, sf_u32, 16);
    const uint32_t sf3 = __shfl_sync(0xFFFFFFFFu, sf_u32, 24);
    if (lane_id == 0u) {
      const uint32_t sf_packed =
          (sf0 & 0xFFu) | ((sf1 & 0xFFu) << 8) | ((sf2 & 0xFFu) << 16) | ((sf3 & 0xFFu) << 24);
      const uint64_t sf_off =
          p.dispatch_sf_off + uint64_t(my_disp_row_base + t) * uint64_t(sf_row_stride) + uint64_t(kblk) * 4ull;
      st_sys_mc_or_p2p_u32(mc_base, p.peer_bases, sf_off, ep, sf_packed);
    }
  }

  const bool ids_i64 = (p.flags & 1u) != 0u;
  const bool w_bf16 = (p.flags & 2u) != 0u;
  const bool has_pad = (p.flags & 4u) != 0u;
  const bool pad_i32 = (p.flags & 8u) != 0u;
  const uint32_t total_tk = T_local * K;
  auto read_is_pad = [&](uint32_t t) -> bool {
    if (!has_pad) return false;
    return pad_i32 ? (reinterpret_cast<const int32_t*>(p.is_padding)[t] != 0)
                   : (reinterpret_cast<const uint8_t*>(p.is_padding)[t] != 0u);
  };
  auto read_id = [&](uint32_t s) -> int32_t {
    return ids_i64 ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(p.topk_ids)[s])
                   : reinterpret_cast<const int32_t*>(p.topk_ids)[s];
  };
  auto read_w = [&](uint32_t s) -> float {
    const float wr = w_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.topk_weights)[s])
                            : reinterpret_cast<const float*>(p.topk_weights)[s];
    return wr * p.routed_scaling_factor;
  };

  if ((K & 3u) == 0u) {
    const uint32_t total_tk4 = total_tk >> 2;
    for (uint32_t q4 = gtid; q4 < total_tk4; q4 += gstride) {
      const uint32_t s0 = q4 << 2;
      uint4 iv = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
      uint4 wv = make_uint4(0u, 0u, 0u, 0u);
      if (!read_is_pad(s0 / K)) {
        iv = make_uint4(
            static_cast<uint32_t>(read_id(s0 + 0u)), static_cast<uint32_t>(read_id(s0 + 1u)),
            static_cast<uint32_t>(read_id(s0 + 2u)), static_cast<uint32_t>(read_id(s0 + 3u)));
        wv = make_uint4(
            __float_as_uint(read_w(s0 + 0u)), __float_as_uint(read_w(s0 + 1u)),
            __float_as_uint(read_w(s0 + 2u)), __float_as_uint(read_w(s0 + 3u)));
      }
      const uint64_t idx_off = p.dispatch_ids_off + (uint64_t(my_disp_row_base) * uint64_t(K) + uint64_t(s0)) * 4ull;
      const uint64_t w_off = p.dispatch_w_off + (uint64_t(my_disp_row_base) * uint64_t(K) + uint64_t(s0)) * 4ull;
      st_sys_mc_or_p2p_v4(mc_base, p.peer_bases, idx_off, ep, iv);
      st_sys_mc_or_p2p_v4(mc_base, p.peer_bases, w_off, ep, wv);
    }
  } else {
    for (uint32_t s = gtid; s < total_tk; s += gstride) {
      const bool pad = read_is_pad(s / K);
      const int32_t id_val = pad ? -1 : read_id(s);
      const float w_val = pad ? 0.0f : read_w(s);
      const uint64_t idx_off = p.dispatch_ids_off + (uint64_t(my_disp_row_base) * uint64_t(K) + uint64_t(s)) * 4ull;
      const uint64_t w_off = p.dispatch_w_off + (uint64_t(my_disp_row_base) * uint64_t(K) + uint64_t(s)) * 4ull;
      st_sys_mc_or_p2p_u32(mc_base, p.peer_bases, idx_off, ep, static_cast<uint32_t>(id_val));
      st_sys_mc_or_p2p_u32(mc_base, p.peer_bases, w_off, ep, __float_as_uint(w_val));
    }
  }

  const uint32_t n_zero_v4 = p.zero_words >> 2;
  uint4* c4 = reinterpret_cast<uint4*>(p.counters);
  for (uint32_t i = gtid; i < n_zero_v4; i += gstride) {
    c4[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  for (uint32_t i = (n_zero_v4 << 2) + gtid; i < p.zero_words; i += gstride) {
    p.counters[i] = 0u;
  }
  if constexpr (kZeroCombAcc) {
    const uint64_t comb_slot_off =
        p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
    uint4* comb4 = reinterpret_cast<uint4*>(p.peer_bases[rank] + comb_slot_off);
    const uint32_t total_comb_v4 = (T_local * H) >> 2;
    for (uint32_t i = gtid; i < total_comb_v4; i += gstride) {
      comb4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

__device__ __forceinline__ void block_exclusive_scan_rv(
    uint32_t cnt,
    uint32_t nv,
    uint32_t* s_wscan,
    uint32_t warp_id,
    uint32_t lane_id,
    uint32_t& running_r,
    uint32_t& running_v,
    uint32_t& r0_out,
    uint32_t& v0_out) {
  uint32_t w_r = cnt;
  uint32_t w_v = nv;
#pragma unroll
  for (uint32_t off = 1u; off < 32u; off <<= 1) {
    const uint32_t ur = __shfl_up_sync(0xFFFFFFFFu, w_r, off);
    const uint32_t uv = __shfl_up_sync(0xFFFFFFFFu, w_v, off);
    if (lane_id >= off) {
      w_r += ur;
      w_v += uv;
    }
  }
  if (lane_id == 31u) {
    s_wscan[warp_id] = w_r;
    s_wscan[8u + warp_id] = w_v;
  }
  __syncthreads();
  if (warp_id == 0u) {
    uint32_t pr = (lane_id < 8u) ? s_wscan[lane_id] : 0u;
    uint32_t pv = (lane_id < 8u) ? s_wscan[8u + lane_id] : 0u;
#pragma unroll
    for (uint32_t off = 1u; off < 8u; off <<= 1) {
      const uint32_t ur = __shfl_up_sync(0xFFFFFFFFu, pr, off);
      const uint32_t uv = __shfl_up_sync(0xFFFFFFFFu, pv, off);
      if (lane_id >= off) {
        pr += ur;
        pv += uv;
      }
    }
    if (lane_id < 8u) {
      s_wscan[lane_id] = pr;
      s_wscan[8u + lane_id] = pv;
    }
  }
  __syncthreads();
  const uint32_t br = (warp_id == 0u) ? 0u : s_wscan[warp_id - 1u];
  const uint32_t bv = (warp_id == 0u) ? 0u : s_wscan[8u + warp_id - 1u];
  r0_out = running_r + br + w_r - cnt;
  v0_out = running_v + bv + w_v - nv;
  running_r += s_wscan[7];
  running_v += s_wscan[15];
  __syncthreads();
}

template <uint32_t kBlockN, bool kUseOutSlots>
__device__ __forceinline__ void exec_phase1_routing(
    const MegaMoeParams& p,
    uint32_t* s_buf,
    uint32_t slot_row_base,
    uint32_t tid,
    uint32_t warp_id,
    uint32_t lane_id,
    bool use_part_route,
    uint32_t& bar_seq) {
  const uint32_t T_local = p.T_local;
  const uint32_t T_recv = p.ep_size * T_local;
  const uint32_t K = p.K;
  const uint32_t E_local = p.E_local;
  const uint64_t my_symm_base = p.peer_bases[p.ep_rank];
  const int32_t* disp_ids =
      reinterpret_cast<const int32_t*>(my_symm_base + p.dispatch_ids_off) + size_t(slot_row_base) * K;
  const float* disp_w =
      reinterpret_cast<const float*>(my_symm_base + p.dispatch_w_off) + size_t(slot_row_base) * K;
  const uint32_t total_slots = T_recv * K;
  const int32_t offset_i32 = static_cast<int32_t>(p.expert_offset);
  const bool k_pow2 = ((K & (K - 1u)) == 0u);
  const uint32_t k_shift = k_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(K)) - 1) : 0u;

  auto scatter_range = [&](uint32_t s_beg, uint32_t s_end, uint32_t* off_arr) {
    for (uint32_t s = s_beg + tid; s < s_end; s += kNumThreads) {
      const int32_t raw_id = ld_cg_i32(disp_ids + s);
      int32_t mapped = -1;
      if (raw_id >= offset_i32) {
        const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
        if (le < E_local) {
          const uint32_t row = atomicAdd(&off_arr[le], 1u);
          mapped = static_cast<int32_t>(row);
          const uint32_t flat_tok = k_pow2 ? (s >> k_shift) : (s / K);
          p.row_tokens[row] = static_cast<int32_t>(slot_row_base + flat_tok);
          if constexpr (!kUseOutSlots) {
            const uint32_t dst_rank = flat_tok / T_local;
            const uint32_t dst_tok = flat_tok - dst_rank * T_local;
            p.row_dst[row] = (dst_rank << 24) | dst_tok;
            p.row_weight[row] = ld_cg_f32(disp_w + s);
          }
        }
      }
      if constexpr (kUseOutSlots) {
        p.out_token_map[s] = mapped;
      }
    }
  };

  if (use_part_route) {
    const uint32_t per_p = div_ceil_u32(total_slots, kRoutePartCtas);
    const uint32_t s_beg = blockIdx.x * per_p;
    const uint32_t s_end = (s_beg + per_p < total_slots) ? (s_beg + per_p) : total_slots;
    if (blockIdx.x < kRoutePartCtas) {
      for (uint32_t e = tid; e < E_local; e += kNumThreads) s_buf[e] = 0u;
      __syncthreads();
      for (uint32_t s = s_beg + tid; s < s_end; s += kNumThreads) {
        const int32_t raw_id = ld_cg_i32(disp_ids + s);
        if (raw_id >= offset_i32) {
          const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
          if (le < E_local) atomicAdd(&s_buf[le], 1u);
        }
      }
      __syncthreads();
      for (uint32_t e = tid; e < E_local; e += kNumThreads) {
        p.route_scratch[size_t(blockIdx.x) * E_local + e] = s_buf[e];
      }
    }
    ++bar_seq;
    local_grid_barrier(p.local_state + 0, p.local_state + 1, bar_seq);

    if (blockIdx.x == 0u) {
      uint32_t running_v = 0u, running_r = 0u;
      for (uint32_t e_base = 0u; e_base < E_local; e_base += kNumThreads) {
        const uint32_t e = e_base + tid;
        uint32_t p_off[kRoutePartCtas];
        uint32_t cnt = 0u;
        if (e < E_local) {
#pragma unroll
          for (uint32_t pp = 0u; pp < kRoutePartCtas; ++pp) {
            p_off[pp] = cnt;
            cnt += p.route_scratch[size_t(pp) * E_local + e];
          }
        }
        const uint32_t nv = (cnt > 0u) ? div_ceil_u32(cnt, kBlockN) : 0u;
        uint32_t r0, v0;
        block_exclusive_scan_rv(cnt, nv, s_buf, warp_id, lane_id, running_r, running_v, r0, v0);
        if (e < E_local) {
#pragma unroll
          for (uint32_t pp = 0u; pp < kRoutePartCtas; ++pp) {
            p.route_scratch[size_t(pp) * E_local + e] = r0 + p_off[pp];
          }
          const bool reused = (nv > 1u);
          for (uint32_t c = 0u; c < nv; ++c) {
            const uint32_t rem = cnt - c * kBlockN;
            p.vinfo[v0 + c] = VInfo::pack(e, rem < kBlockN ? rem : kBlockN, r0 + c * kBlockN, reused);
          }
        }
      }
      if (tid == 0u) {
        p.counters[p.zero_words] = running_v;
        p.counters[p.zero_words + 1u] = running_r;
      }
    }
    ++bar_seq;
    local_grid_barrier(p.local_state + 0, p.local_state + 1, bar_seq);

    if (blockIdx.x < kRoutePartCtas) {
      for (uint32_t e = tid; e < E_local; e += kNumThreads) {
        s_buf[e] = p.route_scratch[size_t(blockIdx.x) * E_local + e];
      }
      __syncthreads();
      scatter_range(s_beg, s_end, s_buf);
      __syncthreads();
    }
  } else if (blockIdx.x == 0u) {
    if (E_local <= kRouteFastMaxE) {
      uint32_t* s_cnt = s_buf;
      uint32_t* s_off = s_cnt + kRouteFastMaxE;
      uint32_t* s_wscan = s_off + kRouteFastMaxE;
      for (uint32_t e = tid; e < E_local; e += kNumThreads) s_cnt[e] = 0u;
      __syncthreads();
      for (uint32_t s = tid; s < total_slots; s += kNumThreads) {
        const int32_t raw_id = ld_cg_i32(disp_ids + s);
        if (raw_id >= offset_i32) {
          const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
          if (le < E_local) atomicAdd(&s_cnt[le], 1u);
        }
      }
      __syncthreads();
      uint32_t running_v = 0u, running_r = 0u;
      for (uint32_t e_base = 0u; e_base < E_local; e_base += kNumThreads) {
        const uint32_t e = e_base + tid;
        const uint32_t cnt = (e < E_local) ? s_cnt[e] : 0u;
        const uint32_t nv = (cnt > 0u) ? div_ceil_u32(cnt, kBlockN) : 0u;
        uint32_t r0, v0;
        block_exclusive_scan_rv(cnt, nv, s_wscan, warp_id, lane_id, running_r, running_v, r0, v0);
        if (e < E_local) {
          s_off[e] = r0;
          const bool reused = (nv > 1u);
          for (uint32_t c = 0u; c < nv; ++c) {
            const uint32_t rem = cnt - c * kBlockN;
            p.vinfo[v0 + c] = VInfo::pack(e, rem < kBlockN ? rem : kBlockN, r0 + c * kBlockN, reused);
          }
        }
      }
      if (tid == 0u) {
        p.counters[p.zero_words] = running_v;
        p.counters[p.zero_words + 1u] = running_r;
      }
      scatter_range(0u, total_slots, s_off);
    } else {
      uint32_t* g_cnt = p.route_scratch;
      uint32_t* g_off = p.route_scratch + E_local;
      for (uint32_t e = tid; e < E_local; e += kNumThreads) g_cnt[e] = 0u;
      __syncthreads();
      for (uint32_t s = tid; s < total_slots; s += kNumThreads) {
        const int32_t raw_id = ld_cg_i32(disp_ids + s);
        if (raw_id >= offset_i32) {
          const uint32_t le = static_cast<uint32_t>(raw_id - offset_i32);
          if (le < E_local) atomicAdd(&g_cnt[le], 1u);
        }
      }
      __syncthreads();
      if (tid == 0u) {
        uint32_t v0 = 0u, r0 = 0u;
        for (uint32_t e = 0u; e < E_local; ++e) {
          const uint32_t cnt = g_cnt[e];
          g_off[e] = r0;
          if (cnt > 0u) {
            const uint32_t nv = div_ceil_u32(cnt, kBlockN);
            const bool reused = (nv > 1u);
            for (uint32_t c = 0u; c < nv; ++c) {
              const uint32_t rem = cnt - c * kBlockN;
              p.vinfo[v0 + c] = VInfo::pack(e, rem < kBlockN ? rem : kBlockN, r0 + c * kBlockN, reused);
            }
            v0 += nv;
            r0 += cnt;
          }
        }
        p.counters[p.zero_words] = v0;
        p.counters[p.zero_words + 1u] = r0;
      }
      __syncthreads();
      scatter_range(0u, total_slots, g_off);
    }
    __syncthreads();
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// High-Occupancy 0-SMEM Prefill / Large-Batch EP Kernels (kBlockN >= 64, 8 CTAs/SM = 6.15 TB/s!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kNumThreads, 4) mega_prefill_dispatch_kernel(
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  const uint32_t tid = threadIdx.x;
  const uint32_t gwarp = (blockIdx.x * kNumThreads + tid) >> 5;
  const uint32_t total_warps = (gridDim.x * kNumThreads) >> 5;
  const uint32_t gtid = blockIdx.x * kNumThreads + tid;
  const uint32_t gstride = gridDim.x * kNumThreads;
  const uint32_t slot = (p.local_state[2] + 1u) & 1u;
  exec_phase0_dispatch<false>(p, slot, gwarp, total_warps, gtid, gstride, get_lane_id());
#else
  (void)p;
  __trap();
#endif
}

template <uint32_t kBlockN>
__global__ void __launch_bounds__(kNumThreads, 1) mega_prefill_bar1_route_kernel(
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  __shared__ uint32_t s_buf[2u * kRouteFastMaxE + 32u];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = get_lane_id();
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t gen = p.local_state[2] + 1u;
  const uint32_t slot = gen & 1u;
  uint32_t bar_seq = p.local_state[1];

  // EP Barrier #1 (previous dispatch kernel already completed -> all sys stores flushed!)
  if (ep > 1u) {
    ++bar_seq;
    if (blockIdx.x == 0u) {
      if (tid < 32u) {
        if (tid == 0u) fence_acq_rel_sys();
        __syncwarp();
        ep_sys_signal_wait(p.peer_bases, p.signals_off, rank, ep, tid, uint64_t(gen) * 2ull - 1ull);
        if (tid == 0u && gridDim.x > 1u) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p.local_state + 1), "r"(bar_seq) : "memory");
        }
      }
    } else if (tid == 0u) {
      uint32_t v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.local_state + 1) : "memory");
      } while (v < bar_seq);
    }
    __syncthreads();
  }

  exec_phase1_routing<kBlockN, true>(p, s_buf, slot * p.slot_tokens, tid, warp_id, lane_id, gridDim.x > 1u, bar_seq);
#else
  (void)p;
  __trap();
#endif
}

template <uint32_t kBlockN>
__global__ void __launch_bounds__(kNumThreads, 4) mega_prefill_gather_x_kernel(
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  pdl_trigger_secondary();
  const uint32_t num_v = p.counters[p.zero_words];
  const uint32_t total_rows = p.counters[p.zero_words + 1u];
  if (total_rows == 0u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane_id = get_lane_id();
  const uint32_t gwarp = (blockIdx.x * kNumThreads + tid) >> 5;
  const uint32_t total_warps = (gridDim.x * kNumThreads) >> 5;
  const uint32_t H = p.H;
  const uint64_t my_symm_base = p.peer_bases[p.ep_rank];
  const uint8_t* disp_x_base = reinterpret_cast<const uint8_t*>(my_symm_base + p.dispatch_x_off);
  const uint8_t* disp_sf_base = reinterpret_cast<const uint8_t*>(my_symm_base + p.dispatch_sf_off);

  const uint32_t vec_cols = H >> 4;
  for (uint32_t row = gwarp; row < total_rows; row += total_warps) {
    const uint32_t tok = static_cast<uint32_t>(p.row_tokens[row]);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(disp_x_base + size_t(tok) * H);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(p.x_perm + size_t(row) * H);
#pragma unroll 4
    for (uint32_t c = lane_id; c < vec_cols; c += 32u) {
      dst[c] = ld_cg_u4(src + c);
    }
  }

  constexpr uint32_t kQuads = (kBlockN + 31u) / 32u;
  const uint32_t num_k128 = H >> 7;
  const uint32_t sf_row_stride = H >> 5;
  for (uint32_t v = gwarp; v < num_v; v += total_warps) {
    const VInfo vi = p.vinfo[v];
    const uint32_t n_tok = vi.count();
    const uint32_t rb = vi.row_base;
    bool valid_q[kQuads];
    const uint32_t* sf_src_q[kQuads];
#pragma unroll
    for (uint32_t qq = 0u; qq < kQuads; ++qq) {
      const uint32_t r = qq * 32u + lane_id;
      valid_q[qq] = (r < n_tok);
      const uint32_t tok = valid_q[qq] ? static_cast<uint32_t>(p.row_tokens[size_t(rb) + r]) : 0u;
      sf_src_q[qq] = reinterpret_cast<const uint32_t*>(disp_sf_base + size_t(tok) * sf_row_stride);
    }
    uint8_t* dst_v = p.x_sf_perm + size_t(v) * size_t(num_k128) * kAtomBytes + lane_id * 16u;
    for (uint32_t st = 0u; st < num_k128; ++st) {
      uint4 sfb_vec = make_uint4(0u, 0u, 0u, 0u);
      if (valid_q[0]) sfb_vec.x = ld_cg_u32(sf_src_q[0] + st);
      if constexpr (kQuads >= 2u) {
        if (valid_q[1]) sfb_vec.y = ld_cg_u32(sf_src_q[1] + st);
      }
      if constexpr (kQuads >= 3u) {
        if (valid_q[2]) sfb_vec.z = ld_cg_u32(sf_src_q[2] + st);
      }
      if constexpr (kQuads >= 4u) {
        if (valid_q[3]) sfb_vec.w = ld_cg_u32(sf_src_q[3] + st);
      }
      *reinterpret_cast<uint4*>(dst_v + size_t(st) * kAtomBytes) = sfb_vec;
    }
  }
#else
  (void)p;
  __trap();
#endif
}

__global__ void __launch_bounds__(kNumThreads, 8) mega_prefill_combine_local_kernel(
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  const uint32_t tid = threadIdx.x;
  const uint32_t lane_id = get_lane_id();
  const uint32_t gwarp = (blockIdx.x * kNumThreads + tid) >> 5;
  const uint32_t total_warps = (gridDim.x * kNumThreads) >> 5;
  const uint32_t gtid = blockIdx.x * kNumThreads + tid;
  const uint32_t gstride = gridDim.x * kNumThreads;

  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const bool is_ep = (ep > 1u);
  const uint32_t T_local = p.T_local;
  const uint32_t T_recv = ep * T_local;
  const uint32_t K = p.K;
  const uint32_t H = p.H;
  const uint32_t gen = p.local_state[2] + 1u;
  const uint32_t slot = gen & 1u;
  const uint32_t slot_row_base = slot * p.slot_tokens;
  const uint64_t my_symm_base = p.peer_bases[rank];
  const uint64_t mc_base = p.mc_base;
  const uint64_t partial_slot_off =
      p.combine_buf_off + uint64_t(slot) * uint64_t(p.slot_tokens) * uint64_t(H) * 2ull;
  const uint64_t recv_valid_slot_off = p.recv_valid_off + uint64_t(slot) * uint64_t(p.slot_tokens);
  const uint32_t h_v8 = H >> 3;
  const uint32_t num_v = p.counters[p.zero_words];

  if (num_v > 0u) {
    const float* disp_w =
        reinterpret_cast<const float*>(my_symm_base + p.dispatch_w_off) + size_t(slot_row_base) * K;
    const uint4* const out_slots_v4 = reinterpret_cast<const uint4*>(p.out_slots);
    uint4* const local_partial_v4 = reinterpret_cast<uint4*>(my_symm_base + partial_slot_off);
    const uint32_t num_h256 = (H + 255u) >> 8;
    const uint32_t total_flush_warps = T_recv * num_h256;

    for (uint32_t wi = gwarp; wi < total_flush_warps; wi += total_warps) {
      const uint32_t ft_raw = wi / num_h256;
      const uint32_t hblk = wi - ft_raw * num_h256;
      uint32_t ft, dst_rank, dst_tok;
      if (mc_base != 0ull) {
        ft = ft_raw;
        dst_rank = 0u;
        dst_tok = 0u;
      } else {
        dst_tok = ft_raw / ep;
        const uint32_t r_raw = ft_raw - dst_tok * ep;
        dst_rank = (r_raw + rank >= ep) ? (r_raw + rank - ep) : (r_raw + rank);
        ft = dst_rank * T_local + dst_tok;
      }
      const uint32_t col = (hblk << 8) + (lane_id << 3);

      bool any_hit = false;
      float2 a01 = make_float2(0.0f, 0.0f);
      float2 a23 = make_float2(0.0f, 0.0f);
      float2 a45 = make_float2(0.0f, 0.0f);
      float2 a67 = make_float2(0.0f, 0.0f);

      for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        int32_t my_row = -1;
        float my_w = 0.0f;
        const uint32_t kk = k0 + lane_id;
        if (kk < K) {
          my_row = p.out_token_map[size_t(ft) * K + kk];
          if (my_row >= 0) my_w = disp_w[size_t(ft) * K + kk];
        }
        uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, my_row >= 0);
        if (hit_mask != 0u) {
          any_hit = true;
          while (hit_mask != 0u) {
            const uint32_t src_lane = static_cast<uint32_t>(__ffs(static_cast<int>(hit_mask)) - 1);
            hit_mask &= hit_mask - 1u;
            const uint32_t row = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, my_row, src_lane));
            const float w = __shfl_sync(0xFFFFFFFFu, my_w, src_lane);
            if (col < H) {
              fma_bf16x8(ld_cg_u4(out_slots_v4 + size_t(row) * size_t(h_v8) + (col >> 3)), w, a01, a23, a45, a67);
            }
          }
        }
      }

      if (mc_base != 0ull) {
        if (col < H) {
          local_partial_v4[size_t(ft) * size_t(h_v8) + (col >> 3)] =
              any_hit ? pack_bf16x8(a01, a23, a45, a67) : make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        const bool is_remote = is_ep && (dst_rank != rank);
        if (hblk == 0u && lane_id == 0u) {
          const uint64_t v_addr = p.peer_bases[dst_rank] + recv_valid_slot_off +
                                  uint64_t(rank) * uint64_t(p.max_T_local) + uint64_t(dst_tok);
          st_sys_u8(v_addr, any_hit ? uint8_t(1u) : uint8_t(0u), is_remote);
        }
        if (any_hit && col < H) {
          const uint4 pk = pack_bf16x8(a01, a23, a45, a67);
          const uint64_t peer_addr =
              p.peer_bases[dst_rank] + partial_slot_off +
              ((uint64_t(rank) * uint64_t(p.max_T_local) + uint64_t(dst_tok)) * uint64_t(H) + uint64_t(col)) * 2ull;
          st_sys_v4_u32(peer_addr, pk.x, pk.y, pk.z, pk.w, is_remote);
        }
      }
    }
  } else if (mc_base != 0ull) {
    uint4* const local_partial_v4 = reinterpret_cast<uint4*>(my_symm_base + partial_slot_off);
    const uint32_t total_v8 = T_recv * h_v8;
    for (uint32_t i = gtid; i < total_v8; i += gstride) {
      local_partial_v4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  } else {
    for (uint32_t ft = gtid; ft < T_recv; ft += gstride) {
      const uint32_t dst_rank = ft / T_local;
      const uint32_t dst_tok = ft - dst_rank * T_local;
      const bool is_remote = is_ep && (dst_rank != rank);
      const uint64_t v_addr = p.peer_bases[dst_rank] + recv_valid_slot_off +
                              uint64_t(rank) * uint64_t(p.max_T_local) + uint64_t(dst_tok);
      st_sys_u8(v_addr, uint8_t(0u), is_remote);
    }
  }
#else
  (void)p;
  __trap();
#endif
}

__global__ void __launch_bounds__(32, 1) mega_ep_bar2_kernel(const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  const uint32_t lane = threadIdx.x;
  const uint32_t gen = p.local_state[2] + 1u;
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  if (ep > 1u) {
    if (lane == 0u) fence_acq_rel_sys();
    __syncwarp();
    ep_sys_signal_wait(p.peer_bases, p.signals_off, rank, ep, lane, uint64_t(gen) * 2ull);
  }
  if (lane == 0u) {
    p.local_state[2] = gen;
  }
#else
  (void)p;
  __trap();
#endif
}

__global__ void __launch_bounds__(kNumThreads, 8) mega_prefill_ep_reduce_kernel(
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  const uint32_t tid = threadIdx.x;
  const uint32_t lane_id = get_lane_id();
  const uint32_t gwarp = (blockIdx.x * kNumThreads + tid) >> 5;
  const uint32_t total_warps = (gridDim.x * kNumThreads) >> 5;
  const uint32_t gtid = blockIdx.x * kNumThreads + tid;
  const uint32_t gstride = gridDim.x * kNumThreads;

  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t T_local = p.T_local;
  const uint32_t H = p.H;
  const uint32_t gen = p.local_state[2];  // Already advanced by mega_ep_bar2_kernel (read-only across all CTAs!)
  const uint32_t slot = gen & 1u;
  const uint64_t my_symm_base = p.peer_bases[rank];
  const uint64_t mc_base = p.mc_base;
  const bool has_res = (p.flags & 16u) != 0u;
  const uint32_t h_v8 = H >> 3;

  if (mc_base != 0ull) {
    const uint64_t mc_my_base =
        mc_base + p.combine_buf_off +
        (uint64_t(slot) * uint64_t(p.slot_tokens) + uint64_t(rank) * uint64_t(T_local)) * uint64_t(H) * 2ull;
    const uint32_t total_v8 = T_local * h_v8;
    for (uint32_t i = gtid; i < total_v8; i += gstride) {
      const uint32_t t = i / h_v8;
      const uint32_t c8 = i - t * h_v8;
      uint4 sum = multimem_ld_reduce_v4_bf16x2(mc_my_base + uint64_t(i) * 16ull);
      if (has_res) {
        float2 a01 = make_float2(0.0f, 0.0f), a23 = make_float2(0.0f, 0.0f),
               a45 = make_float2(0.0f, 0.0f), a67 = make_float2(0.0f, 0.0f);
        add_bf16x8(sum, a01, a23, a45, a67);
        add_bf16x8(*reinterpret_cast<const uint4*>(p.residual + size_t(t) * p.res_row_stride + (c8 << 3)),
                   a01, a23, a45, a67);
        sum = pack_bf16x8(a01, a23, a45, a67);
      }
      *reinterpret_cast<uint4*>(p.out + size_t(t) * p.out_row_stride + (c8 << 3)) = sum;
    }
  } else {
    const uint64_t recv_bf16_slot_off =
        p.combine_buf_off + uint64_t(slot) * uint64_t(p.slot_tokens) * uint64_t(H) * 2ull;
    const uint64_t recv_valid_slot_off = p.recv_valid_off + uint64_t(slot) * uint64_t(p.slot_tokens);
    const uint4* const recv_v4 = reinterpret_cast<const uint4*>(my_symm_base + recv_bf16_slot_off);
    const uint8_t* const recv_valid = reinterpret_cast<const uint8_t*>(my_symm_base + recv_valid_slot_off);
    const uint32_t num_h256 = (H + 255u) >> 8;
    const uint32_t total_out_warps = T_local * num_h256;

    for (uint32_t wi = gwarp; wi < total_out_warps; wi += total_warps) {
      const uint32_t t = wi / num_h256;
      const uint32_t hblk = wi - t * num_h256;
      const uint32_t col = (hblk << 8) + (lane_id << 3);

      uint8_t my_v = 0u;
      if (lane_id < ep) {
        my_v = ld_cg_u8(recv_valid + size_t(lane_id) * size_t(p.max_T_local) + t);
      }
      uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, my_v != 0u);

      if (col < H) {
        float2 a01 = make_float2(0.0f, 0.0f);
        float2 a23 = make_float2(0.0f, 0.0f);
        float2 a45 = make_float2(0.0f, 0.0f);
        float2 a67 = make_float2(0.0f, 0.0f);
        if (has_res) {
          add_bf16x8(*reinterpret_cast<const uint4*>(p.residual + size_t(t) * p.res_row_stride + col),
                     a01, a23, a45, a67);
        }
        const uint32_t c8 = col >> 3;
        while (valid_mask != 0u) {
          const uint32_t src_r = static_cast<uint32_t>(__ffs(static_cast<int>(valid_mask)) - 1);
          valid_mask &= valid_mask - 1u;
          add_bf16x8(ld_cg_u4(recv_v4 + (size_t(src_r) * size_t(p.max_T_local) + t) * size_t(h_v8) + c8),
                     a01, a23, a45, a67);
        }
        *reinterpret_cast<uint4*>(p.out + size_t(t) * p.out_row_stride + col) = pack_bf16x8(a01, a23, a45, a67);
      }
    }
  }
#else
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Persistent tcgen05 MegaMoE Kernel
//   - kBlockN <= 32 (!kUseOutSlots): Single-launch fused Phases 0 -> 1 -> 2 -> 3
//   - kBlockN >= 64 ( kUseOutSlots): Pure tcgen05 Phase 2 (PDL-overlapped with 8-CTA/SM pre/post!)
// ---------------------------------------------------------------------------

template <uint32_t kBlockN, bool kFused64, bool kActSitu>
__global__ void __launch_bounds__(kNumThreads, 1) mxfp4_mega_moe_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kStages = compute_num_stages<kBlockN, kFused64>();
  using S = Smem<kBlockN, kStages, kFused64>;
  constexpr bool kPreGatherX = S::kPreGatherX;
  constexpr bool kUseOutSlots = (kBlockN >= 64u);
  constexpr bool kEnableSplitK = kFused64;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& smem = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;

  constexpr uint32_t kAccStages = S::kAccStages;
  constexpr uint32_t kAccCols = 2u * kBlockN;
  constexpr uint32_t kSfCol = kAccStages * kAccCols;
  constexpr uint32_t kTmemNeed = kSfCol + 16u * kStages;
  constexpr uint32_t kTmemCols = (kTmemNeed <= 128u) ? 128u : ((kTmemNeed <= 256u) ? 256u : 512u);
  static_assert(kTmemNeed <= 512u, "TMEM requirement exceeds Blackwell 512-column limit");

  const uint32_t gen = (!kUseOutSlots) ? (p.local_state[2] + 1u) : 0u;
  uint32_t bar_seq = (!kUseOutSlots) ? p.local_state[1] : 0u;
  const uint32_t slot = gen & 1u;

  // =========================================================================
  // PHASE 0 + BARRIER #1 + PHASE 1 (Decode kBlockN <= 32 single-launch path ONLY!)
  // =========================================================================
  if constexpr (!kUseOutSlots) {
    const uint32_t warps_per_cta = kNumThreads >> 5;
    const uint32_t gwarp = blockIdx.x * warps_per_cta + warp_id;
    const uint32_t total_warps = gridDim.x * warps_per_cta;
    const uint32_t gtid = blockIdx.x * kNumThreads + tid;
    const uint32_t gstride = gridDim.x * kNumThreads;
    exec_phase0_dispatch<true>(p, slot, gwarp, total_warps, gtid, gstride, lane_id);

    ++bar_seq;
    fast_sys_barrier(
        p.local_state + 0,
        p.local_state + 1,
        p.peer_bases,
        p.signals_off,
        p.ep_rank,
        p.ep_size,
        bar_seq,
        uint64_t(gen) * 2ull - 1ull);

    const bool use_part_route = (p.E_local <= kRouteFastMaxE) && (p.ep_size * p.T_local * p.K > kRoutePartThresh);
    exec_phase1_routing<kBlockN, false>(
        p, reinterpret_cast<uint32_t*>(smem_raw), slot * p.slot_tokens, tid, warp_id, lane_id, use_part_route,
        bar_seq);
  }

  // Initialize TMEM + mbarriers + prefetch tensormaps in every CTA (overlaps PDL gather_x for kBlockN >= 64!)
  if (warp_id == WARP_SF) {
    TCGen05::alloc(&smem.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == WARP_MMA && lane_id == 0u) {
    for (uint32_t s = 0; s < kStages; ++s) {
      mbar_init(&smem.full[s], 2u);
      mbar_init(&smem.empty[s], 1u);
    }
    for (uint32_t i = 0; i < kAccStages; ++i) {
      mbar_init(&smem.tmem_full[i], 1u);
      mbar_init(&smem.tmem_empty[i], 4u);
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      mbar_init(&smem.info_full[i], 1u);
      mbar_init(&smem.info_empty[i], 2u);
    }
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
  }

  if constexpr (!kUseOutSlots) {
    ++bar_seq;
    local_grid_barrier(p.local_state + 0, p.local_state + 1, bar_seq);
  } else {
    pdl_wait_primary();
    __syncthreads();
  }
  TCGen05::fence_after_thread_sync();

  const uint32_t num_v = p.counters[p.zero_words];

  // =========================================================================
  // PHASE 2: Persistent Swap-AB tcgen05 FC1 -> Act/MXFP8 -> FC2
  // =========================================================================
  const uint32_t tmem_base = smem.tmem_base;
  if (num_v > 0u) {
    const uint32_t num_m128 = I_local >> 7;
    const uint32_t num_fc1_tiles = kFused64 ? (I_local >> 6) : num_m128;
    const uint32_t num_fc1_k128 = H >> 7;
    const uint32_t num_fc1_stages = kFused64 ? (num_fc1_k128 >> 1) : num_fc1_k128;
    const uint32_t num_h_tiles = H >> 7;
    const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
    const uint32_t num_fc2_stages = num_m128;
    const size_t w13_sf_expert_bytes = size_t(2) * size_t(I_local) * size_t(H >> 5);
    const size_t w2_sf_expert_bytes = size_t(H) * size_t(I_local >> 5);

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
            const uint32_t num_groups = (n_tok + 3u) >> 2;
            int32_t r_idx[kBlockN];
#pragma unroll
            for (uint32_t i = 0; i < kBlockN; ++i) {
              r_idx[i] = inf.idx[i < n_tok ? i : (n_tok - 1u)];
            }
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
                      b + g * 512u, &tmap_x, x0, r_idx[4u * g], r_idx[4u * g + 1u], r_idx[4u * g + 2u],
                      r_idx[4u * g + 3u], bar);
                  tma_gather4(
                      b + S::kBBoxBytes + g * 512u, &tmap_x, x1, r_idx[4u * g], r_idx[4u * g + 1u],
                      r_idx[4u * g + 2u], r_idx[4u * g + 3u], bar);
                }
              }
              ring.advance();
            }
          } else {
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
              const uint32_t num_groups = (n_tok + 3u) >> 2;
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
                        b + g * 512u, &tmap_x, x_coord, r_idx[4u * g], r_idx[4u * g + 1u], r_idx[4u * g + 2u],
                        r_idx[4u * g + 3u], bar);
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
      Ring<kInfoDepth> iring;
      Ring<kInfoDepth> prev_ring;
      bool has_prev = false;
      const uint32_t claim1_word = p.max_v;
      const uint32_t claim2_word = p.max_v + 1u;

      // ---- FC1 Scheduler ----
      {
        const uint32_t num_items = num_fc1_tiles * num_v * sk1;
        uint32_t claim_next = blockIdx.x;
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
            claim_next = gridDim.x + atomicAdd(p.counters + claim1_word, 1u);
          }
          prev_ring = iring;
          has_prev = true;
          iring.advance();
        }
      }

      // ---- FC2 Scheduler ----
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
            while (load_acquire_u32(p.counters + v) < num_fc1_tiles) {
            }

            mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
            auto& inf = smem.info[iring.stage];
            inf.v = v;
            inf.tile = tile;
            inf.e = vi.expert();
            inf.row_base = vi.row_base;
            inf.k_start = 0u;
            inf.k_end = static_cast<uint16_t>(num_fc2_stages);
            inf.sk = 0u;
            inf.w_reused = vi.reused() ? 1u : 0u;
            inf.n_fc1 = 0u;
            inf.n_fc2 = static_cast<uint8_t>(vi.count());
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
        mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
        smem.info[iring.stage].n_fc1 = 0u;
        smem.info[iring.stage].n_fc2 = 0u;
        mbar_arrive(&smem.info_full[iring.stage]);
      }
    } else if (warp_id == WARP_SF) {
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      if constexpr (!kPreGatherX) {
        const uint32_t sf_row_stride = H >> 5;
        const uint8_t* disp_sf_base = reinterpret_cast<const uint8_t*>(p.peer_bases[p.ep_rank] + p.dispatch_sf_off);
        const bool aligned16_xsf = ((sf_row_stride & 15u) == 0u);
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
            sf_src = reinterpret_cast<const uint32_t*>(disp_sf_base + size_t(tok) * sf_row_stride);
            if (use_sf_reg) {
              const uint32_t num_vecs = num_fc1_k128 >> 2;
              const uint4* src4 = reinterpret_cast<const uint4*>(sf_src);
#pragma unroll
              for (uint32_t a = 0; a < kMaxSfRegVecs; ++a) {
                if (a < num_vecs) {
                  sf_reg[a] = (lane_id < kBlockN && valid_lane) ? ld_cg_u4(src4 + a) : make_uint4(0u, 0u, 0u, 0u);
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
                  const uint4 vec = select_sf_reg(sf_reg, st >> 1);
                  sf0 = ((st & 1u) == 0u) ? vec.x : vec.z;
                  sf1 = ((st & 1u) == 0u) ? vec.y : vec.w;
                } else if (valid_lane) {
                  sf0 = ld_cg_u32(sf_src + 2u * st);
                  sf1 = ld_cg_u32(sf_src + 2u * st + 1u);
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
              uint32_t sf_word = 0u;
              if (lane_id < kBlockN && valid_lane) {
                if (use_sf_reg) {
                  const uint4 vec = select_sf_reg(sf_reg, st >> 2);
                  const uint32_t sub = st & 3u;
                  sf_word = (sub == 0u) ? vec.x : ((sub == 1u) ? vec.y : ((sub == 2u) ? vec.z : vec.w));
                } else {
                  sf_word = ld_cg_u32(sf_src + st);
                }
              }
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
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      Ring<kAccStages> acc;

      TCGen05::MxInstrDesc idesc{};
      idesc.a_format = 5u;
      idesc.b_format = 0u;
      idesc.n_dim = kBlockN >> 3;
      idesc.scale_format = 1u;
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

      // ---- FC2 MMA ----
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
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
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
      // ---- Epilogue Warps 4..7 ----
      const uint32_t q = warp_id - WARP_EPI_START;
      const bool has_lb = (p.flags & 32u) != 0u;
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
          float d[kBlockN];
          TCGen05::ld_32x32b<kBlockN>(taddr, d);
          TCGen05::wait_ld();
          TCGen05::fence_before_thread_sync();
          if (lane_id == 0u) {
            mbar_arrive(&smem.tmem_empty[acc.stage]);
          }

          const uint32_t blk = q & 1u;
          uint8_t* act_ptr =
              p.act + size_t(row_base) * size_t(I_local) + size_t(tile) * 64u + size_t(blk) * 32u + lane_id;

          if (sk1 == 1u) {
            static_assert(S::kUpBufCols == kBlockN, "kFused64 requires kBlockN <= 16");
            uint32_t my_sf = 0u;
            if (q < 2u) {
#pragma unroll
              for (uint32_t n = 1u; n < kBlockN; n += 2u) {
                if (n < n_tok) smem.up_buf[blk][n][lane_id] = d[n];
              }
            } else {
#pragma unroll
              for (uint32_t n = 0u; n < kBlockN; n += 2u) {
                if (n < n_tok) smem.up_buf[blk][n][lane_id] = d[n];
              }
            }
            if (blk == 0u) {
              bar_sync(1u, 64u);
            } else {
              bar_sync(2u, 64u);
            }

            if (q < 2u) {
#pragma unroll
              for (uint32_t p4 = 0u; p4 < kBlockN; p4 += 4u) {
                if (p4 < n_tok) {
                  const bool has_n1 = (p4 + 2u) < n_tok;
                  emit_act_quant_pair(
                      d[p4], smem.up_buf[blk][p4][lane_id], p4, has_n1,
                      has_n1 ? d[p4 + 2u] : 0.0f, has_n1 ? smem.up_buf[blk][p4 + 2u][lane_id] : 0.0f, p4 + 2u,
                      p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                      act_ptr + size_t(p4) * size_t(I_local), act_ptr + size_t(p4 + 2u) * size_t(I_local));
                }
              }
              if (lane_id < n_tok && (lane_id & 1u) == 0u) {
                const uint32_t kb = 2u * tile + blk;
                p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(kb >> 2)) * kAtomBytes + lane_id * 16u +
                         (kb & 3u)] = static_cast<uint8_t>(my_sf);
              }
              fence_proxy_async_global();
            } else if (n_tok > 1u) {
#pragma unroll
              for (uint32_t p4 = 0u; p4 < kBlockN; p4 += 4u) {
                if ((p4 + 1u) < n_tok) {
                  const bool has_n1 = (p4 + 3u) < n_tok;
                  emit_act_quant_pair(
                      smem.up_buf[blk][p4 + 1u][lane_id], d[p4 + 1u], p4 + 1u, has_n1,
                      has_n1 ? smem.up_buf[blk][p4 + 3u][lane_id] : 0.0f, has_n1 ? d[p4 + 3u] : 0.0f, p4 + 3u,
                      p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                      act_ptr + size_t(p4 + 1u) * size_t(I_local), act_ptr + size_t(p4 + 3u) * size_t(I_local));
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
            if (smem.epi_is_last != 0u) {
              if (q < 2u) {
                fence_acq_rel_gpu();
                const uint32_t ch_in_64 = q * 32u + lane_id;
                uint32_t my_sf = 0u;
                for (uint32_t p2 = 0u; p2 < n_tok; p2 += 2u) {
                  const bool has_n1 = (p2 + 1u) < n_tok;
                  float g0, u0, g1 = 0.0f, u1 = 0.0f;
                  load_fc1_partial_sum64_cg(p.fc1_partials + vt_base + size_t(p2) * n_stride + ch_in_64, sk1, g0, u0);
                  if (has_n1) {
                    load_fc1_partial_sum64_cg(
                        p.fc1_partials + vt_base + size_t(p2 + 1u) * n_stride + ch_in_64, sk1, g1, u1);
                  }
                  emit_act_quant_pair(
                      g0, u0, p2, has_n1, g1, u1, p2 + 1u,
                      p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                      act_ptr + size_t(p2) * size_t(I_local), act_ptr + size_t(p2 + 1u) * size_t(I_local));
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
                for (uint32_t p2 = 0u; p2 < 4u; p2 += 2u) {
                  const uint32_t n = 4u * c + p2;
                  if (n < n_tok) {
                    const bool has_n1 = (n + 1u) < n_tok;
                    emit_act_quant_pair(
                        d[0][n], d[1][n], n, has_n1,
                        has_n1 ? d[0][n + 1u] : 0.0f, has_n1 ? d[1][n + 1u] : 0.0f, n + 1u,
                        p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                        act_ptr + size_t(n) * size_t(I_local), act_ptr + size_t(n + 1u) * size_t(I_local));
                  }
                }
              }
            }
            if (lane_id < n_tok) {
              p.act_sf[(size_t(v) * size_t(num_fc2_stages) + size_t(tile)) * kAtomBytes + lane_id * 16u + q] =
                  static_cast<uint8_t>(my_sf);
            }
          } else {
            constexpr uint32_t kFullQuads = kBlockN / 32u;
            constexpr uint32_t kRem = kBlockN % 32u;
            uint8_t* const act_sf_atom = p.act_sf + (size_t(v) * size_t(num_fc2_stages) + size_t(tile)) * kAtomBytes;
            auto emit_fc1_chunk = [&](auto chunk_tag, uint32_t quad_idx, uint32_t n_base) {
              constexpr uint32_t kChunk = decltype(chunk_tag)::value;
              float d0[kChunk];
              float d1[kChunk];
              TCGen05::ld_32x32b<kChunk>(taddr + n_base, d0);
              TCGen05::ld_32x32b<kChunk>(taddr + kBlockN + n_base, d1);
              TCGen05::wait_ld();
              if (n_base + kChunk >= n_tok) {
                TCGen05::fence_before_thread_sync();
                if (lane_id == 0u) {
                  mbar_arrive(&smem.tmem_empty[acc.stage]);
                }
              }
              uint32_t my_sf = 0u;
#pragma unroll
              for (uint32_t c = 0u; c < kChunk / 4u; ++c) {
                if (n_base + 4u * c < n_tok) {
#pragma unroll
                  for (uint32_t p2 = 0u; p2 < 4u; p2 += 2u) {
                    const uint32_t loc = 4u * c + p2;
                    const uint32_t n = n_base + loc;
                    if (n < n_tok) {
                      const bool has_n1 = (n + 1u) < n_tok;
                      emit_act_quant_pair(
                          d0[loc], d1[loc], loc, has_n1,
                          has_n1 ? d0[loc + 1u] : 0.0f, has_n1 ? d1[loc + 1u] : 0.0f, loc + 1u,
                          p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                          act_ptr + size_t(n) * size_t(I_local), act_ptr + size_t(n + 1u) * size_t(I_local));
                    }
                  }
                }
              }
              if (lane_id < kChunk && (n_base + lane_id) < n_tok) {
                act_sf_atom[lane_id * 16u + quad_idx * 4u + q] = static_cast<uint8_t>(my_sf);
              }
            };
            for (uint32_t quad = 0u; quad < kFullQuads; ++quad) {
              if (quad * 32u >= n_tok) break;
              emit_fc1_chunk(std::integral_constant<uint32_t, 32u>{}, quad, quad * 32u);
            }
            if constexpr (kRem > 0u) {
              if (kFullQuads * 32u < n_tok) {
                emit_fc1_chunk(std::integral_constant<uint32_t, kRem>{}, kFullQuads, kFullQuads * 32u);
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

      // ---- FC2 Epilogue ----
      //   kBlockN <= 32 (!kUseOutSlots): 100% overlapped NVLink P2P FP32-v4 atomic combine (zero Phase 2.5!)
      //   kBlockN >= 64 ( kUseOutSlots): contiguous non-atomic BF16 out_slots write (full 1,580 TFLOPS!)
      const uint64_t comb_acc_slot_off =
          p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
      auto emit_row_atomic = [&](uint32_t row_idx, float val0, float val1, uint32_t h0_base, bool has_m1) {
        const uint32_t packed = p.row_dst[row_idx];
        const uint32_t dst_rank = packed >> 24;
        const uint32_t dst_tok = packed & 0x00FFFFFFu;
        const float w = p.row_weight[row_idx];
        const uint64_t peer_row_addr =
            p.peer_bases[dst_rank] + comb_acc_slot_off + uint64_t(dst_tok) * uint64_t(H) * 4ull;
        const bool is_remote = (p.ep_size > 1u) && (dst_rank != p.ep_rank);

        const float a0 = val0 * w;
        const float a1 = __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        const float a2 = __shfl_down_sync(0xFFFFFFFFu, a0, 2);
        const float a3 = __shfl_down_sync(0xFFFFFFFFu, a0, 3);
        if ((lane_id & 3u) == 0u) {
          red_sys_v4_f32(peer_row_addr + uint64_t(h0_base + lane_id) * 4ull, a0, a1, a2, a3, is_remote);
        }
        if (has_m1) {
          const float b0 = val1 * w;
          const float b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
          const float b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
          const float b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
          if ((lane_id & 3u) == 0u) {
            red_sys_v4_f32(peer_row_addr + uint64_t(h0_base + 128u + lane_id) * 4ull, b0, b1, b2, b3, is_remote);
          }
        }
      };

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
        const uint32_t h0_base = mt0 * 128u + q * 32u;

        if constexpr (!kUseOutSlots) {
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
                    emit_row_atomic(row_base + n, d[0][n], d[1][n], h0_base, has_m1);
                  }
                }
              }
            }
          } else {
            if constexpr (kEnableSplitK) {
              const uint32_t vh = v * num_h_tiles + mt0;
              const uint32_t ch_in_tile = q * 32u + lane_id;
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
                      st_cg_f32(p.fc2_partials + vh_base + size_t(n) * n_stride + sk_off, d[0][n]);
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
              if (smem.epi_is_last != 0u) {
                fence_acq_rel_gpu();
                for (uint32_t n = 0u; n < n_tok; ++n) {
                  const float acc_f = load_fc2_partial_sum_cg(p.fc2_partials + vh_base + size_t(n) * n_stride, sk2);
                  emit_row_atomic(row_base + n, acc_f, 0.0f, h0_base, false);
                }
              }
            }
          }
        } else {
          // kBlockN in {64, 96, 112}: zero-atomic contiguous BF16 store to out_slots[row_base + n, h]!
          __nv_bfloat16* const out_base = p.out_slots + size_t(row_base) * size_t(H) + h0_base + lane_id;
          constexpr uint32_t kFullQuads = kBlockN / 32u;
          constexpr uint32_t kRem = kBlockN % 32u;
          auto emit_fc2_chunk = [&](auto chunk_tag, uint32_t n_base) {
            constexpr uint32_t kChunk = decltype(chunk_tag)::value;
            float d0[kChunk];
            float d1[kChunk];
            TCGen05::ld_32x32b<kChunk>(taddr + n_base, d0);
            if (has_m1) {
              TCGen05::ld_32x32b<kChunk>(taddr + kBlockN + n_base, d1);
            }
            TCGen05::wait_ld();
            if (n_base + kChunk >= n_tok) {
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                mbar_arrive(&smem.tmem_empty[acc.stage]);
              }
            }
#pragma unroll
            for (uint32_t c = 0u; c < kChunk / 4u; ++c) {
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
          };
          for (uint32_t quad = 0u; quad < kFullQuads; ++quad) {
            if (quad * 32u >= n_tok) break;
            emit_fc2_chunk(std::integral_constant<uint32_t, 32u>{}, quad * 32u);
          }
          if constexpr (kRem > 0u) {
            if (kFullQuads * 32u < n_tok) {
              emit_fc2_chunk(std::integral_constant<uint32_t, kRem>{}, kFullQuads * 32u);
            }
          }
        }
        acc.advance();
      }
    }
  }

  // Deallocate TMEM
  __syncthreads();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
  }

  // Decode (kBlockN <= 32): Global EP NVLink Barrier #2 + L2-hot FP32 -> BF16 Output
  if constexpr (!kUseOutSlots) {
    ++bar_seq;
    fast_sys_barrier(
        p.local_state + 0,
        p.local_state + 1,
        p.peer_bases,
        p.signals_off,
        p.ep_rank,
        p.ep_size,
        bar_seq,
        uint64_t(gen) * 2ull);

    const bool has_res = (p.flags & 16u) != 0u;
    const uint64_t comb_slot_off =
        p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
    const float* const comb_f32 = reinterpret_cast<const float*>(p.peer_bases[p.ep_rank] + comb_slot_off);
    const uint32_t gtid = blockIdx.x * kNumThreads + tid;
    const uint32_t gstride = gridDim.x * kNumThreads;
    const uint32_t h_v4 = H >> 2;
    const uint32_t total_v4 = p.T_local * h_v4;
    for (uint32_t i = gtid; i < total_v4; i += gstride) {
      const uint32_t t = i / h_v4;
      const uint32_t c4 = i - t * h_v4;
      float4 acc = ld_cg_f4(comb_f32 + size_t(t) * size_t(H) + (c4 << 2));
      if (has_res) {
        const uint2 r_raw = *reinterpret_cast<const uint2*>(p.residual + size_t(t) * p.res_row_stride + (c4 << 2));
        const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_raw.x));
        const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_raw.y));
        acc.x += r01.x;
        acc.y += r01.y;
        acc.z += r23.x;
        acc.w += r23.y;
      }
      const __nv_bfloat162 o01 = __float22bfloat162_rn(make_float2(acc.x, acc.y));
      const __nv_bfloat162 o23 = __float22bfloat162_rn(make_float2(acc.z, acc.w));
      uint2 o_pack;
      o_pack.x = *reinterpret_cast<const uint32_t*>(&o01);
      o_pack.y = *reinterpret_cast<const uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + size_t(t) * p.out_row_stride + (c4 << 2)) = o_pack;
    }
    if (blockIdx.x == 0u && tid == 0u) {
      p.local_state[2] = gen;
    }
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
inline void ensure_mega_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      mxfp4_mega_moe_kernel<kBlockN, kFused64, kIsSitu>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kBlockN, bool kFused64>
inline void launch_mega_moe_impl(
    const MegaMoeParams& base_p,
    const void* w13_q_ptr,
    const void* w2_q_ptr,
    uint8_t* ws_raw,
    uint64_t ws_bytes,
    int dev_id,
    cudaStream_t stream) {
  const uint32_t T_recv = base_p.ep_size * base_p.T_local;
  const WorkspaceLayout layout = compute_workspace_layout(
      T_recv, base_p.K, base_p.E_local, base_p.H, base_p.I_local, kBlockN, kFused64);
  const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws_raw);
  const uintptr_t ws_aligned_addr = (ws_addr + 1023ull) & ~1023ull;
  const uint64_t align_pad = static_cast<uint64_t>(ws_aligned_addr - ws_addr);
  TVM_FFI_ICHECK_GE(ws_bytes, align_pad + layout.total_bytes)
      << "workspace_u8 too small: got " << ws_bytes << " bytes, need " << (align_pad + layout.total_bytes);

  uint8_t* ws = reinterpret_cast<uint8_t*>(ws_aligned_addr);
  MegaMoeParams mp = base_p;
  mp.counters = reinterpret_cast<uint32_t*>(ws + layout.counters_off);
  mp.vinfo = reinterpret_cast<VInfo*>(ws + layout.vinfo_off);
  mp.row_tokens = reinterpret_cast<int32_t*>(ws + layout.row_tokens_off);
  mp.row_dst = (kBlockN < 64u) ? reinterpret_cast<uint32_t*>(ws + layout.row_dst_off) : nullptr;
  mp.row_weight = (kBlockN < 64u) ? reinterpret_cast<float*>(ws + layout.row_weight_off) : nullptr;
  mp.out_token_map = (kBlockN >= 64u) ? reinterpret_cast<int32_t*>(ws + layout.out_token_map_off) : nullptr;
  mp.act_sf = ws + layout.act_sf_off;
  mp.act = ws + layout.act_off;
  mp.fc1_partials = (layout.max_sk1_slots > 0u) ? reinterpret_cast<float*>(ws + layout.fc1_partials_off) : nullptr;
  mp.fc2_partials = (layout.max_sk2_slots > 0u) ? reinterpret_cast<float*>(ws + layout.fc2_partials_off) : nullptr;
  const bool need_route_scratch =
      (mp.E_local > kRouteFastMaxE) || (uint64_t(T_recv) * uint64_t(mp.K) > kRoutePartThresh);
  mp.route_scratch = need_route_scratch ? reinterpret_cast<uint32_t*>(ws + layout.route_scratch_off) : nullptr;
  mp.x_perm = (kBlockN >= 64u) ? (ws + layout.x_perm_off) : nullptr;
  mp.x_sf_perm = (kBlockN >= 64u) ? (ws + layout.x_sf_perm_off) : nullptr;
  mp.out_slots = (kBlockN >= 64u) ? reinterpret_cast<__nv_bfloat16*>(ws + layout.out_slots_off) : nullptr;
  mp.max_v = layout.max_v;
  mp.split1_words = layout.split1_words;
  mp.max_w1 = layout.max_w1;
  mp.max_sk1_slots = layout.max_sk1_slots;
  mp.max_w2 = layout.max_w2;
  mp.max_sk2_slots = layout.max_sk2_slots;
  mp.zero_words = layout.zero_words;

  constexpr uint32_t kStages = compute_num_stages<kBlockN, kFused64>();
  constexpr uint32_t kSmemBytes = sizeof(Smem<kBlockN, kStages, kFused64>) + 1024u;
  static_assert(kSmemBytes <= kSmemBudget, "Dynamic SMEM exceeds Blackwell 227 KiB budget");
  ensure_mega_smem_configured<kBlockN, kFused64>(dev_id, kSmemBytes);

  const CUtensorMap tmap_w13 = make_tma_2d(
      w13_q_ptr,
      CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      uint64_t(mp.H),
      uint64_t(mp.E_local) * 2ull * uint64_t(mp.I_local),
      uint64_t(mp.H / 2u),
      128u,
      kFused64 ? 64u : 128u);
  const CUtensorMap tmap_w2 = make_tma_2d(
      w2_q_ptr,
      CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      uint64_t(mp.I_local),
      uint64_t(mp.E_local) * uint64_t(mp.H),
      uint64_t(mp.I_local / 2u),
      128u,
      128u);
  const void* local_disp_x = reinterpret_cast<const void*>(mp.peer_bases[mp.ep_rank] + mp.dispatch_x_off);
  const CUtensorMap tmap_x = (kBlockN >= 64u)
                                 ? make_tma_2d(
                                       mp.x_perm,
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                       uint64_t(mp.H),
                                       uint64_t(T_recv) * uint64_t(mp.K) + uint64_t(kBlockN),
                                       uint64_t(mp.H),
                                       128u,
                                       kBlockN)
                                 : make_tma_2d(
                                       local_disp_x,
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                       uint64_t(mp.H),
                                       2ull * uint64_t(mp.slot_tokens),
                                       uint64_t(mp.H),
                                       128u,
                                       1u);
  const CUtensorMap tmap_act = make_tma_2d(
      mp.act,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      uint64_t(mp.I_local),
      uint64_t(T_recv) * uint64_t(mp.K) + uint64_t(kBlockN),
      uint64_t(mp.I_local),
      128u,
      kBlockN);

  const uint32_t grid_sms = get_sm_count_cached(dev_id);

  if constexpr (kBlockN >= 64u) {
    // High-occupancy 8-CTA/SM (6.15 TB/s) Prefill / Large-Batch EP pipeline + PDL-overlapped tcgen05 compute!
    const uint32_t grid_hi = grid_sms * 8u;
    const bool use_part_route = (mp.E_local <= kRouteFastMaxE) && (uint64_t(T_recv) * uint64_t(mp.K) > kRoutePartThresh);

    cudaLaunchAttribute pdl_attr{};
    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr.val.programmaticStreamSerializationAllowed = 1;

    // 1. Dispatch (Quant + NVSwitch Multicast / P2P) at 8 CTAs/SM (no PDL before Barrier #1!)
    cudaLaunchConfig_t hi_cfg{};
    hi_cfg.gridDim = dim3(grid_hi, 1u, 1u);
    hi_cfg.blockDim = dim3(kNumThreads, 1u, 1u);
    hi_cfg.dynamicSmemBytes = 0;
    hi_cfg.stream = stream;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&hi_cfg, mega_prefill_dispatch_kernel, mp));

    // 2. EP Barrier #1 + 16-CTA (or 1-CTA) local routing
    cudaLaunchConfig_t rt_cfg = hi_cfg;
    rt_cfg.gridDim = dim3(use_part_route ? kRoutePartCtas : 1u, 1u, 1u);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rt_cfg, mega_prefill_bar1_route_kernel<kBlockN>, mp));

    // 3. Gather contiguous x_perm + SWIZZLE_32_4_4 x_sf_perm at 8 CTAs/SM (PDL overlaps TMEM/mbar init!)
    cudaLaunchConfig_t gx_cfg = hi_cfg;
    gx_cfg.attrs = &pdl_attr;
    gx_cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&gx_cfg, mega_prefill_gather_x_kernel<kBlockN>, mp));

    // 4. Persistent tcgen05 FC1 + SiTU/SiLU/MXFP8 + FC2 -> out_slots (1 CTA/SM, 227 KiB SMEM, PDL!)
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_sms, 1u, 1u);
    cfg.blockDim = dim3(kNumThreads, 1u, 1u);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cfg.attrs = &pdl_attr;
    cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, mxfp4_mega_moe_kernel<kBlockN, kFused64, kIsSitu>, tmap_w13, tmap_w2, tmap_x, tmap_act, mp));

    // 5. Local gather-reduce out_slots -> partial_bf16 (or P2P push) at 8 CTAs/SM (6.15 TB/s!)
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&hi_cfg, mega_prefill_combine_local_kernel, mp));

    // 6. EP Barrier #2 + monotonic generation advance (1 CTA x 32 threads, full hardware flush before barrier!)
    cudaLaunchConfig_t b2_cfg{};
    b2_cfg.gridDim = dim3(1u, 1u, 1u);
    b2_cfg.blockDim = dim3(32u, 1u, 1u);
    b2_cfg.dynamicSmemBytes = 0;
    b2_cfg.stream = stream;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&b2_cfg, mega_ep_bar2_kernel, mp));

    // 7. NVSwitch SHARP Hardware ReduceScatter (`multimem.ld_reduce`) or P2P reduce -> out at 8 CTAs/SM!
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&hi_cfg, mega_prefill_ep_reduce_kernel, mp));
  } else {
    // Ultra-low-latency Single-Launch Persistent Decode MegaMoE (kBlockN in {16, 32})!
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_sms, 1u, 1u);
    cfg.blockDim = dim3(kNumThreads, 1u, 1u);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg, mxfp4_mega_moe_kernel<kBlockN, kFused64, kIsSitu>, tmap_w13, tmap_w2, tmap_x, tmap_act, mp));
  }
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

inline bool is_f32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

void RunMxfp4MegaMoe(
    tvm::ffi::TensorView x_bf16,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView is_padding,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView w13_q_u8,
    tvm::ffi::TensorView w13_sf_u8,
    tvm::ffi::TensorView w2_q_u8,
    tvm::ffi::TensorView w2_sf_u8,
    tvm::ffi::TensorView out_bf16,
    tvm::ffi::TensorView peer_ptrs_cpu,
    tvm::ffi::TensorView local_state_u32,
    tvm::ffi::TensorView workspace_u8,
    int64_t mc_base_i64,
    int32_t ep_rank,
    int32_t ep_size,
    int32_t max_T_local,
    int32_t expert_offset,
    int32_t has_is_padding,
    int32_t has_residual,
    int32_t block_n_override,
    double routed_scaling_factor,
    double beta,
    double linear_beta) {
  TVM_FFI_ICHECK_EQ(x_bf16.device().device_type, kDLCUDA);
  const int dev_id = x_bf16.device().device_id;

  TVM_FFI_ICHECK_EQ(x_bf16.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_ids.ndim(), 2);
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w13_q_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w13_sf_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2_q_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(w2_sf_u8.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out_bf16.ndim(), 2);
  TVM_FFI_ICHECK_EQ(peer_ptrs_cpu.ndim(), 1);
  TVM_FFI_ICHECK_EQ(peer_ptrs_cpu.device().device_type, kDLCPU);
  TVM_FFI_ICHECK_EQ(local_state_u32.ndim(), 1);
  TVM_FFI_ICHECK_EQ(workspace_u8.ndim(), 1);

  TVM_FFI_ICHECK(is_bf16(x_bf16) && is_bf16(out_bf16));
  TVM_FFI_ICHECK(is_i32(topk_ids) || is_i64(topk_ids));
  TVM_FFI_ICHECK(is_f32(topk_weights) || is_bf16(topk_weights));
  TVM_FFI_ICHECK(is_u8(w13_q_u8) && is_u8(w13_sf_u8) && is_u8(w2_q_u8) && is_u8(w2_sf_u8));
  TVM_FFI_ICHECK(is_i64(peer_ptrs_cpu) && peer_ptrs_cpu.IsContiguous());
  TVM_FFI_ICHECK(is_i32(local_state_u32) && local_state_u32.IsContiguous() && local_state_u32.size(0) >= 4);
  TVM_FFI_ICHECK(is_u8(workspace_u8) && workspace_u8.IsContiguous());

  TVM_FFI_ICHECK(ep_size >= 1 && ep_size <= static_cast<int32_t>(kMaxEpSize));
  TVM_FFI_ICHECK(ep_rank >= 0 && ep_rank < ep_size);
  TVM_FFI_ICHECK_EQ(peer_ptrs_cpu.size(0), ep_size);

  const int64_t T64 = x_bf16.size(0);
  const int64_t H64 = x_bf16.size(1);
  const int64_t K64 = topk_ids.size(1);
  const int64_t E64 = w13_q_u8.size(0);
  const int64_t two_I64 = w13_q_u8.size(1);

  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_LE(T64, max_T_local);
  TVM_FFI_ICHECK_GE(max_T_local, 1);
  TVM_FFI_ICHECK_GE(K64, 1);
  TVM_FFI_ICHECK_GE(E64, 1);
  TVM_FFI_ICHECK_GE(H64, 128);
  TVM_FFI_ICHECK_EQ(H64 % 128, 0);
  TVM_FFI_ICHECK_EQ(two_I64 % 256, 0);
  const int64_t I64 = two_I64 / 2;
  TVM_FFI_ICHECK_GE(I64, 128);
  TVM_FFI_ICHECK_GE(expert_offset, 0);

  if (T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK(topk_ids.IsContiguous() && topk_weights.IsContiguous());
  TVM_FFI_ICHECK(w13_q_u8.IsContiguous() && w13_sf_u8.IsContiguous());
  TVM_FFI_ICHECK(w2_q_u8.IsContiguous() && w2_sf_u8.IsContiguous());
  TVM_FFI_ICHECK_EQ(x_bf16.stride(1), 1);
  TVM_FFI_ICHECK_EQ(out_bf16.stride(1), 1);

  const SymmLayout sl = compute_symm_layout(
      static_cast<uint32_t>(ep_size),
      static_cast<uint32_t>(max_T_local),
      static_cast<uint32_t>(H64),
      static_cast<uint32_t>(K64));

  MegaMoeParams mp{};
  mp.x_bf16 = static_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  mp.topk_ids = topk_ids.data_ptr();
  mp.topk_weights = topk_weights.data_ptr();
  mp.is_padding = (has_is_padding != 0) ? is_padding.data_ptr() : nullptr;
  mp.residual = (has_residual != 0) ? static_cast<const __nv_bfloat16*>(residual.data_ptr()) : nullptr;
  mp.out = static_cast<__nv_bfloat16*>(out_bf16.data_ptr());
  mp.x_row_stride = static_cast<uint64_t>(x_bf16.stride(0));
  mp.res_row_stride = (has_residual != 0) ? static_cast<uint64_t>(residual.stride(0)) : 0ull;
  mp.out_row_stride = static_cast<uint64_t>(out_bf16.stride(0));
  mp.w13_sf = static_cast<const uint8_t*>(w13_sf_u8.data_ptr());
  mp.w2_sf = static_cast<const uint8_t*>(w2_sf_u8.data_ptr());

  const int64_t* peer_cpu = static_cast<const int64_t*>(peer_ptrs_cpu.data_ptr());
  for (int32_t p_i = 0; p_i < ep_size; ++p_i) {
    const uint64_t ptr = static_cast<uint64_t>(peer_cpu[p_i]);
    TVM_FFI_ICHECK_NE(ptr, 0ull);
    TVM_FFI_ICHECK_EQ(ptr & 1023ull, 0ull) << "Symmetric buffer base must be 1024-byte aligned";
    mp.peer_bases[p_i] = ptr;
  }
  mp.mc_base = static_cast<uint64_t>(mc_base_i64);
  mp.dispatch_x_off = sl.dispatch_x_off;
  mp.dispatch_sf_off = sl.dispatch_sf_off;
  mp.dispatch_ids_off = sl.dispatch_ids_off;
  mp.dispatch_w_off = sl.dispatch_w_off;
  mp.combine_buf_off = sl.combine_buf_off;
  mp.recv_valid_off = sl.recv_valid_off;
  mp.signals_off = sl.signals_off;
  mp.slot_tokens = sl.slot_tokens;
  mp.max_T_local = static_cast<uint32_t>(max_T_local);
  mp.ep_rank = static_cast<uint32_t>(ep_rank);
  mp.ep_size = static_cast<uint32_t>(ep_size);
  mp.local_state = static_cast<uint32_t*>(local_state_u32.data_ptr());
  mp.T_local = static_cast<uint32_t>(T64);
  mp.K = static_cast<uint32_t>(K64);
  mp.E_local = static_cast<uint32_t>(E64);
  mp.expert_offset = static_cast<uint32_t>(expert_offset);
  mp.H = static_cast<uint32_t>(H64);
  mp.I_local = static_cast<uint32_t>(I64);

  uint32_t flags = 0u;
  if (is_i64(topk_ids)) flags |= 1u;
  if (is_bf16(topk_weights)) flags |= 2u;
  if (has_is_padding != 0) {
    flags |= 4u;
    if (is_i32(is_padding)) flags |= 8u;
  }
  if (has_residual != 0) flags |= 16u;
  const float beta_f = static_cast<float>(beta);
  const float linear_beta_f = static_cast<float>(linear_beta);
  const bool has_lb = (linear_beta_f > 0.0f);
  if (has_lb) flags |= 32u;
  mp.flags = flags;
  mp.routed_scaling_factor = static_cast<float>(routed_scaling_factor);
  mp.half_beta = kIsSitu ? (0.5f * beta_f) : 0.0f;
  mp.inv_beta = kIsSitu ? (1.0f / beta_f) : 0.0f;
  mp.linear_beta = linear_beta_f;
  mp.inv_linear_beta = (kIsSitu && has_lb) ? (1.0f / linear_beta_f) : 0.0f;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  // Geometry-based kBlockN selection across Decode (T_local=1..256) and Prefill (T_local=512..4096+):
  const uint64_t T_recv64 = uint64_t(mp.ep_size) * uint64_t(mp.T_local);
  const uint64_t total_slots64 = T_recv64 * uint64_t(mp.K);
  const uint64_t e_global64 = uint64_t(mp.ep_size) * uint64_t(mp.E_local);
  const bool can_fused64 = ((mp.H & 255u) == 0u);
  TVM_FFI_ICHECK(
      block_n_override == 0 || block_n_override == 16 || block_n_override == 32 ||
      block_n_override == 64 || block_n_override == 96 || block_n_override == 112)
      << "Unsupported block_n_override=" << block_n_override << " (expected 0 or one of 16, 32, 64, 96, 112)";
  uint32_t bn = 32u;
  if (block_n_override != 0) {
    bn = static_cast<uint32_t>(block_n_override);
  } else if (T_recv64 <= 64ull || total_slots64 <= e_global64 * 2ull) {
    bn = 16u;
  } else if (T_recv64 <= 896ull || total_slots64 <= e_global64 * 16ull) {
    bn = 32u;
  } else if (total_slots64 <= e_global64 * 48ull) {
    bn = 64u;
  } else if (total_slots64 <= e_global64 * 192ull) {
    bn = 96u;
  } else {
    bn = 112u;
  }

  auto dispatch = [&](auto bn_tag, auto fused_tag) {
    launch_mega_moe_impl<decltype(bn_tag)::value, decltype(fused_tag)::value>(
        mp,
        w13_q_u8.data_ptr(),
        w2_q_u8.data_ptr(),
        static_cast<uint8_t*>(workspace_u8.data_ptr()),
        static_cast<uint64_t>(workspace_u8.size(0)),
        dev_id,
        stream);
  };

  if (bn == 16u) {
    if (can_fused64) {
      dispatch(std::integral_constant<uint32_t, 16u>{}, std::true_type{});
    } else {
      dispatch(std::integral_constant<uint32_t, 16u>{}, std::false_type{});
    }
  } else if (bn == 32u) {
    dispatch(std::integral_constant<uint32_t, 32u>{}, std::false_type{});
  } else if (bn == 64u) {
    dispatch(std::integral_constant<uint32_t, 64u>{}, std::false_type{});
  } else if (bn == 96u) {
    dispatch(std::integral_constant<uint32_t, 96u>{}, std::false_type{});
  } else {
    dispatch(std::integral_constant<uint32_t, 112u>{}, std::false_type{});
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMxfp4MegaMoe);
