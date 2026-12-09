// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `dsa_fused_mqa_topk_prefill`:
//   Fused FP8 / MXFP4 MQA Indexer Logits + Exact Per-Row Top-K Selection without ever
//   materializing the `[M, N]` logits matrix in HBM.
//
// Supported Formats (compile-time selected via LAOYAO_DSA_MXFP4):
//   - FP8_E4M3 (LAOYAO_DSA_MXFP4=0):
//       q        : [M, 32, 128] uint8 view of float8_e4m3fn (16B aligned)
//       k        : [N, 128]     uint8 view of float8_e4m3fn (16B aligned)
//       k_scales : [N] float32  -> tcgen05.mma.kind::f8f6f4 (SW128, 4x K=32), k_scale in epilogue
//                  [N] int32    -> tcgen05.mma.kind::mxf8f6f4.block_scale (SW128, 4x K=32, UE8M0x4)
//       q_scales : optional [M, 32] int32 (UE8M0x4; None -> unit 0x7F7F7F7F; must be None if FP32 k_scales)
//       weights  : [M, 32] float32
//   - MXFP4 (LAOYAO_DSA_MXFP4=1):
//       q        : [M, 32, 64]  uint8 packed E2M1FN (lo=even, hi=odd; 16B aligned)
//       k        : [N, 64]      uint8 packed E2M1FN (16B aligned)
//       k_scales : [N]          int32 (UE8M0x4 group-32)
//       q_scales : [M, 32]      int32 (UE8M0x4 group-32)
//       weights  : [M, 32]      float32
//       MMA      : tcgen05.mma.kind::mxf4.block_scale.scale_vec::2X (SW64, 2x K=64 per D=128)
//
// Architecture (General across dynamic M >= 0, N >= 0, 100% CUDA Graph safe, 0 spills):
//   1. Adaptive Wave-Optimal Split-N (`choose_kv_splits` in {1, 2, 3, 4}):
//      - Splits K only when `ceil(M/6) < sm_count` (small-M regime where SMs sit idle) so
//        `ceil(M/6) * S <= sm_count` remains a single wave with full 6-row Tensor Core & L2 reuse,
//        then merges `<= S * top_k` already-ordered `(key, rel_idx)` pairs in a 1-pass
//        register-resident 512-thread `merge_splits_topk_kernel` (100% exact under `(val DESC, rel_idx ASC)`!).
//      - When `S == 1`, uses Balanced Full-6 + Dynamic-Tail row partitioning (`b_rows in 1..6`,
//        dynamic `tcgen05.mma` `N = b_rows * 32`, 1-row/WG for `b_rows <= 3`, 2-rows/WG for `4..6`).
//   2. Double-Buffered Q (`kQStages = 2`) + Compact Unified SMEM (`kKVStages = 6` FP8 / `10` MXFP4):
//      - Prefetches next wave's Q/weights/q_scales while current wave executes, leaving >= 47 KiB
//        (FP8) / 84 KiB (MXFP4) L1 cache for candidate slabs.
//   3. Zero-Global-Write SMEM-Sampled Short-N Regime (`kShortSample = (max_split_tiles <= 128)`):
//      - Loop 1 (`min(T, 8)` tiles = 1024 samples/row) stores both rows directly in the existing
//        `8 KiB` `s.hist[2048]` (ZERO global writes, ZERO extra SMEM), computes `tau` in SMEM,
//        and emits only survivors directly to L1/L2 slab.
//   4. Software-Pipelined `tcgen05.ld` <-> Uniform `VOTEU.ANY` Candidate Append:
//      - Overlaps tile `r-1`'s filter/ballot/popc/predicated `STG.E.64` + tile `r`'s `k_scales`
//        load directly inside tile `r`'s asynchronous `tcgen05.ld.32x32b.x64` latency shadow
//        with both rows' weights register-resident (`hw[2][32]`), feeding a 2048-bin fused-pass
//        `select_cand_128` (`STACK:0 LOCAL:0`).

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_DSA_MXFP4
#error "LAOYAO_DSA_MXFP4 must be defined (0 for fp8_e4m3, 1 for mxfp4)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kIsMxfp4 = (LAOYAO_DSA_MXFP4 != 0);

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

constexpr uint32_t kNumHeads = 32u;
constexpr uint32_t kMaxQBlk = 6u;
constexpr uint32_t kNumEpiWgs = 3u;
constexpr uint32_t kMaxMmaN = kMaxQBlk * kNumHeads;  // 192
constexpr uint32_t kRowBytes = kIsMxfp4 ? 64u : 128u;
constexpr uint32_t kKTile = 128u;
constexpr uint32_t kShortMaxTiles = 128u;            // <= 16,384 keys per split -> SMEM-sampled S=8
constexpr uint32_t kWarpCandCap = 2048u;             // 2048 private uint2(val_bits, rel_idx) slots/warp
constexpr uint32_t kRowCandCap = 4u * kWarpCandCap;  // 8192 candidate pairs = 64 KiB/row
constexpr uint32_t kSlabU32PerRow = 2u * kRowCandCap;// 16384 u32 = 64 KiB/row
constexpr uint32_t kTmemCols = 512u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kSmemBudget = 227u * 1024u;

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

inline uint32_t choose_kv_splits(uint32_t M, uint32_t N, uint32_t top_k, uint32_t sm_count) {
  if (M == 0u || N == 0u || top_k == 0u || top_k > 2048u || sm_count == 0u) return 1u;
  const uint32_t t_total = (N + kKTile - 1u) / kKTile;
  const uint32_t q_blocks = (M + kMaxQBlk - 1u) / kMaxQBlk;
  if (q_blocks >= sm_count) return 1u;
  uint32_t s = std::min(4u, sm_count / q_blocks);
  while (s > 1u && t_total < s * 64u) --s;
  return s;
}

inline uint64_t compute_workspace_bytes(
    uint32_t M, uint32_t grid_ctas, uint32_t slab_rows_per_cta, uint32_t kv_splits, uint32_t top_k) {
  const uint64_t slab_bytes =
      align_up_256(uint64_t(grid_ctas) * slab_rows_per_cta * kSlabU32PerRow * sizeof(uint32_t));
  if (kv_splits <= 1u) return slab_bytes + 256ull;
  const uint64_t split_out_bytes = align_up_256(uint64_t(M) * kv_splits * top_k * sizeof(uint2));
  const uint64_t split_cnt_bytes = align_up_256(uint64_t(M) * kv_splits * sizeof(uint32_t));
  return slab_bytes + split_out_bytes + split_cnt_bytes + 256ull;
}

struct FusedMqaParams {
  const uint32_t* k_scales_u32;
  const float* k_scales_f32;
  const uint32_t* q_scales_u32;
  const float* weights;
  const int32_t* cu_ks;
  const int32_t* cu_ke;
  int32_t* out;
  uint2* slab;
  uint2* split_out;
  uint32_t* split_cnt;

  uint32_t M;
  uint32_t N;
  uint32_t top_k;
  uint32_t kv_splits;
  uint32_t num_q_blocks;
  uint32_t w_full;
  uint32_t m_full;
  uint32_t g_tail;
  uint32_t q_tail;
  uint32_t rem_tail;
  uint32_t slab_rows_per_cta;
  uint8_t has_q_scales;
};

struct alignas(16) WgMatch {
  uint32_t bin;
  uint32_t above;
  uint32_t eq;
  uint32_t pad;
};

struct alignas(128) WgSelBase {
  uint32_t hist[2048u];      // 8 KiB: 1024/2048-bin hist | 2x1024 SMEM samples | coalesced output staging
  uint32_t tie_keys[128u];   // 512 B: bitonic tie-sort keys for eq <= 128
  uint32_t tie_buf[128u];    // 512 B: bitonic tie-sort rel indices for eq <= 128
  uint32_t warp_sum[4u];
  uint32_t warp_min[4u];
  uint32_t warp_cnt[2u][4u];
  uint32_t warp_aux[2u][4u];
  uint32_t meta[16u];        // 64 B: per-WG block/ring metadata (ZERO caller register spills!)
  WgMatch match;
  uint32_t gt_cnt;
  uint32_t tie_cnt;
  uint32_t exact_gt_off;
  uint32_t exact_eq_off;
};

struct alignas(1024) UnifiedSmem {
  static constexpr uint32_t kQStages = 2u;
  static constexpr uint32_t kKVStages = kIsMxfp4 ? 10u : 6u;
  static constexpr uint32_t kQBytes = kMaxMmaN * kRowBytes;
  static constexpr uint32_t kSfQChunks = 2u;
  static constexpr uint32_t kTmemSfKBase = 2u * kMaxMmaN;  // 384
  static constexpr uint32_t kTmemSfQBase = kTmemSfKBase + kKVStages * 4u;
  static_assert(kTmemSfQBase + kQStages * kSfQChunks * 4u <= kTmemCols, "UnifiedSmem TMEM budget exceeded");

  uint8_t q[kQStages][kQBytes];
  uint8_t kv[kKVStages][kKTile * kRowBytes];
  alignas(128) float weights[kQStages][kMaxQBlk][kNumHeads];
  alignas(128) uint8_t sf_q[kQStages][kSfQChunks][512u];
  alignas(128) uint8_t sf_unit[512u];
  alignas(128) uint8_t sf_k[kKVStages][512u];

  WgSelBase sel[kNumEpiWgs];

  alignas(64) uint64_t q_full[kQStages];
  uint64_t q_empty[kQStages];
  uint64_t q_done[kQStages];
  uint64_t k_full[kKVStages];
  uint64_t k_empty[kKVStages];
  uint64_t acc_full[2u];
  uint64_t acc_empty[2u];
  uint64_t drain_bar;
  uint32_t tmem_base;
  uint32_t need_exact[kQStages];
};

static_assert(sizeof(UnifiedSmem) + 1024u <= kSmemBudget, "UnifiedSmem exceeds 227 KiB budget");

// ---------------------------------------------------------------------------
// SM100 / SM103 Device Primitives (guarded so host pass has 0 unused warnings)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

constexpr uint32_t kEpiWarps = kNumEpiWgs * 4u;
constexpr uint32_t kShortSampleTiles = 8u;
constexpr uint32_t kLongSampleTiles = 16u;
constexpr uint32_t kUnitUe8m0x4 = 0x7F7F7F7Fu;
constexpr uint32_t kKBoxTx = kKTile * kRowBytes;

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint32_t f32_bits_to_ordered(uint32_t bits) {
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u || bits == 0xFF800000u) return 0u;
  if (bits == 0x80000000u) bits = 0u;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t f32_to_ordered(float x) {
  uint32_t bits;
  asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(x));
  return f32_bits_to_ordered(bits);
}

__device__ __forceinline__ float ordered_to_f32(uint32_t key) {
  const uint32_t bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane, uint32_t v) {
#pragma unroll
  for (uint32_t d = 1u; d < 32u; d <<= 1u) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, d);
    if (lane >= d) v += up;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum(uint32_t v) {
  return __reduce_add_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ uint32_t warp_reduce_min(uint32_t v) {
  return __reduce_min_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ uint32_t warp_reduce_max(uint32_t v) {
  return __reduce_max_sync(0xFFFFFFFFu, v);
}

// Uniform-datapath Phase-B tile stepper: advances `k_cur` directly by `kKTile` (ZERO vector IMAD!).
struct PhaseBStepper {
  uint32_t k_cur;
  uint32_t t_mod;
  uint32_t step;
  uint32_t k_s_end;

  __device__ __forceinline__ PhaseBStepper(uint32_t block_ks, uint32_t S_tiles, uint32_t st) {
    const uint32_t bks = __shfl_sync(0xFFFFFFFFu, block_ks, 0);
    const uint32_t s_u = __shfl_sync(0xFFFFFFFFu, S_tiles, 0);
    const uint32_t st_u = __shfl_sync(0xFFFFFFFFu, st, 0);
    k_cur = bks + ((st_u == 1u) ? s_u : 1u) * kKTile;
    t_mod = 1u;
    step = st_u;
    k_s_end = bks + s_u * st_u * kKTile;
  }

  __device__ __forceinline__ uint32_t next_k0() {
    const uint32_t cur = k_cur;
    k_cur += kKTile;
    ++t_mod;
    if (t_mod == step && k_cur < k_s_end) {
      k_cur += kKTile;
      t_mod = 1u;
    }
    return cur;
  }
};

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t get_lane_id() {
  uint32_t lane;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

__device__ __forceinline__ uint32_t get_lanemask_lt() {
  uint32_t mask;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(mask));
  return mask;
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
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra WAIT_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ uint2 ld_global_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_u2_pred(bool p, uint2* ptr, uint32_t a, uint32_t b) {
  asm volatile(
      "{\n\t"
      ".reg .pred qp;\n\t"
      "setp.ne.u32 qp, %0, 0;\n\t"
      "@qp st.global.v2.u32 [%1], {%2, %3};\n\t"
      "}"
      ::"r"(static_cast<uint32_t>(p)), "l"(ptr), "r"(a), "r"(b)
      : "memory");
}

// Uniform warp-skip (`VOTEU.ANY` + `BRA.U`) + branchless predicated `STG.E.64` (ZERO BSSY/BSYNC/spills!).
// Skips XU-pipe `POPC` and LSU traffic completely when a warp has 0 hits, and keeps `cnt` uniform!
__device__ __forceinline__ void append_cand_uniform(
    bool hit, float val, uint32_t rel, uint32_t& cnt, uint2* g_dst, uint32_t lmask) {
  if (__any_sync(0xFFFFFFFFu, hit)) {
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, hit);
    const uint32_t pos = cnt + static_cast<uint32_t>(__popc(m & lmask));
    st_global_u2_pred(hit && (pos < kWarpCandCap), g_dst + pos, __float_as_uint(val), rel);
    cnt += __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(__popc(m)), 0);
  }
}

__device__ __forceinline__ void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void add2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}

__device__ __forceinline__ void fma2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
}

__device__ __forceinline__ void load_hw_one(const float* w_src, float (&hw)[kNumHeads]) {
#pragma unroll
  for (uint32_t j = 0u; j < kNumHeads; j += 4u) {
    const float4 v0 = *reinterpret_cast<const float4*>(w_src + j);
    hw[j + 0u] = v0.x; hw[j + 1u] = v0.y; hw[j + 2u] = v0.z; hw[j + 3u] = v0.w;
  }
}

__device__ __forceinline__ void load_hw_pair(
    const float* w_src0, const float* w_src1, float (&hw)[2][kNumHeads]) {
#pragma unroll
  for (uint32_t j = 0u; j < kNumHeads; j += 4u) {
    const float4 v0 = *reinterpret_cast<const float4*>(w_src0 + j);
    hw[0][j + 0u] = v0.x; hw[0][j + 1u] = v0.y; hw[0][j + 2u] = v0.z; hw[0][j + 3u] = v0.w;
    const float4 v1 = *reinterpret_cast<const float4*>(w_src1 + j);
    hw[1][j + 0u] = v1.x; hw[1][j + 1u] = v1.y; hw[1][j + 2u] = v1.z; hw[1][j + 3u] = v1.w;
  }
}

__device__ __forceinline__ float reduce_heads_32_reg(const float (&s)[32], const float (&hw)[32]) {
  float sum0_x = 0.0f, sum0_y = 0.0f;
  float sum1_x = 0.0f, sum1_y = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 32u; j += 4u) {
    float r0, r1, r2, r3;
    add2_rn(s[j + 0u], s[j + 1u], fabsf(s[j + 0u]), fabsf(s[j + 1u]), r0, r1);
    add2_rn(s[j + 2u], s[j + 3u], fabsf(s[j + 2u]), fabsf(s[j + 3u]), r2, r3);
    fma2_rn(r0, r1, hw[j + 0u], hw[j + 1u], sum0_x, sum0_y);
    fma2_rn(r2, r3, hw[j + 2u], hw[j + 3u], sum1_x, sum1_y);
  }
  float out_x, out_y;
  add2_rn(sum0_x, sum0_y, sum1_x, sum1_y, out_x, out_y);
  return out_x + out_y;
}

__device__ __forceinline__ float reduce_heads_32_smem(const float (&s)[32], const float* hw_smem) {
  float sum0_x = 0.0f, sum0_y = 0.0f;
  float sum1_x = 0.0f, sum1_y = 0.0f;
#pragma unroll
  for (uint32_t j = 0u; j < 32u; j += 4u) {
    const float4 hw = *reinterpret_cast<const float4*>(hw_smem + j);
    float r0, r1, r2, r3;
    add2_rn(s[j + 0u], s[j + 1u], fabsf(s[j + 0u]), fabsf(s[j + 1u]), r0, r1);
    add2_rn(s[j + 2u], s[j + 3u], fabsf(s[j + 2u]), fabsf(s[j + 3u]), r2, r3);
    fma2_rn(r0, r1, hw.x, hw.y, sum0_x, sum0_y);
    fma2_rn(r2, r3, hw.z, hw.w, sum1_x, sum1_y);
  }
  float out_x, out_y;
  add2_rn(sum0_x, sum0_y, sum1_x, sum1_y, out_x, out_y);
  return out_x + out_y;
}

struct TCGen05 {
  __device__ __forceinline__ static uint64_t make_smem_desc(
      uint32_t layout_type, const void* smem, uint32_t sbo_bytes) {
    const uint64_t addr = static_cast<uint64_t>((to_shared(smem) & 0x3FFFFu) >> 4);
    const uint64_t sbo = static_cast<uint64_t>(sbo_bytes >> 4) << 32;
    const uint64_t ver = uint64_t(1u) << 46;
    const uint64_t lay = static_cast<uint64_t>(layout_type & 7u) << 61;
    return addr | sbo | ver | lay;
  }

  __device__ __forceinline__ static uint64_t make_sw128_desc(const void* smem) {
    return make_smem_desc(2u, smem, 1024u);
  }

  __device__ __forceinline__ static uint64_t make_sw64_desc(const void* smem) {
    return make_smem_desc(4u, smem, 512u);
  }

  __device__ __forceinline__ static uint64_t make_sf_desc(const void* smem) {
    return make_smem_desc(0u, smem, 128u);
  }

  __device__ __forceinline__ static constexpr uint32_t idesc_f8f6f4(uint32_t N) {
    return (1u << 4) | ((N >> 3) << 17) | (8u << 24);
  }

  __device__ __forceinline__ static constexpr uint32_t idesc_mxf8(uint32_t N, uint32_t kb) {
    return ((N >> 3) << 17) | (1u << 23) | (8u << 24) | (kb << 29) | (kb << 4);
  }

  __device__ __forceinline__ static constexpr uint32_t idesc_mxf4(uint32_t N, uint32_t kb) {
    const uint32_t sf = 2u * kb;
    return (1u << 7) | (1u << 10) | ((N >> 3) << 17) | (1u << 23) | (8u << 24) | (sf << 29) | (sf << 4);
  }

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

  __device__ __forceinline__ static void mma_f8f6f4_ss(
      uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void mma_mxf8_ss(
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

  __device__ __forceinline__ static void mma_mxf4_ss(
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
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}"
        ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(taddr_sfa), "r"(taddr_sfb), "r"(accumulate)
        : "memory");
  }

  __device__ __forceinline__ static void ld_32x32b_x32(uint32_t taddr, uint32_t* r) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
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
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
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
};

template <uint32_t N>
struct Ring {
  uint32_t stage = 0u;
  uint32_t phase = 0u;

  __device__ __forceinline__ void advance() {
    if (++stage == N) {
      stage = 0u;
      phase ^= 1u;
    }
  }
};

template <bool kScaleF32>
__device__ __forceinline__ void issue_mma_d128(
    uint32_t taddr_d, uint64_t a0, uint64_t b0, uint32_t tmem_sf_a, uint32_t tmem_sf_b, uint32_t mma_n) {
  if constexpr (kIsMxfp4) {
#pragma unroll
    for (uint32_t kb = 0u; kb < 2u; ++kb) {
      TCGen05::mma_mxf4_ss(
          taddr_d,
          a0 + ((kb * 32u) >> 4),
          b0 + ((kb * 32u) >> 4),
          TCGen05::idesc_mxf4(mma_n, kb),
          tmem_sf_a,
          tmem_sf_b,
          kb);
    }
  } else if constexpr (!kScaleF32) {
#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
      TCGen05::mma_mxf8_ss(
          taddr_d,
          a0 + ((kb * 32u) >> 4),
          b0 + ((kb * 32u) >> 4),
          TCGen05::idesc_mxf8(mma_n, kb),
          tmem_sf_a,
          tmem_sf_b,
          (kb != 0u) ? 1u : 0u);
    }
  } else {
    const uint32_t idesc = TCGen05::idesc_f8f6f4(mma_n);
#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
      TCGen05::mma_f8f6f4_ss(
          taddr_d,
          a0 + ((kb * 32u) >> 4),
          b0 + ((kb * 32u) >> 4),
          idesc,
          (kb != 0u) ? 1u : 0u);
    }
  }
}

// ---------------------------------------------------------------------------
// Per-WG 128-Thread Radix & Bitonic Primitives
// ---------------------------------------------------------------------------

template <uint32_t kBins>
__device__ __forceinline__ void zero_hist_128(uint32_t* hist, uint32_t tid_wg) {
  static_assert(kBins % 512u == 0u, "kBins must be multiple of 512");
  uint4* h4 = reinterpret_cast<uint4*>(hist);
  constexpr uint32_t kVecs = kBins / 512u;
#pragma unroll
  for (uint32_t i = 0u; i < kVecs; ++i) {
    h4[i * 128u + tid_wg] = make_uint4(0u, 0u, 0u, 0u);
  }
}

template <uint32_t kBins>
__device__ __forceinline__ void find_threshold_bin_128(
    const uint32_t* hist, uint32_t* warp_sum, uint32_t target, WgMatch& out_match, uint32_t tid_wg, uint32_t bar_id) {
  static_assert(kBins % 512u == 0u, "kBins must be multiple of 512");
  constexpr uint32_t kPer = kBins / 128u;
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t base = tid_wg * kPer;

  uint32_t cs[kPer];
  uint32_t local_sum = 0u;
  const uint4* h4 = reinterpret_cast<const uint4*>(hist + base);
#pragma unroll
  for (uint32_t i = 0u; i < kPer / 4u; ++i) {
    const uint4 v = h4[i];
    cs[i * 4u + 0u] = v.x; cs[i * 4u + 1u] = v.y; cs[i * 4u + 2u] = v.z; cs[i * 4u + 3u] = v.w;
    local_sum += v.x + v.y + v.z + v.w;
  }
  const uint32_t w_incl = warp_inclusive_sum(lane, local_sum);
  if (lane == 31u) warp_sum[w] = w_incl;
  bar_sync(bar_id, 128u);

  const uint32_t total = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
  uint32_t bw = 0u;
  if (w > 0u) bw += warp_sum[0];
  if (w > 1u) bw += warp_sum[1];
  if (w > 2u) bw += warp_sum[2];

  uint32_t above = total - (bw + w_incl);
  if (above < target && above + local_sum >= target) {
#pragma unroll
    for (int i = static_cast<int>(kPer) - 1; i >= 0; --i) {
      const uint32_t c = cs[i];
      if (above + c >= target) {
        out_match = WgMatch{base + static_cast<uint32_t>(i), above, c, 0u};
        break;
      }
      above += c;
    }
  }
  bar_sync(bar_id, 128u);
}

template <typename T>
__device__ __forceinline__ void emit_val(
    bool hit, T val, uint32_t& out_cnt, T* dst, uint32_t lane, uint32_t lmask) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
  if (mask != 0u) {
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(&out_cnt, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (hit) dst[base + static_cast<uint32_t>(__popc(mask & lmask))] = val;
  }
}

__device__ __forceinline__ void emit_i32_128(
    bool hit, int32_t idx_v, uint32_t& out_cnt, int32_t* dst, uint32_t lane, uint32_t lmask) {
  emit_val(hit, idx_v, out_cnt, dst, lane, lmask);
}

__device__ __forceinline__ void emit_u2_128(
    bool hit, uint32_t ok_v, uint32_t idx_v, uint32_t& out_cnt, uint2* dst, uint32_t lane, uint32_t lmask) {
  emit_val(hit, make_uint2(ok_v, idx_v), out_cnt, dst, lane, lmask);
}

__device__ __forceinline__ void writeout_stage_128(
    const int32_t* sh_out, int32_t* out_row, uint32_t top_k, uint32_t tid_wg, uint32_t bar_id) {
  if (((top_k & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
    const uint32_t n4 = top_k >> 2;
    const int4* src4 = reinterpret_cast<const int4*>(sh_out);
    int4* dst4 = reinterpret_cast<int4*>(out_row);
    for (uint32_t i = tid_wg; i < n4; i += 128u) dst4[i] = src4[i];
  } else {
    for (uint32_t i = tid_wg; i < top_k; i += 128u) out_row[i] = sh_out[i];
  }
  bar_sync(bar_id, 128u);
}

template <bool kWholeCta>
__device__ __forceinline__ void sync_scope(uint32_t bar_id) {
  if constexpr (kWholeCta) {
    __syncthreads();
  } else {
    bar_sync(bar_id, 128u);
  }
}

template <bool kWholeCta>
__device__ __forceinline__ void bitonic_sort_kv(
    uint32_t* tie_keys, uint32_t* tie_buf, uint32_t nt, uint32_t rem0, uint32_t tid_s, uint32_t bar_id = 0u) {
  const uint32_t lane = tid_s & 31u;
  const uint32_t w = tid_s >> 5;
  if (nt <= 32u) {
    if (w == 0u) {
      uint32_t ak = (lane < nt) ? tie_keys[lane] : 0u;
      uint32_t ai = (lane < nt) ? tie_buf[lane] : 0xFFFFFFFFu;
#pragma unroll
      for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
          const uint32_t bk = __shfl_xor_sync(0xFFFFFFFFu, ak, j);
          const uint32_t bi = __shfl_xor_sync(0xFFFFFFFFu, ai, j);
          const bool asc_pair = ((lane & j) == 0u) == ((lane & k) == 0u);
          const bool ak_after_bk = (ak < bk) || (ak == bk && ai > bi);
          const bool swap = asc_pair ? ak_after_bk : (!ak_after_bk && (ak != bk || ai != bi));
          if (swap) { ak = bk; ai = bi; }
        }
      }
      if (lane < rem0) {
        tie_keys[lane] = ak;
        tie_buf[lane] = ai;
      }
    }
    sync_scope<kWholeCta>(bar_id);
  } else {
    const uint32_t sn = (nt <= 64u) ? 64u : 128u;
    if (tid_s >= nt && tid_s < sn) {
      tie_keys[tid_s] = 0u;
      tie_buf[tid_s] = 0xFFFFFFFFu;
    }
    sync_scope<kWholeCta>(bar_id);
    for (uint32_t k = 2u; k <= sn; k <<= 1u) {
      for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
        if (tid_s < sn) {
          const uint32_t ixj = tid_s ^ j;
          if (ixj > tid_s) {
            const uint32_t ak = tie_keys[tid_s], bk = tie_keys[ixj];
            const uint32_t ai = tie_buf[tid_s], bi = tie_buf[ixj];
            const bool after = (ak < bk) || (ak == bk && ai > bi);
            if (after == ((tid_s & k) == 0u)) {
              tie_keys[tid_s] = bk; tie_keys[ixj] = ak;
              tie_buf[tid_s] = bi; tie_buf[ixj] = ai;
            }
          }
        }
        sync_scope<kWholeCta>(bar_id);
      }
    }
  }
}

template <bool kWholeCta>
__device__ __forceinline__ void bitonic_sort_idx(
    uint32_t* tie_buf, uint32_t nt, uint32_t tid_s, uint32_t bar_id = 0u) {
  uint32_t sn = 1u;
  while (sn < nt) sn <<= 1u;
  if (tid_s >= nt && tid_s < sn) tie_buf[tid_s] = 0xFFFFFFFFu;
  sync_scope<kWholeCta>(bar_id);
  for (uint32_t k = 2u; k <= sn; k <<= 1u) {
    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
      if (tid_s < sn) {
        const uint32_t ixj = tid_s ^ j;
        if (ixj > tid_s) {
          const uint32_t a = tie_buf[tid_s], b = tie_buf[ixj];
          if ((a > b) == ((tid_s & k) == 0u)) { tie_buf[tid_s] = b; tie_buf[ixj] = a; }
        }
      }
      sync_scope<kWholeCta>(bar_id);
    }
  }
}

// ---------------------------------------------------------------------------
// Tau Estimation Helpers (Short-N SMEM-Sampled S=8 & Long-N Global-Sampled S=16)
// ---------------------------------------------------------------------------

struct TauResult {
  uint32_t new_cnt;
  float tau_f;
};

// Short-N SMEM-sampled tau computation (`S_tiles <= 8`, ZERO global reads, 7 args -> `STACK:0`!).
// Reads `s.hist[is_r1 * 1024 + u * 128 + tid_wg]` into registers first so `s.hist[0..1023]` can be
// reused for the 1024-bin histogram while keeping `s.hist[1024..2047]` (row 1) 100% intact!
__device__ __noinline__ TauResult compute_tau_from_smem_128(
    uint2* w_cand,
    uint32_t row_flags,
    uint32_t top_k,
    uint32_t vmask,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = get_lanemask_lt();
  const float neg_inf = __uint_as_float(0xFF800000u);
  const uint32_t T = s.meta[7];
  const uint32_t S_tiles = (T < kShortSampleTiles) ? T : kShortSampleTiles;
  const uint32_t step = T / S_tiles;
  const uint32_t block_ks = s.meta[6];
  const bool is_r1 = (row_flags & 1u) != 0u;
  const uint32_t my_ks = is_r1 ? s.meta[3] : s.meta[2];
  const uint32_t row_len = is_r1 ? s.meta[5] : s.meta[4];
  const bool no_loop2 = (T <= kShortSampleTiles);
  const uint32_t* const hist_src = s.hist + (((row_flags & 2u) != 0u) ? 1024u : 0u);

  uint32_t r_raw[kShortSampleTiles];
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  uint32_t w_min_pos = 0xFFFFFFFFu;
  uint32_t w_pos_cnt = 0u;
  uint32_t my_scnt = 0u;

#pragma unroll
  for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
    if (u < S_tiles && ((vmask >> u) & 1u) != 0u) {
      const uint32_t rb = hist_src[u * kKTile + tid_wg];
      r_raw[u] = rb;
      const uint32_t ok = f32_bits_to_ordered(rb);
      ++my_scnt;
      if (ok < w_min) w_min = ok;
      if (ok > w_max) w_max = ok;
      if (ok >= 0x80000000u) {
        ++w_pos_cnt;
        if (ok < w_min_pos) w_min_pos = ok;
      }
    } else {
      r_raw[u] = 0u;
    }
  }
  bar_sync(bar_id, 128u);  // all 128 threads finished reading `hist_src`!

  const uint32_t w_scnt = warp_reduce_sum(my_scnt);
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);
  w_min_pos = warp_reduce_min(w_min_pos);
  w_pos_cnt = warp_reduce_sum(w_pos_cnt);

  if (lane == 0u) {
    s.warp_cnt[0][w] = w_scnt;
    s.warp_min[w] = w_min;
    s.warp_sum[w] = w_max;
    s.warp_aux[0][w] = w_min_pos;
    s.warp_aux[1][w] = w_pos_cnt;
  }
  uint32_t* const hist = s.hist;  // ONLY touches `hist[0..1023]`, preserving `hist[1024..2047]`!
  zero_hist_128<1024u>(hist, tid_wg);
  bar_sync(bar_id, 128u);

  const uint32_t scnt = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];
  uint32_t g_min = s.warp_min[0], g_max = s.warp_sum[0];
  uint32_t g_min_pos = s.warp_aux[0][0], total_pos = s.warp_aux[1][0];
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_min[i] < g_min) g_min = s.warp_min[i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
    if (s.warp_aux[0][i] < g_min_pos) g_min_pos = s.warp_aux[0][i];
    total_pos += s.warp_aux[1][i];
  }

  bool keep_all = no_loop2 || (row_len <= top_k) || (scnt < 64u) || (g_min >= g_max);
  float tau_f = neg_inf;

  if (!keep_all) {
    const float p_sel = static_cast<float>(top_k) / static_cast<float>(row_len);
    const float mu = static_cast<float>(scnt) * p_sel;
    const float sd = sqrtf(mu * (1.0f - p_sel));
    uint32_t s_rank = static_cast<uint32_t>(mu + 5.0f * sd + 1.0f) + 3u;
    if (s_rank >= scnt || (uint64_t(s_rank) * uint64_t(row_len) + 512ull * scnt >= uint64_t(row_len) * uint64_t(scnt))) {
      keep_all = true;
    } else {
      if (uint64_t(s_rank) * uint64_t(row_len) > 5120ull * uint64_t(scnt)) {
        s_rank = static_cast<uint32_t>((5120ull * uint64_t(scnt)) / uint64_t(row_len));
      }
      if (s_rank < 1u) s_rank = 1u;

      const bool pos_only = (total_pos >= s_rank) && (g_min_pos < g_max);
      const uint32_t lo_key = pos_only ? g_min_pos : g_min;
      const uint32_t span = g_max - lo_key;
      const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
      const uint32_t shift0 = (bits > 10u) ? (bits - 10u) : 0u;

#pragma unroll
      for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
        if (u < S_tiles && ((vmask >> u) & 1u) != 0u) {
          const uint32_t ok = f32_bits_to_ordered(r_raw[u]);
          if (ok >= lo_key) atomicAdd(&hist[(ok - lo_key) >> shift0], 1u);
        }
      }
      bar_sync(bar_id, 128u);

      find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rank, s.match, tid_wg, bar_id);
      const uint32_t sb0 = s.match.bin;
      uint32_t tau_key = lo_key + (sb0 << shift0);

      if (bits > 26u && s.match.eq > 12u) {
        const uint32_t s_rem = s_rank - s.match.above;
        const uint32_t shift1 = (shift0 > 10u) ? (shift0 - 10u) : 0u;
        zero_hist_128<1024u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
#pragma unroll
        for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
          if (u < S_tiles && ((vmask >> u) & 1u) != 0u) {
            const uint32_t ok = f32_bits_to_ordered(r_raw[u]);
            if (ok >= lo_key) {
              const uint32_t d = ok - lo_key;
              if ((d >> shift0) == sb0) atomicAdd(&hist[(d - (sb0 << shift0)) >> shift1], 1u);
            }
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rem, s.match, tid_wg, bar_id);
        tau_key += (s.match.bin << shift1);
      }

      if (tau_key < 0x00800000u) {
        keep_all = true;
      } else {
        tau_f = ordered_to_f32(tau_key);
      }
    }
  }

  // Emit surviving sampled pairs directly into `w_cand` (ZERO global read-back!).
  uint32_t new_cnt = 0u;
  const uint32_t k_stride = step * kKTile;
  uint32_t k_cur = block_ks + tid_wg;
#pragma unroll
  for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
    if (u < S_tiles) {
      const bool valid = ((vmask >> u) & 1u) != 0u;
      const bool keep = valid && (keep_all || (__uint_as_float(r_raw[u]) >= tau_f));
      if (__any_sync(0xFFFFFFFFu, keep)) {
        const uint32_t mk = __ballot_sync(0xFFFFFFFFu, keep);
        const uint32_t pos = new_cnt + static_cast<uint32_t>(__popc(mk & lmask));
        st_global_u2_pred(keep && (pos < kWarpCandCap), w_cand + pos, r_raw[u], k_cur - my_ks);
        new_cnt += __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(__popc(mk)), 0);
      }
      k_cur += k_stride;
    }
  }
  return TauResult{new_cnt, tau_f};
}

// Long-N global-sampled tau + in-place compaction (`kLongSampleTiles = 16`, 0 spills!).
__device__ __noinline__ TauResult compute_tau_and_compact_128(
    uint2* w_cand,
    uint32_t my_cnt,
    uint32_t row_len,
    uint32_t top_k,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = get_lanemask_lt();
  const float neg_inf = __uint_as_float(0xFF800000u);

  if (lane == 0u) s.warp_cnt[0][w] = my_cnt;
  zero_hist_128<1024u>(s.hist, tid_wg);
  bar_sync(bar_id, 128u);

  const uint32_t scnt = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];

  if (row_len <= top_k || scnt < 64u || my_cnt > kLongSampleTiles * 32u) {
    return TauResult{my_cnt, neg_inf};
  }

  uint32_t r_raw[kLongSampleTiles];
  uint32_t r_rel[kLongSampleTiles];
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  uint32_t w_min_pos = 0xFFFFFFFFu;
  uint32_t w_pos_cnt = 0u;

#pragma unroll
  for (uint32_t c = 0u; c < kLongSampleTiles; ++c) {
    const uint32_t j = c * 32u + lane;
    if (j < my_cnt) {
      const uint2 cv = ld_global_u2(w_cand + j);
      r_raw[c] = cv.x;
      r_rel[c] = cv.y;
      const uint32_t ok = f32_bits_to_ordered(cv.x);
      if (ok < w_min) w_min = ok;
      if (ok > w_max) w_max = ok;
      if (ok >= 0x80000000u) {
        ++w_pos_cnt;
        if (ok < w_min_pos) w_min_pos = ok;
      }
    } else {
      r_raw[c] = 0u;
      r_rel[c] = 0u;
    }
  }
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);
  w_min_pos = warp_reduce_min(w_min_pos);
  w_pos_cnt = warp_reduce_sum(w_pos_cnt);

  if (lane == 0u) {
    s.warp_min[w] = w_min;
    s.warp_sum[w] = w_max;
    s.warp_aux[0][w] = w_min_pos;
    s.warp_aux[1][w] = w_pos_cnt;
  }
  bar_sync(bar_id, 128u);

  uint32_t g_min = s.warp_min[0], g_max = s.warp_sum[0];
  uint32_t g_min_pos = s.warp_aux[0][0], total_pos = s.warp_aux[1][0];
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_min[i] < g_min) g_min = s.warp_min[i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
    if (s.warp_aux[0][i] < g_min_pos) g_min_pos = s.warp_aux[0][i];
    total_pos += s.warp_aux[1][i];
  }

  if (g_min >= g_max) return TauResult{my_cnt, neg_inf};

  const float p_sel = static_cast<float>(top_k) / static_cast<float>(row_len);
  const float mu = static_cast<float>(scnt) * p_sel;
  const float sd = sqrtf(mu * (1.0f - p_sel));
  uint32_t s_rank = static_cast<uint32_t>(mu + 5.0f * sd + 1.0f) + 2u;
  if (s_rank >= scnt || (uint64_t(s_rank) * uint64_t(row_len) + 512ull * scnt >= uint64_t(row_len) * uint64_t(scnt))) {
    return TauResult{my_cnt, neg_inf};
  }
  if (uint64_t(s_rank) * uint64_t(row_len) > 6144ull * uint64_t(scnt)) {
    s_rank = static_cast<uint32_t>((6144ull * uint64_t(scnt)) / uint64_t(row_len));
  }
  if (s_rank < 1u) s_rank = 1u;

  const bool pos_only = (total_pos >= s_rank) && (g_min_pos < g_max);
  const uint32_t lo_key = pos_only ? g_min_pos : g_min;
  const uint32_t span = g_max - lo_key;
  const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
  const uint32_t shift0 = (bits > 10u) ? (bits - 10u) : 0u;

  uint32_t* const hist = s.hist;
#pragma unroll
  for (uint32_t c = 0u; c < kLongSampleTiles; ++c) {
    if (c * 32u + lane < my_cnt) {
      const uint32_t ok = f32_bits_to_ordered(r_raw[c]);
      if (ok >= lo_key) atomicAdd(&hist[(ok - lo_key) >> shift0], 1u);
    }
  }
  bar_sync(bar_id, 128u);

  find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rank, s.match, tid_wg, bar_id);
  const uint32_t sb0 = s.match.bin;
  uint32_t tau_key = lo_key + (sb0 << shift0);

  if (bits > 26u && s.match.eq > 1u) {
    const uint32_t s_rem = s_rank - s.match.above;
    const uint32_t shift1 = (shift0 > 10u) ? (shift0 - 10u) : 0u;
    zero_hist_128<1024u>(hist, tid_wg);
    bar_sync(bar_id, 128u);
#pragma unroll
    for (uint32_t c = 0u; c < kLongSampleTiles; ++c) {
      if (c * 32u + lane < my_cnt) {
        const uint32_t ok = f32_bits_to_ordered(r_raw[c]);
        if (ok >= lo_key) {
          const uint32_t d = ok - lo_key;
          if ((d >> shift0) == sb0) atomicAdd(&hist[(d - (sb0 << shift0)) >> shift1], 1u);
        }
      }
    }
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rem, s.match, tid_wg, bar_id);
    tau_key += (s.match.bin << shift1);
  }

  if (tau_key < 0x00800000u) return TauResult{my_cnt, neg_inf};
  const float tau_f = ordered_to_f32(tau_key);

  uint32_t new_cnt = 0u;
#pragma unroll
  for (uint32_t c = 0u; c < kLongSampleTiles; ++c) {
    const uint32_t j = c * 32u + lane;
    const bool keep = (j < my_cnt) && (__uint_as_float(r_raw[c]) >= tau_f);
    if (__any_sync(0xFFFFFFFFu, keep)) {
      const uint32_t mk = __ballot_sync(0xFFFFFFFFu, keep);
      const uint32_t pos = new_cnt + static_cast<uint32_t>(__popc(mk & lmask));
      st_global_u2_pred(keep, w_cand + pos, r_raw[c], r_rel[c]);
      new_cnt += __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(__popc(mk)), 0);
    }
  }
  return TauResult{new_cnt, tau_f};
}

// ---------------------------------------------------------------------------
// 0-Spill 1-Pass 2048-Bin Radix + Bitonic-b0 Exact Candidate Selector
//   kSplitOut = false : writes `top_k` `int32_t` indices into `out_row`.
//   kSplitOut = true  : writes `min(top_k, total_cand)` `uint2(ordered_key, rel_idx)` pairs
//                       into `split_out_row` and sets `*split_cnt_ptr`.
// ---------------------------------------------------------------------------

template <bool kSplitOut>
__device__ __noinline__ void select_cand_128(
    uint2* w_cand,
    uint32_t my_cnt,
    uint32_t top_k,
    int32_t* __restrict__ out_row,
    uint2* __restrict__ split_out_row,
    uint32_t* __restrict__ split_cnt_ptr,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  constexpr uint32_t kRegChunks = 32u;
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = get_lanemask_lt();
  uint32_t* const hist = s.hist;
  int32_t* const sh_out = reinterpret_cast<int32_t*>(s.hist);

  if (lane == 0u) s.warp_min[w] = my_cnt;
  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  const uint32_t c0 = s.warp_min[0], c1 = s.warp_min[1], c2 = s.warp_min[2], c3 = s.warp_min[3];
  const uint32_t total_cand = c0 + c1 + c2 + c3;
  const bool use_regs = (c0 <= kRegChunks * 32u) && (c1 <= kRegChunks * 32u) &&
                        (c2 <= kRegChunks * 32u) && (c3 <= kRegChunks * 32u);
  bar_sync(bar_id, 128u);

  if constexpr (kSplitOut) {
    if (tid_wg == 0u) *split_cnt_ptr = (total_cand < top_k) ? total_cand : top_k;
    if (total_cand <= top_k) {
      uint32_t w_out_pos = 0u;
      if (w > 0u) w_out_pos += c0;
      if (w > 1u) w_out_pos += c1;
      if (w > 2u) w_out_pos += c2;
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint2 cv = ld_global_u2(w_cand + j);
        split_out_row[w_out_pos + j] = make_uint2(f32_bits_to_ordered(cv.x), cv.y);
      }
      bar_sync(bar_id, 128u);
      return;
    }
  }

  if (use_regs) {
    uint32_t rk[kRegChunks];
    uint32_t ri[kRegChunks];
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      const uint32_t j = c * 32u + lane;
      if (j < my_cnt) {
        const uint2 cv = ld_global_u2(w_cand + j);
        rk[c] = cv.x;
        ri[c] = cv.y;
      } else {
        rk[c] = 0u;
        ri[c] = 0u;
      }
    }

    uint32_t w_min = 0xFFFFFFFFu;
    uint32_t w_max = 0u;
    uint32_t w_min_pos = 0xFFFFFFFFu;
    uint32_t w_pos_cnt = 0u;
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      if (c * 32u + lane < my_cnt) {
        const uint32_t ok = f32_bits_to_ordered(rk[c]);
        rk[c] = ok;
        if (ok < w_min) w_min = ok;
        if (ok > w_max) w_max = ok;
        if (ok >= 0x80000000u) {
          ++w_pos_cnt;
          if (ok < w_min_pos) w_min_pos = ok;
        }
      }
    }
    w_min = warp_reduce_min(w_min);
    w_max = warp_reduce_max(w_max);
    w_min_pos = warp_reduce_min(w_min_pos);
    w_pos_cnt = warp_reduce_sum(w_pos_cnt);

    if (lane == 0u) {
      s.warp_min[w] = w_min;
      s.warp_sum[w] = w_max;
      s.warp_aux[0][w] = w_min_pos;
      s.warp_aux[1][w] = w_pos_cnt;
    }
    bar_sync(bar_id, 128u);

    uint32_t g_min = s.warp_min[0], g_max = s.warp_sum[0];
    uint32_t g_min_pos = s.warp_aux[0][0], total_pos = s.warp_aux[1][0];
#pragma unroll
    for (uint32_t i = 1u; i < 4u; ++i) {
      if (s.warp_min[i] < g_min) g_min = s.warp_min[i];
      if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
      if (s.warp_aux[0][i] < g_min_pos) g_min_pos = s.warp_aux[0][i];
      total_pos += s.warp_aux[1][i];
    }
    bar_sync(bar_id, 128u);

    if (g_min < g_max && total_cand > top_k) {
      const bool pos_only = (total_pos >= top_k) && (g_min_pos < g_max);
      const uint32_t lo_key = pos_only ? g_min_pos : g_min;
      const uint32_t span = g_max - lo_key;
      const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
      const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        if (c * 32u + lane < my_cnt && rk[c] >= lo_key) {
          atomicAdd(&hist[(rk[c] - lo_key) >> shift0], 1u);
        }
      }
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);

      const uint32_t b0 = s.match.bin;
      const uint32_t above0 = s.match.above;
      const uint32_t eq0 = s.match.eq;
      const uint32_t rem0 = top_k - above0;

      if (eq0 == rem0 || eq0 <= 128u) {
        const bool take_b0_all = (eq0 == rem0);
        if (!take_b0_all) {
          if (tid_wg == 0u) s.tie_cnt = 0u;
          bar_sync(bar_id, 128u);
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            const bool in_b0 = (c * 32u + lane < my_cnt) && (rk[c] >= lo_key) && (((rk[c] - lo_key) >> shift0) == b0);
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, in_b0);
            if (mk != 0u) {
              uint32_t tb = 0u;
              if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
              tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
              if (in_b0) {
                const uint32_t p = tb + static_cast<uint32_t>(__popc(mk & lmask));
                s.tie_keys[p] = rk[c];
                s.tie_buf[p] = ri[c];
              }
            }
          }
          bar_sync(bar_id, 128u);
          bitonic_sort_kv<false>(s.tie_keys, s.tie_buf, s.tie_cnt, rem0, tid_wg, bar_id);
        }

        const bool skip_hi = !take_b0_all && (above0 == 0u);
        const uint32_t thresh_key = skip_hi ? 0u : (lo_key + ((take_b0_all ? b0 : (b0 + 1u)) << shift0));
        uint32_t w_hits = 0u;
        if (!skip_hi) {
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            const bool hit = (c * 32u + lane < my_cnt) && (rk[c] >= thresh_key);
            w_hits += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, hit)));
          }
        }
        if (lane == 0u) s.warp_sum[w] = w_hits;
        bar_sync(bar_id, 128u);

        uint32_t w_out_pos = 0u;
        if (w > 0u) w_out_pos += s.warp_sum[0];
        if (w > 1u) w_out_pos += s.warp_sum[1];
        if (w > 2u) w_out_pos += s.warp_sum[2];

        if constexpr (kSplitOut) {
          if (!skip_hi) {
#pragma unroll
            for (uint32_t c = 0u; c < kRegChunks; ++c) {
              const bool hit = (c * 32u + lane < my_cnt) && (rk[c] >= thresh_key);
              const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
              if (mk != 0u) {
                if (hit) {
                  split_out_row[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = make_uint2(rk[c], ri[c]);
                }
                w_out_pos += static_cast<uint32_t>(__popc(mk));
              }
            }
          }
          if (!take_b0_all && tid_wg < rem0) {
            split_out_row[above0 + tid_wg] = make_uint2(s.tie_keys[tid_wg], s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
        } else if (top_k <= 2048u) {
          if (!skip_hi) {
#pragma unroll
            for (uint32_t c = 0u; c < kRegChunks; ++c) {
              const bool hit = (c * 32u + lane < my_cnt) && (rk[c] >= thresh_key);
              const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
              if (mk != 0u) {
                if (hit) sh_out[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(ri[c]);
                w_out_pos += static_cast<uint32_t>(__popc(mk));
              }
            }
          }
          if (!take_b0_all && tid_wg < rem0) sh_out[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          bar_sync(bar_id, 128u);
          writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
        } else {
          if (!skip_hi) {
#pragma unroll
            for (uint32_t c = 0u; c < kRegChunks; ++c) {
              const bool hit = (c * 32u + lane < my_cnt) && (rk[c] >= thresh_key);
              const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
              if (mk != 0u) {
                if (hit) out_row[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(ri[c]);
                w_out_pos += static_cast<uint32_t>(__popc(mk));
              }
            }
          }
          if (!take_b0_all && tid_wg < rem0) out_row[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          bar_sync(bar_id, 128u);
        }
        return;
      }

      // Rare clustered-bin refinement (`eq0 > 128`, 11 + 11 + 10 = 32 bits):
      uint32_t total_gt = above0;
      uint32_t total_eq = eq0;
      uint32_t rem = rem0;
      uint32_t pivot = lo_key + (b0 << shift0);
      bool exact_ge = false;

      if (shift0 > 0u) {
        const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
        zero_hist_128<2048u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if (c * 32u + lane < my_cnt && rk[c] >= lo_key) {
            const uint32_t d = rk[c] - lo_key;
            if ((d >> shift0) == b0) atomicAdd(&hist[(d - (b0 << shift0)) >> shift1], 1u);
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
        const uint32_t b1 = s.match.bin;
        total_gt += s.match.above;
        total_eq = s.match.eq;
        rem -= s.match.above;
        pivot = lo_key + (b0 << shift0) + (b1 << shift1);
        exact_ge = (total_eq == rem);

        if (shift1 > 0u && !exact_ge) {
          zero_hist_128<1024u>(hist, tid_wg);
          bar_sync(bar_id, 128u);
          const uint32_t p22 = (b0 << 11) | b1;
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if (c * 32u + lane < my_cnt && rk[c] >= lo_key) {
              const uint32_t d = rk[c] - lo_key;
              if ((d >> shift1) == p22) atomicAdd(&hist[d - (p22 << shift1)], 1u);
            }
          }
          bar_sync(bar_id, 128u);
          find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
          pivot = lo_key + (p22 << shift1) + s.match.bin;
          total_gt += s.match.above;
          total_eq = s.match.eq;
        }
      }

      const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
      const bool take_all_ge = exact_ge || (need_ties == total_eq);
      const bool use_stage = (!kSplitOut) && (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

      uint32_t w_hits = 0u;
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const bool hit = (c * 32u + lane < my_cnt) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot));
        w_hits += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, hit)));
      }
      if (lane == 0u) s.warp_sum[w] = w_hits;
      bar_sync(bar_id, 128u);

      uint32_t w_out_pos = 0u;
      if (w > 0u) w_out_pos += s.warp_sum[0];
      if (w > 1u) w_out_pos += s.warp_sum[1];
      if (w > 2u) w_out_pos += s.warp_sum[2];

      if constexpr (kSplitOut) {
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool hit = (c * 32u + lane < my_cnt) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot));
          const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
          if (mk != 0u) {
            if (hit) split_out_row[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = make_uint2(rk[c], ri[c]);
            w_out_pos += static_cast<uint32_t>(__popc(mk));
          }
        }
      } else if (use_stage) {
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool hit = (c * 32u + lane < my_cnt) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot));
          const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
          if (mk != 0u) {
            if (hit) sh_out[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(ri[c]);
            w_out_pos += static_cast<uint32_t>(__popc(mk));
          }
        }
      } else {
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool hit = (c * 32u + lane < my_cnt) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot));
          const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
          if (mk != 0u) {
            if (hit) out_row[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(ri[c]);
            w_out_pos += static_cast<uint32_t>(__popc(mk));
          }
        }
      }
      bar_sync(bar_id, 128u);

      if (!take_all_ge && need_ties > 0u) {
        if (total_eq <= 128u) {
          if (tid_wg == 0u) s.tie_cnt = 0u;
          bar_sync(bar_id, 128u);
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            const bool is_t = (c * 32u + lane < my_cnt) && (rk[c] == pivot);
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, is_t);
            if (mk != 0u) {
              uint32_t tb = 0u;
              if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
              tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
              if (is_t) s.tie_buf[tb + static_cast<uint32_t>(__popc(mk & lmask))] = ri[c];
            }
          }
          bar_sync(bar_id, 128u);
          bitonic_sort_idx<false>(s.tie_buf, s.tie_cnt, tid_wg, bar_id);
          if (tid_wg < need_ties) {
            if constexpr (kSplitOut) split_out_row[total_gt + tid_wg] = make_uint2(pivot, s.tie_buf[tid_wg]);
            else if (use_stage)      sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
            else                     out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
        } else {
          if (tid_wg == 0u) s.gt_cnt = total_gt;
          zero_hist_128<2048u>(hist, tid_wg);
          bar_sync(bar_id, 128u);
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if (c * 32u + lane < my_cnt && rk[c] == pivot) atomicAdd(&hist[(~ri[c]) >> 21], 1u);
          }
          bar_sync(bar_id, 128u);
          find_threshold_bin_128<2048u>(hist, s.warp_sum, need_ties, s.match, tid_wg, bar_id);
          const uint32_t ib0 = s.match.bin;
          uint32_t irem = need_ties - s.match.above;
          uint32_t inv_piv = ib0 << 21;
          if (s.match.eq != irem) {
            zero_hist_128<2048u>(hist, tid_wg);
            bar_sync(bar_id, 128u);
#pragma unroll
            for (uint32_t c = 0u; c < kRegChunks; ++c) {
              if (c * 32u + lane < my_cnt && rk[c] == pivot) {
                const uint32_t ik = ~ri[c];
                if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
              }
            }
            bar_sync(bar_id, 128u);
            find_threshold_bin_128<2048u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
            const uint32_t ib1 = s.match.bin;
            irem -= s.match.above;
            inv_piv = (ib0 << 21) | (ib1 << 10);
            if (s.match.eq != irem) {
              zero_hist_128<1024u>(hist, tid_wg);
              bar_sync(bar_id, 128u);
              const uint32_t ip22 = (ib0 << 11) | ib1;
#pragma unroll
              for (uint32_t c = 0u; c < kRegChunks; ++c) {
                if (c * 32u + lane < my_cnt && rk[c] == pivot) {
                  const uint32_t ik = ~ri[c];
                  if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
                }
              }
              bar_sync(bar_id, 128u);
              find_threshold_bin_128<1024u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
              inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
            }
          }
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            const bool hit = (c * 32u + lane < my_cnt) && (rk[c] == pivot) && ((~ri[c]) >= inv_piv);
            if constexpr (kSplitOut) emit_u2_128(hit, pivot, ri[c], s.gt_cnt, split_out_row, lane, lmask);
            else                     emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
          }
          bar_sync(bar_id, 128u);
        }
      }

      if constexpr (!kSplitOut) {
        if (use_stage) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
      }
      return;
    }

    if (total_cand == top_k) {
      uint32_t w_out_pos = 0u;
      if (w > 0u) w_out_pos += c0;
      if (w > 1u) w_out_pos += c1;
      if (w > 2u) w_out_pos += c2;
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const uint32_t j = c * 32u + lane;
        if (j < my_cnt) {
          if constexpr (kSplitOut) split_out_row[w_out_pos + j] = make_uint2(rk[c], ri[c]);
          else                     out_row[w_out_pos + j] = static_cast<int32_t>(ri[c]);
        }
      }
      bar_sync(bar_id, 128u);
    } else {
      // All keys identical (`g_min == g_max`), tie-break by smallest `rel_idx` (`~ri`).
      if (tid_wg == 0u) s.gt_cnt = 0u;
      bar_sync(bar_id, 128u);
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        if (c * 32u + lane < my_cnt) atomicAdd(&hist[(~ri[c]) >> 21], 1u);
      }
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);
      const uint32_t ib0 = s.match.bin;
      uint32_t irem = top_k - s.match.above;
      uint32_t inv_piv = ib0 << 21;
      if (s.match.eq != irem) {
        zero_hist_128<2048u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if (c * 32u + lane < my_cnt) {
            const uint32_t ik = ~ri[c];
            if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<2048u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
        const uint32_t ib1 = s.match.bin;
        irem -= s.match.above;
        inv_piv = (ib0 << 21) | (ib1 << 10);
        if (s.match.eq != irem) {
          zero_hist_128<1024u>(hist, tid_wg);
          bar_sync(bar_id, 128u);
          const uint32_t ip22 = (ib0 << 11) | ib1;
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if (c * 32u + lane < my_cnt) {
              const uint32_t ik = ~ri[c];
              if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
            }
          }
          bar_sync(bar_id, 128u);
          find_threshold_bin_128<1024u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
          inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
        }
      }
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const bool hit = (c * 32u + lane < my_cnt) && ((~ri[c]) >= inv_piv);
        if constexpr (kSplitOut) emit_u2_128(hit, g_min, ri[c], s.gt_cnt, split_out_row, lane, lmask);
        else                     emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
      }
      bar_sync(bar_id, 128u);
    }
    return;
  }

  // Coherent streaming fallback when any warp has `1024 < my_cnt <= 2048` (with 1-pass bitonic-b0!):
  const uint32_t my_chunks = (my_cnt + 31u) >> 5;
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  uint32_t w_min_pos = 0xFFFFFFFFu;
  uint32_t w_pos_cnt = 0u;
  for (uint32_t j = lane; j < my_cnt; j += 32u) {
    const uint2 cv = w_cand[j];
    const uint32_t ok = f32_bits_to_ordered(cv.x);
    w_cand[j] = make_uint2(ok, cv.y);
    if (ok < w_min) w_min = ok;
    if (ok > w_max) w_max = ok;
    if (ok >= 0x80000000u) {
      ++w_pos_cnt;
      if (ok < w_min_pos) w_min_pos = ok;
    }
  }
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);
  w_min_pos = warp_reduce_min(w_min_pos);
  w_pos_cnt = warp_reduce_sum(w_pos_cnt);

  if (lane == 0u) {
    s.warp_min[w] = w_min;
    s.warp_sum[w] = w_max;
    s.warp_aux[0][w] = w_min_pos;
    s.warp_aux[1][w] = w_pos_cnt;
  }
  bar_sync(bar_id, 128u);

  uint32_t g_min = s.warp_min[0], g_max = s.warp_sum[0];
  uint32_t g_min_pos = s.warp_aux[0][0], total_pos = s.warp_aux[1][0];
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_min[i] < g_min) g_min = s.warp_min[i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
    if (s.warp_aux[0][i] < g_min_pos) g_min_pos = s.warp_aux[0][i];
    total_pos += s.warp_aux[1][i];
  }
  bar_sync(bar_id, 128u);

  uint32_t pivot = g_min;
  uint32_t total_gt = 0u;
  uint32_t total_eq = total_cand;
  bool exact_ge = (total_cand == top_k);

  if (g_min < g_max && !exact_ge) {
    const bool pos_only = (total_pos >= top_k) && (g_min_pos < g_max);
    const uint32_t lo_key = pos_only ? g_min_pos : g_min;
    const uint32_t span = g_max - lo_key;
    const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
    const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

    for (uint32_t j = lane; j < my_cnt; j += 32u) {
      const uint32_t ok = w_cand[j].x;
      if (ok >= lo_key) atomicAdd(&hist[(ok - lo_key) >> shift0], 1u);
    }
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);
    const uint32_t b0 = s.match.bin;
    total_gt = s.match.above;
    total_eq = s.match.eq;
    uint32_t rem = top_k - total_gt;
    pivot = lo_key + (b0 << shift0);
    exact_ge = (total_eq == rem);

    if (exact_ge || total_eq <= 128u) {
      const bool take_b0_all = exact_ge;
      const bool skip_hi = !take_b0_all && (total_gt == 0u);
      const uint32_t thresh_key = skip_hi ? 0u : (lo_key + ((take_b0_all ? b0 : (b0 + 1u)) << shift0));
      if (tid_wg == 0u) { s.gt_cnt = 0u; s.tie_cnt = 0u; }
      bar_sync(bar_id, 128u);
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        uint2 cv = make_uint2(0u, 0u);
        const bool valid = (j < my_cnt);
        if (valid) cv = w_cand[j];
        if (!skip_hi) {
          const bool hit = valid && (cv.x >= thresh_key);
          if constexpr (kSplitOut) emit_u2_128(hit, cv.x, cv.y, s.gt_cnt, split_out_row, lane, lmask);
          else if (top_k <= 2048u) emit_i32_128(hit, static_cast<int32_t>(cv.y), s.gt_cnt, sh_out, lane, lmask);
          else                     emit_i32_128(hit, static_cast<int32_t>(cv.y), s.gt_cnt, out_row, lane, lmask);
        }
        if (!take_b0_all) {
          const bool in_b0 = valid && (cv.x >= lo_key) && (((cv.x - lo_key) >> shift0) == b0);
          if (__any_sync(0xFFFFFFFFu, in_b0)) {
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, in_b0);
            uint32_t tb = 0u;
            if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
            tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
            if (in_b0) {
              const uint32_t p = tb + static_cast<uint32_t>(__popc(mk & lmask));
              s.tie_keys[p] = cv.x;
              s.tie_buf[p] = cv.y;
            }
          }
        }
      }
      bar_sync(bar_id, 128u);
      if (!take_b0_all) {
        bitonic_sort_kv<false>(s.tie_keys, s.tie_buf, s.tie_cnt, rem, tid_wg, bar_id);
        if (tid_wg < rem) {
          if constexpr (kSplitOut) split_out_row[total_gt + tid_wg] = make_uint2(s.tie_keys[tid_wg], s.tie_buf[tid_wg]);
          else if (top_k <= 2048u) sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          else                     out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
        }
        bar_sync(bar_id, 128u);
      }
      if constexpr (!kSplitOut) {
        if (top_k <= 2048u) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
      }
      return;
    }

    if (shift0 > 0u && !exact_ge) {
      const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
      zero_hist_128<2048u>(hist, tid_wg);
      bar_sync(bar_id, 128u);
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint32_t ok = w_cand[j].x;
        if (ok >= lo_key) {
          const uint32_t d = ok - lo_key;
          if ((d >> shift0) == b0) atomicAdd(&hist[(d - (b0 << shift0)) >> shift1], 1u);
        }
      }
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
      const uint32_t b1 = s.match.bin;
      total_gt += s.match.above;
      total_eq = s.match.eq;
      rem -= s.match.above;
      pivot = lo_key + (b0 << shift0) + (b1 << shift1);
      exact_ge = (total_eq == rem);

      if (shift1 > 0u && !exact_ge) {
        zero_hist_128<1024u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
        const uint32_t p22 = (b0 << 11) | b1;
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          const uint32_t ok = w_cand[j].x;
          if (ok >= lo_key) {
            const uint32_t d = ok - lo_key;
            if ((d >> shift1) == p22) atomicAdd(&hist[d - (p22 << shift1)], 1u);
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
        pivot = lo_key + (p22 << shift1) + s.match.bin;
        total_gt += s.match.above;
        total_eq = s.match.eq;
      }
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  const bool use_stage = (!kSplitOut) && (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

  if (tid_wg == 0u) s.gt_cnt = 0u;
  bar_sync(bar_id, 128u);
  for (uint32_t c = 0u; c < my_chunks; ++c) {
    const uint32_t j = c * 32u + lane;
    uint2 cv = make_uint2(0u, 0u);
    bool hit = false;
    if (j < my_cnt) {
      cv = w_cand[j];
      hit = take_all_ge ? (cv.x >= pivot) : (cv.x > pivot);
    }
    if constexpr (kSplitOut) emit_u2_128(hit, cv.x, cv.y, s.gt_cnt, split_out_row, lane, lmask);
    else if (use_stage)      emit_i32_128(hit, static_cast<int32_t>(cv.y), s.gt_cnt, sh_out, lane, lmask);
    else                     emit_i32_128(hit, static_cast<int32_t>(cv.y), s.gt_cnt, out_row, lane, lmask);
  }
  bar_sync(bar_id, 128u);

  if (!take_all_ge && need_ties > 0u) {
    if (total_eq <= 128u) {
      if (tid_wg == 0u) s.tie_cnt = 0u;
      bar_sync(bar_id, 128u);
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        uint2 cv = make_uint2(0u, 0u);
        bool is_t = false;
        if (j < my_cnt) { cv = w_cand[j]; is_t = (cv.x == pivot); }
        const uint32_t mk = __ballot_sync(0xFFFFFFFFu, is_t);
        if (mk != 0u) {
          uint32_t tb = 0u;
          if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
          tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
          if (is_t) s.tie_buf[tb + static_cast<uint32_t>(__popc(mk & lmask))] = cv.y;
        }
      }
      bar_sync(bar_id, 128u);
      bitonic_sort_idx<false>(s.tie_buf, s.tie_cnt, tid_wg, bar_id);
      if (tid_wg < need_ties) {
        if constexpr (kSplitOut) split_out_row[total_gt + tid_wg] = make_uint2(pivot, s.tie_buf[tid_wg]);
        else if (use_stage)      sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
        else                     out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
      }
      bar_sync(bar_id, 128u);
    } else {
      if (tid_wg == 0u) s.gt_cnt = total_gt;
      zero_hist_128<2048u>(hist, tid_wg);
      bar_sync(bar_id, 128u);
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint2 cv = w_cand[j];
        if (cv.x == pivot) atomicAdd(&hist[(~cv.y) >> 21], 1u);
      }
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, need_ties, s.match, tid_wg, bar_id);
      const uint32_t ib0 = s.match.bin;
      uint32_t irem = need_ties - s.match.above;
      uint32_t inv_piv = ib0 << 21;
      if (s.match.eq != irem) {
        zero_hist_128<2048u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          const uint2 cv = w_cand[j];
          if (cv.x == pivot) {
            const uint32_t ik = ~cv.y;
            if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<2048u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
        const uint32_t ib1 = s.match.bin;
        irem -= s.match.above;
        inv_piv = (ib0 << 21) | (ib1 << 10);
        if (s.match.eq != irem) {
          zero_hist_128<1024u>(hist, tid_wg);
          bar_sync(bar_id, 128u);
          const uint32_t ip22 = (ib0 << 11) | ib1;
          for (uint32_t j = lane; j < my_cnt; j += 32u) {
            const uint2 cv = w_cand[j];
            if (cv.x == pivot) {
              const uint32_t ik = ~cv.y;
              if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
            }
          }
          bar_sync(bar_id, 128u);
          find_threshold_bin_128<1024u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
          inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
        }
      }
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        bool hit = false;
        uint32_t iv = 0u;
        if (j < my_cnt) {
          const uint2 cv = w_cand[j];
          if (cv.x == pivot && (~cv.y) >= inv_piv) {
            hit = true;
            iv = cv.y;
          }
        }
        if constexpr (kSplitOut) emit_u2_128(hit, pivot, iv, s.gt_cnt, split_out_row, lane, lmask);
        else                     emit_i32_128(hit, static_cast<int32_t>(iv), s.gt_cnt, out_row, lane, lmask);
      }
      bar_sync(bar_id, 128u);
    }
  }

  if constexpr (!kSplitOut) {
    if (use_stage) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
  }
}

// Cold-path exact 4-pass streaming recovery (reads block bounds from `sm.sel[wg].meta` -> 0 caller spills!).
// Supports both `kv_splits == 1` (`out`) and `kv_splits > 1` (`split_out` / `split_cnt`, including `r_len <= top_k`).
template <bool kScaleF32>
__device__ __noinline__ uint32_t exact_recover_4pass_128(
    UnifiedSmem& sm,
    const float* k_scales_f32,
    int32_t* out_base,
    uint2* split_out_base,
    uint32_t* split_cnt_base,
    uint32_t N,
    uint32_t top_k,
    uint32_t kv_splits,
    uint32_t tmem_base,
    uint32_t acc_packed,
    uint32_t wg,
    uint32_t is_r1,
    bool my_active,
    uint32_t tid_wg) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = get_lanemask_lt();
  const uint32_t bar_id = 1u + wg;
  WgSelBase& s = sm.sel[wg];
  const uint32_t m0 = s.meta[0];
  const uint32_t b_rows = s.meta[1];
  const uint32_t my_ks = is_r1 ? s.meta[3] : s.meta[2];
  const uint32_t my_lo = is_r1 ? s.meta[11] : s.meta[10];
  const uint32_t my_len = is_r1 ? s.meta[5] : s.meta[4];
  const uint32_t block_ks = s.meta[6];
  const uint32_t num_k_tiles = s.meta[7];
  const uint32_t qs = s.meta[12];
  const uint32_t split_id = s.meta[13];
  const uint32_t r_loc = ((b_rows <= 3u) ? wg : (wg * 2u)) + is_r1;
  const uint32_t tmem_row_base = tmem_base + r_loc * kNumHeads + ((w * 32u) << 16);
  const float* const w_ptr = sm.weights[qs][r_loc];
  const bool is_split = (kv_splits > 1u);
  int32_t* const out_row = out_base + uint64_t(m0 + r_loc) * top_k;
  const uint64_t split_slot = uint64_t(m0 + r_loc) * kv_splits + split_id;
  uint2* const split_out_row = is_split ? (split_out_base + split_slot * top_k) : nullptr;
  Ring<2u> acc_ring{acc_packed & 1u, (acc_packed >> 1) & 1u};

  auto drain_passes = [&](uint32_t n_passes) {
    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
      for (uint32_t t = 0u; t < num_k_tiles; ++t) {
        const uint32_t as = acc_ring.stage;
        mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
        __syncwarp();
        if (lane == 0u) mbar_arrive(&sm.acc_empty[as]);
        acc_ring.advance();
      }
    }
  };

  if (!my_active) {
    drain_passes(4u);
    return acc_ring.stage | (acc_ring.phase << 1);
  }

  auto load_score = [&](uint32_t k_idx) -> float {
    const uint32_t as = acc_ring.stage;
    mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
    __syncwarp();
    TCGen05::fence_after_thread_sync();
    float s_vals[kNumHeads];
    TCGen05::ld_32x32b_x32(tmem_row_base + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
    [[maybe_unused]] float ksf = 1.0f;
    if constexpr (kScaleF32) ksf = (k_idx < N) ? __ldg(k_scales_f32 + k_idx) : 0.0f;
    TCGen05::wait_ld();
    TCGen05::fence_before_thread_sync();
    __syncwarp();
    if (lane == 0u) mbar_arrive(&sm.acc_empty[as]);
    acc_ring.advance();
    float sc = reduce_heads_32_smem(s_vals, w_ptr);
    if constexpr (kScaleF32) sc *= ksf;
    return sc;
  };

  if (is_split && my_len <= top_k) {
    if (tid_wg == 0u) {
      s.exact_gt_off = 0u;
      split_cnt_base[split_slot] = my_len;
    }
    bar_sync(bar_id, 128u);
    for (uint32_t t = 0u; t < num_k_tiles; ++t) {
      const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
      const float sc = load_score(k_idx);
      const bool valid = (k_idx - my_lo) < my_len;
      emit_u2_128(valid, valid ? f32_to_ordered(sc) : 0u, k_idx - my_ks, s.exact_gt_off, split_out_row, lane, lmask);
    }
    bar_sync(bar_id, 128u);
    drain_passes(3u);
    return acc_ring.stage | (acc_ring.phase << 1);
  }

  if (is_split && tid_wg == 0u) split_cnt_base[split_slot] = top_k;
  uint32_t* const hist = s.hist;

  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  for (uint32_t t = 0u; t < num_k_tiles; ++t) {
    const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
    const float sc = load_score(k_idx);
    if ((k_idx - my_lo) < my_len) atomicAdd(&hist[f32_to_ordered(sc) >> 21], 1u);
  }
  bar_sync(bar_id, 128u);
  find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);
  const uint32_t b0 = s.match.bin;
  uint32_t total_gt = s.match.above;
  uint32_t rem = top_k - s.match.above;

  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  for (uint32_t t = 0u; t < num_k_tiles; ++t) {
    const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
    const float sc = load_score(k_idx);
    if ((k_idx - my_lo) < my_len) {
      const uint32_t uk = f32_to_ordered(sc);
      if ((uk >> 21) == b0) atomicAdd(&hist[(uk >> 10) & 0x7FFu], 1u);
    }
  }
  bar_sync(bar_id, 128u);
  find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
  const uint32_t b1 = s.match.bin;
  total_gt += s.match.above;
  rem -= s.match.above;

  zero_hist_128<1024u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  const uint32_t p22 = (b0 << 11) | b1;
  for (uint32_t t = 0u; t < num_k_tiles; ++t) {
    const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
    const float sc = load_score(k_idx);
    if ((k_idx - my_lo) < my_len) {
      const uint32_t uk = f32_to_ordered(sc);
      if ((uk >> 10) == p22) atomicAdd(&hist[uk & 0x3FFu], 1u);
    }
  }
  bar_sync(bar_id, 128u);
  find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
  const uint32_t pivot = (p22 << 10) | s.match.bin;
  total_gt += s.match.above;
  const uint32_t need_ties = top_k - total_gt;

  if (tid_wg == 0u) {
    s.exact_gt_off = 0u;
    s.exact_eq_off = 0u;
  }
  bar_sync(bar_id, 128u);

  for (uint32_t t = 0u; t < num_k_tiles; ++t) {
    const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
    const float sc = load_score(k_idx);
    const bool valid = (k_idx - my_lo) < my_len;
    const uint32_t rel = k_idx - my_ks;
    const uint32_t uk = valid ? f32_to_ordered(sc) : 0u;
    const bool is_gt = valid && (uk > pivot);
    const bool is_eq = valid && (uk == pivot);
    const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
    const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
    const uint32_t gbase = s.exact_gt_off;
    const uint32_t ebase = s.exact_eq_off;
    if (lane == 0u) {
      s.warp_cnt[0][w] = static_cast<uint32_t>(__popc(m_gt));
      s.warp_cnt[1][w] = static_cast<uint32_t>(__popc(m_eq));
    }
    bar_sync(bar_id, 128u);

    const uint32_t g0 = s.warp_cnt[0][0], g1 = s.warp_cnt[0][1], g2 = s.warp_cnt[0][2], g3 = s.warp_cnt[0][3];
    const uint32_t gtot = g0 + g1 + g2 + g3;
    if (gtot > 0u) {
      if (is_gt) {
        uint32_t wo = 0u;
        if (w > 0u) wo += g0;
        if (w > 1u) wo += g1;
        if (w > 2u) wo += g2;
        const uint32_t dst_i = gbase + wo + static_cast<uint32_t>(__popc(m_gt & lmask));
        if (is_split) split_out_row[dst_i] = make_uint2(uk, rel);
        else          out_row[dst_i] = static_cast<int32_t>(rel);
      }
      if (tid_wg == 0u) s.exact_gt_off = gbase + gtot;
    }

    const uint32_t e0 = s.warp_cnt[1][0], e1 = s.warp_cnt[1][1], e2 = s.warp_cnt[1][2], e3 = s.warp_cnt[1][3];
    const uint32_t etot = e0 + e1 + e2 + e3;
    if (etot > 0u) {
      if (is_eq && ebase < need_ties) {
        uint32_t wo = 0u;
        if (w > 0u) wo += e0;
        if (w > 1u) wo += e1;
        if (w > 2u) wo += e2;
        const uint32_t rank = ebase + wo + static_cast<uint32_t>(__popc(m_eq & lmask));
        if (rank < need_ties) {
          if (is_split) split_out_row[total_gt + rank] = make_uint2(pivot, rel);
          else          out_row[total_gt + rank] = static_cast<int32_t>(rel);
        }
      }
      if (tid_wg == 0u) s.exact_eq_off = ebase + etot;
    }
    bar_sync(bar_id, 128u);
  }
  return acc_ring.stage | (acc_ring.phase << 1);
}

// ---------------------------------------------------------------------------
// Work Scheduler (Balanced Full-6+Tail for S=1 | Heaviest-First Snake for S>1)
// ---------------------------------------------------------------------------

struct BlockBounds {
  uint32_t m0;
  uint32_t b_rows;
  uint32_t split_id;
  uint32_t ks[kMaxQBlk];
  uint32_t full_len[kMaxQBlk];
  uint32_t r_lo[kMaxQBlk];
  uint32_t r_len[kMaxQBlk];
  uint32_t block_ks;
  uint32_t num_k_tiles;
  uint32_t active_mask;
};

__device__ __forceinline__ bool next_work_item(
    const FusedMqaParams& p, uint32_t& wave, uint32_t& out_m0, uint32_t& out_b_rows, uint32_t& out_split_id) {
  const uint32_t w = wave;
  if (p.kv_splits > 1u) {
    const uint64_t total_items = uint64_t(p.num_q_blocks) * uint64_t(p.kv_splits);
    const uint64_t wave_base = uint64_t(w) * uint64_t(gridDim.x);
    if (wave_base >= total_items) return false;
    const uint64_t rem = total_items - wave_base;
    const uint32_t wave_len = (rem < uint64_t(gridDim.x)) ? static_cast<uint32_t>(rem) : gridDim.x;
    if (blockIdx.x >= wave_len) return false;
    const uint64_t lin = wave_base + ((w & 1u) ? uint64_t(wave_len - 1u - blockIdx.x) : uint64_t(blockIdx.x));
    const uint64_t rev = total_items - 1ull - lin;
    const uint32_t q_blk = static_cast<uint32_t>(rev / p.kv_splits);
    out_split_id = static_cast<uint32_t>(rev - uint64_t(q_blk) * p.kv_splits);
    out_m0 = q_blk * kMaxQBlk;
    const uint32_t left = p.M - out_m0;
    out_b_rows = (left < kMaxQBlk) ? left : kMaxQBlk;
    wave = w + 1u;
    return true;
  }
  out_split_id = 0u;
  if (w < p.w_full) {
    const uint32_t lane_cta = (w & 1u) ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
    out_m0 = (w * gridDim.x + lane_cta) * kMaxQBlk;
    out_b_rows = kMaxQBlk;
    wave = w + 1u;
    return true;
  }
  if (w == p.w_full && blockIdx.x < p.g_tail) {
    const uint32_t tb = (w & 1u) ? (p.g_tail - 1u - blockIdx.x) : blockIdx.x;
    if (tb < p.rem_tail) {
      out_b_rows = p.q_tail + 1u;
      out_m0 = p.m_full + tb * out_b_rows;
    } else {
      out_b_rows = p.q_tail;
      out_m0 = p.m_full + p.rem_tail * (p.q_tail + 1u) + (tb - p.rem_tail) * p.q_tail;
    }
    wave = w + 1u;
    return true;
  }
  return false;
}

__device__ __forceinline__ BlockBounds compute_block_bounds(
    const FusedMqaParams& p, uint32_t m0, uint32_t b_rows, uint32_t split_id) {
  BlockBounds b{};
  b.m0 = m0;
  b.b_rows = b_rows;
  b.split_id = split_id;
  uint32_t b_ks = p.N;
  uint32_t b_ke = 0u;
  uint32_t lmask = 0u;
  const int32_t n_i32 = static_cast<int32_t>(p.N);
  uint32_t ke_arr[kMaxQBlk];
#pragma unroll
  for (uint32_t r = 0u; r < kMaxQBlk; ++r) {
    if (r < b_rows) {
      const uint32_t row = m0 + r;
      int32_t s = __ldg(p.cu_ks + row);
      int32_t e = __ldg(p.cu_ke + row);
      if (s < 0) s = 0;
      if (s > n_i32) s = n_i32;
      if (e < s) e = s;
      if (e > n_i32) e = n_i32;
      const uint32_t us = static_cast<uint32_t>(s);
      const uint32_t ue = static_cast<uint32_t>(e);
      b.ks[r] = us;
      ke_arr[r] = ue;
      b.full_len[r] = ue - us;
      if (ue - us > p.top_k) {
        lmask |= (1u << r);
        if (us < b_ks) b_ks = us;
        if (ue > b_ke) b_ke = ue;
      }
    } else {
      b.ks[r] = 0u;
      ke_arr[r] = 0u;
      b.full_len[r] = 0u;
    }
  }

  if (lmask == 0u || b_ke <= b_ks) {
#pragma unroll
    for (uint32_t r = 0u; r < kMaxQBlk; ++r) { b.r_lo[r] = 0u; b.r_len[r] = 0u; }
    b.block_ks = 0u;
    b.num_k_tiles = 0u;
    b.active_mask = 0u;
    return b;
  }

  const uint32_t total_tiles = (b_ke - b_ks + kKTile - 1u) / kKTile;
  uint32_t s_ks = b_ks;
  uint32_t s_ke = b_ke;
  uint32_t s_tiles = total_tiles;
  if (p.kv_splits > 1u) {
    const uint32_t t0 = (total_tiles * split_id) / p.kv_splits;
    const uint32_t t1 = (total_tiles * (split_id + 1u)) / p.kv_splits;
    s_tiles = t1 - t0;
    s_ks = b_ks + t0 * kKTile;
    const uint32_t cand_ke = b_ks + t1 * kKTile;
    s_ke = (cand_ke < b_ke) ? cand_ke : b_ke;
  }

  uint32_t amask = 0u;
  uint32_t eff_ks = s_ke;
  uint32_t eff_ke = s_ks;
#pragma unroll
  for (uint32_t r = 0u; r < kMaxQBlk; ++r) {
    if (((lmask >> r) & 1u) != 0u && s_tiles > 0u) {
      const uint32_t lo = (b.ks[r] > s_ks) ? b.ks[r] : s_ks;
      const uint32_t hi = (ke_arr[r] < s_ke) ? ke_arr[r] : s_ke;
      if (hi > lo) {
        b.r_lo[r] = lo;
        b.r_len[r] = hi - lo;
        amask |= (1u << r);
        if (lo < eff_ks) eff_ks = lo;
        if (hi > eff_ke) eff_ke = hi;
      } else {
        b.r_lo[r] = 0u;
        b.r_len[r] = 0u;
      }
    } else {
      b.r_lo[r] = 0u;
      b.r_len[r] = 0u;
    }
  }
  if (amask == 0u) {
    b.block_ks = 0u;
    b.num_k_tiles = 0u;
    b.active_mask = 0u;
  } else {
    b.block_ks = __shfl_sync(0xFFFFFFFFu, eff_ks, 0);
    const uint32_t nkt = (eff_ke - eff_ks + kKTile - 1u) / kKTile;
    b.num_k_tiles = __shfl_sync(0xFFFFFFFFu, nkt, 0);
    b.active_mask = __shfl_sync(0xFFFFFFFFu, amask, 0);
  }
  return b;
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Stage 1: Unified Warp-Specialized Persistent Kernel (`kShortSample` split)
// ---------------------------------------------------------------------------

template <bool kScaleF32, bool kShortSample>
__global__ void __launch_bounds__(512u, 1) fused_mqa_topk_unified_kernel(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const FusedMqaParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = UnifiedSmem;
  constexpr uint32_t kQStages = S::kQStages;
  constexpr uint32_t kKVStages = S::kKVStages;
  constexpr uint32_t kSampTiles = kShortSample ? kShortSampleTiles : kLongSampleTiles;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& sm = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();

  if (warp_id == kEpiWarps + 2u) {
    TCGen05::alloc(&sm.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == kEpiWarps + 1u && lane_id == 0u) {
#pragma unroll
    for (uint32_t q = 0u; q < kQStages; ++q) {
      mbar_init(&sm.q_full[q], 2u);
      mbar_init(&sm.q_empty[q], kNumEpiWgs + 2u);  // 3 Epi WGs + K producer + MMA issuer
      mbar_init(&sm.q_done[q], kNumEpiWgs + 1u);   // 3 Epi WGs + MMA commit
      sm.need_exact[q] = 0u;
    }
#pragma unroll
    for (uint32_t s = 0u; s < kKVStages; ++s) {
      mbar_init(&sm.k_full[s], kScaleF32 ? 1u : 2u);
      mbar_init(&sm.k_empty[s], 1u);
    }
#pragma unroll
    for (uint32_t a = 0u; a < 2u; ++a) {
      mbar_init(&sm.acc_full[a], 1u);
      mbar_init(&sm.acc_empty[a], kEpiWarps);
    }
    mbar_init(&sm.drain_bar, 1u);
    fence_barrier_init();
  } else if (warp_id == kEpiWarps && lane_id == 0u) {
    prefetch_tensormap(&tmap_q);
    prefetch_tensormap(&tmap_k);
  }
  pdl_wait();
  __syncthreads();
  TCGen05::fence_after_thread_sync();
  const uint32_t tmem_base = __shfl_sync(0xFFFFFFFFu, sm.tmem_base, 0);

  if (warp_id < kEpiWarps) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");

    const uint32_t wg = warp_id >> 2;
    const uint32_t warp_in_wg = warp_id & 3u;
    const uint32_t tid_wg = warp_in_wg * 32u + lane_id;
    const uint32_t bar_id = 1u + wg;

    if (tid_wg == 0u) {
      sm.sel[wg].meta[14] = 0u;  // wave
      sm.sel[wg].meta[15] = 0u;  // packed rings: acc_s(0) | acc_p(1) | q_s(2) | q_p(3)
    }
    bar_sync(bar_id, 128u);

    while (true) {
      uint32_t wave = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[14], 0);
      uint32_t m0 = 0u, b_rows = 0u, split_id = 0u;
      if (!next_work_item(p, wave, m0, b_rows, split_id)) break;

      const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
      const bool single_mode = (b_rows <= 3u);
      const uint32_t r0_loc = single_mode ? wg : (wg * 2u);
      const uint32_t r1_loc = r0_loc + 1u;
      const bool has_r0 = (r0_loc < b_rows);
      const bool has_r1 = (!single_mode) && (r1_loc < b_rows);

      uint32_t ks0 = 0u, flen0 = 0u, rlo0 = 0u, rlen0 = 0u;
      uint32_t ks1 = 0u, flen1 = 0u, rlo1 = 0u, rlen1 = 0u;
      if (single_mode) {
        ks0   = (wg == 0u) ? br.ks[0]       : ((wg == 1u) ? br.ks[1]       : br.ks[2]);
        flen0 = (wg == 0u) ? br.full_len[0] : ((wg == 1u) ? br.full_len[1] : br.full_len[2]);
        rlo0  = (wg == 0u) ? br.r_lo[0]     : ((wg == 1u) ? br.r_lo[1]     : br.r_lo[2]);
        rlen0 = (wg == 0u) ? br.r_len[0]    : ((wg == 1u) ? br.r_len[1]    : br.r_len[2]);
      } else {
        ks0   = (wg == 0u) ? br.ks[0]       : ((wg == 1u) ? br.ks[2]       : br.ks[4]);
        flen0 = (wg == 0u) ? br.full_len[0] : ((wg == 1u) ? br.full_len[2] : br.full_len[4]);
        rlo0  = (wg == 0u) ? br.r_lo[0]     : ((wg == 1u) ? br.r_lo[2]     : br.r_lo[4]);
        rlen0 = (wg == 0u) ? br.r_len[0]    : ((wg == 1u) ? br.r_len[2]    : br.r_len[4]);
        ks1   = (wg == 0u) ? br.ks[1]       : ((wg == 1u) ? br.ks[3]       : br.ks[5]);
        flen1 = (wg == 0u) ? br.full_len[1] : ((wg == 1u) ? br.full_len[3] : br.full_len[5]);
        rlo1  = (wg == 0u) ? br.r_lo[1]     : ((wg == 1u) ? br.r_lo[3]     : br.r_lo[5]);
        rlen1 = (wg == 0u) ? br.r_len[1]    : ((wg == 1u) ? br.r_len[3]    : br.r_len[5]);
      }
      ks0   = __shfl_sync(0xFFFFFFFFu, ks0, 0);
      rlo0  = __shfl_sync(0xFFFFFFFFu, rlo0, 0);
      rlen0 = __shfl_sync(0xFFFFFFFFu, rlen0, 0);
      ks1   = __shfl_sync(0xFFFFFFFFu, ks1, 0);
      rlo1  = __shfl_sync(0xFFFFFFFFu, rlo1, 0);
      rlen1 = __shfl_sync(0xFFFFFFFFu, rlen1, 0);

      // Handle short full-rows (`full_len <= top_k`) on split 0, and zero empty splits (`rlen == 0`).
      if (split_id == 0u) {
        if (has_r0 && flen0 <= p.top_k) {
          int32_t* o0 = p.out + uint64_t(m0 + r0_loc) * p.top_k;
          for (uint32_t j = tid_wg; j < p.top_k; j += 128u) o0[j] = (j < flen0) ? static_cast<int32_t>(j) : -1;
        }
        if (has_r1 && flen1 <= p.top_k) {
          int32_t* o1 = p.out + uint64_t(m0 + r1_loc) * p.top_k;
          for (uint32_t j = tid_wg; j < p.top_k; j += 128u) o1[j] = (j < flen1) ? static_cast<int32_t>(j) : -1;
        }
      }
      if (p.kv_splits > 1u && tid_wg == 0u) {
        if (has_r0 && flen0 > p.top_k && rlen0 == 0u) {
          p.split_cnt[uint64_t(m0 + r0_loc) * p.kv_splits + split_id] = 0u;
        }
        if (has_r1 && flen1 > p.top_k && rlen1 == 0u) {
          p.split_cnt[uint64_t(m0 + r1_loc) * p.kv_splits + split_id] = 0u;
        }
      }

      if (br.active_mask == 0u) {
        bar_sync(bar_id, 128u);
        if (tid_wg == 0u) sm.sel[wg].meta[14] += 1u;
        bar_sync(bar_id, 128u);
        continue;
      }

      const uint32_t rpack0 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[15], 0);
      Ring<2u> acc_ring{__shfl_sync(0xFFFFFFFFu, rpack0 & 1u, 0),
                        __shfl_sync(0xFFFFFFFFu, (rpack0 >> 1) & 1u, 0)};
      const uint32_t qs = __shfl_sync(0xFFFFFFFFu, (rpack0 >> 2) & 1u, 0);
      const uint32_t q_phase = __shfl_sync(0xFFFFFFFFu, (rpack0 >> 3) & 1u, 0);

      mbar_wait_parity(&sm.q_full[qs], q_phase);

      const uint32_t T = br.num_k_tiles;
      if (tid_wg == 0u) {
        sm.sel[wg].meta[0] = m0;
        sm.sel[wg].meta[1] = b_rows;
        sm.sel[wg].meta[2] = ks0;
        sm.sel[wg].meta[3] = ks1;
        sm.sel[wg].meta[4] = rlen0;
        sm.sel[wg].meta[5] = rlen1;
        sm.sel[wg].meta[6] = br.block_ks;
        sm.sel[wg].meta[7] = T;
        sm.sel[wg].meta[10] = rlo0;
        sm.sel[wg].meta[11] = rlo1;
        sm.sel[wg].meta[12] = qs;
        sm.sel[wg].meta[13] = split_id;
      }
      bar_sync(bar_id, 128u);

      const uint32_t S_tiles = (T < kSampTiles) ? T : kSampTiles;
      const uint32_t step = T / S_tiles;
      uint32_t cnt0 = 0u, cnt1 = 0u;

      if (rlen0 == 0u && rlen1 == 0u) {
        for (uint32_t t = 0u; t < T; ++t) {
          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
          __syncwarp();
          if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
          acc_ring.advance();
        }
      } else if (rlen0 == 0u || rlen1 == 0u) {
        const bool use_r1 = (rlen0 == 0u);
        const uint32_t r_loc = use_r1 ? r1_loc : r0_loc;
        // When `slab_rows_per_cta >= kMaxQBlk` (multi-wave / Split-N), keep each WG strictly on
        // its own disjoint slab pair `{wg*2, wg*2+1}` so a tail `single_mode` wave (`b_rows <= 3`)
        // cannot clobber a prior full wave's `select_cand_128` still reading another WG's slab.
        const uint32_t slab_r = (p.slab_rows_per_cta >= kMaxQBlk) ? (wg * 2u + (use_r1 ? 1u : 0u)) : r_loc;
        uint2* const w_c1 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + slab_r) * kRowCandCap + warp_in_wg * kWarpCandCap;
        uint32_t cnt = 0u;
        uint32_t vmask = 0u;

        {
          const uint32_t my_ks = use_r1 ? ks1 : ks0;
          const uint32_t my_lo = use_r1 ? rlo1 : rlo0;
          const uint32_t my_len = use_r1 ? rlen1 : rlen0;
          const uint32_t tmem_1 = tmem_base + r_loc * kNumHeads + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();
          float hw[kNumHeads];
          load_hw_one(sm.weights[qs][r_loc], hw);
          uint2* g1_pin = w_c1;
          asm volatile("" : "+l"(g1_pin));
          uint32_t k_idx = br.block_ks + tid_wg;
          const uint32_t k_stride = step * kKTile;
          for (uint32_t u = 0u; u < S_tiles; ++u) {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[kNumHeads];
            TCGen05::ld_32x32b_x32(tmem_1 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (k_idx < p.N) ? __ldg(p.k_scales_f32 + k_idx) : 0.0f;
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();

            float val = reduce_heads_32_reg(s_vals, hw);
            if constexpr (kScaleF32) val *= ksf;
            const bool valid = (k_idx - my_lo) < my_len;
            if constexpr (kShortSample) {
              if (valid) {
                sm.sel[wg].hist[u * kKTile + tid_wg] = __float_as_uint(val);
                vmask |= (1u << u);
              }
            } else {
              append_cand_uniform(valid, val, k_idx - my_ks, cnt, g1_pin, lmask);
            }
            k_idx += k_stride;
          }
        }

        // Save acc_ring before `__noinline__` tau call so caller has ZERO stack spills!
        if (tid_wg == 0u) {
          sm.sel[wg].meta[15] = (sm.sel[wg].meta[15] & ~3u) | acc_ring.stage | (acc_ring.phase << 1);
        }
        bar_sync(bar_id, 128u);

        const uint32_t m_T1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[7], 0);
        const bool u_r1 = (__shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[4], 0) == 0u);
        const uint32_t m_ks = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[3] : sm.sel[wg].meta[2], 0);
        const uint32_t m_len = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[5] : sm.sel[wg].meta[4], 0);
        float tau_f = __uint_as_float(0xFF800000u);
        if constexpr (kShortSample) {
          const TauResult tr = compute_tau_from_smem_128(
              w_c1, u_r1 ? 1u : 0u, p.top_k, vmask, sm.sel[wg], tid_wg, bar_id);
          cnt = tr.new_cnt;
          tau_f = tr.tau_f;
        } else if (m_T1 > kLongSampleTiles) {
          const TauResult tr = compute_tau_and_compact_128(w_c1, cnt, m_len, p.top_k, sm.sel[wg], tid_wg, bar_id);
          cnt = tr.new_cnt;
          tau_f = tr.tau_f;
        }

        const uint32_t rp1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[15], 0);
        acc_ring.stage = __shfl_sync(0xFFFFFFFFu, rp1 & 1u, 0);
        acc_ring.phase = __shfl_sync(0xFFFFFFFFu, (rp1 >> 1) & 1u, 0);

        if (m_T1 > kSampTiles) {
          const uint32_t m_brows = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[1], 0);
          const uint32_t m_qs = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[12], 0);
          const uint32_t r_l = ((m_brows <= 3u) ? wg : (wg * 2u)) + (u_r1 ? 1u : 0u);
          const uint32_t m_lo = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[11] : sm.sel[wg].meta[10], 0);
          const uint32_t tmem_1 = tmem_base + r_l * kNumHeads + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();

          float hw[kNumHeads];
          load_hw_one(sm.weights[m_qs][r_l], hw);
          uint2* g1_pin = w_c1;
          asm volatile("" : "+l"(g1_pin));
          PhaseBStepper stepper(sm.sel[wg].meta[6], kSampTiles, m_T1 / kSampTiles);
          const uint32_t rem_tiles = m_T1 - kSampTiles;

          // Software-pipelined 1-row Loop 2: overlaps tile `r-1` append inside tile `r`'s `LDTM.x32`!
          uint32_t prev_k = stepper.next_k0() + tid_wg;
          float prev_v;
          {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[kNumHeads];
            TCGen05::ld_32x32b_x32(tmem_1 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (prev_k < p.N) ? __ldg(p.k_scales_f32 + prev_k) : 0.0f;
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();
            prev_v = reduce_heads_32_reg(s_vals, hw);
            if constexpr (kScaleF32) prev_v *= ksf;
          }
          for (uint32_t r = 1u; r < rem_tiles; ++r) {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[kNumHeads];
            TCGen05::ld_32x32b_x32(tmem_1 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));

            const uint32_t cur_k = stepper.next_k0() + tid_wg;
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (cur_k < p.N) ? __ldg(p.k_scales_f32 + cur_k) : 0.0f;
            append_cand_uniform(((prev_k - m_lo) < m_len) && (prev_v >= tau_f), prev_v, prev_k - m_ks, cnt, g1_pin, lmask);

            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();

            prev_v = reduce_heads_32_reg(s_vals, hw);
            if constexpr (kScaleF32) prev_v *= ksf;
            prev_k = cur_k;
          }
          append_cand_uniform(((prev_k - m_lo) < m_len) && (prev_v >= tau_f), prev_v, prev_k - m_ks, cnt, g1_pin, lmask);
        }
        if (u_r1) cnt1 = cnt;
        else      cnt0 = cnt;
      } else {
        // Dual active rows in this WG (`x64` TMEM load, software-pipelined `LDTM.x64` <-> `append_cand_uniform`!).
        uint32_t vmask0 = 0u, vmask1 = 0u;
        {
          uint2* g0_pin =
              p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + wg * 2u) * kRowCandCap + warp_in_wg * kWarpCandCap;
          uint2* g1_pin = g0_pin + kRowCandCap;
          asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
          const uint32_t tmem_2 = tmem_base + wg * 64u + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();
          float hw[2][kNumHeads];
          load_hw_pair(sm.weights[qs][wg * 2u], sm.weights[qs][wg * 2u + 1u], hw);
          uint32_t k_idx = br.block_ks + tid_wg;
          const uint32_t k_stride = step * kKTile;
          for (uint32_t u = 0u; u < S_tiles; ++u) {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[2][kNumHeads];
            TCGen05::ld_32x32b_x64(tmem_2 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (k_idx < p.N) ? __ldg(p.k_scales_f32 + k_idx) : 0.0f;
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();

            float val0 = reduce_heads_32_reg(s_vals[0], hw[0]);
            if constexpr (kScaleF32) val0 *= ksf;
            const bool v0 = (k_idx - rlo0) < rlen0;

            float val1 = reduce_heads_32_reg(s_vals[1], hw[1]);
            if constexpr (kScaleF32) val1 *= ksf;
            const bool v1 = (k_idx - rlo1) < rlen1;

            if constexpr (kShortSample) {
              if (v0) { sm.sel[wg].hist[u * kKTile + tid_wg] = __float_as_uint(val0); vmask0 |= (1u << u); }
              if (v1) { sm.sel[wg].hist[1024u + u * kKTile + tid_wg] = __float_as_uint(val1); vmask1 |= (1u << u); }
            } else {
              append_cand_uniform(v0, val0, k_idx - ks0, cnt0, g0_pin, lmask);
              append_cand_uniform(v1, val1, k_idx - ks1, cnt1, g1_pin, lmask);
            }
            k_idx += k_stride;
          }
        }

        if (tid_wg == 0u) {
          sm.sel[wg].meta[15] = (sm.sel[wg].meta[15] & ~3u) | acc_ring.stage | (acc_ring.phase << 1);
        }
        if constexpr (kShortSample) {
          sm.sel[wg].tie_buf[tid_wg] = vmask1;
        }
        bar_sync(bar_id, 128u);

        const uint32_t m_T2 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[7], 0);
        uint2* const w_c0 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + wg * 2u) * kRowCandCap + warp_in_wg * kWarpCandCap;
        float tau_f0 = __uint_as_float(0xFF800000u);
        float tau_f1 = __uint_as_float(0xFF800000u);

        if constexpr (kShortSample) {
          const TauResult tr0 = compute_tau_from_smem_128(
              w_c0, 0u, p.top_k, vmask0, sm.sel[wg], tid_wg, bar_id);
          cnt0 = tr0.new_cnt;
          tau_f0 = tr0.tau_f;
          const uint32_t vm1 = sm.sel[wg].tie_buf[tid_wg];
          const TauResult tr1 = compute_tau_from_smem_128(
              w_c0 + kRowCandCap, 3u, p.top_k, vm1, sm.sel[wg], tid_wg, bar_id);
          cnt1 = tr1.new_cnt;
          tau_f1 = tr1.tau_f;
        } else if (m_T2 > kLongSampleTiles) {
          const TauResult tr0 = compute_tau_and_compact_128(
              w_c0, cnt0, sm.sel[wg].meta[4], p.top_k, sm.sel[wg], tid_wg, bar_id);
          cnt0 = tr0.new_cnt;
          tau_f0 = tr0.tau_f;
          const TauResult tr1 = compute_tau_and_compact_128(
              w_c0 + kRowCandCap, cnt1, sm.sel[wg].meta[5], p.top_k, sm.sel[wg], tid_wg, bar_id);
          cnt1 = tr1.new_cnt;
          tau_f1 = tr1.tau_f;
        }

        const uint32_t rp2 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[15], 0);
        acc_ring.stage = __shfl_sync(0xFFFFFFFFu, rp2 & 1u, 0);
        acc_ring.phase = __shfl_sync(0xFFFFFFFFu, (rp2 >> 1) & 1u, 0);

        if (m_T2 > kSampTiles) {
          const uint32_t m_ks0 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[2], 0);
          const uint32_t m_ks1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[3], 0);
          const uint32_t m_len0 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[4], 0);
          const uint32_t m_len1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[5], 0);
          const uint32_t m_lo0 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[10], 0);
          const uint32_t m_lo1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[11], 0);
          const uint32_t m_qs = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[12], 0);
          const uint32_t tmem_2 = tmem_base + wg * 64u + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();

          float hw[2][kNumHeads];
          load_hw_pair(sm.weights[m_qs][wg * 2u], sm.weights[m_qs][wg * 2u + 1u], hw);
          uint2* g0_pin = w_c0;
          uint2* g1_pin = w_c0 + kRowCandCap;
          asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
          PhaseBStepper stepper(sm.sel[wg].meta[6], kSampTiles, m_T2 / kSampTiles);
          const uint32_t rem_tiles = m_T2 - kSampTiles;

          // Software-pipelined 2-row Loop 2:
          // Tile `r-1`'s `append_cand_uniform` (row 0 + row 1) AND tile `r`'s `k_scales` load
          // execute 100% INSIDE tile `r`'s asynchronous 24-cycle `tcgen05.ld.32x32b.x64` shadow!
          uint32_t prev_k = stepper.next_k0() + tid_wg;
          float prev_v0, prev_v1;
          {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[2][kNumHeads];
            TCGen05::ld_32x32b_x64(tmem_2 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (prev_k < p.N) ? __ldg(p.k_scales_f32 + prev_k) : 0.0f;
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();
            prev_v0 = reduce_heads_32_reg(s_vals[0], hw[0]);
            prev_v1 = reduce_heads_32_reg(s_vals[1], hw[1]);
            if constexpr (kScaleF32) { prev_v0 *= ksf; prev_v1 *= ksf; }
          }
          for (uint32_t r = 1u; r < rem_tiles; ++r) {
            const uint32_t as = acc_ring.stage;
            mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
            __syncwarp();
            TCGen05::fence_after_thread_sync();
            float s_vals[2][kNumHeads];
            TCGen05::ld_32x32b_x64(tmem_2 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));

            // Overlapped inside `LDTM.x64` shadow!
            const uint32_t cur_k = stepper.next_k0() + tid_wg;
            [[maybe_unused]] float ksf = 1.0f;
            if constexpr (kScaleF32) ksf = (cur_k < p.N) ? __ldg(p.k_scales_f32 + cur_k) : 0.0f;
            append_cand_uniform(((prev_k - m_lo0) < m_len0) && (prev_v0 >= tau_f0), prev_v0, prev_k - m_ks0, cnt0, g0_pin, lmask);
            append_cand_uniform(((prev_k - m_lo1) < m_len1) && (prev_v1 >= tau_f1), prev_v1, prev_k - m_ks1, cnt1, g1_pin, lmask);

            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            __syncwarp();
            if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
            acc_ring.advance();

            prev_v0 = reduce_heads_32_reg(s_vals[0], hw[0]);
            prev_v1 = reduce_heads_32_reg(s_vals[1], hw[1]);
            if constexpr (kScaleF32) { prev_v0 *= ksf; prev_v1 *= ksf; }
            prev_k = cur_k;
          }
          append_cand_uniform(((prev_k - m_lo0) < m_len0) && (prev_v0 >= tau_f0), prev_v0, prev_k - m_ks0, cnt0, g0_pin, lmask);
          append_cand_uniform(((prev_k - m_lo1) < m_len1) && (prev_v1 >= tau_f1), prev_v1, prev_k - m_ks1, cnt1, g1_pin, lmask);
        }
      }

      if (lane_id == 0u) {
        sm.sel[wg].warp_cnt[0][warp_in_wg] = cnt0;
        sm.sel[wg].warp_cnt[1][warp_in_wg] = cnt1;
      }
      if (tid_wg == 0u) {
        sm.sel[wg].meta[15] = (sm.sel[wg].meta[15] & ~3u) | acc_ring.stage | (acc_ring.phase << 1);
      }
      bar_sync(bar_id, 128u);

      const uint32_t m_brows = sm.sel[wg].meta[1];
      const uint32_t m_len0 = sm.sel[wg].meta[4];
      const uint32_t m_len1 = sm.sel[wg].meta[5];
      const uint32_t m_qs = sm.sel[wg].meta[12];
      const uint32_t m_qp = (sm.sel[wg].meta[15] >> 3) & 1u;
      const uint32_t m_r0 = (m_brows <= 3u) ? wg : (wg * 2u);
      const uint32_t m_r1 = m_r0 + 1u;

      const uint32_t r0_c0 = sm.sel[wg].warp_cnt[0][0], r0_c1 = sm.sel[wg].warp_cnt[0][1],
                     r0_c2 = sm.sel[wg].warp_cnt[0][2], r0_c3 = sm.sel[wg].warp_cnt[0][3];
      const uint32_t r1_c0 = sm.sel[wg].warp_cnt[1][0], r1_c1 = sm.sel[wg].warp_cnt[1][1],
                     r1_c2 = sm.sel[wg].warp_cnt[1][2], r1_c3 = sm.sel[wg].warp_cnt[1][3];
      const uint32_t need0 = (m_len0 < p.top_k) ? m_len0 : p.top_k;
      const uint32_t need1 = (m_len1 < p.top_k) ? m_len1 : p.top_k;
      const bool ok0 = (m_len0 == 0u) ||
                       (r0_c0 <= kWarpCandCap && r0_c1 <= kWarpCandCap && r0_c2 <= kWarpCandCap &&
                        r0_c3 <= kWarpCandCap && (r0_c0 + r0_c1 + r0_c2 + r0_c3) >= need0);
      const bool ok1 = (m_len1 == 0u) ||
                       (r1_c0 <= kWarpCandCap && r1_c1 <= kWarpCandCap && r1_c2 <= kWarpCandCap &&
                        r1_c3 <= kWarpCandCap && (r1_c0 + r1_c1 + r1_c2 + r1_c3) >= need1);

      if (tid_wg == 0u) {
        uint32_t my_ex = 0u;
        if (!ok0) my_ex |= (1u << m_r0);
        if (!ok1) my_ex |= (1u << m_r1);
        if (my_ex != 0u) atomicOr(&sm.need_exact[m_qs], my_ex);
        sm.sel[wg].meta[8] = (ok0 ? 1u : 0u) | (ok1 ? 2u : 0u);
        mbar_arrive(&sm.q_done[m_qs]);
      }
      mbar_wait_parity(&sm.q_done[m_qs], m_qp);
      if (tid_wg == 0u) {
        const uint32_t ex_m = sm.need_exact[m_qs];
        sm.sel[wg].meta[9] = ex_m;
        // Release `q_empty[m_qs]` IMMEDIATELY if no exact recovery is needed (overlaps next Q load with select!).
        if (ex_m == 0u) mbar_arrive(&sm.q_empty[m_qs]);
      }
      bar_sync(bar_id, 128u);

      if (sm.sel[wg].meta[4] != 0u && (sm.sel[wg].meta[8] & 1u) != 0u) {
        const uint32_t r0 = (sm.sel[wg].meta[1] <= 3u) ? wg : (wg * 2u);
        const uint32_t slab_r0 = (p.slab_rows_per_cta >= kMaxQBlk) ? (wg * 2u) : r0;
        const uint32_t c_my = sm.sel[wg].warp_cnt[0][warp_in_wg];
        uint2* const wc0 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + slab_r0) * kRowCandCap + warp_in_wg * kWarpCandCap;
        if (p.kv_splits > 1u) {
          const uint64_t sslot = uint64_t(sm.sel[wg].meta[0] + r0) * p.kv_splits + sm.sel[wg].meta[13];
          select_cand_128<true>(
              wc0, c_my, p.top_k, nullptr, p.split_out + sslot * p.top_k, p.split_cnt + sslot,
              sm.sel[wg], tid_wg, bar_id);
        } else {
          select_cand_128<false>(
              wc0, c_my, p.top_k, p.out + uint64_t(sm.sel[wg].meta[0] + r0) * p.top_k, nullptr, nullptr,
              sm.sel[wg], tid_wg, bar_id);
        }
      }
      if (sm.sel[wg].meta[5] != 0u && (sm.sel[wg].meta[8] & 2u) != 0u) {
        const uint32_t r1 = wg * 2u + 1u;
        const uint32_t c_my = sm.sel[wg].warp_cnt[1][warp_in_wg];
        uint2* const wc1 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + r1) * kRowCandCap + warp_in_wg * kWarpCandCap;
        if (p.kv_splits > 1u) {
          const uint64_t sslot = uint64_t(sm.sel[wg].meta[0] + r1) * p.kv_splits + sm.sel[wg].meta[13];
          select_cand_128<true>(
              wc1, c_my, p.top_k, nullptr, p.split_out + sslot * p.top_k, p.split_cnt + sslot,
              sm.sel[wg], tid_wg, bar_id);
        } else {
          select_cand_128<false>(
              wc1, c_my, p.top_k, p.out + uint64_t(sm.sel[wg].meta[0] + r1) * p.top_k, nullptr, nullptr,
              sm.sel[wg], tid_wg, bar_id);
        }
      }

      const uint32_t ex_mask = sm.sel[wg].meta[9];
      if (ex_mask != 0u) {
        const bool m_single_ex = (sm.sel[wg].meta[1] <= 3u);
        const uint32_t ok_flags = sm.sel[wg].meta[8];
        uint32_t ap = sm.sel[wg].meta[15] & 3u;
        const uint32_t p0_mask = m_single_ex ? 0x07u : 0x15u;
        if ((ex_mask & p0_mask) != 0u) {
          ap = exact_recover_4pass_128<kScaleF32>(
              sm, p.k_scales_f32, p.out, p.split_out, p.split_cnt, p.N, p.top_k, p.kv_splits,
              tmem_base, ap, wg, 0u, (ok_flags & 1u) == 0u, tid_wg);
        }
        if (!m_single_ex && (ex_mask & 0x2Au) != 0u) {
          ap = exact_recover_4pass_128<kScaleF32>(
              sm, p.k_scales_f32, p.out, p.split_out, p.split_cnt, p.N, p.top_k, p.kv_splits,
              tmem_base, ap, wg, 1u, (ok_flags & 2u) == 0u, tid_wg);
        }
        bar_sync(bar_id, 128u);
        if (tid_wg == 0u) {
          const uint32_t eqs = sm.sel[wg].meta[12];
          sm.sel[wg].meta[15] = (sm.sel[wg].meta[15] & ~3u) | (ap & 3u);
          mbar_arrive(&sm.q_empty[eqs]);
        }
      }

      bar_sync(bar_id, 128u);
      if (tid_wg == 0u) {
        sm.sel[wg].meta[14] += 1u;
        uint32_t rp = sm.sel[wg].meta[15];
        Ring<kQStages> qr{(rp >> 2) & 1u, (rp >> 3) & 1u};
        qr.advance();
        sm.sel[wg].meta[15] = (rp & 3u) | (qr.stage << 2) | (qr.phase << 3);
      }
      bar_sync(bar_id, 128u);
    }
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");

    if (warp_id == kEpiWarps) {
      // Warp 12: Double-buffered Q TMA Producer + pre-scaled weights + pre-transposed q_scales
      const uint32_t total_qh = p.M * kNumHeads;
      Ring<kQStages> q_ring;
      uint32_t wave = 0u;
      uint32_t m0 = 0u, b_rows = 0u, split_id = 0u;

      while (next_work_item(p, wave, m0, b_rows, split_id)) {
        const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
        if (br.active_mask == 0u) continue;

        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&sm.q_empty[qs], q_ring.phase ^ 1u);
        __syncwarp();

        const uint32_t qh0 = m0 * kNumHeads;
        if (elect_one_lane()) {
          sm.need_exact[qs] = 0u;
          mbar_arrive_expect_tx(&sm.q_full[qs], S::kQBytes);
          tma_load_2d(to_shared(sm.q[qs]), &tmap_q, 0, static_cast<int32_t>(qh0), &sm.q_full[qs]);
        }
#pragma unroll
        for (uint32_t r = 0u; r < kMaxQBlk; ++r) {
          if (r < b_rows) {
            const uint32_t idx = qh0 + r * kNumHeads + lane_id;
            sm.weights[qs][r][lane_id] = 0.5f * __ldg(p.weights + idx);
          }
        }
        if constexpr (!kScaleF32) {
          if (p.has_q_scales != 0u) {
            const uint32_t i0 = qh0 + lane_id;
            const uint32_t a0 = (i0 + 0u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 0u) : kUnitUe8m0x4;
            const uint32_t a1 = (i0 + 32u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 32u) : kUnitUe8m0x4;
            const uint32_t a2 = (i0 + 64u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 64u) : kUnitUe8m0x4;
            const uint32_t a3 = (i0 + 96u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 96u) : kUnitUe8m0x4;
            reinterpret_cast<uint4*>(sm.sf_q[qs][0])[lane_id] = make_uint4(a0, a1, a2, a3);
            if (b_rows > 4u) {
              const uint32_t b0 = (i0 + 128u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 128u) : kUnitUe8m0x4;
              const uint32_t b1 = (i0 + 160u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 160u) : kUnitUe8m0x4;
              reinterpret_cast<uint4*>(sm.sf_q[qs][1])[lane_id] = make_uint4(b0, b1, kUnitUe8m0x4, kUnitUe8m0x4);
            }
            fence_proxy_async_shared();
          }
        }
        __syncwarp();
        if (elect_one_lane()) mbar_arrive(&sm.q_full[qs]);
        q_ring.advance();
      }
    } else if (warp_id == kEpiWarps + 1u) {
      // Warp 13: KV TMA Producer + pre-transposed k_scales
      Ring<kKVStages> k_ring;
      Ring<kQStages> q_ring;
      uint32_t wave = 0u;
      uint32_t m0 = 0u, b_rows = 0u, split_id = 0u;

      auto load_k_tile = [&](uint32_t k0) {
        const uint32_t ks = k_ring.stage;
        mbar_wait_parity(&sm.k_empty[ks], k_ring.phase ^ 1u);
        __syncwarp();
        if (elect_one_lane()) {
          mbar_arrive_expect_tx(&sm.k_full[ks], kKBoxTx);
          tma_load_2d(to_shared(sm.kv[ks]), &tmap_k, 0, static_cast<int32_t>(k0), &sm.k_full[ks]);
        }
        if constexpr (!kScaleF32) {
          const uint32_t ki = k0 + lane_id;
          const uint32_t s0 = (ki + 0u < p.N) ? __ldg(p.k_scales_u32 + ki + 0u) : kUnitUe8m0x4;
          const uint32_t s1 = (ki + 32u < p.N) ? __ldg(p.k_scales_u32 + ki + 32u) : kUnitUe8m0x4;
          const uint32_t s2 = (ki + 64u < p.N) ? __ldg(p.k_scales_u32 + ki + 64u) : kUnitUe8m0x4;
          const uint32_t s3 = (ki + 96u < p.N) ? __ldg(p.k_scales_u32 + ki + 96u) : kUnitUe8m0x4;
          reinterpret_cast<uint4*>(sm.sf_k[ks])[lane_id] = make_uint4(s0, s1, s2, s3);
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one_lane()) mbar_arrive(&sm.k_full[ks]);
        }
        k_ring.advance();
      };

      while (next_work_item(p, wave, m0, b_rows, split_id)) {
        const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
        if (br.active_mask == 0u) continue;

        const uint32_t T = br.num_k_tiles;
        const uint32_t S_tiles = (T < kSampTiles) ? T : kSampTiles;
        const uint32_t step = T / S_tiles;
        for (uint32_t u = 0u; u < S_tiles; ++u) {
          load_k_tile(br.block_ks + u * step * kKTile);
        }
        if (T > S_tiles) {
          PhaseBStepper stepper(br.block_ks, S_tiles, step);
          for (uint32_t r = 0u; r < T - S_tiles; ++r) {
            load_k_tile(stepper.next_k0());
          }
        }
        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&sm.q_done[qs], q_ring.phase);
        const uint32_t ex_mask = sm.need_exact[qs];
        __syncwarp();
        if (elect_one_lane()) mbar_arrive(&sm.q_empty[qs]);
        q_ring.advance();
        if (ex_mask != 0u) {
          const uint32_t ex_passes = (b_rows <= 3u)
              ? 4u
              : ((((ex_mask & 0x15u) != 0u) ? 4u : 0u) + (((ex_mask & 0x2Au) != 0u) ? 4u : 0u));
          for (uint32_t pass = 0u; pass < ex_passes; ++pass) {
            for (uint32_t t = 0u; t < T; ++t) {
              load_k_tile(br.block_ks + t * kKTile);
            }
          }
        }
      }
    } else if (warp_id == kEpiWarps + 2u) {
      // Warp 14: Pure tcgen05.cp + Dynamic-N tcgen05.mma Issuer (2 Q stages x 2 TMEM Acc stages)
      const uint32_t tmem_sf_q_base = tmem_base + S::kTmemSfQBase;
      if constexpr (!kScaleF32 && !kIsMxfp4) {
        if (p.has_q_scales == 0u) {
          reinterpret_cast<uint4*>(sm.sf_unit)[lane_id] =
              make_uint4(kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4);
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one_lane()) {
            const uint64_t udesc = TCGen05::make_sf_desc(sm.sf_unit);
            TCGen05::cp_32x128b_warpx4(tmem_sf_q_base, udesc);
            TCGen05::cp_32x128b_warpx4(tmem_sf_q_base + 4u, udesc);
          }
        }
      }

      Ring<kKVStages> k_ring;
      Ring<2u> acc_ring;
      Ring<kQStages> q_ring;
      uint32_t wave = 0u;
      uint32_t m0 = 0u, b_rows = 0u, split_id = 0u;

      auto run_mma_tiles = [&](uint32_t n_tiles, uint32_t mma_n, uint64_t b_desc, uint32_t tmem_sf_q) {
        for (uint32_t t = 0u; t < n_tiles; ++t) {
          const uint32_t ks = k_ring.stage;
          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&sm.k_full[ks], k_ring.phase);
          mbar_wait_parity(&sm.acc_empty[as], acc_ring.phase ^ 1u);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          if (elect_one_lane()) {
            const uint32_t tmem_sf_a = tmem_base + S::kTmemSfKBase + ks * 4u;
            if constexpr (!kScaleF32) {
              TCGen05::cp_32x128b_warpx4(tmem_sf_a, TCGen05::make_sf_desc(sm.sf_k[ks]));
            }
            const uint64_t a_desc =
                kIsMxfp4 ? TCGen05::make_sw64_desc(sm.kv[ks]) : TCGen05::make_sw128_desc(sm.kv[ks]);
            issue_mma_d128<kScaleF32>(tmem_base + as * kMaxMmaN, a_desc, b_desc, tmem_sf_a, tmem_sf_q, mma_n);
            TCGen05::commit(&sm.acc_full[as]);
            TCGen05::commit(&sm.k_empty[ks]);
          }
          acc_ring.advance();
          k_ring.advance();
        }
      };

      while (next_work_item(p, wave, m0, b_rows, split_id)) {
        const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
        if (br.active_mask == 0u) continue;

        const uint32_t qs = q_ring.stage;
        mbar_wait_parity(&sm.q_full[qs], q_ring.phase);
        __syncwarp();

        const uint32_t tmem_sf_q = (p.has_q_scales != 0u) ? (tmem_sf_q_base + qs * 8u) : tmem_sf_q_base;
        if constexpr (!kScaleF32) {
          if (p.has_q_scales != 0u && elect_one_lane()) {
            TCGen05::cp_32x128b_warpx4(tmem_sf_q, TCGen05::make_sf_desc(sm.sf_q[qs][0]));
            if (b_rows > 4u) {
              TCGen05::cp_32x128b_warpx4(tmem_sf_q + 4u, TCGen05::make_sf_desc(sm.sf_q[qs][1]));
            }
          }
        }

        const uint64_t b_desc =
            kIsMxfp4 ? TCGen05::make_sw64_desc(sm.q[qs]) : TCGen05::make_sw128_desc(sm.q[qs]);
        const uint32_t mma_n = b_rows * kNumHeads;
        run_mma_tiles(br.num_k_tiles, mma_n, b_desc, tmem_sf_q);

        __syncwarp();
        if (elect_one_lane()) TCGen05::commit(&sm.q_done[qs]);
        mbar_wait_parity(&sm.q_done[qs], q_ring.phase);
        const uint32_t ex_mask = sm.need_exact[qs];

        if (ex_mask != 0u) {
          const uint32_t ex_passes = (b_rows <= 3u)
              ? 4u
              : ((((ex_mask & 0x15u) != 0u) ? 4u : 0u) + (((ex_mask & 0x2Au) != 0u) ? 4u : 0u));
          run_mma_tiles(ex_passes * br.num_k_tiles, mma_n, b_desc, tmem_sf_q);
          __syncwarp();
          if (elect_one_lane()) TCGen05::commit(&sm.q_empty[qs]);
        } else {
          __syncwarp();
          if (elect_one_lane()) mbar_arrive(&sm.q_empty[qs]);
        }
        q_ring.advance();
      }

      __syncwarp();
      if (elect_one_lane()) TCGen05::commit(&sm.drain_bar);
      mbar_wait_parity(&sm.drain_bar, 0u);
    }
  }

  pdl_launch_dependents();
  __syncthreads();
  if (warp_id == kEpiWarps + 2u) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
  }
#else
  (void)tmap_q;
  (void)tmap_k;
  (void)p;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// Stage 2: 0-Spill 512-Thread Register-Resident Exact Split-N Merge (`kv_splits in 2..4`)
//   1 CTA (512 threads = 16 warps) per query row `m`. Issues all `kMaxSplits * 4` `LDG.E.64`
//   loads up front for full MLP -> 1-pass 1024-bin radix + fused bitonic-b0 + 1-shot `int4` write!
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

struct alignas(128) MergeSmem {
  uint32_t hist[2048u];       // 8 KiB: 1024/2048-bin hist | coalesced output staging `sh_out[2048]`
  uint32_t tie_keys[128u];    // 512 B
  uint32_t tie_buf[128u];     // 512 B
  uint32_t warp_sum[16u];
  uint32_t warp_min[16u];
  uint32_t warp_min_pos[16u];
  uint32_t warp_pos_cnt[16u];
  WgMatch match;
  uint32_t gt_cnt;
  uint32_t tie_cnt;
};

template <uint32_t kBins>
__device__ __forceinline__ void zero_hist_512(uint32_t* hist, uint32_t tid) {
  static_assert(kBins == 1024u || kBins == 2048u, "kBins must be 1024 or 2048");
  uint4* h4 = reinterpret_cast<uint4*>(hist);
  if constexpr (kBins == 1024u) {
    if (tid < 256u) h4[tid] = make_uint4(0u, 0u, 0u, 0u);
  } else {
    h4[tid] = make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ uint32_t scan_warps_16(const uint32_t* warp_sum, uint32_t lane, uint32_t w, uint32_t& total) {
  uint32_t v = (lane < 16u) ? warp_sum[lane] : 0u;
#pragma unroll
  for (uint32_t d = 1u; d < 16u; d <<= 1u) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, d);
    if (lane >= d) v += up;
  }
  total = __shfl_sync(0xFFFFFFFFu, v, 15);
  return (w > 0u) ? __shfl_sync(0xFFFFFFFFu, v, w - 1u) : 0u;
}

template <uint32_t kBins>
__device__ __forceinline__ void find_threshold_bin_512(
    const uint32_t* hist, uint32_t* warp_sum, uint32_t target, WgMatch& out_match, uint32_t tid) {
  static_assert(kBins == 1024u || kBins == 2048u, "kBins must be 1024 or 2048");
  constexpr uint32_t kPer = kBins / 512u;
  const uint32_t lane = tid & 31u;
  const uint32_t w = tid >> 5;
  const uint32_t base = tid * kPer;

  uint32_t cs[kPer];
  uint32_t local_sum = 0u;
  if constexpr (kPer == 2u) {
    const uint2 v = reinterpret_cast<const uint2*>(hist)[tid];
    cs[0] = v.x; cs[1] = v.y;
    local_sum = v.x + v.y;
  } else {
    const uint4 v = reinterpret_cast<const uint4*>(hist)[tid];
    cs[0] = v.x; cs[1] = v.y; cs[2] = v.z; cs[3] = v.w;
    local_sum = v.x + v.y + v.z + v.w;
  }
  const uint32_t w_incl = warp_inclusive_sum(lane, local_sum);
  if (lane == 31u) warp_sum[w] = w_incl;
  __syncthreads();

  uint32_t total = 0u;
  const uint32_t bw = scan_warps_16(warp_sum, lane, w, total);
  uint32_t above = total - (bw + w_incl);
  if (above < target && above + local_sum >= target) {
#pragma unroll
    for (int i = static_cast<int>(kPer) - 1; i >= 0; --i) {
      const uint32_t c = cs[i];
      if (above + c >= target) {
        out_match = WgMatch{base + static_cast<uint32_t>(i), above, c, 0u};
        break;
      }
      above += c;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void writeout_stage_512(
    const int32_t* sh_out, int32_t* out_row, uint32_t top_k, uint32_t tid) {
  if (((top_k & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
    const uint32_t n4 = top_k >> 2;
    const int4* src4 = reinterpret_cast<const int4*>(sh_out);
    int4* dst4 = reinterpret_cast<int4*>(out_row);
    if (tid < n4) dst4[tid] = src4[tid];
  } else {
    for (uint32_t i = tid; i < top_k; i += 512u) out_row[i] = sh_out[i];
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kMaxSplits>
__global__ void __launch_bounds__(512u, 1) merge_splits_topk_kernel(
    const uint2* __restrict__ split_out,
    const uint32_t* __restrict__ split_cnt,
    const int32_t* __restrict__ cu_ks,
    const int32_t* __restrict__ cu_ke,
    int32_t* __restrict__ out,
    uint32_t N,
    uint32_t top_k,
    uint32_t kv_splits) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kRegChunks = kMaxSplits * 4u;  // 8 for S<=2, 16 for S<=4

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t w = tid >> 5;
  const uint32_t lmask = get_lanemask_lt();

  const int32_t n_i32 = static_cast<int32_t>(N);
  int32_t ks = __ldg(cu_ks + m);
  int32_t ke = __ldg(cu_ke + m);
  if (ks < 0) ks = 0;
  if (ks > n_i32) ks = n_i32;
  if (ke < ks) ke = ks;
  if (ke > n_i32) ke = n_i32;
  if (static_cast<uint32_t>(ke - ks) <= top_k) return;

  __shared__ MergeSmem s;
  uint32_t* const hist = s.hist;
  int32_t* const sh_out = reinterpret_cast<int32_t*>(s.hist);
  int32_t* const out_row = out + uint64_t(m) * top_k;

  // Phase 1: Issue ALL `kRegChunks` independent `LDG.E.64` loads up front for maximum MLP!
  uint32_t rk[kRegChunks];
  uint32_t ri[kRegChunks];
  uint32_t vmask = 0u;
  uint32_t total = 0u;

  const uint64_t row_split_base = uint64_t(m) * kv_splits;
#pragma unroll
  for (uint32_t sp = 0u; sp < kMaxSplits; ++sp) {
    const uint32_t cnt = (sp < kv_splits) ? __ldg(split_cnt + row_split_base + sp) : 0u;
    const uint2* const sp_ptr = split_out + (row_split_base + sp) * top_k;
    total += cnt;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t c = sp * 4u + k;
      const uint32_t j = k * 512u + tid;
      if (j < cnt) {
        const uint2 cv = __ldg(sp_ptr + j);
        rk[c] = cv.x;
        ri[c] = cv.y;
        vmask |= (1u << c);
      } else {
        rk[c] = 0u;
        ri[c] = 0u;
      }
    }
  }

  // Phase 2: Local min/max/pos reduction + overlapped 1024-bin hist zeroing!
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  uint32_t w_min_pos = 0xFFFFFFFFu;
  uint32_t w_pos_cnt = 0u;
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    if (((vmask >> c) & 1u) != 0u) {
      const uint32_t ok = rk[c];
      if (ok < w_min) w_min = ok;
      if (ok > w_max) w_max = ok;
      if (ok >= 0x80000000u) {
        ++w_pos_cnt;
        if (ok < w_min_pos) w_min_pos = ok;
      }
    }
  }
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);
  w_min_pos = warp_reduce_min(w_min_pos);
  w_pos_cnt = warp_reduce_sum(w_pos_cnt);

  if (lane == 0u) {
    s.warp_min[w] = w_min;
    s.warp_sum[w] = w_max;
    s.warp_min_pos[w] = w_min_pos;
    s.warp_pos_cnt[w] = w_pos_cnt;
  }
  if (tid == 0u) s.tie_cnt = 0u;
  zero_hist_512<2048u>(hist, tid);
  __syncthreads();

  const uint32_t g_min = warp_reduce_min((lane < 16u) ? s.warp_min[lane] : 0xFFFFFFFFu);
  const uint32_t g_max = warp_reduce_max((lane < 16u) ? s.warp_sum[lane] : 0u);
  const uint32_t g_min_pos = warp_reduce_min((lane < 16u) ? s.warp_min_pos[lane] : 0xFFFFFFFFu);
  const uint32_t total_pos = warp_reduce_sum((lane < 16u) ? s.warp_pos_cnt[lane] : 0u);

  if (total <= top_k) {
    if (tid == 0u) s.gt_cnt = 0u;
    __syncthreads();
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      const bool valid = ((vmask >> c) & 1u) != 0u;
      emit_i32_128(valid, static_cast<int32_t>(ri[c]), s.gt_cnt, sh_out, lane, lmask);
    }
    __syncthreads();
    for (uint32_t j = total + tid; j < top_k; j += 512u) sh_out[j] = -1;
    __syncthreads();
    writeout_stage_512(sh_out, out_row, top_k, tid);
    return;
  }

  if (g_min < g_max) {
    const bool pos_only = (total_pos >= top_k) && (g_min_pos < g_max);
    const uint32_t lo_key = pos_only ? g_min_pos : g_min;
    const uint32_t span = g_max - lo_key;
    const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
    const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      if ((((vmask >> c) & 1u) != 0u) && rk[c] >= lo_key) {
        atomicAdd(&hist[(rk[c] - lo_key) >> shift0], 1u);
      }
    }
    __syncthreads();
    find_threshold_bin_512<2048u>(hist, s.warp_sum, top_k, s.match, tid);

    const uint32_t b0 = s.match.bin;
    const uint32_t above0 = s.match.above;
    const uint32_t eq0 = s.match.eq;
    const uint32_t rem0 = top_k - above0;

    if (eq0 == rem0 || eq0 <= 128u) {
      const bool take_b0_all = (eq0 == rem0);
      const bool skip_hi = !take_b0_all && (above0 == 0u);
      const uint32_t thresh_key = skip_hi ? 0u : (lo_key + ((take_b0_all ? b0 : (b0 + 1u)) << shift0));

      uint32_t w_hits = 0u;
      uint32_t hi_bits = 0u;
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const bool valid = ((vmask >> c) & 1u) != 0u;
        if (!skip_hi) {
          const bool hit = valid && (rk[c] >= thresh_key);
          if (hit) hi_bits |= (1u << c);
          w_hits += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, hit)));
        }
        if (!take_b0_all) {
          const bool in_b0 = valid && (rk[c] >= lo_key) && (((rk[c] - lo_key) >> shift0) == b0);
          if (__any_sync(0xFFFFFFFFu, in_b0)) {
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, in_b0);
            uint32_t tb = 0u;
            if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
            tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
            if (in_b0) {
              const uint32_t p = tb + static_cast<uint32_t>(__popc(mk & lmask));
              s.tie_keys[p] = rk[c];
              s.tie_buf[p] = ri[c];
            }
          }
        }
      }
      if (lane == 0u) s.warp_sum[w] = w_hits;
      __syncthreads();

      if (!take_b0_all) {
        bitonic_sort_kv<true>(s.tie_keys, s.tie_buf, s.tie_cnt, rem0, tid);
      }

      uint32_t dummy_tot = 0u;
      uint32_t w_out_pos = scan_warps_16(s.warp_sum, lane, w, dummy_tot);

      if (!skip_hi) {
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool hit = ((hi_bits >> c) & 1u) != 0u;
          if (__any_sync(0xFFFFFFFFu, hit)) {
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
            if (hit) sh_out[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(ri[c]);
            w_out_pos += static_cast<uint32_t>(__popc(mk));
          }
        }
      }
      if (!take_b0_all && tid < rem0) sh_out[above0 + tid] = static_cast<int32_t>(s.tie_buf[tid]);
      __syncthreads();
      writeout_stage_512(sh_out, out_row, top_k, tid);
      return;
    }

    // Rare clustered-bin refinement (`eq0 > 128`, 11 + 11 + 10 = 32 bits):
    uint32_t total_gt = above0;
    uint32_t total_eq = eq0;
    uint32_t rem = rem0;
    uint32_t pivot = lo_key + (b0 << shift0);
    bool exact_ge = false;

    if (shift0 > 0u) {
      const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
      zero_hist_512<2048u>(hist, tid);
      __syncthreads();
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        if ((((vmask >> c) & 1u) != 0u) && rk[c] >= lo_key) {
          const uint32_t d = rk[c] - lo_key;
          if ((d >> shift0) == b0) atomicAdd(&hist[(d - (b0 << shift0)) >> shift1], 1u);
        }
      }
      __syncthreads();
      find_threshold_bin_512<2048u>(hist, s.warp_sum, rem, s.match, tid);
      const uint32_t b1 = s.match.bin;
      total_gt += s.match.above;
      total_eq = s.match.eq;
      rem -= s.match.above;
      pivot = lo_key + (b0 << shift0) + (b1 << shift1);
      exact_ge = (total_eq == rem);

      if (shift1 > 0u && !exact_ge) {
        zero_hist_512<1024u>(hist, tid);
        __syncthreads();
        const uint32_t p22 = (b0 << 11) | b1;
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if ((((vmask >> c) & 1u) != 0u) && rk[c] >= lo_key) {
            const uint32_t d = rk[c] - lo_key;
            if ((d >> shift1) == p22) atomicAdd(&hist[d - (p22 << shift1)], 1u);
          }
        }
        __syncthreads();
        find_threshold_bin_512<1024u>(hist, s.warp_sum, rem, s.match, tid);
        pivot = lo_key + (p22 << shift1) + s.match.bin;
        total_gt += s.match.above;
        total_eq = s.match.eq;
      }
    }

    const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
    const bool take_all_ge = exact_ge || (need_ties == total_eq);
    const bool use_stage = take_all_ge || (total_eq <= 128u);

    if (tid == 0u) s.gt_cnt = 0u;
    __syncthreads();
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      const bool hit = (((vmask >> c) & 1u) != 0u) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot));
      if (use_stage) emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, sh_out, lane, lmask);
      else           emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
    }
    __syncthreads();

    if (!take_all_ge && need_ties > 0u) {
      if (total_eq <= 128u) {
        if (tid == 0u) s.tie_cnt = 0u;
        __syncthreads();
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool is_t = (((vmask >> c) & 1u) != 0u) && (rk[c] == pivot);
          const uint32_t mk = __ballot_sync(0xFFFFFFFFu, is_t);
          if (mk != 0u) {
            uint32_t tb = 0u;
            if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
            tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
            if (is_t) s.tie_buf[tb + static_cast<uint32_t>(__popc(mk & lmask))] = ri[c];
          }
        }
        __syncthreads();
        bitonic_sort_idx<true>(s.tie_buf, s.tie_cnt, tid);
        if (tid < need_ties) sh_out[total_gt + tid] = static_cast<int32_t>(s.tie_buf[tid]);
        __syncthreads();
      } else {
        if (tid == 0u) s.gt_cnt = total_gt;
        zero_hist_512<2048u>(hist, tid);
        __syncthreads();
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if ((((vmask >> c) & 1u) != 0u) && rk[c] == pivot) atomicAdd(&hist[(~ri[c]) >> 21], 1u);
        }
        __syncthreads();
        find_threshold_bin_512<2048u>(hist, s.warp_sum, need_ties, s.match, tid);
        const uint32_t ib0 = s.match.bin;
        uint32_t irem = need_ties - s.match.above;
        uint32_t inv_piv = ib0 << 21;
        if (s.match.eq != irem) {
          zero_hist_512<2048u>(hist, tid);
          __syncthreads();
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if ((((vmask >> c) & 1u) != 0u) && rk[c] == pivot) {
              const uint32_t ik = ~ri[c];
              if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
            }
          }
          __syncthreads();
          find_threshold_bin_512<2048u>(hist, s.warp_sum, irem, s.match, tid);
          const uint32_t ib1 = s.match.bin;
          irem -= s.match.above;
          inv_piv = (ib0 << 21) | (ib1 << 10);
          if (s.match.eq != irem) {
            zero_hist_512<1024u>(hist, tid);
            __syncthreads();
            const uint32_t ip22 = (ib0 << 11) | ib1;
#pragma unroll
            for (uint32_t c = 0u; c < kRegChunks; ++c) {
              if ((((vmask >> c) & 1u) != 0u) && rk[c] == pivot) {
                const uint32_t ik = ~ri[c];
                if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
              }
            }
            __syncthreads();
            find_threshold_bin_512<1024u>(hist, s.warp_sum, irem, s.match, tid);
            inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
          }
        }
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          const bool hit = (((vmask >> c) & 1u) != 0u) && (rk[c] == pivot) && ((~ri[c]) >= inv_piv);
          emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
        }
        __syncthreads();
      }
    }
    if (use_stage) writeout_stage_512(sh_out, out_row, top_k, tid);
    return;
  }

  // All keys identical (`g_min == g_max`), tie-break by smallest `rel_idx` (`~ri`).
  if (tid == 0u) s.gt_cnt = 0u;
  zero_hist_512<2048u>(hist, tid);
  __syncthreads();
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    if (((vmask >> c) & 1u) != 0u) atomicAdd(&hist[(~ri[c]) >> 21], 1u);
  }
  __syncthreads();
  find_threshold_bin_512<2048u>(hist, s.warp_sum, top_k, s.match, tid);
  const uint32_t ib0 = s.match.bin;
  uint32_t irem = top_k - s.match.above;
  uint32_t inv_piv = ib0 << 21;
  if (s.match.eq != irem) {
    zero_hist_512<2048u>(hist, tid);
    __syncthreads();
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      if (((vmask >> c) & 1u) != 0u) {
        const uint32_t ik = ~ri[c];
        if ((ik >> 21) == ib0) atomicAdd(&hist[(ik >> 10) & 0x7FFu], 1u);
      }
    }
    __syncthreads();
    find_threshold_bin_512<2048u>(hist, s.warp_sum, irem, s.match, tid);
    const uint32_t ib1 = s.match.bin;
    irem -= s.match.above;
    inv_piv = (ib0 << 21) | (ib1 << 10);
    if (s.match.eq != irem) {
      zero_hist_512<1024u>(hist, tid);
      __syncthreads();
      const uint32_t ip22 = (ib0 << 11) | ib1;
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        if (((vmask >> c) & 1u) != 0u) {
          const uint32_t ik = ~ri[c];
          if ((ik >> 10) == ip22) atomicAdd(&hist[ik & 0x3FFu], 1u);
        }
      }
      __syncthreads();
      find_threshold_bin_512<1024u>(hist, s.warp_sum, irem, s.match, tid);
      inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
    }
  }
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    const bool hit = (((vmask >> c) & 1u) != 0u) && ((~ri[c]) >= inv_piv);
    emit_i32_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
  }
#else
  (void)split_out; (void)split_cnt; (void)cu_ks; (void)cu_ke; (void)out;
  (void)N; (void)top_k; (void)kv_splits;
  __trap();
#endif
}

__global__ void fill_minus_one_kernel(int32_t* out, uint64_t total) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) out[i] = -1;
}

// ---------------------------------------------------------------------------
// Host Caching, TMA Descriptor Construction & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

inline CUtensorMap make_tma_2d(
    const void* base,
    CUtensorMapSwizzle swizzle,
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
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2u,
      const_cast<void*>(base),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with CUresult=" << static_cast<int>(res);
  return tmap;
}

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cache[dev_id].load(std::memory_order_acquire);
    if (v != 0u) return v;
    int sm = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
    v = static_cast<uint32_t>(sm);
    cache[dev_id].store(v, std::memory_order_release);
    return v;
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm);
}

template <typename KernelFn>
inline void ensure_smem_configured_fn(KernelFn fn, std::atomic<uint8_t>* cache, int dev_id, size_t smem_bytes) {
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (cache[dev_id].load(std::memory_order_acquire) != 0u) return;
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    cache[dev_id].store(1u, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  }
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

template <bool kScaleF32, bool kShortSample>
inline void launch_unified_impl(
    int dev_id, uint32_t grid, const CUtensorMap& tmap_q, const CUtensorMap& tmap_k,
    const FusedMqaParams& p, cudaStream_t stream) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  constexpr size_t kSmemBytes = sizeof(UnifiedSmem) + 1024u;
  ensure_smem_configured_fn(fused_mqa_topk_unified_kernel<kScaleF32, kShortSample>, configured, dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid, 1u, 1u);
  cfg.blockDim = dim3(512u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, fused_mqa_topk_unified_kernel<kScaleF32, kShortSample>, tmap_q, tmap_k, p));
}

template <bool kScaleF32>
inline void dispatch_fused_mqa(
    bool short_sample, int dev_id, uint32_t grid, const CUtensorMap& tmap_q, const CUtensorMap& tmap_k,
    const FusedMqaParams& p, cudaStream_t stream) {
  if (short_sample) launch_unified_impl<kScaleF32, true>(dev_id, grid, tmap_q, tmap_k, p, stream);
  else              launch_unified_impl<kScaleF32, false>(dev_id, grid, tmap_q, tmap_k, p, stream);
}

void RunDsaFusedMqaTopkPrefill(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView k_scales,
    tvm::ffi::TensorView q_scales,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView cu_seqlen_ks,
    tvm::ffi::TensorView cu_seqlen_ke,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace_u8,
    int32_t top_k,
    int32_t has_q_scales) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK(is_u8(q) && is_u8(k));
  if constexpr (kIsMxfp4) {
    TVM_FFI_ICHECK(is_i32(k_scales));
    TVM_FFI_ICHECK_NE(has_q_scales, 0);
  } else {
    TVM_FFI_ICHECK(is_i32(k_scales) || is_fp32(k_scales));
    if (is_fp32(k_scales)) {
      TVM_FFI_ICHECK_EQ(has_q_scales, 0);
    }
  }
  TVM_FFI_ICHECK(is_fp32(weights) && is_i32(cu_seqlen_ks) && is_i32(cu_seqlen_ke) && is_i32(out));
  TVM_FFI_ICHECK(is_u8(workspace_u8));

  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k.ndim(), 2);
  TVM_FFI_ICHECK(q.IsContiguous() && k.IsContiguous() && k_scales.IsContiguous());
  TVM_FFI_ICHECK(weights.IsContiguous() && cu_seqlen_ks.IsContiguous() && cu_seqlen_ke.IsContiguous());
  TVM_FFI_ICHECK(out.IsContiguous() && workspace_u8.IsContiguous());

  const int64_t M64 = q.size(0);
  const int64_t N64 = k.size(0);
  TVM_FFI_ICHECK_GE(M64, 0);
  TVM_FFI_ICHECK_GE(N64, 0);
  TVM_FFI_ICHECK_EQ(q.size(1), static_cast<int64_t>(kNumHeads));
  TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kRowBytes));
  TVM_FFI_ICHECK_EQ(k.size(1), static_cast<int64_t>(kRowBytes));
  TVM_FFI_ICHECK_EQ(k_scales.ndim(), 1);
  TVM_FFI_ICHECK_EQ(k_scales.size(0), N64);
  TVM_FFI_ICHECK_EQ(weights.ndim(), 2);
  TVM_FFI_ICHECK_EQ(weights.size(0), M64);
  TVM_FFI_ICHECK_EQ(weights.size(1), static_cast<int64_t>(kNumHeads));
  TVM_FFI_ICHECK_EQ(cu_seqlen_ks.ndim(), 1);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ks.size(0), M64);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ke.ndim(), 1);
  TVM_FFI_ICHECK_EQ(cu_seqlen_ke.size(0), M64);
  TVM_FFI_ICHECK_GT(top_k, 0);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.size(0), M64);
  TVM_FFI_ICHECK_EQ(out.size(1), static_cast<int64_t>(top_k));

  if (has_q_scales != 0) {
    TVM_FFI_ICHECK(is_i32(q_scales) && q_scales.IsContiguous() && q_scales.ndim() == 2);
    TVM_FFI_ICHECK_EQ(q_scales.size(0), M64);
    TVM_FFI_ICHECK_EQ(q_scales.size(1), static_cast<int64_t>(kNumHeads));
  }

  if (M64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  if (N64 == 0) {
    const uint64_t total = uint64_t(M64) * uint64_t(top_k);
    const uint32_t threads = 256u;
    const uint32_t blocks = static_cast<uint32_t>((total + threads - 1ull) / threads);
    fill_minus_one_kernel<<<blocks, threads, 0, stream>>>(static_cast<int32_t*>(out.data_ptr()), total);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t tk = static_cast<uint32_t>(top_k);
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const uint32_t kv_splits = choose_kv_splits(M, N, tk, sm_count);
  const uint32_t num_q_blocks = (M + kMaxQBlk - 1u) / kMaxQBlk;

  uint32_t w_full = 0u, m_full = 0u, g_tail = 0u, q_tail = 0u, rem_tail = 0u;
  uint32_t grid = 0u, slab_rows_per_cta = 0u;
  if (kv_splits > 1u) {
    const uint64_t total_items = uint64_t(num_q_blocks) * uint64_t(kv_splits);
    grid = static_cast<uint32_t>(std::min<uint64_t>(sm_count, total_items));
    slab_rows_per_cta = kMaxQBlk;
  } else {
    w_full = M / (sm_count * kMaxQBlk);
    m_full = w_full * sm_count * kMaxQBlk;
    const uint32_t R = M - m_full;
    g_tail = (R < sm_count) ? R : sm_count;
    q_tail = (g_tail > 0u) ? (R / g_tail) : 0u;
    rem_tail = (g_tail > 0u) ? (R - q_tail * g_tail) : 0u;
    grid = (w_full > 0u) ? sm_count : g_tail;
    slab_rows_per_cta = (w_full > 0u) ? kMaxQBlk : (q_tail + ((rem_tail > 0u) ? 1u : 0u));
  }

  const uint64_t need_ws = compute_workspace_bytes(M, grid, slab_rows_per_cta, kv_splits, tk);
  TVM_FFI_ICHECK_GE(uint64_t(workspace_u8.numel()), need_ws)
      << "workspace_u8 too small: got " << workspace_u8.numel() << ", need " << need_ws;

  const uint64_t slab_bytes =
      align_up_256(uint64_t(grid) * slab_rows_per_cta * kSlabU32PerRow * sizeof(uint32_t));
  const uintptr_t ws_base = align_up_256(reinterpret_cast<uintptr_t>(workspace_u8.data_ptr()));
  uint2* const slab_ptr = reinterpret_cast<uint2*>(ws_base);
  uint2* const split_out_ptr = (kv_splits > 1u) ? reinterpret_cast<uint2*>(ws_base + slab_bytes) : nullptr;
  const uint64_t split_out_bytes =
      (kv_splits > 1u) ? align_up_256(uint64_t(M) * kv_splits * tk * sizeof(uint2)) : 0ull;
  uint32_t* const split_cnt_ptr =
      (kv_splits > 1u) ? reinterpret_cast<uint32_t*>(ws_base + slab_bytes + split_out_bytes) : nullptr;

  constexpr CUtensorMapSwizzle kSwizzle =
      kIsMxfp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUtensorMap tmap_q = make_tma_2d(
      q.data_ptr(), kSwizzle, kRowBytes, uint64_t(M) * kNumHeads, kRowBytes, kRowBytes, kMaxMmaN);
  const CUtensorMap tmap_k = make_tma_2d(
      k.data_ptr(), kSwizzle, kRowBytes, uint64_t(N), kRowBytes, kRowBytes, kKTile);

  FusedMqaParams p{};
  p.k_scales_u32 = is_i32(k_scales) ? static_cast<const uint32_t*>(k_scales.data_ptr()) : nullptr;
  p.k_scales_f32 = is_fp32(k_scales) ? static_cast<const float*>(k_scales.data_ptr()) : nullptr;
  p.q_scales_u32 = (has_q_scales != 0) ? static_cast<const uint32_t*>(q_scales.data_ptr()) : nullptr;
  p.weights = static_cast<const float*>(weights.data_ptr());
  p.cu_ks = static_cast<const int32_t*>(cu_seqlen_ks.data_ptr());
  p.cu_ke = static_cast<const int32_t*>(cu_seqlen_ke.data_ptr());
  p.out = static_cast<int32_t*>(out.data_ptr());
  p.slab = slab_ptr;
  p.split_out = split_out_ptr;
  p.split_cnt = split_cnt_ptr;
  p.M = M;
  p.N = N;
  p.top_k = tk;
  p.kv_splits = kv_splits;
  p.num_q_blocks = num_q_blocks;
  p.w_full = w_full;
  p.m_full = m_full;
  p.g_tail = g_tail;
  p.q_tail = q_tail;
  p.rem_tail = rem_tail;
  p.slab_rows_per_cta = slab_rows_per_cta;
  p.has_q_scales = static_cast<uint8_t>(has_q_scales != 0 ? 1u : 0u);

  const uint32_t total_tiles = (N + kKTile - 1u) / kKTile;
  const uint32_t max_split_tiles = (total_tiles + kv_splits - 1u) / kv_splits;
  const bool short_sample = (max_split_tiles <= kShortMaxTiles);

  if constexpr (kIsMxfp4) {
    dispatch_fused_mqa<false>(short_sample, dev_id, grid, tmap_q, tmap_k, p, stream);
  } else {
    if (is_fp32(k_scales)) {
      dispatch_fused_mqa<true>(short_sample, dev_id, grid, tmap_q, tmap_k, p, stream);
    } else {
      dispatch_fused_mqa<false>(short_sample, dev_id, grid, tmap_q, tmap_k, p, stream);
    }
  }

  if (kv_splits > 1u) {
    if (kv_splits <= 2u) {
      merge_splits_topk_kernel<2u><<<M, 512u, 0, stream>>>(
          split_out_ptr, split_cnt_ptr, p.cu_ks, p.cu_ke, p.out, N, tk, kv_splits);
    } else {
      merge_splits_topk_kernel<4u><<<M, 512u, 0, stream>>>(
          split_out_ptr, split_cnt_ptr, p.cu_ks, p.cu_ke, p.out, N, tk, kv_splits);
    }
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
  }
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaFusedMqaTopkPrefill)
