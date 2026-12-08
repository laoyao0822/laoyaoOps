// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `dsa_fused_mqa_topk_prefill`:
//   Single-launch fused FP8 / MXFP4 MQA Indexer Logits + Exact Per-Row Top-K Selection without
//   ever materializing the `[M, N]` logits matrix in HBM.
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
// Unified 1-Pass Strided-Sample Online-Filtered Architecture (ALL N >= 1, ZERO Shape Whitelists):
//   - Disjoint `setmaxnreg` warp specialization (0 bytes stack frame, 0 bytes spill):
//       * `kQBlk = 6` (`M > 4 * sm_count`, 512t): 3 Epilogue/Select WGs (`setmaxnreg.inc 152`,
//         register-resident `hw[2][32]`, unified `M=128, N=192` `tcgen05.mma`, 2 TMEM stages,
//         `kKVStages = 8` FP8 / `14` MXFP4) + 1 Producer/MMA WG (`setmaxnreg.dec 56`).
//       * `kQBlk = 4` (`M <= 4 * sm_count`, 384t): 2 Epilogue/Select WGs (`setmaxnreg.inc 200`,
//         `M=128, N=128` `tcgen05.mma`, 2 TMEM stages) + 1 Producer/MMA WG (`setmaxnreg.dec 72`).
//   - Split 1.00x MMA Loop (ZERO SMEM traffic during MMA, ZERO integer division, ZERO branch divergence):
//       1. Loop 1 (`u = 0 .. S-1`, `S = min(12, T)` strided tiles = 1536 uniform samples/row):
//          pinned-pointer branchless predicated L1-hot `STG.E.64` into warp-private slab (`64 KiB/row`).
//       2. Between Loop 1 & Loop 2: decoupled-MLP 1024-bin `compute_tau_and_compact_128` with analytic
//          >=5.0-sigma margin finds `tau_f` and compacts samples in-place.
//       3. Loop 2 (`r = 0 .. T-S-1`, incremental `PhaseBStepper`): pinned-pointer branchless predicated
//          L1-hot `STG.E.64` (0 SMEM contention with `tcgen05.mma.ss`, 0 HBM logits writes!).
//       4. Per-WG Parallel Register-Resident 1-Pass 2048-Bin Radix + Bitonic-b0 Select (`select_cand_128`):
//          decoupled L1-hot `LDG.E.64` load into `rk[32]/ri[32]`, single 2048-bin radix pass + warp-0
//          register bitonic sort for `eq <= 32` (SMEM bitonic for `eq <= 128`), zero-atomic warp-private
//          pure-`STS` emit + coalesced `int4` writeout, OVERLAPPED with next Q-block!
//       5. Cold-path Exact 4-Pass Streaming Recovery (`exact_recover_4pass_128`): 100% bit-exact on
//          adversarial constant / all-tie / `top_k > 4096` rows for ANY `N`.

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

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
constexpr uint32_t kRowBytes = kIsMxfp4 ? 64u : 128u;
constexpr uint32_t kKTile = 128u;
constexpr uint32_t kSampleTiles = 12u;               // 12 strided tiles = 1536 uniform samples/row (384/warp)
constexpr uint32_t kWarpCandCap = 2048u;             // 2048 private uint2(val_bits, rel_idx) slots per warp
constexpr uint32_t kRowCandCap = 4u * kWarpCandCap;  // 8192 candidate pairs = 64 KiB/row
constexpr uint32_t kSlabU32PerRow = 2u * kRowCandCap;// 16384 u32 = 64 KiB/row
constexpr uint32_t kMaxFastTopK = 4096u;
constexpr uint32_t kTmemCols = 512u;
constexpr uint32_t kUnitUe8m0x4 = 0x7F7F7F7Fu;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kKBoxTx = kKTile * kRowBytes;

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

inline uint64_t compute_workspace_bytes(uint32_t grid_ctas, uint32_t q_blk) {
  return align_up_256(uint64_t(grid_ctas) * q_blk * kSlabU32PerRow * sizeof(uint32_t)) + 256ull;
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

  uint32_t M;
  uint32_t N;
  uint32_t top_k;
  uint32_t num_q_blocks;
  uint8_t has_q_scales;
};

struct alignas(16) WgMatch {
  uint32_t bin;
  uint32_t above;
  uint32_t eq;
  uint32_t pad;
};

// Compact 9.25 KiB per-WG select scratch (disjoint from sm.kv -> 8 FP8 / 14 MXFP4 KV stages!).
struct alignas(128) WgSelSmem {
  uint32_t hist[2048u];     // 8 KiB: 512-bin fast hist / 2048-bin fallback / coalesced SMEM output staging
  uint32_t tie_buf[128u];   // 512 B: bitonic tie-sort buffer for total_eq <= 128
  uint32_t warp_sum[4u];
  uint32_t warp_cnt[2u][4u];
  WgMatch match;
  uint32_t gt_cnt;
  uint32_t tie_cnt;
  uint32_t exact_gt_off;
  uint32_t exact_eq_off;
};

template <uint32_t kQBlk>
struct alignas(1024) UnifiedSmem {
  static_assert(kQBlk == 4u || kQBlk == 6u, "kQBlk must be 4 or 6");
  static constexpr uint32_t kNumEpiWgs = kQBlk / 2u;
  static constexpr uint32_t kMmaN = kQBlk * kNumHeads;
  static constexpr uint32_t kQBytes = kMmaN * kRowBytes;
  static constexpr uint32_t kKVStages = kIsMxfp4 ? 14u : 8u;
  static constexpr uint32_t kSfQChunks = (kQBlk == 6u) ? 2u : 1u;
  static constexpr uint32_t kTmemSfKBase = 2u * kMmaN;
  static constexpr uint32_t kTmemSfQ = kTmemSfKBase + kKVStages * 4u;
  static_assert(kTmemSfQ + kSfQChunks * 4u <= kTmemCols, "UnifiedSmem TMEM budget exceeded");

  uint8_t q[kQBytes];
  uint8_t kv[kKVStages][kKTile * kRowBytes];
  alignas(128) float weights[kQBlk][kNumHeads];
  alignas(128) uint8_t sf_q[kSfQChunks][512u];
  alignas(128) uint8_t sf_unit[512u];
  alignas(128) uint8_t sf_k[kKVStages][512u];

  WgSelSmem sel[kNumEpiWgs];

  alignas(64) uint64_t q_full;
  uint64_t q_done;
  uint64_t exact_done;
  uint64_t k_full[kKVStages];
  uint64_t k_empty[kKVStages];
  uint64_t acc_full[2u];
  uint64_t acc_empty[2u];
  uint64_t drain_bar;
  uint32_t tmem_base;
  uint32_t need_exact[2u];
};

static_assert(sizeof(UnifiedSmem<4u>) + 1024u <= kSmemBudget, "UnifiedSmem<4> exceeds 227 KiB budget");
static_assert(sizeof(UnifiedSmem<6u>) + 1024u <= kSmemBudget, "UnifiedSmem<6> exceeds 227 KiB budget");

// ---------------------------------------------------------------------------
// Inline PTX & Numeric Primitives (SM100 / SM103)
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

__device__ __forceinline__ uint32_t warp_reduce_min(uint32_t v) {
#pragma unroll
  for (uint32_t d = 16u; d > 0u; d >>= 1u) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
    if (o < v) v = o;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_max(uint32_t v) {
#pragma unroll
  for (uint32_t d = 16u; d > 0u; d >>= 1u) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
    if (o > v) v = o;
  }
  return v;
}

struct PhaseBStepper {
  uint32_t t_cur;
  uint32_t t_mod;
  uint32_t step;
  uint32_t s_end;

  __device__ __forceinline__ PhaseBStepper(uint32_t S_tiles, uint32_t st)
      : t_cur((st == 1u) ? S_tiles : 1u), t_mod(1u), step(st), s_end(S_tiles * st) {}

  __device__ __forceinline__ uint32_t next() {
    const uint32_t cur = t_cur;
    ++t_cur;
    ++t_mod;
    if (t_mod == step && t_cur < s_end) {
      ++t_cur;
      t_mod = 1u;
    }
    return cur;
  }
};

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

// Branchless predicated inline filter append: ZERO SMEM traffic, ZERO BSSY/BSYNC divergence!
// Each warp exclusively owns its private L1-hot slice `w_cand[0 .. kWarpCandCap-1]`; CTA-scoped
// `bar_sync` separates writes from reads, so weak L1-cached `STG.E.64` / `LDG.E.64` is 100% coherent.
__device__ __forceinline__ void append_cand_pred(
    bool hit, float val, uint32_t rel, uint32_t& cnt, uint2* g_dst, uint32_t lmask) {
  const uint32_t m = __ballot_sync(0xFFFFFFFFu, hit);
  const uint32_t pos = cnt + static_cast<uint32_t>(__popc(m & lmask));
  if (hit && pos < kWarpCandCap) {
    g_dst[pos] = make_uint2(__float_as_uint(val), rel);
  }
  cnt += static_cast<uint32_t>(__popc(m));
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

template <bool kScaleF32, uint32_t kMmaN>
__device__ __forceinline__ void issue_mma_d128(
    uint32_t taddr_d, uint64_t a0, uint64_t b0, uint32_t tmem_sf_a, uint32_t tmem_sf_b) {
  if constexpr (kIsMxfp4) {
#pragma unroll
    for (uint32_t kb = 0u; kb < 2u; ++kb) {
      TCGen05::mma_mxf4_ss(
          taddr_d,
          a0 + ((kb * 32u) >> 4),
          b0 + ((kb * 32u) >> 4),
          TCGen05::idesc_mxf4(kMmaN, kb),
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
          TCGen05::idesc_mxf8(kMmaN, kb),
          tmem_sf_a,
          tmem_sf_b,
          (kb != 0u) ? 1u : 0u);
    }
  } else {
    constexpr uint32_t idesc = TCGen05::idesc_f8f6f4(kMmaN);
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
// Per-WG 128-Thread Ultra-Fast 512-Bin Entropy-Shifted Radix Primitives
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

__device__ __forceinline__ void emit_128(
    bool hit, int32_t idx_v, uint32_t& out_cnt, int32_t* dst, uint32_t lane) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
  if (mask != 0u) {
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(&out_cnt, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (hit) dst[base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)))] = idx_v;
  }
}

struct TauResult {
  uint32_t new_cnt;
  float tau_f;
};

// Register-resident 1024-bin threshold estimator + in-place compactor:
//   - Decoupled L1-cached `LDG.E.64` batch load for full MLP (zero `.STRONG.GPU` serialization!).
//   - Single 1024-bin pass when `bits <= 26`; auto-refines with 2nd 1024-bin pass when `bits > 26`.
__device__ __noinline__ TauResult compute_tau_and_compact_128(
    uint2* __restrict__ w_cand,
    uint32_t my_cnt,
    uint32_t row_len,
    uint32_t top_k,
    WgSelSmem& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const float neg_inf = __uint_as_float(0xFF800000u);
  if (row_len <= 4096u || top_k > kMaxFastTopK) {
    return TauResult{my_cnt, neg_inf};
  }
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = (1u << lane) - 1u;

  // CTA barrier before reading `w_cand` ensures visibility of Loop 1 weak stores + zeroes histogram.
  zero_hist_128<1024u>(s.hist, tid_wg);
  if (lane == 0u) s.warp_cnt[0][w] = my_cnt;
  bar_sync(bar_id, 128u);

  const uint32_t scnt = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];
  if (scnt < 32u) {
    bar_sync(bar_id, 128u);
    return TauResult{my_cnt, neg_inf};
  }

  // Pass A: decoupled back-to-back L1-cached loads (MAX MLP!).
  uint32_t r_raw[kSampleTiles];
  uint32_t r_rel[kSampleTiles];
#pragma unroll
  for (uint32_t c = 0u; c < kSampleTiles; ++c) {
    const uint32_t j = c * 32u + lane;
    if (j < my_cnt) {
      const uint2 cv = w_cand[j];
      r_raw[c] = cv.x;
      r_rel[c] = cv.y;
    } else {
      r_raw[c] = 0u;
      r_rel[c] = 0u;
    }
  }

  // Pass B: convert to sortable order + warp min/max.
  uint32_t r_ord[kSampleTiles];
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
#pragma unroll
  for (uint32_t c = 0u; c < kSampleTiles; ++c) {
    if (c * 32u + lane < my_cnt) {
      const uint32_t ok = f32_bits_to_ordered(r_raw[c]);
      r_ord[c] = ok;
      if (ok < w_min) w_min = ok;
      if (ok > w_max) w_max = ok;
    } else {
      r_ord[c] = 0u;
    }
  }
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);

  if (lane == 0u) {
    s.warp_cnt[1][w] = w_min;
    s.warp_sum[w] = w_max;
  }
  bar_sync(bar_id, 128u);

  uint32_t g_min = s.warp_cnt[1][0], g_max = s.warp_sum[0];
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_cnt[1][i] < g_min) g_min = s.warp_cnt[1][i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
  }
  bar_sync(bar_id, 128u);

  if (g_min >= g_max) return TauResult{my_cnt, neg_inf};

  // Exact Binomial >=5.75-sigma safety margin on `p = top_k / row_len` for `scnt` uniform samples:
  //   Underflow occurs iff Bin(scnt, p) >= s_rank. Setting `s_rank = ceil(mu + 5.6 * sd) + 2` gives
  //   P(underflow) < 1e-7 across ALL `(row_len, top_k)` while keeping `E[cand]/4 <= 1024` up to 64K!
  const float p_sel = static_cast<float>(top_k) / static_cast<float>(row_len);
  const float mu = static_cast<float>(scnt) * p_sel;
  const float sd = sqrtf(mu * (1.0f - p_sel));
  uint32_t s_rank = static_cast<uint32_t>(mu + 5.6f * sd + 1.0f) + 2u;
  if (s_rank >= scnt || (uint64_t(s_rank) * uint64_t(row_len) + 512ull * scnt >= uint64_t(row_len) * uint64_t(scnt))) {
    return TauResult{my_cnt, neg_inf};
  }
  // Ensure expected post-filter candidates fit comfortably below `kRowCandCap` (8192).
  if (uint64_t(s_rank) * uint64_t(row_len) > 6144ull * uint64_t(scnt)) {
    s_rank = static_cast<uint32_t>((6144ull * uint64_t(scnt)) / uint64_t(row_len));
  }
  if (s_rank < 1u) s_rank = 1u;

  const uint32_t span = g_max - g_min;
  const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
  const uint32_t shift0 = (bits > 10u) ? (bits - 10u) : 0u;

  uint32_t* const hist = s.hist;
#pragma unroll
  for (uint32_t c = 0u; c < kSampleTiles; ++c) {
    if (c * 32u + lane < my_cnt) atomicAdd(&hist[(r_ord[c] - g_min) >> shift0], 1u);
  }
  bar_sync(bar_id, 128u);

  find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rank, s.match, tid_wg, bar_id);
  const uint32_t sb0 = s.match.bin;
  uint32_t tau_key = g_min + (sb0 << shift0);

  // If dynamic range > 26 bits (e.g., 0.0 / negative outlier), refine with a 2nd 1024-bin pass!
  if (bits > 26u && s.match.eq > 1u) {
    const uint32_t s_rem = s_rank - s.match.above;
    const uint32_t shift1 = (shift0 > 10u) ? (shift0 - 10u) : 0u;
    zero_hist_128<1024u>(hist, tid_wg);
    bar_sync(bar_id, 128u);
#pragma unroll
    for (uint32_t c = 0u; c < kSampleTiles; ++c) {
      if (c * 32u + lane < my_cnt) {
        const uint32_t d = r_ord[c] - g_min;
        if ((d >> shift0) == sb0) atomicAdd(&hist[(d - (sb0 << shift0)) >> shift1], 1u);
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
  for (uint32_t c = 0u; c < kSampleTiles; ++c) {
    const uint32_t j = c * 32u + lane;
    const bool keep = (j < my_cnt) && (__uint_as_float(r_raw[c]) >= tau_f);
    const uint32_t mk = __ballot_sync(0xFFFFFFFFu, keep);
    if (mk != 0u) {
      const uint32_t pos = new_cnt + static_cast<uint32_t>(__popc(mk & lmask));
      if (keep) w_cand[pos] = make_uint2(r_raw[c], r_rel[c]);
      new_cnt += static_cast<uint32_t>(__popc(mk));
    }
  }
  return TauResult{new_cnt, tau_f};
}

// Per-WG 128-thread register-resident 1-pass 2048-bin radix + bitonic-b0 exact select!
//   - Decoupled L1-cached `LDG.E.64` batch load (MAX MLP, zero `.STRONG.GPU` stalls).
//   - 99.9%+ rows finish in ONE 2048-bin radix pass + <=128-item bitonic sort of threshold bin `b0`!
//   - Pure `STS` into SMEM staging (`sh_out`) + vectorized `int4` writeout (ZERO `ST.E` generic stores!).
__device__ __noinline__ void select_cand_128(
    uint2* __restrict__ w_cand,
    uint32_t my_cnt,
    uint32_t top_k,
    int32_t* __restrict__ out_row,
    WgSelSmem& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  constexpr uint32_t kRegChunks = 32u;  // 1024 items/warp = 4096 items/WG
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = (1u << lane) - 1u;
  uint32_t* const hist = s.hist;
  int32_t* const sh_out = reinterpret_cast<int32_t*>(s.hist);

  if (lane == 0u) s.warp_cnt[0][w] = my_cnt;
  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  const uint32_t c0 = s.warp_cnt[0][0], c1 = s.warp_cnt[0][1], c2 = s.warp_cnt[0][2], c3 = s.warp_cnt[0][3];
  const uint32_t total_cand = c0 + c1 + c2 + c3;
  const bool use_regs = (c0 <= kRegChunks * 32u) && (c1 <= kRegChunks * 32u) &&
                        (c2 <= kRegChunks * 32u) && (c3 <= kRegChunks * 32u);
  bar_sync(bar_id, 128u);

  if (use_regs) {
    // Pass A: decoupled back-to-back L1-cached loads into registers (MAX MLP, ZERO branches!).
    uint32_t rk[kRegChunks];
    uint32_t ri[kRegChunks];
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      const uint32_t j = c * 32u + lane;
      if (j < my_cnt) {
        const uint2 cv = w_cand[j];
        rk[c] = cv.x;
        ri[c] = cv.y;
      } else {
        rk[c] = 0u;
        ri[c] = 0u;
      }
    }

    // Pass B: convert to sortable u32 order + warp min/max.
    uint32_t w_min = 0xFFFFFFFFu;
    uint32_t w_max = 0u;
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      if (c * 32u + lane < my_cnt) {
        const uint32_t ok = f32_bits_to_ordered(rk[c]);
        rk[c] = ok;
        if (ok < w_min) w_min = ok;
        if (ok > w_max) w_max = ok;
      }
    }
    w_min = warp_reduce_min(w_min);
    w_max = warp_reduce_max(w_max);

    if (lane == 0u) {
      s.warp_cnt[1][w] = w_min;
      s.warp_sum[w] = w_max;
    }
    bar_sync(bar_id, 128u);

    uint32_t g_min = s.warp_cnt[1][0], g_max = s.warp_sum[0];
#pragma unroll
    for (uint32_t i = 1u; i < 4u; ++i) {
      if (s.warp_cnt[1][i] < g_min) g_min = s.warp_cnt[1][i];
      if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
    }
    bar_sync(bar_id, 128u);

    // Fast 1-pass 2048-bin radix + bitonic-b0 path (`g_min < g_max && total_cand > top_k`):
    if (g_min < g_max && total_cand > top_k) {
      const uint32_t span = g_max - g_min;
      const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
      const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        if (c * 32u + lane < my_cnt) atomicAdd(&hist[(rk[c] - g_min) >> shift0], 1u);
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
          // Gather all `eq0 <= 128` items in threshold bin `b0` and bitonic-sort by `(rk DESC, ri ASC)`!
          if (tid_wg == 0u) s.tie_cnt = 0u;
          bar_sync(bar_id, 128u);
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            const bool in_b0 = (c * 32u + lane < my_cnt) && (((rk[c] - g_min) >> shift0) == b0);
            const uint32_t mk = __ballot_sync(0xFFFFFFFFu, in_b0);
            if (mk != 0u) {
              uint32_t tb = 0u;
              if (lane == 0u) tb = atomicAdd(&s.tie_cnt, static_cast<uint32_t>(__popc(mk)));
              tb = __shfl_sync(0xFFFFFFFFu, tb, 0);
              if (in_b0) {
                const uint32_t p = tb + static_cast<uint32_t>(__popc(mk & lmask));
                hist[p] = rk[c];
                s.tie_buf[p] = ri[c];
              }
            }
          }
          bar_sync(bar_id, 128u);
          const uint32_t nt = s.tie_cnt;
          if (nt <= 32u) {
            // Single-warp register bitonic sort (ZERO bar_syncs, ZERO SMEM traffic!).
            if (w == 0u) {
              uint32_t ak = (lane < nt) ? hist[lane] : 0u;
              uint32_t ai = (lane < nt) ? s.tie_buf[lane] : 0xFFFFFFFFu;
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
              if (lane < rem0) s.tie_buf[lane] = ai;
            }
            bar_sync(bar_id, 128u);
          } else {
            const uint32_t sn = (nt <= 64u) ? 64u : 128u;
            if (tid_wg >= nt && tid_wg < sn) {
              hist[tid_wg] = 0u;
              s.tie_buf[tid_wg] = 0xFFFFFFFFu;
            }
            bar_sync(bar_id, 128u);
            for (uint32_t k = 2u; k <= sn; k <<= 1u) {
              for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                if (tid_wg < sn) {
                  const uint32_t ixj = tid_wg ^ j;
                  if (ixj > tid_wg) {
                    const uint32_t ak = hist[tid_wg], bk = hist[ixj];
                    const uint32_t ai = s.tie_buf[tid_wg], bi = s.tie_buf[ixj];
                    const bool after = (ak < bk) || (ak == bk && ai > bi);
                    if (after == ((tid_wg & k) == 0u)) {
                      hist[tid_wg] = bk; hist[ixj] = ak;
                      s.tie_buf[tid_wg] = bi; s.tie_buf[ixj] = ai;
                    }
                  }
                }
                bar_sync(bar_id, 128u);
              }
            }
          }
        }

        // Count per-warp strict/inclusive hits (`bin > b0` or `bin >= b0`) — ZERO SMEM atomics!
        // Note: `above0 > 0` guarantees `b0 <= 2046` and `g_min + ((b0 + 1) << shift0) <= g_max <= UINT32_MAX`.
        const bool skip_hi = !take_b0_all && (above0 == 0u);
        const uint32_t thresh_key = skip_hi ? 0u : (g_min + ((take_b0_all ? b0 : (b0 + 1u)) << shift0));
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

        if (top_k <= 2048u) {
          // Pure `__shared__` `STS` into `sh_out` (ZERO `ST.E` generic stores!) + vectorized `int4` writeout!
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
          if (!take_b0_all && tid_wg < rem0) {
            sh_out[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
          if (((top_k & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
            const uint32_t n4 = top_k >> 2;
            const int4* src4 = reinterpret_cast<const int4*>(sh_out);
            int4* dst4 = reinterpret_cast<int4*>(out_row);
            for (uint32_t i = tid_wg; i < n4; i += 128u) dst4[i] = src4[i];
          } else {
            for (uint32_t i = tid_wg; i < top_k; i += 128u) out_row[i] = sh_out[i];
          }
          bar_sync(bar_id, 128u);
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
          if (!take_b0_all && tid_wg < rem0) {
            out_row[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
        }
        return;
      }

      // Rare clustered-bin case (`eq0 > 128`): refine with Pass 2 (+ Pass 3 if needed)!
      uint32_t total_gt = above0;
      uint32_t total_eq = eq0;
      uint32_t rem = rem0;
      uint32_t pivot = g_min + (b0 << shift0);
      bool exact_ge = false;

      if (shift0 > 0u) {
        const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
        zero_hist_128<2048u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if (c * 32u + lane < my_cnt) {
            const uint32_t d = rk[c] - g_min;
            if ((d >> shift0) == b0) atomicAdd(&hist[(d - (b0 << shift0)) >> shift1], 1u);
          }
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
        const uint32_t b1 = s.match.bin;
        total_gt += s.match.above;
        total_eq = s.match.eq;
        rem -= s.match.above;
        pivot = g_min + (b0 << shift0) + (b1 << shift1);
        exact_ge = (total_eq == rem);

        if (shift1 > 0u && !exact_ge) {
          zero_hist_128<1024u>(hist, tid_wg);
          bar_sync(bar_id, 128u);
          const uint32_t p22 = (b0 << 11) | b1;
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if (c * 32u + lane < my_cnt) {
              const uint32_t d = rk[c] - g_min;
              if ((d >> shift1) == p22) atomicAdd(&hist[d - (p22 << shift1)], 1u);
            }
          }
          bar_sync(bar_id, 128u);
          find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
          pivot = g_min + (p22 << shift1) + s.match.bin;
          total_gt += s.match.above;
          total_eq = s.match.eq;
        }
      }

      const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
      const bool take_all_ge = exact_ge || (need_ties == total_eq);
      const bool use_stage = (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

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

      if (use_stage) {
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
          const uint32_t nt = s.tie_cnt;
          uint32_t sn = 1u;
          while (sn < nt) sn <<= 1u;
          if (tid_wg >= nt && tid_wg < sn) s.tie_buf[tid_wg] = 0xFFFFFFFFu;
          bar_sync(bar_id, 128u);
          for (uint32_t k = 2u; k <= sn; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
              if (tid_wg < sn) {
                const uint32_t ixj = tid_wg ^ j;
                if (ixj > tid_wg) {
                  const uint32_t a = s.tie_buf[tid_wg], b = s.tie_buf[ixj];
                  if ((a > b) == ((tid_wg & k) == 0u)) { s.tie_buf[tid_wg] = b; s.tie_buf[ixj] = a; }
                }
              }
              bar_sync(bar_id, 128u);
            }
          }
          if (tid_wg < need_ties) {
            if (use_stage) sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
            else           out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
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
            emit_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane);
          }
          bar_sync(bar_id, 128u);
        }
      }

      if (use_stage) {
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
      return;
    }

    // Trivial case: `total_cand == top_k` or all candidates tied (`g_min == g_max`)
    if (total_cand == top_k) {
      uint32_t w_out_pos = 0u;
      if (w > 0u) w_out_pos += c0;
      if (w > 1u) w_out_pos += c1;
      if (w > 2u) w_out_pos += c2;
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const uint32_t j = c * 32u + lane;
        if (j < my_cnt) out_row[w_out_pos + j] = static_cast<int32_t>(ri[c]);
      }
      bar_sync(bar_id, 128u);
    } else {
      // All `total_cand > top_k` items have identical score `g_min`: select smallest `top_k` indices!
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
        emit_128(hit, static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane);
      }
      bar_sync(bar_id, 128u);
    }
    return;
  }

  // Fallback path when any warp has `1024 < my_cnt <= 2048` (e.g., `top_k > 2560` or `L > 65536`)
  const uint32_t my_chunks = (my_cnt + 31u) >> 5;
  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  for (uint32_t j = lane; j < my_cnt; j += 32u) {
    const uint2 cv = w_cand[j];
    const uint32_t ok = f32_bits_to_ordered(cv.x);
    w_cand[j] = make_uint2(ok, cv.y);
    if (ok < w_min) w_min = ok;
    if (ok > w_max) w_max = ok;
  }
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);

  if (lane == 0u) {
    s.warp_cnt[1][w] = w_min;
    s.warp_sum[w] = w_max;
  }
  bar_sync(bar_id, 128u);

  uint32_t g_min = s.warp_cnt[1][0], g_max = s.warp_sum[0];
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_cnt[1][i] < g_min) g_min = s.warp_cnt[1][i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
  }
  bar_sync(bar_id, 128u);

  uint32_t pivot = g_min;
  uint32_t total_gt = 0u;
  uint32_t total_eq = total_cand;
  bool exact_ge = (total_cand == top_k);

  if (g_min < g_max && !exact_ge) {
    const uint32_t span = g_max - g_min;
    const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
    const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

    for (uint32_t j = lane; j < my_cnt; j += 32u) {
      atomicAdd(&hist[(w_cand[j].x - g_min) >> shift0], 1u);
    }
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);
    const uint32_t b0 = s.match.bin;
    total_gt = s.match.above;
    total_eq = s.match.eq;
    uint32_t rem = top_k - total_gt;
    pivot = g_min + (b0 << shift0);
    exact_ge = (total_eq == rem);

    if (shift0 > 0u && !exact_ge) {
      const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
      zero_hist_128<2048u>(hist, tid_wg);
      bar_sync(bar_id, 128u);
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint32_t d = w_cand[j].x - g_min;
        if ((d >> shift0) == b0) atomicAdd(&hist[(d - (b0 << shift0)) >> shift1], 1u);
      }
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
      const uint32_t b1 = s.match.bin;
      total_gt += s.match.above;
      total_eq = s.match.eq;
      rem -= s.match.above;
      pivot = g_min + (b0 << shift0) + (b1 << shift1);
      exact_ge = (total_eq == rem);

      if (shift1 > 0u && !exact_ge) {
        zero_hist_128<1024u>(hist, tid_wg);
        bar_sync(bar_id, 128u);
        const uint32_t p22 = (b0 << 11) | b1;
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          const uint32_t d = w_cand[j].x - g_min;
          if ((d >> shift1) == p22) atomicAdd(&hist[d - (p22 << shift1)], 1u);
        }
        bar_sync(bar_id, 128u);
        find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
        pivot = g_min + (p22 << shift1) + s.match.bin;
        total_gt += s.match.above;
        total_eq = s.match.eq;
      }
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  const bool use_stage = (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

  uint32_t w_hits = 0u;
  for (uint32_t c = 0u; c < my_chunks; ++c) {
    const uint32_t j = c * 32u + lane;
    const bool hit = (j < my_cnt) && (take_all_ge ? (w_cand[j].x >= pivot) : (w_cand[j].x > pivot));
    w_hits += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, hit)));
  }
  if (lane == 0u) s.warp_sum[w] = w_hits;
  bar_sync(bar_id, 128u);

  uint32_t w_out_pos = 0u;
  if (w > 0u) w_out_pos += s.warp_sum[0];
  if (w > 1u) w_out_pos += s.warp_sum[1];
  if (w > 2u) w_out_pos += s.warp_sum[2];

  if (use_stage) {
    for (uint32_t c = 0u; c < my_chunks; ++c) {
      const uint32_t j = c * 32u + lane;
      uint2 cv = make_uint2(0u, 0u);
      bool hit = false;
      if (j < my_cnt) {
        cv = w_cand[j];
        hit = take_all_ge ? (cv.x >= pivot) : (cv.x > pivot);
      }
      const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
      if (mk != 0u) {
        if (hit) sh_out[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(cv.y);
        w_out_pos += static_cast<uint32_t>(__popc(mk));
      }
    }
  } else {
    for (uint32_t c = 0u; c < my_chunks; ++c) {
      const uint32_t j = c * 32u + lane;
      uint2 cv = make_uint2(0u, 0u);
      bool hit = false;
      if (j < my_cnt) {
        cv = w_cand[j];
        hit = take_all_ge ? (cv.x >= pivot) : (cv.x > pivot);
      }
      const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
      if (mk != 0u) {
        if (hit) out_row[w_out_pos + static_cast<uint32_t>(__popc(mk & lmask))] = static_cast<int32_t>(cv.y);
        w_out_pos += static_cast<uint32_t>(__popc(mk));
      }
    }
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
      const uint32_t nt = s.tie_cnt;
      uint32_t sn = 1u;
      while (sn < nt) sn <<= 1u;
      if (tid_wg >= nt && tid_wg < sn) s.tie_buf[tid_wg] = 0xFFFFFFFFu;
      bar_sync(bar_id, 128u);
      for (uint32_t k = 2u; k <= sn; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
          if (tid_wg < sn) {
            const uint32_t ixj = tid_wg ^ j;
            if (ixj > tid_wg) {
              const uint32_t a = s.tie_buf[tid_wg], b = s.tie_buf[ixj];
              if ((a > b) == ((tid_wg & k) == 0u)) { s.tie_buf[tid_wg] = b; s.tie_buf[ixj] = a; }
            }
          }
          bar_sync(bar_id, 128u);
        }
      }
      if (tid_wg < need_ties) {
        if (use_stage) sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
        else           out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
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
        int32_t iv = 0;
        if (j < my_cnt) {
          const uint2 cv = w_cand[j];
          if (cv.x == pivot && (~cv.y) >= inv_piv) {
            hit = true;
            iv = static_cast<int32_t>(cv.y);
          }
        }
        emit_128(hit, iv, s.gt_cnt, out_row, lane);
      }
      bar_sync(bar_id, 128u);
    }
  }

  if (use_stage) {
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
}

// Cold-path exact 4-pass streaming recovery (runs ONLY on adversarial constant/all-tie/top_k>4096 rows).
template <bool kScaleF32, uint32_t kQBlk>
__device__ __noinline__ uint32_t exact_recover_4pass_128(
    UnifiedSmem<kQBlk>& sm,
    const float* k_scales_f32,
    uint32_t N,
    uint32_t top_k,
    uint32_t tmem_wg_base,
    uint32_t acc_packed,
    uint32_t block_ks,
    uint32_t num_k_tiles,
    uint32_t wg,
    uint32_t is_r1,
    bool my_active,
    uint32_t my_ks,
    uint32_t my_len,
    int32_t* out_row,
    uint32_t tid_wg) {
  constexpr uint32_t kMmaN = UnifiedSmem<kQBlk>::kMmaN;
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = (1u << lane) - 1u;
  const uint32_t bar_id = 1u + wg;
  Ring<2u> acc_ring{acc_packed & 1u, (acc_packed >> 1) & 1u};

  if (!my_active) {
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
      for (uint32_t t = 0u; t < num_k_tiles; ++t) {
        const uint32_t as = acc_ring.stage;
        mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
        __syncwarp();
        if (lane == 0u) mbar_arrive(&sm.acc_empty[as]);
        acc_ring.advance();
      }
    }
    return acc_ring.stage | (acc_ring.phase << 1);
  }

  WgSelSmem& s = sm.sel[wg];
  uint32_t* const hist = s.hist;
  const float* const w_ptr = sm.weights[wg * 2u + is_r1];

  auto load_score = [&](uint32_t k_idx) -> float {
    const uint32_t as = acc_ring.stage;
    mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
    __syncwarp();
    TCGen05::fence_after_thread_sync();
    float s_vals[2][kNumHeads];
    TCGen05::ld_32x32b_x64(tmem_wg_base + as * kMmaN, reinterpret_cast<uint32_t*>(s_vals));
    TCGen05::wait_ld();
    TCGen05::fence_before_thread_sync();
    __syncwarp();
    if (lane == 0u) mbar_arrive(&sm.acc_empty[as]);
    acc_ring.advance();
    float sc = reduce_heads_32_smem(is_r1 ? s_vals[1] : s_vals[0], w_ptr);
    if constexpr (kScaleF32) {
      sc *= (k_idx < N) ? __ldg(k_scales_f32 + k_idx) : 0.0f;
    }
    return sc;
  };

  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  for (uint32_t t = 0u; t < num_k_tiles; ++t) {
    const uint32_t k_idx = block_ks + t * kKTile + tid_wg;
    const float sc = load_score(k_idx);
    if ((k_idx - my_ks) < my_len) atomicAdd(&hist[f32_to_ordered(sc) >> 21], 1u);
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
    if ((k_idx - my_ks) < my_len) {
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
    if ((k_idx - my_ks) < my_len) {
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
    const uint32_t rel = k_idx - my_ks;
    const bool valid = (rel < my_len);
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
        out_row[gbase + wo + static_cast<uint32_t>(__popc(m_gt & lmask))] = static_cast<int32_t>(rel);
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
        if (rank < need_ties) out_row[total_gt + rank] = static_cast<int32_t>(rel);
      }
      if (tid_wg == 0u) s.exact_eq_off = ebase + etot;
    }
    bar_sync(bar_id, 128u);
  }
  return acc_ring.stage | (acc_ring.phase << 1);
}

// ---------------------------------------------------------------------------
// Unified Warp-Specialized Persistent Kernel (ALL N >= 1, Split 1.00x MMA!)
// ---------------------------------------------------------------------------

template <uint32_t kQBlk>
struct BlockBounds {
  uint32_t m0;
  uint32_t ks[kQBlk];
  uint32_t ke[kQBlk];
  uint32_t block_ks;
  uint32_t num_k_tiles;
  uint32_t long_mask;
};

template <uint32_t kQBlk>
__device__ __forceinline__ BlockBounds<kQBlk> compute_block_bounds(const FusedMqaParams& p, uint32_t qb) {
  BlockBounds<kQBlk> b{};
  b.m0 = qb * kQBlk;
  uint32_t b_ks = p.N;
  uint32_t b_ke = 0u;
  uint32_t lmask = 0u;
  const int32_t n_i32 = static_cast<int32_t>(p.N);
#pragma unroll
  for (uint32_t r = 0u; r < kQBlk; ++r) {
    const uint32_t row = b.m0 + r;
    if (row < p.M) {
      int32_t s = __ldg(p.cu_ks + row);
      int32_t e = __ldg(p.cu_ke + row);
      if (s < 0) s = 0;
      if (s > n_i32) s = n_i32;
      if (e < s) e = s;
      if (e > n_i32) e = n_i32;
      const uint32_t us = static_cast<uint32_t>(s);
      const uint32_t ue = static_cast<uint32_t>(e);
      b.ks[r] = us;
      b.ke[r] = ue;
      if (ue - us > p.top_k) {
        lmask |= (1u << r);
        if (us < b_ks) b_ks = us;
        if (ue > b_ke) b_ke = ue;
      }
    } else {
      b.ks[r] = 0u;
      b.ke[r] = 0u;
    }
  }
  b.block_ks = b_ks;
  b.num_k_tiles = (b_ke > b_ks) ? ((b_ke - b_ks + kKTile - 1u) / kKTile) : 0u;
  b.long_mask = lmask;
  return b;
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <bool kScaleF32, uint32_t kQBlk>
__global__ void __launch_bounds__((kQBlk / 2u + 1u) * 128u, 1) fused_mqa_topk_unified_kernel(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const FusedMqaParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  using S = UnifiedSmem<kQBlk>;
  constexpr uint32_t kNumEpiWgs = S::kNumEpiWgs;
  constexpr uint32_t kEpiWarps = kNumEpiWgs * 4u;
  constexpr uint32_t kMmaN = S::kMmaN;
  constexpr uint32_t kKVStages = S::kKVStages;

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
    mbar_init(&sm.q_full, 2u);
    mbar_init(&sm.q_done, kNumEpiWgs + 1u);
    mbar_init(&sm.exact_done, kNumEpiWgs + 1u);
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
    sm.need_exact[0] = 0u;
    sm.need_exact[1] = 0u;
    fence_barrier_init();
  } else if (warp_id == kEpiWarps && lane_id == 0u) {
    prefetch_tensormap(&tmap_q);
    prefetch_tensormap(&tmap_k);
  }
  pdl_wait();
  __syncthreads();
  TCGen05::fence_after_thread_sync();
  const uint32_t tmem_base = sm.tmem_base;

  if (warp_id < kEpiWarps) {
    if constexpr (kQBlk == 6u) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 200;" ::: "memory");
    }

    const uint32_t wg = warp_id >> 2;
    const uint32_t warp_in_wg = warp_id & 3u;
    const uint32_t tid_wg = warp_in_wg * 32u + lane_id;
    const uint32_t lmask = (1u << lane_id) - 1u;
    const uint32_t tmem_wg_base = tmem_base + wg * 64u + ((warp_in_wg * 32u) << 16);

    uint2* const w_c0 =
        p.slab + (uint64_t(blockIdx.x) * kQBlk + wg * 2u) * kRowCandCap + warp_in_wg * kWarpCandCap;

    Ring<2u> acc_ring;
    uint32_t q_phase = 0u;
    uint32_t exact_phase = 0u;
    uint32_t wave = 0u;

    while (true) {
      const uint32_t wave_base = wave * gridDim.x;
      if (wave_base >= p.num_q_blocks) break;
      const uint32_t rem_q = p.num_q_blocks - wave_base;
      const uint32_t wave_len = (rem_q < gridDim.x) ? rem_q : gridDim.x;
      if (blockIdx.x >= wave_len) break;
      const uint32_t qb = wave_base + ((wave & 1u) ? (wave_len - 1u - blockIdx.x) : blockIdx.x);
      ++wave;

      const BlockBounds<kQBlk> br = compute_block_bounds<kQBlk>(p, qb);
      const uint32_t row0 = br.m0 + wg * 2u;

      uint32_t ks0, ke0, ks1, ke1;
      if constexpr (kQBlk == 6u) {
        ks0 = (wg == 0u) ? br.ks[0] : ((wg == 1u) ? br.ks[2] : br.ks[4]);
        ke0 = (wg == 0u) ? br.ke[0] : ((wg == 1u) ? br.ke[2] : br.ke[4]);
        ks1 = (wg == 0u) ? br.ks[1] : ((wg == 1u) ? br.ks[3] : br.ks[5]);
        ke1 = (wg == 0u) ? br.ke[1] : ((wg == 1u) ? br.ke[3] : br.ke[5]);
      } else {
        ks0 = (wg == 0u) ? br.ks[0] : br.ks[2];
        ke0 = (wg == 0u) ? br.ke[0] : br.ke[2];
        ks1 = (wg == 0u) ? br.ks[1] : br.ks[3];
        ke1 = (wg == 0u) ? br.ke[1] : br.ke[3];
      }
      const uint32_t len0 = (row0 < p.M) ? (ke0 - ks0) : 0u;
      const uint32_t len1 = (row0 + 1u < p.M) ? (ke1 - ks1) : 0u;

      if (row0 < p.M && len0 <= p.top_k) {
        int32_t* o0 = p.out + uint64_t(row0) * p.top_k;
        for (uint32_t j = tid_wg; j < p.top_k; j += 128u) o0[j] = (j < len0) ? static_cast<int32_t>(j) : -1;
      }
      if (row0 + 1u < p.M && len1 <= p.top_k) {
        int32_t* o1 = p.out + uint64_t(row0 + 1u) * p.top_k;
        for (uint32_t j = tid_wg; j < p.top_k; j += 128u) o1[j] = (j < len1) ? static_cast<int32_t>(j) : -1;
      }

      if (br.long_mask == 0u) continue;

      mbar_wait_parity(&sm.q_full, q_phase);

      const uint32_t eff_len0 = (len0 > p.top_k) ? len0 : 0u;
      const uint32_t eff_len1 = (len1 > p.top_k) ? len1 : 0u;
      const uint32_t T = br.num_k_tiles;
      const uint32_t S_tiles = (T < kSampleTiles) ? T : kSampleTiles;
      const uint32_t step = T / S_tiles;
      const uint32_t bar_id = 1u + wg;

      uint32_t cnt0 = 0u, cnt1 = 0u;

      // ---------------------------------------------------------------------
      // Loop 1: Phase A (`S_tiles <= 12` strided sample tiles) — pinned ptrs, ZERO SMEM!
      // ---------------------------------------------------------------------
      {
        float hw[2][kNumHeads];
        load_hw_pair(sm.weights[wg * 2u], sm.weights[wg * 2u + 1u], hw);
        uint2* g0_pin = w_c0;
        uint2* g1_pin = w_c0 + kRowCandCap;
        asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
        uint32_t k_base = br.block_ks + tid_wg;
        const uint32_t k_stride = step * kKTile;
        for (uint32_t u = 0u; u < S_tiles; ++u) {
          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          float s_vals[2][kNumHeads];
          TCGen05::ld_32x32b_x64(tmem_wg_base + as * kMmaN, reinterpret_cast<uint32_t*>(s_vals));
          TCGen05::wait_ld();
          TCGen05::fence_before_thread_sync();
          __syncwarp();
          if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
          acc_ring.advance();

          const uint32_t k_idx = k_base;
          k_base += k_stride;
          [[maybe_unused]] float ksf = 1.0f;
          if constexpr (kScaleF32) ksf = (k_idx < p.N) ? __ldg(p.k_scales_f32 + k_idx) : 0.0f;

          float val0 = reduce_heads_32_reg(s_vals[0], hw[0]);
          if constexpr (kScaleF32) val0 *= ksf;
          const uint32_t rel0 = k_idx - ks0;
          append_cand_pred(rel0 < eff_len0, val0, rel0, cnt0, g0_pin, lmask);

          float val1 = reduce_heads_32_reg(s_vals[1], hw[1]);
          if constexpr (kScaleF32) val1 *= ksf;
          const uint32_t rel1 = k_idx - ks1;
          append_cand_pred(rel1 < eff_len1, val1, rel1, cnt1, g1_pin, lmask);
        }
      }

      // ---------------------------------------------------------------------
      // Between Loops: 512-bin register-resident `tau_f` + in-place compaction (`hw` dead!)
      // ---------------------------------------------------------------------
      if (T > S_tiles) {
        float tau_f0 = __uint_as_float(0xFF800000u);
        float tau_f1 = __uint_as_float(0xFF800000u);
        if (eff_len0 != 0u) {
          const TauResult tr0 = compute_tau_and_compact_128(w_c0, cnt0, eff_len0, p.top_k, sm.sel[wg], tid_wg, bar_id);
          cnt0 = tr0.new_cnt;
          tau_f0 = tr0.tau_f;
        }
        if (eff_len1 != 0u) {
          const TauResult tr1 =
              compute_tau_and_compact_128(w_c0 + kRowCandCap, cnt1, eff_len1, p.top_k, sm.sel[wg], tid_wg, bar_id);
          cnt1 = tr1.new_cnt;
          tau_f1 = tr1.tau_f;
        }

        // -------------------------------------------------------------------
        // Loop 2: Phase B — pinned ptrs, branchless predicated `STG.CG.64`, ZERO SMEM!
        // -------------------------------------------------------------------
        float hw[2][kNumHeads];
        load_hw_pair(sm.weights[wg * 2u], sm.weights[wg * 2u + 1u], hw);
        uint2* g0_pin = w_c0;
        uint2* g1_pin = w_c0 + kRowCandCap;
        asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
        PhaseBStepper stepper(S_tiles, step);
        const uint32_t rem_tiles = T - S_tiles;
        const uint32_t k_off_base = br.block_ks + tid_wg;

        for (uint32_t r = 0u; r < rem_tiles; ++r) {
          const uint32_t as = acc_ring.stage;
          mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
          __syncwarp();
          TCGen05::fence_after_thread_sync();

          float s_vals[2][kNumHeads];
          TCGen05::ld_32x32b_x64(tmem_wg_base + as * kMmaN, reinterpret_cast<uint32_t*>(s_vals));
          TCGen05::wait_ld();
          TCGen05::fence_before_thread_sync();
          __syncwarp();
          if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
          acc_ring.advance();

          const uint32_t k_idx = k_off_base + stepper.next() * kKTile;
          [[maybe_unused]] float ksf = 1.0f;
          if constexpr (kScaleF32) ksf = (k_idx < p.N) ? __ldg(p.k_scales_f32 + k_idx) : 0.0f;

          float val0 = reduce_heads_32_reg(s_vals[0], hw[0]);
          if constexpr (kScaleF32) val0 *= ksf;
          const uint32_t rel0 = k_idx - ks0;
          append_cand_pred((rel0 < eff_len0) && (val0 >= tau_f0), val0, rel0, cnt0, g0_pin, lmask);

          float val1 = reduce_heads_32_reg(s_vals[1], hw[1]);
          if constexpr (kScaleF32) val1 *= ksf;
          const uint32_t rel1 = k_idx - ks1;
          append_cand_pred((rel1 < eff_len1) && (val1 >= tau_f1), val1, rel1, cnt1, g1_pin, lmask);
        }
      }

      if (lane_id == 0u) {
        sm.sel[wg].warp_cnt[0][warp_in_wg] = cnt0;
        sm.sel[wg].warp_cnt[1][warp_in_wg] = cnt1;
      }
      bar_sync(bar_id, 128u);

      const uint32_t r0_c0 = sm.sel[wg].warp_cnt[0][0], r0_c1 = sm.sel[wg].warp_cnt[0][1],
                     r0_c2 = sm.sel[wg].warp_cnt[0][2], r0_c3 = sm.sel[wg].warp_cnt[0][3];
      const uint32_t r1_c0 = sm.sel[wg].warp_cnt[1][0], r1_c1 = sm.sel[wg].warp_cnt[1][1],
                     r1_c2 = sm.sel[wg].warp_cnt[1][2], r1_c3 = sm.sel[wg].warp_cnt[1][3];
      const bool ok0 = (eff_len0 == 0u) ||
                       (r0_c0 <= kWarpCandCap && r0_c1 <= kWarpCandCap && r0_c2 <= kWarpCandCap &&
                        r0_c3 <= kWarpCandCap && (r0_c0 + r0_c1 + r0_c2 + r0_c3) >= p.top_k);
      const bool ok1 = (eff_len1 == 0u) ||
                       (r1_c0 <= kWarpCandCap && r1_c1 <= kWarpCandCap && r1_c2 <= kWarpCandCap &&
                        r1_c3 <= kWarpCandCap && (r1_c0 + r1_c1 + r1_c2 + r1_c3) >= p.top_k);
      if (tid_wg == 0u) {
        uint32_t my_ex = 0u;
        if (!ok0) my_ex |= (1u << (wg * 2u));
        if (!ok1) my_ex |= (1u << (wg * 2u + 1u));
        if (my_ex != 0u) atomicOr(&sm.need_exact[q_phase], my_ex);
        mbar_arrive(&sm.q_done);
      }
      mbar_wait_parity(&sm.q_done, q_phase);
      const uint32_t ex_mask = sm.need_exact[q_phase];
      q_phase ^= 1u;

      if (eff_len0 != 0u && ok0) {
        select_cand_128(w_c0, cnt0, p.top_k, p.out + uint64_t(row0) * p.top_k, sm.sel[wg], tid_wg, bar_id);
      }
      if (eff_len1 != 0u && ok1) {
        select_cand_128(
            w_c0 + kRowCandCap, cnt1, p.top_k, p.out + uint64_t(row0 + 1u) * p.top_k, sm.sel[wg], tid_wg, bar_id);
      }

      if (ex_mask != 0u) {
        uint32_t ap = acc_ring.stage | (acc_ring.phase << 1);
        if ((ex_mask & 0x15u) != 0u) {
          ap = exact_recover_4pass_128<kScaleF32, kQBlk>(
              sm, p.k_scales_f32, p.N, p.top_k, tmem_wg_base, ap, br.block_ks, T, wg, 0u, !ok0, ks0, eff_len0,
              p.out + uint64_t(row0) * p.top_k, tid_wg);
        }
        if ((ex_mask & 0x2Au) != 0u) {
          ap = exact_recover_4pass_128<kScaleF32, kQBlk>(
              sm, p.k_scales_f32, p.N, p.top_k, tmem_wg_base, ap, br.block_ks, T, wg, 1u, !ok1, ks1, eff_len1,
              p.out + uint64_t(row0 + 1u) * p.top_k, tid_wg);
        }
        acc_ring.stage = ap & 1u;
        acc_ring.phase = (ap >> 1) & 1u;
        bar_sync(bar_id, 128u);
        if (tid_wg == 0u) mbar_arrive(&sm.exact_done);
        exact_phase ^= 1u;
      }
    }
  } else {
    if constexpr (kQBlk == 6u) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
    } else {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
    }

    if (warp_id == kEpiWarps) {
      const uint32_t total_qh = p.M * kNumHeads;
      uint32_t q_phase = 0u;
      uint32_t exact_phase = 0u;
      uint32_t wave = 0u;
      while (true) {
        const uint32_t wave_base = wave * gridDim.x;
        if (wave_base >= p.num_q_blocks) break;
        const uint32_t rem_q = p.num_q_blocks - wave_base;
        const uint32_t wave_len = (rem_q < gridDim.x) ? rem_q : gridDim.x;
        if (blockIdx.x >= wave_len) break;
        const uint32_t qb = wave_base + ((wave & 1u) ? (wave_len - 1u - blockIdx.x) : blockIdx.x);
        ++wave;

        const BlockBounds<kQBlk> br = compute_block_bounds<kQBlk>(p, qb);
        if (br.long_mask == 0u) continue;

        const uint32_t qh0 = br.m0 * kNumHeads;
        if (elect_one_lane()) {
          sm.need_exact[q_phase] = 0u;
          mbar_arrive_expect_tx(&sm.q_full, S::kQBytes);
          tma_load_2d(to_shared(sm.q), &tmap_q, 0, static_cast<int32_t>(qh0), &sm.q_full);
        }
#pragma unroll
        for (uint32_t r = 0u; r < kQBlk; ++r) {
          const uint32_t idx = qh0 + r * kNumHeads + lane_id;
          sm.weights[r][lane_id] = (idx < total_qh) ? (0.5f * __ldg(p.weights + idx)) : 0.0f;
        }
        if constexpr (!kScaleF32) {
          if (p.has_q_scales != 0u) {
            const uint32_t i0 = qh0 + lane_id;
            const uint32_t a0 = (i0 + 0u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 0u) : kUnitUe8m0x4;
            const uint32_t a1 = (i0 + 32u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 32u) : kUnitUe8m0x4;
            const uint32_t a2 = (i0 + 64u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 64u) : kUnitUe8m0x4;
            const uint32_t a3 = (i0 + 96u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 96u) : kUnitUe8m0x4;
            reinterpret_cast<uint4*>(sm.sf_q[0])[lane_id] = make_uint4(a0, a1, a2, a3);
            if constexpr (kQBlk == 6u) {
              const uint32_t b0 = (i0 + 128u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 128u) : kUnitUe8m0x4;
              const uint32_t b1 = (i0 + 160u < total_qh) ? __ldg(p.q_scales_u32 + i0 + 160u) : kUnitUe8m0x4;
              reinterpret_cast<uint4*>(sm.sf_q[1])[lane_id] = make_uint4(b0, b1, kUnitUe8m0x4, kUnitUe8m0x4);
            }
            fence_proxy_async_shared();
          }
        }
        __syncwarp();
        if (elect_one_lane()) mbar_arrive(&sm.q_full);

        mbar_wait_parity(&sm.q_done, q_phase);
        if (sm.need_exact[q_phase] != 0u) {
          mbar_wait_parity(&sm.exact_done, exact_phase);
          exact_phase ^= 1u;
        }
        q_phase ^= 1u;
      }
    } else if (warp_id == kEpiWarps + 1u) {
      Ring<kKVStages> k_ring;
      uint32_t q_phase = 0u;
      uint32_t wave = 0u;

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

      while (true) {
        const uint32_t wave_base = wave * gridDim.x;
        if (wave_base >= p.num_q_blocks) break;
        const uint32_t rem_q = p.num_q_blocks - wave_base;
        const uint32_t wave_len = (rem_q < gridDim.x) ? rem_q : gridDim.x;
        if (blockIdx.x >= wave_len) break;
        const uint32_t qb = wave_base + ((wave & 1u) ? (wave_len - 1u - blockIdx.x) : blockIdx.x);
        ++wave;

        const BlockBounds<kQBlk> br = compute_block_bounds<kQBlk>(p, qb);
        if (br.long_mask == 0u) continue;

        const uint32_t T = br.num_k_tiles;
        const uint32_t S_tiles = (T < kSampleTiles) ? T : kSampleTiles;
        const uint32_t step = T / S_tiles;
        for (uint32_t u = 0u; u < S_tiles; ++u) {
          load_k_tile(br.block_ks + u * step * kKTile);
        }
        if (T > S_tiles) {
          PhaseBStepper stepper(S_tiles, step);
          for (uint32_t r = 0u; r < T - S_tiles; ++r) {
            load_k_tile(br.block_ks + stepper.next() * kKTile);
          }
        }

        mbar_wait_parity(&sm.q_done, q_phase);
        const uint32_t ex_mask = sm.need_exact[q_phase];
        q_phase ^= 1u;
        if (ex_mask != 0u) {
          const uint32_t ex_passes = (((ex_mask & 0x15u) != 0u) ? 4u : 0u) + (((ex_mask & 0x2Au) != 0u) ? 4u : 0u);
          for (uint32_t pass = 0u; pass < ex_passes; ++pass) {
            for (uint32_t t = 0u; t < T; ++t) {
              load_k_tile(br.block_ks + t * kKTile);
            }
          }
        }
      }
    } else if (warp_id == kEpiWarps + 2u) {
      const uint32_t tmem_sf_q = tmem_base + S::kTmemSfQ;
      if constexpr (!kScaleF32 && !kIsMxfp4) {
        if (p.has_q_scales == 0u) {
          reinterpret_cast<uint4*>(sm.sf_unit)[lane_id] =
              make_uint4(kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4, kUnitUe8m0x4);
          fence_proxy_async_shared();
          __syncwarp();
          if (elect_one_lane()) {
            const uint64_t udesc = TCGen05::make_sf_desc(sm.sf_unit);
            TCGen05::cp_32x128b_warpx4(tmem_sf_q, udesc);
            if constexpr (kQBlk == 6u) TCGen05::cp_32x128b_warpx4(tmem_sf_q + 4u, udesc);
          }
        }
      }

      const uint64_t b_desc = kIsMxfp4 ? TCGen05::make_sw64_desc(sm.q) : TCGen05::make_sw128_desc(sm.q);
      Ring<kKVStages> k_ring;
      Ring<2u> acc_ring;
      uint32_t q_phase = 0u;
      uint32_t wave = 0u;

      auto run_mma_tiles = [&](uint32_t n_tiles) {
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
            issue_mma_d128<kScaleF32, kMmaN>(tmem_base + as * kMmaN, a_desc, b_desc, tmem_sf_a, tmem_sf_q);
            TCGen05::commit(&sm.acc_full[as]);
            TCGen05::commit(&sm.k_empty[ks]);
          }
          acc_ring.advance();
          k_ring.advance();
        }
      };

      while (true) {
        const uint32_t wave_base = wave * gridDim.x;
        if (wave_base >= p.num_q_blocks) break;
        const uint32_t rem_q = p.num_q_blocks - wave_base;
        const uint32_t wave_len = (rem_q < gridDim.x) ? rem_q : gridDim.x;
        if (blockIdx.x >= wave_len) break;
        const uint32_t qb = wave_base + ((wave & 1u) ? (wave_len - 1u - blockIdx.x) : blockIdx.x);
        ++wave;

        const BlockBounds<kQBlk> br = compute_block_bounds<kQBlk>(p, qb);
        if (br.long_mask == 0u) continue;

        mbar_wait_parity(&sm.q_full, q_phase);
        __syncwarp();

        if constexpr (!kScaleF32) {
          if (p.has_q_scales != 0u && elect_one_lane()) {
            TCGen05::cp_32x128b_warpx4(tmem_sf_q, TCGen05::make_sf_desc(sm.sf_q[0]));
            if constexpr (kQBlk == 6u) {
              TCGen05::cp_32x128b_warpx4(tmem_sf_q + 4u, TCGen05::make_sf_desc(sm.sf_q[1]));
            }
          }
        }

        run_mma_tiles(br.num_k_tiles);

        __syncwarp();
        if (elect_one_lane()) TCGen05::commit(&sm.q_done);
        mbar_wait_parity(&sm.q_done, q_phase);
        const uint32_t ex_mask = sm.need_exact[q_phase];
        q_phase ^= 1u;

        if (ex_mask != 0u) {
          const uint32_t ex_passes = (((ex_mask & 0x15u) != 0u) ? 4u : 0u) + (((ex_mask & 0x2Au) != 0u) ? 4u : 0u);
          run_mma_tiles(ex_passes * br.num_k_tiles);
          __syncwarp();
          if (elect_one_lane()) TCGen05::commit(&sm.exact_done);
        }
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

template <bool kScaleF32, uint32_t kQBlk>
inline void launch_unified_impl(
    int dev_id, uint32_t grid, const CUtensorMap& tmap_q, const CUtensorMap& tmap_k,
    const FusedMqaParams& p, cudaStream_t stream) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  constexpr size_t kSmemBytes = sizeof(UnifiedSmem<kQBlk>) + 1024u;
  constexpr uint32_t kThreads = (kQBlk / 2u + 1u) * 128u;
  ensure_smem_configured_fn(fused_mqa_topk_unified_kernel<kScaleF32, kQBlk>, configured, dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid, 1u, 1u);
  cfg.blockDim = dim3(kThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, fused_mqa_topk_unified_kernel<kScaleF32, kQBlk>, tmap_q, tmap_k, p));
}

template <bool kF32>
inline void dispatch_fused_mqa(
    bool use_q6, int dev_id, uint32_t grid, const CUtensorMap& tmap_q, const CUtensorMap& tmap_k,
    const FusedMqaParams& params, cudaStream_t stream) {
  if (use_q6) launch_unified_impl<kF32, 6u>(dev_id, grid, tmap_q, tmap_k, params, stream);
  else        launch_unified_impl<kF32, 4u>(dev_id, grid, tmap_q, tmap_k, params, stream);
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
    TVM_FFI_ICHECK(is_i32(q_scales) && q_scales.IsContiguous());
    TVM_FFI_ICHECK_EQ(q_scales.ndim(), 2);
    TVM_FFI_ICHECK_EQ(q_scales.size(0), M64);
    TVM_FFI_ICHECK_EQ(q_scales.size(1), static_cast<int64_t>(kNumHeads));
  }

  if (M64 == 0) return;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  if (N64 == 0) {
    const uint64_t total = uint64_t(M64) * uint64_t(top_k);
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    fill_minus_one_kernel<<<blocks, 256u, 0, stream>>>(static_cast<int32_t*>(out.data_ptr()), total);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u, 0u);

  const uint32_t M = static_cast<uint32_t>(M64);
  const uint32_t N = static_cast<uint32_t>(N64);
  const uint32_t sm_count = get_sm_count_cached(dev_id);
  const bool use_q6 = (M > sm_count * 4u);
  const uint32_t q_blk = use_q6 ? 6u : 4u;
  const uint32_t mma_n = q_blk * kNumHeads;
  const uint32_t num_q_blocks = (M + q_blk - 1u) / q_blk;
  const uint32_t grid = (num_q_blocks < sm_count) ? num_q_blocks : sm_count;

  const uint64_t need_ws = compute_workspace_bytes(grid, q_blk);
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), need_ws)
      << "workspace_u8 too small: got " << workspace_u8.size(0) << ", need " << need_ws;

  const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
  uint2* ws_u2 = reinterpret_cast<uint2*>((ws_addr + 255ull) & ~255ull);

  constexpr CUtensorMapSwizzle kSwizzle =
      kIsMxfp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
  const CUtensorMap tmap_q = make_tma_2d(
      q.data_ptr(), kSwizzle, kRowBytes, uint64_t(M) * kNumHeads, kRowBytes, kRowBytes, mma_n);
  const CUtensorMap tmap_k = make_tma_2d(
      k.data_ptr(), kSwizzle, kRowBytes, uint64_t(N), kRowBytes, kRowBytes, kKTile);

  const bool k_scales_is_f32 = is_fp32(k_scales);

  FusedMqaParams params{};
  params.k_scales_u32 = k_scales_is_f32 ? nullptr : static_cast<const uint32_t*>(k_scales.data_ptr());
  params.k_scales_f32 = k_scales_is_f32 ? static_cast<const float*>(k_scales.data_ptr()) : nullptr;
  params.q_scales_u32 = (has_q_scales != 0) ? static_cast<const uint32_t*>(q_scales.data_ptr()) : nullptr;
  params.weights = static_cast<const float*>(weights.data_ptr());
  params.cu_ks = static_cast<const int32_t*>(cu_seqlen_ks.data_ptr());
  params.cu_ke = static_cast<const int32_t*>(cu_seqlen_ke.data_ptr());
  params.out = static_cast<int32_t*>(out.data_ptr());
  params.slab = ws_u2;
  params.M = M;
  params.N = N;
  params.top_k = static_cast<uint32_t>(top_k);
  params.num_q_blocks = num_q_blocks;
  params.has_q_scales = (has_q_scales != 0) ? 1u : 0u;

  if constexpr (kIsMxfp4) {
    dispatch_fused_mqa<false>(use_q6, dev_id, grid, tmap_q, tmap_k, params, stream);
  } else {
    if (k_scales_is_f32) dispatch_fused_mqa<true>(use_q6, dev_id, grid, tmap_q, tmap_k, params, stream);
    else                 dispatch_fused_mqa<false>(use_q6, dev_id, grid, tmap_q, tmap_k, params, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsaFusedMqaTopkPrefill);
