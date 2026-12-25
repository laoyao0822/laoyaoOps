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
// Architecture (dynamic M >= 0, N >= 0, CUDA Graph safe, 0 stack/spills):
//   1. Adaptive Split-N (`choose_kv_splits` in {1..4}) when `ceil(M/6) < sm_count`, followed by
//      a 512-thread register-resident exact `merge_splits_topk_kernel` (`val DESC, rel_idx ASC`).
//      When `S == 1`, balances full 6-row waves + dynamic-tail `b_rows in 1..6`.
//   2. Double-buffered Q (`kQStages = 2`) + compact SMEM (`kKVStages = 6` FP8 / `10` MXFP4).
//   3. Stratified recency/sink-aware sampling (`S=8` SMEM in Short-N, `S=24` global in Long-N)
//      feeding online in-place slab compaction (`compact_slab_128`) and 2048-bin `select_cand_128`.
//   4. Software-pipelined `tcgen05.ld` overlapped with uniform `VOTEU.ANY` candidate append.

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

inline bool use_dynamic_queue(uint32_t M, uint32_t kv_splits, uint32_t sm_count) {
  return kv_splits <= 1u && sm_count > 0u && M > sm_count * kMaxQBlk && M < (1u << 29);
}

inline uint64_t compute_workspace_bytes(
    uint32_t M, uint32_t grid_ctas, uint32_t slab_rows_per_cta, uint32_t kv_splits, uint32_t top_k,
    uint32_t sm_count) {
  const uint64_t slab_bytes =
      align_up_256(uint64_t(grid_ctas) * slab_rows_per_cta * kSlabU32PerRow * sizeof(uint32_t));
  if (kv_splits <= 1u) {
    uint64_t dyn_bytes = 0ull;
    if (use_dynamic_queue(M, kv_splits, sm_count)) {
      const uint64_t max_items = uint64_t((M + kMaxQBlk - 1u) / kMaxQBlk) + uint64_t(sm_count);
      dyn_bytes = 256ull + 3ull * align_up_256(max_items * sizeof(uint32_t));
    }
    return slab_bytes + dyn_bytes + 256ull;
  }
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
  uint32_t* work_meta;       // [0]=atomic work counter, [1]=num_active_items (nullptr -> static schedule)
  const uint32_t* work_desc; // LPT-sorted packed `(m0 << 3) | b_rows` work descriptors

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
  uint32_t hist_sink[32u];   // 128 B: bank-conflict-free sink for branchless red.shared.add.u32
  uint32_t tie_keys[128u];   // 512 B: bitonic tie-sort keys for eq <= 128
  uint32_t tie_buf[128u];    // 512 B: bitonic tie-sort rel indices for eq <= 128
  uint32_t warp_sum[4u];
  uint32_t warp_min[4u];
  uint32_t warp_cnt[2u][4u];
  uint32_t warp_aux[2u][4u];
  uint32_t meta[16u];        // 64 B: per-WG block/ring metadata kept off caller registers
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
  uint64_t item_ready[kQStages];
  uint64_t k_full[kKVStages];
  uint64_t k_empty[kKVStages];
  uint64_t acc_full[2u];
  uint64_t acc_empty[2u];
  uint64_t drain_bar;
  uint32_t tmem_base;
  uint32_t need_exact[kQStages];
  uint32_t q_item[kQStages];
  uint32_t wg_mc[2u][kNumEpiWgs];
};

static_assert(sizeof(UnifiedSmem) + 1024u <= kSmemBudget, "UnifiedSmem exceeds 227 KiB budget");

// ---------------------------------------------------------------------------
// SM100 / SM103 Device Primitives (guarded so host pass has 0 unused warnings)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

constexpr uint32_t kEpiWarps = kNumEpiWgs * 4u;
constexpr uint32_t kShortSampleTiles = 8u;
constexpr uint32_t kLongSampleTiles = 24u;
constexpr uint32_t kCompactTrigger = 1856u;   // leaves `(2016 - mc) >> 5 >= 5` tiles of slack before cap
constexpr uint32_t kCompactMaxTopK = 4096u;   // rebalance target <= ceil((4096 + 256) / 4) = 1088 <= 1152
constexpr uint32_t kRebalanceThresh = 1152u;
constexpr uint32_t kUnitUe8m0x4 = 0x7F7F7F7Fu;
constexpr uint32_t kKBoxTx = kKTile * kRowBytes;
constexpr uint32_t kWorkDone = 0xFFFFFFFFu;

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

__device__ __forceinline__ uint32_t ordered_to_f32_bits(uint32_t key) {
  if (key == 0u) return 0xFF800000u;
  return (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
}

__device__ __forceinline__ float ordered_to_f32(uint32_t key) {
  return __uint_as_float(ordered_to_f32_bits(key));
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

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (uint32_t d = 16u; d > 0u; d >>= 1u) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_prefix_4(const uint32_t* a, uint32_t w) {
  uint32_t s = 0u;
  if (w > 0u) s += a[0];
  if (w > 1u) s += a[1];
  if (w > 2u) s += a[2];
  return s;
}

__device__ __forceinline__ uint32_t max4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return max(max(a, b), max(c, d));
}

__device__ __forceinline__ uint32_t max4_uniform(const uint32_t* a) {
  return __shfl_sync(0xFFFFFFFFu, max4(a[0], a[1], a[2], a[3]), 0);
}

__device__ __forceinline__ uint32_t pick3(uint32_t i, uint32_t a, uint32_t b, uint32_t c) {
  return (i == 0u) ? a : ((i == 1u) ? b : c);
}

__device__ __forceinline__ uint32_t pick4(uint32_t i, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return (i == 0u) ? a : ((i == 1u) ? b : ((i == 2u) ? c : d));
}

__device__ __forceinline__ void clamp_row_range(
    int32_t s, int32_t e, int32_t n_i32, uint32_t& out_s, uint32_t& out_e) {
  if (s < 0) s = 0;
  if (s > n_i32) s = n_i32;
  if (e < s) e = s;
  if (e > n_i32) e = n_i32;
  out_s = static_cast<uint32_t>(s);
  out_e = static_cast<uint32_t>(e);
}

// Stratified recency/sink-aware sample geometry:
//   Short-N (S=8,  T>8 ): 1 sink (0) | 4 centered body | 2 centered near-tail | 1 tail (T-1)
//   Long-N  (S=24, T>24): 1 sink (0) | 16 centered body | 4 centered near-tail | 3 tail (T-3..T-1)
// Strictly increasing in [0, T) and exact partition: sum_u samp_tile_weight(u, T) == T.
template <bool kShort>
struct SampleLayout {
  static constexpr uint32_t kS = kShort ? kShortSampleTiles : kLongSampleTiles;
  static constexpr uint32_t kTailN = kShort ? 1u : 3u;
  static constexpr uint32_t kFixed = 1u + kTailN;
  static constexpr uint32_t kBodyShift = kShort ? 2u : 4u;
  static constexpr uint32_t kBodyN = 1u << kBodyShift;
  static constexpr uint32_t kNearShift = kShort ? 1u : 2u;
  static constexpr uint32_t kNearN = 1u << kNearShift;
  static constexpr uint32_t kNearMax = kShort ? 32u : 64u;
  static constexpr uint32_t kMinSamples = kShort ? 256u : 512u;
  static constexpr float kDispMult = kShort ? 2.5f : 2.2f;

  __device__ __forceinline__ static void compute_lens(uint32_t T, uint32_t& body_len, uint32_t& near_len) {
    near_len = (T - kFixed) >> 2;
    if (near_len < kNearN) near_len = kNearN;
    if (near_len > kNearMax) near_len = kNearMax;
    const uint32_t max_near = T - kFixed - kBodyN;
    if (near_len > max_near) near_len = max_near;
    body_len = T - kFixed - near_len;
  }
};

template <bool kShort>
__device__ __forceinline__ uint32_t samp_tile_idx(uint32_t u, uint32_t T) {
  using L = SampleLayout<kShort>;
  if (T <= L::kS) return u;
  if (u == 0u) return 0u;
  if (u >= L::kS - L::kTailN) return T - (L::kS - u);
  uint32_t body_len, near_len;
  L::compute_lens(T, body_len, near_len);
  if (u <= L::kBodyN) {
    const uint32_t step_b = body_len >> L::kBodyShift;
    return 1u + ((step_b - 1u) >> 1) + (u - 1u) * step_b;
  }
  const uint32_t step_n = near_len >> L::kNearShift;
  return (1u + body_len) + ((step_n - 1u) >> 1) + (u - 1u - L::kBodyN) * step_n;
}

template <bool kShort>
__device__ __forceinline__ uint32_t samp_tile_weight_pre(uint32_t u, uint32_t T, uint32_t body_len, uint32_t near_len) {
  using L = SampleLayout<kShort>;
  if (T <= L::kS || u == 0u || u >= L::kS - L::kTailN) return 1u;
  if (u <= L::kBodyN) {
    return (body_len >> L::kBodyShift) + (((u - 1u) < (body_len & (L::kBodyN - 1u))) ? 1u : 0u);
  }
  return (near_len >> L::kNearShift) + (((u - 1u - L::kBodyN) < (near_len & (L::kNearN - 1u))) ? 1u : 0u);
}

// Branchless uniform-register Phase-B stepper (skips tiles already emitted during Loop 1).
template <bool kShort>
struct StratifiedStepper {
  uint32_t k_cur;
  uint32_t next_skip_k;
  uint32_t step_k;
  uint32_t body_end_k;
  uint32_t near_start_k;
  uint32_t near_step_k;
  uint32_t near_jump_k;
  uint32_t near_end_k;

  __device__ __forceinline__ StratifiedStepper(uint32_t bks_in, uint32_t T_in) {
    using L = SampleLayout<kShort>;
    const uint32_t bks = __shfl_sync(0xFFFFFFFFu, bks_in, 0);
    const uint32_t T = __shfl_sync(0xFFFFFFFFu, T_in, 0);
    uint32_t body_len, near_len;
    L::compute_lens(T, body_len, near_len);
    const uint32_t step_b = body_len >> L::kBodyShift;
    const uint32_t step_n = near_len >> L::kNearShift;
    const uint32_t b0 = 1u + ((step_b - 1u) >> 1);
    const uint32_t n0 = 1u + body_len + ((step_n - 1u) >> 1);
    step_k = step_b * kKTile;
    near_start_k = bks + n0 * kKTile;
    near_step_k = step_n * kKTile;
    near_jump_k = (step_n == 1u) ? (L::kNearN * kKTile) : kKTile;
    near_end_k = (step_n == 1u) ? near_start_k : (near_start_k + (L::kNearN - 1u) * near_step_k);
    if (step_b == 1u) {
      body_end_k = 0u;
      k_cur = bks + (1u + L::kBodyN) * kKTile;
      if (k_cur == near_start_k) {
        k_cur += near_jump_k;
        next_skip_k = (step_n == 1u) ? 0xFFFFFFFFu : (near_start_k + near_step_k);
      } else {
        next_skip_k = near_start_k;
      }
    } else if (step_b == 2u) {
      k_cur = bks + 2u * kKTile;
      next_skip_k = bks + 3u * kKTile;
      body_end_k = bks + (1u + (L::kBodyN - 1u) * 2u) * kKTile;
    } else {
      k_cur = bks + kKTile;
      next_skip_k = bks + b0 * kKTile;
      body_end_k = bks + (b0 + (L::kBodyN - 1u) * step_b) * kKTile;
    }
  }

  __device__ __forceinline__ void store_cold(uint32_t* dst) const {
    dst[0] = step_k;
    dst[1] = body_end_k;
    dst[2] = near_start_k;
    dst[3] = near_step_k;
    dst[4] = near_jump_k;
    dst[5] = near_end_k;
  }

  __device__ __forceinline__ uint32_t next_k0() {
    const uint32_t out = k_cur;
    const uint32_t nk = k_cur + kKTile;
    const bool hit = (nk == next_skip_k);
    const bool in_near = (next_skip_k >= near_start_k);
    k_cur = hit ? (nk + (in_near ? near_jump_k : kKTile)) : nk;
    const uint32_t ns_next =
        (next_skip_k < body_end_k) ? (next_skip_k + step_k)
        : (next_skip_k == body_end_k) ? near_start_k
        : (next_skip_k < near_end_k) ? (next_skip_k + near_step_k)
        : 0xFFFFFFFFu;
    next_skip_k = hit ? ns_next : next_skip_k;
    return out;
  }
};

// 2-UR epilogue stepper: keeps only `(k_cur, next_skip_k)` live in Loop 2 to stay within the UR budget.
struct EpiStepper {
  uint32_t k_cur;
  uint32_t next_skip_k;

  __device__ __forceinline__ void advance(const uint32_t* cold) {
    k_cur += kKTile;
    if (__builtin_expect(k_cur == next_skip_k, 0)) {
      const uint32_t step_k       = __shfl_sync(0xFFFFFFFFu, cold[0], 0);
      const uint32_t body_end_k   = __shfl_sync(0xFFFFFFFFu, cold[1], 0);
      const uint32_t near_start_k = __shfl_sync(0xFFFFFFFFu, cold[2], 0);
      const uint32_t near_step_k  = __shfl_sync(0xFFFFFFFFu, cold[3], 0);
      const uint32_t near_jump_k  = __shfl_sync(0xFFFFFFFFu, cold[4], 0);
      const uint32_t near_end_k   = __shfl_sync(0xFFFFFFFFu, cold[5], 0);
      k_cur += (next_skip_k >= near_start_k) ? near_jump_k : kKTile;
      if (next_skip_k < body_end_k) {
        next_skip_k += step_k;
      } else if (next_skip_k == body_end_k) {
        next_skip_k = near_start_k;
      } else if (next_skip_k < near_end_k) {
        next_skip_k += near_step_k;
      } else {
        next_skip_k = 0xFFFFFFFFu;
      }
    }
  }
};

// Branchless filter predicate using pre-offset `max_k = m_ks + max_rel`.
__device__ __forceinline__ bool pass_tau_k(bool valid, float v, uint32_t k_idx, float tau_f, uint32_t max_k) {
  return valid & ((v > tau_f) | ((v == tau_f) & (k_idx <= max_k)));
}

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Branchless SMEM histogram increment (`red.shared.add.u32` -> unconditional ATOMS.POPC.INC.32).
// Redirects inactive lanes to per-lane `hist[2048 + lane]` (`hist_sink[32]`), eliminating all
// divergent BSSY/BRA/BSYNC (and ptxas 13.2 NOP-before-BSYNC) in unrolled radix passes.
__device__ __forceinline__ void smem_hist_add_pred(uint32_t* hist, uint32_t bin, bool pred) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t addr = to_shared(hist + (pred ? bin : (2048u + lane)));
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void smem_hist_add_pred(
    uint32_t* hist, uint32_t bin, bool pred, uint32_t val) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t addr = to_shared(hist + (pred ? bin : (2048u + lane)));
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(addr), "r"(val) : "memory");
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
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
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

// Uniform warp-skip + branchless predicated 64-bit store; keeps `cnt` uniform across lanes.
__device__ __forceinline__ void append_cand_uniform(
    bool hit, float val, uint32_t rel, uint32_t& cnt, uint2* g_dst, uint32_t lmask) {
  if (__any_sync(0xFFFFFFFFu, hit)) {
    const uint32_t m = __shfl_sync(0xFFFFFFFFu, __ballot_sync(0xFFFFFFFFu, hit), 0);
    const uint32_t pos = cnt + static_cast<uint32_t>(__popc(m & lmask));
    st_global_u2_pred(hit && (pos < kWarpCandCap), g_dst + pos, __float_as_uint(val), rel);
    cnt += static_cast<uint32_t>(__popc(m));
  }
}

// In-place compaction emit (`pos <= j < kWarpCandCap` by construction).
__device__ __forceinline__ void compact_emit_u2(
    bool keep, uint32_t raw_val, uint32_t rel, uint32_t& cnt, uint2* g_dst, uint32_t lmask) {
  if (__any_sync(0xFFFFFFFFu, keep)) {
    const uint32_t mk = __ballot_sync(0xFFFFFFFFu, keep);
    const uint32_t pos = cnt + static_cast<uint32_t>(__popc(mk & lmask));
    st_global_u2_pred(keep, g_dst + pos, raw_val, rel);
    cnt += __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(__popc(mk)), 0);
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
  const uint32_t bw = warp_prefix_4(warp_sum, w);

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

__device__ __forceinline__ void emit_kv(
    bool hit,
    uint32_t key,
    uint32_t val,
    uint32_t& out_cnt,
    uint32_t* dst_k,
    uint32_t* dst_v,
    uint32_t lane,
    uint32_t lmask) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
  if (mask != 0u) {
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(&out_cnt, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (hit) {
      const uint32_t p = base + static_cast<uint32_t>(__popc(mask & lmask));
      dst_k[p] = key;
      dst_v[p] = val;
    }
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
// Stratified Tau Estimation (Short-N S=8 SMEM & Long-N S=24 Global) +
// In-Place Online Adaptive Slab Compaction
// ---------------------------------------------------------------------------

struct TauResult {
  uint32_t new_cnt;
  float tau_f;
  uint32_t max_rel;
};

struct KeyStats {
  uint32_t g_min;
  uint32_t g_max;
  uint32_t g_min_spos;
  uint32_t total_spos;
  uint32_t total_zero;
};

struct WarpKeyAccum {
  uint32_t min_k = 0xFFFFFFFFu;
  uint32_t max_k = 0u;
  uint32_t min_spos = 0xFFFFFFFFu;
  uint32_t spos_cnt = 0u;
  uint32_t zero_cnt = 0u;

  __device__ __forceinline__ void add(uint32_t ok) {
    if (ok < min_k) min_k = ok;
    if (ok > max_k) max_k = ok;
    if (ok > 0x80000000u) {
      ++spos_cnt;
      if (ok < min_spos) min_spos = ok;
    } else if (ok == 0x80000000u) {
      ++zero_cnt;
    }
  }
};

// Reduces warp key stats across a 4-warp WG; uses `s.warp_cnt[0]` and preserves `s.warp_cnt[1]`.
__device__ __forceinline__ KeyStats reduce_key_stats_128(
    WarpKeyAccum acc, WgSelBase& s, uint32_t lane, uint32_t w, uint32_t bar_id) {
  acc.min_k = warp_reduce_min(acc.min_k);
  acc.max_k = warp_reduce_max(acc.max_k);
  acc.min_spos = warp_reduce_min(acc.min_spos);
  acc.spos_cnt = warp_reduce_sum(acc.spos_cnt);
  acc.zero_cnt = warp_reduce_sum(acc.zero_cnt);
  if (lane == 0u) {
    s.warp_min[w] = acc.min_k;
    s.warp_sum[w] = acc.max_k;
    s.warp_aux[0][w] = acc.min_spos;
    s.warp_aux[1][w] = acc.spos_cnt;
    s.warp_cnt[0][w] = acc.zero_cnt;
  }
  bar_sync(bar_id, 128u);

  KeyStats st{s.warp_min[0], s.warp_sum[0], s.warp_aux[0][0], s.warp_aux[1][0], s.warp_cnt[0][0]};
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_min[i] < st.g_min) st.g_min = s.warp_min[i];
    if (s.warp_sum[i] > st.g_max) st.g_max = s.warp_sum[i];
    if (s.warp_aux[0][i] < st.g_min_spos) st.g_min_spos = s.warp_aux[0][i];
    st.total_spos += s.warp_aux[1][i];
    st.total_zero += s.warp_cnt[0][i];
  }
  bar_sync(bar_id, 128u);
  return st;
}

// Shared stratified weighted-quantile estimator + cluster-variance safety check.
// Preserves `s.hist[1024..2047]` and `s.tie_buf[0..127]` (live for Row 1 in Short-N).
template <bool kShort>
__device__ __forceinline__ uint32_t estimate_stratified_tau_128(
    const uint32_t (&r_ok)[SampleLayout<kShort>::kS],
    uint32_t vmask,
    uint32_t T,
    uint32_t S_tiles,
    uint32_t row_len,
    uint32_t top_k,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id,
    bool& keep_all,
    bool& cap_plateau_rel) {
  using L = SampleLayout<kShort>;
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;

  uint32_t w_min = 0xFFFFFFFFu;
  uint32_t w_max = 0u;
  uint32_t w_min_spos = 0xFFFFFFFFu;
  uint32_t my_scnt = 0u;
  uint32_t my_wsum = 0u;
  uint32_t my_spos_w = 0u;
  uint32_t my_ge0_w = 0u;
  float my_w2sum = 0.0f;
  uint32_t my_vtile = 0u;

  {
    uint32_t body_len = 0u, near_len = 0u;
    if (T > L::kS) L::compute_lens(T, body_len, near_len);
#pragma unroll
    for (uint32_t u = 0u; u < L::kS; ++u) {
      if (u < S_tiles && ((vmask >> u) & 1u) != 0u) {
        const uint32_t wt = samp_tile_weight_pre<kShort>(u, T, body_len, near_len);
        const uint32_t ok = r_ok[u];
        ++my_scnt;
        my_wsum += wt;
        my_w2sum += static_cast<float>(wt) * static_cast<float>(wt);
        my_vtile |= (1u << u);
        if (ok < w_min) w_min = ok;
        if (ok > w_max) w_max = ok;
        if (ok >= 0x80000000u) {
          my_ge0_w += wt;
          if (ok > 0x80000000u) {
            my_spos_w += wt;
            if (ok < w_min_spos) w_min_spos = ok;
          }
        }
      }
    }
  }

  const uint32_t w_scnt = warp_reduce_sum(my_scnt);
  const uint32_t w_wsum = warp_reduce_sum(my_wsum);
  const uint32_t w_spos_w = warp_reduce_sum(my_spos_w);
  const uint32_t w_ge0_w = warp_reduce_sum(my_ge0_w);
  const float w_w2sum = warp_reduce_sum_f32(my_w2sum);
  const uint32_t w_vtile = __reduce_or_sync(0xFFFFFFFFu, my_vtile);
  w_min = warp_reduce_min(w_min);
  w_max = warp_reduce_max(w_max);
  w_min_spos = warp_reduce_min(w_min_spos);

  if (lane == 0u) {
    s.warp_cnt[0][w] = w_scnt;
    s.warp_cnt[1][w] = w_vtile;
    s.warp_min[w] = w_min;
    s.warp_sum[w] = w_max;
    s.warp_aux[0][w] = w_min_spos;
    s.warp_aux[1][w] = w_spos_w;
    s.tie_keys[w] = w_wsum;
    s.tie_keys[4u + w] = w_ge0_w;
    s.tie_keys[8u + w] = __float_as_uint(w_w2sum);
  }
  uint32_t* const hist = s.hist;  // only touches hist[0..1023], preserving hist[1024..2047]
  zero_hist_128<1024u>(hist, tid_wg);
  bar_sync(bar_id, 128u);

  const uint32_t scnt = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];
  const uint32_t g_vtile = s.warp_cnt[1][0] | s.warp_cnt[1][1] | s.warp_cnt[1][2] | s.warp_cnt[1][3];
  uint32_t g_min = s.warp_min[0], g_max = s.warp_sum[0], g_min_spos = s.warp_aux[0][0];
  uint32_t total_spos_w = s.warp_aux[1][0];
  uint32_t W_total = s.tie_keys[0];
  uint32_t total_ge0_w = s.tie_keys[4];
  float g_w2sum = __uint_as_float(s.tie_keys[8]);
#pragma unroll
  for (uint32_t i = 1u; i < 4u; ++i) {
    if (s.warp_min[i] < g_min) g_min = s.warp_min[i];
    if (s.warp_sum[i] > g_max) g_max = s.warp_sum[i];
    if (s.warp_aux[0][i] < g_min_spos) g_min_spos = s.warp_aux[0][i];
    total_spos_w += s.warp_aux[1][i];
    W_total += s.tie_keys[i];
    total_ge0_w += s.tie_keys[4u + i];
    g_w2sum += __uint_as_float(s.tie_keys[8u + i]);
  }
  bar_sync(bar_id, 128u);

  cap_plateau_rel = false;
  keep_all = (T <= L::kS) || (row_len <= top_k) || (scnt < L::kMinSamples) || (W_total <= top_k);
  if (keep_all) {
    if constexpr (!kShort) {
      if (tid_wg == 0u && row_len > kRowCandCap) s.meta[9] = 1u;
    }
    return 0u;
  }
  if (g_min >= g_max) {
    // Constant finite plateau: cap tie admission at first `top_k` valid keys.
    if (g_min >= 0x00800000u) {
      cap_plateau_rel = true;
      return g_min;
    }
    keep_all = true;
    if constexpr (!kShort) {
      if (tid_wg == 0u && row_len > kRowCandCap) s.meta[9] = 1u;
    }
    return 0u;
  }

  const float p_sel = static_cast<float>(top_k) / static_cast<float>(row_len);
  const float mu_w = fmaxf(static_cast<float>(top_k), static_cast<float>(W_total) * p_sel);
  const float sd_w = sqrtf(g_w2sum * p_sel * (1.0f - p_sel));
  uint32_t w_target = static_cast<uint32_t>(mu_w + 4.25f * sd_w) + 32u;
  if (w_target + 512u >= W_total) {
    keep_all = true;
    if constexpr (!kShort) {
      if (tid_wg == 0u && row_len > kRowCandCap) s.meta[9] = 1u;
    }
    return 0u;
  }

  uint32_t tau_key = g_min;
  uint32_t lo_key = g_min;
  uint32_t shift0 = 0u;
  uint32_t hist_total = 0u;
  uint32_t sb0 = 0u;
  uint32_t sb0_above = 0u;
  uint32_t sb0_eq = 0u;
  bool used_hist = false;

  if (total_spos_w >= w_target) {
    if (g_min_spos < g_max) {
      used_hist = true;
      lo_key = g_min_spos;
      hist_total = total_spos_w;
    } else {
      tau_key = g_max;
    }
  } else if (total_ge0_w >= w_target) {
    // ReLU zero plateau covers w_target: cap 0.0f tie admission when all sampled scores >= 0.0f.
    if (g_min >= 0x80000000u) {
      cap_plateau_rel = true;
      return 0x80000000u;
    }
    tau_key = 0x80000000u;
  } else {
    used_hist = true;
    lo_key = g_min;
    hist_total = W_total;
  }

  if (used_hist) {
    const uint32_t span = g_max - lo_key;
    const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
    shift0 = (bits > 10u) ? (bits - 10u) : 0u;
    uint32_t body_len = 0u, near_len = 0u;
    if (T > L::kS) L::compute_lens(T, body_len, near_len);
#pragma unroll
    for (uint32_t u = 0u; u < L::kS; ++u) {
      const uint32_t ok = r_ok[u];
      const bool hit = (u < S_tiles) && (((vmask >> u) & 1u) != 0u) && (ok >= lo_key);
      smem_hist_add_pred(
          hist, (ok - lo_key) >> shift0, hit, samp_tile_weight_pre<kShort>(u, T, body_len, near_len));
    }
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<1024u>(hist, s.warp_sum, w_target, s.match, tid_wg, bar_id);
    sb0 = s.match.bin;
    sb0_above = s.match.above;
    sb0_eq = s.match.eq;
    tau_key = lo_key + (sb0 << shift0);
  }

  // Over-dispersion / spike-dominance check across sampled tiles (reuses s.tie_keys[0..4*kS-1]).
#pragma unroll
  for (uint32_t u = 0u; u < L::kS; ++u) {
    const bool h = (u < S_tiles) && (((vmask >> u) & 1u) != 0u) && (r_ok[u] >= tau_key);
    const uint32_t wc = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, h)));
    if (lane == 0u) s.tie_keys[w * L::kS + u] = wc;
  }
  bar_sync(bar_id, 128u);

  if (tid_wg < L::kS) {
    s.tie_keys[tid_wg] += s.tie_keys[L::kS + tid_wg] +
                          s.tie_keys[2u * L::kS + tid_wg] + s.tie_keys[3u * L::kS + tid_wg];
  }
  bar_sync(bar_id, 128u);

  uint32_t actual_hits = 0u;
  uint32_t W_hits = 0u;
  uint32_t W_spike_over = 0u;
  uint32_t real_from_spikes = 0u;
  constexpr uint32_t kNearBeg = 1u + L::kBodyN;
  constexpr uint32_t kNearEnd = L::kBodyN + L::kNearN;
  float sum_xc_b = 0.0f;
  uint32_t nb = 0u;
  uint32_t max_body_over = 0u;
  uint32_t max_near_over = 0u;
  uint32_t max_near_over2 = 0u;
  float var_body = 0.0f;
  {
    uint32_t body_len = 0u, near_len = 0u;
    if (T > L::kS) L::compute_lens(T, body_len, near_len);
#pragma unroll
    for (uint32_t u = 0u; u < L::kS; ++u) {
      const uint32_t xc = s.tie_keys[u];
      const uint32_t wt_u = samp_tile_weight_pre<kShort>(u, T, body_len, near_len);
      const uint32_t y = xc * wt_u;
      const uint32_t over = y - xc;
      actual_hits += xc;
      W_hits += y;
      if (wt_u > 1u && xc >= 16u) {
        W_spike_over += kKTile * (wt_u - 1u);
        real_from_spikes += xc;
      }
      if (u >= 1u && u <= L::kBodyN && ((g_vtile >> u) & 1u)) {
        sum_xc_b += static_cast<float>(xc);
        if (over > max_body_over) max_body_over = over;
        ++nb;
      } else if (u >= kNearBeg && u <= kNearEnd && ((g_vtile >> u) & 1u)) {
        if (over > max_near_over) {
          max_near_over2 = max_near_over;
          max_near_over = over;
        } else if (over > max_near_over2) {
          max_near_over2 = over;
        }
      }
    }
    if constexpr (!kShort) {
      // Multi-tile near-tail recency corroborated by hot tail tiles is not a 1-tile outlier spike.
      if (s.tie_keys[L::kS - 3u] + s.tie_keys[L::kS - 2u] >= 96u) {
        max_near_over -= max_near_over2;
      }
    }
    if (nb >= 2u) {
      // Stratified variance of sum_{u in body} wt_u * xc_u using tile-rate variance (avoids false
      // over-dispersion when body_len % kBodyN != 0 mixes wt_u and wt_u+1).
      const float mean_xc = sum_xc_b / static_cast<float>(nb);
      const float mean_wt = static_cast<float>(body_len) * (1.0f / static_cast<float>(L::kBodyN));
      float ss = 0.0f;
#pragma unroll
      for (uint32_t u = 1u; u <= L::kBodyN; ++u) {
        if ((g_vtile >> u) & 1u) {
          const float d = static_cast<float>(s.tie_keys[u]) - mean_xc;
          ss += d * d;
        }
      }
      var_body = (static_cast<float>(nb) / static_cast<float>(nb - 1u)) * (mean_wt * mean_wt) * ss;
    }
  }
  bar_sync(bar_id, 128u);

  const float se_body = sqrtf(var_body);
  const bool spike_dom = (W_hits < top_k + max_body_over) || (W_hits < top_k + max_near_over);
  const bool over_disp = (se_body > L::kDispMult * sd_w) &&
                         (static_cast<float>(W_hits) - 3.0f * se_body < static_cast<float>(top_k));
  const bool safe = (actual_hits >= top_k) || (!spike_dom && !over_disp);

  if (!safe) {
    const uint32_t w_t2_var =
        static_cast<uint32_t>(static_cast<float>(top_k) + 4.0f * se_body) + max_body_over + max_near_over + 64u;
    const uint32_t rem_need = (w_target > real_from_spikes) ? (w_target - real_from_spikes) : 0u;
    const uint32_t w_t2_cap = W_spike_over + rem_need;
    const uint32_t w_t2 = (w_t2_var < w_t2_cap) ? w_t2_var : w_t2_cap;
    if (w_t2 > w_target) {
      w_target = w_t2;
      if (used_hist && w_target <= hist_total) {
        find_threshold_bin_128<1024u>(hist, s.warp_sum, w_target, s.match, tid_wg, bar_id);
        sb0 = s.match.bin;
        sb0_above = s.match.above;
        sb0_eq = s.match.eq;
        tau_key = lo_key + (sb0 << shift0);
      } else {
        keep_all = true;
        if constexpr (!kShort) {
          if (tid_wg == 0u && row_len > kRowCandCap) s.meta[9] = 1u;
        }
        return 0u;
      }
    }
  }

  if constexpr (!kShort) {
    if (tid_wg == 0u && w_target > 5400u) s.meta[9] = 1u;
  }

  if (used_hist && shift0 > 0u && sb0_eq > 256u) {
    const uint32_t s_rem = w_target - sb0_above;
    const uint32_t shift1 = (shift0 > 10u) ? (shift0 - 10u) : 0u;
    zero_hist_128<1024u>(hist, tid_wg);
    bar_sync(bar_id, 128u);
    uint32_t body_len = 0u, near_len = 0u;
    if (T > L::kS) L::compute_lens(T, body_len, near_len);
#pragma unroll
    for (uint32_t u = 0u; u < L::kS; ++u) {
      const uint32_t ok = r_ok[u];
      const uint32_t d = ok - lo_key;
      const bool hit = (u < S_tiles) && (((vmask >> u) & 1u) != 0u) && (ok >= lo_key) && ((d >> shift0) == sb0);
      smem_hist_add_pred(
          hist, (d - (sb0 << shift0)) >> shift1, hit, samp_tile_weight_pre<kShort>(u, T, body_len, near_len));
    }
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<1024u>(hist, s.warp_sum, s_rem, s.match, tid_wg, bar_id);
    tau_key += (s.match.bin << shift1);
  }

  if (tau_key < 0x00800000u) {
    keep_all = true;
    if constexpr (!kShort) {
      if (tid_wg == 0u && row_len > kRowCandCap) s.meta[9] = 1u;
    }
    return 0u;
  }
  return tau_key;
}

// Short-N SMEM-sampled tau (`S_tiles <= 8`): stages `s.hist[0..1023]` or `[1024..2047]` into registers
// so the lower half can hold the 1024-bin histogram while preserving row 1 in the upper half.
__device__ __noinline__ TauResult compute_tau_from_smem_128(
    uint2* w_cand,
    uint32_t row_flags,
    uint32_t top_k,
    uint32_t vmask,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lmask = get_lanemask_lt();
  const uint32_t T = s.meta[7];
  const uint32_t S_tiles = (T < kShortSampleTiles) ? T : kShortSampleTiles;
  const uint32_t block_ks = s.meta[6];
  const bool is_r1 = (row_flags & 1u) != 0u;
  const uint32_t my_ks = is_r1 ? s.meta[3] : s.meta[2];
  const uint32_t row_len = is_r1 ? s.meta[5] : s.meta[4];
  const uint32_t* const hist_src = s.hist + (((row_flags & 2u) != 0u) ? 1024u : 0u);

  uint32_t r_ok[kShortSampleTiles];
#pragma unroll
  for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
    r_ok[u] = (u < S_tiles && ((vmask >> u) & 1u) != 0u) ? f32_bits_to_ordered(hist_src[u * kKTile + tid_wg]) : 0u;
  }
  bar_sync(bar_id, 128u);

  bool keep_all = false;
  bool cap_plateau_rel = false;
  const uint32_t tau_key = estimate_stratified_tau_128<true>(
      r_ok, vmask, T, S_tiles, row_len, top_k, s, tid_wg, bar_id, keep_all, cap_plateau_rel);
  const uint32_t my_lo = is_r1 ? s.meta[11] : s.meta[10];
  const uint32_t init_max_rel = cap_plateau_rel ? ((my_lo - my_ks) + top_k - 1u) : 0xFFFFFFFFu;

  uint32_t new_cnt = 0u;
#pragma unroll
  for (uint32_t u = 0u; u < kShortSampleTiles; ++u) {
    if (u < S_tiles) {
      const bool valid = ((vmask >> u) & 1u) != 0u;
      const uint32_t rel = block_ks + samp_tile_idx<true>(u, T) * kKTile + tid_wg - my_ks;
      const uint32_t ok = r_ok[u];
      const bool keep = valid && (keep_all || (ok > tau_key) || (ok == tau_key && rel <= init_max_rel));
      compact_emit_u2(keep, ordered_to_f32_bits(ok), rel, new_cnt, w_cand, lmask);
    }
  }
  const float tau_f = keep_all ? __uint_as_float(0xFF800000u) : ordered_to_f32(tau_key);
  return TauResult{new_cnt, tau_f, init_max_rel};
}

// Long-N global-sampled tau + in-place compaction (`S_tiles <= 24`, sentinel `rel == 0xFFFFFFFFu`).
__device__ __noinline__ TauResult compute_tau_and_compact_128(
    uint2* w_cand,
    uint32_t is_r1,
    uint32_t top_k,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t lmask = get_lanemask_lt();
  const uint32_t T = s.meta[7];
  const uint32_t S_tiles = (T < kLongSampleTiles) ? T : kLongSampleTiles;
  const uint32_t row_len = (is_r1 != 0u) ? s.meta[5] : s.meta[4];

  uint32_t r_ok[kLongSampleTiles];
  uint32_t r_rel[kLongSampleTiles];
  uint32_t vmask = 0u;
#pragma unroll
  for (uint32_t u = 0u; u < kLongSampleTiles; ++u) {
    if (u < S_tiles) {
      const uint2 cv = ld_global_u2(w_cand + u * 32u + lane);
      r_ok[u] = (cv.y != 0xFFFFFFFFu) ? f32_bits_to_ordered(cv.x) : 0u;
      r_rel[u] = cv.y;
      if (cv.y != 0xFFFFFFFFu) vmask |= (1u << u);
    } else {
      r_ok[u] = 0u;
      r_rel[u] = 0xFFFFFFFFu;
    }
  }

  bool keep_all = false;
  bool cap_plateau_rel = false;
  const uint32_t tau_key = estimate_stratified_tau_128<false>(
      r_ok, vmask, T, S_tiles, row_len, top_k, s, tid_wg, bar_id, keep_all, cap_plateau_rel);
  const uint32_t my_ks = (is_r1 != 0u) ? s.meta[3] : s.meta[2];
  const uint32_t my_lo = (is_r1 != 0u) ? s.meta[11] : s.meta[10];
  const uint32_t init_max_rel = cap_plateau_rel ? ((my_lo - my_ks) + top_k - 1u) : 0xFFFFFFFFu;

  uint32_t new_cnt = 0u;
#pragma unroll
  for (uint32_t u = 0u; u < kLongSampleTiles; ++u) {
    if (u < S_tiles) {
      const bool valid = ((vmask >> u) & 1u) != 0u;
      const uint32_t ok = r_ok[u];
      const bool keep = valid && (keep_all || (ok > tau_key) || (ok == tau_key && r_rel[u] <= init_max_rel));
      compact_emit_u2(keep, ordered_to_f32_bits(ok), r_rel[u], new_cnt, w_cand, lmask);
    }
  }
  const float tau_f = keep_all ? __uint_as_float(0xFF800000u) : ordered_to_f32(tau_key);
  return TauResult{new_cnt, tau_f, init_max_rel};
}

// Range-compressed exact `rel_idx` pivot finder: returns `piv_rel` such that exactly `need_ties`
// elements matching `(match_all || ok == pivot)` have `rel <= piv_rel`.
template <typename ForEachPair>
__device__ __forceinline__ uint32_t find_max_rel_pivot_128_impl(
    ForEachPair&& for_each,
    bool match_all,
    uint32_t pivot,
    uint32_t need_ties,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  uint32_t* const hist = s.hist;

  uint32_t w_rmin = 0xFFFFFFFFu;
  uint32_t w_rmax = 0u;
  for_each([&](uint32_t ok, uint32_t rel) {
    if (match_all || ok == pivot) {
      if (rel < w_rmin) w_rmin = rel;
      if (rel > w_rmax) w_rmax = rel;
    }
  });
  w_rmin = warp_reduce_min(w_rmin);
  w_rmax = warp_reduce_max(w_rmax);
  if (lane == 0u) {
    s.warp_min[w] = w_rmin;
    s.warp_sum[w] = w_rmax;
  }
  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);

  const uint32_t r_min = min(min(s.warp_min[0], s.warp_min[1]), min(s.warp_min[2], s.warp_min[3]));
  const uint32_t r_max = max4(s.warp_sum[0], s.warp_sum[1], s.warp_sum[2], s.warp_sum[3]);
  bar_sync(bar_id, 128u);
  if (r_min >= r_max) return r_min;

  // Map smaller `rel` -> larger `inv_d = r_max - rel` in `[0, span]` for descending bin search.
  const uint32_t span = r_max - r_min;
  const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
  const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

  for_each([&](uint32_t ok, uint32_t rel) {
    smem_hist_add_pred(hist, (r_max - rel) >> shift0, match_all || ok == pivot);
  });
  bar_sync(bar_id, 128u);
  find_threshold_bin_128<2048u>(hist, s.warp_sum, need_ties, s.match, tid_wg, bar_id);
  const uint32_t ib0 = s.match.bin;
  uint32_t irem = need_ties - s.match.above;
  uint32_t inv_d_piv = ib0 << shift0;

  if (shift0 > 0u && s.match.eq != irem) {
    const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
    zero_hist_128<2048u>(hist, tid_wg);
    bar_sync(bar_id, 128u);
    for_each([&](uint32_t ok, uint32_t rel) {
      const uint32_t d = r_max - rel;
      smem_hist_add_pred(hist, (d - (ib0 << shift0)) >> shift1, (match_all || ok == pivot) && ((d >> shift0) == ib0));
    });
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<2048u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
    const uint32_t ib1 = s.match.bin;
    irem -= s.match.above;
    inv_d_piv = (ib0 << shift0) | (ib1 << shift1);

    if (shift1 > 0u && s.match.eq != irem) {
      zero_hist_128<1024u>(hist, tid_wg);
      bar_sync(bar_id, 128u);
      const uint32_t p22 = (ib0 << 11) | ib1;
      for_each([&](uint32_t ok, uint32_t rel) {
        const uint32_t d = r_max - rel;
        smem_hist_add_pred(hist, d - (p22 << shift1), (match_all || ok == pivot) && ((d >> shift1) == p22));
      });
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<1024u>(hist, s.warp_sum, irem, s.match, tid_wg, bar_id);
      inv_d_piv |= s.match.bin;
    }
  }
  return r_max - inv_d_piv;
}

template <bool kOrdered = false>
__device__ __forceinline__ uint32_t find_max_rel_pivot_128(
    const uint2* w_cand,
    uint32_t my_cnt,
    bool match_all,
    uint32_t pivot,
    uint32_t need_ties,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  return find_max_rel_pivot_128_impl(
      [&](auto&& fn) {
        for (uint32_t j = lane; j < my_cnt; j += 32u) {
          const uint2 cv = ld_global_u2(w_cand + j);
          fn(kOrdered ? cv.x : f32_bits_to_ordered(cv.x), cv.y);
        }
      },
      match_all, pivot, need_ties, s, tid_wg, bar_id);
}

template <uint32_t kRegChunks>
__device__ __forceinline__ uint32_t find_max_rel_pivot_reg_128(
    const uint32_t (&rk)[kRegChunks],
    const uint32_t (&ri)[kRegChunks],
    uint32_t my_cnt,
    bool match_all,
    uint32_t pivot,
    uint32_t need_ties,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  return find_max_rel_pivot_128_impl(
      [&](auto&& fn) {
#pragma unroll
        for (uint32_t c = 0u; c < kRegChunks; ++c) {
          if (c * 32u + lane < my_cnt) fn(rk[c], ri[c]);
        }
      },
      match_all, pivot, need_ties, s, tid_wg, bar_id);
}

// 2nd + 3rd pass (11 + 10 bit) radix refinement shared by `compact_slab_128` and `select_cand_128`.
template <typename ForEachKey>
__device__ __forceinline__ void refine_radix_pivot_128(
    ForEachKey&& for_each_key,
    uint32_t lo_key,
    uint32_t shift0,
    uint32_t b0,
    uint32_t stop_eq_thresh,
    uint32_t top_k,
    uint32_t& total_gt,
    uint32_t& total_eq,
    uint32_t& rem,
    uint32_t& pivot,
    bool& exact_ge,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  if (shift0 == 0u || exact_ge) return;
  uint32_t* const hist = s.hist;
  const uint32_t shift1 = (shift0 > 11u) ? (shift0 - 11u) : 0u;
  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);
  for_each_key([&](uint32_t ok) {
    const uint32_t d = ok - lo_key;
    smem_hist_add_pred(hist, (d - (b0 << shift0)) >> shift1, (ok >= lo_key) && ((d >> shift0) == b0));
  });
  bar_sync(bar_id, 128u);
  find_threshold_bin_128<2048u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
  const uint32_t b1 = s.match.bin;
  total_gt += s.match.above;
  total_eq = s.match.eq;
  rem -= s.match.above;
  pivot = lo_key + (b0 << shift0) + (b1 << shift1);
  exact_ge = (total_eq == rem);

  if (shift1 > 0u && !exact_ge && total_eq > stop_eq_thresh) {
    zero_hist_128<1024u>(hist, tid_wg);
    bar_sync(bar_id, 128u);
    const uint32_t p22 = (b0 << 11) | b1;
    for_each_key([&](uint32_t ok) {
      const uint32_t d = ok - lo_key;
      smem_hist_add_pred(hist, d - (p22 << shift1), (ok >= lo_key) && ((d >> shift1) == p22));
    });
    bar_sync(bar_id, 128u);
    find_threshold_bin_128<1024u>(hist, s.warp_sum, rem, s.match, tid_wg, bar_id);
    pivot = lo_key + (p22 << shift1) + s.match.bin;
    total_gt += s.match.above;
    total_eq = s.match.eq;
    rem = top_k - total_gt;
    exact_ge = (total_eq == rem);
  }
}

// In-place online slab compaction + adaptive `(tau_f, max_rel)` raising + cross-warp rebalance.
// Preserves `s.tie_keys[0..127]` (Loop 2 stepper cold params) and `s.tie_buf[0..127]`.
__device__ __noinline__ TauResult compact_slab_128(
    uint2* row_slab,
    uint32_t my_cnt,
    uint32_t top_k,
    float cur_tau_f,
    uint32_t cur_max_rel,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  const uint32_t lane = tid_wg & 31u;
  const uint32_t w = tid_wg >> 5;
  const uint32_t lmask = get_lanemask_lt();
  uint2* const w_cand = row_slab + w * kWarpCandCap;
  uint32_t* const hist = s.hist;

  if (lane == 0u) s.warp_cnt[0][w] = my_cnt;
  zero_hist_128<2048u>(hist, tid_wg);
  bar_sync(bar_id, 128u);

  const uint32_t total_cand = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];
  bar_sync(bar_id, 128u);
  uint32_t new_cnt = my_cnt;
  float new_tau_f = cur_tau_f;
  uint32_t new_max_rel = cur_max_rel;

  if (total_cand > top_k) {
    WarpKeyAccum acc;
    for (uint32_t j = lane; j < my_cnt; j += 32u) {
      acc.add(f32_bits_to_ordered(ld_global_u2(w_cand + j).x));
    }
    const KeyStats ks = reduce_key_stats_128(acc, s, lane, w, bar_id);

    uint32_t new_tau_key = ks.g_min;
    new_max_rel = 0xFFFFFFFFu;
    bool filter_with_rel = false;

    if (ks.g_min == ks.g_max) {
      new_max_rel = find_max_rel_pivot_128(w_cand, my_cnt, true, ks.g_min, top_k, s, tid_wg, bar_id);
      filter_with_rel = true;
    } else if (ks.total_spos < top_k && ks.total_spos + ks.total_zero >= top_k) {
      new_tau_key = 0x80000000u;
      const uint32_t need_z = top_k - ks.total_spos;
      if (need_z < ks.total_zero) {
        new_max_rel = find_max_rel_pivot_128(w_cand, my_cnt, false, 0x80000000u, need_z, s, tid_wg, bar_id);
        filter_with_rel = true;
      }
    } else {
      const bool spos_only = (ks.total_spos >= top_k) && (ks.g_min_spos < ks.g_max);
      const uint32_t lo_key = spos_only ? ks.g_min_spos : ks.g_min;
      const uint32_t bits = 32u - static_cast<uint32_t>(__clz(ks.g_max - lo_key));
      const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

      auto for_each_ok = [&](auto&& fn) {
        for (uint32_t j = lane; j < my_cnt; j += 32u) fn(f32_bits_to_ordered(ld_global_u2(w_cand + j).x));
      };
      for_each_ok([&](uint32_t ok) {
        smem_hist_add_pred(hist, (ok - lo_key) >> shift0, ok >= lo_key);
      });
      bar_sync(bar_id, 128u);
      find_threshold_bin_128<2048u>(hist, s.warp_sum, top_k, s.match, tid_wg, bar_id);

      const uint32_t b0 = s.match.bin;
      uint32_t total_gt = s.match.above;
      uint32_t total_eq = s.match.eq;
      uint32_t rem = top_k - total_gt;
      uint32_t pivot = lo_key + (b0 << shift0);

      if (total_eq > 256u && total_eq != rem) {
        bool exact_ge = false;
        refine_radix_pivot_128(
            for_each_ok, lo_key, shift0, b0, 256u, top_k, total_gt, total_eq, rem, pivot, exact_ge, s, tid_wg, bar_id);
        if (!exact_ge && total_eq > 256u) {
          new_max_rel = find_max_rel_pivot_128(w_cand, my_cnt, false, pivot, rem, s, tid_wg, bar_id);
          filter_with_rel = true;
        }
      }
      new_tau_key = pivot;
    }

    const uint32_t old_tau_key = f32_to_ordered(cur_tau_f);
    if (new_tau_key < old_tau_key) {
      new_tau_key = old_tau_key;
      new_max_rel = cur_max_rel;
      filter_with_rel = (cur_max_rel != 0xFFFFFFFFu);
    } else if (new_tau_key == old_tau_key && new_max_rel > cur_max_rel) {
      new_max_rel = cur_max_rel;
      filter_with_rel = (new_max_rel != 0xFFFFFFFFu);
    }
    new_tau_f = (new_tau_key < 0x00800000u) ? __uint_as_float(0xFF800000u) : ordered_to_f32(new_tau_key);

    // Self-compact each warp's private slice `[0..my_cnt)` in-place (`pos <= j`).
    new_cnt = 0u;
    const uint32_t my_chunks = (my_cnt + 31u) >> 5;
    for (uint32_t c = 0u; c < my_chunks; ++c) {
      const uint32_t j = c * 32u + lane;
      uint2 cv = make_uint2(0u, 0u);
      bool keep = false;
      if (j < my_cnt) {
        cv = ld_global_u2(w_cand + j);
        const uint32_t ok = f32_bits_to_ordered(cv.x);
        keep = filter_with_rel
            ? ((ok > new_tau_key) || (ok == new_tau_key && cv.y <= new_max_rel))
            : (ok >= new_tau_key);
      }
      compact_emit_u2(keep, cv.x, cv.y, new_cnt, w_cand, lmask);
    }

    if (lane == 0u) s.warp_cnt[0][w] = new_cnt;
    bar_sync(bar_id, 128u);
  }

  // Disjoint heavy-to-light cross-warp rebalance (register scalars only to keep 0 stack frame).
  const uint32_t k0 = s.warp_cnt[0][0], k1 = s.warp_cnt[0][1],
                 k2 = s.warp_cnt[0][2], k3 = s.warp_cnt[0][3];
  if (max4(k0, k1, k2, k3) > kRebalanceThresh) {
    const uint32_t target = (k0 + k1 + k2 + k3 + 3u) >> 2;
    const uint32_t ex0 = (k0 > target) ? (k0 - target) : 0u;
    const uint32_t ex1 = (k1 > target) ? (k1 - target) : 0u;
    const uint32_t ex2 = (k2 > target) ? (k2 - target) : 0u;
    const uint32_t ex3 = (k3 > target) ? (k3 - target) : 0u;
    const uint32_t eo1 = ex0, eo2 = eo1 + ex1, eo3 = eo2 + ex2, total_ex = eo3 + ex3;

    const uint32_t df0 = (k0 < target) ? (target - k0) : 0u;
    const uint32_t df1 = (k1 < target) ? (target - k1) : 0u;
    const uint32_t df2 = (k2 < target) ? (target - k2) : 0u;
    const uint32_t df3 = (k3 < target) ? (target - k3) : 0u;
    const uint32_t do1 = df0, do2 = do1 + df1, do3 = do2 + df2;

    for (uint32_t idx = tid_wg; idx < total_ex; idx += 128u) {
      uint32_t ws = 0u, s_off = idx;
      if (idx >= eo3 && ex3 > 0u)      { ws = 3u; s_off = idx - eo3; }
      else if (idx >= eo2 && ex2 > 0u) { ws = 2u; s_off = idx - eo2; }
      else if (idx >= eo1 && ex1 > 0u) { ws = 1u; s_off = idx - eo1; }

      uint32_t wd = 0u, d_base = k0, d_off = idx;
      if (idx >= do3 && df3 > 0u)      { wd = 3u; d_base = k3; d_off = idx - do3; }
      else if (idx >= do2 && df2 > 0u) { wd = 2u; d_base = k2; d_off = idx - do2; }
      else if (idx >= do1 && df1 > 0u) { wd = 1u; d_base = k1; d_off = idx - do1; }

      row_slab[wd * kWarpCandCap + d_base + d_off] = ld_global_u2(row_slab + ws * kWarpCandCap + target + s_off);
    }
    bar_sync(bar_id, 128u);
    const uint32_t my_k = pick4(w, k0, k1, k2, k3);
    const uint32_t my_df = pick4(w, df0, df1, df2, df3);
    const uint32_t my_do = pick4(w, 0u, do1, do2, do3);
    if (my_k > target) {
      new_cnt = target;
    } else if (my_k < target && total_ex > my_do) {
      const uint32_t avail = total_ex - my_do;
      new_cnt = my_k + ((avail < my_df) ? avail : my_df);
    }
  } else {
    bar_sync(bar_id, 128u);
  }
  return TauResult{new_cnt, new_tau_f, new_max_rel};
}

// ---------------------------------------------------------------------------
// 2048-Bin Radix + Bitonic-b0 Exact Candidate Selector
//   kSplitOut = false : writes `top_k` `int32_t` indices into `out_row`.
//   kSplitOut = true  : writes `min(top_k, total_cand)` `uint2(ordered_key, rel_idx)` pairs
//                       into `split_out_row` and sets `*split_cnt_ptr`.
// ---------------------------------------------------------------------------

template <bool kSplitOut>
__device__ __forceinline__ void emit_cand_out(
    bool hit,
    uint32_t ok,
    uint32_t rel,
    bool use_stage,
    uint32_t& out_cnt,
    uint2* split_out_row,
    int32_t* sh_out,
    int32_t* out_row,
    uint32_t lane,
    uint32_t lmask) {
  if constexpr (kSplitOut) {
    emit_u2_128(hit, ok, rel, out_cnt, split_out_row, lane, lmask);
  } else if (use_stage) {
    emit_i32_128(hit, static_cast<int32_t>(rel), out_cnt, sh_out, lane, lmask);
  } else {
    emit_i32_128(hit, static_cast<int32_t>(rel), out_cnt, out_row, lane, lmask);
  }
}

template <bool kSplitOut, uint32_t kRegChunks, typename PredFn, typename KeyFn>
__device__ __forceinline__ void scatter_reg_128(
    const uint32_t (&ri)[kRegChunks],
    uint32_t base_off,
    bool use_stage,
    int32_t* sh_out,
    int32_t* out_row,
    uint2* split_out_row,
    WgSelBase& s,
    uint32_t lane,
    uint32_t w,
    uint32_t lmask,
    uint32_t bar_id,
    PredFn&& pred,
    KeyFn&& key_fn) {
  uint32_t w_hits = 0u;
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    w_hits += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, pred(c))));
  }
  if (lane == 0u) s.warp_sum[w] = w_hits;
  bar_sync(bar_id, 128u);
  uint32_t pos = base_off + warp_prefix_4(s.warp_sum, w);

  auto emit_loop = [&](auto&& write_fn) {
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      const bool hit = pred(c);
      const uint32_t mk = __ballot_sync(0xFFFFFFFFu, hit);
      if (mk != 0u) {
        if (hit) write_fn(pos + static_cast<uint32_t>(__popc(mk & lmask)), c);
        pos += static_cast<uint32_t>(__popc(mk));
      }
    }
  };
  if constexpr (kSplitOut) {
    emit_loop([&](uint32_t dst, uint32_t c) { split_out_row[dst] = make_uint2(key_fn(c), ri[c]); });
  } else if (use_stage) {
    emit_loop([&](uint32_t dst, uint32_t c) { sh_out[dst] = static_cast<int32_t>(ri[c]); });
  } else {
    emit_loop([&](uint32_t dst, uint32_t c) { out_row[dst] = static_cast<int32_t>(ri[c]); });
  }
}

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
  const bool use_regs = (max4(c0, c1, c2, c3) <= kRegChunks * 32u);
  const uint32_t w_flat_off = warp_prefix_4(s.warp_min, w);
  bar_sync(bar_id, 128u);

  if constexpr (kSplitOut) {
    if (tid_wg == 0u) *split_cnt_ptr = (total_cand < top_k) ? total_cand : top_k;
    if (total_cand <= top_k) {
      for (uint32_t j = lane; j < my_cnt; j += 32u) {
        const uint2 cv = ld_global_u2(w_cand + j);
        split_out_row[w_flat_off + j] = make_uint2(f32_bits_to_ordered(cv.x), cv.y);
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

    WarpKeyAccum acc;
#pragma unroll
    for (uint32_t c = 0u; c < kRegChunks; ++c) {
      if (c * 32u + lane < my_cnt) {
        const uint32_t ok = f32_bits_to_ordered(rk[c]);
        rk[c] = ok;
        acc.add(ok);
      }
    }
    const KeyStats ks = reduce_key_stats_128(acc, s, lane, w, bar_id);

    if (ks.g_min < ks.g_max && total_cand > top_k) {
      uint32_t total_gt = 0u;
      uint32_t total_eq = 0u;
      uint32_t pivot = 0x80000000u;
      bool exact_ge = false;

      if (ks.total_spos < top_k && ks.total_spos + ks.total_zero >= top_k) {
        total_gt = ks.total_spos;
        total_eq = ks.total_zero;
        pivot = 0x80000000u;
        exact_ge = (ks.total_spos + ks.total_zero == top_k);
      } else {
        const bool spos_only = (ks.total_spos >= top_k) && (ks.g_min_spos < ks.g_max);
        const uint32_t lo_key = spos_only ? ks.g_min_spos : ks.g_min;
        const uint32_t bits = 32u - static_cast<uint32_t>(__clz(ks.g_max - lo_key));
        const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

        auto for_each_rk = [&](auto&& fn) {
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            if (c * 32u + lane < my_cnt) fn(rk[c]);
          }
        };
        for_each_rk([&](uint32_t ok) {
          smem_hist_add_pred(hist, (ok - lo_key) >> shift0, ok >= lo_key);
        });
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
              emit_kv(in_b0, rk[c], ri[c], s.tie_cnt, s.tie_keys, s.tie_buf, lane, lmask);
            }
            bar_sync(bar_id, 128u);
            bitonic_sort_kv<false>(s.tie_keys, s.tie_buf, s.tie_cnt, rem0, tid_wg, bar_id);
          }

          const bool skip_hi = !take_b0_all && (above0 == 0u);
          const bool stage_fast = (!kSplitOut) && (top_k <= 2048u);
          if (!skip_hi) {
            const uint32_t thresh_key = lo_key + ((take_b0_all ? b0 : (b0 + 1u)) << shift0);
            scatter_reg_128<kSplitOut, kRegChunks>(
                ri, 0u, stage_fast, sh_out, out_row, split_out_row, s, lane, w, lmask, bar_id,
                [&](uint32_t c) { return (c * 32u + lane < my_cnt) && (rk[c] >= thresh_key); },
                [&](uint32_t c) { return rk[c]; });
          }
          if (!take_b0_all && tid_wg < rem0) {
            if constexpr (kSplitOut) split_out_row[above0 + tid_wg] = make_uint2(s.tie_keys[tid_wg], s.tie_buf[tid_wg]);
            else if (stage_fast)     sh_out[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
            else                     out_row[above0 + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
          if constexpr (!kSplitOut) {
            if (stage_fast) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
          }
          return;
        }

        total_gt = above0;
        total_eq = eq0;
        uint32_t rem = rem0;
        pivot = lo_key + (b0 << shift0);
        refine_radix_pivot_128(
            for_each_rk, lo_key, shift0, b0, 0u, top_k, total_gt, total_eq, rem, pivot, exact_ge, s, tid_wg, bar_id);
      }

      const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
      const bool take_all_ge = exact_ge || (need_ties == total_eq);
      const bool use_stage = (!kSplitOut) && (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

      scatter_reg_128<kSplitOut, kRegChunks>(
          ri, 0u, use_stage, sh_out, out_row, split_out_row, s, lane, w, lmask, bar_id,
          [&](uint32_t c) { return (c * 32u + lane < my_cnt) && (take_all_ge ? (rk[c] >= pivot) : (rk[c] > pivot)); },
          [&](uint32_t c) { return rk[c]; });
      bar_sync(bar_id, 128u);

      if (!take_all_ge && need_ties > 0u) {
        if (total_eq <= 128u) {
          if (tid_wg == 0u) s.tie_cnt = 0u;
          bar_sync(bar_id, 128u);
#pragma unroll
          for (uint32_t c = 0u; c < kRegChunks; ++c) {
            emit_val((c * 32u + lane < my_cnt) && (rk[c] == pivot), ri[c], s.tie_cnt, s.tie_buf, lane, lmask);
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
          const uint32_t piv_rel =
              find_max_rel_pivot_reg_128<kRegChunks>(rk, ri, my_cnt, false, pivot, need_ties, s, tid_wg, bar_id);
          scatter_reg_128<kSplitOut, kRegChunks>(
              ri, total_gt, false, sh_out, out_row, split_out_row, s, lane, w, lmask, bar_id,
              [&](uint32_t c) { return (c * 32u + lane < my_cnt) && (rk[c] == pivot) && (ri[c] <= piv_rel); },
              [&](uint32_t) { return pivot; });
          bar_sync(bar_id, 128u);
        }
      }

      if constexpr (!kSplitOut) {
        if (use_stage) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
      }
      return;
    }

    if (total_cand == top_k) {
#pragma unroll
      for (uint32_t c = 0u; c < kRegChunks; ++c) {
        const uint32_t j = c * 32u + lane;
        if (j < my_cnt) {
          if constexpr (kSplitOut) split_out_row[w_flat_off + j] = make_uint2(rk[c], ri[c]);
          else                     out_row[w_flat_off + j] = static_cast<int32_t>(ri[c]);
        }
      }
      bar_sync(bar_id, 128u);
    } else {
      const uint32_t piv_rel =
          find_max_rel_pivot_reg_128<kRegChunks>(rk, ri, my_cnt, true, ks.g_min, top_k, s, tid_wg, bar_id);
      scatter_reg_128<kSplitOut, kRegChunks>(
          ri, 0u, false, sh_out, out_row, split_out_row, s, lane, w, lmask, bar_id,
          [&](uint32_t c) { return (c * 32u + lane < my_cnt) && (ri[c] <= piv_rel); },
          [&](uint32_t) { return ks.g_min; });
      bar_sync(bar_id, 128u);
    }
    return;
  }

  // Streaming path when any warp has `kRegChunks * 32 < my_cnt <= 2048`.
  const uint32_t my_chunks = (my_cnt + 31u) >> 5;
  WarpKeyAccum acc;
  for (uint32_t j = lane; j < my_cnt; j += 32u) {
    const uint2 cv = w_cand[j];
    const uint32_t ok = f32_bits_to_ordered(cv.x);
    w_cand[j] = make_uint2(ok, cv.y);
    acc.add(ok);
  }
  const KeyStats ks = reduce_key_stats_128(acc, s, lane, w, bar_id);

  uint32_t pivot = ks.g_min;
  uint32_t total_gt = 0u;
  uint32_t total_eq = total_cand;
  bool exact_ge = (total_cand == top_k);

  if (ks.g_min < ks.g_max && !exact_ge) {
    if (ks.total_spos < top_k && ks.total_spos + ks.total_zero >= top_k) {
      pivot = 0x80000000u;
      total_gt = ks.total_spos;
      total_eq = ks.total_zero;
      exact_ge = (ks.total_spos + ks.total_zero == top_k);
    } else {
      const bool spos_only = (ks.total_spos >= top_k) && (ks.g_min_spos < ks.g_max);
      const uint32_t lo_key = spos_only ? ks.g_min_spos : ks.g_min;
      const uint32_t bits = 32u - static_cast<uint32_t>(__clz(ks.g_max - lo_key));
      const uint32_t shift0 = (bits > 11u) ? (bits - 11u) : 0u;

      auto for_each_ok = [&](auto&& fn) {
        for (uint32_t j = lane; j < my_cnt; j += 32u) fn(w_cand[j].x);
      };
      for_each_ok([&](uint32_t ok) {
        smem_hist_add_pred(hist, (ok - lo_key) >> shift0, ok >= lo_key);
      });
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
        const bool stage_fast = (!kSplitOut) && (top_k <= 2048u);
        const uint32_t thresh_key = skip_hi ? 0u : (lo_key + ((take_b0_all ? b0 : (b0 + 1u)) << shift0));
        if (tid_wg == 0u) { s.gt_cnt = 0u; s.tie_cnt = 0u; }
        bar_sync(bar_id, 128u);
        for (uint32_t c = 0u; c < my_chunks; ++c) {
          const uint32_t j = c * 32u + lane;
          const bool valid = (j < my_cnt);
          const uint2 cv = valid ? w_cand[j] : make_uint2(0u, 0u);
          if (!skip_hi) {
            emit_cand_out<kSplitOut>(
                valid && (cv.x >= thresh_key), cv.x, cv.y, stage_fast, s.gt_cnt,
                split_out_row, sh_out, out_row, lane, lmask);
          }
          if (!take_b0_all) {
            const bool in_b0 = valid && (cv.x >= lo_key) && (((cv.x - lo_key) >> shift0) == b0);
            emit_kv(in_b0, cv.x, cv.y, s.tie_cnt, s.tie_keys, s.tie_buf, lane, lmask);
          }
        }
        bar_sync(bar_id, 128u);
        if (!take_b0_all) {
          bitonic_sort_kv<false>(s.tie_keys, s.tie_buf, s.tie_cnt, rem, tid_wg, bar_id);
          if (tid_wg < rem) {
            if constexpr (kSplitOut) split_out_row[total_gt + tid_wg] = make_uint2(s.tie_keys[tid_wg], s.tie_buf[tid_wg]);
            else if (stage_fast)     sh_out[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
            else                     out_row[total_gt + tid_wg] = static_cast<int32_t>(s.tie_buf[tid_wg]);
          }
          bar_sync(bar_id, 128u);
        }
        if constexpr (!kSplitOut) {
          if (stage_fast) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
        }
        return;
      }

      refine_radix_pivot_128(
          for_each_ok, lo_key, shift0, b0, 0u, top_k, total_gt, total_eq, rem, pivot, exact_ge, s, tid_wg, bar_id);
    }
  }

  const uint32_t need_ties = exact_ge ? 0u : (top_k - total_gt);
  const bool take_all_ge = exact_ge || (need_ties == total_eq);
  const bool use_stage = (!kSplitOut) && (top_k <= 2048u) && (take_all_ge || total_eq <= 128u);

  if (tid_wg == 0u) s.gt_cnt = 0u;
  bar_sync(bar_id, 128u);
  for (uint32_t c = 0u; c < my_chunks; ++c) {
    const uint32_t j = c * 32u + lane;
    const bool valid = (j < my_cnt);
    const uint2 cv = valid ? w_cand[j] : make_uint2(0u, 0u);
    const bool hit = valid && (take_all_ge ? (cv.x >= pivot) : (cv.x > pivot));
    emit_cand_out<kSplitOut>(hit, cv.x, cv.y, use_stage, s.gt_cnt, split_out_row, sh_out, out_row, lane, lmask);
  }
  bar_sync(bar_id, 128u);

  if (!take_all_ge && need_ties > 0u) {
    if (total_eq <= 128u) {
      if (tid_wg == 0u) s.tie_cnt = 0u;
      bar_sync(bar_id, 128u);
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        const bool valid = (j < my_cnt);
        const uint2 cv = valid ? w_cand[j] : make_uint2(0u, 0u);
        emit_val(valid && (cv.x == pivot), cv.y, s.tie_cnt, s.tie_buf, lane, lmask);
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
      const uint32_t piv_rel =
          find_max_rel_pivot_128<true>(w_cand, my_cnt, ks.g_min == ks.g_max, pivot, need_ties, s, tid_wg, bar_id);
      if (tid_wg == 0u) s.gt_cnt = total_gt;
      bar_sync(bar_id, 128u);
      for (uint32_t c = 0u; c < my_chunks; ++c) {
        const uint32_t j = c * 32u + lane;
        const bool valid = (j < my_cnt);
        const uint2 cv = valid ? w_cand[j] : make_uint2(0u, 0u);
        emit_cand_out<kSplitOut>(
            valid && (cv.x == pivot) && (cv.y <= piv_rel), pivot, cv.y, false,
            s.gt_cnt, split_out_row, sh_out, out_row, lane, lmask);
      }
      bar_sync(bar_id, 128u);
    }
  }

  if constexpr (!kSplitOut) {
    if (use_stage) writeout_stage_128(sh_out, out_row, top_k, tid_wg, bar_id);
  }
}

// Cold-path exact 4-pass streaming recovery (reads block bounds from `sm.sel[wg].meta`).
// Supports both `kv_splits == 1` (`out`) and `kv_splits > 1` (`split_out` / `split_cnt`).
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
    smem_hist_add_pred(hist, f32_to_ordered(sc) >> 21, (k_idx - my_lo) < my_len);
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
    const uint32_t uk = f32_to_ordered(sc);
    smem_hist_add_pred(hist, (uk >> 10) & 0x7FFu, ((k_idx - my_lo) < my_len) && ((uk >> 21) == b0));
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
    const uint32_t uk = f32_to_ordered(sc);
    smem_hist_add_pred(hist, uk & 0x3FFu, ((k_idx - my_lo) < my_len) && ((uk >> 10) == p22));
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

    const uint32_t gtot = s.warp_cnt[0][0] + s.warp_cnt[0][1] + s.warp_cnt[0][2] + s.warp_cnt[0][3];
    if (gtot > 0u) {
      if (is_gt) {
        const uint32_t dst_i = gbase + warp_prefix_4(s.warp_cnt[0], w) + static_cast<uint32_t>(__popc(m_gt & lmask));
        if (is_split) split_out_row[dst_i] = make_uint2(uk, rel);
        else          out_row[dst_i] = static_cast<int32_t>(rel);
      }
      if (tid_wg == 0u) s.exact_gt_off = gbase + gtot;
    }

    const uint32_t etot = s.warp_cnt[1][0] + s.warp_cnt[1][1] + s.warp_cnt[1][2] + s.warp_cnt[1][3];
    if (etot > 0u) {
      if (is_eq && ebase < need_ties) {
        const uint32_t rank = ebase + warp_prefix_4(s.warp_cnt[1], w) + static_cast<uint32_t>(__popc(m_eq & lmask));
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
      uint32_t us, ue;
      clamp_row_range(__ldg(p.cu_ks + row), __ldg(p.cu_ke + row), n_i32, us, ue);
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

template <bool kScaleF32>
__device__ __forceinline__ float load_tmem_score_x32(
    UnifiedSmem& sm,
    Ring<2u>& acc_ring,
    uint32_t tmem_row,
    uint32_t k_idx,
    uint32_t N,
    const float* k_scales_f32,
    const float (&hw)[kNumHeads],
    uint32_t lane_id) {
  const uint32_t as = acc_ring.stage;
  mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
  __syncwarp();
  TCGen05::fence_after_thread_sync();
  float s_vals[kNumHeads];
  TCGen05::ld_32x32b_x32(tmem_row + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
  [[maybe_unused]] float ksf = 1.0f;
  if constexpr (kScaleF32) ksf = (k_idx < N) ? __ldg(k_scales_f32 + k_idx) : 0.0f;
  TCGen05::wait_ld();
  TCGen05::fence_before_thread_sync();
  __syncwarp();
  if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
  acc_ring.advance();
  float val = reduce_heads_32_reg(s_vals, hw);
  if constexpr (kScaleF32) val *= ksf;
  return val;
}

template <bool kScaleF32>
__device__ __forceinline__ void load_tmem_score_x64(
    UnifiedSmem& sm,
    Ring<2u>& acc_ring,
    uint32_t tmem_2,
    uint32_t k_idx,
    uint32_t N,
    const float* k_scales_f32,
    const float (&hw)[2][kNumHeads],
    uint32_t lane_id,
    float& val0,
    float& val1) {
  const uint32_t as = acc_ring.stage;
  mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
  __syncwarp();
  TCGen05::fence_after_thread_sync();
  float s_vals[2][kNumHeads];
  TCGen05::ld_32x32b_x64(tmem_2 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));
  [[maybe_unused]] float ksf = 1.0f;
  if constexpr (kScaleF32) ksf = (k_idx < N) ? __ldg(k_scales_f32 + k_idx) : 0.0f;
  TCGen05::wait_ld();
  TCGen05::fence_before_thread_sync();
  __syncwarp();
  if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
  acc_ring.advance();
  val0 = reduce_heads_32_reg(s_vals[0], hw[0]);
  val1 = reduce_heads_32_reg(s_vals[1], hw[1]);
  if constexpr (kScaleF32) { val0 *= ksf; val1 *= ksf; }
}

template <bool kShortSample>
__device__ __forceinline__ TauResult compute_tau_dispatch(
    uint2* w_cand, uint32_t row_flags, uint32_t top_k, uint32_t vmask, WgSelBase& s, uint32_t tid_wg, uint32_t bar_id) {
  if constexpr (kShortSample) {
    return compute_tau_from_smem_128(w_cand, row_flags, top_k, vmask, s, tid_wg, bar_id);
  } else {
    return compute_tau_and_compact_128(w_cand, row_flags & 1u, top_k, s, tid_wg, bar_id);
  }
}

__device__ __forceinline__ void run_compact_row(
    uint2* g_pin,
    uint32_t warp_in_wg,
    uint32_t m_ks,
    uint32_t top_k,
    uint32_t& cnt,
    float& tau_f,
    uint32_t& max_k,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  uint2* const rs = g_pin - warp_in_wg * kWarpCandCap;
  const uint32_t cur_mr = (max_k == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (max_k - m_ks);
  const TauResult cr = compact_slab_128(rs, cnt, top_k, tau_f, cur_mr, s, tid_wg, bar_id);
  cnt = __shfl_sync(0xFFFFFFFFu, cr.new_cnt, 0);
  tau_f = __shfl_sync(0xFFFFFFFFu, cr.tau_f, 0);
  const uint32_t new_mr = __shfl_sync(0xFFFFFFFFu, cr.max_rel, 0);
  max_k = (new_mr == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (m_ks + new_mr);
}

__device__ __forceinline__ void dispatch_select_row(
    const FusedMqaParams& p,
    uint2* w_cand,
    uint32_t my_cnt,
    uint32_t row_global,
    uint32_t split_id,
    WgSelBase& s,
    uint32_t tid_wg,
    uint32_t bar_id) {
  if (p.kv_splits > 1u) {
    const uint64_t sslot = uint64_t(row_global) * p.kv_splits + split_id;
    select_cand_128<true>(
        w_cand, my_cnt, p.top_k, nullptr, p.split_out + sslot * p.top_k, p.split_cnt + sslot, s, tid_wg, bar_id);
  } else {
    select_cand_128<false>(
        w_cand, my_cnt, p.top_k, p.out + uint64_t(row_global) * p.top_k, nullptr, nullptr, s, tid_wg, bar_id);
  }
}

__device__ __forceinline__ bool row_slab_ok(const uint32_t* wcnt, uint32_t rlen, uint32_t top_k) {
  if (rlen == 0u) return true;
  const uint32_t c0 = wcnt[0], c1 = wcnt[1], c2 = wcnt[2], c3 = wcnt[3];
  const uint32_t need = (rlen < top_k) ? rlen : top_k;
  return max4(c0, c1, c2, c3) <= kWarpCandCap && (c0 + c1 + c2 + c3) >= need;
}

__device__ __forceinline__ void fill_short_row_128(int32_t* out_row, uint32_t flen, uint32_t top_k, uint32_t tid_wg) {
  for (uint32_t j = tid_wg; j < top_k; j += 128u) out_row[j] = (j < flen) ? static_cast<int32_t>(j) : -1;
}

__device__ __forceinline__ uint32_t count_exact_passes(uint32_t b_rows, uint32_t ex_mask) {
  if (b_rows <= 3u) return 4u;
  return (((ex_mask & 0x15u) != 0u) ? 4u : 0u) + (((ex_mask & 0x2Au) != 0u) ? 4u : 0u);
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Stage 0: 1-CTA LPT Dynamic Work-Queue Builder (`M > sm_count * kMaxQBlk`, `S == 1`)
//   Finds active row span `[first_act, last_act]`, forms balanced 6-row + shorter-end tail blocks,
//   filters out all-inactive holes, and 512-bin counting-sorts descending by `num_k_tiles * (6 + b_rows)`.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(512u, 1) build_work_queue_kernel(
    const int32_t* __restrict__ cu_ks,
    const int32_t* __restrict__ cu_ke,
    uint32_t* __restrict__ work_meta,
    uint32_t* __restrict__ work_desc,
    uint32_t* __restrict__ tmp_desc,
    uint32_t* __restrict__ tmp_cost,
    uint32_t M,
    uint32_t N,
    uint32_t top_k,
    uint32_t sm_count) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  pdl_wait();

  __shared__ uint32_t sm_hist[512u];
  __shared__ uint32_t sm_warp[16u];
  __shared__ uint64_t sm_head_w[16u];
  __shared__ uint64_t sm_tail_w[16u];
  __shared__ uint32_t sm_first_act;
  __shared__ uint32_t sm_last_act;
  __shared__ uint32_t sm_q_act;
  __shared__ uint32_t sm_c_min;
  __shared__ uint32_t sm_c_max;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t w = tid >> 5;
  const int32_t n_i32 = static_cast<int32_t>(N);

  if (tid == 0u) {
    sm_first_act = M;
    sm_last_act = 0u;
    sm_q_act = 0u;
    sm_c_min = 0xFFFFFFFFu;
    sm_c_max = 0u;
  }
  __syncthreads();

  // Pass 0: Find active row span `[first_act, last_act]`.
  uint32_t my_first = M;
  uint32_t my_last = 0u;
  for (uint32_t row = tid; row < M; row += 512u) {
    uint32_t us, ue;
    clamp_row_range(__ldg(cu_ks + row), __ldg(cu_ke + row), n_i32, us, ue);
    if (ue - us > top_k) {
      if (row < my_first) my_first = row;
      if (row > my_last) my_last = row;
    }
  }
  const uint32_t wf = warp_reduce_min(my_first);
  const uint32_t wl = warp_reduce_max(my_last);
  if (lane == 0u) {
    if (wf < M) atomicMin(&sm_first_act, wf);
    if (wf < M) atomicMax(&sm_last_act, wl);
  }
  __syncthreads();

  const uint32_t first_act = sm_first_act;
  const uint32_t last_act = sm_last_act;
  if (first_act >= M) {
    if (tid == 0u) {
      work_meta[0] = 0u;
      work_meta[1] = 0u;
    }
    pdl_launch_dependents();
    return;
  }

  const uint32_t M_span = last_act - first_act + 1u;
  const uint32_t w_full = M_span / (sm_count * kMaxQBlk);
  const uint32_t m_full = w_full * sm_count * kMaxQBlk;
  const uint32_t R = M_span - m_full;
  const uint32_t g_tail = (R < sm_count) ? R : sm_count;
  const uint32_t q_tail = (g_tail > 0u) ? (R / g_tail) : 0u;
  const uint32_t rem_tail = (g_tail > 0u) ? (R - q_tail * g_tail) : 0u;
  const uint32_t total_cand = w_full * sm_count + g_tail;

  // Place finer tail blocks (`q_tail` / `q_tail+1`) on the shorter end so long rows keep full 6-row K reuse.
  bool tail_at_start = false;
  if (w_full > 0u && R > 0u) {
    uint64_t h_sum = 0ull;
    uint64_t t_sum = 0ull;
    for (uint32_t i = tid; i < R; i += 512u) {
      uint32_t us, ue;
      clamp_row_range(__ldg(cu_ks + first_act + i), __ldg(cu_ke + first_act + i), n_i32, us, ue);
      h_sum += (ue - us > top_k) ? uint64_t(ue - us) : 0ull;
      clamp_row_range(__ldg(cu_ks + first_act + m_full + i), __ldg(cu_ke + first_act + m_full + i), n_i32, us, ue);
      t_sum += (ue - us > top_k) ? uint64_t(ue - us) : 0ull;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
      h_sum += __shfl_xor_sync(0xFFFFFFFFu, h_sum, static_cast<int>(off));
      t_sum += __shfl_xor_sync(0xFFFFFFFFu, t_sum, static_cast<int>(off));
    }
    if (lane == 0u) {
      sm_head_w[w] = h_sum;
      sm_tail_w[w] = t_sum;
    }
    __syncthreads();
    uint64_t tot_h = (lane < 16u) ? sm_head_w[lane] : 0ull;
    uint64_t tot_t = (lane < 16u) ? sm_tail_w[lane] : 0ull;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
      tot_h += __shfl_xor_sync(0xFFFFFFFFu, tot_h, static_cast<int>(off));
      tot_t += __shfl_xor_sync(0xFFFFFFFFu, tot_t, static_cast<int>(off));
    }
    tail_at_start = (tot_h < tot_t);
  }

  // Pass 1: Emit active `(m0, b_rows)` descriptors + estimated work cost.
  const uint32_t full_blks = w_full * sm_count;
  uint32_t my_cmin = 0xFFFFFFFFu;
  uint32_t my_cmax = 0u;
  for (uint32_t bi = tid; bi < total_cand; bi += 512u) {
    uint32_t m0 = 0u;
    uint32_t b_rows = 0u;
    if (tail_at_start) {
      if (bi < g_tail) {
        b_rows = (bi < rem_tail) ? (q_tail + 1u) : q_tail;
        m0 = first_act + ((bi < rem_tail) ? (bi * (q_tail + 1u))
                                          : (rem_tail * (q_tail + 1u) + (bi - rem_tail) * q_tail));
      } else {
        b_rows = kMaxQBlk;
        m0 = first_act + R + (bi - g_tail) * kMaxQBlk;
      }
    } else {
      if (bi < full_blks) {
        b_rows = kMaxQBlk;
        m0 = first_act + bi * kMaxQBlk;
      } else {
        const uint32_t tb = bi - full_blks;
        b_rows = (tb < rem_tail) ? (q_tail + 1u) : q_tail;
        m0 = first_act + m_full + ((tb < rem_tail) ? (tb * (q_tail + 1u))
                                                   : (rem_tail * (q_tail + 1u) + (tb - rem_tail) * q_tail));
      }
    }

    uint32_t b_ks = N;
    uint32_t b_ke = 0u;
    bool has_act = false;
#pragma unroll
    for (uint32_t r = 0u; r < kMaxQBlk; ++r) {
      if (r < b_rows) {
        uint32_t us, ue;
        clamp_row_range(__ldg(cu_ks + m0 + r), __ldg(cu_ke + m0 + r), n_i32, us, ue);
        if (ue - us > top_k) {
          has_act = true;
          if (us < b_ks) b_ks = us;
          if (ue > b_ke) b_ke = ue;
        }
      }
    }
    if (has_act && b_ke > b_ks) {
      const uint32_t nkt = (b_ke - b_ks + kKTile - 1u) / kKTile;
      const uint32_t cost = nkt * (6u + b_rows);
      const uint32_t dst = atomicAdd(&sm_q_act, 1u);
      tmp_desc[dst] = (m0 << 3) | b_rows;
      tmp_cost[dst] = cost;
      if (cost < my_cmin) my_cmin = cost;
      if (cost > my_cmax) my_cmax = cost;
    }
  }
  const uint32_t wcmin = warp_reduce_min(my_cmin);
  const uint32_t wcmax = warp_reduce_max(my_cmax);
  if (lane == 0u) {
    if (wcmin < 0xFFFFFFFFu) atomicMin(&sm_c_min, wcmin);
    if (wcmax > 0u) atomicMax(&sm_c_max, wcmax);
  }
  sm_hist[tid] = 0u;
  __syncthreads();

  const uint32_t q_act = sm_q_act;
  const uint32_t c_min = sm_c_min;
  const uint32_t c_max = sm_c_max;
  if (q_act == 0u) {
    if (tid == 0u) {
      work_meta[0] = 0u;
      work_meta[1] = 0u;
    }
    pdl_launch_dependents();
    return;
  }

  // Pass 2 & 3: 512-bin descending LPT counting sort into `work_desc[0..q_act-1]`.
  if (c_min >= c_max) {
    for (uint32_t i = tid; i < q_act; i += 512u) {
      work_desc[i] = tmp_desc[i];
    }
  } else {
    const uint32_t span = c_max - c_min;
    const uint32_t bits = 32u - static_cast<uint32_t>(__clz(span));
    const uint32_t shift = (bits > 9u) ? (bits - 9u) : 0u;
    for (uint32_t i = tid; i < q_act; i += 512u) {
      const uint32_t bin = 511u - ((tmp_cost[i] - c_min) >> shift);
      atomicAdd(&sm_hist[bin], 1u);
    }
    __syncthreads();

    const uint32_t hv = sm_hist[tid];
    const uint32_t w_incl = warp_inclusive_sum(lane, hv);
    if (lane == 31u) sm_warp[w] = w_incl;
    __syncthreads();

    uint32_t ws = (lane < 16u) ? sm_warp[lane] : 0u;
#pragma unroll
    for (uint32_t d = 1u; d < 16u; d <<= 1u) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, d);
      if (lane >= d) ws += up;
    }
    const uint32_t w_off = (w > 0u) ? __shfl_sync(0xFFFFFFFFu, ws, static_cast<int>(w - 1u)) : 0u;
    sm_hist[tid] = w_off + w_incl - hv;
    __syncthreads();

    for (uint32_t i = tid; i < q_act; i += 512u) {
      const uint32_t desc = tmp_desc[i];
      const uint32_t bin = 511u - ((tmp_cost[i] - c_min) >> shift);
      const uint32_t pos = atomicAdd(&sm_hist[bin], 1u);
      work_desc[pos] = desc;
    }
  }

  __syncthreads();
  if (tid == 0u) {
    work_meta[0] = 0u;
    work_meta[1] = q_act;
  }
  pdl_launch_dependents();
#else
  (void)cu_ks; (void)cu_ke; (void)work_meta; (void)work_desc;
  (void)tmp_desc; (void)tmp_cost; (void)M; (void)N; (void)top_k; (void)sm_count;
  __trap();
#endif
}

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

  if (warp_id == kEpiWarps + 1u && lane_id == 0u) {
#pragma unroll
    for (uint32_t q = 0u; q < kQStages; ++q) {
      mbar_init(&sm.q_full[q], 2u);
      mbar_init(&sm.q_empty[q], kNumEpiWgs + 2u);  // 3 Epi WGs + K producer + MMA issuer
      mbar_init(&sm.q_done[q], kNumEpiWgs + 1u);   // 3 Epi WGs + MMA commit
      mbar_init(&sm.item_ready[q], 1u);            // Warp 12 -> Warp 13 stolen work descriptor ready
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
  if (warp_id == kEpiWarps + 2u) {
    TCGen05::alloc(&sm.tmem_base, kTmemCols);
    TCGen05::relinquish_alloc_permit();
    TCGen05::fence_before_thread_sync();
  }
  __syncthreads();
  TCGen05::fence_after_thread_sync();
  const uint32_t tmem_base = __shfl_sync(0xFFFFFFFFu, sm.tmem_base, 0);
  const bool use_dyn = (p.work_meta != nullptr);

  if (use_dyn) {
    // Dynamic queue holds only active blocks (`len > top_k`): fill all short rows in parallel across all CTAs.
    const uint32_t g_warp = blockIdx.x * 16u + warp_id;
    const uint32_t g_warps = gridDim.x * 16u;
    const int32_t n_i32 = static_cast<int32_t>(p.N);
    for (uint32_t row = g_warp; row < p.M; row += g_warps) {
      uint32_t us, ue;
      clamp_row_range(__ldg(p.cu_ks + row), __ldg(p.cu_ke + row), n_i32, us, ue);
      const uint32_t flen = ue - us;
      if (flen <= p.top_k) {
        int32_t* const out_row = p.out + uint64_t(row) * p.top_k;
        for (uint32_t j = lane_id; j < p.top_k; j += 32u) {
          out_row[j] = (j < flen) ? static_cast<int32_t>(j) : -1;
        }
      }
    }
    __syncthreads();
  }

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
      const uint32_t rpack0 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[15], 0);
      const uint32_t qs = __shfl_sync(0xFFFFFFFFu, (rpack0 >> 2) & 1u, 0);
      const uint32_t q_phase = __shfl_sync(0xFFFFFFFFu, (rpack0 >> 3) & 1u, 0);
      uint32_t m0 = 0u, b_rows = 0u, split_id = 0u;
      if (use_dyn) {
        mbar_wait_parity(&sm.q_full[qs], q_phase);
        const uint32_t desc = __shfl_sync(0xFFFFFFFFu, sm.q_item[qs], 0);
        if (desc == kWorkDone) break;
        m0 = desc >> 3;
        b_rows = desc & 7u;
      } else {
        uint32_t wave = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[14], 0);
        if (!next_work_item(p, wave, m0, b_rows, split_id)) break;
      }

      const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
      const bool single_mode = (b_rows <= 3u);
      const uint32_t r0_loc = single_mode ? wg : (wg * 2u);
      const uint32_t r1_loc = r0_loc + 1u;
      const bool has_r0 = (r0_loc < b_rows);
      const bool has_r1 = (!single_mode) && (r1_loc < b_rows);

      uint32_t ks0 = 0u, flen0 = 0u, rlo0 = 0u, rlen0 = 0u;
      uint32_t ks1 = 0u, flen1 = 0u, rlo1 = 0u, rlen1 = 0u;
      if (single_mode) {
        ks0   = pick3(wg, br.ks[0],       br.ks[1],       br.ks[2]);
        flen0 = pick3(wg, br.full_len[0], br.full_len[1], br.full_len[2]);
        rlo0  = pick3(wg, br.r_lo[0],     br.r_lo[1],     br.r_lo[2]);
        rlen0 = pick3(wg, br.r_len[0],    br.r_len[1],    br.r_len[2]);
      } else {
        ks0   = pick3(wg, br.ks[0],       br.ks[2],       br.ks[4]);
        flen0 = pick3(wg, br.full_len[0], br.full_len[2], br.full_len[4]);
        rlo0  = pick3(wg, br.r_lo[0],     br.r_lo[2],     br.r_lo[4]);
        rlen0 = pick3(wg, br.r_len[0],    br.r_len[2],    br.r_len[4]);
        ks1   = pick3(wg, br.ks[1],       br.ks[3],       br.ks[5]);
        flen1 = pick3(wg, br.full_len[1], br.full_len[3], br.full_len[5]);
        rlo1  = pick3(wg, br.r_lo[1],     br.r_lo[3],     br.r_lo[5]);
        rlen1 = pick3(wg, br.r_len[1],    br.r_len[3],    br.r_len[5]);
      }
      ks0   = __shfl_sync(0xFFFFFFFFu, ks0, 0);
      rlo0  = __shfl_sync(0xFFFFFFFFu, rlo0, 0);
      rlen0 = __shfl_sync(0xFFFFFFFFu, rlen0, 0);
      ks1   = __shfl_sync(0xFFFFFFFFu, ks1, 0);
      rlo1  = __shfl_sync(0xFFFFFFFFu, rlo1, 0);
      rlen1 = __shfl_sync(0xFFFFFFFFu, rlen1, 0);

      if (!use_dyn) {
        // Handle short full-rows (`full_len <= top_k`) on split 0, and zero empty splits (`rlen == 0`).
        if (split_id == 0u) {
          if (has_r0 && flen0 <= p.top_k) fill_short_row_128(p.out + uint64_t(m0 + r0_loc) * p.top_k, flen0, p.top_k, tid_wg);
          if (has_r1 && flen1 <= p.top_k) fill_short_row_128(p.out + uint64_t(m0 + r1_loc) * p.top_k, flen1, p.top_k, tid_wg);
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
        mbar_wait_parity(&sm.q_full[qs], q_phase);
      }

      Ring<2u> acc_ring{__shfl_sync(0xFFFFFFFFu, rpack0 & 1u, 0),
                        __shfl_sync(0xFFFFFFFFu, (rpack0 >> 1) & 1u, 0)};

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
        sm.sel[wg].meta[8] = br.active_mask;
        sm.sel[wg].meta[9] = 0u;
        sm.sel[wg].meta[10] = rlo0;
        sm.sel[wg].meta[11] = rlo1;
        sm.sel[wg].meta[12] = qs;
        sm.sel[wg].meta[13] = split_id;
      }
      bar_sync(bar_id, 128u);

      const uint32_t S_tiles = (T < kSampTiles) ? T : kSampTiles;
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
          float hw[kNumHeads];
          load_hw_one(sm.weights[qs][r_loc], hw);
          uint2* g1_pin = w_c1;
          asm volatile("" : "+l"(g1_pin));
          for (uint32_t u = 0u; u < S_tiles; ++u) {
            const uint32_t k_idx = br.block_ks + samp_tile_idx<kShortSample>(u, T) * kKTile + tid_wg;
            const float val = load_tmem_score_x32<kScaleF32>(
                sm, acc_ring, tmem_1, k_idx, p.N, p.k_scales_f32, hw, lane_id);
            const bool valid = (k_idx - my_lo) < my_len;
            if constexpr (kShortSample) {
              if (valid) {
                sm.sel[wg].hist[u * kKTile + tid_wg] = __float_as_uint(val);
                vmask |= (1u << u);
              }
            } else {
              g1_pin[u * 32u + lane_id] =
                  valid ? make_uint2(__float_as_uint(val), k_idx - my_ks) : make_uint2(0u, 0xFFFFFFFFu);
            }
          }
        }

        // Save acc_ring before `__noinline__` tau call to keep caller stack-free.
        if (tid_wg == 0u) {
          sm.sel[wg].meta[15] = (sm.sel[wg].meta[15] & ~3u) | acc_ring.stage | (acc_ring.phase << 1);
        }
        bar_sync(bar_id, 128u);

        const uint32_t m_T1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[7], 0);
        const bool u_r1 = (__shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[4], 0) == 0u);
        const uint32_t m_ks = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[3] : sm.sel[wg].meta[2], 0);
        const uint32_t m_len = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[5] : sm.sel[wg].meta[4], 0);
        const TauResult tr = compute_tau_dispatch<kShortSample>(
            w_c1, u_r1 ? 1u : 0u, p.top_k, vmask, sm.sel[wg], tid_wg, bar_id);
        cnt = tr.new_cnt;
        float tau_f = tr.tau_f;
        uint32_t init_mr = tr.max_rel;

        const uint32_t rp1 = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[15], 0);
        acc_ring.stage = __shfl_sync(0xFFFFFFFFu, rp1 & 1u, 0);
        acc_ring.phase = __shfl_sync(0xFFFFFFFFu, (rp1 >> 1) & 1u, 0);

        if (m_T1 > kSampTiles) {
          const uint32_t m_brows = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[1], 0);
          const uint32_t r_l = ((m_brows <= 3u) ? wg : (wg * 2u)) + (u_r1 ? 1u : 0u);
          const uint32_t m_lo = __shfl_sync(0xFFFFFFFFu, u_r1 ? sm.sel[wg].meta[11] : sm.sel[wg].meta[10], 0);
          const uint32_t tmem_1 = tmem_base + r_l * kNumHeads + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();

          uint2* g1_pin = w_c1;
          asm volatile("" : "+l"(g1_pin));
          StratifiedStepper<kShortSample> init_st(sm.sel[wg].meta[6], m_T1);
          cnt = __shfl_sync(0xFFFFFFFFu, cnt, 0);
          tau_f = __shfl_sync(0xFFFFFFFFu, tau_f, 0);
          init_mr = __shfl_sync(0xFFFFFFFFu, init_mr, 0);
          if (tid_wg == 0u) init_st.store_cold(sm.sel[wg].tie_keys);
          if (lane_id == 0u) sm.sel[wg].warp_aux[0][warp_in_wg] = cnt;
          bar_sync(bar_id, 128u);

          EpiStepper stepper{init_st.k_cur, init_st.next_skip_k};
          const uint32_t rem_tiles = __shfl_sync(0xFFFFFFFFu, m_T1 - kSampTiles, 0);
          const uint32_t mc_init = max4_uniform(sm.sel[wg].warp_aux[0]);
          const uint32_t init_stride =
              (mc_init + 64u <= kWarpCandCap) ? ((kWarpCandCap - 32u - mc_init) >> 5) : 1u;
          uint32_t max_k = (init_mr == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (m_ks + init_mr);

          // Software-pipelined 1-row Loop 2 with 2-UR EpiStepper + dynamic slack chunking.
          uint32_t r = 0u;
          uint32_t c_end = (p.top_k <= kCompactMaxTopK && init_stride < rem_tiles) ? init_stride : rem_tiles;
          uint32_t prev_k = 0u;
          float prev_v = 0.0f;
          while (r < rem_tiles) {
            bool need_c = false;
            {
              const uint32_t m_qs = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[12], 0);
              float hw[kNumHeads];
              load_hw_one(sm.weights[m_qs][r_l], hw);
              if (r == 0u) {
                prev_k = stepper.k_cur + tid_wg;
                stepper.advance(sm.sel[wg].tie_keys);
                prev_v = load_tmem_score_x32<kScaleF32>(
                    sm, acc_ring, tmem_1, prev_k, p.N, p.k_scales_f32, hw, lane_id);
                r = 1u;
              }
              for (; r < rem_tiles;) {
                const uint32_t chunk_n = (c_end > r) ? (c_end - r) : 0u;
                r = c_end;
                for (uint32_t ci = 0u; ci < chunk_n; ++ci) {
                  const uint32_t as = acc_ring.stage;
                  mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
                  __syncwarp();
                  TCGen05::fence_after_thread_sync();
                  float s_vals[kNumHeads];
                  TCGen05::ld_32x32b_x32(tmem_1 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));

                  const uint32_t cur_k = stepper.k_cur + tid_wg;
                  [[maybe_unused]] float ksf = 1.0f;
                  if constexpr (kScaleF32) ksf = (cur_k < p.N) ? __ldg(p.k_scales_f32 + cur_k) : 0.0f;
                  append_cand_uniform(
                      pass_tau_k((prev_k - m_lo) < m_len, prev_v, prev_k, tau_f, max_k),
                      prev_v, prev_k - m_ks, cnt, g1_pin, lmask);

                  TCGen05::wait_ld();
                  TCGen05::fence_before_thread_sync();
                  __syncwarp();
                  if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
                  acc_ring.advance();

                  prev_v = reduce_heads_32_reg(s_vals, hw);
                  if constexpr (kScaleF32) prev_v *= ksf;
                  prev_k = cur_k;
                  stepper.advance(sm.sel[wg].tie_keys);
                }
                if (r < rem_tiles) {
                  if (lane_id == 0u) sm.sel[wg].warp_aux[0][warp_in_wg] = cnt;
                  bar_sync(bar_id, 128u);
                  const uint32_t mc = max4_uniform(sm.sel[wg].warp_aux[0]);
                  need_c = (mc >= kCompactTrigger);
                  const uint32_t mc_post = need_c ? kRebalanceThresh : mc;
                  const uint32_t stride =
                      (mc_post + 64u <= kWarpCandCap) ? ((kWarpCandCap - 32u - mc_post) >> 5) : 1u;
                  c_end = (r + stride < rem_tiles) ? (r + stride) : rem_tiles;
                  if (need_c) break;
                }
              }
            }
            if (need_c) {
              run_compact_row(g1_pin, warp_in_wg, m_ks, p.top_k, cnt, tau_f, max_k, sm.sel[wg], tid_wg, bar_id);
            }
          }
          append_cand_uniform(
              pass_tau_k((prev_k - m_lo) < m_len, prev_v, prev_k, tau_f, max_k),
              prev_v, prev_k - m_ks, cnt, g1_pin, lmask);
        }
        if (u_r1) cnt1 = cnt;
        else      cnt0 = cnt;
      } else {
        // Dual active rows in this WG (`x64` TMEM load overlapped with `append_cand_uniform`).
        uint32_t vmask0 = 0u, vmask1 = 0u;
        {
          uint2* g0_pin =
              p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + wg * 2u) * kRowCandCap + warp_in_wg * kWarpCandCap;
          uint2* g1_pin = g0_pin + kRowCandCap;
          asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
          const uint32_t tmem_2 = tmem_base + wg * 64u + ((warp_in_wg * 32u) << 16);
          float hw[2][kNumHeads];
          load_hw_pair(sm.weights[qs][wg * 2u], sm.weights[qs][wg * 2u + 1u], hw);
          for (uint32_t u = 0u; u < S_tiles; ++u) {
            const uint32_t k_idx = br.block_ks + samp_tile_idx<kShortSample>(u, T) * kKTile + tid_wg;
            float val0, val1;
            load_tmem_score_x64<kScaleF32>(
                sm, acc_ring, tmem_2, k_idx, p.N, p.k_scales_f32, hw, lane_id, val0, val1);
            const bool v0 = (k_idx - rlo0) < rlen0;
            const bool v1 = (k_idx - rlo1) < rlen1;

            if constexpr (kShortSample) {
              if (v0) { sm.sel[wg].hist[u * kKTile + tid_wg] = __float_as_uint(val0); vmask0 |= (1u << u); }
              if (v1) { sm.sel[wg].hist[1024u + u * kKTile + tid_wg] = __float_as_uint(val1); vmask1 |= (1u << u); }
            } else {
              g0_pin[u * 32u + lane_id] =
                  v0 ? make_uint2(__float_as_uint(val0), k_idx - ks0) : make_uint2(0u, 0xFFFFFFFFu);
              g1_pin[u * 32u + lane_id] =
                  v1 ? make_uint2(__float_as_uint(val1), k_idx - ks1) : make_uint2(0u, 0xFFFFFFFFu);
            }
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

        const TauResult tr0 = compute_tau_dispatch<kShortSample>(
            w_c0, 0u, p.top_k, vmask0, sm.sel[wg], tid_wg, bar_id);
        cnt0 = tr0.new_cnt;
        float tau_f0 = tr0.tau_f;
        uint32_t init_mr0 = tr0.max_rel;
        const uint32_t vm1 = kShortSample ? sm.sel[wg].tie_buf[tid_wg] : 0u;
        const TauResult tr1 = compute_tau_dispatch<kShortSample>(
            w_c0 + kRowCandCap, 3u, p.top_k, vm1, sm.sel[wg], tid_wg, bar_id);
        cnt1 = tr1.new_cnt;
        float tau_f1 = tr1.tau_f;
        uint32_t init_mr1 = tr1.max_rel;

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
          const uint32_t tmem_2 = tmem_base + wg * 64u + ((warp_in_wg * 32u) << 16);
          const uint32_t lmask = get_lanemask_lt();

          uint2* g0_pin = w_c0;
          uint2* g1_pin = w_c0 + kRowCandCap;
          asm volatile("" : "+l"(g0_pin), "+l"(g1_pin));
          StratifiedStepper<kShortSample> init_st(sm.sel[wg].meta[6], m_T2);
          cnt0 = __shfl_sync(0xFFFFFFFFu, cnt0, 0);
          cnt1 = __shfl_sync(0xFFFFFFFFu, cnt1, 0);
          tau_f0 = __shfl_sync(0xFFFFFFFFu, tau_f0, 0);
          tau_f1 = __shfl_sync(0xFFFFFFFFu, tau_f1, 0);
          init_mr0 = __shfl_sync(0xFFFFFFFFu, init_mr0, 0);
          init_mr1 = __shfl_sync(0xFFFFFFFFu, init_mr1, 0);
          if (tid_wg == 0u) init_st.store_cold(sm.sel[wg].tie_keys);
          if (lane_id == 0u) {
            sm.sel[wg].warp_aux[0][warp_in_wg] = cnt0;
            sm.sel[wg].warp_aux[1][warp_in_wg] = cnt1;
          }
          bar_sync(bar_id, 128u);

          EpiStepper stepper{init_st.k_cur, init_st.next_skip_k};
          const uint32_t rem_tiles = __shfl_sync(0xFFFFFFFFu, m_T2 - kSampTiles, 0);
          uint32_t mc_init = max(max4_uniform(sm.sel[wg].warp_aux[0]), max4_uniform(sm.sel[wg].warp_aux[1]));
          if constexpr (!kShortSample) {
            if (__shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[8], 0) == 0x3Fu) {
              bar_sync(4u, 384u);
              if ((sm.sel[0].meta[9] | sm.sel[1].meta[9] | sm.sel[2].meta[9]) != 0u) {
                if (tid_wg == 0u) sm.wg_mc[0][wg] = mc_init;
                bar_sync(4u, 384u);
                mc_init = max(sm.wg_mc[0][0], max(sm.wg_mc[0][1], sm.wg_mc[0][2]));
                if (tid_wg == 0u) sm.sel[wg].meta[9] = 3u;  // bit 0: sync_cta=1, bit 1: next mc_slot=1
              }
            } else {
              if (tid_wg == 0u) sm.sel[wg].meta[9] = 0u;
            }
            bar_sync(bar_id, 128u);
          }
          const uint32_t init_stride =
              (mc_init + 64u <= kWarpCandCap) ? ((kWarpCandCap - 32u - mc_init) >> 5) : 1u;
          uint32_t max_k0 = (init_mr0 == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (m_ks0 + init_mr0);
          uint32_t max_k1 = (init_mr1 == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (m_ks1 + init_mr1);

          // Software-pipelined 2-row Loop 2 with 2-UR EpiStepper + adaptive CTA-coordinated compaction.
          uint32_t r = 0u;
          uint32_t c_end = (p.top_k <= kCompactMaxTopK && init_stride < rem_tiles) ? init_stride : rem_tiles;
          uint32_t prev_k = 0u;
          float prev_v0 = 0.0f, prev_v1 = 0.0f;
          while (r < rem_tiles) {
            uint32_t compact_mask = 0u;
            {
              const uint32_t m_qs = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[12], 0);
              float hw[2][kNumHeads];
              load_hw_pair(sm.weights[m_qs][wg * 2u], sm.weights[m_qs][wg * 2u + 1u], hw);
              if (r == 0u) {
                prev_k = stepper.k_cur + tid_wg;
                stepper.advance(sm.sel[wg].tie_keys);
                load_tmem_score_x64<kScaleF32>(
                    sm, acc_ring, tmem_2, prev_k, p.N, p.k_scales_f32, hw, lane_id, prev_v0, prev_v1);
                r = 1u;
              }
              for (; r < rem_tiles;) {
                const uint32_t chunk_n = (c_end > r) ? (c_end - r) : 0u;
                r = c_end;
                for (uint32_t ci = 0u; ci < chunk_n; ++ci) {
                  const uint32_t as = acc_ring.stage;
                  mbar_wait_parity(&sm.acc_full[as], acc_ring.phase);
                  __syncwarp();
                  TCGen05::fence_after_thread_sync();
                  float s_vals[2][kNumHeads];
                  TCGen05::ld_32x32b_x64(tmem_2 + as * kMaxMmaN, reinterpret_cast<uint32_t*>(s_vals));

                  const uint32_t cur_k = stepper.k_cur + tid_wg;
                  [[maybe_unused]] float ksf = 1.0f;
                  if constexpr (kScaleF32) ksf = (cur_k < p.N) ? __ldg(p.k_scales_f32 + cur_k) : 0.0f;
                  append_cand_uniform(
                      pass_tau_k((prev_k - m_lo0) < m_len0, prev_v0, prev_k, tau_f0, max_k0),
                      prev_v0, prev_k - m_ks0, cnt0, g0_pin, lmask);
                  append_cand_uniform(
                      pass_tau_k((prev_k - m_lo1) < m_len1, prev_v1, prev_k, tau_f1, max_k1),
                      prev_v1, prev_k - m_ks1, cnt1, g1_pin, lmask);

                  TCGen05::wait_ld();
                  TCGen05::fence_before_thread_sync();
                  __syncwarp();
                  if (lane_id == 0u) mbar_arrive(&sm.acc_empty[as]);
                  acc_ring.advance();

                  prev_v0 = reduce_heads_32_reg(s_vals[0], hw[0]);
                  prev_v1 = reduce_heads_32_reg(s_vals[1], hw[1]);
                  if constexpr (kScaleF32) { prev_v0 *= ksf; prev_v1 *= ksf; }
                  prev_k = cur_k;
                  stepper.advance(sm.sel[wg].tie_keys);
                }
                if (r < rem_tiles) {
                  if (lane_id == 0u) {
                    sm.sel[wg].warp_aux[0][warp_in_wg] = cnt0;
                    sm.sel[wg].warp_aux[1][warp_in_wg] = cnt1;
                  }
                  bar_sync(bar_id, 128u);
                  const uint32_t mc0 = max4_uniform(sm.sel[wg].warp_aux[0]);
                  const uint32_t mc1 = max4_uniform(sm.sel[wg].warp_aux[1]);
                  uint32_t trigger_mc = max(mc0, mc1);
                  if constexpr (!kShortSample) {
                    const uint32_t cta_st = __shfl_sync(0xFFFFFFFFu, sm.sel[wg].meta[9], 0);
                    if ((cta_st & 1u) != 0u) {
                      const uint32_t slot = (cta_st >> 1) & 1u;
                      if (tid_wg == 0u) {
                        sm.wg_mc[slot][wg] = trigger_mc;
                      }
                      bar_sync(4u, 384u);
                      trigger_mc = max(sm.wg_mc[slot][0], max(sm.wg_mc[slot][1], sm.wg_mc[slot][2]));
                      if (tid_wg == 0u) {
                        sm.sel[wg].meta[9] = cta_st ^ 2u;
                      }
                    }
                  }
                  uint32_t mc_post = trigger_mc;
                  if (trigger_mc >= kCompactTrigger) {
                    compact_mask = ((mc0 >= kRebalanceThresh) ? 1u : 0u) | ((mc1 >= kRebalanceThresh) ? 2u : 0u);
                    mc_post = kRebalanceThresh;
                  }
                  const uint32_t stride =
                      (mc_post + 64u <= kWarpCandCap) ? ((kWarpCandCap - 32u - mc_post) >> 5) : 1u;
                  c_end = (r + stride < rem_tiles) ? (r + stride) : rem_tiles;
                  if (compact_mask != 0u) break;
                }
              }
            }
            if ((compact_mask & 1u) != 0u) {
              run_compact_row(g0_pin, warp_in_wg, m_ks0, p.top_k, cnt0, tau_f0, max_k0, sm.sel[wg], tid_wg, bar_id);
            }
            if ((compact_mask & 2u) != 0u) {
              run_compact_row(g1_pin, warp_in_wg, m_ks1, p.top_k, cnt1, tau_f1, max_k1, sm.sel[wg], tid_wg, bar_id);
            }
          }
          append_cand_uniform(
              pass_tau_k((prev_k - m_lo0) < m_len0, prev_v0, prev_k, tau_f0, max_k0),
              prev_v0, prev_k - m_ks0, cnt0, g0_pin, lmask);
          append_cand_uniform(
              pass_tau_k((prev_k - m_lo1) < m_len1, prev_v1, prev_k, tau_f1, max_k1),
              prev_v1, prev_k - m_ks1, cnt1, g1_pin, lmask);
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

      const bool ok0 = row_slab_ok(sm.sel[wg].warp_cnt[0], m_len0, p.top_k);
      const bool ok1 = row_slab_ok(sm.sel[wg].warp_cnt[1], m_len1, p.top_k);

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
        // Release `q_empty[m_qs]` early when no exact recovery is needed so next Q overlaps with select.
        if (ex_m == 0u) mbar_arrive(&sm.q_empty[m_qs]);
      }
      bar_sync(bar_id, 128u);

      if (sm.sel[wg].meta[4] != 0u && (sm.sel[wg].meta[8] & 1u) != 0u) {
        const uint32_t r0 = (sm.sel[wg].meta[1] <= 3u) ? wg : (wg * 2u);
        const uint32_t slab_r0 = (p.slab_rows_per_cta >= kMaxQBlk) ? (wg * 2u) : r0;
        uint2* const wc0 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + slab_r0) * kRowCandCap + warp_in_wg * kWarpCandCap;
        dispatch_select_row(
            p, wc0, sm.sel[wg].warp_cnt[0][warp_in_wg], sm.sel[wg].meta[0] + r0, sm.sel[wg].meta[13],
            sm.sel[wg], tid_wg, bar_id);
      }
      if (sm.sel[wg].meta[5] != 0u && (sm.sel[wg].meta[8] & 2u) != 0u) {
        const uint32_t r1 = wg * 2u + 1u;
        uint2* const wc1 =
            p.slab + (uint64_t(blockIdx.x) * p.slab_rows_per_cta + r1) * kRowCandCap + warp_in_wg * kWarpCandCap;
        dispatch_select_row(
            p, wc1, sm.sel[wg].warp_cnt[1][warp_in_wg], sm.sel[wg].meta[0] + r1, sm.sel[wg].meta[13],
            sm.sel[wg], tid_wg, bar_id);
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

      while (true) {
        const uint32_t qs = q_ring.stage;
        if (use_dyn) {
          mbar_wait_parity(&sm.q_empty[qs], q_ring.phase ^ 1u);
          __syncwarp();
          uint32_t desc = kWorkDone;
          if (lane_id == 0u) {
            const uint32_t num_items = p.work_meta[1];
            const uint32_t idx = atomicAdd(p.work_meta, 1u);
            if (idx < num_items) desc = __ldg(p.work_desc + idx);
            sm.q_item[qs] = desc;
            mbar_arrive(&sm.item_ready[qs]);
          }
          desc = __shfl_sync(0xFFFFFFFFu, desc, 0);
          if (desc == kWorkDone) {
            if (lane_id == 0u) {
              mbar_arrive(&sm.q_full[qs]);
              mbar_arrive(&sm.q_full[qs]);
            }
            break;
          }
          m0 = desc >> 3;
          b_rows = desc & 7u;
          split_id = 0u;
        } else {
          if (!next_work_item(p, wave, m0, b_rows, split_id)) break;
          const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
          if (br.active_mask == 0u) continue;
          mbar_wait_parity(&sm.q_empty[qs], q_ring.phase ^ 1u);
          __syncwarp();
        }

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

      while (true) {
        const uint32_t qs = q_ring.stage;
        if (use_dyn) {
          mbar_wait_parity(&sm.item_ready[qs], q_ring.phase);
          __syncwarp();
          const uint32_t desc = __shfl_sync(0xFFFFFFFFu, sm.q_item[qs], 0);
          if (desc == kWorkDone) break;
          m0 = desc >> 3;
          b_rows = desc & 7u;
          split_id = 0u;
        } else {
          if (!next_work_item(p, wave, m0, b_rows, split_id)) break;
        }
        const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
        if (br.active_mask == 0u) continue;

        const uint32_t T = br.num_k_tiles;
        const uint32_t S_tiles = (T < kSampTiles) ? T : kSampTiles;
        for (uint32_t u = 0u; u < S_tiles; ++u) {
          load_k_tile(br.block_ks + samp_tile_idx<kShortSample>(u, T) * kKTile);
        }
        if (T > S_tiles) {
          StratifiedStepper<kShortSample> stepper(br.block_ks, T);
          for (uint32_t r = 0u; r < T - S_tiles; ++r) {
            load_k_tile(stepper.next_k0());
          }
        }
        mbar_wait_parity(&sm.q_done[qs], q_ring.phase);
        const uint32_t ex_mask = sm.need_exact[qs];
        __syncwarp();
        if (elect_one_lane()) mbar_arrive(&sm.q_empty[qs]);
        q_ring.advance();
        if (ex_mask != 0u) {
          const uint32_t ex_passes = count_exact_passes(b_rows, ex_mask);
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

      while (true) {
        const uint32_t qs = q_ring.stage;
        if (use_dyn) {
          mbar_wait_parity(&sm.q_full[qs], q_ring.phase);
          __syncwarp();
          const uint32_t desc = __shfl_sync(0xFFFFFFFFu, sm.q_item[qs], 0);
          if (desc == kWorkDone) break;
          m0 = desc >> 3;
          b_rows = desc & 7u;
          split_id = 0u;
        } else {
          if (!next_work_item(p, wave, m0, b_rows, split_id)) break;
        }
        const BlockBounds br = compute_block_bounds(p, m0, b_rows, split_id);
        if (br.active_mask == 0u) continue;

        if (!use_dyn) {
          mbar_wait_parity(&sm.q_full[qs], q_ring.phase);
          __syncwarp();
        }
        TCGen05::fence_after_thread_sync();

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
          run_mma_tiles(count_exact_passes(b_rows, ex_mask) * br.num_k_tiles, mma_n, b_desc, tmem_sf_q);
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

  __syncthreads();
  if (warp_id == kEpiWarps + 2u) {
    TCGen05::fence_after_thread_sync();
    TCGen05::dealloc(tmem_base, kTmemCols);
    if (elect_one_lane()) pdl_launch_dependents();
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
//   loads up front -> 1-pass 2048-bin radix + bitonic-b0 + coalesced `int4` writeout.
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

struct alignas(128) MergeSmem {
  uint32_t hist[2048u];       // 8 KiB: 1024/2048-bin hist | coalesced output staging `sh_out[2048]`
  uint32_t hist_sink[32u];    // 128 B: bank-conflict-free sink for branchless red.shared.add.u32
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

template <uint32_t kRegChunks>
__device__ __forceinline__ void emit_inv_rel_ties_512(
    const uint32_t (&rk)[kRegChunks],
    const uint32_t (&ri)[kRegChunks],
    uint32_t vmask,
    bool match_all,
    uint32_t pivot,
    uint32_t need_ties,
    uint32_t out_off,
    int32_t* out_row,
    MergeSmem& s,
    uint32_t tid,
    uint32_t lane,
    uint32_t lmask) {
  uint32_t* const hist = s.hist;
  auto is_cand = [&](uint32_t c) { return (((vmask >> c) & 1u) != 0u) && (match_all || rk[c] == pivot); };

  if (tid == 0u) s.gt_cnt = out_off;
  zero_hist_512<2048u>(hist, tid);
  __syncthreads();
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    smem_hist_add_pred(hist, (~ri[c]) >> 21, is_cand(c));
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
      const uint32_t ik = ~ri[c];
      smem_hist_add_pred(hist, (ik >> 10) & 0x7FFu, is_cand(c) && ((ik >> 21) == ib0));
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
        const uint32_t ik = ~ri[c];
        smem_hist_add_pred(hist, ik & 0x3FFu, is_cand(c) && ((ik >> 10) == ip22));
      }
      __syncthreads();
      find_threshold_bin_512<1024u>(hist, s.warp_sum, irem, s.match, tid);
      inv_piv = (ib0 << 21) | (ib1 << 10) | s.match.bin;
    }
  }
#pragma unroll
  for (uint32_t c = 0u; c < kRegChunks; ++c) {
    emit_i32_128(is_cand(c) && ((~ri[c]) >= inv_piv), static_cast<int32_t>(ri[c]), s.gt_cnt, out_row, lane, lmask);
  }
  __syncthreads();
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

  uint32_t ks, ke;
  clamp_row_range(__ldg(cu_ks + m), __ldg(cu_ke + m), static_cast<int32_t>(N), ks, ke);
  if ((ke - ks) <= top_k) return;

  __shared__ MergeSmem s;
  uint32_t* const hist = s.hist;
  int32_t* const sh_out = reinterpret_cast<int32_t*>(s.hist);
  int32_t* const out_row = out + uint64_t(m) * top_k;

  // Phase 1: issue all `kRegChunks` independent `LDG.E.64` loads up front.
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

  // Phase 2: local min/max/pos reduction overlapped with 2048-bin histogram zeroing.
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
      const bool hit = (((vmask >> c) & 1u) != 0u) && (rk[c] >= lo_key);
      smem_hist_add_pred(hist, (rk[c] - lo_key) >> shift0, hit);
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
          emit_kv(in_b0, rk[c], ri[c], s.tie_cnt, s.tie_keys, s.tie_buf, lane, lmask);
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
        const uint32_t d = rk[c] - lo_key;
        const bool hit = (((vmask >> c) & 1u) != 0u) && (rk[c] >= lo_key) && ((d >> shift0) == b0);
        smem_hist_add_pred(hist, (d - (b0 << shift0)) >> shift1, hit);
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
          const uint32_t d = rk[c] - lo_key;
          const bool hit = (((vmask >> c) & 1u) != 0u) && (rk[c] >= lo_key) && ((d >> shift1) == p22);
          smem_hist_add_pred(hist, d - (p22 << shift1), hit);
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
          emit_val((((vmask >> c) & 1u) != 0u) && (rk[c] == pivot), ri[c], s.tie_cnt, s.tie_buf, lane, lmask);
        }
        __syncthreads();
        bitonic_sort_idx<true>(s.tie_buf, s.tie_cnt, tid);
        if (tid < need_ties) sh_out[total_gt + tid] = static_cast<int32_t>(s.tie_buf[tid]);
        __syncthreads();
      } else {
        emit_inv_rel_ties_512<kRegChunks>(rk, ri, vmask, false, pivot, need_ties, total_gt, out_row, s, tid, lane, lmask);
      }
    }
    if (use_stage) writeout_stage_512(sh_out, out_row, top_k, tid);
    return;
  }

  // All keys identical (`g_min == g_max`), tie-break by smallest `rel_idx` (`~ri`).
  emit_inv_rel_ties_512<kRegChunks>(rk, ri, vmask, true, 0u, top_k, 0u, out_row, s, tid, lane, lmask);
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
  const bool cacheable = (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices);
  if (cacheable) {
    if (const uint32_t v = cache[dev_id].load(std::memory_order_acquire); v != 0u) return v;
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  const uint32_t v = static_cast<uint32_t>(sm);
  if (cacheable) cache[dev_id].store(v, std::memory_order_release);
  return v;
}

template <typename KernelFn>
inline void ensure_smem_configured_fn(KernelFn fn, std::atomic<uint8_t>* cache, int dev_id, size_t smem_bytes) {
  const bool cacheable = (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices);
  if (cacheable && cache[dev_id].load(std::memory_order_acquire) != 0u) return;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  if (cacheable) cache[dev_id].store(1u, std::memory_order_release);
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

  const bool dyn_queue = use_dynamic_queue(M, kv_splits, sm_count);
  const uint64_t need_ws = compute_workspace_bytes(M, grid, slab_rows_per_cta, kv_splits, tk, sm_count);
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

  uint32_t* work_meta_ptr = nullptr;
  uint32_t* work_desc_ptr = nullptr;
  if (dyn_queue) {
    const uint64_t max_items = uint64_t(num_q_blocks) + uint64_t(sm_count);
    const uint64_t item_bytes = align_up_256(max_items * sizeof(uint32_t));
    work_meta_ptr = reinterpret_cast<uint32_t*>(ws_base + slab_bytes);
    work_desc_ptr = reinterpret_cast<uint32_t*>(ws_base + slab_bytes + 256ull);
    uint32_t* const tmp_desc_ptr = reinterpret_cast<uint32_t*>(ws_base + slab_bytes + 256ull + item_bytes);
    uint32_t* const tmp_cost_ptr = reinterpret_cast<uint32_t*>(ws_base + slab_bytes + 256ull + 2ull * item_bytes);

    cudaLaunchAttribute pdl_attr{};
    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t qcfg{};
    qcfg.gridDim = dim3(1u, 1u, 1u);
    qcfg.blockDim = dim3(512u, 1u, 1u);
    qcfg.dynamicSmemBytes = 0;
    qcfg.stream = stream;
    qcfg.attrs = &pdl_attr;
    qcfg.numAttrs = 1;

    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &qcfg, build_work_queue_kernel,
        static_cast<const int32_t*>(cu_seqlen_ks.data_ptr()),
        static_cast<const int32_t*>(cu_seqlen_ke.data_ptr()),
        work_meta_ptr, work_desc_ptr, tmp_desc_ptr, tmp_cost_ptr,
        M, N, tk, sm_count));
  }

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
  p.work_meta = work_meta_ptr;
  p.work_desc = work_desc_ptr;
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
