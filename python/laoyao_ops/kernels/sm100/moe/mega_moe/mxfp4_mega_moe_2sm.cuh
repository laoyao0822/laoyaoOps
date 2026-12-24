#pragma once

// Blackwell SM100/SM103 2-SM Cluster Cooperative (`cta_group::2`) MegaMoE (`kBlockN` in {64, 128, 192, 240}):
//   - Cluster = (2, 1, 1): cooperative 2-SM clusters, M = 256 (128/CTA), dynamic N = align_up_16(n_tok) <= kBlockN.
//   - Decoupled Weight+SFA (`WARP_TMA`) and Act+SFB (`WARP_SF`) 2D TMA (`UTMALDG.2D.2CTA`) complete directly on
//     CTA 0's `full[s]`; pull-dispatch warps overlap rank-rotated 1D-TMA pulls into L2-hot `l1_x`/`act` rings
//     with lead-bounded Bresenham FC1/FC2 scheduling (`setmaxnreg 88/160`) and SMEM-cached register bitonic LPT sort.
//   - Zero-barrier 3-regime adaptive selection for `kBlockN=64`: overlapped with `tcgen05_alloc_2sm` after Phase A3,
//     each rank independently selects `bn=32` (11 stages, 6 acc, zero-split), `bn=64` (10 stages, 6 acc), or
//     2-phase per-cluster `bn=128 -> bn=64` (8 stages for `c > 64` hot experts, then per-cluster local mbarrier
//     re-init to 10 stages / 6 acc for all `c <= 64` cold experts with zero global barrier, 100% CUDA Graph safe).
//   - Per-regime 227 KiB `Smem2Sm<kBlockN>` (8-col compact SF TMEM for `bn<=128`):
//       bn= 32: 6 acc, 11 stages (280/512 TMEM cols, 2 disp warps, STG.128 act, adaptive inside <64>)
//       bn= 64: 6 acc, 10 stages (464/512 TMEM cols, 2 disp warps, STG.128 act)
//       bn=128: 3 acc,  8 stages (448/512 TMEM cols, 4 disp warps, TMA double-buf act)
//       bn=192: 2 acc,  7 stages (496/512 TMEM cols, 2 disp warps, STG.128 act)
//       bn=240: 2 acc,  6 stages (512/512 TMEM cols, 4 disp warps, TMA double-buf act)
//
// Included inside the anonymous namespace of `mxfp4_mega_moe.cu` after shared primitives & `MegaMoeParams`.

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ uint32_t get_cta_rank_in_cluster() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}

__device__ __forceinline__ float2 eval_situ_pair_fast(
    float g0,
    float g1,
    float u0,
    float u1,
    float act_scale,
    float inv_beta,
    float inv_linear_beta,
    bool has_lb,
    bool is_beta4) {
  float tg0, tg1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(tg0) : "f"(g0 * inv_beta));
  asm("tanh.approx.f32 %0, %1;" : "=f"(tg1) : "f"(g1 * inv_beta));
  float tu0 = u0, tu1 = u1;
  if (has_lb) {
    asm("tanh.approx.f32 %0, %1;" : "=f"(tu0) : "f"(u0 * inv_linear_beta));
    asm("tanh.approx.f32 %0, %1;" : "=f"(tu1) : "f"(u1 * inv_linear_beta));
  }
  float z0, z1;
  if (is_beta4) {
    // Exact double-angle identity for beta=4 (inv_beta=0.25):
    //   1 + tanh(g/2) = (1 + t)^2 / (1 + t^2), where t = tanh(g/4), s = t^2 in [0, 1].
    // Degree-4 Chebyshev minimax approx for 1/(1+s) on [0, 1] (max err 2.97e-4, 0 MUFU ops).
    auto situ_z_b4 = [&](float t) -> float {
      const float s = t * t;
      const float s2 = s * s;
      const float lo = fmaf(-0.98483497f, s, 0.99970265f);
      const float hi = fmaf(-0.53285757f, s, 0.86589355f);
      const float r = fmaf(fmaf(0.15224502f, s2, hi), s2, lo);
      const float one_p_t = t + 1.0f;
      return (act_scale * t) * ((one_p_t * one_p_t) * r);
    };
    z0 = situ_z_b4(tg0);
    z1 = situ_z_b4(tg1);
  } else {
    float ts0, ts1;
    asm("tanh.approx.f32 %0, %1;" : "=f"(ts0) : "f"(g0 * 0.5f));
    asm("tanh.approx.f32 %0, %1;" : "=f"(ts1) : "f"(g1 * 0.5f));
    z0 = act_scale * tg0 * (ts0 + 1.0f);
    z1 = act_scale * tg1 * (ts1 + 1.0f);
  }
  return make_float2(z0 * tu0, z1 * tu1);
}

__device__ __forceinline__ void tcgen05_ld_16x256b_x1(uint32_t taddr, float (&r)[4]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])
      : "r"(taddr));
}

__device__ __forceinline__ void tcgen05_ld_16x256b_x2(uint32_t taddr, float (&r)[8]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "r"(taddr));
}

__device__ __forceinline__ void stsm_m16n8_x2_trans_b8(void* smem_dst, uint32_t v0, uint32_t v1) {
  asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.shared::cta.b8 [%0], {%1, %2};"
               ::"r"(to_shared(smem_dst)), "r"(v0), "r"(v1)
               : "memory");
}

__device__ __forceinline__ void stsm_m8n8_x4_trans_b16(
    void* smem_dst, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("stmatrix.sync.aligned.x4.m8n8.shared::cta.b16.trans [%0], {%1, %2, %3, %4};"
               ::"r"(to_shared(smem_dst)), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(uint32_t addr, uint32_t cta_rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(cta_rank));
  return r;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile(
      "barrier.cluster.arrive.release.aligned;\n\t"
      "barrier.cluster.wait.acquire.aligned;" ::
          : "memory");
}

__device__ __forceinline__ void mbar_inval(uint64_t* bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster_release(uint64_t* bar, uint32_t target_cta) {
  const uint32_t rbar = mapa_shared_cluster(to_shared(bar), target_cta);
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(rbar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cluster_relaxed(
    uint64_t* bar, uint32_t target_cta, uint32_t bytes) {
  const uint32_t rbar = mapa_shared_cluster(to_shared(bar), target_cta);
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
               ::"r"(rbar), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_local_cluster(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta0(uint64_t* bar, uint32_t cta_rank) {
  if (cta_rank == 0u) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
  } else {
    mbar_arrive_cluster_release(bar, 0u);
  }
}

__device__ __forceinline__ void mbar_wait_parity_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CL_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CL_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint_2cta(
    uint32_t local_dst,
    const CUtensorMap* tmap,
    int32_t x,
    int32_t y,
    uint32_t bar_cta0,
    uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      ::"r"(local_dst), "l"(tmap), "r"(x), "r"(y), "r"(bar_cta0), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d_2cta(
    uint32_t local_dst,
    const CUtensorMap* tmap,
    int32_t x,
    int32_t y,
    uint32_t bar_cta0) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(local_dst), "l"(tmap), "r"(x), "r"(y), "r"(bar_cta0)
      : "memory");
}

__device__ __forceinline__ void st_async_cluster_u4(
    uint4* local_dst, uint32_t target_cta, uint4 v, uint64_t* local_bar) {
  const uint32_t rdst = mapa_shared_cluster(to_shared(local_dst), target_cta);
  const uint32_t rbar = mapa_shared_cluster(to_shared(local_bar), target_cta);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(rdst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar)
               : "memory");
}

__device__ __forceinline__ void tcgen05_alloc_2sm(uint32_t* dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(to_shared(dst)), "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tcgen05_relinquish_2sm() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_dealloc_2sm(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_2sm(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}

__device__ __forceinline__ void tcgen05_mma_mxf8f6f4_ss_2sm(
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
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}"
      ::"r"(taddr_d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(taddr_sfa), "r"(taddr_sfb), "r"(accumulate)
      : "memory");
}

__device__ __forceinline__ void tcgen05_commit_2sm_mcast(uint64_t* bar, uint16_t cta_mask) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
      ::"r"(to_shared(bar)), "h"(cta_mask)
      : "memory");
}

// Exact 128-element descending warp bitonic sort (4 elements/lane: idx = 4 * lane_id + i).
// Deterministic across all warps (zero SMEM/barriers) for LPT expert scheduling.
__device__ __forceinline__ void warp_bitonic_sort_128_desc(uint4& v, uint32_t lane_id) {
  auto cmp_swap = [](uint32_t& a, uint32_t& b, bool desc) {
    const bool swap = desc ? (a < b) : (a > b);
    if (swap) {
      const uint32_t t = a;
      a = b;
      b = t;
    }
  };
  auto local_merge_4 = [&](bool desc) {
    cmp_swap(v.x, v.z, desc);
    cmp_swap(v.y, v.w, desc);
    cmp_swap(v.x, v.y, desc);
    cmp_swap(v.z, v.w, desc);
  };
  auto cross_lane_step = [&](uint32_t lane_stride, bool desc) {
    const bool hi = (lane_id & lane_stride) != 0u;
    const bool take_min = desc ? hi : !hi;
    auto xchg = [&](uint32_t& x) {
      const uint32_t p = __shfl_xor_sync(0xFFFFFFFFu, x, lane_stride);
      x = take_min ? ((x < p) ? x : p) : ((x > p) ? x : p);
    };
    xchg(v.x);
    xchg(v.y);
    xchg(v.z);
    xchg(v.w);
  };

  cmp_swap(v.x, v.y, true);
  cmp_swap(v.z, v.w, false);
  local_merge_4((lane_id & 1u) == 0u);

#pragma unroll
  for (uint32_t lsize = 2u; lsize <= 32u; lsize <<= 1) {
    const bool desc = (lsize == 32u) ? true : ((lane_id & lsize) == 0u);
    for (uint32_t s = lsize >> 1; s >= 1u; s >>= 1) {
      cross_lane_step(s, desc);
    }
    local_merge_4(desc);
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kBlockN>
struct PartialTmaMaps {
  static constexpr uint32_t kNumPartial = (kBlockN / 16u) - 1u;
  CUtensorMap x[kNumPartial];
  CUtensorMap act[kNumPartial];
};

struct SfTmaMaps {
  CUtensorMap w13;
  CUtensorMap w2;
  CUtensorMap x;
  CUtensorMap act;
  CUtensorMap act_store32;
};

struct alignas(16) Info2Sm {
  uint32_t v;
  uint16_t tile;
  uint16_t e;
  uint16_t k_end;
  uint8_t w_reused;
  uint8_t n_fc1;
  uint8_t n_fc2;
  uint8_t pad[3];
};
static_assert(sizeof(Info2Sm) == 16, "Info2Sm must be 16 bytes (1 x uint4)");

constexpr uint32_t kNumThreads2Sm = 512u;  // 4 TMA/MMA/sched/SF + 8 epilogue + up to 4 pull-dispatch warps
constexpr uint32_t WARP_DISP_START = 12u;
constexpr uint32_t kBarEpiWg0 = 4u;
constexpr uint32_t kBarEpiWg1 = 5u;
constexpr uint32_t kBarCompute2Sm = 6u;
constexpr uint32_t kPullChunkBytes = 3584u;  // 28*128B (1-chunk pull for H<=3584; 2 chunks for H=7168)
constexpr uint32_t kMaxAccStages2Sm = 6u;

template <uint32_t kBlockN>
struct Smem2Sm {
  static constexpr bool kCompact = (kBlockN == 64u || kBlockN == 192u);
  static constexpr uint32_t kSlotsBytes =
      (kBlockN == 240u) ? (198u * 1024u) : (kCompact ? (210u * 1024u) : (200u * 1024u));
  static constexpr uint32_t kDispWarps = kCompact ? 2u : 4u;
  static constexpr uint32_t kEpiBufs = kCompact ? 1u : 2u;
  static constexpr uint32_t kMaxPeerRows = (kBlockN == 64u) ? 128u : kBlockN;
  static constexpr uint32_t kMaxStages =
      (kBlockN == 64u) ? 11u : ((kBlockN == 128u) ? 8u : ((kBlockN == 192u) ? 7u : 6u));

  uint8_t slots[kSlotsBytes];
  union alignas(1024) {
    alignas(1024) uint8_t act_buf[kEpiBufs][2][32][64];     // 4 KiB (compact STG.128) or 8 KiB (TMA double-buf)
    __nv_bfloat16 fc2_buf[2][kEpiBufs][8][128];             // 4 KiB (compact) or 8 KiB (double-buf), 128B XOR swizzle
  };
  alignas(128) uint8_t pull_buf[kDispWarps][kPullChunkBytes];
  alignas(16) __nv_bfloat162 amax_buf[2][4][16];            // 512 B: [wg][q][pair] warp-pair amax exchange
  alignas(16) uint32_t sorted_keys[128];                    // 512 B: cached LPT-sorted (or raw 0..127) recv_cnt_sum
  union alignas(16) {
    alignas(8) uint8_t s_sf[2][2][32];                      // Per-32-row FC1 scale pack [wg][q/2][row]
    struct {
      uint64_t s_peer_addr[kMaxPeerRows];                   // Coalesced precomputed peer combine row base addr
      float s_row_w[kMaxPeerRows];                          // Coalesced preloaded row_weight for full v-block
      uint8_t s_is_rem[kMaxPeerRows];                       // Coalesced precomputed remote rank flag
    };
  };
  alignas(16) Info2Sm info[kInfoDepth2Sm];
  uint64_t full[kMaxStages];
  uint64_t empty[kMaxStages];
  uint64_t tmem_full[kMaxAccStages2Sm];
  uint64_t tmem_empty[kMaxAccStages2Sm];
  uint64_t info_full[kInfoDepth2Sm];
  uint64_t info_empty[kInfoDepth2Sm];
  uint64_t pull_mbar[kDispWarps];
  uint64_t sw_bar[2];
  uint32_t tmem_base;
  uint32_t bn_mode;
  uint32_t v_hot;
};

template <uint32_t kBlockN, typename SmemT>
struct Smem2SmCfg {
  static_assert(kBlockN % 16u == 0u && kBlockN >= 32u && kBlockN <= 240u, "2-SM requires kBlockN in {32..240} % 16");
  static constexpr uint32_t kABoxBytes = 128u * 128u;
  static constexpr uint32_t kHalfBBoxBytes = (kBlockN / 2u) * 128u;
  static constexpr uint32_t kSfSlotBytes = (kBlockN <= 128u) ? (2u * kAtomBytes) : (4u * kAtomBytes);
  static constexpr uint32_t kSlotBytes = kABoxBytes + kHalfBBoxBytes + kSfSlotBytes;
  static_assert(kSlotBytes % 1024u == 0u, "kSlotBytes must preserve 1024B SWIZZLE_128B alignment");
  static constexpr uint32_t kStages = SmemT::kSlotsBytes / kSlotBytes;
  static_assert(kStages >= 2u && kStages <= SmemT::kMaxStages, "2-SM stage count out of bounds");
  static constexpr uint32_t kSfbAtoms = (kBlockN > 128u) ? 2u : 1u;
  static constexpr uint32_t kSfColsPerSlot = (kSfbAtoms == 1u) ? 8u : 16u;
  static constexpr uint32_t kSfbColOff = (kSfbAtoms == 1u) ? 4u : 8u;
  static constexpr uint32_t kAccStages = (kBlockN <= 64u) ? 6u : ((kBlockN == 128u) ? 3u : 2u);
  static_assert(kAccStages <= kMaxAccStages2Sm, "2-SM acc stages exceed mbarrier array");
  static constexpr uint32_t kSfTmemSlots =
      (kAccStages * kBlockN + kSfColsPerSlot * kStages <= 512u) ? kStages : 2u;
  static constexpr uint32_t kSfCol = kAccStages * kBlockN;
  static constexpr uint32_t kTmemNeed = kSfCol + kSfColsPerSlot * kSfTmemSlots;
  static_assert(kTmemNeed <= 512u, "2-SM TMEM exceeds 512 columns");

  __device__ __forceinline__ static uint8_t* a(SmemT& smem, uint32_t s) {
    return smem.slots + s * kSlotBytes;
  }
  __device__ __forceinline__ static uint8_t* b(SmemT& smem, uint32_t s) {
    return a(smem, s) + kABoxBytes;
  }
  __device__ __forceinline__ static uint8_t* sfa(SmemT& smem, uint32_t s) {
    return b(smem, s) + kHalfBBoxBytes;
  }
  __device__ __forceinline__ static uint8_t* sfb(SmemT& smem, uint32_t s) {
    return sfa(smem, s) + kAtomBytes;
  }
};

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kInitStages, uint32_t kInitAccStages, typename SmemT>
__device__ __forceinline__ void init_compute_mbarriers_2sm(SmemT& smem) {
#pragma unroll
  for (uint32_t s = 0u; s < kInitStages; ++s) {
    mbar_init(&smem.full[s], 4u);  // CTA0 TMA_W + CTA0 TMA_X + CTA1 2CTA-TMA_W + CTA1 2CTA-TMA_X -> CTA 0 full[s]
    mbar_init(&smem.empty[s], 1u);
  }
#pragma unroll
  for (uint32_t i = 0u; i < kInitAccStages; ++i) {
    mbar_init(&smem.tmem_full[i], 1u);
    mbar_init(&smem.tmem_empty[i], 16u);  // 8 epi warps x 2 CTAs
  }
#pragma unroll
  for (uint32_t i = 0u; i < kInfoDepth2Sm; ++i) {
    mbar_init(&smem.info_full[i], 1u);
    mbar_init(&smem.info_empty[i], 3u);  // CTA0 MMA + CTA0 EPI + CTA1 EPI
  }
}

template <uint32_t kInitStages, uint32_t kInitAccStages, typename SmemT>
__device__ __forceinline__ void init_smem_mbarriers_2sm(SmemT& smem) {
  init_compute_mbarriers_2sm<kInitStages, kInitAccStages>(smem);
#pragma unroll
  for (uint32_t i = 0u; i < SmemT::kDispWarps; ++i) {
    mbar_init(&smem.pull_mbar[i], 1u);
  }
  mbar_init(&smem.sw_bar[0], 2u);
  mbar_init(&smem.sw_bar[1], 2u);
}

template <uint32_t kInvalStages, uint32_t kInvalAccStages, typename SmemT>
__device__ __forceinline__ void inval_compute_mbarriers_2sm(SmemT& smem) {
#pragma unroll
  for (uint32_t s = 0u; s < kInvalStages; ++s) {
    mbar_inval(&smem.full[s]);
    mbar_inval(&smem.empty[s]);
  }
#pragma unroll
  for (uint32_t i = 0u; i < kInvalAccStages; ++i) {
    mbar_inval(&smem.tmem_full[i]);
    mbar_inval(&smem.tmem_empty[i]);
  }
#pragma unroll
  for (uint32_t i = 0u; i < kInfoDepth2Sm; ++i) {
    mbar_inval(&smem.info_full[i]);
    mbar_inval(&smem.info_empty[i]);
  }
}

// Per-cluster compute-only barrier + mbarrier re-init for 2-phase Wide(128) -> Base(64) switch.
// Pull-dispatch warps (warps 12..15) keep running undisturbed (zero global barrier).
// Only `PrevCfg`'s mbarriers were used in Phase 1; `[PrevCfg..NextCfg)` were already initialized at kernel start.
template <typename PrevCfg, typename NextCfg, typename SmemT>
__device__ __forceinline__ void sync_cluster_reinit_compute_2sm(
    SmemT& smem, uint32_t cta_rank, uint32_t warp_id, uint32_t lane_id) {
  static_assert(PrevCfg::kStages <= NextCfg::kStages && PrevCfg::kAccStages <= NextCfg::kAccStages);
  const uint32_t n_thr = (cta_rank == 0u) ? 384u : 320u;
  bar_sync(kBarCompute2Sm, n_thr);
  if (warp_id == WARP_TMA && lane_id == 0u) {
    mbar_arrive_cta0(&smem.sw_bar[0], 0u);
    mbar_arrive_cluster_release(&smem.sw_bar[0], cta_rank ^ 1u);
    mbar_wait_parity_cluster(&smem.sw_bar[0], 0u);
    inval_compute_mbarriers_2sm<PrevCfg::kStages, PrevCfg::kAccStages>(smem);
    init_compute_mbarriers_2sm<PrevCfg::kStages, PrevCfg::kAccStages>(smem);
    fence_barrier_init();
    mbar_arrive_cta0(&smem.sw_bar[1], 0u);
    mbar_arrive_cluster_release(&smem.sw_bar[1], cta_rank ^ 1u);
    mbar_wait_parity_cluster(&smem.sw_bar[1], 0u);
  }
  bar_sync(kBarCompute2Sm, n_thr);
}

__device__ __forceinline__ uint32_t select_reg4(uint4 r, uint32_t idx) {
  switch (idx) {
    case 0u: return r.x;
    case 1u: return r.y;
    case 2u: return r.z;
    default: return r.w;
  }
}

__device__ __forceinline__ uint32_t balanced_blk_stride(uint32_t c, uint32_t nv, uint32_t block_n) {
  return (nv > 1u) ? ((div_ceil_u32(c, nv) + 15u) & ~15u) : block_n;
}

__device__ __forceinline__ uint32_t wait_recv_cnt_sum_2sm(const uint64_t* __restrict__ addr, uint32_t ep) {
  uint64_t v64 = (ep > 1u) ? load_acquire_sys_u64(addr) : load_acquire_gpu_u64(addr);
  while (static_cast<uint32_t>(v64 >> 32) != ep) {
    nanosleep_ns(64u);
    v64 = (ep > 1u) ? load_acquire_sys_u64(addr) : load_acquire_gpu_u64(addr);
  }
  return static_cast<uint32_t>(v64);
}

__device__ __forceinline__ uint4 load_and_sort_recv_cnts_2sm(
    const uint64_t* __restrict__ my_recv_cnt_sum,
    uint32_t E_local,
    uint32_t ep,
    uint32_t lane_id,
    bool use_lpt) {
  uint4 reg_cnt{};
  if (use_lpt) {
    auto load_one = [&](uint32_t i) -> uint32_t {
      const uint32_t le = 4u * lane_id + i;
      return (le < E_local) ? ((wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep) << 7) | (127u - le)) : 0u;
    };
    reg_cnt.x = load_one(0u);
    reg_cnt.y = load_one(1u);
    reg_cnt.z = load_one(2u);
    reg_cnt.w = load_one(3u);
    warp_bitonic_sort_128_desc(reg_cnt, lane_id);
  } else {
    auto load_grp = [&](uint32_t g) -> uint32_t {
      const uint32_t le = g * 32u + lane_id;
      return (le < E_local) ? wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep) : 0u;
    };
    reg_cnt.x = load_grp(0u);
    reg_cnt.y = load_grp(1u);
    reg_cnt.z = load_grp(2u);
    reg_cnt.w = load_grp(3u);
    for (uint32_t le = 128u + lane_id; le < E_local; le += 32u) {
      (void)wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep);
    }
  }
  return reg_cnt;
}

__device__ __forceinline__ void store_cached_cnts_2sm(
    uint32_t* __restrict__ sorted_keys, uint4 reg_cnt, uint32_t lane_id, bool use_lpt) {
  if (use_lpt) {
    *reinterpret_cast<uint4*>(sorted_keys + 4u * lane_id) = reg_cnt;
  } else {
    sorted_keys[lane_id] = reg_cnt.x;
    sorted_keys[32u + lane_id] = reg_cnt.y;
    sorted_keys[64u + lane_id] = reg_cnt.z;
    sorted_keys[96u + lane_id] = reg_cnt.w;
  }
}

__device__ __forceinline__ uint4 load_cached_cnts_2sm(
    const uint32_t* __restrict__ sorted_keys, uint32_t lane_id, bool use_lpt) {
  if (use_lpt) {
    return *reinterpret_cast<const uint4*>(sorted_keys + 4u * lane_id);
  }
  return make_uint4(
      sorted_keys[lane_id],
      sorted_keys[32u + lane_id],
      sorted_keys[64u + lane_id],
      sorted_keys[96u + lane_id]);
}

__device__ __forceinline__ bool read_valid_ge_2sm(
    const MegaMoeParams& p,
    uint32_t s,
    int32_t base_off,
    uint32_t E_glob,
    bool ids_i64,
    bool has_pad,
    bool pad_i32,
    uint32_t& ge_out) {
  if (has_pad) {
    const uint32_t t = s / p.K;
    const bool pad = pad_i32 ? (reinterpret_cast<const int32_t*>(p.is_padding)[t] != 0)
                             : (reinterpret_cast<const uint8_t*>(p.is_padding)[t] != 0u);
    if (pad) return false;
  }
  const int32_t raw_id = ids_i64 ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(p.topk_ids)[s])
                                 : reinterpret_cast<const int32_t*>(p.topk_ids)[s];
  if (raw_id < base_off) return false;
  const uint32_t ge = static_cast<uint32_t>(raw_id - base_off);
  if (ge >= E_glob) return false;
  ge_out = ge;
  return true;
}

// Phase A1+A2 (runs BEFORE Phase 0): histogram p.topk_ids and push peer recv_cnt / recv_cnt_sum
// early so cross-rank NVLink RTT overlaps completely with Phase 0 quant + local_grid_barrier.
// Leaves this SM's base scatter offsets in smem.slots[0..E_glob*4) for exec_2sm_phase_a3.
template <typename SmemT>
__device__ __forceinline__ void exec_2sm_phase_a12(
    SmemT& smem,
    const MegaMoeParams& p,
    uint32_t slot,
    uint32_t tid) {
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = ep * E_local;
  const uint32_t gtid = blockIdx.x * kNumThreads2Sm + tid;
  const uint32_t total_threads = gridDim.x * kNumThreads2Sm;
  const uint32_t total_local_slots = p.T_local * p.K;
  const uint32_t need_blks = (total_local_slots == 0u) ? 1u : div_ceil_u32(total_local_slots, kNumThreads2Sm);
  const uint32_t active_blks = (need_blks < gridDim.x) ? need_blks : gridDim.x;
  if (blockIdx.x < active_blks) {
    const int32_t base_off = (ep == 1u) ? static_cast<int32_t>(p.expert_offset) : 0;
    const bool ids_i64 = (p.flags & 1u) != 0u;
    const bool has_pad = (p.flags & 4u) != 0u;
    const bool pad_i32 = (p.flags & 8u) != 0u;
    const uint64_t my_symm_base = p.peer_bases[rank];
    uint64_t* const my_send_cnt =
        reinterpret_cast<uint64_t*>(my_symm_base + p.pull_send_cnt_off) + size_t(slot) * size_t(E_glob);
    uint32_t* const smem_ecnt = reinterpret_cast<uint32_t*>(smem.slots);

    for (uint32_t ge = tid; ge < E_glob; ge += kNumThreads2Sm) {
      smem_ecnt[ge] = 0u;
    }
    __syncthreads();
    for (uint32_t s = gtid; s < total_local_slots; s += total_threads) {
      uint32_t ge;
      if (read_valid_ge_2sm(p, s, base_off, E_glob, ids_i64, has_pad, pad_i32, ge)) {
        atomicAdd_block(&smem_ecnt[ge], 1u);
      }
    }
    __syncthreads();

    for (uint32_t ge = tid; ge < E_glob; ge += kNumThreads2Sm) {
      const uint32_t cnt = smem_ecnt[ge];
      const uint64_t send_v = (1ull << 32) | uint64_t(cnt);
      const uint64_t old = atomic_add_relaxed_gpu_u64(my_send_cnt + ge, send_v);
      smem_ecnt[ge] = static_cast<uint32_t>(old);
      if (static_cast<uint32_t>(old >> 32) == active_blks - 1u) {
        const uint32_t total_c = static_cast<uint32_t>(old) + cnt;
        const uint32_t dst_r = (ep == 1u) ? 0u : (ge / E_local);
        const uint32_t dst_le = ge - dst_r * E_local;
        const uint64_t status = (1ull << 32) | uint64_t(total_c);
        uint64_t* const peer_rc =
            reinterpret_cast<uint64_t*>(p.peer_bases[dst_r] + p.pull_recv_cnt_off) +
            size_t(slot) * size_t(E_glob) + size_t(dst_le) * size_t(ep) + rank;
        uint64_t* const peer_rcs =
            reinterpret_cast<uint64_t*>(p.peer_bases[dst_r] + p.pull_recv_cnt_sum_off) +
            size_t(slot) * size_t(E_local) + dst_le;
        if (ep > 1u) {
          st_relaxed_sys_u64(peer_rc, status);
          red_add_relaxed_sys_u64(peer_rcs, status);
        } else {
          st_relaxed_gpu_u64(peer_rc, status);
          red_add_relaxed_gpu_u64(peer_rcs, status);
        }
      }
    }
  }
}

// Phase A3 (runs AFTER Phase 0 + fence_acq_rel_sys + local_grid_barrier):
// scatter (token*K + k + 1) to owner ranks' pull_src_idx using smem_ecnt preserved from Phase A1+A2.
template <typename SmemT>
__device__ __forceinline__ void exec_2sm_phase_a3(
    SmemT& smem,
    const MegaMoeParams& p,
    uint32_t slot,
    uint32_t tid) {
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = ep * E_local;
  const uint32_t gtid = blockIdx.x * kNumThreads2Sm + tid;
  const uint32_t total_threads = gridDim.x * kNumThreads2Sm;
  const uint32_t total_local_slots = p.T_local * p.K;
  const uint32_t need_blks = (total_local_slots == 0u) ? 1u : div_ceil_u32(total_local_slots, kNumThreads2Sm);
  const uint32_t active_blks = (need_blks < gridDim.x) ? need_blks : gridDim.x;
  if (blockIdx.x < active_blks) {
    if (ep > 1u) {
      fence_acq_rel_sys();
    } else {
      fence_acq_rel_gpu();
    }
    const int32_t base_off = (ep == 1u) ? static_cast<int32_t>(p.expert_offset) : 0;
    const bool ids_i64 = (p.flags & 1u) != 0u;
    const bool has_pad = (p.flags & 4u) != 0u;
    const bool pad_i32 = (p.flags & 8u) != 0u;
    uint32_t* const smem_ecnt = reinterpret_cast<uint32_t*>(smem.slots);
    const size_t src_slot_base_elems = size_t(slot) * size_t(E_glob) * size_t(p.pull_src_stride);

    for (uint32_t s = gtid; s < total_local_slots; s += total_threads) {
      uint32_t ge;
      if (read_valid_ge_2sm(p, s, base_off, E_glob, ids_i64, has_pad, pad_i32, ge)) {
        const uint32_t dst_slot = atomicAdd_block(&smem_ecnt[ge], 1u);
        const uint32_t dst_r = (ep == 1u) ? 0u : (ge / E_local);
        const uint32_t dst_le = ge - dst_r * E_local;
        uint32_t* const dst_ptr =
            reinterpret_cast<uint32_t*>(p.peer_bases[dst_r] + p.pull_src_idx_off) +
            src_slot_base_elems + (size_t(dst_le) * size_t(ep) + rank) * size_t(p.pull_src_stride) + dst_slot;
        if (ep > 1u) {
          st_relaxed_sys_u32(dst_ptr, s + 1u);
        } else {
          st_relaxed_gpu_u32(dst_ptr, s + 1u);
        }
      }
    }
    __syncthreads();
  }
}

template <uint32_t kBlockN, bool kCanSwitch = false, typename SmemT>
__device__ __forceinline__ bool exec_2sm_warp_tma(
    SmemT& smem,
    const CUtensorMap& tmap_w13,
    const CUtensorMap& tmap_w2,
    const SfTmaMaps& sf_maps,
    const MegaMoeParams& p,
    uint32_t cta_rank) {
  using Cfg = Smem2SmCfg<kBlockN, SmemT>;
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;
  const uint32_t num_fc1_k128 = H >> 7;
  const uint32_t num_h_tiles = H >> 7;
  const uint32_t num_fc2_stages = I_local >> 7;
  const uint64_t policy_evict_first = make_evict_first_policy();
  const uint64_t policy_evict_normal = make_evict_normal_policy();
  constexpr uint32_t kWeightPairTx = kWeightBoxTx + kAtomBytes;
  Ring<Cfg::kStages> ring;
  Ring<kInfoDepth2Sm> iring;
  uint32_t total_st = 0u;

  while (true) {
    mbar_wait_parity_cluster(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm inf = smem.info[iring.stage];
    if (cta_rank == 1u) fence_proxy_async_shared();
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    if ((n_fc1 | n_fc2) == 0u) {
      if constexpr (kCanSwitch) {
        if (inf.k_end != 0u) {
#pragma unroll
          for (uint32_t i = 0u; i < Cfg::kStages; ++i) {
            if (i < total_st) {
              const uint32_t exp_p = (i < ring.stage) ? ring.phase : (ring.phase ^ 1u);
              mbar_wait_parity_cluster(&smem.empty[i], exp_p);
            }
          }
          return true;
        }
      }
      return false;
    }

    const uint32_t e = inf.e;
    const uint32_t tile = inf.tile;
    const uint32_t k_end = inf.k_end;
    const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
    iring.advance();

    const bool is_fc1 = (n_fc1 > 0u);
    const uint32_t mt0 = 2u * tile;
    const uint32_t n_blk =
        is_fc1 ? (mt0 + cta_rank) : ((cta_rank == 0u || (mt0 + 1u) >= num_h_tiles) ? mt0 : (mt0 + 1u));
    const int32_t y_w = static_cast<int32_t>(is_fc1 ? (e * 2u * I_local + n_blk * 128u) : (e * H + n_blk * 128u));
    const int32_t x_sf = static_cast<int32_t>(n_blk * 128u);
    const int32_t y_sf_base = static_cast<int32_t>(e * (is_fc1 ? num_fc1_k128 : num_fc2_stages));
    const CUtensorMap* const tmap_w = is_fc1 ? &tmap_w13 : &tmap_w2;
    const CUtensorMap* const tmap_wsf = is_fc1 ? &sf_maps.w13 : &sf_maps.w2;

    for (uint32_t st = 0u; st < k_end; ++st) {
      mbar_wait_parity_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
      uint64_t* const bar = &smem.full[ring.stage];
      const int32_t x_coord = static_cast<int32_t>(st << 7);
      const int32_t y_sf = y_sf_base + static_cast<int32_t>(st);
      if (cta_rank == 0u) {
        mbar_arrive_expect_tx_local_cluster(bar, kWeightPairTx);
        tma_load_2d_hint(to_shared(Cfg::a(smem, ring.stage)), tmap_w, x_coord, y_w, bar, policy);
        tma_load_2d_hint(to_shared(Cfg::sfa(smem, ring.stage)), tmap_wsf, x_sf, y_sf, bar, policy);
      } else {
        const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
        mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, kWeightPairTx);
        tma_load_2d_hint_2cta(to_shared(Cfg::a(smem, ring.stage)), tmap_w, x_coord, y_w, bar0, policy);
        tma_load_2d_hint_2cta(to_shared(Cfg::sfa(smem, ring.stage)), tmap_wsf, x_sf, y_sf, bar0, policy);
      }
      ring.advance();
      if constexpr (kCanSwitch) ++total_st;
    }
  }
}

template <uint32_t kBlockN, uint32_t kSwitchToBn = 0u, typename SmemT>
__device__ __forceinline__ void exec_2sm_warp_sched(
    SmemT& smem,
    const MegaMoeParams& p,
    uint4 reg_cnt,
    const uint64_t* __restrict__ my_recv_cnt_sum,
    bool use_lpt,
    uint32_t num_clusters,
    uint32_t lane_id,
    uint32_t switch_v = 0xFFFFFFFFu) {
  constexpr bool kCanSwitch = (kSwitchToBn != 0u);
  const uint32_t E_local = p.E_local;
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;
  const uint32_t num_m128 = I_local >> 7;
  const uint32_t num_fc1_k128 = H >> 7;
  const uint32_t num_h_tiles = H >> 7;
  const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
  const uint32_t num_fc2_stages = num_m128;
  uint32_t* const claim1_ptr = p.counters + 7u * p.act_ring_blocks;
  uint32_t* const claim2_ptr = claim1_ptr + 2u;

  uint32_t lpt_nv0 = 0u, lpt_nv1 = 0u, lpt_nv2 = 0u, lpt_nv3 = 0u;
  uint32_t lane_nv_sum = 0u;
  uint32_t lpt_lane_v0 = 0u;
  uint32_t num_v = 0u;
  if (use_lpt) {
    auto nv_of = [](uint32_t key) -> uint32_t {
      const uint32_t c = key >> 7;
      return (c > 0u) ? div_ceil_u32(c, kBlockN) : 0u;
    };
    lpt_nv0 = nv_of(reg_cnt.x);
    lpt_nv1 = nv_of(reg_cnt.y);
    lpt_nv2 = nv_of(reg_cnt.z);
    lpt_nv3 = nv_of(reg_cnt.w);
    lane_nv_sum = lpt_nv0 + lpt_nv1 + lpt_nv2 + lpt_nv3;
    uint32_t inc_nv = lane_nv_sum;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, inc_nv, off);
      if (lane_id >= off) inc_nv += up;
    }
    lpt_lane_v0 = inc_nv - lane_nv_sum;
    num_v = __shfl_sync(0xFFFFFFFFu, inc_nv, 31);
  } else {
    auto add_grp = [&](uint32_t g, uint32_t val) {
      const uint32_t le = g * 32u + lane_id;
      const uint32_t c = (le < E_local) ? val : 0u;
      if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
    };
    add_grp(0u, reg_cnt.x);
    add_grp(1u, reg_cnt.y);
    add_grp(2u, reg_cnt.z);
    add_grp(3u, reg_cnt.w);
    for (uint32_t le = 128u + lane_id; le < E_local; le += 32u) {
      const uint32_t c = static_cast<uint32_t>(my_recv_cnt_sum[le]);
      if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
    }
    num_v = __reduce_add_sync(0xFFFFFFFFu, lane_nv_sum);
  }

  Ring<kInfoDepth2Sm> iring;
  uint32_t infos_sent = 0u;
  bool switched = !(kCanSwitch && switch_v < num_v);
  const uint32_t tot_fc1 = num_v * num_m128;
  const uint32_t tot_fc2 = num_v * num_fc2_items;
  const uint32_t sw_c1_thr = (kCanSwitch && switch_v < num_v) ? (switch_v * num_m128) : 0xFFFFFFFFu;
  const uint32_t sw_c2_thr = (kCanSwitch && switch_v < num_v) ? (switch_v * num_fc2_items) : 0xFFFFFFFFu;
  const uint32_t lead_v = div_ceil_u32(num_clusters, num_fc2_items) + 1u;
  const uint32_t warmup_fc1 = div_ceil_u32(lead_v * num_m128, num_clusters) + 1u;
  const uint32_t max_overshoot_v = div_ceil_u32(num_clusters, num_m128) + 2u;
  const uint32_t ring_cap_v =
      (p.act_ring_blocks > max_overshoot_v) ? (p.act_ring_blocks - max_overshoot_v) : 0u;
  int32_t bres = -static_cast<int32_t>(warmup_fc1 * num_fc2_items);
  bool fc1_done = (tot_fc1 == 0u);
  bool fc2_done = (tot_fc2 == 0u);

  auto publish_info_ready = [&](const Info2Sm& val) {
    smem.info[iring.stage] = val;
    const uint4 val4 = *reinterpret_cast<const uint4*>(&val);
    uint4* dst4 = reinterpret_cast<uint4*>(&smem.info[iring.stage]);
    mbar_arrive_cta0(&smem.info_full[iring.stage], 0u);
    mbar_arrive_expect_tx_cluster_relaxed(&smem.info_full[iring.stage], 1u, sizeof(Info2Sm));
    st_async_cluster_u4(dst4, 1u, val4, &smem.info_full[iring.stage]);
  };
  auto claim_item = [](uint32_t* ptr, uint32_t tot, uint32_t stride, uint32_t& out_v, uint32_t& out_tile) {
    const uint32_t c = atomic_add_relaxed_gpu(ptr, 1u);
    if (c < tot) {
      out_v = c / stride;
      out_tile = c - out_v * stride;
      return true;
    }
    return false;
  };

  while (true) {
    uint32_t mode = 2u;  // 0=FC2, 1=FC1, 2=DONE, 3=SWITCH
    uint32_t v = 0u;
    uint32_t tile = 0u;
    if (lane_id == 0u) {
      mbar_wait_parity_cluster(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      bool do_switch = false;
      if constexpr (kCanSwitch) {
        if (!switched) {
          const uint32_t c1_now = load_relaxed_u32(claim1_ptr);
          const uint32_t c2_now = load_relaxed_u32(claim2_ptr);
          if (c1_now >= sw_c1_thr && c2_now >= sw_c2_thr && (c1_now < tot_fc1 || c2_now < tot_fc2)) {
            mode = 3u;
            do_switch = true;
          }
        }
      }
      if (!do_switch) {
        while (true) {
          bool want_fc1 = false;
          if (!fc1_done && !fc2_done) {
            const uint32_t c1 = load_relaxed_u32(claim1_ptr);
            const uint32_t c2 = load_relaxed_u32(claim2_ptr);
            const uint32_t v1 = c1 / num_m128;
            const uint32_t v2 = c2 / num_fc2_items;
            if (v1 >= v2 + ring_cap_v) {
              want_fc1 = false;
            } else if (bres < 0) {
              want_fc1 = true;
            } else {
              const bool has_lead = (c1 >= tot_fc1) || (v1 >= v2 + lead_v);
              want_fc1 = !has_lead;
            }
          } else if (!fc1_done) {
            want_fc1 = true;
          } else if (!fc2_done) {
            want_fc1 = false;
          } else {
            mode = 2u;
            break;
          }

          if (want_fc1) {
            if (claim_item(claim1_ptr, tot_fc1, num_m128, v, tile)) {
              mode = 1u;
              bres += static_cast<int32_t>(num_fc2_items);
              break;
            }
            fc1_done = true;
          } else {
            if (claim_item(claim2_ptr, tot_fc2, num_fc2_items, v, tile)) {
              mode = 0u;
              bres -= static_cast<int32_t>(num_m128);
              break;
            }
            fc2_done = true;
          }
        }
        if (mode == 0u) {
          const uint32_t req_c1 = (v + 1u) * num_m128;
          while (load_relaxed_u32(claim1_ptr) < req_c1) {
            nanosleep_ns(64u);
          }
        }
      }
    }
    mode = __shfl_sync(0xFFFFFFFFu, mode, 0);
    if constexpr (kCanSwitch) {
      if (mode == 3u) {
        if (lane_id == 0u) {
          Info2Sm sw_val{};
          sw_val.k_end = 1u;
          publish_info_ready(sw_val);
#pragma unroll
          for (uint32_t i = 0u; i < kInfoDepth2Sm; ++i) {
            if (i < infos_sent) {
              const uint32_t exp_p = (i < iring.stage) ? iring.phase : (iring.phase ^ 1u);
              mbar_wait_parity_cluster(&smem.info_empty[i], exp_p);
            }
          }
        }
        using PrevCfg = Smem2SmCfg<kBlockN, SmemT>;
        using NextCfg = Smem2SmCfg<kSwitchToBn, SmemT>;
        sync_cluster_reinit_compute_2sm<PrevCfg, NextCfg>(smem, 0u, WARP_SCHED, lane_id);
        iring = Ring<kInfoDepth2Sm>{};
        infos_sent = 0u;
        switched = true;
        continue;
      }
    }
    if (mode == 2u) {
      if (lane_id == 0u) {
        Info2Sm end_val{};
        publish_info_ready(end_val);
      }
      break;
    }
    v = __shfl_sync(0xFFFFFFFFu, v, 0);
    tile = __shfl_sync(0xFFFFFFFFu, tile, 0);
    const bool pick_fc1 = (mode == 1u);

    // Resolve v -> (e, n_tok, reused) in registers (1-ballot O(1) lookup for E_local<=128)!
    uint32_t res_e = 0u;
    uint32_t res_n_tok = 0u;
    uint32_t res_reused = 0u;
    if (use_lpt) {
      const bool is_owner = (lane_nv_sum > 0u) && (v >= lpt_lane_v0) && (v < lpt_lane_v0 + lane_nv_sum);
      const uint32_t omask = __ballot_sync(0xFFFFFFFFu, is_owner);
      const uint32_t olane = static_cast<uint32_t>(__ffs(static_cast<int>(omask)) - 1);
      uint32_t own_e = 0u;
      uint32_t own_valid_n = 0u;
      uint32_t own_reused = 0u;
      if (is_owner) {
        uint32_t rel = v - lpt_lane_v0;
        uint32_t key = reg_cnt.w;
        uint32_t nv = lpt_nv3;
        if (rel < lpt_nv0) {
          key = reg_cnt.x;
          nv = lpt_nv0;
        } else if (rel < lpt_nv0 + lpt_nv1) {
          rel -= lpt_nv0;
          key = reg_cnt.y;
          nv = lpt_nv1;
        } else if (rel < lpt_nv0 + lpt_nv1 + lpt_nv2) {
          rel -= (lpt_nv0 + lpt_nv1);
          key = reg_cnt.z;
          nv = lpt_nv2;
        } else {
          rel -= (lpt_nv0 + lpt_nv1 + lpt_nv2);
        }
        const uint32_t c = key >> 7;
        const uint32_t blk_stride = balanced_blk_stride(c, nv, kBlockN);
        const uint32_t rem = (c > rel * blk_stride) ? (c - rel * blk_stride) : 0u;
        own_e = 127u - (key & 127u);
        own_valid_n = (rem < blk_stride) ? rem : blk_stride;
        own_reused = (nv > 1u) ? 1u : 0u;
      }
      res_e = __shfl_sync(0xFFFFFFFFu, own_e, olane);
      res_n_tok = __shfl_sync(0xFFFFFFFFu, own_valid_n, olane);
      res_reused = __shfl_sync(0xFFFFFFFFu, own_reused, olane);
    } else {
      uint32_t blk_off = 0u;
      for (uint32_t g = 0u; g * 32u < E_local; ++g) {
        const uint32_t le = g * 32u + lane_id;
        const uint32_t c =
            (g < 4u) ? select_reg4(reg_cnt, g) : ((le < E_local) ? static_cast<uint32_t>(my_recv_cnt_sum[le]) : 0u);
        const uint32_t nv = (c > 0u) ? div_ceil_u32(c, kBlockN) : 0u;
        uint32_t inc_nv = nv;
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
          const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, inc_nv, off);
          if (lane_id >= off) inc_nv += up;
        }
        const uint32_t lane_v0 = blk_off + inc_nv - nv;
        const bool is_owner = (le < E_local) && (nv > 0u) && (v >= lane_v0) && (v < lane_v0 + nv);
        const uint32_t omask = __ballot_sync(0xFFFFFFFFu, is_owner);
        if (omask != 0u) {
          const uint32_t olane = static_cast<uint32_t>(__ffs(static_cast<int>(omask)) - 1);
          const uint32_t local_blk = v - lane_v0;
          const uint32_t blk_stride = balanced_blk_stride(c, nv, kBlockN);
          const uint32_t rem = (c > local_blk * blk_stride) ? (c - local_blk * blk_stride) : 0u;
          const uint32_t valid_n = (rem < blk_stride) ? rem : blk_stride;
          res_e = __shfl_sync(0xFFFFFFFFu, le, olane);
          res_n_tok = __shfl_sync(0xFFFFFFFFu, valid_n, olane);
          res_reused = __shfl_sync(0xFFFFFFFFu, (nv > 1u) ? 1u : 0u, olane);
          break;
        }
        blk_off += __shfl_sync(0xFFFFFFFFu, inc_nv, 31);
      }
    }

    if (lane_id == 0u) {
      Info2Sm val{};
      val.v = v;
      val.tile = static_cast<uint16_t>(tile);
      val.e = static_cast<uint16_t>(res_e);
      val.k_end = static_cast<uint16_t>(pick_fc1 ? num_fc1_k128 : num_fc2_stages);
      val.w_reused = static_cast<uint8_t>(res_reused);
      val.n_fc1 = pick_fc1 ? static_cast<uint8_t>(res_n_tok) : 0u;
      val.n_fc2 = pick_fc1 ? 0u : static_cast<uint8_t>(res_n_tok);
      publish_info_ready(val);
      iring.advance();
      if constexpr (kCanSwitch) ++infos_sent;
    }
  }
}

template <uint32_t kBlockN, uint32_t kMapBlockN, uint32_t kRingBn = kBlockN, typename SmemT>
__device__ __forceinline__ bool exec_2sm_warp_sf(
    SmemT& smem,
    const CUtensorMap& tmap_x,
    const CUtensorMap& tmap_act,
    const PartialTmaMaps<kMapBlockN>& partial_maps,
    const SfTmaMaps& sf_maps,
    const MegaMoeParams& p,
    uint32_t cta_rank) {
  using Cfg = Smem2SmCfg<kBlockN, SmemT>;
  const uint32_t ring_blocks = p.act_ring_blocks;
  const uint32_t num_fc1_k128 = p.H >> 7;
  const uint32_t num_fc2_stages = p.I_local >> 7;
  const uint32_t num_fc2_items = ((p.H >> 7) + 1u) >> 1;
  uint32_t* const l2_full_mask = p.counters;
  uint32_t* const l2_empty = p.counters + 4u * ring_blocks;
  uint32_t* const l1_full = p.counters + 5u * ring_blocks;
  Ring<Cfg::kStages> ring;
  Ring<kInfoDepth2Sm> iring;

  while (true) {
    mbar_wait_parity_cluster(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm inf = smem.info[iring.stage];
    if (cta_rank == 1u) fence_proxy_async_shared();
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    const uint32_t n_tok = n_fc1 | n_fc2;
    if (n_tok == 0u) return (inf.k_end != 0u);

    const uint32_t v = inf.v;
    const uint32_t k_end = inf.k_end;
    const uint32_t eff_n = (n_tok + 15u) & ~15u;
    const uint32_t half_n = eff_n >> 1;
    const uint32_t b_row_off = (cta_rank == 0u) ? 0u : half_n;
    const uint32_t b_tx_bytes = half_n * 128u;
    constexpr uint32_t sfb_tx = Cfg::kSfbAtoms * kAtomBytes;
    const uint32_t act_pair_tx = b_tx_bytes + sfb_tx;
    const uint32_t ring_v = v % ring_blocks;
    const uint32_t gen_v = v / ring_blocks;
    const int32_t b_row = static_cast<int32_t>(ring_v * kRingBn + b_row_off);
    iring.advance();

    auto issue_act_stage = [&](uint32_t st, const CUtensorMap* tmap_b, const CUtensorMap* tmap_sfb, int32_t sf_y) {
      mbar_wait_parity_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
      uint64_t* const bar = &smem.full[ring.stage];
      const int32_t x_coord = static_cast<int32_t>(st << 7);
      if (cta_rank == 0u) {
        mbar_arrive_expect_tx_local_cluster(bar, act_pair_tx);
        tma_load_2d(to_shared(Cfg::b(smem, ring.stage)), tmap_b, x_coord, b_row, bar);
        tma_load_2d(to_shared(Cfg::sfb(smem, ring.stage)), tmap_sfb, 0, sf_y, bar);
      } else {
        const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
        mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, act_pair_tx);
        tma_load_2d_2cta(to_shared(Cfg::b(smem, ring.stage)), tmap_b, x_coord, b_row, bar0);
        tma_load_2d_2cta(to_shared(Cfg::sfb(smem, ring.stage)), tmap_sfb, 0, sf_y, bar0);
      }
      ring.advance();
    };

    if (n_fc1 > 0u) {
      const uint32_t need_l1 = (gen_v + 1u) * kRingBn;
      while (load_acquire_u32(l1_full + ring_v) < need_l1) {
        nanosleep_ns(64u);
      }
      fence_proxy_async_global();

      const CUtensorMap* const tmap_b =
          (half_n == kMapBlockN / 2u) ? &tmap_x : &partial_maps.x[(half_n >> 3) - 1u];
      const int32_t sf_y_base = static_cast<int32_t>(ring_v * num_fc1_k128);
      for (uint32_t st = 0u; st < k_end; ++st) {
        issue_act_stage(st, tmap_b, &sf_maps.x, sf_y_base + static_cast<int32_t>(st));
      }
    } else {
      const CUtensorMap* const tmap_b =
          (half_n == kMapBlockN / 2u) ? &tmap_act : &partial_maps.act[(half_n >> 3) - 1u];
      const int32_t sf_y_base = static_cast<int32_t>(ring_v * num_fc2_stages);
      // Wait for prior generation's FC2 tiles on `ring_v` to drain before polling the 1-bit parity mask.
      if (gen_v > 0u) {
        const uint32_t need_empty = gen_v * num_fc2_items;
        while (load_acquire_u32(l2_empty + ring_v) < need_empty) {
          nanosleep_ns(64u);
        }
      }
      const uint32_t expected_mask = (gen_v & 1u) ? 0u : ~0u;
      uint32_t cur_w = 0xFFFFFFFFu;
      uint32_t pend = ~0u;

      for (uint32_t st = 0u; st < k_end; ++st) {
        const uint32_t w_idx = st >> 4;
        const uint32_t bit_mask = 3u << ((st & 15u) << 1);
        if (w_idx != cur_w || (pend & bit_mask)) {
          const uint32_t* const mptr = l2_full_mask + size_t(ring_v) * 4u + w_idx;
          pend = load_acquire_u32(mptr) ^ expected_mask;
          while (pend & bit_mask) {
            nanosleep_ns(64u);
            pend = load_acquire_u32(mptr) ^ expected_mask;
          }
          cur_w = w_idx;
          fence_proxy_async_global();
        }
        issue_act_stage(st, tmap_b, &sf_maps.act, sf_y_base + static_cast<int32_t>(st));
      }
    }
  }
}

template <uint32_t kBlockN, bool kCanSwitch = false, typename SmemT>
__device__ __forceinline__ bool exec_2sm_warp_mma(SmemT& smem, uint32_t tmem_base) {
  using Cfg = Smem2SmCfg<kBlockN, SmemT>;
  Ring<Cfg::kStages> ring;
  Ring<kInfoDepth2Sm> iring;
  Ring<Cfg::kAccStages> acc;
  uint32_t sf_slot = 0u;
  uint32_t tiles_done = 0u;

  TCGen05::MxInstrDesc idesc{};
  idesc.a_format = 5u;
  idesc.b_format = 0u;
  idesc.n_dim = kBlockN >> 3;
  idesc.scale_format = 1u;
  idesc.m_dim = 256u >> 4;  // M = 256 for cta_group::2!

  while (true) {
    mbar_wait_parity_cluster(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm& inf = smem.info[iring.stage];
    const uint32_t n_tok = inf.n_fc1 | inf.n_fc2;
    if (n_tok == 0u) {
      if constexpr (kCanSwitch) {
        if (inf.k_end != 0u) {
#pragma unroll
          for (uint32_t i = 0u; i < Cfg::kAccStages; ++i) {
            if (i < tiles_done) {
              const uint32_t exp_p = (i < acc.stage) ? acc.phase : (acc.phase ^ 1u);
              mbar_wait_parity_cluster(&smem.tmem_empty[i], exp_p);
            }
          }
          return true;
        }
      }
      return false;
    }
    const uint32_t k_end = inf.k_end;
    const uint32_t eff_n = (n_tok + 15u) & ~15u;
    const auto id_n = idesc.with_n_dim(eff_n >> 3);

    mbar_wait_parity_cluster(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
    TCGen05::fence_after_thread_sync();
    const uint32_t taddr_d = tmem_base + acc.stage * kBlockN;

    for (uint32_t st = 0u; st < k_end; ++st) {
      mbar_wait_parity_cluster(&smem.full[ring.stage], ring.phase);
      TCGen05::fence_after_thread_sync();
      const uint32_t sf_idx = (Cfg::kSfTmemSlots == Cfg::kStages) ? ring.stage : sf_slot;
      sf_slot ^= 1u;
      const uint32_t sf_col = tmem_base + Cfg::kSfCol + sf_idx * Cfg::kSfColsPerSlot;
      tcgen05_cp_32x128b_warpx4_2sm(sf_col + 0u, TCGen05::make_desc_sf_chunk(Cfg::sfa(smem, ring.stage)).bits);
      tcgen05_cp_32x128b_warpx4_2sm(
          sf_col + Cfg::kSfbColOff, TCGen05::make_desc_sf_chunk(Cfg::sfb(smem, ring.stage)).bits);
      if constexpr (Cfg::kSfbAtoms == 2u) {
        if (n_tok > 128u) {
          tcgen05_cp_32x128b_warpx4_2sm(
              sf_col + Cfg::kSfbColOff + 4u, TCGen05::make_desc_sf_chunk(Cfg::sfb(smem, ring.stage) + kAtomBytes).bits);
        }
      }
      const auto a0 = TCGen05::make_desc_kmajor_sw128(Cfg::a(smem, ring.stage));
      const auto b0 = TCGen05::make_desc_kmajor_sw128(Cfg::b(smem, ring.stage));
#pragma unroll
      for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const uint32_t id = id_n.with_sf_id(kk).bits;
        const uint32_t accum = (st | kk) != 0u;
        tcgen05_mma_mxf8f6f4_ss_2sm(
            taddr_d,
            a0.advance_bytes(kk * 32u).bits,
            b0.advance_bytes(kk * 32u).bits,
            id,
            sf_col + 0u,
            sf_col + Cfg::kSfbColOff,
            accum);
      }
      tcgen05_commit_2sm_mcast(&smem.empty[ring.stage], 0x3u);
      ring.advance();
    }

    mbar_arrive_cta0(&smem.info_empty[iring.stage], 0u);
    iring.advance();
    tcgen05_commit_2sm_mcast(&smem.tmem_full[acc.stage], 0x3u);
    acc.advance();
    if constexpr (kCanSwitch) ++tiles_done;
  }
}

template <bool kActSitu, uint32_t kSfbRowAtoms, typename SmemT>
__device__ __forceinline__ bool exec_2sm_epilogue(
    SmemT& smem,
    const CUtensorMap& tmap_act_store,
    const CUtensorMap& tmap_act_store32,
    const MegaMoeParams& p,
    uint32_t tmem_base,
    uint32_t slot,
    uint32_t cta_rank,
    uint32_t epi_warp,
    uint32_t lane_id,
    uint32_t block_n,
    uint32_t tmem_bn,
    uint32_t acc_stages) {
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;
  const uint32_t ring_blocks = p.act_ring_blocks;
  const uint32_t num_h_tiles = H >> 7;
  const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
  const uint32_t num_fc2_stages = I_local >> 7;
  uint32_t* const l2_full_mask = p.counters;
  uint32_t* const l2_empty = p.counters + 4u * ring_blocks;
  uint32_t* const l1_full = p.counters + 5u * ring_blocks;
  uint32_t* const l1_empty = p.counters + 6u * ring_blocks;

  const uint32_t wg = epi_warp >> 2;
  const uint32_t q = epi_warp & 3u;
  auto bar_sync_wg = [&]() {
    if (wg == 0u) {
      bar_sync(kBarEpiWg0, 128u);
    } else {
      bar_sync(kBarEpiWg1, 128u);
    }
  };
  const bool has_lb = (p.flags & 32u) != 0u;
  const bool is_beta4 = (p.inv_beta == 0.25f);
  uint32_t acc_stage = 0u;
  uint32_t acc_phase = 0u;
  Ring<kInfoDepth2Sm> iring;

  // Shared 16x256b + STSM lane constants
  const uint32_t k_pair = lane_id & 3u;
  const uint32_t stsm_row16 = lane_id & 15u;
  const uint32_t stsm_row8 = lane_id & 7u;
  const uint32_t stsm_col16_sw = (q ^ ((stsm_row16 >> 1) & 3u)) << 4;

  // FC1 STG.128 (compact) & FC2 STSM + 128B-swizzled reduce constants
  const uint32_t fc2_stsm_c8_sw = (q * 4u + (lane_id >> 3)) ^ stsm_row8;
  const uint32_t wg_tid = q * 32u + lane_id;
  const uint32_t epi_tid = epi_warp * 32u + lane_id;
  const uint32_t act_r32 = wg_tid >> 2;
  const uint32_t act_c16 = wg_tid & 3u;
  const uint32_t act_c16_sw = (act_c16 ^ ((act_r32 >> 1) & 3u)) << 4;
  const uint32_t col_v8 = wg_tid & 15u;
  const uint32_t row_off = wg_tid >> 4;
  const uint32_t fc2_ld_c8_sw = col_v8 ^ row_off;
  const uint32_t my_rank = p.ep_rank;
  const uint64_t comb_slot_off =
      p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
  if constexpr (SmemT::kEpiBufs == 1u) {
    (void)tmap_act_store;
    (void)tmap_act_store32;
  }

  auto release_tmem = [&]() {
    TCGen05::fence_before_thread_sync();
    __syncwarp();
    if (lane_id == 0u) mbar_arrive_cta0(&smem.tmem_empty[acc_stage], cta_rank);
  };

  while (true) {
    mbar_wait_parity_cluster(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm inf = smem.info[iring.stage];
    if (cta_rank == 1u) fence_proxy_async_shared();
    const uint32_t v = inf.v;
    const uint32_t tile = inf.tile;
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    if ((n_fc1 | n_fc2) == 0u) return (inf.k_end != 0u);

    bar_sync(kBarEpiAll, 256u);
    if (epi_warp == 0u && lane_id == 0u) {
      mbar_arrive_cta0(&smem.info_empty[iring.stage], cta_rank);
    }
    iring.advance();

    const uint32_t ring_v = v % ring_blocks;
    const uint32_t gen_v = v / ring_blocks;
    if (n_fc1 > 0u) {
      // ---- FC1 Epilogue: zero-bar_sync(256) balanced 32-row + optional 16-row tail ----
      const uint32_t n_tok = n_fc1;
      mbar_wait_parity_cluster(&smem.tmem_full[acc_stage], acc_phase);
      TCGen05::fence_after_thread_sync();
      if (gen_v > 0u) {
        if (epi_warp == 0u && elect_one_lane()) {
          const uint32_t need_empty = gen_v * num_fc2_items;
          while (load_acquire_u32(l2_empty + ring_v) < need_empty) {
            nanosleep_ns(64u);
          }
        }
        bar_sync(kBarEpiAll, 256u);
      }
      if (cta_rank == 0u && epi_warp == 0u && elect_one_lane()) {
        red_async_release_add(l1_empty + ring_v, 1u);
      }
      const uint32_t taddr = tmem_base + acc_stage * tmem_bn + ((q * 32u) << 16);
      const uint32_t out_ch_base = tile * 128u + cta_rank * 64u;
      const uint32_t ring_row_base = ring_v * block_n;
      uint8_t* const act_sf_k =
          p.act_sf + (size_t(ring_v) * size_t(num_fc2_stages) + size_t(tile)) * (kSfbRowAtoms * kAtomBytes);

      const float act_scale = has_lb ? (p.half_beta * p.linear_beta) : p.half_beta;
      const uint32_t n_subs = div_ceil_u32(n_tok, 16u);
      const uint32_t even_32 = (n_subs >> 1) & ~1u;
      const uint32_t rem_subs = n_subs - (even_32 << 1);  // in {0, 1, 2, 3}
      // Balance rem_subs==3 (e.g. bn=240: 15x16) as WG0=4x32, WG1=3x32 + 1x16 with ZERO bar_sync(256)!
      const uint32_t my_n32_end = even_32 + ((rem_subs == 3u) ? 1u : 0u);
      const bool my_has_16 = (rem_subs == 2u) || (rem_subs == 1u && wg == 0u) || (rem_subs == 3u && wg == 1u);
      const uint32_t my_sub16 = (rem_subs == 2u) ? ((even_32 << 1) + wg) : (n_subs - 1u);
      uint32_t tbuf = 0u;
      uint32_t tma_issued = 0u;

      if (wg >= my_n32_end && !my_has_16) release_tmem();

      auto eval_atom = [&](uint32_t nb,
                           const float* rh,
                           const float* rl,
                           float2& yh,
                           float2& yl,
                           __nv_bfloat162& am_out) {
        const uint32_t tok0 = nb + (k_pair << 1);
        const bool v0 = (tok0 < n_tok);
        const bool v1 = (tok0 + 1u < n_tok);
        if constexpr (kActSitu) {
          float2 ah = eval_situ_pair_fast(
              rh[0], rh[1], rh[2], rh[3], act_scale, p.inv_beta, p.inv_linear_beta, has_lb, is_beta4);
          float2 al = eval_situ_pair_fast(
              rl[0], rl[1], rl[2], rl[3], act_scale, p.inv_beta, p.inv_linear_beta, has_lb, is_beta4);
          yh = make_float2(v0 ? ah.x : 0.0f, v1 ? ah.y : 0.0f);
          yl = make_float2(v0 ? al.x : 0.0f, v1 ? al.y : 0.0f);
        } else {
          yh = make_float2(
              v0 ? eval_activation(rh[0], rh[2], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f,
              v1 ? eval_activation(rh[1], rh[3], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f);
          yl = make_float2(
              v0 ? eval_activation(rl[0], rl[2], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f,
              v1 ? eval_activation(rl[1], rl[3], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f);
        }
        const __nv_bfloat162 bh = __float22bfloat162_rn(yh);
        const __nv_bfloat162 bl = __float22bfloat162_rn(yl);
        const uint32_t uh = *reinterpret_cast<const uint32_t*>(&bh) & 0x7FFF7FFFu;
        const uint32_t ul = *reinterpret_cast<const uint32_t*>(&bl) & 0x7FFF7FFFu;
        __nv_bfloat162 a = __hmax2(
            *reinterpret_cast<const __nv_bfloat162*>(&uh), *reinterpret_cast<const __nv_bfloat162*>(&ul));
        a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 4));
        a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 8));
        a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 16));
        am_out = a;
      };

      auto quant_atom = [&](float2 yh,
                            float2 yl,
                            __nv_bfloat162 am,
                            __nv_bfloat162 peer_am,
                            uint16_t& sf01_out) -> uint32_t {
        constexpr float kInv448 = 1.0f / 448.0f;
        const float2 af = __bfloat1622float2(__hmax2(am, peer_am));
        uint16_t sf01;
        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf01) : "f"(af.y * kInv448), "f"(af.x * kInv448));
        sf01_out = sf01;
        const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
        const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
        const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
        const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
        const uint16_t qh = cvt_f32x2_to_e4m3x2(yh.x * inv0, yh.y * inv1);
        const uint16_t ql = cvt_f32x2_to_e4m3x2(yl.x * inv0, yl.y * inv1);
        return uint32_t(qh) | (uint32_t(ql) << 16);
      };

      // Primary 32-row batched loop (4 x 8-row atoms -> 2 x STSM.x2 + 32-row TMA/STG.128 store)
#pragma unroll 1
      for (uint32_t sub32 = wg; sub32 < my_n32_end; sub32 += 2u) {
        const uint32_t n_base = sub32 * 32u;
        float2 yh[4], yl[4];
        __nv_bfloat162 am[4];
        {
          float rh[8], rl[8];
          tcgen05_ld_16x256b_x2(taddr + n_base, rh);
          tcgen05_ld_16x256b_x2((taddr + n_base) | (16u << 16), rl);
          TCGen05::wait_ld();
          eval_atom(n_base + 0u, rh + 0, rl + 0, yh[0], yl[0], am[0]);
          eval_atom(n_base + 8u, rh + 4, rl + 4, yh[1], yl[1], am[1]);
        }
        {
          float rh[8], rl[8];
          tcgen05_ld_16x256b_x2(taddr + n_base + 16u, rh);
          tcgen05_ld_16x256b_x2((taddr + n_base + 16u) | (16u << 16), rl);
          TCGen05::wait_ld();
          if (!my_has_16 && sub32 + 2u >= my_n32_end) release_tmem();
          eval_atom(n_base + 16u, rh + 0, rl + 0, yh[2], yl[2], am[2]);
          eval_atom(n_base + 24u, rh + 4, rl + 4, yh[3], yl[3], am[3]);
        }
        if (lane_id < 4u) {
#pragma unroll
          for (uint32_t a = 0u; a < 4u; ++a) {
            smem.amax_buf[wg][q][a * 4u + lane_id] = am[a];
          }
        }
        if constexpr (SmemT::kEpiBufs == 2u) {
          if (q == 0u && elect_one_lane() && tma_issued >= 2u) {
            tma_store_wait_read<1>();
          }
        }
        bar_sync_wg();

        uint32_t qv[4];
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
          uint16_t sf01;
          qv[a] = quant_atom(yh[a], yl[a], am[a], smem.amax_buf[wg][q ^ 1u][a * 4u + k_pair], sf01);
          if ((q & 1u) == 0u && lane_id < 4u) {
            *reinterpret_cast<uint16_t*>(&smem.s_sf[wg][q >> 1][a * 8u + (lane_id << 1)]) = sf01;
          }
        }
        stsm_m16n8_x2_trans_b8(&smem.act_buf[tbuf][wg][stsm_row16][stsm_col16_sw], qv[0], qv[1]);
        stsm_m16n8_x2_trans_b8(&smem.act_buf[tbuf][wg][16u + stsm_row16][stsm_col16_sw], qv[2], qv[3]);
        bar_sync_wg();
        if constexpr (SmemT::kEpiBufs == 2u) {
          if (q == 0u && elect_one_lane()) {
            fence_proxy_async_shared();
            tma_store_2d(
                &tmap_act_store32,
                to_shared(&smem.act_buf[tbuf][wg][0][0]),
                static_cast<int32_t>(out_ch_base),
                static_cast<int32_t>(ring_row_base + n_base));
            tma_store_commit_group();
          } else if (q == 1u) {
            const uint32_t sf_atom = sub32 >> 2;
            const uint32_t sf_quad = sub32 & 3u;
            const uint16_t sf_pair =
                uint16_t(smem.s_sf[wg][0][lane_id]) | (uint16_t(smem.s_sf[wg][1][lane_id]) << 8);
            *reinterpret_cast<uint16_t*>(
                act_sf_k + size_t(sf_atom) * kAtomBytes + lane_id * 16u + sf_quad * 4u + cta_rank * 2u) = sf_pair;
          }
          tbuf ^= 1u;
          ++tma_issued;
        } else {
          const uint4 v_act = *reinterpret_cast<const uint4*>(&smem.act_buf[0][wg][act_r32][act_c16_sw]);
          *reinterpret_cast<uint4*>(
              p.act + size_t(ring_row_base + n_base + act_r32) * size_t(I_local) + out_ch_base + (act_c16 << 4)) =
              v_act;
          if (q == 1u) {
            const uint32_t sf_atom = sub32 >> 2;
            const uint32_t sf_quad = sub32 & 3u;
            const uint16_t sf_pair =
                uint16_t(smem.s_sf[wg][0][lane_id]) | (uint16_t(smem.s_sf[wg][1][lane_id]) << 8);
            *reinterpret_cast<uint16_t*>(
                act_sf_k + size_t(sf_atom) * kAtomBytes + lane_id * 16u + sf_quad * 4u + cta_rank * 2u) = sf_pair;
          }
        }
      }

      // Optional single 16-row tail step (zero bar_sync(256)!)
      if (my_has_16) {
        const uint32_t n_base = my_sub16 * 16u;
        float rh[8], rl[8];
        tcgen05_ld_16x256b_x2(taddr + n_base, rh);
        tcgen05_ld_16x256b_x2((taddr + n_base) | (16u << 16), rl);
        TCGen05::wait_ld();
        release_tmem();

        float2 yh[2], yl[2];
        __nv_bfloat162 am[2];
        eval_atom(n_base + 0u, rh + 0, rl + 0, yh[0], yl[0], am[0]);
        eval_atom(n_base + 8u, rh + 4, rl + 4, yh[1], yl[1], am[1]);
        if (lane_id < 4u) {
          smem.amax_buf[wg][q][lane_id] = am[0];
          smem.amax_buf[wg][q][4u + lane_id] = am[1];
        }
        if constexpr (SmemT::kEpiBufs == 2u) {
          if (q == 0u && elect_one_lane() && tma_issued >= 2u) {
            tma_store_wait_read<1>();
          }
        }
        bar_sync_wg();

        uint16_t sf0, sf1;
        const uint32_t qv0 = quant_atom(yh[0], yl[0], am[0], smem.amax_buf[wg][q ^ 1u][k_pair], sf0);
        const uint32_t qv1 = quant_atom(yh[1], yl[1], am[1], smem.amax_buf[wg][q ^ 1u][4u + k_pair], sf1);
        if ((q & 1u) == 0u && lane_id < 4u) {
          *reinterpret_cast<uint16_t*>(&smem.s_sf[wg][q >> 1][lane_id << 1]) = sf0;
          *reinterpret_cast<uint16_t*>(&smem.s_sf[wg][q >> 1][8u + (lane_id << 1)]) = sf1;
        }
        stsm_m16n8_x2_trans_b8(&smem.act_buf[tbuf][wg][stsm_row16][stsm_col16_sw], qv0, qv1);
        bar_sync_wg();
        if constexpr (SmemT::kEpiBufs == 2u) {
          if (q == 0u && elect_one_lane()) {
            fence_proxy_async_shared();
            tma_store_2d(
                &tmap_act_store,
                to_shared(&smem.act_buf[tbuf][wg][0][0]),
                static_cast<int32_t>(out_ch_base),
                static_cast<int32_t>(ring_row_base + n_base));
            tma_store_commit_group();
          } else if (q == 1u && lane_id < 16u) {
            const uint32_t sf_atom = my_sub16 >> 3;
            const uint32_t sf_quad = (my_sub16 >> 1) & 3u;
            const uint32_t half_row = (my_sub16 & 1u) << 4;
            const uint16_t sf_pair =
                uint16_t(smem.s_sf[wg][0][lane_id]) | (uint16_t(smem.s_sf[wg][1][lane_id]) << 8);
            *reinterpret_cast<uint16_t*>(
                act_sf_k + size_t(sf_atom) * kAtomBytes + (half_row + lane_id) * 16u + sf_quad * 4u + cta_rank * 2u) =
                sf_pair;
          }
          tbuf ^= 1u;
          ++tma_issued;
        } else {
          if (act_r32 < 16u) {
            const uint4 v_act = *reinterpret_cast<const uint4*>(&smem.act_buf[0][wg][act_r32][act_c16_sw]);
            *reinterpret_cast<uint4*>(
                p.act + size_t(ring_row_base + n_base + act_r32) * size_t(I_local) + out_ch_base + (act_c16 << 4)) =
                v_act;
          } else if (q == 2u && lane_id < 16u) {
            const uint32_t sf_atom = my_sub16 >> 3;
            const uint32_t sf_quad = (my_sub16 >> 1) & 3u;
            const uint32_t half_row = (my_sub16 & 1u) << 4;
            const uint16_t sf_pair =
                uint16_t(smem.s_sf[wg][0][lane_id]) | (uint16_t(smem.s_sf[wg][1][lane_id]) << 8);
            *reinterpret_cast<uint16_t*>(
                act_sf_k + size_t(sf_atom) * kAtomBytes + (half_row + lane_id) * 16u + sf_quad * 4u + cta_rank * 2u) =
                sf_pair;
          }
        }
      }
      if constexpr (SmemT::kEpiBufs == 2u) {
        if (q == 0u && elect_one_lane() && tma_issued > 0u) {
          tma_store_wait_all();
        }
      } else {
        (void)tbuf;
        (void)tma_issued;
      }

      bar_sync(kBarEpiAll, 256u);
      if (epi_warp == 0u && elect_one_lane()) {
        const uint32_t bit_idx = 2u * tile + cta_rank;
        const uint32_t bit_val = 1u << (bit_idx & 31u);
        const uint32_t delta = ((gen_v & 1u) != 0u) ? (0u - bit_val) : bit_val;
        red_async_release_add(l2_full_mask + size_t(ring_v) * 4u + (bit_idx >> 5), delta);
      }
    } else {
      // ---- FC2 Epilogue: preloaded peer_addr + 16x256b + STSM.b16.trans + 8-row red.v4.bf16x2 ----
      const uint32_t n_tok = n_fc2;
      const uint32_t mt0 = 2u * tile;
      const uint32_t my_mt = mt0 + cta_rank;
      const bool valid_mt = (my_mt < num_h_tiles);
      const uint64_t my_mt_byte_off = uint64_t(my_mt) * 128ull * 2ull;
      const uint32_t pool_row_base = v * block_n;

      if (valid_mt) {
        if (epi_warp * 32u < n_tok) {
          if (elect_one_lane()) {
            const uint32_t need_l1 = (gen_v + 1u) * block_n;
            while (load_acquire_u32(l1_full + ring_v) < need_l1) {
              nanosleep_ns(64u);
            }
          }
          __syncwarp();
          if (epi_tid < n_tok) {
            const uint32_t dst = p.row_dst[pool_row_base + epi_tid];
            const uint32_t r_d = dst >> 24;
            smem.s_peer_addr[epi_tid] = p.peer_bases[r_d] + comb_slot_off +
                                        uint64_t(dst & 0x00FFFFFFu) * uint64_t(H) * 2ull + my_mt_byte_off;
            smem.s_row_w[epi_tid] = p.row_weight[pool_row_base + epi_tid];
            smem.s_is_rem[epi_tid] = static_cast<uint8_t>(r_d != my_rank);
          }
        }
        bar_sync(kBarEpiAll, 256u);
      }
      mbar_wait_parity_cluster(&smem.tmem_full[acc_stage], acc_phase);
      TCGen05::fence_after_thread_sync();
      if (cta_rank == 0u && epi_warp == 0u && elect_one_lane()) {
        red_async_release_add(l2_empty + ring_v, 1u);
      }
      const uint32_t taddr = tmem_base + acc_stage * tmem_bn + ((q * 32u) << 16);

      const uint32_t n_atoms8 = div_ceil_u32(n_tok, 8u);
      if (wg >= n_atoms8) release_tmem();
      uint32_t fbuf = 0u;
#pragma unroll 1
      for (uint32_t a = wg; a < n_atoms8; a += 2u) {
        const uint32_t n_base = a * 8u;
        float d_hi[4], d_lo[4];
        if (valid_mt) {
          tcgen05_ld_16x256b_x1(taddr + n_base, d_hi);
          tcgen05_ld_16x256b_x1((taddr + n_base) | (16u << 16), d_lo);
          TCGen05::wait_ld();
        }
        if (a + 2u >= n_atoms8) release_tmem();
        if (valid_mt) {
          const uint32_t tok0 = n_base + (k_pair << 1);
          const uint32_t tok1 = tok0 + 1u;
          const float w0 = (tok0 < n_tok) ? smem.s_row_w[tok0] : 0.0f;
          const float w1 = (tok1 < n_tok) ? smem.s_row_w[tok1] : 0.0f;
          auto pack_bf = [&](float a0, float a1) -> uint32_t {
            const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(a0 * w0, a1 * w1));
            return *reinterpret_cast<const uint32_t*>(&b);
          };
          const uint32_t p0 = pack_bf(d_hi[0], d_hi[1]);
          const uint32_t p1 = pack_bf(d_hi[2], d_hi[3]);
          const uint32_t p2 = pack_bf(d_lo[0], d_lo[1]);
          const uint32_t p3 = pack_bf(d_lo[2], d_lo[3]);
          if constexpr (SmemT::kEpiBufs == 1u) {
            if (a >= 2u) bar_sync_wg();
          }
          stsm_m8n8_x4_trans_b16(&smem.fc2_buf[wg][fbuf][stsm_row8][fc2_stsm_c8_sw * 8u], p0, p1, p2, p3);
          bar_sync_wg();
          if (n_base + row_off < n_tok) {
            const uint4 v_bf = *reinterpret_cast<const uint4*>(
                &smem.fc2_buf[wg][fbuf][row_off][fc2_ld_c8_sw * 8u]);
            const uint64_t addr = smem.s_peer_addr[n_base + row_off] + uint64_t(col_v8) * 16ull;
            red_sys_v4_bf16x2(addr, v_bf.x, v_bf.y, v_bf.z, v_bf.w, smem.s_is_rem[n_base + row_off] != 0u);
          }
          if constexpr (SmemT::kEpiBufs == 2u) {
            fbuf ^= 1u;
          }
        }
      }
    }
    if (++acc_stage == acc_stages) {
      acc_stage = 0u;
      acc_phase ^= 1u;
    }
  }
}

template <uint32_t kSfbRowAtoms, typename SmemT>
__device__ __forceinline__ void exec_2sm_pull_dispatch(
    SmemT& smem,
    const MegaMoeParams& p,
    uint4 reg_cnt,
    const uint64_t* __restrict__ my_recv_cnt_sum,
    bool use_lpt,
    uint32_t slot,
    uint32_t dw,
    uint32_t lane_id,
    uint32_t block_n) {
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = ep * E_local;
  const uint32_t H = p.H;
  const uint32_t K = p.K;
  const uint32_t ring_blocks = p.act_ring_blocks;
  const uint32_t num_m128 = p.I_local >> 7;
  const uint32_t num_fc1_k128 = H >> 7;
  const uint32_t gwarp_d = blockIdx.x * SmemT::kDispWarps + dw;
  const uint32_t total_dwarps = gridDim.x * SmemT::kDispWarps;
  const uint64_t my_symm_base = p.peer_bases[rank];
  const uint64_t* const my_recv_cnt =
      reinterpret_cast<const uint64_t*>(my_symm_base + p.pull_recv_cnt_off) + size_t(slot) * size_t(E_glob);
  uint32_t* const my_src_idx =
      reinterpret_cast<uint32_t*>(my_symm_base + p.pull_src_idx_off) +
      size_t(slot) * size_t(E_glob) * size_t(p.pull_src_stride);
  uint32_t* const l1_full = p.counters + 5u * ring_blocks;
  uint32_t* const l1_empty = p.counters + 6u * ring_blocks;
  constexpr uint32_t kSfbRowBytes = kSfbRowAtoms * kAtomBytes;

  auto get_e_cnt_and_id = [&](uint32_t pos, uint32_t& out_e) -> uint32_t {
    if (use_lpt) {
      const uint32_t key = __shfl_sync(0xFFFFFFFFu, select_reg4(reg_cnt, pos & 3u), pos >> 2);
      out_e = 127u - (key & 127u);
      return key >> 7;
    }
    out_e = pos;
    const uint32_t grp = pos >> 5;
    if (grp >= 4u) return static_cast<uint32_t>(my_recv_cnt_sum[pos]);
    return __shfl_sync(0xFFFFFFFFu, select_reg4(reg_cnt, grp), pos & 31u);
  };

  const uint64_t pol_evict_first = make_evict_first_policy();
  const uint64_t pol_evict_normal = make_evict_normal_policy();
  uint32_t pull_phase = 0u;
  int32_t cur_pos = -1;
  uint32_t cur_e_orig = 0u;
  int32_t loaded_e = -1;
  uint32_t e_tok_start = 0u;
  uint32_t e_tok_end = 0u;
  uint32_t e_cnt = 0u;
  uint32_t e_v0 = 0u;
  uint32_t e_nv = 0u;
  uint32_t e_blk_stride = block_n;
  uint32_t rank_cnt = 0u;
  const uint32_t chunk0 = (H < kPullChunkBytes) ? H : kPullChunkBytes;

  for (uint32_t tok_idx = gwarp_d;; tok_idx += total_dwarps) {
    while (tok_idx >= e_tok_end) {
      ++cur_pos;
      if (static_cast<uint32_t>(cur_pos) >= E_local) break;
      e_v0 += e_nv;
      e_tok_start = e_tok_end;
      e_cnt = get_e_cnt_and_id(static_cast<uint32_t>(cur_pos), cur_e_orig);
      if (use_lpt && e_cnt == 0u) {
        cur_pos = static_cast<int32_t>(E_local);
        break;
      }
      e_tok_end += e_cnt;
      e_nv = (e_cnt > 0u) ? div_ceil_u32(e_cnt, block_n) : 0u;
      e_blk_stride = balanced_blk_stride(e_cnt, e_nv, block_n);
    }
    if (static_cast<uint32_t>(cur_pos) >= E_local) break;

    if (static_cast<int32_t>(cur_e_orig) != loaded_e) {
      uint32_t rc = 0u;
      if (lane_id < ep) {
        const uint64_t* const rc_ptr = my_recv_cnt + size_t(cur_e_orig) * size_t(ep) + lane_id;
        uint64_t v64 = (ep > 1u) ? load_acquire_sys_u64(rc_ptr) : load_acquire_gpu_u64(rc_ptr);
        while (static_cast<uint32_t>(v64 >> 32) == 0u) {
          nanosleep_ns(64u);
          v64 = (ep > 1u) ? load_acquire_sys_u64(rc_ptr) : load_acquire_gpu_u64(rc_ptr);
        }
        rc = static_cast<uint32_t>(v64);
      }
      rank_cnt = rc;
      loaded_e = static_cast<int32_t>(cur_e_orig);
    }

    const uint32_t off_in_e = tok_idx - e_tok_start;
    const uint32_t local_blk = off_in_e / e_blk_stride;
    const uint32_t loc_in_v = off_in_e - local_blk * e_blk_stride;
    const uint32_t v = e_v0 + local_blk;
    const uint32_t ring_v = v % ring_blocks;
    const uint32_t gen_v = v / ring_blocks;
    const uint32_t blk_rem = e_cnt - local_blk * e_blk_stride;
    const uint32_t blk_n_tok = (blk_rem < e_blk_stride) ? blk_rem : e_blk_stride;
    const bool is_last_tok = (loc_in_v + 1u == blk_n_tok);

    // Round-robin rank selection via warp iterative min-peeling (rotated by rank to prevent NVLink incast!)
    uint32_t rem = rank_cnt;
    uint32_t rr_off = 0u;
    uint32_t slot_idx = off_in_e;
    uint32_t src_rank = 0u;
    uint32_t slot_in_r = 0u;
    while (true) {
      const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, rem > 0u);
      const uint32_t n_act = static_cast<uint32_t>(__popc(active_mask));
      const uint32_t min_len = __reduce_min_sync(0xFFFFFFFFu, (rem > 0u) ? rem : 0xFFFFFFFFu);
      const uint32_t round_toks = min_len * n_act;
      if (slot_idx < round_toks) {
        const uint32_t q_round = slot_idx / n_act;
        uint32_t r_pos = slot_idx - q_round * n_act + (rank % n_act);
        if (r_pos >= n_act) r_pos -= n_act;
        src_rank = static_cast<uint32_t>(__fns(active_mask, 0, static_cast<int>(r_pos + 1u)));
        slot_in_r = rr_off + q_round;
        break;
      }
      slot_idx -= round_toks;
      rr_off += min_len;
      rem = (rem > min_len) ? (rem - min_len) : 0u;
    }
    if (ep > 1u) {
      const uint32_t src_cnt = __shfl_sync(0xFFFFFFFFu, rank_cnt, src_rank);
      const uint32_t step = src_cnt >> 3;
      if (step > 0u) {
        slot_in_r += step * rank;
        if (slot_in_r >= src_cnt) slot_in_r -= src_cnt;
      }
    }

    uint32_t tok_k_idx = 0u;
    if (lane_id == 0u) {
      uint32_t* const sptr =
          my_src_idx + (size_t(cur_e_orig) * size_t(ep) + src_rank) * size_t(p.pull_src_stride) + slot_in_r;
      uint32_t raw = (ep > 1u) ? load_acquire_sys_u32(sptr) : load_acquire_u32(sptr);
      while (raw == 0u) {
        nanosleep_ns(64u);
        raw = (ep > 1u) ? load_acquire_sys_u32(sptr) : load_acquire_u32(sptr);
      }
      if (ep > 1u) {
        st_relaxed_sys_u32(sptr, 0u);  // Zero-on-read for clean reuse on gen+2!
      } else {
        st_relaxed_gpu_u32(sptr, 0u);
      }
      tok_k_idx = raw - 1u;
    }
    tok_k_idx = __shfl_sync(0xFFFFFFFFu, tok_k_idx, 0);
    const uint32_t src_tok = tok_k_idx / K;
    const uint32_t src_k = tok_k_idx - src_tok * K;

    if (gen_v > 0u) {
      if (elect_one_lane()) {
        const uint32_t need_l1_e = gen_v * num_m128;
        while (load_acquire_u32(l1_empty + ring_v) < need_l1_e) {
          nanosleep_ns(64u);
        }
      }
      __syncwarp();
    }

    const uint64_t src_base = p.peer_bases[src_rank];
    const size_t src_row_flat =
        size_t(slot) * size_t(p.slot_tokens) + size_t(src_rank) * size_t(p.T_local) + src_tok;
    const uint8_t* const src_x_ptr =
        reinterpret_cast<const uint8_t*>(src_base + p.dispatch_x_off) + src_row_flat * size_t(H);
    const uint32_t ring_row = ring_v * block_n + loc_in_v;
    const uint32_t pool_row = v * block_n + loc_in_v;
    uint8_t* const dst_x_ptr = p.x_perm + size_t(ring_row) * size_t(H);

    if (elect_one_lane()) {
      mbar_arrive_expect_tx_local_cluster(&smem.pull_mbar[dw], chunk0);
      tma_load_1d_hint(smem.pull_buf[dw], src_x_ptr, chunk0, &smem.pull_mbar[dw], pol_evict_first);
    }

    const uint32_t* const src_sf_u32 =
        reinterpret_cast<const uint32_t*>(src_base + p.dispatch_sf_off + src_row_flat * size_t(H >> 5));
    const float* const src_w_ptr =
        reinterpret_cast<const float*>(src_base + p.dispatch_w_off) + src_row_flat * size_t(K) + src_k;
    const uint32_t atom = loc_in_v >> 7;
    const uint32_t quad_in_4 = (loc_in_v >> 5) & 3u;
    const uint32_t row_in_32 = loc_in_v & 31u;
    uint8_t* const dst_sf_base = p.x_sf_perm + size_t(ring_v) * size_t(num_fc1_k128) * kSfbRowBytes +
                                 size_t(atom) * kAtomBytes + row_in_32 * 16u + quad_in_4 * 4u;
    float rw = 0.0f;
    if (lane_id == 31u) {
      rw = (ep > 1u) ? load_relaxed_sys_f32(src_w_ptr) : *src_w_ptr;
    }
    for (uint32_t st = lane_id; st < num_fc1_k128; st += 32u) {
      *reinterpret_cast<uint32_t*>(dst_sf_base + size_t(st) * kSfbRowBytes) =
          (ep > 1u) ? load_relaxed_sys_u32(src_sf_u32 + st) : src_sf_u32[st];
    }
    if (lane_id == 31u) {
      p.row_dst[pool_row] = (src_rank << 24) | src_tok;
      p.row_weight[pool_row] = rw;
    }
    if (elect_one_lane()) {
      mbar_wait_parity_cluster(&smem.pull_mbar[dw], pull_phase);
      pull_phase ^= 1u;
      tma_store_1d_hint(dst_x_ptr, smem.pull_buf[dw], chunk0, pol_evict_normal);
      tma_store_commit_group();
      for (uint32_t off = chunk0; off < H; off += kPullChunkBytes) {
        const uint32_t cbytes = (H - off < kPullChunkBytes) ? (H - off) : kPullChunkBytes;
        tma_store_wait_read<0>();
        mbar_arrive_expect_tx_local_cluster(&smem.pull_mbar[dw], cbytes);
        tma_load_1d_hint(smem.pull_buf[dw], src_x_ptr + off, cbytes, &smem.pull_mbar[dw], pol_evict_first);
        mbar_wait_parity_cluster(&smem.pull_mbar[dw], pull_phase);
        pull_phase ^= 1u;
        tma_store_1d_hint(dst_x_ptr + off, smem.pull_buf[dw], cbytes, pol_evict_normal);
        tma_store_commit_group();
      }
      tma_store_wait_all();
    }
    __syncwarp();
    if (elect_one_lane()) {
      red_async_release_add(l1_full + ring_v, is_last_tok ? (block_n - blk_n_tok + 1u) : 1u);
    }
  }
}

__device__ __forceinline__ void exec_2sm_finalize_and_output(
    const MegaMoeParams& p, uint32_t tid, uint32_t slot, uint64_t gen, uint32_t bar_seq) {
  const uint32_t H = p.H;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = p.ep_size * E_local;
  const uint64_t my_symm_base = p.peer_bases[p.ep_rank];
  uint64_t* const my_send_cnt =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_send_cnt_off) + size_t(slot) * size_t(E_glob);
  uint64_t* const my_recv_cnt =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_recv_cnt_off) + size_t(slot) * size_t(E_glob);
  uint64_t* const my_recv_cnt_sum =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_recv_cnt_sum_off) + size_t(slot) * size_t(E_local);

  // Global EP NVLink Barrier #2 + symmetric pull-count cleanup + 128-bit Vectorized BF16 Output
  fast_sys_barrier(
      p.local_state + 0,
      p.local_state + 1,
      p.peer_bases,
      p.signals_off,
      p.ep_rank,
      p.ep_size,
      bar_seq,
      uint64_t(gen) * 2ull);

  if (blockIdx.x == 0u) {
    if (p.ep_size > 1u) {
      for (uint32_t i = tid; i < E_glob; i += kNumThreads2Sm) {
        st_relaxed_sys_u64(my_send_cnt + i, 0ull);
        st_relaxed_sys_u64(my_recv_cnt + i, 0ull);
      }
      for (uint32_t i = tid; i < E_local; i += kNumThreads2Sm) {
        st_relaxed_sys_u64(my_recv_cnt_sum + i, 0ull);
      }
    } else {
      for (uint32_t i = tid; i < E_glob; i += kNumThreads2Sm) {
        st_relaxed_gpu_u64(my_send_cnt + i, 0ull);
        st_relaxed_gpu_u64(my_recv_cnt + i, 0ull);
      }
      for (uint32_t i = tid; i < E_local; i += kNumThreads2Sm) {
        st_relaxed_gpu_u64(my_recv_cnt_sum + i, 0ull);
      }
    }
  }

  const uint32_t gtid = blockIdx.x * kNumThreads2Sm + tid;
  const uint32_t gstride = gridDim.x * kNumThreads2Sm;
  const bool has_res = (p.flags & 16u) != 0u;
  const uint32_t h_v8 = H >> 3;
  const uint32_t total_v8 = p.T_local * h_v8;
  const uint64_t comb_slot_off =
      p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
  uint4* const comb_v4 = reinterpret_cast<uint4*>(p.peer_bases[p.ep_rank] + comb_slot_off);
  const uint4 zero_v4 = make_uint4(0u, 0u, 0u, 0u);
  auto fuse_res = [](uint4 s, uint4 r) -> uint4 {
    float2 a01 = make_float2(0.0f, 0.0f), a23 = make_float2(0.0f, 0.0f),
           a45 = make_float2(0.0f, 0.0f), a67 = make_float2(0.0f, 0.0f);
    add_bf16x8(s, a01, a23, a45, a67);
    add_bf16x8(r, a01, a23, a45, a67);
    return pack_bf16x8(a01, a23, a45, a67);
  };
  const bool contiguous_out = (p.out_row_stride == uint64_t(H)) && (!has_res || p.res_row_stride == uint64_t(H));
  if (contiguous_out) {
    uint4* const out_v4 = reinterpret_cast<uint4*>(p.out);
    const uint4* const res_v4 = reinterpret_cast<const uint4*>(p.residual);
    uint32_t i = gtid;
    const uint32_t step4 = gstride * 4u;
    for (; i + gstride * 3u < total_v8; i += step4) {
      uint4 s0 = comb_v4[i];
      uint4 s1 = comb_v4[i + gstride];
      uint4 s2 = comb_v4[i + gstride * 2u];
      uint4 s3 = comb_v4[i + gstride * 3u];
      if (has_res) {
        s0 = fuse_res(s0, res_v4[i]);
        s1 = fuse_res(s1, res_v4[i + gstride]);
        s2 = fuse_res(s2, res_v4[i + gstride * 2u]);
        s3 = fuse_res(s3, res_v4[i + gstride * 3u]);
      }
      out_v4[i] = s0;
      out_v4[i + gstride] = s1;
      out_v4[i + gstride * 2u] = s2;
      out_v4[i + gstride * 3u] = s3;
      comb_v4[i] = zero_v4;
      comb_v4[i + gstride] = zero_v4;
      comb_v4[i + gstride * 2u] = zero_v4;
      comb_v4[i + gstride * 3u] = zero_v4;
    }
    for (; i < total_v8; i += gstride) {
      uint4 sum = comb_v4[i];
      if (has_res) sum = fuse_res(sum, res_v4[i]);
      out_v4[i] = sum;
      comb_v4[i] = zero_v4;
    }
  } else {
    for (uint32_t i = gtid; i < total_v8; i += gstride) {
      const uint32_t t = i / h_v8;
      const uint32_t col = (i - t * h_v8) << 3;
      uint4 sum = comb_v4[i];
      if (has_res) {
        sum = fuse_res(sum, *reinterpret_cast<const uint4*>(p.residual + size_t(t) * p.res_row_stride + col));
      }
      *reinterpret_cast<uint4*>(p.out + size_t(t) * p.out_row_stride + col) = sum;
      comb_v4[i] = zero_v4;
    }
  }
  if (blockIdx.x == 0u && tid == 0u) {
    *reinterpret_cast<uint64_t*>(p.local_state + 2) = gen;
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Persistent 2-SM Cluster (`cta_group::2`) Kernel (bn in {64(adapt->128), 128, 192, 240})
// ---------------------------------------------------------------------------

template <uint32_t kBlockN, bool kActSitu>
__global__ void __launch_bounds__(kNumThreads2Sm, 1) mxfp4_mega_moe_2sm_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_act_store,
    const __grid_constant__ PartialTmaMaps<(kBlockN == 64u) ? 128u : kBlockN> partial_maps,
    const __grid_constant__ SfTmaMaps sf_maps,
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr bool kAdapt = (kBlockN == 64u);
  constexpr uint32_t kNarrowBn = kAdapt ? 32u : kBlockN;
  constexpr uint32_t kWideBn = kAdapt ? 128u : kBlockN;
  using SmemT = Smem2Sm<kBlockN>;
  using NarrowCfg = Smem2SmCfg<kNarrowBn, SmemT>;
  using BaseCfg = Smem2SmCfg<kBlockN, SmemT>;
  using WideCfg = Smem2SmCfg<kWideBn, SmemT>;
  constexpr uint32_t kInitStages = kAdapt ? NarrowCfg::kStages : BaseCfg::kStages;
  constexpr uint32_t kInitAccStages = kAdapt ? NarrowCfg::kAccStages : BaseCfg::kAccStages;
  constexpr uint32_t kWideCostPctSwitch = 101u;
  constexpr uint32_t kWideCostPctFlat = 106u;
  constexpr uint32_t kTmemCols = 512u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  SmemT& smem = *reinterpret_cast<SmemT*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = get_cta_rank_in_cluster();
  const uint32_t num_clusters = gridDim.x >> 1;

  pdl_wait_primary();
  const uint64_t gen = *reinterpret_cast<const uint64_t*>(p.local_state + 2) + 1ull;
  uint32_t bar_seq = p.local_state[1];
  const uint32_t slot = static_cast<uint32_t>(gen & 1ull);
  const uint32_t ep = p.ep_size;
  const uint32_t E_local = p.E_local;
  const bool use_lpt = (E_local <= 128u);

  // Run Phase A1+A2 -> Phase 0 -> local_grid_barrier -> Phase A3 BEFORE tcgen05_alloc_2sm so
  // NVLink recv_cnt / pull_src_idx RTT and TMEM allocation overlap completely with setup + LPT sort!
  exec_2sm_phase_a12(smem, p, slot, tid);
  {
    const uint32_t gwarp = blockIdx.x * (kNumThreads2Sm >> 5) + warp_id;
    const uint32_t total_warps = gridDim.x * (kNumThreads2Sm >> 5);
    const uint32_t gtid = blockIdx.x * kNumThreads2Sm + tid;
    const uint32_t gstride = gridDim.x * kNumThreads2Sm;
    exec_phase0_dispatch<true>(p, slot, gwarp, total_warps, gtid, gstride, lane_id);
  }
  ++bar_seq;
  local_grid_barrier(p.local_state + 0, p.local_state + 1, bar_seq);
  fence_proxy_async_global();
  exec_2sm_phase_a3(smem, p, slot, tid);
  fence_barrier_init();
  cluster_sync();

  const uint64_t* const my_recv_cnt_sum =
      reinterpret_cast<const uint64_t*>(p.peer_bases[p.ep_rank] + p.pull_recv_cnt_sum_off) +
      size_t(slot) * size_t(E_local);

  // Overlap TMEM alloc, mbarrier init, TMA prefetch, and single-pass recv_cnt_sum wait + LPT sort + bn_mode decision!
  if (warp_id == WARP_SF) {
    tcgen05_alloc_2sm(&smem.tmem_base, kTmemCols);
    tcgen05_relinquish_2sm();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == WARP_MMA && lane_id == 0u) {
    init_smem_mbarriers_2sm<kInitStages, kInitAccStages>(smem);
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
    if constexpr (kAdapt) {
      prefetch_tensormap(&partial_maps.x[1]);
      prefetch_tensormap(&partial_maps.act[1]);
      prefetch_tensormap(&partial_maps.x[3]);
      prefetch_tensormap(&partial_maps.act[3]);
    }
    prefetch_tensormap(&sf_maps.w13);
    prefetch_tensormap(&sf_maps.w2);
    prefetch_tensormap(&sf_maps.x);
    prefetch_tensormap(&sf_maps.act);
    if constexpr (SmemT::kEpiBufs == 2u) {
      prefetch_tensormap(&tmap_act_store);
      prefetch_tensormap(&sf_maps.act_store32);
    }
  } else if (warp_id == WARP_SCHED) {
    const uint4 reg_cnt = load_and_sort_recv_cnts_2sm(my_recv_cnt_sum, E_local, ep, lane_id, use_lpt);
    store_cached_cnts_2sm(smem.sorted_keys, reg_cnt, lane_id, use_lpt);
    if constexpr (kAdapt) {
      uint32_t lane_vn = 0u;
      uint32_t lane_vb = 0u;
      uint32_t lane_vw = 0u;
      uint32_t lane_vh = 0u;
      auto accum_c = [&](uint32_t c) {
        if (c > 0u) {
          lane_vn += div_ceil_u32(c, kNarrowBn);
          lane_vb += div_ceil_u32(c, kBlockN);
          const uint32_t nw = div_ceil_u32(c, kWideBn);
          lane_vw += nw;
          if (c > kBlockN) lane_vh += nw;
        }
      };
      if (use_lpt) {
        accum_c(reg_cnt.x >> 7);
        accum_c(reg_cnt.y >> 7);
        accum_c(reg_cnt.z >> 7);
        accum_c(reg_cnt.w >> 7);
      } else {
        accum_c(reg_cnt.x);
        accum_c(reg_cnt.y);
        accum_c(reg_cnt.z);
        accum_c(reg_cnt.w);
        for (uint32_t le = 128u + lane_id; le < E_local; le += 32u) {
          accum_c(static_cast<uint32_t>(my_recv_cnt_sum[le]));
        }
      }
      const uint32_t v_narrow = __reduce_add_sync(0xFFFFFFFFu, lane_vn);
      const uint32_t v_base = __reduce_add_sync(0xFFFFFFFFu, lane_vb);
      const uint32_t v_wide = __reduce_add_sync(0xFFFFFFFFu, lane_vw);
      const uint32_t v_hot = use_lpt ? __reduce_add_sync(0xFFFFFFFFu, lane_vh) : 0xFFFFFFFFu;
      const bool allow_adapt = (p.flags & 64u) != 0u;
      const uint32_t wide_cost_pct = use_lpt ? kWideCostPctSwitch : kWideCostPctFlat;
      uint32_t mode = 1u;  // 0=bn32 (11 stg, 6 acc), 1=bn64 (10 stg, 6 acc), 2=2-phase bn128->bn64
      if (allow_adapt && v_base > 0u) {
        if (v_narrow == v_base) {
          mode = 0u;
        } else if (v_wide * wide_cost_pct < v_base * 100u) {
          mode = 2u;
        }
      }
      if (lane_id == 0u) {
        smem.bn_mode = mode;
        smem.v_hot = v_hot;
      }
    }
  }
  cluster_sync();
  TCGen05::fence_after_thread_sync();

  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t bn_mode = kAdapt ? smem.bn_mode : 1u;
  const uint32_t v_hot = kAdapt ? smem.v_hot : 0xFFFFFFFFu;

  if (warp_id < 4u) {
    setmaxnreg_dec<88u>();
    // Re-fetch uniform cluster rank & reconverge warp after setmaxnreg so CUDA 13.0 ptxas
    // preserves warp-uniformity on WARP_TMA / WARP_SF / WARP_MMA (zero ELECT peel loops).
    __syncwarp();
    const uint32_t cta_r = get_cta_rank_in_cluster();
    const uint32_t tmem_b = __shfl_sync(0xFFFFFFFFu, tmem_base, 0);
    if (warp_id == WARP_TMA) {
      // Keep pure `if (elect_one_lane())` without compound predicates so ptxas emits 0 ELECT peel loops.
      if constexpr (kAdapt) {
        if (bn_mode == 2u) {
          bool sw = false;
          if (elect_one_lane()) {
            sw = exec_2sm_warp_tma<kWideBn, true>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r);
          }
          if (__any_sync(0xFFFFFFFFu, sw)) {
            sync_cluster_reinit_compute_2sm<WideCfg, BaseCfg>(smem, cta_r, warp_id, lane_id);
            if (elect_one_lane()) {
              (void)exec_2sm_warp_tma<kBlockN, false>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r);
            }
          }
        } else {
          if (elect_one_lane()) {
            if (bn_mode == 0u) {
              (void)exec_2sm_warp_tma<kNarrowBn>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r);
            } else {
              (void)exec_2sm_warp_tma<kBlockN>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r);
            }
          }
        }
      } else {
        if (elect_one_lane()) {
          (void)exec_2sm_warp_tma<kBlockN>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r);
        }
      }
    } else if (warp_id == WARP_SCHED) {
      if (cta_r == 0u) {
        const uint4 reg_cnt = load_cached_cnts_2sm(smem.sorted_keys, lane_id, use_lpt);
        if constexpr (kAdapt) {
          if (bn_mode == 0u) {
            exec_2sm_warp_sched<kNarrowBn>(smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id);
          } else if (bn_mode == 2u) {
            exec_2sm_warp_sched<kWideBn, kBlockN>(
                smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id, v_hot);
          } else {
            exec_2sm_warp_sched<kBlockN>(smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id);
          }
        } else {
          exec_2sm_warp_sched<kBlockN>(smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id);
        }
      }
    } else if (warp_id == WARP_SF) {
      if constexpr (kAdapt) {
        if (bn_mode == 2u) {
          bool sw = false;
          if (elect_one_lane()) {
            sw = exec_2sm_warp_sf<kWideBn, kWideBn, kWideBn>(
                smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
          }
          if (__any_sync(0xFFFFFFFFu, sw)) {
            sync_cluster_reinit_compute_2sm<WideCfg, BaseCfg>(smem, cta_r, warp_id, lane_id);
            if (elect_one_lane()) {
              (void)exec_2sm_warp_sf<kBlockN, kWideBn, kWideBn>(
                  smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
            }
          }
        } else {
          if (elect_one_lane()) {
            if (bn_mode == 0u) {
              (void)exec_2sm_warp_sf<kNarrowBn, kWideBn>(smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
            } else {
              (void)exec_2sm_warp_sf<kBlockN, kWideBn>(smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
            }
          }
        }
      } else {
        if (elect_one_lane()) {
          (void)exec_2sm_warp_sf<kBlockN, kWideBn>(smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
        }
      }
    } else if (warp_id == WARP_MMA) {
      if (cta_r == 0u) {
        if constexpr (kAdapt) {
          if (bn_mode == 2u) {
            bool sw = false;
            if (elect_one_lane()) {
              sw = exec_2sm_warp_mma<kWideBn, true>(smem, tmem_b);
            }
            if (__any_sync(0xFFFFFFFFu, sw)) {
              sync_cluster_reinit_compute_2sm<WideCfg, BaseCfg>(smem, cta_r, warp_id, lane_id);
              if (elect_one_lane()) {
                (void)exec_2sm_warp_mma<kBlockN, false>(smem, tmem_b);
              }
            }
          } else {
            if (elect_one_lane()) {
              if (bn_mode == 0u) {
                (void)exec_2sm_warp_mma<kNarrowBn>(smem, tmem_b);
              } else {
                (void)exec_2sm_warp_mma<kBlockN>(smem, tmem_b);
              }
            }
          }
        } else {
          if (elect_one_lane()) {
            (void)exec_2sm_warp_mma<kBlockN>(smem, tmem_b);
          }
        }
      }
    }
  } else if (warp_id < WARP_DISP_START) {
    setmaxnreg_inc<160u>();
    const uint32_t eff_bn = kAdapt ? ((bn_mode == 0u) ? kNarrowBn : ((bn_mode == 2u) ? kWideBn : kBlockN)) : kBlockN;
    uint32_t eff_tmem_bn = eff_bn;
    uint32_t eff_acc =
        kAdapt ? ((bn_mode == 0u) ? NarrowCfg::kAccStages
                                  : ((bn_mode == 2u) ? WideCfg::kAccStages : BaseCfg::kAccStages))
               : BaseCfg::kAccStages;
    while (true) {
      const bool sw = exec_2sm_epilogue<kActSitu, BaseCfg::kSfbAtoms>(
          smem,
          tmap_act_store,
          sf_maps.act_store32,
          p,
          tmem_base,
          slot,
          cta_rank,
          warp_id - WARP_EPI_START,
          lane_id,
          eff_bn,
          eff_tmem_bn,
          eff_acc);
      if constexpr (kAdapt) {
        if (bn_mode == 2u && sw) {
          sync_cluster_reinit_compute_2sm<WideCfg, BaseCfg>(smem, cta_rank, warp_id, lane_id);
          eff_tmem_bn = kBlockN;
          eff_acc = BaseCfg::kAccStages;
          continue;
        }
      }
      break;
    }
  } else {
    setmaxnreg_dec<88u>();
    const uint32_t dw = warp_id - WARP_DISP_START;
    if (dw < SmemT::kDispWarps) {
      const uint4 reg_cnt = load_cached_cnts_2sm(smem.sorted_keys, lane_id, use_lpt);
      const uint32_t eff_bn = kAdapt ? ((bn_mode == 0u) ? kNarrowBn : ((bn_mode == 2u) ? kWideBn : kBlockN)) : kBlockN;
      __syncwarp();
      exec_2sm_pull_dispatch<BaseCfg::kSfbAtoms>(
          smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, slot, dw, lane_id, eff_bn);
    }
  }

  __syncthreads();
  ++bar_seq;
  exec_2sm_finalize_and_output(p, tid, slot, gen, bar_seq);
  cluster_sync();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    tcgen05_dealloc_2sm(tmem_base, kTmemCols);
  }
#else
  (void)tmap_w13;
  (void)tmap_w2;
  (void)tmap_x;
  (void)tmap_act;
  (void)tmap_act_store;
  (void)partial_maps;
  (void)sf_maps;
  (void)p;
  __trap();
#endif
}

template <uint32_t kBlockN>
inline void ensure_mega_2sm_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      mxfp4_mega_moe_2sm_kernel<kBlockN, kIsSitu>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      mxfp4_mega_moe_2sm_kernel<kBlockN, kIsSitu>,
      cudaFuncAttributeNonPortableClusterSizeAllowed,
      1));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}
