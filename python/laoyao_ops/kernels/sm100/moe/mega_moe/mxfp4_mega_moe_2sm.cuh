#pragma once

// Blackwell SM100/SM103 2-SM Cluster Cooperative (`cta_group::2`) MegaMoE (`kBlockN` in {64, 128, 192, 240}):
//   - Cluster = (2, 1, 1): cooperative 2-SM clusters, M = 256 (128/CTA), dynamic N = align_up_16(n_tok) <= kBlockN.
//   - Decoupled Weight+SFA (`WARP_TMA`) and Act+SFB (`WARP_SF`) 2D TMA (`UTMALDG.2D.2CTA`) complete directly on
//     CTA 0's `full[s]`; 4 pull-dispatch warps overlap rank-rotated 1D-TMA pulls into L2-hot `l1_x`/`act` rings
//     with drift-bounded dual-die Bresenham FC1/FC2 scheduling (`setmaxnreg 88/160`) and register bitonic LPT sort.
//   - Zero-barrier adaptive regime selection for `kBlockN=64`: after Phase A, each rank independently chooses
//     `bn=64` (9 stages, 4 acc) or switches in-place to `bn=128` (8 stages, 3 acc) when skewed (100% CUDA Graph safe).
//   - Unified 227 KiB `Smem2SmUnified`:
//       bn= 64: 4 acc, 9 stages (400/512 TMEM cols) | bn=128: 3 acc, 8 stages (512/512 TMEM cols)
//       bn=192: 2 acc, 6 stages (480/512 TMEM cols) | bn=240: 2 acc, 6 stages (512/512 TMEM cols)
//
// Included inside the anonymous namespace of `mxfp4_mega_moe.cu` after shared primitives & `MegaMoeParams`.

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ uint32_t get_cta_rank_in_cluster() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t get_sm_id() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void nanosleep_ns(uint32_t ns) {
  asm volatile("nanosleep.u32 %0;" ::"r"(ns));
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}

__device__ __forceinline__ float2 eval_situ_pair_f16x2(
    float g0,
    float g1,
    float u0,
    float u1,
    float act_scale,
    float inv_beta,
    float inv_linear_beta,
    bool has_lb) {
  float tg0, tg1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(tg0) : "f"(g0 * inv_beta));
  asm("tanh.approx.f32 %0, %1;" : "=f"(tg1) : "f"(g1 * inv_beta));
  const __half2 h_s = __float22half2_rn(make_float2(g0 * 0.5f, g1 * 0.5f));
  uint32_t t_s;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t_s) : "r"(*reinterpret_cast<const uint32_t*>(&h_s)));
  const float2 fs = __half22float2(*reinterpret_cast<const __half2*>(&t_s));
  const float z0 = act_scale * tg0 * (fs.x + 1.0f);
  const float z1 = act_scale * tg1 * (fs.y + 1.0f);
  if (has_lb) {
    float tu0, tu1;
    asm("tanh.approx.f32 %0, %1;" : "=f"(tu0) : "f"(u0 * inv_linear_beta));
    asm("tanh.approx.f32 %0, %1;" : "=f"(tu1) : "f"(u1 * inv_linear_beta));
    return make_float2(z0 * tu0, z1 * tu1);
  }
  return make_float2(z0 * u0, z1 * u1);
}

__device__ __forceinline__ __nv_bfloat162 half16_reduce_max_abs_bf16x2(float v0, float v1) {
  const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v0, v1));
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&b) & 0x7FFF7FFFu;
  __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u);
  a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
  a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
  a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 4));
  a = __hmax2(a, __shfl_xor_sync(0xFFFFFFFFu, a, 16));
  return a;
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

__device__ __forceinline__ void mbar_arrive_cluster_relaxed(uint64_t* bar, uint32_t target_cta) {
  const uint32_t rbar = mapa_shared_cluster(to_shared(bar), target_cta);
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(rbar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cluster_relaxed(
    uint64_t* bar, uint32_t target_cta, uint32_t bytes) {
  const uint32_t rbar = mapa_shared_cluster(to_shared(bar), target_cta);
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
               ::"r"(rbar), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta0(uint64_t* bar, uint32_t cta_rank) {
  if (cta_rank == 0u) {
    mbar_arrive(bar);
  } else {
    mbar_arrive_cluster_relaxed(bar, 0u);
  }
}

__device__ __forceinline__ void mbar_wait_parity_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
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
__device__ __forceinline__ void warp_bitonic_sort_128_desc(uint32_t (&v)[4], uint32_t lane_id) {
  auto cmp_swap = [](uint32_t& a, uint32_t& b, bool desc) {
    const bool swap = desc ? (a < b) : (a > b);
    if (swap) {
      const uint32_t t = a;
      a = b;
      b = t;
    }
  };
  auto local_merge_4 = [&](bool desc) {
    cmp_swap(v[0], v[2], desc);
    cmp_swap(v[1], v[3], desc);
    cmp_swap(v[0], v[1], desc);
    cmp_swap(v[2], v[3], desc);
  };
  auto cross_lane_step = [&](uint32_t lane_stride, bool desc) {
    const bool hi = (lane_id & lane_stride) != 0u;
    const bool take_min = desc ? hi : !hi;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t p = __shfl_xor_sync(0xFFFFFFFFu, v[i], lane_stride);
      v[i] = take_min ? ((v[i] < p) ? v[i] : p) : ((v[i] > p) ? v[i] : p);
    }
  };

  cmp_swap(v[0], v[1], true);
  cmp_swap(v[2], v[3], false);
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

constexpr uint32_t kNumThreads2Sm = 512u;  // 4 TMA/MMA/sched/SF + 8 epilogue + 4 pull-dispatch warps
constexpr uint32_t WARP_DISP_START = 12u;
constexpr uint32_t kNumDispWarps = 4u;
constexpr uint32_t kBarEpiWg0 = 4u;
constexpr uint32_t kBarEpiWg1 = 5u;
constexpr uint32_t kBarDisp = 6u;
constexpr uint32_t kPullChunkBytes = 3584u;  // 28*128B (1-chunk pull for H<=3584; 2 chunks for H=7168)
constexpr uint32_t kMaxStages2Sm = 9u;
constexpr uint32_t kMaxAccStages2Sm = 4u;
constexpr uint32_t kMaxSlotsBytes2Sm = 200u * 1024u;  // Exact fit for 9x21KiB, 8x25KiB, 6x30KiB, 6x33KiB
constexpr uint32_t kMaxDomDriftBlocks = 4u;

struct Smem2SmUnified {
  uint8_t slots[kMaxSlotsBytes2Sm];
  union alignas(1024) {
    alignas(1024) uint8_t act_buf[2][2][32][64];    // 8 KiB: [tbuf][wg][row][ch_sw64], 1024B-aligned TMA store
    __nv_bfloat16 fc2_buf[2][16][128];              // 8 KiB: [wg][row][ch], XOR row-parity swizzle
  };
  alignas(128) uint8_t pull_buf[kNumDispWarps][kPullChunkBytes];  // 14 KiB: 1D TMA pull staging [dw][chunk]
  alignas(16) __nv_bfloat162 amax_buf[2][4][16];    // 512 B: [wg][q][pair] warp-pair amax exchange
  union alignas(16) {
    alignas(8) uint8_t s_sf[2][2][32];              // Per-32-row FC1 scale pack [wg][q/2][row]
    struct {
      uint64_t s_peer_addr[240];                    // 1920 B: coalesced precomputed peer combine row base addr
      float s_row_w[240];                           // 960 B:  coalesced preloaded row_weight for full v-block
      uint8_t s_is_rem[240];                        // 240 B:  coalesced precomputed remote rank flag
    };
  };
  alignas(16) Info2Sm info[kInfoDepth2Sm];
  uint64_t full[kMaxStages2Sm];
  uint64_t empty[kMaxStages2Sm];
  uint64_t tmem_full[kMaxAccStages2Sm];
  uint64_t tmem_empty[kMaxAccStages2Sm];
  uint64_t info_full[kInfoDepth2Sm];
  uint64_t info_empty[kInfoDepth2Sm];
  uint64_t pull_mbar[kNumDispWarps];
  uint64_t phase_a_done;
  uint64_t plan_ready;
  uint32_t tmem_base;
  uint32_t use_wide;
};
static_assert(sizeof(Smem2SmUnified) + 1024u <= kSmemBudget, "Unified 2-SM SMEM exceeds Blackwell 227 KiB budget");

template <uint32_t kBlockN>
struct Smem2SmCfg {
  static_assert(kBlockN % 16u == 0u && kBlockN >= 64u && kBlockN <= 240u, "2-SM requires kBlockN in {64..240} % 16");
  static constexpr uint32_t kABoxBytes = 128u * 128u;
  static constexpr uint32_t kHalfBBoxBytes = (kBlockN / 2u) * 128u;
  static constexpr uint32_t kSfSlotBytes = (kBlockN <= 128u) ? (2u * kAtomBytes) : (4u * kAtomBytes);
  static constexpr uint32_t kSlotBytes = kABoxBytes + kHalfBBoxBytes + kSfSlotBytes;
  static_assert(kSlotBytes % 1024u == 0u, "kSlotBytes must preserve 1024B SWIZZLE_128B alignment");
  static constexpr uint32_t kStages = kMaxSlotsBytes2Sm / kSlotBytes;
  static_assert(kStages >= 2u && kStages <= kMaxStages2Sm, "2-SM stage count out of bounds");
  static constexpr uint32_t kAccStages = (kBlockN == 64u) ? 4u : ((kBlockN == 128u) ? 3u : 2u);
  static constexpr uint32_t kSfTmemSlots = (kAccStages * kBlockN + 16u * kStages <= 512u) ? kStages : 2u;
  static constexpr uint32_t kSfbAtoms = (kBlockN > 128u) ? 2u : 1u;
  static constexpr uint32_t kSfCol = kAccStages * kBlockN;
  static constexpr uint32_t kTmemNeed = kSfCol + 16u * kSfTmemSlots;
  static_assert(kTmemNeed <= 512u, "2-SM TMEM exceeds 512 columns");

  __device__ __forceinline__ static uint8_t* a(Smem2SmUnified& smem, uint32_t s) {
    return smem.slots + s * kSlotBytes;
  }
  __device__ __forceinline__ static uint8_t* b(Smem2SmUnified& smem, uint32_t s) {
    return a(smem, s) + kABoxBytes;
  }
  __device__ __forceinline__ static uint8_t* sfa(Smem2SmUnified& smem, uint32_t s) {
    return b(smem, s) + kHalfBBoxBytes;
  }
  __device__ __forceinline__ static uint8_t* sfb(Smem2SmUnified& smem, uint32_t s) {
    return sfa(smem, s) + kAtomBytes;
  }
};

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kBlockN>
__device__ __forceinline__ void init_smem_mbarriers_2sm(Smem2SmUnified& smem) {
  using Cfg = Smem2SmCfg<kBlockN>;
#pragma unroll
  for (uint32_t s = 0u; s < Cfg::kStages; ++s) {
    mbar_init(&smem.full[s], 4u);  // CTA0 TMA_W + CTA0 TMA_X + CTA1 2CTA-TMA_W + CTA1 2CTA-TMA_X -> CTA 0 full[s]
    mbar_init(&smem.empty[s], 1u);
  }
#pragma unroll
  for (uint32_t i = 0u; i < Cfg::kAccStages; ++i) {
    mbar_init(&smem.tmem_full[i], 1u);
    mbar_init(&smem.tmem_empty[i], 16u);  // 8 epi warps x 2 CTAs
  }
#pragma unroll
  for (uint32_t i = 0u; i < kInfoDepth2Sm; ++i) {
    mbar_init(&smem.info_full[i], 1u);
    mbar_init(&smem.info_empty[i], 3u);  // CTA0 MMA + CTA0 EPI + CTA1 EPI
  }
#pragma unroll
  for (uint32_t i = 0u; i < kNumDispWarps; ++i) {
    mbar_init(&smem.pull_mbar[i], 1u);
  }
}

__device__ __forceinline__ uint32_t select_reg4(const uint32_t (&r)[4], uint32_t idx) {
  switch (idx) {
    case 0u: return r[0];
    case 1u: return r[1];
    case 2u: return r[2];
    default: return r[3];
  }
}

__device__ __forceinline__ uint32_t balanced_blk_stride(uint32_t c, uint32_t nv, uint32_t block_n) {
  return (nv > 1u) ? ((div_ceil_u32(c, nv) + 15u) & ~15u) : block_n;
}

__device__ __forceinline__ uint32_t wait_recv_cnt_sum_2sm(const uint64_t* __restrict__ addr, uint32_t ep) {
  uint64_t v64 = load_acquire_sys_u64(addr);
  while (static_cast<uint32_t>(v64 >> 32) != ep) {
    nanosleep_ns(64u);
    v64 = load_acquire_sys_u64(addr);
  }
  return static_cast<uint32_t>(v64);
}

__device__ __forceinline__ void load_and_sort_recv_cnts_2sm(
    const uint64_t* __restrict__ my_recv_cnt_sum,
    uint32_t E_local,
    uint32_t ep,
    uint32_t lane_id,
    bool use_lpt,
    uint32_t (&reg_cnt)[4]) {
  if (use_lpt) {
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t le = 4u * lane_id + i;
      reg_cnt[i] = (le < E_local) ? ((wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep) << 7) | (127u - le)) : 0u;
    }
    warp_bitonic_sort_128_desc(reg_cnt, lane_id);
  } else {
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
      const uint32_t le = g * 32u + lane_id;
      reg_cnt[g] = (le < E_local) ? wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep) : 0u;
    }
    for (uint32_t le = 128u + lane_id; le < E_local; le += 32u) {
      (void)wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep);
    }
  }
}

__device__ __forceinline__ void exec_2sm_phase_a(
    Smem2SmUnified& smem,
    const MegaMoeParams& p,
    uint32_t slot,
    uint32_t dw,
    uint32_t lane_id) {
  const uint32_t ep = p.ep_size;
  const uint32_t rank = p.ep_rank;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = ep * E_local;
  const uint32_t dtid = dw * 32u + lane_id;
  const uint32_t gtid_d = blockIdx.x * (kNumDispWarps * 32u) + dtid;
  const uint32_t total_dthreads = gridDim.x * (kNumDispWarps * 32u);
  const uint32_t total_local_slots = p.T_local * p.K;
  const int32_t base_off = (ep == 1u) ? static_cast<int32_t>(p.expert_offset) : 0;
  const uint64_t my_symm_base = p.peer_bases[rank];
  uint64_t* const my_send_cnt =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_send_cnt_off) + size_t(slot) * size_t(E_glob);
  const int32_t* const my_disp_ids =
      reinterpret_cast<const int32_t*>(my_symm_base + p.dispatch_ids_off) +
      size_t(slot * p.slot_tokens + rank * p.T_local) * size_t(p.K);
  uint32_t* const smem_ecnt = reinterpret_cast<uint32_t*>(smem.slots);

  // Phase A1: SM-local histogram
  for (uint32_t ge = dtid; ge < E_glob; ge += kNumDispWarps * 32u) {
    smem_ecnt[ge] = 0u;
  }
  bar_sync(kBarDisp, kNumDispWarps * 32u);
  for (uint32_t s = gtid_d; s < total_local_slots; s += total_dthreads) {
    const int32_t raw_id = my_disp_ids[s];
    if (raw_id >= base_off) {
      const uint32_t ge = static_cast<uint32_t>(raw_id - base_off);
      if (ge < E_glob) {
        atomicAdd_block(&smem_ecnt[ge], 1u);
      }
    }
  }
  bar_sync(kBarDisp, kNumDispWarps * 32u);

  // Phase A2: cross-SM reduction; last SM pushes rank count to owner rank's recv_cnt & recv_cnt_sum
  for (uint32_t ge = dtid; ge < E_glob; ge += kNumDispWarps * 32u) {
    const uint32_t cnt = smem_ecnt[ge];
    const uint64_t send_v = (1ull << 32) | uint64_t(cnt);
    const uint64_t old = atomic_add_relaxed_gpu_u64(my_send_cnt + ge, send_v);
    smem_ecnt[ge] = static_cast<uint32_t>(old);
    if (static_cast<uint32_t>(old >> 32) == gridDim.x - 1u) {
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
      st_relaxed_sys_u64(peer_rc, status);
      red_add_relaxed_sys_u64(peer_rcs, status);
    }
  }
  bar_sync(kBarDisp, kNumDispWarps * 32u);
  // Ensure local dispatch_x/sf/w written by Phase 0 are sys-visible before publishing pull_src_idx
  fence_acq_rel_sys();

  // Phase A3: scatter (token*K + k + 1) directly to owner ranks' pull_src_idx slots
  const size_t src_slot_base_elems = size_t(slot) * size_t(E_glob) * size_t(p.pull_src_stride);
  for (uint32_t s = gtid_d; s < total_local_slots; s += total_dthreads) {
    const int32_t raw_id = my_disp_ids[s];
    if (raw_id >= base_off) {
      const uint32_t ge = static_cast<uint32_t>(raw_id - base_off);
      if (ge < E_glob) {
        const uint32_t dst_slot = atomicAdd_block(&smem_ecnt[ge], 1u);
        const uint32_t dst_r = (ep == 1u) ? 0u : (ge / E_local);
        const uint32_t dst_le = ge - dst_r * E_local;
        uint32_t* const dst_ptr =
            reinterpret_cast<uint32_t*>(p.peer_bases[dst_r] + p.pull_src_idx_off) +
            src_slot_base_elems + (size_t(dst_le) * size_t(ep) + rank) * size_t(p.pull_src_stride) + dst_slot;
        st_relaxed_sys_u32(dst_ptr, s + 1u);
      }
    }
  }
  // All 128 dispatch threads finished reading smem.slots -> release it to WARP_TMA!
  mbar_arrive(&smem.phase_a_done);
}

template <uint32_t kBlockN>
__device__ __forceinline__ void exec_2sm_warp_tma(
    Smem2SmUnified& smem,
    const CUtensorMap& tmap_w13,
    const CUtensorMap& tmap_w2,
    const SfTmaMaps& sf_maps,
    const MegaMoeParams& p,
    uint32_t cta_rank,
    bool check_phase_a) {
  using Cfg = Smem2SmCfg<kBlockN>;
  if (check_phase_a) {
    mbar_wait_parity_cta(&smem.phase_a_done, 0u);
  }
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

  while (true) {
    mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm& inf = smem.info[iring.stage];
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    if ((n_fc1 | n_fc2) == 0u) break;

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
      mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
      uint64_t* const bar = &smem.full[ring.stage];
      const int32_t x_coord = static_cast<int32_t>(st << 7);
      const int32_t y_sf = y_sf_base + static_cast<int32_t>(st);
      if (cta_rank == 0u) {
        mbar_arrive_expect_tx(bar, kWeightPairTx);
        tma_load_2d_hint(to_shared(Cfg::a(smem, ring.stage)), tmap_w, x_coord, y_w, bar, policy);
        tma_load_2d_hint(to_shared(Cfg::sfa(smem, ring.stage)), tmap_wsf, x_sf, y_sf, bar, policy);
      } else {
        const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
        mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, kWeightPairTx);
        tma_load_2d_hint_2cta(to_shared(Cfg::a(smem, ring.stage)), tmap_w, x_coord, y_w, bar0, policy);
        tma_load_2d_hint_2cta(to_shared(Cfg::sfa(smem, ring.stage)), tmap_wsf, x_sf, y_sf, bar0, policy);
      }
      ring.advance();
    }
  }
}

template <uint32_t kBlockN>
__device__ __forceinline__ void exec_2sm_warp_sched(
    Smem2SmUnified& smem,
    const MegaMoeParams& p,
    const uint32_t (&reg_cnt)[4],
    const uint64_t* __restrict__ my_recv_cnt_sum,
    bool use_lpt,
    uint32_t num_clusters,
    uint32_t lane_id) {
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

  uint32_t lpt_nv[4] = {0u, 0u, 0u, 0u};
  uint32_t lane_nv_sum = 0u;
  uint32_t lpt_lane_v0 = 0u;
  uint32_t num_v = 0u;
  if (use_lpt) {
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t c = reg_cnt[i] >> 7;
      lpt_nv[i] = (c > 0u) ? div_ceil_u32(c, kBlockN) : 0u;
      lane_nv_sum += lpt_nv[i];
    }
    uint32_t inc_nv = lane_nv_sum;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, inc_nv, off);
      if (lane_id >= off) inc_nv += up;
    }
    lpt_lane_v0 = inc_nv - lane_nv_sum;
    num_v = __shfl_sync(0xFFFFFFFFu, inc_nv, 31);
  } else {
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
      const uint32_t le = g * 32u + lane_id;
      const uint32_t c = (le < E_local) ? reg_cnt[g] : 0u;
      if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
    }
    for (uint32_t le = 128u + lane_id; le < E_local; le += 32u) {
      const uint32_t c = static_cast<uint32_t>(my_recv_cnt_sum[le]);
      if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
    }
    num_v = __reduce_add_sync(0xFFFFFFFFu, lane_nv_sum);
  }

  Ring<kInfoDepth2Sm> iring;
  const bool use_2dom = ((num_m128 & 1u) == 0u) && ((num_fc2_items & 1u) == 0u) && (num_clusters >= 4u);
  const uint32_t dom = use_2dom ? ((get_sm_id() >> 1) & 1u) : 0u;
  const uint32_t other_dom = dom ^ 1u;
  const uint32_t b1_dom = use_2dom ? (num_m128 >> 1) : num_m128;
  const uint32_t b2_dom = use_2dom ? (num_fc2_items >> 1) : num_fc2_items;
  const uint32_t tot_fc1_dom = num_v * b1_dom;
  const uint32_t tot_fc2_dom = num_v * b2_dom;
  const uint32_t lead_v = div_ceil_u32(num_clusters, num_fc2_items) + 1u;
  const uint32_t warmup_fc1 = div_ceil_u32(lead_v * num_m128, num_clusters) + 1u;
  int32_t bres = -static_cast<int32_t>(warmup_fc1 * b2_dom);
  bool fc1_done = (tot_fc1_dom == 0u);
  bool fc2_done = (tot_fc2_dom == 0u);

  auto publish_info_ready = [&](const Info2Sm& val) {
    smem.info[iring.stage] = val;
    const uint4 val4 = *reinterpret_cast<const uint4*>(&val);
    uint4* dst4 = reinterpret_cast<uint4*>(&smem.info[iring.stage]);
    mbar_arrive(&smem.info_full[iring.stage]);
    mbar_arrive_expect_tx_cluster_relaxed(&smem.info_full[iring.stage], 1u, sizeof(Info2Sm));
    st_async_cluster_u4(dst4, 1u, val4, &smem.info_full[iring.stage]);
  };
  auto claim_domain = [&](uint32_t* ptr, uint32_t tot_dom, uint32_t b_dom, uint32_t& out_v, uint32_t& out_tile) {
    uint32_t d_pick = dom;
    if (use_2dom) {
      // Preserve dual-die L2 locality while capping cross-domain drift so l2_empty never stalls.
      const uint32_t my_c = load_relaxed_u32(ptr + dom);
      const uint32_t ot_c = load_relaxed_u32(ptr + other_dom);
      if (my_c >= ot_c + kMaxDomDriftBlocks * b_dom) d_pick = other_dom;
    }
    uint32_t c = atomic_add_relaxed_gpu(ptr + d_pick, 1u);
    if (c < tot_dom) {
      out_v = c / b_dom;
      out_tile = d_pick * b_dom + (c - out_v * b_dom);
      return true;
    }
    if (use_2dom) {
      const uint32_t d_alt = d_pick ^ 1u;
      c = atomic_add_relaxed_gpu(ptr + d_alt, 1u);
      if (c < tot_dom) {
        out_v = c / b_dom;
        out_tile = d_alt * b_dom + (c - out_v * b_dom);
        return true;
      }
    }
    return false;
  };

  while (true) {
    uint32_t mode = 2u;  // 0=FC2, 1=FC1, 2=DONE
    uint32_t v = 0u;
    uint32_t tile = 0u;
    if (lane_id == 0u) {
      mbar_wait_parity_cta(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      while (true) {
        bool want_fc1 = false;
        if (!fc1_done && !fc2_done) {
          if (bres < 0) {
            want_fc1 = true;
          } else {
            const uint32_t c1_d0 = load_relaxed_u32(claim1_ptr + 0u);
            const uint32_t c1_d1 = use_2dom ? load_relaxed_u32(claim1_ptr + 1u) : tot_fc1_dom;
            const uint32_t c1_min = (c1_d0 < c1_d1) ? c1_d0 : c1_d1;
            const uint32_t c2_d0 = load_relaxed_u32(claim2_ptr + 0u);
            const uint32_t c2_d1 = use_2dom ? load_relaxed_u32(claim2_ptr + 1u) : 0u;
            const uint32_t c2_max = (c2_d0 > c2_d1) ? c2_d0 : c2_d1;
            const bool has_lead =
                (c1_min >= tot_fc1_dom) || ((c1_min / b1_dom) >= (c2_max / b2_dom) + lead_v);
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
          if (claim_domain(claim1_ptr, tot_fc1_dom, b1_dom, v, tile)) {
            mode = 1u;
            bres += static_cast<int32_t>(b2_dom);
            break;
          }
          fc1_done = true;
        } else {
          if (claim_domain(claim2_ptr, tot_fc2_dom, b2_dom, v, tile)) {
            mode = 0u;
            bres -= static_cast<int32_t>(b1_dom);
            break;
          }
          fc2_done = true;
        }
      }
      if (mode == 0u) {
        const uint32_t req_c1 = (v + 1u) * b1_dom;
        while (load_relaxed_u32(claim1_ptr + 0u) < req_c1) {
          nanosleep_ns(64u);
        }
        if (use_2dom) {
          while (load_relaxed_u32(claim1_ptr + 1u) < req_c1) {
            nanosleep_ns(64u);
          }
        }
      }
    }
    mode = __shfl_sync(0xFFFFFFFFu, mode, 0);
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
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          const uint32_t nv = lpt_nv[i];
          if (rel < nv) {
            const uint32_t key = reg_cnt[i];
            const uint32_t c = key >> 7;
            const uint32_t blk_stride = balanced_blk_stride(c, nv, kBlockN);
            const uint32_t rem = (c > rel * blk_stride) ? (c - rel * blk_stride) : 0u;
            own_e = 127u - (key & 127u);
            own_valid_n = (rem < blk_stride) ? rem : blk_stride;
            own_reused = (nv > 1u) ? 1u : 0u;
            break;
          }
          rel -= nv;
        }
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
    }
  }
}

template <uint32_t kBlockN, uint32_t kMapBlockN>
__device__ __forceinline__ void exec_2sm_warp_sf(
    Smem2SmUnified& smem,
    const CUtensorMap& tmap_x,
    const CUtensorMap& tmap_act,
    const PartialTmaMaps<kMapBlockN>& partial_maps,
    const SfTmaMaps& sf_maps,
    const MegaMoeParams& p,
    uint32_t cta_rank) {
  using Cfg = Smem2SmCfg<kBlockN>;
  const uint32_t ring_blocks = p.act_ring_blocks;
  const uint32_t num_fc1_k128 = p.H >> 7;
  const uint32_t num_fc2_stages = p.I_local >> 7;
  uint64_t* const l2_full_mask = reinterpret_cast<uint64_t*>(p.counters);
  uint32_t* const l1_full = p.counters + 5u * ring_blocks;
  Ring<Cfg::kStages> ring;
  Ring<kInfoDepth2Sm> iring;

  while (true) {
    mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm& inf = smem.info[iring.stage];
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    const uint32_t n_tok = n_fc1 | n_fc2;
    if (n_tok == 0u) break;

    const uint32_t v = inf.v;
    const uint32_t k_end = inf.k_end;
    const uint32_t eff_n = (n_tok + 15u) & ~15u;
    const uint32_t half_n = eff_n >> 1;
    const uint32_t b_row_off = (cta_rank == 0u) ? 0u : half_n;
    const uint32_t b_tx_bytes = half_n * 128u;
    const bool load_sfb1 = (Cfg::kSfbAtoms == 2u && n_tok > 128u);
    const uint32_t sfb_tx = load_sfb1 ? (2u * kAtomBytes) : kAtomBytes;
    const uint32_t act_pair_tx = b_tx_bytes + sfb_tx;
    const uint32_t ring_v = v % ring_blocks;
    const uint32_t gen_v = v / ring_blocks;
    const int32_t b_row = static_cast<int32_t>(ring_v * kBlockN + b_row_off);
    iring.advance();

    auto issue_act_stage = [&](uint32_t st, const CUtensorMap* tmap_b, const CUtensorMap* tmap_sfb, int32_t sf_y) {
      mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
      uint64_t* const bar = &smem.full[ring.stage];
      const int32_t x_coord = static_cast<int32_t>(st << 7);
      if (cta_rank == 0u) {
        mbar_arrive_expect_tx(bar, act_pair_tx);
        tma_load_2d(to_shared(Cfg::b(smem, ring.stage)), tmap_b, x_coord, b_row, bar);
        tma_load_2d(to_shared(Cfg::sfb(smem, ring.stage)), tmap_sfb, 0, sf_y, bar);
        if constexpr (Cfg::kSfbAtoms == 2u) {
          if (load_sfb1) {
            tma_load_2d(to_shared(Cfg::sfb(smem, ring.stage) + kAtomBytes), tmap_sfb, 128, sf_y, bar);
          }
        }
      } else {
        const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
        mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, act_pair_tx);
        tma_load_2d_2cta(to_shared(Cfg::b(smem, ring.stage)), tmap_b, x_coord, b_row, bar0);
        tma_load_2d_2cta(to_shared(Cfg::sfb(smem, ring.stage)), tmap_sfb, 0, sf_y, bar0);
        if constexpr (Cfg::kSfbAtoms == 2u) {
          if (load_sfb1) {
            tma_load_2d_2cta(to_shared(Cfg::sfb(smem, ring.stage) + kAtomBytes), tmap_sfb, 128, sf_y, bar0);
          }
        }
      }
      ring.advance();
    };

    if (n_fc1 > 0u) {
      const uint32_t need_l1 = (gen_v + 1u) * kBlockN;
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
      const uint64_t expected_mask = (gen_v & 1u) ? 0ull : ~0ull;
      uint64_t pend0 = ~0ull;
      uint64_t pend1 = ~0ull;

      for (uint32_t st = 0u; st < k_end; ++st) {
        const uint32_t w_idx = st >> 5;
        const uint64_t bit_mask = 3ull << ((st & 31u) << 1);
        uint64_t& pend = (w_idx == 0u) ? pend0 : pend1;
        if (pend & bit_mask) {
          const uint64_t* const mptr = l2_full_mask + size_t(ring_v) * 2u + w_idx;
          pend = load_acquire_u64(mptr) ^ expected_mask;
          while (pend & bit_mask) {
            nanosleep_ns(64u);
            pend = load_acquire_u64(mptr) ^ expected_mask;
          }
          fence_proxy_async_global();
        }
        issue_act_stage(st, tmap_b, &sf_maps.act, sf_y_base + static_cast<int32_t>(st));
      }
    }
  }
}

template <uint32_t kBlockN>
__device__ __forceinline__ void exec_2sm_warp_mma(Smem2SmUnified& smem, uint32_t tmem_base) {
  using Cfg = Smem2SmCfg<kBlockN>;
  Ring<Cfg::kStages> ring;
  Ring<kInfoDepth2Sm> iring;
  Ring<Cfg::kAccStages> acc;
  uint32_t sf_slot = 0u;

  TCGen05::MxInstrDesc idesc{};
  idesc.a_format = 5u;
  idesc.b_format = 0u;
  idesc.n_dim = kBlockN >> 3;
  idesc.scale_format = 1u;
  idesc.m_dim = 256u >> 4;  // M = 256 for cta_group::2!

  while (true) {
    mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm& inf = smem.info[iring.stage];
    const uint32_t n_tok = inf.n_fc1 | inf.n_fc2;
    if (n_tok == 0u) break;
    const uint32_t k_end = inf.k_end;
    const uint32_t eff_n = (n_tok + 15u) & ~15u;
    const auto id_n = idesc.with_n_dim(eff_n >> 3);

    mbar_wait_parity_cta(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
    TCGen05::fence_after_thread_sync();
    const uint32_t taddr_d = tmem_base + acc.stage * kBlockN;

    for (uint32_t st = 0u; st < k_end; ++st) {
      mbar_wait_parity_cta(&smem.full[ring.stage], ring.phase);
      TCGen05::fence_after_thread_sync();
      const uint32_t sf_idx = (Cfg::kSfTmemSlots == Cfg::kStages) ? ring.stage : sf_slot;
      sf_slot ^= 1u;
      const uint32_t sf_col = tmem_base + Cfg::kSfCol + sf_idx * 16u;
      tcgen05_cp_32x128b_warpx4_2sm(sf_col + 0u, TCGen05::make_desc_sf_chunk(Cfg::sfa(smem, ring.stage)).bits);
      tcgen05_cp_32x128b_warpx4_2sm(sf_col + 8u, TCGen05::make_desc_sf_chunk(Cfg::sfb(smem, ring.stage)).bits);
      if constexpr (Cfg::kSfbAtoms == 2u) {
        if (n_tok > 128u) {
          tcgen05_cp_32x128b_warpx4_2sm(
              sf_col + 12u, TCGen05::make_desc_sf_chunk(Cfg::sfb(smem, ring.stage) + kAtomBytes).bits);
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
            sf_col + 8u,
            accum);
      }
      tcgen05_commit_2sm_mcast(&smem.empty[ring.stage], 0x3u);
      ring.advance();
    }

    mbar_arrive(&smem.info_empty[iring.stage]);
    iring.advance();
    tcgen05_commit_2sm_mcast(&smem.tmem_full[acc.stage], 0x3u);
    acc.advance();
  }
}

template <bool kActSitu, uint32_t kPairs>
__device__ __forceinline__ void fc1_act_reduce_half(
    const float* d_half,
    uint32_t valid_in_half,
    bool is_up_lane,
    float act_scale,
    const MegaMoeParams& p,
    bool has_lb,
    float* y_out,
    __nv_bfloat162* amax_out) {
  constexpr uint32_t kHalfCols = 2u * kPairs;
#pragma unroll
  for (uint32_t p2 = 0u; p2 < kPairs; ++p2) {
    const uint32_t i0 = 2u * p2;
    const uint32_t i1 = i0 + 1u;
    const float send0 = is_up_lane ? d_half[i0] : d_half[kHalfCols + i0];
    const float send1 = is_up_lane ? d_half[i1] : d_half[kHalfCols + i1];
    const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
    const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
    const float g0 = is_up_lane ? peer0 : d_half[i0];
    const float g1 = is_up_lane ? peer1 : d_half[i1];
    const float u0 = is_up_lane ? d_half[kHalfCols + i0] : peer0;
    const float u1 = is_up_lane ? d_half[kHalfCols + i1] : peer1;
    float val0, val1;
    if constexpr (kActSitu) {
      const float2 v01 = eval_situ_pair_f16x2(g0, g1, u0, u1, act_scale, p.inv_beta, p.inv_linear_beta, has_lb);
      val0 = (i0 < valid_in_half) ? v01.x : 0.0f;
      val1 = (i1 < valid_in_half) ? v01.y : 0.0f;
    } else {
      val0 = (i0 < valid_in_half)
                 ? eval_activation(g0, u0, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f;
      val1 = (i1 < valid_in_half)
                 ? eval_activation(g1, u1, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                 : 0.0f;
    }
    y_out[i0] = val0;
    y_out[i1] = val1;
    amax_out[p2] = half16_reduce_max_abs_bf16x2(val0, val1);
  }
}

template <uint32_t kPairs>
__device__ __forceinline__ void fc1_quant_pairs(
    const float* y,
    const __nv_bfloat162* amax_bf,
    const __nv_bfloat162* peer_bf,
    uint16_t (&qp)[kPairs],
    uint16_t (&sf_arr)[kPairs]) {
  constexpr float kInv448 = 1.0f / 448.0f;
#pragma unroll
  for (uint32_t p2 = 0u; p2 < kPairs; ++p2) {
    const uint32_t k0 = 2u * p2;
    const float2 af = __bfloat1622float2(__hmax2(amax_bf[p2], peer_bf[p2]));
    uint16_t sf01;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf01) : "f"(af.y * kInv448), "f"(af.x * kInv448));
    sf_arr[p2] = sf01;
    const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
    const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
    const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
    const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
    qp[p2] = cvt_f32x2_to_e4m3x2(y[k0] * inv0, y[k0 + 1u] * inv1);
  }
}

template <uint32_t kPairs>
__device__ __forceinline__ void fc2_pack_partial_to_smem(
    __nv_bfloat16 (&fc2_wg)[16][128],
    const float* d0,
    const float* s_row_w,
    uint32_t n_base,
    uint32_t n_tok,
    uint32_t is_odd,
    uint32_t ch_pair_sw) {
#pragma unroll
  for (uint32_t p2 = 0u; p2 < kPairs; ++p2) {
    const uint32_t r0 = 2u * p2;
    if (n_base + r0 < n_tok) {
      const float a0 = d0[r0] * s_row_w[n_base + r0];
      const float a1 = (n_base + r0 + 1u < n_tok) ? (d0[r0 + 1u] * s_row_w[n_base + r0 + 1u]) : 0.0f;
      const float send_v = is_odd ? a0 : a1;
      const float recv_v = __shfl_xor_sync(0xFFFFFFFFu, send_v, 1);
      const float v0 = is_odd ? recv_v : a0;
      const float v1 = is_odd ? a1 : recv_v;
      *reinterpret_cast<__nv_bfloat162*>(&fc2_wg[r0 + is_odd][ch_pair_sw]) =
          __float22bfloat162_rn(make_float2(v0, v1));
    }
  }
}

__device__ __forceinline__ void fc2_reduce_row(
    const Smem2SmUnified& smem,
    uint32_t wg,
    uint32_t smem_row,
    uint32_t tok_row,
    uint32_t col_v8,
    uint32_t col_v8_sw) {
  const uint4 v_bf = *reinterpret_cast<const uint4*>(&smem.fc2_buf[wg][smem_row][col_v8_sw * 8u]);
  const uint64_t addr = smem.s_peer_addr[tok_row] + uint64_t(col_v8) * 16ull;
  red_sys_v4_bf16x2(addr, v_bf.x, v_bf.y, v_bf.z, v_bf.w, smem.s_is_rem[tok_row] != 0u);
}

template <bool kActSitu, uint32_t kSfbRowAtoms>
__device__ __forceinline__ void exec_2sm_epilogue(
    Smem2SmUnified& smem,
    const CUtensorMap& tmap_act_store,
    const MegaMoeParams& p,
    uint32_t tmem_base,
    uint32_t slot,
    uint32_t cta_rank,
    uint32_t epi_warp,
    uint32_t lane_id,
    uint32_t block_n,
    uint32_t acc_stages) {
  const uint32_t H = p.H;
  const uint32_t ring_blocks = p.act_ring_blocks;
  const uint32_t num_h_tiles = H >> 7;
  const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
  const uint32_t num_fc2_stages = p.I_local >> 7;
  uint64_t* const l2_full_mask = reinterpret_cast<uint64_t*>(p.counters);
  uint32_t* const l2_empty = p.counters + 4u * ring_blocks;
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
  uint32_t acc_stage = 0u;
  uint32_t acc_phase = 0u;
  Ring<kInfoDepth2Sm> iring;

  // FC1 constants
  const bool is_up_lane = (lane_id & 8u) != 0u;
  const uint32_t c_in_warp = (lane_id & 7u) | ((lane_id >> 1) & 8u);
  const uint32_t g4 = lane_id & 3u;
  const uint32_t r_in_4 = ((g4 & 1u) << 1) | (g4 >> 1);
  const uint32_t r_half = is_up_lane ? 8u : 0u;
  const uint32_t col4_in_64 = q * 16u + (c_in_warp & ~3u);
  const uint32_t row0_local = r_half + r_in_4;
  const uint32_t row1_local = row0_local + 4u;
  const uint32_t col4_sw0 = col4_in_64 ^ (((row0_local >> 1) & 3u) << 4);
  const uint32_t col4_sw1 = col4_in_64 ^ (((row1_local >> 1) & 3u) << 4);
  const uint32_t r_half_tail = is_up_lane ? 4u : 0u;
  const uint32_t tail_row_local = wg * 8u + r_half_tail + r_in_4;
  const uint32_t tail_col4_sw = col4_in_64 ^ (((tail_row_local >> 1) & 3u) << 4);

  // FC2 constants
  const uint32_t is_odd = lane_id & 1u;
  const uint32_t ch_pair_sw = (q * 32u + (lane_id & ~1u)) ^ (is_odd << 5);
  const uint32_t wg_tid = q * 32u + lane_id;
  const uint32_t epi_tid = epi_warp * 32u + lane_id;
  const uint32_t col_v8 = wg_tid & 15u;
  const uint32_t row_off = wg_tid >> 4;
  const uint32_t col_v8_sw = col_v8 ^ ((row_off & 1u) << 2);
  const uint32_t my_rank = p.ep_rank;
  const uint64_t comb_slot_off =
      p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;

  auto release_tmem = [&]() {
    TCGen05::fence_before_thread_sync();
    if (lane_id == 0u) mbar_arrive_cta0(&smem.tmem_empty[acc_stage], cta_rank);
  };

  while (true) {
    mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
    const Info2Sm& inf = smem.info[iring.stage];
    const uint32_t v = inf.v;
    const uint32_t tile = inf.tile;
    const uint32_t n_fc1 = inf.n_fc1;
    const uint32_t n_fc2 = inf.n_fc2;
    if ((n_fc1 | n_fc2) == 0u) break;

    fence_proxy_async_shared();
    bar_sync(kBarEpiAll, 256u);
    if (epi_warp == 0u && lane_id == 0u) {
      mbar_arrive_cta0(&smem.info_empty[iring.stage], cta_rank);
    }
    iring.advance();

    const uint32_t ring_v = v % ring_blocks;
    if (n_fc1 > 0u) {
      // ---- FC1 Epilogue: paired bf16x2 amax + balanced 8+8 odd-sub split + overlapped act_sf + TMA store ----
      const uint32_t n_tok = n_fc1;
      const uint32_t gen_v = v / ring_blocks;
      mbar_wait_parity_cta(&smem.tmem_full[acc_stage], acc_phase);
      TCGen05::fence_after_thread_sync();
      if (epi_warp == 0u && elect_one_lane()) {
        red_async_release_add(l1_empty + ring_v, 1u);
      }
      if (gen_v > 0u) {
        if (epi_warp == 0u && elect_one_lane()) {
          const uint32_t need_empty = gen_v * (2u * num_fc2_items);
          while (load_acquire_u32(l2_empty + ring_v) < need_empty) {
            nanosleep_ns(64u);
          }
        }
        bar_sync(kBarEpiAll, 256u);
      }
      const uint32_t taddr = tmem_base + acc_stage * block_n + ((q * 32u) << 16);
      const uint32_t out_ch_base = tile * 128u + cta_rank * 64u;
      const uint32_t ring_row_base = ring_v * block_n;
      uint8_t* const act_sf_k =
          p.act_sf + (size_t(ring_v) * size_t(num_fc2_stages) + size_t(tile)) * (kSfbRowAtoms * kAtomBytes);

      const float act_scale = has_lb ? (p.half_beta * p.linear_beta) : p.half_beta;
      const uint32_t n_subs = div_ceil_u32(n_tok, 16u);
      const uint32_t even_32 = (n_subs >> 1) & ~1u;
      const uint32_t rem_subs = n_subs - (even_32 << 1);  // in {0, 1, 2, 3}
      uint32_t tbuf = 0u;
      uint32_t tma_issued = 0u;

      auto quant_store_16 = [&](uint32_t h16, const float* y8, const __nv_bfloat162* amax4) {
        const uint32_t row_off16 = h16 * 16u;
        const uint4 peer_u4 =
            *reinterpret_cast<const uint4*>(&smem.amax_buf[wg][q ^ 1u][h16 * 8u + (r_half >> 1)]);
        uint16_t qp[4], sf_arr[4];
        fc1_quant_pairs<4u>(y8, amax4, reinterpret_cast<const __nv_bfloat162*>(&peer_u4), qp, sf_arr);
        if ((q & 1u) == 0u && (lane_id == 0u || lane_id == 8u)) {
          *reinterpret_cast<uint64_t*>(&smem.s_sf[wg][q >> 1][row_off16 + r_half]) =
              *reinterpret_cast<const uint64_t*>(sf_arr);
        }
        const uint32_t w0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
        const uint32_t w1 = uint32_t(qp[2]) | (uint32_t(qp[3]) << 16);
        *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][wg][row_off16 + row0_local][col4_sw0]) =
            transpose_4x4_bytes(w0, g4);
        *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][wg][row_off16 + row1_local][col4_sw1]) =
            transpose_4x4_bytes(w1, g4);
      };

      // Primary 32-row batched loop
#pragma unroll 1
      for (uint32_t sub32 = wg; sub32 < even_32; sub32 += 2u) {
        const uint32_t n_base = sub32 * 32u;
        float d_tmp[32];
        TCGen05::ld_32x32b<32u>(taddr + n_base, d_tmp);
        TCGen05::wait_ld();
        if (rem_subs == 0u && sub32 + 2u >= even_32) release_tmem();

        float y[16];
        __nv_bfloat162 amax_bf[8];
#pragma unroll
        for (uint32_t h16 = 0u; h16 < 2u; ++h16) {
          const uint32_t nb = n_base + h16 * 16u;
          const uint32_t valid_in_half = (n_tok > nb + r_half) ? (n_tok - (nb + r_half)) : 0u;
          fc1_act_reduce_half<kActSitu, 4u>(
              d_tmp + h16 * 16u, valid_in_half, is_up_lane, act_scale, p, has_lb, y + h16 * 8u, amax_bf + h16 * 4u);
        }
        if (lane_id == 0u) {
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][0]) = *reinterpret_cast<const uint4*>(&amax_bf[0]);
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][8]) = *reinterpret_cast<const uint4*>(&amax_bf[4]);
        } else if (lane_id == 8u) {
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][4]) = *reinterpret_cast<const uint4*>(&amax_bf[0]);
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][12]) = *reinterpret_cast<const uint4*>(&amax_bf[4]);
        }
        if (q == 0u && elect_one_lane() && tma_issued >= 2u) {
          tma_store_wait_read<1>();
        }
        bar_sync_wg();

#pragma unroll
        for (uint32_t h16 = 0u; h16 < 2u; ++h16) {
          quant_store_16(h16, y + h16 * 8u, amax_bf + h16 * 4u);
        }
        bar_sync_wg();
        if (q == 0u && elect_one_lane()) {
          fence_proxy_async_shared();
          tma_store_2d(
              &tmap_act_store,
              to_shared(&smem.act_buf[tbuf][wg][0][0]),
              static_cast<int32_t>(out_ch_base),
              static_cast<int32_t>(ring_row_base + n_base));
          tma_store_2d(
              &tmap_act_store,
              to_shared(&smem.act_buf[tbuf][wg][16][0]),
              static_cast<int32_t>(out_ch_base),
              static_cast<int32_t>(ring_row_base + n_base + 16u));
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
      }

      // Optional single 16-row pair step when rem_subs in {2, 3}
      if (rem_subs >= 2u) {
        const uint32_t sub = (even_32 << 1) + wg;
        const uint32_t n_base = sub * 16u;
        float d_tmp[16];
        TCGen05::ld_32x32b<16u>(taddr + n_base, d_tmp);
        TCGen05::wait_ld();
        if (rem_subs == 2u) release_tmem();

        float y[8];
        __nv_bfloat162 amax_bf[4];
        const uint32_t valid_in_half = (n_tok > n_base + r_half) ? (n_tok - (n_base + r_half)) : 0u;
        fc1_act_reduce_half<kActSitu, 4u>(d_tmp, valid_in_half, is_up_lane, act_scale, p, has_lb, y, amax_bf);

        if (lane_id == 0u) {
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][0]) = *reinterpret_cast<const uint4*>(amax_bf);
        } else if (lane_id == 8u) {
          *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][4]) = *reinterpret_cast<const uint4*>(amax_bf);
        }
        if (q == 0u && elect_one_lane() && tma_issued >= 2u) {
          tma_store_wait_read<1>();
        }
        bar_sync_wg();

        quant_store_16(0u, y, amax_bf);
        bar_sync_wg();
        if (q == 0u && elect_one_lane()) {
          fence_proxy_async_shared();
          tma_store_2d(
              &tmap_act_store,
              to_shared(&smem.act_buf[tbuf][wg][0][0]),
              static_cast<int32_t>(out_ch_base),
              static_cast<int32_t>(ring_row_base + n_base));
          tma_store_commit_group();
        } else if (q == 1u && lane_id < 16u) {
          const uint32_t sf_atom = sub >> 3;
          const uint32_t sf_quad = (sub >> 1) & 3u;
          const uint32_t half_row = wg << 4;
          const uint16_t sf_pair =
              uint16_t(smem.s_sf[wg][0][lane_id]) | (uint16_t(smem.s_sf[wg][1][lane_id]) << 8);
          *reinterpret_cast<uint16_t*>(
              act_sf_k + size_t(sf_atom) * kAtomBytes + (half_row + lane_id) * 16u + sf_quad * 4u + cta_rank * 2u) =
              sf_pair;
        }
        tbuf ^= 1u;
        ++tma_issued;
      }

      // Balanced 8+8 split for final odd 16-row sub-quad
      if ((rem_subs & 1u) != 0u) {
        const uint32_t sub = n_subs - 1u;  // guaranteed even
        const uint32_t n_base = sub * 16u;
        const uint32_t wg_row_off = wg * 8u;
        float d_tmp[8];
        TCGen05::ld_32x32b<8u>(taddr + n_base + wg_row_off, d_tmp);
        TCGen05::wait_ld();
        release_tmem();

        float y[4];
        __nv_bfloat162 amax_bf[2];
        const uint32_t valid_in_half =
            (n_tok > n_base + wg_row_off + r_half_tail) ? (n_tok - (n_base + wg_row_off + r_half_tail)) : 0u;
        fc1_act_reduce_half<kActSitu, 2u>(d_tmp, valid_in_half, is_up_lane, act_scale, p, has_lb, y, amax_bf);

        if (lane_id == 0u) {
          *reinterpret_cast<uint2*>(&smem.amax_buf[wg][q][0]) = *reinterpret_cast<const uint2*>(amax_bf);
        } else if (lane_id == 8u) {
          *reinterpret_cast<uint2*>(&smem.amax_buf[wg][q][2]) = *reinterpret_cast<const uint2*>(amax_bf);
        }
        if (epi_warp == 0u && elect_one_lane() && tma_issued >= 2u) {
          tma_store_wait_read<1>();
        }
        bar_sync(kBarEpiAll, 256u);

        const uint2 peer_u2 = *reinterpret_cast<const uint2*>(&smem.amax_buf[wg][q ^ 1u][r_half_tail >> 1]);
        uint16_t qp[2], sf_arr[2];
        fc1_quant_pairs<2u>(y, amax_bf, reinterpret_cast<const __nv_bfloat162*>(&peer_u2), qp, sf_arr);
        if ((q & 1u) == 0u && (lane_id == 0u || lane_id == 8u)) {
          *reinterpret_cast<uint32_t*>(&smem.s_sf[0][q >> 1][wg_row_off + r_half_tail]) =
              *reinterpret_cast<const uint32_t*>(sf_arr);
        }
        const uint32_t w0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
        *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][0][tail_row_local][tail_col4_sw]) =
            transpose_4x4_bytes(w0, g4);
        bar_sync(kBarEpiAll, 256u);
        if (epi_warp == 0u && elect_one_lane()) {
          fence_proxy_async_shared();
          tma_store_2d(
              &tmap_act_store,
              to_shared(&smem.act_buf[tbuf][0][0][0]),
              static_cast<int32_t>(out_ch_base),
              static_cast<int32_t>(ring_row_base + n_base));
          tma_store_commit_group();
          ++tma_issued;
        } else if (epi_warp == 1u && lane_id < 16u) {
          const uint32_t sf_atom = sub >> 3;
          const uint32_t sf_quad = (sub >> 1) & 3u;
          const uint16_t sf_pair =
              uint16_t(smem.s_sf[0][0][lane_id]) | (uint16_t(smem.s_sf[0][1][lane_id]) << 8);
          *reinterpret_cast<uint16_t*>(
              act_sf_k + size_t(sf_atom) * kAtomBytes + lane_id * 16u + sf_quad * 4u + cta_rank * 2u) = sf_pair;
        }
      }
      if (q == 0u && elect_one_lane() && tma_issued > 0u) {
        tma_store_wait_all();
      }

      bar_sync(kBarEpiAll, 256u);
      if (epi_warp == 0u && elect_one_lane()) {
        const uint32_t bit_idx = 2u * tile + cta_rank;
        red_release_gpu_xor_u64(l2_full_mask + size_t(ring_v) * 2u + (bit_idx >> 6), 1ull << (bit_idx & 63u));
      }
    } else {
      // ---- FC2 Epilogue: coalesced precomputed peer_addr + balanced 8+8 odd-sub split + red.v4.bf16x2 ----
      const uint32_t n_tok = n_fc2;
      const uint32_t mt0 = 2u * tile;
      const uint32_t my_mt = mt0 + cta_rank;
      const bool valid_mt = (my_mt < num_h_tiles);
      const uint64_t my_mt_byte_off = uint64_t(my_mt) * 128ull * 2ull;
      const uint32_t pool_row_base = v * block_n;

      mbar_wait_parity_cta(&smem.tmem_full[acc_stage], acc_phase);
      TCGen05::fence_after_thread_sync();
      if (epi_warp == 0u && elect_one_lane()) {
        red_async_release_add(l2_empty + ring_v, 1u);
      }
      if (valid_mt && epi_tid < n_tok) {
        const uint32_t dst = p.row_dst[pool_row_base + epi_tid];
        const uint32_t r_d = dst >> 24;
        smem.s_peer_addr[epi_tid] = p.peer_bases[r_d] + comb_slot_off +
                                    uint64_t(dst & 0x00FFFFFFu) * uint64_t(H) * 2ull + my_mt_byte_off;
        smem.s_row_w[epi_tid] = p.row_weight[pool_row_base + epi_tid];
        smem.s_is_rem[epi_tid] = static_cast<uint8_t>(r_d != my_rank);
      }
      bar_sync(kBarEpiAll, 256u);
      const uint32_t taddr = tmem_base + acc_stage * block_n + ((q * 32u) << 16);

      const uint32_t n_subs = div_ceil_u32(n_tok, 16u);
      const uint32_t even_subs = n_subs & ~1u;
      const bool has_odd_tail = (n_subs & 1u) != 0u;
#pragma unroll 1
      for (uint32_t sub = wg; sub < even_subs; sub += 2u) {
        const uint32_t n_base = sub * 16u;
        float d0[16];
        if (valid_mt) {
          TCGen05::ld_32x32b<16u>(taddr + n_base, d0);
          TCGen05::wait_ld();
        }
        if (!has_odd_tail && sub + 2u >= even_subs) release_tmem();
        if (valid_mt) {
          if (sub >= 2u) bar_sync_wg();
          if (n_base + 16u <= n_tok) {
            float a[16];
#pragma unroll
            for (uint32_t r = 0u; r < 16u; ++r) {
              a[r] = d0[r] * smem.s_row_w[n_base + r];
            }
#pragma unroll
            for (uint32_t g4_i = 0u; g4_i < 2u; ++g4_i) {
              float recv[4];
#pragma unroll
              for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t r0 = (g4_i * 4u + k) * 2u;
                const float send_v = is_odd ? a[r0] : a[r0 + 1u];
                recv[k] = __shfl_xor_sync(0xFFFFFFFFu, send_v, 1);
              }
#pragma unroll
              for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t r0 = (g4_i * 4u + k) * 2u;
                const float v0 = is_odd ? recv[k] : a[r0];
                const float v1 = is_odd ? a[r0 + 1u] : recv[k];
                *reinterpret_cast<__nv_bfloat162*>(&smem.fc2_buf[wg][r0 + is_odd][ch_pair_sw]) =
                    __float22bfloat162_rn(make_float2(v0, v1));
              }
            }
          } else {
            fc2_pack_partial_to_smem<8u>(smem.fc2_buf[wg], d0, smem.s_row_w, n_base, n_tok, is_odd, ch_pair_sw);
          }
          bar_sync_wg();
          if (n_base + 16u <= n_tok) {
            fc2_reduce_row(smem, wg, row_off, n_base + row_off, col_v8, col_v8_sw);
            fc2_reduce_row(smem, wg, 8u + row_off, n_base + 8u + row_off, col_v8, col_v8_sw);
          } else {
#pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
              const uint32_t row = r * 8u + row_off;
              if (n_base + row < n_tok) {
                fc2_reduce_row(smem, wg, row, n_base + row, col_v8, col_v8_sw);
              }
            }
          }
        }
      }
      if (has_odd_tail) {
        const uint32_t n_base = (n_subs - 1u) * 16u + wg * 8u;
        float d0[8];
        if (valid_mt && n_base < n_tok) {
          TCGen05::ld_32x32b<8u>(taddr + n_base, d0);
          TCGen05::wait_ld();
        }
        release_tmem();
        if (valid_mt && n_base < n_tok) {
          if (even_subs > 0u) bar_sync_wg();
          fc2_pack_partial_to_smem<4u>(smem.fc2_buf[wg], d0, smem.s_row_w, n_base, n_tok, is_odd, ch_pair_sw);
          bar_sync_wg();
          if (n_base + row_off < n_tok) {
            fc2_reduce_row(smem, wg, row_off, n_base + row_off, col_v8, col_v8_sw);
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

template <uint32_t kSfbRowAtoms>
__device__ __forceinline__ void exec_2sm_pull_dispatch(
    Smem2SmUnified& smem,
    const MegaMoeParams& p,
    const uint32_t (&reg_cnt)[4],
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
  const uint32_t gwarp_d = blockIdx.x * kNumDispWarps + dw;
  const uint32_t total_dwarps = gridDim.x * kNumDispWarps;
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
        uint64_t v64 = load_acquire_sys_u64(my_recv_cnt + size_t(cur_e_orig) * size_t(ep) + lane_id);
        while (static_cast<uint32_t>(v64 >> 32) == 0u) {
          nanosleep_ns(64u);
          v64 = load_acquire_sys_u64(my_recv_cnt + size_t(cur_e_orig) * size_t(ep) + lane_id);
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
      uint32_t raw = load_acquire_sys_u32(sptr);
      while (raw == 0u) {
        nanosleep_ns(64u);
        raw = load_acquire_sys_u32(sptr);
      }
      *sptr = 0u;  // Zero-on-read for clean reuse on gen+2!
      tok_k_idx = raw - 1u;
    }
    tok_k_idx = __shfl_sync(0xFFFFFFFFu, tok_k_idx, 0);
    const uint32_t src_tok = tok_k_idx / K;
    const uint32_t src_k = tok_k_idx - src_tok * K;

    if (gen_v > 0u) {
      if (elect_one_lane()) {
        const uint32_t need_l1_e = gen_v * (2u * num_m128);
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
      mbar_arrive_expect_tx(&smem.pull_mbar[dw], chunk0);
      tma_load_1d_hint(smem.pull_buf[dw], src_x_ptr, chunk0, &smem.pull_mbar[dw], pol_evict_first);
    }

    const uint32_t* const src_sf_u32 =
        reinterpret_cast<const uint32_t*>(src_base + p.dispatch_sf_off + src_row_flat * size_t(H >> 5));
    const uint32_t atom = loc_in_v >> 7;
    const uint32_t quad_in_4 = (loc_in_v >> 5) & 3u;
    const uint32_t row_in_32 = loc_in_v & 31u;
    uint8_t* const dst_sf_base = p.x_sf_perm + size_t(ring_v) * size_t(num_fc1_k128) * kSfbRowBytes +
                                 size_t(atom) * kAtomBytes + row_in_32 * 16u + quad_in_4 * 4u;
    for (uint32_t st = lane_id; st < num_fc1_k128; st += 32u) {
      *reinterpret_cast<uint32_t*>(dst_sf_base + size_t(st) * kSfbRowBytes) = src_sf_u32[st];
    }
    if (elect_one_lane()) {
      p.row_dst[pool_row] = (src_rank << 24) | src_tok;
      const float* const src_w_ptr =
          reinterpret_cast<const float*>(src_base + p.dispatch_w_off) + src_row_flat * size_t(K) + src_k;
      p.row_weight[pool_row] = *src_w_ptr;
      mbar_wait_parity_cta(&smem.pull_mbar[dw], pull_phase);
      pull_phase ^= 1u;
      tma_store_1d_hint(dst_x_ptr, smem.pull_buf[dw], chunk0, pol_evict_normal);
      tma_store_commit_group();
      for (uint32_t off = chunk0; off < H; off += kPullChunkBytes) {
        const uint32_t cbytes = (H - off < kPullChunkBytes) ? (H - off) : kPullChunkBytes;
        tma_store_wait_read<0>();
        mbar_arrive_expect_tx(&smem.pull_mbar[dw], cbytes);
        tma_load_1d_hint(smem.pull_buf[dw], src_x_ptr + off, cbytes, &smem.pull_mbar[dw], pol_evict_first);
        mbar_wait_parity_cta(&smem.pull_mbar[dw], pull_phase);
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
    const MegaMoeParams& p, uint32_t tid, uint32_t slot, uint32_t gen, uint32_t bar_seq) {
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
    for (uint32_t i = tid; i < E_glob; i += kNumThreads2Sm) {
      my_send_cnt[i] = 0ull;
      my_recv_cnt[i] = 0ull;
    }
    for (uint32_t i = tid; i < E_local; i += kNumThreads2Sm) {
      my_recv_cnt_sum[i] = 0ull;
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
    p.local_state[2] = gen;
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
  constexpr uint32_t kWideBn = kAdapt ? 128u : kBlockN;
  using BaseCfg = Smem2SmCfg<kBlockN>;
  using WideCfg = Smem2SmCfg<kWideBn>;
  constexpr uint32_t kWideCostPct = 106u;
  constexpr uint32_t kTmemCols = 512u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  Smem2SmUnified& smem = *reinterpret_cast<Smem2SmUnified*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = get_cta_rank_in_cluster();
  const uint32_t num_clusters = gridDim.x >> 1;

  if (warp_id == WARP_SF) {
    tcgen05_alloc_2sm(&smem.tmem_base, kTmemCols);
    tcgen05_relinquish_2sm();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == WARP_MMA && lane_id == 0u) {
    init_smem_mbarriers_2sm<kBlockN>(smem);
    mbar_init(&smem.phase_a_done, kNumDispWarps * 32u);
    if constexpr (kAdapt) {
      mbar_init(&smem.plan_ready, 1u);
    }
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
    prefetch_tensormap(&tmap_act_store);
    if constexpr (kAdapt) {
      prefetch_tensormap(&partial_maps.x[3]);
      prefetch_tensormap(&partial_maps.act[3]);
    }
    prefetch_tensormap(&sf_maps.w13);
    prefetch_tensormap(&sf_maps.w2);
    prefetch_tensormap(&sf_maps.x);
    prefetch_tensormap(&sf_maps.act);
  }

  pdl_wait_primary();
  const uint32_t gen = p.local_state[2] + 1u;
  uint32_t bar_seq = p.local_state[1];
  const uint32_t slot = gen & 1u;
  {
    const uint32_t gwarp = blockIdx.x * (kNumThreads2Sm >> 5) + warp_id;
    const uint32_t total_warps = gridDim.x * (kNumThreads2Sm >> 5);
    const uint32_t gtid = blockIdx.x * kNumThreads2Sm + tid;
    const uint32_t gstride = gridDim.x * kNumThreads2Sm;
    exec_phase0_dispatch<true>(p, slot, gwarp, total_warps, gtid, gstride, lane_id);
  }
  ++bar_seq;
  local_grid_barrier(p.local_state + 0, p.local_state + 1, bar_seq);
  cluster_sync();
  TCGen05::fence_after_thread_sync();

  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t ep = p.ep_size;
  const uint32_t E_local = p.E_local;
  const bool use_lpt = (E_local <= 128u);

  // Adaptive <64,128> Phase A + cost decision BEFORE setmaxnreg so warpgroup branches stay strictly disjoint.
  uint32_t use_wide = 0u;
  if constexpr (kAdapt) {
    if (warp_id == WARP_SCHED) {
      const uint64_t* const my_recv_cnt_sum =
          reinterpret_cast<const uint64_t*>(p.peer_bases[p.ep_rank] + p.pull_recv_cnt_sum_off) +
          size_t(slot) * size_t(E_local);
      uint32_t lane_vb = 0u;
      uint32_t lane_vw = 0u;
      for (uint32_t le = lane_id; le < E_local; le += 32u) {
        const uint32_t c = wait_recv_cnt_sum_2sm(my_recv_cnt_sum + le, ep);
        if (c > 0u) {
          lane_vb += div_ceil_u32(c, kBlockN);
          lane_vw += div_ceil_u32(c, kWideBn);
        }
      }
      const uint32_t v_base = __reduce_add_sync(0xFFFFFFFFu, lane_vb);
      const uint32_t v_wide = __reduce_add_sync(0xFFFFFFFFu, lane_vw);
      const bool allow_adapt = (p.flags & 64u) != 0u;
      use_wide = (allow_adapt && v_base > 0u && (v_wide * kWideCostPct < v_base * 100u)) ? 1u : 0u;
      if (lane_id == 0u) {
        smem.use_wide = use_wide;
        mbar_arrive(&smem.plan_ready);
      }
    } else {
      if (warp_id >= WARP_DISP_START) {
        exec_2sm_phase_a(smem, p, slot, warp_id - WARP_DISP_START, lane_id);
      }
      if (lane_id == 0u) {
        mbar_wait_parity_cta(&smem.plan_ready, 0u);
      }
      __syncwarp();
      use_wide = smem.use_wide;
    }
    if (use_wide != 0u) {
      __syncthreads();
      if (warp_id == WARP_MMA && lane_id == 0u) {
        init_smem_mbarriers_2sm<kWideBn>(smem);
        fence_barrier_init();
      }
      cluster_sync();
    }
  }

  if (warp_id < 4u) {
    setmaxnreg_dec<88u>();
    const uint32_t cta_r = kAdapt ? get_cta_rank_in_cluster() : cta_rank;
    if (warp_id == WARP_TMA) {
      // Keep pure `if (elect_one_lane())` without compound predicates so ptxas emits 0 ELECT peel loops.
      if (elect_one_lane()) {
        if (kAdapt && use_wide != 0u) {
          exec_2sm_warp_tma<kWideBn>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r, false);
        } else {
          exec_2sm_warp_tma<kBlockN>(smem, tmap_w13, tmap_w2, sf_maps, p, cta_r, true);
        }
      }
    } else if (warp_id == WARP_SCHED) {
      if (cta_r == 0u) {
        const uint64_t* const my_recv_cnt_sum =
            reinterpret_cast<const uint64_t*>(p.peer_bases[p.ep_rank] + p.pull_recv_cnt_sum_off) +
            size_t(slot) * size_t(E_local);
        uint32_t reg_cnt[4];
        load_and_sort_recv_cnts_2sm(my_recv_cnt_sum, E_local, ep, lane_id, use_lpt, reg_cnt);
        if (kAdapt && use_wide != 0u) {
          exec_2sm_warp_sched<kWideBn>(smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id);
        } else {
          exec_2sm_warp_sched<kBlockN>(smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, num_clusters, lane_id);
        }
      }
    } else if (warp_id == WARP_SF) {
      if (elect_one_lane()) {
        if (kAdapt && use_wide != 0u) {
          exec_2sm_warp_sf<kWideBn, kWideBn>(smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
        } else {
          exec_2sm_warp_sf<kBlockN, kWideBn>(smem, tmap_x, tmap_act, partial_maps, sf_maps, p, cta_r);
        }
      }
    } else if (warp_id == WARP_MMA) {
      if (cta_r == 0u) {
        if (elect_one_lane()) {
          if (kAdapt && use_wide != 0u) {
            exec_2sm_warp_mma<kWideBn>(smem, tmem_base);
          } else {
            exec_2sm_warp_mma<kBlockN>(smem, tmem_base);
          }
        }
      }
    }
  } else if (warp_id < WARP_DISP_START) {
    setmaxnreg_inc<160u>();
    exec_2sm_epilogue<kActSitu, BaseCfg::kSfbAtoms>(
        smem,
        tmap_act_store,
        p,
        tmem_base,
        slot,
        cta_rank,
        warp_id - WARP_EPI_START,
        lane_id,
        (kAdapt && use_wide != 0u) ? kWideBn : kBlockN,
        (kAdapt && use_wide != 0u) ? WideCfg::kAccStages : BaseCfg::kAccStages);
  } else {
    setmaxnreg_dec<88u>();
    const uint32_t dw = warp_id - WARP_DISP_START;
    if constexpr (!kAdapt) {
      exec_2sm_phase_a(smem, p, slot, dw, lane_id);
    }
    const uint64_t* const my_recv_cnt_sum =
        reinterpret_cast<const uint64_t*>(p.peer_bases[p.ep_rank] + p.pull_recv_cnt_sum_off) +
        size_t(slot) * size_t(E_local);
    uint32_t reg_cnt[4];
    load_and_sort_recv_cnts_2sm(my_recv_cnt_sum, E_local, ep, lane_id, use_lpt, reg_cnt);
    __syncwarp();
    exec_2sm_pull_dispatch<BaseCfg::kSfbAtoms>(
        smem, p, reg_cnt, my_recv_cnt_sum, use_lpt, slot, dw, lane_id, (kAdapt && use_wide != 0u) ? kWideBn : kBlockN);
  }

  __syncthreads();
  cluster_sync();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    tcgen05_dealloc_2sm(tmem_base, kTmemCols);
  }
  ++bar_seq;
  exec_2sm_finalize_and_output(p, tid, slot, gen, bar_seq);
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
