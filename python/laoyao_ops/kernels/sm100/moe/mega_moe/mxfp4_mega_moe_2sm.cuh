#pragma once

// Blackwell SM100/SM103 2-SM Cluster Cooperative (`cta_group::2`) MegaMoE (`kBlockN` in {64, 128, 192, 240}):
//   - Cluster = (2, 1, 1): 74 cooperative 2-SM clusters on 148-SM B300.
//   - Logical tcgen05 MMA shape: M = 256 (128/CTA), dynamic N = align_up_16(n_tok) <= kBlockN, K = 32.
//   - Zero cluster-scope MEMBAR/CCTL stalls in hot loops: decoupled Weight+SFA (`WARP_TMA`, never blocked on
//     `l1_full`/`l2_full_mask`) and Act+SFB (`WARP_SF`) 2D TMA (`UTMALDG.2D.2CTA`) complete directly on CTA 0's
//     `full[s]` (zero CTA 1 relay), while 4 pull-dispatch warps overlap rank-rotated 3584B NVLink 1D-TMA pulls
//     into bounded L2-hot `l1_x`/`act` rings with dual-die Bresenham interleaved FC1/FC2 scheduling (`setmaxnreg 88/160`).
//   - 8-warp (2-warpgroup) 32-row batched + 8+8 balanced-tail epilogue: zero-DSMEM in-warp 8-row interleaved
//     activation + paired bf16x2 butterfly MXFP8 requant + 2-stage 64B-swizzled `SM90_TMA_STORE_2D` in FC1,
//     double-buffered XOR-swizzled zero-bank-conflict SMEM transpose + coalesced precomputed peer combine addresses
//     + 100%-overlapped 256B-coalesced `red.v4.bf16x2` NVLink combine in FC2, followed by in-kernel EP Barrier #2
//     and 128-bit vectorized BF16 output (+ zero-on-read combine_buf + optional residual).
//   - 2-slot TMEM SF ring (`32` cols) unlocks `kBlockN = 240`:
//       kBlockN =  64: kAccStages = 4, kStages = 8 (288/512 TMEM cols), half-B =  32x128 ( 4 KiB/CTA).
//       kBlockN = 128: kAccStages = 3, kStages = 7 (416/512 TMEM cols), half-B =  64x128 ( 8 KiB/CTA).
//       kBlockN = 192: kAccStages = 2, kStages = 6 (416/512 TMEM cols), half-B =  96x128 (12 KiB/CTA).
//       kBlockN = 240: kAccStages = 2, kStages = 5 (512/512 TMEM cols), half-B = 120x128 (15 KiB/CTA).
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

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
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

template <uint32_t kBlockN, uint32_t kStages>
struct Smem2Sm {
  static_assert(kBlockN % 16u == 0u && kBlockN >= 64u && kBlockN <= 256u, "2-SM requires kBlockN in {64..256} % 16");
  static constexpr uint32_t kABoxBytes = 128u * 128u;
  static constexpr uint32_t kHalfBBoxBytes = (kBlockN / 2u) * 128u;
  static constexpr uint32_t kSlotBytes = kABoxBytes + kHalfBBoxBytes + 4u * kAtomBytes;
  static_assert(kSlotBytes % 1024u == 0u, "Smem2Sm::kSlotBytes must preserve 1024B SWIZZLE_128B alignment");
  static constexpr uint32_t kAccStages = (kBlockN == 64u) ? 4u : ((kBlockN == 128u) ? 3u : 2u);
  static constexpr uint32_t kSfTmemSlots = (kAccStages * kBlockN + 16u * kStages <= 512u) ? kStages : 2u;
  static constexpr uint32_t kMaxWgSubs = (kBlockN / 16u + 1u) / 2u;

  uint8_t slots[kStages][kSlotBytes];
  union alignas(1024) {
    struct {
      alignas(1024) uint8_t act_buf[2][2][32][64];  // 8 KiB: [tbuf][wg][row][ch_sw64], 1024B-aligned TMA store
      alignas(16) __nv_bfloat162 amax_buf[2][4][16];// 512 B: [wg][q][pair] warp-pair amax exchange (2x 128b STS/LDS)
    };
    __nv_bfloat16 fc2_buf[2][2][16][128];           // 16 KiB: [buf][wg][row][ch], XOR row-parity swizzle
  };
  alignas(128) uint8_t pull_buf[kNumDispWarps][kPullChunkBytes];  // 14 KiB: 1D TMA pull staging [dw][chunk]
  union alignas(16) {
    alignas(8) uint8_t s_sf[2][2][32];              // Per-32-row FC1 scale pack [wg][q/2][row] (2x 64b STS)
    struct {
      uint64_t s_peer_addr[kBlockN];                // <=1920 B: coalesced precomputed peer combine row base addr
      float s_row_w[kBlockN];                       // <=960 B:  coalesced preloaded row_weight for full v-block
      uint8_t s_is_rem[kBlockN];                    // <=240 B:  coalesced precomputed remote rank flag
    };
  };
  alignas(16) Info2Sm info[kInfoDepth2Sm];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t tmem_full[kAccStages];
  uint64_t tmem_empty[kAccStages];
  uint64_t info_full[kInfoDepth2Sm];
  uint64_t info_empty[kInfoDepth2Sm];
  uint64_t pull_mbar[kNumDispWarps];
  uint64_t phase_a_done;
  uint32_t tmem_base;

  __device__ __forceinline__ uint8_t* a(uint32_t s) { return slots[s]; }
  __device__ __forceinline__ uint8_t* b(uint32_t s) { return slots[s] + kABoxBytes; }
  __device__ __forceinline__ uint8_t* sfa(uint32_t s) { return slots[s] + kABoxBytes + kHalfBBoxBytes; }
  __device__ __forceinline__ uint8_t* sfb(uint32_t s) { return sfa(s) + 2u * kAtomBytes; }
};

template <uint32_t kBlockN>
__host__ __device__ constexpr uint32_t compute_num_stages_2sm() {
  using S1 = Smem2Sm<kBlockN, 1>;
  constexpr uint32_t kPerStage = S1::kSlotBytes + 2u * sizeof(uint64_t);
  constexpr uint32_t kFixed = sizeof(S1) - kPerStage;
  constexpr uint32_t kStages = (kSmemBudget - 1024u - kFixed) / kPerStage;
  static_assert(kStages >= 2u, "2-SM needs at least 2 pipeline stages");
  static_assert(sizeof(Smem2Sm<kBlockN, kStages>) + 1024u <= kSmemBudget, "2-SM SMEM budget exceeded");
  static_assert(
      S1::kAccStages * kBlockN + 16u * Smem2Sm<kBlockN, kStages>::kSfTmemSlots <= 512u, "2-SM TMEM budget exceeded");
  return kStages;
}

// ---------------------------------------------------------------------------
// Persistent 2-SM Cluster (`cta_group::2`) tcgen05 Prefill MegaMoE Kernel
// ---------------------------------------------------------------------------

template <uint32_t kBlockN, bool kActSitu>
__global__ void __launch_bounds__(kNumThreads2Sm, 1) mxfp4_mega_moe_2sm_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_act_store,
    const __grid_constant__ PartialTmaMaps<kBlockN> partial_maps,
    const __grid_constant__ SfTmaMaps sf_maps,
    const __grid_constant__ MegaMoeParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kStages = compute_num_stages_2sm<kBlockN>();
  using S = Smem2Sm<kBlockN, kStages>;
  constexpr uint32_t kSfbAtoms = (kBlockN > 128u) ? 2u : 1u;
  constexpr uint32_t kSfbTxBytes = kSfbAtoms * kAtomBytes;
  constexpr uint32_t kAccStages = S::kAccStages;
  constexpr uint32_t kAccCols = kBlockN;
  constexpr uint32_t kSfCol = kAccStages * kAccCols;
  constexpr uint32_t kTmemNeed = kSfCol + 16u * S::kSfTmemSlots;
  constexpr uint32_t kTmemCols = (kTmemNeed <= 256u) ? 256u : 512u;
  static_assert(kTmemNeed <= 512u, "2-SM TMEM exceeds 512 columns");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t smem_off = (1024u - (to_shared(smem_raw) & 1023u)) & 1023u;
  S& smem = *reinterpret_cast<S*>(smem_raw + smem_off);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = get_cta_rank_in_cluster();
  const uint32_t num_clusters = gridDim.x >> 1;
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;

  // Initialize 2-SM TMEM + mbarriers + prefetch tensormaps (PDL-overlapped with upstream kernel!)
  if (warp_id == WARP_SF) {
    tcgen05_alloc_2sm(&smem.tmem_base, kTmemCols);
    tcgen05_relinquish_2sm();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == WARP_MMA && lane_id == 0u) {
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&smem.full[s], 4u);  // CTA0 TMA_W + CTA0 TMA_X + CTA1 2CTA-TMA_W + CTA1 2CTA-TMA_X -> CTA 0's full[s]
      mbar_init(&smem.empty[s], 1u);
    }
    for (uint32_t i = 0u; i < kAccStages; ++i) {
      mbar_init(&smem.tmem_full[i], 1u);
      mbar_init(&smem.tmem_empty[i], 16u);  // 8 epi warps x 2 CTAs
    }
    for (uint32_t i = 0u; i < kInfoDepth2Sm; ++i) {
      mbar_init(&smem.info_full[i], 1u);
      mbar_init(&smem.info_empty[i], 3u);  // CTA0 MMA + CTA0 EPI + CTA1 EPI
    }
    for (uint32_t i = 0u; i < kNumDispWarps; ++i) {
      mbar_init(&smem.pull_mbar[i], 1u);
    }
    mbar_init(&smem.phase_a_done, kNumDispWarps * 32u);
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
    prefetch_tensormap(&tmap_act_store);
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
  const uint32_t rank = p.ep_rank;
  const uint32_t E_local = p.E_local;
  const uint32_t E_glob = ep * E_local;
  const uint64_t my_symm_base = p.peer_bases[rank];
  uint64_t* const my_send_cnt =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_send_cnt_off) + size_t(slot) * size_t(E_glob);
  uint64_t* const my_recv_cnt =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_recv_cnt_off) + size_t(slot) * size_t(E_glob);
  uint64_t* const my_recv_cnt_sum =
      reinterpret_cast<uint64_t*>(my_symm_base + p.pull_recv_cnt_sum_off) + size_t(slot) * size_t(E_local);
  uint32_t* const my_src_idx =
      reinterpret_cast<uint32_t*>(my_symm_base + p.pull_src_idx_off) +
      size_t(slot) * size_t(E_glob) * size_t(p.pull_src_stride);

  {
    const uint32_t num_m128 = I_local >> 7;
    const uint32_t num_fc1_k128 = H >> 7;
    const uint32_t num_h_tiles = H >> 7;
    const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
    const uint32_t num_fc2_stages = num_m128;
    const uint32_t act_ring_blocks = p.act_ring_blocks;
    uint64_t* const l2_full_mask = reinterpret_cast<uint64_t*>(p.counters);
    uint32_t* const l2_empty = p.counters + 4u * act_ring_blocks;
    uint32_t* const l1_full = p.counters + 5u * act_ring_blocks;
    uint32_t* const l1_empty = p.counters + 6u * act_ring_blocks;
    uint32_t* const claim1_ptr = p.counters + 7u * act_ring_blocks;
    uint32_t* const claim2_ptr = claim1_ptr + 2u;

    if (warp_id < 4u) {
      setmaxnreg_dec<88u>();
      if (warp_id == WARP_TMA) {
        // Decoupled Weight + SFA 2D TMA Producer: NEVER waits on l1_full or l2_full_mask!
        // Preloads up to kStages of weights from HBM/L2 while Phase B pulls l1_x and FC1 writes act!
        if (elect_one_lane()) {
          mbar_wait_parity_cta(&smem.phase_a_done, 0u);
          const uint64_t policy_evict_first = make_evict_first_policy();
          const uint64_t policy_evict_normal = make_evict_normal_policy();
          constexpr uint32_t kWeightPairTx = kWeightBoxTx + kAtomBytes;
          Ring<kStages> ring;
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
                tma_load_2d_hint(to_shared(smem.a(ring.stage)), tmap_w, x_coord, y_w, bar, policy);
                tma_load_2d_hint(to_shared(smem.sfa(ring.stage)), tmap_wsf, x_sf, y_sf, bar, policy);
              } else {
                const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
                mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, kWeightPairTx);
                tma_load_2d_hint_2cta(to_shared(smem.a(ring.stage)), tmap_w, x_coord, y_w, bar0, policy);
                tma_load_2d_hint_2cta(to_shared(smem.sfa(ring.stage)), tmap_wsf, x_sf, y_sf, bar0, policy);
              }
              ring.advance();
            }
          }
        }
    } else if (warp_id == WARP_SCHED) {
      // Leader CTA 0 (32-lane warp): waits recv_cnt_sum, computes balanced v-blocks in registers,
      // and runs lock-free GPU-scope Bresenham interleaved FC1/FC2 scheduling!
      if (cta_rank == 0u) {
        constexpr uint32_t kCacheG = 4u;
        uint32_t reg_cnt[kCacheG];
        uint32_t lane_nv_sum = 0u;
#pragma unroll
        for (uint32_t g = 0u; g < kCacheG; ++g) {
          const uint32_t le = g * 32u + lane_id;
          uint32_t c = 0u;
          if (le < E_local) {
            uint64_t v64;
            do {
              v64 = load_acquire_sys_u64(my_recv_cnt_sum + le);
            } while (static_cast<uint32_t>(v64 >> 32) != ep);
            c = static_cast<uint32_t>(v64);
          }
          reg_cnt[g] = c;
          if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
        }
        for (uint32_t le = kCacheG * 32u + lane_id; le < E_local; le += 32u) {
          uint64_t v64;
          do {
            v64 = load_acquire_sys_u64(my_recv_cnt_sum + le);
          } while (static_cast<uint32_t>(v64 >> 32) != ep);
          const uint32_t c = static_cast<uint32_t>(v64);
          if (c > 0u) lane_nv_sum += div_ceil_u32(c, kBlockN);
        }
        const uint32_t num_v = __reduce_add_sync(0xFFFFFFFFu, lane_nv_sum);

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
          uint32_t c = atomic_add_relaxed_gpu(ptr + dom, 1u);
          if (c < tot_dom) {
            out_v = c / b_dom;
            out_tile = dom * b_dom + (c - out_v * b_dom);
            return true;
          }
          if (use_2dom) {
            c = atomic_add_relaxed_gpu(ptr + other_dom, 1u);
            if (c < tot_dom) {
              out_v = c / b_dom;
              out_tile = other_dom * b_dom + (c - out_v * b_dom);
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
              }
              if (use_2dom) {
                while (load_relaxed_u32(claim1_ptr + 1u) < req_c1) {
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

          // 32-lane warp prefix scan resolves v -> (e, n_tok, reused) in registers (0 global reads for E_local<=128)!
          uint32_t res_e = 0u;
          uint32_t res_n_tok = 0u;
          uint32_t res_reused = 0u;
          uint32_t blk_off = 0u;
          for (uint32_t g = 0u; g * 32u < E_local; ++g) {
            const uint32_t le = g * 32u + lane_id;
            uint32_t c;
            switch (g) {
              case 0u: c = reg_cnt[0]; break;
              case 1u: c = reg_cnt[1]; break;
              case 2u: c = reg_cnt[2]; break;
              case 3u: c = reg_cnt[3]; break;
              default: c = (le < E_local) ? static_cast<uint32_t>(my_recv_cnt_sum[le]) : 0u; break;
            }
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
              const uint32_t blk_stride = (nv > 1u) ? ((div_ceil_u32(c, nv) + 15u) & ~15u) : kBlockN;
              const uint32_t rem = (c > local_blk * blk_stride) ? (c - local_blk * blk_stride) : 0u;
              const uint32_t valid_n = (rem < blk_stride) ? rem : blk_stride;
              res_e = __shfl_sync(0xFFFFFFFFu, le, olane);
              res_n_tok = __shfl_sync(0xFFFFFFFFu, valid_n, olane);
              res_reused = __shfl_sync(0xFFFFFFFFu, (nv > 1u) ? 1u : 0u, olane);
              break;
            }
            blk_off += __shfl_sync(0xFFFFFFFFu, inc_nv, 31);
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
    } else if (warp_id == WARP_SF) {
      // Decoupled Activation + SFB 2D TMA Producer: waits on l1_full / L2KBlockDependency, completes directly on CTA 0 full[s]!
      if (elect_one_lane()) {
        Ring<kStages> ring;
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
          const bool load_sfb1 = (kSfbAtoms == 2u && n_tok > 128u);
          const uint32_t sfb_tx = load_sfb1 ? (2u * kAtomBytes) : kAtomBytes;
          const uint32_t act_pair_tx = b_tx_bytes + sfb_tx;
          const uint32_t ring_v = v % act_ring_blocks;
          const uint32_t gen_v = v / act_ring_blocks;
          const int32_t b_row = static_cast<int32_t>(ring_v * kBlockN + b_row_off);
          iring.advance();

          auto issue_act_stage = [&](uint32_t st, const CUtensorMap* tmap_b, const CUtensorMap* tmap_sfb, int32_t sf_y) {
            mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint64_t* const bar = &smem.full[ring.stage];
            const int32_t x_coord = static_cast<int32_t>(st << 7);
            if (cta_rank == 0u) {
              mbar_arrive_expect_tx(bar, act_pair_tx);
              tma_load_2d(to_shared(smem.b(ring.stage)), tmap_b, x_coord, b_row, bar);
              tma_load_2d(to_shared(smem.sfb(ring.stage)), tmap_sfb, 0, sf_y, bar);
              if constexpr (kSfbAtoms == 2u) {
                if (load_sfb1) {
                  tma_load_2d(to_shared(smem.sfb(ring.stage) + kAtomBytes), tmap_sfb, 128, sf_y, bar);
                }
              }
            } else {
              const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
              mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, act_pair_tx);
              tma_load_2d_2cta(to_shared(smem.b(ring.stage)), tmap_b, x_coord, b_row, bar0);
              tma_load_2d_2cta(to_shared(smem.sfb(ring.stage)), tmap_sfb, 0, sf_y, bar0);
              if constexpr (kSfbAtoms == 2u) {
                if (load_sfb1) {
                  tma_load_2d_2cta(to_shared(smem.sfb(ring.stage) + kAtomBytes), tmap_sfb, 128, sf_y, bar0);
                }
              }
            }
            ring.advance();
          };

          if (n_fc1 > 0u) {
            const uint32_t need_l1 = (gen_v + 1u) * kBlockN;
            while (load_acquire_u32(l1_full + ring_v) < need_l1) {
            }
            fence_proxy_async_global();

            const CUtensorMap* const tmap_b =
                (half_n == kBlockN / 2u) ? &tmap_x : &partial_maps.x[(half_n >> 3) - 1u];
            const int32_t sf_y_base = static_cast<int32_t>(ring_v * num_fc1_k128);
            for (uint32_t st = 0u; st < k_end; ++st) {
              issue_act_stage(st, tmap_b, &sf_maps.x, sf_y_base + static_cast<int32_t>(st));
            }
          } else {
            const CUtensorMap* const tmap_b =
                (half_n == kBlockN / 2u) ? &tmap_act : &partial_maps.act[(half_n >> 3) - 1u];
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
                do {
                  pend = load_acquire_u64(mptr) ^ expected_mask;
                } while (pend & bit_mask);
                fence_proxy_async_global();
              }
              issue_act_stage(st, tmap_b, &sf_maps.act, sf_y_base + static_cast<int32_t>(st));
            }
          }
        }
      }
    } else if (warp_id == WARP_MMA) {
      // CTA 0 only: single elected lane issues 2-SM UTCCP + UMMA + multicast commit (zero CTA 1 relay!)
      if (cta_rank == 0u) {
        if (elect_one_lane()) {
          Ring<kStages> ring;
          Ring<kInfoDepth2Sm> iring;
          Ring<kAccStages> acc;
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
            const uint32_t taddr_d = tmem_base + acc.stage * kAccCols;

            for (uint32_t st = 0u; st < k_end; ++st) {
              mbar_wait_parity_cta(&smem.full[ring.stage], ring.phase);
              TCGen05::fence_after_thread_sync();
              const uint32_t sf_idx = (S::kSfTmemSlots == kStages) ? ring.stage : sf_slot;
              sf_slot ^= 1u;
              const uint32_t sf_col = tmem_base + kSfCol + sf_idx * 16u;
              tcgen05_cp_32x128b_warpx4_2sm(sf_col + 0u, TCGen05::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
              tcgen05_cp_32x128b_warpx4_2sm(sf_col + 8u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
              if constexpr (kSfbAtoms == 2u) {
                if (n_tok > 128u) {
                  tcgen05_cp_32x128b_warpx4_2sm(
                      sf_col + 12u, TCGen05::make_desc_sf_chunk(smem.sfb(ring.stage) + kAtomBytes).bits);
                }
              }
              const auto a0 = TCGen05::make_desc_kmajor_sw128(smem.a(ring.stage));
              const auto b0 = TCGen05::make_desc_kmajor_sw128(smem.b(ring.stage));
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
      }
      }
    } else if (warp_id < WARP_DISP_START) {
      // ---- 8 Epilogue Warps (2 Warpgroups x 4 Warps independently on BOTH CTA 0 and CTA 1!) ----
      setmaxnreg_inc<160u>();
      const uint32_t epi_warp = warp_id - WARP_EPI_START;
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
      Ring<kAccStages> acc;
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

      while (true) {
        mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
        const Info2Sm& inf = smem.info[iring.stage];
        const uint32_t v = inf.v;
        const uint32_t tile = inf.tile;
        const uint32_t n_fc1 = inf.n_fc1;
        const uint32_t n_fc2 = inf.n_fc2;
        if ((n_fc1 | n_fc2) == 0u) break;

        fence_proxy_async_shared_cta();
        bar_sync(kBarEpiAll, 256u);
        if (epi_warp == 0u && lane_id == 0u) {
          if (cta_rank == 0u) {
            mbar_arrive(&smem.info_empty[iring.stage]);
          } else {
            mbar_arrive_cluster_relaxed(&smem.info_empty[iring.stage], 0u);
          }
        }
        iring.advance();

        const uint32_t ring_v = v % act_ring_blocks;
        if (n_fc1 > 0u) {
          // ---- FC1 Epilogue: paired bf16x2 amax + balanced 8+8 odd-sub split + overlapped act_sf + TMA store ----
          const uint32_t n_tok = n_fc1;
          const uint32_t gen_v = v / act_ring_blocks;
          mbar_wait_parity_cta(&smem.tmem_full[acc.stage], acc.phase);
          TCGen05::fence_after_thread_sync();
          if (epi_warp == 0u && elect_one_lane()) {
            red_async_release_add(l1_empty + ring_v, 1u);
          }
          if (gen_v > 0u) {
            if (epi_warp == 0u && elect_one_lane()) {
              const uint32_t need_empty = gen_v * (2u * num_fc2_items);
              while (load_acquire_u32(l2_empty + ring_v) < need_empty) {
              }
            }
            bar_sync(kBarEpiAll, 256u);
          }
          const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);
          const uint32_t out_ch_base = tile * 128u + cta_rank * 64u;
          const uint32_t ring_row_base = ring_v * kBlockN;
          uint8_t* const act_sf_k =
              p.act_sf + (size_t(ring_v) * size_t(num_fc2_stages) + size_t(tile)) * (kSfbAtoms * kAtomBytes);

          const float act_scale = has_lb ? (p.half_beta * p.linear_beta) : p.half_beta;
          const uint32_t n_subs = div_ceil_u32(n_tok, 16u);
          const uint32_t even_32 = (n_subs >> 1) & ~1u;
          const uint32_t rem_subs = n_subs - (even_32 << 1);  // in {0, 1, 2, 3}
          const float inv448 = 1.0f / 448.0f;
          bool tmem_released = false;
          uint32_t tbuf = 0u;
          uint32_t tma_issued = 0u;

          // Primary 32-row batched loop (halves bar_sync_wg() & coalesces 32-lane q==1 act_sf stores!)
#pragma unroll 1
          for (uint32_t sub32 = wg; sub32 < even_32; sub32 += 2u) {
            const uint32_t n_base = sub32 * 32u;

            float d_tmp[32];
            TCGen05::ld_32x32b<32u>(taddr + n_base, d_tmp);
            TCGen05::wait_ld();
            if (rem_subs == 0u && sub32 + 2u >= even_32) {
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                if (cta_rank == 0u) {
                  mbar_arrive(&smem.tmem_empty[acc.stage]);
                } else {
                  mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
                }
              }
              tmem_released = true;
            }

            float y[16];
            __nv_bfloat162 amax_bf[8];
#pragma unroll
            for (uint32_t h16 = 0u; h16 < 2u; ++h16) {
              const uint32_t d_off = h16 * 16u;
              const uint32_t y_off = h16 * 8u;
              const uint32_t a_off = h16 * 4u;
              const uint32_t nb = n_base + h16 * 16u;
              const uint32_t valid_in_half = (n_tok > nb + r_half) ? (n_tok - (nb + r_half)) : 0u;
              if constexpr (kActSitu) {
#pragma unroll
                for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                  const uint32_t i0 = 2u * p2;
                  const uint32_t i1 = i0 + 1u;
                  const float send0 = is_up_lane ? d_tmp[d_off + i0] : d_tmp[d_off + 8u + i0];
                  const float send1 = is_up_lane ? d_tmp[d_off + i1] : d_tmp[d_off + 8u + i1];
                  const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                  const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                  const float g0 = is_up_lane ? peer0 : d_tmp[d_off + i0];
                  const float g1 = is_up_lane ? peer1 : d_tmp[d_off + i1];
                  const float u0 = is_up_lane ? d_tmp[d_off + 8u + i0] : peer0;
                  const float u1 = is_up_lane ? d_tmp[d_off + 8u + i1] : peer1;
                  const float2 v01 = eval_situ_pair_f16x2(
                      g0, g1, u0, u1, act_scale, p.inv_beta, p.inv_linear_beta, has_lb);
                  const float val0 = (i0 < valid_in_half) ? v01.x : 0.0f;
                  const float val1 = (i1 < valid_in_half) ? v01.y : 0.0f;
                  y[y_off + i0] = val0;
                  y[y_off + i1] = val1;
                  amax_bf[a_off + p2] = half16_reduce_max_abs_bf16x2(val0, val1);
                }
              } else {
#pragma unroll
                for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                  const uint32_t i0 = 2u * p2;
                  const uint32_t i1 = i0 + 1u;
                  const float send0 = is_up_lane ? d_tmp[d_off + i0] : d_tmp[d_off + 8u + i0];
                  const float send1 = is_up_lane ? d_tmp[d_off + i1] : d_tmp[d_off + 8u + i1];
                  const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                  const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                  const float g0 = is_up_lane ? peer0 : d_tmp[d_off + i0];
                  const float g1 = is_up_lane ? peer1 : d_tmp[d_off + i1];
                  const float u0 = is_up_lane ? d_tmp[d_off + 8u + i0] : peer0;
                  const float u1 = is_up_lane ? d_tmp[d_off + 8u + i1] : peer1;
                  const float val0 =
                      (i0 < valid_in_half)
                          ? eval_activation(g0, u0, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                          : 0.0f;
                  const float val1 =
                      (i1 < valid_in_half)
                          ? eval_activation(g1, u1, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                          : 0.0f;
                  y[y_off + i0] = val0;
                  y[y_off + i1] = val1;
                  amax_bf[a_off + p2] = half16_reduce_max_abs_bf16x2(val0, val1);
                }
              }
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
              const uint32_t y_off = h16 * 8u;
              const uint32_t a_off = h16 * 4u;
              const uint32_t row_off16 = h16 * 16u;
              const uint4 peer_u4 =
                  *reinterpret_cast<const uint4*>(&smem.amax_buf[wg][q ^ 1u][h16 * 8u + (r_half >> 1)]);
              const __nv_bfloat162* const peer_bf = reinterpret_cast<const __nv_bfloat162*>(&peer_u4);
              uint16_t qp[4];
              uint16_t sf_arr[4];
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                const uint32_t k0 = 2u * p2;
                const float2 af = __bfloat1622float2(__hmax2(amax_bf[a_off + p2], peer_bf[p2]));
                uint16_t sf01;
                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;"
                    : "=h"(sf01)
                    : "f"(af.y * inv448), "f"(af.x * inv448));
                sf_arr[p2] = sf01;
                const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
                const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
                const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
                const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
                qp[p2] = cvt_f32x2_to_e4m3x2(y[y_off + k0] * inv0, y[y_off + k0 + 1u] * inv1);
              }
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
            }
            bar_sync_wg();
            if (q == 0u && elect_one_lane()) {
              fence_proxy_async_shared_cta();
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

          // Optional single 16-row pair step when rem_subs in {2, 3} (e.g., n_tok=240: rows 192..223)
          if (rem_subs >= 2u) {
            const uint32_t sub = (even_32 << 1) + wg;
            const uint32_t n_base = sub * 16u;

            float d_tmp[16];
            TCGen05::ld_32x32b<16u>(taddr + n_base, d_tmp);
            TCGen05::wait_ld();
            if (rem_subs == 2u) {
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                if (cta_rank == 0u) {
                  mbar_arrive(&smem.tmem_empty[acc.stage]);
                } else {
                  mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
                }
              }
              tmem_released = true;
            }

            float y[8];
            __nv_bfloat162 amax_bf[4];
            const uint32_t valid_in_half = (n_tok > n_base + r_half) ? (n_tok - (n_base + r_half)) : 0u;
            if constexpr (kActSitu) {
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                const uint32_t i0 = 2u * p2;
                const uint32_t i1 = i0 + 1u;
                const float send0 = is_up_lane ? d_tmp[i0] : d_tmp[8u + i0];
                const float send1 = is_up_lane ? d_tmp[i1] : d_tmp[8u + i1];
                const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                const float g0 = is_up_lane ? peer0 : d_tmp[i0];
                const float g1 = is_up_lane ? peer1 : d_tmp[i1];
                const float u0 = is_up_lane ? d_tmp[8u + i0] : peer0;
                const float u1 = is_up_lane ? d_tmp[8u + i1] : peer1;
                const float2 v01 = eval_situ_pair_f16x2(
                    g0, g1, u0, u1, act_scale, p.inv_beta, p.inv_linear_beta, has_lb);
                const float val0 = (i0 < valid_in_half) ? v01.x : 0.0f;
                const float val1 = (i1 < valid_in_half) ? v01.y : 0.0f;
                y[i0] = val0;
                y[i1] = val1;
                amax_bf[p2] = half16_reduce_max_abs_bf16x2(val0, val1);
              }
            } else {
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                const uint32_t i0 = 2u * p2;
                const uint32_t i1 = i0 + 1u;
                const float send0 = is_up_lane ? d_tmp[i0] : d_tmp[8u + i0];
                const float send1 = is_up_lane ? d_tmp[i1] : d_tmp[8u + i1];
                const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                const float g0 = is_up_lane ? peer0 : d_tmp[i0];
                const float g1 = is_up_lane ? peer1 : d_tmp[i1];
                const float u0 = is_up_lane ? d_tmp[8u + i0] : peer0;
                const float u1 = is_up_lane ? d_tmp[8u + i1] : peer1;
                const float val0 =
                    (i0 < valid_in_half)
                        ? eval_activation(g0, u0, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                        : 0.0f;
                const float val1 =
                    (i1 < valid_in_half)
                        ? eval_activation(g1, u1, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                        : 0.0f;
                y[i0] = val0;
                y[i1] = val1;
                amax_bf[p2] = half16_reduce_max_abs_bf16x2(val0, val1);
              }
            }

            if (lane_id == 0u) {
              *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][0]) = *reinterpret_cast<const uint4*>(amax_bf);
            } else if (lane_id == 8u) {
              *reinterpret_cast<uint4*>(&smem.amax_buf[wg][q][4]) = *reinterpret_cast<const uint4*>(amax_bf);
            }
            if (q == 0u && elect_one_lane() && tma_issued >= 2u) {
              tma_store_wait_read<1>();
            }
            bar_sync_wg();

            const uint4 peer_u4 = *reinterpret_cast<const uint4*>(&smem.amax_buf[wg][q ^ 1u][r_half >> 1]);
            const __nv_bfloat162* const peer_bf = reinterpret_cast<const __nv_bfloat162*>(&peer_u4);

            uint16_t qp[4];
            uint16_t sf_arr[4];
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
              const uint32_t k0 = 2u * p2;
              const float2 af = __bfloat1622float2(__hmax2(amax_bf[p2], peer_bf[p2]));
              uint16_t sf01;
              asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;"
                  : "=h"(sf01)
                  : "f"(af.y * inv448), "f"(af.x * inv448));
              sf_arr[p2] = sf01;
              const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
              const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
              const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
              const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
              qp[p2] = cvt_f32x2_to_e4m3x2(y[k0] * inv0, y[k0 + 1u] * inv1);
            }
            if ((q & 1u) == 0u && (lane_id == 0u || lane_id == 8u)) {
              *reinterpret_cast<uint64_t*>(&smem.s_sf[wg][q >> 1][r_half]) =
                  *reinterpret_cast<const uint64_t*>(sf_arr);
            }

            const uint32_t w0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
            const uint32_t w1 = uint32_t(qp[2]) | (uint32_t(qp[3]) << 16);
            *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][wg][row0_local][col4_sw0]) = transpose_4x4_bytes(w0, g4);
            *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][wg][row1_local][col4_sw1]) = transpose_4x4_bytes(w1, g4);
            bar_sync_wg();
            if (q == 0u && elect_one_lane()) {
              fence_proxy_async_shared_cta();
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

          // Balanced 8+8 split for final odd 16-row sub-quad (e.g., n_tok=240/208/169 -> 0% WG1 idle!)
          if ((rem_subs & 1u) != 0u) {
            const uint32_t sub = n_subs - 1u;  // guaranteed even
            const uint32_t n_base = sub * 16u;
            const uint32_t wg_row_off = wg * 8u;

            float d_tmp[8];
            TCGen05::ld_32x32b<8u>(taddr + n_base + wg_row_off, d_tmp);
            TCGen05::wait_ld();
            TCGen05::fence_before_thread_sync();
            if (lane_id == 0u) {
              if (cta_rank == 0u) {
                mbar_arrive(&smem.tmem_empty[acc.stage]);
              } else {
                mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
              }
            }
            tmem_released = true;

            float y[4];
            __nv_bfloat162 amax_bf[2];
            const uint32_t valid_in_half =
                (n_tok > n_base + wg_row_off + r_half_tail) ? (n_tok - (n_base + wg_row_off + r_half_tail)) : 0u;
            if constexpr (kActSitu) {
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                const uint32_t i0 = 2u * p2;
                const uint32_t i1 = i0 + 1u;
                const float send0 = is_up_lane ? d_tmp[i0] : d_tmp[4u + i0];
                const float send1 = is_up_lane ? d_tmp[i1] : d_tmp[4u + i1];
                const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                const float g0 = is_up_lane ? peer0 : d_tmp[i0];
                const float g1 = is_up_lane ? peer1 : d_tmp[i1];
                const float u0 = is_up_lane ? d_tmp[4u + i0] : peer0;
                const float u1 = is_up_lane ? d_tmp[4u + i1] : peer1;
                const float2 v01 = eval_situ_pair_f16x2(
                    g0, g1, u0, u1, act_scale, p.inv_beta, p.inv_linear_beta, has_lb);
                const float val0 = (i0 < valid_in_half) ? v01.x : 0.0f;
                const float val1 = (i1 < valid_in_half) ? v01.y : 0.0f;
                y[i0] = val0;
                y[i1] = val1;
                amax_bf[p2] = half16_reduce_max_abs_bf16x2(val0, val1);
              }
            } else {
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                const uint32_t i0 = 2u * p2;
                const uint32_t i1 = i0 + 1u;
                const float send0 = is_up_lane ? d_tmp[i0] : d_tmp[4u + i0];
                const float send1 = is_up_lane ? d_tmp[i1] : d_tmp[4u + i1];
                const float peer0 = __shfl_xor_sync(0xFFFFFFFFu, send0, 8);
                const float peer1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 8);
                const float g0 = is_up_lane ? peer0 : d_tmp[i0];
                const float g1 = is_up_lane ? peer1 : d_tmp[i1];
                const float u0 = is_up_lane ? d_tmp[4u + i0] : peer0;
                const float u1 = is_up_lane ? d_tmp[4u + i1] : peer1;
                const float val0 =
                    (i0 < valid_in_half)
                        ? eval_activation(g0, u0, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                        : 0.0f;
                const float val1 =
                    (i1 < valid_in_half)
                        ? eval_activation(g1, u1, p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb)
                        : 0.0f;
                y[i0] = val0;
                y[i1] = val1;
                amax_bf[p2] = half16_reduce_max_abs_bf16x2(val0, val1);
              }
            }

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
            const __nv_bfloat162* const peer_bf = reinterpret_cast<const __nv_bfloat162*>(&peer_u2);
            uint16_t qp[2];
            uint16_t sf_arr[2];
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
              const uint32_t k0 = 2u * p2;
              const float2 af = __bfloat1622float2(__hmax2(amax_bf[p2], peer_bf[p2]));
              uint16_t sf01;
              asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;"
                  : "=h"(sf01)
                  : "f"(af.y * inv448), "f"(af.x * inv448));
              sf_arr[p2] = sf01;
              const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
              const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
              const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
              const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
              qp[p2] = cvt_f32x2_to_e4m3x2(y[k0] * inv0, y[k0 + 1u] * inv1);
            }
            if ((q & 1u) == 0u && (lane_id == 0u || lane_id == 8u)) {
              *reinterpret_cast<uint32_t*>(&smem.s_sf[0][q >> 1][wg_row_off + r_half_tail]) =
                  *reinterpret_cast<const uint32_t*>(sf_arr);
            }
            const uint32_t w0 = uint32_t(qp[0]) | (uint32_t(qp[1]) << 16);
            *reinterpret_cast<uint32_t*>(&smem.act_buf[tbuf][0][tail_row_local][tail_col4_sw]) =
                transpose_4x4_bytes(w0, g4);
            bar_sync(kBarEpiAll, 256u);
            if (epi_warp == 0u && elect_one_lane()) {
              fence_proxy_async_shared_cta();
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
          if (!tmem_released && lane_id == 0u) {
            if (cta_rank == 0u) {
              mbar_arrive(&smem.tmem_empty[acc.stage]);
            } else {
              mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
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
          const uint32_t pool_row_base = v * kBlockN;

          mbar_wait_parity_cta(&smem.tmem_full[acc.stage], acc.phase);
          TCGen05::fence_after_thread_sync();
          if (epi_warp == 0u && elect_one_lane()) {
            red_async_release_add(l2_empty + ring_v, 1u);
          }
          // Coalesced 256-thread precompute of peer combine base addresses & weights (ordered after tmem_full!)
          if (valid_mt && epi_tid < n_tok) {
            const uint32_t dst = p.row_dst[pool_row_base + epi_tid];
            const uint32_t r_d = dst >> 24;
            smem.s_peer_addr[epi_tid] = p.peer_bases[r_d] + comb_slot_off +
                                        uint64_t(dst & 0x00FFFFFFu) * uint64_t(H) * 2ull + my_mt_byte_off;
            smem.s_row_w[epi_tid] = p.row_weight[pool_row_base + epi_tid];
            smem.s_is_rem[epi_tid] = static_cast<uint8_t>(r_d != my_rank);
          }
          bar_sync(kBarEpiAll, 256u);
          const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);

          const uint32_t n_subs = div_ceil_u32(n_tok, 16u);
          const uint32_t even_subs = n_subs & ~1u;
          const bool has_odd_tail = (n_subs & 1u) != 0u;
          bool tmem_released = false;
          uint32_t fbuf = 0u;
#pragma unroll 1
          for (uint32_t sub = wg; sub < even_subs; sub += 2u) {
            const uint32_t n_base = sub * 16u;
            float d0[16];
            if (valid_mt) {
              TCGen05::ld_32x32b<16u>(taddr + n_base, d0);
              TCGen05::wait_ld();
            }
            if (!has_odd_tail && sub + 2u >= even_subs) {
              TCGen05::fence_before_thread_sync();
              if (lane_id == 0u) {
                if (cta_rank == 0u) {
                  mbar_arrive(&smem.tmem_empty[acc.stage]);
                } else {
                  mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
                }
              }
              tmem_released = true;
            }
            if (valid_mt) {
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
                    *reinterpret_cast<__nv_bfloat162*>(&smem.fc2_buf[fbuf][wg][r0 + is_odd][ch_pair_sw]) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                  }
                }
              } else {
#pragma unroll
                for (uint32_t p2 = 0u; p2 < 8u; ++p2) {
                  const uint32_t r0 = 2u * p2;
                  if (n_base + r0 < n_tok) {
                    const float a0 = d0[r0] * smem.s_row_w[n_base + r0];
                    const float a1 =
                        (n_base + r0 + 1u < n_tok) ? (d0[r0 + 1u] * smem.s_row_w[n_base + r0 + 1u]) : 0.0f;
                    const float send_v = is_odd ? a0 : a1;
                    const float recv_v = __shfl_xor_sync(0xFFFFFFFFu, send_v, 1);
                    const float v0 = is_odd ? recv_v : a0;
                    const float v1 = is_odd ? a1 : recv_v;
                    *reinterpret_cast<__nv_bfloat162*>(&smem.fc2_buf[fbuf][wg][r0 + is_odd][ch_pair_sw]) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                  }
                }
              }
              bar_sync_wg();
              if (n_base + 16u <= n_tok) {
                const uint32_t row0 = row_off;
                const uint32_t row1 = 8u + row_off;
                const uint4 v0 = *reinterpret_cast<const uint4*>(&smem.fc2_buf[fbuf][wg][row0][col_v8_sw * 8u]);
                const uint4 v1 = *reinterpret_cast<const uint4*>(&smem.fc2_buf[fbuf][wg][row1][col_v8_sw * 8u]);
                const uint64_t addr0 = smem.s_peer_addr[n_base + row0] + uint64_t(col_v8) * 16ull;
                const uint64_t addr1 = smem.s_peer_addr[n_base + row1] + uint64_t(col_v8) * 16ull;
                red_sys_v4_bf16x2(addr0, v0.x, v0.y, v0.z, v0.w, smem.s_is_rem[n_base + row0] != 0u);
                red_sys_v4_bf16x2(addr1, v1.x, v1.y, v1.z, v1.w, smem.s_is_rem[n_base + row1] != 0u);
              } else {
#pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                  const uint32_t row = r * 8u + row_off;
                  if (n_base + row < n_tok) {
                    const uint4 v_bf = *reinterpret_cast<const uint4*>(&smem.fc2_buf[fbuf][wg][row][col_v8_sw * 8u]);
                    const uint64_t addr = smem.s_peer_addr[n_base + row] + uint64_t(col_v8) * 16ull;
                    red_sys_v4_bf16x2(addr, v_bf.x, v_bf.y, v_bf.z, v_bf.w, smem.s_is_rem[n_base + row] != 0u);
                  }
                }
              }
              fbuf ^= 1u;
            }
          }
          if (has_odd_tail) {
            const uint32_t n_base = (n_subs - 1u) * 16u + wg * 8u;
            float d0[8];
            if (valid_mt && n_base < n_tok) {
              TCGen05::ld_32x32b<8u>(taddr + n_base, d0);
              TCGen05::wait_ld();
            }
            TCGen05::fence_before_thread_sync();
            if (lane_id == 0u) {
              if (cta_rank == 0u) {
                mbar_arrive(&smem.tmem_empty[acc.stage]);
              } else {
                mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
              }
            }
            tmem_released = true;
            if (valid_mt && n_base < n_tok) {
#pragma unroll
              for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                const uint32_t r0 = 2u * p2;
                if (n_base + r0 < n_tok) {
                  const float a0 = d0[r0] * smem.s_row_w[n_base + r0];
                  const float a1 =
                      (n_base + r0 + 1u < n_tok) ? (d0[r0 + 1u] * smem.s_row_w[n_base + r0 + 1u]) : 0.0f;
                  const float send_v = is_odd ? a0 : a1;
                  const float recv_v = __shfl_xor_sync(0xFFFFFFFFu, send_v, 1);
                  const float v0 = is_odd ? recv_v : a0;
                  const float v1 = is_odd ? a1 : recv_v;
                  *reinterpret_cast<__nv_bfloat162*>(&smem.fc2_buf[fbuf][wg][r0 + is_odd][ch_pair_sw]) =
                      __float22bfloat162_rn(make_float2(v0, v1));
                }
              }
              bar_sync_wg();
              if (n_base + row_off < n_tok) {
                const uint4 v_bf = *reinterpret_cast<const uint4*>(&smem.fc2_buf[fbuf][wg][row_off][col_v8_sw * 8u]);
                const uint64_t addr = smem.s_peer_addr[n_base + row_off] + uint64_t(col_v8) * 16ull;
                red_sys_v4_bf16x2(addr, v_bf.x, v_bf.y, v_bf.z, v_bf.w, smem.s_is_rem[n_base + row_off] != 0u);
              }
            }
          }
          if (!tmem_released && lane_id == 0u) {
            if (cta_rank == 0u) {
              mbar_arrive(&smem.tmem_empty[acc.stage]);
            } else {
              mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
            }
          }
        }
        acc.advance();
      }
    } else {
      // ---- 4 Pull-Dispatch Warps (128 threads/CTA = 592 global warps on 148-SM B300!) ----
      setmaxnreg_dec<88u>();
      // Phase A: count local experts in smem.slots[0], push per-rank counts + src_idx to owners, release slots[0].
      // Phase B: pull remote (x, x_sf, w) via 1D TMA directly into L2-hot l1_x/l1_sf/meta rings, 100% overlapped!
      const uint32_t dw = warp_id - WARP_DISP_START;
      const uint32_t dtid = dw * 32u + lane_id;
      const uint32_t gwarp_d = blockIdx.x * kNumDispWarps + dw;
      const uint32_t total_dwarps = gridDim.x * kNumDispWarps;
      const uint32_t gtid_d = blockIdx.x * (kNumDispWarps * 32u) + dtid;
      const uint32_t total_dthreads = gridDim.x * (kNumDispWarps * 32u);
      const uint32_t K = p.K;
      const uint32_t total_local_slots = p.T_local * K;
      const int32_t base_off = (ep == 1u) ? static_cast<int32_t>(p.expert_offset) : 0;
      const int32_t* const my_disp_ids =
          reinterpret_cast<const int32_t*>(my_symm_base + p.dispatch_ids_off) +
          size_t(slot * p.slot_tokens + rank * p.T_local) * size_t(K);
      uint32_t* const smem_ecnt = reinterpret_cast<uint32_t*>(smem.slots[0]);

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
      // All 128 dispatch threads finished reading smem.slots[0] -> release it to WARP_TMA!
      mbar_arrive(&smem.phase_a_done);

      // Phase B: wait recv_cnt_sum, then pull remote tokens via 1D TMA directly into L2-hot l1_x/l1_sf/meta rings!
      constexpr uint32_t kCacheG = 4u;
      uint32_t reg_cnt[kCacheG];
#pragma unroll
      for (uint32_t g = 0u; g < kCacheG; ++g) {
        const uint32_t le = g * 32u + lane_id;
        uint32_t c = 0u;
        if (le < E_local) {
          uint64_t v64;
          do {
            v64 = load_acquire_sys_u64(my_recv_cnt_sum + le);
          } while (static_cast<uint32_t>(v64 >> 32) != ep);
          c = static_cast<uint32_t>(v64);
        }
        reg_cnt[g] = c;
      }
      for (uint32_t le = kCacheG * 32u + lane_id; le < E_local; le += 32u) {
        uint64_t v64;
        do {
          v64 = load_acquire_sys_u64(my_recv_cnt_sum + le);
        } while (static_cast<uint32_t>(v64 >> 32) != ep);
      }
      __syncwarp();

      auto get_e_cnt = [&](uint32_t e_idx) -> uint32_t {
        uint32_t val;
        switch (e_idx >> 5) {
          case 0u: val = reg_cnt[0]; break;
          case 1u: val = reg_cnt[1]; break;
          case 2u: val = reg_cnt[2]; break;
          case 3u: val = reg_cnt[3]; break;
          default: return static_cast<uint32_t>(my_recv_cnt_sum[e_idx]);
        }
        return __shfl_sync(0xFFFFFFFFu, val, e_idx & 31u);
      };

      const uint64_t pol_evict_first = make_evict_first_policy();
      const uint64_t pol_evict_normal = make_evict_normal_policy();
      uint32_t pull_phase = 0u;
      int32_t cur_e = -1;
      int32_t loaded_e = -1;
      uint32_t e_tok_start = 0u;
      uint32_t e_tok_end = 0u;
      uint32_t e_cnt = 0u;
      uint32_t e_v0 = 0u;
      uint32_t e_nv = 0u;
      uint32_t e_blk_stride = kBlockN;
      uint32_t rank_cnt = 0u;
      const uint32_t chunk0 = (H < kPullChunkBytes) ? H : kPullChunkBytes;

      for (uint32_t tok_idx = gwarp_d;; tok_idx += total_dwarps) {
        while (tok_idx >= e_tok_end) {
          ++cur_e;
          if (static_cast<uint32_t>(cur_e) >= E_local) break;
          e_v0 += e_nv;
          e_tok_start = e_tok_end;
          e_cnt = get_e_cnt(static_cast<uint32_t>(cur_e));
          e_tok_end += e_cnt;
          e_nv = (e_cnt > 0u) ? div_ceil_u32(e_cnt, kBlockN) : 0u;
          e_blk_stride = (e_nv > 1u) ? ((div_ceil_u32(e_cnt, e_nv) + 15u) & ~15u) : kBlockN;
        }
        if (static_cast<uint32_t>(cur_e) >= E_local) break;

        if (cur_e != loaded_e) {
          // A rank's recv_cnt write may land after its red_add to recv_cnt_sum; wait for its arrival bit!
          uint32_t rc = 0u;
          if (lane_id < ep) {
            uint64_t v64;
            do {
              v64 = load_acquire_sys_u64(my_recv_cnt + size_t(cur_e) * size_t(ep) + lane_id);
            } while (static_cast<uint32_t>(v64 >> 32) == 0u);
            rc = static_cast<uint32_t>(v64);
          }
          rank_cnt = rc;
          loaded_e = cur_e;
        }

        const uint32_t off_in_e = tok_idx - e_tok_start;
        const uint32_t local_blk = off_in_e / e_blk_stride;
        const uint32_t loc_in_v = off_in_e - local_blk * e_blk_stride;
        const uint32_t v = e_v0 + local_blk;
        const uint32_t ring_v = v % act_ring_blocks;
        const uint32_t gen_v = v / act_ring_blocks;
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
        // Rank-rotated bijective token permutation within each (cur_e, src_rank) to break
        // cross-GPU lockstep NVLink read/atomic-combine contention in skewed routing!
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
              my_src_idx + (size_t(cur_e) * size_t(ep) + src_rank) * size_t(p.pull_src_stride) + slot_in_r;
          uint32_t raw;
          do {
            raw = load_acquire_sys_u32(sptr);
          } while (raw == 0u);
          *sptr = 0u;  // Zero-on-read for clean reuse on gen+2!
          tok_k_idx = raw - 1u;
        }
        tok_k_idx = __shfl_sync(0xFFFFFFFFu, tok_k_idx, 0);
        const uint32_t src_tok = tok_k_idx / K;
        const uint32_t src_k = tok_k_idx - src_tok * K;

        // Wait ONLY for FC1 to release l1_x/l1_sf ring slot (decoupled from FC2 l2_empty!)
        if (gen_v > 0u) {
          if (elect_one_lane()) {
            const uint32_t need_l1_e = gen_v * (2u * num_m128);
            while (load_acquire_u32(l1_empty + ring_v) < need_l1_e) {
            }
          }
          __syncwarp();
        }

        const uint64_t src_base = p.peer_bases[src_rank];
        const size_t src_row_flat =
            size_t(slot) * size_t(p.slot_tokens) + size_t(src_rank) * size_t(p.T_local) + src_tok;
        const uint8_t* const src_x_ptr =
            reinterpret_cast<const uint8_t*>(src_base + p.dispatch_x_off) + src_row_flat * size_t(H);
        const uint32_t ring_row = ring_v * kBlockN + loc_in_v;
        const uint32_t pool_row = v * kBlockN + loc_in_v;
        uint8_t* const dst_x_ptr = p.x_perm + size_t(ring_row) * size_t(H);

        if (elect_one_lane()) {
          mbar_arrive_expect_tx(&smem.pull_mbar[dw], chunk0);
          tma_load_1d_hint(smem.pull_buf[dw], src_x_ptr, chunk0, &smem.pull_mbar[dw], pol_evict_first);
        }

        // Overlapped with Chunk 0 NVLink TMA flight: copy UTCCP-swizzled SF + flat row_dst/row_weight!
        const uint32_t* const src_sf_u32 =
            reinterpret_cast<const uint32_t*>(src_base + p.dispatch_sf_off + src_row_flat * size_t(H >> 5));
        const uint32_t atom = loc_in_v >> 7;
        const uint32_t quad_in_4 = (loc_in_v >> 5) & 3u;
        const uint32_t row_in_32 = loc_in_v & 31u;
        uint8_t* const dst_sf_base = p.x_sf_perm + size_t(ring_v) * size_t(num_fc1_k128) * kSfbTxBytes +
                                     size_t(atom) * kAtomBytes + row_in_32 * 16u + quad_in_4 * 4u;
        for (uint32_t st = lane_id; st < num_fc1_k128; st += 32u) {
          *reinterpret_cast<uint32_t*>(dst_sf_base + size_t(st) * kSfbTxBytes) = src_sf_u32[st];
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
          red_async_release_add(l1_full + ring_v, is_last_tok ? (kBlockN - blk_n_tok + 1u) : 1u);
        }
      }
    }
  }

  __syncthreads();
  cluster_sync();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    tcgen05_dealloc_2sm(tmem_base, kTmemCols);
  }

  // Global EP NVLink Barrier #2 + symmetric pull-count cleanup + 128-bit Vectorized BF16 Output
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
        const uint4 r0 = res_v4[i];
        const uint4 r1 = res_v4[i + gstride];
        const uint4 r2 = res_v4[i + gstride * 2u];
        const uint4 r3 = res_v4[i + gstride * 3u];
        auto fuse_res = [](uint4 s, uint4 r) -> uint4 {
          float2 a01 = make_float2(0.0f, 0.0f), a23 = make_float2(0.0f, 0.0f),
                 a45 = make_float2(0.0f, 0.0f), a67 = make_float2(0.0f, 0.0f);
          add_bf16x8(s, a01, a23, a45, a67);
          add_bf16x8(r, a01, a23, a45, a67);
          return pack_bf16x8(a01, a23, a45, a67);
        };
        s0 = fuse_res(s0, r0);
        s1 = fuse_res(s1, r1);
        s2 = fuse_res(s2, r2);
        s3 = fuse_res(s3, r3);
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
      if (has_res) {
        float2 a01 = make_float2(0.0f, 0.0f), a23 = make_float2(0.0f, 0.0f),
               a45 = make_float2(0.0f, 0.0f), a67 = make_float2(0.0f, 0.0f);
        add_bf16x8(sum, a01, a23, a45, a67);
        add_bf16x8(res_v4[i], a01, a23, a45, a67);
        sum = pack_bf16x8(a01, a23, a45, a67);
      }
      out_v4[i] = sum;
      comb_v4[i] = zero_v4;
    }
  } else {
    for (uint32_t i = gtid; i < total_v8; i += gstride) {
      const uint32_t t = i / h_v8;
      const uint32_t c8 = i - t * h_v8;
      const uint32_t col = c8 << 3;
      uint4 sum = comb_v4[i];
      if (has_res) {
        float2 a01 = make_float2(0.0f, 0.0f), a23 = make_float2(0.0f, 0.0f),
               a45 = make_float2(0.0f, 0.0f), a67 = make_float2(0.0f, 0.0f);
        add_bf16x8(sum, a01, a23, a45, a67);
        add_bf16x8(*reinterpret_cast<const uint4*>(p.residual + size_t(t) * p.res_row_stride + col),
                   a01, a23, a45, a67);
        sum = pack_bf16x8(a01, a23, a45, a67);
      }
      *reinterpret_cast<uint4*>(p.out + size_t(t) * p.out_row_stride + col) = sum;
      comb_v4[i] = zero_v4;
    }
  }
  if (blockIdx.x == 0u && tid == 0u) {
    p.local_state[2] = gen;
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
