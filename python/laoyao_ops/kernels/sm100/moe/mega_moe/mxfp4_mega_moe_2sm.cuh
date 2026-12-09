#pragma once

// Blackwell SM100/SM103 2-SM Cluster Cooperative (`cta_group::2`) MegaMoE (`kBlockN` in {64, 128, 192, 240}):
//   - Cluster = (2, 1, 1): 74 cooperative 2-SM clusters on 148-SM B300.
//   - Logical tcgen05 MMA shape: M = 256 (128/CTA), dynamic N = align_up_16(n_tok) <= kBlockN, K = 32.
//   - Zero cluster-scope MEMBAR/CCTL stalls in hot loops: CTA 1 TMA (`UTMALDG.2D.2CTA`) completes directly on
//     CTA 0's `full[s]`, CTA 1 SF relays via 1-insn relaxed cluster arrive, and DSMEM metadata/gate-up exchange
//     uses `st.async.shared::cluster` + `fence.proxy.async.shared::cta` before consumer reuse.
//   - 8-warp (2-warpgroup) 16-token sub-quad software-pipelined epilogue: double-buffered DSMEM exchange +
//     hardware `redux.max.abs`/`cvt.ue8m0x2` MXFP8 requant in FC1 (1 WG barrier/sub-quad), double-buffered
//     XOR-swizzled zero-bank-conflict SMEM transpose + 3-buffered preloaded metadata + 100%-overlapped
//     256B-coalesced `red.v4.bf16x2` NVLink combine in FC2 (1 WG barrier/sub-quad), followed by in-kernel
//     EP Barrier #2 and 128-bit vectorized BF16 output (+ zero-on-read combine_buf + optional residual).
//   - 2-slot TMEM SF ring (`32` cols) unlocks `kBlockN = 240`:
//       kBlockN =  64: kAccStages = 4, kStages = 9 (288/512 TMEM cols), half-B =  32x128 ( 4 KiB/CTA).
//       kBlockN = 128: kAccStages = 3, kStages = 8 (416/512 TMEM cols), half-B =  64x128 ( 8 KiB/CTA).
//       kBlockN = 192: kAccStages = 2, kStages = 6 (416/512 TMEM cols), half-B =  96x128 (12 KiB/CTA).
//       kBlockN = 240: kAccStages = 2, kStages = 6 (512/512 TMEM cols), half-B = 120x128 (15 KiB/CTA).
//
// Included inside the anonymous namespace of `mxfp4_mega_moe.cu` after shared primitives & `MegaMoeParams`.

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ uint32_t get_cta_rank_in_cluster() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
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

struct alignas(16) Info2Sm {
  uint32_t v;
  uint32_t tile;
  uint32_t e;
  uint32_t row_base;
  uint16_t k_start;
  uint16_t k_end;
  uint8_t w_reused;
  uint8_t n_fc1;
  uint8_t n_fc2;
  uint8_t pad;
};
static_assert(sizeof(Info2Sm) == 32, "Info2Sm must be 32 bytes (2 x uint4)");

constexpr uint32_t kNumThreads2Sm = 384u;  // 4 producer/MMA/sched warps + 8 epilogue warps (2 WGs x 4 warps)
constexpr uint32_t kBarEpiWg0 = 4u;
constexpr uint32_t kBarEpiWg1 = 5u;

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
  union alignas(16) {
    float dsmem_buf[2][2][4][2][32][4];     // 16 KiB: [buf][wg][q][half][lane][0..3], 0-conflict 16B LDS/STAS
    __nv_bfloat16 fc2_buf[2][2][16][128];   // 16 KiB: [buf][wg][row][ch], XOR row-parity swizzle, 0 conflicts
  };
  union alignas(16) {
    uint8_t s_sf[kMaxWgSubs][2][16][4];     // Full-tile FC1 scale pack [sub/2][wg][row][q] (0 loop barriers!)
    struct {
      uint64_t s_peer_addr[3][2][16];       // 768 B: 3-buffered preloaded peer_row_addr [mb][wg][row]
      float s_row_w[3][2][16];              // 384 B: 3-buffered preloaded row_weight [mb][wg][row]
      uint8_t s_is_rem[3][2][16];           // 96 B:  3-buffered preloaded remote flag [mb][wg][row]
    };
  };
  alignas(16) Info2Sm info[kInfoDepth];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t sf_full[kStages];
  uint64_t tmem_full[kAccStages];
  uint64_t tmem_empty[kAccStages];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint64_t epi_rx_full[2][2][4];
  uint64_t epi_rx_empty[2][2][4];
  uint32_t tmem_base;

  __device__ __forceinline__ uint8_t* a(uint32_t s) { return slots[s]; }
  __device__ __forceinline__ uint8_t* b(uint32_t s) { return slots[s] + kABoxBytes; }
  __device__ __forceinline__ uint8_t* sfa(uint32_t s) { return slots[s] + kABoxBytes + kHalfBBoxBytes; }
  __device__ __forceinline__ uint8_t* sfb(uint32_t s) { return sfa(s) + 2u * kAtomBytes; }
};

template <uint32_t kBlockN>
__host__ __device__ constexpr uint32_t compute_num_stages_2sm() {
  using S1 = Smem2Sm<kBlockN, 1>;
  constexpr uint32_t kPerStage = S1::kSlotBytes + 3u * sizeof(uint64_t);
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
  const uint32_t peer_cta = cta_rank ^ 1u;
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;
  const uint32_t H = p.H;
  const uint32_t I_local = p.I_local;

  // Initialize 2-SM TMEM + mbarriers + prefetch tensormaps (PDL-overlapped with gather_x!)
  if (warp_id == WARP_SF) {
    tcgen05_alloc_2sm(&smem.tmem_base, kTmemCols);
    tcgen05_relinquish_2sm();
    TCGen05::fence_before_thread_sync();
  } else if (warp_id == WARP_MMA && lane_id == 0u) {
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbar_init(&smem.full[s], 4u);     // CTA0 TMA + CTA0 SF + CTA1 2CTA-TMA + CTA1 SF-relay -> CTA 0's full[s]
      mbar_init(&smem.empty[s], 1u);
      mbar_init(&smem.sf_full[s], 1u);  // CTA1 local sfa+sfb completion -> relayed to CTA 0's full[s]
    }
    for (uint32_t i = 0u; i < kAccStages; ++i) {
      mbar_init(&smem.tmem_full[i], 1u);
      mbar_init(&smem.tmem_empty[i], 16u);  // 8 epi warps x 2 CTAs
    }
    for (uint32_t i = 0u; i < kInfoDepth; ++i) {
      mbar_init(&smem.info_full[i], 1u);
      mbar_init(&smem.info_empty[i], 3u);  // CTA0 MMA + CTA0 EPI + CTA1 EPI
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
      for (uint32_t wg = 0u; wg < 2u; ++wg) {
        for (uint32_t q = 0u; q < 4u; ++q) {
          mbar_init(&smem.epi_rx_full[b][wg][q], 1u);
          mbar_init(&smem.epi_rx_empty[b][wg][q], 1u);
        }
      }
    }
    fence_barrier_init();
  } else if (warp_id == WARP_TMA && lane_id == 0u) {
    prefetch_tensormap(&tmap_w13);
    prefetch_tensormap(&tmap_w2);
    prefetch_tensormap(&tmap_x);
    prefetch_tensormap(&tmap_act);
  }

  pdl_wait_primary();
  __syncthreads();
  cluster_sync();
  TCGen05::fence_after_thread_sync();

  const uint32_t gen = p.local_state[2] + 1u;
  uint32_t bar_seq = p.local_state[1];
  const uint32_t slot = gen & 1u;
  const uint32_t num_v = p.counters[p.zero_words];
  const uint32_t tmem_base = smem.tmem_base;

  if (num_v > 0u) {
    const uint32_t num_m128 = I_local >> 7;
    const uint32_t num_fc1_k128 = H >> 7;
    const uint32_t num_h_tiles = H >> 7;
    const uint32_t num_fc2_items = (num_h_tiles + 1u) >> 1;
    const uint32_t num_fc2_stages = num_m128;
    const size_t w13_sf_expert_bytes = size_t(2) * size_t(I_local) * size_t(H >> 5);
    const size_t w2_sf_expert_bytes = size_t(H) * size_t(I_local >> 5);

    if (warp_id == WARP_TMA) {
      if (elect_one_lane()) {
        const uint64_t policy_evict_first = make_evict_first_policy();
        const uint64_t policy_evict_normal = make_evict_normal_policy();
        Ring<kStages> ring;
        Ring<kInfoDepth> iring;

        // ---- FC1 TMA Producer (CTA 0 = 128 gate + sfa0 + B0, CTA 1 = 128 up + B1 via UTMALDG.2D.2CTA -> CTA 0 full[s]) ----
        while (true) {
          mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
          const Info2Sm& inf = smem.info[iring.stage];
          const uint32_t n_tok = inf.n_fc1;
          if (n_tok == 0u) break;

          const uint32_t e = inf.e;
          const uint32_t tile = inf.tile;
          const uint32_t k_end = inf.k_end;
          const uint32_t eff_n = (n_tok + 15u) & ~15u;
          const uint32_t b_row_off = (cta_rank == 0u) ? 0u : (eff_n >> 1);
          const int32_t x_row = static_cast<int32_t>(inf.row_base + b_row_off);
          const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
          const int32_t y_w =
              static_cast<int32_t>(e * 2u * I_local + (cta_rank == 0u ? 0u : I_local) + tile * 128u);
          const uint8_t* sfa_base = p.w13_sf + size_t(e) * w13_sf_expert_bytes +
                                    size_t(tile) * size_t(num_fc1_k128) * kAtomBytes;
          const uint32_t cta0_tx = kWeightBoxTx + kAtomBytes + S::kHalfBBoxBytes;
          const uint32_t cta1_tx = kWeightBoxTx + S::kHalfBBoxBytes;
          iring.advance();

          for (uint32_t st = 0u; st < k_end; ++st) {
            mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint64_t* bar = &smem.full[ring.stage];
            const int32_t x_coord = static_cast<int32_t>(st << 7);

            if (cta_rank == 0u) {
              mbar_arrive_expect_tx(bar, cta0_tx);
              tma_load_2d_hint(to_shared(smem.a(ring.stage)), &tmap_w13, x_coord, y_w, bar, policy);
              bulk_load_hint(smem.sfa(ring.stage), sfa_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              tma_load_2d(to_shared(smem.b(ring.stage)), &tmap_x, x_coord, x_row, bar);
            } else {
              const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
              mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, cta1_tx);
              tma_load_2d_hint_2cta(to_shared(smem.a(ring.stage)), &tmap_w13, x_coord, y_w, bar0, policy);
              tma_load_2d_2cta(to_shared(smem.b(ring.stage)), &tmap_x, x_coord, x_row, bar0);
            }
            ring.advance();
          }
        }

        // ---- FC2 TMA Producer (CTA 0 = H-tile mt0 + sfa0 + B0, CTA 1 = H-tile mt0+1 + B1 via UTMALDG.2D.2CTA) ----
        uint32_t cur_v_fc2 = 0xFFFFFFFFu;
        while (true) {
          mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
          const Info2Sm& inf = smem.info[iring.stage];
          const uint32_t n_tok = inf.n_fc2;
          if (n_tok == 0u) break;

          const uint32_t v = inf.v;
          const uint32_t e = inf.e;
          const uint32_t mt0 = 2u * inf.tile;
          const uint32_t my_mt = (cta_rank == 0u || (mt0 + 1u) >= num_h_tiles) ? mt0 : (mt0 + 1u);
          const uint32_t eff_n = (n_tok + 15u) & ~15u;
          const uint32_t b_row_off = (cta_rank == 0u) ? 0u : (eff_n >> 1);
          const int32_t act_row = static_cast<int32_t>(inf.row_base + b_row_off);
          const uint32_t k_end = inf.k_end;
          const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
          const int32_t y_m = static_cast<int32_t>(e * H + my_mt * 128u);
          const uint8_t* sfa_base = p.w2_sf + size_t(e) * w2_sf_expert_bytes +
                                    size_t(mt0) * size_t(num_fc2_stages) * kAtomBytes;
          const uint32_t cta0_tx = kWeightBoxTx + kAtomBytes + S::kHalfBBoxBytes;
          const uint32_t cta1_tx = kWeightBoxTx + S::kHalfBBoxBytes;
          iring.advance();

          if (v != cur_v_fc2) {
            fence_proxy_async_global();
            cur_v_fc2 = v;
          }

          for (uint32_t st = 0u; st < k_end; ++st) {
            mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
            uint64_t* bar = &smem.full[ring.stage];
            const int32_t x_coord = static_cast<int32_t>(st << 7);

            if (cta_rank == 0u) {
              mbar_arrive_expect_tx(bar, cta0_tx);
              tma_load_2d_hint(to_shared(smem.a(ring.stage)), &tmap_w2, x_coord, y_m, bar, policy);
              bulk_load_hint(smem.sfa(ring.stage), sfa_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              tma_load_2d(to_shared(smem.b(ring.stage)), &tmap_act, x_coord, act_row, bar);
            } else {
              const uint32_t bar0 = mapa_shared_cluster(to_shared(bar), 0u);
              mbar_arrive_expect_tx_cluster_relaxed(bar, 0u, cta1_tx);
              tma_load_2d_hint_2cta(to_shared(smem.a(ring.stage)), &tmap_w2, x_coord, y_m, bar0, policy);
              tma_load_2d_2cta(to_shared(smem.b(ring.stage)), &tmap_act, x_coord, act_row, bar0);
            }
            ring.advance();
          }
        }
      }
    } else if (warp_id == WARP_SCHED) {
      // Leader CTA 0 schedules tasks for the whole 2-SM cluster and pushes 32B Info2Sm to CTA 1 via st.async!
      if (cta_rank == 0u && lane_id == 0u) {
        Ring<kInfoDepth> iring;
        Ring<kInfoDepth> prev_ring;
        bool has_prev = false;
        const uint32_t claim1_word = p.max_v;
        const uint32_t claim2_word = p.max_v + 1u;

        auto publish_info = [&](const Info2Sm& val) {
          mbar_wait_parity_cta(&smem.info_empty[iring.stage], iring.phase ^ 1u);
          smem.info[iring.stage] = val;
          const uint4* src4 = reinterpret_cast<const uint4*>(&val);
          uint4* dst4 = reinterpret_cast<uint4*>(&smem.info[iring.stage]);
          mbar_arrive(&smem.info_full[iring.stage]);
          mbar_arrive_expect_tx_cluster_relaxed(&smem.info_full[iring.stage], 1u, sizeof(Info2Sm));
          st_async_cluster_u4(dst4 + 0, 1u, src4[0], &smem.info_full[iring.stage]);
          st_async_cluster_u4(dst4 + 1, 1u, src4[1], &smem.info_full[iring.stage]);
        };

        // ---- FC1 Cluster Scheduler ----
        {
          const uint32_t num_items = num_m128 * num_v;
          uint32_t claim_next = cluster_id;
          while (claim_next < num_items) {
            const uint32_t i = claim_next;
            const uint32_t v = i / num_m128;
            const uint32_t tile = i % num_m128;
            const VInfo vi = p.vinfo[v];

            Info2Sm val{};
            val.v = v;
            val.tile = tile;
            val.e = vi.expert();
            val.row_base = vi.row_base;
            val.k_start = 0u;
            val.k_end = static_cast<uint16_t>(num_fc1_k128);
            val.w_reused = vi.reused() ? 1u : 0u;
            val.n_fc1 = static_cast<uint8_t>(vi.count());
            val.n_fc2 = 0u;
            publish_info(val);

            // Full kInfoDepth lookahead in steady state; throttle to 1-ahead in final 3 waves to eliminate tail skew!
            if (has_prev && (i + 3u * num_clusters >= num_items)) {
              mbar_wait_parity_cta(&smem.info_empty[prev_ring.stage], prev_ring.phase);
            }
            claim_next = num_clusters + atomicAdd(p.counters + claim1_word, 1u);
            prev_ring = iring;
            has_prev = true;
            iring.advance();
          }
        }

        // ---- FC2 Cluster Scheduler ----
        {
          const uint32_t num_claims = num_fc2_items * num_v;
          const uint32_t num_full = num_v >> 3;
          const uint32_t num_rest = num_v & 7u;
          const uint32_t full_claims = num_full * 8u * num_fc2_items;
          const uint32_t fc1_done_target = 2u * num_m128;  // Both CTA 0 and CTA 1 arrive per FC1 tile!
          uint32_t claim_next = (num_claims > 0u) ? atomicAdd(p.counters + claim2_word, 1u) : 0u;

          while (claim_next < num_claims) {
            const uint32_t j = claim_next;
            const bool throttle_tail = (j + 3u * num_clusters >= num_claims);
            if (!throttle_tail) {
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
            while (load_acquire_u32(p.counters + v) < fc1_done_target) {
            }

            Info2Sm val{};
            val.v = v;
            val.tile = tile;
            val.e = vi.expert();
            val.row_base = vi.row_base;
            val.k_start = 0u;
            val.k_end = static_cast<uint16_t>(num_fc2_stages);
            val.w_reused = vi.reused() ? 1u : 0u;
            val.n_fc1 = 0u;
            val.n_fc2 = static_cast<uint8_t>(vi.count());
            publish_info(val);
            if (throttle_tail) {
              if (has_prev) {
                mbar_wait_parity_cta(&smem.info_empty[prev_ring.stage], prev_ring.phase);
              }
              claim_next = atomicAdd(p.counters + claim2_word, 1u);
            }
            prev_ring = iring;
            has_prev = true;
            iring.advance();
          }

          Info2Sm end_val{};
          publish_info(end_val);
        }
      }
    } else if (warp_id == WARP_SF) {
      // CTA 0: loads sfb0 -> CTA 0 full[s].
      // CTA 1: loads sfa1 + sfb1 -> CTA 1 local sf_full[s] (all kStages pipelined; relayed by CTA 1 WARP_MMA!).
      if (elect_one_lane()) {
        const uint64_t policy_evict_first = make_evict_first_policy();
        const uint64_t policy_evict_normal = make_evict_normal_policy();
        Ring<kStages> ring;
        Ring<kInfoDepth> iring;

        while (true) {
          mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
          const Info2Sm& inf = smem.info[iring.stage];
          if (inf.n_fc1 == 0u) break;
          const uint32_t v = inf.v;
          const uint32_t e = inf.e;
          const uint32_t tile = inf.tile;
          const uint32_t k_end = inf.k_end;
          const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
          iring.advance();

          const uint8_t* sfa_base = p.w13_sf + size_t(e) * w13_sf_expert_bytes +
                                    size_t(tile + num_m128) * size_t(num_fc1_k128) * kAtomBytes;
          const uint8_t* sfb_v_base = p.x_sf_perm + size_t(v) * size_t(num_fc1_k128) * kSfbTxBytes;
          for (uint32_t st = 0u; st < k_end; ++st) {
            mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
            if (cta_rank == 0u) {
              uint64_t* bar = &smem.full[ring.stage];
              mbar_arrive_expect_tx(bar, kSfbTxBytes);
              bulk_load(smem.sfb(ring.stage), sfb_v_base + size_t(st) * kSfbTxBytes, kSfbTxBytes, bar);
            } else {
              uint64_t* bar = &smem.sf_full[ring.stage];
              mbar_arrive_expect_tx(bar, kAtomBytes + kSfbTxBytes);
              bulk_load_hint(smem.sfa(ring.stage), sfa_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              bulk_load(smem.sfb(ring.stage), sfb_v_base + size_t(st) * kSfbTxBytes, kSfbTxBytes, bar);
            }
            ring.advance();
          }
        }

        uint32_t cur_v_fc2 = 0xFFFFFFFFu;
        while (true) {
          mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
          const Info2Sm& inf = smem.info[iring.stage];
          if (inf.n_fc2 == 0u) break;
          const uint32_t v = inf.v;
          const uint32_t e = inf.e;
          const uint32_t mt0 = 2u * inf.tile;
          const uint32_t my_mt = ((mt0 + 1u) < num_h_tiles) ? (mt0 + 1u) : mt0;
          const uint32_t k_end = inf.k_end;
          const uint64_t policy = (inf.w_reused != 0u) ? policy_evict_normal : policy_evict_first;
          iring.advance();

          if (v != cur_v_fc2) {
            fence_proxy_async_global();
            cur_v_fc2 = v;
          }

          const uint8_t* sfa_base = p.w2_sf + size_t(e) * w2_sf_expert_bytes +
                                    size_t(my_mt) * size_t(num_fc2_stages) * kAtomBytes;
          for (uint32_t st = 0u; st < k_end; ++st) {
            mbar_wait_parity_cta(&smem.empty[ring.stage], ring.phase ^ 1u);
            const uint8_t* sfb_src = p.act_sf + (size_t(v) * size_t(num_fc2_stages) + size_t(st)) * kSfbTxBytes;
            if (cta_rank == 0u) {
              uint64_t* bar = &smem.full[ring.stage];
              mbar_arrive_expect_tx(bar, kSfbTxBytes);
              bulk_load(smem.sfb(ring.stage), sfb_src, kSfbTxBytes, bar);
            } else {
              uint64_t* bar = &smem.sf_full[ring.stage];
              mbar_arrive_expect_tx(bar, kAtomBytes + kSfbTxBytes);
              bulk_load_hint(smem.sfa(ring.stage), sfa_base + size_t(st) * kAtomBytes, kAtomBytes, bar, policy);
              bulk_load(smem.sfb(ring.stage), sfb_src, kSfbTxBytes, bar);
            }
            ring.advance();
          }
        }
      }
    } else if (warp_id == WARP_MMA) {
      // CTA 0: single elected lane issues 2-SM UTCCP + UMMA + multicast commit (zero per-stage BSYNC!).
      // CTA 1: lightweight zero-MEMBAR relay (waits on local sf_full[s], fires 1-insn relaxed arrive on CTA 0 full[s]).
      if (cta_rank == 0u) {
        if (elect_one_lane()) {
          Ring<kStages> ring;
          Ring<kInfoDepth> iring;
          Ring<kAccStages> acc;
          uint32_t sf_slot = 0u;

          TCGen05::MxInstrDesc idesc{};
          idesc.a_format = 5u;
          idesc.b_format = 0u;
          idesc.n_dim = kBlockN >> 3;
          idesc.scale_format = 1u;
          idesc.m_dim = 256u >> 4;  // M = 256 for cta_group::2!

          auto run_mma_phase = [&](bool is_fc1) {
            while (true) {
              mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
              const Info2Sm& inf = smem.info[iring.stage];
              const uint32_t n_tok = is_fc1 ? inf.n_fc1 : inf.n_fc2;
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
          };

          run_mma_phase(true);
          run_mma_phase(false);
        }
      } else if (lane_id == 0u) {
        Ring<kStages> ring;
        Ring<kInfoDepth> iring;
        auto run_sf_relay = [&](bool is_fc1) {
          while (true) {
            mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
            const Info2Sm& inf = smem.info[iring.stage];
            const uint32_t n_tok = is_fc1 ? inf.n_fc1 : inf.n_fc2;
            if (n_tok == 0u) break;
            const uint32_t k_end = inf.k_end;
            iring.advance();
            for (uint32_t st = 0u; st < k_end; ++st) {
              mbar_wait_parity_cta(&smem.sf_full[ring.stage], ring.phase);
              mbar_arrive_cluster_relaxed(&smem.full[ring.stage], 0u);
              ring.advance();
            }
          }
        };
        run_sf_relay(true);
        run_sf_relay(false);
      }
    } else {
      // ---- 8 Epilogue Warps (2 Warpgroups x 4 Warps independently on BOTH CTA 0 and CTA 1!) ----
      // 16-token sub-quads: wg 0 owns even sub-quads {0, 2, 4, ...}; wg 1 owns odd sub-quads {1, 3, 5, ...}.
      // Perfectly balances n_tok~146 (10 sub-quads = 5/wg), halves DSMEM/regs, bumps kStages to 7/8 & kAccStages=3 (bn=128)!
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
      constexpr uint32_t kFullSubQuads = kBlockN / 16u;
      Ring<kAccStages> acc;
      Ring<kInfoDepth> iring;
      Ring<2> rx_send_ring;
      Ring<2> rx_recv_ring;

      // ---- FC1 Epilogue: software-pipelined 2-buf DSMEM exchange + hardware MXFP8 requant (1 WG barrier/sub) ----
      while (true) {
        mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
        const Info2Sm& inf = smem.info[iring.stage];
        const uint32_t v = inf.v;
        const uint32_t tile = inf.tile;
        const uint32_t row_base = inf.row_base;
        const uint32_t n_tok = inf.n_fc1;
        if (n_tok == 0u) break;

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

        mbar_wait_parity_cta(&smem.tmem_full[acc.stage], acc.phase);
        TCGen05::fence_after_thread_sync();
        const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);
        const uint32_t ch = tile * 128u + q * 32u + lane_id;
        uint8_t* const act_ptr = p.act + size_t(row_base) * size_t(I_local) + ch;
        uint8_t* const act_sf_k =
            p.act_sf + (size_t(v) * size_t(num_fc2_stages) + size_t(tile)) * (kSfbAtoms * kAtomBytes);

        bool tmem_released = false;
        auto load_and_send_sub = [&](uint32_t sub_idx, float (&keep)[8]) {
          const uint32_t nb = sub_idx * 16u;
          float d_tmp[16];
          TCGen05::ld_32x32b<16u>(taddr + nb, d_tmp);
          TCGen05::wait_ld();
          if (nb + 32u >= n_tok) {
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
          const uint32_t sb = rx_send_ring.stage;
          mbar_wait_parity_cta(&smem.epi_rx_empty[sb][wg][q], rx_send_ring.phase ^ 1u);
          if (lane_id == 0u) {
            mbar_arrive_expect_tx_cluster_relaxed(&smem.epi_rx_full[sb][wg][q], peer_cta, 8u * 32u * sizeof(float));
          }
          __syncwarp();
          uint4* const dst_h0 = reinterpret_cast<uint4*>(&smem.dsmem_buf[sb][wg][q][0][lane_id][0]);
          uint4* const dst_h1 = reinterpret_cast<uint4*>(&smem.dsmem_buf[sb][wg][q][1][lane_id][0]);
          if (cta_rank == 0u) {
            st_async_cluster_u4(
                dst_h0, peer_cta,
                make_uint4(
                    __float_as_uint(d_tmp[8]), __float_as_uint(d_tmp[9]),
                    __float_as_uint(d_tmp[10]), __float_as_uint(d_tmp[11])),
                &smem.epi_rx_full[sb][wg][q]);
            st_async_cluster_u4(
                dst_h1, peer_cta,
                make_uint4(
                    __float_as_uint(d_tmp[12]), __float_as_uint(d_tmp[13]),
                    __float_as_uint(d_tmp[14]), __float_as_uint(d_tmp[15])),
                &smem.epi_rx_full[sb][wg][q]);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) keep[i] = d_tmp[i];
          } else {
            st_async_cluster_u4(
                dst_h0, peer_cta,
                make_uint4(
                    __float_as_uint(d_tmp[0]), __float_as_uint(d_tmp[1]),
                    __float_as_uint(d_tmp[2]), __float_as_uint(d_tmp[3])),
                &smem.epi_rx_full[sb][wg][q]);
            st_async_cluster_u4(
                dst_h1, peer_cta,
                make_uint4(
                    __float_as_uint(d_tmp[4]), __float_as_uint(d_tmp[5]),
                    __float_as_uint(d_tmp[6]), __float_as_uint(d_tmp[7])),
                &smem.epi_rx_full[sb][wg][q]);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) keep[i] = d_tmp[8u + i];
          }
          rx_send_ring.advance();
        };

        float keep_cur[8];
        if (wg * 16u < n_tok) {
          load_and_send_sub(wg, keep_cur);
        }
        for (uint32_t sub = wg; sub < kFullSubQuads; sub += 2u) {
          const uint32_t n_base = sub * 16u;
          if (n_base >= n_tok) break;

          float keep_nxt[8];
          const bool has_nxt = (sub + 2u < kFullSubQuads) && ((n_base + 32u) < n_tok);
          if (has_nxt) {
            load_and_send_sub(sub + 2u, keep_nxt);
          }

          const uint32_t rb = rx_recv_ring.stage;
          mbar_wait_parity_cta(&smem.epi_rx_full[rb][wg][q], rx_recv_ring.phase);
          float peer[8];
          {
            const uint4 v0 = *reinterpret_cast<const uint4*>(&smem.dsmem_buf[rb][wg][q][0][lane_id][0]);
            const uint4 v1 = *reinterpret_cast<const uint4*>(&smem.dsmem_buf[rb][wg][q][1][lane_id][0]);
            peer[0] = __uint_as_float(v0.x);
            peer[1] = __uint_as_float(v0.y);
            peer[2] = __uint_as_float(v0.z);
            peer[3] = __uint_as_float(v0.w);
            peer[4] = __uint_as_float(v1.x);
            peer[5] = __uint_as_float(v1.y);
            peer[6] = __uint_as_float(v1.z);
            peer[7] = __uint_as_float(v1.w);
          }

          uint32_t my_sf = 0u;
          const uint32_t s2 = sub >> 1;
          if (n_base + 16u <= n_tok) {
            // Fast branchless 8-token path: evaluate all 8 activations upfront for full MUFU.TANH / FMA ILP!
            const uint32_t row_off0 = (cta_rank == 0u) ? n_base : (n_base + 8u);
            const uint32_t sf_base = (cta_rank == 0u) ? 0u : 8u;
            float y[8];
            if (cta_rank == 0u) {
#pragma unroll
              for (uint32_t i = 0u; i < 8u; ++i) {
                y[i] = eval_activation(
                    keep_cur[i], peer[i], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb);
              }
            } else {
#pragma unroll
              for (uint32_t i = 0u; i < 8u; ++i) {
                y[i] = eval_activation(
                    peer[i], keep_cur[i], p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb);
              }
            }
            const float inv448 = 1.0f / 448.0f;
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
              const uint32_t k0 = 2u * p2;
              const float amax0 = warp_reduce_max_abs_f32(y[k0]);
              const float amax1 = warp_reduce_max_abs_f32(y[k0 + 1u]);
              uint16_t sf01;
              asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;"
                  : "=h"(sf01)
                  : "f"(amax1 * inv448), "f"(amax0 * inv448));
              const uint32_t sf0 = static_cast<uint32_t>(sf01 & 0xFFu);
              const uint32_t sf1 = static_cast<uint32_t>(sf01 >> 8);
              const float inv0 = __uint_as_float((sf0 == 254u) ? 0x00400000u : ((254u - sf0) << 23));
              const float inv1 = __uint_as_float((sf1 == 254u) ? 0x00400000u : ((254u - sf1) << 23));
              if (lane_id == sf_base + k0) my_sf = sf0;
              if (lane_id == sf_base + k0 + 1u) my_sf = sf1;
              const uint16_t q01 = cvt_f32x2_to_e4m3x2(y[k0] * inv0, y[k0 + 1u] * inv1);
              act_ptr[size_t(row_off0 + k0) * size_t(I_local)] = static_cast<uint8_t>(q01 & 0xFFu);
              act_ptr[size_t(row_off0 + k0 + 1u) * size_t(I_local)] = static_cast<uint8_t>(q01 >> 8);
            }
            if ((cta_rank == 0u && lane_id < 8u) || (cta_rank == 1u && lane_id >= 8u && lane_id < 16u)) {
              smem.s_sf[s2][wg][lane_id][q] = static_cast<uint8_t>(my_sf);
            }
          } else if (cta_rank == 0u) {
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
              const uint32_t loc0 = 2u * p2;
              const uint32_t n0 = n_base + loc0;
              if (n0 < n_tok) {
                const bool has_n1 = (n0 + 1u) < n_tok;
                emit_act_quant_pair(
                    keep_cur[loc0], peer[loc0], loc0, has_n1,
                    has_n1 ? keep_cur[loc0 + 1u] : 0.0f, has_n1 ? peer[loc0 + 1u] : 0.0f, loc0 + 1u,
                    p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                    act_ptr + size_t(n0) * size_t(I_local), act_ptr + size_t(n0 + 1u) * size_t(I_local));
              }
            }
            if (lane_id < 8u) {
              smem.s_sf[s2][wg][lane_id][q] = static_cast<uint8_t>(my_sf);
            }
          } else if (n_base + 8u < n_tok) {
#pragma unroll
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
              const uint32_t k0 = 2u * p2;
              const uint32_t loc0 = 8u + k0;
              const uint32_t n0 = n_base + loc0;
              if (n0 < n_tok) {
                const bool has_n1 = (n0 + 1u) < n_tok;
                emit_act_quant_pair(
                    peer[k0], keep_cur[k0], loc0, has_n1,
                    has_n1 ? peer[k0 + 1u] : 0.0f, has_n1 ? keep_cur[k0 + 1u] : 0.0f, loc0 + 1u,
                    p.half_beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, has_lb, lane_id, my_sf,
                    act_ptr + size_t(n0) * size_t(I_local), act_ptr + size_t(n0 + 1u) * size_t(I_local));
              }
            }
            if (lane_id >= 8u && lane_id < 16u) {
              smem.s_sf[s2][wg][lane_id][q] = static_cast<uint8_t>(my_sf);
            }
          }

          // Release DSMEM buffer AFTER activation/quant so LDS.128 has 100% drained (zero MEMBAR stall!)
          fence_proxy_async_shared_cta();
          __syncwarp();
          if (lane_id == 0u) {
            mbar_arrive_cluster_relaxed(&smem.epi_rx_empty[rb][wg][q], peer_cta);
          }
          rx_recv_ring.advance();

          if (has_nxt) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) keep_cur[i] = keep_nxt[i];
          }
        }
        if (!tmem_released && lane_id == 0u) {
          if (cta_rank == 0u) {
            mbar_arrive(&smem.tmem_empty[acc.stage]);
          } else {
            mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
          }
        }

        // Single WG sync + 4-warp parallel coalesced act_sf flush for the entire FC1 tile (zero loop barriers!)
        bar_sync_wg();
        const bool my_sf_lane = (cta_rank == 0u) ? (lane_id < 8u) : (lane_id >= 8u && lane_id < 16u);
        if (my_sf_lane) {
#pragma unroll
          for (uint32_t s2 = q; s2 < (kFullSubQuads + 1u) / 2u; s2 += 4u) {
            const uint32_t sub = (s2 << 1) + wg;
            const uint32_t nb = sub * 16u;
            if (sub < kFullSubQuads && (nb + lane_id) < n_tok) {
              const uint32_t sf_atom = sub >> 3;
              const uint32_t sf_quad = s2 & 3u;
              const uint32_t half_row = wg << 4;
              *reinterpret_cast<uint32_t*>(
                  act_sf_k + size_t(sf_atom) * kAtomBytes + (half_row + lane_id) * 16u + sf_quad * 4u) =
                  *reinterpret_cast<const uint32_t*>(&smem.s_sf[s2][wg][lane_id][0]);
            }
          }
        }

        fence_proxy_async_global();
        bar_sync(kBarEpiAll, 256u);
        if (epi_warp == 0u && elect_one_lane()) {
          red_async_release_add(p.counters + v, 1u);
        }
        acc.advance();
      }

      // ---- FC2 Epilogue: 2-buf XOR-swizzled transpose + 3-buf preloaded metadata + red.v4.bf16x2 (1 WG bar/sub) ----
      const uint32_t is_odd = lane_id & 1u;
      const uint32_t ch_pair_sw = (q * 32u + (lane_id & ~1u)) ^ (is_odd << 5);
      const uint32_t wg_tid = q * 32u + lane_id;
      const uint32_t col_v8 = wg_tid & 15u;
      const uint32_t row_off = wg_tid >> 4;
      const uint32_t col_v8_sw = col_v8 ^ ((row_off & 1u) << 2);
      const uint32_t my_rank = p.ep_rank;
      const uint64_t comb_slot_off =
          p.combine_buf_off + uint64_t(slot) * uint64_t(p.max_T_local) * uint64_t(H) * 4ull;
      while (true) {
        mbar_wait_parity_cta(&smem.info_full[iring.stage], iring.phase);
        const Info2Sm& inf = smem.info[iring.stage];
        const uint32_t tile = inf.tile;
        const uint32_t row_base = inf.row_base;
        const uint32_t n_tok = inf.n_fc2;
        if (n_tok == 0u) break;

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

        const uint32_t mt0 = 2u * tile;
        const uint32_t my_mt = mt0 + cta_rank;
        const bool valid_mt = (my_mt < num_h_tiles);
        const uint64_t my_mt_byte_off = uint64_t(my_mt) * 128ull * 2ull;

        // 4-warp balanced metadata preload (4 tokens/warp -> zero warp skew at BAR.SYNC!)
        auto preload_meta = [&](uint32_t mb, uint32_t nb) {
          if (lane_id < 4u) {
            const uint32_t loc = q * 4u + lane_id;
            const uint32_t n = nb + loc;
            if (n < n_tok) {
              const uint32_t dst = p.row_dst[row_base + n];
              const uint32_t dst_rank = dst >> 24;
              const uint32_t dst_tok = dst & 0x00FFFFFFu;
              smem.s_peer_addr[mb][wg][loc] =
                  p.peer_bases[dst_rank] + comb_slot_off + uint64_t(dst_tok) * uint64_t(H) * 2ull + my_mt_byte_off;
              smem.s_row_w[mb][wg][loc] = p.row_weight[row_base + n];
              smem.s_is_rem[mb][wg][loc] = (dst_rank != my_rank) ? 1u : 0u;
            }
          }
        };

        // Preload sub0 metadata into mb=0 while waiting for TMEM!
        if (valid_mt && (wg * 16u < n_tok)) {
          preload_meta(0u, wg * 16u);
        }

        mbar_wait_parity_cta(&smem.tmem_full[acc.stage], acc.phase);
        TCGen05::fence_after_thread_sync();
        if (valid_mt && (wg * 16u < n_tok)) {
          bar_sync_wg();
        }
        const uint32_t taddr = tmem_base + acc.stage * kAccCols + ((q * 32u) << 16);

        bool tmem_released = false;
        uint32_t fbuf = 0u;
        uint32_t m_cur = 0u;
        uint32_t m_nxt = 1u;
        for (uint32_t sub = wg; sub < kFullSubQuads; sub += 2u) {
          const uint32_t n_base = sub * 16u;
          if (n_base >= n_tok) break;
          const bool has_nxt = (sub + 2u < kFullSubQuads) && ((n_base + 32u) < n_tok);
          float d0[16];
          if (valid_mt) {
            TCGen05::ld_32x32b<16u>(taddr + n_base, d0);
            if (has_nxt) {
              preload_meta(m_nxt, n_base + 32u);
            }
            TCGen05::wait_ld();
          }
          if (n_base + 32u >= n_tok) {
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
              // Fast branchless 16-row path: full FMUL + SHFL.BFLY + F2FP ILP!
              float a[16];
#pragma unroll
              for (uint32_t r = 0u; r < 16u; ++r) {
                a[r] = d0[r] * smem.s_row_w[m_cur][wg][r];
              }
#pragma unroll
              for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
                float recv[4];
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                  const uint32_t r0 = (g4 * 4u + k) * 2u;
                  const float send_v = is_odd ? a[r0] : a[r0 + 1u];
                  recv[k] = __shfl_xor_sync(0xFFFFFFFFu, send_v, 1);
                }
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                  const uint32_t r0 = (g4 * 4u + k) * 2u;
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
                  const float a0 = d0[r0] * smem.s_row_w[m_cur][wg][r0];
                  const float a1 =
                      (n_base + r0 + 1u < n_tok) ? (d0[r0 + 1u] * smem.s_row_w[m_cur][wg][r0 + 1u]) : 0.0f;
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
              red_sys_v4_bf16x2(
                  smem.s_peer_addr[m_cur][wg][row0] + uint64_t(col_v8) * 16ull, v0.x, v0.y, v0.z, v0.w,
                  smem.s_is_rem[m_cur][wg][row0] != 0u);
              red_sys_v4_bf16x2(
                  smem.s_peer_addr[m_cur][wg][row1] + uint64_t(col_v8) * 16ull, v1.x, v1.y, v1.z, v1.w,
                  smem.s_is_rem[m_cur][wg][row1] != 0u);
            } else {
#pragma unroll
              for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t row = r * 8u + row_off;
                if (n_base + row < n_tok) {
                  const uint4 v = *reinterpret_cast<const uint4*>(&smem.fc2_buf[fbuf][wg][row][col_v8_sw * 8u]);
                  red_sys_v4_bf16x2(
                      smem.s_peer_addr[m_cur][wg][row] + uint64_t(col_v8) * 16ull, v.x, v.y, v.z, v.w,
                      smem.s_is_rem[m_cur][wg][row] != 0u);
                }
              }
            }
            fbuf ^= 1u;
            m_cur = m_nxt;
            m_nxt = (m_nxt == 2u) ? 0u : (m_nxt + 1u);
          }
        }
        if (!tmem_released && lane_id == 0u) {
          if (cta_rank == 0u) {
            mbar_arrive(&smem.tmem_empty[acc.stage]);
          } else {
            mbar_arrive_cluster_relaxed(&smem.tmem_empty[acc.stage], 0u);
          }
        }
        acc.advance();
      }
    }
  }

  __syncthreads();
  cluster_sync();
  if (warp_id == WARP_SF) {
    TCGen05::fence_after_thread_sync();
    tcgen05_dealloc_2sm(tmem_base, kTmemCols);
  }

  // Global EP NVLink Barrier #2 + 128-bit Vectorized BF16 Output (+ optional residual)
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
