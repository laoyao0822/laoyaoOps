// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Variable-Length
// Bidirectional & Causal Multi-Head / Grouped-Query FlashAttention (`varlen_mha_fwd`,
// BF16 Q/K/V/Out, FP32 accumulation).
//
// Compile-time specialization:
//   -DLAOYAO_VARLEN_MHA_HEAD_DIM=64  : head_dim = 64
//   -DLAOYAO_VARLEN_MHA_HEAD_DIM=128 : head_dim = 128
//
// Architecture (4-WG Dual-Q Ping-Pong Persistent SM103 `tcgen05` BM=256, BN=128):
//   - 16 warps (512t = 4 WGs, 128 static regs -> 65,536 regs exact, 1 CTA/SM, STACK:0 LOCAL:0):
//       * WG0 (Warps  0.. 3, 208 regs via setmaxnreg): Softmax0 for Q0 [0..127]
//       * WG1 (Warps  4.. 7, 208 regs via setmaxnreg): Softmax1 for Q1 [128..255]
//       * WG2 (Warps  8..11,  40 regs via setmaxnreg): Dedicated O0/O1 Epilogue (3D TMA Store)
//       * WG3 (Warps 12..15,  56 regs via setmaxnreg): Warp 12 TMA Producer + Warp 13 MMA Issuer
//   - 512 TMEM cols with 100% DISJOINT S vs P0/P1 (`tcgen05` TS-mode — ZERO SMEM for P,
//     ZERO `mbar_pv_done` pipeline flushes on BOTH D=64 & D=128!):
//       * D=128: O0[0..127], O1[128..255], S[256..383] (shared), P0[384..447], P1[448..511]
//       * D=64 : O0[0..63],  O1[64..127],  S0[128..255], S1[256..383], P0[384..447], P1[448..511]
//   - Dedicated SMEM epilogue buffer (`<= 227 KiB` opt-in SMEM):
//       * D=128: Q[2](64K) + K[2](64K) + V[2](64K) + epi(32K) = 224 KiB (+ ~1.5 KiB meta)
//       * D=64 : Q[2](32K) + K[4](64K) + V[4](64K) + epi(16K) = 176 KiB (+ ~1.5 KiB meta)
//     4-MMA zero-wait ping-pong (`QK0(c) -> PV0(c-1) -> QK1(c) -> PV1(c-1)`) hides 100% of
//     WG0/WG1 Softmax latency with 3-way FMNMX3 max reduction, while WG2 drains O0/O1 epilogues
//     via 3D TMA Store (`SWIZZLE_128B`) on full 128-row halves completely in parallel with work
//     item i+1. Odd half-tiles (`q_valid <= 128`) skip Q1 completely; `B == 1` bypasses the tile
//     builder and PDL/atomics via causal snake-ordered static stride.
//   - 1-CTA PDL-chained GPU tile builder (`build_varlen_tiles_kernel`):
//       * Zero host `.item()`, 100% CUDA Graph safe even when `cu_seqlens` mutates across replays.
//       * Descending log2(`k_len`) bucket LPT ordering + reverse causal Q-tile ordering +
//         dynamic atomic work stealing across SMs for strong KV L2 reuse & zero tail stragglers.
//   - Direct strided 3D TMA (`[D, H, T]`, `SWIZZLE_128B`, `L2_256B`) consumes non-contiguous
//     Q/K/V views (`wqkv.view(T, 3, H, D).unbind(1)`, `[T, H, 3, D]`, `[H, T, D].transpose(0, 1)`)
//     with zero copy; V tail rows `[valid_k, 128)` are explicitly zeroed in SMEM for strict
//     cross-sequence NaN isolation.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI stream lookup,
// zero `.item()`, and 100% CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_VARLEN_MHA_HEAD_DIM
#error "LAOYAO_VARLEN_MHA_HEAD_DIM must be defined (64 or 128)"
#endif

#if LAOYAO_VARLEN_MHA_HEAD_DIM != 64 && LAOYAO_VARLEN_MHA_HEAD_DIM != 128
#error "LAOYAO_VARLEN_MHA_HEAD_DIM must be 64 or 128"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kHeadDim = static_cast<uint32_t>(LAOYAO_VARLEN_MHA_HEAD_DIM);
constexpr uint32_t kAtoms = kHeadDim / 64u;     // 1 (D=64) or 2 (D=128) SW128 atoms
constexpr uint32_t kVecD = kHeadDim / 8u;       // 8 (D=64) or 16 (D=128) uint4s per BF16 row
constexpr uint32_t kD16 = kHeadDim / 16u;       // 4 (D=64) or 8 (D=128) tcgen05 K-steps
constexpr uint32_t kD32 = kHeadDim / 32u;       // 2 (D=64) or 4 (D=128) x32 TMEM chunks
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kWorkSlots = 4u;

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kRescaleDeltaLog2 = 8.0f;

constexpr uint32_t kBM = 256u;
constexpr uint32_t kQHalf = 128u;
constexpr uint32_t kBN = 128u;
constexpr uint32_t kThreads = 512u;             // 4 WGs: WG0/WG1 Softmax, WG2 Epi, WG3 TMA+MMA
constexpr uint32_t kProdWarp = 12u;
constexpr uint32_t kMmaWarp = 13u;
constexpr uint32_t kKStages = (kHeadDim == 128u) ? 2u : 4u;
constexpr uint32_t kVStages = (kHeadDim == 128u) ? 2u : 4u;
constexpr uint32_t kStageBytes = kAtoms * kBN * 128u;  // 16 KiB (D=64) or 32 KiB (D=128)
constexpr bool kSeparateS = (kHeadDim == 64u);
constexpr uint32_t kTmemCols = 512u;
constexpr uint32_t kTmemO0 = 0u;
constexpr uint32_t kTmemO1 = kHeadDim;
constexpr uint32_t kTmemS0 = 2u * kHeadDim;
constexpr uint32_t kTmemS1 = kSeparateS ? (2u * kHeadDim + 128u) : kTmemS0;
constexpr uint32_t kTmemP0 = 384u;              // 100% disjoint from S on BOTH D=64 & D=128!
constexpr uint32_t kTmemP1 = 448u;

struct alignas(16) VarlenHeader {
  uint32_t total_q_tiles;
  uint32_t total_work;
  uint32_t next_work;
  uint32_t _pad;
};
static_assert(sizeof(VarlenHeader) == 16u, "VarlenHeader must be 16 bytes");

struct alignas(8) VarlenTileDesc {
  uint32_t seq_idx;
  uint32_t q_tile_idx;
};
static_assert(sizeof(VarlenTileDesc) == 8u, "VarlenTileDesc must be 8 bytes");

struct VarlenMhaParams {
  const int32_t* cu_seqlens_q;
  const int32_t* cu_seqlens_k;
  __nv_bfloat16* out;
  VarlenHeader* hdr;
  VarlenTileDesc* tiles;

  int64_t out_tok_stride;
  int64_t out_head_stride;

  uint32_t B;
  uint32_t T_q;
  uint32_t T_k;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t gqa;
  float sm_scale_log2;
  uint8_t is_causal;
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ uint32_t min_u32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX, 3D TMA & tcgen05 Primitives
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one_lane() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void setmaxnreg_inc_208() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
}

__device__ __forceinline__ void setmaxnreg_dec_40() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
}

__device__ __forceinline__ void setmaxnreg_dec_56() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_MB_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra WAIT_MB_%=;\n\t"
      "}"
      ::"r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    int32_t c2,
    uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_3d_atoms_128(
    uint4 (&smem_plane)[kAtoms][128][8],
    const CUtensorMap* tmap,
    uint32_t head_idx,
    uint32_t tok_base,
    uint64_t* bar) {
#pragma unroll
  for (uint32_t atom = 0u; atom < kAtoms; ++atom) {
    tma_load_3d(&smem_plane[atom][0][0], tmap,
                static_cast<int32_t>(atom * 64u),
                static_cast<int32_t>(head_idx),
                static_cast<int32_t>(tok_base),
                bar);
  }
}

__device__ __forceinline__ void tma_store_3d(
    const void* smem_src,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];"
      ::"l"(tmap), "r"(to_shared(smem_src)), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

__device__ __forceinline__ void tma_store_commit_and_wait_read() {
  asm volatile(
      "cp.async.bulk.commit_group;\n\t"
      "cp.async.bulk.wait_group.read 0;"
      ::: "memory");
}

__device__ __forceinline__ void prod_tma_load_async_128(
    uint4 (&smem_plane)[kAtoms][128][8],
    const CUtensorMap* tmap,
    uint32_t head_idx,
    uint32_t tok_base,
    uint64_t* mbar_out,
    uint32_t lane) {
  if (lane == 0u) {
    mbar_arrive_expect_tx(mbar_out, kStageBytes);
    tma_load_3d_atoms_128(smem_plane, tmap, head_idx, tok_base, mbar_out);
  }
}

// NaN-safe V load: zeros out-of-sequence tail rows [valid_rows, 128) in SMEM so
// `0.0 * NaN` can never pollute `P @ V` across packed sequence boundaries.
__device__ __forceinline__ void prod_tma_load_v_guarded_128(
    uint4 (&smem_plane)[kAtoms][128][8],
    const CUtensorMap* tmap,
    uint32_t head_idx,
    uint32_t tok_base,
    uint32_t valid_rows,
    uint64_t* mbar_out,
    uint64_t* mbar_tmp,
    uint32_t& tmp_par,
    uint32_t lane) {
  if (__builtin_expect(valid_rows >= 128u, 1)) {
    if (lane == 0u) {
      mbar_arrive_expect_tx(mbar_out, kStageBytes);
      tma_load_3d_atoms_128(smem_plane, tmap, head_idx, tok_base, mbar_out);
    }
    return;
  }
  if (lane == 0u) {
    mbar_arrive_expect_tx(mbar_tmp, kStageBytes);
    tma_load_3d_atoms_128(smem_plane, tmap, head_idx, tok_base, mbar_tmp);
    mbar_wait_parity(mbar_tmp, tmp_par);
  }
  tmp_par ^= 1u;
  __syncwarp();
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const uint32_t v = lane & (kVecD - 1u);
  const uint32_t atom = v >> 3;
  const uint32_t vin = v & 7u;
  constexpr uint32_t kRowStep = 32u / kVecD;  // 4 (D=64) or 2 (D=128)
  for (uint32_t r = valid_rows + (lane / kVecD); r < 128u; r += kRowStep) {
    smem_plane[atom][r][vin ^ (r & 7u)] = zero4;
  }
  fence_proxy_async_shared();
  __syncwarp();
  if (lane == 0u) {
    mbar_arrive_expect_tx(mbar_out, 0u);
  }
}

// ---- tcgen05 (cta_group::1) ----

__device__ __forceinline__ void tcgen05_alloc(uint32_t* smem_taddr, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(to_shared(smem_taddr)), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               ::"r"(taddr), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_commit_arrive(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
               ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
        "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
      : "r"(taddr));
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x32(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
        "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
}

__device__ __forceinline__ void tcgen05_st_32x32b_x32(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
        "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]),
        "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x64(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31,"
      " %32, %33, %34, %35, %36, %37, %38, %39,"
      " %40, %41, %42, %43, %44, %45, %46, %47,"
      " %48, %49, %50, %51, %52, %53, %54, %55,"
      " %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
      : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
        "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
        "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
        "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
        "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
        "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
      : "r"(taddr));
}

__device__ __forceinline__ void tcgen05_st_32x32b_x64(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x64.b32 [%64], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15,"
      " %16, %17, %18, %19, %20, %21, %22, %23,"
      " %24, %25, %26, %27, %28, %29, %30, %31,"
      " %32, %33, %34, %35, %36, %37, %38, %39,"
      " %40, %41, %42, %43, %44, %45, %46, %47,"
      " %48, %49, %50, %51, %52, %53, %54, %55,"
      " %56, %57, %58, %59, %60, %61, %62, %63};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
        "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]),
        "r"(r[32]), "r"(r[33]), "r"(r[34]), "r"(r[35]), "r"(r[36]), "r"(r[37]), "r"(r[38]), "r"(r[39]),
        "r"(r[40]), "r"(r[41]), "r"(r[42]), "r"(r[43]), "r"(r[44]), "r"(r[45]), "r"(r[46]), "r"(r[47]),
        "r"(r[48]), "r"(r[49]), "r"(r[50]), "r"(r[51]), "r"(r[52]), "r"(r[53]), "r"(r[54]), "r"(r[55]),
        "r"(r[56]), "r"(r[57]), "r"(r[58]), "r"(r[59]), "r"(r[60]), "r"(r[61]), "r"(r[62]), "r"(r[63]),
        "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tcgen05_mma_f16_ss(
    uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
}

__device__ __forceinline__ void tcgen05_mma_f16_ts(
    uint32_t d, uint32_t a_tmem, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
      "}"
      ::"r"(d), "r"(a_tmem), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
}

enum class Major : uint8_t { K = 0, MN = 1 };

__device__ __forceinline__ constexpr uint64_t make_mma_smem_desc(
    uint32_t matrix_addr, uint32_t lbo, uint32_t sbo, uint32_t layout_code = 2u) {
  auto enc = [](uint32_t x) -> uint64_t { return static_cast<uint64_t>((x & 0x3FFFFu) >> 4); };
  return enc(matrix_addr) | (enc(lbo) << 16) | (enc(sbo) << 32) | (uint64_t(1u) << 46) |
         (static_cast<uint64_t>(layout_code & 0x7u) << 61);
}

__device__ __forceinline__ constexpr uint32_t make_mma_inst_desc_bf16(
    uint32_t M, uint32_t N, Major a_major, Major b_major) {
  return (1u << 4) | (1u << 7) | (1u << 10) |
         ((static_cast<uint32_t>(a_major) & 1u) << 15) |
         ((static_cast<uint32_t>(b_major) & 1u) << 16) |
         (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void tcgen05_issue_qk_128x128(
    uint32_t s_tmem, uint32_t q_base, uint32_t k_base) {
  constexpr uint32_t idesc_qk = make_mma_inst_desc_bf16(128u, 128u, Major::K, Major::K);
#pragma unroll
  for (uint32_t k16 = 0u; k16 < kD16; ++k16) {
    const uint32_t atom = k16 >> 2;
    const uint32_t kin = k16 & 3u;
    const uint64_t da = make_mma_smem_desc(q_base + atom * 16384u + kin * 32u, 0u, 1024u);
    const uint64_t db = make_mma_smem_desc(k_base + atom * 16384u + kin * 32u, 0u, 1024u);
    tcgen05_mma_f16_ss(s_tmem, da, db, idesc_qk, k16 ? 1u : 0u);
  }
}

__device__ __forceinline__ void tcgen05_issue_pv_ts_128x128(
    uint32_t o_tmem, uint32_t p_tmem, uint32_t v_base, bool accum_o) {
  constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(128u, kHeadDim, Major::K, Major::MN);
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
    const uint64_t db = make_mma_smem_desc(v_base + k16 * 2048u, 16384u, 1024u);
    tcgen05_mma_f16_ts(o_tmem, p_tmem + k16 * 8u, db, idesc_pv, (accum_o || k16 != 0u) ? 1u : 0u);
  }
}

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fmax3(float a, float b, float c) {
  float d;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
  float2 d;
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mov.b64 rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  return d;
}

__device__ __forceinline__ int32_t compute_row_k_hi(
    uint32_t k_len, uint32_t q_len, uint32_t q_pos, uint8_t is_causal) {
  int64_t hi = static_cast<int64_t>(k_len);
  if (is_causal != 0u) {
    const int64_t c = static_cast<int64_t>(q_pos) + static_cast<int64_t>(k_len) -
                      static_cast<int64_t>(q_len) + 1LL;
    if (c < hi) hi = c;
  }
  return (hi > 0LL) ? static_cast<int32_t>(hi) : 0;
}

__device__ __forceinline__ int32_t warp_reduce_min_i32(int32_t v) {
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    const int32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o < v) v = o;
  }
  return v;
}

__device__ __forceinline__ bool update_running_max_delayed(
    float tile_m, float m_run, float& m_new, float& alpha) {
  const bool update = (tile_m > m_run + kRescaleDeltaLog2);
  m_new = update ? tile_m : m_run;
  const bool jump = update && (m_run > -INFINITY);
  alpha = jump ? exp2_fast(m_run - m_new) : 1.0f;
  return jump;
}

// Cold-path O rescaling (fires on < 0.5% of K-tiles under delayed rescale delta=8.0).
// Runs in WG0/WG1 after `s_buf` is dead so `o_buf[32]` reuses `s_buf` registers at zero cost!
__device__ __forceinline__ void rescale_o_tmem_x32(uint32_t o_tmem, float alpha) {
  const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
  for (uint32_t chunk = 0u; chunk < kD32; ++chunk) {
    uint32_t o_buf[32];
    tcgen05_ld_32x32b_x32(o_tmem + chunk * 32u, o_buf);
    tcgen05_wait_ld();
#pragma unroll
    for (uint32_t k = 0u; k < 32u; k += 2u) {
      const float2 r = mul_f32x2(
          make_float2(__uint_as_float(o_buf[k]), __uint_as_float(o_buf[k + 1u])), a2);
      o_buf[k] = __float_as_uint(r.x);
      o_buf[k + 1u] = __float_as_uint(r.y);
    }
    tcgen05_st_32x32b_x32(o_tmem + chunk * 32u, o_buf);
  }
}

__device__ __forceinline__ void zero_out_rows_128(
    const VarlenMhaParams& p,
    uint32_t wg_tid,
    uint32_t q_tok_start,
    uint32_t h_q,
    uint32_t q_valid) {
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  __nv_bfloat16* out_head = p.out + int64_t(h_q) * p.out_head_stride;
  const uint32_t total_vec = q_valid * kVecD;
  for (uint32_t idx = wg_tid; idx < total_vec; idx += 128u) {
    const uint32_t r = idx / kVecD;
    const uint32_t v = idx - r * kVecD;
    *reinterpret_cast<uint4*>(
        out_head + int64_t(q_tok_start + r) * p.out_tok_stride + v * 8u) = zero4;
  }
}

// Dedicated 48-reg WG2 epilogue: reads O from TMEM in 16-col chunks (`o_buf[16]` -> zero spill
// in 48 regs!), immediately signals `mbar_o_free` BEFORE GMEM stores, and uses 3D TMA Store
// (`SWIZZLE_128B`) on full 128-row halves with exact `uint4` fallback on partial tail halves.
__device__ __forceinline__ void wg2_epilogue_x16(
    uint4 (&smem_epi)[kAtoms][128][8],
    const CUtensorMap* out_tmap,
    const VarlenMhaParams& p,
    uint32_t o_tmem,
    uint32_t wg_tid,
    uint32_t lane,
    uint32_t q_tok_start,
    uint32_t h_q,
    uint32_t q_valid,
    float inv_l,
    uint64_t* mbar_o_free) {
  const bool valid_out = (wg_tid < q_valid) && (inv_l > 0.0f);
  const float2 inv_l2 = make_float2(inv_l, inv_l);
  const bool warp_active = ((wg_tid & ~31u) < q_valid);

  if (warp_active) {
    constexpr uint32_t kChunks16 = kHeadDim / 16u;
#pragma unroll 1
    for (uint32_t chunk = 0u; chunk < kChunks16; ++chunk) {
      const uint32_t atom = chunk >> 2;
      const uint32_t v_base = (chunk & 3u) * 2u;
      uint32_t o_buf[16];
      tcgen05_ld_32x32b_x16(o_tmem + chunk * 16u, o_buf);
      tcgen05_wait_ld();
      if (wg_tid < q_valid) {
        if (valid_out) {
#pragma unroll
          for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t j = k * 8u;
            const float2 f0 = mul_f32x2(
                make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2);
            const float2 f1 = mul_f32x2(
                make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2);
            const float2 f2 = mul_f32x2(
                make_float2(__uint_as_float(o_buf[j + 4u]), __uint_as_float(o_buf[j + 5u])), inv_l2);
            const float2 f3 = mul_f32x2(
                make_float2(__uint_as_float(o_buf[j + 6u]), __uint_as_float(o_buf[j + 7u])), inv_l2);
            smem_epi[atom][wg_tid][(v_base + k) ^ (wg_tid & 7u)] = make_uint4(
                pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y),
                pack_bf16x2(f2.x, f2.y), pack_bf16x2(f3.x, f3.y));
          }
        } else {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          smem_epi[atom][wg_tid][(v_base + 0u) ^ (wg_tid & 7u)] = z4;
          smem_epi[atom][wg_tid][(v_base + 1u) ^ (wg_tid & 7u)] = z4;
        }
      }
    }
  }
  tcgen05_fence_before_thread_sync();
  __syncwarp();
  if (lane == 0u) mbar_arrive(mbar_o_free);

  if (__builtin_expect(q_valid == 128u, 1)) {
    fence_proxy_async_shared();
    bar_sync(2u, 128u);
    if (wg_tid == 0u) {
#pragma unroll
      for (uint32_t atom = 0u; atom < kAtoms; ++atom) {
        tma_store_3d(&smem_epi[atom][0][0], out_tmap,
                     static_cast<int32_t>(atom * 64u),
                     static_cast<int32_t>(h_q),
                     static_cast<int32_t>(q_tok_start));
      }
      tma_store_commit_and_wait_read();
    }
    bar_sync(2u, 128u);
  } else {
    bar_sync(2u, 128u);
    __nv_bfloat16* out_head = p.out + int64_t(h_q) * p.out_head_stride;
    const uint32_t total_vec = q_valid * kVecD;
    for (uint32_t idx = wg_tid; idx < total_vec; idx += 128u) {
      const uint32_t r = idx / kVecD;
      const uint32_t v = idx - r * kVecD;
      *reinterpret_cast<uint4*>(
          out_head + int64_t(q_tok_start + r) * p.out_tok_stride + v * 8u) =
          smem_epi[v >> 3][r][(v & 7u) ^ (r & 7u)];
    }
    bar_sync(2u, 128u);
  }
}

#endif  // __CUDA_ARCH__ >= 1000

// ---------------------------------------------------------------------------
// Kernel 0: 1-CTA PDL-Chained Varlen GPU Tile Builder (Zero Host `.item()`)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256, 1) void build_varlen_tiles_kernel(VarlenMhaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ uint32_t s_bkt_cnt[16];
  __shared__ uint32_t s_bkt_off[16];

  const uint32_t tid = threadIdx.x;
  pdl_wait();

  if (tid < 16u) {
    s_bkt_cnt[tid] = 0u;
  }
  __syncthreads();

  for (uint32_t b = tid; b < p.B; b += 256u) {
    const int32_t q_bos = __ldg(p.cu_seqlens_q + b);
    const int32_t q_eos = __ldg(p.cu_seqlens_q + b + 1u);
    const uint32_t q_len = (q_eos > q_bos) ? static_cast<uint32_t>(q_eos - q_bos) : 0u;
    if (q_len > 0u) {
      const uint32_t nt = div_ceil_u32(q_len, kBM);
      const int32_t k_bos = __ldg(p.cu_seqlens_k + b);
      const int32_t k_eos = __ldg(p.cu_seqlens_k + b + 1u);
      const uint32_t k_len = (k_eos > k_bos) ? static_cast<uint32_t>(k_eos - k_bos) : 0u;
      const uint32_t bkt = (k_len > 0u) ? min_u32(15u, 31u - static_cast<uint32_t>(__clz(k_len))) : 0u;
      atomicAdd(&s_bkt_cnt[bkt], nt);
    }
  }
  __syncthreads();

  if (tid == 0u) {
    uint32_t running = 0u;
#pragma unroll
    for (int bkt = 15; bkt >= 0; --bkt) {
      s_bkt_off[bkt] = running;
      running += s_bkt_cnt[bkt];
    }
    p.hdr->total_q_tiles = running;
    p.hdr->total_work = running * p.H_q;
    p.hdr->next_work = 0u;
  }
  __syncthreads();

  for (uint32_t b = tid; b < p.B; b += 256u) {
    const int32_t q_bos = __ldg(p.cu_seqlens_q + b);
    const int32_t q_eos = __ldg(p.cu_seqlens_q + b + 1u);
    const uint32_t q_len = (q_eos > q_bos) ? static_cast<uint32_t>(q_eos - q_bos) : 0u;
    if (q_len > 0u) {
      const uint32_t nt = div_ceil_u32(q_len, kBM);
      const int32_t k_bos = __ldg(p.cu_seqlens_k + b);
      const int32_t k_eos = __ldg(p.cu_seqlens_k + b + 1u);
      const uint32_t k_len = (k_eos > k_bos) ? static_cast<uint32_t>(k_eos - k_bos) : 0u;
      const uint32_t bkt = (k_len > 0u) ? min_u32(15u, 31u - static_cast<uint32_t>(__clz(k_len))) : 0u;
      const uint32_t base = atomicAdd(&s_bkt_off[bkt], nt);
      for (uint32_t t = 0u; t < nt; ++t) {
        VarlenTileDesc d;
        d.seq_idx = b;
        d.q_tile_idx = (p.is_causal != 0u) ? (nt - 1u - t) : t;
        p.tiles[base + t] = d;
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: 4-WG Dual-Q Ping-Pong Persistent SM103 `tcgen05` (`BM=256, BN=128`)
// ---------------------------------------------------------------------------

struct alignas(16) WorkItem {
  uint32_t q_tok_start;
  uint32_t q_off;
  uint32_t q_len;
  uint32_t q_valid0;
  uint32_t q_valid1;
  uint32_t k_bos;
  uint32_t k_len;
  uint32_t h_q;
  uint32_t h_kv;
  uint32_t nk0;
  uint32_t nk1;
  uint32_t done;
};
static_assert(sizeof(WorkItem) == 48u, "WorkItem must be 48 bytes");

struct alignas(1024) VarlenMhaSmem {
  alignas(1024) uint4 q[2][kAtoms][kQHalf][8];
  alignas(1024) uint4 k[kKStages][kAtoms][kBN][8];
  alignas(1024) uint4 v[kVStages][kAtoms][kBN][8];
  alignas(1024) uint4 epi[kAtoms][kQHalf][8];
  alignas(16) float epi_inv_l[2][128];
  alignas(16) WorkItem work_q[kWorkSlots];
  alignas(8) uint64_t mbar_work_ready[kWorkSlots];
  alignas(8) uint64_t mbar_work_free[kWorkSlots];
  alignas(8) uint64_t mbar_q_ready[2];
  alignas(8) uint64_t mbar_q_free[2];
  alignas(8) uint64_t mbar_k_full[kKStages];
  alignas(8) uint64_t mbar_k_free[kKStages];
  alignas(8) uint64_t mbar_v_full[kVStages];
  alignas(8) uint64_t mbar_v_free[kVStages];
  alignas(8) uint64_t mbar_tma_tmp;
  alignas(8) uint64_t mbar_qk_done[2];
  alignas(8) uint64_t mbar_s_free[2];
  alignas(8) uint64_t mbar_p_ready[2];
  alignas(8) uint64_t mbar_pv_done[2];
  alignas(8) uint64_t mbar_epi_req[2];
  alignas(8) uint64_t mbar_o_free[2];
  uint32_t tmem_addr;
};
static_assert(sizeof(VarlenMhaSmem) <= 232448u,
              "VarlenMhaSmem exceeds SM100/SM103 227 KiB opt-in SMEM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <uint32_t H>
__device__ __forceinline__ void run_softmax_wg(
    VarlenMhaSmem& smem,
    const VarlenMhaParams& p,
    uint32_t tmem_base,
    uint32_t wg_tid,
    uint32_t wg_warp,
    uint32_t lane) {
  constexpr uint32_t kTmemO = (H == 0u) ? kTmemO0 : kTmemO1;
  constexpr uint32_t kTmemS = (H == 0u) ? kTmemS0 : kTmemS1;
  constexpr uint32_t kTmemP = (H == 0u) ? kTmemP0 : kTmemP1;
  const uint32_t lane_hi = (wg_warp * 32u) << 16;
  const uint32_t o_tmem = tmem_base + lane_hi + kTmemO;
  const uint32_t s_tmem = tmem_base + lane_hi + kTmemS;
  const uint32_t p_tmem = tmem_base + lane_hi + kTmemP;
  const float sc_log2 = p.sm_scale_log2;
  const float2 sc2 = make_float2(sc_log2, sc_log2);
  const bool pos_scale = (sc_log2 > 0.0f);

  uint32_t wi = 0u;
  uint32_t q_step = 0u;
  uint32_t g_step = 0u;

  for (;;) {
    const uint32_t slot = wi & (kWorkSlots - 1u);
    mbar_wait_parity(&smem.mbar_work_ready[slot], (wi >> 2) & 1u);
    const uint32_t done = smem.work_q[slot].done;
    const uint32_t nk = (H == 0u) ? smem.work_q[slot].nk0 : smem.work_q[slot].nk1;
    const uint32_t q_valid = (H == 0u) ? smem.work_q[slot].q_valid0 : smem.work_q[slot].q_valid1;
    const uint32_t q_off = smem.work_q[slot].q_off;
    const uint32_t q_len = smem.work_q[slot].q_len;
    const uint32_t k_len = smem.work_q[slot].k_len;
    __syncwarp();
    if (lane == 0u) mbar_arrive(&smem.mbar_work_free[slot]);
    ++wi;

    if (done != 0u) break;
    if (nk == 0u) continue;

    const uint32_t q_pos = q_off + H * kQHalf + wg_tid;
    const int32_t row_hi = (wg_tid < q_valid)
        ? compute_row_k_hi(k_len, q_len, q_pos, p.is_causal)
        : 0;
    const int32_t warp_min_hi = warp_reduce_min_i32((wg_tid < q_valid) ? row_hi : 0x7FFFFFFF);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t c = 0u; c < nk; ++c) {
      const uint32_t cur_g = g_step + c;
      const int32_t k_base = static_cast<int32_t>(c * kBN);

      mbar_wait_parity(&smem.mbar_qk_done[H], cur_g & 1u);
      tcgen05_fence_after_thread_sync();

      uint32_t s_buf[128];
      tcgen05_ld_32x32b_x64(s_tmem, s_buf);
      tcgen05_ld_32x32b_x64(s_tmem + 64u, s_buf + 64u);
      tcgen05_wait_ld();
      tcgen05_fence_before_thread_sync();
      __syncwarp();
      if (lane == 0u) mbar_arrive(&smem.mbar_s_free[H]);

      const bool unscaled = pos_scale && (k_base + 128 <= warp_min_hi);
      float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
      if (unscaled) {
#pragma unroll
        for (uint32_t j = 0u; j < 128u; j += 8u) {
          tm0 = fmax3(tm0, __uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u]));
          tm1 = fmax3(tm1, __uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u]));
          tm2 = fmax3(tm2, __uint_as_float(s_buf[j + 4u]), __uint_as_float(s_buf[j + 5u]));
          tm3 = fmax3(tm3, __uint_as_float(s_buf[j + 6u]), __uint_as_float(s_buf[j + 7u]));
        }
      } else {
        const int32_t rel_hi = row_hi - k_base;
#pragma unroll
        for (uint32_t j = 0u; j < 128u; j += 4u) {
          const float v0 = (static_cast<int32_t>(j + 0u) < rel_hi) ? (__uint_as_float(s_buf[j + 0u]) * sc_log2) : -INFINITY;
          const float v1 = (static_cast<int32_t>(j + 1u) < rel_hi) ? (__uint_as_float(s_buf[j + 1u]) * sc_log2) : -INFINITY;
          const float v2 = (static_cast<int32_t>(j + 2u) < rel_hi) ? (__uint_as_float(s_buf[j + 2u]) * sc_log2) : -INFINITY;
          const float v3 = (static_cast<int32_t>(j + 3u) < rel_hi) ? (__uint_as_float(s_buf[j + 3u]) * sc_log2) : -INFINITY;
          s_buf[j + 0u] = __float_as_uint(v0);
          s_buf[j + 1u] = __float_as_uint(v1);
          s_buf[j + 2u] = __float_as_uint(v2);
          s_buf[j + 3u] = __float_as_uint(v3);
          tm0 = fmax3(tm0, v0, v1);
          tm1 = fmax3(tm1, v2, v3);
        }
      }

      float tile_m = fmaxf(fmaxf(tm0, tm1), fmaxf(tm2, tm3));
      if (unscaled) tile_m *= sc_log2;
      if (wg_tid >= q_valid) tile_m = -INFINITY;

      float m_new, alpha;
      const bool do_rescale = update_running_max_delayed(tile_m, m_run, m_new, alpha);

      if (tile_m > -INFINITY) {
        const float2 eff_sc2 = unscaled ? sc2 : make_float2(1.0f, 1.0f);
        const float2 neg_m2 = make_float2(-m_new, -m_new);
        float2 l_acc0 = make_float2(0.0f, 0.0f);
        float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (uint32_t j = 0u; j < 128u; j += 4u) {
          const float2 d01 = fma_f32x2(
              make_float2(__uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u])), eff_sc2, neg_m2);
          const float2 d23 = fma_f32x2(
              make_float2(__uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u])), eff_sc2, neg_m2);
          const float p0 = exp2_fast(d01.x);
          const float p1 = exp2_fast(d01.y);
          const float p2 = exp2_fast(d23.x);
          const float p3 = exp2_fast(d23.y);
          l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
          l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
          s_buf[(j >> 1) + 0u] = pack_bf16x2(p0, p1);
          s_buf[(j >> 1) + 1u] = pack_bf16x2(p2, p3);
        }
        const float2 l_tot = add_f32x2(l_acc0, l_acc1);
        l_run = l_run * alpha + (l_tot.x + l_tot.y);
        m_run = m_new;
      } else {
#pragma unroll
        for (uint32_t k = 0u; k < 64u; ++k) s_buf[k] = 0u;
      }

      if (cur_g >= 1u) {
        mbar_wait_parity(&smem.mbar_pv_done[H], (cur_g - 1u) & 1u);
        tcgen05_fence_after_thread_sync();
      }
      tcgen05_st_32x32b_x64(p_tmem, s_buf);
      if (__builtin_expect(c > 0u && __any_sync(0xFFFFFFFFu, do_rescale), 0)) {
        rescale_o_tmem_x32(o_tmem, alpha);
      }
      tcgen05_wait_st();
      tcgen05_fence_before_thread_sync();
      __syncwarp();
      if (lane == 0u) mbar_arrive(&smem.mbar_p_ready[H]);
    }

    // Hand off final inv_l to WG2 and immediately start next work item!
    if (q_step >= 1u) {
      mbar_wait_parity(&smem.mbar_o_free[H], (q_step - 1u) & 1u);
    }
    const bool valid_out = (wg_tid < q_valid) && (l_run > 0.0f) && (m_run > -INFINITY);
    smem.epi_inv_l[H][wg_tid] = valid_out ? (1.0f / l_run) : 0.0f;
    __syncwarp();
    if (lane == 0u) mbar_arrive(&smem.mbar_epi_req[H]);

    ++q_step;
    g_step += nk;
  }
}
#endif

__global__ __launch_bounds__(kThreads, 1)
void varlen_mha_tcgen05_kernel(
    __grid_constant__ const CUtensorMap q_tmap,
    __grid_constant__ const CUtensorMap k_tmap,
    __grid_constant__ const CUtensorMap v_tmap,
    __grid_constant__ const CUtensorMap out_tmap,
    VarlenMhaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<VarlenMhaSmem*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t wg = tid >> 7;
  const uint32_t wg_tid = tid & 127u;
  const uint32_t warp = tid >> 5;
  const uint32_t wg_warp = warp & 3u;
  const uint32_t lane = tid & 31u;

  if (p.B > 1u) pdl_wait();

  if (tid == 0u) {
#pragma unroll
    for (uint32_t s = 0u; s < kWorkSlots; ++s) {
      mbar_init(&smem.mbar_work_ready[s], 1u);
      mbar_init(&smem.mbar_work_free[s], 13u);  // 4w WG0 + 4w WG1 + 4w WG2 + 1 MMA
    }
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
      mbar_init(&smem.mbar_q_ready[h], 1u);
      mbar_init(&smem.mbar_q_free[h], 1u);
      mbar_init(&smem.mbar_qk_done[h], 1u);
      mbar_init(&smem.mbar_s_free[h], 4u);
      mbar_init(&smem.mbar_p_ready[h], 4u);
      mbar_init(&smem.mbar_pv_done[h], 1u);
      mbar_init(&smem.mbar_epi_req[h], 4u);
      mbar_init(&smem.mbar_o_free[h], 4u);
    }
#pragma unroll
    for (uint32_t s = 0u; s < kKStages; ++s) {
      mbar_init(&smem.mbar_k_full[s], 1u);
      mbar_init(&smem.mbar_k_free[s], 1u);
    }
#pragma unroll
    for (uint32_t s = 0u; s < kVStages; ++s) {
      mbar_init(&smem.mbar_v_full[s], 1u);
      mbar_init(&smem.mbar_v_free[s], 1u);
    }
    mbar_init(&smem.mbar_tma_tmp, 1u);
    fence_barrier_init();
  }
  if (warp == kMmaWarp) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  __syncthreads();
  const uint32_t tmem_base = smem.tmem_addr;

  // =========================================================================
  // WG0 / WG1 (208 regs each): Softmax0 & Softmax1
  // =========================================================================
  if (wg == 0u) {
    setmaxnreg_inc_208();
    run_softmax_wg<0u>(smem, p, tmem_base, wg_tid, wg_warp, lane);
  } else if (wg == 1u) {
    setmaxnreg_inc_208();
    run_softmax_wg<1u>(smem, p, tmem_base, wg_tid, wg_warp, lane);
  }
  // =========================================================================
  // WG2 (40 regs): Pure Dedicated Epilogue (O0/O1 -> smem.epi -> 3D TMA Store)
  // =========================================================================
  else if (wg == 2u) {
    setmaxnreg_dec_40();
    const uint32_t lane_hi = (wg_warp * 32u) << 16;
    const uint32_t o0_tmem = tmem_base + lane_hi + kTmemO0;
    const uint32_t o1_tmem = tmem_base + lane_hi + kTmemO1;

    uint32_t wi = 0u;
    uint32_t q_step0 = 0u, q_step1 = 0u;
    uint32_t g_step0 = 0u, g_step1 = 0u;

    for (;;) {
      const uint32_t slot = wi & (kWorkSlots - 1u);
      mbar_wait_parity(&smem.mbar_work_ready[slot], (wi >> 2) & 1u);
      const uint32_t done = smem.work_q[slot].done;
      const uint32_t q_tok_start = smem.work_q[slot].q_tok_start;
      const uint32_t q_valid0 = smem.work_q[slot].q_valid0;
      const uint32_t q_valid1 = smem.work_q[slot].q_valid1;
      const uint32_t h_q = smem.work_q[slot].h_q;
      const uint32_t nk0 = smem.work_q[slot].nk0;
      const uint32_t nk1 = smem.work_q[slot].nk1;
      __syncwarp();
      if (lane == 0u) mbar_arrive(&smem.mbar_work_free[slot]);
      ++wi;

      if (done != 0u) break;

      if (nk0 == 0u) {
        if (q_valid0 > 0u) zero_out_rows_128(p, wg_tid, q_tok_start, h_q, q_valid0);
      } else {
        const uint32_t last_g0 = g_step0 + nk0 - 1u;
        mbar_wait_parity(&smem.mbar_epi_req[0], q_step0 & 1u);
        mbar_wait_parity(&smem.mbar_pv_done[0], last_g0 & 1u);
        tcgen05_fence_after_thread_sync();
        wg2_epilogue_x16(
            smem.epi, &out_tmap, p, o0_tmem, wg_tid, lane, q_tok_start, h_q, q_valid0,
            smem.epi_inv_l[0][wg_tid], &smem.mbar_o_free[0]);
        ++q_step0;
        g_step0 += nk0;
      }

      if (nk1 == 0u) {
        if (q_valid1 > 0u) zero_out_rows_128(p, wg_tid, q_tok_start + kQHalf, h_q, q_valid1);
      } else {
        const uint32_t last_g1 = g_step1 + nk1 - 1u;
        mbar_wait_parity(&smem.mbar_epi_req[1], q_step1 & 1u);
        mbar_wait_parity(&smem.mbar_pv_done[1], last_g1 & 1u);
        tcgen05_fence_after_thread_sync();
        wg2_epilogue_x16(
            smem.epi, &out_tmap, p, o1_tmem, wg_tid, lane, q_tok_start + kQHalf, h_q, q_valid1,
            smem.epi_inv_l[1][wg_tid], &smem.mbar_o_free[1]);
        ++q_step1;
        g_step1 += nk1;
      }
    }
  }
  // =========================================================================
  // WG3 (56 regs): Warp 12 TMA Producer + Warp 13 MMA Issuer + Warps 14..15 idle
  // =========================================================================
  else {
    setmaxnreg_dec_56();

    if (warp == kMmaWarp) {
      if (elect_one_lane()) {
        uint32_t wi = 0u;
        uint32_t q_step0 = 0u, q_step1 = 0u;
        uint32_t g_step0 = 0u, g_step1 = 0u;
        uint32_t kv_g = 0u;
        uint32_t last_s = 0xFFFFFFFFu;  // packed (owner << 1) | parity for shared S (D=128)

        auto issue_qk = [&](uint32_t h, uint32_t cur_g,
                            uint32_t kv_cur, bool free_k, bool free_q) {
          const uint32_t k_st = kv_cur % kKStages;
          const uint32_t k_par = (kv_cur / kKStages) & 1u;
          mbar_wait_parity(&smem.mbar_k_full[k_st], k_par);
          if constexpr (kSeparateS) {
            if (cur_g >= 1u) {
              mbar_wait_parity(&smem.mbar_s_free[h], (cur_g - 1u) & 1u);
            }
          } else {
            if (last_s != 0xFFFFFFFFu) {
              mbar_wait_parity(&smem.mbar_s_free[last_s >> 1], last_s & 1u);
            }
            last_s = (h << 1) | (cur_g & 1u);
          }
          tcgen05_fence_after_thread_sync();
          const uint32_t q_base = to_shared(&smem.q[0][0][0][0]) + h * kStageBytes;
          const uint32_t k_base = to_shared(&smem.k[0][0][0][0]) + k_st * kStageBytes;
          tcgen05_issue_qk_128x128(
              tmem_base + (h == 0u ? kTmemS0 : kTmemS1), q_base, k_base);
          tcgen05_commit_arrive(&smem.mbar_qk_done[h]);
          if (free_k) tcgen05_commit_arrive(&smem.mbar_k_free[k_st]);
          if (free_q) tcgen05_commit_arrive(&smem.mbar_q_free[h]);
        };

        auto issue_pv = [&](uint32_t h, uint32_t cur_g, uint32_t c,
                            uint32_t q_st_after, uint32_t kv_cur, bool free_v) {
          const uint32_t v_st = kv_cur % kVStages;
          const uint32_t v_par = (kv_cur / kVStages) & 1u;
          mbar_wait_parity(&smem.mbar_p_ready[h], cur_g & 1u);
          if (c == 0u && q_st_after >= 2u) {
            mbar_wait_parity(&smem.mbar_o_free[h], (q_st_after - 2u) & 1u);
          }
          mbar_wait_parity(&smem.mbar_v_full[v_st], v_par);
          tcgen05_fence_after_thread_sync();
          const uint32_t v_base = to_shared(&smem.v[0][0][0][0]) + v_st * kStageBytes;
          tcgen05_issue_pv_ts_128x128(
              tmem_base + (h == 0u ? kTmemO0 : kTmemO1),
              tmem_base + (h == 0u ? kTmemP0 : kTmemP1),
              v_base, c > 0u);
          tcgen05_commit_arrive(&smem.mbar_pv_done[h]);
          if (free_v) tcgen05_commit_arrive(&smem.mbar_v_free[v_st]);
        };

        for (;;) {
          const uint32_t slot = wi & (kWorkSlots - 1u);
          mbar_wait_parity(&smem.mbar_work_ready[slot], (wi >> 2) & 1u);
          const uint32_t done = smem.work_q[slot].done;
          const uint32_t nk0 = smem.work_q[slot].nk0;
          const uint32_t nk1 = smem.work_q[slot].nk1;
          mbar_arrive(&smem.mbar_work_free[slot]);
          ++wi;

          if (done != 0u) break;
          const uint32_t nk_max = (nk1 > nk0) ? nk1 : nk0;
          if (nk_max == 0u) continue;

          if (nk0 > 0u) {
            mbar_wait_parity(&smem.mbar_q_ready[0], q_step0 & 1u);
            ++q_step0;
          }
          if (nk1 > 0u) {
            mbar_wait_parity(&smem.mbar_q_ready[1], q_step1 & 1u);
            ++q_step1;
          }

          if (nk0 > 0u && nk1 > 0u) {
            // 4-MMA Zero-Wait Ping-Pong: QK0(0), QK1(0), then [QK0(c), PV0(c-1), QK1(c), PV1(c-1)]
            issue_qk(0u, g_step0, kv_g, false, nk0 == 1u);
            issue_qk(1u, g_step1, kv_g, true, nk1 == 1u);

            for (uint32_t c = 1u; c < nk0; ++c) {
              issue_qk(0u, g_step0 + c, kv_g + c, false, c + 1u == nk0);
              issue_pv(0u, g_step0 + c - 1u, c - 1u, q_step0, kv_g + c - 1u, false);
              issue_qk(1u, g_step1 + c, kv_g + c, true, c + 1u == nk1);
              issue_pv(1u, g_step1 + c - 1u, c - 1u, q_step1, kv_g + c - 1u, true);
            }

            issue_pv(0u, g_step0 + nk0 - 1u, nk0 - 1u, q_step0, kv_g + nk0 - 1u, false);
            issue_pv(1u, g_step1 + nk0 - 1u, nk0 - 1u, q_step1, kv_g + nk0 - 1u, true);

            for (uint32_t c = nk0; c < nk1; ++c) {
              issue_qk(1u, g_step1 + c, kv_g + c, true, c + 1u == nk1);
              issue_pv(1u, g_step1 + c, c, q_step1, kv_g + c, true);
            }
          } else if (nk0 > 0u) {
            issue_qk(0u, g_step0, kv_g, true, nk0 == 1u);
            for (uint32_t c = 1u; c < nk0; ++c) {
              issue_qk(0u, g_step0 + c, kv_g + c, true, c + 1u == nk0);
              issue_pv(0u, g_step0 + c - 1u, c - 1u, q_step0, kv_g + c - 1u, true);
            }
            issue_pv(0u, g_step0 + nk0 - 1u, nk0 - 1u, q_step0, kv_g + nk0 - 1u, true);
          } else {
            issue_qk(1u, g_step1, kv_g, true, nk1 == 1u);
            for (uint32_t c = 1u; c < nk1; ++c) {
              issue_qk(1u, g_step1 + c, kv_g + c, true, c + 1u == nk1);
              issue_pv(1u, g_step1 + c - 1u, c - 1u, q_step1, kv_g + c - 1u, true);
            }
            issue_pv(1u, g_step1 + nk1 - 1u, nk1 - 1u, q_step1, kv_g + nk1 - 1u, true);
          }

          g_step0 += nk0;
          g_step1 += nk1;
          kv_g += nk_max;
        }
      }
    } else if (warp == kProdWarp) {
      uint32_t wi = 0u;
      uint32_t q_step0 = 0u, q_step1 = 0u;
      uint32_t kv_g = 0u;
      uint32_t tmp_par = 0u;

      // Single-sequence (B == 1) static-stride fast path (zero build_tiles kernel, zero atomicAdd!)
      uint32_t b1_q_bos = 0u, b1_q_len = 0u, b1_k_bos = 0u, b1_k_len = 0u, b1_nt = 0u, b1_total_work = 0u;
      if (p.B == 1u && lane == 0u) {
        const int32_t q_bos_i = __ldg(p.cu_seqlens_q + 0);
        const int32_t q_eos_i = __ldg(p.cu_seqlens_q + 1);
        const int32_t k_bos_i = __ldg(p.cu_seqlens_k + 0);
        const int32_t k_eos_i = __ldg(p.cu_seqlens_k + 1);
        b1_q_bos = (q_bos_i > 0) ? static_cast<uint32_t>(q_bos_i) : 0u;
        b1_q_len = (q_eos_i > q_bos_i) ? static_cast<uint32_t>(q_eos_i - q_bos_i) : 0u;
        b1_k_bos = (k_bos_i > 0) ? static_cast<uint32_t>(k_bos_i) : 0u;
        b1_k_len = (k_eos_i > k_bos_i) ? static_cast<uint32_t>(k_eos_i - k_bos_i) : 0u;
        b1_nt = (b1_q_len > 0u) ? div_ceil_u32(b1_q_len, kBM) : 0u;
        b1_total_work = b1_nt * p.H_q;
      }

      for (;;) {
        const uint32_t slot = wi & (kWorkSlots - 1u);
        if (wi >= kWorkSlots) {
          if (lane == 0u) {
            mbar_wait_parity(&smem.mbar_work_free[slot], ((wi - kWorkSlots) >> 2) & 1u);
          }
          __syncwarp();
        }

        if (lane == 0u) {
          uint32_t work_id, total_work;
          if (p.B == 1u) {
            const uint32_t wave_off =
                (p.is_causal != 0u && (wi & 1u) != 0u) ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
            work_id = wi * gridDim.x + wave_off;
            total_work = b1_total_work;
          } else {
            work_id = atomicAdd(&p.hdr->next_work, 1u);
            total_work = p.hdr->total_work;
          }
          if (work_id >= total_work) {
            smem.work_q[slot].done = 1u;
          } else {
            const uint32_t tile_pos = work_id / p.H_q;
            const uint32_t h_q = work_id - tile_pos * p.H_q;
            uint32_t q_bos, q_len, k_bos, k_len, q_off;
            if (p.B == 1u) {
              q_bos = b1_q_bos;
              q_len = b1_q_len;
              k_bos = b1_k_bos;
              k_len = b1_k_len;
              const uint32_t qt = (p.is_causal != 0u) ? (b1_nt - 1u - tile_pos) : tile_pos;
              q_off = qt * kBM;
            } else {
              const VarlenTileDesc desc = p.tiles[tile_pos];
              const uint32_t b = desc.seq_idx;
              q_off = desc.q_tile_idx * kBM;
              const int32_t q_bos_i = __ldg(p.cu_seqlens_q + b);
              const int32_t q_eos_i = __ldg(p.cu_seqlens_q + b + 1u);
              const int32_t k_bos_i = __ldg(p.cu_seqlens_k + b);
              const int32_t k_eos_i = __ldg(p.cu_seqlens_k + b + 1u);
              q_bos = (q_bos_i > 0) ? static_cast<uint32_t>(q_bos_i) : 0u;
              q_len = (q_eos_i > q_bos_i) ? static_cast<uint32_t>(q_eos_i - q_bos_i) : 0u;
              k_bos = (k_bos_i > 0) ? static_cast<uint32_t>(k_bos_i) : 0u;
              k_len = (k_eos_i > k_bos_i) ? static_cast<uint32_t>(k_eos_i - k_bos_i) : 0u;
            }
            const uint32_t q_valid0 = (q_len > q_off) ? min_u32(kQHalf, q_len - q_off) : 0u;
            const uint32_t q_valid1 =
                (q_len > q_off + kQHalf) ? min_u32(kQHalf, q_len - q_off - kQHalf) : 0u;
            const uint32_t k_hi0 = (q_valid0 > 0u)
                ? static_cast<uint32_t>(compute_row_k_hi(k_len, q_len, q_off + q_valid0 - 1u, p.is_causal))
                : 0u;
            const uint32_t k_hi1 = (q_valid1 > 0u)
                ? static_cast<uint32_t>(compute_row_k_hi(
                      k_len, q_len, q_off + kQHalf + q_valid1 - 1u, p.is_causal))
                : 0u;
            WorkItem w;
            w.q_tok_start = q_bos + q_off;
            w.q_off = q_off;
            w.q_len = q_len;
            w.q_valid0 = q_valid0;
            w.q_valid1 = q_valid1;
            w.k_bos = k_bos;
            w.k_len = k_len;
            w.h_q = h_q;
            w.h_kv = h_q / p.gqa;
            w.nk0 = div_ceil_u32(k_hi0, kBN);
            w.nk1 = div_ceil_u32(k_hi1, kBN);
            w.done = 0u;
            smem.work_q[slot] = w;
          }
          mbar_arrive(&smem.mbar_work_ready[slot]);
        }
        __syncwarp();
        const uint32_t done = smem.work_q[slot].done;
        const uint32_t q_tok_start = smem.work_q[slot].q_tok_start;
        const uint32_t k_bos = smem.work_q[slot].k_bos;
        const uint32_t k_len = smem.work_q[slot].k_len;
        const uint32_t h_q = smem.work_q[slot].h_q;
        const uint32_t h_kv = smem.work_q[slot].h_kv;
        const uint32_t nk0 = smem.work_q[slot].nk0;
        const uint32_t nk1 = smem.work_q[slot].nk1;
        ++wi;

        if (done != 0u) break;
        const uint32_t nk_max = (nk1 > nk0) ? nk1 : nk0;
        if (nk_max == 0u) continue;

        if (nk0 > 0u) {
          if (q_step0 >= 1u) {
            if (lane == 0u) mbar_wait_parity(&smem.mbar_q_free[0], (q_step0 - 1u) & 1u);
            __syncwarp();
          }
          prod_tma_load_async_128(
              smem.q[0], &q_tmap, h_q, q_tok_start, &smem.mbar_q_ready[0], lane);
          ++q_step0;
        }
        if (nk1 > 0u) {
          if (q_step1 >= 1u) {
            if (lane == 0u) mbar_wait_parity(&smem.mbar_q_free[1], (q_step1 - 1u) & 1u);
            __syncwarp();
          }
          prod_tma_load_async_128(
              smem.q[1], &q_tmap, h_q, q_tok_start + kQHalf, &smem.mbar_q_ready[1], lane);
          ++q_step1;
        }

        for (uint32_t c = 0u; c < nk_max; ++c) {
          const uint32_t k_off = c * kBN;
          const uint32_t valid_k = min_u32(kBN, k_len - k_off);
          const uint32_t k_st = kv_g % kKStages;
          const uint32_t v_st = kv_g % kVStages;

          if (kv_g >= kKStages) {
            if (lane == 0u) {
              mbar_wait_parity(&smem.mbar_k_free[k_st], ((kv_g - kKStages) / kKStages) & 1u);
            }
            __syncwarp();
          }
          prod_tma_load_async_128(
              smem.k[k_st], &k_tmap, h_kv, k_bos + k_off, &smem.mbar_k_full[k_st], lane);

          if (kv_g >= kVStages) {
            if (lane == 0u) {
              mbar_wait_parity(&smem.mbar_v_free[v_st], ((kv_g - kVStages) / kVStages) & 1u);
            }
            __syncwarp();
          }
          prod_tma_load_v_guarded_128(
              smem.v[v_st], &v_tmap, h_kv, k_bos + k_off, valid_k,
              &smem.mbar_v_full[v_st], &smem.mbar_tma_tmp, tmp_par, lane);
          ++kv_g;
        }
      }
    }
  }

  __syncthreads();
  if (warp == kMmaWarp) tcgen05_dealloc(tmem_base, kTmemCols);
#else
  (void)q_tmap;
  (void)k_tmap;
  (void)v_tmap;
  (void)out_tmap;
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Caching, 3D TMA Descriptor Builder, Launch Dispatch & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

template <auto KernelFn>
inline void ensure_smem_configured(int dev_id, size_t smem_bytes) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  const bool cacheable = (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  if (cacheable && configured[dev_id].load(std::memory_order_acquire) != 0u) return;
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  if (cacheable) configured[dev_id].store(1u, std::memory_order_release);
}

inline uint32_t get_sm_count(int dev_id) {
  static std::atomic<uint32_t> cached[kMaxCachedDevices]{};
  const bool cacheable = (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  if (cacheable) {
    const uint32_t v = cached[dev_id].load(std::memory_order_acquire);
    if (v != 0u) return v;
  }
  int n = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev_id));
  const uint32_t v = static_cast<uint32_t>(n > 0 ? n : 1);
  if (cacheable) cached[dev_id].store(v, std::memory_order_release);
  return v;
}

inline void make_tmap_3d_cached(
    CUtensorMap& tmap,
    const void* base,
    int64_t T,
    int64_t H,
    int64_t head_stride_elems,
    int64_t tok_stride_elems) {
  struct CacheEntry {
    const void* base = nullptr;
    int64_t T = 0;
    int64_t H = 0;
    int64_t head_stride = 0;
    int64_t tok_stride = 0;
    CUtensorMap tmap{};
  };
  constexpr uint32_t kCap = 16u;
  static thread_local CacheEntry cache[kCap]{};
  static thread_local uint32_t next_slot = 0u;
  for (uint32_t i = 0u; i < kCap; ++i) {
    const auto& e = cache[i];
    if (e.base == base && e.T == T && e.H == H && e.head_stride == head_stride_elems &&
        e.tok_stride == tok_stride_elems) {
      tmap = e.tmap;
      return;
    }
  }

  const int64_t gs_head = (H > 1 ? head_stride_elems : int64_t(kHeadDim)) * 2LL;
  const int64_t gs_tok = (T > 1 ? tok_stride_elems : (H * int64_t(kHeadDim))) * 2LL;
  TVM_FFI_ICHECK(gs_head > 0 && (gs_head & 15LL) == 0);
  TVM_FFI_ICHECK(gs_tok > 0 && (gs_tok & 15LL) == 0);

  const cuuint64_t gdim[3] = {
      static_cast<cuuint64_t>(kHeadDim),
      static_cast<cuuint64_t>(H),
      static_cast<cuuint64_t>(T),
  };
  const cuuint64_t gstride[2] = {
      static_cast<cuuint64_t>(gs_head),
      static_cast<cuuint64_t>(gs_tok),
  };
  const cuuint32_t bdim[3] = {64u, 1u, 128u};
  const cuuint32_t estride[3] = {1u, 1u, 1u};
  tmap = CUtensorMap{};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3u,
      const_cast<void*>(base),
      gdim,
      gstride,
      bdim,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS);

  auto& dst = cache[next_slot & (kCap - 1u)];
  ++next_slot;
  dst.base = base;
  dst.T = T;
  dst.H = H;
  dst.head_stride = head_stride_elems;
  dst.tok_stride = tok_stride_elems;
  dst.tmap = tmap;
}

inline bool has_dtype(const tvm::ffi::TensorView& t, uint8_t code, uint8_t bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

inline cudaLaunchConfig_t make_pdl_cfg(
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream, cudaLaunchAttribute& pdl_attr) {
  pdl_attr = cudaLaunchAttribute{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
  return cfg;
}

void RunVarlenMhaFwd(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView cu_seqlens_q,
    tvm::ffi::TensorView cu_seqlens_k,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    int32_t is_causal) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK(has_dtype(q, kDLBfloat, 16) && has_dtype(k, kDLBfloat, 16) &&
                 has_dtype(v, kDLBfloat, 16) && has_dtype(out, kDLBfloat, 16));
  TVM_FFI_ICHECK(has_dtype(cu_seqlens_q, kDLInt, 32) && has_dtype(cu_seqlens_k, kDLInt, 32));
  TVM_FFI_ICHECK(has_dtype(workspace_u8, kDLUInt, 8));
  TVM_FFI_ICHECK(std::isfinite(sm_scale));

  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k.ndim(), 3);
  TVM_FFI_ICHECK_EQ(v.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  const int64_t T_q64 = q.size(0);
  const int64_t H_q64 = q.size(1);
  const int64_t T_k64 = k.size(0);
  const int64_t H_kv64 = k.size(1);
  TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(k.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(v.size(0), T_k64);
  TVM_FFI_ICHECK_EQ(v.size(1), H_kv64);
  TVM_FFI_ICHECK_EQ(v.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(out.size(0), T_q64);
  TVM_FFI_ICHECK_EQ(out.size(1), H_q64);
  TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(q.stride(2), 1);
  TVM_FFI_ICHECK_EQ(k.stride(2), 1);
  TVM_FFI_ICHECK_EQ(v.stride(2), 1);
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);
  TVM_FFI_ICHECK_GE(H_q64, 1);
  TVM_FFI_ICHECK_GE(H_kv64, 1);
  TVM_FFI_ICHECK_EQ(H_q64 % H_kv64, 0);

  TVM_FFI_ICHECK(cu_seqlens_q.ndim() == 1 && cu_seqlens_q.IsContiguous());
  TVM_FFI_ICHECK(cu_seqlens_k.ndim() == 1 && cu_seqlens_k.IsContiguous());
  TVM_FFI_ICHECK_GE(cu_seqlens_q.size(0), 1);
  TVM_FFI_ICHECK_EQ(cu_seqlens_k.size(0), cu_seqlens_q.size(0));
  const int64_t B64 = cu_seqlens_q.size(0) - 1;

  if (B64 == 0 || T_q64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK_GT(T_k64, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v.data_ptr()) & 15ull, 0ull);

  const uint64_t max_tiles64 =
      (static_cast<uint64_t>(T_q64) + (uint64_t(kBM) - 1ull) * static_cast<uint64_t>(B64)) /
      uint64_t(kBM);
  const uint64_t hdr_off = 0ull;
  const uint64_t tiles_off = align_up_256(sizeof(VarlenHeader));
  const uint64_t ws_need = align_up_256(tiles_off + max_tiles64 * sizeof(VarlenTileDesc)) + 256ull;

  TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), ws_need);
  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
  const uintptr_t base = (raw_addr + 255ull) & ~uintptr_t(255ull);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  CUtensorMap q_tmap{}, k_tmap{}, v_tmap{}, out_tmap{};
  make_tmap_3d_cached(q_tmap, q.data_ptr(), T_q64, H_q64, q.stride(1), q.stride(0));
  make_tmap_3d_cached(k_tmap, k.data_ptr(), T_k64, H_kv64, k.stride(1), k.stride(0));
  make_tmap_3d_cached(v_tmap, v.data_ptr(), T_k64, H_kv64, v.stride(1), v.stride(0));
  make_tmap_3d_cached(out_tmap, out.data_ptr(), T_q64, H_q64, out.stride(1), out.stride(0));

  VarlenMhaParams params{};
  params.cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr());
  params.cu_seqlens_k = static_cast<const int32_t*>(cu_seqlens_k.data_ptr());
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  params.hdr = reinterpret_cast<VarlenHeader*>(base + hdr_off);
  params.tiles = reinterpret_cast<VarlenTileDesc*>(base + tiles_off);
  params.out_tok_stride = out.stride(0);
  params.out_head_stride = out.stride(1);
  params.B = static_cast<uint32_t>(B64);
  params.T_q = static_cast<uint32_t>(T_q64);
  params.T_k = static_cast<uint32_t>(T_k64);
  params.H_q = static_cast<uint32_t>(H_q64);
  params.H_kv = static_cast<uint32_t>(H_kv64);
  params.gqa = static_cast<uint32_t>(H_q64 / H_kv64);
  params.sm_scale_log2 = static_cast<float>(sm_scale * static_cast<double>(kLog2E));
  params.is_causal = (is_causal != 0) ? 1u : 0u;

  const uint64_t max_work64 = max_tiles64 * static_cast<uint64_t>(H_q64);
  const uint32_t sm_count = get_sm_count(dev_id);
  const uint32_t grid_x = static_cast<uint32_t>(
      max_work64 < static_cast<uint64_t>(sm_count) ? max_work64 : static_cast<uint64_t>(sm_count));
  constexpr size_t kSmemBytes = sizeof(VarlenMhaSmem);
  ensure_smem_configured<varlen_mha_tcgen05_kernel>(dev_id, kSmemBytes);

  if (B64 > 1) {
    cudaLaunchAttribute pdl_attr{};
    auto bcfg = make_pdl_cfg(dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, stream, pdl_attr);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&bcfg, build_varlen_tiles_kernel, params));
    auto cfg = make_pdl_cfg(dim3(grid_x, 1u, 1u), dim3(kThreads, 1u, 1u), kSmemBytes, stream, pdl_attr);
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaLaunchKernelEx(&cfg, varlen_mha_tcgen05_kernel, q_tmap, k_tmap, v_tmap, out_tmap, params));
  } else {
    varlen_mha_tcgen05_kernel<<<dim3(grid_x, 1u, 1u), dim3(kThreads, 1u, 1u), kSmemBytes, stream>>>(
        q_tmap, k_tmap, v_tmap, out_tmap, params);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunVarlenMhaFwd);
