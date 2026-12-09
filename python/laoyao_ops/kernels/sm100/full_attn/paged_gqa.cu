// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Standard Paged GQA &
// Sliding-Window Attention (`paged_gqa_fwd`, BF16 Q/K/V/Out, FP32 accumulation & natural-log LSE).
//
// Compile-time specialization:
//   -DLAOYAO_PAGED_GQA_HEAD_DIM=64  : head_dim = 64  (256 TMEM cols, 96 KiB SMEM -> 2 CTAs/SM)
//   -DLAOYAO_PAGED_GQA_HEAD_DIM=128 : head_dim = 128 (512 TMEM cols, 192 KiB SMEM -> 1 CTA/SM)
//
// Architecture (Native SM103 `tcgen05.mma.cta_group::1.kind::f16` + 4D TMA SW128):
//   - Folds `(q_idx, g)` across `M_eff = q_len * gqa` into `BM = 128` Tensor Core M-tiles,
//     so every KV page is read from HBM ONLY ONCE per `(b, h_kv, split)` and shared across all
//     `Q * GQA` queries (e.g., K3.1p-DSpark `Q=7, GQA=6 -> M_eff=42` fits in ONE tile, and
//     inactive WG0 warps skip all TMEM/SFU work!).
//   - 6-warp (192-thread) 3-way asynchronous warp specialization:
//       * Warp 4 (TMA Producer): 5-stage 4D TMA `SWIZZLE_128B` ring buffer (zero `LDGSTS`,
//         zero `MEMBAR.ALL.CTA` on full tiles!) for `page_size % 8 == 0` (`16, 64, ...`), with
//         NaN-safe invalid/tail zeroing ONLY on partial boundary chunks, plus general `cp.async`
//         SW128 path for arbitrary non-multiple-of-8 `page_size >= 1`.
//       * Warp 5 (MMA Issuer, 1 elected lane): native SM103 `tcgen05.mma.cta_group::1.kind::f16`
//         overlapping `QK(c)` into `S[c & 1]` with `PV(c - 1)` from `P[(c - 1) & 1]` into `O`.
//       * WG0 (Warps 0..3, 128t): Q load, double-buffered `S[0..1]`/`P[0..1]` delayed-rescale
//         online softmax (`ex2.approx.ftz.f32`, in-place registers -> 0 spills!), and SW128
//         coalesced 128-bit epilogue.
//   - Window-aware Split-KV + PDL-chained Stage-2 warp-shuffle LSE reduction:
//     computes exact active `[cta_k_lo, cta_k_hi)` FIRST (aligned down to `tma_rows` inside the
//     same physical page!) so `sliding_window=2048` on `seq_len=65536` only touches ~2048 tokens.
//   - Varlen Prefill / Chunked Prefill / Mixed Decode+Prefill via 1-CTA PDL GPU tile builder
//     (`build_varlen_tiles_kernel`) with exact packed tile count and zero host `.item()`.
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

#ifndef LAOYAO_PAGED_GQA_HEAD_DIM
#error "LAOYAO_PAGED_GQA_HEAD_DIM must be defined (64 or 128)"
#endif

#if LAOYAO_PAGED_GQA_HEAD_DIM != 64 && LAOYAO_PAGED_GQA_HEAD_DIM != 128
#error "LAOYAO_PAGED_GQA_HEAD_DIM must be 64 or 128"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kHeadDim = static_cast<uint32_t>(LAOYAO_PAGED_GQA_HEAD_DIM);
constexpr uint32_t kAtoms = kHeadDim / 64u;       // 1 (D=64) or 2 (D=128) SW128 atoms
constexpr uint32_t kVecD = kHeadDim / 8u;         // 8 (D=64) or 16 (D=128) uint4s per row
constexpr uint32_t kD16 = kHeadDim / 16u;         // 4 (D=64) or 8 (D=128) tcgen05 K-steps
constexpr uint32_t kVecF4 = kHeadDim / 4u;        // 16 (D=64) or 32 (D=128) float4s per row
constexpr uint32_t kBM = 128u;
constexpr uint32_t kBN = 64u;
constexpr uint32_t kKvStages = 5u;
constexpr uint32_t kStageBytes = kAtoms * kBN * 128u;  // 8,192 B (D=64) or 16,384 B (D=128)
constexpr uint32_t kNumThreads = 192u;                 // 6 warps: WG0 (4w) + Prod (w4) + MMA (w5)
constexpr uint32_t kProdWarp = 4u;
constexpr uint32_t kMmaWarp = 5u;
constexpr uint32_t kMinBlocksPerSm = (kHeadDim == 64u) ? 2u : 1u;
constexpr uint32_t kMaxSplits = 64u;
constexpr uint32_t kMaxCachedDevices = 64u;

// TMEM column layout (128 lanes x kTmemCols cols):
//   D=64  : O[0..63], S0[64..127], S1[128..191], P0[192..223], P1[224..255] -> 256 cols (2 CTAs/SM!)
//   D=128 : O[0..127], S0[128..191], S1[192..255], P0[256..287], P1[288..319] -> 512 cols (1 CTA/SM!)
constexpr uint32_t kTmemCols = (kHeadDim == 64u) ? 256u : 512u;
constexpr uint32_t kTmemO = 0u;
constexpr uint32_t kTmemS0 = kHeadDim;
constexpr uint32_t kTmemS1 = kHeadDim + 64u;
constexpr uint32_t kTmemP0 = kHeadDim + 128u;
constexpr uint32_t kTmemP1 = kHeadDim + 160u;

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kRescaleDeltaLog2 = 8.0f;

struct alignas(16) VarlenHeader {
  uint32_t total_tiles;
  uint32_t active_tokens;
  uint32_t pad0;
  uint32_t pad1;
};

struct alignas(16) VarlenTileMeta {
  uint32_t req_idx;
  uint32_t q_tok_base;
  uint32_t q_len;
  uint32_t m_start;
};

struct PagedGqaParams {
  const __nv_bfloat16* q;
  const __nv_bfloat16* k_cache;
  const __nv_bfloat16* v_cache;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* cu_seqlens_q;
  __nv_bfloat16* out;
  float* out_lse;
  float* partial_o;
  float* partial_lse;
  VarlenHeader* varlen_hdr;
  VarlenTileMeta* varlen_tiles;

  int64_t q_req_stride;
  int64_t q_tok_stride;
  int64_t q_head_stride;
  int64_t k_block_stride;
  int64_t k_tok_stride;
  int64_t k_head_stride;
  int64_t v_block_stride;
  int64_t v_tok_stride;
  int64_t v_head_stride;
  int64_t bt_req_stride;
  int64_t out_req_stride;
  int64_t out_tok_stride;
  int64_t out_head_stride;
  int64_t lse_req_stride;
  int64_t lse_tok_stride;
  int64_t lse_head_stride;

  uint32_t B;
  uint32_t T;
  uint32_t Q;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t gqa;
  uint32_t max_blocks;
  uint32_t page_size;
  int32_t page_size_shift;  // >= 0 if power-of-2, else -1
  uint32_t page_size_mask;
  uint32_t tma_rows;        // 64/32/16/8 when 4D TMA active, 0 for general cp.async path
  int32_t sliding_window;   // <= 0 for full attention, > 0 for window size W
  uint32_t num_splits;
  uint32_t num_m_tiles;     // uniform mode tiles per (b, h_kv)
  uint32_t max_varlen_tiles;
  float sm_scale_log2;
  uint8_t causal;
  uint8_t is_varlen;
  uint8_t is_4d;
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
// SM100 / SM103 Inline PTX, 4D TMA & tcgen05 Primitives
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

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_MB_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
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

__device__ __forceinline__ void cp_async_cg_16_zfill(
    void* smem_dst, const void* gmem_src, bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
               ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <uint32_t kN>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kN) : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_dst,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    int32_t c2,
    int32_t c3,
    uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];"
      ::"r"(to_shared(smem_dst)), "l"(tmap),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar))
      : "memory");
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

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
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

__device__ __forceinline__ int32_t resolve_page_tok(
    const PagedGqaParams& p,
    const int32_t* bt_row,
    uint32_t k_pos,
    uint32_t cta_k_hi,
    uint32_t& tok_off) {
  if (k_pos >= cta_k_hi) {
    tok_off = 0u;
    return -1;
  }
  uint32_t lb;
  if (p.page_size_shift >= 0) {
    lb = k_pos >> p.page_size_shift;
    tok_off = k_pos & p.page_size_mask;
  } else {
    lb = k_pos / p.page_size;
    tok_off = k_pos - lb * p.page_size;
  }
  if (lb >= p.max_blocks) {
    tok_off = 0u;
    return -1;
  }
  return __ldg(bt_row + lb);
}

__device__ __forceinline__ void compute_row_k_bounds(
    int32_t kv_len,
    int32_t q_len,
    int32_t qi,
    int32_t sliding_window,
    uint8_t causal,
    int32_t& out_lo,
    int32_t& out_hi) {
  const int64_t q_pos = int64_t(kv_len) - int64_t(q_len) + int64_t(qi);
  int64_t lo = 0;
  if (sliding_window > 0) {
    const int64_t cand = q_pos - int64_t(sliding_window) + 1;
    lo = cand > 0 ? cand : 0;
  }
  int64_t hi;
  if (causal != 0u) {
    const int64_t cand = q_pos + 1;
    hi = cand < int64_t(kv_len) ? cand : int64_t(kv_len);
  } else if (sliding_window > 0) {
    const int64_t cand = q_pos + int64_t(sliding_window);
    hi = cand < int64_t(kv_len) ? cand : int64_t(kv_len);
  } else {
    hi = int64_t(kv_len);
  }
  if (hi < lo) hi = lo;
  out_lo = static_cast<int32_t>(lo);
  out_hi = static_cast<int32_t>(hi);
}

__device__ __forceinline__ void apply_interval_mask_64(
    uint32_t& m0, uint32_t& m1, int32_t rel_lo, int32_t rel_hi) {
  if (rel_hi <= 0 || rel_lo >= 64 || rel_lo >= rel_hi) {
    m0 = 0u;
    m1 = 0u;
    return;
  }
  if (rel_lo > 0) {
    if (rel_lo >= 32) {
      m0 = 0u;
      m1 &= (~0u) << static_cast<uint32_t>(rel_lo - 32);
    } else {
      m0 &= (~0u) << static_cast<uint32_t>(rel_lo);
    }
  }
  if (rel_hi < 64) {
    if (rel_hi <= 32) {
      m0 &= (rel_hi == 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(rel_hi)) - 1u);
      m1 = 0u;
    } else {
      m1 &= (1u << static_cast<uint32_t>(rel_hi - 32)) - 1u;
    }
  }
}

__device__ __forceinline__ __nv_bfloat16* get_out_row_ptr(
    const PagedGqaParams& p, uint32_t b, uint32_t q_tok_base, uint32_t qi, uint32_t h_q) {
  if (p.is_4d != 0u) {
    return p.out + int64_t(b) * p.out_req_stride + int64_t(qi) * p.out_tok_stride +
           int64_t(h_q) * p.out_head_stride;
  }
  return p.out + int64_t(q_tok_base + qi) * p.out_tok_stride + int64_t(h_q) * p.out_head_stride;
}

__device__ __forceinline__ float* get_lse_ptr(
    const PagedGqaParams& p, uint32_t b, uint32_t q_tok_base, uint32_t qi, uint32_t h_q) {
  if (p.is_4d != 0u) {
    return p.out_lse + int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
           int64_t(h_q) * p.lse_head_stride;
  }
  return p.out_lse + int64_t(q_tok_base + qi) * p.lse_tok_stride + int64_t(h_q) * p.lse_head_stride;
}

#endif  // __CUDA_ARCH__ >= 1000

// ---------------------------------------------------------------------------
// Kernel 0: Varlen GPU Tile Builder (1 CTA, 256 threads, zero host .item())
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256, 1) void build_varlen_tiles_kernel(PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ uint32_t s_warp_sums[8];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  if (p.B == 1u) {
    const int32_t bos_i = __ldg(p.cu_seqlens_q + 0);
    const int32_t eos_i = __ldg(p.cu_seqlens_q + 1);
    const uint32_t bos = (bos_i > 0) ? static_cast<uint32_t>(bos_i) : 0u;
    const uint32_t eos = (eos_i > bos_i) ? static_cast<uint32_t>(eos_i) : bos;
    const uint32_t q_len = eos - bos;
    const uint32_t nt = (q_len > 0u) ? div_ceil_u32(q_len * p.gqa, kBM) : 0u;
    for (uint32_t t = tid; t < nt; t += 256u) {
      VarlenTileMeta m;
      m.req_idx = 0u;
      m.q_tok_base = bos;
      m.q_len = q_len;
      m.m_start = t * kBM;
      p.varlen_tiles[t] = m;
    }
    if (tid == 0u) {
      p.varlen_hdr->total_tiles = nt;
      p.varlen_hdr->active_tokens = eos;
      p.varlen_hdr->pad0 = 0u;
      p.varlen_hdr->pad1 = 0u;
    }
    pdl_launch_dependents();
    return;
  }

  uint32_t running_tiles = 0u;
  for (uint32_t b_base = 0u; b_base < p.B; b_base += 256u) {
    const uint32_t b = b_base + tid;
    uint32_t bos = 0u;
    uint32_t q_len = 0u;
    uint32_t nt = 0u;
    if (b < p.B) {
      const int32_t bos_i = __ldg(p.cu_seqlens_q + b);
      const int32_t eos_i = __ldg(p.cu_seqlens_q + b + 1u);
      bos = (bos_i > 0) ? static_cast<uint32_t>(bos_i) : 0u;
      q_len = (eos_i > bos_i) ? static_cast<uint32_t>(eos_i - bos_i) : 0u;
      nt = (q_len > 0u) ? div_ceil_u32(q_len * p.gqa, kBM) : 0u;
    }

    uint32_t val = nt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
      if (lane >= off) val += up;
    }
    if (lane == 31u) {
      s_warp_sums[warp] = val;
    }
    __syncthreads();

    if (warp == 0u) {
      uint32_t ws = (lane < 8u) ? s_warp_sums[lane] : 0u;
#pragma unroll
      for (uint32_t off = 1u; off < 8u; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
        if (lane >= off) ws += up;
      }
      if (lane < 8u) s_warp_sums[lane] = ws;
    }
    __syncthreads();

    const uint32_t warp_excl = (warp > 0u) ? s_warp_sums[warp - 1u] : 0u;
    const uint32_t global_excl = running_tiles + warp_excl + (val - nt);
    if (b < p.B && nt > 0u) {
      for (uint32_t t = 0u; t < nt; ++t) {
        VarlenTileMeta m;
        m.req_idx = b;
        m.q_tok_base = bos;
        m.q_len = q_len;
        m.m_start = t * kBM;
        p.varlen_tiles[global_excl + t] = m;
      }
    }
    running_tiles += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0u) {
    const int32_t tot_tok_i = __ldg(p.cu_seqlens_q + p.B);
    p.varlen_hdr->total_tiles = running_tiles;
    p.varlen_hdr->active_tokens = (tot_tok_i > 0) ? static_cast<uint32_t>(tot_tok_i) : 0u;
    p.varlen_hdr->pad0 = 0u;
    p.varlen_hdr->pad1 = 0u;
  }
  pdl_launch_dependents();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: SM103 `tcgen05` + 4D TMA SW128 Warp-Specialized Paged GQA Stage 1
// ---------------------------------------------------------------------------

struct alignas(1024) PagedGqaTcgen05Smem {
  alignas(1024) uint4 q[kAtoms][kBM][8];            // 16 KiB (D=64) / 32 KiB (D=128); reused for BF16 epilogue
  alignas(1024) uint4 k[kKvStages][kAtoms][kBN][8]; // 40 KiB (D=64) / 80 KiB (D=128); reused for FP32 epilogue
  alignas(1024) uint4 v[kKvStages][kAtoms][kBN][8]; // 40 KiB (D=64) / 80 KiB (D=128)
  alignas(16) uint32_t valid_mask[kKvStages][2];    // 40 B
  alignas(8) uint64_t mbar_q_ready;                 //  8 B
  alignas(8) uint64_t mbar_kv_full[kKvStages];      // 40 B
  alignas(8) uint64_t mbar_kv_free[kKvStages];      // 40 B
  alignas(8) uint64_t mbar_tma_tmp;                 //  8 B (used only on partial/invalid boundary chunk)
  alignas(8) uint64_t mbar_qk_done[2];              // 16 B
  alignas(8) uint64_t mbar_s_free[2];               // 16 B
  alignas(8) uint64_t mbar_p_ready[2];              // 16 B
  alignas(8) uint64_t mbar_pv_done[2];              // 16 B
  uint32_t tmem_addr;                               //  4 B
};
static_assert(sizeof(PagedGqaTcgen05Smem) <= (kHeadDim == 64u ? 113u : 227u) * 1024u,
              "PagedGqaTcgen05Smem exceeds per-CTA SMEM budget");

__device__ __forceinline__ void paged_gqa_empty_exit(
    const PagedGqaParams& p,
    uint32_t tid,
    uint32_t b,
    uint32_t q_tok_base,
    uint32_t h_kv,
    uint32_t m_start,
    uint32_t m_valid,
    uint32_t split_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (p.num_splits == 1u) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t total_vec = m_valid * kVecD;
    for (uint32_t idx = tid; idx < total_vec; idx += kNumThreads) {
      const uint32_t r = idx / kVecD;
      const uint32_t v = idx - r * kVecD;
      const uint32_t mg = m_start + r;
      const uint32_t qi = mg / p.gqa;
      const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
      *reinterpret_cast<uint4*>(get_out_row_ptr(p, b, q_tok_base, qi, h_q) + v * 8u) = zero4;
    }
    if (p.out_lse != nullptr && tid < m_valid) {
      const uint32_t mg = m_start + tid;
      const uint32_t qi = mg / p.gqa;
      const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
      *get_lse_ptr(p, b, q_tok_base, qi, h_q) = -INFINITY;
    }
  } else {
    if (tid < m_valid) {
      const uint32_t mg = m_start + tid;
      const uint32_t qi = mg / p.gqa;
      const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
      const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
      p.partial_lse[row_id * int64_t(p.num_splits) + int64_t(split_id)] = -INFINITY;
    }
  }
#else
  (void)p; (void)tid; (void)b; (void)q_tok_base; (void)h_kv; (void)m_start; (void)m_valid; (void)split_id;
#endif
}

template <bool kVarlen>
__global__ __launch_bounds__(kNumThreads, kMinBlocksPerSm)
void paged_gqa_tcgen05_kernel(
    __grid_constant__ const CUtensorMap k_tmap,
    __grid_constant__ const CUtensorMap v_tmap,
    PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<PagedGqaTcgen05Smem*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t split_id = blockIdx.z;

  pdl_wait();

  // Interleave h_kv fastest across blockIdx.x so co-located KV heads of the same page hit
  // DRAM row buffers & L2 256B promotions together, and in varlen mode reverse tile order
  // so longest causal tiles launch first (eliminating causal tail-wave imbalance).
  const uint32_t flat_x = blockIdx.x;
  const uint32_t tile_pos = flat_x / p.H_kv;
  const uint32_t h_kv = flat_x - tile_pos * p.H_kv;

  uint32_t b, q_tok_base, q_len, m_start;
  if constexpr (kVarlen) {
    const uint32_t tot_tiles = p.varlen_hdr->total_tiles;
    if (tile_pos >= tot_tiles) {
      pdl_launch_dependents();
      return;
    }
    const uint32_t tile_idx = (p.causal != 0u) ? (tot_tiles - 1u - tile_pos) : tile_pos;
    const VarlenTileMeta meta = p.varlen_tiles[tile_idx];
    b = meta.req_idx;
    q_tok_base = meta.q_tok_base;
    q_len = meta.q_len;
    m_start = meta.m_start;
  } else {
    b = tile_pos / p.num_m_tiles;
    const uint32_t m_tile = tile_pos - b * p.num_m_tiles;
    q_tok_base = b * p.Q;
    q_len = p.Q;
    m_start = m_tile * kBM;
  }

  const uint32_t m_total = q_len * p.gqa;
  if (m_start >= m_total) {
    pdl_launch_dependents();
    return;
  }
  const uint32_t m_valid = min_u32(kBM, m_total - m_start);

  const int32_t seq_len_raw = __ldg(p.seq_lens + b);
  const int32_t kv_len = (seq_len_raw > 0) ? seq_len_raw : 0;

  if (kv_len <= 0) {
    paged_gqa_empty_exit(p, tid, b, q_tok_base, h_kv, m_start, m_valid, split_id);
    pdl_launch_dependents();
    return;
  }

  // Exact active KV window [cta_k_lo, cta_k_hi) across this CTA's query span
  const uint32_t q_first = m_start / p.gqa;
  const uint32_t q_last = (m_start + m_valid - 1u) / p.gqa;
  int32_t dummy_hi, dummy_lo, cta_k_lo_i, cta_k_hi_i;
  compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(q_first),
                       p.sliding_window, p.causal, cta_k_lo_i, dummy_hi);
  compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(q_last),
                       p.sliding_window, p.causal, dummy_lo, cta_k_hi_i);
  const int64_t max_kv_cap = int64_t(p.max_blocks) * int64_t(p.page_size);
  if (int64_t(cta_k_hi_i) > max_kv_cap) {
    cta_k_hi_i = static_cast<int32_t>(max_kv_cap);
  }

  if (cta_k_lo_i >= cta_k_hi_i) {
    paged_gqa_empty_exit(p, tid, b, q_tok_base, h_kv, m_start, m_valid, split_id);
    pdl_launch_dependents();
    return;
  }

  // Align tile start down to `tma_rows` (which divides `page_size`, so stays strictly inside
  // the exact same first active physical page and NEVER touches out-of-window blocks!).
  const uint32_t cta_k_lo =
      (p.tma_rows > 0u) ? (static_cast<uint32_t>(cta_k_lo_i) & ~(p.tma_rows - 1u))
                        : static_cast<uint32_t>(cta_k_lo_i);
  const uint32_t cta_k_hi = static_cast<uint32_t>(cta_k_hi_i);
  const uint32_t total_k_tiles = div_ceil_u32(cta_k_hi - cta_k_lo, kBN);
  const uint32_t tiles_per_split = div_ceil_u32(total_k_tiles, p.num_splits);
  const uint32_t split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);

  if (split_tile_start >= split_tile_end) {
    paged_gqa_empty_exit(p, tid, b, q_tok_base, h_kv, m_start, m_valid, split_id);
    pdl_launch_dependents();
    return;
  }

  // Allocate TMEM and initialize mbarriers
  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    mbar_init(&smem.mbar_q_ready, 128u);
#pragma unroll
    for (uint32_t s = 0u; s < kKvStages; ++s) {
      mbar_init(&smem.mbar_kv_full[s], (p.tma_rows > 0u) ? 1u : 32u);
      mbar_init(&smem.mbar_kv_free[s], 1u);
    }
    mbar_init(&smem.mbar_tma_tmp, 1u);
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
      mbar_init(&smem.mbar_qk_done[s], 1u);
      mbar_init(&smem.mbar_s_free[s], 128u);
      mbar_init(&smem.mbar_p_ready[s], 128u);
      mbar_init(&smem.mbar_pv_done[s], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t num_k_tiles = split_tile_end - split_tile_start;
  const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;

  // =========================================================================
  // ROLE 1: Warp 5 (1 elected lane) — Double-Buffered tcgen05 QK + PV Issuer
  //   Schedule: QK(0) -> [QK(1), PV(0)] -> [QK(2), PV(1)] -> ... -> PV(last)
  // =========================================================================
  if (warp == kMmaWarp) {
    if (elect_one_lane()) {
      constexpr uint32_t idesc_qk = make_mma_inst_desc_bf16(kBM, kBN, Major::K, Major::K);
      constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(kBM, kHeadDim, Major::K, Major::MN);
      const uint32_t q_base = to_shared(&smem.q[0][0][0]);
      const uint32_t k0_base = to_shared(&smem.k[0][0][0][0]);
      const uint32_t v0_base = to_shared(&smem.v[0][0][0][0]);

      auto issue_qk = [&](uint32_t kv_st, uint32_t sp) {
        const uint32_t s_tmem = tmem_base + (sp == 0u ? kTmemS0 : kTmemS1);
        const uint32_t kb = k0_base + kv_st * kStageBytes;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < kD16; ++k16) {
          const uint32_t atom = k16 >> 2;
          const uint32_t kin = k16 & 3u;
          const uint64_t da = make_mma_smem_desc(q_base + atom * 16384u + kin * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(kb + atom * 8192u + kin * 32u, 0u, 1024u);
          tcgen05_mma_f16_ss(s_tmem, da, db, idesc_qk, k16 ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_qk_done[sp]);
      };

      auto issue_pv = [&](uint32_t kv_st, uint32_t sp, bool accum_o) {
        const uint32_t p_tmem = tmem_base + (sp == 0u ? kTmemP0 : kTmemP1);
        const uint32_t vb = v0_base + kv_st * kStageBytes;
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(vb + k16 * 2048u, 8192u, 1024u);
          tcgen05_mma_f16_ts(
              tmem_base + kTmemO, p_tmem + k16 * 8u, db, idesc_pv,
              (accum_o || k16 != 0u) ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done[sp]);
        tcgen05_commit_arrive(&smem.mbar_kv_free[kv_st]);
      };

      mbar_wait_parity(&smem.mbar_q_ready, 0u);
      mbar_wait_parity(&smem.mbar_kv_full[0], 0u);
      tcgen05_fence_after_thread_sync();
      issue_qk(0u, 0u);

      uint32_t prev_kv_st = 0u;
      uint32_t cur_kv_st = 1u;
      uint32_t cur_kv_par = 0u;

      for (uint32_t c = 1u; c < num_k_tiles; ++c) {
        const uint32_t cur_sp = c & 1u;
        const uint32_t prev_sp = (c - 1u) & 1u;

        mbar_wait_parity(&smem.mbar_kv_full[cur_kv_st], cur_kv_par);
        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_s_free[cur_sp], ((c - 2u) >> 1) & 1u);
        }
        tcgen05_fence_after_thread_sync();
        issue_qk(cur_kv_st, cur_sp);

        mbar_wait_parity(&smem.mbar_p_ready[prev_sp], ((c - 1u) >> 1) & 1u);
        tcgen05_fence_after_thread_sync();
        issue_pv(prev_kv_st, prev_sp, c > 1u);

        prev_kv_st = cur_kv_st;
        if (++cur_kv_st == kKvStages) {
          cur_kv_st = 0u;
          cur_kv_par ^= 1u;
        }
      }

      const uint32_t last = num_k_tiles - 1u;
      const uint32_t last_sp = last & 1u;
      mbar_wait_parity(&smem.mbar_p_ready[last_sp], (last >> 1) & 1u);
      tcgen05_fence_after_thread_sync();
      issue_pv(prev_kv_st, last_sp, last > 0u);
    }
  }
  // =========================================================================
  // ROLE 2: Warp 4 (32t) — 5-Stage 4D TMA SW128 Producer (+ cp.async fallback)
  // =========================================================================
  else if (warp == kProdWarp) {
    if (p.tma_rows > 0u) {
      const uint32_t tma_r = p.tma_rows;
      const uint32_t n_sub = kBN / tma_r;
      const uint32_t sub_kv_bytes = 2u * kAtoms * 128u * tma_r;
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

      uint32_t st = 0u;
      uint32_t free_par = 0u;
      uint32_t tmp_par = 0u;

      for (uint32_t c = 0u; c < num_k_tiles; ++c) {
        if (c >= kKvStages) {
          if (lane == 0u) {
            mbar_wait_parity(&smem.mbar_kv_free[st], free_par);
          }
          __syncwarp();
        }

        const uint32_t k_base = cta_k_lo + (split_tile_start + c) * kBN;
        uint32_t dummy_t;
        const uint32_t m0 = __ballot_sync(
            0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + lane, cta_k_hi, dummy_t) >= 0);
        const uint32_t m1 = __ballot_sync(
            0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + 32u + lane, cta_k_hi, dummy_t) >= 0);

        if ((m0 & m1) == 0xFFFFFFFFu) {
          // FAST PATH (97%+ of chunks): 100% full valid chunk -> pure async 4D TMA directly to
          // mbar_kv_full[st]! Zero waits, zero fences, up to 5 tiles continuously in flight!
          if (lane == 0u) {
            smem.valid_mask[st][0] = 0xFFFFFFFFu;
            smem.valid_mask[st][1] = 0xFFFFFFFFu;
            mbar_arrive_expect_tx(&smem.mbar_kv_full[st], n_sub * sub_kv_bytes);
            for (uint32_t s = 0u; s < n_sub; ++s) {
              uint32_t toff;
              const int32_t pb = resolve_page_tok(p, bt_row, k_base + s * tma_r, cta_k_hi, toff);
              const uint32_t row_off = s * tma_r;
#pragma unroll
              for (uint32_t atom = 0u; atom < kAtoms; ++atom) {
                tma_load_4d(
                    &smem.k[st][atom][row_off][0], &k_tmap,
                    static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
                    static_cast<int32_t>(toff), pb, &smem.mbar_kv_full[st]);
                tma_load_4d(
                    &smem.v[st][atom][row_off][0], &v_tmap,
                    static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
                    static_cast<int32_t>(toff), pb, &smem.mbar_kv_full[st]);
              }
            }
          }
          __syncwarp();
        } else {
          // BOUNDARY / PARTIAL / INVALID CHUNK (at most 1 per split):
          // Load valid sub-tiles via mbar_tma_tmp, then zero invalid K/V rows (NaN-safe!).
          uint32_t tx_bytes = 0u;
          if (lane == 0u) {
            smem.valid_mask[st][0] = m0;
            smem.valid_mask[st][1] = m1;
            int32_t pbs[8];
            uint32_t toffs[8];
            for (uint32_t s = 0u; s < n_sub; ++s) {
              const uint32_t kp = k_base + s * tma_r;
              uint32_t toff = 0u;
              const int32_t pb = resolve_page_tok(p, bt_row, kp, cta_k_hi, toff);
              pbs[s] = pb;
              toffs[s] = toff;
              if (pb >= 0) tx_bytes += sub_kv_bytes;
            }
            if (tx_bytes > 0u) {
              mbar_arrive_expect_tx(&smem.mbar_tma_tmp, tx_bytes);
              for (uint32_t s = 0u; s < n_sub; ++s) {
                if (pbs[s] >= 0) {
                  const uint32_t row_off = s * tma_r;
#pragma unroll
                  for (uint32_t atom = 0u; atom < kAtoms; ++atom) {
                    tma_load_4d(
                        &smem.k[st][atom][row_off][0], &k_tmap,
                        static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
                        static_cast<int32_t>(toffs[s]), pbs[s], &smem.mbar_tma_tmp);
                    tma_load_4d(
                        &smem.v[st][atom][row_off][0], &v_tmap,
                        static_cast<int32_t>(atom * 64u), static_cast<int32_t>(h_kv),
                        static_cast<int32_t>(toffs[s]), pbs[s], &smem.mbar_tma_tmp);
                  }
                }
              }
            }
          }
          tx_bytes = __shfl_sync(0xFFFFFFFFu, tx_bytes, 0);
          if (tx_bytes > 0u) {
            if (lane == 0u) mbar_wait_parity(&smem.mbar_tma_tmp, tmp_par);
            tmp_par ^= 1u;
            __syncwarp();
          }
          // Zero invalid K/V rows cooperatively across the 32 lanes
          const uint32_t z_v = lane & (kVecD - 1u);
          const uint32_t z_atom = z_v >> 3;
          const uint32_t z_vin = z_v & 7u;
          const uint32_t z_r_step = 32u / kVecD;  // 4 (D=64) or 2 (D=128)
          for (uint32_t r = lane / kVecD; r < kBN; r += z_r_step) {
            const uint32_t mw = (r < 32u) ? m0 : m1;
            if (((mw >> (r & 31u)) & 1u) == 0u) {
              const uint32_t swz = z_vin ^ (r & 7u);
              smem.k[st][z_atom][r][swz] = zero4;
              smem.v[st][z_atom][r][swz] = zero4;
            }
          }
          fence_proxy_async_shared();
          __syncwarp();
          if (lane == 0u) {
            mbar_arrive_expect_tx(&smem.mbar_kv_full[st], 0u);
          }
        }

        if (++st == kKvStages) {
          st = 0u;
          if (c >= kKvStages) free_par ^= 1u;
        }
      }
    } else {
      // General cp.async SW128 path for arbitrary non-multiple-of-8 `page_size >= 1`
      const __nv_bfloat16* k_head_base = p.k_cache + int64_t(h_kv) * p.k_head_stride;
      const __nv_bfloat16* v_head_base = p.v_cache + int64_t(h_kv) * p.v_head_stride;
      const uint32_t kv_v = lane & (kVecD - 1u);
      const uint32_t kv_atom = kv_v >> 3;
      const uint32_t kv_vin = kv_v & 7u;
      const uint32_t kv_r0 = lane / kVecD;
      constexpr uint32_t kRowsPerIter = 32u / kVecD;  // 4 (D=64) or 2 (D=128)
      constexpr uint32_t kIters = kBN / kRowsPerIter;

      uint32_t st = 0u;
      uint32_t free_par = 0u;
      for (uint32_t c = 0u; c < num_k_tiles; ++c) {
        if (c >= kKvStages) {
          if (lane == 0u) mbar_wait_parity(&smem.mbar_kv_free[st], free_par);
          __syncwarp();
        }
        const uint32_t k_base = cta_k_lo + (split_tile_start + c) * kBN;
        uint32_t dummy_t;
        const uint32_t m0 = __ballot_sync(
            0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + lane, cta_k_hi, dummy_t) >= 0);
        const uint32_t m1 = __ballot_sync(
            0xFFFFFFFFu, resolve_page_tok(p, bt_row, k_base + 32u + lane, cta_k_hi, dummy_t) >= 0);
        if (lane == 0u) {
          smem.valid_mask[st][0] = m0;
          smem.valid_mask[st][1] = m1;
        }
#pragma unroll
        for (uint32_t it = 0u; it < kIters; ++it) {
          const uint32_t r = kv_r0 + it * kRowsPerIter;
          uint32_t toff;
          const int32_t pb = resolve_page_tok(p, bt_row, k_base + r, cta_k_hi, toff);
          const bool valid = (pb >= 0);
          const uint32_t swz = kv_vin ^ (r & 7u);
          const void* kptr =
              valid ? static_cast<const void*>(
                          k_head_base + int64_t(pb) * p.k_block_stride +
                          int64_t(toff) * p.k_tok_stride + kv_v * 8u)
                    : static_cast<const void*>(p.q);
          const void* vptr =
              valid ? static_cast<const void*>(
                          v_head_base + int64_t(pb) * p.v_block_stride +
                          int64_t(toff) * p.v_tok_stride + kv_v * 8u)
                    : static_cast<const void*>(p.q);
          cp_async_cg_16_zfill(&smem.k[st][kv_atom][r][swz], kptr, valid);
          cp_async_cg_16_zfill(&smem.v[st][kv_atom][r][swz], vptr, valid);
        }
        cp_async_commit();
        cp_async_wait_group<0u>();
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_full[st]);

        if (++st == kKvStages) {
          st = 0u;
          if (c >= kKvStages) free_par ^= 1u;
        }
      }
    }
  }
  // =========================================================================
  // ROLE 3: WG0 (Warps 0..3, 128t) — Q Loader + Delayed-Rescale Softmax + Epilogue
  // =========================================================================
  else {
    {
      constexpr uint32_t kQRowsPerIter = 128u / kVecD;  // 16 (D=64) or 8 (D=128)
      constexpr uint32_t kQIters = kBM / kQRowsPerIter;
      const uint32_t qv = tid & (kVecD - 1u);
      const uint32_t q_atom = qv >> 3;
      const uint32_t q_vin = qv & 7u;
      const uint32_t qr0 = tid / kVecD;
#pragma unroll
      for (uint32_t it = 0u; it < kQIters; ++it) {
        const uint32_t r = qr0 + it * kQRowsPerIter;
        const bool valid = (r < m_valid);
        const void* gptr = p.q;
        if (valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.gqa;
          const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
          const __nv_bfloat16* q_row =
              (p.is_4d != 0u)
                  ? (p.q + int64_t(b) * p.q_req_stride + int64_t(qi) * p.q_tok_stride +
                     int64_t(h_q) * p.q_head_stride)
                  : (p.q + int64_t(q_tok_base + qi) * p.q_tok_stride +
                     int64_t(h_q) * p.q_head_stride);
          gptr = q_row + qv * 8u;
        }
        cp_async_cg_16_zfill(&smem.q[q_atom][r][q_vin ^ (r & 7u)], gptr, valid);
      }
      cp_async_commit();
      cp_async_wait_group<0u>();
      fence_proxy_async_shared();
      mbar_arrive(&smem.mbar_q_ready);
    }

    const uint32_t lane_hi = (warp * 32u) << 16;
    const bool warp_active = ((warp * 32u) < m_valid);
    int32_t row_lo = 0, row_hi = 0;
    if (tid < m_valid) {
      const uint32_t qi = (m_start + tid) / p.gqa;
      compute_row_k_bounds(kv_len, static_cast<int32_t>(q_len), static_cast<int32_t>(qi),
                           p.sliding_window, p.causal, row_lo, row_hi);
    }

    const float sc_log2 = p.sm_scale_log2;
    const float2 sc2 = make_float2(sc_log2, sc_log2);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    uint32_t kv_st = 0u;
    for (uint32_t c = 0u; c < num_k_tiles; ++c) {
      const uint32_t sp = c & 1u;
      const uint32_t sp_par = (c >> 1) & 1u;
      const int32_t k_base = static_cast<int32_t>(cta_k_lo + (split_tile_start + c) * kBN);

      mbar_wait_parity(&smem.mbar_qk_done[sp], sp_par);
      tcgen05_fence_after_thread_sync();

      if (warp_active) {
        const uint32_t vm0 = smem.valid_mask[kv_st][0];
        const uint32_t vm1 = smem.valid_mask[kv_st][1];
        const uint32_t s_tmem = tmem_base + lane_hi + (sp == 0u ? kTmemS0 : kTmemS1);
        const uint32_t p_tmem = tmem_base + lane_hi + (sp == 0u ? kTmemP0 : kTmemP1);

        uint32_t s_buf[64];
        tcgen05_ld_32x32b_x64(s_tmem, s_buf);
        tcgen05_wait_ld();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&smem.mbar_s_free[sp]);

        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if (k_base >= row_lo && k_base + 64 <= row_hi && (vm0 & vm1) == 0xFFFFFFFFu) {
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 f01 = mul_f32x2(
                make_float2(__uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u])), sc2);
            const float2 f23 = mul_f32x2(
                make_float2(__uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u])), sc2);
            s_buf[j + 0u] = __float_as_uint(f01.x);
            s_buf[j + 1u] = __float_as_uint(f01.y);
            s_buf[j + 2u] = __float_as_uint(f23.x);
            s_buf[j + 3u] = __float_as_uint(f23.y);
            tm0 = fmaxf(tm0, f01.x);
            tm1 = fmaxf(tm1, f01.y);
            tm2 = fmaxf(tm2, f23.x);
            tm3 = fmaxf(tm3, f23.y);
          }
        } else {
          uint32_t cm0 = vm0, cm1 = vm1;
          apply_interval_mask_64(cm0, cm1, row_lo - k_base, row_hi - k_base);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const uint32_t mw = (j < 32u) ? cm0 : cm1;
            const uint32_t sh = j & 31u;
            const float v0 = ((mw >> (sh + 0u)) & 1u) ? (__uint_as_float(s_buf[j + 0u]) * sc_log2) : -INFINITY;
            const float v1 = ((mw >> (sh + 1u)) & 1u) ? (__uint_as_float(s_buf[j + 1u]) * sc_log2) : -INFINITY;
            const float v2 = ((mw >> (sh + 2u)) & 1u) ? (__uint_as_float(s_buf[j + 2u]) * sc_log2) : -INFINITY;
            const float v3 = ((mw >> (sh + 3u)) & 1u) ? (__uint_as_float(s_buf[j + 3u]) * sc_log2) : -INFINITY;
            s_buf[j + 0u] = __float_as_uint(v0);
            s_buf[j + 1u] = __float_as_uint(v1);
            s_buf[j + 2u] = __float_as_uint(v2);
            s_buf[j + 3u] = __float_as_uint(v3);
            tm0 = fmaxf(tm0, v0);
            tm1 = fmaxf(tm1, v1);
            tm2 = fmaxf(tm2, v2);
            tm3 = fmaxf(tm3, v3);
          }
        }
        const float tile_m = fmaxf(fmaxf(tm0, tm1), fmaxf(tm2, tm3));

        const bool has_v = (tile_m > -INFINITY);
        bool do_rescale = false;
        float m_new = m_run;
        float alpha = 1.0f;
        if (has_v) {
          if (m_run == -INFINITY) {
            m_new = tile_m;
          } else if (tile_m > m_run + kRescaleDeltaLog2) {
            m_new = tile_m;
            alpha = exp2_fast(m_run - m_new);
            do_rescale = true;
          }
        }

        if (has_v) {
          const float2 neg_m2 = make_float2(-m_new, -m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 d01 = add_f32x2(
                make_float2(__uint_as_float(s_buf[j + 0u]), __uint_as_float(s_buf[j + 1u])), neg_m2);
            const float2 d23 = add_f32x2(
                make_float2(__uint_as_float(s_buf[j + 2u]), __uint_as_float(s_buf[j + 3u])), neg_m2);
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
          for (uint32_t k = 0u; k < 32u; ++k) s_buf[k] = 0u;
        }

        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_pv_done[sp], ((c - 2u) >> 1) & 1u);
          tcgen05_fence_after_thread_sync();
        }
        tcgen05_st_32x32b_x32(p_tmem, s_buf);

        if (c > 0u && __any_sync(0xFFFFFFFFu, do_rescale)) {
          mbar_wait_parity(&smem.mbar_pv_done[(c - 1u) & 1u], ((c - 1u) >> 1) & 1u);
          tcgen05_fence_after_thread_sync();
          const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
            uint32_t o_buf[64];
            tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
            tcgen05_wait_ld();
#pragma unroll
            for (uint32_t k = 0u; k < 64u; k += 2u) {
              const float2 r = mul_f32x2(
                  make_float2(__uint_as_float(o_buf[k]), __uint_as_float(o_buf[k + 1u])), a2);
              o_buf[k] = __float_as_uint(r.x);
              o_buf[k + 1u] = __float_as_uint(r.y);
            }
            tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          }
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&smem.mbar_p_ready[sp]);
      } else {
        mbar_arrive(&smem.mbar_s_free[sp]);
        mbar_arrive(&smem.mbar_p_ready[sp]);
      }

      if (++kv_st == kKvStages) kv_st = 0u;
    }

    const uint32_t last = num_k_tiles - 1u;
    mbar_wait_parity(&smem.mbar_pv_done[last & 1u], (last >> 1) & 1u);
    tcgen05_fence_after_thread_sync();

    const bool valid_out = (tid < m_valid) && (l_run > 0.0f) && (m_run > -INFINITY);
    const float inv_l = valid_out ? (1.0f / l_run) : 0.0f;
    const float lse_e = valid_out ? ((m_run + log2f(l_run)) * kLn2) : -INFINITY;
    const float2 inv_l2 = make_float2(inv_l, inv_l);

    if (p.num_splits == 1u) {
      if (warp_active) {
#pragma unroll
        for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
          uint32_t o_buf[64];
          tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t j = v * 8u;
            const float2 f0 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f1 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f2 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 4u]), __uint_as_float(o_buf[j + 5u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f3 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 6u]), __uint_as_float(o_buf[j + 7u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            smem.q[sub][tid][v ^ (tid & 7u)] = make_uint4(
                pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y),
                pack_bf16x2(f2.x, f2.y), pack_bf16x2(f3.x, f3.y));
          }
        }
      }
      bar_sync(2u, 128u);

      const uint32_t total_vec = m_valid * kVecD;
      for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
        const uint32_t r = idx / kVecD;
        const uint32_t v = idx - r * kVecD;
        const uint32_t atom = v >> 3;
        const uint32_t vin = v & 7u;
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.gqa;
        const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
        *reinterpret_cast<uint4*>(get_out_row_ptr(p, b, q_tok_base, qi, h_q) + v * 8u) =
            smem.q[atom][r][vin ^ (r & 7u)];
      }
      if (p.out_lse != nullptr && tid < m_valid) {
        const uint32_t mg = m_start + tid;
        const uint32_t qi = mg / p.gqa;
        const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
        *get_lse_ptr(p, b, q_tok_base, qi, h_q) = lse_e;
      }
    } else {
      uint4* stage_f4 = &smem.k[0][0][0][0];
      if (warp_active) {
#pragma unroll
        for (uint32_t sub = 0u; sub < kAtoms; ++sub) {
          uint32_t o_buf[64];
          tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t v = 0u; v < 16u; ++v) {
            const uint32_t j = v * 4u;
            const float2 f0 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const float2 f1 = valid_out
                                  ? mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2)
                                  : make_float2(0.0f, 0.0f);
            const uint32_t fv = sub * 16u + v;
            stage_f4[tid * kVecF4 + (fv ^ (tid & 7u))] = make_uint4(
                __float_as_uint(f0.x), __float_as_uint(f0.y),
                __float_as_uint(f1.x), __float_as_uint(f1.y));
          }
        }
      }
      bar_sync(2u, 128u);

      const uint32_t total_f4 = m_valid * kVecF4;
      for (uint32_t idx = tid; idx < total_f4; idx += 128u) {
        const uint32_t r = idx / kVecF4;
        const uint32_t fv = idx - r * kVecF4;
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.gqa;
        const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
        const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
        float* po = p.partial_o +
                    (row_id * int64_t(p.num_splits) + int64_t(split_id)) * int64_t(kHeadDim) +
                    fv * 4u;
        *reinterpret_cast<uint4*>(po) = stage_f4[r * kVecF4 + (fv ^ (r & 7u))];
      }
      if (tid < m_valid) {
        const uint32_t mg = m_start + tid;
        const uint32_t qi = mg / p.gqa;
        const uint32_t h_q = h_kv * p.gqa + (mg - qi * p.gqa);
        const int64_t row_id = int64_t(q_tok_base + qi) * int64_t(p.H_q) + int64_t(h_q);
        p.partial_lse[row_id * int64_t(p.num_splits) + int64_t(split_id)] = lse_e;
      }
    }
  }

  __syncthreads();
  if (warp == 0u) tcgen05_dealloc(tmem_base, kTmemCols);
  pdl_launch_dependents();
#else
  (void)k_tmap;
  (void)v_tmap;
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: PDL Stage-2 Split-KV LSE Combine (4 warps/CTA, 1 warp/row, zero SMEM)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(128, 4) void paged_gqa_split_reduce_kernel(PagedGqaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const int64_t row_id = int64_t(blockIdx.x) * 4LL + int64_t(warp);

  pdl_wait();

  const uint32_t active_T = (p.is_varlen != 0u) ? p.varlen_hdr->active_tokens : p.T;
  const int64_t total_rows = int64_t(active_T) * int64_t(p.H_q);
  if (row_id >= total_rows) {
    return;
  }

  const uint32_t t_idx = static_cast<uint32_t>(row_id / int64_t(p.H_q));
  const uint32_t h_q = static_cast<uint32_t>(row_id - int64_t(t_idx) * int64_t(p.H_q));

  __nv_bfloat16* out_row;
  float* lse_dst = nullptr;
  if (p.is_4d != 0u) {
    const uint32_t b = t_idx / p.Q;
    const uint32_t qi = t_idx - b * p.Q;
    out_row = p.out + int64_t(b) * p.out_req_stride + int64_t(qi) * p.out_tok_stride +
              int64_t(h_q) * p.out_head_stride;
    if (p.out_lse != nullptr) {
      lse_dst = p.out_lse + int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
                int64_t(h_q) * p.lse_head_stride;
    }
  } else {
    out_row = p.out + int64_t(t_idx) * p.out_tok_stride + int64_t(h_q) * p.out_head_stride;
    if (p.out_lse != nullptr) {
      lse_dst = p.out_lse + int64_t(t_idx) * p.lse_tok_stride + int64_t(h_q) * p.lse_head_stride;
    }
  }

  const float* lse_row = p.partial_lse + row_id * int64_t(p.num_splits);

  const float l0 = (lane < p.num_splits) ? __ldg(lse_row + lane) : -INFINITY;
  const float l1 = (lane + 32u < p.num_splits) ? __ldg(lse_row + lane + 32u) : -INFINITY;
  const float f0 = isfinite(l0) ? l0 : -INFINITY;
  const float f1 = isfinite(l1) ? l1 : -INFINITY;
  float max_lse = fmaxf(f0, f1);
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    max_lse = fmaxf(max_lse, __shfl_xor_sync(0xFFFFFFFFu, max_lse, off));
  }

  if (!isfinite(max_lse)) {
    if constexpr (kHeadDim == 64u) {
      *reinterpret_cast<uint32_t*>(out_row + lane * 2u) = 0u;
    } else {
      *reinterpret_cast<uint2*>(out_row + lane * 4u) = make_uint2(0u, 0u);
    }
    if (lane == 0u && lse_dst != nullptr) {
      *lse_dst = -INFINITY;
    }
    return;
  }

  const float w0 = isfinite(l0) ? expf(l0 - max_lse) : 0.0f;
  const float w1 = isfinite(l1) ? expf(l1 - max_lse) : 0.0f;
  float denom = w0 + w1;
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
  }
  const float inv_denom = 1.0f / denom;

  const float* po_base = p.partial_o + row_id * int64_t(p.num_splits) * int64_t(kHeadDim);

  if constexpr (kHeadDim == 64u) {
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint32_t d_off = lane * 2u;
    const uint32_t n0 = min_u32(p.num_splits, 32u);
    for (uint32_t s = 0u; s < n0; ++s) {
      const float w = __shfl_sync(0xFFFFFFFFu, w0, s);
      if (w == 0.0f) continue;
      const float2 v = *reinterpret_cast<const float2*>(po_base + int64_t(s) * 64LL + d_off);
      acc0 = fmaf(w, v.x, acc0);
      acc1 = fmaf(w, v.y, acc1);
    }
    for (uint32_t s = 32u; s < p.num_splits; ++s) {
      const float w = __shfl_sync(0xFFFFFFFFu, w1, s - 32u);
      if (w == 0.0f) continue;
      const float2 v = *reinterpret_cast<const float2*>(po_base + int64_t(s) * 64LL + d_off);
      acc0 = fmaf(w, v.x, acc0);
      acc1 = fmaf(w, v.y, acc1);
    }
    *reinterpret_cast<uint32_t*>(out_row + d_off) = pack_bf16x2(acc0 * inv_denom, acc1 * inv_denom);
  } else {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint32_t d_off = lane * 4u;
    const uint32_t n0 = min_u32(p.num_splits, 32u);
    for (uint32_t s = 0u; s < n0; ++s) {
      const float w = __shfl_sync(0xFFFFFFFFu, w0, s);
      if (w == 0.0f) continue;
      const float4 v = *reinterpret_cast<const float4*>(po_base + int64_t(s) * 128LL + d_off);
      acc0 = fmaf(w, v.x, acc0);
      acc1 = fmaf(w, v.y, acc1);
      acc2 = fmaf(w, v.z, acc2);
      acc3 = fmaf(w, v.w, acc3);
    }
    for (uint32_t s = 32u; s < p.num_splits; ++s) {
      const float w = __shfl_sync(0xFFFFFFFFu, w1, s - 32u);
      if (w == 0.0f) continue;
      const float4 v = *reinterpret_cast<const float4*>(po_base + int64_t(s) * 128LL + d_off);
      acc0 = fmaf(w, v.x, acc0);
      acc1 = fmaf(w, v.y, acc1);
      acc2 = fmaf(w, v.z, acc2);
      acc3 = fmaf(w, v.w, acc3);
    }
    *reinterpret_cast<uint2*>(out_row + d_off) = make_uint2(
        pack_bf16x2(acc0 * inv_denom, acc1 * inv_denom),
        pack_bf16x2(acc2 * inv_denom, acc3 * inv_denom));
  }

  if (lane == 0u && lse_dst != nullptr) {
    *lse_dst = max_lse + logf(denom);
  }
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Caching, 4D TMA Descriptor Builder, Launch Dispatch & TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

template <auto KernelFn>
inline void ensure_smem_configured(int dev_id, size_t smem_bytes) {
  static std::atomic<uint8_t> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    if (configured[dev_id].load(std::memory_order_acquire) != 0u) return;
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    configured[dev_id].store(1u, std::memory_order_release);
  } else {
    TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  }
}

inline uint32_t select_tma_rows(uint32_t page_size) {
  if ((page_size & 63u) == 0u) return 64u;
  if ((page_size & 31u) == 0u) return 32u;
  if ((page_size & 15u) == 0u) return 16u;
  if ((page_size & 7u) == 0u) return 8u;
  return 0u;
}

inline bool make_kv_tmap_4d(
    CUtensorMap& tmap,
    const void* base,
    int64_t num_blocks,
    int64_t cache_page_size,
    int64_t H_kv,
    int64_t head_stride_elems,
    int64_t tok_stride_elems,
    int64_t block_stride_elems,
    uint32_t tma_rows) {
  tmap = CUtensorMap{};
  if (tma_rows == 0u || num_blocks <= 0 || cache_page_size <= 0 || H_kv <= 0) return false;
  const int64_t gs0 = (H_kv > 1 ? head_stride_elems : int64_t(kHeadDim)) * 2LL;
  const int64_t gs1 = (cache_page_size > 1 ? tok_stride_elems : (H_kv * int64_t(kHeadDim))) * 2LL;
  const int64_t gs2 = block_stride_elems * 2LL;
  if (gs0 <= 0 || gs1 <= 0 || gs2 <= 0 || (gs0 & 15LL) != 0 || (gs1 & 15LL) != 0 ||
      (gs2 & 15LL) != 0) {
    return false;
  }
  const cuuint64_t gdim[4] = {
      static_cast<cuuint64_t>(kHeadDim),
      static_cast<cuuint64_t>(H_kv),
      static_cast<cuuint64_t>(cache_page_size),
      static_cast<cuuint64_t>(num_blocks),
  };
  const cuuint64_t gstride[3] = {
      static_cast<cuuint64_t>(gs0),
      static_cast<cuuint64_t>(gs1),
      static_cast<cuuint64_t>(gs2),
  };
  const cuuint32_t bdim[4] = {64u, 1u, tma_rows, 1u};
  const cuuint32_t estride[4] = {1u, 1u, 1u, 1u};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      4u,
      const_cast<void*>(base),
      gdim,
      gstride,
      bdim,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return res == CUDA_SUCCESS;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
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

template <bool kVarlen>
inline void launch_stage1(
    int dev_id,
    const CUtensorMap& k_tmap,
    const CUtensorMap& v_tmap,
    const PagedGqaParams& params,
    uint32_t grid_x,
    cudaStream_t stream) {
  constexpr size_t kSmem = sizeof(PagedGqaTcgen05Smem);
  ensure_smem_configured<paged_gqa_tcgen05_kernel<kVarlen>>(dev_id, kSmem);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x * params.H_kv, 1u, params.num_splits);
  cfg.blockDim = dim3(kNumThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, paged_gqa_tcgen05_kernel<kVarlen>, k_tmap, v_tmap, params));
}

void RunPagedGqaFwd(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView cu_seqlens_q,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    int64_t k_block_stride,
    int64_t v_block_stride,
    int32_t page_size,
    int32_t sliding_window,
    int32_t causal,
    int32_t is_varlen,
    int32_t has_out_lse,
    int32_t bm_choice,
    int32_t num_splits) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK(is_bf16(q) && is_bf16(k_cache) && is_bf16(v_cache) && is_bf16(out));
  TVM_FFI_ICHECK(is_i32(block_table) && is_i32(seq_lens));
  TVM_FFI_ICHECK(is_u8(workspace_u8));
  TVM_FFI_ICHECK_EQ(bm_choice, static_cast<int32_t>(kBM));
  TVM_FFI_ICHECK_GE(num_splits, 1);
  TVM_FFI_ICHECK_LE(num_splits, static_cast<int32_t>(kMaxSplits));
  TVM_FFI_ICHECK(std::isfinite(sm_scale));
  TVM_FFI_ICHECK_GE(page_size, 1);

  TVM_FFI_ICHECK_EQ(seq_lens.ndim(), 1);
  TVM_FFI_ICHECK(seq_lens.IsContiguous());
  const int64_t B64 = seq_lens.size(0);
  TVM_FFI_ICHECK_GE(B64, 0);

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(block_table.size(0), B64);
  const int64_t max_blk64 = block_table.size(1);
  TVM_FFI_ICHECK_GE(max_blk64, 0);
  TVM_FFI_ICHECK(max_blk64 <= 1 || block_table.stride(1) == 1);

  TVM_FFI_ICHECK_EQ(k_cache.ndim(), 4);
  TVM_FFI_ICHECK_EQ(v_cache.ndim(), 4);
  TVM_FFI_ICHECK_EQ(k_cache.size(0), v_cache.size(0));
  TVM_FFI_ICHECK_EQ(k_cache.size(1), v_cache.size(1));
  TVM_FFI_ICHECK_EQ(k_cache.size(2), v_cache.size(2));
  TVM_FFI_ICHECK_EQ(k_cache.size(3), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(v_cache.size(3), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(k_cache.stride(3), 1);
  TVM_FFI_ICHECK_EQ(v_cache.stride(3), 1);
  TVM_FFI_ICHECK_LE(static_cast<int64_t>(page_size), k_cache.size(1));
  const int64_t num_blocks64 = k_cache.size(0);
  const int64_t cache_ps64 = k_cache.size(1);
  const int64_t H_kv64 = k_cache.size(2);
  TVM_FFI_ICHECK_GE(H_kv64, 1);
  TVM_FFI_ICHECK_LE(H_kv64, 65535);
  TVM_FFI_ICHECK_EQ(k_block_stride & 7LL, 0LL);
  TVM_FFI_ICHECK_EQ(v_block_stride & 7LL, 0LL);

  int64_t T64 = 0, Q64 = 0, H_q64 = 0;
  int64_t q_req_s = 0, q_tok_s = 0, q_head_s = 0;
  const bool is_4d = (q.ndim() == 4);
  if (is_4d) {
    TVM_FFI_ICHECK_EQ(is_varlen, 0);
    TVM_FFI_ICHECK_EQ(q.size(0), B64);
    Q64 = q.size(1);
    H_q64 = q.size(2);
    TVM_FFI_ICHECK_EQ(q.size(3), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(q.stride(3), 1);
    T64 = B64 * Q64;
    q_req_s = q.stride(0);
    q_tok_s = q.stride(1);
    q_head_s = q.stride(2);
  } else {
    TVM_FFI_ICHECK_EQ(q.ndim(), 3);
    T64 = q.size(0);
    H_q64 = q.size(1);
    TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(q.stride(2), 1);
    q_tok_s = q.stride(0);
    q_head_s = q.stride(1);
    if (is_varlen != 0) {
      TVM_FFI_ICHECK(is_i32(cu_seqlens_q) && cu_seqlens_q.ndim() == 1 && cu_seqlens_q.IsContiguous());
      TVM_FFI_ICHECK_EQ(cu_seqlens_q.size(0), B64 + 1);
      Q64 = 0;
      q_req_s = 0;
    } else {
      if (B64 == 0) {
        TVM_FFI_ICHECK_EQ(T64, 0);
        Q64 = 0;
      } else {
        TVM_FFI_ICHECK_EQ(T64 % B64, 0);
        Q64 = T64 / B64;
      }
      q_req_s = Q64 * q_tok_s;
    }
  }
  TVM_FFI_ICHECK_GE(H_q64, 1);
  TVM_FFI_ICHECK_EQ(H_q64 % H_kv64, 0);
  const int64_t gqa64 = H_q64 / H_kv64;

  int64_t out_req_s = 0, out_tok_s = 0, out_head_s = 0;
  if (is_4d) {
    TVM_FFI_ICHECK_EQ(out.ndim(), 4);
    TVM_FFI_ICHECK_EQ(out.size(0), B64);
    TVM_FFI_ICHECK_EQ(out.size(1), Q64);
    TVM_FFI_ICHECK_EQ(out.size(2), H_q64);
    TVM_FFI_ICHECK_EQ(out.size(3), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(out.stride(3), 1);
    out_req_s = out.stride(0);
    out_tok_s = out.stride(1);
    out_head_s = out.stride(2);
  } else {
    TVM_FFI_ICHECK_EQ(out.ndim(), 3);
    TVM_FFI_ICHECK_EQ(out.size(0), T64);
    TVM_FFI_ICHECK_EQ(out.size(1), H_q64);
    TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kHeadDim));
    TVM_FFI_ICHECK_EQ(out.stride(2), 1);
    out_tok_s = out.stride(0);
    out_req_s = (is_varlen == 0) ? (Q64 * out_tok_s) : 0;
    out_head_s = out.stride(1);
  }

  int64_t lse_req_s = 0, lse_tok_s = 0, lse_head_s = 0;
  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(is_fp32(out_lse));
    if (is_4d) {
      TVM_FFI_ICHECK_EQ(out_lse.ndim(), 3);
      TVM_FFI_ICHECK_EQ(out_lse.size(0), B64);
      TVM_FFI_ICHECK_EQ(out_lse.size(1), Q64);
      TVM_FFI_ICHECK_EQ(out_lse.size(2), H_q64);
      lse_req_s = out_lse.stride(0);
      lse_tok_s = out_lse.stride(1);
      lse_head_s = out_lse.stride(2);
    } else {
      TVM_FFI_ICHECK_EQ(out_lse.ndim(), 2);
      TVM_FFI_ICHECK_EQ(out_lse.size(0), T64);
      TVM_FFI_ICHECK_EQ(out_lse.size(1), H_q64);
      lse_tok_s = out_lse.stride(0);
      lse_req_s = (is_varlen == 0) ? (Q64 * lse_tok_s) : 0;
      lse_head_s = out_lse.stride(1);
    }
  }

  if (B64 == 0 || T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15ull, 0ull);
  if (k_cache.numel() > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15ull, 0ull);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 15ull, 0ull);
  }

  const uint64_t max_varlen_tiles64 =
      (is_varlen != 0)
          ? ((static_cast<uint64_t>(T64) * static_cast<uint64_t>(gqa64) +
              (uint64_t(kBM) - 1ull) * static_cast<uint64_t>(B64)) /
             uint64_t(kBM))
          : 0ull;

  uint64_t ws_off = 0ull;
  uint64_t hdr_off = 0ull, tiles_off = 0ull, po_off = 0ull, plse_off = 0ull;
  if (is_varlen != 0) {
    hdr_off = ws_off;
    ws_off = align_up_256(ws_off + sizeof(VarlenHeader));
    tiles_off = ws_off;
    ws_off = align_up_256(ws_off + max_varlen_tiles64 * sizeof(VarlenTileMeta));
  }
  if (num_splits > 1) {
    const uint64_t total_rows64 = static_cast<uint64_t>(T64) * static_cast<uint64_t>(H_q64);
    po_off = ws_off;
    ws_off = align_up_256(
        ws_off + total_rows64 * static_cast<uint64_t>(num_splits) * kHeadDim * sizeof(float));
    plse_off = ws_off;
    ws_off = align_up_256(ws_off + total_rows64 * static_cast<uint64_t>(num_splits) * sizeof(float));
  }

  VarlenHeader* varlen_hdr_ptr = nullptr;
  VarlenTileMeta* varlen_tiles_ptr = nullptr;
  float* partial_o_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (ws_off > 0ull) {
    TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), ws_off + 256ull);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t base = (raw_addr + 255ull) & ~uintptr_t(255ull);
    if (is_varlen != 0) {
      varlen_hdr_ptr = reinterpret_cast<VarlenHeader*>(base + hdr_off);
      varlen_tiles_ptr = reinterpret_cast<VarlenTileMeta*>(base + tiles_off);
    }
    if (num_splits > 1) {
      partial_o_ptr = reinterpret_cast<float*>(base + po_off);
      partial_lse_ptr = reinterpret_cast<float*>(base + plse_off);
    }
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t ps = static_cast<uint32_t>(page_size);
  int32_t ps_shift = -1;
  uint32_t ps_mask = 0u;
  if ((ps & (ps - 1u)) == 0u) {
    ps_shift = __builtin_ctz(ps);
    ps_mask = ps - 1u;
  }

  const int64_t k_tok_s = (cache_ps64 > 1) ? k_cache.stride(1) : 0LL;
  const int64_t k_head_s = (H_kv64 > 1) ? k_cache.stride(2) : 0LL;
  const int64_t v_tok_s = (cache_ps64 > 1) ? v_cache.stride(1) : 0LL;
  const int64_t v_head_s = (H_kv64 > 1) ? v_cache.stride(2) : 0LL;

  uint32_t tma_rows = (num_blocks64 > 0) ? select_tma_rows(ps) : 0u;
  CUtensorMap k_tmap{};
  CUtensorMap v_tmap{};
  if (tma_rows > 0u) {
    const bool ok_k = make_kv_tmap_4d(
        k_tmap, k_cache.data_ptr(), num_blocks64, cache_ps64, H_kv64,
        k_head_s, k_tok_s, k_block_stride, tma_rows);
    const bool ok_v = ok_k && make_kv_tmap_4d(
        v_tmap, v_cache.data_ptr(), num_blocks64, cache_ps64, H_kv64,
        v_head_s, v_tok_s, v_block_stride, tma_rows);
    if (!ok_v) {
      tma_rows = 0u;
    }
  }

  PagedGqaParams params{};
  params.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  params.k_cache = static_cast<const __nv_bfloat16*>(k_cache.data_ptr());
  params.v_cache = static_cast<const __nv_bfloat16*>(v_cache.data_ptr());
  params.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
  params.cu_seqlens_q =
      (is_varlen != 0) ? static_cast<const int32_t*>(cu_seqlens_q.data_ptr()) : nullptr;
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  params.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  params.partial_o = partial_o_ptr;
  params.partial_lse = partial_lse_ptr;
  params.varlen_hdr = varlen_hdr_ptr;
  params.varlen_tiles = varlen_tiles_ptr;

  params.q_req_stride = q_req_s;
  params.q_tok_stride = q_tok_s;
  params.q_head_stride = q_head_s;
  params.k_block_stride = k_block_stride;
  params.k_tok_stride = k_tok_s;
  params.k_head_stride = k_head_s;
  params.v_block_stride = v_block_stride;
  params.v_tok_stride = v_tok_s;
  params.v_head_stride = v_head_s;
  params.bt_req_stride = block_table.stride(0);
  params.out_req_stride = out_req_s;
  params.out_tok_stride = out_tok_s;
  params.out_head_stride = out_head_s;
  params.lse_req_stride = lse_req_s;
  params.lse_tok_stride = lse_tok_s;
  params.lse_head_stride = lse_head_s;

  params.B = static_cast<uint32_t>(B64);
  params.T = static_cast<uint32_t>(T64);
  params.Q = static_cast<uint32_t>(Q64);
  params.H_q = static_cast<uint32_t>(H_q64);
  params.H_kv = static_cast<uint32_t>(H_kv64);
  params.gqa = static_cast<uint32_t>(gqa64);
  params.max_blocks = static_cast<uint32_t>(max_blk64);
  params.page_size = ps;
  params.page_size_shift = ps_shift;
  params.page_size_mask = ps_mask;
  params.tma_rows = tma_rows;
  params.sliding_window = (sliding_window > 0) ? sliding_window : 0;
  params.num_splits = static_cast<uint32_t>(num_splits);
  params.num_m_tiles = (is_varlen == 0) ? div_ceil_u32(params.Q * params.gqa, kBM) : 0u;
  params.max_varlen_tiles = static_cast<uint32_t>(max_varlen_tiles64);
  params.sm_scale_log2 = static_cast<float>(sm_scale * static_cast<double>(kLog2E));
  params.causal = (causal != 0) ? 1u : 0u;
  params.is_varlen = (is_varlen != 0) ? 1u : 0u;
  params.is_4d = is_4d ? 1u : 0u;

  if (is_varlen != 0) {
    cudaLaunchConfig_t mcfg{};
    mcfg.gridDim = dim3(1u, 1u, 1u);
    mcfg.blockDim = dim3(256u, 1u, 1u);
    mcfg.dynamicSmemBytes = 0;
    mcfg.stream = stream;

    cudaLaunchAttribute mattr{};
    mattr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    mattr.val.programmaticStreamSerializationAllowed = 1;
    mcfg.attrs = &mattr;
    mcfg.numAttrs = 1;

    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&mcfg, build_varlen_tiles_kernel, params));
    launch_stage1<true>(dev_id, k_tmap, v_tmap, params, params.max_varlen_tiles, stream);
  } else {
    launch_stage1<false>(dev_id, k_tmap, v_tmap, params, params.B * params.num_m_tiles, stream);
  }

  if (params.num_splits > 1u) {
    const uint64_t total_rows = static_cast<uint64_t>(params.T) * static_cast<uint64_t>(params.H_q);
    const uint32_t reduce_blocks = static_cast<uint32_t>((total_rows + 3ull) / 4ull);
    cudaLaunchConfig_t rcfg{};
    rcfg.gridDim = dim3(reduce_blocks, 1u, 1u);
    rcfg.blockDim = dim3(128u, 1u, 1u);
    rcfg.dynamicSmemBytes = 0;
    rcfg.stream = stream;

    cudaLaunchAttribute rattr{};
    rattr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    rattr.val.programmaticStreamSerializationAllowed = 1;
    rcfg.attrs = &rattr;
    rcfg.numAttrs = 1;

    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&rcfg, paged_gqa_split_reduce_kernel, params));
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunPagedGqaFwd);
