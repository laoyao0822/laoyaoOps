// Blackwell SM100/SM103 Sparse MLA Forward Core — Plain FP8 E4M3FN (576 B/tok: 512 latent + 64 RoPE).
//
// Microarchitecture (zero shape whitelists, native H=96 zero head-padding, 100% CUDA Graph safe):
//   - Transposed tcgen05 geometry (Keys / Latent-D on M=128, Heads on N=kN in {16, 32, 48, 64, 96}):
//       * Native H=96 runs as 1 CTA with N=96 -> ZERO head padding and 1x HBM KV load!
//       * Native H=48, 64, 32, 16 run as 1 CTA; H=128 as 2 CTAs (N=64); arbitrary H >= 1 predicated/TMA-OOB-zeroed.
//   - 7-Warp-Group (896-thread, 6-WG/768t for kN in {16, 48}) Warp-Specialized SM103 tcgen05 kernel w/ setmaxnreg:
//       * Softmax/Epilogue (2 WGs, 256t @ 152 regs/t): Disjoint-TMEM-column parallel 1-pass Online Softmax
//         (register-resident S^T + per-thread FP32 l_acc eliminating per-chunk sum reductions, exact lazy O^T
//         rescale with ballot tile skip, redux.sync.max.f32, branchless ex2, direct uint4 SW128 P^T store) +
//         SMEM-staged coalesced Epilogue.
//       * KV Producer (4 WGs, 16 warps = 512t @ 40 regs/t): Full 2-stage 72 KiB double-buffered per-warp
//         cp.async.cg.L2::128B (8 rows/warp exact) into SW128 V + SW64 K_pe SMEM w/ hardware zero-fill on `-1`.
//       * Control WG (1 WG @ 32 regs/t):
//           - TMA Warp (1 elected thread): 3D TMA Q_v (SW128) + Q_pe (SW64) overlapped w/ Producer chunk 0+1.
//           - MMA Warp (1 elected thread): tcgen05.mma.cta_group::1.kind::f8f6f4 (M=128, N=kN, K=32) for
//             QK (S^T[128, kN]) + MN-major PV (O^T[512, kN] += V^T @ P^T, zero V/P transpose).
//   - Host-shape-deterministic Split-KV (normalized BF16 partial_out) + 2-head/CTA uint4 PDL-chained combine.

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

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

namespace {

constexpr uint32_t kLatentDim = 512u;
constexpr uint32_t kRopeDim = 64u;
constexpr uint32_t kHeadDim = kLatentDim + kRopeDim;  // 576
constexpr uint32_t kChunk = 128u;                     // 128 keys per SMEM pipeline stage (full M=128 tcgen05!)
constexpr uint32_t kMaxSplits = 64u;
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kProdWarps = 16u;
constexpr uint32_t kProdThreads = kProdWarps * 32u;   // 512 (128 / 16 = 8 rows/warp exact!)

template <uint32_t kN>
constexpr uint32_t kFp8SoftWGs = (kN % 32u == 0u) ? 2u : 1u;

// Full warp-group (128t) granularity for hardware setmaxnreg: Soft WGs + 4 Prod WGs + 1 MMA WG.
template <uint32_t kN>
constexpr uint32_t kFp8BlockThreads = (kFp8SoftWGs<kN> + 4u + 1u) * 128u;

[[maybe_unused]] constexpr float kLog2E = 1.4426950408889634074f;
[[maybe_unused]] constexpr float kLn2 = 0.69314718055994530942f;
[[maybe_unused]] constexpr float kLog2PScale = 6.8073549220576041076f;  // log2(112.0) = log2(448/4): 2-bit lazy-rescale headroom!

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

__host__ __device__ constexpr uint32_t next_pow2_tmem(uint32_t x) {
  uint32_t p = 32u;
  while (p < x) p <<= 1;
  return p;
}

// Deterministic host schedule matching Python `sparse_mla_fp8_workspace_bytes` (100% CUDA Graph safe).
inline uint32_t select_head_tile(uint32_t H) {
  if (H <= 16u) return 16u;
  if (H <= 32u) return 32u;
  if (H <= 48u || (H % 48u == 0u && H % 96u != 0u)) return 48u;
  if (H <= 64u || (H % 64u == 0u && H % 96u != 0u)) return 64u;
  if (H <= 96u || (H % 96u == 0u)) return 96u;
  return 64u;
}

inline uint32_t select_num_splits(uint32_t T, uint32_t H, uint32_t K_topk, uint32_t sm_count) {
  const uint32_t bh = select_head_tile(H);
  const uint32_t num_h_blocks = (H + bh - 1u) / bh;
  const uint64_t base_ctas = uint64_t(T) * uint64_t(num_h_blocks);
  if (base_ctas == 0ull || base_ctas * 4ull >= uint64_t(sm_count) * 3ull) {
    return 1u;
  }
  const uint32_t max_useful = (K_topk + kChunk - 1u) / kChunk;
  if (max_useful <= 1u) {
    return 1u;
  }
  uint32_t target = static_cast<uint32_t>(uint64_t(sm_count) / base_ctas);
  if (target > max_useful) target = max_useful;
  if (target > kMaxSplits) target = kMaxSplits;
  if (target < 1u) target = 1u;
  return target;
}

struct WorkspaceLayout {
  uint64_t partial_out_off;
  uint64_t partial_m_off;
  uint64_t partial_l_off;
  uint64_t total_bytes;
};

inline WorkspaceLayout compute_workspace_layout(uint32_t T, uint32_t H, uint32_t num_splits) {
  WorkspaceLayout l{};
  if (num_splits <= 1u || T == 0u) {
    return l;
  }
  const uint64_t rows = uint64_t(T) * uint64_t(H) * uint64_t(num_splits);
  uint64_t off = 0ull;
  l.partial_out_off = off;
  off = align_up_256(off + rows * uint64_t(kLatentDim) * sizeof(__nv_bfloat16));
  l.partial_m_off = off;
  off = align_up_256(off + rows * sizeof(float));
  l.partial_l_off = off;
  off = align_up_256(off + rows * sizeof(float));
  l.total_bytes = off;
  return l;
}

// ---------------------------------------------------------------------------
// Kernel Parameters (100% dynamic strides, 2D page addressing, zero whitelists)
// ---------------------------------------------------------------------------

struct SparseMlaFp8Params {
  const uint8_t* kv_base;           // [num_blocks, block_size, 576] float8_e4m3fn bytes
  const int32_t* physical_topk;     // [T, K_topk] int32
  const int32_t* valid_counts;      // [T] int32 or nullptr
  const float* q_scale_ptr;         // [1] FP32 or nullptr
  const float* k_scale_ptr;         // [1] FP32 or nullptr
  __nv_bfloat16* out;               // [T, H, 512] BF16
  float* out_lse;                   // [T, H] FP32 or nullptr
  __nv_bfloat16* partial_out;       // [T, H, num_splits, 512] normalized BF16 (when num_splits > 1)
  float* partial_m;                 // [T, H, num_splits] FP32 (when num_splits > 1)
  float* partial_l;                 // [T, H, num_splits] FP32 (when num_splits > 1)

  int64_t kv_block_stride_bytes;
  int64_t kv_tok_stride_bytes;
  int64_t topk_stride_t;
  int64_t out_stride_t;
  int64_t out_stride_h;
  int64_t lse_stride_t;

  uint32_t T;
  uint32_t H;
  uint32_t K_topk;
  uint32_t num_h_blocks;
  uint32_t num_splits;
  uint32_t block_stride_rows;
  uint32_t bsr_shift;               // log2(block_stride_rows) if power-of-2, else 0xFFFFFFFFu
  uint32_t linear_kv;               // 1 if kv_block_stride_bytes == block_stride_rows * kv_tok_stride_bytes
  uint32_t has_valid_counts;
  uint32_t use_q_scale_tensor;
  uint32_t use_k_scale_tensor;
  uint32_t return_lse;

  float sm_scale;
  float q_scale_val;
  float k_scale_val;
};

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pdl_wait_primary() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger_secondary() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}

template <uint32_t kRegs>
__device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

__device__ __forceinline__ void bar_sync_wg(uint32_t wg) {
  if (wg == 0u) {
    asm volatile("bar.sync 1, 128;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 128;" ::: "memory");
  }
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_shared(bar)), "r"(tx_bytes)
               : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* desc, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      ::"r"(to_shared(smem_dst)), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_CTA_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra WAIT_CTA_%=;\n\t"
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

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kN) : "memory");
}

__device__ __forceinline__ void tmem_alloc(uint32_t* dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(to_shared(dst)), "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               ::"r"(taddr), "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
               ::"r"(to_shared(bar))
               : "memory");
}

__device__ __forceinline__ uint64_t make_mma_desc(
    uint32_t smem_addr, uint32_t lbo, uint32_t sbo, uint32_t layout_code) {
  auto enc = [](uint32_t x) -> uint64_t { return static_cast<uint64_t>((x & 0x3FFFFu) >> 4); };
  return enc(smem_addr) | (enc(lbo) << 16) | (enc(sbo) << 32) | (1ull << 46) |
         (static_cast<uint64_t>(layout_code & 7u) << 61);
}

__device__ __forceinline__ constexpr uint32_t make_fp8_idesc(
    uint32_t M, uint32_t N, bool a_mn_major, bool b_mn_major) {
  return (1u << 4) | (a_mn_major ? (1u << 15) : 0u) | (b_mn_major ? (1u << 16) : 0u) |
         ((N >> 3) << 17) | ((M >> 4) << 24);
}

__device__ __forceinline__ void tc_mma_fp8(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate)
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
        "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
        "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr)
      : "memory");
}

__device__ __forceinline__ void tc_st_32x32b_x16(uint32_t taddr, const float* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15};"
      ::"f"(r[0]),  "f"(r[1]),  "f"(r[2]),  "f"(r[3]),
        "f"(r[4]),  "f"(r[5]),  "f"(r[6]),  "f"(r[7]),
        "f"(r[8]),  "f"(r[9]),  "f"(r[10]), "f"(r[11]),
        "f"(r[12]), "f"(r[13]), "f"(r[14]), "f"(r[15]),
        "r"(taddr)
      : "memory");
}

__device__ __forceinline__ float redux_max_f32(float v) {
  float out;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(out) : "f"(v));
  return out;
}

__device__ __forceinline__ float fast_exp2(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float a0, float a1, float a2, float a3) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
      "mov.b32 %0, {lo, hi};\n\t"
      "}"
      : "=r"(out)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return out;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ const uint8_t* kv_row_ptr(const SparseMlaFp8Params& p, int32_t idx) {
  if (p.linear_kv != 0u) {
    return p.kv_base + int64_t(idx) * p.kv_tok_stride_bytes;
  }
  const uint32_t u = static_cast<uint32_t>(idx);
  uint32_t blk;
  uint32_t off;
  if (p.bsr_shift != 0xFFFFFFFFu) {
    blk = u >> p.bsr_shift;
    off = u & (p.block_stride_rows - 1u);
  } else {
    blk = u / p.block_stride_rows;
    off = u - blk * p.block_stride_rows;
  }
  return p.kv_base + int64_t(blk) * p.kv_block_stride_bytes + int64_t(off) * p.kv_tok_stride_bytes;
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Shared Memory Layout (2-stage SW128 + SW64 KV pipeline, SW128 MN-major P^T)
// ---------------------------------------------------------------------------

template <uint32_t kN>
struct alignas(128) SparseMlaFp8Smem {
  alignas(128) uint8_t q_v[4][kN][128];         //  49,152 B (kN=96)
  alignas(128) uint8_t q_pe[kN][64];            //   6,144 B (kN=96)
  alignas(128) uint8_t kv_v[2][4][kChunk][128]; // 131,072 B
  alignas(128) uint8_t kv_pe[2][kChunk][64];    //  16,384 B
  alignas(128) uint8_t pt[kChunk][128];         //  16,384 B (SW128 P^T[128, 128], cols 0..kN-1 active)
  alignas(16) float m_warp[4][kN];              //   1,536 B (reused for final l_acc reduction in epilogue)
  alignas(16) float m_run[kN];                  //     384 B
  alignas(16) float l_run[kN];                  //     384 B
  alignas(16) float alpha[kN];                  //     384 B
  alignas(16) float bias[kN];                   //     384 B
  alignas(16) uint32_t rescale_tile[2][4];      //      32 B (per-WG per-16-head-tile rescale flags)
  alignas(8) uint64_t mbar_kv_full[2];
  alignas(8) uint64_t mbar_kv_empty[2];
  alignas(8) uint64_t mbar_q_ready;
  alignas(8) uint64_t mbar_qk_done;
  alignas(8) uint64_t mbar_p_ready;
  alignas(8) uint64_t mbar_pv_done;
  alignas(4) uint32_t tmem_base;
};

static_assert(sizeof(SparseMlaFp8Smem<16>) <= kSmemBudget, "FP8 kN=16 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<32>) <= kSmemBudget, "FP8 kN=32 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<48>) <= kSmemBudget, "FP8 kN=48 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<64>) <= kSmemBudget, "FP8 kN=64 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<96>) <= kSmemBudget, "FP8 kN=96 SMEM exceeds 227 KiB");

// ---------------------------------------------------------------------------
// Main Sparse MLA FP8 SM103 tcgen05 Kernel (`kN in {16, 32, 48, 64, 96}`)
// ---------------------------------------------------------------------------

template <uint32_t kN, bool kSplitKV>
__global__ void __launch_bounds__(kFp8BlockThreads<kN>, 1)
sparse_mla_fp8_kernel(
    const SparseMlaFp8Params p,
    __grid_constant__ const CUtensorMap q_v_tmap,
    __grid_constant__ const CUtensorMap q_pe_tmap) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kTmemCols = next_pow2_tmem(5u * kN);
  constexpr uint32_t kSoftWGs = kFp8SoftWGs<kN>;
  constexpr uint32_t kSoftWarps = kSoftWGs * 4u;
  constexpr uint32_t kSoftThreads = kSoftWarps * 32u;
  constexpr uint32_t kMmaWarp = kSoftWarps + kProdWarps;
  constexpr uint32_t kTmaWarp = kMmaWarp + 1u;
  constexpr uint32_t kBlockWarps = kFp8BlockThreads<kN> / 32u;
  constexpr uint32_t kTileH = 16u;
  constexpr uint32_t kWgHeads = kN / kSoftWGs;
  constexpr uint32_t kWgHTiles = kWgHeads / kTileH;
  // Hardware register redistribution (7 WGs x 72 = 504 pool): 2*152 + 4*40 + 32 = 496 <= 504!
  constexpr uint32_t kSoftRegs = 152u;
  constexpr uint32_t kProdRegs = 40u;
  constexpr uint32_t kMmaRegs = 32u;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SparseMlaFp8Smem<kN>*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t blk_x = blockIdx.x;
  const uint32_t t_idx = blk_x / p.num_h_blocks;
  const uint32_t h_blk = blk_x - t_idx * p.num_h_blocks;
  const uint32_t h_base = h_blk * kN;
  const uint32_t split_id = kSplitKV ? blockIdx.y : 0u;

  pdl_wait_primary();

  // Compute dynamic valid key range for this (token, split)
  int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
  if (p.has_valid_counts != 0u) {
    int32_t vc = p.valid_counts[t_idx];
    if (vc < 0) vc = 0;
    if (vc < valid_len_i) valid_len_i = vc;
  }
  const uint32_t valid_len = static_cast<uint32_t>(valid_len_i);

  uint32_t split_start = 0u;
  uint32_t split_end = valid_len;
  if constexpr (kSplitKV) {
    const uint32_t per = (valid_len + p.num_splits - 1u) / p.num_splits;
    split_start = split_id * per;
    if (split_start > valid_len) split_start = valid_len;
    split_end = split_start + per;
    if (split_end > valid_len) split_end = valid_len;
  }
  const uint32_t mine = split_end - split_start;
  const uint32_t num_chunks = (mine + kChunk - 1u) / kChunk;

  // Fast empty-split / empty-row epilogue (zero TMEM alloc, zero HBM KV traffic)
  if (num_chunks == 0u) {
    if constexpr (kSplitKV) {
      if (tid < kN) {
        const uint32_t h_glob = h_base + tid;
        if (h_glob < p.H) {
          const int64_t row_idx =
              (int64_t(t_idx) * int64_t(p.H) + int64_t(h_glob)) * int64_t(p.num_splits) + int64_t(split_id);
          p.partial_m[row_idx] = -INFINITY;
          p.partial_l[row_idx] = 0.0f;
        }
      }
      pdl_trigger_secondary();
    } else {
      __nv_bfloat16* const out_tok = p.out + int64_t(t_idx) * p.out_stride_t;
      float* const lse_tok = (p.return_lse != 0u) ? (p.out_lse + int64_t(t_idx) * p.lse_stride_t) : nullptr;
      for (uint32_t h_loc = warp; h_loc < kN; h_loc += kBlockWarps) {
        const uint32_t h_glob = h_base + h_loc;
        if (h_glob < p.H) {
          __nv_bfloat16* const out_row = out_tok + int64_t(h_glob) * p.out_stride_h;
#pragma unroll
          for (uint32_t e = 0u; e < 4u; ++e) {
            *reinterpret_cast<uint2*>(out_row + (e * 32u + lane) * 4u) = make_uint2(0u, 0u);
          }
          if (p.return_lse != 0u && lane == 0u) {
            lse_tok[h_glob] = -INFINITY;
          }
        }
      }
      pdl_trigger_secondary();
    }
    return;
  }

  // Initialize mbarriers & allocate TMEM (warp kMmaWarp owns TMEM alloc/dealloc)
  if (tid == 0u) {
    mbar_init(&smem.mbar_kv_full[0], kProdThreads);
    mbar_init(&smem.mbar_kv_full[1], kProdThreads);
    mbar_init(&smem.mbar_kv_empty[0], 1u);
    mbar_init(&smem.mbar_kv_empty[1], 1u);
    mbar_init(&smem.mbar_q_ready, 1u);
    mbar_init(&smem.mbar_qk_done, 1u);
    mbar_init(&smem.mbar_p_ready, kSoftThreads);
    mbar_init(&smem.mbar_pv_done, 1u);
    fence_barrier_init();
  }
  if (warp == kMmaWarp) {
    tmem_alloc(&smem.tmem_base, kTmemCols);
    tmem_relinquish();
  }
  if (tid < kN) {
    smem.m_run[tid] = -INFINITY;
    smem.l_run[tid] = 0.0f;
  }

  __syncthreads();

  const uint32_t tmem_base = smem.tmem_base;
  const int32_t* const topk_row = p.physical_topk + int64_t(t_idx) * p.topk_stride_t;

  if (warp < kSoftWarps) {
    // =========================================================================
    // ROLE 1: 2x Softmax/Epilogue Warp Groups (WG 0 + WG 1 = 256t, 152 regs/t, 1-pass zero-spill!)
    //   Per-thread FP32 l_acc eliminates ALL per-chunk redux_add & barriers!
    // =========================================================================
    setmaxnreg_inc<kSoftRegs>();
    const uint32_t wg = (kSoftWGs == 2u) ? (warp >> 2) : 0u;
    const uint32_t w_loc = warp & 3u;
    const uint32_t tid_loc = tid & 127u;
    const uint32_t wg_h_start = wg * kWgHeads;
    const uint32_t wg_ht_start = wg * kWgHTiles;

    const float q_scale = (p.use_q_scale_tensor != 0u) ? p.q_scale_ptr[0] : p.q_scale_val;
    const float k_scale = (p.use_k_scale_tensor != 0u) ? p.k_scale_ptr[0] : p.k_scale_val;
    const float softmax_scale_log2 = p.sm_scale * q_scale * k_scale * kLog2E;

    const uint32_t tmem_s = tmem_base + 4u * kN;
    const uint32_t pt_row_sw = tid_loc & 7u;

    // Per-thread FP32 softmax normalizer accumulator: eliminates ALL per-chunk redux_add_u32 & barriers!
    float l_acc[kWgHTiles][kTileH];
#pragma unroll
    for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
#pragma unroll
      for (uint32_t j = 0u; j < kTileH; ++j) {
        l_acc[ht][j] = 0.0f;
      }
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t par_c = c & 1u;
      const uint32_t key_j = split_start + c * kChunk + tid_loc;
      const bool key_valid = (key_j < split_end) && (topk_row[key_j] >= 0);

      // Wait QK(c) once for the whole chunk, then drain S^T ONCE into registers (zero second TMEM load!)
      mbar_wait_cta(&smem.mbar_qk_done, par_c);
      tc_fence_after();

      float s_all[kWgHTiles][kTileH];
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
        tc_ld_32x32b_x16(tmem_s + wg_h_start + ht * kTileH, s_all[ht]);
      }
      tc_wait_ld();

      // Pass 1: Scale S^T in registers + 1-instr redux_max_f32
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
        const uint32_t h_off = wg_h_start + ht * kTileH;
        float wm[kTileH];
#pragma unroll
        for (uint32_t j = 0u; j < kTileH; ++j) {
          const float val = key_valid ? (s_all[ht][j] * softmax_scale_log2) : -INFINITY;
          s_all[ht][j] = val;
          wm[j] = redux_max_f32(val);
        }
        if (lane == 0u) {
#pragma unroll
          for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
            *reinterpret_cast<float4*>(&smem.m_warp[w_loc][h_off + 4u * q4]) =
                make_float4(wm[4u * q4 + 0u], wm[4u * q4 + 1u], wm[4u * q4 + 2u], wm[4u * q4 + 3u]);
          }
        }
      }
      bar_sync_wg(wg);

      // Update m_run / alpha / bias + per-tile rescale flag for this WG's kWgHeads heads in parallel
      float my_al = 1.0f;
      if (tid_loc < kWgHeads) {
        const uint32_t h = wg_h_start + tid_loc;
        const float cm = fmaxf(
            fmaxf(smem.m_warp[0][h], smem.m_warp[1][h]),
            fmaxf(smem.m_warp[2][h], smem.m_warp[3][h]));
        const float mr = smem.m_run[h];
        float mn = mr;
        if (mr == -INFINITY) {
          mn = cm;
        } else if (cm > mr + 2.0f) {
          mn = cm;
          my_al = fast_exp2(mr - mn);
        }
        smem.m_run[h] = mn;
        smem.alpha[h] = my_al;
        smem.bias[h] = (mn > -INFINITY) ? (mn - kLog2PScale) : 0.0f;
      }
      if (w_loc == 0u) {
        const uint32_t m01 = __ballot_sync(0xFFFFFFFFu, (tid_loc < kWgHeads) && (my_al != 1.0f));
        if (lane == 0u) {
          smem.rescale_tile[wg][0] = m01 & 0xFFFFu;
          if constexpr (kWgHTiles > 1u) smem.rescale_tile[wg][1] = m01 >> 16;
        }
      } else if constexpr (kWgHTiles > 2u) {
        if (w_loc == 1u) {
          const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, (tid_loc < kWgHeads) && (my_al != 1.0f));
          if (lane == 0u) smem.rescale_tile[wg][2] = m2 & 0xFFFFu;
        }
      }
      bar_sync_wg(wg);

      // Pass 2: Rare O^T+l_acc rescale + register-resident branchless exp2 + pack E4M3 + FADD l_acc!
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
        const uint32_t h_off = wg_h_start + ht * kTileH;

        if (c > 0u && smem.rescale_tile[wg][ht] != 0u) {
          float al[16];
#pragma unroll
          for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
            const float4 a4 = *reinterpret_cast<const float4*>(&smem.alpha[h_off + 4u * q4]);
            al[4u * q4 + 0u] = a4.x;
            al[4u * q4 + 1u] = a4.y;
            al[4u * q4 + 2u] = a4.z;
            al[4u * q4 + 3u] = a4.w;
          }
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            l_acc[ht][j] *= al[j];
          }
#pragma unroll
          for (uint32_t d = 0u; d < 4u; ++d) {
            float r[16];
            const uint32_t col_addr = tmem_base + d * kN + h_off;
            tc_ld_32x32b_x16(col_addr, r);
            tc_wait_ld();
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
              r[j] *= al[j];
            }
            tc_st_32x32b_x16(col_addr, r);
          }
          tc_wait_st();
        }

        uint32_t packed[4];
#pragma unroll
        for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
          const uint32_t j0 = 4u * q4;
          const uint32_t h0 = h_off + j0;
          const float4 b4 = *reinterpret_cast<const float4*>(&smem.bias[h0]);
          const float p0 = fast_exp2(s_all[ht][j0 + 0u] - b4.x);
          const float p1 = fast_exp2(s_all[ht][j0 + 1u] - b4.y);
          const float p2 = fast_exp2(s_all[ht][j0 + 2u] - b4.z);
          const float p3 = fast_exp2(s_all[ht][j0 + 3u] - b4.w);
          packed[q4] = pack_f32x4_to_e4m3x4(p0, p1, p2, p3);
          l_acc[ht][j0 + 0u] += p0;
          l_acc[ht][j0 + 1u] += p1;
          l_acc[ht][j0 + 2u] += p2;
          l_acc[ht][j0 + 3u] += p3;
        }
        reinterpret_cast<uint4*>(smem.pt[tid_loc])[(wg_ht_start + ht) ^ pt_row_sw] =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);
      }

      fence_proxy_async_shared();
      tc_fence_before();
      mbar_arrive(&smem.mbar_p_ready);
    }

    // Reduce exact FP32 l_acc across 128 threads/WG ONCE — 100% overlapped with final PV!
#pragma unroll
    for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
      const uint32_t h_off = wg_h_start + ht * kTileH;
      float ws[kTileH];
#pragma unroll
      for (uint32_t j = 0u; j < kTileH; ++j) {
        float v = l_acc[ht][j];
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(off));
        }
        ws[j] = v;
      }
      if (lane == 0u) {
#pragma unroll
        for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
          *reinterpret_cast<float4*>(&smem.m_warp[w_loc][h_off + 4u * q4]) =
              make_float4(ws[4u * q4 + 0u], ws[4u * q4 + 1u], ws[4u * q4 + 2u], ws[4u * q4 + 3u]);
        }
      }
    }
    bar_sync_wg(wg);
    if (tid_loc < kWgHeads) {
      const uint32_t h = wg_h_start + tid_loc;
      const float l_val =
          (smem.m_warp[0][h] + smem.m_warp[1][h]) +
          (smem.m_warp[2][h] + smem.m_warp[3][h]);
      smem.l_run[h] = l_val;
      smem.alpha[h] = (l_val > 0.0f) ? (k_scale / l_val) : 0.0f;
    }

    // ---- 2-WG Parallel SMEM-staged Epilogue (WG 0 uses freed kv_v[0], WG 1 uses freed kv_v[1]!) ----
    mbar_wait_cta(&smem.mbar_pv_done, 0u);
    tc_fence_after();
    bar_sync_wg(wg);

    auto* epi_bf16 = reinterpret_cast<__nv_bfloat16 (*)[kLatentDim + 8u]>(smem.kv_v[wg]);
    const uint32_t col4 = tid_loc * 4u;

    if constexpr (kSplitKV) {
      pdl_trigger_secondary();
      const int64_t t_h_base = int64_t(t_idx) * int64_t(p.H);
#pragma unroll 1
      for (uint32_t g = 0u; g < kWgHTiles; ++g) {
        const uint32_t h_sub = wg_h_start + 16u * g;
        if (h_base + h_sub >= p.H) break;
        float inv_l[16];
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          inv_l[j] = smem.alpha[h_sub + j];
        }
#pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
          float r[16];
          tc_ld_32x32b_x16(tmem_base + d * kN + h_sub, r);
          tc_wait_ld();
          const uint32_t v_col = 128u * d + tid_loc;
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            epi_bf16[j][v_col] = __float2bfloat16_rn(r[j] * inv_l[j]);
          }
        }
        bar_sync_wg(wg);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          const uint32_t h_loc = h_sub + j;
          const uint32_t h_glob = h_base + h_loc;
          if (h_glob < p.H && smem.l_run[h_loc] > 0.0f) {
            const int64_t row_idx =
                (t_h_base + int64_t(h_glob)) * int64_t(p.num_splits) + int64_t(split_id);
            *reinterpret_cast<uint2*>(p.partial_out + row_idx * int64_t(kLatentDim) + col4) =
                *reinterpret_cast<const uint2*>(&epi_bf16[j][col4]);
          }
        }
        if (g + 1u < kWgHTiles) bar_sync_wg(wg);
      }
      if (tid_loc < kWgHeads) {
        const uint32_t h_loc = wg_h_start + tid_loc;
        const uint32_t h_glob = h_base + h_loc;
        if (h_glob < p.H) {
          const float l_val = smem.l_run[h_loc];
          const float m_val = smem.m_run[h_loc];
          const int64_t row_idx =
              (t_h_base + int64_t(h_glob)) * int64_t(p.num_splits) + int64_t(split_id);
          p.partial_m[row_idx] = (l_val > 0.0f) ? m_val : -INFINITY;
          p.partial_l[row_idx] = l_val;
        }
      }
    } else {
      __nv_bfloat16* const out_tok = p.out + int64_t(t_idx) * p.out_stride_t;
      float* const lse_tok = (p.return_lse != 0u) ? (p.out_lse + int64_t(t_idx) * p.lse_stride_t) : nullptr;
#pragma unroll 1
      for (uint32_t g = 0u; g < kWgHTiles; ++g) {
        const uint32_t h_sub = wg_h_start + 16u * g;
        if (h_base + h_sub >= p.H) break;
        float inv_l[16];
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          inv_l[j] = smem.alpha[h_sub + j];
        }
#pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
          float r[16];
          tc_ld_32x32b_x16(tmem_base + d * kN + h_sub, r);
          tc_wait_ld();
          const uint32_t v_col = 128u * d + tid_loc;
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            epi_bf16[j][v_col] = __float2bfloat16_rn(r[j] * inv_l[j]);
          }
        }
        bar_sync_wg(wg);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          const uint32_t h_glob = h_base + h_sub + j;
          if (h_glob < p.H) {
            *reinterpret_cast<uint2*>(out_tok + int64_t(h_glob) * p.out_stride_h + col4) =
                *reinterpret_cast<const uint2*>(&epi_bf16[j][col4]);
          }
        }
        if (g + 1u < kWgHTiles) bar_sync_wg(wg);
      }
      if (p.return_lse != 0u && tid_loc < kWgHeads) {
        const uint32_t h_loc = wg_h_start + tid_loc;
        const uint32_t h_glob = h_base + h_loc;
        if (h_glob < p.H) {
          const float l_val = smem.l_run[h_loc];
          const float m_val = smem.m_run[h_loc];
          lse_tok[h_glob] = (l_val > 0.0f) ? ((m_val - kLog2PScale + log2f(l_val)) * kLn2) : -INFINITY;
        }
      }
      pdl_trigger_secondary();
    }
  } else if (warp < kMmaWarp) {
    // =========================================================================
    // ROLE 2: Producer Warps (16 warps = 512t, 8 rows/warp exact!) — Double-Buffered cp.async
    // =========================================================================
    setmaxnreg_dec<kProdRegs>();
    const uint32_t p_warp = warp - kSoftWarps;  // 0..15
    const uint32_t d_tile = lane >> 3;  // 0..3
    const uint32_t c8 = lane & 7u;      // 0..7
    const uint32_t g_v_off = lane * 16u;
    const uint32_t g_pe_off = 512u + lane * 16u;

    auto issue_stage = [&](uint32_t st, uint32_t c) {
      const uint32_t base = split_start + c * kChunk;
#pragma unroll
      for (uint32_t ri = 0u; ri < kChunk / kProdWarps; ++ri) {
        const uint32_t r = ri * kProdWarps + p_warp;
        const uint32_t j = base + r;
        const int32_t idx = (j < split_end) ? topk_row[j] : -1;
        const uint32_t src_bytes = (idx >= 0) ? 16u : 0u;
        const uint8_t* const g = (idx >= 0) ? kv_row_ptr(p, idx) : p.kv_base;

        const uint32_t sw8 = c8 ^ (r & 7u);
        cp_async_cg_16(&smem.kv_v[st][d_tile][r][sw8 * 16u], g + g_v_off, src_bytes);
        if (lane < 4u) {
          const uint32_t sw4 = lane ^ ((r >> 1) & 3u);
          cp_async_cg_16(&smem.kv_pe[st][r][sw4 * 16u], g + g_pe_off, src_bytes);
        }
      }
      cp_async_commit();
    };

    if (num_chunks == 1u) {
      issue_stage(0u, 0u);
      cp_async_wait_group<0>();
      mbar_arrive(&smem.mbar_kv_full[0]);
    } else {
      // Prologue: launch chunks 0 & 1 together, arrive stage 0 early for QK(0), then stage 1 BEFORE PV(0)!
      issue_stage(0u, 0u);
      issue_stage(1u, 1u);
      cp_async_wait_group<1>();
      mbar_arrive(&smem.mbar_kv_full[0]);
      cp_async_wait_group<0>();
      mbar_arrive(&smem.mbar_kv_full[1]);

      // Steady state: chunk c loads into freed stage (c & 1) 100% concurrently with QK(c-1)+Softmax(c-1)+PV(c-1)!
      for (uint32_t c = 2u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t par = (c >> 1) & 1u;
        mbar_wait_cta(&smem.mbar_kv_empty[st], par ^ 1u);
        issue_stage(st, c);
        cp_async_wait_group<0>();
        mbar_arrive(&smem.mbar_kv_full[st]);
      }
    }
  } else {
    // =========================================================================
    // ROLE 3: Control Warp Group (32 regs/t):
    //   - warp kTmaWarp: 3D TMA loader for Q[kN, 576] (runs on dedicated TMA engine in parallel w/ KV!)
    //   - warp kMmaWarp: MMA Issuer (1 elected thread, M=128 N=kN FP8 QK + MNxMN PV)
    // =========================================================================
    setmaxnreg_dec<kMmaRegs>();
    if (warp == kTmaWarp) {
      if (elect_one()) {
        mbar_arrive_expect_tx(&smem.mbar_q_ready, kN * kHeadDim);
#pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
          tma_load_3d(&smem.q_v[d], &q_v_tmap, int32_t(d * 128u), int32_t(h_base), int32_t(t_idx),
                      &smem.mbar_q_ready);
        }
        tma_load_3d(&smem.q_pe, &q_pe_tmap, 512, int32_t(h_base), int32_t(t_idx), &smem.mbar_q_ready);
      }
    } else if (warp == kMmaWarp && elect_one()) {
      constexpr uint32_t idesc_qk = make_fp8_idesc(128u, kN, false, false);
      constexpr uint32_t idesc_pv = make_fp8_idesc(128u, kN, true, true);
      const uint32_t tmem_s = tmem_base + 4u * kN;

      const uint32_t q_v_addr[4] = {
          to_shared(smem.q_v[0]),
          to_shared(smem.q_v[1]),
          to_shared(smem.q_v[2]),
          to_shared(smem.q_v[3]),
      };
      const uint32_t q_pe_addr = to_shared(smem.q_pe);
      const uint32_t pt_addr = to_shared(smem.pt);

      auto issue_qk = [&](uint32_t st) {
#pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
          const uint32_t kv_d = to_shared(smem.kv_v[st][d]);
          const uint32_t q_d = q_v_addr[d];
#pragma unroll
          for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            const uint64_t da = make_mma_desc(kv_d + k32 * 32u, 0u, 1024u, 2u);
            const uint64_t db = make_mma_desc(q_d + k32 * 32u, 0u, 1024u, 2u);
            tc_mma_fp8(tmem_s, da, db, idesc_qk, (d == 0u && k32 == 0u) ? 0u : 1u);
          }
        }
        const uint32_t kv_pe_st = to_shared(smem.kv_pe[st]);
#pragma unroll
        for (uint32_t k32 = 0u; k32 < 2u; ++k32) {
          const uint64_t da = make_mma_desc(kv_pe_st + k32 * 32u, 0u, 512u, 4u);
          const uint64_t db = make_mma_desc(q_pe_addr + k32 * 32u, 0u, 512u, 4u);
          tc_mma_fp8(tmem_s, da, db, idesc_qk, 1u);
        }
        tc_commit(&smem.mbar_qk_done);
      };

      // Wait once for Q[kN, 576] (loaded in parallel with KV chunk 0+1!)
      mbar_wait_cta(&smem.mbar_q_ready, 0u);
      tc_fence_after();

      // Main loop: QK(c) -> PV(c) immediately frees kv_empty[st] so Producer keeps 2 full chunks in flight!
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        const uint32_t par_c = c & 1u;

        mbar_wait_cta(&smem.mbar_kv_full[st], kv_par);
        tc_fence_after();
        issue_qk(st);

        mbar_wait_cta(&smem.mbar_p_ready, par_c);
        tc_fence_after();

#pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
          const uint32_t kv_d = to_shared(smem.kv_v[st][d]);
          const uint32_t tmem_o = tmem_base + d * kN;
#pragma unroll
          for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            const uint64_t da = make_mma_desc(kv_d + k32 * 4096u, 16384u, 1024u, 2u);
            const uint64_t db = make_mma_desc(pt_addr + k32 * 4096u, 16384u, 1024u, 2u);
            tc_mma_fp8(tmem_o, da, db, idesc_pv, (c == 0u && k32 == 0u) ? 0u : 1u);
          }
        }
        tc_commit(&smem.mbar_kv_empty[st]);
        if (c + 1u == num_chunks) {
          tc_commit(&smem.mbar_pv_done);
        }
      }
    }
  }

  __syncthreads();
  if (warp == kMmaWarp) {
    tmem_dealloc(tmem_base, kTmemCols);
  }
#else
  (void)p;
  (void)q_v_tmap;
  (void)q_pe_tmap;
#endif
}

// ---------------------------------------------------------------------------
// Split-KV Combine Kernel (Normalized BF16 partial_out, 2 heads/CTA, 128-bit LDG.128!)
//   Grid: ((T * H + 1) / 2, 1, 1), Block: 128 threads (64t/head, 8 BF16/thread = 512)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
sparse_mla_fp8_combine_kernel(const SparseMlaFp8Params p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  __shared__ float s_w[2][kMaxSplits];
  __shared__ float s_m_max[2];
  __shared__ float s_total_l[2];

  const uint32_t tid = threadIdx.x;
  const uint32_t sub = tid >> 6;        // 0 or 1 (2 heads per CTA!)
  const uint32_t lane64 = tid & 63u;    // 0..63 (8 contiguous BF16 cols/thread = 512)
  const uint32_t row_th = blockIdx.x * 2u + sub;
  const uint32_t total_rows = p.T * p.H;
  const uint32_t S = p.num_splits;

  pdl_wait_primary();

  const bool valid_row = (row_th < total_rows);
  const int64_t base_th = int64_t(row_th) * int64_t(S);

  // First 32 threads of each 64-thread sub-group reduce m_s and w_s = exp2(m_s - m_max) * l_s
  if (valid_row && lane64 < 32u) {
    const float m0 = (lane64 < S) ? p.partial_m[base_th + int64_t(lane64)] : -INFINITY;
    const float l0 = (lane64 < S) ? p.partial_l[base_th + int64_t(lane64)] : 0.0f;
    const float m1 = (lane64 + 32u < S) ? p.partial_m[base_th + int64_t(lane64 + 32u)] : -INFINITY;
    const float l1 = (lane64 + 32u < S) ? p.partial_l[base_th + int64_t(lane64 + 32u)] : 0.0f;
    const float m = redux_max_f32(fmaxf(m0, m1));
    const float w0 = (lane64 < S && m0 > -INFINITY) ? (fast_exp2(m0 - m) * l0) : 0.0f;
    const float w1 = (lane64 + 32u < S && m1 > -INFINITY) ? (fast_exp2(m1 - m) * l1) : 0.0f;
    if (lane64 < S) s_w[sub][lane64] = w0;
    if (lane64 + 32u < S) s_w[sub][lane64 + 32u] = w1;
    float total_l = w0 + w1;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
      total_l += __shfl_xor_sync(0xFFFFFFFFu, total_l, static_cast<int>(off));
    }
    if (lane64 == 0u) {
      s_m_max[sub] = m;
      s_total_l[sub] = total_l;
    }
  }
  __syncthreads();

  if (valid_row) {
    const uint32_t t_idx = row_th / p.H;
    const uint32_t h_idx = row_th - t_idx * p.H;
    const float total_l = s_total_l[sub];
    const uint32_t col = lane64 * 8u;
    __nv_bfloat16* const out_row =
        p.out + int64_t(t_idx) * p.out_stride_t + int64_t(h_idx) * p.out_stride_h;

    if (total_l > 0.0f) {
      float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t s = 0u; s < S; ++s) {
        const float w = s_w[sub][s];
        if (w > 0.0f) {
          const uint4 raw = *reinterpret_cast<const uint4*>(
              p.partial_out + (base_th + int64_t(s)) * int64_t(kLatentDim) + col);
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const float2 f2 = __bfloat1622float2(b2[i]);
            a[2u * i + 0u] += w * f2.x;
            a[2u * i + 1u] += w * f2.y;
          }
        }
      }
      const float inv_l = 1.0f / total_l;
      *reinterpret_cast<uint2*>(out_row + col) = make_uint2(
          pack_f32x2_to_bf16x2(a[0] * inv_l, a[1] * inv_l),
          pack_f32x2_to_bf16x2(a[2] * inv_l, a[3] * inv_l));
      *reinterpret_cast<uint2*>(out_row + col + 4u) = make_uint2(
          pack_f32x2_to_bf16x2(a[4] * inv_l, a[5] * inv_l),
          pack_f32x2_to_bf16x2(a[6] * inv_l, a[7] * inv_l));
    } else {
      *reinterpret_cast<uint2*>(out_row + col) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(out_row + col + 4u) = make_uint2(0u, 0u);
    }

    if (p.return_lse != 0u && lane64 == 0u) {
      const float lse_val =
          (total_l > 0.0f) ? ((s_m_max[sub] - kLog2PScale + log2f(total_l)) * kLn2) : -INFINITY;
      p.out_lse[int64_t(t_idx) * p.lse_stride_t + int64_t(h_idx)] = lse_val;
    }
  }

  pdl_trigger_secondary();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & TVM-FFI Entrypoint (`RunSparseMlaFwdFp8`)
// ---------------------------------------------------------------------------

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cache[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t val = cache[dev_id].load(std::memory_order_acquire);
    if (val != 0u) return val;
    int sm_count = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
    val = static_cast<uint32_t>(sm_count);
    cache[dev_id].store(val, std::memory_order_release);
    return val;
  }
  int sm_count = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm_count);
}

template <uint32_t kN, bool kSplitKV>
inline void ensure_smem_configured(int dev_id, uint32_t smem_bytes) {
  static std::atomic<uint8_t> done[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (done[dev_id].load(std::memory_order_acquire) != 0u) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      sparse_mla_fp8_kernel<kN, kSplitKV>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kN, bool kSplitKV>
inline void launch_fp8_impl(
    const SparseMlaFp8Params& p,
    const CUtensorMap& q_v_tmap,
    const CUtensorMap& q_pe_tmap,
    int dev_id,
    cudaStream_t stream) {
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(SparseMlaFp8Smem<kN>));
  ensure_smem_configured<kN, kSplitKV>(dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.T * p.num_h_blocks, kSplitKV ? p.num_splits : 1u, 1u);
  cfg.blockDim = dim3(kFp8BlockThreads<kN>, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, sparse_mla_fp8_kernel<kN, kSplitKV>, p, q_v_tmap, q_pe_tmap));

  if constexpr (kSplitKV) {
    cudaLaunchConfig_t cmb_cfg{};
    cmb_cfg.gridDim = dim3((p.T * p.H + 1u) / 2u, 1u, 1u);
    cmb_cfg.blockDim = dim3(128u, 1u, 1u);
    cmb_cfg.dynamicSmemBytes = 0;
    cmb_cfg.stream = stream;
    cmb_cfg.attrs = &pdl_attr;
    cmb_cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cmb_cfg, sparse_mla_fp8_combine_kernel, p));
  }
}

template <uint32_t kN>
inline void dispatch_fp8_split(
    const SparseMlaFp8Params& p,
    const CUtensorMap& q_v_tmap,
    const CUtensorMap& q_pe_tmap,
    int dev_id,
    cudaStream_t stream) {
  if (p.num_splits > 1u) {
    launch_fp8_impl<kN, true>(p, q_v_tmap, q_pe_tmap, dev_id, stream);
  } else {
    launch_fp8_impl<kN, false>(p, q_v_tmap, q_pe_tmap, dev_id, stream);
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

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}

inline uint32_t compute_pow2_shift(uint32_t x) {
  if (x == 0u || (x & (x - 1u)) != 0u) return 0xFFFFFFFFu;
  uint32_t s = 0u;
  while ((x >> s) > 1u) ++s;
  return s;
}

void RunSparseMlaFwdFp8(
    tvm::ffi::TensorView q_u8,
    tvm::ffi::TensorView kv_u8,
    tvm::ffi::TensorView physical_topk,
    tvm::ffi::TensorView valid_counts,
    tvm::ffi::TensorView q_scale_t,
    tvm::ffi::TensorView k_scale_t,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    double q_scale_val,
    double k_scale_val,
    int32_t block_stride_rows,
    int32_t has_valid_counts,
    int32_t use_q_scale_tensor,
    int32_t use_k_scale_tensor,
    int32_t return_lse) {
  TVM_FFI_ICHECK_EQ(q_u8.device().device_type, kDLCUDA);
  const int dev_id = q_u8.device().device_id;

  TVM_FFI_ICHECK_EQ(q_u8.ndim(), 3);
  TVM_FFI_ICHECK(is_u8(q_u8));
  TVM_FFI_ICHECK_EQ(q_u8.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(q_u8.stride(2), 1);
  const int64_t T64 = q_u8.size(0);
  const int64_t H64 = q_u8.size(1);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(H64, 1);

  TVM_FFI_ICHECK_EQ(kv_u8.ndim(), 3);
  TVM_FFI_ICHECK(is_u8(kv_u8));
  TVM_FFI_ICHECK_GE(kv_u8.size(0), 1);
  TVM_FFI_ICHECK_GE(kv_u8.size(1), 1);
  TVM_FFI_ICHECK_EQ(kv_u8.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(kv_u8.stride(2), 1);
  TVM_FFI_ICHECK_GE(kv_u8.stride(1), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_GT(block_stride_rows, 0);

  TVM_FFI_ICHECK_EQ(physical_topk.ndim(), 2);
  TVM_FFI_ICHECK(is_i32(physical_topk) && physical_topk.stride(1) == 1);
  TVM_FFI_ICHECK_EQ(physical_topk.size(0), T64);
  const int64_t K64 = physical_topk.size(1);
  TVM_FFI_ICHECK_GE(K64, 1);

  if (has_valid_counts != 0) {
    TVM_FFI_ICHECK_EQ(valid_counts.ndim(), 1);
    TVM_FFI_ICHECK(is_i32(valid_counts) && valid_counts.IsContiguous());
    TVM_FFI_ICHECK_EQ(valid_counts.size(0), T64);
  }
  if (use_q_scale_tensor != 0) {
    TVM_FFI_ICHECK(is_fp32(q_scale_t) && q_scale_t.numel() == 1);
  }
  if (use_k_scale_tensor != 0) {
    TVM_FFI_ICHECK(is_fp32(k_scale_t) && k_scale_t.numel() == 1);
  }

  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK(is_bf16(out) && out.stride(2) == 1);
  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kLatentDim));

  if (return_lse != 0) {
    TVM_FFI_ICHECK_EQ(out_lse.ndim(), 2);
    TVM_FFI_ICHECK(is_fp32(out_lse) && out_lse.stride(1) == 1);
    TVM_FFI_ICHECK_EQ(out_lse.size(0), T64);
    TVM_FFI_ICHECK_EQ(out_lse.size(1), H64);
  }

  TVM_FFI_ICHECK_EQ(workspace_u8.ndim(), 1);
  TVM_FFI_ICHECK(is_u8(workspace_u8) && workspace_u8.IsContiguous());

  if (T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q_u8.data_ptr()) & 15u, 0u);
  if (H64 > 1) TVM_FFI_ICHECK_EQ(q_u8.stride(1) & 15, 0);
  if (T64 > 1) TVM_FFI_ICHECK_EQ(q_u8.stride(0) & 15, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(kv_u8.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(kv_u8.stride(0) & 15, 0);
  TVM_FFI_ICHECK_EQ(kv_u8.stride(1) & 15, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u, 0u);
  if (H64 > 1) TVM_FFI_ICHECK_EQ(out.stride(1) & 3, 0);
  if (T64 > 1) TVM_FFI_ICHECK_EQ(out.stride(0) & 3, 0);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  const uint32_t T = static_cast<uint32_t>(T64);
  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t K = static_cast<uint32_t>(K64);
  const uint32_t bsr = static_cast<uint32_t>(block_stride_rows);

  const uint32_t bh = select_head_tile(H);
  const uint32_t num_h_blocks = (H + bh - 1u) / bh;
  const uint32_t num_splits = select_num_splits(T, H, K, sm_count);

  const WorkspaceLayout ws_layout = compute_workspace_layout(T, H, num_splits);
  __nv_bfloat16* partial_out = nullptr;
  float* partial_m = nullptr;
  float* partial_l = nullptr;
  if (num_splits > 1u) {
    const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t ws_aligned = (ws_addr + 255ull) & ~255ull;
    const uint64_t align_pad = static_cast<uint64_t>(ws_aligned - ws_addr);
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), align_pad + ws_layout.total_bytes)
        << "sparse_mla_fwd_fp8 workspace_u8 too small";
    uint8_t* ws = reinterpret_cast<uint8_t*>(ws_aligned);
    partial_out = reinterpret_cast<__nv_bfloat16*>(ws + ws_layout.partial_out_off);
    partial_m = reinterpret_cast<float*>(ws + ws_layout.partial_m_off);
    partial_l = reinterpret_cast<float*>(ws + ws_layout.partial_l_off);
  }

  SparseMlaFp8Params p{};
  p.kv_base = static_cast<const uint8_t*>(kv_u8.data_ptr());
  p.physical_topk = static_cast<const int32_t*>(physical_topk.data_ptr());
  p.valid_counts = (has_valid_counts != 0) ? static_cast<const int32_t*>(valid_counts.data_ptr()) : nullptr;
  p.q_scale_ptr = (use_q_scale_tensor != 0) ? static_cast<const float*>(q_scale_t.data_ptr()) : nullptr;
  p.k_scale_ptr = (use_k_scale_tensor != 0) ? static_cast<const float*>(k_scale_t.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.out_lse = (return_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  p.partial_out = partial_out;
  p.partial_m = partial_m;
  p.partial_l = partial_l;

  p.kv_block_stride_bytes = kv_u8.stride(0);
  p.kv_tok_stride_bytes = kv_u8.stride(1);
  p.topk_stride_t = physical_topk.stride(0);
  p.out_stride_t = out.stride(0);
  p.out_stride_h = out.stride(1);
  p.lse_stride_t = (return_lse != 0) ? out_lse.stride(0) : 0;

  p.T = T;
  p.H = H;
  p.K_topk = K;
  p.num_h_blocks = num_h_blocks;
  p.num_splits = num_splits;
  p.block_stride_rows = bsr;
  p.bsr_shift = compute_pow2_shift(bsr);
  p.linear_kv = (kv_u8.stride(0) == int64_t(bsr) * kv_u8.stride(1)) ? 1u : 0u;
  p.has_valid_counts = (has_valid_counts != 0) ? 1u : 0u;
  p.use_q_scale_tensor = (use_q_scale_tensor != 0) ? 1u : 0u;
  p.use_k_scale_tensor = (use_k_scale_tensor != 0) ? 1u : 0u;
  p.return_lse = (return_lse != 0) ? 1u : 0u;

  p.sm_scale = static_cast<float>(sm_scale);
  p.q_scale_val = static_cast<float>(q_scale_val);
  p.k_scale_val = static_cast<float>(k_scale_val);

  CUtensorMap q_v_tmap{};
  CUtensorMap q_pe_tmap{};
  {
    const uint64_t gdim[3] = {static_cast<uint64_t>(kHeadDim), static_cast<uint64_t>(H64), static_cast<uint64_t>(T64)};
    const uint64_t q_str_h = (H64 > 1) ? static_cast<uint64_t>(q_u8.stride(1)) : static_cast<uint64_t>(kHeadDim);
    const uint64_t q_str_t = (T64 > 1) ? static_cast<uint64_t>(q_u8.stride(0)) : (static_cast<uint64_t>(H64) * q_str_h);
    const uint64_t gstr[2] = {q_str_h, q_str_t};
    const uint32_t bdim_v[3] = {128u, bh, 1u};
    const uint32_t bdim_pe[3] = {64u, bh, 1u};
    const uint32_t estr[3] = {1u, 1u, 1u};
    CUresult r0 = cuTensorMapEncodeTiled(
        &q_v_tmap,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3,
        const_cast<void*>(q_u8.data_ptr()),
        gdim,
        gstr,
        bdim_v,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TVM_FFI_ICHECK_EQ(r0, CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed for sparse_mla_fwd_fp8 Q_v";
    CUresult r1 = cuTensorMapEncodeTiled(
        &q_pe_tmap,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3,
        const_cast<void*>(q_u8.data_ptr()),
        gdim,
        gstr,
        bdim_pe,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TVM_FFI_ICHECK_EQ(r1, CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed for sparse_mla_fwd_fp8 Q_pe";
  }

  switch (bh) {
    case 16u: dispatch_fp8_split<16u>(p, q_v_tmap, q_pe_tmap, dev_id, stream); break;
    case 32u: dispatch_fp8_split<32u>(p, q_v_tmap, q_pe_tmap, dev_id, stream); break;
    case 48u: dispatch_fp8_split<48u>(p, q_v_tmap, q_pe_tmap, dev_id, stream); break;
    case 64u: dispatch_fp8_split<64u>(p, q_v_tmap, q_pe_tmap, dev_id, stream); break;
    default:  dispatch_fp8_split<96u>(p, q_v_tmap, q_pe_tmap, dev_id, stream); break;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSparseMlaFwdFp8);
