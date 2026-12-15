// Blackwell SM100/SM103 Sparse MLA Forward Core — `fp8_ds_mla` (656 B/tok).
//
// Exact `fp8_ds_mla` 656-byte/token physical cache layout:
//   - Bytes   0..511 : 512 x float8_e4m3fn quantized NoPE latent (4 tiles of 128 elements)
//   - Bytes 512..527 :   4 x float32 per-128-tile dequantization scales (s0, s1, s2, s3)
//   - Bytes 528..655 :  64 x bfloat16 unquantized RoPE (k_pe)
//
// Microarchitecture (zero shape whitelists, native H=96 zero head-padding, 100% CUDA Graph safe):
//   - Transposed tcgen05 geometry (Keys / Latent-D on M=128, Heads on N=kN in {16, 32, 48, 64, 96}):
//       * Native H=96 runs as 1 CTA with N=96 -> ZERO head padding, ZERO _V_SPLITS=2, 1x HBM KV load!
//   - Persistent 5-Warp-Group (640t for kN in {32, 64, 96}; 4-WG/512t for kN in {16, 48}) SM103 tcgen05 kernel:
//       * 5-Slice BF16 KV_V Ring Buffer (5 x 32 KiB = 160 KiB) + SW64 P^T union SW128 KV_PE (24 KiB)
//         + 3-Stage 64-dim SW128 3D TMA Q (36 KiB, L2::evict_last + L2_256B): overlaps QK_head(c+1, d=0)
//         with Softmax(c), overlaps KV_V Producer+Dequant(c+1, d=1..3) with PV(c), and overlaps
//         QK(tok+1, 0) with Epilogue(tok)!
//       * Softmax/Epilogue (2 WGs, 256t @ 168 regs/t): Fast-path lazy-max Online Softmax (kLazyMargin=8.0
//         -> 1-instr bar.red.or.pred skips 48x CREDUX + m_warp + m_run on ~98%+ of chunks; 5x-fewer-SHFL
//         reduce-scatter l_acc) + Zero-SMEM direct register-to-GMEM STG.32 Epilogue.
//       * Interleaved In-Place cp.async.cg + Dequant Producer (2 WGs, 8 warps = 256t @ 40 regs/t):
//         2-deep wait_group<1>() cp.async.cg.L2::128B (32 KiB in flight) + direct-register ld.global.cg.L2::128B
//         scales (zero SMEM scale traffic) + async topk[c+1] prefetch + 2-step batched LDS.128 ->
//         cvt.rn.bf16x2.e4m3x2 + mul.rn.bf16x2 -> zero-bank-conflict SW128 STS.128! ZERO raw_kv SMEM!
//       * Control WG (1 WG @ 64 regs/t):
//           - Warp 0 (kMmaWarp, 1 elected thread): Overlapped 5-slice ring tcgen05.mma.kind::f16 QK & PV issuer.
//           - Warp 1 (kTmaWarp, 1 elected thread): Continuous 3-stage 3D TMA Q streamer (L2::evict_last).
//           - Warps 2-3 (kPeWarp0..1, 64t): Dedicated cp.async.cg.L2::128B KV_PE Producer (zero ALU).
//   - Unified Surgical Tail-Split Persistent Split-KV + persistent 4x-MLP PDL-chained combine kernel.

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
constexpr uint32_t kDsRowBytes = 656u;                // 512B FP8 + 16B 4xFP32 scales + 128B BF16 k_pe
constexpr uint32_t kChunk = 128u;                     // 128 keys/chunk -> full M=128 N=kN tcgen05!
constexpr uint32_t kVSlots = 5u;                      // 5 x 32 KiB SW128 BF16 V-slice ring (160 KiB)
constexpr uint32_t kQSlots = 3u;                      // 3 x 12 KiB SW128 64-dim TMA Q ring (36 KiB for kN=96)
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kProdWarps = 8u;                   // 2 Producer WGs (256t @ 40 regs/t, ZERO spills!)
constexpr uint32_t kProdThreads = kProdWarps * 32u;   // 256 threads

template <uint32_t kN>
constexpr uint32_t kDsSoftWGs = (kN % 32u == 0u) ? 2u : 1u;

// Full warp-group (128t) granularity for hardware setmaxnreg: Soft WGs + 2 Prod WGs + 1 Control WG.
template <uint32_t kN>
constexpr uint32_t kDsBlockThreads = (kDsSoftWGs<kN> + 2u + 1u) * 128u;

constexpr double kLog2ED = 1.4426950408889634074;
[[maybe_unused]] constexpr float kLn2 = 0.69314718055994530942f;
// Exact delayed-rescale threshold in log2 units (exp2(8.0) = 256.0 << BF16 max 3.38e38).
[[maybe_unused]] constexpr float kLazyMargin = 8.0f;

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

__host__ __device__ constexpr uint32_t next_pow2_tmem(uint32_t x) {
  uint32_t p = 32u;
  while (p < x) p <<= 1;
  return p;
}

// Deterministic host schedule matching Python `sparse_mla_fp8_ds_split_config` (100% CUDA Graph safe).
inline uint32_t select_head_tile(uint32_t H) {
  if (H <= 16u) return 16u;
  if (H <= 32u) return 32u;
  if (H <= 48u || (H % 48u == 0u && H % 96u != 0u)) return 48u;
  if (H <= 64u || (H % 64u == 0u && H % 96u != 0u)) return 64u;
  if (H <= 96u || (H % 96u == 0u)) return 96u;
  return 64u;
}

__host__ __device__ __forceinline__ uint32_t cta_chunk_start(uint32_t b, uint32_t q, uint32_t r) {
  return b * q + ((b < r) ? b : r);
}

__host__ __device__ __forceinline__ uint32_t owner_cta(uint32_t x, uint32_t q, uint32_t r) {
  const uint32_t split_pt = r * (q + 1u);
  if (x < split_pt) {
    return x / (q + 1u);
  }
  return r + (x - split_pt) / q;
}

struct SplitSchedule {
  uint32_t bh;
  uint32_t num_h_blocks;
  uint32_t max_chunks;
  uint32_t full_waves;
  uint32_t full_tasks;
  uint32_t rem_tasks;
  uint32_t grid_ctas;
  uint32_t tail_ctas;
  uint32_t tail_mode;  // 0=unsplit, 1=chunk-partitioned tail (1-2 segs/SM), 2=per-task dedicated SMs (1 seg/SM)
  uint32_t tail_q;     // Way 2: q_sm; Way 1: q_chunk
  uint32_t tail_r;     // Way 2: r_sm; Way 1: r_chunk
  uint32_t num_slots;  // tail_ctas + rem_tasks - 1 (unified injective slot = blockIdx.x + rel_k!)
  bool use_split;
};

inline SplitSchedule compute_split_schedule(uint32_t T, uint32_t H, uint32_t K_topk, uint32_t sm_count) {
  SplitSchedule s{};
  s.bh = select_head_tile(H);
  s.num_h_blocks = (H + s.bh - 1u) / s.bh;
  s.max_chunks = (K_topk + kChunk - 1u) / kChunk;
  const uint64_t total_tasks = uint64_t(T) * uint64_t(s.num_h_blocks);
  if (total_tasks == 0ull || s.max_chunks <= 1u) {
    return s;
  }
  const uint64_t full_waves = total_tasks / sm_count;
  const uint32_t rem_tasks = static_cast<uint32_t>(total_tasks - full_waves * sm_count);
  if (rem_tasks == 0u || full_waves > 0xFFFFFFFFull) {
    return s;
  }
  const uint64_t W_tail64 = uint64_t(rem_tasks) * uint64_t(s.max_chunks);
  if (W_tail64 > 0xFFFFFFFFull) {
    return s;
  }
  const uint32_t W_tail = static_cast<uint32_t>(W_tail64);
  const uint32_t G_tail = (W_tail < sm_count) ? W_tail : sm_count;
  uint32_t tail_mode = 0u;
  uint32_t tail_q = 0u;
  uint32_t tail_r = 0u;
  uint32_t tail_max_chunks = s.max_chunks;
  uint64_t min_saved = 2ull;
  if (uint64_t(rem_tasks) * 2ull <= uint64_t(sm_count)) {
    tail_mode = 2u;
    tail_q = G_tail / rem_tasks;
    tail_r = G_tail % rem_tasks;
    tail_max_chunks = (s.max_chunks + tail_q - 1u) / tail_q;
    min_saved = 2ull;
  } else {
    tail_mode = 1u;
    tail_q = W_tail / G_tail;
    tail_r = W_tail % G_tail;
    tail_max_chunks = (W_tail + G_tail - 1u) / G_tail;
    min_saved = 3ull;
  }
  if (tail_max_chunks >= s.max_chunks) {
    return s;
  }
  const uint64_t nosplit_chunks = (full_waves + 1ull) * uint64_t(s.max_chunks);
  const uint64_t saved = uint64_t(s.max_chunks - tail_max_chunks);
  if (saved < min_saved || saved * 16ull < nosplit_chunks) {
    return s;
  }
  s.use_split = true;
  s.full_waves = static_cast<uint32_t>(full_waves);
  s.full_tasks = static_cast<uint32_t>(full_waves * sm_count);
  s.rem_tasks = rem_tasks;
  s.tail_ctas = G_tail;
  s.grid_ctas = (full_waves > 0ull) ? sm_count : G_tail;
  s.tail_mode = tail_mode;
  s.tail_q = tail_q;
  s.tail_r = tail_r;
  s.num_slots = G_tail + rem_tasks - 1u;
  return s;
}

struct WorkspaceLayout {
  uint64_t partial_out_off;
  uint64_t partial_m_off;
  uint64_t partial_l_off;
  uint64_t total_bytes;
};

inline WorkspaceLayout compute_workspace_layout(const SplitSchedule& s) {
  WorkspaceLayout l{};
  if (!s.use_split || s.num_slots == 0u) {
    return l;
  }
  const uint64_t rows = uint64_t(s.num_slots) * uint64_t(s.bh);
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

struct SparseMlaDsParams {
  const uint8_t* kv_base;           // [num_blocks, block_size, 656] uint8
  const int32_t* physical_topk;     // [T, K_topk] int32
  const int32_t* valid_counts;      // [T] int32 or nullptr
  __nv_bfloat16* out;               // [T, H, 512] BF16
  float* out_lse;                   // [T, H] FP32 or nullptr
  __nv_bfloat16* partial_out;       // [num_slots, bh, 512] normalized BF16 (when use_split)
  float* partial_m;                 // [num_slots, bh] FP32 (when use_split)
  float* partial_l;                 // [num_slots, bh] FP32 (when use_split)

  int64_t kv_block_stride_bytes;
  int64_t topk_stride_t;
  int64_t out_stride_t;
  int64_t out_stride_h;
  int64_t lse_stride_t;
  int64_t lse_stride_h;

  uint32_t T;
  uint32_t H;
  uint32_t K_topk;
  uint32_t bh;
  uint32_t num_h_blocks;
  uint32_t max_chunks;
  uint32_t full_waves;
  uint32_t full_tasks;
  uint32_t rem_tasks;
  uint32_t split_grid_ctas;
  uint32_t tail_ctas;
  uint32_t tail_mode;
  uint32_t tail_q;
  uint32_t tail_r;
  uint32_t block_stride_rows;
  uint32_t bsr_shift;               // log2(block_stride_rows) if power-of-2, else 0xFFFFFFFFu
  uint32_t linear_kv;               // 1 if kv_block_stride_bytes == block_stride_rows * 656
  uint32_t has_valid_counts;
  uint32_t return_lse;

  float sm_scale_log2;              // sm_scale * log2(e)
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

__device__ __forceinline__ uint32_t bar_red_or_wg(uint32_t wg, uint32_t pred_u32) {
  uint32_t out;
  if (wg == 0u) {
    asm volatile(
        "{\n\t"
        ".reg .pred pin, pout;\n\t"
        "setp.ne.u32 pin, %1, 0;\n\t"
        "bar.red.or.pred pout, 1, 128, pin;\n\t"
        "selp.u32 %0, 1, 0, pout;\n\t"
        "}"
        : "=r"(out)
        : "r"(pred_u32)
        : "memory");
  } else {
    asm volatile(
        "{\n\t"
        ".reg .pred pin, pout;\n\t"
        "setp.ne.u32 pin, %1, 0;\n\t"
        "bar.red.or.pred pout, 2, 128, pin;\n\t"
        "selp.u32 %0, 1, 0, pout;\n\t"
        "}"
        : "=r"(out)
        : "r"(pred_u32)
        : "memory");
  }
  return out;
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

__device__ __forceinline__ uint64_t make_l2_evict_last_hint() {
  uint64_t hint;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hint));
  return hint;
}

__device__ __forceinline__ void tma_load_3d_hint(
    void* smem_dst, const CUtensorMap* desc, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6;"
      ::"r"(to_shared(smem_dst)), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar)), "l"(hint)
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

__device__ __forceinline__ constexpr uint32_t make_bf16_idesc(
    uint32_t M, uint32_t N, bool a_mn_major, bool b_mn_major) {
  return (1u << 4) | (1u << 7) | (1u << 10) |
         (a_mn_major ? (1u << 15) : 0u) | (b_mn_major ? (1u << 16) : 0u) |
         ((N >> 3) << 17) | ((M >> 4) << 24);
}

__device__ __forceinline__ void tc_mma_bf16(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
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

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ uint32_t cvt_mul_fp8x2_bf16x2(uint16_t fp8x2, uint32_t sc_bf2) {
  uint32_t bf2, out;
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(fp8x2));
#else
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
  float lo, hi;
  asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(static_cast<uint16_t>(h2 & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(static_cast<uint16_t>(h2 >> 16)));
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf2) : "f"(lo), "f"(hi));
#endif
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(bf2), "r"(sc_bf2));
  return out;
}

__device__ __forceinline__ uint4 dequant_fp8x8_to_bf16x8(uint32_t w0, uint32_t w1, uint32_t sc_bf2) {
  return make_uint4(
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(w0 & 0xFFFFu), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(w0 >> 16), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(w1 & 0xFFFFu), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(w1 >> 16), sc_bf2));
}

__device__ __forceinline__ uint32_t bcast_bf16_lo(uint32_t bf2) {
  return __byte_perm(bf2, bf2, 0x1010u);
}

__device__ __forceinline__ uint32_t bcast_bf16_hi(uint32_t bf2) {
  return __byte_perm(bf2, bf2, 0x3232u);
}

__device__ __forceinline__ float4 ld_global_cg_f4(const void* src) {
  float4 v;
  asm volatile("ld.global.cg.L2::128B.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(src));
  return v;
}

__device__ __forceinline__ void st_global_cs_u32(void* dst, uint32_t val) {
  asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 ld_global_cs_v4(const void* src) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

__device__ __forceinline__ const uint8_t* ds_kv_row_ptr(const SparseMlaDsParams& p, int32_t idx) {
  if (p.linear_kv != 0u) {
    return p.kv_base + int64_t(idx) * int64_t(kDsRowBytes);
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
  return p.kv_base + int64_t(blk) * p.kv_block_stride_bytes + int64_t(off) * int64_t(kDsRowBytes);
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Shared Memory Layout (5-Slice BF16 KV_V Ring + SW64 P^T/KV_PE Union + 3-Slot TMA Q)
//   kN=96: 160 + 24 + 36 + 2.875 = 222.875 KiB <= 227 KiB!
// ---------------------------------------------------------------------------

template <uint32_t kN>
struct alignas(128) SparseMlaDsSmem {
  static constexpr uint32_t kPtTiles = (kN + 31u) / 32u;
  alignas(128) __nv_bfloat16 kv_v[kVSlots][2][kChunk][64];  // 163,840 B (5 x 32 KiB SW128 V-slice ring!)
  union alignas(128) {
    __nv_bfloat16 pt[kPtTiles][kChunk][32];                 //  24,576 B (kN=96, SW64 exact!)
    __nv_bfloat16 kv_pe[kChunk][64];                        //  16,384 B (SW128, live during QK tail)
  } pe_pt;
  alignas(128) __nv_bfloat16 q_tile[kQSlots][kN][64];       //  36,864 B (3 x 12 KiB SW128 Q ring)
  alignas(16) float m_warp[4][kN];                          //   1,536 B (reused for final l_acc reduction)
  alignas(16) float bias_wg[kN];                            //     384 B (reused for final l_run in Epilogue)
  alignas(16) float thresh_wg[kN];                          //     384 B (reused for final m_run in Epilogue)
  alignas(16) float alpha[kN];                              //     384 B (epilogue inv_l)
  alignas(8) uint64_t mbar_v_full[kVSlots];
  alignas(8) uint64_t mbar_v_empty[kVSlots];
  alignas(8) uint64_t mbar_pe_full;
  alignas(8) uint64_t mbar_pe_empty;
  alignas(8) uint64_t mbar_q_full[kQSlots];
  alignas(8) uint64_t mbar_q_empty[kQSlots];
  alignas(8) uint64_t mbar_qk_done;
  alignas(8) uint64_t mbar_s_free;
  alignas(8) uint64_t mbar_p_ready;
  alignas(8) uint64_t mbar_pv_done;
  alignas(4) uint32_t tmem_base;
  alignas(4) uint32_t num_tail_segs;
  alignas(4) uint32_t tail_t_idx[2];
  alignas(4) uint32_t tail_h_base[2];
  alignas(4) uint32_t tail_start[2];
  alignas(4) uint32_t tail_end[2];
  alignas(4) uint32_t tail_chunks[2];
  alignas(4) uint32_t tail_slot[2];
};

static_assert(sizeof(SparseMlaDsSmem<16>) <= kSmemBudget, "FP8-DS kN=16 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaDsSmem<32>) <= kSmemBudget, "FP8-DS kN=32 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaDsSmem<48>) <= kSmemBudget, "FP8-DS kN=48 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaDsSmem<64>) <= kSmemBudget, "FP8-DS kN=64 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaDsSmem<96>) <= kSmemBudget, "FP8-DS kN=96 SMEM exceeds 227 KiB");

// ---------------------------------------------------------------------------
// Segment Loading Helpers (Unified Persistent + Surgical Tail-Split)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kN>
__device__ __forceinline__ uint32_t load_nosplit_range_ds(
    const SparseMlaDsParams& p, uint32_t task_id, uint32_t& t_idx, uint32_t& h_base,
    uint32_t& split_start, uint32_t& split_end) {
  t_idx = task_id / p.num_h_blocks;
  h_base = (task_id - t_idx * p.num_h_blocks) * kN;
  int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
  if (p.has_valid_counts != 0u) {
    int32_t vc = p.valid_counts[t_idx];
    if (vc < 0) vc = 0;
    if (vc < valid_len_i) valid_len_i = vc;
  }
  split_start = 0u;
  split_end = static_cast<uint32_t>(valid_len_i);
  return (split_end + kChunk - 1u) / kChunk;
}

template <uint32_t kN>
__device__ __forceinline__ void precompute_tails_ds(
    const SparseMlaDsParams& p, SparseMlaDsSmem<kN>& smem, uint32_t bid) {
  if (bid >= p.tail_ctas) {
    smem.num_tail_segs = 0u;
    return;
  }
  auto fill_seg = [&](uint32_t ti, uint32_t rel_k, uint32_t c_lo, uint32_t c_hi) {
    const uint32_t task_id = p.full_tasks + rel_k;
    const uint32_t t_idx = task_id / p.num_h_blocks;
    const uint32_t h_base = (task_id - t_idx * p.num_h_blocks) * kN;
    int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
    if (p.has_valid_counts != 0u) {
      int32_t vc = p.valid_counts[t_idx];
      if (vc < 0) vc = 0;
      if (vc < valid_len_i) valid_len_i = vc;
    }
    const uint32_t valid_len = static_cast<uint32_t>(valid_len_i);
    uint32_t ss = c_lo * kChunk;
    uint32_t se = c_hi * kChunk;
    if (ss > valid_len) ss = valid_len;
    if (se > valid_len) se = valid_len;
    smem.tail_t_idx[ti] = t_idx;
    smem.tail_h_base[ti] = h_base;
    smem.tail_start[ti] = ss;
    smem.tail_end[ti] = se;
    smem.tail_chunks[ti] = (se - ss + kChunk - 1u) / kChunk;
    smem.tail_slot[ti] = bid + rel_k;
  };

  if (p.tail_mode == 2u) {
    const uint32_t rel_k = owner_cta(bid, p.tail_q, p.tail_r);
    const uint32_t b_first = cta_chunk_start(rel_k, p.tail_q, p.tail_r);
    const uint32_t n_parts = cta_chunk_start(rel_k + 1u, p.tail_q, p.tail_r) - b_first;
    const uint32_t part_id = bid - b_first;
    const uint32_t cq = p.max_chunks / n_parts;
    const uint32_t cr = p.max_chunks % n_parts;
    fill_seg(0u, rel_k, cta_chunk_start(part_id, cq, cr), cta_chunk_start(part_id + 1u, cq, cr));
    smem.num_tail_segs = 1u;
  } else {
    const uint32_t g_lo = cta_chunk_start(bid, p.tail_q, p.tail_r);
    const uint32_t g_hi = cta_chunk_start(bid + 1u, p.tail_q, p.tail_r);
    const uint32_t k0 = g_lo / p.max_chunks;
    const uint32_t k1 = (g_hi - 1u) / p.max_chunks;
    const uint32_t c_lo0 = g_lo - k0 * p.max_chunks;
    if (k0 == k1) {
      fill_seg(0u, k0, c_lo0, g_hi - k0 * p.max_chunks);
      smem.num_tail_segs = 1u;
    } else {
      fill_seg(0u, k0, c_lo0, p.max_chunks);
      fill_seg(1u, k1, 0u, g_hi - k1 * p.max_chunks);
      smem.num_tail_segs = 2u;
    }
  }
}

template <uint32_t kN, bool kSplitKV>
__device__ __forceinline__ uint32_t load_seg_ds(
    const SparseMlaDsParams& p, const SparseMlaDsSmem<kN>& smem, uint32_t seg,
    uint32_t& t_idx, uint32_t& h_base, uint32_t& split_start, uint32_t& split_end) {
  if constexpr (kSplitKV) {
    if (seg >= p.full_waves) {
      const uint32_t ti = seg - p.full_waves;
      t_idx = smem.tail_t_idx[ti];
      h_base = smem.tail_h_base[ti];
      split_start = smem.tail_start[ti];
      split_end = smem.tail_end[ti];
      return smem.tail_chunks[ti];
    }
    return load_nosplit_range_ds<kN>(p, blockIdx.x + seg * gridDim.x, t_idx, h_base, split_start, split_end);
  } else {
    return load_nosplit_range_ds<kN>(p, seg, t_idx, h_base, split_start, split_end);
  }
}

template <uint32_t kN, bool kSplitKV>
__device__ __forceinline__ uint32_t load_num_chunks_ds(
    const SparseMlaDsParams& p, const SparseMlaDsSmem<kN>& smem, uint32_t seg) {
  if constexpr (kSplitKV) {
    if (seg >= p.full_waves) {
      return smem.tail_chunks[seg - p.full_waves];
    }
    const uint32_t task_id = blockIdx.x + seg * gridDim.x;
    const uint32_t t_idx = task_id / p.num_h_blocks;
    int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
    if (p.has_valid_counts != 0u) {
      int32_t vc = p.valid_counts[t_idx];
      if (vc < 0) vc = 0;
      if (vc < valid_len_i) valid_len_i = vc;
    }
    return (static_cast<uint32_t>(valid_len_i) + kChunk - 1u) / kChunk;
  } else {
    const uint32_t t_idx = seg / p.num_h_blocks;
    int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
    if (p.has_valid_counts != 0u) {
      int32_t vc = p.valid_counts[t_idx];
      if (vc < 0) vc = 0;
      if (vc < valid_len_i) valid_len_i = vc;
    }
    return (static_cast<uint32_t>(valid_len_i) + kChunk - 1u) / kChunk;
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Main Sparse MLA `fp8_ds_mla` SM103 tcgen05 Kernel (`kN in {16, 32, 48, 64, 96}`)
// ---------------------------------------------------------------------------

template <uint32_t kN, bool kSplitKV>
__global__ void __launch_bounds__(kDsBlockThreads<kN>, 1)
sparse_mla_fp8_ds_kernel(const SparseMlaDsParams p, __grid_constant__ const CUtensorMap q_tmap) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  constexpr uint32_t kTmemCols = next_pow2_tmem(5u * kN);
  constexpr uint32_t kSoftWGs = kDsSoftWGs<kN>;
  constexpr uint32_t kSoftWarps = kSoftWGs * 4u;
  constexpr uint32_t kSoftThreads = kSoftWarps * 32u;
  constexpr uint32_t kMmaWarp = kSoftWarps + kProdWarps;
  constexpr uint32_t kTmaWarp = kMmaWarp + 1u;
  constexpr uint32_t kPeWarp0 = kMmaWarp + 2u;
  constexpr uint32_t kPeThreads = 64u;
  constexpr uint32_t kTileH = 16u;
  constexpr uint32_t kWgHeads = kN / kSoftWGs;
  constexpr uint32_t kWgHTiles = kWgHeads / kTileH;
  // Hardware register redistribution (zero stack spills across all 3 roles!):
  //   kSoftWGs=2 (640t = 5 WGs x 96 = 480 pool): 2*168 + 2*40 + 1*64 = 480 <= 480!
  //   kSoftWGs=1 (512t = 4 WGs x 128 = 512 pool): 1*184 + 2*56 + 1*72 = 368 <= 512!
  constexpr uint32_t kSoftRegs = (kSoftWGs == 2u) ? 168u : 184u;
  constexpr uint32_t kProdRegs = (kSoftWGs == 2u) ? 40u : 56u;
  constexpr uint32_t kCtrlRegs = (kSoftWGs == 2u) ? 64u : 72u;

  extern __shared__ __align__(128) uint8_t smem_raw[];

  pdl_wait_primary();

  // Initialize mbarriers, precompute tail segment(s) once in SMEM, & allocate TMEM ONCE per persistent CTA!
  if (threadIdx.x == 0u) {
    auto& smem_init = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    if constexpr (kSplitKV) {
      precompute_tails_ds<kN>(p, smem_init, blockIdx.x);
    }
#pragma unroll
    for (uint32_t vs = 0u; vs < kVSlots; ++vs) {
      mbar_init(&smem_init.mbar_v_full[vs], kProdThreads);
      mbar_init(&smem_init.mbar_v_empty[vs], 1u);
    }
    mbar_init(&smem_init.mbar_pe_full, kPeThreads);
    mbar_init(&smem_init.mbar_pe_empty, 1u);
#pragma unroll
    for (uint32_t qs = 0u; qs < kQSlots; ++qs) {
      mbar_init(&smem_init.mbar_q_full[qs], 1u);
      mbar_init(&smem_init.mbar_q_empty[qs], 1u);
    }
    mbar_init(&smem_init.mbar_qk_done, 1u);
    mbar_init(&smem_init.mbar_s_free, kSoftThreads);
    mbar_init(&smem_init.mbar_p_ready, kSoftThreads);
    mbar_init(&smem_init.mbar_pv_done, 1u);
    fence_barrier_init();
  }
  if ((threadIdx.x >> 5) == kMmaWarp) {
    auto& smem_tmem = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    tmem_alloc(&smem_tmem.tmem_base, kTmemCols);
    tmem_relinquish();
  }
  __syncthreads();

  if ((threadIdx.x >> 5) < kSoftWarps) {
    // =========================================================================
    // ROLE 1: Softmax/Epilogue Warp Groups (persistent outer loop, lazy-max fast-path
    //         1-barrier Online Softmax, SW64 zero-bank-conflict pt write, direct STG.32 Epilogue!)
    // =========================================================================
    setmaxnreg_inc<kSoftRegs>();
    auto& smem = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t wg = (kSoftWGs == 2u) ? (warp >> 2) : 0u;
    const uint32_t w_loc = warp & 3u;
    const uint32_t tid_loc = tid & 127u;
    const uint32_t wg_h_start = wg * kWgHeads;

    const float softmax_scale_log2 = p.sm_scale_log2;
    const uint32_t tmem_s = tmem_base + 4u * kN;
    const uint32_t pt_row_sw = (tid_loc >> 1) & 3u;

    const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
    const uint32_t loop_end = kSplitKV ? (p.full_waves + smem.num_tail_segs) : (p.T * p.num_h_blocks);
    const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
    uint32_t chunk_seq = 0u;
    uint32_t tok_seq = 0u;

    for (uint32_t seg = loop_start; seg < loop_end; seg += loop_step) {
      uint32_t num_chunks, split_start, split_end;
      const int32_t* topk_row;
      {
        uint32_t t0, h0;
        num_chunks = load_seg_ds<kN, kSplitKV>(p, smem, seg, t0, h0, split_start, split_end);
        if (num_chunks == 0u) {
          if constexpr (kSplitKV) {
            if (seg >= p.full_waves) {
              if (tid_loc < kWgHeads) {
                const uint32_t h_loc = wg_h_start + tid_loc;
                if (h0 + h_loc < p.H) {
                  const uint32_t slot = smem.tail_slot[seg - p.full_waves];
                  const int64_t row_idx = int64_t(slot) * int64_t(kN) + int64_t(h_loc);
                  p.partial_m[row_idx] = -INFINITY;
                  p.partial_l[row_idx] = 0.0f;
                }
              }
              continue;
            }
          }
          // Empty unsplit token: directly zero output row without touching SMEM/TMEM or barriers!
          __nv_bfloat16* const out_tok = p.out + int64_t(t0) * p.out_stride_t;
          float* const lse_tok = (p.return_lse != 0u) ? (p.out_lse + int64_t(t0) * p.lse_stride_t) : nullptr;
          for (uint32_t h_rel = w_loc; h_rel < kWgHeads; h_rel += 4u) {
            const uint32_t h_glob = h0 + wg_h_start + h_rel;
            if (h_glob < p.H) {
              __nv_bfloat16* const out_row = out_tok + int64_t(h_glob) * p.out_stride_h;
#pragma unroll
              for (uint32_t e = 0u; e < 4u; ++e) {
                *reinterpret_cast<uint2*>(out_row + (e * 32u + lane) * 4u) = make_uint2(0u, 0u);
              }
              if (p.return_lse != 0u && lane == 0u) {
                lse_tok[int64_t(h_glob) * p.lse_stride_h] = -INFINITY;
              }
            }
          }
          continue;
        }
        topk_row = p.physical_topk + int64_t(t0) * p.topk_stride_t;
      }

      float m_run_0 = -INFINITY;
      float m_run_1 = -INFINITY;
      float l_acc[kWgHTiles][kTileH];
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
#pragma unroll
        for (uint32_t j = 0u; j < kTileH; ++j) {
          l_acc[ht][j] = 0.0f;
        }
      }

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t par_c = chunk_seq & 1u;
        const uint32_t key_j = split_start + c * kChunk + tid_loc;
        const bool key_valid = (key_j < split_end) && (topk_row[key_j] >= 0);

        // Wait QK(c), drain S^T ONCE into registers, and IMMEDIATELY free tmem_s for QK_head(c+1)!
        mbar_wait_cta(&smem.mbar_qk_done, par_c);
        tc_fence_after();

        float s_all[kWgHTiles][kTileH];
#pragma unroll
        for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
          tc_ld_32x32b_x16(tmem_s + wg_h_start + ht * kTileH, s_all[ht]);
        }
        tc_wait_ld();
        tc_fence_before();
        mbar_arrive(&smem.mbar_s_free);

        // Fast-path lazy-max check (c >= 1): broadcast LDS.128 + FSETP.GT + 1-instr bar.red.or.pred!
        // With 8-bit BF16 headroom (kLazyMargin=8.0), ~98%+ of chunks skip ALL 48 CREDUX + m_warp + m_run!
        uint32_t need_slow = (c == 0u) ? 1u : 0u;
        if (c > 0u) {
          uint32_t over = 0u;
          if (key_valid) {
#pragma unroll
            for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
              const uint32_t h_off = wg_h_start + ht * kTileH;
#pragma unroll
              for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
                const uint32_t j0 = 4u * q4;
                const float4 tv = *reinterpret_cast<const float4*>(&smem.thresh_wg[h_off + j0]);
                over |= static_cast<uint32_t>(s_all[ht][j0 + 0u] > tv.x);
                over |= static_cast<uint32_t>(s_all[ht][j0 + 1u] > tv.y);
                over |= static_cast<uint32_t>(s_all[ht][j0 + 2u] > tv.z);
                over |= static_cast<uint32_t>(s_all[ht][j0 + 3u] > tv.w);
              }
            }
          }
          need_slow = bar_red_or_wg(wg, over);
        }

        if (need_slow != 0u) {
          // Slow path (c == 0 or rare >8-bit max jump): exact scaled CREDUX + m_run/bias/thresh + TMEM rescale!
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            const uint32_t h_off = wg_h_start + ht * kTileH;
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j0 = 4u * q4;
              const float v0 = key_valid ? (s_all[ht][j0 + 0u] * softmax_scale_log2) : -INFINITY;
              const float v1 = key_valid ? (s_all[ht][j0 + 1u] * softmax_scale_log2) : -INFINITY;
              const float v2 = key_valid ? (s_all[ht][j0 + 2u] * softmax_scale_log2) : -INFINITY;
              const float v3 = key_valid ? (s_all[ht][j0 + 3u] * softmax_scale_log2) : -INFINITY;
              const float wm0 = redux_max_f32(v0);
              const float wm1 = redux_max_f32(v1);
              const float wm2 = redux_max_f32(v2);
              const float wm3 = redux_max_f32(v3);
              if (lane == 0u) {
                *reinterpret_cast<float4*>(&smem.m_warp[w_loc][h_off + j0]) =
                    make_float4(wm0, wm1, wm2, wm3);
              }
            }
          }
          bar_sync_wg(wg);

          const float inv_scale_log2 = (softmax_scale_log2 > 0.0f) ? (1.0f / softmax_scale_log2) : 0.0f;
          auto update_m_run = [&](uint32_t lane_lim, uint32_t h_off_loc, float& m_run_ref, float& al_out) -> uint32_t {
            al_out = 1.0f;
            if (lane < lane_lim) {
              const uint32_t h = wg_h_start + h_off_loc + lane;
              const float cm = fmaxf(
                  fmaxf(smem.m_warp[0][h], smem.m_warp[1][h]),
                  fmaxf(smem.m_warp[2][h], smem.m_warp[3][h]));
              if (m_run_ref == -INFINITY) {
                m_run_ref = cm;
              } else if (cm > m_run_ref + kLazyMargin) {
                al_out = fast_exp2(m_run_ref - cm);
                m_run_ref = cm;
              }
              if (w_loc == 0u) {
                smem.bias_wg[h] = (m_run_ref > -INFINITY) ? m_run_ref : 0.0f;
                smem.thresh_wg[h] = (m_run_ref > -INFINITY && inv_scale_log2 > 0.0f)
                                        ? ((m_run_ref + kLazyMargin - 1e-3f) * inv_scale_log2)
                                        : -INFINITY;
                smem.alpha[h] = al_out;
              }
            }
            return (c > 0u) ? __ballot_sync(0xFFFFFFFFu, (lane < lane_lim) && (al_out != 1.0f)) : 0u;
          };

          float my_al_0 = 1.0f, my_al_1 = 1.0f;
          const uint32_t rmask0 = update_m_run(kWgHeads < 32u ? kWgHeads : 32u, 0u, m_run_0, my_al_0);
          uint32_t rmask1 = 0u;
          if constexpr (kWgHTiles > 2u) {
            rmask1 = update_m_run(16u, 32u, m_run_1, my_al_1);
          }
          bar_sync_wg(wg);

          // PV(c-1) already completed before mbar_qk_done(c), so tmem_o is 100% quiescent here!
          if ((rmask0 | rmask1) != 0u) {
#pragma unroll
            for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
              const uint32_t tmask = (ht == 0u) ? (rmask0 & 0xFFFFu) : ((ht == 1u) ? (rmask0 >> 16) : rmask1);
              if (tmask != 0u) {
                const uint32_t h_off = wg_h_start + ht * kTileH;
                const float src_al = (ht < 2u) ? my_al_0 : my_al_1;
                const int lane_base = (ht == 1u) ? 16 : 0;
                float al[16];
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                  al[j] = __shfl_sync(0xFFFFFFFFu, src_al, lane_base + static_cast<int>(j));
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
            }
          }
        }

        // Pass 2: Broadcast LDS.128 bias + FFMA + EX2 + pack BF16 -> SW64 smem.pe_pt.pt (zero bank conflicts!)
        auto pt_arr = smem.pe_pt.pt;
        if (key_valid) {
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            const uint32_t h_off = wg_h_start + ht * kTileH;
            const uint32_t pt_t = h_off >> 5;
            const uint32_t pt_c4 = (h_off >> 3) & 3u;
#pragma unroll
            for (uint32_t half = 0u; half < 2u; ++half) {
              uint32_t bf2[4];
#pragma unroll
              for (uint32_t q2 = 0u; q2 < 2u; ++q2) {
                const uint32_t j0 = half * 8u + 4u * q2;
                const float4 bv = *reinterpret_cast<const float4*>(&smem.bias_wg[h_off + j0]);
                const float p0 = fast_exp2(__fmaf_rn(s_all[ht][j0 + 0u], softmax_scale_log2, -bv.x));
                const float p1 = fast_exp2(__fmaf_rn(s_all[ht][j0 + 1u], softmax_scale_log2, -bv.y));
                const float p2 = fast_exp2(__fmaf_rn(s_all[ht][j0 + 2u], softmax_scale_log2, -bv.z));
                const float p3 = fast_exp2(__fmaf_rn(s_all[ht][j0 + 3u], softmax_scale_log2, -bv.w));
                bf2[2u * q2 + 0u] = pack_f32x2_to_bf16x2(p0, p1);
                bf2[2u * q2 + 1u] = pack_f32x2_to_bf16x2(p2, p3);
                l_acc[ht][j0 + 0u] += p0;
                l_acc[ht][j0 + 1u] += p1;
                l_acc[ht][j0 + 2u] += p2;
                l_acc[ht][j0 + 3u] += p3;
              }
              reinterpret_cast<uint4*>(pt_arr[pt_t][tid_loc])[(pt_c4 + half) ^ pt_row_sw] =
                  make_uint4(bf2[0], bf2[1], bf2[2], bf2[3]);
            }
          }
        } else {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            const uint32_t h_off = wg_h_start + ht * kTileH;
            const uint32_t pt_t = h_off >> 5;
            const uint32_t pt_c4 = (h_off >> 3) & 3u;
            reinterpret_cast<uint4*>(pt_arr[pt_t][tid_loc])[(pt_c4 + 0u) ^ pt_row_sw] = z4;
            reinterpret_cast<uint4*>(pt_arr[pt_t][tid_loc])[(pt_c4 + 1u) ^ pt_row_sw] = z4;
          }
        }

        fence_proxy_async_shared();
        tc_fence_before();
        mbar_arrive(&smem.mbar_p_ready);
        ++chunk_seq;
      }

      // Reduce-scatter exact FP32 l_acc across 128 threads/WG ONCE (5x fewer SHFL.BFLY, overlapped w/ final PV!)
      const uint32_t odd_lane = lane & 1u;
      const bool hi16 = (lane & 16u) != 0u;
      const bool hi8 = (lane & 8u) != 0u;
      const bool hi4 = (lane & 4u) != 0u;
      const bool hi2 = (lane & 2u) != 0u;
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
        const uint32_t h_off = wg_h_start + ht * kTileH;
        float a8[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
          const float send = hi16 ? l_acc[ht][i] : l_acc[ht][8u + i];
          const float keep = hi16 ? l_acc[ht][8u + i] : l_acc[ht][i];
          a8[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 16);
        }
        float a4[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          const float send = hi8 ? a8[i] : a8[4u + i];
          const float keep = hi8 ? a8[4u + i] : a8[i];
          a4[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 8);
        }
        float a2[2];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
          const float send = hi4 ? a4[i] : a4[2u + i];
          const float keep = hi4 ? a4[2u + i] : a4[i];
          a2[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 4);
        }
        float a1 = (hi2 ? a2[1] : a2[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? a2[0] : a2[1], 2);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
        if (odd_lane == 0u) {
          smem.m_warp[w_loc][h_off + (lane >> 1)] = a1;
        }
      }
      bar_sync_wg(wg);
      if (w_loc == 0u) {
        auto finalize_head = [&](uint32_t h, float m_val) {
          const float l_val =
              (smem.m_warp[0][h] + smem.m_warp[1][h]) +
              (smem.m_warp[2][h] + smem.m_warp[3][h]);
          smem.thresh_wg[h] = m_val;  // reused as final m_run
          smem.bias_wg[h] = l_val;    // reused as final l_run
          smem.alpha[h] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        };
        if (lane < (kWgHeads < 32u ? kWgHeads : 32u)) {
          finalize_head(wg_h_start + lane, m_run_0);
        }
        if constexpr (kWgHTiles > 2u) {
          if (lane < 16u) {
            finalize_head(wg_h_start + 32u + lane, m_run_1);
          }
        }
      }

      // ---- Zero-SMEM Direct Register-to-GMEM STG.32 Epilogue (overlapped w/ QK(seg+1, 0)!) ----
      mbar_wait_cta(&smem.mbar_pv_done, tok_seq & 1u);
      tc_fence_after();
      bar_sync_wg(wg);
      ++tok_seq;

      const bool is_split = kSplitKV && (seg >= p.full_waves);
      uint32_t t_idx, h_base;
      int64_t slot_base = 0;
      if (is_split) {
        const uint32_t ti = seg - p.full_waves;
        t_idx = smem.tail_t_idx[ti];
        h_base = smem.tail_h_base[ti];
        slot_base = int64_t(smem.tail_slot[ti]) * int64_t(kN);
      } else {
        const uint32_t full_id = kSplitKV ? (blockIdx.x + seg * gridDim.x) : seg;
        t_idx = full_id / p.num_h_blocks;
        h_base = (full_id - t_idx * p.num_h_blocks) * kN;
      }

      __nv_bfloat16* const out_tok = p.out + int64_t(t_idx) * p.out_stride_t;
      float* const lse_tok = (p.return_lse != 0u) ? (p.out_lse + int64_t(t_idx) * p.lse_stride_t) : nullptr;

      if constexpr (kSplitKV) {
        if (seg + 1u >= loop_end) {
          pdl_trigger_secondary();
        }
      }

      auto emit_epi_d = [&](const float* r, const float* inv_l, uint32_t h_off, uint32_t d,
                            __nv_bfloat16* dst_base, int64_t dst_stride_h) {
        const uint32_t col2 = d * 128u + (tid_loc & ~1u);
#pragma unroll
        for (uint32_t j2 = 0u; j2 < 8u; ++j2) {
          const float a0 = r[2u * j2 + 0u] * inv_l[2u * j2 + 0u];
          const float a1 = r[2u * j2 + 1u] * inv_l[2u * j2 + 1u];
          const float peer = __shfl_xor_sync(0xFFFFFFFFu, odd_lane ? a0 : a1, 1);
          const uint32_t packed = pack_f32x2_to_bf16x2(odd_lane ? peer : a0, odd_lane ? a1 : peer);
          const uint32_t h_loc = h_off + 2u * j2 + odd_lane;
          if constexpr (kSplitKV) {
            if (h_base + h_loc < p.H) {
              *reinterpret_cast<uint32_t*>(dst_base + int64_t(h_loc) * dst_stride_h + col2) = packed;
            }
          } else {
            const uint32_t h_glob = h_base + h_loc;
            if (h_glob < p.H) {
              st_global_cs_u32(out_tok + int64_t(h_glob) * p.out_stride_h + col2, packed);
            }
          }
        }
      };

      __nv_bfloat16* const epi_base =
          is_split ? (p.partial_out + slot_base * int64_t(kLatentDim))
                   : (out_tok + int64_t(h_base) * p.out_stride_h);
      const int64_t epi_stride_h = is_split ? int64_t(kLatentDim) : p.out_stride_h;

#pragma unroll 1
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
        const uint32_t h_off = wg_h_start + ht * kTileH;
        if (h_base + h_off >= p.H) break;
        float inv_l[16];
#pragma unroll
        for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
          const float4 av = *reinterpret_cast<const float4*>(&smem.alpha[h_off + 4u * q4]);
          inv_l[4u * q4 + 0u] = av.x;
          inv_l[4u * q4 + 1u] = av.y;
          inv_l[4u * q4 + 2u] = av.z;
          inv_l[4u * q4 + 3u] = av.w;
        }
        float r_a[16], r_b[16];
        tc_ld_32x32b_x16(tmem_base + 0u * kN + h_off, r_a);
        tc_wait_ld();
        tc_ld_32x32b_x16(tmem_base + 1u * kN + h_off, r_b);
        emit_epi_d(r_a, inv_l, h_off, 0u, epi_base, epi_stride_h);
        tc_wait_ld();
        tc_ld_32x32b_x16(tmem_base + 2u * kN + h_off, r_a);
        emit_epi_d(r_b, inv_l, h_off, 1u, epi_base, epi_stride_h);
        tc_wait_ld();
        tc_ld_32x32b_x16(tmem_base + 3u * kN + h_off, r_b);
        emit_epi_d(r_a, inv_l, h_off, 2u, epi_base, epi_stride_h);
        tc_wait_ld();
        emit_epi_d(r_b, inv_l, h_off, 3u, epi_base, epi_stride_h);
      }

      if constexpr (kSplitKV) {
        if (is_split) {
          if (tid_loc < kWgHeads) {
            const uint32_t h_loc = wg_h_start + tid_loc;
            if (h_base + h_loc < p.H) {
              const float l_val = smem.bias_wg[h_loc];
              const float m_val = smem.thresh_wg[h_loc];
              const int64_t row_idx = slot_base + int64_t(h_loc);
              p.partial_m[row_idx] = (l_val > 0.0f) ? m_val : -INFINITY;
              p.partial_l[row_idx] = l_val;
            }
          }
        } else if (p.return_lse != 0u && tid_loc < kWgHeads) {
          const uint32_t h_loc = wg_h_start + tid_loc;
          const uint32_t h_glob = h_base + h_loc;
          if (h_glob < p.H) {
            const float l_val = smem.bias_wg[h_loc];
            const float m_val = smem.thresh_wg[h_loc];
            lse_tok[int64_t(h_glob) * p.lse_stride_h] =
                (l_val > 0.0f) ? ((m_val + log2f(l_val)) * kLn2) : -INFINITY;
          }
        }
      } else {
        if (p.return_lse != 0u && tid_loc < kWgHeads) {
          const uint32_t h_loc = wg_h_start + tid_loc;
          const uint32_t h_glob = h_base + h_loc;
          if (h_glob < p.H) {
            const float l_val = smem.bias_wg[h_loc];
            const float m_val = smem.thresh_wg[h_loc];
            lse_tok[int64_t(h_glob) * p.lse_stride_h] =
                (l_val > 0.0f) ? ((m_val + log2f(l_val)) * kLn2) : -INFINITY;
          }
        }
      }
    }
    pdl_trigger_secondary();
  } else if ((threadIdx.x >> 5) < kMmaWarp) {
    // =========================================================================
    // ROLE 2: 8-Warp (256t @ 40 regs/t, ZERO spills!) Interleaved In-Place cp.async.cg + Dequant Producer
    //   - ZERO-bank-conflict contiguous warp-private scale staging in kv_v[slot][0][row_base + (lane>>3)][(lane&7)*8]!
    //   - Interleaved wait_group<1>() (2-deep = 32 KiB in flight) + next_chunk d=0 pipelined before dequant(s3)!
    //   - 4-SEL, 4-reg output reuse SW128 STS.128 -> zero bank conflicts on all LDS.128 & STS.128!
    // =========================================================================
    setmaxnreg_dec<kProdRegs>();
    auto& smem = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p_warp = warp - kSoftWarps;   // 0..7
    const uint32_t row_base = p_warp * 16u;      // 16 rows/warp
    const uint32_t g_row = lane >> 3;            // 0..3 (4 rows simultaneously)
    const uint32_t c8 = lane & 7u;               // 0..7 (8 x 16B = 128B = 1 exact cache line!)
    const uint32_t t2 = c8 >> 2;                 // 0 (cols 0..63) or 1 (cols 64..127)
    const uint32_t base_col = (c8 & 3u) * 2u;    // 0, 2, 4, 6
    const uint32_t col_first = base_col + t2;
    const uint32_t col_second = base_col + (t2 ^ 1u);

    const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
    const uint32_t loop_end = kSplitKV ? (p.full_waves + smem.num_tail_segs) : (p.T * p.num_h_blocks);
    const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;

    uint32_t cur_slot = 0u;
    uint32_t cur_par = 0u;
    uint32_t slice_cnt = 0u;

    auto adv1 = [](uint32_t& s, uint32_t& par) {
      ++s;
      if (s == kVSlots) {
        s = 0u;
        par ^= 1u;
      }
    };

    auto load_idx_16 = [&](const int32_t* topk_row, uint32_t j_base, uint32_t split_end, uint32_t c) -> int32_t {
      if (lane < 16u) {
        const uint32_t j = j_base + c * kChunk;
        if (j < split_end) return topk_row[j];
      }
      return -1;
    };

    auto resolve_ptr_16 = [&](int32_t idx, uint32_t& g_lo, uint32_t& g_hi, uint32_t& vmask) {
      vmask = __ballot_sync(0xFFFFFFFFu, idx >= 0);
      const uintptr_t my_u = reinterpret_cast<uintptr_t>((idx >= 0) ? ds_kv_row_ptr(p, idx) : p.kv_base);
      g_lo = static_cast<uint32_t>(my_u);
      g_hi = static_cast<uint32_t>(my_u >> 32);
    };

    auto issue_fp8_slice = [&](uint32_t slot, uint32_t d, uint32_t g_lo, uint32_t g_hi, uint32_t vmask) {
      const uint32_t g_col_off = d * 128u + c8 * 16u;
#pragma unroll
      for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t ri = step * 4u + g_row;
        const uint32_t r = row_base + ri;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, g_lo, static_cast<int>(ri));
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, g_hi, static_cast<int>(ri));
        const uint8_t* const g = reinterpret_cast<const uint8_t*>((uint64_t(hi) << 32) | uint64_t(lo));
        const uint32_t src_b = ((vmask >> ri) & 1u) ? 16u : 0u;
        cp_async_cg_16(&smem.kv_v[slot][1][r][c8 * 8u], g + g_col_off, src_b);
      }
      cp_async_commit();
    };

    auto load_scales_reg = [&](uint32_t g_lo, uint32_t g_hi, uint32_t vmask, uint32_t& sc01, uint32_t& sc23) {
      if ((vmask >> lane) & 1u) {
        const uint8_t* const g = reinterpret_cast<const uint8_t*>((uint64_t(g_hi) << 32) | uint64_t(g_lo));
        const float4 sc4 = ld_global_cg_f4(g + 512u);
        sc01 = pack_f32x2_to_bf16x2(sc4.x, sc4.y);
        sc23 = pack_f32x2_to_bf16x2(sc4.z, sc4.w);
      } else {
        sc01 = 0u;
        sc23 = 0u;
      }
    };

    auto dequant_inplace = [&](uint32_t slot, uint32_t sc_pair_src, bool use_hi) {
      auto emit_row = [&](uint32_t ri, uint4 fp8_16) {
        const uint32_t r = row_base + ri;
        const uint32_t pair = __shfl_sync(0xFFFFFFFFu, sc_pair_src, static_cast<int>(ri));
        const uint32_t sc_bf2 = use_hi ? bcast_bf16_hi(pair) : bcast_bf16_lo(pair);
        const uint32_t a0 = (t2 == 0u) ? fp8_16.x : fp8_16.z;
        const uint32_t a1 = (t2 == 0u) ? fp8_16.y : fp8_16.w;
        const uint32_t b0 = (t2 == 0u) ? fp8_16.z : fp8_16.x;
        const uint32_t b1 = (t2 == 0u) ? fp8_16.w : fp8_16.y;
        const uint32_t sw = r & 7u;
        uint4* const dst_row = reinterpret_cast<uint4*>(smem.kv_v[slot][t2][r]);
        dst_row[col_first ^ sw] = dequant_fp8x8_to_bf16x8(a0, a1, sc_bf2);
        dst_row[col_second ^ sw] = dequant_fp8x8_to_bf16x8(b0, b1, sc_bf2);
      };
#pragma unroll
      for (uint32_t pair2 = 0u; pair2 < 2u; ++pair2) {
        const uint32_t ri0 = pair2 * 8u + g_row;
        const uint32_t ri1 = ri0 + 4u;
        const uint4 f0 = reinterpret_cast<const uint4*>(smem.kv_v[slot][1][row_base + ri0])[c8];
        const uint4 f1 = reinterpret_cast<const uint4*>(smem.kv_v[slot][1][row_base + ri1])[c8];
        __syncwarp();
        emit_row(ri0, f0);
        emit_row(ri1, f1);
      }
      fence_proxy_async_shared();
      mbar_arrive(&smem.mbar_v_full[slot]);
    };

    for (uint32_t seg = loop_start; seg < loop_end; seg += loop_step) {
      uint32_t t_idx, h_base, split_start, split_end;
      const uint32_t num_chunks = load_seg_ds<kN, kSplitKV>(p, smem, seg, t_idx, h_base, split_start, split_end);
      if (num_chunks == 0u) continue;
      const int32_t* const topk_row = p.physical_topk + int64_t(t_idx) * p.topk_stride_t;
      const uint32_t j_base = split_start + row_base + lane;

      int32_t cur_idx = load_idx_16(topk_row, j_base, split_end, 0u);

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t g_lo = 0u, g_hi = 0u, vmask = 0u;
        resolve_ptr_16(cur_idx, g_lo, g_hi, vmask);
        uint32_t sc01 = 0u, sc23 = 0u;

        if (slice_cnt == 0u) {
          // Cold start (slots 0..3 all free): issue ALL 4 slices (64 KiB) back-to-back + direct-reg scales!
          issue_fp8_slice(0u, 0u, g_lo, g_hi, vmask);
          issue_fp8_slice(1u, 1u, g_lo, g_hi, vmask);
          issue_fp8_slice(2u, 2u, g_lo, g_hi, vmask);
          issue_fp8_slice(3u, 3u, g_lo, g_hi, vmask);
          load_scales_reg(g_lo, g_hi, vmask, sc01, sc23);

          cp_async_wait_group<3>();
          dequant_inplace(0u, sc01, false);
          cp_async_wait_group<2>();
          dequant_inplace(1u, sc01, true);
          cp_async_wait_group<1>();
          dequant_inplace(2u, sc23, false);
          if (c + 1u < num_chunks) {
            cur_idx = load_idx_16(topk_row, j_base, split_end, c + 1u);
          }
          cp_async_wait_group<0>();
          dequant_inplace(3u, sc23, true);
          cur_slot = 4u;
          cur_par = 0u;
          slice_cnt = 4u;
        } else {
          // d=0: issue cp.async(d=0) + direct-reg LDG(scales) in parallel (ZERO SMEM scale traffic!)
          if (slice_cnt >= kVSlots) {
            mbar_wait_cta(&smem.mbar_v_empty[cur_slot], cur_par ^ 1u);
          }
          issue_fp8_slice(cur_slot, 0u, g_lo, g_hi, vmask);
          load_scales_reg(g_lo, g_hi, vmask, sc01, sc23);
          cp_async_wait_group<0>();
          dequant_inplace(cur_slot, sc01, false);
          adv1(cur_slot, cur_par);
          ++slice_cnt;

          // Interleaved issue + dequant across PV(prev) d=0..2 via wait_group<1>() (2-deep = 32 KiB in flight!)
          uint32_t s_prev = cur_slot;
          mbar_wait_cta(&smem.mbar_v_empty[s_prev], cur_par ^ 1u);
          issue_fp8_slice(s_prev, 1u, g_lo, g_hi, vmask);
          adv1(cur_slot, cur_par);
          ++slice_cnt;

          uint32_t s_next = cur_slot;
          mbar_wait_cta(&smem.mbar_v_empty[s_next], cur_par ^ 1u);
          issue_fp8_slice(s_next, 2u, g_lo, g_hi, vmask);
          cp_async_wait_group<1>();
          dequant_inplace(s_prev, sc01, true);
          adv1(cur_slot, cur_par);
          ++slice_cnt;

          s_prev = cur_slot;
          mbar_wait_cta(&smem.mbar_v_empty[s_prev], cur_par ^ 1u);
          issue_fp8_slice(s_prev, 3u, g_lo, g_hi, vmask);
          cp_async_wait_group<1>();
          dequant_inplace(s_next, sc23, false);
          adv1(cur_slot, cur_par);
          ++slice_cnt;

          // Non-blocking topk[c+1] LDG flies asynchronously behind dequant_inplace(s3)!
          if (c + 1u < num_chunks) {
            cur_idx = load_idx_16(topk_row, j_base, split_end, c + 1u);
          }
          cp_async_wait_group<0>();
          dequant_inplace(s_prev, sc23, true);
        }
      }
    }
  } else {
    // =========================================================================
    // ROLE 3: Control Warp Group (64 regs/t, ZERO spills!):
    //   - warp kMmaWarp:   Overlapped 5-slice ring tcgen05.mma.kind::f16 QK & PV issuer (1 elected thread)
    //   - warp kTmaWarp:   Continuous 3D TMA Q streamer w/ L2::evict_last (1 elected thread)
    //   - warps kPeWarp0+: Dedicated cp.async.cg.L2::128B KV_PE Producer (64 threads, zero ALU!)
    // =========================================================================
    setmaxnreg_dec<kCtrlRegs>();
    auto& smem = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (warp >= kPeWarp0) {
      // Dedicated KV_PE Producer: 64 rows/warp, 128B/row (bytes 528..655) -> SW128 smem.kv_pe!
      const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
      const uint32_t loop_end = kSplitKV ? (p.full_waves + smem.num_tail_segs) : (p.T * p.num_h_blocks);
      const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
      const uint32_t pe_w = warp - kPeWarp0;  // 0 or 1
      const uint32_t row_base = pe_w * 64u;
      const uint32_t pe_g = lane >> 3;        // 0..3 (4 rows simultaneously!)
      const uint32_t c8 = lane & 7u;          // 0..7 (8 x 16B = 128B = 1 exact cache line!)
      const uint32_t g_pe_off = 528u + c8 * 16u;
      uint32_t pe_seq = 0u;
      auto kv_pe_arr = smem.pe_pt.kv_pe;

      for (uint32_t seg = loop_start; seg < loop_end; seg += loop_step) {
        uint32_t t_idx, h_base, split_start, split_end;
        const uint32_t num_chunks = load_seg_ds<kN, kSplitKV>(p, smem, seg, t_idx, h_base, split_start, split_end);
        if (num_chunks == 0u) continue;
        const int32_t* const topk_row = p.physical_topk + int64_t(t_idx) * p.topk_stride_t;

        for (uint32_t c = 0u; c < num_chunks; ++c) {
          const uint32_t j0 = split_start + c * kChunk + row_base + lane;
          const uint32_t j1 = j0 + 32u;
          const int32_t idx0 = (j0 < split_end) ? topk_row[j0] : -1;
          const int32_t idx1 = (j1 < split_end) ? topk_row[j1] : -1;
          const uint32_t vm0 = __ballot_sync(0xFFFFFFFFu, idx0 >= 0);
          const uint32_t vm1 = __ballot_sync(0xFFFFFFFFu, idx1 >= 0);
          const uintptr_t g0 = reinterpret_cast<uintptr_t>((idx0 >= 0) ? ds_kv_row_ptr(p, idx0) : p.kv_base);
          const uintptr_t g1 = reinterpret_cast<uintptr_t>((idx1 >= 0) ? ds_kv_row_ptr(p, idx1) : p.kv_base);
          const uint32_t g0_lo = static_cast<uint32_t>(g0), g0_hi = static_cast<uint32_t>(g0 >> 32);
          const uint32_t g1_lo = static_cast<uint32_t>(g1), g1_hi = static_cast<uint32_t>(g1 >> 32);

          if (pe_seq > 0u) {
            mbar_wait_cta(&smem.mbar_pe_empty, (pe_seq - 1u) & 1u);
          }

          auto issue_pe_32 = [&](uint32_t r_off, uint32_t g_lo, uint32_t g_hi, uint32_t vm) {
#pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
              const uint32_t ri = step * 4u + pe_g;
              const uint32_t r = r_off + ri;
              const uint32_t lo = __shfl_sync(0xFFFFFFFFu, g_lo, static_cast<int>(ri));
              const uint32_t hi = __shfl_sync(0xFFFFFFFFu, g_hi, static_cast<int>(ri));
              const uint8_t* const g = reinterpret_cast<const uint8_t*>((uint64_t(hi) << 32) | uint64_t(lo));
              const uint32_t src_bytes = ((vm >> ri) & 1u) ? 16u : 0u;
              const uint32_t sw8 = c8 ^ (r & 7u);
              cp_async_cg_16(&kv_pe_arr[r][sw8 * 8u], g + g_pe_off, src_bytes);
            }
          };
          issue_pe_32(row_base, g0_lo, g0_hi, vm0);
          issue_pe_32(row_base + 32u, g1_lo, g1_hi, vm1);
          cp_async_commit();
          cp_async_wait_group<0>();
          mbar_arrive(&smem.mbar_pe_full);
          ++pe_seq;
        }
      }
    } else if (warp == kTmaWarp) {
      if (elect_one()) {
        const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
        const uint32_t loop_end = kSplitKV ? (p.full_waves + smem.num_tail_segs) : (p.T * p.num_h_blocks);
        const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
        constexpr uint32_t kQTileBytes = kN * 64u * 2u;  // 12 KiB (kN=96, SW128)
        const uint64_t l2_hint = make_l2_evict_last_hint();
        uint32_t qs = 0u;
        uint32_t qp = 0u;
        uint32_t q_cnt = 0u;

        auto load_q_tile = [&](int32_t col, int32_t h_base_i, int32_t t_idx_i) {
          if (q_cnt >= kQSlots) {
            mbar_wait_cta(&smem.mbar_q_empty[qs], qp ^ 1u);
          }
          mbar_arrive_expect_tx(&smem.mbar_q_full[qs], kQTileBytes);
          tma_load_3d_hint(&smem.q_tile[qs], &q_tmap, col, h_base_i, t_idx_i, &smem.mbar_q_full[qs], l2_hint);
          ++q_cnt;
          ++qs;
          if (qs == kQSlots) {
            qs = 0u;
            qp ^= 1u;
          }
        };

        for (uint32_t seg = loop_start; seg < loop_end; seg += loop_step) {
          uint32_t t_idx, h_base, split_start, split_end;
          const uint32_t num_chunks = load_seg_ds<kN, kSplitKV>(p, smem, seg, t_idx, h_base, split_start, split_end);
          if (num_chunks == 0u) continue;
          const int32_t hb = static_cast<int32_t>(h_base);
          const int32_t ti = static_cast<int32_t>(t_idx);

          for (uint32_t c = 0u; c < num_chunks; ++c) {
#pragma unroll
            for (uint32_t q9 = 0u; q9 < 9u; ++q9) {
              load_q_tile(static_cast<int32_t>(q9 * 64u), hb, ti);
            }
          }
        }
      }
    } else if (warp == kMmaWarp && elect_one()) {
      const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
      const uint32_t loop_end = kSplitKV ? (p.full_waves + smem.num_tail_segs) : (p.T * p.num_h_blocks);
      const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
      constexpr uint32_t idesc_qk = make_bf16_idesc(128u, kN, false, false);
      constexpr uint32_t idesc_pv = make_bf16_idesc(128u, kN, true, true);
      const uint32_t tmem_base = smem.tmem_base;
      const uint32_t tmem_s = tmem_base + 4u * kN;
      const uint32_t kpe_addr = to_shared(smem.pe_pt.kv_pe);
      const uint32_t pt_addr = to_shared(smem.pe_pt.pt);
      const uint32_t kv0_addr = to_shared(smem.kv_v[0][0]);
      const uint32_t q0_addr = to_shared(smem.q_tile[0]);

      uint32_t qs = 0u;
      uint32_t qp = 0u;
      uint32_t chunk_seq = 0u;
      uint32_t base_slot = 0u;
      uint32_t base_par = 0u;

      auto ring_offset = [](uint32_t s, uint32_t par, uint32_t delta, uint32_t& out_s, uint32_t& out_p) {
        out_s = s + delta;
        out_p = par;
        if (out_s >= kVSlots) {
          out_s -= kVSlots;
          out_p ^= 1u;
        }
      };

      auto issue_qk_64_addr = [&](uint32_t a_addr, bool is_first) {
        mbar_wait_cta(&smem.mbar_q_full[qs], qp);
        tc_fence_after();
        const uint64_t da_base = make_mma_desc(a_addr, 0u, 1024u, 2u);
        const uint64_t db_base = make_mma_desc(q0_addr + qs * (kN * 128u), 0u, 1024u, 2u);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          tc_mma_bf16(tmem_s, da_base + uint64_t(k16 * 2u), db_base + uint64_t(k16 * 2u), idesc_qk,
                      (is_first && k16 == 0u) ? 0u : 1u);
        }
        tc_commit(&smem.mbar_q_empty[qs]);
        ++qs;
        if (qs == kQSlots) {
          qs = 0u;
          qp ^= 1u;
        }
      };

      auto issue_qk_pe = [&](uint32_t g_c) {
        mbar_wait_cta(&smem.mbar_pe_full, g_c & 1u);
        tc_fence_after();
        issue_qk_64_addr(kpe_addr, false);
      };

      auto issue_qk_v_slice = [&](uint32_t s, uint32_t par, bool is_first) {
        mbar_wait_cta(&smem.mbar_v_full[s], par);
        tc_fence_after();
        const uint32_t a0 = kv0_addr + (s << 15);
        issue_qk_64_addr(a0, is_first);
        issue_qk_64_addr(a0 + 16384u, false);
      };

      auto issue_qk_tail = [&](uint32_t g_c, uint32_t sl0, uint32_t par0) {
#pragma unroll 1
        for (uint32_t d = 1u; d < 4u; ++d) {
          uint32_t sd, pd;
          ring_offset(sl0, par0, d, sd, pd);
          issue_qk_v_slice(sd, pd, /*is_first=*/false);
        }
        issue_qk_pe(g_c);
      };

      auto issue_pv = [&](uint32_t sl0, uint32_t par0, bool is_first_chunk) {
        const uint64_t pt_desc = make_mma_desc(pt_addr, 8192u, 512u, 4u);
#pragma unroll 1
        for (uint32_t d = 0u; d < 4u; ++d) {
          uint32_t sd, pd;
          ring_offset(sl0, par0, d, sd, pd);
          (void)pd;
          const uint64_t da_base = make_mma_desc(kv0_addr + (sd << 15), 16384u, 1024u, 2u);
          const uint32_t tmem_o = tmem_base + d * kN;
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            tc_mma_bf16(tmem_o, da_base + uint64_t(k16 * 128u), pt_desc + uint64_t(k16 * 64u), idesc_pv,
                        (is_first_chunk && k16 == 0u) ? 0u : 1u);
          }
          tc_commit(&smem.mbar_v_empty[sd]);
        }
        tc_commit(&smem.mbar_pe_empty);
      };

      for (uint32_t seg = loop_start; seg < loop_end; seg += loop_step) {
        const uint32_t num_chunks = load_num_chunks_ds<kN, kSplitKV>(p, smem, seg);
        if (num_chunks == 0u) continue;

        // Chunk 0 of segment: full QK(0) (overlapped w/ Epilogue of previous segment!)
        if (chunk_seq > 0u) {
          mbar_wait_cta(&smem.mbar_s_free, (chunk_seq - 1u) & 1u);
        }
        issue_qk_v_slice(base_slot, base_par, /*is_first=*/true);
        issue_qk_tail(chunk_seq, base_slot, base_par);
        tc_commit(&smem.mbar_qk_done);

        for (uint32_t c = 0u; c < num_chunks; ++c) {
          const uint32_t g_c = chunk_seq + c;
          uint32_t next_slot, next_par;
          ring_offset(base_slot, base_par, 4u, next_slot, next_par);

          // Overlap QK_head(c + 1, d=0) with Softmax(c)!
          if (c + 1u < num_chunks) {
            mbar_wait_cta(&smem.mbar_s_free, g_c & 1u);
            issue_qk_v_slice(next_slot, next_par, /*is_first=*/true);
          }

          // Run PV(c) as soon as Softmax(c) finishes -> releases V slices 0..3 for Producer(c+1, d=1..3)!
          mbar_wait_cta(&smem.mbar_p_ready, g_c & 1u);
          tc_fence_after();
          issue_pv(base_slot, base_par, /*is_first_chunk=*/(c == 0u));

          // Finish QK_tail(c + 1) -> commit qk_done(c + 1), or commit pv_done on final chunk!
          if (c + 1u < num_chunks) {
            issue_qk_tail(g_c + 1u, next_slot, next_par);
            tc_commit(&smem.mbar_qk_done);
          } else {
            tc_commit(&smem.mbar_pv_done);
          }

          base_slot = next_slot;
          base_par = next_par;
        }
        chunk_seq += num_chunks;
      }
    }
  }

  __syncthreads();
  if ((threadIdx.x >> 5) == kMmaWarp) {
    auto& smem_dealloc = *reinterpret_cast<SparseMlaDsSmem<kN>*>(smem_raw);
    tmem_dealloc(smem_dealloc.tmem_base, kTmemCols);
  }
#else
  (void)p;
  (void)q_tmap;
#endif
}

// ---------------------------------------------------------------------------
// Split-KV Combine Kernel (Surgical Tail-Only, Persistent Warp-Per-Head, Zero SMEM/Barriers, 4x-MLP!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(64, 16)
sparse_mla_fp8_ds_combine_kernel(const SparseMlaDsParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  pdl_wait_primary();

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_loc = tid >> 5;   // 0 or 1 (2 heads/CTA)
  const uint32_t lane = tid & 31u;      // 0..31 (16 BF16 = 2x uint4 per lane)
  const uint32_t total_hw = p.rem_tasks * p.bh;
  const uint32_t hw_step = gridDim.x * 2u;
  const uint32_t col0 = lane * 8u;
  const uint32_t col1 = 256u + lane * 8u;

  for (uint32_t hw = blockIdx.x * 2u + warp_loc; hw < total_hw; hw += hw_step) {
    const uint32_t rel_k = hw / p.bh;
    const uint32_t h_loc = hw - rel_k * p.bh;
    const uint32_t task = p.full_tasks + rel_k;

    uint32_t t_idx = task;
    uint32_t h_blk = 0u;
    if (p.num_h_blocks != 1u) {
      t_idx = task / p.num_h_blocks;
      h_blk = task - t_idx * p.num_h_blocks;
    }
    const uint32_t h_glob = h_blk * p.bh + h_loc;
    if (h_glob >= p.H) continue;

    uint32_t b_first, num_parts;
    if (p.tail_mode == 2u) {
      b_first = cta_chunk_start(rel_k, p.tail_q, p.tail_r);
      num_parts = cta_chunk_start(rel_k + 1u, p.tail_q, p.tail_r) - b_first;
    } else {
      b_first = owner_cta(rel_k * p.max_chunks, p.tail_q, p.tail_r);
      const uint32_t b_last = owner_cta((rel_k + 1u) * p.max_chunks - 1u, p.tail_q, p.tail_r);
      num_parts = b_last - b_first + 1u;
    }
    const uint32_t slot_first = b_first + rel_k;

    __nv_bfloat16* const out_row =
        p.out + int64_t(t_idx) * p.out_stride_t + int64_t(h_glob) * p.out_stride_h;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);

    auto store_8 = [&](uint32_t col, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
      if (aligned16) {
        *reinterpret_cast<uint4*>(out_row + col) = make_uint4(p0, p1, p2, p3);
      } else {
        *reinterpret_cast<uint2*>(out_row + col) = make_uint2(p0, p1);
        *reinterpret_cast<uint2*>(out_row + col + 4u) = make_uint2(p2, p3);
      }
    };

    float m_max = -INFINITY;
    float total_l = 0.0f;
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto accum_v4 = [&](uint4 va, uint4 vb, float w) {
      const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&va);
      const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        const float2 fa = __bfloat1622float2(ba[i]);
        const float2 fb = __bfloat1622float2(bb[i]);
        a0[2u * i + 0u] += w * fa.x;
        a0[2u * i + 1u] += w * fa.y;
        a1[2u * i + 0u] += w * fb.x;
        a1[2u * i + 1u] += w * fb.y;
      }
    };

    if (num_parts <= 32u) {
      float ml = -INFINITY;
      float ll = 0.0f;
      if (lane < num_parts) {
        const int64_t rb = int64_t(slot_first + lane) * int64_t(p.bh) + int64_t(h_loc);
        ml = p.partial_m[rb];
        ll = p.partial_l[rb];
      }
      m_max = redux_max_f32(ml);
      const float wl = (lane < num_parts && ml > -INFINITY) ? (fast_exp2(ml - m_max) * ll) : 0.0f;
      total_l = wl;
#pragma unroll
      for (uint32_t off = 16u; off > 0u; off >>= 1) {
        total_l += __shfl_xor_sync(0xFFFFFFFFu, total_l, static_cast<int>(off));
      }
      if (total_l > 0.0f) {
        uint32_t s = 0u;
        for (; s + 1u < num_parts; s += 2u) {
          const float w0 = __shfl_sync(0xFFFFFFFFu, wl, static_cast<int>(s));
          const float w1 = __shfl_sync(0xFFFFFFFFu, wl, static_cast<int>(s + 1u));
          uint4 v0a = make_uint4(0u, 0u, 0u, 0u), v0b = make_uint4(0u, 0u, 0u, 0u);
          uint4 v1a = make_uint4(0u, 0u, 0u, 0u), v1b = make_uint4(0u, 0u, 0u, 0u);
          if (w0 > 0.0f) {
            const __nv_bfloat16* const pr0 =
                p.partial_out + (int64_t(slot_first + s) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
            v0a = ld_global_cs_v4(pr0 + col0);
            v0b = ld_global_cs_v4(pr0 + col1);
          }
          if (w1 > 0.0f) {
            const __nv_bfloat16* const pr1 =
                p.partial_out + (int64_t(slot_first + s + 1u) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
            v1a = ld_global_cs_v4(pr1 + col0);
            v1b = ld_global_cs_v4(pr1 + col1);
          }
          if (w0 > 0.0f) accum_v4(v0a, v0b, w0);
          if (w1 > 0.0f) accum_v4(v1a, v1b, w1);
        }
        if (s < num_parts) {
          const float w0 = __shfl_sync(0xFFFFFFFFu, wl, static_cast<int>(s));
          if (w0 > 0.0f) {
            const __nv_bfloat16* const pr0 =
                p.partial_out + (int64_t(slot_first + s) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
            const uint4 v0a = ld_global_cs_v4(pr0 + col0);
            const uint4 v0b = ld_global_cs_v4(pr0 + col1);
            accum_v4(v0a, v0b, w0);
          }
        }
      }
    } else {
      float ml = -INFINITY;
      for (uint32_t s = lane; s < num_parts; s += 32u) {
        const int64_t rb = int64_t(slot_first + s) * int64_t(p.bh) + int64_t(h_loc);
        ml = fmaxf(ml, p.partial_m[rb]);
      }
      m_max = redux_max_f32(ml);
      if (m_max > -INFINITY) {
        for (uint32_t s = 0u; s < num_parts; ++s) {
          const int64_t rb = int64_t(slot_first + s) * int64_t(p.bh) + int64_t(h_loc);
          const float mb = p.partial_m[rb];
          const float lb = p.partial_l[rb];
          const float w = (mb > -INFINITY) ? (fast_exp2(mb - m_max) * lb) : 0.0f;
          total_l += w;
          if (w > 0.0f) {
            const __nv_bfloat16* const pr = p.partial_out + rb * int64_t(kLatentDim);
            const uint4 va = ld_global_cs_v4(pr + col0);
            const uint4 vb = ld_global_cs_v4(pr + col1);
            accum_v4(va, vb, w);
          }
        }
      }
    }

    if (total_l > 0.0f) {
      const float inv_l = 1.0f / total_l;
      store_8(
          col0,
          pack_f32x2_to_bf16x2(a0[0] * inv_l, a0[1] * inv_l),
          pack_f32x2_to_bf16x2(a0[2] * inv_l, a0[3] * inv_l),
          pack_f32x2_to_bf16x2(a0[4] * inv_l, a0[5] * inv_l),
          pack_f32x2_to_bf16x2(a0[6] * inv_l, a0[7] * inv_l));
      store_8(
          col1,
          pack_f32x2_to_bf16x2(a1[0] * inv_l, a1[1] * inv_l),
          pack_f32x2_to_bf16x2(a1[2] * inv_l, a1[3] * inv_l),
          pack_f32x2_to_bf16x2(a1[4] * inv_l, a1[5] * inv_l),
          pack_f32x2_to_bf16x2(a1[6] * inv_l, a1[7] * inv_l));
    } else {
      store_8(col0, 0u, 0u, 0u, 0u);
      store_8(col1, 0u, 0u, 0u, 0u);
    }

    if (p.return_lse != 0u && lane == 0u) {
      const float lse_val = (total_l > 0.0f) ? ((m_max + log2f(total_l)) * kLn2) : -INFINITY;
      p.out_lse[int64_t(t_idx) * p.lse_stride_t + int64_t(h_glob) * p.lse_stride_h] = lse_val;
    }
  }

  pdl_trigger_secondary();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Launch Helpers & TVM-FFI Entrypoint (`RunSparseMlaFp8Ds`)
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
      sparse_mla_fp8_ds_kernel<kN, kSplitKV>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes)));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    done[dev_id].store(1u, std::memory_order_release);
  }
}

template <uint32_t kN, bool kSplitKV>
inline void launch_ds_impl(
    const SparseMlaDsParams& p, const CUtensorMap& q_tmap, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(SparseMlaDsSmem<kN>));
  ensure_smem_configured<kN, kSplitKV>(dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  const uint32_t total_tasks = p.T * p.num_h_blocks;
  const uint32_t grid_x = kSplitKV ? p.split_grid_ctas : ((total_tasks < sm_count) ? total_tasks : sm_count);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(kDsBlockThreads<kN>, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, sparse_mla_fp8_ds_kernel<kN, kSplitKV>, p, q_tmap));

  if constexpr (kSplitKV) {
    const uint32_t total_pairs = (p.rem_tasks * kN + 1u) / 2u;
    const uint32_t max_cmb_ctas = sm_count * 16u;
    const uint32_t cmb_grid = (total_pairs < max_cmb_ctas) ? total_pairs : max_cmb_ctas;
    cudaLaunchConfig_t cmb_cfg{};
    cmb_cfg.gridDim = dim3(cmb_grid, 1u, 1u);
    cmb_cfg.blockDim = dim3(64u, 1u, 1u);
    cmb_cfg.dynamicSmemBytes = 0;
    cmb_cfg.stream = stream;
    cmb_cfg.attrs = &pdl_attr;
    cmb_cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cmb_cfg, sparse_mla_fp8_ds_combine_kernel, p));
  }
}

template <uint32_t kN>
inline void dispatch_ds_split(
    const SparseMlaDsParams& p, const CUtensorMap& q_tmap, uint32_t sm_count, int dev_id, cudaStream_t stream) {
  if (p.split_grid_ctas > 0u) {
    launch_ds_impl<kN, true>(p, q_tmap, sm_count, dev_id, stream);
  } else {
    launch_ds_impl<kN, false>(p, q_tmap, sm_count, dev_id, stream);
  }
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

inline uint32_t compute_pow2_shift(uint32_t x) {
  if (x == 0u || (x & (x - 1u)) != 0u) return 0xFFFFFFFFu;
  uint32_t s = 0u;
  while ((x >> s) > 1u) ++s;
  return s;
}

void RunSparseMlaFp8Ds(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv_cache_u8,
    tvm::ffi::TensorView physical_topk,
    tvm::ffi::TensorView valid_counts,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    int64_t block_stride_bytes,
    int64_t block_stride_rows,
    int32_t has_valid_counts,
    int32_t has_out_lse,
    int32_t num_splits) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK(is_bf16(q) && is_bf16(out));
  TVM_FFI_ICHECK(is_u8(kv_cache_u8) && is_u8(workspace_u8));
  TVM_FFI_ICHECK(is_i32(physical_topk));

  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  const int64_t T64 = q.size(0);
  const int64_t H64 = q.size(1);
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kHeadDim));
  TVM_FFI_ICHECK_EQ(q.stride(2), 1);

  TVM_FFI_ICHECK_EQ(kv_cache_u8.ndim(), 3);
  TVM_FFI_ICHECK_GE(kv_cache_u8.size(1), 1);
  TVM_FFI_ICHECK_EQ(kv_cache_u8.size(2), static_cast<int64_t>(kDsRowBytes));
  TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(2), 1);
  TVM_FFI_ICHECK_EQ(kv_cache_u8.stride(1), static_cast<int64_t>(kDsRowBytes));
  TVM_FFI_ICHECK_GE(block_stride_bytes, kv_cache_u8.size(1) * static_cast<int64_t>(kDsRowBytes));
  TVM_FFI_ICHECK_EQ(block_stride_bytes & 15LL, 0LL);
  TVM_FFI_ICHECK_GE(block_stride_rows, 1);

  TVM_FFI_ICHECK_EQ(physical_topk.ndim(), 2);
  TVM_FFI_ICHECK_EQ(physical_topk.size(0), T64);
  TVM_FFI_ICHECK_GE(physical_topk.size(1), 0);
  const int64_t K64 = physical_topk.size(1);
  TVM_FFI_ICHECK(K64 <= 1 || physical_topk.stride(1) == 1);

  if (has_valid_counts != 0) {
    TVM_FFI_ICHECK(is_i32(valid_counts) && valid_counts.ndim() == 1 && valid_counts.IsContiguous());
    TVM_FFI_ICHECK_EQ(valid_counts.size(0), T64);
  }

  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.size(0), T64);
  TVM_FFI_ICHECK_EQ(out.size(1), H64);
  TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kLatentDim));
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(is_fp32(out_lse) && out_lse.ndim() == 2);
    TVM_FFI_ICHECK_EQ(out_lse.size(0), T64);
    TVM_FFI_ICHECK_EQ(out_lse.size(1), H64);
  }

  TVM_FFI_ICHECK_GE(num_splits, 1);
  TVM_FFI_ICHECK(std::isfinite(sm_scale));

  if (T64 == 0) {
    return;
  }

  const int64_t q_stride_t_bytes = q.stride(0) * 2;
  const int64_t q_stride_h_bytes = q.stride(1) * 2;
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK(T64 <= 1 || (q_stride_t_bytes & 15) == 0);
  TVM_FFI_ICHECK(H64 <= 1 || (q_stride_h_bytes & 15) == 0);
  if (kv_cache_u8.size(0) > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u, 0u);
  }
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(out.stride(0)) * 2ull) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(out.stride(1)) * 2ull) & 15ull) == 0ull);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  const uint32_t T = static_cast<uint32_t>(T64);
  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t K = static_cast<uint32_t>(K64);
  const uint32_t bsr = static_cast<uint32_t>(block_stride_rows);

  const SplitSchedule sched = compute_split_schedule(T, H, K, sm_count);
  const uint32_t bh = sched.bh;
  const uint32_t num_h_blocks = sched.num_h_blocks;
  TVM_FFI_ICHECK_EQ(static_cast<uint32_t>(num_splits), sched.use_split ? sched.num_slots : 1u)
      << "sparse_mla_fwd_fp8_ds split schedule mismatch between Python planner and C++ runtime";

  const WorkspaceLayout ws_layout = compute_workspace_layout(sched);
  __nv_bfloat16* partial_out = nullptr;
  float* partial_m = nullptr;
  float* partial_l = nullptr;
  if (sched.use_split) {
    TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
    const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t ws_aligned = (ws_addr + 255ull) & ~255ull;
    const uint64_t align_pad = static_cast<uint64_t>(ws_aligned - ws_addr);
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), align_pad + ws_layout.total_bytes)
        << "sparse_mla_fwd_fp8_ds workspace_u8 too small";
    uint8_t* ws = reinterpret_cast<uint8_t*>(ws_aligned);
    partial_out = reinterpret_cast<__nv_bfloat16*>(ws + ws_layout.partial_out_off);
    partial_m = reinterpret_cast<float*>(ws + ws_layout.partial_m_off);
    partial_l = reinterpret_cast<float*>(ws + ws_layout.partial_l_off);
  }

  SparseMlaDsParams p{};
  p.kv_base = static_cast<const uint8_t*>(kv_cache_u8.data_ptr());
  p.physical_topk = static_cast<const int32_t*>(physical_topk.data_ptr());
  p.valid_counts = (has_valid_counts != 0) ? static_cast<const int32_t*>(valid_counts.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  p.partial_out = partial_out;
  p.partial_m = partial_m;
  p.partial_l = partial_l;

  p.kv_block_stride_bytes = block_stride_bytes;
  p.topk_stride_t = physical_topk.stride(0);
  p.out_stride_t = out.stride(0);
  p.out_stride_h = out.stride(1);
  p.lse_stride_t = (has_out_lse != 0) ? out_lse.stride(0) : 0;
  p.lse_stride_h = (has_out_lse != 0) ? out_lse.stride(1) : 0;

  p.T = T;
  p.H = H;
  p.K_topk = K;
  p.bh = bh;
  p.num_h_blocks = num_h_blocks;
  p.max_chunks = sched.max_chunks;
  p.full_waves = sched.full_waves;
  p.full_tasks = sched.full_tasks;
  p.rem_tasks = sched.rem_tasks;
  p.split_grid_ctas = sched.use_split ? sched.grid_ctas : 0u;
  p.tail_ctas = sched.tail_ctas;
  p.tail_mode = sched.tail_mode;
  p.tail_q = sched.tail_q;
  p.tail_r = sched.tail_r;
  p.block_stride_rows = bsr;
  p.bsr_shift = compute_pow2_shift(bsr);
  p.linear_kv = (block_stride_bytes == int64_t(bsr) * int64_t(kDsRowBytes)) ? 1u : 0u;
  p.has_valid_counts = (has_valid_counts != 0) ? 1u : 0u;
  p.return_lse = (has_out_lse != 0) ? 1u : 0u;
  p.sm_scale_log2 = static_cast<float>(sm_scale * kLog2ED);

  CUtensorMap q_tmap{};
  {
    const uint64_t gdim[3] = {static_cast<uint64_t>(kHeadDim), static_cast<uint64_t>(H64), static_cast<uint64_t>(T64)};
    const uint64_t q_str_h = (H64 > 1) ? static_cast<uint64_t>(q_stride_h_bytes) : static_cast<uint64_t>(kHeadDim * 2u);
    const uint64_t q_str_t = (T64 > 1) ? static_cast<uint64_t>(q_stride_t_bytes) : (static_cast<uint64_t>(H64) * q_str_h);
    const uint64_t gstr[2] = {q_str_h, q_str_t};
    const uint32_t bdim[3] = {64u, bh, 1u};
    const uint32_t estr[3] = {1u, 1u, 1u};
    CUresult tma_res = cuTensorMapEncodeTiled(
        &q_tmap,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        3,
        const_cast<void*>(q.data_ptr()),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TVM_FFI_ICHECK_EQ(tma_res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed for sparse_mla_fwd_fp8_ds Q";
  }

  switch (bh) {
    case 16u: dispatch_ds_split<16u>(p, q_tmap, sm_count, dev_id, stream); break;
    case 32u: dispatch_ds_split<32u>(p, q_tmap, sm_count, dev_id, stream); break;
    case 48u: dispatch_ds_split<48u>(p, q_tmap, sm_count, dev_id, stream); break;
    case 64u: dispatch_ds_split<64u>(p, q_tmap, sm_count, dev_id, stream); break;
    default:  dispatch_ds_split<96u>(p, q_tmap, sm_count, dev_id, stream); break;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSparseMlaFp8Ds);
