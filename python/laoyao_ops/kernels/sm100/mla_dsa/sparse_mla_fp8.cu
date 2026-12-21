// Blackwell SM100/SM103 Sparse MLA Forward Core — Plain FP8 E4M3FN (576 B/tok: 512 latent + 64 RoPE).
//
// Microarchitecture (zero shape whitelists, native H=96 zero head-padding, 100% CUDA Graph safe):
//   - Transposed tcgen05 geometry (Keys / Latent-D on M=128, Heads on N=kN in {16, 32, 48, 64, 96}):
//       * Native H=96 runs as 1 CTA with N=96 -> ZERO head padding and 1x HBM KV load!
//       * Native H=48, 64, 32, 16 run as 1 CTA; H=128 as 2 CTAs (N=64); arbitrary H >= 1 predicated/TMA-OOB-zeroed.
//   - Persistent 5-Warp-Group (640t for kN in {32, 64, 96}; 4-WG/512t for kN in {16, 48}) SM103 tcgen05 kernel:
//       * Persistent strided-wave outer loop (!kSplitKV): 1x TMEM/mbar init per SM, all 148 SMs share the same
//         L2 KV working set per wave, overlaps Q(t+1) 3D TMA, KV(t+1, 0..1) cp.async, & QK(t+1, 0) w/ Epilogue(t).
//       * Softmax/Epilogue (2 WGs, 256t @ 168 regs/t): Fast-path lazy-max Online Softmax (4-bit FP8 E4M3FN
//         headroom -> 1-instr bar.red.or.pred skips 48x CREDUX + m_warp + m_run on ~98% of chunks; 12x LDS.128
//         bias broadcast -> 0 SHFL.IDX; 5x-fewer-SHFL reduce-scatter l_acc) + zero-SMEM zero-barrier direct
//         STG.32.CS Epilogue (L2-cached STG.32 on Split-KV partial_out).
//       * KV_V Producer (2 WGs, 8 warps = 256t @ 40 regs/t): Continuous cross-token 2-part split KV_V pipeline
//         (Part 0 = d=0..1 released mid-PV & signaled via cp_async_wait_group<1> while Part 1 = d=2..3 is in flight).
//       * Control WG (1 WG @ 64 regs/t):
//           - Warp 0 (kMmaWarp, 1 elected thread): Paired ping-pong pe-first 2-part tcgen05.mma issuer.
//           - Warp 1 (kTmaWarp, 1 elected thread): 3D TMA Q_v (SW128) + Q_pe (SW64) pipelined via mbar_q_empty.
//           - Warps 2-3 (kPeWarp0..1, 64t): Dedicated KV_PE Producer (64 B/row, released right after QK -> 0 wait!).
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
constexpr uint32_t kSmemBudget = 227u * 1024u;
constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kProdWarps = 8u;
constexpr uint32_t kProdThreads = kProdWarps * 32u;   // 256 (2 Producer WGs, 16 contiguous rows/warp exact!)

template <uint32_t kN>
constexpr uint32_t kFp8SoftWGs = (kN % 32u == 0u) ? 2u : 1u;

// Full warp-group (128t) granularity for hardware setmaxnreg: Soft WGs + 2 Prod WGs + 1 Control WG.
template <uint32_t kN>
constexpr uint32_t kFp8BlockThreads = (kFp8SoftWGs<kN> + 2u + 1u) * 128u;

[[maybe_unused]] constexpr float kLog2E = 1.4426950408889634074f;
[[maybe_unused]] constexpr float kLn2 = 0.69314718055994530942f;
// FP8 E4M3FN max = 448.0 = 28.0 * 2^4: 4.0-bit lazy-rescale headroom -> fast-path skips CREDUX on ~98%+ of chunks!
[[maybe_unused]] constexpr float kLazyMargin = 4.0f;
[[maybe_unused]] constexpr float kLog2PScale = 4.8073549220576041076f;  // log2(28.0) = log2(448/16)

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
  uint32_t q_sm;
  uint32_t r_sm;
  bool use_split;
};

// Surgical Tail-Split Persistent Split-KV schedule matching Python `sparse_mla_fp8_workspace_bytes`
// (100% host-shape deterministic, 0 metadata copies, CUDA Graph safe):
//   - Full waves (`full_waves * sm_count` tasks) run unsplit FIRST (strided-wave L2 sharing, direct to `out`).
//   - When `1 <= rem_tasks <= sm_count / 2`, each remainder task gets `q_sm` or `q_sm + 1` dedicated SMs
//     (`>= 2` parts/task, `<= 1` tail segment/SM -> ZERO 3rd segments, `slot = blockIdx.x`, <= 14.5 MB L2-hot!).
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
  if (rem_tasks == 0u || uint64_t(rem_tasks) * 2ull > uint64_t(sm_count) || full_waves > 0xFFFFFFFFull) {
    return s;
  }
  const uint64_t W_tail64 = uint64_t(rem_tasks) * uint64_t(s.max_chunks);
  const uint32_t G_tail = static_cast<uint32_t>((W_tail64 < sm_count) ? W_tail64 : sm_count);
  const uint32_t q_sm = G_tail / rem_tasks;
  const uint32_t tail_max_chunks = (s.max_chunks + q_sm - 1u) / q_sm;
  if (tail_max_chunks >= s.max_chunks) {
    return s;
  }
  const uint64_t nosplit_chunks = (full_waves + 1ull) * uint64_t(s.max_chunks);
  const uint64_t saved = uint64_t(s.max_chunks - tail_max_chunks);
  if (saved < 3ull || saved * 16ull < nosplit_chunks) {
    return s;
  }
  s.use_split = true;
  s.full_waves = static_cast<uint32_t>(full_waves);
  s.full_tasks = static_cast<uint32_t>(full_waves * sm_count);
  s.rem_tasks = rem_tasks;
  s.tail_ctas = G_tail;
  s.grid_ctas = (full_waves > 0ull) ? sm_count : G_tail;
  s.q_sm = q_sm;
  s.r_sm = G_tail % rem_tasks;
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
  if (!s.use_split || s.tail_ctas == 0u) {
    return l;
  }
  const uint64_t rows = uint64_t(s.tail_ctas) * uint64_t(s.bh);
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
  __nv_bfloat16* partial_out;       // [num_slots, bh, 512] normalized BF16 (when use_split)
  float* partial_m;                 // [num_slots, bh] FP32 (when use_split)
  float* partial_l;                 // [num_slots, bh] FP32 (when use_split)

  int64_t kv_block_stride_bytes;
  int64_t kv_tok_stride_bytes;
  int64_t topk_stride_t;
  int64_t out_stride_t;
  int64_t out_stride_h;
  int64_t lse_stride_t;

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
  uint32_t q_sm;
  uint32_t r_sm;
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
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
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

__device__ __forceinline__ void cp_async_cg_16_no_l2(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;"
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

__device__ __forceinline__ void fma2_rn(
    float& a0, float& a1, float b0, float b1, float c0, float c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rc, rd;\n\t"
      "mov.b64 ra, {%0, %1};\n\t"
      "mov.b64 rb, {%2, %3};\n\t"
      "mov.b64 rc, {%4, %5};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "+f"(a0), "+f"(a1)
      : "f"(b0), "f"(b1), "f"(c0), "f"(c1));
}

__device__ __forceinline__ void add2_rn(float& a0, float& a1, float b0, float b1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%0, %1};\n\t"
      "mov.b64 rb, {%2, %3};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "+f"(a0), "+f"(a1)
      : "f"(b0), "f"(b1));
}

__device__ __forceinline__ void mul2_rn(
    float a0, float a1, float b0, float b1, float& c0, float& c1) {
  asm("{\n\t"
      ".reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\t"
      "mov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\t"
      "mov.b64 {%0, %1}, rd;\n\t"
      "}"
      : "=f"(c0), "=f"(c1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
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
  alignas(128) uint8_t kv_v[2][4][kChunk][128]; // 131,072 B (continuous cross-token 2-stage KV_V ring!)
  alignas(128) uint8_t kv_pe[kChunk][64];       //   8,192 B (1-stage SW64 KV_PE: released right after 2 PE MMAs!)
  alignas(128) uint8_t pt[2][kChunk][128];      //  32,768 B (2-stage SW128 P^T[128, 128] -> 0 PV wait in Softmax!)
  alignas(128) uint8_t q_v[4][kN][128];         //  49,152 B (kN=96)
  alignas(128) uint8_t q_pe[kN][64];            //   6,144 B (kN=96)
  alignas(16) uint16_t key_valid_u16[2][8];     //      32 B (per-stage 128-key validity bitmask from 8 Prod warps!)
  alignas(16) float m_warp[4][kN];              //   1,536 B (reused for final l_acc reduction)
  alignas(16) float bias_wg[kFp8SoftWGs<kN>][kN / kFp8SoftWGs<kN>];    // 384 B (WG broadcast LDS.128 -> 0 SHFL.IDX!)
  alignas(16) float delta_wg[kFp8SoftWGs<kN>][kN / kFp8SoftWGs<kN>];   // 384 B (slow-path bias delta broadcast)
  alignas(16) float m_run[kN];                  //     384 B (written once before epilogue)
  alignas(16) float l_run[kN];                  //     384 B (written once before epilogue)
  alignas(16) float alpha[kN];                  //     384 B (epilogue inv_l = k_scale / l_val)
  alignas(8) uint64_t mbar_kv_full_p0[2];       // kv_v[st][0..1] + key_valid_u16[st] ready
  alignas(8) uint64_t mbar_kv_full_p1[2];       // kv_v[st][2..3] ready
  alignas(8) uint64_t mbar_kv_empty_p0[2];      // PV finished d=0..1 of stage st
  alignas(8) uint64_t mbar_kv_empty_p1[2];      // PV finished d=2..3 of stage st
  alignas(8) uint64_t mbar_pe_full;             // kv_pe ready (from Control-WG Warps 2-3!)
  alignas(8) uint64_t mbar_pe_empty;            // QK finished 2 PE MMAs on kv_pe
  alignas(8) uint64_t mbar_q_ready;
  alignas(8) uint64_t mbar_q_empty;
  alignas(8) uint64_t mbar_qk_done[2];
  alignas(8) uint64_t mbar_s_free;
  alignas(8) uint64_t mbar_p_ready[2];
  alignas(8) uint64_t mbar_pv_done[2];
  alignas(4) uint32_t tmem_base;
  alignas(4) uint32_t tail_t_idx;
  alignas(4) uint32_t tail_h_base;
  alignas(4) uint32_t tail_start;
  alignas(4) uint32_t tail_end;
  alignas(4) uint32_t tail_chunks;
};

static_assert(sizeof(SparseMlaFp8Smem<16>) <= kSmemBudget, "FP8 kN=16 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<32>) <= kSmemBudget, "FP8 kN=32 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<48>) <= kSmemBudget, "FP8 kN=48 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<64>) <= kSmemBudget, "FP8 kN=64 SMEM exceeds 227 KiB");
static_assert(sizeof(SparseMlaFp8Smem<96>) <= kSmemBudget, "FP8 kN=96 SMEM exceeds 227 KiB");

// ---------------------------------------------------------------------------
// Main Sparse MLA FP8 SM103 tcgen05 Kernel (`kN in {16, 32, 48, 64, 96}`)
// ---------------------------------------------------------------------------

#if LAOYAO_SM100_SPECIFIC_ARCH

template <uint32_t kN>
__device__ __forceinline__ uint32_t load_nosplit_range_fp8(
    const SparseMlaFp8Params& p, uint32_t task_id, uint32_t& t_idx, uint32_t& h_base,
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
__device__ __forceinline__ uint32_t compute_my_tail_fp8(
    const SparseMlaFp8Params& p, uint32_t bid, uint32_t& t_idx, uint32_t& h_base,
    uint32_t& split_start, uint32_t& split_end) {
  const uint32_t rel_k = owner_cta(bid, p.q_sm, p.r_sm);
  const uint32_t b_first = cta_chunk_start(rel_k, p.q_sm, p.r_sm);
  const uint32_t n_parts = cta_chunk_start(rel_k + 1u, p.q_sm, p.r_sm) - b_first;
  const uint32_t part_id = bid - b_first;
  const uint32_t task_id = p.full_tasks + rel_k;
  t_idx = task_id / p.num_h_blocks;
  h_base = (task_id - t_idx * p.num_h_blocks) * kN;
  int32_t valid_len_i = static_cast<int32_t>(p.K_topk);
  if (p.has_valid_counts != 0u) {
    int32_t vc = p.valid_counts[t_idx];
    if (vc < 0) vc = 0;
    if (vc < valid_len_i) valid_len_i = vc;
  }
  const uint32_t valid_len = static_cast<uint32_t>(valid_len_i);
  const uint32_t cq = p.max_chunks / n_parts;
  const uint32_t cr = p.max_chunks % n_parts;
  const uint32_t c_lo = cta_chunk_start(part_id, cq, cr);
  const uint32_t c_hi = cta_chunk_start(part_id + 1u, cq, cr);
  split_start = c_lo * kChunk;
  split_end = c_hi * kChunk;
  if (split_start > valid_len) split_start = valid_len;
  if (split_end > valid_len) split_end = valid_len;
  const uint32_t mine = split_end - split_start;
  return (mine + kChunk - 1u) / kChunk;
}

template <uint32_t kN, bool kSplitKV>
__device__ __forceinline__ uint32_t load_seg_fp8(
    const SparseMlaFp8Params& p, const SparseMlaFp8Smem<kN>& smem, uint32_t seg,
    uint32_t& t_idx, uint32_t& h_base, uint32_t& split_start, uint32_t& split_end) {
  if constexpr (kSplitKV) {
    if (seg >= p.full_waves) {
      t_idx = smem.tail_t_idx;
      h_base = smem.tail_h_base;
      split_start = smem.tail_start;
      split_end = smem.tail_end;
      return smem.tail_chunks;
    }
    return load_nosplit_range_fp8<kN>(p, blockIdx.x + seg * gridDim.x, t_idx, h_base, split_start, split_end);
  } else {
    return load_nosplit_range_fp8<kN>(p, seg, t_idx, h_base, split_start, split_end);
  }
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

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
  constexpr uint32_t kPeWarp0 = kMmaWarp + 2u;
  constexpr uint32_t kPeThreads = 64u;
  constexpr uint32_t kTileH = 16u;
  constexpr uint32_t kWgHeads = kN / kSoftWGs;
  constexpr uint32_t kWgHTiles = kWgHeads / kTileH;
  // Hardware register redistribution (zero stack spills in Softmax, Producer, AND Control/MMA!):
  //   kSoftWGs=2 (640t = 5 WGs x  96 = 480 pool): 2*168 + 2*40 + 64 = 480 <= 480!
  //   kSoftWGs=1 (512t = 4 WGs x 128 = 512 pool): 1*192 + 2*48 + 64 = 352 <= 512!
  constexpr uint32_t kSoftRegs = (kSoftWGs == 2u) ? 168u : 192u;
  constexpr uint32_t kProdRegs = (kSoftWGs == 2u) ? 40u : 48u;
  constexpr uint32_t kCtrlRegs = 64u;

  extern __shared__ __align__(128) uint8_t smem_raw[];

  pdl_wait_primary();

  // Fast empty-split exit when this CTA owns only 1 tail split segment and it is empty
  if constexpr (kSplitKV) {
    if (p.full_waves == 0u) {
      uint32_t t0, h0, ss0, se0;
      if (compute_my_tail_fp8<kN>(p, blockIdx.x, t0, h0, ss0, se0) == 0u) {
        if (threadIdx.x < kN && (h0 + threadIdx.x) < p.H) {
          const int64_t row_idx = int64_t(blockIdx.x) * int64_t(kN) + int64_t(threadIdx.x);
          p.partial_m[row_idx] = -INFINITY;
          p.partial_l[row_idx] = 0.0f;
        }
        pdl_trigger_secondary();
        return;
      }
    }
  }

  // Initialize mbarriers, precompute tail segment once in SMEM, & allocate TMEM ONCE per persistent CTA!
  if (threadIdx.x == 0u) {
    auto& smem_init = *reinterpret_cast<SparseMlaFp8Smem<kN>*>(smem_raw);
    if constexpr (kSplitKV) {
      if (blockIdx.x < p.tail_ctas) {
        uint32_t tt, th, ts, te;
        const uint32_t tc = compute_my_tail_fp8<kN>(p, blockIdx.x, tt, th, ts, te);
        smem_init.tail_t_idx = tt;
        smem_init.tail_h_base = th;
        smem_init.tail_start = ts;
        smem_init.tail_end = te;
        smem_init.tail_chunks = tc;
      }
    }
    mbar_init(&smem_init.mbar_kv_full_p0[0], kProdThreads);
    mbar_init(&smem_init.mbar_kv_full_p0[1], kProdThreads);
    mbar_init(&smem_init.mbar_kv_full_p1[0], kProdThreads);
    mbar_init(&smem_init.mbar_kv_full_p1[1], kProdThreads);
    mbar_init(&smem_init.mbar_kv_empty_p0[0], 1u);
    mbar_init(&smem_init.mbar_kv_empty_p0[1], 1u);
    mbar_init(&smem_init.mbar_kv_empty_p1[0], 1u);
    mbar_init(&smem_init.mbar_kv_empty_p1[1], 1u);
    mbar_init(&smem_init.mbar_pe_full, kPeThreads);
    mbar_init(&smem_init.mbar_pe_empty, 1u);
    mbar_init(&smem_init.mbar_q_ready, 1u);
    mbar_init(&smem_init.mbar_q_empty, 1u);
    mbar_init(&smem_init.mbar_qk_done[0], 1u);
    mbar_init(&smem_init.mbar_qk_done[1], 1u);
    mbar_init(&smem_init.mbar_s_free, kSoftThreads);
    mbar_init(&smem_init.mbar_p_ready[0], kSoftThreads);
    mbar_init(&smem_init.mbar_p_ready[1], kSoftThreads);
    mbar_init(&smem_init.mbar_pv_done[0], 1u);
    mbar_init(&smem_init.mbar_pv_done[1], 1u);
    fence_barrier_init();
  }
  if ((threadIdx.x >> 5) == kMmaWarp) {
    auto& smem_tmem = *reinterpret_cast<SparseMlaFp8Smem<kN>*>(smem_raw);
    tmem_alloc(&smem_tmem.tmem_base, kTmemCols);
    tmem_relinquish();
  }
  __syncthreads();

  auto& smem = *reinterpret_cast<SparseMlaFp8Smem<kN>*>(smem_raw);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  if (warp < kSoftWarps) {
    // =========================================================================
    // ROLE 1: Softmax/Epilogue Warp Groups (strided-wave persistent outer loop,
    //         1-barrier Softmax w/ per-warp LDS.128 bias broadcast & direct smem.pt write,
    //         XOR-swizzled 0-bank-conflict tc_ld_x16 1-warp/head STG.128 Epilogue!)
    // =========================================================================
    setmaxnreg_inc<kSoftRegs>();
    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t wg = (kSoftWGs > 1u) ? (warp >> 2) : 0u;
    const uint32_t w_loc = warp & 3u;
    const uint32_t tid_loc = tid & 127u;
    const uint32_t wg_h_start = wg * kWgHeads;
    const uint32_t wg_ht_start = wg * kWgHTiles;

    const float q_scale = (p.use_q_scale_tensor != 0u) ? p.q_scale_ptr[0] : p.q_scale_val;
    const float k_scale_init = (p.use_k_scale_tensor != 0u) ? p.k_scale_ptr[0] : p.k_scale_val;
    const float softmax_scale_log2 = p.sm_scale * q_scale * k_scale_init * kLog2E;

    const uint32_t tmem_s = tmem_base + 4u * kN;
    const uint32_t pt_row_sw = lane & 7u;

    const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
    const uint32_t loop_end =
        kSplitKV ? (p.full_waves + ((blockIdx.x < p.tail_ctas) ? 1u : 0u)) : (p.T * p.num_h_blocks);
    const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
    uint32_t qk_seq = 0u;

    for (uint32_t task = loop_start; task < loop_end; task += loop_step) {
      uint32_t num_chunks;
      {
        uint32_t t0, h0, ss0, se0;
        num_chunks = load_seg_fp8<kN, kSplitKV>(p, smem, task, t0, h0, ss0, se0);
        if (num_chunks == 0u) {
          if constexpr (kSplitKV) {
            if (task >= p.full_waves) {
              if (tid_loc < kWgHeads) {
                const uint32_t h_loc = wg_h_start + tid_loc;
                if (h0 + h_loc < p.H) {
                  const int64_t row_idx = int64_t(blockIdx.x) * int64_t(kN) + int64_t(h_loc);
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
                lse_tok[h_glob] = -INFINITY;
              }
            }
          }
          continue;
        }
      }

      constexpr float kXThresh = kLog2PScale + kLazyMargin - 1e-3f;
      float m_run_0 = -INFINITY;
      float m_run_1 = -INFINITY;
      uint32_t need_init = 1u;
      float l_acc[kWgHTiles][kTileH];
#pragma unroll
      for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
#pragma unroll
        for (uint32_t j = 0u; j < kTileH; ++j) {
          l_acc[ht][j] = 0.0f;
        }
      }

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t qk_st = qk_seq & 1u;
        const uint32_t qk_par = (qk_seq >> 1) & 1u;

        // Wait QK(c), drain S^T into registers, and release tmem_s on even chunks for QK(c+1)!
        mbar_wait_cta(&smem.mbar_qk_done[qk_st], qk_par);
        tc_fence_after();

        float s_all[kWgHTiles][kTileH];
#pragma unroll
        for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
          tc_ld_32x32b_x16(tmem_s + wg_h_start + ht * kTileH, s_all[ht]);
        }
        const uint32_t vmask = reinterpret_cast<const uint32_t*>(smem.key_valid_u16[qk_st])[w_loc];
        const bool key_valid = ((vmask >> lane) & 1u) != 0u;
        tc_wait_ld();
        if ((c & 1u) == 0u && c + 1u < num_chunks) {
          tc_fence_before();
          mbar_arrive(&smem.mbar_s_free);
        }

        // Mask invalid keys once when warp is not 100% valid
        const bool all_valid = (vmask == 0xFFFFFFFFu);
        if (!all_valid) {
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
#pragma unroll
            for (uint32_t j = 0u; j < kTileH; ++j) {
              s_all[ht][j] = key_valid ? s_all[ht][j] : -INFINITY;
            }
          }
        }

        auto emit_pass2 = [&]() {
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            uint32_t packed[4];
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j0 = 4u * q4;
              const float p0 = fast_exp2(s_all[ht][j0 + 0u]);
              const float p1 = fast_exp2(s_all[ht][j0 + 1u]);
              const float p2 = fast_exp2(s_all[ht][j0 + 2u]);
              const float p3 = fast_exp2(s_all[ht][j0 + 3u]);
              packed[q4] = pack_f32x4_to_e4m3x4(p0, p1, p2, p3);
              add2_rn(l_acc[ht][j0 + 0u], l_acc[ht][j0 + 1u], p0, p1);
              add2_rn(l_acc[ht][j0 + 2u], l_acc[ht][j0 + 3u], p2, p3);
            }
            reinterpret_cast<uint4*>(smem.pt[qk_st][tid_loc])[(wg_ht_start + ht) ^ pt_row_sw] =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
          }
          fence_proxy_async_shared();
          tc_fence_before();
          mbar_arrive(&smem.mbar_p_ready[qk_st]);
          ++qk_seq;
        };

        // Half-LDS fused fast-path (c >= 1): 4-wide preloaded LDS.128 neg-bias + FFMA2 + 4-way FMNMX tree + bar.red.or!
        const bool transformed = (c > 0u) && (need_init == 0u);
        if (transformed) {
          float ms0 = -INFINITY, ms1 = -INFINITY, ms2 = -INFINITY, ms3 = -INFINITY;
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            float4 bv[4];
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              bv[q4] = *reinterpret_cast<const float4*>(&smem.bias_wg[wg][ht * kTileH + 4u * q4]);
            }
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j0 = 4u * q4;
              fma2_rn(s_all[ht][j0 + 0u], s_all[ht][j0 + 1u], softmax_scale_log2, softmax_scale_log2, bv[q4].x, bv[q4].y);
              fma2_rn(s_all[ht][j0 + 2u], s_all[ht][j0 + 3u], softmax_scale_log2, softmax_scale_log2, bv[q4].z, bv[q4].w);
              const float qmax = fmaxf(fmaxf(s_all[ht][j0 + 0u], s_all[ht][j0 + 1u]),
                                       fmaxf(s_all[ht][j0 + 2u], s_all[ht][j0 + 3u]));
              if (q4 == 0u)      ms0 = fmaxf(ms0, qmax);
              else if (q4 == 1u) ms1 = fmaxf(ms1, qmax);
              else if (q4 == 2u) ms2 = fmaxf(ms2, qmax);
              else               ms3 = fmaxf(ms3, qmax);
            }
          }
          const float max_s = fmaxf(fmaxf(ms0, ms1), fmaxf(ms2, ms3));
          if (bar_red_or_wg(wg, static_cast<uint32_t>(max_s > kXThresh)) == 0u) {
            emit_pass2();
            continue;
          }
        }

        {
          // Slow path (c == 0 or rare >4-bit max jump): exact CREDUX + m_run/bias/delta update + TMEM rescale
#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
            const uint32_t h_off = wg_h_start + ht * kTileH;
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j0 = 4u * q4;
              const float wm0 = redux_max_f32(s_all[ht][j0 + 0u]);
              const float wm1 = redux_max_f32(s_all[ht][j0 + 1u]);
              const float wm2 = redux_max_f32(s_all[ht][j0 + 2u]);
              const float wm3 = redux_max_f32(s_all[ht][j0 + 3u]);
              if (lane == 0u) {
                *reinterpret_cast<float4*>(&smem.m_warp[w_loc][h_off + j0]) =
                    make_float4(wm0, wm1, wm2, wm3);
              }
            }
          }
          bar_sync_wg(wg);

          auto update_m_run = [&](uint32_t lane_lim, uint32_t h_off_loc, float& m_run_ref, float& al_out) -> uint32_t {
            al_out = 1.0f;
            if (lane < lane_lim) {
              const uint32_t h = wg_h_start + h_off_loc + lane;
              const float cm_raw = fmaxf(
                  fmaxf(smem.m_warp[0][h], smem.m_warp[1][h]),
                  fmaxf(smem.m_warp[2][h], smem.m_warp[3][h]));
              const float cm = (cm_raw > -INFINITY)
                                   ? (transformed ? (cm_raw + (m_run_ref - kLog2PScale))
                                                  : (cm_raw * softmax_scale_log2))
                                   : -INFINITY;
              float delta_b = 0.0f;
              if (m_run_ref == -INFINITY) {
                m_run_ref = cm;
              } else if (cm > m_run_ref + kLazyMargin) {
                delta_b = m_run_ref - cm;
                al_out = fast_exp2(delta_b);
                m_run_ref = cm;
              }
              if (w_loc == 0u) {
                smem.bias_wg[wg][h_off_loc + lane] = (m_run_ref > -INFINITY) ? (kLog2PScale - m_run_ref) : 0.0f;
                smem.delta_wg[wg][h_off_loc + lane] = delta_b;
              }
            }
            return (c > 0u) ? __ballot_sync(0xFFFFFFFFu, (lane < lane_lim) && (al_out != 1.0f)) : 0u;
          };

          float my_al_0 = 1.0f, my_al_1 = 1.0f;
          const uint32_t rmask0 = update_m_run(kWgHeads, 0u, m_run_0, my_al_0);
          uint32_t rmask1 = 0u;
          if constexpr (kWgHTiles > 2u) {
            rmask1 = update_m_run(16u, 32u, m_run_1, my_al_1);
          }
          uint32_t my_uninit = ((lane < kWgHeads) && (m_run_0 == -INFINITY)) ? 1u : 0u;
          if constexpr (kWgHTiles > 2u) {
            my_uninit |= ((lane < 16u) && (m_run_1 == -INFINITY)) ? 1u : 0u;
          }
          need_init = (__ballot_sync(0xFFFFFFFFu, my_uninit != 0u) != 0u) ? 1u : 0u;
          bar_sync_wg(wg);

          if ((rmask0 | rmask1) != 0u) {
            if ((c & 1u) != 0u) {
              const uint32_t g_prev = qk_seq - 1u;
              mbar_wait_cta(&smem.mbar_pv_done[g_prev & 1u], (g_prev >> 1) & 1u);
              tc_fence_after();
            }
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

#pragma unroll
          for (uint32_t ht = 0u; ht < kWgHTiles; ++ht) {
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 4u; ++q4) {
              const uint32_t j0 = 4u * q4;
              if (transformed) {
                const float4 dv = *reinterpret_cast<const float4*>(&smem.delta_wg[wg][ht * kTileH + j0]);
                add2_rn(s_all[ht][j0 + 0u], s_all[ht][j0 + 1u], dv.x, dv.y);
                add2_rn(s_all[ht][j0 + 2u], s_all[ht][j0 + 3u], dv.z, dv.w);
              } else {
                const float4 bv = *reinterpret_cast<const float4*>(&smem.bias_wg[wg][ht * kTileH + j0]);
                fma2_rn(s_all[ht][j0 + 0u], s_all[ht][j0 + 1u], softmax_scale_log2, softmax_scale_log2, bv.x, bv.y);
                fma2_rn(s_all[ht][j0 + 2u], s_all[ht][j0 + 3u], softmax_scale_log2, softmax_scale_log2, bv.z, bv.w);
              }
            }
          }
        }
        emit_pass2();
      }

      // Reduce-scatter exact FP32 l_acc across 128 threads/WG ONCE (5x fewer SHFL.BFLY: 16/tile vs 80!)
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
        const float k_scale = (p.use_k_scale_tensor != 0u) ? p.k_scale_ptr[0] : p.k_scale_val;
        auto finalize_head = [&](uint32_t h, float m_val) {
          const float l_val =
              (smem.m_warp[0][h] + smem.m_warp[1][h]) +
              (smem.m_warp[2][h] + smem.m_warp[3][h]);
          smem.m_run[h] = m_val;
          smem.l_run[h] = l_val;
          smem.alpha[h] = (l_val > 0.0f) ? (k_scale / l_val) : 0.0f;
        };
        if (lane < kWgHeads) finalize_head(wg_h_start + lane, m_run_0);
        if constexpr (kWgHTiles > 2u) {
          if (lane < 16u) finalize_head(wg_h_start + 32u + lane, m_run_1);
        }
      }

      // ---- Zero-SMEM, Zero-Barrier Direct Register-to-GMEM STG.32.CS Epilogue ----
      // Each warp's 16 even/odd lane pairs write 64B (2 full 32B sectors) to 2 adjacent heads -> 100% coalesced!
      // Zero SMEM staging, zero epilogue WG barriers, zero bar.sync 4, fire-and-forget async L2-streaming stores!
      const uint32_t g_last_pv = qk_seq - 1u;
      mbar_wait_cta(&smem.mbar_pv_done[g_last_pv & 1u], (g_last_pv >> 1) & 1u);
      tc_fence_after();
      bar_sync_wg(wg);

      // Resolve (t_idx, h_base) AFTER the inner chunk loop so neither consumes registers during Softmax!
      const bool is_split = kSplitKV && (task >= p.full_waves);
      uint32_t t_idx, h_base;
      if (is_split) {
        t_idx = smem.tail_t_idx;
        h_base = smem.tail_h_base;
      } else {
        const uint32_t full_id = kSplitKV ? (blockIdx.x + task * gridDim.x) : task;
        t_idx = full_id / p.num_h_blocks;
        h_base = (full_id - t_idx * p.num_h_blocks) * kN;
      }

      __nv_bfloat16* const out_tok = p.out + int64_t(t_idx) * p.out_stride_t;
      float* const lse_tok = (p.return_lse != 0u) ? (p.out_lse + int64_t(t_idx) * p.lse_stride_t) : nullptr;
      const int64_t slot_base = int64_t(blockIdx.x) * int64_t(kN);

      auto emit_epi_d = [&](const float* r, const float* inv_l, uint32_t h_off, uint32_t d,
                            __nv_bfloat16* dst_base, int64_t dst_stride_h) {
        const uint32_t col2 = d * 128u + (tid_loc & ~1u);
#pragma unroll
        for (uint32_t j2 = 0u; j2 < 8u; ++j2) {
          float a0, a1;
          mul2_rn(r[2u * j2 + 0u], r[2u * j2 + 1u], inv_l[2u * j2 + 0u], inv_l[2u * j2 + 1u], a0, a1);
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
              const float l_val = smem.l_run[h_loc];
              const float m_val = smem.m_run[h_loc];
              const int64_t row_idx = slot_base + int64_t(h_loc);
              p.partial_m[row_idx] = (l_val > 0.0f) ? m_val : -INFINITY;
              p.partial_l[row_idx] = l_val;
            }
          }
        } else if (p.return_lse != 0u && tid_loc < kWgHeads) {
          const uint32_t h_loc = wg_h_start + tid_loc;
          const uint32_t h_glob = h_base + h_loc;
          if (h_glob < p.H) {
            const float l_val = smem.l_run[h_loc];
            const float m_val = smem.m_run[h_loc];
            lse_tok[h_glob] = (l_val > 0.0f) ? ((m_val - kLog2PScale + log2f(l_val)) * kLn2) : -INFINITY;
          }
        }
      } else {
        if (p.return_lse != 0u && tid_loc < kWgHeads) {
          const uint32_t h_loc = wg_h_start + tid_loc;
          const uint32_t h_glob = h_base + h_loc;
          if (h_glob < p.H) {
            const float l_val = smem.l_run[h_loc];
            const float m_val = smem.m_run[h_loc];
            lse_tok[h_glob] = (l_val > 0.0f) ? ((m_val - kLog2PScale + log2f(l_val)) * kLn2) : -INFINITY;
          }
        }
      }
    }
  } else if (warp < kMmaWarp) {
    // =========================================================================
    // ROLE 2: Continuous Cross-Token 2-Part KV_V Producer WGs (8 warps = 256t, 16 rows/warp!)
    //   KV_PE is offloaded to Control-WG Warps 2-3 -> Part 0 (d=0..1) + Part 1 (d=2..3) = 8+8 cp.async only!
    // =========================================================================
    setmaxnreg_dec<kProdRegs>();
    const uint32_t p_warp = warp - kSoftWarps;  // 0..7
    const uint32_t row_base = p_warp * 16u;
    const uint32_t r_sub = lane >> 4;           // 0..1 (2 rows simultaneously per cp.async!)
    const uint32_t d_bit = (lane >> 3) & 1u;    // 0..1 (d=0,1 in Part 0; d=2,3 in Part 1!)
    const uint32_t c8 = lane & 7u;              // 0..7
    const uint32_t g_p0_off = (lane & 15u) * 16u;
    const uint32_t g_p1_off = 256u + g_p0_off;

    struct PrefetchedRows {
      uint32_t g_lo;
      uint32_t g_hi;
      uint32_t valid_mask;
    };

    auto prefetch_chunk = [&](const int32_t* topk_row, uint32_t split_start, uint32_t split_end, uint32_t c)
        -> PrefetchedRows {
      int32_t my_idx = -1;
      if (lane < 16u) {
        const uint32_t j = split_start + c * kChunk + row_base + lane;
        if (j < split_end) my_idx = topk_row[j];
      }
      const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, my_idx >= 0);
      const uintptr_t my_g = reinterpret_cast<uintptr_t>((my_idx >= 0) ? kv_row_ptr(p, my_idx) : p.kv_base);
      return {static_cast<uint32_t>(my_g), static_cast<uint32_t>(my_g >> 32), vmask};
    };

    auto issue_part0 = [&](uint32_t st, const PrefetchedRows& pr) {
      if (lane == 0u) {
        smem.key_valid_u16[st][p_warp] = static_cast<uint16_t>(pr.valid_mask);
      }
#pragma unroll
      for (uint32_t r2 = 0u; r2 < 8u; ++r2) {
        const uint32_t ri = r2 * 2u + r_sub;
        const uint32_t r = row_base + ri;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, pr.g_lo, static_cast<int>(ri));
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, pr.g_hi, static_cast<int>(ri));
        const uint8_t* const g = reinterpret_cast<const uint8_t*>((uint64_t(hi) << 32) | uint64_t(lo));
        const uint32_t src_bytes = ((pr.valid_mask >> ri) & 1u) ? 16u : 0u;
        const uint32_t sw8 = c8 ^ (r & 7u);
        cp_async_cg_16(&smem.kv_v[st][d_bit][r][sw8 * 16u], g + g_p0_off, src_bytes);
      }
      cp_async_commit();
    };

    auto issue_part1 = [&](uint32_t st, const PrefetchedRows& pr) {
#pragma unroll
      for (uint32_t r2 = 0u; r2 < 8u; ++r2) {
        const uint32_t ri = r2 * 2u + r_sub;
        const uint32_t r = row_base + ri;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, pr.g_lo, static_cast<int>(ri));
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, pr.g_hi, static_cast<int>(ri));
        const uint8_t* const g = reinterpret_cast<const uint8_t*>((uint64_t(hi) << 32) | uint64_t(lo));
        const uint32_t src_bytes = ((pr.valid_mask >> ri) & 1u) ? 16u : 0u;
        const uint32_t sw8 = c8 ^ (r & 7u);
        cp_async_cg_16(&smem.kv_v[st][2u + d_bit][r][sw8 * 16u], g + g_p1_off, src_bytes);
      }
      cp_async_commit();
    };

    const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
    const uint32_t loop_end =
        kSplitKV ? (p.full_waves + ((blockIdx.x < p.tail_ctas) ? 1u : 0u)) : (p.T * p.num_h_blocks);
    const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
    uint32_t kv_seq = 0u;
    for (uint32_t task = loop_start; task < loop_end; task += loop_step) {
      uint32_t t_idx, h_base, split_start, split_end;
      const uint32_t num_chunks = load_seg_fp8<kN, kSplitKV>(p, smem, task, t_idx, h_base, split_start, split_end);
      if (num_chunks == 0u) continue;
      const int32_t* const topk_row = p.physical_topk + int64_t(t_idx) * p.topk_stride_t;
      PrefetchedRows pr = prefetch_chunk(topk_row, split_start, split_end, 0u);
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = kv_seq & 1u;
        const uint32_t kv_par = (kv_seq >> 1) & 1u;
        if (kv_seq >= 2u) {
          mbar_wait_cta(&smem.mbar_kv_empty_p0[st], kv_par ^ 1u);
        }
        issue_part0(st, pr);
        if (kv_seq >= 2u) {
          mbar_wait_cta(&smem.mbar_kv_empty_p1[st], kv_par ^ 1u);
        }
        issue_part1(st, pr);
        cp_async_wait_group<1>();
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_full_p0[st]);
        if (c + 1u < num_chunks) {
          pr = prefetch_chunk(topk_row, split_start, split_end, c + 1u);
        }
        cp_async_wait_group<0>();
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_full_p1[st]);
        ++kv_seq;
      }
    }
  } else {
    // =========================================================================
    // ROLE 3: Control Warp Group (64 regs/t):
    //   - warp kMmaWarp:   Persistent Paired Ping-Pong pe-first 2-part tcgen05.mma issuer
    //   - warp kTmaWarp:   Persistent 3D TMA Q[kN, 576] (overlapped w/ Epilogue via mbar_q_empty)
    //   - warps kPeWarp0+: Dedicated KV_PE Producer (64 rows/warp, released immediately after QK!)
    // =========================================================================
    setmaxnreg_dec<kCtrlRegs>();
    const uint32_t loop_start = kSplitKV ? 0u : blockIdx.x;
    const uint32_t loop_end =
        kSplitKV ? (p.full_waves + ((blockIdx.x < p.tail_ctas) ? 1u : 0u)) : (p.T * p.num_h_blocks);
    const uint32_t loop_step = kSplitKV ? 1u : gridDim.x;
    if (warp >= kPeWarp0) {
      const uint32_t pe_w = warp - kPeWarp0;  // 0..1 (64 rows/warp!)
      const uint32_t row_base = pe_w * 64u;
      const uint32_t pe_lane_r = lane >> 2;   // 0..7
      const uint32_t pe_c = lane & 3u;        // 0..3
      const uint32_t g_pe_off = 512u + pe_c * 16u;
      uint32_t pe_seq = 0u;
      for (uint32_t task = loop_start; task < loop_end; task += loop_step) {
        uint32_t t_idx, h_base, split_start, split_end;
        const uint32_t num_chunks = load_seg_fp8<kN, kSplitKV>(p, smem, task, t_idx, h_base, split_start, split_end);
        if (num_chunks == 0u) continue;
        const int32_t* const topk_row = p.physical_topk + int64_t(t_idx) * p.topk_stride_t;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
          const uint32_t j0 = split_start + c * kChunk + row_base + lane;
          const uint32_t j1 = j0 + 32u;
          const int32_t idx0 = (j0 < split_end) ? topk_row[j0] : -1;
          const int32_t idx1 = (j1 < split_end) ? topk_row[j1] : -1;
          const uint32_t vm0 = __ballot_sync(0xFFFFFFFFu, idx0 >= 0);
          const uint32_t vm1 = __ballot_sync(0xFFFFFFFFu, idx1 >= 0);
          const uintptr_t g0 = reinterpret_cast<uintptr_t>((idx0 >= 0) ? kv_row_ptr(p, idx0) : p.kv_base);
          const uintptr_t g1 = reinterpret_cast<uintptr_t>((idx1 >= 0) ? kv_row_ptr(p, idx1) : p.kv_base);
          const uint32_t g0_lo = static_cast<uint32_t>(g0), g0_hi = static_cast<uint32_t>(g0 >> 32);
          const uint32_t g1_lo = static_cast<uint32_t>(g1), g1_hi = static_cast<uint32_t>(g1 >> 32);
          const uint8_t* g0_row[4];
          const uint8_t* g1_row[4];
#pragma unroll
          for (uint32_t g8 = 0u; g8 < 4u; ++g8) {
            const int src_l = static_cast<int>(g8 * 8u + pe_lane_r);
            const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, g0_lo, src_l);
            const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, g0_hi, src_l);
            const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, g1_lo, src_l);
            const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, g1_hi, src_l);
            g0_row[g8] = reinterpret_cast<const uint8_t*>((uint64_t(hi0) << 32) | uint64_t(lo0)) + g_pe_off;
            g1_row[g8] = reinterpret_cast<const uint8_t*>((uint64_t(hi1) << 32) | uint64_t(lo1)) + g_pe_off;
          }
          if (pe_seq > 0u) {
            mbar_wait_cta(&smem.mbar_pe_empty, (pe_seq - 1u) & 1u);
          }
#pragma unroll
          for (uint32_t g8 = 0u; g8 < 4u; ++g8) {
            const uint32_t ri = g8 * 8u + pe_lane_r;
            const uint32_t r0 = row_base + ri;
            const uint32_t r1 = r0 + 32u;
            const uint32_t sw4 = pe_c ^ ((r0 >> 1) & 3u);
            cp_async_cg_16_no_l2(&smem.kv_pe[r0][sw4 * 16u], g0_row[g8], ((vm0 >> ri) & 1u) ? 16u : 0u);
            cp_async_cg_16_no_l2(&smem.kv_pe[r1][sw4 * 16u], g1_row[g8], ((vm1 >> ri) & 1u) ? 16u : 0u);
          }
          cp_async_commit();
          cp_async_wait_group<0>();
          fence_proxy_async_shared();
          mbar_arrive(&smem.mbar_pe_full);
          ++pe_seq;
        }
      }
    } else if (warp == kTmaWarp) {
      if (elect_one()) {
        uint32_t tok_seq = 0u;
        for (uint32_t task = loop_start; task < loop_end; task += loop_step) {
          uint32_t t_idx, h_base, split_start, split_end;
          if (load_seg_fp8<kN, kSplitKV>(p, smem, task, t_idx, h_base, split_start, split_end) == 0u) continue;
          if (tok_seq > 0u) {
            mbar_wait_cta(&smem.mbar_q_empty, (tok_seq - 1u) & 1u);
          }
          mbar_arrive_expect_tx(&smem.mbar_q_ready, kN * kHeadDim);
#pragma unroll
          for (uint32_t d = 0u; d < 4u; ++d) {
            tma_load_3d(&smem.q_v[d], &q_v_tmap, int32_t(d * 128u), int32_t(h_base), int32_t(t_idx),
                        &smem.mbar_q_ready);
          }
          tma_load_3d(&smem.q_pe, &q_pe_tmap, 512, int32_t(h_base), int32_t(t_idx), &smem.mbar_q_ready);
          ++tok_seq;
        }
      }
    } else if (warp == kMmaWarp && elect_one()) {
      constexpr uint32_t idesc_qk = make_fp8_idesc(128u, kN, false, false);
      constexpr uint32_t idesc_pv = make_fp8_idesc(128u, kN, true, true);
      const uint32_t tmem_base = smem.tmem_base;
      const uint32_t tmem_s = tmem_base + 4u * kN;

      const uint64_t q_v_desc0 = make_mma_desc(to_shared(smem.q_v[0]), 0u, 1024u, 2u);
      const uint64_t q_pe_desc = make_mma_desc(to_shared(smem.q_pe), 0u, 512u, 4u);
      const uint64_t kv_pe_desc = make_mma_desc(to_shared(smem.kv_pe), 0u, 512u, 4u);
      const uint64_t kv_v_qk_desc0 = make_mma_desc(to_shared(smem.kv_v[0][0]), 0u, 1024u, 2u);
      const uint64_t kv_v_pv_desc0 = make_mma_desc(to_shared(smem.kv_v[0][0]), 16384u, 1024u, 2u);
      const uint64_t pt_desc0 = make_mma_desc(to_shared(smem.pt[0]), 16384u, 1024u, 2u);
      constexpr uint64_t kQvDescStep = uint64_t(kN * 128u) >> 4;
      constexpr uint64_t kKvSliceDescStep = uint64_t(kChunk * 128u) >> 4;
      constexpr uint64_t kKvStageDescStep = 4ull * kKvSliceDescStep;
      constexpr uint64_t kPtStageDescStep = uint64_t(kChunk * 128u) >> 4;

      auto issue_qk_2part = [&](uint32_t st, uint32_t kv_par, bool release_q) {
        // PE runs FIRST (1-stage kv_pe released immediately after 2 PE MMAs!)
        mbar_wait_cta(&smem.mbar_pe_full, st);
        tc_fence_after();
#pragma unroll
        for (uint32_t k32 = 0u; k32 < 2u; ++k32) {
          tc_mma_fp8(tmem_s, kv_pe_desc + uint64_t(k32 * 2u), q_pe_desc + uint64_t(k32 * 2u),
                     idesc_qk, (k32 == 0u) ? 0u : 1u);
        }
        tc_commit(&smem.mbar_pe_empty);

        const uint64_t kv_st_desc = kv_v_qk_desc0 + uint64_t(st) * kKvStageDescStep;
        mbar_wait_cta(&smem.mbar_kv_full_p0[st], kv_par);
        tc_fence_after();
#pragma unroll
        for (uint32_t d = 0u; d < 2u; ++d) {
          const uint64_t da_base = kv_st_desc + uint64_t(d) * kKvSliceDescStep;
          const uint64_t db_base = q_v_desc0 + uint64_t(d) * kQvDescStep;
#pragma unroll
          for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            tc_mma_fp8(tmem_s, da_base + uint64_t(k32 * 2u), db_base + uint64_t(k32 * 2u), idesc_qk, 1u);
          }
        }
        mbar_wait_cta(&smem.mbar_kv_full_p1[st], kv_par);
        tc_fence_after();
#pragma unroll
        for (uint32_t d = 2u; d < 4u; ++d) {
          const uint64_t da_base = kv_st_desc + uint64_t(d) * kKvSliceDescStep;
          const uint64_t db_base = q_v_desc0 + uint64_t(d) * kQvDescStep;
#pragma unroll
          for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            tc_mma_fp8(tmem_s, da_base + uint64_t(k32 * 2u), db_base + uint64_t(k32 * 2u), idesc_qk, 1u);
          }
        }
        tc_commit(&smem.mbar_qk_done[st]);
        if (release_q) {
          tc_commit(&smem.mbar_q_empty);
        }
      };

      uint32_t tok_seq = 0u;
      uint32_t kv_seq = 0u;
      uint32_t sfree_seq = 0u;

      for (uint32_t task = loop_start; task < loop_end; task += loop_step) {
        uint32_t t_idx, h_base, split_start, split_end;
        const uint32_t num_chunks = load_seg_fp8<kN, kSplitKV>(p, smem, task, t_idx, h_base, split_start, split_end);
        if (num_chunks == 0u) continue;

        mbar_wait_cta(&smem.mbar_q_ready, tok_seq & 1u);
        tc_fence_after();

        for (uint32_t c = 0u; c < num_chunks; ++c) {
          const uint32_t g_c = kv_seq + c;
          const uint32_t st_c = g_c & 1u;
          const uint32_t kv_par_c = (g_c >> 1) & 1u;

          if ((c & 1u) == 0u) {
            issue_qk_2part(st_c, kv_par_c, (c + 1u) == num_chunks);
            if (c + 1u < num_chunks) {
              mbar_wait_cta(&smem.mbar_s_free, sfree_seq & 1u);
              ++sfree_seq;
              const uint32_t g_n = g_c + 1u;
              issue_qk_2part(g_n & 1u, (g_n >> 1) & 1u, (c + 2u) == num_chunks);
            }
          }

          mbar_wait_cta(&smem.mbar_p_ready[st_c], kv_par_c);
          tc_fence_after();

          const uint64_t kv_st_pv = kv_v_pv_desc0 + uint64_t(st_c) * kKvStageDescStep;
          const uint64_t pt_st = pt_desc0 + uint64_t(st_c) * kPtStageDescStep;
#pragma unroll
          for (uint32_t d = 0u; d < 2u; ++d) {
            const uint64_t da_base = kv_st_pv + uint64_t(d) * kKvSliceDescStep;
            const uint32_t tmem_o = tmem_base + d * kN;
#pragma unroll
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
              tc_mma_fp8(tmem_o, da_base + uint64_t(k32 * 256u), pt_st + uint64_t(k32 * 256u),
                         idesc_pv, (c == 0u && k32 == 0u) ? 0u : 1u);
            }
          }
          tc_commit(&smem.mbar_kv_empty_p0[st_c]);
#pragma unroll
          for (uint32_t d = 2u; d < 4u; ++d) {
            const uint64_t da_base = kv_st_pv + uint64_t(d) * kKvSliceDescStep;
            const uint32_t tmem_o = tmem_base + d * kN;
#pragma unroll
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
              tc_mma_fp8(tmem_o, da_base + uint64_t(k32 * 256u), pt_st + uint64_t(k32 * 256u),
                         idesc_pv, (c == 0u && k32 == 0u) ? 0u : 1u);
            }
          }
          tc_commit(&smem.mbar_kv_empty_p1[st_c]);
          tc_commit(&smem.mbar_pv_done[st_c]);
        }

        kv_seq += num_chunks;
        ++tok_seq;
      }
    }
  }

  __syncthreads();
  if (warp == kMmaWarp) {
    tmem_dealloc(smem.tmem_base, kTmemCols);
    if ((threadIdx.x & 31u) == 0u) {
      pdl_trigger_secondary();
    }
  }
#else
  (void)p;
  (void)q_v_tmap;
  (void)q_pe_tmap;
#endif
}

// ---------------------------------------------------------------------------
// Split-KV Combine Kernel (Surgical Tail-Only, Persistent Warp-Per-Head, Zero SMEM/Barriers, 4x-MLP!)
//   Block: 64 threads (2 warps = 2 heads/CTA, 32t/head, 16 BF16 = 2x uint4 per lane -> 512)
//   Grid: min((rem_tasks * bh + 1) / 2, sm_count * 16) persistent CTAs.
//   Only the `rem_tasks < sm_count` tail tasks are combined (written last in Stage 1 -> 100% L2-hot!).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(64, 16)
sparse_mla_fp8_combine_kernel(const SparseMlaFp8Params p) {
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

    const uint32_t b_first = cta_chunk_start(rel_k, p.q_sm, p.r_sm);
    const uint32_t num_parts = cta_chunk_start(rel_k + 1u, p.q_sm, p.r_sm) - b_first;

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
      // 32-lane parallel m/l reduction + 2-way pipelined 4x-MLP uint4 loads (0 SMEM, 0 barriers!)
      float ml = -INFINITY;
      float ll = 0.0f;
      if (lane < num_parts) {
        const int64_t rb = int64_t(b_first + lane) * int64_t(p.bh) + int64_t(h_loc);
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
                p.partial_out + (int64_t(b_first + s) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
            v0a = ld_global_cs_v4(pr0 + col0);
            v0b = ld_global_cs_v4(pr0 + col1);
          }
          if (w1 > 0.0f) {
            const __nv_bfloat16* const pr1 =
                p.partial_out + (int64_t(b_first + s + 1u) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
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
                p.partial_out + (int64_t(b_first + s) * int64_t(p.bh) + int64_t(h_loc)) * int64_t(kLatentDim);
            const uint4 v0a = ld_global_cs_v4(pr0 + col0);
            const uint4 v0b = ld_global_cs_v4(pr0 + col1);
            accum_v4(v0a, v0b, w0);
          }
        }
      }
    } else {
      float ml = -INFINITY;
      for (uint32_t s = lane; s < num_parts; s += 32u) {
        const int64_t rb = int64_t(b_first + s) * int64_t(p.bh) + int64_t(h_loc);
        ml = fmaxf(ml, p.partial_m[rb]);
      }
      m_max = redux_max_f32(ml);
      if (m_max > -INFINITY) {
        for (uint32_t s = 0u; s < num_parts; ++s) {
          const int64_t rb = int64_t(b_first + s) * int64_t(p.bh) + int64_t(h_loc);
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
      const float lse_val =
          (total_l > 0.0f) ? ((m_max - kLog2PScale + log2f(total_l)) * kLn2) : -INFINITY;
      p.out_lse[int64_t(t_idx) * p.lse_stride_t + int64_t(h_glob)] = lse_val;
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
    uint32_t sm_count,
    int dev_id,
    cudaStream_t stream) {
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(SparseMlaFp8Smem<kN>));
  ensure_smem_configured<kN, kSplitKV>(dev_id, kSmemBytes);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  const uint32_t total_tasks = p.T * p.num_h_blocks;
  const uint32_t grid_x = kSplitKV ? p.split_grid_ctas : ((total_tasks < sm_count) ? total_tasks : sm_count);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(kFp8BlockThreads<kN>, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, sparse_mla_fp8_kernel<kN, kSplitKV>, p, q_v_tmap, q_pe_tmap));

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
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cmb_cfg, sparse_mla_fp8_combine_kernel, p));
  }
}

template <uint32_t kN>
inline void dispatch_fp8_split(
    const SparseMlaFp8Params& p,
    const CUtensorMap& q_v_tmap,
    const CUtensorMap& q_pe_tmap,
    uint32_t sm_count,
    int dev_id,
    cudaStream_t stream) {
  if (p.split_grid_ctas > 0u) {
    launch_fp8_impl<kN, true>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream);
  } else {
    launch_fp8_impl<kN, false>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream);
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

  const SplitSchedule sched = compute_split_schedule(T, H, K, sm_count);
  const uint32_t bh = sched.bh;
  const uint32_t num_h_blocks = sched.num_h_blocks;

  const WorkspaceLayout ws_layout = compute_workspace_layout(sched);
  __nv_bfloat16* partial_out = nullptr;
  float* partial_m = nullptr;
  float* partial_l = nullptr;
  if (sched.use_split) {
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
  p.bh = bh;
  p.num_h_blocks = num_h_blocks;
  p.max_chunks = sched.max_chunks;
  p.full_waves = sched.full_waves;
  p.full_tasks = sched.full_tasks;
  p.rem_tasks = sched.rem_tasks;
  p.split_grid_ctas = sched.use_split ? sched.grid_ctas : 0u;
  p.tail_ctas = sched.tail_ctas;
  p.q_sm = sched.q_sm;
  p.r_sm = sched.r_sm;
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
    case 16u: dispatch_fp8_split<16u>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream); break;
    case 32u: dispatch_fp8_split<32u>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream); break;
    case 48u: dispatch_fp8_split<48u>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream); break;
    case 64u: dispatch_fp8_split<64u>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream); break;
    default:  dispatch_fp8_split<96u>(p, q_v_tmap, q_pe_tmap, sm_count, dev_id, stream); break;
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSparseMlaFwdFp8);
