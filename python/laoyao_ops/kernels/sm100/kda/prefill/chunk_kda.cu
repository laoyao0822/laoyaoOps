// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for KDA Chunkwise Prefill (`kda_chunk_prefill`):
//   Fused [optional on-chip f_b_proj MMA] + Q/K L2Norm (eps=1e-6) + Beta Sigmoid + Per-Channel Gate
//   (bounded sigmoid or unbounded softplus) + SMEM FP32 log2 Cumsum + BC=16 Sub-Chunk Intra A_qk/A_kk
//   + Exact FP32/TF32 64x64 Block Inversion + Persistent Warp-Specialized tcgen05 (cta_group::1) TMEM-State Recurrence.
//
// Zero shape-specific kernels: 100% dynamic across arbitrary T >= 0, N >= 1, H >= 1 (K = V = 128, BT = 64, BC = 16).
// 100% CUDA Graph safe: zero host sync, zero D2H copy; chunk/sequence metadata built on GPU.
// Supports dual-slot zero-copy COW (in_slot != out_slot), slot-0 sink (in_slot/out_slot <= 0),
// strided raw_beta, strided ssm_state dim-0, FP32 & BF16 ssm_state (via LAOYAO_KDA_STATE_BF16),
// and optional mid-prefill prefix checkpoint export at any offset (including 16/32/48-aligned mid-chunk).
//
// Three PDL-chained kernels launched by RunKdaChunkPrefill (when T > 0):
//   1. build_meta_kernel (1 CTA, 256 threads):
//        Builds seq_meta[N], chunk_meta[nc_tot], and nc_tot on GPU from cu_seqlens.
//   2. kda_intra_inv_kernel<kBoundedDiag, kFuseFb> (256 threads = 8 warps, 2 CTAs/SM, ~110 KiB SMEM):
//        Per (chunk, head): loads q, k, raw_g (or f_a + f_b_weight[h] -> async tcgen05_mma_f16_ss
//        overlapping Q/K L2Norm + direct 2-WG in-register cumsum), raw_beta -> L2Norm + gate + beta + FP32 log2 cumsum;
//        Computes 10 lower-tri BC=16 intra tiles (m16n8k16 for off-diag & bounded diag; exact FP32
//        direct exp2 for unbounded diag -> zero FP32 overflow!), emits K_scaled, Q_scaled, KG,
//        gk_last_exp, and runs 6-warp parallel in-SMEM FP32/TF32 64x64 Schur block inversion
//        (I + A_kk)^-1 * diag(beta) -> A_beta (eliminating A_kk HBM roundtrip and separate inv launch).
//   3. kda_state_tcgen05_kernel<kStateBf16> (persistent, 384 threads = 3 WGs, ~198 KiB SMEM, 512 TMEM cols):
//        M=128 transposed orientation matching ssm_state [V=128, K=128] directly with A-from-TMEM:
//          Warp 0: MMA issuer (6 M=128 tcgen05 MMAs/chunk + optional mid-chunk checkpoint MMA)
//          Warp 1: 2-stage TMA producer (2D workspace + 3D caller V)
//          Warps 2-3: Asynchronous O global-store warps
//          WG1 (Warps 4-7): 1-pass TMEM State readout -> S_bf16 + decay + COW/checkpoint I/O
//          WG2 (Warps 8-11): W^T -> SWZ128 sW, NV^T -> TMEM NV_bf16, O^T -> sO_out.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_KDA_STATE_BF16
#error "LAOYAO_KDA_STATE_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kStateBf16 = (LAOYAO_KDA_STATE_BF16 != 0);
using StateElemT = std::conditional_t<kStateBf16, __nv_bfloat16, float>;

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define LAOYAO_SM100_SPECIFIC_ARCH 1
#else
#define LAOYAO_SM100_SPECIFIC_ARCH 0
#endif

constexpr uint32_t kBT = 64;
constexpr uint32_t kBC = 16;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kSegMinChunks = 18;
constexpr uint32_t kMinChunksPerSeg = 6;
constexpr uint32_t kMaxSegHeadSlots = 256;
constexpr float kLog2E = 1.4426950408889634f;
constexpr uint32_t kSmemBudget = 227 * 1024;
constexpr uint32_t kMaxCachedDevices = 64;

__host__ __device__ __forceinline__ uint64_t align_up_256(uint64_t x) {
  return (x + 255ull) & ~255ull;
}

__host__ __device__ __forceinline__ uint64_t compute_max_chunks(uint64_t T, uint64_t N) {
  return (T == 0ull) ? 0ull : ((T + 63ull * N) / 64ull);
}

struct alignas(16) SeqMeta {
  int32_t bos;
  int32_t eos;
  int32_t chunk_base;
  int32_t num_chunks;
  int32_t num_segs;
  int32_t pad0;
  int32_t pad1;
  int32_t pad2;
};
static_assert(sizeof(SeqMeta) == 32, "SeqMeta must be 32 bytes");

struct alignas(16) ChunkMeta {
  int32_t seq_id;
  int32_t tok_start;
  int32_t valid_len;
  int32_t pad;
};
static_assert(sizeof(ChunkMeta) == 16, "ChunkMeta must be 16 bytes");

struct WorkspaceLayout {
  uint64_t meta_hdr_off;
  uint64_t seq_meta_off;
  uint64_t chunk_meta_off;
  uint64_t k_scaled_off;
  uint64_t q_scaled_off;
  uint64_t kg_off;
  uint64_t a_qk_off;
  uint64_t a_beta_off;
  uint64_t gk_last_off;
  uint64_t seg_a_off;
  uint64_t seg_b_off;
  uint64_t max_chunks;
  uint64_t seg_slots;
  uint64_t total_bytes;
};

inline WorkspaceLayout compute_workspace_layout(uint64_t T, uint64_t H, uint64_t N) {
  WorkspaceLayout l{};
  l.max_chunks = compute_max_chunks(T, N);
  if (T == 0ull) {
    return l;
  }
  const uint64_t ch = l.max_chunks * H;
  l.seg_slots = (l.max_chunks >= uint64_t(kSegMinChunks))
                    ? (ch < uint64_t(kMaxSegHeadSlots) ? ch : uint64_t(kMaxSegHeadSlots))
                    : 0ull;
  uint64_t off = 0;

  l.meta_hdr_off = off;
  off = align_up_256(off + 16ull);

  l.seq_meta_off = off;
  off = align_up_256(off + N * sizeof(SeqMeta));

  l.chunk_meta_off = off;
  off = align_up_256(off + l.max_chunks * sizeof(ChunkMeta));

  l.k_scaled_off = off;
  off = align_up_256(off + ch * uint64_t(kBT) * uint64_t(kHeadDim) * sizeof(__nv_bfloat16));

  l.q_scaled_off = off;
  off = align_up_256(off + ch * uint64_t(kBT) * uint64_t(kHeadDim) * sizeof(__nv_bfloat16));

  l.kg_off = off;
  off = align_up_256(off + ch * uint64_t(kBT) * uint64_t(kHeadDim) * sizeof(__nv_bfloat16));

  l.a_qk_off = off;
  off = align_up_256(off + ch * uint64_t(kBT) * uint64_t(kBT) * sizeof(__nv_bfloat16));

  l.a_beta_off = off;
  off = align_up_256(off + ch * uint64_t(kBT) * uint64_t(kBT) * sizeof(__nv_bfloat16));

  l.gk_last_off = off;
  off = align_up_256(off + ch * uint64_t(kHeadDim) * sizeof(float));

  if (l.seg_slots > 0ull) {
    l.seg_a_off = off;
    off = align_up_256(off + l.seg_slots * uint64_t(kHeadDim) * uint64_t(kHeadDim) * sizeof(__nv_bfloat16));

    l.seg_b_off = off;
    off = align_up_256(off + l.seg_slots * uint64_t(kHeadDim) * uint64_t(kHeadDim) * sizeof(float));
  }

  l.total_bytes = off;
  return l;
}

struct FastDivmodU32 {
  uint32_t divisor;
  uint32_t magic;
  uint32_t shift;

  __host__ static FastDivmodU32 make(uint32_t d) {
    FastDivmodU32 f{d, 0u, 0u};
    if (d <= 1u) return f;
    uint32_t s = 0u;
    while ((1u << s) < d) ++s;
    const uint64_t m = ((uint64_t(1) << (32u + s)) + d - 1u) / d - (uint64_t(1) << 32u);
    f.magic = static_cast<uint32_t>(m);
    f.shift = s;
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (divisor == 1u) {
      q = n;
      r = 0u;
      return;
    }
    const uint32_t t = __umulhi(n, magic);
    q = (t + ((n - t) >> 1u)) >> (shift - 1u);
    r = n - q * divisor;
  }
};

// ---------------------------------------------------------------------------
// Inline PTX Primitives (SM100 / SM103)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger_secondary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#if LAOYAO_SM100_SPECIFIC_ARCH
constexpr float kL2Eps = 1e-6f;

__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t x) {
  union {
    uint32_t u;
    __nv_bfloat162 b;
  } v;
  v.u = x;
  return v.b;
}

__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 b) {
  union {
    __nv_bfloat162 b;
    uint32_t u;
  } v;
  v.b = b;
  return v.u;
}

__device__ __forceinline__ uint4 hmul4_u4(uint4 a, uint4 b) {
  return uint4{
      b2u(__hmul2(u2b(a.x), u2b(b.x))),
      b2u(__hmul2(u2b(a.y), u2b(b.y))),
      b2u(__hmul2(u2b(a.z), u2b(b.z))),
      b2u(__hmul2(u2b(a.w), u2b(b.w)))};
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  return b2u(__floats2bfloat162_rn(lo, hi));
}

__device__ __forceinline__ uint32_t swz_g_col(uint32_t col) {
  return col ^ ((col & 32u) >> 3);
}

__device__ __forceinline__ uint32_t swz_16_col(uint32_t row, uint32_t col) {
  return col ^ ((row & 4u) << 1);
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t row_addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(row_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t row_addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(row_addr));
}

__device__ __forceinline__ void stmatrix_x4_b16(
    uint32_t row_addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};"
               ::"r"(row_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 unpack_bf16x2_fast(uint32_t w) {
  float2 out;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(out.x), "=f"(out.y) : "r"(w));
  return out;
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
  uint64_t r;
  const uint64_t a64 = *reinterpret_cast<const uint64_t*>(&a);
  const uint64_t b64 = *reinterpret_cast<const uint64_t*>(&b);
  const uint64_t c64 = *reinterpret_cast<const uint64_t*>(&c);
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(r) : "l"(a64), "l"(b64), "l"(c64));
  return *reinterpret_cast<const float2*>(&r);
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
  uint64_t r;
  const uint64_t a64 = *reinterpret_cast<const uint64_t*>(&a);
  const uint64_t b64 = *reinterpret_cast<const uint64_t*>(&b);
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(a64), "l"(b64));
  return *reinterpret_cast<const float2*>(&r);
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
  uint64_t r;
  const uint64_t a64 = *reinterpret_cast<const uint64_t*>(&a);
  const uint64_t b64 = *reinterpret_cast<const uint64_t*>(&b);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(a64), "l"(b64));
  return *reinterpret_cast<const float2*>(&r);
}

__device__ __forceinline__ float2 sub_f32x2(float2 a, float2 b) {
  return add_f32x2(a, make_float2(-b.x, -b.y));
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_rcpf(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_tanhf(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_sigmoidf(float x) {
  return fmaf(0.5f, fast_tanhf(0.5f * x), 0.5f);
}

// 0-MUFU BF16-exact reciprocal for positive normal FP32 pairs in [2^-95, 2^+95]:
// 1-step minimax Newton-Raphson on 0x7EF321C2 - bits -> max rel err 1.30e-3 (9.59 bits < 0.34 ULP BF16).
__device__ __forceinline__ float2 fast_rcp_f32x2_bf16(float2 e) {
  const float2 g = make_float2(
      __uint_as_float(0x7EF321C2u - __float_as_uint(e.x)),
      __uint_as_float(0x7EF321C2u - __float_as_uint(e.y)));
  const float2 c2 = make_float2(2.0012936f, 2.0012936f);
  const float2 corr = fma_f32x2(make_float2(-e.x, -e.y), g, c2);
  return mul_f32x2(g, corr);
}

// 1-MUFU bounded KDA log2 gate: lb_log2e * sigmoid(exp_a * (raw_g + dt_b))
//   = fma(0.5*lb_log2e, tanh(fma(0.5*exp_a, raw_g, 0.5*exp_a*dt_b)), 0.5*lb_log2e).
__device__ __forceinline__ float eval_gate_log2_bounded_tanh(
    float raw_g, float dt_scaled, float half_exp_a, float half_lb_log2e) {
  return fmaf(half_lb_log2e, fast_tanhf(fmaf(half_exp_a, raw_g, dt_scaled)), half_lb_log2e);
}

__device__ __forceinline__ float2 eval_gate_log2_bounded_tanh2(
    float2 raw_g, float2 dt_scaled, float2 half_exp_a, float2 half_lb_log2e) {
  const float2 z = fma_f32x2(half_exp_a, raw_g, dt_scaled);
  const float2 t = make_float2(fast_tanhf(z.x), fast_tanhf(z.y));
  return fma_f32x2(half_lb_log2e, t, half_lb_log2e);
}

__device__ __forceinline__ float eval_gate_log2(
    float raw_g, float dt_b, float neg_exp_a_log2e, float lb_log2e, int32_t use_lower_bound) {
  const float s = raw_g + dt_b;
  if (use_lower_bound != 0) {
    return lb_log2e * fast_rcpf(1.0f + fast_exp2f(neg_exp_a_log2e * s));
  }
  // Exact match to PyTorch F.softplus(s, beta=1.0, threshold=20.0) in fast hardware SFU
  float sp;
  if (s > 20.0f) {
    sp = s;
  } else if (s < -10.0f) {
    sp = fast_exp2f(s * kLog2E);
  } else {
    sp = __logf(1.0f + fast_exp2f(s * kLog2E));
  }
  return neg_exp_a_log2e * sp;
}

template <typename T>
__device__ __forceinline__ uint32_t to_shared(T* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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
  asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;" ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t"
      "}" ::"r"(to_shared(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ void tma_load_1d(
    uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(to_shared(bar))
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(dst),
      "l"(tmap),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(to_shared(bar))
      : "memory");
}

// ---- tcgen05 (SM100/SM103 Tensor Core, cta_group::1) ----

__device__ __forceinline__ void tcgen05_alloc(uint32_t* smem_taddr, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(to_shared(smem_taddr)),
               "r"(n_cols)
               : "memory");
}

__device__ __forceinline__ void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols) : "memory");
}

__device__ __forceinline__ void tcgen05_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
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
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(to_shared(bar)) : "memory");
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

__device__ __forceinline__ void tcgen05_st_32x32b_x16(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], "
      "{%0, %1, %2, %3, %4, %5, %6, %7,"
      " %8, %9, %10, %11, %12, %13, %14, %15};"
      ::"r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]),  "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]),
        "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
        "r"(taddr)
      : "memory");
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
      "}" ::"r"(d),
      "l"(desc_a),
      "l"(desc_b),
      "r"(idesc),
      "r"(scale_c)
      : "memory");
}

__device__ __forceinline__ void tcgen05_mma_f16_ts(
    uint32_t d, uint32_t a_tmem, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
      "}" ::"r"(d),
      "r"(a_tmem),
      "l"(desc_b),
      "r"(idesc),
      "r"(scale_c)
      : "memory");
}

enum class Major : uint8_t { K = 0, MN = 1 };

__device__ __forceinline__ constexpr uint64_t make_mma_smem_desc(
    uint32_t matrix_addr, uint32_t lbo, uint32_t sbo, uint32_t layout_code = 2u) {
  auto enc = [](uint32_t x) -> uint64_t { return static_cast<uint64_t>((x & 0x3FFFFu) >> 4); };
  uint64_t d = 0;
  d |= enc(matrix_addr);
  d |= enc(lbo) << 16;
  d |= enc(sbo) << 32;
  d |= uint64_t(1u) << 46;              // version = 1 (Blackwell)
  d |= uint64_t(layout_code & 0x7u) << 61;  // 2 = 128B swizzle
  return d;
}

__device__ __forceinline__ constexpr uint32_t make_mma_inst_desc_bf16(
    uint32_t M, uint32_t N, Major a_major, Major b_major) {
  uint32_t d = 0;
  d |= 1u << 4;                                    // D = F32
  d |= 1u << 7;                                    // A = BF16
  d |= 1u << 10;                                   // B = BF16
  d |= (static_cast<uint32_t>(a_major) & 1u) << 15;
  d |= (static_cast<uint32_t>(b_major) & 1u) << 16;
  d |= ((N >> 3) & 0x3Fu) << 17;
  d |= ((M >> 4) & 0x1Fu) << 24;
  return d;
}

#endif  // LAOYAO_SM100_SPECIFIC_ARCH

// ---------------------------------------------------------------------------
// Kernel 0 (T == 0 fast path): Handle zero-length sequences (COW copy / zero)
// ---------------------------------------------------------------------------

template <bool kBf16>
__global__ void kda_zero_len_state_kernel(
    StateElemT* __restrict__ ssm_state,
    int64_t state_stride_slot,
    const int32_t* __restrict__ in_state_indices,
    const int32_t* __restrict__ out_state_indices,
    const uint8_t* __restrict__ has_initial_state,
    int32_t use_has_init,
    uint32_t H,
    uint32_t N) {
  const uint32_t bid = blockIdx.x;
  const uint32_t seq_id = bid / H;
  const uint32_t h = bid % H;
  if (seq_id >= N) return;

  const int32_t out_slot = out_state_indices[seq_id];
  if (out_slot <= 0) return;

  const int32_t in_slot = in_state_indices[seq_id];
  const bool use_init = (in_slot > 0) && (use_has_init == 0 || has_initial_state[seq_id] != 0);
  if (use_init && in_slot == out_slot) return;

  const uint32_t v = threadIdx.x;  // 0..127
  StateElemT* dst = ssm_state + int64_t(out_slot) * state_stride_slot + (int64_t(h) * 128 + v) * 128;
  if (use_init) {
    const StateElemT* src = ssm_state + int64_t(in_slot) * state_stride_slot + (int64_t(h) * 128 + v) * 128;
    constexpr uint32_t kVecs = kBf16 ? 16u : 32u;
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
  } else {
    constexpr uint32_t kVecs = kBf16 ? 16u : 32u;
    const uint4 z{0u, 0u, 0u, 0u};
#pragma unroll
    for (uint32_t i = 0; i < kVecs; ++i) {
      reinterpret_cast<uint4*>(dst)[i] = z;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: GPU-side Sequence & Chunk Metadata Builder (1 CTA, 256 threads)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) build_meta_kernel(
    const int32_t* __restrict__ cu_seqlens,
    uint32_t* __restrict__ meta_hdr,
    SeqMeta* __restrict__ seq_meta,
    ChunkMeta* __restrict__ chunk_meta,
    uint32_t N,
    uint32_t p_budget,
    uint32_t intra_grid) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait_primary();

  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_nc_tot;

  uint32_t running_base = 0u;
  for (uint32_t base = 0u; base < N; base += 256u) {
    const uint32_t s = base + tid;
    int32_t bos = 0, eos = 0;
    uint32_t nc_s = 0u;
    if (s < N) {
      bos = cu_seqlens[s];
      eos = cu_seqlens[s + 1];
      const int32_t len = eos - bos;
      nc_s = (len > 0) ? static_cast<uint32_t>((len + 63) >> 6) : 0u;
    }

    // Intra-warp inclusive scan
    uint32_t val = nc_s;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
      if (lane >= off) val += up;
    }
    if (lane == 31u) s_warp_sums[warp] = val;
    __syncthreads();

    // Scan 8 warp totals in warp 0
    if (warp == 0u && lane < 8u) {
      uint32_t wv = s_warp_sums[lane];
#pragma unroll
      for (uint32_t off = 1u; off < 8u; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFu, wv, off);
        if (lane >= off) wv += up;
      }
      s_warp_sums[lane] = wv;
    }
    __syncthreads();

    const uint32_t warp_excl = (warp > 0u) ? s_warp_sums[warp - 1u] : 0u;
    const uint32_t excl = running_base + warp_excl + (val - nc_s);
    if (s < N) {
      uint32_t num_segs = 1u;
      if (p_budget >= 3u) {
        const uint32_t max_p = nc_s / kMinChunksPerSeg;
        const uint32_t cand = (max_p < p_budget) ? max_p : p_budget;
        if (cand >= 3u) num_segs = cand;
      }
      seq_meta[s] = SeqMeta{
          bos, eos, static_cast<int32_t>(excl), static_cast<int32_t>(nc_s), static_cast<int32_t>(num_segs), 0, 0, 0};
    }
    running_base += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0u) {
    meta_hdr[0] = running_base;
    meta_hdr[1] = intra_grid;
    s_nc_tot = running_base;
  }
  __syncthreads();

  const uint32_t nc_tot = s_nc_tot;
  for (uint32_t c = tid; c < nc_tot; c += 256u) {
    // Lower-bound binary search: smallest seq_id s with (chunk_base + num_chunks) > c
    uint32_t lo = 0u, hi = N - 1u;
    while (lo < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      const SeqMeta sm = seq_meta[mid];
      if (static_cast<uint32_t>(sm.chunk_base + sm.num_chunks) > c) {
        hi = mid;
      } else {
        lo = mid + 1u;
      }
    }
    const SeqMeta sm = seq_meta[lo];
    const int32_t lc = static_cast<int32_t>(c) - sm.chunk_base;
    const int32_t tok_start = sm.bos + (lc << 6);
    const int32_t rem = sm.eos - tok_start;
    const int32_t valid_len = (rem < int32_t(kBT)) ? rem : int32_t(kBT);
    chunk_meta[c] = ChunkMeta{static_cast<int32_t>(lo), tok_start, valid_len, 0};
  }

  __syncthreads();
  if (tid == 0u) {
    pdl_trigger_secondary();
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Persistent Static-Strided Fused Prologue + BC=16 Intra + BF16 Schur Inverse
//   256 threads (8 warps, <=128 regs/thread), ~113 KiB SMEM -> 2 CTAs/SM occupancy on Blackwell.
//   Warp 7 overlaps next-chunk TMA load + ChunkMeta prefetch behind Phase 3 Schur inversion.
// ---------------------------------------------------------------------------

struct alignas(16) Swz16Tile {
  __nv_bfloat16 data[kBC][kBC];          // 512 B (16B aligned for ldmatrix/stmatrix, swz_16_col)
  __nv_bfloat16 pad[16];                 // +32 B (+8 banks -> stride=544 B: 0 bank conflicts across bj=0..3!)
};

struct Phase3Smem {
  Swz16Tile sAi[10];                    // 5,440 B (bank-conflict-free in both Phase 3 MMA & Step 3.5 LDS.128)
  __nv_bfloat16 sAkkOff[6][kBC][kBC];   // 3,072 B (swz_16_col bank-conflict-free)
  __nv_bfloat16 sTemp[4][kBC][kBC];     // 2,048 B (swz_16_col bank-conflict-free)
};
static_assert(sizeof(Phase3Smem) <= 32u * kHeadDim * sizeof(float),
              "Phase3Smem must fit in lower half of sGcum so upper half can stage w_hi");

struct IntraSmem {
  alignas(1024) float sGcum[kBT][kHeadDim];      // 32,768 B (swz_g_col; Phase 3 uses [0..19], kFuseFb stages w_k1 in [32..63]!)
  union alignas(1024) {
    struct {                                     // kFuseFb == false Phase 1 TMA staging: 49,152 B (SWZ128)
      __nv_bfloat16 q[2][kBT][64];               //   16,384 B
      __nv_bfloat16 k[2][kBT][64];               //   16,384 B
      __nv_bfloat16 g[2][kBT][64];               //   16,384 B
    } tma_in;
    struct {                                     // kFuseFb == true Phase 1 TMA staging: 65,536 B (<= 73,728 B!)
      __nv_bfloat16 q[2][kBT][64];               //   16,384 B
      __nv_bfloat16 k[2][kBT][64];               //   16,384 B
      __nv_bfloat16 fa[2][kBT][64];              //   16,384 B
      __nv_bfloat16 w_k0[kHeadDim][64];          //   16,384 B (f_b_weight[h, 0..127, 0..63]; w_k1 in sGcum[32..63]!)
    } tma_fb;
    struct {                                     // kBoundedDiag == true: 73,728 B (ALL 10 kz tiles live at once!)
      __nv_bfloat16 qd[kBT][kHeadDim];           //   16,384 B (SWZ128 XOR-swizzled)
      __nv_bfloat16 kd[kBT][kHeadDim];           //   16,384 B (SWZ128 XOR-swizzled)
      __nv_bfloat16 kz[10][kBC][kHeadDim];       //   40,960 B (kz[0..3]=diag, kz[4..9]=off-diag -> 1-shot 8-warp MMA!)
    } bnd;
    struct {                                     // kBoundedDiag == false: Phase 2a direct FP32 diag (32,768 B)
      __nv_bfloat16 qd[kBT][kHeadDim];           //   16,384 B
      __nv_bfloat16 kd[kBT][kHeadDim];           //   16,384 B
    } unb_diag;
    struct {                                     // kBoundedDiag == false: Phase 2b off-diag (49,152 B)
      __nv_bfloat16 qw[48][kHeadDim];            //   12,288 B (SWZ128 XOR-swizzled)
      __nv_bfloat16 kw[48][kHeadDim];            //   12,288 B (SWZ128 XOR-swizzled)
      __nv_bfloat16 kz[6][kBC][kHeadDim];        //   24,576 B (SWZ128 XOR-swizzled)
    } unb_off;
    float sSegSum[8][kHeadDim];                  //    4,096 B (Phase 1 8-segment float4 cumsum scratch)
  } tile;
  alignas(128) float sAkkDiag[4][kBC][24];       //  6,144 B (4 diag 16x16 FP32 blocks, stride=24 -> 0 bank conflicts!)
  alignas(16) float sBeta[kBT];                  //    256 B
  alignas(16) __nv_bfloat16 sBetaB16[kBT];       //    128 B
  alignas(16) ChunkMeta s_next_cm;               //     16 B (prefetched by Warp 7 in Phase 3 -> 0 LDG stall!)
  alignas(8) uint64_t mbar_tma;                  //      8 B
  alignas(8) uint64_t mbar_fb_done;              //      8 B (kFuseFb tcgen05 UMMA completion)
  alignas(4) uint32_t s_taddr;                   //      4 B (kFuseFb 64-col TMEM base)
};
// Total ~ 113 KiB -> 2 CTAs/SM = 226 KiB <= 227 KiB!
static_assert(sizeof(IntraSmem) * 2 <= kSmemBudget, "IntraSmem must fit 2 CTAs/SM in Blackwell 227 KiB budget");

#if LAOYAO_SM100_SPECIFIC_ARCH
__device__ __forceinline__ uint32_t swz_b16_col(uint32_t row, uint32_t col) {
  return col ^ ((row & 7u) << 3);
}

// Quad 16x32 BF16 MMA sharing a SINGLE load of matQ & matK across 2 adjacent kz blocks (33% fewer ldmatrix!)
__device__ __forceinline__ void mma_tile_16x32_ldm_quad(
    float4& qa0, float4& qa1, float4& qb0, float4& qb1,
    float4& ka0, float4& ka1, float4& kb0, float4& kb1,
    const __nv_bfloat16 (*matQ)[kHeadDim],
    const __nv_bfloat16 (*matK)[kHeadDim],
    const __nv_bfloat16 (*matKZa)[kHeadDim],
    const __nv_bfloat16 (*matKZb)[kHeadDim],
    uint32_t lane) {
  qa0 = qa1 = qb0 = qb1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  ka0 = ka1 = kb0 = kb1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t arow = lane & 15u;
  const uint32_t aka = (lane >> 4) * 8u;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < (kHeadDim / 16u); ++k16) {
    const uint32_t col_s = swz_b16_col(arow, k16 * 16u + aka);
    uint32_t ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, aq0, aq1, aq2, aq3, ak0, ak1, ak2, ak3;
    ldmatrix_x4_b16(to_shared(&matKZa[arow][col_s]), ba0, ba1, ba2, ba3);
    ldmatrix_x4_b16(to_shared(&matKZb[arow][col_s]), bb0, bb1, bb2, bb3);
    ldmatrix_x4_b16(to_shared(&matQ[arow][col_s]), aq0, aq1, aq2, aq3);
    ldmatrix_x4_b16(to_shared(&matK[arow][col_s]), ak0, ak1, ak2, ak3);
    mma_m16n8k16_bf16(qa0, aq0, aq1, aq2, aq3, ba0, ba2);
    mma_m16n8k16_bf16(qa1, aq0, aq1, aq2, aq3, ba1, ba3);
    mma_m16n8k16_bf16(qb0, aq0, aq1, aq2, aq3, bb0, bb2);
    mma_m16n8k16_bf16(qb1, aq0, aq1, aq2, aq3, bb1, bb3);
    mma_m16n8k16_bf16(ka0, ak0, ak1, ak2, ak3, ba0, ba2);
    mma_m16n8k16_bf16(ka1, ak0, ak1, ak2, ak3, ba1, ba3);
    mma_m16n8k16_bf16(kb0, ak0, ak1, ak2, ak3, bb0, bb2);
    mma_m16n8k16_bf16(kb1, ak0, ak1, ak2, ak3, bb1, bb3);
  }
}

// Dual 16x16 BF16 MMA on SWZ128-XOR-swizzled [*, 128] tiles: computes BOTH A_qk and A_kk
// sharing a single ldmatrix.x4 load of matKZ with double-buffered Q/K loads hiding LDS latency!
__device__ __forceinline__ void mma_tile_16x16_ldm_dual(
    float4& q0,
    float4& q1,
    float4& k0,
    float4& k1,
    const __nv_bfloat16 (*matQ)[kHeadDim],
    const __nv_bfloat16 (*matK)[kHeadDim],
    const __nv_bfloat16 (*matKZ)[kHeadDim],
    uint32_t lane) {
  q0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  q1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  k0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  k1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t arow = lane & 15u;
  const uint32_t aka = (lane >> 4) * 8u;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < (kHeadDim / 16u); ++k16) {
    const uint32_t col_s = swz_b16_col(arow, k16 * 16u + aka);
    uint32_t b0, b1, b2, b3, aq0, aq1, aq2, aq3, ak0, ak1, ak2, ak3;
    ldmatrix_x4_b16(to_shared(&matKZ[arow][col_s]), b0, b1, b2, b3);
    ldmatrix_x4_b16(to_shared(&matQ[arow][col_s]), aq0, aq1, aq2, aq3);
    ldmatrix_x4_b16(to_shared(&matK[arow][col_s]), ak0, ak1, ak2, ak3);
    mma_m16n8k16_bf16(q0, aq0, aq1, aq2, aq3, b0, b2);
    mma_m16n8k16_bf16(q1, aq0, aq1, aq2, aq3, b1, b3);
    mma_m16n8k16_bf16(k0, ak0, ak1, ak2, ak3, b0, b2);
    mma_m16n8k16_bf16(k1, ak0, ak1, ak2, ak3, b1, b3);
  }
}

// 64-bit (4-bf16) coalesced global store for a 16x16 A_qk tile via 1 xor-1 lane shuffle
// (scale_f is already folded into q_hat during L2Norm!)
__device__ __forceinline__ void store_aqk_16x16_vec4(
    __nv_bfloat16* __restrict__ a_qk,
    size_t aqk_base,
    uint32_t q_base,
    uint32_t k_base,
    float4 acc0,
    float4 acc1,
    bool is_diag,
    uint32_t lane) {
  const uint32_t r = lane >> 2;
  const uint32_t c2 = (lane & 3u) * 2u;
  const uint32_t odd = lane & 1u;
  const uint32_t jj = k_base + c2 + 6u * odd;
#pragma unroll
  for (uint32_t e2 = 0u; e2 < 2u; ++e2) {
    const uint32_t ii = q_base + r + e2 * 8u;
    const float m0 = e2 ? acc0.z : acc0.x;
    const float m1 = e2 ? acc0.w : acc0.y;
    const float p0 = e2 ? acc1.z : acc1.x;
    const float p1 = e2 ? acc1.w : acc1.y;
    const float s0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? m0 : p0, 1);
    const float s1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? m1 : p1, 1);
    float v0 = odd ? s0 : m0;
    float v1 = odd ? s1 : m1;
    float v2 = odd ? p0 : s0;
    float v3 = odd ? p1 : s1;
    if (is_diag) {
      if (jj > ii) v0 = 0.0f;
      if (jj + 1u > ii) v1 = 0.0f;
      if (jj + 2u > ii) v2 = 0.0f;
      if (jj + 3u > ii) v3 = 0.0f;
    }
    *reinterpret_cast<uint2*>(&a_qk[aqk_base + ii * kBT + jj]) =
        uint2{pack_bf16x2_rn(v0, v1), pack_bf16x2_rn(v2, v3)};
  }
}

// 16x16 BF16 Tensor Core matmul C += A @ B on swz_16_col tiles (4 instructions total!)
__device__ __forceinline__ void matmul_16x16_bf16_acc(
    float4& c0,
    float4& c1,
    const __nv_bfloat16 (*matA)[kBC],
    const __nv_bfloat16 (*matB)[kBC],
    uint32_t lane) {
  const uint32_t row = lane & 15u;
  const uint32_t col = swz_16_col(row, (lane >> 4) * 8u);
  uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
  ldmatrix_x4_b16(to_shared(&matA[row][col]), a0, a1, a2, a3);
  ldmatrix_x4_trans_b16(to_shared(&matB[row][col]), b0, b1, b2, b3);
  mma_m16n8k16_bf16(c0, a0, a1, a2, a3, b0, b1);
  mma_m16n8k16_bf16(c1, a0, a1, a2, a3, b2, b3);
}

__device__ __forceinline__ void matmul_16x16_bf16(
    float4& c0,
    float4& c1,
    const __nv_bfloat16 (*matA)[kBC],
    const __nv_bfloat16 (*matB)[kBC],
    uint32_t lane) {
  c0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  c1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  matmul_16x16_bf16_acc(c0, c1, matA, matB, lane);
}

// Chained 16x16 BF16 matmul C = pack(prev0, prev1) @ matB directly in registers (zero SMEM roundtrip!)
__device__ __forceinline__ void matmul_16x16_bf16_regA(
    float4& c0,
    float4& c1,
    float4 prev0,
    float4 prev1,
    const __nv_bfloat16 (*matB)[kBC],
    uint32_t lane) {
  const uint32_t a0 = pack_bf16x2_rn(prev0.x, prev0.y);
  const uint32_t a1 = pack_bf16x2_rn(prev0.z, prev0.w);
  const uint32_t a2 = pack_bf16x2_rn(prev1.x, prev1.y);
  const uint32_t a3 = pack_bf16x2_rn(prev1.z, prev1.w);
  const uint32_t row = lane & 15u;
  const uint32_t col = swz_16_col(row, (lane >> 4) * 8u);
  uint32_t b0, b1, b2, b3;
  ldmatrix_x4_trans_b16(to_shared(&matB[row][col]), b0, b1, b2, b3);
  c0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  c1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  mma_m16n8k16_bf16(c0, a0, a1, a2, a3, b0, b1);
  mma_m16n8k16_bf16(c1, a0, a1, a2, a3, b2, b3);
}

__device__ __forceinline__ void stmatrix_16x16_bf16(
    __nv_bfloat16 (*dst)[kBC], float4 c0, float4 c1, bool negate, uint32_t lane) {
  uint32_t r0 = pack_bf16x2_rn(c0.x, c0.y);
  uint32_t r1 = pack_bf16x2_rn(c0.z, c0.w);
  uint32_t r2 = pack_bf16x2_rn(c1.x, c1.y);
  uint32_t r3 = pack_bf16x2_rn(c1.z, c1.w);
  if (negate) {
    r0 ^= 0x80008000u;
    r1 ^= 0x80008000u;
    r2 ^= 0x80008000u;
    r3 ^= 0x80008000u;
  }
  const uint32_t row = lane & 15u;
  const uint32_t col = swz_16_col(row, (lane >> 4) * 8u);
  stmatrix_x4_b16(to_shared(&dst[row][col]), r0, r1, r2, r3);
}

// Single-pass FFMA2 L2Norm on BOTH Q and K in parallel + native HMUL2 scaling (saves 32 regs & 48 ops/thread!)
__device__ __forceinline__ void l2norm_16_bf16_qk_pair(
    uint4& q_lo, uint4& q_hi, uint4& k_lo, uint4& k_hi, float scale_f, uint32_t row_mask) {
  auto sq_sum_u4 = [](uint4 v, float2& acc) {
    const float2 f0 = unpack_bf16x2_fast(v.x);
    const float2 f1 = unpack_bf16x2_fast(v.y);
    const float2 f2 = unpack_bf16x2_fast(v.z);
    const float2 f3 = unpack_bf16x2_fast(v.w);
    acc = fma_f32x2(f0, f0, acc);
    acc = fma_f32x2(f1, f1, acc);
    acc = fma_f32x2(f2, f2, acc);
    acc = fma_f32x2(f3, f3, acc);
  };
  float2 qacc = make_float2(0.0f, 0.0f);
  float2 kacc = make_float2(0.0f, 0.0f);
  sq_sum_u4(q_lo, qacc);
  sq_sum_u4(q_hi, qacc);
  sq_sum_u4(k_lo, kacc);
  sq_sum_u4(k_hi, kacc);

  float sq = qacc.x + qacc.y;
  float sk = kacc.x + kacc.y;
#pragma unroll
  for (uint32_t m = 1u; m < 8u; m <<= 1) {
    sq += __shfl_xor_sync(row_mask, sq, m);
    sk += __shfl_xor_sync(row_mask, sk, m);
  }
  const float rq = fast_rsqrtf(sq + kL2Eps) * scale_f;
  const float rk = fast_rsqrtf(sk + kL2Eps);
  const uint32_t rqb = pack_bf16x2_rn(rq, rq);
  const uint32_t rkb = pack_bf16x2_rn(rk, rk);
  const uint4 rq4{rqb, rqb, rqb, rqb};
  const uint4 rk4{rkb, rkb, rkb, rkb};
  q_lo = hmul4_u4(q_lo, rq4);
  q_hi = hmul4_u4(q_hi, rq4);
  k_lo = hmul4_u4(k_lo, rk4);
  k_hi = hmul4_u4(k_hi, rk4);
}

// 32-lane warp-parallel 16x16 unit lower-triangular inverse (exact FP32 8x8 solve + 2-MMA Tensor Core Schur!):
//   Depth-7 FP32 forward substitution for M0 & M1 + 2x mma.m16n8k16 for X = -M1 @ (B @ M0) (~80 cyc Schur!)
__device__ __forceinline__ void invert_16x16_diag_fp32_warp(
    float (*diag_smem)[24], __nv_bfloat16 (*dst_ai)[kBC], uint32_t lane) {
  const uint32_t sub = (lane >> 3) & 1u;
  const uint32_t col = lane & 7u;
  const uint32_t base_rc = sub * 8u;

  if (lane < 16u) {
    float m[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      float val = (i == col) ? 1.0f : 0.0f;
#pragma unroll
      for (uint32_t k_i = 0u; k_i < i; ++k_i) {
        val -= diag_smem[base_rc + i][base_rc + k_i] * m[k_i];
      }
      m[i] = val;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      const float peer = __shfl_xor_sync(0xFFFFu, m[i], 1);
      if ((col & 1u) == 0u) {
        *reinterpret_cast<uint32_t*>(&dst_ai[base_rc + i][swz_16_col(base_rc + i, base_rc + col)]) =
            pack_bf16x2_rn(m[i], peer);
      }
    }
  } else {
    // Lanes 16..31 zero the upper-right 8x8 quadrant dst_ai[0..7][8..15] in 1 coalesced uint2 store!
    const uint32_t zr = (lane - 16u) >> 1;
    const uint32_t zc = 8u + ((lane & 1u) * 4u);
    *reinterpret_cast<uint2*>(&dst_ai[zr][swz_16_col(zr, zc)]) = uint2{0u, 0u};
  }
  __syncwarp();

  // 2-instruction Tensor Core Schur block: T = B @ M0, then X = -M1 @ T!
  const uint32_t gid = lane >> 2;
  const uint32_t c2 = (lane & 3u) * 2u;
  const uint32_t b_a0 = pack_bf16x2_rn(diag_smem[8u + gid][c2], diag_smem[8u + gid][c2 + 1u]);
  const uint32_t row_ld = lane & 15u;
  const uint32_t col_ld = swz_16_col(row_ld, (lane >> 4) * 8u);
  uint32_t tb0, tb1, tb2, tb3;
  ldmatrix_x4_trans_b16(to_shared(&dst_ai[row_ld][col_ld]), tb0, tb1, tb2, tb3);
  float4 t_acc{0.0f, 0.0f, 0.0f, 0.0f};
  mma_m16n8k16_bf16(t_acc, b_a0, 0u, 0u, 0u, tb0, 0u);
  *reinterpret_cast<uint32_t*>(&dst_ai[8u + gid][swz_16_col(8u + gid, c2)]) = pack_bf16x2_rn(t_acc.x, t_acc.y);
  __syncwarp();

  uint32_t ma0, ma1, ma2, ma3;
  ldmatrix_x4_b16(to_shared(&dst_ai[row_ld][col_ld]), ma0, ma1, ma2, ma3);
  ldmatrix_x4_trans_b16(to_shared(&dst_ai[row_ld][col_ld]), tb0, tb1, tb2, tb3);
  float4 x_acc{0.0f, 0.0f, 0.0f, 0.0f};
  mma_m16n8k16_bf16(x_acc, 0u, 0u, 0u, ma3, 0u, tb1);
  *reinterpret_cast<uint32_t*>(&dst_ai[8u + gid][swz_16_col(8u + gid, c2)]) =
      pack_bf16x2_rn(x_acc.z, x_acc.w) ^ 0x80008000u;
}
#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <bool kBoundedDiag, bool kFuseFb>
__global__ void __launch_bounds__(256, 2) kda_intra_inv_kernel(
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_g_or_fa,
    const __grid_constant__ CUtensorMap tmap_fb_w,
    const __nv_bfloat16* __restrict__ f_a_ptr,
    int64_t fa_stride_t,
    int32_t fa_tma_ok,
    const __nv_bfloat16* __restrict__ raw_beta,
    int64_t beta_stride_t,
    int64_t beta_stride_h,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t* __restrict__ meta_hdr,
    const ChunkMeta* __restrict__ chunk_meta,
    __nv_bfloat16* __restrict__ k_scaled,
    __nv_bfloat16* __restrict__ q_scaled,
    __nv_bfloat16* __restrict__ kg,
    __nv_bfloat16* __restrict__ a_qk,
    __nv_bfloat16* __restrict__ a_beta,
    float* __restrict__ gk_last_exp,
    uint32_t H,
    FastDivmodU32 fdd_h,
    float scale_f,
    float lower_bound_f,
    int32_t use_lower_bound) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  IntraSmem& S = *reinterpret_cast<IntraSmem*>(smem_raw);

  const uint32_t tid = threadIdx.x;  // 0..255 (8 warps, 128 regs/thread -> 0 spills!)
  const uint32_t warp = tid >> 5;    // 0..7
  const uint32_t lane = tid & 31u;

  if (warp == 0u && elect_one_lane()) {
    mbar_init(&S.mbar_tma, 1u);
    if constexpr (kFuseFb) {
      mbar_init(&S.mbar_fb_done, 1u);
    }
    prefetch_tensormap(&tmap_q);
    prefetch_tensormap(&tmap_k);
    if constexpr (!kFuseFb) {
      prefetch_tensormap(&tmap_g_or_fa);
    } else {
      if (fa_tma_ok != 0) {
        prefetch_tensormap(&tmap_g_or_fa);
      }
      prefetch_tensormap(&tmap_fb_w);
    }
  }
  if constexpr (kFuseFb) {
    if (warp == 0u) {
      tcgen05_alloc(&S.s_taddr, 64u);
      tcgen05_relinquish();
    }
  }
  fence_barrier_init();
  __syncthreads();

  const uint32_t taddr = kFuseFb ? S.s_taddr : 0u;
  pdl_wait_primary();

  const uint32_t nc_tot = meta_hdr[0];
  const uint32_t total_work = nc_tot * H;
  uint32_t work = blockIdx.x;

  // 256 threads = 32 row-pairs x 8 lanes/row; each thread owns 2 adjacent rows (r0, r0+1) in the SAME 16-row sub-chunk!
  const uint32_t r0_base = (tid >> 3) * 2u;  // 0, 2, 4, ..., 62
  const uint32_t c_lo = (tid & 7u) * 8u;
  const uint32_t c_hi = c_lo + 64u;
  const uint32_t row_mask = 0xFFu << (lane & 24u);
  const uint32_t sb = r0_base >> 4;          // 0..3 (shared by r0_base and r0_base + 1!)
  const uint32_t r_sub0 = r0_base & 15u;
  uint32_t tma_par = 0u;
  uint32_t fb_par = 0u;

  auto issue_tma_chunk = [&](uint32_t w) {
    uint32_t wc = 0u, wh = 0u;
    fdd_h.divmod(w, wc, wh);
    const ChunkMeta wcm = chunk_meta[wc];
    S.s_next_cm = wcm;
    const int32_t wtok0 = wcm.tok_start;
    if constexpr (!kFuseFb) {
      mbar_arrive_expect_tx(&S.mbar_tma, 6u * 8192u);
      tma_load_3d(to_shared(&S.tile.tma_in.q[0][0][0]), &tmap_q, 0, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_in.q[1][0][0]), &tmap_q, 64, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_in.k[0][0][0]), &tmap_k, 0, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_in.k[1][0][0]), &tmap_k, 64, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_in.g[0][0][0]), &tmap_g_or_fa, 0, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_in.g[1][0][0]), &tmap_g_or_fa, 64, int32_t(wh), wtok0, &S.mbar_tma);
    } else {
      const uint32_t tx_bytes = (fa_tma_ok != 0) ? (10u * 8192u) : (8u * 8192u);
      const int32_t w_y0 = int32_t(wh * kHeadDim);
      mbar_arrive_expect_tx(&S.mbar_tma, tx_bytes);
      tma_load_3d(to_shared(&S.tile.tma_fb.q[0][0][0]), &tmap_q, 0, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_fb.q[1][0][0]), &tmap_q, 64, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_fb.k[0][0][0]), &tmap_k, 0, int32_t(wh), wtok0, &S.mbar_tma);
      tma_load_3d(to_shared(&S.tile.tma_fb.k[1][0][0]), &tmap_k, 64, int32_t(wh), wtok0, &S.mbar_tma);
      if (fa_tma_ok != 0) {
        tma_load_2d(to_shared(&S.tile.tma_fb.fa[0][0][0]), &tmap_g_or_fa, 0, wtok0, &S.mbar_tma);
        tma_load_2d(to_shared(&S.tile.tma_fb.fa[1][0][0]), &tmap_g_or_fa, 64, wtok0, &S.mbar_tma);
      }
      tma_load_2d(to_shared(&S.tile.tma_fb.w_k0[0][0]), &tmap_fb_w, 0, w_y0, &S.mbar_tma);
      tma_load_2d(to_shared(&S.sGcum[32][0]), &tmap_fb_w, 64, w_y0, &S.mbar_tma);
    }
  };

  // Issue initial chunk's async TMA loads immediately + publish initial S.s_next_cm!
  if (work < total_work && warp == 0u && elect_one_lane()) {
    issue_tma_chunk(work);
  } else if (work >= total_work && tid == 0u) {
    pdl_trigger_secondary();
  }
  __syncthreads();

  const float lb_log2e = lower_bound_f * kLog2E;
  const float half_lb_log2e = 0.5f * lb_log2e;
  const float2 half_lb2 = make_float2(half_lb_log2e, half_lb_log2e);

  while (work < total_work) {
    uint32_t c = 0u, h = 0u;
    fdd_h.divmod(work, c, h);
    const ChunkMeta cm = S.s_next_cm;
    const int64_t tok0 = cm.tok_start;
    const uint32_t C_act = static_cast<uint32_t>(cm.valid_len);
    const size_t ch_idx = static_cast<size_t>(work);

    const float exp_a = fast_exp2f(__ldg(&a_log[h]) * kLog2E);
    const float half_exp_a = 0.5f * exp_a;
    const float2 half_exp2 = make_float2(half_exp_a, half_exp_a);
    const float neg_exp_a_log2e = -exp_a * kLog2E;

    // -----------------------------------------------------------------------
    // Phase 1: Bulk TMA Load + [Optional tcgen05 f_b_proj] + Q/K L2Norm + Beta + Gate + Log2 Cumsum
    // -----------------------------------------------------------------------
    const float* dt_h = dt_bias + static_cast<size_t>(h) * kHeadDim;

    // Keep normalized q_hat and k_hat for both rows in registers (32 regs out of 128 -> zero spills!)
    uint4 qh_lo[2], qh_hi[2], kh_lo[2], kh_hi[2];

    if constexpr (!kFuseFb) {
      if (tid < kBT) {
        float b_val = 0.0f;
        if (tid < C_act) {
          const float rb = __bfloat162float(
              __ldg(&raw_beta[(tok0 + int64_t(tid)) * beta_stride_t + int64_t(h) * beta_stride_h]));
          b_val = fast_sigmoidf(rb);
        }
        S.sBeta[tid] = b_val;
        S.sBetaB16[tid] = __float2bfloat16(b_val);
      }

      mbar_wait_parity(&S.mbar_tma, tma_par & 1u);
      ++tma_par;

#pragma unroll
      for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t row = r0_base + rr;
        if (row < C_act) {
          const uint32_t phys_c8 = swz_b16_col(row, c_lo);

          // Scope 1a: Interleaved single-pass FFMA2 L2Norm on Q and K
          {
            uint4 qv0 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.q[0][row][phys_c8]);
            uint4 qv1 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.q[1][row][phys_c8]);
            uint4 kv0 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.k[0][row][phys_c8]);
            uint4 kv1 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.k[1][row][phys_c8]);
            l2norm_16_bf16_qk_pair(qv0, qv1, kv0, kv1, scale_f, row_mask);
            qh_lo[rr] = qv0;
            qh_hi[rr] = qv1;
            kh_lo[rr] = kv0;
            kh_hi[rr] = kv1;
          }

          // Scope 1b: 1-MUFU tanh + FFMA2 gate activation from SMEM -> swizzled sGcum (half-by-half for 0 spills!)
          {
            const uint4 gv0 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.g[0][row][phys_c8]);
            const uint4 gv1 = *reinterpret_cast<const uint4*>(&S.tile.tma_in.g[1][row][phys_c8]);
            if constexpr (kBoundedDiag) {
              auto emit4 = [&](uint32_t w0, uint32_t w1, const float* db_p, float* dst) {
                const float4 db = *reinterpret_cast<const float4*>(db_p);
                const float2 g0 = eval_gate_log2_bounded_tanh2(
                    unpack_bf16x2_fast(w0), mul_f32x2(half_exp2, make_float2(db.x, db.y)), half_exp2, half_lb2);
                const float2 g1 = eval_gate_log2_bounded_tanh2(
                    unpack_bf16x2_fast(w1), mul_f32x2(half_exp2, make_float2(db.z, db.w)), half_exp2, half_lb2);
                *reinterpret_cast<float4*>(dst) = float4{g0.x, g0.y, g1.x, g1.y};
              };
              emit4(gv0.x, gv0.y, dt_h + c_lo, &S.sGcum[row][swz_g_col(c_lo)]);
              emit4(gv0.z, gv0.w, dt_h + c_lo + 4u, &S.sGcum[row][swz_g_col(c_lo + 4u)]);
              emit4(gv1.x, gv1.y, dt_h + c_hi, &S.sGcum[row][swz_g_col(c_hi)]);
              emit4(gv1.z, gv1.w, dt_h + c_hi + 4u, &S.sGcum[row][swz_g_col(c_hi + 4u)]);
            } else {
              auto emit4_unb = [&](uint32_t w0, uint32_t w1, const float* db_p, float* dst) {
                const float4 db = *reinterpret_cast<const float4*>(db_p);
                const float2 g0 = unpack_bf16x2_fast(w0);
                const float2 g1 = unpack_bf16x2_fast(w1);
                *reinterpret_cast<float4*>(dst) = float4{
                    eval_gate_log2(g0.x, db.x, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                    eval_gate_log2(g0.y, db.y, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                    eval_gate_log2(g1.x, db.z, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                    eval_gate_log2(g1.y, db.w, neg_exp_a_log2e, lb_log2e, use_lower_bound)};
              };
              emit4_unb(gv0.x, gv0.y, dt_h + c_lo, &S.sGcum[row][swz_g_col(c_lo)]);
              emit4_unb(gv0.z, gv0.w, dt_h + c_lo + 4u, &S.sGcum[row][swz_g_col(c_lo + 4u)]);
              emit4_unb(gv1.x, gv1.y, dt_h + c_hi, &S.sGcum[row][swz_g_col(c_hi)]);
              emit4_unb(gv1.z, gv1.w, dt_h + c_hi + 4u, &S.sGcum[row][swz_g_col(c_hi + 4u)]);
            }
          }
        } else {
          qh_lo[rr] = uint4{0u, 0u, 0u, 0u};
          qh_hi[rr] = uint4{0u, 0u, 0u, 0u};
          kh_lo[rr] = uint4{0u, 0u, 0u, 0u};
          kh_hi[rr] = uint4{0u, 0u, 0u, 0u};
          const float4 zf{0.0f, 0.0f, 0.0f, 0.0f};
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo + 4u)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi + 4u)]) = zf;
        }
      }
      __syncthreads();

      // 8-segment vectorized FADD2 float4 parallel column cumsum over sGcum[64][128]
      {
        const uint32_t col4 = (tid & 31u) * 4u;
        const uint32_t seg = tid >> 5;
        const uint32_t r_start = seg * 8u;
        float2 acc_lo = make_float2(0.0f, 0.0f);
        float2 acc_hi = make_float2(0.0f, 0.0f);
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const float4 cur = *reinterpret_cast<const float4*>(&S.sGcum[r_start + r][col4]);
          acc_lo = add_f32x2(acc_lo, make_float2(cur.x, cur.y));
          acc_hi = add_f32x2(acc_hi, make_float2(cur.z, cur.w));
          *reinterpret_cast<float4*>(&S.sGcum[r_start + r][col4]) =
              float4{acc_lo.x, acc_lo.y, acc_hi.x, acc_hi.y};
        }
        *reinterpret_cast<float4*>(&S.tile.sSegSum[seg][col4]) =
            float4{acc_lo.x, acc_lo.y, acc_hi.x, acc_hi.y};
        __syncthreads();
        if (seg > 0u) {
          float2 carry_lo = make_float2(0.0f, 0.0f);
          float2 carry_hi = make_float2(0.0f, 0.0f);
          for (uint32_t s = 0u; s < seg; ++s) {
            const float4 ps = *reinterpret_cast<const float4*>(&S.tile.sSegSum[s][col4]);
            carry_lo = add_f32x2(carry_lo, make_float2(ps.x, ps.y));
            carry_hi = add_f32x2(carry_hi, make_float2(ps.z, ps.w));
          }
#pragma unroll
          for (uint32_t r = 0u; r < 8u; ++r) {
            const float4 cur = *reinterpret_cast<const float4*>(&S.sGcum[r_start + r][col4]);
            const float2 lo = add_f32x2(make_float2(cur.x, cur.y), carry_lo);
            const float2 hi = add_f32x2(make_float2(cur.z, cur.w), carry_hi);
            *reinterpret_cast<float4*>(&S.sGcum[r_start + r][col4]) = float4{lo.x, lo.y, hi.x, hi.y};
          }
        }
      }
      __syncthreads();
    } else {
      // Hoist raw_beta + dt_h loads BEFORE mbar_wait_parity(&S.mbar_tma) so L2 latency hides behind TMA wait!
      const uint32_t wg = tid >> 7;
      const uint32_t d = tid & 127u;
      const uint32_t swz_d = swz_g_col(d);
      const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;
      const float dt_b = __ldg(&dt_h[d]);
      const float dt_scaled = half_exp_a * dt_b;
      const float2 dt_sc2 = make_float2(dt_scaled, dt_scaled);

      if (tid >= 192u) {
        const uint32_t b_row = tid - 192u;
        float b_val = 0.0f;
        if (b_row < C_act) {
          const float rb = __bfloat162float(
              __ldg(&raw_beta[(tok0 + int64_t(b_row)) * beta_stride_t + int64_t(h) * beta_stride_h]));
          b_val = fast_sigmoidf(rb);
        }
        S.sBeta[b_row] = b_val;
        S.sBetaB16[b_row] = __float2bfloat16(b_val);
      }

      // Unaligned / small-stride f_a path: load f_a collaboratively into SWZ128 SMEM while TMA finishes q/k/w!
      if (__builtin_expect(fa_tma_ok == 0, 0)) {
        const uint32_t fa_r = tid >> 2;
        const uint32_t fa_q = tid & 3u;
        const __nv_bfloat16* row_ptr = (fa_r < C_act) ? (f_a_ptr + (tok0 + int64_t(fa_r)) * fa_stride_t) : nullptr;
#pragma unroll
        for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
#pragma unroll
          for (uint32_t c8 = 0u; c8 < 2u; ++c8) {
            const uint32_t col = (fa_q * 2u + c8) * 8u;
            uint4 packed{0u, 0u, 0u, 0u};
            if (row_ptr != nullptr) {
              alignas(16) __nv_bfloat16 tmp[8];
#pragma unroll
              for (uint32_t u = 0u; u < 8u; ++u) {
                tmp[u] = row_ptr[k_half * 64u + col + u];
              }
              packed = *reinterpret_cast<const uint4*>(tmp);
            }
            *reinterpret_cast<uint4*>(&S.tile.tma_fb.fa[k_half][fa_r][swz_b16_col(fa_r, col)]) = packed;
          }
        }
        fence_proxy_async_shared();
        __syncthreads();
      }

      mbar_wait_parity(&S.mbar_tma, tma_par & 1u);
      ++tma_par;
      tcgen05_fence_after_thread_sync();

      // 1. Fire 8 async Blackwell SM103 tcgen05.mma (M=128, N=64, K=128) -> TMEM [0..63] IMMEDIATELY!
      if (warp == 0u && elect_one_lane()) {
        constexpr uint32_t idesc_fb = make_mma_inst_desc_bf16(128u, 64u, Major::K, Major::K);
        const uint32_t wk0_base = to_shared(&S.tile.tma_fb.w_k0[0][0]);
        const uint32_t wk1_base = to_shared(&S.sGcum[32][0]);
        const uint32_t fa_base = to_shared(&S.tile.tma_fb.fa[0][0][0]);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t da = make_mma_smem_desc(wk0_base + k16 * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(fa_base + k16 * 32u, 0u, 1024u);
          tcgen05_mma_f16_ss(taddr, da, db, idesc_fb, k16 ? 1u : 0u);
        }
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t da = make_mma_smem_desc(wk1_base + k16 * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(fa_base + 8192u + k16 * 32u, 0u, 1024u);
          tcgen05_mma_f16_ss(taddr, da, db, idesc_fb, 1u);
        }
        tcgen05_commit_arrive(&S.mbar_fb_done);
      }

      // 2. COMPLETELY OVERLAPPED behind async tcgen05.mma: Single-Pass FFMA2+HMUL2 Q/K L2Norm!
#pragma unroll
      for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t row = r0_base + rr;
        if (row < C_act) {
          const uint32_t phys_c8 = swz_b16_col(row, c_lo);
          uint4 qv0 = *reinterpret_cast<const uint4*>(&S.tile.tma_fb.q[0][row][phys_c8]);
          uint4 qv1 = *reinterpret_cast<const uint4*>(&S.tile.tma_fb.q[1][row][phys_c8]);
          uint4 kv0 = *reinterpret_cast<const uint4*>(&S.tile.tma_fb.k[0][row][phys_c8]);
          uint4 kv1 = *reinterpret_cast<const uint4*>(&S.tile.tma_fb.k[1][row][phys_c8]);
          l2norm_16_bf16_qk_pair(qv0, qv1, kv0, kv1, scale_f, row_mask);
          qh_lo[rr] = qv0;
          qh_hi[rr] = qv1;
          kh_lo[rr] = kv0;
          kh_hi[rr] = kv1;
        } else {
          qh_lo[rr] = uint4{0u, 0u, 0u, 0u};
          qh_hi[rr] = uint4{0u, 0u, 0u, 0u};
          kh_lo[rr] = uint4{0u, 0u, 0u, 0u};
          kh_hi[rr] = uint4{0u, 0u, 0u, 0u};
        }
      }

      // 3. Direct TMEM readout -> 1-MUFU tanh + FFMA2 Fused Gate + 2-WG Tree-Prefix In-Register Cumsum!
      mbar_wait_parity(&S.mbar_fb_done, fb_par & 1u);
      ++fb_par;
      tcgen05_fence_after_thread_sync();

      if constexpr (kBoundedDiag) {
        uint32_t raw[32];
        tcgen05_ld_32x32b_x32(taddr + lane_hi + wg * 32u, raw);
        tcgen05_wait_ld();
        tcgen05_fence_before_thread_sync();

        if (wg == 0u) {
          float acc = 0.0f;
          if (__builtin_expect(C_act == kBT, 1)) {
#pragma unroll
            for (uint32_t j = 0u; j < 32u; j += 4u) {
              const float2 g01 = eval_gate_log2_bounded_tanh2(
                  make_float2(__uint_as_float(raw[j + 0u]), __uint_as_float(raw[j + 1u])),
                  dt_sc2, half_exp2, half_lb2);
              const float2 g23 = eval_gate_log2_bounded_tanh2(
                  make_float2(__uint_as_float(raw[j + 2u]), __uint_as_float(raw[j + 3u])),
                  dt_sc2, half_exp2, half_lb2);
              const float s1 = g01.x + g01.y;
              const float s2 = s1 + g23.x;
              const float s3 = s2 + g23.y;
              const float2 acc2 = make_float2(acc, acc);
              const float2 a01 = add_f32x2(acc2, make_float2(g01.x, s1));
              const float2 a23 = add_f32x2(acc2, make_float2(s2, s3));
              S.sGcum[j + 0u][swz_d] = a01.x;
              S.sGcum[j + 1u][swz_d] = a01.y;
              S.sGcum[j + 2u][swz_d] = a23.x;
              S.sGcum[j + 3u][swz_d] = a23.y;
              acc = a23.y;
            }
          } else {
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
              if (j < C_act) {
                acc += eval_gate_log2_bounded_tanh(__uint_as_float(raw[j]), dt_scaled, half_exp_a, half_lb_log2e);
              }
              S.sGcum[j][swz_d] = acc;
            }
          }
        } else {
          float acc = 0.0f;
          if (__builtin_expect(C_act == kBT, 1)) {
#pragma unroll
            for (uint32_t j = 0u; j < 32u; j += 4u) {
              const float2 g01 = eval_gate_log2_bounded_tanh2(
                  make_float2(__uint_as_float(raw[j + 0u]), __uint_as_float(raw[j + 1u])),
                  dt_sc2, half_exp2, half_lb2);
              const float2 g23 = eval_gate_log2_bounded_tanh2(
                  make_float2(__uint_as_float(raw[j + 2u]), __uint_as_float(raw[j + 3u])),
                  dt_sc2, half_exp2, half_lb2);
              const float s1 = g01.x + g01.y;
              const float s2 = s1 + g23.x;
              const float s3 = s2 + g23.y;
              const float2 acc2 = make_float2(acc, acc);
              const float2 a01 = add_f32x2(acc2, make_float2(g01.x, s1));
              const float2 a23 = add_f32x2(acc2, make_float2(s2, s3));
              raw[j + 0u] = __float_as_uint(a01.x);
              raw[j + 1u] = __float_as_uint(a01.y);
              raw[j + 2u] = __float_as_uint(a23.x);
              raw[j + 3u] = __float_as_uint(a23.y);
              acc = a23.y;
            }
          } else {
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
              if ((32u + j) < C_act) {
                acc += eval_gate_log2_bounded_tanh(__uint_as_float(raw[j]), dt_scaled, half_exp_a, half_lb_log2e);
              }
              raw[j] = __float_as_uint(acc);
            }
          }
        }
        __syncthreads();

        if (wg == 1u) {
          const float carry = S.sGcum[31u][swz_d];
          const float2 carry2 = make_float2(carry, carry);
#pragma unroll
          for (uint32_t j = 0u; j < 32u; j += 2u) {
            const float2 g_tot = add_f32x2(
                make_float2(__uint_as_float(raw[j]), __uint_as_float(raw[j + 1u])), carry2);
            S.sGcum[32u + j][swz_d] = g_tot.x;
            S.sGcum[32u + j + 1u][swz_d] = g_tot.y;
            if (j == 30u) {
              gk_last_exp[ch_idx * kHeadDim + d] = fast_exp2f(g_tot.y);
            }
          }
        }
      } else {
        float acc = 0.0f;
        const uint32_t base_r = wg * 32u;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
          uint32_t raw[16];
          tcgen05_ld_32x32b_x16(taddr + lane_hi + base_r + sub * 16u, raw);
          tcgen05_wait_ld();
          const uint32_t r_off = base_r + sub * 16u;
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t r = r_off + j;
            if (r < C_act) {
              acc += eval_gate_log2(__uint_as_float(raw[j]), dt_b, neg_exp_a_log2e, lb_log2e, use_lower_bound);
            }
            S.sGcum[r][swz_d] = acc;
          }
        }
        tcgen05_fence_before_thread_sync();
        __syncthreads();

        if (wg == 1u) {
          const float carry = S.sGcum[31u][swz_d];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) {
            const float g_tot = S.sGcum[32u + j][swz_d] + carry;
            S.sGcum[32u + j][swz_d] = g_tot;
            if (j == 31u) {
              gk_last_exp[ch_idx * kHeadDim + d] = fast_exp2f(g_tot);
            }
          }
        }
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Phase 2a: Emit K_scaled, Q_scaled, KG, gk_last_exp + stage Diagonal tiles
    //   For kBoundedDiag: 0-MUFU fast_rcp_f32x2_bf16 (1-step minimax NR) + native HMUL2 scaling!
    // -----------------------------------------------------------------------
    const size_t ck_base = ch_idx * size_t(kBT) * size_t(kHeadDim);
    const size_t aqk_base = ch_idx * size_t(kBT) * size_t(kBT);
    if constexpr (!kFuseFb) {
      if (tid < kHeadDim) {
        gk_last_exp[ch_idx * kHeadDim + tid] = fast_exp2f(S.sGcum[kBT - 1u][swz_g_col(tid)]);
      }
    }

    {
      const uint32_t mid_row = sb * kBC + 8u;
      const uint32_t wgrp = lane >> 3;  // 0..3 (all 4 row-pairs in a warp share the exact same sb!)
      const uint32_t wcol = lane & 7u;
#pragma unroll
      for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t cb = half ? c_hi : c_lo;
        const uint32_t sc0 = swz_g_col(cb);
        const uint32_t sc1 = swz_g_col(cb + 4u);
        float4 gl0{0.0f, 0.0f, 0.0f, 0.0f}, gl1{0.0f, 0.0f, 0.0f, 0.0f};
        float4 gm0{0.0f, 0.0f, 0.0f, 0.0f}, gm1{0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (kBoundedDiag) {
          gm0 = *reinterpret_cast<const float4*>(&S.sGcum[mid_row][sc0]);
          gm1 = *reinterpret_cast<const float4*>(&S.sGcum[mid_row][sc1]);
          float4 my_src;
          if (wgrp == 0u) {
            my_src = gm0;
          } else if (wgrp == 1u) {
            my_src = gm1;
          } else if (wgrp == 2u) {
            const float4 g0 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc0]);
            my_src = float4{g0.x - gm0.x, g0.y - gm0.y, g0.z - gm0.z, g0.w - gm0.w};
          } else {
            const float4 g1 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc1]);
            my_src = float4{g1.x - gm1.x, g1.y - gm1.y, g1.z - gm1.z, g1.w - gm1.w};
          }
          // Pack exp2(my_src) as 2 bf16x2 (halves shuffles and register pressure -> zero spills!)
          const uint32_t pe0 = pack_bf16x2_rn(fast_exp2f(my_src.x), fast_exp2f(my_src.y));
          const uint32_t pe1 = pack_bf16x2_rn(fast_exp2f(my_src.z), fast_exp2f(my_src.w));
          auto bcast2 = [&](uint32_t g_id) -> uint2 {
            const uint32_t sl = (g_id << 3) | wcol;
            return uint2{__shfl_sync(0xFFFFFFFFu, pe0, sl), __shfl_sync(0xFFFFFFFFu, pe1, sl)};
          };
          const uint2 m0 = bcast2(0u);
          const uint2 m1 = bcast2(1u);
          const uint2 l0 = bcast2(2u);
          const uint2 l1 = bcast2(3u);
          const uint4 emx4{m0.x, m0.y, m1.x, m1.y};
          const uint4 elx4{l0.x, l0.y, l1.x, l1.y};

#pragma unroll
          for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t row = r0_base + rr;
            const size_t goff = ck_base + size_t(row) * kHeadDim + cb;
            const uint32_t cb_swz = swz_b16_col(row, cb);
            if (row < C_act) {
              const float4 gr0 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc0]);
              const float4 gr1 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc1]);
              const uint4 qv = half ? qh_hi[rr] : qh_lo[rr];
              const uint4 kv = half ? kh_hi[rr] : kh_lo[rr];

              const float2 d0 = sub_f32x2(make_float2(gr0.x, gr0.y), make_float2(gm0.x, gm0.y));
              const float2 d1 = sub_f32x2(make_float2(gr0.z, gr0.w), make_float2(gm0.z, gm0.w));
              const float2 d2 = sub_f32x2(make_float2(gr1.x, gr1.y), make_float2(gm1.x, gm1.y));
              const float2 d3 = sub_f32x2(make_float2(gr1.z, gr1.w), make_float2(gm1.z, gm1.w));

              const float2 e0 = make_float2(fast_exp2f(d0.x), fast_exp2f(d0.y));
              const float2 e1 = make_float2(fast_exp2f(d1.x), fast_exp2f(d1.y));
              const float2 e2 = make_float2(fast_exp2f(d2.x), fast_exp2f(d2.y));
              const float2 e3 = make_float2(fast_exp2f(d3.x), fast_exp2f(d3.y));

              // 0-MUFU BF16-exact reciprocals via 1-step minimax Newton-Raphson (FFMA2/FMUL2)!
              const float2 ie0 = fast_rcp_f32x2_bf16(e0);
              const float2 ie1 = fast_rcp_f32x2_bf16(e1);
              const float2 ie2 = fast_rcp_f32x2_bf16(e2);
              const float2 ie3 = fast_rcp_f32x2_bf16(e3);

              const uint4 em4{
                  pack_bf16x2_rn(e0.x, e0.y),
                  pack_bf16x2_rn(e1.x, e1.y),
                  pack_bf16x2_rn(e2.x, e2.y),
                  pack_bf16x2_rn(e3.x, e3.y)};
              const uint4 iem4{
                  pack_bf16x2_rn(ie0.x, ie0.y),
                  pack_bf16x2_rn(ie1.x, ie1.y),
                  pack_bf16x2_rn(ie2.x, ie2.y),
                  pack_bf16x2_rn(ie3.x, ie3.y)};

              const uint4 ef4 = hmul4_u4(em4, emx4);
              const uint4 kzd4 = hmul4_u4(kv, iem4);
              *reinterpret_cast<uint4*>(k_scaled + goff) = hmul4_u4(kv, ef4);
              *reinterpret_cast<uint4*>(q_scaled + goff) = hmul4_u4(qv, ef4);
              *reinterpret_cast<uint4*>(kg + goff) = hmul4_u4(kzd4, elx4);
              *reinterpret_cast<uint4*>(&S.tile.bnd.kz[sb][r_sub0 + rr][cb_swz]) = kzd4;
              *reinterpret_cast<uint4*>(&S.tile.bnd.qd[row][cb_swz]) = hmul4_u4(qv, em4);
              *reinterpret_cast<uint4*>(&S.tile.bnd.kd[row][cb_swz]) = hmul4_u4(kv, em4);
              // Save kzd4 into dead qh registers for immediate off-diag kz[4..9] staging (zero barrier, zero reload!)
              if (half == 0u) {
                qh_lo[rr] = kzd4;
              } else {
                qh_hi[rr] = kzd4;
              }
            } else {
              const uint4 z4{0u, 0u, 0u, 0u};
              *reinterpret_cast<uint4*>(k_scaled + goff) = z4;
              *reinterpret_cast<uint4*>(q_scaled + goff) = z4;
              *reinterpret_cast<uint4*>(kg + goff) = z4;
              *reinterpret_cast<uint4*>(&S.tile.bnd.qd[row][cb_swz]) = z4;
              *reinterpret_cast<uint4*>(&S.tile.bnd.kd[row][cb_swz]) = z4;
              *reinterpret_cast<uint4*>(&S.tile.bnd.kz[sb][r_sub0 + rr][cb_swz]) = z4;
              if (half == 0u) {
                qh_lo[rr] = z4;
              } else {
                qh_hi[rr] = z4;
              }
            }
          }
        } else {
          gl0 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc0]);
          gl1 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc1]);
#pragma unroll
          for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t row = r0_base + rr;
            const size_t goff = ck_base + size_t(row) * kHeadDim + cb;
            const uint4 qv = half ? qh_hi[rr] : qh_lo[rr];
            const uint4 kv = half ? kh_hi[rr] : kh_lo[rr];
            if (row < C_act) {
              const float4 gr0 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc0]);
              const float4 gr1 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc1]);
              const uint32_t* qw = reinterpret_cast<const uint32_t*>(&qv);
              const uint32_t* kw = reinterpret_cast<const uint32_t*>(&kv);

              uint32_t ks_w[4], qs_w[4], kg_w[4];
              auto emit_unb = [&](int idx, float gx, float gy, float lx, float ly) {
                const float2 qf = unpack_bf16x2_fast(qw[idx]);
                const float2 kf = unpack_bf16x2_fast(kw[idx]);
                const float2 ef = make_float2(fast_exp2f(gx), fast_exp2f(gy));
                const float2 dl = sub_f32x2(make_float2(lx, ly), make_float2(gx, gy));
                const float2 eb = make_float2(fast_exp2f(dl.x), fast_exp2f(dl.y));
                const float2 ks2 = mul_f32x2(kf, ef);
                const float2 qs2 = mul_f32x2(qf, ef);
                const float2 kg2 = mul_f32x2(kf, eb);
                ks_w[idx] = pack_bf16x2_rn(ks2.x, ks2.y);
                qs_w[idx] = pack_bf16x2_rn(qs2.x, qs2.y);
                kg_w[idx] = pack_bf16x2_rn(kg2.x, kg2.y);
              };
              emit_unb(0, gr0.x, gr0.y, gl0.x, gl0.y);
              emit_unb(1, gr0.z, gr0.w, gl0.z, gl0.w);
              emit_unb(2, gr1.x, gr1.y, gl1.x, gl1.y);
              emit_unb(3, gr1.z, gr1.w, gl1.z, gl1.w);

              *reinterpret_cast<uint4*>(k_scaled + goff) = uint4{ks_w[0], ks_w[1], ks_w[2], ks_w[3]};
              *reinterpret_cast<uint4*>(q_scaled + goff) = uint4{qs_w[0], qs_w[1], qs_w[2], qs_w[3]};
              *reinterpret_cast<uint4*>(kg + goff) = uint4{kg_w[0], kg_w[1], kg_w[2], kg_w[3]};
              *reinterpret_cast<uint4*>(&S.tile.unb_diag.qd[row][cb]) = qv;
              *reinterpret_cast<uint4*>(&S.tile.unb_diag.kd[row][cb]) = kv;
            } else {
              const uint4 z4{0u, 0u, 0u, 0u};
              *reinterpret_cast<uint4*>(k_scaled + goff) = z4;
              *reinterpret_cast<uint4*>(q_scaled + goff) = z4;
              *reinterpret_cast<uint4*>(kg + goff) = z4;
              *reinterpret_cast<uint4*>(&S.tile.unb_diag.qd[row][cb]) = z4;
              *reinterpret_cast<uint4*>(&S.tile.unb_diag.kd[row][cb]) = z4;
            }
          }
        }
      }
    }
    // Phase 2-fused (kBoundedDiag == true): stage off-diag kz[4..9] straight from qh registers
    // with ZERO barrier & ZERO SMEM reload, then ALL 8 WARPS compute all 10 dual-MMA tiles +
    // 4 exact FP32 warp-parallel 8x8->16x16 diag inverses + 6 upper-tri A_qk zeros!
    Phase3Smem& P3 = *reinterpret_cast<Phase3Smem*>(&S.sGcum[0][0]);

    if constexpr (kBoundedDiag) {
      if (sb < 3u) {
        const uint32_t wgrp = lane >> 3;
        const uint32_t wcol = lane & 7u;
        auto bcast_inter_exp_b16 = [&](uint32_t r_to, uint32_t r_from, uint4& e_lo, uint4& e_hi) {
          const uint32_t cb_mine = (wgrp >= 2u) ? c_hi : c_lo;
          const uint32_t off4 = (wgrp & 1u) * 4u;
          const uint32_t sc = swz_g_col(cb_mine + off4);
          const float4 gt = *reinterpret_cast<const float4*>(&S.sGcum[r_to][sc]);
          const float4 gf = *reinterpret_cast<const float4*>(&S.sGcum[r_from][sc]);
          const uint32_t p0 = pack_bf16x2_rn(fast_exp2f(gt.x - gf.x), fast_exp2f(gt.y - gf.y));
          const uint32_t p1 = pack_bf16x2_rn(fast_exp2f(gt.z - gf.z), fast_exp2f(gt.w - gf.w));
          auto b2 = [&](uint32_t g_id) -> uint2 {
            const uint32_t sl = (g_id << 3) | wcol;
            return uint2{__shfl_sync(0xFFFFFFFFu, p0, sl), __shfl_sync(0xFFFFFFFFu, p1, sl)};
          };
          const uint2 l0 = b2(0u), l1 = b2(1u), h0 = b2(2u), h1 = b2(3u);
          e_lo = uint4{l0.x, l0.y, l1.x, l1.y};
          e_hi = uint4{h0.x, h0.y, h1.x, h1.y};
        };

        const uint32_t s1_slot = 4u + ((sb + 1u) * sb) / 2u + sb;
        const uint32_t mid_row = sb * kBC + 8u;
        const uint32_t a1_row = (sb + 1u) * kBC + 8u;
        uint4 e1_lo, e1_hi;
        bcast_inter_exp_b16(a1_row, mid_row, e1_lo, e1_hi);

        uint4 e2_lo{0u, 0u, 0u, 0u}, e2_hi{0u, 0u, 0u, 0u};
        if (sb < 2u) {
          bcast_inter_exp_b16((sb + 2u) * kBC + 8u, a1_row, e2_lo, e2_hi);
        }
        uint4 e3_lo{0u, 0u, 0u, 0u}, e3_hi{0u, 0u, 0u, 0u};
        if (sb == 0u) {
          bcast_inter_exp_b16(56u, 40u, e3_lo, e3_hi);
        }

#pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
          const uint32_t rsub = r_sub0 + rr;
          const uint32_t swz_lo = swz_b16_col(rsub, c_lo);
          const uint32_t swz_hi = swz_b16_col(rsub, c_hi);
          uint4 vl = hmul4_u4(qh_lo[rr], e1_lo);
          uint4 vh = hmul4_u4(qh_hi[rr], e1_hi);
          *reinterpret_cast<uint4*>(&S.tile.bnd.kz[s1_slot][rsub][swz_lo]) = vl;
          *reinterpret_cast<uint4*>(&S.tile.bnd.kz[s1_slot][rsub][swz_hi]) = vh;
          if (sb < 2u) {
            const uint32_t s2_slot = 4u + ((sb + 2u) * (sb + 1u)) / 2u + sb;
            vl = hmul4_u4(vl, e2_lo);
            vh = hmul4_u4(vh, e2_hi);
            *reinterpret_cast<uint4*>(&S.tile.bnd.kz[s2_slot][rsub][swz_lo]) = vl;
            *reinterpret_cast<uint4*>(&S.tile.bnd.kz[s2_slot][rsub][swz_hi]) = vh;
          }
          if (sb == 0u) {
            *reinterpret_cast<uint4*>(&S.tile.bnd.kz[4u + 3u][rsub][swz_lo]) = hmul4_u4(vl, e3_lo);
            *reinterpret_cast<uint4*>(&S.tile.bnd.kz[4u + 3u][rsub][swz_hi]) = hmul4_u4(vh, e3_hi);
          }
        }
      }
      __syncthreads();

      // S.sGcum is 100% DEAD now -> ALL 8 WARPS run in parallel with ZERO internal barriers!
      //   Warps 0..3: Diag dual-MMA -> sAkkDiag[warp] -> 32-lane parallel 8x8->16x16 FP32 inverse -> P3.sAi[0,2,5,9]!
      //   Warps 4..5: 2 off-diag dual-MMAs each (tiles 0,4 and 1,5) -> P3.sAkkOff!
      //   Warps 6..7: 1 off-diag dual-MMA each (tiles 2 and 3) + zero 3 upper-tri A_qk tiles each!
      if (warp < 4u) {
        const uint32_t base = warp * kBC;
        float4 q0, q1, k0, k1;
        mma_tile_16x16_ldm_dual(
            q0, q1, k0, k1, &S.tile.bnd.qd[base], &S.tile.bnd.kd[base], &S.tile.bnd.kz[warp][0], lane);
        store_aqk_16x16_vec4(a_qk, aqk_base, base, base, q0, q1, true, lane);
        const uint32_t gid = lane >> 2;
        const uint32_t c0 = (lane & 3u) * 2u;
        const uint32_t r0 = gid, r1 = gid + 8u;
        const float br0 = S.sBeta[base + r0], br1 = S.sBeta[base + r1];
        *reinterpret_cast<float2*>(&S.sAkkDiag[warp][r0][c0]) =
            float2{(c0 < r0) ? k0.x * br0 : 0.0f, (c0 + 1u < r0) ? k0.y * br0 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkkDiag[warp][r1][c0]) =
            float2{(c0 < r1) ? k0.z * br1 : 0.0f, (c0 + 1u < r1) ? k0.w * br1 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkkDiag[warp][r0][8u + c0]) =
            float2{(c0 + 8u < r0) ? k1.x * br0 : 0.0f, (c0 + 9u < r0) ? k1.y * br0 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkkDiag[warp][r1][8u + c0]) =
            float2{(c0 + 8u < r1) ? k1.z * br1 : 0.0f, (c0 + 9u < r1) ? k1.w * br1 : 0.0f};
        __syncwarp();
        const uint32_t ai_idx = (0x09050200u >> (warp * 8u)) & 0xFFu;
        invert_16x16_diag_fp32_warp(S.sAkkDiag[warp], P3.sAi[ai_idx].data, lane);
      } else {
        const uint32_t w4 = warp - 4u;  // 0..3
        if (w4 < 2u) {
          // Fused quad-MMA sharing matQ & matK across 2 adjacent off-diag tiles (33% fewer ldmatrix!):
          //   w4 == 0: Row 2 tiles t=1 (2,0) & t=2 (2,1); w4 == 1: Row 3 tiles t=3 (3,0) & t=4 (3,1)
          const uint32_t q_base = (w4 == 0u) ? 32u : 48u;
          const uint32_t t_a = (w4 == 0u) ? 1u : 3u;
          const uint32_t t_b = t_a + 1u;
          float4 qa0, qa1, qb0, qb1, ka0, ka1, kb0, kb1;
          mma_tile_16x32_ldm_quad(
              qa0, qa1, qb0, qb1, ka0, ka1, kb0, kb1,
              &S.tile.bnd.qd[q_base], &S.tile.bnd.kd[q_base],
              &S.tile.bnd.kz[4u + t_a][0], &S.tile.bnd.kz[4u + t_b][0], lane);
          store_aqk_16x16_vec4(a_qk, aqk_base, q_base, 0u, qa0, qa1, false, lane);
          store_aqk_16x16_vec4(a_qk, aqk_base, q_base, kBC, qb0, qb1, false, lane);
          const uint32_t gid = lane >> 2;
          const float br0 = S.sBeta[q_base + gid];
          const float br1 = S.sBeta[q_base + gid + 8u];
          stmatrix_16x16_bf16(
              P3.sAkkOff[t_a],
              float4{ka0.x * br0, ka0.y * br0, ka0.z * br1, ka0.w * br1},
              float4{ka1.x * br0, ka1.y * br0, ka1.z * br1, ka1.w * br1},
              false, lane);
          stmatrix_16x16_bf16(
              P3.sAkkOff[t_b],
              float4{kb0.x * br0, kb0.y * br0, kb0.z * br1, kb0.w * br1},
              float4{kb1.x * br0, kb1.y * br0, kb1.z * br1, kb1.w * br1},
              false, lane);
        } else {
          // w4 == 2: tile t=0 (1,0) + zeros 0..2; w4 == 3: tile t=5 (3,2) + zeros 3..5
          const uint32_t t = (w4 == 2u) ? 0u : 5u;
          const uint32_t q_base = (w4 == 2u) ? kBC : 48u;
          const uint32_t k_base = (w4 == 2u) ? 0u : 32u;
          float4 q0, q1, k0, k1;
          mma_tile_16x16_ldm_dual(
              q0, q1, k0, k1, &S.tile.bnd.qd[q_base], &S.tile.bnd.kd[q_base], &S.tile.bnd.kz[4u + t][0], lane);
          store_aqk_16x16_vec4(a_qk, aqk_base, q_base, k_base, q0, q1, false, lane);
          const uint32_t gid = lane >> 2;
          const float br0 = S.sBeta[q_base + gid];
          const float br1 = S.sBeta[q_base + gid + 8u];
          stmatrix_16x16_bf16(
              P3.sAkkOff[t],
              float4{k0.x * br0, k0.y * br0, k0.z * br1, k0.w * br1},
              float4{k1.x * br0, k1.y * br0, k1.z * br1, k1.w * br1},
              false, lane);
          const uint32_t r = lane >> 1;
          const uint32_t c8 = (lane & 1u) * 8u;
          const uint32_t ut0 = (w4 - 2u) * 3u;
#pragma unroll
          for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t ut = ut0 + k;
            const uint32_t usi = static_cast<uint32_t>((0x020101000000ull >> (ut * 8u)) & 0xFFu);
            const uint32_t usj = static_cast<uint32_t>((0x030302030201ull >> (ut * 8u)) & 0xFFu);
            *reinterpret_cast<uint4*>(&a_qk[aqk_base + (usi * kBC + r) * kBT + usj * kBC + c8]) =
                uint4{0u, 0u, 0u, 0u};
          }
        }
      }
      __syncthreads();
    } else {
      __syncthreads();
      // Unbounded diagonal path: ALL 8 WARPS split the 4 diag 16x16 blocks (2 warps/blk, contiguous float4/uint2 loads!)
      {
        if (warp < 6u) {
          const uint32_t r = lane >> 1;
          const uint32_t c8 = (lane & 1u) * 8u;
          const uint32_t usi = static_cast<uint32_t>((0x020101000000ull >> (warp * 8u)) & 0xFFu);
          const uint32_t usj = static_cast<uint32_t>((0x030302030201ull >> (warp * 8u)) & 0xFFu);
          *reinterpret_cast<uint4*>(&a_qk[aqk_base + (usi * kBC + r) * kBT + usj * kBC + c8]) = uint4{0u, 0u, 0u, 0u};
        }
        const uint32_t blk = warp >> 1;
        const uint32_t sub_w = warp & 1u;
        const uint32_t base = blk * kBC;
        const uint32_t d4 = lane * 4u;
        const uint32_t sc4 = swz_g_col(d4);
#pragma unroll 1
        for (uint32_t idx = 0u; idx < 8u; ++idx) {
          const uint32_t r = idx * 2u + ((idx & 1u) ^ sub_w);
          const uint32_t gr_idx = base + r;
          if (lane < 16u) {
            if (lane > r) a_qk[aqk_base + gr_idx * kBT + (base + lane)] = __float2bfloat16(0.0f);
            if (lane >= r) S.sAkkDiag[blk][r][lane] = 0.0f;
          }
          const uint2 qr_raw = *reinterpret_cast<const uint2*>(&S.tile.unb_diag.qd[gr_idx][d4]);
          const uint2 kr_raw = *reinterpret_cast<const uint2*>(&S.tile.unb_diag.kd[gr_idx][d4]);
          const float4 gr_f4 = *reinterpret_cast<const float4*>(&S.sGcum[gr_idx][sc4]);
          const float2 q_r0 = unpack_bf16x2_fast(qr_raw.x);
          const float2 q_r1 = unpack_bf16x2_fast(qr_raw.y);
          const float2 k_r0 = unpack_bf16x2_fast(kr_raw.x);
          const float2 k_r1 = unpack_bf16x2_fast(kr_raw.y);
          const float2 g_r0 = make_float2(gr_f4.x, gr_f4.y);
          const float2 g_r1 = make_float2(gr_f4.z, gr_f4.w);
          const float beta_r = S.sBeta[gr_idx];
          for (uint32_t j = 0u; j <= r; ++j) {
            const uint32_t gc_idx = base + j;
            const float4 gc_f4 = *reinterpret_cast<const float4*>(&S.sGcum[gc_idx][sc4]);
            const uint2 kj_raw = *reinterpret_cast<const uint2*>(&S.tile.unb_diag.kd[gc_idx][d4]);
            const float2 dg0 = sub_f32x2(g_r0, make_float2(gc_f4.x, gc_f4.y));
            const float2 dg1 = sub_f32x2(g_r1, make_float2(gc_f4.z, gc_f4.w));
            const float2 e0 = make_float2(fast_exp2f(dg0.x), fast_exp2f(dg0.y));
            const float2 e1 = make_float2(fast_exp2f(dg1.x), fast_exp2f(dg1.y));
            const float2 kj0 = mul_f32x2(unpack_bf16x2_fast(kj_raw.x), e0);
            const float2 kj1 = mul_f32x2(unpack_bf16x2_fast(kj_raw.y), e1);
            const float2 dq2 = fma_f32x2(q_r1, kj1, mul_f32x2(q_r0, kj0));
            const float2 dk2 = fma_f32x2(k_r1, kj1, mul_f32x2(k_r0, kj0));
            float dq = dq2.x + dq2.y;
            float dk = dk2.x + dk2.y;
#pragma unroll
            for (uint32_t m = 16u; m > 0u; m >>= 1) {
              dq += __shfl_xor_sync(0xFFFFFFFFu, dq, m);
              dk += __shfl_xor_sync(0xFFFFFFFFu, dk, m);
            }
            if (lane == 0u) {
              a_qk[aqk_base + gr_idx * kBT + gc_idx] = __float2bfloat16(dq);
              if (j < r) S.sAkkDiag[blk][r][j] = dk * beta_r;
            }
          }
        }
      }
      __syncthreads();

      const uint32_t anc_row = sb * kBC;
      const uint32_t s1_slot = ((sb + 1u) * sb) / 2u + sb;
      const uint32_t a1_row = (sb + 1u) * kBC;

#pragma unroll
      for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t cb = half ? c_hi : c_lo;
        const uint32_t sc0 = swz_g_col(cb);
        const uint32_t sc1 = swz_g_col(cb + 4u);

        const bool act0 = (r0_base < C_act);
        const bool act1 = ((r0_base + 1u) < C_act);
        float4 gr_a0{0.0f, 0.0f, 0.0f, 0.0f}, gr_a1{0.0f, 0.0f, 0.0f, 0.0f};
        float4 gr_b0{0.0f, 0.0f, 0.0f, 0.0f}, gr_b1{0.0f, 0.0f, 0.0f, 0.0f};
        if (act0) {
          gr_a0 = *reinterpret_cast<const float4*>(&S.sGcum[r0_base][sc0]);
          gr_a1 = *reinterpret_cast<const float4*>(&S.sGcum[r0_base][sc1]);
        }
        if (act1) {
          gr_b0 = *reinterpret_cast<const float4*>(&S.sGcum[r0_base + 1u][sc0]);
          gr_b1 = *reinterpret_cast<const float4*>(&S.sGcum[r0_base + 1u][sc1]);
        }

        const uint4 kv_a = half ? kh_hi[0] : kh_lo[0];
        const uint4 kv_b = half ? kh_hi[1] : kh_lo[1];

        if (sb >= 1u) {
          const float4 ga0 = *reinterpret_cast<const float4*>(&S.sGcum[anc_row][sc0]);
          const float4 ga1 = *reinterpret_cast<const float4*>(&S.sGcum[anc_row][sc1]);
          auto emit_qwkw = [&](uint32_t row, bool act, uint4 qv, uint4 kv, float4 gr0, float4 gr1) {
            const uint32_t cb_swz = swz_b16_col(row, cb);
            if (act) {
              const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
              const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
              alignas(16) __nv_bfloat162 qo[4], ko[4];
              auto step = [&](int idx, float gx, float gy, float ax, float ay) {
                const float e0 = fast_exp2f(gx - ax), e1 = fast_exp2f(gy - ay);
                const float2 qf = __bfloat1622float2(q2[idx]);
                const float2 kf = __bfloat1622float2(k2[idx]);
                qo[idx] = __floats2bfloat162_rn(qf.x * e0, qf.y * e1);
                ko[idx] = __floats2bfloat162_rn(kf.x * e0, kf.y * e1);
              };
              step(0, gr0.x, gr0.y, ga0.x, ga0.y);
              step(1, gr0.z, gr0.w, ga0.z, ga0.w);
              step(2, gr1.x, gr1.y, ga1.x, ga1.y);
              step(3, gr1.z, gr1.w, ga1.z, ga1.w);
              *reinterpret_cast<uint4*>(&S.tile.unb_off.qw[row - kBC][cb_swz]) = *reinterpret_cast<const uint4*>(qo);
              *reinterpret_cast<uint4*>(&S.tile.unb_off.kw[row - kBC][cb_swz]) = *reinterpret_cast<const uint4*>(ko);
            } else {
              const uint4 z4{0u, 0u, 0u, 0u};
              *reinterpret_cast<uint4*>(&S.tile.unb_off.qw[row - kBC][cb_swz]) = z4;
              *reinterpret_cast<uint4*>(&S.tile.unb_off.kw[row - kBC][cb_swz]) = z4;
            }
          };
          emit_qwkw(r0_base, act0, half ? qh_hi[0] : qh_lo[0], kv_a, gr_a0, gr_a1);
          emit_qwkw(r0_base + 1u, act1, half ? qh_hi[1] : qh_lo[1], kv_b, gr_b0, gr_b1);
        }

        if (sb <= 2u) {
          float4 ga_prev0 = *reinterpret_cast<const float4*>(&S.sGcum[a1_row][sc0]);
          float4 ga_prev1 = *reinterpret_cast<const float4*>(&S.sGcum[a1_row][sc1]);

          auto init_v = [&](bool act, uint4 kv, float4 gr0, float4 gr1, float4& v0, float4& v1) {
            if (act) {
              const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
              const float2 kf0 = __bfloat1622float2(k2[0]);
              const float2 kf1 = __bfloat1622float2(k2[1]);
              const float2 kf2 = __bfloat1622float2(k2[2]);
              const float2 kf3 = __bfloat1622float2(k2[3]);
              v0 = float4{
                  kf0.x * fast_exp2f(ga_prev0.x - gr0.x),
                  kf0.y * fast_exp2f(ga_prev0.y - gr0.y),
                  kf1.x * fast_exp2f(ga_prev0.z - gr0.z),
                  kf1.y * fast_exp2f(ga_prev0.w - gr0.w)};
              v1 = float4{
                  kf2.x * fast_exp2f(ga_prev1.x - gr1.x),
                  kf2.y * fast_exp2f(ga_prev1.y - gr1.y),
                  kf3.x * fast_exp2f(ga_prev1.z - gr1.z),
                  kf3.y * fast_exp2f(ga_prev1.w - gr1.w)};
            } else {
              v0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
              v1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
            }
          };
          auto store_kz = [&](uint32_t slot, uint32_t rsub, float4 v0, float4 v1) {
            alignas(16) __nv_bfloat162 kzo[4] = {
                __floats2bfloat162_rn(v0.x, v0.y),
                __floats2bfloat162_rn(v0.z, v0.w),
                __floats2bfloat162_rn(v1.x, v1.y),
                __floats2bfloat162_rn(v1.z, v1.w)};
            *reinterpret_cast<uint4*>(&S.tile.unb_off.kz[slot][rsub][swz_b16_col(rsub, cb)]) =
                *reinterpret_cast<const uint4*>(kzo);
          };

          float4 va0, va1, vb0, vb1;
          init_v(act0, kv_a, gr_a0, gr_a1, va0, va1);
          init_v(act1, kv_b, gr_b0, gr_b1, vb0, vb1);
          store_kz(s1_slot, r_sub0, va0, va1);
          store_kz(s1_slot, r_sub0 + 1u, vb0, vb1);

          if (sb < 2u) {
            const uint32_t s2_slot = ((sb + 2u) * (sb + 1u)) / 2u + sb;
            const uint32_t a2_row = (sb + 2u) * kBC;
            const float4 ga_cur0 = *reinterpret_cast<const float4*>(&S.sGcum[a2_row][sc0]);
            const float4 ga_cur1 = *reinterpret_cast<const float4*>(&S.sGcum[a2_row][sc1]);
            const float4 e0{
                fast_exp2f(ga_cur0.x - ga_prev0.x),
                fast_exp2f(ga_cur0.y - ga_prev0.y),
                fast_exp2f(ga_cur0.z - ga_prev0.z),
                fast_exp2f(ga_cur0.w - ga_prev0.w)};
            const float4 e1{
                fast_exp2f(ga_cur1.x - ga_prev1.x),
                fast_exp2f(ga_cur1.y - ga_prev1.y),
                fast_exp2f(ga_cur1.z - ga_prev1.z),
                fast_exp2f(ga_cur1.w - ga_prev1.w)};
            va0 = float4{va0.x * e0.x, va0.y * e0.y, va0.z * e0.z, va0.w * e0.w};
            va1 = float4{va1.x * e1.x, va1.y * e1.y, va1.z * e1.z, va1.w * e1.w};
            vb0 = float4{vb0.x * e0.x, vb0.y * e0.y, vb0.z * e0.z, vb0.w * e0.w};
            vb1 = float4{vb1.x * e1.x, vb1.y * e1.y, vb1.z * e1.z, vb1.w * e1.w};
            ga_prev0 = ga_cur0;
            ga_prev1 = ga_cur1;
            store_kz(s2_slot, r_sub0, va0, va1);
            store_kz(s2_slot, r_sub0 + 1u, vb0, vb1);
          }
          if (sb == 0u) {
            const float4 ga3_0 = *reinterpret_cast<const float4*>(&S.sGcum[48u][sc0]);
            const float4 ga3_1 = *reinterpret_cast<const float4*>(&S.sGcum[48u][sc1]);
            const float4 e0{
                fast_exp2f(ga3_0.x - ga_prev0.x),
                fast_exp2f(ga3_0.y - ga_prev0.y),
                fast_exp2f(ga3_0.z - ga_prev0.z),
                fast_exp2f(ga3_0.w - ga_prev0.w)};
            const float4 e1{
                fast_exp2f(ga3_1.x - ga_prev1.x),
                fast_exp2f(ga3_1.y - ga_prev1.y),
                fast_exp2f(ga3_1.z - ga_prev1.z),
                fast_exp2f(ga3_1.w - ga_prev1.w)};
            va0 = float4{va0.x * e0.x, va0.y * e0.y, va0.z * e0.z, va0.w * e0.w};
            va1 = float4{va1.x * e1.x, va1.y * e1.y, va1.z * e1.z, va1.w * e1.w};
            vb0 = float4{vb0.x * e0.x, vb0.y * e0.y, vb0.z * e0.z, vb0.w * e0.w};
            vb1 = float4{vb1.x * e1.x, vb1.y * e1.y, vb1.z * e1.z, vb1.w * e1.w};
            store_kz(3u, r_sub0, va0, va1);
            store_kz(3u, r_sub0 + 1u, vb0, vb1);
          }
        }
      }
      __syncthreads();

      if (warp < 6u) {
        const uint32_t si = static_cast<uint32_t>((0x030303020201ull >> (warp * 8u)) & 0xFFu);
        const uint32_t sj = static_cast<uint32_t>((0x020100010000ull >> (warp * 8u)) & 0xFFu);
        const uint32_t q_base = si * kBC;
        const uint32_t k_base = sj * kBC;
        float4 q0, q1, k0, k1;
        mma_tile_16x16_ldm_dual(
            q0,
            q1,
            k0,
            k1,
            &S.tile.unb_off.qw[(si - 1u) * kBC],
            &S.tile.unb_off.kw[(si - 1u) * kBC],
            &S.tile.unb_off.kz[warp][0],
            lane);
        store_aqk_16x16_vec4(a_qk, aqk_base, q_base, k_base, q0, q1, false, lane);
        const uint32_t gid = lane >> 2;
        const float br0 = S.sBeta[q_base + gid];
        const float br1 = S.sBeta[q_base + gid + 8u];
        const float4 ak0{k0.x * br0, k0.y * br0, k0.z * br1, k0.w * br1};
        const float4 ak1{k1.x * br0, k1.y * br0, k1.z * br1, k1.w * br1};
        stmatrix_16x16_bf16(P3.sAkkOff[warp], ak0, ak1, false, lane);
      } else {
        const uint32_t b0 = (warp - 6u) * 2u;
        const uint32_t ai0 = (0x09050200u >> (b0 * 8u)) & 0xFFu;
        const uint32_t ai1 = (0x09050200u >> ((b0 + 1u) * 8u)) & 0xFFu;
        invert_16x16_diag_fp32_warp(S.sAkkDiag[b0], P3.sAi[ai0].data, lane);
        invert_16x16_diag_fp32_warp(S.sAkkDiag[b0 + 1u], P3.sAi[ai1].data, lane);
      }
      __syncthreads();
    }

    // S.tile (72 KiB) & S.sGcum[32..63] are 100% DEAD now!
    // Static strided schedule (ZERO global atomicAdd contention!) + Warp 7 overlaps next-chunk TMA
    // completely in parallel with Warps 0..5 executing Phase 3 Schur inversion!
    const uint32_t next_work = work + gridDim.x;

    // -----------------------------------------------------------------------
    // Phase 3: Ultra-Fast BF16 Tensor Core 64x64 Block Schur Inversion (100% inside P3!)
    //   sAi indices:    0=Ai00, 1=Ai10, 2=Ai11, 3=Ai20, 4=Ai21, 5=Ai22, 6=Ai30, 7=Ai31, 8=Ai32, 9=Ai33
    //   sAkkOff indices: 0=A10,  1=A20,  2=A21,  3=A30,  4=A31,  5=A32
    //   sTemp indices:  0=T21,  1=T31,  2=T20,  3=T30  (P20 & P30 stay in FP32 regs of Warps 4 & 5!)
    // -----------------------------------------------------------------------
    if (warp < 6u) {
      float4 p0{0.0f, 0.0f, 0.0f, 0.0f}, p1{0.0f, 0.0f, 0.0f, 0.0f};
      // Step 3.2: 6 warps in parallel (in-register chains for Ai10, Ai32, Ai21; P20 & P30 stay in FP32 regs!)
      if (warp == 0u) {
        float4 t0, t1, r0, r1;
        matmul_16x16_bf16(t0, t1, P3.sAi[2].data, P3.sAkkOff[0], lane);          // Ai11 @ A10
        matmul_16x16_bf16_regA(r0, r1, t0, t1, P3.sAi[0].data, lane);            // (Ai11 @ A10) @ Ai00
        stmatrix_16x16_bf16(P3.sAi[1].data, r0, r1, true, lane);                 // Ai10 = -Ai11 @ A10 @ Ai00
      } else if (warp == 1u) {
        float4 t0, t1, r0, r1;
        matmul_16x16_bf16(t0, t1, P3.sAi[9].data, P3.sAkkOff[5], lane);          // Ai33 @ A32
        matmul_16x16_bf16_regA(r0, r1, t0, t1, P3.sAi[5].data, lane);            // (Ai33 @ A32) @ Ai22
        stmatrix_16x16_bf16(P3.sAi[8].data, r0, r1, true, lane);                 // Ai32 = -Ai33 @ A32 @ Ai22
      } else if (warp == 2u) {
        float4 r0, r1;
        matmul_16x16_bf16(p0, p1, P3.sAkkOff[2], P3.sAi[2].data, lane);          // T21 = A21 @ Ai11
        stmatrix_16x16_bf16(P3.sTemp[0], p0, p1, false, lane);
        __syncwarp();
        matmul_16x16_bf16(r0, r1, P3.sAi[5].data, P3.sTemp[0], lane);            // Ai22 @ T21
        stmatrix_16x16_bf16(P3.sAi[4].data, r0, r1, true, lane);                 // Ai21 = -Ai22 @ T21
      } else if (warp == 3u) {
        matmul_16x16_bf16(p0, p1, P3.sAkkOff[4], P3.sAi[2].data, lane);          // T31 = A31 @ Ai11
        stmatrix_16x16_bf16(P3.sTemp[1], p0, p1, false, lane);
      } else if (warp == 4u) {
        matmul_16x16_bf16(p0, p1, P3.sAkkOff[1], P3.sAi[0].data, lane);          // P20 = A20 @ Ai00 (kept in FP32 regs!)
      } else {
        matmul_16x16_bf16(p0, p1, P3.sAkkOff[3], P3.sAi[0].data, lane);          // P30 = A30 @ Ai00 (kept in FP32 regs!)
      }
      asm volatile("bar.sync 1, 192;" ::: "memory");

      // Step 3.3 & 3.4: Warps 4-5 accumulate directly onto FP32 P20/P30 -> sync via tiny 64-thread bar.sync 2!
      if (warp == 3u) {
        float4 r0, r1;
        matmul_16x16_bf16(r0, r1, P3.sAi[8].data, P3.sTemp[0], lane);            // Ai32 @ T21
        matmul_16x16_bf16_acc(r0, r1, P3.sAi[9].data, P3.sTemp[1], lane);        // + Ai33 @ T31
        stmatrix_16x16_bf16(P3.sAi[7].data, r0, r1, true, lane);                 // Ai31 = -(Ai32 @ T21 + Ai33 @ T31)
      } else if (warp == 4u) {
        float4 r0, r1;
        matmul_16x16_bf16_acc(p0, p1, P3.sAkkOff[2], P3.sAi[1].data, lane);      // T20 = P20 + A21 @ Ai10
        stmatrix_16x16_bf16(P3.sTemp[2], p0, p1, false, lane);
        asm volatile("bar.sync 2, 64;" ::: "memory");
        matmul_16x16_bf16(r0, r1, P3.sAi[5].data, P3.sTemp[2], lane);            // Ai22 @ T20
        stmatrix_16x16_bf16(P3.sAi[3].data, r0, r1, true, lane);                 // Ai20 = -Ai22 @ T20
      } else if (warp == 5u) {
        float4 r0, r1;
        matmul_16x16_bf16_acc(p0, p1, P3.sAkkOff[4], P3.sAi[1].data, lane);      // T30 = P30 + A31 @ Ai10
        stmatrix_16x16_bf16(P3.sTemp[3], p0, p1, false, lane);
        asm volatile("bar.sync 2, 64;" ::: "memory");
        matmul_16x16_bf16(r0, r1, P3.sAi[9].data, P3.sTemp[3], lane);            // Ai33 @ T30
        matmul_16x16_bf16_acc(r0, r1, P3.sAi[8].data, P3.sTemp[2], lane);        // + Ai32 @ T20
        stmatrix_16x16_bf16(P3.sAi[6].data, r0, r1, true, lane);                 // Ai30 = -(Ai33 @ T30 + Ai32 @ T20)
      }
    } else if (warp == 7u && elect_one_lane()) {
      if (next_work < total_work) {
        issue_tma_chunk(next_work);
      }
    }
    __syncthreads();

    if (next_work >= total_work && tid == 0u) {
      pdl_trigger_secondary();
    }

    // Step 3.5: Bank-conflict-free LDS.128 (544B-strided sAi) + 4x __hmul2 beta scale -> coalesced uint4 store
    {
      const uint32_t c8 = (tid & 7u) * 8u;
      const uint32_t bj = c8 >> 4;
      const uint32_t c_sub = c8 & 8u;
      const uint4 beta_v = *reinterpret_cast<const uint4*>(&S.sBetaB16[c8]);
      const bool lower_blk = (bj <= sb);
      const uint32_t tile_idx = (sb * (sb + 1u)) / 2u + bj;
      const __nv_bfloat16 (*ai_tile)[kBC] = P3.sAi[tile_idx].data;
#pragma unroll
      for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t r = r0_base + rr;
        uint4 out_v{0u, 0u, 0u, 0u};
        if (lower_blk && r < C_act) {
          const uint32_t r_sub = r_sub0 + rr;
          const uint4 ai_v = *reinterpret_cast<const uint4*>(&ai_tile[r_sub][swz_16_col(r_sub, c_sub)]);
          out_v = hmul4_u4(ai_v, beta_v);
        }
        *reinterpret_cast<uint4*>(&a_beta[aqk_base + r * kBT + c8]) = out_v;
      }
    }

    work = next_work;
    if (work < total_work) {
      __syncthreads();
    }
  }
  if constexpr (kFuseFb) {
    __syncthreads();
    if (warp == 0u) {
      tcgen05_dealloc(taddr, 64u);
    }
  }
#endif  // LAOYAO_SM100_SPECIFIC_ARCH
}

// ---------------------------------------------------------------------------
// Kernel 3: Persistent Warp-Specialized tcgen05 TMEM-State Kernel (384 threads)
//   TMEM columns (512 total):
//     [  0, 128): S       FP32 [V=128, K=128] (resident across chunks!)
//     [128, 192): S_bf16  BF16 [V=128, K=128] (packed bf16x2 A operand for MMA3 & MMA4)
//     [192, 256): W^T     FP32 [K=128, T=64]  (also [192, 320) reused for D_ckpt [128,128]!)
//     [256, 320): U^T/NV^T FP32 [V=128, T=64]
//     [320, 352): NV_bf16 BF16 [V=128, T=64]  (packed bf16x2 A operand for MMA5 & MMA6)
//     [352, 416): O^T[0]  FP32 [V=128, T=64]
//     [416, 480): O^T[1]  FP32 [V=128, T=64]
// ---------------------------------------------------------------------------

struct StateSmem {
  alignas(1024) __nv_bfloat16 sKS[2][2][64][64];    // 32,768 B (2 stages x 2 SWZ128 atoms)
  alignas(1024) __nv_bfloat16 sV[2][2][64][64];     // 32,768 B
  alignas(1024) __nv_bfloat16 sQS[2][2][64][64];    // 32,768 B
  alignas(1024) __nv_bfloat16 sKG[2][2][64][64];    // 32,768 B
  alignas(1024) __nv_bfloat16 sAb[2][64][64];       // 16,384 B
  alignas(1024) __nv_bfloat16 sAqk[2][64][64];      // 16,384 B
  alignas(1024) __nv_bfloat16 sW[128][64];          // 16,384 B (-W^T SWZ128 MN-major; reused as sKG_ckpt)
  alignas(128) __nv_bfloat16 sO_out[64][160];       // 20,480 B (+16 banks/row -> conflict-free bf16x2 transpose!)
  alignas(128) float sGk[2][128];                   //  1,024 B (2-stage TMA-prefetched -> zero WG1 DRAM stall!)
  alignas(16) float sGk_ckpt[128];                  //    512 B
  alignas(16) __nv_bfloat16 sFa_ckpt[128];          //    256 B (mid-chunk ckpt on-chip f_b_proj staging)
  alignas(16) float sNormTmp[4];                    //     16 B
  alignas(8) uint64_t mbar_tma_full[2];
  alignas(8) uint64_t mbar_tma_empty[2];
  alignas(8) uint64_t mbar_mma1_done;
  alignas(8) uint64_t mbar_sw_ready;
  alignas(8) uint64_t mbar_sbf16_ready;
  alignas(8) uint64_t mbar_sdec_ready;
  alignas(8) uint64_t mbar_mma3_done;
  alignas(8) uint64_t mbar_nv_ready;
  alignas(8) uint64_t mbar_mma6_done;
  alignas(8) uint64_t mbar_mma5_done;
  alignas(8) uint64_t mbar_o_free[2];
  alignas(8) uint64_t mbar_o_smem_ready;
  alignas(8) uint64_t mbar_o_store_done;
  alignas(8) uint64_t mbar_ckpt_kg_ready;
  alignas(8) uint64_t mbar_mma_ckpt_done;
  alignas(8) uint64_t mbar_ckpt_sdec_ready;
  alignas(16) uint32_t s_taddr;
};
static_assert(sizeof(StateSmem) <= kSmemBudget, "StateSmem exceeds Blackwell 227 KiB dynamic SMEM budget");

// 3-stage TMA SMEM layout for interior segment Pass-1 Combined Ping-Pong (A, B) kernel (~202 KiB <= 227 KiB)
// Double-buffered sW[2] enables lookahead MMA1(it+1) completely hidden behind MMA_B2(it)!
struct SegAbSmem {
  alignas(1024) __nv_bfloat16 sKS[3][2][64][64];    // 49,152 B (3 stages x 2 SWZ128 atoms)
  alignas(1024) __nv_bfloat16 sV[3][2][64][64];     // 49,152 B
  alignas(1024) __nv_bfloat16 sKG[3][2][64][64];    // 49,152 B
  alignas(1024) __nv_bfloat16 sAb[3][64][64];       // 24,576 B
  alignas(1024) __nv_bfloat16 sW[2][128][64];       // 32,768 B (2-stage -W^T SWZ128 MN-major for lookahead MMA1!)
  alignas(128) float sGk[3][128];                   //  1,536 B (3-stage TMA-prefetched!)
  alignas(8) uint64_t mbar_tma_full[3];
  alignas(8) uint64_t mbar_tma_empty[3];
  alignas(8) uint64_t mbar_mma1_done;
  alignas(8) uint64_t mbar_sw_ready;
  alignas(8) uint64_t mbar_abf16_ready;
  alignas(8) uint64_t mbar_adec_ready;
  alignas(8) uint64_t mbar_mma_a1_done;
  alignas(8) uint64_t mbar_nva_ready;
  alignas(8) uint64_t mbar_mma_a2_done;
  alignas(8) uint64_t mbar_bbf16_ready;
  alignas(8) uint64_t mbar_bdec_ready;
  alignas(8) uint64_t mbar_mma_b1_done;
  alignas(8) uint64_t mbar_nvb_ready;
  alignas(8) uint64_t mbar_mma_b2_done;
  alignas(16) uint32_t s_taddr;
};
static_assert(sizeof(SegAbSmem) <= kSmemBudget, "SegAbSmem exceeds Blackwell 227 KiB dynamic SMEM budget");

union Pass1Smem {
  StateSmem st;
  SegAbSmem ab;
};
static_assert(sizeof(Pass1Smem) <= kSmemBudget, "Pass1Smem exceeds Blackwell 227 KiB dynamic SMEM budget");

struct ScanSmem {
  alignas(1024) __nv_bfloat16 sA[2][2][128][64];    // 65,536 B (2 stages x 2 SWZ128 atoms of A_p^T[128,128])
  alignas(1024) float4 sB[2][4][128];               // 16,384 B (2 stages x 16-V slice of B_p^T [v4=4, K=128, float4])
  alignas(1024) __nv_bfloat16 sH[128][64];          // 16,384 B (SWZ128 MN-major H_p^T[K=128, N=16] in cols 0..15)
  alignas(8) uint64_t mbar_tma[2];
  alignas(8) uint64_t mbar_mma;
  alignas(16) uint32_t s_taddr;
};
static_assert(sizeof(ScanSmem) * 2 <= kSmemBudget, "ScanSmem must fit 2 CTAs/SM in Blackwell 227 KiB budget");

struct StateParams {
  const __nv_bfloat16* k_raw;
  const __nv_bfloat16* raw_g;          // raw_g [T, H, 128] when fuse_fb == 0, else f_a [T, 128]
  const __nv_bfloat16* f_b_weight;     // [H*128, 128] when fuse_fb != 0, else nullptr
  int64_t fa_row_stride;               // f_a.stride(0) when fuse_fb != 0
  const float* a_log;
  const float* dt_bias;
  const float* gk_last_exp;
  StateElemT* ssm_state;
  int64_t state_stride_slot;
  const SeqMeta* seq_meta;
  const int32_t* in_state_indices;
  const int32_t* out_state_indices;
  const uint8_t* has_initial_state;
  const int32_t* checkpoint_offsets;
  const int32_t* checkpoint_state_indices;
  __nv_bfloat16* out;
  __nv_bfloat16* seg_a;
  float* seg_b;
  uint32_t H;
  uint32_t N;
  uint32_t slots_per_bh;
  float lower_bound_f;
  int32_t use_lower_bound;
  int32_t fuse_fb;
  int32_t use_has_init;
  int32_t has_checkpoints;
};

#if LAOYAO_SM100_SPECIFIC_ARCH
struct CkptPlan {
  bool has_bnd;
  bool has_mid;
  int32_t ckpt_chunk;
  int32_t ckpt_rem;
  int32_t ckpt_slot;
};

__device__ __forceinline__ CkptPlan get_ckpt_plan(
    const StateParams& p, uint32_t seq_id, int32_t seq_len, int32_t num_chunks) {
  CkptPlan cp{false, false, -1, 0, 0};
  if (p.has_checkpoints != 0 && seq_len > 0) {
    const int32_t off = p.checkpoint_offsets[seq_id];
    const int32_t slot = p.checkpoint_state_indices[seq_id];
    if (off > 0 && off <= seq_len && slot > 0) {
      cp.ckpt_slot = slot;
      if (off == seq_len) {
        cp.has_bnd = true;
        cp.ckpt_chunk = num_chunks - 1;
      } else if ((off & 63) == 0) {
        cp.has_bnd = true;
        cp.ckpt_chunk = (off >> 6) - 1;
      } else {
        cp.has_mid = true;
        cp.ckpt_chunk = off >> 6;
        cp.ckpt_rem = off & 63;
      }
    }
  }
  return cp;
}

__device__ __forceinline__ void get_seg_range(
    int32_t num_chunks, int32_t num_segs, int32_t seg_id, int32_t& lc_start, int32_t& lc_end) {
  if (num_segs >= 3) {
    // Seg 0 runs output+state alongside interior FMUL2 A/B segments in Pass 1:
    // weighting Seg 0 at 7/8 balances Pass 1 without inflating Pass 2 max chunks!
    const int32_t w_tot = 8 * num_segs - 1;
    const int32_t w_start = (seg_id == 0) ? 0 : (7 + (seg_id - 1) * 8);
    const int32_t w_end = 7 + seg_id * 8;
    lc_start = (w_start * num_chunks) / w_tot;
    lc_end = (w_end * num_chunks) / w_tot;
  } else {
    lc_start = (seg_id * num_chunks) / num_segs;
    lc_end = ((seg_id + 1) * num_chunks) / num_segs;
  }
}

__device__ __forceinline__ size_t get_seg_slot(
    uint32_t seq_id, uint32_t seg_idx, uint32_t h, uint32_t slots_per_bh, uint32_t H) {
  return (static_cast<size_t>(seq_id) * slots_per_bh + seg_idx) * H + h;
}

template <typename ElemT>
__device__ __forceinline__ void load_row_vec(float* dst32, const ElemT* src_row, uint32_t sub32) {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    const uint4* vp = reinterpret_cast<const uint4*>(src_row + sub32 * 32u);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint4 raw = vp[i];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        const float2 f = __bfloat1622float2(b2[j]);
        dst32[i * 8u + j * 2u] = f.x;
        dst32[i * 8u + j * 2u + 1u] = f.y;
      }
    }
  } else {
    const float4* fp = reinterpret_cast<const float4*>(src_row + sub32 * 32u);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      reinterpret_cast<float4*>(dst32)[i] = fp[i];
    }
  }
}

template <typename ElemT>
__device__ __forceinline__ void store_row_vec(ElemT* dst_row, const float* src32, uint32_t sub32) {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    uint4* vp = reinterpret_cast<uint4*>(dst_row + sub32 * 32u);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      alignas(16) __nv_bfloat162 b2[4];
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        b2[j] = __floats2bfloat162_rn(src32[i * 8u + j * 2u], src32[i * 8u + j * 2u + 1u]);
      }
      vp[i] = *reinterpret_cast<const uint4*>(b2);
    }
  } else {
    float4* fp = reinterpret_cast<float4*>(dst_row + sub32 * 32u);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      fp[i] = reinterpret_cast<const float4*>(src32)[i];
    }
  }
}

// In-warp 4x4 float transpose across each 4-lane quad (self-inverse involution)
__device__ __forceinline__ float4 transpose_4x4_warp(float4 in, uint32_t lane4) {
  const bool odd = (lane4 & 1u) != 0u;
  const bool hi2 = (lane4 & 2u) != 0u;
  const float s0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? in.x : in.y, 1);
  const float s1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? in.z : in.w, 1);
  const float a0 = odd ? s0 : in.x;
  const float a1 = odd ? in.y : s0;
  const float a2 = odd ? s1 : in.z;
  const float a3 = odd ? in.w : s1;
  const float b0 = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? a0 : a2, 2);
  const float b1 = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? a1 : a3, 2);
  return hi2 ? float4{b0, b1, a2, a3} : float4{a0, a1, b0, b1};
}

// Coalesced float4 I/O for seg_B with Split-V=8 layout [slot, v_blk=8, v4=4, K=128, float4]:
//   - Each 16-V slice is 8,192 contiguous bytes -> single 1D TMA load & 96-CTA parallelism in scan!
//   - In pass1/state2, 4-lane warp transpose gives 64B (2 full sectors) coalesced LDG.128/STG.128 per quad!
__device__ __forceinline__ void load_seg_b_sub32(float* dst32, const float* seg_b_slot, uint32_t v, uint32_t sub32) {
  const uint32_t v_blk = v >> 4;
  const uint32_t v4 = (v & 15u) >> 2;
  const uint32_t lane4 = v & 3u;
  const float4* base =
      reinterpret_cast<const float4*>(seg_b_slot) + (static_cast<size_t>(v_blk) * 4u + v4) * 128u + sub32 * 32u;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    reinterpret_cast<float4*>(dst32)[i] = transpose_4x4_warp(base[i * 4u + lane4], lane4);
  }
}

__device__ __forceinline__ void store_seg_b_sub32(float* seg_b_slot, const float* src32, uint32_t v, uint32_t sub32) {
  const uint32_t v_blk = v >> 4;
  const uint32_t v4 = (v & 15u) >> 2;
  const uint32_t lane4 = v & 3u;
  float4* base =
      reinterpret_cast<float4*>(seg_b_slot) + (static_cast<size_t>(v_blk) * 4u + v4) * 128u + sub32 * 32u;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    base[i * 4u + lane4] = transpose_4x4_warp(reinterpret_cast<const float4*>(src32)[i], lane4);
  }
}

// Coalesced transposed BF16 store for seg_A with layout [slot, K_out=128, K_in=128]:
//   Thread v (= k_in) packs adjacent (v, v^1) pairs via 1 xor-1 shuffle -> 64B coalesced half-warp STG.32!
__device__ __forceinline__ void store_seg_a_transposed_sub32(
    __nv_bfloat16* seg_a_slot, const uint32_t* raw32, uint32_t v, uint32_t sub32) {
  const uint32_t odd = v & 1u;
  const uint32_t col_pair = v & ~1u;
  const uint32_t k_base = sub32 * 32u;
#pragma unroll
  for (uint32_t j = 0u; j < 32u; j += 2u) {
    const float a = __uint_as_float(odd ? raw32[j] : raw32[j + 1u]);
    const float peer = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
    const float own = __uint_as_float(odd ? raw32[j + 1u] : raw32[j]);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(odd ? peer : own, odd ? own : peer);
    *reinterpret_cast<__nv_bfloat162*>(&seg_a_slot[(k_base + j + odd) * 128u + col_pair]) = p2;
  }
}

// Unified State + Output segment worker:
//   kMode == 0: Direct single-pass persistent loop over N*H tiles
//   kMode == 1: Pass 1 seg 0 (handles full seq if num_segs==1, else seg 0 -> writes H_1 to seg_B[slot 0])
//   kMode == 2: Pass 2 seg p in [1..num_segs-1] (loads H_p from seg_B[slot p-1], writes final if last seg)
template <bool kBf16, int kMode>
__device__ __forceinline__ void run_state_segment_body(
    StateSmem& S,
    const CUtensorMap* tmap_ks,
    const CUtensorMap* tmap_qs,
    const CUtensorMap* tmap_kg,
    const CUtensorMap* tmap_aqk,
    const CUtensorMap* tmap_ab,
    const CUtensorMap* tmap_v,
    const StateParams& p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wg = tid >> 7;
  const uint32_t wg_tid = tid & 127u;

  if (warp == 0u && elect_one_lane()) {
    mbar_init(&S.mbar_tma_full[0], 1u);
    mbar_init(&S.mbar_tma_full[1], 1u);
    mbar_init(&S.mbar_tma_empty[0], 1u);
    mbar_init(&S.mbar_tma_empty[1], 1u);
    mbar_init(&S.mbar_mma1_done, 1u);
    mbar_init(&S.mbar_sw_ready, 128u);
    mbar_init(&S.mbar_sbf16_ready, 128u);
    mbar_init(&S.mbar_sdec_ready, 128u);
    mbar_init(&S.mbar_mma3_done, 1u);
    mbar_init(&S.mbar_nv_ready, 128u);
    mbar_init(&S.mbar_mma6_done, 1u);
    mbar_init(&S.mbar_mma5_done, 1u);
    mbar_init(&S.mbar_o_free[0], 128u);
    mbar_init(&S.mbar_o_free[1], 128u);
    mbar_init(&S.mbar_o_smem_ready, 128u);
    mbar_init(&S.mbar_o_store_done, 64u);
    mbar_init(&S.mbar_ckpt_kg_ready, 128u);
    mbar_init(&S.mbar_mma_ckpt_done, 1u);
    mbar_init(&S.mbar_ckpt_sdec_ready, 128u);
    prefetch_tensormap(tmap_ks);
    prefetch_tensormap(tmap_qs);
    prefetch_tensormap(tmap_kg);
    prefetch_tensormap(tmap_aqk);
    prefetch_tensormap(tmap_ab);
    prefetch_tensormap(tmap_v);
  }
  if (warp == 0u) {
    tcgen05_alloc(&S.s_taddr, 512u);
    tcgen05_relinquish();
  }
  fence_barrier_init();
  __syncthreads();

  const uint32_t taddr = S.s_taddr;
  pdl_wait_primary();

  // Compute tile iteration bounds based on kMode
  uint32_t tile_start, tile_end, tile_step;
  int32_t fixed_seg_p = 0;
  if constexpr (kMode == 0) {
    tile_start = blockIdx.x;
    tile_end = p.N * p.H;
    tile_step = gridDim.x;
  } else {
    const uint32_t bh = blockIdx.x / p.slots_per_bh;
    tile_start = bh;
    tile_end = bh + 1u;
    tile_step = 1u;
    fixed_seg_p = (kMode == 1) ? 0 : static_cast<int32_t>((blockIdx.x % p.slots_per_bh) + 1u);
  }

  auto get_tile_range = [&](const SeqMeta& sm, int32_t& lc_start, int32_t& lc_end) -> bool {
    if (sm.num_chunks <= 0) return false;
    if constexpr (kMode == 0) {
      lc_start = 0;
      lc_end = sm.num_chunks;
      return true;
    } else if constexpr (kMode == 1) {
      get_seg_range(sm.num_chunks, sm.num_segs, 0, lc_start, lc_end);
      return lc_end > lc_start;
    } else {
      if (sm.num_segs < 3 || fixed_seg_p >= sm.num_segs) return false;
      get_seg_range(sm.num_chunks, sm.num_segs, fixed_seg_p, lc_start, lc_end);
      return lc_end > lc_start;
    }
  };

  // =========================================================================
  // ROLE 1: Warp 0 — tcgen05 MMA Issuer
  // =========================================================================
  if (warp == 0u) {
    if (elect_one_lane()) {
      constexpr uint32_t idesc_mn_k = make_mma_inst_desc_bf16(128u, 64u, Major::MN, Major::K);
      constexpr uint32_t idesc_k_k = make_mma_inst_desc_bf16(128u, 64u, Major::K, Major::K);
      constexpr uint32_t idesc_k_mn_64 = make_mma_inst_desc_bf16(128u, 64u, Major::K, Major::MN);
      constexpr uint32_t idesc_k_mn_128 = make_mma_inst_desc_bf16(128u, 128u, Major::K, Major::MN);

      uint32_t g_chunk = 0u;
      uint32_t ckpt_par = 0u;

      for (uint32_t tile = tile_start; tile < tile_end; tile += tile_step) {
        const uint32_t seq_id = tile / p.H;
        const SeqMeta sm = p.seq_meta[seq_id];
        int32_t lc_start = 0, lc_end = 0;
        if (!get_tile_range(sm, lc_start, lc_end)) continue;

        const CkptPlan cp = get_ckpt_plan(p, seq_id, sm.eos - sm.bos, sm.num_chunks);

        for (int32_t lc = lc_start; lc < lc_end; ++lc) {
          const uint32_t st = g_chunk & 1u;
          const uint32_t tma_par = (g_chunk >> 1) & 1u;
          const uint32_t p1 = g_chunk & 1u;
          const uint32_t o_buf = g_chunk & 1u;
          const uint32_t o_tcol = 352u + 64u * o_buf;
          const bool is_mid_ckpt = cp.has_mid && (lc == cp.ckpt_chunk);

          mbar_wait_parity(&S.mbar_tma_full[st], tma_par);
          tcgen05_fence_after_thread_sync();

          const uint32_t ks_base = to_shared(&S.sKS[st][0][0][0]);
          const uint32_t v_base = to_shared(&S.sV[st][0][0][0]);
          const uint32_t ab_base = to_shared(&S.sAb[st][0][0]);
          const uint32_t qs_base = to_shared(&S.sQS[st][0][0][0]);
          const uint32_t aqk_base = to_shared(&S.sAqk[st][0][0]);
          const uint32_t kg_base = to_shared(&S.sKG[st][0][0][0]);
          const uint32_t w_base = to_shared(&S.sW[0][0]);

          // MMA1: W^T [192, 256) = KS^T (MN-major) @ A_beta^T (K-major)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t da = make_mma_smem_desc(ks_base + k16 * 2048u, 8192u, 1024u);
            const uint64_t db = make_mma_smem_desc(ab_base + k16 * 32u, 0u, 1024u);
            tcgen05_mma_f16_ss(taddr + 192u, da, db, idesc_mn_k, k16 ? 1u : 0u);
          }
          tcgen05_commit_arrive(&S.mbar_mma1_done);

          // MMA2: U^T [256, 320) = V^T (MN-major) @ A_beta^T (K-major)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t da = make_mma_smem_desc(v_base + k16 * 2048u, 8192u, 1024u);
            const uint64_t db = make_mma_smem_desc(ab_base + k16 * 32u, 0u, 1024u);
            tcgen05_mma_f16_ss(taddr + 256u, da, db, idesc_mn_k, k16 ? 1u : 0u);
          }

          mbar_wait_parity(&S.mbar_sbf16_ready, p1);
          mbar_wait_parity(&S.mbar_sw_ready, p1);
          tcgen05_fence_after_thread_sync();

          // MMA3: NV^T [256, 320) += S_bf16 @ (-W^T)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(w_base + k16 * 2048u, 16384u, 1024u);
            tcgen05_mma_f16_ts(taddr + 256u, taddr + 128u + k16 * 8u, db, idesc_k_mn_64, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma3_done);

          // MMA4: OI^T [o_tcol] = S_bf16 @ QS^T
          if (g_chunk >= 2u) {
            mbar_wait_parity(&S.mbar_o_free[o_buf], ((g_chunk - 2u) >> 1) & 1u);
            tcgen05_fence_after_thread_sync();
          }
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(qs_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
            tcgen05_mma_f16_ts(taddr + o_tcol, taddr + 128u + k16 * 8u, db, idesc_k_k, k16 ? 1u : 0u);
          }

          mbar_wait_parity(&S.mbar_nv_ready, p1);
          mbar_wait_parity(&S.mbar_sdec_ready, p1);
          tcgen05_fence_after_thread_sync();

          if (__builtin_expect(is_mid_ckpt, 0)) {
            mbar_wait_parity(&S.mbar_ckpt_kg_ready, ckpt_par & 1u);
            tcgen05_fence_after_thread_sync();
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
              const uint64_t db = make_mma_smem_desc(w_base + k16 * 2048u, 8192u, 1024u);
              tcgen05_mma_f16_ts(taddr + 192u, taddr + 320u + k16 * 8u, db, idesc_k_mn_128, k16 ? 1u : 0u);
            }
            tcgen05_commit_arrive(&S.mbar_mma_ckpt_done);
            mbar_wait_parity(&S.mbar_ckpt_sdec_ready, ckpt_par & 1u);
            tcgen05_fence_after_thread_sync();
            ++ckpt_par;
          }

          // MMA6: S [0, 128) += NV_bf16 @ KG^T
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t db = make_mma_smem_desc(kg_base + k16 * 2048u, 8192u, 1024u);
            tcgen05_mma_f16_ts(taddr, taddr + 320u + k16 * 8u, db, idesc_k_mn_128, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma6_done);

          // MMA5: O^T [o_tcol] += NV_bf16 @ A_qk^T
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t db = make_mma_smem_desc(aqk_base + k16 * 32u, 0u, 1024u);
            tcgen05_mma_f16_ts(taddr + o_tcol, taddr + 320u + k16 * 8u, db, idesc_k_k, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma5_done);
          tcgen05_commit_arrive(&S.mbar_tma_empty[st]);

          ++g_chunk;
        }
      }
      if constexpr (kMode == 1) {
        pdl_trigger_secondary();
      }
    }
  }
  // =========================================================================
  // ROLE 2: Warp 1 — 2-Stage TMA Input Producer (including sGk 1D prefetch!)
  // =========================================================================
  else if (warp == 1u) {
    if (elect_one_lane()) {
      constexpr uint32_t kStageTxBytes = 10u * 8192u + 512u;  // 80 KiB + 512 B (sGk)
      uint32_t g_chunk = 0u;

      for (uint32_t tile = tile_start; tile < tile_end; tile += tile_step) {
        const uint32_t seq_id = tile / p.H;
        const uint32_t h = tile % p.H;
        const SeqMeta sm = p.seq_meta[seq_id];
        int32_t lc_start = 0, lc_end = 0;
        if (!get_tile_range(sm, lc_start, lc_end)) continue;

        for (int32_t lc = lc_start; lc < lc_end; ++lc) {
          const uint32_t st = g_chunk & 1u;
          if (g_chunk >= 2u) {
            mbar_wait_parity(&S.mbar_tma_empty[st], ((g_chunk - 2u) >> 1) & 1u);
          }
          const int32_t gc = sm.chunk_base + lc;
          const int32_t row_y = (gc * int32_t(p.H) + int32_t(h)) * int32_t(kBT);
          const int32_t tok_start = sm.bos + lc * int32_t(kBT);
          const float* gk_ptr = p.gk_last_exp + (static_cast<size_t>(gc) * p.H + h) * kHeadDim;

          mbar_arrive_expect_tx(&S.mbar_tma_full[st], kStageTxBytes);
          tma_load_2d(to_shared(&S.sKS[st][0][0][0]), tmap_ks, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKS[st][1][0][0]), tmap_ks, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sQS[st][0][0][0]), tmap_qs, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sQS[st][1][0][0]), tmap_qs, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][0][0][0]), tmap_kg, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][1][0][0]), tmap_kg, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sAb[st][0][0]), tmap_ab, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sAqk[st][0][0]), tmap_aqk, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][0][0][0]), tmap_v, 0, int32_t(h), tok_start, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][1][0][0]), tmap_v, 64, int32_t(h), tok_start, &S.mbar_tma_full[st]);
          tma_load_1d(to_shared(&S.sGk[st][0]), gk_ptr, 512u, &S.mbar_tma_full[st]);

          ++g_chunk;
        }
      }
    }
  }
  // =========================================================================
  // ROLE 3: Warps 2-3 (64 threads) — Asynchronous O Global-Store Pipeline
  // =========================================================================
  else if (warp == 2u || warp == 3u) {
    const uint32_t stid = tid - 64u;
    const uint32_t row_in_4 = stid >> 4;
    const uint32_t col8 = (stid & 15u) * 8u;
    uint32_t g_chunk = 0u;

    for (uint32_t tile = tile_start; tile < tile_end; tile += tile_step) {
      const uint32_t seq_id = tile / p.H;
      const uint32_t h = tile % p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      int32_t lc_start = 0, lc_end = 0;
      if (!get_tile_range(sm, lc_start, lc_end)) continue;

      for (int32_t lc = lc_start; lc < lc_end; ++lc) {
        const uint32_t p1 = g_chunk & 1u;
        mbar_wait_parity(&S.mbar_o_smem_ready, p1);

        const int32_t tok0 = sm.bos + lc * int32_t(kBT);
        const int32_t rem = sm.eos - tok0;
        const uint32_t C_act = static_cast<uint32_t>((rem < int32_t(kBT)) ? rem : int32_t(kBT));

#pragma unroll
        for (uint32_t rb = 0u; rb < kBT; rb += 4u) {
          const uint32_t r = rb + row_in_4;
          if (r < C_act) {
            const uint4 val = *reinterpret_cast<const uint4*>(&S.sO_out[r][col8]);
            *reinterpret_cast<uint4*>(
                p.out + (static_cast<size_t>(tok0 + int32_t(r)) * p.H + h) * kHeadDim + col8) = val;
          }
        }
        mbar_arrive(&S.mbar_o_store_done);
        ++g_chunk;
      }
    }
  }
  // =========================================================================
  // ROLE 4: WG1 (Warps 4-7, 128 threads) — State WG (1-pass TMEM + COW + Ckpt)
  // =========================================================================
  else if (wg == 1u) {
    const uint32_t v = wg_tid;
    const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;
    uint32_t g_chunk = 0u;
    uint32_t ckpt_par = 0u;

    for (uint32_t tile = tile_start; tile < tile_end; tile += tile_step) {
      const uint32_t seq_id = tile / p.H;
      const uint32_t h = tile % p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      const int32_t num_chunks = sm.num_chunks;
      const int32_t in_slot = p.in_state_indices[seq_id];
      const int32_t out_slot = p.out_state_indices[seq_id];
      const bool use_init = (in_slot > 0) && (p.use_has_init == 0 || p.has_initial_state[seq_id] != 0);

      // Zero-length sequence: handle COW copy or zero-init directly (only in Mode 0 or Mode 1!)
      if (num_chunks <= 0) {
        if constexpr (kMode != 2) {
          if (out_slot > 0 && !(use_init && in_slot == out_slot)) {
            StateElemT* dst_row = p.ssm_state + int64_t(out_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128;
            if (use_init) {
              const StateElemT* src_row =
                  p.ssm_state + int64_t(in_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128;
              constexpr uint32_t kVecs = kBf16 ? 16u : 32u;
#pragma unroll
              for (uint32_t i = 0u; i < kVecs; ++i) {
                reinterpret_cast<uint4*>(dst_row)[i] = reinterpret_cast<const uint4*>(src_row)[i];
              }
            } else {
              constexpr uint32_t kVecs = kBf16 ? 16u : 32u;
              const uint4 z{0u, 0u, 0u, 0u};
#pragma unroll
              for (uint32_t i = 0u; i < kVecs; ++i) {
                reinterpret_cast<uint4*>(dst_row)[i] = z;
              }
            }
          }
        }
        continue;
      }

      int32_t lc_start = 0, lc_end = 0;
      if (!get_tile_range(sm, lc_start, lc_end)) continue;

      const CkptPlan cp = get_ckpt_plan(p, seq_id, sm.eos - sm.bos, num_chunks);
      const StateElemT* in_row =
          (kMode != 2 && use_init)
              ? (p.ssm_state + int64_t(in_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
              : nullptr;
      const float* seg_in_slot =
          (kMode == 2)
              ? (p.seg_b +
                 get_seg_slot(seq_id, static_cast<uint32_t>(fixed_seg_p - 1), h, p.slots_per_bh, p.H) * 16384u)
              : nullptr;

      for (int32_t lc = lc_start; lc < lc_end; ++lc) {
        const uint32_t st = g_chunk & 1u;
        const uint32_t tma_par = (g_chunk >> 1) & 1u;
        const uint32_t p1 = g_chunk & 1u;
        const bool is_mid_ckpt = cp.has_mid && (lc == cp.ckpt_chunk);
        const bool store_prev_bnd_ckpt = cp.has_bnd && (lc > lc_start) && ((lc - 1) == cp.ckpt_chunk);

        if (lc == lc_start) {
          mbar_wait_parity(&S.mbar_tma_full[st], tma_par);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            float sr[32];
            if constexpr (kMode == 2) {
              load_seg_b_sub32(sr, seg_in_slot, v, sub);
            } else if (use_init) {
              load_row_vec<StateElemT>(sr, in_row, sub);
            } else {
#pragma unroll
              for (uint32_t j = 0u; j < 32u; ++j) sr[j] = 0.0f;
            }
            uint32_t h16[16];
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
              h16[j] = pack_bf16x2_rn(sr[2u * j], sr[2u * j + 1u]);
            }
            tcgen05_st_32x32b_x16(taddr + lane_hi + 128u + sub * 16u, h16);

            uint32_t s_out[32];
            if (!is_mid_ckpt) {
#pragma unroll
              for (uint32_t j = 0u; j < 32u; ++j) {
                s_out[j] = __float_as_uint(sr[j] * S.sGk[st][sub * 32u + j]);
              }
            } else {
#pragma unroll
              for (uint32_t j = 0u; j < 32u; ++j) {
                s_out[j] = __float_as_uint(sr[j]);
              }
            }
            tcgen05_st_32x32b_x32(taddr + lane_hi + sub * 32u, s_out);
          }
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_sbf16_ready);
          mbar_arrive(&S.mbar_sdec_ready);
        } else {
          mbar_wait_parity(&S.mbar_mma6_done, (g_chunk - 1u) & 1u);
          mbar_wait_parity(&S.mbar_tma_full[st], tma_par);
          tcgen05_fence_after_thread_sync();

          StateElemT* ckpt_row =
              store_prev_bnd_ckpt
                  ? (p.ssm_state + int64_t(cp.ckpt_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                  : nullptr;

          auto decay_64_vec4 = [&](uint32_t* raw, uint32_t base_k) {
            const float4* g4 = reinterpret_cast<const float4*>(&S.sGk[st][base_k]);
#pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
              const float4 g = g4[q];
              const float2 p0 = mul_f32x2(
                  make_float2(__uint_as_float(raw[q * 4u + 0u]), __uint_as_float(raw[q * 4u + 1u])),
                  make_float2(g.x, g.y));
              const float2 p1 = mul_f32x2(
                  make_float2(__uint_as_float(raw[q * 4u + 2u]), __uint_as_float(raw[q * 4u + 3u])),
                  make_float2(g.z, g.w));
              raw[q * 4u + 0u] = __float_as_uint(p0.x);
              raw[q * 4u + 1u] = __float_as_uint(p0.y);
              raw[q * 4u + 2u] = __float_as_uint(p1.x);
              raw[q * 4u + 3u] = __float_as_uint(p1.y);
            }
          };

          // Half 0: ld S[0..63] -> st S_bf16[0..31] + st S_dec[0..63]
          {
            uint32_t raw[64];
            tcgen05_ld_32x32b_x64(taddr + lane_hi, raw);
            tcgen05_wait_ld();
            if (__builtin_expect(store_prev_bnd_ckpt, 0)) {
              store_row_vec<StateElemT>(ckpt_row, reinterpret_cast<const float*>(raw), 0u);
              store_row_vec<StateElemT>(ckpt_row, reinterpret_cast<const float*>(raw + 32u), 1u);
            }
            uint32_t h32[32];
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
              h32[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
            }
            tcgen05_st_32x32b_x32(taddr + lane_hi + 128u, h32);
            if (!is_mid_ckpt) {
              decay_64_vec4(raw, 0u);
              tcgen05_st_32x32b_x64(taddr + lane_hi, raw);
            }
          }

          // Half 1: ld S[64..127] -> st S_bf16[32..63] -> unblock MMA3 -> decay S[64..127] behind MMA3
          {
            uint32_t raw[64];
            tcgen05_ld_32x32b_x64(taddr + lane_hi + 64u, raw);
            tcgen05_wait_ld();
            if (__builtin_expect(store_prev_bnd_ckpt, 0)) {
              store_row_vec<StateElemT>(ckpt_row, reinterpret_cast<const float*>(raw), 2u);
              store_row_vec<StateElemT>(ckpt_row, reinterpret_cast<const float*>(raw + 32u), 3u);
            }
            uint32_t h32[32];
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
              h32[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
            }
            tcgen05_st_32x32b_x32(taddr + lane_hi + 160u, h32);
            tcgen05_wait_st();
            tcgen05_fence_before_thread_sync();
            mbar_arrive(&S.mbar_sbf16_ready);

            if (!is_mid_ckpt) {
              decay_64_vec4(raw, 64u);
              tcgen05_st_32x32b_x64(taddr + lane_hi + 64u, raw);
              tcgen05_wait_st();
              tcgen05_fence_before_thread_sync();
            }
            mbar_arrive(&S.mbar_sdec_ready);
          }
        }

        if (__builtin_expect(is_mid_ckpt, 0)) {
          mbar_wait_parity(&S.mbar_mma3_done, p1);

          const uint32_t d = v;
          const int64_t tok0 = int64_t(sm.bos) + int64_t(lc) * int64_t(kBT);
          const float exp_a = expf(p.a_log[h]);
          const float neg_exp_a_log2e = -exp_a * kLog2E;
          const float lb_log2e = p.lower_bound_f * kLog2E;
          const float db = p.dt_bias[static_cast<size_t>(h) * kHeadDim + d];
          const uint32_t r_lim = static_cast<uint32_t>(cp.ckpt_rem);

          __nv_bfloat16* sKG_ckpt = &S.sW[0][0];
          const uint32_t atom = d >> 6;
          const uint32_t col = d & 63u;
          const uint32_t warp_in_wg = warp & 3u;

          float gamma_last = 0.0f;
          for (uint32_t j = 0u; j < r_lim; ++j) {
            float rg;
            if (p.fuse_fb != 0) {
              S.sFa_ckpt[d] = p.raw_g[(tok0 + int64_t(j)) * p.fa_row_stride + d];
              bar_sync(4u, 128u);
              const uint4* fa_v = reinterpret_cast<const uint4*>(&S.sFa_ckpt[0]);
              const uint4* w_v = reinterpret_cast<const uint4*>(
                  p.f_b_weight + (static_cast<size_t>(h) * kHeadDim + d) * kHeadDim);
              float acc = 0.0f;
#pragma unroll 1
              for (uint32_t k8 = 0u; k8 < 16u; ++k8) {
                const uint4 a4 = fa_v[k8];
                const uint4 b4 = w_v[k8];
                const float2 fa0 = __bfloat1622float2(u2b(a4.x)), fb0 = __bfloat1622float2(u2b(b4.x));
                const float2 fa1 = __bfloat1622float2(u2b(a4.y)), fb1 = __bfloat1622float2(u2b(b4.y));
                const float2 fa2 = __bfloat1622float2(u2b(a4.z)), fb2 = __bfloat1622float2(u2b(b4.z));
                const float2 fa3 = __bfloat1622float2(u2b(a4.w)), fb3 = __bfloat1622float2(u2b(b4.w));
                acc += fa0.x * fb0.x + fa0.y * fb0.y + fa1.x * fb1.x + fa1.y * fb1.y +
                       fa2.x * fb2.x + fa2.y * fb2.y + fa3.x * fb3.x + fa3.y * fb3.y;
              }
              bar_sync(4u, 128u);
              const uint32_t col_swz = (((col >> 3) ^ (j & 7u)) << 3) | (col & 7u);
              const __nv_bfloat16 rg_b16 = __float2bfloat16_rn(acc);
              sKG_ckpt[atom * 4096u + j * 64u + col_swz] = rg_b16;
              rg = __bfloat162float(rg_b16);
            } else {
              rg = __bfloat162float(p.raw_g[(static_cast<size_t>(tok0 + j) * p.H + h) * kHeadDim + d]);
            }
            gamma_last += eval_gate_log2(rg, db, neg_exp_a_log2e, lb_log2e, p.use_lower_bound);
          }
          S.sGk_ckpt[d] = fast_exp2f(gamma_last);

          float acc_g = 0.0f;

          for (uint32_t j = 0u; j < kBT; ++j) {
            const uint32_t col_swz = (((col >> 3) ^ (j & 7u)) << 3) | (col & 7u);
            __nv_bfloat16 out_val = __float2bfloat16(0.0f);
            if (j < r_lim) {
              const size_t toff = (static_cast<size_t>(tok0 + j) * p.H + h) * kHeadDim + d;
              const float kv = __bfloat162float(p.k_raw[toff]);
              float sq = kv * kv;
#pragma unroll
              for (uint32_t m = 16u; m > 0u; m >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
              }
              if (lane == 0u) S.sNormTmp[warp_in_wg] = sq;
              bar_sync(4u, 128u);
              const float tot_sq = S.sNormTmp[0] + S.sNormTmp[1] + S.sNormTmp[2] + S.sNormTmp[3];
              const float rk = __frcp_rn(__fsqrt_rn(tot_sq + kL2Eps));
              const float rg = (p.fuse_fb != 0)
                                   ? __bfloat162float(sKG_ckpt[atom * 4096u + j * 64u + col_swz])
                                   : __bfloat162float(p.raw_g[toff]);
              acc_g += eval_gate_log2(rg, db, neg_exp_a_log2e, lb_log2e, p.use_lower_bound);
              out_val = __float2bfloat16((kv * rk) * fast_exp2f(gamma_last - acc_g));
              bar_sync(4u, 128u);
            }
            sKG_ckpt[atom * 4096u + j * 64u + col_swz] = out_val;
          }
          fence_proxy_async_shared();
          mbar_arrive(&S.mbar_ckpt_kg_ready);

          mbar_wait_parity(&S.mbar_mma_ckpt_done, ckpt_par & 1u);
          tcgen05_fence_after_thread_sync();

          StateElemT* ckpt_row =
              p.ssm_state + int64_t(cp.ckpt_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128;
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t s0_raw[32], d_raw[32];
            tcgen05_ld_32x32b_x32(taddr + lane_hi + sub * 32u, s0_raw);
            tcgen05_ld_32x32b_x32(taddr + lane_hi + 192u + sub * 32u, d_raw);
            tcgen05_wait_ld();

#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
              const float s0 = __uint_as_float(s0_raw[j]);
              const float dv = __uint_as_float(d_raw[j]);
              d_raw[j] = __float_as_uint(s0 * S.sGk_ckpt[sub * 32u + j] + dv);
              s0_raw[j] = __float_as_uint(s0 * S.sGk[st][sub * 32u + j]);
            }
            store_row_vec<StateElemT>(ckpt_row, reinterpret_cast<const float*>(d_raw), sub);
            tcgen05_st_32x32b_x32(taddr + lane_hi + sub * 32u, s0_raw);
          }
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_ckpt_sdec_ready);
          ++ckpt_par;
        }

        ++g_chunk;
      }

      // Finalize segment: wait last chunk's MMA6 -> store final state / seg_B[0] / end-of-seg ckpt
      mbar_wait_parity(&S.mbar_mma6_done, (g_chunk - 1u) & 1u);
      tcgen05_fence_after_thread_sync();

      const bool is_last_seg = (kMode == 0) || (kMode == 1 && sm.num_segs == 1) ||
                               (kMode == 2 && fixed_seg_p == sm.num_segs - 1);
      const bool write_seg0_b = (kMode == 1 && sm.num_segs >= 3);
      const bool write_final = is_last_seg && (out_slot > 0);
      const bool write_end_ckpt = cp.has_bnd && (cp.ckpt_chunk == lc_end - 1);

      if (write_final || write_seg0_b || write_end_ckpt) {
        StateElemT* out_row =
            write_final ? (p.ssm_state + int64_t(out_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                        : nullptr;
        float* seg0_b_slot =
            write_seg0_b ? (p.seg_b + get_seg_slot(seq_id, 0u, h, p.slots_per_bh, p.H) * 16384u) : nullptr;
        StateElemT* ckpt_row =
            write_end_ckpt
                ? (p.ssm_state + int64_t(cp.ckpt_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                : nullptr;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
          uint32_t raw[32];
          tcgen05_ld_32x32b_x32(taddr + lane_hi + sub * 32u, raw);
          tcgen05_wait_ld();
          float sr[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) sr[j] = __uint_as_float(raw[j]);
          if (write_end_ckpt && (!write_final || cp.ckpt_slot != out_slot)) {
            store_row_vec<StateElemT>(ckpt_row, sr, sub);
          }
          if (write_final) {
            store_row_vec<StateElemT>(out_row, sr, sub);
          }
          if (write_seg0_b) {
            store_seg_b_sub32(seg0_b_slot, sr, v, sub);
          }
        }
      }
    }
  }
  // =========================================================================
  // ROLE 5: WG2 (Warps 8-11, 128 threads) — Readout WG
  // =========================================================================
  else if (wg == 2u) {
    const uint32_t row = wg_tid;
    const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;
    uint32_t g_chunk = 0u;

    auto drain_o_chunk = [&](uint32_t prev_g) {
      const uint32_t prev_p1 = prev_g & 1u;
      const uint32_t prev_buf = prev_g & 1u;
      const uint32_t prev_tcol = 352u + 64u * prev_buf;
      mbar_wait_parity(&S.mbar_mma5_done, prev_p1);
      tcgen05_fence_after_thread_sync();
      if (prev_g > 0u) {
        mbar_wait_parity(&S.mbar_o_store_done, (prev_g - 1u) & 1u);
      }
      uint32_t raw[64];
      tcgen05_ld_32x32b_x64(taddr + lane_hi + prev_tcol, raw);
      tcgen05_wait_ld();
      tcgen05_fence_before_thread_sync();
      mbar_arrive(&S.mbar_o_free[prev_buf]);
      const uint32_t odd = lane & 1u;
      const uint32_t col_pair = row & ~1u;
#pragma unroll
      for (uint32_t j = 0u; j < 64u; j += 2u) {
        const float a = __uint_as_float(odd ? raw[j] : raw[j + 1u]);
        const float peer = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
        const float own = __uint_as_float(odd ? raw[j + 1u] : raw[j]);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(odd ? peer : own, odd ? own : peer);
        *reinterpret_cast<__nv_bfloat162*>(&S.sO_out[j + odd][col_pair]) = p2;
      }
      mbar_arrive(&S.mbar_o_smem_ready);
    };

    for (uint32_t tile = tile_start; tile < tile_end; tile += tile_step) {
      const uint32_t seq_id = tile / p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      int32_t lc_start = 0, lc_end = 0;
      if (!get_tile_range(sm, lc_start, lc_end)) continue;

      for (int32_t lc = lc_start; lc < lc_end; ++lc) {
        const uint32_t p1 = g_chunk & 1u;

        mbar_wait_parity(&S.mbar_mma1_done, p1);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 192u, raw);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t c8 = 0u; c8 < 8u; ++c8) {
            const uint4 w4{
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 0u]), __uint_as_float(raw[c8 * 8u + 1u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 2u]), __uint_as_float(raw[c8 * 8u + 3u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 4u]), __uint_as_float(raw[c8 * 8u + 5u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 6u]), __uint_as_float(raw[c8 * 8u + 7u])) ^ 0x80008000u};
            const uint32_t phys_c8 = (c8 ^ (row & 7u)) << 3;
            *reinterpret_cast<uint4*>(&S.sW[row][phys_c8]) = w4;
          }
        }
        fence_proxy_async_shared();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_sw_ready);

        if (g_chunk > 0u) {
          drain_o_chunk(g_chunk - 1u);
        }

        mbar_wait_parity(&S.mbar_mma3_done, p1);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 256u, raw);
          tcgen05_wait_ld();
          uint32_t h32[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) {
            h32[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
          }
          tcgen05_st_32x32b_x32(taddr + lane_hi + 320u, h32);
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_nv_ready);

        ++g_chunk;
      }
    }

    if (g_chunk > 0u) {
      drain_o_chunk(g_chunk - 1u);
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(taddr, 512u);
  }
}

// Interior Segment Pass-1 Software-Pipelined Combined (A, B) Summary Worker (384 threads, 3-stage TMA, 512 TMEM cols):
//   Computes A_seg (BF16 [128,128]) & B_seg (FP32 [128,128]) for H_{c_end} = H_{c_start} @ A_seg + B_seg.
//   Dedicated A_bf16 & B_bf16 TMEM slots eliminate AB_bf16 serialization between A and B!
//   Lookahead MMA1(it+1) -> sW[(it+1)&1] overlaps MMA_B2(it); NV_B drain overlaps MMA_A2(it)!
//   TMEM columns (512 total):
//     [  0, 128): A        FP32 [K=128, K=128]
//     [128, 256): B        FP32 [V=128, K=128]
//     [256, 320): A_bf16   BF16 [128, 128] (dedicated A_bf16 operand — zero contention with B!)
//     [320, 384): B_bf16   BF16 [128, 128] (dedicated B_bf16 operand — zero contention with A!)
//     [384, 448): T0       FP32 [128, 64]  (W^T -> NV_A^T -> U^T/NV_B^T)
//     [448, 480): NV_A_b16 BF16 [128, 64]
//     [480, 512): NV_B_b16 BF16 [128, 64]
__device__ __forceinline__ void run_ab_segment_body(
    SegAbSmem& S,
    const CUtensorMap* tmap_ks,
    const CUtensorMap* tmap_kg,
    const CUtensorMap* tmap_ab,
    const CUtensorMap* tmap_v,
    const StateParams& p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t wg = tid >> 7;
  const uint32_t wg_tid = tid & 127u;

  if (warp == 0u && elect_one_lane()) {
    mbar_init(&S.mbar_tma_full[0], 1u);
    mbar_init(&S.mbar_tma_full[1], 1u);
    mbar_init(&S.mbar_tma_full[2], 1u);
    mbar_init(&S.mbar_tma_empty[0], 1u);
    mbar_init(&S.mbar_tma_empty[1], 1u);
    mbar_init(&S.mbar_tma_empty[2], 1u);
    mbar_init(&S.mbar_mma1_done, 1u);
    mbar_init(&S.mbar_sw_ready, 128u);
    mbar_init(&S.mbar_abf16_ready, 128u);
    mbar_init(&S.mbar_adec_ready, 128u);
    mbar_init(&S.mbar_mma_a1_done, 1u);
    mbar_init(&S.mbar_nva_ready, 128u);
    mbar_init(&S.mbar_mma_a2_done, 1u);
    mbar_init(&S.mbar_bbf16_ready, 128u);
    mbar_init(&S.mbar_bdec_ready, 128u);
    mbar_init(&S.mbar_mma_b1_done, 1u);
    mbar_init(&S.mbar_nvb_ready, 128u);
    mbar_init(&S.mbar_mma_b2_done, 1u);
    prefetch_tensormap(tmap_ks);
    prefetch_tensormap(tmap_kg);
    prefetch_tensormap(tmap_ab);
    prefetch_tensormap(tmap_v);
  }
  if (warp == 0u) {
    tcgen05_alloc(&S.s_taddr, 512u);
    tcgen05_relinquish();
  }
  fence_barrier_init();
  __syncthreads();

  const uint32_t taddr = S.s_taddr;
  pdl_wait_primary();

  const uint32_t bh = blockIdx.x / p.slots_per_bh;
  const int32_t seg_p = static_cast<int32_t>(blockIdx.x % p.slots_per_bh);
  const uint32_t seq_id = bh / p.H;
  const uint32_t h = bh % p.H;
  const SeqMeta sm = p.seq_meta[seq_id];

  if (sm.num_segs >= 3 && seg_p < sm.num_segs - 1) {
    int32_t lc_start = 0, lc_end = 0;
    get_seg_range(sm.num_chunks, sm.num_segs, seg_p, lc_start, lc_end);
    const uint32_t n_seg = static_cast<uint32_t>(lc_end - lc_start);

    if (warp == 0u) {
      if (elect_one_lane()) {
        constexpr uint32_t idesc_mn_k = make_mma_inst_desc_bf16(128u, 64u, Major::MN, Major::K);
        constexpr uint32_t idesc_k_mn_64 = make_mma_inst_desc_bf16(128u, 64u, Major::K, Major::MN);
        constexpr uint32_t idesc_k_mn_128 = make_mma_inst_desc_bf16(128u, 128u, Major::K, Major::MN);

        // Prologue: issue MMA1(0) into T0 [384, 448) once stage 0 TMA lands
        if (n_seg > 0u) {
          mbar_wait_parity(&S.mbar_tma_full[0], 0u);
          tcgen05_fence_after_thread_sync();
          const uint32_t ks0 = to_shared(&S.sKS[0][0][0][0]);
          const uint32_t ab0 = to_shared(&S.sAb[0][0][0]);
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t da = make_mma_smem_desc(ks0 + k16 * 2048u, 8192u, 1024u);
            const uint64_t db = make_mma_smem_desc(ab0 + k16 * 32u, 0u, 1024u);
            tcgen05_mma_f16_ss(taddr + 384u, da, db, idesc_mn_k, k16 ? 1u : 0u);
          }
          tcgen05_commit_arrive(&S.mbar_mma1_done);
        }

        for (uint32_t it = 0u; it < n_seg; ++it) {
          const uint32_t st = it % 3u;
          const uint32_t p1 = it & 1u;
          const uint32_t w_base = to_shared(&S.sW[p1][0][0]);
          const uint32_t v_base = to_shared(&S.sV[st][0][0][0]);
          const uint32_t ab_base = to_shared(&S.sAb[st][0][0]);
          const uint32_t kg_base = to_shared(&S.sKG[st][0][0][0]);

          // 1. MMA_A1(it): T0 [384, 448) = A_bf16 [256, 320) @ sW[p1]
          mbar_wait_parity(&S.mbar_abf16_ready, p1);
          mbar_wait_parity(&S.mbar_sw_ready, p1);
          tcgen05_fence_after_thread_sync();
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(w_base + k16 * 2048u, 16384u, 1024u);
            tcgen05_mma_f16_ts(taddr + 384u, taddr + 256u + k16 * 8u, db, idesc_k_mn_64, k16 ? 1u : 0u);
          }
          tcgen05_commit_arrive(&S.mbar_mma_a1_done);

          // Wait WG2 to drain T0 -> NV_A_b16 [448, 480) (frees T0 for U^T -> NV_B^T!)
          mbar_wait_parity(&S.mbar_nva_ready, p1);
          tcgen05_fence_after_thread_sync();

          // 2. MMA2(it): T0 [384, 448) = V^T @ Ab^T (U^T)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t da = make_mma_smem_desc(v_base + k16 * 2048u, 8192u, 1024u);
            const uint64_t db = make_mma_smem_desc(ab_base + k16 * 32u, 0u, 1024u);
            tcgen05_mma_f16_ss(taddr + 384u, da, db, idesc_mn_k, k16 ? 1u : 0u);
          }

          // 3. MMA_B1(it): T0 [384, 448) += B_bf16 [320, 384) @ sW[p1] (dedicated B_bf16 already ready!)
          mbar_wait_parity(&S.mbar_bbf16_ready, p1);
          tcgen05_fence_after_thread_sync();
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(w_base + k16 * 2048u, 16384u, 1024u);
            tcgen05_mma_f16_ts(taddr + 384u, taddr + 320u + k16 * 8u, db, idesc_k_mn_64, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma_b1_done);

          // 4. MMA_A2(it): A [0, 128) += NV_A_b16 [448, 480) @ KG^T (overlaps 100% with WG2 NV_B drain!)
          mbar_wait_parity(&S.mbar_adec_ready, p1);
          tcgen05_fence_after_thread_sync();
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t db = make_mma_smem_desc(kg_base + k16 * 2048u, 8192u, 1024u);
            tcgen05_mma_f16_ts(taddr, taddr + 448u + k16 * 8u, db, idesc_k_mn_128, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma_a2_done);

          // Wait WG2 to drain T0 -> NV_B_b16 [480, 512) (frees T0 for lookahead MMA1(it+1)!)
          mbar_wait_parity(&S.mbar_nvb_ready, p1);
          tcgen05_fence_after_thread_sync();

          // 5. Lookahead MMA1(it+1): T0 [384, 448) = KS[next]^T @ Ab[next]^T
          if (it + 1u < n_seg) {
            const uint32_t st_next = (it + 1u) % 3u;
            const uint32_t tma_par_next = ((it + 1u) / 3u) & 1u;
            mbar_wait_parity(&S.mbar_tma_full[st_next], tma_par_next);
            tcgen05_fence_after_thread_sync();
            const uint32_t ks_next = to_shared(&S.sKS[st_next][0][0][0]);
            const uint32_t ab_next = to_shared(&S.sAb[st_next][0][0]);
#pragma unroll
            for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
              const uint64_t da = make_mma_smem_desc(ks_next + k16 * 2048u, 8192u, 1024u);
              const uint64_t db = make_mma_smem_desc(ab_next + k16 * 32u, 0u, 1024u);
              tcgen05_mma_f16_ss(taddr + 384u, da, db, idesc_mn_k, k16 ? 1u : 0u);
            }
            tcgen05_commit_arrive(&S.mbar_mma1_done);
          }

          // 6. MMA_B2(it): B [128, 256) += NV_B_b16 [480, 512) @ KG^T (overlaps WG2 sW[next] drain + WG1 A(it+1)!)
          mbar_wait_parity(&S.mbar_bdec_ready, p1);
          tcgen05_fence_after_thread_sync();
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t db = make_mma_smem_desc(kg_base + k16 * 2048u, 8192u, 1024u);
            tcgen05_mma_f16_ts(taddr + 128u, taddr + 480u + k16 * 8u, db, idesc_k_mn_128, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma_b2_done);
          tcgen05_commit_arrive(&S.mbar_tma_empty[st]);
        }
        pdl_trigger_secondary();
      }
    } else if (warp == 1u) {
      if (elect_one_lane()) {
        constexpr uint32_t kStageTxBytes = 7u * 8192u + 512u;  // 56 KiB + 512 B (sGk)
        for (uint32_t it = 0u; it < n_seg; ++it) {
          const uint32_t st = it % 3u;
          if (it >= 3u) {
            mbar_wait_parity(&S.mbar_tma_empty[st], ((it - 3u) / 3u) & 1u);
          }
          const int32_t lc = lc_start + static_cast<int32_t>(it);
          const int32_t gc = sm.chunk_base + lc;
          const int32_t row_y = (gc * int32_t(p.H) + int32_t(h)) * int32_t(kBT);
          const int32_t tok_start = sm.bos + lc * int32_t(kBT);
          const float* gk_ptr = p.gk_last_exp + (static_cast<size_t>(gc) * p.H + h) * kHeadDim;

          mbar_arrive_expect_tx(&S.mbar_tma_full[st], kStageTxBytes);
          tma_load_2d(to_shared(&S.sKS[st][0][0][0]), tmap_ks, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKS[st][1][0][0]), tmap_ks, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][0][0][0]), tmap_kg, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][1][0][0]), tmap_kg, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sAb[st][0][0]), tmap_ab, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][0][0][0]), tmap_v, 0, int32_t(h), tok_start, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][1][0][0]), tmap_v, 64, int32_t(h), tok_start, &S.mbar_tma_full[st]);
          tma_load_1d(to_shared(&S.sGk[st][0]), gk_ptr, 512u, &S.mbar_tma_full[st]);
        }
      }
    } else if (wg == 1u) {
      const uint32_t v = wg_tid;
      const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;

      auto decay_64 = [&](uint32_t* raw, uint32_t st, uint32_t base_k) {
        const float4* g4 = reinterpret_cast<const float4*>(&S.sGk[st][base_k]);
#pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
          const float4 g = g4[q];
          const float2 p0 = mul_f32x2(
              make_float2(__uint_as_float(raw[q * 4u + 0u]), __uint_as_float(raw[q * 4u + 1u])),
              make_float2(g.x, g.y));
          const float2 p1 = mul_f32x2(
              make_float2(__uint_as_float(raw[q * 4u + 2u]), __uint_as_float(raw[q * 4u + 3u])),
              make_float2(g.z, g.w));
          raw[q * 4u + 0u] = __float_as_uint(p0.x);
          raw[q * 4u + 1u] = __float_as_uint(p0.y);
          raw[q * 4u + 2u] = __float_as_uint(p1.x);
          raw[q * 4u + 3u] = __float_as_uint(p1.y);
        }
      };

      auto pack_and_decay_state = [&](
          uint32_t state_tcol, uint32_t bf16_tcol, uint32_t st, uint64_t* mbar_bf16, uint64_t* mbar_dec) {
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + state_tcol, raw);
          tcgen05_wait_ld();
          uint32_t h16[16];
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            h16[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
          }
          tcgen05_st_32x32b_x16(taddr + lane_hi + bf16_tcol, h16);
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            h16[j] = pack_bf16x2_rn(__uint_as_float(raw[32u + 2u * j]), __uint_as_float(raw[32u + 2u * j + 1u]));
          }
          tcgen05_st_32x32b_x16(taddr + lane_hi + bf16_tcol + 16u, h16);
          decay_64(raw, st, 0u);
          tcgen05_st_32x32b_x64(taddr + lane_hi + state_tcol, raw);
        }
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + state_tcol + 64u, raw);
          tcgen05_wait_ld();
          uint32_t h16[16];
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            h16[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
          }
          tcgen05_st_32x32b_x16(taddr + lane_hi + bf16_tcol + 32u, h16);
#pragma unroll
          for (uint32_t j = 0u; j < 16u; ++j) {
            h16[j] = pack_bf16x2_rn(__uint_as_float(raw[32u + 2u * j]), __uint_as_float(raw[32u + 2u * j + 1u]));
          }
          tcgen05_st_32x32b_x16(taddr + lane_hi + bf16_tcol + 48u, h16);
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(mbar_bf16);

          decay_64(raw, st, 64u);
          tcgen05_st_32x32b_x64(taddr + lane_hi + state_tcol + 64u, raw);
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(mbar_dec);
        }
      };

      for (uint32_t it = 0u; it < n_seg; ++it) {
        const uint32_t st = it % 3u;
        const uint32_t tma_par = (it / 3u) & 1u;

        if (it == 0u) {
          mbar_wait_parity(&S.mbar_tma_full[0], 0u);
          // Initialize A_0 = I_128 -> dedicated A_bf16 [256,320) & A_dec [0,128)
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t h16[16];
            uint32_t a_out[32];
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
              const uint32_t k0 = sub * 32u + 2u * j;
              const uint32_t k1 = k0 + 1u;
              const float v0 = (k0 == v) ? 1.0f : 0.0f;
              const float v1 = (k1 == v) ? 1.0f : 0.0f;
              h16[j] = pack_bf16x2_rn(v0, v1);
              a_out[2u * j] = __float_as_uint(v0 * S.sGk[0][k0]);
              a_out[2u * j + 1u] = __float_as_uint(v1 * S.sGk[0][k1]);
            }
            tcgen05_st_32x32b_x16(taddr + lane_hi + 256u + sub * 16u, h16);
            tcgen05_st_32x32b_x32(taddr + lane_hi + sub * 32u, a_out);
          }
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_abf16_ready);
          mbar_arrive(&S.mbar_adec_ready);

          // Immediately initialize B_0 = 0 -> dedicated B_bf16 [320,384) & B_dec [128,256) (ZERO stall!)
          uint32_t z32[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) z32[j] = 0u;
          tcgen05_st_32x32b_x32(taddr + lane_hi + 320u, z32);
          tcgen05_st_32x32b_x32(taddr + lane_hi + 352u, z32);
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_bbf16_ready);

          tcgen05_st_32x32b_x32(taddr + lane_hi + 128u, z32);
          tcgen05_st_32x32b_x32(taddr + lane_hi + 160u, z32);
          tcgen05_st_32x32b_x32(taddr + lane_hi + 192u, z32);
          tcgen05_st_32x32b_x32(taddr + lane_hi + 224u, z32);
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_bdec_ready);
        } else {
          // A update: dedicated A_bf16 [256,320) -> starts immediately after prev MMA_A2!
          mbar_wait_parity(&S.mbar_mma_a2_done, (it - 1u) & 1u);
          mbar_wait_parity(&S.mbar_tma_full[st], tma_par);
          tcgen05_fence_after_thread_sync();
          pack_and_decay_state(0u, 256u, st, &S.mbar_abf16_ready, &S.mbar_adec_ready);

          // B update: dedicated B_bf16 [320,384) -> ZERO wait for cur MMA_A1!
          mbar_wait_parity(&S.mbar_mma_b2_done, (it - 1u) & 1u);
          tcgen05_fence_after_thread_sync();
          pack_and_decay_state(128u, 320u, st, &S.mbar_bbf16_ready, &S.mbar_bdec_ready);
        }
      }

      // Epilogue: coalesced store of A_seg^T (BF16 [K_out, K_in]) and B_seg (FP32 [K/4, V, 4])
      const size_t slot = get_seg_slot(seq_id, static_cast<uint32_t>(seg_p), h, p.slots_per_bh, p.H);
      __nv_bfloat16* seg_a_slot = p.seg_a + slot * 16384u;
      float* seg_b_slot = p.seg_b + slot * 16384u;

      mbar_wait_parity(&S.mbar_mma_a2_done, (n_seg - 1u) & 1u);
      tcgen05_fence_after_thread_sync();
#pragma unroll 1
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        uint32_t raw[32];
        tcgen05_ld_32x32b_x32(taddr + lane_hi + sub * 32u, raw);
        tcgen05_wait_ld();
        store_seg_a_transposed_sub32(seg_a_slot, raw, v, sub);
      }

      mbar_wait_parity(&S.mbar_mma_b2_done, (n_seg - 1u) & 1u);
      tcgen05_fence_after_thread_sync();
#pragma unroll 1
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        uint32_t raw[32];
        tcgen05_ld_32x32b_x32(taddr + lane_hi + 128u + sub * 32u, raw);
        tcgen05_wait_ld();
        store_seg_b_sub32(seg_b_slot, reinterpret_cast<const float*>(raw), v, sub);
      }
    } else if (wg == 2u) {
      const uint32_t row = wg_tid;
      const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;

      auto drain_w_to_sw = [&](uint32_t w_par) {
        mbar_wait_parity(&S.mbar_mma1_done, w_par);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 384u, raw);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t c8 = 0u; c8 < 8u; ++c8) {
            const uint4 w4{
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 0u]), __uint_as_float(raw[c8 * 8u + 1u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 2u]), __uint_as_float(raw[c8 * 8u + 3u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 4u]), __uint_as_float(raw[c8 * 8u + 5u])) ^ 0x80008000u,
                pack_bf16x2_rn(__uint_as_float(raw[c8 * 8u + 6u]), __uint_as_float(raw[c8 * 8u + 7u])) ^ 0x80008000u};
            const uint32_t phys_c8 = (c8 ^ (row & 7u)) << 3;
            *reinterpret_cast<uint4*>(&S.sW[w_par][row][phys_c8]) = w4;
          }
        }
        fence_proxy_async_shared();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_sw_ready);
      };

      // Prologue: drain W(0) -> sW[0]
      if (n_seg > 0u) {
        drain_w_to_sw(0u);
      }

      for (uint32_t it = 0u; it < n_seg; ++it) {
        const uint32_t p1 = it & 1u;

        // 1. Drain NV_A^T [384, 448) -> TMEM NV_A_b16 [448, 480)
        mbar_wait_parity(&S.mbar_mma_a1_done, p1);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 384u, raw);
          tcgen05_wait_ld();
          uint32_t h32[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) {
            h32[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
          }
          tcgen05_st_32x32b_x32(taddr + lane_hi + 448u, h32);
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_nva_ready);

        // 2. Drain NV_B^T [384, 448) -> TMEM NV_B_b16 [480, 512) (overlaps MMA_A2!)
        mbar_wait_parity(&S.mbar_mma_b1_done, p1);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 384u, raw);
          tcgen05_wait_ld();
          uint32_t h32[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) {
            h32[j] = pack_bf16x2_rn(__uint_as_float(raw[2u * j]), __uint_as_float(raw[2u * j + 1u]));
          }
          tcgen05_st_32x32b_x32(taddr + lane_hi + 480u, h32);
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_nvb_ready);

        // 3. Drain lookahead W(it+1) -> sW[(it+1)&1] (overlaps MMA_B2(it) + WG1 A(it+1)!)
        if (it + 1u < n_seg) {
          drain_w_to_sw((it + 1u) & 1u);
        }
      }
    }
  } else {
    if (warp == 0u && elect_one_lane()) {
      pdl_trigger_secondary();
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(taddr, 512u);
  }
}
#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <bool kBf16, int kMode>
__global__ void __launch_bounds__(384, 1) kda_state_tcgen05_kernel(
    const __grid_constant__ CUtensorMap tmap_ks,
    const __grid_constant__ CUtensorMap tmap_qs,
    const __grid_constant__ CUtensorMap tmap_kg,
    const __grid_constant__ CUtensorMap tmap_aqk,
    const __grid_constant__ CUtensorMap tmap_ab,
    const __grid_constant__ CUtensorMap tmap_v,
    StateParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  run_state_segment_body<kBf16, kMode>(
      *reinterpret_cast<StateSmem*>(smem_raw), &tmap_ks, &tmap_qs, &tmap_kg, &tmap_aqk, &tmap_ab, &tmap_v, p);
#endif
}

template <bool kBf16>
__global__ void __launch_bounds__(384, 1) kda_seg_pass1_kernel(
    const __grid_constant__ CUtensorMap tmap_ks,
    const __grid_constant__ CUtensorMap tmap_qs,
    const __grid_constant__ CUtensorMap tmap_kg,
    const __grid_constant__ CUtensorMap tmap_aqk,
    const __grid_constant__ CUtensorMap tmap_ab,
    const __grid_constant__ CUtensorMap tmap_v,
    StateParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t seg_p = blockIdx.x % p.slots_per_bh;
  if (seg_p == 0u) {
    run_state_segment_body<kBf16, 1>(
        *reinterpret_cast<StateSmem*>(smem_raw), &tmap_ks, &tmap_qs, &tmap_kg, &tmap_aqk, &tmap_ab, &tmap_v, p);
  } else {
    run_ab_segment_body(*reinterpret_cast<SegAbSmem*>(smem_raw), &tmap_ks, &tmap_kg, &tmap_ab, &tmap_v, p);
  }
#endif
}

// Kernel 3b: Split-V=8 Inter-Segment Prefix Scan (8*N*H CTAs, 128 threads, 96 KiB SMEM -> 2 CTAs/SM, 32 TMEM cols)
//   Transposed orientation H_{p+1}^T = A_p^T @ H_p^T + B_p^T splits V=128 into 8 parallel CTAs of N=16 each!
//   - 8x SM parallelism (96 CTAs for H=12), half per-CTA B_p TMA, half TMEM ld, half FADD2, half global store!
__global__ void __launch_bounds__(128, 2) kda_seg_scan_kernel(
    const __grid_constant__ CUtensorMap tmap_seg_a,
    const SeqMeta* __restrict__ seq_meta,
    float* __restrict__ seg_b,
    uint32_t H,
    uint32_t slots_per_bh) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  ScanSmem& S = *reinterpret_cast<ScanSmem*>(smem_raw);

  const uint32_t tid = threadIdx.x;  // 0..127 (= k_out)
  const uint32_t warp = tid >> 5;    // 0..3
  const uint32_t lane_hi = uint32_t(warp * 32u) << 16;

  if (warp == 0u && elect_one_lane()) {
    mbar_init(&S.mbar_tma[0], 1u);
    mbar_init(&S.mbar_tma[1], 1u);
    mbar_init(&S.mbar_mma, 1u);
    prefetch_tensormap(&tmap_seg_a);
  }
  if (warp == 0u) {
    tcgen05_alloc(&S.s_taddr, 32u);
    tcgen05_relinquish();
  }
  fence_barrier_init();
  __syncthreads();

  const uint32_t taddr = S.s_taddr;
  pdl_wait_primary();

  const uint32_t v_blk = blockIdx.x & 7u;
  const uint32_t bh = blockIdx.x >> 3;
  const uint32_t seq_id = bh / H;
  const uint32_t h = bh % H;
  const int32_t num_segs = seq_meta[seq_id].num_segs;

  if (num_segs >= 3) {
    auto issue_tma_ab = [&](int32_t seg_p, uint32_t st) {
      if (warp == 0u && elect_one_lane()) {
        const size_t sp = get_seg_slot(seq_id, static_cast<uint32_t>(seg_p), h, slots_per_bh, H);
        const int32_t row_y = static_cast<int32_t>(sp * 128u);
        const float4* bp_slice = reinterpret_cast<const float4*>(seg_b + sp * 16384u) + static_cast<size_t>(v_blk) * 512u;
        mbar_arrive_expect_tx(&S.mbar_tma[st], 32768u + 8192u);
        tma_load_2d(to_shared(&S.sA[st][0][0][0]), &tmap_seg_a, 0, row_y, &S.mbar_tma[st]);
        tma_load_2d(to_shared(&S.sA[st][1][0][0]), &tmap_seg_a, 64, row_y, &S.mbar_tma[st]);
        tma_load_1d(to_shared(&S.sB[st][0][0]), bp_slice, 8192u, &S.mbar_tma[st]);
      }
    };

    // Prefetch (A_1^T, B_1^T slice) into stage 0 while loading H_1^T 16-V slice directly into SWZ128 S.sH!
    issue_tma_ab(1, 0u);

    {
      const float4* h1_base =
          reinterpret_cast<const float4*>(seg_b + get_seg_slot(seq_id, 0u, h, slots_per_bh, H) * 16384u) +
          static_cast<size_t>(v_blk) * 512u + tid;
#pragma unroll
      for (uint32_t c8 = 0u; c8 < 2u; ++c8) {
        const float4 a = h1_base[(c8 * 2u) * 128u];
        const float4 b = h1_base[(c8 * 2u + 1u) * 128u];
        const uint4 v4{
            pack_bf16x2_rn(a.x, a.y),
            pack_bf16x2_rn(a.z, a.w),
            pack_bf16x2_rn(b.x, b.y),
            pack_bf16x2_rn(b.z, b.w)};
        const uint32_t phys_c8 = (c8 ^ (tid & 7u)) << 3;
        *reinterpret_cast<uint4*>(&S.sH[tid][phys_c8]) = v4;
      }
    }
    fence_proxy_async_shared();
    __syncthreads();

    constexpr uint32_t idesc_k_mn_16 = make_mma_inst_desc_bf16(128u, 16u, Major::K, Major::MN);
    const uint32_t sh_base = to_shared(&S.sH[0][0]);
    uint32_t buf16[16];
    float4* prev_dst = nullptr;
    bool have_prev = false;

    for (int32_t p = 1; p < num_segs - 1; ++p) {
      const uint32_t step = static_cast<uint32_t>(p - 1);
      const uint32_t st = step & 1u;
      const uint32_t tma_par = (step >> 1) & 1u;
      const bool has_next = (p + 1 < num_segs - 1);

      // Fire zero-initialized A_p^T @ H_p^T (M=128, N=16) and immediately prefetch (A_{p+1}^T, B_{p+1}^T slice)!
      if (warp == 0u && elect_one_lane()) {
        mbar_wait_parity(&S.mbar_tma[st], tma_par);
        tcgen05_fence_after_thread_sync();
        const uint32_t sa_base = to_shared(&S.sA[st][0][0][0]);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
          const uint64_t da = make_mma_smem_desc(sa_base + (k16 >> 2) * 16384u + (k16 & 3u) * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(sh_base + k16 * 2048u, 16384u, 1024u);
          tcgen05_mma_f16_ss(taddr, da, db, idesc_k_mn_16, k16 ? 1u : 0u);
        }
        tcgen05_commit_arrive(&S.mbar_mma);
      }
      if (has_next) {
        issue_tma_ab(p + 1, st ^ 1u);
      }

      // Overlap previous step's entire 8 KiB global store behind active tcgen05.mma & TMA!
      if (have_prev) {
#pragma unroll
        for (uint32_t v4 = 0u; v4 < 4u; ++v4) {
          prev_dst[v4 * 128u] = float4{
              __uint_as_float(buf16[v4 * 4u + 0u]),
              __uint_as_float(buf16[v4 * 4u + 1u]),
              __uint_as_float(buf16[v4 * 4u + 2u]),
              __uint_as_float(buf16[v4 * 4u + 3u])};
        }
      }

      mbar_wait_parity(&S.mbar_tma[st], tma_par);
      mbar_wait_parity(&S.mbar_mma, step & 1u);
      tcgen05_fence_after_thread_sync();

      tcgen05_ld_32x32b_x16(taddr + lane_hi, buf16);
      tcgen05_wait_ld();

#pragma unroll
      for (uint32_t v4 = 0u; v4 < 4u; ++v4) {
        const float4 b4 = S.sB[st][v4][tid];
        const float2 s0 = add_f32x2(
            make_float2(__uint_as_float(buf16[v4 * 4u + 0u]), __uint_as_float(buf16[v4 * 4u + 1u])),
            make_float2(b4.x, b4.y));
        const float2 s1 = add_f32x2(
            make_float2(__uint_as_float(buf16[v4 * 4u + 2u]), __uint_as_float(buf16[v4 * 4u + 3u])),
            make_float2(b4.z, b4.w));
        buf16[v4 * 4u + 0u] = __float_as_uint(s0.x);
        buf16[v4 * 4u + 1u] = __float_as_uint(s0.y);
        buf16[v4 * 4u + 2u] = __float_as_uint(s1.x);
        buf16[v4 * 4u + 3u] = __float_as_uint(s1.y);
      }

      float4* cur_dst =
          reinterpret_cast<float4*>(seg_b + get_seg_slot(seq_id, static_cast<uint32_t>(p), h, slots_per_bh, H) * 16384u) +
          static_cast<size_t>(v_blk) * 512u + tid;

      if (has_next) {
#pragma unroll
        for (uint32_t c8 = 0u; c8 < 2u; ++c8) {
          const uint4 v4{
              pack_bf16x2_rn(__uint_as_float(buf16[c8 * 8u + 0u]), __uint_as_float(buf16[c8 * 8u + 1u])),
              pack_bf16x2_rn(__uint_as_float(buf16[c8 * 8u + 2u]), __uint_as_float(buf16[c8 * 8u + 3u])),
              pack_bf16x2_rn(__uint_as_float(buf16[c8 * 8u + 4u]), __uint_as_float(buf16[c8 * 8u + 5u])),
              pack_bf16x2_rn(__uint_as_float(buf16[c8 * 8u + 6u]), __uint_as_float(buf16[c8 * 8u + 7u]))};
          const uint32_t phys_c8 = (c8 ^ (tid & 7u)) << 3;
          *reinterpret_cast<uint4*>(&S.sH[tid][phys_c8]) = v4;
        }
        fence_proxy_async_shared();
        prev_dst = cur_dst;
        have_prev = true;
        __syncthreads();
      } else {
        if (tid == 0u) {
          pdl_trigger_secondary();
        }
#pragma unroll
        for (uint32_t v4 = 0u; v4 < 4u; ++v4) {
          cur_dst[v4 * 128u] = float4{
              __uint_as_float(buf16[v4 * 4u + 0u]),
              __uint_as_float(buf16[v4 * 4u + 1u]),
              __uint_as_float(buf16[v4 * 4u + 2u]),
              __uint_as_float(buf16[v4 * 4u + 3u])};
        }
        have_prev = false;
      }
    }
  } else {
    if (tid == 0u) {
      pdl_trigger_secondary();
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(taddr, 32u);
  }
#endif
}

// ---------------------------------------------------------------------------
// Host Utilities & TMA Descriptor Construction
// ---------------------------------------------------------------------------

inline uint32_t get_sm_count_cached(int dev_id) {
  static std::atomic<uint32_t> cached[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    uint32_t v = cached[dev_id].load(std::memory_order_relaxed);
    if (v != 0u) return v;
    int sms = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_id));
    v = static_cast<uint32_t>(sms);
    cached[dev_id].store(v, std::memory_order_relaxed);
    return v;
  }
  int sms = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sms);
}

inline void ensure_smem_configured(int dev_id) {
  static std::atomic<bool> configured[kMaxCachedDevices]{};
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    if (configured[dev_id].load(std::memory_order_acquire)) return;
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_intra_inv_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_intra_inv_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_intra_inv_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_intra_inv_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_state_tcgen05_kernel<kStateBf16, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(StateSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_state_tcgen05_kernel<kStateBf16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(StateSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_seg_pass1_kernel<kStateBf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Pass1Smem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_seg_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(ScanSmem))));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    configured[dev_id].store(true, std::memory_order_release);
  }
}

inline CUtensorMap make_tma_2d_strided_bf16_sw128(
    void* ptr,
    uint64_t cols,
    uint64_t rows,
    uint64_t row_stride_elems,
    uint32_t box_cols,
    uint32_t box_rows,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap tmap{};
  cuuint64_t gdim[2] = {cols, rows};
  cuuint64_t gstr[1] = {row_stride_elems * sizeof(__nv_bfloat16)};
  cuuint32_t bdim[2] = {box_cols, box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2u,
      ptr,
      gdim,
      gstr,
      bdim,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      l2_promo,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled 2D strided failed: " << int(res);
  return tmap;
}

inline CUtensorMap make_tma_2d_bf16_sw128(
    void* ptr,
    uint64_t cols,
    uint64_t rows,
    uint32_t box_cols,
    uint32_t box_rows,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  return make_tma_2d_strided_bf16_sw128(ptr, cols, rows, cols, box_cols, box_rows, l2_promo);
}

inline CUtensorMap make_tma_3d_v_bf16_sw128(void* ptr, uint64_t T, uint64_t H) {
  CUtensorMap tmap{};
  cuuint64_t gdim[3] = {uint64_t(kHeadDim), H, T};
  cuuint64_t gstr[2] = {uint64_t(kHeadDim) * sizeof(__nv_bfloat16), H * uint64_t(kHeadDim) * sizeof(__nv_bfloat16)};
  cuuint32_t bdim[3] = {64u, 1u, kBT};
  cuuint32_t estr[3] = {1u, 1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3u,
      ptr,
      gdim,
      gstr,
      bdim,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled 3D V failed: " << int(res);
  return tmap;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}
inline bool is_f32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}
inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}
inline bool is_u8_or_bool(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return (dt.code == kDLUInt || dt.code == kDLBool) && dt.bits == 8 && dt.lanes == 1;
}
inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

void RunKdaChunkPrefill(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView raw_g_or_fa,
    tvm::ffi::TensorView f_b_weight,
    tvm::ffi::TensorView raw_beta,
    tvm::ffi::TensorView a_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView ssm_state,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView in_state_indices,
    tvm::ffi::TensorView out_state_indices,
    tvm::ffi::TensorView has_initial_state,
    tvm::ffi::TensorView checkpoint_offsets,
    tvm::ffi::TensorView checkpoint_state_indices,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView workspace_u8,
    double scale,
    double lower_bound,
    int32_t use_lower_bound,
    int32_t fuse_fb,
    int32_t use_has_init,
    int32_t has_checkpoints) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k.ndim(), 3);
  TVM_FFI_ICHECK_EQ(v.ndim(), 3);
  TVM_FFI_ICHECK_EQ(raw_beta.ndim(), 2);
  TVM_FFI_ICHECK_EQ(a_log.ndim(), 1);
  TVM_FFI_ICHECK(dt_bias.ndim() == 2 || dt_bias.ndim() == 1);
  TVM_FFI_ICHECK_EQ(ssm_state.ndim(), 4);
  TVM_FFI_ICHECK_EQ(cu_seqlens.ndim(), 1);
  TVM_FFI_ICHECK_EQ(in_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(workspace_u8.ndim(), 1);

  TVM_FFI_ICHECK(is_bf16(q) && is_bf16(k) && is_bf16(v) && is_bf16(raw_g_or_fa) && is_bf16(raw_beta) && is_bf16(out));
  TVM_FFI_ICHECK(is_f32(a_log) && is_f32(dt_bias));
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK(is_bf16(ssm_state));
  } else {
    TVM_FFI_ICHECK(is_f32(ssm_state));
  }
  TVM_FFI_ICHECK(is_i32(cu_seqlens) && is_i32(in_state_indices) && is_i32(out_state_indices));
  TVM_FFI_ICHECK(is_u8(workspace_u8));

  TVM_FFI_ICHECK(q.IsContiguous() && k.IsContiguous() && v.IsContiguous() && out.IsContiguous());
  TVM_FFI_ICHECK(a_log.IsContiguous() && dt_bias.IsContiguous());
  TVM_FFI_ICHECK(cu_seqlens.IsContiguous() && in_state_indices.IsContiguous() && out_state_indices.IsContiguous());
  TVM_FFI_ICHECK(workspace_u8.IsContiguous());

  const int64_t T64 = q.size(0);
  const int64_t H64 = q.size(1);
  const int64_t N64 = cu_seqlens.size(0) - 1;

  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_GE(H64, 1);
  TVM_FFI_ICHECK_GE(N64, 1);
  TVM_FFI_ICHECK_EQ(q.size(2), int64_t(kHeadDim));
  TVM_FFI_ICHECK(k.size(0) == T64 && k.size(1) == H64 && k.size(2) == int64_t(kHeadDim));
  TVM_FFI_ICHECK(v.size(0) == T64 && v.size(1) == H64 && v.size(2) == int64_t(kHeadDim));
  TVM_FFI_ICHECK(raw_beta.size(0) == T64 && raw_beta.size(1) == H64);
  TVM_FFI_ICHECK(out.size(0) == T64 && out.size(1) == H64 && out.size(2) == int64_t(kHeadDim));
  TVM_FFI_ICHECK_EQ(a_log.size(0), H64);

  int64_t fa_stride_t = 0;
  if (fuse_fb != 0) {
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 2);
    TVM_FFI_ICHECK(raw_g_or_fa.size(0) == T64 && raw_g_or_fa.size(1) == int64_t(kHeadDim));
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.stride(1), 1);
    fa_stride_t = raw_g_or_fa.stride(0);
    TVM_FFI_ICHECK(is_bf16(f_b_weight) && f_b_weight.ndim() == 2 && f_b_weight.IsContiguous());
    TVM_FFI_ICHECK(f_b_weight.size(0) == H64 * int64_t(kHeadDim) && f_b_weight.size(1) == int64_t(kHeadDim));
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(f_b_weight.data_ptr()) & 15u, 0u);
  } else {
    TVM_FFI_ICHECK_EQ(raw_g_or_fa.ndim(), 3);
    TVM_FFI_ICHECK(raw_g_or_fa.IsContiguous());
    TVM_FFI_ICHECK(raw_g_or_fa.size(0) == T64 && raw_g_or_fa.size(1) == H64 &&
                   raw_g_or_fa.size(2) == int64_t(kHeadDim));
  }

  if (dt_bias.ndim() == 2) {
    TVM_FFI_ICHECK(dt_bias.size(0) == H64 && dt_bias.size(1) == int64_t(kHeadDim));
  } else {
    TVM_FFI_ICHECK_EQ(dt_bias.size(0), H64 * int64_t(kHeadDim));
  }
  TVM_FFI_ICHECK_GE(ssm_state.size(0), 1);
  TVM_FFI_ICHECK(ssm_state.size(1) == H64 && ssm_state.size(2) == int64_t(kHeadDim) &&
                 ssm_state.size(3) == int64_t(kHeadDim));
  TVM_FFI_ICHECK(ssm_state.stride(3) == 1 && ssm_state.stride(2) == int64_t(kHeadDim) &&
                 (H64 == 1 || ssm_state.stride(1) == int64_t(kHeadDim) * int64_t(kHeadDim)));
  TVM_FFI_ICHECK_EQ(ssm_state.stride(0) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(dt_bias.data_ptr()) & 15u, 0u);
  if (T64 > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, 0u);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u, 0u);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u, 0u);
    if (fuse_fb == 0) {
      TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(raw_g_or_fa.data_ptr()) & 15u, 0u);
    }
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u, 0u);
  }
  TVM_FFI_ICHECK_EQ(in_state_indices.size(0), N64);
  TVM_FFI_ICHECK_EQ(out_state_indices.size(0), N64);

  const uint8_t* has_init_ptr = nullptr;
  if (use_has_init != 0) {
    TVM_FFI_ICHECK_EQ(has_initial_state.ndim(), 1);
    TVM_FFI_ICHECK(is_u8_or_bool(has_initial_state) && has_initial_state.IsContiguous());
    TVM_FFI_ICHECK_EQ(has_initial_state.size(0), N64);
    has_init_ptr = static_cast<const uint8_t*>(has_initial_state.data_ptr());
  }

  const int32_t* ckpt_off_ptr = nullptr;
  const int32_t* ckpt_idx_ptr = nullptr;
  if (has_checkpoints != 0) {
    TVM_FFI_ICHECK_EQ(checkpoint_offsets.ndim(), 1);
    TVM_FFI_ICHECK_EQ(checkpoint_state_indices.ndim(), 1);
    TVM_FFI_ICHECK(is_i32(checkpoint_offsets) && checkpoint_offsets.IsContiguous());
    TVM_FFI_ICHECK(is_i32(checkpoint_state_indices) && checkpoint_state_indices.IsContiguous());
    TVM_FFI_ICHECK_EQ(checkpoint_offsets.size(0), N64);
    TVM_FFI_ICHECK_EQ(checkpoint_state_indices.size(0), N64);
    ckpt_off_ptr = static_cast<const int32_t*>(checkpoint_offsets.data_ptr());
    ckpt_idx_ptr = static_cast<const int32_t*>(checkpoint_state_indices.data_ptr());
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t H = static_cast<uint32_t>(H64);
  const uint32_t N = static_cast<uint32_t>(N64);

  if (T64 == 0) {
    kda_zero_len_state_kernel<kStateBf16><<<N * H, kHeadDim, 0, stream>>>(
        static_cast<StateElemT*>(ssm_state.data_ptr()),
        ssm_state.stride(0),
        static_cast<const int32_t*>(in_state_indices.data_ptr()),
        static_cast<const int32_t*>(out_state_indices.data_ptr()),
        has_init_ptr,
        use_has_init,
        H,
        N);
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
    return;
  }

  const WorkspaceLayout ws = compute_workspace_layout(uint64_t(T64), uint64_t(H64), uint64_t(N64));
  const uintptr_t ws_raw = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
  const uintptr_t ws_aligned = (ws_raw + 255u) & ~uintptr_t(255u);
  const uint64_t ws_slack = static_cast<uint64_t>(ws_aligned - ws_raw);
  TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), ws.total_bytes + ws_slack)
      << "workspace_u8 is too small for kda_chunk_prefill";

  uint8_t* ws_base = reinterpret_cast<uint8_t*>(ws_aligned);
  uint32_t* meta_hdr = reinterpret_cast<uint32_t*>(ws_base + ws.meta_hdr_off);
  SeqMeta* seq_meta = reinterpret_cast<SeqMeta*>(ws_base + ws.seq_meta_off);
  ChunkMeta* chunk_meta = reinterpret_cast<ChunkMeta*>(ws_base + ws.chunk_meta_off);
  __nv_bfloat16* k_scaled = reinterpret_cast<__nv_bfloat16*>(ws_base + ws.k_scaled_off);
  __nv_bfloat16* q_scaled = reinterpret_cast<__nv_bfloat16*>(ws_base + ws.q_scaled_off);
  __nv_bfloat16* kg = reinterpret_cast<__nv_bfloat16*>(ws_base + ws.kg_off);
  __nv_bfloat16* a_qk = reinterpret_cast<__nv_bfloat16*>(ws_base + ws.a_qk_off);
  __nv_bfloat16* a_beta = reinterpret_cast<__nv_bfloat16*>(ws_base + ws.a_beta_off);
  float* gk_last_exp = reinterpret_cast<float*>(ws_base + ws.gk_last_off);
  __nv_bfloat16* seg_a = (ws.seg_slots > 0ull) ? reinterpret_cast<__nv_bfloat16*>(ws_base + ws.seg_a_off) : nullptr;
  float* seg_b = (ws.seg_slots > 0ull) ? reinterpret_cast<float*>(ws_base + ws.seg_b_off) : nullptr;

  ensure_smem_configured(dev_id);
  const uint32_t num_sms = get_sm_count_cached(dev_id);

  // Pure geometric segmentation budget (zero whitelists, 100% CUDA Graph safe):
  //   Each (seq, head) uses (P - 1) concurrent CTAs in both Pass 1 and Pass 2.
  const uint64_t total_bh = uint64_t(N) * uint64_t(H);
  const uint32_t max_seg_ctas =
      (ws.seg_slots > 0ull) ? (num_sms < uint32_t(ws.seg_slots) ? num_sms : uint32_t(ws.seg_slots)) : 0u;
  const uint32_t slots_per_bh = (max_seg_ctas > 0u && total_bh <= uint64_t(max_seg_ctas))
                                    ? static_cast<uint32_t>(uint64_t(max_seg_ctas) / total_bh)
                                    : 0u;
  const uint32_t p_budget = (slots_per_bh >= 2u) ? (slots_per_bh + 1u) : 1u;
  const bool use_seg_scan = (p_budget >= 3u);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  const uint64_t max_work = ws.max_chunks * uint64_t(H);
  const uint32_t persist_ctas = num_sms * 2u;
  const uint32_t intra_grid = static_cast<uint32_t>(max_work < uint64_t(persist_ctas) ? max_work : uint64_t(persist_ctas));

  // 1. Build metadata on GPU
  {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1u, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &pdl_attr;
    cfg.numAttrs = 1;
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg,
        build_meta_kernel,
        static_cast<const int32_t*>(cu_seqlens.data_ptr()),
        meta_hdr,
        seq_meta,
        chunk_meta,
        N,
        p_budget,
        intra_grid));
  }

  // 2. Persistent Static-Strided Fused Prologue + [Optional tcgen05 f_b_proj] + BC=16 Intra + BF16 Schur Inverse
  {
    const CUtensorMap tmap_q = make_tma_3d_v_bf16_sw128(q.data_ptr(), uint64_t(T64), uint64_t(H64));
    const CUtensorMap tmap_k = make_tma_3d_v_bf16_sw128(k.data_ptr(), uint64_t(T64), uint64_t(H64));
    CUtensorMap tmap_g_or_fa{};
    CUtensorMap tmap_fb_w{};
    int32_t fa_tma_ok = 0;
    if (fuse_fb != 0) {
      tmap_fb_w = make_tma_2d_bf16_sw128(
          f_b_weight.data_ptr(),
          kHeadDim,
          uint64_t(H64) * uint64_t(kHeadDim),
          64u,
          kHeadDim,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      if (((reinterpret_cast<uintptr_t>(raw_g_or_fa.data_ptr()) & 15u) == 0u) &&
          (fa_stride_t >= int64_t(kHeadDim)) && ((fa_stride_t & 7) == 0)) {
        tmap_g_or_fa = make_tma_2d_strided_bf16_sw128(
            raw_g_or_fa.data_ptr(),
            kHeadDim,
            uint64_t(T64),
            uint64_t(fa_stride_t),
            64u,
            kBT,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        fa_tma_ok = 1;
      }
    } else {
      tmap_g_or_fa = make_tma_3d_v_bf16_sw128(raw_g_or_fa.data_ptr(), uint64_t(T64), uint64_t(H64));
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(intra_grid, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = sizeof(IntraSmem);
    cfg.stream = stream;
    cfg.attrs = &pdl_attr;
    cfg.numAttrs = 1;

    const float scale_f = static_cast<float>(scale);
    const float lb_f = static_cast<float>(lower_bound);
    const bool bounded_diag = (use_lower_bound != 0) && (lower_bound >= -8.0) && (lower_bound <= 0.0);
    const FastDivmodU32 fdd_h = FastDivmodU32::make(H);

    auto launch_intra = [&](auto bounded_tag, auto fb_tag) {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
          &cfg,
          kda_intra_inv_kernel<decltype(bounded_tag)::value, decltype(fb_tag)::value>,
          tmap_q,
          tmap_k,
          tmap_g_or_fa,
          tmap_fb_w,
          static_cast<const __nv_bfloat16*>(raw_g_or_fa.data_ptr()),
          fa_stride_t,
          fa_tma_ok,
          static_cast<const __nv_bfloat16*>(raw_beta.data_ptr()),
          raw_beta.stride(0),
          raw_beta.stride(1),
          static_cast<const float*>(a_log.data_ptr()),
          static_cast<const float*>(dt_bias.data_ptr()),
          meta_hdr,
          chunk_meta,
          k_scaled,
          q_scaled,
          kg,
          a_qk,
          a_beta,
          gk_last_exp,
          H,
          fdd_h,
          scale_f,
          lb_f,
          use_lower_bound));
    };
    if (fuse_fb != 0) {
      if (bounded_diag) {
        launch_intra(std::true_type{}, std::true_type{});
      } else {
        launch_intra(std::false_type{}, std::true_type{});
      }
    } else {
      if (bounded_diag) {
        launch_intra(std::true_type{}, std::false_type{});
      } else {
        launch_intra(std::false_type{}, std::false_type{});
      }
    }
  }

  // 3. Persistent Warp-Specialized tcgen05 TMEM-State Kernel
  {
    const uint64_t ch_rows = ws.max_chunks * uint64_t(H) * uint64_t(kBT);
    const CUtensorMap tmap_ks = make_tma_2d_bf16_sw128(k_scaled, kHeadDim, ch_rows, 64u, kBT);
    const CUtensorMap tmap_qs = make_tma_2d_bf16_sw128(q_scaled, kHeadDim, ch_rows, 64u, kBT);
    const CUtensorMap tmap_kg = make_tma_2d_bf16_sw128(kg, kHeadDim, ch_rows, 64u, kBT);
    const CUtensorMap tmap_aqk = make_tma_2d_bf16_sw128(a_qk, kBT, ch_rows, kBT, kBT);
    const CUtensorMap tmap_ab = make_tma_2d_bf16_sw128(a_beta, kBT, ch_rows, kBT, kBT);
    const CUtensorMap tmap_v = make_tma_3d_v_bf16_sw128(v.data_ptr(), uint64_t(T64), uint64_t(H64));

    StateParams sp{};
    sp.k_raw = static_cast<const __nv_bfloat16*>(k.data_ptr());
    sp.raw_g = static_cast<const __nv_bfloat16*>(raw_g_or_fa.data_ptr());
    sp.f_b_weight = (fuse_fb != 0) ? static_cast<const __nv_bfloat16*>(f_b_weight.data_ptr()) : nullptr;
    sp.fa_row_stride = fa_stride_t;
    sp.a_log = static_cast<const float*>(a_log.data_ptr());
    sp.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
    sp.gk_last_exp = gk_last_exp;
    sp.ssm_state = static_cast<StateElemT*>(ssm_state.data_ptr());
    sp.state_stride_slot = ssm_state.stride(0);
    sp.seq_meta = seq_meta;
    sp.in_state_indices = static_cast<const int32_t*>(in_state_indices.data_ptr());
    sp.out_state_indices = static_cast<const int32_t*>(out_state_indices.data_ptr());
    sp.has_initial_state = has_init_ptr;
    sp.checkpoint_offsets = ckpt_off_ptr;
    sp.checkpoint_state_indices = ckpt_idx_ptr;
    sp.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    sp.seg_a = seg_a;
    sp.seg_b = seg_b;
    sp.H = H;
    sp.N = N;
    sp.slots_per_bh = slots_per_bh;
    sp.lower_bound_f = static_cast<float>(lower_bound);
    sp.use_lower_bound = use_lower_bound;
    sp.fuse_fb = fuse_fb;
    sp.use_has_init = use_has_init;
    sp.has_checkpoints = has_checkpoints;

    if (!use_seg_scan) {
      const uint32_t state_grid = static_cast<uint32_t>(total_bh < num_sms ? total_bh : num_sms);
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(state_grid, 1u, 1u);
      cfg.blockDim = dim3(384u, 1u, 1u);
      cfg.dynamicSmemBytes = sizeof(StateSmem);
      cfg.stream = stream;
      cfg.attrs = &pdl_attr;
      cfg.numAttrs = 1;

      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
          &cfg,
          kda_state_tcgen05_kernel<kStateBf16, 0>,
          tmap_ks,
          tmap_qs,
          tmap_kg,
          tmap_aqk,
          tmap_ab,
          tmap_v,
          sp));
    } else {
      const uint32_t seg_grid = static_cast<uint32_t>(total_bh * uint64_t(slots_per_bh));

      // 3a. Pass 1: seg 0 (O + H_1) || interior segs 1..P-2 (combined ping-pong A_p + B_p)
      {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(seg_grid, 1u, 1u);
        cfg.blockDim = dim3(384u, 1u, 1u);
        cfg.dynamicSmemBytes = sizeof(Pass1Smem);
        cfg.stream = stream;
        cfg.attrs = &pdl_attr;
        cfg.numAttrs = 1;
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
            &cfg,
            kda_seg_pass1_kernel<kStateBf16>,
            tmap_ks,
            tmap_qs,
            tmap_kg,
            tmap_aqk,
            tmap_ab,
            tmap_v,
            sp));
      }

      // 3b. Split-V=8 Inter-segment prefix scan: H_{p+1}^T = A_p^T @ H_p^T + B_p^T (8*N*H CTAs, 2 CTAs/SM!)
      {
        const CUtensorMap tmap_seg_a =
            make_tma_2d_bf16_sw128(seg_a, kHeadDim, ws.seg_slots * uint64_t(kHeadDim), 64u, kHeadDim);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<uint32_t>(total_bh * 8ull), 1u, 1u);
        cfg.blockDim = dim3(128u, 1u, 1u);
        cfg.dynamicSmemBytes = sizeof(ScanSmem);
        cfg.stream = stream;
        cfg.attrs = &pdl_attr;
        cfg.numAttrs = 1;
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
            &cfg, kda_seg_scan_kernel, tmap_seg_a, seq_meta, seg_b, H, slots_per_bh));
      }

      // 3c. Pass 2: segs 1..P-1 (exact H_p -> O + ckpts + final out_slot)
      {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(seg_grid, 1u, 1u);
        cfg.blockDim = dim3(384u, 1u, 1u);
        cfg.dynamicSmemBytes = sizeof(StateSmem);
        cfg.stream = stream;
        cfg.attrs = &pdl_attr;
        cfg.numAttrs = 1;
        TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
            &cfg,
            kda_state_tcgen05_kernel<kStateBf16, 2>,
            tmap_ks,
            tmap_qs,
            tmap_kg,
            tmap_aqk,
            tmap_ab,
            tmap_v,
            sp));
      }
    }
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaChunkPrefill);
