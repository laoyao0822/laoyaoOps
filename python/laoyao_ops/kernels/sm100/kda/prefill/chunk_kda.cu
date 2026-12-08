// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for KDA Chunkwise Prefill (`kda_chunk_prefill`):
//   Fused Q/K L2Norm (eps=1e-6) + Beta Sigmoid + Per-Channel Gate (bounded sigmoid or unbounded softplus)
//   + SMEM FP32 log2 Cumsum + BC=16 Sub-Chunk Intra A_qk/A_kk + Exact FP32/TF32 64x64 Block Inversion
//   + Persistent Warp-Specialized tcgen05 (cta_group::1) TMEM-State Recurrence.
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
//   2. kda_intra_inv_kernel<kBoundedDiag> (256 threads = 8 warps, 2 CTAs/SM, ~101 KiB SMEM):
//        Per (chunk, head): loads q, k, raw_g, raw_beta -> L2Norm + gate + beta + FP32 log2 cumsum;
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
constexpr float kL2Eps = 1e-6f;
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
};
static_assert(sizeof(SeqMeta) == 16, "SeqMeta must be 16 bytes");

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
  uint64_t max_chunks;
  uint64_t total_bytes;
};

inline WorkspaceLayout compute_workspace_layout(uint64_t T, uint64_t H, uint64_t N) {
  WorkspaceLayout l{};
  l.max_chunks = compute_max_chunks(T, N);
  if (T == 0ull) {
    return l;
  }
  const uint64_t ch = l.max_chunks * H;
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

  l.total_bytes = off;
  return l;
}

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
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
#endif

__device__ __forceinline__ uint32_t swz_g_col(uint32_t col) {
  return col ^ ((col & 32u) >> 3);
}

__device__ __forceinline__ uint32_t cvt_tf32_rna(float x) {
  uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
  r = __float_as_uint(x);
#endif
  return r;
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t row_addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(row_addr));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float y;
#if defined(__CUDA_ARCH__)
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#else
  y = exp2f(x);
#endif
  return y;
}

__device__ __forceinline__ float fast_rcpf(float x) {
  float y;
#if defined(__CUDA_ARCH__)
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#else
  y = 1.0f / x;
#endif
  return y;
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

#if LAOYAO_SM100_SPECIFIC_ARCH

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
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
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
    uint32_t N) {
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
      seq_meta[s] = SeqMeta{bos, eos, static_cast<int32_t>(excl), static_cast<int32_t>(nc_s)};
    }
    running_base += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0u) {
    meta_hdr[0] = running_base;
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
// Kernel 2: Fused Prologue + BC=16 Intra + Exact FP32/TF32 64x64 Block Inverse
//   256 threads (8 warps, 128 regs/thread), ~101 KiB SMEM -> 2 CTAs/SM occupancy on Blackwell.
// ---------------------------------------------------------------------------

struct IntraSmem {
  alignas(128) float sGcum[kBT][kHeadDim];       // 32,768 B (swz_g_col bank-swizzled; Phase 3 aliases sAi[64][68])
  union alignas(128) {
    struct {                                     // Phase 2a (Diagonal 4 tiles): 52,224 B
      __nv_bfloat16 qd[kBT][136];                //   17,408 B
      __nv_bfloat16 kd[kBT][136];                //   17,408 B
      __nv_bfloat16 kzd[kBT][136];               //   17,408 B
    } diag;
    struct {                                     // Phase 2b (Off-diagonal 6 tiles): 52,224 B
      __nv_bfloat16 qw[48][136];                 //   13,056 B  si=1,2,3
      __nv_bfloat16 kw[48][136];                 //   13,056 B  si=1,2,3
      __nv_bfloat16 kz[6][kBC][136];             //   26,112 B  6 off-diag tiles (all exp <= 0!)
    } off;
  } tile;
  alignas(128) float sAkk[kBT][68];              // 17,408 B
  alignas(16) float sSegSum[kHeadDim];           //    512 B (2-segment 256-thread cumsum)
  alignas(16) float sBeta[kBT];                  //    256 B
};
// Total ~ 103,168 B (~100.75 KiB -> 2 CTAs/SM = 201.5 KiB <= 227 KiB!)
static_assert(sizeof(IntraSmem) * 2 <= kSmemBudget, "IntraSmem must fit 2 CTAs/SM in Blackwell 227 KiB budget");

// Dual 16x16 BF16 MMA: computes BOTH A_qk = matQ @ matKZ^T and A_kk = matK @ matKZ^T
// sharing a single ldmatrix.x4 load of matKZ (cuts B SMEM loads in half!).
__device__ __forceinline__ void mma_tile_16x16_ldm_dual(
    float4& q0,
    float4& q1,
    float4& k0,
    float4& k1,
    const __nv_bfloat16 (*matQ)[136],
    const __nv_bfloat16 (*matK)[136],
    const __nv_bfloat16 (*matKZ)[136],
    uint32_t lane) {
  q0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  q1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  k0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  k1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t arow = lane & 15u;
  const uint32_t aka = (lane >> 4) * 8u;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < (kHeadDim / 16u); ++k16) {
    const uint32_t kb = k16 * 16u;
    uint32_t b0, b1, b2, b3, a0, a1, a2, a3;
    // ldmatrix.x4 layout: b0=(rows 0..7, k 0..7), b1=(rows 8..15, k 0..7),
    //                     b2=(rows 0..7, k 8..15), b3=(rows 8..15, k 8..15)
    ldmatrix_x4_b16(static_cast<uint32_t>(__cvta_generic_to_shared(&matKZ[arow][kb + aka])), b0, b1, b2, b3);
    ldmatrix_x4_b16(static_cast<uint32_t>(__cvta_generic_to_shared(&matQ[arow][kb + aka])), a0, a1, a2, a3);
    mma_m16n8k16_bf16(q0, a0, a1, a2, a3, b0, b2);
    mma_m16n8k16_bf16(q1, a0, a1, a2, a3, b1, b3);
    ldmatrix_x4_b16(static_cast<uint32_t>(__cvta_generic_to_shared(&matK[arow][kb + aka])), a0, a1, a2, a3);
    mma_m16n8k16_bf16(k0, a0, a1, a2, a3, b0, b2);
    mma_m16n8k16_bf16(k1, a0, a1, a2, a3, b1, b3);
  }
}

// 64-bit (4-bf16) coalesced global store for a 16x16 A_qk tile via 1 xor-1 lane shuffle
__device__ __forceinline__ void store_aqk_16x16_vec4(
    __nv_bfloat16* __restrict__ a_qk,
    size_t aqk_base,
    uint32_t q_base,
    uint32_t k_base,
    float4 acc0,
    float4 acc1,
    float scale_f,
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
    float v0 = (odd ? s0 : m0) * scale_f;
    float v1 = (odd ? s1 : m1) * scale_f;
    float v2 = (odd ? p0 : s0) * scale_f;
    float v3 = (odd ? p1 : s1) * scale_f;
    if (is_diag) {
      if (jj > ii) v0 = 0.0f;
      if (jj + 1u > ii) v1 = 0.0f;
      if (jj + 2u > ii) v2 = 0.0f;
      if (jj + 3u > ii) v3 = 0.0f;
    }
    const __nv_bfloat162 out2[2] = {__floats2bfloat162_rn(v0, v1), __floats2bfloat162_rn(v2, v3)};
    *reinterpret_cast<float2*>(&a_qk[aqk_base + ii * kBT + jj]) = *reinterpret_cast<const float2*>(out2);
  }
}

// 16x16 matmul C = A @ B in TF32 MMA (A, B in FP32 SMEM with arbitrary row stride)
__device__ __forceinline__ void matmul_16x16_tf32(
    float4& c0,
    float4& c1,
    const float* __restrict__ matA,
    uint32_t strideA,
    const float* __restrict__ matB,
    uint32_t strideB,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  c0 = float4{0.0f, 0.0f, 0.0f, 0.0f};
  c1 = float4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t k8 = 0u; k8 < 2u; ++k8) {
    const uint32_t ko = k8 * 8u;
    const uint32_t a0 = cvt_tf32_rna(matA[gid * strideA + ko + tid4]);
    const uint32_t a1 = cvt_tf32_rna(matA[(gid + 8u) * strideA + ko + tid4]);
    const uint32_t a2 = cvt_tf32_rna(matA[gid * strideA + ko + tid4 + 4u]);
    const uint32_t a3 = cvt_tf32_rna(matA[(gid + 8u) * strideA + ko + tid4 + 4u]);

    const uint32_t b0_n0 = cvt_tf32_rna(matB[(ko + tid4) * strideB + gid]);
    const uint32_t b1_n0 = cvt_tf32_rna(matB[(ko + tid4 + 4u) * strideB + gid]);
    const uint32_t b0_n1 = cvt_tf32_rna(matB[(ko + tid4) * strideB + (8u + gid)]);
    const uint32_t b1_n1 = cvt_tf32_rna(matB[(ko + tid4 + 4u) * strideB + (8u + gid)]);

    mma_m16n8k8_tf32(c0, a0, a1, a2, a3, b0_n0, b1_n0);
    mma_m16n8k8_tf32(c1, a0, a1, a2, a3, b0_n1, b1_n1);
  }
}

__device__ __forceinline__ void store_16x16_tile(
    float* __restrict__ dst, uint32_t stride, float4 c0, float4 c1, float sign, uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t col2 = (lane & 3u) * 2u;
  *reinterpret_cast<float2*>(&dst[gid * stride + col2]) = float2{sign * c0.x, sign * c0.y};
  *reinterpret_cast<float2*>(&dst[(gid + 8u) * stride + col2]) = float2{sign * c0.z, sign * c0.w};
  *reinterpret_cast<float2*>(&dst[gid * stride + 8u + col2]) = float2{sign * c1.x, sign * c1.y};
  *reinterpret_cast<float2*>(&dst[(gid + 8u) * stride + 8u + col2]) = float2{sign * c1.z, sign * c1.w};
}

__device__ __forceinline__ void load_16x16_tile(
    float4& c0, float4& c1, const float* __restrict__ src, uint32_t stride, uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t col2 = (lane & 3u) * 2u;
  const float2 a0 = *reinterpret_cast<const float2*>(&src[gid * stride + col2]);
  const float2 a1 = *reinterpret_cast<const float2*>(&src[(gid + 8u) * stride + col2]);
  const float2 b0 = *reinterpret_cast<const float2*>(&src[gid * stride + 8u + col2]);
  const float2 b1 = *reinterpret_cast<const float2*>(&src[(gid + 8u) * stride + 8u + col2]);
  c0 = float4{a0.x, a0.y, a1.x, a1.y};
  c1 = float4{b0.x, b0.y, b1.x, b1.y};
}

template <bool kBoundedDiag>
__global__ void __launch_bounds__(256, 2) kda_intra_inv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ raw_g,
    const __nv_bfloat16* __restrict__ raw_beta,
    int64_t beta_stride_t,
    int64_t beta_stride_h,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const uint32_t* __restrict__ meta_hdr,
    const ChunkMeta* __restrict__ chunk_meta,
    __nv_bfloat16* __restrict__ k_scaled,
    __nv_bfloat16* __restrict__ q_scaled,
    __nv_bfloat16* __restrict__ kg,
    __nv_bfloat16* __restrict__ a_qk,
    __nv_bfloat16* __restrict__ a_beta,
    float* __restrict__ gk_last_exp,
    uint32_t H,
    float scale_f,
    float lower_bound_f,
    int32_t use_lower_bound) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  IntraSmem& S = *reinterpret_cast<IntraSmem*>(smem_raw);

  const uint32_t tid = threadIdx.x;  // 0..255 (8 warps, 128 regs/thread -> 0 spills!)
  const uint32_t warp = tid >> 5;    // 0..7
  const uint32_t lane = tid & 31u;

  pdl_wait_primary();

  const uint32_t nc_tot = meta_hdr[0];
  const uint32_t total_work = nc_tot * H;

  // 256 threads = 32 row-pairs x 8 lanes/row; each thread owns 2 adjacent rows (r0, r0+1) in the SAME 16-row sub-chunk!
  const uint32_t r0_base = (tid >> 3) * 2u;  // 0, 2, 4, ..., 62
  const uint32_t c_lo = (tid & 7u) * 8u;
  const uint32_t c_hi = c_lo + 64u;
  const uint32_t row_mask = 0xFFu << (lane & 24u);
  const uint32_t sb = r0_base >> 4;          // 0..3 (shared by r0_base and r0_base + 1!)
  const uint32_t r_sub0 = r0_base & 15u;

  for (uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const uint32_t c = work / H;
    const uint32_t h = work % H;
    const ChunkMeta cm = chunk_meta[c];
    const int64_t tok0 = cm.tok_start;
    const uint32_t C_act = static_cast<uint32_t>(cm.valid_len);
    const size_t ch_idx = static_cast<size_t>(c) * H + h;

    const float exp_a = expf(a_log[h]);
    const float neg_exp_a_log2e = -exp_a * kLog2E;
    const float lb_log2e = lower_bound_f * kLog2E;

    // -----------------------------------------------------------------------
    // Phase 1: Coalesced Load + Q/K L2Norm + Beta Sigmoid + Gate + Log2 Cumsum
    // -----------------------------------------------------------------------
    if (tid < kBT) {
      if (tid < C_act) {
        const float rb = __bfloat162float(
            raw_beta[(tok0 + int64_t(tid)) * beta_stride_t + int64_t(h) * beta_stride_h]);
        S.sBeta[tid] = fast_rcpf(1.0f + fast_exp2f(-rb * kLog2E));
      } else {
        S.sBeta[tid] = 0.0f;
      }
    }

    // Keep normalized q_hat and k_hat for both rows in registers (32 regs out of 128 -> zero spills!)
    uint4 qh_lo[2] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    uint4 qh_hi[2] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    uint4 kh_lo[2] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    uint4 kh_hi[2] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};

    {
      const float* dt_h = dt_bias + static_cast<size_t>(h) * kHeadDim;
      const float4 db0 = *reinterpret_cast<const float4*>(dt_h + c_lo);
      const float4 db1 = *reinterpret_cast<const float4*>(dt_h + c_lo + 4u);
      const float4 db2 = *reinterpret_cast<const float4*>(dt_h + c_hi);
      const float4 db3 = *reinterpret_cast<const float4*>(dt_h + c_hi + 4u);

#pragma unroll
      for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t row = r0_base + rr;
        if (row < C_act) {
          const size_t row_base = (static_cast<size_t>(tok0 + row) * H + h) * kHeadDim;

          // Scope 1a: Coalesced Q/K load + L2Norm -> registers
          {
            const uint4 qv0 = *reinterpret_cast<const uint4*>(q + row_base + c_lo);
            const uint4 qv1 = *reinterpret_cast<const uint4*>(q + row_base + c_hi);
            const uint4 kv0 = *reinterpret_cast<const uint4*>(k + row_base + c_lo);
            const uint4 kv1 = *reinterpret_cast<const uint4*>(k + row_base + c_hi);

            const __nv_bfloat162* q2_l = reinterpret_cast<const __nv_bfloat162*>(&qv0);
            const __nv_bfloat162* q2_h = reinterpret_cast<const __nv_bfloat162*>(&qv1);
            const __nv_bfloat162* k2_l = reinterpret_cast<const __nv_bfloat162*>(&kv0);
            const __nv_bfloat162* k2_h = reinterpret_cast<const __nv_bfloat162*>(&kv1);

            float sq = 0.0f, sk = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 a = __bfloat1622float2(q2_l[i]);
              const float2 b = __bfloat1622float2(q2_h[i]);
              sq += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
              const float2 ck = __bfloat1622float2(k2_l[i]);
              const float2 dk = __bfloat1622float2(k2_h[i]);
              sk += ck.x * ck.x + ck.y * ck.y + dk.x * dk.x + dk.y * dk.y;
            }
#pragma unroll
            for (uint32_t m = 1u; m < 8u; m <<= 1) {
              sq += __shfl_xor_sync(row_mask, sq, m);
              sk += __shfl_xor_sync(row_mask, sk, m);
            }
            const float rq = __frcp_rn(__fsqrt_rn(sq + kL2Eps));
            const float rk = __frcp_rn(__fsqrt_rn(sk + kL2Eps));

            __nv_bfloat162* qol = reinterpret_cast<__nv_bfloat162*>(&qh_lo[rr]);
            __nv_bfloat162* qoh = reinterpret_cast<__nv_bfloat162*>(&qh_hi[rr]);
            __nv_bfloat162* kol = reinterpret_cast<__nv_bfloat162*>(&kh_lo[rr]);
            __nv_bfloat162* koh = reinterpret_cast<__nv_bfloat162*>(&kh_hi[rr]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 a = __bfloat1622float2(q2_l[i]);
              const float2 b = __bfloat1622float2(q2_h[i]);
              qol[i] = __floats2bfloat162_rn(a.x * rq, a.y * rq);
              qoh[i] = __floats2bfloat162_rn(b.x * rq, b.y * rq);
              const float2 ck = __bfloat1622float2(k2_l[i]);
              const float2 dk = __bfloat1622float2(k2_h[i]);
              kol[i] = __floats2bfloat162_rn(ck.x * rk, ck.y * rk);
              koh[i] = __floats2bfloat162_rn(dk.x * rk, dk.y * rk);
            }
          }

          // Scope 1b: Gate activation -> swizzled conflict-free sGcum (reuses shared db0..3!)
          {
            const uint4 gv0 = *reinterpret_cast<const uint4*>(raw_g + row_base + c_lo);
            const uint4 gv1 = *reinterpret_cast<const uint4*>(raw_g + row_base + c_hi);
            const __nv_bfloat162* g2_l = reinterpret_cast<const __nv_bfloat162*>(&gv0);
            const __nv_bfloat162* g2_h = reinterpret_cast<const __nv_bfloat162*>(&gv1);

            const float2 gl0 = __bfloat1622float2(g2_l[0]);
            const float2 gl1 = __bfloat1622float2(g2_l[1]);
            *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo)]) = float4{
                eval_gate_log2(gl0.x, db0.x, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl0.y, db0.y, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl1.x, db0.z, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl1.y, db0.w, neg_exp_a_log2e, lb_log2e, use_lower_bound)};

            const float2 gl2 = __bfloat1622float2(g2_l[2]);
            const float2 gl3 = __bfloat1622float2(g2_l[3]);
            *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo + 4u)]) = float4{
                eval_gate_log2(gl2.x, db1.x, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl2.y, db1.y, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl3.x, db1.z, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gl3.y, db1.w, neg_exp_a_log2e, lb_log2e, use_lower_bound)};

            const float2 gh0 = __bfloat1622float2(g2_h[0]);
            const float2 gh1 = __bfloat1622float2(g2_h[1]);
            *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi)]) = float4{
                eval_gate_log2(gh0.x, db2.x, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh0.y, db2.y, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh1.x, db2.z, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh1.y, db2.w, neg_exp_a_log2e, lb_log2e, use_lower_bound)};

            const float2 gh2 = __bfloat1622float2(g2_h[2]);
            const float2 gh3 = __bfloat1622float2(g2_h[3]);
            *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi + 4u)]) = float4{
                eval_gate_log2(gh2.x, db3.x, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh2.y, db3.y, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh3.x, db3.z, neg_exp_a_log2e, lb_log2e, use_lower_bound),
                eval_gate_log2(gh3.y, db3.w, neg_exp_a_log2e, lb_log2e, use_lower_bound)};
          }
        } else {
          const float4 zf{0.0f, 0.0f, 0.0f, 0.0f};
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_lo + 4u)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi)]) = zf;
          *reinterpret_cast<float4*>(&S.sGcum[row][swz_g_col(c_hi + 4u)]) = zf;
        }
      }
    }
    __syncthreads();

    // 2-segment parallel column cumsum over sGcum[64][128] (256 threads = 2 segs x 128 cols)
    {
      const uint32_t col = tid & 127u;
      const uint32_t seg = tid >> 7;
      const uint32_t r_start = seg * 32u;
      float acc = 0.0f;
#pragma unroll
      for (uint32_t r = 0u; r < 32u; ++r) {
        acc += S.sGcum[r_start + r][col];
        S.sGcum[r_start + r][col] = acc;
      }
      if (seg == 0u) S.sSegSum[col] = acc;
      __syncthreads();
      if (seg == 1u) {
        const float carry = S.sSegSum[col];
#pragma unroll
        for (uint32_t r = 0u; r < 32u; ++r) {
          S.sGcum[32u + r][col] += carry;
        }
      }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 2a: Emit K_scaled, Q_scaled, KG, gk_last_exp + stage Diagonal tiles
    //   Shared anchor loads (gl, gm) across both rows -> 2x fewer anchor SMEM reads!
    // -----------------------------------------------------------------------
    const size_t ck_base = ch_idx * size_t(kBT) * size_t(kHeadDim);
    const size_t aqk_base = ch_idx * size_t(kBT) * size_t(kBT);
    if (tid < kHeadDim) {
      gk_last_exp[ch_idx * kHeadDim + tid] = fast_exp2f(S.sGcum[kBT - 1u][swz_g_col(tid)]);
    }

    {
      const uint32_t mid_row = sb * kBC + 8u;
#pragma unroll
      for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t cb = half ? c_hi : c_lo;
        const uint32_t sc0 = swz_g_col(cb);
        const uint32_t sc1 = swz_g_col(cb + 4u);
        const float4 gl0 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc0]);
        const float4 gl1 = *reinterpret_cast<const float4*>(&S.sGcum[kBT - 1u][sc1]);
        float4 gm0{0.0f, 0.0f, 0.0f, 0.0f}, gm1{0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (kBoundedDiag) {
          gm0 = *reinterpret_cast<const float4*>(&S.sGcum[mid_row][sc0]);
          gm1 = *reinterpret_cast<const float4*>(&S.sGcum[mid_row][sc1]);
        }

#pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
          const uint32_t row = r0_base + rr;
          const size_t goff = ck_base + size_t(row) * kHeadDim + cb;
          const uint4 qv = half ? qh_hi[rr] : qh_lo[rr];
          const uint4 kv = half ? kh_hi[rr] : kh_lo[rr];
          if (row < C_act) {
            const float4 gr0 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc0]);
            const float4 gr1 = *reinterpret_cast<const float4*>(&S.sGcum[row][sc1]);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);

            alignas(16) __nv_bfloat162 ks_o[4], qs_o[4], kg_o[4];
            alignas(16) __nv_bfloat162 qd_o[4], kd_o[4], kzd_o[4];
            auto emit_row = [&](int idx, float gx, float gy, float lx, float ly, float mx, float my) {
              const float2 qf = __bfloat1622float2(q2[idx]);
              const float2 kf = __bfloat1622float2(k2[idx]);
              const float ef0 = fast_exp2f(gx), ef1 = fast_exp2f(gy);
              const float eb0 = fast_exp2f(lx - gx), eb1 = fast_exp2f(ly - gy);
              ks_o[idx] = __floats2bfloat162_rn(kf.x * ef0, kf.y * ef1);
              qs_o[idx] = __floats2bfloat162_rn(qf.x * ef0 * scale_f, qf.y * ef1 * scale_f);
              kg_o[idx] = __floats2bfloat162_rn(kf.x * eb0, kf.y * eb1);
              if constexpr (kBoundedDiag) {
                const float em0 = fast_exp2f(gx - mx), em1 = fast_exp2f(gy - my);
                const float iem0 = fast_rcpf(em0), iem1 = fast_rcpf(em1);
                qd_o[idx] = __floats2bfloat162_rn(qf.x * em0, qf.y * em1);
                kd_o[idx] = __floats2bfloat162_rn(kf.x * em0, kf.y * em1);
                kzd_o[idx] = __floats2bfloat162_rn(kf.x * iem0, kf.y * iem1);
              }
            };
            emit_row(0, gr0.x, gr0.y, gl0.x, gl0.y, gm0.x, gm0.y);
            emit_row(1, gr0.z, gr0.w, gl0.z, gl0.w, gm0.z, gm0.w);
            emit_row(2, gr1.x, gr1.y, gl1.x, gl1.y, gm1.x, gm1.y);
            emit_row(3, gr1.z, gr1.w, gl1.z, gl1.w, gm1.z, gm1.w);

            *reinterpret_cast<uint4*>(k_scaled + goff) = *reinterpret_cast<const uint4*>(ks_o);
            *reinterpret_cast<uint4*>(q_scaled + goff) = *reinterpret_cast<const uint4*>(qs_o);
            *reinterpret_cast<uint4*>(kg + goff) = *reinterpret_cast<const uint4*>(kg_o);
            if constexpr (kBoundedDiag) {
              *reinterpret_cast<uint4*>(&S.tile.diag.qd[row][cb]) = *reinterpret_cast<const uint4*>(qd_o);
              *reinterpret_cast<uint4*>(&S.tile.diag.kd[row][cb]) = *reinterpret_cast<const uint4*>(kd_o);
              *reinterpret_cast<uint4*>(&S.tile.diag.kzd[row][cb]) = *reinterpret_cast<const uint4*>(kzd_o);
            } else {
              *reinterpret_cast<uint4*>(&S.tile.diag.qd[row][cb]) = qv;
              *reinterpret_cast<uint4*>(&S.tile.diag.kd[row][cb]) = kv;
            }
          } else {
            const uint4 z4{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(k_scaled + goff) = z4;
            *reinterpret_cast<uint4*>(q_scaled + goff) = z4;
            *reinterpret_cast<uint4*>(kg + goff) = z4;
            *reinterpret_cast<uint4*>(&S.tile.diag.qd[row][cb]) = z4;
            *reinterpret_cast<uint4*>(&S.tile.diag.kd[row][cb]) = z4;
            if constexpr (kBoundedDiag) {
              *reinterpret_cast<uint4*>(&S.tile.diag.kzd[row][cb]) = z4;
            }
          }
        }
      }
    }
    __syncthreads();

    // Phase 2a-compute: Warps 0..3 compute 4 diag tiles (dual A_qk + A_kk sharing kzd!);
    //                   Warps 4..7 zero the 6 upper-tri A_qk tiles in parallel!
    if (warp < 4u) {
      const uint32_t base = warp * kBC;
      if constexpr (kBoundedDiag) {
        float4 q0, q1, k0, k1;
        mma_tile_16x16_ldm_dual(
            q0, q1, k0, k1, &S.tile.diag.qd[base], &S.tile.diag.kd[base], &S.tile.diag.kzd[base], lane);
        store_aqk_16x16_vec4(a_qk, aqk_base, base, base, q0, q1, scale_f, true, lane);
        const uint32_t gid = lane >> 2;
        const uint32_t c0 = (lane & 3u) * 2u;
        const uint32_t r0 = gid, r1 = gid + 8u;
        const float br0 = S.sBeta[base + r0], br1 = S.sBeta[base + r1];
        *reinterpret_cast<float2*>(&S.sAkk[base + r0][base + c0]) =
            float2{(c0 < r0) ? k0.x * br0 : 0.0f, (c0 + 1u < r0) ? k0.y * br0 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkk[base + r1][base + c0]) =
            float2{(c0 < r1) ? k0.z * br1 : 0.0f, (c0 + 1u < r1) ? k0.w * br1 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkk[base + r0][base + 8u + c0]) =
            float2{(c0 + 8u < r0) ? k1.x * br0 : 0.0f, (c0 + 9u < r0) ? k1.y * br0 : 0.0f};
        *reinterpret_cast<float2*>(&S.sAkk[base + r1][base + 8u + c0]) =
            float2{(c0 + 8u < r1) ? k1.z * br1 : 0.0f, (c0 + 9u < r1) ? k1.w * br1 : 0.0f};
      } else {
        // Exact FP32 direct exp2(gamma[r] - gamma[c]) for unbounded gates (exponent <= 0 always!)
        if (lane < 16u) {
#pragma unroll
          for (uint32_t r = 0u; r < 16u; ++r) {
            if (lane > r) a_qk[aqk_base + (base + r) * kBT + (base + lane)] = __float2bfloat16(0.0f);
            if (lane >= r) S.sAkk[base + r][base + lane] = 0.0f;
          }
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
          const uint32_t gr_idx = base + r;
          float q_r[4], k_r[4], g_r[4];
#pragma unroll
          for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t d = lane + u * 32u;
            q_r[u] = __bfloat162float(S.tile.diag.qd[gr_idx][d]);
            k_r[u] = __bfloat162float(S.tile.diag.kd[gr_idx][d]);
            g_r[u] = S.sGcum[gr_idx][swz_g_col(d)];
          }
          const float beta_r = S.sBeta[gr_idx];
          for (uint32_t j = 0u; j <= r; ++j) {
            const uint32_t gc_idx = base + j;
            float dq = 0.0f, dk = 0.0f;
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
              const uint32_t d = lane + u * 32u;
              const float e = fast_exp2f(g_r[u] - S.sGcum[gc_idx][swz_g_col(d)]);
              const float kj = __bfloat162float(S.tile.diag.kd[gc_idx][d]) * e;
              dq += q_r[u] * kj;
              dk += k_r[u] * kj;
            }
#pragma unroll
            for (uint32_t m = 16u; m > 0u; m >>= 1) {
              dq += __shfl_xor_sync(0xFFFFFFFFu, dq, m);
              dk += __shfl_xor_sync(0xFFFFFFFFu, dk, m);
            }
            if (lane == 0u) {
              a_qk[aqk_base + gr_idx * kBT + gc_idx] = __float2bfloat16(dq * scale_f);
              if (j < r) S.sAkk[gr_idx][gc_idx] = dk * beta_r;
            }
          }
        }
      }
    } else {
      constexpr uint8_t kUpSi[6] = {0, 0, 0, 1, 1, 2};
      constexpr uint8_t kUpSj[6] = {1, 2, 3, 2, 3, 3};
      const uint32_t r = lane >> 1;
      const uint32_t c8 = (lane & 1u) * 8u;
      for (uint32_t ut = warp - 4u; ut < 6u; ut += 4u) {
        *reinterpret_cast<uint4*>(&a_qk[aqk_base + (kUpSi[ut] * kBC + r) * kBT + kUpSj[ut] * kBC + c8]) =
            uint4{0u, 0u, 0u, 0u};
      }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 2b: Stage Off-Diag Pre-Scaled Tiles (ALL exponents <= 0!) -> 6 Dual-MMA Warps
    //   2 adjacent rows/thread share ALL anchor loads AND inter-anchor exp2 factors!
    // -----------------------------------------------------------------------
    {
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
              *reinterpret_cast<uint4*>(&S.tile.off.qw[row - kBC][cb]) = *reinterpret_cast<const uint4*>(qo);
              *reinterpret_cast<uint4*>(&S.tile.off.kw[row - kBC][cb]) = *reinterpret_cast<const uint4*>(ko);
            } else {
              const uint4 z4{0u, 0u, 0u, 0u};
              *reinterpret_cast<uint4*>(&S.tile.off.qw[row - kBC][cb]) = z4;
              *reinterpret_cast<uint4*>(&S.tile.off.kw[row - kBC][cb]) = z4;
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
            *reinterpret_cast<uint4*>(&S.tile.off.kz[slot][rsub][cb]) = *reinterpret_cast<const uint4*>(kzo);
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
            // Shared inter-anchor decay exp2(ga2 - ga1) computed ONCE for both rows!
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
    }
    __syncthreads();

    // 6 parallel dual-MMA warps for the 6 off-diagonal tiles (each shares B=kz[slot] for A_qk & A_kk!)
    if (warp < 6u) {
      constexpr uint8_t kOffSi[6] = {1, 2, 2, 3, 3, 3};
      constexpr uint8_t kOffSj[6] = {0, 0, 1, 0, 1, 2};
      const uint32_t si = kOffSi[warp];
      const uint32_t sj = kOffSj[warp];
      const uint32_t q_base = si * kBC;
      const uint32_t k_base = sj * kBC;

      float4 q0, q1, k0, k1;
      mma_tile_16x16_ldm_dual(
          q0,
          q1,
          k0,
          k1,
          &S.tile.off.qw[(si - 1u) * kBC],
          &S.tile.off.kw[(si - 1u) * kBC],
          &S.tile.off.kz[warp][0],
          lane);
      store_aqk_16x16_vec4(a_qk, aqk_base, q_base, k_base, q0, q1, scale_f, false, lane);

      const uint32_t gid = lane >> 2;
      const uint32_t c0 = (lane & 3u) * 2u;
      const uint32_t r0 = gid, r1 = gid + 8u;
      const float br0 = S.sBeta[q_base + r0], br1 = S.sBeta[q_base + r1];
      *reinterpret_cast<float2*>(&S.sAkk[q_base + r0][k_base + c0]) = float2{k0.x * br0, k0.y * br0};
      *reinterpret_cast<float2*>(&S.sAkk[q_base + r1][k_base + c0]) = float2{k0.z * br1, k0.w * br1};
      *reinterpret_cast<float2*>(&S.sAkk[q_base + r0][k_base + 8u + c0]) = float2{k1.x * br0, k1.y * br0};
      *reinterpret_cast<float2*>(&S.sAkk[q_base + r1][k_base + 8u + c0]) = float2{k1.z * br1, k1.w * br1};
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 3: In-SMEM 64x64 Lower-Triangular Block Inversion (I + A_kk)^-1 * diag(beta)
    //   Reuses dead sGcum as sAi[64][68] and dead tile as sTemp[6][16][20].
    //   6-warp (192-thread) 4-step parallel Schur schedule (only 3 named barriers!).
    constexpr uint32_t kAiStride = 68u;
    constexpr uint32_t kTmpStride = 20u;
    float (*sAi)[kAiStride] = reinterpret_cast<float (*)[kAiStride]>(&S.sGcum[0][0]);
    float (*sTemp)[16][kTmpStride] = reinterpret_cast<float (*)[16][kTmpStride]>(&S.tile.diag.qd[0][0]);

    if (warp < 6u) {
      // Step 3.1: Warps 0-3 invert the 4 diagonal 16x16 blocks in exact FP32
      if (warp < 4u && lane < 16u) {
        const uint32_t b = warp * 16u;
        float m[16];
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
          float val = (i == lane) ? 1.0f : 0.0f;
#pragma unroll
          for (uint32_t k_i = 0u; k_i < i; ++k_i) {
            val -= S.sAkk[b + i][b + k_i] * m[k_i];
          }
          m[i] = val;
        }
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
          sAi[b + i][b + lane] = m[i];
        }
      }
      asm volatile("bar.sync 1, 192;" ::: "memory");

      // Step 3.2: All 6 warps in parallel!
      //   Warps 0-2: Ai10, Ai21, Ai32
      //   Warps 3-5: precompute A20@Ai00, A31@Ai11, A30@Ai00 (ready immediately after Step 3.1!)
      if (warp < 3u) {
        const uint32_t rblk = (warp + 1u) * 16u;
        const uint32_t cblk = warp * 16u;
        float4 t0, t1, r0, r1;
        matmul_16x16_tf32(t0, t1, &sAi[rblk][rblk], kAiStride, &S.sAkk[rblk][cblk], kAiStride, lane);
        store_16x16_tile(&sTemp[warp][0][0], kTmpStride, t0, t1, 1.0f, lane);
        __syncwarp();
        matmul_16x16_tf32(r0, r1, &sTemp[warp][0][0], kTmpStride, &sAi[cblk][cblk], kAiStride, lane);
        store_16x16_tile(&sAi[rblk][cblk], kAiStride, r0, r1, -1.0f, lane);
      } else if (warp == 3u) {
        float4 p0, p1;
        matmul_16x16_tf32(p0, p1, &S.sAkk[32][0], kAiStride, &sAi[0][0], kAiStride, lane);
        store_16x16_tile(&sTemp[3][0][0], kTmpStride, p0, p1, 1.0f, lane);
      } else if (warp == 4u) {
        float4 p0, p1;
        matmul_16x16_tf32(p0, p1, &S.sAkk[48][16], kAiStride, &sAi[16][16], kAiStride, lane);
        store_16x16_tile(&sTemp[4][0][0], kTmpStride, p0, p1, 1.0f, lane);
      } else {
        float4 p0, p1;
        matmul_16x16_tf32(p0, p1, &S.sAkk[48][0], kAiStride, &sAi[0][0], kAiStride, lane);
        store_16x16_tile(&sTemp[5][0][0], kTmpStride, p0, p1, 1.0f, lane);
      }
      asm volatile("bar.sync 1, 192;" ::: "memory");

      // Step 3.3: Warps 0-1 finish Ai20 & Ai31 in ONE step; Warp 2 precomputes A31@Ai10 for Step 3.4!
      if (warp < 2u) {
        const uint32_t rblk = (warp + 2u) * 16u;
        const uint32_t mblk = (warp + 1u) * 16u;
        const uint32_t cblk = warp * 16u;
        float4 q0, q1, p0, p1, r0, r1;
        matmul_16x16_tf32(q0, q1, &S.sAkk[rblk][mblk], kAiStride, &sAi[mblk][cblk], kAiStride, lane);
        load_16x16_tile(p0, p1, &sTemp[warp + 3u][0][0], kTmpStride, lane);
        p0 = float4{p0.x + q0.x, p0.y + q0.y, p0.z + q0.z, p0.w + q0.w};
        p1 = float4{p1.x + q1.x, p1.y + q1.y, p1.z + q1.z, p1.w + q1.w};
        store_16x16_tile(&sTemp[warp][0][0], kTmpStride, p0, p1, 1.0f, lane);
        __syncwarp();
        matmul_16x16_tf32(r0, r1, &sAi[rblk][rblk], kAiStride, &sTemp[warp][0][0], kTmpStride, lane);
        store_16x16_tile(&sAi[rblk][cblk], kAiStride, r0, r1, -1.0f, lane);
      } else if (warp == 2u) {
        float4 q0, q1;
        matmul_16x16_tf32(q0, q1, &S.sAkk[48][16], kAiStride, &sAi[16][0], kAiStride, lane);
        store_16x16_tile(&sTemp[2][0][0], kTmpStride, q0, q1, 1.0f, lane);
      }
      asm volatile("bar.sync 1, 192;" ::: "memory");

      // Step 3.4: Warp 0 finishes Ai30 in ONE step!
      if (warp == 0u) {
        float4 p0, p1, q0, q1, s0, s1, r0, r1;
        matmul_16x16_tf32(s0, s1, &S.sAkk[48][32], kAiStride, &sAi[32][0], kAiStride, lane);
        load_16x16_tile(p0, p1, &sTemp[5][0][0], kTmpStride, lane);
        load_16x16_tile(q0, q1, &sTemp[2][0][0], kTmpStride, lane);
        p0 = float4{p0.x + q0.x + s0.x, p0.y + q0.y + s0.y, p0.z + q0.z + s0.z, p0.w + q0.w + s0.w};
        p1 = float4{p1.x + q1.x + s1.x, p1.y + q1.y + s1.y, p1.z + q1.z + s1.z, p1.w + q1.w + s1.w};
        store_16x16_tile(&sTemp[0][0][0], kTmpStride, p0, p1, 1.0f, lane);
        __syncwarp();
        matmul_16x16_tf32(r0, r1, &sAi[48][48], kAiStride, &sTemp[0][0][0], kTmpStride, lane);
        store_16x16_tile(&sAi[48][0], kAiStride, r0, r1, -1.0f, lane);
      }
    }
    __syncthreads();

    // Trigger PDL right before final coalesced A_beta stores of this CTA's last work item
    if (work + gridDim.x >= total_work && tid == 0u) {
      pdl_trigger_secondary();
    }

    // Step 3.5: Fused beta column scale + causal/tail mask -> coalesced uint4 global store of A_beta
    {
      const uint32_t c8 = (tid & 7u) * 8u;
#pragma unroll
      for (uint32_t rr = 0u; rr < 2u; ++rr) {
        const uint32_t r = r0_base + rr;
        alignas(16) __nv_bfloat162 out_p[4];
        if (r < C_act) {
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t col_a = c8 + 2u * i;
            const uint32_t col_b = col_a + 1u;
            const float va = (col_a <= r) ? (sAi[r][col_a] * S.sBeta[col_a]) : 0.0f;
            const float vb = (col_b <= r) ? (sAi[r][col_b] * S.sBeta[col_b]) : 0.0f;
            out_p[i] = __floats2bfloat162_rn(va, vb);
          }
        } else {
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            out_p[i] = __floats2bfloat162_rn(0.0f, 0.0f);
          }
        }
        *reinterpret_cast<uint4*>(&a_beta[aqk_base + r * kBT + c8]) = *reinterpret_cast<const uint4*>(out_p);
      }
    }
    __syncthreads();
  }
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
  alignas(16) float sGk[2][128];                    //  1,024 B (double-buffered -> zero trailing bar_sync!)
  alignas(16) float sGk_ckpt[128];                  //    512 B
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

struct StateParams {
  const __nv_bfloat16* k_raw;
  const __nv_bfloat16* raw_g;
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
  uint32_t H;
  uint32_t N;
  float lower_bound_f;
  int32_t use_lower_bound;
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

template <bool kBf16>
__device__ __forceinline__ void load_state_row_vec(
    float* dst32, const StateElemT* src_row, uint32_t sub32) {
  if constexpr (kBf16) {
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

template <bool kBf16>
__device__ __forceinline__ void store_state_row_vec(
    StateElemT* dst_row, const float* src32, uint32_t sub32) {
  if constexpr (kBf16) {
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
#endif  // LAOYAO_SM100_SPECIFIC_ARCH

template <bool kBf16>
__global__ void __launch_bounds__(384, 1) kda_state_tcgen05_kernel(
    const __grid_constant__ CUtensorMap tmap_ks,
    const __grid_constant__ CUtensorMap tmap_qs,
    const __grid_constant__ CUtensorMap tmap_kg,
    const __grid_constant__ CUtensorMap tmap_aqk,
    const __grid_constant__ CUtensorMap tmap_ab,
    const __grid_constant__ CUtensorMap tmap_v,
    StateParams p) {
#if LAOYAO_SM100_SPECIFIC_ARCH
  extern __shared__ __align__(128) uint8_t smem_raw[];
  StateSmem& S = *reinterpret_cast<StateSmem*>(smem_raw);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wg = tid >> 7;
  const uint32_t wg_tid = tid & 127u;

  // Overlap mbarrier init, tensormap prefetch, and TMEM allocation with Kernel 2's tail via PDL!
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
    prefetch_tensormap(&tmap_ks);
    prefetch_tensormap(&tmap_qs);
    prefetch_tensormap(&tmap_kg);
    prefetch_tensormap(&tmap_aqk);
    prefetch_tensormap(&tmap_ab);
    prefetch_tensormap(&tmap_v);
  }
  if (warp == 0u) {
    tcgen05_alloc(&S.s_taddr, 512u);
  }
  fence_barrier_init();
  __syncthreads();

  const uint32_t taddr = S.s_taddr;
  const uint32_t total_tiles = p.N * p.H;

  // Wait for Kernel 2 to complete all global memory writes before any reads
  pdl_wait_primary();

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

      for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t seq_id = tile / p.H;
        const SeqMeta sm = p.seq_meta[seq_id];
        const int32_t num_chunks = sm.num_chunks;
        if (num_chunks <= 0) continue;

        const CkptPlan cp = get_ckpt_plan(p, seq_id, sm.eos - sm.bos, num_chunks);

        for (int32_t lc = 0; lc < num_chunks; ++lc) {
          const uint32_t st = g_chunk & 1u;
          const uint32_t tma_par = (g_chunk >> 1) & 1u;
          const uint32_t p1 = g_chunk & 1u;
          const uint32_t o_buf = g_chunk & 1u;
          const uint32_t o_tcol = 352u + 64u * o_buf;
          const bool is_mid_ckpt = cp.has_mid && (lc == cp.ckpt_chunk);

          // Wait for chunk's TMA inputs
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

          // Critical-spine-first order: fire MMA3 (NV^T) BEFORE MMA4 (OI^T)!
          // MMA4 then runs 100% hidden behind Readout WG's NV^T -> NV_bf16 drain!
          mbar_wait_parity(&S.mbar_sbf16_ready, p1);
          mbar_wait_parity(&S.mbar_sw_ready, p1);
          tcgen05_fence_after_thread_sync();

          // MMA3: NV^T [256, 320) += S_bf16 (TMEM [128,192)) @ (-W^T) (MN-major)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(w_base + k16 * 2048u, 16384u, 1024u);
            tcgen05_mma_f16_ts(taddr + 256u, taddr + 128u + k16 * 8u, db, idesc_k_mn_64, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma3_done);

          // MMA4: OI^T [o_tcol] = S_bf16 @ QS^T (runs in shadow of Readout WG draining NV^T!)
          if (g_chunk >= 2u) {
            mbar_wait_parity(&S.mbar_o_free[o_buf], ((g_chunk - 2u) >> 1) & 1u);
            tcgen05_fence_after_thread_sync();
          }
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
            const uint64_t db = make_mma_smem_desc(qs_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
            tcgen05_mma_f16_ts(taddr + o_tcol, taddr + 128u + k16 * 8u, db, idesc_k_k, k16 ? 1u : 0u);
          }

          // Wait NV_bf16 ready in TMEM [320, 352) + S_dec ready in TMEM [0, 128)
          mbar_wait_parity(&S.mbar_nv_ready, p1);
          mbar_wait_parity(&S.mbar_sdec_ready, p1);
          tcgen05_fence_after_thread_sync();

          // Optional mid-chunk checkpoint MMA before decaying S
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

          // MMA6: S [0, 128) += NV_bf16 (TMEM [320, 352)) @ KG^T (MN-major)
#pragma unroll
          for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
            const uint64_t db = make_mma_smem_desc(kg_base + k16 * 2048u, 8192u, 1024u);
            tcgen05_mma_f16_ts(taddr, taddr + 320u + k16 * 8u, db, idesc_k_mn_128, 1u);
          }
          tcgen05_commit_arrive(&S.mbar_mma6_done);

          // MMA5: O^T [o_tcol] += NV_bf16 @ A_qk^T (releases TMA stage ASAP for max DRAM prefetch window!)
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
    }
  }
  // =========================================================================
  // ROLE 2: Warp 1 — 2-Stage TMA Input Producer
  // =========================================================================
  else if (warp == 1u) {
    if (elect_one_lane()) {
      constexpr uint32_t kStageTxBytes = 10u * 8192u;  // 80 KiB per chunk
      uint32_t g_chunk = 0u;

      for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t seq_id = tile / p.H;
        const uint32_t h = tile % p.H;
        const SeqMeta sm = p.seq_meta[seq_id];
        const int32_t num_chunks = sm.num_chunks;
        if (num_chunks <= 0) continue;

        for (int32_t lc = 0; lc < num_chunks; ++lc) {
          const uint32_t st = g_chunk & 1u;
          if (g_chunk >= 2u) {
            mbar_wait_parity(&S.mbar_tma_empty[st], ((g_chunk - 2u) >> 1) & 1u);
          }
          const int32_t gc = sm.chunk_base + lc;
          const int32_t row_y = (gc * int32_t(p.H) + int32_t(h)) * int32_t(kBT);
          const int32_t tok_start = sm.bos + lc * int32_t(kBT);

          mbar_arrive_expect_tx(&S.mbar_tma_full[st], kStageTxBytes);
          tma_load_2d(to_shared(&S.sKS[st][0][0][0]), &tmap_ks, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKS[st][1][0][0]), &tmap_ks, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sQS[st][0][0][0]), &tmap_qs, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sQS[st][1][0][0]), &tmap_qs, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][0][0][0]), &tmap_kg, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sKG[st][1][0][0]), &tmap_kg, 64, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sAb[st][0][0]), &tmap_ab, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_2d(to_shared(&S.sAqk[st][0][0]), &tmap_aqk, 0, row_y, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][0][0][0]), &tmap_v, 0, int32_t(h), tok_start, &S.mbar_tma_full[st]);
          tma_load_3d(to_shared(&S.sV[st][1][0][0]), &tmap_v, 64, int32_t(h), tok_start, &S.mbar_tma_full[st]);

          ++g_chunk;
        }
      }
    }
  }
  // =========================================================================
  // ROLE 3: Warps 2-3 (64 threads) — Asynchronous O Global-Store Pipeline
  // =========================================================================
  else if (warp == 2u || warp == 3u) {
    const uint32_t stid = tid - 64u;       // 0..63
    const uint32_t row_in_4 = stid >> 4;   // 0..3
    const uint32_t col8 = (stid & 15u) * 8u;
    uint32_t g_chunk = 0u;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      const uint32_t seq_id = tile / p.H;
      const uint32_t h = tile % p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      const int32_t num_chunks = sm.num_chunks;
      if (num_chunks <= 0) continue;

      for (int32_t lc = 0; lc < num_chunks; ++lc) {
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
    const uint32_t v = wg_tid;  // 0..127 (each thread owns row v of S[V=128, K=128]!)
    const uint32_t lane_hi = uint32_t((warp & 3u) * 32u) << 16;
    uint32_t g_chunk = 0u;
    uint32_t ckpt_par = 0u;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      const uint32_t seq_id = tile / p.H;
      const uint32_t h = tile % p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      const int32_t num_chunks = sm.num_chunks;
      const int32_t in_slot = p.in_state_indices[seq_id];
      const int32_t out_slot = p.out_state_indices[seq_id];
      const bool use_init = (in_slot > 0) && (p.use_has_init == 0 || p.has_initial_state[seq_id] != 0);

      // Zero-length sequence: handle COW copy or zero-init directly, skip TMEM
      if (num_chunks <= 0) {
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
        continue;
      }

      const CkptPlan cp = get_ckpt_plan(p, seq_id, sm.eos - sm.bos, num_chunks);
      const StateElemT* in_row =
          use_init ? (p.ssm_state + int64_t(in_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128) : nullptr;

      for (int32_t lc = 0; lc < num_chunks; ++lc) {
        const uint32_t p1 = g_chunk & 1u;
        const int32_t gc = sm.chunk_base + lc;
        const bool is_mid_ckpt = cp.has_mid && (lc == cp.ckpt_chunk);
        const bool store_prev_bnd_ckpt = cp.has_bnd && (lc > 0) && ((lc - 1) == cp.ckpt_chunk);

        // Preload this chunk's gk_last_exp[gc, h, 0..127] into double-buffered sGk[p1]
        S.sGk[p1][v] = p.gk_last_exp[(static_cast<size_t>(gc) * p.H + h) * kHeadDim + v];
        bar_sync(4u, 128u);

        if (lc == 0) {
          // Sequence start: load initial state (or zero) -> S_bf16 [128,192) & decayed/raw S [0,128)
#pragma unroll
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            float sr[32];
            if (use_init) {
              load_state_row_vec<kBf16>(sr, in_row, sub);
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
                s_out[j] = __float_as_uint(sr[j] * S.sGk[p1][sub * 32u + j]);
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
          // Wait previous chunk's MMA6 -> 1-pass x64 TMEM read -> signal S_bf16 BEFORE decaying half=1!
          mbar_wait_parity(&S.mbar_mma6_done, (g_chunk - 1u) & 1u);
          tcgen05_fence_after_thread_sync();

          StateElemT* ckpt_row =
              store_prev_bnd_ckpt
                  ? (p.ssm_state + int64_t(cp.ckpt_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                  : nullptr;

          auto decay_64_vec4 = [&](uint32_t* raw, uint32_t base_k) {
            const float4* g4 = reinterpret_cast<const float4*>(&S.sGk[p1][base_k]);
#pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
              const float4 g = g4[q];
              raw[q * 4u + 0u] = __float_as_uint(__uint_as_float(raw[q * 4u + 0u]) * g.x);
              raw[q * 4u + 1u] = __float_as_uint(__uint_as_float(raw[q * 4u + 1u]) * g.y);
              raw[q * 4u + 2u] = __float_as_uint(__uint_as_float(raw[q * 4u + 2u]) * g.z);
              raw[q * 4u + 3u] = __float_as_uint(__uint_as_float(raw[q * 4u + 3u]) * g.w);
            }
          };

          // Half 0: ld S[0..63] -> st S_bf16[0..31] + st S_dec[0..63]
          {
            uint32_t raw[64];
            tcgen05_ld_32x32b_x64(taddr + lane_hi, raw);
            tcgen05_wait_ld();
            if (__builtin_expect(store_prev_bnd_ckpt, 0)) {
              store_state_row_vec<kBf16>(ckpt_row, reinterpret_cast<const float*>(raw), 0u);
              store_state_row_vec<kBf16>(ckpt_row, reinterpret_cast<const float*>(raw + 32u), 1u);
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

          // Half 1: ld S[64..127] -> st S_bf16[32..63] -> UNBLOCK MMA3 IMMEDIATELY -> decay S[64..127] behind MMA3!
          {
            uint32_t raw[64];
            tcgen05_ld_32x32b_x64(taddr + lane_hi + 64u, raw);
            tcgen05_wait_ld();
            if (__builtin_expect(store_prev_bnd_ckpt, 0)) {
              store_state_row_vec<kBf16>(ckpt_row, reinterpret_cast<const float*>(raw), 2u);
              store_state_row_vec<kBf16>(ckpt_row, reinterpret_cast<const float*>(raw + 32u), 3u);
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

        // Rare mid-chunk checkpoint hook (runs at most once per sequence)
        if (__builtin_expect(is_mid_ckpt, 0)) {
          // Wait MMA3 done so sW (16 KiB) is free to hold sKG_ckpt[2][64][64] (SWZ128 MN-major)
          mbar_wait_parity(&S.mbar_mma3_done, p1);

          const uint32_t d = v;  // 0..127
          const int64_t tok0 = int64_t(sm.bos) + int64_t(lc) * int64_t(kBT);
          const float exp_a = expf(p.a_log[h]);
          const float neg_exp_a_log2e = -exp_a * kLog2E;
          const float lb_log2e = p.lower_bound_f * kLog2E;
          const float db = p.dt_bias[static_cast<size_t>(h) * kHeadDim + d];
          const uint32_t r_lim = static_cast<uint32_t>(cp.ckpt_rem);

          // Pass 1: total log2 gate mass up to ckpt_rem
          float gamma_last = 0.0f;
          for (uint32_t j = 0u; j < r_lim; ++j) {
            const float rg = __bfloat162float(p.raw_g[(static_cast<size_t>(tok0 + j) * p.H + h) * kHeadDim + d]);
            gamma_last += eval_gate_log2(rg, db, neg_exp_a_log2e, lb_log2e, p.use_lower_bound);
          }
          S.sGk_ckpt[d] = fast_exp2f(gamma_last);

          // Pass 2: compute L2-normalized k * exp2(gamma_last - gamma_j) into sW (as 2 SWZ128 atoms)
          __nv_bfloat16* sKG_ckpt = &S.sW[0][0];
          const uint32_t atom = d >> 6;
          const uint32_t col = d & 63u;
          const uint32_t warp_in_wg = warp & 3u;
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
              const float rg = __bfloat162float(p.raw_g[toff]);
              acc_g += eval_gate_log2(rg, db, neg_exp_a_log2e, lb_log2e, p.use_lower_bound);
              out_val = __float2bfloat16((kv * rk) * fast_exp2f(gamma_last - acc_g));
              bar_sync(4u, 128u);
            }
            sKG_ckpt[atom * 4096u + j * 64u + col_swz] = out_val;
          }
          fence_proxy_async_shared();
          mbar_arrive(&S.mbar_ckpt_kg_ready);

          // Wait D_ckpt [192, 320) from MMA_CKPT -> store S_ckpt and decay S [0, 128) for MMA6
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
              s0_raw[j] = __float_as_uint(s0 * S.sGk[p1][sub * 32u + j]);
            }
            store_state_row_vec<kBf16>(ckpt_row, reinterpret_cast<const float*>(d_raw), sub);
            tcgen05_st_32x32b_x32(taddr + lane_hi + sub * 32u, s0_raw);
          }
          tcgen05_wait_st();
          tcgen05_fence_before_thread_sync();
          mbar_arrive(&S.mbar_ckpt_sdec_ready);
          ++ckpt_par;
        }

        ++g_chunk;
      }

      // Finalize sequence: wait last chunk's MMA6 -> store final state (and end-of-seq ckpt if requested)
      mbar_wait_parity(&S.mbar_mma6_done, (g_chunk - 1u) & 1u);
      tcgen05_fence_after_thread_sync();

      const bool write_final = (out_slot > 0);
      const bool write_end_ckpt = cp.has_bnd && (cp.ckpt_chunk == num_chunks - 1);
      if (write_final || write_end_ckpt) {
        StateElemT* out_row =
            write_final ? (p.ssm_state + int64_t(out_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                        : nullptr;
        StateElemT* ckpt_row =
            write_end_ckpt
                ? (p.ssm_state + int64_t(cp.ckpt_slot) * p.state_stride_slot + (int64_t(h) * 128 + v) * 128)
                : nullptr;
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
          uint32_t raw[32];
          tcgen05_ld_32x32b_x32(taddr + lane_hi + sub * 32u, raw);
          tcgen05_wait_ld();
          float sr[32];
#pragma unroll
          for (uint32_t j = 0u; j < 32u; ++j) sr[j] = __uint_as_float(raw[j]);
          if (write_end_ckpt && (!write_final || cp.ckpt_slot != out_slot)) {
            store_state_row_vec<kBf16>(ckpt_row, sr, sub);
          }
          if (write_final) {
            store_state_row_vec<kBf16>(out_row, sr, sub);
          }
        }
      }
    }
  }
  // =========================================================================
  // ROLE 5: WG2 (Warps 8-11, 128 threads) — Readout WG (Software-Pipelined W^T, O^T(prev), NV^T)
  //   Draining O^T(g_chunk - 1) right after W^T(g_chunk) hides the entire O transpose behind MMA3!
  // =========================================================================
  else if (wg == 2u) {
    const uint32_t row = wg_tid;  // 0..127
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

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      const uint32_t seq_id = tile / p.H;
      const SeqMeta sm = p.seq_meta[seq_id];
      const int32_t num_chunks = sm.num_chunks;
      if (num_chunks <= 0) continue;

      for (int32_t lc = 0; lc < num_chunks; ++lc) {
        const uint32_t p1 = g_chunk & 1u;

        // 1. Drain W^T [192, 256) IMMEDIATELY on MMA1 completion -> SWZ128 sW[128][64]
        mbar_wait_parity(&S.mbar_mma1_done, p1);
        tcgen05_fence_after_thread_sync();
        {
          uint32_t raw[64];
          tcgen05_ld_32x32b_x64(taddr + lane_hi + 192u, raw);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t c8 = 0u; c8 < 8u; ++c8) {
            alignas(16) __nv_bfloat162 p2[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
              const float a = -__uint_as_float(raw[c8 * 8u + 2u * j]);
              const float b = -__uint_as_float(raw[c8 * 8u + 2u * j + 1u]);
              p2[j] = __floats2bfloat162_rn(a, b);
            }
            const uint32_t phys_c8 = (c8 ^ (row & 7u)) << 3;
            *reinterpret_cast<uint4*>(&S.sW[row][phys_c8]) = *reinterpret_cast<const uint4*>(p2);
          }
        }
        fence_proxy_async_shared();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&S.mbar_sw_ready);

        // 2. Drain previous chunk's O^T(g_chunk - 1) in the shadow of MMA3(g_chunk)!
        if (g_chunk > 0u) {
          drain_o_chunk(g_chunk - 1u);
        }

        // 3. Drain NV^T [256, 320) in one x64 ld -> pack bf16x2 -> one x32 st to TMEM NV_bf16 [320, 352)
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

    // Epilogue: drain the final chunk's O^T
    if (g_chunk > 0u) {
      drain_o_chunk(g_chunk - 1u);
    }
  }

  // Wait for all warpgroups and MMAs to finish before releasing TMEM
  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(taddr, 512u);
    tcgen05_relinquish();
  }
#endif  // LAOYAO_SM100_SPECIFIC_ARCH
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
      kda_intra_inv_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_intra_inv_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(IntraSmem))));
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kda_state_tcgen05_kernel<kStateBf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(StateSmem))));
  if (dev_id >= 0 && static_cast<uint32_t>(dev_id) < kMaxCachedDevices) {
    configured[dev_id].store(true, std::memory_order_release);
  }
}

inline CUtensorMap make_tma_2d_bf16_sw128(
    void* ptr, uint64_t cols, uint64_t rows, uint32_t box_cols, uint32_t box_rows) {
  CUtensorMap tmap{};
  cuuint64_t gdim[2] = {cols, rows};
  cuuint64_t gstr[1] = {cols * sizeof(__nv_bfloat16)};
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
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS) << "cuTensorMapEncodeTiled 2D failed: " << int(res);
  return tmap;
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
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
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
    tvm::ffi::TensorView raw_g,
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
    int32_t use_has_init,
    int32_t has_checkpoints) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  TVM_FFI_ICHECK_EQ(q.ndim(), 3);
  TVM_FFI_ICHECK_EQ(k.ndim(), 3);
  TVM_FFI_ICHECK_EQ(v.ndim(), 3);
  TVM_FFI_ICHECK_EQ(raw_g.ndim(), 3);
  TVM_FFI_ICHECK_EQ(raw_beta.ndim(), 2);
  TVM_FFI_ICHECK_EQ(a_log.ndim(), 1);
  TVM_FFI_ICHECK(dt_bias.ndim() == 2 || dt_bias.ndim() == 1);
  TVM_FFI_ICHECK_EQ(ssm_state.ndim(), 4);
  TVM_FFI_ICHECK_EQ(cu_seqlens.ndim(), 1);
  TVM_FFI_ICHECK_EQ(in_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out_state_indices.ndim(), 1);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(workspace_u8.ndim(), 1);

  TVM_FFI_ICHECK(is_bf16(q) && is_bf16(k) && is_bf16(v) && is_bf16(raw_g) && is_bf16(raw_beta) && is_bf16(out));
  TVM_FFI_ICHECK(is_f32(a_log) && is_f32(dt_bias));
  if constexpr (kStateBf16) {
    TVM_FFI_ICHECK(is_bf16(ssm_state));
  } else {
    TVM_FFI_ICHECK(is_f32(ssm_state));
  }
  TVM_FFI_ICHECK(is_i32(cu_seqlens) && is_i32(in_state_indices) && is_i32(out_state_indices));
  TVM_FFI_ICHECK(is_u8(workspace_u8));

  TVM_FFI_ICHECK(q.IsContiguous() && k.IsContiguous() && v.IsContiguous() && raw_g.IsContiguous() && out.IsContiguous());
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
  TVM_FFI_ICHECK(raw_g.size(0) == T64 && raw_g.size(1) == H64 && raw_g.size(2) == int64_t(kHeadDim));
  TVM_FFI_ICHECK(raw_beta.size(0) == T64 && raw_beta.size(1) == H64);
  TVM_FFI_ICHECK(out.size(0) == T64 && out.size(1) == H64 && out.size(2) == int64_t(kHeadDim));
  TVM_FFI_ICHECK_EQ(a_log.size(0), H64);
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
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(raw_g.data_ptr()) & 15u, 0u);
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

  ensure_smem_configured(dev_id);
  const uint32_t num_sms = get_sm_count_cached(dev_id);

  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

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
        N));
  }

  // 2. Fused Prologue + BC=16 Intra + Block Inverse
  {
    const uint64_t max_work = ws.max_chunks * uint64_t(H);
    const uint32_t max_persistent = num_sms * 2u;
    const uint32_t intra_grid = static_cast<uint32_t>(max_work < max_persistent ? max_work : max_persistent);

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

    auto launch_intra = [&](auto bounded_tag) {
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
          &cfg,
          kda_intra_inv_kernel<decltype(bounded_tag)::value>,
          static_cast<const __nv_bfloat16*>(q.data_ptr()),
          static_cast<const __nv_bfloat16*>(k.data_ptr()),
          static_cast<const __nv_bfloat16*>(raw_g.data_ptr()),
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
          scale_f,
          lb_f,
          use_lower_bound));
    };
    if (bounded_diag) {
      launch_intra(std::true_type{});
    } else {
      launch_intra(std::false_type{});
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
    sp.raw_g = static_cast<const __nv_bfloat16*>(raw_g.data_ptr());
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
    sp.H = H;
    sp.N = N;
    sp.lower_bound_f = static_cast<float>(lower_bound);
    sp.use_lower_bound = use_lower_bound;
    sp.use_has_init = use_has_init;
    sp.has_checkpoints = has_checkpoints;

    const uint64_t total_tiles = uint64_t(N) * uint64_t(H);
    const uint32_t state_grid = static_cast<uint32_t>(total_tiles < num_sms ? total_tiles : num_sms);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(state_grid, 1u, 1u);
    cfg.blockDim = dim3(384u, 1u, 1u);
    cfg.dynamicSmemBytes = sizeof(StateSmem);
    cfg.stream = stream;
    cfg.attrs = &pdl_attr;
    cfg.numAttrs = 1;

    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
        &cfg,
        kda_state_tcgen05_kernel<kStateBf16>,
        tmap_ks,
        tmap_qs,
        tmap_kg,
        tmap_aqk,
        tmap_ab,
        tmap_v,
        sp));
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunKdaChunkPrefill);
