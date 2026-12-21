// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Dense MLA Forward
// (`dense_mla_fwd`, supporting short-context dense MLA & DSpark-5 `non_causal_multi_token_decode`):
//
// Compile-time KV format specialization:
//   - LAOYAO_DENSE_MLA_KV_FP8 == 1 : Plain FP8 E4M3FN paged KV cache (576B/tok)
//       * FP8 Q (`q_is_fp8 == 1`): 3D TMA SW128 + full double-buffered TMEM S[2]/P[2] +
//         native SM103 `tcgen05.mma.kind::f8f6f4` FP8 QK overlapped 100% with 1-inst
//         `cvt.rn.bf16x2.e4m3x2` V_half dequant & WG0 Softmax + `tcgen05.mma.kind::f16` BF16 PV!
//       * BF16 Q (`q_is_fp8 == 0`): 2-WG warp-specialized 2-stage 1D TMA + 1-inst
//         `cvt.rn.bf16x2.e4m3x2` dequant (256-thread cooperative V_half) +
//         `tcgen05.mma.kind::f16` QK/PV + delayed-rescale softmax!
//   - LAOYAO_DENSE_MLA_KV_FP8 == 0 : BF16 paged KV cache (1152B/tok)
//       * 2-stage 3D TMA SW128 straight into SMEM (zero dequant, zero copy!) +
//         `tcgen05.mma.kind::f16` M=128 QK/PV + delayed-rescale softmax!
//
// Supports:
//   - Arbitrary dynamic B >= 0, Q >= 0, H >= 1 (native H=96 with zero external padding),
//     arbitrary block_size >= 1 (3D TMA SW128 for block_size % 8 == 0; direct SW128 cp.async
//     for arbitrary non-multiple-of-8 block_size), arbitrary 16B-aligned `block_stride_bytes`.
//   - Causal (`k < max(seq_lens[b] - Q + 1 + q_idx, 0)`) AND Non-Causal (`k < seq_lens[b]`).
//   - Single-wave-capped Split-KV + PDL Stage 2 reduction.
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

#ifndef LAOYAO_DENSE_MLA_KV_FP8
#error "LAOYAO_DENSE_MLA_KV_FP8 must be defined (0 for bf16, 1 for fp8_e4m3)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr bool kKvFp8 = (LAOYAO_DENSE_MLA_KV_FP8 != 0);

constexpr uint32_t kDimTotal = 576u;
constexpr uint32_t kDimV = 512u;
constexpr uint32_t kKvRowBytes = kKvFp8 ? 576u : 1152u;
constexpr uint32_t kBM = 128u;
constexpr uint32_t kBN = 64u;
constexpr uint32_t kNumThreads = 320u;  // 10 warps: WG0 (4w math) + WG1 (4w deq/fill) + w8 (TMA) + w9 (MMA)
constexpr uint32_t kMaxSplits = 64u;
constexpr uint32_t kMaxCachedDevices = 64u;

constexpr uint32_t kTmemCols = 512u;
// BF16 QK/PV TMEM map (512 cols)
constexpr uint32_t kTmemO = 0u;
constexpr uint32_t kTmemS = 256u;
constexpr uint32_t kTmemP = 320u;
constexpr uint32_t kTmemQa = 352u;
constexpr uint32_t kTmemQpe = 480u;
#if LAOYAO_DENSE_MLA_KV_FP8 != 0
// FP8 QK + BF16 PV double-buffered TMEM map (448 / 512 cols)
constexpr uint32_t kTmemS0 = 256u;
constexpr uint32_t kTmemS1 = 320u;
constexpr uint32_t kTmemP0 = 384u;
constexpr uint32_t kTmemP1 = 416u;
#endif

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kRescaleDeltaLog2 = 8.0f;

struct DenseMlaParams {
  const uint8_t* q_bytes;        // BF16 or E4M3FN byte pointer
  const uint8_t* kv_cache;       // Raw byte pointer to paged KV pool
  const int32_t* block_table;    // [B, max_blocks_per_req]
  const int32_t* seq_lens;       // [B]
  const float* q_scale;          // nullptr when unused
  const float* k_scale;          // nullptr when unused
  __nv_bfloat16* out;            // [B, Q, H, 512]
  float* out_lse;                // [B, Q, H] or nullptr
  float* partial_o;              // [B * Q * H, num_splits, 512] FP32 when num_splits > 1
  float* partial_lse;            // [B * Q * H, num_splits] FP32 when num_splits > 1

  int64_t q_req_stride_bytes;
  int64_t q_tok_stride_bytes;
  int64_t q_head_stride_bytes;
  int64_t bt_req_stride;
  int64_t out_req_stride;
  int64_t out_tok_stride;
  int64_t out_head_stride;
  int64_t lse_req_stride;
  int64_t lse_tok_stride;
  int64_t lse_head_stride;
  int64_t block_stride_bytes;

  uint32_t B;
  uint32_t Q;
  uint32_t H;
  uint32_t max_blocks_per_req;
  uint32_t block_size;
  int32_t block_size_shift;  // >= 0 if power-of-2, else -1
  uint32_t block_size_mask;
  uint32_t tma_rows;         // 64/32/16/8 when 3D TMA active, 0 for general cp.async fallback
  uint32_t num_splits;
  uint32_t num_m_tiles;
  float sm_scale_log2;
  uint8_t q_is_fp8;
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
// SM100 / SM103 Inline PTX & tcgen05 Primitives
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
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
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

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

[[maybe_unused]] __device__ __forceinline__ void bulk_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      ::"r"(to_shared(smem_dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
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
      : "r"(taddr)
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

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_f8f6f4_ss(
    uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
      "}"
      ::"r"(d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c) : "memory");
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

[[maybe_unused]] __device__ __forceinline__ constexpr uint32_t make_mma_inst_desc_e4m3(
    uint32_t M, uint32_t N, Major a_major, Major b_major) {
  return (1u << 4) | (0u << 7) | (0u << 10) |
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

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_exact(uint16_t fp8x2) {
  uint32_t out;
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(fp8x2));
#else
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
  float lo, hi;
  asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(static_cast<uint16_t>(h2 & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(static_cast<uint16_t>(h2 >> 16)));
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
#endif
  return out;
}

__device__ __forceinline__ uint4 fp8x8_to_bf16x8_exact(uint2 fp8_8) {
  return make_uint4(
      fp8x2_to_bf16x2_exact(static_cast<uint16_t>(fp8_8.x & 0xFFFFu)),
      fp8x2_to_bf16x2_exact(static_cast<uint16_t>(fp8_8.x >> 16)),
      fp8x2_to_bf16x2_exact(static_cast<uint16_t>(fp8_8.y & 0xFFFFu)),
      fp8x2_to_bf16x2_exact(static_cast<uint16_t>(fp8_8.y >> 16)));
}

__device__ __forceinline__ bool resolve_paged_kv_row(
    const DenseMlaParams& p,
    const int32_t* bt_row,
    uint32_t k_pos,
    uint32_t cta_kv_end,
    int64_t& out_row_byte_off) {
  if (k_pos >= cta_kv_end) {
    out_row_byte_off = 0;
    return false;
  }
  uint32_t logical_blk, tok_off;
  if (p.block_size_shift >= 0) {
    logical_blk = k_pos >> p.block_size_shift;
    tok_off = k_pos & p.block_size_mask;
  } else {
    logical_blk = k_pos / p.block_size;
    tok_off = k_pos - logical_blk * p.block_size;
  }
  if (logical_blk >= p.max_blocks_per_req) {
    out_row_byte_off = 0;
    return false;
  }
  const int32_t phys_blk = __ldg(bt_row + logical_blk);
  if (phys_blk < 0) {
    out_row_byte_off = 0;
    return false;
  }
  out_row_byte_off =
      int64_t(phys_blk) * p.block_stride_bytes + int64_t(tok_off) * int64_t(kKvRowBytes);
  return true;
}

// Shared coalesced epilogue helper for all Dense MLA SM103 tcgen05 kernels
__device__ __forceinline__ void dense_mla_epilogue(
    const DenseMlaParams& p,
    uint4* stage64k,
    uint32_t tmem_base,
    uint32_t lane_hi,
    uint32_t tid,
    uint32_t b,
    uint32_t m_start,
    uint32_t m_valid,
    uint32_t m_total,
    uint32_t v_half,
    uint32_t split_id,
    uint32_t nonempty_cnt,
    float m_run,
    float l_run,
    float ks) {
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const bool valid_out = (nonempty_cnt > 0u) && (l_run > 0.0f) && (m_run > -INFINITY);
  const float inv_l = valid_out ? (ks / l_run) : 0.0f;
  const float lse_e = valid_out ? ((m_run + log2f(l_run)) * kLn2) : -INFINITY;
  const float2 inv_l2 = make_float2(inv_l, inv_l);
  const uint32_t d_off_v = v_half * 256u;

  if (p.num_splits == 1u) {
    if (nonempty_cnt > 0u) {
#pragma unroll
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        uint32_t o_buf[64];
        tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
        tcgen05_wait_ld();
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
          const uint32_t j = v * 8u;
          const float2 f0 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2);
          const float2 f1 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2);
          const float2 f2 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 4u]), __uint_as_float(o_buf[j + 5u])), inv_l2);
          const float2 f3 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 6u]), __uint_as_float(o_buf[j + 7u])), inv_l2);
          const uint32_t col_v = sub * 8u + v;
          stage64k[tid * 32u + (col_v ^ (tid & 31u))] = make_uint4(
              pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y),
              pack_bf16x2(f2.x, f2.y), pack_bf16x2(f3.x, f3.y));
        }
      }
      bar_sync(2u, 128u);
      const uint32_t total_vec = m_valid * 32u;
      for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        *reinterpret_cast<uint4*>(
            p.out + int64_t(b) * p.out_req_stride + int64_t(qi) * p.out_tok_stride +
            int64_t(hi) * p.out_head_stride + d_off_v + v * 8u) =
            stage64k[r * 32u + (v ^ (r & 31u))];
      }
    } else {
      const uint32_t total_vec = m_valid * 32u;
      for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        *reinterpret_cast<uint4*>(
            p.out + int64_t(b) * p.out_req_stride + int64_t(qi) * p.out_tok_stride +
            int64_t(hi) * p.out_head_stride + d_off_v + v * 8u) = zero4;
      }
    }
    if (v_half == 0u && p.out_lse != nullptr && tid < m_valid) {
      const uint32_t mg = m_start + tid;
      const uint32_t qi = mg / p.H;
      const uint32_t hi = mg - qi * p.H;
      p.out_lse[int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
                int64_t(hi) * p.lse_head_stride] = lse_e;
    }
  } else {
    if (nonempty_cnt > 0u) {
#pragma unroll
      for (uint32_t chunk128 = 0u; chunk128 < 2u; ++chunk128) {
#pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
          uint32_t o_buf[64];
          tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + (chunk128 * 2u + sub) * 64u, o_buf);
          tcgen05_wait_ld();
#pragma unroll
          for (uint32_t v = 0u; v < 16u; ++v) {
            const uint32_t j = v * 4u;
            const float2 f0 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 0u]), __uint_as_float(o_buf[j + 1u])), inv_l2);
            const float2 f1 = mul_f32x2(make_float2(__uint_as_float(o_buf[j + 2u]), __uint_as_float(o_buf[j + 3u])), inv_l2);
            const uint32_t col_v = sub * 16u + v;
            stage64k[tid * 32u + (col_v ^ (tid & 31u))] = make_uint4(
                __float_as_uint(f0.x), __float_as_uint(f0.y),
                __float_as_uint(f1.x), __float_as_uint(f1.y));
          }
        }
        bar_sync(2u, 128u);
        const uint32_t total_vec = m_valid * 32u;
        const uint32_t d_chunk = d_off_v + chunk128 * 128u;
        for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
          const uint32_t r = idx >> 5;
          const uint32_t v = idx & 31u;
          const int64_t bqh = int64_t(b) * int64_t(m_total) + int64_t(m_start + r);
          float* po = p.partial_o +
                      (bqh * int64_t(p.num_splits) + int64_t(split_id)) * int64_t(kDimV) +
                      d_chunk + v * 4u;
          *reinterpret_cast<uint4*>(po) = stage64k[r * 32u + (v ^ (r & 31u))];
        }
        if (chunk128 == 0u) bar_sync(2u, 128u);
      }
    }
    if (v_half == 0u && tid < m_valid) {
      const int64_t bqh = int64_t(b) * int64_t(m_total) + int64_t(m_start + tid);
      p.partial_lse[bqh * int64_t(p.num_splits) + int64_t(split_id)] = lse_e;
    }
  }
}

__device__ __forceinline__ void dense_mla_empty_exit(
    const DenseMlaParams& p,
    uint32_t tid,
    uint32_t b,
    uint32_t m_start,
    uint32_t m_valid,
    uint32_t m_total,
    uint32_t v_half,
    uint32_t split_id) {
  if (p.num_splits == 1u) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t d_off_v = v_half * 256u;
    const uint32_t total_vec = m_valid * 32u;
    for (uint32_t idx = tid; idx < total_vec; idx += kNumThreads) {
      const uint32_t r = idx >> 5;
      const uint32_t v = idx & 31u;
      const uint32_t mg = m_start + r;
      const uint32_t qi = mg / p.H;
      const uint32_t hi = mg - qi * p.H;
      *reinterpret_cast<uint4*>(
          p.out + int64_t(b) * p.out_req_stride + int64_t(qi) * p.out_tok_stride +
          int64_t(hi) * p.out_head_stride + d_off_v + v * 8u) = zero4;
    }
    if (v_half == 0u && p.out_lse != nullptr && tid < m_valid) {
      const uint32_t mg = m_start + tid;
      const uint32_t qi = mg / p.H;
      const uint32_t hi = mg - qi * p.H;
      p.out_lse[int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
                int64_t(hi) * p.lse_head_stride] = -INFINITY;
    }
  } else if (v_half == 0u) {
    if (tid < m_valid) {
      const int64_t bqh = int64_t(b) * int64_t(m_total) + int64_t(m_start + tid);
      p.partial_lse[bqh * int64_t(p.num_splits) + int64_t(split_id)] = -INFINITY;
    }
  }
}

#endif  // __CUDA_ARCH__ >= 1000

// ===========================================================================
// SPECIALIZATION 1: FP8 KV (`LAOYAO_DENSE_MLA_KV_FP8 == 1`)
// ===========================================================================
#if LAOYAO_DENSE_MLA_KV_FP8 != 0

// ---- Kernel 1A: FP8 Q + FP8 KV (3D TMA SW128 + full double-buffered FP8 QK / BF16 PV!) ----
struct alignas(1024) DenseMlaFp8QFp8KvSmem {
  alignas(1024) uint4 q_fp8[5][128][8];      // 81,920 B (5 SW128 atoms; reused as 64K epilogue stage)
  alignas(1024) uint4 k_fp8[2][5][64][8];    // 81,920 B (2-stage 3D TMA SW128)
  alignas(1024) uint4 v_bf16[2][4][64][8];   // 65,536 B (2-stage V_half BF16 SW128)
  alignas(16) uint32_t valid_mask[2][2];     //     16 B
  alignas(8) uint64_t mbar_kv_full[2];       //     16 B
  alignas(8) uint64_t mbar_k_free[2];        //     16 B (Warp 9 QK + WG1 V-deq finished k_fp8[st])
  alignas(8) uint64_t mbar_v_ready[2];       //     16 B (WG1 finished v_bf16[st])
  alignas(8) uint64_t mbar_v_free[2];        //     16 B (Warp 9 PV finished v_bf16[st])
  alignas(8) uint64_t mbar_q_ready;          //      8 B
  alignas(8) uint64_t mbar_qk_done[2];       //     16 B (S[st] ready)
  alignas(8) uint64_t mbar_s_free[2];        //     16 B (WG0 finished reading S[st])
  alignas(8) uint64_t mbar_p_ready[2];       //     16 B (P[st] ready)
  alignas(8) uint64_t mbar_pv_done[2];       //     16 B (PV[st] finished writing O)
  uint32_t tmem_addr;                        //      4 B
};
static_assert(sizeof(DenseMlaFp8QFp8KvSmem) <= 227u * 1024u, "FP8Q/FP8KV SMEM exceeds 227 KiB");

template <bool kCausal>
__global__ __launch_bounds__(kNumThreads, 1) void dense_mla_fp8q_fp8kv_kernel(
    __grid_constant__ const CUtensorMap kv_tmap, DenseMlaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<DenseMlaFp8QFp8KvSmem*>(smem_raw);

  const uint32_t v_half = blockIdx.x & 1u;
  const uint32_t bm_block = blockIdx.x >> 1;
  const uint32_t split_id = blockIdx.y;
  const uint32_t b = bm_block / p.num_m_tiles;
  const uint32_t m_tile = bm_block - b * p.num_m_tiles;
  const uint32_t m_total = p.Q * p.H;
  const uint32_t m_start = m_tile * kBM;
  const uint32_t m_valid = min_u32(kBM, m_total - m_start);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  const int32_t seq_len_raw = __ldg(p.seq_lens + b);
  const int32_t seq_len = (seq_len_raw > 0) ? seq_len_raw : 0;
  const uint32_t last_q_idx = (m_start + m_valid - 1u) / p.H;
  const int32_t cta_kv_end_i32 =
      kCausal ? (seq_len - static_cast<int32_t>(p.Q) + 1 + static_cast<int32_t>(last_q_idx))
              : seq_len;
  const uint32_t max_kv = p.max_blocks_per_req * p.block_size;
  const uint32_t cta_kv_end =
      (cta_kv_end_i32 > 0) ? min_u32(static_cast<uint32_t>(cta_kv_end_i32), max_kv) : 0u;

  const uint32_t total_k_tiles = (cta_kv_end == 0u) ? 0u : div_ceil_u32(cta_kv_end, kBN);
  const uint32_t tiles_per_split =
      (total_k_tiles == 0u) ? 0u : div_ceil_u32(total_k_tiles, p.num_splits);
  const uint32_t split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);

  if (split_tile_start >= split_tile_end) {
    dense_mla_empty_exit(p, tid, b, m_start, m_valid, m_total, v_half, split_id);
    pdl_launch_dependents();
    return;
  }

  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    for (uint32_t s = 0u; s < 2u; ++s) {
      mbar_init(&smem.mbar_kv_full[s], (p.tma_rows > 0u) ? 1u : 128u);
      mbar_init(&smem.mbar_k_free[s], 257u);  // 128 WG0 + 128 WG1 + 1 Warp 9
      mbar_init(&smem.mbar_v_ready[s], 128u);
      mbar_init(&smem.mbar_v_free[s], 1u);
      mbar_init(&smem.mbar_qk_done[s], 1u);
      mbar_init(&smem.mbar_s_free[s], 128u);
      mbar_init(&smem.mbar_p_ready[s], 128u);
      mbar_init(&smem.mbar_pv_done[s], 1u);
    }
    mbar_init(&smem.mbar_q_ready, 256u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t num_chunks = split_tile_end - split_tile_start;
  const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;

  // =========================================================================
  // ROLE 1: Warp 8 — 2-Stage 3D TMA SW128 FP8 KV Producer (when tma_rows > 0)
  // =========================================================================
  if (warp == 8u) {
    if (p.tma_rows > 0u) {
      const uint32_t tma_r = p.tma_rows;
      const uint32_t n_sub = kBN / tma_r;
      const uint32_t sub_bytes = 5u * 128u * tma_r;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        if (c >= 2u) {
          if (lane == 0u) {
            mbar_wait_parity(&smem.mbar_k_free[st], ((c - 2u) >> 1) & 1u);
          }
          __syncwarp();
        }
        const uint32_t k_start = (split_tile_start + c) * kBN;
        // Compute exact 64-bit valid row mask using 32 lanes
        const uint32_t k0 = k_start + lane;
        const uint32_t k1 = k0 + 32u;
        int64_t d0, d1;
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k0, cta_kv_end, d0));
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k1, cta_kv_end, d1));

        if (lane == 0u) {
          smem.valid_mask[st][0] = m0;
          smem.valid_mask[st][1] = m1;
          uint32_t tx_bytes = 0u;
          int32_t phys_blks[8];
          uint32_t tok_offs[8];
          for (uint32_t s = 0u; s < n_sub; ++s) {
            const uint32_t kp = k_start + s * tma_r;
            if (kp >= cta_kv_end) {
              phys_blks[s] = -1;
              tok_offs[s] = 0u;
              continue;
            }
            uint32_t lb, toff;
            if (p.block_size_shift >= 0) {
              lb = kp >> p.block_size_shift;
              toff = kp & p.block_size_mask;
            } else {
              lb = kp / p.block_size;
              toff = kp - lb * p.block_size;
            }
            const int32_t pb = (lb < p.max_blocks_per_req) ? __ldg(bt_row + lb) : -1;
            phys_blks[s] = pb;
            tok_offs[s] = toff;
            if (pb >= 0) tx_bytes += sub_bytes;
          }
          mbar_arrive_expect_tx(&smem.mbar_kv_full[st], tx_bytes);
          for (uint32_t s = 0u; s < n_sub; ++s) {
            if (phys_blks[s] >= 0) {
              const uint32_t row_off = s * tma_r;
#pragma unroll
              for (uint32_t atom = 0u; atom < 5u; ++atom) {
                tma_load_3d(
                    &smem.k_fp8[st][atom][row_off][0], &kv_tmap,
                    static_cast<int32_t>(atom * 128u), static_cast<int32_t>(tok_offs[s]),
                    phys_blks[s], &smem.mbar_kv_full[st]);
              }
            }
          }
        }
        __syncwarp();
      }
    }
  }
  // =========================================================================
  // ROLE 2: Warp 9 (1 lane) — Full Double-Buffered FP8 QK + BF16 PV Issuer!
  //   Schedule: QK(0) -> [QK(1), PV(0)] -> [QK(2), PV(1)] -> ... -> PV(last)
  // =========================================================================
  else if (warp == 9u) {
    if (elect_one_lane()) {
      constexpr uint32_t idesc_qk_fp8 = make_mma_inst_desc_e4m3(kBM, kBN, Major::K, Major::K);
      constexpr uint32_t idesc_pv_bf16 = make_mma_inst_desc_bf16(kBM, 256u, Major::K, Major::MN);

      const uint32_t q_base = to_shared(&smem.q_fp8[0][0][0]);
      const uint32_t k_base[2] = {
          to_shared(&smem.k_fp8[0][0][0][0]), to_shared(&smem.k_fp8[1][0][0][0])};
      const uint32_t v_base[2] = {
          to_shared(&smem.v_bf16[0][0][0][0]), to_shared(&smem.v_bf16[1][0][0][0])};
      const uint32_t s_tmem[2] = {tmem_base + kTmemS0, tmem_base + kTmemS1};
      const uint32_t p_tmem[2] = {tmem_base + kTmemP0, tmem_base + kTmemP1};

      mbar_wait_parity(&smem.mbar_q_ready, 0u);
      tcgen05_fence_after_thread_sync();

      auto issue_qk = [&](uint32_t c) {
        const uint32_t st = c & 1u;
        const uint32_t par = (c >> 1) & 1u;
        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_s_free[st], ((c - 2u) >> 1) & 1u);
        }
        mbar_wait_parity(&smem.mbar_kv_full[st], par);
        tcgen05_fence_after_thread_sync();

        // 18 x K=32 FP8 MMAs (576 = 4*128 + 64 -> 16 + 2 = 18 steps!)
        const uint32_t kb = k_base[st];
#pragma unroll
        for (uint32_t k32 = 0u; k32 < 18u; ++k32) {
          const uint32_t atom = k32 >> 2;
          const uint32_t sub = k32 & 3u;
          const uint64_t da = make_mma_smem_desc(q_base + atom * 16384u + sub * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(kb + atom * 8192u + sub * 32u, 0u, 1024u);
          tcgen05_mma_f8f6f4_ss(s_tmem[st], da, db, idesc_qk_fp8, k32 ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_qk_done[st]);
        tcgen05_commit_arrive(&smem.mbar_k_free[st]);
      };

      auto issue_pv = [&](uint32_t c) {
        const uint32_t st = c & 1u;
        const uint32_t par = (c >> 1) & 1u;
        mbar_wait_parity(&smem.mbar_p_ready[st], par);
        mbar_wait_parity(&smem.mbar_v_ready[st], par);
        tcgen05_fence_after_thread_sync();

        const uint32_t vb = v_base[st];
        const bool has_prev = (c > 0u);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(vb + k16 * 2048u, 8192u, 1024u);
          tcgen05_mma_f16_ts(
              tmem_base + kTmemO, p_tmem[st] + k16 * 8u, db, idesc_pv_bf16,
              (has_prev || k16 != 0u) ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done[st]);
        tcgen05_commit_arrive(&smem.mbar_v_free[st]);
      };

      issue_qk(0u);
      for (uint32_t c = 1u; c < num_chunks; ++c) {
        issue_qk(c);
        issue_pv(c - 1u);
      }
      issue_pv(num_chunks - 1u);
    }
  }
  // =========================================================================
  // ROLE 3 & 4: WG0 + WG1 — Cooperative FP8 Q Load, then WG1 = V_half Dequant,
  //             WG0 = Overlapped Softmax + Coalesced Epilogue
  // =========================================================================
  else {
    // Cooperative 256-thread cp.async load of FP8 Q [128, 576] into q_fp8[5][128][8] SW128!
    const uint8_t* q_req = p.q_bytes + int64_t(b) * p.q_req_stride_bytes;
    // 5 atoms x 128 rows x 8 uint4 = 5120 uint4 / 256 threads = 20 iters/thread
#pragma unroll
    for (uint32_t iter = 0u; iter < 20u; ++iter) {
      const uint32_t idx = iter * 256u + tid;
      const uint32_t r = idx / 40u;          // 0..127
      const uint32_t v = idx - r * 40u;      // 0..39 (0..35 valid = 576B; 36..39 zero-padded!)
      const uint32_t atom = v >> 3;          // 0..4
      const uint32_t vin = v & 7u;           // 0..7
      const bool valid = (r < m_valid) && (v < 36u);
      const void* gptr = q_req;
      if (valid) {
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
               int64_t(v) * 16LL;
      }
      cp_async_cg_16_zfill(&smem.q_fp8[atom][r][vin ^ (r & 7u)], gptr, valid);
    }
    cp_async_commit();
    cp_async_wait_all();
    fence_proxy_async_shared();
    mbar_arrive(&smem.mbar_q_ready);

    // -----------------------------------------------------------------------
    // WG1 (Warps 4..7, 128t): 1-inst `cvt.rn.bf16x2.e4m3x2` V_half Dequant
    // (Also handles cp.async K load when tma_rows == 0 for exotic block_size)
    // -----------------------------------------------------------------------
    if (warp >= 4u) {
      const uint32_t tid128 = tid - 128u;
      const uint32_t v_lane = tid128 & 15u;       // 0..15 (16 uint4s = 256 FP8 bytes/row!)
      const uint32_t r_base = tid128 >> 4;        // 0..7
      const uint32_t fp8_atom = v_half * 2u + (v_lane >> 3);  // 0..1 or 2..3
      const uint32_t fp8_vin = v_lane & 7u;
      const uint32_t bf_atom0 = (v_lane >> 2);    // 0..3
      const uint32_t bf_vin0 = (v_lane & 3u) * 2u;
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t par = (c >> 1) & 1u;

        // Exotic block_size % 8 != 0 fallback: WG1 cp.async-loads k_fp8[st] directly in SW128!
        if (p.tma_rows == 0u) {
          if (c >= 2u) {
            mbar_wait_parity(&smem.mbar_k_free[st], ((c - 2u) >> 1) & 1u);
          }
          const uint32_t k_start = (split_tile_start + c) * kBN;
          if (tid128 < 32u) {
            int64_t d0, d1;
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + tid128, cta_kv_end, d0));
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + tid128 + 32u, cta_kv_end, d1));
            if (tid128 == 0u) {
              smem.valid_mask[st][0] = m0;
              smem.valid_mask[st][1] = m1;
            }
          }
          // 64 rows x 40 uint4 = 2560 uint4 / 128 threads = 20 iters
#pragma unroll
          for (uint32_t iter = 0u; iter < 20u; ++iter) {
            const uint32_t idx = iter * 128u + tid128;
            const uint32_t r = idx / 40u;
            const uint32_t v = idx - r * 40u;
            const uint32_t atom = v >> 3;
            const uint32_t vin = v & 7u;
            int64_t row_off = 0;
            const bool valid = (v < 36u) && resolve_paged_kv_row(p, bt_row, k_start + r, cta_kv_end, row_off);
            const void* gptr = valid ? static_cast<const void*>(p.kv_cache + row_off + int64_t(v) * 16LL)
                                     : static_cast<const void*>(p.q_bytes);
            cp_async_cg_16_zfill(&smem.k_fp8[st][atom][r][vin ^ (r & 7u)], gptr, valid);
          }
          cp_async_commit();
          cp_async_wait_all();
          fence_proxy_async_shared();
          mbar_arrive(&smem.mbar_kv_full[st]);
        }

        mbar_wait_parity(&smem.mbar_kv_full[st], par);
        if (c >= 2u) {
          mbar_wait_parity(&smem.mbar_v_free[st], ((c - 2u) >> 1) & 1u);
        }

        const uint32_t m0 = smem.valid_mask[st][0];
        const uint32_t m1 = smem.valid_mask[st][1];

        // 8 rows/thread (2 batches of 4) -> 16 uint4 BF16 writes, 1-inst cvt.rn.bf16x2.e4m3x2!
#pragma unroll
        for (uint32_t blk = 0u; blk < 2u; ++blk) {
          uint4 raw_v[4];
          uint32_t rr[4];
          bool vld[4];
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r = blk * 32u + i * 8u + r_base;
            rr[i] = r;
            vld[i] = (((r < 32u ? m0 : m1) >> (r & 31u)) & 1u) != 0u;
            raw_v[i] = vld[i] ? smem.k_fp8[st][fp8_atom][r][fp8_vin ^ (r & 7u)] : zero4;
          }
#pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r = rr[i];
            const uint4 lo = vld[i] ? fp8x8_to_bf16x8_exact(make_uint2(raw_v[i].x, raw_v[i].y)) : zero4;
            const uint4 hi = vld[i] ? fp8x8_to_bf16x8_exact(make_uint2(raw_v[i].z, raw_v[i].w)) : zero4;
            smem.v_bf16[st][bf_atom0][r][(bf_vin0 + 0u) ^ (r & 7u)] = lo;
            smem.v_bf16[st][bf_atom0][r][(bf_vin0 + 1u) ^ (r & 7u)] = hi;
          }
        }
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_v_ready[st]);
        mbar_arrive(&smem.mbar_k_free[st]);
      }
    }
    // -----------------------------------------------------------------------
    // WG0 (Warps 0..3, 128t): Overlapped Delayed-Rescale Softmax + Epilogue
    // -----------------------------------------------------------------------
    else {
      const uint32_t lane_hi = (warp * 32u) << 16;
      const float qs = (p.q_scale != nullptr) ? __ldg(p.q_scale) : 1.0f;
      const float ks = (p.k_scale != nullptr) ? __ldg(p.k_scale) : 1.0f;
      const float sc_log2 = p.sm_scale_log2 * qs * ks;

      int32_t my_lim = 0;
      if (tid < m_valid) {
        if constexpr (kCausal) {
          const int32_t qi = static_cast<int32_t>((m_start + tid) / p.H);
          const int32_t l = seq_len - static_cast<int32_t>(p.Q) + 1 + qi;
          my_lim = (l > 0) ? l : 0;
        } else {
          my_lim = seq_len;
        }
      }

      const uint32_t s_tmem[2] = {tmem_base + lane_hi + kTmemS0, tmem_base + lane_hi + kTmemS1};
      const uint32_t p_tmem[2] = {tmem_base + lane_hi + kTmemP0, tmem_base + lane_hi + kTmemP1};

      float m_run = -INFINITY;
      float l_run = 0.0f;

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t par = (c >> 1) & 1u;
        const int32_t k_base = static_cast<int32_t>((split_tile_start + c) * kBN);

        mbar_wait_parity(&smem.mbar_qk_done[st], par);
        tcgen05_fence_after_thread_sync();

        const uint32_t m0 = smem.valid_mask[st][0];
        const uint32_t m1 = smem.valid_mask[st][1];
        mbar_arrive(&smem.mbar_k_free[st]);
        uint32_t s_raw[64];
        tcgen05_ld_32x32b_x64(s_tmem[st], s_raw);
        tcgen05_wait_ld();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&smem.mbar_s_free[st]);

        // Combine block_table valid_mask with per-row causal limit into a 64-bit mask!
        const int32_t rel_lim = my_lim - k_base;
        uint32_t cm0 = m0;
        uint32_t cm1 = m1;
        if constexpr (kCausal) {
          if (rel_lim <= 0) {
            cm0 = 0u;
            cm1 = 0u;
          } else if (rel_lim < 32) {
            cm0 &= (1u << static_cast<uint32_t>(rel_lim)) - 1u;
            cm1 = 0u;
          } else if (rel_lim < 64) {
            cm1 &= (1u << static_cast<uint32_t>(rel_lim - 32)) - 1u;
          }
        }

        float s_val[64];
        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if ((cm0 & cm1) == 0xFFFFFFFFu) {
          const float2 sc2 = make_float2(sc_log2, sc_log2);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 f01 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 0u]), __uint_as_float(s_raw[j + 1u])), sc2);
            const float2 f23 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 2u]), __uint_as_float(s_raw[j + 3u])), sc2);
            s_val[j + 0u] = f01.x;
            s_val[j + 1u] = f01.y;
            s_val[j + 2u] = f23.x;
            s_val[j + 3u] = f23.y;
            tm0 = fmaxf(tm0, f01.x);
            tm1 = fmaxf(tm1, f01.y);
            tm2 = fmaxf(tm2, f23.x);
            tm3 = fmaxf(tm3, f23.y);
          }
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const uint32_t mw = (j < 32u) ? cm0 : cm1;
            const uint32_t sh = j & 31u;
            const float v0 = ((mw >> (sh + 0u)) & 1u) ? (__uint_as_float(s_raw[j + 0u]) * sc_log2) : -INFINITY;
            const float v1 = ((mw >> (sh + 1u)) & 1u) ? (__uint_as_float(s_raw[j + 1u]) * sc_log2) : -INFINITY;
            const float v2 = ((mw >> (sh + 2u)) & 1u) ? (__uint_as_float(s_raw[j + 2u]) * sc_log2) : -INFINITY;
            const float v3 = ((mw >> (sh + 3u)) & 1u) ? (__uint_as_float(s_raw[j + 3u]) * sc_log2) : -INFINITY;
            s_val[j + 0u] = v0;
            s_val[j + 1u] = v1;
            s_val[j + 2u] = v2;
            s_val[j + 3u] = v3;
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

        uint32_t p_bf16[32];
        if (has_v) {
          const float2 neg_m2 = make_float2(-m_new, -m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 d01 = add_f32x2(make_float2(s_val[j + 0u], s_val[j + 1u]), neg_m2);
            const float2 d23 = add_f32x2(make_float2(s_val[j + 2u], s_val[j + 3u]), neg_m2);
            const float p0 = exp2_fast(d01.x);
            const float p1 = exp2_fast(d01.y);
            const float p2 = exp2_fast(d23.x);
            const float p3 = exp2_fast(d23.y);
            l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
            l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
            p_bf16[(j >> 1) + 0u] = pack_bf16x2(p0, p1);
            p_bf16[(j >> 1) + 1u] = pack_bf16x2(p2, p3);
          }
          const float2 l_tot = add_f32x2(l_acc0, l_acc1);
          l_run = l_run * alpha + (l_tot.x + l_tot.y);
          m_run = m_new;
        } else {
#pragma unroll
          for (uint32_t k = 0u; k < 32u; ++k) p_bf16[k] = 0u;
        }

        tcgen05_st_32x32b_x32(p_tmem[st], p_bf16);

        if (c > 0u && __any_sync(0xFFFFFFFFu, do_rescale)) {
          // Wait PV(c-1) to finish writing O before rescaling O in TMEM (rare <2% path)
          const uint32_t prev = c - 1u;
          mbar_wait_parity(&smem.mbar_pv_done[prev & 1u], (prev >> 1) & 1u);
          tcgen05_fence_after_thread_sync();
          const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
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
        mbar_arrive(&smem.mbar_p_ready[st]);
      }

      // Wait final PV before epilogue (also guarantees Warp 9 finished reading q_fp8!)
      const uint32_t last = num_chunks - 1u;
      mbar_wait_parity(&smem.mbar_pv_done[last & 1u], (last >> 1) & 1u);
      tcgen05_fence_after_thread_sync();

      dense_mla_epilogue(
          p, &smem.q_fp8[0][0][0], tmem_base, lane_hi, tid, b, m_start, m_valid, m_total,
          v_half, split_id, num_chunks, m_run, l_run, ks);
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kTmemCols);
    if (lane == 0u) {
      pdl_launch_dependents();
    }
  }
#else
  (void)kv_tmap;
  (void)p;
#endif
}

// ---- Kernel 1B: BF16 Q + FP8 KV (2-stage 1D TMA + 256t cooperative cvt.rn.bf16x2.e4m3x2) ----
struct alignas(1024) DenseMlaBf16QFp8KvSmem {
  alignas(1024) uint4 q_b[4][128][8];             // 65,536 B: Q[256..511] SW128 + staging
  alignas(1024) uint4 kv_v[4][64][8];             // 32,768 B: V_half BF16 SW128
  alignas(1024) uint4 k_other[4][64][8];          // 32,768 B: Other 256 K dims SW128
  alignas(1024) uint4 k_pe[64][8];                //  8,192 B: k_pe BF16 SW128
  alignas(128) uint8_t raw_kv[2][kBN * 576u];     // 73,728 B: 2-stage 1D TMA raw 576B FP8 rows
  alignas(16) uint32_t valid_mask[2][2];          //     16 B
  alignas(8) uint64_t mbar_kv_full[2];            //     16 B
  alignas(8) uint64_t mbar_kv_empty[2];           //     16 B
  alignas(8) uint64_t mbar_q_ready;               //      8 B
  alignas(8) uint64_t mbar_deq_done;              //      8 B
  alignas(8) uint64_t mbar_qk_done;               //      8 B
  alignas(8) uint64_t mbar_p_ready;               //      8 B
  alignas(8) uint64_t mbar_pv_done;               //      8 B
  uint32_t tmem_addr;                             //      4 B
};
static_assert(sizeof(DenseMlaBf16QFp8KvSmem) <= 227u * 1024u, "BF16Q/FP8KV SMEM exceeds 227 KiB");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void dequant_plain_fp8_half_128t(
    uint4 (&dst)[4][64][8],
    const uint8_t* raw_base,
    uint32_t mask0,
    uint32_t mask1,
    uint32_t d_half,
    uint32_t tid128) {
  const uint32_t v = tid128 & 31u;
  const uint32_t r0 = tid128 >> 5;
  const uint32_t atom = v >> 3;
  const uint32_t vin = v & 7u;
  const uint32_t raw_off = d_half * 256u + v * 8u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (uint32_t blk = 0u; blk < 4u; ++blk) {
    const uint32_t rb = blk * 16u + r0;
    const uint32_t r[4] = {rb, rb + 4u, rb + 8u, rb + 12u};
    const uint32_t m_word = (rb < 32u) ? mask0 : mask1;
    uint2 fp8_v[4];
    bool vld[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      vld[i] = ((m_word >> (r[i] & 31u)) & 1u) != 0u;
      if (vld[i]) {
        fp8_v[i] = *reinterpret_cast<const uint2*>(raw_base + r[i] * 576u + raw_off);
      }
    }
    uint4 out_v[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      out_v[i] = vld[i] ? fp8x8_to_bf16x8_exact(fp8_v[i]) : zero4;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      dst[atom][r[i]][vin ^ (r[i] & 7u)] = out_v[i];
    }
  }
}

__device__ __forceinline__ void dequant_plain_fp8_half_256t(
    uint4 (&dst)[4][64][8],
    const uint8_t* raw_base,
    uint32_t mask0,
    uint32_t mask1,
    uint32_t d_half,
    uint32_t tid256) {
  const uint32_t v = tid256 & 31u;
  const uint32_t r0 = tid256 >> 5;  // 0..7
  const uint32_t atom = v >> 3;
  const uint32_t vin = v & 7u;
  const uint32_t raw_off = d_half * 256u + v * 8u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (uint32_t blk = 0u; blk < 2u; ++blk) {
    const uint32_t rb = blk * 32u + r0;
    const uint32_t r[4] = {rb, rb + 8u, rb + 16u, rb + 24u};
    const uint32_t m_word = (blk == 0u) ? mask0 : mask1;
    uint2 fp8_v[4];
    bool vld[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      vld[i] = ((m_word >> (r[i] & 31u)) & 1u) != 0u;
      if (vld[i]) {
        fp8_v[i] = *reinterpret_cast<const uint2*>(raw_base + r[i] * 576u + raw_off);
      }
    }
    uint4 out_v[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      out_v[i] = vld[i] ? fp8x8_to_bf16x8_exact(fp8_v[i]) : zero4;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      dst[atom][r[i]][vin ^ (r[i] & 7u)] = out_v[i];
    }
  }
}

__device__ __forceinline__ void dequant_plain_fp8_kpe_128t(
    uint4 (&dst)[64][8],
    const uint8_t* raw_base,
    uint32_t mask0,
    uint32_t mask1,
    uint32_t tid128) {
  const uint32_t v = tid128 & 7u;
  const uint32_t r0 = tid128 >> 3;
  const uint32_t raw_off = 512u + v * 8u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  uint2 fp8_v[4];
  bool vld[4];
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r0 + i * 16u;
    vld[i] = (((r < 32u ? mask0 : mask1) >> (r & 31u)) & 1u) != 0u;
    if (vld[i]) {
      fp8_v[i] = *reinterpret_cast<const uint2*>(raw_base + r * 576u + raw_off);
    }
  }
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r0 + i * 16u;
    dst[r][v ^ (r & 7u)] = vld[i] ? fp8x8_to_bf16x8_exact(fp8_v[i]) : zero4;
  }
}
#endif

template <bool kCausal>
__global__ __launch_bounds__(kNumThreads, 1) void dense_mla_bf16q_fp8kv_kernel(DenseMlaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<DenseMlaBf16QFp8KvSmem*>(smem_raw);

  const uint32_t v_half = blockIdx.x & 1u;
  const uint32_t bm_block = blockIdx.x >> 1;
  const uint32_t split_id = blockIdx.y;
  const uint32_t b = bm_block / p.num_m_tiles;
  const uint32_t m_tile = bm_block - b * p.num_m_tiles;
  const uint32_t m_total = p.Q * p.H;
  const uint32_t m_start = m_tile * kBM;
  const uint32_t m_valid = min_u32(kBM, m_total - m_start);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  const int32_t seq_len_raw = __ldg(p.seq_lens + b);
  const int32_t seq_len = (seq_len_raw > 0) ? seq_len_raw : 0;
  const uint32_t last_q_idx = (m_start + m_valid - 1u) / p.H;
  const int32_t cta_kv_end_i32 =
      kCausal ? (seq_len - static_cast<int32_t>(p.Q) + 1 + static_cast<int32_t>(last_q_idx))
              : seq_len;
  const uint32_t max_kv = p.max_blocks_per_req * p.block_size;
  const uint32_t cta_kv_end =
      (cta_kv_end_i32 > 0) ? min_u32(static_cast<uint32_t>(cta_kv_end_i32), max_kv) : 0u;

  const uint32_t total_k_tiles = (cta_kv_end == 0u) ? 0u : div_ceil_u32(cta_kv_end, kBN);
  const uint32_t tiles_per_split =
      (total_k_tiles == 0u) ? 0u : div_ceil_u32(total_k_tiles, p.num_splits);
  const uint32_t split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);

  if (split_tile_start >= split_tile_end) {
    dense_mla_empty_exit(p, tid, b, m_start, m_valid, m_total, v_half, split_id);
    pdl_launch_dependents();
    return;
  }

  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    mbar_init(&smem.mbar_kv_full[0], 1u);
    mbar_init(&smem.mbar_kv_full[1], 1u);
    mbar_init(&smem.mbar_kv_empty[0], 257u);
    mbar_init(&smem.mbar_kv_empty[1], 257u);
    mbar_init(&smem.mbar_q_ready, 256u);
    mbar_init(&smem.mbar_deq_done, 256u);
    mbar_init(&smem.mbar_qk_done, 1u);
    mbar_init(&smem.mbar_p_ready, 128u);
    mbar_init(&smem.mbar_pv_done, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t num_chunks = split_tile_end - split_tile_start;
  const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;

  if (warp == 8u) {
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t st = c & 1u;
      if (c >= 2u) {
        if (lane == 0u) mbar_wait_parity(&smem.mbar_kv_empty[st], ((c - 2u) >> 1) & 1u);
        __syncwarp();
      }
      const uint32_t k0 = (split_tile_start + c) * kBN + lane;
      const uint32_t k1 = k0 + 32u;
      int64_t off0 = 0, off1 = 0;
      const bool v0 = resolve_paged_kv_row(p, bt_row, k0, cta_kv_end, off0);
      const bool v1 = resolve_paged_kv_row(p, bt_row, k1, cta_kv_end, off1);
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, v0);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, v1);
      const uint32_t valid_rows = static_cast<uint32_t>(__popc(m0) + __popc(m1));
      if (lane == 0u) {
        smem.valid_mask[st][0] = m0;
        smem.valid_mask[st][1] = m1;
        mbar_arrive_expect_tx(&smem.mbar_kv_full[st], valid_rows * 576u);
      }
      __syncwarp();
      uint8_t* dst = smem.raw_kv[st];
      if (v0) bulk_load_1d(dst + lane * 576u, p.kv_cache + off0, 576u, &smem.mbar_kv_full[st]);
      if (v1) bulk_load_1d(dst + (lane + 32u) * 576u, p.kv_cache + off1, 576u, &smem.mbar_kv_full[st]);
    }
  } else if (warp == 9u) {
    if (elect_one_lane()) {
      constexpr uint32_t idesc_qk = make_mma_inst_desc_bf16(kBM, kBN, Major::K, Major::K);
      constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(kBM, 256u, Major::K, Major::MN);
      const uint32_t qb_base = to_shared(&smem.q_b[0][0][0]);
      const uint32_t kv_v_base = to_shared(&smem.kv_v[0][0][0]);
      const uint32_t k_oth_base = to_shared(&smem.k_other[0][0][0]);
      const uint32_t k_pe_base = to_shared(&smem.k_pe[0][0]);
      const uint32_t k0_base = (v_half == 0u) ? kv_v_base : k_oth_base;
      const uint32_t k1_base = (v_half == 0u) ? k_oth_base : kv_v_base;

      mbar_wait_parity(&smem.mbar_q_ready, 0u);
      tcgen05_fence_after_thread_sync();

      uint32_t nonempty_cnt = 0u;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        mbar_wait_parity(&smem.mbar_kv_full[st], kv_par);
        const uint32_t vm = smem.valid_mask[st][0] | smem.valid_mask[st][1];
        mbar_arrive(&smem.mbar_kv_empty[st]);
        if (vm == 0u) continue;

        const uint32_t par = nonempty_cnt & 1u;
        mbar_wait_parity(&smem.mbar_deq_done, par);
        tcgen05_fence_after_thread_sync();

#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint64_t db = make_mma_smem_desc(k0_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQa + k16 * 8u, db, idesc_qk, k16 ? 1u : 0u);
        }
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint64_t da = make_mma_smem_desc(qb_base + (k16 >> 2) * 16384u + (k16 & 3u) * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(k1_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
          tcgen05_mma_f16_ss(tmem_base + kTmemS, da, db, idesc_qk, 1u);
        }
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(k_pe_base + k16 * 32u, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQpe + k16 * 8u, db, idesc_qk, 1u);
        }
        tcgen05_commit_arrive(&smem.mbar_qk_done);

        mbar_wait_parity(&smem.mbar_p_ready, par);
        tcgen05_fence_after_thread_sync();

        const bool has_prev = (nonempty_cnt > 0u);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(kv_v_base + k16 * 2048u, 8192u, 1024u);
          tcgen05_mma_f16_ts(
              tmem_base + kTmemO, tmem_base + kTmemP + k16 * 8u, db, idesc_pv,
              (has_prev || k16 != 0u) ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done);
        ++nonempty_cnt;
      }
    }
  } else {
    // Cooperative 256-thread cp.async BF16 Q load
    const uint8_t* q_req = p.q_bytes + int64_t(b) * p.q_req_stride_bytes;
    uint4* q_stage = &smem.q_b[0][0][0];
    uint4* qpe_stage = &smem.kv_v[0][0][0];

#pragma unroll
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
      const uint32_t idx = iter * 256u + tid;
      const uint32_t r = idx >> 5;
      const uint32_t v = idx & 31u;
      const bool valid = (r < m_valid);
      const void* gptr = q_req;
      if (valid) {
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
               int64_t(v) * 16LL;
      }
      cp_async_cg_16_zfill(&q_stage[r * 32u + (v ^ (r & 31u))], gptr, valid);
    }
#pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
      const uint32_t idx = iter * 256u + tid;
      const uint32_t r = idx >> 3;
      const uint32_t v = idx & 7u;
      const bool valid = (r < m_valid);
      const void* gptr = q_req;
      if (valid) {
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
               1024LL + int64_t(v) * 16LL;
      }
      cp_async_cg_16_zfill(&qpe_stage[r * 8u + (v ^ (r & 7u))], gptr, valid);
    }
    cp_async_commit();
    cp_async_wait_all();
    bar_sync(1u, 256u);

    if (warp < 4u) {
      const uint32_t lane_hi = (warp * 32u) << 16;
      uint32_t qb[64];
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + (v ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + ((16u + v) ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa + 64u, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 8u; ++v) {
        const uint4 w = qpe_stage[tid * 8u + (v ^ (tid & 7u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x32(tmem_base + lane_hi + kTmemQpe, qb);
      tcgen05_wait_st();
      tcgen05_fence_before_thread_sync();
    }
    bar_sync(1u, 256u);

#pragma unroll
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
      const uint32_t idx = iter * 256u + tid;
      const uint32_t r = idx >> 5;
      const uint32_t v = idx & 31u;
      const uint32_t atom = v >> 3;
      const uint32_t vin = v & 7u;
      const bool valid = (r < m_valid);
      const void* gptr = q_req;
      if (valid) {
        const uint32_t mg = m_start + r;
        const uint32_t qi = mg / p.H;
        const uint32_t hi = mg - qi * p.H;
        gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
               512LL + int64_t(v) * 16LL;
      }
      cp_async_cg_16_zfill(&smem.q_b[atom][r][vin ^ (r & 7u)], gptr, valid);
    }
    cp_async_commit();
    cp_async_wait_all();
    fence_proxy_async_shared();
    mbar_arrive(&smem.mbar_q_ready);

    if (warp >= 4u) {
      const uint32_t tid128 = tid - 128u;
      const uint32_t other_half = v_half ^ 1u;
      uint32_t nonempty_cnt = 0u;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        mbar_wait_parity(&smem.mbar_kv_full[st], kv_par);
        const uint32_t m0 = smem.valid_mask[st][0];
        const uint32_t m1 = smem.valid_mask[st][1];
        if ((m0 | m1) == 0u) {
          mbar_arrive(&smem.mbar_kv_empty[st]);
          continue;
        }
        const uint8_t* raw_base = smem.raw_kv[st];
        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_qk_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_plain_fp8_half_128t(smem.k_other, raw_base, m0, m1, other_half, tid128);
        dequant_plain_fp8_kpe_128t(smem.k_pe, raw_base, m0, m1, tid128);
        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_plain_fp8_half_256t(smem.kv_v, raw_base, m0, m1, v_half, tid);
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_empty[st]);
        mbar_arrive(&smem.mbar_deq_done);
        ++nonempty_cnt;
      }
    } else {
      const uint32_t lane_hi = (warp * 32u) << 16;
      const float ks = (p.k_scale != nullptr) ? __ldg(p.k_scale) : 1.0f;
      const float sc_log2 = p.sm_scale_log2 * ks;
      int32_t my_lim = 0;
      if (tid < m_valid) {
        if constexpr (kCausal) {
          const int32_t qi = static_cast<int32_t>((m_start + tid) / p.H);
          const int32_t l = seq_len - static_cast<int32_t>(p.Q) + 1 + qi;
          my_lim = (l > 0) ? l : 0;
        } else {
          my_lim = seq_len;
        }
      }

      float m_run = -INFINITY;
      float l_run = 0.0f;
      uint32_t nonempty_cnt = 0u;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        mbar_wait_parity(&smem.mbar_kv_full[st], kv_par);
        const uint32_t m0 = smem.valid_mask[st][0];
        const uint32_t m1 = smem.valid_mask[st][1];
        if ((m0 | m1) == 0u) {
          mbar_arrive(&smem.mbar_kv_empty[st]);
          continue;
        }

        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_plain_fp8_half_256t(smem.kv_v, smem.raw_kv[st], m0, m1, v_half, tid);
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_empty[st]);
        mbar_arrive(&smem.mbar_deq_done);

        const uint32_t par = nonempty_cnt & 1u;
        const int32_t k_base = static_cast<int32_t>((split_tile_start + c) * kBN);
        mbar_wait_parity(&smem.mbar_qk_done, par);
        tcgen05_fence_after_thread_sync();

        uint32_t s_raw[64];
        tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemS, s_raw);
        tcgen05_wait_ld();

        const int32_t rel_lim = my_lim - k_base;
        uint32_t cm0 = m0, cm1 = m1;
        if constexpr (kCausal) {
          if (rel_lim <= 0) { cm0 = 0u; cm1 = 0u; }
          else if (rel_lim < 32) { cm0 &= (1u << static_cast<uint32_t>(rel_lim)) - 1u; cm1 = 0u; }
          else if (rel_lim < 64) { cm1 &= (1u << static_cast<uint32_t>(rel_lim - 32)) - 1u; }
        }

        float s_val[64];
        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if ((cm0 & cm1) == 0xFFFFFFFFu) {
          const float2 sc2 = make_float2(sc_log2, sc_log2);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 f01 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 0u]), __uint_as_float(s_raw[j + 1u])), sc2);
            const float2 f23 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 2u]), __uint_as_float(s_raw[j + 3u])), sc2);
            s_val[j + 0u] = f01.x; s_val[j + 1u] = f01.y;
            s_val[j + 2u] = f23.x; s_val[j + 3u] = f23.y;
            tm0 = fmaxf(tm0, f01.x); tm1 = fmaxf(tm1, f01.y);
            tm2 = fmaxf(tm2, f23.x); tm3 = fmaxf(tm3, f23.y);
          }
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const uint32_t mw = (j < 32u) ? cm0 : cm1;
            const uint32_t sh = j & 31u;
            const float v0 = ((mw >> (sh + 0u)) & 1u) ? (__uint_as_float(s_raw[j + 0u]) * sc_log2) : -INFINITY;
            const float v1 = ((mw >> (sh + 1u)) & 1u) ? (__uint_as_float(s_raw[j + 1u]) * sc_log2) : -INFINITY;
            const float v2 = ((mw >> (sh + 2u)) & 1u) ? (__uint_as_float(s_raw[j + 2u]) * sc_log2) : -INFINITY;
            const float v3 = ((mw >> (sh + 3u)) & 1u) ? (__uint_as_float(s_raw[j + 3u]) * sc_log2) : -INFINITY;
            s_val[j + 0u] = v0; s_val[j + 1u] = v1; s_val[j + 2u] = v2; s_val[j + 3u] = v3;
            tm0 = fmaxf(tm0, v0); tm1 = fmaxf(tm1, v1); tm2 = fmaxf(tm2, v2); tm3 = fmaxf(tm3, v3);
          }
        }
        const float tile_m = fmaxf(fmaxf(tm0, tm1), fmaxf(tm2, tm3));

        const bool has_v = (tile_m > -INFINITY);
        bool do_rescale = false;
        float m_new = m_run;
        float alpha = 1.0f;
        if (has_v) {
          if (m_run == -INFINITY) m_new = tile_m;
          else if (tile_m > m_run + kRescaleDeltaLog2) {
            m_new = tile_m;
            alpha = exp2_fast(m_run - m_new);
            do_rescale = true;
          }
        }

        uint32_t p_bf16[32];
        if (has_v) {
          const float2 neg_m2 = make_float2(-m_new, -m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 d01 = add_f32x2(make_float2(s_val[j + 0u], s_val[j + 1u]), neg_m2);
            const float2 d23 = add_f32x2(make_float2(s_val[j + 2u], s_val[j + 3u]), neg_m2);
            const float p0 = exp2_fast(d01.x);
            const float p1 = exp2_fast(d01.y);
            const float p2 = exp2_fast(d23.x);
            const float p3 = exp2_fast(d23.y);
            l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
            l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
            p_bf16[(j >> 1) + 0u] = pack_bf16x2(p0, p1);
            p_bf16[(j >> 1) + 1u] = pack_bf16x2(p2, p3);
          }
          const float2 l_tot = add_f32x2(l_acc0, l_acc1);
          l_run = l_run * alpha + (l_tot.x + l_tot.y);
          m_run = m_new;
        } else {
#pragma unroll
          for (uint32_t k = 0u; k < 32u; ++k) p_bf16[k] = 0u;
        }

        tcgen05_st_32x32b_x32(tmem_base + lane_hi + kTmemP, p_bf16);
        if (nonempty_cnt > 0u && __any_sync(0xFFFFFFFFu, do_rescale)) {
          // PV(n-1) already completed before cooperative deq_v -> deq_done -> QK -> qk_done!
          const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t o_buf[64];
            tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
            tcgen05_wait_ld();
#pragma unroll
            for (uint32_t k = 0u; k < 64u; k += 2u) {
              const float2 r = mul_f32x2(make_float2(__uint_as_float(o_buf[k]), __uint_as_float(o_buf[k + 1u])), a2);
              o_buf[k] = __float_as_uint(r.x); o_buf[k + 1u] = __float_as_uint(r.y);
            }
            tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          }
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&smem.mbar_p_ready);
        ++nonempty_cnt;
      }

      if (nonempty_cnt > 0u) {
        mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        tcgen05_fence_after_thread_sync();
      }
      dense_mla_epilogue(
          p, q_stage, tmem_base, lane_hi, tid, b, m_start, m_valid, m_total,
          v_half, split_id, nonempty_cnt, m_run, l_run, ks);
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kTmemCols);
    if (lane == 0u) {
      pdl_launch_dependents();
    }
  }
#else
  (void)p;
#endif
}

// ===========================================================================
// SPECIALIZATION 2: BF16 KV (`LAOYAO_DENSE_MLA_KV_FP8 == 0`)
//   2-stage 3D TMA SW128 directly into SMEM (zero dequant, zero copy!)
// ===========================================================================
#else

struct alignas(1024) DenseMlaBf16KvSmem {
  alignas(1024) uint4 q_b[4][128][8];           //  65,536 B: Q[256..511] SW128 + staging
  alignas(1024) uint4 kv_swz[2][9][64][8];      // 147,456 B: 2-stage 9x SW128 BF16 KV!
  alignas(16) uint32_t valid_mask[2][2];        //      16 B
  alignas(8) uint64_t mbar_kv_full[2];          //      16 B (TMA/cp.async done)
  alignas(8) uint64_t mbar_kv_clean[2];         //      16 B (WG1 zeroed tail/invalid rows if any)
  alignas(8) uint64_t mbar_kv_free[2];          //      16 B (Warp 9 PV finished kv_swz[st])
  alignas(8) uint64_t mbar_q_ready;             //       8 B
  alignas(8) uint64_t mbar_qk_done;             //       8 B
  alignas(8) uint64_t mbar_p_ready;             //       8 B
  alignas(8) uint64_t mbar_pv_done;             //       8 B
  uint32_t tmem_addr;                           //       4 B
};
static_assert(sizeof(DenseMlaBf16KvSmem) <= 227u * 1024u, "BF16KV SMEM exceeds 227 KiB");

template <bool kCausal>
__global__ __launch_bounds__(kNumThreads, 1) void dense_mla_bf16kv_kernel(
    __grid_constant__ const CUtensorMap kv_tmap, DenseMlaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<DenseMlaBf16KvSmem*>(smem_raw);

  const uint32_t v_half = blockIdx.x & 1u;
  const uint32_t bm_block = blockIdx.x >> 1;
  const uint32_t split_id = blockIdx.y;
  const uint32_t b = bm_block / p.num_m_tiles;
  const uint32_t m_tile = bm_block - b * p.num_m_tiles;
  const uint32_t m_total = p.Q * p.H;
  const uint32_t m_start = m_tile * kBM;
  const uint32_t m_valid = min_u32(kBM, m_total - m_start);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  const int32_t seq_len_raw = __ldg(p.seq_lens + b);
  const int32_t seq_len = (seq_len_raw > 0) ? seq_len_raw : 0;
  const uint32_t last_q_idx = (m_start + m_valid - 1u) / p.H;
  const int32_t cta_kv_end_i32 =
      kCausal ? (seq_len - static_cast<int32_t>(p.Q) + 1 + static_cast<int32_t>(last_q_idx))
              : seq_len;
  const uint32_t max_kv = p.max_blocks_per_req * p.block_size;
  const uint32_t cta_kv_end =
      (cta_kv_end_i32 > 0) ? min_u32(static_cast<uint32_t>(cta_kv_end_i32), max_kv) : 0u;

  const uint32_t total_k_tiles = (cta_kv_end == 0u) ? 0u : div_ceil_u32(cta_kv_end, kBN);
  const uint32_t tiles_per_split =
      (total_k_tiles == 0u) ? 0u : div_ceil_u32(total_k_tiles, p.num_splits);
  const uint32_t split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);

  if (split_tile_start >= split_tile_end) {
    dense_mla_empty_exit(p, tid, b, m_start, m_valid, m_total, v_half, split_id);
    pdl_launch_dependents();
    return;
  }

  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    for (uint32_t s = 0u; s < 2u; ++s) {
      mbar_init(&smem.mbar_kv_full[s], (p.tma_rows > 0u) ? 1u : 128u);
      mbar_init(&smem.mbar_kv_clean[s], 128u);
      mbar_init(&smem.mbar_kv_free[s], 1u);
    }
    mbar_init(&smem.mbar_q_ready, 256u);
    mbar_init(&smem.mbar_qk_done, 1u);
    mbar_init(&smem.mbar_p_ready, 128u);
    mbar_init(&smem.mbar_pv_done, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t num_chunks = split_tile_end - split_tile_start;
  const int32_t* bt_row = p.block_table + int64_t(b) * p.bt_req_stride;

  // =========================================================================
  // ROLE 1: Warp 8 — 2-Stage 3D TMA SW128 BF16 KV Producer (zero copy/dequant!)
  // =========================================================================
  if (warp == 8u) {
    if (p.tma_rows > 0u) {
      // Wait for Pass-1 Q staging in kv_swz[0] before loading chunk 0 into kv_swz[0]
      if (lane == 0u) mbar_wait_parity(&smem.mbar_q_ready, 0u);
      __syncwarp();

      const uint32_t tma_r = p.tma_rows;
      const uint32_t n_sub = kBN / tma_r;
      const uint32_t sub_bytes = 9u * 128u * tma_r;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        if (c >= 2u) {
          if (lane == 0u) mbar_wait_parity(&smem.mbar_kv_free[st], ((c - 2u) >> 1) & 1u);
          __syncwarp();
        }
        const uint32_t k_start = (split_tile_start + c) * kBN;
        int64_t d0, d1;
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + lane, cta_kv_end, d0));
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + lane + 32u, cta_kv_end, d1));
        if (lane == 0u) {
          smem.valid_mask[st][0] = m0;
          smem.valid_mask[st][1] = m1;
          uint32_t tx_bytes = 0u;
          int32_t phys_blks[8];
          uint32_t tok_offs[8];
          for (uint32_t s = 0u; s < n_sub; ++s) {
            const uint32_t kp = k_start + s * tma_r;
            if (kp >= cta_kv_end) { phys_blks[s] = -1; tok_offs[s] = 0u; continue; }
            uint32_t lb, toff;
            if (p.block_size_shift >= 0) {
              lb = kp >> p.block_size_shift; toff = kp & p.block_size_mask;
            } else {
              lb = kp / p.block_size; toff = kp - lb * p.block_size;
            }
            const int32_t pb = (lb < p.max_blocks_per_req) ? __ldg(bt_row + lb) : -1;
            phys_blks[s] = pb; tok_offs[s] = toff;
            if (pb >= 0) tx_bytes += sub_bytes;
          }
          mbar_arrive_expect_tx(&smem.mbar_kv_full[st], tx_bytes);
          for (uint32_t s = 0u; s < n_sub; ++s) {
            if (phys_blks[s] >= 0) {
              const uint32_t row_off = s * tma_r;
#pragma unroll
              for (uint32_t atom = 0u; atom < 9u; ++atom) {
                tma_load_3d(
                    &smem.kv_swz[st][atom][row_off][0], &kv_tmap,
                    static_cast<int32_t>(atom * 64u), static_cast<int32_t>(tok_offs[s]),
                    phys_blks[s], &smem.mbar_kv_full[st]);
              }
            }
          }
        }
        __syncwarp();
      }
    }
  }
  // =========================================================================
  // ROLE 2: Warp 9 (1 lane) — SM103 `tcgen05.mma` BF16 QK + PV Issuer
  // =========================================================================
  else if (warp == 9u) {
    if (elect_one_lane()) {
      constexpr uint32_t idesc_qk = make_mma_inst_desc_bf16(kBM, kBN, Major::K, Major::K);
      constexpr uint32_t idesc_pv = make_mma_inst_desc_bf16(kBM, 256u, Major::K, Major::MN);
      const uint32_t qb_base = to_shared(&smem.q_b[0][0][0]);
      const uint32_t kv_base[2] = {
          to_shared(&smem.kv_swz[0][0][0][0]), to_shared(&smem.kv_swz[1][0][0][0])};

      mbar_wait_parity(&smem.mbar_q_ready, 0u);
      tcgen05_fence_after_thread_sync();

      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        mbar_wait_parity(&smem.mbar_kv_clean[st], kv_par);
        tcgen05_fence_after_thread_sync();

        const uint32_t kb = kv_base[st];
        // QK dims 0..255: Q_a (TMEM) @ kv_swz[st][0..3]
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint64_t db = make_mma_smem_desc(kb + (k16 >> 2) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQa + k16 * 8u, db, idesc_qk, k16 ? 1u : 0u);
        }
        // QK dims 256..511: Q_b (SMEM) @ kv_swz[st][4..7]
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint64_t da = make_mma_smem_desc(qb_base + (k16 >> 2) * 16384u + (k16 & 3u) * 32u, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(kb + (4u + (k16 >> 2)) * 8192u + (k16 & 3u) * 32u, 0u, 1024u);
          tcgen05_mma_f16_ss(tmem_base + kTmemS, da, db, idesc_qk, 1u);
        }
        // QK dims 512..575: Q_pe (TMEM) @ kv_swz[st][8]
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(kb + 8u * 8192u + k16 * 32u, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQpe + k16 * 8u, db, idesc_qk, 1u);
        }
        tcgen05_commit_arrive(&smem.mbar_qk_done);

        mbar_wait_parity(&smem.mbar_p_ready, c & 1u);
        tcgen05_fence_after_thread_sync();

        const uint32_t v_buf = kb + v_half * 4u * 8192u;
        const bool has_prev = (c > 0u);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(v_buf + k16 * 2048u, 8192u, 1024u);
          tcgen05_mma_f16_ts(
              tmem_base + kTmemO, tmem_base + kTmemP + k16 * 8u, db, idesc_pv,
              (has_prev || k16 != 0u) ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done);
        tcgen05_commit_arrive(&smem.mbar_kv_free[st]);
      }
    }
  } else {
    // Cooperative 256-thread Q load (BF16 or FP8->BF16) into TMEM Q_a, Q_pe + SMEM q_b
    const uint8_t* q_req = p.q_bytes + int64_t(b) * p.q_req_stride_bytes;
    uint4* q_stage = &smem.q_b[0][0][0];
    uint4* qpe_stage = &smem.kv_swz[0][0][0][0];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    if (p.q_is_fp8 == 0u) {
#pragma unroll
      for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        const bool valid = (r < m_valid);
        const void* gptr = q_req;
        if (valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
                 int64_t(v) * 16LL;
        }
        cp_async_cg_16_zfill(&q_stage[r * 32u + (v ^ (r & 31u))], gptr, valid);
      }
#pragma unroll
      for (uint32_t iter = 0u; iter < 4u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 3;
        const uint32_t v = idx & 7u;
        const bool valid = (r < m_valid);
        const void* gptr = q_req;
        if (valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
                 1024LL + int64_t(v) * 16LL;
        }
        cp_async_cg_16_zfill(&qpe_stage[r * 8u + (v ^ (r & 7u))], gptr, valid);
      }
      cp_async_commit();
      cp_async_wait_all();
    } else {
#pragma unroll
      for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        uint4 val = zero4;
        if (r < m_valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          const uint8_t* gp = q_req + int64_t(qi) * p.q_tok_stride_bytes +
                              int64_t(hi) * p.q_head_stride_bytes + int64_t(v) * 8LL;
          val = fp8x8_to_bf16x8_exact(*reinterpret_cast<const uint2*>(gp));
        }
        q_stage[r * 32u + (v ^ (r & 31u))] = val;
      }
#pragma unroll
      for (uint32_t iter = 0u; iter < 4u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 3;
        const uint32_t v = idx & 7u;
        uint4 val = zero4;
        if (r < m_valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          const uint8_t* gp = q_req + int64_t(qi) * p.q_tok_stride_bytes +
                              int64_t(hi) * p.q_head_stride_bytes + 512LL + int64_t(v) * 8LL;
          val = fp8x8_to_bf16x8_exact(*reinterpret_cast<const uint2*>(gp));
        }
        qpe_stage[r * 8u + (v ^ (r & 7u))] = val;
      }
    }
    bar_sync(1u, 256u);

    if (warp < 4u) {
      const uint32_t lane_hi = (warp * 32u) << 16;
      uint32_t qb[64];
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + (v ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + ((16u + v) ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa + 64u, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 8u; ++v) {
        const uint4 w = qpe_stage[tid * 8u + (v ^ (tid & 7u))];
        qb[4u * v + 0u] = w.x; qb[4u * v + 1u] = w.y; qb[4u * v + 2u] = w.z; qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x32(tmem_base + lane_hi + kTmemQpe, qb);
      tcgen05_wait_st();
      tcgen05_fence_before_thread_sync();
    }
    bar_sync(1u, 256u);

    if (p.q_is_fp8 == 0u) {
#pragma unroll
      for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        const uint32_t atom = v >> 3;
        const uint32_t vin = v & 7u;
        const bool valid = (r < m_valid);
        const void* gptr = q_req;
        if (valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          gptr = q_req + int64_t(qi) * p.q_tok_stride_bytes + int64_t(hi) * p.q_head_stride_bytes +
                 512LL + int64_t(v) * 16LL;
        }
        cp_async_cg_16_zfill(&smem.q_b[atom][r][vin ^ (r & 7u)], gptr, valid);
      }
      cp_async_commit();
      cp_async_wait_all();
    } else {
#pragma unroll
      for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t idx = iter * 256u + tid;
        const uint32_t r = idx >> 5;
        const uint32_t v = idx & 31u;
        const uint32_t atom = v >> 3;
        const uint32_t vin = v & 7u;
        uint4 val = zero4;
        if (r < m_valid) {
          const uint32_t mg = m_start + r;
          const uint32_t qi = mg / p.H;
          const uint32_t hi = mg - qi * p.H;
          const uint8_t* gp = q_req + int64_t(qi) * p.q_tok_stride_bytes +
                              int64_t(hi) * p.q_head_stride_bytes + 256LL + int64_t(v) * 8LL;
          val = fp8x8_to_bf16x8_exact(*reinterpret_cast<const uint2*>(gp));
        }
        smem.q_b[atom][r][vin ^ (r & 7u)] = val;
      }
    }
    fence_proxy_async_shared();
    mbar_arrive(&smem.mbar_q_ready);

    // -----------------------------------------------------------------------
    // WG1 (Warps 4..7, 128t): NaN-safe tail zeroer (0 work on full tiles!) +
    //                         cp.async SW128 loader when tma_rows == 0
    // -----------------------------------------------------------------------
    if (warp >= 4u) {
      const uint32_t tid128 = tid - 128u;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const uint32_t kv_par = (c >> 1) & 1u;
        if (p.tma_rows == 0u) {
          if (c >= 2u) mbar_wait_parity(&smem.mbar_kv_free[st], ((c - 2u) >> 1) & 1u);
          const uint32_t k_start = (split_tile_start + c) * kBN;
          if (tid128 < 32u) {
            int64_t d0, d1;
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + tid128, cta_kv_end, d0));
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, resolve_paged_kv_row(p, bt_row, k_start + tid128 + 32u, cta_kv_end, d1));
            if (tid128 == 0u) { smem.valid_mask[st][0] = m0; smem.valid_mask[st][1] = m1; }
          }
          // 64 rows x 72 uint4 = 4608 uint4 / 128 threads = 36 iters
#pragma unroll
          for (uint32_t iter = 0u; iter < 36u; ++iter) {
            const uint32_t idx = iter * 128u + tid128;
            const uint32_t r = idx / 72u;
            const uint32_t v = idx - r * 72u;
            const uint32_t atom = v >> 3;
            const uint32_t vin = v & 7u;
            int64_t row_off = 0;
            const bool valid = resolve_paged_kv_row(p, bt_row, k_start + r, cta_kv_end, row_off);
            const void* gptr = valid ? static_cast<const void*>(p.kv_cache + row_off + int64_t(v) * 16LL)
                                     : static_cast<const void*>(p.q_bytes);
            cp_async_cg_16_zfill(&smem.kv_swz[st][atom][r][vin ^ (r & 7u)], gptr, valid);
          }
          cp_async_commit();
          cp_async_wait_all();
          fence_proxy_async_shared();
          mbar_arrive(&smem.mbar_kv_clean[st]);
        } else {
          mbar_wait_parity(&smem.mbar_kv_full[st], kv_par);
          const uint32_t m0 = smem.valid_mask[st][0];
          const uint32_t m1 = smem.valid_mask[st][1];
          // Only zero invalid/tail V rows if any row in this 64-key chunk is invalid (0 cost on full chunks!)
          if ((m0 & m1) != 0xFFFFFFFFu) {
            const uint32_t v = tid128 & 31u;
            const uint32_t r_base = tid128 >> 5;
            const uint32_t atom = v_half * 4u + (v >> 3);
            const uint32_t vin = v & 7u;
            for (uint32_t r = r_base; r < kBN; r += 4u) {
              if ((((r < 32u ? m0 : m1) >> (r & 31u)) & 1u) == 0u) {
                smem.kv_swz[st][atom][r][vin ^ (r & 7u)] = zero4;
              }
            }
            fence_proxy_async_shared();
          }
          mbar_arrive(&smem.mbar_kv_clean[st]);
        }
      }
    }
    // -----------------------------------------------------------------------
    // WG0 (Warps 0..3, 128t): Delayed-Rescale Softmax + Coalesced Epilogue
    // -----------------------------------------------------------------------
    else {
      const uint32_t lane_hi = (warp * 32u) << 16;
      const float qs = (p.q_is_fp8 != 0u && p.q_scale != nullptr) ? __ldg(p.q_scale) : 1.0f;
      const float sc_log2 = p.sm_scale_log2 * qs;
      int32_t my_lim = 0;
      if (tid < m_valid) {
        if constexpr (kCausal) {
          const int32_t qi = static_cast<int32_t>((m_start + tid) / p.H);
          const int32_t l = seq_len - static_cast<int32_t>(p.Q) + 1 + qi;
          my_lim = (l > 0) ? l : 0;
        } else {
          my_lim = seq_len;
        }
      }

      float m_run = -INFINITY;
      float l_run = 0.0f;
      for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t st = c & 1u;
        const int32_t k_base = static_cast<int32_t>((split_tile_start + c) * kBN);
        mbar_wait_parity(&smem.mbar_qk_done, c & 1u);
        tcgen05_fence_after_thread_sync();

        const uint32_t m0 = smem.valid_mask[st][0];
        const uint32_t m1 = smem.valid_mask[st][1];
        uint32_t s_raw[64];
        tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemS, s_raw);
        tcgen05_wait_ld();

        const int32_t rel_lim = my_lim - k_base;
        uint32_t cm0 = m0, cm1 = m1;
        if constexpr (kCausal) {
          if (rel_lim <= 0) { cm0 = 0u; cm1 = 0u; }
          else if (rel_lim < 32) { cm0 &= (1u << static_cast<uint32_t>(rel_lim)) - 1u; cm1 = 0u; }
          else if (rel_lim < 64) { cm1 &= (1u << static_cast<uint32_t>(rel_lim - 32)) - 1u; }
        }

        float s_val[64];
        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if ((cm0 & cm1) == 0xFFFFFFFFu) {
          const float2 sc2 = make_float2(sc_log2, sc_log2);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 f01 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 0u]), __uint_as_float(s_raw[j + 1u])), sc2);
            const float2 f23 = mul_f32x2(
                make_float2(__uint_as_float(s_raw[j + 2u]), __uint_as_float(s_raw[j + 3u])), sc2);
            s_val[j + 0u] = f01.x; s_val[j + 1u] = f01.y;
            s_val[j + 2u] = f23.x; s_val[j + 3u] = f23.y;
            tm0 = fmaxf(tm0, f01.x); tm1 = fmaxf(tm1, f01.y);
            tm2 = fmaxf(tm2, f23.x); tm3 = fmaxf(tm3, f23.y);
          }
        } else {
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const uint32_t mw = (j < 32u) ? cm0 : cm1;
            const uint32_t sh = j & 31u;
            const float v0 = ((mw >> (sh + 0u)) & 1u) ? (__uint_as_float(s_raw[j + 0u]) * sc_log2) : -INFINITY;
            const float v1 = ((mw >> (sh + 1u)) & 1u) ? (__uint_as_float(s_raw[j + 1u]) * sc_log2) : -INFINITY;
            const float v2 = ((mw >> (sh + 2u)) & 1u) ? (__uint_as_float(s_raw[j + 2u]) * sc_log2) : -INFINITY;
            const float v3 = ((mw >> (sh + 3u)) & 1u) ? (__uint_as_float(s_raw[j + 3u]) * sc_log2) : -INFINITY;
            s_val[j + 0u] = v0; s_val[j + 1u] = v1; s_val[j + 2u] = v2; s_val[j + 3u] = v3;
            tm0 = fmaxf(tm0, v0); tm1 = fmaxf(tm1, v1); tm2 = fmaxf(tm2, v2); tm3 = fmaxf(tm3, v3);
          }
        }
        const float tile_m = fmaxf(fmaxf(tm0, tm1), fmaxf(tm2, tm3));

        const bool has_v = (tile_m > -INFINITY);
        bool do_rescale = false;
        float m_new = m_run;
        float alpha = 1.0f;
        if (has_v) {
          if (m_run == -INFINITY) m_new = tile_m;
          else if (tile_m > m_run + kRescaleDeltaLog2) {
            m_new = tile_m;
            alpha = exp2_fast(m_run - m_new);
            do_rescale = true;
          }
        }

        uint32_t p_bf16[32];
        if (has_v) {
          const float2 neg_m2 = make_float2(-m_new, -m_new);
          float2 l_acc0 = make_float2(0.0f, 0.0f);
          float2 l_acc1 = make_float2(0.0f, 0.0f);
#pragma unroll
          for (uint32_t j = 0u; j < 64u; j += 4u) {
            const float2 d01 = add_f32x2(make_float2(s_val[j + 0u], s_val[j + 1u]), neg_m2);
            const float2 d23 = add_f32x2(make_float2(s_val[j + 2u], s_val[j + 3u]), neg_m2);
            const float p0 = exp2_fast(d01.x);
            const float p1 = exp2_fast(d01.y);
            const float p2 = exp2_fast(d23.x);
            const float p3 = exp2_fast(d23.y);
            l_acc0 = add_f32x2(l_acc0, make_float2(p0, p1));
            l_acc1 = add_f32x2(l_acc1, make_float2(p2, p3));
            p_bf16[(j >> 1) + 0u] = pack_bf16x2(p0, p1);
            p_bf16[(j >> 1) + 1u] = pack_bf16x2(p2, p3);
          }
          const float2 l_tot = add_f32x2(l_acc0, l_acc1);
          l_run = l_run * alpha + (l_tot.x + l_tot.y);
          m_run = m_new;
        } else {
#pragma unroll
          for (uint32_t k = 0u; k < 32u; ++k) p_bf16[k] = 0u;
        }

        tcgen05_st_32x32b_x32(tmem_base + lane_hi + kTmemP, p_bf16);
        if (c > 0u && __any_sync(0xFFFFFFFFu, do_rescale)) {
          mbar_wait_parity(&smem.mbar_pv_done, (c - 1u) & 1u);
          tcgen05_fence_after_thread_sync();
          const float2 a2 = make_float2(alpha, alpha);
#pragma unroll 1
          for (uint32_t sub = 0u; sub < 4u; ++sub) {
            uint32_t o_buf[64];
            tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
            tcgen05_wait_ld();
#pragma unroll
            for (uint32_t k = 0u; k < 64u; k += 2u) {
              const float2 r = mul_f32x2(make_float2(__uint_as_float(o_buf[k]), __uint_as_float(o_buf[k + 1u])), a2);
              o_buf[k] = __float_as_uint(r.x); o_buf[k + 1u] = __float_as_uint(r.y);
            }
            tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemO + sub * 64u, o_buf);
          }
        }
        tcgen05_wait_st();
        tcgen05_fence_before_thread_sync();
        mbar_arrive(&smem.mbar_p_ready);
      }

      mbar_wait_parity(&smem.mbar_pv_done, (num_chunks - 1u) & 1u);
      tcgen05_fence_after_thread_sync();
      dense_mla_epilogue(
          p, q_stage, tmem_base, lane_hi, tid, b, m_start, m_valid, m_total,
          v_half, split_id, num_chunks, m_run, l_run, 1.0f);
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kTmemCols);
    if (lane == 0u) {
      pdl_launch_dependents();
    }
  }
#else
  (void)kv_tmap;
  (void)p;
#endif
}

#endif  // LAOYAO_DENSE_MLA_KV_FP8

// ---------------------------------------------------------------------------
// Stage 2: Split-KV LSE Online-Softmax Reduction (64 threads/CTA -> 128b stores)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(64, 4) void dense_mla_split_reduce_kernel(DenseMlaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ float s_lse[kMaxSplits];
  __shared__ float s_w[kMaxSplits];

  const int64_t bqh = static_cast<int64_t>(blockIdx.x);
  const int64_t qh = int64_t(p.Q) * int64_t(p.H);
  const uint32_t b = static_cast<uint32_t>(bqh / qh);
  const uint32_t rem = static_cast<uint32_t>(bqh - int64_t(b) * qh);
  const uint32_t qi = rem / p.H;
  const uint32_t hi = rem - qi * p.H;
  const uint32_t tid = threadIdx.x;

  pdl_wait();

  const float* lse_row = p.partial_lse + bqh * int64_t(p.num_splits);
  if (tid < p.num_splits) {
    s_lse[tid] = lse_row[tid];
  }
  __syncthreads();

  float max_lse = -INFINITY;
  for (uint32_t s = 0u; s < p.num_splits; ++s) {
    const float v = s_lse[s];
    if (isfinite(v)) {
      max_lse = fmaxf(max_lse, v);
    }
  }

  __nv_bfloat16* out_row = p.out + int64_t(b) * p.out_req_stride +
                           int64_t(qi) * p.out_tok_stride + int64_t(hi) * p.out_head_stride;

  if (!isfinite(max_lse)) {
    *reinterpret_cast<uint4*>(out_row + tid * 8u) = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0u && p.out_lse != nullptr) {
      p.out_lse[int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
                int64_t(hi) * p.lse_head_stride] = -INFINITY;
    }
    pdl_launch_dependents();
    return;
  }

  if (tid < p.num_splits) {
    const float v = s_lse[tid];
    s_w[tid] = isfinite(v) ? expf(v - max_lse) : 0.0f;
  }
  __syncthreads();

  float denom = 0.0f;
  for (uint32_t s = 0u; s < p.num_splits; ++s) {
    denom += s_w[s];
  }
  const float inv_denom = 1.0f / denom;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  const float* po_base = p.partial_o + bqh * int64_t(p.num_splits) * int64_t(kDimV);
  const uint32_t d_off = tid * 8u;

  for (uint32_t s = 0u; s < p.num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const float* po = po_base + int64_t(s) * int64_t(kDimV) + d_off;
    const float4 lo = *reinterpret_cast<const float4*>(po);
    const float4 hi4 = *reinterpret_cast<const float4*>(po + 4u);
    acc0 = fmaf(w, lo.x, acc0);
    acc1 = fmaf(w, lo.y, acc1);
    acc2 = fmaf(w, lo.z, acc2);
    acc3 = fmaf(w, lo.w, acc3);
    acc4 = fmaf(w, hi4.x, acc4);
    acc5 = fmaf(w, hi4.y, acc5);
    acc6 = fmaf(w, hi4.z, acc6);
    acc7 = fmaf(w, hi4.w, acc7);
  }

  const uint4 packed = make_uint4(
      pack_bf16x2(acc0 * inv_denom, acc1 * inv_denom),
      pack_bf16x2(acc2 * inv_denom, acc3 * inv_denom),
      pack_bf16x2(acc4 * inv_denom, acc5 * inv_denom),
      pack_bf16x2(acc6 * inv_denom, acc7 * inv_denom));
  *reinterpret_cast<uint4*>(out_row + d_off) = packed;

  if (tid == 0u && p.out_lse != nullptr) {
    p.out_lse[int64_t(b) * p.lse_req_stride + int64_t(qi) * p.lse_tok_stride +
              int64_t(hi) * p.lse_head_stride] = max_lse + logf(denom);
  }
  pdl_launch_dependents();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Caching, 3D TMA Descriptor Builder, Launch Dispatch & TVM-FFI Entrypoint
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

inline uint32_t select_tma_rows(uint32_t block_size) {
  if ((block_size & 63u) == 0u) return 64u;
  if ((block_size & 31u) == 0u) return 32u;
  if ((block_size & 15u) == 0u) return 16u;
  if ((block_size & 7u) == 0u) return 8u;
  return 0u;
}

inline CUtensorMap make_kv_tmap_3d(
    const void* base,
    int64_t num_blocks,
    uint32_t block_size,
    int64_t block_stride_bytes,
    uint32_t tma_rows) {
  CUtensorMap tmap{};
  if (tma_rows == 0u || num_blocks <= 0) return tmap;
  const cuuint64_t gdim[3] = {
      static_cast<cuuint64_t>(kDimTotal),
      static_cast<cuuint64_t>(block_size),
      static_cast<cuuint64_t>(num_blocks),
  };
  const cuuint64_t gstride[2] = {
      static_cast<cuuint64_t>(kKvRowBytes),
      static_cast<cuuint64_t>(block_stride_bytes),
  };
  const cuuint32_t bdim[3] = {
      kKvFp8 ? 128u : 64u,
      tma_rows,
      1u,
  };
  const cuuint32_t estride[3] = {1u, 1u, 1u};
  const CUresult res = cuTensorMapEncodeTiled(
      &tmap,
      kKvFp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3u,
      const_cast<void*>(base),
      gdim,
      gstride,
      bdim,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(res, CUDA_SUCCESS);
  return tmap;
}

inline void launch_stage2(const DenseMlaParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.B * p.Q * p.H, 1u, 1u);
  cfg.blockDim = dim3(64u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dense_mla_split_reduce_kernel, p));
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

void RunDenseMlaFwd(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView q_scale,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out_lse,
    tvm::ffi::TensorView workspace_u8,
    double sm_scale,
    int64_t block_stride_bytes,
    int32_t q_is_fp8,
    int32_t has_q_scale,
    int32_t has_k_scale,
    int32_t causal,
    int32_t has_out_lse,
    int32_t num_splits) {
  TVM_FFI_ICHECK_EQ(q.device().device_type, kDLCUDA);
  const int dev_id = q.device().device_id;

  if (q_is_fp8 != 0) {
    TVM_FFI_ICHECK(is_u8(q));
  } else {
    TVM_FFI_ICHECK(is_bf16(q));
  }
  TVM_FFI_ICHECK(is_bf16(out));
  TVM_FFI_ICHECK(is_i32(block_table) && is_i32(seq_lens));
  TVM_FFI_ICHECK(is_u8(workspace_u8));

  TVM_FFI_ICHECK_EQ(seq_lens.ndim(), 1);
  TVM_FFI_ICHECK(seq_lens.IsContiguous());
  const int64_t B64 = seq_lens.size(0);
  TVM_FFI_ICHECK_GE(B64, 0);

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  TVM_FFI_ICHECK_EQ(block_table.size(0), B64);
  const int64_t max_blk64 = block_table.size(1);
  TVM_FFI_ICHECK_GE(max_blk64, 0);
  TVM_FFI_ICHECK(max_blk64 <= 1 || block_table.stride(1) == 1);

  const int64_t q_elem_bytes = (q_is_fp8 != 0) ? 1LL : 2LL;
  int64_t Q64 = 0, H64 = 0;
  int64_t q_req_sb = 0, q_tok_sb = 0, q_head_sb = 0;
  if (q.ndim() == 4) {
    TVM_FFI_ICHECK_EQ(q.size(0), B64);
    Q64 = q.size(1);
    H64 = q.size(2);
    TVM_FFI_ICHECK_EQ(q.size(3), static_cast<int64_t>(kDimTotal));
    TVM_FFI_ICHECK_EQ(q.stride(3), 1);
    q_req_sb = q.stride(0) * q_elem_bytes;
    q_tok_sb = q.stride(1) * q_elem_bytes;
    q_head_sb = q.stride(2) * q_elem_bytes;
  } else {
    TVM_FFI_ICHECK_EQ(q.ndim(), 3);
    const int64_t T64 = q.size(0);
    H64 = q.size(1);
    TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kDimTotal));
    TVM_FFI_ICHECK_EQ(q.stride(2), 1);
    if (B64 == 0) {
      TVM_FFI_ICHECK_EQ(T64, 0);
      Q64 = 0;
    } else {
      TVM_FFI_ICHECK_EQ(T64 % B64, 0);
      Q64 = T64 / B64;
    }
    q_tok_sb = q.stride(0) * q_elem_bytes;
    q_req_sb = Q64 * q_tok_sb;
    q_head_sb = q.stride(1) * q_elem_bytes;
  }
  TVM_FFI_ICHECK_GE(Q64, 0);
  TVM_FFI_ICHECK_GE(H64, 1);

  TVM_FFI_ICHECK_EQ(kv_cache.ndim(), 3);
  const int64_t num_blocks64 = kv_cache.size(0);
  const int64_t block_size64 = kv_cache.size(1);
  TVM_FFI_ICHECK_GE(block_size64, 1);
  TVM_FFI_ICHECK_EQ(kv_cache.stride(2), 1);
  if constexpr (kKvFp8) {
    TVM_FFI_ICHECK(is_u8(kv_cache));
    TVM_FFI_ICHECK_EQ(kv_cache.size(2), 576);
    TVM_FFI_ICHECK_EQ(kv_cache.stride(1), 576);
  } else {
    TVM_FFI_ICHECK(is_bf16(kv_cache) || is_u8(kv_cache));
    if (is_bf16(kv_cache)) {
      TVM_FFI_ICHECK_EQ(kv_cache.size(2), 576);
      TVM_FFI_ICHECK_EQ(kv_cache.stride(1), 576);
    } else {
      TVM_FFI_ICHECK_EQ(kv_cache.size(2), 1152);
      TVM_FFI_ICHECK_EQ(kv_cache.stride(1), 1152);
    }
  }
  TVM_FFI_ICHECK_GE(block_stride_bytes, block_size64 * static_cast<int64_t>(kKvRowBytes));
  TVM_FFI_ICHECK_EQ(block_stride_bytes & 15LL, 0LL);

  int64_t out_req_s = 0, out_tok_s = 0, out_head_s = 0;
  if (out.ndim() == 4) {
    TVM_FFI_ICHECK_EQ(out.size(0), B64);
    TVM_FFI_ICHECK_EQ(out.size(1), Q64);
    TVM_FFI_ICHECK_EQ(out.size(2), H64);
    TVM_FFI_ICHECK_EQ(out.size(3), static_cast<int64_t>(kDimV));
    TVM_FFI_ICHECK_EQ(out.stride(3), 1);
    out_req_s = out.stride(0);
    out_tok_s = out.stride(1);
    out_head_s = out.stride(2);
  } else {
    TVM_FFI_ICHECK_EQ(out.ndim(), 3);
    TVM_FFI_ICHECK_EQ(out.size(0), B64 * Q64);
    TVM_FFI_ICHECK_EQ(out.size(1), H64);
    TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kDimV));
    TVM_FFI_ICHECK_EQ(out.stride(2), 1);
    out_tok_s = out.stride(0);
    out_req_s = Q64 * out_tok_s;
    out_head_s = out.stride(1);
  }

  int64_t lse_req_s = 0, lse_tok_s = 0, lse_head_s = 0;
  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(is_fp32(out_lse));
    if (out_lse.ndim() == 3) {
      TVM_FFI_ICHECK_EQ(out_lse.size(0), B64);
      TVM_FFI_ICHECK_EQ(out_lse.size(1), Q64);
      TVM_FFI_ICHECK_EQ(out_lse.size(2), H64);
      lse_req_s = out_lse.stride(0);
      lse_tok_s = out_lse.stride(1);
      lse_head_s = out_lse.stride(2);
    } else {
      TVM_FFI_ICHECK_EQ(out_lse.ndim(), 2);
      TVM_FFI_ICHECK_EQ(out_lse.size(0), B64 * Q64);
      TVM_FFI_ICHECK_EQ(out_lse.size(1), H64);
      lse_tok_s = out_lse.stride(0);
      lse_req_s = Q64 * lse_tok_s;
      lse_head_s = out_lse.stride(1);
    }
  }

  if (has_q_scale != 0) TVM_FFI_ICHECK(is_fp32(q_scale) && q_scale.numel() == 1);
  if (has_k_scale != 0) TVM_FFI_ICHECK(is_fp32(k_scale) && k_scale.numel() == 1);
  TVM_FFI_ICHECK_GE(num_splits, 1);
  TVM_FFI_ICHECK_LE(num_splits, static_cast<int32_t>(kMaxSplits));
  TVM_FFI_ICHECK(std::isfinite(sm_scale));

  if (B64 == 0 || Q64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15ull, 0ull);
  TVM_FFI_ICHECK(B64 <= 1 || (static_cast<uint64_t>(q_req_sb) & 15ull) == 0ull);
  TVM_FFI_ICHECK(Q64 <= 1 || (static_cast<uint64_t>(q_tok_sb) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || (static_cast<uint64_t>(q_head_sb) & 15ull) == 0ull);
  if (num_blocks64 > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 15u, 0u);
  }
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK(B64 <= 1 || ((static_cast<uint64_t>(out_req_s) * 2ull) & 15ull) == 0ull);
  TVM_FFI_ICHECK(Q64 <= 1 || ((static_cast<uint64_t>(out_tok_s) * 2ull) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(out_head_s) * 2ull) & 15ull) == 0ull);

  float* partial_o_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (num_splits > 1) {
    TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
    const uint64_t bqh64 =
        static_cast<uint64_t>(B64) * static_cast<uint64_t>(Q64) * static_cast<uint64_t>(H64);
    const uint64_t po_bytes =
        align_up_256(bqh64 * static_cast<uint64_t>(num_splits) * kDimV * sizeof(float));
    const uint64_t plse_bytes =
        align_up_256(bqh64 * static_cast<uint64_t>(num_splits) * sizeof(float));
    const uint64_t need_bytes = po_bytes + plse_bytes + 256ull;
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), need_bytes);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t aligned_addr = (raw_addr + 255u) & ~uintptr_t(255u);
    partial_o_ptr = reinterpret_cast<float*>(aligned_addr);
    partial_lse_ptr = reinterpret_cast<float*>(aligned_addr + po_bytes);
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t bs = static_cast<uint32_t>(block_size64);
  int32_t bs_shift = -1;
  uint32_t bs_mask = 0u;
  if ((bs & (bs - 1u)) == 0u) {
    bs_shift = __builtin_ctz(bs);
    bs_mask = bs - 1u;
  }

  DenseMlaParams params{};
  params.q_bytes = static_cast<const uint8_t*>(q.data_ptr());
  params.kv_cache = static_cast<const uint8_t*>(kv_cache.data_ptr());
  params.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
  params.q_scale = (has_q_scale != 0) ? static_cast<const float*>(q_scale.data_ptr()) : nullptr;
  params.k_scale = (has_k_scale != 0) ? static_cast<const float*>(k_scale.data_ptr()) : nullptr;
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  params.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  params.partial_o = partial_o_ptr;
  params.partial_lse = partial_lse_ptr;

  params.q_req_stride_bytes = q_req_sb;
  params.q_tok_stride_bytes = q_tok_sb;
  params.q_head_stride_bytes = q_head_sb;
  params.bt_req_stride = block_table.stride(0);
  params.out_req_stride = out_req_s;
  params.out_tok_stride = out_tok_s;
  params.out_head_stride = out_head_s;
  params.lse_req_stride = lse_req_s;
  params.lse_tok_stride = lse_tok_s;
  params.lse_head_stride = lse_head_s;
  params.block_stride_bytes = block_stride_bytes;

  params.B = static_cast<uint32_t>(B64);
  params.Q = static_cast<uint32_t>(Q64);
  params.H = static_cast<uint32_t>(H64);
  params.max_blocks_per_req = static_cast<uint32_t>(max_blk64);
  params.block_size = bs;
  params.block_size_shift = bs_shift;
  params.block_size_mask = bs_mask;
  params.tma_rows = (num_blocks64 > 0) ? select_tma_rows(bs) : 0u;
  params.num_splits = static_cast<uint32_t>(num_splits);
  params.num_m_tiles = div_ceil_u32(params.Q * params.H, kBM);
  params.sm_scale_log2 = static_cast<float>(sm_scale * static_cast<double>(kLog2E));
  params.q_is_fp8 = (q_is_fp8 != 0) ? 1u : 0u;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(params.B * params.num_m_tiles * 2u, params.num_splits, 1u);
  cfg.blockDim = dim3(kNumThreads, 1u, 1u);
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

#if LAOYAO_DENSE_MLA_KV_FP8 != 0
  if (q_is_fp8 != 0) {
    constexpr size_t kSmem = sizeof(DenseMlaFp8QFp8KvSmem);
    cfg.dynamicSmemBytes = kSmem;
    const CUtensorMap tmap =
        make_kv_tmap_3d(params.kv_cache, num_blocks64, bs, block_stride_bytes, params.tma_rows);
    if (causal != 0) {
      ensure_smem_configured<dense_mla_fp8q_fp8kv_kernel<true>>(dev_id, kSmem);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dense_mla_fp8q_fp8kv_kernel<true>, tmap, params));
    } else {
      ensure_smem_configured<dense_mla_fp8q_fp8kv_kernel<false>>(dev_id, kSmem);
      TVM_FFI_CHECK_CUDA_ERROR(
          cudaLaunchKernelEx(&cfg, dense_mla_fp8q_fp8kv_kernel<false>, tmap, params));
    }
  } else {
    constexpr size_t kSmem = sizeof(DenseMlaBf16QFp8KvSmem);
    cfg.dynamicSmemBytes = kSmem;
    if (causal != 0) {
      ensure_smem_configured<dense_mla_bf16q_fp8kv_kernel<true>>(dev_id, kSmem);
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dense_mla_bf16q_fp8kv_kernel<true>, params));
    } else {
      ensure_smem_configured<dense_mla_bf16q_fp8kv_kernel<false>>(dev_id, kSmem);
      TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dense_mla_bf16q_fp8kv_kernel<false>, params));
    }
  }
#else
  constexpr size_t kSmem = sizeof(DenseMlaBf16KvSmem);
  cfg.dynamicSmemBytes = kSmem;
  const CUtensorMap tmap =
      make_kv_tmap_3d(params.kv_cache, num_blocks64, bs, block_stride_bytes, params.tma_rows);
  if (causal != 0) {
    ensure_smem_configured<dense_mla_bf16kv_kernel<true>>(dev_id, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dense_mla_bf16kv_kernel<true>, tmap, params));
  } else {
    ensure_smem_configured<dense_mla_bf16kv_kernel<false>>(dev_id, kSmem);
    TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dense_mla_bf16kv_kernel<false>, tmap, params));
  }
#endif

  if (params.num_splits > 1u) {
    launch_stage2(params, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDenseMlaFwd);
