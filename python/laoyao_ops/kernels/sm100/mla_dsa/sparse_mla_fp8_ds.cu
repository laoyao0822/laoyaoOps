// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for Sparse MLA `fp8_ds_mla` (656B/tok)
// (`sparse_mla_fwd_fp8_ds`):
//
// Exact `fp8_ds_mla` 656-byte/token physical cache layout:
//   - Bytes   0..511 : 512 x float8_e4m3fn quantized NoPE latent (4 tiles of 128 elements)
//   - Bytes 512..527 :   4 x float32 per-128-tile dequantization scales (s0, s1, s2, s3)
//   - Bytes 528..655 :  64 x bfloat16 unquantized RoPE (k_pe)
//   - Physical addressing with explicit `block_stride_bytes` and `block_stride_rows`:
//       block_idx   = idx / block_stride_rows
//       tok_off     = idx % block_stride_rows
//       byte_offset = block_idx * block_stride_bytes + tok_off * 656
//
// SM103 2-Warpgroup Warp-Specialized `tcgen05.mma` + 1D TMA Architecture (320 threads = 10 warps):
//   - Warps 0..3 (WG0, 128t): Coalesced Q load (with WG1), 100% thread-local delayed-rescale
//                             online softmax (zero warp shuffles, skips ~98% of TMEM O rescales),
//                             and coalesced SMEM-staged epilogue.
//   - Warps 4..7 (WG1, 128t): Dedicated FP8->BF16 dequant warpgroup (`cvt.rn.bf16x2.e4m3x2` +
//                             `mul.rn.bf16x2` with 4x batched LDS ILP); overlaps `k_other` + `k_pe`
//                             dequant 100% behind WG0 Softmax + Warp 9 PV!
//   - Warp 8 (32t)          : 2-stage 1D TMA `cp.async.bulk` 656B KV gather producer.
//   - Warp 9 (1 lane)       : `tcgen05.mma.cta_group::1.kind::f16` QK (36 MMAs) + PV (4 MMAs).
//   - Single-wave-capped Split-KV + PDL-chained Stage 2 FP32 combine kernel.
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

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

constexpr uint32_t kDimTotal = 576u;
constexpr uint32_t kDimV = 512u;
constexpr uint32_t kDsRowBytes = 656u;
constexpr uint32_t kBM = 128u;
constexpr uint32_t kBN = 64u;
constexpr uint32_t kNumThreads = 320u;  // 10 warps: WG0 (4w math) + WG1 (4w deq) + w8 (TMA) + w9 (MMA)
constexpr uint32_t kMaxSplits = 64u;
constexpr uint32_t kMaxCachedDevices = 64u;

constexpr uint32_t kTmemCols = 512u;
constexpr uint32_t kTmemO = 0u;      // 256 cols: O [128, 256] FP32
constexpr uint32_t kTmemS = 256u;    //  64 cols: S [128,  64] FP32
constexpr uint32_t kTmemP = 320u;    //  32 cols: P [128,  64] BF16
constexpr uint32_t kTmemQa = 352u;   // 128 cols: Q [128, 256] BF16 (dims 0..255)
constexpr uint32_t kTmemQpe = 480u;  //  32 cols: Q [128,  64] BF16 (dims 512..575)

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
// Exact delayed-rescale threshold in log2 units (exp2(8.0) = 256.0 << BF16 max 3.38e38).
constexpr float kRescaleDeltaLog2 = 8.0f;

struct SparseMlaDsParams {
  const __nv_bfloat16* q;
  const uint8_t* kv_cache;
  const int32_t* physical_topk;
  const int32_t* valid_counts;  // nullptr when not provided
  __nv_bfloat16* out;
  float* out_lse;      // nullptr when return_lse == 0
  float* partial_o;    // [T * H, num_splits, 512] FP32 when num_splits > 1
  float* partial_lse;  // [T * H, num_splits] FP32 when num_splits > 1

  int64_t q_tok_stride;
  int64_t q_head_stride;
  int64_t topk_tok_stride;
  int64_t out_tok_stride;
  int64_t out_head_stride;
  int64_t lse_tok_stride;
  int64_t lse_head_stride;
  int64_t block_stride_bytes;

  uint32_t T;
  uint32_t H;
  uint32_t K_topk;
  uint32_t block_stride_rows;
  int32_t block_stride_rows_shift;  // >= 0 if power-of-2, else -1
  uint32_t block_stride_rows_mask;
  uint32_t num_splits;
  uint32_t num_h_tiles;
  float sm_scale_log2;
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

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void bulk_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_shared(bar)) : "memory");
}

// ---- tcgen05 (cta_group::1, BF16 kind::f16) ----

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

__device__ __forceinline__ uint32_t cvt_mul_fp8x2_bf16x2(uint16_t fp8x2, uint32_t sc_bf2) {
  uint32_t bf2, out;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(fp8x2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(bf2), "r"(sc_bf2));
  return out;
}

__device__ __forceinline__ uint4 dequant_fp8x8_bf16_fast(uint2 fp8_8, float scale) {
  const uint32_t sc_bf2 = pack_bf16x2(scale, scale);
  return make_uint4(
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(fp8_8.x & 0xFFFFu), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(fp8_8.x >> 16), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(fp8_8.y & 0xFFFFu), sc_bf2),
      cvt_mul_fp8x2_bf16x2(static_cast<uint16_t>(fp8_8.y >> 16), sc_bf2));
}

__device__ __forceinline__ const uint8_t* ds_kv_row_ptr(const SparseMlaDsParams& p, int32_t idx) {
  const uint32_t u = static_cast<uint32_t>(idx);
  uint32_t blk, off;
  if (p.block_stride_rows_shift >= 0) {
    blk = u >> p.block_stride_rows_shift;
    off = u & p.block_stride_rows_mask;
  } else {
    blk = u / p.block_stride_rows;
    off = u - blk * p.block_stride_rows;
  }
  return p.kv_cache + int64_t(blk) * p.block_stride_bytes + int64_t(off) * int64_t(kDsRowBytes);
}

// 4-way ILP batched dequant of 256 FP8 dims -> SW128 [4][64][8] uint4 (128 threads, 4x4 rows).
__device__ __forceinline__ void dequant_half_to_sw128_128t(
    uint4 (&dst)[4][64][8],
    const uint8_t* raw_base,
    uint32_t mask0,
    uint32_t mask1,
    uint32_t d_half,
    uint32_t tid128) {
  const uint32_t v = tid128 & 31u;
  const uint32_t r0 = tid128 >> 5;  // 0..3
  const uint32_t atom = v >> 3;
  const uint32_t vin = v & 7u;
  const uint32_t raw_off = d_half * 256u + v * 8u;
  const uint32_t sc_off = 512u + (d_half * 2u + (v >> 4)) * 4u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (uint32_t blk = 0u; blk < 4u; ++blk) {
    const uint32_t rb = blk * 16u + r0;
    const uint32_t r[4] = {rb, rb + 4u, rb + 8u, rb + 12u};
    const uint32_t m_word = (rb < 32u) ? mask0 : mask1;
    uint2 fp8_v[4];
    float sc_v[4];
    bool vld[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      vld[i] = ((m_word >> (r[i] & 31u)) & 1u) != 0u;
      if (vld[i]) {
        const uint8_t* row = raw_base + r[i] * kDsRowBytes;
        fp8_v[i] = *reinterpret_cast<const uint2*>(row + raw_off);
        sc_v[i] = *reinterpret_cast<const float*>(row + sc_off);
      }
    }
    uint4 out_v[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      out_v[i] = vld[i] ? dequant_fp8x8_bf16_fast(fp8_v[i], sc_v[i]) : zero4;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      dst[atom][r[i]][vin ^ (r[i] & 7u)] = out_v[i];
    }
  }
}

// 256-thread (WG0 + WG1) 4-way ILP batched dequant of 256 FP8 dims -> SW128 [4][64][8] uint4
// (only 2 batches of 4 rows per thread = 8 rows/thread across 8 warps = 2 warps/scheduler!).
__device__ __forceinline__ void dequant_half_to_sw128_256t(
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
  const uint32_t sc_off = 512u + (d_half * 2u + (v >> 4)) * 4u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (uint32_t blk = 0u; blk < 2u; ++blk) {
    const uint32_t rb = blk * 32u + r0;
    const uint32_t r[4] = {rb, rb + 8u, rb + 16u, rb + 24u};
    const uint32_t m_word = (blk == 0u) ? mask0 : mask1;
    uint2 fp8_v[4];
    float sc_v[4];
    bool vld[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      vld[i] = ((m_word >> (r[i] & 31u)) & 1u) != 0u;
      if (vld[i]) {
        const uint8_t* row = raw_base + r[i] * kDsRowBytes;
        fp8_v[i] = *reinterpret_cast<const uint2*>(row + raw_off);
        sc_v[i] = *reinterpret_cast<const float*>(row + sc_off);
      }
    }
    uint4 out_v[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      out_v[i] = vld[i] ? dequant_fp8x8_bf16_fast(fp8_v[i], sc_v[i]) : zero4;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      dst[atom][r[i]][vin ^ (r[i] & 7u)] = out_v[i];
    }
  }
}

__device__ __forceinline__ void copy_kpe_to_sw128_128t(
    uint4 (&dst)[64][8],
    const uint8_t* raw_base,
    uint32_t mask0,
    uint32_t mask1,
    uint32_t tid128) {
  const uint32_t v = tid128 & 7u;
  const uint32_t r0 = tid128 >> 3;  // 0..15
  const uint32_t raw_off = 528u + v * 16u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vals[4];
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r0 + i * 16u;
    const bool valid = (((r < 32u ? mask0 : mask1) >> (r & 31u)) & 1u) != 0u;
    vals[i] = valid ? *reinterpret_cast<const uint4*>(raw_base + r * kDsRowBytes + raw_off) : zero4;
  }
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r0 + i * 16u;
    dst[r][v ^ (r & 7u)] = vals[i];
  }
}

#endif  // __CUDA_ARCH__ >= 1000

// ---------------------------------------------------------------------------
// Shared Memory Layout (218.25 KiB <= 227 KiB)
// ---------------------------------------------------------------------------

struct alignas(1024) SparseMlaDsSmem {
  alignas(1024) uint4 q_b[4][128][8];                   // 65,536 B: Q[256..511] SW128 + staging
  alignas(1024) uint4 kv_v[4][64][8];                   // 32,768 B: V_half [64, 256] SW128
  alignas(1024) uint4 k_other[4][64][8];                // 32,768 B: Other 256 K dims SW128
  alignas(1024) uint4 k_pe[64][8];                      //  8,192 B: k_pe [64, 64] SW128
  alignas(128) uint8_t raw_kv[2][kBN * kDsRowBytes];    // 83,968 B: 2-stage 1D TMA raw 656B rows
  alignas(16) uint32_t valid_mask[2][2];                //     16 B
  alignas(8) uint64_t mbar_kv_full[2];                  //     16 B
  alignas(8) uint64_t mbar_kv_empty[2];                 //     16 B
  alignas(8) uint64_t mbar_q_ready;                     //      8 B
  alignas(8) uint64_t mbar_deq_done;                    //      8 B
  alignas(8) uint64_t mbar_qk_done;                     //      8 B
  alignas(8) uint64_t mbar_p_ready;                     //      8 B
  alignas(8) uint64_t mbar_pv_done;                     //      8 B
  uint32_t tmem_addr;                                   //      4 B
};

static_assert(sizeof(SparseMlaDsSmem) <= 227u * 1024u, "SparseMlaDsSmem exceeds 227 KiB");

// ---------------------------------------------------------------------------
// Stage 1: 2-WG Warp-Specialized SM103 `tcgen05` + 1D TMA Kernel
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kNumThreads, 1) void sparse_mla_ds_stage1_kernel(
    SparseMlaDsParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<SparseMlaDsSmem*>(smem_raw);

  const uint32_t v_half = blockIdx.x & 1u;
  const uint32_t th_block = blockIdx.x >> 1;
  const uint32_t split_id = blockIdx.y;
  const uint32_t t = th_block / p.num_h_tiles;
  const uint32_t h_tile = th_block - t * p.num_h_tiles;
  const uint32_t h_start = h_tile * kBM;
  const uint32_t h_valid = min_u32(kBM, p.H - h_start);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  pdl_wait();

  uint32_t n_bound = p.K_topk;
  if (p.valid_counts != nullptr) {
    const int32_t vc = __ldg(p.valid_counts + t);
    n_bound = (vc <= 0) ? 0u : min_u32(p.K_topk, static_cast<uint32_t>(vc));
  }

  const uint32_t total_k_tiles = (n_bound == 0u) ? 0u : div_ceil_u32(n_bound, kBN);
  const uint32_t tiles_per_split =
      (total_k_tiles == 0u) ? 0u : div_ceil_u32(total_k_tiles, p.num_splits);
  const uint32_t split_tile_start = split_id * tiles_per_split;
  const uint32_t split_tile_end = min_u32(total_k_tiles, split_tile_start + tiles_per_split);

  // Fast exit before TMEM alloc for empty split / zero valid keys
  if (split_tile_start >= split_tile_end) {
    if (p.num_splits == 1u) {
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      const uint32_t d_off_v = v_half * 256u;
      const uint32_t total_vec = h_valid * 32u;
      for (uint32_t idx = tid; idx < total_vec; idx += kNumThreads) {
        const uint32_t hl = idx >> 5;
        const uint32_t dv = idx & 31u;
        const uint32_t h = h_start + hl;
        *reinterpret_cast<uint4*>(
            p.out + int64_t(t) * p.out_tok_stride + int64_t(h) * p.out_head_stride +
            d_off_v + dv * 8u) = zero4;
      }
      if (v_half == 0u && p.out_lse != nullptr && tid < h_valid) {
        const uint32_t h = h_start + tid;
        p.out_lse[int64_t(t) * p.lse_tok_stride + int64_t(h) * p.lse_head_stride] = -INFINITY;
      }
    } else if (v_half == 0u) {
      if (tid < h_valid) {
        const int64_t th_global = int64_t(t) * int64_t(p.H) + int64_t(h_start + tid);
        p.partial_lse[th_global * int64_t(p.num_splits) + int64_t(split_id)] = -INFINITY;
      }
    }
    pdl_launch_dependents();
    return;
  }

  // Allocate full 512-column TMEM and initialize mbarriers
  if (warp == 0u) {
    tcgen05_alloc(&smem.tmem_addr, kTmemCols);
    tcgen05_relinquish();
  }
  if (tid == 0u) {
    mbar_init(&smem.mbar_kv_full[0], 1u);
    mbar_init(&smem.mbar_kv_full[1], 1u);
    // 128 WG0 (deq_v + valid_mask) + 128 WG1 (deq_oth + deq_v) + 1 Warp 9 (valid_mask) = 257
    mbar_init(&smem.mbar_kv_empty[0], 257u);
    mbar_init(&smem.mbar_kv_empty[1], 257u);
    mbar_init(&smem.mbar_q_ready, 256u);  // WG0 + WG1 cooperative Q load
    mbar_init(&smem.mbar_deq_done, 256u); // WG0 + WG1 cooperative deq_v
    mbar_init(&smem.mbar_qk_done, 1u);
    mbar_init(&smem.mbar_p_ready, 128u);
    mbar_init(&smem.mbar_pv_done, 1u);
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = smem.tmem_addr;
  const uint32_t num_chunks = split_tile_end - split_tile_start;
  const uint32_t chunk_k_base = split_tile_start * kBN;

  // =========================================================================
  // ROLE 1: Warp 8 — 2-Stage 1D TMA 656B KV Gather Producer (starts immediately!)
  // =========================================================================
  if (warp == 8u) {
    const int32_t* topk_row = p.physical_topk + int64_t(t) * p.topk_tok_stride;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      const uint32_t st = c & 1u;
      if (c >= 2u) {
        if (lane == 0u) {
          mbar_wait_parity(&smem.mbar_kv_empty[st], ((c - 2u) >> 1) & 1u);
        }
        __syncwarp();
      }
      const uint32_t j0 = chunk_k_base + c * kBN + lane;
      const uint32_t j1 = j0 + 32u;
      const int32_t idx0 = (j0 < n_bound) ? __ldg(topk_row + j0) : -1;
      const int32_t idx1 = (j1 < n_bound) ? __ldg(topk_row + j1) : -1;
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, idx0 >= 0);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, idx1 >= 0);
      const uint32_t valid_rows = static_cast<uint32_t>(__popc(m0) + __popc(m1));

      if (lane == 0u) {
        smem.valid_mask[st][0] = m0;
        smem.valid_mask[st][1] = m1;
        mbar_arrive_expect_tx(&smem.mbar_kv_full[st], valid_rows * kDsRowBytes);
      }
      __syncwarp();

      uint8_t* dst = smem.raw_kv[st];
      if (idx0 >= 0) {
        bulk_load_1d(dst + lane * kDsRowBytes, ds_kv_row_ptr(p, idx0), kDsRowBytes, &smem.mbar_kv_full[st]);
      }
      if (idx1 >= 0) {
        bulk_load_1d(dst + (lane + 32u) * kDsRowBytes, ds_kv_row_ptr(p, idx1), kDsRowBytes, &smem.mbar_kv_full[st]);
      }
    }
  }
  // =========================================================================
  // ROLE 2: Warp 9 (1 lane) — SM103 `tcgen05.mma` QK + PV Issuer
  // =========================================================================
  else if (warp == 9u) {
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

        // QK dims 0..255: Q_a (TMEM) @ K0 (SMEM) -> S (TMEM)
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint32_t b_addr = k0_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u;
          const uint64_t db = make_mma_smem_desc(b_addr, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQa + k16 * 8u, db, idesc_qk, k16 ? 1u : 0u);
        }
        // QK dims 256..511: Q_b (SMEM) @ K1 (SMEM) -> S (TMEM)
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 16u; ++k16) {
          const uint32_t a_addr = qb_base + (k16 >> 2) * 16384u + (k16 & 3u) * 32u;
          const uint32_t b_addr = k1_base + (k16 >> 2) * 8192u + (k16 & 3u) * 32u;
          const uint64_t da = make_mma_smem_desc(a_addr, 0u, 1024u);
          const uint64_t db = make_mma_smem_desc(b_addr, 0u, 1024u);
          tcgen05_mma_f16_ss(tmem_base + kTmemS, da, db, idesc_qk, 1u);
        }
        // QK dims 512..575: Q_pe (TMEM) @ K_pe (SMEM) -> S (TMEM)
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint32_t b_addr = k_pe_base + k16 * 32u;
          const uint64_t db = make_mma_smem_desc(b_addr, 0u, 1024u);
          tcgen05_mma_f16_ts(tmem_base + kTmemS, tmem_base + kTmemQpe + k16 * 8u, db, idesc_qk, 1u);
        }
        tcgen05_commit_arrive(&smem.mbar_qk_done);

        mbar_wait_parity(&smem.mbar_p_ready, par);
        tcgen05_fence_after_thread_sync();

        const bool has_prev_o = (nonempty_cnt > 0u);
#pragma unroll
        for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
          const uint64_t db = make_mma_smem_desc(kv_v_base + k16 * 2048u, 8192u, 1024u);
          tcgen05_mma_f16_ts(
              tmem_base + kTmemO, tmem_base + kTmemP + k16 * 8u, db, idesc_pv,
              (has_prev_o || k16 != 0u) ? 1u : 0u);
        }
        tcgen05_commit_arrive(&smem.mbar_pv_done);

        ++nonempty_cnt;
      }
    }
  }
  // =========================================================================
  // ROLE 3 & 4: WG0 (Warps 0..3) + WG1 (Warps 4..7) — Cooperative cp.async Q Load,
  //             then WG1 = Dedicated Dequant Producer, WG0 = Dedicated Softmax/Epilogue
  // =========================================================================
  else {
    const __nv_bfloat16* q_tok = p.q + int64_t(t) * p.q_tok_stride;
    uint4* q_stage = &smem.q_b[0][0][0];

    // Cooperative 256-thread cp.async Q load:
    // Pass 1: Q[0..255] -> q_stage (64 KiB) AND Q[512..575] -> kv_v (16 KiB) IN ONE SINGLE ASYNC BATCH!
    uint4* qpe_stage = &smem.kv_v[0][0][0];
#pragma unroll
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
      const uint32_t idx = iter * 256u + tid;  // 0..4095
      const uint32_t r = idx >> 5;
      const uint32_t v = idx & 31u;
      const bool valid = (r < h_valid);
      const void* gptr = valid ? static_cast<const void*>(
                                     q_tok + int64_t(h_start + r) * p.q_head_stride + v * 8u)
                               : static_cast<const void*>(q_tok);
      cp_async_cg_16_zfill(&q_stage[r * 32u + (v ^ (r & 31u))], gptr, valid);
    }
#pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
      const uint32_t idx = iter * 256u + tid;  // 0..1023
      const uint32_t r = idx >> 3;
      const uint32_t v = idx & 7u;
      const bool valid = (r < h_valid);
      const void* gptr = valid ? static_cast<const void*>(
                                     q_tok + int64_t(h_start + r) * p.q_head_stride + 512u + v * 8u)
                               : static_cast<const void*>(q_tok);
      cp_async_cg_16_zfill(&qpe_stage[r * 8u + (v ^ (r & 7u))], gptr, valid);
    }
    cp_async_commit();
    cp_async_wait_all();
    bar_sync(1u, 256u);

    // WG0 stores Q[0..255] + Q[512..575] -> TMEM
    if (warp < 4u) {
      const uint32_t lane_hi = (warp * 32u) << 16;
      uint32_t qb[64];
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + (v ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x;
        qb[4u * v + 1u] = w.y;
        qb[4u * v + 2u] = w.z;
        qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 16u; ++v) {
        const uint4 w = q_stage[tid * 32u + ((16u + v) ^ (tid & 31u))];
        qb[4u * v + 0u] = w.x;
        qb[4u * v + 1u] = w.y;
        qb[4u * v + 2u] = w.z;
        qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x64(tmem_base + lane_hi + kTmemQa + 64u, qb);
#pragma unroll
      for (uint32_t v = 0u; v < 8u; ++v) {
        const uint4 w = qpe_stage[tid * 8u + (v ^ (tid & 7u))];
        qb[4u * v + 0u] = w.x;
        qb[4u * v + 1u] = w.y;
        qb[4u * v + 2u] = w.z;
        qb[4u * v + 3u] = w.w;
      }
      tcgen05_st_32x32b_x32(tmem_base + lane_hi + kTmemQpe, qb);
      tcgen05_wait_st();
      tcgen05_fence_before_thread_sync();
    }
    bar_sync(1u, 256u);

    // Pass 2: Q[256..511] -> SMEM q_b[4][128][8] SW128 via 256-thread cp.async!
#pragma unroll
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
      const uint32_t idx = iter * 256u + tid;
      const uint32_t r = idx >> 5;
      const uint32_t v = idx & 31u;
      const uint32_t atom = v >> 3;
      const uint32_t vin = v & 7u;
      const bool valid = (r < h_valid);
      const void* gptr = valid ? static_cast<const void*>(
                                     q_tok + int64_t(h_start + r) * p.q_head_stride + 256u + v * 8u)
                               : static_cast<const void*>(q_tok);
      cp_async_cg_16_zfill(&smem.q_b[atom][r][vin ^ (r & 7u)], gptr, valid);
    }
    cp_async_commit();
    cp_async_wait_all();
    fence_proxy_async_shared();
    mbar_arrive(&smem.mbar_q_ready);

    // -----------------------------------------------------------------------
    // WG1 (Warps 4..7, 128 threads): Dedicated Overlapped FP8->BF16 Dequant WG
    // -----------------------------------------------------------------------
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
        // Dequant k_other + k_pe in parallel with WG0 Softmax(n-1) + Warp 9 PV(n-1)!
        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_qk_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_half_to_sw128_128t(smem.k_other, raw_base, m0, m1, other_half, tid128);
        copy_kpe_to_sw128_128t(smem.k_pe, raw_base, m0, m1, tid128);

        // Cooperatively dequant kv_v across ALL 256 threads (WG0 + WG1 = 2 warps/sched!) right after PV(n-1)
        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_half_to_sw128_256t(smem.kv_v, raw_base, m0, m1, v_half, tid);
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_empty[st]);
        mbar_arrive(&smem.mbar_deq_done);

        ++nonempty_cnt;
      }
    }
    // -----------------------------------------------------------------------
    // WG0 (Warps 0..3, 128 threads): Dedicated Delayed-Rescale Softmax + Epilogue
    // -----------------------------------------------------------------------
    else {
      const uint32_t lane_hi = (warp * 32u) << 16;
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      float m_run = -INFINITY;
      float l_run = 0.0f;
      const float sc_log2 = p.sm_scale_log2;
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

        // Cooperatively dequant kv_v with WG1 (256 threads total -> 2x faster exposed deq_v!)
        if (nonempty_cnt > 0u) {
          mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        }
        dequant_half_to_sw128_256t(smem.kv_v, smem.raw_kv[st], m0, m1, v_half, tid);
        fence_proxy_async_shared();
        mbar_arrive(&smem.mbar_kv_empty[st]);
        mbar_arrive(&smem.mbar_deq_done);

        const uint32_t par = nonempty_cnt & 1u;
        mbar_wait_parity(&smem.mbar_qk_done, par);
        tcgen05_fence_after_thread_sync();

        uint32_t s_raw[64];
        tcgen05_ld_32x32b_x64(tmem_base + lane_hi + kTmemS, s_raw);
        tcgen05_wait_ld();

        // 4-way parallel fmaxf + SM103 dual-rate mul.rn.f32x2 fast path for all-valid chunks
        float s_val[64];
        float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
        if ((m0 & m1) == 0xFFFFFFFFu) {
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
            const uint32_t mw = (j < 32u) ? m0 : m1;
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

        // Exact Delayed-Rescale Online Softmax: only rescale O when max jumps > kRescaleDeltaLog2!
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
        mbar_arrive(&smem.mbar_p_ready);

        ++nonempty_cnt;
      }

      // Wait final PV MMA before reading O in epilogue
      if (nonempty_cnt > 0u) {
        mbar_wait_parity(&smem.mbar_pv_done, (nonempty_cnt - 1u) & 1u);
        tcgen05_fence_after_thread_sync();
      }

      const bool valid_out = (nonempty_cnt > 0u) && (l_run > 0.0f) && (m_run > -INFINITY);
      const float inv_l = valid_out ? (1.0f / l_run) : 0.0f;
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
              q_stage[tid * 32u + (col_v ^ (tid & 31u))] = make_uint4(
                  pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y),
                  pack_bf16x2(f2.x, f2.y), pack_bf16x2(f3.x, f3.y));
            }
          }
          bar_sync(2u, 128u);
          const uint32_t total_vec = h_valid * 32u;
          for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
            const uint32_t r = idx >> 5;
            const uint32_t v = idx & 31u;
            const uint32_t h = h_start + r;
            *reinterpret_cast<uint4*>(
                p.out + int64_t(t) * p.out_tok_stride + int64_t(h) * p.out_head_stride +
                d_off_v + v * 8u) = q_stage[r * 32u + (v ^ (r & 31u))];
          }
        } else {
          const uint32_t total_vec = h_valid * 32u;
          for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
            const uint32_t r = idx >> 5;
            const uint32_t v = idx & 31u;
            const uint32_t h = h_start + r;
            *reinterpret_cast<uint4*>(
                p.out + int64_t(t) * p.out_tok_stride + int64_t(h) * p.out_head_stride +
                d_off_v + v * 8u) = zero4;
          }
        }
        if (v_half == 0u && p.out_lse != nullptr && tid < h_valid) {
          const uint32_t h = h_start + tid;
          p.out_lse[int64_t(t) * p.lse_tok_stride + int64_t(h) * p.lse_head_stride] = lse_e;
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
                q_stage[tid * 32u + (col_v ^ (tid & 31u))] = make_uint4(
                    __float_as_uint(f0.x), __float_as_uint(f0.y),
                    __float_as_uint(f1.x), __float_as_uint(f1.y));
              }
            }
            bar_sync(2u, 128u);
            const uint32_t total_vec = h_valid * 32u;
            const uint32_t d_chunk = d_off_v + chunk128 * 128u;
            for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
              const uint32_t r = idx >> 5;
              const uint32_t v = idx & 31u;
              const int64_t th_g = int64_t(t) * int64_t(p.H) + int64_t(h_start + r);
              float* po = p.partial_o +
                          (th_g * int64_t(p.num_splits) + int64_t(split_id)) * int64_t(kDimV) +
                          d_chunk + v * 4u;
              *reinterpret_cast<uint4*>(po) = q_stage[r * 32u + (v ^ (r & 31u))];
            }
            if (chunk128 == 0u) bar_sync(2u, 128u);
          }
        }
        if (v_half == 0u && tid < h_valid) {
          const int64_t th_g = int64_t(t) * int64_t(p.H) + int64_t(h_start + tid);
          p.partial_lse[th_g * int64_t(p.num_splits) + int64_t(split_id)] = lse_e;
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0u) {
    tcgen05_dealloc(tmem_base, kTmemCols);
  }
  pdl_launch_dependents();
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Stage 2: Split-KV LSE Online-Softmax Reduction (64 threads/CTA -> 128b stores)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(64, 4) void sparse_mla_ds_split_reduce_kernel(
    SparseMlaDsParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __shared__ float s_lse[kMaxSplits];
  __shared__ float s_w[kMaxSplits];

  const int64_t th = static_cast<int64_t>(blockIdx.x);
  const uint32_t t = static_cast<uint32_t>(th / int64_t(p.H));
  const uint32_t h = static_cast<uint32_t>(th - int64_t(t) * int64_t(p.H));
  const uint32_t tid = threadIdx.x;

  pdl_wait();

  const float* lse_row = p.partial_lse + th * int64_t(p.num_splits);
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

  __nv_bfloat16* out_row =
      p.out + int64_t(t) * p.out_tok_stride + int64_t(h) * p.out_head_stride;

  if (!isfinite(max_lse)) {
    *reinterpret_cast<uint4*>(out_row + tid * 8u) = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0u && p.out_lse != nullptr) {
      p.out_lse[int64_t(t) * p.lse_tok_stride + int64_t(h) * p.lse_head_stride] = -INFINITY;
    }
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
  const float* po_base = p.partial_o + th * int64_t(p.num_splits) * int64_t(kDimV);
  const uint32_t d_off = tid * 8u;

  for (uint32_t s = 0u; s < p.num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const float* po = po_base + int64_t(s) * int64_t(kDimV) + d_off;
    const float4 lo = *reinterpret_cast<const float4*>(po);
    const float4 hi = *reinterpret_cast<const float4*>(po + 4u);
    acc0 = fmaf(w, lo.x, acc0);
    acc1 = fmaf(w, lo.y, acc1);
    acc2 = fmaf(w, lo.z, acc2);
    acc3 = fmaf(w, lo.w, acc3);
    acc4 = fmaf(w, hi.x, acc4);
    acc5 = fmaf(w, hi.y, acc5);
    acc6 = fmaf(w, hi.z, acc6);
    acc7 = fmaf(w, hi.w, acc7);
  }

  const uint4 packed = make_uint4(
      pack_bf16x2(acc0 * inv_denom, acc1 * inv_denom),
      pack_bf16x2(acc2 * inv_denom, acc3 * inv_denom),
      pack_bf16x2(acc4 * inv_denom, acc5 * inv_denom),
      pack_bf16x2(acc6 * inv_denom, acc7 * inv_denom));
  *reinterpret_cast<uint4*>(out_row + d_off) = packed;

  if (tid == 0u && p.out_lse != nullptr) {
    p.out_lse[int64_t(t) * p.lse_tok_stride + int64_t(h) * p.lse_head_stride] =
        max_lse + logf(denom);
  }
#else
  (void)p;
#endif
}

// ---------------------------------------------------------------------------
// Host Caching, Launch Dispatch & TVM-FFI Entrypoint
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

inline void launch_stage1(int dev_id, SparseMlaDsParams& p, cudaStream_t stream) {
  constexpr size_t kSmemBytes = sizeof(SparseMlaDsSmem);
  ensure_smem_configured<sparse_mla_ds_stage1_kernel>(dev_id, kSmemBytes);

  p.num_h_tiles = div_ceil_u32(p.H, kBM);
  const uint32_t grid_x = p.T * p.num_h_tiles * 2u;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, p.num_splits, 1u);
  cfg.blockDim = dim3(kNumThreads, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, sparse_mla_ds_stage1_kernel, p));
}

inline void launch_stage2(const SparseMlaDsParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.T * p.H, 1u, 1u);
  cfg.blockDim = dim3(64u, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, sparse_mla_ds_split_reduce_kernel, p));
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
  TVM_FFI_ICHECK_EQ(q.size(2), static_cast<int64_t>(kDimTotal));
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
  TVM_FFI_ICHECK_EQ(out.size(2), static_cast<int64_t>(kDimV));
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);

  if (has_out_lse != 0) {
    TVM_FFI_ICHECK(is_fp32(out_lse) && out_lse.ndim() == 2);
    TVM_FFI_ICHECK_EQ(out_lse.size(0), T64);
    TVM_FFI_ICHECK_EQ(out_lse.size(1), H64);
  }

  TVM_FFI_ICHECK_GE(num_splits, 1);
  TVM_FFI_ICHECK_LE(num_splits, static_cast<int32_t>(kMaxSplits));
  TVM_FFI_ICHECK(std::isfinite(sm_scale));

  if (T64 == 0) {
    return;
  }

  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(q.stride(0)) * 2ull) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(q.stride(1)) * 2ull) & 15ull) == 0ull);
  if (kv_cache_u8.size(0) > 0) {
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u, 0u);
  }
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u, 0u);
  TVM_FFI_ICHECK(T64 <= 1 || ((static_cast<uint64_t>(out.stride(0)) * 2ull) & 15ull) == 0ull);
  TVM_FFI_ICHECK(H64 <= 1 || ((static_cast<uint64_t>(out.stride(1)) * 2ull) & 15ull) == 0ull);

  float* partial_o_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (num_splits > 1) {
    TVM_FFI_ICHECK(workspace_u8.ndim() == 1 && workspace_u8.IsContiguous());
    const uint64_t th64 = static_cast<uint64_t>(T64) * static_cast<uint64_t>(H64);
    const uint64_t po_bytes = align_up_256(th64 * static_cast<uint64_t>(num_splits) * kDimV * sizeof(float));
    const uint64_t plse_bytes = align_up_256(th64 * static_cast<uint64_t>(num_splits) * sizeof(float));
    const uint64_t need_bytes = po_bytes + plse_bytes + 256ull;
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace_u8.size(0)), need_bytes);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(workspace_u8.data_ptr());
    const uintptr_t aligned_addr = (raw_addr + 255u) & ~uintptr_t(255u);
    partial_o_ptr = reinterpret_cast<float*>(aligned_addr);
    partial_lse_ptr = reinterpret_cast<float*>(aligned_addr + po_bytes);
  }

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const uint32_t bsr = static_cast<uint32_t>(block_stride_rows);
  int32_t bsr_shift = -1;
  uint32_t bsr_mask = 0u;
  if ((bsr & (bsr - 1u)) == 0u) {
    bsr_shift = __builtin_ctz(bsr);
    bsr_mask = bsr - 1u;
  }

  SparseMlaDsParams params{};
  params.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  params.kv_cache = static_cast<const uint8_t*>(kv_cache_u8.data_ptr());
  params.physical_topk = static_cast<const int32_t*>(physical_topk.data_ptr());
  params.valid_counts =
      (has_valid_counts != 0) ? static_cast<const int32_t*>(valid_counts.data_ptr()) : nullptr;
  params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  params.out_lse = (has_out_lse != 0) ? static_cast<float*>(out_lse.data_ptr()) : nullptr;
  params.partial_o = partial_o_ptr;
  params.partial_lse = partial_lse_ptr;

  params.q_tok_stride = q.stride(0);
  params.q_head_stride = q.stride(1);
  params.topk_tok_stride = physical_topk.stride(0);
  params.out_tok_stride = out.stride(0);
  params.out_head_stride = out.stride(1);
  params.lse_tok_stride = (has_out_lse != 0) ? out_lse.stride(0) : 0;
  params.lse_head_stride = (has_out_lse != 0) ? out_lse.stride(1) : 0;
  params.block_stride_bytes = block_stride_bytes;

  params.T = static_cast<uint32_t>(T64);
  params.H = static_cast<uint32_t>(H64);
  params.K_topk = static_cast<uint32_t>(K64);
  params.block_stride_rows = bsr;
  params.block_stride_rows_shift = bsr_shift;
  params.block_stride_rows_mask = bsr_mask;
  params.num_splits = static_cast<uint32_t>(num_splits);
  params.sm_scale_log2 = static_cast<float>(sm_scale * static_cast<double>(kLog2E));

  launch_stage1(dev_id, params, stream);
  if (params.num_splits > 1u) {
    launch_stage2(params, stream);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunSparseMlaFp8Ds);
