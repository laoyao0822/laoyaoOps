// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Fused Markov Head Single-Step Sampler
// (`dspark_markov_sample_step[dtype=bf16]`):
//
// Fuses for every row b in [0, B) and vocab column v in [0, V):
//   1. emb[b, :] = markov_w1[clamp(prev_token_ids[b], 0, V_in - 1), :]
//   2. dot[b, v] = sum_{r=0..R-1} float(emb[b, r]) * float(markov_w2[v, r])  (FP32)
//   3. logit_bf16 = bf16(float(base_logits[b, v]) + dot[b, v])              (single RNE round)
//   4. Optional BF16 store to out_draft_logits[b, v] (supports exact in-place alias of base_logits)
//   5. Exact Murmur3 32-bit Gumbel-noised argmax (or greedy when temperatures==nullptr / temp<=0 / NaN)
//      over float(logit_bf16), matching `gumbel_noised_argmax` bit-for-bit (NaN->-inf, lowest-idx tie).
//
// High-throughput SM100/SM103 architecture (zero shape whitelists, arbitrary B>=0, V>=1, R%8==0):
//   - B == 1 && R == 512:     Ultra-lean 4-CTA/SM register-FMA (`fma.rn.f32.bf16`) Split-V GEMV
//                             with quad-balanced warp striding, 256-bit `v8` w2 loads, zero spills.
//   - B <= 64:                Warp-specialized persistent Split-V `tcgen05` `cta_group::1`
//                             64_V x {8,16,32,64}_B with double-buffered TMEM & ping-pong s_epi,
//                             SWIZZLE_128B resident emb (R<=512), double-buffered base prefetch.
//   - B > 64:                 PDL-chained gather_emb + 2-CTA/SM warp-specialized persistent Split-V
//                             `tcgen05` `cta_group::1` 64_B x 128_V (320 threads/CTA, 2 CTAs/SM =
//                             20 warps/SM, kStages=3, XOR-swizzled ping-pong s_epi[2] -> 1 barrier
//                             per 64 cols, dual-warpgroup parallel tc_ld, M-inner L2 w2 sharing).
//   - Stage 2 (splits > 1):   PDL-chained 1-warp/row reduction of [B, splits] uint64 partials -> out_token_ids.
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVMFFIEnvGetStream, CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <dlpack/dlpack.h>

#include <atomic>
#include <climits>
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

constexpr uint32_t kMaxCachedDevices = 64u;
constexpr uint32_t kBK = 64u;  // 64 BF16 = 128B exact CU_TENSOR_MAP_SWIZZLE_128B
constexpr uint32_t kMaxResidentRank = 512u;
constexpr int64_t kDraftNoiseSalt = 1ll << 30;
constexpr float kGumbelMaxBound = 23.0f;
constexpr float kLn2Upper = 0.693148f;
constexpr float kGumbelClzOffset = 0.713148f;  // kLn2Upper + 0.02f
constexpr size_t kHeaderBytes = 4096u;         // 1024B-aligned header for mbarriers + s_prev + s_meta

constexpr uint32_t kFlagBaseVec32 = 1u << 0;
constexpr uint32_t kFlagBaseVec16 = 1u << 1;
constexpr uint32_t kFlagOutVec32  = 1u << 2;
constexpr uint32_t kFlagOutVec16  = 1u << 3;

std::atomic<int> g_sm_count_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_smem_configured_mask[kMaxCachedDevices];

struct MarkovParams {
  const void* prev_ids;
  int64_t prev_stride;
  const __nv_bfloat16* markov_w1;
  const __nv_bfloat16* markov_w2;
  const __nv_bfloat16* base_logits;
  int64_t base_stride;
  const float* temperatures;  // nullptr -> all greedy
  const int64_t* seeds;
  const void* pos;
  int32_t* out_token_ids;
  __nv_bfloat16* out_draft_logits;  // nullptr -> no cache store
  int64_t out_stride;
  uint64_t* ws_partials;
  uint32_t* ws_thresh;  // [B] ordered-float uint32 cross-split max thresh in L2 (nullptr if greedy/splits==1)
  uint32_t B;
  uint32_t V_in;
  uint32_t V;
  uint32_t R;
  uint32_t splits;
  uint8_t prev_is_i64;
  uint8_t pos_is_i64;
  uint8_t apply_temperature;
  uint8_t is_drafting;
};

struct alignas(16) RowMeta {
  float temp;
  float scale;
  uint32_t h_prefix;
  uint8_t is_greedy;
  uint8_t do_div;
  uint8_t use_fast_inv;
  uint8_t pad;
};
static_assert(sizeof(RowMeta) == 16u);

struct u32x8 {
  uint32_t v[8];
};

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__host__ __forceinline__ uint64_t align256_u64(uint64_t n) {
  return (n + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------
// SM100 / SM103 Inline PTX Primitives (PDL, TMA, mbarrier, tcgen05, BF16 FMA)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ bool elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t pred = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
#else
  return (threadIdx.x & 31u) == 0u;
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(to_shared(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta(uint64_t* bar) {
  // 1-CTA (cta_group::1) CTA-local arrive: use .release.cta so ptxas does not emit
  // MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR (.release.cluster) on every V-tile.
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_cta(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
               :: "r"(to_shared(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_sleep_cta(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "WAIT_SLEEP_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra WAIT_SLEEP_%=;\n\t"
      "}"
      :: "r"(to_shared(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

template <uint32_t kThreads>
__device__ __forceinline__ void bar_sync_epi() {
  asm volatile("bar.sync 1, %0;" :: "n"(kThreads) : "memory");
}

__device__ __forceinline__ void tma_1cta(
    void* dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      :: "r"(to_shared(dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(to_shared(bar))
      : "memory");
}

template <uint32_t kCols>
__device__ __forceinline__ void tmem_alloc_1cta(uint32_t* dst) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(to_shared(dst)), "n"(kCols) : "memory");
}
__device__ __forceinline__ void tmem_relinquish_1cta() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
template <uint32_t kCols>
__device__ __forceinline__ void tmem_dealloc_1cta(uint32_t addr) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :: "r"(addr), "n"(kCols) : "memory");
}

__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tc_commit_1cta(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(to_shared(bar)) : "memory");
}

constexpr uint32_t kSw128DescHi = 0x40004040u;

__device__ __forceinline__ uint32_t make_sw128_desc_lo(uint32_t smem_addr) {
  return ((smem_addr >> 4) & 0x3FFFu) | (1u << 16);
}

__device__ __forceinline__ uint64_t pack_sw128_desc(uint32_t lo) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(kSw128DescHi));
  return d;
}

template <uint32_t kIdesc>
__device__ __forceinline__ void tc_umma_1cta(
    uint32_t tmem_d, uint64_t a_desc, uint64_t b_desc, uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %3, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %4, p;\n\t"
      "}"
      :: "r"(tmem_d), "l"(a_desc), "l"(b_desc), "r"(accumulate), "n"(kIdesc)
      : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x8(uint32_t taddr, float (&r)[8]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x16(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
      : "r"(taddr) : "memory");
}

__device__ __forceinline__ void tc_ld_32x32b_x32(uint32_t taddr, float (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
        "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
        "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
        "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
        "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
        "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
        "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
      : "r"(taddr) : "memory");
}

// ---------------------------------------------------------------------------
// Vectorized Loads/Stores, BF16 Arithmetic & Exact 4-Way ILP Murmur3 Gumbel-Max
// ---------------------------------------------------------------------------

__device__ __forceinline__ u32x8 load_u32x8_l2(const void* ptr) {
  u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
        "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
      : "l"(ptr));
#else
  const uint4 a = *reinterpret_cast<const uint4*>(ptr);
  const uint4 b = *(reinterpret_cast<const uint4*>(ptr) + 1);
  out.v[0] = a.x; out.v[1] = a.y; out.v[2] = a.z; out.v[3] = a.w;
  out.v[4] = b.x; out.v[5] = b.y; out.v[6] = b.z; out.v[7] = b.w;
#endif
  return out;
}

__device__ __forceinline__ void store_u32x8_gmem(void* ptr, const uint4& lo, const uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :: "l"(ptr),
         "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
         "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
#else
  uint4* p4 = reinterpret_cast<uint4*>(ptr);
  p4[0] = lo;
  p4[1] = hi;
#endif
}

__device__ __forceinline__ uint4 load_u32x4_l2(const void* ptr) {
  uint4 out;
  asm volatile(
      "ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr));
  return out;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float fma_f32_bf16_bits(uint16_t a, uint16_t b, float acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float out;
  asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(out) : "h"(a), "h"(b), "f"(acc));
  return out;
#else
  return fmaf(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a)),
              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b)), acc);
#endif
}

__device__ __forceinline__ float dot16_bf16_f32(const u32x8& a, const u32x8& b, float acc) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint16_t a0 = static_cast<uint16_t>(a.v[i] & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a.v[i] >> 16);
    const uint16_t b0 = static_cast<uint16_t>(b.v[i] & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b.v[i] >> 16);
    acc = fma_f32_bf16_bits(a0, b0, acc);
    acc = fma_f32_bf16_bits(a1, b1, acc);
  }
  return acc;
}

__device__ __forceinline__ uint4 pack_8f32_to_bf16_u4(const float* v) {
  uint4 out;
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
  out.x = *reinterpret_cast<const uint32_t*>(&p0);
  out.y = *reinterpret_cast<const uint32_t*>(&p1);
  out.z = *reinterpret_cast<const uint32_t*>(&p2);
  out.w = *reinterpret_cast<const uint32_t*>(&p3);
  return out;
}

__device__ __forceinline__ void add_bf16_u4_to_8f32(uint4 r_u4, float* v) {
  v[0] += __uint_as_float(r_u4.x << 16);
  v[1] += __uint_as_float(r_u4.x & 0xFFFF0000u);
  v[2] += __uint_as_float(r_u4.y << 16);
  v[3] += __uint_as_float(r_u4.y & 0xFFFF0000u);
  v[4] += __uint_as_float(r_u4.z << 16);
  v[5] += __uint_as_float(r_u4.z & 0xFFFF0000u);
  v[6] += __uint_as_float(r_u4.w << 16);
  v[7] += __uint_as_float(r_u4.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t max_bf16x2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void unpack_bf16x2_u32(uint32_t w, float& lo, float& hi) {
  lo = __uint_as_float(w << 16);
  hi = __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ float max_bf16x2_to_f32(uint32_t w) {
  float lo, hi;
  unpack_bf16x2_u32(w, lo, hi);
  return fmaxf(lo, hi);
}

__device__ __forceinline__ float vec4_bf16_max(const uint4& vec) {
  return max_bf16x2_to_f32(
      max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w)));
}

__device__ __forceinline__ int64_t load_i64_or_i32(const void* ptr, int64_t offset, bool is_64) {
  return is_64 ? static_cast<const int64_t*>(ptr)[offset]
               : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[offset]);
}

__device__ __forceinline__ int64_t load_clamped_prev(
    const void* ptr, int64_t offset, bool is_64, uint32_t V_in) {
  int64_t idx = load_i64_or_i32(ptr, offset, is_64);
  if (idx < 0) idx = 0;
  const int64_t last = static_cast<int64_t>(V_in) - 1;
  if (idx > last) idx = last;
  return idx;
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
  return __funnelshift_l(v, v, shift);
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = murmur3_rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = murmur3_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_prefix(
    int64_t seed, int64_t pos, uint32_t domain = 0u) {
  const uint64_t su = static_cast<uint64_t>(seed);
  const uint64_t pu = static_cast<uint64_t>(pos);
  uint32_t h = domain;
  h = murmur3_mix(h, static_cast<uint32_t>(su & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>(pu & 0xFFFFFFFFull));
  return h;
}

__device__ __forceinline__ uint32_t murmur3_finish(uint32_t h_prefix, uint32_t offset) {
  uint32_t h = murmur3_mix(h_prefix, offset);
  return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ uint32_t xor3_u32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t out;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
}

// Compute upper bound `r_thresh` on pre-final-xor Murmur3 `h` such that `h > r_thresh`
// provably implies `fmaf(float(__clz(r)), kLn2Upper, e) < thresh_adj` for all `e <= e_max`.
__device__ __forceinline__ uint32_t compute_r_thresh(
    float e_max, bool has_ref, float thresh_adj) {
  const float gap = thresh_adj - e_max;
  if (__builtin_expect(has_ref && isfinite(thresh_adj) && gap >= 0.70f, 1)) {
    const int32_t m_clz = (gap >= 11.2f) ? 16 : static_cast<int32_t>(gap * 1.442690f);
    return (1u << (32 - m_clz)) - 1u;
  }
  return 0xFFFFFFFFu;
}

// Single-pass, zero-divergence 4-way ILP Murmur3 scan up to the last multiply (top 16 bits exact).
// Fast path executes ~13 pure INT32 insts/elem with zero FLO/I2F/unpack/FFMA.
__device__ __forceinline__ void murmur3_scan4_h10(
    uint32_t h_prefix,
    uint32_t m0,
    uint32_t r_thresh,
    uint32_t bit0,
    uint32_t& hit_mask) {
  const uint32_t m1 = m0 + 0xCC9E2D51u;
  const uint32_t m2 = m0 + 0x993C5AA2u;
  const uint32_t m3 = m0 + 0x65DA87F3u;

  uint32_t k0 = murmur3_rotl32(m0, 15);
  uint32_t k1 = murmur3_rotl32(m1, 15);
  uint32_t k2 = murmur3_rotl32(m2, 15);
  uint32_t k3 = murmur3_rotl32(m3, 15);

  k0 *= 0x1B873593u;
  k1 *= 0x1B873593u;
  k2 *= 0x1B873593u;
  k3 *= 0x1B873593u;

  uint32_t h0 = h_prefix ^ k0;
  uint32_t h1 = h_prefix ^ k1;
  uint32_t h2 = h_prefix ^ k2;
  uint32_t h3 = h_prefix ^ k3;

  h0 = murmur3_rotl32(h0, 13);
  h1 = murmur3_rotl32(h1, 13);
  h2 = murmur3_rotl32(h2, 13);
  h3 = murmur3_rotl32(h3, 13);

  h0 = h0 * 5u + 0xE6546B64u;
  h1 = h1 * 5u + 0xE6546B64u;
  h2 = h2 * 5u + 0xE6546B64u;
  h3 = h3 * 5u + 0xE6546B64u;

  h0 = xor3_u32(h0, h0 >> 16, 16u);
  h1 = xor3_u32(h1, h1 >> 16, 16u);
  h2 = xor3_u32(h2, h2 >> 16, 16u);
  h3 = xor3_u32(h3, h3 >> 16, 16u);

  h0 *= 0x85EBCA6Bu;
  h1 *= 0x85EBCA6Bu;
  h2 *= 0x85EBCA6Bu;
  h3 *= 0x85EBCA6Bu;

  h0 ^= h0 >> 13;
  h1 ^= h1 >> 13;
  h2 ^= h2 >> 13;
  h3 ^= h3 >> 13;

  h0 *= 0xC2B2AE35u;
  h1 *= 0xC2B2AE35u;
  h2 *= 0xC2B2AE35u;
  h3 *= 0xC2B2AE35u;

  const uint32_t rmin = min(min(h0, h1), min(h2, h3));
  if (__builtin_expect(rmin <= r_thresh, 0)) {
    if (h0 <= r_thresh) hit_mask |= (1u << (bit0 + 0u));
    if (h1 <= r_thresh) hit_mask |= (1u << (bit0 + 1u));
    if (h2 <= r_thresh) hit_mask |= (1u << (bit0 + 2u));
    if (h3 <= r_thresh) hit_mask |= (1u << (bit0 + 3u));
  }
}

__device__ __forceinline__ float uniform32_from_r(uint32_t r) {
  const int32_t hi16 = static_cast<int32_t>(r >> 16);
  const int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
  return static_cast<float>(hi16) * 1.52587890625e-05f +
         (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ float log1p_neg_stable(float value) {
  if (value < 0.25f) {
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + value * p;
    p = 1.0f / 6.0f + value * p;
    p = 1.0f / 5.0f + value * p;
    p = 1.0f / 4.0f + value * p;
    p = 1.0f / 3.0f + value * p;
    p = 1.0f / 2.0f + value * p;
    p = 1.0f + value * p;
    return -value * p;
  }
  return logf(fmaxf(1.0f - value, 5.960464477539063e-08f));
}

__device__ __noinline__ float gumbel_noise_from_r(uint32_t r) {
  const float u = uniform32_from_r(r);
  return -logf(-log1p_neg_stable(u));
}

__device__ __forceinline__ float compute_thresh_lo(float thresh) {
  return isfinite(thresh) ? (thresh - fmaxf(fabsf(thresh) * 1e-4f, 1e-3f)) : thresh;
}

__device__ __forceinline__ void update_thresh(
    float val, float& thresh, float& thresh_lo, float& thresh_adj) {
  if (val > thresh) {
    thresh = val;
    thresh_lo = compute_thresh_lo(thresh);
    thresh_adj = isfinite(thresh_lo) ? (thresh_lo - kGumbelClzOffset) : thresh_lo;
  }
}

__device__ __forceinline__ void update_best(
    float score, int32_t idx, float& best_val, int32_t& best_idx) {
  if (isnan(score)) score = -INFINITY;
  if (score > best_val || (score == best_val && idx < best_idx)) {
    best_val = score;
    best_idx = idx;
  }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float val) {
  if (isnan(val)) val = -INFINITY;
  val = val + 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t u = __float_as_uint(val);
  const uint32_t sign_mask = 0u - (u >> 31);
  return u ^ (sign_mask | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t ord) {
  const uint32_t sign_mask = ((ord >> 31) - 1u) | 0x80000000u;
  return __uint_as_float(ord ^ sign_mask);
}

__device__ __forceinline__ uint64_t pack_val_idx(float val, int32_t idx) {
  const uint32_t ordered = float_to_ordered_u32(val);
  const uint32_t inv_idx = static_cast<uint32_t>(idx) ^ 0xFFFFFFFFu;
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(inv_idx);
}

__device__ __forceinline__ int32_t unpack_idx(uint64_t packed) {
  return static_cast<int32_t>(static_cast<uint32_t>(packed & 0xFFFFFFFFull) ^ 0xFFFFFFFFu);
}

__device__ __forceinline__ float warp_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t val) {
  unsigned long long cur = static_cast<unsigned long long>(val);
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
    if (other > cur) cur = other;
  }
  return static_cast<uint64_t>(cur);
}

template <int kWidth>
__device__ __forceinline__ float subwarp_max_f32(float val) {
#pragma unroll
  for (int offset = kWidth / 2; offset >= 1; offset >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

template <int kWidth>
__device__ __forceinline__ uint64_t subwarp_max_u64(uint64_t val) {
  unsigned long long cur = static_cast<unsigned long long>(val);
#pragma unroll
  for (int offset = kWidth / 2; offset >= 1; offset >>= 1) {
    unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
    if (other > cur) cur = other;
  }
  return static_cast<uint64_t>(cur);
}

template <int32_t kWarps>
__device__ __forceinline__ uint64_t block_max_u64(uint64_t val, uint64_t* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const uint64_t wmax = warp_max_u64(val);
  if (lane == 0) smem_warp[wid] = wmax;
  __syncthreads();
  uint64_t out = 0ull;
  if (wid == 0) {
    uint64_t x = (lane < kWarps) ? smem_warp[lane] : 0ull;
    unsigned long long cur = static_cast<unsigned long long>(x);
#pragma unroll
    for (int offset = kWarps / 2; offset >= 1; offset >>= 1) {
      unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
      if (other > cur) cur = other;
    }
    out = static_cast<uint64_t>(cur);
  }
  __syncthreads();
  return out;
}

__device__ __forceinline__ void init_row_meta(
    RowMeta& meta, int32_t mg, const MarkovParams& p) {
  if (p.temperatures == nullptr) {
    meta.temp = 0.0f;
    meta.scale = 1.0f;
    meta.h_prefix = 0u;
    meta.is_greedy = 1u;
    meta.do_div = 0u;
    meta.use_fast_inv = 1u;
    meta.pad = 0u;
    return;
  }
  const float temp = p.temperatures[mg];
  const bool is_greedy = !(temp > 0.0f);
  meta.temp = temp;
  meta.is_greedy = is_greedy ? 1u : 0u;
  if (is_greedy) {
    meta.scale = 1.0f;
    meta.h_prefix = 0u;
    meta.do_div = 0u;
    meta.use_fast_inv = 1u;
  } else {
    const bool do_div = (p.apply_temperature != 0u) && (temp != 1.0f);
    const float inv_temp = do_div ? (1.0f / temp) : 1.0f;
    const bool use_fast_inv =
        (!do_div) || (isfinite(inv_temp) && (inv_temp > 0.0f) && (temp > 1e-30f) && (temp < 1e30f));
    meta.scale = do_div ? inv_temp : 1.0f;
    meta.do_div = do_div ? 1u : 0u;
    meta.use_fast_inv = use_fast_inv ? 1u : 0u;
    const int64_t seed = p.seeds[mg];
    int64_t pos_val = load_i64_or_i32(p.pos, mg, p.pos_is_i64 != 0u);
    if (p.is_drafting != 0u) pos_val += kDraftNoiseSalt;
    meta.h_prefix = murmur3_prefix(seed, pos_val, 0u);
  }
  meta.pad = 0u;
}

__device__ __forceinline__ void eval_gumbel_scalar(
    float f,
    int32_t idx,
    const RowMeta& meta,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if (isnan(f) || f == -INFINITY) {
    update_best(-INFINITY, idx, best_val, best_idx);
    return;
  }
  const bool do_div = (meta.do_div != 0u);
  const bool use_fast_inv = (meta.use_fast_inv != 0u);
  const float f_est = use_fast_inv ? (f * meta.scale) : (do_div ? (f / meta.temp) : f);
  if (isnan(f_est) || f_est == -INFINITY) {
    update_best(-INFINITY, idx, best_val, best_idx);
    return;
  }
  const bool has_ref = (best_idx != INT_MAX) || (thresh > -INFINITY);
  if (has_ref && f_est + kGumbelMaxBound < thresh_lo) {
    return;
  }
  const uint32_t r = murmur3_finish(meta.h_prefix, static_cast<uint32_t>(idx));
  if (!has_ref || fmaf(static_cast<float>(__clz(r)), kLn2Upper, f_est) >= thresh_adj) {
    float f_exact = do_div ? (f / meta.temp) : f;
    if (isnan(f_exact)) f_exact = -INFINITY;
    const float score = f_exact + gumbel_noise_from_r(r);
    update_best(score, idx, best_val, best_idx);
    update_thresh(best_val, thresh, thresh_lo, thresh_adj);
  }
}

// Zero-stack-frame exact fallback over 8 BF16 logits (selects words in registers, unroll 1).
__device__ __forceinline__ void eval_8bf16_u4_exact(
    uint4 logit_u4,
    int32_t base,
    const RowMeta& meta,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
#pragma unroll 1
  for (int32_t w = 0; w < 4; ++w) {
    const uint32_t word = (w == 0) ? logit_u4.x
                        : ((w == 1) ? logit_u4.y : ((w == 2) ? logit_u4.z : logit_u4.w));
    float f0, f1;
    unpack_bf16x2_u32(word, f0, f1);
    eval_gumbel_scalar(
        f0, base + 2 * w, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
    eval_gumbel_scalar(
        f1, base + 2 * w + 1, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
  }
}

// Seed `thresh` with the single highest-logit element in `logit_u4` (1 lockstep Gumbel call).
__device__ __forceinline__ void seed_max_logit_u4(
    uint4 logit_u4,
    int32_t base,
    const RowMeta& meta,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  float f_max = -INFINITY;
  int32_t k_max = 0;
  auto chk = [&](uint32_t w, int32_t k0) {
    float a, b;
    unpack_bf16x2_u32(w, a, b);
    if (a > f_max) { f_max = a; k_max = k0; }
    if (b > f_max) { f_max = b; k_max = k0 + 1; }
  };
  chk(logit_u4.x, 0);
  chk(logit_u4.y, 2);
  chk(logit_u4.z, 4);
  chk(logit_u4.w, 6);
  if (f_max > -INFINITY) {
    eval_gumbel_scalar(
        f_max, base + k_max, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
  }
}

__device__ __forceinline__ void eval_8bf16_u4_greedy(
    uint4 logit_u4, int32_t base, float& best_val, int32_t& best_idx) {
  const float vmax = vec4_bf16_max(logit_u4);
  if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
#pragma unroll 1
    for (int32_t w = 0; w < 4; ++w) {
      const uint32_t word = (w == 0) ? logit_u4.x
                          : ((w == 1) ? logit_u4.y : ((w == 2) ? logit_u4.z : logit_u4.w));
      float f0, f1;
      unpack_bf16x2_u32(word, f0, f1);
      update_best(f0, base + 2 * w, best_val, best_idx);
      update_best(f1, base + 2 * w + 1, best_val, best_idx);
    }
  }
}

template <int kWidth>
__device__ __forceinline__ void publish_row_thresh_subwarp(
    float best_val,
    uint32_t mg,
    uint32_t lane_in_row,
    bool do_publish,
    const MarkovParams& p,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  const float rmax = subwarp_max_f32<kWidth>(best_val);
  if (do_publish && lane_in_row == 0u && mg < p.B && rmax > -INFINITY) {
    atomicMax(&p.ws_thresh[mg], float_to_ordered_u32(rmax));
  }
  update_thresh(rmax, thresh, thresh_lo, thresh_adj);
}

template <int kWidth>
__device__ __forceinline__ void pull_global_thresh_subwarp(
    uint32_t mg,
    uint32_t lane_in_row,
    const MarkovParams& p,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  float gv = -INFINITY;
  if (lane_in_row == 0u && mg < p.B) {
    const uint32_t g_ord = __ldcg(&p.ws_thresh[mg]);
    if (g_ord > 0x007FFFFFu) {
      gv = ordered_u32_to_float(g_ord);
    }
  }
  const int src_lane = static_cast<int>((threadIdx.x & 31u) & ~static_cast<uint32_t>(kWidth - 1));
  gv = __shfl_sync(0xFFFFFFFFu, gv, src_lane);
  update_thresh(gv, thresh, thresh_lo, thresh_adj);
}

// Zero-divergence, zero-stack-frame single-pass 4-way ILP evaluation of 8 BF16 logits.
template <bool kAllGreedy>
__device__ __forceinline__ void eval_8bf16_u4(
    uint4 logit_u4,
    int32_t base,
    const RowMeta& meta,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if constexpr (kAllGreedy) {
    eval_8bf16_u4_greedy(logit_u4, base, best_val, best_idx);
    return;
  } else {
    if (meta.is_greedy != 0u) {
      eval_8bf16_u4_greedy(logit_u4, base, best_val, best_idx);
      return;
    }
    if (__builtin_expect(meta.use_fast_inv != 0u, 1)) {
      const float vmax = vec4_bf16_max(logit_u4);
      if (__builtin_expect(isnan(vmax), 0)) {
        update_best(-INFINITY, base, best_val, best_idx);
        return;
      }
      const bool has_ref = (best_idx != INT_MAX) || (thresh > -INFINITY);
      const float scale = meta.scale;
      const float e_max = vmax * scale;
      if (has_ref && e_max + kGumbelMaxBound < thresh_lo) {
        return;
      }
      const uint32_t r_thresh = compute_r_thresh(e_max, has_ref, thresh_adj);
      const uint32_t h_prefix = meta.h_prefix;
      const uint32_t m0 = static_cast<uint32_t>(base) * 0xCC9E2D51u;
      uint32_t hit_mask = 0u;
      murmur3_scan4_h10(h_prefix, m0, r_thresh, 0u, hit_mask);
      murmur3_scan4_h10(h_prefix, m0 + 4u * 0xCC9E2D51u, r_thresh, 4u, hit_mask);
      if (__builtin_expect(hit_mask != 0u, 0)) {
        const bool do_div = (meta.do_div != 0u);
        const float temp = meta.temp;
        while (hit_mask != 0u) {
          const int32_t k = __ffs(static_cast<int32_t>(hit_mask)) - 1;
          hit_mask &= (hit_mask - 1u);
          const int32_t idx = base + k;
          const uint32_t w = (k < 2) ? logit_u4.x
                           : ((k < 4) ? logit_u4.y : ((k < 6) ? logit_u4.z : logit_u4.w));
          const float f =
              ((k & 1) == 0) ? __uint_as_float(w << 16) : __uint_as_float(w & 0xFFFF0000u);
          if (isnan(f) || f == -INFINITY) {
            update_best(-INFINITY, idx, best_val, best_idx);
            continue;
          }
          const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(idx));
          const bool cur_ref = (best_idx != INT_MAX) || (thresh > -INFINITY);
          if (cur_ref && fmaf(static_cast<float>(__clz(r)), kLn2Upper, f * scale) < thresh_adj) {
            continue;
          }
          float f_exact = do_div ? (f / temp) : f;
          if (isnan(f_exact)) f_exact = -INFINITY;
          const float score = f_exact + gumbel_noise_from_r(r);
          update_best(score, idx, best_val, best_idx);
          update_thresh(best_val, thresh, thresh_lo, thresh_adj);
        }
      }
    } else {
      eval_8bf16_u4_exact(
          logit_u4, base, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  }
}

// Broadcast `RowMeta` across a subwarp of `kWidth` threads (0 SMEM!).
template <int kWidth>
__device__ __forceinline__ RowMeta load_row_meta_subwarp(
    uint32_t mg, uint32_t lane_in_row, const MarkovParams& p) {
  RowMeta meta{0.0f, 1.0f, 0u, 1u, 0u, 1u, 0u};
  if (lane_in_row == 0u && mg < p.B) {
    init_row_meta(meta, static_cast<int32_t>(mg), p);
  }
  const int src_lane = static_cast<int>((threadIdx.x & 31u) & ~static_cast<uint32_t>(kWidth - 1));
  uint32_t w0, w1, w2, w3;
  static_assert(sizeof(RowMeta) == 16u);
  const uint32_t* raw = reinterpret_cast<const uint32_t*>(&meta);
  w0 = __shfl_sync(0xFFFFFFFFu, raw[0], src_lane);
  w1 = __shfl_sync(0xFFFFFFFFu, raw[1], src_lane);
  w2 = __shfl_sync(0xFFFFFFFFu, raw[2], src_lane);
  w3 = __shfl_sync(0xFFFFFFFFu, raw[3], src_lane);
  RowMeta out;
  uint32_t* dst = reinterpret_cast<uint32_t*>(&out);
  dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
  return out;
}

// Single-pass zero-divergence 4-way ILP evaluation of 16 BF16 logits (`lo_u4`, `hi_u4`).
template <bool kAllGreedy>
__device__ __forceinline__ void eval_16bf16_u4x2(
    uint4 lo_u4,
    uint4 hi_u4,
    int32_t base,
    const RowMeta& meta,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if constexpr (kAllGreedy) {
    const uint32_t m0 =
        max_bf16x2_u32(max_bf16x2_u32(lo_u4.x, lo_u4.y), max_bf16x2_u32(lo_u4.z, lo_u4.w));
    const uint32_t m1 =
        max_bf16x2_u32(max_bf16x2_u32(hi_u4.x, hi_u4.y), max_bf16x2_u32(hi_u4.z, hi_u4.w));
    const float vmax = max_bf16x2_to_f32(max_bf16x2_u32(m0, m1));
    if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
      eval_8bf16_u4_greedy(lo_u4, base, best_val, best_idx);
      eval_8bf16_u4_greedy(hi_u4, base + 8, best_val, best_idx);
    }
    return;
  } else {
    if (meta.is_greedy != 0u) {
      const uint32_t m0 =
          max_bf16x2_u32(max_bf16x2_u32(lo_u4.x, lo_u4.y), max_bf16x2_u32(lo_u4.z, lo_u4.w));
      const uint32_t m1 =
          max_bf16x2_u32(max_bf16x2_u32(hi_u4.x, hi_u4.y), max_bf16x2_u32(hi_u4.z, hi_u4.w));
      const float vmax = max_bf16x2_to_f32(max_bf16x2_u32(m0, m1));
      if (__builtin_expect(vmax > best_val || best_idx == INT_MAX, 0)) {
        eval_8bf16_u4_greedy(lo_u4, base, best_val, best_idx);
        eval_8bf16_u4_greedy(hi_u4, base + 8, best_val, best_idx);
      }
      return;
    }
    if (__builtin_expect(meta.use_fast_inv != 0u, 1)) {
      const uint32_t m0 =
          max_bf16x2_u32(max_bf16x2_u32(lo_u4.x, lo_u4.y), max_bf16x2_u32(lo_u4.z, lo_u4.w));
      const uint32_t m1 =
          max_bf16x2_u32(max_bf16x2_u32(hi_u4.x, hi_u4.y), max_bf16x2_u32(hi_u4.z, hi_u4.w));
      const float vmax = max_bf16x2_to_f32(max_bf16x2_u32(m0, m1));
      if (__builtin_expect(isnan(vmax), 0)) {
        update_best(-INFINITY, base, best_val, best_idx);
        return;
      }
      const bool has_ref = (best_idx != INT_MAX) || (thresh > -INFINITY);
      const float scale = meta.scale;
      const float e_max = vmax * scale;
      if (has_ref && e_max + kGumbelMaxBound < thresh_lo) {
        return;
      }
      const float v_lo = max_bf16x2_to_f32(m0);
      const float v_hi = max_bf16x2_to_f32(m1);
      const uint32_t rt0 = compute_r_thresh(isnan(v_lo) ? e_max : (v_lo * scale), has_ref, thresh_adj);
      const uint32_t rt1 = compute_r_thresh(isnan(v_hi) ? e_max : (v_hi * scale), has_ref, thresh_adj);
      const uint32_t h_prefix = meta.h_prefix;
      const uint32_t mb = static_cast<uint32_t>(base) * 0xCC9E2D51u;
      uint32_t hit_mask = 0u;
      murmur3_scan4_h10(h_prefix, mb +  0u * 0xCC9E2D51u, rt0,  0u, hit_mask);
      murmur3_scan4_h10(h_prefix, mb +  4u * 0xCC9E2D51u, rt0,  4u, hit_mask);
      murmur3_scan4_h10(h_prefix, mb +  8u * 0xCC9E2D51u, rt1,  8u, hit_mask);
      murmur3_scan4_h10(h_prefix, mb + 12u * 0xCC9E2D51u, rt1, 12u, hit_mask);
      if (__builtin_expect(hit_mask != 0u, 0)) {
        const bool do_div = (meta.do_div != 0u);
        const float temp = meta.temp;
        while (hit_mask != 0u) {
          const int32_t k = __ffs(static_cast<int32_t>(hit_mask)) - 1;
          hit_mask &= (hit_mask - 1u);
          const int32_t idx = base + k;
          const uint4 grp = (k < 8) ? lo_u4 : hi_u4;
          const int32_t kk = k & 7;
          const uint32_t w = (kk < 2) ? grp.x : ((kk < 4) ? grp.y : ((kk < 6) ? grp.z : grp.w));
          const float f =
              ((kk & 1) == 0) ? __uint_as_float(w << 16) : __uint_as_float(w & 0xFFFF0000u);
          if (isnan(f) || f == -INFINITY) {
            update_best(-INFINITY, idx, best_val, best_idx);
            continue;
          }
          const uint32_t r = murmur3_finish(h_prefix, static_cast<uint32_t>(idx));
          const bool cur_ref = (best_idx != INT_MAX) || (thresh > -INFINITY);
          if (cur_ref && fmaf(static_cast<float>(__clz(r)), kLn2Upper, f * scale) < thresh_adj) {
            continue;
          }
          float f_exact = do_div ? (f / temp) : f;
          if (isnan(f_exact)) f_exact = -INFINITY;
          const float score = f_exact + gumbel_noise_from_r(r);
          update_best(score, idx, best_val, best_idx);
          update_thresh(best_val, thresh, thresh_lo, thresh_adj);
        }
      }
    } else {
      eval_8bf16_u4_exact(lo_u4, base, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
      eval_8bf16_u4_exact(hi_u4, base + 8, meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  }
}

// ---------------------------------------------------------------------------
// Pre-Gather Kernel (for R > 512 or B > 64)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(64) void dspark_markov_gather_emb_kernel(
    const void* __restrict__ prev_ids,
    int64_t prev_stride,
    const __nv_bfloat16* __restrict__ markov_w1,
    __nv_bfloat16* __restrict__ ws_emb,
    uint32_t V_in,
    uint32_t R,
    uint8_t prev_is_i64) {
  pdl_wait();
  const uint32_t b = blockIdx.x;
  const uint32_t k = (blockIdx.y * 64u + threadIdx.x) * 8u;
  if (k < R) {
    const int64_t row = load_clamped_prev(prev_ids, int64_t(b) * prev_stride, prev_is_i64 != 0u, V_in);
    *reinterpret_cast<uint4*>(ws_emb + uint64_t(b) * R + k) =
        *reinterpret_cast<const uint4*>(markov_w1 + row * int64_t(R) + k);
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Stage 2 Kernel (PDL-chained 1-warp/row reduction of [B, splits] uint64 partials)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(32) void dspark_markov_stage2_kernel(
    const uint64_t* __restrict__ ws_partials,
    int32_t* __restrict__ out_token_ids,
    uint32_t splits) {
  pdl_wait();
  const uint32_t row_id = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  uint64_t best = 0ull;
  const uint64_t row_off = uint64_t(row_id) * splits;
  for (uint32_t s = lane; s < splits; s += 32u) {
    const uint64_t v = ws_partials[row_off + s];
    if (v > best) best = v;
  }
  best = warp_max_u64(best);
  if (lane == 0u) {
    out_token_ids[row_id] = unpack_idx(best);
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Regime 1 (B == 1 && R == 512): Ultra-Lean 4-CTA/SM Quad-Balanced Split-V GEMV
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void dspark_markov_gemv_b1_r512_kernel(MarkovParams p) {
  constexpr uint32_t kWarps = 8u;
  __shared__ uint64_t smem_warp[kWarps];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t split_id = blockIdx.x;

  pdl_wait();

  const int64_t prev_row = load_clamped_prev(p.prev_ids, 0, p.prev_is_i64 != 0u, p.V_in);
  RowMeta meta;
  init_row_meta(meta, 0, p);

  const __nv_bfloat16* ep = p.markov_w1 + prev_row * 512ll + lane * 16u;
  u32x8 emb_reg;
  if ((reinterpret_cast<uintptr_t>(p.markov_w1) & 31u) == 0u) {
    emb_reg = load_u32x8_l2(ep);
  } else {
    const uint4 a = load_u32x4_l2(ep);
    const uint4 c = load_u32x4_l2(ep + 8u);
    emb_reg.v[0] = a.x; emb_reg.v[1] = a.y; emb_reg.v[2] = a.z; emb_reg.v[3] = a.w;
    emb_reg.v[4] = c.x; emb_reg.v[5] = c.y; emb_reg.v[6] = c.z; emb_reg.v[7] = c.w;
  }

  const bool w2_align32 = (reinterpret_cast<uintptr_t>(p.markov_w2) & 31u) == 0u;
  auto load_w2_row = [&](uint32_t v) -> u32x8 {
    const __nv_bfloat16* wp = p.markov_w2 + uint64_t(v) * 512ull + lane * 16u;
    if (w2_align32) return load_u32x8_l2(wp);
    const uint4 a = load_u32x4_l2(wp);
    const uint4 c = load_u32x4_l2(wp + 8u);
    u32x8 out;
    out.v[0] = a.x; out.v[1] = a.y; out.v[2] = a.z; out.v[3] = a.w;
    out.v[4] = c.x; out.v[5] = c.y; out.v[6] = c.z; out.v[7] = c.w;
    return out;
  };

  const uint32_t total_b32 = div_ceil_u32(p.V, 32u);
  const uint32_t base_b = total_b32 / p.splits;
  const uint32_t rem_b = total_b32 % p.splits;
  const uint32_t b_begin = split_id * base_b + (split_id < rem_b ? split_id : rem_b);
  const uint32_t b_end = b_begin + base_b + (split_id < rem_b ? 1u : 0u);
  const uint32_t cta_v0 = b_begin * 32u;
  const uint32_t cta_v1 = (b_end * 32u < p.V) ? (b_end * 32u) : p.V;
  const uint32_t cta_nv = (cta_v1 > cta_v0) ? (cta_v1 - cta_v0) : 0u;

  const uint32_t cta_quads = div_ceil_u32(cta_nv, 4u);
  const uint32_t wq_base = cta_quads / kWarps;
  const uint32_t wq_rem = cta_quads % kWarps;
  const uint32_t wq0 = wid * wq_base + (wid < wq_rem ? wid : wq_rem);
  const uint32_t wq1 = wq0 + wq_base + (wid < wq_rem ? 1u : 0u);
  const uint32_t w_v0 = cta_v0 + wq0 * 4u;
  const uint32_t w_v1 = (cta_v0 + wq1 * 4u < cta_v1) ? (cta_v0 + wq1 * 4u) : cta_v1;

  float best_val = -INFINITY;
  int32_t best_idx = INT_MAX;
  float thresh = -INFINITY;
  float thresh_lo = -INFINITY;
  float thresh_adj = -INFINITY;

  auto flush_batch = [&](uint32_t v_batch_base, uint32_t count, float my_dot) {
    const uint32_t v = v_batch_base + lane;
    if (lane < count) {
      const float base_v = bf16_to_f32(p.base_logits[v]);
      const __nv_bfloat16 logit_bf16 = f32_to_bf16(base_v + my_dot);
      if (p.out_draft_logits != nullptr) {
        p.out_draft_logits[v] = logit_bf16;
      }
      const float f = bf16_to_f32(logit_bf16);
      if (meta.is_greedy != 0u) {
        update_best(f, static_cast<int32_t>(v), best_val, best_idx);
      } else {
        eval_gumbel_scalar(
            f, static_cast<int32_t>(v), meta, best_val, best_idx, thresh, thresh_lo, thresh_adj);
      }
    }
    if (meta.is_greedy == 0u) {
      update_thresh(warp_max_f32(best_val), thresh, thresh_lo, thresh_adj);
    }
  };

  for (uint32_t v_batch = w_v0; v_batch < w_v1; v_batch += 32u) {
    const uint32_t count = (v_batch + 32u <= w_v1) ? 32u : (w_v1 - v_batch);
    float my_dot = 0.0f;
    const uint32_t full_q = count >> 2;
#pragma unroll 1
    for (uint32_t q = 0u; q < full_q; ++q) {
      const uint32_t v0 = v_batch + q * 4u;
      const u32x8 w0 = load_w2_row(v0 + 0u);
      const u32x8 w1 = load_w2_row(v0 + 1u);
      const u32x8 w2 = load_w2_row(v0 + 2u);
      const u32x8 w3 = load_w2_row(v0 + 3u);
      const float a0 = dot16_bf16_f32(emb_reg, w0, 0.0f);
      const float a1 = dot16_bf16_f32(emb_reg, w1, 0.0f);
      const float a2 = dot16_bf16_f32(emb_reg, w2, 0.0f);
      const float a3 = dot16_bf16_f32(emb_reg, w3, 0.0f);
      const float s0 = warp_sum_f32(a0);
      const float s1 = warp_sum_f32(a1);
      const float s2 = warp_sum_f32(a2);
      const float s3 = warp_sum_f32(a3);
      if (lane == q * 4u + 0u) my_dot = s0;
      if (lane == q * 4u + 1u) my_dot = s1;
      if (lane == q * 4u + 2u) my_dot = s2;
      if (lane == q * 4u + 3u) my_dot = s3;
    }
    for (uint32_t j = full_q * 4u; j < count; ++j) {
      const u32x8 w = load_w2_row(v_batch + j);
      const float s = warp_sum_f32(dot16_bf16_f32(emb_reg, w, 0.0f));
      if (lane == j) my_dot = s;
    }
    flush_batch(v_batch, count, my_dot);
  }

  const uint64_t local_packed = (best_idx == INT_MAX) ? 0ull : pack_val_idx(best_val, best_idx);
  const uint64_t cta_best = block_max_u64<static_cast<int32_t>(kWarps)>(local_packed, smem_warp);
  if (tid == 0u) {
    if (p.splits == 1u) {
      p.out_token_ids[0] = unpack_idx(cta_best);
    } else {
      p.ws_partials[split_id] = cta_best;
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Shared Cooperative SWIZZLE_128B Gather & Epilogue Helpers for `tcgen05`
// ---------------------------------------------------------------------------

template <uint32_t kBM_B, uint32_t kBlockThreads>
__device__ __forceinline__ void load_resident_emb_sw128(
    uint8_t* s_emb,
    const int64_t* s_prev_row,
    uint32_t m_base,
    uint32_t total_k_tiles,
    const MarkovParams& p) {
  const uint32_t tid = threadIdx.x;
  const uint32_t total_vec8 = total_k_tiles * kBM_B * 8u;
  for (uint32_t vec_i = tid; vec_i < total_vec8; vec_i += kBlockThreads) {
    const uint32_t c = vec_i & 7u;
    const uint32_t row_kt = vec_i >> 3;
    const uint32_t r = row_kt & (kBM_B - 1u);
    const uint32_t kt = row_kt / kBM_B;
    const uint32_t k_col = kt * 64u + c * 8u;
    const uint32_t mg = m_base + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (mg < p.B && k_col < p.R) {
      val = load_u32x4_l2(p.markov_w1 + s_prev_row[r] * int64_t(p.R) + k_col);
    }
    const uint32_t swiz_c = c ^ (r & 7u);
    uint8_t* dst = s_emb + (kt * kBM_B + r) * 128u + swiz_c * 16u;
    *reinterpret_cast<uint4*>(dst) = val;
  }
}

__device__ __forceinline__ uint32_t compute_align_flags(const MarkovParams& p) {
  uint32_t f = 0u;
  const bool b32 = ((reinterpret_cast<uintptr_t>(p.base_logits) & 31u) == 0u) &&
                   (p.B <= 1u || ((p.base_stride & 15) == 0));
  const bool b16 = b32 || (((reinterpret_cast<uintptr_t>(p.base_logits) & 15u) == 0u) &&
                           (p.B <= 1u || ((p.base_stride & 7) == 0)));
  if (b32) f |= kFlagBaseVec32;
  if (b16) f |= kFlagBaseVec16;
  if (p.out_draft_logits != nullptr) {
    const bool o32 = ((reinterpret_cast<uintptr_t>(p.out_draft_logits) & 31u) == 0u) &&
                     (p.B <= 1u || ((p.out_stride & 15) == 0));
    const bool o16 = o32 || (((reinterpret_cast<uintptr_t>(p.out_draft_logits) & 15u) == 0u) &&
                             (p.B <= 1u || ((p.out_stride & 7) == 0)));
    if (o32) f |= kFlagOutVec32;
    if (o16) f |= kFlagOutVec16;
  }
  return f;
}

__device__ __forceinline__ u32x8 prefetch_base_16elem(
    uint32_t mg, uint32_t v_base, uint32_t col16, uint32_t flags, const MarkovParams& p) {
  u32x8 out{};
  if (mg < p.B) {
    const __nv_bfloat16* ptr = p.base_logits + int64_t(mg) * p.base_stride + v_base + col16;
    if ((flags & kFlagBaseVec32) != 0u) {
      out = load_u32x8_l2(ptr);
    } else if ((flags & kFlagBaseVec16) != 0u) {
      const uint4 a = load_u32x4_l2(ptr);
      const uint4 b = load_u32x4_l2(ptr + 8u);
      out.v[0] = a.x; out.v[1] = a.y; out.v[2] = a.z; out.v[3] = a.w;
      out.v[4] = b.x; out.v[5] = b.y; out.v[6] = b.z; out.v[7] = b.w;
    }
  }
  return out;
}

__device__ __forceinline__ void store_bf16x2_pair(__nv_bfloat16* dst, uint32_t w) {
  const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
  const uint16_t hi = static_cast<uint16_t>(w >> 16);
  *reinterpret_cast<uint16_t*>(dst + 0) = lo;
  *reinterpret_cast<uint16_t*>(dst + 1) = hi;
}

// Coalesced 8-BF16/thread epilogue from linear padded `s_epi` (`1cta_64v`).
// Zero stack frame, zero spills, zero bank conflicts.
template <bool kAllGreedy>
__device__ __forceinline__ void process_1row_8elem(
    const float* __restrict__ s_epi_row,
    uint4 base_u4,
    uint32_t mg,
    uint32_t v_base,
    uint32_t col8,
    uint32_t flags,
    bool full_v,
    bool seed_first,
    const RowMeta& meta,
    const MarkovParams& p,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if (full_v && ((flags & kFlagBaseVec16) != 0u)) {
    uint4 logit_u4{};
    if (mg < p.B) {
      const float* src = s_epi_row + col8;
      const float4 f0 = *reinterpret_cast<const float4*>(src);
      const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
      float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
      add_bf16_u4_to_8f32(base_u4, vals);
      logit_u4 = pack_8f32_to_bf16_u4(vals);
      if (p.out_draft_logits != nullptr) {
        __nv_bfloat16* dst = p.out_draft_logits + int64_t(mg) * p.out_stride + v_base + col8;
        if ((flags & kFlagOutVec16) != 0u) {
          *reinterpret_cast<uint4*>(dst) = logit_u4;
        } else {
          store_bf16x2_pair(dst + 0, logit_u4.x);
          store_bf16x2_pair(dst + 2, logit_u4.y);
          store_bf16x2_pair(dst + 4, logit_u4.z);
          store_bf16x2_pair(dst + 6, logit_u4.w);
        }
      }
    }
    if constexpr (!kAllGreedy) {
      if (seed_first) {
        if (mg < p.B && meta.is_greedy == 0u && meta.use_fast_inv != 0u) {
          seed_max_logit_u4(
              logit_u4, static_cast<int32_t>(v_base + col8), meta,
              best_val, best_idx, thresh, thresh_lo, thresh_adj);
        }
        update_thresh(subwarp_max_f32<8>(best_val), thresh, thresh_lo, thresh_adj);
      }
    }
    if (mg < p.B) {
      eval_8bf16_u4<kAllGreedy>(
          logit_u4, static_cast<int32_t>(v_base + col8), meta,
          best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  } else if (mg < p.B) {
#pragma unroll 1
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t v = v_base + col8 + k;
      if (full_v || v < p.V) {
        const float dot = s_epi_row[col8 + k];
        const float base_v = bf16_to_f32(p.base_logits[int64_t(mg) * p.base_stride + v]);
        const __nv_bfloat16 logit_bf16 = f32_to_bf16(base_v + dot);
        if (p.out_draft_logits != nullptr) {
          p.out_draft_logits[int64_t(mg) * p.out_stride + v] = logit_bf16;
        }
        const float f = bf16_to_f32(logit_bf16);
        if constexpr (kAllGreedy) {
          update_best(f, static_cast<int32_t>(v), best_val, best_idx);
        } else {
          if (meta.is_greedy != 0u) {
            update_best(f, static_cast<int32_t>(v), best_val, best_idx);
          } else {
            eval_gumbel_scalar(
                f, static_cast<int32_t>(v), meta,
                best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
        }
      }
    }
  }
}

// Coalesced 16-BF16/thread epilogue from XOR-swizzled 64x64 `s_epi` (4 threads/row -> 128B cache
// line, v8 LDG/STG, zero bank conflicts, single-pass 16-elem Murmur3, zero stack frame/spills).
template <bool kAllGreedy>
__device__ __forceinline__ void process_1row_16elem_sw64(
    const float* __restrict__ s_epi_row,
    uint32_t sw_r,
    const u32x8& base_v8,
    uint32_t mg,
    uint32_t v_base,
    uint32_t col16,
    uint32_t flags,
    bool full_v,
    bool seed_first,
    const RowMeta& meta,
    const MarkovParams& p,
    float& best_val,
    int32_t& best_idx,
    float& thresh,
    float& thresh_lo,
    float& thresh_adj) {
  if (full_v && ((flags & kFlagBaseVec16) != 0u)) {
    uint4 lo_u4{}, hi_u4{};
    if (mg < p.B) {
      const float4* src4 = reinterpret_cast<const float4*>(s_epi_row);
      const uint32_t j0 = col16 >> 2;
      {
        const float4 f0 = src4[(j0 + 0u) ^ sw_r];
        const float4 f1 = src4[(j0 + 1u) ^ sw_r];
        float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        add_bf16_u4_to_8f32(
            make_uint4(base_v8.v[0], base_v8.v[1], base_v8.v[2], base_v8.v[3]), vals);
        lo_u4 = pack_8f32_to_bf16_u4(vals);
      }
      {
        const float4 f2 = src4[(j0 + 2u) ^ sw_r];
        const float4 f3 = src4[(j0 + 3u) ^ sw_r];
        float vals[8] = {f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        add_bf16_u4_to_8f32(
            make_uint4(base_v8.v[4], base_v8.v[5], base_v8.v[6], base_v8.v[7]), vals);
        hi_u4 = pack_8f32_to_bf16_u4(vals);
      }
      if (p.out_draft_logits != nullptr) {
        __nv_bfloat16* dst = p.out_draft_logits + int64_t(mg) * p.out_stride + v_base + col16;
        if ((flags & kFlagOutVec32) != 0u) {
          store_u32x8_gmem(dst, lo_u4, hi_u4);
        } else if ((flags & kFlagOutVec16) != 0u) {
          reinterpret_cast<uint4*>(dst)[0] = lo_u4;
          reinterpret_cast<uint4*>(dst)[1] = hi_u4;
        } else {
          store_bf16x2_pair(dst + 0, lo_u4.x);
          store_bf16x2_pair(dst + 2, lo_u4.y);
          store_bf16x2_pair(dst + 4, lo_u4.z);
          store_bf16x2_pair(dst + 6, lo_u4.w);
          store_bf16x2_pair(dst + 8, hi_u4.x);
          store_bf16x2_pair(dst + 10, hi_u4.y);
          store_bf16x2_pair(dst + 12, hi_u4.z);
          store_bf16x2_pair(dst + 14, hi_u4.w);
        }
      }
    }
    if constexpr (!kAllGreedy) {
      if (seed_first) {
        if (mg < p.B && meta.is_greedy == 0u && meta.use_fast_inv != 0u) {
          const float vlo = vec4_bf16_max(lo_u4);
          const float vhi = vec4_bf16_max(hi_u4);
          if (vhi > vlo) {
            seed_max_logit_u4(
                hi_u4, static_cast<int32_t>(v_base + col16 + 8u), meta,
                best_val, best_idx, thresh, thresh_lo, thresh_adj);
          } else {
            seed_max_logit_u4(
                lo_u4, static_cast<int32_t>(v_base + col16), meta,
                best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
        }
        update_thresh(subwarp_max_f32<4>(best_val), thresh, thresh_lo, thresh_adj);
      }
    }
    if (mg < p.B) {
      eval_16bf16_u4x2<kAllGreedy>(
          lo_u4, hi_u4, static_cast<int32_t>(v_base + col16), meta,
          best_val, best_idx, thresh, thresh_lo, thresh_adj);
    }
  } else if (mg < p.B) {
    const float4* src4 = reinterpret_cast<const float4*>(s_epi_row);
#pragma unroll 1
    for (uint32_t k = 0u; k < 16u; ++k) {
      const uint32_t v = v_base + col16 + k;
      if (full_v || v < p.V) {
        const uint32_t col = col16 + k;
        const float dot = reinterpret_cast<const float*>(&src4[(col >> 2) ^ sw_r])[col & 3u];
        const float base_v = bf16_to_f32(p.base_logits[int64_t(mg) * p.base_stride + v]);
        const __nv_bfloat16 logit_bf16 = f32_to_bf16(base_v + dot);
        if (p.out_draft_logits != nullptr) {
          p.out_draft_logits[int64_t(mg) * p.out_stride + v] = logit_bf16;
        }
        const float f = bf16_to_f32(logit_bf16);
        if constexpr (kAllGreedy) {
          update_best(f, static_cast<int32_t>(v), best_val, best_idx);
        } else {
          if (meta.is_greedy != 0u) {
            update_best(f, static_cast<int32_t>(v), best_val, best_idx);
          } else {
            eval_gumbel_scalar(
                f, static_cast<int32_t>(v), meta,
                best_val, best_idx, thresh, thresh_lo, thresh_adj);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 2 (B <= 64): Persistent Split-V `tcgen05` `cta_group::1` 64_V x {8,16,32,64}_B
// ---------------------------------------------------------------------------

template <uint32_t kBM_B, uint32_t kStages, bool kResidentEmb>
constexpr size_t smem_1cta_64v() {
  constexpr size_t kEmbBytes = kResidentEmb ? (size_t(kBM_B) * size_t(kMaxResidentRank) * 2u) : 0u;
  constexpr size_t kStageBytes =
      size_t(64u * kBK * 2u) + (kResidentEmb ? 0u : size_t(kBM_B * kBK * 2u));
  constexpr size_t kPipeBytes = size_t(kStages) * kStageBytes;
  constexpr size_t kEpiBytes = (2u * size_t(kBM_B) * 68u * sizeof(float) + 1023u) & ~size_t(1023u);
  return kHeaderBytes + kEmbBytes + kPipeBytes + kEpiBytes;
}

template <uint32_t kBM_B, uint32_t kStages, uint32_t kEpiThreads, uint32_t kMinBlocks,
          bool kResidentEmb, bool kAllGreedy>
__global__ __launch_bounds__(kEpiThreads + 64u, kMinBlocks) void dspark_markov_1cta_64v_kernel(
    const __grid_constant__ CUtensorMap tma_w2,
    const __grid_constant__ CUtensorMap tma_emb,
    MarkovParams p) {
  static_assert(kBM_B == 8u || kBM_B == 16u || kBM_B == 32u || kBM_B == 64u);
  constexpr uint32_t kBlockThreads = kEpiThreads + 64u;
  constexpr uint32_t kProdWarp = kEpiThreads / 32u;
  constexpr uint32_t kMmaWarp = kProdWarp + 1u;
  constexpr uint32_t kTileV = 64u;
  constexpr uint32_t kTmemBufCols = (kBM_B <= 32u) ? 32u : kBM_B;
  constexpr uint32_t kTotalTmemCols = 2u * kTmemBufCols;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kBM_B >> 3) << 17) | ((kTileV >> 4) << 24);
  constexpr uint32_t kW2Bytes = kTileV * kBK * 2u;      // 8192 B
  constexpr uint32_t kEmbTileBytes = kBM_B * kBK * 2u;  // 1024..8192 B
  constexpr uint32_t kStageStride = kResidentEmb ? kW2Bytes : (kW2Bytes + kEmbTileBytes);
  constexpr size_t kEmbBytes = kResidentEmb ? (size_t(kBM_B) * size_t(kMaxResidentRank) * 2u) : 0u;
  constexpr uint32_t kEpiStride = 68u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + 2u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + 2u);
  int64_t* s_prev_row = reinterpret_cast<int64_t*>(smem_raw + 512u);
  RowMeta* s_meta = reinterpret_cast<RowMeta*>(smem_raw + 1536u);

  uint8_t* s_emb = smem_raw + kHeaderBytes;
  uint8_t* pipe_base = s_emb + kEmbBytes;
  float* s_epi = reinterpret_cast<float*>(pipe_base + size_t(kStages) * kStageStride);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t split_id = blockIdx.x;
  const uint32_t m_base = blockIdx.y * kBM_B;

  const uint32_t total_k_tiles = div_ceil_u32(p.R, kBK);
  const uint32_t total_v_tiles = div_ceil_u32(p.V, kTileV);
  const uint32_t base_v = total_v_tiles / p.splits;
  const uint32_t rem_v = total_v_tiles % p.splits;
  const uint32_t vt_begin = split_id * base_v + (split_id < rem_v ? split_id : rem_v);
  const uint32_t vt_end = vt_begin + base_v + (split_id < rem_v ? 1u : 0u);
  const uint32_t num_v_tiles = vt_end - vt_begin;

  pdl_wait();

  if (wid == 0u) {
    tmem_alloc_1cta<kTotalTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid < 2u) {
      mbar_init(&tmem_full_mbar[tid], 1u);
      mbar_init(&tmem_empty_mbar[tid], 1u);
    }
    fence_barrier_init();
  }

  if (tid < kBM_B) {
    const uint32_t mg = m_base + tid;
    if (mg < p.B) {
      if constexpr (kResidentEmb) {
        s_prev_row[tid] = load_clamped_prev(
            p.prev_ids, int64_t(mg) * p.prev_stride, p.prev_is_i64 != 0u, p.V_in);
      }
      if constexpr (!kAllGreedy) init_row_meta(s_meta[tid], static_cast<int32_t>(mg), p);
    } else {
      if constexpr (kResidentEmb) s_prev_row[tid] = 0;
      if constexpr (!kAllGreedy) s_meta[tid] = RowMeta{0.0f, 1.0f, 0u, 1u, 0u, 1u, 0u};
    }
  }
  __syncthreads();

  if constexpr (kResidentEmb) {
    load_resident_emb_sw128<kBM_B, kBlockThreads>(s_emb, s_prev_row, m_base, total_k_tiles, p);
    fence_proxy_async_cta();
    __syncthreads();
  }

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == kProdWarp) {
    if (elect_one()) {
      uint32_t st = 0u;
      uint32_t ep = 1u;
      uint32_t step = 0u;
      for (uint32_t vt = vt_begin; vt < vt_end; ++vt) {
        const int32_t v_base = static_cast<int32_t>(vt * kTileV);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < total_k_tiles; ++kt) {
          if (step >= kStages) mbar_wait_sleep_cta(&empty_mbar[st], ep);
          uint8_t* dst = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          mbar_expect_tx_cta(&full_mbar[st], kStageStride);
          tma_1cta(dst, &tma_w2, kc, v_base, &full_mbar[st]);
          if constexpr (!kResidentEmb) {
            tma_1cta(dst + kW2Bytes, &tma_emb, kc, static_cast<int32_t>(m_base), &full_mbar[st]);
          }
          ++step;
          if (++st == kStages) {
            st = 0u;
            ep ^= 1u;
          }
        }
      }
    }
  } else if (wid == kMmaWarp) {
    if (elect_one()) {
      const uint32_t base_w2 = make_sw128_desc_lo(to_shared(pipe_base));
      const uint32_t base_emb = kResidentEmb
          ? make_sw128_desc_lo(to_shared(s_emb))
          : make_sw128_desc_lo(to_shared(pipe_base) + kW2Bytes);
      uint32_t st = 0u;
      uint32_t fp = 0u;
      for (uint32_t vi = 0u; vi < num_v_tiles; ++vi) {
        const uint32_t tbuf = vi & 1u;
        if (vi >= 2u) {
          const uint32_t tep = ((vi - 2u) >> 1) & 1u;
          mbar_wait_sleep_cta(&tmem_empty_mbar[tbuf], tep);
          tc_fence_after();
        }
        const uint32_t tmem_d = tmem_base + tbuf * kTmemBufCols;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < total_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], fp);
          const uint32_t dw_lo = base_w2 + st * (kStageStride >> 4);
          const uint32_t de_lo = kResidentEmb
              ? (base_emb + kt * (kEmbTileBytes >> 4))
              : (base_emb + st * (kStageStride >> 4));
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            tc_umma_1cta<kIdesc>(
                tmem_d,
                pack_sw128_desc(dw_lo + ks * 2u),
                pack_sw128_desc(de_lo + ks * 2u),
                (kt == 0u && ks == 0u) ? 0u : 1u);
          }
          tc_commit_1cta(&empty_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            fp ^= 1u;
          }
        }
        tc_commit_1cta(&tmem_full_mbar[tbuf]);
      }
    }
  } else {
    const uint32_t lane = tid & 31u;
    const uint32_t n_local = (wid << 4) | (lane & 15u);
    const uint32_t my_row = tid >> 3;
    const uint32_t col8 = (tid & 7u) * 8u;
    const bool row_active = (my_row < kBM_B);
    const uint32_t mg = m_base + my_row;
    const RowMeta my_meta = (!kAllGreedy && row_active)
        ? s_meta[my_row]
        : RowMeta{0.0f, 1.0f, 0u, 1u, 0u, 1u, 0u};
    constexpr uint32_t kEpiBufElems = kBM_B * kEpiStride;
    const uint32_t flags = compute_align_flags(p);

    float best_val = -INFINITY;
    int32_t best_idx = INT_MAX;
    float thresh = -INFINITY;
    float thresh_lo = -INFINITY;
    float thresh_adj = -INFINITY;

    uint4 base_cur{};
    if (num_v_tiles > 0u) {
      const uint32_t v0 = vt_begin * kTileV;
      if (v0 + kTileV <= p.V && ((flags & kFlagBaseVec16) != 0u) && row_active && mg < p.B) {
        base_cur = load_u32x4_l2(p.base_logits + int64_t(mg) * p.base_stride + v0 + col8);
      }
    }

    for (uint32_t vi = 0u; vi < num_v_tiles; ++vi) {
      const uint32_t v_base = (vt_begin + vi) * kTileV;
      const bool full_v = (v_base + kTileV <= p.V);
      const uint32_t tbuf = vi & 1u;
      const uint32_t tfp = (vi >> 1) & 1u;
      float* s_epi_buf = s_epi + tbuf * kEpiBufElems;

      if constexpr (!kAllGreedy) {
        if ((vi == 1u || vi == 2u || vi == 4u) && p.ws_thresh != nullptr) {
          pull_global_thresh_subwarp<8>(
              row_active ? mg : p.B, tid & 7u, p, thresh, thresh_lo, thresh_adj);
        }
      }

      if (wid < 4u) {
        mbar_wait_sleep_cta(&tmem_full_mbar[tbuf], tfp);
        tc_fence_after();
        const uint32_t tmem_d = tmem_base + tbuf * kTmemBufCols;
        if constexpr (kBM_B == 8u) {
          float r[8];
          tc_ld_32x32b_x8(tmem_d, r);
          if (lane < 16u) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) s_epi_buf[i * kEpiStride + n_local] = r[i];
          }
        } else if constexpr (kBM_B == 16u) {
          float r[16];
          tc_ld_32x32b_x16(tmem_d, r);
          if (lane < 16u) {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s_epi_buf[i * kEpiStride + n_local] = r[i];
          }
        } else {
          constexpr uint32_t kChunks32 = kBM_B / 32u;
#pragma unroll
          for (uint32_t ch = 0u; ch < kChunks32; ++ch) {
            float r[32];
            tc_ld_32x32b_x32(tmem_d + ch * 32u, r);
            if (lane < 16u) {
#pragma unroll
              for (uint32_t i = 0u; i < 32u; ++i) {
                s_epi_buf[(ch * 32u + i) * kEpiStride + n_local] = r[i];
              }
            }
          }
        }
        tc_fence_before();
      }
      bar_sync_epi<kEpiThreads>();
      if (tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[tbuf]);

      uint4 base_next{};
      if (vi + 1u < num_v_tiles) {
        const uint32_t nv = (vt_begin + vi + 1u) * kTileV;
        if (nv + kTileV <= p.V && ((flags & kFlagBaseVec16) != 0u) && row_active && mg < p.B) {
          base_next = load_u32x4_l2(p.base_logits + int64_t(mg) * p.base_stride + nv + col8);
        }
      }

      if (row_active) {
        process_1row_8elem<kAllGreedy>(
            s_epi_buf + my_row * kEpiStride, base_cur, mg, v_base, col8, flags, full_v,
            (vi == 0u), my_meta, p, best_val, best_idx, thresh, thresh_lo, thresh_adj);
      }
      if constexpr (!kAllGreedy) {
        if (vi <= 2u) {
          const bool do_pub = (p.ws_thresh != nullptr) && (vi == 0u || vi == 2u);
          publish_row_thresh_subwarp<8>(
              best_val, row_active ? mg : p.B, tid & 7u, do_pub, p, thresh, thresh_lo, thresh_adj);
        } else if (__any_sync(0xFFFFFFFFu, best_val > thresh)) {
          update_thresh(subwarp_max_f32<8>(best_val), thresh, thresh_lo, thresh_adj);
        }
      }
      base_cur = base_next;
    }

    const uint64_t local_packed =
        (row_active && mg < p.B && best_idx != INT_MAX)
            ? pack_val_idx(best_val, best_idx)
            : 0ull;
    const uint64_t row_best = subwarp_max_u64<8>(local_packed);
    if (row_active && (tid & 7u) == 0u && mg < p.B) {
      if (p.splits == 1u) {
        p.out_token_ids[mg] = unpack_idx(row_best);
      } else {
        p.ws_partials[uint64_t(mg) * p.splits + split_id] = row_best;
      }
    }
  }

  __syncthreads();
  if (wid == 0u) {
    tmem_dealloc_1cta<kTotalTmemCols>(tmem_base);
    if ((tid & 31u) == 0u) pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Regime 3 (B > 64): 2-CTA/SM Persistent Split-V `tcgen05` `cta_group::1` 64_B x 128_V
// PDL-chained gather_emb streams [64_B, K] from L2 -> frees 64 KiB SMEM for kStages=3 (96 KiB/SM
// w2 in flight!) + XOR-swizzled ping-pong s_epi[2] (32 KiB -> ONLY 1 bar.sync per 64 V-cols!).
// 320 threads/CTA (2 CTAs/SM = 20 warps/SM, 105 KiB SMEM <= 113 KiB, 512 TMEM cols/SM).
// ---------------------------------------------------------------------------

constexpr size_t kHeader2OccBytes = 1024u;

template <uint32_t kStages>
constexpr size_t smem_1cta_64b_2occ() {
  constexpr size_t kStageBytes = size_t(64u * kBK * 2u) + size_t(128u * kBK * 2u);  // 24 KiB
  constexpr size_t kPipeBytes = size_t(kStages) * kStageBytes;                      // 72 KiB (kStages=3)
  constexpr size_t kEpiBytes = 2u * 64u * 64u * sizeof(float);                      // 32 KiB ping-pong
  return kHeader2OccBytes + kPipeBytes + kEpiBytes;                                 // 105 KiB <= 113 KiB
}

template <uint32_t kStages, bool kAllGreedy>
__global__ __launch_bounds__(320, 2) void dspark_markov_1cta_64b_2occ_kernel(
    const __grid_constant__ CUtensorMap tma_emb,
    const __grid_constant__ CUtensorMap tma_w2,
    MarkovParams p) {
  constexpr uint32_t kEpiThreads = 256u;
  constexpr uint32_t kProdWarp = 8u;
  constexpr uint32_t kMmaWarp = 9u;
  constexpr uint32_t kBM_B = 64u;
  constexpr uint32_t kTileV = 128u;
  constexpr uint32_t kHalves = 2u;
  constexpr uint32_t kTmemBufCols = 128u;
  constexpr uint32_t kTotalTmemCols = 256u;
  constexpr uint32_t kIdesc =
      (1u << 4) | (1u << 7) | (1u << 10) | ((kTileV >> 3) << 17) | ((kBM_B >> 4) << 24);
  constexpr uint32_t kEmbTileBytes = kBM_B * kBK * 2u;  // 8192 B
  constexpr uint32_t kW2Bytes = kTileV * kBK * 2u;      // 16384 B
  constexpr uint32_t kStageStride = kEmbTileBytes + kW2Bytes;
  constexpr uint32_t kEpiBufElems = 64u * 64u;

  extern __shared__ uint8_t smem_raw[];
  uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_raw);
  uint64_t* empty_mbar = full_mbar + kStages;
  uint64_t* tmem_full_mbar = empty_mbar + kStages;
  uint64_t* tmem_empty_mbar = tmem_full_mbar + 2u;
  uint32_t* tmem_base_smem = reinterpret_cast<uint32_t*>(tmem_empty_mbar + 2u);

  uint8_t* pipe_base = smem_raw + kHeader2OccBytes;
  float* s_epi = reinterpret_cast<float*>(pipe_base + size_t(kStages) * kStageStride);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t m_base = blockIdx.x * kBM_B;
  const uint32_t split_id = blockIdx.y;

  const uint32_t total_k_tiles = div_ceil_u32(p.R, kBK);
  const uint32_t total_v_tiles = div_ceil_u32(p.V, kTileV);
  const uint32_t base_v = total_v_tiles / p.splits;
  const uint32_t rem_v = total_v_tiles % p.splits;
  const uint32_t vt_begin = split_id * base_v + (split_id < rem_v ? split_id : rem_v);
  const uint32_t vt_end = vt_begin + base_v + (split_id < rem_v ? 1u : 0u);
  const uint32_t num_v_tiles = vt_end - vt_begin;

  pdl_wait();

  if (wid == 0u) {
    tmem_alloc_1cta<kTotalTmemCols>(tmem_base_smem);
    tmem_relinquish_1cta();
  }
  if (tid < kStages) {
    mbar_init(&full_mbar[tid], 1u);
    mbar_init(&empty_mbar[tid], 1u);
    if (tid < 2u) {
      mbar_init(&tmem_full_mbar[tid], 1u);
      mbar_init(&tmem_empty_mbar[tid], 1u);
    }
    fence_barrier_init();
  }
  __syncthreads();

  const uint32_t tmem_base = *tmem_base_smem;

  if (wid == kProdWarp) {
    if (elect_one()) {
      uint32_t st = 0u;
      uint32_t ep = 1u;
      uint32_t step = 0u;
      for (uint32_t vt = vt_begin; vt < vt_end; ++vt) {
        const int32_t v_base = static_cast<int32_t>(vt * kTileV);
#pragma unroll 1
        for (uint32_t kt = 0u; kt < total_k_tiles; ++kt) {
          if (step >= kStages) mbar_wait_sleep_cta(&empty_mbar[st], ep);
          uint8_t* dst = pipe_base + st * kStageStride;
          const int32_t kc = static_cast<int32_t>(kt * kBK);
          mbar_expect_tx_cta(&full_mbar[st], kStageStride);
          tma_1cta(dst, &tma_emb, kc, static_cast<int32_t>(m_base), &full_mbar[st]);
          tma_1cta(dst + kEmbTileBytes, &tma_w2, kc, v_base, &full_mbar[st]);
          ++step;
          if (++st == kStages) {
            st = 0u;
            ep ^= 1u;
          }
        }
      }
    }
  } else if (wid == kMmaWarp) {
    if (elect_one()) {
      const uint32_t base_emb = make_sw128_desc_lo(to_shared(pipe_base));
      const uint32_t base_w2 = make_sw128_desc_lo(to_shared(pipe_base) + kEmbTileBytes);
      uint32_t st = 0u;
      uint32_t fp = 0u;
      for (uint32_t vi = 0u; vi < num_v_tiles; ++vi) {
        const uint32_t tbuf = vi & 1u;
        if (vi >= 2u) {
          const uint32_t tep = ((vi - 2u) >> 1) & 1u;
          mbar_wait_sleep_cta(&tmem_empty_mbar[tbuf], tep);
          tc_fence_after();
        }
        const uint32_t tmem_d = tmem_base + tbuf * kTmemBufCols;
#pragma unroll 1
        for (uint32_t kt = 0u; kt < total_k_tiles; ++kt) {
          mbar_wait_sleep_cta(&full_mbar[st], fp);
          const uint32_t da_lo = base_emb + st * (kStageStride >> 4);
          const uint32_t db_lo = base_w2 + st * (kStageStride >> 4);
#pragma unroll
          for (uint32_t ks = 0u; ks < 4u; ++ks) {
            tc_umma_1cta<kIdesc>(
                tmem_d,
                pack_sw128_desc(da_lo + ks * 2u),
                pack_sw128_desc(db_lo + ks * 2u),
                (kt == 0u && ks == 0u) ? 0u : 1u);
          }
          tc_commit_1cta(&empty_mbar[st]);
          if (++st == kStages) {
            st = 0u;
            fp ^= 1u;
          }
        }
        tc_commit_1cta(&tmem_full_mbar[tbuf]);
      }
    }
  } else {
    const uint32_t lane = tid & 31u;
    const uint32_t wg = wid >> 2;             // 0: cols 0..31, 1: cols 32..63 of current 64-col half
    const uint32_t w_in_wg = wid & 3u;
    const uint32_t tc_row = (w_in_wg << 4) | (lane & 15u);
    const uint32_t tc_sw = (tc_row & 7u) ^ (wg << 1);

    const uint32_t my_row = tid >> 2;
    const uint32_t col16 = (tid & 3u) * 16u;
    const uint32_t sw_r = (my_row & 7u) ^ ((col16 & 32u) >> 4);
    const uint32_t mg = m_base + my_row;
    const RowMeta my_meta = kAllGreedy
        ? RowMeta{0.0f, 1.0f, 0u, 1u, 0u, 1u, 0u}
        : load_row_meta_subwarp<4>(mg, tid & 3u, p);
    const uint32_t flags = compute_align_flags(p);
    const uint32_t total_halves = num_v_tiles * kHalves;

    float best_val = -INFINITY;
    int32_t best_idx = INT_MAX;
    float thresh = -INFINITY;
    float thresh_lo = -INFINITY;
    float thresh_adj = -INFINITY;

    auto prefetch_half = [&](uint32_t hi_idx) -> u32x8 {
      if (hi_idx < total_halves) {
        const uint32_t nv = (vt_begin * kHalves + hi_idx) * 64u;
        if (nv + 64u <= p.V) {
          return prefetch_base_16elem(mg, nv, col16, flags, p);
        }
      }
      return u32x8{};
    };

    u32x8 base_cur = prefetch_half(0u);
    u32x8 base_n1{};
    if constexpr (kAllGreedy) {
      base_n1 = prefetch_half(1u);
    }

#pragma unroll 1
    for (uint32_t hi = 0u; hi < total_halves; ++hi) {
      const uint32_t vi = hi >> 1;
      const uint32_t h = hi & 1u;
      const uint32_t v_base = (vt_begin * kHalves + hi) * 64u;
      const bool has_h = (v_base < p.V);
      const bool full_v = (v_base + 64u <= p.V);
      const uint32_t tbuf = vi & 1u;
      const uint32_t tfp = (vi >> 1) & 1u;
      float* s_epi_buf = s_epi + h * kEpiBufElems;  // ping-pong s_epi[0] / s_epi[1]

      if constexpr (!kAllGreedy) {
        if ((hi == 1u || hi == 2u || hi == 4u) && p.ws_thresh != nullptr) {
          pull_global_thresh_subwarp<4>(mg, tid & 3u, p, thresh, thresh_lo, thresh_adj);
        }
      }

      // BOTH warpgroups (all 8 epilogue warps) run tc_ld + 8x STS.128 into s_epi[h] in parallel.
      if (h == 0u) {
        mbar_wait_sleep_cta(&tmem_full_mbar[tbuf], tfp);
        tc_fence_after();
      }
      if (has_h) {
        float r[32];
        tc_ld_32x32b_x32(tmem_base + tbuf * kTmemBufCols + h * 64u + wg * 32u, r);
        if (lane < 16u) {
          float4* tc_dst4 = reinterpret_cast<float4*>(s_epi_buf + tc_row * 64u) + wg * 8u;
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            tc_dst4[j ^ tc_sw] =
                make_float4(r[4u * j], r[4u * j + 1u], r[4u * j + 2u], r[4u * j + 3u]);
          }
        }
      }
      if (h == 1u) tc_fence_before();
      bar_sync_epi<kEpiThreads>();
      if (h == 1u && tid == 0u) mbar_arrive_cta(&tmem_empty_mbar[tbuf]);

      u32x8 base_next{};
      if constexpr (kAllGreedy) {
        base_next = prefetch_half(hi + 2u);
      } else {
        base_next = prefetch_half(hi + 1u);
      }

      if (has_h) {
        process_1row_16elem_sw64<kAllGreedy>(
            s_epi_buf + my_row * 64u, sw_r, base_cur, mg, v_base, col16, flags, full_v, (hi == 0u),
            my_meta, p, best_val, best_idx, thresh, thresh_lo, thresh_adj);
        if constexpr (!kAllGreedy) {
          if (hi <= 2u) {
            const bool do_pub = (p.ws_thresh != nullptr) && (hi == 0u || hi == 2u);
            publish_row_thresh_subwarp<4>(
                best_val, mg, tid & 3u, do_pub, p, thresh, thresh_lo, thresh_adj);
          } else if (__any_sync(0xFFFFFFFFu, best_val > thresh)) {
            update_thresh(subwarp_max_f32<4>(best_val), thresh, thresh_lo, thresh_adj);
          }
        }
      }
      if constexpr (kAllGreedy) {
        base_cur = base_n1;
        base_n1 = base_next;
      } else {
        base_cur = base_next;
      }
      // NO second bar_sync_epi needed: next iteration writes to the OTHER ping-pong buffer s_epi[h^1]!
    }

    const uint64_t local_packed =
        (mg < p.B && best_idx != INT_MAX) ? pack_val_idx(best_val, best_idx) : 0ull;
    const uint64_t row_best = subwarp_max_u64<4>(local_packed);
    if ((tid & 3u) == 0u && mg < p.B) {
      if (p.splits == 1u) {
        p.out_token_ids[mg] = unpack_idx(row_best);
      } else {
        p.ws_partials[uint64_t(mg) * p.splits + split_id] = row_best;
      }
    }
  }

  __syncthreads();
  if (wid == 0u) {
    tmem_dealloc_1cta<kTotalTmemCols>(tmem_base);
    if ((tid & 31u) == 0u) pdl_launch_dependents();
  }
}

// ---------------------------------------------------------------------------
// Host Helpers, Plan & Dispatch
// ---------------------------------------------------------------------------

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

inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

inline PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = []() {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    TVM_FFI_CHECK_CUDA_ERROR(cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status));
    TVM_FFI_ICHECK(status == cudaDriverEntryPointSuccess && ptr != nullptr);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

inline CUtensorMap make_bf16_tma_2d(
    const void* gmem_ptr, uint32_t cols_k, uint32_t rows, int64_t row_stride_elems,
    uint32_t box_rows) {
  CUtensorMap tm{};
  const cuuint64_t gdims[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstrides[1] = {static_cast<cuuint64_t>(row_stride_elems * 2ll)};
  const cuuint32_t box[2] = {kBK, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};
  const CUresult r = get_tma_encode_fn()(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(gmem_ptr),
      gdims, gstrides, box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(r, CUDA_SUCCESS);
  return tm;
}

inline uint32_t get_sm_count_cached(int dev_id) {
  if (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices)) {
    const int cached = g_sm_count_cache[dev_id].load(std::memory_order_acquire);
    if (cached > 0) return static_cast<uint32_t>(cached);
    int sm = 0;
    TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
    g_sm_count_cache[dev_id].store(sm, std::memory_order_release);
    return static_cast<uint32_t>(sm);
  }
  int sm = 0;
  TVM_FFI_CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id));
  return static_cast<uint32_t>(sm);
}

inline void set_kernel_dynamic_smem(const void* kernel_fn, size_t smem_bytes) {
  if (smem_bytes <= 48u * 1024u) return;
  TVM_FFI_CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
}

template <uint32_t kBM_B, uint32_t kStages, uint32_t kEpiThreads, uint32_t kMinBlocks>
inline void set_64v_resident_pair_smem() {
  constexpr size_t kSmem = smem_1cta_64v<kBM_B, kStages, true>();
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(
          dspark_markov_1cta_64v_kernel<kBM_B, kStages, kEpiThreads, kMinBlocks, true, true>),
      kSmem);
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(
          dspark_markov_1cta_64v_kernel<kBM_B, kStages, kEpiThreads, kMinBlocks, true, false>),
      kSmem);
}

// Configure dynamic SMEM for ALL instantiated kernels (both kAllGreedy=true and kAllGreedy=false
// siblings across all batch/rank buckets) once per device so CUDA Graph capture never hits an
// unconfigured sibling or bucket.
inline void ensure_dynamic_smem(int dev_id) {
  const bool cacheable = (dev_id >= 0 && dev_id < static_cast<int>(kMaxCachedDevices));
  if (cacheable && g_smem_configured_mask[dev_id].load(std::memory_order_acquire) != 0ull) return;

  set_64v_resident_pair_smem<8u,  8u, 128u, 2u>();
  set_64v_resident_pair_smem<16u, 8u, 128u, 2u>();
  set_64v_resident_pair_smem<32u, 7u, 256u, 2u>();
  set_64v_resident_pair_smem<64u, 8u, 512u, 1u>();

  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64v_kernel<8u, 8u, 128u, 2u, false, false>),
      smem_1cta_64v<8u, 8u, false>());
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64v_kernel<16u, 8u, 128u, 2u, false, false>),
      smem_1cta_64v<16u, 8u, false>());
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64v_kernel<32u, 6u, 256u, 2u, false, false>),
      smem_1cta_64v<32u, 6u, false>());
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64v_kernel<64u, 6u, 512u, 1u, false, false>),
      smem_1cta_64v<64u, 6u, false>());

  constexpr size_t kSmem2Occ = smem_1cta_64b_2occ<3u>();
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64b_2occ_kernel<3u, true>), kSmem2Occ);
  set_kernel_dynamic_smem(
      reinterpret_cast<const void*>(dspark_markov_1cta_64b_2occ_kernel<3u, false>), kSmem2Occ);

  if (cacheable) g_smem_configured_mask[dev_id].store(1ull, std::memory_order_release);
}

struct MarkovPlan {
  uint32_t splits;
  bool needs_emb_ws;
};

inline MarkovPlan compute_markov_plan(uint32_t B, uint32_t V, uint32_t R, uint32_t sm_count) {
  if (B == 1u && R == 512u) {
    const uint32_t total_blocks = div_ceil_u32(V, 32u);
    const uint32_t s = (4u * sm_count < total_blocks) ? (4u * sm_count) : total_blocks;
    return MarkovPlan{s > 0u ? s : 1u, false};
  }
  const bool needs_emb_ws = (R > kMaxResidentRank) || (B > 64u);
  if (B <= 32u) {
    const uint32_t total_tiles = div_ceil_u32(V, 64u);
    const uint32_t s = (2u * sm_count < total_tiles) ? (2u * sm_count) : total_tiles;
    return MarkovPlan{s > 0u ? s : 1u, needs_emb_ws};
  }
  if (B <= 64u) {
    const uint32_t total_tiles = div_ceil_u32(V, 64u);
    const uint32_t s = (sm_count < total_tiles) ? sm_count : total_tiles;
    return MarkovPlan{s > 0u ? s : 1u, needs_emb_ws};
  }
  const uint32_t total_tiles = div_ceil_u32(V, 128u);
  const uint32_t m_tiles = div_ceil_u32(B, 64u);
  const uint32_t target_s = (2u * sm_count) / m_tiles;
  const uint32_t max_s = (target_s > 0u) ? target_s : 1u;
  const uint32_t s = (max_s < total_tiles) ? max_s : total_tiles;
  return MarkovPlan{s > 0u ? s : 1u, needs_emb_ws};
}

inline void launch_stage2(const MarkovParams& p, cudaStream_t stream) {
  if (p.splits <= 1u) return;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.B, 1u, 1u);
  cfg.blockDim = dim3(32u, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(
      cudaLaunchKernelEx(&cfg, dspark_markov_stage2_kernel, p.ws_partials, p.out_token_ids, p.splits));
}

inline void launch_gather_emb(
    const MarkovParams& p, __nv_bfloat16* ws_emb, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.B, div_ceil_u32(p.R, 512u), 1u);
  cfg.blockDim = dim3(64u, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(
      &cfg, dspark_markov_gather_emb_kernel,
      p.prev_ids, p.prev_stride, p.markov_w1, ws_emb, p.V_in, p.R, p.prev_is_i64));
}

inline void launch_gemv_b1_r512(const MarkovParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.splits, 1u, 1u);
  cfg.blockDim = dim3(256u, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, dspark_markov_gemv_b1_r512_kernel, p));
  launch_stage2(p, stream);
}

template <uint32_t kBM_B, uint32_t kStages, uint32_t kEpiThreads, uint32_t kMinBlocks,
          bool kResidentEmb, bool kAllGreedy>
inline void launch_1cta_64v(
    int dev_id, const MarkovParams& p, const __nv_bfloat16* ws_emb, cudaStream_t stream) {
  const CUtensorMap tma_w2 = make_bf16_tma_2d(p.markov_w2, p.R, p.V, int64_t(p.R), 64u);
  CUtensorMap tma_emb{};
  if constexpr (!kResidentEmb) {
    tma_emb = make_bf16_tma_2d(ws_emb, p.R, p.B, int64_t(p.R), kBM_B);
  }
  constexpr size_t kSmem = smem_1cta_64v<kBM_B, kStages, kResidentEmb>();
  auto kfn = dspark_markov_1cta_64v_kernel<kBM_B, kStages, kEpiThreads, kMinBlocks, kResidentEmb, kAllGreedy>;
  ensure_dynamic_smem(dev_id);

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.splits, div_ceil_u32(p.B, kBM_B), 1u);
  cfg.blockDim = dim3(kEpiThreads + 64u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_w2, tma_emb, p));
  launch_stage2(p, stream);
}

template <uint32_t kStages, bool kAllGreedy>
inline void launch_1cta_64b_2occ(
    int dev_id, const MarkovParams& p, const __nv_bfloat16* ws_emb, cudaStream_t stream) {
  const CUtensorMap tma_w2 = make_bf16_tma_2d(p.markov_w2, p.R, p.V, int64_t(p.R), 128u);
  const CUtensorMap tma_emb = make_bf16_tma_2d(ws_emb, p.R, p.B, int64_t(p.R), 64u);
  constexpr size_t kSmem = smem_1cta_64b_2occ<kStages>();
  auto kfn = dspark_markov_1cta_64b_2occ_kernel<kStages, kAllGreedy>;
  ensure_dynamic_smem(dev_id);

  cudaLaunchConfig_t cfg{};
  // M-inner grid: (m_tiles, splits) so all M-tiles of split_id run concurrently and share w2 in L2.
  cfg.gridDim = dim3(div_ceil_u32(p.B, 64u), p.splits, 1u);
  cfg.blockDim = dim3(320u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kfn, tma_emb, tma_w2, p));
  launch_stage2(p, stream);
}

// ---------------------------------------------------------------------------
// TVM-FFI Entrypoint
// ---------------------------------------------------------------------------

void RunDsparkMarkovSampleStep(
    tvm::ffi::TensorView prev_token_ids,
    tvm::ffi::TensorView markov_w1,
    tvm::ffi::TensorView markov_w2,
    tvm::ffi::TensorView base_logits,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView seeds,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView out_token_ids,
    tvm::ffi::TensorView out_draft_logits,
    tvm::ffi::TensorView workspace,
    int32_t has_temperatures,
    int32_t has_out_draft_logits,
    int32_t apply_temperature,
    int32_t is_drafting) {
  TVM_FFI_ICHECK_EQ(base_logits.device().device_type, kDLCUDA);
  const int dev_id = base_logits.device().device_id;
  TVM_FFI_ICHECK_EQ(prev_token_ids.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(prev_token_ids.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(markov_w1.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(markov_w1.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(markov_w2.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(markov_w2.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_token_ids.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out_token_ids.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(workspace.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(workspace.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_i32(prev_token_ids) || is_i64(prev_token_ids));
  TVM_FFI_ICHECK(is_bf16(markov_w1) && is_bf16(markov_w2) && is_bf16(base_logits));
  TVM_FFI_ICHECK(is_i32(out_token_ids));
  TVM_FFI_ICHECK(is_u8(workspace) && workspace.ndim() == 1 && workspace.IsContiguous());

  TVM_FFI_ICHECK_EQ(base_logits.ndim(), 2);
  TVM_FFI_ICHECK_EQ(base_logits.stride(1), 1);
  TVM_FFI_ICHECK_EQ(markov_w1.ndim(), 2);
  TVM_FFI_ICHECK(markov_w1.IsContiguous());
  TVM_FFI_ICHECK_EQ(markov_w2.ndim(), 2);
  TVM_FFI_ICHECK(markov_w2.IsContiguous());

  const int64_t B64 = base_logits.size(0);
  const int64_t V64 = base_logits.size(1);
  const int64_t Vin64 = markov_w1.size(0);
  const int64_t R64 = markov_w1.size(1);

  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_GT(Vin64, 0);
  TVM_FFI_ICHECK_GT(R64, 0);
  TVM_FFI_ICHECK_EQ(R64 & 7, 0);
  TVM_FFI_ICHECK_LE(B64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_LE(V64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_LE(Vin64, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_LE(R64, int64_t(INT32_MAX));

  TVM_FFI_ICHECK_EQ(markov_w2.size(0), V64);
  TVM_FFI_ICHECK_EQ(markov_w2.size(1), R64);
  TVM_FFI_ICHECK(prev_token_ids.ndim() == 1 && prev_token_ids.size(0) == B64);
  TVM_FFI_ICHECK(B64 <= 1 || prev_token_ids.stride(0) >= 0);
  TVM_FFI_ICHECK(B64 <= 1 || base_logits.stride(0) >= 0);
  TVM_FFI_ICHECK(out_token_ids.ndim() == 1 && out_token_ids.IsContiguous() && out_token_ids.size(0) == B64);

  if (has_temperatures != 0) {
    TVM_FFI_ICHECK(is_f32(temperatures) && temperatures.ndim() == 1 && temperatures.IsContiguous() && temperatures.size(0) == B64);
    TVM_FFI_ICHECK(is_i64(seeds) && seeds.ndim() == 1 && seeds.IsContiguous() && seeds.size(0) == B64);
    TVM_FFI_ICHECK((is_i32(pos) || is_i64(pos)) && pos.ndim() == 1 && pos.IsContiguous() && pos.size(0) == B64);
  }
  if (has_out_draft_logits != 0) {
    TVM_FFI_ICHECK(is_bf16(out_draft_logits) && out_draft_logits.ndim() == 2);
    TVM_FFI_ICHECK_EQ(out_draft_logits.size(0), B64);
    TVM_FFI_ICHECK_EQ(out_draft_logits.size(1), V64);
    TVM_FFI_ICHECK_EQ(out_draft_logits.stride(1), 1);
    TVM_FFI_ICHECK(B64 <= 1 || out_draft_logits.stride(0) >= V64);
  }

  if (B64 == 0) return;

  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(markov_w1.data_ptr()) & uintptr_t(15)) == uintptr_t(0));
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(markov_w2.data_ptr()) & uintptr_t(15)) == uintptr_t(0));

  const uint32_t B = static_cast<uint32_t>(B64);
  const uint32_t V_in = static_cast<uint32_t>(Vin64);
  const uint32_t V = static_cast<uint32_t>(V64);
  const uint32_t R = static_cast<uint32_t>(R64);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t sm_count = get_sm_count_cached(dev_id);

  const MarkovPlan plan = compute_markov_plan(B, V, R, sm_count);
  const bool all_greedy = (has_temperatures == 0);
  uint64_t ws_off = 0ull;
  uint8_t* ws_raw = static_cast<uint8_t*>(workspace.data_ptr());
  uint64_t* ws_partials = nullptr;
  uint32_t* ws_thresh = nullptr;
  __nv_bfloat16* ws_emb = nullptr;
  if (plan.splits > 1u) {
    ws_partials = reinterpret_cast<uint64_t*>(ws_raw + ws_off);
    ws_off += align256_u64(uint64_t(B) * uint64_t(plan.splits) * 8ull);
    ws_thresh = reinterpret_cast<uint32_t*>(ws_raw + ws_off);
    ws_off += align256_u64(uint64_t(B) * 4ull);
  }
  if (plan.needs_emb_ws) {
    ws_emb = reinterpret_cast<__nv_bfloat16*>(ws_raw + ws_off);
    ws_off += align256_u64(uint64_t(B) * uint64_t(R) * 2ull);
  }
  if (ws_off > 0ull) {
    TVM_FFI_ICHECK_GE(static_cast<uint64_t>(workspace.size(0)), ws_off);
  }

  MarkovParams p{};
  p.prev_ids = prev_token_ids.data_ptr();
  p.prev_stride = (B > 1u) ? prev_token_ids.stride(0) : 1;
  p.markov_w1 = static_cast<const __nv_bfloat16*>(markov_w1.data_ptr());
  p.markov_w2 = static_cast<const __nv_bfloat16*>(markov_w2.data_ptr());
  p.base_logits = static_cast<const __nv_bfloat16*>(base_logits.data_ptr());
  p.base_stride = (B > 1u) ? base_logits.stride(0) : int64_t(V);
  p.temperatures = (has_temperatures != 0) ? static_cast<const float*>(temperatures.data_ptr()) : nullptr;
  p.seeds = (has_temperatures != 0) ? static_cast<const int64_t*>(seeds.data_ptr()) : nullptr;
  p.pos = (has_temperatures != 0) ? pos.data_ptr() : nullptr;
  p.out_token_ids = static_cast<int32_t*>(out_token_ids.data_ptr());
  p.out_draft_logits =
      (has_out_draft_logits != 0) ? static_cast<__nv_bfloat16*>(out_draft_logits.data_ptr()) : nullptr;
  p.out_stride = (has_out_draft_logits != 0 && B > 1u) ? out_draft_logits.stride(0) : int64_t(V);
  p.ws_partials = ws_partials;
  p.ws_thresh = (!all_greedy && plan.splits > 1u && !(B == 1u && R == 512u)) ? ws_thresh : nullptr;
  p.B = B;
  p.V_in = V_in;
  p.V = V;
  p.R = R;
  p.splits = plan.splits;
  p.prev_is_i64 = is_i64(prev_token_ids) ? 1u : 0u;
  p.pos_is_i64 = (has_temperatures != 0 && is_i64(pos)) ? 1u : 0u;
  p.apply_temperature = (apply_temperature != 0) ? 1u : 0u;
  p.is_drafting = (is_drafting != 0) ? 1u : 0u;

  ensure_dynamic_smem(dev_id);

  // Regime 1: B == 1 && R == 512 -> 4-CTA/SM quad-balanced register-FMA Split-V GEMV
  if (B == 1u && R == 512u) {
    launch_gemv_b1_r512(p, stream);
    return;
  }

  // Zero cross-split L2 threshold buffer before Stage 1 (only stochastic multi-split).
  if (p.ws_thresh != nullptr) {
    TVM_FFI_CHECK_CUDA_ERROR(cudaMemsetAsync(p.ws_thresh, 0, uint64_t(B) * sizeof(uint32_t), stream));
  }

  // Non-resident emb path (R > 512 or B > 64): pre-gather into workspace [B, R] BF16 for TMA.
  if (plan.needs_emb_ws) {
    launch_gather_emb(p, ws_emb, stream);
  }

  // Regime 2: B <= 64 -> Persistent Split-V `tcgen05` `cta_group::1` 64_V x {8,16,32,64}_B
  if (B <= 64u) {
    if (!plan.needs_emb_ws) {
      if (B <= 8u) {
        if (all_greedy) launch_1cta_64v<8u,  8u, 128u, 2u, true, true>(dev_id, p, ws_emb, stream);
        else            launch_1cta_64v<8u,  8u, 128u, 2u, true, false>(dev_id, p, ws_emb, stream);
      } else if (B <= 16u) {
        if (all_greedy) launch_1cta_64v<16u, 8u, 128u, 2u, true, true>(dev_id, p, ws_emb, stream);
        else            launch_1cta_64v<16u, 8u, 128u, 2u, true, false>(dev_id, p, ws_emb, stream);
      } else if (B <= 32u) {
        if (all_greedy) launch_1cta_64v<32u, 7u, 256u, 2u, true, true>(dev_id, p, ws_emb, stream);
        else            launch_1cta_64v<32u, 7u, 256u, 2u, true, false>(dev_id, p, ws_emb, stream);
      } else {
        if (all_greedy) launch_1cta_64v<64u, 8u, 512u, 1u, true, true>(dev_id, p, ws_emb, stream);
        else            launch_1cta_64v<64u, 8u, 512u, 1u, true, false>(dev_id, p, ws_emb, stream);
      }
    } else {
      if (B <= 8u)       launch_1cta_64v<8u,  8u, 128u, 2u, false, false>(dev_id, p, ws_emb, stream);
      else if (B <= 16u) launch_1cta_64v<16u, 8u, 128u, 2u, false, false>(dev_id, p, ws_emb, stream);
      else if (B <= 32u) launch_1cta_64v<32u, 6u, 256u, 2u, false, false>(dev_id, p, ws_emb, stream);
      else               launch_1cta_64v<64u, 6u, 512u, 1u, false, false>(dev_id, p, ws_emb, stream);
    }
    return;
  }

  // Regime 3: B > 64 -> PDL gather_emb + 2-CTA/SM `cta_group::1` 64_B x 128_V (kStages=3, ping-pong s_epi)
  if (all_greedy) launch_1cta_64b_2occ<3u, true>(dev_id, p, ws_emb, stream);
  else            launch_1cta_64b_2occ<3u, false>(dev_id, p, ws_emb, stream);
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunDsparkMarkovSampleStep);
