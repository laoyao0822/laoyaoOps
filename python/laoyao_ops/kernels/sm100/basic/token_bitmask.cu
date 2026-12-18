// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernel for `apply_token_bitmask_inplace`.
//
// In-place structured output / grammar token bitmasking (xgrammar / llguidance / vLLM aligned):
//   - Supports 2D `[B, V]` and 3D `[B, Q, V]` (DSpark) CUDA BF16 / FP32 `logits` (`stride(-1)==1`,
//     positive non-singleton outer strides), 2D `int32` `bitmask` `[B_m, M]` (`stride(1)==1`,
//     `stride(0) >= M >= ceil(V/32)`), and optional contiguous `int32` `row_indices` `[B_m]`
//     with CUDA-Graph-safe out-of-range skip (`b < 0 || b >= B`).
//   - Bit semantics (LSB-first): bit == 0 overwrites `logits[b, q, v] = -inf` (0xFF80 / 0xFF800000,
//     unconditionally replacing finite, +inf, or NaN); bit == 1 leaves exact bits untouched.
//     Bits >= V in the final int32 word and padded words >= ceil(V/32) are ignored.
//
// Key SM100/SM103 optimizations:
//   - 256-bit `v8.b32` (16 BF16 / 8 FP32 per lane = full 32B L2 sector!) for 32B-aligned rows,
//     128-bit `v4.b32` (8 BF16 / 4 FP32 per lane) for 16B-aligned rows, and write-only scalar
//     fallback for arbitrary element alignment / tail elements `v < V`.
//   - Warp-coalesced 1-word/lane bitmask load (`ld.global.nc.L2::256B.b32`) with warp-level
//     all-1 fast-skip (`__all_sync`, zero logits traffic), warp-level all-0 write-only fast path,
//     and ILP-2 back-to-back `v8` loads (`ld.global.L1::no_allocate.L2::64B.v8.b32` to avoid
//     sparse 256B over-prefetch) + branchless integer bit-select + `st.global.L1::no_allocate`
//     (preserving warm L2 for downstream top-k/top-p/sampling consumers).
//   - Adaptive 1-pass `v8` dispatch for small batches (`B_m = 1..8`) saturating all 148 SMs in
//     ~1.4–2.7 us, and warp-coalesced ILP-2 `v8` for larger batches approaching B300 HBM3e peak
//     in ONE single kernel launch (`cudaGraphGetNodes == 1`), with Blackwell PDL enabled.

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <climits>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

#ifndef LAOYAO_TOKEN_BITMASK_BF16
#error "LAOYAO_TOKEN_BITMASK_BF16 must be defined (0 for fp32, 1 for bf16)"
#endif

#ifndef LAOYAO_TOKEN_BITMASK_USE_PDL
#define LAOYAO_TOKEN_BITMASK_USE_PDL 1
#endif

namespace {

constexpr bool kBf16 = (LAOYAO_TOKEN_BITMASK_BF16 != 0);
using ElemT = std::conditional_t<kBf16, uint16_t, uint32_t>;
constexpr uint32_t kElemBytes = sizeof(ElemT);
constexpr ElemT kNegInfElem = kBf16 ? static_cast<ElemT>(0xFF80u) : static_cast<ElemT>(0xFF800000u);
constexpr uint32_t kNegInfU32 = kBf16 ? 0xFF80FF80u : 0xFF800000u;

constexpr uint32_t kElemsV8 = kBf16 ? 16u : 8u;
constexpr uint32_t kElemsV4 = kBf16 ? 8u : 4u;
constexpr uint32_t kAllOnesV8 = (1u << kElemsV8) - 1u;
constexpr uint32_t kAllOnesV4 = (1u << kElemsV4) - 1u;

constexpr int32_t kSmCount = 148;
constexpr int64_t kMaxGridX = 2147483647ll;

inline bool is_dtype(const tvm::ffi::TensorView& t, int code, int bits) {
  const DLDataType dt = t.dtype();
  return dt.code == code && dt.bits == bits && dt.lanes == 1;
}

inline bool is_logits_dtype(const tvm::ffi::TensorView& t) {
  return kBf16 ? is_dtype(t, kDLBfloat, 16) : is_dtype(t, kDLFloat, 32);
}

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a - 1u) / b + 1u;
}

struct FastDivmodU32 {
  uint32_t d;
  uint32_t mult;
  uint32_t shift;

  static FastDivmodU32 make(uint32_t divisor) {
    FastDivmodU32 f{divisor, 0u, 0u};
    if (divisor <= 1u) {
      return f;
    }
    uint32_t l = 0u;
    uint32_t v = divisor - 1u;
    while (v > 0u) {
      v >>= 1;
      ++l;
    }
    f.shift = l;
    const uint64_t num = ((uint64_t(1u) << l) - divisor) << 32;
    f.mult = static_cast<uint32_t>(num / divisor + 1ull);
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (d == 1u) {
      q = n;
      r = 0u;
      return;
    }
    const uint32_t t = __umulhi(mult, n);
    q = (t + ((n - t) >> 1)) >> (shift - 1u);
    r = n - q * d;
  }
};

// ---------------------------------------------------------------------------
// SM100 / SM103 PDL & Vector Memory Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait() {
#if LAOYAO_TOKEN_BITMASK_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if LAOYAO_TOKEN_BITMASK_USE_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

struct alignas(32) u32x8 {
  uint32_t v[8];
};

struct alignas(16) u32x4 {
  uint32_t v[4];
};

__device__ __forceinline__ u32x8 make_neginf_v8() {
  return u32x8{{kNegInfU32, kNegInfU32, kNegInfU32, kNegInfU32,
                kNegInfU32, kNegInfU32, kNegInfU32, kNegInfU32}};
}

__device__ __forceinline__ u32x4 make_neginf_v4() {
  return u32x4{{kNegInfU32, kNegInfU32, kNegInfU32, kNegInfU32}};
}

__device__ __forceinline__ uint32_t ld_bm_u32(const uint32_t* ptr) {
  uint32_t r;
  asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(r) : "l"(ptr));
  return r;
}

// L2::64B limits sparse mixed-chunk over-prefetch at 1% grammar density while maintaining
// full contiguous burst throughput when dense lanes issue back-to-back 32B loads.
__device__ __forceinline__ u32x8 ld_v8_64b(const void* ptr) {
  u32x8 r;
  asm volatile("ld.global.L1::no_allocate.L2::64B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr));
  return r;
}

// L1::no_allocate avoids polluting L1 while keeping written logits warm in Blackwell's 126 MB L2
// for downstream top-k/top-p/sampling kernels.
__device__ __forceinline__ void st_v8_na(void* ptr, const u32x8& r) {
  asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
                 "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
               : "memory");
}

__device__ __forceinline__ u32x4 ld_v4_64b(const void* ptr) {
  u32x4 r;
  asm volatile("ld.global.L1::no_allocate.L2::64B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_v4_na(void* ptr, const u32x4& r) {
  asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3])
               : "memory");
}

// Branchless bit-exact select: bit==1 keeps original bits (including NaN/-0.0), bit==0 -> -inf.
__device__ __forceinline__ void apply_mask_v8(u32x8& val, uint32_t sub) {
  if constexpr (kBf16) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = val.v[k];
      const uint32_t lo = (sub & (1u << (2 * k))) ? w : kNegInfU32;
      const uint32_t hi = (sub & (1u << (2 * k + 1))) ? w : kNegInfU32;
      val.v[k] = __byte_perm(lo, hi, 0x7610u);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      val.v[k] = (sub & (1u << k)) ? val.v[k] : kNegInfU32;
    }
  }
}

__device__ __forceinline__ void apply_mask_v4(u32x4& val, uint32_t sub) {
  if constexpr (kBf16) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w = val.v[k];
      const uint32_t lo = (sub & (1u << (2 * k))) ? w : kNegInfU32;
      const uint32_t hi = (sub & (1u << (2 * k + 1))) ? w : kNegInfU32;
      val.v[k] = __byte_perm(lo, hi, 0x7610u);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      val.v[k] = (sub & (1u << k)) ? val.v[k] : kNegInfU32;
    }
  }
}

// Write-only scalar tail / unaligned element masker: zero HBM reads of logits!
__device__ __forceinline__ void mask_tail_scalar(
    uint8_t* row_ptr,
    uint32_t v_base,
    uint32_t rem,
    uint32_t sub) {
  auto* row_elem = reinterpret_cast<ElemT*>(row_ptr) + static_cast<int64_t>(v_base);
  for (uint32_t k = 0u; k < rem; ++k) {
    if ((sub & (1u << k)) == 0u) {
      row_elem[k] = kNegInfElem;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel Parameters & Uniform Tile-to-Row Resolution
// ---------------------------------------------------------------------------

struct BitmaskParams {
  void* logits;
  const uint32_t* bitmask;
  const int32_t* row_indices;  // nullptr when row_indices is None
  int64_t s0_bytes;
  int64_t s1_bytes;
  int64_t bm_s0;
  int64_t total_tiles;
  int32_t B;
  int32_t Q;
  int32_t V;
  uint32_t tiles_per_row;
  FastDivmodU32 tiles_div;
  FastDivmodU32 q_div;
};

__device__ __forceinline__ bool resolve_tile_row_u32(
    const BitmaskParams& p,
    uint32_t tile,
    uint32_t& out_v_tile,
    uint8_t*& out_row_ptr,
    const uint32_t*& out_bm_row) {
  uint32_t row_u32;
  p.tiles_div.divmod(tile, row_u32, out_v_tile);
  uint32_t i_u32;
  uint32_t q_u32 = 0u;
  if (p.Q == 1) {
    i_u32 = row_u32;
  } else {
    p.q_div.divmod(row_u32, i_u32, q_u32);
  }

  const int32_t b = (p.row_indices != nullptr)
                        ? __ldg(p.row_indices + i_u32)
                        : static_cast<int32_t>(i_u32);
  if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(p.B)) {
    return false;
  }

  out_row_ptr = static_cast<uint8_t*>(p.logits)
                + static_cast<int64_t>(b) * p.s0_bytes
                + static_cast<int64_t>(q_u32) * p.s1_bytes;
  out_bm_row = p.bitmask + static_cast<int64_t>(i_u32) * p.bm_s0;
  return true;
}

__device__ __forceinline__ bool resolve_tile_row_i64(
    const BitmaskParams& p,
    int64_t tile,
    uint32_t& out_v_tile,
    uint8_t*& out_row_ptr,
    const uint32_t*& out_bm_row) {
  const int64_t row64 = tile / static_cast<int64_t>(p.tiles_per_row);
  out_v_tile = static_cast<uint32_t>(tile - row64 * static_cast<int64_t>(p.tiles_per_row));
  int64_t i64 = row64;
  int64_t q64 = 0;
  if (p.Q != 1) {
    i64 = row64 / static_cast<int64_t>(p.Q);
    q64 = row64 - i64 * static_cast<int64_t>(p.Q);
  }

  const int32_t b = (p.row_indices != nullptr)
                        ? __ldg(p.row_indices + i64)
                        : static_cast<int32_t>(i64);
  if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(p.B)) {
    return false;
  }

  out_row_ptr = static_cast<uint8_t*>(p.logits)
                + static_cast<int64_t>(b) * p.s0_bytes
                + q64 * p.s1_bytes;
  out_bm_row = p.bitmask + i64 * p.bm_s0;
  return true;
}

// ---------------------------------------------------------------------------
// Tier 1A: Warp-Coalesced ILP-2 256-bit `v8` Kernel (32B-aligned, Medium/Large Batch)
// Each warp loads 32 bitmask words (1024 tokens) once with zero redundancy, fast-skips
// all-1 warps, write-only streams all-0 warps, and overlaps 2 `v8` loads for mixed warps.
// Dispatched when total_tiles <= INT32_MAX (direct 1-tile/CTA, zero 64-bit division).
// ---------------------------------------------------------------------------

template <int BLOCK_THREADS, bool HAS_TAIL>
__global__ void __launch_bounds__(BLOCK_THREADS) bitmask_warp_v8_ilp_kernel(BitmaskParams p) {
  constexpr uint32_t kWarpsPerBlock = BLOCK_THREADS / 32u;
  constexpr uint32_t kWordsPerTile = kWarpsPerBlock * 32u;
  constexpr uint32_t kPasses = kBf16 ? 2u : 4u;  // 1024 tokens / (32 lanes * kElemsV8)

  pdl_wait();

  uint32_t v_tile;
  uint8_t* row_ptr;
  const uint32_t* bm_row;
  if (!resolve_tile_row_u32(p, blockIdx.x, v_tile, row_ptr, bm_row)) {
    pdl_launch_dependents();
    return;
  }

  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane_id = threadIdx.x & 31u;
  const uint32_t V_u32 = static_cast<uint32_t>(p.V);
  const uint32_t words_per_row = div_ceil_u32(V_u32, 32u);
  const uint32_t w_base = v_tile * kWordsPerTile + warp_id * 32u;
  if (w_base >= words_per_row) {
    pdl_launch_dependents();
    return;
  }

  const u32x8 kNegV8 = make_neginf_v8();

  // Fast path: all 32 words (1024 tokens) are strictly within [0, V).
  if (!HAS_TAIL || (w_base + 32u <= (V_u32 >> 5))) {
    const uint32_t w = ld_bm_u32(bm_row + w_base + lane_id);
    if (__all_sync(0xFFFFFFFFu, w == 0xFFFFFFFFu)) {
      pdl_launch_dependents();
      return;
    }
    if (__all_sync(0xFFFFFFFFu, w == 0u)) {
#pragma unroll
      for (uint32_t pass = 0u; pass < kPasses; ++pass) {
        const uint32_t v_idx = w_base * 32u + (pass * 32u + lane_id) * kElemsV8;
        st_v8_na(row_ptr + static_cast<int64_t>(v_idx) * kElemBytes, kNegV8);
      }
      pdl_launch_dependents();
      return;
    }

#pragma unroll
    for (uint32_t pass = 0u; pass < kPasses; pass += 2u) {
      const uint32_t src0 = kBf16 ? (pass * 16u + (lane_id >> 1))
                                  : (pass * 8u + (lane_id >> 2));
      const uint32_t src1 = kBf16 ? ((pass + 1u) * 16u + (lane_id >> 1))
                                  : ((pass + 1u) * 8u + (lane_id >> 2));
      const uint32_t wp0 = __shfl_sync(0xFFFFFFFFu, w, src0);
      const uint32_t wp1 = __shfl_sync(0xFFFFFFFFu, w, src1);
      const uint32_t sub0 = kBf16 ? ((lane_id & 1u) ? (wp0 >> 16) : (wp0 & 0xFFFFu))
                                  : ((wp0 >> ((lane_id & 3u) * 8u)) & 0xFFu);
      const uint32_t sub1 = kBf16 ? ((lane_id & 1u) ? (wp1 >> 16) : (wp1 & 0xFFFFu))
                                  : ((wp1 >> ((lane_id & 3u) * 8u)) & 0xFFu);

      const uint32_t v0_idx = w_base * 32u + (pass * 32u + lane_id) * kElemsV8;
      const uint32_t v1_idx = w_base * 32u + ((pass + 1u) * 32u + lane_id) * kElemsV8;
      void* ptr0 = row_ptr + static_cast<int64_t>(v0_idx) * kElemBytes;
      void* ptr1 = row_ptr + static_cast<int64_t>(v1_idx) * kElemBytes;

      u32x8 v0 = kNegV8;
      u32x8 v1 = kNegV8;
      if (sub0 != 0u && sub0 != kAllOnesV8) {
        v0 = ld_v8_64b(ptr0);
      }
      if (sub1 != 0u && sub1 != kAllOnesV8) {
        v1 = ld_v8_64b(ptr1);
      }
      if (sub0 != kAllOnesV8) {
        if (sub0 != 0u) {
          apply_mask_v8(v0, sub0);
        }
        st_v8_na(ptr0, v0);
      }
      if (sub1 != kAllOnesV8) {
        if (sub1 != 0u) {
          apply_mask_v8(v1, sub1);
        }
        st_v8_na(ptr1, v1);
      }
    }
    pdl_launch_dependents();
    return;
  }

  if constexpr (HAS_TAIL) {
    // Tail warp (at most 1 per row): exact bounds for V not divisible by 1024 or kElemsV8.
    const uint32_t w = (w_base + lane_id < words_per_row)
                           ? ld_bm_u32(bm_row + w_base + lane_id)
                           : 0xFFFFFFFFu;
    if (__all_sync(0xFFFFFFFFu, w == 0xFFFFFFFFu)) {
      pdl_launch_dependents();
      return;
    }
    const uint32_t full_chunks = V_u32 / kElemsV8;
    const uint32_t tail_rem = V_u32 - full_chunks * kElemsV8;
    const uint32_t base_chunk = (w_base * 32u) / kElemsV8;
#pragma unroll
    for (uint32_t pass = 0u; pass < kPasses; ++pass) {
      const uint32_t src = kBf16 ? (pass * 16u + (lane_id >> 1))
                                 : (pass * 8u + (lane_id >> 2));
      const uint32_t wp = __shfl_sync(0xFFFFFFFFu, w, src);
      const uint32_t sub = kBf16 ? ((lane_id & 1u) ? (wp >> 16) : (wp & 0xFFFFu))
                                 : ((wp >> ((lane_id & 3u) * 8u)) & 0xFFu);
      const uint32_t chunk = base_chunk + pass * 32u + lane_id;
      if (chunk < full_chunks) {
        if (sub == kAllOnesV8) {
          continue;
        }
        void* ptr = row_ptr + static_cast<int64_t>(chunk) * 32;
        if (sub == 0u) {
          st_v8_na(ptr, kNegV8);
        } else {
          u32x8 val = ld_v8_64b(ptr);
          apply_mask_v8(val, sub);
          st_v8_na(ptr, val);
        }
      } else if (chunk == full_chunks && tail_rem != 0u) {
        mask_tail_scalar(row_ptr, full_chunks * kElemsV8, tail_rem, sub);
      }
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Tier 1B / Tier 2 / Tier 3: 1-Pass Vectorized (`v8` / `v4`) & Unaligned Kernel
// MODE: 0 = 256-bit v8 (32B-aligned, small-batch low latency),
//       1 = 128-bit v4 (16B-aligned),
//       2 = unaligned / tiny-V write-only scalar (arbitrary element alignment & 64-bit tiles).
// ---------------------------------------------------------------------------

template <int MODE, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) bitmask_1pass_kernel(BitmaskParams p) {
  constexpr uint32_t kElems = (MODE == 0) ? kElemsV8 : kElemsV4;
  constexpr uint32_t kAllOnes = (MODE == 0) ? kAllOnesV8 : kAllOnesV4;

  const uint32_t V_u32 = static_cast<uint32_t>(p.V);
  const uint32_t chunks_per_row = div_ceil_u32(V_u32, kElems);
  const uint32_t full_chunks = V_u32 / kElems;
  const uint32_t tail_rem = V_u32 - full_chunks * kElems;

  pdl_wait();

  auto process_tile = [&](uint32_t v_tile, uint8_t* row_ptr, const uint32_t* bm_row) {
    const uint32_t c = v_tile * BLOCK_THREADS + threadIdx.x;
    if (c >= chunks_per_row) {
      return;
    }

    const uint32_t v_base = c * kElems;
    const uint32_t word = ld_bm_u32(bm_row + (v_base >> 5));
    const uint32_t sub = (word >> (v_base & 31u)) & kAllOnes;
    if (sub == kAllOnes) {
      return;
    }

    if constexpr (MODE == 0) {
      if (c < full_chunks) {
        void* ptr = row_ptr + static_cast<int64_t>(c) * 32;
        if (sub == 0u) {
          st_v8_na(ptr, make_neginf_v8());
        } else {
          u32x8 val = ld_v8_64b(ptr);
          apply_mask_v8(val, sub);
          st_v8_na(ptr, val);
        }
      } else {
        mask_tail_scalar(row_ptr, v_base, tail_rem, sub);
      }
    } else if constexpr (MODE == 1) {
      if (c < full_chunks) {
        void* ptr = row_ptr + static_cast<int64_t>(c) * 16;
        if (sub == 0u) {
          st_v4_na(ptr, make_neginf_v4());
        } else {
          u32x4 val = ld_v4_64b(ptr);
          apply_mask_v4(val, sub);
          st_v4_na(ptr, val);
        }
      } else {
        mask_tail_scalar(row_ptr, v_base, tail_rem, sub);
      }
    } else {
      const uint32_t rem = (c < full_chunks) ? kElems : tail_rem;
      mask_tail_scalar(row_ptr, v_base, rem, sub);
    }
  };

  if constexpr (MODE == 2) {
    for (int64_t tile = static_cast<int64_t>(blockIdx.x);
         tile < p.total_tiles;
         tile += static_cast<int64_t>(gridDim.x)) {
      uint32_t v_tile;
      uint8_t* row_ptr;
      const uint32_t* bm_row;
      if (resolve_tile_row_i64(p, tile, v_tile, row_ptr, bm_row)) {
        process_tile(v_tile, row_ptr, bm_row);
      }
    }
  } else {
    uint32_t v_tile;
    uint8_t* row_ptr;
    const uint32_t* bm_row;
    if (resolve_tile_row_u32(p, blockIdx.x, v_tile, row_ptr, bm_row)) {
      process_tile(v_tile, row_ptr, bm_row);
    }
  }

  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Host Dispatch & TVM-FFI Entry Point (Single Kernel Launch, PDL Enabled)
// ---------------------------------------------------------------------------

template <typename KernelFn>
inline void launch_with_pdl(
    KernelFn kernel,
    uint32_t grid_x,
    uint32_t block_x,
    cudaStream_t stream,
    const BitmaskParams& params) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x, 1u, 1u);
  cfg.blockDim = dim3(block_x, 1u, 1u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
#if LAOYAO_TOKEN_BITMASK_USE_PDL
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl_attr;
  cfg.numAttrs = 1;
#endif
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, params);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "apply_token_bitmask_inplace launch failed: " << cudaGetErrorString(err);
}

inline void configure_tiles(BitmaskParams& p, int64_t total_rows, uint32_t tiles_per_row) {
  p.tiles_per_row = tiles_per_row;
  p.total_tiles = total_rows * static_cast<int64_t>(tiles_per_row);
  p.tiles_div = FastDivmodU32::make(tiles_per_row);
}

void RunApplyTokenBitmaskInplace(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView bitmask,
    tvm::ffi::TensorView row_indices,
    int has_row_indices_i) {
  TVM_FFI_ICHECK_EQ(logits.device().device_type, kDLCUDA);
  const int dev_id = logits.device().device_id;
  TVM_FFI_ICHECK_EQ(bitmask.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(bitmask.device().device_id, dev_id);
  TVM_FFI_ICHECK(is_logits_dtype(logits));
  TVM_FFI_ICHECK(is_dtype(bitmask, kDLInt, 32));

  const int ndim = logits.ndim();
  TVM_FFI_ICHECK(ndim == 2 || ndim == 3);
  TVM_FFI_ICHECK_EQ(logits.stride(ndim - 1), 1);
  TVM_FFI_ICHECK_EQ(bitmask.ndim(), 2);
  TVM_FFI_ICHECK_EQ(bitmask.stride(1), 1);

  const int64_t B64 = logits.size(0);
  const int64_t Q64 = (ndim == 3) ? logits.size(1) : 1;
  const int64_t V64 = logits.size(ndim - 1);
  const int64_t Bm64 = bitmask.size(0);
  const int64_t M64 = bitmask.size(1);

  TVM_FFI_ICHECK_GE(B64, 0);
  TVM_FFI_ICHECK_GE(Q64, 0);
  TVM_FFI_ICHECK_GT(V64, 0);
  TVM_FFI_ICHECK_LE(V64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_LE(B64 * Q64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_GE(Bm64, 0);
  TVM_FFI_ICHECK_LE(Bm64, static_cast<int64_t>(INT_MAX));
  TVM_FFI_ICHECK_GE(bitmask.stride(0), M64);
  TVM_FFI_ICHECK_GE(M64, (V64 + 31) >> 5);

  const bool has_row_indices = (has_row_indices_i != 0);
  if (has_row_indices) {
    TVM_FFI_ICHECK_EQ(row_indices.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(row_indices.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_dtype(row_indices, kDLInt, 32) && row_indices.ndim() == 1 &&
                   row_indices.IsContiguous() && row_indices.size(0) == Bm64);
  } else {
    TVM_FFI_ICHECK_EQ(Bm64, B64);
  }

  if (B64 == 0 || Q64 == 0 || Bm64 == 0) {
    return;
  }

  const int64_t s0_bytes = logits.stride(0) * static_cast<int64_t>(kElemBytes);
  const int64_t s1_bytes = (ndim == 3) ? (logits.stride(1) * static_cast<int64_t>(kElemBytes)) : 0;
  const uintptr_t base_ptr = reinterpret_cast<uintptr_t>(logits.data_ptr());

  BitmaskParams params{};
  params.logits = logits.data_ptr();
  params.bitmask = static_cast<const uint32_t*>(bitmask.data_ptr());
  params.row_indices = has_row_indices ? static_cast<const int32_t*>(row_indices.data_ptr()) : nullptr;
  params.s0_bytes = s0_bytes;
  params.s1_bytes = s1_bytes;
  params.bm_s0 = bitmask.stride(0);
  params.B = static_cast<int32_t>(B64);
  params.Q = static_cast<int32_t>(Q64);
  params.V = static_cast<int32_t>(V64);
  params.q_div = FastDivmodU32::make(static_cast<uint32_t>(Q64));

  const int64_t total_rows = Bm64 * Q64;
  const uint32_t V_u32 = static_cast<uint32_t>(V64);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));

  const bool align_32b = ((base_ptr & 31u) == 0u) &&
                         (B64 <= 1 || (s0_bytes & 31) == 0) &&
                         (Q64 <= 1 || (s1_bytes & 31) == 0);
  if (align_32b && V_u32 >= kElemsV8) {
    const uint32_t words_per_row = div_ceil_u32(V_u32, 32u);
    const uint32_t warp_tiles_per_row = div_ceil_u32(words_per_row, 256u);
    const int64_t warp_total_tiles = total_rows * static_cast<int64_t>(warp_tiles_per_row);
    if (V_u32 >= 32u && warp_total_tiles >= 2ll * kSmCount && warp_total_tiles <= kMaxGridX) {
      configure_tiles(params, total_rows, warp_tiles_per_row);
      const uint32_t grid_x = static_cast<uint32_t>(params.total_tiles);
      if ((V_u32 & 1023u) == 0u) {
        launch_with_pdl(bitmask_warp_v8_ilp_kernel<256, false>, grid_x, 256u, stream, params);
      } else {
        launch_with_pdl(bitmask_warp_v8_ilp_kernel<256, true>, grid_x, 256u, stream, params);
      }
      return;
    }

    const uint32_t chunks_per_row = div_ceil_u32(V_u32, kElemsV8);
    const uint32_t tpr_256 = div_ceil_u32(chunks_per_row, 256u);
    const bool use_64_v8 = (total_rows * static_cast<int64_t>(tpr_256) < kSmCount);
    const uint32_t tpr_v8 = use_64_v8 ? div_ceil_u32(chunks_per_row, 64u) : tpr_256;
    if (total_rows * static_cast<int64_t>(tpr_v8) <= kMaxGridX) {
      configure_tiles(params, total_rows, tpr_v8);
      const uint32_t grid_x = static_cast<uint32_t>(params.total_tiles);
      if (use_64_v8) {
        launch_with_pdl(bitmask_1pass_kernel<0, 64>, grid_x, 64u, stream, params);
      } else {
        launch_with_pdl(bitmask_1pass_kernel<0, 256>, grid_x, 256u, stream, params);
      }
      return;
    }
  }

  const bool align_16b = ((base_ptr & 15u) == 0u) &&
                         (B64 <= 1 || (s0_bytes & 15) == 0) &&
                         (Q64 <= 1 || (s1_bytes & 15) == 0);
  const uint32_t chunks_v4 = div_ceil_u32(V_u32, kElemsV4);
  const uint32_t tpr_256 = div_ceil_u32(chunks_v4, 256u);
  const bool use_64 = (total_rows * static_cast<int64_t>(tpr_256) < kSmCount);
  const uint32_t tpr = use_64 ? div_ceil_u32(chunks_v4, 64u) : tpr_256;
  configure_tiles(params, total_rows, tpr);

  if (align_16b && V_u32 >= kElemsV4 && params.total_tiles <= kMaxGridX) {
    const uint32_t grid_x = static_cast<uint32_t>(params.total_tiles);
    if (use_64) {
      launch_with_pdl(bitmask_1pass_kernel<1, 64>, grid_x, 64u, stream, params);
    } else {
      launch_with_pdl(bitmask_1pass_kernel<1, 256>, grid_x, 256u, stream, params);
    }
    return;
  }

  const uint32_t grid_x = static_cast<uint32_t>(
      params.total_tiles > kMaxGridX ? kMaxGridX : params.total_tiles);
  if (use_64) {
    launch_with_pdl(bitmask_1pass_kernel<2, 64>, grid_x, 64u, stream, params);
  } else {
    launch_with_pdl(bitmask_1pass_kernel<2, 256>, grid_x, 256u, stream, params);
  }
}

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunApplyTokenBitmaskInplace);
