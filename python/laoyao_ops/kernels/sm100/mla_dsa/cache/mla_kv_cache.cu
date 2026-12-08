// Blackwell SM100/SM103 Offline-Compiled CUDA AOT Kernels for MLA KV Cache Operations:
//   - P2-09a (`LAOYAO_MLA_CACHE_OP == 0`): `mla_kv_cache_insert`
//       Single-layer [T, D] and grouped multi-layer [L, T, D] paged KV cache insert.
//       Multi-token-per-CTA (8 tokens/CTA BF16/FP8_E4M3, 4 tokens/CTA FP8_DS_MLA) with
//       SM103 256-bit/128-bit streaming loads/stores, bit-exact integer Po2 tile scaling,
//       FMA-refined exact division, int32 & int64 slot_mapping (slot < 0 skips; slot == 0 sink),
//       row-strided inputs, and explicit byte-level block_stride_bytes / entry_stride_bytes.
//   - P2-09b (`LAOYAO_MLA_CACHE_OP == 1`): `mla_kv_gather_upconvert`
//       O(1) token-direct paged gather & upconversion to contiguous [N_out, kv_dim + rope_dim] BF16
//       with SM103 256-bit/128-bit streaming transfers.
//
// Supported MLA KV Formats (`LAOYAO_MLA_KV_FMT`):
//   - 0: BF16       ((kv_dim + rope_dim) * 2 B/tok)
//   - 1: FP8_E4M3   (kv_dim + rope_dim B/tok, static k_scale clamp(x / k_scale, -448, 448))
//   - 2: FP8_DS_MLA (kv_dim + (kv_dim / 128) * 4 + rope_dim * 2 B/tok, per-128 Po2 FP32 scales + BF16 k_pe)
//
// 100% standalone AOT (zero libtorch, zero cutlass runtime), TVM-FFI env stream, PDL-enabled,
// zero shape whitelists, and CUDA Graph safe.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cmath>
#include <cstdint>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#ifndef LAOYAO_MLA_CACHE_OP
#error "LAOYAO_MLA_CACHE_OP must be defined (0=insert, 1=gather_upconvert)"
#endif

#ifndef LAOYAO_MLA_KV_FMT
#error "LAOYAO_MLA_KV_FMT must be defined (0=bf16, 1=fp8_e4m3, 2=fp8_ds_mla)"
#endif

#ifndef LAOYAO_EXPORT_SYMBOL
#error "LAOYAO_EXPORT_SYMBOL must be defined for AOT TVM-FFI export"
#endif

namespace {

#if LAOYAO_MLA_CACHE_OP == 0
constexpr uint32_t kGridMaxY = 65535u;
#endif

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

#if (LAOYAO_MLA_KV_FMT == 0) || (LAOYAO_MLA_CACHE_OP == 0 && LAOYAO_MLA_KV_FMT == 1) || \
    (LAOYAO_MLA_CACHE_OP == 1 && (LAOYAO_MLA_KV_FMT == 1 || LAOYAO_MLA_KV_FMT == 2))
struct alignas(32) U32x8 {
  uint32_t u[8];
};
#endif

__device__ __forceinline__ uint4 ld_cs_u32x4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

#if (LAOYAO_MLA_CACHE_OP == 1) || (LAOYAO_MLA_KV_FMT == 0) || \
    (LAOYAO_MLA_CACHE_OP == 0 && LAOYAO_MLA_KV_FMT == 1)
__device__ __forceinline__ void st_cs_u32x4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
#endif

#if (LAOYAO_MLA_KV_FMT == 0) || (LAOYAO_MLA_CACHE_OP == 0 && LAOYAO_MLA_KV_FMT == 1)
__device__ __forceinline__ U32x8 ld_cs_u32x8(const void* ptr) {
  U32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
        "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
      : "l"(ptr));
#else
  const uint4 lo = ld_cs_u32x4(ptr);
  const uint4 hi = ld_cs_u32x4(static_cast<const uint8_t*>(ptr) + 16);
  v.u[0] = lo.x; v.u[1] = lo.y; v.u[2] = lo.z; v.u[3] = lo.w;
  v.u[4] = hi.x; v.u[5] = hi.y; v.u[6] = hi.z; v.u[7] = hi.w;
#endif
  return v;
}
#endif

#if (LAOYAO_MLA_KV_FMT == 0) || \
    (LAOYAO_MLA_CACHE_OP == 1 && (LAOYAO_MLA_KV_FMT == 1 || LAOYAO_MLA_KV_FMT == 2))
__device__ __forceinline__ void st_cs_u32x8(void* ptr, U32x8 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  asm volatile(
      "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :: "l"(ptr), "r"(v.u[0]), "r"(v.u[1]), "r"(v.u[2]), "r"(v.u[3]),
         "r"(v.u[4]), "r"(v.u[5]), "r"(v.u[6]), "r"(v.u[7])
      : "memory");
#else
  st_cs_u32x4(ptr, make_uint4(v.u[0], v.u[1], v.u[2], v.u[3]));
  st_cs_u32x4(static_cast<uint8_t*>(ptr) + 16, make_uint4(v.u[4], v.u[5], v.u[6], v.u[7]));
#endif
}
#endif

#if LAOYAO_MLA_CACHE_OP == 0 && (LAOYAO_MLA_KV_FMT == 1 || LAOYAO_MLA_KV_FMT == 2)

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t w) {
  float lo, hi;
  asm("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;" : "=f"(lo), "=f"(hi) : "r"(w));
  return make_float2(lo, hi);
}

__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
#else
  (void)lo;
  (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f32(float v0, float v1, float v2, float v3) {
  const uint32_t lo = static_cast<uint32_t>(pack_e4m3x2_f32(v0, v1));
  const uint32_t hi = static_cast<uint32_t>(pack_e4m3x2_f32(v2, v3));
  return lo | (hi << 16);
}

#endif  // insert + (fp8_e4m3 | fp8_ds_mla)

#if LAOYAO_MLA_CACHE_OP == 0 && LAOYAO_MLA_KV_FMT == 1

__device__ __forceinline__ float fast_exact_div(float x, float scale, float inv_scale) {
  const float q0 = x * inv_scale;
  return fmaf(fmaf(-q0, scale, x), inv_scale, q0);
}

__device__ __forceinline__ uint8_t pack_e4m3_f32(float x) {
  return static_cast<uint8_t>(pack_e4m3x2_f32(x, 0.0f) & 0xFFu);
}

__device__ __forceinline__ uint32_t quant_bf16x4_div(
    uint32_t w0, uint32_t w1, float scale, float inv_scale, bool has_scale) {
  const float2 p0 = unpack_bf16x2(w0);
  const float2 p1 = unpack_bf16x2(w1);
  if (has_scale) {
    return pack_e4m3x4_f32(
        fast_exact_div(p0.x, scale, inv_scale),
        fast_exact_div(p0.y, scale, inv_scale),
        fast_exact_div(p1.x, scale, inv_scale),
        fast_exact_div(p1.y, scale, inv_scale));
  }
  return pack_e4m3x4_f32(p0.x, p0.y, p1.x, p1.y);
}

__device__ __forceinline__ uint2 quant_bf16x8_div_scale(
    uint4 w, float scale, float inv_scale, bool has_scale) {
  return make_uint2(
      quant_bf16x4_div(w.x, w.y, scale, inv_scale, has_scale),
      quant_bf16x4_div(w.z, w.w, scale, inv_scale, has_scale));
}

__device__ __forceinline__ uint4 quant_bf16x16_div_scale(
    U32x8 w, float scale, float inv_scale, bool has_scale) {
  return make_uint4(
      quant_bf16x4_div(w.u[0], w.u[1], scale, inv_scale, has_scale),
      quant_bf16x4_div(w.u[2], w.u[3], scale, inv_scale, has_scale),
      quant_bf16x4_div(w.u[4], w.u[5], scale, inv_scale, has_scale),
      quant_bf16x4_div(w.u[6], w.u[7], scale, inv_scale, has_scale));
}

#endif  // insert + fp8_e4m3

#if LAOYAO_MLA_CACHE_OP == 1 && (LAOYAO_MLA_KV_FMT == 1 || LAOYAO_MLA_KV_FMT == 2)

__device__ __forceinline__ uint32_t dequant_e4m3x2_to_bf16x2(uint16_t fp8x2, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 h2;\n\t"
      ".reg .f16 h0, h1;\n\t"
      ".reg .f32 f0, f1;\n\t"
      "cvt.rn.f16x2.e4m3x2 h2, %1;\n\t"
      "mov.b32 {h0, h1}, h2;\n\t"
      "cvt.f32.f16 f0, h0;\n\t"
      "cvt.f32.f16 f1, h1;\n\t"
      "mul.rn.f32 f0, f0, %2;\n\t"
      "mul.rn.f32 f1, f1, %2;\n\t"
      "cvt.rn.bf16x2.f32 %0, f1, f0;\n\t"
      "}"
      : "=r"(out)
      : "h"(fp8x2), "f"(scale));
  return out;
#else
  (void)fp8x2;
  (void)scale;
  return 0u;
#endif
}

__device__ __forceinline__ uint4 dequant_e4m3x8_to_bf16x8(uint2 fp8x8, float scale) {
  return make_uint4(
      dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x8.x & 0xFFFFu), scale),
      dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x8.x >> 16), scale),
      dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x8.y & 0xFFFFu), scale),
      dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x8.y >> 16), scale));
}

__device__ __forceinline__ U32x8 dequant_e4m3x16_to_bf16x16(uint4 fp8x16, float scale) {
  U32x8 out;
  out.u[0] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.x & 0xFFFFu), scale);
  out.u[1] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.x >> 16), scale);
  out.u[2] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.y & 0xFFFFu), scale);
  out.u[3] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.y >> 16), scale);
  out.u[4] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.z & 0xFFFFu), scale);
  out.u[5] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.z >> 16), scale);
  out.u[6] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.w & 0xFFFFu), scale);
  out.u[7] = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8x16.w >> 16), scale);
  return out;
}

__device__ __forceinline__ __nv_bfloat16 dequant_e4m3_to_bf16(uint8_t fp8, float scale) {
  const uint32_t pair = dequant_e4m3x2_to_bf16x2(static_cast<uint16_t>(fp8), scale);
  return __ushort_as_bfloat16(static_cast<uint16_t>(pair & 0xFFFFu));
}

#endif  // gather + (fp8_e4m3 | fp8_ds_mla)

// ---------------------------------------------------------------------------
// Common DType Checks & PDL Launch Helper
// ---------------------------------------------------------------------------

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1;
}

inline bool is_u8(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLUInt && dt.bits == 8 && dt.lanes == 1;
}

#if LAOYAO_MLA_KV_FMT == 1
inline bool is_fp32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1;
}
#endif

inline bool is_i32(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 32 && dt.lanes == 1;
}

#if LAOYAO_MLA_CACHE_OP == 0
inline bool is_i64(const tvm::ffi::TensorView& t) {
  const DLDataType dt = t.dtype();
  return dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1;
}
#endif

template <typename KernelFn, typename ParamsT>
inline void launch_pdl(
    KernelFn kernel_fn, dim3 grid, dim3 block, const ParamsT& params, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  TVM_FFI_CHECK_CUDA_ERROR(cudaLaunchKernelEx(&cfg, kernel_fn, params));
}

// ===========================================================================
// OP 0: mla_kv_cache_insert (Single-Layer & Grouped Multi-Layer)
// ===========================================================================
#if LAOYAO_MLA_CACHE_OP == 0

struct MlaKvInsertParams {
  const __nv_bfloat16* kv_c;
  const __nv_bfloat16* k_pe;
  uint8_t* kv_cache;
  const void* slot_mapping;
  const float* k_scale;

  int64_t kv_c_layer_stride;
  int64_t kv_c_token_stride;
  int64_t k_pe_layer_stride;
  int64_t k_pe_token_stride;
  int64_t cache_layer_stride_bytes;
  int64_t cache_block_stride_bytes;
  int64_t cache_entry_stride_bytes;
  int64_t slot_layer_stride;
  int64_t scale_layer_stride;

  uint32_t T;
  uint32_t kv_dim;
  uint32_t rope_dim;
  int64_t block_size;
};

#if LAOYAO_MLA_KV_FMT == 0
// Format 0: BF16 ((kv_dim + rope_dim) * 2 B/tok)
// 8 warps/CTA = 8 tokens/CTA (1 warp per token, 256-bit/128-bit streaming transfers).
template <typename SlotT>
__global__ __launch_bounds__(256) void mla_kv_insert_bf16_kernel(MlaKvInsertParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t token_u32 = blockIdx.x * kWarpsPerCta + warp_id;
  const int64_t layer_idx = static_cast<int64_t>(blockIdx.y);

  pdl_wait();

  if (token_u32 >= p.T) {
    pdl_launch_dependents();
    return;
  }

  const int64_t token_idx = static_cast<int64_t>(token_u32);
  const SlotT* slots = static_cast<const SlotT*>(p.slot_mapping);
  const int64_t slot_idx = static_cast<int64_t>(slots[layer_idx * p.slot_layer_stride + token_idx]);
  if (slot_idx < 0) {
    pdl_launch_dependents();
    return;
  }

  const int64_t block_idx = slot_idx / p.block_size;
  const int64_t block_offset = slot_idx - block_idx * p.block_size;

  const __nv_bfloat16* src_kv =
      p.kv_c + layer_idx * p.kv_c_layer_stride + token_idx * p.kv_c_token_stride;
  const __nv_bfloat16* src_pe =
      p.k_pe + layer_idx * p.k_pe_layer_stride + token_idx * p.k_pe_token_stride;
  uint8_t* dst_row = p.kv_cache +
      layer_idx * p.cache_layer_stride_bytes +
      block_idx * p.cache_block_stride_bytes +
      block_offset * p.cache_entry_stride_bytes;

  const bool fast_vec32 =
      ((p.kv_dim & 15u) == 0u) && ((p.rope_dim & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_kv) & 31u) == 0u) &&
      (p.rope_dim == 0u || ((reinterpret_cast<uintptr_t>(src_pe) & 31u) == 0u)) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 31u) == 0u);
  const bool fast_vec16 =
      ((p.kv_dim & 7u) == 0u) && ((p.rope_dim & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_kv) & 15u) == 0u) &&
      (p.rope_dim == 0u || ((reinterpret_cast<uintptr_t>(src_pe) & 15u) == 0u)) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  if (fast_vec32) {
    const uint32_t kv_vecs = p.kv_dim >> 4;
    const uint32_t total_vecs = kv_vecs + (p.rope_dim >> 4);
    const U32x8* src_kv_u8 = reinterpret_cast<const U32x8*>(src_kv);
    const U32x8* src_pe_u8 = reinterpret_cast<const U32x8*>(src_pe);
    U32x8* dst_u8 = reinterpret_cast<U32x8*>(dst_row);
    for (uint32_t v = lane; v < total_vecs; v += 32u) {
      const U32x8 data =
          (v < kv_vecs) ? ld_cs_u32x8(src_kv_u8 + v) : ld_cs_u32x8(src_pe_u8 + (v - kv_vecs));
      st_cs_u32x8(dst_u8 + v, data);
    }
  } else if (fast_vec16) {
    const uint32_t kv_vecs = p.kv_dim >> 3;
    const uint32_t total_vecs = kv_vecs + (p.rope_dim >> 3);
    const uint4* src_kv_u4 = reinterpret_cast<const uint4*>(src_kv);
    const uint4* src_pe_u4 = reinterpret_cast<const uint4*>(src_pe);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
    for (uint32_t v = lane; v < total_vecs; v += 32u) {
      const uint4 data =
          (v < kv_vecs) ? ld_cs_u32x4(src_kv_u4 + v) : ld_cs_u32x4(src_pe_u4 + (v - kv_vecs));
      st_cs_u32x4(dst_u4 + v, data);
    }
  } else if ((reinterpret_cast<uintptr_t>(dst_row) & 1u) == 0u) {
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst_row);
    const uint16_t* src_kv_u16 = reinterpret_cast<const uint16_t*>(src_kv);
    const uint16_t* src_pe_u16 = reinterpret_cast<const uint16_t*>(src_pe);
    const uint32_t total = p.kv_dim + p.rope_dim;
    for (uint32_t i = lane; i < total; i += 32u) {
      dst_u16[i] = (i < p.kv_dim) ? __ldg(src_kv_u16 + i) : __ldg(src_pe_u16 + (i - p.kv_dim));
    }
  } else {
    const uint8_t* src_kv_u8 = reinterpret_cast<const uint8_t*>(src_kv);
    const uint8_t* src_pe_u8 = reinterpret_cast<const uint8_t*>(src_pe);
    const uint32_t kv_bytes = p.kv_dim * 2u;
    const uint32_t total_bytes = (p.kv_dim + p.rope_dim) * 2u;
    for (uint32_t b = lane; b < total_bytes; b += 32u) {
      dst_row[b] = (b < kv_bytes) ? __ldg(src_kv_u8 + b) : __ldg(src_pe_u8 + (b - kv_bytes));
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 0

#if LAOYAO_MLA_KV_FMT == 1
// Format 1: FP8_E4M3 (kv_dim + rope_dim B/tok, static k_scale)
// 8 warps/CTA = 8 tokens/CTA (1 warp per token, 256-bit load -> 128-bit store, FMA-refined div).
template <typename SlotT>
__global__ __launch_bounds__(256) void mla_kv_insert_fp8_e4m3_kernel(MlaKvInsertParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t token_u32 = blockIdx.x * kWarpsPerCta + warp_id;
  const int64_t layer_idx = static_cast<int64_t>(blockIdx.y);

  pdl_wait();

  if (token_u32 >= p.T) {
    pdl_launch_dependents();
    return;
  }

  const int64_t token_idx = static_cast<int64_t>(token_u32);
  const SlotT* slots = static_cast<const SlotT*>(p.slot_mapping);
  const int64_t slot_idx = static_cast<int64_t>(slots[layer_idx * p.slot_layer_stride + token_idx]);
  if (slot_idx < 0) {
    pdl_launch_dependents();
    return;
  }

  const int64_t block_idx = slot_idx / p.block_size;
  const int64_t block_offset = slot_idx - block_idx * p.block_size;

  const __nv_bfloat16* src_kv =
      p.kv_c + layer_idx * p.kv_c_layer_stride + token_idx * p.kv_c_token_stride;
  const __nv_bfloat16* src_pe =
      p.k_pe + layer_idx * p.k_pe_layer_stride + token_idx * p.k_pe_token_stride;
  uint8_t* dst_row = p.kv_cache +
      layer_idx * p.cache_layer_stride_bytes +
      block_idx * p.cache_block_stride_bytes +
      block_offset * p.cache_entry_stride_bytes;

  const bool has_scale = (p.k_scale != nullptr);
  const float scale = has_scale ? __ldg(p.k_scale + layer_idx * p.scale_layer_stride) : 1.0f;
  const float inv_scale = has_scale ? __fdiv_rn(1.0f, scale) : 1.0f;

  const bool fast_vec16 =
      ((p.kv_dim & 15u) == 0u) && ((p.rope_dim & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_kv) & 31u) == 0u) &&
      (p.rope_dim == 0u || ((reinterpret_cast<uintptr_t>(src_pe) & 31u) == 0u)) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
  const bool fast_vec8 =
      ((p.kv_dim & 7u) == 0u) && ((p.rope_dim & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_kv) & 15u) == 0u) &&
      (p.rope_dim == 0u || ((reinterpret_cast<uintptr_t>(src_pe) & 15u) == 0u)) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u);

  if (fast_vec16) {
    const uint32_t kv_vecs = p.kv_dim >> 4;
    const uint32_t total_vecs = kv_vecs + (p.rope_dim >> 4);
    const U32x8* src_kv_u8 = reinterpret_cast<const U32x8*>(src_kv);
    const U32x8* src_pe_u8 = reinterpret_cast<const U32x8*>(src_pe);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
    for (uint32_t v = lane; v < total_vecs; v += 32u) {
      const U32x8 raw =
          (v < kv_vecs) ? ld_cs_u32x8(src_kv_u8 + v) : ld_cs_u32x8(src_pe_u8 + (v - kv_vecs));
      st_cs_u32x4(dst_u4 + v, quant_bf16x16_div_scale(raw, scale, inv_scale, has_scale));
    }
  } else if (fast_vec8) {
    const uint32_t kv_vecs = p.kv_dim >> 3;
    const uint32_t total_vecs = kv_vecs + (p.rope_dim >> 3);
    const uint4* src_kv_u4 = reinterpret_cast<const uint4*>(src_kv);
    const uint4* src_pe_u4 = reinterpret_cast<const uint4*>(src_pe);
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_row);
    for (uint32_t v = lane; v < total_vecs; v += 32u) {
      const uint4 raw =
          (v < kv_vecs) ? ld_cs_u32x4(src_kv_u4 + v) : ld_cs_u32x4(src_pe_u4 + (v - kv_vecs));
      dst_u2[v] = quant_bf16x8_div_scale(raw, scale, inv_scale, has_scale);
    }
  } else {
    const uint32_t total = p.kv_dim + p.rope_dim;
    for (uint32_t i = lane; i < total; i += 32u) {
      const __nv_bfloat16 bf =
          (i < p.kv_dim) ? __ldg(src_kv + i) : __ldg(src_pe + (i - p.kv_dim));
      const float x = __bfloat162float(bf);
      const float q = has_scale ? fast_exact_div(x, scale, inv_scale) : x;
      dst_row[i] = pack_e4m3_f32(q);
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 1

#if LAOYAO_MLA_KV_FMT == 2
// Format 2: FP8_DS_MLA (kv_dim + (kv_dim / 128) * 4 + rope_dim * 2 B/tok)
// 4 tokens/CTA (256 threads = 4 groups of 64 threads = 4 half-warps per token).
// Zero SFU log2/exp2/div: exact IEEE-754 integer bit manipulation for Po2 ceil scale & reciprocal.
template <typename SlotT>
__global__ __launch_bounds__(256) void mla_kv_insert_fp8_ds_mla_kernel(MlaKvInsertParams p) {
  constexpr uint32_t kTokensPerCta = 4u;
  const uint32_t tok_in_cta = threadIdx.x >> 6;  // 0..3
  const uint32_t local_tid = threadIdx.x & 63u;  // 0..63
  const uint32_t token_u32 = blockIdx.x * kTokensPerCta + tok_in_cta;
  const int64_t layer_idx = static_cast<int64_t>(blockIdx.y);

  pdl_wait();

  if (token_u32 >= p.T) {
    pdl_launch_dependents();
    return;
  }

  const int64_t token_idx = static_cast<int64_t>(token_u32);
  const SlotT* slots = static_cast<const SlotT*>(p.slot_mapping);
  const int64_t slot_idx = static_cast<int64_t>(slots[layer_idx * p.slot_layer_stride + token_idx]);
  if (slot_idx < 0) {
    pdl_launch_dependents();
    return;
  }

  const int64_t block_idx = slot_idx / p.block_size;
  const int64_t block_offset = slot_idx - block_idx * p.block_size;

  uint8_t* dst_row = p.kv_cache +
      layer_idx * p.cache_layer_stride_bytes +
      block_idx * p.cache_block_stride_bytes +
      block_offset * p.cache_entry_stride_bytes;
  const uint32_t num_tiles = p.kv_dim >> 7;  // kv_dim / 128

  const __nv_bfloat16* src_kv =
      p.kv_c + layer_idx * p.kv_c_layer_stride + token_idx * p.kv_c_token_stride;
  const uint32_t hw = local_tid >> 4;          // 0..3
  const uint32_t h_lane = local_tid & 15u;     // 0..15
  const uint32_t hw_mask = (local_tid & 16u) ? 0xFFFF0000u : 0x0000FFFFu;

  const bool src_aligned16 = ((reinterpret_cast<uintptr_t>(src_kv) & 15u) == 0u);
  const bool dst_aligned8 = ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u);
  const bool dst_aligned4 = ((reinterpret_cast<uintptr_t>(dst_row) & 3u) == 0u);

  for (uint32_t tile = hw; tile < num_tiles; tile += 4u) {
    const uint32_t elem_off = tile * 128u + h_lane * 8u;
    float2 p0, p1, p2, p3;
    if (src_aligned16) {
      const uint4 raw = ld_cs_u32x4(src_kv + elem_off);
      p0 = unpack_bf16x2(raw.x);
      p1 = unpack_bf16x2(raw.y);
      p2 = unpack_bf16x2(raw.z);
      p3 = unpack_bf16x2(raw.w);
    } else {
      p0 = make_float2(__bfloat162float(__ldg(src_kv + elem_off + 0u)),
                       __bfloat162float(__ldg(src_kv + elem_off + 1u)));
      p1 = make_float2(__bfloat162float(__ldg(src_kv + elem_off + 2u)),
                       __bfloat162float(__ldg(src_kv + elem_off + 3u)));
      p2 = make_float2(__bfloat162float(__ldg(src_kv + elem_off + 4u)),
                       __bfloat162float(__ldg(src_kv + elem_off + 5u)));
      p3 = make_float2(__bfloat162float(__ldg(src_kv + elem_off + 6u)),
                       __bfloat162float(__ldg(src_kv + elem_off + 7u)));
    }

    float max_abs = fmaxf(
        fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))),
        fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_xor_sync(hw_mask, max_abs, off, 16));
    }

    // Exact IEEE-754 power-of-2 ceil and exact reciprocal (zero SFU instructions).
    const float raw_scale = fmaxf(__fdiv_rn(max_abs, 448.0f), 1.0e-4f);
    const uint32_t po2_bits = (__float_as_uint(raw_scale) + 0x007FFFFFu) & 0xFF800000u;
    const float tile_scale = __uint_as_float(po2_bits);
    const float inv_scale = __uint_as_float(0x7F000000u - po2_bits);

    if (h_lane == 0u) {
      uint8_t* scale_dst = dst_row + p.kv_dim + tile * 4u;
      if (dst_aligned4) {
        *reinterpret_cast<float*>(scale_dst) = tile_scale;
      } else {
        scale_dst[0] = static_cast<uint8_t>(po2_bits & 0xFFu);
        scale_dst[1] = static_cast<uint8_t>((po2_bits >> 8) & 0xFFu);
        scale_dst[2] = static_cast<uint8_t>((po2_bits >> 16) & 0xFFu);
        scale_dst[3] = static_cast<uint8_t>((po2_bits >> 24) & 0xFFu);
      }
    }

    const uint2 packed = make_uint2(
        pack_e4m3x4_f32(p0.x * inv_scale, p0.y * inv_scale, p1.x * inv_scale, p1.y * inv_scale),
        pack_e4m3x4_f32(p2.x * inv_scale, p2.y * inv_scale, p3.x * inv_scale, p3.y * inv_scale));

    uint8_t* q_dst = dst_row + elem_off;
    if (dst_aligned8) {
      *reinterpret_cast<uint2*>(q_dst) = packed;
    } else if (dst_aligned4) {
      uint32_t* q_dst32 = reinterpret_cast<uint32_t*>(q_dst);
      q_dst32[0] = packed.x;
      q_dst32[1] = packed.y;
    } else {
      q_dst[0] = static_cast<uint8_t>(packed.x & 0xFFu);
      q_dst[1] = static_cast<uint8_t>((packed.x >> 8) & 0xFFu);
      q_dst[2] = static_cast<uint8_t>((packed.x >> 16) & 0xFFu);
      q_dst[3] = static_cast<uint8_t>((packed.x >> 24) & 0xFFu);
      q_dst[4] = static_cast<uint8_t>(packed.y & 0xFFu);
      q_dst[5] = static_cast<uint8_t>((packed.y >> 8) & 0xFFu);
      q_dst[6] = static_cast<uint8_t>((packed.y >> 16) & 0xFFu);
      q_dst[7] = static_cast<uint8_t>((packed.y >> 24) & 0xFFu);
    }
  }

  // Copy BF16 k_pe tail using first warp of the 2-warp token group (32 lanes x 4B = 128B coalesced)
  if (p.rope_dim > 0u && local_tid < 32u) {
    const __nv_bfloat16* src_pe =
        p.k_pe + layer_idx * p.k_pe_layer_stride + token_idx * p.k_pe_token_stride;
    uint8_t* dst_pe = dst_row + p.kv_dim + num_tiles * 4u;

    const bool vec32_ok =
        ((p.rope_dim & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src_pe) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_pe) & 3u) == 0u);
    if (vec32_ok) {
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_pe);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_pe);
      const uint32_t num_pairs = p.rope_dim >> 1;
      for (uint32_t i = local_tid; i < num_pairs; i += 32u) {
        dst_u32[i] = __ldg(src_u32 + i);
      }
    } else if ((reinterpret_cast<uintptr_t>(dst_pe) & 1u) == 0u) {
      const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(src_pe);
      uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst_pe);
      for (uint32_t i = local_tid; i < p.rope_dim; i += 32u) {
        dst_u16[i] = __ldg(src_u16 + i);
      }
    } else {
      const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(src_pe);
      const uint32_t rope_bytes = p.rope_dim * 2u;
      for (uint32_t b = local_tid; b < rope_bytes; b += 32u) {
        dst_pe[b] = __ldg(src_u8 + b);
      }
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 2

void RunMlaKvCacheInsert(
    tvm::ffi::TensorView kv_c,
    tvm::ffi::TensorView k_pe,
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView slot_mapping,
    tvm::ffi::TensorView k_scale,
    int32_t has_scale) {
  TVM_FFI_ICHECK_EQ(kv_c.device().device_type, kDLCUDA);
  const int dev_id = kv_c.device().device_id;
  TVM_FFI_ICHECK_EQ(k_pe.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(k_pe.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(kv_cache.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(kv_cache.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(slot_mapping.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(slot_mapping.device().device_id, dev_id);

  TVM_FFI_ICHECK(is_bf16(kv_c) && is_bf16(k_pe));
  TVM_FFI_ICHECK(is_i32(slot_mapping) || is_i64(slot_mapping));

#if LAOYAO_MLA_KV_FMT == 0
  TVM_FFI_ICHECK(is_bf16(kv_cache) || is_u8(kv_cache));
#else
  TVM_FFI_ICHECK(is_u8(kv_cache));
#endif

  const int64_t cache_elem_bytes = static_cast<int64_t>(kv_cache.dtype().bits / 8);

  int64_t L64 = 1;
  int64_t T64 = 0;
  int64_t kv_dim64 = 0;
  int64_t rope_dim64 = 0;
  int64_t num_blocks64 = 0;
  int64_t block_size64 = 0;
  int64_t row_elems64 = 0;

  MlaKvInsertParams p{};
  if (kv_c.ndim() == 2) {
    T64 = kv_c.size(0);
    kv_dim64 = kv_c.size(1);
    TVM_FFI_ICHECK_EQ(kv_c.stride(1), 1);
    TVM_FFI_ICHECK_EQ(k_pe.ndim(), 2);
    TVM_FFI_ICHECK_EQ(k_pe.size(0), T64);
    rope_dim64 = k_pe.size(1);
    TVM_FFI_ICHECK(rope_dim64 == 0 || k_pe.stride(1) == 1);

    TVM_FFI_ICHECK_EQ(kv_cache.ndim(), 3);
    num_blocks64 = kv_cache.size(0);
    block_size64 = kv_cache.size(1);
    row_elems64 = kv_cache.size(2);
    TVM_FFI_ICHECK_EQ(kv_cache.stride(2), 1);

    TVM_FFI_ICHECK_EQ(slot_mapping.ndim(), 1);
    TVM_FFI_ICHECK_EQ(slot_mapping.size(0), T64);
    TVM_FFI_ICHECK(T64 <= 1 || slot_mapping.stride(0) == 1);

    p.kv_c_layer_stride = 0;
    p.kv_c_token_stride = kv_c.stride(0);
    p.k_pe_layer_stride = 0;
    p.k_pe_token_stride = k_pe.stride(0);
    p.cache_layer_stride_bytes = 0;
    p.cache_block_stride_bytes = kv_cache.stride(0) * cache_elem_bytes;
    p.cache_entry_stride_bytes = kv_cache.stride(1) * cache_elem_bytes;
    p.slot_layer_stride = 0;
  } else {
    TVM_FFI_ICHECK_EQ(kv_c.ndim(), 3);
    L64 = kv_c.size(0);
    T64 = kv_c.size(1);
    kv_dim64 = kv_c.size(2);
    TVM_FFI_ICHECK_EQ(kv_c.stride(2), 1);

    TVM_FFI_ICHECK_EQ(k_pe.ndim(), 3);
    TVM_FFI_ICHECK_EQ(k_pe.size(0), L64);
    TVM_FFI_ICHECK_EQ(k_pe.size(1), T64);
    rope_dim64 = k_pe.size(2);
    TVM_FFI_ICHECK(rope_dim64 == 0 || k_pe.stride(2) == 1);

    TVM_FFI_ICHECK_EQ(kv_cache.ndim(), 4);
    TVM_FFI_ICHECK_EQ(kv_cache.size(0), L64);
    num_blocks64 = kv_cache.size(1);
    block_size64 = kv_cache.size(2);
    row_elems64 = kv_cache.size(3);
    TVM_FFI_ICHECK_EQ(kv_cache.stride(3), 1);

    if (slot_mapping.ndim() == 1) {
      TVM_FFI_ICHECK_EQ(slot_mapping.size(0), T64);
      TVM_FFI_ICHECK(T64 <= 1 || slot_mapping.stride(0) == 1);
      p.slot_layer_stride = 0;
    } else {
      TVM_FFI_ICHECK_EQ(slot_mapping.ndim(), 2);
      TVM_FFI_ICHECK_EQ(slot_mapping.size(0), L64);
      TVM_FFI_ICHECK_EQ(slot_mapping.size(1), T64);
      TVM_FFI_ICHECK(T64 <= 1 || slot_mapping.stride(1) == 1);
      p.slot_layer_stride = slot_mapping.stride(0);
    }

    p.kv_c_layer_stride = kv_c.stride(0);
    p.kv_c_token_stride = kv_c.stride(1);
    p.k_pe_layer_stride = k_pe.stride(0);
    p.k_pe_token_stride = k_pe.stride(1);
    p.cache_layer_stride_bytes = kv_cache.stride(0) * cache_elem_bytes;
    p.cache_block_stride_bytes = kv_cache.stride(1) * cache_elem_bytes;
    p.cache_entry_stride_bytes = kv_cache.stride(2) * cache_elem_bytes;
  }

  TVM_FFI_ICHECK_GE(L64, 0);
  TVM_FFI_ICHECK_LE(L64, static_cast<int64_t>(kGridMaxY));
  TVM_FFI_ICHECK_GE(T64, 0);
  TVM_FFI_ICHECK_LE(T64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GT(kv_dim64, 0);
  TVM_FFI_ICHECK_GE(rope_dim64, 0);
  TVM_FFI_ICHECK_GE(num_blocks64, 1);
  TVM_FFI_ICHECK_GE(block_size64, 1);
  TVM_FFI_ICHECK_GE(p.cache_layer_stride_bytes, 0);
  TVM_FFI_ICHECK_GE(p.cache_block_stride_bytes, 0);
  TVM_FFI_ICHECK_GE(p.cache_entry_stride_bytes, 0);

  const int64_t row_bytes = row_elems64 * cache_elem_bytes;
#if LAOYAO_MLA_KV_FMT == 0
  const int64_t required_bytes = (kv_dim64 + rope_dim64) * 2;
  (void)k_scale;
  (void)has_scale;
#elif LAOYAO_MLA_KV_FMT == 1
  const int64_t required_bytes = kv_dim64 + rope_dim64;
  if (has_scale != 0) {
    TVM_FFI_ICHECK_EQ(k_scale.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(k_scale.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_fp32(k_scale) && k_scale.IsContiguous());
    if (k_scale.ndim() == 0 || (k_scale.ndim() == 1 && k_scale.size(0) == 1)) {
      p.scale_layer_stride = 0;
    } else {
      TVM_FFI_ICHECK(kv_c.ndim() == 3 && k_scale.ndim() == 1 && k_scale.size(0) == L64);
      p.scale_layer_stride = 1;
    }
    p.k_scale = static_cast<const float*>(k_scale.data_ptr());
  }
#elif LAOYAO_MLA_KV_FMT == 2
  TVM_FFI_ICHECK_EQ(kv_dim64 % 128, 0);
  const int64_t required_bytes = kv_dim64 + (kv_dim64 / 128) * 4 + rope_dim64 * 2;
  (void)k_scale;
  (void)has_scale;
#endif
  TVM_FFI_ICHECK_GE(row_bytes, required_bytes);

  if (T64 == 0 || L64 == 0) {
    return;
  }

  p.kv_c = static_cast<const __nv_bfloat16*>(kv_c.data_ptr());
  p.k_pe = static_cast<const __nv_bfloat16*>(k_pe.data_ptr());
  p.kv_cache = static_cast<uint8_t*>(kv_cache.data_ptr());
  p.slot_mapping = slot_mapping.data_ptr();
  p.T = static_cast<uint32_t>(T64);
  p.kv_dim = static_cast<uint32_t>(kv_dim64);
  p.rope_dim = static_cast<uint32_t>(rope_dim64);
  p.block_size = block_size64;

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const bool slot_is_i32 = is_i32(slot_mapping);

#if LAOYAO_MLA_KV_FMT == 0
  const dim3 grid((p.T + 7u) / 8u, static_cast<uint32_t>(L64), 1u);
  if (slot_is_i32) {
    launch_pdl(mla_kv_insert_bf16_kernel<int32_t>, grid, dim3(256u), p, stream);
  } else {
    launch_pdl(mla_kv_insert_bf16_kernel<int64_t>, grid, dim3(256u), p, stream);
  }
#elif LAOYAO_MLA_KV_FMT == 1
  const dim3 grid((p.T + 7u) / 8u, static_cast<uint32_t>(L64), 1u);
  if (slot_is_i32) {
    launch_pdl(mla_kv_insert_fp8_e4m3_kernel<int32_t>, grid, dim3(256u), p, stream);
  } else {
    launch_pdl(mla_kv_insert_fp8_e4m3_kernel<int64_t>, grid, dim3(256u), p, stream);
  }
#elif LAOYAO_MLA_KV_FMT == 2
  const dim3 grid((p.T + 3u) / 4u, static_cast<uint32_t>(L64), 1u);
  if (slot_is_i32) {
    launch_pdl(mla_kv_insert_fp8_ds_mla_kernel<int32_t>, grid, dim3(256u), p, stream);
  } else {
    launch_pdl(mla_kv_insert_fp8_ds_mla_kernel<int64_t>, grid, dim3(256u), p, stream);
  }
#endif
}

// ===========================================================================
// OP 1: mla_kv_gather_upconvert (Paged Gather + Upconvert to Contiguous BF16)
// ===========================================================================
#elif LAOYAO_MLA_CACHE_OP == 1

struct MlaKvGatherParams {
  const uint8_t* kv_cache;
  const int32_t* block_table;
  const int32_t* cu_seq_lens;
  const int32_t* token_to_seq;
  const float* k_scale;
  __nv_bfloat16* out;

  int64_t cache_block_stride_bytes;
  int64_t cache_entry_stride_bytes;
  int64_t bt_stride;
  int64_t out_row_stride;

  uint32_t n_out;
  int32_t num_reqs;
  int32_t max_blocks_per_req;
  int32_t block_size;
  uint32_t kv_dim;
  uint32_t rope_dim;
};

__device__ __forceinline__ bool resolve_gather_src(
    const MlaKvGatherParams& p, uint32_t token_idx, const uint8_t*& src_row) {
  if (token_idx >= p.n_out) return false;
  const int32_t total_active = __ldg(p.cu_seq_lens + p.num_reqs);
  const int32_t t_i32 = static_cast<int32_t>(token_idx);
  if (t_i32 >= total_active) return false;
  const int32_t req_id = __ldg(p.token_to_seq + token_idx);
  if (req_id < 0 || req_id >= p.num_reqs) return false;
  const int32_t seq_start = __ldg(p.cu_seq_lens + req_id);
  const int32_t seq_end = __ldg(p.cu_seq_lens + req_id + 1);
  if (t_i32 < seq_start || t_i32 >= seq_end) return false;

  const int32_t pos = t_i32 - seq_start;
  const int32_t logical_block = pos / p.block_size;
  if (logical_block >= p.max_blocks_per_req) return false;
  const int32_t block_offset = pos - logical_block * p.block_size;
  const int32_t physical_block =
      __ldg(p.block_table + static_cast<int64_t>(req_id) * p.bt_stride + logical_block);
  if (physical_block < 0) return false;

  src_row = p.kv_cache +
      static_cast<int64_t>(physical_block) * p.cache_block_stride_bytes +
      static_cast<int64_t>(block_offset) * p.cache_entry_stride_bytes;
  return true;
}

#if LAOYAO_MLA_KV_FMT == 0
// Format 0: BF16 256-bit / 128-bit streaming paged copy
__global__ __launch_bounds__(256) void mla_kv_gather_bf16_kernel(MlaKvGatherParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t token_idx = blockIdx.x * kWarpsPerCta + warp_id;

  pdl_wait();

  const uint8_t* src_row = nullptr;
  if (!resolve_gather_src(p, token_idx, src_row)) {
    pdl_launch_dependents();
    return;
  }

  __nv_bfloat16* dst_row = p.out + static_cast<int64_t>(token_idx) * p.out_row_stride;
  const uint32_t total_elems = p.kv_dim + p.rope_dim;
  const bool fast_vec32 =
      ((total_elems & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_row) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 31u) == 0u);
  const bool fast_vec16 =
      ((total_elems & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  if (fast_vec32) {
    const uint32_t num_vecs = total_elems >> 4;
    const U32x8* src_u8 = reinterpret_cast<const U32x8*>(src_row);
    U32x8* dst_u8 = reinterpret_cast<U32x8*>(dst_row);
    for (uint32_t v = lane; v < num_vecs; v += 32u) {
      st_cs_u32x8(dst_u8 + v, ld_cs_u32x8(src_u8 + v));
    }
  } else if (fast_vec16) {
    const uint32_t num_vecs = total_elems >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
    for (uint32_t v = lane; v < num_vecs; v += 32u) {
      st_cs_u32x4(dst_u4 + v, ld_cs_u32x4(src_u4 + v));
    }
  } else if ((reinterpret_cast<uintptr_t>(src_row) & 1u) == 0u) {
    const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(src_row);
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst_row);
    for (uint32_t i = lane; i < total_elems; i += 32u) {
      dst_u16[i] = __ldg(src_u16 + i);
    }
  } else {
    uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(dst_row);
    const uint32_t total_bytes = total_elems * 2u;
    for (uint32_t b = lane; b < total_bytes; b += 32u) {
      dst_u8[b] = __ldg(src_row + b);
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 0

#if LAOYAO_MLA_KV_FMT == 1
// Format 1: FP8_E4M3 paged dequant to BF16 (128b load -> 256b store when 32B aligned)
__global__ __launch_bounds__(256) void mla_kv_gather_fp8_e4m3_kernel(MlaKvGatherParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t token_idx = blockIdx.x * kWarpsPerCta + warp_id;

  pdl_wait();

  const uint8_t* src_row = nullptr;
  if (!resolve_gather_src(p, token_idx, src_row)) {
    pdl_launch_dependents();
    return;
  }

  const float scale = (p.k_scale != nullptr) ? __ldg(p.k_scale) : 1.0f;
  __nv_bfloat16* dst_row = p.out + static_cast<int64_t>(token_idx) * p.out_row_stride;
  const uint32_t total_elems = p.kv_dim + p.rope_dim;
  const bool fast_vec16 =
      ((total_elems & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 31u) == 0u);
  const bool fast_vec8 =
      ((total_elems & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(src_row) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  if (fast_vec16) {
    const uint32_t num_chunks = total_elems >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    U32x8* dst_u8 = reinterpret_cast<U32x8*>(dst_row);
    for (uint32_t c = lane; c < num_chunks; c += 32u) {
      const uint4 fp8_16 = ld_cs_u32x4(src_u4 + c);
      st_cs_u32x8(dst_u8 + c, dequant_e4m3x16_to_bf16x16(fp8_16, scale));
    }
  } else if (fast_vec8) {
    const uint32_t num_chunks = total_elems >> 3;
    const uint2* src_u2 = reinterpret_cast<const uint2*>(src_row);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
    for (uint32_t c = lane; c < num_chunks; c += 32u) {
      const uint2 fp8_8 = __ldg(src_u2 + c);
      st_cs_u32x4(dst_u4 + c, dequant_e4m3x8_to_bf16x8(fp8_8, scale));
    }
  } else {
    for (uint32_t i = lane; i < total_elems; i += 32u) {
      dst_row[i] = dequant_e4m3_to_bf16(__ldg(src_row + i), scale);
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 1

#if LAOYAO_MLA_KV_FMT == 2
// Format 2: FP8_DS_MLA paged dequant of per-128 tiles + BF16 k_pe tail copy
__global__ __launch_bounds__(256) void mla_kv_gather_fp8_ds_mla_kernel(MlaKvGatherParams p) {
  constexpr uint32_t kWarpsPerCta = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t token_idx = blockIdx.x * kWarpsPerCta + warp_id;

  pdl_wait();

  const uint8_t* src_row = nullptr;
  if (!resolve_gather_src(p, token_idx, src_row)) {
    pdl_launch_dependents();
    return;
  }

  __nv_bfloat16* dst_row = p.out + static_cast<int64_t>(token_idx) * p.out_row_stride;
  const uint32_t num_tiles = p.kv_dim >> 7;
  const uint8_t* scale_bytes = src_row + p.kv_dim;
  const uint8_t* rope_src = scale_bytes + num_tiles * 4u;

  const bool fast_nope16 =
      ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 31u) == 0u);
  const bool fast_nope8 =
      ((reinterpret_cast<uintptr_t>(src_row) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  if (fast_nope16) {
    const uint4* fp8_src = reinterpret_cast<const uint4*>(src_row);
    const float* scales = reinterpret_cast<const float*>(scale_bytes);
    U32x8* nope_dst = reinterpret_cast<U32x8*>(dst_row);
    const uint32_t num_chunks = p.kv_dim >> 4;  // 32 chunks for kv_dim=512 (1 per lane!)
    for (uint32_t c = lane; c < num_chunks; c += 32u) {
      const uint4 fp8_16 = ld_cs_u32x4(fp8_src + c);
      const float scale = __ldg(scales + (c >> 3));
      st_cs_u32x8(nope_dst + c, dequant_e4m3x16_to_bf16x16(fp8_16, scale));
    }
  } else if (fast_nope8) {
    const uint2* fp8_src = reinterpret_cast<const uint2*>(src_row);
    const float* scales = reinterpret_cast<const float*>(scale_bytes);
    uint4* nope_dst = reinterpret_cast<uint4*>(dst_row);
    const uint32_t num_chunks = p.kv_dim >> 3;
    for (uint32_t c = lane; c < num_chunks; c += 32u) {
      const uint2 fp8_8 = __ldg(fp8_src + c);
      const float scale = __ldg(scales + (c >> 4));
      st_cs_u32x4(nope_dst + c, dequant_e4m3x8_to_bf16x8(fp8_8, scale));
    }
  } else {
    const bool scale_aligned4 = ((reinterpret_cast<uintptr_t>(scale_bytes) & 3u) == 0u);
    for (uint32_t i = lane; i < p.kv_dim; i += 32u) {
      float scale;
      const uint32_t tile = i >> 7;
      if (scale_aligned4) {
        scale = __ldg(reinterpret_cast<const float*>(scale_bytes) + tile);
      } else {
        const uint8_t* sp = scale_bytes + tile * 4u;
        const uint32_t bits = static_cast<uint32_t>(__ldg(sp + 0u)) |
                              (static_cast<uint32_t>(__ldg(sp + 1u)) << 8) |
                              (static_cast<uint32_t>(__ldg(sp + 2u)) << 16) |
                              (static_cast<uint32_t>(__ldg(sp + 3u)) << 24);
        scale = __uint_as_float(bits);
      }
      dst_row[i] = dequant_e4m3_to_bf16(__ldg(src_row + i), scale);
    }
  }

  if (p.rope_dim > 0u) {
    __nv_bfloat16* rope_dst = dst_row + p.kv_dim;
    const bool fast_rope =
        ((p.rope_dim & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(rope_src) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(rope_dst) & 3u) == 0u);
    if (fast_rope) {
      const uint32_t* r_src = reinterpret_cast<const uint32_t*>(rope_src);
      uint32_t* r_dst = reinterpret_cast<uint32_t*>(rope_dst);
      const uint32_t num_pairs = p.rope_dim >> 1;
      for (uint32_t i = lane; i < num_pairs; i += 32u) {
        r_dst[i] = __ldg(r_src + i);
      }
    } else if ((reinterpret_cast<uintptr_t>(rope_src) & 1u) == 0u) {
      const uint16_t* r_src = reinterpret_cast<const uint16_t*>(rope_src);
      uint16_t* r_dst = reinterpret_cast<uint16_t*>(rope_dst);
      for (uint32_t i = lane; i < p.rope_dim; i += 32u) {
        r_dst[i] = __ldg(r_src + i);
      }
    } else {
      uint8_t* r_dst = reinterpret_cast<uint8_t*>(rope_dst);
      const uint32_t rope_bytes = p.rope_dim * 2u;
      for (uint32_t b = lane; b < rope_bytes; b += 32u) {
        r_dst[b] = __ldg(rope_src + b);
      }
    }
  }

  pdl_launch_dependents();
}
#endif  // FMT == 2

void RunMlaKvGatherUpconvert(
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView cu_seq_lens,
    tvm::ffi::TensorView token_to_seq,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView out,
    int32_t kv_dim,
    int32_t rope_dim,
    int32_t has_scale) {
  TVM_FFI_ICHECK_EQ(kv_cache.device().device_type, kDLCUDA);
  const int dev_id = kv_cache.device().device_id;
  TVM_FFI_ICHECK_EQ(block_table.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(block_table.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(cu_seq_lens.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(cu_seq_lens.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(token_to_seq.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(token_to_seq.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out.device().device_type, kDLCUDA);
  TVM_FFI_ICHECK_EQ(out.device().device_id, dev_id);

#if LAOYAO_MLA_KV_FMT == 0
  TVM_FFI_ICHECK(is_bf16(kv_cache) || is_u8(kv_cache));
#else
  TVM_FFI_ICHECK(is_u8(kv_cache));
#endif
  TVM_FFI_ICHECK(is_i32(block_table) && is_i32(cu_seq_lens) && is_i32(token_to_seq));
  TVM_FFI_ICHECK(is_bf16(out));

  TVM_FFI_ICHECK_EQ(kv_cache.ndim(), 3);
  TVM_FFI_ICHECK_GE(kv_cache.size(0), 1);
  TVM_FFI_ICHECK_GE(kv_cache.size(1), 1);
  TVM_FFI_ICHECK_LE(kv_cache.size(1), static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_EQ(kv_cache.stride(2), 1);

  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2);
  const int64_t num_reqs64 = block_table.size(0);
  const int64_t max_blocks64 = block_table.size(1);
  TVM_FFI_ICHECK_GE(num_reqs64, 0);
  TVM_FFI_ICHECK_LE(num_reqs64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_GE(max_blocks64, 0);
  TVM_FFI_ICHECK_LE(max_blocks64, static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK(max_blocks64 <= 1 || block_table.stride(1) == 1);

  TVM_FFI_ICHECK_EQ(cu_seq_lens.ndim(), 1);
  TVM_FFI_ICHECK(cu_seq_lens.IsContiguous());
  TVM_FFI_ICHECK_EQ(cu_seq_lens.size(0), num_reqs64 + 1);

  TVM_FFI_ICHECK_EQ(token_to_seq.ndim(), 1);
  TVM_FFI_ICHECK(token_to_seq.IsContiguous());
  const int64_t n_out64 = token_to_seq.size(0);
  TVM_FFI_ICHECK_GE(n_out64, 0);
  TVM_FFI_ICHECK_LE(n_out64, static_cast<int64_t>(INT32_MAX));

  TVM_FFI_ICHECK_GT(kv_dim, 0);
  TVM_FFI_ICHECK_GE(rope_dim, 0);

  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK_EQ(out.size(0), n_out64);
  TVM_FFI_ICHECK_EQ(out.size(1), static_cast<int64_t>(kv_dim) + static_cast<int64_t>(rope_dim));
  TVM_FFI_ICHECK_EQ(out.stride(1), 1);

  const int64_t cache_elem_bytes = static_cast<int64_t>(kv_cache.dtype().bits / 8);
  const int64_t row_bytes = kv_cache.size(2) * cache_elem_bytes;
  const int64_t block_stride_bytes = kv_cache.stride(0) * cache_elem_bytes;
  const int64_t entry_stride_bytes = kv_cache.stride(1) * cache_elem_bytes;
  TVM_FFI_ICHECK_GE(block_stride_bytes, 0);
  TVM_FFI_ICHECK_GE(entry_stride_bytes, 0);

  const float* scale_ptr = nullptr;
#if LAOYAO_MLA_KV_FMT == 0
  const int64_t required_bytes = (static_cast<int64_t>(kv_dim) + rope_dim) * 2;
  (void)k_scale;
  (void)has_scale;
#elif LAOYAO_MLA_KV_FMT == 1
  const int64_t required_bytes = static_cast<int64_t>(kv_dim) + rope_dim;
  if (has_scale != 0) {
    TVM_FFI_ICHECK_EQ(k_scale.device().device_type, kDLCUDA);
    TVM_FFI_ICHECK_EQ(k_scale.device().device_id, dev_id);
    TVM_FFI_ICHECK(is_fp32(k_scale));
    TVM_FFI_ICHECK(k_scale.ndim() == 0 || (k_scale.ndim() == 1 && k_scale.size(0) == 1));
    scale_ptr = static_cast<const float*>(k_scale.data_ptr());
  }
#elif LAOYAO_MLA_KV_FMT == 2
  TVM_FFI_ICHECK_EQ(kv_dim % 128, 0);
  const int64_t required_bytes =
      static_cast<int64_t>(kv_dim) + (kv_dim / 128) * 4 + static_cast<int64_t>(rope_dim) * 2;
  (void)k_scale;
  (void)has_scale;
#endif
  TVM_FFI_ICHECK_GE(row_bytes, required_bytes);

  if (n_out64 == 0 || num_reqs64 == 0) {
    return;
  }

  MlaKvGatherParams p{};
  p.kv_cache = static_cast<const uint8_t*>(kv_cache.data_ptr());
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.cu_seq_lens = static_cast<const int32_t*>(cu_seq_lens.data_ptr());
  p.token_to_seq = static_cast<const int32_t*>(token_to_seq.data_ptr());
  p.k_scale = scale_ptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.cache_block_stride_bytes = block_stride_bytes;
  p.cache_entry_stride_bytes = entry_stride_bytes;
  p.bt_stride = block_table.stride(0);
  p.out_row_stride = out.stride(0);
  p.n_out = static_cast<uint32_t>(n_out64);
  p.num_reqs = static_cast<int32_t>(num_reqs64);
  p.max_blocks_per_req = static_cast<int32_t>(max_blocks64);
  p.block_size = static_cast<int32_t>(kv_cache.size(1));
  p.kv_dim = static_cast<uint32_t>(kv_dim);
  p.rope_dim = static_cast<uint32_t>(rope_dim);

  tvm::ffi::CUDADeviceGuard guard(dev_id);
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, dev_id));
  const uint32_t grid_x = (p.n_out + 7u) / 8u;

#if LAOYAO_MLA_KV_FMT == 0
  launch_pdl(mla_kv_gather_bf16_kernel, dim3(grid_x), dim3(256u), p, stream);
#elif LAOYAO_MLA_KV_FMT == 1
  launch_pdl(mla_kv_gather_fp8_e4m3_kernel, dim3(grid_x), dim3(256u), p, stream);
#elif LAOYAO_MLA_KV_FMT == 2
  launch_pdl(mla_kv_gather_fp8_ds_mla_kernel, dim3(grid_x), dim3(256u), p, stream);
#endif
}

#else
#error "Invalid LAOYAO_MLA_CACHE_OP"
#endif

}  // namespace

#define LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn) TVM_FFI_DLL_EXPORT_TYPED_FUNC(sym, fn)
#define LAOYAO_EXPORT_TYPED_FUNC(sym, fn) LAOYAO_EXPORT_TYPED_FUNC_IMPL(sym, fn)

#if LAOYAO_MLA_CACHE_OP == 0
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMlaKvCacheInsert);
#elif LAOYAO_MLA_CACHE_OP == 1
LAOYAO_EXPORT_TYPED_FUNC(LAOYAO_EXPORT_SYMBOL, RunMlaKvGatherUpconvert);
#endif
