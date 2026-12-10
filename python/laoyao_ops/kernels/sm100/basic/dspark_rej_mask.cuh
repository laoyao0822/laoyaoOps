// Internal header for `dspark_sampling.cu` (LAOYAO_DSPARK_OP == 3).
// Self-contained fused Top-K / Top-P threshold & post-mask LSE subsystem:
//   - Zero `[B, S, V]` masked-logit materialization.
//   - Hot BF16 1-pass 2-copy 4096-bin direct table (512 threads, pure FP32, 0 spills).
//   - Exact cold BF16 2-pass FP64 radix refinement + mixed greedy/unmasked fallback.
//   - Exact FP32 2-to-4-pass FP64 radix refinement (handles arbitrary low-16 collisions).
//   - Unified `<bool kIsBonus>` kernels for both Stage 1 draft steps and Stage 2.5 bonus step.

#pragma once

constexpr int32_t kMaskHistCopies = 16;
constexpr uint8_t kMaskSlotTailExp = 254u;
constexpr uint8_t kMaskSlotSkip    = 255u;
constexpr uint32_t kMaskModeWriteOnly = 1u;
constexpr uint32_t kMaskModeNeedPass2 = 2u;

// Aligned 8-bucket direct BF16 table boundaries (2-copy 4096-bin, 512 threads):
//   Zone 0: [0x0080 .. 0x3BFF] (-inf < x <= -512.0)
//   Zone 1: [0x3C00 .. 0x43FF] (-512.0 < x <= -2^-7), bins [0 .. 2047] (key = 0x43FF - bin)
//   Zone 2: [0x4400 .. 0xBBFF] (-2^-7 < x < +2^-7)
//   Zone 3: [0xBC00 .. 0xC3FF] (+2^-7 <= x < +512.0), bins [2048 .. 4095] (key = 0xBC00 + bin - 2048)
//   Zone 4: [0xC400 .. 0xFF80] (x >= +512.0 or +inf)
constexpr int32_t kMaskBf16Threads = 512;
constexpr int32_t kMaskBf16Warps = kMaskBf16Threads / 32;
constexpr uint32_t kBf16TabHalf = 2048u;
constexpr uint32_t kBf16TabStride = 4112u;  // +16 pad avoids SMEM bank conflicts between copies

constexpr uint32_t kMaskNeedUnmaskedKey = 0xFFFCu;
constexpr uint32_t kMaskNeedGreedyKey   = 0xFFFDu;
constexpr uint32_t kMaskNeedColdKey     = 0xFFFEu;

template <bool kBf16> constexpr uint32_t kMaskNegInfKey    = kBf16 ? 0x007Fu : 0x007FFFFFu;
template <bool kBf16> constexpr uint32_t kMaskMinFiniteKey = kBf16 ? 0x0080u : 0x00800000u;
template <bool kBf16> constexpr uint32_t kMaskAllMaskedKey = kBf16 ? 0xFFFFu : 0xFFFFFFFFu;
template <bool kBf16> constexpr int32_t  kMaskCoarseShift  = kBf16 ? 8 : 24;
template <bool kBf16> constexpr int32_t  kMaskFineSlots    = kBf16 ? 16 : 8;

__device__ __forceinline__ uint32_t bf16_bits_to_ordered(uint16_t raw) {
  if ((raw & 0x7FFFu) > 0x7F80u) {
    raw = 0xFF80u;
  } else if (raw == 0x8000u) {
    raw = 0x0000u;
  }
  const uint16_t mask = (raw & 0x8000u) ? 0xFFFFu : 0x8000u;
  return static_cast<uint32_t>(static_cast<uint16_t>(raw ^ mask));
}

__device__ __forceinline__ uint32_t f32_bits_to_ordered(uint32_t raw) {
  if ((raw & 0x7FFFFFFFu) > 0x7F800000u) {
    raw = 0xFF800000u;
  } else if (raw == 0x80000000u) {
    raw = 0x00000000u;
  }
  const uint32_t mask = (raw & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return raw ^ mask;
}

template <bool kBf16>
__device__ __forceinline__ float ordered_to_f32(uint32_t key) {
  if constexpr (kBf16) {
    const uint16_t k16 = static_cast<uint16_t>(key);
    const uint16_t mask = (k16 & 0x8000u) ? 0x8000u : 0xFFFFu;
    const uint16_t raw = static_cast<uint16_t>(k16 ^ mask);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
  } else {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(key ^ mask);
  }
}

__device__ __forceinline__ float mask_scale_logit(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp) {
  if (!do_scale) return val;
  const float s = use_inv ? (val * inv_temp) : (val / temp);
  return isnan(s) ? -INFINITY : s;
}

__device__ __forceinline__ float mask_exp_weight_f32(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp, float max_scaled) {
  if (!(max_scaled > -INFINITY)) return 0.0f;
  const float sc = mask_scale_logit(val, do_scale, use_inv, inv_temp, temp);
  if (isinf(max_scaled) && max_scaled > 0.0f) {
    return (isinf(sc) && sc > 0.0f) ? 1.0f : 0.0f;
  }
  const float diff = sc - max_scaled;
  return (diff > -104.0f) ? expf(diff) : 0.0f;
}

__device__ __forceinline__ double mask_exp_weight_f64(
    float val, bool do_scale, bool use_inv, float inv_temp, float temp, float max_scaled) {
  return static_cast<double>(
      mask_exp_weight_f32(val, do_scale, use_inv, inv_temp, temp, max_scaled));
}

__device__ __forceinline__ float lse_from_max_and_sumexp(float max_scaled, double sumexp) {
  if (!(max_scaled > -INFINITY)) return -INFINITY;
  if (isinf(max_scaled) && max_scaled > 0.0f) return INFINITY;
  if (!(sumexp > 0.0)) return -INFINITY;
  return static_cast<float>(static_cast<double>(max_scaled) + log(sumexp));
}

__device__ __forceinline__ float lse_from_max_and_sumexp_f32(float max_scaled, float sumexp) {
  if (!(max_scaled > -INFINITY)) return -INFINITY;
  if (isinf(max_scaled) && max_scaled > 0.0f) return INFINITY;
  if (!(sumexp > 0.0f)) return -INFINITY;
  return max_scaled + logf(sumexp);
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t val) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

template <int32_t kWarps = kNumWarps>
__device__ __forceinline__ uint32_t block_max_u32(uint32_t val, uint32_t* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const uint32_t wm = warp_max_u32(val);
  if (lane == 0) smem_warp[wid] = wm;
  __syncthreads();
  if (wid == 0) {
    uint32_t cur = (lane < kWarps) ? smem_warp[lane] : 0u;
#pragma unroll
    for (int offset = kWarps / 2; offset >= 1; offset >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
      if (other > cur) cur = other;
    }
    if (lane == 0) smem_warp[0] = cur;
  }
  __syncthreads();
  const uint32_t out = smem_warp[0];
  __syncthreads();
  return out;
}

template <int32_t kWarps = kNumWarps>
__device__ __forceinline__ uint32_t block_sum_u32(uint32_t val, uint32_t* smem_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  const uint32_t ws = warp_sum_u32(val);
  if (lane == 0) smem_warp[wid] = ws;
  __syncthreads();
  if (wid == 0) {
    uint32_t cur = (lane < kWarps) ? smem_warp[lane] : 0u;
#pragma unroll
    for (int offset = kWarps / 2; offset >= 1; offset >>= 1) {
      cur += __shfl_xor_sync(0xFFFFFFFFu, cur, offset);
    }
    if (lane == 0) smem_warp[0] = cur;
  }
  __syncthreads();
  const uint32_t out = smem_warp[0];
  __syncthreads();
  return out;
}

struct MaskRowConfig {
  bool k_active;
  bool p_active;
  bool do_scale;
  bool use_inv;
  int32_t k_val;
  float p_val;
  float temp;
  float inv_temp;
};

struct alignas(64) MaskRowState {
  uint32_t mode;
  uint32_t max_key;
  uint32_t final_thresh;
  uint32_t c0_k;
  uint32_t rem_k;
  uint32_t num_fine_slots;
  uint32_t k_trunc;
  uint32_t p_active;
  uint32_t c_win_lo;
  float lo_bound_f32;
  float max_scaled;
  float inv_temp;
  float temp;
  float top_p_val;
  uint8_t do_scale;
  uint8_t use_inv;
  uint8_t _pad[2];
  uint8_t bucket_to_slot[256];
  uint8_t slot_to_bucket[16];
};

struct MaskSmemBf16Hot {
  uint32_t tab[2][kBf16TabStride];
  union {
    uint32_t chunk_cnt[kMaskBf16Threads];
    float chunk_exp[kMaskBf16Threads];
  };
  uint32_t warp_u32[kMaskBf16Warps];
  uint32_t warp_cnt[kMaskBf16Warps];
  float warp_exp[kMaskBf16Warps];
  uint32_t s_u32[4];
  float s_f32[2];
};

struct MaskSmemBf16Cold {
  uint32_t fine_cnt[16][256];  // doubles as 16-copy coarse histogram in Pass 1
  uint32_t coarse_cnt[256];
  uint32_t tmp_cnt[256];
  double coarse_exp[256];
  double tmp_w[256];
  float tmp_f32[256];
  uint32_t warp_u32[kNumWarps];
  uint64_t warp_u64[kNumWarps];
  float warp_m[kNumWarps];
  float warp_s[kNumWarps];
  double warp_f64[kNumWarps];
  uint32_t s_u32[8];
  double s_f64[8];
  MaskRowState st;
};

struct MaskSmemFp32 {
  union {
    uint32_t hist_16[256][kMaskHistCopies];
    struct {
      uint32_t fine_cnt[8][256];
      float fine_exp[8][256];
      uint32_t fine_min[8][256];
      uint32_t fine_max[8][256];
    };
  };
  uint32_t coarse_cnt[256];
  double coarse_exp[256];
  uint32_t tmp_cnt[256];
  float tmp_exp[256];
  uint32_t tmp_min[256];
  uint32_t tmp_max[256];
  uint32_t warp_u32[kNumWarps];
  float warp_m[kNumWarps];
  float warp_s[kNumWarps];
  double warp_f64[kNumWarps];
  uint32_t s_u32[4];
  double s_f64[4];
  MaskRowState st;
};

__device__ __forceinline__ MaskRowConfig load_mask_row_config(
    const LogitsRejectParams& p, int32_t b, float temp) {
  MaskRowConfig cfg{};
  const bool do_scale = (p.apply_temperature != 0u) && (temp != 1.0f);
  cfg.temp = do_scale ? temp : 1.0f;
  cfg.do_scale = do_scale;
  cfg.inv_temp = do_scale ? (1.0f / temp) : 1.0f;
  cfg.use_inv = (!do_scale) ||
                (isfinite(cfg.inv_temp) && cfg.inv_temp > 0.0f &&
                 temp > 1e-30f && temp < 1e30f);
  cfg.k_val = (p.has_top_k != 0u) ? p.top_k[b] : 0;
  cfg.k_active = (p.has_top_k != 0u) && (cfg.k_val > 0) && (cfg.k_val < p.V);
  cfg.p_val = (p.has_top_p != 0u) ? p.top_p[b] : 1.0f;
  cfg.p_active = (p.has_top_p != 0u) && !isnan(cfg.p_val) && !(cfg.p_val >= 1.0f);
  return cfg;
}

template <bool kBf16>
__device__ __forceinline__ float load_masked_scaled_target(
    const void* t_row, int32_t idx, bool use_mask, uint32_t thresh_key, bool do_div, float temp) {
  const float t_raw = load_elem_f32<kBf16>(t_row, idx);
  if (isnan(t_raw) || !(t_raw > -INFINITY)) return -INFINITY;
  if (use_mask) {
    if (thresh_key == kMaskAllMaskedKey<kBf16>) return -INFINITY;
    if (!(t_raw >= ordered_to_f32<kBf16>(thresh_key))) return -INFINITY;
  }
  const float t_val = do_div ? (t_raw / temp) : t_raw;
  return isnan(t_val) ? -INFINITY : t_val;
}

template <bool kBf16, bool kFilterLo, typename Fn>
__device__ __forceinline__ void mask_scan_ordered(
    const void* row_ptr, int32_t V, float lo_bound_f32, Fn&& fn) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if constexpr (kBf16) {
    const uint16_t* p = static_cast<const uint16_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
    int32_t vec_end = 0;
    if ((base_addr & 31u) == 0u && V >= 16) {
      const int32_t n_vec = V / 16;
      vec_end = n_vec * 16;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + vi * 16);
        if constexpr (kFilterLo) {
          if (!(vec8_bf16_max(vec) >= lo_bound_f32)) continue;
        }
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          const uint32_t word = vec.v[w];
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(word & 0xFFFFu)));
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(word >> 16)));
        }
      }
    } else if ((base_addr & 15u) == 0u && V >= 8) {
      const int32_t n_vec = V / 8;
      vec_end = n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + vi * 8);
        if constexpr (kFilterLo) {
          if (!(vec4_bf16_max(vec) >= lo_bound_f32)) continue;
        }
        const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(words[w] & 0xFFFFu)));
          fn(bf16_bits_to_ordered(static_cast<uint16_t>(words[w] >> 16)));
        }
      }
    }
    for (int32_t i = vec_end + tid; i < V; i += kBlockThreads) {
      fn(bf16_bits_to_ordered(p[i]));
    }
  } else {
    const uint32_t* p = static_cast<const uint32_t*>(row_ptr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
    int32_t vec_end = 0;
    if ((base_addr & 31u) == 0u && V >= 8) {
      const int32_t n_vec = V / 8;
      vec_end = n_vec * 8;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const u32x8 vec = load_u32x8_l2(p + vi * 8);
        if constexpr (kFilterLo) {
          if (!(vec8_f32_max(vec) >= lo_bound_f32)) continue;
        }
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          fn(f32_bits_to_ordered(vec.v[w]));
        }
      }
    } else if ((base_addr & 15u) == 0u && V >= 4) {
      const int32_t n_vec = V / 4;
      vec_end = n_vec * 4;
      for (int32_t vi = tid; vi < n_vec; vi += kBlockThreads) {
        const uint4 vec = load_u32x4_l2(p + vi * 4);
        if constexpr (kFilterLo) {
          if (!(vec4_f32_max(vec) >= lo_bound_f32)) continue;
        }
        fn(f32_bits_to_ordered(vec.x));
        fn(f32_bits_to_ordered(vec.y));
        fn(f32_bits_to_ordered(vec.z));
        fn(f32_bits_to_ordered(vec.w));
      }
    }
    for (int32_t i = vec_end + tid; i < V; i += kBlockThreads) {
      fn(f32_bits_to_ordered(p[i]));
    }
  }
}

template <bool kBf16>
__device__ __forceinline__ uint32_t count_key_eq(
    const void* row_ptr, int32_t V, uint32_t target_key, uint32_t* smem_warp_u32) {
  uint32_t cnt = 0u;
  mask_scan_ordered<kBf16, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key == target_key) ++cnt;
  });
  return block_sum_u32(cnt, smem_warp_u32);
}

__device__ __forceinline__ uint32_t find_topk_bin_desc(
    const uint32_t* cnt, int32_t hi, uint32_t target_k, uint32_t& out_rem) {
  uint32_t suffix = 0u;
  for (int32_t i = hi; i >= 0; --i) {
    const uint32_t c = cnt[i];
    if (suffix + c >= target_k) {
      out_rem = target_k - suffix;
      return static_cast<uint32_t>(i);
    }
    suffix += c;
  }
  out_rem = 0u;
  return 0u;
}

template <typename Getter>
__device__ __forceinline__ int32_t find_cum_mass_bin(
    int32_t hi,
    int32_t lo,
    int32_t fallback_idx,
    double target,
    double init_acc,
    Getter&& get_w,
    double& out_acc_before,
    double& out_chosen_w) {
  double acc = init_acc;
  int32_t last_nz = -1;
  double acc_before_last = init_acc;
  double last_nz_w = 0.0;
  for (int32_t i = hi; i >= lo; --i) {
    const double w = get_w(i);
    if (w > 0.0) {
      acc_before_last = acc;
      last_nz = i;
      last_nz_w = w;
      if (acc + w >= target) {
        out_acc_before = acc;
        out_chosen_w = w;
        return i;
      }
      acc += w;
    }
  }
  out_acc_before = acc_before_last;
  out_chosen_w = last_nz_w;
  return (last_nz >= 0) ? last_nz : fallback_idx;
}

__device__ __forceinline__ int32_t find_cum_mass_f32_strided(
    const float* arr, int32_t start, int32_t step, int32_t count, float target, float& acc) {
  int32_t last_nz = -1;
  float acc_before = acc;
  for (int32_t k = 0; k < count; ++k) {
    const int32_t idx = start + k * step;
    const float v = arr[idx];
    if (v > 0.0f) {
      acc_before = acc;
      last_nz = idx;
      if (acc + v >= target) return idx;
      acc += v;
    }
  }
  acc = acc_before;
  return (last_nz >= 0) ? last_nz : start;
}

template <bool kBf16>
__device__ __forceinline__ void select_coarse_topp_branch(
    const double coarse_exp[256],
    const MaskRowState& st,
    uint32_t t_k_key,
    double tail_exp,
    uint32_t& out_branch,
    uint32_t& out_cp,
    uint32_t& out_final_thresh,
    double& out_final_sumexp,
    double& out_target_mass,
    double& out_cum_above_cp,
    double& out_sum_top) {
  const uint32_t c_max = st.max_key >> kMaskCoarseShift<kBf16>;
  const uint32_t c_win_lo = st.c_win_lo;
  double sum_top = 0.0;
  for (int32_t c = static_cast<int32_t>(c_max); c >= static_cast<int32_t>(c_win_lo); --c) {
    sum_top += coarse_exp[c];
  }
  const bool has_sep_c0k = (st.k_trunc != 0u) && (st.c0_k < c_win_lo);
  const double c0k_mass = has_sep_c0k ? coarse_exp[st.c0_k] : 0.0;
  const double Z = sum_top + tail_exp + c0k_mass;
  out_sum_top = sum_top;

  if (st.p_active == 0u) {
    out_branch = 0u;
    out_final_thresh = t_k_key;
    out_final_sumexp = Z;
  } else if (!(Z > 0.0)) {
    out_branch = 0u;
    out_final_thresh = (t_k_key > st.max_key) ? t_k_key : st.max_key;
    out_final_sumexp = 0.0;
  } else {
    const double target_mass = static_cast<double>(st.top_p_val) * Z;
    out_target_mass = target_mass;
    if (sum_top >= target_mass || (!(tail_exp > 0.0) && !has_sep_c0k)) {
      double acc = 0.0, chosen_w = 0.0;
      const int32_t chosen = find_cum_mass_bin(
          static_cast<int32_t>(c_max), static_cast<int32_t>(c_win_lo),
          static_cast<int32_t>(c_max), target_mass, 0.0,
          [&](int32_t c) { return coarse_exp[c]; }, acc, chosen_w);
      out_branch = 1u;
      out_cp = static_cast<uint32_t>(chosen);
      out_cum_above_cp = acc;
    } else if (sum_top + tail_exp >= target_mass || !(c0k_mass > 0.0)) {
      out_branch = 2u;
    } else {
      out_branch = 1u;
      out_cp = st.c0_k;
      out_cum_above_cp = sum_top + tail_exp;
    }
  }
}

template <bool kBf16, bool kNeedLse>
__device__ __forceinline__ float finalize_writeonly_lse(
    const void* row_ptr,
    int32_t V,
    const MaskRowConfig& cfg,
    const MaskRowState& st,
    uint32_t* warp_u32,
    float* warp_m,
    float* warp_s) {
  if constexpr (!kNeedLse) {
    return -INFINITY;
  } else if (st.final_thresh == kMaskAllMaskedKey<kBf16>) {
    return -INFINITY;
  } else if (st.final_thresh == st.max_key) {
    const uint32_t cnt_m = count_key_eq<kBf16>(row_ptr, V, st.final_thresh, warp_u32);
    return lse_from_max_and_sumexp(st.max_scaled, static_cast<double>(cnt_m));
  } else {
    OnlineSoftmax t_st = scan_row_softmax<kBf16>(row_ptr, 0, V, cfg.do_scale, cfg.temp);
    t_st = block_reduce_softmax(t_st, warp_m, warp_s);
    return lse_from_online_softmax(t_st);
  }
}

template <bool kBf16, bool kNeedLse>
__device__ __forceinline__ void analyze_mask_coarse(
    const uint32_t coarse_cnt[256],
    uint32_t max_key,
    const MaskRowConfig& cfg,
    MaskRowState& st) {
  if (threadIdx.x == 0) {
    constexpr uint32_t kNegInf = kMaskNegInfKey<kBf16>;
    constexpr uint32_t kMinFin = kMaskMinFiniteKey<kBf16>;
    constexpr uint32_t kAllMsk = kMaskAllMaskedKey<kBf16>;
    constexpr int32_t kShift = kMaskCoarseShift<kBf16>;
    constexpr uint32_t kSlots = static_cast<uint32_t>(kMaskFineSlots<kBf16>);

    const uint32_t c_max = max_key >> kShift;
    const float max_scaled = (max_key > kNegInf)
        ? mask_scale_logit(ordered_to_f32<kBf16>(max_key), cfg.do_scale, cfg.use_inv, cfg.inv_temp, cfg.temp)
        : -INFINITY;

    st.max_key = max_key;
    st.max_scaled = max_scaled;
    st.inv_temp = cfg.inv_temp;
    st.temp = cfg.temp;
    st.top_p_val = cfg.p_val;
    st.do_scale = cfg.do_scale ? 1u : 0u;
    st.use_inv = cfg.use_inv ? 1u : 0u;
    st.p_active = cfg.p_active ? 1u : 0u;
    st.c0_k = 0u;
    st.rem_k = 0u;
    st.k_trunc = 0u;
    st.num_fine_slots = 0u;
    st.c_win_lo = 0u;
    st.lo_bound_f32 = -INFINITY;
    st.final_thresh = kMinFin;

    uint32_t total_finite = 0u;
    for (int32_t c = static_cast<int32_t>(c_max); c >= 0; --c) {
      total_finite += coarse_cnt[c];
    }

    if (total_finite == 0u) {
      st.mode = kMaskModeWriteOnly;
      st.final_thresh = kAllMsk;
    } else if (cfg.p_active && cfg.p_val <= 0.0f) {
      st.mode = kMaskModeWriteOnly;
      st.final_thresh = max_key;
    } else {
      const bool k_trunc = cfg.k_active && (total_finite > static_cast<uint32_t>(cfg.k_val));
      st.k_trunc = k_trunc ? 1u : 0u;

      uint32_t c0_k = 0u;
      if (k_trunc) {
        c0_k = find_topk_bin_desc(
            coarse_cnt, static_cast<int32_t>(c_max), static_cast<uint32_t>(cfg.k_val), st.rem_k);
        st.c0_k = c0_k;
        uint32_t k_lo = c0_k << kShift;
        if (k_lo < kMinFin) k_lo = kMinFin;
        st.lo_bound_f32 = ordered_to_f32<kBf16>(k_lo);
      }

      if (!k_trunc && !cfg.p_active) {
        st.mode = kMaskModeWriteOnly;
        st.final_thresh = kMinFin;
      } else {
        st.mode = kMaskModeNeedPass2;
        for (int32_t c = 0; c < 256; ++c) {
          st.bucket_to_slot[c] = kMaskSlotSkip;
        }
        uint32_t num_slots = 0u;
        if (k_trunc) {
          st.bucket_to_slot[c0_k] = 0u;
          st.slot_to_bucket[0] = static_cast<uint8_t>(c0_k);
          num_slots = 1u;
        }

        const bool want_exp = cfg.p_active || kNeedLse;
        if (want_exp) {
          uint32_t c_win_lo = c_max;
          int32_t c = static_cast<int32_t>(c_max);
          for (; c >= static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] == 0u) continue;
            if (st.bucket_to_slot[c] != kMaskSlotSkip) {
              c_win_lo = static_cast<uint32_t>(c);
              continue;
            }
            if (num_slots < kSlots) {
              st.bucket_to_slot[c] = static_cast<uint8_t>(num_slots);
              st.slot_to_bucket[num_slots] = static_cast<uint8_t>(c);
              num_slots++;
              c_win_lo = static_cast<uint32_t>(c);
            } else {
              break;
            }
          }
          for (; c > static_cast<int32_t>(c0_k); --c) {
            if (coarse_cnt[c] > 0u) st.bucket_to_slot[c] = kMaskSlotTailExp;
          }
          if (!k_trunc && c == 0 && coarse_cnt[0] > 0u && st.bucket_to_slot[0] == kMaskSlotSkip) {
            st.bucket_to_slot[0] = kMaskSlotTailExp;
          }
          st.c_win_lo = c_win_lo;
        } else {
          st.c_win_lo = c0_k;
        }
        st.num_fine_slots = num_slots;
      }
    }
  }
  __syncthreads();
}

template <bool kBf16>
__device__ __forceinline__ void find_mask_tail_coarse_bucket(
    const void* row_ptr,
    int32_t V,
    uint32_t t_k_key,
    double rem_mass_in_tail,
    const MaskRowState& st,
    float tmp_exp_f32[256],
    uint32_t* s_u32,
    double* s_f64,
    uint32_t& out_cp,
    double& out_cum_before_cp_in_tail) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 256) tmp_exp_f32[tid] = 0.0f;
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  const uint32_t c_win_lo = st.c_win_lo;

  mask_scan_ordered<kBf16, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key) {
      const uint32_t c = key >> kMaskCoarseShift<kBf16>;
      if (c < c_win_lo && st.bucket_to_slot[c] == kMaskSlotTailExp) {
        const float w = mask_exp_weight_f32(
            ordered_to_f32<kBf16>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp_f32[c], w);
      }
    }
  });
  __syncthreads();

  if (tid == 0) {
    const int32_t c_lo_bound = (st.k_trunc != 0u) ? (static_cast<int32_t>(st.c0_k) + 1) : 0;
    double acc = 0.0, chosen_w = 0.0;
    const int32_t chosen = find_cum_mass_bin(
        static_cast<int32_t>(c_win_lo) - 1, c_lo_bound, c_lo_bound,
        rem_mass_in_tail, 0.0,
        [&](int32_t c) { return static_cast<double>(tmp_exp_f32[c]); }, acc, chosen_w);
    s_u32[0] = static_cast<uint32_t>(chosen);
    s_f64[0] = acc;
  }
  __syncthreads();
  out_cp = s_u32[0];
  out_cum_before_cp_in_tail = s_f64[0];
}

template <bool kNeedLse>
__device__ __forceinline__ void resolve_mask_bf16_pass2(
    const void* row_ptr,
    int32_t V,
    MaskSmemBf16Cold& sm,
    uint32_t& out_thresh,
    double& out_sumexp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const MaskRowState& st = sm.st;
  const uint32_t num_slots = st.num_fine_slots;

  for (uint32_t s = 0u; s < num_slots; ++s) {
    sm.fine_cnt[s][tid] = 0u;
  }
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  const bool want_exp = (st.p_active != 0u) || kNeedLse;
  float reg_tail_exp = 0.0f;

  auto process = [&](uint32_t key) {
    if (key > kMaskNegInfKey<true>) {
      const uint8_t slot = st.bucket_to_slot[key >> 8];
      if (slot < 16u) {
        atomicAdd(&sm.fine_cnt[slot][key & 0xFFu], 1u);
      } else if (want_exp && slot == kMaskSlotTailExp) {
        reg_tail_exp += mask_exp_weight_f32(
            ordered_to_f32<true>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
  };
  if (st.k_trunc != 0u) {
    mask_scan_ordered<true, true>(row_ptr, V, st.lo_bound_f32, process);
  } else {
    mask_scan_ordered<true, false>(row_ptr, V, -INFINITY, process);
  }
  __syncthreads();

  const double tail_exp = want_exp ? block_sum_f32_to_f64(reg_tail_exp, sm.warp_f64) : 0.0;

  uint32_t& s_tk_key = sm.s_u32[1];
  uint32_t& s_branch = sm.s_u32[2];
  uint32_t& s_cp = sm.s_u32[3];
  uint32_t& s_final_thresh = sm.s_u32[4];
  double& s_final_sumexp = sm.s_f64[1];
  double& s_target_mass = sm.s_f64[2];
  double& s_cum_above_cp = sm.s_f64[3];
  double& s_sum_top = sm.s_f64[4];

  if (tid == 0) {
    if (st.k_trunc != 0u) {
      uint32_t unused_rem = 0u;
      const uint32_t fk = find_topk_bin_desc(sm.fine_cnt[0], 255, st.rem_k, unused_rem);
      s_tk_key = (st.c0_k << 8) | fk;
    } else {
      s_tk_key = kMaskMinFiniteKey<true>;
    }
  }
  __syncthreads();
  const uint32_t t_k_key = s_tk_key;

  if (!want_exp) {
    out_thresh = t_k_key;
    out_sumexp = 0.0;
    return;
  }

  sm.coarse_exp[tid] = 0.0;
  __syncthreads();

  const uint32_t wid = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);
  for (uint32_t s = wid; s < num_slots; s += static_cast<uint32_t>(kNumWarps)) {
    const uint32_t c = static_cast<uint32_t>(st.slot_to_bucket[s]);
    double local_sum = 0.0;
#pragma unroll
    for (uint32_t f = lane; f < 256u; f += 32u) {
      const uint32_t cnt = sm.fine_cnt[s][f];
      const uint32_t key = (c << 8) | f;
      if (cnt > 0u && key >= t_k_key) {
        local_sum += static_cast<double>(cnt) *
                     mask_exp_weight_f64(ordered_to_f32<true>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
    }
    if (lane == 0u) sm.coarse_exp[c] = local_sum;
  }
  __syncthreads();

  if (tid == 0) {
    select_coarse_topp_branch<true>(
        sm.coarse_exp, st, t_k_key, tail_exp,
        s_branch, s_cp, s_final_thresh, s_final_sumexp, s_target_mass, s_cum_above_cp, s_sum_top);
  }
  __syncthreads();

  if (s_branch == 0u) {
    out_thresh = s_final_thresh;
    out_sumexp = s_final_sumexp;
    return;
  }

  uint32_t c_p = s_cp;
  double cum_above_cp = s_cum_above_cp;
  if (s_branch == 2u) {
    double tail_acc = 0.0;
    find_mask_tail_coarse_bucket<true>(
        row_ptr, V, t_k_key, s_target_mass - s_sum_top, st, sm.tmp_f32, sm.s_u32, sm.s_f64, c_p, tail_acc);
    cum_above_cp = s_sum_top + tail_acc;
  }

  const uint8_t slot_p = st.bucket_to_slot[c_p];
  const uint32_t* cnt_p = nullptr;
  if (slot_p < num_slots) {
    cnt_p = sm.fine_cnt[slot_p];
  } else {
    sm.tmp_cnt[tid] = 0u;
    __syncthreads();
    mask_scan_ordered<true, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
      if (key >= t_k_key && (key >> 8) == c_p) {
        atomicAdd(&sm.tmp_cnt[key & 0xFFu], 1u);
      }
    });
    __syncthreads();
    cnt_p = sm.tmp_cnt;
  }

  {
    const uint32_t cnt = cnt_p[tid];
    const uint32_t key = (c_p << 8) | static_cast<uint32_t>(tid);
    double w = 0.0;
    if (cnt > 0u && key >= t_k_key) {
      w = static_cast<double>(cnt) *
          mask_exp_weight_f64(ordered_to_f32<true>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
    }
    sm.tmp_w[tid] = w;
  }
  __syncthreads();

  if (tid == 0) {
    double acc_before = cum_above_cp, chosen_w = 0.0;
    const int32_t chosen_f = find_cum_mass_bin(
        255, 0, 255, s_target_mass, cum_above_cp,
        [&](int32_t f) { return sm.tmp_w[f]; }, acc_before, chosen_w);
    const uint32_t t_p_key = (c_p << 8) | static_cast<uint32_t>(chosen_f);
    s_final_thresh = (t_k_key > t_p_key) ? t_k_key : t_p_key;
    s_final_sumexp = acc_before + chosen_w;
  }
  __syncthreads();
  out_thresh = s_final_thresh;
  out_sumexp = s_final_sumexp;
}

template <bool kNeedLse>
__device__ __forceinline__ void solve_row_mask_bf16_cold_256(
    const void* row_ptr,
    int32_t V,
    const MaskRowConfig& cfg,
    MaskSmemBf16Cold& sm,
    uint32_t& out_thresh,
    float& out_lse) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i < 16 * 256; i += kBlockThreads) {
    (&sm.fine_cnt[0][0])[i] = 0u;
  }
  __syncthreads();

  const int32_t copy_id = tid & 15;
  uint32_t local_max_key = kMaskNegInfKey<true>;
  mask_scan_ordered<true, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key > kMaskNegInfKey<true>) {
      if (key > local_max_key) local_max_key = key;
      atomicAdd(&sm.fine_cnt[copy_id][key >> 8], 1u);
    }
  });
  __syncthreads();

  uint32_t sum = 0u;
#pragma unroll
  for (int32_t c = 0; c < 16; ++c) sum += sm.fine_cnt[c][tid];
  sm.coarse_cnt[tid] = sum;
  const uint32_t row_max_key = block_max_u32(local_max_key, sm.warp_u32);

  analyze_mask_coarse<true, kNeedLse>(sm.coarse_cnt, row_max_key, cfg, sm.st);
  if (sm.st.mode == kMaskModeNeedPass2) {
    uint32_t final_t = kMaskMinFiniteKey<true>;
    double sumexp = 0.0;
    resolve_mask_bf16_pass2<kNeedLse>(row_ptr, V, sm, final_t, sumexp);
    out_thresh = final_t;
    out_lse = lse_from_max_and_sumexp(sm.st.max_scaled, sumexp);
  } else {
    out_thresh = sm.st.final_thresh;
    out_lse = finalize_writeonly_lse<true, kNeedLse>(
        row_ptr, V, cfg, sm.st, sm.warp_u32, sm.warp_m, sm.warp_s);
  }
}

// Hot BF16 512-thread 1-pass 2-copy 4096-bin direct table solver (pure FP32, 0 spills):
// Returns out_thresh == kMaskNeedColdKey when out-of-range or Zone-2 boundary ambiguity
// requires exact FP64 2-pass refinement in the cold kernel.
template <bool kNeedLse>
__device__ __forceinline__ void solve_row_mask_bf16_fast(
    const void* row_ptr,
    int32_t V,
    const MaskRowConfig& cfg,
    MaskSmemBf16Hot& sm,
    uint32_t& out_thresh,
    float& out_lse) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t wid = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);

#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    sm.tab[0][i * 512u + static_cast<uint32_t>(tid)] = 0u;
    sm.tab[1][i * 512u + static_cast<uint32_t>(tid)] = 0u;
  }
  __syncthreads();

  uint32_t* my_tab = sm.tab[tid & 1];
  uint32_t z0_cnt = 0u, z2_cnt = 0u, z4_cnt = 0u;
  uint32_t max_bf16x2 = 0xFF80FF80u;
  uint32_t local_max_key = kMaskNegInfKey<true>;

  auto accum_raw = [&](uint32_t r) {
    const uint32_t mag = (r & 0x7FFFu) - 0x3C00u;
    if (mag < kBf16TabHalf) {
      const uint32_t bin = (((~r) >> 4) & kBf16TabHalf) | mag;
      atomicAdd(&my_tab[bin], 1u);
    } else {
      const uint32_t a = r & 0x7FFFu;
      if (a < 0x3C00u) {
        ++z2_cnt;
      } else if (a <= 0x7F80u) {
        if (r < 0x8000u) ++z4_cnt;
        else if (r != 0xFF80u) ++z0_cnt;
      }
    }
  };

  const uint16_t* p = static_cast<const uint16_t*>(row_ptr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
  int32_t vec_end = 0;
  if ((base_addr & 31u) == 0u && V >= 16) {
    const int32_t n_vec = V / 16;
    vec_end = n_vec * 16;
    for (int32_t vi = tid; vi < n_vec; vi += kMaskBf16Threads) {
      const u32x8 vec = load_u32x8_l2(p + vi * 16);
      const uint32_t m0 = max_bf16x2_u32(vec.v[0], vec.v[1]);
      const uint32_t m1 = max_bf16x2_u32(vec.v[2], vec.v[3]);
      const uint32_t m2 = max_bf16x2_u32(vec.v[4], vec.v[5]);
      const uint32_t m3 = max_bf16x2_u32(vec.v[6], vec.v[7]);
      max_bf16x2 = max_bf16x2_u32(
          max_bf16x2, max_bf16x2_u32(max_bf16x2_u32(m0, m1), max_bf16x2_u32(m2, m3)));
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        const uint32_t word = vec.v[w];
        accum_raw(word & 0xFFFFu);
        accum_raw(word >> 16);
      }
    }
  } else if ((base_addr & 15u) == 0u && V >= 8) {
    const int32_t n_vec = V / 8;
    vec_end = n_vec * 8;
    for (int32_t vi = tid; vi < n_vec; vi += kMaskBf16Threads) {
      const uint4 vec = load_u32x4_l2(p + vi * 8);
      max_bf16x2 = max_bf16x2_u32(
          max_bf16x2,
          max_bf16x2_u32(max_bf16x2_u32(vec.x, vec.y), max_bf16x2_u32(vec.z, vec.w)));
      accum_raw(vec.x & 0xFFFFu);
      accum_raw(vec.x >> 16);
      accum_raw(vec.y & 0xFFFFu);
      accum_raw(vec.y >> 16);
      accum_raw(vec.z & 0xFFFFu);
      accum_raw(vec.z >> 16);
      accum_raw(vec.w & 0xFFFFu);
      accum_raw(vec.w >> 16);
    }
  }
  {
    const uint32_t k_lo = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 & 0xFFFFu));
    const uint32_t k_hi = bf16_bits_to_ordered(static_cast<uint16_t>(max_bf16x2 >> 16));
    local_max_key = (k_lo > k_hi) ? k_lo : k_hi;
  }
  for (int32_t i = vec_end + tid; i < V; i += kMaskBf16Threads) {
    const uint16_t raw = p[i];
    const uint32_t key = bf16_bits_to_ordered(raw);
    if (key > local_max_key) local_max_key = key;
    accum_raw(static_cast<uint32_t>(raw));
  }
  __syncthreads();

  const uint32_t row_max_key = block_max_u32<kMaskBf16Warps>(local_max_key, sm.warp_u32);
  const uint32_t tot_z0 = block_sum_u32<kMaskBf16Warps>(z0_cnt, sm.warp_u32);
  const uint32_t tot_z2 = block_sum_u32<kMaskBf16Warps>(z2_cnt, sm.warp_u32);
  const uint32_t tot_z4 = block_sum_u32<kMaskBf16Warps>(z4_cnt, sm.warp_u32);

  // Merge copies into sm.tab[0], store 512 8-bin chunk counts + 16 warp counts
  {
    const uint32_t base_bin = static_cast<uint32_t>(tid) * 8u;
    uint32_t c_sum = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t v = sm.tab[0][base_bin + j] + sm.tab[1][base_bin + j];
      sm.tab[0][base_bin + j] = v;
      c_sum += v;
    }
    sm.chunk_cnt[tid] = c_sum;
    const uint32_t w_cnt = warp_sum_u32(c_sum);
    if (lane == 0u) sm.warp_cnt[wid] = w_cnt;
  }
  __syncthreads();

  const bool do_scale = cfg.do_scale;
  const bool use_inv = cfg.use_inv;
  const float inv_temp = cfg.inv_temp;
  const float temp = cfg.temp;
  const bool want_exp = cfg.p_active || kNeedLse;

  uint32_t& s_status = sm.s_u32[0];     // 0=done, 1=compute_exp, 2=need_cold
  uint32_t& s_tk_key = sm.s_u32[1];
  uint32_t& s_k_trunc = sm.s_u32[2];
  uint32_t& s_out_thresh = sm.s_u32[3];
  float& s_max_scaled = sm.s_f32[0];
  float& s_out_lse = sm.s_f32[1];

  if (tid == 0) {
    const float max_scaled = (row_max_key > kMaskNegInfKey<true>)
        ? mask_scale_logit(ordered_to_f32<true>(row_max_key), do_scale, use_inv, inv_temp, temp)
        : -INFINITY;
    s_max_scaled = max_scaled;
    s_k_trunc = 0u;
    s_tk_key = kMaskMinFiniteKey<true>;

    uint32_t tot_z1 = 0u, tot_z3 = 0u;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) tot_z1 += sm.warp_cnt[w];
#pragma unroll
    for (int32_t w = 8; w < 16; ++w) tot_z3 += sm.warp_cnt[w];
    const uint32_t total_finite = tot_z4 + tot_z3 + tot_z2 + tot_z1 + tot_z0;

    if (total_finite == 0u) {
      s_status = 0u;
      s_out_thresh = kMaskAllMaskedKey<true>;
      s_out_lse = -INFINITY;
    } else if (cfg.p_active && cfg.p_val <= 0.0f) {
      s_out_thresh = row_max_key;
      if constexpr (!kNeedLse) {
        s_status = 0u;
        s_out_lse = -INFINITY;
      } else if (row_max_key >= 0xBC00u && row_max_key <= 0xC3FFu) {
        const uint32_t cnt_m = sm.tab[0][kBf16TabHalf + (row_max_key - 0xBC00u)];
        s_status = 0u;
        s_out_lse = lse_from_max_and_sumexp_f32(max_scaled, static_cast<float>(cnt_m));
      } else if (row_max_key >= 0x3C00u && row_max_key <= 0x43FFu) {
        const uint32_t cnt_m = sm.tab[0][0x43FFu - row_max_key];
        s_status = 0u;
        s_out_lse = lse_from_max_and_sumexp_f32(max_scaled, static_cast<float>(cnt_m));
      } else {
        s_status = 2u;
      }
    } else {
      const bool k_trunc = cfg.k_active && (total_finite > static_cast<uint32_t>(cfg.k_val));
      s_k_trunc = k_trunc ? 1u : 0u;
      bool need_p2 = (tot_z4 > 0u) && want_exp;
      uint32_t tk = kMaskMinFiniteKey<true>;
      if (k_trunc) {
        const uint32_t target_k = static_cast<uint32_t>(cfg.k_val);
        const bool in_z3 = (target_k > tot_z4) && (target_k <= tot_z4 + tot_z3);
        const bool in_z1 = (target_k > tot_z4 + tot_z3 + tot_z2) &&
                           (target_k <= tot_z4 + tot_z3 + tot_z2 + tot_z1);
        if (in_z3 || in_z1) {
          uint32_t rem = in_z3 ? (target_k - tot_z4) : (target_k - tot_z4 - tot_z3 - tot_z2);
          const int32_t step = in_z3 ? -1 : 1;
          int32_t w = in_z3 ? 15 : 0;
          for (int32_t k = 0; k < 8; ++k, w += step) {
            const uint32_t wc = sm.warp_cnt[w];
            if (wc >= rem) break;
            rem -= wc;
          }
          int32_t ch = in_z3 ? (w * 32 + 31) : (w * 32);
          for (int32_t k = 0; k < 32; ++k, ch += step) {
            const uint32_t c = sm.chunk_cnt[ch];
            if (c >= rem) break;
            rem -= c;
          }
          const uint32_t base_bin = static_cast<uint32_t>(ch) * 8u;
          int32_t j = in_z3 ? 7 : 0;
          for (int32_t k = 0; k < 8; ++k, j += step) {
            const uint32_t c = sm.tab[0][base_bin + static_cast<uint32_t>(j)];
            if (c >= rem) {
              const uint32_t bin = base_bin + static_cast<uint32_t>(j);
              tk = in_z3 ? (0xBC00u + (bin - kBf16TabHalf)) : (0x43FFu - bin);
              break;
            }
            rem -= c;
          }
        } else {
          need_p2 = true;
        }
      }
      s_tk_key = tk;
      if (need_p2) {
        s_status = 2u;
      } else if (!want_exp) {
        s_status = 0u;
        s_out_thresh = tk;
        s_out_lse = -INFINITY;
      } else {
        s_status = 1u;
      }
    }
  }
  __syncthreads();

  if (s_status == 1u) {
    const uint32_t t_k_key = s_tk_key;
    const float max_scaled = s_max_scaled;
    const uint32_t base_bin = static_cast<uint32_t>(tid) * 8u;
    const bool tid_z3 = (tid >= 256);
    const uint32_t key_base = tid_z3 ? (0xBC00u + (base_bin - kBf16TabHalf)) : (0x43FFu - base_bin);
    const uint32_t key_step = tid_z3 ? 1u : 0xFFFFFFFFu;
    float my_exp = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
      const uint32_t cnt = sm.tab[0][base_bin + j];
      const uint32_t key = key_base + j * key_step;
      if (cnt > 0u && key >= t_k_key) {
        my_exp += static_cast<float>(cnt) *
                  mask_exp_weight_f32(ordered_to_f32<true>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
    sm.chunk_exp[tid] = my_exp;
    const float w_exp = warp_sum_f32(my_exp);
    if (lane == 0u) sm.warp_exp[wid] = w_exp;
    __syncthreads();

    if (tid == 0) {
      const bool k_trunc = (s_k_trunc != 0u);
      const float z0_hi = (!k_trunc && tot_z0 > 0u)
          ? (static_cast<float>(tot_z0) *
             mask_exp_weight_f32(-512.0f, do_scale, use_inv, inv_temp, temp, max_scaled))
          : 0.0f;
      const bool z2_active = (tot_z2 > 0u) && (t_k_key <= 0x4400u);
      const float z2_lo = z2_active
          ? (static_cast<float>(tot_z2) *
             mask_exp_weight_f32(-0.0078125f, do_scale, use_inv, inv_temp, temp, max_scaled))
          : 0.0f;
      const float z2_hi = z2_active
          ? (static_cast<float>(tot_z2) *
             mask_exp_weight_f32(+0.0078125f, do_scale, use_inv, inv_temp, temp, max_scaled))
          : 0.0f;

      float z3_exp = 0.0f, z1_exp = 0.0f;
#pragma unroll
      for (int32_t w = 15; w >= 8; --w) z3_exp += sm.warp_exp[w];
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) z1_exp += sm.warp_exp[w];

      const float Z_lo = z3_exp + z2_lo + z1_exp;
      const float Z_hi = z3_exp + z2_hi + z1_exp;

      if (z0_hi > 0.0f) {
        s_status = 2u;
      } else if (!cfg.p_active) {
        if ((z2_hi - z2_lo) <= 1e-6f * Z_lo) {
          s_status = 0u;
          s_out_thresh = t_k_key;
          s_out_lse = lse_from_max_and_sumexp_f32(max_scaled, 0.5f * (Z_lo + Z_hi));
        } else {
          s_status = 2u;
        }
      } else if (!(Z_hi > 0.0f)) {
        s_status = 0u;
        s_out_thresh = (t_k_key > row_max_key) ? t_k_key : row_max_key;
        s_out_lse = -INFINITY;
      } else {
        const float p_val = cfg.p_val;
        const float target_lo = p_val * Z_lo;
        const float target_hi = p_val * Z_hi;
        const bool in_z3 = (z3_exp >= target_hi) || (!(z2_hi > 0.0f) && !(z1_exp > 0.0f));
        const bool in_z2 = (!in_z3) && (z3_exp + z2_hi >= target_lo || !(z1_exp > 0.0f));
        if (in_z2) {
          s_status = 2u;
        } else {
          const float req_hi = in_z3 ? target_hi : (p_val * z1_exp - (1.0f - p_val) * (z3_exp + z2_lo));
          const float req_lo = in_z3 ? target_lo : (p_val * z1_exp - (1.0f - p_val) * (z3_exp + z2_hi));
          const int32_t w_step = in_z3 ? -1 : 1;

          float acc = 0.0f;
          const int32_t chosen_w = find_cum_mass_f32_strided(
              sm.warp_exp, in_z3 ? 15 : 0, w_step, 8, req_hi, acc);
          const int32_t ch = find_cum_mass_f32_strided(
              sm.chunk_exp, in_z3 ? (chosen_w * 32 + 31) : (chosen_w * 32), w_step, 32, req_hi, acc);

          const uint32_t cb = static_cast<uint32_t>(ch) * 8u;
          const int32_t j_start = in_z3 ? 7 : 0;
          int32_t chosen_j = -1, last_nz_j = -1;
          float acc_prev = acc;
          for (int32_t k = 0; k < 8; ++k) {
            const int32_t j = j_start + k * w_step;
            const uint32_t bin = cb + static_cast<uint32_t>(j);
            const uint32_t cnt = sm.tab[0][bin];
            const uint32_t key = in_z3 ? (0xBC00u + (bin - kBf16TabHalf)) : (0x43FFu - bin);
            if (cnt > 0u && key >= t_k_key) {
              const float wf = static_cast<float>(cnt) *
                  mask_exp_weight_f32(ordered_to_f32<true>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
              if (wf > 0.0f) {
                acc_prev = acc;
                last_nz_j = j;
                acc += wf;
                if (acc >= req_hi) {
                  chosen_j = j;
                  break;
                }
              }
            }
          }
          if (chosen_j < 0) chosen_j = (last_nz_j >= 0) ? last_nz_j : j_start;
          const bool z2_ambig = (z2_hi > z2_lo) &&
              (acc_prev >= req_lo || (!in_z3 && kNeedLse && (z2_hi - z2_lo) > 1e-6f * Z_lo));
          if (z2_ambig) {
            s_status = 2u;
          } else {
            const uint32_t chosen_bin = cb + static_cast<uint32_t>(chosen_j);
            const uint32_t tp = in_z3 ? (0xBC00u + (chosen_bin - kBf16TabHalf)) : (0x43FFu - chosen_bin);
            const float kept_sum = in_z3 ? acc : (z3_exp + 0.5f * (z2_lo + z2_hi) + acc);
            s_status = 0u;
            s_out_thresh = (t_k_key > tp) ? t_k_key : tp;
            s_out_lse = lse_from_max_and_sumexp_f32(max_scaled, kept_sum);
          }
        }
      }
    }
    __syncthreads();
  }

  if (s_status == 0u) {
    out_thresh = s_out_thresh;
    out_lse = s_out_lse;
  } else {
    out_thresh = kMaskNeedColdKey;
    out_lse = -INFINITY;
  }
}

__device__ __forceinline__ void refine_fp32_low16_topk_mask(
    const void* row_ptr,
    int32_t V,
    uint32_t prefix16,
    uint32_t rem_k,
    bool need_exp,
    const MaskRowState& st,
    uint32_t tmp_cnt[256],
    float tmp_exp[256],
    uint32_t tmp_min[256],
    uint32_t tmp_max[256],
    uint32_t& out_tk_key,
    double& out_kept_exp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  __shared__ uint32_t s_c2, s_rem3, s_done, s_tk;
  __shared__ double s_kept;

  tmp_cnt[tid] = 0u;
  tmp_min[tid] = 0xFFFFFFFFu;
  tmp_max[tid] = 0u;
  if (need_exp) tmp_exp[tid] = 0.0f;
  __syncthreads();

  mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if ((key & 0xFFFF0000u) == prefix16) {
      const uint32_t c2 = (key >> 8) & 0xFFu;
      atomicAdd(&tmp_cnt[c2], 1u);
      atomicMin(&tmp_min[c2], key);
      atomicMax(&tmp_max[c2], key);
      if (need_exp) {
        const float w = mask_exp_weight_f32(
            ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp[c2], w);
      }
    }
  });
  __syncthreads();

  if (tid == 0) {
    uint32_t suffix = 0u, c2_k = 0u, rem3 = 0u;
    double kept = 0.0;
    for (int32_t b = 255; b >= 0; --b) {
      const uint32_t cnt = tmp_cnt[b];
      if (suffix + cnt >= rem_k) {
        c2_k = static_cast<uint32_t>(b);
        rem3 = rem_k - suffix;
        break;
      }
      suffix += cnt;
      if (need_exp) kept += static_cast<double>(tmp_exp[b]);
    }
    s_c2 = c2_k;
    s_rem3 = rem3;
    if (tmp_cnt[c2_k] == 1u || tmp_min[c2_k] == tmp_max[c2_k] || rem3 == tmp_cnt[c2_k]) {
      s_done = 1u;
      s_tk = tmp_min[c2_k];
      s_kept = need_exp ? (kept + static_cast<double>(tmp_exp[c2_k])) : 0.0;
    } else {
      s_done = 0u;
      s_kept = kept;
    }
  }
  __syncthreads();

  if (s_done != 0u) {
    out_tk_key = s_tk;
    out_kept_exp = s_kept;
    return;
  }

  const uint32_t prefix24 = prefix16 | (s_c2 << 8);
  tmp_cnt[tid] = 0u;
  if (need_exp) tmp_exp[tid] = 0.0f;
  __syncthreads();

  mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if ((key & 0xFFFFFF00u) == prefix24) {
      const uint32_t c3 = key & 0xFFu;
      atomicAdd(&tmp_cnt[c3], 1u);
      if (need_exp) {
        const float w = mask_exp_weight_f32(
            ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&tmp_exp[c3], w);
      }
    }
  });
  __syncthreads();

  if (tid == 0) {
    uint32_t suffix = 0u, c3_k = 0u;
    double kept = s_kept;
    const uint32_t rem3 = s_rem3;
    for (int32_t b = 255; b >= 0; --b) {
      if (need_exp) kept += static_cast<double>(tmp_exp[b]);
      suffix += tmp_cnt[b];
      if (suffix >= rem3) {
        c3_k = static_cast<uint32_t>(b);
        break;
      }
    }
    s_tk = prefix24 | c3_k;
    s_kept = kept;
  }
  __syncthreads();
  out_tk_key = s_tk;
  out_kept_exp = s_kept;
}

__device__ __forceinline__ void refine_fp32_low16_topp_mask(
    const void* row_ptr,
    int32_t V,
    uint32_t prefix16,
    uint32_t t_k_key,
    double rem_mass,
    const MaskRowState& st,
    uint32_t tmp_cnt[256],
    float tmp_exp[256],
    uint32_t tmp_min[256],
    uint32_t tmp_max[256],
    uint32_t& out_tp_key,
    double& out_kept_in_c1p) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;

  __shared__ uint32_t s_c2, s_done, s_tp;
  __shared__ double s_rem3, s_acc2, s_kept;

  tmp_cnt[tid] = 0u;
  tmp_exp[tid] = 0.0f;
  tmp_min[tid] = 0xFFFFFFFFu;
  tmp_max[tid] = 0u;
  __syncthreads();

  mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key && (key & 0xFFFF0000u) == prefix16) {
      const uint32_t c2 = (key >> 8) & 0xFFu;
      atomicAdd(&tmp_cnt[c2], 1u);
      atomicMin(&tmp_min[c2], key);
      atomicMax(&tmp_max[c2], key);
      const float w = mask_exp_weight_f32(
          ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      if (w > 0.0f) atomicAdd(&tmp_exp[c2], w);
    }
  });
  __syncthreads();

  if (tid == 0) {
    double acc = 0.0, chosen_w = 0.0;
    const uint32_t c2_p = static_cast<uint32_t>(find_cum_mass_bin(
        255, 0, 255, rem_mass, 0.0,
        [&](int32_t b) { return static_cast<double>(tmp_exp[b]); }, acc, chosen_w));
    s_c2 = c2_p;
    s_acc2 = acc;
    s_rem3 = rem_mass - acc;
    if (tmp_cnt[c2_p] == 1u || tmp_min[c2_p] == tmp_max[c2_p]) {
      s_done = 1u;
      s_tp = (tmp_cnt[c2_p] > 0u) ? tmp_min[c2_p] : t_k_key;
      s_kept = acc + chosen_w;
    } else {
      s_done = 0u;
    }
  }
  __syncthreads();

  if (s_done != 0u) {
    out_tp_key = s_tp;
    out_kept_in_c1p = s_kept;
    return;
  }

  const uint32_t prefix24 = prefix16 | (s_c2 << 8);
  tmp_exp[tid] = 0.0f;
  __syncthreads();

  mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key >= t_k_key && (key & 0xFFFFFF00u) == prefix24) {
      const uint32_t c3 = key & 0xFFu;
      const float w = mask_exp_weight_f32(
          ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      if (w > 0.0f) atomicAdd(&tmp_exp[c3], w);
    }
  });
  __syncthreads();

  if (tid == 0) {
    double acc_before = 0.0, chosen_w = 0.0;
    const int32_t chosen = find_cum_mass_bin(
        255, 0, 255, s_rem3, 0.0,
        [&](int32_t b) { return static_cast<double>(tmp_exp[b]); }, acc_before, chosen_w);
    s_tp = prefix24 | static_cast<uint32_t>(chosen);
    s_kept = s_acc2 + acc_before + chosen_w;
  }
  __syncthreads();
  out_tp_key = s_tp;
  out_kept_in_c1p = s_kept;
}

template <bool kNeedLse>
__device__ __forceinline__ void solve_row_mask_fp32(
    const void* row_ptr,
    int32_t V,
    const MaskRowConfig& cfg,
    MaskSmemFp32& sm,
    uint32_t& out_thresh,
    float& out_lse) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t copy_id = tid & (kMaskHistCopies - 1);

  uint32_t* flat = &sm.hist_16[0][0];
#pragma unroll
  for (int32_t i = tid; i < 256 * kMaskHistCopies; i += kBlockThreads) {
    flat[i] = 0u;
  }
  __syncthreads();

  uint32_t local_max = kMaskNegInfKey<false>;
  mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
    if (key > kMaskNegInfKey<false>) {
      if (key > local_max) local_max = key;
      atomicAdd(&sm.hist_16[key >> 24][copy_id], 1u);
    }
  });
  __syncthreads();

  {
    uint32_t sum = 0u;
#pragma unroll
    for (int32_t c = 0; c < kMaskHistCopies; ++c) sum += sm.hist_16[tid][c];
    sm.coarse_cnt[tid] = sum;
  }
  const uint32_t row_max_key = block_max_u32(local_max, sm.warp_u32);
  analyze_mask_coarse<false, kNeedLse>(sm.coarse_cnt, row_max_key, cfg, sm.st);

  if (sm.st.mode != kMaskModeNeedPass2) {
    out_thresh = sm.st.final_thresh;
    out_lse = finalize_writeonly_lse<false, kNeedLse>(
        row_ptr, V, cfg, sm.st, sm.warp_u32, sm.warp_m, sm.warp_s);
    return;
  }

  // Pass 2: Fine histograms + zero-atomic tail_exp
  const MaskRowState& st = sm.st;
  const uint32_t num_slots = st.num_fine_slots;
  const bool want_exp = (st.p_active != 0u) || kNeedLse;
  for (uint32_t s = 0u; s < num_slots; ++s) {
    sm.fine_cnt[s][tid] = 0u;
    sm.fine_min[s][tid] = 0xFFFFFFFFu;
    sm.fine_max[s][tid] = 0u;
    if (want_exp) sm.fine_exp[s][tid] = 0.0f;
  }
  __syncthreads();

  const bool do_scale = (st.do_scale != 0u);
  const bool use_inv = (st.use_inv != 0u);
  const float inv_temp = st.inv_temp;
  const float temp = st.temp;
  const float max_scaled = st.max_scaled;
  float reg_tail_exp = 0.0f;

  auto process2 = [&](uint32_t key) {
    if (key > kMaskNegInfKey<false>) {
      const uint8_t slot = st.bucket_to_slot[key >> 24];
      if (slot < 8u) {
        const uint32_t c1 = (key >> 16) & 0xFFu;
        atomicAdd(&sm.fine_cnt[slot][c1], 1u);
        atomicMin(&sm.fine_min[slot][c1], key);
        atomicMax(&sm.fine_max[slot][c1], key);
        if (want_exp) {
          const float w = mask_exp_weight_f32(
              ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
          if (w > 0.0f) atomicAdd(&sm.fine_exp[slot][c1], w);
        }
      } else if (want_exp && slot == kMaskSlotTailExp) {
        reg_tail_exp += mask_exp_weight_f32(
            ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
      }
    }
  };
  if (st.k_trunc != 0u) {
    mask_scan_ordered<false, true>(row_ptr, V, st.lo_bound_f32, process2);
  } else {
    mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, process2);
  }
  __syncthreads();
  const double tail_exp = want_exp ? block_sum_f32_to_f64(reg_tail_exp, sm.warp_f64) : 0.0;

  __shared__ uint32_t s_c1_k, s_rem_k2, s_split_c1k, s_tk_key, s_branch;
  __shared__ uint32_t s_c0_p, s_c1_p, s_tp_fast, s_final_thresh;
  __shared__ double s_final_sumexp, s_target_mass, s_cum_above_c0p;
  __shared__ double s_sum_top, s_acc_above_c1p, s_rem_mass2, s_kept_c1k;

  if (tid == 0) {
    s_split_c1k = 0u;
    s_c1_k = 0u;
    s_rem_k2 = 0u;
    s_kept_c1k = 0.0;
    if (st.k_trunc != 0u) {
      uint32_t rem2 = 0u;
      const uint32_t c1_k = find_topk_bin_desc(sm.fine_cnt[0], 255, st.rem_k, rem2);
      s_c1_k = c1_k;
      s_rem_k2 = rem2;
      if (sm.fine_cnt[0][c1_k] == 1u || sm.fine_min[0][c1_k] == sm.fine_max[0][c1_k] ||
          rem2 == sm.fine_cnt[0][c1_k]) {
        s_tk_key = sm.fine_min[0][c1_k];
      } else {
        s_split_c1k = 1u;
      }
    } else {
      s_tk_key = kMaskMinFiniteKey<false>;
    }
  }
  __syncthreads();

  if (s_split_c1k != 0u) {
    uint32_t tk_refined = kMaskMinFiniteKey<false>;
    double kept_exp = 0.0;
    refine_fp32_low16_topk_mask(
        row_ptr, V, (st.c0_k << 24) | (s_c1_k << 16), s_rem_k2, want_exp, st,
        sm.tmp_cnt, sm.tmp_exp, sm.tmp_min, sm.tmp_max, tk_refined, kept_exp);
    if (tid == 0) {
      s_tk_key = tk_refined;
      s_kept_c1k = kept_exp;
    }
    __syncthreads();
  }

  const uint32_t t_k_key = s_tk_key;
  if (!want_exp) {
    out_thresh = t_k_key;
    out_lse = -INFINITY;
    return;
  }

  sm.coarse_exp[tid] = 0.0;
  __syncthreads();

  const uint32_t c1_k_val = s_c1_k;
  const bool split_c1k = (s_split_c1k != 0u);
  const uint32_t wid = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);
  for (uint32_t s = wid; s < num_slots; s += static_cast<uint32_t>(kNumWarps)) {
    const uint32_t c0 = static_cast<uint32_t>(st.slot_to_bucket[s]);
    const uint32_t c1_min = (st.k_trunc != 0u && c0 == st.c0_k) ? c1_k_val : 0u;
    double local_sum = 0.0;
#pragma unroll
    for (uint32_t c1 = lane; c1 < 256u; c1 += 32u) {
      if (c1 >= c1_min) {
        local_sum += (split_c1k && s == 0u && c1 == c1_k_val)
            ? s_kept_c1k
            : static_cast<double>(sm.fine_exp[s][c1]);
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
    }
    if (lane == 0u) sm.coarse_exp[c0] = local_sum;
  }
  __syncthreads();

  if (tid == 0) {
    select_coarse_topp_branch<false>(
        sm.coarse_exp, st, t_k_key, tail_exp,
        s_branch, s_c0_p, s_final_thresh, s_final_sumexp, s_target_mass, s_cum_above_c0p, s_sum_top);
  }
  __syncthreads();

  if (s_branch == 0u) {
    out_thresh = s_final_thresh;
    out_lse = lse_from_max_and_sumexp(max_scaled, s_final_sumexp);
    return;
  }

  uint32_t c0_p = s_c0_p;
  double cum_above_c0p = s_cum_above_c0p;
  if (s_branch == 2u) {
    double tail_acc = 0.0;
    find_mask_tail_coarse_bucket<false>(
        row_ptr, V, t_k_key, s_target_mass - s_sum_top, st, sm.tmp_exp, sm.s_u32, sm.s_f64, c0_p, tail_acc);
    cum_above_c0p = s_sum_top + tail_acc;
  }

  const uint8_t slot_p = st.bucket_to_slot[c0_p];
  const bool in_slots = (slot_p < num_slots);
  if (!in_slots) {
    sm.tmp_cnt[tid] = 0u;
    sm.tmp_exp[tid] = 0.0f;
    sm.tmp_min[tid] = 0xFFFFFFFFu;
    sm.tmp_max[tid] = 0u;
    __syncthreads();
    mask_scan_ordered<false, false>(row_ptr, V, -INFINITY, [&](uint32_t key) {
      if (key >= t_k_key && (key >> 24) == c0_p) {
        const uint32_t c1 = (key >> 16) & 0xFFu;
        atomicAdd(&sm.tmp_cnt[c1], 1u);
        atomicMin(&sm.tmp_min[c1], key);
        atomicMax(&sm.tmp_max[c1], key);
        const float w = mask_exp_weight_f32(
            ordered_to_f32<false>(key), do_scale, use_inv, inv_temp, temp, max_scaled);
        if (w > 0.0f) atomicAdd(&sm.tmp_exp[c1], w);
      }
    });
    __syncthreads();
  }

  if (tid == 0) {
    const uint32_t* cnt_p = in_slots ? sm.fine_cnt[slot_p] : sm.tmp_cnt;
    const uint32_t* min_p = in_slots ? sm.fine_min[slot_p] : sm.tmp_min;
    const uint32_t* max_p = in_slots ? sm.fine_max[slot_p] : sm.tmp_max;
    const int32_t c1_lo = (st.k_trunc != 0u && c0_p == st.c0_k)
        ? static_cast<int32_t>(c1_k_val)
        : 0;
    double acc = cum_above_c0p, chosen_we = 0.0;
    const uint32_t c1_p = static_cast<uint32_t>(find_cum_mass_bin(
        255, c1_lo, 255, s_target_mass, cum_above_c0p,
        [&](int32_t c1) {
          if (!in_slots) return static_cast<double>(sm.tmp_exp[c1]);
          return (split_c1k && slot_p == 0u && c1 == static_cast<int32_t>(c1_k_val))
              ? s_kept_c1k
              : static_cast<double>(sm.fine_exp[slot_p][c1]);
        },
        acc, chosen_we));
    s_c1_p = c1_p;
    s_acc_above_c1p = acc;
    s_rem_mass2 = s_target_mass - acc;
    const bool hit_split_k = (split_c1k && c0_p == st.c0_k && c1_p == c1_k_val);
    if (!hit_split_k && (cnt_p[c1_p] == 1u || min_p[c1_p] == max_p[c1_p])) {
      s_tp_fast = 1u;
      const uint32_t tp = (cnt_p[c1_p] > 0u) ? min_p[c1_p] : t_k_key;
      s_final_thresh = (t_k_key > tp) ? t_k_key : tp;
      s_final_sumexp = acc + chosen_we;
    } else {
      s_tp_fast = 0u;
    }
  }
  __syncthreads();

  if (s_tp_fast != 0u) {
    out_thresh = s_final_thresh;
    out_lse = lse_from_max_and_sumexp(max_scaled, s_final_sumexp);
    return;
  }

  uint32_t tp_refined = t_k_key;
  double kept_in_c1p = 0.0;
  refine_fp32_low16_topp_mask(
      row_ptr, V, (c0_p << 24) | (s_c1_p << 16), t_k_key, s_rem_mass2,
      st, sm.tmp_cnt, sm.tmp_exp, sm.tmp_min, sm.tmp_max, tp_refined, kept_in_c1p);
  out_thresh = (t_k_key > tp_refined) ? t_k_key : tp_refined;
  out_lse = lse_from_max_and_sumexp(max_scaled, s_acc_above_c1p + kept_in_c1p);
}

// Unified hot BF16 mask kernel (`kIsBonus=false`: Stage 1 draft steps; `kIsBonus=true`: bonus step).
template <bool kIsBonus>
__global__ void __launch_bounds__(kMaskBf16Threads, 2)
dspark_rej_logits_mask_bf16_hot_kernel(LogitsRejectParams p) {
  pdl_wait();
  extern __shared__ __align__(64) uint8_t raw_smem[];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t kb = load_row_kb(p.num_draft, p.has_num_draft, b, p.K_max);
  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;

  int32_t step = 0;
  int64_t slot = 0;
  if constexpr (kIsBonus) {
    if (p.out_accepted[b] != kb || !(temp > 0.0f)) {
      pdl_launch_dependents();
      return;
    }
    step = kb;
  } else {
    step = static_cast<int32_t>(blockIdx.y);
    if (step >= kb) {
      pdl_launch_dependents();
      return;
    }
    slot = static_cast<int64_t>(b) * p.K_max + step;
    if (!(temp > 0.0f)) {
      if (tid == 0) p.ws_t_thresh[slot] = kMaskNeedGreedyKey;
      pdl_launch_dependents();
      return;
    }
  }

  const MaskRowConfig cfg = load_mask_row_config(p, b, temp);
  if (!cfg.k_active && !cfg.p_active) {
    if (tid == 0) {
      if constexpr (kIsBonus) {
        p.ws_bonus_thresh[b] = kMaskMinFiniteKey<true>;
      } else {
        p.ws_t_thresh[slot] = kMaskNeedUnmaskedKey;
      }
    }
    pdl_launch_dependents();
    return;
  }

  const void* t_row = offset_row_ptr<true>(
      p.target_logits, static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(step) * p.tl_s1);
  auto& sm = *reinterpret_cast<MaskSmemBf16Hot*>(raw_smem);
  uint32_t final_thresh = kMaskMinFiniteKey<true>;
  float t_lse = -INFINITY;
  solve_row_mask_bf16_fast<!kIsBonus>(t_row, p.V, cfg, sm, final_thresh, t_lse);
  if (tid == 0) {
    if constexpr (kIsBonus) {
      p.ws_bonus_thresh[b] = final_thresh;
    } else {
      p.ws_t_thresh[slot] = final_thresh;
      p.ws_t_lse[slot] = t_lse;
    }
  }
  pdl_launch_dependents();
}

// Unified cold BF16 mask kernel: early-exits when hot 1-pass finished; handles out-of-range Pass 2
// plus mixed-batch greedy/unmasked rows (100% CUDA Graph safe).
template <bool kIsBonus>
__global__ void __launch_bounds__(kBlockThreads, 2)
dspark_rej_logits_mask_bf16_cold_kernel(LogitsRejectParams p) {
  pdl_wait();
  extern __shared__ __align__(64) uint8_t raw_smem[];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t kb = load_row_kb(p.num_draft, p.has_num_draft, b, p.K_max);

  int32_t step = 0;
  int64_t slot = 0;
  uint32_t th = kMaskNeedColdKey;
  if constexpr (kIsBonus) {
    const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;
    if (p.out_accepted[b] != kb || !(temp > 0.0f) || p.ws_bonus_thresh[b] != kMaskNeedColdKey) {
      pdl_launch_dependents();
      return;
    }
    step = kb;
  } else {
    step = static_cast<int32_t>(blockIdx.y);
    if (step >= kb) {
      pdl_launch_dependents();
      return;
    }
    slot = static_cast<int64_t>(b) * p.K_max + step;
    th = p.ws_t_thresh[slot];
    if (th < kMaskNeedUnmaskedKey || th > kMaskNeedColdKey) {
      pdl_launch_dependents();
      return;
    }
  }

  const void* t_row = offset_row_ptr<true>(
      p.target_logits, static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(step) * p.tl_s1);
  auto& sm = *reinterpret_cast<MaskSmemBf16Cold*>(raw_smem);

  if constexpr (!kIsBonus) {
    if (th == kMaskNeedGreedyKey) {
      const uint64_t cta_best = block_max_u64(scan_row_greedy_argmax<true>(t_row, 0, p.V), sm.warp_u64);
      if (tid == 0) p.ws_argmax[slot] = cta_best;
      pdl_launch_dependents();
      return;
    }
    if (th == kMaskNeedUnmaskedKey) {
      const float temp = p.temperatures[b];
      const bool do_div = (p.apply_temperature != 0u) && (temp != 1.0f);
      OnlineSoftmax t_st = block_reduce_softmax(
          scan_row_softmax<true>(t_row, 0, p.V, do_div, temp), sm.warp_m, sm.warp_s);
      if (tid == 0) {
        p.ws_t_thresh[slot] = kMaskMinFiniteKey<true>;
        p.ws_t_lse[slot] = lse_from_online_softmax(t_st);
      }
      pdl_launch_dependents();
      return;
    }
  }

  const MaskRowConfig cfg = load_mask_row_config(p, b, p.temperatures[b]);
  uint32_t final_thresh = kMaskMinFiniteKey<true>;
  float t_lse = -INFINITY;
  solve_row_mask_bf16_cold_256<!kIsBonus>(t_row, p.V, cfg, sm, final_thresh, t_lse);
  if (tid == 0) {
    if constexpr (kIsBonus) {
      p.ws_bonus_thresh[b] = final_thresh;
    } else {
      p.ws_t_thresh[slot] = final_thresh;
      p.ws_t_lse[slot] = t_lse;
    }
  }
  pdl_launch_dependents();
}

// Unified FP32 mask kernel (`kIsBonus=false`: Stage 1 draft steps; `kIsBonus=true`: bonus step).
template <bool kIsBonus>
__global__ void __launch_bounds__(kBlockThreads, 2)
dspark_rej_logits_mask_fp32_kernel(LogitsRejectParams p) {
  pdl_wait();
  extern __shared__ __align__(64) uint8_t raw_smem[];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t kb = load_row_kb(p.num_draft, p.has_num_draft, b, p.K_max);
  const float temp = (p.has_temperatures != 0u) ? p.temperatures[b] : 0.0f;

  int32_t step = 0;
  int64_t slot = 0;
  if constexpr (kIsBonus) {
    if (p.out_accepted[b] != kb || !(temp > 0.0f)) {
      pdl_launch_dependents();
      return;
    }
    step = kb;
  } else {
    step = static_cast<int32_t>(blockIdx.y);
    if (step >= kb) {
      pdl_launch_dependents();
      return;
    }
    slot = static_cast<int64_t>(b) * p.K_max + step;
  }

  const void* t_row = offset_row_ptr<false>(
      p.target_logits, static_cast<int64_t>(b) * p.tl_s0 + static_cast<int64_t>(step) * p.tl_s1);

  if constexpr (!kIsBonus) {
    if (!(temp > 0.0f)) {
      const uint64_t cta_best = block_max_u64(
          scan_row_greedy_argmax<false>(t_row, 0, p.V), reinterpret_cast<uint64_t*>(raw_smem));
      if (tid == 0) p.ws_argmax[slot] = cta_best;
      pdl_launch_dependents();
      return;
    }
  }

  const MaskRowConfig cfg = load_mask_row_config(p, b, temp);
  if (!cfg.k_active && !cfg.p_active) {
    if constexpr (kIsBonus) {
      if (tid == 0) p.ws_bonus_thresh[b] = kMaskMinFiniteKey<false>;
    } else {
      float* smem_m = reinterpret_cast<float*>(raw_smem);
      OnlineSoftmax t_st = block_reduce_softmax(
          scan_row_softmax<false>(t_row, 0, p.V, cfg.do_scale, temp), smem_m, smem_m + kNumWarps);
      if (tid == 0) {
        p.ws_t_thresh[slot] = kMaskMinFiniteKey<false>;
        p.ws_t_lse[slot] = lse_from_online_softmax(t_st);
      }
    }
    pdl_launch_dependents();
    return;
  }

  auto& sm = *reinterpret_cast<MaskSmemFp32*>(raw_smem);
  uint32_t final_thresh = kMaskMinFiniteKey<false>;
  float t_lse = -INFINITY;
  solve_row_mask_fp32<!kIsBonus>(t_row, p.V, cfg, sm, final_thresh, t_lse);
  if (tid == 0) {
    if constexpr (kIsBonus) {
      p.ws_bonus_thresh[b] = final_thresh;
    } else {
      p.ws_t_thresh[slot] = final_thresh;
      p.ws_t_lse[slot] = t_lse;
    }
  }
  pdl_launch_dependents();
}
