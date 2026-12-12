#pragma once

#include "common.cuh"
#include <cstdint>

namespace fitq {

// FORMAT.md §6.2-6.3 constants
__device__ __host__ __forceinline__ uint32_t syav_k(int phase) {
  static constexpr uint32_t kSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  return kSyavK[phase & 3];
}

__device__ __host__ __forceinline__ uint32_t fitq_k0(int phase) {
  static constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  return kK0[phase & 3];
}

__device__ __host__ __forceinline__ uint32_t fitq_k1(int phase) {
  static constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  return kK1[phase & 3];
}

__device__ __host__ __forceinline__ uint32_t funnel_left(uint32_t lo, uint32_t hi, int shift) {
#ifdef __CUDA_ARCH__
  return __funnelshift_l(lo, hi, static_cast<unsigned int>(shift));
#else
  const int s = shift & 31;
  if (s == 0) return hi;
  return (hi << s) | (lo >> (32 - s));
#endif
}

// Extract L-bit MSB-first tail-biting window ending just before (t + 1) * k_rate
// from coarse words w[0 .. W_c - 1] with total ring length B_c bits.
// Supports both full 256-value tiles (B_c == 32 * W_c) and packedrow tail rings
// (B_c == 32 * W_c - 16).
__device__ __host__ __forceinline__ uint32_t extract_window_ring(
    const uint32_t* w, int t, int n_steps, int k_rate, int L, int W_c) {
  const int B_c = n_steps * k_rate;
  int s0 = ((t + 1) * k_rate - L) % B_c;
  if (s0 < 0) s0 += B_c;
  const int wi = s0 >> 5;
  const int bo = s0 & 31;

  if (B_c == 32 * W_c) {
    const uint32_t hi = w[wi];
    const uint32_t lo = w[(wi + 1 == W_c) ? 0 : wi + 1];
    return funnel_left(lo, hi, bo) >> (32 - L);
  }

  // General circular extraction handling B_c < 32 * W_c (packedrow tail rings).
  if (s0 + L <= B_c) {
    const uint32_t hi = w[wi];
    const uint32_t lo = (wi + 1 < W_c) ? w[wi + 1] : 0u;
    return funnel_left(lo, hi, bo) >> (32 - L);
  } else {
    const int rem = B_c - s0;  // 1 <= rem < L <= 32
    const int wrap = L - rem;  // 1 <= wrap < L <= 32
    const uint32_t hi = w[wi];
    const uint32_t lo = (wi + 1 < W_c) ? w[wi + 1] : 0u;
    const uint32_t head = funnel_left(lo, hi, bo) >> (32 - rem);
    const uint32_t tail = w[0] >> (32 - wrap);
    return (head << wrap) | tail;
  }
}

// Compile-time specialized O(1) window extraction for a 256-value tile (n_steps = 64, B_c = 32 * W_c).
template <int kCodeId>
__device__ __forceinline__ uint32_t extract_window_tile256(const uint32_t* w, int t) {
  constexpr int kRate =
      (kCodeId == kT2)   ? 8
      : (kCodeId == kT2p5) ? 10
      : (kCodeId == kT3)   ? 12
      : (kCodeId == kT3p5) ? 6
                           : 8;
  constexpr int kL = (kCodeId == kT3p5) ? 24 : 32;
  constexpr int kWc = (64 * kRate) / 32;
  constexpr int kBc = 64 * kRate;

  if constexpr (kRate == 8 && kL == 32) {
    const uint32_t s0 = static_cast<uint32_t>(t - 3) << 3;
    const uint32_t wi = (s0 >> 5) & 15u;
    const uint32_t wn = (wi + 1u) & 15u;
    return __funnelshift_l(w[wn], w[wi], s0 & 31u);
  }

  int s0 = (t + 1) * kRate - kL;
  if (s0 < 0) s0 += kBc;
  const int wi = s0 >> 5;
  const int bo = s0 & 31;
  const uint32_t hi = w[wi];
  const uint32_t lo = w[(wi + 1 == kWc) ? 0 : wi + 1];
  return __funnelshift_l(lo, hi, bo) >> (32 - kL);
}

// Planar fine sub-stream extraction (FORMAT.md §6.3)
__device__ __host__ __forceinline__ uint32_t extract_fine_word(
    const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 2) {
    return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  }
  if (f_bits == 4) {
    return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  }
  // f_bits == 3: branchless 24-bit / 8-step extraction (zero warp divergence).
  const int b0 = 3 * (t >> 3);
  const int s = t & 7;
  const bool split = (s >= 6);
  const int o0 = split ? (s - 6) : (s >> 1);
  const int o1 = split ? (s - 5) : o0;
  const int sh0 = split ? s : ((s & 1) * 3);
  const int sh1 = split ? (s - 2) : 0;
  const uint32_t w0 = wf[b0 + o0];
  const uint32_t w1 = split ? wf[b0 + o1] : 0u;
  const uint32_t m0 =
      !split ? 0x07070707u : ((s == 6) ? 0x03030303u : 0x01010101u);
  const uint32_t m1 =
      !split ? 0u : ((s == 6) ? 0x04040404u : 0x06060606u);
  return ((w0 >> sh0) & m0) | ((w1 >> sh1) & m1);
}

// Decode 4-byte step word r_t at step t in a ring of n_steps steps.
__device__ __host__ __forceinline__ uint32_t decode_ring_step(
    const uint32_t* w, int t, int n_steps, const CodeSpec& spec) {
  const int phase = t & 3;
  if (!spec.is_split) {
    const uint32_t x = extract_window_ring(w, t, n_steps, spec.kS, spec.L, (n_steps * spec.kS + 31) / 32);
    const uint32_t r1 = x * syav_k(phase);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
  const int B_c = n_steps * spec.kS_c;
  const int W_c = (B_c + 31) / 32;
  const uint32_t x = extract_window_ring(w, t, n_steps, spec.kS_c, spec.L, W_c);
  const uint32_t A = x * fitq_k0(phase);
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if (spec.code_id != kT3p5) {
    const uint32_t B = x * fitq_k1(phase);
    c += (B & 0x0F0F0F0Fu);
  }
  const uint32_t f = extract_fine_word(w + W_c, t, spec.f_bits);
  return spec.sc * c + spec.delta * f;
}

// Fast template specialization for 256-value 16x16 tiles (used in MMA/dp4a inner loops).
template <int kCodeId>
__device__ __forceinline__ uint32_t decode_tile256_step(const uint32_t* w, int t) {
  const int phase = t & 3;
  const uint32_t x = extract_window_tile256<kCodeId>(w, t);
  if constexpr (kCodeId <= kT3) {
    const uint32_t r1 = x * syav_k(phase);
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else if constexpr (kCodeId == kT3p5) {
    const uint32_t A = x * fitq_k0(phase);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t f = extract_fine_word(w + 12, t, 2);
    return c + 4u * f;
  } else if constexpr (kCodeId == kT4) {
    const uint32_t A = x * fitq_k0(phase);
    const uint32_t B = x * fitq_k1(phase);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f = extract_fine_word(w + 16, t, 2);
    return c + 4u * f;
  } else if constexpr (kCodeId == kT5) {
    const uint32_t A = x * fitq_k0(phase);
    const uint32_t B = x * fitq_k1(phase);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f = extract_fine_word(w + 16, t, 3);
    return 4u * c + 7u * f;
  } else {  // kT6
    const uint32_t A = x * fitq_k0(phase);
    const uint32_t B = x * fitq_k1(phase);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f = extract_fine_word(w + 16, t, 4);
    return 4u * c + 3u * f;
  }
}

// Precomputed per-lane decode plan for 256-value 16x16 tiles (t_top = lane, t_bot = 32 + lane).
// Hoists all shift/mask/index arithmetic out of MMA K-loops.
template <int kCodeId>
struct Tile256LanePlan {
  static constexpr int kRate =
      (kCodeId == kT2)     ? 8
      : (kCodeId == kT2p5) ? 10
      : (kCodeId == kT3)   ? 12
      : (kCodeId == kT3p5) ? 6
                           : 8;
  static constexpr int kL = (kCodeId == kT3p5) ? 24 : 32;
  static constexpr int kWc = (64 * kRate) / 32;
  static constexpr int kBc = 64 * kRate;

  int wi_top;
  int wn_top;
  int wi_bot;
  int wn_bot;
  uint32_t bo;
  uint32_t k0;
  uint32_t k1;
  int fo0_top;
  int fo1_top;
  int sh0;
  int sh1;
  uint32_t m0;
  uint32_t m1;
  bool split;

  __device__ __forceinline__ explicit Tile256LanePlan(int lane) {
    const int phase = lane & 3;
    if constexpr (kCodeId <= kT3) {
      k0 = syav_k(phase);
      k1 = 0u;
    } else {
      k0 = fitq_k0(phase);
      k1 = (kCodeId == kT3p5) ? 0u : fitq_k1(phase);
    }

    if constexpr (kRate == 8 && kL == 32) {
      const uint32_t s0 = static_cast<uint32_t>(lane - 3) << 3;
      wi_top = static_cast<int>((s0 >> 5) & 15u);
      wn_top = (wi_top + 1) & 15;
      wi_bot = wi_top ^ 8;
      wn_bot = wn_top ^ 8;
      bo = s0 & 31u;
    } else {
      int s0_t = (lane + 1) * kRate - kL;
      if (s0_t < 0) s0_t += kBc;
      wi_top = s0_t >> 5;
      wn_top = (wi_top + 1 == kWc) ? 0 : (wi_top + 1);
      const int s0_b = (32 + lane + 1) * kRate - kL;
      wi_bot = s0_b >> 5;
      wn_bot = (wi_bot + 1 == kWc) ? 0 : (wi_bot + 1);
      bo = static_cast<uint32_t>(s0_t & 31);
    }

    if constexpr (kCodeId == kT3p5 || kCodeId == kT4) {
      fo0_top = kWc + (lane >> 2);
      fo1_top = fo0_top;
      sh0 = 2 * phase;
      sh1 = 0;
      m0 = 0x03030303u;
      m1 = 0u;
      split = false;
    } else if constexpr (kCodeId == kT5) {
      const int b0 = 16 + 3 * (lane >> 3);
      const int s = lane & 7;
      split = (s >= 6);
      fo0_top = b0 + (split ? (s - 6) : (s >> 1));
      fo1_top = b0 + (split ? (s - 5) : (s >> 1));
      sh0 = split ? s : ((s & 1) * 3);
      sh1 = split ? (s - 2) : 0;
      m0 = !split ? 0x07070707u : ((s == 6) ? 0x03030303u : 0x01010101u);
      m1 = !split ? 0u : ((s == 6) ? 0x04040404u : 0x06060606u);
    } else if constexpr (kCodeId == kT6) {
      fo0_top = 16 + (lane >> 1);
      fo1_top = fo0_top;
      sh0 = 4 * (lane & 1);
      sh1 = 0;
      m0 = 0x0F0F0F0Fu;
      m1 = 0u;
      split = false;
    } else {
      fo0_top = 0;
      fo1_top = 0;
      sh0 = 0;
      sh1 = 0;
      m0 = 0u;
      m1 = 0u;
      split = false;
    }
  }

  template <bool kBot>
  __device__ __forceinline__ uint32_t extract_x(const uint32_t* w) const {
    const uint32_t hi = w[kBot ? wi_bot : wi_top];
    const uint32_t lo = w[kBot ? wn_bot : wn_top];
    const uint32_t v = __funnelshift_l(lo, hi, bo);
    if constexpr (kL < 32) {
      return v >> (32 - kL);
    } else {
      return v;
    }
  }

  template <bool kBot>
  __device__ __forceinline__ uint32_t decode(const uint32_t* w) const {
    const uint32_t x = extract_x<kBot>(w);
    if constexpr (kCodeId <= kT3) {
      const uint32_t r1 = x * k0;
      return (r1 & 0x87878787u) * 0x11u + r1;
    } else if constexpr (kCodeId == kT3p5) {
      const uint32_t A = x * k0;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t f = (w[fo0_top + (kBot ? 8 : 0)] >> sh0) & 0x03030303u;
      return c + (f << 2);
    } else if constexpr (kCodeId == kT4) {
      const uint32_t A = x * k0;
      const uint32_t B = x * k1;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t f = (w[fo0_top + (kBot ? 8 : 0)] >> sh0) & 0x03030303u;
      return c + (f << 2);
    } else if constexpr (kCodeId == kT5) {
      const uint32_t A = x * k0;
      const uint32_t B = x * k1;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      uint32_t f = (w[fo0_top + (kBot ? 12 : 0)] >> sh0) & m0;
      if (split) {
        f |= (w[fo1_top + (kBot ? 12 : 0)] >> sh1) & m1;
      }
      return (c << 2) + 7u * f;
    } else {  // kT6
      const uint32_t A = x * k0;
      const uint32_t B = x * k1;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t f = (w[fo0_top + (kBot ? 16 : 0)] >> sh0) & 0x0F0F0F0Fu;
      return (c << 2) + 3u * f;
    }
  }
};

// Runtime-code_id wrapper for heterogeneous MoE / general paths.
__device__ __forceinline__ uint32_t decode_tile256_step_runtime(
    const uint32_t* w, int t, int code_id) {
  switch (code_id) {
    case kT2:
      return decode_tile256_step<kT2>(w, t);
    case kT2p5:
      return decode_tile256_step<kT2p5>(w, t);
    case kT3:
      return decode_tile256_step<kT3>(w, t);
    case kT3p5:
      return decode_tile256_step<kT3p5>(w, t);
    case kT4:
      return decode_tile256_step<kT4>(w, t);
    case kT5:
      return decode_tile256_step<kT5>(w, t);
    case kT6:
      return decode_tile256_step<kT6>(w, t);
    default:
      return 0u;
  }
}

}  // namespace fitq
