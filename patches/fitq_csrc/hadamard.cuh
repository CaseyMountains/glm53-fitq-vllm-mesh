#pragma once

#include "common.cuh"
#include <cmath>
#include <cstdint>

namespace fitq {

__device__ __host__ __forceinline__ float inv_sqrt_pow2(int b) {
  switch (b) {
    case 1:
      return 1.0f;
    case 2:
      return 0.7071067690849304f;  // float(1/sqrt(2))
    case 4:
      return 0.5f;
    case 8:
      return 0.3535533845424652f;  // float(1/sqrt(8))
    case 16:
      return 0.25f;
    case 32:
      return 0.1767766922712326f;  // float(1/sqrt(32))
    case 64:
      return 0.125f;
    case 128:
      return 0.0883883461356163f;  // float(1/sqrt(128))
    case 256:
      return 0.0625f;
    case 512:
      return 0.04419417306780815f;
    case 1024:
      return 0.03125f;
    case 2048:
      return 0.022097086533904076f;
    case 4096:
      return 0.015625f;
    default:
      return 1.0f / sqrtf(static_cast<float>(b));
  }
}

__device__ __host__ __forceinline__ float apply_sign_bit(
    float val, const uint32_t* signs, int64_t idx) {
  if (signs == nullptr) return val;
  const uint32_t bit = (signs[idx >> 5] >> (idx & 31)) & 1u;
  return bit ? -val : val;
}

#ifdef __CUDACC__
// Warp-level Sylvester FWHT on 4 elements per lane (total 128 elements).
// Supports b in {1, 2, 4, 8, 16, 32, 64, 128}.
__device__ __forceinline__ void hadamard_le128_warp(float (&v)[4], int lane, int b) {
  if (b <= 1) return;

  const int shfl_limit = b < 32 ? b : 32;
  for (int d = 1; d < shfl_limit; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }

  if (b == 64) {
    const float a0 = __fadd_rn(v[0], v[1]);
    const float b0 = __fsub_rn(v[0], v[1]);
    const float a1 = __fadd_rn(v[2], v[3]);
    const float b1 = __fsub_rn(v[2], v[3]);
    v[0] = a0;
    v[1] = b0;
    v[2] = a1;
    v[3] = b1;
  } else if (b == 128) {
#pragma unroll
    for (int d = 1; d < 4; d <<= 1) {
      float next[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float other = v[i ^ d];
        next[i] = (i & d) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = next[i];
    }
  }

  const float scale = inv_sqrt_pow2(b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __fmul_rn(v[i], scale);
  }
}

// CTA-level Sylvester FWHT in-place on shared memory s_blk[0 .. b - 1].
// Must be called by 256 threads (blockDim.x == 256) for b in {256, 512, 1024, 2048, 4096}.
// Templated on compile-time kB so v[kB >> 8] stays in registers with zero local stack spills.
template <int kB>
__device__ __forceinline__ float hadamard_cta_256_max(float* s_blk, int tid) {
  constexpr int E = kB >> 8;  // 1, 2, 4, 8, or 16
  float v[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    v[e] = s_blk[tid + 256 * e];
  }

  // Stages d = 1, 2, 4, 8, 16 in registers via warp shuffle
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const bool upper = (tid & d) != 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float other = __shfl_xor_sync(0xffffffffu, v[e], d);
      v[e] = upper ? __fsub_rn(other, v[e]) : __fadd_rn(v[e], other);
    }
  }

  // Stages d = 32, 64, 128 across warps via shared memory
#pragma unroll
  for (int d = 32; d < 256; d <<= 1) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      s_blk[tid + 256 * e] = v[e];
    }
    __syncthreads();
    const int partner = tid ^ d;
    const bool upper = (tid & d) != 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float other = s_blk[partner + 256 * e];
      v[e] = upper ? __fsub_rn(other, v[e]) : __fadd_rn(v[e], other);
    }
    __syncthreads();
  }

  // Stages d = 256 .. kB/2 in registers across compile-time constant E (zero stack spills)
#pragma unroll
  for (int d_e = 1; d_e < E; d_e <<= 1) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if ((e & d_e) == 0) {
        const float a = v[e];
        const float b_val = v[e ^ d_e];
        v[e] = __fadd_rn(a, b_val);
        v[e ^ d_e] = __fsub_rn(a, b_val);
      }
    }
  }

  const float scale = inv_sqrt_pow2(kB);
  float local_max = 0.0f;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const float out_v = __fmul_rn(v[e], scale);
    s_blk[tid + 256 * e] = out_v;
    local_max = fmaxf(local_max, fabsf(out_v));
  }
  __syncthreads();
  return local_max;
}

__device__ __forceinline__ float hadamard_cta_256_with_max(float* s_blk, int b, int tid) {
  switch (b) {
    case 256:
      return hadamard_cta_256_max<256>(s_blk, tid);
    case 512:
      return hadamard_cta_256_max<512>(s_blk, tid);
    case 1024:
      return hadamard_cta_256_max<1024>(s_blk, tid);
    case 2048:
      return hadamard_cta_256_max<2048>(s_blk, tid);
    default:
      return hadamard_cta_256_max<4096>(s_blk, tid);
  }
}

__device__ __forceinline__ void hadamard_cta_256(float* s_blk, int b, int tid) {
  (void)hadamard_cta_256_with_max(s_blk, b, tid);
}
#endif

}  // namespace fitq
