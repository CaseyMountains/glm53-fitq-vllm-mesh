#pragma once

#include "common.cuh"
#include "hadamard.cuh"
#include <cstdint>
#include <type_traits>

namespace fitq {

// Overflow-safe FITQ A8 epilogue (FORMAT.md §9.3, pure FP32 for SM80 throughput & lower register pressure)
__device__ __host__ __forceinline__ float fitq_a8_epilogue_val(
    int32_t acc, int32_t sum_a, int c256, float amax, float unit, float s_row_f32,
    int code_id) {
  const float row_scale = (amax * (1.0f / 127.0f)) * unit * s_row_f32;
  if (code_id == kPlain8) {
    const int64_t diff =
        static_cast<int64_t>(acc) - 128LL * static_cast<int64_t>(sum_a);
    return static_cast<float>(diff) * row_scale;
  } else {
    const int64_t diff =
        256LL * static_cast<int64_t>(acc) -
        static_cast<int64_t>(c256) * static_cast<int64_t>(sum_a);
    return static_cast<float>(diff) * (row_scale * (1.0f / 256.0f));
  }
}

#ifdef __CUDACC__
// Apply R_out^-1 (had_{rot_out} FIRST, then out_signs) to up to 128 output columns
// staged in s_out[row][0..127], and store BF16/FP32 to out (with arbitrary out_row_stride).
// Must be called by a full CTA of `nwarps * 32` threads after __syncthreads().
template <typename OutT, int kOutSmemStride>
__device__ __forceinline__ void epilogue_rot_out_and_store_strided(
    const float* s_out, int valid_rows, int n0, int N, int rot_out,
    const uint32_t* out_signs, OutT* out, int64_t out_row_base,
    int64_t out_row_stride, int tid, int nwarps) {
  const int warp = tid >> 5;
  const int lane = tid & 31;

  uint32_t sign_words[4] = {0u, 0u, 0u, 0u};
  if (out_signs != nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col_glob = n0 + lane + 32 * i;
      if (col_glob < N) {
        sign_words[i] = (__ldg(&out_signs[col_glob >> 5]) >> (col_glob & 31)) & 1u;
      }
    }
  }

  for (int r = warp; r < valid_rows; r += nwarps) {
    const float* row_ptr = s_out + r * kOutSmemStride;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col_local = lane + 32 * i;
      v[i] = (n0 + col_local < N) ? row_ptr[col_local] : 0.0f;
    }

    if (rot_out > 1) {
      hadamard_le128_warp(v, lane, rot_out);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col_glob = n0 + lane + 32 * i;
      if (col_glob < N) {
        const float signed_v = sign_words[i] ? -v[i] : v[i];
        store_bf16_or_f32(&out[(out_row_base + r) * out_row_stride + col_glob], signed_v);
      }
    }
  }
}

template <typename OutT, int kOutSmemStride>
__device__ __forceinline__ void epilogue_rot_out_and_store(
    const float* s_out, int valid_rows, int n0, int N, int rot_out,
    const uint32_t* out_signs, OutT* out, int64_t out_row_base, int tid,
    int nwarps) {
  epilogue_rot_out_and_store_strided<OutT, kOutSmemStride>(
      s_out, valid_rows, n0, N, rot_out, out_signs, out, out_row_base,
      static_cast<int64_t>(N), tid, nwarps);
}
#endif

}  // namespace fitq
