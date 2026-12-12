#include "codec.cuh"
#include "common.cuh"
#include "epilogue.cuh"
#include "hadamard.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace fitq {
namespace {

__device__ __forceinline__ uint32_t smem_u32_v(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_v(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit_v() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_v() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_v(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k64_u4_v(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unified high-occupancy warp-independent MMA m16n8k32 split-K GEMV kernel for M = 1..16.
// Supports t2..t6 and plain8. Each CTA owns 1 N16 tile (16 output columns); 4 warps iterate
// independently along K with 3-stage cp.async (2 stages for plain8) and zero K-loop __syncthreads.
template <int kCodeId, bool kLargeM, bool kDirectStore, typename OutT>
__global__ void __launch_bounds__(128) gemv_mma_n16_splitk_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    int64_t M,
    int64_t N,
    int64_t K,
    int splits,
    int c256,
    float unit,
    int rot_out,
    const uint32_t* __restrict__ out_signs,
    int32_t* __restrict__ partials,
    OutT* __restrict__ out) {
  constexpr int kW =
      (kCodeId == kT2)     ? 16
      : (kCodeId == kT2p5) ? 20
      : (kCodeId == kT3)   ? 24
      : (kCodeId == kT3p5) ? 28
      : (kCodeId == kT4)   ? 32
      : (kCodeId == kT5)   ? 40
      : (kCodeId == kT6)   ? 48
                           : 1;
  constexpr int kMaxRows = kLargeM ? 16 : 8;

  struct PackedSmem {
    uint32_t sW[4][3][2 * kW];
  };
  struct Plain8Smem {
    uint8_t sB[4][2][16][48];
  };
  union SharedGemv {
    typename std::conditional<kCodeId == kPlain8, Plain8Smem, PackedSmem>::type w;
    int32_t s_red[4][kMaxRows][16];
  };
  __shared__ SharedGemv smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int col4 = (lane & 3) * 4;

  const int64_t ni = blockIdx.x;
  const int64_t n0 = ni * 16;
  const int split = blockIdx.y;
  if (n0 >= N) return;

  const int64_t tiles_k = K / 16;
  const int64_t k32_steps = (tiles_k + 1) / 2;
  const int64_t step_begin = (k32_steps * split) / splits;
  const int64_t step_end = (k32_steps * (split + 1)) / splits;

  int32_t acc[2][4] = {};

  if constexpr (kCodeId == kPlain8) {
    const uint8_t* w_u8 = static_cast<const uint8_t*>(weights);
    auto issue_p8 = [&](int64_t step_idx, int stage) {
      const int64_t k0 = step_idx * 32;
      const int r = lane >> 1;
      const int c16 = (lane & 1) * 16;
      const bool valid = (k0 + c16 < K);
      const void* src = valid ? (w_u8 + (n0 + r) * K + k0 + c16) : nullptr;
      cp_async16_v(smem_u32_v(&smem.w.sB[warp][stage][r][c16]), src, valid);
      cp_async_commit_v();
    };

    const int64_t st0 = step_begin + warp;
    if (st0 < step_end) {
      issue_p8(st0, 0);
    }
    for (int64_t st = st0, it = 0; st < step_end; st += 4, ++it) {
      const int stage = static_cast<int>(it & 1);
      if (st + 4 < step_end) {
        issue_p8(st + 4, stage ^ 1);
        cp_async_wait_v<1>();
      } else {
        cp_async_wait_v<0>();
      }
      __syncwarp();

      const int64_t k0 = st * 32;
      const bool has_second = (st * 2 + 1) < tiles_k;

      uint32_t a_frag[4];
      a_frag[0] = (group < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + col4)) : 0u;
      a_frag[2] = (has_second && group < M)
                      ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + 16 + col4))
                      : 0u;
      if constexpr (kLargeM) {
        a_frag[1] = (group + 8 < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + col4)) : 0u;
        a_frag[3] = (has_second && group + 8 < M)
                        ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + 16 + col4))
                        : 0u;
      } else {
        a_frag[1] = 0u;
        a_frag[3] = 0u;
      }

      const uint32_t b0_top = *reinterpret_cast<const uint32_t*>(&smem.w.sB[warp][stage][group][col4]);
      const uint32_t b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&smem.w.sB[warp][stage][group][16 + col4]) : 0u;
      const uint32_t b0_bot = *reinterpret_cast<const uint32_t*>(&smem.w.sB[warp][stage][8 + group][col4]);
      const uint32_t b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&smem.w.sB[warp][stage][8 + group][16 + col4]) : 0u;

      mma_m16n8k32_v(acc[0], a_frag, b0_top, b1_top);
      mma_m16n8k32_v(acc[1], a_frag, b0_bot, b1_bot);
      __syncwarp();
    }
  } else {
    constexpr int kChunksPerTile = kW / 4;
    const uint32_t* w_base = static_cast<const uint32_t*>(weights) + ni * tiles_k * kW;

    auto issue_pk = [&](int64_t step_idx, int stage) {
      const int64_t kt0 = step_idx * 2;
      if (lane < 2 * kChunksPerTile) {
        const int kt_loc = (lane >= kChunksPerTile) ? 1 : 0;
        const int chunk = lane - kt_loc * kChunksPerTile;
        const bool valid = (kt0 + kt_loc < tiles_k);
        const void* src = valid ? reinterpret_cast<const uint4*>(w_base + (kt0 + kt_loc) * kW) + chunk : nullptr;
        cp_async16_v(smem_u32_v(&smem.w.sW[warp][stage][kt_loc * kW + chunk * 4]), src, valid);
      }
      cp_async_commit_v();
    };

    const int64_t st0 = step_begin + warp;
    if (st0 < step_end) {
      issue_pk(st0, 0);
    }
    if (st0 + 4 < step_end) {
      issue_pk(st0 + 4, 1);
    }

    const Tile256LanePlan<kCodeId> plan(lane);
    if constexpr (kCodeId == kT4 && !kLargeM) {
      if (M <= 3) {
        const int tok_r = group >> 1;
        const bool has_tok = tok_r < M;
        const int8_t* xrow_ptr = has_tok ? (a_i8 + tok_r * K) : nullptr;
        const uint32_t sh_x = (group & 1) ? 4u : 0u;
        const uint32_t xor_m = has_tok ? 0x80808080u : 0u;
        const uint32_t ones_x = (group == 6) ? 0x11111111u : 0u;
        const int phase = lane & 3;
        const int fsh = 6 - 2 * phase;
        const int fidx = 16 + (lane >> 2);
        const int fidx_b = 24 + (lane >> 2);
        int32_t acc_u4[4] = {};

        int stage = 0;
        for (int64_t st = st0; st < step_end; st += 4) {
          if (st + 8 < step_end) {
            const int next_stage = (stage + 2 >= 3) ? (stage - 1) : (stage + 2);
            issue_pk(st + 8, next_stage);
            cp_async_wait_v<2>();
          } else if (st + 4 < step_end) {
            cp_async_wait_v<1>();
          } else {
            cp_async_wait_v<0>();
          }
          __syncwarp();

          const int64_t k0 = st * 32;
          const bool has_second = (st * 2 + 1) < tiles_k;
          const uint32_t xs0 = has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + col4)) : 0u;
          const uint32_t v0 = ((xs0 ^ xor_m) >> sh_x) & 0x0F0F0F0Fu;
          const uint32_t bd0 = (v0 * 0x11u) | ones_x;
          uint32_t bd1 = 0u;
          if (has_second) {
            const uint32_t xs1 = has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + 16 + col4)) : 0u;
            const uint32_t v1 = ((xs1 ^ xor_m) >> sh_x) & 0x0F0F0F0Fu;
            bd1 = (v1 * 0x11u) | ones_x;
          }

          const uint32_t* w0 = &smem.w.sW[warp][stage][0];
          const uint32_t* w1 = &smem.w.sW[warp][stage][kW];
          const uint32_t x00 = plan.template extract_x<false>(w0);
          const uint32_t x10 = plan.template extract_x<true>(w0);
          const uint32_t wf00 = w0[fidx];
          const uint32_t wf10 = w0[fidx_b];
          uint32_t aA[4] = {x00 * plan.k0, x10 * plan.k0, 0u, 0u};
          uint32_t aB[4] = {
              ((x00 * plan.k1) & 0x0F0F0F0Fu) | ((wf00 << fsh) & 0xC0C0C0C0u),
              ((x10 * plan.k1) & 0x0F0F0F0Fu) | ((wf10 << fsh) & 0xC0C0C0C0u),
              0u, 0u};
          if (has_second) {
            const uint32_t x01 = plan.template extract_x<false>(w1);
            const uint32_t x11 = plan.template extract_x<true>(w1);
            const uint32_t wf01 = w1[fidx];
            const uint32_t wf11 = w1[fidx_b];
            aA[2] = x01 * plan.k0;
            aA[3] = x11 * plan.k0;
            aB[2] = ((x01 * plan.k1) & 0x0F0F0F0Fu) | ((wf01 << fsh) & 0xC0C0C0C0u);
            aB[3] = ((x11 * plan.k1) & 0x0F0F0F0Fu) | ((wf11 << fsh) & 0xC0C0C0C0u);
          }
          mma_m16n8k64_u4_v(acc_u4, aA, bd0, bd1);
          mma_m16n8k64_u4_v(acc_u4, aB, bd0, bd1);
          __syncwarp();
          stage = (stage == 2) ? 0 : (stage + 1);
        }

        __syncthreads();
        const int32_t o0 = __shfl_sync(0xffffffffu, acc_u4[0], (lane & ~3) | 3);
        const int32_t o1 = __shfl_sync(0xffffffffu, acc_u4[2], (lane & ~3) | 3);
        const int t_slot = lane & 3;
        if (t_slot < M) {
          smem.s_red[warp][t_slot][group] = acc_u4[0] + (acc_u4[1] << 4) - (o0 << 7);
          smem.s_red[warp][t_slot][8 + group] = acc_u4[2] + (acc_u4[3] << 4) - (o1 << 7);
        }
        __syncthreads();

        if constexpr (kDirectStore) {
          const float inv_rot = inv_sqrt_pow2(rot_out);
          const float sr = (lane < 16) ? __half2float(s_row[n0 + lane]) : 0.0f;
          for (int m = warp; m < M; m += 4) {
            float v = 0.0f;
            if (lane < 16) {
              const int32_t acc_total =
                  smem.s_red[0][m][lane] + smem.s_red[1][m][lane] +
                  smem.s_red[2][m][lane] + smem.s_red[3][m][lane];
              const float row_scale = (amax[m] * (1.0f / 127.0f)) * unit;
              const int32_t sa = sum_a[m];
              const int64_t diff = 256LL * static_cast<int64_t>(acc_total) -
                                   static_cast<int64_t>(c256) * static_cast<int64_t>(sa);
              v = static_cast<float>(diff) * (row_scale * sr * (1.0f / 256.0f));
            }
            if (rot_out > 1) {
#pragma unroll
              for (int d = 1; d < 16; d <<= 1) {
                if (d < rot_out) {
                  const float other = __shfl_xor_sync(0xffffffffu, v, d);
                  v = ((lane & d) != 0) ? __fsub_rn(other, v) : __fadd_rn(v, other);
                }
              }
              v = __fmul_rn(v, inv_rot);
            }
            if (lane < 16) {
              const float signed_v = apply_sign_bit(v, out_signs, n0 + lane);
              store_bf16_or_f32(&out[m * N + n0 + lane], signed_v);
            }
          }
        } else {
          for (int idx = tid; idx < M * 16; idx += 128) {
            const int m = idx >> 4;
            const int c = idx & 15;
            const int32_t total =
                smem.s_red[0][m][c] + smem.s_red[1][m][c] +
                smem.s_red[2][m][c] + smem.s_red[3][m][c];
            partials[(static_cast<int64_t>(split) * M + m) * N + n0 + c] = total;
          }
        }
        return;
      }
    }

    int stage = 0;
    for (int64_t st = st0; st < step_end; st += 4) {
      if (st + 8 < step_end) {
        const int next_stage = (stage + 2 >= 3) ? (stage - 1) : (stage + 2);
        issue_pk(st + 8, next_stage);
        cp_async_wait_v<2>();
      } else if (st + 4 < step_end) {
        cp_async_wait_v<1>();
      } else {
        cp_async_wait_v<0>();
      }
      __syncwarp();

      const int64_t k0 = st * 32;
      const bool has_second = (st * 2 + 1) < tiles_k;

      uint32_t a_frag[4];
      a_frag[0] = (group < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + col4)) : 0u;
      a_frag[2] = (has_second && group < M)
                      ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + 16 + col4))
                      : 0u;
      if constexpr (kLargeM) {
        a_frag[1] = (group + 8 < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + col4)) : 0u;
        a_frag[3] = (has_second && group + 8 < M)
                        ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + 16 + col4))
                        : 0u;
      } else {
        a_frag[1] = 0u;
        a_frag[3] = 0u;
      }

      const uint32_t* w0 = &smem.w.sW[warp][stage][0];
      const uint32_t* w1 = &smem.w.sW[warp][stage][kW];
      {
        const uint32_t b0_top = plan.template decode<false>(w0);
        const uint32_t b1_top = has_second ? plan.template decode<false>(w1) : 0u;
        mma_m16n8k32_v(acc[0], a_frag, b0_top, b1_top);
      }
      {
        const uint32_t b0_bot = plan.template decode<true>(w0);
        const uint32_t b1_bot = has_second ? plan.template decode<true>(w1) : 0u;
        mma_m16n8k32_v(acc[1], a_frag, b0_bot, b1_bot);
      }
      __syncwarp();
      stage = (stage == 2) ? 0 : (stage + 1);
    }
  }

  __syncthreads();

  const int col_pair = (lane & 3) * 2;
  const int r0 = group;
  const int r1 = group + 8;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int lc0 = sub * 8 + col_pair;
    if (r0 < M) {
      smem.s_red[warp][r0][lc0] = acc[sub][0];
      smem.s_red[warp][r0][lc0 + 1] = acc[sub][1];
    }
    if constexpr (kLargeM) {
      if (r1 < M) {
        smem.s_red[warp][r1][lc0] = acc[sub][2];
        smem.s_red[warp][r1][lc0 + 1] = acc[sub][3];
      }
    }
  }
  __syncthreads();

  if constexpr (kDirectStore) {
    const float inv_rot = inv_sqrt_pow2(rot_out);
    const float sr = (lane < 16) ? __half2float(s_row[n0 + lane]) : 0.0f;
    for (int m = warp; m < M; m += 4) {
      float v = 0.0f;
      if (lane < 16) {
        const int32_t acc_total =
            smem.s_red[0][m][lane] + smem.s_red[1][m][lane] +
            smem.s_red[2][m][lane] + smem.s_red[3][m][lane];
        const float row_scale = (amax[m] * (1.0f / 127.0f)) * unit;
        const int32_t sa = sum_a[m];
        if constexpr (kCodeId == kPlain8) {
          const int64_t diff = static_cast<int64_t>(acc_total) - 128LL * static_cast<int64_t>(sa);
          v = static_cast<float>(diff) * (row_scale * sr);
        } else {
          const int64_t diff = 256LL * static_cast<int64_t>(acc_total) -
                               static_cast<int64_t>(c256) * static_cast<int64_t>(sa);
          v = static_cast<float>(diff) * (row_scale * sr * (1.0f / 256.0f));
        }
      }
      if (rot_out > 1) {
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
          if (d < rot_out) {
            const float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = ((lane & d) != 0) ? __fsub_rn(other, v) : __fadd_rn(v, other);
          }
        }
        v = __fmul_rn(v, inv_rot);
      }
      if (lane < 16) {
        const float signed_v = apply_sign_bit(v, out_signs, n0 + lane);
        store_bf16_or_f32(&out[m * N + n0 + lane], signed_v);
      }
    }
  } else {
    for (int idx = tid; idx < M * 16; idx += 128) {
      const int m = idx >> 4;
      const int c = idx & 15;
      const int32_t total =
          smem.s_red[0][m][c] + smem.s_red[1][m][c] +
          smem.s_red[2][m][c] + smem.s_red[3][m][c];
      partials[(static_cast<int64_t>(split) * M + m) * N + n0 + c] = total;
    }
  }
}

template <int kCodeId, bool kLargeM, bool kDirectStore, typename OutT>
__global__ void __launch_bounds__(128) gemv_n128_splitk_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    int64_t M,
    int64_t N,
    int64_t K,
    int splits,
    int c256,
    float unit,
    int rot_out,
    const uint32_t* __restrict__ out_signs,
    int32_t* __restrict__ partials,
    OutT* __restrict__ out) {
  constexpr int kW =
      (kCodeId == kT2)     ? 16
      : (kCodeId == kT2p5) ? 20
      : (kCodeId == kT3)   ? 24
      : (kCodeId == kT3p5) ? 28
      : (kCodeId == kT4)   ? 32
      : (kCodeId == kT5)   ? 40
                           : 48;
  constexpr int kChunksPerTile = kW / 4;
  constexpr int kWarpTileChunks = 4 * kChunksPerTile;
  constexpr int kMaxRows = kLargeM ? 16 : 8;
  constexpr int kOutStride = 132;

  union SharedN128 {
    uint32_t sW[4][3][4 * kW];
    float s_out[kMaxRows * kOutStride];
  };
  __shared__ __align__(16) SharedN128 smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int col4 = (lane & 3) * 4;

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 128;
  const int split = blockIdx.y;
  if (n0 >= N) return;

  const int64_t tiles_k = K / 16;
  const int64_t tiles_n = N / 16;
  const int64_t k32_steps = (tiles_k + 1) / 2;
  const int64_t step_begin = (k32_steps * split) / splits;
  const int64_t step_end = (k32_steps * (split + 1)) / splits;
  const int64_t ni_warp = (n0 / 16) + warp * 2;
  const uint32_t* w_u32 = static_cast<const uint32_t*>(weights);
  const Tile256LanePlan<kCodeId> plan(lane);

  auto issue_warp = [&](int64_t step_idx, int stage) {
    const int64_t kt0 = step_idx * 2;
    const bool valid_k0 = (kt0 < tiles_k);
    const bool valid_k1 = (kt0 + 1 < tiles_k);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = lane + 32 * pass;
      if (idx < kWarpTileChunks) {
        const int n_loc = (idx >= 2 * kChunksPerTile) ? 1 : 0;
        const int rem = idx - n_loc * (2 * kChunksPerTile);
        const int kt_loc = (rem >= kChunksPerTile) ? 1 : 0;
        const int chunk = rem - kt_loc * kChunksPerTile;
        const int64_t ni = ni_warp + n_loc;
        const bool valid_k = kt_loc ? valid_k1 : valid_k0;
        const bool valid = (ni < tiles_n) && valid_k;
        const void* src = valid
                              ? reinterpret_cast<const uint4*>(
                                    w_u32 + (ni * tiles_k + kt0 + kt_loc) * kW) +
                                    chunk
                              : nullptr;
        cp_async16_v(
            smem_u32_v(&smem.sW[warp][stage][(n_loc * 2 + kt_loc) * kW + chunk * 4]),
            src, valid);
      }
    }
    cp_async_commit_v();
  };

  if (step_begin < step_end) issue_warp(step_begin, 0);
  if (step_begin + 1 < step_end) issue_warp(step_begin + 1, 1);

  int32_t acc[2][2][4] = {};
  int stage = 0;
  for (int64_t st = step_begin; st < step_end; ++st) {
    if (st + 2 < step_end) {
      const int next_stage = (stage + 2 >= 3) ? (stage - 1) : (stage + 2);
      issue_warp(st + 2, next_stage);
      cp_async_wait_v<2>();
    } else if (st + 1 < step_end) {
      cp_async_wait_v<1>();
    } else {
      cp_async_wait_v<0>();
    }
    __syncwarp();

    const int64_t k0 = st * 32;
    const bool has_second = (st * 2 + 1) < tiles_k;
    uint32_t a_frag[4];
    a_frag[0] = (group < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + col4)) : 0u;
    a_frag[2] = (has_second && group < M)
                    ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + group * K + k0 + 16 + col4))
                    : 0u;
    if constexpr (kLargeM) {
      a_frag[1] = (group + 8 < M) ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + col4)) : 0u;
      a_frag[3] = (has_second && group + 8 < M)
                      ? __ldg(reinterpret_cast<const uint32_t*>(a_i8 + (group + 8) * K + k0 + 16 + col4))
                      : 0u;
    } else {
      a_frag[1] = 0u;
      a_frag[3] = 0u;
    }

#pragma unroll
    for (int n_loc = 0; n_loc < 2; ++n_loc) {
      const uint32_t* w0 = &smem.sW[warp][stage][n_loc * 2 * kW];
      const uint32_t* w1 = &smem.sW[warp][stage][(n_loc * 2 + 1) * kW];
      {
        const uint32_t b0_top = plan.template decode<false>(w0);
        const uint32_t b1_top = has_second ? plan.template decode<false>(w1) : 0u;
        mma_m16n8k32_v(acc[n_loc][0], a_frag, b0_top, b1_top);
      }
      {
        const uint32_t b0_bot = plan.template decode<true>(w0);
        const uint32_t b1_bot = has_second ? plan.template decode<true>(w1) : 0u;
        mma_m16n8k32_v(acc[n_loc][1], a_frag, b0_bot, b1_bot);
      }
    }
    __syncwarp();
    stage = (stage == 2) ? 0 : (stage + 1);
  }

  const int col_pair = (lane & 3) * 2;
  const int r0 = group;
  const int r1 = group + 8;

  if constexpr (kDirectStore) {
    __syncthreads();
    const float am0 = (r0 < M) ? amax[r0] : 0.0f;
    const int32_t sa0 = (r0 < M) ? sum_a[r0] : 0;
    const float am1 = (kLargeM && r1 < M) ? amax[r1] : 0.0f;
    const int32_t sa1 = (kLargeM && r1 < M) ? sum_a[r1] : 0;
#pragma unroll
    for (int n_loc = 0; n_loc < 2; ++n_loc) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int lc0 = (warp * 2 + n_loc) * 16 + sub * 8 + col_pair;
        const int64_t gc0 = n0 + lc0;
        const float sr0 = __half2float(s_row[gc0]);
        const float sr1 = __half2float(s_row[gc0 + 1]);
        if (r0 < M) {
          smem.s_out[r0 * kOutStride + lc0] =
              fitq_a8_epilogue_val(acc[n_loc][sub][0], sa0, c256, am0, unit, sr0, kCodeId);
          smem.s_out[r0 * kOutStride + lc0 + 1] =
              fitq_a8_epilogue_val(acc[n_loc][sub][1], sa0, c256, am0, unit, sr1, kCodeId);
        }
        if constexpr (kLargeM) {
          if (r1 < M) {
            smem.s_out[r1 * kOutStride + lc0] =
                fitq_a8_epilogue_val(acc[n_loc][sub][2], sa1, c256, am1, unit, sr0, kCodeId);
            smem.s_out[r1 * kOutStride + lc0 + 1] =
                fitq_a8_epilogue_val(acc[n_loc][sub][3], sa1, c256, am1, unit, sr1, kCodeId);
          }
        }
      }
    }
    __syncthreads();

    for (int m = warp; m < M; m += 4) {
      const float* row_ptr = smem.s_out + m * kOutStride;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = row_ptr[lane + 32 * i];
      }
      if (rot_out > 1) {
        hadamard_le128_warp(v, lane, rot_out);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t col_glob = n0 + lane + 32 * i;
        const float signed_v = apply_sign_bit(v[i], out_signs, col_glob);
        store_bf16_or_f32(&out[m * N + col_glob], signed_v);
      }
    }
  } else {
#pragma unroll
    for (int n_loc = 0; n_loc < 2; ++n_loc) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int64_t c0 = n0 + (warp * 2 + n_loc) * 16 + sub * 8 + col_pair;
        if (r0 < M) {
          *reinterpret_cast<int2*>(&partials[(static_cast<int64_t>(split) * M + r0) * N + c0]) =
              make_int2(acc[n_loc][sub][0], acc[n_loc][sub][1]);
        }
        if constexpr (kLargeM) {
          if (r1 < M) {
            *reinterpret_cast<int2*>(&partials[(static_cast<int64_t>(split) * M + r1) * N + c0]) =
                make_int2(acc[n_loc][sub][2], acc[n_loc][sub][3]);
          }
        }
      }
    }
  }
}

template <typename OutT>
__global__ void __launch_bounds__(64) gemv_reduce_epilogue_kernel(
    const int32_t* __restrict__ partials,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const __half* __restrict__ s_row,
    int64_t M,
    int64_t N,
    int splits,
    int code_id,
    int c256,
    float unit,
    int rot_out,
    const uint32_t* __restrict__ out_signs,
    OutT* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t m = blockIdx.y;
  const int64_t n_chunk = (static_cast<int64_t>(blockIdx.x) * 2 + warp) * 128;
  if (m >= M || n_chunk >= N) return;

  const float am = amax[m];
  const int32_t sa = sum_a[m];
  const float row_scale = (am * (1.0f / 127.0f)) * unit;

  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t col = n_chunk + lane + 32 * i;
    if (col < N) {
      int64_t acc_total = 0;
      if (splits == 1) {
        acc_total = partials[m * N + col];
      } else {
        for (int sp = 0; sp < splits; ++sp) {
          acc_total += partials[(static_cast<int64_t>(sp) * M + m) * N + col];
        }
      }
      const float sr = __half2float(s_row[col]);
      if (code_id == kPlain8) {
        const int64_t diff = acc_total - 128LL * static_cast<int64_t>(sa);
        v[i] = static_cast<float>(diff) * (row_scale * sr);
      } else {
        const int64_t diff = 256LL * acc_total - static_cast<int64_t>(c256) * static_cast<int64_t>(sa);
        v[i] = static_cast<float>(diff) * (row_scale * sr * (1.0f / 256.0f));
      }
    } else {
      v[i] = 0.0f;
    }
  }

  if (rot_out > 1) {
    hadamard_le128_warp(v, lane, rot_out);
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t col = n_chunk + lane + 32 * i;
    if (col < N) {
      const float signed_v = apply_sign_bit(v[i], out_signs, col);
      store_bf16_or_f32(&out[m * N + col], signed_v);
    }
  }
}

template <int kCodeId, bool kDirectStore, typename OutT>
void launch_gemv_n128(
    const int8_t* a_i8, const float* amax, const int32_t* sum_a,
    const void* weights, const __half* s_row, int64_t M, int64_t N, int64_t K,
    int splits, int c256, float unit, int rot_out, const uint32_t* out_signs,
    int32_t* partials, OutT* out, int dev, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(N / 128), static_cast<unsigned int>(splits));
  if (M <= 8) {
    static uint32_t carveout_mask_sm = 0;
    const uint32_t bit = 1u << (dev & 31);
    if ((carveout_mask_sm & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          gemv_n128_splitk_kernel<kCodeId, false, kDirectStore, OutT>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared));
      carveout_mask_sm |= bit;
    }
    gemv_n128_splitk_kernel<kCodeId, false, kDirectStore, OutT><<<grid, 128, 0, stream>>>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, splits, c256, unit, rot_out,
        out_signs, partials, out);
  } else {
    static uint32_t carveout_mask_lg = 0;
    const uint32_t bit = 1u << (dev & 31);
    if ((carveout_mask_lg & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          gemv_n128_splitk_kernel<kCodeId, true, kDirectStore, OutT>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared));
      carveout_mask_lg |= bit;
    }
    gemv_n128_splitk_kernel<kCodeId, true, kDirectStore, OutT><<<grid, 128, 0, stream>>>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, splits, c256, unit, rot_out,
        out_signs, partials, out);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fast 32-lane full-warp cp.async.16 split-K GEMV kernel for kT4 (M <= 8, K % 64 == 0).
// Each warp loads 4 kT4 tiles (128 u32 = 32 uint4 = 512B) in ONE full-warp 128-bit
// cp.async.cg instruction with 32/32 lanes active and 3-stage SMEM ring (6KB SMEM).
__global__ void __launch_bounds__(128, 6) gemv_t4_cpasync4_splitk_kernel(
    const int8_t* __restrict__ a_i8,
    const void* __restrict__ weights,
    int64_t M,
    int64_t N,
    int64_t K,
    int splits,
    int32_t* __restrict__ partials) {
  constexpr int kW = 32;
  __shared__ __align__(16) uint32_t sW[4][3][128];
  __shared__ int32_t s_red[4][8][16];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int phase = lane & 3;
  const int col4 = phase * 4;

  const int64_t ni = blockIdx.x;
  const int split = blockIdx.y;
  if (ni * 16 >= N) return;

  const int64_t tiles_k = K / 16;
  const int64_t chunks_k = tiles_k / 4;
  const int64_t c_begin = (chunks_k * split) / splits;
  const int64_t c_end = (chunks_k * (split + 1)) / splits;

  const uint32_t* w_base = static_cast<const uint32_t*>(weights) + ni * tiles_k * kW;
  const bool has_row = (group < M);
  const int8_t* a_row = has_row ? (a_i8 + static_cast<int64_t>(group) * K) : nullptr;

  const uint32_t k0_val = fitq_k0(phase);
  const uint32_t k1_val = fitq_k1(phase);
  const int f_sh = 2 * phase;
  const uint32_t s0 = static_cast<uint32_t>(lane - 3) << 3;
  const int wi0 = static_cast<int>((s0 >> 5) & 15u);
  const int wn0 = (wi0 + 1) & 15;
  const int wi1 = wi0 ^ 8;
  const int wn1 = wn0 ^ 8;
  const uint32_t bo = s0 & 31u;
  const int f0 = 16 + group;
  const int f1 = 24 + group;

  auto dec_t4 = [&](const uint32_t* w, uint32_t& bt, uint32_t& bb) {
    const uint32_t x0 = __funnelshift_l(w[wn0], w[wi0], bo);
    const uint32_t x1 = __funnelshift_l(w[wn1], w[wi1], bo);
    const uint32_t A0 = x0 * k0_val;
    const uint32_t B0 = x0 * k1_val;
    const uint32_t A1 = x1 * k0_val;
    const uint32_t B1 = x1 * k1_val;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
    bt = c0 + (((w[f0] >> f_sh) & 0x03030303u) << 2);
    bb = c1 + (((w[f1] >> f_sh) & 0x03030303u) << 2);
  };

  auto issue = [&](int64_t c_idx, int stg) {
    const uint32_t* src = w_base + (c_idx * 4) * kW + lane * 4;
    cp_async16_v(smem_u32_v(&sW[warp][stg][lane * 4]), src, true);
    cp_async_commit_v();
  };

  int32_t acc[2][4] = {};
  const int64_t c0 = c_begin + warp;
  if (c0 < c_end) issue(c0, 0);
  if (c0 + 4 < c_end) issue(c0 + 4, 1);

  int stg = 0;
  for (int64_t c = c0; c < c_end; c += 4) {
    if (c + 8 < c_end) {
      const int nxt = (stg + 2 >= 3) ? (stg - 1) : (stg + 2);
      issue(c + 8, nxt);
      cp_async_wait_v<2>();
    } else if (c + 4 < c_end) {
      cp_async_wait_v<1>();
    } else {
      cp_async_wait_v<0>();
    }
    __syncwarp();
    const uint32_t* sw = sW[warp][stg];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int64_t k0 = (c * 4 + sub * 2) * 16;
      uint32_t af[4] = {};
      if (has_row) {
        af[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row + k0 + col4));
        af[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row + k0 + 16 + col4));
      }
      uint32_t b0t, b0b, b1t, b1b;
      dec_t4(sw + (sub * 2) * 32, b0t, b0b);
      dec_t4(sw + (sub * 2 + 1) * 32, b1t, b1b);
      mma_m16n8k32_v(acc[0], af, b0t, b1t);
      mma_m16n8k32_v(acc[1], af, b0b, b1b);
    }
    __syncwarp();
    stg = (stg == 2) ? 0 : (stg + 1);
  }

  if (group < M) {
    const int cp = phase * 2;
    s_red[warp][group][cp] = acc[0][0];
    s_red[warp][group][cp + 1] = acc[0][1];
    s_red[warp][group][cp + 8] = acc[1][0];
    s_red[warp][group][cp + 9] = acc[1][1];
  }
  __syncthreads();
  if (tid < M * 16) {
    const int r = tid >> 4;
    const int col = tid & 15;
    partials[(static_cast<int64_t>(split) * M + r) * N + ni * 16 + col] =
        s_red[0][r][col] + s_red[1][r][col] + s_red[2][r][col] + s_red[3][r][col];
  }
}

template <int kCodeId, bool kDirectStore, typename OutT>
void launch_gemv_mma_n16(
    const int8_t* a_i8, const float* amax, const int32_t* sum_a,
    const void* weights, const __half* s_row, int64_t M, int64_t N, int64_t K,
    int splits, int c256, float unit, int rot_out, const uint32_t* out_signs,
    int32_t* partials, OutT* out, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(N / 16), static_cast<unsigned int>(splits));
  if constexpr (kCodeId == kT4 && !kDirectStore) {
    if (M <= 8 && (K % 64 == 0) && (K / 64) >= splits) {
      gemv_t4_cpasync4_splitk_kernel<<<grid, 128, 0, stream>>>(
          a_i8, weights, M, N, K, splits, partials);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  if (M <= 8) {
    gemv_mma_n16_splitk_kernel<kCodeId, false, kDirectStore, OutT><<<grid, 128, 0, stream>>>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, splits, c256, unit, rot_out,
        out_signs, partials, out);
  } else {
    gemv_mma_n16_splitk_kernel<kCodeId, true, kDirectStore, OutT><<<grid, 128, 0, stream>>>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, splits, c256, unit, rot_out,
        out_signs, partials, out);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void fitq_gemv_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_out, c10::optional<torch::Tensor> out_signs, torch::Tensor out,
    torch::Tensor workspace) {
  TORCH_CHECK(is_matrix_code(code_id), "Invalid matrix code_id: ", code_id);
  TORCH_CHECK(a_i8.is_cuda() && a_i8.dim() == 2, "a_i8 must be CUDA 2D [M, K]");
  check_cuda_tensor(a_i8, a_i8, at::kChar, "a_i8");
  const int64_t M = a_i8.size(0);
  const int64_t K = a_i8.size(1);

  if (M > 16) {
    fitq_gemm_a8_cuda(a_i8, amax, sum_a, weights, s_row, code_id, unit, rot_out,
                      out_signs, out, workspace);
    return;
  }

  TORCH_CHECK(K > 0 && K % 16 == 0, "K must be positive multiple of 16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_i8.data_ptr()) & 15) == 0,
              "a_i8 must be 16-byte aligned");
  check_cuda_tensor(amax, a_i8, at::kFloat, "amax");
  TORCH_CHECK(amax.dim() == 1 && amax.size(0) == M, "amax shape mismatch");
  check_cuda_tensor(sum_a, a_i8, at::kInt, "sum_a");
  TORCH_CHECK(sum_a.dim() == 1 && sum_a.size(0) == M, "sum_a shape mismatch");
  check_cuda_tensor(s_row, a_i8, at::kHalf, "s_row");
  TORCH_CHECK(s_row.dim() == 1, "s_row must be 1D");
  const int64_t N = s_row.size(0);
  TORCH_CHECK(N > 0 && N % 16 == 0, "N must be positive multiple of 16");
  TORCH_CHECK(is_power_of_two(rot_out) && rot_out >= 1 && rot_out <= 128 && N % rot_out == 0,
              "Invalid rot_out");

  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  if (code_id == kPlain8) {
    check_cuda_tensor(weights, a_i8, at::kByte, "weights");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == N && weights.size(1) == K,
                "plain8 weights shape mismatch");
  } else {
    check_u32_tensor(weights, &a_i8, true, "weights");
    TORCH_CHECK(weights.dim() == 3 && weights.size(0) == N / 16 &&
                    weights.size(1) == K / 16 && weights.size(2) == spec.W,
                "packed weights shape mismatch");
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0,
              "weights must be 16-byte aligned");

  const uint32_t* out_signs_ptr = nullptr;
  if (out_signs.has_value() && out_signs->defined()) {
    check_u32_tensor(*out_signs, &a_i8, true, "out_signs");
    TORCH_CHECK(out_signs->dim() == 1 && out_signs->size(0) >= (N + 31) / 32,
                "out_signs too small");
    out_signs_ptr = u32_ptr(*out_signs);
  } else {
    TORCH_CHECK(rot_out == 1, "out_signs required when rot_out > 1");
  }

  check_linear_out(out, a_i8);
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N, "out shape mismatch");
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == a_i8.device() && workspace.is_contiguous(),
              "workspace must be contiguous CUDA tensor");
  check_mutations(out, workspace, {&a_i8, &amax, &sum_a, &weights, &s_row});

  if (M == 0) return;

  const int dev = a_i8.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const bool use_n128 =
      (code_id != kPlain8) && (N % 128 == 0) && (rot_out > 16) && (N >= 32768);
  const int64_t tiles_k = K / 16;
  const int64_t n_blocks = N / 16;
  const int64_t k_units = (tiles_k + 1) / 2;
  const int64_t min_units_per_split =
      use_n128 ? 16 : ((code_id == kPlain8) ? 4 : 8);
  int max_splits = static_cast<int>(std::min<int64_t>(
      32, std::max<int64_t>(1, k_units / min_units_per_split)));
  const int64_t ws_bytes = workspace.numel() * static_cast<int64_t>(workspace.element_size());
  const int max_ws_splits = static_cast<int>(ws_bytes / (M * N * static_cast<int64_t>(sizeof(int32_t))));
  TORCH_CHECK(max_ws_splits >= 1, "workspace too small for fitq_gemv_a8 partials");

  const int8_t* a_ptr = a_i8.data_ptr<int8_t>();
  const float* amax_ptr = amax.data_ptr<float>();
  const int32_t* sum_ptr = sum_a.data_ptr<int32_t>();
  const void* w_ptr = weights.data_ptr();
  const __half* sr_ptr = reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>());
  int32_t* partials = reinterpret_cast<int32_t*>(workspace.data_ptr());

  const bool use_t4_fast_splits =
      (!use_n128) && (code_id == kT4) && (M <= 8) && (K % 64 == 0) && (N * K >= 32LL * 1024 * 1024);
  const int target_ctas = use_n128 ? 256 : (use_t4_fast_splits ? 1536 : ((code_id == kPlain8) ? 888 : 592));
  const int64_t n_grid = use_n128 ? (N / 128) : n_blocks;
  const int64_t raw_splits =
      (use_n128 && n_grid >= 256)
          ? 1
          : std::max<int64_t>(1, (target_ctas + n_grid - 1) / n_grid);
  int splits = static_cast<int>(std::min<int64_t>(max_splits, raw_splits));
  splits = std::min(splits, max_ws_splits);
  const bool direct_store = use_n128 ? (splits == 1) : (splits == 1 && rot_out <= 16);

  auto dispatch_all = [&](auto* out_ptr) {
    using OutT = std::remove_pointer_t<decltype(out_ptr)>;
    auto run_dir = [&](auto dir_tag) {
      constexpr bool kDir = decltype(dir_tag)::value;
      if (use_n128) {
        switch (code_id) {
          case kT2:
            launch_gemv_n128<kT2, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT2p5:
            launch_gemv_n128<kT2p5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT3:
            launch_gemv_n128<kT3, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT3p5:
            launch_gemv_n128<kT3p5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT4:
            launch_gemv_n128<kT4, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT5:
            launch_gemv_n128<kT5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
          case kT6:
            launch_gemv_n128<kT6, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, dev, stream);
            break;
        }
      } else {
        switch (code_id) {
          case kT2:
            launch_gemv_mma_n16<kT2, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT2p5:
            launch_gemv_mma_n16<kT2p5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT3:
            launch_gemv_mma_n16<kT3, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT3p5:
            launch_gemv_mma_n16<kT3p5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT4:
            launch_gemv_mma_n16<kT4, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT5:
            launch_gemv_mma_n16<kT5, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kT6:
            launch_gemv_mma_n16<kT6, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
          case kPlain8:
            launch_gemv_mma_n16<kPlain8, kDir, OutT>(a_ptr, amax_ptr, sum_ptr, w_ptr, sr_ptr, M, N, K, splits, spec.c256, static_cast<float>(unit), static_cast<int>(rot_out), out_signs_ptr, partials, out_ptr, stream);
            break;
        }
      }
    };
    if (direct_store) {
      run_dir(std::true_type{});
    } else {
      run_dir(std::false_type{});
      const dim3 epi_grid(static_cast<unsigned int>((N + 255) / 256), static_cast<unsigned int>(M));
      gemv_reduce_epilogue_kernel<OutT><<<epi_grid, 64, 0, stream>>>(
          partials, amax_ptr, sum_ptr, sr_ptr, M, N, splits,
          static_cast<int>(code_id), spec.c256, static_cast<float>(unit),
          static_cast<int>(rot_out), out_signs_ptr, out_ptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };

  if (out.scalar_type() == at::kFloat) {
    dispatch_all(out.data_ptr<float>());
  } else {
    dispatch_all(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
}

void fitq_linear_a8_cuda(
    torch::Tensor x, torch::Tensor weights, torch::Tensor s_row, int64_t code_id,
    double unit, int64_t rot_in, int64_t rot_out,
    c10::optional<torch::Tensor> sign_in, c10::optional<torch::Tensor> out_signs,
    torch::Tensor out, torch::Tensor workspace) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "x must be CUDA 2D [M, K]");
  check_cuda_tensor(x, x, at::kBFloat16, "x");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = s_row.size(0);
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == x.device() && workspace.is_contiguous(),
              "workspace must be contiguous CUDA tensor");
  const int64_t req_words = fitq_gemm_workspace_size(M, N, K);
  const int64_t ws_bytes = workspace.numel() * static_cast<int64_t>(workspace.element_size());
  TORCH_CHECK(ws_bytes >= req_words * 4, "workspace too small for fitq_linear_a8");

  if (M == 0) return;

  uint8_t* ws_bytes_ptr = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const int64_t a_bytes = ((M * K + 15) / 16) * 16;
  const int64_t stat_bytes = ((M + 3) / 4) * 16;
  torch::Tensor a_i8 = torch::from_blob(ws_bytes_ptr, {M, K}, x.options().dtype(at::kChar));
  torch::Tensor amax = torch::from_blob(ws_bytes_ptr + a_bytes, {M}, x.options().dtype(at::kFloat));
  torch::Tensor sum_a = torch::from_blob(ws_bytes_ptr + a_bytes + stat_bytes, {M}, x.options().dtype(at::kInt));
  const int64_t tail_offset_bytes = a_bytes + 2 * stat_bytes;
  const int64_t tail_words = std::max<int64_t>(1, (ws_bytes - tail_offset_bytes) / 4);
  torch::Tensor split_ws = torch::from_blob(
      ws_bytes_ptr + tail_offset_bytes, {tail_words}, x.options().dtype(at::kInt));

  fitq_had_quant_cuda(x, rot_in, sign_in, a_i8, amax, sum_a);
  if (M <= 16) {
    fitq_gemv_a8_cuda(a_i8, amax, sum_a, weights, s_row, code_id, unit,
                      rot_out, out_signs, out, split_ws);
  } else {
    fitq_gemm_a8_cuda(a_i8, amax, sum_a, weights, s_row, code_id, unit,
                      rot_out, out_signs, out, split_ws);
  }
}

}  // namespace fitq
