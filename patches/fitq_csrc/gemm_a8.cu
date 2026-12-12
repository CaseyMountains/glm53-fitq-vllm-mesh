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

constexpr int kGemmThreads = 256;
constexpr int kGemmWarps = 8;
constexpr int kGemmBM = 128;
constexpr int kDenseBM = 64;
constexpr int kGemmBN = 128;
constexpr int kGemmBK = 64;
constexpr int kGemmStages = 3;
constexpr int kGemmAStride = kGemmBK + 16;  // 80 bytes: bank-conflict-free for lds32
constexpr int kGemmOutStride = kGemmBN + 4;

__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_s8_u8(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Compute shared memory size for packed or plain8 GEMM kernel.
template <int kCodeId>
constexpr size_t gemm_smem_bytes() {
  constexpr size_t a_bytes = kGemmStages * kGemmBM * kGemmAStride;
  constexpr size_t epilogue_bytes = 64 * kGemmOutStride * sizeof(float);  // 33792 B
  if constexpr (kCodeId == kPlain8) {
    constexpr size_t b_bytes = kGemmStages * kGemmBN * kGemmAStride;
    constexpr size_t main_bytes = a_bytes + b_bytes;
    return main_bytes > epilogue_bytes ? main_bytes : epilogue_bytes;
  } else {
    constexpr int kW =
        (kCodeId == kT2)     ? 16
        : (kCodeId == kT2p5) ? 20
        : (kCodeId == kT3)   ? 24
        : (kCodeId == kT3p5) ? 28
        : (kCodeId == kT4)   ? 32
        : (kCodeId == kT5)   ? 40
                             : 48;
    constexpr size_t w_bytes = kGemmStages * 8 * 4 * kW * sizeof(uint32_t);
    constexpr size_t main_bytes = a_bytes + w_bytes;
    return main_bytes > epilogue_bytes ? main_bytes : epilogue_bytes;
  }
}

template <int kCodeId, int kBM = kDenseBM>
constexpr size_t gemm_dense_smem_bytes() {
  constexpr size_t a_bytes = kGemmStages * kBM * kGemmAStride;
  constexpr size_t epilogue_bytes = 64 * kGemmOutStride * sizeof(float);  // 33792 B
  if constexpr (kCodeId == kPlain8) {
    constexpr size_t b_bytes = kGemmStages * kGemmBN * kGemmAStride;
    constexpr size_t main_bytes = a_bytes + b_bytes;
    return main_bytes > epilogue_bytes ? main_bytes : epilogue_bytes;
  } else {
    constexpr int kW =
        (kCodeId == kT2)     ? 16
        : (kCodeId == kT2p5) ? 20
        : (kCodeId == kT3)   ? 24
        : (kCodeId == kT3p5) ? 28
        : (kCodeId == kT4)   ? 32
        : (kCodeId == kT5)   ? 40
                             : 48;
    constexpr size_t w_bytes = kGemmStages * 8 * 4 * kW * sizeof(uint32_t);
    constexpr size_t main_bytes = a_bytes + w_bytes;
    return main_bytes > epilogue_bytes ? main_bytes : epilogue_bytes;
  }
}

template <int kCodeId, int kBM, typename OutT>
__global__ void __launch_bounds__(kGemmThreads, 2) gemm_a8_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    int64_t M,
    int64_t N,
    int64_t K,
    float unit,
    int rot_out,
    const uint32_t* __restrict__ out_signs,
    OutT* __restrict__ out,
    int64_t a_row_stride,
    int64_t stat_stride,
    int64_t out_row_stride) {
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wn = warp;  // 1x8 warp layout: each warp owns 16 N cols across all kBM M rows
  const int group = lane >> 2;
  const int col4 = (lane & 3) * 4;

  // 2D raster L2 swizzle across N-block groups of 8
  const int grid_n = static_cast<int>(gridDim.x);
  const int grid_m = static_cast<int>(gridDim.y);
  const int bid = static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * grid_n;
  constexpr int kGrp = 8;
  const int grp_tiles = kGrp * grid_m;
  const int gid = bid / grp_tiles;
  const int g0 = gid * kGrp;
  const int rem_n = grid_n - g0;
  const int gsz = rem_n < kGrp ? rem_n : kGrp;
  const int rem = bid - gid * grp_tiles;
  const int mb = rem / gsz;
  const int nb = g0 + (rem - mb * gsz);

  const int64_t m0 = static_cast<int64_t>(mb) * kBM;
  const int64_t n0 = static_cast<int64_t>(nb) * kGemmBN;
  if (m0 >= M || n0 >= N) return;

  constexpr int kMI = kBM / 16;
  constexpr int kW =
      (kCodeId == kT2)     ? 16
      : (kCodeId == kT2p5) ? 20
      : (kCodeId == kT3)   ? 24
      : (kCodeId == kT3p5) ? 28
      : (kCodeId == kT4)   ? 32
      : (kCodeId == kT5)   ? 40
      : (kCodeId == kT6)   ? 48
                           : 0;
  constexpr int kC256 =
      (kCodeId == kT2 || kCodeId == kT2p5 || kCodeId == kT3) ? 32347
      : (kCodeId == kT3p5)                                   ? 5376
      : (kCodeId == kT4)                                     ? 7296
      : (kCodeId == kT5)                                     ? 29312
      : (kCodeId == kT6)                                     ? 28800
                                                             : 32768;

  int8_t* sA = reinterpret_cast<int8_t*>(smem);
  const size_t sA_stage_bytes = kBM * kGemmAStride;
  uint8_t* sB_plain8 = smem + kGemmStages * sA_stage_bytes;
  uint32_t* sW_packed = reinterpret_cast<uint32_t*>(sB_plain8);

  const int64_t k_stages = (K + kGemmBK - 1) / kGemmBK;
  const int64_t tiles_k = K / 16;
  const int64_t tiles_n = N / 16;

  auto issue_stage = [&](int64_t ks_idx, int stage) {
    const int64_t k0 = ks_idx * kGemmBK;
    int8_t* dstA = sA + stage * sA_stage_bytes;
    // Load A: kBM x 64 bytes
    constexpr int kAIters = kBM / 64;
#pragma unroll
    for (int iter = 0; iter < kAIters; ++iter) {
      const int r = (tid >> 2) + iter * 64;
      const int c16 = (tid & 3) * 16;
      const bool valid = (m0 + r < M) && (k0 + c16 < K);
      const void* src = valid ? (a_i8 + (m0 + r) * a_row_stride + k0 + c16) : nullptr;
      cp_async16_pred(smem_u32_addr(dstA + r * kGemmAStride + c16), src, valid);
    }

    if constexpr (kCodeId == kPlain8) {
      uint8_t* dstB = sB_plain8 + stage * (kGemmBN * kGemmAStride);
      const uint8_t* w_u8 = static_cast<const uint8_t*>(weights);
#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * kGemmThreads;
        const int r = idx >> 2;
        const int c16 = (idx & 3) * 16;
        const bool valid = (n0 + r < N) && (k0 + c16 < K);
        const void* src = valid ? (w_u8 + (n0 + r) * K + k0 + c16) : nullptr;
        cp_async16_pred(smem_u32_addr(dstB + r * kGemmAStride + c16), src, valid);
      }
    } else {
      constexpr int kChunksPerTile = kW / 4;
      constexpr int kTotalChunks = 32 * kChunksPerTile;
      uint32_t* dstW = sW_packed + stage * (32 * kW);
      const uint32_t* w_u32 = static_cast<const uint32_t*>(weights);
      const int64_t n_tile_base = n0 / 16;
      const int64_t k_tile_base = k0 / 16;
      for (int idx = tid; idx < kTotalChunks; idx += kGemmThreads) {
        const int tile_flat = idx / kChunksPerTile;
        const int chunk = idx % kChunksPerTile;
        const int n_loc = tile_flat >> 2;
        const int kt = tile_flat & 3;
        const bool valid = (n_tile_base + n_loc < tiles_n) && (k_tile_base + kt < tiles_k);
        const void* src = valid
                              ? reinterpret_cast<const uint4*>(
                                    w_u32 + ((n_tile_base + n_loc) * tiles_k +
                                             (k_tile_base + kt)) *
                                                kW) +
                                    chunk
                              : nullptr;
        cp_async16_pred(smem_u32_addr(dstW + tile_flat * kW + chunk * 4), src, valid);
      }
    }
    cp_async_commit_group();
  };

  const int preload = static_cast<int>((kGemmStages - 1) < k_stages ? (kGemmStages - 1) : k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  int32_t acc[kMI][2][4] = {};

  for (int64_t ks_idx = 0; ks_idx < k_stages; ++ks_idx) {
    const int stage = static_cast<int>(ks_idx % kGemmStages);
    const int64_t next_idx = ks_idx + (kGemmStages - 1);
    if (next_idx < k_stages) {
      issue_stage(next_idx, static_cast<int>(next_idx % kGemmStages));
    }
    if (next_idx < k_stages) {
      cp_async_wait_group<kGemmStages - 2>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();

    const int8_t* curA = sA + stage * sA_stage_bytes;
    const uint8_t* curB_plain8 = sB_plain8 + stage * (kGemmBN * kGemmAStride);
    const uint32_t* curW_packed = sW_packed + stage * (32 * kW);
    const int64_t k_tile_base = ks_idx * 4;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int64_t k_tile0 = k_tile_base + 2 * ks;
      if (k_tile0 >= tiles_k) break;
      const bool has_second = (k_tile0 + 1) < tiles_k;
      const int k_off = ks * 32;

      uint32_t b0_top, b1_top, b0_bot, b1_bot;
      if constexpr (kCodeId == kPlain8) {
        const int n_row0 = wn * 16 + group;
        const int n_row1 = wn * 16 + 8 + group;
        b0_top = *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row0 * kGemmAStride + k_off + col4]);
        b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row0 * kGemmAStride + k_off + 16 + col4]) : 0u;
        b0_bot = *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row1 * kGemmAStride + k_off + col4]);
        b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row1 * kGemmAStride + k_off + 16 + col4]) : 0u;
      } else {
        const uint32_t* w0 = curW_packed + (wn * 4 + 2 * ks) * kW;
        const uint32_t* w1 = curW_packed + (wn * 4 + 2 * ks + 1) * kW;
        b0_top = decode_tile256_step<kCodeId>(w0, lane);
        b1_top = has_second ? decode_tile256_step<kCodeId>(w1, lane) : 0u;
        b0_bot = decode_tile256_step<kCodeId>(w0, 32 + lane);
        b1_bot = has_second ? decode_tile256_step<kCodeId>(w1, 32 + lane) : 0u;
      }

#pragma unroll
      for (int mi = 0; mi < kMI; ++mi) {
        const int r_base = mi * 16;
        uint32_t a_frag[4];
        a_frag[0] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kGemmAStride + k_off + col4]);
        a_frag[1] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kGemmAStride + k_off + col4]);
        a_frag[2] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kGemmAStride + k_off + 16 + col4]) : 0u;
        a_frag[3] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kGemmAStride + k_off + 16 + col4]) : 0u;
        mma_m16n8k32_s8_u8(acc[mi][0], a_frag, b0_top, b1_top);
        mma_m16n8k32_s8_u8(acc[mi][1], a_frag, b0_bot, b1_bot);
      }
    }
    __syncthreads();
  }

  // Epilogue
  const int col_pair = (lane & 3) * 2;
  if (rot_out == 1 && out_signs == nullptr) {
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi) {
      const int64_t r0 = m0 + mi * 16 + group;
      const int64_t r1 = r0 + 8;
      const float am0 = (r0 < M) ? amax[r0 * stat_stride] : 0.0f;
      const float am1 = (r1 < M) ? amax[r1 * stat_stride] : 0.0f;
      const int32_t sa0 = (r0 < M) ? sum_a[r0 * stat_stride] : 0;
      const int32_t sa1 = (r1 < M) ? sum_a[r1 * stat_stride] : 0;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int64_t c0 = n0 + wn * 16 + sub * 8 + col_pair;
        const int64_t c1 = c0 + 1;
        if (c0 < N) {
          const float sr0 = __half2float(s_row[c0]);
          const float sr1 = __half2float(s_row[c1]);
          if (r0 < M) {
            store_bf16_or_f32(&out[r0 * out_row_stride + c0],
                              fitq_a8_epilogue_val(acc[mi][sub][0], sa0, kC256, am0, unit, sr0, kCodeId));
            store_bf16_or_f32(&out[r0 * out_row_stride + c1],
                              fitq_a8_epilogue_val(acc[mi][sub][1], sa0, kC256, am0, unit, sr1, kCodeId));
          }
          if (r1 < M) {
            store_bf16_or_f32(&out[r1 * out_row_stride + c0],
                              fitq_a8_epilogue_val(acc[mi][sub][2], sa1, kC256, am1, unit, sr0, kCodeId));
            store_bf16_or_f32(&out[r1 * out_row_stride + c1],
                              fitq_a8_epilogue_val(acc[mi][sub][3], sa1, kC256, am1, unit, sr1, kCodeId));
          }
        }
      }
    }
    return;
  }

  // R_out^-1 path in 64-row passes (s_out[64][132]).
  float* s_out = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int half = 0; half < (kBM / 64); ++half) {
    const int64_t half_m0 = m0 + half * 64;
    if (half_m0 >= M) break;
    const int valid_rows = static_cast<int>(64 < (M - half_m0) ? 64 : (M - half_m0));
#pragma unroll
    for (int dmi = 0; dmi < 4; ++dmi) {
      const int mi = half * 4 + dmi;
      const int lr0 = dmi * 16 + group;
      const int lr1 = lr0 + 8;
      const int64_t gr0 = half_m0 + lr0;
      const int64_t gr1 = half_m0 + lr1;
      const float am0 = (gr0 < M) ? amax[gr0 * stat_stride] : 0.0f;
      const float am1 = (gr1 < M) ? amax[gr1 * stat_stride] : 0.0f;
      const int32_t sa0 = (gr0 < M) ? sum_a[gr0 * stat_stride] : 0;
      const int32_t sa1 = (gr1 < M) ? sum_a[gr1 * stat_stride] : 0;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int lc0 = wn * 16 + sub * 8 + col_pair;
        const int lc1 = lc0 + 1;
        const int64_t gc0 = n0 + lc0;
        if (gc0 < N) {
          const float sr0 = __half2float(s_row[gc0]);
          const float sr1 = __half2float(s_row[gc0 + 1]);
          if (gr0 < M) {
            s_out[lr0 * kGemmOutStride + lc0] =
                fitq_a8_epilogue_val(acc[mi][sub][0], sa0, kC256, am0, unit, sr0, kCodeId);
            s_out[lr0 * kGemmOutStride + lc1] =
                fitq_a8_epilogue_val(acc[mi][sub][1], sa0, kC256, am0, unit, sr1, kCodeId);
          }
          if (gr1 < M) {
            s_out[lr1 * kGemmOutStride + lc0] =
                fitq_a8_epilogue_val(acc[mi][sub][2], sa1, kC256, am1, unit, sr0, kCodeId);
            s_out[lr1 * kGemmOutStride + lc1] =
                fitq_a8_epilogue_val(acc[mi][sub][3], sa1, kC256, am1, unit, sr1, kCodeId);
          }
        }
      }
    }
    __syncthreads();

    epilogue_rot_out_and_store_strided<OutT, kGemmOutStride>(
        s_out, valid_rows, static_cast<int>(n0), static_cast<int>(N),
        rot_out, out_signs, out, half_m0, out_row_stride, tid, kGemmWarps);
    if constexpr (kBM > 64) {
      __syncthreads();
    }
  }
}

// Grouped GEMM kernel (runtime code_id per group g = blockIdx.z)
template <typename OutT>
__global__ void __launch_bounds__(kGemmThreads) grouped_gemm_a8_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int64_t* __restrict__ group_ptrs,
    const int64_t* __restrict__ group_meta,
    const float* __restrict__ group_units,
    int64_t M,
    int64_t G,
    OutT* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];

  const int64_t g = blockIdx.z;
  const int64_t* ptrs = group_ptrs + g * 3;
  const int64_t* meta = group_meta + g * 5;
  const void* weights = reinterpret_cast<const void*>(ptrs[0]);
  const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
  const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[2]);

  const int code_id = static_cast<int>(meta[0]);
  const int64_t K_g = meta[1];
  const int64_t N_g = meta[2];
  const int rot_out = static_cast<int>(meta[3]);
  const int c256 = static_cast<int>(meta[4]);
  const float unit = group_units[g];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int group = lane >> 2;
  const int col4 = (lane & 3) * 4;

  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kGemmBM;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kGemmBN;
  if (m0 >= M || n0 >= N_g) return;

  const CodeSpec spec = get_code_spec(code_id);
  const int W = (code_id == kPlain8) ? 0 : spec.W;
  const int64_t a_row_stride = G * K_g;
  const int64_t out_row_stride = G * N_g;
  const int8_t* a_g = a_i8 + g * K_g;
  const float* amax_g = amax + g;
  const int32_t* sum_g = sum_a + g;
  OutT* out_g = out + g * N_g;

  int8_t* sA = reinterpret_cast<int8_t*>(smem);
  const size_t sA_stage_bytes = kGemmBM * kGemmAStride;
  uint8_t* sB_plain8 = smem + kGemmStages * sA_stage_bytes;
  uint32_t* sW_packed = reinterpret_cast<uint32_t*>(sB_plain8);

  const int64_t k_stages = (K_g + kGemmBK - 1) / kGemmBK;
  const int64_t tiles_k = K_g / 16;
  const int64_t tiles_n = N_g / 16;

  auto issue_stage = [&](int64_t ks_idx, int stage) {
    const int64_t k0 = ks_idx * kGemmBK;
    int8_t* dstA = sA + stage * sA_stage_bytes;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * kGemmThreads;
      const int r = idx >> 2;
      const int c16 = (idx & 3) * 16;
      const bool valid = (m0 + r < M) && (k0 + c16 < K_g);
      const void* src = valid ? (a_g + (m0 + r) * a_row_stride + k0 + c16) : nullptr;
      cp_async16_pred(smem_u32_addr(dstA + r * kGemmAStride + c16), src, valid);
    }

    if (code_id == kPlain8) {
      uint8_t* dstB = sB_plain8 + stage * (kGemmBN * kGemmAStride);
      const uint8_t* w_u8 = static_cast<const uint8_t*>(weights);
#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * kGemmThreads;
        const int r = idx >> 2;
        const int c16 = (idx & 3) * 16;
        const bool valid = (n0 + r < N_g) && (k0 + c16 < K_g);
        const void* src = valid ? (w_u8 + (n0 + r) * K_g + k0 + c16) : nullptr;
        cp_async16_pred(smem_u32_addr(dstB + r * kGemmAStride + c16), src, valid);
      }
    } else {
      const int chunks_per_tile = W / 4;
      const int total_chunks = 32 * chunks_per_tile;
      uint32_t* dstW = sW_packed + stage * (32 * W);
      const uint32_t* w_u32 = static_cast<const uint32_t*>(weights);
      const int64_t n_tile_base = n0 / 16;
      const int64_t k_tile_base = k0 / 16;
      for (int idx = tid; idx < total_chunks; idx += kGemmThreads) {
        const int tile_flat = idx / chunks_per_tile;
        const int chunk = idx % chunks_per_tile;
        const int n_loc = tile_flat >> 2;
        const int kt = tile_flat & 3;
        const bool valid = (n_tile_base + n_loc < tiles_n) && (k_tile_base + kt < tiles_k);
        const void* src = valid
                              ? reinterpret_cast<const uint4*>(
                                    w_u32 + ((n_tile_base + n_loc) * tiles_k +
                                             (k_tile_base + kt)) *
                                                W) +
                                    chunk
                              : nullptr;
        cp_async16_pred(smem_u32_addr(dstW + tile_flat * W + chunk * 4), src, valid);
      }
    }
    cp_async_commit_group();
  };

  const int preload = static_cast<int>((kGemmStages - 1) < k_stages ? (kGemmStages - 1) : k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  int32_t acc[2][4][2][4] = {};

  for (int64_t ks_idx = 0; ks_idx < k_stages; ++ks_idx) {
    const int stage = static_cast<int>(ks_idx % kGemmStages);
    const int64_t next_idx = ks_idx + (kGemmStages - 1);
    if (next_idx < k_stages) {
      issue_stage(next_idx, static_cast<int>(next_idx % kGemmStages));
    }
    if (next_idx < k_stages) {
      cp_async_wait_group<kGemmStages - 2>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();

    const int8_t* curA = sA + stage * sA_stage_bytes;
    const uint8_t* curB_plain8 = sB_plain8 + stage * (kGemmBN * kGemmAStride);
    const uint32_t* curW_packed = sW_packed + stage * (32 * W);
    const int64_t k_tile_base = ks_idx * 4;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int64_t k_tile0 = k_tile_base + 2 * ks;
      if (k_tile0 >= tiles_k) break;
      const bool has_second = (k_tile0 + 1) < tiles_k;
      const int k_off = ks * 32;

      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r_base = wm * 32 + mi * 16;
        a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kGemmAStride + k_off + col4]);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kGemmAStride + k_off + col4]);
        a_frag[mi][2] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kGemmAStride + k_off + 16 + col4]) : 0u;
        a_frag[mi][3] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kGemmAStride + k_off + 16 + col4]) : 0u;
      }

#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int n_loc = wn * 4 + ti;
        uint32_t b0_top, b1_top, b0_bot, b1_bot;
        if (code_id == kPlain8) {
          const int n_row0 = n_loc * 16 + group;
          const int n_row1 = n_loc * 16 + 8 + group;
          b0_top = *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row0 * kGemmAStride + k_off + col4]);
          b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row0 * kGemmAStride + k_off + 16 + col4]) : 0u;
          b0_bot = *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row1 * kGemmAStride + k_off + col4]);
          b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[n_row1 * kGemmAStride + k_off + 16 + col4]) : 0u;
        } else {
          const uint32_t* w0 = curW_packed + (n_loc * 4 + 2 * ks) * W;
          const uint32_t* w1 = curW_packed + (n_loc * 4 + 2 * ks + 1) * W;
          b0_top = decode_tile256_step_runtime(w0, lane, code_id);
          b1_top = has_second ? decode_tile256_step_runtime(w1, lane, code_id) : 0u;
          b0_bot = decode_tile256_step_runtime(w0, 32 + lane, code_id);
          b1_bot = has_second ? decode_tile256_step_runtime(w1, 32 + lane, code_id) : 0u;
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k32_s8_u8(acc[mi][ti][0], a_frag[mi], b0_top, b1_top);
          mma_m16n8k32_s8_u8(acc[mi][ti][1], a_frag[mi], b0_bot, b1_bot);
        }
      }
    }
    __syncthreads();
  }

  float* s_out = reinterpret_cast<float*>(smem);
  const int col_pair = (lane & 3) * 2;
  for (int half_m = 0; half_m < 2; ++half_m) {
    const int64_t half_m0 = m0 + half_m * 64;
    if (half_m0 >= M) break;
    const int valid_rows = static_cast<int>(64 < (M - half_m0) ? 64 : (M - half_m0));

    if ((wm >> 1) == half_m) {
      const int local_wm = wm & 1;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int lr0 = local_wm * 32 + mi * 16 + group;
        const int lr1 = lr0 + 8;
        const int64_t gr0 = half_m0 + lr0;
        const int64_t gr1 = half_m0 + lr1;
        const float am0 = (gr0 < M) ? amax_g[gr0 * G] : 0.0f;
        const float am1 = (gr1 < M) ? amax_g[gr1 * G] : 0.0f;
        const int32_t sa0 = (gr0 < M) ? sum_g[gr0 * G] : 0;
        const int32_t sa1 = (gr1 < M) ? sum_g[gr1 * G] : 0;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int lc0 = (wn * 4 + ti) * 16 + sub * 8 + col_pair;
            const int lc1 = lc0 + 1;
            const int64_t gc0 = n0 + lc0;
            if (gc0 < N_g) {
              const float sr0 = __half2float(s_row[gc0]);
              const float sr1 = __half2float(s_row[gc0 + 1]);
              if (gr0 < M) {
                s_out[lr0 * kGemmOutStride + lc0] =
                    fitq_a8_epilogue_val(acc[mi][ti][sub][0], sa0, c256, am0, unit, sr0, code_id);
                s_out[lr0 * kGemmOutStride + lc1] =
                    fitq_a8_epilogue_val(acc[mi][ti][sub][1], sa0, c256, am0, unit, sr1, code_id);
              }
              if (gr1 < M) {
                s_out[lr1 * kGemmOutStride + lc0] =
                    fitq_a8_epilogue_val(acc[mi][ti][sub][2], sa1, c256, am1, unit, sr0, code_id);
                s_out[lr1 * kGemmOutStride + lc1] =
                    fitq_a8_epilogue_val(acc[mi][ti][sub][3], sa1, c256, am1, unit, sr1, code_id);
              }
            }
          }
        }
      }
    }
    __syncthreads();

    epilogue_rot_out_and_store_strided<OutT, kGemmOutStride>(
        s_out, valid_rows, static_cast<int>(n0), static_cast<int>(N_g),
        rot_out, out_signs, out_g, half_m0, out_row_stride, tid, kGemmWarps);
    __syncthreads();
  }
}

template <int kCodeId, int kBM, typename OutT>
void launch_gemm_bm(
    const int8_t* a_i8, const float* amax, const int32_t* sum_a,
    const void* weights, const __half* s_row, int64_t M, int64_t N, int64_t K,
    float unit, int rot_out, const uint32_t* out_signs, OutT* out,
    cudaStream_t stream) {
  constexpr size_t smem_bytes = gemm_dense_smem_bytes<kCodeId, kBM>();
  if constexpr (smem_bytes > 48 * 1024 - 256) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        gemm_a8_kernel<kCodeId, kBM, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
  const dim3 grid(static_cast<unsigned int>((N + kGemmBN - 1) / kGemmBN),
                  static_cast<unsigned int>((M + kBM - 1) / kBM));
  gemm_a8_kernel<kCodeId, kBM, OutT><<<grid, kGemmThreads, smem_bytes, stream>>>(
      a_i8, amax, sum_a, weights, s_row, M, N, K, unit, rot_out, out_signs, out,
      K, 1, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int kCodeId, typename OutT>
void launch_gemm_typed(
    const int8_t* a_i8, const float* amax, const int32_t* sum_a,
    const void* weights, const __half* s_row, int64_t M, int64_t N, int64_t K,
    float unit, int rot_out, const uint32_t* out_signs, OutT* out,
    cudaStream_t stream) {
  const int64_t tiles_n = (N + kGemmBN - 1) / kGemmBN;
  const int64_t tiles_m128 = (M + 127) / 128;
  if (M >= 128 && tiles_m128 * tiles_n >= 148) {
    launch_gemm_bm<kCodeId, 128, OutT>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, unit, rot_out, out_signs, out, stream);
  } else {
    launch_gemm_bm<kCodeId, 64, OutT>(
        a_i8, amax, sum_a, weights, s_row, M, N, K, unit, rot_out, out_signs, out, stream);
  }
}

}  // namespace

int64_t fitq_gemm_workspace_size(int64_t max_rows, int64_t n, int64_t k) {
  TORCH_CHECK(max_rows >= 0 && n > 0 && k > 0, "Invalid workspace dimensions");
  // Space for a_i8 (padded to 16B) + amax + sum_a + split-K partials (for M <= 16)
  const int64_t a_words = (checked_mul(max_rows, k) + 15) / 16 * 4;
  const int64_t stat_words = checked_mul((max_rows + 3) / 4 * 4, 2);
  const int64_t split_rows = std::min<int64_t>(max_rows, 16);
  const int64_t partial_words = checked_mul(32, checked_mul(split_rows, n));
  return std::max<int64_t>(1, checked_add(checked_add(a_words, stat_words), partial_words));
}

void fitq_gemm_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_out, c10::optional<torch::Tensor> out_signs, torch::Tensor out,
    torch::Tensor workspace) {
  TORCH_CHECK(is_matrix_code(code_id), "Invalid matrix code_id: ", code_id);
  TORCH_CHECK(a_i8.is_cuda() && a_i8.dim() == 2, "a_i8 must be CUDA 2D [M, K]");
  check_cuda_tensor(a_i8, a_i8, at::kChar, "a_i8");
  const int64_t M = a_i8.size(0);
  const int64_t K = a_i8.size(1);
  TORCH_CHECK(K > 0 && K % 16 == 0, "K must be a positive multiple of 16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_i8.data_ptr()) & 15) == 0,
              "a_i8 must be 16-byte aligned");

  check_cuda_tensor(amax, a_i8, at::kFloat, "amax");
  TORCH_CHECK(amax.dim() == 1 && amax.size(0) == M, "amax shape mismatch");
  check_cuda_tensor(sum_a, a_i8, at::kInt, "sum_a");
  TORCH_CHECK(sum_a.dim() == 1 && sum_a.size(0) == M, "sum_a shape mismatch");
  check_cuda_tensor(s_row, a_i8, at::kHalf, "s_row");
  TORCH_CHECK(s_row.dim() == 1, "s_row must be 1D");
  const int64_t N = s_row.size(0);
  TORCH_CHECK(N > 0 && N % 16 == 0, "N must be a positive multiple of 16");
  TORCH_CHECK(is_power_of_two(rot_out) && rot_out >= 1 && rot_out <= 128 && N % rot_out == 0,
              "rot_out must be power of 2 in 1..128 dividing N");

  if (code_id == kPlain8) {
    check_cuda_tensor(weights, a_i8, at::kByte, "weights");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == N && weights.size(1) == K,
                "plain8 weights shape mismatch");
  } else {
    const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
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

  const c10::cuda::CUDAGuard device_guard(a_i8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto dispatch_out = [&](auto* out_ptr) {
    using OutT = std::remove_pointer_t<decltype(out_ptr)>;
    const int8_t* a_ptr = a_i8.data_ptr<int8_t>();
    const float* am_ptr = amax.data_ptr<float>();
    const int32_t* sa_ptr = sum_a.data_ptr<int32_t>();
    const void* w_ptr = weights.data_ptr();
    const __half* sr_ptr = reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>());
    const float unit_f = static_cast<float>(unit);

    switch (code_id) {
      case kT2:
        launch_gemm_typed<kT2, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT2p5:
        launch_gemm_typed<kT2p5, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT3:
        launch_gemm_typed<kT3, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT3p5:
        launch_gemm_typed<kT3p5, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT4:
        launch_gemm_typed<kT4, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT5:
        launch_gemm_typed<kT5, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kT6:
        launch_gemm_typed<kT6, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      case kPlain8:
        launch_gemm_typed<kPlain8, OutT>(a_ptr, am_ptr, sa_ptr, w_ptr, sr_ptr, M, N, K, unit_f, static_cast<int>(rot_out), out_signs_ptr, out_ptr, stream);
        break;
      default:
        TORCH_CHECK(false, "Unsupported code_id: ", code_id);
    }
  };

  if (out.scalar_type() == at::kFloat) {
    dispatch_out(out.data_ptr<float>());
  } else {
    dispatch_out(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
}

void fitq_grouped_gemm_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor group_ptrs, torch::Tensor group_meta, torch::Tensor group_units,
    torch::Tensor out, torch::Tensor workspace) {
  TORCH_CHECK(a_i8.is_cuda() && a_i8.dim() == 3, "a_i8 must be CUDA 3D [M, G, K_g]");
  check_cuda_tensor(a_i8, a_i8, at::kChar, "a_i8");
  const int64_t M = a_i8.size(0);
  const int64_t G = a_i8.size(1);
  const int64_t K_g = a_i8.size(2);
  TORCH_CHECK(G > 0 && K_g > 0 && K_g % 16 == 0, "Invalid G or K_g");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_i8.data_ptr()) & 15) == 0,
              "a_i8 must be 16-byte aligned");

  check_cuda_tensor(amax, a_i8, at::kFloat, "amax");
  TORCH_CHECK(amax.dim() == 2 && amax.size(0) == M && amax.size(1) == G, "amax shape mismatch");
  check_cuda_tensor(sum_a, a_i8, at::kInt, "sum_a");
  TORCH_CHECK(sum_a.dim() == 2 && sum_a.size(0) == M && sum_a.size(1) == G, "sum_a shape mismatch");

  check_cuda_tensor(group_ptrs, a_i8, at::kLong, "group_ptrs");
  TORCH_CHECK(group_ptrs.dim() == 2 && group_ptrs.size(0) == G && group_ptrs.size(1) == 3,
              "group_ptrs must be [G, 3] int64");
  check_cuda_tensor(group_meta, a_i8, at::kLong, "group_meta");
  TORCH_CHECK(group_meta.dim() == 2 && group_meta.size(0) == G && group_meta.size(1) == 5,
              "group_meta must be [G, 5] int64");
  check_cuda_tensor(group_units, a_i8, at::kFloat, "group_units");
  TORCH_CHECK(group_units.dim() == 1 && group_units.size(0) == G, "group_units must be [G] float32");

  check_linear_out(out, a_i8);
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) % G == 0,
              "out must be [M, G * N_g]");
  const int64_t N_g = out.size(1) / G;
  TORCH_CHECK(N_g > 0 && N_g % 16 == 0, "N_g must be positive multiple of 16");
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == a_i8.device() && workspace.is_contiguous(),
              "workspace must be contiguous CUDA tensor");
  check_mutations(out, workspace, {&a_i8, &amax, &sum_a, &group_ptrs, &group_meta, &group_units});

  if (M == 0) return;

  const c10::cuda::CUDAGuard device_guard(a_i8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Max shared memory across both packed (t6) and plain8
  const size_t smem_bytes = std::max(gemm_smem_bytes<kT6>(), gemm_smem_bytes<kPlain8>());
  const dim3 grid(static_cast<unsigned int>((N_g + kGemmBN - 1) / kGemmBN),
                  static_cast<unsigned int>((M + kGemmBM - 1) / kGemmBM),
                  static_cast<unsigned int>(G));

  auto launch = [&](auto* out_ptr) {
    using OutT = std::remove_pointer_t<decltype(out_ptr)>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        grouped_gemm_a8_kernel<OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    grouped_gemm_a8_kernel<OutT><<<grid, kGemmThreads, smem_bytes, stream>>>(
        a_i8.data_ptr<int8_t>(), amax.data_ptr<float>(), sum_a.data_ptr<int32_t>(),
        group_ptrs.data_ptr<int64_t>(), group_meta.data_ptr<int64_t>(),
        group_units.data_ptr<float>(), M, G, out_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (out.scalar_type() == at::kFloat) {
    launch(out.data_ptr<float>());
  } else {
    launch(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
}

}  // namespace fitq
