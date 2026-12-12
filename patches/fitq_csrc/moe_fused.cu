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

constexpr int kMoeBK = 64;
constexpr int kMoeBN = 128;
constexpr int kMoeAStride = kMoeBK + 16;  // 80
constexpr int kMoeOutStride = kMoeBN + 4;  // 132
constexpr int kMoeStages = 3;

struct MoeRouteLayout {
  static constexpr int64_t kHeader = 4;
  static int64_t sorted_offset() { return kHeader; }
  static int64_t sorted_experts_offset(int64_t A) {
    return sorted_offset() + (A + 3) / 4 * 4;
  }
  static int64_t assign_to_sorted_offset(int64_t A) {
    return sorted_experts_offset(A) + (A + 3) / 4 * 4;
  }
  static int64_t tiles_offset(int64_t A) {
    return assign_to_sorted_offset(A) + (A + 3) / 4 * 4;
  }
  static int64_t total_ints(int64_t A) {
    return tiles_offset(A) + A * 4;
  }
};

__device__ __forceinline__ int64_t read_int_idx(const void* ptr, bool wide, int64_t i) {
  return wide ? static_cast<const int64_t*>(ptr)[i]
              : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ void block_scan2_512(
    int a, int b, int& a_before, int& b_before, int& a_total, int& b_total) {
  __shared__ int warp_a[16];
  __shared__ int warp_b[16];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int x = a;
  int y = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int xu = __shfl_up_sync(0xffffffffu, x, d);
    const int yu = __shfl_up_sync(0xffffffffu, y, d);
    if (lane >= d) {
      x += xu;
      y += yu;
    }
  }
  if (lane == 31) {
    warp_a[warp] = x;
    warp_b[warp] = y;
  }
  __syncthreads();
  if (warp == 0) {
    int wx = (lane < 16) ? warp_a[lane] : 0;
    int wy = (lane < 16) ? warp_b[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int xu = __shfl_up_sync(0xffffffffu, wx, d);
      const int yu = __shfl_up_sync(0xffffffffu, wy, d);
      if (lane >= d) {
        wx += xu;
        wy += yu;
      }
    }
    if (lane < 16) {
      warp_a[lane] = wx;
      warp_b[lane] = wy;
    }
  }
  __syncthreads();
  a_before = x - a + (warp > 0 ? warp_a[warp - 1] : 0);
  b_before = y - b + (warp > 0 ? warp_b[warp - 1] : 0);
  a_total = warp_a[15];
  b_total = warp_b[15];
}

__global__ void moe_route_kernel(
    const void* __restrict__ topk_ids,
    bool ids64,
    const void* __restrict__ expert_map,
    bool map64,
    int64_t assignments,
    int64_t global_experts,
    int local_experts,
    int block_rows,
    int32_t* __restrict__ table,
    int64_t A_cap) {
  extern __shared__ int route_smem[];
  int* cursor = route_smem;
  int* row_begin = cursor + local_experts;
  int* tile_begin = row_begin + local_experts;

  for (int e = threadIdx.x; e < local_experts; e += blockDim.x) cursor[e] = 0;
  __syncthreads();

  const int64_t off_sorted = 4;
  const int64_t stride_a = (A_cap + 3) / 4 * 4;
  const int64_t off_experts = off_sorted + stride_a;
  const int64_t off_a2s = off_experts + stride_a;
  const int64_t off_tiles = off_a2s + stride_a;

  int32_t* sorted = table + off_sorted;
  int32_t* sorted_experts = table + off_experts;
  int32_t* assign_to_sorted = table + off_a2s;
  int4* tile_table = reinterpret_cast<int4*>(table + off_tiles);

  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t g = read_int_idx(topk_ids, ids64, a);
    int local = -1;
    if (g >= 0 && g < global_experts) {
      const int64_t mapped = read_int_idx(expert_map, map64, g);
      if (mapped >= 0 && mapped < local_experts) local = static_cast<int>(mapped);
    }
    assign_to_sorted[a] = local;  // temporarily stores local expert
    if (local >= 0) atomicAdd(&cursor[local], 1);
  }
  __syncthreads();

  const int per = (local_experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(local_experts, static_cast<int>(threadIdx.x) * per);
  const int e1 = min(local_experts, e0 + per);
  int rows = 0;
  int tiles = 0;
  for (int e = e0; e < e1; ++e) {
    rows += cursor[e];
    tiles += (cursor[e] + block_rows - 1) / block_rows;
  }
  int row_at = 0, tile_at = 0, row_total = 0, tile_total = 0;
  block_scan2_512(rows, tiles, row_at, tile_at, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    const int cnt = cursor[e];
    row_begin[e] = row_at;
    tile_begin[e] = tile_at;
    cursor[e] = row_at;
    row_at += cnt;
    tile_at += (cnt + block_rows - 1) / block_rows;
  }
  if (threadIdx.x == 0) {
    tile_begin[local_experts] = tile_total;
    table[0] = row_total;
    table[1] = tile_total;
  }
  __syncthreads();

  for (int t = threadIdx.x; t < tile_total; t += blockDim.x) {
    int lo = 0;
    int hi = local_experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (tile_begin[mid] <= t) lo = mid;
      else hi = mid;
    }
    const int first = row_begin[lo] + (t - tile_begin[lo]) * block_rows;
    const int end = (lo + 1 < local_experts) ? row_begin[lo + 1] : row_total;
    tile_table[t] = make_int4(lo, first, min(block_rows, end - first), 0);
  }

  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int e = assign_to_sorted[a];
    if (e >= 0) {
      const int pos = atomicAdd(&cursor[e], 1);
      sorted[pos] = static_cast<int32_t>(a);
      sorted_experts[pos] = e;
      assign_to_sorted[a] = pos;
    } else {
      assign_to_sorted[a] = -1;
    }
  }
}

__device__ __forceinline__ uint32_t smem_u32_m(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_m(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit_m() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_m() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_m(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k64_u4_m(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kCodeId>
struct MoeCodeConst {
  static constexpr int kW =
      (kCodeId == kT2)     ? 16
      : (kCodeId == kT2p5) ? 20
      : (kCodeId == kT3)   ? 24
      : (kCodeId == kT3p5) ? 28
      : (kCodeId == kT4)   ? 32
      : (kCodeId == kT5)   ? 40
      : (kCodeId == kT6)   ? 48
                           : 0;
  static constexpr int kC256 =
      (kCodeId == kT2 || kCodeId == kT2p5 || kCodeId == kT3) ? 32347
      : (kCodeId == kT3p5)                                   ? 5376
      : (kCodeId == kT4)                                     ? 7296
      : (kCodeId == kT5)                                     ? 29312
      : (kCodeId == kT6)                                     ? 28800
                                                             : 32768;
};

// High-occupancy warp-independent N16 MMA m16n8k32 + 3-stage cp.async MoE path for small M_e (<=4).
// 4 warps (128 threads) cooperate along K for 1 N16 tile with zero K-loop __syncthreads.
template <int kCodeId, int kMaxM, bool kAtomicAdd>
__device__ __forceinline__ void moe_mma_k16_tile(
    unsigned char* raw_smem,
    int32_t (&s_red)[4][kMaxM][16],
    const int8_t* __restrict__ a_i8,
    const void* __restrict__ weights,
    int64_t K_dim,
    int64_t N_dim,
    int64_t ni,
    int row_start,
    int row_count,
    const int64_t* r_idx,
    int64_t step_begin,
    int64_t step_end,
    int32_t* __restrict__ stage_i32) {
  constexpr int kW = MoeCodeConst<kCodeId>::kW;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col4 = (lane & 3) * 4;
  const int group = lane >> 2;
  const int64_t tiles_k = K_dim / 16;

  int32_t acc[2][4] = {};

  if constexpr (kCodeId == kPlain8) {
    auto (*sB)[2][16][48] = reinterpret_cast<uint8_t (*)[2][16][48]>(raw_smem);
    const uint8_t* w_u8 = static_cast<const uint8_t*>(weights);
    const int64_t n0 = ni * 16;
    auto issue_p8 = [&](int64_t step_idx, int stage) {
      const int64_t k0 = step_idx * 32;
      const int r = lane >> 1;
      const int c16 = (lane & 1) * 16;
      const bool valid = (k0 + c16 < K_dim);
      const void* src = valid ? (w_u8 + (n0 + r) * K_dim + k0 + c16) : nullptr;
      cp_async16_m(smem_u32_m(&sB[warp][stage][r][c16]), src, valid);
      cp_async_commit_m();
    };

    const int64_t st0 = step_begin + warp;
    if (st0 < step_end) {
      issue_p8(st0, 0);
    }
    for (int64_t st = st0, it = 0; st < step_end; st += 4, ++it) {
      const int stage = static_cast<int>(it & 1);
      if (st + 4 < step_end) {
        issue_p8(st + 4, stage ^ 1);
        cp_async_wait_m<1>();
      } else {
        cp_async_wait_m<0>();
      }
      __syncwarp();

      const int64_t k0 = st * 32;
      const bool has_second = (st * 2 + 1) < tiles_k;
      uint32_t a_frag[4] = {};
      if (group < row_count) {
        const int8_t* a_row = a_i8 + r_idx[group] * K_dim + k0;
        a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row + col4));
        if (has_second) {
          a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row + 16 + col4));
        }
      }
      const uint32_t b0_top = *reinterpret_cast<const uint32_t*>(&sB[warp][stage][group][col4]);
      const uint32_t b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&sB[warp][stage][group][16 + col4]) : 0u;
      const uint32_t b0_bot = *reinterpret_cast<const uint32_t*>(&sB[warp][stage][8 + group][col4]);
      const uint32_t b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&sB[warp][stage][8 + group][16 + col4]) : 0u;
      mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
      mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
      __syncwarp();
    }
  } else {
    constexpr int kChunksPerTile = kW / 4;
    auto (*sW)[3][2 * kW] = reinterpret_cast<uint32_t (*)[3][2 * kW]>(raw_smem);
    const uint32_t* w_base = static_cast<const uint32_t*>(weights) + ni * tiles_k * kW;

    auto issue_pk = [&](int64_t step_idx, int stage) {
      const int64_t kt0 = step_idx * 2;
      if (lane < 2 * kChunksPerTile) {
        const int kt_loc = (lane >= kChunksPerTile) ? 1 : 0;
        const int chunk = lane - kt_loc * kChunksPerTile;
        const bool valid = (kt0 + kt_loc < tiles_k);
        const void* src = valid ? reinterpret_cast<const uint4*>(w_base + (kt0 + kt_loc) * kW) + chunk : nullptr;
        cp_async16_m(smem_u32_m(&sW[warp][stage][kt_loc * kW + chunk * 4]), src, valid);
      }
      cp_async_commit_m();
    };

    const int64_t st0 = step_begin + warp;
    if (st0 < step_end) {
      issue_pk(st0, 0);
    }
    if (st0 + 4 < step_end) {
      issue_pk(st0 + 4, 1);
    }

    if constexpr (kCodeId == kT4) {
      if (row_count <= 3) {
        const int tok_r = group >> 1;
        const bool has_tok = tok_r < row_count;
        const int8_t* xrow_ptr = has_tok ? (a_i8 + r_idx[tok_r] * K_dim) : nullptr;
        const uint32_t sh_x = (group & 1) ? 4u : 0u;
        const uint32_t keep_x = has_tok ? 0xFFFFFFFFu : 0u;
        const uint32_t ones_x = (group == 6) ? 0x11111111u : 0u;
        const int phase = lane & 3;
        const uint32_t k0_val = fitq_k0(phase);
        const uint32_t k1_val = fitq_k1(phase);
        const int fsh = 6 - 2 * phase;
        const int fidx = 16 + (lane >> 2);
        const int fidx_b = 24 + (lane >> 2);
        int32_t acc_u4[4] = {};

        int stage = 0;
        for (int64_t st = st0; st < step_end; st += 4) {
          if (st + 8 < step_end) {
            const int next_stage = (stage + 2 >= 3) ? (stage - 1) : (stage + 2);
            issue_pk(st + 8, next_stage);
            cp_async_wait_m<2>();
          } else if (st + 4 < step_end) {
            cp_async_wait_m<1>();
          } else {
            cp_async_wait_m<0>();
          }
          __syncwarp();

          const int64_t k0 = st * 32;
          const bool has_second = (st * 2 + 1) < tiles_k;
          const uint32_t xs0 = has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + col4)) : 0u;
          const uint32_t v0 = ((xs0 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
          const uint32_t bd0 = ((v0 * 0x11u) & keep_x) | ones_x;
          uint32_t bd1 = 0u;
          if (has_second) {
            const uint32_t xs1 = has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + 16 + col4)) : 0u;
            const uint32_t v1 = ((xs1 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
            bd1 = ((v1 * 0x11u) & keep_x) | ones_x;
          }

          const uint32_t* w0 = &sW[warp][stage][0];
          const uint32_t* w1 = &sW[warp][stage][kW];
          const uint32_t x00 = extract_window_tile256<kT4>(w0, lane);
          const uint32_t x10 = extract_window_tile256<kT4>(w0, 32 + lane);
          const uint32_t wf00 = w0[fidx];
          const uint32_t wf10 = w0[fidx_b];
          uint32_t aA[4] = {x00 * k0_val, x10 * k0_val, 0u, 0u};
          uint32_t aB[4] = {
              ((x00 * k1_val) & 0x0F0F0F0Fu) | ((wf00 << fsh) & 0xC0C0C0C0u),
              ((x10 * k1_val) & 0x0F0F0F0Fu) | ((wf10 << fsh) & 0xC0C0C0C0u),
              0u, 0u};
          if (has_second) {
            const uint32_t x01 = extract_window_tile256<kT4>(w1, lane);
            const uint32_t x11 = extract_window_tile256<kT4>(w1, 32 + lane);
            const uint32_t wf01 = w1[fidx];
            const uint32_t wf11 = w1[fidx_b];
            aA[2] = x01 * k0_val;
            aA[3] = x11 * k0_val;
            aB[2] = ((x01 * k1_val) & 0x0F0F0F0Fu) | ((wf01 << fsh) & 0xC0C0C0C0u);
            aB[3] = ((x11 * k1_val) & 0x0F0F0F0Fu) | ((wf11 << fsh) & 0xC0C0C0C0u);
          }
          mma_m16n8k64_u4_m(acc_u4, aA, bd0, bd1);
          mma_m16n8k64_u4_m(acc_u4, aB, bd0, bd1);
          __syncwarp();
          stage = (stage == 2) ? 0 : (stage + 1);
        }

        __syncthreads();
        const int32_t o0 = __shfl_sync(0xffffffffu, acc_u4[0], (lane & ~3) | 3);
        const int32_t o1 = __shfl_sync(0xffffffffu, acc_u4[2], (lane & ~3) | 3);
        const int t_slot = lane & 3;
        if (t_slot < row_count) {
          s_red[warp][t_slot][group] = acc_u4[0] + (acc_u4[1] << 4) - (o0 << 7);
          s_red[warp][t_slot][8 + group] = acc_u4[2] + (acc_u4[3] << 4) - (o1 << 7);
        }
        __syncthreads();

        if (tid < row_count * 16) {
          const int m = tid >> 4;
          const int nr = tid & 15;
          const int32_t total =
              s_red[0][m][nr] + s_red[1][m][nr] + s_red[2][m][nr] + s_red[3][m][nr];
          int32_t* dst = stage_i32 + static_cast<int64_t>(row_start + m) * N_dim + ni * 16 + nr;
          if constexpr (kAtomicAdd) {
            atomicAdd(dst, total);
          } else {
            *dst = total;
          }
        }
        __syncthreads();
        return;
      }
    }

    int stage = 0;
    for (int64_t st = st0; st < step_end; st += 4) {
      if (st + 8 < step_end) {
        const int next_stage = (stage + 2 >= 3) ? (stage - 1) : (stage + 2);
        issue_pk(st + 8, next_stage);
        cp_async_wait_m<2>();
      } else if (st + 4 < step_end) {
        cp_async_wait_m<1>();
      } else {
        cp_async_wait_m<0>();
      }
      __syncwarp();

      const int64_t k0 = st * 32;
      const bool has_second = (st * 2 + 1) < tiles_k;
      uint32_t a_frag[4] = {};
      if (group < row_count) {
        const int8_t* a_row = a_i8 + r_idx[group] * K_dim + k0;
        a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row + col4));
        if (has_second) {
          a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row + 16 + col4));
        }
      }

      const uint32_t* w0 = &sW[warp][stage][0];
      const uint32_t* w1 = &sW[warp][stage][kW];
      const uint32_t b0_top = decode_tile256_step<kCodeId>(w0, lane);
      const uint32_t b1_top = has_second ? decode_tile256_step<kCodeId>(w1, lane) : 0u;
      const uint32_t b0_bot = decode_tile256_step<kCodeId>(w0, 32 + lane);
      const uint32_t b1_bot = has_second ? decode_tile256_step<kCodeId>(w1, 32 + lane) : 0u;

      mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
      mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
      __syncwarp();
      stage = (stage == 2) ? 0 : (stage + 1);
    }
  }

  __syncthreads();

  if (group < row_count) {
    const int col_pair = (lane & 3) * 2;
    s_red[warp][group][col_pair] = acc[0][0];
    s_red[warp][group][col_pair + 1] = acc[0][1];
    s_red[warp][group][8 + col_pair] = acc[1][0];
    s_red[warp][group][8 + col_pair + 1] = acc[1][1];
  }
  __syncthreads();

  if (tid < row_count * 16) {
    const int m = tid >> 4;
    const int nr = tid & 15;
    const int32_t total =
        s_red[0][m][nr] + s_red[1][m][nr] + s_red[2][m][nr] + s_red[3][m][nr];
    int32_t* dst = stage_i32 + static_cast<int64_t>(row_start + m) * N_dim + ni * 16 + nr;
    if constexpr (kAtomicAdd) {
      atomicAdd(dst, total);
    } else {
      *dst = total;
    }
  }
  __syncthreads();
}

template <int kCodeId, bool kAtomicAdd>
__device__ __forceinline__ void moe_mma_k16_dispatch_m(
    unsigned char* raw_smem,
    int32_t (&s_red)[4][4][16],
    const int8_t* __restrict__ a_i8,
    const void* __restrict__ weights,
    int64_t K_dim,
    int64_t N_dim,
    int64_t ni,
    int row_start,
    int row_count,
    const int64_t* r_idx,
    int64_t step_begin,
    int64_t step_end,
    int32_t* __restrict__ stage_i32) {
  if (row_count == 1) {
    int32_t (&s_red1)[4][1][16] = *reinterpret_cast<int32_t (*)[4][1][16]>(s_red);
    moe_mma_k16_tile<kCodeId, 1, kAtomicAdd>(
        raw_smem, s_red1, a_i8, weights, K_dim, N_dim, ni, row_start, row_count,
        r_idx, step_begin, step_end, stage_i32);
  } else {
    moe_mma_k16_tile<kCodeId, 4, kAtomicAdd>(
        raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count,
        r_idx, step_begin, step_end, stage_i32);
  }
}

template <int kCodeId, int kMaxM, bool kAtomicAdd>
__global__ void __launch_bounds__(128) moe_mma_k16_code_kernel(
    const int8_t* __restrict__ a_i8,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    int splits,
    int32_t* __restrict__ stage_i32) {
  constexpr int kW = MoeCodeConst<kCodeId>::kW;
  constexpr size_t kSmemWBytes =
      (kCodeId == kPlain8) ? (4 * 2 * 16 * 48) : (4 * 3 * 2 * kW * sizeof(uint32_t));
  __shared__ __align__(16) unsigned char raw_smem[kSmemWBytes];
  __shared__ int32_t s_red[4][kMaxM][16];
  __shared__ int64_t s_row_idx[kMaxM];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t ni = blockIdx.x;
  const int split = blockIdx.z;
  if (ni * 16 >= N_dim || total_tiles <= 0) return;

  const int64_t tiles_k = K_dim / 16;
  const int64_t k32_steps = (tiles_k + 1) / 2;
  const int64_t step_begin = (k32_steps * split) / splits;
  const int64_t step_end = (k32_steps * (split + 1)) / splits;
  if (step_begin >= step_end) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);

    if (tid < row_count && tid < kMaxM) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    moe_mma_k16_tile<kCodeId, kMaxM, kAtomicAdd>(
        raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count,
        s_row_idx, step_begin, step_end, stage_i32);
  }
}

template <bool kAtomicAdd>
__global__ void __launch_bounds__(128) moe_mma_k16_kernel(
    const int8_t* __restrict__ a_i8,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    int splits,
    int32_t* __restrict__ stage_i32) {
  __shared__ __align__(16) unsigned char raw_smem[4 * 3 * 2 * 48 * sizeof(uint32_t)];
  __shared__ int32_t s_red[4][4][16];
  __shared__ int64_t s_row_idx[4];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t ni = blockIdx.x;
  const int split = blockIdx.z;
  if (ni * 16 >= N_dim || total_tiles <= 0) return;

  const int64_t tiles_k = K_dim / 16;
  const int64_t k32_steps = (tiles_k + 1) / 2;
  const int64_t step_begin = (k32_steps * split) / splits;
  const int64_t step_end = (k32_steps * (split + 1)) / splits;
  if (step_begin >= step_end) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);
    const int code_id = static_cast<int>(meta[0]);

    if (tid < row_count) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    switch (code_id) {
      case kT2:
        moe_mma_k16_dispatch_m<kT2, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT2p5:
        moe_mma_k16_dispatch_m<kT2p5, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT3:
        moe_mma_k16_dispatch_m<kT3, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT3p5:
        moe_mma_k16_dispatch_m<kT3p5, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT4:
        moe_mma_k16_dispatch_m<kT4, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT5:
        moe_mma_k16_dispatch_m<kT5, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kT6:
        moe_mma_k16_dispatch_m<kT6, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
      case kPlain8:
        moe_mma_k16_dispatch_m<kPlain8, kAtomicAdd>(raw_smem, s_red, a_i8, weights, K_dim, N_dim, ni, row_start, row_count, s_row_idx, step_begin, step_end, stage_i32);
        break;
    }
  }
}

// Epilogue for small-M int32 stage (s8.u8 unshifted MMA): applies c256/scale/unit, rot_out (1..128), out_signs -> BF16.
// Launch with 128 threads (4 warps/CTA): each warp handles 128 cols of row r = blockIdx.y * 4 + warp.
__global__ void __launch_bounds__(128) moe_dp4a_epilogue_kernel(
    const int32_t* __restrict__ stage_i32,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int32_t* __restrict__ sorted_experts,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_rows = route_table[0];
  const int r = static_cast<int>(blockIdx.y) * 4 + warp;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 128;
  if (r >= total_rows || n0 >= N_dim) return;

  const int local_e = sorted_experts[r];
  const int64_t stat_idx = gather_by_topk ? (sorted_assign_ids[r] / topk) : r;
  const float am = amax[stat_idx];

  const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
  const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
  const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
  const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
  const int code_id = static_cast<int>(meta[0]);
  const int rot_out = static_cast<int>(meta[4]);
  const int c256 = static_cast<int>(meta[5]);
  const int32_t sa = sum_a[stat_idx];
  const int eff_c256 = (code_id == kPlain8) ? 0 : c256;
  const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

  const int32_t* src_row = stage_i32 + static_cast<int64_t>(r) * N_dim + n0;
  __nv_bfloat16* dst_row = out + static_cast<int64_t>(r) * N_dim + n0;

  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lc = lane + 32 * i;
    const int64_t gc = n0 + lc;
    if (gc < N_dim) {
      const float sr = __half2float(s_row[gc]);
      v[i] = fitq_a8_epilogue_val(src_row[lc], sa, eff_c256, am, unit, sr, code_id);
    } else {
      v[i] = 0.0f;
    }
  }
  if (rot_out > 1) {
    hadamard_le128_warp(v, lane, rot_out);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lc = lane + 32 * i;
    const int64_t gc = n0 + lc;
    if (gc < N_dim) {
      float val = v[i];
      if (out_signs != nullptr) {
        const uint32_t bit = (out_signs[gc >> 5] >> (gc & 31)) & 1u;
        if (bit) val = -val;
      }
      dst_row[lc] = __float2bfloat16(val);
    }
  }
}

// Specialized u4 mma.m16n8k64 grouped MoE GEMM tile implementation for kT4.
// Replaces 36-op scalar decode_tile256_step<kT4> with direct 6-op u4 nibble extraction
// (4 tokens per MMA, SWAR + __dp4a sum_w computed once per N16 tile).
template <int kBM>
__device__ __noinline__ void moe_gemm_u4_tile_impl(
    unsigned char* smem,
    const int64_t* s_row_idx,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int rot_out,
    int64_t K_dim,
    int64_t N_dim,
    int64_t n0,
    int row_start,
    int row_count,
    __nv_bfloat16* __restrict__ out) {
  static_assert(kBM == 16 || kBM == 64 || kBM == 128, "Unsupported kBM for u4 MoE");
  constexpr int kWarps = (kBM == 128) ? 16 : ((kBM == 64) ? 8 : 4);
  constexpr int kThreads = kWarps * 32;
  constexpr int kWarpRows = (kBM == 16) ? 16 : 64;
  constexpr int kMGroups = kWarpRows / 4;
  constexpr int kWarpN16 = (kBM == 16) ? 2 : 1;
  constexpr int kW = MoeCodeConst<kT4>::kW;
  constexpr int kC256 = MoeCodeConst<kT4>::kC256;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (kBM == 128) ? (warp >> 3) : 0;
  const int wn = (kBM == 128) ? (warp & 7) : warp;
  const int group = lane >> 2;   // 0..7
  const int phase = lane & 3;    // 0..3
  const int col4 = phase * 4;
  const int tok_r = group >> 1;  // 0..3 within 4-token MMA block
  const uint32_t sh_x = (group & 1) ? 4u : 0u;
  const int row_base_warp = wm * kWarpRows;
  const bool warp_has_rows = (row_base_warp < row_count);

  int8_t* sA = reinterpret_cast<int8_t*>(smem);
  constexpr size_t sA_stage_bytes = kBM * kMoeAStride;
  uint32_t* sW_packed = reinterpret_cast<uint32_t*>(smem + kMoeStages * sA_stage_bytes);
  float* s_out = reinterpret_cast<float*>(smem);

  const int64_t k_stages = (K_dim + kMoeBK - 1) / kMoeBK;
  const int64_t tiles_k = K_dim / 16;
  const int64_t tiles_n = N_dim / 16;

  auto issue_stage = [&](int64_t ks_idx, int st) {
    const int64_t k0 = ks_idx * kMoeBK;
    int8_t* dstA = sA + st * sA_stage_bytes;
    constexpr int a_units = kBM * 4;
    for (int idx = tid; idx < a_units; idx += kThreads) {
      const int r = idx >> 2;
      const int c16 = (idx & 3) * 16;
      const bool valid = (r < row_count) && (k0 + c16 < K_dim);
      const void* src = valid ? (a_i8 + s_row_idx[r] * K_dim + k0 + c16) : nullptr;
      cp_async16_m(smem_u32_m(dstA + r * kMoeAStride + c16), src, valid);
    }

    constexpr int kChunksPerTile = kW / 4;  // 8
    constexpr int kTotalChunks = 32 * kChunksPerTile;  // 256
    uint32_t* dstW = sW_packed + st * (32 * kW);
    const uint32_t* w_u32 = static_cast<const uint32_t*>(weights);
    const int64_t n_tile_base = n0 / 16;
    const int64_t k_tile_base = k0 / 16;
    for (int idx = tid; idx < kTotalChunks; idx += kThreads) {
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
      cp_async16_m(smem_u32_m(dstW + tile_flat * kW + chunk * 4), src, valid);
    }
    cp_async_commit_m();
  };

  const int preload = static_cast<int>((kMoeStages - 1) < k_stages ? (kMoeStages - 1) : k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  int32_t acc[kMGroups][kWarpN16][4] = {};
  uint32_t sum_w_top[kWarpN16] = {};
  uint32_t sum_w_bot[kWarpN16] = {};
  const uint32_t k0_val = fitq_k0(phase);
  const uint32_t k1_val = fitq_k1(phase);
  const int fsh = 6 - 2 * phase;
  const int fidx = 16 + (lane >> 2);
  const int fidx_b = 24 + (lane >> 2);

  for (int64_t ks_idx = 0; ks_idx < k_stages; ++ks_idx) {
    const int st = static_cast<int>(ks_idx % kMoeStages);
    const int64_t next_idx = ks_idx + (kMoeStages - 1);
    if (next_idx < k_stages) {
      issue_stage(next_idx, static_cast<int>(next_idx % kMoeStages));
      cp_async_wait_m<kMoeStages - 2>();
    } else {
      cp_async_wait_m<0>();
    }
    __syncthreads();

    if (warp_has_rows) {
      const int8_t* curA = sA + st * sA_stage_bytes;
      const uint32_t* curW_packed = sW_packed + st * (32 * kW);
      const int64_t k_tile_base = ks_idx * 4;

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int64_t k_tile0 = k_tile_base + 2 * ks;
        if (k_tile0 >= tiles_k) break;
        const bool has_second = (k_tile0 + 1) < tiles_k;
        const int k_off = ks * 32;

        if constexpr (kBM == 16) {
          uint32_t bd0_arr[kMGroups];
          uint32_t bd1_arr[kMGroups];
#pragma unroll
          for (int mg = 0; mg < kMGroups; ++mg) {
            const int r = mg * 4 + tok_r;
            const bool valid_r = (r < row_count);
            if (valid_r) {
              const uint32_t xs0 =
                  *reinterpret_cast<const uint32_t*>(&curA[r * kMoeAStride + k_off + col4]);
              const uint32_t v0 = ((xs0 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
              bd0_arr[mg] = v0 * 0x11u;
              if (has_second) {
                const uint32_t xs1 =
                    *reinterpret_cast<const uint32_t*>(&curA[r * kMoeAStride + k_off + 16 + col4]);
                const uint32_t v1 = ((xs1 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
                bd1_arr[mg] = v1 * 0x11u;
              } else {
                bd1_arr[mg] = 0u;
              }
            } else {
              bd0_arr[mg] = 0u;
              bd1_arr[mg] = 0u;
            }
          }
#pragma unroll
          for (int ti = 0; ti < kWarpN16; ++ti) {
            const int n_loc = wn * kWarpN16 + ti;
            const uint32_t* w0 = curW_packed + (n_loc * 4 + 2 * ks) * kW;
            const uint32_t* w1 = curW_packed + (n_loc * 4 + 2 * ks + 1) * kW;
            const uint32_t x00 = extract_window_tile256<kT4>(w0, lane);
            const uint32_t x10 = extract_window_tile256<kT4>(w0, 32 + lane);
            const uint32_t wf00 = w0[fidx];
            const uint32_t wf10 = w0[fidx_b];
            uint32_t aA[4] = {x00 * k0_val, x10 * k0_val, 0u, 0u};
            uint32_t aB[4] = {
                ((x00 * k1_val) & 0x0F0F0F0Fu) | ((wf00 << fsh) & 0xC0C0C0C0u),
                ((x10 * k1_val) & 0x0F0F0F0Fu) | ((wf10 << fsh) & 0xC0C0C0C0u),
                0u, 0u};
            const uint32_t u0 = (aA[0] & 0x0F0F0F0Fu) + ((aA[0] >> 4) & 0x0F0F0F0Fu) +
                                (aB[0] & 0x0F0F0F0Fu) + ((aB[0] >> 4) & 0x0F0F0F0Fu);
            const uint32_t u1 = (aA[1] & 0x0F0F0F0Fu) + ((aA[1] >> 4) & 0x0F0F0F0Fu) +
                                (aB[1] & 0x0F0F0F0Fu) + ((aB[1] >> 4) & 0x0F0F0F0Fu);
            sum_w_top[ti] = __dp4a(u0, 0x01010101u, sum_w_top[ti]);
            sum_w_bot[ti] = __dp4a(u1, 0x01010101u, sum_w_bot[ti]);
            if (has_second) {
              const uint32_t x01 = extract_window_tile256<kT4>(w1, lane);
              const uint32_t x11 = extract_window_tile256<kT4>(w1, 32 + lane);
              const uint32_t wf01 = w1[fidx];
              const uint32_t wf11 = w1[fidx_b];
              aA[2] = x01 * k0_val;
              aA[3] = x11 * k0_val;
              aB[2] = ((x01 * k1_val) & 0x0F0F0F0Fu) | ((wf01 << fsh) & 0xC0C0C0C0u);
              aB[3] = ((x11 * k1_val) & 0x0F0F0F0Fu) | ((wf11 << fsh) & 0xC0C0C0C0u);
              const uint32_t u2 = (aA[2] & 0x0F0F0F0Fu) + ((aA[2] >> 4) & 0x0F0F0F0Fu) +
                                  (aB[2] & 0x0F0F0F0Fu) + ((aB[2] >> 4) & 0x0F0F0F0Fu);
              const uint32_t u3 = (aA[3] & 0x0F0F0F0Fu) + ((aA[3] >> 4) & 0x0F0F0F0Fu) +
                                  (aB[3] & 0x0F0F0F0Fu) + ((aB[3] >> 4) & 0x0F0F0F0Fu);
              sum_w_top[ti] = __dp4a(u2, 0x01010101u, sum_w_top[ti]);
              sum_w_bot[ti] = __dp4a(u3, 0x01010101u, sum_w_bot[ti]);
            }
#pragma unroll
            for (int mg = 0; mg < kMGroups; ++mg) {
              if (mg * 4 >= row_count) break;
              mma_m16n8k64_u4_m(acc[mg][ti], aA, bd0_arr[mg], bd1_arr[mg]);
              mma_m16n8k64_u4_m(acc[mg][ti], aB, bd0_arr[mg], bd1_arr[mg]);
            }
          }
        } else {
          // kBM == 64 or 128: kWarpN16 == 1, stream bd0/bd1 per 4-row group to keep regs < 96.
          const int n_loc = wn;
          const uint32_t* w0 = curW_packed + (n_loc * 4 + 2 * ks) * kW;
          const uint32_t* w1 = curW_packed + (n_loc * 4 + 2 * ks + 1) * kW;
          const uint32_t x00 = extract_window_tile256<kT4>(w0, lane);
          const uint32_t x10 = extract_window_tile256<kT4>(w0, 32 + lane);
          const uint32_t wf00 = w0[fidx];
          const uint32_t wf10 = w0[fidx_b];
          uint32_t aA[4] = {x00 * k0_val, x10 * k0_val, 0u, 0u};
          uint32_t aB[4] = {
              ((x00 * k1_val) & 0x0F0F0F0Fu) | ((wf00 << fsh) & 0xC0C0C0C0u),
              ((x10 * k1_val) & 0x0F0F0F0Fu) | ((wf10 << fsh) & 0xC0C0C0C0u),
              0u, 0u};
          const uint32_t u0 = (aA[0] & 0x0F0F0F0Fu) + ((aA[0] >> 4) & 0x0F0F0F0Fu) +
                              (aB[0] & 0x0F0F0F0Fu) + ((aB[0] >> 4) & 0x0F0F0F0Fu);
          const uint32_t u1 = (aA[1] & 0x0F0F0F0Fu) + ((aA[1] >> 4) & 0x0F0F0F0Fu) +
                              (aB[1] & 0x0F0F0F0Fu) + ((aB[1] >> 4) & 0x0F0F0F0Fu);
          sum_w_top[0] = __dp4a(u0, 0x01010101u, sum_w_top[0]);
          sum_w_bot[0] = __dp4a(u1, 0x01010101u, sum_w_bot[0]);
          if (has_second) {
            const uint32_t x01 = extract_window_tile256<kT4>(w1, lane);
            const uint32_t x11 = extract_window_tile256<kT4>(w1, 32 + lane);
            const uint32_t wf01 = w1[fidx];
            const uint32_t wf11 = w1[fidx_b];
            aA[2] = x01 * k0_val;
            aA[3] = x11 * k0_val;
            aB[2] = ((x01 * k1_val) & 0x0F0F0F0Fu) | ((wf01 << fsh) & 0xC0C0C0C0u);
            aB[3] = ((x11 * k1_val) & 0x0F0F0F0Fu) | ((wf11 << fsh) & 0xC0C0C0C0u);
            const uint32_t u2 = (aA[2] & 0x0F0F0F0Fu) + ((aA[2] >> 4) & 0x0F0F0F0Fu) +
                                (aB[2] & 0x0F0F0F0Fu) + ((aB[2] >> 4) & 0x0F0F0F0Fu);
            const uint32_t u3 = (aA[3] & 0x0F0F0F0Fu) + ((aA[3] >> 4) & 0x0F0F0F0Fu) +
                                (aB[3] & 0x0F0F0F0Fu) + ((aB[3] >> 4) & 0x0F0F0F0Fu);
            sum_w_top[0] = __dp4a(u2, 0x01010101u, sum_w_top[0]);
            sum_w_bot[0] = __dp4a(u3, 0x01010101u, sum_w_bot[0]);
          }
#pragma unroll
          for (int mg = 0; mg < kMGroups; ++mg) {
            const int r0 = row_base_warp + mg * 4;
            if (r0 >= row_count) break;
            const int r = r0 + tok_r;
            uint32_t bd0 = 0u;
            uint32_t bd1 = 0u;
            if (r < row_count) {
              const uint32_t xs0 =
                  *reinterpret_cast<const uint32_t*>(&curA[r * kMoeAStride + k_off + col4]);
              const uint32_t v0 = ((xs0 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
              bd0 = v0 * 0x11u;
              if (has_second) {
                const uint32_t xs1 =
                    *reinterpret_cast<const uint32_t*>(&curA[r * kMoeAStride + k_off + 16 + col4]);
                const uint32_t v1 = ((xs1 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
                bd1 = v1 * 0x11u;
              }
            }
            mma_m16n8k64_u4_m(acc[mg][0], aA, bd0, bd1);
            mma_m16n8k64_u4_m(acc[mg][0], aB, bd0, bd1);
          }
        }
      }
    }
    __syncthreads();
  }

  int32_t sw_top[kWarpN16];
  int32_t sw_bot[kWarpN16];
  float sr_top[kWarpN16];
  float sr_bot[kWarpN16];
#pragma unroll
  for (int ti = 0; ti < kWarpN16; ++ti) {
    uint32_t st = sum_w_top[ti];
    uint32_t sb = sum_w_bot[ti];
    st += __shfl_xor_sync(0xffffffffu, st, 1);
    st += __shfl_xor_sync(0xffffffffu, st, 2);
    sb += __shfl_xor_sync(0xffffffffu, sb, 1);
    sb += __shfl_xor_sync(0xffffffffu, sb, 2);
    sw_top[ti] = static_cast<int32_t>(st);
    sw_bot[ti] = static_cast<int32_t>(sb);
    const int64_t gc0 = n0 + (wn * kWarpN16 + ti) * 16 + group;
    const int64_t gc1 = gc0 + 8;
    sr_top[ti] = (gc0 < N_dim) ? __half2float(s_row[gc0]) : 0.0f;
    sr_bot[ti] = (gc1 < N_dim) ? __half2float(s_row[gc1]) : 0.0f;
  }

  const int t_slot = phase;
  constexpr int kPassRows = (kBM >= 32) ? 32 : 16;
#pragma unroll
  for (int pass = 0; pass < (kBM / kPassRows); ++pass) {
    const int pass_r = pass * kPassRows;
    if (pass_r < row_count) {
      const int valid_pass = min(kPassRows, row_count - pass_r);
      if (warp_has_rows) {
        const int mg_begin = pass * (kPassRows >> 2);
        {
#pragma unroll
          for (int dmg = 0; dmg < (kPassRows >> 2); ++dmg) {
            const int mg = mg_begin + dmg;
          const int abs_r = row_base_warp + mg * 4 + t_slot;
          if (abs_r >= row_count) continue;
          const int sr_r = abs_r - pass_r;
          const int64_t row_idx = s_row_idx[abs_r];
          const float am = amax[row_idx];
          const int32_t sa = sum_a[row_idx];
#pragma unroll
          for (int ti = 0; ti < kWarpN16; ++ti) {
            const int lc0 = (wn * kWarpN16 + ti) * 16 + group;
            const int lc1 = lc0 + 8;
            if (n0 + lc0 < N_dim) {
              const int32_t a0 = acc[mg][ti][0] + (acc[mg][ti][1] << 4) - (sw_top[ti] << 7);
              s_out[sr_r * kMoeOutStride + lc0] =
                  fitq_a8_epilogue_val(a0, sa, kC256, am, unit, sr_top[ti], kT4);
            }
            if (n0 + lc1 < N_dim) {
              const int32_t a1 = acc[mg][ti][2] + (acc[mg][ti][3] << 4) - (sw_bot[ti] << 7);
              s_out[sr_r * kMoeOutStride + lc1] =
                  fitq_a8_epilogue_val(a1, sa, kC256, am, unit, sr_bot[ti], kT4);
            }
          }
        }
      }
    }
      __syncthreads();
      epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
          s_out, valid_pass, static_cast<int>(n0), static_cast<int>(N_dim),
          rot_out, out_signs, out, row_start + pass_r, tid, kWarps);
      __syncthreads();
    }
  }
}

// Compile-time code_id specialized K-loop + epilogue for grouped MMA MoE kernel.
template <int kBM, int kCodeId>
__device__ __forceinline__ void moe_gemm_tile_impl(
    unsigned char* smem,
    const int64_t* s_row_idx,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int rot_out,
    int64_t K_dim,
    int64_t N_dim,
    int64_t n0,
    int row_start,
    int row_count,
    __nv_bfloat16* __restrict__ out) {
  // Bypass moe_gemm_u4_tile_impl for kBM>=16: it produced 0.00 / blown-up outputs
  // on kT4 (failed test_fitq_moe_512_alignment_and_forward), whereas s8 m16n8k32
  // is accurate across all shapes and faster at M=1792..2304. (moe_smallm_n128_u4_kernel
  // for M<=8 / row_count<=4 remains active and bit-exact.)
  if constexpr (false && kCodeId == kT4 && kBM <= 64) {
    moe_gemm_u4_tile_impl<kBM>(
        smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs,
        unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
    return;
  }
  constexpr int kWarps = (kBM >= 64) ? 8 : 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWarpM16 = (kBM == 128) ? 8 : ((kBM == 64) ? 4 : ((kBM == 32) ? 2 : 1));
  constexpr int kWarpN16 = (kBM >= 64) ? 1 : 2;
  constexpr int kW = MoeCodeConst<kCodeId>::kW;
  constexpr int kC256 = MoeCodeConst<kCodeId>::kC256;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int group = lane >> 2;
  const int col4 = (lane & 3) * 4;
  const int col_pair = (lane & 3) * 2;

  const int wm = 0;
  const int wn = warp;
  const int row_base_warp = wm * kWarpM16 * 16;
  const bool warp_has_rows = (row_base_warp < row_count);

  int8_t* sA = reinterpret_cast<int8_t*>(smem);
  constexpr size_t sA_stage_bytes = kBM * kMoeAStride;
  uint8_t* sB_plain8 = smem + kMoeStages * sA_stage_bytes;
  uint32_t* sW_packed = reinterpret_cast<uint32_t*>(sB_plain8);
  float* s_out = reinterpret_cast<float*>(smem);

  const int64_t k_stages = (K_dim + kMoeBK - 1) / kMoeBK;
  const int64_t tiles_k = K_dim / 16;
  const int64_t tiles_n = N_dim / 16;

  auto issue_stage = [&](int64_t ks_idx, int st) {
    const int64_t k0 = ks_idx * kMoeBK;
    int8_t* dstA = sA + st * sA_stage_bytes;
    constexpr int a_units = kBM * 4;
    for (int idx = tid; idx < a_units; idx += kThreads) {
      const int r = idx >> 2;
      const int c16 = (idx & 3) * 16;
      const bool valid = (r < row_count) && (k0 + c16 < K_dim);
      const void* src = valid ? (a_i8 + s_row_idx[r] * K_dim + k0 + c16) : nullptr;
      cp_async16_m(smem_u32_m(dstA + r * kMoeAStride + c16), src, valid);
    }

    if constexpr (kCodeId == kPlain8) {
      uint8_t* dstB = sB_plain8 + st * (kMoeBN * kMoeAStride);
      const uint8_t* w_u8 = static_cast<const uint8_t*>(weights);
      constexpr int b_units = kMoeBN * 4;
      for (int idx = tid; idx < b_units; idx += kThreads) {
        const int r = idx >> 2;
        const int c16 = (idx & 3) * 16;
        const bool valid = (n0 + r < N_dim) && (k0 + c16 < K_dim);
        const void* src = valid ? (w_u8 + (n0 + r) * K_dim + k0 + c16) : nullptr;
        cp_async16_m(smem_u32_m(dstB + r * kMoeAStride + c16), src, valid);
      }
    } else {
      constexpr int kChunksPerTile = kW / 4;
      constexpr int kTotalChunks = 32 * kChunksPerTile;
      uint32_t* dstW = sW_packed + st * (32 * kW);
      const uint32_t* w_u32 = static_cast<const uint32_t*>(weights);
      const int64_t n_tile_base = n0 / 16;
      const int64_t k_tile_base = k0 / 16;
      for (int idx = tid; idx < kTotalChunks; idx += kThreads) {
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
        cp_async16_m(smem_u32_m(dstW + tile_flat * kW + chunk * 4), src, valid);
      }
    }
    cp_async_commit_m();
  };

  const int preload = static_cast<int>((kMoeStages - 1) < k_stages ? (kMoeStages - 1) : k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  int32_t acc[kWarpM16][kWarpN16][2][4] = {};

  for (int64_t ks_idx = 0; ks_idx < k_stages; ++ks_idx) {
    const int st = static_cast<int>(ks_idx % kMoeStages);
    const int64_t next_idx = ks_idx + (kMoeStages - 1);
    if (next_idx < k_stages) {
      issue_stage(next_idx, static_cast<int>(next_idx % kMoeStages));
      cp_async_wait_m<kMoeStages - 2>();
    } else {
      cp_async_wait_m<0>();
    }
    __syncthreads();

    if (warp_has_rows) {
      const int8_t* curA = sA + st * sA_stage_bytes;
      const uint8_t* curB_plain8 = sB_plain8 + st * (kMoeBN * kMoeAStride);
      const uint32_t* curW_packed = sW_packed + st * (32 * kW);
      const int64_t k_tile_base = ks_idx * 4;

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int64_t k_tile0 = k_tile_base + 2 * ks;
        if (k_tile0 >= tiles_k) break;
        const bool has_second = (k_tile0 + 1) < tiles_k;
        const int k_off = ks * 32;

      if constexpr (kWarpN16 == 1) {
        for (int ti_unused = 0; ti_unused < 1; ++ti_unused) {
          const int n_loc = wn;
          uint32_t b0_top, b1_top, b0_bot, b1_bot;
          if constexpr (kCodeId == kPlain8) {
            const int nr0 = n_loc * 16 + group;
            const int nr1 = n_loc * 16 + 8 + group;
            b0_top = *reinterpret_cast<const uint32_t*>(&curB_plain8[nr0 * kMoeAStride + k_off + col4]);
            b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[nr0 * kMoeAStride + k_off + 16 + col4]) : 0u;
            b0_bot = *reinterpret_cast<const uint32_t*>(&curB_plain8[nr1 * kMoeAStride + k_off + col4]);
            b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[nr1 * kMoeAStride + k_off + 16 + col4]) : 0u;
          } else {
            const uint32_t* w0 = curW_packed + (n_loc * 4 + 2 * ks) * kW;
            const uint32_t* w1 = curW_packed + (n_loc * 4 + 2 * ks + 1) * kW;
            b0_top = decode_tile256_step<kCodeId>(w0, lane);
            b1_top = has_second ? decode_tile256_step<kCodeId>(w1, lane) : 0u;
            b0_bot = decode_tile256_step<kCodeId>(w0, 32 + lane);
            b1_bot = has_second ? decode_tile256_step<kCodeId>(w1, 32 + lane) : 0u;
          }
#pragma unroll
          for (int mi = 0; mi < kWarpM16; ++mi) {
            const int r_base = row_base_warp + mi * 16;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kMoeAStride + k_off + col4]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kMoeAStride + k_off + col4]);
            a_frag[2] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kMoeAStride + k_off + 16 + col4]) : 0u;
            a_frag[3] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kMoeAStride + k_off + 16 + col4]) : 0u;
            mma_m16n8k32_m(acc[mi][0][0], a_frag, b0_top, b1_top);
            mma_m16n8k32_m(acc[mi][0][1], a_frag, b0_bot, b1_bot);
          }
        }
      } else {
        uint32_t a_frag[kWarpM16][4];
#pragma unroll
        for (int mi = 0; mi < kWarpM16; ++mi) {
          const int r_base = row_base_warp + mi * 16;
          a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kMoeAStride + k_off + col4]);
          a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kMoeAStride + k_off + col4]);
          a_frag[mi][2] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group) * kMoeAStride + k_off + 16 + col4]) : 0u;
          a_frag[mi][3] = has_second ? *reinterpret_cast<const uint32_t*>(&curA[(r_base + group + 8) * kMoeAStride + k_off + 16 + col4]) : 0u;
        }

#pragma unroll
        for (int ti = 0; ti < kWarpN16; ++ti) {
          const int n_loc = wn * kWarpN16 + ti;
          uint32_t b0_top, b1_top, b0_bot, b1_bot;
          if constexpr (kCodeId == kPlain8) {
            const int nr0 = n_loc * 16 + group;
            const int nr1 = n_loc * 16 + 8 + group;
            b0_top = *reinterpret_cast<const uint32_t*>(&curB_plain8[nr0 * kMoeAStride + k_off + col4]);
            b1_top = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[nr0 * kMoeAStride + k_off + 16 + col4]) : 0u;
            b0_bot = *reinterpret_cast<const uint32_t*>(&curB_plain8[nr1 * kMoeAStride + k_off + col4]);
            b1_bot = has_second ? *reinterpret_cast<const uint32_t*>(&curB_plain8[nr1 * kMoeAStride + k_off + 16 + col4]) : 0u;
          } else {
            const uint32_t* w0 = curW_packed + (n_loc * 4 + 2 * ks) * kW;
            const uint32_t* w1 = curW_packed + (n_loc * 4 + 2 * ks + 1) * kW;
            b0_top = decode_tile256_step<kCodeId>(w0, lane);
            b1_top = has_second ? decode_tile256_step<kCodeId>(w1, lane) : 0u;
            b0_bot = decode_tile256_step<kCodeId>(w0, 32 + lane);
            b1_bot = has_second ? decode_tile256_step<kCodeId>(w1, 32 + lane) : 0u;
          }
#pragma unroll
          for (int mi = 0; mi < kWarpM16; ++mi) {
            mma_m16n8k32_m(acc[mi][ti][0], a_frag[mi], b0_top, b1_top);
            mma_m16n8k32_m(acc[mi][ti][1], a_frag[mi], b0_bot, b1_bot);
          }
        }
      }
      }
    }
    __syncthreads();
  }

  // Epilogue into s_out[<=32][132] (halves smem for kBM>=32)
  if constexpr (kBM == 16) {
    if (warp_has_rows) {
      const int lr0 = row_base_warp + group;
      const int lr1 = lr0 + 8;
      const float am0 = (lr0 < row_count) ? amax[s_row_idx[lr0]] : 0.0f;
      const float am1 = (lr1 < row_count) ? amax[s_row_idx[lr1]] : 0.0f;
      const int32_t sa0 = (lr0 < row_count) ? sum_a[s_row_idx[lr0]] : 0;
      const int32_t sa1 = (lr1 < row_count) ? sum_a[s_row_idx[lr1]] : 0;

#pragma unroll
      for (int ti = 0; ti < kWarpN16; ++ti) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int lc0 = (wn * kWarpN16 + ti) * 16 + sub * 8 + col_pair;
          const int lc1 = lc0 + 1;
          const int64_t gc0 = n0 + lc0;
          if (gc0 < N_dim) {
            const float sr0 = __half2float(s_row[gc0]);
            const float sr1 = __half2float(s_row[gc0 + 1]);
            if (lr0 < row_count) {
              s_out[lr0 * kMoeOutStride + lc0] =
                  fitq_a8_epilogue_val(acc[0][ti][sub][0], sa0, kC256, am0, unit, sr0, kCodeId);
              s_out[lr0 * kMoeOutStride + lc1] =
                  fitq_a8_epilogue_val(acc[0][ti][sub][1], sa0, kC256, am0, unit, sr1, kCodeId);
            }
            if (lr1 < row_count) {
              s_out[lr1 * kMoeOutStride + lc0] =
                  fitq_a8_epilogue_val(acc[0][ti][sub][2], sa1, kC256, am1, unit, sr0, kCodeId);
              s_out[lr1 * kMoeOutStride + lc1] =
                  fitq_a8_epilogue_val(acc[0][ti][sub][3], sa1, kC256, am1, unit, sr1, kCodeId);
            }
          }
        }
      }
    }
    __syncthreads();

    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
        s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, tid, kWarps);
    __syncthreads();
  } else {
#pragma unroll
    for (int pass = 0; pass < (kBM / 32); ++pass) {
      const int half_r = pass * 32;
      if (half_r < row_count) {
        const int valid_half = min(32, row_count - half_r);
        const bool in_half = true;
        if (in_half) {
          const int mi_base = pass * 2;
#pragma unroll
          for (int dmi = 0; dmi < 2; ++dmi) {
            const int mi = mi_base + dmi;
            const int lr0 = half_r + dmi * 16 + group;
            const int lr1 = lr0 + 8;
            const int sr_off0 = dmi * 16 + group;
            const int sr_off1 = sr_off0 + 8;
            const float am0 = (lr0 < row_count) ? amax[s_row_idx[lr0]] : 0.0f;
            const float am1 = (lr1 < row_count) ? amax[s_row_idx[lr1]] : 0.0f;
            const int32_t sa0 = (lr0 < row_count) ? sum_a[s_row_idx[lr0]] : 0;
            const int32_t sa1 = (lr1 < row_count) ? sum_a[s_row_idx[lr1]] : 0;

#pragma unroll
            for (int ti = 0; ti < kWarpN16; ++ti) {
#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                const int lc0 = (wn * kWarpN16 + ti) * 16 + sub * 8 + col_pair;
                const int lc1 = lc0 + 1;
                const int64_t gc0 = n0 + lc0;
                if (gc0 < N_dim) {
                  const float sr0 = __half2float(s_row[gc0]);
                  const float sr1 = __half2float(s_row[gc0 + 1]);
                  if (lr0 < row_count) {
                    s_out[sr_off0 * kMoeOutStride + lc0] =
                        fitq_a8_epilogue_val(acc[mi][ti][sub][0], sa0, kC256, am0, unit, sr0, kCodeId);
                    s_out[sr_off0 * kMoeOutStride + lc1] =
                        fitq_a8_epilogue_val(acc[mi][ti][sub][1], sa0, kC256, am0, unit, sr1, kCodeId);
                  }
                  if (lr1 < row_count) {
                    s_out[sr_off1 * kMoeOutStride + lc0] =
                        fitq_a8_epilogue_val(acc[mi][ti][sub][2], sa1, kC256, am1, unit, sr0, kCodeId);
                    s_out[sr_off1 * kMoeOutStride + lc1] =
                        fitq_a8_epilogue_val(acc[mi][ti][sub][3], sa1, kC256, am1, unit, sr1, kCodeId);
                  }
                }
              }
            }
          }
        }
        __syncthreads();

        epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
            s_out, valid_half, static_cast<int>(n0), static_cast<int>(N_dim),
            rot_out, out_signs, out, row_start + half_r, tid, kWarps);
        __syncthreads();
      }
    }
  }
}

// Fused N=128 small-M (row_count <= 4) kT4 u4 kernel:
// 8 warps x 16 N-cols with L1-bypassing streaming uint4 register prefetch,
// compact 4KB SMEM scratch, zero stack spills, post-loop metadata reload.
__global__ void __launch_bounds__(256, 4) moe_smallm_n128_u4_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  constexpr int kW = MoeCodeConst<kT4>::kW;  // 32
  constexpr int kC256 = MoeCodeConst<kT4>::kC256;
  __shared__ int64_t s_row_idx[4];
  __shared__ float s_am[4];
  __shared__ int32_t s_sa[4];
  __shared__ __align__(16) float s_out[4 * kMoeOutStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int phase = lane & 3;
  const int col4 = phase * 4;

  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= N_dim || total_tiles <= 0) return;

  const int tiles_k = static_cast<int>(K_dim / 16);
  const int tiles_n = static_cast<int>(N_dim / 16);
  const int n_tile = static_cast<int>(n0 / 16) + warp;
  const bool valid_n_warp = (n_tile < tiles_n);

  const uint32_t k0_val = fitq_k0(phase);
  const uint32_t k1_val = fitq_k1(phase);
  const int fsh = 6 - 2 * phase;
  const uint32_t s0_0 = static_cast<uint32_t>(lane - 3) << 3;
  const int wi0 = static_cast<int>((s0_0 >> 5) & 15u);
  const int wn0 = (wi0 + 1) & 15;
  const int wi1 = wi0 ^ 8;
  const int wn1 = wn0 ^ 8;
  const uint32_t bo = s0_0 & 31u;
  const int f0_lane = 16 + group;
  const int f1_lane = 24 + group;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    if (tid < row_count) {
      const int pos = row_start + tid;
      const int64_t r_idx = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
      s_row_idx[tid] = r_idx;
      s_am[tid] = amax[r_idx];
      s_sa[tid] = sum_a[r_idx];
    }
    __syncthreads();

    int32_t acc_top = 0;
    int32_t acc_bot = 0;
    const int t_slot = phase;

    if (valid_n_warp) {
      const uint32_t* weights = reinterpret_cast<const uint32_t*>(
          expert_ptrs[(static_cast<int64_t>(local_e) * 2 + stage_id) * 4]);
      const uint32_t* w_warp =
          weights + static_cast<int64_t>(n_tile) * static_cast<int64_t>(tiles_k) * kW + lane;
      const int tok_r = group >> 1;
      const bool has_tok = tok_r < row_count;
      const int8_t* xrow_ptr = has_tok ? (a_i8 + s_row_idx[tok_r] * K_dim) : nullptr;
      const uint32_t sh_x = (group & 1) ? 4u : 0u;
      const uint32_t xor_m = has_tok ? 0x80808080u : 0u;

      auto load_wt = [&](int kt) -> uint32_t {
        return __ldcg(w_warp + kt * kW);
      };

      auto decode_wt = [&](uint32_t wt, uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1) {
        const uint32_t hi0 = __shfl_sync(0xffffffffu, wt, wi0);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, wt, wn0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, wt, wi1);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, wt, wn1);
        const uint32_t wf0 = __shfl_sync(0xffffffffu, wt, f0_lane);
        const uint32_t wf1 = __shfl_sync(0xffffffffu, wt, f1_lane);
        const uint32_t x0 = __funnelshift_l(lo0, hi0, bo);
        const uint32_t x1 = __funnelshift_l(lo1, hi1, bo);
        a0 = x0 * k0_val;
        a1 = x1 * k0_val;
        b0 = ((x0 * k1_val) & 0x0F0F0F0Fu) | ((wf0 << fsh) & 0xC0C0C0C0u);
        b1 = ((x1 * k1_val) & 0x0F0F0F0Fu) | ((wf1 << fsh) & 0xC0C0C0C0u);
      };

      if (row_count <= 3) {
        const uint32_t ones_x = (group == 6) ? 0x11111111u : 0u;
        int32_t acc_u4[4] = {};
        auto step2_le3 = [&](int k_t0, uint32_t wt0, uint32_t wt1, bool has_second) {
          const int64_t k0 = static_cast<int64_t>(k_t0) * 16;
          const uint32_t xs0 =
              has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + col4)) : 0u;
          const uint32_t v0 = ((xs0 ^ xor_m) >> sh_x) & 0x0F0F0F0Fu;
          const uint32_t bd0 = (v0 * 0x11u) | ones_x;
          uint32_t bd1 = 0u;
          if (has_second) {
            const uint32_t xs1 =
                has_tok ? __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + 16 + col4)) : 0u;
            const uint32_t v1 = ((xs1 ^ xor_m) >> sh_x) & 0x0F0F0F0Fu;
            bd1 = (v1 * 0x11u) | ones_x;
          }
          uint32_t aA[4] = {0u, 0u, 0u, 0u};
          uint32_t aB[4] = {0u, 0u, 0u, 0u};
          decode_wt(wt0, aA[0], aA[1], aB[0], aB[1]);
          if (has_second) {
            decode_wt(wt1, aA[2], aA[3], aB[2], aB[3]);
          }
          mma_m16n8k64_u4_m(acc_u4, aA, bd0, bd1);
          mma_m16n8k64_u4_m(acc_u4, aB, bd0, bd1);
        };

        int st = 0;
        if (tiles_k >= 8) {
          uint32_t c0 = load_wt(0), c1 = load_wt(1), c2 = load_wt(2), c3 = load_wt(3);
          uint32_t n0_w = load_wt(4), n1_w = load_wt(5), n2_w = load_wt(6), n3_w = load_wt(7);
          for (; st + 12 <= tiles_k; st += 4) {
            const uint32_t p0 = load_wt(st + 8);
            const uint32_t p1 = load_wt(st + 9);
            const uint32_t p2 = load_wt(st + 10);
            const uint32_t p3 = load_wt(st + 11);
            step2_le3(st, c0, c1, true);
            step2_le3(st + 2, c2, c3, true);
            c0 = n0_w; c1 = n1_w; c2 = n2_w; c3 = n3_w;
            n0_w = p0; n1_w = p1; n2_w = p2; n3_w = p3;
          }
          step2_le3(st, c0, c1, true);
          step2_le3(st + 2, c2, c3, true);
          st += 4;
          step2_le3(st, n0_w, n1_w, true);
          step2_le3(st + 2, n2_w, n3_w, true);
          st += 4;
        }
        for (; st < tiles_k; st += 2) {
          const uint32_t wt0 = load_wt(st);
          const bool has_second = (st + 1) < tiles_k;
          const uint32_t wt1 = has_second ? load_wt(st + 1) : 0u;
          step2_le3(st, wt0, wt1, has_second);
        }

        const int32_t o0 = __shfl_sync(0xffffffffu, acc_u4[0], (lane & ~3) | 3);
        const int32_t o1 = __shfl_sync(0xffffffffu, acc_u4[2], (lane & ~3) | 3);
        acc_top = acc_u4[0] + (acc_u4[1] << 4) - (o0 << 7);
        acc_bot = acc_u4[2] + (acc_u4[3] << 4) - (o1 << 7);
      } else {
        // row_count == 4: compute sum_w via SWAR + __dp4a
        int32_t acc_u4[4] = {};
        uint32_t sw_top_acc = 0u;
        uint32_t sw_bot_acc = 0u;
        auto step2_eq4 = [&](int k_t0, uint32_t wt0, uint32_t wt1, bool has_second) {
          const int64_t k0 = static_cast<int64_t>(k_t0) * 16;
          const uint32_t xs0 = __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + col4));
          const uint32_t v0 = ((xs0 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
          const uint32_t bd0 = v0 * 0x11u;
          uint32_t bd1 = 0u;
          if (has_second) {
            const uint32_t xs1 =
                __ldg(reinterpret_cast<const uint32_t*>(xrow_ptr + k0 + 16 + col4));
            const uint32_t v1 = ((xs1 ^ 0x80808080u) >> sh_x) & 0x0F0F0F0Fu;
            bd1 = v1 * 0x11u;
          }
          uint32_t aA[4] = {0u, 0u, 0u, 0u};
          uint32_t aB[4] = {0u, 0u, 0u, 0u};
          decode_wt(wt0, aA[0], aA[1], aB[0], aB[1]);
          const uint32_t u0 = (aA[0] & 0x0F0F0F0Fu) + ((aA[0] >> 4) & 0x0F0F0F0Fu) +
                              (aB[0] & 0x0F0F0F0Fu) + ((aB[0] >> 4) & 0x0F0F0F0Fu);
          const uint32_t u1 = (aA[1] & 0x0F0F0F0Fu) + ((aA[1] >> 4) & 0x0F0F0F0Fu) +
                              (aB[1] & 0x0F0F0F0Fu) + ((aB[1] >> 4) & 0x0F0F0F0Fu);
          sw_top_acc = __dp4a(u0, 0x01010101u, sw_top_acc);
          sw_bot_acc = __dp4a(u1, 0x01010101u, sw_bot_acc);
          if (has_second) {
            decode_wt(wt1, aA[2], aA[3], aB[2], aB[3]);
            const uint32_t u2 = (aA[2] & 0x0F0F0F0Fu) + ((aA[2] >> 4) & 0x0F0F0F0Fu) +
                                (aB[2] & 0x0F0F0F0Fu) + ((aB[2] >> 4) & 0x0F0F0F0Fu);
            const uint32_t u3 = (aA[3] & 0x0F0F0F0Fu) + ((aA[3] >> 4) & 0x0F0F0F0Fu) +
                                (aB[3] & 0x0F0F0F0Fu) + ((aB[3] >> 4) & 0x0F0F0F0Fu);
            sw_top_acc = __dp4a(u2, 0x01010101u, sw_top_acc);
            sw_bot_acc = __dp4a(u3, 0x01010101u, sw_bot_acc);
          }
          mma_m16n8k64_u4_m(acc_u4, aA, bd0, bd1);
          mma_m16n8k64_u4_m(acc_u4, aB, bd0, bd1);
        };

        int st = 0;
        if (tiles_k >= 8) {
          uint32_t c0 = load_wt(0), c1 = load_wt(1), c2 = load_wt(2), c3 = load_wt(3);
          uint32_t n0_w = load_wt(4), n1_w = load_wt(5), n2_w = load_wt(6), n3_w = load_wt(7);
          for (; st + 12 <= tiles_k; st += 4) {
            const uint32_t p0 = load_wt(st + 8);
            const uint32_t p1 = load_wt(st + 9);
            const uint32_t p2 = load_wt(st + 10);
            const uint32_t p3 = load_wt(st + 11);
            step2_eq4(st, c0, c1, true);
            step2_eq4(st + 2, c2, c3, true);
            c0 = n0_w; c1 = n1_w; c2 = n2_w; c3 = n3_w;
            n0_w = p0; n1_w = p1; n2_w = p2; n3_w = p3;
          }
          step2_eq4(st, c0, c1, true);
          step2_eq4(st + 2, c2, c3, true);
          st += 4;
          step2_eq4(st, n0_w, n1_w, true);
          step2_eq4(st + 2, n2_w, n3_w, true);
          st += 4;
        }
        for (; st < tiles_k; st += 2) {
          const uint32_t wt0 = load_wt(st);
          const bool has_second = (st + 1) < tiles_k;
          const uint32_t wt1 = has_second ? load_wt(st + 1) : 0u;
          step2_eq4(st, wt0, wt1, has_second);
        }

        sw_top_acc += __shfl_xor_sync(0xffffffffu, sw_top_acc, 1);
        sw_top_acc += __shfl_xor_sync(0xffffffffu, sw_top_acc, 2);
        sw_bot_acc += __shfl_xor_sync(0xffffffffu, sw_bot_acc, 1);
        sw_bot_acc += __shfl_xor_sync(0xffffffffu, sw_bot_acc, 2);
        const int32_t sw_t = static_cast<int32_t>(sw_top_acc);
        const int32_t sw_b = static_cast<int32_t>(sw_bot_acc);
        acc_top = acc_u4[0] + (acc_u4[1] << 4) - (sw_t << 7);
        acc_bot = acc_u4[2] + (acc_u4[3] << 4) - (sw_b << 7);
      }
    }

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (valid_n_warp && t_slot < row_count) {
      const int lc0 = warp * 16 + group;
      const int lc1 = lc0 + 8;
      const int64_t gc0 = n0 + lc0;
      const int64_t gc1 = n0 + lc1;
      const float am = s_am[t_slot];
      const int32_t sa = s_sa[t_slot];
      if (gc0 < N_dim) {
        s_out[t_slot * kMoeOutStride + lc0] = fitq_a8_epilogue_val(
            acc_top, sa, kC256, am, unit, __half2float(s_row[gc0]), kT4);
      }
      if (gc1 < N_dim) {
        s_out[t_slot * kMoeOutStride + lc1] = fitq_a8_epilogue_val(
            acc_bot, sa, kC256, am, unit, __half2float(s_row[gc1]), kT4);
      }
    }
    __syncthreads();

    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
        s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, tid, 8);
    __syncthreads();
  }
}

// Fused N=128 small-M (row_count <= 8) kT3 kernel (V4: 4 warps/CTA, zero-shuffle cp.async.16):
// 4 warps x 2 N16 tiles = 128 output cols/CTA, 128 threads, 6 CTAs/SM, 12KB SMEM union, STACK=0.
// Each warp ping-pongs 16-tile chunks (1,536B = 3 full-warp 128-bit cp.async.cg transfers,
// 32/32 lanes active, 100% 128B-aligned) across its 2 N16 tiles and decodes directly from SMEM
// with zero __shfl_sync instructions (eliminating sm_80 MIO shuffle bottleneck).
__global__ void __launch_bounds__(128, 6) moe_smallm_n128_t3_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  constexpr int kW = MoeCodeConst<kT3>::kW;  // 24
  constexpr int kC256 = MoeCodeConst<kT3>::kC256;
  __shared__ int64_t s_row_idx[8];
  __shared__ float s_am[8];
  __shared__ int32_t s_sa[8];
  union SharedT3 {
    __align__(16) uint32_t s_w[4][2][384];
    __align__(16) float s_out[8 * kMoeOutStride];
  };
  __shared__ SharedT3 smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int phase = lane & 3;
  const int col4 = phase * 4;

  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= N_dim || total_tiles <= 0) return;

  const int tiles_k = static_cast<int>(K_dim / 16);
  const int tiles_n = static_cast<int>(N_dim / 16);
  const int nt0 = static_cast<int>(n0 / 16) + warp * 2;
  const int nt1 = nt0 + 1;
  const bool valid_nt0 = (nt0 < tiles_n);
  const bool valid_nt1 = (nt1 < tiles_n);

  // Precompute loop-invariant kT3 (kRate=12, L=32, W=24, Bc=768) SMEM decode indices
  const uint32_t syav_val = syav_k(phase);
  int s0_top = (lane + 1) * 12 - 32;
  if (s0_top < 0) s0_top += 768;
  const int wi0 = s0_top >> 5;
  const int wn0 = (wi0 + 1 == kW) ? 0 : (wi0 + 1);
  const uint32_t bo = static_cast<uint32_t>(s0_top & 31);

  const int s0_bot = (32 + lane + 1) * 12 - 32;
  const int wi1 = s0_bot >> 5;
  const int wn1 = (wi1 + 1 == kW) ? 0 : (wi1 + 1);

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    if (tid < row_count) {
      const int pos = row_start + tid;
      const int64_t r_idx = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
      s_row_idx[tid] = r_idx;
      s_am[tid] = amax[r_idx];
      s_sa[tid] = sum_a[r_idx];
    }
    __syncthreads();

    int32_t acc0[2][4] = {};
    int32_t acc1[2][4] = {};

    if (valid_nt0) {
      const uint32_t* weights = reinterpret_cast<const uint32_t*>(
          expert_ptrs[(static_cast<int64_t>(local_e) * 2 + stage_id) * 4]);
      const uint32_t* w0_base =
          weights + static_cast<int64_t>(nt0) * static_cast<int64_t>(tiles_k) * kW;
      const uint32_t* w1_base =
          valid_nt1 ? (weights + static_cast<int64_t>(nt1) * static_cast<int64_t>(tiles_k) * kW)
                    : w0_base;
      const bool has_row = (group < row_count);
      const int8_t* a_row_base = has_row ? (a_i8 + s_row_idx[group] * K_dim) : nullptr;

      auto dec_smem = [&](const uint32_t* w, uint32_t& b_top, uint32_t& b_bot) {
        const uint32_t x0 = __funnelshift_l(w[wn0], w[wi0], bo);
        const uint32_t x1 = __funnelshift_l(w[wn1], w[wi1], bo);
        const uint32_t r0 = x0 * syav_val;
        const uint32_t r1 = x1 * syav_val;
        b_top = (r0 & 0x87878787u) * 0x11u + r0;
        b_bot = (r1 & 0x87878787u) * 0x11u + r1;
      };

      auto issue16 = [&](const uint32_t* wb, int kt0, int stg) {
        const uint32_t* src = wb + static_cast<int64_t>(kt0) * kW;
        uint32_t* dst = smem.s_w[warp][stg];
        cp_async16_m(smem_u32_m(dst + (0 + lane) * 4), src + (0 + lane) * 4, true);
        cp_async16_m(smem_u32_m(dst + (32 + lane) * 4), src + (32 + lane) * 4, true);
        cp_async16_m(smem_u32_m(dst + (64 + lane) * 4), src + (64 + lane) * 4, true);
        cp_async_commit_m();
      };

      auto consume16 = [&](int kt0, int stg, int32_t (&acc)[2][4]) {
        __syncwarp();
        const uint32_t* sw = smem.s_w[warp][stg];
#pragma unroll 4
        for (int sub = 0; sub < 8; ++sub) {
          const int64_t k0 = static_cast<int64_t>(kt0 + sub * 2) * 16;
          uint32_t a_frag[4] = {};
          if (has_row) {
            a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + col4));
            a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + 16 + col4));
          }
          uint32_t b0_top, b0_bot, b1_top, b1_bot;
          dec_smem(sw + (sub * 2) * kW, b0_top, b0_bot);
          dec_smem(sw + (sub * 2 + 1) * kW, b1_top, b1_bot);
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        }
        __syncwarp();
      };

      const int n_chunks = tiles_k / 16;
      if (n_chunks > 0) {
        issue16(w0_base, 0, 0);
        for (int c = 0; c < n_chunks; ++c) {
          if (valid_nt1) {
            issue16(w1_base, c * 16, 1);
            cp_async_wait_m<1>();
            consume16(c * 16, 0, acc0);
            if (c + 1 < n_chunks) {
              issue16(w0_base, (c + 1) * 16, 0);
              cp_async_wait_m<1>();
            } else {
              cp_async_wait_m<0>();
            }
            consume16(c * 16, 1, acc1);
          } else {
            if (c + 1 < n_chunks) {
              issue16(w0_base, (c + 1) * 16, (c + 1) & 1);
              cp_async_wait_m<1>();
            } else {
              cp_async_wait_m<0>();
            }
            consume16(c * 16, c & 1, acc0);
          }
        }
      }

      // Tail for tiles_k % 16 != 0 (not hit on GLM-5.3 where tiles_k=128 or 384)
      for (int st = n_chunks * 16; st < tiles_k; st += 2) {
        const bool has_second = (st + 1) < tiles_k;
        const int64_t k0 = static_cast<int64_t>(st) * 16;
        uint32_t a_frag[4] = {};
        if (has_row) {
          a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + col4));
          if (has_second) {
            a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + 16 + col4));
          }
        }
        const uint32_t* wt0 = w0_base + static_cast<int64_t>(st) * kW;
        uint32_t b0_top = decode_tile256_step<kT3>(wt0, lane);
        uint32_t b0_bot = decode_tile256_step<kT3>(wt0, 32 + lane);
        uint32_t b1_top = has_second ? decode_tile256_step<kT3>(wt0 + kW, lane) : 0u;
        uint32_t b1_bot = has_second ? decode_tile256_step<kT3>(wt0 + kW, 32 + lane) : 0u;
        mma_m16n8k32_m(acc0[0], a_frag, b0_top, b1_top);
        mma_m16n8k32_m(acc0[1], a_frag, b0_bot, b1_bot);
        if (valid_nt1) {
          const uint32_t* wt1 = w1_base + static_cast<int64_t>(st) * kW;
          b0_top = decode_tile256_step<kT3>(wt1, lane);
          b0_bot = decode_tile256_step<kT3>(wt1, 32 + lane);
          b1_top = has_second ? decode_tile256_step<kT3>(wt1 + kW, lane) : 0u;
          b1_bot = has_second ? decode_tile256_step<kT3>(wt1 + kW, 32 + lane) : 0u;
          mma_m16n8k32_m(acc1[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc1[1], a_frag, b0_bot, b1_bot);
        }
      }
    }
    __syncthreads();  // Reuse smem.s_w as smem.s_out

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (group < row_count) {
      const int col_pair = phase * 2;
      const float am = s_am[group];
      const int32_t sa = s_sa[group];
      auto store_nt = [&](int nt_local, const int32_t (&acc)[2][4]) {
        const int lc0 = nt_local * 16 + col_pair;
        const int lc1 = lc0 + 1;
        const int lc2 = lc0 + 8;
        const int lc3 = lc2 + 1;
        const int64_t gc0 = n0 + lc0;
        const int64_t gc1 = n0 + lc1;
        const int64_t gc2 = n0 + lc2;
        const int64_t gc3 = n0 + lc3;
        if (gc0 < N_dim) {
          smem.s_out[group * kMoeOutStride + lc0] = fitq_a8_epilogue_val(
              acc[0][0], sa, kC256, am, unit, __half2float(s_row[gc0]), kT3);
        }
        if (gc1 < N_dim) {
          smem.s_out[group * kMoeOutStride + lc1] = fitq_a8_epilogue_val(
              acc[0][1], sa, kC256, am, unit, __half2float(s_row[gc1]), kT3);
        }
        if (gc2 < N_dim) {
          smem.s_out[group * kMoeOutStride + lc2] = fitq_a8_epilogue_val(
              acc[1][0], sa, kC256, am, unit, __half2float(s_row[gc2]), kT3);
        }
        if (gc3 < N_dim) {
          smem.s_out[group * kMoeOutStride + lc3] = fitq_a8_epilogue_val(
              acc[1][1], sa, kC256, am, unit, __half2float(s_row[gc3]), kT3);
        }
      };
      if (valid_nt0) store_nt(warp * 2, acc0);
      if (valid_nt1) store_nt(warp * 2 + 1, acc1);
    }
    __syncthreads();

    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
        smem.s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, tid, 4);
    __syncthreads();
  }
}

// Fused N=128 small-M (row_count <= 8) mixed-code kernel:
// Uniform per-expert code_id dispatch inside the CTA (zero warp divergence),
// register-resident warp-shuffle decode for kT3 (W=24), kT3p5 (W=28), and kT4 (W=32),
// plus safe direct fallback for any other FITQ code. Eliminates 2-pass stage_i32
// round-trip and block_rows=4 halving on mixed-code MoE layers (e.g. GLM-5.3 PP0 layers 4..23).
__global__ void __launch_bounds__(256, 4) moe_smallm_n128_mixed_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  __shared__ int64_t s_row_idx[8];
  __shared__ float s_am[8];
  __shared__ int32_t s_sa[8];
  __shared__ __align__(16) float s_out[8 * kMoeOutStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int phase = lane & 3;
  const int col4 = phase * 4;

  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= N_dim || total_tiles <= 0) return;

  const int tiles_k = static_cast<int>(K_dim / 16);
  const int tiles_n = static_cast<int>(N_dim / 16);
  const int n_tile = static_cast<int>(n0 / 16) + warp;
  const bool valid_n_warp = (n_tile < tiles_n);

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    if (tid < row_count) {
      const int pos = row_start + tid;
      const int64_t r_idx = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
      s_row_idx[tid] = r_idx;
      s_am[tid] = amax[r_idx];
      s_sa[tid] = sum_a[r_idx];
    }
    __syncthreads();

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const int code_id = static_cast<int>(meta[0]);
    const int rot_out = static_cast<int>(meta[4]);
    const int c256 = static_cast<int>(meta[5]);
    const int eff_c256 = (code_id == kPlain8) ? 0 : c256;

    int32_t acc[2][4] = {};

    if (valid_n_warp) {
      const void* weights_raw = reinterpret_cast<const void*>(ptrs[0]);
      const bool has_row = (group < row_count);
      const int8_t* a_row_base = has_row ? (a_i8 + s_row_idx[group] * K_dim) : nullptr;

      auto load_a2 = [&](int k_t0, bool has_second, uint32_t (&a_frag)[4]) {
        const int64_t k0 = static_cast<int64_t>(k_t0) * 16;
        a_frag[0] = 0u; a_frag[1] = 0u; a_frag[2] = 0u; a_frag[3] = 0u;
        if (has_row) {
          a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + col4));
          if (has_second) {
            a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + 16 + col4));
          }
        }
      };

      if (code_id == kT3) {
        constexpr int kW = MoeCodeConst<kT3>::kW;  // 24
        const uint32_t* w_base =
            reinterpret_cast<const uint32_t*>(weights_raw) +
            static_cast<int64_t>(n_tile) * static_cast<int64_t>(tiles_k) * kW;
        const bool valid_w_lane = (lane < kW);
        const uint32_t syav_val = syav_k(phase);
        int s0_top = (lane + 1) * 12 - 32;
        if (s0_top < 0) s0_top += 768;
        const int wi0 = s0_top >> 5;
        const int wn0 = (wi0 + 1 == kW) ? 0 : (wi0 + 1);
        const uint32_t bo0 = static_cast<uint32_t>(s0_top & 31);
        const int s0_bot = (32 + lane + 1) * 12 - 32;
        const int wi1 = s0_bot >> 5;
        const int wn1 = (wi1 + 1 == kW) ? 0 : (wi1 + 1);
        const uint32_t bo1 = static_cast<uint32_t>(s0_bot & 31);

        auto load_wt = [&](int kt) -> uint32_t {
          return valid_w_lane ? __ldcg(w_base + static_cast<int64_t>(kt) * kW + lane) : 0u;
        };
        auto decode_t3 = [&](uint32_t wt, uint32_t& b_top, uint32_t& b_bot) {
          const uint32_t hi0 = __shfl_sync(0xffffffffu, wt, wi0);
          const uint32_t lo0 = __shfl_sync(0xffffffffu, wt, wn0);
          const uint32_t hi1 = __shfl_sync(0xffffffffu, wt, wi1);
          const uint32_t lo1 = __shfl_sync(0xffffffffu, wt, wn1);
          const uint32_t x0 = __funnelshift_l(lo0, hi0, bo0);
          const uint32_t x1 = __funnelshift_l(lo1, hi1, bo1);
          const uint32_t r0 = x0 * syav_val;
          const uint32_t r1 = x1 * syav_val;
          b_top = (r0 & 0x87878787u) * 0x11u + r0;
          b_bot = (r1 & 0x87878787u) * 0x11u + r1;
        };
        auto step2 = [&](int k_t0, uint32_t wt0, uint32_t wt1, bool has_second) {
          uint32_t a_frag[4];
          load_a2(k_t0, has_second, a_frag);
          uint32_t b0_top, b0_bot, b1_top = 0u, b1_bot = 0u;
          decode_t3(wt0, b0_top, b0_bot);
          if (has_second) decode_t3(wt1, b1_top, b1_bot);
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        };

        int st = 0;
        if (tiles_k >= 8) {
          uint32_t c0 = load_wt(0), c1 = load_wt(1), c2 = load_wt(2), c3 = load_wt(3);
          uint32_t n0_w = load_wt(4), n1_w = load_wt(5), n2_w = load_wt(6), n3_w = load_wt(7);
          for (; st + 12 <= tiles_k; st += 4) {
            const uint32_t p0 = load_wt(st + 8);
            const uint32_t p1 = load_wt(st + 9);
            const uint32_t p2 = load_wt(st + 10);
            const uint32_t p3 = load_wt(st + 11);
            step2(st, c0, c1, true);
            step2(st + 2, c2, c3, true);
            c0 = n0_w; c1 = n1_w; c2 = n2_w; c3 = n3_w;
            n0_w = p0; n1_w = p1; n2_w = p2; n3_w = p3;
          }
          step2(st, c0, c1, true);
          step2(st + 2, c2, c3, true);
          st += 4;
          step2(st, n0_w, n1_w, true);
          step2(st + 2, n2_w, n3_w, true);
          st += 4;
        }
        for (; st < tiles_k; st += 2) {
          const uint32_t wt0 = load_wt(st);
          const bool has_second = (st + 1) < tiles_k;
          const uint32_t wt1 = has_second ? load_wt(st + 1) : 0u;
          step2(st, wt0, wt1, has_second);
        }
      } else if (code_id == kT3p5) {
        constexpr int kW = MoeCodeConst<kT3p5>::kW;  // 28
        const uint32_t* w_base =
            reinterpret_cast<const uint32_t*>(weights_raw) +
            static_cast<int64_t>(n_tile) * static_cast<int64_t>(tiles_k) * kW;
        const bool valid_w_lane = (lane < kW);
        const uint32_t k0_val = fitq_k0(phase);
        const int f_sh = 2 * phase;
        int s0_top = (lane + 1) * 6 - 24;
        if (s0_top < 0) s0_top += 384;
        const int wi0 = s0_top >> 5;
        const int wn0 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
        const uint32_t bo0 = static_cast<uint32_t>(s0_top & 31);
        const int s0_bot = (32 + lane + 1) * 6 - 24;
        const int wi1 = s0_bot >> 5;
        const int wn1 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
        const uint32_t bo1 = static_cast<uint32_t>(s0_bot & 31);
        const int f_lane0 = 12 + group;
        const int f_lane1 = 20 + group;

        auto load_wt = [&](int kt) -> uint32_t {
          return valid_w_lane ? __ldcg(w_base + static_cast<int64_t>(kt) * kW + lane) : 0u;
        };
        auto decode_t3p5 = [&](uint32_t wt, uint32_t& b_top, uint32_t& b_bot) {
          const uint32_t hi0 = __shfl_sync(0xffffffffu, wt, wi0);
          const uint32_t lo0 = __shfl_sync(0xffffffffu, wt, wn0);
          const uint32_t hi1 = __shfl_sync(0xffffffffu, wt, wi1);
          const uint32_t lo1 = __shfl_sync(0xffffffffu, wt, wn1);
          const uint32_t wf0 = __shfl_sync(0xffffffffu, wt, f_lane0);
          const uint32_t wf1 = __shfl_sync(0xffffffffu, wt, f_lane1);
          const uint32_t x0 = __funnelshift_l(lo0, hi0, bo0) >> 8;
          const uint32_t x1 = __funnelshift_l(lo1, hi1, bo1) >> 8;
          const uint32_t A0 = x0 * k0_val;
          const uint32_t A1 = x1 * k0_val;
          const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
          const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
          const uint32_t f0 = (wf0 >> f_sh) & 0x03030303u;
          const uint32_t f1 = (wf1 >> f_sh) & 0x03030303u;
          b_top = c0 + (f0 << 2);
          b_bot = c1 + (f1 << 2);
        };
        auto step2 = [&](int k_t0, uint32_t wt0, uint32_t wt1, bool has_second) {
          uint32_t a_frag[4];
          load_a2(k_t0, has_second, a_frag);
          uint32_t b0_top, b0_bot, b1_top = 0u, b1_bot = 0u;
          decode_t3p5(wt0, b0_top, b0_bot);
          if (has_second) decode_t3p5(wt1, b1_top, b1_bot);
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        };

        int st = 0;
        if (tiles_k >= 8) {
          uint32_t c0 = load_wt(0), c1 = load_wt(1), c2 = load_wt(2), c3 = load_wt(3);
          uint32_t n0_w = load_wt(4), n1_w = load_wt(5), n2_w = load_wt(6), n3_w = load_wt(7);
          for (; st + 12 <= tiles_k; st += 4) {
            const uint32_t p0 = load_wt(st + 8);
            const uint32_t p1 = load_wt(st + 9);
            const uint32_t p2 = load_wt(st + 10);
            const uint32_t p3 = load_wt(st + 11);
            step2(st, c0, c1, true);
            step2(st + 2, c2, c3, true);
            c0 = n0_w; c1 = n1_w; c2 = n2_w; c3 = n3_w;
            n0_w = p0; n1_w = p1; n2_w = p2; n3_w = p3;
          }
          step2(st, c0, c1, true);
          step2(st + 2, c2, c3, true);
          st += 4;
          step2(st, n0_w, n1_w, true);
          step2(st + 2, n2_w, n3_w, true);
          st += 4;
        }
        for (; st < tiles_k; st += 2) {
          const uint32_t wt0 = load_wt(st);
          const bool has_second = (st + 1) < tiles_k;
          const uint32_t wt1 = has_second ? load_wt(st + 1) : 0u;
          step2(st, wt0, wt1, has_second);
        }
      } else if (code_id == kT4) {
        constexpr int kW = MoeCodeConst<kT4>::kW;  // 32
        const uint32_t* w_base =
            reinterpret_cast<const uint32_t*>(weights_raw) +
            static_cast<int64_t>(n_tile) * static_cast<int64_t>(tiles_k) * kW + lane;
        const uint32_t k0_val = fitq_k0(phase);
        const uint32_t k1_val = fitq_k1(phase);
        const int f_sh = 2 * phase;
        const uint32_t s0_0 = static_cast<uint32_t>(lane - 3) << 3;
        const int wi0 = static_cast<int>((s0_0 >> 5) & 15u);
        const int wn0 = (wi0 + 1) & 15;
        const int wi1 = wi0 ^ 8;
        const int wn1 = wn0 ^ 8;
        const uint32_t bo = s0_0 & 31u;
        const int f_lane0 = 16 + group;
        const int f_lane1 = 24 + group;

        auto load_wt = [&](int kt) -> uint32_t {
          return __ldcg(w_base + static_cast<int64_t>(kt) * kW);
        };
        auto decode_t4 = [&](uint32_t wt, uint32_t& b_top, uint32_t& b_bot) {
          const uint32_t hi0 = __shfl_sync(0xffffffffu, wt, wi0);
          const uint32_t lo0 = __shfl_sync(0xffffffffu, wt, wn0);
          const uint32_t hi1 = __shfl_sync(0xffffffffu, wt, wi1);
          const uint32_t lo1 = __shfl_sync(0xffffffffu, wt, wn1);
          const uint32_t wf0 = __shfl_sync(0xffffffffu, wt, f_lane0);
          const uint32_t wf1 = __shfl_sync(0xffffffffu, wt, f_lane1);
          const uint32_t x0 = __funnelshift_l(lo0, hi0, bo);
          const uint32_t x1 = __funnelshift_l(lo1, hi1, bo);
          const uint32_t A0 = x0 * k0_val;
          const uint32_t B0 = x0 * k1_val;
          const uint32_t A1 = x1 * k0_val;
          const uint32_t B1 = x1 * k1_val;
          const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
          const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
          const uint32_t f0 = (wf0 >> f_sh) & 0x03030303u;
          const uint32_t f1 = (wf1 >> f_sh) & 0x03030303u;
          b_top = c0 + (f0 << 2);
          b_bot = c1 + (f1 << 2);
        };
        auto step2 = [&](int k_t0, uint32_t wt0, uint32_t wt1, bool has_second) {
          uint32_t a_frag[4];
          load_a2(k_t0, has_second, a_frag);
          uint32_t b0_top, b0_bot, b1_top = 0u, b1_bot = 0u;
          decode_t4(wt0, b0_top, b0_bot);
          if (has_second) decode_t4(wt1, b1_top, b1_bot);
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        };

        int st = 0;
        if (tiles_k >= 8) {
          uint32_t c0 = load_wt(0), c1 = load_wt(1), c2 = load_wt(2), c3 = load_wt(3);
          uint32_t n0_w = load_wt(4), n1_w = load_wt(5), n2_w = load_wt(6), n3_w = load_wt(7);
          for (; st + 12 <= tiles_k; st += 4) {
            const uint32_t p0 = load_wt(st + 8);
            const uint32_t p1 = load_wt(st + 9);
            const uint32_t p2 = load_wt(st + 10);
            const uint32_t p3 = load_wt(st + 11);
            step2(st, c0, c1, true);
            step2(st + 2, c2, c3, true);
            c0 = n0_w; c1 = n1_w; c2 = n2_w; c3 = n3_w;
            n0_w = p0; n1_w = p1; n2_w = p2; n3_w = p3;
          }
          step2(st, c0, c1, true);
          step2(st + 2, c2, c3, true);
          st += 4;
          step2(st, n0_w, n1_w, true);
          step2(st + 2, n2_w, n3_w, true);
          st += 4;
        }
        for (; st < tiles_k; st += 2) {
          const uint32_t wt0 = load_wt(st);
          const bool has_second = (st + 1) < tiles_k;
          const uint32_t wt1 = has_second ? load_wt(st + 1) : 0u;
          step2(st, wt0, wt1, has_second);
        }
      } else {
        // Generic safe fallback for any other FITQ code (kT2, kT2p5, kT5, kT6, kPlain8).
        const int W = (code_id == kPlain8) ? 0 : get_code_spec(code_id).W;
        const CodeSpec spec = (code_id == kPlain8) ? CodeSpec{} : get_code_spec(code_id);
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(weights_raw);
        const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(weights_raw);
        for (int st = 0; st < tiles_k; st += 2) {
          const bool has_second = (st + 1) < tiles_k;
          uint32_t a_frag[4];
          load_a2(st, has_second, a_frag);
          uint32_t b0_top, b0_bot, b1_top = 0u, b1_bot = 0u;
          if (code_id == kPlain8) {
            const int64_t k0 = static_cast<int64_t>(st) * 16;
            const int64_t nr0 = static_cast<int64_t>(n_tile) * 16 + group;
            const int64_t nr1 = nr0 + 8;
            b0_top = __ldg(reinterpret_cast<const uint32_t*>(w_u8 + nr0 * K_dim + k0 + col4));
            b0_bot = __ldg(reinterpret_cast<const uint32_t*>(w_u8 + nr1 * K_dim + k0 + col4));
            if (has_second) {
              b1_top = __ldg(reinterpret_cast<const uint32_t*>(w_u8 + nr0 * K_dim + k0 + 16 + col4));
              b1_bot = __ldg(reinterpret_cast<const uint32_t*>(w_u8 + nr1 * K_dim + k0 + 16 + col4));
            }
          } else {
            const uint32_t* w0 = w_u32 + (static_cast<int64_t>(n_tile) * tiles_k + st) * W;
            b0_top = decode_ring_step(w0, lane, 64, spec);
            b0_bot = decode_ring_step(w0, 32 + lane, 64, spec);
            if (has_second) {
              const uint32_t* w1 = w0 + W;
              b1_top = decode_ring_step(w1, lane, 64, spec);
              b1_bot = decode_ring_step(w1, 32 + lane, 64, spec);
            }
          }
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        }
      }
    }

    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (valid_n_warp && group < row_count) {
      const int col_pair = phase * 2;
      const int lc0 = warp * 16 + col_pair;
      const int lc1 = lc0 + 1;
      const int lc2 = lc0 + 8;
      const int lc3 = lc2 + 1;
      const int64_t gc0 = n0 + lc0;
      const int64_t gc1 = n0 + lc1;
      const int64_t gc2 = n0 + lc2;
      const int64_t gc3 = n0 + lc3;
      const float am = s_am[group];
      const int32_t sa = s_sa[group];
      if (gc0 < N_dim) {
        s_out[group * kMoeOutStride + lc0] = fitq_a8_epilogue_val(
            acc[0][0], sa, eff_c256, am, unit, __half2float(s_row[gc0]), code_id);
      }
      if (gc1 < N_dim) {
        s_out[group * kMoeOutStride + lc1] = fitq_a8_epilogue_val(
            acc[0][1], sa, eff_c256, am, unit, __half2float(s_row[gc1]), code_id);
      }
      if (gc2 < N_dim) {
        s_out[group * kMoeOutStride + lc2] = fitq_a8_epilogue_val(
            acc[1][0], sa, eff_c256, am, unit, __half2float(s_row[gc2]), code_id);
      }
      if (gc3 < N_dim) {
        s_out[group * kMoeOutStride + lc3] = fitq_a8_epilogue_val(
            acc[1][1], sa, eff_c256, am, unit, __half2float(s_row[gc3]), code_id);
      }
    }
    __syncthreads();

    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
        s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, tid, 8);
    __syncthreads();
  }
}

// Compile-time code_id specialized grouped MoE GEMM kernel (zero switch/spill overhead).
template <int kBM, int kCodeId>
__global__ void __launch_bounds__((kBM >= 64) ? 256 : 128, (kBM == 128) ? 1 : 2)
moe_grouped_gemm_code_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int64_t s_row_idx[kBM];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= N_dim || total_tiles <= 0) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (tid < row_count) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    moe_gemm_tile_impl<kBM, kCodeId>(
        smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs,
        unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
  }
}

// Runtime fallback grouped MoE GEMM kernel for mixed-code layers.
template <int kBM>
__global__ void __launch_bounds__((kBM >= 64) ? 256 : 128, (kBM == 128) ? 1 : 2)
moe_grouped_gemm_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,  // 0 = gate_up, 1 = down
    int64_t K_dim,
    int64_t N_dim,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int64_t s_row_idx[kBM];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= N_dim || total_tiles <= 0) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int code_id = static_cast<int>(meta[0]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (tid < row_count) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    switch (code_id) {
      case kT2:
        moe_gemm_tile_impl<kBM, kT2>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT2p5:
        moe_gemm_tile_impl<kBM, kT2p5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT3:
        moe_gemm_tile_impl<kBM, kT3>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT3p5:
        moe_gemm_tile_impl<kBM, kT3p5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT4:
        moe_gemm_tile_impl<kBM, kT4>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT5:
        moe_gemm_tile_impl<kBM, kT5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kT6:
        moe_gemm_tile_impl<kBM, kT6>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
      case kPlain8:
        moe_gemm_tile_impl<kBM, kPlain8>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_dim, N_dim, n0, row_start, row_count, out);
        break;
    }
  }
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* s_red, int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, d));
  }
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    if (lane == 0) s_red[0] = v;
  }
  __syncthreads();
  return s_red[0];
}

__device__ __forceinline__ int32_t block_reduce_sum_256(int32_t val, int32_t* s_red, int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, d);
  }
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  if (warp == 0) {
    int32_t v = (lane < 8) ? s_red[lane] : 0;
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    if (lane == 0) s_red[0] = v;
  }
  __syncthreads();
  return s_red[0];
}

// Fused SwiGLU + swiglu_limit + per-expert R_in_down + A8 quant (1-pass for I <= 16384).
__global__ void moe_swiglu_had_quant_kernel(
    const __nv_bfloat16* __restrict__ interm_gu,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_experts,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    int64_t I,
    float swiglu_limit,
    int8_t* __restrict__ a2_i8,
    float* __restrict__ amax2,
    int32_t* __restrict__ sum_a2) {
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  float* s_row = reinterpret_cast<float*>(dyn_smem);
  __shared__ float s_max[8];
  __shared__ int32_t s_sum[8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int total_rows = route_table[0];

  for (int r = blockIdx.x; r < total_rows; r += gridDim.x) {
    const int e = sorted_experts[r];
    const uint32_t* sign_in =
        reinterpret_cast<const uint32_t*>(expert_ptrs[(static_cast<int64_t>(e) * 2 + 1) * 4 + 2]);
    const int rot_in =
        static_cast<int>(expert_meta[(static_cast<int64_t>(e) * 2 + 1) * 6 + 3]);

    const __nv_bfloat16* g_ptr = interm_gu + static_cast<int64_t>(r) * (2 * I);
    const __nv_bfloat16* u_ptr = g_ptr + I;

    float local_max = 0.0f;
    if (rot_in <= 128) {
      for (int64_t base = static_cast<int64_t>(warp) * 128; base < I; base += 8 * 128) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t col = base + lane + 32 * i;
          if (col < I) {
            float g = __bfloat162float(g_ptr[col]);
            float u = __bfloat162float(u_ptr[col]);
            swiglu_clamp(g, u, swiglu_limit);
            const float act = (g / (1.0f + __expf(-g))) * u;
            v[i] = apply_sign_bit(act, sign_in, col);
          } else {
            v[i] = 0.0f;
          }
        }
        if (rot_in > 1) hadamard_le128_warp(v, lane, rot_in);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t col = base + lane + 32 * i;
          if (col < I) {
            s_row[col] = v[i];
            local_max = fmaxf(local_max, fabsf(v[i]));
          }
        }
      }
    } else {
      for (int64_t col = tid; col < I; col += 256) {
        float g = __bfloat162float(g_ptr[col]);
        float u = __bfloat162float(u_ptr[col]);
        swiglu_clamp(g, u, swiglu_limit);
        const float act = (g / (1.0f + __expf(-g))) * u;
        s_row[col] = apply_sign_bit(act, sign_in, col);
      }
      __syncthreads();
      for (int64_t blk = 0; blk < I; blk += rot_in) {
        local_max = fmaxf(local_max, hadamard_cta_256_with_max(s_row + blk, rot_in, tid));
      }
    }

    const float row_amax = fmaxf(block_reduce_max_256(local_max, s_max, tid), 1e-8f);
    if (tid == 0) amax2[r] = row_amax;

    const float s = __fdiv_rn(127.0f, row_amax);
    int32_t local_sum = 0;
    int8_t* dst = a2_i8 + static_cast<int64_t>(r) * I;
    const int64_t I4 = I >> 2;
    int32_t* dst_i32 = reinterpret_cast<int32_t*>(dst);
    for (int64_t idx4 = tid; idx4 < I4; idx4 += 256) {
      const float4 fv = *reinterpret_cast<const float4*>(&s_row[idx4 << 2]);
      int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.x, s))));
      int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.y, s))));
      int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.z, s))));
      int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.w, s))));
      local_sum += q0 + q1 + q2 + q3;
      const uint32_t packed =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
      dst_i32[idx4] = static_cast<int32_t>(packed);
    }
    const int32_t row_sum = block_reduce_sum_256(local_sum, s_sum, tid);
    if (tid == 0) sum_a2[r] = row_sum;
    __syncthreads();
  }
}

__device__ __forceinline__ float weight_to_f32(float w) { return w; }
__device__ __forceinline__ float weight_to_f32(__nv_bfloat16 w) { return __bfloat162float(w); }

template <typename WeightT>
__global__ void moe_combine_kernel(
    const __nv_bfloat16* __restrict__ down_out,
    const WeightT* __restrict__ topk_weights,
    const int32_t* __restrict__ assign_to_sorted,
    int64_t M,
    int64_t D,
    int64_t topk,
    __nv_bfloat16* __restrict__ out) {
  const int64_t m = blockIdx.x;
  if (m >= M) return;

  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int64_t k = 0; k < topk; ++k) {
      const int32_t pos = assign_to_sorted[m * topk + k];
      if (pos >= 0) {
        acc += weight_to_f32(topk_weights[m * topk + k]) *
               __bfloat162float(down_out[static_cast<int64_t>(pos) * D + d]);
      }
    }
    out[m * D + d] = __float2bfloat16_rn(acc);
  }
}

}  // namespace

int64_t fitq_moe_workspace_size(
    int64_t max_rows, int64_t hidden_size, int64_t intermediate_size,
    int64_t topk, int64_t local_experts) {
  TORCH_CHECK(max_rows >= 0 && hidden_size > 0 && intermediate_size > 0 &&
                  topk > 0 && local_experts > 0,
              "Invalid fitq_moe_workspace_size arguments");
  const int64_t A = checked_mul(max_rows, topk);
  const int64_t route_words = MoeRouteLayout::total_ints(A);
  const int64_t a1_words = (checked_mul(max_rows, hidden_size) + 15) / 16 * 4;
  const int64_t stat1_words = checked_mul((max_rows + 3) / 4 * 4, 2);
  const int64_t interm_words = (checked_mul(A, checked_mul(2, intermediate_size)) * 2 + 15) / 16 * 4;
  const int64_t a2_words = (checked_mul(A, intermediate_size) + 15) / 16 * 4;
  const int64_t stat2_words = checked_mul((A + 3) / 4 * 4, 2);
  const int64_t down_words = (checked_mul(A, hidden_size) * 2 + 15) / 16 * 4;
  const int64_t i32_stage_words =
      (A <= 512)
          ? (checked_mul(A, std::max(checked_mul(2, intermediate_size), hidden_size)) + 3) / 4 * 4
          : 0;

  int64_t total = route_words;
  total = checked_add(total, a1_words);
  total = checked_add(total, stat1_words);
  total = checked_add(total, interm_words);
  total = checked_add(total, a2_words);
  total = checked_add(total, stat2_words);
  total = checked_add(total, down_words);
  total = checked_add(total, i32_stage_words);
  return std::max<int64_t>(1, total);
}

template <int kBM>
size_t moe_gemm_smem_for_code(int code_id) {
  const size_t out_bytes =
      static_cast<size_t>(std::min(32, kBM)) * kMoeOutStride * sizeof(float);
  size_t b_stage = static_cast<size_t>(kMoeBN) * kMoeAStride;
  if (code_id >= kT2 && code_id <= kT6) {
    b_stage = static_cast<size_t>(32) * get_code_spec(code_id).W * sizeof(uint32_t);
  }
  const size_t stage_bytes =
      static_cast<size_t>(kMoeStages) * (static_cast<size_t>(kBM) * kMoeAStride + b_stage);
  return std::max(stage_bytes, out_bytes);
}

template <int kBM, typename Fn>
void dispatch_moe_gemm_code(
    int code_id, dim3 grid, size_t smem_fallback, cudaStream_t stream, Fn&& launch_fn) {
  auto run_code = [&](auto tag) {
    constexpr int kC = decltype(tag)::value;
    const size_t smem = moe_gemm_smem_for_code<kBM>(kC);
    if (smem > 48 * 1024 - 256) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          moe_grouped_gemm_code_kernel<kBM, kC>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem)));
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_grouped_gemm_code_kernel<kBM, kC>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    launch_fn(moe_grouped_gemm_code_kernel<kBM, kC>, grid, smem, stream);
  };
  switch (code_id) {
    case kT2: run_code(std::integral_constant<int, kT2>{}); break;
    case kT2p5: run_code(std::integral_constant<int, kT2p5>{}); break;
    case kT3: run_code(std::integral_constant<int, kT3>{}); break;
    case kT3p5: run_code(std::integral_constant<int, kT3p5>{}); break;
    case kT4: run_code(std::integral_constant<int, kT4>{}); break;
    case kT5: run_code(std::integral_constant<int, kT5>{}); break;
    case kT6: run_code(std::integral_constant<int, kT6>{}); break;
    case kPlain8: run_code(std::integral_constant<int, kPlain8>{}); break;
    default:
      if (smem_fallback > 48 * 1024 - 256) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            moe_grouped_gemm_kernel<kBM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_fallback)));
      }
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          moe_grouped_gemm_kernel<kBM>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared));
      launch_fn(moe_grouped_gemm_kernel<kBM>, grid, smem_fallback, stream);
      break;
  }
}

template <bool kAtomicAdd>
void launch_moe_mma_k16(
    int code_id, bool single_row, dim3 grid, cudaStream_t stream,
    const int8_t* a_i8, const int32_t* route_table, const int32_t* sorted_assign_ids,
    const int4* tile_table, const int64_t* expert_ptrs, const int64_t* expert_meta,
    int stage_id, int64_t K_dim, int64_t N_dim, int64_t topk, bool gather_by_topk,
    int splits, int32_t* stage_i32) {
  auto run_code = [&](auto tag) {
    constexpr int kC = decltype(tag)::value;
    if (single_row) {
      moe_mma_k16_code_kernel<kC, 1, kAtomicAdd><<<grid, 128, 0, stream>>>(
          a_i8, route_table, sorted_assign_ids, tile_table, expert_ptrs,
          stage_id, K_dim, N_dim, topk, gather_by_topk, splits, stage_i32);
    } else {
      moe_mma_k16_code_kernel<kC, 4, kAtomicAdd><<<grid, 128, 0, stream>>>(
          a_i8, route_table, sorted_assign_ids, tile_table, expert_ptrs,
          stage_id, K_dim, N_dim, topk, gather_by_topk, splits, stage_i32);
    }
  };
  switch (code_id) {
    case kT2: run_code(std::integral_constant<int, kT2>{}); break;
    case kT2p5: run_code(std::integral_constant<int, kT2p5>{}); break;
    case kT3: run_code(std::integral_constant<int, kT3>{}); break;
    case kT3p5: run_code(std::integral_constant<int, kT3p5>{}); break;
    case kT4: run_code(std::integral_constant<int, kT4>{}); break;
    case kT5: run_code(std::integral_constant<int, kT5>{}); break;
    case kT6: run_code(std::integral_constant<int, kT6>{}); break;
    case kPlain8: run_code(std::integral_constant<int, kPlain8>{}); break;
    default:
      moe_mma_k16_kernel<kAtomicAdd><<<grid, 128, 0, stream>>>(
          a_i8, route_table, sorted_assign_ids, tile_table, expert_ptrs, expert_meta,
          stage_id, K_dim, N_dim, topk, gather_by_topk, splits, stage_i32);
      break;
  }
}

void fitq_moe_fused_cuda(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor expert_ptrs, torch::Tensor expert_meta,
    torch::Tensor expert_units, torch::Tensor expert_map,
    c10::optional<torch::Tensor> shared_gu_sign_in, int64_t shared_gu_rot_in,
    int64_t intermediate_size, double swiglu_limit, torch::Tensor out,
    torch::Tensor workspace, int64_t gu_code_id, int64_t dn_code_id) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "x must be CUDA 2D [M, D]");
  check_cuda_tensor(x, x, at::kBFloat16, "x");
  const int64_t M = x.size(0);
  const int64_t D = x.size(1);
  const int64_t I = intermediate_size;
  TORCH_CHECK(D > 0 && D % 16 == 0, "D must be positive multiple of 16");
  TORCH_CHECK(I > 0 && I % 16 == 0 && I <= 16384,
              "intermediate_size must be positive multiple of 16 and <= 16384");
  TORCH_CHECK(is_power_of_two(shared_gu_rot_in) && shared_gu_rot_in <= 4096 &&
                  D % shared_gu_rot_in == 0,
              "Invalid shared_gu_rot_in");
  const float limit = checked_swiglu_limit(swiglu_limit);

  check_integer_cuda(topk_ids, x, "topk_ids");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M, "topk_ids shape mismatch");
  const int64_t topk = topk_ids.size(1);
  TORCH_CHECK(topk > 0, "topk must be positive");

  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat ||
                  topk_weights.scalar_type() == at::kBFloat16,
              "topk_weights must be float32 or bfloat16");
  check_cuda_tensor(topk_weights, x, topk_weights.scalar_type(), "topk_weights");
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(), "topk_weights shape mismatch");

  check_cuda_tensor(expert_ptrs, x, at::kLong, "expert_ptrs");
  TORCH_CHECK(expert_ptrs.dim() == 3 && expert_ptrs.size(1) == 2 && expert_ptrs.size(2) == 4,
              "expert_ptrs must be [local_E, 2, 4] int64");
  const int64_t local_E = expert_ptrs.size(0);
  TORCH_CHECK(local_E > 0 && local_E <= 4096, "local_experts must be in 1..4096");

  check_cuda_tensor(expert_meta, x, at::kLong, "expert_meta");
  TORCH_CHECK(expert_meta.dim() == 3 && expert_meta.size(0) == local_E &&
                  expert_meta.size(1) == 2 && expert_meta.size(2) == 6,
              "expert_meta must be [local_E, 2, 6] int64");

  check_cuda_tensor(expert_units, x, at::kFloat, "expert_units");
  TORCH_CHECK(expert_units.dim() == 2 && expert_units.size(0) == local_E &&
                  expert_units.size(1) == 2,
              "expert_units must be [local_E, 2] float32");

  check_integer_cuda(expert_map, x, "expert_map");
  TORCH_CHECK(expert_map.dim() == 1 && expert_map.size(0) > 0, "expert_map must be 1D");
  const int64_t global_E = expert_map.size(0);

  check_cuda_tensor(out, x, at::kBFloat16, "out");
  TORCH_CHECK(out.sizes() == x.sizes(), "out shape must match x");
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == x.device() && workspace.is_contiguous(),
              "workspace must be contiguous CUDA tensor");
  const int64_t req_words = fitq_moe_workspace_size(M, D, I, topk, local_E);
  const int64_t ws_bytes = workspace.numel() * static_cast<int64_t>(workspace.element_size());
  TORCH_CHECK(ws_bytes >= req_words * 4, "workspace too small for fitq_moe_fused");

  check_mutations(out, workspace,
                  {&x, &topk_ids, &topk_weights, &expert_ptrs, &expert_meta, &expert_units, &expert_map});

  if (M == 0) return;

  const c10::cuda::CUDAGuard device_guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Partition workspace
  const int64_t A = M * topk;
  uint8_t* base = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const int64_t route_bytes = MoeRouteLayout::total_ints(A) * 4;
  const int64_t a1_bytes = ((M * D + 15) / 16) * 16;
  const int64_t stat1_bytes = ((M + 3) / 4) * 16;
  const int64_t interm_bytes = ((A * 2 * I * 2 + 15) / 16) * 16;
  const int64_t a2_bytes = ((A * I + 15) / 16) * 16;
  const int64_t stat2_bytes = ((A + 3) / 4) * 16;
  const int64_t down_bytes = ((A * D * 2 + 15) / 16) * 16;

  int32_t* route_table = reinterpret_cast<int32_t*>(base);
  uint8_t* ptr_a1 = base + route_bytes;
  uint8_t* ptr_amax1 = ptr_a1 + a1_bytes;
  uint8_t* ptr_sum1 = ptr_amax1 + stat1_bytes;
  __nv_bfloat16* interm_gu = reinterpret_cast<__nv_bfloat16*>(ptr_sum1 + stat1_bytes);
  int8_t* a2_i8 = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(interm_gu) + interm_bytes);
  float* amax2 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a2_i8) + a2_bytes);
  int32_t* sum_a2 = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(amax2) + stat2_bytes);
  __nv_bfloat16* down_out = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(sum_a2) + stat2_bytes);
  int32_t* stage_i32 = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(down_out) + down_bytes);

  const int32_t* sorted_assign_ids = route_table + MoeRouteLayout::sorted_offset();
  const int32_t* sorted_experts = route_table + MoeRouteLayout::sorted_experts_offset(A);
  const int32_t* assign_to_sorted = route_table + MoeRouteLayout::assign_to_sorted_offset(A);
  const int4* tile_table = reinterpret_cast<const int4*>(route_table + MoeRouteLayout::tiles_offset(A));

  const int64_t est_tiles = std::min<int64_t>(A, local_E);
  const int gu_splits = (((2 * I + 15) / 16) * est_tiles < 592) ? 2 : 1;
  const int dn_splits = (((D + 15) / 16) * est_tiles < 592) ? 2 : 1;
  const bool single_row = (M == 1);
  const int gu_cid = static_cast<int>(gu_code_id);
  const int dn_cid = static_cast<int>(dn_code_id);

  // Use register-resident 8-row N=128 small-M kernels up to A <= 384 (M <= 64 at topk=6),
  // covering both pure kT3 layers and mixed-code layers (gu=kT3, dn=mixed kT3/kT3p5/kT4).
  const bool use_t3_smallm = (gu_cid == kT3 && dn_cid == kT3 && gu_splits == 1 && dn_splits == 1 && A <= 384);
  const bool use_mixed_smallm = (!use_t3_smallm) && (gu_cid == kT3 && dn_cid == -1 && gu_splits == 1 && dn_splits == 1 && A <= 384);
  const bool use_smallm_8 = use_t3_smallm || use_mixed_smallm;
  const bool use_smallm_mma = (!use_smallm_8) && (A <= std::min<int64_t>(local_E, 128));
  const int block_rows = use_smallm_8
                             ? 8
                             : (use_smallm_mma
                                    ? 4
                                    : ((A <= 20 * local_E) ? 16 : ((A <= 48 * local_E) ? 32 : ((A <= 80 * local_E) ? 64 : 128))));

  const size_t route_smem = static_cast<size_t>(3 * local_E + 1) * sizeof(int);
  if (route_smem > 48 * 1024 - 256) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(route_smem)));
  }
  moe_route_kernel<<<1, 512, route_smem, stream>>>(
      topk_ids.data_ptr(), topk_ids.scalar_type() == at::kLong,
      expert_map.data_ptr(), expert_map.scalar_type() == at::kLong,
      A, global_E, static_cast<int>(local_E), block_rows, route_table, A);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor a1_t = torch::from_blob(ptr_a1, {M, D}, x.options().dtype(at::kChar));
  torch::Tensor amax1_t = torch::from_blob(ptr_amax1, {M}, x.options().dtype(at::kFloat));
  torch::Tensor sum1_t = torch::from_blob(ptr_sum1, {M}, x.options().dtype(at::kInt));
  fitq_had_quant_cuda(x, shared_gu_rot_in, shared_gu_sign_in, a1_t, amax1_t, sum1_t);

  const int8_t* a1_ptr = reinterpret_cast<const int8_t*>(ptr_a1);
  const float* amax1_ptr = reinterpret_cast<const float*>(ptr_amax1);
  const int32_t* sum1_ptr = reinterpret_cast<const int32_t*>(ptr_sum1);

  const int64_t max_tiles = (block_rows <= 8) ? A : std::min<int64_t>(A, local_E + A / block_rows);
  const unsigned int tile_grid_y = static_cast<unsigned int>(std::min<int64_t>(max_tiles, 4096));
  const dim3 gu_grid(static_cast<unsigned int>((2 * I + kMoeBN - 1) / kMoeBN), tile_grid_y);
  const dim3 dn_grid(static_cast<unsigned int>((D + kMoeBN - 1) / kMoeBN), tile_grid_y);

  constexpr size_t smem16 =
      std::max<size_t>(kMoeStages * (16 * kMoeAStride + kMoeBN * kMoeAStride),
                       16 * kMoeOutStride * sizeof(float));
  constexpr size_t smem32 =
      std::max<size_t>(kMoeStages * (32 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));
  constexpr size_t smem64 =
      std::max<size_t>(kMoeStages * (64 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));
  constexpr size_t smem128 =
      std::max<size_t>(kMoeStages * (128 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));

  if (block_rows == 8) {
    moe_smallm_n128_t3_kernel<<<gu_grid, 128, 0, stream>>>(
        a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
        expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
        expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 4) {
    if (gu_cid == kT4 && gu_splits == 1 && A >= 8) {
      moe_smallm_n128_u4_kernel<<<gu_grid, 256, 0, stream>>>(
          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (gu_cid == kT3 && gu_splits == 1) {
      moe_smallm_n128_t3_kernel<<<gu_grid, 128, 0, stream>>>(
          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      const dim3 mma_gu_grid(
          static_cast<unsigned int>((2 * I + 15) / 16),
          static_cast<unsigned int>(std::min<int64_t>(A, 512)),
          static_cast<unsigned int>(gu_splits));
      const dim3 epi_gu_grid(
          static_cast<unsigned int>((2 * I + 127) / 128),
          static_cast<unsigned int>(std::max<int64_t>(1, (A + 3) / 4)));
      if (gu_splits > 1) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            stage_i32, 0, static_cast<size_t>(A) * static_cast<size_t>(2 * I) * sizeof(int32_t),
            stream));
        launch_moe_mma_k16<true>(
            gu_cid, single_row, mma_gu_grid, stream, a1_ptr, route_table, sorted_assign_ids, tile_table,
            expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
            0, D, 2 * I, topk, true, gu_splits, stage_i32);
      } else {
        launch_moe_mma_k16<false>(
            gu_cid, single_row, mma_gu_grid, stream, a1_ptr, route_table, sorted_assign_ids, tile_table,
            expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
            0, D, 2 * I, topk, true, 1, stage_i32);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      moe_dp4a_epilogue_kernel<<<epi_gu_grid, 128, 0, stream>>>(
          stage_i32, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, sorted_experts,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 0, 2 * I, topk, true, interm_gu);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else if (block_rows == 16) {
    dispatch_moe_gemm_code<16>(
        gu_cid, gu_grid, smem16, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 32) {
    dispatch_moe_gemm_code<32>(
        gu_cid, gu_grid, smem32, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 64) {
    dispatch_moe_gemm_code<64>(
        gu_cid, gu_grid, smem64, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    dispatch_moe_gemm_code<128>(
        gu_cid, gu_grid, smem128, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const size_t swiglu_smem = static_cast<size_t>(std::max<int64_t>(I, 256)) * sizeof(float);
  if (swiglu_smem > 48 * 1024 - 256) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_swiglu_had_quant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(swiglu_smem)));
  }
  moe_swiglu_had_quant_kernel<<<launch_blocks(A, 512), 256, swiglu_smem, stream>>>(
      interm_gu, route_table, sorted_experts, expert_ptrs.data_ptr<int64_t>(),
      expert_meta.data_ptr<int64_t>(), I, limit, a2_i8, amax2, sum_a2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (block_rows == 8) {
    if (dn_cid == kT3) {
      moe_smallm_n128_t3_kernel<<<dn_grid, 128, 0, stream>>>(
          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
    } else {
      moe_smallm_n128_mixed_kernel<<<dn_grid, 256, 0, stream>>>(
          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 4) {
    if (dn_cid == kT4 && dn_splits == 1 && A >= 8) {
      moe_smallm_n128_u4_kernel<<<dn_grid, 256, 0, stream>>>(
          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (dn_cid == kT3 && dn_splits == 1) {
      moe_smallm_n128_t3_kernel<<<dn_grid, 128, 0, stream>>>(
          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      const dim3 mma_dn_grid(
          static_cast<unsigned int>((D + 15) / 16),
          static_cast<unsigned int>(std::min<int64_t>(A, 512)),
          static_cast<unsigned int>(dn_splits));
      const dim3 epi_dn_grid(
          static_cast<unsigned int>((D + 127) / 128),
          static_cast<unsigned int>(std::max<int64_t>(1, (A + 3) / 4)));
      if (dn_splits > 1) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            stage_i32, 0, static_cast<size_t>(A) * static_cast<size_t>(D) * sizeof(int32_t),
            stream));
        launch_moe_mma_k16<true>(
            dn_cid, single_row, mma_dn_grid, stream, a2_i8, route_table, sorted_assign_ids, tile_table,
            expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
            1, I, D, topk, false, dn_splits, stage_i32);
      } else {
        launch_moe_mma_k16<false>(
            dn_cid, single_row, mma_dn_grid, stream, a2_i8, route_table, sorted_assign_ids, tile_table,
            expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
            1, I, D, topk, false, 1, stage_i32);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      moe_dp4a_epilogue_kernel<<<epi_dn_grid, 128, 0, stream>>>(
          stage_i32, amax2, sum_a2, route_table, sorted_assign_ids, sorted_experts,
          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
          expert_units.data_ptr<float>(), 1, D, topk, false, down_out);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else if (block_rows == 16) {
    dispatch_moe_gemm_code<16>(
        dn_cid, dn_grid, smem16, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 32) {
    dispatch_moe_gemm_code<32>(
        dn_cid, dn_grid, smem32, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 64) {
    dispatch_moe_gemm_code<64>(
        dn_cid, dn_grid, smem64, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    dispatch_moe_gemm_code<128>(
        dn_cid, dn_grid, smem128, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (topk_weights.scalar_type() == at::kFloat) {
    moe_combine_kernel<float><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        down_out, topk_weights.data_ptr<float>(), assign_to_sorted, M, D, topk,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  } else {
    moe_combine_kernel<__nv_bfloat16><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        down_out, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr<at::BFloat16>()),
        assign_to_sorted, M, D, topk,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Self-cleaning open-addressing GPU hash deduplicator for multi-token sparse MLA.
// Deduplicates [M, topk] int32 KV row indices into (u_idx[0..U), u_mask[0..U))
// where bit m of u_mask[p] is 1 iff token m selected u_idx[p].
// 100% CUDA-graph safe (fixed grids, zero dynamic allocation, self-cleaning table).
__global__ void mla_union_insert_kernel(
    const int32_t* __restrict__ indices,
    int32_t* __restrict__ hash_keys,
    int32_t* __restrict__ hash_masks,
    int32_t* __restrict__ u_idx,
    int32_t* __restrict__ u_slot,
    int32_t* __restrict__ u_count,
    int64_t stride_m,
    int32_t topk,
    int32_t max_u,
    uint32_t hash_mask) {
  const int m = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (j >= topk) return;
  const int32_t idx = indices[static_cast<int64_t>(m) * stride_m + j];
  if (idx < 0) return;
  const int32_t bit = 1 << m;
  uint32_t h = (static_cast<uint32_t>(idx) * 2654435761u) & hash_mask;
  while (true) {
    const int32_t old = atomicCAS(&hash_keys[h], -1, idx);
    if (old == -1) {
      const int32_t pos = atomicAdd(u_count, 1);
      if (pos < max_u) {
        u_idx[pos] = idx;
        u_slot[pos] = static_cast<int32_t>(h);
      }
      atomicOr(&hash_masks[h], bit);
      return;
    }
    if (old == idx) {
      atomicOr(&hash_masks[h], bit);
      return;
    }
    h = (h + 1u) & hash_mask;
  }
}

__global__ void mla_union_finalize_kernel(
    int32_t* __restrict__ hash_keys,
    int32_t* __restrict__ hash_masks,
    const int32_t* __restrict__ u_slot,
    int32_t* __restrict__ u_mask,
    int32_t* __restrict__ u_count,
    int32_t max_u) {
  const int32_t raw_n = u_count[0];
  const int32_t n = raw_n < max_u ? raw_n : max_u;
  const int32_t p = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (p < n) {
    const int32_t slot = u_slot[p];
    u_mask[p] = hash_masks[slot];
    hash_keys[slot] = -1;
    hash_masks[slot] = 0;
  }
  if (p == 0 && raw_n > max_u) {
    u_count[0] = max_u;
  }
}

void fitq_mla_union_indices_cuda(
    torch::Tensor indices, torch::Tensor hash_keys, torch::Tensor hash_masks,
    torch::Tensor u_idx, torch::Tensor u_slot, torch::Tensor u_mask,
    torch::Tensor u_count) {
  TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt,
              "fitq_mla_union_indices: indices must be CUDA int32");
  TORCH_CHECK(indices.dim() == 2 || indices.dim() == 3,
              "fitq_mla_union_indices: indices must be 2D [M, topk] or 3D [M, 1, topk]");
  const int32_t M = static_cast<int32_t>(indices.size(0));
  const int32_t topk = static_cast<int32_t>(indices.size(indices.dim() - 1));
  TORCH_CHECK(M > 0 && M <= 31, "fitq_mla_union_indices: M must be in 1..31");
  const int64_t stride_m = indices.stride(0);
  const int32_t hash_size = static_cast<int32_t>(hash_keys.numel());
  TORCH_CHECK((hash_size & (hash_size - 1)) == 0 && hash_size >= 4096,
              "fitq_mla_union_indices: hash_keys size must be power of 2 >= 4096");
  const int32_t max_u = static_cast<int32_t>(u_idx.numel());
  auto stream = at::cuda::getCurrentCUDAStream(indices.get_device()).stream();

  C10_CUDA_CHECK(cudaMemsetAsync(u_count.data_ptr<int32_t>(), 0, sizeof(int32_t), stream));
  const dim3 ins_grid(
      static_cast<unsigned int>(M),
      static_cast<unsigned int>((topk + 255) / 256));
  mla_union_insert_kernel<<<ins_grid, 256, 0, stream>>>(
      indices.data_ptr<int32_t>(),
      hash_keys.data_ptr<int32_t>(),
      hash_masks.data_ptr<int32_t>(),
      u_idx.data_ptr<int32_t>(),
      u_slot.data_ptr<int32_t>(),
      u_count.data_ptr<int32_t>(),
      stride_m,
      topk,
      max_u,
      static_cast<uint32_t>(hash_size - 1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const unsigned int fin_blocks = static_cast<unsigned int>((max_u + 255) / 256);
  mla_union_finalize_kernel<<<fin_blocks, 256, 0, stream>>>(
      hash_keys.data_ptr<int32_t>(),
      hash_masks.data_ptr<int32_t>(),
      u_slot.data_ptr<int32_t>(),
      u_mask.data_ptr<int32_t>(),
      u_count.data_ptr<int32_t>(),
      max_u);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Batched multi-group variant for c=2..3 decode (G groups of up to group_size <= 8 tokens each).
__global__ void mla_union_insert_batched_kernel(
    const int32_t* __restrict__ indices,
    int32_t* __restrict__ hash_keys,
    int32_t* __restrict__ hash_masks,
    int32_t* __restrict__ u_idx,
    int32_t* __restrict__ u_slot,
    int32_t* __restrict__ u_count,
    int64_t stride_m,
    int32_t M_total,
    int32_t group_size,
    int32_t topk,
    int32_t max_u,
    int32_t hash_size,
    uint32_t hash_mask) {
  const int g = static_cast<int>(blockIdx.z);
  const int local_m = static_cast<int>(blockIdx.x);
  const int m = g * group_size + local_m;
  if (m >= M_total) return;
  const int j = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  if (j >= topk) return;
  const int32_t idx = indices[static_cast<int64_t>(m) * stride_m + j];
  if (idx < 0) return;

  int32_t* hk = hash_keys + static_cast<int64_t>(g) * hash_size;
  int32_t* hm = hash_masks + static_cast<int64_t>(g) * hash_size;
  int32_t* ui = u_idx + static_cast<int64_t>(g) * max_u;
  int32_t* us = u_slot + static_cast<int64_t>(g) * max_u;
  int32_t* uc = u_count + g;

  const int32_t bit = 1 << local_m;
  uint32_t h = (static_cast<uint32_t>(idx) * 2654435761u) & hash_mask;
  while (true) {
    const int32_t old = atomicCAS(&hk[h], -1, idx);
    if (old == -1) {
      const int32_t pos = atomicAdd(uc, 1);
      if (pos < max_u) {
        ui[pos] = idx;
        us[pos] = static_cast<int32_t>(h);
      }
      atomicOr(&hm[h], bit);
      return;
    }
    if (old == idx) {
      atomicOr(&hm[h], bit);
      return;
    }
    h = (h + 1u) & hash_mask;
  }
}

__global__ void mla_union_finalize_batched_kernel(
    int32_t* __restrict__ hash_keys,
    int32_t* __restrict__ hash_masks,
    const int32_t* __restrict__ u_slot,
    int32_t* __restrict__ u_mask,
    int32_t* __restrict__ u_count,
    int32_t max_u,
    int32_t hash_size) {
  const int g = static_cast<int>(blockIdx.y);
  int32_t* hk = hash_keys + static_cast<int64_t>(g) * hash_size;
  int32_t* hm = hash_masks + static_cast<int64_t>(g) * hash_size;
  const int32_t* us = u_slot + static_cast<int64_t>(g) * max_u;
  int32_t* um = u_mask + static_cast<int64_t>(g) * max_u;
  int32_t* uc = u_count + g;

  const int32_t raw_n = uc[0];
  const int32_t n = raw_n < max_u ? raw_n : max_u;
  const int32_t p = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (p < n) {
    const int32_t slot = us[p];
    um[p] = hm[slot];
    hk[slot] = -1;
    hm[slot] = 0;
  }
  if (p == 0 && raw_n > max_u) {
    uc[0] = max_u;
  }
}

void fitq_mla_union_indices_batched_cuda(
    torch::Tensor indices, torch::Tensor hash_keys, torch::Tensor hash_masks,
    torch::Tensor u_idx, torch::Tensor u_slot, torch::Tensor u_mask,
    torch::Tensor u_count, int64_t group_size) {
  TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt,
              "fitq_mla_union_indices_batched: indices must be CUDA int32");
  const int32_t M_total = static_cast<int32_t>(indices.size(0));
  const int32_t topk = static_cast<int32_t>(indices.size(indices.dim() - 1));
  const int32_t gs = static_cast<int32_t>(group_size);
  TORCH_CHECK(gs > 0 && gs <= 8, "group_size must be in 1..8");
  const int32_t G = (M_total + gs - 1) / gs;
  const int32_t hash_size = static_cast<int32_t>(hash_keys.size(1));
  const int32_t max_u = static_cast<int32_t>(u_idx.size(1));
  TORCH_CHECK(hash_keys.size(0) >= G && u_idx.size(0) >= G && u_count.numel() >= G,
              "workspace group capacity too small");
  auto stream = at::cuda::getCurrentCUDAStream(indices.get_device()).stream();

  C10_CUDA_CHECK(cudaMemsetAsync(u_count.data_ptr<int32_t>(), 0, static_cast<size_t>(G) * sizeof(int32_t), stream));
  const dim3 ins_grid(
      static_cast<unsigned int>(gs),
      static_cast<unsigned int>((topk + 255) / 256),
      static_cast<unsigned int>(G));
  mla_union_insert_batched_kernel<<<ins_grid, 256, 0, stream>>>(
      indices.data_ptr<int32_t>(),
      hash_keys.data_ptr<int32_t>(),
      hash_masks.data_ptr<int32_t>(),
      u_idx.data_ptr<int32_t>(),
      u_slot.data_ptr<int32_t>(),
      u_count.data_ptr<int32_t>(),
      indices.stride(0),
      M_total,
      gs,
      topk,
      max_u,
      hash_size,
      static_cast<uint32_t>(hash_size - 1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const dim3 fin_grid(static_cast<unsigned int>((max_u + 255) / 256), static_cast<unsigned int>(G));
  mla_union_finalize_batched_kernel<<<fin_grid, 256, 0, stream>>>(
      hash_keys.data_ptr<int32_t>(),
      hash_masks.data_ptr<int32_t>(),
      u_slot.data_ptr<int32_t>(),
      u_mask.data_ptr<int32_t>(),
      u_count.data_ptr<int32_t>(),
      max_u,
      hash_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq
