#include "common.cuh"
#include "hadamard.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace fitq {
namespace {

constexpr int kHqThreads = 256;
constexpr int kHqWarps = kHqThreads / 32;
constexpr int kHqMaxSmemElems = 16384;  // 64 KiB dynamic shared memory

template <int kWarps>
__device__ __forceinline__ float block_reduce_max_n(float val, float* s_red, int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, d));
  }
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    if (lane == 0) s_red[0] = v;
  }
  __syncthreads();
  return s_red[0];
}

template <int kWarps>
__device__ __forceinline__ int32_t block_reduce_sum_n(int32_t val, int32_t* s_red, int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, d);
  }
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  if (warp == 0) {
    int32_t v = (lane < kWarps) ? s_red[lane] : 0;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    if (lane == 0) s_red[0] = v;
  }
  __syncthreads();
  return s_red[0];
}

// Fast 1-pass kernel for K <= 16384 and rot_in <= 128 (warp-only FWHT, low register pressure).
__global__ void had_quant_1pass_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t M,
    int64_t K,
    int rot_in,
    const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ a_i8,
    float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a_out) {
  constexpr int kThreads = 512;
  constexpr int kWarps = kThreads / 32;
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  float* s_row = reinterpret_cast<float*>(dyn_smem);
  __shared__ float s_max[kWarps];
  __shared__ int32_t s_sum[kWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int64_t m = blockIdx.x; m < M; m += gridDim.x) {
    const __nv_bfloat16* x_row = x + m * K;

    float local_max = 0.0f;
    for (int64_t base = static_cast<int64_t>(warp) * 128; base < K;
         base += static_cast<int64_t>(kWarps) * 128) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t col = base + lane + 32 * i;
        if (col < K) {
          float val = __bfloat162float(x_row[col]);
          v[i] = apply_sign_bit(val, sign_in, col);
        } else {
          v[i] = 0.0f;
        }
      }
      if (rot_in > 1) {
        hadamard_le128_warp(v, lane, rot_in);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t col = base + lane + 32 * i;
        if (col < K) {
          s_row[col] = v[i];
          local_max = fmaxf(local_max, fabsf(v[i]));
        }
      }
    }
    const float row_amax = fmaxf(block_reduce_max_n<kWarps>(local_max, s_max, tid), 1e-8f);
    if (tid == 0) amax_out[m] = row_amax;

    const float s = __fdiv_rn(127.0f, row_amax);
    int32_t local_sum = 0;
    int8_t* dst_row = a_i8 + m * K;
    const int64_t K4 = K >> 2;
    int32_t* dst_i32 = reinterpret_cast<int32_t*>(dst_row);
    for (int64_t idx4 = tid; idx4 < K4; idx4 += kThreads) {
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
    const int32_t row_sum = block_reduce_sum_n<kWarps>(local_sum, s_sum, tid);
    if (tid == 0) sum_a_out[m] = row_sum;
    __syncthreads();
  }
}

// Fast 1-pass kernel for K <= 16384 and rot_in > 128 (256 threads per CTA).
// Templated on kRotIn to keep FWHT register arrays unspilled (STACK:0) and fuse local_max.
template <int kRotIn>
__global__ void had_quant_1pass_cta_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t M,
    int64_t K,
    const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ a_i8,
    float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a_out) {
  constexpr int kThreads = kHqThreads;
  constexpr int kWarps = kHqWarps;
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  float* s_row = reinterpret_cast<float*>(dyn_smem);
  __shared__ float s_max[kWarps];
  __shared__ int32_t s_sum[kWarps];

  const int tid = threadIdx.x;

  for (int64_t m = blockIdx.x; m < M; m += gridDim.x) {
    const __nv_bfloat16* x_row = x + m * K;

    // Vectorized 8x BF16 (16B) loads into s_row (K is guaranteed multiple of 16)
    const int64_t K8 = K >> 3;
    const uint4* x_v8 = reinterpret_cast<const uint4*>(x_row);
    for (int64_t idx8 = tid; idx8 < K8; idx8 += kThreads) {
      const uint4 raw = __ldg(&x_v8[idx8]);
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int64_t col0 = idx8 << 3;
      const uint32_t s_word = (sign_in != nullptr) ? __ldg(&sign_in[col0 >> 5]) : 0u;
      const int bit_base = static_cast<int>(col0 & 31);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fv = __bfloat1622float2(pairs[p]);
        const int b0 = bit_base + (p << 1);
        const float v0 = (sign_in != nullptr && ((s_word >> b0) & 1u)) ? -fv.x : fv.x;
        const float v1 = (sign_in != nullptr && ((s_word >> (b0 + 1)) & 1u)) ? -fv.y : fv.y;
        s_row[col0 + (p << 1)] = v0;
        s_row[col0 + (p << 1) + 1] = v1;
      }
    }
    __syncthreads();

    float local_max = 0.0f;
    for (int64_t blk = 0; blk < K; blk += kRotIn) {
      local_max = fmaxf(local_max, hadamard_cta_256_max<kRotIn>(s_row + blk, tid));
    }

    const float row_amax = fmaxf(block_reduce_max_n<kWarps>(local_max, s_max, tid), 1e-8f);
    if (tid == 0) amax_out[m] = row_amax;

    const float s = __fdiv_rn(127.0f, row_amax);
    int32_t local_sum = 0;
    int8_t* dst_row = a_i8 + m * K;
    const int64_t K4 = K >> 2;
    int32_t* dst_i32 = reinterpret_cast<int32_t*>(dst_row);
    for (int64_t idx4 = tid; idx4 < K4; idx4 += kThreads) {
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
    const int32_t row_sum = block_reduce_sum_n<kWarps>(local_sum, s_sum, tid);
    if (tid == 0) sum_a_out[m] = row_sum;
    __syncthreads();
  }
}

// 2-pass fallback kernel for K > 16384: processes in 4096-element chunks using 16 KiB smem.
__global__ void had_quant_2pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t M,
    int64_t K,
    int rot_in,
    const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ a_i8,
    float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a_out) {
  __shared__ float s_blk[4096];
  __shared__ float s_max[kHqWarps];
  __shared__ int32_t s_sum[kHqWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int chunk_sz = (rot_in > 128) ? rot_in : 4096;

  for (int64_t m = blockIdx.x; m < M; m += gridDim.x) {
    const __nv_bfloat16* x_row = x + m * K;
    float local_max = 0.0f;

    // Pass 1: compute max|x_tilde|
    for (int64_t base = 0; base < K; base += chunk_sz) {
      const int valid_n = static_cast<int>((chunk_sz < (K - base)) ? chunk_sz : (K - base));
      if (rot_in <= 128) {
        for (int loc = warp * 128; loc < valid_n; loc += kHqWarps * 128) {
          float v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = loc + lane + 32 * i;
            if (c < valid_n) {
              v[i] = apply_sign_bit(__bfloat162float(x_row[base + c]), sign_in, base + c);
            } else {
              v[i] = 0.0f;
            }
          }
          if (rot_in > 1) hadamard_le128_warp(v, lane, rot_in);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = loc + lane + 32 * i;
            if (c < valid_n) local_max = fmaxf(local_max, fabsf(v[i]));
          }
        }
      } else {
        for (int c = tid; c < valid_n; c += kHqThreads) {
          s_blk[c] = apply_sign_bit(__bfloat162float(x_row[base + c]), sign_in, base + c);
        }
        __syncthreads();
        hadamard_cta_256(s_blk, rot_in, tid);
        for (int c = tid; c < valid_n; c += kHqThreads) {
          local_max = fmaxf(local_max, fabsf(s_blk[c]));
        }
      }
      __syncthreads();
    }

    const float row_amax = fmaxf(block_reduce_max_n<kHqWarps>(local_max, s_max, tid), 1e-8f);
    if (tid == 0) amax_out[m] = row_amax;

    const float s = __fdiv_rn(127.0f, row_amax);
    int32_t local_sum = 0;
    int8_t* dst_row = a_i8 + m * K;

    // Pass 2: quantize and sum
    for (int64_t base = 0; base < K; base += chunk_sz) {
      const int valid_n = static_cast<int>((chunk_sz < (K - base)) ? chunk_sz : (K - base));
      if (rot_in <= 128) {
        for (int loc = warp * 128; loc < valid_n; loc += kHqWarps * 128) {
          float v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = loc + lane + 32 * i;
            if (c < valid_n) {
              v[i] = apply_sign_bit(__bfloat162float(x_row[base + c]), sign_in, base + c);
            } else {
              v[i] = 0.0f;
            }
          }
          if (rot_in > 1) hadamard_le128_warp(v, lane, rot_in);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = loc + lane + 32 * i;
            if (c < valid_n) {
              int q = __float2int_rn(__fmul_rn(v[i], s));
              q = max(-127, min(127, q));
              dst_row[base + c] = static_cast<int8_t>(q);
              local_sum += q;
            }
          }
        }
      } else {
        for (int c = tid; c < valid_n; c += kHqThreads) {
          s_blk[c] = apply_sign_bit(__bfloat162float(x_row[base + c]), sign_in, base + c);
        }
        __syncthreads();
        hadamard_cta_256(s_blk, rot_in, tid);
        for (int c = tid; c < valid_n; c += kHqThreads) {
          int q = __float2int_rn(__fmul_rn(s_blk[c], s));
          q = max(-127, min(127, q));
          dst_row[base + c] = static_cast<int8_t>(q);
          local_sum += q;
        }
      }
      __syncthreads();
    }

    const int32_t row_sum = block_reduce_sum_n<kHqWarps>(local_sum, s_sum, tid);
    if (tid == 0) sum_a_out[m] = row_sum;
    __syncthreads();
  }
}

}  // namespace

void fitq_had_quant_cuda(
    torch::Tensor x, int64_t rot_in, c10::optional<torch::Tensor> sign_in,
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  check_cuda_tensor(x, x, at::kBFloat16, "x");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K > 0 && K % 16 == 0, "K must be a positive multiple of 16");
  TORCH_CHECK(is_power_of_two(rot_in) && rot_in >= 1 && rot_in <= 4096,
              "rot_in must be a power of 2 in 1..4096");
  TORCH_CHECK(K % rot_in == 0, "rot_in must divide K");

  check_cuda_tensor(a_i8, x, at::kChar, "a_i8");
  TORCH_CHECK(a_i8.sizes() == x.sizes(), "a_i8 shape must match x");
  check_cuda_tensor(amax, x, at::kFloat, "amax");
  TORCH_CHECK(amax.dim() == 1 && amax.size(0) == M, "amax must have shape [M]");
  check_cuda_tensor(sum_a, x, at::kInt, "sum_a");
  TORCH_CHECK(sum_a.dim() == 1 && sum_a.size(0) == M, "sum_a must have shape [M]");

  const uint32_t* sign_ptr = nullptr;
  if (sign_in.has_value() && sign_in->defined()) {
    check_u32_tensor(*sign_in, &x, true, "sign_in");
    TORCH_CHECK(sign_in->dim() == 1 && sign_in->size(0) >= (K + 31) / 32,
                "sign_in length too small for K");
    sign_ptr = u32_ptr(*sign_in);
  } else {
    TORCH_CHECK(rot_in == 1, "sign_in is required when rot_in > 1");
  }

  at::assert_no_internal_overlap(a_i8);
  at::assert_no_internal_overlap(amax);
  at::assert_no_internal_overlap(sum_a);
  at::assert_no_overlap(a_i8, x);
  at::assert_no_overlap(amax, x);
  at::assert_no_overlap(sum_a, x);

  if (M == 0) return;

  const c10::cuda::CUDAGuard device_guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const unsigned int grid = launch_blocks(M);

  if (K <= kHqMaxSmemElems) {
    const size_t smem_bytes = static_cast<size_t>(std::max<int64_t>(K, 256)) * sizeof(float);
    if (rot_in <= 128) {
      if (smem_bytes > 48 * 1024 - 512) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            had_quant_1pass_warp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
      }
      had_quant_1pass_warp_kernel<<<grid, 512, smem_bytes, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
          M, K, static_cast<int>(rot_in), sign_ptr,
          a_i8.data_ptr<int8_t>(), amax.data_ptr<float>(), sum_a.data_ptr<int32_t>());
    } else {
      auto launch_cta = [&](auto tag) {
        constexpr int kR = decltype(tag)::value;
        if (smem_bytes > 48 * 1024 - 512) {
          C10_CUDA_CHECK(cudaFuncSetAttribute(
              had_quant_1pass_cta_kernel<kR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(smem_bytes)));
        }
        had_quant_1pass_cta_kernel<kR><<<grid, kHqThreads, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            M, K, sign_ptr,
            a_i8.data_ptr<int8_t>(), amax.data_ptr<float>(), sum_a.data_ptr<int32_t>());
      };
      switch (rot_in) {
        case 256: launch_cta(std::integral_constant<int, 256>{}); break;
        case 512: launch_cta(std::integral_constant<int, 512>{}); break;
        case 1024: launch_cta(std::integral_constant<int, 1024>{}); break;
        case 2048: launch_cta(std::integral_constant<int, 2048>{}); break;
        default: launch_cta(std::integral_constant<int, 4096>{}); break;
      }
    }
  } else {
    had_quant_2pass_kernel<<<grid, kHqThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        M, K, static_cast<int>(rot_in), sign_ptr,
        a_i8.data_ptr<int8_t>(), amax.data_ptr<float>(), sum_a.data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq
