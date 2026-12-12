#include "codec.cuh"
#include "common.cuh"
#include "hadamard.cuh"
#include "ops.h"

#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace fitq {
namespace {

__global__ void dequant_tile_kernel(
    const uint32_t* __restrict__ streams,
    int64_t num_rings,
    int ring_words,
    int n_steps,
    CodeSpec spec,
    uint8_t* __restrict__ out) {
  const int64_t ring = blockIdx.x;
  if (ring >= num_rings) return;
  const uint32_t* w = streams + ring * ring_words;
  uint8_t* dst = out + ring * (n_steps * 4);
  for (int t = threadIdx.x; t < n_steps; t += blockDim.x) {
    const uint32_t r_t = decode_ring_step(w, t, n_steps, spec);
    dst[4 * t + 0] = static_cast<uint8_t>(r_t & 0xFFu);
    dst[4 * t + 1] = static_cast<uint8_t>((r_t >> 8) & 0xFFu);
    dst[4 * t + 2] = static_cast<uint8_t>((r_t >> 16) & 0xFFu);
    dst[4 * t + 3] = static_cast<uint8_t>((r_t >> 24) & 0xFFu);
  }
}

__global__ void dequant_packed_matrix_f32_kernel(
    const uint32_t* __restrict__ weights,
    const __half* __restrict__ s_row,
    int64_t N,
    int64_t K,
    CodeSpec spec,
    float unit,
    float* __restrict__ out) {
  const int64_t tiles_k = K / 16;
  const int64_t total_tiles = (N / 16) * tiles_k;
  const float centre = static_cast<float>(spec.c256) * (1.0f / 256.0f);

  for (int64_t tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
    const int64_t ti = tile_idx / tiles_k;
    const int64_t tj = tile_idx % tiles_k;
    const uint32_t* w = weights + tile_idx * spec.W;

    for (int t = threadIdx.x; t < 64; t += blockDim.x) {
      const uint32_t r_t = decode_ring_step(w, t, 64, spec);
      const int lr = t >> 2;
      const int lc = (t & 3) * 4;
      const int64_t gr = ti * 16 + lr;
      const int64_t gc = tj * 16 + lc;
      const float sr = __half2float(s_row[gr]);

#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const uint32_t q = (r_t >> (8 * v)) & 0xFFu;
        const float wv = __fmul_rn(__fmul_rn(__fsub_rn(static_cast<float>(q), centre), unit), sr);
        out[gr * K + gc + v] = wv;
      }
    }
  }
}

__global__ void dequant_plain8_matrix_f32_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ s_row,
    int64_t N,
    int64_t K,
    float* __restrict__ out) {
  const int64_t total = N * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = idx / K;
    const float sr = __half2float(s_row[r]);
    out[idx] = __fmul_rn(__fsub_rn(static_cast<float>(weights[idx]), 128.0f), sr);
  }
}

// FP64 in-place Sylvester FWHT along rows (b_in) + sign_in
__global__ void unrotate_in_f64_kernel(
    double* __restrict__ mat,
    int64_t N,
    int64_t K,
    int b_in,
    const uint32_t* __restrict__ sign_in) {
  extern __shared__ double s_buf[];
  const int tid = threadIdx.x;
  const double inv_s = 1.0 / sqrt(static_cast<double>(b_in));
  const int64_t blocks_per_row = K / b_in;
  const int64_t total_blocks = N * blocks_per_row;

  for (int64_t gb = blockIdx.x; gb < total_blocks; gb += gridDim.x) {
    const int64_t r = gb / blocks_per_row;
    const int64_t blk = gb % blocks_per_row;
    const int64_t col_base = blk * b_in;
    double* row_ptr = mat + r * K + col_base;

    for (int i = tid; i < b_in; i += blockDim.x) {
      s_buf[i] = row_ptr[i];
    }
    __syncthreads();

    for (int h = 1; h < b_in; h <<= 1) {
      for (int p = tid; p < b_in / 2; p += blockDim.x) {
        const int low_mask = h - 1;
        const int idx0 = ((p & ~low_mask) << 1) | (p & low_mask);
        const int idx1 = idx0 | h;
        const double a = s_buf[idx0];
        const double c = s_buf[idx1];
        s_buf[idx0] = a + c;
        s_buf[idx1] = a - c;
      }
      __syncthreads();
    }

    for (int i = tid; i < b_in; i += blockDim.x) {
      double v = s_buf[i] * inv_s;
      if (sign_in != nullptr) {
        const int64_t gc = col_base + i;
        if ((sign_in[gc >> 5] >> (gc & 31)) & 1u) v = -v;
      }
      row_ptr[i] = v;
    }
    __syncthreads();
  }
}

// FP64 in-place Sylvester FWHT along cols (b_out <= 128) + out_signs
__global__ void unrotate_out_f64_kernel(
    double* __restrict__ mat,
    int64_t N,
    int64_t K,
    int b_out,
    const uint32_t* __restrict__ out_signs) {
  const double inv_s = 1.0 / sqrt(static_cast<double>(b_out));
  const int64_t blocks_n = N / b_out;
  const int64_t total = blocks_n * K;

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t bn = idx / K;
    const int64_t c = idx % K;
    const int64_t row_base = bn * b_out;

    double buf[128];
    for (int i = 0; i < b_out; ++i) {
      buf[i] = mat[(row_base + i) * K + c];
    }
    for (int h = 1; h < b_out; h <<= 1) {
      for (int p = 0; p < b_out / 2; ++p) {
        const int low_mask = h - 1;
        const int idx0 = ((p & ~low_mask) << 1) | (p & low_mask);
        const int idx1 = idx0 | h;
        const double a = buf[idx0];
        const double d = buf[idx1];
        buf[idx0] = a + d;
        buf[idx1] = a - d;
      }
    }
    for (int i = 0; i < b_out; ++i) {
      double v = buf[i] * inv_s;
      if (out_signs != nullptr) {
        const int64_t gr = row_base + i;
        if ((out_signs[gr >> 5] >> (gr & 31)) & 1u) v = -v;
      }
      mat[(row_base + i) * K + c] = v;
    }
  }
}

__global__ void f64_to_out_kernel(
    const double* __restrict__ src,
    int64_t total,
    bool to_bf16,
    void* __restrict__ dst) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float f = static_cast<float>(src[idx]);
    if (to_bf16) {
      reinterpret_cast<__nv_bfloat16*>(dst)[idx] = __float2bfloat16_rn(f);
    } else {
      reinterpret_cast<float*>(dst)[idx] = f;
    }
  }
}

void fwht_f64_cpu(double* data, int64_t stride, int b) {
  const double inv_s = 1.0 / std::sqrt(static_cast<double>(b));
  for (int h = 1; h < b; h <<= 1) {
    for (int i = 0; i < b; i += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const double a = data[(i + j) * stride];
        const double c = data[(i + j + h) * stride];
        data[(i + j) * stride] = a + c;
        data[(i + j + h) * stride] = a - c;
      }
    }
  }
  for (int i = 0; i < b; ++i) {
    data[i * stride] *= inv_s;
  }
}

}  // namespace

torch::Tensor fitq_dequant_tile_cuda(torch::Tensor streams, int64_t code_id, int64_t nvals) {
  TORCH_CHECK(is_trellis_code(code_id), "fitq_dequant_tile requires trellis code_id 0..6");
  TORCH_CHECK(nvals > 0 && nvals % 32 == 0, "nvals must be a positive multiple of 32");
  check_u32_tensor(streams, nullptr, true, "streams");
  const bool was_1d = streams.dim() == 1;
  TORCH_CHECK(was_1d || streams.dim() == 2, "streams must be 1D or 2D");

  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  const int n_steps = static_cast<int>(nvals / 4);
  const int expected_words = (n_steps * spec.kS + 31) / 32;
  const int64_t num_rings = was_1d ? 1 : streams.size(0);
  const int64_t got_words = was_1d ? streams.size(0) : streams.size(1);
  TORCH_CHECK(got_words == expected_words, "streams width mismatch: expected ",
              expected_words, ", got ", got_words);

  const c10::cuda::CUDAGuard device_guard(streams.device());
  auto opts = torch::TensorOptions().dtype(at::kByte).device(streams.device());
  torch::Tensor out = was_1d ? torch::empty({nvals}, opts)
                             : torch::empty({num_rings, nvals}, opts);
  if (num_rings == 0) return out;

  const unsigned int threads = static_cast<unsigned int>(std::min<int>(256, n_steps));
  dequant_tile_kernel<<<static_cast<unsigned int>(num_rings), threads, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
      u32_ptr(streams), num_rings, expected_words, n_steps, spec,
      out.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor fitq_dequant_tile_cpu(torch::Tensor streams, int64_t code_id, int64_t nvals) {
  TORCH_CHECK(is_trellis_code(code_id), "fitq_dequant_tile requires trellis code_id 0..6");
  TORCH_CHECK(nvals > 0 && nvals % 32 == 0, "nvals must be a positive multiple of 32");
  check_u32_tensor(streams, nullptr, false, "streams");
  const bool was_1d = streams.dim() == 1;
  TORCH_CHECK(was_1d || streams.dim() == 2, "streams must be 1D or 2D");

  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  const int n_steps = static_cast<int>(nvals / 4);
  const int expected_words = (n_steps * spec.kS + 31) / 32;
  const int64_t num_rings = was_1d ? 1 : streams.size(0);
  const int64_t got_words = was_1d ? streams.size(0) : streams.size(1);
  TORCH_CHECK(got_words == expected_words, "streams width mismatch");

  auto opts = torch::TensorOptions().dtype(at::kByte).device(at::kCPU);
  torch::Tensor out = was_1d ? torch::empty({nvals}, opts)
                             : torch::empty({num_rings, nvals}, opts);
  const uint32_t* w_base = u32_ptr(streams);
  uint8_t* out_ptr = out.data_ptr<uint8_t>();

  at::parallel_for(0, num_rings, 1, [&](int64_t begin, int64_t end) {
    for (int64_t ring = begin; ring < end; ++ring) {
      const uint32_t* w = w_base + ring * expected_words;
      uint8_t* dst = out_ptr + ring * nvals;
      for (int t = 0; t < n_steps; ++t) {
        const uint32_t r_t = decode_ring_step(w, t, n_steps, spec);
        dst[4 * t + 0] = static_cast<uint8_t>(r_t & 0xFFu);
        dst[4 * t + 1] = static_cast<uint8_t>((r_t >> 8) & 0xFFu);
        dst[4 * t + 2] = static_cast<uint8_t>((r_t >> 16) & 0xFFu);
        dst[4 * t + 3] = static_cast<uint8_t>((r_t >> 24) & 0xFFu);
      }
    }
  });
  return out;
}

torch::Tensor fitq_dequant_matrix_cuda(
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_in, int64_t rot_out, c10::optional<torch::Tensor> sign_in,
    c10::optional<torch::Tensor> out_signs, bool original_basis,
    at::ScalarType out_dtype) {
  TORCH_CHECK(is_matrix_code(code_id), "Invalid matrix code_id: ", code_id);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kBFloat16,
              "out_dtype must be float32 or bfloat16");
  TORCH_CHECK(s_row.is_cuda() && s_row.device() == weights.device(),
              "s_row must be on weights CUDA device");
  check_cuda_tensor(s_row, weights, at::kHalf, "s_row");
  TORCH_CHECK(s_row.dim() == 1, "s_row must be 1D");
  const int64_t N = s_row.size(0);
  int64_t K = 0;
  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  if (code_id == kPlain8) {
    check_cuda_tensor(weights, weights, at::kByte, "weights");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == N, "plain8 weights must be [N, K]");
    K = weights.size(1);
  } else {
    check_u32_tensor(weights, nullptr, true, "weights");
    TORCH_CHECK(weights.dim() == 3 && weights.size(0) * 16 == N && weights.size(2) == spec.W,
                "packed weights must be [N/16, K/16, W]");
    K = weights.size(1) * 16;
  }
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 16 == 0,
              "N and K must be positive multiples of 16");
  TORCH_CHECK(is_power_of_two(rot_in) && rot_in <= 4096 && K % rot_in == 0,
              "Invalid rot_in");
  TORCH_CHECK(is_power_of_two(rot_out) && rot_out <= 128 && N % rot_out == 0,
              "Invalid rot_out");

  const uint32_t* sign_in_ptr = nullptr;
  const uint32_t* out_signs_ptr = nullptr;
  if (original_basis) {
    if (sign_in.has_value() && sign_in->defined()) {
      check_u32_tensor(*sign_in, &weights, true, "sign_in");
      TORCH_CHECK(sign_in->dim() == 1 && sign_in->size(0) >= (K + 31) / 32,
                  "sign_in too small");
      sign_in_ptr = u32_ptr(*sign_in);
    } else {
      TORCH_CHECK(rot_in == 1, "sign_in required when original_basis=True and rot_in > 1");
    }
    if (out_signs.has_value() && out_signs->defined()) {
      check_u32_tensor(*out_signs, &weights, true, "out_signs");
      TORCH_CHECK(out_signs->dim() == 1 && out_signs->size(0) >= (N + 31) / 32,
                  "out_signs too small");
      out_signs_ptr = u32_ptr(*out_signs);
    } else {
      TORCH_CHECK(rot_out == 1, "out_signs required when original_basis=True and rot_out > 1");
    }
  }

  const c10::cuda::CUDAGuard device_guard(weights.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  torch::Tensor f32_rot = torch::empty(
      {N, K}, torch::TensorOptions().dtype(at::kFloat).device(weights.device()));
  if (code_id == kPlain8) {
    const int64_t total = N * K;
    dequant_plain8_matrix_f32_kernel<<<launch_blocks((total + 255) / 256), 256, 0, stream>>>(
        weights.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>()), N, K,
        f32_rot.data_ptr<float>());
  } else {
    const int64_t total_tiles = (N / 16) * (K / 16);
    dequant_packed_matrix_f32_kernel<<<launch_blocks(total_tiles), 64, 0, stream>>>(
        u32_ptr(weights),
        reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>()), N, K, spec,
        static_cast<float>(unit), f32_rot.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (!original_basis) {
    return out_dtype == at::kFloat ? f32_rot : f32_rot.to(at::kBFloat16);
  }

  torch::Tensor f64 = f32_rot.to(at::kDouble);
  if (rot_in > 1 || sign_in_ptr != nullptr) {
    const int64_t total_blocks = N * (K / rot_in);
    const unsigned int threads = static_cast<unsigned int>(std::min<int64_t>(256, std::max<int64_t>(rot_in / 2, 1)));
    const size_t smem_bytes = static_cast<size_t>(rot_in) * sizeof(double);
    unrotate_in_f64_kernel<<<launch_blocks(total_blocks), threads, smem_bytes, stream>>>(
        f64.data_ptr<double>(), N, K, static_cast<int>(rot_in), sign_in_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (rot_out > 1 || out_signs_ptr != nullptr) {
    const int64_t total_cols = (N / rot_out) * K;
    unrotate_out_f64_kernel<<<launch_blocks((total_cols + 255) / 256), 256, 0, stream>>>(
        f64.data_ptr<double>(), N, K, static_cast<int>(rot_out), out_signs_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  torch::Tensor out = torch::empty(
      {N, K}, torch::TensorOptions().dtype(out_dtype).device(weights.device()));
  const int64_t total = N * K;
  f64_to_out_kernel<<<launch_blocks((total + 255) / 256), 256, 0, stream>>>(
      f64.data_ptr<double>(), total, out_dtype == at::kBFloat16, out.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor fitq_dequant_matrix_cpu(
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_in, int64_t rot_out, c10::optional<torch::Tensor> sign_in,
    c10::optional<torch::Tensor> out_signs, bool original_basis,
    at::ScalarType out_dtype) {
  TORCH_CHECK(is_matrix_code(code_id), "Invalid matrix code_id: ", code_id);
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kBFloat16,
              "out_dtype must be float32 or bfloat16");
  TORCH_CHECK(!s_row.is_cuda() && s_row.scalar_type() == at::kHalf && s_row.is_contiguous() && s_row.dim() == 1,
              "s_row must be contiguous CPU float16 1D");
  const int64_t N = s_row.size(0);
  int64_t K = 0;
  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  if (code_id == kPlain8) {
    TORCH_CHECK(!weights.is_cuda() && weights.scalar_type() == at::kByte && weights.is_contiguous() &&
                weights.dim() == 2 && weights.size(0) == N,
                "plain8 weights must be CPU uint8 [N, K]");
    K = weights.size(1);
  } else {
    check_u32_tensor(weights, nullptr, false, "weights");
    TORCH_CHECK(weights.dim() == 3 && weights.size(0) * 16 == N && weights.size(2) == spec.W,
                "packed weights must be [N/16, K/16, W]");
    K = weights.size(1) * 16;
  }
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 16 == 0,
              "N and K must be positive multiples of 16");
  TORCH_CHECK(is_power_of_two(rot_in) && rot_in <= 4096 && K % rot_in == 0, "Invalid rot_in");
  TORCH_CHECK(is_power_of_two(rot_out) && rot_out <= 128 && N % rot_out == 0, "Invalid rot_out");

  const uint32_t* sign_in_ptr = nullptr;
  const uint32_t* out_signs_ptr = nullptr;
  if (original_basis) {
    if (sign_in.has_value() && sign_in->defined()) {
      check_u32_tensor(*sign_in, nullptr, false, "sign_in");
      TORCH_CHECK(sign_in->dim() == 1 && sign_in->size(0) >= (K + 31) / 32,
                  "sign_in too small");
      sign_in_ptr = u32_ptr(*sign_in);
    } else {
      TORCH_CHECK(rot_in == 1, "sign_in required when original_basis=True and rot_in > 1");
    }
    if (out_signs.has_value() && out_signs->defined()) {
      check_u32_tensor(*out_signs, nullptr, false, "out_signs");
      TORCH_CHECK(out_signs->dim() == 1 && out_signs->size(0) >= (N + 31) / 32,
                  "out_signs too small");
      out_signs_ptr = u32_ptr(*out_signs);
    } else {
      TORCH_CHECK(rot_out == 1, "out_signs required when original_basis=True and rot_out > 1");
    }
  }

  torch::Tensor f32_rot = torch::empty({N, K}, torch::TensorOptions().dtype(at::kFloat));
  float* out_f32 = f32_rot.data_ptr<float>();
  const at::Half* sr_ptr = s_row.data_ptr<at::Half>();
  const float unit_f = static_cast<float>(unit);

  if (code_id == kPlain8) {
    const uint8_t* w_ptr = weights.data_ptr<uint8_t>();
    at::parallel_for(0, N, 1, [&](int64_t b, int64_t e) {
      for (int64_t r = b; r < e; ++r) {
        const float sr = static_cast<float>(sr_ptr[r]);
        for (int64_t c = 0; c < K; ++c) {
          out_f32[r * K + c] = (static_cast<float>(w_ptr[r * K + c]) - 128.0f) * sr;
        }
      }
    });
  } else {
    const uint32_t* w_base = u32_ptr(weights);
    const int64_t tiles_k = K / 16;
    const float centre = static_cast<float>(spec.c256) / 256.0f;
    at::parallel_for(0, N / 16, 1, [&](int64_t tb, int64_t te) {
      for (int64_t ti = tb; ti < te; ++ti) {
        for (int64_t tj = 0; tj < tiles_k; ++tj) {
          const uint32_t* w = w_base + (ti * tiles_k + tj) * spec.W;
          for (int t = 0; t < 64; ++t) {
            const uint32_t r_t = decode_ring_step(w, t, 64, spec);
            const int64_t gr = ti * 16 + (t >> 2);
            const int64_t gc = tj * 16 + (t & 3) * 4;
            const float sr = static_cast<float>(sr_ptr[gr]);
            for (int v = 0; v < 4; ++v) {
              const float qf = static_cast<float>((r_t >> (8 * v)) & 0xFFu);
              out_f32[gr * K + gc + v] = ((qf - centre) * unit_f) * sr;
            }
          }
        }
      }
    });
  }

  if (!original_basis) {
    return out_dtype == at::kFloat ? f32_rot : f32_rot.to(at::kBFloat16);
  }

  torch::Tensor f64 = f32_rot.to(at::kDouble);
  double* d_ptr = f64.data_ptr<double>();
  if (rot_in > 1 || sign_in_ptr != nullptr) {
    at::parallel_for(0, N, 1, [&](int64_t b, int64_t e) {
      for (int64_t r = b; r < e; ++r) {
        if (rot_in > 1) {
          for (int64_t c = 0; c < K; c += rot_in) {
            fwht_f64_cpu(d_ptr + r * K + c, 1, static_cast<int>(rot_in));
          }
        }
        if (sign_in_ptr != nullptr) {
          for (int64_t c = 0; c < K; ++c) {
            if ((sign_in_ptr[c >> 5] >> (c & 31)) & 1u) d_ptr[r * K + c] = -d_ptr[r * K + c];
          }
        }
      }
    });
  }
  if (rot_out > 1 || out_signs_ptr != nullptr) {
    at::parallel_for(0, K, 1, [&](int64_t b, int64_t e) {
      for (int64_t c = b; c < e; ++c) {
        if (rot_out > 1) {
          for (int64_t r = 0; r < N; r += rot_out) {
            fwht_f64_cpu(d_ptr + r * K + c, K, static_cast<int>(rot_out));
          }
        }
        if (out_signs_ptr != nullptr) {
          for (int64_t r = 0; r < N; ++r) {
            if ((out_signs_ptr[r >> 5] >> (r & 31)) & 1u) d_ptr[r * K + c] = -d_ptr[r * K + c];
          }
        }
      }
    });
  }
  torch::Tensor out_f32_orig = f64.to(at::kFloat);
  return out_dtype == at::kFloat ? out_f32_orig : out_f32_orig.to(at::kBFloat16);
}

}  // namespace fitq
