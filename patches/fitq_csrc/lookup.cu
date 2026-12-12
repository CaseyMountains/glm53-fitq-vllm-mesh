#include "codec.cuh"
#include "common.cuh"
#include "ops.h"

#include <ATen/Parallel.h>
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

__device__ __forceinline__ int64_t read_id(const void* ids, bool ids64, int64_t i) {
  if (ids == nullptr) return i;
  return ids64 ? static_cast<const int64_t*>(ids)[i]
               : static_cast<int64_t>(static_cast<const int32_t*>(ids)[i]);
}

template <typename OutT>
__global__ void lookup_int8row_kernel(
    const uint8_t* __restrict__ data,
    const __half* __restrict__ scales,
    const void* __restrict__ ids,
    bool ids64,
    int64_t N_ids,
    int64_t R,
    int64_t dim,
    int64_t owner_lo,
    int64_t owner_hi,
    OutT* __restrict__ out) {
  for (int64_t idx = blockIdx.x; idx < N_ids; idx += gridDim.x) {
    const int64_t gid = read_id(ids, ids64, idx);
    const bool valid =
        (ids == nullptr) ||
        (gid >= owner_lo && gid < owner_hi && (gid - owner_lo) < R);
    OutT* dst = out + idx * dim;

    if (!valid) {
      for (int64_t c = threadIdx.x; c < dim; c += blockDim.x) {
        store_bf16_or_f32(&dst[c], 0.0f);
      }
      continue;
    }

    const int64_t local_row = (ids == nullptr) ? idx : (gid - owner_lo);
    const float sc = __half2float(scales[local_row]);
    const uint8_t* src = data + local_row * dim;
    for (int64_t c = threadIdx.x; c < dim; c += blockDim.x) {
      const float val = __fmul_rn(sc, __fsub_rn(static_cast<float>(src[c]), 128.0f));
      store_bf16_or_f32(&dst[c], val);
    }
  }
}

template <typename OutT>
__global__ void lookup_packedrow_kernel(
    const uint32_t* __restrict__ data,
    const __half* __restrict__ scales,
    const void* __restrict__ ids,
    bool ids64,
    int64_t N_ids,
    int64_t R,
    int64_t dim,
    int64_t row_words,
    CodeSpec spec,
    float unit,
    int64_t owner_lo,
    int64_t owner_hi,
    OutT* __restrict__ out) {
  const float centre = static_cast<float>(spec.c256) * (1.0f / 256.0f);
  const int nfull = static_cast<int>(dim / 256);
  const int r_tail = static_cast<int>(dim % 256);
  const int tail_steps = r_tail / 4;

  for (int64_t idx = blockIdx.x; idx < N_ids; idx += gridDim.x) {
    const int64_t gid = read_id(ids, ids64, idx);
    const bool valid =
        (ids == nullptr) ||
        (gid >= owner_lo && gid < owner_hi && (gid - owner_lo) < R);
    OutT* dst = out + idx * dim;

    if (!valid) {
      for (int64_t c = threadIdx.x; c < dim; c += blockDim.x) {
        store_bf16_or_f32(&dst[c], 0.0f);
      }
      continue;
    }

    const int64_t local_row = (ids == nullptr) ? idx : (gid - owner_lo);
    const float sc = __half2float(scales[local_row]);
    const uint32_t* w_row = data + local_row * row_words;

    for (int p = 0; p < nfull; ++p) {
      const uint32_t* w = w_row + p * spec.W;
      OutT* piece_dst = dst + p * 256;
      for (int t = threadIdx.x; t < 64; t += blockDim.x) {
        const uint32_t r_t = decode_ring_step(w, t, 64, spec);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t q = (r_t >> (8 * v)) & 0xFFu;
          const float val = __fmul_rn(
              __fmul_rn(__fsub_rn(static_cast<float>(q), centre), unit), sc);
          store_bf16_or_f32(&piece_dst[4 * t + v], val);
        }
      }
    }

    if (r_tail > 0) {
      const uint32_t* w = w_row + nfull * spec.W;
      OutT* piece_dst = dst + nfull * 256;
      for (int t = threadIdx.x; t < tail_steps; t += blockDim.x) {
        const uint32_t r_t = decode_ring_step(w, t, tail_steps, spec);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t q = (r_t >> (8 * v)) & 0xFFu;
          const float val = __fmul_rn(
              __fmul_rn(__fsub_rn(static_cast<float>(q), centre), unit), sc);
          store_bf16_or_f32(&piece_dst[4 * t + v], val);
        }
      }
    }
  }
}

void validate_lookup_args(
    const torch::Tensor& data, const torch::Tensor& scales,
    const c10::optional<torch::Tensor>& ids, int64_t code_id, int64_t dim,
    int64_t owner_lo, int64_t owner_hi, const torch::Tensor& out,
    bool expect_cuda, int64_t& R, int64_t& N_ids, int64_t& row_words_out,
    int64_t& eff_owner_hi) {
  TORCH_CHECK(code_id == kInt8Row || is_trellis_code(code_id),
              "fitq_lookup_rows requires code_id in 0..6 (packedrow) or 8 (int8row)");
  TORCH_CHECK(dim > 0, "dim must be positive");
  if (expect_cuda) {
    TORCH_CHECK(data.is_cuda(), "data must be CUDA");
    check_cuda_tensor(scales, data, at::kHalf, "scales");
    check_linear_out(out, data);
  } else {
    TORCH_CHECK(!data.is_cuda(), "data must be CPU");
    TORCH_CHECK(!scales.is_cuda() && scales.scalar_type() == at::kHalf && scales.is_contiguous(),
                "scales must be contiguous CPU float16");
    TORCH_CHECK(!out.is_cuda() && out.is_contiguous() &&
                    (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
                "out must be contiguous CPU BF16 or FP32");
  }
  TORCH_CHECK(scales.dim() == 1, "scales must be 1D [R]");
  R = scales.size(0);

  if (code_id == kInt8Row) {
    TORCH_CHECK(data.scalar_type() == at::kByte && data.is_contiguous() &&
                    data.dim() == 2 && data.size(0) == R && data.size(1) == dim,
                "int8row data must be [R, dim] uint8");
    row_words_out = 0;
  } else {
    TORCH_CHECK(dim % 32 == 0, "packedrow dim must be a multiple of 32");
    check_u32_tensor(data, expect_cuda ? &data : nullptr, expect_cuda, "data");
    row_words_out = packed_row_words(dim, static_cast<int>(code_id));
    TORCH_CHECK(data.dim() == 2 && data.size(0) == R && data.size(1) == row_words_out,
                "packedrow data shape mismatch: expected [", R, ", ", row_words_out, "]");
  }

  if (ids.has_value() && ids->defined()) {
    if (expect_cuda) {
      check_integer_cuda(*ids, data, "ids");
    } else {
      TORCH_CHECK(!ids->is_cuda() && ids->is_contiguous() &&
                      (ids->scalar_type() == at::kInt || ids->scalar_type() == at::kLong),
                  "ids must be contiguous CPU int32/int64");
    }
    TORCH_CHECK(ids->dim() == 1, "ids must be 1D");
    N_ids = ids->size(0);
  } else {
    N_ids = R;
  }

  TORCH_CHECK(out.dim() == 2 && out.size(0) == N_ids && out.size(1) == dim,
              "out must have shape [N_ids, dim]");
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, data);
  at::assert_no_overlap(out, scales);
  if (ids.has_value() && ids->defined()) {
    at::assert_no_overlap(out, *ids);
  }

  eff_owner_hi = (owner_hi < 0) ? (owner_lo + R) : owner_hi;
}

}  // namespace

void fitq_lookup_rows_cuda(
    torch::Tensor data, torch::Tensor scales, c10::optional<torch::Tensor> ids,
    int64_t code_id, int64_t dim, double unit, int64_t owner_lo, int64_t owner_hi,
    torch::Tensor out) {
  int64_t R = 0, N_ids = 0, row_words = 0, eff_hi = 0;
  validate_lookup_args(data, scales, ids, code_id, dim, owner_lo, owner_hi, out,
                       true, R, N_ids, row_words, eff_hi);
  if (N_ids == 0) return;

  const c10::cuda::CUDAGuard device_guard(data.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const void* ids_ptr =
      (ids.has_value() && ids->defined()) ? ids->data_ptr() : nullptr;
  const bool ids64 =
      (ids.has_value() && ids->defined()) && (ids->scalar_type() == at::kLong);
  const __half* sc_ptr =
      reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
  const unsigned int grid = launch_blocks(N_ids);

  auto launch = [&](auto* out_ptr) {
    using OutT = std::remove_pointer_t<decltype(out_ptr)>;
    if (code_id == kInt8Row) {
      const unsigned int threads =
          static_cast<unsigned int>(std::min<int64_t>(256, std::max<int64_t>(dim, 32)));
      lookup_int8row_kernel<OutT><<<grid, threads, 0, stream>>>(
          data.data_ptr<uint8_t>(), sc_ptr, ids_ptr, ids64, N_ids, R, dim,
          owner_lo, eff_hi, out_ptr);
    } else {
      const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
      const unsigned int threads = 64;
      lookup_packedrow_kernel<OutT><<<grid, threads, 0, stream>>>(
          u32_ptr(data), sc_ptr, ids_ptr, ids64, N_ids, R, dim, row_words,
          spec, static_cast<float>(unit), owner_lo, eff_hi, out_ptr);
    }
  };

  if (out.scalar_type() == at::kFloat) {
    launch(out.data_ptr<float>());
  } else {
    launch(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq_lookup_rows_cpu(
    torch::Tensor data, torch::Tensor scales, c10::optional<torch::Tensor> ids,
    int64_t code_id, int64_t dim, double unit, int64_t owner_lo, int64_t owner_hi,
    torch::Tensor out) {
  int64_t R = 0, N_ids = 0, row_words = 0, eff_hi = 0;
  validate_lookup_args(data, scales, ids, code_id, dim, owner_lo, owner_hi, out,
                       false, R, N_ids, row_words, eff_hi);
  if (N_ids == 0) return;

  const void* ids_ptr =
      (ids.has_value() && ids->defined()) ? ids->data_ptr() : nullptr;
  const bool ids64 =
      (ids.has_value() && ids->defined()) && (ids->scalar_type() == at::kLong);
  const at::Half* sc_ptr = scales.data_ptr<at::Half>();
  const bool is_f32 = out.scalar_type() == at::kFloat;
  float* out_f32 = is_f32 ? out.data_ptr<float>() : nullptr;
  at::BFloat16* out_bf16 = is_f32 ? nullptr : out.data_ptr<at::BFloat16>();
  const float unit_f = static_cast<float>(unit);

  auto store_val = [&](int64_t offset, float v) {
    if (is_f32) {
      out_f32[offset] = v;
    } else {
      out_bf16[offset] = at::BFloat16(v);
    }
  };

  const CodeSpec spec = get_code_spec(static_cast<int>(code_id));
  const float centre = static_cast<float>(spec.c256) / 256.0f;
  const int64_t nfull = dim / 256;
  const int64_t r_tail = dim % 256;
  const int tail_steps = static_cast<int>(r_tail / 4);

  at::parallel_for(0, N_ids, 1, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      int64_t gid = idx;
      if (ids_ptr != nullptr) {
        gid = ids64 ? static_cast<const int64_t*>(ids_ptr)[idx]
                    : static_cast<int64_t>(static_cast<const int32_t*>(ids_ptr)[idx]);
      }
      const bool valid =
          (ids_ptr == nullptr) ||
          (gid >= owner_lo && gid < eff_hi && (gid - owner_lo) < R);
      const int64_t out_base = idx * dim;
      if (!valid) {
        for (int64_t c = 0; c < dim; ++c) store_val(out_base + c, 0.0f);
        continue;
      }

      const int64_t local_row = (ids_ptr == nullptr) ? idx : (gid - owner_lo);
      const float sc = static_cast<float>(sc_ptr[local_row]);
      if (code_id == kInt8Row) {
        const uint8_t* src = data.data_ptr<uint8_t>() + local_row * dim;
        for (int64_t c = 0; c < dim; ++c) {
          store_val(out_base + c, sc * (static_cast<float>(src[c]) - 128.0f));
        }
      } else {
        const uint32_t* w_row = u32_ptr(data) + local_row * row_words;
        for (int64_t p = 0; p < nfull; ++p) {
          const uint32_t* w = w_row + p * spec.W;
          for (int t = 0; t < 64; ++t) {
            const uint32_t r_t = decode_ring_step(w, t, 64, spec);
            for (int v = 0; v < 4; ++v) {
              const float qf = static_cast<float>((r_t >> (8 * v)) & 0xFFu);
              store_val(out_base + p * 256 + 4 * t + v, ((qf - centre) * unit_f) * sc);
            }
          }
        }
        if (r_tail > 0) {
          const uint32_t* w = w_row + nfull * spec.W;
          for (int t = 0; t < tail_steps; ++t) {
            const uint32_t r_t = decode_ring_step(w, t, tail_steps, spec);
            for (int v = 0; v < 4; ++v) {
              const float qf = static_cast<float>((r_t >> (8 * v)) & 0xFFu);
              store_val(out_base + nfull * 256 + 4 * t + v, ((qf - centre) * unit_f) * sc);
            }
          }
        }
      }
    }
  });
}

}  // namespace fitq
