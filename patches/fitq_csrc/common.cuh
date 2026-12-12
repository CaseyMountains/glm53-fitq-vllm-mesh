#pragma once

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/types.h>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

namespace fitq {

enum CodeId : int {
  kT2 = 0,
  kT2p5 = 1,
  kT3 = 2,
  kT3p5 = 3,
  kT4 = 4,
  kT5 = 5,
  kT6 = 6,
  kPlain8 = 7,
  kInt8Row = 8,
};

struct CodeSpec {
  int code_id;
  int kS;
  int W;
  int c256;
  bool is_split;
  int kS_c;
  int L;
  int W_c;
  int f_bits;
  int W_f;
  uint32_t sc;
  uint32_t delta;
};

#ifdef __CUDACC__
#define FITQ_HD __host__ __device__ __forceinline__
#else
#define FITQ_HD inline
#endif

FITQ_HD CodeSpec get_code_spec(int code_id) {
  switch (code_id) {
    case kT2:
      return {kT2, 8, 16, 32347, false, 8, 32, 16, 0, 0, 0u, 0u};
    case kT2p5:
      return {kT2p5, 10, 20, 32347, false, 10, 32, 20, 0, 0, 0u, 0u};
    case kT3:
      return {kT3, 12, 24, 32347, false, 12, 32, 24, 0, 0, 0u, 0u};
    case kT3p5:
      return {kT3p5, 14, 28, 5376, true, 6, 24, 12, 2, 16, 1u, 4u};
    case kT4:
      return {kT4, 16, 32, 7296, true, 8, 32, 16, 2, 16, 1u, 4u};
    case kT5:
      return {kT5, 20, 40, 29312, true, 8, 32, 16, 3, 24, 4u, 7u};
    case kT6:
      return {kT6, 24, 48, 28800, true, 8, 32, 16, 4, 32, 4u, 3u};
    case kPlain8:
      return {kPlain8, 0, 0, 32768, false, 0, 0, 0, 0, 0, 0u, 0u};
    case kInt8Row:
      return {kInt8Row, 0, 0, 32768, false, 0, 0, 0, 0, 0, 0u, 0u};
    default:
      return {-1, 0, 0, 0, false, 0, 0, 0, 0, 0, 0u, 0u};
  }
}

inline int64_t code_id_from_name(const std::string& name) {
  if (name == "t2") return kT2;
  if (name == "t2p5") return kT2p5;
  if (name == "t3") return kT3;
  if (name == "t3p5") return kT3p5;
  if (name == "t4") return kT4;
  if (name == "t5") return kT5;
  if (name == "t6") return kT6;
  if (name == "plain8") return kPlain8;
  if (name == "int8row") return kInt8Row;
  TORCH_CHECK(false, "Unknown FITQ code name: ", name);
}

inline bool is_trellis_code(int64_t code_id) {
  return code_id >= kT2 && code_id <= kT6;
}

inline bool is_matrix_code(int64_t code_id) {
  return (code_id >= kT2 && code_id <= kT6) || code_id == kPlain8;
}

inline bool is_power_of_two(int64_t x) {
  return x > 0 && (x & (x - 1)) == 0;
}

inline int64_t packed_row_words(int64_t dim, int code_id) {
  TORCH_CHECK(is_trellis_code(code_id), "Invalid packedrow code_id: ", code_id);
  TORCH_CHECK(dim > 0 && dim % 32 == 0, "packedrow dim must be a positive multiple of 32");
  const CodeSpec spec = get_code_spec(code_id);
  const int64_t nfull = dim / 256;
  const int64_t r = dim % 256;
  const int64_t tail_words = r > 0 ? (((r / 4) * spec.kS + 31) / 32) : 0;
  return nfull * spec.W + tail_words;
}

inline int64_t checked_add(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b,
              "FITQ workspace size overflow");
  return a + b;
}

inline int64_t checked_mul(int64_t a, int64_t b) {
  TORCH_CHECK(a >= 0 && b >= 0 &&
                  (b == 0 || a <= std::numeric_limits<int64_t>::max() / b),
              "FITQ workspace size overflow");
  return a * b;
}

inline void check_cuda_tensor(const torch::Tensor& t, const torch::Tensor& ref,
                              at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), name,
              " must be on the same CUDA device");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline void check_u32_tensor(const torch::Tensor& t, const torch::Tensor* ref,
                             bool require_cuda, const char* name) {
  if (require_cuda) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    if (ref != nullptr) {
      TORCH_CHECK(t.device() == ref->device(), name,
                  " must be on the same CUDA device");
    }
  } else {
    TORCH_CHECK(!t.is_cuda(), name, " must be a CPU tensor");
  }
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kUInt32,
              name, " must have int32 or uint32 dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline void check_integer_cuda(const torch::Tensor& t, const torch::Tensor& ref,
                               const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              name, " must have int32 or int64 dtype");
  check_cuda_tensor(t, ref, t.scalar_type(), name);
}

inline void check_linear_out(const torch::Tensor& out, const torch::Tensor& ref) {
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat,
              "FITQ output must be BF16 or FP32");
  check_cuda_tensor(out, ref, out.scalar_type(), "out");
}

inline void check_mutations(const torch::Tensor& out,
                            const torch::Tensor& workspace,
                            std::initializer_list<const torch::Tensor*> inputs) {
  at::assert_no_internal_overlap(out);
  at::assert_no_internal_overlap(workspace);
  at::assert_no_overlap(out, workspace);
  for (const auto* input : inputs) {
    if (input != nullptr && input->defined()) {
      at::assert_no_overlap(out, *input);
      at::assert_no_overlap(workspace, *input);
    }
  }
}

inline const uint32_t* u32_ptr(const torch::Tensor& t) {
  return reinterpret_cast<const uint32_t*>(t.data_ptr());
}

inline unsigned int launch_blocks(int64_t tasks, int64_t cap = 65535) {
  return static_cast<unsigned int>(std::min<int64_t>(tasks, cap));
}

inline float checked_swiglu_limit(double limit) {
  TORCH_CHECK(std::isfinite(limit) && limit >= 0.0,
              "FITQ swiglu_limit must be finite and nonnegative");
  return static_cast<float>(limit);
}

#ifdef __CUDACC__
__device__ __forceinline__ void swiglu_clamp(float& gate, float& up, float limit) {
  if (limit > 0.0f) {
    gate = fminf(gate, limit);
    up = fminf(fmaxf(up, -limit), limit);
  }
}

__device__ __forceinline__ void store_bf16_or_f32(__nv_bfloat16* out, float v) {
  *out = __float2bfloat16_rn(v);
}

__device__ __forceinline__ void store_bf16_or_f32(float* out, float v) {
  *out = v;
}
#endif

}  // namespace fitq
