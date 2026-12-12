#pragma once

#include <torch/types.h>
#include <cstdint>
#include <string>

namespace fitq {

int64_t fitq_code_id(std::string name);

torch::Tensor fitq_dequant_tile_cuda(torch::Tensor streams, int64_t code_id, int64_t nvals);
torch::Tensor fitq_dequant_tile_cpu(torch::Tensor streams, int64_t code_id, int64_t nvals);

torch::Tensor fitq_dequant_matrix_cuda(
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_in, int64_t rot_out, c10::optional<torch::Tensor> sign_in,
    c10::optional<torch::Tensor> out_signs, bool original_basis,
    at::ScalarType out_dtype);
torch::Tensor fitq_dequant_matrix_cpu(
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_in, int64_t rot_out, c10::optional<torch::Tensor> sign_in,
    c10::optional<torch::Tensor> out_signs, bool original_basis,
    at::ScalarType out_dtype);

void fitq_had_quant_cuda(
    torch::Tensor x, int64_t rot_in, c10::optional<torch::Tensor> sign_in,
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a);

int64_t fitq_gemm_workspace_size(int64_t max_rows, int64_t n, int64_t k);

void fitq_gemm_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_out, c10::optional<torch::Tensor> out_signs, torch::Tensor out,
    torch::Tensor workspace);

void fitq_gemv_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor weights, torch::Tensor s_row, int64_t code_id, double unit,
    int64_t rot_out, c10::optional<torch::Tensor> out_signs, torch::Tensor out,
    torch::Tensor workspace);

void fitq_linear_a8_cuda(
    torch::Tensor x, torch::Tensor weights, torch::Tensor s_row, int64_t code_id,
    double unit, int64_t rot_in, int64_t rot_out,
    c10::optional<torch::Tensor> sign_in, c10::optional<torch::Tensor> out_signs,
    torch::Tensor out, torch::Tensor workspace);

void fitq_grouped_gemm_a8_cuda(
    torch::Tensor a_i8, torch::Tensor amax, torch::Tensor sum_a,
    torch::Tensor group_ptrs, torch::Tensor group_meta, torch::Tensor group_units,
    torch::Tensor out, torch::Tensor workspace);

int64_t fitq_moe_workspace_size(
    int64_t max_rows, int64_t hidden_size, int64_t intermediate_size,
    int64_t topk, int64_t local_experts);

void fitq_moe_fused_cuda(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor expert_ptrs, torch::Tensor expert_meta,
    torch::Tensor expert_units, torch::Tensor expert_map,
    c10::optional<torch::Tensor> shared_gu_sign_in, int64_t shared_gu_rot_in,
    int64_t intermediate_size, double swiglu_limit, torch::Tensor out,
    torch::Tensor workspace, int64_t gu_code_id = -1, int64_t dn_code_id = -1);

void fitq_lookup_rows_cuda(
    torch::Tensor data, torch::Tensor scales, c10::optional<torch::Tensor> ids,
    int64_t code_id, int64_t dim, double unit, int64_t owner_lo, int64_t owner_hi,
    torch::Tensor out);

void fitq_lookup_rows_cpu(
    torch::Tensor data, torch::Tensor scales, c10::optional<torch::Tensor> ids,
    int64_t code_id, int64_t dim, double unit, int64_t owner_lo, int64_t owner_hi,
    torch::Tensor out);

int64_t fitq_engram_create(
    int64_t fd, int64_t data_abs_offset, int64_t row_bytes,
    int64_t vocab_start, int64_t vocab_end,
    torch::Tensor scales_cpu, torch::Tensor table_cpu,
    int64_t cache_bytes, int64_t capacity);

void fitq_engram_destroy(int64_t handle);

void fitq_engram_add_fixed(
    int64_t handle, torch::Tensor in_ids, torch::Tensor out_ids,
    torch::Tensor data, torch::Tensor scales, torch::Tensor failed_total);

void fitq_engram_enqueue_fixed(
    int64_t handle, torch::Tensor dev_in_ids, torch::Tensor dev_out_ids,
    torch::Tensor dev_data, torch::Tensor dev_scales, int64_t count);

void fitq_engram_enqueue_eager(
    int64_t handle, torch::Tensor dev_in_ids, torch::Tensor dev_out_ids,
    torch::Tensor dev_data, torch::Tensor dev_scales,
    torch::Tensor pinned_in_ids, torch::Tensor pinned_out_ids,
    torch::Tensor pinned_data, torch::Tensor pinned_scales, int64_t count);

void fitq_engram_run_cpu(
    int64_t handle, torch::Tensor in_ids, torch::Tensor out_ids,
    torch::Tensor out_data, torch::Tensor out_scales, int64_t count);

torch::Tensor fitq_engram_counters(int64_t handle);

void fitq_mla_union_indices_cuda(
    torch::Tensor indices, torch::Tensor hash_keys, torch::Tensor hash_masks,
    torch::Tensor u_idx, torch::Tensor u_slot, torch::Tensor u_mask,
    torch::Tensor u_count);

void fitq_mla_union_indices_batched_cuda(
    torch::Tensor indices, torch::Tensor hash_keys, torch::Tensor hash_masks,
    torch::Tensor u_idx, torch::Tensor u_slot, torch::Tensor u_mask,
    torch::Tensor u_count, int64_t group_size);

}  // namespace fitq
