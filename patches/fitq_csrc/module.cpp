#include "common.cuh"
#include "ops.h"

#include <Python.h>
#include <cuda_runtime_api.h>
#include <torch/library.h>
#include <torch/version.h>

namespace fitq {

int64_t fitq_code_id(std::string name) {
  return code_id_from_name(name);
}

}  // namespace fitq

TORCH_LIBRARY(_fitq_C, m) {
  m.def("fitq_code_id(str name) -> int", &fitq::fitq_code_id);
  m.def("fitq_dequant_tile(Tensor streams, int code_id, int nvals=256) -> Tensor");
  m.def("fitq_dequant_matrix(Tensor weights, Tensor s_row, int code_id, float unit, "
        "int rot_in=1, int rot_out=1, Tensor? sign_in=None, Tensor? out_signs=None, "
        "bool original_basis=True, ScalarType out_dtype=float) -> Tensor");
  m.def("fitq_had_quant(Tensor x, int rot_in, Tensor? sign_in, Tensor(a!) a_i8, "
        "Tensor(b!) amax, Tensor(c!) sum_a) -> ()");
  m.def("fitq_gemm_workspace_size(int max_rows, int n, int k) -> int",
        &fitq::fitq_gemm_workspace_size);
  m.def("fitq_gemm_a8(Tensor a_i8, Tensor amax, Tensor sum_a, Tensor weights, "
        "Tensor s_row, int code_id, float unit, int rot_out, Tensor? out_signs, "
        "Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("fitq_gemv_a8(Tensor a_i8, Tensor amax, Tensor sum_a, Tensor weights, "
        "Tensor s_row, int code_id, float unit, int rot_out, Tensor? out_signs, "
        "Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("fitq_linear_a8(Tensor x, Tensor weights, Tensor s_row, int code_id, "
        "float unit, int rot_in, int rot_out, Tensor? sign_in, Tensor? out_signs, "
        "Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("fitq_grouped_gemm_a8(Tensor a_i8, Tensor amax, Tensor sum_a, "
        "Tensor group_ptrs, Tensor group_meta, Tensor group_units, "
        "Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("fitq_moe_workspace_size(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &fitq::fitq_moe_workspace_size);
  m.def("fitq_moe_fused(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor expert_ptrs, Tensor expert_meta, Tensor expert_units, "
        "Tensor expert_map, Tensor? shared_gu_sign_in, int shared_gu_rot_in, "
        "int intermediate_size, float swiglu_limit, Tensor(a!) out, "
        "Tensor(b!) workspace, int gu_code_id=-1, int dn_code_id=-1) -> ()");
  m.def("fitq_lookup_rows(Tensor data, Tensor scales, Tensor? ids, int code_id, "
        "int dim, float unit, int owner_lo, int owner_hi, "
        "Tensor(a!) out) -> ()");
  m.def("fitq_engram_create(int fd, int data_abs_offset, int row_bytes, "
        "int vocab_start, int vocab_end, Tensor scales_cpu, Tensor table_cpu, "
        "int cache_bytes, int capacity) -> int",
        &fitq::fitq_engram_create);
  m.def("fitq_engram_destroy(int handle) -> ()", &fitq::fitq_engram_destroy);
  m.def("fitq_engram_add_fixed(int handle, Tensor in_ids, Tensor out_ids, "
        "Tensor data, Tensor scales, Tensor(a!) failed_total) -> ()",
        &fitq::fitq_engram_add_fixed);
  m.def("fitq_engram_enqueue_fixed(int handle, Tensor dev_in_ids, Tensor dev_out_ids, "
        "Tensor dev_data, Tensor dev_scales, int count) -> ()",
        &fitq::fitq_engram_enqueue_fixed);
  m.def("fitq_engram_enqueue_eager(int handle, Tensor dev_in_ids, Tensor dev_out_ids, "
        "Tensor dev_data, Tensor dev_scales, Tensor pinned_in_ids, Tensor pinned_out_ids, "
        "Tensor pinned_data, Tensor pinned_scales, int count) -> ()",
        &fitq::fitq_engram_enqueue_eager);
  m.def("fitq_engram_run_cpu(int handle, Tensor in_ids, Tensor out_ids, "
        "Tensor(a!) out_data, Tensor(b!) out_scales, int count) -> ()",
        &fitq::fitq_engram_run_cpu);
  m.def("fitq_engram_counters(int handle) -> Tensor", &fitq::fitq_engram_counters);
  m.def("fitq_mla_union_indices(Tensor indices, Tensor(a!) hash_keys, "
        "Tensor(b!) hash_masks, Tensor(c!) u_idx, Tensor(d!) u_slot, "
        "Tensor(e!) u_mask, Tensor(f!) u_count) -> ()");
  m.def("fitq_mla_union_indices_batched(Tensor indices, Tensor(a!) hash_keys, "
        "Tensor(b!) hash_masks, Tensor(c!) u_idx, Tensor(d!) u_slot, "
        "Tensor(e!) u_mask, Tensor(f!) u_count, int group_size) -> ()");
}

TORCH_LIBRARY_IMPL(_fitq_C, CUDA, m) {
  m.impl("fitq_dequant_tile", &fitq::fitq_dequant_tile_cuda);
  m.impl("fitq_dequant_matrix", &fitq::fitq_dequant_matrix_cuda);
  m.impl("fitq_had_quant", &fitq::fitq_had_quant_cuda);
  m.impl("fitq_gemm_a8", &fitq::fitq_gemm_a8_cuda);
  m.impl("fitq_gemv_a8", &fitq::fitq_gemv_a8_cuda);
  m.impl("fitq_linear_a8", &fitq::fitq_linear_a8_cuda);
  m.impl("fitq_grouped_gemm_a8", &fitq::fitq_grouped_gemm_a8_cuda);
  m.impl("fitq_moe_fused", &fitq::fitq_moe_fused_cuda);
  m.impl("fitq_lookup_rows", &fitq::fitq_lookup_rows_cuda);
  m.impl("fitq_mla_union_indices", &fitq::fitq_mla_union_indices_cuda);
  m.impl("fitq_mla_union_indices_batched", &fitq::fitq_mla_union_indices_batched_cuda);
}

TORCH_LIBRARY_IMPL(_fitq_C, CPU, m) {
  m.impl("fitq_dequant_tile", &fitq::fitq_dequant_tile_cpu);
  m.impl("fitq_dequant_matrix", &fitq::fitq_dequant_matrix_cpu);
  m.impl("fitq_lookup_rows", &fitq::fitq_lookup_rows_cpu);
}

namespace {

PyObject* build_info(PyObject*, PyObject*) {
  return Py_BuildValue("{s:i,s:s,s:i,s:i}", "abi_version", 1, "torch_version",
                       TORCH_VERSION, "cuda_version", CUDART_VERSION,
                       "cxx11_abi", _GLIBCXX_USE_CXX11_ABI);
}

PyMethodDef methods[] = {
    {"build_info", build_info, METH_NOARGS, "Return the compiled ABI metadata."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

PyMODINIT_FUNC PyInit__fitq_C() {
  static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fitq_C", nullptr, 0,
                               methods};
  return PyModule_Create(&module);
}
