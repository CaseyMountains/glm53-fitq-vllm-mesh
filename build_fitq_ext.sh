#!/usr/bin/env bash
# Build the multi-arch (_fitq_C.abi3.so) CUDA extension for sm_80 + sm_120
# including fitq_mla_union_indices for Union-Gathered Multi-Token Sparse MLA.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-morrowmake/vllm-cmp170hx:fitq}"
ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;12.0}"
OUT_DIR="${SCRIPT_DIR}/build"

mkdir -p "${OUT_DIR}"

docker run --rm \
  -v "${SCRIPT_DIR}/patches/fitq_csrc:/src:ro" \
  -v "${OUT_DIR}:/out" \
  -e TORCH_CUDA_ARCH_LIST="${ARCH_LIST}" \
  --entrypoint bash \
  "${IMAGE}" -c '
set -euo pipefail
mkdir -p /tmp/fitq_build
cp /src/* /tmp/fitq_build/
cd /tmp/fitq_build
python3 - << "PY"
import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sources = [
    "module.cpp",
    "engram_fetch.cpp",
    "dequant.cu",
    "gemm_a8.cu",
    "gemv_a8.cu",
    "had_quant.cu",
    "lookup.cu",
    "moe_fused.cu",
]

setup(
    name="_fitq_C",
    ext_modules=[
        CUDAExtension(
            name="_fitq_C",
            sources=sources,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "--use_fast_math", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    script_args=["build_ext", "--inplace"],
)
PY
cp _fitq_C*.so /out/_fitq_C.abi3.so
ls -lh /out/_fitq_C.abi3.so
'
