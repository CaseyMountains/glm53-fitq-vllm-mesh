#!/usr/bin/env bash
# Generic launcher for Full GLM-5.3 FITQ (~3.17 bpw) + DFlash2 on a 5-GPU PP=5 Mesh
# Example heterogeneous layout:
#   PP0: 96 GiB Blackwell (sm_120) -> embed_tokens + layers 0..23 (24 layers)
#   PP1: 64 GiB Ampere    (sm_80)  -> layers 24..37 (14 layers)
#   PP2: 64 GiB Ampere    (sm_80)  -> layers 38..51 (14 layers)
#   PP3: 64 GiB Ampere    (sm_80)  -> layers 52..65 (14 layers)
#   PP4: 64 GiB Ampere    (sm_80)  -> layers 66..77 (12 layers) + lm_head + DFlash2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patches"

CONTAINER_NAME="${CONTAINER_NAME:-vllm-glm53-fitq}"
IMAGE="${IMAGE:-morrowmake/vllm-cmp170hx:fitq}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the local GLM-5.3-FITQ-3bpw directory}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:-}"
GPU_DEVICES="${GPU_DEVICES:-all}"
MAX_LEN="${MAX_LEN:-196608}"
GPU_UTIL="${GPU_UTIL:-0.96}"
PP_SIZE="${PP_SIZE:-5}"
PP_PARTITION="${VLLM_PP_LAYER_PARTITION:-24,14,14,14,12}"
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache/vllm-glm53-fitq}"
FITQ_SO="${FITQ_SO:-${SCRIPT_DIR}/build/_fitq_C.abi3.so}"
SM120_SO="${SM120_SO:-}"

if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "ERROR: Model checkpoint missing at ${MODEL_DIR}/config.json" >&2
  exit 1
fi

ADAPTIVE_K='{"by_load":[7,6,5],"log_interval":200}'

SPEC_ARGS=()
MOUNT_DRAFT=()
if [[ -n "${DRAFT_MODEL_DIR}" && -f "${DRAFT_MODEL_DIR}/config.json" ]]; then
  MOUNT_DRAFT=(-v "${DRAFT_MODEL_DIR}:/models/dflash2:ro")
  SPEC_ARGS=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/dflash2\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\",\"adaptive_k\":${ADAPTIVE_K}}")
fi

EXTRA_MOUNTS=()
if [[ -f "${FITQ_SO}" ]]; then
  EXTRA_MOUNTS+=(-v "${FITQ_SO}:/opt/vllm-src/vllm/_fitq_C.abi3.so:ro")
fi
if [[ -n "${SM120_SO}" && -f "${SM120_SO}" ]]; then
  EXTRA_MOUNTS+=(-v "${SM120_SO}:/opt/vllm-src/vllm/_C_stable_libtorch.abi3.so:ro")
fi

mkdir -p "${CACHE_DIR}"

exec docker run -d --name "${CONTAINER_NAME}" \
  --gpus "${GPU_DEVICES}" \
  --ipc=host \
  --shm-size=16g \
  --network=host \
  -v "${MODEL_DIR}:/models/glm53:ro" \
  "${MOUNT_DRAFT[@]}" \
  "${EXTRA_MOUNTS[@]}" \
  -v "${PATCH_DIR}/fitq_quant_packed.py:/opt/vllm-src/vllm/sm80/kernels/fitq/quant.py:ro" \
  -v "${PATCH_DIR}/deepseek_v32_pp_dflash.py:/opt/vllm-src/vllm/models/deepseek_v32/nvidia/model.py:ro" \
  -v "${PATCH_DIR}/deepseek_v32_kernels_sm80.py:/opt/vllm-src/vllm/models/deepseek_v32/common/kernels.py:ro" \
  -v "${PATCH_DIR}/sparse_attn_indexer_sm80.py:/opt/vllm-src/vllm/model_executor/layers/sparse_attn_indexer.py:ro" \
  -v "${PATCH_DIR}/qwen3_dflash_pp.py:/opt/vllm-src/vllm/model_executor/models/qwen3_dflash.py:ro" \
  -v "${PATCH_DIR}/thin_gemm_init_sm80.py:/opt/vllm-src/vllm/sm80/kernels/thin_gemm/__init__.py:ro" \
  -v "${PATCH_DIR}/sm80_platform_per_device.py:/opt/vllm-src/vllm/sm80/kernels/_platform.py:ro" \
  -v "${PATCH_DIR}/triton_mqa_logits_sm120.py:/opt/vllm-src/vllm/sm80/kernels/attention/triton_mqa_logits.py:ro" \
  -v "${PATCH_DIR}/triton_mla_sparse_union.py:/opt/vllm-src/vllm/sm80/kernels/attention/triton_mla_sparse.py:ro" \
  -v "${PATCH_DIR}/spec_decode_utils_pp_structured.py:/opt/vllm-src/vllm/v1/worker/gpu/spec_decode/utils.py:ro" \
  -v "${PATCH_DIR}/engine_core_pp_structured.py:/opt/vllm-src/vllm/v1/engine/core.py:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False" \
  -e NCCL_P2P_LEVEL=SYS \
  -e NCCL_P2P_DISABLE=0 \
  -e NCCL_SOCKET_IFNAME=lo \
  -e VLLM_FITQ_VERIFY_SHA256=0 \
  -e VLLM_FITQ_HYBRID_BF16="${VLLM_FITQ_HYBRID_BF16:-1}" \
  -e VLLM_FITQ_HYBRID_FP8_MIN_ELEMS="${VLLM_FITQ_HYBRID_FP8_MIN_ELEMS:-70000000}" \
  -e VLLM_MLA_SPARSE_UNION="${VLLM_MLA_SPARSE_UNION:-1}" \
  -e VLLM_PP_LAYER_PARTITION="${PP_PARTITION}" \
  -e VLLM_PP_SPREAD_DECODES=1 \
  -e VLLM_PP_PACKED_HOP=1 \
  -e VLLM_PP_HOP_NO_METADATA=1 \
  -e VLLM_PP_SPLIT_DRAFT_EVENT=1 \
  -e VLLM_SHARED_EXPERT_REORDER=1 \
  -e VLLM_THIN_GEMM=1 \
  -e VLLM_THIN_GEMM_GLUON=1 \
  -e VLLM_AMPERE_DECODE_IDX_GLUE=1 \
  -e VLLM_AMPERE_DECODE_KERNELS=1 \
  -e VLLM_MOE_DECODE_ROUTE_V2=1 \
  -e VLLM_GLM5_PP_FOLD_DRAFT_FC=1 \
  -e VLLM_GLM5_DRAFTER_ROPE_FIT=1 \
  -e VLLM_INDEXER_DECODE_RAW_K=1 \
  -e VLLM_GLM5_PREFILL_KERNELS=1 \
  -e VLLM_GLM5_PREFILL_MIN_TOKENS=384 \
  -e VLLM_GLM5_SMLA_PREFILL_PRED_LOAD=1 \
  -e VLLM_AMPERE_SPARSE_MLA_PREFILL_WIDE=1 \
  -e VLLM_GLM5_TOPK_TIEFIX=1 \
  -e VLLM_GLM5_TOPK_SORTED=1 \
  -e VLLM_GLM5_TOPK_TIEFIX_SPLIT_ROWS=8 \
  -e VLLM_FAIR_PREFILL_SHORT_BYPASS=1 \
  -e VLLM_DFLASH_BOUNDARY_CACHE=1 \
  -e VLLM_TOOL_CHOICE_NONE_MASK=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  "${IMAGE}" \
  serve /models/glm53 \
  --host "${HOST}" --port "${PORT}" \
  --served-model-name GLM-5.3 \
  --trust-remote-code \
  --dtype bfloat16 \
  --kv-cache-dtype bfloat16 \
  --attention-backend CUSTOM \
  --sparse-indexer-topk-backend per_row \
  --kernel-config '{"enable_jit_warmup": false}' \
  --load-format fitq \
  --quantization fitq \
  --pipeline-parallel-size "${PP_SIZE}" \
  --tensor-parallel-size 1 \
  --block-size 64 \
  --max-model-len "${MAX_LEN}" \
  --max-num-seqs 2 \
  --max-num-batched-tokens 2048 \
  --long-prefill-token-threshold 0 \
  --prefill-chunk-with-decodes 256 \
  --max-num-partial-prefills 1 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --async-scheduling \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  "${SPEC_ARGS[@]}"
