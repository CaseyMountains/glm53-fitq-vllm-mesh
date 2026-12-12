# GLM-5.3 FITQ (`~3.17 bpw`) Heterogeneous vLLM Mesh Recipe

Serving recipe, multi-architecture (`sm_80` + `sm_120`) patches, and custom CUDA/Triton kernels for running **Full GLM-5.3 (`78` layers, `GlmMoeDsaForCausalLM`)** quantized with **FITQ (`~3.17 bpw`, `279 GiB`)** + stock **DFlash2** speculative decoding across a 5-GPU pipeline-parallel (`PP=5`) mesh.

- **Model Checkpoint (Hugging Face)**: [mountains11/GLM-5.3-FITQ-3bpw](https://huggingface.co/mountains11/GLM-5.3-FITQ-3bpw) (native `fitq-index/1` sharded format, `7` shards `<= 42 GiB` each)
- **Base vLLM Image**: `morrowmake/vllm-cmp170hx:fitq`
- **Drafter**: Official stock `GLM-5.3-DFlash2` (`num_speculative_tokens=7`, `draft_sample_method="probabilistic"`)

---

## Key Optimizations Included

1. **Heterogeneous `sm_120` + `sm_80` Pipeline Parallelism (`PP=5`)**
   - Per-device compute capability dispatch ([patches/sm80_platform_per_device.py](patches/sm80_platform_per_device.py)) so a Blackwell `sm_120` card can host `PP0` alongside Ampere `sm_80` cards on `PP1..PP4`.
   - `sm_120` `RAW_K=True` DSA Indexer + `< 99 KB` SMEM decode folds ([patches/triton_mqa_logits_sm120.py](patches/triton_mqa_logits_sm120.py)).
   - `PP0` (`sm_120`) native `W8A8-FP8` hybrid dense MLP for layers `0..2` (`VLLM_FITQ_HYBRID_FP8_MIN_ELEMS=70000000` in [patches/fitq_quant_packed.py](patches/fitq_quant_packed.py)), delivering `1.21×–2.08×` faster dense MLP and `~1.0 GB` VRAM savings.
2. **Union-Gathered Multi-Token Sparse MLA (`1.74×` attention speedup at `131K` context)**
   - Self-cleaning CUDA hash kernel `fitq_mla_union_indices` (`~14 μs/call`) in [patches/fitq_csrc/moe_fused.cu](patches/fitq_csrc/moe_fused.cu) paired with [patches/triton_mla_sparse_union.py](patches/triton_mla_sparse_union.py) for `c=1` speculative verification (`4 <= num_tokens <= 8`, FULL CUDA graph compatible).
3. **Full `PP=5` DFlash2 Speculative Decoding (`k=7`, `probabilistic`)**
   - Cross-stage `fc` aux-state folding (`VLLM_GLM5_PP_FOLD_DRAFT_FC=1`) in [patches/deepseek_v32_pp_dflash.py](patches/deepseek_v32_pp_dflash.py) and [patches/qwen3_dflash_pp.py](patches/qwen3_dflash_pp.py).
   - Probabilistic draft sampling (`"draft_sample_method": "probabilistic"`) to keep `temp=0.7` acceptance high (`pos-0: 84%+`).

---

## Memory & Context Budget (`PP=5`, `24,14,14,14,12`)

| Stage | GPU Class | Layers | Approx. VRAM Used |
| :--- | :--- | :--- | :--- |
| `PP0` | 96 GiB `sm_120` | `embed_tokens` + `0..23` (24) | `~92 GiB` |
| `PP1` | 64 GiB `sm_80` | `24..37` (14) | `~61 GiB` |
| `PP2` | 64 GiB `sm_80` | `38..51` (14) | `~61 GiB` |
| `PP3` | 64 GiB `sm_80` | `52..65` (14) | `~61 GiB` |
| `PP4` | 64 GiB `sm_80` | `66..77` (12) + `lm_head` + `DFlash2` | `~64 GiB` |

- **Total KV Cache**: **`197,440` tokens** at `MAX_LEN=196608` (**`192K` context**, `1.00×` concurrency) or **`207,488` tokens** at `MAX_LEN=131072` (`1.58×` concurrency).
- **Note on PCIe bandwidth**: Pipeline parallelism (`PP=5`) works smoothly even over **PCIe Gen2 x4** risers because inter-stage hops are small activation tensors; on higher-bandwidth PCIe Gen4/Gen5 systems, `TP` or hybrid `TP×PP` layouts can reduce per-step latency further.

---

## Measured Throughput (`PP=5`, PCIe Gen2 x4)

| Workload | Concurrency | Spec Decode (`k=7`) | Throughput |
| :--- | :--- | :--- | :--- |
| Reasoning (`<think>`) + code (`temp=0.0`) | `c=1` | `Mean acc ~3.2–3.5` | **`36–38 tok/s`** |
| High-acceptance code / long-context edits | `c=1` | `Mean acc ~4.9–5.7` | **`56–65 tok/s`** |
| Mixed concurrent traffic (`temp=0.7`) | `c=2` | `Mean acc ~3.4–4.0` | **`57–70 tok/s` aggregate** |

---

## Quick Start

1. **Build the multi-arch `_fitq_C.abi3.so` extension** (`sm_80;sm_120`):
   ```bash
   chmod +x build_fitq_ext.sh serve.sh
   ./build_fitq_ext.sh
   ```
2. **Download the sharded FITQ checkpoint and stock DFlash2 drafter**:
   ```bash
   hf download mountains11/GLM-5.3-FITQ-3bpw --local-dir /path/to/GLM-5.3-FITQ-3bpw
   ```
3. **Launch the server**:
   ```bash
   MODEL_DIR=/path/to/GLM-5.3-FITQ-3bpw \
   DRAFT_MODEL_DIR=/path/to/GLM-5.3-DFlash2 \
   PORT=8000 \
   ./serve.sh
   ```
