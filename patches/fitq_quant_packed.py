# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FITQ quantization methods: linear, grouped linear, MoE, embedding, and LM head."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.sm80.kernels.fitq import ops as fitq_ops
from vllm.sm80.kernels.fitq.layout import (
    FitqLoadLedger,
    FitqManifest,
    FitqTensorEntry,
    aligned_shard,
    block_shard,
)

if TYPE_CHECKING:
    from vllm.sm80.kernels.fitq.config import FitqConfig

logger = init_logger(__name__)

EXPERT_VIEW_ALIGN_BYTES = 512
_MAX_LINEAR_CHUNK_ROWS = 4096


def _extract_sign_slice(words: torch.Tensor, s: slice) -> torch.Tensor:
    """Slice bit-packed uint32/int32 sign words over ``[s.start:s.stop]``."""
    start, stop, step = s.indices(words.numel() * 32)
    assert step == 1
    width = stop - start
    if start % 32 == 0:
        nw = (width + 31) // 32
        out = words[start // 32 : start // 32 + nw].clone()
        rem = width % 32
        if rem and nw > 0:
            mask = (1 << rem) - 1
            raw = int(out[-1].item()) & mask
            if out.dtype == torch.int32 and (raw & 0x80000000):
                raw -= 0x100000000
            out[-1] = raw
        return out
    arr = words.cpu().numpy().astype(np.uint32, copy=False)
    bits = np.unpackbits(arr.view(np.uint8), bitorder="little")[start:stop]
    nw = (width + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint8)
    padded[:width] = bits
    packed = np.zeros(nw, dtype="<u4")
    reshaped = padded.reshape(nw, 32)
    for b in range(32):
        packed |= reshaped[:, b].astype(np.uint32) << np.uint32(b)
    return torch.from_numpy(packed.view(np.int32).copy())


def _concat_sign_slices(words: torch.Tensor, slices: list[slice]) -> torch.Tensor:
    if len(slices) == 1:
        return _extract_sign_slice(words, slices[0])
    arr = words.cpu().numpy().astype(np.uint32, copy=False)
    all_bits = np.unpackbits(arr.view(np.uint8), bitorder="little")
    parts = [all_bits[s] for s in slices]
    cat = np.concatenate(parts)
    width = cat.size
    nw = (width + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint8)
    padded[:width] = cat
    packed = np.zeros(nw, dtype="<u4")
    reshaped = padded.reshape(nw, 32)
    for b in range(32):
        packed |= reshaped[:, b].astype(np.uint32) << np.uint32(b)
    return torch.from_numpy(packed.view(np.int32).copy())


def _head_partition(
    output: torch.Tensor, offset: int, width: int, partition: int
) -> torch.Tensor:
    if offset == 0 and width == partition:
        return output
    output = output[:, offset : offset + width]
    if partition > width:
        return F.pad(output, (0, partition - width))
    return output.contiguous()


def _validate_out_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in fitq_ops.LINEAR_OUT_DTYPES:
        raise ValueError(f"FITQ linear outputs must be BF16 or FP32, not {dtype}")
    return dtype


def _align16_cuda_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous CUDA tensor whose data_ptr is 16-byte aligned."""
    t = tensor.contiguous()
    if t.is_cuda and (t.data_ptr() % 16 == 0):
        return t
    if not t.is_cuda:
        return t
    # Clone forces a fresh CUDA caching-allocator block (>= 512B aligned).
    cloned = t.clone()
    if cloned.data_ptr() % 16 != 0:
        raise RuntimeError(
            f"FITQ tensor pointer 0x{cloned.data_ptr():x} is not 16-byte aligned"
        )
    return cloned


class FitqLinearSegment(nn.Module):
    """One logical slice inside a ``FitqLinearMethod`` (packed, plain8, or exact)."""

    def __init__(
        self,
        entry: FitqTensorEntry,
        logical_in: int,
        logical_out: int,
        input_slice: slice,
        output_slices: list[slice],
        *,
        pad_out: int = 0,
    ):
        super().__init__()
        self.entry = entry
        self.entry_name = entry.name
        self.kind = entry.kind
        self.logical_in = int(logical_in)
        self.logical_out = int(logical_out)
        self.input_slice = input_slice
        self.output_slices = list(output_slices)
        self.pad_out = int(pad_out)
        self.shard_in = input_slice.stop - input_slice.start
        self.shard_out = sum(s.stop - s.start for s in output_slices)
        self.loaded = False

        if self.kind in ("packed", "plain8"):
            rec = entry.record
            self.rot_in = int(rec["rot_in"])
            self.rot_out = int(rec["rot_out"])
            self.sign_in_name: str | None = rec["sign_in"]
            if self.kind == "packed":
                self.code_name = str(rec["code"])
                spec = fitq_ops.CODE_SPECS[self.code_name]
                self.code_id = spec.code_id
                self.c256 = spec.c256
                self.unit = float(rec["unit"])
                # Note: FITQ stores [N/16, K/16, W].
                w_shape = (self.shard_out // 16, self.shard_in // 16, spec.W)
                w_dtype = torch.int32
            else:
                self.code_name = "plain8"
                spec = fitq_ops.CODE_SPECS["plain8"]
                self.code_id = spec.code_id
                self.c256 = spec.c256
                self.unit = 1.0
                w_shape = (self.shard_out, self.shard_in)
                w_dtype = torch.uint8

            self.qweight = nn.Parameter(
                torch.empty(w_shape, dtype=w_dtype), requires_grad=False
            )
            self.s_row = nn.Parameter(
                torch.empty((self.shard_out,), dtype=torch.float16), requires_grad=False
            )
            if self.rot_in > 1:
                self.sign_in: nn.Parameter | None = nn.Parameter(
                    torch.empty(((self.shard_in + 31) // 32,), dtype=torch.int32),
                    requires_grad=False,
                )
            else:
                self.sign_in = None
            if self.rot_out > 1:
                self.out_signs: nn.Parameter | None = nn.Parameter(
                    torch.empty(((self.shard_out + 31) // 32,), dtype=torch.int32),
                    requires_grad=False,
                )
            else:
                self.out_signs = None
            self.exact_weight: nn.Parameter | None = None
        elif self.kind == "exact":
            self.rot_in = 1
            self.rot_out = 1
            self.sign_in_name = None
            self.code_name = "exact"
            self.code_id = -1
            self.c256 = 0
            self.unit = 1.0
            self.qweight = None
            self.s_row = None
            self.sign_in = None
            self.out_signs = None
            self.exact_weight = nn.Parameter(
                torch.empty((self.shard_out, self.shard_in), dtype=torch.bfloat16),
                requires_grad=False,
            )
        else:
            raise ValueError(
                f"Unsupported FITQ linear tensor kind {self.kind!r} for {entry.name}"
            )

    def load(self, manifest: FitqManifest, ledger: FitqLoadLedger) -> None:
        entry = manifest.tensors[self.entry_name]
        N_full, K_full = entry.shape
        if self.kind == "exact":
            assert self.exact_weight is not None
            from vllm.sm80.kernels.fitq.layout import _EXACT_DTYPES

            _, t_dtype = _EXACT_DTYPES[entry.record["dtype"]]
            full = entry.read_part_tensor("data", t_dtype, (N_full, K_full))
            k_slice = self.input_slice
            out_off = 0
            for os_slice in self.output_slices:
                w = os_slice.stop - os_slice.start
                self.exact_weight.data[out_off : out_off + w].copy_(
                    full[os_slice, k_slice].to(torch.bfloat16)
                )
                out_off += w
            ledger.mark(self.entry_name, "loaded", self.entry_name)
            self.loaded = True
            return

        assert self.qweight is not None and self.s_row is not None
        ks = slice(self.input_slice.start // 16, self.input_slice.stop // 16)
        if self.kind == "packed":
            spec = fitq_ops.CODE_SPECS[self.code_name]
            w_full = entry.read_part_tensor(
                "streams", torch.int32, (N_full // 16, K_full // 16, spec.W)
            )
            out_off = 0
            for os_slice in self.output_slices:
                ns = slice(os_slice.start // 16, os_slice.stop // 16)
                w = ns.stop - ns.start
                self.qweight.data[out_off : out_off + w].copy_(w_full[ns, ks, :])
                out_off += w
        else:
            w_full = entry.read_part_tensor("u8", torch.uint8, (N_full, K_full))
            out_off = 0
            for os_slice in self.output_slices:
                w = os_slice.stop - os_slice.start
                self.qweight.data[out_off : out_off + w].copy_(
                    w_full[os_slice, self.input_slice]
                )
                out_off += w

        sr_full = entry.read_part_tensor("s_row", torch.float16, (N_full,))
        out_off = 0
        for os_slice in self.output_slices:
            w = os_slice.stop - os_slice.start
            self.s_row.data[out_off : out_off + w].copy_(sr_full[os_slice])
            out_off += w

        if self.sign_in is not None:
            assert self.sign_in_name is not None
            s_entry = manifest.tensors[self.sign_in_name]
            s_full = s_entry.read_part_tensor(
                "bits", torch.int32, ((K_full + 31) // 32,)
            )
            self.sign_in.data.copy_(_extract_sign_slice(s_full, self.input_slice))
            ledger.mark(self.sign_in_name, "loaded", self.entry_name)

        if self.out_signs is not None:
            os_full = entry.read_part_tensor(
                "out_signs", torch.int32, ((N_full + 31) // 32,)
            )
            self.out_signs.data.copy_(_concat_sign_slices(os_full, self.output_slices))

        ledger.mark(self.entry_name, "loaded", self.entry_name)
        self.loaded = True


class FitqLinearMethod(LinearMethodBase):
    """FITQ linear method supporting packed, plain8, exact, mixed segments, and
    input-group sharing (single ``fitq_had_quant`` per shared ``(sign_in, rot_in)``).
    """

    def __init__(self, entries: list[FitqTensorEntry], uneven: bool = False):
        self.entries = entries
        self.uneven = uneven
        self.head_columns: tuple[int, int, int] | None = None
        self.nonlocal_keys: list[str] = []
        self.out_dtype = torch.bfloat16
        self._input_groups: list[tuple[Any, int, torch.Tensor | None, list[int]]] = []
        self._has_quantized = False
        self._all_exact = False
        self._max_n = 0

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ requires BF16 activations, got {params_dtype}")

        if isinstance(layer, ParallelLMHead):
            self._create_head_weights(
                layer, input_size, sum(output_partition_sizes)
            )
            return

        rank = getattr(layer, "tp_rank", 0)
        size = getattr(layer, "tp_size", 1)
        if isinstance(layer, ReplicatedLinear):
            rank, size = 0, 1
        row_parallel = isinstance(layer, RowParallelLinear)
        replicated_shards = frozenset(getattr(layer, "replicated_shard_ids", ()))
        parts = list(output_partition_sizes)

        if len(parts) != len(self.entries):
            raise ValueError(
                f"FITQ entries ({len(self.entries)}) do not match output partitions "
                f"({len(parts)}) on {getattr(layer, 'prefix', type(layer).__name__)}"
            )

        kv_heads = isinstance(layer, QKVParallelLinear)
        segments: list[FitqLinearSegment] = []

        for idx, (entry, local_width) in enumerate(zip(self.entries, parts)):
            if len(entry.shape) != 2:
                raise ValueError(f"FITQ linear entry {entry.name} is not 2-D: {entry.shape}")
            N_full, K_full = entry.shape

            out_rank, out_tp = rank, size
            if row_parallel or idx in replicated_shards:
                out_rank, out_tp = 0, 1
            elif kv_heads and idx in (1, 2):
                out_rank //= layer.num_kv_head_replicas
                out_tp //= layer.num_kv_head_replicas

            rot_in = int(entry.record.get("rot_in", 1))
            rot_out = int(entry.record.get("rot_out", 1))

            # Input slice (split on RowParallelLinear)
            in_tp = size if row_parallel else 1
            in_rank = rank if row_parallel else 0
            if K_full != input_size:
                raise ValueError(
                    f"FITQ input width mismatch on {entry.name}: {K_full} != {input_size}"
                )
            if in_tp > 1:
                if self.uneven and (
                    (K_full % in_tp != 0) or ((K_full // in_tp) % max(16, rot_in) != 0)
                ):
                    if rot_in > 128:
                        raise ValueError(
                            f"FITQ uneven TP cut requires rot_in <= 128 on {entry.name}, "
                            f"got {rot_in}"
                        )
                    input_slice = block_shard(K_full, in_rank, in_tp, block=128)
                else:
                    input_slice = aligned_shard(
                        K_full, in_rank, in_tp, align=max(16, rot_in) if entry.kind != "exact" else 1
                    )
            else:
                input_slice = slice(0, K_full)

            # Output slice (split on ColumnParallel / QKV / MergedColumnParallel)
            expected_logical_out = local_width * out_tp
            pad_out = 0
            if N_full < expected_logical_out and entry.name.endswith("kv_a_proj_with_mqa.weight"):
                # NoPE GLM-5.3-Flash checkpoint may omit zero RoPE tail rows.
                pad_out = expected_logical_out - N_full
            elif N_full != expected_logical_out:
                raise ValueError(
                    f"FITQ output width mismatch on {entry.name}: "
                    f"{N_full} != {expected_logical_out}"
                )

            if out_tp > 1:
                if self.uneven and (
                    (N_full % out_tp != 0) or ((N_full // out_tp) % max(16, rot_out) != 0)
                ):
                    if rot_out > 128:
                        raise ValueError(
                            f"FITQ uneven TP cut requires rot_out <= 128 on {entry.name}, "
                            f"got {rot_out}"
                        )
                    out_slice = block_shard(N_full, out_rank, out_tp, block=128)
                else:
                    out_slice = aligned_shard(
                        N_full, out_rank, out_tp, align=max(16, rot_out) if entry.kind != "exact" else 1
                    )
            else:
                out_slice = slice(0, N_full)

            logical_in = input_slice.stop - input_slice.start
            logical_out = out_slice.stop - out_slice.start
            segments.append(
                FitqLinearSegment(
                    entry,
                    logical_in,
                    logical_out,
                    input_slice,
                    [out_slice],
                    pad_out=pad_out,
                )
            )

        layer.fitq_segments = nn.ModuleList(segments)

    def _create_head_weights(
        self, layer: ParallelLMHead, input_size: int, partition: int
    ) -> None:
        if len(self.entries) != 1:
            raise ValueError("FITQ LM head requires exactly one tensor")
        (entry,) = self.entries
        N_full, K_full = entry.shape
        if K_full != input_size or N_full < layer.org_vocab_size:
            raise ValueError(
                f"FITQ LM head shape {entry.shape} incompatible with "
                f"[{layer.org_vocab_size}, {input_size}]"
            )
        indices = layer.shard_indices
        start, end = indices.org_vocab_start_index, indices.org_vocab_end_index
        if not 0 <= start < end <= partition + start:
            raise ValueError("FITQ LM head shard has no vocabulary rows")
        rot_out = int(entry.record.get("rot_out", 1))
        align = max(16, rot_out) if entry.kind != "exact" else 1
        low = (start // align) * align
        high = min(-(-end // align) * align, N_full)
        self.head_columns = (start - low, end - start, partition)

        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        mc = getattr(vllm_config, "model_config", None) if vllm_config is not None else None
        if mc is not None:
            head_dt = getattr(mc, "head_dtype", None)
            if head_dt is not None:
                self.out_dtype = _validate_out_dtype(head_dt)

        seg = FitqLinearSegment(
            entry,
            input_size,
            end - low,
            slice(0, K_full),
            [slice(low, high)],
        )
        layer.fitq_segments = nn.ModuleList([seg])

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        fitq_ops.ensure_extension()
        segments: nn.ModuleList = layer.fitq_segments
        self._input_groups = []
        self._has_quantized = False
        self._max_n = 0

        group_map: dict[tuple[str | None, int], tuple[torch.Tensor | None, list[int]]] = {}
        for idx, seg in enumerate(segments):
            if not seg.loaded:
                raise ValueError(f"Unloaded FITQ segment: {seg.entry_name}")
            if not all(p.is_cuda for p in seg.parameters()):
                raise ValueError(
                    f"FITQ parameters for {seg.entry_name} must be on CUDA"
                )
            if seg.kind == "exact":
                assert seg.exact_weight is not None
                seg.exact_weight.data = seg.exact_weight.data.contiguous()
                continue

            self._has_quantized = True
            assert seg.qweight is not None and seg.s_row is not None
            seg.qweight.data = _align16_cuda_tensor(seg.qweight.data)
            seg.s_row.data = seg.s_row.data.contiguous()
            if seg.sign_in is not None:
                seg.sign_in.data = seg.sign_in.data.contiguous()
            if seg.out_signs is not None:
                seg.out_signs.data = seg.out_signs.data.contiguous()
            self._max_n = max(self._max_n, seg.shard_out)

            # Input group key: shared sign_in name + rot_in (or unique object key if per-segment).
            g_name = (
                seg.sign_in_name
                if (seg.sign_in_name is not None and seg.input_slice.start == 0)
                else (f"__id_{id(seg.sign_in)}" if seg.sign_in is not None else "__none__")
            )
            key = (g_name, seg.rot_in)
            if key not in group_map:
                group_map[key] = (seg.sign_in, [])
            group_map[key][1].append(idx)

        self._input_groups = [
            (key, key[1], sign_t, seg_indices)
            for key, (sign_t, seg_indices) in group_map.items()
        ]
        self._all_exact = not self._has_quantized
        self._hybrid_bf16 = False
        self._hybrid_fp8 = False

        # KDA decode_v2 / RecoverSSM directly reads self.f_b_proj.weight & self.g_b_proj.weight.
        prefix = getattr(layer, "prefix", "")
        if prefix.endswith((".f_b_proj", ".g_b_proj")):
            self._materialize_bf16_weight(layer)

        # Opt-in FITQ-Hybrid BF16 for always-read dense trunk linears (eliminates
        # Hadamard + int8 quant + trellis LUT dequant overhead on dense projections).
        # With VLLM_FITQ_HYBRID_BF16_SM80_ONLY=1, only sm_80 (CMP 170HX) promotes
        # dense projections to BF16 while sm_120 (RTX PRO 6000) stays quantized to
        # use the 1,000+ GB/s 32-lane cp.async.16 t4 GEMV kernel (2.5x faster than BF16).
        _hybrid_on = os.getenv("VLLM_FITQ_HYBRID_BF16", "0").strip().lower() in ("1", "true", "yes")
        if _hybrid_on and os.getenv("VLLM_FITQ_HYBRID_BF16_SM80_ONLY", "0").strip().lower() in ("1", "true", "yes"):
            _seg_dev = segments[0].qweight.device if segments and segments[0].qweight is not None else None
            if _seg_dev is not None and _seg_dev.type == "cuda":
                _hybrid_on = torch.cuda.get_device_capability(_seg_dev) == (8, 0)
        if (
            _hybrid_on
            and self._has_quantized
            and self.head_columns is None
            and "lm_head" not in prefix
            and not prefix.endswith((".f_b_proj", ".g_b_proj"))
        ):
            max_out = int(os.getenv("VLLM_FITQ_HYBRID_MAX_OUT", "65536"))
            tot_out = sum(s.shard_out + s.pad_out for s in segments)
            if 0 < tot_out <= max_out:
                w_bf16 = self.dequantize_weight(layer, out_dtype=torch.bfloat16).contiguous()
                fp8_min_elems = int(os.getenv("VLLM_FITQ_HYBRID_FP8_MIN_ELEMS", "0"))
                use_fp8 = (
                    fp8_min_elems > 0
                    and w_bf16.is_cuda
                    and w_bf16.numel() >= fp8_min_elems
                    and torch.cuda.get_device_capability(w_bf16.device) >= (8, 9)
                )
                if use_fp8:
                    w_scale = (
                        w_bf16.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)
                        / 448.0
                    )
                    w_fp8 = (
                        (w_bf16.float() / w_scale)
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                        .contiguous()
                    )
                    layer._hybrid_fp8_w = nn.Parameter(w_fp8, requires_grad=False)
                    layer._hybrid_fp8_scale = nn.Parameter(
                        w_scale.t().contiguous(), requires_grad=False
                    )
                    del w_bf16
                    self._hybrid_fp8 = True
                else:
                    layer._hybrid_bf16_w = nn.Parameter(w_bf16, requires_grad=False)
                    self._hybrid_bf16 = True
                for seg in segments:
                    seg.qweight = None
                    seg.s_row = None
                    seg.sign_in = None
                    seg.out_signs = None
                    seg.exact_weight = None
                    seg.kind = "exact"
                self._has_quantized = False
                self._all_exact = True
                self._input_groups = []

        # Pre-warm persistent scratch when WorkspaceManager is active before graph capture
        # (also needed on PP0 when VLLM_FITQ_HYBRID_BF16=1 + VLLM_PP_DRAFT_TAIL_STAGE=0 copies
        # the quantized lm_head to PP0 after workspace lock).
        if not torch.cuda.is_current_stream_capturing():
            from vllm.v1.worker.workspace import (
                current_workspace_manager,
                is_workspace_manager_initialized,
            )

            if is_workspace_manager_initialized():
                ws_mgr = current_workspace_manager()
                if not getattr(ws_mgr, "_locked", False) and (
                    self._has_quantized or int(os.getenv("VLLM_PP_DRAFT_TAIL_STAGE", "-1")) >= 0
                ):
                    dev = (
                        segments[0].qweight.device
                        if segments[0].qweight is not None
                        else next(layer.parameters()).device
                    )
                    fitq_ops.get_linear_scratch(dev, fitq_ops.LINEAR_SCRATCH_WORDS)

    def _materialize_bf16_weight(self, layer: nn.Module) -> None:
        w = self.dequantize_weight(layer, out_dtype=torch.bfloat16)
        layer.weight = nn.Parameter(w, requires_grad=False)

    def dequantize_weight(
        self, layer: nn.Module, out_dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Dequantize all segments to dense ``[sum_out, in]`` in ``out_dtype``."""
        if getattr(self, "_hybrid_fp8", False):
            return (
                layer._hybrid_fp8_w.to(torch.float32) * layer._hybrid_fp8_scale.t()
            ).to(out_dtype)
        if getattr(self, "_hybrid_bf16", False):
            return layer._hybrid_bf16_w.to(out_dtype)
        parts = []
        for seg in layer.fitq_segments:
            if seg.kind == "exact":
                assert seg.exact_weight is not None
                w = seg.exact_weight.to(out_dtype)
            else:
                assert seg.qweight is not None and seg.s_row is not None
                w = fitq_ops.fitq_dequant_matrix(
                    seg.qweight,
                    seg.s_row,
                    seg.code_id,
                    seg.unit,
                    seg.rot_in,
                    seg.rot_out,
                    seg.sign_in,
                    seg.out_signs,
                    True,
                    out_dtype,
                )
            if seg.pad_out > 0:
                w = F.pad(w, (0, 0, 0, seg.pad_out))
            parts.append(w)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _apply_chunk(self, layer: nn.Module, x_2d: torch.Tensor) -> torch.Tensor:
        segments: nn.ModuleList = layer.fitq_segments
        M, K = x_2d.shape
        device = x_2d.device

        if getattr(self, "_hybrid_fp8", False):
            from vllm import _custom_ops as ops

            x_bf16 = x_2d if x_2d.dtype == self.out_dtype else x_2d.to(self.out_dtype)
            xq, sq = ops.scaled_fp8_quant(x_bf16, use_per_token_if_dynamic=True)
            return torch._scaled_mm(
                xq,
                layer._hybrid_fp8_w.t(),
                scale_a=sq,
                scale_b=layer._hybrid_fp8_scale,
                out_dtype=self.out_dtype,
            )

        if getattr(self, "_hybrid_bf16", False):
            return F.linear(
                x_2d if x_2d.dtype == self.out_dtype else x_2d.to(self.out_dtype),
                layer._hybrid_bf16_w,
            )

        if self._all_exact:
            outs = []
            for seg in segments:
                assert seg.exact_weight is not None
                y = torch.mm(x_2d, seg.exact_weight.t(), out_dtype=self.out_dtype)
                if seg.pad_out > 0:
                    y = F.pad(y, (0, seg.pad_out))
                outs.append(y)
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)

        if (
            len(segments) == 1
            and segments[0].kind != "exact"
            and segments[0].pad_out == 0
        ):
            seg = segments[0]
            assert seg.qweight is not None and seg.s_row is not None
            needed = fitq_ops.linear_scratch_words(M, K, self._max_n)
            scratch = fitq_ops.get_linear_scratch(device, needed)
            y = torch.empty((M, seg.shard_out), dtype=self.out_dtype, device=device)
            fitq_ops.fitq_linear_a8(
                x_2d,
                seg.qweight,
                seg.s_row,
                seg.code_id,
                seg.unit,
                seg.rot_in,
                seg.rot_out,
                seg.sign_in,
                seg.out_signs,
                y,
                scratch,
            )
            return y

        seg_outputs: list[torch.Tensor | None] = [None] * len(segments)
        needed = fitq_ops.linear_scratch_words(M, K, self._max_n)
        scratch = fitq_ops.get_linear_scratch(device, needed)
        a_i8, amax, sum_a, split_ws = fitq_ops.partition_linear_scratch(scratch, M, K)

        for _, rot_in, sign_in, seg_indices in self._input_groups:
            fitq_ops.fitq_had_quant(x_2d, rot_in, sign_in, a_i8, amax, sum_a)
            for s_idx in seg_indices:
                seg = segments[s_idx]
                assert seg.qweight is not None and seg.s_row is not None
                y = torch.empty((M, seg.shard_out), dtype=self.out_dtype, device=device)
                if M <= 16:
                    fitq_ops.fitq_gemv_a8(
                        a_i8,
                        amax,
                        sum_a,
                        seg.qweight,
                        seg.s_row,
                        seg.code_id,
                        seg.unit,
                        seg.rot_out,
                        seg.out_signs,
                        y,
                        split_ws,
                    )
                else:
                    fitq_ops.fitq_gemm_a8(
                        a_i8,
                        amax,
                        sum_a,
                        seg.qweight,
                        seg.s_row,
                        seg.code_id,
                        seg.unit,
                        seg.rot_out,
                        seg.out_signs,
                        y,
                        split_ws,
                    )
                if seg.pad_out > 0:
                    y = F.pad(y, (0, seg.pad_out))
                seg_outputs[s_idx] = y

        for idx, seg in enumerate(segments):
            if seg_outputs[idx] is None:
                assert seg.kind == "exact" and seg.exact_weight is not None
                y = torch.mm(x_2d, seg.exact_weight.t(), out_dtype=self.out_dtype)
                if seg.pad_out > 0:
                    y = F.pad(y, (0, seg.pad_out))
                seg_outputs[idx] = y

        final_outs = [t for t in seg_outputs if t is not None]
        return final_outs[0] if len(final_outs) == 1 else torch.cat(final_outs, dim=-1)

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        M = x_2d.shape[0]
        if M == 0:
            out_w = (
                self.head_columns[2]
                if self.head_columns is not None
                else sum(s.shard_out + s.pad_out for s in layer.fitq_segments)
            )
            return torch.empty((*orig_shape, out_w), dtype=self.out_dtype, device=x.device)

        if M <= _MAX_LINEAR_CHUNK_ROWS or self._all_exact:
            out = self._apply_chunk(layer, x_2d)
        else:
            chunks = [
                self._apply_chunk(layer, x_2d[start : start + _MAX_LINEAR_CHUNK_ROWS])
                for start in range(0, M, _MAX_LINEAR_CHUNK_ROWS)
            ]
            out = torch.cat(chunks, dim=0)

        if self.head_columns is not None:
            out = _head_partition(out, *self.head_columns)
        if bias is not None:
            out = out + bias.to(self.out_dtype)
        return out.reshape(*orig_shape, out.shape[-1])


class FitqGroupedLinearMethod(LinearMethodBase):
    """FITQ block-diagonal grouped projection (DeepSeek-V4.1 ``attn.wo_a``).

    Supports both ``wo_a.slice.<g>`` per-group entries and monolithic 2D
    ``wo_a.weight`` (``[G * N_g, K_g]``) entries.
    """

    def __init__(self, entries: list[FitqTensorEntry], is_monolithic: bool):
        self.entries = entries
        self.is_monolithic = is_monolithic
        self.nonlocal_keys: list[str] = []
        self.out_dtype = torch.bfloat16
        self._shared_rot_in = 1
        self._shared_sign_in: nn.Parameter | None = None
        self._homogeneous_sign_in = True

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ grouped linear requires BF16, got {params_dtype}")
        tp_rank, tp_size = layer.tp_rank, layer.tp_size
        total_out = output_size

        if self.is_monolithic:
            (entry,) = self.entries
            N_full, K_full = entry.shape
            if K_full != input_size or N_full != total_out:
                raise ValueError(
                    f"Monolithic grouped entry {entry.name} shape {entry.shape} "
                    f"!= [{total_out}, {input_size}]"
                )
            groups = int(getattr(layer, "bmm_batch_size", 0) or 0) * tp_size
            if groups <= 0:
                from vllm.config import get_current_vllm_config_or_none

                vc = get_current_vllm_config_or_none()
                hf_cfg = getattr(getattr(vc, "model_config", None), "hf_config", None)
                text_cfg = getattr(hf_cfg, "text_config", hf_cfg) if hf_cfg is not None else None
                groups = int(getattr(text_cfg, "o_groups", 0) or 0)
                if groups <= 0:
                    o_lora = int(getattr(text_cfg, "o_lora_rank", 0) or 0)
                    if o_lora > 0 and total_out % o_lora == 0:
                        groups = total_out // o_lora
            if groups <= 0 or total_out % groups or groups % tp_size:
                raise ValueError(
                    f"Cannot partition grouped {entry.name} across tp_size={tp_size}"
                )
            local = groups // tp_size
            group_out = total_out // groups
            rot_out = int(entry.record.get("rot_out", 1))
            if group_out % max(16, rot_out) != 0:
                raise ValueError(
                    f"Group width {group_out} must be divisible by max(16, rot_out={rot_out})"
                )
            segments = [
                FitqLinearSegment(
                    entry,
                    input_size,
                    group_out,
                    slice(0, K_full),
                    [slice(g * group_out, (g + 1) * group_out)],
                )
                for g in range(tp_rank * local, (tp_rank + 1) * local)
            ]
        else:
            groups = len(self.entries)
            if groups % tp_size or total_out % groups:
                raise ValueError(
                    f"FITQ cannot split {groups} groups over {tp_size} ranks"
                )
            local = groups // tp_size
            group_out = total_out // groups
            mine = range(tp_rank * local, (tp_rank + 1) * local)
            for g, entry in enumerate(self.entries):
                if g not in mine:
                    self.nonlocal_keys.append(entry.name)
            segments = [
                FitqLinearSegment(
                    entry,
                    input_size,
                    group_out,
                    slice(0, input_size),
                    [slice(0, group_out)],
                )
                for entry in self.entries[tp_rank * local : (tp_rank + 1) * local]
            ]

        if sum(output_partition_sizes) != local * group_out:
            raise ValueError("FITQ grouped widths do not match layer partition")
        layer.fitq_segments = nn.ModuleList(segments)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        fitq_ops.ensure_extension()
        segments: nn.ModuleList = layer.fitq_segments
        ptrs = []
        metas = []
        units = []
        device = None
        first_rot_in = segments[0].rot_in
        first_sign_name = segments[0].sign_in_name
        homogeneous = True

        for seg in segments:
            if not seg.loaded:
                raise ValueError(f"Unloaded FITQ grouped segment: {seg.entry_name}")
            if seg.kind == "exact":
                raise ValueError("FITQ grouped GEMM expects packed/plain8 segments")
            assert seg.qweight is not None and seg.s_row is not None
            seg.qweight.data = _align16_cuda_tensor(seg.qweight.data)
            seg.s_row.data = seg.s_row.data.contiguous()
            if seg.sign_in is not None:
                seg.sign_in.data = seg.sign_in.data.contiguous()
            if seg.out_signs is not None:
                seg.out_signs.data = seg.out_signs.data.contiguous()
            device = seg.qweight.device

            if seg.rot_in != first_rot_in or seg.sign_in_name != first_sign_name:
                homogeneous = False

            ptrs.append(
                [
                    seg.qweight.data_ptr(),
                    seg.s_row.data_ptr(),
                    seg.out_signs.data_ptr() if seg.out_signs is not None else 0,
                ]
            )
            metas.append(
                [seg.code_id, seg.shard_in, seg.shard_out, seg.rot_out, seg.c256]
            )
            units.append(seg.unit)

        assert device is not None
        self._shared_rot_in = first_rot_in
        self._shared_sign_in = segments[0].sign_in
        self._homogeneous_sign_in = homogeneous
        self._local_groups = len(segments)
        self._k_g = segments[0].shard_in
        self._n_g = segments[0].shard_out

        layer.register_buffer(
            "fitq_group_ptrs",
            torch.tensor(ptrs, dtype=torch.int64, device=device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq_group_meta",
            torch.tensor(metas, dtype=torch.int64, device=device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq_group_units",
            torch.tensor(units, dtype=torch.float32, device=device),
            persistent=False,
        )
        self._hybrid_bf16 = False
        self._hybrid_fp8 = False
        if os.getenv("VLLM_FITQ_HYBRID_BF16", "0").strip().lower() in ("1", "true", "yes"):
            w_list = []
            for seg in layer.fitq_segments:
                if seg.kind == "exact":
                    assert seg.exact_weight is not None
                    wg = seg.exact_weight.to(torch.bfloat16)
                else:
                    assert seg.qweight is not None and seg.s_row is not None
                    wg = fitq_ops.fitq_dequant_matrix(
                        seg.qweight,
                        seg.s_row,
                        seg.code_id,
                        seg.unit,
                        seg.rot_in,
                        seg.rot_out,
                        seg.sign_in,
                        seg.out_signs,
                        True,
                        torch.bfloat16,
                    )
                w_list.append(wg.t().contiguous())  # [K_g, N_g]
                seg.qweight = None
                seg.s_row = None
                seg.sign_in = None
                seg.out_signs = None
                seg.exact_weight = None
            layer._hybrid_bf16_w = nn.Parameter(
                torch.stack(w_list, dim=0).contiguous(), requires_grad=False
            )  # [G, K_g, N_g]
            self._hybrid_bf16 = True

    def apply(self, layer, x, bias=None):
        raise ValueError("FITQ grouped projections run through apply_grouped")

    def apply_grouped(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != self._local_groups:
            raise ValueError(
                f"Grouped FITQ input must be [tokens, {self._local_groups}, input], "
                f"got {tuple(x.shape)}"
            )
        M, G, K_g = x.shape
        device = x.device
        if M == 0:
            return torch.empty((0, G * self._n_g), dtype=self.out_dtype, device=device)
        if getattr(self, "_hybrid_bf16", False):
            x_bf16 = x if x.dtype == self.out_dtype else x.to(self.out_dtype)
            # [G, M, K_g] @ [G, K_g, N_g] -> [G, M, N_g] -> [M, G * N_g]
            y = torch.bmm(x_bf16.transpose(0, 1), layer._hybrid_bf16_w)
            return y.transpose(0, 1).contiguous().view(M, G * self._n_g)
        out = torch.empty((M, G * self._n_g), dtype=self.out_dtype, device=device)

        if self._homogeneous_sign_in:
            needed = fitq_ops.linear_scratch_words(M * G, K_g, self._n_g)
            scratch = fitq_ops.get_linear_scratch(device, needed)
            a_i8, amax, sum_a, split_ws = fitq_ops.partition_linear_scratch(
                scratch, M * G, K_g
            )
            fitq_ops.fitq_had_quant(
                x.reshape(M * G, K_g).contiguous(),
                self._shared_rot_in,
                self._shared_sign_in,
                a_i8,
                amax,
                sum_a,
            )
            fitq_ops.fitq_grouped_gemm_a8(
                a_i8.view(M, G, K_g),
                amax.view(M, G),
                sum_a.view(M, G),
                layer.fitq_group_ptrs,
                layer.fitq_group_meta,
                layer.fitq_group_units,
                out,
                split_ws,
            )
            return out

        # Heterogeneous per-group sign_in fallback: run each group independently.
        needed = fitq_ops.linear_scratch_words(M, K_g, self._n_g)
        scratch = fitq_ops.get_linear_scratch(device, needed)
        a_i8, amax, sum_a, split_ws = fitq_ops.partition_linear_scratch(scratch, M, K_g)
        outs = []
        for g, seg in enumerate(layer.fitq_segments):
            xg = x[:, g].contiguous()
            yg = torch.empty((M, self._n_g), dtype=self.out_dtype, device=device)
            fitq_ops.fitq_had_quant(xg, seg.rot_in, seg.sign_in, a_i8, amax, sum_a)
            if M <= 16:
                fitq_ops.fitq_gemv_a8(
                    a_i8, amax, sum_a, seg.qweight, seg.s_row, seg.code_id,
                    seg.unit, seg.rot_out, seg.out_signs, yg, split_ws,
                )
            else:
                fitq_ops.fitq_gemm_a8(
                    a_i8, amax, sum_a, seg.qweight, seg.s_row, seg.code_id,
                    seg.unit, seg.rot_out, seg.out_signs, yg, split_ws,
                )
            outs.append(yg)
        return torch.cat(outs, dim=-1)


def set_output_dtype(layer: nn.Module, dtype: torch.dtype) -> None:
    """Have a FITQ, EXL3, or unquantized linear ``layer`` return ``dtype``
    (``torch.bfloat16`` or ``torch.float32``).
    """
    method = getattr(layer, "quant_method", None)
    if isinstance(method, FitqLinearMethod):
        method.out_dtype = _validate_out_dtype(dtype)
        return
    from vllm.sm80.kernels.exl3.quant import set_output_dtype as exl3_set_output_dtype

    exl3_set_output_dtype(layer, dtype)


class FitqHeadLogitsProcessor(LogitsProcessor):
    """LogitsProcessor supporting ``FitqLinearMethod`` (and ``Exl3LinearMethod``)
    when ``head_dtype`` differs from model dtype (e.g. ``torch.float32``).
    """

    @classmethod
    def adopt(cls, processor: LogitsProcessor) -> None:
        assert type(processor) is LogitsProcessor, type(processor)
        processor.__class__ = cls

    def _apply_head(
        self,
        lm_head: nn.Module,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        method = lm_head.quant_method
        if not isinstance(method, FitqLinearMethod):
            from vllm.sm80.kernels.exl3.quant import Exl3LinearMethod

            if isinstance(method, Exl3LinearMethod):
                head_dtype = self.head_dtype or hidden_states.dtype
                if method.out_dtype != head_dtype:
                    raise ValueError(
                        f"EXL3 LM head stores {method.out_dtype}, expected {head_dtype}"
                    )
                return method.apply(lm_head, hidden_states, bias=embedding_bias)
            return super()._apply_head(lm_head, hidden_states, embedding_bias)

        head_dtype = self.head_dtype or hidden_states.dtype
        if method.out_dtype != head_dtype:
            method.out_dtype = _validate_out_dtype(head_dtype)
        return method.apply(lm_head, hidden_states, bias=embedding_bias)


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------


class FitqMoEMethod(FusedMoEMethodBase):
    def __init__(self, config: FitqConfig, prefix: str, moe):
        super().__init__(moe)
        self.config = config
        self.prefix = prefix
        if moe.moe_parallel_config.tp_size != 1:
            raise ValueError(
                "FITQ MoE requires EP or TP=1 (set --enable-expert-parallel for TP>1)"
            )
        if moe.has_bias or moe.activation != MoEActivation.SILU:
            raise ValueError("FITQ experts require bias-free SiLU gate_up/down")
        if moe.is_lora_enabled:
            raise ValueError("FITQ experts do not support LoRA")
        if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
            raise ValueError("FITQ experts support SiLU with optional swiglu_limit only")
        self.swiglu_limit = (
            0.0 if moe.swiglu_limit is None else float(moe.swiglu_limit)
        )
        if not (math.isfinite(self.swiglu_limit) and self.swiglu_limit >= 0.0):
            raise ValueError(f"Invalid FITQ swiglu_limit: {moe.swiglu_limit}")
        self.nonlocal_keys: list[str] = []
        self.global_expert_ids: list[int] = []

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16 or layer.apply_router_weight_on_input:
            raise ValueError("FITQ MoE requires BF16 and routing weights after down")
        if not (1 <= num_experts <= 4096):
            raise ValueError(
                f"FITQ local_experts must be in 1..4096, got {num_experts}"
            )
        if intermediate_size_per_partition > 16384 or intermediate_size_per_partition % 16:
            raise ValueError(
                f"FITQ intermediate_size={intermediate_size_per_partition} must be "
                "a positive multiple of 16 and <= 16384"
            )
        assert self.config.manifest is not None
        manifest = self.config.manifest

        self.intermediate_size = int(intermediate_size_per_partition)
        self.local_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.global_expert_ids = [-1] * num_experts
        self.nonlocal_keys = []

        target_device = torch.empty(0).device
        expert_modules: list[nn.ModuleList | None] = [None] * num_experts
        for expert in range(layer.global_num_experts):
            local = layer._map_global_expert_id_to_local_expert_id(expert)
            gu_cands = self.config.layout.expert_matrix(
                self.config, self.prefix, expert, "gate_up"
            )
            dn_cands = self.config.layout.expert_matrix(
                self.config, self.prefix, expert, "down"
            )
            gu_entry = next(
                (manifest.tensors[c] for c in gu_cands if c in manifest.tensors), None
            )
            dn_entry = next(
                (manifest.tensors[c] for c in dn_cands if c in manifest.tensors), None
            )
            if gu_entry is None or dn_entry is None:
                raise ValueError(
                    f"Missing FITQ expert tensor(s): tried {gu_cands} and {dn_cands}"
                )
            if gu_entry.shape != (2 * self.intermediate_size, self.hidden_size):
                raise ValueError(
                    f"FITQ expert gate_up {gu_entry.name} shape {gu_entry.shape} != "
                    f"{(2 * self.intermediate_size, self.hidden_size)}"
                )
            if dn_entry.shape != (self.hidden_size, self.intermediate_size):
                raise ValueError(
                    f"FITQ expert down {dn_entry.name} shape {dn_entry.shape} != "
                    f"{(self.hidden_size, self.intermediate_size)}"
                )

            if local < 0:
                self.nonlocal_keys.append(gu_entry.name)
                self.nonlocal_keys.append(dn_entry.name)
                for e in (gu_entry, dn_entry):
                    si = e.record.get("sign_in")
                    if si is not None:
                        self.nonlocal_keys.append(si)
                continue

            self.global_expert_ids[local] = expert
            with torch.device("meta"):
                gu_seg = FitqLinearSegment(
                    gu_entry,
                    self.hidden_size,
                    2 * self.intermediate_size,
                    slice(0, self.hidden_size),
                    [slice(0, 2 * self.intermediate_size)],
                )
                dn_seg = FitqLinearSegment(
                    dn_entry,
                    self.intermediate_size,
                    self.hidden_size,
                    slice(0, self.intermediate_size),
                    [slice(0, self.hidden_size)],
                )
            expert_modules[local] = nn.ModuleList([gu_seg, dn_seg])

        if any(m is None for m in expert_modules):
            raise ValueError("Incomplete FITQ local expert assignment")

        # Pack all local expert parameters for this layer into ONE single
        # 512-byte-aligned contiguous GPU slab to eliminate PyTorch caching
        # allocator fragmentation under expandable_segments:False (required for
        # VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1).
        slab_specs: list[tuple[FitqLinearSegment, str, tuple[int, ...], torch.dtype, int]] = []
        total_bytes = 0
        for e_mod in expert_modules:
            assert e_mod is not None
            for seg in e_mod:
                for attr in ("qweight", "s_row", "sign_in", "out_signs", "exact_weight"):
                    p = getattr(seg, attr, None)
                    if p is None:
                        continue
                    nbytes = p.numel() * p.element_size()
                    slab_specs.append((seg, attr, tuple(p.shape), p.dtype, total_bytes))
                    total_bytes += (
                        (nbytes + EXPERT_VIEW_ALIGN_BYTES - 1) // EXPERT_VIEW_ALIGN_BYTES
                    ) * EXPERT_VIEW_ALIGN_BYTES

        raw_pool = torch.empty(
            total_bytes + EXPERT_VIEW_ALIGN_BYTES,
            dtype=torch.uint8,
            device=target_device,
        )
        pad_start = (-raw_pool.data_ptr()) % EXPERT_VIEW_ALIGN_BYTES
        pool = raw_pool[pad_start : pad_start + total_bytes]
        for seg, attr, shape, dt, off in slab_specs:
            nbytes = 1
            for d in shape:
                nbytes *= d
            nbytes *= torch.tensor([], dtype=dt).element_size()
            view = pool[off : off + nbytes].view(dt).view(shape)
            setattr(seg, attr, nn.Parameter(view, requires_grad=False))

        layer.register_buffer("fitq_expert_pool", raw_pool, persistent=False)
        layer.fitq_experts = nn.ModuleList(expert_modules)  # type: ignore[arg-type]

    def get_fused_moe_quant_config(self, layer):
        return FusedMoEQuantConfig.make()

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        from vllm.model_executor.layers.fused_moe.all2all_utils import (
            maybe_make_prepare_finalize,
        )

        fitq_ops.ensure_extension()
        experts: nn.ModuleList = layer.fitq_experts
        local_E = len(experts)
        if not (1 <= local_E <= 4096):
            raise ValueError(f"FITQ local_experts must be in 1..4096, got {local_E}")

        # Verify shared gate_up sign_in / rot_in across all local experts.
        gu0 = experts[0][0]
        shared_gu_rot_in = gu0.rot_in
        shared_gu_sign_name = gu0.sign_in_name
        shared_gu_sign_in = gu0.sign_in
        if shared_gu_sign_in is not None:
            device = shared_gu_sign_in.device
        else:
            device = gu0.qweight.device if gu0.qweight is not None else next(
                layer.parameters()
            ).device

        for e_mod in experts:
            gu_seg, dn_seg = e_mod[0], e_mod[1]
            for seg in (gu_seg, dn_seg):
                if not seg.loaded or not all(p.is_cuda for p in seg.parameters()):
                    raise ValueError(
                        f"FITQ expert {seg.entry_name} must be loaded on CUDA"
                    )
                if seg.kind == "exact":
                    raise ValueError(
                        f"FITQ MoE fused kernel requires packed/plain8, got exact on {seg.entry_name}"
                    )
            if gu_seg.rot_in != shared_gu_rot_in or gu_seg.sign_in_name != shared_gu_sign_name:
                raise ValueError(
                    f"FITQ MoE gate_up sign_in mismatch on {gu_seg.entry_name}: "
                    f"({gu_seg.sign_in_name}, {gu_seg.rot_in}) != "
                    f"({shared_gu_sign_name}, {shared_gu_rot_in})"
                )

        # Consolidate all local expert buffers into >=512-byte aligned GPU blocks.
        tensors_to_pack: list[tuple[int, int, str, torch.Tensor]] = []
        for e_idx, e_mod in enumerate(experts):
            for st_idx, seg in enumerate(e_mod):
                assert seg.qweight is not None and seg.s_row is not None
                tensors_to_pack.append((e_idx, st_idx, "qweight", seg.qweight.data))
                tensors_to_pack.append((e_idx, st_idx, "s_row", seg.s_row.data))
                if st_idx == 1 and seg.sign_in is not None:
                    tensors_to_pack.append((e_idx, st_idx, "sign_in", seg.sign_in.data))
                if seg.out_signs is not None:
                    tensors_to_pack.append(
                        (e_idx, st_idx, "out_signs", seg.out_signs.data)
                    )

        packed_views: dict[tuple[int, int, str], torch.Tensor] = {}
        unaligned: list[tuple[int, int, str, torch.Tensor]] = []
        for e_idx, st_idx, field_name, src in tensors_to_pack:
            if src.is_contiguous() and (src.data_ptr() % EXPERT_VIEW_ALIGN_BYTES) == 0:
                packed_views[(e_idx, st_idx, field_name)] = src
            else:
                unaligned.append((e_idx, st_idx, field_name, src))
        if unaligned:
            offsets: list[int] = []
            total_bytes = 0
            for _, _, _, t in unaligned:
                offsets.append(total_bytes)
                nbytes = t.numel() * t.element_size()
                total_bytes += ((nbytes + EXPERT_VIEW_ALIGN_BYTES - 1) // EXPERT_VIEW_ALIGN_BYTES) * EXPERT_VIEW_ALIGN_BYTES
            raw_pool = torch.empty(
                total_bytes + EXPERT_VIEW_ALIGN_BYTES, dtype=torch.uint8, device=device
            )
            pad_start = (-raw_pool.data_ptr()) % EXPERT_VIEW_ALIGN_BYTES
            pool = raw_pool[pad_start : pad_start + total_bytes]
            assert pool.data_ptr() % EXPERT_VIEW_ALIGN_BYTES == 0
            for off, (e_idx, st_idx, field_name, src) in zip(offsets, unaligned):
                nbytes = src.numel() * src.element_size()
                dst_view = pool[off : off + nbytes].view(src.dtype).view(src.shape)
                dst_view.copy_(src)
                assert dst_view.data_ptr() % EXPERT_VIEW_ALIGN_BYTES == 0
                packed_views[(e_idx, st_idx, field_name)] = dst_view
        else:
            raw_pool = torch.empty(0, dtype=torch.uint8, device=device)

        # Rebind expert parameters to consolidated 512B-aligned views and free old storage.
        ptrs_host = np.zeros((local_E, 2, 4), dtype=np.int64)
        meta_host = np.zeros((local_E, 2, 6), dtype=np.int64)
        units_host = np.zeros((local_E, 2), dtype=np.float32)

        for e_idx, e_mod in enumerate(experts):
            for st_idx, seg in enumerate(e_mod):
                qw = packed_views[(e_idx, st_idx, "qweight")]
                sr = packed_views[(e_idx, st_idx, "s_row")]
                seg.qweight.data = qw
                seg.s_row.data = sr

                if st_idx == 0:
                    si_ptr = (
                        shared_gu_sign_in.data_ptr()
                        if shared_gu_sign_in is not None
                        else 0
                    )
                else:
                    if seg.sign_in is not None:
                        si_view = packed_views[(e_idx, st_idx, "sign_in")]
                        seg.sign_in.data = si_view
                        si_ptr = si_view.data_ptr()
                    else:
                        si_ptr = 0

                if seg.out_signs is not None:
                    os_view = packed_views[(e_idx, st_idx, "out_signs")]
                    seg.out_signs.data = os_view
                    os_ptr = os_view.data_ptr()
                else:
                    os_ptr = 0

                ptrs_host[e_idx, st_idx] = [qw.data_ptr(), sr.data_ptr(), si_ptr, os_ptr]
                meta_host[e_idx, st_idx] = [
                    seg.code_id,
                    seg.shard_in,
                    seg.shard_out,
                    seg.rot_in,
                    seg.rot_out,
                    seg.c256,
                ]
                units_host[e_idx, st_idx] = seg.unit

        if shared_gu_sign_in is not None:
            layer.register_buffer(
                "fitq_shared_gu_sign_in",
                _align16_cuda_tensor(shared_gu_sign_in.data),
                persistent=False,
            )
            shared_gu_sign_buf = layer.fitq_shared_gu_sign_in
        else:
            shared_gu_sign_buf = None
        self.shared_gu_rot_in = shared_gu_rot_in
        self.shared_gu_sign_in = shared_gu_sign_buf

        if unaligned or not (
            hasattr(layer, "fitq_expert_pool")
            and layer.fitq_expert_pool is not None
            and layer.fitq_expert_pool.numel() > 0
        ):
            layer.register_buffer("fitq_expert_pool", raw_pool, persistent=False)
        layer.register_buffer(
            "fitq_expert_ptrs",
            torch.from_numpy(ptrs_host).to(device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq_expert_meta",
            torch.from_numpy(meta_host).to(device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq_expert_units",
            torch.from_numpy(units_host).to(device),
            persistent=False,
        )
        if layer.expert_map is None:
            layer.register_buffer(
                "fitq_expert_map",
                torch.arange(
                    layer.global_num_experts, dtype=torch.int32, device=device
                ),
                persistent=False,
            )
        else:
            layer.register_buffer(
                "fitq_expert_map", layer.expert_map.to(device), persistent=False
            )

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=layer._expert_routing_tables(),
            allow_new_interface=True,
        )
        from vllm.sm80.kernels.exl3.quant import dispatched_rows

        max_rows = dispatched_rows(prepare, self.moe)
        moe_out_rows = min(max_rows, 4096) if max_rows > 4096 else max_rows
        workspace_words = fitq_ops.fitq_moe_workspace_size(
            moe_out_rows,
            self.hidden_size,
            self.intermediate_size,
            layer.top_k,
            local_E,
        )
        gu_cids = {int(meta_host[e, 0, 0]) for e in range(local_E)}
        dn_cids = {int(meta_host[e, 1, 0]) for e in range(local_E)}
        gu_code_id = next(iter(gu_cids)) if len(gu_cids) == 1 else -1
        dn_code_id = next(iter(dn_cids)) if len(dn_cids) == 1 else -1
        experts_mod = FitqExperts(
            self.moe,
            self.moe_quant_config,
            self.intermediate_size,
            layer.fitq_expert_map,
            layer.fitq_expert_units,
            self.shared_gu_sign_in,
            self.shared_gu_rot_in,
            workspace_words,
            max_rows,
            moe_out_rows=moe_out_rows,
            swiglu_limit=self.swiglu_limit,
            gu_code_id=gu_code_id,
            dn_code_id=dn_code_id,
        )
        self.moe_kernel = mk.FusedMoEKernel(prepare, experts_mod)

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.fitq_expert_ptrs,
            w2=layer.fitq_expert_meta,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            apply_router_weight_on_input=False,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.fitq_expert_map,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


class FitqExperts(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe,
        quant,
        intermediate_size: int,
        expert_map: torch.Tensor,
        expert_units: torch.Tensor,
        shared_gu_sign_in: torch.Tensor | None,
        shared_gu_rot_in: int,
        workspace_words: int,
        max_rows: int,
        *,
        moe_out_rows: int | None = None,
        swiglu_limit: float = 0.0,
        gu_code_id: int = -1,
        dn_code_id: int = -1,
    ):
        super().__init__(moe, quant)
        self.intermediate_size = intermediate_size
        self.expert_map = expert_map
        self.expert_units = expert_units
        self.shared_gu_sign_in = shared_gu_sign_in
        self.shared_gu_rot_in = shared_gu_rot_in
        self.workspace_elements = workspace_words
        self.max_rows = max_rows
        self.moe_out_rows = max_rows if moe_out_rows is None else moe_out_rows
        self.swiglu_limit = swiglu_limit
        self.gu_code_id = gu_code_id
        self.dn_code_id = dn_code_id

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device():
        from vllm.platforms import current_platform

        return current_platform.is_cuda()

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation):
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config):
        return moe_parallel_config.tp_size == 1

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        return (
            w1.shape[0],
            a1.shape[0],
            2 * self.intermediate_size,
            a1.shape[-1],
            topk_ids.shape[1],
        )

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        return (0,), (2 * self.workspace_elements,), (M, K)

    def finalize_weight_and_reduce_impl(self):
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        rows = hidden_states.shape[0]
        if rows > self.max_rows:
            raise ValueError(
                f"FITQ MoE batch {rows} exceeds configured capacity {self.max_rows}"
            )
        if (
            apply_router_weight_on_input
            or a1q_scale is not None
            or a2_scale is not None
        ):
            raise ValueError("FITQ MoE requires unquantized, unweighted BF16 inputs")

        emap = self.expert_map if expert_map is None else expert_map
        ws = workspace2.view(torch.float32)
        rows_args = (hidden_states, topk_ids, topk_weights, output)
        if rows > self.moe_out_rows:
            step = self.moe_out_rows
            chunks = [
                tuple(t[start : start + step] for t in rows_args)
                for start in range(0, rows, step)
            ]
        else:
            chunks = [rows_args]
        for x_c, ids_c, w_c, out_c in chunks:
            fitq_ops.fitq_moe_fused(
                x_c,
                ids_c,
                w_c,
                w1,
                w2,
                self.expert_units,
                emap,
                self.shared_gu_sign_in,
                self.shared_gu_rot_in,
                self.intermediate_size,
                self.swiglu_limit,
                out_c,
                ws,
                self.gu_code_id,
                self.dn_code_id,
            )


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


class FitqEmbeddingMethod(QuantizeMethodBase):
    """FITQ quantized ``VocabParallelEmbedding`` (``int8row`` or ``packedrow``)."""

    def __init__(self, entry: FitqTensorEntry):
        self.entry = entry
        self.kind = entry.kind
        self.unit = float(entry.record.get("unit", 1.0))
        if self.kind == "int8row":
            self.code_id = fitq_ops.CODE_SPECS["int8row"].code_id
        elif self.kind == "packedrow":
            self.code_id = fitq_ops.CODE_SPECS[entry.record["code"]].code_id
        else:
            raise ValueError(
                f"FitqEmbeddingMethod requires int8row or packedrow, got {self.kind!r}"
            )
        self.loaded = False

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ embedding requires BF16 output, got {params_dtype}")
        assert isinstance(layer, VocabParallelEmbedding)
        R_full, dim = self.entry.shape
        if dim != input_size or R_full < layer.org_vocab_size:
            raise ValueError(
                f"FITQ embedding {self.entry.name} shape {self.entry.shape} "
                f"incompatible with [{layer.org_vocab_size}, {input_size}]"
            )
        indices = layer.shard_indices
        self.vocab_start = int(indices.org_vocab_start_index)
        self.vocab_end = int(indices.org_vocab_end_index)
        self.local_rows = max(0, self.vocab_end - self.vocab_start)
        self.dim = int(dim)

        if self.kind == "int8row":
            data_shape = (self.local_rows, self.dim)
            data_dtype = torch.uint8
        else:
            row_words = self.entry.part_bytes_len("streams") // (4 * R_full)
            data_shape = (self.local_rows, row_words)
            data_dtype = torch.int32

        layer.fitq_embed_data = nn.Parameter(
            torch.empty(data_shape, dtype=data_dtype), requires_grad=False
        )
        layer.fitq_embed_scale = nn.Parameter(
            torch.empty((self.local_rows,), dtype=torch.float16), requires_grad=False
        )

    def load(
        self, layer: nn.Module, manifest: FitqManifest, ledger: FitqLoadLedger
    ) -> None:
        entry = manifest.tensors[self.entry.name]
        R_full, _ = entry.shape
        row_slice = slice(self.vocab_start, self.vocab_end)
        part_name = "u8" if self.kind == "int8row" else "streams"
        data = entry.read_part_tensor(
            part_name,
            layer.fitq_embed_data.dtype,
            (R_full, layer.fitq_embed_data.shape[1]),
            row_slice=row_slice,
        )
        scale = entry.read_part_tensor(
            "scale", torch.float16, (R_full,), row_slice=row_slice
        )
        layer.fitq_embed_data.data.copy_(data)
        layer.fitq_embed_scale.data.copy_(scale)
        ledger.mark(self.entry.name, "loaded", self.entry.name)
        self.loaded = True

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        fitq_ops.ensure_extension()
        if not self.loaded:
            raise ValueError(f"Unloaded FITQ embedding: {self.entry.name}")
        layer.fitq_embed_data.data = layer.fitq_embed_data.data.contiguous()
        layer.fitq_embed_scale.data = layer.fitq_embed_scale.data.contiguous()

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        orig_shape = input_.shape
        flat = input_.reshape(-1).contiguous()
        out = torch.empty(
            (flat.numel(), self.dim), dtype=torch.bfloat16, device=flat.device
        )
        if flat.numel() > 0:
            fitq_ops.fitq_lookup_rows(
                layer.fitq_embed_data,
                layer.fitq_embed_scale,
                flat,
                self.code_id,
                self.dim,
                self.unit,
                0,
                self.local_rows,
                out,
            )
        return out.reshape(*orig_shape, self.dim)

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("FitqEmbeddingMethod only supports embedding()")
