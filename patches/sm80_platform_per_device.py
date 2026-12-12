# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sm_80 device probe every sm_80 kernel gate ends with."""

import torch

# Cached device-capability answer. Resolved lazily so that importing this
# module never touches a CUDA device (the CPU tests import it with
# CUDA_VISIBLE_DEVICES="" and assert torch.cuda.is_initialized() is False),
# and cached so the 166 gate evaluations per decode step cost one bool load.
# The CPU tests set it directly; see tests/kernels/test_ampere_decode.py.
_SM80_CACHE: bool | None = None
_SM80_BY_DEV: dict[int, bool] = {}


def _is_sm80() -> bool:
    """True on a GA100-class part, False anywhere else and with no device.

    Checked per current CUDA device so heterogeneous PP meshes (e.g. sm_120 PP0
    + sm_80 PP1..PP4) enable sm_80 folds only on the sm_80 ranks.
    """
    if _SM80_CACHE is not None:
        return _SM80_CACHE
    try:
        from vllm.platforms import current_platform

        if not (current_platform.is_cuda() and torch.cuda.is_available()):
            return False
        dev = torch.cuda.current_device()
        res = _SM80_BY_DEV.get(dev)
        if res is None:
            # sm_120 (RTX PRO 6000 Blackwell) supports all <99KB-SMEM Triton
            # decode folds (idx_glue, moe_route_v2); thin_gemm has its own
            # strict (8, 0) guard in thin_gemm_init_sm80.py.
            res = torch.cuda.get_device_capability(dev) in ((8, 0), (12, 0))
            _SM80_BY_DEV[dev] = res
        return res
    except Exception:  # no driver, no device, stub platform
        return False
