# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse V4.1 Q-LoRA RMSNorm with one MXFP8 input quantization."""

import torch
import torch_npu

from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicLinearMethod,
)


class MXFP8Activation(tuple):
    """Keep the original RMSNorm dtype on an otherwise ordinary MXFP8 pair."""

    output_dtype: torch.dtype

    def __new__(cls, quantized: torch.Tensor, scale: torch.Tensor, output_dtype: torch.dtype):
        pair = super().__new__(cls, (quantized, scale))
        pair.output_dtype = output_dtype
        return pair


def _linear_scale_alg(linear: torch.nn.Module) -> int | None:
    # Fuse only when the original Linear.apply would call DynamicMxQuant.
    method = getattr(linear, "quant_method", None)
    scheme = getattr(method, "quant_method", None)
    if not isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
        return None
    return scheme.dynamic_mx_quant_scale_alg


def maybe_fuse_rms_norm_mx_quant(
    x: torch.Tensor,
    norm: torch.nn.Module,
    linear: torch.nn.Module,
    *,
    scale_alg_override: int | None = None,
    normalized_fallback: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fuse one consumer's original RMSNorm-to-MXFP8 path.

    The indexer may reuse the main projection's result when algorithms match.
    The override matches its prologue's DynamicMxQuant(scale_alg=0) call.
    """
    scale_alg = scale_alg_override if scale_alg_override is not None else _linear_scale_alg(linear)

    # The original norm writes its output before adding a loaded bias. Passing
    # beta to the fused op would move that addition before the BF16/FP16 cast.
    if scale_alg is None or getattr(norm, "bias_loaded", False):
        return normalized_fallback if normalized_fallback is not None else norm(x)

    quantized, scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        x,
        norm.weight,
        epsilon=norm.variance_epsilon,
        scale_alg=scale_alg,
        round_mode="rint",
        dst_type=torch.float8_e4m3fn,
    )
    return MXFP8Activation(quantized, scale, x.dtype)
