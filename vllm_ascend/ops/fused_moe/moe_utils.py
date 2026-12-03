# Copyright (c) 2024; NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from functools import lru_cache
from importlib import import_module

import torch
import torch.distributed
import torch.distributed as dist
import torch_npu
from vllm.logger import logger

from vllm_ascend.quantization.quant_type import QuantType

COMM_STREAM = None

_CANN_ACL_INT8 = 258
_CANN_ACL_INT4 = 285
_CANN_MEGA_MOE_QUANT_MODE_None = 0
_CANN_MEGA_MOE_QUANT_MODE_INT8 = 2

# Alignment (in elements) each TP rank's intermediate shard must satisfy so the
# MXFP grouped-matmul / swiglu kernels accept every per-rank shape:
# GMM2 needs K % 64, the custom swiglu kernel needs D = 2*I_r % 64, and the
# E8M0 MX scales need an even number of 32-element groups per shard.
# 64 matches the recipe-validated split and gives the best rank balance
# ([320 x4, 256 x4] at TP8); the custom_ops swiglu package is required since
# cann_ops_nn would need D % 256 (I_r % 128).
TP_INTERMEDIATE_ALIGN = 64


def is_v41_mxfp4_quant_config(quant_config, prefix: str) -> bool:
    if quant_config is None:
        return False
    if getattr(quant_config, "expert_dtype", None) == "fp4":
        return True
    description = getattr(quant_config, "quant_description", None)
    if not isinstance(description, dict):
        return False
    return description.get(f"{prefix}.weight") in ("W4A4_MXFP4", "W4A8_MXFP")


def is_v41_mxfp4_pure_tp(vllm_config, quant_config, prefix: str) -> bool:
    parallel = vllm_config.parallel_config
    model_type = getattr(vllm_config.model_config.hf_config, "model_type", None)
    return (
        model_type in ("deepseek_v41", "deepseek_v41_text")
        and parallel.tensor_parallel_size > 1
        and not parallel.enable_expert_parallel
        and parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.enable_eplb
        and is_v41_mxfp4_quant_config(quant_config, prefix)
    )


def split_intermediate_aligned(total: int, parts: int, align: int = TP_INTERMEDIATE_ALIGN) -> list[int]:
    """Split ``total`` into ``parts`` shards, each a multiple of ``align``.

    The first ``total % align-part remainders`` ranks take one extra aligned
    block, e.g. 2304 over 8 ranks with align=64 -> [320]*4 + [256]*4. The
    shards sum back to ``total`` and every shard satisfies the kernel
    alignment constraints, unlike a uniform split that would produce
    misaligned remainders (2304 // 8 = 288).
    """
    if parts <= 0:
        raise ValueError(f"parts must be positive, got {parts}")
    if total % align != 0:
        raise ValueError(f"total ({total}) must be a multiple of align ({align})")
    units = total // align
    base, rem = divmod(units, parts)
    if base == 0 and rem:
        raise ValueError(f"total ({total}) too small to split into {parts} aligned shards")
    return [(base + 1) * align if rank < rem else base * align for rank in range(parts)]


def should_split_intermediate_nonuniform(
    intermediate_size: int,
    tp_size: int,
    *,
    enable_flag: bool,
    enable_eplb: bool = False,
    align: int = TP_INTERMEDIATE_ALIGN,
) -> bool:
    """Whether the MoE intermediate dim needs a non-uniform TP split.

    Only when the uniform shard would be misaligned and a non-uniform split is
    representable. Models whose uniform shard is already aligned (e.g.
    DeepSeek V4: 2048 // 8 = 256) keep the uniform split.
    """
    if not enable_flag or tp_size <= 1 or enable_eplb:
        return False
    if intermediate_size % align != 0:
        return False
    return (intermediate_size // tp_size) % align != 0


def nonuniform_tp_split_block_reason(
    vllm_config,
    quant_config,
    routed_prefix: str,
    intermediate_size: int,
    tp_size: int,
    *,
    enable_flag: bool,
    enable_eplb: bool = False,
    align: int = TP_INTERMEDIATE_ALIGN,
) -> str | None:
    """Why the non-uniform TP split does not apply here, or None when it does.

    Every condition in ``is_v41_mxfp4_pure_tp`` /
    ``should_split_intermediate_nonuniform`` disables the split silently, and
    the uniform shard it falls back to then fails much later inside a kernel
    or a scale reshape (V4.1 TP8: 2304 // 8 = 288 leaves 9 MX scale groups,
    which cannot be paired). Call sites log this so the blocking condition is
    visible at load time. Checks run in the same order as the predicates.
    """
    if not enable_flag:
        return "enable_nonuniform_tp_split is False"
    parallel = vllm_config.parallel_config
    model_type = getattr(vllm_config.model_config.hf_config, "model_type", None)
    if model_type not in ("deepseek_v41", "deepseek_v41_text"):
        # Read from hf_config, not hf_text_config: a multimodal wrapper's
        # outer model_type is what this check sees.
        return f"hf_config.model_type is {model_type!r}, not a V4.1 text model"
    if parallel.tensor_parallel_size <= 1:
        return f"tensor_parallel_size is {parallel.tensor_parallel_size}"
    if parallel.enable_expert_parallel:
        return "expert parallel is enabled (drop --enable-expert-parallel)"
    if parallel.data_parallel_size != 1:
        return f"data_parallel_size is {parallel.data_parallel_size}"
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        return "context parallel is enabled"
    if parallel.enable_eplb or enable_eplb:
        return "EPLB is enabled"
    if not is_v41_mxfp4_quant_config(quant_config, routed_prefix):
        return (
            f"routed experts at {routed_prefix!r} are not MXFP4 "
            "(need expert_dtype 'fp4', or W4A4_MXFP4/W4A8_MXFP in quant_description)"
        )
    if tp_size <= 1:
        return f"MoE tp_size is {tp_size}"
    if intermediate_size % align != 0:
        return f"intermediate_size {intermediate_size} is not a multiple of {align}"
    if (intermediate_size // tp_size) % align == 0:
        return f"uniform shard {intermediate_size // tp_size} is already {align}-aligned"
    return None


_CUSTOM_SWIGLU_AVAILABLE: bool | None = None


def _custom_swiglu_available() -> bool:
    """Whether ``torch.ops.custom.npu_swiglu_group_quant`` is usable.

    Resolved once per process. The custom_ops package registers the op as a
    side effect of its import; a missing package, a broken extension or an
    older package without this op all fall back to the mainline cann_ops_nn
    kernel. The custom kernel walks the grouplist (count lists and the
    sparse type-2 pairs) to skip empty expert segments and accepts
    64-element aligned tails; cann_ops_nn is row-wise and needs 256-aligned
    tails.
    """
    global _CUSTOM_SWIGLU_AVAILABLE
    if _CUSTOM_SWIGLU_AVAILABLE is None:
        try:
            import custom_ops  # noqa: F401  registers torch.ops.custom.*

            _CUSTOM_SWIGLU_AVAILABLE = hasattr(torch.ops.custom, "npu_swiglu_group_quant")
        except Exception:
            _CUSTOM_SWIGLU_AVAILABLE = False
        if _CUSTOM_SWIGLU_AVAILABLE:
            logger.info_once(
                "swiglu_group_quant: using the custom_ops kernel "
                "(type-2 grouplist aware, 64-element aligned tails)."
            )
        else:
            logger.info_once(
                "swiglu_group_quant: custom_ops kernel unavailable, "
                "using the cann_ops_nn kernel (row-wise, 256-aligned tails)."
            )
    return _CUSTOM_SWIGLU_AVAILABLE


_IS_TP_SCENARIO: bool | None = None


def _is_tp_scenario() -> bool:
    """Whether the MoE intermediate dim is TP-sharded.

    Only pure TP (tp>1, no EP, no DP) shards the intermediate; every other
    mode (DP, EP, single card) holds the full intermediate per expert, so
    D = 2*I is always 256-aligned and the mainline kernel suffices.
    """
    global _IS_TP_SCENARIO
    if _IS_TP_SCENARIO is None:
        try:
            from vllm.config import get_current_vllm_config

            parallel = get_current_vllm_config().parallel_config
            _IS_TP_SCENARIO = (
                parallel.tensor_parallel_size > 1
                and not parallel.enable_expert_parallel
                and parallel.data_parallel_size == 1
            )
        except Exception:
            _IS_TP_SCENARIO = False
    return _IS_TP_SCENARIO


def npu_swiglu_group_quant(
    x: torch.Tensor,
    *,
    dst_type: torch.dtype,
    round_scale: bool = False,
    quant_mode: int = 1,
    clamp_limit: float | None = None,
    group_index: torch.Tensor | None = None,
    group_list_type: int = 1,
):
    """SwiGLU + group quant: mainline kernel for MC2/DP, custom for pure TP.

    DP / EP deployments (MC2 dispatchers) emit the cumsum (type-0) grouplist
    and hold full intermediate per expert (D = 2*I is 256-aligned), so they
    take the mainline cann_ops_nn kernel — the custom kernel changes the
    execution flow and causes downstream graph-capture failures in
    KvCompressEpilogV2 (event wait across the graph boundary).

    Pure-TP deployments take the customize vendor's custom kernel when
    available: it handles the type-2 sparse grouplist (empty-segment
    skipping) and 64-element aligned tails (needed for ALIGN=64 shards).
    The vendor also exports a same-named ``aclnnSwigluGroupQuant`` with a
    different signature, so cann_ops_nn stays only as the fallback for
    deployments without the custom_ops package.
    """
    if group_list_type != 0 and _is_tp_scenario() and _custom_swiglu_available():
        return torch.ops.custom.npu_swiglu_group_quant(
            x,
            dst_type=dst_type,
            round_scale=round_scale,
            quant_mode=quant_mode,
            clamp_limit=clamp_limit,
            group_index=group_index,
            output_origin=False,
            group_list_type=group_list_type,
        )
    import cann_ops_nn  # noqa: F401

    clamp_args: dict[str, float | torch.Tensor] = {} if clamp_limit is None else {"clamp_limit": clamp_limit}
    if group_list_type == 0 and group_index is not None:
        # Convert GMM's cumulative offsets to the per-expert token counts
        # expected by the CANN kernel so it can skip unused dispatch rows.
        clamp_args["group_index"] = torch.cat((group_index[:1], group_index[1:] - group_index[:-1]))
    return torch.ops.cann_ops_nn.swiglu_group_quant(
        x,
        dst_type=dst_type,
        round_scale=round_scale,
        quant_mode=quant_mode,
        **clamp_args,
    )


def async_all_to_all(input_, output_split_sizes, input_split_sizes, group, event=None):
    if output_split_sizes is None:
        # Equal split (all2all)
        a2a_out = torch.empty_like(input_)
    else:
        # Unequal split (all2all-v)
        a2a_out = input_.new_empty(
            size=[sum(output_split_sizes)] + list(input_.size()[1:]),
            dtype=input_.dtype,
            device=torch.npu.current_device(),
        )

    if event:
        # multi stream wait event
        global COMM_STREAM
        if COMM_STREAM is None:
            COMM_STREAM = torch_npu.npu.Stream(device=torch.npu.current_device())
        with torch_npu.npu.stream(COMM_STREAM):
            event.wait()
            handle = dist.all_to_all_single(
                a2a_out,
                input_.contiguous(),
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
                async_op=True,
            )
    else:
        handle = dist.all_to_all_single(
            a2a_out,
            input_.contiguous(),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=True,
        )
    return input_, a2a_out, handle


def _gather_along_first_dim(input_, group, output_split_sizes=None):
    """Gather tensors and concatenate along the first dimension.

    Args:
        input_tensor (torch.Tensor):
            A tensor to be gathered.
        output_split_sizes (List[int], optional):
            A list specifying the sizes of the output splits along the first dimension.
            If None, equal splitting is assumed. Default: None.

    Returns:
        torch.Tensor: Gathered tensor.
    """
    world_size = torch.distributed.get_world_size(group)
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    if output_split_sizes is None:
        dim_size[0] = dim_size[0] * world_size

        output = torch.empty(dim_size, dtype=input_.dtype, device=torch.npu.current_device())
        torch.distributed.all_gather_into_tensor(output, input_.contiguous(), group=group)
    else:
        dim_size[0] = sum(output_split_sizes)
        output = torch.empty(dim_size, dtype=input_.dtype, device=torch.npu.current_device())
        output_tensor_list = list(torch.split(output, output_split_sizes, dim=0))
        torch.distributed.all_gather(output_tensor_list, input_, group=group)

    return output


def gather_from_sequence_parallel_region(
    input_,
    group,
    output_split_sizes=None,
):
    """Wrapper for autograd function: forward: AG, backward: RS <first dim>"""
    return _gather_along_first_dim(input_, group, output_split_sizes)


def load_cann_mega_moe_ops():
    ops_module = import_module("cann_ops_transformer.ops")
    get_symm_buffer_for_mega_moe = ops_module.get_symm_buffer_for_mega_moe
    mega_moe = ops_module.mega_moe
    return get_symm_buffer_for_mega_moe, mega_moe


def _get_cann_mega_moe_quant_settings(quant_type: QuantType) -> tuple[int, int | None, int | None]:
    # Returns (dispatch_quant_mode, dispatch_quant_out_dtype, weight_type).
    # The current custom op package still requires explicit INT4 for W4A8
    # packed weights; otherwise it derives W4A8's packed N as an INT8 N and
    # rejects weight2.
    #
    # dispatch_quant_out_dtype: the doc types this as torch.dtype (torch.int8 /
    # torch.float8_e4m3fn). We pass the ACL enum ints (258 / 24) because W8A8
    # was validated end-to-end this way in PD; switching W4A8 to torch.int8 did
    # NOT fix the W4A8 accuracy issue and slowed graph capture (see bug_a3.md),
    # so keep the working values until the W4A8 accuracy root cause is found on
    # the operator side.
    if quant_type == QuantType.W8A8:
        return (_CANN_MEGA_MOE_QUANT_MODE_INT8, _CANN_ACL_INT8, _CANN_ACL_INT8)
    if quant_type == QuantType.W4A8:
        return (_CANN_MEGA_MOE_QUANT_MODE_INT8, _CANN_ACL_INT8, _CANN_ACL_INT4)
    if quant_type == QuantType.NONE:
        return (_CANN_MEGA_MOE_QUANT_MODE_None, None, None)

    raise RuntimeError(
        "MegaMoe integration supports W8A8/W4A8 INT on A2/A3 and MXFP on FP8-capable "
        "MegaMoe platforms. "
        f"Unsupported quant type: {quant_type}."
    )


def get_moe_num_logical_experts(
    layer: torch.nn.Module,
    num_experts: int,
    global_redundant_expert_num: int = 0,
    num_shared_experts: int = 0,
) -> int:
    moe_config = getattr(layer, "moe_config", None)
    num_logical_experts = getattr(moe_config, "num_logical_experts", None)
    if num_logical_experts is not None:
        return int(num_logical_experts)

    return int(num_experts - global_redundant_expert_num - num_shared_experts)


@lru_cache(maxsize=1)
def enable_fusion_gmmswigluquant():
    from vllm_ascend.ascend_config import get_ascend_config

    ascend_config = get_ascend_config()
    return ascend_config.ascend_fusion_config.fusion_ops_gmmswigluquant
