#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Non-uniform TP sharding for MoE shared-expert MLPs.

DeepSeek V4.1 keeps ``moe_intermediate_size = 2304``; a uniform TP8 split
gives every rank 288 intermediate channels, which violates the 64-element
alignment the MXFP grouped kernels require. ``split_intermediate_aligned``
instead produces aligned per-rank shards (e.g. [384, 384, 256, 256, 256,
256, 256, 256]) whose partial sums still add up to the full MLP output
after the usual TP all-reduce.

This module provides the shared-expert half of that scheme: column-parallel
gate_up and row-parallel down projections whose parameter shapes and
checkpoint offsets follow the aligned split table instead of
``total // tp_size``. The routed-expert half lives in
``vllm_ascend.ops.fused_moe.routed_experts``.
"""

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import logger
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.linear import WEIGHT_LOADER_V2_SUPPORTED
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.fused_moe.moe_utils import (
    TP_INTERMEDIATE_ALIGN,
    is_v41_mxfp4_pure_tp,
    nonuniform_tp_split_block_reason,
    should_split_intermediate_nonuniform,
    split_intermediate_aligned,
)
from vllm_ascend.ops.linear import (
    AscendLinearBase,
    AscendMergedColumnParallelLinear,
    AscendRowParallelLinear,
)
from vllm_ascend.ops.linear_op import get_parallel_op


def resolve_shared_expert_tp_split(
    intermediate_size: int, prefix: str = "", quant_config=None
) -> list[int] | None:
    """Aligned per-rank split of a shared-expert intermediate dim, or None.

    Mirrors the routed-expert conditions (see
    ``AscendRoutedExperts._maybe_apply_nonuniform_tp_split``) so both halves
    of a MoE layer shard the same way. Shared-expert DP replicates the
    weights instead of sharding them, so it opts out here.
    """
    from vllm_ascend.ops.linear_op import shared_expert_dp_enabled

    ascend_config = get_ascend_config()
    tp_size = get_tensor_model_parallel_world_size()
    routed_prefix = prefix.removesuffix(".shared_experts") + ".experts"
    enable_flag = getattr(ascend_config, "enable_nonuniform_tp_split", False)
    if shared_expert_dp_enabled():
        logger.info_once(
            "Shared experts keep replicated weights (enable_shared_expert_dp), "
            "so the non-uniform TP intermediate split does not apply to them."
        )
        return None
    if not is_v41_mxfp4_pure_tp(
        get_current_vllm_config(), quant_config, routed_prefix
    ) or not should_split_intermediate_nonuniform(
        intermediate_size,
        tp_size,
        enable_flag=enable_flag,
    ):
        logger.info_once(
            "Shared experts: non-uniform TP intermediate split not applied because %s.",
            nonuniform_tp_split_block_reason(
                get_current_vllm_config(),
                quant_config,
                routed_prefix,
                intermediate_size,
                tp_size,
                enable_flag=enable_flag,
            )
            or "the predicates disagree (please report)",
        )
        return None
    sizes = split_intermediate_aligned(intermediate_size, tp_size, TP_INTERMEDIATE_ALIGN)
    logger.info(
        "Shared experts (%s) applying non-uniform TP intermediate split: "
        "intermediate_size=%d tp_size=%d align=%d sizes=%s",
        prefix,
        intermediate_size,
        tp_size,
        TP_INTERMEDIATE_ALIGN,
        sizes,
    )
    return sizes


class _NonuniformShardedMixin:
    """Checkpoint-offset helpers shared by the non-uniform projections."""

    tp_split_sizes: list[int]
    tp_rank: int
    tp_size: int

    def _rank_logical_size(self) -> int:
        return self.tp_split_sizes[self.tp_rank]

    def _rank_logical_start(self) -> int:
        return sum(self.tp_split_sizes[: self.tp_rank])

    def _checkpoint_slice(self, loaded_weight: torch.Tensor, dim: int) -> tuple[int, int]:
        """(offset, size) of this rank in checkpoint units along ``dim``.

        The checkpoint dim may store the intermediate size packed (FP4
        weights halve it, MX scales divide it by the group size), so convert
        from logical elements using the ratio to the full intermediate.
        """
        full_logical = sum(self.tp_split_sizes)
        ckpt_dim = loaded_weight.shape[dim]
        if ckpt_dim <= 0 or full_logical % ckpt_dim != 0:
            raise ValueError(
                f"Non-uniform TP split expects checkpoint dim ({ckpt_dim}) to divide "
                f"the full intermediate size ({full_logical})."
            )
        pack_ratio = full_logical // ckpt_dim
        logical_start = self._rank_logical_start()
        logical_size = self._rank_logical_size()
        if logical_start % pack_ratio or logical_size % pack_ratio:
            raise ValueError(
                f"Non-uniform TP split sizes {self.tp_split_sizes} are not divisible "
                f"by the checkpoint pack ratio ({pack_ratio})."
            )
        return logical_start // pack_ratio, logical_size // pack_ratio


class NonuniformMergedColumnParallelLinear(_NonuniformShardedMixin, AscendMergedColumnParallelLinear):
    """Merged column-parallel linear sharded by an aligned split table.

    ``output_sizes`` keeps the full checkpoint sizes for weight loading,
    while the allocated partitions follow ``tp_split_sizes[tp_rank]``.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        tp_split_sizes: list[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config=None,
        prefix: str = "",
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        self.custom_op, self.tp_rank, self.tp_size = get_parallel_op(disable_tp, prefix, self, "column")
        self.tp_split_sizes = list(tp_split_sizes)
        if len(self.tp_split_sizes) != self.tp_size:
            raise ValueError(
                f"tp_split_sizes ({len(self.tp_split_sizes)}) must match tp_size ({self.tp_size})."
            )
        self.output_sizes = list(output_sizes)
        rank_size = self._rank_logical_size()
        # AscendColumnParallelLinear.__init__ would divide by tp_size; compute
        # the per-rank partitions directly from the split table instead.
        self.input_size_per_partition = input_size
        self.output_size_per_partition = rank_size * len(output_sizes)
        self.output_partition_sizes = [rank_size] * len(output_sizes)
        AscendLinearBase.__init__(
            self,
            input_size,
            sum(output_sizes),
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )
        self.gather_output = gather_output
        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
                else self.weight_loader
            ),
        )
        if bias:
            # A column-sharded bias would need its own split-table offsets;
            # shared-expert projections are bias-free, so fail loudly here.
            raise NotImplementedError(
                "NonuniformMergedColumnParallelLinear does not support bias."
            )
        self.register_parameter("bias", None)
        if self.custom_op is not None:
            self.custom_op.update_attrs()

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None = None,
    ):
        self.validate_shard_id(loaded_shard_id)
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        if output_dim is None:
            # Weights without an output dim (e.g. input scales) are not
            # sharded along the intermediate; copy them as-is.
            assert param_data.shape == loaded_weight.shape
            param_data.copy_(loaded_weight)
            return

        if loaded_shard_id is None or isinstance(loaded_shard_id, tuple):
            # Fused on-disk layout [gate; up]: split per logical shard, then
            # recurse with an explicit checkpoint base offset. The loaded
            # weight covers every included shard along the dim.
            shard_ids = (
                list(range(len(self.output_sizes)))
                if loaded_shard_id is None
                else list(loaded_shard_id)
            )
            loaded_extent = sum(self.output_sizes[i] for i in shard_ids)
            ckpt_base = 0
            for shard_id in shard_ids:
                self._load_shard(param, loaded_weight, output_dim, shard_id, ckpt_base, loaded_extent)
                ckpt_base += self.output_sizes[shard_id]
            return
        self._load_shard(
            param, loaded_weight, output_dim, loaded_shard_id, 0, self.output_sizes[loaded_shard_id]
        )

    def _load_shard(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        output_dim: int,
        shard_id: int,
        ckpt_base: int,
        loaded_extent: int,
    ):
        param_data = param.data
        rank_size = self._rank_logical_size()
        # Parameter side: gate occupies [0, I_r), up occupies [I_r, 2*I_r).
        shard_offset = shard_id * rank_size
        shard_size = rank_size
        packed_dim = getattr(param, "packed_dim", None)
        if packed_dim == output_dim:
            packed_factor = param.packed_factor
            shard_offset //= packed_factor
            shard_size //= packed_factor
        # Checkpoint side: the loaded weight stores ``loaded_extent`` logical
        # elements along the dim (the shard's own block for per-shard
        # checkpoints, or the stacked fused layout). Convert the split table
        # into the checkpoint's stored units with that ratio.
        ckpt_dim = loaded_weight.shape[output_dim]
        if ckpt_dim <= 0 or loaded_extent % ckpt_dim != 0:
            raise ValueError(
                f"Non-uniform TP split expects checkpoint dim ({ckpt_dim}) to divide "
                f"the loaded logical extent ({loaded_extent})."
            )
        pack_ratio = loaded_extent // ckpt_dim
        logical_start = self._rank_logical_start()
        if logical_start % pack_ratio or rank_size % pack_ratio or ckpt_base % pack_ratio:
            raise ValueError(
                f"Non-uniform TP split sizes {self.tp_split_sizes} are not divisible "
                f"by the checkpoint pack ratio ({pack_ratio})."
            )
        start_idx = (logical_start + ckpt_base) // pack_ratio
        available = ckpt_dim - start_idx
        if available <= 0:
            return
        narrow_size = min(rank_size // pack_ratio, available)
        loaded_shard = loaded_weight.narrow(output_dim, start_idx, narrow_size)
        param_shard = param_data.narrow(output_dim, shard_offset, shard_size)
        assert param_shard.shape == loaded_shard.shape, (
            f"NonuniformMergedColumnParallelLinear shape mismatch for shard {shard_id}: "
            f"param {tuple(param_shard.shape)} vs checkpoint {tuple(loaded_shard.shape)}"
        )
        param_shard.copy_(loaded_shard)


class NonuniformRowParallelLinear(_NonuniformShardedMixin, AscendRowParallelLinear):
    """Row-parallel linear whose input dim is sharded by the split table."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        tp_split_sizes: list[int],
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        out_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        quant_config=None,
        prefix: str = "",
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        self.custom_op, self.tp_rank, self.tp_size = get_parallel_op(disable_tp, prefix, self, "row")
        self.tp_split_sizes = list(tp_split_sizes)
        if len(self.tp_split_sizes) != self.tp_size:
            raise ValueError(
                f"tp_split_sizes ({len(self.tp_split_sizes)}) must match tp_size ({self.tp_size})."
            )
        # AscendRowParallelLinear.__init__ would divide input by tp_size; use
        # this rank's aligned shard instead.
        self.input_size_per_partition = self._rank_logical_size()
        self.output_size_per_partition = output_size
        self.output_partition_sizes = [output_size]
        self.out_dtype = out_dtype
        AscendLinearBase.__init__(
            self,
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )
        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results
        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
                else self.weight_loader
            ),
        )
        if not reduce_results and (bias and not skip_bias_add):
            raise ValueError("When not reduce the results, adding bias to the results can lead to incorrect results")
        if bias:
            self.bias = Parameter(torch.empty(self.output_size, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)
        if self.custom_op is not None:
            self.custom_op.update_attrs()

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        input_dim = getattr(param, "input_dim", None)
        is_sharded_weight = getattr(param, "is_sharded_weight", False) or getattr(
            param, "use_bitsandbytes_4bit", False
        )
        param_data = param.data
        if input_dim is not None and not is_sharded_weight:
            start_idx, narrow_size = self._checkpoint_slice(loaded_weight, input_dim)
            available = loaded_weight.shape[input_dim] - start_idx
            if available <= 0:
                return
            loaded_weight = loaded_weight.narrow(input_dim, start_idx, min(narrow_size, available))
        if len(loaded_weight.shape) == 0:
            loaded_weight = loaded_weight.reshape(1)
        assert param_data.shape == loaded_weight.shape, (
            f"NonuniformRowParallelLinear shape mismatch: param {tuple(param_data.shape)} "
            f"vs checkpoint {tuple(loaded_weight.shape)}"
        )
        param_data.copy_(loaded_weight)


class NonuniformSharedExpertMLP(nn.Module):
    """Shared-expert MLP with an aligned non-uniform TP intermediate split.

    Drop-in replacement for the ``DeepseekV2MLP`` used by DeepSeek MoE
    shared experts: same forward contract, but gate_up/down allocate and
    load per-rank shards from ``tp_split_sizes``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        tp_split_sizes: list[int],
        swiglu_limit: float | None = None,
        quant_config=None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported for now.")
        self.gate_up_proj = NonuniformMergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            tp_split_sizes=tp_split_sizes,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = NonuniformRowParallelLinear(
            intermediate_size,
            hidden_size,
            tp_split_sizes=tp_split_sizes,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
