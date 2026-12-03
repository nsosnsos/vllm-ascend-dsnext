#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase

from vllm_ascend import envs

# Reduction dtypes supported by the decomposed all_reduce; anything else
# (bool/int/fp8/...) falls back to the legacy in-place dist.all_reduce.
_SUPPORTED_REDUCE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# Tensors at or below this size take the AllGather-based reduction: CCU
# AllGather is the only production-enabled CCU collective on this CANN
# build, and AICPU reduction cost is launch-overhead-bound (~ms per call
# regardless of size), so re-reducing locally after a CCU gather wins.
# Tune via VLLM_ASCEND_DECOMPOSED_ALL_REDUCE_MAX_MB.
_DECOMPOSED_AR_ALLGATHER_MAX_BYTES = (
    envs.VLLM_ASCEND_DECOMPOSED_ALL_REDUCE_MAX_MB * 1024 * 1024
)


class _NpuAll2AllManager:
    """No-op all2all_manager for NPU. Used by vLLM main's fault-tolerance
    check (data_parallel_size > 1 and is_moe); NPU does not register a real
    one because it uses mc2 / all_gather for MoE communication.
    """

    @property
    def support_fault_tolerance(self) -> bool:
        return False

    def query_fault(self) -> torch.Tensor:
        return torch.zeros(1, dtype=torch.bool, device="cpu")

    def query_active_mask(self) -> torch.Tensor:
        return torch.zeros(1, dtype=torch.bool, device="cpu")



def _decomposed_all_reduce(
    input_: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
    max_gather_bytes: int,
) -> torch.Tensor:
    """SUM all_reduce as out-of-place collectives.

    Every collective keeps src != dst so the CCU expansion mode can
    engage (it rejects in-place all_reduce). The result is written back
    into ``input_`` to keep the DeviceCommunicatorBase contract intact.
    """
    flat = input_.view(-1) if input_.is_contiguous() else input_.reshape(-1)
    numel = flat.numel()
    dtype = input_.dtype
    device = input_.device

    if numel * input_.element_size() <= max_gather_bytes:
        gathered = torch.empty(world_size * numel, dtype=dtype, device=device)
        dist.all_gather_into_tensor(gathered, flat, group=group)
        torch.sum(gathered.view(world_size, numel), dim=0, out=flat)
    elif numel % world_size == 0:
        chunk = torch.empty(numel // world_size, dtype=dtype, device=device)
        torch.distributed.reduce_scatter_tensor(chunk, flat, group=group)
        dist.all_gather_into_tensor(flat, chunk, group=group)
    else:
        padded_numel = numel + -numel % world_size
        padded = flat.new_zeros(padded_numel)
        padded[:numel].copy_(flat)
        chunk = torch.empty(padded_numel // world_size, dtype=dtype, device=device)
        torch.distributed.reduce_scatter_tensor(chunk, padded, group=group)
        dist.all_gather_into_tensor(padded, chunk, group=group)
        flat.copy_(padded[:numel])

    if flat.data_ptr() != input_.data_ptr():
        input_.copy_(flat.view(input_.shape))
    return input_


class NPUCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | None = None,
        device_group: dist.ProcessGroup | None = None,
        unique_name: str = "",
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            use_all2all=use_all2all,
        )
        self.device = torch.npu.current_device()
        self.ca_comm = None
        self.all2all_manager = _NpuAll2AllManager()

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if (
            self.world_size == 1
            or not envs.VLLM_ASCEND_DECOMPOSED_ALL_REDUCE
            or input_.dtype not in _SUPPORTED_REDUCE_DTYPES
        ):
            dist.all_reduce(input_, group=self.device_group)
            return input_
        return _decomposed_all_reduce(
            input_,
            self.device_group,
            self.world_size,
            _DECOMPOSED_AR_ALLGATHER_MAX_BYTES,
        )
